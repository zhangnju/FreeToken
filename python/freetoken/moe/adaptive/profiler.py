"""Offline profiler for the adaptive hybrid backend (AdaOffload Sec. 3.3).

Replays one real MoE layer with synthetic routing that realizes a chosen (load L, distinct
experts U): the GPU GEMM over resident slots, the CPU executor, and the PCIe fetch. The CPU
and PCIe terms are each measured while the other runs in a background thread, so the numbers
include the shared host-memory contention. Run it before CUDA graph capture, on a cache that
is reset afterwards (the fetch probe overwrites slot contents).
"""

from __future__ import annotations

import statistics
import threading
import time

import numpy as np
import torch

from freetoken.moe.adaptive.buffers import pack_policy
from freetoken.moe.adaptive.cost_model import CostTable, PrefillPlan, PrefillPoint
from freetoken.moe.offload_kernels import ADAPTIVE_MIN_FETCH

L_POINTS = 4


def anchor_u(max_u: int) -> list[int]:
    us = {u for u in (1, 2, 4, 8, 16, 32, 64, 128, 256) if u <= max_u}
    return sorted(us | {max_u})


def anchor_l(u: int, bs: int, top_k: int) -> list[int]:
    """Loads reachable with ``u`` distinct experts: every token routes each expert at most once."""
    lo, hi = u, min(bs * top_k, u * bs)
    if lo >= hi:
        return [lo]
    return sorted({int(round(x)) for x in np.linspace(lo, hi, L_POINTS)})


def make_routes(rng: np.random.Generator, bs: int, top_k: int, load: int, uniq: int, num_experts: int) -> np.ndarray:
    """[bs, top_k] expert ids, -1 for unused, holding ``load`` routes over ``uniq`` distinct experts."""
    ids = np.full((bs, top_k), -1, dtype=np.int32)
    perm = rng.permutation(num_experts)[:uniq]
    pos = 0
    for t in range(bs):
        n = load // bs + (1 if t < load % bs else 0)
        ids[t, :n] = perm[(pos + np.arange(n)) % uniq]
        pos += n
    return ids


class _Background:
    """Runs ``fn`` in a loop on a side stream until stopped, to load one resource while another is timed."""

    def __init__(self, fn, device) -> None:
        self._fn, self._stop = fn, threading.Event()
        self._thread = threading.Thread(target=self._run, args=(device,), daemon=True)

    def _run(self, device) -> None:
        stream = torch.cuda.Stream(device=device)
        with torch.inference_mode(), torch.cuda.device(device), torch.cuda.stream(stream):
            while not self._stop.is_set():
                self._fn()
                stream.synchronize()

    def __enter__(self):
        self._thread.start()
        time.sleep(0.05)
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def _time(fn, reps: int, warmup: int = 3, sync=None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if sync is not None:
        sync()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) / 1e3)
    return statistics.median(out)


class LayerProfiler:
    def __init__(self, layer, cache, executor, reps: int = 12, seed: int = 0, sync=None) -> None:
        self.layer, self.cache, self.ex = layer, cache, executor
        # TP ranks pass a barrier so every rank times the same point together, with all their CPU pools and PCIe links busy at once
        self.sync = sync
        self.device = cache.device
        self.reps = reps
        self.k = executor.top_k
        self.E = cache.num_experts
        self.rng = np.random.default_rng(seed)
        self.pool = cache.pool_of_layer[layer.layer_id]
        self.slots = cache.pool_slots(layer.layer_id)
        # Rotate the layer each call: one layer's experts fit the CPU's L3, a whole model's do not, so a fixed layer reads faster than serving does.
        self._rot = 0
        self.layers = [l for l in range(cache.num_layers) if cache.pool_slots(l) == self.slots]

    def _next_layer(self) -> int:
        self._rot += 1
        return self.layers[self._rot % len(self.layers)]

    def _hidden(self, bs: int) -> torch.Tensor:
        return torch.randn(bs, self.ex.H, dtype=torch.bfloat16, device=self.device)

    def _weights(self, ids: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.where(ids >= 0, 0.125, 0.0), dtype=torch.float32, device=self.device)

    def time_cpu(self, bs: int, load: int, uniq: int) -> float:
        ids = torch.from_numpy(make_routes(self.rng, bs, self.k, load, uniq, self.E)).to(self.device)
        x, w = self._hidden(bs), self._weights(ids.cpu().numpy())
        return _time(lambda: self.ex.decode(self._next_layer(), x, w, ids), self.reps, sync=self.sync)

    def time_gpu(self, bs: int, load: int, uniq: int) -> float:
        slot_ids = make_routes(self.rng, bs, self.k, load, uniq, max(self.slots, uniq))
        slot_ids = np.where(slot_ids >= 0, slot_ids % uniq, -1)
        w = self._weights(slot_ids)
        if not self.layer.skips_inactive_slots:
            slot_ids = np.maximum(slot_ids, 0)
        slots = torch.from_numpy(slot_ids.astype(np.int32)).to(self.device)
        x = self._hidden(bs)
        cache, lid = self.cache, self.layer.layer_id
        return _time(
            lambda: self.layer._expert_gemm(
                cache, x, w, slots, views=cache.pool_bank_views(lid), n=None,
                alphas=cache.alphas_for_slots(lid), is_prefill=False,
            ),
            self.reps,
            sync=self.sync,
        )

    def _stage_fetch(self, fetched: int) -> None:
        cache = self.cache
        cache.evict_slots[:fetched] = torch.arange(fetched, dtype=torch.int32, device=self.device) % self.slots
        cache.src_indices[:fetched] = torch.arange(fetched, dtype=torch.int32, device=self.device) % self.E
        cache.num_indices.fill_(fetched)
        cache._pending_whole_layer = False

    def _fetch_next(self) -> None:
        self.cache._pending_src_layer = self._next_layer()
        self.cache.copy_missing()

    def time_fetch(self, fetched: int) -> float:
        self._stage_fetch(fetched)
        return _time(self._fetch_next, self.reps, sync=self.sync)

    def cpu_loop(self, bs: int, load: int, uniq: int):
        ids = torch.from_numpy(make_routes(self.rng, bs, self.k, load, uniq, self.E)).to(self.device)
        x, w = self._hidden(bs), self._weights(ids.cpu().numpy())
        return lambda: self.ex.decode(self._next_layer(), x, w, ids)

    def fetch_loop(self, fetched: int):
        self._stage_fetch(fetched)
        return self._fetch_next

    def profile_batch(self, bs: int) -> dict[str, list]:
        max_u = min(self.E, bs * self.k)
        fmax = max(1, min(max_u, self.slots))
        pts = {"cpu_idle": [], "cpu_busy": [], "gpu": [], "fetch": []}
        f_ref = max(1, min(fmax, 16))
        for u in anchor_u(max_u):
            for l in anchor_l(u, bs, self.k):
                pts["cpu_idle"].append((l, u, self.time_cpu(bs, l, u)))
                pts["gpu"].append((l, u, self.time_gpu(bs, l, u)))
                with _Background(self.fetch_loop(f_ref), self.device):
                    pts["cpu_busy"].append((l, u, self.time_cpu(bs, l, u)))
        lc_levels = sorted({0, max(1, bs * self.k // 2), bs * self.k})
        f_anchors = sorted({f for f in (1, 2, 4, 8, 16, 32, 64, 128, 256) if f <= fmax} | {fmax})
        for lc in lc_levels:
            if lc == 0:
                for f in f_anchors:
                    pts["fetch"].append((0, f, self.time_fetch(f)))
                continue
            u_bg = min(lc, max_u)
            with _Background(self.cpu_loop(bs, lc, u_bg), self.device):
                for f in f_anchors:
                    pts["fetch"].append((lc, f, self.time_fetch(f)))
        return pts


PREFILL_SIZES = (8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024)
PREFILL_Q16 = (0, 16384, 32768, 65536)


def _chunk_routes(rng: np.random.Generator, tokens: int, top_k: int, num_experts: int) -> np.ndarray:
    """[tokens, top_k] distinct experts per token, uniform over the layer's experts."""
    return np.argsort(rng.random((tokens, num_experts)), axis=1)[:, :top_k].astype(np.int32)


class PrefillProfiler(LayerProfiler):
    """Times one layer of a prefill chunk both ways: stream the whole layer, or run it as hybrid decode."""

    def _chunk(self, tokens: int):
        ids = torch.from_numpy(_chunk_routes(self.rng, tokens, self.k, self.E)).to(self.device)
        w = torch.rand(tokens, self.k, dtype=torch.float32, device=self.device)
        return self._hidden(tokens), w, ids

    def time_stream(self, tokens: int) -> float:
        """Copy the whole layer and run the grouped GEMM; with overlap on, the copy hides behind the previous layer's GEMM."""
        cache, lid = self.cache, self.layer.layer_id
        x, w, ids = self._chunk(tokens)

        def copy():
            cache.materialize_layer(lid)
            cache.copy_missing()

        def gemm():
            self.layer._expert_gemm(
                cache, x, w, ids, views=cache.stage_views(lid, 0), n=self.E,
                alphas=cache.alphas_for_layer(lid), is_prefill=True,
            )

        t_copy = _time(copy, self.reps, sync=self.sync)
        t_gemm = _time(gemm, self.reps, sync=self.sync)
        return max(t_copy, t_gemm) if cache.prefill_overlap else t_copy + t_gemm

    def time_hybrid(self, tokens: int, q16: int) -> float:
        cache, lid = self.cache, self.layer.layer_id
        cache.adaptive.policy_q16[0] = pack_policy(q16, ADAPTIVE_MIN_FETCH)
        x, w, _ = self._chunk(tokens)
        routes = [torch.from_numpy(_chunk_routes(self.rng, tokens, self.k, self.E)).to(self.device) for _ in range(8)]
        step = {"i": 0}

        def run():
            step["i"] += 1
            self.layer._hybrid_routed(cache, x.clone(), w, routes[step["i"] % len(routes)].clone(), 0)

        return _time(run, self.reps, warmup=4, sync=self.sync)


def profile_prefill(layer, cache, executor, sizes=PREFILL_SIZES, reps: int = 5, log=None, sync=None) -> PrefillPlan:
    """Per chunk size, the per-layer seconds of streaming vs hybrid at a few fetch fractions."""
    prof = PrefillProfiler(layer, cache, executor, reps, sync=sync)
    points = []
    for tokens in [n for n in sizes if n <= executor.max_tokens]:
        t0 = time.perf_counter()
        stream = prof.time_stream(tokens)
        hybrid = {q: prof.time_hybrid(tokens, q) for q in PREFILL_Q16}
        points.append(PrefillPoint(tokens, stream, hybrid))
        if log:
            best_q, best_t = points[-1].best()
            log(
                f"adaptive MoE policy: prefill {tokens} tokens/layer: stream {stream * 1e3:.2f} ms, "
                f"hybrid {min(hybrid.values()) * 1e3:.2f} ms -> {'stream' if best_q is None else f'hybrid q={best_q / 65536:.2f}'} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
    cache.reset()
    return PrefillPlan(points)


def _slowest_rank(pts: dict[str, list], reduce_max) -> dict[str, list]:
    """Every anchor's time replaced by the slowest TP rank's: a layer's all_reduce waits for the last rank's CPU pool."""
    keys = sorted(pts)
    t = torch.tensor([p[2] for k in keys for p in pts[k]], dtype=torch.float64)
    reduce_max(t)
    out, i = {}, 0
    for k in keys:
        out[k] = [(a, b, float(t[i + j])) for j, (a, b, _) in enumerate(pts[k])]
        i += len(pts[k])
    return out


def profile_cost_table(layer, cache, executor, batch_sizes: list[int], reps: int = 12, log=None, sync=None,
                       reduce_max=None) -> CostTable:
    """``reduce_max``: an in-place all_reduce(MAX) over the TP ranks; every rank then keeps the slowest rank's times."""
    prof = LayerProfiler(layer, cache, executor, reps, sync=sync)
    table = CostTable(executor.top_k, cache.num_experts, {"layer": layer.layer_id, "reps": reps})
    for bs in batch_sizes:
        t0 = time.perf_counter()
        table.anchors[bs] = prof.profile_batch(bs)
        if reduce_max is not None:
            table.anchors[bs] = _slowest_rank(table.anchors[bs], reduce_max)
        if log:
            log(f"adaptive MoE policy: profiled batch size {bs} in {time.perf_counter() - t0:.1f}s")
    cache.reset()
    return table


def heldout_wape(layer, cache, executor, table: CostTable, bs: int, samples: int = 16, reps: int = 12, seed: int = 1) -> dict[str, float]:
    """Weighted absolute percentage error of the table on (L, U) points it was not fitted on."""
    prof = LayerProfiler(layer, cache, executor, reps, seed)
    rng = np.random.default_rng(seed)
    costs = table.costs(bs)
    max_u = min(cache.num_experts, bs * executor.top_k)
    err = {"cpu_idle": [0.0, 0.0], "gpu": [0.0, 0.0]}
    for _ in range(samples):
        u = int(rng.integers(1, max_u + 1))
        lo, hi = u, min(bs * executor.top_k, u * bs)
        l = int(rng.integers(lo, hi + 1))
        for name, fn, model in (("cpu_idle", prof.time_cpu, costs.cpu_idle), ("gpu", prof.time_gpu, costs.gpu)):
            t = fn(bs, l, u)
            err[name][0] += abs(model(np.array([l]), np.array([u]))[0] - t)
            err[name][1] += t
    cache.reset()
    return {k: a / b for k, (a, b) in err.items()}


def diagnose_prefill(layer, cache, executor, tokens: int, skew: float, log) -> None:
    """Dev aid (FREETOKEN_PREFILL_DIAG=1): where the time of one hybrid prefill layer goes, for uniform vs skewed routing."""
    prof = PrefillProfiler(layer, cache, executor, 5)
    rng = np.random.default_rng(1)
    E, k, lid = prof.E, prof.k, layer.layer_id
    weights = 1.0 / (np.arange(E) + 1.0) ** skew
    weights = weights[rng.permutation(E)]
    probs = weights / weights.sum()

    def routes():
        if skew == 0:
            return _chunk_routes(rng, tokens, k, E)
        g = rng.gumbel(size=(tokens, E)) + np.log(probs)
        return np.argsort(-g, axis=1)[:, :k].astype(np.int32)

    cache.adaptive.policy_q16[0] = pack_policy(16384, ADAPTIVE_MIN_FETCH)
    x = prof._hidden(tokens)
    w = torch.rand(tokens, k, dtype=torch.float32, device=prof.device)
    sets = [torch.from_numpy(routes()).to(prof.device) for _ in range(12)]
    ex = cache.cpu_executor
    for i in range(6):  # warm the slot cache with this routing
        layer._hybrid_routed(cache, x.clone(), w, sets[i].clone(), 0)
    torch.cuda.synchronize()
    clamp = not layer.skips_inactive_slots
    out = {"ensure": [], "cpu": [], "copy": [], "gemm": [], "misses": [], "fetched": [], "cpu_routes": []}
    for i in range(6, 12):
        ids = sets[i].clone()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        ev[0].record()
        slots, gw, cpu_ids = cache.ensure_experts_hybrid(lid, ids, w, clamp=clamp, policy_row=0)
        ev[1].record()
        pending = ex.decode_submit(lid, x, w, cpu_ids)
        res = ex.decode_sync(pending)  # serialized here so the CPU time is visible on its own
        ev[2].record()
        cache.copy_missing()
        ev[3].record()
        layer._expert_gemm(cache, x, gw, slots, views=cache.pool_bank_views(lid), n=None, alphas=cache.alphas_for_slots(lid), is_prefill=False)
        ev[4].record()
        ev[4].synchronize()
        out["ensure"].append(ev[0].elapsed_time(ev[1]))
        out["cpu"].append(ev[1].elapsed_time(ev[2]))
        out["copy"].append(ev[2].elapsed_time(ev[3]))
        out["gemm"].append(ev[3].elapsed_time(ev[4]))
        out["misses"].append(int(cache.num_missing_full.item()))
        out["fetched"].append(int(cache.num_indices.item()))
        out["cpu_routes"].append(int((cpu_ids >= 0).sum().item()))
    med = {k_: statistics.median(v) for k_, v in out.items()}
    log(
        f"prefill diag {tokens} tokens skew={skew}: ensure {med['ensure']:.2f} ms, cpu {med['cpu']:.2f} ms ({med['cpu_routes']:.0f} routes), "
        f"copy {med['copy']:.2f} ms ({med['fetched']:.0f} of {med['misses']:.0f} missing experts), gemm {med['gemm']:.2f} ms"
    )
    cache.reset()
