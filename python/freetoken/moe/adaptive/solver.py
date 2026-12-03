"""Asynchronous fetch-fraction solver (AdaOffload Sec. 3.4, Eq. 3).

Each sampled decode forward gives, per layer, every expert's route load and which experts
missed, in the order the kernel would fetch them. For a candidate q the kernel fetches
``F = round(M * q)`` of a layer's M misses, so the solver can rebuild the GPU / CPU split a
q would have produced from the same sample, price it with the cost table, and keep the q
with the lowest summed layer time. It touches no CUDA state; the engine copies the result
to the device policy table at a forward boundary.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from freetoken.moe.adaptive.buffers import HYBRID_FETCH_BY_LOAD, Q_ONE
from freetoken.moe.adaptive.cost_model import CostTable

Q_STEPS = 64


def q_grid() -> np.ndarray:
    return (np.arange(Q_STEPS + 1) * (Q_ONE // Q_STEPS)).astype(np.int64)


def fetch_count(missing: np.ndarray, q16: int, min_fetch: int = 0) -> np.ndarray:
    """The expert count the ensure kernel fetches for ``missing`` misses at fraction ``q16``."""
    return np.maximum((missing * np.asarray(q16, dtype=np.int64) + (Q_ONE >> 1)) >> 16, np.minimum(missing, min_fetch))


@dataclass
class LayerSample:
    """One sample reduced to per-layer arrays; ``cum[n, f]`` is the route load of the first f misses."""

    cum: np.ndarray  # [N, Kmax + 1]
    misses: np.ndarray  # [N]
    hit_load: np.ndarray  # [N]
    hit_uniq: np.ndarray  # [N]
    order: np.ndarray | None = None  # [N, Kmax] expert ids of the misses in fetch order, -1 padded
    load_ord: np.ndarray | None = None  # [N, Kmax] their route loads
    active: np.ndarray | None = None  # [N, E] experts that had a route this step


def reduce_sample(load: np.ndarray, rec: np.ndarray, by_load: bool | None = None) -> LayerSample:
    """``load`` [L, E] route counts, ``rec`` [L, E] recency (-2 = not missing) -> LayerSample."""
    num_layers, num_experts = load.shape
    if by_load is None:
        by_load = HYBRID_FETCH_BY_LOAD  # same order the kernel fetches in
    missing = rec >= -1
    hit = (load > 0) & ~missing
    misses = missing.sum(axis=1)
    kmax = int(misses.max()) if misses.size else 0
    cum = np.zeros((num_layers, kmax + 1), dtype=np.int64)
    order_ids = np.full((num_layers, kmax), -1, dtype=np.int32)
    load_ord = np.zeros((num_layers, kmax), dtype=np.int64)
    ids = np.arange(num_experts)
    for l in range(num_layers):
        idx = np.nonzero(missing[l])[0]
        if idx.size:
            keys = (ids[idx], -rec[l, idx]) + ((-load[l, idx],) if by_load else ())
            order = idx[np.lexsort(keys)]
            cum[l, 1 : idx.size + 1] = np.cumsum(load[l, order])
            cum[l, idx.size + 1 :] = cum[l, idx.size]
            order_ids[l, : idx.size] = order
            load_ord[l, : idx.size] = load[l, order]
    return LayerSample(
        cum, misses.astype(np.int64), (load * hit).sum(axis=1).astype(np.int64), hit.sum(axis=1).astype(np.int64),
        order_ids, load_ord, load > 0,
    )


def reuse_credit(sample: LayerSample, freq: np.ndarray, per_route: float) -> np.ndarray:
    """``credit[n, f]``: CPU seconds per step that fetching the first f misses of layer n would save later, expecting each
    expert to be active with probability ``freq[n, e]`` and to bring its route load again. The one-step cost model cannot
    see this; without it the solver never pays a fetch for a step that is not the one being priced."""
    n = sample.misses.shape[0]
    f = freq[np.arange(n)[:, None], np.maximum(sample.order, 0)]
    gain = np.where(sample.order >= 0, f * sample.load_ord * per_route, 0.0)
    return np.concatenate([np.zeros((n, 1)), np.cumsum(gain, axis=1)], axis=1)


def estimate_steps(
    table: CostTable, bs: int, sample: LayerSample, q16: np.ndarray, min_fetch: int = 0, credit: np.ndarray | None = None,
    reuse_weight: float = 0.0,
) -> np.ndarray:
    """Summed layer seconds of one sampled step had it run at each fraction in ``q16`` (one value per fraction), less
    ``reuse_weight`` times the later CPU time the fetched experts would save (``credit``, see ``reuse_credit``)."""
    n = sample.misses.shape[0]
    rows = np.arange(n)[None, :]
    f = fetch_count(sample.misses[None, :], np.asarray(q16, dtype=np.int64)[:, None], min_fetch)  # [Q, N]
    lf = sample.cum[rows, f]
    lmiss = sample.cum[np.arange(n), sample.misses][None, :]
    lc, uc = lmiss - lf, sample.misses[None, :] - f
    lg, ug = sample.hit_load[None, :] + lf, sample.hit_uniq[None, :] + f
    cost = table.costs(bs).layer_time(lc, uc, lg, ug, f).sum(axis=1)
    if credit is not None and reuse_weight:
        cost = cost - reuse_weight * credit[rows, f].sum(axis=1)
    return cost


def estimate_step(table: CostTable, bs: int, sample: LayerSample, q16: int, min_fetch: int = 0) -> float:
    """Summed layer seconds of one sampled step had it run at fetch fraction ``q16``."""
    return float(estimate_steps(table, bs, sample, np.array([q16]), min_fetch)[0])


def best_q16(
    table: CostTable, bs: int, samples: list[LayerSample], min_fetch: int = 0, reuse_weight: float = 0.0
) -> tuple[int, float]:
    grid = q_grid()
    cost = np.zeros(len(grid))
    freq = per_route = None
    if reuse_weight and samples and samples[0].order is not None:
        freq = np.mean([s.active for s in samples], axis=0)  # [N, E] share of the window's samples each expert was active in
        per_route = table.costs(bs).cpu_per_route()
    for s in samples:
        credit = reuse_credit(s, freq, per_route) if freq is not None else None
        cost += estimate_steps(table, bs, s, grid, min_fetch, credit, reuse_weight)
    cost /= max(len(samples), 1)
    i = int(np.argmin(cost))
    return int(grid[i]), float(cost[i])


class PolicySolver:
    """Keeps a window of samples per padded batch size and re-solves on every new one."""

    def __init__(self, table: CostTable, window: int = 8, min_fetch: int = 0, reuse_weight: float = 0.0) -> None:
        self.table = table
        self.reuse_weight = reuse_weight
        self.min_fetch = min_fetch
        self.floors: dict[int, int] = {}  # per batch size, overriding min_fetch (set by the floor selector)
        self.window = window
        self._samples: dict[int, deque] = {}
        self._q: dict[int, int] = {}
        self._lock = threading.Lock()
        self._inbox: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="moe-policy-solver", daemon=True)
        self.solve_seconds = 0.0
        self.solves = 0
        self._thread.start()

    def submit(self, bs: int, load: np.ndarray, rec: np.ndarray) -> None:
        self._inbox.put((bs, load, rec))

    def snapshot(self) -> dict[int, int]:
        with self._lock:
            return dict(self._q)

    def close(self) -> None:
        self._inbox.put(None)
        self._thread.join(timeout=5)

    def _run(self) -> None:
        import time

        while (item := self._inbox.get()) is not None:
            bs, load, rec = item
            window = self._samples.setdefault(bs, deque(maxlen=self.window))
            window.append(reduce_sample(load, rec))
            t0 = time.perf_counter()
            q16, _ = best_q16(self.table, bs, list(window), self.floors.get(bs, self.min_fetch), self.reuse_weight)
            self.solve_seconds += time.perf_counter() - t0
            self.solves += 1
            with self._lock:
                self._q[bs] = q16
