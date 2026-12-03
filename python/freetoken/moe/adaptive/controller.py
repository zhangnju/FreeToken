"""Runtime glue of the adaptive hybrid backend: samples routing, feeds the solver, applies its q."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque

import torch

from freetoken.moe.adaptive.buffers import ADAPTIVE_REUSE, FLOOR_SHIFT, pack_policy
from freetoken.moe.adaptive.floor_select import PolicyTuner
from freetoken.moe.adaptive.prefill_select import PrefillSelector
from freetoken.moe.adaptive.solver import PolicySolver
from freetoken.moe.offload_kernels import ADAPTIVE_MIN_FETCH


FLOOR_SYNC_STEPS = 64  # decode steps between the ranks' agreement on the floor

# Cost-model diagnostics. FREETOKEN_ADAPTIVE_FORCE_Q16 runs every decode batch size at that fetch fraction (the solver
# still samples and solves; its answer is only logged). FREETOKEN_ADAPTIVE_DIAG=<file> times every sampled decode forward
# and appends one JSON line per sample: batch size, the fraction and floor it ran at, the model's summed MoE layer
# seconds for that very step (``pred``) and the forward's measured seconds (``meas``). Across fractions, meas - pred
# should stay a constant (the non-MoE part of the forward) if the cost table is right.
_FORCE_Q16 = int(os.environ["FREETOKEN_ADAPTIVE_FORCE_Q16"]) if os.environ.get("FREETOKEN_ADAPTIVE_FORCE_Q16") else None
_DIAG_PATH = os.environ.get("FREETOKEN_ADAPTIVE_DIAG") or None


class AdaptiveController:
    """Called by the engine around every decode forward.

    ``before_forward`` copies the solver's latest fetch fractions into the device policy
    table (the captured graphs read it on replay, so no recapture) and, every ``interval``
    decode steps, arms one ring slot of the kernel's routing record. ``after_forward`` queues
    that slot's async copy to pinned host memory; a collector thread waits for it and hands it
    to the solver, so the serving thread never blocks on either."""

    def __init__(
        self, cache, table, interval: int = 16, window: int = 8, ring: int = 4, log=None, max_prefill_hybrid_tokens: int = 0,
        tp_rank: int = 0, tp_size: int = 1, tp_group=None,
    ) -> None:
        self.cache = cache
        self._log = log
        self.interval = max(1, interval)
        self.solver = PolicySolver(table, window, ADAPTIVE_MIN_FETCH, ADAPTIVE_REUSE)
        self.prefill = None if table.prefill is None else PrefillSelector(table.prefill, max_prefill_hybrid_tokens, log)
        self._prefill_run = None
        # An explicit FREETOKEN_ADAPTIVE_MIN_FETCH pins the floor; otherwise it is measured (floor_select.py).
        self._floor = ADAPTIVE_MIN_FETCH  # prefill rows and batch sizes not yet measured
        self._floors: dict[int, int] = {}  # per padded batch size, once measured
        self._scales: dict[int, float] = {}  # likewise: the factor on the solver's fraction
        self._base_q16: dict[int, int] = {}  # the solver's fraction per batch size, before the scale
        self._pinned_floor = "FREETOKEN_ADAPTIVE_MIN_FETCH" in os.environ
        self.floor_sel: dict[int, PolicyTuner] = {}  # one per padded batch size: a step's cost depends on it
        self._step_run = None
        self._tp_rank, self._tp_size, self._tp_group = tp_rank, tp_size, tp_group
        self._ad = cache.adaptive
        shape = self._ad.instr_load.shape[1:]
        self._load = [torch.empty(shape, dtype=torch.int32).pin_memory() for _ in range(ring)]
        self._rec = [torch.empty(shape, dtype=torch.int64).pin_memory() for _ in range(ring)]
        self._free = deque(range(ring))
        self._armed: int | None = None
        self._steps = 0
        self._applied: dict[int, int] = {}
        self._packed: dict[int, int] = {}  # host mirror of the policy rows written so far (diagnostics)
        self._diag_run = None
        self._done: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._collector = threading.Thread(target=self._collect, name="moe-policy-collector", daemon=True)
        self._collector.start()

    def before_forward(self, batch) -> None:
        if batch.is_prefill and self.prefill is not None:
            tokens = int(batch.input_ids.numel())
            bucket, q16 = self._choose_prefill(tokens)
            self.cache.prefill_hybrid_q16 = q16
            if q16 is not None and self._applied.get(0) != q16:
                self._ad.policy_q16[0] = pack_policy(q16, self._floor)  # row 0 is no batch size: the prefill chunk's fraction
                self._applied[0] = q16
            if bucket is not None and self._tp_rank == 0:  # only rank 0 learns: the others follow its choice
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                self._prefill_run = (bucket, q16 is not None, tokens, start)
        if not batch.is_decode:
            return
        for bs, q16 in self.solver.snapshot().items():
            if self._applied.get(bs) != q16 and bs < self._ad.policy_q16.numel():
                self._base_q16[bs] = q16
                run_q16 = _FORCE_Q16 if _FORCE_Q16 is not None else round(q16 * self._scales.get(bs, 1.0))
                self._packed[bs] = pack_policy(run_q16, self._floors.get(bs, self._floor))
                self._ad.policy_q16[bs] = self._packed[bs]
                self._applied[bs] = q16
                if self._log:
                    self._log(f"adaptive MoE policy: batch size {bs} fetches {q16 / 65536:.1%} of misses"
                              + (f" (forced to {_FORCE_Q16 / 65536:.1%})" if _FORCE_Q16 is not None else ""))
        if _FORCE_Q16 is not None and batch.padded_size not in self._packed and batch.padded_size < self._ad.policy_q16.numel():
            bs = batch.padded_size  # before the solver's first answer the row holds the start fraction: force it now
            self._packed[bs] = pack_policy(_FORCE_Q16, self._floors.get(bs, self._floor))
            self._ad.policy_q16[bs] = self._packed[bs]
        self._steps += 1
        if not self._pinned_floor:
            if self._steps % FLOOR_SYNC_STEPS == 1:
                self._sync_floors()
            if self._tp_rank == 0:  # only rank 0 measures: the others follow its choice
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                self._step_run = (start, batch.padded_size, int(batch.input_ids.numel()))
        if self._steps % self.interval == 0:
            with self._lock:
                slot = self._free.popleft() if self._free else None
            if slot is not None:
                self._ad.instr_idx.fill_(slot)
                self._armed = slot
                if _DIAG_PATH and batch.padded_size in self._packed:
                    start = torch.cuda.Event(enable_timing=True)
                    start.record()
                    self._diag_run = (start, self._packed[batch.padded_size])

    def _sync_floors(self) -> None:
        """Every rank applies rank 0's floors and scales at the same step, so the ranks fetch alike."""
        msg = [{bs: (t.floor, t.scale) for bs, t in list(self.floor_sel.items())} if self._tp_rank == 0 else None]
        if self._tp_size > 1:
            torch.distributed.broadcast_object_list(msg, src=0, group=self._tp_group)
        for bs, (floor, scale) in msg[0].items():
            if bs >= self._ad.policy_q16.numel() or (self._floors.get(bs, self._floor), self._scales.get(bs, 1.0)) == (floor, scale):
                continue
            self._floors[bs], self._scales[bs] = floor, scale
            self.solver.floors[bs] = floor
            q16 = self._base_q16.get(bs)
            if q16 is None:  # the solver has not spoken for this batch size: the row still holds the start fraction
                q16 = int(self._ad.policy_q16[bs]) & ((1 << FLOOR_SHIFT) - 1)
                self._base_q16[bs] = q16
            if _FORCE_Q16 is not None:
                q16, scale = _FORCE_Q16, 1.0
            self._packed[bs] = pack_policy(round(q16 * scale), floor)
            self._ad.policy_q16[bs] = self._packed[bs]

    def _choose_prefill(self, tokens: int) -> tuple[int | None, int | None]:
        """Rank 0 picks and every rank runs the same way: the ranks meet in an all_reduce per layer, so a rank that
        streams while the others run hybrid would only make them wait. The broadcast costs about 0.4 ms (measured
        on a TP2 host), against a chunk's 140 ms and more."""
        if self._tp_size == 1:
            return self.prefill.choose(tokens)
        if not self.prefill.eligible(tokens):
            return None, None  # same answer on every rank: skip the broadcast on the big chunks
        choice = [self.prefill.choose(tokens) if self._tp_rank == 0 else None]
        torch.distributed.broadcast_object_list(choice, src=0, group=self._tp_group)
        return choice[0]

    def after_forward(self, batch) -> None:
        if self._prefill_run is not None:
            bucket, hybrid, tokens, start = self._prefill_run
            self._prefill_run = None
            end = torch.cuda.Event(enable_timing=True, blocking=True)  # a blocking wait sleeps; a spinning one would take a core from the pool for the whole forward
            end.record()
            self._done.put(("prefill", start, end, bucket, hybrid, tokens))
        if self._step_run is not None:
            start, bs, tokens = self._step_run
            self._step_run = None
            end = torch.cuda.Event(enable_timing=True, blocking=True)
            end.record()
            self._done.put(("step", start, end, bs, tokens))
        slot, self._armed = self._armed, None
        if slot is None:
            return
        diag, self._diag_run = self._diag_run, None
        if diag is not None:
            end = torch.cuda.Event(enable_timing=True, blocking=True)
            end.record()
            diag = (*diag, end)
        self._ad.instr_idx.fill_(-1)
        self._load[slot].copy_(self._ad.instr_load[slot], non_blocking=True)
        self._rec[slot].copy_(self._ad.instr_rec[slot], non_blocking=True)
        done = torch.cuda.Event(blocking=True)
        done.record()
        self._done.put((done, slot, batch.padded_size, diag))

    def _collect(self) -> None:
        while (item := self._done.get()) is not None:
            if item[0] == "step":
                _, start, end, bs, tokens = item
                end.synchronize()
                sel = self.floor_sel.get(bs)
                if sel is None:
                    sel = self.floor_sel[bs] = PolicyTuner(floors=(ADAPTIVE_MIN_FETCH, 0, 2), log=(lambda m, bs=bs: self._log(f"batch size {bs}: {m}")) if self._log else None)
                sel.record(tokens, start.elapsed_time(end) / 1e3)
                continue
            if item[0] == "prefill":
                _, start, end, bucket, hybrid, tokens = item
                end.synchronize()
                self.prefill.record(bucket, hybrid, tokens, start.elapsed_time(end) / 1e3)
                continue
            done, slot, bs, diag = item
            done.synchronize()
            load, rec = self._load[slot].numpy().copy(), self._rec[slot].numpy().copy()
            if diag is not None:
                self._write_diag(bs, load, rec, *diag)
            self.solver.submit(bs, load, rec)
            with self._lock:
                self._free.append(slot)

    def _write_diag(self, bs, load, rec, start, packed, end) -> None:
        import json

        from freetoken.moe.adaptive.solver import estimate_step, reduce_sample

        q16, floor = packed & ((1 << FLOOR_SHIFT) - 1), packed >> FLOOR_SHIFT
        sample = reduce_sample(load, rec)
        pred = estimate_step(self.solver.table, bs, sample, q16, floor)
        with open(_DIAG_PATH, "a") as f:
            f.write(json.dumps({"bs": bs, "q16": q16, "floor": floor, "pred": pred, "meas": start.elapsed_time(end) / 1e3,
                                "misses": int(sample.misses.sum()), "rank": self._tp_rank}) + "\n")

    def close(self) -> None:
        self._done.put(None)
        self._collector.join(timeout=5)
        self.solver.close()
