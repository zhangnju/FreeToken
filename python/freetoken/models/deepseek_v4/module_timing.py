"""Diagnostic: per-module GPU time of the DeepSeek-V4 decode step (eager only).

Enabled by ``FREETOKEN_MODULE_TIMING=<path>`` (``{rank}`` in the path is replaced by the TP rank). Wraps the decode
path's methods with CUDA event pairs plus host timers; every ``FREETOKEN_MODULE_TIMING_EVERY`` (50) decode steps of one
batch size it appends a JSON line: per-category GPU ms per step (events nest: ``attn`` contains ``compressor``,
``indexer``, ``attend``, ``wo``...; ``moe`` contains ``gate``, ``shared``, ``routed``, ``allreduce``), the step's
GPU elapsed and the host time spent issuing it. Under CUDA graphs the same regions are captured as external event nodes
(one set per captured batch size) and read back after each replay (one host sync per replay); those rows have
``"graph": true`` and their ``*_host`` times are meaningless.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import torch

_PATH = os.environ.get("FREETOKEN_MODULE_TIMING", "")
_ENG_PATH = os.environ.get("FREETOKEN_ENGINE_TIMING", "")  # engine-level GPU idle between forward batches only: no per-replay sync, no module wrappers
_EVERY = int(os.environ.get("FREETOKEN_MODULE_TIMING_EVERY", "50"))

_active = False
_pending: list = []  # (bs, step_start, step_end, host_s, [(cat, ev0, ev1, host_s)])
_cur: list | None = None
_acc: dict = defaultdict(lambda: defaultdict(float))
_cnt: dict = defaultdict(int)
_pool: list = []
_capturing = False
_stack: list = []  # open timing regions (innermost last); op counting attributes launches to the innermost
_OPCOUNT = os.environ.get("FREETOKEN_OP_COUNT", "")
_graphs: dict = {}  # captured batch size -> (step_start, step_end, regions), external events baked into the graph


def _ev():
    if _capturing:
        return torch.cuda.Event(enable_timing=True, external=True)
    return _pool.pop() if _pool else torch.cuda.Event(enable_timing=True)


def _wrap(cls, name, cat):
    orig = getattr(cls, name)

    def wrapper(*a, **k):
        if not _active or _cur is None:
            return orig(*a, **k)
        e0 = _ev(); e0.record(); h0 = time.perf_counter()
        _stack.append(cat)
        try:
            out = orig(*a, **k)
        finally:
            _stack.pop()
        e1 = _ev(); e1.record()
        _cur.append((cat, e0, e1, time.perf_counter() - h0))
        return out

    setattr(cls, name, wrapper)


def _account(key, s0, s1, host, regions, recycle: bool):
    s1.synchronize()
    acc = _acc[key]
    acc["step"] += s0.elapsed_time(s1)
    acc["step_host"] += host * 1e3
    for cat, e0, e1, h in regions:
        acc[cat] += e0.elapsed_time(e1)
        acc[cat + "_host"] += h * 1e3
        if recycle:
            _pool.extend((e0, e1))
    if recycle:
        _pool.extend((s0, s1))
    _cnt[key] += 1
    if _cnt[key] == _EVERY:
        from freetoken.distributed import get_tp_info

        rank = get_tp_info().rank
        bs, graph = key
        row = {"bs": bs, "graph": graph, "rank": rank, "steps": _EVERY,
               **{k: round(v / _EVERY, 3) for k, v in sorted(acc.items())}}
        with open(_PATH.replace("{rank}", str(rank)), "a") as f:
            f.write(json.dumps(row) + "\n")
        _acc.pop(key); _cnt.pop(key)


def _drain(block: bool):
    while _pending and (block or _pending[0][2].query()):
        bs, s0, s1, host, regions = _pending.pop(0)
        _account((bs, False), s0, s1, host, regions, recycle=True)


_VIEW_OPS = {"view", "reshape", "expand", "select", "slice", "unflatten", "transpose", "permute", "t", "squeeze", "unsqueeze", "as_strided",
             "_unsafe_view", "detach", "alias", "view_as_real", "view_as_complex", "flatten", "split", "unbind", "chunk", "narrow",
             "expand_as", "view_as", "lift_fresh", "_to_copy_view"}


def _op_counter():
    """(context manager, counts): every non-view aten op and every triton launch of one decode capture, by innermost region."""
    from collections import Counter

    from torch.utils._python_dispatch import TorchDispatchMode

    counts = {"aten": defaultdict(Counter), "triton": defaultdict(Counter)}

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            out = func(*args, **(kwargs or {}))
            if name not in _VIEW_OPS:
                # count the ops that launch work: in-place ops, and ops whose result owns new storage (a no-op ``.to`` / ``.contiguous``
                # hands back an alias of its input and launches nothing)
                if name.endswith("_"):
                    launched = True
                else:
                    in_ptrs = set()
                    for a in torch.utils._pytree.tree_leaves((args, kwargs)):
                        if isinstance(a, torch.Tensor):
                            in_ptrs.add(a.untyped_storage().data_ptr())
                    outs = [o for o in torch.utils._pytree.tree_leaves(out) if isinstance(o, torch.Tensor)]
                    launched = any(o.untyped_storage().data_ptr() not in in_ptrs for o in outs) or not outs
                if launched:
                    counts["aten"][_stack[-1] if _stack else "other"][name] += 1
            return out

    return Mode(), counts


def install() -> None:
    from freetoken.attention.dsv4_sparse import DSV4SparseAttnBackend
    from freetoken.distributed.impl import DistributedCommunicator

    from .attention import Attention
    from .compress import Compressor, Indexer
    from .model import Block, Transformer
    from .moe import MoE, DSV4OffloadMoELayer, Expert, Gate

    for cls, name, cat in [
        (Block, "hc_pre", "hc_pre"), (Block, "hc_post", "hc_post"),
        (Attention, "decode_step", "attn"), (Compressor, "decode_step", "compressor"),
        (Indexer, "decode_step", "indexer"), (DSV4SparseAttnBackend, "attend", "attend"),
        (DSV4SparseAttnBackend, "store_window", "store_window"), (Attention, "_wo", "wo"),
        (MoE, "forward", "moe"), (Gate, "forward", "gate"), (Expert, "forward", "shared"),
        (DSV4OffloadMoELayer, "routed_forward", "routed"), (DistributedCommunicator, "all_reduce", "allreduce"),
        (Transformer, "hc_head", "head"),
    ]:
        _wrap(cls, name, cat)

    orig_decode = Transformer.decode

    def decode(self, input_ids, pos, cmp_stage_cap):
        global _active, _cur, _capturing
        if torch.cuda.is_current_stream_capturing():
            _capturing, _active, _cur = True, True, []
            try:
                s0 = _ev(); s0.record()
                if _OPCOUNT:
                    import triton.runtime.jit as tjit

                    mode, counts = _op_counter()
                    run0 = tjit.JITFunction.run

                    def counted(self_, *a, **k):
                        counts["triton"][_stack[-1] if _stack else "other"][getattr(self_.fn, "__name__", "?")] += 1
                        return run0(self_, *a, **k)

                    tjit.JITFunction.run = counted
                    try:
                        with mode:
                            out = orig_decode(self, input_ids, pos, cmp_stage_cap)
                    finally:
                        tjit.JITFunction.run = run0
                    bs = int(input_ids.size(0))
                    with open(_OPCOUNT, "a") as f:
                        f.write(json.dumps({"bs": bs, "aten": {r: dict(c) for r, c in counts["aten"].items()},
                                            "triton": {r: dict(c) for r, c in counts["triton"].items()}}) + "\n")
                else:
                    out = orig_decode(self, input_ids, pos, cmp_stage_cap)
                s1 = _ev(); s1.record()
                _graphs[int(input_ids.size(0))] = (s0, s1, _cur)
            finally:
                _capturing, _active, _cur = False, False, None
            return out
        _drain(block=len(_pending) > 4)
        s0 = _ev(); s0.record(); h0 = time.perf_counter()
        _active, _cur = True, []
        try:
            out = orig_decode(self, input_ids, pos, cmp_stage_cap)
        finally:
            _active = False
        s1 = _ev(); s1.record()
        _pending.append((int(input_ids.size(0)), s0, s1, time.perf_counter() - h0, _cur))
        _cur = None
        return out

    Transformer.decode = decode

    from freetoken.engine.graph import GraphRunner

    orig_replay = GraphRunner.replay

    last = {}  # padded size -> perf_counter at the previous replay entry

    def replay(self, batch):
        t0 = time.perf_counter()
        out = orig_replay(self, batch)
        g = _graphs.get(batch.padded_size)
        if g is not None:
            key = (batch.padded_size, True)
            prev = last.get(batch.padded_size)
            # wall: time between consecutive replays of this size (whole engine step: sampling, scheduling, CPU MoE,
            # host sync); only counted for back-to-back decode steps (< 2 s apart)
            if prev is not None and t0 - prev < 2.0:
                _acc[key]["wall"] += (t0 - prev) * 1e3
                _acc[key]["wall_n"] += 1
            last[batch.padded_size] = t0
            _account(key, g[0], g[1], 0.0, g[2], recycle=False)
        return out

    GraphRunner.replay = replay


if _PATH:
    install()

# --- engine-level accounting: where the wall clock goes (decode graph steps vs prefill/eager steps vs host gaps) ---
_eng_pending: list = []  # (phase, graph, e0, e1, host_s, gap_s, prev_e1)
_eng_prev_e1 = None
_eng_acc: dict = defaultdict(lambda: defaultdict(float))
_eng_n = 0
_eng_last_exit = None
_ENG_EVERY = int(os.environ.get("FREETOKEN_ENGINE_TIMING_EVERY", "200"))


def _eng_flush(block: bool):
    global _eng_n
    while _eng_pending and (block or _eng_pending[0][3].query()):
        phase, graph, e0, e1, host, gap, prev = _eng_pending.pop(0)
        e1.synchronize()
        a = _eng_acc[(phase, graph)]
        a["n"] += 1; a["gpu_ms"] += e0.elapsed_time(e1); a["host_ms"] += host * 1e3; a["gap_ms"] += gap * 1e3
        if prev is not None:
            a["gpu_idle_ms"] += prev.elapsed_time(e0)  # stream timeline: time the GPU sat between the previous batch's end and this one's start
        _eng_n += 1
        if _eng_n % _ENG_EVERY == 0:
            from freetoken.distributed import get_tp_info

            rank = get_tp_info().rank
            with open((_ENG_PATH or _PATH).replace("{rank}", f"{rank}_engine"), "a") as f:
                f.write(json.dumps({f"{k[0]}/{'graph' if k[1] else 'eager'}": {m: round(v, 1) for m, v in d.items()}
                                    for k, d in _eng_acc.items()}) + "\n")
            _eng_acc.clear()


def install_engine() -> None:
    from freetoken.engine.engine import Engine

    orig = Engine.forward_batch

    def forward_batch(self, batch, args):
        global _eng_last_exit, _eng_prev_e1
        t0 = time.perf_counter()
        gap = 0.0 if _eng_last_exit is None else min(t0 - _eng_last_exit, 5.0)
        _eng_flush(block=len(_eng_pending) > 8)
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        try:
            return orig(self, batch, args)
        finally:
            e1 = torch.cuda.Event(enable_timing=True); e1.record()
            t1 = time.perf_counter()
            _eng_pending.append((getattr(batch, "phase", "?"), self.graph_runner.can_use_cuda_graph(batch), e0, e1, t1 - t0, gap, _eng_prev_e1))
            _eng_prev_e1 = e1
            _eng_last_exit = t1

    Engine.forward_batch = forward_batch


if _PATH or _ENG_PATH:
    install_engine()
