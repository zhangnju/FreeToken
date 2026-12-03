"""Heterogeneous TP with the CPU parallelism decoupled from the GPU's (FREETOKEN_HTP_DECOUPLE=1).

Under TP every rank holds only its 1/TP slice of each expert's intermediate dim. Splitting the CPU work the same
way gives each rank a small pool over very narrow experts, which measured ~27% less work per core than one pool
over full-width experts (Qwen3.8, 4 x R9700). Here TP rank 0 runs one pool on every allowed core and computes the
CPU-assigned routes for all ranks; the other ranks contribute zero for those routes, so the per-layer all_reduce
still sums each expert exactly once.

Rank 0 reads every rank's slice in place: the banks live in memfds (host_banks.set_shared_banks), and rank 0 maps
the TP slices of each (role, layer) back to back, slice-major. The nvfp4 CPU kernel then walks a full-width expert
across the slices (``slices`` / ``slice_experts`` options): a gate or up row comes from the slice that owns it, and a
down row's dot product runs over every slice's stretch of K. Each route is computed once at the full width, which
keeps the per-item work as large as on one GPU.

Every rank must agree on which routes the CPU takes: they do as long as each rank's split is a function of the same
inputs (static fetch policy; the replicated router and the all_reduce-identical hidden states).
"""

from __future__ import annotations

import ctypes
import mmap
import os
from types import SimpleNamespace

import torch

from freetoken.moe import host_banks

_PAGE = mmap.PAGESIZE
_MIN_RANK_CORES = 4


def _libc_mmap():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    return libc.mmap


def _map_back_to_back(parts: list[tuple[str, int]]) -> int:
    """Map each ``(path, nbytes)`` file read-only, one after another in one reserved address range; returns its base."""
    mm = _libc_mmap()
    total = sum(n for _, n in parts)
    base = mm(None, total, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0x4000), -1, 0)
    if base in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "reserving the decoupled-HTP bank range failed")
    off = 0
    for path, n in parts:
        fd = os.open(path, os.O_RDONLY)
        try:
            got = mm(base + off, n, mmap.PROT_READ, mmap.MAP_SHARED | 0x10, fd, 0)  # 0x10: MAP_FIXED
        finally:
            os.close(fd)
        if got != base + off:
            raise OSError(ctypes.get_errno(), f"mapping {path} at its slot failed")
        off += n
    return base


def split_cores(tp_size: int) -> tuple[list[int], set[int]]:
    """``(pool cores, the ranks' cores)``: the last ``max(tp_size, 4)`` physical cores and their SMT siblings run every rank's own
    threads, shared, so the spinning pool on the rest is never preempted by a rank driving its GPU. Shared rather than
    one core per rank: squeezing a rank onto one core starved its runtime threads and hung an all_reduce."""
    from freetoken.moe.cpu_executor import physical_core_cpus

    phys = physical_core_cpus()
    keep = max(tp_size, _MIN_RANK_CORES)  # TP2 with two cores timed a gloo collective out at startup
    if len(phys) <= 2 * keep:
        raise RuntimeError(f"decoupled HTP needs more than {2 * keep} physical cores, this process may use {len(phys)}")
    reserved: set[int] = set()
    for core in phys[len(phys) - keep:]:
        reserved.add(core)
        try:
            with open(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list") as f:
                for part in f.read().strip().split(","):
                    lo, _, hi = part.partition("-")
                    reserved.update(range(int(lo), int(hi or lo) + 1))
        except OSError:
            pass
    return phys[: len(phys) - keep], reserved


def pin_process(cpus: set[int]) -> None:
    """Move every existing thread of this process onto ``cpus`` (threads started later inherit it)."""
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), cpus)
        except OSError:
            pass  # a thread that exited meanwhile


def virtual_banks(cache, tp_rank: int, tp_size: int, group) -> SimpleNamespace | None:
    """Collective. On rank 0, a cache stand-in whose banks hold every rank's slices as ``tp_size * E`` experts."""
    mine = {
        role: [(os.getpid(), *host_banks.shared_fd(t)) for t in per_layer]
        for role, per_layer in cache.bank_sources.items()
    }
    ranks: list = [None] * tp_size
    torch.distributed.all_gather_object(ranks, mine, group=group)
    if tp_rank != 0:
        return None
    sources = {}
    for role, per_layer in cache.bank_sources.items():
        views = []
        for layer, t in enumerate(per_layer):
            parts = []
            for r in range(tp_size):
                pid, fd, n = ranks[r][role][layer]
                if n != t.numel() * t.element_size() or n % _PAGE:
                    raise ValueError(f"decoupled HTP needs page-multiple, equal slices; {role} layer {layer} rank {r} is {n} B")
                parts.append((f"/proc/{pid}/fd/{fd}", n))
            base = _map_back_to_back(parts)
            raw = (ctypes.c_uint8 * (tp_size * parts[0][1])).from_address(base)
            views.append(torch.frombuffer(raw, dtype=torch.uint8).view(t.dtype).view(tp_size * t.shape[0], *t.shape[1:]))
        sources[role] = views
    return SimpleNamespace(
        bank_sources=sources, num_layers=cache.num_layers, num_experts=cache.num_experts,
        quant_format=cache.quant_format, decode_target=cache.decode_target,
    )


class DecoupledExecutor:
    """The CPU executor interface the MoE layers call; rank 0 computes all ranks' CPU routes, the others add zero."""

    def __init__(self, inner, *, hidden: int):
        self.inner = inner
        self.H = hidden

    def decode_submit(self, layer_id, hidden_states, topk_weights, topk_ids):
        if self.inner is None:
            return hidden_states
        return self.inner.decode_submit(layer_id, hidden_states, topk_weights, topk_ids)

    def decode_sync(self, pending, add_to: torch.Tensor | None = None) -> torch.Tensor:
        if self.inner is None:
            return add_to if add_to is not None else torch.zeros_like(pending)
        return self.inner.decode_sync(pending, add_to=add_to)

    def decode(self, layer_id, hidden_states, topk_weights, topk_ids) -> torch.Tensor:
        return self.decode_sync(self.decode_submit(layer_id, hidden_states, topk_weights, topk_ids))

    def raise_if_unhealthy(self) -> None:
        if self.inner is not None:
            self.inner.raise_if_unhealthy()


__all__ = ["DecoupledExecutor", "virtual_banks"]
