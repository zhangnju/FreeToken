"""NUMA placement of the host expert banks.

CPU expert compute is memory-bandwidth bound, and a bank lands on whichever node first touches its
pages (hipHostMalloc puts it next to the GPU), so on a multi-node host every CPU thread ends up
reading from one or two memory channels. Interleaving the banks over several nodes lets the pool use
all of their channels (on a 2-socket EPYC: 32 GB/s -> 115 GB/s over 5 nodes).
"""

from __future__ import annotations

import ctypes
import errno
import math
import os
import platform
import re

from freetoken.utils import init_logger

logger = init_logger(__name__)

MPOL_PREFERRED = 1
MPOL_INTERLEAVE = 3
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}.get(platform.machine())

_nodes: list[int] | None = None
# An explicit node list must be honoured or fail; "auto" falls back to the default placement.
_strict = False
_row_split = False  # place the expert banks by row slice per group instead of interleaving
_groups: list[list[int]] | None = None
_pool_nodes: list[int] | None = None  # this TP rank's NUMA nodes: its CPU pool runs there and its banks live there


def online_nodes() -> list[int]:
    try:
        with open("/sys/devices/system/node/online") as f:
            spec = f.read().strip()
    except OSError:
        return [0]
    nodes: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        nodes.extend(range(int(lo), int(hi or lo) + 1))
    return nodes


def node_cpus(node: int) -> set[int]:
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            spec = f.read().strip()
    except OSError:
        return set()
    cpus: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def node_free_bytes(node: int) -> int:
    """MemFree plus inactive file cache, which the kernel drops before it fails an allocation."""
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            text = f.read()
    except OSError:
        return 0
    total = 0
    for key in ("MemFree", "Inactive(file)"):
        m = re.search(rf"{re.escape(key)}:\s+(\d+) kB", text)
        total += int(m.group(1)) * 1024 if m else 0
    return total


def node_distance(a: int, b: int) -> int | None:
    try:
        with open(f"/sys/devices/system/node/node{a}/distance") as f:
            row = [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        return None
    nodes = online_nodes()
    return row[nodes.index(b)] if b in nodes and len(row) == len(nodes) else None


def assign_rank_nodes(gpu_nodes: list[int | None], allowed: list[int], share_bytes: int = 0,
                      headroom: float = 1.25) -> list[list[int]] | None:
    """Each TP rank's NUMA nodes for heterogeneous TP: the node its GPU hangs off, plus the other allowed nodes of
    that socket dealt out so every rank ends up with about as many. A node on a socket without any of the ranks'
    GPUs is left out (remote reads cost ~3x). ``share_bytes`` is one rank's bank size: a rank's nodes must hold it
    with ``headroom``. None when a GPU's node is unknown, outside ``allowed``, or shared by two ranks."""
    if any(n is None or n not in allowed for n in gpu_nodes) or len(set(gpu_nodes)) != len(gpu_nodes):
        return None
    owned = [[n] for n in gpu_nodes]
    for node in allowed:
        if node in gpu_nodes:
            continue
        dist = [node_distance(node, g) for g in gpu_nodes]
        local = node_distance(node, node) or 10
        known = [d for d in dist if d is not None]
        if not known or min(known) > 2 * local:
            continue
        best = min(known)
        ranks = [r for r, d in enumerate(dist) if d == best]
        owned[min(ranks, key=lambda r: (len(owned[r]), r))].append(node)
    for r, nodes in enumerate(owned):
        roomy = [n for n in nodes if node_free_bytes(n) >= headroom * share_bytes / len(nodes)]
        if not roomy:
            return None
        owned[r] = sorted(roomy)
    return owned


def set_pool_nodes(nodes: list[int] | None) -> None:
    global _pool_nodes
    _pool_nodes = list(nodes) if nodes else None


def pool_nodes() -> list[int] | None:
    return _pool_nodes


def choose_nodes(total_bytes: int, headroom: float = 1.25) -> list[int]:
    """Nodes (with a CPU in this process's affinity) that can each hold an equal share of ``total_bytes``.

    Drops the node with the least free memory until every remaining one has ``headroom`` times its
    share free, so a node other jobs have filled is left out instead of spilling the bank."""
    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:
        return []
    nodes = [n for n in online_nodes() if node_cpus(n) & allowed]
    free = {n: node_free_bytes(n) for n in nodes}
    while nodes and any(free[n] < headroom * total_bytes / len(nodes) for n in nodes):
        nodes.remove(min(nodes, key=free.__getitem__))
    return nodes


def parse_spec(spec: str, total_bytes: int) -> list[int] | None:
    """``off`` -> None; ``auto`` -> choose_nodes (None when fewer than two fit); else an explicit node list."""
    spec = (spec or "off").strip().lower()
    if spec in ("off", "", "none"):
        return None
    if _SYS_MBIND is None or not hasattr(os, "sched_getaffinity"):
        if spec == "auto":
            return None
        raise ValueError(f"--moe-host-numa {spec}: not supported on {platform.system()} {platform.machine()}")
    if spec == "auto":
        nodes = choose_nodes(total_bytes)
        return nodes if len(nodes) > 1 else None
    nodes = [int(x) for x in spec.split(",") if x.strip()]
    bad = [n for n in nodes if n not in online_nodes()]
    if bad:
        raise ValueError(f"--moe-host-numa: node(s) {bad} are not online (online: {online_nodes()})")
    return nodes if len(nodes) > 1 else None


def set_bank_nodes(nodes: list[int] | None, strict: bool = False, row_split: bool = False, groups: list[list[int]] | None = None) -> None:
    """``row_split`` puts the g-th slice of every expert's rows on group g's node (see ``place``) instead of interleaving the
    pages. A group is one node by default; ``groups`` clusters the nodes (each group's slice is interleaved over its nodes)."""
    global _nodes, _strict, _row_split, _groups
    _nodes = list(nodes) if nodes else None
    _strict = strict
    _row_split = bool(row_split and nodes)
    _groups = [list(g) for g in groups] if groups else ([[n] for n in nodes] if nodes else None)


def bank_groups() -> list[list[int]] | None:
    """The row-split groups, each a list of NUMA nodes, in the order the executor numbers them."""
    return _groups if _row_split else None


def cluster_nodes(nodes: list[int], count: int) -> list[list[int]]:
    """``nodes`` in ``count`` contiguous clusters of near-equal size (``count`` is capped at the number of nodes)."""
    count = max(1, min(count, len(nodes)))
    return [nodes[i * len(nodes) // count : (i + 1) * len(nodes) // count] for i in range(count)]


def bank_nodes() -> list[int] | None:
    return _nodes


def row_split() -> bool:
    return _row_split


def _mbind(addr: int, nbytes: int, mode: int, nodes: list[int]) -> int:
    maxnode = max(nodes) + 2
    mask = (ctypes.c_ulong * ((maxnode + 63) // 64))()
    for n in nodes:
        mask[n // 64] |= 1 << (n % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.syscall(_SYS_MBIND, ctypes.c_void_p(addr), ctypes.c_ulong(nbytes), mode, mask, ctypes.c_ulong(maxnode), 0)


ROW_BLOCK = 32  # the CPU executor's kRowBlock: its groups own whole blocks


def group_rows(rows: int, group: int, groups: int) -> tuple[int, int]:
    """Row range of ``group``'s blocks among ``rows`` output rows, the same split as the executor's ``ib0``/``nib``."""
    blocks = -(-rows // ROW_BLOCK)
    b0, b1 = group * blocks // groups, (group + 1) * blocks // groups
    return b0 * ROW_BLOCK, min(rows, b1 * ROW_BLOCK)


# Banks whose rows (dim 1) are an expert's output rows, K contiguous per row: group g owns its slice of the rows.
_ROW_MAJOR = {"gate_up", "gate_up_packed", "gate_up_scale", "gate_up_global", "down", "down_packed", "down_scale", "down_global"}
# mxfp4 (N innermost): dim 1 is K, so group g owns a slice of K in whole scale rows (this many dim-1 rows each).
_K_MAJOR = {"gate_up_blocks": 16, "gate_up_scales": 1, "down_blocks": 16, "down_scales": 1}


def _bind_span(addr: int, lo_byte: int, hi_byte: int, group: list[int]) -> bool:
    page = os.sysconf("SC_PAGE_SIZE")
    lo = -(-(addr + lo_byte) // page) * page  # whole pages only: seam pages keep the default placement
    hi = (addr + hi_byte) // page * page
    mode = MPOL_PREFERRED if len(group) == 1 else MPOL_INTERLEAVE
    return hi <= lo or _mbind(lo, hi - lo, mode, group) == 0


def place(addr: int, nbytes: int, shape: tuple[int, ...], role: str | None = None, dtype=None) -> None:
    """Place one bank's (not yet touched) pages. With ``row_split`` on, the banks the CPU executor reads by slices put group g's
    slice on ``nodes[g]``: row-major banks by output rows (gate and up halves each; the executor's row blocks), mxfp4 banks by
    scale rows of K. Everything else, including bf16 fp8 block scales, is interleaved."""
    import torch

    if _nodes is None or not _row_split or len(shape) < 2:
        return interleave(addr, nbytes)
    experts, rows = shape[0], shape[1]
    inner = math.prod(shape[2:]) * torch.empty((), dtype=dtype).element_size()  # bytes of one dim-1 row
    groups = len(_groups)
    if role in _ROW_MAJOR and not (role.endswith("_scale") and dtype == torch.bfloat16):  # bf16 scales are fp8_block's: 128-row blocks
        half = role.startswith("gate_up")
        inter = rows // 2 if half else rows
        for g, node in enumerate(_groups):
            r0, r1 = group_rows(inter, g, groups)
            spans = [(r0, r1), (inter + r0, inter + r1)] if half else [(r0, r1)]
            for e in range(experts):
                for a, b in spans:
                    if not _bind_span(addr, (e * rows + a) * inner, (e * rows + b) * inner, node):
                        return _row_split_failed(node)
        return
    if role in _K_MAJOR and rows % _K_MAJOR[role] == 0:
        unit = _K_MAJOR[role]
        scale_rows = rows // unit
        for g, node in enumerate(_groups):
            r0, r1 = g * scale_rows // groups * unit, (g + 1) * scale_rows // groups * unit
            for e in range(experts):
                if not _bind_span(addr, (e * rows + r0) * inner, (e * rows + r1) * inner, node):
                    return _row_split_failed(node)
        return
    interleave(addr, nbytes)


def _row_split_failed(node) -> None:
    err = ctypes.get_errno()
    if _strict:
        hint = " (every bank is cut into one mapping per expert slice: raise vm.max_map_count)" if err == errno.ENOMEM else ""
        raise OSError(err, f"mbind of the host banks to NUMA node(s) {node} failed{hint}")
    logger.warning(f"NUMA row split of the host banks is unavailable (errno {err}); using the default placement")
    set_bank_nodes(None)


def interleave(addr: int, nbytes: int) -> None:
    """Interleave the (not yet touched) pages of ``[addr, addr + nbytes)`` over the configured nodes; no-op when unset."""
    if _nodes is None:
        return
    maxnode = max(_nodes) + 2
    words = (maxnode + 63) // 64
    mask = (ctypes.c_ulong * words)()
    for n in _nodes:
        mask[n // 64] |= 1 << (n % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    rc = libc.syscall(_SYS_MBIND, ctypes.c_void_p(addr), ctypes.c_ulong(nbytes), MPOL_INTERLEAVE, mask, ctypes.c_ulong(maxnode), 0)
    if rc != 0:
        err = ctypes.get_errno()
        if _strict:
            raise OSError(err, f"mbind(interleave {_nodes}) failed")
        # e.g. a container seccomp profile that blocks mbind: keep serving with the default placement
        logger.warning(f"NUMA interleave of the host expert banks is unavailable (errno {err}); using the default placement")
        set_bank_nodes(None)
