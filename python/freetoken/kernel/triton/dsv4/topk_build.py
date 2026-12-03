"""One launch for the decode attention's candidate list.

Per layer the reference builds ``topk_idxs = [window ring slots | compressed GLOBAL rows]`` and the live compressed count with ~12 tiny
launches (clamp / multiply / gather off the snapshot / floor-divide / where / cat / clamp / casts). Here each (row, column chunk) program
writes its slice directly: the window slots verbatim, then for compressed column ``j`` the row of block ``blocks[b, j]``
(``snapshot[row, block * ratio] // ratio``, ``-1`` for an absent block), and the per-row live count ``min((pos + 1) // ratio, K)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _topk_build_kernel(
    win_ptr, blk_ptr, snap_ptr, rows_ptr, pos_ptr, out_ptr, cnt_ptr,
    WIN, K, ratio,
    stride_win, stride_blk, stride_snap_r, stride_snap_c, stride_out,
    HAS_BLOCKS: tl.constexpr, MASK_VALID: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(pos_ptr + b)
    row = tl.load(rows_ptr + b).to(tl.int64)
    valid = (pos + 1) // ratio
    in_win = offs < WIN
    j = offs - WIN
    is_c = (offs >= WIN) & (offs < WIN + K)
    w = tl.load(win_ptr + b * stride_win + offs, mask=in_win, other=-1).to(tl.int64)
    if HAS_BLOCKS:
        blk = tl.load(blk_ptr + b * stride_blk + j, mask=is_c, other=-1).to(tl.int64)
        if MASK_VALID:
            blk = tl.where(blk >= valid, -1, blk)  # the indexer's raw top-k: picks past the live count are absent
    else:
        blk = tl.where(j < valid, j, -1).to(tl.int64)  # block order: every live block is its own pick
    present = is_c & (blk >= 0)
    full = tl.load(snap_ptr + row * stride_snap_r + tl.maximum(blk, 0) * ratio * stride_snap_c, mask=present, other=0).to(tl.int64)
    crow = tl.where(full >= 0, full // ratio, -((-full + ratio - 1) // ratio))  # floor division, like the torch path
    g = tl.where(present, crow, -1)
    out = tl.where(in_win, w, g)
    tl.store(out_ptr + b * stride_out + offs, out.to(tl.int32), mask=offs < WIN + K)
    if chunk == 0:
        tl.store(cnt_ptr + b, tl.minimum(valid, K).to(tl.int32))


def decode_topk_build(
    window_slots_topk: torch.Tensor, blocks: torch.Tensor | None, k: int, snapshot: torch.Tensor, rows: torch.Tensor,
    pos: torch.Tensor, ratio: int, mask_valid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``window_slots_topk`` ``[B, 1, WIN]``; ``blocks`` ``[B, 1, K]`` block indices (``-1`` absent) or None for "block j is pick j while
    ``j < (pos + 1) // ratio``" (the ratio-128 layers); ``K = k``. ``mask_valid``: ``blocks`` are the indexer's raw top-k picks, those
    ``>= (pos + 1) // ratio`` are absent (otherwise the caller has already masked them to ``-1``). Returns ``(topk_idxs [B, 1, WIN + K] int32, cmp_counts [B, 1] int32)``."""
    B, _, WIN = window_slots_topk.shape
    win = window_slots_topk.reshape(B, WIN)
    assert win.stride(1) == 1 and (blocks is None or blocks.stride(-1) == 1)
    out = torch.empty((B, 1, WIN + k), dtype=torch.int32, device=win.device)
    cnt = torch.empty((B, 1), dtype=torch.int32, device=win.device)
    BLOCK = 256
    blk = blocks.reshape(B, k) if blocks is not None else win
    _topk_build_kernel[(B, triton.cdiv(WIN + k, BLOCK))](
        win, blk, snapshot, rows, pos, out, cnt, WIN, k, int(ratio),
        win.stride(0), blk.stride(0), snapshot.stride(0), snapshot.stride(1), out.stride(0),
        HAS_BLOCKS=blocks is not None, MASK_VALID=mask_valid, BLOCK=BLOCK, num_warps=4,
    )
    return out, cnt


__all__ = ["decode_topk_build"]
