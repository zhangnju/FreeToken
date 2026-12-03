"""Fused gated-pool for the DeepSeek-V4 KV compressor (CSA/HCA).

The compressor collapses ``ratio`` (or ``2*ratio`` with overlap) cached KV rows into
one via a softmax over the row axis: ``out[d] = sum_r kv[r,d] * softmax(score[:,d])[r]``.
In eager torch this is ``cunn_SpatialSoftMaxForward`` (softmax over the *middle* dim,
which is occupancy-starved at bs=1) + a broadcast mul + a sum = 3 launches per call,
and there are 62 such calls/token (21 CSA x2 + 20 HCA). This kernel does it in one
pass with an online softmax in fp32, parallelized over the D (column) axis.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TL = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _gated_pool_kernel(
    kv_ptr, score_ptr, out_ptr, R, D,
    stride_kb, stride_kr, stride_kd,
    stride_sb, stride_sr, stride_sd,
    stride_ob, stride_od,
    BLOCK_D: tl.constexpr, OUT: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    kv_base = kv_ptr + b * stride_kb + offs * stride_kd
    sc_base = score_ptr + b * stride_sb + offs * stride_sd
    maxv = tl.full((BLOCK_D,), float("-inf"), tl.float32)
    # Explicit unroll: ptxas does not unroll the plain loop Triton 3.8 emits, which serializes these latency-bound loads.
    for r in tl.range(R, loop_unroll_factor=2):
        s = tl.load(sc_base + r * stride_sr, mask=mask, other=float("-inf")).to(tl.float32)
        maxv = tl.maximum(maxv, s)
    denom = tl.zeros((BLOCK_D,), tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for r in tl.range(R, loop_unroll_factor=2):
        s = tl.load(sc_base + r * stride_sr, mask=mask, other=float("-inf")).to(tl.float32)
        w = tl.exp(s - maxv)
        denom += w
        k = tl.load(kv_base + r * stride_kr, mask=mask, other=0.0).to(tl.float32)
        acc += w * k
    tl.store(out_ptr + b * stride_ob + offs * stride_od, (acc / denom).to(OUT), mask=mask)


def gated_pool(kv: torch.Tensor, score: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``out[b,d] = sum_r kv[b,r,d] * softmax(score[b,:,d], dim=row)[r]``.

    ``kv``/``score``: ``[B, R, D]``. Returns ``[B, 1, D]`` (keepdim, matching the
    reference ``(kv * score.softmax(dim=1)).sum(dim=1, keepdim=True)``)."""
    B, R, D = kv.shape
    out = torch.empty((B, D), dtype=out_dtype, device=kv.device)
    BLOCK_D = 256
    grid = (B, triton.cdiv(D, BLOCK_D))
    _gated_pool_kernel[grid](
        kv, score, out, R, D,
        kv.stride(0), kv.stride(1), kv.stride(2),
        score.stride(0), score.stride(1), score.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=BLOCK_D, OUT=_TL[out_dtype], num_warps=4,
    )
    return out.unsqueeze(1)


@triton.jit
def _compress_state_hca_kernel(
    kv_ptr, score_ptr, ape_ptr, ring_ptr, pos_ptr, prev_ws_ptr, ws_ptr, out_ptr,
    stride_kv, stride_ape, stride_ring, stride_out, P,
    RATIO: tl.constexpr, ITEM: tl.constexpr, BLOCK_D: tl.constexpr, OUT: tl.constexpr,
):
    """No-overlap (ratio 128) decode step: carry block [RATIO, kv|score] read from the PREVIOUS token's page, the new
    row scattered in at ``pos % RATIO``, gated-pooled over the rows, and the advanced block written to THIS token's page.
    Same arithmetic order as ``gated_pool`` (max pass, then sequential denominator/accumulator)."""
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < ITEM
    pos = tl.load(pos_ptr + b)
    idx_mod = pos % RATIO
    prev_base = (tl.load(prev_ws_ptr + b) // P) * RATIO
    cur_base = (tl.load(ws_ptr + b) // P) * RATIO
    new_k = tl.load(kv_ptr + b * stride_kv + offs, mask=mask, other=0.0)
    new_s = tl.load(score_ptr + b * stride_kv + offs, mask=mask, other=0.0) + tl.load(
        ape_ptr + idx_mod * stride_ape + offs, mask=mask, other=0.0)
    maxv = tl.full((BLOCK_D,), float("-inf"), tl.float32)
    for r in tl.range(RATIO):
        s = tl.load(ring_ptr + (prev_base + r) * stride_ring + ITEM + offs, mask=mask, other=float("-inf"))
        s = tl.where(r == idx_mod, new_s, s)
        maxv = tl.maximum(maxv, s)
    denom = tl.zeros((BLOCK_D,), tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for r in tl.range(RATIO):
        k = tl.load(ring_ptr + (prev_base + r) * stride_ring + offs, mask=mask, other=0.0)
        s = tl.load(ring_ptr + (prev_base + r) * stride_ring + ITEM + offs, mask=mask, other=float("-inf"))
        k = tl.where(r == idx_mod, new_k, k)
        s = tl.where(r == idx_mod, new_s, s)
        w = tl.exp(s - maxv)
        denom += w
        acc += w * k
        tl.store(ring_ptr + (cur_base + r) * stride_ring + offs, k, mask=mask)
        tl.store(ring_ptr + (cur_base + r) * stride_ring + ITEM + offs, s, mask=mask)
    tl.store(out_ptr + b * stride_out + offs, (acc / denom).to(OUT), mask=mask)


@triton.jit
def _compress_state_csa_kernel(
    kv_ptr, score_ptr, ape_ptr, ring_ptr, pos_ptr, prev_ws_ptr, ws_ptr, out_ptr,
    stride_kv, stride_ape, stride_ring, stride_out, P,
    RATIO: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, OUT: tl.constexpr,
):
    """Overlap (ratio 4) decode step. The ring row is [kv(2D) | score(2D)] over ``2*RATIO`` rows: rows ``< RATIO`` hold the
    previous block (first D columns used for pooling), rows ``>= RATIO`` the block being filled (last D columns). The new
    token lands at row ``RATIO + pos % RATIO``; after pooling, if the block completed (``should``) the filled half rolls
    into the previous-block half. Output column j pools rows 0..RATIO-1 at column j and rows RATIO..2*RATIO-1 at column
    D + j."""
    ITEM: tl.constexpr = 2 * D
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    pos = tl.load(pos_ptr + b)
    idx_mod = pos % RATIO
    should = (pos + 1) % RATIO == 0
    prev_base = (tl.load(prev_ws_ptr + b) // P) * (2 * RATIO)
    cur_base = (tl.load(ws_ptr + b) // P) * (2 * RATIO)
    new_k0 = tl.load(kv_ptr + b * stride_kv + offs, mask=mask, other=0.0)
    new_k1 = tl.load(kv_ptr + b * stride_kv + D + offs, mask=mask, other=0.0)
    new_s0 = tl.load(score_ptr + b * stride_kv + offs, mask=mask, other=0.0) + tl.load(
        ape_ptr + idx_mod * stride_ape + offs, mask=mask, other=0.0)
    new_s1 = tl.load(score_ptr + b * stride_kv + D + offs, mask=mask, other=0.0) + tl.load(
        ape_ptr + idx_mod * stride_ape + D + offs, mask=mask, other=0.0)
    maxv = tl.full((BLOCK_D,), float("-inf"), tl.float32)
    for r in tl.static_range(2 * RATIO):
        # rows < RATIO pool the first D columns, rows >= RATIO the last D (kv_eff / score_eff of the reference)
        col = offs if r < RATIO else D + offs
        s = tl.load(ring_ptr + (prev_base + r) * stride_ring + ITEM + col, mask=mask, other=float("-inf"))
        if r >= RATIO:
            s = tl.where(r - RATIO == idx_mod, new_s1, s)
        maxv = tl.maximum(maxv, s)
    denom = tl.zeros((BLOCK_D,), tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for r in tl.static_range(2 * RATIO):
        col = offs if r < RATIO else D + offs
        k = tl.load(ring_ptr + (prev_base + r) * stride_ring + col, mask=mask, other=0.0)
        s = tl.load(ring_ptr + (prev_base + r) * stride_ring + ITEM + col, mask=mask, other=float("-inf"))
        if r >= RATIO:
            k = tl.where(r - RATIO == idx_mod, new_k1, k)
            s = tl.where(r - RATIO == idx_mod, new_s1, s)
        w = tl.exp(s - maxv)
        denom += w
        acc += w * k
    tl.store(out_ptr + b * stride_out + offs, (acc / denom).to(OUT), mask=mask)
    # advanced carry -> this token's page. Rows >= RATIO keep the scattered state; rows < RATIO take the filled half when
    # the block completed. Each (row, column-set) is read before the same lane writes it.
    for r in tl.static_range(RATIO):
        for half in tl.static_range(2):
            c = offs + half * D
            lo_k = tl.load(ring_ptr + (prev_base + r) * stride_ring + c, mask=mask, other=0.0)
            lo_s = tl.load(ring_ptr + (prev_base + r) * stride_ring + ITEM + c, mask=mask, other=0.0)
            hi_k = tl.load(ring_ptr + (prev_base + RATIO + r) * stride_ring + c, mask=mask, other=0.0)
            hi_s = tl.load(ring_ptr + (prev_base + RATIO + r) * stride_ring + ITEM + c, mask=mask, other=0.0)
            if half == 0:
                hi_k = tl.where(r == idx_mod, new_k0, hi_k)
                hi_s = tl.where(r == idx_mod, new_s0, hi_s)
            else:
                hi_k = tl.where(r == idx_mod, new_k1, hi_k)
                hi_s = tl.where(r == idx_mod, new_s1, hi_s)
            tl.store(ring_ptr + (cur_base + r) * stride_ring + c, tl.where(should, hi_k, lo_k), mask=mask)
            tl.store(ring_ptr + (cur_base + r) * stride_ring + ITEM + c, tl.where(should, hi_s, lo_s), mask=mask)
            tl.store(ring_ptr + (cur_base + RATIO + r) * stride_ring + c, hi_k, mask=mask)
            tl.store(ring_ptr + (cur_base + RATIO + r) * stride_ring + ITEM + c, hi_s, mask=mask)


def compress_state_step(
    kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor, ring: torch.Tensor,
    pos: torch.Tensor, prev_window_slots: torch.Tensor, window_slots: torch.Tensor,
    page_size: int, ratio: int, overlap: bool, head_dim: int, out_dtype: torch.dtype,
) -> torch.Tensor:
    """One fused launch for the compressor's per-token carry update + pooling (replaces ~16 small ops).

    ``kv``/``score``: fp32 ``[B, item]`` projections of the new token (``item = (1+overlap)*head_dim``, ``score`` without the
    ape bias); ``ring``: the fp32 ``[n_slots + 1, 2*item]`` state buffer, updated in place; the carry block of row ``b``
    is read at the page of ``prev_window_slots[b]`` and the advanced one written at the page of ``window_slots[b]``.
    Returns the pooled block ``[B, head_dim]`` (pre-norm)."""
    B = kv.shape[0]
    item = (1 + int(overlap)) * head_dim
    assert kv.shape == (B, item) and score.shape == (B, item) and ring.shape[1] == 2 * item
    assert kv.stride(1) == 1 and score.stride(1) == 1 and kv.stride(0) == score.stride(0) and ring.stride(1) == 1
    out = torch.empty((B, head_dim), dtype=out_dtype, device=kv.device)
    BLOCK_D = 128
    grid = (B, triton.cdiv(head_dim, BLOCK_D))
    common = (kv, score, ape, ring, pos, prev_window_slots, window_slots, out,
              kv.stride(0), ape.stride(0), ring.stride(0), out.stride(0), page_size)
    if overlap:
        _compress_state_csa_kernel[grid](*common, RATIO=ratio, D=head_dim, BLOCK_D=BLOCK_D, OUT=_TL[out_dtype], num_warps=4)
    else:
        _compress_state_hca_kernel[grid](*common, RATIO=ratio, ITEM=item, BLOCK_D=BLOCK_D, OUT=_TL[out_dtype], num_warps=4)
    return out


__all__ = ["gated_pool", "compress_state_step"]
