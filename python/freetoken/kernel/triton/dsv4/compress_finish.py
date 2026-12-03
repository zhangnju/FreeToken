"""Fused tail of the DeepSeek-V4 compressor decode step.

After the pooled block is formed (``compress_state_step``), the reference path runs ~20 tiny launches per call (61 calls per token):
RMSNorm, the rope-position gather + rope on the last ``rope_dim`` columns, the Hadamard rotation + FP4 round-trip (indexer
compressor) or the FP8 round-trip of the non-rope columns (attention compressor), the completed-block test, the destination-row
arithmetic off the decode snapshot, and the scatter into the compressed pool. This kernel does all of it in one launch per call: one
program per row, the row held in registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.dsv4.fp8_linear import _log2_ceil, _round_fp4
from freetoken.kernel.triton.dsv4.hadamard import _hadamard_matrix
from freetoken.kernel.triton.e4m3_compat import e4m3_cvt_native_cx, round_e4m3


@triton.jit
def _compress_finish_kernel(
    comp_ptr, norm_w_ptr, freqs_ptr, had_ptr, pos_ptr, rows_ptr, snap_ptr, pool_ptr,
    eps, ratio, scratch_base, had_scale,
    stride_comp, stride_freq, stride_had, stride_snap_r, stride_snap_c, stride_pool,
    D: tl.constexpr, RD: tl.constexpr, ROTATE: tl.constexpr, OUT: tl.constexpr,
):
    b = tl.program_id(0)
    BODY: tl.constexpr = D - RD
    pos = tl.load(pos_ptr + b)
    row = tl.load(rows_ptr + b).to(tl.int64)
    base = comp_ptr + b * stride_comp

    # RMSNorm over the whole pooled row (fp32 reduction in storage order, like the standalone kernel)
    offs = tl.arange(0, D)
    x = tl.load(base + offs).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    yb = (x * inv * tl.load(norm_w_ptr + offs).to(tl.float32)).to(OUT).to(tl.float32)  # normalized body, rounded to the model dtype

    # rope on the last RD columns, interleaved (even, odd) pairs, frequencies of block position pos + 1 - ratio
    pair = tl.arange(0, RD // 2)
    fidx = tl.maximum(pos + 1 - ratio, 0).to(tl.int64)
    fr = tl.load(freqs_ptr + fidx * stride_freq + pair * 2)
    fi = tl.load(freqs_ptr + fidx * stride_freq + pair * 2 + 1)
    xe = tl.load(base + BODY + pair * 2).to(tl.float32)
    xo = tl.load(base + BODY + pair * 2 + 1).to(tl.float32)
    ye = (xe * inv * tl.load(norm_w_ptr + BODY + pair * 2).to(tl.float32)).to(OUT).to(tl.float32)
    yo = (xo * inv * tl.load(norm_w_ptr + BODY + pair * 2 + 1).to(tl.float32)).to(OUT).to(tl.float32)
    re = ye * fr - yo * fi
    ro = ye * fi + yo * fr

    # destination row of the completed block, or this row's scratch row (decode_compress_rows)
    full = tl.load(snap_ptr + row * stride_snap_r + pos * stride_snap_c).to(tl.int64)
    crow = tl.where(full >= 0, full // ratio, -((-full + ratio - 1) // ratio))
    should = (pos + 1) % ratio == 0
    dst = tl.where(should, crow, row + scratch_base)
    out_ptr = pool_ptr + dst * stride_pool
    ET: tl.constexpr = pool_ptr.dtype.element_ty

    if ROTATE:
        # Hadamard over the (normed, roped) 128-row, then the FP4 round-trip per 32; the matrix applies to the body rows and to the
        # rotated even/odd pair rows, summed in fp32
        cols = tl.arange(0, D)
        Hb = tl.load(had_ptr + offs[:, None] * stride_had + cols[None, :], mask=(offs < BODY)[:, None], other=0.0)
        acc = tl.sum(tl.where((offs < BODY), yb, 0.0)[:, None] * Hb, axis=0)
        He = tl.load(had_ptr + (BODY + pair * 2)[:, None] * stride_had + cols[None, :])
        Ho = tl.load(had_ptr + (BODY + pair * 2 + 1)[:, None] * stride_had + cols[None, :])
        acc += tl.sum(re.to(OUT).to(tl.float32)[:, None] * He, axis=0) + tl.sum(ro.to(OUT).to(tl.float32)[:, None] * Ho, axis=0)
        h = (acc * had_scale).to(OUT).to(tl.float32)
        hb = tl.reshape(h, (D // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(hb), axis=1), 6.0 * (2.0 ** -126))
        s = tl.exp2(_log2_ceil(amax * (1.0 / 6.0)).to(tl.float32))
        q = _round_fp4(tl.clamp(hb / s[:, None], -6.0, 6.0))
        tl.store(out_ptr + cols, tl.reshape(q * s[:, None], (D,)).to(OUT).to(ET))
    else:
        # FP8 round-trip over the non-rope columns (64-wide blocks); the rope columns are stored as rotated
        yq = tl.reshape(yb, (D // 64, 64))
        amax = tl.maximum(tl.max(tl.abs(yq), axis=1), 1e-4)
        s = tl.exp2(_log2_ceil(amax * (1.0 / 448.0)).to(tl.float32))
        q = tl.clamp(yq / s[:, None], -448.0, 448.0)
        if e4m3_cvt_native_cx():
            q = q.to(tl.float8e4nv).to(tl.float32)
        else:
            q = round_e4m3(q)
        qv = tl.reshape(q * s[:, None], (D,)).to(OUT)
        tl.store(out_ptr + offs, qv.to(ET), mask=offs < BODY)
        tl.store(out_ptr + BODY + pair * 2, re.to(OUT).to(ET))
        tl.store(out_ptr + BODY + pair * 2 + 1, ro.to(OUT).to(ET))


def compress_finish(
    compressed: torch.Tensor, norm_weight: torch.Tensor, eps: float, freqs_real: torch.Tensor, pos: torch.Tensor, rows: torch.Tensor,
    snapshot: torch.Tensor, pool: torch.Tensor, ratio: int, scratch_base: int, rope_dim: int, rotate: bool,
) -> None:
    """``compressed`` ``[B, D]`` pooled rows (model dtype) -> normalized, roped, quantized, scattered into ``pool`` (``[n_rows, D]``) at
    each row's completed-block row (``snapshot[rows[b], pos[b]] // ratio``) or its scratch row. ``freqs_real`` ``[max_pos, rope_dim]``
    fp32, interleaved (cos, sin)."""
    B, D = compressed.shape
    assert compressed.stride(1) == 1 and pool.stride(1) == 1 and freqs_real.stride(1) == 1 and D & (D - 1) == 0
    had = _hadamard_matrix(D, compressed.device) if rotate else compressed  # unused placeholder when not rotating
    _compress_finish_kernel[(B,)](
        compressed, norm_weight, freqs_real, had, pos, rows, snapshot, pool,
        float(eps), int(ratio), int(scratch_base), float(D ** -0.5),
        compressed.stride(0), freqs_real.stride(0), had.stride(0) if rotate else 0, snapshot.stride(0), snapshot.stride(1), pool.stride(0),
        D=D, RD=rope_dim, ROTATE=rotate, OUT=tl.bfloat16 if compressed.dtype == torch.bfloat16 else tl.float16 if compressed.dtype == torch.float16 else tl.float32,
        num_warps=4,
    )


@triton.jit
def _kv_finish_kernel(
    kv_ptr, norm_w_ptr, freqs_ptr, pos_ptr, slot_ptr, pool_ptr,
    eps, stride_kv, stride_freq, stride_pool,
    D: tl.constexpr, RD: tl.constexpr, OUT: tl.constexpr,
):
    """The attention KV head's decode tail in one launch: RMSNorm, rope on the last RD columns (frequencies of ``pos``), the FP8 round trip of
    the non-rope columns, and the write into the window ring slot -- what ``kv_norm`` + ``apply_rotary_emb_decode`` + ``act_quant_fp8_inplace`` +
    ``store_window`` do as four launches. Same arithmetic as the non-rotate path of ``_compress_finish_kernel``."""
    b = tl.program_id(0)
    BODY: tl.constexpr = D - RD
    pos = tl.load(pos_ptr + b)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    base = kv_ptr + b * stride_kv
    offs = tl.arange(0, D)
    x = tl.load(base + offs).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    yb = (x * inv * tl.load(norm_w_ptr + offs).to(tl.float32)).to(OUT).to(tl.float32)
    pair = tl.arange(0, RD // 2)
    fr = tl.load(freqs_ptr + pos * stride_freq + pair * 2)
    fi = tl.load(freqs_ptr + pos * stride_freq + pair * 2 + 1)
    xe = tl.load(base + BODY + pair * 2).to(tl.float32)
    xo = tl.load(base + BODY + pair * 2 + 1).to(tl.float32)
    ye = (xe * inv * tl.load(norm_w_ptr + BODY + pair * 2).to(tl.float32)).to(OUT).to(tl.float32)
    yo = (xo * inv * tl.load(norm_w_ptr + BODY + pair * 2 + 1).to(tl.float32)).to(OUT).to(tl.float32)
    re = ye * fr - yo * fi
    ro = ye * fi + yo * fr
    yq = tl.reshape(yb, (D // 64, 64))
    amax = tl.maximum(tl.max(tl.abs(yq), axis=1), 1e-4)
    sc = tl.exp2(_log2_ceil(amax * (1.0 / 448.0)).to(tl.float32))
    q = tl.clamp(yq / sc[:, None], -448.0, 448.0)
    if e4m3_cvt_native_cx():
        q = q.to(tl.float8e4nv).to(tl.float32)
    else:
        q = round_e4m3(q)
    qv = tl.reshape(q * sc[:, None], (D,)).to(OUT)
    out_ptr = pool_ptr + slot * stride_pool
    ET: tl.constexpr = pool_ptr.dtype.element_ty
    tl.store(out_ptr + offs, qv.to(ET), mask=offs < BODY)
    tl.store(out_ptr + BODY + pair * 2, re.to(OUT).to(ET))
    tl.store(out_ptr + BODY + pair * 2 + 1, ro.to(OUT).to(ET))


def kv_finish(
    kv: torch.Tensor, norm_weight: torch.Tensor, eps: float, freqs_real: torch.Tensor, pos: torch.Tensor, window_slots: torch.Tensor,
    window_pool: torch.Tensor, rope_dim: int,
) -> None:
    """``kv`` ``[B, D]`` (the ``wkv`` output, model dtype) -> normalized, roped at ``pos``, FP8-round-tripped (non-rope columns), written to
    ``window_pool[window_slots]``. ``freqs_real`` ``[max_pos, rope_dim]`` fp32 interleaved (cos, sin)."""
    B, D = kv.shape
    assert kv.stride(1) == 1 and window_pool.stride(1) == 1 and freqs_real.stride(1) == 1 and D & (D - 1) == 0
    _kv_finish_kernel[(B,)](
        kv, norm_weight, freqs_real, pos, window_slots, window_pool, float(eps), kv.stride(0), freqs_real.stride(0), window_pool.stride(0),
        D=D, RD=rope_dim, OUT=tl.bfloat16 if kv.dtype == torch.bfloat16 else tl.float16 if kv.dtype == torch.float16 else tl.float32, num_warps=4,
    )


__all__ = ["compress_finish", "kv_finish"]
