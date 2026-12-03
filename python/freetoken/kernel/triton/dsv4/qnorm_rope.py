"""Per-head q tail of the DeepSeek-V4 decode attention in one launch.

After ``wq_b`` the reference runs a weightless RMSNorm over each head (``rms_norm(q, None, eps)``) and then the interleaved RoPE on the last
``rope_dim`` columns of every head -- two launches (plus the frequency gather) per layer. One program per (row, head) does both in
registers, rotating by ``freqs_real[pos[row]]``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qnorm_rope_kernel(
    q_ptr, freqs_ptr, pos_ptr, eps, stride_qb, stride_qh, stride_freq,
    D: tl.constexpr, RD: tl.constexpr, OUT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    BODY: tl.constexpr = D - RD
    base = q_ptr + b * stride_qb + h * stride_qh
    offs = tl.arange(0, D)
    x = tl.load(base + offs).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(base + offs, (x * inv).to(OUT), mask=offs < BODY)
    pair = tl.arange(0, RD // 2)
    pos = tl.load(pos_ptr + b)
    fr = tl.load(freqs_ptr + pos * stride_freq + pair * 2)
    fi = tl.load(freqs_ptr + pos * stride_freq + pair * 2 + 1)
    xe = tl.load(base + BODY + pair * 2).to(tl.float32)
    xo = tl.load(base + BODY + pair * 2 + 1).to(tl.float32)
    ye = (xe * inv).to(OUT).to(tl.float32)
    yo = (xo * inv).to(OUT).to(tl.float32)
    tl.store(base + BODY + pair * 2, (ye * fr - yo * fi).to(OUT))
    tl.store(base + BODY + pair * 2 + 1, (ye * fi + yo * fr).to(OUT))


def qnorm_rope_inplace(q: torch.Tensor, eps: float, freqs_real: torch.Tensor, pos: torch.Tensor, rope_dim: int) -> torch.Tensor:
    """``q`` ``[B, 1, H, D]`` (or ``[B, H, D]``), contiguous in the last dim: per-head weightless RMSNorm, then RoPE of the last ``rope_dim``
    columns by ``freqs_real[pos]`` (``[max_pos, rope_dim]`` fp32 interleaved cos/sin). Overwrites ``q``."""
    qv = q.squeeze(1) if q.ndim == 4 else q
    B, H, D = qv.shape
    assert qv.stride(2) == 1 and D & (D - 1) == 0 and freqs_real.stride(1) == 1
    _qnorm_rope_kernel[(B, H)](
        qv, freqs_real, pos, float(eps), qv.stride(0), qv.stride(1), freqs_real.stride(0),
        D=D, RD=rope_dim, OUT=tl.bfloat16 if q.dtype == torch.bfloat16 else tl.float16 if q.dtype == torch.float16 else tl.float32, num_warps=4,
    )
    return q


__all__ = ["qnorm_rope_inplace"]
