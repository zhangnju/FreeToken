"""Normalized Walsh-Hadamard transform for DeepSeek-V4's indexer (``rotate_activation``).

The reference applies ``fast_hadamard_transform.hadamard_transform(x, scale=d**-0.5)``
to the indexer's query and (rotate) compressor KV before FP4 quant -- the standard
normalized Hadamard transform on the last (power-of-two) dim. We compute it as a
cached-matrix matmul in FP32 (then cast back), which is numerically the WHT that
``fast_hadamard_transform`` implements; for ``d=128`` the matrix is tiny so this is
both faithful and fast.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.dsv4.fp8_linear import _log2_ceil, _round_fp4

_HCACHE: dict = {}


def _hadamard_matrix(d: int, device: torch.device) -> torch.Tensor:
    """Sylvester-ordered Hadamard matrix (+-1), fp32 (the ``d**-0.5`` normalization is
    applied *after* the matmul to bit-match ``fast_hadamard_transform``, which scales the
    WHT output rather than the +-1 basis)."""
    key = (d, str(device))
    H = _HCACHE.get(key)
    if H is None:
        assert (d & (d - 1)) == 0, f"Hadamard dim must be a power of 2, got {d}"
        H = torch.ones(1, 1, device=device, dtype=torch.float32)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _HCACHE[key] = H
    return H


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Normalized Hadamard transform on the last dim (matches ``rotate_activation`` =
    ``fast_hadamard_transform.hadamard_transform(x, scale=d**-0.5)``, validated bit-exact).

    Computed in FP32 (WHT then scale) and cast back to ``x``'s dtype (reference is bf16)."""
    d = x.shape[-1]
    H = _hadamard_matrix(d, x.device)
    y = (x.float().reshape(-1, d) @ H) * (d ** -0.5)
    return y.reshape(x.shape).to(x.dtype)


@triton.jit
def _hadamard_fp4_kernel(x_ptr, h_ptr, M, stride_xm, scale, BLOCK_M: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M
    cols = tl.arange(0, D)
    xp = x_ptr + rows[:, None] * stride_xm + cols[None, :]
    x = tl.load(xp, mask=rmask[:, None], other=0.0).to(tl.float32)
    H = tl.load(h_ptr + cols[:, None] * D + cols[None, :])
    y = (tl.dot(x, H, input_precision="ieee") * scale).to(x_ptr.dtype.element_ty).to(tl.float32)  # the transform's output is bf16
    yb = tl.reshape(y, (BLOCK_M, D // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(yb), axis=2), 6.0 * (2.0 ** -126))
    s = tl.exp2(_log2_ceil(amax * (1.0 / 6.0)).to(tl.float32))
    q = _round_fp4(tl.clamp(yb / s[:, :, None], -6.0, 6.0))
    out = tl.reshape(q * s[:, :, None], (BLOCK_M, D))
    tl.store(xp, out.to(x_ptr.dtype.element_ty), mask=rmask[:, None])


def hadamard_fp4_inplace(x: torch.Tensor) -> torch.Tensor:
    """``fp4_act_quant_inplace(hadamard_transform(x), 32)`` in one launch (decode-sized row counts): ``x`` ``[..., D]`` bf16/fp16, contiguous rows,
    overwritten with the FP4 round trip of its normalized Hadamard transform. Same math; the matmul sums in a different order than BLAS,
    so a value on an fp4 rounding boundary can land one grid step over."""
    D = x.shape[-1]
    assert x.stride(-1) == 1 and D % 32 == 0 and (D & (D - 1)) == 0
    x2 = x.reshape(-1, D)
    assert x2.data_ptr() == x.data_ptr()  # a view, so the in-place store lands in x
    M = x2.shape[0]
    H = _hadamard_matrix(D, x.device)
    BLOCK_M = 16
    _hadamard_fp4_kernel[(triton.cdiv(M, BLOCK_M),)](x2, H, M, x2.stride(0), float(D ** -0.5), BLOCK_M=BLOCK_M, D=D, num_warps=4)
    return x


__all__ = ["hadamard_transform", "hadamard_fp4_inplace"]
