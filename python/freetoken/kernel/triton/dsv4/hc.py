"""Fused manifold-constrained Hyper-Connections (mHC) stream mixing for DeepSeek-V4.

The residual stream is ``hc_mult`` parallel copies. Per block, ``hc_pre`` collapses
them to one stream (``y[d] = sum_h pre[h]*x[h,d]``) and ``hc_post`` re-expands the
sublayer output back to ``hc_mult`` streams (``y[h,d] = post[h]*a[d] +
sum_h' comb[h,h']*res[h',d]``). In eager torch these are broadcast (``[hc,hc,dim]``)
+ reduce chains that dominate the decode "tail"; here each is a single launch with
the tiny ``hc x hc`` mix in registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TL = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _hc_pre_combine_kernel(
    x_ptr, pre_ptr, y_ptr, M, D,
    stride_xm, stride_xh, stride_pm, stride_ym,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for h in tl.static_range(HC):
        xh = tl.load(x_ptr + m * stride_xm + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(pre_ptr + m * stride_pm + h).to(tl.float32)
        acc += p * xh
    tl.store(y_ptr + m * stride_ym + offs, acc.to(OUT), mask=mask)


@triton.jit
def _hc_post_combine_kernel(
    a_ptr, res_ptr, post_ptr, comb_ptr, y_ptr, M, D,
    stride_am, stride_rm, stride_rh, stride_pm, stride_cm, stride_ym, stride_yh,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    a = tl.load(a_ptr + m * stride_am + offs, mask=mask, other=0.0).to(tl.float32)
    # y[q,d] = post[q]*a[d] + sum_p comb[p,q]*res[p,d]  (reduction over comb's first axis)
    for q in tl.static_range(HC):
        acc = tl.load(post_ptr + m * stride_pm + q).to(tl.float32) * a
        for p in tl.static_range(HC):
            c = tl.load(comb_ptr + m * stride_cm + p * HC + q).to(tl.float32)
            r = tl.load(res_ptr + m * stride_rm + p * stride_rh + offs, mask=mask, other=0.0).to(tl.float32)
            acc += c * r
        tl.store(y_ptr + m * stride_ym + q * stride_yh + offs, acc.to(OUT), mask=mask)


def hc_pre_combine(x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``y[m,d] = sum_h pre[m,h] * x[m,h,d]``. ``x``: [M,HC,D] (fp32), ``pre``: [M,HC]."""
    M, HC, D = x.shape
    x = x.contiguous()
    pre = pre.contiguous()
    y = torch.empty((M, D), dtype=out_dtype, device=x.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_pre_combine_kernel[grid](
        x, pre, y, M, D, x.stride(0), x.stride(1), pre.stride(0), y.stride(0),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


def hc_post_combine(a: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """``y[m,h,d] = post[m,h]*a[m,d] + sum_h' comb[m,h,h']*residual[m,h',d]``.

    ``a``: [M,D], ``residual``: [M,HC,D], ``post``: [M,HC], ``comb``: [M,HC,HC]."""
    M, HC, D = residual.shape
    out_dtype = a.dtype
    a = a.contiguous()
    residual = residual.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    y = torch.empty((M, HC, D), dtype=out_dtype, device=a.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_post_combine_kernel[grid](
        a, residual, post, comb, y, M, D,
        a.stride(0), residual.stride(0), residual.stride(1), post.stride(0), comb.stride(0),
        y.stride(0), y.stride(1),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


@triton.jit
def _hc_mix_partial_kernel(
    x_ptr, w_ptr, part_ptr, sq_ptr, N, K, stride_xm, S,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s = tl.program_id(0)
    m = tl.program_id(1)
    ks = s * BLOCK_K + tl.arange(0, BLOCK_K)
    ns = tl.arange(0, BLOCK_N)
    kmask = ks < K
    x = tl.load(x_ptr + m * stride_xm + ks, mask=kmask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + ns[:, None] * K + ks[None, :], mask=(ns[:, None] < N) & kmask[None, :], other=0.0)
    tl.store(part_ptr + (m * S + s) * BLOCK_N + ns, tl.sum(w * x[None, :], axis=1))
    tl.store(sq_ptr + m * S + s, tl.sum(x * x, axis=0))


@triton.jit
def _hc_mix_reduce_kernel(
    part_ptr, sq_ptr, out_ptr, N, K, S, eps,
    BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    ss = tl.arange(0, BLOCK_S)
    ns = tl.arange(0, BLOCK_N)
    smask = ss < S
    part = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + ns[None, :], mask=smask[:, None], other=0.0)
    sq = tl.sum(tl.load(sq_ptr + m * S + ss, mask=smask, other=0.0), axis=0)
    rsqrt = 1.0 / tl.sqrt(sq / K + eps)
    tl.store(out_ptr + m * N + ns, tl.sum(part, axis=0) * rsqrt, mask=ns < N)


def hc_mix(x: torch.Tensor, fn: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x @ fn.T) * rsqrt(mean(x**2, -1) + eps)`` in fp32 for the few-row (decode) case.

    ``x``: [M,K], ``fn``: [N,K] fp32. The BLAS fp32 GEMM for this shape (N=24, K=16384, M<=8) is a skinny-N
    kernel that runs ~0.2-0.9 ms on gfx1201 for 1.5 MB of weights; a split-K GEMV reads it at bandwidth. The
    partials are summed in a fixed order, so the result is deterministic."""
    M, K = x.shape
    N = fn.shape[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    fn = fn.contiguous()
    BLOCK_K = 512
    BLOCK_N = max(16, triton.next_power_of_2(N))
    S = triton.cdiv(K, BLOCK_K)
    part = torch.empty((M, S, BLOCK_N), dtype=torch.float32, device=x.device)
    sq = torch.empty((M, S), dtype=torch.float32, device=x.device)
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    _hc_mix_partial_kernel[(S, M)](x, fn, part, sq, N, K, x.stride(0), S, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N, num_warps=4)
    _hc_mix_reduce_kernel[(M,)](part, sq, out, N, K, S, eps, BLOCK_S=triton.next_power_of_2(S), BLOCK_N=BLOCK_N,
                                num_warps=4)
    return out


HC_MIX_MAX_ROWS = 64  # above this (prefill) the BLAS GEMM is efficient and hc_mix's partials grow with M


@triton.jit
def _hc_pre_post_kernel(
    x_ptr, part_ptr, sq_ptr, scale_ptr, base_ptr, y_ptr, post_ptr, comb_ptr,
    K, S, D, norm_eps, stride_xm, stride_xh, stride_ym, stride_pom, stride_cm,
    HC: tl.constexpr, ITERS: tl.constexpr, HC_EPS: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    """Reduce the split-K mix partials, then the rest of ``hc_pre`` in this one launch: ``pre`` (gate) -> the weighted stream sum
    ``y = sum_h pre[h] * x[h]`` for this program's slice of D; program 0 of each row also finishes ``post`` and the Sinkhorn-normalized
    ``comb``. Same arithmetic, in the same order (``comb`` up to the fp32 rounding of the fused multiply-add), as ``_hc_mix_reduce_kernel`` + ``_hc_sinkhorn_kernel`` + ``_hc_pre_combine_kernel``."""
    m = tl.program_id(0)
    pid_d = tl.program_id(1)
    ss = tl.arange(0, BLOCK_S)
    smask = ss < S
    h = tl.arange(0, HC)
    sq = tl.sum(tl.load(sq_ptr + m * S + ss, mask=smask, other=0.0), axis=0)
    rsqrt = 1.0 / tl.sqrt(sq / K + norm_eps)
    sc0 = tl.load(scale_ptr + 0)
    part_pre = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + h[None, :], mask=smask[:, None], other=0.0)
    pre = tl.sigmoid(tl.sum(part_pre, axis=0) * rsqrt * sc0 + tl.load(base_ptr + h)) + HC_EPS
    offs = pid_d * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for hh in tl.static_range(HC):
        p = tl.sum(tl.where(h == hh, pre, 0.0), axis=0)
        xh = tl.load(x_ptr + m * stride_xm + hh * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
        acc += p * xh
    tl.store(y_ptr + m * stride_ym + offs, acc.to(OUT), mask=mask)
    if pid_d == 0:
        sc1 = tl.load(scale_ptr + 1)
        sc2 = tl.load(scale_ptr + 2)
        part_post = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + HC + h[None, :], mask=smask[:, None], other=0.0)
        post = 2.0 * tl.sigmoid(tl.sum(part_post, axis=0) * rsqrt * sc1 + tl.load(base_ptr + HC + h))
        tl.store(post_ptr + m * stride_pom + h, post)
        idx = h[:, None] * HC + h[None, :]
        part_c = tl.load(part_ptr + (m * S + ss[:, None, None]) * BLOCK_N + 2 * HC + idx[None, :, :], mask=smask[:, None, None], other=0.0)
        c = tl.sum(part_c, axis=0) * rsqrt * sc2 + tl.load(base_ptr + 2 * HC + idx)
        c = c - tl.max(c, axis=1)[:, None]
        c = tl.exp(c)
        c = c / tl.sum(c, axis=1)[:, None]
        c = c + HC_EPS
        c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
        for _ in range(ITERS - 1):
            c = c / (tl.sum(c, axis=1)[:, None] + HC_EPS)
            c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
        tl.store(comb_ptr + m * stride_cm + idx, c)


def hc_pre_fused(
    x: torch.Tensor, fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_eps: float, sinkhorn_iters: int,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The decode ``hc_pre`` in two launches (split-K partials, then reduce + Sinkhorn + stream sum), reading the bf16 residual
    stream directly instead of an fp32 copy. ``x``: contiguous ``[M, HC, D]`` with ``M <= HC_MIX_MAX_ROWS``; returns
    ``(y [M, D] in x.dtype, post [M, HC], comb [M, HC, HC])`` -- ``y`` and ``post`` bit-identical to ``hc_mix`` + ``hc_split_sinkhorn`` +
    ``hc_pre_combine``, ``comb`` within an ulp or two."""
    M, HC, D = x.shape
    K = HC * D
    N = fn.shape[0]
    assert N == (2 + HC) * HC and fn.shape[1] == K and x.is_contiguous()
    fn = fn.contiguous()
    BLOCK_K = 512
    BLOCK_N = max(16, triton.next_power_of_2(N))
    S = triton.cdiv(K, BLOCK_K)
    part = torch.empty((M, S, BLOCK_N), dtype=torch.float32, device=x.device)
    sq = torch.empty((M, S), dtype=torch.float32, device=x.device)
    _hc_mix_partial_kernel[(S, M)](x, fn, part, sq, N, K, K, S, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N, num_warps=4)
    y = torch.empty((M, D), dtype=x.dtype, device=x.device)
    post = torch.empty((M, HC), dtype=torch.float32, device=x.device)
    comb = torch.empty((M, HC, HC), dtype=torch.float32, device=x.device)
    BLOCK = 1024
    _hc_pre_post_kernel[(M, triton.cdiv(D, BLOCK))](
        x, part, sq, hc_scale, hc_base, y, post, comb, K, S, D, norm_eps, K, D, D, HC, HC * HC,
        HC=HC, ITERS=sinkhorn_iters, HC_EPS=hc_eps, BLOCK_S=triton.next_power_of_2(S), BLOCK_N=BLOCK_N, BLOCK=BLOCK, OUT=_TL[x.dtype],
        num_warps=4,
    )
    return y, post, comb


@triton.jit
def _hc_post_partial_kernel(
    a_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, y_ptr, part_ptr, sq_ptr,
    D, K, S, stride_am, stride_rm, stride_rh, stride_pm, stride_cm, stride_ym, stride_yh,
    HC: tl.constexpr, BLOCK: tl.constexpr, BLOCK_N: tl.constexpr, N: tl.constexpr, OUT: tl.constexpr,
):
    """``hc_post`` of one sublayer and, in the same pass, the split-K mix partials of the NEXT ``hc_pre`` over the stream it just wrote.

    Same arithmetic as ``_hc_post_combine_kernel`` for ``y``; the partials are those ``_hc_mix_partial_kernel`` would compute from the stored
    (rounded) ``y``: slot ``q * (D // BLOCK) + program`` holds ``sum_k fn[:, k] * y[k]`` over the ``BLOCK`` columns of stream ``q`` and the sum of squares.
    ``BLOCK`` is the partial kernel's ``BLOCK_K`` (512), so the next kernel reduces them exactly as before."""
    m = tl.program_id(0)
    j = tl.program_id(1)
    offs = j * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    ns = tl.arange(0, BLOCK_N)
    a = tl.load(a_ptr + m * stride_am + offs, mask=mask, other=0.0).to(tl.float32)
    for q in tl.static_range(HC):
        acc = tl.load(post_ptr + m * stride_pm + q).to(tl.float32) * a
        for p in tl.static_range(HC):
            c = tl.load(comb_ptr + m * stride_cm + p * HC + q).to(tl.float32)
            r = tl.load(res_ptr + m * stride_rm + p * stride_rh + offs, mask=mask, other=0.0).to(tl.float32)
            acc += c * r
        yq = acc.to(OUT)
        tl.store(y_ptr + m * stride_ym + q * stride_yh + offs, yq, mask=mask)
        yv = yq.to(tl.float32)  # the next hc_pre reads the stored value
        kcols = q * D + offs
        w = tl.load(fn_ptr + ns[:, None] * K + kcols[None, :], mask=(ns[:, None] < N) & mask[None, :], other=0.0)
        slot = q * tl.cdiv(D, BLOCK) + j
        tl.store(part_ptr + (m * S + slot) * BLOCK_N + ns, tl.sum(w * yv[None, :], axis=1))
        tl.store(sq_ptr + m * S + slot, tl.sum(yv * yv, axis=0))


def hc_post_partial(
    a: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, fn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(y, part, sq)``: ``y = hc_post(a, residual, post, comb)`` (``[M, HC, D]``) plus the next ``hc_pre``'s split-K partials over it (``fn``
    is that ``hc_pre``'s ``[(2+HC)*HC, HC*D]`` mix matrix). Contiguous inputs, ``M <= HC_MIX_MAX_ROWS``."""
    M, HC, D = residual.shape
    K = HC * D
    N = fn.shape[0]
    BLOCK = 512
    assert D % BLOCK == 0 and N == (2 + HC) * HC and fn.shape[1] == K and fn.is_contiguous()
    BLOCK_N = max(16, triton.next_power_of_2(N))
    S = K // BLOCK
    a, residual, post, comb = a.contiguous(), residual.contiguous(), post.contiguous(), comb.contiguous()
    y = torch.empty((M, HC, D), dtype=a.dtype, device=a.device)
    part = torch.empty((M, S, BLOCK_N), dtype=torch.float32, device=a.device)
    sq = torch.empty((M, S), dtype=torch.float32, device=a.device)
    _hc_post_partial_kernel[(M, D // BLOCK)](
        a, residual, post, comb, fn, y, part, sq, D, K, S,
        a.stride(0), residual.stride(0), residual.stride(1), post.stride(0), comb.stride(0), y.stride(0), y.stride(1),
        HC=HC, BLOCK=BLOCK, BLOCK_N=BLOCK_N, N=N, OUT=_TL[a.dtype], num_warps=4,
    )
    return y, part, sq


def hc_partials(x: torch.Tensor, fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The split-K mix partials (``part [M, S, BLOCK_N]``, ``sq [M, S]``) of ``x`` ``[M, HC, D]`` against ``fn`` -- what ``hc_post_partial``
    produces as a by-product, for the first block that has no preceding ``hc_post``."""
    M, HC, D = x.shape
    K = HC * D
    N = fn.shape[0]
    BLOCK_K = 512
    BLOCK_N = max(16, triton.next_power_of_2(N))
    S = triton.cdiv(K, BLOCK_K)
    part = torch.empty((M, S, BLOCK_N), dtype=torch.float32, device=x.device)
    sq = torch.empty((M, S), dtype=torch.float32, device=x.device)
    _hc_mix_partial_kernel[(S, M)](x, fn.contiguous(), part, sq, N, K, K, S, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N, num_warps=4)
    return part, sq


@triton.jit
def _hc_pre_norm_kernel(
    x_ptr, part_ptr, sq_ptr, scale_ptr, base_ptr, norm_w_ptr, y_ptr, post_ptr, comb_ptr,
    K, S, norm_eps, rms_eps, stride_xm, stride_xh, stride_ym, stride_pom, stride_cm,
    HC: tl.constexpr, D: tl.constexpr, ITERS: tl.constexpr, HC_EPS: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr,
    OUT: tl.constexpr,
):
    """``hc_pre`` finish (reduce the partials, gate, Sinkhorn, stream sum) with the sublayer's RMSNorm applied to the sum -- one program per row
    covers the whole ``D``: ``y = rmsnorm(sum_h pre[h] * x[h]) `` plus ``post`` and ``comb``."""
    m = tl.program_id(0)
    ss = tl.arange(0, BLOCK_S)
    smask = ss < S
    h = tl.arange(0, HC)
    sq = tl.sum(tl.load(sq_ptr + m * S + ss, mask=smask, other=0.0), axis=0)
    rsqrt = 1.0 / tl.sqrt(sq / K + norm_eps)
    sc0 = tl.load(scale_ptr + 0)
    sc1 = tl.load(scale_ptr + 1)
    sc2 = tl.load(scale_ptr + 2)
    part_pre = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + h[None, :], mask=smask[:, None], other=0.0)
    pre = tl.sigmoid(tl.sum(part_pre, axis=0) * rsqrt * sc0 + tl.load(base_ptr + h)) + HC_EPS
    offs = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    for hh in tl.static_range(HC):
        p = tl.sum(tl.where(h == hh, pre, 0.0), axis=0)
        xh = tl.load(x_ptr + m * stride_xm + hh * stride_xh + offs).to(tl.float32)
        acc += p * xh
    ys = acc.to(OUT).to(tl.float32)  # the stream sum, in the model dtype, as the standalone RMSNorm reads it
    inv = tl.math.rsqrt(tl.sum(ys * ys, axis=0) / D + rms_eps)
    tl.store(y_ptr + m * stride_ym + offs, (ys * inv * tl.load(norm_w_ptr + offs).to(tl.float32)).to(OUT))
    part_post = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + HC + h[None, :], mask=smask[:, None], other=0.0)
    post = 2.0 * tl.sigmoid(tl.sum(part_post, axis=0) * rsqrt * sc1 + tl.load(base_ptr + HC + h))
    tl.store(post_ptr + m * stride_pom + h, post)
    idx = h[:, None] * HC + h[None, :]
    part_c = tl.load(part_ptr + (m * S + ss[:, None, None]) * BLOCK_N + 2 * HC + idx[None, :, :], mask=smask[:, None, None], other=0.0)
    c = tl.sum(part_c, axis=0) * rsqrt * sc2 + tl.load(base_ptr + 2 * HC + idx)
    c = c - tl.max(c, axis=1)[:, None]
    c = tl.exp(c)
    c = c / tl.sum(c, axis=1)[:, None]
    c = c + HC_EPS
    c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
    for _ in range(ITERS - 1):
        c = c / (tl.sum(c, axis=1)[:, None] + HC_EPS)
        c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
    tl.store(comb_ptr + m * stride_cm + idx, c)


def hc_pre_norm(
    x: torch.Tensor, part: torch.Tensor, sq: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_weight: torch.Tensor,
    norm_eps: float, sinkhorn_iters: int, hc_eps: float, rms_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The decode ``hc_pre`` finish plus the sublayer RMSNorm in one launch, from precomputed split-K partials: returns
    ``(y_norm [M, D] in x.dtype, post [M, HC], comb [M, HC, HC])``. ``x``: contiguous ``[M, HC, D]``."""
    M, HC, D = x.shape
    K = HC * D
    S = part.shape[1]
    BLOCK_N = part.shape[2]
    y = torch.empty((M, D), dtype=x.dtype, device=x.device)
    post = torch.empty((M, HC), dtype=torch.float32, device=x.device)
    comb = torch.empty((M, HC, HC), dtype=torch.float32, device=x.device)
    _hc_pre_norm_kernel[(M,)](
        x, part, sq, hc_scale, hc_base, norm_weight, y, post, comb, K, S, norm_eps, rms_eps, K, D, D, HC, HC * HC,
        HC=HC, D=D, ITERS=sinkhorn_iters, HC_EPS=hc_eps, BLOCK_S=triton.next_power_of_2(S), BLOCK_N=BLOCK_N, OUT=_TL[x.dtype], num_warps=8,
    )
    return y, post, comb


__all__ = ["hc_pre_combine", "hc_post_combine", "hc_mix", "hc_pre_fused", "hc_post_partial", "hc_partials", "hc_pre_norm", "HC_MIX_MAX_ROWS"]
