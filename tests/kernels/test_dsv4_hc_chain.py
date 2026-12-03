"""DeepSeek-V4 decode hyper-connection chain: ``hc_post`` + the next mix partials, and ``hc_pre`` + the sublayer RMSNorm, each in one launch."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HC, D, ITERS, EPS, NORM_EPS = 4, 4096, 20, 1e-6, 1e-6


def _inputs(rows, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(rows, HC, D, generator=g) * 2).to(dtype).cuda()
    a = (torch.randn(rows, D, generator=g)).to(dtype).cuda()
    fn1 = (torch.randn((2 + HC) * HC, HC * D, generator=g) * 0.01).cuda()
    fn2 = (torch.randn((2 + HC) * HC, HC * D, generator=g) * 0.01).cuda()
    scale = torch.tensor([0.7, 0.4, 1.3], device="cuda")
    base = (torch.randn((2 + HC) * HC, generator=g) * 0.2).cuda()
    w = (torch.rand(D, generator=g) + 0.5).cuda()
    return x, a, fn1, fn2, scale, base, w


@pytest.mark.parametrize("rows", [1, 3, 8, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_hc_post_partial_matches_post_then_partials(rows, dtype):
    from freetoken.kernel.triton.dsv4.hc import hc_partials, hc_post_combine, hc_post_partial

    x, a, fn1, fn2, scale, base, w = _inputs(rows, dtype, rows)
    g = torch.Generator(device="cpu").manual_seed(rows + 1)
    post = torch.rand(rows, HC, generator=g).cuda()
    comb = torch.rand(rows, HC, HC, generator=g).cuda()
    y_ref = hc_post_combine(a, x, post, comb)
    y, part, sq = hc_post_partial(a, x, post, comb, fn2)
    # y matches the standalone hc_post up to the fused multiply-add contraction of the fp32 accumulation: a bf16 value can land one step over
    assert float((y != y_ref).float().mean()) < 1e-3
    torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=1e-2)
    # the by-product partials are exactly what the standalone partial kernel computes over the y that was stored
    part_ref, sq_ref = hc_partials(y, fn2)
    assert torch.equal(part, part_ref) and torch.equal(sq, sq_ref)


@pytest.mark.parametrize("rows", [1, 3, 8, 64])
def test_hc_pre_norm_matches_hc_pre_then_rmsnorm(rows):
    from freetoken.kernel.triton.dsv4.hc import hc_partials, hc_pre_fused, hc_pre_norm
    from freetoken.kernel.triton.norm import rmsnorm

    x, a, fn1, fn2, scale, base, w = _inputs(rows, torch.bfloat16, 100 + rows)
    y_ref, post_ref, comb_ref = hc_pre_fused(x, fn1, scale, base, NORM_EPS, ITERS, EPS)
    n_ref = rmsnorm(y_ref, w, 1e-6)
    part, sq = hc_partials(x, fn1)
    n, post, comb = hc_pre_norm(x, part, sq, scale, base, w, NORM_EPS, ITERS, EPS, 1e-6)
    torch.testing.assert_close(post, post_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb, comb_ref, rtol=1e-5, atol=1e-6)
    assert float((n != n_ref).float().mean()) < 0.01  # a value can land one bf16 step over (fused multiply-add contraction differs)
    torch.testing.assert_close(n.float(), n_ref.float(), rtol=2e-2, atol=2e-2)
