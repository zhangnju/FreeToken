"""DeepSeek-V4 hyper-connection mixes: the split-K ``hc_mix`` matches the fp32 ``F.linear * rsqrt`` it replaces in decode."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(x, fn, eps):
    xd = x.double()
    return (xd @ fn.double().T) * torch.rsqrt(xd.square().mean(-1, keepdim=True) + eps)


@pytest.mark.parametrize("rows", [1, 3, 8, 64])
@pytest.mark.parametrize("n", [24, 4])  # Block mixes (2+hc)*hc; head mixes hc
def test_hc_mix_matches_fp32_reference(rows, n):
    from freetoken.kernel.triton.dsv4.hc import hc_mix

    g = torch.Generator(device="cpu").manual_seed(rows * 100 + n)
    x = (torch.randn(rows, 4 * 4096, generator=g) * 3).cuda()
    fn = (torch.randn(n, 4 * 4096, generator=g) * 0.01).cuda()
    got = hc_mix(x, fn, 1e-6)
    want = _reference(x, fn, 1e-6)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))
    # fixed-order reduction: bit-identical across calls
    assert torch.equal(got, hc_mix(x, fn, 1e-6))


def test_model_mix_uses_hc_mix_for_decode_rows_and_blas_for_prefill():
    from freetoken.models.deepseek_v4.model import _mix

    g = torch.Generator(device="cpu").manual_seed(0)
    fn = (torch.randn(24, 16384, generator=g) * 0.01).cuda()
    for shape in [(8, 1, 16384), (1, 300, 16384)]:  # decode [B,1,K]; prefill [1,T,K] -> F.linear path
        x = torch.randn(*shape, generator=g).cuda()
        want = F.linear(x, fn) * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        got = _mix(x, fn, 1e-6)
        assert got.shape == (*shape[:2], 24)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4 * float(want.abs().max()))


@pytest.mark.parametrize("rows", [1, 3, 8, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_hc_pre_fused_matches_the_three_launch_pipeline(rows, dtype):
    from freetoken.kernel.triton.dsv4.hc import hc_mix, hc_pre_combine, hc_pre_fused
    from freetoken.kernel.triton.dsv4.sinkhorn import hc_split_sinkhorn

    HC, D, iters, eps, norm_eps = 4, 4096, 20, 1e-6, 1e-6
    g = torch.Generator(device="cpu").manual_seed(rows)
    x = (torch.randn(rows, HC, D, generator=g) * 2).to(dtype).cuda()
    fn = (torch.randn((2 + HC) * HC, HC * D, generator=g) * 0.01).cuda()
    scale = torch.tensor([0.7, 0.4, 1.3], device="cuda")
    base = (torch.randn((2 + HC) * HC, generator=g) * 0.2).cuda()
    xf = x.flatten(1).float()
    mixes = hc_mix(xf, fn, norm_eps)
    pre, post, comb = hc_split_sinkhorn(mixes, scale, base, HC, iters, eps)
    y = hc_pre_combine(xf.view(rows, HC, D), pre, dtype)
    y2, post2, comb2 = hc_pre_fused(x, fn, scale, base, norm_eps, iters, eps)
    # pre/post/comb differ from the three-launch pipeline by an ulp or two (the fused kernel folds the mix scaling into the gate input
    # without the intermediate fp32 store, so the fused multiply-add contracts differently); y inherits that, and a bf16 y can flip a
    # last bit
    ytol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y2.float(), y.float(), **ytol)
    torch.testing.assert_close(post2, post, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb2, comb, rtol=1e-5, atol=1e-6)
