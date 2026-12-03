"""DeepSeek-V4 compressor decode tail: the one-launch norm + rope + (hadamard + fp4 | fp8) + row scatter matches the op-by-op path."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

MAX_POS, N_ROWS, SCRATCH = 4096, 64, 40


def _reference(comp, norm_w, eps, freqs_cis, pos, rows, snap, pool, ratio, scratch_base, rd, rotate):
    from freetoken.kernel.triton.dsv4.fp8_linear import act_quant_fp8_inplace, fp4_act_quant_inplace
    from freetoken.kernel.triton.dsv4.hadamard import hadamard_transform
    from freetoken.kernel.triton.norm import rmsnorm
    from freetoken.models.deepseek_v4.ops import apply_rotary_emb_decode

    B, D = comp.shape
    x = rmsnorm(comp.view(B, 1, D), norm_w, eps)
    freqs_t = freqs_cis.index_select(0, (pos + 1 - ratio).clamp_min(0))
    apply_rotary_emb_decode(x[..., -rd:], freqs_t)
    if rotate:
        x = hadamard_transform(x)
        fp4_act_quant_inplace(x, 32)
    else:
        act_quant_fp8_inplace(x[..., :-rd], 64)
    should = ((pos + 1) % ratio == 0)
    dst = torch.where(should, torch.div(snap[rows, pos].to(torch.int64), ratio, rounding_mode="floor"), rows + scratch_base)
    pool.index_copy_(0, dst, x.view(B, D).to(pool.dtype))


@pytest.mark.parametrize("rotate,D,ratio", [(False, 512, 4), (False, 512, 128), (True, 128, 4)])
@pytest.mark.parametrize("B", [1, 3, 8])
def test_compress_finish_matches_reference(rotate, D, ratio, B):
    from freetoken.kernel.triton.dsv4.compress_finish import compress_finish

    rd = 64
    g = torch.Generator(device="cpu").manual_seed(B * 7 + D + ratio)
    comp = (torch.randn(B, D, generator=g) * 3).to(torch.bfloat16).cuda()
    norm_w = (torch.rand(D, generator=g) + 0.5).cuda()
    freqs_cis = torch.polar(torch.ones(MAX_POS, rd // 2), torch.randn(MAX_POS, rd // 2, generator=g)).cuda()
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    # some rows complete a block (pos + 1 divisible by ratio), some do not
    pos = torch.tensor([ratio * (3 + i) - 1 if i % 2 == 0 else ratio * (5 + i) + 1 for i in range(B)], device="cuda", dtype=torch.int64)
    rows = torch.arange(B, device="cuda", dtype=torch.int64)
    # every row's completed block lands on its own pool row (real decode rows never share one; sharing makes the result depend on write order)
    snap = (torch.arange(N_ROWS)[:, None] * ratio + torch.randint(0, ratio, (N_ROWS, MAX_POS), generator=g)).cuda()
    pool_ref = torch.zeros(N_ROWS * 2, D, dtype=torch.bfloat16, device="cuda")
    pool_got = pool_ref.clone()
    _reference(comp, norm_w, 1e-6, freqs_cis, pos, rows, snap, pool_ref, ratio, SCRATCH, rd, rotate)
    compress_finish(comp, norm_w, 1e-6, freqs_real, pos, rows, snap, pool_got, ratio, SCRATCH, rd, rotate)
    if not rotate:
        assert torch.equal(pool_got, pool_ref)
    else:
        # the Hadamard matmul sums in a different order than BLAS, so a value on an fp4 rounding boundary can land one grid step over
        diff = (pool_got.float() - pool_ref.float()).abs()
        scale = pool_ref.float().abs().amax()
        assert float((diff > 0).float().mean()) < 0.02 and float(diff.max()) <= 0.35 * float(scale)


@pytest.mark.parametrize("B", [1, 3, 8])
def test_kv_finish_matches_reference(B):
    from freetoken.kernel.triton.dsv4.compress_finish import kv_finish
    from freetoken.kernel.triton.dsv4.fp8_linear import act_quant_fp8_inplace
    from freetoken.kernel.triton.norm import rmsnorm
    from freetoken.models.deepseek_v4.ops import apply_rotary_emb_decode

    D, rd, SLOTS = 512, 64, 256
    g = torch.Generator(device="cpu").manual_seed(B)
    kv = (torch.randn(B, D, generator=g) * 3).to(torch.bfloat16).cuda()
    norm_w = (torch.rand(D, generator=g) + 0.5).cuda()
    freqs_cis = torch.polar(torch.ones(MAX_POS, rd // 2), torch.randn(MAX_POS, rd // 2, generator=g)).cuda()
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    pos = torch.randint(0, MAX_POS, (B,), generator=g).cuda().to(torch.int64)
    slots = torch.randperm(SLOTS, generator=g)[:B].cuda().to(torch.int64)
    want_pool = torch.zeros(SLOTS, D, dtype=torch.bfloat16, device="cuda")
    got_pool = want_pool.clone()
    x = rmsnorm(kv.view(B, 1, D).clone(), norm_w, 1e-6)
    apply_rotary_emb_decode(x[..., -rd:], freqs_cis.index_select(0, pos))
    act_quant_fp8_inplace(x[..., :-rd], 64)
    want_pool.index_copy_(0, slots, x.view(B, D))
    kv_finish(kv, norm_w, 1e-6, freqs_real, pos, slots, got_pool, rd)
    assert torch.equal(got_pool, want_pool)
