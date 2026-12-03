"""DeepSeek-V4 decode helpers folded into single launches: table-indexed RoPE, and the Hadamard transform + FP4 round trip."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("shape", [(3, 1, 16, 64), (5, 1, 64), (1, 1, 64)])
@pytest.mark.parametrize("inverse", [False, True])
def test_rope_pos_matches_gathered_rope(shape, inverse):
    from freetoken.kernel.triton.dsv4.rope import rope_decode_inplace, rope_decode_pos_inplace

    g = torch.Generator(device="cpu").manual_seed(sum(shape))
    B, MAXPOS, rd = shape[0], 700, 64
    freqs_cis = torch.polar(torch.ones(MAXPOS, rd // 2), torch.randn(MAXPOS, rd // 2, generator=g)).cuda()
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    pos = torch.randint(0, MAXPOS, (B,), generator=g).cuda().to(torch.int64)
    base = torch.randn(*shape[:-1], 512, generator=g).to(torch.bfloat16).cuda()
    a, b = base.clone(), base.clone()
    rope_decode_inplace(a[..., -rd:], freqs_cis.index_select(0, pos), inverse)
    rope_decode_pos_inplace(b[..., -rd:], freqs_real, pos, inverse)
    assert torch.equal(a, b)


@pytest.mark.parametrize("rows", [1, 64, 130, 512])
def test_hadamard_fp4_matches_transform_then_quant(rows):
    from freetoken.kernel.triton.dsv4.fp8_linear import fp4_act_quant_inplace
    from freetoken.kernel.triton.dsv4.hadamard import hadamard_fp4_inplace, hadamard_transform

    g = torch.Generator(device="cpu").manual_seed(rows)
    x = (torch.randn(rows, 128, generator=g) * 2).to(torch.bfloat16).cuda()
    want = hadamard_transform(x.clone())
    fp4_act_quant_inplace(want, 32)
    got = hadamard_fp4_inplace(x.clone())
    diff = (got.float() - want.float()).abs()
    # the BLAS and in-kernel matmuls sum in different orders: a value on an fp4 rounding boundary can land one grid step over
    assert float((diff > 0).float().mean()) < 0.02 and float(diff.max()) <= 0.35 * float(want.float().abs().amax())
