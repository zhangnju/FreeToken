"""DeepSeek-V4 decode q tail: per-head RMSNorm + RoPE in one launch matches the two it replaces."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("H", [16, 32, 64])
@pytest.mark.parametrize("B", [1, 3, 8])
def test_qnorm_rope_matches_reference(H, B):
    from freetoken.kernel.triton.dsv4.norm import rms_norm
    from freetoken.kernel.triton.dsv4.qnorm_rope import qnorm_rope_inplace
    from freetoken.kernel.triton.dsv4.rope import rope_decode_pos_inplace

    D, rd, MAXPOS = 512, 64, 900
    g = torch.Generator(device="cpu").manual_seed(H * 10 + B)
    q = (torch.randn(B, 1, H, D, generator=g) * 2).to(torch.bfloat16).cuda()
    freqs_cis = torch.polar(torch.ones(MAXPOS, rd // 2), torch.randn(MAXPOS, rd // 2, generator=g)).cuda()
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    pos = torch.randint(0, MAXPOS, (B,), generator=g).cuda().to(torch.int64)
    want = rms_norm(q, None, 1e-6)
    rope_decode_pos_inplace(want[..., -rd:], freqs_real, pos)
    got = qnorm_rope_inplace(q.clone(), 1e-6, freqs_real, pos, rd)
    # the two paths contract fused multiply-adds differently (and reduce in a different tree), so a value can land one bf16 step over
    assert float((got != want).float().mean()) < 0.01
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
