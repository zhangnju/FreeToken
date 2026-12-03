"""DeepSeek-V4 compressor decode: the fused carry-update + pool kernel matches the op-by-op reference
(``Compressor.decode_step``'s torch path) bit for bit, including the written-back carry block."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

P = 128  # window page size


def _reference(kv, score, ape, ring, pos, prev_ws, ws, ratio, overlap, d, dtype):
    from freetoken.kernel.triton.dsv4.compress import gated_pool

    B = kv.shape[0]
    item = (1 + int(overlap)) * d
    ring_size = (1 + int(overlap)) * ratio
    ar = torch.arange(ring_size, device=kv.device)
    block = ring[torch.div(prev_ws, P, rounding_mode="floor")[:, None] * ring_size + ar]  # [B, ring, 2*item]
    ks, ss = block[..., :item].clone(), block[..., item:].clone()
    kv, score = kv.view(B, 1, item), score.view(B, 1, item)
    idx_mod = pos % ratio
    score = score + ape.index_select(0, idx_mod).view(B, 1, item)
    should = ((pos + 1) % ratio == 0).view(B, 1, 1)
    if overlap:
        wslot = (ratio + idx_mod).view(B, 1)
        ks.scatter_(1, wslot.unsqueeze(-1).expand(B, 1, item), kv)
        ss.scatter_(1, wslot.unsqueeze(-1).expand(B, 1, item), score)
        kv_eff = torch.cat([ks[:, :ratio, :d], ks[:, ratio:, d:]], dim=1)
        score_eff = torch.cat([ss[:, :ratio, :d], ss[:, ratio:, d:]], dim=1)
        out = gated_pool(kv_eff, score_eff, dtype)
        ks[:, :ratio] = torch.where(should, ks[:, ratio:], ks[:, :ratio])
        ss[:, :ratio] = torch.where(should, ss[:, ratio:], ss[:, :ratio])
    else:
        ks.scatter_(1, idx_mod.view(B, 1, 1).expand(B, 1, item), kv)
        ss.scatter_(1, idx_mod.view(B, 1, 1).expand(B, 1, item), score)
        out = gated_pool(ks, ss, dtype)
    ring[torch.div(ws, P, rounding_mode="floor")[:, None] * ring_size + ar] = torch.cat([ks, ss], dim=-1)
    return out.view(B, d)


@pytest.mark.parametrize("overlap,ratio,d", [(True, 4, 128), (True, 4, 512), (False, 128, 512)])
@pytest.mark.parametrize("same_page", [True, False])
@pytest.mark.parametrize("pos_kind", ["mid", "boundary"])
def test_compress_state_step_matches_reference(overlap, ratio, d, same_page, pos_kind):
    from freetoken.kernel.triton.dsv4.compress import compress_state_step

    B, item, ring_size = 3, (1 + int(overlap)) * d, (1 + int(overlap)) * ratio
    g = torch.Generator(device="cpu").manual_seed(7)
    n_pages = 4
    ring0 = torch.randn(n_pages * ring_size + 1, 2 * item, generator=g).cuda()
    ring0[:, item:] = ring0[:, item:] * 2  # scores
    ape = torch.randn(ratio, item, generator=g).cuda()
    kv = torch.randn(B, item, generator=g).cuda()
    score = torch.randn(B, item, generator=g).cuda()
    # row b owns window page b (disjoint blocks); the previous token is on the same page or the page before
    base = torch.tensor([0, 1, 2], device="cuda") * P
    if pos_kind == "boundary":
        pos = (ratio * torch.tensor([5, 9, 2], device="cuda") - 1).long()
    else:
        pos = torch.tensor([5, 130, 77], device="cuda").long()
        pos = torch.where(((pos + 1) % ratio == 0), pos + 1, pos)  # never on a block boundary
    ws = base + (pos % P)
    prev_ws = ws if same_page else torch.full_like(ws, 3 * P)  # a different, otherwise unused page (index 3)
    ring_ref, ring_fused = ring0.clone(), ring0.clone()
    want = _reference(kv, score, ape, ring_ref, pos, prev_ws, ws, ratio, overlap, d, torch.bfloat16)
    got = compress_state_step(kv, score, ape, ring_fused, pos, prev_ws, ws, P, ratio, overlap, d, torch.bfloat16)
    assert torch.equal(got, want)
    assert torch.equal(ring_fused, ring_ref)


@pytest.mark.parametrize("overlap,ratio,d", [(True, 4, 128), (False, 128, 512)])
def test_compress_state_step_accepts_column_halves_of_one_projection(overlap, ratio, d):
    """The merged kv|score GEMV hands the kernel two column halves (row stride 2 * item) of one output."""
    from freetoken.kernel.triton.dsv4.compress import compress_state_step

    B, item, ring_size = 3, (1 + int(overlap)) * d, (1 + int(overlap)) * ratio
    g = torch.Generator(device="cpu").manual_seed(11)
    ring0 = torch.randn(4 * ring_size + 1, 2 * item, generator=g).cuda()
    ape = torch.randn(ratio, item, generator=g).cuda()
    both = torch.randn(B, 2 * item, generator=g).cuda()
    kv, score = both[:, :item], both[:, item:]
    pos = torch.tensor([5, 130, 77], device="cuda").long()
    pos = torch.where(((pos + 1) % ratio == 0), pos + 1, pos)
    ws = torch.tensor([0, 1, 2], device="cuda") * P + (pos % P)
    ring_a, ring_b = ring0.clone(), ring0.clone()
    a = compress_state_step(kv, score, ape, ring_a, pos, ws, ws, P, ratio, overlap, d, torch.bfloat16)
    b = compress_state_step(kv.contiguous(), score.contiguous(), ape, ring_b, pos, ws, ws, P, ratio, overlap, d, torch.bfloat16)
    assert torch.equal(a, b) and torch.equal(ring_a, ring_b)
