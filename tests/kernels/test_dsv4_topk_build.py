"""DeepSeek-V4 decode candidate list: the one-launch builder matches the torch ops it replaces."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(win, blocks, k, snap, rows, pos, ratio):
    valid = (pos + 1) // ratio
    B = win.shape[0]
    if blocks is None:
        blk = torch.arange(k, device=win.device)
        blocks = torch.where(blk[None, :] < valid[:, None], blk[None, :], -1).view(B, 1, k)
    safe = blocks.clamp_min(0)
    full_at = snap[rows[:, None, None], safe * ratio]
    g = torch.div(full_at.to(torch.int64), ratio, rounding_mode="floor")
    g = torch.where(blocks < 0, torch.full_like(g, -1), g)
    topk = torch.cat([win, g], dim=-1).int()
    return topk, valid.clamp(max=k).to(torch.int32).view(B, 1)


@pytest.mark.parametrize("ratio,k,indexer", [(4, 512, True), (128, 40, False), (4, 64, True)])
@pytest.mark.parametrize("B", [1, 3, 8])
def test_decode_topk_build_matches_reference(ratio, k, indexer, B):
    from freetoken.kernel.triton.dsv4.topk_build import decode_topk_build

    g = torch.Generator(device="cpu").manual_seed(B * 31 + ratio + k)
    WIN, MAXPOS, N = 128, 4096, 16
    win = torch.randint(-1, 5000, (B, 1, WIN), generator=g).cuda()
    snap = torch.randint(0, 100000, (N, MAXPOS), generator=g).cuda()
    rows = torch.randperm(N, generator=g)[:B].cuda().to(torch.int64)
    pos = torch.randint(0, 1500, (B,), generator=g).cuda().to(torch.int64)
    blocks = None
    if indexer:
        valid = (pos + 1) // ratio
        picks = torch.randint(0, max(1, int((MAXPOS // ratio) - 1)), (B, 1, k), generator=g).cuda()
        # absent picks past each row's live count, like the indexer's masked top-k
        blocks = torch.where(picks >= valid[:, None, None], -1, picks)
    got, cnt = decode_topk_build(win, blocks, k, snap, rows, pos, ratio)
    want, wcnt = _reference(win, blocks, k, snap, rows, pos, ratio)
    assert got.dtype == torch.int32 and torch.equal(got, want) and torch.equal(cnt, wcnt)


@pytest.mark.parametrize("B", [1, 4])
def test_mask_valid_equals_premasked_blocks(B):
    from freetoken.kernel.triton.dsv4.topk_build import decode_topk_build

    ratio, k, WIN, MAXPOS, N = 4, 64, 128, 4096, 16
    g = torch.Generator(device="cpu").manual_seed(B)
    win = torch.randint(-1, 5000, (B, 1, WIN), generator=g).cuda()
    snap = torch.randint(0, 100000, (N, MAXPOS), generator=g).cuda()
    rows = torch.arange(B).cuda().to(torch.int64)
    pos = torch.randint(0, 600, (B,), generator=g).cuda().to(torch.int64)
    valid = (pos + 1) // ratio
    raw = torch.randint(0, MAXPOS // ratio - 1, (B, 1, k), generator=g).cuda()
    masked = torch.where(raw >= valid[:, None, None], -1, raw)
    a = decode_topk_build(win, masked, k, snap, rows, pos, ratio)
    b = decode_topk_build(win, raw, k, snap, rows, pos, ratio, mask_valid=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
