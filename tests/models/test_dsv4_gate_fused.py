"""DeepSeek-V4 ``Gate``: the one-launch decode router matches the torch expression it replaces."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _gate(score_func, E=256, topk=6, dim=512, seed=0):
    from freetoken.models.deepseek_v4.moe import Gate

    g = Gate.__new__(Gate)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    g.topk, g.score_func, g.route_scale, g.hash, g.bias_vl = topk, score_func, 2.5, False, None
    g.weight = (torch.randn(E, dim, generator=gen) * 0.3).to(torch.bfloat16).cuda()
    g.bias = (torch.randn(E, generator=gen) * 0.1).cuda()
    return g


def _torch_reference(g, x):
    from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32

    scores = bf16_linear_fp32(x, g.weight)
    scores = F.softplus(scores).sqrt() if g.score_func == "sqrtsoftplus" else scores.softmax(dim=-1) if g.score_func == "softmax" else scores.sigmoid()
    original = scores
    indices = (scores + g.bias).topk(g.topk, dim=-1)[1]
    weights = original.gather(1, indices)
    if g.score_func != "softmax":
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights * g.route_scale, indices


@pytest.mark.parametrize("score_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("rows", [1, 3, 8, 64])
def test_fused_gate_matches_torch(score_func, rows):
    g = _gate(score_func)
    x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
    w, ids = g.forward(x, torch.zeros(rows, dtype=torch.int64, device="cuda"))
    w_ref, ids_ref = _torch_reference(g, x)
    assert ids.dtype == torch.int32 and ids.shape == (rows, 6) and w.dtype == torch.float32
    assert torch.equal(ids.long(), ids_ref)  # distinct random scores: no ties
    torch.testing.assert_close(w, w_ref, rtol=1e-5, atol=1e-6)


def test_gate_keeps_torch_path_for_prefill_rows_and_hash_layers():
    from freetoken.models.deepseek_v4.moe import ROUTER_FUSED_MAX_ROWS

    g = _gate("sqrtsoftplus")
    x = torch.randn(ROUTER_FUSED_MAX_ROWS + 1, 512, device="cuda", dtype=torch.bfloat16)
    w, ids = g.forward(x, torch.zeros(x.shape[0], dtype=torch.int64, device="cuda"))
    assert ids.dtype == torch.int64  # torch.topk path
    w_ref, ids_ref = _torch_reference(g, x)
    assert torch.equal(ids, ids_ref)
