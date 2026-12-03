"""DeepSeek-V4 ``ds_fp4`` routed experts under tensor parallelism.

Each rank packs its slice of the intermediate (gate / up rows, down's K columns, their e8m0 scales); the ranks'
partial outputs -- from the GPU GEMV and from the CPU executor -- must sum to the unsharded MoE of
``test_dsfp4_reference_semantics.reference`` (transcribed here at a TP-splittable intermediate).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Same contract and helpers as test_dsfp4_reference_semantics (copied: the test modules are not importable packages).
E, H, TOP_K, LIMIT = 16, 512, 4, 7.0
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lut = E2M1.to(packed.device)
    vals = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], dim=-1).flatten(-2)
    return vals * torch.exp2(scale.view(torch.uint8).float() - 127.0).repeat_interleave(32, dim=-1)


def _fp8_roundtrip(x: torch.Tensor, block: int) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, block))
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1).clamp_min(1e-4) / 448.0)))
    q = (g / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _inputs(T, device, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(T, H, dtype=torch.bfloat16, generator=g) * 0.5).to(device)
    slots = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(T)]).to(device=device, dtype=torch.int32).contiguous()
    w = torch.rand(T, TOP_K, generator=g)
    return x, slots, (1.5 * w / w.sum(-1, keepdim=True)).float().to(device).contiguous()


I_TP = 1024  # 2 ranks -> 512, 4 ranks -> 256: whole scale blocks, 128-wide activation blocks and 256-wide decode tiles
BLOCK = 128


def _full_banks(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def u8(*shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g)

    return u8(E, 2 * I_TP, H // 2), u8(E, 2 * I_TP, H // 32, low=120, high=130), u8(E, H, I_TP // 2), u8(E, H, I_TP // 32, low=120, high=130)


def _reference(x, slots, weights, banks):
    """``test_dsfp4_reference_semantics.reference`` at intermediate ``I_TP``."""
    gu_p, gu_s, dn_p, dn_s = (b.to(x.device) for b in banks)
    W13, W2 = _dequant(gu_p, gu_s), _dequant(dn_p, dn_s)
    xq = _fp8_roundtrip(x, BLOCK).float()
    y = torch.zeros(x.shape[0], H, dtype=torch.float32, device=x.device)
    for t in range(x.shape[0]):
        for r in range(TOP_K):
            e = int(slots[t, r])
            gu = (xq[t] @ W13[e].T).to(torch.bfloat16).float()
            gate, up = gu[:I_TP].clamp(max=LIMIT), gu[I_TP:].clamp(-LIMIT, LIMIT)
            h = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            hq = _fp8_roundtrip(h.view(1, -1), BLOCK).float().view(-1)
            y[t] += (weights[t, r].float() * (hq @ W2[e].T)).to(torch.bfloat16).float()
    return y


def _rank_banks(banks, rank, tp):
    """This rank's banks through the real pack: the loader's per-expert pieces in, the kernel's layout out."""
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.mxfp4 import TritonMxfp4MoEKernel

    gu_p, gu_s, dn_p, dn_s = banks
    pieces = {"gate": gu_p[:, :I_TP], "up": gu_p[:, I_TP:], "gate_scale": gu_s[:, :I_TP], "up_scale": gu_s[:, I_TP:],
              "down": dn_p, "down_scale": dn_s}
    cfg = MoEConfig(num_experts=E, hidden=H, intermediate=I_TP, top_k=TOP_K, tp_rank=rank, tp_size=tp, act_block=BLOCK,
                    limit=LIMIT, decode_target="cpu")
    kernel = TritonMxfp4MoEKernel()
    assert kernel.unusable_reason(cfg) is None
    out = {role: torch.empty((E, *spec.shape), dtype=spec.dtype) for role, spec in kernel.layout(cfg).items()}
    kernel.pack({k: v.clone() for k, v in pieces.items()}, cfg, out)
    w = I_TP // tp
    assert out["gate_up"].shape == (E, 2 * w, H // 2) and out["down"].shape == (E, H, w // 2)
    return tuple(out[r].view(torch.uint8) for r in ("gate_up", "gate_up_scale", "down", "down_scale"))


@pytest.mark.parametrize("tp", [2, 4])
def test_gpu_rank_slices_sum_to_the_unsharded_moe(tp):
    from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

    banks = _full_banks()
    x, slots, w = _inputs(6, "cuda")
    total = torch.zeros(6, H, dtype=torch.float32, device="cuda")
    for rank in range(tp):
        rb = tuple(b.cuda() for b in _rank_banks(banks, rank, tp))
        total += routed_experts_fp4(x, slots, w, *rb, LIMIT, act_block=BLOCK).float()
    want = _reference(x, slots, w, banks)
    # Each rank rounds its partial to bf16 at the partial's own magnitude, so where partials cancel the error stays at
    # the bf16 ulp of the outputs' scale: bound it by two ulps of the largest output.
    torch.testing.assert_close(total, want, rtol=3e-2, atol=2 ** -7 * float(want.abs().max()))


@pytest.mark.parametrize("tp", [2, 4])
def test_cpu_rank_slices_sum_to_the_unsharded_moe(tp):
    from types import SimpleNamespace

    from freetoken.kernel.pinned import alloc_pinned_tensor
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    banks = _full_banks()
    dev = torch.device("cuda", 0)
    x, slots, w = _inputs(2, dev)
    total = torch.zeros(2, H, dtype=torch.float32, device=dev)
    for rank in range(tp):
        pinned = {}
        for name, t in zip(("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"), _rank_banks(banks, rank, tp)):
            buf = alloc_pinned_tensor(*t.shape, dtype=torch.uint8)
            buf.copy_(t)
            pinned[name] = buf
        cache = SimpleNamespace(quant_format="ds_fp4", bank_sources={k: [v] for k, v in pinned.items()}, num_layers=1, num_experts=E)
        ex = CpuMoeExecutor(cache, top_k=TOP_K, activation="silu", apply_router_weight_on_input=False, num_threads=4,
                            max_tokens=2, device=dev, swiglu_limit=LIMIT, act_block=BLOCK)
        assert ex.I == I_TP // tp
        total += ex.decode(0, x, w, slots.clone()).clone().float()
        torch.cuda.synchronize()
        del ex
    want = _reference(x, slots, w, banks)
    torch.testing.assert_close(total, want, rtol=3e-2, atol=2 ** -7 * float(want.abs().max()))


def test_tp_that_splits_a_block_or_tile_is_rejected():
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.mxfp4 import TritonMxfp4MoEKernel

    cfg = MoEConfig(num_experts=E, hidden=H, intermediate=I_TP, top_k=TOP_K, tp_rank=0, tp_size=8, act_block=BLOCK)
    assert "does not split" in TritonMxfp4MoEKernel().unusable_reason(cfg)  # 1024 / 8 = 128: less than one decode tile
    real = MoEConfig(num_experts=256, hidden=4096, intermediate=2048, top_k=6, tp_rank=0, tp_size=8, act_block=BLOCK)
    assert TritonMxfp4MoEKernel().unusable_reason(real) is None  # DeepSeek-V4-Flash: 2048 / 8 = 256


def test_deepseek_v4_tp_shards_heads_groups_shared_expert_and_vocab():
    from freetoken.models.deepseek_v4.weight import shard_for_tp

    cases = {
        "model.layers.0.attn.wq_b.weight": ((32768, 1024), (4096, 1024)),
        "model.layers.0.attn.wq_b.weight_scale_inv": ((256, 8), (32, 8)),
        "model.layers.0.attn.wo_a": ((8192, 4096), (1024, 4096)),
        "model.layers.0.attn.wo_b.weight": ((4096, 8192), (4096, 1024)),
        "model.layers.0.attn.wo_b.weight_scale_inv": ((32, 64), (32, 8)),
        "model.layers.0.attn.attn_sink": ((64,), (8,)),
        "model.layers.3.ffn.shared_experts.w1.weight": ((2048, 4096), (256, 4096)),
        "model.layers.3.ffn.shared_experts.w2.weight_scale_inv": ((32, 16), (32, 2)),
        "model.embed.weight": ((129280, 16), (16160, 16)),
        "model.head.weight": ((129280, 16), (16160, 16)),
        # replicated: the indexer's own wq_b, the latent / kv projections, the compressor
        "model.layers.0.attn.indexer.wq_b.weight": ((8192, 1024), (8192, 1024)),
        "model.layers.0.attn.wkv.weight": ((512, 4096), (512, 4096)),
        "model.layers.0.attn.compressor.wkv.weight": ((1024, 4096), (1024, 4096)),
    }
    for name, (full, want) in cases.items():
        t = torch.arange(int(torch.tensor(full).prod()), dtype=torch.float32).view(full)
        got = shard_for_tp(name, t, 3, 8)
        assert tuple(got.shape) == want, name
        if want != full:
            dim = 0 if want[0] != full[0] else 1
            assert torch.equal(got, t.narrow(dim, 3 * want[dim], want[dim])), name
