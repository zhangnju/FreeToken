"""CPU MoE executor (``CpuMoeExecutor``) tests.

Part 1 -- numerical alignment: the CPU SwiGLU MoE GEMV vs FreeToken's production
GPU decode kernels (bf16/nvfp4/mxfp4/ds_fp4) on identical banks and routing across
batch sizes (fp32-accumulate, so the only spread is reduction order -> tight tol).

Part 2 -- CUDA-graph capture/replay: the cudaLaunchHostFunc submit/sync host nodes
end to end (eager decode, capture, replay with *new* data -> result tracks the new
routing, i.e. the dependency flows through the pinned buffers, not baked-in).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as Fn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _make_cache(L, E, H, I, scale=0.1):
    from freetoken.kernel.pinned import alloc_pinned_tensor

    gate_up = alloc_pinned_tensor(L * E, 2 * I, H, dtype=torch.bfloat16)
    down = alloc_pinned_tensor(L * E, H, I, dtype=torch.bfloat16)
    gate_up.copy_(torch.randn(L * E, 2 * I, H) * scale)
    down.copy_(torch.randn(L * E, H, I) * scale)
    return SimpleNamespace(
        quant_format="bf16",
        bank_sources={"gate_up": list(gate_up.split(E)), "down": list(down.split(E))},
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 2, 5, 16])
def test_cpu_decode_matches_gpu_decode_kernel(bs):
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused import fused_experts_decode_impl

    torch.manual_seed(bs)
    L, E, H, I, top_k = 4, 16, 1024, 512, 4
    layer = 2
    dev = torch.device("cuda")
    cache = _make_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    gate_up_layer = cache.bank_sources["gate_up"][layer].to(dev)
    down_layer = cache.bank_sources["down"][layer].to(dev)
    gpu_out = fused_experts_decode_impl(
        hidden, gate_up_layer, down_layer, w, ids.clone(), "silu", False
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 2e-2, f"bs={bs} rel err {rel.item()}"


def _pack_nvfp4(codes: torch.Tensor) -> torch.Tensor:
    """Pack an [..., IN] uint8 tensor of 4-bit codes to [..., IN//2], low nibble first."""
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).contiguous().to(torch.uint8)


def _make_nvfp4_cache(L, E, H, I, seed=0):
    """Random but valid NVFP4 banks (native ModelOpt schema) for the cpu backend."""
    torch.manual_seed(seed)
    S = L * E

    def rows(OUT, IN):
        codes = torch.randint(0, 16, (S, OUT, IN), dtype=torch.uint8)
        packed = _pack_nvfp4(codes)  # [S, OUT, IN//2]
        # block scales in fp8-e4m3 (1 byte), ~[0.5, 1.5]; row globals in fp16, small.
        scale = (0.5 + torch.rand(S, OUT, IN // 16)).to(torch.float8_e4m3fn)
        glob = (0.02 + 0.01 * torch.rand(S, OUT)).to(torch.float16)
        return packed, scale.contiguous(), glob.contiguous()

    gup, gus, gug = rows(2 * I, H)
    dnp, dns, dng = rows(H, I)
    return SimpleNamespace(
        quant_format="nvfp4",
        bank_sources={
            "gate_up_packed": list(gup.split(E)), "gate_up_scale": list(gus.split(E)),
            "gate_up_global": list(gug.split(E)), "down_packed": list(dnp.split(E)),
            "down_scale": list(dns.split(E)), "down_global": list(dng.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 3, 8])
def test_cpu_decode_nvfp4_matches_dequant_then_gpu(bs):
    """CPU inline-dequant NVFP4 GEMV vs. canonical dequant_nvfp4 + bf16 GPU decode.

    Both paths read byte-identical quantized banks; the CPU dequantizes inside the
    K-loop (fp32), the reference materializes bf16 weights first, so the only spread
    is weight bf16-rounding + reduction order -> tight relative tolerance.
    """
    from freetoken.kernel.triton.nvfp4_dequant import dequant_nvfp4
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused import fused_experts_decode_impl

    torch.manual_seed(100 + bs)
    L, E, H, I, top_k = 3, 16, 1024, 512, 4
    layer = 1
    dev = torch.device("cuda")
    cache = _make_nvfp4_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    slots = torch.arange(E, device=dev, dtype=torch.int32)  # layer-local expert rows
    gate_up_layer = dequant_nvfp4(
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["gate_up_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    )  # [E, 2I, H]
    down_layer = dequant_nvfp4(
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        b["down_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    )  # [E, H, I]
    gpu_out = fused_experts_decode_impl(
        hidden, gate_up_layer, down_layer, w, ids.clone(), "silu", False
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 3e-2, f"nvfp4 bs={bs} rel err {rel.item()}"


@pytest.mark.parametrize("bs", [1, 4])
def test_cpu_decode_nvfp4_swigluoai_matches_dequant_reference(bs):
    """MiniMax-M3's swigluoai routed experts on the CPU executor (ActKind 3 through
    the generic NVFP4 GEMV epilogue, with the layer's alpha/limit scalars) vs. a
    pure-torch dequant reference."""
    from freetoken.kernel.triton.nvfp4_dequant import dequant_nvfp4
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(300 + bs)
    L, E, H, I, top_k = 2, 16, 1024, 512, 4
    layer = 1
    alpha, limit = 1.702, 7.0
    dev = torch.device("cuda")
    cache = _make_nvfp4_cache(L, E, H, I, seed=17)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="swigluoai",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_alpha=alpha,
        swiglu_limit=limit,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    slots = torch.arange(E, device=dev, dtype=torch.int32)
    gate_up_layer = dequant_nvfp4(
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["gate_up_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    ).float()  # [E, 2I, H]
    down_layer = dequant_nvfp4(
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        b["down_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    ).float()  # [E, H, I]

    ref = torch.zeros(bs, H, device=dev, dtype=torch.float32)
    x = hidden.float()
    for t in range(bs):
        for k in range(top_k):
            e = int(ids[t, k])
            h = gate_up_layer[e] @ x[t]
            gate = h[:I].clamp(max=limit)
            up = h[I:].clamp(-limit, limit)
            act = gate * torch.sigmoid(gate * alpha) * (up + 1.0)
            ref[t] += float(w[t, k]) * (down_layer[e] @ act)

    rel = (cpu_out - ref).abs().max() / (ref.abs().max() + 1e-6)
    assert rel < 3e-2, f"nvfp4 swigluoai bs={bs} rel err {rel.item()}"


def test_stale_extension_rejected_for_swigluoai(monkeypatch):
    """A prebuilt _cpu_moe.so from before ACT_SWIGLUOAI accepts act id 3 without
    error and silently computes the wrong activation in the generic epilogue.
    The executor probes the extension's `max_generic_act_id` marker -- absent on
    stale builds -- and must fail loudly with the rebuild instruction."""
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor, compiled_extension_supports

    # raising=False: on a GENUINELY stale extension the attribute is already
    # absent, and this test must still run (it is the test for that case).
    monkeypatch.delattr(_cpu_moe, "max_generic_act_id", raising=False)
    assert not compiled_extension_supports("swigluoai")
    assert compiled_extension_supports("silu")  # silu family predates the marker
    cache = _make_nvfp4_cache(1, 4, 256, 128)
    with pytest.raises(RuntimeError, match="rebuild"):
        CpuMoeExecutor(
            cache, top_k=2, activation="swigluoai",
            apply_router_weight_on_input=False, num_threads=0, max_tokens=1,
            device=torch.device("cuda"), swiglu_alpha=1.702, swiglu_limit=7.0,
        )
    # silu predates the marker and must keep working on a stale build.
    CpuMoeExecutor(
        cache, top_k=2, activation="silu",
        apply_router_weight_on_input=False, num_threads=0, max_tokens=1,
        device=torch.device("cuda"),
    )


def _pack_mxfp4_transposed(codes: torch.Tensor) -> torch.Tensor:
    """Pack [S, K, N] codes -> transposed blocks [S, K//2, N] (low nibble = even K)."""
    lo = codes[:, 0::2, :]
    hi = codes[:, 1::2, :]
    return (lo | (hi << 4)).contiguous().to(torch.uint8)


def _make_mxfp4_cache(L, E, H, I, seed=0):
    """Random gpt-oss ``mxfp4_triton`` banks (transposed split-K layout)."""
    torch.manual_seed(seed)
    S = L * E

    def gu_rows():  # gate_up: K=H, N=2I
        codes = torch.randint(0, 16, (S, H, 2 * I), dtype=torch.uint8)
        blocks = _pack_mxfp4_transposed(codes)  # [S, H//2, 2I]
        scales = torch.randint(122, 128, (S, H // 32, 2 * I), dtype=torch.uint8)
        bias = (0.01 * torch.randn(S, 2 * I)).to(torch.bfloat16)
        return blocks, scales, bias

    def dn_rows():  # down: K=I, N=H
        codes = torch.randint(0, 16, (S, I, H), dtype=torch.uint8)
        blocks = _pack_mxfp4_transposed(codes)  # [S, I//2, H]
        scales = torch.randint(122, 128, (S, I // 32, H), dtype=torch.uint8)
        bias = (0.01 * torch.randn(S, H)).to(torch.bfloat16)
        return blocks, scales, bias

    gub, gus, gob = gu_rows()
    dnb, dns, dob = dn_rows()
    return SimpleNamespace(
        quant_format="mxfp4_triton",
        bank_sources={
            "gate_up_blocks": list(gub.split(E)), "gate_up_scales": list(gus.split(E)),
            "gate_up_bias": list(gob.split(E)), "down_blocks": list(dnb.split(E)),
            "down_scales": list(dns.split(E)), "down_bias": list(dob.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 4, 8])
def test_cpu_decode_mxfp4_matches_gpu_splitk(bs):
    """CPU mxfp4 N-accumulator GEMV vs. gpt-oss production split-K decode, on
    byte-identical transposed banks (same dequant, clamped swiglu, bias, router wt)."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_mxfp4 import run_mxfp4_splitk_decode_experts as _run_mxfp4_splitk_decode_experts

    torch.manual_seed(200 + bs)
    L, E, H, I, top_k = 2, 8, 256, 256, 2
    layer = 1
    alpha, limit = 1.702, 7.0
    dev = torch.device("cuda")
    cache = _make_mxfp4_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="gpt_oss_swiglu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_alpha=alpha,
        swiglu_limit=limit,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    gpu_out = _run_mxfp4_splitk_decode_experts(
        hidden, w, ids.clone(),
        b["gate_up_blocks"][layer].to(dev), b["gate_up_scales"][layer].to(dev), b["gate_up_bias"][layer].to(dev),
        b["down_blocks"][layer].to(dev), b["down_scales"][layer].to(dev), b["down_bias"][layer].to(dev),
        top_k=top_k, hidden_act_alpha=alpha, swiglu_limit=limit,
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 4e-2, f"mxfp4 bs={bs} rel err {rel.item()}"


def _make_dsfp4_cache(L, E, H, I, seed=0):
    """Random DeepSeek-V4 ``ds_fp4`` banks (row-major e2m1 + e8m0/32, no global)."""
    torch.manual_seed(seed)
    S = L * E

    def rows(OUT, IN):
        codes = torch.randint(0, 16, (S, OUT, IN), dtype=torch.uint8)
        packed = _pack_nvfp4(codes)  # [S, OUT, IN//2], low nibble = even K
        # e8m0 codes ~ 2^-5..2^0; stored as float8_e8m0fnu (raw byte == code).
        scale = torch.randint(122, 128, (S, OUT, IN // 32), dtype=torch.uint8)
        scale = scale.view(torch.float8_e8m0fnu).contiguous()
        return packed, scale

    gup, gus = rows(2 * I, H)
    dnp, dns = rows(H, I)
    return SimpleNamespace(
        quant_format="ds_fp4",
        bank_sources={
            "gate_up_packed": list(gup.split(E)), "gate_up_scale": list(gus.split(E)),
            "down_packed": list(dnp.split(E)), "down_scale": list(dns.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 3, 8])
def test_cpu_decode_dsfp4_matches_gpu(bs):
    """CPU ds_fp4 W4A8 GEMV vs. DeepSeek-V4 production ``routed_experts_fp4`` on
    byte-identical banks: same e2m1/e8m0 dequant, FP8-e4m3 activation round-trips
    (block 128), silu-swiglu with clamp, router weight on the down output."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

    torch.manual_seed(300 + bs)
    L, E, H, I, top_k = 2, 8, 256, 256, 4
    layer = 1
    swiglu_limit = 7.0
    dev = torch.device("cuda")
    cache = _make_dsfp4_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_limit=swiglu_limit,
        act_block=128,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    gpu_out = routed_experts_fp4(
        hidden, ids.clone(), w.contiguous(),
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        swiglu_limit,
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 4e-2, f"ds_fp4 bs={bs} rel err {rel.item()}"


# --------------------------------------------------------------------------------
# Part 2: CUDA-graph capture/replay (cudaLaunchHostFunc submit/sync host nodes).
# --------------------------------------------------------------------------------


def _reference(cache, layer, hidden, ids, w, act="silu", apply_in=False):
    gu = cache.bank_sources["gate_up"][layer].float()
    dn = cache.bank_sources["down"][layer].float()
    I = gu.shape[1] // 2
    H = gu.shape[2]
    bs, top_k = ids.shape
    xf = hidden.float().cpu()
    out = torch.zeros(bs, H, dtype=torch.float32)
    for t in range(bs):
        for k in range(top_k):
            e = int(ids[t, k])
            if e < 0:
                continue
            wi = float(w[t, k]) if apply_in else 1.0
            wo = 1.0 if apply_in else float(w[t, k])
            gate = (gu[e, :I, :] @ xf[t]) * wi
            up = (gu[e, I : 2 * I, :] @ xf[t]) * wi
            g = (Fn.silu(gate) * up).bfloat16().float()
            out[t] += wo * (dn[e] @ g)
    return out


@pytest.fixture(scope="module")
def hip_probe_fault_library(tmp_path_factory):
    import importlib.util
    import os
    from pathlib import Path
    import shutil
    import subprocess

    if not torch.version.hip:
        pytest.skip("requires the HIP sync backend")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++ compiler for HIP fault injection")
    candidates = [Path(os.getenv("ROCM_HOME", "/opt/rocm")), Path("/opt/rocm")]
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec and spec.submodule_search_locations:
        candidates.append(Path(next(iter(spec.submodule_search_locations))))
    include = next((root / "include" for root in candidates if (root / "include/hip/hip_runtime.h").exists()), None)
    if include is None:
        pytest.skip("requires HIP SDK headers for fault injection")
    library = tmp_path_factory.mktemp("hip_probe") / "faults.so"
    command = [
        compiler, "-std=c++20", "-shared", "-fPIC", "-D__HIP_PLATFORM_AMD__=1",
        f"-I{include}", str(Path(__file__).with_name("hip_probe_faults.cpp")),
        "-ldl", "-o", str(library),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return library


@pytest.mark.parametrize("fault", ["dependency", "end-capture", "pending"])
def test_cpu_moe_hip_probe_error_recovery(hip_probe_fault_library, fault):
    """Rejected probes leave eager usable and preserve errors predating the probe."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import ctypes
        import os
        import runpy
        import sys

        import pytest
        import torch
        from freetoken.kernel import _cpu_moe
        from freetoken.moe.cpu_executor import CpuMoeExecutor

        shim = ctypes.CDLL(os.environ["LD_PRELOAD"])
        stream_ptr = torch.cuda.current_stream().cuda_stream
        fault = os.environ["FREETOKEN_TEST_HIP_PROBE_FAULT"]
        if fault == "pending":
            assert shim.probe_test_make_error() != 0
            pending = shim.probe_test_peek_error()
            with pytest.raises(RuntimeError, match="pending error before probe"):
                _cpu_moe.memops_probe(stream_ptr)
            assert shim.probe_test_peek_error() == pending
            assert shim.probe_test_begins() == 0
            sys.exit(0)

        helpers = runpy.run_path(sys.argv[1])
        torch.manual_seed(17)
        cache = helpers["_make_cache"](2, 8, 256, 128, scale=0.03)
        ex = CpuMoeExecutor(
            cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
            num_threads=4, max_tokens=3, device=torch.device("cuda"),
        )
        assert not ex._flag_sync and not ex._graph_capture_safe
        assert shim.probe_test_injected() > 0
        assert shim.probe_test_begins() == shim.probe_test_ends()
        assert shim.probe_test_peek_error() == 0
        if fault == "dependency":
            assert shim.probe_test_removed_nodes() == 1
            assert shim.probe_test_last_end_rc() == 0
        else:
            assert shim.probe_test_last_end_rc() != 0

        for index in range(2):
            torch.manual_seed(23 + index)
            hidden = (torch.randn(3, 256) * 0.3).bfloat16().cuda()
            ids = torch.randint(0, 8, (3, 4), dtype=torch.int32).cuda()
            weights = torch.rand(3, 4).cuda()
            actual = ex.decode(1, hidden, weights, ids).float().cpu()
            expected = helpers["_reference"](cache, 1, hidden, ids.cpu(), weights.cpu())
            relative = (actual - expected).abs().max() / (expected.abs().max() + 1e-6)
            assert relative < 2e-2, relative

        stream = torch.cuda.Stream()
        with pytest.raises(RuntimeError, match="--cuda-graph-max-bs 0"):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                ex.decode(1, hidden, weights, ids)
        assert torch.isfinite(ex.decode(1, hidden, weights, ids).cpu()).all()
    """)
    env = dict(os.environ, LD_PRELOAD=str(hip_probe_fault_library),
               FREETOKEN_TEST_HIP_PROBE_FAULT=fault, FREETOKEN_CPU_MOE_FLAG_SYNC="1")
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve())],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cpu_moe_decode_cuda_graph_replay():
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(0)
    L, E, H, I, top_k = 3, 8, 512, 256, 2
    layer = 1
    bs = 4
    cache = _make_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=8,
        max_tokens=bs,
        device=dev,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    # Eager forward.
    out_eager = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()
    ref_eager = _reference(cache, layer, hidden, ids.cpu(), w.cpu())
    rel = (out_eager.float().cpu() - ref_eager).abs().max() / ref_eager.abs().max()
    assert rel < 2e-2, f"eager rel err {rel}"

    # Capture.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    # Replay several times with NEW data; the captured host nodes must read the
    # freshly written pinned buffers, not the capture-time values.
    for it in range(3):
        torch.manual_seed(100 + it)
        new_hidden = torch.randn(bs, H, dtype=torch.bfloat16)
        new_ids = torch.randint(0, E, (bs, top_k), dtype=torch.int32)
        new_w = torch.rand(bs, top_k, dtype=torch.float32)
        hidden.copy_(new_hidden)
        ids.copy_(new_ids)
        w.copy_(new_w)
        g.replay()
        torch.cuda.synchronize()
        ref = _reference(cache, layer, new_hidden, new_ids, new_w)
        rel = (out_cap.float().cpu() - ref).abs().max() / ref.abs().max()
        assert rel < 2e-2, f"replay {it} rel err {rel}"

    # When the flag handshake is available (stream memops probed OK), the decodes above
    # must actually have exercised it -- guard against a silent fallback to the
    # host-func path making this test vacuous for the capture-embedded memops.
    if ex._flag_sync:
        assert ex._ext.flag_served() >= 4, "1 eager + 3 replay dispatches expected"
        assert not ex._ext.flag_pending(), "handshake at rest"
        assert not ex._unhealthy, "watchdog must not fire in normal operation"
        ex.raise_if_unhealthy()

    print("cpu moe cuda graph replay OK")


def test_cpu_moe_decode_cuda_graph_replay_mxfp4():
    """gpt-oss mxfp4 path under capture/replay: the host nodes must recompute the
    clamped-swiglu+bias GEMV from the freshly written pinned routing on each replay."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_mxfp4 import run_mxfp4_splitk_decode_experts as _run_mxfp4_splitk_decode_experts

    torch.manual_seed(7)
    L, E, H, I, top_k = 2, 8, 256, 256, 2
    layer, bs, alpha, limit = 1, 4, 1.702, 7.0
    cache = _make_mxfp4_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache, top_k=top_k, activation="gpt_oss_swiglu",
        apply_router_weight_on_input=False, num_threads=8, max_tokens=bs, device=dev,
        swiglu_alpha=alpha, swiglu_limit=limit,
    )
    b = cache.bank_sources
    layer_banks = [b[n][layer].to(dev) for n in (
        "gate_up_blocks", "gate_up_scales", "gate_up_bias",
        "down_blocks", "down_scales", "down_bias")]

    def reference(hidden, ids, w):
        return _run_mxfp4_splitk_decode_experts(
            hidden, w, ids.clone(), *layer_banks,
            top_k=top_k, hidden_act_alpha=alpha, swiglu_limit=limit,
        ).float()

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    ex.decode(layer, hidden, w, ids)  # eager warmup: materialize buffers + task
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    for it in range(3):
        torch.manual_seed(300 + it)
        hidden.copy_(torch.randn(bs, H, dtype=torch.bfloat16))
        ids.copy_(torch.randint(0, E, (bs, top_k), dtype=torch.int32))
        w.copy_(torch.rand(bs, top_k, dtype=torch.float32))
        g.replay()
        torch.cuda.synchronize()
        ref = reference(hidden, ids, w)
        rel = (out_cap.float() - ref).abs().max() / (ref.abs().max() + 1e-6)
        assert rel < 4e-2, f"mxfp4 replay {it} rel err {rel.item()}"

    print("cpu moe cuda graph replay (mxfp4) OK")


def test_cpu_moe_decode_cuda_graph_replay_dsfp4():
    """DeepSeek-V4 ds_fp4 path under capture/replay: the 4-phase pipeline (input
    FP8 round-trip -> gate_up -> intermediate FP8 round-trip -> down) must recompute
    from the freshly written pinned routing on each replay."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

    torch.manual_seed(11)
    L, E, H, I, top_k = 2, 8, 256, 256, 4
    layer, bs, limit = 1, 4, 7.0
    cache = _make_dsfp4_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache, top_k=top_k, activation="silu",
        apply_router_weight_on_input=False, num_threads=8, max_tokens=bs, device=dev,
        swiglu_limit=limit, act_block=128,
    )
    b = cache.bank_sources
    layer_banks = [b[n][layer].to(dev) for n in (
        "gate_up_packed", "gate_up_scale", "down_packed", "down_scale")]

    def reference(hidden, ids, w):
        return routed_experts_fp4(hidden, ids.clone(), w.contiguous(), *layer_banks, limit).float()

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    ex.decode(layer, hidden, w, ids)  # eager warmup: materialize buffers + task
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    for it in range(3):
        torch.manual_seed(500 + it)
        hidden.copy_(torch.randn(bs, H, dtype=torch.bfloat16))
        ids.copy_(torch.randint(0, E, (bs, top_k), dtype=torch.int32))
        w.copy_(torch.rand(bs, top_k, dtype=torch.float32))
        g.replay()
        torch.cuda.synchronize()
        ref = reference(hidden, ids, w)
        rel = (out_cap.float() - ref).abs().max() / (ref.abs().max() + 1e-6)
        assert rel < 4e-2, f"ds_fp4 replay {it} rel err {rel.item()}"

    print("cpu moe cuda graph replay (ds_fp4) OK")


if __name__ == "__main__":
    for bs in (1, 2, 5, 16):
        test_cpu_decode_matches_gpu_decode_kernel(bs)
        print(f"bf16 bs={bs} OK")
    for bs in (1, 3, 8):
        test_cpu_decode_nvfp4_matches_dequant_then_gpu(bs)
        print(f"nvfp4 bs={bs} OK")
    for bs in (1, 4, 8):
        test_cpu_decode_mxfp4_matches_gpu_splitk(bs)
        print(f"mxfp4 bs={bs} OK")
    for bs in (1, 3, 8):
        test_cpu_decode_dsfp4_matches_gpu(bs)
        print(f"ds_fp4 bs={bs} OK")
    test_cpu_moe_decode_cuda_graph_replay()
    test_cpu_moe_decode_cuda_graph_replay_mxfp4()
    test_cpu_moe_decode_cuda_graph_replay_dsfp4()


def test_cpu_moe_executor_is_collectable():
    """The flag watchdog must not pin the executor against GC (it holds a weakref and
    re-derefs per tick): dropping the last reference collects the executor -- with its
    C++ worker pool and pinned banks -- and the watchdog daemon exits by itself."""
    import gc
    import time
    import weakref

    from freetoken.moe.cpu_executor import CpuMoeExecutor

    cache = _make_cache(2, 4, 64, 32)
    ex = CpuMoeExecutor(
        cache, top_k=2, activation="silu", apply_router_weight_on_input=False,
        num_threads=2, max_tokens=1, device=torch.device("cuda"),
    )
    watchdog = ex._watchdog if ex._flag_sync else None
    ref = weakref.ref(ex)
    del ex
    gc.collect()
    assert ref() is None, "executor must be collectable once the last reference drops"
    if watchdog is not None:
        watchdog.join(timeout=5.0)  # exits on the first tick after the weakref dies
        assert not watchdog.is_alive(), "watchdog thread must exit after executor GC"


def test_explicit_core_lists_per_rank(monkeypatch):
    from freetoken.moe.cpu_executor import resolve_threads_and_affinity

    monkeypatch.setenv("FREETOKEN_CPU_MOE_CORES", "0-3,8;4-7,9")
    assert resolve_threads_and_affinity(0, 0, 2) == (5, [0, 1, 2, 3, 8])
    assert resolve_threads_and_affinity(0, 1, 2) == (5, [4, 5, 6, 7, 9])
    with pytest.raises(ValueError):
        resolve_threads_and_affinity(0, 0, 3)


def test_tp_ranks_get_disjoint_core_slices(monkeypatch):
    from freetoken.moe import cpu_executor

    monkeypatch.setattr(cpu_executor, "physical_core_cpus", lambda: list(range(8)))
    assert cpu_executor.resolve_threads_and_affinity(0, rank=0, world=1) == (8, list(range(8)))
    assert cpu_executor.resolve_threads_and_affinity(0, rank=0, world=2) == (4, [0, 1, 2, 3])
    assert cpu_executor.resolve_threads_and_affinity(0, rank=1, world=2) == (4, [4, 5, 6, 7])
    n, cores = cpu_executor.resolve_threads_and_affinity(6, rank=1, world=2)
    assert n == 6 and set(cores) == {4, 5, 6, 7}  # an oversized request stays inside the rank's slice


def _stall_rig(num_threads=6, bs=4):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(0)
    L, E, H, I, top_k = 2, 16, 512, 256, 4
    dev = torch.device("cuda")
    ex = CpuMoeExecutor(
        _make_cache(L, E, H, I), top_k=top_k, activation="silu", apply_router_weight_on_input=False,
        num_threads=num_threads, max_tokens=bs, device=dev,
    )
    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)
    return ex, (1, hidden, w, ids)


def test_late_worker_is_evicted_and_results_stay_exact():
    ex, args = _stall_rig()
    want = ex.decode(*args).clone()
    assert ex._ext.active_threads() == ex.num_threads
    ex._ext.set_stall(2, 20_000)  # worker 2 now arrives 20 ms late, like a descheduled one
    for _ in range(40):
        got = ex.decode(*args)
        assert torch.equal(got, want)
    assert ex._ext.demotions() >= 1
    assert ex._ext.active_threads() < ex.num_threads
    assert ex._ext.active_threads() >= ex.num_threads // 2  # the pool never shrinks below half
    ex._ext.set_stall(2, 0)


def test_eviction_can_be_switched_off():
    ex, args = _stall_rig()
    ex._ext.set_evict(False)
    ex._ext.set_stall(1, 5_000)
    for _ in range(20):
        ex.decode(*args)
    assert ex._ext.demotions() == 0 and ex._ext.active_threads() == ex.num_threads
    ex._ext.set_stall(1, 0)


def test_quiet_pool_keeps_every_worker():
    ex, args = _stall_rig()
    for _ in range(300):
        ex.decode(*args)
    assert ex._ext.demotions() == 0


def test_numa_groups_match_one_pool(monkeypatch):
    from freetoken.moe import host_numa
    from freetoken.moe.cpu_executor import resolve_threads_and_affinity

    ex1, args = _stall_rig(num_threads=6, bs=5)
    ref = ex1.decode(*args).clone()
    _, cores = resolve_threads_and_affinity(6)
    monkeypatch.setattr(host_numa, "bank_groups", lambda: [[0], [1], [2]])
    monkeypatch.setattr(host_numa, "node_cpus", lambda n: set(cores[n::3]))  # three fake nodes of two cores
    ex3, args = _stall_rig(num_threads=6, bs=5)
    assert ex3._ext.num_groups() == 3
    assert torch.equal(ex3.decode(*args), ref)  # every element is computed the same way, only by another thread
    ex3._ext.set_stall(1, 5_000)  # a late worker's slice is served by the others
    assert torch.equal(ex3.decode(*args), ref)
    ex3._ext.set_stall(1, 0)


def _bound(monkeypatch, *place_args):
    from freetoken.moe import host_numa

    calls = []
    monkeypatch.setattr(host_numa, "_mbind", lambda addr, n, mode, nodes: calls.append((addr, n, nodes[0])) or 0)
    host_numa.set_bank_nodes([4, 7], row_split=True)
    try:
        host_numa.place(*place_args)
    finally:
        host_numa.set_bank_nodes(None)
    return sorted(calls)


def test_row_split_binds_each_groups_row_blocks(monkeypatch):
    from freetoken.moe import host_numa

    page = 4096
    # 2 experts, down rows of one page each, H = 128 rows = 4 blocks: group 0 owns blocks 0-1, group 1 blocks 2-3
    calls = _bound(monkeypatch, 0, 2 * 128 * page, (2, 128, page // 2), "down", torch.bfloat16)
    assert calls == [(0, 64 * page, 4), (64 * page, 64 * page, 7), (128 * page, 64 * page, 4), (192 * page, 64 * page, 7)]
    assert host_numa.group_rows(128, 1, 2) == (64, 128)
    # nvfp4 gate_up_packed [E, 2I, H/2]: gate rows and up rows of each group's blocks, one expert, I = 64 rows
    calls = _bound(monkeypatch, 0, 128 * page, (1, 128, page), "gate_up_packed", torch.uint8)
    assert calls == [(0, 32 * page, 4), (32 * page, 32 * page, 7), (64 * page, 32 * page, 4), (96 * page, 32 * page, 7)]
    # block-fp8 scales are bf16 with 128-row blocks, not 32-row ones: interleaved instead
    assert _bound(monkeypatch, 0, 128 * page, (1, 128, page // 2), "down_scale", torch.bfloat16) == []


def test_mxfp4_banks_split_k_in_scale_rows(monkeypatch):
    page = 4096
    # down_blocks [E, I/2, H]: 64 K rows = 4 scale rows of 16; group 0 owns the first two
    calls = _bound(monkeypatch, 0, 64 * page, (1, 64, page), "down_blocks", torch.uint8)
    assert calls == [(0, 32 * page, 4), (32 * page, 32 * page, 7)]
    calls = _bound(monkeypatch, 0, 4 * page, (1, 4, page), "down_scales", torch.uint8)
    assert calls == [(0, 2 * page, 4), (2 * page, 2 * page, 7)]


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_numa_groups_match_one_pool_quantized(monkeypatch, fmt):
    """Row-major nvfp4 groups own rows (bit-identical to one pool); mxfp4 groups own slices of K, so their fp32 partials sum in another order."""
    from freetoken.moe import host_numa
    from freetoken.moe.cpu_executor import CpuMoeExecutor, resolve_threads_and_affinity

    torch.manual_seed(7)
    L, E, H, I, top_k, bs = 2, 16, 512, 512, 4, 5
    dev = torch.device("cuda")
    cache = _make_mxfp4_cache(L, E, H, I) if fmt == "mxfp4" else _make_nvfp4_cache(L, E, H, I)
    kw = dict(top_k=top_k, apply_router_weight_on_input=False, num_threads=6, max_tokens=bs, device=dev)
    if fmt == "mxfp4":
        kw.update(activation="gpt_oss_swiglu", swiglu_alpha=1.702, swiglu_limit=7.0)
    else:
        kw.update(activation="silu")
    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)
    ex1 = CpuMoeExecutor(cache, **kw)
    ref = ex1.decode(1, hidden, w, ids).clone()
    _, cores = resolve_threads_and_affinity(6)
    monkeypatch.setattr(host_numa, "bank_groups", lambda: [[0], [1], [2]])
    monkeypatch.setattr(host_numa, "node_cpus", lambda n: set(cores[n::3]))
    ex = CpuMoeExecutor(cache, **kw)
    assert ex._ext.num_groups() == 3
    got = ex.decode(1, hidden, w, ids)
    if fmt == "nvfp4":
        assert torch.equal(got, ref)
    else:
        assert (got.float() - ref.float()).abs().max() <= 2e-2 * ref.float().abs().max()
    assert torch.equal(ex.decode(1, hidden, w, ids), got)


def test_node_clusters_and_multi_node_groups(monkeypatch):
    from freetoken.moe import host_numa

    assert host_numa.cluster_nodes([0, 1, 2, 3, 4, 5], 2) == [[0, 1, 2], [3, 4, 5]]
    assert host_numa.cluster_nodes([0, 1, 2, 3, 4], 3) == [[0], [1, 2], [3, 4]]
    assert host_numa.cluster_nodes([0, 1], 8) == [[0], [1]]  # never more groups than nodes
    modes = []
    monkeypatch.setattr(host_numa, "_mbind", lambda addr, n, mode, nodes: modes.append((mode, nodes)) or 0)
    host_numa.set_bank_nodes([0, 1, 2, 3], row_split=True, groups=[[0, 1], [2, 3]])
    try:
        page = 4096
        host_numa.place(0, 128 * page, (1, 128, page), "down_packed", torch.uint8)
        assert modes == [(host_numa.MPOL_INTERLEAVE, [0, 1]), (host_numa.MPOL_INTERLEAVE, [2, 3])]
        assert host_numa.bank_groups() == [[0, 1], [2, 3]]
    finally:
        host_numa.set_bank_nodes(None)


def test_assign_rank_nodes_keeps_each_rank_on_its_gpu_socket(monkeypatch):
    from freetoken.moe import host_numa

    # two sockets of four nodes: distance 10 local, 12 same socket, 32 across
    monkeypatch.setattr(host_numa, "node_distance", lambda a, b: 10 if a == b else (12 if a // 4 == b // 4 else 32))
    monkeypatch.setattr(host_numa, "node_free_bytes", lambda n: 1 << 40)
    nodes = list(range(8))
    assert host_numa.assign_rank_nodes([1, 0, 3, 2], nodes) == [[1], [0], [3], [2]]
    assert host_numa.assign_rank_nodes([3, 2], nodes) == [[0, 3], [1, 2]]
    assert host_numa.assign_rank_nodes([1, 5], nodes) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert host_numa.assign_rank_nodes([1, 1], nodes) is None  # two ranks on one node: keep the old placement
    assert host_numa.assign_rank_nodes([1, None], nodes) is None
    monkeypatch.setattr(host_numa, "node_free_bytes", lambda n: 0 if n == 2 else 1 << 40)
    assert host_numa.assign_rank_nodes([3, 1], nodes, share_bytes=1 << 30) == [[0, 3], [1]]


def test_rank_pool_takes_the_cores_of_its_nodes(monkeypatch):
    from freetoken.moe import cpu_executor, host_numa

    monkeypatch.setattr(cpu_executor, "physical_core_cpus", lambda: list(range(32)))
    monkeypatch.setattr(host_numa, "node_cpus", lambda n: set(range(8 * n, 8 * n + 8)))
    host_numa.set_pool_nodes([1, 2])
    try:
        assert cpu_executor.resolve_threads_and_affinity(0, rank=1, world=2) == (16, list(range(8, 24)))
    finally:
        host_numa.set_pool_nodes(None)


# Every nvfp4 dot the sliced down() can land on: the AVX-512 VNNI multi-slice dot (auto on Zen4+/SPR), the 256-bit
# AVX-VNNI dot, the faithful fp32 dot at the best ISA, and the scalar fp32 dot -- the last three take the generic
# slice-outermost loop. Each is compared with the unsliced kernel under the same forcing.
_SLICED_ISAS = {
    "auto": {},
    "avxvnni256": {"FREETOKEN_CPU_MOE_NO_AVX512VNNI": "1"},
    "fp32": {"FREETOKEN_CPU_MOE_NO_VNNI": "1"},
    "fp32-avx2": {"FREETOKEN_CPU_MOE_NO_VNNI": "1", "FREETOKEN_CPU_MOE_ISA": "avx2"},
    "scalar": {"FREETOKEN_CPU_MOE_NO_VNNI": "1", "FREETOKEN_CPU_MOE_ISA": "scalar"},
}


@pytest.mark.parametrize("isa", list(_SLICED_ISAS))
@pytest.mark.parametrize("tp", [2, 4])
def test_decoupled_htp_sliced_banks_match_full_width(tp, isa, monkeypatch):
    """Rank 0 of decoupled HTP: the nvfp4 kernel walking TP slices mapped back to back gives the full-width result."""
    for k, v in _SLICED_ISAS[isa].items():
        monkeypatch.setenv(k, v)
    from freetoken.moe import host_banks
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.htp_decouple import DecoupledExecutor, _map_back_to_back

    L, E, H, I, top_k, bs = 1, 64, 256, 128, 2, 3  # E=64 keeps every slice a whole number of pages
    full = _make_nvfp4_cache(L, E, H, I, seed=3)
    w_ = I // tp

    def rank_slice(role, t, r):
        if role.startswith("gate_up"):  # rows: this rank's gate rows, then its up rows
            return torch.cat([t[:, r * w_:(r + 1) * w_], t[:, I + r * w_:I + (r + 1) * w_]], dim=1)
        if role == "down_global":
            return t
        per_col = 2 if role == "down_packed" else 16  # down: this rank's slice of K
        c = w_ // per_col
        return t[..., r * c:(r + 1) * c]

    host_banks.set_shared_banks(True)
    try:
        views = {}
        for role, per_layer in full.bank_sources.items():
            t = per_layer[0]
            slices = []
            for r in range(tp):
                s = rank_slice(role, t, r).contiguous()
                hb = host_banks.HostBank(tuple(s.shape), s.dtype, role=role)
                hb.tensor.copy_(s)
                slices.append(hb)
            fd, n = host_banks.shared_fd(slices[0].tensor)
            if n % 4096:
                pytest.skip(f"{role} slice of {n} B is not page-multiple at these toy shapes")
            base = _map_back_to_back([(f"/proc/self/fd/{host_banks.shared_fd(hb.tensor)[0]}", n) for hb in slices])
            import ctypes

            raw = (ctypes.c_uint8 * (tp * n)).from_address(base)
            views[role] = [torch.frombuffer(raw, dtype=torch.uint8).view(s.dtype).view(tp * E, *slices[0].tensor.shape[1:])]
    finally:
        host_banks.set_shared_banks(False)

    dev = torch.device("cuda")
    ref_ex = CpuMoeExecutor(full, top_k=top_k, activation="silu", apply_router_weight_on_input=False,
                            num_threads=4, max_tokens=bs, device=dev)
    sliced = SimpleNamespace(bank_sources=views, num_layers=L, num_experts=E, quant_format="nvfp4", decode_target="cpu")
    inner = CpuMoeExecutor(sliced, top_k=top_k, activation="silu", apply_router_weight_on_input=False,
                           num_threads=4, max_tokens=bs, device=dev, whole_host=True, slices=tp)
    assert inner.I == I
    assert ref_ex.isa == inner.isa, "both kernels must run under the same forced ISA"
    print(isa, "->", inner.isa)
    ex = DecoupledExecutor(inner, hidden=H)
    torch.manual_seed(0)
    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    ids[1, 0] = -1  # a GPU-assigned route stays off the CPU in every slice
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)
    want = ref_ex.decode(0, hidden, w, ids).float()
    got = ex.decode(0, hidden, w, ids).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * float(want.abs().max()))


def test_decoupled_htp_other_ranks_add_zero():
    from freetoken.moe.htp_decouple import DecoupledExecutor

    ex = DecoupledExecutor(None, hidden=16)
    x = torch.randn(3, 16)
    gpu = torch.randn(3, 16)
    assert ex.decode_sync(ex.decode_submit(0, x, torch.rand(3, 2), torch.zeros(3, 2, dtype=torch.int32)), add_to=gpu) is gpu
    assert torch.equal(ex.decode(0, x, torch.rand(3, 2), torch.zeros(3, 2, dtype=torch.int32)), torch.zeros(3, 16))


def test_unsliced_nvfp4_cpu_moe_is_unchanged_by_the_slice_option():
    """slices=1 must take the original addressing: bit-identical output."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    cache = _make_nvfp4_cache(1, 8, 256, 128, seed=5)
    dev = torch.device("cuda")
    a = CpuMoeExecutor(cache, top_k=2, activation="silu", apply_router_weight_on_input=False, num_threads=4, max_tokens=3, device=dev)
    b = CpuMoeExecutor(cache, top_k=2, activation="silu", apply_router_weight_on_input=False, num_threads=4, max_tokens=3, device=dev, slices=1)
    torch.manual_seed(1)
    x = torch.randn(3, 256, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(8, device=dev)[:2] for _ in range(3)]).to(torch.int32)
    w = torch.rand(3, 2, device=dev)
    assert torch.equal(a.decode(0, x, w, ids), b.decode(0, x, w, ids))
