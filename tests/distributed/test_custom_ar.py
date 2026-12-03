"""One-shot peer-to-peer all-reduce: every rank gets the rank-ordered fp32 sum rounded to the tensor dtype, eagerly and under CUDA-graph replay."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 4
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < WORLD, reason="needs 4 GPUs")


def _worker(rank, world, init_file, errq):
    try:
        import torch.distributed as dist

        torch.cuda.set_device(rank)
        dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
        from freetoken.distributed.custom_ar import CustomAllReduce

        ar = CustomAllReduce(rank, world, dist.group.WORLD)
        dev = torch.device("cuda", rank)

        def expected(x):
            parts = [torch.empty_like(x.cpu()) for _ in range(world)]
            dist.all_gather(parts, x.cpu())
            acc = torch.zeros_like(parts[0], dtype=torch.float32)
            for p in parts:  # rank order, fp32
                acc += p.float()
            return acc.to(x.dtype)

        for it in range(60):
            n = [4096, 8192, 1, 4097, 128][it % 5]
            g = torch.Generator(device="cpu").manual_seed(it * 100 + rank)
            x = (torch.randn(n, generator=g) * 3).to(torch.bfloat16).to(dev)
            want = expected(x)
            got = ar.all_reduce(x.clone())
            torch.cuda.synchronize()
            assert torch.equal(got.cpu(), want), f"rank {rank} iter {it} n={n}"
        # CUDA-graph replay: the same captured launch, new data each time
        buf = torch.zeros(4096, dtype=torch.bfloat16, device=dev)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ar.all_reduce(buf)  # warm-up launch (compiles)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ar.all_reduce(buf)
        for it in range(80):
            g = torch.Generator(device="cpu").manual_seed(7000 + it * 10 + rank)
            host = (torch.randn(4096, generator=g) * 2).to(torch.bfloat16)
            buf.copy_(host.to(dev))
            want = expected(host)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(buf.cpu(), want), f"rank {rank} graph replay {it}"
        assert ar.errors() == 0, f"rank {rank}: {ar.errors()} timed-out waits"
        dist.barrier()
        errq.put(None)
    except Exception as exc:  # noqa: BLE001
        import traceback

        errq.put(f"rank {rank}: {exc!r}\n{traceback.format_exc()}")


@pytest.mark.slow
def test_custom_all_reduce_matches_rank_ordered_sum():
    ctx = mp.get_context("spawn")
    errq = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        procs = [ctx.Process(target=_worker, args=(r, WORLD, os.path.join(d, "rdzv"), errq)) for r in range(WORLD)]
        [p.start() for p in procs]
        errs = [errq.get(timeout=900) for _ in procs]
        [p.join(timeout=60) for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
    assert all(e is None for e in errs), "\n".join(e for e in errs if e)
