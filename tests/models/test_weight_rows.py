"""``iter_tensor_rows_parallel``: coalesced block-aligned O_DIRECT reads of whole tensors and row ranges."""

from __future__ import annotations

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from freetoken.models.weight import _plan_runs, iter_tensor_rows_parallel


def _o_direct_ok(folder) -> bool:
    probe = os.path.join(folder, "probe")
    with open(probe, "wb") as f:
        f.write(b"\0" * 4096)
    try:
        os.close(os.open(probe, os.O_RDONLY | os.O_DIRECT))
        return True
    except OSError:
        return False
    finally:
        os.remove(probe)


def test_plan_runs_coalesces_close_spans_and_aligns():
    runs, where, size = _plan_runs([("a", 10, 20), ("b", 30, 5000), ("c", 100_000, 100_002)], gap=64, blk=4096)
    assert runs == [(0, 8192, 0), (98304, 4096, 8192)]  # a+b share a run; c is past the gap
    assert where == {"a": 10, "b": 30, "c": 8192 + 100_000 - 98304}
    assert size == 12288


@pytest.mark.parametrize("gap", [0, 64 << 10])
def test_rows_match_a_full_read(tmp_path, gap):
    for base in (str(tmp_path), "/root", os.path.expanduser("~")):
        if os.path.isdir(base) and _o_direct_ok(base):
            break
    else:
        pytest.skip("no O_DIRECT-capable directory")
    folder = os.path.join(base, f"ft_rows_test_{os.getpid()}_{gap}")
    os.makedirs(folder, exist_ok=True)
    try:
        g = torch.Generator().manual_seed(0)
        tensors = {
            "big.weight": torch.randint(0, 256, (640, 1280), dtype=torch.uint8, generator=g),
            "big.weight_scale": torch.randn(640, 80, generator=g).to(torch.float8_e4m3fn),
            "big.weight_scale_2": torch.tensor([0.5], dtype=torch.float32),
            "mid.weight": torch.randn(96, 33, generator=g).to(torch.bfloat16),
            "tiny": torch.tensor([3], dtype=torch.int16),
            "zz_last.weight": torch.randint(0, 256, (7, 13), dtype=torch.uint8, generator=g),  # ends at EOF, odd size
        }
        save_file(tensors, os.path.join(folder, "model-00001-of-00001.safetensors"))
        with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}, f)
        rows = {"big.weight": (160, 320), "big.weight_scale": (160, 320), "big.weight_scale_2": None,
                "mid.weight": (5, 6), "tiny": None, "zz_last.weight": (2, 7)}
        ref = load_file(os.path.join(folder, "model-00001-of-00001.safetensors"))
        got = dict(iter_tensor_rows_parallel(folder, rows, workers=3, chunk=64 << 10, gap=gap))
        assert got.keys() == rows.keys()
        for name, span in rows.items():
            want = ref[name] if span is None else ref[name][span[0]:span[1]]
            assert got[name].dtype == want.dtype and got[name].shape == want.shape, name
            assert torch.equal(got[name].view(torch.uint8), want.contiguous().view(torch.uint8)), name
    finally:
        for f in os.listdir(folder):
            os.remove(os.path.join(folder, f))
        os.rmdir(folder)
