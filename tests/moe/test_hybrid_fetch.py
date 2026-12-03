"""Hybrid decode's bandwidth-matched fetch split.

Covers the profile reader of --moe-hybrid-max-fetch auto, which turns `ft bench bw`
kernel bandwidths into a fetch fraction.
"""

import json
import os

import pytest

from freetoken.moe.bench_profile import PROFILE_VERSION, default_profile_path, load_backend_recommendation, load_hybrid_fetch_fraction


def test_load_hybrid_fetch_fraction(tmp_path):
    prof = {
        "version": PROFILE_VERSION,
        "gpu": {"name": "FAKE GPU"},
        "dtype_kernels": {
            "bf16": {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0},
            # overlapped (contended) pair wins over the standalone numbers when present
            "nvfp4_x": {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0,
                        "cpu_moe_overlap_gbs": 90.0, "pcie_gather_overlap_gbs": 30.0},
        },
        "workloads": {
            "m": {"kernels": {"ds_fp4": {"cpu_moe_gbs": 80.0, "pcie_gather_gbs": 50.0}}}
        },
    }
    path = tmp_path / "benchbw.json"
    path.write_text(json.dumps(prof))
    # standalone fallback: full-contention assumption -> pcie / cpu
    assert load_hybrid_fetch_fraction("bf16", path=str(path)) == pytest.approx(0.4)
    # overlapped pair preferred: pcie_ov / (pcie_ov + cpu_ov)
    assert load_hybrid_fetch_fraction("nvfp4_x", path=str(path)) == pytest.approx(0.25)
    # per-model fallback when there is no per-dtype entry for the format
    assert load_hybrid_fetch_fraction("ds_fp4", path=str(path)) == pytest.approx(0.625)
    assert load_hybrid_fetch_fraction("nvfp4", path=str(path)) is None
    # a profile from different hardware is ignored
    assert load_hybrid_fetch_fraction("bf16", gpu_name="OTHER", path=str(path)) is None
    # so is one written before the current set of CPU formats
    path.write_text(json.dumps({**prof, "version": PROFILE_VERSION - 1}))
    assert load_hybrid_fetch_fraction("bf16", path=str(path)) is None


def test_profile_lookup_prefers_the_gpu_uuid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("FREETOKEN_BENCHBW_PATH", raising=False)
    uuid = "GPU-2f3a9b1c-0000-1111-2222-333344445555"

    def write(path, name, verdict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"version": PROFILE_VERSION, "gpu": {"name": name}, "dtypes": {"bf16": verdict}}, f)

    # legacy single file only: used when the name matches, ignored otherwise
    write(default_profile_path(), "FAKE GPU", "hybrid")
    assert load_backend_recommendation("bf16", gpu_name="FAKE GPU", gpu_uuid=uuid) == "hybrid"
    assert load_backend_recommendation("bf16", gpu_name="OTHER", gpu_uuid=uuid) is None
    # this card's own file wins over the legacy one
    write(default_profile_path(uuid), "FAKE GPU", "offload")
    assert load_backend_recommendation("bf16", gpu_name="FAKE GPU", gpu_uuid=uuid) == "offload"


def test_host_numa_spec_and_node_choice(monkeypatch):
    from freetoken.moe import host_numa

    monkeypatch.setattr(host_numa, "online_nodes", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(host_numa, "node_cpus", lambda n: {n})
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1, 2, 3})
    free = {0: 40 << 30, 1: 30 << 30, 2: 2 << 30, 3: 50 << 30}
    monkeypatch.setattr(host_numa, "node_free_bytes", free.__getitem__)

    assert host_numa.parse_spec("off", 0) is None
    assert host_numa.parse_spec("1,3", 0) == [1, 3]
    assert host_numa.parse_spec("2", 0) is None  # one node is no interleave
    with pytest.raises(ValueError, match="not online"):
        host_numa.parse_spec("1,9", 0)
    # node 2 cannot hold its share of 20 GiB and is left out; the rest can
    assert host_numa.choose_nodes(20 << 30) == [0, 1, 3]
    assert host_numa.parse_spec("auto", 20 << 30) == [0, 1, 3]
    assert host_numa.parse_spec("auto", 200 << 30) is None


def test_host_numa_defaults_to_auto_and_single_node_is_a_noop(monkeypatch):
    from freetoken.engine.config import EngineConfig
    from freetoken.moe import host_numa

    assert EngineConfig.moe_host_numa == "auto"
    assert EngineConfig.moe_cpu_shard == "off"
    monkeypatch.setattr(host_numa, "online_nodes", lambda: [0])
    monkeypatch.setattr(host_numa, "node_cpus", lambda n: {0})
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0})
    monkeypatch.setattr(host_numa, "node_free_bytes", lambda n: 1 << 40)
    assert host_numa.parse_spec("auto", 1 << 30) is None


def test_host_numa_auto_falls_back_when_mbind_fails(monkeypatch):
    import ctypes

    from freetoken.moe import host_numa

    class _Libc:
        def syscall(self, *args):
            return -1

    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: _Libc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: 1)
    host_numa.set_bank_nodes([0, 1])
    host_numa.interleave(4096, 4096)  # auto: warn and drop the interleave
    assert host_numa.bank_nodes() is None
    host_numa.set_bank_nodes([0, 1], strict=True)
    with pytest.raises(OSError):
        host_numa.interleave(4096, 4096)
    host_numa.set_bank_nodes(None)


def test_host_numa_interleave_is_a_noop_without_nodes():
    from freetoken.moe import host_numa

    host_numa.set_bank_nodes(None)
    host_numa.interleave(0, 4096)  # must not touch the address
    assert host_numa.bank_nodes() is None
