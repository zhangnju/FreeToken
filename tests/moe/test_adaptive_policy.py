"""Adaptive hybrid fetch policy: cost table, sample reduction and the q solver (no GPU)."""

import numpy as np
import pytest

from freetoken.moe.adaptive.cost_model import COST_TABLE_VERSION, CostTable, FetchModel, LinearInL
from freetoken.moe.adaptive.solver import PolicySolver, best_q16, estimate_step, fetch_count, reduce_sample

NUM_LAYERS, NUM_EXPERTS, TOP_K, BS = 3, 256, 8, 4


def _table(cpu_per_route, fetch_per_expert, gpu_per_route=1e-7):
    pts = lambda per: [(l, u, per * l) for u in (1, 8, 32) for l in (4, 12, 24, 32) if u <= l]
    fetch = [(lc, f, fetch_per_expert * f) for lc in (0, 16, 32) for f in (1, 4, 16, 32)]
    anchors = {BS: {"cpu_idle": pts(cpu_per_route), "cpu_busy": pts(cpu_per_route), "gpu": pts(gpu_per_route), "fetch": fetch}}
    return CostTable(TOP_K, NUM_EXPERTS, {}, anchors)


def _all_missing_sample(misses=16):
    load = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int32)
    rec = np.full((NUM_LAYERS, NUM_EXPERTS), -2, dtype=np.int64)
    load[:, :misses] = 1
    rec[:, :misses] = np.arange(misses)
    return load, rec


def test_linear_in_l_recovers_slope_and_interpolates_u():
    f = LinearInL([(l, 2, 3.0 * l + 1) for l in (2, 4, 8)] + [(l, 10, 5.0 * l + 1) for l in (10, 20)], max_u=16)
    assert f(np.array([6]), np.array([2]))[0] == pytest.approx(19.0)
    assert f(np.array([10]), np.array([6]))[0] == pytest.approx(0.5 * (31 + 51))
    assert f(np.array([10]), np.array([99]))[0] == pytest.approx(51.0)


def test_fetch_model_interpolates_over_cpu_load():
    m = FetchModel([(0, f, 1.0 * f) for f in (2, 8)] + [(20, f, 3.0 * f) for f in (2, 8)], max_f=16)
    assert m(np.array([4]), np.array([0]))[0] == pytest.approx(4.0)
    assert m(np.array([4]), np.array([10]))[0] == pytest.approx(8.0)
    assert m(np.array([12]), np.array([20]))[0] == pytest.approx(36.0)


def test_cost_table_json_round_trip(tmp_path):
    t = _table(1e-4, 1e-4)
    path = str(tmp_path / "t.json")
    t.save(path)
    back = CostTable.load(path)
    assert back.batch_sizes() == [BS]
    a = np.array([8])
    assert back.costs(BS).cpu_idle(a, a)[0] == pytest.approx(t.costs(BS).cpu_idle(a, a)[0])
    stale = t.to_json() | {"version": COST_TABLE_VERSION + 1}
    with pytest.raises(ValueError):
        CostTable.from_json(stale)
    assert CostTable.load(str(tmp_path / "missing.json")) is None


def test_fetch_count_matches_kernel_rounding():
    m = np.array([0, 1, 3, 10, 256])
    assert fetch_count(m, 0).tolist() == [0] * 5
    assert fetch_count(m, 65536).tolist() == m.tolist()
    assert fetch_count(m, 32768).tolist() == [0, 1, 2, 5, 128]


def test_fetch_count_min_fetch_floor():
    m = np.array([0, 1, 3, 40])
    assert fetch_count(m, 0, min_fetch=1).tolist() == [0, 1, 1, 1]
    assert fetch_count(m, 65536, min_fetch=1).tolist() == m.tolist()


def test_reduce_sample_orders_misses_by_recency_then_id():
    load = np.zeros((1, 8), dtype=np.int32)
    rec = np.full((1, 8), -2, dtype=np.int64)
    load[0, [1, 2, 3, 4]] = [5, 7, 1, 2]
    rec[0, [1, 2, 3]] = [3, 9, 9]  # expert 4 is a hit
    s = reduce_sample(load, rec)
    assert s.misses.tolist() == [3]
    assert s.cum[0].tolist() == [0, 7, 8, 13]  # expert 2, 3 (tie on recency -> lower id first: 2), then 1
    assert s.hit_load.tolist() == [2] and s.hit_uniq.tolist() == [1]


def test_reduce_sample_by_load_ranks_the_busiest_miss_first():
    load = np.zeros((1, 8), dtype=np.int32)
    rec = np.full((1, 8), -2, dtype=np.int64)
    load[0, [1, 2, 3]] = [5, 7, 1]
    rec[0, [1, 2, 3]] = [9, 3, 3]
    s = reduce_sample(load, rec, by_load=True)
    assert s.cum[0].tolist() == [0, 7, 12, 13]  # 2 (load 7), 1 (5), 3 (1); recency would give 1, 2, 3


@pytest.mark.parametrize(
    "cpu, fetch, lo, hi",
    [
        (1e-3, 1e-5, 16, 16),  # CPU slow, PCIe cheap -> fetch every miss
        (1e-6, 1e-3, 0, 0),  # CPU fast, PCIe slow -> compute every miss on the CPU
        (1e-4, 1e-4, 7, 9),  # balanced -> split
    ],
)
def test_solver_picks_the_cheaper_side(cpu, fetch, lo, hi):
    load, rec = _all_missing_sample(16)
    q16, _ = best_q16(_table(cpu, fetch), BS, [reduce_sample(load, rec)])
    assert lo <= int(fetch_count(np.array([16]), q16)[0]) <= hi


def test_reuse_credit_makes_the_solver_pay_for_experts_that_recur():
    load, rec = _all_missing_sample(16)
    sample = reduce_sample(load, rec)
    table = _table(1e-3, 2e-2)  # the first fetch (20 ms) costs more than the whole step on the CPU (16 ms)
    q0, _ = best_q16(table, BS, [sample])
    assert int(fetch_count(np.array([16]), q0)[0]) == 0
    q, _ = best_q16(table, BS, [sample], reuse_weight=10.0)  # but every expert is active again each step
    assert int(fetch_count(np.array([16]), q)[0]) >= 1
    quiet = reduce_sample(load, rec)
    quiet.active = np.zeros_like(quiet.active)  # nobody recurs: nothing to credit
    q, _ = best_q16(table, BS, [quiet], reuse_weight=10.0)
    assert int(fetch_count(np.array([16]), q)[0]) == 0


def test_estimate_step_is_max_of_cpu_and_gpu_plus_fetch():
    t = _table(1e-4, 1e-4)
    load, rec = _all_missing_sample()
    s = reduce_sample(load, rec)
    half = estimate_step(t, BS, s, 32768)
    none = estimate_step(t, BS, s, 0)
    assert half < none


def test_cpu_slowdown_scales_with_fetch_duty():
    t = _table(1e-4, 1e-4)
    t.anchors[BS]["cpu_busy"] = [(l, u, 2 * 1e-4 * l) for l, u, _ in t.anchors[BS]["cpu_idle"]]
    c = t.costs(BS)
    lc, uc, lg, ug = (np.array([16]),) * 4
    idle = c.layer_time(lc, uc, lg, ug, np.array([0]))[0]
    short = c.layer_time(lc, uc, lg, ug, np.array([1]))[0]
    long_ = c.layer_time(lc, uc, lg, ug, np.array([16]))[0]
    assert idle == pytest.approx(16e-4)
    assert idle < short < 2 * idle  # a brief fetch barely slows the CPU
    assert long_ == pytest.approx(32e-4)  # a fetch spanning the CPU window pays the full busy time


def test_policy_solver_thread_publishes_per_batch_size():
    solver = PolicySolver(_table(1e-3, 1e-5), window=2)
    try:
        solver.submit(BS, *_all_missing_sample())
        for _ in range(200):
            if BS in solver.snapshot():
                break
            import time

            time.sleep(0.05)
        assert int(fetch_count(np.array([16]), solver.snapshot()[BS])[0]) == 16
    finally:
        solver.close()


def _hybrid_cache(num_layers=2, num_experts=16, cache_size=32):
    import torch

    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.moe.offload_cache import OffloadMoeCache

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    sources = {
        "gate_up": [torch.randn(num_experts, 64, 32, dtype=torch.bfloat16).pin_memory() for _ in range(num_layers)],
        "down": [torch.randn(num_experts, 32, 32, dtype=torch.bfloat16).pin_memory() for _ in range(num_layers)],
    }
    cache = OffloadMoeCache(
        num_layers=num_layers, num_experts=num_experts, cache_size=cache_size, device=torch.device("cuda"),
        decode_target="hybrid", hybrid_max_fetch=num_experts,
    )
    cache.set_bank_sources(sources)
    return cache


def test_device_policy_row_sets_the_fetch_count(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from freetoken.moe import offload_kernels

    monkeypatch.setattr(offload_kernels, "ADAPTIVE_MIN_FETCH", 0)
    cache = _hybrid_cache()
    cache.enable_adaptive(max_bs=4, ring=2, q16=0)
    cache.adaptive.policy_q16[3] = 32768
    cache.adaptive.policy_q16[2] = 65536
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device="cuda")
    w = torch.rand(2, 4, device="cuda")
    for row, fetched in [(1, 0), (3, 4), (2, 8)]:
        cache.reset()
        cache.ensure_experts_hybrid(0, ids.clone(), w, policy_row=row)
        assert cache.num_missing_full.item() == 8
        assert cache.num_indices.item() == fetched


def test_instrumentation_ring_records_load_and_misses():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cache = _hybrid_cache()
    cache.enable_adaptive(max_bs=4, ring=2, q16=65536)
    ids = torch.tensor([[0, 0, 1, 2], [2, 2, 3, 5]], dtype=torch.int32, device="cuda")
    w = torch.rand(2, 4, device="cuda")
    cache.reset()
    cache.adaptive.instr_idx.fill_(1)
    cache.ensure_experts_hybrid(1, ids.clone(), w, policy_row=2)
    load = cache.adaptive.instr_load[1, 1].cpu()
    rec = cache.adaptive.instr_rec[1, 1].cpu()
    assert load.tolist() == torch.bincount(ids.flatten().long().cpu(), minlength=16).tolist()
    assert (rec[[0, 1, 2, 3, 5]] == -1).all() and (rec[[4, 6, 7]] == -2).all()
    assert (cache.adaptive.instr_load[0] == 0).all()

    cache.adaptive.instr_idx.fill_(0)
    cache.ensure_experts_hybrid(1, ids.clone(), w, policy_row=2)  # all resident now: hits are not missing
    assert (cache.adaptive.instr_rec[0, 1] == -2).all()
    assert cache.adaptive.instr_load[0, 1].sum().item() == 8

    cache.adaptive.instr_idx.fill_(-1)
    cache.adaptive.instr_load.zero_()
    cache.ensure_experts_hybrid(1, ids.clone(), w, policy_row=2)
    assert (cache.adaptive.instr_load == 0).all()


def test_fetch_by_load_picks_the_busiest_misses(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from freetoken.moe import offload_kernels

    monkeypatch.setattr(offload_kernels, "HYBRID_FETCH_BY_LOAD", True)
    monkeypatch.setattr(offload_kernels, "ADAPTIVE_MIN_FETCH", 0)
    cache = _hybrid_cache()
    cache.enable_adaptive(max_bs=4, ring=2, q16=0)
    cache.adaptive.policy_q16[2] = 16384  # a quarter of 4 misses = 1 fetch
    ids = torch.tensor([[0, 1, 1, 1], [2, 2, 3, 3]], dtype=torch.int32, device="cuda")  # loads 0:1 1:3 2:2 3:2
    w = torch.rand(2, 4, device="cuda")
    cache.reset()
    cache.ensure_experts_hybrid(0, ids.clone(), w, policy_row=2)
    assert cache.num_indices.item() == 1
    assert cache.src_indices[0].item() == 1  # expert 1 carries the most routes


def test_device_policy_min_fetch_floor(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from freetoken.moe import offload_kernels

    cache = _hybrid_cache()
    cache.enable_adaptive(max_bs=4, ring=1, q16=0)
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device="cuda")
    w = torch.rand(2, 4, device="cuda")
    from freetoken.moe.adaptive.buffers import pack_policy

    for floor in (0, 1, 3):
        cache.adaptive.policy_q16[1] = pack_policy(0, floor)  # the floor rides in the row, so it changes between replays
        cache.reset()
        cache.ensure_experts_hybrid(0, ids.clone(), w, policy_row=1)
        assert cache.num_indices.item() == floor


def _drive(sel, rate_of, steps):
    for _ in range(steps):
        sel.record(8, 8 / rate_of(sel.floor))


def test_floor_selector_keeps_the_default_unless_another_is_clearly_faster():
    from freetoken.moe.adaptive.floor_select import FloorSelector

    sel = FloorSelector(arms=(1, 0, 2), trial=40, rounds=2)
    assert sel.floor == 1 and sel.exploring
    _drive(sel, {1: 100.0, 0: 101.0, 2: 99.0}.get, 40 * 6)  # 1% apart: inside the margin
    assert not sel.exploring and sel.floor == 1


def test_floor_selector_switches_to_the_faster_floor_and_searches_again_later():
    from freetoken.moe.adaptive.floor_select import FloorSelector

    sel = FloorSelector(arms=(1, 0, 2), trial=40, rounds=2, hold=100)
    _drive(sel, {1: 100.0, 0: 130.0, 2: 90.0}.get, 40 * 6)
    assert not sel.exploring and sel.floor == 0
    _drive(sel, lambda f: 100.0, 100)  # the hold ends: explore again, starting from the default
    assert sel.exploring and sel.floor == 1


def test_floor_selector_ignores_the_transient_after_a_switch():
    from freetoken.moe.adaptive.floor_select import FloorSelector

    sel = FloorSelector(arms=(1, 0), trial=40, rounds=1)
    for step in range(40):  # arm 1: fast only once the cache has adapted
        sel.record(8, 8 / (100.0 if step >= 10 else 10.0))
    for _ in range(40):
        sel.record(8, 8 / 101.0)
    assert sel.floor == 1  # 101 vs 100 is inside the margin once the first quarter is dropped


def test_policy_tuner_finds_floor_then_scale_and_keeps_defaults_when_flat():
    from freetoken.moe.adaptive.floor_select import PolicyTuner

    rate = lambda f, sc: {0: 130.0, 1: 100.0, 2: 90.0}[f] * {1.0: 1.0, 0.5: 1.2, 0.25: 0.9}[sc]
    t = PolicyTuner(floors=(1, 0, 2), scales=(1.0, 0.5, 0.25), trial=40, rounds=2, hold=100)
    assert (t.floor, t.scale) == (1, 1.0) and t.exploring
    for _ in range(40 * 6 + 40 * 6):
        t.record(8, 8 / rate(t.floor, t.scale))
    assert not t.exploring and (t.floor, t.scale) == (0, 0.5)  # the scale was searched with the winning floor fixed
    for _ in range(100):  # the hold ends: both searches start over from the defaults
        t.record(8, 8 / rate(t.floor, t.scale))
    assert t.exploring and (t.floor, t.scale) == (1, 1.0)
    flat = PolicyTuner(floors=(1, 0), scales=(1.0, 0.5), trial=40, rounds=1)
    for _ in range(40 * 4):
        flat.record(8, 0.08)
    assert (flat.floor, flat.scale) == (1, 1.0)


def _plan():
    from freetoken.moe.adaptive.cost_model import PrefillPlan, PrefillPoint

    return PrefillPlan(
        [
            PrefillPoint(256, 0.010, {0: 0.012, 32768: 0.011}),  # streaming wins
            PrefillPoint(8, 0.010, {0: 0.002, 32768: 0.004, 65536: 0.006}),
            PrefillPoint(64, 0.010, {0: 0.009, 32768: 0.005, 65536: 0.007}),
        ]
    )


def test_prefill_plan_picks_the_profiled_way_by_chunk_size():
    plan = _plan()
    assert [p.tokens for p in plan.points] == [8, 64, 256]  # sorted
    assert plan.choose(1) == 0 and plan.choose(8) == 0  # a size at or below the smallest profiled one
    assert plan.choose(9) == 32768 and plan.choose(64) == 32768  # rounds up to the next profiled size
    assert plan.choose(65) is None and plan.choose(256) is None  # streaming wins there
    assert plan.choose(257) is None  # past the largest profiled size
    assert plan.crossover() == 64


def test_prefill_plan_round_trips_through_the_cost_table(tmp_path):
    t = _table(1e-4, 1e-4)
    t.prefill = _plan()
    path = str(tmp_path / "t.json")
    t.save(path)
    back = CostTable.load(path)
    assert back.prefill is not None
    assert [back.prefill.choose(n) for n in (4, 40, 100, 999)] == [t.prefill.choose(n) for n in (4, 40, 100, 999)]
    t.prefill = None
    t.save(path)
    assert CostTable.load(path).prefill is None


def test_prefill_buckets_are_quarter_octaves():
    from freetoken.moe.adaptive.prefill_select import bucket_of

    assert [bucket_of(n) for n in (1, 8, 9, 10, 16, 17, 100, 512)] == [8, 8, 10, 10, 16, 19, 108, 512]
    assert all(bucket_of(n) >= n for n in range(1, 600))
    assert all(bucket_of(n) <= 1.25 * n or n < 12 for n in range(1, 600))


def _selector(prior_hybrid):
    from freetoken.moe.adaptive.cost_model import PrefillPlan, PrefillPoint
    from freetoken.moe.adaptive.prefill_select import PrefillSelector

    hybrid_t, stream_t = (0.002, 0.010) if prior_hybrid else (0.020, 0.010)
    return PrefillSelector(PrefillPlan([PrefillPoint(64, stream_t, {16384: hybrid_t}), PrefillPoint(512, 0.010, {16384: 0.02})]), 512)


def _run(sel, n, hybrid_s, stream_s, chunks):
    """Drive ``chunks`` prefill chunks of n tokens whose real costs are given; return the arms used."""
    arms = []
    for _ in range(chunks):
        bucket, q16 = sel.choose(n)
        arms.append(q16 is not None)
        sel.record(bucket, q16 is not None, n, hybrid_s if q16 is not None else stream_s)
    return arms


def test_prefill_selector_eligibility_is_rank_independent():
    sel = _selector(prior_hybrid=True)
    assert [sel.eligible(n) for n in (1, 64, 512, 513, 1000)] == [True, True, True, False, False]


def test_prefill_selector_trusts_the_profile_then_checks_the_other_way_once():
    sel = _selector(prior_hybrid=True)
    arms = _run(sel, 64, hybrid_s=0.003, stream_s=0.010, chunks=20)
    assert arms[0] is True and arms[1] is False  # the prior first, then one stream chunk to measure it
    assert all(arms[2:])  # hybrid really is faster: it stays


def test_prefill_selector_abandons_a_profile_that_was_too_optimistic():
    sel = _selector(prior_hybrid=True)
    arms = _run(sel, 64, hybrid_s=0.030, stream_s=0.010, chunks=40)  # hybrid is 3x slower in practice
    assert arms[0] is True and not any(arms[2:20])  # after the two probes it streams
    assert sum(arms) <= 3  # and re-tries hybrid only on the periodic re-exploration (the 32nd chunk onwards)


def test_prefill_selector_streams_where_the_profile_says_so_and_rarely_probes():
    sel = _selector(prior_hybrid=False)
    arms = _run(sel, 64, hybrid_s=0.020, stream_s=0.010, chunks=100)
    assert not arms[0] and sum(arms) <= 2
    assert _selector(True).choose(600) == (None, None)  # beyond the largest hybrid size: stream, nothing to time


def test_prefill_selector_finds_a_faster_hybrid_the_profile_missed():
    sel = _selector(prior_hybrid=False)
    arms = _run(sel, 64, hybrid_s=0.002, stream_s=0.010, chunks=140)  # the profile said stream, practice says hybrid
    assert arms[-10:] == [True] * 10


def _hybrid_everywhere_selector():
    """A profile that (wrongly, as on a TP host) prices hybrid below streaming at every chunk size."""
    from freetoken.moe.adaptive.cost_model import PrefillPlan, PrefillPoint
    from freetoken.moe.adaptive.prefill_select import PrefillSelector

    return PrefillSelector(PrefillPlan([PrefillPoint(64, 0.010, {16384: 0.002}), PrefillPoint(512, 0.010, {16384: 0.004})]), 512)


def test_prefill_explore_interval_bounds_the_cost_of_re_trying_a_much_slower_arm():
    from freetoken.moe.adaptive.prefill_select import EXPLORE_EVERY, explore_interval

    assert explore_interval(0.030, 0.010) == EXPLORE_EVERY  # 3x: the usual cadence
    assert explore_interval(0.140, 0.010) == 130  # 14x: one slow chunk per 130 keeps the overhead at 10%
    sel = _hybrid_everywhere_selector()
    arms = _run(sel, 64, hybrid_s=0.140, stream_s=0.010, chunks=200)
    assert arms[:2] == [True, False] and sum(arms) <= 2  # the prior, then at most one re-try in 200 chunks


def test_prefill_selector_streams_a_bigger_chunk_once_hybrid_lost_at_a_smaller_one():
    sel = _hybrid_everywhere_selector()
    _run(sel, 64, hybrid_s=0.140, stream_s=0.010, chunks=4)  # 64-token chunks: hybrid measured 14x slower
    assert sel.choose(300)[1] is None  # 300 tokens: hybrid's CPU share only grows, so no hybrid trial chunk
    arms = _run(sel, 300, hybrid_s=0.5, stream_s=0.010, chunks=100)
    assert sum(arms) == 0  # and no probe within the next 100 chunks either (it lost 14x below)
    fresh = _hybrid_everywhere_selector()
    assert fresh.choose(300)[1] is not None  # without that evidence the profile's pick still runs first


def test_cost_table_keeps_the_slowest_rank():
    import torch

    from freetoken.moe.adaptive.profiler import _slowest_rank

    pts = {"cpu_idle": [(1, 1, 0.1), (2, 2, 0.2)], "gpu": [(1, 1, 0.3)], "fetch": [(0, 4, 0.05)]}

    def reduce_max(t):  # the other rank's times, in sorted-key order: cpu_idle x2, fetch, gpu
        torch.maximum(t, torch.tensor([0.15, 0.1, 0.07, 0.3], dtype=torch.float64), out=t)

    out = _slowest_rank(pts, reduce_max)
    assert out["cpu_idle"] == [(1, 1, 0.15), (2, 2, 0.2)]
    assert out["fetch"] == [(0, 4, 0.07)]
    assert out["gpu"] == [(1, 1, 0.3)]
