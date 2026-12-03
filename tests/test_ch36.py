"""Rigorous pytest suite for Chapter 36 (Inside a modern inference engine).

Covers:
  - PagedAttention KV block-table mechanics, CoW refcounting, fragmentation bounds
  - Decimal GB vs binary GiB pool sizing (Framework 4 bridge)
  - Discrete-event scheduler (static, continuous, chunked prefill), UML FSM invariants
  - Preemption recompute-vs-CPU-swap analytical crossover verification
  - CUDA Graph / piecewise decode latency and attention backend selection
  - Aldermoor 8x H100 zero-preemption reservation invariants
  - Deterministic end-to-end Lab 36.1 execution and summary.json schema
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch36.run_ch36 import run_lab
from shlh.enginecore.paged_kv import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    KVExhaustedError,
    KVGeometry,
    PagedKVManager,
    block_size_sweep,
    evaluate_contiguous_vs_paged,
    simulate_cow_parallel_sampling,
    size_kv_pool,
)
from shlh.enginecore.preemption_and_kernels import (
    PreemptionHardwareModel,
    compare_recompute_vs_swap,
    compute_aldermoor_zero_preemption_reservation,
    model_cuda_graph_decode_step,
    preemption_crossover_length,
    select_attention_backend,
)
from shlh.enginecore.scheduler import (
    EngineHardwareProfile,
    RequestSpec,
    RequestState,
    SchedulerConfig,
    _SimRequest,
    build_saffron_mixed_workload,
    estimate_iteration_ms,
    simulate_engine,
)


def _default_hw() -> EngineHardwareProfile:
    return EngineHardwareProfile(
        name="Gemma-4-31B-FP8-H100",
        active_params=30.7e9,
        weights_bytes=30.7e9,
        num_full_attn_layers=10,
        d_model=5120,
        kv_bytes_per_token=40_960,
        effective_flops=990e12,
        effective_hbm_bw=2500e9,
        step_overhead_ms=0.28,
        swap_bw_bytes_per_s=48e9,
    )


# ---------------------------------------------------------------------------
# 1. PagedAttention KV Block-Table & Memory Sizing Tests
# ---------------------------------------------------------------------------


def test_kv_geometry_bytes_per_token_and_gb_vs_gib_sizing() -> None:
    gemma = KVGeometry(
        name="Gemma-4-31B",
        num_full_attn_layers=10,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2.0,
        fixed_sliding_window_bytes=839_000_000,
    )
    # 2 (K+V) * 10 layers * 8 kv_heads * 128 head_dim * 2 bytes = 40,960 B/token
    assert gemma.bytes_per_token == 40_960
    assert gemma.bytes_per_block(16) == 655_360
    # 44,500 tokens: 0.839 GB + 44,500 * 40,960 = 2.66172 GB (matches Ch 8's 2.662 GB)
    assert math.isclose(gemma.sequence_kv_bytes(44_500) / BYTES_PER_GB, 2.66172, rel_tol=1e-5)

    sizing = size_kv_pool(
        gemma,
        num_gpus_tp=1,
        gpu_vram_gb=80.0,
        gpu_memory_utilization=0.90,
        weights_gb=30.7,
        activation_and_graph_reserve_gb=2.0,
        block_size=16,
    )
    assert math.isclose(sizing.usable_kv_gb, 39.3, rel_tol=1e-6)
    expected_gib = (39.3 * BYTES_PER_GB) / BYTES_PER_GIB
    assert math.isclose(sizing.usable_kv_gib, expected_gib, abs_tol=1e-3)
    assert sizing.num_physical_blocks == int(39.3 * BYTES_PER_GB) // 655_360


def test_paged_kv_allocate_append_free_and_waste_bound() -> None:
    mgr = PagedKVManager(num_physical_blocks=64, block_size=16)
    tbl = mgr.allocate_sequence("s1", 33)  # needs 3 blocks (16 + 16 + 1), slack = 15
    assert len(tbl) == 3
    assert mgr.num_used_blocks == 3
    rep = mgr.fragmentation_report()
    assert rep.max_internal_waste_per_seq == 15
    assert rep.max_internal_waste_per_seq <= mgr.block_size - 1
    assert rep.external_fragmentation_tokens == 0

    # Appending 15 tokens fills slack with 0 new blocks
    tbl2, cow = mgr.append_tokens("s1", 15)
    assert len(tbl2) == 3 and cow == 0
    assert mgr.fragmentation_report().internal_waste_tokens == 0

    # Appending 1 more token allocates block #4
    tbl3, cow2 = mgr.append_tokens("s1", 1)
    assert len(tbl3) == 4 and cow2 == 0

    freed = mgr.free_sequence("s1")
    assert freed == 4
    assert mgr.num_used_blocks == 0
    assert mgr.num_free_blocks == 64


def test_paged_kv_cow_fork_materialises_only_on_unaligned_tail_write() -> None:
    mgr = PagedKVManager(num_physical_blocks=100, block_size=16)
    # 37 tokens = 2 full blocks (32) + 1 partial tail block (5 tokens filled)
    src_tbl = mgr.allocate_sequence("parent", 37)
    dst_tbl = mgr.fork_sequence("parent", "child")
    assert src_tbl == dst_tbl
    assert mgr.num_used_blocks == 3
    for bid in src_tbl:
        assert mgr.blocks[bid].ref_count == 2

    # Mutate child by appending 1 token -> must CoW ONLY the trailing block!
    child_tbl, cow_events = mgr.append_tokens("child", 1)
    assert cow_events == 1
    assert mgr.cow_copy_events == 1
    assert child_tbl[:2] == src_tbl[:2]  # prefix blocks remain shared!
    assert child_tbl[2] != src_tbl[2]  # tail block diverged cleanly
    assert mgr.blocks[src_tbl[0]].ref_count == 2
    assert mgr.blocks[src_tbl[2]].ref_count == 1
    assert mgr.blocks[child_tbl[2]].ref_count == 1
    assert mgr.num_used_blocks == 4

    # Free parent -> prefix blocks drop to ref_count=1 (still held by child), parent tail freed
    freed_parent = mgr.free_sequence("parent")
    assert freed_parent == 1
    assert mgr.num_used_blocks == 3

    # Free child -> remaining 3 blocks return to free pool
    freed_child = mgr.free_sequence("child")
    assert freed_child == 3
    assert mgr.num_used_blocks == 0


def test_paged_kv_exhaustion_raises_clean_error() -> None:
    mgr = PagedKVManager(num_physical_blocks=4, block_size=16)
    mgr.allocate_sequence("a", 64)  # consumes all 4 blocks
    assert mgr.num_free_blocks == 0
    with pytest.raises(KVExhaustedError):
        mgr.allocate_sequence("b", 1)
    with pytest.raises(KVExhaustedError):
        mgr.append_tokens("a", 1)


def test_cow_parallel_sampling_matches_analytical_closed_form() -> None:
    aligned = simulate_cow_parallel_sampling(
        prompt_tokens=4096, decode_tokens=256, num_candidates=4, block_size=16
    )
    assert aligned["cow_copy_events"] == 0
    assert aligned["physical_blocks_saved"] == aligned["analytical_blocks_saved"]
    assert aligned["physical_blocks_saved"] == 3 * (4096 // 16)

    unaligned = simulate_cow_parallel_sampling(
        prompt_tokens=4005, decode_tokens=256, num_candidates=8, block_size=16
    )
    # 7 forks mutate the shared partial tail block -> 7 CoW copies (8th keeps original)
    assert unaligned["cow_copy_events"] == 7
    assert unaligned["physical_blocks_saved"] == unaligned["analytical_blocks_saved"]
    assert unaligned["memory_saved_pct"] > 80.0


def test_contiguous_vs_paged_and_block_size_sweep_invariants() -> None:
    specs = [(1200, 2048), (1500, 2048), (950, 2048), (3800, 8192), (1100, 2048)]
    comp = evaluate_contiguous_vs_paged(specs, max_model_len=32_768, block_size=16)
    assert comp["static_contiguous"]["waste_pct"] > 90.0
    assert comp["paged_attention"]["internal_waste_pct"] < 1.0
    assert comp["paged_attention"]["max_internal_waste_per_seq"] <= 15
    assert comp["paged_attention"]["concurrency_gain_vs_static_x"] > 10.0

    sweep = block_size_sweep([a for a, _ in specs], block_sizes=(8, 16, 32, 64))
    # Larger block sizes strictly decrease block-table metadata bytes
    table_bytes = [row["block_table_bytes"] for row in sweep]
    assert table_bytes == sorted(table_bytes, reverse=True)


def test_invalid_inputs_rejected_in_paged_kv() -> None:
    with pytest.raises(ValueError):
        PagedKVManager(num_physical_blocks=0, block_size=16)
    with pytest.raises(ValueError):
        PagedKVManager(num_physical_blocks=10, block_size=0)
    mgr = PagedKVManager(num_physical_blocks=10, block_size=16)
    mgr.allocate_sequence("dup", 10)
    with pytest.raises(ValueError):
        mgr.allocate_sequence("dup", 10)
    with pytest.raises(KeyError):
        mgr.free_sequence("missing")


# ---------------------------------------------------------------------------
# 2. Request Lifecycle FSM & Roofline Step Estimator Tests
# ---------------------------------------------------------------------------


def test_request_lifecycle_fsm_enforces_legal_and_illegal_transitions() -> None:
    req = _SimRequest(spec=RequestSpec("r1", "triage", 0.0, 100, 10))
    req.transition(0.0, RequestState.PREFILLING)
    req.transition(10.0, RequestState.DECODING)
    req.transition(20.0, RequestState.PREEMPTED)
    req.transition(20.0, RequestState.WAITING)
    req.transition(30.0, RequestState.PREFILLING)
    req.transition(40.0, RequestState.DECODING)
    req.transition(50.0, RequestState.FINISHED)
    assert req.state == RequestState.FINISHED

    # Terminal state cannot transition out
    with pytest.raises(RuntimeError):
        req.transition(60.0, RequestState.DECODING)

    # Cannot jump directly from WAITING to DECODING without PREFILLING
    req2 = _SimRequest(spec=RequestSpec("r2", "triage", 0.0, 100, 10))
    with pytest.raises(RuntimeError):
        req2.transition(1.0, RequestState.DECODING)


def test_roofline_ridge_point_and_compute_vs_memory_regimes() -> None:
    hw = _default_hw()
    # FP8 weights (1 B/param), 990 TFLOP/s, 2.5 TB/s -> ridge = 990 / (2 * 2.5) = 198 tokens
    assert math.isclose(hw.ridge_tokens, 198.0, rel_tol=1e-6)

    # Single decode token is strongly memory-bound
    step_dec, comp_dec, mem_dec = estimate_iteration_ms(
        hw, prefill_chunks=[], decode_kv_lengths=[2048]
    )
    assert mem_dec > comp_dec
    assert math.isclose(step_dec, mem_dec + hw.step_overhead_ms, rel_tol=1e-6)

    # 512-token chunked prefill is compute-bound (512 > 198 ridge)
    step_pre, comp_pre, mem_pre = estimate_iteration_ms(
        hw, prefill_chunks=[(512, 0)], decode_kv_lengths=[2048]
    )
    assert comp_pre > mem_pre
    assert math.isclose(step_pre, comp_pre + hw.step_overhead_ms, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. Scheduler Simulation (Static vs Continuous vs Chunked Prefill) Tests
# ---------------------------------------------------------------------------


def test_chunked_prefill_eliminates_saffron_itl_spike_vs_continuous() -> None:
    hw = _default_hw()
    trace = build_saffron_mixed_workload(num_triage=24, num_contracts=2, seed=20261203)

    cont = simulate_engine(
        trace,
        hw,
        SchedulerConfig(policy="continuous", kv_pool_blocks=60_000, itl_sla_ms=50.0),
    )
    chunked = simulate_engine(
        trace,
        hw,
        SchedulerConfig(
            policy="chunked_prefill",
            max_num_batched_tokens=512,
            kv_pool_blocks=60_000,
            itl_sla_ms=50.0,
        ),
    )
    assert cont["requests_finished"] == len(trace)
    assert chunked["requests_finished"] == len(trace)
    # Unchunked continuous suffers >2,400 ms freeze from 38k contract prefill
    assert cont["short_itl_max_ms"] > 2400.0
    # Chunked prefill B=512 bounds max ITL strictly under 50 ms SLA!
    assert chunked["short_itl_max_ms"] < 50.0
    assert chunked["short_goodput_pct"] > cont["short_goodput_pct"]


def test_static_batching_causes_severe_ttft_queueing_delay() -> None:
    hw = _default_hw()
    trace = build_saffron_mixed_workload(num_triage=24, num_contracts=2, seed=20261203)
    static_res = simulate_engine(
        trace,
        hw,
        SchedulerConfig(policy="static", static_batch_size=8, kv_pool_blocks=60_000),
    )
    chunked_res = simulate_engine(
        trace,
        hw,
        SchedulerConfig(
            policy="chunked_prefill", max_num_batched_tokens=512, kv_pool_blocks=60_000
        ),
    )
    assert static_res["short_ttft_p95_ms"] > 2.0 * chunked_res["short_ttft_p95_ms"]
    assert chunked_res["output_tok_per_s"] > static_res["output_tok_per_s"]


def test_chunked_prefill_itl_scales_monotonically_with_token_budget() -> None:
    hw = _default_hw()
    trace = build_saffron_mixed_workload(num_triage=18, num_contracts=2, seed=42)
    max_itls = []
    for budget in (256, 512, 1024, 2048, 4096):
        res = simulate_engine(
            trace,
            hw,
            SchedulerConfig(
                policy="chunked_prefill",
                max_num_batched_tokens=budget,
                kv_pool_blocks=60_000,
            ),
        )
        max_itls.append(res["short_itl_max_ms"])
    assert max_itls == sorted(max_itls)
    assert max_itls[-1] > 8.0 * max_itls[0]


def test_scheduler_handles_preemption_and_client_abort_without_kv_leak() -> None:
    hw = _default_hw()
    stress = [
        RequestSpec("r0", "triage", 0.0, 640, 100),
        RequestSpec("r1", "triage", 10.0, 640, 100),
        RequestSpec("r2", "triage", 20.0, 640, 100),
        RequestSpec("r3", "triage", 30.0, 640, 100),
        RequestSpec("r_abort", "triage", 40.0, 640, 100, abort_at_ms=220.0),
    ]
    res_recomp = simulate_engine(
        stress,
        hw,
        SchedulerConfig(
            policy="chunked_prefill",
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            kv_pool_blocks=170,
            preemption_mode="recompute",
        ),
    )
    res_swap = simulate_engine(
        stress,
        hw,
        SchedulerConfig(
            policy="chunked_prefill",
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            kv_pool_blocks=170,
            preemption_mode="swap",
        ),
    )
    assert res_recomp["requests_finished"] == 4
    assert res_recomp["requests_aborted"] == 1
    assert res_recomp["preemption_count"] >= 1
    assert res_swap["preemption_count"] >= 1
    assert res_swap["swap_pause_ms"] > 0.0


def test_scheduler_rejects_invalid_policy_and_empty_requests() -> None:
    hw = _default_hw()
    with pytest.raises(ValueError):
        simulate_engine(
            [RequestSpec("r0", "t", 0.0, 64, 8)],
            hw,
            SchedulerConfig(policy="bogus"),
        )
    with pytest.raises(ValueError):
        simulate_engine([], hw, SchedulerConfig(policy="continuous"))


# ---------------------------------------------------------------------------
# 4. Preemption Recompute vs Swap Crossover Tests
# ---------------------------------------------------------------------------


def test_preemption_crossover_exact_root_agreement() -> None:
    moe_hw = PreemptionHardwareModel(
        name="MoE-120B-A5.1B",
        active_params=5.1e9,
        num_full_attn_layers=36,
        d_model=4096,
        kv_bytes_per_token=131_072,
        effective_prefill_flops=990e12,
        effective_pcie_bw_bytes_per_s=12e9,
    )
    cross = preemption_crossover_length(moe_hw)
    assert cross["regime"] == "recompute_short_swap_long"
    l_star = cross["crossover_tokens"]
    assert isinstance(l_star, int) and 30_000 < l_star < 45_000

    # Just below L*, recompute is faster; just above L*, swap is faster; at L* they match!
    at_star = compare_recompute_vs_swap(moe_hw, l_star)
    assert math.isclose(at_star.recompute_total_ms, at_star.swap_roundtrip_ms, rel_tol=1e-3)
    below = compare_recompute_vs_swap(moe_hw, l_star // 4)
    above = compare_recompute_vs_swap(moe_hw, l_star * 2)
    assert below.faster_policy == "recompute"
    assert above.faster_policy == "swap"


def test_dense_high_param_on_pcie5_swap_dominates() -> None:
    dense_hw = PreemptionHardwareModel(
        name="Gemma-4-31B-PCIe5",
        active_params=30.7e9,
        num_full_attn_layers=10,
        d_model=5120,
        kv_bytes_per_token=40_960,
        effective_prefill_flops=990e12,
        effective_pcie_bw_bytes_per_s=48e9,
    )
    cross = preemption_crossover_length(dense_hw)
    assert cross["regime"] == "swap_dominates_beyond_dma_amortisation"
    comp = compare_recompute_vs_swap(dense_hw, 4096)
    assert comp.faster_policy == "swap"
    assert comp.speedup_ratio > 20.0


# ---------------------------------------------------------------------------
# 5. CUDA Graphs & Attention Backend Selector Tests
# ---------------------------------------------------------------------------


def test_cuda_graph_ordering_and_monotone_speedup_compression() -> None:
    rows = model_cuda_graph_decode_step(
        weights_bytes=8.0e9,
        kv_bytes_per_seq=131_072 * 2048,
        hbm_bw_bytes_per_s=2500e9,
        num_layers=32,
        kernels_per_layer=16,
        eager_launch_us_per_kernel=12.0,
        batch_sizes=(1, 4, 16, 64, 128),
    )
    speedups = []
    for r in rows:
        assert r["full_graph_step_ms"] < r["piecewise_graph_step_ms"] < r["eager_step_ms"]
        assert r["full_graph_decode_tok_s"] > r["eager_decode_tok_s"]
        speedups.append(r["speedup_full_vs_eager_x"])
    # Speedup must be >2x at B=1 and decline monotonically as GPU HBM time dominates at large B
    assert speedups[0] > 2.0
    assert speedups == sorted(speedups, reverse=True)


def test_attention_backend_selector_covers_architectures_and_mla() -> None:
    h100_bf16 = select_attention_backend(
        compute_capability="sm_90", kv_dtype="bf16", head_dim=128
    )
    assert "FlashAttention-3" in h100_bf16.backend
    assert h100_bf16.supports_paged_kv is True

    h100_mla = select_attention_backend(
        compute_capability="sm_90", kv_dtype="bf16", head_dim=576, uses_mla=True
    )
    assert "FlashMLA" in h100_mla.backend
    assert h100_mla.recommended_block_size == 64

    ada_fp8 = select_attention_backend(
        compute_capability="sm_89", kv_dtype="fp8_e4m3", head_dim=128
    )
    assert ada_fp8.backend == "FlashInfer"

    a100_bf16 = select_attention_backend(
        compute_capability="sm_80", kv_dtype="bf16", head_dim=128
    )
    assert a100_bf16.backend == "FlashAttention-2"

    t4 = select_attention_backend(
        compute_capability="sm_75", kv_dtype="fp16", head_dim=128
    )
    assert "fallback" in t4.backend.lower()

    with pytest.raises(ValueError):
        select_attention_backend(compute_capability="sm_90", kv_dtype="int4", head_dim=128)


# ---------------------------------------------------------------------------
# 6. Aldermoor 8x H100 Zero-Preemption Reservation Tests
# ---------------------------------------------------------------------------


def test_aldermoor_baseline_and_hardened_zero_preemption_reservation() -> None:
    res = compute_aldermoor_zero_preemption_reservation()
    # Matches Chapter 8 exact case ledger: 2 replicas x 180 = 360 records
    assert res["chapter8_baseline"]["usable_kv_gb_per_replica"] == 218.4
    assert res["chapter8_baseline"]["concurrency_per_replica"] == 180
    assert res["chapter8_baseline"]["node_concurrency"] == 360

    # Under p99 output tails + 2 GB/GPU graph reserve, naive 180 seqs overflows!
    risk = res["tail_overflow_risk_if_unhardened"]
    assert risk["block_deficit"] > 0
    assert risk["forced_preemptions_per_replica"] >= 15

    # Hardened reservation guarantees 0 preemptions and stays <= 95% worst-case occupancy
    hard = res["hardened_zero_preemption_config"]
    assert hard["guaranteed_preemptions"] == 0
    assert hard["worst_case_kv_occupancy_pct"] <= 95.0
    assert hard["safe_node_concurrency"] == 2 * hard["safe_max_num_seqs_per_replica"]
    assert hard["safe_node_concurrency"] < 360


# ---------------------------------------------------------------------------
# 7. End-to-End Lab Runner & Deterministic summary.json Verification
# ---------------------------------------------------------------------------


def test_run_ch36_lab_deterministic_and_schema_complete(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    s1 = run_lab(output_path=out1)
    s2 = run_lab(output_path=out2)

    assert out1.exists() and out2.exists()
    # Deterministic bit-for-bit JSON output across runs
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert s1["unit"] == 36
    for key in (
        "section_a_paged_kv",
        "section_b_scheduler",
        "section_c_preemption_economics",
        "section_d_graphs_and_backends",
        "section_e_aldermoor_reservation",
    ):
        assert key in s1

    # Also verify canonical runs/ch36/summary.json exists and parses
    canonical = Path(__file__).resolve().parents[1] / "runs" / "ch36" / "summary.json"
    assert canonical.exists()
    parsed = json.loads(canonical.read_text(encoding="utf-8"))
    assert parsed["unit"] == 36
    assert len(parsed["section_b_scheduler"]["chunked_prefill_sweep"]) == 6


def test_paged_kv_cow_exhaustion_on_shared_tail_mutation_is_atomic() -> None:
    # Pool of 2 blocks; allocate 20 tokens -> 2 blocks (16 + 4), 0 free blocks left
    mgr = PagedKVManager(num_physical_blocks=2, block_size=16)
    mgr.allocate_sequence("p", 20)
    mgr.fork_sequence("p", "c")
    assert mgr.num_free_blocks == 0
    # Even though tail block has 12 tokens of slack, ref_count == 2 so CoW needs 1 new block!
    assert mgr.can_append("c", 1) is False
    with pytest.raises(KVExhaustedError):
        mgr.append_tokens("c", 1)
    # State must remain completely intact after failed append
    assert mgr.sequences["c"].num_tokens == 20
    assert mgr.blocks[mgr.sequences["c"].block_table[-1]].ref_count == 2


def test_preemption_crossover_invalid_and_linear_only_boundary() -> None:
    lin_hw = PreemptionHardwareModel(
        name="Linear-only-test",
        active_params=10e9,
        num_full_attn_layers=0,
        d_model=4096,
        kv_bytes_per_token=262_144,
        effective_prefill_flops=1000e12,
        effective_pcie_bw_bytes_per_s=10e9,
    )
    res = preemption_crossover_length(lin_hw)
    assert res["regime"] == "recompute_always_faster"
    assert res["crossover_tokens"] is None

    with pytest.raises(ValueError):
        compare_recompute_vs_swap(lin_hw, 0)


def test_estimate_iteration_ms_quadratic_attention_scaling() -> None:
    hw = _default_hw()
    _, comp_8k, _ = estimate_iteration_ms(hw, prefill_chunks=[(8192, 0)], decode_kv_lengths=[])
    _, comp_16k, _ = estimate_iteration_ms(hw, prefill_chunks=[(16384, 0)], decode_kv_lengths=[])
    # Subtract linear projection time to isolate pure quadratic attention term
    lin_8k = 1000.0 * (2.0 * hw.active_params * 8192) / hw.effective_flops
    lin_16k = 1000.0 * (2.0 * hw.active_params * 16384) / hw.effective_flops
    attn_8k = comp_8k - lin_8k
    attn_16k = comp_16k - lin_16k
    assert math.isclose(attn_16k / attn_8k, 4.0, rel_tol=1e-6)


def test_saffron_mixed_workload_determinism_and_shape() -> None:
    t1 = build_saffron_mixed_workload(num_triage=36, num_contracts=3, seed=20261203)
    t2 = build_saffron_mixed_workload(num_triage=36, num_contracts=3, seed=20261203)
    assert t1 == t2
    assert len(t1) == 39
    assert sum(1 for r in t1 if r.workload_class == "tax_notice_triage") == 36
    assert sum(1 for r in t1 if r.workload_class == "contract_review") == 3
    # Sorted non-decreasing by arrival_ms
    arrivals = [r.arrival_ms for r in t1]
    assert arrivals == sorted(arrivals)
