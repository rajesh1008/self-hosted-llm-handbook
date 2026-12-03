"""Rigorous test suite for Chapter 23: Throughput and latency arithmetic (Framework 5 / Lab E)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.roofline import (
    BINARY_GIB,
    DECIMAL_GB,
    HARDWARE,
    MODELS,
    WorkloadProfile,
    bytes_to_gb,
    bytes_to_gib,
    compute_itl_concurrency_cap,
    compute_memory_concurrency_cap,
    critical_batch_size,
    erlang_c_metrics,
    evaluate_chunked_prefill_step,
    evaluate_decode_step,
    evaluate_prefill,
    littles_law_concurrency,
    mg1_pollaczek_khinchine,
    mm1_metrics,
    simulate_continuous_batching,
    solve_capacity_envelope,
    sweep_batch_scaling,
    sweep_goodput_curve,
    tp_allreduce_time_s,
)


# ---- 1. Unit Hygiene & Hardware Ridge-Point Physics ----

def test_decimal_gb_vs_binary_gib_exact():
    assert bytes_to_gb(80_000_000_000) == pytest.approx(80.0, rel=1e-9)
    assert bytes_to_gib(80_000_000_000) == pytest.approx(74.505805969, rel=1e-6)
    assert DECIMAL_GB / BINARY_GIB == pytest.approx(0.9313225746, rel=1e-7)


def test_h100_h200_b200_ridge_points():
    h100 = HARDWARE["h100_sxm_80gb"]
    h200 = HARDWARE["h200_sxm_141gb"]
    b200 = HARDWARE["b200_sxm_192gb"]

    # H100 BF16 datasheet ridge: 989.4 / 3.35 = 295.34 FLOP/byte; FP8 = 590.72
    assert h100.ridge_point("BF16", use_datasheet=True) == pytest.approx(989.4 / 3.35, rel=1e-5)
    assert h100.ridge_point("FP8", use_datasheet=True) == pytest.approx(1978.9 / 3.35, rel=1e-5)

    # H200 has identical compute to H100 but 43.3% higher bandwidth -> lower ridge point
    assert h200.ridge_point("FP8", use_datasheet=True) < h100.ridge_point("FP8", use_datasheet=True)
    assert h200.ridge_point("BF16", use_datasheet=True) == pytest.approx(989.4 / 4.8, rel=1e-5)

    # B200 FP4 datasheet ridge: 9000 / 8.0 = 1125 FLOP/byte
    assert b200.ridge_point("FP4", use_datasheet=True) == pytest.approx(1125.0, rel=1e-5)

    # Effective ridge scales by MFU / MBU
    eff_bf16 = h100.ridge_point("BF16", mfu=0.55, mbu=0.80, use_datasheet=False)
    assert eff_bf16 == pytest.approx((0.55 * 989.4) / (0.80 * 3.35), rel=1e-5)


def test_unsupported_compute_precision_raises():
    with pytest.raises(ValueError, match="native compute precision"):
        HARDWARE["h100_sxm_80gb"].peak_flops("FP4")
    with pytest.raises(ValueError, match="native compute precision"):
        HARDWARE["a100_sxm4_80gb"].peak_flops("FP8")


# ---- 2. Prefill vs Decode Roofline & MoE Occupancy ----

def test_prefill_is_compute_bound_while_single_decode_is_bandwidth_bound():
    m70 = MODELS["llama3_70b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    pre = evaluate_prefill(m70, h100, prompt_tokens=4096, weight_precision="fp8", compute_precision="FP8", tp_degree=2)
    dec = evaluate_decode_step(m70, h100, batch_size=1, context_len=4096, weight_precision="fp8", compute_precision="FP8", tp_degree=2)

    assert pre.regime == "compute_bound"
    assert pre.arithmetic_intensity > pre.ridge_point_eff
    assert dec.regime == "bandwidth_bound"
    assert dec.arithmetic_intensity < dec.ridge_point_eff
    assert pre.prefill_tok_per_s > dec.per_user_tok_per_s * 50.0


def test_prefix_cache_reduces_prefill_time_monotonically():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    p_cold = evaluate_prefill(m31, h100, prompt_tokens=8192, cached_prefix_tokens=0)
    p_half = evaluate_prefill(m31, h100, prompt_tokens=8192, cached_prefix_tokens=4096)
    p_warm = evaluate_prefill(m31, h100, prompt_tokens=8192, cached_prefix_tokens=7680)
    assert p_warm.prefill_time_s < p_half.prefill_time_s < p_cold.prefill_time_s


def test_moe_expert_occupancy_law():
    m120 = MODELS["gpt_oss_120b"]  # E=128, k=4
    assert m120.moe_expert_occupancy(1) == pytest.approx(4.0 / 128.0, rel=1e-9)
    # At B=32 tokens: 1 - (124/128)^32 ~= 0.638
    assert m120.moe_expert_occupancy(32) == pytest.approx(1.0 - (124.0 / 128.0) ** 32, rel=1e-9)
    # Monotonic increase approaching 1.0
    assert m120.moe_expert_occupancy(1) < m120.moe_expert_occupancy(16) < m120.moe_expert_occupancy(128) < 1.0
    # Active weight read at B=1 is strictly much smaller than at B=128
    w1 = m120.active_weight_read_bytes(1, "mxfp4", tp_degree=4)
    w128 = m120.active_weight_read_bytes(128, "mxfp4", tp_degree=4)
    assert w128 > 4.0 * w1


def test_dense_batch_scaling_linear_below_ridge_and_saturates_above():
    # Llama-3 70B MXFP4 on H200 (BF16 compute, effective ridge 141.7 FLOP/byte) at ctx=1024
    # cleanly transitions from bandwidth-bound to compute-bound as batch size grows.
    m70 = MODELS["llama3_70b"]
    h200 = HARDWARE["h200_sxm_141gb"]
    b_star_zero = critical_batch_size(m70, h200, context_len=1, weight_precision="mxfp4", compute_precision="BF16")
    b_star_1k = critical_batch_size(m70, h200, context_len=1024, weight_precision="mxfp4", compute_precision="BF16")
    assert b_star_zero is not None and 35 <= b_star_zero <= 50
    assert b_star_1k is not None and b_star_1k > b_star_zero

    r_low = evaluate_decode_step(m70, h200, batch_size=8, context_len=1024, weight_precision="mxfp4", compute_precision="BF16")
    r_mid = evaluate_decode_step(m70, h200, batch_size=32, context_len=1024, weight_precision="mxfp4", compute_precision="BF16")
    r_high = evaluate_decode_step(m70, h200, batch_size=512, context_len=1024, weight_precision="mxfp4", compute_precision="BF16")

    assert r_low.regime == "bandwidth_bound"
    assert r_high.regime == "compute_bound"
    # Aggregate throughput climbs strongly below ridge, while per-user ITL degrades past ridge
    assert r_mid.aggregate_tok_per_s > 2.5 * r_low.aggregate_tok_per_s
    assert r_high.itl_ms > 2.5 * r_low.itl_ms

    # Conversely, Gemma 4 31B at 4,096 ctx has ~1.0 GB KV per sequence (839 MB sliding cap + global),
    # capping asymptotic decode AI well below H100 FP8 ridge -> stays bandwidth-bound!
    b_star_gemma_4k = critical_batch_size(MODELS["gemma4_31b"], HARDWARE["h100_sxm_80gb"], context_len=4096)
    assert b_star_gemma_4k is None


def test_tp_allreduce_zero_for_tp1_and_positive_for_tp_gt_1():
    m70 = MODELS["llama3_70b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    assert tp_allreduce_time_s(32, m70, h100, tp_degree=1) == 0.0
    t2 = tp_allreduce_time_s(32, m70, h100, tp_degree=2)
    t4 = tp_allreduce_time_s(32, m70, h100, tp_degree=4)
    assert 0.0 < t2 < t4


# ---- 3. Chunked-Prefill Interference ----

def test_chunked_prefill_tradeoff_itl_vs_ttft():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    c_small = evaluate_chunked_prefill_step(m31, h100, decode_batch=32, chunk_tokens=128, prompt_len=8192, mean_decode_ctx=4096)
    c_large = evaluate_chunked_prefill_step(m31, h100, decode_batch=32, chunk_tokens=2048, prompt_len=8192, mean_decode_ctx=4096)

    # Larger chunk inflates per-step decode ITL more, but completes prefill in fewer chunks (lower chunked TTFT)
    assert c_large.mixed_step_itl_ms > c_small.mixed_step_itl_ms
    assert c_large.itl_inflation_factor > c_small.itl_inflation_factor
    assert c_large.chunks_per_prompt < c_small.chunks_per_prompt
    assert c_large.chunked_ttft_ms < c_small.chunked_ttft_ms


# ---- 4. Queueing Theory Identities ----

def test_littles_law_identity():
    assert littles_law_concurrency(12.0, 2.5) == pytest.approx(30.0)
    with pytest.raises(ValueError):
        littles_law_concurrency(-1.0, 1.0)


def test_mm1_exact_formulae_and_instability_guard():
    # mu = 2.0 req/s (S = 0.5 s), lambda = 1.6 req/s => rho = 0.80
    res = mm1_metrics(arrival_rate_rps=1.6, service_rate_rps=2.0)
    assert res.utilisation == pytest.approx(0.80)
    assert res.mean_wait_s == pytest.approx(2.0, rel=1e-9)       # rho / (mu*(1-rho)) = 0.8 / 0.4 = 2.0 s
    assert res.mean_sojourn_s == pytest.approx(2.5, rel=1e-9)    # 1 / (mu*(1-rho)) = 2.5 s
    assert res.mean_system_len == pytest.approx(1.6 * 2.5, rel=1e-9)  # Little's Law
    assert res.p95_sojourn_s == pytest.approx(-math.log(0.05) / 0.4, rel=1e-9)
    assert res.p99_sojourn_s > res.p95_sojourn_s > res.p90_sojourn_s > res.p50_sojourn_s

    with pytest.raises(ValueError, match="Unstable"):
        mm1_metrics(arrival_rate_rps=2.0, service_rate_rps=2.0)


def test_mg1_pollaczek_khinchine_matches_md1_mm1_and_heavy_tails():
    # At rho = 0.75, E[S] = 0.5 s => lam = 1.5 req/s
    md1 = mg1_pollaczek_khinchine(1.5, 0.5, cv_squared=0.0)
    mm1_via_mg1 = mg1_pollaczek_khinchine(1.5, 0.5, cv_squared=1.0)
    mm1_direct = mm1_metrics(1.5, 2.0)
    heavy = mg1_pollaczek_khinchine(1.5, 0.5, cv_squared=5.0)

    assert mm1_via_mg1.mean_wait_s == pytest.approx(mm1_direct.mean_wait_s, rel=1e-9)
    assert md1.mean_wait_s == pytest.approx(0.5 * mm1_direct.mean_wait_s, rel=1e-9)
    assert heavy.mean_wait_s == pytest.approx(3.0 * mm1_direct.mean_wait_s, rel=1e-9)
    assert heavy.variance_multiplier_vs_mm1 == pytest.approx(3.0)


def test_erlang_c_reduces_to_mm1_at_c1_and_improves_with_pooling():
    c1 = erlang_c_metrics(arrival_rate_rps=1.6, per_server_rate_rps=2.0, servers=1)
    m1 = mm1_metrics(arrival_rate_rps=1.6, service_rate_rps=2.0)
    assert c1.erlang_c_prob_wait == pytest.approx(0.80, rel=1e-9)
    assert c1.mean_wait_s == pytest.approx(m1.mean_wait_s, rel=1e-9)

    c8 = erlang_c_metrics(arrival_rate_rps=1.6 * 8, per_server_rate_rps=2.0, servers=8)
    assert c8.utilisation == pytest.approx(0.80, rel=1e-9)
    # Pooling 8 servers at the same 80% utilisation dramatically cuts wait time
    assert c8.mean_wait_s < 0.15 * c1.mean_wait_s
    assert c8.p95_wait_s < 0.15 * c1.p95_wait_s


# ---- 5. Discrete-Event Simulator & Goodput Collapse ----

def test_simulator_is_deterministic_and_satisfies_littles_law():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    s1 = simulate_continuous_batching(
        m31, h100, arrival_rate_rps=1.5, mean_prompt_tokens=4096, mean_output_tokens=256,
        max_batch_size=32, slo_ttft_ms=600.0, slo_itl_ms=35.0, num_requests=150, warmup_requests=30,
        chunk_size=512, seed=42
    )
    s2 = simulate_continuous_batching(
        m31, h100, arrival_rate_rps=1.5, mean_prompt_tokens=4096, mean_output_tokens=256,
        max_batch_size=32, slo_ttft_ms=600.0, slo_itl_ms=35.0, num_requests=150, warmup_requests=30,
        chunk_size=512, seed=42
    )
    assert s1 == s2
    # Empirical Little's Law holds closely over steady-state window
    assert s1.littles_law_rel_error_pct < 10.0
    assert s1.p99_ttft_ms >= s1.p95_ttft_ms >= s1.p50_ttft_ms


def test_goodput_collapses_under_overload_while_raw_throughput_stays_high():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    wk = WorkloadProfile(
        name="overload_test", workload_class="interactive", peak_arrival_rps=6.0,
        mean_prompt_tokens=4096, cached_prefix_fraction=0.30, mean_output_tokens=384,
        prompt_cv=0.6, output_cv=0.9, slo_p95_ttft_ms=600.0, slo_p95_itl_ms=35.0,
    )
    sims = sweep_goodput_curve(wk, m31, h100, [1.0, 2.5, 6.0], tp_degree=1, chunk_size=512, num_requests=120, seed=99)
    low, mid, high = sims
    assert low.slo_attainment_pct > 90.0
    assert high.raw_throughput_rps > low.raw_throughput_rps
    assert high.slo_attainment_pct < 30.0
    assert high.goodput_rps < mid.goodput_rps


# ---- 6. Framework 5 Capacity Envelope Solver & Boundary Cases ----

def test_interactive_requires_more_replicas_than_batch_at_same_rate():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    wk_i = WorkloadProfile(
        name="int", workload_class="interactive", peak_arrival_rps=12.0,
        mean_prompt_tokens=4096, cached_prefix_fraction=0.30, mean_output_tokens=384,
        prompt_cv=0.6, output_cv=0.9, slo_p95_ttft_ms=600.0, slo_p95_itl_ms=35.0, target_utilisation_cap=0.75,
    )
    wk_b = WorkloadProfile(
        name="bat", workload_class="batch", peak_arrival_rps=12.0,
        mean_prompt_tokens=4096, cached_prefix_fraction=0.30, mean_output_tokens=384,
        prompt_cv=0.6, output_cv=0.9, slo_p95_ttft_ms=5000.0, slo_p95_itl_ms=90.0, target_utilisation_cap=0.90,
    )
    ei = solve_capacity_envelope(wk_i, m31, h100, tp_degree=1)
    eb = solve_capacity_envelope(wk_b, m31, h100, tp_degree=1)
    assert ei.feasible and eb.feasible
    assert ei.min_replicas > eb.min_replicas
    assert ei.resilient_replicas == ei.min_replicas + 1


def test_infeasible_memory_returns_clean_verdict():
    # 70B FP8 (72.67 GB) does not fit on a single 80 GB H100 (72 GB usable - 3.5 GB overhead)
    m70 = MODELS["llama3_70b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    wk = WorkloadProfile(
        name="impossible", workload_class="interactive", peak_arrival_rps=1.0,
        mean_prompt_tokens=4096, cached_prefix_fraction=0.0, mean_output_tokens=256,
        prompt_cv=0.5, output_cv=0.5, slo_p95_ttft_ms=1000.0, slo_p95_itl_ms=50.0,
    )
    env = solve_capacity_envelope(wk, m70, h100, tp_degree=1, weight_precision="fp8")
    assert not env.feasible
    assert env.b_max_memory == 0
    assert env.binding_constraint == "infeasible_single_req"


def test_infeasible_ttft_slo_flagged():
    m31 = MODELS["gemma4_31b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    wk = WorkloadProfile(
        name="impossible_ttft", workload_class="interactive", peak_arrival_rps=1.0,
        mean_prompt_tokens=32768, cached_prefix_fraction=0.0, mean_output_tokens=256,
        prompt_cv=0.3, output_cv=0.3, slo_p95_ttft_ms=50.0, slo_p95_itl_ms=50.0,
    )
    env = solve_capacity_envelope(wk, m31, h100, tp_degree=1)
    assert not env.feasible
    assert "TTFT SLO" in env.reason


def test_reasoning_budget_reduction_cuts_saffron_triage_replicas():
    m120 = MODELS["gpt_oss_120b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    raw = WorkloadProfile(
        name="raw", workload_class="interactive", peak_arrival_rps=4.36,
        mean_prompt_tokens=1100, cached_prefix_fraction=300.0 / 1100.0, mean_output_tokens=680,
        prompt_cv=0.5, output_cv=0.9, slo_p95_ttft_ms=800.0, slo_p95_itl_ms=30.0,
    )
    opt = WorkloadProfile(
        name="opt", workload_class="interactive", peak_arrival_rps=4.36,
        mean_prompt_tokens=1100, cached_prefix_fraction=300.0 / 1100.0, mean_output_tokens=158,
        prompt_cv=0.5, output_cv=0.6, slo_p95_ttft_ms=800.0, slo_p95_itl_ms=30.0,
    )
    e_raw = solve_capacity_envelope(raw, m120, h100, tp_degree=2, weight_precision="mxfp4", compute_precision="BF16")
    e_opt = solve_capacity_envelope(opt, m120, h100, tp_degree=2, weight_precision="mxfp4", compute_precision="BF16")
    assert e_raw.feasible and e_opt.feasible
    # Decode capacity jumps ~5x; joint sustainable rate jumps ~1.8x (prefill becomes the new bottleneck!)
    assert e_opt.cap_rps_decode > 4.0 * e_raw.cap_rps_decode
    assert e_opt.sustainable_rps_per_replica > 1.7 * e_raw.sustainable_rps_per_replica
    assert e_opt.e2e_at_b_op_s < 0.30 * e_raw.e2e_at_b_op_s
    assert e_opt.min_replicas <= e_raw.min_replicas


def test_aldermoor_tp4_fits_32k_records_within_4h_window():
    m120 = MODELS["gpt_oss_120b"]
    h100 = HARDWARE["h100_sxm_80gb"]
    wk = WorkloadProfile(
        name="aldermoor", workload_class="batch", peak_arrival_rps=4000.0 / 14400.0,
        mean_prompt_tokens=32768, cached_prefix_fraction=0.0, mean_output_tokens=1024,
        prompt_cv=0.35, output_cv=0.40, slo_p95_ttft_ms=6000.0, slo_p95_itl_ms=80.0, target_utilisation_cap=0.88,
    )
    e_tp4 = solve_capacity_envelope(wk, m120, h100, tp_degree=4, weight_precision="mxfp4", compute_precision="BF16")
    e_tp1 = solve_capacity_envelope(wk, m120, h100, tp_degree=1, weight_precision="mxfp4", compute_precision="BF16")
    assert e_tp4.feasible
    assert e_tp4.min_replicas <= 2  # Fits cleanly inside the single 8-GPU node (2 x TP=4)
    assert e_tp4.b_max_memory > 100
    assert not e_tp1.feasible       # Single-GPU H100 cannot hold gpt-oss-120b + runtime + 32k KV


def test_nilgiri_moe_beats_dense_on_deskside_box():
    deskside = HARDWARE["deskside_128gb"]
    d_moe = evaluate_decode_step(MODELS["gemma4_26b_a4b"], deskside, batch_size=1, context_len=8192, weight_precision="mxfp4", compute_precision="BF16")
    d_dense = evaluate_decode_step(MODELS["gemma4_31b"], deskside, batch_size=1, context_len=8192, weight_precision="mxfp4", compute_precision="BF16")
    assert d_moe.per_user_tok_per_s > 2.5 * d_dense.per_user_tok_per_s


def test_input_validation_errors():
    with pytest.raises(ValueError):
        WorkloadProfile(
            name="bad", workload_class="interactive", peak_arrival_rps=0.0,
            mean_prompt_tokens=100, cached_prefix_fraction=0.0, mean_output_tokens=100,
            prompt_cv=0.5, output_cv=0.5, slo_p95_ttft_ms=500.0, slo_p95_itl_ms=30.0,
        )
    with pytest.raises(ValueError):
        evaluate_prefill(MODELS["llama3_8b"], HARDWARE["h100_sxm_80gb"], prompt_tokens=100, cached_prefix_tokens=100)
    with pytest.raises(ValueError):
        evaluate_decode_step(MODELS["llama3_8b"], HARDWARE["h100_sxm_80gb"], batch_size=0, context_len=100)


# ---- 7. End-to-End Lab Runner & Output Schema Verification ----

def test_lab_runner_executes_and_writes_valid_summary():
    lab_script = CODE_ROOT / "labs" / "ch23" / "run_ch23.py"
    summary_path = CODE_ROOT / "runs" / "ch23" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 23
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "ridge_table",
        "prefill_vs_decode_70b_tp2",
        "critical_batches",
        "scaling_curves",
        "chunked_prefill_sweep",
        "queueing",
        "worked_example_14_5",
        "goodput_curve_gemma31b_h100",
        "running_cases",
    ):
        assert key in data
    assert data["running_cases"]["aldermoor_health_data"]["meets_4h_compliance_window"] is True
    assert len(data["goodput_curve_gemma31b_h100"]) >= 10
