"""Rigorous pytest suite for Unit 50 (Serving Mixture-of-Experts models).

Covers:
- Model specification and decimal GB vs binary GiB arithmetic
- Exact sparse activation collapse formula and Jensen's inequality under skew
- Decode roofline weight-amplification valley and ridge batch scaling
- Zipfian expert/rank straggler imbalance and deterministic vs Monte Carlo consistency
- EPLB greedy replication and capacity-constrained LPT packing invariants
- Wide-EP All-to-All communication byte volume, fabric regimes, and DeepEP overlap
- MoE Sizing Worksheet constraints and running-case verdicts
- End-to-end Lab I runner and summary.json schema verification
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.moeserve import (
    GB_DECIMAL,
    GIB_BINARY,
    HARDWARE,
    MODELS,
    QUANT_PROFILES,
    build_eplb_plan,
    build_sizing_worksheet,
    collapse_batch_size,
    compare_worksheets,
    compute_all_to_all_layer,
    compute_rank_loads_static,
    evaluate_deterministic_imbalance,
    expected_active_experts_skewed,
    expected_active_experts_uniform,
    ridge_batch_size_approx,
    simulate_monte_carlo_imbalance,
    solve_decode_roofline_point,
    zipf_inclusion_probabilities,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch50" / "run_ch50.py"
SUMMARY_PATH = CODE_ROOT / "runs" / "ch50" / "summary.json"


# --- 1. Model Specs, Quantisation & Units ---

def test_quant_effective_bits_exact() -> None:
    assert QUANT_PROFILES["bf16"].effective_bits_per_param == pytest.approx(16.0)
    assert QUANT_PROFILES["fp8"].effective_bits_per_param == pytest.approx(8.25)
    assert QUANT_PROFILES["mxfp4"].effective_bits_per_param == pytest.approx(4.25)
    assert QUANT_PROFILES["int4_awq_g128"].effective_bits_per_param == pytest.approx(4.15625)


def test_decimal_gb_vs_binary_gib_h100() -> None:
    h100 = HARDWARE["h100_sxm"]
    assert h100.hbm_capacity_gb == 80.0
    assert h100.hbm_capacity_gib == pytest.approx(80.0 * GB_DECIMAL / GIB_BINARY, rel=1e-6)
    assert h100.hbm_capacity_gib == pytest.approx(74.5058, rel=1e-3)


def test_moe_parameter_decomposition_exact() -> None:
    for key in ("deepseek_v3", "qwen3_235b_a22b", "gpt_oss_120b", "gemma4_26b_a4b", "mixtral_8x7b"):
        m = MODELS[key]
        reconstructed_total = m.dense_and_shared_params_b + m.num_routed_experts * m.per_expert_params_b
        reconstructed_active = m.dense_and_shared_params_b + m.top_k * m.per_expert_params_b
        assert reconstructed_total == pytest.approx(m.total_params_b, rel=1e-9)
        assert reconstructed_active == pytest.approx(m.active_params_b, rel=1e-9)
        assert m.sparsity_ratio > 1.0


def test_case_ledger_weight_continuity() -> None:
    # Chapter 5/8 case-ledger anchored weights
    assert MODELS["gemma4_31b_dense"].weight_bytes(QUANT_PROFILES["fp8"]) / GB_DECIMAL == pytest.approx(30.7)
    assert MODELS["gpt_oss_120b"].weight_bytes(QUANT_PROFILES["mxfp4"]) / GB_DECIMAL == pytest.approx(69.6)
    assert MODELS["qwen35_397b"].weight_bytes(QUANT_PROFILES["mxfp4"]) / GB_DECIMAL == pytest.approx(211.0)


# --- 2. Sparse Activation Collapse & Roofline ---

def test_expected_active_experts_boundary_conditions() -> None:
    assert expected_active_experts_uniform(128, 8, 0) == 0.0
    assert expected_active_experts_uniform(128, 8, 1) == pytest.approx(8.0, rel=1e-9)
    assert expected_active_experts_uniform(256, 8, 1) == pytest.approx(8.0, rel=1e-9)
    # Mixtral E=8, k=2, B=2: 8 * (1 - (6/8)^2) = 8 * (1 - 9/16) = 3.5
    assert expected_active_experts_uniform(8, 2, 2) == pytest.approx(3.5, rel=1e-9)
    # Monotonic convergence to E at large B
    assert expected_active_experts_uniform(256, 8, 1000) == pytest.approx(256.0, abs=1e-6)


def test_collapse_batch_size_inverse_identity() -> None:
    for E, k in ((8, 2), (128, 8), (128, 4), (256, 8)):
        for tau in (0.5, 0.9, 0.95):
            b_crit = collapse_batch_size(E, k, tau)
            # Continuous formula check: E * (1 - (1 - k/E)^b_crit) / E == tau
            achieved = 1.0 - (1.0 - k / E) ** b_crit
            assert achieved == pytest.approx(tau, rel=1e-9)


def test_collapse_batch_size_invalid_tau() -> None:
    with pytest.raises(ValueError):
        collapse_batch_size(128, 8, 0.0)
    with pytest.raises(ValueError):
        collapse_batch_size(128, 8, 1.0)


def test_zipf_inclusion_probabilities_conserve_top_k() -> None:
    for alpha in (0.0, 0.5, 0.8, 1.2, 2.0):
        probs = zipf_inclusion_probabilities(256, 8, alpha)
        assert len(probs) == 256
        assert sum(probs) == pytest.approx(8.0, rel=1e-9)
        assert all(0.0 <= p <= 1.0 + 1e-12 for p in probs)
        # Non-increasing by rank
        assert all(probs[i] >= probs[i + 1] - 1e-12 for i in range(len(probs) - 1))


def test_jensens_inequality_skew_reduces_distinct_active_experts() -> None:
    probs_skew = zipf_inclusion_probabilities(256, 8, alpha=0.9)
    for b in (2, 8, 32, 64, 128):
        e_uni = expected_active_experts_uniform(256, 8, b)
        e_skew = expected_active_experts_skewed(probs_skew, b)
        assert e_skew < e_uni


def test_moe_vs_dense_decode_collapse_on_h100() -> None:
    h100 = HARDWARE["h100_sxm"]
    fp8 = QUANT_PROFILES["fp8"]
    moe_b1 = solve_decode_roofline_point(MODELS["gemma4_26b_a4b"], fp8, h100, batch_size=1)
    dense_b1 = solve_decode_roofline_point(MODELS["gemma4_31b_dense"], fp8, h100, batch_size=1)
    moe_b128 = solve_decode_roofline_point(MODELS["gemma4_26b_a4b"], fp8, h100, batch_size=128)
    dense_b128 = solve_decode_roofline_point(MODELS["gemma4_31b_dense"], fp8, h100, batch_size=128)

    # At B=1, MoE enjoys >5x decode speedup
    assert moe_b1.per_user_tok_s / dense_b1.per_user_tok_s > 5.0
    # By B=128, weight-read collapse narrows speedup to <1.10x
    assert moe_b128.per_user_tok_s / dense_b128.per_user_tok_s < 1.10
    assert moe_b128.active_expert_fraction > 0.99


def test_ridge_batch_size_scales_with_sparsity() -> None:
    h100 = HARDWARE["h100_sxm"]
    fp8 = QUANT_PROFILES["fp8"]
    b_dense = ridge_batch_size_approx(MODELS["gemma4_31b_dense"], fp8, h100)
    b_moe_26 = ridge_batch_size_approx(MODELS["gemma4_26b_a4b"], fp8, h100)
    b_ds = ridge_batch_size_approx(MODELS["deepseek_v3"], fp8, h100)
    assert b_dense < 200.0
    assert b_moe_26 > 5.0 * b_dense
    assert b_ds > 2.0 * b_moe_26


# --- 3. Load Imbalance & EPLB ---

def test_uniform_deterministic_imbalance_is_unity() -> None:
    res = evaluate_deterministic_imbalance(256, 8, ep_size=32, batch_size=512, zipf_alpha=0.0)
    assert res.rho_expert == pytest.approx(1.0, rel=1e-9)
    assert res.rho_rank == pytest.approx(1.0, rel=1e-9)
    assert res.wasted_ffn_compute_fraction == pytest.approx(0.0, abs=1e-9)


def test_clustered_placement_worse_than_uncorrelated_under_skew() -> None:
    uncorr = evaluate_deterministic_imbalance(
        256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8, static_placement="uncorrelated"
    )
    clust = evaluate_deterministic_imbalance(
        256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8, static_placement="clustered"
    )
    assert clust.rho_rank > uncorr.rho_rank > 2.0


def test_eplb_plan_invariants_and_straggler_reduction() -> None:
    probs = zipf_inclusion_probabilities(256, 8, alpha=0.8)
    plan = build_eplb_plan(probs, ep_size=32, redundant_slots=32)

    # Every logical expert has >= 1 copy; total physical copies = 288 = 9 per rank
    assert len(plan.replica_counts) == 256
    assert all(c >= 1 for c in plan.replica_counts)
    assert sum(plan.replica_counts) == 288
    assert all(len(r) == 9 for r in plan.rank_assignments)
    assert plan.hbm_expert_overhead_fraction == pytest.approx(32 / 256)

    static = evaluate_deterministic_imbalance(256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8)
    balanced = evaluate_deterministic_imbalance(
        256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8, eplb_plan=plan
    )
    assert balanced.rho_rank < 1.05
    assert balanced.rho_rank < static.rho_rank / 2.5


def test_eplb_invalid_divisibility_raises() -> None:
    probs = zipf_inclusion_probabilities(256, 8, alpha=0.8)
    with pytest.raises(ValueError):
        build_eplb_plan(probs, ep_size=72, redundant_slots=0)  # 256 % 72 != 0


def test_monte_carlo_imbalance_deterministic_with_seed() -> None:
    mc1 = simulate_monte_carlo_imbalance(256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8, trials=50, seed=502026)
    mc2 = simulate_monte_carlo_imbalance(256, 8, ep_size=32, batch_size=512, zipf_alpha=0.8, trials=50, seed=502026)
    assert mc1 == mc2
    assert mc1["p95_rho_rank"] >= mc1["mean_rho_rank"] >= 1.0


def test_monte_carlo_finite_batch_jitter_even_at_alpha_zero() -> None:
    mc = simulate_monte_carlo_imbalance(256, 8, ep_size=32, batch_size=256, zipf_alpha=0.0, trials=100, seed=502026)
    # Even with uniform probabilities, max across 32 ranks exceeds mean
    assert mc["mean_rho_rank"] > 1.10


# --- 4. Wide-EP All-to-All Communication ---

def test_all_to_all_exact_byte_volume_formula() -> None:
    ds = MODELS["deepseek_v3"]
    bf16 = QUANT_PROFILES["bf16"]
    h100 = HARDWARE["h100_sxm"]
    ep = 32
    gbatch = 1024
    st = compute_all_to_all_layer(ds, bf16, h100, ep_size=ep, global_batch_tokens=gbatch)
    expected_bytes = 2.0 * gbatch * ds.top_k * ds.d_model * 2.0 * (1.0 - 1.0 / ep)
    assert st.total_cluster_volume_mb == pytest.approx(expected_bytes / 1e6, rel=1e-9)
    assert st.per_rank_traffic_mb == pytest.approx((expected_bytes / ep) / 1e6, rel=1e-9)
    assert st.fabric_regime == "inter_node_ib"


def test_deepep_asymmetric_fp8_and_overlap_reduce_comm_latency() -> None:
    ds = MODELS["deepseek_v3"]
    h100 = HARDWARE["h100_sxm"]
    baseline = compute_all_to_all_layer(
        ds, QUANT_PROFILES["bf16"], h100, ep_size=32, global_batch_tokens=1024, rho_rank=1.25, overlap_efficiency=0.0
    )
    deepep = compute_all_to_all_layer(
        ds,
        QUANT_PROFILES["fp8"],
        h100,
        ep_size=32,
        global_batch_tokens=1024,
        rho_rank=1.05,
        overlap_efficiency=0.72,
        compute_hide_budget_ms_per_layer=0.22,
        node_limited_nodes=4,
    )
    # FP8 dispatch (1B) + BF16 combine (2B) = 3B vs 4B symmetric -> exactly 25% byte reduction
    assert deepep.total_cluster_volume_mb == pytest.approx(baseline.total_cluster_volume_mb * 0.75, rel=1e-9)
    # Overlap + M=4 + lower rho_rank cuts exposed latency by >60%
    assert deepep.overlapped_moe_comm_ms_per_step < baseline.total_moe_comm_ms_per_step * 0.40


def test_nvlink_domain_regime_detection() -> None:
    ds = MODELS["deepseek_v3"]
    fp8 = QUANT_PROFILES["fp8"]
    h100_ep8 = compute_all_to_all_layer(ds, fp8, HARDWARE["h100_sxm"], ep_size=8, global_batch_tokens=256)
    h100_ep16 = compute_all_to_all_layer(ds, fp8, HARDWARE["h100_sxm"], ep_size=16, global_batch_tokens=512)
    b200_ep72 = compute_all_to_all_layer(ds, fp8, HARDWARE["b200_nvl72"], ep_size=72, global_batch_tokens=2304)
    assert h100_ep8.fabric_regime == "intra_nvlink"
    assert h100_ep16.fabric_regime == "inter_node_ib"
    assert b200_ep72.fabric_regime == "intra_nvlink"


# --- 5. MoE Sizing Worksheets & Running Cases ---

def test_nilgiri_deskside_qwen397b_fails_capacity() -> None:
    ws = build_sizing_worksheet(
        scenario_name="Nilgiri Qwen397B",
        model=MODELS["qwen35_397b"],
        quant=QUANT_PROFILES["mxfp4"],
        hw=HARDWARE["deskside_128gb"],
        num_gpus=1,
        global_batch_size=1,
        context_tokens=16384,
    )
    assert ws.fits_memory is False
    assert ws.kv_headroom_per_gpu_gb < -100.0
    assert ws.max_concurrent_sequences == 0


def test_aldermoor_gpt_oss_tp4_matches_ch8_concurrency() -> None:
    ws_1gpu = build_sizing_worksheet(
        scenario_name="1GPU",
        model=MODELS["gpt_oss_120b"],
        quant=QUANT_PROFILES["mxfp4"],
        hw=HARDWARE["h100_sxm"],
        num_gpus=1,
        tp_size=1,
        ep_size=1,
        global_batch_size=1,
        context_tokens=32768,
    )
    ws_tp4 = build_sizing_worksheet(
        scenario_name="TP4",
        model=MODELS["gpt_oss_120b"],
        quant=QUANT_PROFILES["mxfp4"],
        hw=HARDWARE["h100_sxm"],
        num_gpus=4,
        tp_size=4,
        ep_size=1,
        global_batch_size=64,
        context_tokens=32768,
    )
    assert ws_1gpu.max_concurrent_sequences == 1
    # 2 replicas x 178 = 356 concurrent 32k records (~360 in Ch8 case ledger)
    assert 350 <= ws_tp4.max_concurrent_sequences * 2 <= 370


def test_compare_worksheets_all_infeasible() -> None:
    ws = build_sizing_worksheet(
        scenario_name="TooBig",
        model=MODELS["deepseek_v3"],
        quant=QUANT_PROFILES["fp8"],
        hw=HARDWARE["h100_sxm"],
        num_gpus=8,
        ep_size=8,
        global_batch_size=64,
    )
    assert ws.fits_memory is False
    comp = compare_worksheets([ws])
    assert comp["feasible_count"] == 0
    assert comp["verdict"] == "none_fit"


# --- 6. End-to-End Lab I Verification ---

def test_lab_runner_executes_and_writes_valid_summary_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        env={"PYTHONPATH": str(CODE_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert SUMMARY_PATH.exists()

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 50
    assert data["lab"] == "Lab I"
    assert data["execution_tier"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["seed"] == 502026
    for section in (
        "section_a_activation",
        "section_b_imbalance",
        "section_c_wide_ep",
        "section_d_running_cases",
    ):
        assert section in data

    # Verify deterministic key outputs inside summary.json
    assert data["section_a_activation"]["collapse_curves"]["mixtral_8x7b"]["b_collapse_90pct"] == pytest.approx(8.0)
    assert data["section_d_running_cases"]["nilgiri_labs"]["comparison"]["feasible_count"] == 4
    assert data["section_d_running_cases"]["aldermoor_health"]["comparison"]["feasible_count"] == 6
