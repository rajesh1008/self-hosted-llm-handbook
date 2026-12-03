"""Rigorous pytest suite for Unit 112 (Chapter 25.9): shlh.cap_future and Lab R."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.cap_future import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    FRAMEWORKS_1_TO_12,
    DisciplineAssessment,
    EstateEconomicsBaseline,
    HybridModelSpec,
    QuarterlyObservation,
    ReasoningBudgetProfile,
    ShockVector,
    breakeven_surface_grid,
    build_default_case_baselines,
    build_five_day_refresh_sprint,
    commitment_lockin_analysis,
    effective_bits_per_param,
    evaluate_quarterly_triggers,
    evaluate_reasoning_budget,
    kv_and_state_bytes_per_sequence,
    mg1_queue_wait_s,
    moe_hybrid_decode_envelope,
    optimal_reasoning_budget,
    score_enduring_disciplines,
    simulate_shock_scenario,
    weight_footprint,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch112" / "run_ch112.py"
SUMMARY_JSON = CODE_ROOT / "runs" / "ch112" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Weight format & GB vs GiB exact accounting
# ---------------------------------------------------------------------------

def test_effective_bits_microscaling_formats() -> None:
    assert effective_bits_per_param("BF16") == 16.0
    assert effective_bits_per_param("FP8") == 8.0
    assert effective_bits_per_param("NVFP4") == pytest.approx(4.5, abs=1e-9)
    assert effective_bits_per_param("MXFP4") == pytest.approx(4.25, abs=1e-9)
    with pytest.raises(ValueError):
        effective_bits_per_param("FP2_FAKE")


def test_weight_footprint_decimal_gb_vs_binary_gib() -> None:
    res = weight_footprint(120.0, "MXFP4")
    expected_bytes = 120e9 * (4.25 / 8.0)
    assert res["bytes"] == pytest.approx(expected_bytes, rel=1e-9)
    assert res["gb_decimal"] == pytest.approx(63.75, abs=1e-6)
    assert res["gib_binary"] == pytest.approx(expected_bytes / BYTES_PER_GIB, rel=1e-9)
    # Binary GiB must strictly be smaller than decimal GB by 10^9 / 2^30
    assert res["gib_binary"] < res["gb_decimal"]
    assert res["gib_binary"] / res["gb_decimal"] == pytest.approx(BYTES_PER_GB / BYTES_PER_GIB, rel=1e-9)


def test_weight_footprint_rejects_non_positive_params() -> None:
    with pytest.raises(ValueError):
        weight_footprint(0.0, "FP8")
    with pytest.raises(ValueError):
        weight_footprint(-7.0, "BF16")


# ---------------------------------------------------------------------------
# 2. Hybrid linear-attention / SSM KV cache & MoE decode envelope
# ---------------------------------------------------------------------------

def test_hybrid_ssm_kv_compression_scales_with_context() -> None:
    hybrid = HybridModelSpec(
        name="Hybrid-1to7",
        total_params_b=240.0,
        active_params_b=12.0,
        weight_format="MXFP4",
        total_layers=64,
        full_attention_layers=8,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_elem=1.0,
        ssm_state_bytes_per_layer=2 * 1024 * 1024,  # 2 MiB fixed per SSM layer
    )
    short = kv_and_state_bytes_per_sequence(hybrid, 4096)
    long = kv_and_state_bytes_per_sequence(hybrid, 131072)
    # Fixed SSM state is invariant to context length
    assert short["ssm_state_bytes"] == long["ssm_state_bytes"] == 56 * 2 * 1024 * 1024
    # Compression ratio grows dramatically as context grows, approaching 64/8 = 8.0 asymptotically
    assert short["kv_compression_ratio"] < long["kv_compression_ratio"] < 8.0
    assert long["kv_compression_ratio"] > 7.5


def test_moe_hybrid_envelope_fits_and_concurrency_gain() -> None:
    pure = HybridModelSpec("Pure", 240.0, 12.0, "MXFP4", 64, 64, 8, 128, 1.0, 0)
    hybrid = HybridModelSpec("Hybrid", 240.0, 12.0, "MXFP4", 64, 8, 8, 128, 1.0, 2_097_152)

    env_pure = moe_hybrid_decode_envelope(pure, 176.0, 8000.0, context_tokens=32768, concurrency=16)
    env_hyb = moe_hybrid_decode_envelope(hybrid, 176.0, 8000.0, context_tokens=32768, concurrency=16)

    assert env_pure["fits"] == 0.0  # Max concurrency 13 < 16
    assert env_hyb["fits"] == 1.0   # Max concurrency 89 >= 16
    assert env_hyb["max_concurrency"] > env_pure["max_concurrency"] * 6.0
    assert env_hyb["aggregate_tok_s"] > env_pure["aggregate_tok_s"] * 2.0


def test_moe_envelope_invalid_inputs() -> None:
    spec = HybridModelSpec("Bad", 70.0, 70.0, "FP8", 80, 80, 8, 128)
    with pytest.raises(ValueError):
        moe_hybrid_decode_envelope(spec, 80.0, 3350.0, context_tokens=4096, concurrency=0)
    with pytest.raises(ValueError):
        moe_hybrid_decode_envelope(spec, 80.0, -100.0, context_tokens=4096, concurrency=1)
    with pytest.raises(ValueError):
        kv_and_state_bytes_per_sequence(spec, -1)


# ---------------------------------------------------------------------------
# 3. Test-time compute (reasoning scaling) economics & latency
# ---------------------------------------------------------------------------

def test_reasoning_budget_monotonic_accuracy_and_diminishing_returns() -> None:
    prof = ReasoningBudgetProfile(
        base_accuracy_pct=91.0,
        max_gain_pp=6.5,
        saturation_tokens=320.0,
        visible_output_tokens=30,
        prefill_ttft_s=0.18,
        decode_tok_s=115.0,
        cost_per_mtok_output_usd=10.0,
        error_cost_usd=3.0,
    )
    r0 = evaluate_reasoning_budget(prof, 0)
    r256 = evaluate_reasoning_budget(prof, 256)
    r1024 = evaluate_reasoning_budget(prof, 1024)
    assert r0["accuracy_pct"] == pytest.approx(91.0)
    assert r0["accuracy_pct"] < r256["accuracy_pct"] < r1024["accuracy_pct"]
    # Marginal gain per 100 tokens strictly decreases
    assert r0["marginal_pp_per_100_tok"] > r256["marginal_pp_per_100_tok"] > r1024["marginal_pp_per_100_tok"]
    # TTFVT increases linearly with reasoning tokens
    assert r256["ttfvt_s"] == pytest.approx(0.18 + 256 / 115.0, rel=1e-9)


def test_optimal_reasoning_budget_respects_ttfvt_slo() -> None:
    prof = ReasoningBudgetProfile(91.0, 6.5, 320.0, 30, 0.18, 115.0, 10.0, 3.0)
    unconstrained = optimal_reasoning_budget(prof, max_ttfvt_s=None)
    constrained = optimal_reasoning_budget(prof, max_ttfvt_s=2.5)
    assert constrained["ttfvt_s"] <= 2.5
    assert constrained["reasoning_tokens"] <= unconstrained["reasoning_tokens"]
    with pytest.raises(ValueError):
        optimal_reasoning_budget(prof, max_ttfvt_s=0.05)  # Below prefill TTFT 0.18s


# ---------------------------------------------------------------------------
# 4. Five canonical quarterly re-evaluation triggers
# ---------------------------------------------------------------------------

def test_trigger_boundary_conditions() -> None:
    # Exact boundary: API drop == 30.0% is NOT strictly > 30%; util shift == 15.0 is NOT > 15%
    # Model gain == 5.0 pp IS >= 5.0; HW ratio == 1.5 IS >= 1.5
    obs_just_below = QuarterlyObservation("E", "2027-Q1", -30.0, 4.99, 1.499, 50.0, 65.0, ())
    rep_below = evaluate_quarterly_triggers(obs_just_below)
    assert rep_below.triggered_count == 0
    assert rep_below.urgency == "NO_ACTION"

    obs_exact_fire = QuarterlyObservation("E", "2027-Q1", -30.1, 5.0, 1.5, 50.0, 65.1, ("Amendment-1",))
    rep_fire = evaluate_quarterly_triggers(obs_exact_fire)
    assert rep_fire.triggered_count == 5
    assert rep_fire.urgency == "IMMEDIATE_EMERGENCY"
    assert set(rep_fire.affected_frameworks) == set(range(1, 13))


def test_trigger_single_vs_multi_urgency_classification() -> None:
    obs_single = QuarterlyObservation("Nilgiri", "2027-Q2", -35.0, 2.0, 1.1, 25.0, 27.0, ())
    rep_single = evaluate_quarterly_triggers(obs_single)
    assert rep_single.triggered_count == 1
    assert rep_single.urgency == "TARGETED_AUDIT"
    assert rep_single.affected_frameworks == (1, 2, 10, 11)

    obs_two = QuarterlyObservation("Saffron", "2027-Q2", -35.0, 5.5, 1.2, 50.0, 55.0, ())
    rep_two = evaluate_quarterly_triggers(obs_two)
    assert rep_two.triggered_count == 2
    assert rep_two.urgency == "FULL_5DAY_SPRINT"


def test_trigger_invalid_utilisation_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_quarterly_triggers(QuarterlyObservation("E", "Q", 0.0, 0.0, 1.0, -5.0, 50.0))
    with pytest.raises(ValueError):
        evaluate_quarterly_triggers(QuarterlyObservation("E", "Q", 0.0, 0.0, 0.0, 50.0, 50.0))


# ---------------------------------------------------------------------------
# 5. M/G/1 queueing, multi-shock break-even, FTE floor, and lock-in analysis
# ---------------------------------------------------------------------------

def test_mg1_queue_wait_closed_form_and_explosion() -> None:
    # W_q = rho * S * (1 + c_s^2) / (2 * (1 - rho))
    w_50 = mg1_queue_wait_s(0.50, 1.0, 1.0)
    assert w_50 == pytest.approx(1.0, rel=1e-9)
    w_90 = mg1_queue_wait_s(0.90, 1.0, 1.0)
    assert w_90 == pytest.approx(9.0, rel=1e-9)
    with pytest.raises(ValueError):
        mg1_queue_wait_s(1.0, 1.0, 1.0)


def test_fte_floor_bounds_self_hosting_even_with_infinite_silicon() -> None:
    saffron = build_default_case_baselines()["saffron_core_cloud"]
    # Even at 1000x hardware perf/$ and 1000x model efficiency, FTE + overhead remain invariant
    extreme = simulate_shock_scenario(
        saffron,
        ShockVector("Infinite Silicon + 85% API Collapse", api_price_factor=0.15, hw_perf_per_dollar=1000.0, hw_perf_per_watt=1000.0, model_efficiency_gain=1000.0),
    )
    assert extreme["fte_floor_api_factor"] == pytest.approx(
        (saffron.monthly_fte_usd + saffron.monthly_overhead_risk_usd) / saffron.monthly_api_spend_usd,
        abs=1e-4,
    )
    # 0.15 < 0.1651 FTE floor -> self-hosting MUST lose on pure unit economics
    assert extreme["monthly_savings_usd"] < 0
    assert extreme["verdict"] == "REVERT_OR_HYBRID_API"


def test_aldermoor_sovereignty_mandate_is_price_inelastic() -> None:
    aldermoor = build_default_case_baselines()["aldermoor_health"]
    res = simulate_shock_scenario(
        aldermoor,
        ShockVector("API 95% Collapse", api_price_factor=0.05),
    )
    assert res["monthly_savings_usd"] < 0
    assert res["verdict"] == "SELF_HOST_MANDATED_SOVEREIGNTY"


def test_nilgiri_labs_fails_dedicated_self_host_even_at_baseline() -> None:
    nilgiri = build_default_case_baselines()["nilgiri_labs"]
    res = simulate_shock_scenario(nilgiri, ShockVector("Baseline"))
    assert res["monthly_savings_usd"] < 0
    assert res["verdict"] == "REVERT_OR_HYBRID_API"


def test_breakeven_surface_grid_monotonicity() -> None:
    saffron = build_default_case_baselines()["saffron_core_cloud"]
    grid = breakeven_surface_grid(saffron, api_factors=(1.0, 0.5, 0.25), hw_multipliers=(1.0, 2.0))
    assert len(grid) == 6
    # Holding HW constant at 1.0, savings must decrease as API price factor drops
    hw1 = [row["monthly_savings_usd"] for row in grid if row["hw_perf_per_dollar"] == 1.0]
    assert hw1[0] > hw1[1] > hw1[2]


def test_commitment_lockin_option_value_rises_with_deflation() -> None:
    slow = commitment_lockin_analysis(7800.0, 33947.47, 5603.50, annual_api_deflation_rate=0.15)
    fast = commitment_lockin_analysis(7800.0, 33947.47, 5603.50, annual_api_deflation_rate=0.60)
    assert fast["option_value_of_flexibility_usd"] > slow["option_value_of_flexibility_usd"]
    assert fast["npc_adaptive_hybrid_usd"] <= fast["npc_1yr_rolling_usd"]
    assert fast["adaptive_switch_month"] > 0


# ---------------------------------------------------------------------------
# 6. Frameworks 1-12 unification, maturity scorecard, and 5-day sprint runner
# ---------------------------------------------------------------------------

def test_frameworks_1_to_12_registry_complete() -> None:
    assert len(FRAMEWORKS_1_TO_12) == 12
    assert [f.number for f in FRAMEWORKS_1_TO_12] == list(range(1, 13))
    disciplines_used = {f.owning_discipline for f in FRAMEWORKS_1_TO_12}
    assert disciplines_used == {"D1", "D2", "D3", "D4", "D5"}


def test_maturity_scorecard_weakest_link_cap() -> None:
    # High average (80%) but one discipline at 25% (3/12) -> must cap band at DISCIPLINED
    ass = DisciplineAssessment(
        estate_name="Unbalanced Corp",
        quarter_label="2027-Q1",
        scores={"D1": (4, 4, 4), "D2": (4, 4, 4), "D3": (1, 1, 1), "D4": (4, 4, 4), "D5": (4, 3, 4)},
    )
    rep = score_enduring_disciplines(ass)
    assert rep["composite_score"] > 80.0
    assert rep["weakest_discipline_id"] == "D3"
    assert rep["weakest_link_capped"] is True
    assert rep["maturity_band"] == "DISCIPLINED"


def test_maturity_scorecard_rejects_bad_scores() -> None:
    with pytest.raises(ValueError):
        score_enduring_disciplines(
            DisciplineAssessment("Bad", "Q1", {"D1": (5, 0, 0), "D2": (1, 1, 1), "D3": (1, 1, 1), "D4": (1, 1, 1), "D5": (1, 1, 1)})
        )


def test_five_day_sprint_scales_by_urgency_and_estate_mode() -> None:
    obs_quiet = QuarterlyObservation("Saffron", "Q3", -5.0, 1.0, 1.05, 50.0, 52.0, ())
    obs_shock = QuarterlyObservation("Saffron", "Q2", -40.0, 6.0, 1.7, 50.0, 70.0, ("EU-AI-Act",))
    mat = score_enduring_disciplines(
        DisciplineAssessment("Saffron", "Q2", {f"D{i}": (3, 3, 3) for i in range(1, 6)})
    )
    sp_quiet = build_five_day_refresh_sprint(evaluate_quarterly_triggers(obs_quiet), mat, "enterprise")
    sp_full = build_five_day_refresh_sprint(evaluate_quarterly_triggers(obs_shock), mat, "enterprise")
    sp_lite = build_five_day_refresh_sprint(evaluate_quarterly_triggers(obs_shock), mat, "startup_lite")
    sp_air = build_five_day_refresh_sprint(evaluate_quarterly_triggers(obs_shock), mat, "airgapped")

    assert sp_quiet["total_engineer_hours"] < sp_full["total_engineer_hours"]
    assert sp_lite["total_engineer_hours"] < sp_full["total_engineer_hours"] < sp_air["total_engineer_hours"]
    assert len(sp_full["days"]) == 5


# ---------------------------------------------------------------------------
# 7. End-to-end Lab R execution and summary.json schema verification
# ---------------------------------------------------------------------------

def test_lab_r_cli_execution_and_summary_schema() -> None:
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab R failed: {proc.stderr}"
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert SUMMARY_JSON.exists()

    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert data["unit"] == 112
    assert data["consolidated_section"] == "25.9"
    assert data["frameworks_unified_count"] == 12
    assert set(data["section_b_triggers"].keys()) == {
        "saffron_q2_2027",
        "nilgiri_q2_2027",
        "aldermoor_q2_2027",
        "saffron_q3_quiet",
    }
    assert len(data["section_c_sensitivity"]["saffron_core_2d_surface"]) == 24
    assert len(data["section_d_disciplines_and_sprints"]["sprint_plans"]) == 4
