"""Rigorous unit and integration test suite for Chapter 28 (Capacity planning)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shlh.capacity import (
    HardwareServiceProfile,
    HeadroomPolicy,
    WorkloadDriverSpec,
    build_capacity_workbook,
    build_diurnal_curve_24h,
    build_saffron_2027_drivers,
    compute_physical_fleet,
    compute_workload_month,
    critical_fractile,
    default_h100_31b_profile,
    expected_hourly_cost,
    format_workbook_markdown,
    logistic_ramp,
    lognormal_critical_fractile,
    naive_linear_extrapolation,
    norm_cdf,
    norm_ppf,
    optimise_reserved_continuous,
    optimise_reserved_discrete,
    sensitivity_sweep,
    serverless_to_gpu_hour_equivalent,
    simulate_aldermoor_airgap_procurement,
    simulate_month_fleet,
    simulate_nilgiri_step_function,
    simulate_saffron_2027_scenarios,
    synthesize_hourly_demand_profile,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Mathematical & statistical correctness
# ---------------------------------------------------------------------------

def test_norm_ppf_and_cdf_roundtrip():
    for p in (0.001, 0.01, 0.02425, 0.1, 0.5, 0.625, 0.9, 0.99, 0.999):
        z = norm_ppf(p)
        assert math.isclose(norm_cdf(z), p, rel_tol=1e-7, abs_tol=1e-8)
    with pytest.raises(ValueError):
        norm_ppf(0.0)
    with pytest.raises(ValueError):
        norm_ppf(1.0)


def test_critical_fractile_formula_and_boundaries():
    # Exact Saffron case: (7.60 - 2.85) / 7.60 = 0.625
    assert math.isclose(critical_fractile(2.85, 7.60), 0.625, rel_tol=1e-12)
    # Equal or higher reserved price => reserve 0
    assert critical_fractile(5.0, 5.0) == 0.0
    assert critical_fractile(6.0, 5.0) == 0.0
    # Invalid non-positive rates
    with pytest.raises(ValueError):
        critical_fractile(0.0, 5.0)
    with pytest.raises(ValueError):
        critical_fractile(2.0, -1.0)


def test_lognormal_closed_form_matches_monte_carlo():
    mean_d, cv, p_res, p_burst = 6.0, 0.65, 2.85, 7.60
    analytic = lognormal_critical_fractile(mean_d, cv, p_res, p_burst)
    assert math.isclose(analytic["critical_fractile"], 0.625, rel_tol=1e-12)

    # Large deterministic Monte Carlo draw verifying closed-form C* and J(C*).
    rng = np.random.default_rng(28001)
    samples = rng.lognormal(analytic["mu"], analytic["sigma"], size=200_000)
    emp = optimise_reserved_continuous(samples, p_res=p_res, p_burst=p_burst)
    assert math.isclose(emp["optimal_capacity"], analytic["optimal_capacity"], rel_tol=0.015)
    assert math.isclose(emp["optimal"].total_cost_hr, analytic["optimal_cost_hr"], rel_tol=0.01)


def test_expected_hourly_cost_strict_convexity_and_global_optimum():
    rng = np.random.default_rng(28002)
    demand = rng.lognormal(mean=1.2, sigma=0.55, size=2_000)
    p_res, p_burst = 2.85, 7.60
    opt = optimise_reserved_continuous(demand, p_res, p_burst)
    c_star = opt["optimal_capacity"]
    j_star = opt["optimal"].total_cost_hr

    # Any perturbation left or right of C* cannot beat J(C*).
    for delta in (-2.0, -0.5, -0.1, 0.1, 0.5, 2.0):
        c_test = max(0.0, c_star + delta)
        j_test = expected_hourly_cost(c_test, demand, p_res, p_burst).total_cost_hr
        assert j_test >= j_star - 1e-9

    # Discrete finite-difference convexity: J(k+1) - 2*J(k) + J(k-1) >= 0.
    disc = optimise_reserved_discrete(demand, p_res, p_burst, step_size=1.0)
    costs = [r.total_cost_hr for r in disc["curve"]]
    for i in range(1, len(costs) - 1):
        assert (costs[i + 1] - 2.0 * costs[i] + costs[i - 1]) >= -1e-9


def test_burst_cap_and_shortage_penalty_push_optimal_capacity_up():
    rng = np.random.default_rng(28003)
    demand = rng.lognormal(mean=1.5, sigma=0.5, size=1_000)
    unconstrained = optimise_reserved_continuous(demand, p_res=2.85, p_burst=7.60)
    # Air-gap / zero burst cap with steep shortage penalty forces much higher C*.
    airgap = optimise_reserved_continuous(
        demand, p_res=2.85, p_burst=7.60, burst_cap=0.0, p_shortage=150.0
    )
    assert airgap["optimal_capacity"] > unconstrained["optimal_capacity"]
    assert airgap["optimal"].hours_in_shortage_pct < 3.0


def test_discrete_node_granularity_penalty():
    rng = np.random.default_rng(28004)
    demand = rng.lognormal(mean=1.6, sigma=0.6, size=1_500)
    opt_1 = optimise_reserved_discrete(demand, p_res=2.85, p_burst=7.60, step_size=1.0)
    opt_8 = optimise_reserved_discrete(demand, p_res=2.85, p_burst=7.60, step_size=8.0)
    # Coarser 8-GPU node granularity can never beat 1-GPU granularity.
    assert opt_8["optimal"].total_cost_hr >= opt_1["optimal"].total_cost_hr - 1e-9
    assert opt_8["optimal"].reserved_capacity % 8.0 == 0.0


def test_serverless_to_gpu_hour_equivalence_math():
    hw = default_h100_31b_profile()
    eq = serverless_to_gpu_hour_equivalent(
        input_usd_per_mtok=0.35,
        output_usd_per_mtok=1.35,
        hw=hw,
        uncached_input_share=0.70,
        cached_input_share=0.15,
        output_share=0.15,
        cached_usd_per_mtok=0.175,
    )
    # Hand-check blended price: 0.70*0.35 + 0.15*0.175 + 0.15*1.35 = 0.47375 USD/Mtok.
    assert math.isclose(eq["blended_usd_per_mtok"], 0.47375, rel_tol=1e-9)
    # Hand-check GPU-seconds per Mtok: (0.7e6/11500 + 0.15e6/115000 + 0.15e6/1100) / 0.78
    raw_s = 0.7e6 / 11_500.0 + 0.15e6 / 115_000.0 + 0.15e6 / 1_100.0
    expected_mtok_hr = 3600.0 / (raw_s / 0.78)
    assert math.isclose(eq["mtok_per_gpu_hour_at_slo"], expected_mtok_hr, rel_tol=1e-9)
    assert math.isclose(
        eq["equivalent_usd_per_gpu_hour"],
        expected_mtok_hr * 0.47375,
        rel_tol=1e-9,
    )

    with pytest.raises(ValueError):
        serverless_to_gpu_hour_equivalent(0.35, 1.35, hw, 0.5, 0.3, 0.0)


def test_sensitivity_sweep_monotonic_in_burst_ratio():
    rng = np.random.default_rng(28005)
    demand = rng.lognormal(mean=1.4, sigma=0.5, size=1_000)
    rows = sensitivity_sweep(demand, p_res=2.85, burst_ratios=[1.25, 2.0, 3.0, 5.0])
    # As burst gets costlier relative to reserved, optimal reserved capacity is non-decreasing.
    c_stars = [r["continuous_c_star"] for r in rows]
    assert all(c_stars[i] <= c_stars[i + 1] + 1e-9 for i in range(len(c_stars) - 1))


# ---------------------------------------------------------------------------
# 2. Forecasting, S-curve adoption, and seasonal PAR compounding
# ---------------------------------------------------------------------------

def test_logistic_ramp_launch_and_symmetry():
    assert logistic_ramp(month=1, launch_month=3, midpoint_month=4.0) == 0.0
    assert logistic_ramp(month=2, launch_month=3, midpoint_month=4.0) == 0.0
    assert math.isclose(logistic_ramp(month=4, launch_month=3, midpoint_month=4.0), 0.5, rel_tol=1e-12)
    assert logistic_ramp(month=10, launch_month=3, midpoint_month=4.0) > 0.99
    # Established workload (midpoint None) immediately returns 1.0 from launch_month.
    assert logistic_ramp(month=1, launch_month=1, midpoint_month=None) == 1.0


def test_diurnal_curve_normalisation_and_peak():
    for target in (1.0, 1.8, 2.25, 3.1):
        c = build_diurnal_curve_24h(peak_mult=target)
        assert c.shape == (24,)
        assert math.isclose(float(c.mean()), 1.0, rel_tol=1e-6)
        assert math.isclose(float(c.max()), target, rel_tol=1e-3)
    with pytest.raises(ValueError):
        build_diurnal_curve_24h(peak_mult=0.8)


def test_seasonal_par_compounding_preserves_mean_and_amplifies_peak():
    trace, stats = synthesize_hourly_demand_profile(
        mean_gpus=4.0,
        diurnal_peak_mult=2.30,
        weekend_ratio=0.25,
        month_end_mult=2.00,
        month_end_start_day=25,
        stochastic_sigma=0.08,
        days=30,
        seed=28006,
    )
    assert trace.size == 720
    assert math.isclose(stats["mean_gpus"], 4.0, rel_tol=0.02)
    # Compound deterministic PAR must equal product of diurnal * dow * month_end factors.
    expected_det = stats["par_diurnal"] * stats["par_dow"] * stats["par_month_end"]
    assert math.isclose(stats["par_compound_deterministic"], expected_det, rel_tol=1e-9)
    # Compound peak significantly exceeds any individual seasonal factor.
    assert stats["par_empirical_p99"] > 3.5


def test_naive_linear_extrapolation_underpredicts_scurve_ramp():
    s = simulate_saffron_2027_scenarios()
    m4_actual = s["portfolio"][3]["slo_mean_gpus"]
    m4_naive = s["naive_linear_means"][3]
    # By Month 4, S-curve launches of Saffron Ask + ERP API exceed naive linear by >2x.
    assert m4_actual > 2.0 * m4_naive
    with pytest.raises(ValueError):
        naive_linear_extrapolation([1.0], [2.0], [3.0])


def test_hardware_profile_and_workload_validation():
    with pytest.raises(ValueError):
        HardwareServiceProfile("bad", 0.0, 10.0, 10.0, 0.8)
    with pytest.raises(ValueError):
        HardwareServiceProfile("bad", 10.0, 10.0, 10.0, 1.2)
    with pytest.raises(ValueError):
        HardwareServiceProfile("bad", 10.0, 10.0, 10.0, 0.8, vram_gb=80.0, weights_gb=85.0)
    with pytest.raises(ValueError):
        WorkloadDriverSpec("bad", "d", -1.0, 0.0, 10.0, 100.0, 0.0, 0.5, 10.0, 0.0, 1.0, 2.0, 1.2, 1.5)


def test_workload_month_prefill_decode_conservation():
    hw = default_h100_31b_profile()
    spec = build_saffron_2027_drivers()[0]  # invoice_extraction
    row = compute_workload_month(spec, hw, month=1, hours_per_month=730.0)
    assert math.isclose(row.slo_mean_gpus, row.raw_mean_gpus / hw.rho_max, rel_tol=1e-9)
    assert math.isclose(
        (row.prefill_gpu_hours + row.decode_gpu_hours) / 730.0,
        row.raw_mean_gpus,
        rel_tol=1e-9,
    )


# ---------------------------------------------------------------------------
# 3. Fleet N+1 headroom, availability, and latency-knee simulation
# ---------------------------------------------------------------------------

def test_n1_and_drain_headroom_granularity():
    pol_1gpu = HeadroomPolicy(failure_domain_gpus=1, n_plus_k_fail=1, drain_domains=0)
    pol_1gpu_drain = HeadroomPolicy(failure_domain_gpus=1, n_plus_k_fail=1, drain_domains=1)
    pol_4gpu = HeadroomPolicy(failure_domain_gpus=4, n_plus_k_fail=1, drain_domains=0)
    pol_no_n1 = HeadroomPolicy(failure_domain_gpus=1, n_plus_k_fail=0, drain_domains=0)

    s1 = compute_physical_fleet(8, pol_1gpu)
    s1d = compute_physical_fleet(8, pol_1gpu_drain)
    s4 = compute_physical_fleet(8, pol_4gpu)
    s0 = compute_physical_fleet(8, pol_no_n1)

    assert s1.total_physical_gpus == 9
    assert s1d.total_physical_gpus == 10
    assert s4.total_physical_gpus == 12
    assert s4.overhead_pct == 50.0
    # N+1 fleet has strictly higher availability than N+0 fleet.
    assert s1.fleet_n1_availability_pct > s0.fleet_n1_availability_pct


def test_simulate_month_fleet_burst_prevents_slo_collapse():
    trace, _ = synthesize_hourly_demand_profile(
        mean_gpus=4.5, diurnal_peak_mult=2.3, month_end_mult=1.9, seed=28007
    )
    no_burst = simulate_month_fleet(
        trace, physical_gpus=6, n1_safe_serving_gpus=5, p_res=2.85, p_burst=7.60, burst_enabled=False
    )
    with_burst = simulate_month_fleet(
        trace, physical_gpus=6, n1_safe_serving_gpus=5, p_res=2.85, p_burst=7.60, burst_enabled=True
    )
    assert no_burst["slo_breach_hours"] > 50.0
    assert no_burst["p95_ttft_ms"] > 2_000.0
    assert with_burst["slo_breach_hours"] == 0.0
    assert with_burst["p95_ttft_ms"] < 800.0


# ---------------------------------------------------------------------------
# 4. Running cases: Saffron post-mortem, Nilgiri step-function, Aldermoor air-gap
# ---------------------------------------------------------------------------

def test_saffron_two_stage_failure_and_corrected_plan_dominance():
    s = simulate_saffron_2027_scenarios()
    strat_a = s["strategies"]["A_mis_sized_static_8gpu"]
    strat_b = s["strategies"]["B_peak_chasing_no_burst"]
    strat_c = s["strategies"]["C_all_serverless"]
    strat_d = s["strategies"]["D_corrected_base_burst"]

    # Failure 1 (Month 1): Static 8-GPU reservation suffers severe idle under-utilisation (<15%).
    assert strat_a["months"][0]["mean_physical_util_pct"] < 15.0
    assert strat_a["months"][0]["slo_breach_hours"] == 0.0

    # Failure 2 (Month 4): Organic growth + S-curve product launches saturate static 8-GPU node.
    assert strat_a["months"][3]["slo_breach_hours"] > 80.0
    assert strat_a["months"][3]["p95_ttft_ms"] > 3_000.0

    # Corrected Strategy D achieves 0 SLO breaches and beats BOTH Peak-Chasing and 100% Serverless all-in.
    assert strat_d["annual"]["annual_slo_breach_hours"] == 0.0
    assert strat_d["annual"]["annual_all_in_usd"] < strat_b["annual"]["annual_all_in_usd"] * 0.5
    assert strat_d["annual"]["annual_all_in_usd"] < strat_c["annual"]["annual_all_in_usd"]

    # 4-FTE 24x7 sensitivity check confirms Ch 3's ops-tax insight.
    assert s["d_all_in_with_4fte_usd"] > strat_c["annual"]["annual_all_in_usd"]


def test_capacity_workbook_structure_and_markdown():
    s = simulate_saffron_2027_scenarios()
    wb = build_capacity_workbook(s)
    assert len(wb["monthly"]) == 12
    assert len(wb["quarterly"]) == 4
    annual_from_q = sum(q["total_all_in_usd"] for q in wb["quarterly"])
    assert math.isclose(
        annual_from_q,
        s["strategies"]["D_corrected_base_burst"]["annual"]["annual_all_in_usd"],
        rel_tol=1e-9,
    )
    md = format_workbook_markdown(wb)
    assert "Q1 2027" in md and "Q4 2027" in md


def test_nilgiri_step_function_breakeven_and_indiaai():
    n = simulate_nilgiri_step_function()
    assert n["breakeven_box2_month"] is not None
    assert 6 <= n["breakeven_box2_month"] <= 15
    assert 0.70 < n["critical_fractile_box_vs_serverless"] < 0.85
    # IndiaAI subsidised rate (Rs 65/hr = USD 0.72/hr) strictly beats commercial serverless overflow.
    for row in n["months"]:
        assert row["cost_1box_indiaai_usd"] <= row["cost_1box_serverless_usd"] + 1e-9


def test_aldermoor_airgap_lead_time_prevents_deficit():
    al = simulate_aldermoor_airgap_procurement()
    assert al["total_lead_months"] == 6
    assert al["node1_n1_safe_share_pct"] == 50.0
    assert al["node2_n1_safe_share_pct"] == 75.0
    assert al["proactive_deficit_months"] == 0
    assert al["reactive_deficit_months"] >= 2
    assert al["proactive_trigger_month"] < al["reactive_trigger_month"]


# ---------------------------------------------------------------------------
# 5. End-to-end Lab CLI runner & summary.json schema invariants
# ---------------------------------------------------------------------------

def test_lab_runner_cli_and_summary_schema():
    lab_script = CODE_ROOT / "labs" / "ch28" / "run_ch28.py"
    res = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in res.stdout

    summary_path = CODE_ROOT / "runs" / "ch28" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 28
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert math.isclose(data["pricing"]["critical_fractile_q_star"], 0.625, rel_tol=1e-9)
    assert len(data["saffron_2027_monthly_forecast"]) == 12
    assert len(data["saffron_2027_workbook"]["quarterly"]) == 4

    # Verify all 6 vector+raster figure assets exist and are non-empty.
    ws_root = CODE_ROOT.parent
    for rel_fig in data["figures"]:
        fig_path = ws_root / rel_fig
        assert fig_path.exists(), f"Missing figure {fig_path}"
        assert fig_path.stat().st_size > 10_000, f"Figure too small: {fig_path}"
