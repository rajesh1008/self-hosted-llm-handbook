"""Rigorous test suite for Unit 99 (shlh.finops and Lab Q)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shlh.finops.portfolio import (
    CapacityPricing,
    SpotPenaltyModel,
    critical_fractile_2tier,
    evaluate_portfolio,
    generate_synthetic_diurnal_demand,
    optimise_capacity_portfolio,
    solve_coupled_critical_reserve,
)
from shlh.finops.saffron_review import (
    SAFFRON_FTE_MONTHLY_USD,
    SAFFRON_INR_PER_USD,
    build_saffron_q4_review,
)
from shlh.finops.utilisation import (
    EndpointTelemetry,
    ReclamationPolicy,
    UtilisationSnapshot,
    audit_fleet_waste,
    evaluate_endpoint_waste,
    recommend_mig_profile,
)
from shlh.finops.waterfall import (
    EngineeringLever,
    WorkloadPeriodMetrics,
    compute_variance_waterfall,
    evaluate_engineering_roi,
    log_mean,
    speculative_decoding_speedup,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Utilisation hierarchy & waste reclamation tests
# ---------------------------------------------------------------------------
def test_utilisation_hierarchy_exact_math_and_stranded_spend_conservation() -> None:
    snap = UtilisationSnapshot(
        name="test_pool",
        gpu_count=2.0,
        hourly_rate_usd=4.0,
        allocated_gpu_hours=1296.0,  # 90% of 1440
        contracted_gpu_hours=1440.0,
        sm_active_ratio=0.50,
        hbm_achieved_gbps=2010.0,
        hbm_peak_gbps=3350.0,
        total_tokens_per_s=1000.0,
        goodput_tokens_per_s=800.0,
        slo_ceiling_tokens_per_s=2000.0,
    )
    assert math.isclose(snap.u_alloc, 0.90, rel_tol=1e-9)
    assert math.isclose(snap.u_sm, 0.45, rel_tol=1e-9)
    assert math.isclose(snap.u_hbm, 0.60, rel_tol=1e-9)
    assert math.isclose(snap.u_hbm_effective, 0.27, rel_tol=1e-9)
    assert math.isclose(snap.slo_yield, 0.80, rel_tol=1e-9)
    assert math.isclose(snap.u_good, 0.90 * 0.40, rel_tol=1e-9)
    assert snap.regime == "memory_bandwidth_bound_decode"

    # Period cost = 1440 * 4 = 5760; goodput = 800 * 3600 * 1296 / 1e6 = 3732.48 Mtok
    assert math.isclose(snap.period_cost_usd, 5760.0, rel_tol=1e-9)
    assert math.isclose(snap.period_goodput_mtok, 3732.48, rel_tol=1e-9)
    assert math.isclose(snap.usd_per_mtok_goodput, 5760.0 / 3732.48, rel_tol=1e-9)

    breakdown = snap.stranded_spend_breakdown()
    parts_sum = (
        breakdown["productive_goodput_usd"]
        + breakdown["unallocated_reserve_usd"]
        + breakdown["idle_or_batch_starved_usd"]
        + breakdown["slo_and_retry_waste_usd"]
    )
    assert math.isclose(parts_sum, breakdown["total_usd"], abs_tol=0.02)


def test_utilisation_snapshot_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        UtilisationSnapshot(
            name="bad",
            gpu_count=1.0,
            hourly_rate_usd=4.0,
            allocated_gpu_hours=720.0,
            contracted_gpu_hours=720.0,
            sm_active_ratio=0.5,
            hbm_achieved_gbps=1000.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=500.0,
            goodput_tokens_per_s=600.0,  # exceeds total_tokens_per_s
            slo_ceiling_tokens_per_s=2000.0,
        )


def test_mig_profile_selection_respects_headroom_and_boundaries() -> None:
    # 7.0 GiB * 1.35 = 9.45 GiB -> fits 1g.10gb (9.75 GiB)
    assert recommend_mig_profile(7.0, 1.35)[0] == "1g.10gb"
    # 14.0 GiB * 1.35 = 18.90 GiB -> fits 2g.20gb (19.50 GiB)
    assert recommend_mig_profile(14.0, 1.35)[0] == "2g.20gb"
    # 24.0 GiB * 1.35 = 32.40 GiB -> fits 3g.40gb (39.25 GiB)
    assert recommend_mig_profile(24.0, 1.35)[0] == "3g.40gb"
    # 60.0 GiB * 1.35 = 81.0 GiB -> requires full 7g.80gb
    assert recommend_mig_profile(60.0, 1.35)[0] == "7g.80gb"


def test_waste_reclamation_protects_sovereignty_standby_and_slo_breach() -> None:
    standby = EndpointTelemetry(
        endpoint_id="eu-standby",
        workload="eu_fallback",
        owner="leena.kapoor",
        environment="prod",
        gpu_type="H100-80GB",
        gpu_count=1.0,
        mig_profile="7g.80gb",
        hourly_rate_usd=4.0,
        alloc_util=0.02,
        sm_active=0.0,
        hbm_bw_util=0.0,
        p95_ttft_ms=0.0,
        ttft_slo_ms=1000.0,
        p95_tpot_ms=0.0,
        tpot_slo_ms=40.0,
        req_per_min=0.0,
        consecutive_idle_hours=500.0,
        peak_vram_gib=30.0,
        alloc_vram_gib=79.65,
        is_ha_standby=True,
        sovereignty_protected=True,
    )
    f_standby = evaluate_endpoint_waste(standby)
    assert f_standby.category == "PROTECTED_STANDBY"
    assert f_standby.reclaimable_monthly_usd == 0.0

    # Active training notebook must NOT be reaped as zombie even if idle_hours is high
    training_nb = EndpointTelemetry(
        endpoint_id="nb-train",
        workload="sft_job",
        owner="meera.iyer",
        environment="research",
        gpu_type="H100-80GB",
        gpu_count=1.0,
        mig_profile="7g.80gb",
        hourly_rate_usd=4.0,
        alloc_util=1.0,
        sm_active=0.005,
        hbm_bw_util=0.01,
        p95_ttft_ms=0.0,
        ttft_slo_ms=9999.0,
        p95_tpot_ms=0.0,
        tpot_slo_ms=9999.0,
        req_per_min=0.0,
        consecutive_idle_hours=10.0,
        peak_vram_gib=65.0,
        alloc_vram_gib=79.65,
        is_notebook=True,
        active_training_job=True,
    )
    f_train = evaluate_endpoint_waste(training_nb)
    assert f_train.category != "ZOMBIE_NOTEBOOK"


def test_waste_reclamation_detects_zombie_idle_and_overprovisioned_mig() -> None:
    zombie = EndpointTelemetry(
        endpoint_id="nb-1",
        workload="exp",
        owner="dev",
        environment="research",
        gpu_type="H100-80GB",
        gpu_count=1.0,
        mig_profile="7g.80gb",
        hourly_rate_usd=4.0,
        alloc_util=1.0,
        sm_active=0.002,
        hbm_bw_util=0.005,
        p95_ttft_ms=0.0,
        ttft_slo_ms=9999.0,
        p95_tpot_ms=0.0,
        tpot_slo_ms=9999.0,
        req_per_min=0.0,
        consecutive_idle_hours=8.0,
        peak_vram_gib=15.0,
        alloc_vram_gib=79.65,
        is_notebook=True,
    )
    mig_over = EndpointTelemetry(
        endpoint_id="ep-small",
        workload="draft",
        owner="dev",
        environment="prod",
        gpu_type="H100-80GB",
        gpu_count=1.0,
        mig_profile="7g.80gb",
        hourly_rate_usd=4.0,
        alloc_util=1.0,
        sm_active=0.15,
        hbm_bw_util=0.20,
        p95_ttft_ms=150.0,
        ttft_slo_ms=500.0,
        p95_tpot_ms=18.0,
        tpot_slo_ms=35.0,
        req_per_min=3.0,
        consecutive_idle_hours=0.0,
        peak_vram_gib=12.0,
        alloc_vram_gib=79.65,
    )
    report = audit_fleet_waste([zombie, mig_over], policy=ReclamationPolicy(), inr_per_usd=90.0)
    assert report.counts_by_category["ZOMBIE_NOTEBOOK"] == 1
    assert report.counts_by_category["OVERPROVISIONED_MIG"] == 1
    # Zombie reclaims 100% of 2880; MIG 7g -> 2g saves 5/7 of 2880 = 2057.14
    expected = 2880.0 + 2880.0 * (5.0 / 7.0)
    assert math.isclose(report.total_reclaimable_usd, expected, abs_tol=0.05)
    assert math.isclose(report.total_reclaimable_inr, report.total_reclaimable_usd * 90.0, abs_tol=1.0)


# ---------------------------------------------------------------------------
# 2. Newsvendor & GPU capacity portfolio optimiser tests
# ---------------------------------------------------------------------------
def test_critical_fractile_2tier_analytical_and_boundary_cases() -> None:
    assert math.isclose(critical_fractile_2tier(2.0, 4.0), 0.50, rel_tol=1e-9)
    assert math.isclose(critical_fractile_2tier(2.55, 4.00), 0.3625, rel_tol=1e-9)
    assert critical_fractile_2tier(4.0, 4.0) == 0.0
    assert critical_fractile_2tier(5.0, 4.0) == 0.0
    with pytest.raises(ValueError):
        critical_fractile_2tier(0.0, 4.0)


def test_spot_penalty_model_drain_cost_and_breakeven_hazard() -> None:
    sm = SpotPenaltyModel(
        spot_hourly_usd=1.35,
        on_demand_hourly_usd=4.00,
        preemption_rate_per_hour=0.04,
        replacement_minutes=6.0,  # 0.1 hr * 4.00 = 0.40
        recompute_penalty_usd=0.35,
        sla_penalty_usd=0.05,
        drought_probability=0.10,
    )
    # Drain cost = 0.40 + 0.35 + 0.05 = 0.80
    assert math.isclose(sm.drain_cost_per_event_usd, 0.80, rel_tol=1e-9)
    # Effective spot = 1.35 + 0.04 * 0.80 = 1.382
    assert math.isclose(sm.effective_spot_hourly_usd, 1.382, rel_tol=1e-9)
    # Blended async = 0.90 * 1.382 + 0.10 * 4.00 = 1.6438
    assert math.isclose(sm.blended_async_overflow_hourly_usd, 1.6438, rel_tol=1e-9)
    # Breakeven hazard = (4.00 - 1.35) / 0.80 = 3.3125 events/hr
    assert math.isclose(sm.breakeven_preemption_rate_per_hour, 2.65 / 0.80, rel_tol=1e-9)


def test_coupled_critical_reserve_matches_brute_force_global_optimum() -> None:
    sync, async_d = generate_synthetic_diurnal_demand(days=14, seed=42)
    sm = SpotPenaltyModel(
        spot_hourly_usd=1.35,
        on_demand_hourly_usd=4.00,
        preemption_rate_per_hour=0.05,
        replacement_minutes=6.0,
        recompute_penalty_usd=0.35,
        drought_probability=0.10,
    )
    pricing = CapacityPricing(
        reserved_3yr_usd=1.95,
        reserved_1yr_usd=2.55,
        on_demand_usd=4.00,
        spot_model=sm,
    )
    r_star, _ = solve_coupled_critical_reserve(
        sync,
        async_d,
        reserved_rate=pricing.reserved_1yr_usd,
        on_demand_rate=pricing.on_demand_usd,
        async_overflow_rate=sm.blended_async_overflow_hourly_usd,
    )
    # Brute-force check across every integer R from 0 to max_total
    max_r = int(math.ceil(float(np.max(sync + async_d))))
    costs = [
        evaluate_portfolio(sync, async_d, 0, r, pricing, use_spot_for_async=True).total_cost_usd
        for r in range(max_r + 1)
    ]
    brute_best_r = int(np.argmin(costs))
    assert r_star == brute_best_r
    assert costs[r_star] <= min(costs) + 1e-6


def test_extreme_spot_preemption_storm_disables_spot_rationally() -> None:
    sync = np.array([4.0, 6.0, 8.0, 5.0])
    async_d = np.array([3.0, 3.0, 3.0, 3.0])
    storm_spot = SpotPenaltyModel(
        spot_hourly_usd=1.35,
        on_demand_hourly_usd=4.00,
        preemption_rate_per_hour=5.0,  # extreme storm: effective spot > OD!
        replacement_minutes=6.0,
        recompute_penalty_usd=0.40,
        drought_probability=0.05,
    )
    assert storm_spot.effective_spot_hourly_usd > storm_spot.on_demand_hourly_usd
    assert math.isclose(storm_spot.blended_async_overflow_hourly_usd, 4.00, rel_tol=1e-9)
    pricing = CapacityPricing(
        reserved_3yr_usd=1.95, reserved_1yr_usd=2.55, on_demand_usd=4.00, spot_model=storm_spot
    )
    ev = evaluate_portfolio(sync, async_d, 0, 4, pricing, use_spot_for_async=True)
    assert ev.spot_gpu_hours == 0.0
    assert ev.spot_cost_usd == 0.0


def test_portfolio_optimiser_strictly_dominates_naive_baselines() -> None:
    sync, async_d = generate_synthetic_diurnal_demand(days=30, seed=20261203)
    sm = SpotPenaltyModel(1.35, 4.00, 0.04, 6.0, 0.35, 0.05, 0.08)
    pricing = CapacityPricing(1.95, 2.55, 4.00, sm)
    res = optimise_capacity_portfolio(sync, async_d, pricing)
    assert res["optimal_4tier_portfolio"].total_cost_usd < res["newsvendor_2tier_no_spot"].total_cost_usd
    assert res["newsvendor_2tier_no_spot"].total_cost_usd < res["all_on_demand"].total_cost_usd
    assert res["optimal_4tier_portfolio"].total_cost_usd < res["peak_reserved_1yr"].total_cost_usd


def test_capacity_pricing_rejects_inverted_tier_order() -> None:
    sm = SpotPenaltyModel(1.35, 4.00, 0.04, 6.0, 0.35)
    with pytest.raises(ValueError):
        CapacityPricing(reserved_3yr_usd=2.80, reserved_1yr_usd=2.55, on_demand_usd=4.00, spot_model=sm)


# ---------------------------------------------------------------------------
# 3. CFO Variance Waterfall (chained + LMDI) and Engineering ROI tests
# ---------------------------------------------------------------------------
def test_log_mean_continuity_and_bounds() -> None:
    assert math.isclose(log_mean(5.0, 5.0), 5.0, rel_tol=1e-12)
    assert math.isclose(log_mean(5.0, 5.0 + 1e-13), 5.0, rel_tol=1e-11)
    # Geometric mean < log_mean < arithmetic mean for a != b
    a, b = 2.0, 8.0
    lm = log_mean(a, b)
    assert math.sqrt(a * b) < lm < 0.5 * (a + b)
    with pytest.raises(ValueError):
        log_mean(0.0, 2.0)


def test_variance_waterfall_exact_zero_residual_for_chained_and_lmdi() -> None:
    base = [
        WorkloadPeriodMetrics("a", 1000.0, 4.00, 0.30, 10.0),
        WorkloadPeriodMetrics("b", 500.0, 4.00, 0.25, 20.0),
    ]
    targ = [
        WorkloadPeriodMetrics("a", 900.0, 2.50, 0.55, 16.5),
        WorkloadPeriodMetrics("b", 900.0, 2.30, 0.60, 32.0),
    ]
    wf = compute_variance_waterfall(base, targ)

    assert abs(wf.residual_usd) < 1e-12
    assert abs(wf.lmdi_residual_usd) < 1e-12

    chained_sum = (
        wf.mix_variance_usd + wf.rate_variance_usd + wf.utilisation_variance_usd + wf.efficiency_variance_usd
    )
    assert math.isclose(chained_sum, wf.total_unit_cost_delta_usd, abs_tol=1e-5)

    lmdi_sum = (
        wf.lmdi_mix_variance_usd
        + wf.lmdi_rate_variance_usd
        + wf.lmdi_utilisation_variance_usd
        + wf.lmdi_efficiency_variance_usd
    )
    assert math.isclose(lmdi_sum, wf.total_unit_cost_delta_usd, abs_tol=1e-5)

    # Spend bridge conservation: Spend_1 - Spend_0 == Vol + Mix + Rate + Util + Eff
    spend_bridge_sum = (
        wf.volume_spend_effect_usd
        + wf.mix_spend_effect_usd
        + wf.rate_spend_effect_usd
        + wf.utilisation_spend_effect_usd
        + wf.efficiency_spend_effect_usd
    )
    assert math.isclose(spend_bridge_sum, wf.total_spend_delta_usd, abs_tol=0.05)


def test_waterfall_isolates_pure_single_factor_changes() -> None:
    base = [WorkloadPeriodMetrics("only", 1000.0, 4.00, 0.40, 10.0)]
    # Pure rate cut: 4.00 -> 2.00 halves unit cost from 1.00 to 0.50
    targ_rate = [WorkloadPeriodMetrics("only", 1000.0, 2.00, 0.40, 10.0)]
    wf = compute_variance_waterfall(base, targ_rate)
    assert math.isclose(wf.rate_variance_usd, -0.50, abs_tol=1e-9)
    assert math.isclose(wf.lmdi_rate_variance_usd, -0.50, abs_tol=1e-9)
    assert abs(wf.mix_variance_usd) < 1e-9
    assert abs(wf.utilisation_variance_usd) < 1e-9
    assert abs(wf.efficiency_variance_usd) < 1e-9


def test_waterfall_rejects_mismatched_workload_sets() -> None:
    base = [WorkloadPeriodMetrics("a", 100.0, 4.0, 0.5, 10.0)]
    targ = [WorkloadPeriodMetrics("b", 100.0, 3.0, 0.5, 10.0)]
    with pytest.raises(ValueError):
        compute_variance_waterfall(base, targ)


def test_engineering_roi_and_negative_net_saving_rejection() -> None:
    good = EngineeringLever(
        name="fp8",
        lever_type="efficiency",
        addressed_monthly_spend_usd=30000.0,
        cost_reduction_fraction=0.35,
        engineering_fte_months=0.5,
        fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
        ongoing_monthly_ops_usd=100.0,
        eval_compute_oneoff_usd=300.0,
    )
    roi_good = evaluate_engineering_roi(good, annual_discount_rate=0.12, inr_per_usd=SAFFRON_INR_PER_USD)
    assert roi_good.verdict == "APPROVE_PRIORITY_1"
    assert roi_good.payback_months < 1.0
    assert roi_good.npv_12m_usd > 100000.0

    bad = EngineeringLever(
        name="overengineered_router",
        lever_type="mix",
        addressed_monthly_spend_usd=500.0,
        cost_reduction_fraction=0.10,  # $50/mo gross
        engineering_fte_months=2.0,
        fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
        ongoing_monthly_ops_usd=200.0,  # -$150/mo net!
    )
    roi_bad = evaluate_engineering_roi(bad)
    assert roi_bad.verdict == "REJECT_NEGATIVE_NET_SAVING"
    assert math.isinf(roi_bad.payback_months)


def test_speculative_decoding_speedup_flips_below_unity_at_high_batch() -> None:
    low_b = speculative_decoding_speedup(
        mean_accepted_tokens=2.6, draft_steps=4, draft_to_target_cost_ratio=0.12, batch_saturation_penalty=1.0
    )
    high_b = speculative_decoding_speedup(
        mean_accepted_tokens=2.6, draft_steps=4, draft_to_target_cost_ratio=0.12, batch_saturation_penalty=3.4
    )
    assert low_b > 2.0
    assert high_b < 1.0


# ---------------------------------------------------------------------------
# 4. Saffron review integration & Lab Q CLI / summary.json schema tests
# ---------------------------------------------------------------------------
def test_saffron_q4_review_determinism_and_case_continuity() -> None:
    r1 = build_saffron_q4_review()
    r2 = build_saffron_q4_review()
    assert r1 == r2
    assert r1["meta"]["oct_2026_api_spend_usd"] == 68376.0
    assert r1["meta"]["inr_per_usd"] == 90.0
    assert r1["meta"]["fte_monthly_usd"] == 2829.0
    # Utilisation funnel monotonicity: U_alloc > U_sm > U_good
    es = r1["utilisation_hierarchy"]["estate_summary"]
    assert es["weighted_u_alloc"] > es["weighted_u_sm"] > es["weighted_u_good"] > 0.0
    # ADR-0002 standby must be protected
    standby_findings = [
        f for f in r1["waste_audit"]["findings"] if f["endpoint_id"] == "ep-eu-fallback-adr0002"
    ]
    assert len(standby_findings) == 1
    assert standby_findings[0]["category"] == "PROTECTED_STANDBY"


def test_lab_ch99_cli_executes_and_writes_valid_summary_json(tmp_path: Path) -> None:
    out_file = tmp_path / "summary.json"
    script = CODE_ROOT / "labs" / "ch99" / "run_ch99.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--output", str(out_file), "--quiet"],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    required_keys = {
        "meta",
        "utilisation_hierarchy",
        "waste_audit",
        "capacity_portfolio",
        "variance_waterfall",
        "engineering_roi",
        "executive_tco_summary",
        "contrasting_cases",
    }
    assert required_keys.issubset(data.keys())
    assert data["executive_tco_summary"]["q4_optimised_self_hosted_all_in_usd"] < 25000.0
    assert data["executive_tco_summary"]["pct_reduction_vs_oct_api"] > 60.0
