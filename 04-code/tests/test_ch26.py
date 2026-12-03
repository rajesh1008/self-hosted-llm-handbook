"""Unit, invariant, edge-case, and lab verification tests for Chapter 26 (shlh.sourcing)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

from shlh.sourcing import (
    ALDERMOOR_FTE_MONTH_USD,
    BYTES_PER_GB,
    BYTES_PER_GIB,
    HOURS_PER_MONTH,
    NILGIRI_FTE_MONTH_USD,
    OPTION_CATEGORIES,
    SAFFRON_FTE_MONTH_USD,
    SAFFRON_OCT_API_USD,
    ContractTerms,
    HardGateRequirement,
    MonteCarloConfig,
    OperationalRiskProfile,
    PortfolioSlice,
    ResidualWeights,
    SourcingOption,
    WorkloadDemand,
    build_aldermoor_cases,
    build_nilgiri_case,
    build_saffron_case,
    capital_recovery_factor,
    commitment_breakeven_utilisation,
    commitment_price_compression_regret,
    discount_factor,
    evaluate_blended_portfolio,
    evaluate_hard_gates,
    evaluate_option_monthly_cost,
    evaluate_sourcing_matrix,
    gb_to_gib,
    gib_to_gb,
    option_horizon_npv,
    owned_gpu_monthly_tco,
    present_value_annuity,
    residual_score,
    run_deterministic_stress_grid,
    run_monte_carlo_sourcing,
    spot_effective_hourly_cost,
    transfer_hours_for_gb,
)

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# 1. Unit conversions & financial mathematics
# ---------------------------------------------------------------------------
def test_gib_gb_roundtrip_and_ratio() -> None:
    gib = 850.0
    gb = gib_to_gb(gib)
    assert math.isclose(gb, gib * (BYTES_PER_GIB / BYTES_PER_GB), rel_tol=1e-12)
    assert gb > gib  # 1 GiB = 1.073741824 GB
    assert math.isclose(gb_to_gib(gb), gib, rel_tol=1e-12)
    with pytest.raises(ValueError):
        gib_to_gb(-1.0)
    with pytest.raises(ValueError):
        gb_to_gib(-0.1)


def test_transfer_hours_bits_vs_bytes() -> None:
    # 100 decimal GB over 1.0 Gbps link at 100% efficiency = 100 / 0.125 = 800 seconds
    hrs_100 = transfer_hours_for_gb(100.0, link_gbps=1.0, efficiency=1.0)
    assert math.isclose(hrs_100, 800.0 / 3600.0, rel_tol=1e-12)
    # At 80% efficiency, transfer takes 1 / 0.8 = 1.25x longer
    hrs_80 = transfer_hours_for_gb(100.0, link_gbps=1.0, efficiency=0.80)
    assert math.isclose(hrs_80, hrs_100 / 0.80, rel_tol=1e-12)
    with pytest.raises(ValueError):
        transfer_hours_for_gb(100.0, link_gbps=0.0)
    with pytest.raises(ValueError):
        transfer_hours_for_gb(100.0, link_gbps=1.0, efficiency=1.5)


def test_capital_recovery_factor_and_annuity_inverse() -> None:
    # Zero WACC reduces to straight-line depreciation 1 / months
    assert math.isclose(capital_recovery_factor(0.0, 36), 1.0 / 36.0, rel_tol=1e-12)
    assert math.isclose(present_value_annuity(1000.0, 0.0, 36), 36000.0, rel_tol=1e-12)

    # Positive WACC: PV(CRF(r, m) * P, r, m) == P exactly
    principal = 304_000.0
    crf = capital_recovery_factor(0.10, 36)
    monthly_payment = principal * crf
    pv_recovered = present_value_annuity(monthly_payment, 0.10, 36)
    assert math.isclose(pv_recovered, principal, rel_tol=1e-9)
    # Discount factor sum equals PV of $1/month annuity
    df_sum = sum(discount_factor(0.10, m) for m in range(1, 37))
    assert math.isclose(df_sum, present_value_annuity(1.0, 0.10, 36), rel_tol=1e-9)


def test_capital_recovery_factor_validation() -> None:
    with pytest.raises(ValueError):
        capital_recovery_factor(0.10, 0)
    with pytest.raises(ValueError):
        capital_recovery_factor(-0.05, 36)


# ---------------------------------------------------------------------------
# 2. Commitment break-even, price-compression regret & spot preemption
# ---------------------------------------------------------------------------
def test_commitment_breakeven_utilisation() -> None:
    u_star = commitment_breakeven_utilisation(2.65, 4.10)
    assert math.isclose(u_star, 2.65 / 4.10, rel_tol=1e-12)
    assert 0.64 < u_star < 0.65
    with pytest.raises(ValueError):
        commitment_breakeven_utilisation(2.0, 0.0)


def test_price_compression_regret_flips_sign_at_steep_drop() -> None:
    r_25 = commitment_price_compression_regret(2.65, 4.10, 0.25, months=36, gpus=8, annual_wacc=0.10)
    r_35 = commitment_price_compression_regret(2.65, 4.10, 0.35, months=36, gpus=8, annual_wacc=0.10)
    # At 25%/yr drop, 35.4% initial discount still saves money at 100% utilisation (negative regret)
    assert r_25["regret_usd"] < 0
    assert r_25["crossover_month"] == 20
    # At 35%/yr drop, market undercuts committed rate by month 14 and total regret turns positive!
    assert r_35["regret_usd"] > 0
    assert r_35["crossover_month"] == 14
    assert r_35["pv_committed_usd"] == r_25["pv_committed_usd"]


def test_spot_preemption_monotonic_and_unviable_guard() -> None:
    low = spot_effective_hourly_cost(1.25, 0.02, 7.0, 2.85)
    mid = spot_effective_hourly_cost(1.25, 0.06, 7.0, 2.85)
    high = spot_effective_hourly_cost(1.25, 0.15, 7.0, 2.85)
    assert low["effective_hourly_usd"] < mid["effective_hourly_usd"] < high["effective_hourly_usd"]
    assert high["goodput_fraction"] < mid["goodput_fraction"] < low["goodput_fraction"]
    assert mid["effective_hourly_usd"] > 1.25
    # Extreme preemption storm (>=95% disruption) must raise ValueError
    with pytest.raises(ValueError):
        spot_effective_hourly_cost(1.25, 8.0, 10.0, 2.85)


def test_owned_gpu_tco_zero_and_discrete_spares() -> None:
    c = ContractTerms(
        pricing_model="owned_capex",
        capex_per_gpu_usd=38_000.0,
        depreciation_months=36,
        salvage_fraction=0.15,
        annual_wacc=0.10,
        it_power_kw_per_gpu=1.25,
        pue=1.35,
        electricity_usd_per_kwh=0.12,
        colo_rack_usd_per_gpu_month=240.0,
    )
    z = owned_gpu_monthly_tco(c, active_gpus=0, spare_ratio=0.125, annual_failure_rate=0.08, rma_turnaround_days=14.0)
    assert z["provisioned_gpus"] == 0 and z["capex_monthly_usd"] == 0.0

    tco = owned_gpu_monthly_tco(c, active_gpus=8, spare_ratio=0.125, annual_failure_rate=0.08, rma_turnaround_days=14.0)
    assert tco["spare_gpus"] == 1
    assert tco["provisioned_gpus"] == 9
    # Power check: 8 * 1.25 kW * 1.35 PUE * 730 h * $0.12 = $1,182.60; colo = 9 * $240 = $2,160 -> $3,342.60
    assert math.isclose(float(tco["power_and_colo_usd"]), 3342.60, abs_tol=0.02)
    assert float(tco["capex_monthly_usd"]) > 8000.0
    assert float(tco["spares_and_rma_usd"]) > 1000.0


# ---------------------------------------------------------------------------
# 3. Hard gates (Layer 1) & Residual tie-band scoring (Layer 3)
# ---------------------------------------------------------------------------
def test_hard_gates_are_non_compensatory() -> None:
    demand, options, req, _ = build_saffron_case()
    report = evaluate_sourcing_matrix(
        "saffron_gate_check", demand, options, req, fte_month_usd=SAFFRON_FTE_MONTH_USD
    )
    by_key = {e.option.key: e for e in report.entries}
    # IndiaAI is super cheap ($6.6k/mo vs $9.9k neocloud), yet MUST fail eligibility gate!
    assert by_key["indiaai_mission_subsidised"].gates.overall_state == "fail"
    assert "programme_eligibility" in by_key["indiaai_mission_subsidised"].gates.failed_gates
    assert by_key["indiaai_mission_subsidised"].rank_among_eligible is None
    # GPU marketplace fails residency & data_sovereignty and has unknown evidence floor
    assert by_key["gpu_marketplace_brokered"].gates.overall_state == "fail"
    assert "residency" in by_key["gpu_marketplace_brokered"].gates.failed_gates
    assert "evidence_floor" in by_key["gpu_marketplace_brokered"].gates.unknown_gates
    # Owned colocation fails exit_time (60 > 30) and lead_time (70 > 60)
    assert by_key["colocation_owned_8xh100"].gates.overall_state == "fail"
    assert set(by_key["colocation_owned_8xh100"].gates.failed_gates) == {"exit_time", "lead_time"}
    # On-prem fails operating_capacity (3.2 > 2.5) and lead_time (95 > 60)
    assert by_key["on_prem_owned_8xh100"].gates.overall_state == "fail"
    assert set(by_key["on_prem_owned_8xh100"].gates.failed_gates) == {"operating_capacity", "lead_time"}


def test_evidence_floor_produces_unknown_when_no_hard_fail() -> None:
    opt = SourcingOption(
        key="unverified_cloud",
        category="gpu_neocloud",
        label="Unverified neocloud",
        deployment_mode="3",
        contract=ContractTerms(pricing_model="per_gpu_hour", on_demand_gpu_hr_usd=2.0),
        risk=OperationalRiskProfile(
            processing_jurisdictions=("EU",),
            compulsion_set={"EU": "direct"},
            evidence_level="claimed",
        ),
    )
    req = HardGateRequirement(
        allowed_processing_jurisdictions=frozenset({"EU"}),
        allowed_compulsion_jurisdictions=frozenset({"EU"}),
        min_evidence_level="contractual",
    )
    ev = evaluate_hard_gates(opt, req, exit_working_days=10.0)
    assert ev.overall_state == "unknown"
    assert ev.failed_gates == ()
    assert ev.unknown_gates == ("evidence_floor",)


def test_residual_weights_must_sum_to_one_and_break_ties() -> None:
    with pytest.raises(ValueError):
        ResidualWeights(0.5, 0.5, 0.5, 0.0)

    demand = WorkloadDemand("tie_test", 100.0, 0.0, 50.0, 500.0, 1.2, 500.0 / 730.0, 50.0)
    # Option A is 5% cheaper, but Option B is inside 15% tie band and has far better residual scores
    opt_a = SourcingOption(
        key="opt_a_cheap_low_control",
        category="gpu_neocloud",
        label="Option A",
        deployment_mode="3",
        contract=ContractTerms(pricing_model="per_gpu_hour", on_demand_gpu_hr_usd=2.00),
        risk=OperationalRiskProfile(latency_predictability=2, architectural_control=1, exit_ease=1, lead_time_agility=2),
    )
    opt_b = SourcingOption(
        key="opt_b_slight_premium_high_control",
        category="gpu_neocloud",
        label="Option B",
        deployment_mode="3",
        contract=ContractTerms(pricing_model="per_gpu_hour", on_demand_gpu_hr_usd=2.10),
        risk=OperationalRiskProfile(latency_predictability=5, architectural_control=5, exit_ease=5, lead_time_agility=5),
    )
    report = evaluate_sourcing_matrix(
        "tie_band_test", demand, [opt_a, opt_b], HardGateRequirement(), fte_month_usd=3000.0, tie_band_fraction=0.15
    )
    assert report.recommended_key == "opt_b_slight_premium_high_control"
    assert residual_score(opt_b, ResidualWeights()) == 5.0


# ---------------------------------------------------------------------------
# 4. Contract renewal re-pricing & blended portfolio accounting
# ---------------------------------------------------------------------------
def test_1yr_renewal_reprices_while_3yr_stays_locked() -> None:
    demand = WorkloadDemand("renewal_test", 1000.0, 0.0, 300.0, 2000.0, 1.2, 2000.0 / 730.0, 100.0)
    common_risk = OperationalRiskProfile(ops_fte=0.5)
    opt_1yr = SourcingOption(
        key="c1yr",
        category="gpu_neocloud",
        label="1-yr",
        deployment_mode="3",
        contract=ContractTerms(
            pricing_model="per_gpu_hour",
            on_demand_gpu_hr_usd=2.50,
            committed_gpu_hr_usd=2.00,
            commitment_months=12,
            committed_gpus=4,
            burst_gpu_hr_usd=2.50,
        ),
        risk=common_risk,
    )
    opt_3yr = SourcingOption(
        key="c3yr",
        category="gpu_neocloud",
        label="3-yr",
        deployment_mode="3",
        contract=ContractTerms(
            pricing_model="per_gpu_hour",
            on_demand_gpu_hr_usd=2.50,
            committed_gpu_hr_usd=2.00,  # same starting rate to isolate renewal effect!
            commitment_months=36,
            committed_gpus=4,
            burst_gpu_hr_usd=2.50,
        ),
        risk=common_risk,
    )
    # With 0% price drop, 1-yr and 3-yr have identical NPV
    npv_1yr_flat = option_horizon_npv(demand, opt_1yr, 3000.0, horizon_months=36, annual_gpu_price_drop=0.0)
    npv_3yr_flat = option_horizon_npv(demand, opt_3yr, 3000.0, horizon_months=36, annual_gpu_price_drop=0.0)
    assert math.isclose(npv_1yr_flat, npv_3yr_flat, rel_tol=1e-9)

    # With 30%/yr price drop, 1-yr re-prices down at months 13 & 25 and strictly beats 3-yr!
    npv_1yr_drop = option_horizon_npv(demand, opt_1yr, 3000.0, horizon_months=36, annual_gpu_price_drop=0.30)
    npv_3yr_drop = option_horizon_npv(demand, opt_3yr, 3000.0, horizon_months=36, annual_gpu_price_drop=0.30)
    assert npv_1yr_drop < npv_3yr_drop * 0.85


def test_blended_portfolio_avoids_double_counting_shared_fte() -> None:
    _, _, _, slices = build_saffron_case()
    port = evaluate_blended_portfolio(
        slices=slices,
        shared_ops_fte=0.75,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        shared_standby_usd=259.90,
    )
    assert math.isclose(float(port["people_usd"]), 0.75 * SAFFRON_FTE_MONTH_USD, abs_tol=0.02)
    assert math.isclose(float(port["shared_standby_usd"]), 259.90, abs_tol=0.01)
    expected_total = (
        float(port["direct_infra_usd"])
        + float(port["people_usd"])
        + float(port["vendor_change_reserve_usd"])
        + float(port["shared_standby_usd"])
    )
    assert math.isclose(float(port["total_monthly_usd"]), expected_total, abs_tol=0.02)


# ---------------------------------------------------------------------------
# 5. Deterministic stress grid & seeded Monte Carlo invariants
# ---------------------------------------------------------------------------
def test_stress_grid_covers_plus_minus_40pct_and_flips_winner() -> None:
    demand, options, _, _ = build_saffron_case()
    gpu_opts = [o for o in options if o.key in ("serverless_gpu_endpoints", "neocloud_1yr_base_burst", "hyperscaler_3yr_reserved")]
    grid = run_deterministic_stress_grid(demand, gpu_opts, SAFFRON_FTE_MONTH_USD)
    ids = {r.scenario_id for r in grid}
    assert {"demand_down_40", "demand_up_40", "gpu_price_down_40", "gpu_price_up_40", "demand_up_40_price_up_40"}.issubset(ids)
    winners = {r.scenario_id: r.winner_key for r in grid}
    assert winners["demand_down_40"] == "serverless_gpu_endpoints"
    assert winners["demand_up_40_price_up_40"] == "neocloud_1yr_base_burst"


def test_monte_carlo_determinism_and_quantile_invariants() -> None:
    demand, options, _, _ = build_saffron_case()
    gpu_opts = [o for o in options if o.key in ("serverless_gpu_endpoints", "neocloud_1yr_base_burst", "hyperscaler_3yr_reserved")]
    cfg = MonteCarloConfig(trials=300, seed=424242)
    r1 = run_monte_carlo_sourcing(demand, gpu_opts, SAFFRON_FTE_MONTH_USD, cfg)
    r2 = run_monte_carlo_sourcing(demand, gpu_opts, SAFFRON_FTE_MONTH_USD, cfg)
    assert r1 == r2  # exact determinism

    total_win_rate = sum(v.win_rate for v in r1.values())
    assert math.isclose(total_win_rate, 1.0, abs_tol=0.005)
    for stats in r1.values():
        assert stats.p50_npv_usd <= stats.p90_npv_usd <= stats.p95_npv_usd <= stats.cvar90_npv_usd
        assert stats.mean_regret_usd >= 0.0
        assert stats.p95_regret_usd <= stats.max_regret_usd


# ---------------------------------------------------------------------------
# 6. Running-case continuity checks (Saffron, Nilgiri, Aldermoor)
# ---------------------------------------------------------------------------
def test_saffron_covers_all_eight_option_categories() -> None:
    _, options, _, _ = build_saffron_case()
    cats = {o.category for o in options}
    assert cats == set(OPTION_CATEGORIES)
    assert len(options) == 8


def test_nilgiri_operating_capacity_gate_eliminates_self_operated_gpus() -> None:
    demand, options, req, slices = build_nilgiri_case()
    report = evaluate_sourcing_matrix("nilgiri", demand, options, req, fte_month_usd=NILGIRI_FTE_MONTH_USD, annual_wacc=0.16)
    by_key = {e.option.key: e for e in report.entries}
    assert by_key["nilgiri_dedicated_cloud_gpu"].gates.overall_state == "fail"
    assert "operating_capacity" in by_key["nilgiri_dedicated_cloud_gpu"].gates.failed_gates
    assert by_key["nilgiri_colo_owned_gpu"].gates.overall_state == "fail"
    assert by_key["nilgiri_indiaai_startup"].gates.overall_state == "pass"
    assert by_key["nilgiri_managed_open_api"].gates.overall_state == "pass"

    blended = evaluate_blended_portfolio(slices, shared_ops_fte=0.15, fte_month_usd=NILGIRI_FTE_MONTH_USD)
    assert float(blended["total_monthly_usd"]) < 700.0  # decisively beats $1,900 Oct 2026 API spend


def test_aldermoor_track_a_air_gap_and_track_b_sovereignty_split() -> None:
    (dem_a, opts_a, req_a), (dem_b, opts_b, req_b) = build_aldermoor_cases()
    rep_a = evaluate_sourcing_matrix("aldermoor_a", dem_a, opts_a, req_a, ALDERMOOR_FTE_MONTH_USD, annual_wacc=0.08)
    assert rep_a.recommended_key == "aldermoor_on_prem_bare_metal"
    assert len(rep_a.eligible_entries()) == 1  # ONLY air-gapped on-prem passes!
    assert rep_a.eligible_entries()[0].monthly.provisioned_gpus == 9  # 1x 8-GPU node + 1 spare

    rep_b = evaluate_sourcing_matrix("aldermoor_b", dem_b, opts_b, req_b, ALDERMOOR_FTE_MONTH_USD, annual_wacc=0.08)
    by_key_b = {e.option.key: e for e in rep_b.entries}
    assert by_key_b["us_hyperscaler_standard"].gates.overall_state == "fail"
    assert "data_sovereignty" in by_key_b["us_hyperscaler_standard"].gates.failed_gates
    assert by_key_b["eu_sovereign_cloud_partition"].gates.overall_state == "pass"
    assert by_key_b["eu_native_neocloud"].gates.overall_state == "pass"
    assert rep_b.recommended_key == "eu_native_neocloud"


def test_egress_cost_and_exit_latency_scale_with_payload() -> None:
    base = WorkloadDemand("e1", 100.0, 0.0, 50.0, 200.0, 1.2, 200.0 / 730.0, monthly_egress_gb=100.0, stored_state_gib=100.0)
    heavy = WorkloadDemand("e2", 100.0, 0.0, 50.0, 200.0, 1.2, 200.0 / 730.0, monthly_egress_gb=5000.0, stored_state_gib=20_000.0)
    opt = SourcingOption(
        key="egress_test",
        category="hyperscaler_cloud",
        label="Hyperscaler",
        deployment_mode="3",
        contract=ContractTerms(pricing_model="per_gpu_hour", on_demand_gpu_hr_usd=4.0, egress_usd_per_gb=0.09),
        risk=OperationalRiskProfile(contract_notice_days=5.0, reprovision_days=5.0, exit_link_gbps=1.0),
    )
    b1 = evaluate_option_monthly_cost(base, opt, 3000.0)
    b2 = evaluate_option_monthly_cost(heavy, opt, 3000.0)
    assert math.isclose(b1.egress_usd, 9.0, abs_tol=0.01)
    assert math.isclose(b2.egress_usd, 450.0, abs_tol=0.01)
    assert b2.exit_working_days > b1.exit_working_days + 5.0  # 20 TiB over 1 Gbps adds days!


def test_invalid_option_category_and_negative_multiplier_rejected() -> None:
    with pytest.raises(ValueError):
        SourcingOption(
            key="bad",
            category="nonexistent_cloud",
            label="Bad",
            deployment_mode="3",
            contract=ContractTerms(pricing_model="per_token"),
            risk=OperationalRiskProfile(),
        )
    demand, options, _, _ = build_saffron_case()
    with pytest.raises(ValueError):
        evaluate_option_monthly_cost(demand, options[0], 3000.0, demand_multiplier=-0.5)


# ---------------------------------------------------------------------------
# 7. End-to-end Lab Q execution & summary.json contract verification
# ---------------------------------------------------------------------------
def test_lab_runner_cli_and_summary_json_invariants() -> None:
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    proc = subprocess.run(
        [sys.executable, os.path.join(CODE_DIR, "labs", "ch26", "run_ch26.py")],
        cwd=CODE_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab failed: {proc.stderr}"
    summary_path = os.path.join(CODE_DIR, "runs", "ch26", "summary.json")
    assert os.path.exists(summary_path)

    with open(summary_path, encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["unit"] == 26
    assert "EXECUTED — PASS" in data["execution_status"]
    assert data["saffron_ledger"]["oct_2026_api_baseline_usd"] == SAFFRON_OCT_API_USD
    assert data["saffron_ledger"]["full_estate_monthly_usd"] < SAFFRON_OCT_API_USD * 0.45
    assert data["saffron_ledger"]["adr"]["adr_id"] == "ADR-0026-SAFFRON"
    assert data["nilgiri_labs"]["adr"]["adr_id"] == "ADR-0026-NILGIRI"
    assert data["aldermoor"]["track_a_air_gap"]["adr"]["adr_id"] == "ADR-0026-ALDERMOOR-A"
    assert data["aldermoor"]["track_b_clinical_coding"]["adr"]["adr_id"] == "ADR-0026-ALDERMOOR-B"
    assert len(data["scale_crossover_curves"]) >= 10
    assert len(data["saffron_ledger"]["matrix"]["entries"]) == 8
