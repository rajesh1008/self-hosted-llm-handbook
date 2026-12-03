"""Rigorous pytest suite for Unit 64: The economics of specialisation (shlh.spececon).

Covers closed-form mathematical identities, boundary conditions, validation
errors, discrete refresh tax, double-dip payback traps, API deflation sensitivity,
three-way archetype dominance, tornado rankings, all 7 Saffron Ledger workloads,
Nilgiri Labs, Aldermoor Health Data GmbH, and Lab Q summary.json invariants.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from shlh.spececon import (
    FX_INR_PER_USD,
    LifecycleCostSpec,
    ServingOptionSpec,
    blueprint_worked_example_8,
    breakeven_monthly_volume,
    build_saffron_seven_workloads,
    compare_three_archetypes,
    compute_dominance_map,
    compute_refresh_tax,
    compute_upfront_lifecycle_cost,
    cost_per_delivered_correct_answer,
    evaluate_aldermoor_cases,
    evaluate_nilgiri_cases,
    evaluate_saffron_portfolio,
    evaluate_specialisation_economics,
    quality_adjusted_unit_cost,
    run_tornado_sensitivity,
)

REPO_CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Core mathematical identities & closed-form proofs
# ---------------------------------------------------------------------------

def test_quality_adjusted_unit_cost_exact_formula() -> None:
    u = quality_adjusted_unit_cost(
        variable_inference_usd_per_call=0.005,
        retry_rate=0.06,
        first_pass_accuracy=0.972,
        error_cost_usd=0.37,
    )
    expected = 0.005 * 1.06 + (1.0 - 0.972) * 0.37
    assert math.isclose(u, expected, rel_tol=1e-12)


def test_cdca_equals_loaded_unit_cost_divided_by_accuracy() -> None:
    cdca = cost_per_delivered_correct_answer(
        variable_inference_usd_per_call=0.010,
        retry_rate=0.10,
        first_pass_accuracy=0.80,
        error_cost_usd=2.00,
        fixed_monthly_usd=1000.0,
        monthly_volume=10_000,
    )
    # u_m = 0.011 + 0.20 * 2.00 = 0.411; fixed/V = 0.10; total = 0.511; /0.80 = 0.63875
    assert math.isclose(cdca, 0.63875, rel_tol=1e-12)


def test_upfront_lifecycle_cost_sums_all_five_stages_and_winning_share() -> None:
    spec = LifecycleCostSpec(
        data_eng_hours=10.0,
        legal_counsel_hours=2.0,
        data_tooling_usd=100.0,
        human_adjudication_usd=500.0,
        teacher_distillation_api_usd=250.0,
        single_run_gpu_hours=20.0,
        gpu_hourly_rate_usd=4.0,
        experiment_multiplier=10.0,
        experiment_eng_hours=15.0,
        eval_eng_hours=5.0,
        eval_compute_and_audit_usd=300.0,
        red_team_usd=200.0,
        rollout_eng_hours=10.0,
        rollout_infra_usd=150.0,
        ongoing_ops_fte_fraction=0.10,
        fixed_serving_delta_monthly_usd=400.0,
        refresh_cadence_months=6,
        refresh_cost_fraction_of_upfront=0.40,
        eng_hourly_rate_usd=20.0,
        fte_monthly_rate_usd=3200.0,
        counsel_hourly_rate_usd=300.0,
    )
    bd = compute_upfront_lifecycle_cost(spec, fx_inr_per_usd=90.0)
    # Stage 1: 10*20 + 2*300 + 100 = 900
    # Stage 2: 500 + 250 = 750
    # Stage 3: single=80, sweep=800, eng=300 -> 1100
    # Stage 4: 5*20 + 300 + 200 = 600
    # Stage 5: 10*20 + 150 = 350
    # Total C0 = 3700
    assert bd.data_and_legal_usd == 900.0
    assert bd.labelling_and_distillation_usd == 750.0
    assert bd.single_winning_gpu_run_usd == 80.0
    assert bd.experiment_total_usd == 1100.0
    assert bd.eval_and_red_team_usd == 600.0
    assert bd.registry_and_rollout_usd == 350.0
    assert bd.total_upfront_c0_usd == 3700.0
    assert bd.total_upfront_c0_inr == 3700.0 * 90.0
    assert math.isclose(bd.winning_run_share_pct, round(100.0 * 80.0 / 3700.0, 2))
    assert bd.single_refresh_event_usd == round(3700.0 * 0.40, 2)
    assert math.isclose(bd.ongoing_ops_monthly_usd, 320.0)


def test_breakeven_npv_volume_yields_exact_zero_npv_in_dcf() -> None:
    """Plugging closed-form V*_NPV back into the monthly DCF engine must give NPV == 0."""
    cases = {c.workload: c for c in build_saffron_seven_workloads()}
    inv = cases["invoice_extraction"]
    base = evaluate_specialisation_economics(
        workload=inv.workload,
        monthly_volume=inv.monthly_volume,
        incumbent_var_usd_per_call=inv.incumbent_var_usd_per_call,
        incumbent_retry_rate=inv.incumbent_retry_rate,
        incumbent_accuracy=inv.incumbent_accuracy,
        specialised_var_usd_per_call=inv.specialised_var_usd_per_call,
        specialised_retry_rate=inv.specialised_retry_rate,
        specialised_accuracy=inv.specialised_accuracy,
        error_cost_usd=inv.error_cost_usd,
        lifecycle_spec=inv.lifecycle_spec,
        horizon_months=24,
        annual_discount_rate=0.12,
    )
    assert base.breakeven_npv_volume is not None
    v_star = int(round(base.breakeven_npv_volume))
    check = evaluate_specialisation_economics(
        workload="v_star_identity_check",
        monthly_volume=v_star,
        incumbent_var_usd_per_call=inv.incumbent_var_usd_per_call,
        incumbent_retry_rate=inv.incumbent_retry_rate,
        incumbent_accuracy=inv.incumbent_accuracy,
        specialised_var_usd_per_call=inv.specialised_var_usd_per_call,
        specialised_retry_rate=inv.specialised_retry_rate,
        specialised_accuracy=inv.specialised_accuracy,
        error_cost_usd=inv.error_cost_usd,
        lifecycle_spec=inv.lifecycle_spec,
        horizon_months=24,
        annual_discount_rate=0.12,
    )
    # Within +/- 1 call rounding tolerance of exact zero NPV
    assert abs(check.npv_24m_usd) < 1.0


def test_zero_discount_rate_limit_matches_undiscounted_cash_flow() -> None:
    cases = {c.workload: c for c in build_saffron_seven_workloads()}
    tax = cases["tax_notice_triage"]
    res = evaluate_specialisation_economics(
        workload=tax.workload,
        monthly_volume=tax.monthly_volume,
        incumbent_var_usd_per_call=tax.incumbent_var_usd_per_call,
        incumbent_retry_rate=tax.incumbent_retry_rate,
        incumbent_accuracy=tax.incumbent_accuracy,
        specialised_var_usd_per_call=tax.specialised_var_usd_per_call,
        specialised_retry_rate=tax.specialised_retry_rate,
        specialised_accuracy=tax.specialised_accuracy,
        error_cost_usd=tax.error_cost_usd,
        lifecycle_spec=tax.lifecycle_spec,
        horizon_months=24,
        annual_discount_rate=0.0,
    )
    assert math.isclose(res.npv_24m_usd, res.undiscounted_net_24m_usd, abs_tol=0.05)


def test_negative_unit_margin_returns_none_breakeven_and_payback() -> None:
    be = breakeven_monthly_volume(
        upfront_c0_usd=20_000.0,
        net_unit_margin_delta_u_usd=-0.50,
        ongoing_fixed_and_ops_monthly_usd=1000.0,
        refresh_event_usd=5000.0,
        refresh_cadence_months=6,
    )
    assert be["v_floor"] is None
    assert be["v_simple_horizon"] is None
    assert be["v_npv"] is None


# ---------------------------------------------------------------------------
# 2. Boundary conditions & input validation
# ---------------------------------------------------------------------------

def test_lifecycle_spec_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        LifecycleCostSpec(data_eng_hours=-1.0, legal_counsel_hours=0.0)
    with pytest.raises(ValueError):
        LifecycleCostSpec(data_eng_hours=1.0, legal_counsel_hours=0.0, experiment_multiplier=0.5)
    with pytest.raises(ValueError):
        LifecycleCostSpec(data_eng_hours=1.0, legal_counsel_hours=0.0, refresh_cadence_months=0)


def test_serving_option_and_cdca_reject_invalid_accuracy_and_volume() -> None:
    with pytest.raises(ValueError):
        ServingOptionSpec("bad", "frontier_api", 0.01, 0.0, first_pass_accuracy=0.0)
    with pytest.raises(ValueError):
        ServingOptionSpec("bad", "frontier_api", 0.01, 0.0, first_pass_accuracy=1.05)
    with pytest.raises(ValueError):
        cost_per_delivered_correct_answer(0.01, 0.0, 0.95, monthly_volume=0)


def test_refresh_tax_active_vs_inclusive_counts() -> None:
    # Over 24 months with 6-month cadence: active refreshes at months 6, 12, 18 (3 events)
    rt = compute_refresh_tax(20_000.0, refresh_cadence_months=6, refresh_fraction=0.40, horizon_months=24)
    assert rt["refresh_months_active"] == [6, 12, 18]
    assert rt["refresh_months_inclusive"] == [6, 12, 18, 24]
    assert rt["single_refresh_event_usd"] == 8000.0
    assert rt["cumulative_active_refresh_usd"] == 24000.0
    assert math.isclose(rt["refresh_to_initial_capex_ratio"], 1.2)


# ---------------------------------------------------------------------------
# 3. Failure-mode & dynamic financial properties
# ---------------------------------------------------------------------------

def test_double_dip_refresh_trap_is_detected() -> None:
    spec = LifecycleCostSpec(
        data_eng_hours=40.0,
        legal_counsel_hours=6.0,
        data_tooling_usd=200.0,
        human_adjudication_usd=1800.0,
        teacher_distillation_api_usd=600.0,
        single_run_gpu_hours=24.0,
        gpu_hourly_rate_usd=3.50,
        experiment_multiplier=8.0,
        experiment_eng_hours=50.0,
        eval_eng_hours=30.0,
        eval_compute_and_audit_usd=500.0,
        red_team_usd=400.0,
        rollout_eng_hours=40.0,
        rollout_infra_usd=300.0,
        ongoing_ops_fte_fraction=0.12,
        fixed_serving_delta_monthly_usd=350.0,
        refresh_cadence_months=6,
        refresh_cost_fraction_of_upfront=0.60,
    )
    res = evaluate_specialisation_economics(
        workload="double_dip_test",
        monthly_volume=165_000,
        incumbent_var_usd_per_call=0.0110,
        incumbent_retry_rate=0.05,
        incumbent_accuracy=0.950,
        specialised_var_usd_per_call=0.0012,
        specialised_retry_rate=0.02,
        specialised_accuracy=0.955,
        error_cost_usd=0.45,
        lifecycle_spec=spec,
    )
    assert res.double_dip_after_refresh is True
    # Month 11 positive, Month 12 refresh knocks cumulative back negative
    m11 = next(r for r in res.schedule if r.month == 11)
    m12 = next(r for r in res.schedule if r.month == 12)
    assert m11.cumulative_cash_flow_usd > 0.0
    assert m12.cumulative_cash_flow_usd < 0.0


def test_api_deflation_monotonically_reduces_npv() -> None:
    cases = {c.workload: c for c in build_saffron_seven_workloads()}
    inv = cases["invoice_extraction"]
    npvs = []
    for defl in (0.0, 0.15, 0.30, 0.45):
        r = evaluate_specialisation_economics(
            workload=inv.workload,
            monthly_volume=inv.monthly_volume,
            incumbent_var_usd_per_call=inv.incumbent_var_usd_per_call,
            incumbent_retry_rate=inv.incumbent_retry_rate,
            incumbent_accuracy=inv.incumbent_accuracy,
            specialised_var_usd_per_call=inv.specialised_var_usd_per_call,
            specialised_retry_rate=inv.specialised_retry_rate,
            specialised_accuracy=inv.specialised_accuracy,
            error_cost_usd=inv.error_cost_usd,
            lifecycle_spec=inv.lifecycle_spec,
            annual_api_deflation_rate=defl,
        )
        npvs.append(r.npv_24m_usd)
    assert npvs[0] > npvs[1] > npvs[2] > npvs[3]


def test_three_way_archetype_comparison_and_dominance_transition() -> None:
    frontier = ServingOptionSpec("API", "frontier_api", 0.005, 0.06, 0.972)
    unadapted = ServingOptionSpec(
        "Unadapted Mid", "unadapted_medium", 0.0015, 0.03, 0.974,
        fixed_monthly_usd=450.0, upfront_c0_usd=2800.0, ongoing_ops_monthly_usd=150.0,
    )
    spec8b = ServingOptionSpec(
        "Spec 8B", "specialised_8b", 0.00068, 0.008, 0.990,
        fixed_monthly_usd=680.0, upfront_c0_usd=16600.0,
        refresh_event_usd=5800.0, refresh_cadence_months=9, ongoing_ops_monthly_usd=500.0,
    )
    cells = compute_dominance_map(
        volumes=[5_000, 1_200_000],
        refresh_cadences=[9],
        frontier_option=frontier,
        unadapted_mid_option=unadapted,
        specialised_8b_option=spec8b,
        error_cost_usd=0.37,
    )
    low_vol = next(c for c in cells if c.monthly_volume == 5_000)
    high_vol = next(c for c in cells if c.monthly_volume == 1_200_000)
    assert low_vol.winning_archetype == "frontier_api"
    assert high_vol.winning_archetype == "specialised_8b"


def test_tornado_sensitivity_is_sorted_descending_and_non_empty() -> None:
    cases = {c.workload: c for c in build_saffron_seven_workloads()}
    tax = cases["tax_notice_triage"]
    drivers = run_tornado_sensitivity(
        workload=tax.workload,
        monthly_volume=tax.monthly_volume,
        incumbent_var_usd_per_call=tax.incumbent_var_usd_per_call,
        incumbent_retry_rate=tax.incumbent_retry_rate,
        incumbent_accuracy=tax.incumbent_accuracy,
        specialised_var_usd_per_call=tax.specialised_var_usd_per_call,
        specialised_retry_rate=tax.specialised_retry_rate,
        specialised_accuracy=tax.specialised_accuracy,
        error_cost_usd=tax.error_cost_usd,
        lifecycle_spec=tax.lifecycle_spec,
    )
    assert len(drivers) == 7
    swings = [d.swing_usd for d in drivers]
    assert swings == sorted(swings, reverse=True)
    # On tax_notice_triage ($3/error), accuracy delta must be the #1 driver
    assert "Accuracy delta" in drivers[0].driver_name


# ---------------------------------------------------------------------------
# 4. Saffron Ledger 7-workload portfolio & Case Ledger continuity
# ---------------------------------------------------------------------------

def test_saffron_seven_workloads_match_case_ledger_oct2026_spend() -> None:
    cases = build_saffron_seven_workloads()
    assert len(cases) == 7
    # Matches runs/ch01/triage.csv exact token total (66,216 USD; + 2,160 ASR = 68,376 USD)
    assert round(sum(c.oct2026_api_usd for c in cases), 2) == 66216.0


def test_saffron_invoice_extraction_hits_1_4_month_payback_strong_go() -> None:
    port = evaluate_saffron_portfolio()
    inv = next(r for r in port["workloads"] if r.workload == "invoice_extraction")
    assert inv.verdict == "STRONG_GO"
    assert inv.simple_payback_months is not None
    assert 1.35 <= inv.simple_payback_months <= 1.48  # rounds to 1.4 months
    assert inv.npv_24m_usd > 200_000.0
    assert inv.upfront_breakdown.winning_run_share_pct < 2.0


def test_saffron_tax_notice_triage_hits_2_1_month_payback_strong_go() -> None:
    port = evaluate_saffron_portfolio()
    tax = next(r for r in port["workloads"] if r.workload == "tax_notice_triage")
    assert tax.verdict == "STRONG_GO"
    assert tax.simple_payback_months is not None
    assert 2.00 <= tax.simple_payback_months <= 2.18  # rounds to 2.1 months
    assert tax.npv_24m_usd > 150_000.0
    # Compute-only payback must be strictly slower than quality-adjusted payback
    assert tax.compute_only_payback_months is not None
    assert tax.compute_only_payback_months > tax.simple_payback_months * 3.0


def test_saffron_negative_countercases_have_negative_npv() -> None:
    port = evaluate_saffron_portfolio()
    by_name = {r.workload: r for r in port["workloads"]}
    for name in ("contract_review", "meeting_summaries", "email_drafting", "coding_assistant"):
        assert by_name[name].npv_24m_usd < 0.0
        assert by_name[name].verdict.startswith("NO_GO")
    assert by_name["contract_review"].breakeven_npv_volume is None
    assert by_name["contract_review"].verdict == "NO_GO_NEGATIVE_UNIT_MARGIN"


def test_contract_review_equal_accuracy_counterfactual_still_negative_npv() -> None:
    port = evaluate_saffron_portfolio()
    cr_eq = port["contract_review_equal_acc_counterfactual"]
    assert cr_eq.net_unit_margin_delta_u_usd > 0.0
    assert cr_eq.breakeven_npv_volume is not None
    assert cr_eq.breakeven_npv_volume > 6_000
    assert cr_eq.npv_24m_usd < 0.0
    assert cr_eq.verdict == "NO_GO_NEGATIVE_NPV"


def test_knowledge_assistant_flips_negative_under_25pct_api_deflation() -> None:
    base = evaluate_saffron_portfolio(annual_api_deflation_rate=0.0)
    defl = evaluate_saffron_portfolio(annual_api_deflation_rate=0.25)
    ka_base = next(r for r in base["workloads"] if r.workload == "knowledge_assistant")
    ka_defl = next(r for r in defl["workloads"] if r.workload == "knowledge_assistant")
    assert ka_base.npv_24m_usd > 0.0
    assert ka_defl.npv_24m_usd < 0.0
    assert ka_defl.verdict == "NO_GO_NEGATIVE_NPV"


def test_blueprint_worked_example_8_payload_completeness() -> None:
    bp8 = blueprint_worked_example_8()
    for key in (
        "invoice_extraction",
        "tax_notice_triage",
        "contract_review",
        "contract_review_equal_accuracy",
        "invoice_tornado",
    ):
        assert key in bp8
    assert len(bp8["invoice_tornado"]) == 7


# ---------------------------------------------------------------------------
# 5. Contrasting cases: Nilgiri Labs & Aldermoor Health Data GmbH
# ---------------------------------------------------------------------------

def test_nilgiri_labs_runway_gate_approves_narrow_and_rejects_full_agent() -> None:
    results = evaluate_nilgiri_cases()
    assert len(results) == 2
    narrow, full = results
    assert narrow.passes_cash_cap is True
    assert narrow.passes_payback_ceiling is True
    assert narrow.passes_no_double_dip is True
    assert narrow.startup_decision == "APPROVE_WITHIN_RUNWAY_CEILING"

    assert full.passes_cash_cap is False
    assert full.startup_decision == "REJECT_BREACHES_CASH_OR_PAYBACK_CEILING"
    assert full.result.npv_24m_usd < 0.0


def test_aldermoor_airgap_lts_positive_vs_rapid_refresh_negative() -> None:
    results = evaluate_aldermoor_cases()
    assert len(results) == 2
    lts = next(r for r in results if r.refresh_cadence_months == 12)
    rapid = next(r for r in results if r.refresh_cadence_months == 6)
    assert lts.compliance_adjusted_npv_24m_usd > 0.0
    assert lts.decision == "APPROVE_LTS_CADENCE"
    assert rapid.compliance_adjusted_npv_24m_usd < 0.0
    assert rapid.decision == "REJECT_EXCESSIVE_BOARD_CHURN"


# ---------------------------------------------------------------------------
# 6. Lab Q runner & summary.json verification
# ---------------------------------------------------------------------------

def test_lab_q_summary_json_exists_and_matches_schema() -> None:
    from labs.ch64.run_ch64 import run_lab_q

    payload = run_lab_q()
    summary_path = REPO_CODE_ROOT / "runs" / "ch64" / "summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["unit"] == 64
    assert loaded["execution_tier"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["fx_inr_per_usd"] == FX_INR_PER_USD
    assert len(loaded["saffron_portfolio_base"]["workloads"]) == 7
    assert len(loaded["nilgiri_cases"]) == 2
    assert len(loaded["aldermoor_cases"]) == 2
    assert len(loaded["dominance_map"]) == 11 * 6
    assert loaded["double_dip_demo"]["double_dip_after_refresh"] is True
    assert loaded["saffron_portfolio_base"]["portfolio_totals"]["approved_workloads"] == [
        "invoice_extraction",
        "tax_notice_triage",
    ]
    assert payload["unit"] == loaded["unit"]


def test_schedule_lengths_and_monotonic_discount_factors() -> None:
    port = evaluate_saffron_portfolio()
    for r in port["workloads"]:
        assert len(r.schedule) == 24
        assert r.schedule[0].month == 1
        assert r.schedule[-1].month == 24
        # Final cumulative discounted cash flow equals reported 24m NPV
        assert math.isclose(r.schedule[-1].cumulative_discounted_usd, r.npv_24m_usd, abs_tol=0.05)


def test_compare_three_archetypes_returns_all_three_sorted_inputs() -> None:
    opts = [
        ServingOptionSpec("API", "frontier_api", 0.01, 0.0, 0.98),
        ServingOptionSpec("Mid", "unadapted_medium", 0.003, 0.0, 0.97, fixed_monthly_usd=200.0),
        ServingOptionSpec("8B", "specialised_8b", 0.001, 0.0, 0.99, upfront_c0_usd=10000.0),
    ]
    rows = compare_three_archetypes(opts, monthly_volume=500_000, error_cost_usd=1.0)
    assert len(rows) == 3
    assert [r.archetype for r in rows] == ["frontier_api", "unadapted_medium", "specialised_8b"]
    # At 500k/mo and higher accuracy, specialised 8B must win on 24m NPV cost
    assert rows[2].horizon_npv_cost_usd < rows[0].horizon_npv_cost_usd
