"""Rigorous test suite for Unit 111 (Capstone 8: Saffron Ledger Year-End Economics Review).

Covers exact baseline reconciliation with Chapter 1, fleet/workload accounting invariants,
decimal GB vs binary GiB conversions, NPV/IRR/payback mathematics, 40% API price-cut stress
tests, dogmatic 100% self-hosting counterfactual, governance gate failure modes, and CLI/Lab R output.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.cap8_econreview import (
    AMORTISATION_MONTHS,
    BYTES_PER_GB,
    BYTES_PER_GIB,
    DEFAULT_ANNUAL_WACC,
    FTE_FULLY_LOADED_MONTHLY_USD,
    INR_PER_USD,
    OCT_2026_SEVEN_WORKLOAD_USD,
    STEADY_STATE_FTES,
    ValuationScenario,
    audit_twelve_frameworks,
    build_36_month_cashflows,
    compare_hybrid_vs_dogmatic_100pct_self_host,
    compute_breakeven_api_price_cut,
    compute_discounted_payback_months,
    compute_irr,
    compute_mirr,
    compute_npv,
    compute_payback_months,
    cross_case_reconciliation,
    default_non_recurring_events,
    default_ref_arch_20_fleet,
    default_saffron_workloads,
    evaluate_year2_board_gates,
    generate_cfo_board_memo,
    monthly_discount_rate,
    reconcile_twelve_month_pnl,
    run_price_cut_stress_grid,
    usd_to_inr_crore,
    usd_to_inr_lakh,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def test_oct_2026_baseline_matches_chapter1_ledger() -> None:
    """First seven workloads must reconcile to USD 68,376.50/mo (INR 61.54 lakh)."""
    workloads = default_saffron_workloads()
    assert len(workloads) == 8
    oct_total = sum(w.oct_2026_api_usd for w in workloads)
    assert math.isclose(oct_total, OCT_2026_SEVEN_WORKLOAD_USD, abs_tol=1e-6)
    assert usd_to_inr_lakh(oct_total) == 61.54
    # Adding Workload #8 (executive_research) yields flat 8-workload counterfactual of USD 72,000.00
    eight_total = sum(w.steady_counterfactual_api_usd for w in workloads)
    assert math.isclose(eight_total, 72_000.00, abs_tol=1e-6)


def test_fleet_bom_reconciles_with_workload_allocations() -> None:
    """Sum of workload direct GPU and infra allocations must exactly equal Reference Architecture 20 fleet BOM."""
    workloads = default_saffron_workloads()
    fleet = default_ref_arch_20_fleet()

    fleet_gpu = sum(f.monthly_steady_usd for f in fleet if f.category == "gpu_compute")
    fleet_non_gpu = sum(f.monthly_steady_usd for f in fleet if f.category != "gpu_compute")

    wl_gpu = sum(w.direct_gpu_alloc_usd for w in workloads)
    wl_infra = sum(w.direct_infra_alloc_usd for w in workloads)

    assert math.isclose(fleet_gpu, wl_gpu, abs_tol=1e-6)
    assert math.isclose(fleet_non_gpu, wl_infra, abs_tol=1e-6)
    assert math.isclose(fleet_gpu, 6_205.00, abs_tol=1e-6)
    assert math.isclose(fleet_non_gpu, 3_350.00, abs_tol=1e-6)


def test_decimal_gb_vs_binary_gib_vram_accuracy() -> None:
    """Fleet GPU specs must distinguish decimal GB from binary GiB cleanly."""
    fleet = {f.component_id: f for f in default_ref_arch_20_fleet()}
    h100 = fleet["gpu-pool-a-h100"]
    l40s = fleet["gpu-pool-b-l40s-vision"]

    assert h100.unit_vram_gb == 80.0
    assert math.isclose(h100.unit_vram_gib, (80.0 * BYTES_PER_GB) / BYTES_PER_GIB, abs_tol=0.01)
    assert math.isclose(h100.unit_vram_gib, 74.51, abs_tol=0.01)

    assert l40s.unit_vram_gb == 48.0
    assert math.isclose(l40s.unit_vram_gib, 44.70, abs_tol=0.01)


def test_non_recurring_migration_and_failed_experiments_accounting() -> None:
    """Honest P&L must book both USD 80,200 planned migration and USD 31,600 failed experiments."""
    events = default_non_recurring_events()
    mig = sum(e.amount_usd for e in events if e.category == "migration_setup")
    fail = sum(e.amount_usd for e in events if e.category == "failed_experiment")
    assert math.isclose(mig, 80_200.00, abs_tol=1e-6)
    assert math.isclose(fail, 31_600.00, abs_tol=1e-6)
    assert len([e for e in events if e.category == "failed_experiment"]) == 4

    pnl = reconcile_twelve_month_pnl()
    nr = pnl["non_recurring_year1"]
    assert math.isclose(nr["total_non_recurring_usd"], 111_800.00, abs_tol=1e-6)
    assert math.isclose(nr["monthly_amortisation_36m_usd"], 111_800.00 / AMORTISATION_MONTHS, abs_tol=0.01)


def test_flat_steady_state_full_cost_math() -> None:
    """Verify exact flat-volume steady-state run rate including 4.5 FTEs and retained APIs."""
    pnl = reconcile_twelve_month_pnl()
    flat = pnl["flat_steady_state"]

    assert flat["platform_fte_count"] == STEADY_STATE_FTES
    assert math.isclose(flat["platform_fte_usd"], 4.5 * FTE_FULLY_LOADED_MONTHLY_USD, abs_tol=1e-6)
    expected_cash = (
        flat["total_infra_usd"]
        + flat["platform_fte_usd"]
        + flat["retained_commercial_api_usd"]
        + flat["serverless_burst_usd"]
        + flat["standby_insurance_usd"]
    )
    assert math.isclose(flat["cash_run_rate_monthly_usd"], expected_cash, abs_tol=0.02)
    assert math.isclose(
        flat["net_monthly_savings_cash_usd"],
        flat["counterfactual_8_workloads_usd"] - flat["cash_run_rate_monthly_usd"],
        abs_tol=0.02,
    )
    # Must reflect honest ~40-48% net reduction, NOT mythical 80% vendor claims
    assert 40.0 < flat["true_net_reduction_cash_pct"] < 50.0


def test_retained_commercial_workloads_are_explicitly_honest() -> None:
    """contract_review and executive_research must remain 100% on commercial APIs with negative/zero direct API savings."""
    pnl = reconcile_twelve_month_pnl()
    by_name = {w["name"]: w for w in pnl["workload_reconciliation"]}

    assert by_name["contract_review"]["disposition"] == "RETAINED_COMMERCIAL_API"
    assert by_name["executive_research"]["disposition"] == "RETAINED_COMMERCIAL_API"
    assert by_name["contract_review"]["steady_gpu_usd"] == 0.0
    assert by_name["executive_research"]["steady_gpu_usd"] == 0.0
    # Because of standby insurance + gateway + FTE governance share, fully-loaded savings on retained workloads are negative
    assert by_name["contract_review"]["steady_net_savings_fully_loaded_usd"] < 0
    assert by_name["executive_research"]["steady_net_savings_fully_loaded_usd"] < 0


def test_twelve_month_ledger_internal_consistency() -> None:
    """Every monthly row in Year 1 must balance exactly and accumulate cleanly."""
    pnl = reconcile_twelve_month_pnl()
    rows = pnl["year1_monthly"]
    assert len(rows) == 12

    running_cum = 0.0
    for r in rows:
        expected_rec = (
            r["gpu_usd"]
            + r["networking_gateway_usd"]
            + r["storage_audit_usd"]
            + r["local_m5_amort_usd"]
            + r["platform_fte_usd"]
            + r["retained_api_usd"]
            + r["serverless_burst_usd"]
            + r["standby_insurance_usd"]
        )
        assert math.isclose(r["recurring_spend_usd"], expected_rec, abs_tol=0.05)
        expected_cash = expected_rec + r["migration_setup_usd"] + r["failed_experiments_usd"]
        assert math.isclose(r["total_cash_spend_usd"], expected_cash, abs_tol=0.05)
        expected_net = r["counterfactual_api_usd"] - expected_cash
        assert math.isclose(r["net_cash_savings_usd"], expected_net, abs_tol=0.05)
        running_cum += r["net_cash_savings_usd"]
        assert math.isclose(r["cumulative_cash_usd"] if "cumulative_cash_usd" in r else r["cumulative_net_cash_usd"], running_cum, abs_tol=0.10)

    # Months 1-3 are net cash-negative during migration ramp; Month 12 is strongly cash-positive
    assert rows[0]["net_cash_savings_usd"] < 0
    assert rows[1]["net_cash_savings_usd"] < 0
    assert rows[11]["net_cash_savings_usd"] > 30_000.0
    # Cumulative Year-1 net cash finishes positive (recovers all USD 111,800 one-time outlays inside Year 1)
    assert pnl["year1_totals"]["net_cash_savings_usd"] > 0


def test_all_twelve_frameworks_audited() -> None:
    """All 12 canonical handbook decision frameworks must be present and numbered 1..12."""
    rows = audit_twelve_frameworks()
    assert [r.framework_number for r in rows] == list(range(1, 13))
    assert all("PASS" in r.audit_status for r in rows)


def test_npv_irr_payback_exact_textbook_identities() -> None:
    """Verify NPV, IRR, and payback functions on an analytical closed-form cash-flow stream."""
    # Invest USD 100 at month 1, receive USD 112 at month 13 (exact 12% effective annual IRR!)
    cfs = [-100.0] + [0.0] * 11 + [112.0]
    npv_at_12 = compute_npv(cfs, annual_wacc=0.12)
    assert math.isclose(npv_at_12, 0.0, abs_tol=1e-6)

    irr = compute_irr(cfs)
    assert irr is not None
    assert math.isclose(irr, 0.12, abs_tol=1e-5)

    mirr = compute_mirr(cfs, finance_rate=0.12, reinvest_rate=0.12)
    assert mirr is not None
    # Note: -100 at m=1 discounted 1 mo, +112 at m=13 is 12 months later -> MIRR over 13-month horizon matches exact formula
    assert 0.10 < mirr < 0.13

    # Simple linear payback: -100 in M1, +40 in M2, +40 in M3, +40 in M4 -> crosses 0 halfway through M4 = 3.50 months
    pb = compute_payback_months([-100.0, 40.0, 40.0, 40.0])
    assert pb == 3.50
    disc_pb = compute_discounted_payback_months([-100.0, 40.0, 40.0, 40.0], annual_wacc=0.12)
    assert disc_pb is not None and disc_pb > pb


def test_irr_and_payback_edge_cases() -> None:
    """All-positive or all-negative streams must return None for IRR; never-recovering returns None for payback."""
    assert compute_irr([100.0, 100.0, 100.0]) is None
    assert compute_irr([-100.0, -50.0, -25.0]) is None
    assert compute_irr([]) is None
    assert compute_payback_months([-100.0, 10.0, 10.0]) is None


def test_monthly_discount_rate_rejects_invalid_wacc() -> None:
    """WACC <= -1.0 must raise ValueError."""
    with pytest.raises(ValueError):
        monthly_discount_rate(-1.0)
    with pytest.raises(ValueError):
        monthly_discount_rate(-1.5)


def test_scenario_rejects_invalid_api_price_cut() -> None:
    """API price cut outside [0, 1) must raise ValueError."""
    with pytest.raises(ValueError):
        build_36_month_cashflows(ValuationScenario("bad", 1.0, 13, 0.15))
    with pytest.raises(ValueError):
        build_36_month_cashflows(ValuationScenario("bad_neg", -0.1, 13, 0.15))


def test_base_case_and_40pct_api_price_cut_stress_pass() -> None:
    """Both Base Case and CFO's 40% API price-cut scenario must remain solidly NPV-positive."""
    stress = run_price_cut_stress_grid(annual_wacc=DEFAULT_ANNUAL_WACC)
    base = stress["key_scenarios"]["base_case"]
    cut40 = stress["key_scenarios"]["cfo_40pct_cut"]
    flat40 = stress["key_scenarios"]["flat_40pct"]

    assert base["simple_payback_months"] is not None and base["simple_payback_months"] < 12.0
    assert base["npv_3yr_usd"] > 600_000.0
    assert base["irr_annual_pct"] is not None and base["irr_annual_pct"] > 100.0

    # Under 40% commercial API price cut at M13, Year-2 monthly savings and 3-yr NPV stay strictly positive
    assert cut40["year2_avg_monthly_savings_usd"] > 10_000.0
    assert cut40["npv_3yr_usd"] > 250_000.0
    assert flat40["year2_avg_monthly_savings_usd"] > 9_000.0
    assert flat40["npv_3yr_usd"] > 150_000.0


def test_monotonicity_of_api_price_cut_sensitivity_matrix() -> None:
    """Higher API price cuts must monotonically reduce 3-year NPV at any fixed growth rate."""
    stress = run_price_cut_stress_grid()
    matrix = stress["sensitivity_matrix"]
    for growth in (0, 15, 30):
        subset = [r for r in matrix if r["annual_volume_growth_pct"] == growth]
        subset.sort(key=lambda r: r["api_price_cut_pct"])
        npvs = [r["npv_3yr_usd"] for r in subset]
        assert all(npvs[i] > npvs[i + 1] for i in range(len(npvs) - 1))


def test_breakeven_api_price_cut_verification() -> None:
    """At the computed break-even API price cut, Year-2 average monthly savings must be ~USD 0."""
    be_flat = compute_breakeven_api_price_cut(annual_volume_growth_pct=0.0, target="year2_monthly_savings")
    assert 0.50 < be_flat < 0.65

    probe = build_36_month_cashflows(
        ValuationScenario(
            name="verify_be",
            api_price_cut_pct=be_flat,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.0,
            fte_annual_inflation_pct=0.0,
            gpu_renewal_delta_pct=0.0,
        )
    )
    assert abs(probe["year2_avg_monthly_savings_usd"]) < 25.0


def test_hybrid_architecture_dominates_dogmatic_100pct_self_hosting() -> None:
    """Ref Arch 20 hybrid must beat dogmatic 100% self-hosting both at base rates and under 40% API cuts."""
    cmp = compare_hybrid_vs_dogmatic_100pct_self_host()
    assert cmp["hybrid_advantage_monthly_ex_risk_usd"] > 15_000.0
    assert cmp["at_40pct_api_price_cut"]["hybrid_net_savings_usd"] > 9_000.0
    # Under a 40% API price cut, dogmatic 100% self-hosting goes deeply negative!
    assert cmp["at_40pct_api_price_cut"]["dogmatic_net_savings_usd"] < 0.0


def test_board_governance_passes_default_and_catches_failures() -> None:
    """Default Saffron Ledger state passes all 7 gates; injected egress leak or slow EU exit triggers HOLD."""
    pnl = reconcile_twelve_month_pnl()
    stress = run_price_cut_stress_grid()

    ok = evaluate_year2_board_gates(pnl, stress)
    assert ok["verdict"] == "APPROVE_YEAR2_RENEWAL_AND_CONDITIONAL_EXPANSION"
    assert ok["gates_passed"] == 7

    failed_egress = evaluate_year2_board_gates(pnl, stress, egress_leak_count=1)
    assert failed_egress["verdict"] == "HOLD_FOR_REMEDIATION"
    assert failed_egress["gates_passed"] == 6

    failed_eu = evaluate_year2_board_gates(pnl, stress, eu_exit_days_observed=35.0)
    assert failed_eu["verdict"] == "HOLD_FOR_REMEDIATION"

    failed_quality = evaluate_year2_board_gates(pnl, stress, golden_set_regressions=2)
    assert failed_quality["verdict"] == "HOLD_FOR_REMEDIATION"


def test_cfo_board_memo_contains_key_sections_and_fx() -> None:
    """Generated CFO Board Memo must contain USD/INR figures, governance verdict, and Year-2 guardrails."""
    memo = generate_cfo_board_memo()
    md = memo["memo_markdown"]
    assert "APPROVE_YEAR2_RENEWAL_AND_CONDITIONAL_EXPANSION" in md
    assert "68,376.50" in md
    assert "INR 90/USD" in md
    assert len(memo["decisions"]["do_approve"]) == 4
    assert len(memo["decisions"]["do_not_approve"]) == 3
    assert len(memo["decisions"]["conditional_triggers"]) == 3
    assert memo["year2_budget_envelope"]["total_envelope_usd"] > memo["year2_budget_envelope"]["recurring_annual_usd"]


def test_cross_case_reconciliation_nilgiri_and_aldermoor() -> None:
    """Nilgiri Labs and Aldermoor Health Data GmbH cross-case numbers must satisfy case-ledger bounds."""
    cc = cross_case_reconciliation()
    nil = cc["nilgiri_labs"]
    ald = cc["aldermoor_health"]

    assert nil["oct_2026_api_usd"] == 1_900.0
    assert nil["monthly_savings_usd"] > 900.0
    assert nil["counterfactual_dedicated_k8s_monthly_usd"] > 10_000.0
    assert ald["commercial_api_allowed"] is False
    assert 0.04 < ald["cost_per_clinical_record_usd"] < 0.10


def test_inr_conversion_helpers() -> None:
    """Verify lakh and crore conversions at INR 90/USD."""
    assert usd_to_inr_lakh(10_000.0, INR_PER_USD) == 9.0
    assert usd_to_inr_crore(1_000_000.0, INR_PER_USD) == 9.0


def test_lab_r_cli_end_to_end_and_summary_schema(tmp_path: Path) -> None:
    """Running labs/ch111/run_ch111.py must exit 0 and write a valid deterministic summary.json."""
    out_file = tmp_path / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch111" / "run_ch111.py"), "--output", str(out_file)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_file.exists()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["unit"] == 111
    assert data["consolidated_chapter"] == "25.8"
    assert data["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert set(data.keys()) >= {
        "pnl_reconciliation",
        "valuation_and_stress",
        "cfo_board_memo",
        "cross_case_reconciliation",
    }
    assert len(data["pnl_reconciliation"]["year1_monthly"]) == 12
    assert len(data["pnl_reconciliation"]["workload_reconciliation"]) == 8
    assert data["cfo_board_memo"]["governance"]["gates_passed"] == 7
