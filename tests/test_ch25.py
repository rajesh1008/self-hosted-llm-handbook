"""Pytest suite for Unit 25 / Framework 11 (shlh.tokencost & Lab Q).

Covers:
  - Capital recovery & depreciation mathematical identities (0% APR vs non-zero APR)
  - Power + PUE idle/active decomposition
  - Exact 1/U fixed-cost scaling theorem and hidden-cost multiplier
  - Equivalent input/output decomposition preserving weighted average
  - API cost breakdown (cached-input discount, 5:1 output:input ratio, reasoning billed as output)
  - Closed-form break-even utilisation solver verification against direct evaluation
  - Equal-quality comparator (fertility k_fert, frontier escalation, error-cost delta)
  - Sensitivity tornado sorting and bounds
  - Running-case invariants (Saffron Ledger 1x/5x/batched, Nilgiri Labs, Aldermoor Health Data)
  - Input validation / failure cases
  - End-to-end Lab Q runner and summary.json schema invariants
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.tokencost import (
    HOURS_PER_MONTH,
    ApiPricingTier,
    ComputeSpec,
    CurrencyConfig,
    FacilitySpec,
    LabourAndOpsSpec,
    OverheadSpec,
    WorkloadProfile,
    aldermoor_compliance_floor,
    api_cost_breakdown,
    baseline_h100_specs,
    capital_recovery_monthly,
    compute_honest_token_cost,
    effective_power_kw,
    equal_quality_comparison,
    nilgiri_cash_constrained_analysis,
    run_tornado_analysis,
    saffron_cfo_scrutiny,
    saffron_overnight_batch_invoice,
    solve_breakeven_monthly_mtok,
    solve_breakeven_utilisation,
    useful_token_yield,
    utilisation_sweep,
)
from shlh.tokencost.sensitivity import FRONTIER_API, MID_API, SERVERLESS_OPEN_API


# ---------------------------------------------------------------------------
# 1. Core TCO mathematics & identities
# ---------------------------------------------------------------------------


def test_capital_recovery_zero_apr_equals_straight_line() -> None:
    """At 0% APR, capital recovery must reduce exactly to straight-line depreciation."""
    monthly = capital_recovery_monthly(
        capex_usd=36_000.0, months=36, apr=0.0, residual_fraction=0.10
    )
    assert math.isclose(monthly, 900.0, rel_tol=1e-12)


def test_capital_recovery_positive_apr_matches_present_value_identity() -> None:
    """PV of N monthly payments + PV of residual must equal initial CapEx."""
    capex = 35_000.0
    months = 36
    apr = 0.10
    res_frac = 0.15
    m = capital_recovery_monthly(capex, months, apr, res_frac)
    r = apr / 12.0
    pv_payments = sum(m / ((1.0 + r) ** t) for t in range(1, months + 1))
    pv_residual = (capex * res_frac) / ((1.0 + r) ** months)
    assert math.isclose(pv_payments + pv_residual, capex, rel_tol=1e-10)
    # Must exceed straight-line depreciation due to time value of money
    straight = (capex * (1.0 - res_frac)) / months
    assert m > straight


def test_effective_power_kw_idle_and_full_load() -> None:
    """Power curve must equal f_idle * base at U=0 and 1.0 * base at U=1."""
    f0, v0 = effective_power_kw(1.35, 8, utilisation=0.0, idle_power_fraction=0.30, pue=1.35)
    f1, v1 = effective_power_kw(1.35, 8, utilisation=1.0, idle_power_fraction=0.30, pue=1.35)
    base = 1.35 * 8 * 1.35
    assert math.isclose(f0, 0.30 * base, rel_tol=1e-12)
    assert v0 == 0.0
    assert math.isclose(f1 + v1, base, rel_tol=1e-12)


def test_inverse_utilisation_scaling_exact_for_cloud_rental() -> None:
    """For rentals (zero dynamic power delta), c_honest(U1)/c_honest(U2) == U2/U1 exactly."""
    specs = baseline_h100_specs()
    comp, fac, lab, ov = specs["reserved_1yr"]
    r15 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=0.15))
    r40 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=0.40))
    r75 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=0.75))

    assert math.isclose(r15.honest_usd_per_mtok / r75.honest_usd_per_mtok, 0.75 / 0.15, rel_tol=1e-12)
    assert math.isclose(r40.honest_usd_per_mtok / r75.honest_usd_per_mtok, 0.75 / 0.40, rel_tol=1e-12)
    assert math.isclose(r15.total_monthly_usd, r75.total_monthly_usd, rel_tol=1e-12)


def test_inverse_utilisation_scaling_with_dynamic_power_for_owned_gpu() -> None:
    """For owned GPUs, c_honest(U) = c_fixed_at_100 / U + c_var_per_mtok exactly."""
    specs = baseline_h100_specs()
    comp, fac, lab, ov = specs["owned"]
    r15 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=0.15))
    r75 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=0.75))
    r100 = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=1.00))

    # Dynamic power per useful Mtok is constant across utilisation
    c_var_15 = r15.breakdown.power_cooling_variable_usd / r15.useful_mtok_month
    c_var_75 = r75.breakdown.power_cooling_variable_usd / r75.useful_mtok_month
    assert math.isclose(c_var_15, c_var_75, rel_tol=1e-12)

    # Subtracting c_var yields exact 1/U scaling
    ratio_fixed = (r15.honest_usd_per_mtok - c_var_15) / (r75.honest_usd_per_mtok - c_var_75)
    assert math.isclose(ratio_fixed, 5.0, rel_tol=1e-12)
    # Fixed monthly cost dominates (>96% of total even at 75% U)
    assert r75.breakdown.fixed_monthly_usd / r75.total_monthly_usd > 0.96
    assert r100.honest_usd_per_mtok < r75.honest_usd_per_mtok < r15.honest_usd_per_mtok


def test_equivalent_input_output_decomposition_preserves_blended_cost() -> None:
    """Weighted average of equiv_input and equiv_output must equal honest_usd_per_mtok."""
    specs = baseline_h100_specs()
    comp, fac, lab, ov = specs["owned"]
    res = compute_honest_token_cost(comp, fac, lab, ov)
    s_out = ov.output_token_share
    reconstructed = (1.0 - s_out) * res.equiv_input_usd_per_mtok + s_out * res.equiv_output_usd_per_mtok
    assert math.isclose(reconstructed, res.honest_usd_per_mtok, rel_tol=1e-12)
    assert math.isclose(
        res.equiv_output_usd_per_mtok / res.equiv_input_usd_per_mtok,
        ov.decode_to_prefill_cost_ratio,
        rel_tol=1e-12,
    )


def test_useful_token_yield_and_currency_conversion() -> None:
    """Overhead multiplier Omega and Rs 90/USD conversions must be exact."""
    ov = OverheadSpec(
        utilisation=0.50,
        retry_fraction=0.06,
        guardrail_fraction=0.03,
        eval_replay_fraction=0.04,
        failed_abandoned_fraction=0.02,
    )
    omega, eta = useful_token_yield(ov)
    assert math.isclose(omega, 1.15, rel_tol=1e-12)
    assert math.isclose(eta, 1.0 / 1.15, rel_tol=1e-12)

    cur = CurrencyConfig(inr_per_usd=90.0)
    assert math.isclose(cur.usd_to_inr(10.0), 900.0, rel_tol=1e-12)
    assert math.isclose(cur.usd_to_inr_lakh(2000.0), 1.8, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. API comparator, break-even solver & equal-quality evaluation
# ---------------------------------------------------------------------------


def test_api_cost_breakdown_reasoning_billed_as_output_and_caching() -> None:
    """Verify reasoning tokens bill at output price and cached prefix lowers input spend."""
    wf = WorkloadProfile(
        name="triage_test",
        monthly_requests=400_000,
        mean_input_tokens=1100.0,
        cached_prefix_tokens=500.0,
        cache_hit_rate=0.60,
        mean_output_tokens=30.0,
        mean_reasoning_tokens=650.0,
        retry_rate=0.0,
    )
    bd = api_cost_breakdown(MID_API, wf)
    # Expected cached input: 400k * 300 = 120 Mtok @ $0.10 = $12.00
    # Expected uncached input: 400k * 800 = 320 Mtok @ $2.00 = $640.00
    # Expected output+reasoning: 400k * 680 = 272 Mtok @ $10.00 = $2,720.00
    assert math.isclose(bd.cached_input_usd, 12.0, rel_tol=1e-12)
    assert math.isclose(bd.uncached_input_usd, 640.0, rel_tol=1e-12)
    assert math.isclose(bd.output_usd, 2720.0, rel_tol=1e-12)
    assert math.isclose(bd.total_monthly_usd, 3372.0, rel_tol=1e-12)
    assert bd.cache_savings_usd > 0.0
    assert math.isclose(MID_API.output_to_input_ratio, 5.0, rel_tol=1e-12)


def test_batch_api_discount_reduces_token_bill_by_exact_fraction() -> None:
    """50% batch discount must halve token charges (guardrail unaffected)."""
    wf = WorkloadProfile(
        name="batch_test",
        monthly_requests=100_000,
        mean_input_tokens=2000.0,
        cached_prefix_tokens=500.0,
        cache_hit_rate=0.50,
        mean_output_tokens=200.0,
    )
    sync_bd = api_cost_breakdown(MID_API, wf)
    batch_tier = replace(MID_API, batch_discount_fraction=0.50)
    batch_bd = api_cost_breakdown(batch_tier, wf)
    assert math.isclose(batch_bd.total_monthly_usd, 0.5 * sync_bd.total_monthly_usd, rel_tol=1e-12)


def test_breakeven_utilisation_solver_matches_direct_evaluation() -> None:
    """Evaluating c_honest at U* must equal target_api_usd_per_mtok to machine precision."""
    specs = baseline_h100_specs()
    target = 2.8094  # mid-tier cached API benchmark
    for mode_key in ("owned", "reserved_3yr", "reserved_1yr", "on_demand", "spot"):
        comp, fac, lab, ov = specs[mode_key]
        be = solve_breakeven_utilisation(comp, fac, lab, ov, target)
        assert be.feasible_under_100pct is True
        assert be.breakeven_utilisation is not None
        assert 0.0 < be.breakeven_utilisation < 1.0
        check = compute_honest_token_cost(
            comp, fac, lab, replace(ov, utilisation=be.breakeven_utilisation)
        )
        assert math.isclose(check.honest_usd_per_mtok, target, rel_tol=1e-9)


def test_breakeven_infeasible_against_cheap_serverless_open_weight() -> None:
    """At 800 tok/s, a 1x H100 cannot beat $0.197/Mtok serverless even at 100% utilisation."""
    specs = baseline_h100_specs(sustained_tok_per_sec=800.0)
    comp, fac, lab, ov = specs["owned"]
    be = solve_breakeven_utilisation(comp, fac, lab, ov, target_api_usd_per_mtok=0.1972)
    assert be.feasible_under_100pct is False
    assert be.breakeven_utilisation is None
    assert be.cost_at_100pct_usd_per_mtok > 0.1972


def test_solve_breakeven_monthly_mtok_helper() -> None:
    """Break-even monthly volume M* = Fixed / (c_api - c_var) or None if spread <= 0."""
    m_star = solve_breakeven_monthly_mtok(2500.0, 0.05, 2.55)
    assert m_star is not None
    assert math.isclose(m_star, 1000.0, rel_tol=1e-12)
    assert solve_breakeven_monthly_mtok(2500.0, 3.00, 2.55) is None


def test_utilisation_sweep_monotonicity() -> None:
    """Honest cost per Mtok must decrease strictly monotonically as U increases."""
    specs = baseline_h100_specs()
    comp, fac, lab, ov = specs["owned"]
    pts = utilisation_sweep(comp, fac, lab, ov, [0.15, 0.40, 0.75], reference_api_usd_per_mtok=2.81)
    assert len(pts) == 3
    assert pts[0].honest_usd_per_mtok > pts[1].honest_usd_per_mtok > pts[2].honest_usd_per_mtok
    # At 15% U owned exceeds mid-tier API; at 75% U owned beats mid-tier API
    assert pts[0].ratio_vs_api > 3.0
    assert pts[2].ratio_vs_api < 0.75


def test_equal_quality_comparison_penalties() -> None:
    """Higher fertility, escalation, and error delta must strictly raise equal-quality cost."""
    specs = baseline_h100_specs(utilisation=0.40)
    res = compute_honest_token_cost(*specs["owned"])

    wf_clean = WorkloadProfile(
        name="clean",
        monthly_requests=100_000,
        mean_input_tokens=1700.0,
        cached_prefix_tokens=600.0,
        cache_hit_rate=0.40,
        mean_output_tokens=300.0,
        tokenizer_fertility_ratio=1.0,
        escalation_rate_to_api=0.0,
        error_rate_delta=0.0,
        cost_per_error_usd=0.0,
    )
    wf_taxed = replace(
        wf_clean,
        name="taxed",
        tokenizer_fertility_ratio=1.20,
        escalation_rate_to_api=0.15,
        error_rate_delta=0.002,
        cost_per_error_usd=5.0,
    )
    eq_clean = equal_quality_comparison(res, FRONTIER_API, wf_clean)
    eq_taxed = equal_quality_comparison(res, FRONTIER_API, wf_taxed)
    assert math.isclose(
        eq_clean["equal_quality_self_host_usd_per_mtok"], res.honest_usd_per_mtok, rel_tol=1e-12
    )
    assert eq_taxed["equal_quality_self_host_usd_per_mtok"] > eq_clean["equal_quality_self_host_usd_per_mtok"]
    assert eq_taxed["error_penalty_usd_per_mtok"] > 0.0


def test_low_utilisation_standalone_owned_exceeds_frontier_api() -> None:
    """A standalone 1-GPU owned workload with 1.0 FTE at 15% U costs more than cached Frontier API."""
    specs = baseline_h100_specs(sustained_tok_per_sec=800.0, utilisation=0.15)
    comp, fac, _, ov = specs["owned"]
    lab_1fte = LabourAndOpsSpec(fte_count=1.0, fte_monthly_loaded_usd=2829.0, on_call_allowance_monthly_usd=200.0)
    res = compute_honest_token_cost(comp, fac, lab_1fte, ov)
    wf = WorkloadProfile(
        name="ref",
        monthly_requests=500_000,
        mean_input_tokens=1700.0,
        cached_prefix_tokens=1700.0,
        cache_hit_rate=0.40,
        mean_output_tokens=300.0,
        retry_rate=0.06,
        eval_replay_fraction=0.04,
    )
    frontier_bd = api_cost_breakdown(FRONTIER_API, wf)
    assert res.honest_usd_per_mtok > frontier_bd.blended_usd_per_useful_mtok


# ---------------------------------------------------------------------------
# 3. Sensitivity tornado & running-case invariants
# ---------------------------------------------------------------------------


def test_tornado_sorted_descending_and_utilisation_is_top_driver() -> None:
    """Utilisation must rank #1 in sensitivity swing and bars must be sorted descending."""
    specs = baseline_h100_specs()
    bars = run_tornado_analysis(*specs["owned"])
    assert len(bars) >= 6
    swings = [b.swing_usd_per_mtok for b in bars]
    assert swings == sorted(swings, reverse=True)
    assert "utilisation" in bars[0].factor.lower()
    # Power/PUE should be much smaller than utilisation
    power_bar = next(b for b in bars if "power" in b.factor.lower())
    assert bars[0].swing_usd_per_mtok > 10.0 * power_bar.swing_usd_per_mtok


def test_saffron_cfo_scrutiny_invariants() -> None:
    """Verify Saffron Ledger 1x recommendations: serverless for triage/invoice, API for contract_review."""
    rows = {r.workload: r for r in saffron_cfo_scrutiny(volume_multiplier=1.0)}
    assert set(rows.keys()) == {"invoice_extraction", "tax_notice_triage", "contract_review"}
    assert rows["tax_notice_triage"].recommended_mode == "serverless_open"
    assert rows["invoice_extraction"].recommended_mode == "serverless_open"
    # Against commercial mid-tier API alone, owned GPU already beats commercial API on invoice_extraction
    assert rows["invoice_extraction"].owned_monthly_usd < rows["invoice_extraction"].api_monthly_usd
    # Contract review: serverless blocked by EU residency; frontier API decisively beats self-hosted
    assert rows["contract_review"].serverless_monthly_usd is None
    assert rows["contract_review"].recommended_mode == "api"
    assert rows["contract_review"].api_monthly_usd < rows["contract_review"].owned_monthly_usd


def test_saffron_overnight_batch_invoice_beats_sync_and_batch_api() -> None:
    """Overnight batching pushes 1-GPU utilisation >65% and undercuts even 50%-off commercial Batch API."""
    batched = saffron_overnight_batch_invoice()
    assert batched["batched_gpu_count"] == 1
    assert 0.60 < batched["batched_utilisation"] < 0.75
    assert batched["owned_batched_monthly_usd"] < batched["commercial_batch_api_monthly_usd"]
    assert batched["owned_batched_monthly_usd"] < batched["commercial_sync_api_monthly_usd"]
    assert batched["savings_owned_vs_sync_api_pct"] > 55.0


def test_nilgiri_and_aldermoor_case_invariants() -> None:
    """Nilgiri hybrid box pays back < 6 months; Aldermoor mature scaling cuts per-record cost > 2x."""
    nilgiri = nilgiri_cash_constrained_analysis()
    assert nilgiri["hybrid_monthly_usd"] < nilgiri["current_api_monthly_usd"]
    assert 3.0 < nilgiri["capex_payback_months"] < 6.0
    assert nilgiri["cloud_h100_monthly_usd"] > 2.0 * nilgiri["current_api_monthly_usd"]

    aldermoor = aldermoor_compliance_floor()
    assert aldermoor["mature_usd_per_record"] < aldermoor["pilot_usd_per_record"] * 0.45
    assert aldermoor["labour_share_of_pilot_pct"] > 45.0
    assert aldermoor["power_share_of_pilot_pct"] < 10.0


# ---------------------------------------------------------------------------
# 4. Input validation / failure cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_fn",
    [
        lambda: CurrencyConfig(inr_per_usd=0.0),
        lambda: ComputeSpec("x", "owned_capex", gpu_count=0, sustained_tok_per_sec_per_gpu=500, capex_per_gpu_usd=1000),
        lambda: ComputeSpec("x", "owned_capex", gpu_count=1, sustained_tok_per_sec_per_gpu=500, capex_per_gpu_usd=0),
        lambda: ComputeSpec("x", "on_demand", gpu_count=1, sustained_tok_per_sec_per_gpu=500, hourly_rate_per_gpu_usd=0),
        lambda: FacilitySpec(pue=0.95),
        lambda: OverheadSpec(utilisation=0.0),
        lambda: OverheadSpec(utilisation=1.05),
        lambda: ApiPricingTier("bad", 1.0, 0.1, 5.0, batch_discount_fraction=1.0),
        lambda: WorkloadProfile("bad", 100, 1000, cached_prefix_tokens=1200, cache_hit_rate=0.5, mean_output_tokens=100),
        lambda: capital_recovery_monthly(10000, months=0),
    ],
)
def test_invalid_inputs_raise_value_error(bad_fn) -> None:
    """Every invalid boundary condition must fail loudly with ValueError."""
    with pytest.raises(ValueError):
        bad_fn()


# ---------------------------------------------------------------------------
# 5. End-to-end Lab Q CLI execution & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_q_cli_runs_and_writes_valid_summary_json() -> None:
    """Running labs/ch25/run_ch25.py must exit 0 and write complete deterministic JSON."""
    code_root = Path(__file__).resolve().parents[1]
    lab_script = code_root / "labs" / "ch25" / "run_ch25.py"
    summary_path = code_root / "runs" / "ch25" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab Q failed: {proc.stderr}"
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 25
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["currency"]["inr_per_usd"] == 90.0

    # Verify mandatory 15%, 40%, 75% keys for owned, reserved_1yr, on_demand
    for mode in ("owned", "reserved_3yr", "reserved_1yr", "on_demand", "spot"):
        for pct in ("15pct", "40pct", "75pct"):
            entry = data["matrix_15_40_75"][mode][pct]
            assert entry["honest_usd_per_mtok"] > 0
            assert entry["hidden_cost_multiplier"] > 1.0
            assert math.isclose(
                entry["honest_inr_per_mtok"],
                entry["honest_usd_per_mtok"] * 90.0,
                abs_tol=0.05,
            )

    assert len(data["tornado_sensitivity"]) == 7
    assert len(data["saffron_ledger_1x"]) == 3
    assert "saffron_invoice_overnight_batch" in data
    assert "nilgiri_labs" in data
    assert "aldermoor_health_data" in data
