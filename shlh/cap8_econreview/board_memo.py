"""Board / CFO Year-2 Decision Memo Generator & 7-Gate Governance Engine.

Produces an auditable Board/CFO renewal dossier from the reconciled 12-month P&L
and 36-month NPV/IRR stress tests, enforcing explicit Year-2 capital guardrails.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from shlh.cap8_econreview.pnl_reconciler import (
    INR_PER_USD,
    reconcile_twelve_month_pnl,
    usd_to_inr_crore,
    usd_to_inr_lakh,
)
from shlh.cap8_econreview.valuation_stress import run_price_cut_stress_grid


@dataclass(frozen=True)
class BoardGateResult:
    """Single Year-2 Board/CFO renewal governance gate."""

    gate_id: str
    title: str
    threshold: str
    observed: str
    passed: bool
    note: str


def evaluate_year2_board_gates(
    pnl: dict[str, Any],
    stress: dict[str, Any],
    eu_exit_days_observed: float = 4.0,
    egress_leak_count: int = 0,
    golden_set_regressions: int = 0,
) -> dict[str, Any]:
    """Evaluate all seven CFO & Board renewal gates for Saffron Ledger Year 2."""
    base = stress["key_scenarios"]["base_case"]
    cut40 = stress["key_scenarios"]["cfo_40pct_cut"]
    flat40 = stress["key_scenarios"]["flat_40pct"]
    non_rec = pnl["non_recurring_year1"]
    hybrid_cmp = stress["hybrid_vs_dogmatic_100pct"]

    payback_mo = base["simple_payback_months"]
    gate1 = BoardGateResult(
        gate_id="G1-PAYBACK",
        title="Year-1 Cash Payback Achieved",
        threshold="<= 14.0 months (simple cash payback)",
        observed=f"{payback_mo:.2f} months" if payback_mo is not None else "Never",
        passed=payback_mo is not None and payback_mo <= 14.0,
        note="Recovers all USD 111,800 one-time migration & failed-experiment cash within Year 1.",
    )

    gate2 = BoardGateResult(
        gate_id="G2-NPV-STRESS",
        title="3-Year NPV Positive Under 40% Commercial API Price Cut",
        threshold="NPV > USD 0 at 12% WACC in both Base & 40% API Price-Cut scenarios",
        observed=(
            f"Base NPV USD {base['npv_3yr_usd']:,.0f}; "
            f"40% Cut (+15% growth) NPV USD {cut40['npv_3yr_usd']:,.0f}; "
            f"40% Cut (flat) NPV USD {flat40['npv_3yr_usd']:,.0f}"
        ),
        passed=(base["npv_3yr_usd"] > 0 and cut40["npv_3yr_usd"] > 0 and flat40["npv_3yr_usd"] > 0),
        note="Programme remains value-accretive even if commercial token cards drop 40% on Day 1 of Year 2.",
    )

    gate3 = BoardGateResult(
        gate_id="G3-HONEST-TCO",
        title="Full-Cost Accounting Verified (FTEs + Migration + Failed Experiments)",
        threshold="4.5 FTEs >= USD 14,400/mo AND failed experiments > USD 0 explicitly booked",
        observed=(
            f"4.5 FTEs = USD {pnl['flat_steady_state']['platform_fte_usd']:,.0f}/mo; "
            f"Non-recurring = USD {non_rec['total_non_recurring_usd']:,.0f} "
            f"(incl. USD {non_rec['failed_experiments_usd']:,.0f} failed experiments)"
        ),
        passed=(
            pnl["flat_steady_state"]["platform_fte_usd"] >= 14_400.0
            and non_rec["failed_experiments_usd"] > 0.0
        ),
        note="Eliminates phantom GPU-only savings narratives; CFO-auditable ledger.",
    )

    retained_count = sum(
        1 for w in pnl["workload_reconciliation"] if w["disposition"] == "RETAINED_COMMERCIAL_API"
    )
    gate4 = BoardGateResult(
        gate_id="G4-HYBRID-DISCIPLINE",
        title="Commercial-Retained Boundary Defended",
        threshold="Low-volume / bursty frontier workloads retained on API; hybrid beats 100% self-host",
        observed=(
            f"{retained_count} workloads retained on API (contract_review, executive_research); "
            f"hybrid beats dogmatic 100% self-host by USD {hybrid_cmp['hybrid_advantage_monthly_ex_risk_usd']:,.0f}/mo"
        ),
        passed=(retained_count >= 2 and hybrid_cmp["hybrid_advantage_monthly_ex_risk_usd"] > 0),
        note="Refuses negative-ROI GPU lock-in on sub-10% utilisation and unverifiable g* workloads.",
    )

    gate5 = BoardGateResult(
        gate_id="G5-SOVEREIGNTY-EGRESS",
        title="EU Continuity & Egress Governance Verified",
        threshold="EU exit drill <= 30 working days AND 0 egress leaks",
        observed=f"ADR-0002 EU standby exit = {eu_exit_days_observed:.1f} working days; egress leaks = {egress_leak_count}",
        passed=(eu_exit_days_observed <= 30.0 and egress_leak_count == 0),
        note="Preserves Tomás Ferreira EU client contract renewal and Daniel Okafor zero-egress policy.",
    )

    gate6 = BoardGateResult(
        gate_id="G6-QUALITY-PARITY",
        title="Golden-Set Non-Inferiority Maintained Post-Cutover",
        threshold="0 unmitigated golden-set regressions across migrated workloads",
        observed=f"{golden_set_regressions} unmitigated regressions across 5,500-item golden suite",
        passed=(golden_set_regressions == 0),
        note="AWQ invoice drift (FAIL-02) caught in shadow gate before client impact.",
    )

    be_flat = stress["breakeven_api_price_cuts"]["flat_volume_year2_monthly_zero_pct"]
    gate7 = BoardGateResult(
        gate_id="G7-DOWNSIDE-CUSHION",
        title="Commoditisation Margin of Safety",
        threshold="Flat-volume Year-2 break-even API price cut >= 50%",
        observed=f"{be_flat:.2f}% flat-volume break-even API price cut ({stress['breakeven_api_price_cuts']['base_growth_year2_monthly_zero_pct']:.2f}% with +15% growth)",
        passed=(be_flat >= 50.0),
        note="Provides a >10-percentage-point buffer beyond the CFO's 40% price-cut stress scenario.",
    )

    gates = [gate1, gate2, gate3, gate4, gate5, gate6, gate7]
    passed_count = sum(1 for g in gates if g.passed)
    verdict = "APPROVE_YEAR2_RENEWAL_AND_CONDITIONAL_EXPANSION" if passed_count == len(gates) else "HOLD_FOR_REMEDIATION"

    return {
        "verdict": verdict,
        "gates_passed": passed_count,
        "gates_total": len(gates),
        "gates": [asdict(g) for g in gates],
    }


def generate_cfo_board_memo(
    pnl: dict[str, Any] | None = None,
    stress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the structured Board / CFO Year-2 Decision Memo for Saffron Ledger Services."""
    pnl = pnl or reconcile_twelve_month_pnl()
    stress = stress or run_price_cut_stress_grid()
    gate_eval = evaluate_year2_board_gates(pnl, stress)

    y1 = pnl["year1_totals"]
    flat = pnl["flat_steady_state"]
    y2 = pnl["year2_projected_monthly"]
    base = stress["key_scenarios"]["base_case"]
    cut40 = stress["key_scenarios"]["cfo_40pct_cut"]
    non_rec = pnl["non_recurring_year1"]

    # Year-2 Annual Budget Envelope (Base growth scenario + 10% contingency reserve for conditional capacity)
    y2_annual_recurring_usd = round(y2["cash_run_rate_usd"] * 12.0, 2)
    y2_conditional_capex_reserve_usd = 35_000.00  # Trigger-gated: only unlocked if RAG/vision peak > 88% or M5 Max pilot expands
    y2_total_budget_envelope_usd = round(y2_annual_recurring_usd + y2_conditional_capex_reserve_usd, 2)

    year2_decisions = {
        "do_approve": [
            "Renew 1-year reserved Pune/Mumbai K8s fleet (2x H100 + 4x L40S, USD 6,205/mo) and keep 4.5 FTE platform team stable (no headcount expansion in H1 Year 2).",
            "Maintain the hybrid MacBook Pro M5 developer workflow (72% local / 28% frontier API) and refresh internal MLX/GGUF model locks quarterly.",
            "Continue ADR-0002 EU standby insurance (USD 260/mo) with quarterly 8-GPU-hr drills to uphold the 30-working-day continuity covenant.",
            "Expand Saffron Ask client-portal tier strictly on OSI-licensed self-hosted RAG pool (Leena Kapoor rule) with 6% frontier escalation capped by gateway token budgets.",
        ],
        "do_not_approve": [
            "DO NOT self-host contract_review in Year 2: USD 400/clause error cost and g* = 0.118 pp remain statistically unverifiable on a 300-contract golden set.",
            "DO NOT provision dedicated GPUs for executive_research: PMR 6.5x burstiness makes dedicated frontier hardware ~4x costlier than paying commercial tokens.",
            "DO NOT commit to 3-year locked GPU contracts: 1-year reservations preserve strategic exit optionality if commercial APIs drop >55%.",
        ],
        "conditional_triggers": [
            "GPU Capacity Trigger: unlock 1x H100 + 1x L40S (+USD 2,409/mo) ONLY when rolling 14-day peak utilisation exceeds 88% OR p95 TTFT breaches SLO for 3 consecutive business days.",
            "Commercial API Re-Opener Trigger: if frontier API list prices fall >= 50% below Oct 2026 levels, automatically re-run Framework 11 before renewing Year-3 GPU reservations.",
            "M5 Max Expansion Trigger: expand M5 Max 128 GB laptops beyond the 5-engineer pilot ONLY if local coding absorption rises from 72% to >= 82% on Kavya Menon's telemetry.",
        ],
    }

    memo_markdown = "\n".join(
        [
            "# BOARD & CFO INVESTMENT MEMORANDUM — YEAR-2 AI INFRASTRUCTURE RENEWAL",
            "**Entity:** Saffron Ledger Services (Synthetic Case) | **Date:** November 2027 (FY27 Year-End Review)",
            "**Prepared by:** Meera Iyer (Platform Technical Owner) & Arjun Rao (Head of Engineering)",
            "**Submitted to:** Farah Siddiqui (CFO), Daniel Okafor (CISO), Leena Kapoor (DPO), Board Audit Committee",
            f"**Decision Verdict:** `{gate_eval['verdict']}` ({gate_eval['gates_passed']}/{gate_eval['gates_total']} gates passed)",
            "",
            "## 1. Executive Summary (Honest Full-Cost Reconciliation)",
            f"- **October 2026 Baseline (7 workloads):** USD {pnl['oct_2026_baseline_7_workloads_usd']:,.2f}/mo (INR {pnl['oct_2026_baseline_7_workloads_inr_lakh']:.2f} lakh/mo).",
            f"- **Year-1 Full 8-Workload Counterfactual Commercial API Spend:** USD {y1['counterfactual_api_usd']:,.2f} (INR {y1['counterfactual_api_inr_crore']:.3f} crore).",
            f"- **Year-1 Actual All-In Cash Spend (incl. 4.5 FTE ramp, USD {non_rec['migration_setup_usd']:,.0f} migration, & USD {non_rec['failed_experiments_usd']:,.0f} failed experiments):** USD {y1['total_all_in_cash_spend_usd']:,.2f} (INR {y1['total_all_in_cash_spend_inr_crore']:.3f} crore).",
            f"- **Year-1 Net Cash Savings (after all sunk write-offs):** USD {y1['net_cash_savings_usd']:,.2f} (INR {y1['net_cash_savings_inr_lakh']:.2f} lakh; {y1['year1_cash_reduction_pct']:.1f}% net cash reduction).",
            f"- **Flat-Volume Steady-State Run Rate:** USD {flat['cash_run_rate_monthly_usd']:,.2f}/mo vs USD {flat['counterfactual_8_workloads_usd']:,.2f}/mo counterfactual — **USD {flat['net_monthly_savings_cash_usd']:,.2f}/mo ({flat['true_net_reduction_cash_pct']:.1f}% true net reduction)**.",
            f"- **Year-2 Projected Steady-State Run Rate (+15.4% exit volume):** USD {y2['cash_run_rate_usd']:,.2f}/mo vs USD {y2['counterfactual_api_usd']:,.2f}/mo — **USD {y2['net_monthly_savings_usd']:,.2f}/mo (USD {y2['net_annual_savings_usd']:,.0f}/yr; INR {y2['net_annual_savings_inr_crore']:.3f} crore/yr)**.",
            "",
            "## 2. Capital Efficiency & 40% API Price-Cut Stress Test (12% WACC)",
            f"- **Base Case (+15% Y2-Y3 volume growth, 0% API cut):** Payback **{base['simple_payback_months']:.2f} months** (discounted {base['discounted_payback_months']:.2f} mo), Peak Cash Trough **USD {base['peak_cash_trough_usd']:,.0f}**, 3-Year NPV **USD {base['npv_3yr_usd']:,.0f}** (INR {base['npv_3yr_inr_crore']:.3f} crore), Annualised MIRR **{base['mirr_annual_pct']:.1f}%** (raw IRR {base['irr_annual_pct']:.1f}%).",
            f"- **CFO Mandatory 40% API Price-Cut Stress Test (at M13, +15% growth):** Year-2 monthly net savings **USD {cut40['year2_avg_monthly_savings_usd']:,.0f}/mo**, 3-Year NPV **USD {cut40['npv_3yr_usd']:,.0f}** (INR {cut40['npv_3yr_inr_crore']:.3f} crore), MIRR **{cut40['mirr_annual_pct']:.1f}%** (raw IRR {cut40['irr_annual_pct']:.1f}%).",
            f"- **Flat-Volume Break-Even API Price Cut:** **{stress['breakeven_api_price_cuts']['flat_volume_year2_monthly_zero_pct']:.2f}%** (rises to **{stress['breakeven_api_price_cuts']['base_growth_year2_monthly_zero_pct']:.2f}%** with +15% growth).",
            "",
            "## 3. Year-2 Budget Request & Capital Guardrails",
            f"- **Requested Year-2 Operating Envelope:** USD {y2_annual_recurring_usd:,.2f} (INR {usd_to_inr_crore(y2_annual_recurring_usd):.3f} crore) recurring + USD {y2_conditional_capex_reserve_usd:,.2f} trigger-gated expansion reserve = **USD {y2_total_budget_envelope_usd:,.2f}** (INR {usd_to_inr_lakh(y2_total_budget_envelope_usd):.2f} lakh).",
            f"- **FX Basis:** INR {INR_PER_USD:.0f}/USD planning rate (all figures synthetic/fictional).",
        ]
    )

    return {
        "governance": gate_eval,
        "year2_budget_envelope": {
            "recurring_annual_usd": y2_annual_recurring_usd,
            "recurring_annual_inr_crore": usd_to_inr_crore(y2_annual_recurring_usd),
            "conditional_expansion_reserve_usd": y2_conditional_capex_reserve_usd,
            "total_envelope_usd": y2_total_budget_envelope_usd,
            "total_envelope_inr_crore": usd_to_inr_crore(y2_total_budget_envelope_usd),
        },
        "decisions": year2_decisions,
        "memo_markdown": memo_markdown,
    }
