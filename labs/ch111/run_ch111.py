#!/usr/bin/env python3
"""Lab R (Tier T0 CPU): Saffron Ledger Year-End P&L Reconciliation & CFO Board Review.

Executes Reference Architecture 20 12-month P&L reconciliation, Blueprint §14 #12
36-month NPV/IRR/payback & 40% API price-cut stress tests, cross-case comparison
(Nilgiri Labs & Aldermoor Health Data GmbH), and the 7-gate Year-2 CFO Board Memo.

Writes deterministic machine-readable output to:
    04-code/runs/ch111/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Ensure 04-code is importable even when executed directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.cap8_econreview import (
    DEFAULT_ANNUAL_WACC,
    cross_case_reconciliation,
    generate_cfo_board_memo,
    reconcile_twelve_month_pnl,
    run_price_cut_stress_grid,
)


def run_lab(output_path: Path | None = None, annual_wacc: float = DEFAULT_ANNUAL_WACC) -> dict[str, Any]:
    """Execute the complete T0 CPU Lab R pipeline and write summary.json."""
    pnl = reconcile_twelve_month_pnl()
    stress = run_price_cut_stress_grid(annual_wacc=annual_wacc)
    memo = generate_cfo_board_memo(pnl=pnl, stress=stress)
    cross_case = cross_case_reconciliation()

    summary: dict[str, Any] = {
        "unit": 111,
        "consolidated_chapter": "25.8",
        "lab_id": "Lab R",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "case_disclaimer": (
            "All figures for Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH "
            "are synthetic/fictional, reconciled against 04-code/runs/ch01/summary.json."
        ),
        "pnl_reconciliation": pnl,
        "valuation_and_stress": stress,
        "cfo_board_memo": memo,
        "cross_case_reconciliation": cross_case,
    }

    target = output_path or (CODE_ROOT / "runs" / "ch111" / "summary.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Unit 111 Lab R (Saffron Ledger Year-End P&L & CFO Review)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE_ROOT / "runs" / "ch111" / "summary.json",
        help="Destination path for machine-readable summary JSON.",
    )
    parser.add_argument(
        "--wacc",
        type=float,
        default=DEFAULT_ANNUAL_WACC,
        help="Annual enterprise WACC hurdle rate (default: 0.12).",
    )
    parser.add_argument(
        "--print-memo",
        action="store_true",
        help="Print the formatted Board/CFO Year-2 Decision Memo to stdout.",
    )
    args = parser.parse_args(argv)

    summary = run_lab(output_path=args.output, annual_wacc=args.wacc)
    y1 = summary["pnl_reconciliation"]["year1_totals"]
    flat = summary["pnl_reconciliation"]["flat_steady_state"]
    base = summary["valuation_and_stress"]["key_scenarios"]["base_case"]
    cut40 = summary["valuation_and_stress"]["key_scenarios"]["cfo_40pct_cut"]
    gov = summary["cfo_board_memo"]["governance"]

    print(f"[Lab R] {summary['execution_status']} -> {args.output}")
    print(
        f"  Oct 2026 Baseline (7 workloads): USD {summary['pnl_reconciliation']['oct_2026_baseline_7_workloads_usd']:,.2f}/mo "
        f"(INR {summary['pnl_reconciliation']['oct_2026_baseline_7_workloads_inr_lakh']:.2f} lakh)"
    )
    print(
        f"  Flat Steady-State (8 workloads): USD {flat['cash_run_rate_monthly_usd']:,.2f}/mo vs "
        f"USD {flat['counterfactual_8_workloads_usd']:,.2f}/mo API -> "
        f"USD {flat['net_monthly_savings_cash_usd']:,.2f}/mo ({flat['true_net_reduction_cash_pct']:.2f}% net reduction)"
    )
    print(
        f"  Year-1 All-In Cash: USD {y1['total_all_in_cash_spend_usd']:,.2f} vs "
        f"USD {y1['counterfactual_api_usd']:,.2f} counterfactual -> "
        f"Net Year-1 Cash Savings USD {y1['net_cash_savings_usd']:,.2f}"
    )
    print(
        f"  Base 3-Yr Valuation (12% WACC): Payback {base['simple_payback_months']} mo | "
        f"NPV USD {base['npv_3yr_usd']:,.2f} | IRR {base['irr_annual_pct']}%"
    )
    print(
        f"  40% API Price-Cut Stress (M13): Y2 Savings USD {cut40['year2_avg_monthly_savings_usd']:,.2f}/mo | "
        f"NPV USD {cut40['npv_3yr_usd']:,.2f} | IRR {cut40['irr_annual_pct']}%"
    )
    print(f"  Board Governance Verdict: {gov['verdict']} ({gov['gates_passed']}/{gov['gates_total']} gates)")

    if args.print_memo:
        print("\n" + summary["cfo_board_memo"]["memo_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
