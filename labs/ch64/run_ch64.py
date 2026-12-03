"""Lab Q / Chapter 64 CPU runner: Full-Lifecycle Economics of Specialisation.

Executes all Unit 64 deterministic CPU financial models, payback calculations,
break-even volume V* solves, three-way archetype comparisons, 24-month DCF/NPV
schedules, tornado sensitivity rankings, 2D economic dominance surfaces, and
running-case portfolios (Saffron Ledger's 7 workloads, Nilgiri Labs, Aldermoor),
writing machine-readable output to ``04-code/runs/ch64/summary.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from shlh.spececon.cases import (
    blueprint_worked_example_8,
    build_saffron_seven_workloads,
    evaluate_aldermoor_cases,
    evaluate_nilgiri_cases,
    evaluate_saffron_portfolio,
)
from shlh.spececon.lifecycle import (
    FX_INR_PER_USD,
    SAFFRON_FTE_MONTHLY_USD,
    ServingOptionSpec,
    compute_refresh_tax,
)
from shlh.spececon.payback import (
    compute_dominance_map,
    evaluate_specialisation_economics,
    run_tornado_sensitivity,
)

REPO_CODE_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_CODE_ROOT / "runs" / "ch64"


def run_lab_q() -> Dict[str, object]:
    """Execute Lab Q end-to-end and return the complete deterministic payload."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Section A: Full 7-workload Saffron Ledger portfolio (base 0% API deflation + 25%/yr deflation stress test)
    saffron_base = evaluate_saffron_portfolio(
        annual_discount_rate=0.12,
        annual_api_deflation_rate=0.0,
    )
    saffron_deflation_25 = evaluate_saffron_portfolio(
        annual_discount_rate=0.12,
        annual_api_deflation_rate=0.25,
    )

    # Section B: Blueprint §14 #8 Mandatory Worked Numerical Example
    bp8 = blueprint_worked_example_8()

    # Section C: Tornado sensitivity for both Phase-1 Go workloads
    cases = {c.workload: c for c in build_saffron_seven_workloads()}
    tornado_by_workload: Dict[str, list] = {}
    for wname in ("invoice_extraction", "tax_notice_triage"):
        c = cases[wname]
        tornado_by_workload[wname] = [
            d.to_dict()
            for d in run_tornado_sensitivity(
                workload=c.workload,
                monthly_volume=c.monthly_volume,
                incumbent_var_usd_per_call=c.incumbent_var_usd_per_call,
                incumbent_retry_rate=c.incumbent_retry_rate,
                incumbent_accuracy=c.incumbent_accuracy,
                specialised_var_usd_per_call=c.specialised_var_usd_per_call,
                specialised_retry_rate=c.specialised_retry_rate,
                specialised_accuracy=c.specialised_accuracy,
                error_cost_usd=c.error_cost_usd,
                lifecycle_spec=c.lifecycle_spec,
            )
        ]

    # Section D: Refresh-cadence tax sweep on invoice_extraction (3, 6, 9, 12, 18 months)
    inv_res = next(r for r in saffron_base["workloads"] if r.workload == "invoice_extraction")
    inv_c0 = inv_res.upfront_breakdown.total_upfront_c0_usd
    refresh_sweep = {
        str(cad): compute_refresh_tax(
            total_upfront_c0_usd=inv_c0,
            refresh_cadence_months=cad,
            refresh_fraction=0.35,
            horizon_months=24,
        )
        for cad in (3, 6, 9, 12, 18)
    }

    # Section E: 2D Economic Dominance Surface (Volume x Refresh Cadence)
    # Parameterised on a canonical structured classification/extraction workload
    # (Saffron invoice_extraction unit parameters).
    inv_c = cases["invoice_extraction"]
    dominance_volumes = [
        5_000,
        15_000,
        30_000,
        60_000,
        100_000,
        150_000,
        250_000,
        400_000,
        600_000,
        1_000_000,
        1_500_000,
    ]
    dominance_cadences = [3, 4, 6, 9, 12, 18]
    dom_cells = compute_dominance_map(
        volumes=dominance_volumes,
        refresh_cadences=dominance_cadences,
        frontier_option=ServingOptionSpec(
            name="Mid/Frontier API",
            archetype="frontier_api",
            variable_inference_usd_per_call=inv_c.incumbent_var_usd_per_call,
            retry_rate=inv_c.incumbent_retry_rate,
            first_pass_accuracy=inv_c.incumbent_accuracy,
        ),
        unadapted_mid_option=ServingOptionSpec(
            name="Unadapted Medium + Prompt/RAG",
            archetype="unadapted_medium",
            variable_inference_usd_per_call=inv_c.unadapted_mid_var_usd_per_call,
            retry_rate=inv_c.unadapted_mid_retry_rate,
            first_pass_accuracy=inv_c.unadapted_mid_accuracy,
            fixed_monthly_usd=inv_c.unadapted_mid_fixed_monthly_usd,
            upfront_c0_usd=2800.0,
            ongoing_ops_monthly_usd=0.05 * SAFFRON_FTE_MONTHLY_USD,
        ),
        specialised_8b_option=ServingOptionSpec(
            name="Specialised 8B LoRA",
            archetype="specialised_8b",
            variable_inference_usd_per_call=inv_c.specialised_var_usd_per_call,
            retry_rate=inv_c.specialised_retry_rate,
            first_pass_accuracy=inv_c.specialised_accuracy,
            fixed_monthly_usd=inv_res.upfront_breakdown.fixed_serving_delta_monthly_usd,
            upfront_c0_usd=inv_res.upfront_breakdown.total_upfront_c0_usd,
            refresh_event_usd=inv_res.upfront_breakdown.single_refresh_event_usd,
            refresh_cadence_months=9,
            ongoing_ops_monthly_usd=inv_res.upfront_breakdown.ongoing_ops_monthly_usd,
        ),
        error_cost_usd=inv_c.error_cost_usd,
        horizon_months=24,
        annual_discount_rate=0.12,
    )

    # Section F: Contrasting cases — Nilgiri Labs & Aldermoor Health Data GmbH
    nilgiri_results = evaluate_nilgiri_cases()
    aldermoor_results = evaluate_aldermoor_cases()

    # Section G: Explicit double-dip payback trap synthetic demonstration
    double_dip_spec = cases["email_drafting"].lifecycle_spec
    double_dip_demo = evaluate_specialisation_economics(
        workload="double_dip_trap_demo",
        monthly_volume=165_000,
        incumbent_var_usd_per_call=0.0110,
        incumbent_retry_rate=0.05,
        incumbent_accuracy=0.950,
        specialised_var_usd_per_call=0.0012,
        specialised_retry_rate=0.02,
        specialised_accuracy=0.955,
        error_cost_usd=0.45,
        lifecycle_spec=double_dip_spec.__class__(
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
        ),
        incumbent_label="Mid API",
        specialised_label="Specialised 8B LoRA (heavy 6-mo refresh)",
        horizon_months=24,
        annual_discount_rate=0.12,
    )

    payload: Dict[str, object] = {
        "unit": 64,
        "chapter_mapping": "Consolidated Chapter 17 (Section 17.8)",
        "lab": "Lab Q — Full-Lifecycle Economics of Specialisation",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "fx_inr_per_usd": FX_INR_PER_USD,
        "synthetic_disclaimer": (
            "All organisations (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH), "
            "salaries, error costs, API tariffs, GPU rates, and accuracy deltas are synthetic/fictional."
        ),
        "saffron_portfolio_base": {
            "workloads": [
                r.to_summary_dict(include_schedule=True) for r in saffron_base["workloads"]
            ],
            "three_way_comparisons": saffron_base["three_way_comparisons"],
            "contract_review_equal_acc_counterfactual": saffron_base[
                "contract_review_equal_acc_counterfactual"
            ].to_summary_dict(include_schedule=False),
            "portfolio_totals": saffron_base["portfolio_totals"],
        },
        "saffron_portfolio_api_deflation_25pct": {
            "workloads": [
                {
                    "workload": r.workload,
                    "npv_24m_usd": r.npv_24m_usd,
                    "discounted_payback_months": r.discounted_payback_months,
                    "verdict": r.verdict,
                }
                for r in saffron_deflation_25["workloads"]
            ],
            "portfolio_totals": saffron_deflation_25["portfolio_totals"],
        },
        "blueprint_worked_example_8": bp8,
        "tornado_sensitivity": tornado_by_workload,
        "refresh_cadence_sweep_invoice": refresh_sweep,
        "dominance_map": [c.to_dict() for c in dom_cells],
        "nilgiri_cases": [n.to_dict() for n in nilgiri_results],
        "aldermoor_cases": [a.to_dict() for a in aldermoor_results],
        "double_dip_demo": double_dip_demo.to_summary_dict(include_schedule=True),
    }

    out_path = RUN_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    payload = run_lab_q()
    print("=== Lab Q (Unit 64): Full-Lifecycle Specialisation Economics ===")
    print(f"Status: {payload['execution_tier']}")
    print("\nSaffron Ledger 7-Workload Payback & 24-Month NPV Summary:")
    print(
        f"{'Workload':<22} {'Vol/mo':>10} {'C0 ($)':>9} {'Simple PB':>10} "
        f"{'Disc PB':>9} {'V*_NPV':>10} {'24m NPV ($)':>12} {'Verdict'}"
    )
    for w in payload["saffron_portfolio_base"]["workloads"]:
        pb = f"{w['simple_payback_months']:.2f}m" if w["simple_payback_months"] is not None else "NEVER"
        dpb = f"{w['discounted_payback_months']:.2f}m" if w["discounted_payback_months"] is not None else "NEVER"
        vnpv = f"{w['breakeven_npv_volume']:,.0f}" if w["breakeven_npv_volume"] is not None else "INF"
        print(
            f"{w['workload']:<22} {w['monthly_volume']:>10,} "
            f"{w['upfront_breakdown']['total_upfront_c0_usd']:>9,.0f} "
            f"{pb:>10} {dpb:>9} {vnpv:>10} {w['npv_24m_usd']:>12,.0f} {w['verdict']}"
        )
    print("\nNilgiri Labs:")
    for n in payload["nilgiri_cases"]:
        ec = n["economics"]
        print(
            f"  {n['candidate']}: C0=${ec['upfront_breakdown']['total_upfront_c0_usd']:,.0f}, "
            f"PB={ec['simple_payback_months']}m, 24m NPV=${ec['npv_24m_usd']:,.0f} -> {n['startup_decision']}"
        )
    print("\nAldermoor Health Data GmbH:")
    for a in payload["aldermoor_cases"]:
        print(
            f"  {a['scenario']}: C0=${a['upfront_c0_usd']:,.0f}, "
            f"Compliance NPV=${a['compliance_adjusted_npv_24m_usd']:,.0f} -> {a['decision']}"
        )
    print(f"\nDouble-dip demo: double_dip={payload['double_dip_demo']['double_dip_after_refresh']}, "
          f"simple_pb={payload['double_dip_demo']['simple_payback_months']}m")
    print(f"\nWrote {RUN_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
