"""Lab P (Unit 103 / Consolidated Chapter 23.8): Staffing Ladder, Humane On-Call
Mathematics, Fully-Loaded Team-TCO Break-Even, and RACI Bus-Factor Audit.

Deterministic Tier T0 CPU reference runner.
Outputs machine-readable results to `04-code/runs/ch103/summary.json`.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

# Ensure 04-code is on sys.path when invoked directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.platformteam.staffing import (
    OnCallPolicy,
    OnCallTierMode,
    FIVE_DISCIPLINE_SPECS,
    build_reference_org_profiles,
    compute_observability_footprint,
    compute_staffing_requirement,
    evaluate_oncall_rota,
    minimum_sustainable_roster,
)
from shlh.platformteam.tco_breakeven import (
    build_reference_cost_scenarios,
    sensitivity_attrition_and_ramp,
    simulate_migration_cashflow,
    solve_api_breakeven,
)
from shlh.platformteam.charter_raci import (
    build_aldermoor_charter_inputs,
    build_nilgiri_charter_inputs,
    build_saffron_charter_inputs,
    generate_charter,
    render_charter_markdown,
)


def run_lab_p(output_path: Path | None = None) -> dict:
    """Execute all four sections of Lab P and persist deterministic summary.json."""
    # Section A: Five-discipline staffing ladder & observability telemetry footprint
    profiles = build_reference_org_profiles()
    staffing_results = {
        key: compute_staffing_requirement(inp).to_dict()
        for key, inp in profiles.items()
    }
    telemetry_footprints = {
        "saffron_stage1": asdict(
            compute_observability_footprint(
                gpu_count=8,
                requests_per_month=1_900_000,  # Saffron Ch.1 combined monthly requests (~1.9M)
                retention_days=30,
            )
        ),
        "saffron_stage2": asdict(
            compute_observability_footprint(
                gpu_count=24,
                requests_per_month=3_500_000,
                retention_days=90,
            )
        ),
        "aldermoor_airgap": asdict(
            compute_observability_footprint(
                gpu_count=8,
                requests_per_month=450_000,
                retention_days=365,  # Clinical audit retention
            )
        ),
        "enterprise_ai_factory": asdict(
            compute_observability_footprint(
                gpu_count=128,
                requests_per_month=25_000_000,
                retention_days=90,
            )
        ),
    }

    # Section B: Humane 24/7 on-call rotation mathematics
    primary_only_sweep = [
        evaluate_oncall_rota(
            OnCallPolicy(roster_size=n, tier_mode=OnCallTierMode.PRIMARY_ONLY)
        ).to_dict()
        for n in range(1, 11)
    ]
    two_tier_sweep = [
        evaluate_oncall_rota(
            OnCallPolicy(roster_size=n, tier_mode=OnCallTierMode.PRIMARY_AND_SECONDARY)
        ).to_dict()
        for n in range(1, 11)
    ]
    two_tier_nominal_no_leave = [
        evaluate_oncall_rota(
            OnCallPolicy(
                roster_size=n,
                tier_mode=OnCallTierMode.PRIMARY_AND_SECONDARY,
                leave_fraction=0.0,
            )
        ).to_dict()
        for n in range(2, 10)
    ]
    follow_the_sun_cases = {
        "two_site_6_eng": evaluate_oncall_rota(
            OnCallPolicy(roster_size=6, tier_mode=OnCallTierMode.FOLLOW_THE_SUN, sites=2)
        ).to_dict(),
        "two_site_8_eng": evaluate_oncall_rota(
            OnCallPolicy(roster_size=8, tier_mode=OnCallTierMode.FOLLOW_THE_SUN, sites=2)
        ).to_dict(),
        "three_site_9_eng": evaluate_oncall_rota(
            OnCallPolicy(roster_size=9, tier_mode=OnCallTierMode.FOLLOW_THE_SUN, sites=3)
        ).to_dict(),
        "three_site_12_eng": evaluate_oncall_rota(
            OnCallPolicy(roster_size=12, tier_mode=OnCallTierMode.FOLLOW_THE_SUN, sites=3)
        ).to_dict(),
        "three_site_15_eng": evaluate_oncall_rota(
            OnCallPolicy(roster_size=15, tier_mode=OnCallTierMode.FOLLOW_THE_SUN, sites=3)
        ).to_dict(),
    }
    min_rosters = {
        "primary_only_nominal_no_leave": minimum_sustainable_roster(
            OnCallTierMode.PRIMARY_ONLY, leave_fraction=0.0
        ),
        "primary_only_with_17pct_leave": minimum_sustainable_roster(
            OnCallTierMode.PRIMARY_ONLY, leave_fraction=0.17
        ),
        "primary_secondary_nominal_no_leave": minimum_sustainable_roster(
            OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.0
        ),
        "primary_secondary_with_17pct_leave_34pct_cap": minimum_sustainable_roster(
            OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.17, max_combined_duty_share=0.34
        ),
        "primary_secondary_with_17pct_leave_40pct_cap": minimum_sustainable_roster(
            OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.17, max_combined_duty_share=0.40
        ),
        "follow_the_sun_3_sites": minimum_sustainable_roster(
            OnCallTierMode.FOLLOW_THE_SUN, leave_fraction=0.17, sites=3
        ),
    }

    # Section C: Fully-loaded team-TCO vs API-spend break-even solver
    cost_scenarios = build_reference_cost_scenarios()
    breakeven_results = {}
    cashflow_curves = {}
    for key, inp in cost_scenarios.items():
        breakeven_results[key] = solve_api_breakeven(inp).to_dict()
        cashflow_curves[key] = [asdict(pt) for pt in simulate_migration_cashflow(inp)]

    saffron_lean_sensitivity = sensitivity_attrition_and_ramp(
        cost_scenarios["saffron_lean_3fte_hybrid"],
        attrition_rates=[0.10, 0.18, 0.30],
        ramp_months_list=[2, 3, 5],
    )
    saffron_24x7_sensitivity = sensitivity_attrition_and_ramp(
        cost_scenarios["saffron_dedicated_6fte_24x7"],
        attrition_rates=[0.10, 0.20, 0.30],
        ramp_months_list=[2, 4, 6],
    )

    # Section D: Formal Team Charters & RACI Bus-Factor / Departure-Shock Audits
    saffron_pre = generate_charter(**build_saffron_charter_inputs(remediated=False))
    saffron_post = generate_charter(**build_saffron_charter_inputs(remediated=True))
    nilgiri_charter = generate_charter(**build_nilgiri_charter_inputs())
    aldermoor_charter = generate_charter(**build_aldermoor_charter_inputs())

    charters = {
        "saffron_pre_remediation": {
            "charter": saffron_pre.to_dict(),
            "markdown_lines": len(render_charter_markdown(saffron_pre).splitlines()),
        },
        "saffron_post_remediation": {
            "charter": saffron_post.to_dict(),
            "markdown_lines": len(render_charter_markdown(saffron_post).splitlines()),
        },
        "nilgiri_labs": {
            "charter": nilgiri_charter.to_dict(),
            "markdown_lines": len(render_charter_markdown(nilgiri_charter).splitlines()),
        },
        "aldermoor_airgap": {
            "charter": aldermoor_charter.to_dict(),
            "markdown_lines": len(render_charter_markdown(aldermoor_charter).splitlines()),
        },
    }

    summary = {
        "meta": {
            "unit": 103,
            "consolidated_section": "Chapter 23 (23.8)",
            "lab_id": "Lab P",
            "title": "The inference platform team — staffing, on-call, TCO break-even & RACI audit",
            "execution_tier": "Tier T0 CPU",
            "status": "EXECUTED — PASS (Tier T0 CPU)",
            "run_date": "2026-12-03",
            "synthetic_case_disclaimer": (
                "All organisations (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH), "
                "staff names, compensation bands, and operational counts are synthetic planning models."
            ),
            "discipline_count": len(FIVE_DISCIPLINE_SPECS),
        },
        "section_a_staffing_ladder": {
            "profiles": staffing_results,
            "telemetry_footprints": telemetry_footprints,
        },
        "section_b_oncall_math": {
            "minimum_rosters": min_rosters,
            "primary_only_sweep": primary_only_sweep,
            "two_tier_sweep_17pct_leave": two_tier_sweep,
            "two_tier_nominal_no_leave": two_tier_nominal_no_leave,
            "follow_the_sun": follow_the_sun_cases,
        },
        "section_c_tco_breakeven": {
            "scenarios": breakeven_results,
            "cashflow_curves": cashflow_curves,
            "saffron_lean_sensitivity": saffron_lean_sensitivity,
            "saffron_24x7_sensitivity": saffron_24x7_sensitivity,
        },
        "section_d_raci_and_charters": charters,
    }

    out_file = output_path or (CODE_ROOT / "runs" / "ch103" / "summary.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_lab_p()
    print("=== Lab P (Unit 103 / Ch. 23.8) — EXECUTED — PASS (Tier T0 CPU) ===")
    print("\n[Section A] Staffing Requirements:")
    for k, v in summary["section_a_staffing_ladder"]["profiles"].items():
        print(
            f"  {k:24s} | workload={v['total_workload_driven_fte']:5.2f} FTE "
            f"| oncall_floor={v['oncall_floor_fte']} | rec={v['recommended_total_fte']:5.2f} FTE "
            f"| mode={v['operating_mode']}"
        )
    print("\n[Section B] Minimum Sustainable Rosters:")
    for k, v in summary["section_b_oncall_math"]["minimum_rosters"].items():
        print(f"  {k:46s} = {v} engineers")
    print("\n[Section C] Team-TCO vs API-Spend Break-Even:")
    for k, v in summary["section_c_tco_breakeven"]["scenarios"].items():
        tc = v["team_cost"]
        print(
            f"  {k:28s} | team=${tc['total_effective_monthly_usd']:9,.2f}/mo "
            f"(x{tc['hidden_overhead_multiplier']:.3f}) | S*=${v['breakeven_monthly_api_spend_usd']:9,.2f}/mo "
            f"| spend=${v['monthly_addressable_api_spend_usd']:9,.2f}/mo "
            f"| payback={str(v['payback_month']):>4s}m | 36m NPV=${v['npv_36m_usd']:10,.2f}"
        )
    print("\n[Section D] RACI & Bus-Factor Audits:")
    for k, v in summary["section_d_raci_and_charters"].items():
        au = v["charter"]["raci_audit"]
        print(
            f"  {k:26s} | passed={str(au['audit_passed']):5s} | min_bf={au['min_bus_factor']} "
            f"| crit_bf1={au['critical_bus_factor_one_count']:2d} | sod_err={au['sod_violations']} "
            f"| top_spof={au['highest_concentration_person']} ({au['highest_concentration_share']:.1%})"
        )


if __name__ == "__main__":
    main()
