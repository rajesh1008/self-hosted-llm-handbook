"""Rigorous Tier T0 verification suite for Unit 103 (shlh.platformteam & Lab P).

Covers:
- Closed-form math verification for staffing ratios, telemetry SI/IEC units,
  on-call duty fractions, fully-loaded team TCO, and API break-even S*.
- Boundary conditions and invalid-input guards across all dataclasses/solvers.
- RACI structural invariants (missing A, multi A, missing R, SoD conflict,
  bus-factor-1 detection, and departure-shock accuracy).
- End-to-end Lab P execution and summary.json schema invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from shlh.platformteam.staffing import (
    BurnoutStatus,
    Discipline,
    FIVE_DISCIPLINE_SPECS,
    OnCallPolicy,
    OnCallTierMode,
    OperatingMode,
    OrgScaleTier,
    StaffingDemandInputs,
    build_reference_org_profiles,
    compute_observability_footprint,
    compute_staffing_requirement,
    evaluate_oncall_rota,
    minimum_sustainable_roster,
    recommend_operating_mode,
)
from shlh.platformteam.tco_breakeven import (
    BreakEvenInputs,
    CompensationBand,
    INR_PER_USD_PLANNING,
    TeamCostModel,
    build_reference_cost_scenarios,
    compute_loaded_team_cost,
    sensitivity_attrition_and_ramp,
    simulate_migration_cashflow,
    solve_api_breakeven,
)
from shlh.platformteam.charter_raci import (
    CANONICAL_ACTIVITIES,
    RaciCode,
    RosterMember,
    audit_raci_matrix,
    build_aldermoor_charter_inputs,
    build_nilgiri_charter_inputs,
    build_saffron_charter_inputs,
    generate_charter,
    render_charter_markdown,
)
from labs.ch103.run_ch103 import run_lab_p


# ---------------------------------------------------------------------------
# 1. Staffing Ladder & Telemetry Unit Precision
# ---------------------------------------------------------------------------


def test_five_discipline_catalogue_completeness():
    assert len(FIVE_DISCIPLINE_SPECS) == 5
    expected = {
        Discipline.INFERENCE_ENGINEER,
        Discipline.ML_PLATFORM_ENGINEER,
        Discipline.AI_INFRA_SRE,
        Discipline.EVALUATION_LEAD,
        Discipline.MODEL_STEWARD,
    }
    assert set(FIVE_DISCIPLINE_SPECS.keys()) == expected
    for spec in FIVE_DISCIPLINE_SPECS.values():
        assert len(spec.core_responsibilities) >= 3
        assert len(spec.primary_metrics) >= 2


def test_staffing_leave_multiplier_and_oncall_floor_math():
    inp = StaffingDemandInputs(
        org_name="Test 24x7 Small Cluster",
        scale_tier=OrgScaleTier.MID_ENTERPRISE,
        gpu_count=8,
        active_endpoints=2,
        internal_tenants=4,
        golden_sets=2,
        governed_model_families=4,
        requires_24x7_self_hosted=True,
        leave_and_training_buffer=0.20,
        gpus_per_sre_fte=16.0,
        endpoints_per_inference_fte=4.0,
        tenants_per_platform_fte=8.0,
        golden_sets_per_eval_fte=4.0,
        families_per_steward_fte=10.0,
    )
    req = compute_staffing_requirement(inp)
    # Net ops: inf=0.5, plat=0.5, sre=0.5 => sum=1.5; gross ops = 1.5 / 0.8 = 1.875
    # On-call floor is 6 => effective_ops = 6.0
    # Net gov: eval=0.5, steward=0.4 => sum=0.9; gross gov = 0.9 / 0.8 = 1.125
    assert math.isclose(req.effective_availability_factor, 0.80, abs_tol=1e-6)
    assert req.oncall_floor_fte == 6
    assert math.isclose(req.total_workload_driven_fte, 3.0, abs_tol=1e-3)
    assert math.isclose(req.recommended_total_fte, 7.125, abs_tol=1e-2)
    assert req.operating_mode == OperatingMode.DEDICATED_24X7_SINGLE_SITE


def test_staffing_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        StaffingDemandInputs(
            org_name="Bad",
            scale_tier=OrgScaleTier.MID_ENTERPRISE,
            gpu_count=-1,
            active_endpoints=1,
            internal_tenants=1,
            golden_sets=1,
            governed_model_families=1,
        )
    with pytest.raises(ValueError):
        StaffingDemandInputs(
            org_name="Bad Buffer",
            scale_tier=OrgScaleTier.MID_ENTERPRISE,
            gpu_count=4,
            active_endpoints=1,
            internal_tenants=1,
            golden_sets=1,
            governed_model_families=1,
            leave_and_training_buffer=0.55,
        )


def test_observability_footprint_decimal_gb_vs_binary_gib_and_bits_vs_bytes():
    fp = compute_observability_footprint(
        gpu_count=8,
        requests_per_month=1_900_000,
        retention_days=30,
        bytes_per_request_record=2_048,
        dcgm_bytes_per_gpu_second=1_600,
    )
    seconds = 30 * 86_400
    expected_bytes = 1_900_000 * 2_048 + 8 * 1_600 * seconds
    assert fp.raw_bytes_per_month == expected_bytes
    # Decimal GB is strictly larger numerically than binary GiB by factor 1.073741824
    assert fp.decimal_gb_per_month > fp.binary_gib_per_month
    ratio = fp.decimal_gb_per_month / fp.binary_gib_per_month
    assert math.isclose(ratio, (1024 ** 3) / 1e9, rel_tol=1e-3)
    # 8 bits per byte check: Mbps = (MiB/s * 2^20 * 8) / 10^6
    reconstructed_mbps = (fp.sustained_telemetry_mebibytes_per_sec * (1024 ** 2) * 8.0) / 1e6
    assert math.isclose(fp.sustained_telemetry_mbps, reconstructed_mbps, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 2. Humane 24/7 On-Call Rotation Mathematics
# ---------------------------------------------------------------------------


def test_minimum_sustainable_roster_closed_form():
    # Nominal (0% leave): primary-only <= 25% needs 4; primary+secondary <= 34% needs 6
    assert minimum_sustainable_roster(OnCallTierMode.PRIMARY_ONLY, leave_fraction=0.0) == 4
    assert minimum_sustainable_roster(OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.0) == 6
    # With 17% leave (eta=0.83): primary-only needs ceil(4/0.83)=5; two-tier at 34% needs ceil(5.882/0.83)=8
    assert minimum_sustainable_roster(OnCallTierMode.PRIMARY_ONLY, leave_fraction=0.17) == 5
    assert minimum_sustainable_roster(
        OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.17, max_combined_duty_share=0.34
    ) == 8
    assert minimum_sustainable_roster(
        OnCallTierMode.PRIMARY_AND_SECONDARY, leave_fraction=0.17, max_combined_duty_share=0.40
    ) == 7


def test_three_engineer_24x7_two_tier_triggers_unsustainable_burnout():
    ev = evaluate_oncall_rota(
        OnCallPolicy(
            roster_size=3,
            tier_mode=OnCallTierMode.PRIMARY_AND_SECONDARY,
            leave_fraction=0.17,
        )
    )
    # Effective roster = 3 * 0.83 = 2.49 => combined duty = 2 / 2.49 = 80.32% of all weeks!
    assert math.isclose(ev.effective_roster_size, 2.49, abs_tol=1e-3)
    assert math.isclose(ev.combined_duty_fraction, 2.0 / 2.49, abs_tol=1e-3)
    assert ev.status == BurnoutStatus.UNSUSTAINABLE_BURNOUT
    assert len(ev.breached_guardrails) >= 2


def test_eight_engineer_24x7_two_tier_is_sustainable():
    ev = evaluate_oncall_rota(
        OnCallPolicy(
            roster_size=8,
            tier_mode=OnCallTierMode.PRIMARY_AND_SECONDARY,
            leave_fraction=0.17,
            expected_pages_per_week=6.0,
            night_waking_page_share=0.25,
        )
    )
    assert ev.primary_duty_fraction <= 0.25
    assert ev.combined_duty_fraction <= 0.34
    assert ev.night_pages_per_shift_week <= 2.0
    assert ev.status == BurnoutStatus.SUSTAINABLE
    assert ev.breached_guardrails == []


def test_follow_the_sun_three_sites_eliminates_waking_night_pages():
    ev = evaluate_oncall_rota(
        OnCallPolicy(
            roster_size=15,
            tier_mode=OnCallTierMode.FOLLOW_THE_SUN,
            sites=3,
            expected_pages_per_week=12.0,
            night_waking_page_share=0.30,
        )
    )
    assert ev.night_pages_per_shift_week == 0.0
    assert ev.status == BurnoutStatus.SUSTAINABLE


def test_recommend_operating_mode_decision_boundaries():
    assert recommend_operating_mode(0, 1_900.0) == OperatingMode.SERVERLESS_AND_LOCAL
    assert recommend_operating_mode(3, 45_000.0) == OperatingMode.BUSINESS_HOURS_WITH_API_FALLBACK
    assert recommend_operating_mode(6, 90_000.0) == OperatingMode.DEDICATED_24X7_SINGLE_SITE
    assert recommend_operating_mode(4, 42_000.0, is_air_gapped=True) == OperatingMode.AIRGAPPED_SHIFT_AND_HOT_STANDBY
    assert recommend_operating_mode(
        12, 300_000.0, off_hours_downtime_cost_per_hour_usd=4_000.0, multi_site_available=True
    ) == OperatingMode.FOLLOW_THE_SUN_24X7


def test_oncall_policy_invalid_bounds_raise():
    with pytest.raises(ValueError):
        OnCallPolicy(roster_size=0)
    with pytest.raises(ValueError):
        OnCallPolicy(roster_size=5, sites=4)
    with pytest.raises(ValueError):
        OnCallPolicy(roster_size=5, leave_fraction=0.60)


# ---------------------------------------------------------------------------
# 3. Fully-Loaded Team-TCO & Build-vs-Buy Break-Even Solver
# ---------------------------------------------------------------------------


def test_loaded_team_cost_matches_saffron_case_ledger_direct_rate():
    scenarios = build_reference_cost_scenarios()
    lean = scenarios["saffron_lean_3fte_hybrid"]
    tc = compute_loaded_team_cost(lean.team_model)
    # 3 FTEs * USD 2,829/FTE-month = USD 8,487 direct loaded comp
    assert math.isclose(tc.direct_loaded_comp_monthly_usd, 3.0 * 2_829.0, abs_tol=0.05)
    # Hidden costs (recruiting, ramp, attrition, tooling, governance/mgmt) strictly raise total
    assert tc.total_effective_monthly_usd > tc.direct_loaded_comp_monthly_usd
    assert tc.hidden_overhead_multiplier > 1.35
    # Exact planning FX INR 90/USD (allowing 1 INR rounding from unrounded USD cents)
    assert math.isclose(
        tc.total_effective_monthly_inr,
        tc.total_effective_monthly_usd * INR_PER_USD_PLANNING,
        abs_tol=1.0,
    )


def test_breakeven_closed_form_identity():
    scenarios = build_reference_cost_scenarios()
    for inp in scenarios.values():
        res = solve_api_breakeven(inp)
        expected_s_star = max(
            0.0,
            res.team_cost.total_effective_monthly_usd
            + inp.fixed_gpu_infra_monthly_usd
            - inp.api_baseline_ops_monthly_usd,
        ) / (1.0 - inp.variable_cost_ratio_alpha)
        assert math.isclose(res.breakeven_monthly_api_spend_usd, expected_s_star, abs_tol=0.05)
        # Steady-state savings at S == S* must be zero
        at_star = BreakEvenInputs(
            scenario_name="At Star",
            team_model=inp.team_model,
            monthly_addressable_api_spend_usd=expected_s_star,
            fixed_gpu_infra_monthly_usd=inp.fixed_gpu_infra_monthly_usd,
            variable_cost_ratio_alpha=inp.variable_cost_ratio_alpha,
            api_baseline_ops_monthly_usd=inp.api_baseline_ops_monthly_usd,
            migration_ramp_months=0,
            upfront_migration_capex_usd=0.0,
        )
        res_star = solve_api_breakeven(at_star)
        assert abs(res_star.steady_state_monthly_savings_usd) < 0.05


def test_nilgiri_dedicated_team_never_breaks_even_and_saffron_lean_pays_back():
    scenarios = build_reference_cost_scenarios()
    nilgiri = solve_api_breakeven(scenarios["nilgiri_hypothetical_2fte"])
    assert not nilgiri.economically_viable_steady_state
    assert nilgiri.payback_month is None
    assert nilgiri.npv_36m_usd < 0.0

    saffron_lean = solve_api_breakeven(scenarios["saffron_lean_3fte_hybrid"])
    assert saffron_lean.economically_viable_steady_state
    assert saffron_lean.payback_month is not None
    assert 6 <= saffron_lean.payback_month <= 15
    assert saffron_lean.npv_36m_usd > 200_000.0

    saffron_24x7 = solve_api_breakeven(scenarios["saffron_dedicated_6fte_24x7"])
    assert not saffron_24x7.economically_viable_steady_state
    assert saffron_24x7.payback_month is None


def test_migration_double_pay_valley_creates_negative_initial_cashflows():
    scenarios = build_reference_cost_scenarios()
    pts = simulate_migration_cashflow(scenarios["saffron_lean_3fte_hybrid"])
    assert len(pts) == 36
    # Month 1 pays upfront capex + team + partial GPU + 100% API => deeply negative
    assert pts[0].monthly_net_savings_usd < -20_000.0
    assert pts[0].migrated_traffic_share == 0.0
    # Steady state after month 4 is strongly positive
    assert pts[4].migrated_traffic_share == 1.0
    assert pts[4].monthly_net_savings_usd > 10_000.0
    # Cumulative savings turns positive at the exact reported payback month
    res = solve_api_breakeven(scenarios["saffron_lean_3fte_hybrid"])
    assert pts[res.payback_month - 1].cumulative_net_savings_usd >= 0.0
    assert pts[res.payback_month - 2].cumulative_net_savings_usd < 0.0


def test_attrition_and_ramp_sensitivity_monotonicity():
    scenarios = build_reference_cost_scenarios()
    grid = sensitivity_attrition_and_ramp(
        scenarios["saffron_lean_3fte_hybrid"],
        attrition_rates=[0.10, 0.30],
        ramp_months_list=[2, 5],
    )
    assert len(grid) == 4
    low_att_low_ramp = next(g for g in grid if g["annual_attrition_rate"] == 0.10 and g["onboarding_ramp_months"] == 2)
    high_att_high_ramp = next(g for g in grid if g["annual_attrition_rate"] == 0.30 and g["onboarding_ramp_months"] == 5)
    assert high_att_high_ramp["breakeven_monthly_api_spend_usd"] > low_att_low_ramp["breakeven_monthly_api_spend_usd"]
    assert high_att_high_ramp["npv_36m_usd"] < low_att_low_ramp["npv_36m_usd"]


def test_tco_invalid_parameters_raise():
    with pytest.raises(ValueError):
        CompensationBand("Bad", "Nowhere", base_monthly_usd=-100.0)
    with pytest.raises(ValueError):
        CompensationBand("Bad", "Nowhere", base_monthly_usd=1000.0, statutory_loading=0.9)
    band = CompensationBand("OK", "IN", base_monthly_usd=2000.0)
    with pytest.raises(ValueError):
        TeamCostModel("Bad", fte_count=2.0, band=band, oncall_fte_count=3.0)


# ---------------------------------------------------------------------------
# 4. RACI Auditor, Bus-Factor / Departure Shock & Charter Generator
# ---------------------------------------------------------------------------


def test_raci_detects_missing_and_multiple_accountable_and_sod_conflict():
    acts = CANONICAL_ACTIVITIES[:3] + (CANONICAL_ACTIVITIES[7],)  # includes ACT-08 (SoD)
    bad_raci = {
        "ACT-01": {"inference": RaciCode.RESPONSIBLE},  # Missing A
        "ACT-02": {"inference": RaciCode.RESPONSIBLE, "steward": RaciCode.ACCOUNTABLE, "dpo": RaciCode.ACCOUNTABLE},  # Multi A
        "ACT-03": {"platform_lead": RaciCode.ACCOUNTABLE},  # Missing R
        "ACT-08": {"eval": RaciCode.RESPONSIBLE, "eval_approver": RaciCode.ACCOUNTABLE},
    }
    roster = [
        RosterMember("Alice", "Eng", 1.0, roles_held=("inference", "platform_lead", "eval", "eval_approver")),
        RosterMember("Bob", "Gov", 1.0, roles_held=("steward", "dpo")),
    ]
    report = audit_raci_matrix("Broken Org", acts, bad_raci, roster, enforce_sod=True)
    codes = {f.code for f in report.findings}
    assert "NO_ACCOUNTABLE" in codes
    assert "MULTI_ACCOUNTABLE" in codes
    assert "NO_RESPONSIBLE" in codes
    assert "SOD_CONFLICT" in codes
    assert report.structural_errors >= 3
    assert report.sod_violations == 1
    assert not report.audit_passed


def test_saffron_pre_vs_post_remediation_eliminates_meera_spof():
    pre = generate_charter(**build_saffron_charter_inputs(remediated=False))
    post = generate_charter(**build_saffron_charter_inputs(remediated=True))

    assert not pre.raci_audit.audit_passed
    assert pre.raci_audit.highest_concentration_person == "Meera Iyer"
    assert pre.raci_audit.highest_concentration_share >= 0.45
    assert pre.raci_audit.sod_violations == 2
    meera_shock_pre = next(s for s in pre.raci_audit.departure_shocks if s.departed_member == "Meera Iyer")
    assert meera_shock_pre.critical_outage_fraction >= 0.45

    assert post.raci_audit.audit_passed
    assert post.raci_audit.min_bus_factor >= 2
    assert post.raci_audit.critical_bus_factor_one_count == 0
    assert post.raci_audit.sod_violations == 0
    assert post.raci_audit.highest_concentration_person == "none"
    meera_shock_post = next(s for s in post.raci_audit.departure_shocks if s.departed_member == "Meera Iyer")
    assert meera_shock_post.critical_outage_fraction == 0.0


def test_aldermoor_and_nilgiri_charters_render_and_pass_audit():
    aldermoor = generate_charter(**build_aldermoor_charter_inputs())
    nilgiri = generate_charter(**build_nilgiri_charter_inputs())

    assert aldermoor.raci_audit.audit_passed
    assert aldermoor.raci_audit.sod_violations == 0
    assert aldermoor.raci_audit.min_bus_factor >= 2

    assert nilgiri.raci_audit.audit_passed
    assert nilgiri.raci_audit.min_bus_factor >= 2

    md = render_charter_markdown(aldermoor)
    assert "Aldermoor Health Data GmbH" in md
    assert "Enterprise Interface Contracts" in md
    assert "Passed: `True`" in md


# ---------------------------------------------------------------------------
# 5. End-to-End Lab P Runner & summary.json Schema Invariants
# ---------------------------------------------------------------------------


def test_lab_p_runner_produces_deterministic_summary_json(tmp_path: Path):
    out_file = tmp_path / "summary.json"
    summary = run_lab_p(output_path=out_file)
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["meta"]["unit"] == 103
    assert loaded["meta"]["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["meta"]["discipline_count"] == 5
    for section in (
        "section_a_staffing_ladder",
        "section_b_oncall_math",
        "section_c_tco_breakeven",
        "section_d_raci_and_charters",
    ):
        assert section in loaded
    assert loaded == summary
    # Verify actual persisted runs/ch103/summary.json also exists and parses
    repo_summary = Path(__file__).resolve().parents[1] / "runs" / "ch103" / "summary.json"
    assert repo_summary.exists()
    persisted = json.loads(repo_summary.read_text(encoding="utf-8"))
    assert persisted["meta"]["unit"] == 103
