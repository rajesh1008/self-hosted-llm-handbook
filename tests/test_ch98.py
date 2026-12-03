"""Comprehensive pytest suite for Unit 98 (shlh.incidents + Lab P runner)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from shlh.incidents.chaos_engine import (
    AbortGuardPolicy,
    BlastRadiusBudget,
    SteadyStateHypothesis,
    default_chaos_scenarios,
    evaluate_preflight_guards,
    run_chaos_experiment,
    run_full_gameday_suite,
)
from shlh.incidents.dr_planner import (
    BYTES_PER_GIB,
    BackupArtifact,
    DRTopologySpec,
    StatefulComponent,
    build_aldermoor_components,
    build_saffron_components,
    compute_component_rpo_rto,
    compute_critical_path_rto,
    default_dr_topologies,
    run_restore_drill,
    sign_backup_artifact,
    solve_dr_pareto,
)
from shlh.incidents.lifecycle import (
    ActionItem,
    CausalNode,
    IncidentRecord,
    PostmortemDocument,
    RoleAssignment,
    SeverityLevel,
    audit_postmortem,
    calculate_availability,
    classify_severity,
    compute_regulatory_clocks,
    default_saffron_postmortem,
    validate_ics_roles,
)

CODE_DIR = Path(__file__).resolve().parents[1]
SUMMARY_PATH = CODE_DIR / "runs" / "ch98" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Incident Lifecycle, Severity, ICS, Postmortems, and Regulatory Clocks
# ---------------------------------------------------------------------------


def test_severity_classification_escalates_silent_semantic_and_leakage() -> None:
    t0 = datetime(2027, 3, 18, 4, 0, tzinfo=timezone.utc)
    silent_corrupt = IncidentRecord(
        incident_id="T1",
        title="Broken chat template silently truncating 20% of tax notices",
        detected_at_utc=t0,
        aware_at_utc=t0,
        availability_impact_pct=0.0,  # 100% HTTP 200!
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=20.0,
        involves_personal_data_breach=False,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=False,
        affects_india_data_principals=True,
        is_indian_regulated_entity=True,
    )
    assert classify_severity(silent_corrupt) == SeverityLevel.SEV1

    cross_tenant = IncidentRecord(
        incident_id="T2",
        title="Cross-tenant KV prefix cache leak",
        detected_at_utc=t0,
        aware_at_utc=t0,
        availability_impact_pct=0.0,
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=True,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=True,
        affects_india_data_principals=False,
        is_indian_regulated_entity=False,
        cross_tenant_leakage=True,
        has_active_workaround=True,
    )
    assert classify_severity(cross_tenant) == SeverityLevel.SEV1


def test_severity_classification_tiers_sev2_sev3_sev4() -> None:
    t0 = datetime(2027, 3, 18, 4, 0, tzinfo=timezone.utc)
    base = dict(
        detected_at_utc=t0,
        aware_at_utc=t0,
        involves_personal_data_breach=False,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=False,
        affects_india_data_principals=False,
        is_indian_regulated_entity=False,
    )
    sev2 = IncidentRecord(
        incident_id="S2",
        title="AZ latency",
        availability_impact_pct=6.0,
        ttft_p99_ratio_to_slo=2.2,
        semantic_regression_pct=0.0,
        **base,
    )
    sev3 = IncidentRecord(
        incident_id="S3",
        title="Minor bump",
        availability_impact_pct=0.1,
        ttft_p99_ratio_to_slo=1.3,
        semantic_regression_pct=0.0,
        **base,
    )
    sev4 = IncidentRecord(
        incident_id="S4",
        title="Staging warning",
        availability_impact_pct=0.0,
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=0.0,
        **base,
    )
    assert classify_severity(sev2) == SeverityLevel.SEV2
    assert classify_severity(sev3) == SeverityLevel.SEV3
    assert classify_severity(sev4) == SeverityLevel.SEV4


def test_ics_role_validation_enforces_separation_of_duties_and_mtta() -> None:
    good = validate_ics_roles(
        SeverityLevel.SEV1,
        (
            RoleAssignment("IC", "Arjun Rao", 2.0),
            RoleAssignment("OPS", "Meera Iyer", 2.5),
            RoleAssignment("COMMS", "Farah Siddiqui", 4.0),
            RoleAssignment("SCRIBE", "Kavya Menon", 4.5),
            RoleAssignment("SEC_DPO", "Leena Kapoor", 5.0),
        ),
        requires_sec_dpo=True,
    )
    assert good["valid"] is True

    bad = validate_ics_roles(
        SeverityLevel.SEV1,
        (
            RoleAssignment("IC", "Meera Iyer", 6.5),
            RoleAssignment("OPS", "Meera Iyer", 6.5),
            RoleAssignment("COMMS", "Arjun Rao", 7.0),
            RoleAssignment("SCRIBE", "Kavya Menon", 7.0),
        ),
        requires_sec_dpo=True,
    )
    assert bad["valid"] is False
    joined = " ".join(bad["findings"])  # type: ignore[arg-type]
    assert "separation-of-duties" in joined
    assert "MTTA breach" in joined
    assert "SEC_DPO" in joined


def test_postmortem_auditor_passes_blameless_dag_and_rejects_blame_and_cycles() -> None:
    good_res = audit_postmortem(default_saffron_postmortem())
    assert good_res.passed is True
    assert good_res.score_pct == 100.0
    assert good_res.mttr_min == 18.0
    assert good_res.is_dag_acyclic is True
    assert good_res.contributing_factor_count >= 2

    cyclic_blame_pm = PostmortemDocument(
        incident_id="INC-CYCLE",
        severity=SeverityLevel.SEV1,
        summary="Human error during deployment.",
        t_detect_min=1.0,
        t_ack_min=1.0,
        t_diagnose_min=1.0,
        t_mitigate_min=1.0,
        t_verify_min=1.0,
        causal_nodes=(
            CausalNode("A", "trigger", "Engineer forgot flag", ("B",)),
            CausalNode("B", "impact", "Crash", ("A",)),
        ),
        action_items=(
            ActionItem("X1", "Be more careful", "Bob", 20, "P0", "A", "Email reminder"),
        ),
        published_after_hours=60.0,
    )
    bad_res = audit_postmortem(cyclic_blame_pm)
    assert bad_res.passed is False
    assert bad_res.is_dag_acyclic is False
    assert len(bad_res.blame_findings) >= 2
    assert bad_res.sla_met is False


def test_regulatory_clocks_exact_deadlines_gdpr_dpdp_certin_eu_ai_act() -> None:
    aware = datetime(2027, 3, 18, 3, 30, tzinfo=timezone.utc)
    rec = IncidentRecord(
        incident_id="REG-1",
        title="Cross-border PII + critical AI disruption",
        detected_at_utc=aware,
        aware_at_utc=aware,
        availability_impact_pct=30.0,
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=True,
        involves_high_risk_ai_serious_incident=True,
        affects_eu_data_subjects=True,
        affects_india_data_principals=True,
        is_indian_regulated_entity=True,
        critical_infrastructure_disruption=True,
    )
    clocks = compute_regulatory_clocks(rec, as_of_utc=aware + timedelta(hours=5.0))
    windows = [c.window_hours for c in clocks]
    # CERT-In (6h), DPDP immediate (24h), EU AI Act Art 73(3) (48h), GDPR (72h), DPDP update (72h)
    assert windows == [6.0, 24.0, 48.0, 72.0, 72.0]
    assert clocks[0].status == "URGENT"  # 1 hour left on 6h CERT-In clock

    # Check breach detection at +8 hours
    clocks_late = compute_regulatory_clocks(rec, as_of_utc=aware + timedelta(hours=8.0))
    assert clocks_late[0].status == "BREACHED"
    assert clocks_late[0].remaining_hours == -2.0


def test_regulatory_clocks_reject_naive_datetime() -> None:
    naive = datetime(2027, 3, 18, 3, 30)
    rec = IncidentRecord(
        incident_id="N1",
        title="Naive clock test",
        detected_at_utc=naive,
        aware_at_utc=naive,
        availability_impact_pct=50.0,
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=True,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=True,
        affects_india_data_principals=False,
        is_indian_regulated_entity=False,
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_regulatory_clocks(rec, as_of_utc=naive)


def test_availability_and_error_budget_math() -> None:
    # 99.9% SLO -> 43.20 minutes monthly budget. MTTR = 18 min -> 41.67% burn per incident.
    m = calculate_availability(0.999, 720.0, 18.0 / 60.0)
    assert m.monthly_error_budget_min == pytest.approx(43.2, abs=0.01)
    assert m.single_incident_budget_burn_pct == pytest.approx(41.67, abs=0.02)
    assert m.steady_state_availability == pytest.approx(720.0 / 720.3, abs=1e-6)
    assert m.incidents_per_month_before_breach == pytest.approx(2.4, abs=0.01)

    with pytest.raises(ValueError):
        calculate_availability(1.0, 720.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Disaster Recovery: Unit Conversions, Critical-Path DAG, Drills & Pareto
# ---------------------------------------------------------------------------


def test_binary_gib_vs_decimal_gbps_transfer_physics() -> None:
    # 420 GiB = 420 * 2^30 bytes = 450,971,566,080 bytes (~450.97 decimal GB)
    # 10 Gbps * 0.85 efficiency = 8.5e9 bits/s = 1,062.5 decimal MB/s
    # Transfer time = (450,971,566,080 * 8) / 8.5e9 = 424.4438 s = 7.07 min
    comp = StatefulComponent(
        component_id="weights",
        name="Weights",
        size_gib=420.0,
        rpo_target_min=60.0,
        rto_target_min=30.0,
        snapshot_interval_min=15.0,
        replication_lag_min=2.0,
        is_sync_replicated=False,
        infra_provision_min=4.0,
        link_gbps=10.0,
        protocol_efficiency=0.85,
        verify_and_decrypt_min=3.5,
        warmup_min=4.5,
    )
    m = compute_component_rpo_rto(comp)
    expected_gb = (420.0 * BYTES_PER_GIB) / 1e9
    expected_transfer_min = ((420.0 * BYTES_PER_GIB * 8.0) / (10e9 * 0.85)) / 60.0
    assert m.size_decimal_gb == pytest.approx(expected_gb, abs=0.05)
    assert m.effective_throughput_mbps_bytes == pytest.approx(1062.5, abs=0.05)
    assert m.transfer_time_min == pytest.approx(expected_transfer_min, abs=0.02)
    assert m.achieved_rpo_min == pytest.approx(17.0, abs=0.01)
    assert m.achieved_rto_min == pytest.approx(4.0 + expected_transfer_min + 3.5 + 4.5, abs=0.02)
    assert m.rpo_pass is True
    assert m.rto_pass is True


def test_critical_path_dag_strictly_between_naive_max_and_naive_sum() -> None:
    saffron_dag = compute_critical_path_rto(build_saffron_components(), detect_and_decision_min=5.0)
    assert saffron_dag.all_rpo_pass is True
    assert saffron_dag.all_rto_pass is True
    assert saffron_dag.naive_max_rto_min < saffron_dag.system_rto_min < saffron_dag.naive_sum_rto_min
    assert saffron_dag.critical_path == ("gitops_state", "weight_mirror", "lora_registry")

    aldermoor_dag = compute_critical_path_rto(build_aldermoor_components(), detect_and_decision_min=10.0)
    assert aldermoor_dag.all_rpo_pass is True
    assert aldermoor_dag.all_rto_pass is True
    assert aldermoor_dag.critical_path == ("gitops_state", "weight_mirror", "lora_registry")


def test_critical_path_dag_rejects_cycles_and_unknown_deps() -> None:
    c1 = StatefulComponent("a", "A", 1.0, 5.0, 5.0, 1.0, 0.0, True, 1.0, 10.0, 0.85, 0.5, 0.5, dependencies=("b",))
    c2 = StatefulComponent("b", "B", 1.0, 5.0, 5.0, 1.0, 0.0, True, 1.0, 10.0, 0.85, 0.5, 0.5, dependencies=("a",))
    with pytest.raises(ValueError, match="cycle"):
        compute_critical_path_rto((c1, c2))

    c3 = StatefulComponent("c", "C", 1.0, 5.0, 5.0, 1.0, 0.0, True, 1.0, 10.0, 0.85, 0.5, 0.5, dependencies=("ghost",))
    with pytest.raises(ValueError, match="unknown"):
        compute_critical_path_rto((c3,))


def test_restore_drill_detects_tampering_kms_trap_and_airgap_pin_omissions() -> None:
    key = b"unit-test-dr-key"
    good = sign_backup_artifact("art-1", "weight_mirror", b"clean-weights-bytes", key, retention_days=365)
    report_ok = run_restore_drill(
        organisation="TestOrg",
        site_pair="A -> B",
        air_gapped=True,
        artifacts=(good,),
        signing_key=key,
        simulated_restore_rto_min=20.0,
        rto_sla_min=30.0,
    )
    assert report_ok.overall_pass is True
    assert report_ok.hash_verified is True
    assert report_ok.hmac_verified is True

    # Tampered payload + primary-only KMS + unpinned licence
    bad = BackupArtifact(
        artifact_id="art-bad",
        component_id="weight_mirror",
        payload_bytes=b"tampered-weights",
        expected_sha256=good.expected_sha256,
        manifest_hmac_hex=good.manifest_hmac_hex,
        worm_mode="GOVERNANCE",
        retention_days=14,
        encrypted_with_dr_kms=False,
        osi_licence_pinned=False,
        tokenizer_manifest_pinned=False,
    )
    report_bad = run_restore_drill(
        organisation="TestOrg",
        site_pair="A -> B",
        air_gapped=True,
        artifacts=(bad,),
        signing_key=key,
        simulated_restore_rto_min=45.0,
        rto_sla_min=30.0,
    )
    assert report_bad.overall_pass is False
    assert report_bad.hash_verified is False
    assert report_bad.worm_compliant is False
    assert report_bad.kms_independent is False
    assert report_bad.licence_and_tokenizer_pinned is False
    assert len(report_bad.findings) >= 5


def test_dr_pareto_solver_eliminates_dominated_topology_and_orders_frontier() -> None:
    pts = solve_dr_pareto(default_dr_topologies())
    by_id = {p.topology_id: p for p in pts}

    assert by_id["unoptimised_cold_duplicate"].is_pareto_optimal is False
    for opt_id in ("backup_restore", "pilot_light", "pilot_light_api_bridge", "warm_standby", "active_active"):
        assert by_id[opt_id].is_pareto_optimal is True

    # Along the Pareto frontier, as cost strictly increases, RTO must strictly decrease
    pareto_only = [p for p in pts if p.is_pareto_optimal]
    for a, b in zip(pareto_only, pareto_only[1:]):
        assert b.monthly_cost_usd > a.monthly_cost_usd
        assert b.achieved_rto_min < a.achieved_rto_min
        assert b.marginal_usd_per_month_per_min_rto_saved is not None
        assert b.marginal_usd_per_month_per_min_rto_saved > 0.0


def test_dr_pareto_inr_conversion_matches_case_ledger_rate() -> None:
    spec = DRTopologySpec("t1", "Simple", 1000.0, 200.0, 300.0, 5.0, 15.0, "LOW", "note")
    pts = solve_dr_pareto((spec,))
    assert pts[0].monthly_cost_usd == 1500.0
    assert pts[0].monthly_cost_inr == 135_000.0  # 1500 * 90


# ---------------------------------------------------------------------------
# 3. Chaos Engineering: Blast Radius, Abort Guards & 6 Game-Day Scenarios
# ---------------------------------------------------------------------------


def test_preflight_guards_block_excess_blast_radius_and_low_error_budget() -> None:
    ok, reasons_ok = evaluate_preflight_guards(BlastRadiusBudget(target_traffic_fraction=0.05))
    assert ok is True
    assert reasons_ok == ()

    blocked_budget = BlastRadiusBudget(
        target_traffic_fraction=0.25,  # > 10% cap
        monthly_error_budget_remaining_pct=10.0,  # < 25% min
        active_sev1_or_sev2=True,
        has_verified_rollback=False,
        business_peak_freeze_active=True,
    )
    allowed, reasons = evaluate_preflight_guards(blocked_budget)
    assert allowed is False
    assert len(reasons) == 5

    res = run_chaos_experiment(default_chaos_scenarios()[0], budget=blocked_budget)
    assert res.outcome == "BLOCKED_PREFLIGHT"
    assert res.telemetry == ()


def test_six_chaos_gamedays_verify_resilience_and_automatic_abort_guards() -> None:
    suite = run_full_gameday_suite(
        budget=BlastRadiusBudget(target_traffic_fraction=0.05),
        hypothesis=SteadyStateHypothesis(),
        guard=AbortGuardPolicy(),
    )
    assert len(suite) == 6

    # Resilient auto-mitigating scenarios
    assert suite["gpu_xid79_drop"].outcome == "PASSED_RESILIENT"
    assert suite["midstream_pod_eviction"].outcome == "PASSED_RESILIENT"
    assert suite["az_network_partition"].outcome == "PASSED_RESILIENT"

    # Non-mitigating silent TPOT pathology & immediate mTLS cliff MUST trip automatic abort guard
    nvlink = suite["nvlink_degradation"]
    assert nvlink.outcome == "ABORTED_BY_GUARD"
    assert nvlink.aborted is True
    assert nvlink.abort_reason is not None and "p99_tpot" in nvlink.abort_reason
    assert nvlink.peak_error_rate_pct < 0.5  # HTTP 200 stays clean despite 4x TPOT stall!

    mtls = suite["expired_mtls_cert"]
    assert mtls.outcome == "ABORTED_BY_GUARD"
    assert mtls.aborted is True
    assert mtls.abort_time_s is not None and mtls.abort_time_s <= 70
    assert mtls.estimated_impacted_requests_pct < 0.25  # blast radius keeps fleet impact tiny!


def test_weight_mirror_outage_recovers_after_nvme_readthrough_failover() -> None:
    suite = run_full_gameday_suite()
    wm = suite["weight_mirror_outage"]
    assert wm.aborted is False
    assert wm.telemetry[-1].phase == "recovered"
    assert wm.telemetry[-1].steady_state_ok is True


# ---------------------------------------------------------------------------
# 4. End-to-End Lab P Runner & Summary JSON Schema Invariants
# ---------------------------------------------------------------------------


def test_lab_runner_cli_executes_and_writes_deterministic_summary() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_DIR / "labs" / "ch98" / "run_ch98.py")],
        cwd=str(CODE_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert SUMMARY_PATH.exists()

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 98
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_a_incident_lifecycle"]["good_postmortem_audit"]["passed"] is True
    assert data["section_a_incident_lifecycle"]["bad_postmortem_audit"]["passed"] is False
    assert data["section_b_disaster_recovery"]["restore_drills"]["saffron_pass"]["overall_pass"] is True
    assert data["section_b_disaster_recovery"]["restore_drills"]["saffron_kms_trap_fail"]["overall_pass"] is False
    assert data["section_b_disaster_recovery"]["restore_drills"]["aldermoor_pass"]["overall_pass"] is True
    assert data["section_b_disaster_recovery"]["restore_drills"]["aldermoor_tampered_fail"]["overall_pass"] is False
    assert len(data["section_c_dr_pareto"]["topologies"]) == 6
    assert len(data["section_d_chaos_gamedays"]["scenarios"]) == 6
    assert data["section_d_chaos_gamedays"]["preflight_blocked_demo"]["outcome"] == "BLOCKED_PREFLIGHT"


def test_postmortem_auditor_rejects_negative_phase_durations_and_orphan_actions() -> None:
    bad_neg = PostmortemDocument(
        incident_id="NEG-1",
        severity=SeverityLevel.SEV2,
        summary="Clean summary",
        t_detect_min=-1.0,
        t_ack_min=1.0,
        t_diagnose_min=1.0,
        t_mitigate_min=1.0,
        t_verify_min=1.0,
        causal_nodes=(CausalNode("N1", "trigger", "t", ()), CausalNode("N2", "impact", "i", ("N1",))),
        action_items=(),
        published_after_hours=10.0,
    )
    with pytest.raises(ValueError, match="non-negative"):
        audit_postmortem(bad_neg)

    orphan_action = PostmortemDocument(
        incident_id="ORPHAN-1",
        severity=SeverityLevel.SEV2,
        summary="Systemic queue exhaustion during spike.",
        t_detect_min=1.0,
        t_ack_min=2.0,
        t_diagnose_min=3.0,
        t_mitigate_min=4.0,
        t_verify_min=1.0,
        causal_nodes=(
            CausalNode("N1", "latent_condition", "Unbounded queue depth", ()),
            CausalNode("N2", "missing_barrier", "No load shedding policy", ()),
            CausalNode("N3", "trigger", "Month-end surge", ("N1", "N2")),
            CausalNode("N4", "impact", "TTFT SLO breach", ("N3",)),
        ),
        action_items=(
            ActionItem("A1", "Add queue cap alert", "Meera Iyer", 7, "P1", "GHOST_NODE", "CI alert test"),
        ),
        published_after_hours=20.0,
    )
    res = audit_postmortem(orphan_action)
    assert res.passed is False
    assert any("unknown causal node" in f for f in res.action_item_findings)


def test_eu_ai_act_art73_death_and_standard_windows() -> None:
    aware = datetime(2027, 4, 1, 8, 0, tzinfo=timezone.utc)
    death_rec = IncidentRecord(
        incident_id="AIA-DEATH",
        title="Clinical dosage hallucination",
        detected_at_utc=aware,
        aware_at_utc=aware,
        availability_impact_pct=0.0,
        ttft_p99_ratio_to_slo=1.0,
        semantic_regression_pct=2.0,
        involves_personal_data_breach=False,
        involves_high_risk_ai_serious_incident=True,
        affects_eu_data_subjects=True,
        affects_india_data_principals=False,
        is_indian_regulated_entity=False,
        death_or_severe_harm=True,
    )
    clocks = compute_regulatory_clocks(death_rec, as_of_utc=aware + timedelta(hours=12))
    assert len(clocks) == 1
    assert clocks[0].window_hours == 240.0  # 10 days Art 73(4)
    assert clocks[0].remaining_hours == 228.0


def test_component_rpo_rto_input_validation_and_sync_replication() -> None:
    sync_comp = StatefulComponent(
        component_id="sync_db",
        name="Sync DB",
        size_gib=2.0,
        rpo_target_min=0.5,
        rto_target_min=10.0,
        snapshot_interval_min=60.0,  # ignored because is_sync_replicated=True
        replication_lag_min=0.05,
        is_sync_replicated=True,
        infra_provision_min=1.0,
        link_gbps=10.0,
        protocol_efficiency=0.85,
        verify_and_decrypt_min=0.5,
        warmup_min=0.5,
    )
    m = compute_component_rpo_rto(sync_comp)
    assert m.achieved_rpo_min == 0.05
    assert m.rpo_pass is True

    bad_eff = StatefulComponent(
        component_id="bad",
        name="Bad",
        size_gib=1.0,
        rpo_target_min=1.0,
        rto_target_min=1.0,
        snapshot_interval_min=1.0,
        replication_lag_min=0.0,
        is_sync_replicated=False,
        infra_provision_min=1.0,
        link_gbps=10.0,
        protocol_efficiency=1.2,
        verify_and_decrypt_min=0.0,
        warmup_min=0.0,
    )
    with pytest.raises(ValueError, match="protocol_efficiency"):
        compute_component_rpo_rto(bad_eff)

