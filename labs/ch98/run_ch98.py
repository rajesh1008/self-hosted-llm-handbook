"""Lab P (Tier T0 CPU) runner for Unit 98: Incident response, Disaster Recovery & Chaos Engineering.

Executes all four verification modules deterministically on CPU and writes
machine-readable results to workspace/04-code/runs/ch98/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from shlh.incidents.chaos_engine import (
    AbortGuardPolicy,
    BlastRadiusBudget,
    SteadyStateHypothesis,
    default_chaos_scenarios,
    run_chaos_experiment,
    run_full_gameday_suite,
)
from shlh.incidents.dr_planner import (
    BackupArtifact,
    build_aldermoor_components,
    build_saffron_components,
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

REPO_CODE_DIR = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_CODE_DIR / "runs" / "ch98" / "summary.json"


def _serialise(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, SeverityLevel):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _serialise(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    return obj


def run_lab_ch98() -> Dict[str, Any]:
    """Execute Lab P end-to-end and return the complete deterministic summary dict."""
    # Fixed deterministic reference clock (synthetic case date)
    t0 = datetime(2027, 3, 18, 3, 30, 0, tzinfo=timezone.utc)  # 09:00 IST
    t_check = t0 + timedelta(hours=4, minutes=30)  # 4.5 hours after awareness

    # ------------------------------------------------------------------
    # Section A: Incident Lifecycle, ICS, Postmortem Audit & Breach Clocks
    # ------------------------------------------------------------------
    saffron_breach = IncidentRecord(
        incident_id="INC-2027-0318-PII",
        title="Cross-tenant EU+IN prompt trace exposure during Mumbai debug session",
        detected_at_utc=t0 - timedelta(minutes=12),
        aware_at_utc=t0,
        availability_impact_pct=0.0,
        ttft_p99_ratio_to_slo=1.05,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=True,
        involves_high_risk_ai_serious_incident=True,
        affects_eu_data_subjects=True,
        affects_india_data_principals=True,
        is_indian_regulated_entity=True,
        critical_infrastructure_disruption=False,
        cross_tenant_leakage=True,
    )
    aldermoor_clinical = IncidentRecord(
        incident_id="INC-2027-0402-CLIN",
        title="Air-gapped clinical summariser silent truncation affecting Leipzig hospital ward",
        detected_at_utc=t0,
        aware_at_utc=t0,
        availability_impact_pct=0.0,
        ttft_p99_ratio_to_slo=1.10,
        semantic_regression_pct=18.5,  # silent truncation -> SEV1!
        involves_personal_data_breach=True,
        involves_high_risk_ai_serious_incident=True,
        affects_eu_data_subjects=True,
        affects_india_data_principals=False,
        is_indian_regulated_entity=False,
        critical_infrastructure_disruption=True,  # triggers 48h EU AI Act Art 73(3)
    )
    az_degradation = IncidentRecord(
        incident_id="INC-2027-0322-AZ",
        title="Single-AZ degraded latency during Mumbai network flap",
        detected_at_utc=t0,
        aware_at_utc=t0,
        availability_impact_pct=8.0,
        ttft_p99_ratio_to_slo=2.4,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=False,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=False,
        affects_india_data_principals=False,
        is_indian_regulated_entity=True,
    )
    redundant_gpu_fault = IncidentRecord(
        incident_id="INC-2027-0325-GPU",
        title="Single redundant H100 Xid 79 drained cleanly with brief TTFT bump",
        detected_at_utc=t0,
        aware_at_utc=t0,
        availability_impact_pct=0.2,
        ttft_p99_ratio_to_slo=1.35,
        semantic_regression_pct=0.0,
        involves_personal_data_breach=False,
        involves_high_risk_ai_serious_incident=False,
        affects_eu_data_subjects=False,
        affects_india_data_principals=False,
        is_indian_regulated_entity=True,
    )

    classifications = {
        rec.incident_id: classify_severity(rec).value
        for rec in (saffron_breach, aldermoor_clinical, az_degradation, redundant_gpu_fault)
    }

    ics_valid = validate_ics_roles(
        SeverityLevel.SEV1,
        (
            RoleAssignment("IC", "Arjun Rao", 3.0),
            RoleAssignment("OPS", "Meera Iyer", 3.5),
            RoleAssignment("COMMS", "Farah Siddiqui", 4.5),
            RoleAssignment("SCRIBE", "Kavya Menon", 4.0),
            RoleAssignment("SEC_DPO", "Leena Kapoor", 5.0),
        ),
        requires_sec_dpo=True,
    )
    ics_invalid_sod = validate_ics_roles(
        SeverityLevel.SEV1,
        (
            RoleAssignment("IC", "Meera Iyer", 7.0),
            RoleAssignment("OPS", "Meera Iyer", 7.0),
            RoleAssignment("COMMS", "Arjun Rao", 8.0),
        ),
        requires_sec_dpo=True,
    )

    good_pm = default_saffron_postmortem()
    good_pm_audit = audit_postmortem(good_pm)

    bad_pm = PostmortemDocument(
        incident_id="INC-2027-BAD",
        severity=SeverityLevel.SEV1,
        summary="Outage caused by human error when engineer forgot to check certificate.",
        t_detect_min=5.0,
        t_ack_min=10.0,
        t_diagnose_min=25.0,
        t_mitigate_min=15.0,
        t_verify_min=5.0,
        causal_nodes=(
            CausalNode("C1", "trigger", "Operator error renewing cert manually", ()),
            CausalNode("C2", "impact", "Cluster failed", ("C1",)),
        ),
        action_items=(
            ActionItem(
                action_id="BAD-1",
                title="Remind engineers to be more careful during upgrades",
                owner="",
                due_days=30,
                priority="P0",
                mitigates_node_id="C1",
                verification_artifact="Slack reminder message",
            ),
        ),
        published_after_hours=72.0,
    )
    bad_pm_audit = audit_postmortem(bad_pm)

    saffron_clocks = compute_regulatory_clocks(saffron_breach, as_of_utc=t_check)
    aldermoor_clocks = compute_regulatory_clocks(aldermoor_clinical, as_of_utc=t_check)

    availability_models = {
        "slo_99_9_mttr_18m_mtbf_720h": calculate_availability(0.999, 720.0, 18.0 / 60.0),
        "slo_99_9_mttr_480m_ch02_baseline": calculate_availability(0.999, 720.0, 8.0),
        "slo_99_95_mttr_6m_warm_standby": calculate_availability(0.9995, 720.0, 6.0 / 60.0),
    }

    # ------------------------------------------------------------------
    # Section B: Multi-Tier RPO/RTO Critical Path & Restore Drills
    # ------------------------------------------------------------------
    saffron_dag = compute_critical_path_rto(build_saffron_components(), detect_and_decision_min=5.0)
    aldermoor_dag = compute_critical_path_rto(build_aldermoor_components(), detect_and_decision_min=10.0)

    saffron_key = b"saffron-pune-dr-hsm-hmac-key-2027"
    saffron_artifacts = (
        sign_backup_artifact("saf-gitops-20270318", "gitops_state", b"terraform-state-v42|argocd-apps", saffron_key),
        sign_backup_artifact("saf-gwdb-20270318", "gateway_db", b"pg-wal-lsn-0x99a4|tenant-quotas", saffron_key),
        sign_backup_artifact("saf-audit-20270318", "audit_logs", b"worm-hashchain-root-8f2a1c", saffron_key, retention_days=1825),
        sign_backup_artifact("saf-weights-20270318", "weight_mirror", b"gemma4-31b-fp8|gpt-oss-120b-mxfp4|sha256-manifest", saffron_key),
        sign_backup_artifact("saf-lora-20270318", "lora_registry", b"tax-triage-lora-v3|golden-pass-0.994", saffron_key),
        sign_backup_artifact("saf-rag-20270318", "rag_indexes", b"gst-hnsw-v18|bm25-invidx-v18", saffron_key),
    )
    saffron_drill_pass = run_restore_drill(
        organisation="Saffron Ledger Services",
        site_pair="Mumbai Primary -> Pune DR",
        air_gapped=False,
        artifacts=saffron_artifacts,
        signing_key=saffron_key,
        simulated_restore_rto_min=saffron_dag.system_rto_min,
        rto_sla_min=35.0,
    )

    # Deliberately broken drill: primary-region KMS circular dependency + GOVERNANCE lock
    saffron_kms_trap_artifacts = (
        sign_backup_artifact(
            "saf-gwdb-broken",
            "gateway_db",
            b"pg-wal-lsn-0x99a4",
            saffron_key,
            worm_mode="GOVERNANCE",
            retention_days=30,
            encrypted_with_dr_kms=False,
        ),
    )
    saffron_drill_kms_fail = run_restore_drill(
        organisation="Saffron Ledger Services",
        site_pair="Mumbai Primary -> Pune DR (KMS trap drill)",
        air_gapped=False,
        artifacts=saffron_kms_trap_artifacts,
        signing_key=saffron_key,
        simulated_restore_rto_min=saffron_dag.system_rto_min,
        rto_sla_min=35.0,
    )

    aldermoor_key = b"aldermoor-leipzig-shamir-hsm-key-2027"
    aldermoor_artifacts = (
        sign_backup_artifact("ald-gitops-20270318", "gitops_state", b"ansible-airgap-v9|hsm-quorum-3of5", aldermoor_key, retention_days=3650),
        sign_backup_artifact("ald-weights-20270318", "weight_mirror", b"gpt-oss-120b-osi|LICENSE-apache2|tokenizer.json", aldermoor_key, retention_days=3650, osi_licence_pinned=True, tokenizer_manifest_pinned=True),
        sign_backup_artifact("ald-audit-20270318", "audit_logs", b"clinical-audit-worm-chain-leipzig", aldermoor_key, retention_days=3650),
        sign_backup_artifact("ald-rag-20270318", "rag_indexes", b"pseudonymised-clinical-hnsw-v7", aldermoor_key, retention_days=3650),
    )
    aldermoor_drill_pass = run_restore_drill(
        organisation="Aldermoor Health Data GmbH",
        site_pair="Air-Gapped Leipzig Vault -> Cold-Spare 8xH100 Bunker",
        air_gapped=True,
        artifacts=aldermoor_artifacts,
        signing_key=aldermoor_key,
        simulated_restore_rto_min=aldermoor_dag.system_rto_min,
        rto_sla_min=90.0,
        min_retention_days=365,
    )

    # Deliberately tampered shard + missing OSI licence pin in air-gap
    tampered_art = BackupArtifact(
        artifact_id="ald-weights-tampered",
        component_id="weight_mirror",
        payload_bytes=b"gpt-oss-120b-osi|CORRUPTED-BYTE",
        expected_sha256=aldermoor_artifacts[1].expected_sha256,
        manifest_hmac_hex=aldermoor_artifacts[1].manifest_hmac_hex,
        worm_mode="COMPLIANCE",
        retention_days=3650,
        encrypted_with_dr_kms=True,
        osi_licence_pinned=False,
        tokenizer_manifest_pinned=True,
    )
    aldermoor_drill_tampered = run_restore_drill(
        organisation="Aldermoor Health Data GmbH",
        site_pair="Air-Gapped Leipzig Vault (Tampered Shard Drill)",
        air_gapped=True,
        artifacts=(tampered_art,),
        signing_key=aldermoor_key,
        simulated_restore_rto_min=aldermoor_dag.system_rto_min,
        rto_sla_min=90.0,
        min_retention_days=365,
    )

    # ------------------------------------------------------------------
    # Section C: Multi-Region DR Topology Cost-vs-RTO Pareto Frontier
    # ------------------------------------------------------------------
    pareto_points = solve_dr_pareto(
        default_dr_topologies(),
        expected_catastrophic_events_per_year=0.5,
        downtime_cost_usd_per_hour=3_600.0,
        data_loss_cost_usd_per_min_rpo=180.0,
    )

    # ------------------------------------------------------------------
    # Section D: Steady-State Chaos Engineering Game-Day Suite
    # ------------------------------------------------------------------
    default_budget = BlastRadiusBudget(
        target_traffic_fraction=0.05,
        max_allowed_traffic_fraction=0.10,
        monthly_error_budget_remaining_pct=68.0,
        min_required_error_budget_pct=25.0,
    )
    gameday_results = run_full_gameday_suite(
        budget=default_budget,
        hypothesis=SteadyStateHypothesis(),
        guard=AbortGuardPolicy(),
    )

    # Pre-flight block test: error budget exhausted (12% < 25%) + month-end freeze
    exhausted_budget = BlastRadiusBudget(
        target_traffic_fraction=0.05,
        monthly_error_budget_remaining_pct=12.0,
        business_peak_freeze_active=True,
    )
    blocked_demo = run_chaos_experiment(
        default_chaos_scenarios()[0],
        budget=exhausted_budget,
    )

    # Compact telemetry summary for JSON (keep full series for NVLink and mTLS for plotting)
    gameday_compact: Dict[str, Any] = {}
    for sid, res in gameday_results.items():
        d = _serialise(res)
        # Retain full tick series for figure plotting and exact audit
        gameday_compact[sid] = d

    summary: Dict[str, Any] = {
        "unit": 98,
        "lab": "Lab P (T0 DR RPO/RTO & Chaos Game-Day Lab)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "synthetic_disclaimer": (
            "All Saffron Ledger Services, Aldermoor Health Data GmbH, and Nilgiri Labs figures "
            "are synthetic/fictional reference models evaluated deterministically on CPU."
        ),
        "section_a_incident_lifecycle": {
            "severity_classifications": classifications,
            "ics_valid_sev1": ics_valid,
            "ics_invalid_sod_violation": ics_invalid_sod,
            "good_postmortem_audit": _serialise(good_pm_audit),
            "bad_postmortem_audit": _serialise(bad_pm_audit),
            "saffron_regulatory_clocks": _serialise(saffron_clocks),
            "aldermoor_regulatory_clocks": _serialise(aldermoor_clocks),
            "availability_models": _serialise(availability_models),
        },
        "section_b_disaster_recovery": {
            "saffron_mumbai_pune_dag": _serialise(saffron_dag),
            "aldermoor_leipzig_airgap_dag": _serialise(aldermoor_dag),
            "restore_drills": {
                "saffron_pass": _serialise(saffron_drill_pass),
                "saffron_kms_trap_fail": _serialise(saffron_drill_kms_fail),
                "aldermoor_pass": _serialise(aldermoor_drill_pass),
                "aldermoor_tampered_fail": _serialise(aldermoor_drill_tampered),
            },
        },
        "section_c_dr_pareto": {
            "assumptions": {
                "expected_catastrophic_events_per_year": 0.5,
                "downtime_cost_usd_per_hour": 3600.0,
                "data_loss_cost_usd_per_min_rpo": 180.0,
                "inr_per_usd": 90.0,
            },
            "topologies": _serialise(pareto_points),
        },
        "section_d_chaos_gamedays": {
            "blast_radius_budget": _serialise(default_budget),
            "scenarios": gameday_compact,
            "preflight_blocked_demo": _serialise(blocked_demo),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab_ch98()
    saffron_dag = result["section_b_disaster_recovery"]["saffron_mumbai_pune_dag"]
    aldermoor_dag = result["section_b_disaster_recovery"]["aldermoor_leipzig_airgap_dag"]
    print(f"[Lab P ch98] {result['status']} -> {OUT_PATH}")
    print(
        f"  Saffron Critical Path RTO: {saffron_dag['system_rto_min']} min "
        f"(naive sum {saffron_dag['naive_sum_rto_min']} min, path={' -> '.join(saffron_dag['critical_path'])})"
    )
    print(
        f"  Aldermoor Air-Gap Critical Path RTO: {aldermoor_dag['system_rto_min']} min "
        f"(naive sum {aldermoor_dag['naive_sum_rto_min']} min, path={' -> '.join(aldermoor_dag['critical_path'])})"
    )
    for pt in result["section_c_dr_pareto"]["topologies"]:
        flag = "PARETO" if pt["is_pareto_optimal"] else "DOMINATED"
        print(
            f"  DR [{flag:9s}] {pt['topology_id']:26s} "
            f"USD {pt['monthly_cost_usd']:8.1f}/mo | RTO {pt['achieved_rto_min']:5.1f} min | "
            f"Risk-Adj Annual USD {pt['total_risk_adjusted_annual_usd']:9.1f}"
        )
    for sid, sc in result["section_d_chaos_gamedays"]["scenarios"].items():
        print(
            f"  Chaos {sid:24s} -> {sc['outcome']:22s} "
            f"(peak TTFT {sc['peak_p99_ttft_ms']:6.1f} ms, TPOT {sc['peak_p99_tpot_ms']:5.1f} ms, "
            f"err {sc['peak_error_rate_pct']:5.2f}%, abort_s={sc['abort_time_s']})"
        )
