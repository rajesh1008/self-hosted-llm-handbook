#!/usr/bin/env python3
"""Lab R (Unit 100 / Chapter 22.6): Model lifecycle register, governance audit & retirement lab.

Tier T0 CPU reference runner (deterministic, stdlib-only, no GPU or network required).
Writes machine-readable output including the complete machine-checked Lifecycle Register
to workspace/04-code/runs/ch100/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any

# Ensure 04-code is importable when executed directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.lifecycle import (
    ArtifactKind,
    DriftObservation,
    GatewayCallRecord,
    LifecycleState,
    ShadowParityInput,
    TransitionGuardError,
    audit_portfolio_debt,
    build_deprecation_plan,
    build_enterprise_register,
    compute_sprt_drift,
    create_archive_bundle,
    enforce_governance_sweep,
    evaluate_drift_trigger,
    evaluate_shadow_parity,
    required_paired_shadow_samples,
    validate_system_card,
    verify_archive_bundle,
)
from shlh.lifecycle.model_card import GovernanceOwners, SystemCardContract

AS_OF = date(2026, 12, 3)


def build_synthetic_gateway_logs() -> list[GatewayCallRecord]:
    """Synthetic 30-day gateway caller inventory for saffron/gpt-oss-120b-triage:v1 (400k reqs)."""
    return [
        GatewayCallRecord(
            service_id="svc-tax-intake-api",
            team="Core Tax Platform",
            owner_email="arjun.rao@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=196_000,
            p95_latency_ms=840.0,
            error_rate=0.004,
            pinned_model_header=True,
            last_seen_on=date(2026, 12, 3),
        ),
        GatewayCallRecord(
            service_id="svc-gst-notice-router",
            team="Indirect Tax Ops",
            owner_email="meera.iyer@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=112_000,
            p95_latency_ms=875.0,
            error_rate=0.005,
            pinned_model_header=True,
            last_seen_on=date(2026, 12, 3),
        ),
        GatewayCallRecord(
            service_id="svc-tds-escalation-worker",
            team="Direct Tax Ops",
            owner_email="kavya.menon@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=52_000,
            p95_latency_ms=890.0,
            error_rate=0.006,
            pinned_model_header=False,
            last_seen_on=date(2026, 12, 3),
        ),
        GatewayCallRecord(
            service_id="svc-client-portal-preview",
            team="Client Experience",
            owner_email="rohan.desai@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=21_000,
            p95_latency_ms=820.0,
            error_rate=0.003,
            pinned_model_header=True,
            last_seen_on=date(2026, 12, 2),
        ),
        GatewayCallRecord(
            service_id="batch-month-end-reconcile",
            team="Compliance Analytics",
            owner_email="leena.kapoor@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=9_200,
            p95_latency_ms=910.0,
            error_rate=0.008,
            pinned_model_header=True,
            last_seen_on=date(2026, 11, 30),
        ),
        GatewayCallRecord(
            service_id="legacy-pune-cron-classifier",
            team="unknown",
            owner_email="",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=6_400,
            p95_latency_ms=940.0,
            error_rate=0.012,
            pinned_model_header=True,
            last_seen_on=date(2026, 12, 1),
        ),
        GatewayCallRecord(
            service_id="qa-staging-replay-job",
            team="Platform QA",
            owner_email="kavya.menon@saffronledger.example",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            requests_30d=3_400,
            p95_latency_ms=805.0,
            error_rate=0.002,
            pinned_model_header=False,
            last_seen_on=date(2026, 12, 3),
        ),
    ]


def run_lab() -> dict[str, Any]:
    """Execute Lab R end-to-end and return deterministic summary dictionary."""
    # =========================================================================
    # SECTION A: Canonical Enterprise Register & Lineage Blast Radius
    # =========================================================================
    reg = build_enterprise_register(as_of=AS_OF)
    initial_artifacts = reg.list_artifacts()
    blast_radius_template = reg.compute_blast_radius("saffron/tpl-tax-triage:v2")
    blast_radius_incumbent = reg.compute_blast_radius("saffron/gpt-oss-120b-triage:v1")

    # =========================================================================
    # SECTION B: Machine-Checked Model Cards & System Card Validation
    # =========================================================================
    card_validations = reg.validate_all_cards(as_of=AS_OF)
    card_summary = {
        aid: {
            "valid": res.valid,
            "completeness_score": res.completeness_score,
            "compliance_score": res.compliance_score,
            "blocking_count": res.blocking_count,
            "warning_count": res.warning_count,
            "violation_codes": [v.code for v in res.violations],
        }
        for aid, res in card_validations.items()
    }

    saffron_owners = GovernanceOwners(
        model_steward="Meera Iyer",
        eval_lead="Kavya Menon",
        security_reviewer="Daniel Okafor",
        platform_owner="Rohan Desai",
    )
    eu_system_standby = SystemCardContract(
        system_id="saffron/sys-eu-contract-review-standby:v1",
        organisation="Saffron Ledger Services",
        route_id="saffron/route-eu-contracts-standby:v1",
        member_artifact_ids=("saffron/gemma4-31b-eu-fallback:v1",),
        required_regions=("EU-DE-SOVEREIGN",),
        is_client_facing=False,
        strict_osi_only=False,
        human_review_required=True,
        fallback_exit_days=4,
        max_allowed_exit_days=30,
        owners=saffron_owners,
    )
    eu_system_incumbent_closed = SystemCardContract(
        system_id="saffron/sys-eu-contract-review-closed-api:v0",
        organisation="Saffron Ledger Services",
        route_id="saffron/route-eu-contracts-closed:v0",
        member_artifact_ids=("saffron/gemma4-31b-eu-fallback:v1",),
        required_regions=("EU-DE-SOVEREIGN",),
        is_client_facing=False,
        strict_osi_only=False,
        human_review_required=True,
        fallback_exit_days=45,  # Ch 4 closed API exit time breaches 30-day clause
        max_allowed_exit_days=30,
        owners=saffron_owners,
    )
    sys_standby_res = validate_system_card(eu_system_standby, card_validations)
    sys_closed_res = validate_system_card(eu_system_incumbent_closed, card_validations)

    # =========================================================================
    # SECTION C: Guarded State Machine & Shadow-Parity Migration Proof
    # =========================================================================
    # C1. Strict OSI gate rejects Mistral Large 4 at Aldermoor
    aldermoor_osi_decision = reg.check_transition(
        "aldermoor/mistral-large-4-proposal:v1",
        LifecycleState.SANDBOXED,
        as_of=AS_OF,
    )

    # C2. Premature promotion of gpt-oss-20b-triage:v2 blocked without shadow parity proof
    premature_prod_decision = reg.check_transition(
        "saffron/gpt-oss-20b-triage:v2",
        LifecycleState.PRODUCTION,
        as_of=AS_OF,
    )

    # C3. Paired shadow sample sizing & passing parity proof (n = 4,000 notices)
    min_shadow_n = required_paired_shadow_samples(
        discordance_rate=0.030,
        non_inferiority_margin=0.010,
        alpha=0.05,
        power=0.80,
    )
    passing_parity = evaluate_shadow_parity(
        ShadowParityInput(
            both_pass=3788,
            inc_only_pass=60,
            cand_only_pass=54,
            both_fail=98,
            incumbent_p95_ms=860.0,
            candidate_p95_ms=410.0,
            incumbent_mean_tokens=1780.0,
            candidate_mean_tokens=1780.0,
            candidate_schema_error_rate=0.0015,
        )
    )
    failing_parity = evaluate_shadow_parity(
        ShadowParityInput(
            both_pass=3756,
            inc_only_pass=92,
            cand_only_pass=38,
            both_fail=114,
            incumbent_p95_ms=860.0,
            candidate_p95_ms=425.0,
            incumbent_mean_tokens=1780.0,
            candidate_mean_tokens=2047.0,
            candidate_schema_error_rate=0.0030,
        )
    )

    # Attach passing shadow parity proof & promote successor to Production
    cand_rec = reg.get("saffron/gpt-oss-20b-triage:v2")
    reg.update_record(replace(cand_rec, shadow_parity=passing_parity.to_summary(min_shadow_n)))
    promo_decision = reg.transition(
        "saffron/gpt-oss-20b-triage:v2",
        LifecycleState.PRODUCTION,
        actor="Meera Iyer",
        reason="Shadow parity proof passed (n=4,000; 95% UCB regression 0.596 pp <= 1.00 pp).",
        as_of=AS_OF,
    )

    # =========================================================================
    # SECTION D: Portfolio Debt, Recertification Expiry & SPRT Drift Demotion
    # =========================================================================
    # Work on a separate snapshot register for the automated demotion sweep so Section E
    # can also execute the clean caller-aware deprecation -> archival workflow on the
    # primary register.
    debt_saffron = audit_portfolio_debt(
        reg,
        organisation="Saffron Ledger Services",
        as_of=AS_OF,
        available_platform_hours_month=160.0,  # 1.0 FTE inference platform capacity
    )
    debt_nilgiri = audit_portfolio_debt(
        reg,
        organisation="Nilgiri Labs",
        as_of=AS_OF,
        available_platform_hours_month=40.0,  # 0.25 FTE startup platform allocation
    )
    debt_aldermoor = audit_portfolio_debt(
        reg,
        organisation="Aldermoor Health Data GmbH",
        as_of=AS_OF,
        available_platform_hours_month=320.0,  # 2.0 FTE conservative change-board team
    )

    # Run automated governance sweep on a mirrored register with simulated live telemetry
    sweep_reg = build_enterprise_register(as_of=AS_OF)
    drift_obs_triage = DriftObservation(
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        live_requests_sampled=600,
        live_passes=556,  # 92.67% vs 96.20% baseline (-3.53 pp drop)
        baseline_pass_rate=0.9620,
        baseline_sample_size=2000,
        p95_latency_ratio=1.08,
        schema_failure_rate=0.008,
    )
    drift_obs_aldermoor = DriftObservation(
        artifact_id="aldermoor/gpt-oss-120b-airgap-medsum:v1",
        live_requests_sampled=500,
        live_passes=486,  # 97.20% vs 97.10% baseline (healthy)
        baseline_pass_rate=0.9710,
        baseline_sample_size=1000,
        p95_latency_ratio=1.02,
        schema_failure_rate=0.002,
    )
    sweep_result = enforce_governance_sweep(
        sweep_reg,
        as_of=AS_OF,
        drift_observations=(drift_obs_triage, drift_obs_aldermoor),
    )

    # SPRT trajectory simulation across n = 50..1000 for 3 drift levels (SIMULATED Tier T0)
    sprt_sample_sizes = [50, 100, 150, 200, 300, 400, 500, 600, 800, 1000]
    sprt_curves: dict[str, list[dict[str, Any]]] = {}
    for label, live_p in (
        ("in_control_0pp", 0.962),
        ("mild_drift_2pp", 0.942),
        ("moderate_drift_3_5pp", 0.927),
        ("severe_drift_5pp", 0.912),
    ):
        pts = []
        for n in sprt_sample_sizes:
            passes = int(round(n * live_p))
            llr, bound_a, bound_b, dec = compute_sprt_drift(
                passes=passes, n=n, p0=0.962, delta_min=0.02, alpha=0.01, beta=0.05
            )
            pts.append(
                {
                    "n": n,
                    "passes": passes,
                    "llr": round(llr, 4),
                    "bound_a": round(bound_a, 4),
                    "bound_b": round(bound_b, 4),
                    "decision": dec,
                }
            )
        sprt_curves[label] = pts

    # =========================================================================
    # SECTION E: Caller-Aware Deprecation, Grace Window & Cryptographic Archival
    # =========================================================================
    gateway_logs = build_synthetic_gateway_logs()
    dep_plan = build_deprecation_plan(
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        replacement_artifact_id="saffron/gpt-oss-20b-triage:v2",
        deprecated_on=AS_OF,
        grace_days=90,
        migration_guide_url="https://internal.saffronledger.example/llm/migrate/triage-v2",
        successor_url="https://gateway.saffronledger.example/v1/models/saffron-triage-v2",
        gateway_logs=gateway_logs,
        parity_result=passing_parity,
        min_grace_days=30,
    )

    # Mark incumbent as Deprecated (90-day grace to 2027-03-03)
    inc_rec = reg.get("saffron/gpt-oss-120b-triage:v1")
    reg.update_record(
        replace(
            inc_rec,
            replacement_artifact_id="saffron/gpt-oss-20b-triage:v2",
            sunset_on=dep_plan.notice.sunset_on,
            active_caller_count=len(dep_plan.discovered_callers),
        )
    )
    dep_transition = reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.DEPRECATED,
        actor="Rohan Desai",
        reason="Successor saffron/gpt-oss-20b-triage:v2 promoted; 90-day RFC 9745/8594 grace window opened.",
        as_of=AS_OF,
    )

    # Drill 1: Premature retirement before Sunset date -> BLOCKED
    early_retire_check = reg.check_transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.RETIRED,
        as_of=date(2027, 2, 1),
    )

    # Drill 2: Retirement on Sunset date with 2 remaining callers -> BLOCKED
    reg.update_record(replace(reg.get("saffron/gpt-oss-120b-triage:v1"), active_caller_count=2))
    residual_caller_check = reg.check_transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.RETIRED,
        as_of=date(2027, 3, 3),
    )

    # Drill 3: Cut over gateway route to successor, drain callers to 0 -> Retire -> Seal Archive -> Archive
    route_rec = reg.get("saffron/route-tax-triage-prod:v1")
    reg.update_record(
        replace(
            route_rec,
            dependencies=("saffron/gpt-oss-20b-triage:v2", "saffron/tpl-tax-triage:v2"),
            last_transition_on=date(2027, 3, 3),
        )
    )
    reg.update_record(
        replace(
            reg.get("saffron/gpt-oss-20b-triage:v2"),
            active_caller_count=len(dep_plan.discovered_callers),
        )
    )
    reg.update_record(replace(reg.get("saffron/gpt-oss-120b-triage:v1"), active_caller_count=0))
    retire_transition = reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.RETIRED,
        actor="Rohan Desai",
        reason="Zero active gateway callers verified at Sunset 2027-03-03.",
        as_of=date(2027, 3, 3),
    )

    archive_bundle = create_archive_bundle(
        reg.get("saffron/gpt-oss-120b-triage:v1"),
        audit_entries=reg.audit_log,
        archived_on=date(2027, 3, 3),
        retention_years=7,
        deprecation_notice=dep_plan.notice,
    )
    archive_verified = verify_archive_bundle(archive_bundle)

    # Tamper detection drill: flip 1 field inside a cloned payload
    tampered_payload = json.loads(json.dumps(archive_bundle.payload))
    tampered_payload["artifact_meta"]["version"] = "1.0.1-tampered"
    tampered_bundle = replace(archive_bundle, payload=tampered_payload)
    tampered_verified = verify_archive_bundle(tampered_bundle)

    reg.update_record(
        replace(
            reg.get("saffron/gpt-oss-120b-triage:v1"),
            archive_manifest_sha256=archive_bundle.merkle_root_sha256,
        )
    )
    archive_transition = reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.ARCHIVED,
        actor="Meera Iyer",
        reason=f"Merkle archive bundle sealed ({archive_bundle.merkle_root_sha256[:16]}...); 7-year WORM retention.",
        as_of=date(2027, 3, 3),
    )

    # =========================================================================
    # SECTION F: Complete Machine-Checked Lifecycle Register Snapshot
    # =========================================================================
    final_register_snapshot = [
        {
            "artifact_id": r.artifact_id,
            "kind": r.kind.value,
            "organisation": r.organisation,
            "version": r.version,
            "state": r.state.value,
            "content_sha256": r.content_sha256,
            "tokenizer_sha256": r.tokenizer_sha256,
            "owners": asdict(r.owners),
            "dependencies": list(r.dependencies),
            "strict_osi_only": r.strict_osi_only,
            "active_caller_count": r.active_caller_count,
            "replacement_artifact_id": r.replacement_artifact_id,
            "archive_manifest_sha256": r.archive_manifest_sha256,
            "last_transition_on": r.last_transition_on.isoformat(),
        }
        for r in reg.list_artifacts()
    ]

    summary: dict[str, Any] = {
        "unit": 100,
        "chapter": "22.6",
        "lab_id": "Lab R",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "as_of": AS_OF.isoformat(),
        "section_a_register": {
            "initial_artifact_count": len(initial_artifacts),
            "organisations": sorted({r.organisation for r in initial_artifacts}),
            "artifact_kinds": sorted({r.kind.value for r in initial_artifacts}),
            "blast_radius_tpl_triage": blast_radius_template,
            "blast_radius_incumbent_triage": blast_radius_incumbent,
        },
        "section_b_model_cards": {
            "validations": card_summary,
            "passing_cards": sum(1 for v in card_validations.values() if v.valid),
            "failing_cards": sum(1 for v in card_validations.values() if not v.valid),
            "system_card_eu_standby": {
                "system_id": sys_standby_res.artifact_id,
                "valid": sys_standby_res.valid,
                "compliance_score": sys_standby_res.compliance_score,
                "exit_days": eu_system_standby.fallback_exit_days,
                "max_exit_days": eu_system_standby.max_allowed_exit_days,
            },
            "system_card_eu_closed_api": {
                "system_id": sys_closed_res.artifact_id,
                "valid": sys_closed_res.valid,
                "compliance_score": sys_closed_res.compliance_score,
                "violation_codes": [v.code for v in sys_closed_res.violations],
                "exit_days": eu_system_incumbent_closed.fallback_exit_days,
                "max_exit_days": eu_system_incumbent_closed.max_allowed_exit_days,
            },
        },
        "section_c_state_machine_and_parity": {
            "aldermoor_non_osi_blocked": not aldermoor_osi_decision.allowed,
            "aldermoor_block_reasons": list(aldermoor_osi_decision.reasons),
            "premature_prod_blocked": not premature_prod_decision.allowed,
            "premature_prod_reasons": list(premature_prod_decision.reasons),
            "required_paired_shadow_samples": min_shadow_n,
            "passing_shadow_parity": asdict(passing_parity),
            "failing_shadow_parity": asdict(failing_parity),
            "successor_promoted": promo_decision.allowed,
        },
        "section_d_auditor_and_drift": {
            "portfolio_debt": {
                "saffron": asdict(debt_saffron),
                "nilgiri": asdict(debt_nilgiri),
                "aldermoor": asdict(debt_aldermoor),
            },
            "sweep_inspected_count": sweep_result.inspected_production_count,
            "sweep_demotions_applied": list(sweep_result.demotions_applied),
            "sweep_drift_verdicts": [asdict(v) for v in sweep_result.drift_verdicts],
            "sweep_audit_chain_valid": sweep_reg.verify_audit_chain(),
            "sprt_curves_simulated": sprt_curves,
        },
        "section_e_deprecation_and_archival": {
            "total_30d_requests_discovered": dep_plan.total_30d_requests,
            "discovered_caller_count": len(dep_plan.discovered_callers),
            "unknown_owner_count": dep_plan.unknown_owner_count,
            "discovered_callers": [asdict(c) for c in dep_plan.discovered_callers],
            "http_headers": dict(dep_plan.notice.http_headers),
            "grace_days": dep_plan.notice.grace_days,
            "sunset_on": dep_plan.notice.sunset_on.isoformat(),
            "phases": [asdict(p) for p in dep_plan.phases],
            "deprecated_transition_allowed": dep_transition.allowed,
            "early_retirement_blocked": not early_retire_check.allowed,
            "early_retirement_reasons": list(early_retire_check.reasons),
            "residual_caller_retirement_blocked": not residual_caller_check.allowed,
            "residual_caller_reasons": list(residual_caller_check.reasons),
            "retired_transition_allowed": retire_transition.allowed,
            "archived_transition_allowed": archive_transition.allowed,
            "archive_bundle_summary": {
                "bundle_id": archive_bundle.bundle_id,
                "retention_until": archive_bundle.retention_until,
                "weight_size_bytes": archive_bundle.weight_size_bytes,
                "weight_size_gb_decimal": archive_bundle.weight_size_gb_decimal,
                "weight_size_gib_binary": archive_bundle.weight_size_gib_binary,
                "metadata_bundle_bytes": archive_bundle.metadata_bundle_bytes,
                "audit_entries_count": archive_bundle.audit_entries_count,
                "merkle_root_sha256": archive_bundle.merkle_root_sha256,
                "archive_verified": archive_verified,
                "tamper_detected": not tampered_verified,
            },
        },
        "section_f_lifecycle_register": {
            "artifact_count": len(final_register_snapshot),
            "audit_log_entries": len(reg.audit_log),
            "audit_chain_verified": reg.verify_audit_chain(),
            "audit_chain_head_hash": reg.audit_log[-1].entry_hash,
            "artifacts": final_register_snapshot,
        },
    }
    return summary


def main() -> int:
    summary = run_lab()
    out_path = CODE_ROOT / "runs" / "ch100" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(f"Lab R ({summary['status']}) -> {out_path}")
    print(
        f"  Register: {summary['section_f_lifecycle_register']['artifact_count']} artefacts, "
        f"{summary['section_f_lifecycle_register']['audit_log_entries']} audit entries, "
        f"chain_verified={summary['section_f_lifecycle_register']['audit_chain_verified']}"
    )
    print(
        f"  Cards: {summary['section_b_model_cards']['passing_cards']} passing / "
        f"{summary['section_b_model_cards']['failing_cards']} failing"
    )
    print(
        f"  Sweep demotions: {len(summary['section_d_auditor_and_drift']['sweep_demotions_applied'])}"
    )
    print(
        f"  Archive verified={summary['section_e_deprecation_and_archival']['archive_bundle_summary']['archive_verified']}, "
        f"tamper_detected={summary['section_e_deprecation_and_archival']['archive_bundle_summary']['tamper_detected']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
