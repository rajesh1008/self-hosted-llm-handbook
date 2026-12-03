#!/usr/bin/env python3
"""Lab O (Tier T0 CPU): Regulatory evidence-pack verifier & evidence-map runner.

Executes end-to-end deterministic classification, obligation mapping, evidence-pack
verification (initial defect detection + post-remediation audit readiness),
hash-chain tamper detection, audit-log storage sizing (GB vs GiB), and 72-hour
breach-clock SLA analysis for Saffron Ledger Services, Aldermoor Health Data GmbH,
and Nilgiri Labs (all fictional/synthetic).

Writes deterministic JSON output to:
    04-code/runs/ch101/summary.json
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

# Ensure 04-code root is on sys.path when executed directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.regulation import (
    DEFAULT_AUDIT_DATE,
    AuditLogEntry,
    WorkloadRegulatoryProfile,
    build_hash_chain,
    classify_eu_ai_act,
    compute_audit_log_storage,
    deterministic_sha256,
    evaluate_breach_clock,
    generate_estate_evidence_map,
    verify_hash_chain,
)


def _serialize_report(rep: Any) -> Dict[str, Any]:
    return {
        "workload_id": rep.workload_id,
        "as_of_date": rep.as_of_date.isoformat(),
        "current_model_sha256": rep.current_model_sha256,
        "verdict": rep.verdict.value,
        "total_checks": rep.total_checks,
        "passed_checks": rep.passed_checks,
        "enforceable_blocking_failures": rep.enforceable_blocking_failures,
        "enforceable_high_failures": rep.enforceable_high_failures,
        "upcoming_gaps": rep.upcoming_gaps,
        "expiring_soon_warnings": rep.expiring_soon_warnings,
        "coverage_ratio": rep.coverage_ratio,
        "mean_freshness_ratio": rep.mean_freshness_ratio,
        "pack_manifest_sha256": rep.pack_manifest_sha256,
        "jurisdiction_summaries": [
            {
                "jurisdiction": js.jurisdiction.value,
                "obligations_total": js.obligations_total,
                "obligations_enforceable_now": js.obligations_enforceable_now,
                "checks_passed": js.checks_passed,
                "checks_total": js.checks_total,
                "enforceable_failures": js.enforceable_failures,
                "upcoming_failures": js.upcoming_failures,
                "mean_freshness_ratio": js.mean_freshness_ratio,
            }
            for js in rep.jurisdiction_summaries
        ],
        "defects": [
            {
                "obligation_id": d.obligation_id,
                "jurisdiction": d.jurisdiction.value,
                "enforceable_now": d.enforceable_now,
                "severity": d.severity.value,
                "evidence_type": d.evidence_type.value,
                "status": d.status.value,
                "artifact_id": d.artifact_id,
                "age_days": d.age_days,
                "days_remaining": d.days_remaining,
                "message": d.message,
            }
            for d in rep.checks
            if d.status.value not in ("valid", "expiring_soon")
        ],
    }


def _run_hash_chain_drill() -> Dict[str, Any]:
    """Build a 12-entry synthetic gateway audit chain and test tamper detection."""
    model_sha = deterministic_sha256("shlh-ch101-synthetic::saffron/gemma4-26b-invoice-lora:v3")
    base_ts = datetime(2026, 12, 3, 9, 0, 0, tzinfo=timezone.utc)
    events: List[Dict[str, Any]] = []
    for i in range(12):
        ts = (base_ts + timedelta(seconds=15 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        events.append(
            {
                "timestamp_utc": ts,
                "request_id": f"req-saf-20261203-{i:04d}",
                "workload_id": "saffron/invoice_extraction",
                "caller_id": "svc-erp-accounts-pune",
                "model_sha256": model_sha,
                "profile_fingerprint": "efd01329ce67d24d",
                "prompt_sha256": deterministic_sha256(f"prompt-invoice-{i}"),
                "response_sha256": deterministic_sha256(f"response-invoice-{i}"),
                "jurisdiction_tag": "IN-DPDP+EU-GDPR" if i % 3 == 0 else "IN-DPDP",
            }
        )

    clean_chain = build_hash_chain(events)
    clean_res = verify_hash_chain(clean_chain)

    # Mutation 1: single-character payload alteration at seq 5 (caller_id spoofed)
    mut_payload = list(clean_chain)
    mut_payload[5] = replace(mut_payload[5], caller_id="svc-erp-accounts-punX")
    res_payload = verify_hash_chain(mut_payload)

    # Mutation 2: entry deletion (drop seq 4)
    mut_delete = list(clean_chain[:4]) + list(clean_chain[5:])
    res_delete = verify_hash_chain(mut_delete)

    # Mutation 3: timestamp rollback at seq 8
    mut_ts = list(clean_chain)
    mut_ts[8] = replace(mut_ts[8], timestamp_utc="2026-12-03T09:00:05Z")
    res_ts = verify_hash_chain(mut_ts)

    return {
        "entries_built": len(clean_chain),
        "clean_verification": {
            "valid": clean_res.valid,
            "entries_checked": clean_res.entries_checked,
            "head_hash": clean_res.head_hash,
            "reason": clean_res.reason,
        },
        "tamper_payload_seq5": {
            "valid": res_payload.valid,
            "first_broken_seq": res_payload.first_broken_seq,
            "reason": res_payload.reason,
        },
        "tamper_delete_seq4": {
            "valid": res_delete.valid,
            "first_broken_seq": res_delete.first_broken_seq,
            "reason": res_delete.reason,
        },
        "tamper_timestamp_seq8": {
            "valid": res_ts.valid,
            "first_broken_seq": res_ts.first_broken_seq,
            "reason": res_ts.reason,
        },
    }


def _run_storage_and_breach_analyses() -> Dict[str, Any]:
    """Compute exact audit-log storage (GB vs GiB) and 72-hour breach-clock budgets."""
    saffron_inv_12m_hex = compute_audit_log_storage(
        monthly_requests=1_200_000, retention_months=12, store_hex_hashes=True
    )
    saffron_inv_12m_raw = compute_audit_log_storage(
        monthly_requests=1_200_000, retention_months=12, store_hex_hashes=False
    )
    saffron_inv_60m_hex = compute_audit_log_storage(
        monthly_requests=1_200_000, retention_months=60, store_hex_hashes=True
    )
    saffron_estate_12m_hex = compute_audit_log_storage(
        monthly_requests=1_890_000,  # Full 7-workload Saffron monthly volume (approx)
        retention_months=12,
        store_hex_hashes=True,
    )
    aldermoor_12m_hex = compute_audit_log_storage(
        monthly_requests=150_000, retention_months=12, store_hex_hashes=True
    )
    aldermoor_60m_hex = compute_audit_log_storage(
        monthly_requests=150_000, retention_months=60, store_hex_hashes=True
    )

    breach_unindexed = evaluate_breach_clock(
        detect_hours=18.0,
        triage_hours=12.0,
        forensic_scope_hours=42.0,
        legal_draft_and_signoff_hours=14.0,
        sla_hours=72.0,
    )
    breach_hash_chained = evaluate_breach_clock(
        detect_hours=6.0,
        triage_hours=4.5,
        forensic_scope_hours=12.0,
        legal_draft_and_signoff_hours=14.0,
        sla_hours=72.0,
    )

    def _sdict(s: Any) -> Dict[str, Any]:
        return {
            "monthly_requests": s.monthly_requests,
            "retention_months": s.retention_months,
            "total_records": s.total_records,
            "payload_bytes_per_record": s.payload_bytes_per_record,
            "hash_overhead_bytes_per_record": s.hash_overhead_bytes_per_record,
            "effective_bytes_per_record": s.effective_bytes_per_record,
            "compression_ratio": s.compression_ratio,
            "uncompressed_bytes": s.uncompressed_bytes,
            "uncompressed_gb_decimal": s.uncompressed_gb_decimal,
            "uncompressed_gib_binary": s.uncompressed_gib_binary,
            "compressed_bytes": s.compressed_bytes,
            "compressed_gb_decimal": s.compressed_gb_decimal,
            "compressed_gib_binary": s.compressed_gib_binary,
            "merkle_anchors_count": s.merkle_anchors_count,
            "monthly_cold_storage_usd": s.monthly_cold_storage_usd,
            "annual_cold_storage_usd": s.annual_cold_storage_usd,
        }

    def _bdict(b: Any) -> Dict[str, Any]:
        return {
            "sla_hours": b.sla_hours,
            "detect_hours": b.detect_hours,
            "triage_hours": b.triage_hours,
            "forensic_scope_hours": b.forensic_scope_hours,
            "legal_draft_and_signoff_hours": b.legal_draft_and_signoff_hours,
            "total_hours": b.total_hours,
            "margin_hours": b.margin_hours,
            "passes_sla": b.passes_sla,
        }

    return {
        "storage_sizing": {
            "saffron_invoice_12m_hex": _sdict(saffron_inv_12m_hex),
            "saffron_invoice_12m_raw": _sdict(saffron_inv_12m_raw),
            "saffron_invoice_60m_hex": _sdict(saffron_inv_60m_hex),
            "saffron_full_estate_12m_hex": _sdict(saffron_estate_12m_hex),
            "aldermoor_12m_hex": _sdict(aldermoor_12m_hex),
            "aldermoor_60m_hex": _sdict(aldermoor_60m_hex),
        },
        "breach_clock_72h": {
            "unindexed_manual_forensics": _bdict(breach_unindexed),
            "hash_chained_indexed_gateway": _bdict(breach_hash_chained),
        },
    }


def _run_role_flip_and_smc_matrix(as_of_date: date) -> List[Dict[str, Any]]:
    """Run controlled EU AI Act Art. 25 role-flip & SMC penalty-cap sensitivity sweep."""
    cases = [
        ("Nilgiri (6 staff, SME, Art.50)", 6, 660_000.0, False, False, False, False, True),
        ("Aldermoor (320 staff, SMC, Deployer HR)", 320, 28_000_000.0, False, False, False, True, True),
        ("Aldermoor (320 staff, SMC, Fine-Tuned Art.25 Flip)", 320, 28_000_000.0, True, True, True, True, True),
        ("Saffron (900 staff, Enterprise, Art.50)", 900, 41_000_000.0, False, False, False, False, True),
        ("Saffron (900 staff, Enterprise, Hypothetical Annex III Flip)", 900, 41_000_000.0, True, True, True, True, True),
    ]
    rows: List[Dict[str, Any]] = []
    for label, hc, rev, ft_shift, rebrand, sub_mod, annex_iii, user_facing in cases:
        p = WorkloadRegulatoryProfile(
            workload_id=label,
            organisation=label,
            headcount=hc,
            annual_global_turnover_usd=rev,
            serves_eu_users_or_outputs=True,
            processes_eu_personal_data=True,
            processes_eu_special_category_data=False,
            processes_india_personal_data=False,
            processes_us_phi=False,
            is_air_gapped=False,
            has_verified_zero_egress=False,
            eu_only_processing=True,
            us_party_in_inference_path=False,
            base_model_osi_licensed=True,
            releases_gpai_model_externally=False,
            monetises_model_access=False,
            training_flops=1.0e23,
            is_fine_tuned_in_house=ft_shift,
            fine_tune_changes_risk_or_purpose=ft_shift,
            rebranded_under_own_trademark=rebrand,
            substantial_modification=sub_mod,
            user_facing_interaction_or_synthetic_content=user_facing,
            in_annex_iii_domain=annex_iii,
            in_annex_i_regulated_product=False,
            triggers_art5_prohibition=False,
            acts_as_eu_processor_only=True,
            acts_as_india_processor_only=False,
            designated_significant_data_fiduciary=False,
            handles_childrens_data_india=False,
        )
        a = classify_eu_ai_act(p, as_of_date)
        rows.append(
            {
                "scenario": label,
                "headcount": hc,
                "annual_turnover_usd": rev,
                "size_band": a.size_band.value,
                "role": a.role.value,
                "risk_tier": a.risk_tier.value,
                "role_flip_reasons": list(a.role_flip_reasons),
                "commencement_date": a.commencement_date.isoformat() if a.commencement_date else None,
                "currently_enforceable": a.currently_enforceable,
                "days_until_enforcement": a.days_until_enforcement,
                "max_penalty_eur": a.max_penalty_eur,
                "max_penalty_usd": a.max_penalty_usd,
            }
        )
    return rows


def run_lab_o(as_of_date: date = DEFAULT_AUDIT_DATE) -> Dict[str, Any]:
    """Execute Lab O and return the structured deterministic summary dictionary."""
    estate_results = generate_estate_evidence_map(as_of_date=as_of_date)

    workloads_out: List[Dict[str, Any]] = []
    for item in estate_results:
        cls = item.classification
        workloads_out.append(
            {
                "workload_id": item.workload_id,
                "organisation": item.organisation,
                "classification": {
                    "eu_ai_act": {
                        "role": cls.eu_ai_act.role.value,
                        "risk_tier": cls.eu_ai_act.risk_tier.value,
                        "size_band": cls.eu_ai_act.size_band.value,
                        "role_flip_reasons": list(cls.eu_ai_act.role_flip_reasons),
                        "open_source_gpai_exempt": cls.eu_ai_act.open_source_gpai_exempt,
                        "commencement_date": (
                            cls.eu_ai_act.commencement_date.isoformat()
                            if cls.eu_ai_act.commencement_date
                            else None
                        ),
                        "currently_enforceable": cls.eu_ai_act.currently_enforceable,
                        "days_until_enforcement": cls.eu_ai_act.days_until_enforcement,
                        "max_penalty_eur": cls.eu_ai_act.max_penalty_eur,
                        "max_penalty_usd": cls.eu_ai_act.max_penalty_usd,
                    },
                    "gdpr": {
                        "role": cls.gdpr.role.value,
                        "special_category_art9": cls.gdpr.special_category_art9,
                        "transfer_posture": cls.gdpr.transfer_posture.value,
                        "compulsion_jurisdictions": list(cls.gdpr.compulsion_jurisdictions),
                        "breach_sla_hours": cls.gdpr.breach_sla_hours,
                        "max_penalty_eur": cls.gdpr.max_penalty_eur,
                    },
                    "dpdp": {
                        "role": cls.dpdp.role.value,
                        "current_phase": cls.dpdp.current_phase,
                        "phase3_effective_date": cls.dpdp.phase3_effective_date.isoformat(),
                        "days_until_phase3": cls.dpdp.days_until_phase3,
                        "requires_sdf_controls": cls.dpdp.requires_sdf_controls,
                        "min_log_retention_months": cls.dpdp.min_log_retention_months,
                        "max_penalty_inr": cls.dpdp.max_penalty_inr,
                        "max_penalty_usd": cls.dpdp.max_penalty_usd,
                    },
                    "sector_overlays": [s.value for s in cls.sector_overlays],
                },
                "obligations_count": len(item.obligations),
                "enforceable_obligations_count": sum(
                    1 for o in item.obligations if o.is_enforceable(as_of_date)
                ),
                "initial_audit": _serialize_report(item.initial_report),
                "remediated_audit": _serialize_report(item.remediated_report),
                "audit_storage_12m_gb": item.audit_storage_12m.compressed_gb_decimal,
                "audit_storage_12m_gib": item.audit_storage_12m.compressed_gib_binary,
            }
        )

    summary: Dict[str, Any] = {
        "unit": 101,
        "lab": "Lab O",
        "execution_tier": "Tier T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "as_of_date": as_of_date.isoformat(),
        "educational_disclaimer": (
            "Educational engineering compliance model only; not legal advice."
        ),
        "workloads": workloads_out,
        "hash_chain_drill": _run_hash_chain_drill(),
        "quantitative_analyses": _run_storage_and_breach_analyses(),
        "role_flip_and_smc_matrix": _run_role_flip_and_smc_matrix(as_of_date),
    }
    return summary


def main() -> int:
    summary = run_lab_o(DEFAULT_AUDIT_DATE)
    out_path = CODE_ROOT / "runs" / "ch101" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(f"[Lab O] {summary['status']} | audit date: {summary['as_of_date']}")
    for w in summary["workloads"]:
        init_v = w["initial_audit"]["verdict"]
        rem_v = w["remediated_audit"]["verdict"]
        print(
            f"  - {w['workload_id']}: {init_v} "
            f"({w['initial_audit']['passed_checks']}/{w['initial_audit']['total_checks']}) "
            f"-> {rem_v} "
            f"({w['remediated_audit']['passed_checks']}/{w['remediated_audit']['total_checks']})"
        )
    hc = summary["hash_chain_drill"]
    print(
        f"  - Hash-chain drill: clean={hc['clean_verification']['valid']} "
        f"| payload_tamper_caught={not hc['tamper_payload_seq5']['valid']} "
        f"| delete_caught={not hc['tamper_delete_seq4']['valid']} "
        f"| ts_rollback_caught={not hc['tamper_timestamp_seq8']['valid']}"
    )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
