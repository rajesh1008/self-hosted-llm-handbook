"""Comprehensive test suite for Unit 100 (shlh.lifecycle & Lab R).

Covers:
- Canonical register state machine, dependency blast radius & hash-chained audit log
- Machine-checked Model Card & System Card contract validation and cryptographic signing
- Recertification-expiry & SPRT / Z-test drift-triggered demotion math and edge cases
- Caller discovery, McNemar paired shadow parity, RFC 9745/8594 headers & Merkle archival
- End-to-end Lab R execution and summary.json invariants
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.lifecycle import (
    ArtifactKind,
    ArtifactRecord,
    CallerTier,
    DemotionAction,
    DriftObservation,
    EvalReceipt,
    GatewayCallRecord,
    GovernanceOwners,
    LicenceObligation,
    LifecycleRegister,
    LifecycleState,
    ModelCardContract,
    RecertificationStatus,
    RedTeamReceipt,
    ResidencyClearance,
    ShadowParityInput,
    SystemCardContract,
    TransitionGuardError,
    audit_portfolio_debt,
    build_deprecation_headers,
    build_deprecation_plan,
    build_enterprise_register,
    compute_sprt_drift,
    create_archive_bundle,
    discover_gateway_callers,
    enforce_governance_sweep,
    evaluate_drift_trigger,
    evaluate_recertification_status,
    evaluate_shadow_parity,
    required_paired_shadow_samples,
    sha256_hex,
    sign_payload,
    validate_model_card,
    validate_system_card,
    verify_archive_bundle,
    verify_payload_signature,
    wilson_interval,
)

AS_OF = date(2026, 12, 3)
CODE_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Cryptographic Signing & Machine-Checked Model Card Contract Tests
# =============================================================================


def test_hmac_signing_and_tamper_rejection() -> None:
    payload = {"artifact_id": "saffron/gpt-oss-120b-triage:v1", "score": 0.962}
    sig = sign_payload(payload, "secret-key-1")
    assert len(sig) == 64
    assert verify_payload_signature(payload, sig, "secret-key-1") is True
    assert verify_payload_signature(payload, sig, "wrong-key") is False
    tampered = dict(payload, score=0.963)
    assert verify_payload_signature(tampered, sig, "secret-key-1") is False


def test_model_card_valid_passes_all_ten_controls() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    rec = reg.get("saffron/gpt-oss-120b-triage:v1")
    assert rec.model_card is not None
    res = validate_model_card(
        rec.model_card,
        pinned_weight_sha256=rec.content_sha256,
        pinned_tokenizer_sha256=rec.tokenizer_sha256,
        as_of=AS_OF,
        eval_signing_key=reg.eval_signing_key,
        security_signing_key=reg.security_signing_key,
    )
    assert res.valid is True
    assert res.checks_passed == 10
    assert res.checks_total == 10
    assert res.completeness_score == 1.0
    assert res.compliance_score == 1.0
    assert res.blocking_count == 0


def test_model_card_detects_weight_and_tokenizer_digest_mismatch() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    rec = reg.get("saffron/gpt-oss-120b-triage:v1")
    assert rec.model_card is not None
    res = validate_model_card(
        rec.model_card,
        pinned_weight_sha256=sha256_hex("different-weight-file"),
        pinned_tokenizer_sha256=sha256_hex("different-tokenizer-file"),
        as_of=AS_OF,
        eval_signing_key=reg.eval_signing_key,
        security_signing_key=reg.security_signing_key,
    )
    codes = {v.code for v in res.violations}
    assert res.valid is False
    assert "WEIGHT_DIGEST_MISMATCH" in codes
    assert "TOKENIZER_TEMPLATE_UNPINNED" in codes
    assert math.isclose(res.compliance_score, 1.0 - 0.14 - 0.08, abs_tol=1e-4)


def test_model_card_rejects_expired_red_team_and_tampered_eval_receipt() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    inv = reg.get("saffron/gemma4-26b-invoice-lora:v3")
    assert inv.model_card is not None and inv.model_card.eval_receipt is not None
    tampered_eval = replace(inv.model_card.eval_receipt, score=0.9999)
    bad_card = replace(inv.model_card, eval_receipt=tampered_eval)
    res = validate_model_card(
        bad_card,
        pinned_weight_sha256=inv.content_sha256,
        pinned_tokenizer_sha256=inv.tokenizer_sha256,
        as_of=AS_OF,
        eval_signing_key=reg.eval_signing_key,
        security_signing_key=reg.security_signing_key,
    )
    codes = {v.code for v in res.violations}
    assert res.valid is False
    assert "RED_TEAM_EXPIRED" in codes
    assert "EVAL_SIGNATURE_INVALID" in codes


def test_model_card_strict_osi_sovereignty_and_sod_rules() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    base = reg.get("saffron/gpt-oss-120b-triage:v1")
    assert base.model_card is not None
    # Construct a card violating strict OSI, US compulsion conflict, revenue cap, and SoD
    bad_owners = GovernanceOwners(
        model_steward="Meera Iyer",
        eval_lead="Kavya Menon",
        security_reviewer="Meera Iyer",  # SoD violation without small-team waiver
        platform_owner="Rohan Desai",
        small_team_waiver=False,
    )
    bad_residency = ResidencyClearance(
        allowed_regions=("IN",),
        required_regions=("EU-DE-SOVEREIGN",),
        compulsion_jurisdictions=("US", "IN"),
        disallowed_compulsions=("US",),
        zero_retention_verified=False,
        egress_proof_passed=True,
    )
    bad_licence = LicenceObligation(
        spdx_id="Custom-NonOSI-1.0",
        is_osi_approved=False,
        license_file_sha256=sha256_hex("custom-lic"),
        client_facing_allowed=False,
        airgap_allowed=False,
        revenue_cap_usd=1_000_000.0,
        current_revenue_usd=1_250_000.0,
        counsel_signed_off=False,
    )
    bad_card = replace(
        base.model_card,
        owners=bad_owners,
        residency=bad_residency,
        licence=bad_licence,
    )
    res = validate_model_card(
        bad_card,
        pinned_weight_sha256=base.content_sha256,
        pinned_tokenizer_sha256=base.tokenizer_sha256,
        as_of=AS_OF,
        eval_signing_key=reg.eval_signing_key,
        security_signing_key=reg.security_signing_key,
        strict_osi_only=True,
        is_client_facing=True,
    )
    codes = {v.code for v in res.violations}
    assert res.valid is False
    assert {
        "NON_OSI_LICENCE_REJECTED",
        "CLIENT_FACING_CUSTOM_LICENCE_UNAPPROVED",
        "CLIENT_FACING_USE_PROHIBITED",
        "LICENCE_REVENUE_CAP_EXCEEDED",
        "RESIDENCY_REGION_MISMATCH",
        "SOVEREIGNTY_COMPULSION_CONFLICT",
        "EGRESS_OR_RETENTION_UNVERIFIED",
        "SOD_VIOLATION",
    }.issubset(codes)


def test_nilgiri_small_team_sod_waiver_is_honoured() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    nil = reg.get("nilgiri/diff-summariser-8b-q4:v2")
    assert nil.model_card is not None
    assert nil.owners.model_steward == nil.owners.security_reviewer
    assert nil.owners.small_team_waiver is True
    res = validate_model_card(
        nil.model_card,
        pinned_weight_sha256=nil.content_sha256,
        pinned_tokenizer_sha256=nil.tokenizer_sha256,
        as_of=AS_OF,
        eval_signing_key=reg.eval_signing_key,
        security_signing_key=reg.security_signing_key,
        is_client_facing=True,
    )
    assert res.valid is True
    assert res.compliance_score == 1.0


def test_system_card_weakest_link_and_exit_sla_enforcement() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    validations = reg.validate_all_cards(as_of=AS_OF)
    owners = reg.get("saffron/gemma4-31b-eu-fallback:v1").owners

    bad_sys = SystemCardContract(
        system_id="sys-eu-closed",
        organisation="Saffron Ledger Services",
        route_id="route-eu",
        member_artifact_ids=("saffron/gemma4-31b-eu-fallback:v1", "saffron/gemma4-26b-invoice-lora:v3"),
        required_regions=("EU-DE-SOVEREIGN",),
        is_client_facing=False,
        strict_osi_only=False,
        human_review_required=True,
        fallback_exit_days=45,
        max_allowed_exit_days=30,
        owners=owners,
    )
    res = validate_system_card(bad_sys, validations)
    codes = {v.code for v in res.violations}
    assert res.valid is False
    assert "EXIT_SLA_BREACH" in codes
    assert "MEMBER_CARD_INVALID" in codes
    assert res.compliance_score < 0.85


# =============================================================================
# 2. Lifecycle Register State Machine, Blast Radius & Hash Chain Tests
# =============================================================================


def test_state_machine_blocks_illegal_edges_and_strict_osi_violation() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    # Proposed -> Production is illegal
    with pytest.raises(TransitionGuardError):
        reg.transition(
            "aldermoor/mistral-large-4-proposal:v1",
            LifecycleState.PRODUCTION,
            actor="tester",
            reason="skip gates",
            as_of=AS_OF,
        )
    # Proposed -> Sandboxed blocked by strict OSI policy at Aldermoor
    decision = reg.check_transition(
        "aldermoor/mistral-large-4-proposal:v1",
        LifecycleState.SANDBOXED,
        as_of=AS_OF,
    )
    assert decision.allowed is False
    assert any("OSI" in r for r in decision.reasons)


def test_register_forbids_direct_state_mutation_and_verifies_hash_chain() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    assert reg.verify_audit_chain() is True
    rec = reg.get("saffron/gpt-oss-20b-triage:v2")
    with pytest.raises(ValueError, match="Direct state mutation"):
        reg.update_record(replace(rec, state=LifecycleState.PRODUCTION))

    # Tamper with internal audit log entry and confirm chain verification detects it
    tampered_entry = replace(reg._audit_log[0], reason="forged reason")
    reg._audit_log[0] = tampered_entry
    assert reg.verify_audit_chain() is False


def test_blast_radius_transitive_dependency_discovery() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    br = reg.compute_blast_radius("saffron/tpl-tax-triage:v2")
    assert br == [
        "saffron/gpt-oss-120b-triage:v1",
        "saffron/gpt-oss-20b-triage:v2",
        "saffron/route-tax-triage-prod:v1",
    ]


def test_archived_state_is_strictly_terminal() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    # Promote successor first
    parity = evaluate_shadow_parity(
        ShadowParityInput(
            both_pass=3788,
            inc_only_pass=60,
            cand_only_pass=54,
            both_fail=98,
            incumbent_p95_ms=860.0,
            candidate_p95_ms=410.0,
            incumbent_mean_tokens=1780.0,
            candidate_mean_tokens=1780.0,
        )
    )
    reg.update_record(
        replace(reg.get("saffron/gpt-oss-20b-triage:v2"), shadow_parity=parity.to_summary(1855))
    )
    reg.transition(
        "saffron/gpt-oss-20b-triage:v2",
        LifecycleState.PRODUCTION,
        actor="Meera Iyer",
        reason="Parity proved",
        as_of=AS_OF,
    )
    # Deprecate -> Retire -> Archive incumbent
    reg.update_record(
        replace(
            reg.get("saffron/gpt-oss-120b-triage:v1"),
            replacement_artifact_id="saffron/gpt-oss-20b-triage:v2",
            sunset_on=date(2027, 3, 3),
            active_caller_count=0,
        )
    )
    reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.DEPRECATED,
        actor="Rohan Desai",
        reason="Deprecating",
        as_of=AS_OF,
    )
    reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.RETIRED,
        actor="Rohan Desai",
        reason="Sunset reached",
        as_of=date(2027, 3, 3),
    )
    bundle = create_archive_bundle(
        reg.get("saffron/gpt-oss-120b-triage:v1"),
        audit_entries=reg.audit_log,
        archived_on=date(2027, 3, 3),
    )
    reg.update_record(
        replace(
            reg.get("saffron/gpt-oss-120b-triage:v1"),
            archive_manifest_sha256=bundle.merkle_root_sha256,
        )
    )
    reg.transition(
        "saffron/gpt-oss-120b-triage:v1",
        LifecycleState.ARCHIVED,
        actor="Meera Iyer",
        reason="Sealed",
        as_of=date(2027, 3, 3),
    )
    for target in LifecycleState:
        dec = reg.check_transition("saffron/gpt-oss-120b-triage:v1", target, as_of=date(2027, 3, 4))
        assert dec.allowed is False


# =============================================================================
# 3. Statistical Drift, SPRT & Recertification Auditor Tests
# =============================================================================


def test_wilson_interval_bounds_and_input_validation() -> None:
    lo, hi = wilson_interval(962, 1000)
    assert 0.948 < lo < 0.962 < hi < 0.973
    lo0, hi0 = wilson_interval(0, 100)
    assert lo0 == 0.0 and hi0 > 0.0
    lo1, hi1 = wilson_interval(100, 100)
    assert hi1 == 1.0 and lo1 < 1.0
    with pytest.raises(ValueError):
        wilson_interval(10, 0)
    with pytest.raises(ValueError):
        wilson_interval(101, 100)


def test_sprt_mathematical_thresholds_and_decisions() -> None:
    # Check exact Wald thresholds A = ln((1-beta)/alpha), B = ln(beta/(1-alpha))
    llr_drift, a, b, dec_drift = compute_sprt_drift(
        passes=556, n=600, p0=0.962, delta_min=0.02, alpha=0.01, beta=0.05
    )
    assert math.isclose(a, math.log(0.95 / 0.01), rel_tol=1e-9)
    assert math.isclose(b, math.log(0.05 / 0.99), rel_tol=1e-9)
    assert llr_drift > a
    assert dec_drift == "DRIFT_DETECTED"

    llr_ok, _, _, dec_ok = compute_sprt_drift(
        passes=962, n=1000, p0=0.962, delta_min=0.02, alpha=0.01, beta=0.05
    )
    assert llr_ok < b
    assert dec_ok == "IN_CONTROL"


def test_recertification_expiry_boundary_conditions() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    eu = reg.get("saffron/gemma4-31b-eu-fallback:v1")  # expires 2026-12-12
    # 15 days before expiry -> HEALTHY
    r_healthy = evaluate_recertification_status(eu, as_of=date(2026, 11, 27))
    assert r_healthy.status == RecertificationStatus.HEALTHY
    assert r_healthy.recommended_action == DemotionAction.NONE
    # 14 days before expiry -> EXPIRING_SOON (boundary inclusive)
    r_soon = evaluate_recertification_status(eu, as_of=date(2026, 11, 28))
    assert r_soon.status == RecertificationStatus.EXPIRING_SOON
    assert r_soon.recommended_action == DemotionAction.ALERT
    # 14 days overdue -> OVERDUE (DEMOTE_TO_SHADOW)
    r_overdue = evaluate_recertification_status(eu, as_of=date(2026, 12, 26))
    assert r_overdue.status == RecertificationStatus.OVERDUE
    assert r_overdue.recommended_action == DemotionAction.DEMOTE_TO_SHADOW
    # 15 days overdue -> HARD_EXPIRED (QUARANTINE_TO_SANDBOX)
    r_hard = evaluate_recertification_status(eu, as_of=date(2026, 12, 27))
    assert r_hard.status == RecertificationStatus.HARD_EXPIRED
    assert r_hard.recommended_action == DemotionAction.QUARANTINE_TO_SANDBOX


def test_drift_trigger_severe_drop_quarantines_to_sandbox() -> None:
    obs = DriftObservation(
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        live_requests_sampled=500,
        live_passes=445,  # 89.0% vs 96.2% (-7.2 pp severe drop)
        baseline_pass_rate=0.962,
        baseline_sample_size=2000,
    )
    verdict = evaluate_drift_trigger(obs)
    assert verdict.action == DemotionAction.QUARANTINE_TO_SANDBOX
    assert verdict.p_value_one_sided < 1e-6


def test_automated_governance_sweep_demotes_expired_and_drifted() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    obs = DriftObservation(
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        live_requests_sampled=600,
        live_passes=556,
        baseline_pass_rate=0.9620,
        baseline_sample_size=2000,
    )
    sweep = enforce_governance_sweep(reg, as_of=AS_OF, drift_observations=(obs,))
    assert len(sweep.demotions_applied) == 2
    assert reg.get("saffron/gpt-oss-120b-triage:v1").state == LifecycleState.SHADOW
    assert reg.get("saffron/gemma4-26b-invoice-lora:v3").state == LifecycleState.SANDBOXED
    assert reg.verify_audit_chain() is True


def test_portfolio_governance_debt_exact_financial_math() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    debt = audit_portfolio_debt(
        reg,
        organisation="Saffron Ledger Services",
        as_of=AS_OF,
        available_platform_hours_month=160.0,
        unmonitored_drift_delta=0.015,
    )
    # Expired artefact: invoice LoRA (1,200,000 / 30 = 40,000 req/day * 0.015 * USD 0.37 = USD 222.00/day)
    assert debt.expired_count == 1
    assert debt.expiring_soon_count == 1
    assert math.isclose(debt.expected_daily_drift_exposure_usd, 222.00, abs_tol=1e-6)
    # Monthly recert hours: (10 + 12 + 14) * (30/90) = 12.0 hours (plus successor not yet in Prod -> 3 prod models)
    assert math.isclose(debt.monthly_recertification_hours, 12.0, abs_tol=0.01)
    assert math.isclose(debt.governance_burden_ratio, 12.0 / 160.0, abs_tol=1e-4)


# =============================================================================
# 4. Deprecation, Shadow Parity, RFC Headers & Merkle Archival Tests
# =============================================================================


def test_required_paired_shadow_samples_formula() -> None:
    # (1.6448536 + 0.8416212)^2 * 0.03 / 0.01^2 = 1854.76 -> ceil = 1855
    n_req = required_paired_shadow_samples(
        discordance_rate=0.030, non_inferiority_margin=0.010, alpha=0.05, power=0.80
    )
    assert n_req == 1855
    with pytest.raises(ValueError):
        required_paired_shadow_samples(discordance_rate=0.0, non_inferiority_margin=0.01)


def test_shadow_parity_passing_and_failing_cases() -> None:
    ok = evaluate_shadow_parity(
        ShadowParityInput(
            both_pass=3788,
            inc_only_pass=60,
            cand_only_pass=54,
            both_fail=98,
            incumbent_p95_ms=860.0,
            candidate_p95_ms=410.0,
            incumbent_mean_tokens=1780.0,
            candidate_mean_tokens=1780.0,
        )
    )
    assert ok.passed is True
    assert ok.regression_ucb_95 < 0.010
    assert math.isclose(ok.token_expansion_k, 1.0, abs_tol=1e-6)

    bad = evaluate_shadow_parity(
        ShadowParityInput(
            both_pass=3756,
            inc_only_pass=92,
            cand_only_pass=38,
            both_fail=114,
            incumbent_p95_ms=860.0,
            candidate_p95_ms=1100.0,  # latency ratio 1.279 > 1.15
            incumbent_mean_tokens=1780.0,
            candidate_mean_tokens=2900.0,  # k = 1.629 > 1.50
            candidate_schema_error_rate=0.012,  # > 0.005
        )
    )
    assert bad.passed is False
    assert len(bad.failure_reasons) == 4


def test_rfc_9745_and_8594_deprecation_headers_format() -> None:
    headers = build_deprecation_headers(
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        replacement_artifact_id="saffron/gpt-oss-20b-triage:v2",
        deprecated_on=date(2026, 12, 3),
        sunset_on=date(2027, 3, 3),
        migration_guide_url="https://internal.saffronledger.example/migrate",
        successor_url="https://gateway.saffronledger.example/v1/models/v2",
    )
    assert headers["Deprecation"].startswith("@")
    assert headers["Deprecation"] == "@1796256000"
    assert headers["Sunset"] == "Wed, 03 Mar 2027 23:59:59 GMT"
    assert 'rel="sunset"' in headers["Link"]
    assert 'rel="successor-version"' in headers["Link"]


def test_caller_discovery_identifies_zombie_unknown_first() -> None:
    logs = [
        GatewayCallRecord("svc-a", "Core", "a@ex.com", "m:v1", 80_000, 500.0, 0.001, True, AS_OF),
        GatewayCallRecord("cron-z", "unknown", "", "m:v1", 2_000, 900.0, 0.01, True, AS_OF),
        GatewayCallRecord("svc-b", "Batch", "b@ex.com", "m:v1", 18_000, 600.0, 0.002, False, AS_OF),
    ]
    callers = discover_gateway_callers(logs, artifact_id="m:v1")
    assert len(callers) == 3
    assert callers[0].service_id == "cron-z"
    assert callers[0].tier == CallerTier.ZOMBIE_UNKNOWN
    assert callers[1].tier == CallerTier.CRITICAL_HIGH_VOLUME
    assert math.isclose(sum(c.traffic_share for c in callers), 1.0, abs_tol=1e-4)


def test_archive_bundle_gb_vs_gib_and_merkle_tamper_detection() -> None:
    reg = build_enterprise_register(as_of=AS_OF)
    rec = reg.get("saffron/gpt-oss-120b-triage:v1")  # 69,600,000,000 bytes
    bundle = create_archive_bundle(
        rec,
        audit_entries=reg.audit_log,
        archived_on=date(2027, 3, 3),
        retention_years=7,
    )
    assert bundle.weight_size_gb_decimal == 69.6
    assert bundle.weight_size_gib_binary == round(69_600_000_000 / (1024**3), 3)
    assert bundle.retention_until == "2034-03-03"
    assert verify_archive_bundle(bundle) is True

    # Mutate 1 character in payload and verify Merkle check rejects it
    bad_payload = json.loads(json.dumps(bundle.payload))
    bad_payload["artifact_meta"]["organisation"] = "Tampered Corp"
    assert verify_archive_bundle(replace(bundle, payload=bad_payload)) is False


def test_deprecation_plan_enforces_minimum_grace_window() -> None:
    plan = build_deprecation_plan(
        artifact_id="m:v1",
        replacement_artifact_id="m:v2",
        deprecated_on=AS_OF,
        grace_days=14,  # below 30-day minimum
        migration_guide_url="https://example.invalid/guide",
        successor_url="https://example.invalid/v2",
        gateway_logs=[],
        parity_result=None,
        min_grace_days=30,
    )
    assert plan.ready_to_announce is False
    assert any("Grace window" in b for b in plan.blocking_issues)
    assert any("Shadow-parity" in b for b in plan.blocking_issues)


# =============================================================================
# 5. End-to-End Lab R CLI Runner & Summary Schema Verification
# =============================================================================


def test_lab_r_runner_executes_and_writes_valid_summary_json() -> None:
    runner = CODE_ROOT / "labs" / "ch100" / "run_ch100.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    summary_path = CODE_ROOT / "runs" / "ch100" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 100
    assert data["lab_id"] == "Lab R"
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_b_model_cards"]["passing_cards"] == 5
    assert data["section_b_model_cards"]["failing_cards"] == 2
    assert data["section_c_state_machine_and_parity"]["aldermoor_non_osi_blocked"] is True
    assert data["section_c_state_machine_and_parity"]["premature_prod_blocked"] is True
    assert data["section_c_state_machine_and_parity"]["successor_promoted"] is True
    assert data["section_d_auditor_and_drift"]["sweep_audit_chain_valid"] is True
    assert len(data["section_d_auditor_and_drift"]["sweep_demotions_applied"]) == 2
    assert data["section_e_deprecation_and_archival"]["archive_bundle_summary"]["archive_verified"] is True
    assert data["section_e_deprecation_and_archival"]["archive_bundle_summary"]["tamper_detected"] is True
    assert data["section_f_lifecycle_register"]["audit_chain_verified"] is True

    # Verify zero dangling dependencies on Archived artefacts in final register
    final_arts = {a["artifact_id"]: a for a in data["section_f_lifecycle_register"]["artifacts"]}
    assert final_arts["saffron/gpt-oss-120b-triage:v1"]["state"] == "Archived"
    assert final_arts["saffron/gpt-oss-20b-triage:v2"]["state"] == "Production"
    assert (
        "saffron/gpt-oss-20b-triage:v2"
        in final_arts["saffron/route-tax-triage-prod:v1"]["dependencies"]
    )
    assert (
        "saffron/gpt-oss-120b-triage:v1"
        not in final_arts["saffron/route-tax-triage-prod:v1"]["dependencies"]
    )
