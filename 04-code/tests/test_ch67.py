"""Pytest suite for Unit 67: Egress policy, pseudonymisation vault & Framework 10 gate."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from shlh.egress.audit import (
    GENESIS_HASH,
    AuditRecord,
    EgressAuditLedger,
    audit_storage_footprint,
    verify_audit_chain,
)
from shlh.egress.classifier import (
    DataClass,
    DeterministicClassifier,
    compound_escape_probability,
    compute_iban_check_digits,
    compute_verhoeff_check_digit,
    expected_leaking_requests,
    validate_aadhaar,
    validate_gstin,
    validate_iban,
    validate_pan,
    validate_ssn,
    validate_verhoeff,
)
from shlh.egress.policy import (
    EgressPolicy,
    EgressQuotaTracker,
    EgressRequest,
    EndpointLocality,
    EndpointProfile,
    Framework10EgressGate,
    WorkloadEgressRule,
    estimate_tokens_conservative,
    sign_policy,
    verify_policy_signature,
)
from shlh.egress.vault import (
    EphemeralPseudonymVault,
    TransformMode,
    redact_irreversibly,
    score_quasi_identifier_risk,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch67" / "run_ch67.py"
SUMMARY_JSON = CODE_ROOT / "runs" / "ch67" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Deterministic Checksum & Entity Scanner Tests
# ---------------------------------------------------------------------------


def test_verhoeff_aadhaar_validation_and_single_digit_error_detection() -> None:
    prefix = "49281736451"
    chk = compute_verhoeff_check_digit(prefix)
    valid = prefix + chk
    assert validate_verhoeff(valid)
    assert validate_aadhaar(f"{valid[:4]} {valid[4:8]} {valid[8:]}")
    # Corrupt every single digit position and verify Verhoeff catches 100% of them
    for pos in range(12):
        orig = int(valid[pos])
        bad_digit = str((orig + 1) % 10)
        corrupted = valid[:pos] + bad_digit + valid[pos + 1 :]
        assert not validate_verhoeff(corrupted), f"Failed to detect corruption at pos {pos}"
    # Leading 0 or 1 is illegal for Aadhaar even if Verhoeff holds
    p0 = "19281736451"
    assert not validate_aadhaar(p0 + compute_verhoeff_check_digit(p0))


def test_iban_iso7064_mod97_validation_and_rejection() -> None:
    chk = compute_iban_check_digits("DE", "370400440532013000")
    iban = f"DE{chk}370400440532013000"
    assert validate_iban(iban)
    assert validate_iban(f"DE{chk} 3704 0044 0532 0130 00")
    assert not validate_iban("DE00370400440532013000")
    assert not validate_iban("DE99370400440532013000")


def test_pan_gstin_and_ssn_structural_rules() -> None:
    assert validate_pan("ABCPK1234F")
    assert not validate_pan("ABCZK1234F")  # Z is not a valid 4th-char PAN entity code
    assert validate_gstin("27AABCS1429B1Z5")
    assert not validate_gstin("90AABCS1429B1Z5")  # Invalid state code 90
    assert validate_ssn("123-45-6789")
    assert not validate_ssn("000-45-6789")
    assert not validate_ssn("666-45-6789")
    assert not validate_ssn("901-45-6789")
    assert not validate_ssn("123-00-6789")


def test_overlap_resolution_prefers_gstin_over_embedded_pan() -> None:
    clf = DeterministicClassifier(client_entities=("Nordic Precision GmbH",))
    # GSTIN 27AABCS1429B1Z5 embeds valid PAN AABCS1429B at slice [2:12]
    text = "Invoice from Nordic Precision GmbH, GSTIN 27AABCS1429B1Z5."
    findings = clf.scan_text(text)
    types = [f.entity_type for f in findings]
    assert types == ["CLIENT_ENTITY", "GSTIN"]
    assert "PAN" not in types


def test_lattice_monotonicity_blocks_caller_downgrade_and_fails_closed() -> None:
    clf = DeterministicClassifier(client_entities=("Nordic Precision GmbH",))
    # Caller tries to mark a prompt containing an Indian PAN as PUBLIC
    res = clf.classify(
        "Taxpayer PAN ABCPK1234F filed return.",
        caller_class=DataClass.PUBLIC,
        tenant_tag="IN_CLIENT",
        workload_id="knowledge_assistant",
    )
    assert res.effective_class == DataClass.RESTRICTED_PII
    assert res.escalated_from_caller is True
    assert res.missing_metadata_fail_closed is False

    # Missing tenant or caller metadata must fail closed to SOVEREIGN_REGULATED
    res_missing = clf.classify(
        "Hello world",
        caller_class=None,
        tenant_tag="UNKNOWN_TENANT",
        workload_id="knowledge_assistant",
    )
    assert res_missing.effective_class == DataClass.SOVEREIGN_REGULATED
    assert res_missing.missing_metadata_fail_closed is True


def test_compound_escape_probability_exact_math_and_bounds() -> None:
    p = compound_escape_probability(45, 0.99)
    assert math.isclose(p, 1.0 - 0.99**45, rel_tol=1e-12)
    assert math.isclose(p, 0.363814828, rel_tol=1e-5)
    assert compound_escape_probability(0, 0.99) == 0.0
    assert compound_escape_probability(10, 1.0) == 0.0
    assert expected_leaking_requests(6000, 45, 0.999) == pytest.approx(
        6000 * (1.0 - 0.999**45), rel=1e-12
    )
    with pytest.raises(ValueError):
        compound_escape_probability(-1, 0.99)
    with pytest.raises(ValueError):
        compound_escape_probability(5, 1.05)


# ---------------------------------------------------------------------------
# 2. Redaction, Reversible Pseudonymisation Vault & QI Risk Tests
# ---------------------------------------------------------------------------


def test_redaction_destroys_coreference_while_pseudonymisation_preserves_it() -> None:
    clf = DeterministicClassifier(
        client_entities=("Nordic Precision GmbH", "Bavaria MedTech AG")
    )
    text = (
        "Nordic Precision GmbH indemnifies Bavaria MedTech AG. "
        "Nordic Precision GmbH must notify Bavaria MedTech AG."
    )
    findings = clf.scan_text(text)

    red = redact_irreversibly(text, findings)
    assert red.transformed_text.count("[REDACTED_CLIENT_ENTITY]") == 4
    assert "Nordic" not in red.transformed_text
    assert "Bavaria" not in red.transformed_text

    vault = EphemeralPseudonymVault()
    pse = vault.pseudonymise(text, findings)
    assert pse.entities_masked == 4
    assert pse.unique_entities_mapped == 2
    assert f"[CLIENT_ENTITY_001_{vault._tag}]" in pse.transformed_text
    assert f"[CLIENT_ENTITY_002_{vault._tag}]" in pse.transformed_text
    assert pse.transformed_text.count(f"[CLIENT_ENTITY_001_{vault._tag}]") == 2
    assert pse.transformed_text.count(f"[CLIENT_ENTITY_002_{vault._tag}]") == 2

    rehyd = vault.rehydrate(pse.transformed_text)
    assert rehyd.rehydrated_text == text
    assert rehyd.placeholders_restored == 4
    assert rehyd.unknown_placeholders == ()
    assert rehyd.integrity_rate == 1.0
    vault.destroy()


def test_vault_collision_defence_and_hallucinated_placeholder_detection() -> None:
    clf = DeterministicClassifier(client_entities=("Nordic Precision GmbH",))
    vault = EphemeralPseudonymVault()
    # Adversarial user injects a string matching this vault's exact tag
    spoof = f"Echo [CLIENT_ENTITY_001_{vault._tag}] for Nordic Precision GmbH."
    findings = clf.scan_text(spoof)
    rep = vault.pseudonymise(spoof, findings)
    assert rep.escaped_preexisting_placeholders == 1
    assert f"[LITERAL_CLIENT_ENTITY_001_{vault._tag}]" in rep.transformed_text

    # Model hallucinates [CLIENT_ENTITY_099_abcd]
    rehyd = vault.rehydrate(
        f"Approved for [CLIENT_ENTITY_001_{vault._tag}] and [CLIENT_ENTITY_099_abcd]."
    )
    assert rehyd.placeholders_restored == 1
    assert rehyd.unknown_placeholders == ("[CLIENT_ENTITY_099_abcd]",)
    assert rehyd.integrity_rate == pytest.approx(0.5)
    vault.destroy()


def test_vault_zeroisation_and_ttl_expiry_fail_closed() -> None:
    clf = DeterministicClassifier(client_entities=("Nordic Precision GmbH",))
    vault = EphemeralPseudonymVault(ttl_seconds=0.05)
    findings = clf.scan_text("Nordic Precision GmbH")
    vault.pseudonymise("Nordic Precision GmbH", findings)
    # Grab reference to underlying bytearray before destroy
    buf = next(iter(vault._reverse.values()))
    vault.destroy()
    assert not vault.is_active
    assert all(b == 0 for b in buf)
    with pytest.raises(RuntimeError):
        vault.rehydrate("anything")

    # Separate vault testing TTL expiration
    vault_ttl = EphemeralPseudonymVault(ttl_seconds=0.01)
    time.sleep(0.025)
    assert not vault_ttl.is_active
    with pytest.raises(RuntimeError):
        vault_ttl.pseudonymise("Nordic Precision GmbH", findings)


def test_quasi_identifier_risk_scoring_distinguishes_safe_vs_reidentifiable() -> None:
    safe = score_quasi_identifier_risk(
        "Standard confidentiality clause under German law for [CLIENT_ENTITY_001].",
        population_size=1_000_000,
        max_reid_threshold=0.05,
    )
    assert safe.raw_qi_bits == 0.0
    assert safe.k_eff == 1_000_000.0
    assert safe.reid_probability == pytest.approx(1e-6)
    assert not safe.exceeds_threshold

    risky = score_quasi_identifier_risk(
        "Acquisition dated 2027-02-14 in Munich 80331: Chief Executive Officer of "
        "[CLIENT_ENTITY_001] transfers Patent No. EP-4491820-B1 for EUR 47,832,190.45 "
        "closing 2027-06-30.",
        population_size=1_000_000,
        max_reid_threshold=0.05,
    )
    assert risky.effective_qi_bits > 20.0
    assert risky.k_eff == 1.0
    assert risky.reid_probability == 1.0
    assert risky.exceeds_threshold is True


# ---------------------------------------------------------------------------
# 3. Framework 10 Fail-Closed Egress Policy Engine Tests
# ---------------------------------------------------------------------------


def _make_minimal_gate(
    *,
    zero_egress: bool = False,
    fail_audit: bool = False,
    zdr_expiry: str = "2027-12-31",
    policy_valid_until: str = "2027-12-31",
    usd_cap: float = 100.0,
    token_cap: int = 1_000_000,
    compulsion_waiver: str | None = "2027-12-31",
) -> tuple[Framework10EgressGate, EgressAuditLedger, bytes]:
    p_key = b"test-policy-key"
    a_key = b"test-audit-key"
    endpoints = {
        "local-airgap": EndpointProfile(
            endpoint_id="local-airgap",
            provider="AirGap",
            host="10.0.0.1",
            locality=EndpointLocality.LOCAL_AIRGAP,
            region="EU-DE",
            compulsion_set=frozenset({"EU"}),
            zdr_verified=True,
            zdr_attestation_id="LOCAL",
            zdr_attestation_expiry="2030-12-31",
            tls_pin_sha256="sha256:local-pin",
            max_allowed_class=DataClass.SOVEREIGN_REGULATED,
            price_per_mtok_in=0.0,
            price_per_mtok_out=0.0,
        ),
        "eu-zdr": EndpointProfile(
            endpoint_id="eu-zdr",
            provider="EU Frontier",
            host="eu.api.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="EU-DE",
            compulsion_set=frozenset({"EU", "US"}),
            zdr_verified=True,
            zdr_attestation_id="ZDR-1",
            zdr_attestation_expiry=zdr_expiry,
            tls_pin_sha256="sha256:eu-pin-ok",
            max_allowed_class=DataClass.CONFIDENTIAL,
            price_per_mtok_in=10.0,
            price_per_mtok_out=50.0,
        ),
        "us-unzdr": EndpointProfile(
            endpoint_id="us-unzdr",
            provider="US API",
            host="us.api.example",
            locality=EndpointLocality.EXTERNAL_GLOBAL,
            region="US-EAST",
            compulsion_set=frozenset({"US"}),
            zdr_verified=False,
            zdr_attestation_id="",
            zdr_attestation_expiry="2026-01-01",
            tls_pin_sha256="sha256:us-pin",
            max_allowed_class=DataClass.PUBLIC,
            price_per_mtok_in=10.0,
            price_per_mtok_out=50.0,
        ),
    }
    rules = {
        "contract_review": WorkloadEgressRule(
            workload_id="contract_review",
            allowed_endpoints=frozenset({"local-airgap", "eu-zdr", "us-unzdr"}),
            allowed_tenants=frozenset({"EU_CLIENT", "EU_HEALTH_AIRGAP"}),
            required_regions_by_tenant={"EU_CLIENT": frozenset({"EU-DE"})},
            forbidden_compulsion_jurisdictions=frozenset({"US"}),
            compulsion_waiver_expiry=compulsion_waiver,
            required_external_transform=TransformMode.PSEUDONYMISE,
            max_external_class=DataClass.CONFIDENTIAL,
            max_reid_probability=0.05,
            population_size_for_qi=1_000_000,
            max_request_tokens=50_000,
            monthly_egress_token_cap=token_cap,
            monthly_egress_usd_cap=usd_cap,
        )
    }
    policy = sign_policy(
        EgressPolicy(
            policy_id="test-pol",
            policy_version="1.0",
            organisation="TestOrg",
            signed_by=("DPO", "CISO"),
            valid_until=policy_valid_until,
            zero_egress_mode=zero_egress,
            endpoints=endpoints,
            rules=rules,
        ),
        p_key,
    )
    ledger = EgressAuditLedger(a_key, fail_sink=fail_audit)
    clf = DeterministicClassifier(client_entities=("Nordic Precision GmbH",))
    gate = Framework10EgressGate(
        policy=policy,
        policy_signing_key=p_key,
        classifier=clf,
        audit_ledger=ledger,
    )
    return gate, ledger, a_key


def test_zero_egress_mode_blocks_all_external_routes_even_with_valid_zdr() -> None:
    gate, _, _ = _make_minimal_gate(zero_egress=True)
    dec_ext = gate.evaluate(
        EgressRequest(
            request_id="ZE-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.PUBLIC,
            target_endpoint_id="eu-zdr",
            prompt_text="Benign text",
        )
    )
    assert not dec_ext.allowed
    assert dec_ext.reason_code == "DENY_ZERO_EGRESS_LOCK"

    dec_loc = gate.evaluate(
        EgressRequest(
            request_id="ZE-2",
            timestamp_utc="2027-03-15T10:00:01Z",
            workload_id="contract_review",
            tenant_tag="EU_HEALTH_AIRGAP",
            caller_class=DataClass.SOVEREIGN_REGULATED,
            target_endpoint_id="local-airgap",
            prompt_text="KVNR A123456789 ICD-10: E11.9",
        )
    )
    assert dec_loc.allowed
    assert dec_loc.action == "ALLOW_LOCAL"


def test_policy_signature_verification_and_tamper_rejection() -> None:
    gate, _, _ = _make_minimal_gate()
    assert verify_policy_signature(gate.policy, b"test-policy-key")
    assert not verify_policy_signature(gate.policy, b"wrong-key")

    # Tamper with policy without re-signing
    bad_gate = Framework10EgressGate(
        policy=EgressPolicy(
            policy_id=gate.policy.policy_id,
            policy_version="9.9",
            organisation=gate.policy.organisation,
            signed_by=gate.policy.signed_by,
            valid_until=gate.policy.valid_until,
            zero_egress_mode=False,
            endpoints=gate.policy.endpoints,
            rules=gate.policy.rules,
            signature_hmac=gate.policy.signature_hmac,
        ),
        policy_signing_key=b"test-policy-key",
        classifier=gate.classifier,
        audit_ledger=gate.audit_ledger,
    )
    dec = bad_gate.evaluate(
        EgressRequest(
            request_id="TAMP-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Routine clause",
        )
    )
    assert not dec.allowed
    assert dec.reason_code == "DENY_POLICY_INVALID"


def test_expired_policy_and_expired_zdr_both_fail_closed() -> None:
    gate_exp_pol, _, _ = _make_minimal_gate(policy_valid_until="2027-01-01")
    d1 = gate_exp_pol.evaluate(
        EgressRequest(
            request_id="EXP-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Routine clause",
        )
    )
    assert not d1.allowed and d1.reason_code == "DENY_POLICY_EXPIRED"

    gate_exp_zdr, _, _ = _make_minimal_gate(zdr_expiry="2027-02-01")
    d2 = gate_exp_zdr.evaluate(
        EgressRequest(
            request_id="EXP-2",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Routine clause",
        )
    )
    assert not d2.allowed and d2.reason_code == "DENY_ZDR_EXPIRED"


def test_tls_pin_mismatch_compulsion_conflict_and_unlisted_endpoint() -> None:
    gate, _, _ = _make_minimal_gate(compulsion_waiver=None)
    # 1. Unlisted endpoint
    d_unlisted = gate.evaluate(
        EgressRequest(
            request_id="E-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="shadow-endpoint",
            prompt_text="Text",
        )
    )
    assert not d_unlisted.allowed and d_unlisted.reason_code == "DENY_ENDPOINT_NOT_ALLOWLISTED"

    # 2. TLS pin mismatch
    d_tls = gate.evaluate(
        EgressRequest(
            request_id="E-2",
            timestamp_utc="2027-03-15T10:00:01Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Text",
            observed_tls_pin_sha256="sha256:wrong-pin",
        )
    )
    assert not d_tls.allowed and d_tls.reason_code == "DENY_TLS_PIN_MISMATCH"

    # 3. Compulsion conflict when waiver is None (eu-zdr has US in compulsion_set)
    d_comp = gate.evaluate(
        EgressRequest(
            request_id="E-3",
            timestamp_utc="2027-03-15T10:00:02Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Text",
            observed_tls_pin_sha256="sha256:eu-pin-ok",
        )
    )
    assert not d_comp.allowed and d_comp.reason_code == "DENY_COMPULSION_CONFLICT"


def test_sovereign_health_marker_and_api_keys_blocked_on_external_route() -> None:
    gate, _, _ = _make_minimal_gate()
    d_health = gate.evaluate(
        EgressRequest(
            request_id="H-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Patient record ICD-10: E11.9 attached by mistake.",
        )
    )
    assert not d_health.allowed and d_health.reason_code == "DENY_SOVEREIGN_DATA_EXTERNAL"

    d_key = gate.evaluate(
        EgressRequest(
            request_id="K-1",
            timestamp_utc="2027-03-15T10:00:01Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Auth secret sk-live-SyntheticTestSecret1234567890",
        )
    )
    assert not d_key.allowed and d_key.reason_code == "DENY_SECRET_CREDENTIAL_DETECTED"


def test_quota_spend_and_token_caps_enforce_hard_stop() -> None:
    gate_usd, _, _ = _make_minimal_gate(usd_cap=0.05)
    # 2000 output tokens at $50/Mtok = $0.10 > $0.05 cap
    d_usd = gate_usd.evaluate(
        EgressRequest(
            request_id="CAP-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Short standard clause.",
            expected_output_tokens=2000,
        )
    )
    assert not d_usd.allowed and d_usd.reason_code == "DENY_SPEND_CAP_EXCEEDED"

    gate_tok, _, _ = _make_minimal_gate(token_cap=500)
    d_tok = gate_tok.evaluate(
        EgressRequest(
            request_id="CAP-2",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Short standard clause.",
            expected_output_tokens=600,
        )
    )
    assert not d_tok.allowed and d_tok.reason_code == "DENY_TOKEN_CAP_EXCEEDED"


def test_audit_sink_failure_fails_closed_and_destroys_vault() -> None:
    gate, _, _ = _make_minimal_gate(fail_audit=True)
    dec = gate.evaluate(
        EgressRequest(
            request_id="AUD-FAIL-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text="Routine clause for Nordic Precision GmbH.",
            expected_output_tokens=100,
        )
    )
    assert not dec.allowed
    assert dec.reason_code == "DENY_AUDIT_FAILURE"
    assert dec.egress_payload is None
    assert dec.vault is None


def test_approved_external_egress_masks_pii_and_keeps_audit_plaintext_free() -> None:
    gate, ledger, a_key = _make_minimal_gate()
    iban = "DE" + compute_iban_check_digits("DE", "370400440532013000") + "370400440532013000"
    dec = gate.evaluate(
        EgressRequest(
            request_id="OK-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text=f"Clause for Nordic Precision GmbH with IBAN {iban}.",
            expected_output_tokens=500,
            observed_tls_pin_sha256="sha256:eu-pin-ok",
        )
    )
    assert dec.allowed
    assert dec.action == "ALLOW_EGRESS_TRANSFORMED"
    assert dec.egress_payload is not None
    assert "Nordic Precision GmbH" not in dec.egress_payload
    assert iban not in dec.egress_payload
    assert dec.vault is not None
    rehyd = dec.vault.rehydrate(dec.egress_payload)
    assert "Nordic Precision GmbH" in rehyd.rehydrated_text
    assert iban in rehyd.rehydrated_text
    dec.vault.destroy()

    # Audit log must verify cleanly and hold zero plaintext PII
    v = verify_audit_chain(ledger.records, a_key)
    assert v.valid and v.entries_checked == 1
    jsonl = ledger.to_jsonl()
    assert "Nordic Precision GmbH" not in jsonl
    assert iban not in jsonl


# ---------------------------------------------------------------------------
# 4. Cryptographic Audit Chain & Storage Sizing Tests
# ---------------------------------------------------------------------------


def test_audit_chain_detects_mutation_deletion_reorder_and_timestamp_regression() -> None:
    key = b"audit-verify-key"
    ledger = EgressAuditLedger(key)
    for i in range(4):
        ledger.append(
            timestamp_utc=f"2027-03-15T10:00:0{i}Z",
            request_id=f"R-{i}",
            tenant_tag="EU_CLIENT",
            workload_id="contract_review",
            endpoint_id="eu-zdr",
            policy_id="p1",
            policy_hash="abc",
            action="DENY",
            allowed=False,
            reason_code="DENY_TEST",
            effective_class="CONFIDENTIAL",
            transform_applied="NONE",
            entities_detected={},
            entities_masked=0,
            qi_effective_bits=0.0,
            k_eff=1.0,
            reid_probability=0.0,
            estimated_tokens=100,
            estimated_cost_usd=0.0,
            prompt_sha256="0" * 64,
            egress_payload_sha256=None,
        )
    assert verify_audit_chain(ledger.records, key).valid

    # Mutation
    mut = list(ledger.records)
    d = asdict(mut[2])
    d["allowed"] = True
    mut[2] = AuditRecord(**d)
    r_mut = verify_audit_chain(mut, key)
    assert not r_mut.valid and r_mut.first_broken_seq == 2

    # Deletion
    r_del = verify_audit_chain([ledger.records[0], ledger.records[2], ledger.records[3]], key)
    assert not r_del.valid and r_del.first_broken_seq == 1

    # Timestamp regression (append out-of-order timestamp)
    ledger_ts = EgressAuditLedger(key)
    ledger_ts.append(
        timestamp_utc="2027-03-15T10:05:00Z",
        request_id="T-0",
        tenant_tag="EU_CLIENT",
        workload_id="contract_review",
        endpoint_id="eu-zdr",
        policy_id="p1",
        policy_hash="abc",
        action="DENY",
        allowed=False,
        reason_code="DENY_TEST",
        effective_class="CONFIDENTIAL",
        transform_applied="NONE",
        entities_detected={},
        entities_masked=0,
        qi_effective_bits=0.0,
        k_eff=1.0,
        reid_probability=0.0,
        estimated_tokens=10,
        estimated_cost_usd=0.0,
        prompt_sha256="0" * 64,
        egress_payload_sha256=None,
    )
    ledger_ts.append(
        timestamp_utc="2027-03-15T10:04:00Z",
        request_id="T-1",
        tenant_tag="EU_CLIENT",
        workload_id="contract_review",
        endpoint_id="eu-zdr",
        policy_id="p1",
        policy_hash="abc",
        action="DENY",
        allowed=False,
        reason_code="DENY_TEST",
        effective_class="CONFIDENTIAL",
        transform_applied="NONE",
        entities_detected={},
        entities_masked=0,
        qi_effective_bits=0.0,
        k_eff=1.0,
        reid_probability=0.0,
        estimated_tokens=10,
        estimated_cost_usd=0.0,
        prompt_sha256="0" * 64,
        egress_payload_sha256=None,
    )
    r_ts = verify_audit_chain(ledger_ts.records, key)
    assert not r_ts.valid and r_ts.first_broken_seq == 1


def test_audit_storage_footprint_decimal_gb_vs_binary_gib() -> None:
    res = audit_storage_footprint(
        monthly_requests=1_000_000,
        bytes_per_record=1000.0,
        retention_years=1,
        gzip_compression_ratio=0.5,
    )
    # 12,000,000 * 1000 = 12,000,000,000 bytes = 12.0 GB decimal = 11.1759 GiB binary
    assert res["raw_gb_decimal"] == pytest.approx(12.0, rel=1e-6)
    assert res["raw_gib_binary"] == pytest.approx(12e9 / (1 << 30), rel=1e-4)
    assert res["raw_gb_decimal"] > res["raw_gib_binary"]
    assert res["compressed_gb_decimal"] == pytest.approx(6.0, rel=1e-6)


def test_conservative_token_estimator_handles_empty_and_multibyte_utf8() -> None:
    assert estimate_tokens_conservative("") == 0
    ascii_tok = estimate_tokens_conservative("a" * 320)
    assert ascii_tok == 100
    # Devanagari characters are 3 UTF-8 bytes each -> conservatively produces higher token count
    hindi_tok = estimate_tokens_conservative("कर" * 50)  # 100 chars = 300 UTF-8 bytes
    assert hindi_tok == math.ceil(300 / 3.2)


def test_missing_caller_metadata_rejected_on_external_route() -> None:
    gate, _, _ = _make_minimal_gate()
    dec = gate.evaluate(
        EgressRequest(
            request_id="META-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=None,
            target_endpoint_id="eu-zdr",
            prompt_text="Routine clause with missing caller sensitivity tag.",
            expected_output_tokens=200,
        )
    )
    assert not dec.allowed
    assert dec.reason_code == "DENY_MISSING_METADATA"


def test_request_token_ceiling_blocks_prompt_stuffing_exfiltration() -> None:
    gate, _, _ = _make_minimal_gate()
    # Oversized prompt exceeding 50,000-token single-request cap
    huge_text = "clause word " * 20_000  # ~240,000 bytes -> ~75,000 conservative tokens
    dec = gate.evaluate(
        EgressRequest(
            request_id="STUFF-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-zdr",
            prompt_text=huge_text,
            expected_output_tokens=500,
        )
    )
    assert not dec.allowed
    assert dec.reason_code == "DENY_REQUEST_TOKEN_CEILING"


def test_unverified_zdr_and_missing_tls_pin_fail_closed() -> None:
    gate, _, _ = _make_minimal_gate()
    # us-unzdr has zdr_verified=False
    d_unzdr = gate.evaluate(
        EgressRequest(
            request_id="ZDR-0",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.PUBLIC,
            target_endpoint_id="us-unzdr",
            prompt_text="Public paragraph.",
        )
    )
    assert not d_unzdr.allowed
    assert d_unzdr.reason_code == "DENY_ZDR_UNVERIFIED"

    # Build endpoint with missing TLS pin
    p_key = b"k-pin"
    a_key = b"a-pin"
    ep = EndpointProfile(
        endpoint_id="eu-nopin",
        provider="NoPin",
        host="nopin.example",
        locality=EndpointLocality.EXTERNAL_REGIONAL,
        region="EU-DE",
        compulsion_set=frozenset({"EU"}),
        zdr_verified=True,
        zdr_attestation_id="ZDR-OK",
        zdr_attestation_expiry="2028-01-01",
        tls_pin_sha256="",
        max_allowed_class=DataClass.CONFIDENTIAL,
        price_per_mtok_in=1.0,
        price_per_mtok_out=2.0,
    )
    pol = sign_policy(
        EgressPolicy(
            policy_id="p-nopin",
            policy_version="1.0",
            organisation="Test",
            signed_by=("CISO",),
            valid_until="2028-01-01",
            zero_egress_mode=False,
            endpoints={"eu-nopin": ep},
            rules={
                "contract_review": WorkloadEgressRule(
                    workload_id="contract_review",
                    allowed_endpoints=frozenset({"eu-nopin"}),
                    allowed_tenants=frozenset({"EU_CLIENT"}),
                    required_regions_by_tenant={"EU_CLIENT": frozenset({"EU-DE"})},
                    forbidden_compulsion_jurisdictions=frozenset(),
                    compulsion_waiver_expiry=None,
                    required_external_transform=TransformMode.PSEUDONYMISE,
                    max_external_class=DataClass.CONFIDENTIAL,
                    max_reid_probability=0.05,
                    population_size_for_qi=1_000_000,
                    max_request_tokens=10_000,
                    monthly_egress_token_cap=1_000_000,
                    monthly_egress_usd_cap=100.0,
                )
            },
        ),
        p_key,
    )
    g2 = Framework10EgressGate(
        policy=pol,
        policy_signing_key=p_key,
        classifier=DeterministicClassifier(),
        audit_ledger=EgressAuditLedger(a_key),
    )
    d_nopin = g2.evaluate(
        EgressRequest(
            request_id="NOPIN-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-nopin",
            prompt_text="Standard clause.",
        )
    )
    assert not d_nopin.allowed
    assert d_nopin.reason_code == "DENY_TLS_PIN_MISSING"


def test_jurisdiction_violation_blocks_eu_tenant_on_non_eu_zdr_endpoint() -> None:
    p_key = b"k-jur"
    a_key = b"a-jur"
    ep_in = EndpointProfile(
        endpoint_id="in-zdr",
        provider="Mumbai ZDR",
        host="in.api.example",
        locality=EndpointLocality.EXTERNAL_REGIONAL,
        region="IN-MUM",
        compulsion_set=frozenset({"IN"}),
        zdr_verified=True,
        zdr_attestation_id="ZDR-IN",
        zdr_attestation_expiry="2028-01-01",
        tls_pin_sha256="sha256:in-pin",
        max_allowed_class=DataClass.CONFIDENTIAL,
        price_per_mtok_in=1.0,
        price_per_mtok_out=2.0,
    )
    pol = sign_policy(
        EgressPolicy(
            policy_id="p-jur",
            policy_version="1.0",
            organisation="Test",
            signed_by=("DPO",),
            valid_until="2028-01-01",
            zero_egress_mode=False,
            endpoints={"in-zdr": ep_in},
            rules={
                "contract_review": WorkloadEgressRule(
                    workload_id="contract_review",
                    allowed_endpoints=frozenset({"in-zdr"}),
                    allowed_tenants=frozenset({"EU_CLIENT"}),
                    required_regions_by_tenant={"EU_CLIENT": frozenset({"EU-DE", "EU-FR"})},
                    forbidden_compulsion_jurisdictions=frozenset(),
                    compulsion_waiver_expiry=None,
                    required_external_transform=TransformMode.PSEUDONYMISE,
                    max_external_class=DataClass.CONFIDENTIAL,
                    max_reid_probability=0.05,
                    population_size_for_qi=1_000_000,
                    max_request_tokens=10_000,
                    monthly_egress_token_cap=1_000_000,
                    monthly_egress_usd_cap=100.0,
                )
            },
        ),
        p_key,
    )
    g = Framework10EgressGate(
        policy=pol,
        policy_signing_key=p_key,
        classifier=DeterministicClassifier(),
        audit_ledger=EgressAuditLedger(a_key),
    )
    dec = g.evaluate(
        EgressRequest(
            request_id="JUR-1",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="in-zdr",
            prompt_text="Standard EU contract clause.",
        )
    )
    assert not dec.allowed
    assert dec.reason_code == "DENY_JURISDICTION_VIOLATION"


# ---------------------------------------------------------------------------
# 5. End-to-End Lab M / Lab O CLI & Summary Schema Verification
# ---------------------------------------------------------------------------


def test_lab_runner_executes_cleanly_and_validates_summary_schema() -> None:
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab failed: {proc.stderr}"
    assert SUMMARY_JSON.exists()
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    assert data["unit"] == 67
    assert data["consolidated_chapter"] == "18.6"
    # Section A checksums all pass
    assert all(data["section_a_classifier"]["checksum_tests"].values())
    assert data["section_a_classifier"]["overlap_resolution_probe"]["escalated_from_caller"]
    assert data["section_a_classifier"]["missing_metadata_fail_closed"]["effective_class"] == "SOVEREIGN_REGULATED"

    # Section D Aldermoor: 100% hard-block on external egress
    ald = data["section_d_aldermoor"]
    assert ald["external_block_rate_pct"] == 100.0
    assert ald["counts"]["external_leaked"] == 0
    assert ald["counts"]["local_allowed"] == 360
    assert ald["audit_chain_valid"] is True

    # Section E Saffron: EU ZDR allowed w/ pseudonymisation, US/high-QI/raw-PII/API-key blocked
    saf = data["section_e_saffron"]
    sc = saf["scenarios"]
    assert sc["SAF-01_eu_contract_zdr_ok"]["allowed"] is True
    assert sc["SAF-01_eu_contract_zdr_ok"]["action"] == "ALLOW_EGRESS_TRANSFORMED"
    assert sc["SAF-02_eu_contract_us_endpoint_blocked"]["allowed"] is False
    assert sc["SAF-03_eu_contract_high_qi_blocked"]["reason_code"] == "DENY_RESIDUAL_QI_RISK"
    assert sc["SAF-04_eu_contract_tls_pin_mismatch_blocked"]["reason_code"] == "DENY_TLS_PIN_MISMATCH"
    assert sc["SAF-05_in_invoice_raw_pii_external_blocked"]["allowed"] is False
    assert sc["SAF-06_in_invoice_local_vpc_allowed"]["action"] == "ALLOW_LOCAL"
    assert sc["SAF-07_tax_notice_pseudonymised_in_zdr_ok"]["allowed"] is True
    assert sc["SAF-08_coding_api_key_blocked"]["reason_code"] == "DENY_SECRET_CREDENTIAL_DETECTED"
    assert sc["SAF-09_eu_standby_adr0002_no_us_compulsion_ok"]["allowed"] is True

    # All 4 failure drills fail closed
    for drill in saf["failure_drills"].values():
        assert drill["allowed"] is False

    # Zero plaintext leakage in audit ledger
    assert all(saf["plaintext_leak_check"].values())
    assert saf["audit_chain_valid"] is True

    # Section G tamper tests all caught
    tamp = data["section_g_audit_and_perf"]["tamper_tests"]
    assert tamp["payload_mutation_detected"] is True
    assert tamp["entry_deletion_detected"] is True
    assert tamp["entry_swap_detected"] is True
    assert tamp["wrong_hmac_key_detected"] is True
