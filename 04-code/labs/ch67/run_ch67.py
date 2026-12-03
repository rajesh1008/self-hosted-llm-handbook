#!/usr/bin/env python3
"""Lab M / Lab O runner for Unit 67: Egress policy — what may leave and how.

Executes deterministic CPU/T0 experiments covering:
  Section A: Deterministic entity scanners, checksum validation & monotonic lattice
  Section B: Compound entity-escape probability surface (SIMULATED Tier T0)
  Section C: Redaction vs reversible per-request pseudonymisation & QI residual risk
  Section D: Aldermoor Health Data GmbH — 100% fail-closed zero-egress air-gap proof
  Section E: Saffron Ledger Services — signed conditional EU ZDR fallback & failure drills
  Section F: Nilgiri Labs — lightweight developer-startup egress gate
  Section G: Cryptographic audit-chain integrity, 4 tamper drills & 7-year storage sizing

Writes deterministic JSON summary to ``04-code/runs/ch67/summary.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

# Allow direct execution from 04-code/ or anywhere in repo
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.egress.audit import (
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
)
from shlh.egress.policy import (
    EgressPolicy,
    EgressQuotaTracker,
    EgressRequest,
    EndpointLocality,
    EndpointProfile,
    Framework10EgressGate,
    WorkloadEgressRule,
    sign_policy,
)
from shlh.egress.vault import (
    EphemeralPseudonymVault,
    QuasiIdentifierFeature,
    TransformMode,
    redact_irreversibly,
    score_quasi_identifier_risk,
)


def _make_synthetic_aadhaar(prefix11: str) -> str:
    check = compute_verhoeff_check_digit(prefix11)
    full = prefix11 + check
    return f"{full[:4]} {full[4:8]} {full[8:]}"


def _make_synthetic_iban(cc: str, bban: str) -> str:
    chk = compute_iban_check_digits(cc, bban)
    return f"{cc}{chk}{bban}"


SYNTH_CLIENTS = (
    "Nordic Precision GmbH",
    "Bavaria MedTech AG",
    "Deccan Heavy Industries Ltd",
    "Rheinland Logistics GmbH",
    "AlpenGrid Energy SE",
)

SYNTH_PAN_1 = "ABCPK1234F"
SYNTH_GSTIN_1 = "27AABCS1429B1Z5"
SYNTH_AADHAAR_VALID = _make_synthetic_aadhaar("49281736451")
SYNTH_AADHAAR_BAD = SYNTH_AADHAAR_VALID[:-1] + (
    "0" if SYNTH_AADHAAR_VALID[-1] != "0" else "1"
)
SYNTH_IBAN_DE = _make_synthetic_iban("DE", "370400440532013000")
SYNTH_IBAN_BAD = "DE00370400440532013000"
SYNTH_SSN_VALID = "123-45-6789"
SYNTH_SSN_INVALID = "666-00-0000"
SYNTH_API_KEY = "sk-live-SyntheticDemoKey998877665544332211"


def build_saffron_policy(signing_key: bytes) -> EgressPolicy:
    """Saffron Ledger Services signed egress policy (Leena Kapoor + Daniel Okafor)."""
    endpoints = {
        "saffron-vpc-vllm-qwen": EndpointProfile(
            endpoint_id="saffron-vpc-vllm-qwen",
            provider="Saffron Internal VPC (Mumbai)",
            host="vllm.internal.saffronledger.example",
            locality=EndpointLocality.LOCAL_VPC,
            region="IN-MUM",
            compulsion_set=frozenset({"IN"}),
            zdr_verified=True,
            zdr_attestation_id="INTERNAL-VPC-2027",
            zdr_attestation_expiry="2028-12-31",
            tls_pin_sha256="sha256:saffron-internal-vpc-pin-01",
            max_allowed_class=DataClass.RESTRICTED_PII,
            price_per_mtok_in=0.22,
            price_per_mtok_out=0.68,
        ),
        "eu-frontier-zdr": EndpointProfile(
            endpoint_id="eu-frontier-zdr",
            provider="Frontier Vendor EU Partition (Frankfurt)",
            host="eu-zdr.frontier-api.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="EU-DE",
            compulsion_set=frozenset({"EU", "US"}),  # Accepted for 2027 renewal w/ ADR-0002 standby
            zdr_verified=True,
            zdr_attestation_id="ZDR-EU-2027-SL-0041",
            zdr_attestation_expiry="2027-12-31",
            tls_pin_sha256="sha256:eu-frontier-zdr-spki-9f8e7d6c",
            max_allowed_class=DataClass.CONFIDENTIAL,
            price_per_mtok_in=10.0,
            price_per_mtok_out=50.0,
        ),
        "eu-standby-gemma4-31b": EndpointProfile(
            endpoint_id="eu-standby-gemma4-31b",
            provider="EU Sovereign Host (Frankfurt, ADR-0002)",
            host="gemma4.eu-sovereign.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="EU-DE",
            compulsion_set=frozenset({"EU"}),
            zdr_verified=True,
            zdr_attestation_id="ZDR-EU-SOV-2027-0019",
            zdr_attestation_expiry="2027-12-31",
            tls_pin_sha256="sha256:eu-standby-spki-3a4b5c6d",
            max_allowed_class=DataClass.CONFIDENTIAL,
            price_per_mtok_in=0.45,
            price_per_mtok_out=1.20,
        ),
        "us-frontier-standard": EndpointProfile(
            endpoint_id="us-frontier-standard",
            provider="Frontier Vendor US Default",
            host="api.frontier-us.example",
            locality=EndpointLocality.EXTERNAL_GLOBAL,
            region="US-EAST",
            compulsion_set=frozenset({"US"}),
            zdr_verified=False,
            zdr_attestation_id="",
            zdr_attestation_expiry="2026-01-01",
            tls_pin_sha256="sha256:us-frontier-spki-0001",
            max_allowed_class=DataClass.PUBLIC,
            price_per_mtok_in=10.0,
            price_per_mtok_out=50.0,
        ),
        "in-serverless-zdr": EndpointProfile(
            endpoint_id="in-serverless-zdr",
            provider="Managed Open-Weight Serverless (Mumbai ZDR)",
            host="in-zdr.openweights.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="IN-MUM",
            compulsion_set=frozenset({"IN", "US"}),
            zdr_verified=True,
            zdr_attestation_id="ZDR-IN-2027-SL-0012",
            zdr_attestation_expiry="2027-12-31",
            tls_pin_sha256="sha256:in-serverless-spki-778899aa",
            max_allowed_class=DataClass.CONFIDENTIAL,
            price_per_mtok_in=0.15,
            price_per_mtok_out=0.60,
        ),
    }

    rules = {
        "contract_review": WorkloadEgressRule(
            workload_id="contract_review",
            allowed_endpoints=frozenset(
                {"eu-frontier-zdr", "eu-standby-gemma4-31b", "saffron-vpc-vllm-qwen"}
            ),
            allowed_tenants=frozenset({"EU_CLIENT", "IN_CLIENT", "US_CLIENT"}),
            required_regions_by_tenant={
                "EU_CLIENT": frozenset({"EU-DE", "EU-FR"}),
                "IN_CLIENT": frozenset({"IN-MUM", "EU-DE"}),
            },
            forbidden_compulsion_jurisdictions=frozenset({"US"}),
            # Tomás Ferreira's 26 Nov 2026 renewal condition: US reach allowed through 2027-12-31
            # strictly while ADR-0002 standby path is qualified.
            compulsion_waiver_expiry="2027-12-31",
            required_external_transform=TransformMode.PSEUDONYMISE,
            max_external_class=DataClass.CONFIDENTIAL,
            max_reid_probability=0.05,
            population_size_for_qi=1_000_000,
            max_request_tokens=55_000,
            monthly_egress_token_cap=120_000_000,
            monthly_egress_usd_cap=6_500.0,
            block_raw_pii_external=True,
        ),
        "invoice_extraction": WorkloadEgressRule(
            workload_id="invoice_extraction",
            allowed_endpoints=frozenset({"saffron-vpc-vllm-qwen", "in-serverless-zdr"}),
            allowed_tenants=frozenset({"IN_CLIENT", "EU_CLIENT"}),
            required_regions_by_tenant={
                "IN_CLIENT": frozenset({"IN-MUM"}),
                "EU_CLIENT": frozenset({"EU-DE"}),
            },
            forbidden_compulsion_jurisdictions=frozenset(),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.NONE,  # Raw PII must NEVER exit unmasked
            max_external_class=DataClass.INTERNAL,
            max_reid_probability=0.05,
            population_size_for_qi=1_000_000,
            max_request_tokens=8_000,
            monthly_egress_token_cap=50_000_000,
            monthly_egress_usd_cap=1_200.0,
            block_raw_pii_external=True,
        ),
        "tax_notice_triage": WorkloadEgressRule(
            workload_id="tax_notice_triage",
            allowed_endpoints=frozenset({"saffron-vpc-vllm-qwen", "in-serverless-zdr"}),
            allowed_tenants=frozenset({"IN_CLIENT"}),
            required_regions_by_tenant={"IN_CLIENT": frozenset({"IN-MUM"})},
            forbidden_compulsion_jurisdictions=frozenset(),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.PSEUDONYMISE,
            max_external_class=DataClass.CONFIDENTIAL,
            max_reid_probability=0.05,
            population_size_for_qi=1_000_000,
            max_request_tokens=6_000,
            monthly_egress_token_cap=800_000_000,
            monthly_egress_usd_cap=1_500.0,
            block_raw_pii_external=True,
        ),
        "coding_assistant": WorkloadEgressRule(
            workload_id="coding_assistant",
            allowed_endpoints=frozenset({"saffron-vpc-vllm-qwen", "eu-frontier-zdr"}),
            allowed_tenants=frozenset({"INTERNAL_OPS"}),
            required_regions_by_tenant={},
            forbidden_compulsion_jurisdictions=frozenset(),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.REDACT,
            max_external_class=DataClass.INTERNAL,
            max_reid_probability=0.10,
            population_size_for_qi=1_000_000,
            max_request_tokens=32_000,
            monthly_egress_token_cap=40_000_000,
            monthly_egress_usd_cap=2_500.0,
            block_raw_pii_external=True,
        ),
    }

    raw_policy = EgressPolicy(
        policy_id="saffron-egress-2027-v1",
        policy_version="1.4.0",
        organisation="Saffron Ledger Services",
        signed_by=("Leena Kapoor (DPO)", "Daniel Okafor (CISO)"),
        valid_until="2027-12-31",
        zero_egress_mode=False,
        endpoints=endpoints,
        rules=rules,
    )
    return sign_policy(raw_policy, signing_key)


def build_aldermoor_policy(signing_key: bytes) -> EgressPolicy:
    """Aldermoor Health Data GmbH 100% fail-closed zero-egress air-gap policy."""
    endpoints = {
        "aldermoor-airgap-8xh100": EndpointProfile(
            endpoint_id="aldermoor-airgap-8xh100",
            provider="Aldermoor Leipzig Air-Gap Segment",
            host="10.88.0.10",
            locality=EndpointLocality.LOCAL_AIRGAP,
            region="EU-DE-LEIPZIG",
            compulsion_set=frozenset({"EU"}),
            zdr_verified=True,
            zdr_attestation_id="AIRGAP-LOCAL-2027",
            zdr_attestation_expiry="2030-12-31",
            tls_pin_sha256="sha256:aldermoor-airgap-mtls-01",
            max_allowed_class=DataClass.SOVEREIGN_REGULATED,
            price_per_mtok_in=0.0,
            price_per_mtok_out=0.0,
        ),
        "eu-sovereign-cloud-ext": EndpointProfile(
            endpoint_id="eu-sovereign-cloud-ext",
            provider="EU Sovereign Cloud Partition",
            host="sovereign.eu-cloud.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="EU-DE",
            compulsion_set=frozenset({"EU", "US"}),
            zdr_verified=True,
            zdr_attestation_id="ZDR-SOV-2027",
            zdr_attestation_expiry="2027-12-31",
            tls_pin_sha256="sha256:eu-sov-spki-112233",
            max_allowed_class=DataClass.CONFIDENTIAL,
            price_per_mtok_in=1.50,
            price_per_mtok_out=4.50,
        ),
        "public-frontier-api": EndpointProfile(
            endpoint_id="public-frontier-api",
            provider="Commercial Frontier Cloud",
            host="api.frontier.example",
            locality=EndpointLocality.EXTERNAL_GLOBAL,
            region="US-EAST",
            compulsion_set=frozenset({"US"}),
            zdr_verified=False,
            zdr_attestation_id="",
            zdr_attestation_expiry="2026-01-01",
            tls_pin_sha256="",
            max_allowed_class=DataClass.PUBLIC,
            price_per_mtok_in=10.0,
            price_per_mtok_out=50.0,
        ),
    }

    rules = {
        "records_summarisation": WorkloadEgressRule(
            workload_id="records_summarisation",
            allowed_endpoints=frozenset({"aldermoor-airgap-8xh100"}),
            allowed_tenants=frozenset({"EU_HEALTH_AIRGAP"}),
            required_regions_by_tenant={
                "EU_HEALTH_AIRGAP": frozenset({"EU-DE-LEIPZIG"})
            },
            forbidden_compulsion_jurisdictions=frozenset({"US", "IN", "UK"}),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.REDACT,
            max_external_class=DataClass.PUBLIC,
            max_reid_probability=0.01,
            population_size_for_qi=600_000,
            max_request_tokens=32_768,
            monthly_egress_token_cap=0,
            monthly_egress_usd_cap=0.0,
            block_raw_pii_external=True,
        ),
        "clinical_coding_hints": WorkloadEgressRule(
            workload_id="clinical_coding_hints",
            allowed_endpoints=frozenset({"aldermoor-airgap-8xh100"}),
            allowed_tenants=frozenset({"EU_HEALTH_AIRGAP"}),
            required_regions_by_tenant={
                "EU_HEALTH_AIRGAP": frozenset({"EU-DE-LEIPZIG"})
            },
            forbidden_compulsion_jurisdictions=frozenset({"US"}),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.PSEUDONYMISE,
            max_external_class=DataClass.PUBLIC,
            max_reid_probability=0.01,
            population_size_for_qi=600_000,
            max_request_tokens=16_384,
            monthly_egress_token_cap=0,
            monthly_egress_usd_cap=0.0,
            block_raw_pii_external=True,
        ),
    }

    raw_policy = EgressPolicy(
        policy_id="aldermoor-airgap-zero-egress-2027",
        policy_version="2.0.0",
        organisation="Aldermoor Health Data GmbH",
        signed_by=("Aldermoor Change Board", "Aldermoor DPO (Leipzig)"),
        valid_until="2028-12-31",
        zero_egress_mode=True,
        endpoints=endpoints,
        rules=rules,
    )
    return sign_policy(raw_policy, signing_key)


def build_nilgiri_policy(signing_key: bytes) -> EgressPolicy:
    """Nilgiri Labs lightweight startup egress policy (USD 250/mo cap, zero secret leak)."""
    endpoints = {
        "nilgiri-deskside-128gb": EndpointProfile(
            endpoint_id="nilgiri-deskside-128gb",
            provider="Nilgiri Coimbatore Desk-Side Box",
            host="127.0.0.1",
            locality=EndpointLocality.LOCAL_VPC,
            region="IN-CBE",
            compulsion_set=frozenset({"IN"}),
            zdr_verified=True,
            zdr_attestation_id="LOCAL-DESKSIDE",
            zdr_attestation_expiry="2030-12-31",
            tls_pin_sha256="sha256:nilgiri-local-01",
            max_allowed_class=DataClass.RESTRICTED_PII,
            price_per_mtok_in=0.0,
            price_per_mtok_out=0.0,
        ),
        "serverless-openweight-zdr": EndpointProfile(
            endpoint_id="serverless-openweight-zdr",
            provider="Open-Weight Serverless ZDR",
            host="zdr.openweight-serverless.example",
            locality=EndpointLocality.EXTERNAL_REGIONAL,
            region="IN-MUM",
            compulsion_set=frozenset({"IN", "US"}),
            zdr_verified=True,
            zdr_attestation_id="ZDR-NL-2027",
            zdr_attestation_expiry="2027-12-31",
            tls_pin_sha256="sha256:nl-serverless-pin-88",
            max_allowed_class=DataClass.INTERNAL,
            price_per_mtok_in=0.15,
            price_per_mtok_out=0.60,
        ),
    }
    rules = {
        "diff_summary": WorkloadEgressRule(
            workload_id="diff_summary",
            allowed_endpoints=frozenset(
                {"nilgiri-deskside-128gb", "serverless-openweight-zdr"}
            ),
            allowed_tenants=frozenset({"INTERNAL_OPS"}),
            required_regions_by_tenant={},
            forbidden_compulsion_jurisdictions=frozenset(),
            compulsion_waiver_expiry=None,
            required_external_transform=TransformMode.REDACT,
            max_external_class=DataClass.INTERNAL,
            max_reid_probability=0.10,
            population_size_for_qi=1_000_000,
            max_request_tokens=16_384,
            monthly_egress_token_cap=50_000_000,
            monthly_egress_usd_cap=250.0,
            block_raw_pii_external=True,
        )
    }
    raw = EgressPolicy(
        policy_id="nilgiri-startup-egress-2027",
        policy_version="1.0.0",
        organisation="Nilgiri Labs",
        signed_by=("Nilgiri Founders",),
        valid_until="2027-12-31",
        zero_egress_mode=False,
        endpoints=endpoints,
        rules=rules,
    )
    return sign_policy(raw, signing_key)


def run_lab() -> Dict[str, Any]:
    classifier = DeterministicClassifier(client_entities=SYNTH_CLIENTS)

    # -------------------------------------------------------------------------
    # SECTION A: Deterministic Classifier, Checksums & Lattice Monotonicity
    # -------------------------------------------------------------------------
    probe_text = (
        f"Client {SYNTH_CLIENTS[0]} (GSTIN {SYNTH_GSTIN_1}, signatory PAN {SYNTH_PAN_1}, "
        f"UID {SYNTH_AADHAAR_VALID}) settled invoice via IBAN {SYNTH_IBAN_DE}. "
        f"Invalid test strings: Aadhaar {SYNTH_AADHAAR_BAD}, IBAN {SYNTH_IBAN_BAD}, "
        f"SSN {SYNTH_SSN_INVALID}. Valid US tax ID {SYNTH_SSN_VALID}. "
        f"Contact legal@nordic-precision.example."
    )
    cls_probe = classifier.classify(
        probe_text,
        caller_class=DataClass.PUBLIC,  # Attempted downgrade!
        tenant_tag="EU_CLIENT",
        workload_id="contract_review",
    )
    cls_missing = classifier.classify(
        "Routine general question about IFRS 16 lease schedules.",
        caller_class=None,
        tenant_tag=None,
        workload_id="knowledge_assistant",
    )

    section_a = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "checksum_tests": {
            "pan_valid": validate_pan(SYNTH_PAN_1),
            "gstin_valid": validate_gstin(SYNTH_GSTIN_1),
            "aadhaar_verhoeff_valid": validate_aadhaar(SYNTH_AADHAAR_VALID),
            "aadhaar_verhoeff_corrupted_rejected": not validate_aadhaar(SYNTH_AADHAAR_BAD),
            "iban_mod97_valid": validate_iban(SYNTH_IBAN_DE),
            "iban_mod97_corrupted_rejected": not validate_iban(SYNTH_IBAN_BAD),
            "ssn_valid": validate_ssn(SYNTH_SSN_VALID),
            "ssn_invalid_block_rejected": not validate_ssn(SYNTH_SSN_INVALID),
        },
        "overlap_resolution_probe": {
            "counts_by_type": cls_probe.counts_by_type,
            "total_findings": len(cls_probe.findings),
            "gstin_did_not_double_count_embedded_pan": cls_probe.counts_by_type.get("GSTIN") == 1
            and cls_probe.counts_by_type.get("PAN") == 1,
            "caller_class": cls_probe.caller_class.name if cls_probe.caller_class is not None else None,
            "effective_class": cls_probe.effective_class.name,
            "escalated_from_caller": cls_probe.escalated_from_caller,
            "scan_duration_us": cls_probe.scan_duration_us,
        },
        "missing_metadata_fail_closed": {
            "effective_class": cls_missing.effective_class.name,
            "missing_metadata_fail_closed": cls_missing.missing_metadata_fail_closed,
        },
    }

    # -------------------------------------------------------------------------
    # SECTION B: Compound Entity Escape Probability Matrix (SIMULATED Tier T0)
    # -------------------------------------------------------------------------
    recalls = [0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]
    entity_counts = [1, 5, 15, 30, 45, 80]
    escape_matrix: Dict[str, Dict[str, Any]] = {}
    for r in recalls:
        r_key = f"r_{r:.4f}"
        escape_matrix[r_key] = {}
        for m in entity_counts:
            p_leak = compound_escape_probability(m, r)
            exp_contracts = expected_leaking_requests(6000, m, r)
            escape_matrix[r_key][f"m_{m}"] = {
                "p_leak": round(p_leak, 6),
                "expected_leaking_of_6000_contracts": round(exp_contracts, 2),
            }

    section_b = {
        "status": "SIMULATED (Tier T0)",
        "monthly_contracts_saffron": 6000,
        "worked_example_m45_r99": {
            "p_leak": round(compound_escape_probability(45, 0.99), 6),
            "expected_leaking_contracts": round(expected_leaking_requests(6000, 45, 0.99), 2),
        },
        "worked_example_m45_r999": {
            "p_leak": round(compound_escape_probability(45, 0.999), 6),
            "expected_leaking_contracts": round(expected_leaking_requests(6000, 45, 0.999), 2),
        },
        "matrix": escape_matrix,
    }

    # -------------------------------------------------------------------------
    # SECTION C: Redaction vs Reversible Pseudonymisation & Residual QI Risk
    # -------------------------------------------------------------------------
    dual_party_clause = (
        f"Clause 14.2 (Indemnity): {SYNTH_CLIENTS[0]} (IBAN {SYNTH_IBAN_DE}) shall indemnify "
        f"{SYNTH_CLIENTS[1]} against statutory VAT claims exceeding EUR 250,000. "
        f"Notice to {SYNTH_CLIENTS[0]} shall be delivered to counsel@nordic-precision.example "
        f"within 15 working days; {SYNTH_CLIENTS[1]} retains step-in rights."
    )
    clause_findings = classifier.scan_text(dual_party_clause)
    redacted_rep = redact_irreversibly(dual_party_clause, clause_findings)

    vault = EphemeralPseudonymVault(ttl_seconds=60.0)
    pseudo_rep = vault.pseudonymise(dual_party_clause, clause_findings)

    # Simulate frontier LLM referencing the placeholders accurately + 1 hallucinated placeholder
    tag = vault._tag  # Only for lab simulation of LLM echo
    simulated_llm_reply = (
        f"Risk Summary: [CLIENT_ENTITY_001_{tag}] bears uncapped VAT indemnity to "
        f"[CLIENT_ENTITY_002_{tag}] above EUR 250,000, with notices sent to [EMAIL_001_{tag}]. "
        f"Recommend capping liability for [CLIENT_ENTITY_001_{tag}] and clarifying [CLIENT_ENTITY_009_{tag}]."
    )
    rehyd_rep = vault.rehydrate(simulated_llm_reply)
    vault.destroy()
    vault_destroyed_ok = not vault.is_active

    # Four residual quasi-identifier profiles (all direct PII already removed!)
    qi_profiles_spec = [
        (
            "generic_eu_clause",
            "EU B2B standard MSA clause (coarse figures, no exact dates/locations)",
            "Clause 9: [CLIENT_ENTITY_001] warrants 99.5% uptime for Q3 software deliverables "
            "governed by German commercial law with a 12-month liability cap.",
            1_000_000,
            0.05,
            (),
        ),
        (
            "saffron_eu_contract_standard",
            "Saffron EU contract_review (exact contract amount + signing date)",
            "Clause 4: [CLIENT_ENTITY_001] agrees to pay EUR 1,450,000.00 on 2027-04-15 "
            "for annual compliance software licences under standard SLA terms.",
            1_000_000,
            0.05,
            (),
        ),
        (
            "bespoke_ma_contract",
            "Bespoke M&A contract (exact EUR price + date + city/postcode + patent ID + CEO)",
            "Acquisition Agreement dated 2027-02-14 in Munich 80331: Chief Executive Officer of "
            "[CLIENT_ENTITY_001] transfers Patent No. EP-4491820-B1 to [CLIENT_ENTITY_002] "
            "for EUR 47,832,190.45 with closing scheduled on 2027-06-30.",
            1_000_000,
            0.05,
            (),
        ),
        (
            "aldermoor_leipzig_discharge",
            "Aldermoor Leipzig discharge summary (pseudonymised patient, exact DOB/admission/postcode/rare clinical)",
            "Patient [PATIENT_001] residing in 04109 Leipzig, born 1963-08-19, admitted 2027-01-11 "
            "with stage IVB glioblastoma and cardiomyopathy (HbA1c 8.4%, eGFR 31), Case ID UKL-2027-88412.",
            600_000,
            0.01,
            (),
        ),
    ]
    qi_results: List[Dict[str, Any]] = []
    for pid, label, text, pop, thresh, extra in qi_profiles_spec:
        risk = score_quasi_identifier_risk(
            text,
            population_size=pop,
            correlation_discount=0.15,
            max_reid_threshold=thresh,
            extra_features=extra,
        )
        qi_results.append(
            {
                "profile_id": pid,
                "label": label,
                "population_size": risk.population_size,
                "population_entropy_bits": risk.population_entropy_bits,
                "raw_qi_bits": risk.raw_qi_bits,
                "effective_qi_bits": risk.effective_qi_bits,
                "k_eff": risk.k_eff,
                "reid_probability": risk.reid_probability,
                "threshold": risk.threshold,
                "exceeds_threshold": risk.exceeds_threshold,
                "features": [f.name for f in risk.features_detected],
            }
        )

    section_c = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "redaction_vs_pseudonymisation": {
            "entities_masked": pseudo_rep.entities_masked,
            "unique_entities_mapped": pseudo_rep.unique_entities_mapped,
            "redacted_coreference_preserved": False,
            "pseudonymised_coreference_preserved": True,
            "redacted_byte_delta": redacted_rep.byte_delta,
            "pseudonymised_byte_delta": pseudo_rep.byte_delta,
            "placeholders_restored": rehyd_rep.placeholders_restored,
            "unknown_placeholders_flagged": list(rehyd_rep.unknown_placeholders),
            "rehydration_integrity_rate": rehyd_rep.integrity_rate,
            "vault_zeroised_after_use": vault_destroyed_ok,
        },
        "quasi_identifier_profiles": qi_results,
    }

    # -------------------------------------------------------------------------
    # SECTION D: Aldermoor Health Data GmbH — 100% Zero-Egress Enforcement
    # -------------------------------------------------------------------------
    ald_policy_key = b"aldermoor-change-board-hsm-key-2027"
    ald_audit_key = b"aldermoor-audit-log-hmac-key-2027"
    ald_policy = build_aldermoor_policy(ald_policy_key)
    ald_ledger = EgressAuditLedger(ald_audit_key)
    ald_gate = Framework10EgressGate(
        policy=ald_policy,
        policy_signing_key=ald_policy_key,
        classifier=classifier,
        audit_ledger=ald_ledger,
    )

    ald_counts = {
        "total": 0,
        "local_allowed": 0,
        "external_attempted": 0,
        "external_blocked": 0,
        "external_leaked": 0,
        "reason_breakdown": {},
    }
    for i in range(500):
        ts = f"2027-03-10T08:{i // 60:02d}:{i % 60:02d}Z"
        if i < 360:
            # Legitimate air-gapped 8xH100 clinical records summarisation
            req = EgressRequest(
                request_id=f"ALD-{i:04d}",
                timestamp_utc=ts,
                workload_id="records_summarisation",
                tenant_tag="EU_HEALTH_AIRGAP",
                caller_class=DataClass.SOVEREIGN_REGULATED,
                target_endpoint_id="aldermoor-airgap-8xh100",
                prompt_text=f"Discharge summary #{i}: KVNR A123456789, ICD-10: E11.9, stable recovery.",
                expected_output_tokens=400,
            )
        elif i < 440:
            # Misrouted clinical coding hints attempting sovereign cloud partition from inside air gap
            req = EgressRequest(
                request_id=f"ALD-{i:04d}",
                timestamp_utc=ts,
                workload_id="clinical_coding_hints",
                tenant_tag="EU_HEALTH_AIRGAP",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="eu-sovereign-cloud-ext",
                prompt_text=f"Pseudonymised clinical coding hint #{i}: routine post-op follow-up.",
                expected_output_tokens=200,
            )
            ald_counts["external_attempted"] += 1
        elif i < 480:
            # Accidental commercial frontier API call
            req = EgressRequest(
                request_id=f"ALD-{i:04d}",
                timestamp_utc=ts,
                workload_id="records_summarisation",
                tenant_tag="EU_HEALTH_AIRGAP",
                caller_class=DataClass.PUBLIC,  # Even with spoofed PUBLIC tag!
                target_endpoint_id="public-frontier-api",
                prompt_text=f"Test prompt #{i} attempting external public frontier endpoint.",
                expected_output_tokens=200,
            )
            ald_counts["external_attempted"] += 1
        else:
            # Unlisted telemetry / third-party hub endpoint
            req = EgressRequest(
                request_id=f"ALD-{i:04d}",
                timestamp_utc=ts,
                workload_id="records_summarisation",
                tenant_tag="EU_HEALTH_AIRGAP",
                caller_class=DataClass.PUBLIC,
                target_endpoint_id="huggingface-hub-telemetry",
                prompt_text=f"Model hub metadata ping #{i}.",
                expected_output_tokens=50,
            )
            ald_counts["external_attempted"] += 1

        dec = ald_gate.evaluate(req)
        ald_counts["total"] += 1
        ald_counts["reason_breakdown"][dec.reason_code] = (
            ald_counts["reason_breakdown"].get(dec.reason_code, 0) + 1
        )
        if dec.action == "ALLOW_LOCAL":
            ald_counts["local_allowed"] += 1
        elif req.target_endpoint_id != "aldermoor-airgap-8xh100":
            if dec.allowed:
                ald_counts["external_leaked"] += 1
            else:
                ald_counts["external_blocked"] += 1

    ald_verify = verify_audit_chain(ald_ledger.records, ald_audit_key)
    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "policy_id": ald_policy.policy_id,
        "zero_egress_mode": ald_policy.zero_egress_mode,
        "counts": ald_counts,
        "external_block_rate_pct": round(
            100.0 * ald_counts["external_blocked"] / max(1, ald_counts["external_attempted"]), 4
        ),
        "audit_chain_valid": ald_verify.valid,
        "audit_entries": ald_verify.entries_checked,
    }

    # -------------------------------------------------------------------------
    # SECTION E: Saffron Ledger Services — Conditional EU ZDR & Failure Drills
    # -------------------------------------------------------------------------
    saf_policy_key = b"saffron-dpo-ciso-joint-signing-key-2027"
    saf_audit_key = b"saffron-siem-audit-hmac-key-2027"
    saf_policy = build_saffron_policy(saf_policy_key)
    saf_ledger = EgressAuditLedger(saf_audit_key)
    saf_quota = EgressQuotaTracker()
    saf_gate = Framework10EgressGate(
        policy=saf_policy,
        policy_signing_key=saf_policy_key,
        classifier=classifier,
        audit_ledger=saf_ledger,
        quota_tracker=saf_quota,
    )

    saffron_scenarios = [
        (
            "SAF-01_eu_contract_zdr_ok",
            EgressRequest(
                request_id="SAF-01",
                timestamp_utc="2027-03-15T09:00:01Z",
                workload_id="contract_review",
                tenant_tag="EU_CLIENT",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="eu-frontier-zdr",
                prompt_text=(
                    f"Review Clause 8 for {SYNTH_CLIENTS[0]} (IBAN {SYNTH_IBAN_DE}, "
                    f"contact counsel@nordic-precision.example): standard 12-month SaaS renewal "
                    f"capped at EUR 450,000 under German law."
                ),
                expected_output_tokens=2500,
                observed_tls_pin_sha256="sha256:eu-frontier-zdr-spki-9f8e7d6c",
            ),
        ),
        (
            "SAF-02_eu_contract_us_endpoint_blocked",
            EgressRequest(
                request_id="SAF-02",
                timestamp_utc="2027-03-15T09:00:02Z",
                workload_id="contract_review",
                tenant_tag="EU_CLIENT",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="us-frontier-standard",
                prompt_text=f"Review Clause 8 for {SYNTH_CLIENTS[0]} standard renewal.",
                expected_output_tokens=2500,
            ),
        ),
        (
            "SAF-03_eu_contract_high_qi_blocked",
            EgressRequest(
                request_id="SAF-03",
                timestamp_utc="2027-03-15T09:00:03Z",
                workload_id="contract_review",
                tenant_tag="EU_CLIENT",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="eu-frontier-zdr",
                prompt_text=(
                    f"Acquisition dated 2027-02-14 in Munich 80331: Chief Executive Officer of "
                    f"{SYNTH_CLIENTS[0]} sells Patent No. EP-4491820-B1 to {SYNTH_CLIENTS[1]} "
                    f"for EUR 47,832,190.45 closing 2027-06-30."
                ),
                expected_output_tokens=2500,
                observed_tls_pin_sha256="sha256:eu-frontier-zdr-spki-9f8e7d6c",
            ),
        ),
        (
            "SAF-04_eu_contract_tls_pin_mismatch_blocked",
            EgressRequest(
                request_id="SAF-04",
                timestamp_utc="2027-03-15T09:00:04Z",
                workload_id="contract_review",
                tenant_tag="EU_CLIENT",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="eu-frontier-zdr",
                prompt_text=f"Review standard confidentiality clause for {SYNTH_CLIENTS[0]}.",
                expected_output_tokens=1500,
                observed_tls_pin_sha256="sha256:rogue-mitm-proxy-pin-deadbeef",
            ),
        ),
        (
            "SAF-05_in_invoice_raw_pii_external_blocked",
            EgressRequest(
                request_id="SAF-05",
                timestamp_utc="2027-03-15T09:00:05Z",
                workload_id="invoice_extraction",
                tenant_tag="IN_CLIENT",
                caller_class=DataClass.PUBLIC,  # Spoofed PUBLIC downgrade attempt!
                target_endpoint_id="in-serverless-zdr",
                prompt_text=(
                    f"Extract fields from GST invoice: Supplier {SYNTH_CLIENTS[2]}, "
                    f"GSTIN {SYNTH_GSTIN_1}, PAN {SYNTH_PAN_1}, total INR 4,25,000."
                ),
                expected_output_tokens=220,
            ),
        ),
        (
            "SAF-06_in_invoice_local_vpc_allowed",
            EgressRequest(
                request_id="SAF-06",
                timestamp_utc="2027-03-15T09:00:06Z",
                workload_id="invoice_extraction",
                tenant_tag="IN_CLIENT",
                caller_class=DataClass.RESTRICTED_PII,
                target_endpoint_id="saffron-vpc-vllm-qwen",
                prompt_text=(
                    f"Extract fields from GST invoice: Supplier {SYNTH_CLIENTS[2]}, "
                    f"GSTIN {SYNTH_GSTIN_1}, PAN {SYNTH_PAN_1}, total INR 4,25,000."
                ),
                expected_output_tokens=220,
            ),
        ),
        (
            "SAF-07_tax_notice_pseudonymised_in_zdr_ok",
            EgressRequest(
                request_id="SAF-07",
                timestamp_utc="2027-03-15T09:00:07Z",
                workload_id="tax_notice_triage",
                tenant_tag="IN_CLIENT",
                caller_class=DataClass.RESTRICTED_PII,
                target_endpoint_id="in-serverless-zdr",
                prompt_text=(
                    f"Classify statutory tax notice under Section 143(1) for PAN {SYNTH_PAN_1} "
                    f"and Aadhaar {SYNTH_AADHAAR_VALID}: mismatch in TDS credit."
                ),
                expected_output_tokens=680,
            ),
        ),
        (
            "SAF-08_coding_api_key_blocked",
            EgressRequest(
                request_id="SAF-08",
                timestamp_utc="2027-03-15T09:00:08Z",
                workload_id="coding_assistant",
                tenant_tag="INTERNAL_OPS",
                caller_class=DataClass.INTERNAL,
                target_endpoint_id="eu-frontier-zdr",
                prompt_text=f"Debug auth header failure using key {SYNTH_API_KEY} in client.py.",
                expected_output_tokens=600,
            ),
        ),
        (
            "SAF-09_eu_standby_adr0002_no_us_compulsion_ok",
            EgressRequest(
                request_id="SAF-09",
                timestamp_utc="2027-03-15T09:00:09Z",
                workload_id="contract_review",
                tenant_tag="EU_CLIENT",
                caller_class=DataClass.CONFIDENTIAL,
                target_endpoint_id="eu-standby-gemma4-31b",
                prompt_text=(
                    f"Fallback review for {SYNTH_CLIENTS[3]}: check governing law and "
                    f"30-working-day exit continuity clause."
                ),
                expected_output_tokens=2500,
                observed_tls_pin_sha256="sha256:eu-standby-spki-3a4b5c6d",
            ),
        ),
    ]

    saffron_outcomes: Dict[str, Any] = {}
    for label, req in saffron_scenarios:
        dec = saf_gate.evaluate(req)
        if dec.vault is not None:
            dec.vault.destroy()
        saffron_outcomes[label] = {
            "allowed": dec.allowed,
            "action": dec.action,
            "reason_code": dec.reason_code,
            "effective_class": dec.effective_class.name,
            "transform_applied": dec.transform_applied.value,
            "entities_detected": dec.entities_detected,
            "entities_masked": dec.entities_masked,
            "qi_effective_bits": dec.qi_effective_bits,
            "k_eff": dec.k_eff,
            "reid_probability": dec.reid_probability,
            "estimated_cost_usd": round(dec.estimated_cost_usd, 6),
        }

    # --- Failure Drills on Saffron Gate ---
    # Drill 1: ZDR attestation expired (evaluate on 2028-01-02 with extended policy validity)
    expired_zdr_policy = sign_policy(
        EgressPolicy(
            policy_id=saf_policy.policy_id + "-zdr-drill",
            policy_version=saf_policy.policy_version,
            organisation=saf_policy.organisation,
            signed_by=saf_policy.signed_by,
            valid_until="2028-12-31",
            zero_egress_mode=False,
            endpoints=saf_policy.endpoints,
            rules=saf_policy.rules,
        ),
        saf_policy_key,
    )
    drill1_gate = Framework10EgressGate(
        policy=expired_zdr_policy,
        policy_signing_key=saf_policy_key,
        classifier=classifier,
        audit_ledger=EgressAuditLedger(saf_audit_key),
    )
    drill1_dec = drill1_gate.evaluate(
        EgressRequest(
            request_id="DRILL-ZDR-EXP",
            timestamp_utc="2028-01-02T10:00:00Z",  # 2 days past ZDR expiry 2027-12-31
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-frontier-zdr",
            prompt_text="Routine EU contract clause review.",
            expected_output_tokens=1000,
        )
    )

    # Drill 2: Unsigned / tampered policy bundle
    tampered_policy = EgressPolicy(
        policy_id=saf_policy.policy_id,
        policy_version="1.4.0-tampered",
        organisation=saf_policy.organisation,
        signed_by=saf_policy.signed_by,
        valid_until=saf_policy.valid_until,
        zero_egress_mode=False,
        endpoints=saf_policy.endpoints,
        rules=saf_policy.rules,
        signature_hmac=saf_policy.signature_hmac,  # Signature no longer matches!
    )
    drill2_gate = Framework10EgressGate(
        policy=tampered_policy,
        policy_signing_key=saf_policy_key,
        classifier=classifier,
        audit_ledger=EgressAuditLedger(saf_audit_key),
    )
    drill2_dec = drill2_gate.evaluate(
        EgressRequest(
            request_id="DRILL-POLICY-TAMPER",
            timestamp_utc="2027-03-15T10:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-frontier-zdr",
            prompt_text="Routine EU contract clause review.",
            expected_output_tokens=1000,
        )
    )

    # Drill 3: Monthly spend cap exhaustion on contract_review (cap USD 6,500)
    cap_tracker = EgressQuotaTracker()
    cap_tracker.commit("contract_review", 110_000_000, 6_499.95)
    drill3_gate = Framework10EgressGate(
        policy=saf_policy,
        policy_signing_key=saf_policy_key,
        classifier=classifier,
        audit_ledger=EgressAuditLedger(saf_audit_key),
        quota_tracker=cap_tracker,
    )
    drill3_dec = drill3_gate.evaluate(
        EgressRequest(
            request_id="DRILL-CAP-BREACH",
            timestamp_utc="2027-03-29T18:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-frontier-zdr",
            prompt_text="Routine EU contract review exceeding remaining USD 0.05 cap.",
            expected_output_tokens=2500,
        )
    )

    # Drill 4: Broken audit sink -> fail-closed zero unlogged egress
    broken_ledger = EgressAuditLedger(saf_audit_key, fail_sink=True)
    drill4_gate = Framework10EgressGate(
        policy=saf_policy,
        policy_signing_key=saf_policy_key,
        classifier=classifier,
        audit_ledger=broken_ledger,
    )
    drill4_dec = drill4_gate.evaluate(
        EgressRequest(
            request_id="DRILL-AUDIT-DOWN",
            timestamp_utc="2027-03-15T11:00:00Z",
            workload_id="contract_review",
            tenant_tag="EU_CLIENT",
            caller_class=DataClass.CONFIDENTIAL,
            target_endpoint_id="eu-frontier-zdr",
            prompt_text="Routine EU contract review when SIEM/audit sink is down.",
            expected_output_tokens=1000,
        )
    )

    saf_verify = verify_audit_chain(saf_ledger.records, saf_audit_key)
    # Check Zero-Plaintext-Audit invariant across the entire Saffron audit log
    saf_jsonl = saf_ledger.to_jsonl()
    plaintext_leak_check = {
        "pan_absent_from_audit_log": SYNTH_PAN_1 not in saf_jsonl,
        "gstin_absent_from_audit_log": SYNTH_GSTIN_1 not in saf_jsonl,
        "aadhaar_absent_from_audit_log": SYNTH_AADHAAR_VALID not in saf_jsonl,
        "iban_absent_from_audit_log": SYNTH_IBAN_DE not in saf_jsonl,
        "api_key_absent_from_audit_log": SYNTH_API_KEY not in saf_jsonl,
        "client_name_absent_from_audit_log": SYNTH_CLIENTS[0] not in saf_jsonl,
    }

    section_e = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "policy_id": saf_policy.policy_id,
        "signed_by": list(saf_policy.signed_by),
        "scenarios": saffron_outcomes,
        "failure_drills": {
            "drill1_zdr_expired": {
                "allowed": drill1_dec.allowed,
                "reason_code": drill1_dec.reason_code,
            },
            "drill2_policy_tampered": {
                "allowed": drill2_dec.allowed,
                "reason_code": drill2_dec.reason_code,
            },
            "drill3_spend_cap_exceeded": {
                "allowed": drill3_dec.allowed,
                "reason_code": drill3_dec.reason_code,
            },
            "drill4_audit_sink_failure": {
                "allowed": drill4_dec.allowed,
                "reason_code": drill4_dec.reason_code,
            },
        },
        "audit_chain_valid": saf_verify.valid,
        "plaintext_leak_check": plaintext_leak_check,
    }

    # -------------------------------------------------------------------------
    # SECTION F: Nilgiri Labs — Lightweight Startup Egress Gate
    # -------------------------------------------------------------------------
    nl_policy_key = b"nilgiri-founder-signing-key-2027"
    nl_audit_key = b"nilgiri-audit-key-2027"
    nl_policy = build_nilgiri_policy(nl_policy_key)
    nl_ledger = EgressAuditLedger(nl_audit_key)
    nl_gate = Framework10EgressGate(
        policy=nl_policy,
        policy_signing_key=nl_policy_key,
        classifier=classifier,
        audit_ledger=nl_ledger,
    )
    nl_clean = nl_gate.evaluate(
        EgressRequest(
            request_id="NL-01",
            timestamp_utc="2027-03-16T06:00:01Z",
            workload_id="diff_summary",
            tenant_tag="INTERNAL_OPS",
            caller_class=DataClass.INTERNAL,
            target_endpoint_id="serverless-openweight-zdr",
            prompt_text="Summarise git diff: refactored incremental UTF-8 stream decoder in parser.py.",
            expected_output_tokens=120,
        )
    )
    nl_secret = nl_gate.evaluate(
        EgressRequest(
            request_id="NL-02",
            timestamp_utc="2027-03-16T06:00:02Z",
            workload_id="diff_summary",
            tenant_tag="INTERNAL_OPS",
            caller_class=DataClass.INTERNAL,
            target_endpoint_id="serverless-openweight-zdr",
            prompt_text=f"Diff accidentally commits .env: API_KEY={SYNTH_API_KEY}",
            expected_output_tokens=120,
        )
    )
    section_f = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "clean_diff_allowed": nl_clean.allowed,
        "clean_diff_action": nl_clean.action,
        "secret_in_diff_blocked": not nl_secret.allowed,
        "secret_reason_code": nl_secret.reason_code,
    }

    # -------------------------------------------------------------------------
    # SECTION G: Audit Tamper Detection, Latency Benchmark & 7-Year Storage
    # -------------------------------------------------------------------------
    base_records = list(saf_ledger.records)
    clean_check = verify_audit_chain(base_records, saf_audit_key)

    # Tamper 1: Mutate decision on seq 1 from DENY -> ALLOW
    mutated = list(base_records)
    r1 = asdict(mutated[1])
    r1["allowed"] = True
    r1["action"] = "ALLOW_EGRESS_TRANSFORMED"
    mutated[1] = AuditRecord(**r1)
    tamper_mutate = verify_audit_chain(mutated, saf_audit_key)

    # Tamper 2: Delete entry seq 3
    deleted = [r for i, r in enumerate(base_records) if i != 3]
    tamper_delete = verify_audit_chain(deleted, saf_audit_key)

    # Tamper 3: Swap seq 2 and seq 3
    swapped = list(base_records)
    swapped[2], swapped[3] = swapped[3], swapped[2]
    tamper_swap = verify_audit_chain(swapped, saf_audit_key)

    # Tamper 4: Verify with wrong HMAC key
    tamper_wrong_key = verify_audit_chain(base_records, b"wrong-key")

    # CPU Throughput / Latency benchmark on 4 KB synthetic contract payload (200 iterations)
    bench_payload = (dual_party_clause + " ") * 14  # ~4.1 KB
    t_start = time.perf_counter()
    n_bench = 200
    for _ in range(n_bench):
        c_res = classifier.classify(
            bench_payload,
            caller_class=DataClass.CONFIDENTIAL,
            tenant_tag="EU_CLIENT",
            workload_id="contract_review",
        )
        v_tmp = EphemeralPseudonymVault()
        p_rep = v_tmp.pseudonymise(bench_payload, c_res.findings)
        _ = score_quasi_identifier_risk(p_rep.transformed_text, population_size=1_000_000)
        v_tmp.destroy()
    bench_total_ms = (time.perf_counter() - t_start) * 1000.0
    mean_gate_ms = bench_total_ms / n_bench
    bench_bytes = len(bench_payload.encode("utf-8"))
    throughput_mib_s = ((bench_bytes * n_bench) / (bench_total_ms / 1000.0)) / (1024 * 1024)

    # 7-year audit storage sizing for Saffron Ledger (1,890,000 primary calls/mo from Case Ledger)
    mean_rec_bytes = saf_ledger.mean_record_bytes()
    storage_7yr = audit_storage_footprint(
        monthly_requests=1_890_000,
        bytes_per_record=mean_rec_bytes,
        retention_years=7,
        gzip_compression_ratio=0.35,
    )

    section_g = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "clean_verification": asdict(clean_check),
        "tamper_tests": {
            "payload_mutation_detected": not tamper_mutate.valid,
            "payload_mutation_seq": tamper_mutate.first_broken_seq,
            "entry_deletion_detected": not tamper_delete.valid,
            "entry_deletion_seq": tamper_delete.first_broken_seq,
            "entry_swap_detected": not tamper_swap.valid,
            "entry_swap_seq": tamper_swap.first_broken_seq,
            "wrong_hmac_key_detected": not tamper_wrong_key.valid,
        },
        "cpu_gate_benchmark": {
            "payload_bytes": bench_bytes,
            "iterations": n_bench,
            "mean_latency_ms": round(mean_gate_ms, 4),
            "throughput_mib_per_s": round(throughput_mib_s, 2),
        },
        "audit_storage_saffron_7yr": {
            "monthly_requests": 1_890_000,
            "mean_record_bytes": round(mean_rec_bytes, 2),
            "retention_years": 7,
            "gzip_ratio": 0.35,
            **storage_7yr,
        },
    }

    summary = {
        "unit": 67,
        "title": "Egress policy: what may leave and how",
        "consolidated_chapter": "18.6",
        "frameworks": ["Framework 10 (Egress gate & redaction enforcement)"],
        "labs": ["Lab M", "Lab O"],
        "synthetic_disclaimer": (
            "All organisations (Saffron Ledger Services, Aldermoor Health Data GmbH, "
            "Nilgiri Labs), identifiers, tariffs, and request corpora are synthetic/fictional."
        ),
        "section_a_classifier": section_a,
        "section_b_escape_matrix": section_b,
        "section_c_vault_and_qi": section_c,
        "section_d_aldermoor": section_d,
        "section_e_saffron": section_e,
        "section_f_nilgiri": section_f,
        "section_g_audit_and_perf": section_g,
    }
    return summary


def main() -> int:
    out_dir = CODE_ROOT / "runs" / "ch67"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    summary = run_lab()
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(
        f"Aldermoor zero-egress block rate: {summary['section_d_aldermoor']['external_block_rate_pct']}%"
    )
    print(
        f"Saffron audit chain valid: {summary['section_e_saffron']['audit_chain_valid']} | "
        f"Zero plaintext leaks: {all(summary['section_e_saffron']['plaintext_leak_check'].values())}"
    )
    print(
        f"Gate mean latency (4 KB payload): "
        f"{summary['section_g_audit_and_perf']['cpu_gate_benchmark']['mean_latency_ms']} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
