"""Cryptographic Dataset Card, lineage verification, and DPDP / GDPR review checklists.

Implements:
- Canonical JSON serialisation, per-split SHA-256 digests, Merkle root over
  shards, and HMAC-SHA256 tamper-evident sealing for training datasets.
- Deterministic Dataset Card validator enforcing mandatory provenance,
  zero-contamination proof, teacher-model licence compliance, and PII audit bounds.
- Jurisdiction-separated engineering review checklists for:
  * India Digital Personal Data Protection (DPDP) Act 2023 & DPDP Rules 2025
  * EU General Data Protection Regulation (GDPR) & EU AI Act Art. 10 readiness

IMPORTANT: All legal and regulatory checks in this module are educational
engineering governance checklists, NOT legal advice. Organisations must obtain
qualified legal counsel sign-off for production deployments.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple


EDUCATIONAL_DISCLAIMER = (
    "Educational engineering governance checklist only; not legal advice. "
    "Requires review and sign-off by qualified legal counsel / DPO."
)


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON serialisation for cryptographic hashing and signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def digest_jsonl_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Compute SHA-256 over canonicalised JSONL records (one canonical JSON object per line)."""
    h = hashlib.sha256()
    for rec in records:
        h.update(canonical_json_bytes(rec))
        h.update(b"\n")
    return h.hexdigest()


def compute_merkle_root(hex_digests: Sequence[str]) -> str:
    """Compute deterministic SHA-256 binary Merkle root over ordered shard hex digests."""
    if not hex_digests:
        return hashlib.sha256(b"").hexdigest()
    level = [bytes.fromhex(d) for d in hex_digests]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: List[bytes] = []
        for i in range(0, len(level), 2):
            next_level.append(hashlib.sha256(level[i] + level[i + 1]).digest())
        level = next_level
    return level[0].hex()


# ---------------------------------------------------------------------------
# Jurisdiction-Separated Governance Checklists (Educational, Not Legal Advice)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GovernanceCheckItem:
    code: str
    jurisdiction: str
    reference: str
    passed: bool
    severity: str  # "BLOCKING" or "ADVISORY"
    note: str


@dataclass(frozen=True)
class JurisdictionReview:
    jurisdiction: str
    verdict: str  # "PASS", "BLOCK", "COUNSEL_REVIEW"
    disclaimer: str
    checks: Tuple[GovernanceCheckItem, ...]


def evaluate_dpdp_checklist(
    *,
    itemised_notice_and_consent: bool,
    purpose_limited_to_training: bool,
    withdrawal_and_erasure_lineage_ready: bool,
    excludes_childrens_data: bool,
    pii_redacted_or_synthetic_only: bool,
    dpia_completed_if_sdf: bool = True,
    retention_schedule_recorded: bool = True,
) -> JurisdictionReview:
    """Evaluate engineering readiness against India DPDP Act 2023 & DPDP Rules 2025."""
    items = (
        GovernanceCheckItem(
            "DPDP-01",
            "IN",
            "DPDP Act 2023 s.5 & s.6 (Notice & specific consent)",
            itemised_notice_and_consent or pii_redacted_or_synthetic_only,
            "BLOCKING",
            "Itemised notice/consent recorded, or dataset contains zero personal data (synthetic only).",
        ),
        GovernanceCheckItem(
            "DPDP-02",
            "IN",
            "DPDP Act 2023 s.6(1) (Purpose limitation)",
            purpose_limited_to_training,
            "BLOCKING",
            "Explicit training purpose cleared in engagement letter / consent artefact.",
        ),
        GovernanceCheckItem(
            "DPDP-03",
            "IN",
            "DPDP Act 2023 s.6(4)-(6) & s.12 (Withdrawal / erasure lineage)",
            withdrawal_and_erasure_lineage_ready,
            "BLOCKING",
            "Source manifest supports data-principal withdrawal before future re-training; weight immutability documented.",
        ),
        GovernanceCheckItem(
            "DPDP-04",
            "IN",
            "DPDP Act 2023 s.9 (Children's personal data exclusion)",
            excludes_childrens_data,
            "BLOCKING",
            "Pipeline excludes minors' personal data (no verifiable parental consent path in scope).",
        ),
        GovernanceCheckItem(
            "DPDP-05",
            "IN",
            "DPDP Rules 2025 (Reasonable security safeguards & retention)",
            retention_schedule_recorded and pii_redacted_or_synthetic_only,
            "ADVISORY",
            "Retention window and PII safeguard audit bound documented in Dataset Card.",
        ),
        GovernanceCheckItem(
            "DPDP-06",
            "IN",
            "DPDP Act 2023 s.10 (SDF DPIA / audit readiness)",
            dpia_completed_if_sdf,
            "ADVISORY",
            "DPIA / periodic audit trail archived if designated Significant Data Fiduciary.",
        ),
    )
    blocking_fail = any(not c.passed and c.severity == "BLOCKING" for c in items)
    advisory_fail = any(not c.passed and c.severity == "ADVISORY" for c in items)
    verdict = "BLOCK" if blocking_fail else ("COUNSEL_REVIEW" if advisory_fail else "PASS")
    return JurisdictionReview(
        jurisdiction="IN_DPDP_2023_RULES_2025",
        verdict=verdict,
        disclaimer=EDUCATIONAL_DISCLAIMER,
        checks=items,
    )


def evaluate_gdpr_checklist(
    *,
    documented_controller_instruction: bool,
    lawful_basis_art6_recorded: bool,
    art9_health_data_absent_or_cleared: bool,
    pseudonymised_or_anonymised_recital26: bool,
    dpia_art35_completed: bool,
    eu_residency_and_transfer_cleared: bool,
    ai_act_art10_lineage_documented: bool = True,
) -> JurisdictionReview:
    """Evaluate engineering readiness against EU GDPR & EU AI Act Art. 10."""
    items = (
        GovernanceCheckItem(
            "GDPR-01",
            "EU",
            "GDPR Art. 28(3)(a) (Processor acts only on documented instruction)",
            documented_controller_instruction,
            "BLOCKING",
            "Processor must not train on controller data without written instruction.",
        ),
        GovernanceCheckItem(
            "GDPR-02",
            "EU",
            "GDPR Art. 5(1)(b) & Art. 6 (Purpose limitation & lawful basis)",
            lawful_basis_art6_recorded,
            "BLOCKING",
            "Lawful basis documented separately from service-delivery processing.",
        ),
        GovernanceCheckItem(
            "GDPR-03",
            "EU",
            "GDPR Art. 9 (Special-category health data gate)",
            art9_health_data_absent_or_cleared,
            "BLOCKING",
            "Health/special-category records excluded or cleared under an Art. 9(2) derogation.",
        ),
        GovernanceCheckItem(
            "GDPR-04",
            "EU",
            "GDPR Art. 4(5) & Recital 26 (Pseudonymised != anonymous)",
            pseudonymised_or_anonymised_recital26,
            "BLOCKING",
            "Pseudonymised data remains personal data; key vault segregated or irreversible synthetic data used.",
        ),
        GovernanceCheckItem(
            "GDPR-05",
            "EU",
            "GDPR Art. 35 & Ch. V (DPIA and residency/transfer safeguards)",
            dpia_art35_completed and eu_residency_and_transfer_cleared,
            "BLOCKING",
            "DPIA archived and training compute satisfies EU residency / Chapter V controls.",
        ),
        GovernanceCheckItem(
            "GDPR-06",
            "EU",
            "EU AI Act Art. 10 & Art. 53(1)(d) (Data governance & training summary)",
            ai_act_art10_lineage_documented,
            "ADVISORY",
            "Dataset Card records lineage, bias checks, and training-data summary fields.",
        ),
    )
    blocking_fail = any(not c.passed and c.severity == "BLOCKING" for c in items)
    advisory_fail = any(not c.passed and c.severity == "ADVISORY" for c in items)
    verdict = "BLOCK" if blocking_fail else ("COUNSEL_REVIEW" if advisory_fail else "PASS")
    return JurisdictionReview(
        jurisdiction="EU_GDPR_AI_ACT",
        verdict=verdict,
        disclaimer=EDUCATIONAL_DISCLAIMER,
        checks=items,
    )


# ---------------------------------------------------------------------------
# Cryptographic Dataset Card Builder, Signer & Validator
# ---------------------------------------------------------------------------

RESTRICTED_TEACHER_LICENCES = frozenset(
    {"PROPRIETARY_NO_DISTILL", "LLAMA_COMMUNITY_RESTRICTED", "UNKNOWN"}
)


@dataclass(frozen=True)
class SplitManifest:
    name: str
    record_count: int
    sha256: str


@dataclass(frozen=True)
class DatasetCard:
    schema_version: str
    dataset_id: str
    version: str
    created_utc: str
    organisation: str
    purpose: str
    intended_base_model: str
    source_manifest_sha256: str
    pipeline_code_sha256: str
    pii_redaction_mode: str
    pii_residual_upper_bound_95: float
    dedup_bands: int
    dedup_rows: int
    dedup_jaccard_threshold: float
    decontamination_hits: int
    decontamination_zero_leak_verified: bool
    synthetic_fraction: float
    teacher_model_licence: str
    splits: Tuple[SplitManifest, ...]
    merkle_root_sha256: str
    dpdp_review: JurisdictionReview
    gdpr_review: JurisdictionReview
    educational_disclaimer: str
    payload_sha256: str = ""
    signature_hmac_sha256: str = ""


def _unsigned_payload_dict(card: DatasetCard) -> Dict[str, Any]:
    raw = asdict(card)
    raw.pop("payload_sha256", None)
    raw.pop("signature_hmac_sha256", None)
    return raw


def build_dataset_card(
    *,
    dataset_id: str,
    version: str,
    created_utc: str,
    organisation: str,
    purpose: str,
    intended_base_model: str,
    source_manifest_sha256: str,
    pipeline_code_sha256: str,
    pii_redaction_mode: str,
    pii_residual_upper_bound_95: float,
    dedup_bands: int,
    dedup_rows: int,
    dedup_jaccard_threshold: float,
    decontamination_hits: int,
    synthetic_fraction: float,
    teacher_model_licence: str,
    splits: Sequence[SplitManifest],
    dpdp_review: JurisdictionReview,
    gdpr_review: JurisdictionReview,
    signing_key: bytes,
) -> DatasetCard:
    """Build and cryptographically seal a DatasetCard with SHA-256 + HMAC-SHA256."""
    merkle = compute_merkle_root([s.sha256 for s in splits])
    draft = DatasetCard(
        schema_version="shlh.dataset_card.v1",
        dataset_id=dataset_id,
        version=version,
        created_utc=created_utc,
        organisation=organisation,
        purpose=purpose,
        intended_base_model=intended_base_model,
        source_manifest_sha256=source_manifest_sha256,
        pipeline_code_sha256=pipeline_code_sha256,
        pii_redaction_mode=pii_redaction_mode,
        pii_residual_upper_bound_95=round(pii_residual_upper_bound_95, 6),
        dedup_bands=dedup_bands,
        dedup_rows=dedup_rows,
        dedup_jaccard_threshold=dedup_jaccard_threshold,
        decontamination_hits=decontamination_hits,
        decontamination_zero_leak_verified=(decontamination_hits == 0),
        synthetic_fraction=round(synthetic_fraction, 4),
        teacher_model_licence=teacher_model_licence,
        splits=tuple(splits),
        merkle_root_sha256=merkle,
        dpdp_review=dpdp_review,
        gdpr_review=gdpr_review,
        educational_disclaimer=EDUCATIONAL_DISCLAIMER,
    )
    payload_bytes = canonical_json_bytes(_unsigned_payload_dict(draft))
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    sig = hmac.new(signing_key, payload_bytes, hashlib.sha256).hexdigest()
    return DatasetCard(
        **{
            **asdict(draft),
            "splits": draft.splits,
            "dpdp_review": draft.dpdp_review,
            "gdpr_review": draft.gdpr_review,
            "payload_sha256": payload_sha,
            "signature_hmac_sha256": sig,
        }
    )


def verify_dataset_card_signature(card: DatasetCard, signing_key: bytes) -> bool:
    """Verify both the content SHA-256 digest and the HMAC-SHA256 seal."""
    payload_bytes = canonical_json_bytes(_unsigned_payload_dict(card))
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()
    expected_sig = hmac.new(signing_key, payload_bytes, hashlib.sha256).hexdigest()
    return hmac.compare_digest(card.payload_sha256, expected_sha) and hmac.compare_digest(
        card.signature_hmac_sha256, expected_sig
    )


def validate_dataset_card(
    card: DatasetCard,
    signing_key: bytes,
    *,
    max_pii_upper_bound: float = 0.01,
    require_dpdp_pass: bool = True,
    require_gdpr_pass: bool = False,
) -> Tuple[bool, List[str]]:
    """Run all release-blocking integrity, hygiene, and governance checks on a DatasetCard."""
    errors: List[str] = []

    if not verify_dataset_card_signature(card, signing_key):
        errors.append("INVALID_CRYPTOGRAPHIC_SIGNATURE")

    expected_merkle = compute_merkle_root([s.sha256 for s in card.splits])
    if card.merkle_root_sha256 != expected_merkle:
        errors.append("MERKLE_ROOT_MISMATCH")

    split_names = {s.name for s in card.splits}
    if not {"train", "validation", "golden_eval"}.issubset(split_names):
        errors.append("MISSING_REQUIRED_SPLITS")

    if not card.decontamination_zero_leak_verified or card.decontamination_hits > 0:
        errors.append("GOLDEN_SET_CONTAMINATION_DETECTED")

    if card.pii_residual_upper_bound_95 > max_pii_upper_bound:
        errors.append(
            f"PII_AUDIT_BOUND_EXCEEDED ({card.pii_residual_upper_bound_95:.4f} > {max_pii_upper_bound:.4f})"
        )

    if card.synthetic_fraction > 0.0 and card.teacher_model_licence in RESTRICTED_TEACHER_LICENCES:
        errors.append(f"RESTRICTED_TEACHER_LICENCE ({card.teacher_model_licence})")

    if require_dpdp_pass and card.dpdp_review.verdict != "PASS":
        errors.append(f"DPDP_REVIEW_{card.dpdp_review.verdict}")

    if require_gdpr_pass and card.gdpr_review.verdict != "PASS":
        errors.append(f"GDPR_REVIEW_{card.gdpr_review.verdict}")

    return len(errors) == 0, errors
