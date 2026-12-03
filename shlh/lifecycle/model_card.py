"""Machine-checked Model Cards and System Cards as executable governance contracts.

Replaces static prose documentation with deterministic, cryptographically verified
contracts checked against pinned SHA-256 weight/tokeniser digests, signed evaluation
and red-team receipts, data-residency clearances, licence obligations, and role owners.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
import hashlib
import hmac
import json
import re
from typing import Any, Mapping, Sequence

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_hex(data: bytes | str) -> str:
    """Return lowercase 64-char SHA-256 hex digest for bytes or UTF-8 string."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialise an object deterministically to compact UTF-8 JSON bytes."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sign_payload(payload: Mapping[str, Any], secret_key: str) -> str:
    """Create an HMAC-SHA256 hex signature over canonical JSON bytes of payload."""
    body = canonical_json_bytes(payload)
    return hmac.new(secret_key.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify_payload_signature(
    payload: Mapping[str, Any], signature: str, secret_key: str
) -> bool:
    """Verify HMAC-SHA256 signature in constant time."""
    if not signature or not secret_key:
        return False
    expected = sign_payload(payload, secret_key)
    return hmac.compare_digest(expected, signature)


@dataclass(frozen=True)
class GovernanceOwners:
    """Named accountability holders required for production lifecycle governance."""

    model_steward: str
    eval_lead: str
    security_reviewer: str
    platform_owner: str
    small_team_waiver: bool = False

    def missing_roles(self) -> tuple[str, ...]:
        missing: list[str] = []
        for role_name in (
            "model_steward",
            "eval_lead",
            "security_reviewer",
            "platform_owner",
        ):
            val = getattr(self, role_name)
            if not val or not val.strip():
                missing.append(role_name)
        return tuple(missing)

    def has_security_separation(self) -> bool:
        """True if security_reviewer is distinct from model_steward and platform_owner."""
        if self.small_team_waiver:
            return True
        sec = self.security_reviewer.strip().lower()
        steward = self.model_steward.strip().lower()
        plat = self.platform_owner.strip().lower()
        return bool(sec) and sec != steward and sec != plat


@dataclass(frozen=True)
class EvalReceipt:
    """Cryptographically signed evaluation receipt for a pinned artefact."""

    receipt_id: str
    artifact_id: str
    dataset_id: str
    dataset_sha256: str
    sample_size: int
    score: float
    score_floor: float
    evaluated_on: date
    eval_lead: str
    metric_name: str = "golden_pass_rate"
    signature: str = ""

    def signable_payload(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "artifact_id": self.artifact_id,
            "dataset_id": self.dataset_id,
            "dataset_sha256": self.dataset_sha256,
            "sample_size": self.sample_size,
            "score": round(self.score, 6),
            "score_floor": round(self.score_floor, 6),
            "evaluated_on": self.evaluated_on.isoformat(),
            "eval_lead": self.eval_lead,
            "metric_name": self.metric_name,
        }

    def signed(self, secret_key: str) -> "EvalReceipt":
        sig = sign_payload(self.signable_payload(), secret_key)
        return EvalReceipt(**{**asdict(self), "signature": sig})


@dataclass(frozen=True)
class RedTeamReceipt:
    """Cryptographically signed red-team security receipt with explicit expiry."""

    receipt_id: str
    artifact_id: str
    suite_version: str
    critical_open: int
    high_open: int
    medium_open: int
    completed_on: date
    expires_on: date
    security_reviewer: str
    signature: str = ""

    def signable_payload(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "artifact_id": self.artifact_id,
            "suite_version": self.suite_version,
            "critical_open": self.critical_open,
            "high_open": self.high_open,
            "medium_open": self.medium_open,
            "completed_on": self.completed_on.isoformat(),
            "expires_on": self.expires_on.isoformat(),
            "security_reviewer": self.security_reviewer,
        }

    def signed(self, secret_key: str) -> "RedTeamReceipt":
        sig = sign_payload(self.signable_payload(), secret_key)
        return RedTeamReceipt(**{**asdict(self), "signature": sig})


@dataclass(frozen=True)
class ResidencyClearance:
    """Data-residency and sovereignty constraints (linking Chapter 4 controls)."""

    allowed_regions: tuple[str, ...]
    required_regions: tuple[str, ...]
    compulsion_jurisdictions: tuple[str, ...]
    disallowed_compulsions: tuple[str, ...] = ()
    zero_retention_verified: bool = True
    egress_proof_passed: bool = True


@dataclass(frozen=True)
class LicenceObligation:
    """Machine-checkable licence clearance (linking Chapter 6 register)."""

    spdx_id: str
    is_osi_approved: bool
    license_file_sha256: str
    client_facing_allowed: bool
    airgap_allowed: bool
    legal_review_hours: float = 1.0
    revenue_cap_usd: float | None = None
    current_revenue_usd: float = 0.0
    counsel_signed_off: bool = False


@dataclass(frozen=True)
class ModelCardContract:
    """Executable Model Card contract validated automatically at promotion gates."""

    card_version: str
    artifact_id: str
    organisation: str
    weight_sha256: str
    tokenizer_sha256: str
    chat_template_sha256: str
    parameter_count_b: float
    quantisation_format: str
    weight_size_bytes: int
    intended_workloads: tuple[str, ...]
    prohibited_uses: tuple[str, ...]
    owners: GovernanceOwners
    eval_receipt: EvalReceipt | None
    red_team_receipt: RedTeamReceipt | None
    residency: ResidencyClearance
    licence: LicenceObligation
    min_eval_samples: int = 300
    recertification_cadence_days: int = 90


@dataclass(frozen=True)
class SystemCardContract:
    """System-level governance card aggregating a gateway route and its constituent artefacts."""

    system_id: str
    organisation: str
    route_id: str
    member_artifact_ids: tuple[str, ...]
    required_regions: tuple[str, ...]
    is_client_facing: bool
    strict_osi_only: bool
    human_review_required: bool
    fallback_exit_days: int
    max_allowed_exit_days: int
    owners: GovernanceOwners


@dataclass(frozen=True)
class ContractViolation:
    """Structured violation emitted by the machine-checked contract validator."""

    code: str
    severity: str  # "BLOCKING" or "WARNING"
    field: str
    message: str
    remediation: str


@dataclass(frozen=True)
class ContractValidationResult:
    """Outcome of validating a Model Card or System Card contract."""

    artifact_id: str
    valid: bool
    completeness_score: float
    compliance_score: float
    blocking_count: int
    warning_count: int
    checks_passed: int
    checks_total: int
    violations: tuple[ContractViolation, ...]


# Check weights sum to 1.00 across 10 core governance controls
_CONTROL_WEIGHTS: dict[str, float] = {
    "weight_digest": 0.14,
    "tokenizer_template_digest": 0.08,
    "eval_receipt_signature": 0.12,
    "eval_receipt_floor": 0.10,
    "red_team_signature_and_findings": 0.14,
    "red_team_freshness": 0.10,
    "residency_and_sovereignty": 0.12,
    "licence_obligations": 0.10,
    "owners_and_sod": 0.06,
    "scope_and_prohibited_uses": 0.04,
}


def _is_valid_sha256(digest: str) -> bool:
    return bool(_SHA256_RE.match(digest or ""))


def validate_model_card(
    card: ModelCardContract,
    *,
    pinned_weight_sha256: str,
    pinned_tokenizer_sha256: str,
    as_of: date,
    eval_signing_key: str,
    security_signing_key: str,
    strict_osi_only: bool = False,
    is_client_facing: bool = False,
    max_eval_age_days: int = 180,
    require_separation_of_duties: bool = True,
) -> ContractValidationResult:
    """Validate a ModelCardContract against register pins, receipts, residency, licence & owners."""
    violations: list[ContractViolation] = []
    passed_controls: dict[str, bool] = {k: True for k in _CONTROL_WEIGHTS}

    # 1. Pinned SHA-256 weight digest
    if not _is_valid_sha256(card.weight_sha256) or card.weight_sha256 != pinned_weight_sha256:
        passed_controls["weight_digest"] = False
        violations.append(
            ContractViolation(
                code="WEIGHT_DIGEST_MISMATCH",
                severity="BLOCKING",
                field="weight_sha256",
                message=(
                    f"Model Card weight digest '{card.weight_sha256[:12]}...' does not match "
                    f"register pin '{pinned_weight_sha256[:12]}...'."
                ),
                remediation="Re-hash transferred weights and update Model Card from canonical manifest.",
            )
        )

    # 2. Pinned tokenizer & chat-template digests
    if (
        not _is_valid_sha256(card.tokenizer_sha256)
        or card.tokenizer_sha256 != pinned_tokenizer_sha256
        or not _is_valid_sha256(card.chat_template_sha256)
    ):
        passed_controls["tokenizer_template_digest"] = False
        violations.append(
            ContractViolation(
                code="TOKENIZER_TEMPLATE_UNPINNED",
                severity="BLOCKING",
                field="tokenizer_sha256",
                message="Tokenizer or chat-template SHA-256 digest is missing or disagrees with register pin.",
                remediation="Pin tokenizer.json, tokenizer_config.json and chat template SHA-256 digests.",
            )
        )

    # 3 & 4. Signed evaluation receipt + score floor + sample size + freshness
    if card.eval_receipt is None:
        passed_controls["eval_receipt_signature"] = False
        passed_controls["eval_receipt_floor"] = False
        violations.append(
            ContractViolation(
                code="EVAL_RECEIPT_MISSING",
                severity="BLOCKING",
                field="eval_receipt",
                message="No signed evaluation receipt is attached to the Model Card.",
                remediation="Execute golden-set evaluation and attach Eval Lead signed receipt.",
            )
        )
    else:
        er = card.eval_receipt
        if er.artifact_id != card.artifact_id:
            passed_controls["eval_receipt_signature"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_RECEIPT_ARTIFACT_MISMATCH",
                    severity="BLOCKING",
                    field="eval_receipt.artifact_id",
                    message=f"Eval receipt targets '{er.artifact_id}', expected '{card.artifact_id}'.",
                    remediation="Attach evaluation receipt bound to this exact artefact version.",
                )
            )
        if not verify_payload_signature(er.signable_payload(), er.signature, eval_signing_key):
            passed_controls["eval_receipt_signature"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_SIGNATURE_INVALID",
                    severity="BLOCKING",
                    field="eval_receipt.signature",
                    message="Evaluation receipt HMAC-SHA256 signature failed verification.",
                    remediation="Re-sign evaluation receipt using the authorised Eval Lead key.",
                )
            )
        if not _is_valid_sha256(er.dataset_sha256):
            passed_controls["eval_receipt_signature"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_DATASET_UNPINNED",
                    severity="BLOCKING",
                    field="eval_receipt.dataset_sha256",
                    message="Evaluation dataset digest is not a valid SHA-256 hash.",
                    remediation="Pin golden-set dataset SHA-256 digest in the evaluation receipt.",
                )
            )
        if er.score < er.score_floor:
            passed_controls["eval_receipt_floor"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_BELOW_FLOOR",
                    severity="BLOCKING",
                    field="eval_receipt.score",
                    message=f"Golden-set score {er.score:.4f} is below required floor {er.score_floor:.4f}.",
                    remediation="Improve model/prompt or block promotion until golden-set floor is cleared.",
                )
            )
        if er.sample_size < card.min_eval_samples:
            passed_controls["eval_receipt_floor"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_SAMPLE_TOO_SMALL",
                    severity="BLOCKING",
                    field="eval_receipt.sample_size",
                    message=f"Evaluation sample size {er.sample_size} is below minimum {card.min_eval_samples}.",
                    remediation="Run full golden set meeting statistical power sample floor.",
                )
            )
        eval_age = (as_of - er.evaluated_on).days
        if eval_age > max_eval_age_days:
            passed_controls["eval_receipt_floor"] = False
            violations.append(
                ContractViolation(
                    code="EVAL_RECEIPT_STALE",
                    severity="BLOCKING",
                    field="eval_receipt.evaluated_on",
                    message=f"Evaluation receipt is {eval_age} days old (max allowed {max_eval_age_days}).",
                    remediation="Schedule golden-set re-evaluation and attach a fresh signed receipt.",
                )
            )

    # 5 & 6. Red-team receipt signature, severity clearance & expiry
    if card.red_team_receipt is None:
        passed_controls["red_team_signature_and_findings"] = False
        passed_controls["red_team_freshness"] = False
        violations.append(
            ContractViolation(
                code="RED_TEAM_MISSING",
                severity="BLOCKING",
                field="red_team_receipt",
                message="No signed red-team security receipt is attached.",
                remediation="Complete adversarial red-team assessment and obtain Security Reviewer signature.",
            )
        )
    else:
        rt = card.red_team_receipt
        if rt.artifact_id != card.artifact_id or not verify_payload_signature(
            rt.signable_payload(), rt.signature, security_signing_key
        ):
            passed_controls["red_team_signature_and_findings"] = False
            violations.append(
                ContractViolation(
                    code="RED_TEAM_SIGNATURE_INVALID",
                    severity="BLOCKING",
                    field="red_team_receipt.signature",
                    message="Red-team receipt failed cryptographic signature or artefact binding check.",
                    remediation="Obtain a valid Security Reviewer signed red-team receipt.",
                )
            )
        if rt.critical_open > 0 or rt.high_open > 0:
            passed_controls["red_team_signature_and_findings"] = False
            violations.append(
                ContractViolation(
                    code="RED_TEAM_OPEN_FINDINGS",
                    severity="BLOCKING",
                    field="red_team_receipt",
                    message=(
                        f"Unmitigated red-team findings present: "
                        f"{rt.critical_open} critical, {rt.high_open} high."
                    ),
                    remediation="Remediate all critical/high red-team findings and re-test.",
                )
            )
        days_left = (rt.expires_on - as_of).days
        if days_left < 0:
            passed_controls["red_team_freshness"] = False
            violations.append(
                ContractViolation(
                    code="RED_TEAM_EXPIRED",
                    severity="BLOCKING",
                    field="red_team_receipt.expires_on",
                    message=f"Red-team clearance expired {-days_left} days ago on {rt.expires_on.isoformat()}.",
                    remediation="Demote artefact or complete recertification red-team sweep.",
                )
            )
        elif days_left <= 14:
            violations.append(
                ContractViolation(
                    code="RED_TEAM_EXPIRING_SOON",
                    severity="WARNING",
                    field="red_team_receipt.expires_on",
                    message=f"Red-team clearance expires in {days_left} days ({rt.expires_on.isoformat()}).",
                    remediation="Trigger scheduled recertification workflow before expiry.",
                )
            )

    # 7. Data-residency and sovereignty clearance
    res = card.residency
    missing_regions = set(res.required_regions) - set(res.allowed_regions)
    if missing_regions:
        passed_controls["residency_and_sovereignty"] = False
        violations.append(
            ContractViolation(
                code="RESIDENCY_REGION_MISMATCH",
                severity="BLOCKING",
                field="residency.allowed_regions",
                message=f"Required regions {sorted(missing_regions)} are not cleared by allowed regions.",
                remediation="Restrict deployment or provision compliant in-region inference capacity.",
            )
        )
    conflicting_compulsions = set(res.compulsion_jurisdictions) & set(res.disallowed_compulsions)
    if conflicting_compulsions:
        passed_controls["residency_and_sovereignty"] = False
        violations.append(
            ContractViolation(
                code="SOVEREIGNTY_COMPULSION_CONFLICT",
                severity="BLOCKING",
                field="residency.compulsion_jurisdictions",
                message=f"Disallowed compulsion jurisdictions present: {sorted(conflicting_compulsions)}.",
                remediation="Move workload to a sovereign partition or air-gapped node without conflicting reach.",
            )
        )
    if not res.zero_retention_verified or not res.egress_proof_passed:
        passed_controls["residency_and_sovereignty"] = False
        violations.append(
            ContractViolation(
                code="EGRESS_OR_RETENTION_UNVERIFIED",
                severity="BLOCKING",
                field="residency",
                message="Zero-retention contract or self-operated egress proof has not passed.",
                remediation="Verify zero-retention DPA clause and execute firewall egress proof.",
            )
        )

    # 8. Licence obligations
    lic = card.licence
    if not _is_valid_sha256(lic.license_file_sha256):
        passed_controls["licence_obligations"] = False
        violations.append(
            ContractViolation(
                code="LICENSE_FILE_UNPINNED",
                severity="BLOCKING",
                field="licence.license_file_sha256",
                message="LICENSE file SHA-256 digest is missing or invalid.",
                remediation="Mirror LICENSE text alongside weights and record its SHA-256 digest.",
            )
        )
    if strict_osi_only and not lic.is_osi_approved:
        passed_controls["licence_obligations"] = False
        violations.append(
            ContractViolation(
                code="NON_OSI_LICENCE_REJECTED",
                severity="BLOCKING",
                field="licence.is_osi_approved",
                message=f"Licence '{lic.spdx_id}' is not OSI-approved; rejected under strict OSI policy.",
                remediation="Select an OSI-licensed model (Apache-2.0, MIT, etc.) for this environment.",
            )
        )
    if is_client_facing and not lic.is_osi_approved and not lic.counsel_signed_off:
        passed_controls["licence_obligations"] = False
        violations.append(
            ContractViolation(
                code="CLIENT_FACING_CUSTOM_LICENCE_UNAPPROVED",
                severity="BLOCKING",
                field="licence.counsel_signed_off",
                message=f"Client-facing use of custom licence '{lic.spdx_id}' lacks legal counsel sign-off.",
                remediation="Switch to an OSI-licensed model or obtain written counsel clearance.",
            )
        )
    if is_client_facing and not lic.client_facing_allowed:
        passed_controls["licence_obligations"] = False
        violations.append(
            ContractViolation(
                code="CLIENT_FACING_USE_PROHIBITED",
                severity="BLOCKING",
                field="licence.client_facing_allowed",
                message=f"Licence '{lic.spdx_id}' forbids client-facing / hosted API exposure.",
                remediation="Block client-facing gateway route and select a permitted model.",
            )
        )
    if lic.revenue_cap_usd is not None and lic.current_revenue_usd >= lic.revenue_cap_usd:
        passed_controls["licence_obligations"] = False
        violations.append(
            ContractViolation(
                code="LICENCE_REVENUE_CAP_EXCEEDED",
                severity="BLOCKING",
                field="licence.revenue_cap_usd",
                message=(
                    f"Trailing revenue USD {lic.current_revenue_usd:,.0f} meets or exceeds "
                    f"licence cap USD {lic.revenue_cap_usd:,.0f}."
                ),
                remediation="Initiate commercial licence negotiation or migrate to an OSI-licensed successor.",
            )
        )
    elif (
        lic.revenue_cap_usd is not None
        and lic.current_revenue_usd >= 0.80 * lic.revenue_cap_usd
    ):
        violations.append(
            ContractViolation(
                code="LICENCE_REVENUE_CAP_APPROACHING",
                severity="WARNING",
                field="licence.revenue_cap_usd",
                message=(
                    f"Trailing revenue USD {lic.current_revenue_usd:,.0f} exceeds 80% of "
                    f"licence cap USD {lic.revenue_cap_usd:,.0f}."
                ),
                remediation="Start successor qualification now to respect requalification lead time.",
            )
        )

    # 9. Role owners & separation of duties
    missing_roles = card.owners.missing_roles()
    if missing_roles:
        passed_controls["owners_and_sod"] = False
        violations.append(
            ContractViolation(
                code="OWNERS_INCOMPLETE",
                severity="BLOCKING",
                field="owners",
                message=f"Missing required governance owners: {', '.join(missing_roles)}.",
                remediation="Assign named Model Steward, Eval Lead, Security Reviewer and Platform Owner.",
            )
        )
    elif require_separation_of_duties and not card.owners.has_security_separation():
        passed_controls["owners_and_sod"] = False
        violations.append(
            ContractViolation(
                code="SOD_VIOLATION",
                severity="BLOCKING",
                field="owners.security_reviewer",
                message="Security Reviewer cannot be identical to Model Steward or Platform Owner.",
                remediation="Assign an independent Security Reviewer or record an approved small-team waiver.",
            )
        )

    # 10. Scope & prohibited uses
    if not card.intended_workloads or not card.prohibited_uses:
        passed_controls["scope_and_prohibited_uses"] = False
        violations.append(
            ContractViolation(
                code="SCOPE_INCOMPLETE",
                severity="BLOCKING",
                field="intended_workloads",
                message="Model Card must explicitly declare both intended workloads and prohibited uses.",
                remediation="Populate non-empty intended_workloads and prohibited_uses lists.",
            )
        )

    blocking_count = sum(1 for v in violations if v.severity == "BLOCKING")
    warning_count = sum(1 for v in violations if v.severity == "WARNING")
    checks_passed = sum(1 for ok in passed_controls.values() if ok)
    checks_total = len(passed_controls)
    completeness_score = round(checks_passed / checks_total, 4)
    compliance_score = round(
        sum(_CONTROL_WEIGHTS[k] for k, ok in passed_controls.items() if ok), 4
    )

    return ContractValidationResult(
        artifact_id=card.artifact_id,
        valid=(blocking_count == 0),
        completeness_score=completeness_score,
        compliance_score=compliance_score,
        blocking_count=blocking_count,
        warning_count=warning_count,
        checks_passed=checks_passed,
        checks_total=checks_total,
        violations=tuple(violations),
    )


def validate_system_card(
    system_card: SystemCardContract,
    member_results: Mapping[str, ContractValidationResult],
) -> ContractValidationResult:
    """Aggregate validation across all artefacts backing a gateway route / System Card."""
    violations: list[ContractViolation] = []
    checks_total = 4 + len(system_card.member_artifact_ids)
    checks_passed = 0

    if not system_card.member_artifact_ids:
        violations.append(
            ContractViolation(
                code="SYSTEM_NO_MEMBERS",
                severity="BLOCKING",
                field="member_artifact_ids",
                message="System Card lists zero member artefacts.",
                remediation="Bind base model, prompt template, and any LoRA adapters to the route.",
            )
        )
    else:
        checks_passed += 1

    if system_card.fallback_exit_days > system_card.max_allowed_exit_days:
        violations.append(
            ContractViolation(
                code="EXIT_SLA_BREACH",
                severity="BLOCKING",
                field="fallback_exit_days",
                message=(
                    f"System fallback exit time {system_card.fallback_exit_days} working days "
                    f"exceeds contractual limit {system_card.max_allowed_exit_days} days."
                ),
                remediation="Pre-qualify a standby sovereign path to bring exit time under SLA.",
            )
        )
    else:
        checks_passed += 1

    if system_card.owners.missing_roles():
        violations.append(
            ContractViolation(
                code="SYSTEM_OWNERS_INCOMPLETE",
                severity="BLOCKING",
                field="owners",
                message=f"System Card missing owners: {', '.join(system_card.owners.missing_roles())}.",
                remediation="Assign all four lifecycle roles on the System Card.",
            )
        )
    else:
        checks_passed += 1

    if not system_card.owners.has_security_separation():
        violations.append(
            ContractViolation(
                code="SYSTEM_SOD_VIOLATION",
                severity="BLOCKING",
                field="owners.security_reviewer",
                message="System Card lacks separation between Security Reviewer and builder/operator.",
                remediation="Designate an independent Security Reviewer or approved small-team waiver.",
            )
        )
    else:
        checks_passed += 1

    member_scores: list[float] = []
    for aid in system_card.member_artifact_ids:
        res = member_results.get(aid)
        if res is None:
            violations.append(
                ContractViolation(
                    code="MEMBER_CARD_MISSING",
                    severity="BLOCKING",
                    field=f"member_artifact_ids[{aid}]",
                    message=f"Member artefact '{aid}' has no validated Model Card result.",
                    remediation="Validate every constituent artefact before certifying the System Card.",
                )
            )
            member_scores.append(0.0)
        elif not res.valid:
            violations.append(
                ContractViolation(
                    code="MEMBER_CARD_INVALID",
                    severity="BLOCKING",
                    field=f"member_artifact_ids[{aid}]",
                    message=f"Member artefact '{aid}' failed validation with {res.blocking_count} blocking violations.",
                    remediation=f"Resolve blocking violations on '{aid}' before promoting system route.",
                )
            )
            member_scores.append(res.compliance_score)
        else:
            checks_passed += 1
            member_scores.append(res.compliance_score)

    blocking_count = sum(1 for v in violations if v.severity == "BLOCKING")
    warning_count = sum(1 for v in violations if v.severity == "WARNING")
    completeness = round(checks_passed / max(checks_total, 1), 4)
    min_member = min(member_scores) if member_scores else 0.0
    # Weakest-link compliance: a system card cannot score higher than its weakest component
    compliance = round(min(completeness, min_member), 4)

    return ContractValidationResult(
        artifact_id=system_card.system_id,
        valid=(blocking_count == 0),
        completeness_score=completeness,
        compliance_score=compliance,
        blocking_count=blocking_count,
        warning_count=warning_count,
        checks_passed=checks_passed,
        checks_total=checks_total,
        violations=tuple(violations),
    )
