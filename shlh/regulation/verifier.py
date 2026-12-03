"""Auditor evidence-pack completeness, model-binding, expiry, and hash-chain verifier.

Turns regulatory compliance into a deterministic CI/CD and audit-gate check:
- Validates SHA-256 digests (`^[0-9a-f]{64}$`) and canonical hash-chained audit logs.
- Detects missing evidence, expired artefacts, artefacts expiring within 30 days,
  and stale artefacts bound to a previous model digest after a weight/LoRA swap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from shlh.regulation.classifier import Jurisdiction
from shlh.regulation.obligations import (
    EvidenceType,
    ObligationSeverity,
    RegulatoryObligation,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GENESIS_HASH = "0" * 64


def is_valid_sha256(digest: str) -> bool:
    return bool(SHA256_RE.match(digest))


def deterministic_sha256(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Tamper-Evident Hash-Chained Audit Log
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditLogEntry:
    """Single inference request audit record chained by SHA-256."""

    seq: int
    timestamp_utc: str
    request_id: str
    workload_id: str
    caller_id: str
    model_sha256: str
    profile_fingerprint: str
    prompt_sha256: str
    response_sha256: str
    jurisdiction_tag: str
    prev_hash: str
    record_hash: str


@dataclass(frozen=True)
class HashChainVerification:
    valid: bool
    entries_checked: int
    head_hash: str
    first_broken_seq: int | None
    reason: str


def _canonical_entry_body(
    seq: int,
    timestamp_utc: str,
    request_id: str,
    workload_id: str,
    caller_id: str,
    model_sha256: str,
    profile_fingerprint: str,
    prompt_sha256: str,
    response_sha256: str,
    jurisdiction_tag: str,
) -> str:
    payload = {
        "seq": seq,
        "timestamp_utc": timestamp_utc,
        "request_id": request_id,
        "workload_id": workload_id,
        "caller_id": caller_id,
        "model_sha256": model_sha256,
        "profile_fingerprint": profile_fingerprint,
        "prompt_sha256": prompt_sha256,
        "response_sha256": response_sha256,
        "jurisdiction_tag": jurisdiction_tag,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def build_hash_chain(raw_events: Sequence[Mapping[str, Any]]) -> Tuple[AuditLogEntry, ...]:
    """Construct a deterministic SHA-256 hash-chained audit log from ordered events."""
    chain: List[AuditLogEntry] = []
    prev_hash = GENESIS_HASH
    for idx, ev in enumerate(raw_events):
        body = _canonical_entry_body(
            seq=idx,
            timestamp_utc=str(ev["timestamp_utc"]),
            request_id=str(ev["request_id"]),
            workload_id=str(ev["workload_id"]),
            caller_id=str(ev["caller_id"]),
            model_sha256=str(ev["model_sha256"]),
            profile_fingerprint=str(ev["profile_fingerprint"]),
            prompt_sha256=str(ev["prompt_sha256"]),
            response_sha256=str(ev["response_sha256"]),
            jurisdiction_tag=str(ev["jurisdiction_tag"]),
        )
        rec_hash = hashlib.sha256(f"{prev_hash}|{body}".encode("utf-8")).hexdigest()
        chain.append(
            AuditLogEntry(
                seq=idx,
                timestamp_utc=str(ev["timestamp_utc"]),
                request_id=str(ev["request_id"]),
                workload_id=str(ev["workload_id"]),
                caller_id=str(ev["caller_id"]),
                model_sha256=str(ev["model_sha256"]),
                profile_fingerprint=str(ev["profile_fingerprint"]),
                prompt_sha256=str(ev["prompt_sha256"]),
                response_sha256=str(ev["response_sha256"]),
                jurisdiction_tag=str(ev["jurisdiction_tag"]),
                prev_hash=prev_hash,
                record_hash=rec_hash,
            )
        )
        prev_hash = rec_hash
    return tuple(chain)


def verify_hash_chain(entries: Sequence[AuditLogEntry]) -> HashChainVerification:
    """Verify sequence numbering, monotonic timestamps, genesis anchor, and every SHA-256 link."""
    if not entries:
        return HashChainVerification(
            valid=False,
            entries_checked=0,
            head_hash=GENESIS_HASH,
            first_broken_seq=None,
            reason="Empty audit log chain",
        )

    expected_prev = GENESIS_HASH
    prev_ts = ""
    for idx, e in enumerate(entries):
        if e.seq != idx:
            return HashChainVerification(
                valid=False,
                entries_checked=idx,
                head_hash=expected_prev,
                first_broken_seq=e.seq,
                reason=f"Sequence gap or reorder: expected seq {idx}, got {e.seq}",
            )
        if prev_ts and e.timestamp_utc < prev_ts:
            return HashChainVerification(
                valid=False,
                entries_checked=idx,
                head_hash=expected_prev,
                first_broken_seq=e.seq,
                reason=f"Non-monotonic timestamp at seq {e.seq}: {e.timestamp_utc} < {prev_ts}",
            )
        if e.prev_hash != expected_prev:
            return HashChainVerification(
                valid=False,
                entries_checked=idx,
                head_hash=expected_prev,
                first_broken_seq=e.seq,
                reason=f"Broken prev_hash link at seq {e.seq}",
            )
        body = _canonical_entry_body(
            seq=e.seq,
            timestamp_utc=e.timestamp_utc,
            request_id=e.request_id,
            workload_id=e.workload_id,
            caller_id=e.caller_id,
            model_sha256=e.model_sha256,
            profile_fingerprint=e.profile_fingerprint,
            prompt_sha256=e.prompt_sha256,
            response_sha256=e.response_sha256,
            jurisdiction_tag=e.jurisdiction_tag,
        )
        recomputed = hashlib.sha256(f"{e.prev_hash}|{body}".encode("utf-8")).hexdigest()
        if recomputed != e.record_hash:
            return HashChainVerification(
                valid=False,
                entries_checked=idx,
                head_hash=expected_prev,
                first_broken_seq=e.seq,
                reason=f"Payload digest mismatch (tampering detected) at seq {e.seq}",
            )
        expected_prev = e.record_hash
        prev_ts = e.timestamp_utc

    return HashChainVerification(
        valid=True,
        entries_checked=len(entries),
        head_hash=expected_prev,
        first_broken_seq=None,
        reason="All hash links, sequence numbers, and timestamps verified",
    )


# ---------------------------------------------------------------------------
# Evidence Pack Completeness & Expiry Verifier
# ---------------------------------------------------------------------------

class ArtifactStatus(str, Enum):
    VALID = "valid"
    EXPIRING_SOON = "expiring_soon"
    EXPIRED = "expired"
    STALE_MODEL_BINDING = "stale_model_binding"
    INVALID_DIGEST = "invalid_digest"
    FUTURE_DATED = "future_dated"
    MISSING = "missing"


class PackVerdict(str, Enum):
    AUDIT_READY = "audit_ready"
    UPCOMING_GAPS = "upcoming_gaps"
    NON_COMPLIANT_BLOCKING = "non_compliant_blocking"


@dataclass(frozen=True)
class EvidenceArtifact:
    """Verifiable engineering artefact submitted into a regulatory evidence pack."""

    artifact_id: str
    artifact_type: EvidenceType
    workload_id: str
    issued_date: date
    valid_days: int
    sha256_digest: str
    issuer: str
    bound_model_sha256: str | None = None
    requires_model_binding: bool = True
    notes: str = ""

    def effective_expiry(self, max_obligation_age_days: int) -> date:
        window = min(self.valid_days, max_obligation_age_days)
        return self.issued_date + timedelta(days=window)


@dataclass(frozen=True)
class EvidenceCheckDetail:
    obligation_id: str
    jurisdiction: Jurisdiction
    enforceable_now: bool
    severity: ObligationSeverity
    evidence_type: EvidenceType
    status: ArtifactStatus
    artifact_id: str | None
    age_days: int | None
    days_remaining: int | None
    freshness_ratio: float
    message: str


@dataclass(frozen=True)
class JurisdictionSummary:
    jurisdiction: Jurisdiction
    obligations_total: int
    obligations_enforceable_now: int
    checks_passed: int
    checks_total: int
    enforceable_failures: int
    upcoming_failures: int
    mean_freshness_ratio: float


@dataclass(frozen=True)
class EvidencePackReport:
    workload_id: str
    as_of_date: date
    current_model_sha256: str
    verdict: PackVerdict
    total_checks: int
    passed_checks: int
    enforceable_blocking_failures: int
    enforceable_high_failures: int
    upcoming_gaps: int
    expiring_soon_warnings: int
    coverage_ratio: float
    mean_freshness_ratio: float
    pack_manifest_sha256: str
    jurisdiction_summaries: Tuple[JurisdictionSummary, ...]
    checks: Tuple[EvidenceCheckDetail, ...]


def verify_evidence_pack(
    workload_id: str,
    obligations: Sequence[RegulatoryObligation],
    artifacts: Sequence[EvidenceArtifact],
    as_of_date: date,
    current_model_sha256: str,
    expiring_soon_threshold_days: int = 30,
) -> EvidencePackReport:
    """Verify completeness, cryptographic validity, model binding, and freshness of an evidence pack."""
    if not is_valid_sha256(current_model_sha256):
        raise ValueError(f"current_model_sha256 must be 64 lowercase hex chars: {current_model_sha256}")

    # Index newest artefact per EvidenceType for this workload
    by_type: Dict[EvidenceType, List[EvidenceArtifact]] = {}
    for art in artifacts:
        if art.workload_id == workload_id:
            by_type.setdefault(art.artifact_type, []).append(art)
    for ev_type in by_type:
        by_type[ev_type].sort(key=lambda a: a.issued_date, reverse=True)

    details: List[EvidenceCheckDetail] = []
    enforceable_blocking = 0
    enforceable_high = 0
    upcoming_gaps = 0
    expiring_soon = 0

    for ob in obligations:
        enforceable = ob.is_enforceable(as_of_date)
        for ev_type in ob.required_evidence:
            candidates = by_type.get(ev_type, [])
            if not candidates:
                status = ArtifactStatus.MISSING
                detail = EvidenceCheckDetail(
                    obligation_id=ob.obligation_id,
                    jurisdiction=ob.jurisdiction,
                    enforceable_now=enforceable,
                    severity=ob.severity,
                    evidence_type=ev_type,
                    status=status,
                    artifact_id=None,
                    age_days=None,
                    days_remaining=None,
                    freshness_ratio=0.0,
                    message=f"Missing required {ev_type.value} for {ob.obligation_id}",
                )
            else:
                art = candidates[0]
                age = (as_of_date - art.issued_date).days
                window = min(art.valid_days, ob.max_evidence_age_days)
                remaining = window - age

                if not is_valid_sha256(art.sha256_digest):
                    status = ArtifactStatus.INVALID_DIGEST
                    freshness = 0.0
                    msg = f"Artefact {art.artifact_id} has invalid SHA-256 digest"
                elif age < 0:
                    status = ArtifactStatus.FUTURE_DATED
                    freshness = 0.0
                    msg = f"Artefact {art.artifact_id} is future-dated ({art.issued_date} > {as_of_date})"
                elif art.requires_model_binding and art.bound_model_sha256 != current_model_sha256:
                    status = ArtifactStatus.STALE_MODEL_BINDING
                    freshness = 0.0
                    msg = (
                        f"Artefact {art.artifact_id} bound to model "
                        f"{(art.bound_model_sha256 or 'none')[:12]} != active {current_model_sha256[:12]}"
                    )
                elif remaining < 0:
                    status = ArtifactStatus.EXPIRED
                    freshness = 0.0
                    msg = f"Artefact {art.artifact_id} expired {-remaining} days ago (window {window} d)"
                elif remaining <= expiring_soon_threshold_days:
                    status = ArtifactStatus.EXPIRING_SOON
                    freshness = round(max(0.0, remaining / window), 4) if window > 0 else 0.0
                    msg = f"Artefact {art.artifact_id} valid but expires in {remaining} days"
                    expiring_soon += 1
                else:
                    status = ArtifactStatus.VALID
                    freshness = round(max(0.0, remaining / window), 4) if window > 0 else 0.0
                    msg = f"Artefact {art.artifact_id} verified ({remaining} days remaining)"

                detail = EvidenceCheckDetail(
                    obligation_id=ob.obligation_id,
                    jurisdiction=ob.jurisdiction,
                    enforceable_now=enforceable,
                    severity=ob.severity,
                    evidence_type=ev_type,
                    status=status,
                    artifact_id=art.artifact_id,
                    age_days=age,
                    days_remaining=remaining,
                    freshness_ratio=freshness,
                    message=msg,
                )

            details.append(detail)
            is_pass = detail.status in (ArtifactStatus.VALID, ArtifactStatus.EXPIRING_SOON)
            if not is_pass:
                if enforceable:
                    if ob.severity == ObligationSeverity.BLOCKING:
                        enforceable_blocking += 1
                    elif ob.severity == ObligationSeverity.HIGH:
                        enforceable_high += 1
                else:
                    upcoming_gaps += 1

    total = len(details)
    passed = sum(1 for d in details if d.status in (ArtifactStatus.VALID, ArtifactStatus.EXPIRING_SOON))
    coverage = round(passed / total, 4) if total > 0 else 1.0
    mean_freshness = round(sum(d.freshness_ratio for d in details) / total, 4) if total > 0 else 1.0

    if enforceable_blocking > 0 or enforceable_high > 0:
        verdict = PackVerdict.NON_COMPLIANT_BLOCKING
    elif upcoming_gaps > 0:
        verdict = PackVerdict.UPCOMING_GAPS
    else:
        verdict = PackVerdict.AUDIT_READY

    # Per-jurisdiction rollup
    jur_summaries: List[JurisdictionSummary] = []
    for jur in Jurisdiction:
        j_obs = [o for o in obligations if o.jurisdiction == jur]
        j_det = [d for d in details if d.jurisdiction == jur]
        if not j_obs:
            continue
        j_passed = sum(1 for d in j_det if d.status in (ArtifactStatus.VALID, ArtifactStatus.EXPIRING_SOON))
        j_enf_fail = sum(
            1
            for d in j_det
            if d.enforceable_now and d.status not in (ArtifactStatus.VALID, ArtifactStatus.EXPIRING_SOON)
        )
        j_upc_fail = sum(
            1
            for d in j_det
            if (not d.enforceable_now) and d.status not in (ArtifactStatus.VALID, ArtifactStatus.EXPIRING_SOON)
        )
        j_fresh = round(sum(d.freshness_ratio for d in j_det) / len(j_det), 4) if j_det else 1.0
        jur_summaries.append(
            JurisdictionSummary(
                jurisdiction=jur,
                obligations_total=len(j_obs),
                obligations_enforceable_now=sum(1 for o in j_obs if o.is_enforceable(as_of_date)),
                checks_passed=j_passed,
                checks_total=len(j_det),
                enforceable_failures=j_enf_fail,
                upcoming_failures=j_upc_fail,
                mean_freshness_ratio=j_fresh,
            )
        )

    # Deterministic pack manifest digest
    manifest_payload = json.dumps(
        {
            "workload_id": workload_id,
            "as_of_date": as_of_date.isoformat(),
            "current_model_sha256": current_model_sha256,
            "verdict": verdict.value,
            "checks": [
                (d.obligation_id, d.evidence_type.value, d.status.value, d.artifact_id)
                for d in details
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    return EvidencePackReport(
        workload_id=workload_id,
        as_of_date=as_of_date,
        current_model_sha256=current_model_sha256,
        verdict=verdict,
        total_checks=total,
        passed_checks=passed,
        enforceable_blocking_failures=enforceable_blocking,
        enforceable_high_failures=enforceable_high,
        upcoming_gaps=upcoming_gaps,
        expiring_soon_warnings=expiring_soon,
        coverage_ratio=coverage,
        mean_freshness_ratio=mean_freshness,
        pack_manifest_sha256=manifest_sha,
        jurisdiction_summaries=tuple(jur_summaries),
        checks=tuple(details),
    )
