"""Tamper-evident SHA-256 / HMAC-SHA256 hash-chained audit ledger for egress decisions.

Enforces the Zero-Plaintext-Audit invariant: audit entries capture cryptographic
content digests, entity-type counts, policy/ZDR hashes, and QI risk metrics,
and explicitly forbid raw prompt text or vault mappings.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


GENESIS_SEED = "SHLH-EGRESS-AUDIT-GENESIS-V1"
GENESIS_HASH = hashlib.sha256(GENESIS_SEED.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditRecord:
    """Single immutable egress-gate decision record (zero plaintext PII)."""

    seq: int
    timestamp_utc: str
    request_id: str
    tenant_tag: str
    workload_id: str
    endpoint_id: str
    policy_id: str
    policy_hash: str
    action: str
    allowed: bool
    reason_code: str
    effective_class: str
    transform_applied: str
    entities_detected: Dict[str, int]
    entities_masked: int
    qi_effective_bits: float
    k_eff: float
    reid_probability: float
    estimated_tokens: int
    estimated_cost_usd: float
    prompt_sha256: str
    egress_payload_sha256: Optional[str]
    prev_hash: str
    entry_hash: str
    hmac_sig: str


@dataclass(frozen=True)
class AuditVerificationResult:
    """Result of verifying the complete cryptographic audit chain."""

    valid: bool
    entries_checked: int
    first_broken_seq: Optional[int]
    error_reason: Optional[str]


def _canonical_payload(record_dict: Dict[str, Any]) -> bytes:
    """Serialise all non-signature fields canonically for deterministic hashing."""
    body = {
        k: v
        for k, v in record_dict.items()
        if k not in ("entry_hash", "hmac_sig")
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_entry_hash(record_dict: Dict[str, Any]) -> str:
    """Compute h_i = SHA-256(canonical_json(e_i) || prev_hash)."""
    canonical = _canonical_payload(record_dict)
    h = hashlib.sha256()
    h.update(canonical)
    h.update(record_dict["prev_hash"].encode("utf-8"))
    return h.hexdigest()


def compute_entry_hmac(entry_hash: str, signing_key: bytes) -> str:
    """Compute HMAC-SHA256 authentication tag over the entry hash."""
    return hmac.new(signing_key, entry_hash.encode("utf-8"), hashlib.sha256).hexdigest()


class EgressAuditLedger:
    """Append-only tamper-evident egress decision ledger."""

    def __init__(
        self,
        signing_key: bytes,
        *,
        fail_sink: bool = False,
    ) -> None:
        if not signing_key:
            raise ValueError("signing_key must be non-empty")
        self._signing_key = signing_key
        self._records: List[AuditRecord] = []
        self._tip_hash: str = GENESIS_HASH
        self.fail_sink = fail_sink

    @property
    def tip_hash(self) -> str:
        return self._tip_hash

    @property
    def records(self) -> Tuple[AuditRecord, ...]:
        return tuple(self._records)

    def append(
        self,
        *,
        timestamp_utc: str,
        request_id: str,
        tenant_tag: str,
        workload_id: str,
        endpoint_id: str,
        policy_id: str,
        policy_hash: str,
        action: str,
        allowed: bool,
        reason_code: str,
        effective_class: str,
        transform_applied: str,
        entities_detected: Dict[str, int],
        entities_masked: int,
        qi_effective_bits: float,
        k_eff: float,
        reid_probability: float,
        estimated_tokens: int,
        estimated_cost_usd: float,
        prompt_sha256: str,
        egress_payload_sha256: Optional[str],
    ) -> AuditRecord:
        """Append a signed, hash-chained audit record. Raises on sink failure."""
        if self.fail_sink:
            raise IOError("Audit sink unavailable — refusing unlogged egress")

        seq = len(self._records)
        prev_hash = self._tip_hash
        draft: Dict[str, Any] = {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "request_id": request_id,
            "tenant_tag": tenant_tag,
            "workload_id": workload_id,
            "endpoint_id": endpoint_id,
            "policy_id": policy_id,
            "policy_hash": policy_hash,
            "action": action,
            "allowed": allowed,
            "reason_code": reason_code,
            "effective_class": effective_class,
            "transform_applied": transform_applied,
            "entities_detected": dict(sorted(entities_detected.items())),
            "entities_masked": entities_masked,
            "qi_effective_bits": round(qi_effective_bits, 4),
            "k_eff": round(k_eff, 4),
            "reid_probability": round(reid_probability, 6),
            "estimated_tokens": estimated_tokens,
            "estimated_cost_usd": round(estimated_cost_usd, 6),
            "prompt_sha256": prompt_sha256,
            "egress_payload_sha256": egress_payload_sha256,
            "prev_hash": prev_hash,
        }
        entry_hash = compute_entry_hash(draft)
        sig = compute_entry_hmac(entry_hash, self._signing_key)
        draft["entry_hash"] = entry_hash
        draft["hmac_sig"] = sig

        rec = AuditRecord(**draft)
        self._records.append(rec)
        self._tip_hash = entry_hash
        return rec

    def to_jsonl(self) -> str:
        """Serialise ledger to canonical JSON Lines format."""
        return "\n".join(
            json.dumps(asdict(r), sort_keys=True, separators=(",", ":"))
            for r in self._records
        )

    def mean_record_bytes(self) -> float:
        """Return mean UTF-8 JSON size per audit record in bytes."""
        if not self._records:
            return 0.0
        total = sum(
            len(json.dumps(asdict(r), sort_keys=True, separators=(",", ":")).encode("utf-8"))
            for r in self._records
        )
        return total / len(self._records)


def verify_audit_chain(
    records: Sequence[AuditRecord],
    signing_key: bytes,
) -> AuditVerificationResult:
    """Independently verify sequence continuity, SHA-256 hash links and HMAC tags."""
    expected_prev = GENESIS_HASH
    prev_ts: Optional[str] = None

    for idx, rec in enumerate(records):
        if rec.seq != idx:
            return AuditVerificationResult(
                valid=False,
                entries_checked=idx,
                first_broken_seq=idx,
                error_reason=f"Sequence gap or reorder: expected seq {idx}, got {rec.seq}",
            )
        if rec.prev_hash != expected_prev:
            return AuditVerificationResult(
                valid=False,
                entries_checked=idx,
                first_broken_seq=idx,
                error_reason="Broken prev_hash link (deletion, insertion, or tampering)",
            )
        rec_dict = asdict(rec)
        recomputed_hash = compute_entry_hash(rec_dict)
        if not hmac.compare_digest(recomputed_hash, rec.entry_hash):
            return AuditVerificationResult(
                valid=False,
                entries_checked=idx,
                first_broken_seq=idx,
                error_reason="Entry payload tampered: SHA-256 digest mismatch",
            )
        expected_sig = compute_entry_hmac(rec.entry_hash, signing_key)
        if not hmac.compare_digest(expected_sig, rec.hmac_sig):
            return AuditVerificationResult(
                valid=False,
                entries_checked=idx,
                first_broken_seq=idx,
                error_reason="HMAC signature invalid",
            )
        if prev_ts is not None and rec.timestamp_utc < prev_ts:
            return AuditVerificationResult(
                valid=False,
                entries_checked=idx,
                first_broken_seq=idx,
                error_reason=f"Monotonic timestamp violation: {rec.timestamp_utc} < {prev_ts}",
            )
        prev_ts = rec.timestamp_utc
        expected_prev = rec.entry_hash

    return AuditVerificationResult(
        valid=True,
        entries_checked=len(records),
        first_broken_seq=None,
        error_reason=None,
    )


def audit_storage_footprint(
    monthly_requests: int,
    bytes_per_record: float,
    retention_years: int = 7,
    gzip_compression_ratio: float = 0.35,
) -> Dict[str, float]:
    """Calculate audit-log storage in both decimal GB (10^9 B) and binary GiB (2^30 B)."""
    if monthly_requests < 0 or bytes_per_record < 0 or retention_years <= 0:
        raise ValueError("Invalid storage sizing parameter")
    if not (0.05 <= gzip_compression_ratio <= 1.0):
        raise ValueError("gzip_compression_ratio must lie in [0.05, 1.0]")

    total_records = monthly_requests * 12 * retention_years
    raw_bytes = total_records * bytes_per_record
    compressed_bytes = raw_bytes * gzip_compression_ratio

    dec_gb = 1e9
    bin_gib = float(1 << 30)  # 1,073,741,824 bytes

    return {
        "total_records": float(total_records),
        "raw_bytes": round(raw_bytes, 2),
        "raw_gb_decimal": round(raw_bytes / dec_gb, 4),
        "raw_gib_binary": round(raw_bytes / bin_gib, 4),
        "compressed_gb_decimal": round(compressed_bytes / dec_gb, 4),
        "compressed_gib_binary": round(compressed_bytes / bin_gib, 4),
    }
