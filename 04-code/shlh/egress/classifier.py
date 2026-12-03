"""Deterministic request-time data classification and entity scanning.

Implements the monotonic sensitivity lattice and deterministic identifier
scanners (with mathematical checksum verification for Aadhaar Verhoeff and
ISO 7064 Mod-97-10 IBAN) used by Framework 10 (Egress Gate).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class DataClass(IntEnum):
    """Strictly ordered sensitivity lattice (higher value = stricter control)."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED_PII = 3
    SOVEREIGN_REGULATED = 4


# Verhoeff dihedral group D5 tables for Indian Aadhaar 12-digit validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_ENTITY_CODES = frozenset("PCHFATBLJG")

# Valid Indian GST state codes 01..38 plus 97 (Other Territory) and 99 (Centre)
_VALID_GST_STATES = frozenset(
    [f"{i:02d}" for i in range(1, 39)] + ["97", "99"]
)


def compute_verhoeff_check_digit(digits_without_check: str) -> str:
    """Compute the Verhoeff check digit for an 11-digit numeric string."""
    if not digits_without_check.isdigit():
        raise ValueError("Verhoeff input must contain only ASCII digits")
    c = 0
    for idx, ch in enumerate(reversed(digits_without_check)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def validate_verhoeff(digits: str) -> bool:
    """Return True iff the digit string satisfies the Verhoeff checksum."""
    if not digits or not digits.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def validate_aadhaar(raw: str) -> bool:
    """Validate Indian 12-digit Aadhaar number (prefix [2-9] + Verhoeff)."""
    compact = re.sub(r"[\s-]", "", raw)
    if len(compact) != 12 or not compact.isdigit():
        return False
    if compact[0] in ("0", "1"):
        return False
    return validate_verhoeff(compact)


def validate_pan(raw: str) -> bool:
    """Validate Indian 10-character PAN format and 4th-char holder code."""
    s = raw.strip().upper()
    if len(s) != 10:
        return False
    if not (s[:5].isalpha() and s[5:9].isdigit() and s[9].isalpha()):
        return False
    return s[3] in _PAN_ENTITY_CODES


def validate_gstin(raw: str) -> bool:
    """Validate Indian 15-character GSTIN (state code + valid PAN + entity + Z + check)."""
    s = raw.strip().upper()
    if len(s) != 15:
        return False
    if s[:2] not in _VALID_GST_STATES:
        return False
    if not validate_pan(s[2:12]):
        return False
    if not s[12].isalnum():
        return False
    if s[13] != "Z":
        return False
    return s[14].isalnum()


def validate_iban(raw: str) -> bool:
    """Validate ISO 13616 IBAN using ISO 7064 Mod-97-10 checksum."""
    compact = re.sub(r"\s+", "", raw).upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric_parts = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        else:
            numeric_parts.append(str(ord(ch) - 55))
    numeric_str = "".join(numeric_parts)
    # Streaming mod 97 to avoid huge intermediate allocations
    remainder = 0
    for ch in numeric_str:
        remainder = (remainder * 10 + (ord(ch) - 48)) % 97
    return remainder == 1


def compute_iban_check_digits(country_code: str, bban: str) -> str:
    """Construct valid ISO 7064 Mod-97-10 check digits for a synthetic IBAN."""
    cc = country_code.strip().upper()
    bban_clean = re.sub(r"\s+", "", bban).upper()
    if len(cc) != 2 or not cc.isalpha() or not bban_clean.isalnum():
        raise ValueError("Invalid country code or BBAN")
    rearranged = bban_clean + cc + "00"
    numeric_str = "".join(
        ch if ch.isdigit() else str(ord(ch) - 55) for ch in rearranged
    )
    remainder = 0
    for ch in numeric_str:
        remainder = (remainder * 10 + (ord(ch) - 48)) % 97
    check = 98 - remainder
    return f"{check:02d}"


def validate_ssn(raw: str) -> bool:
    """Validate US SSN format excluding disallowed SSA area/group/serial blocks."""
    m = re.fullmatch(r"(\d{3})-(\d{2})-(\d{4})", raw.strip())
    if not m:
        return False
    area, group, serial = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if area in (0, 666) or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


@dataclass(frozen=True)
class EntityFinding:
    """Single deterministic entity match inside a prompt payload."""

    entity_type: str
    value: str
    start: int
    end: int
    data_class: DataClass
    validator: str


@dataclass(frozen=True)
class ClassificationResult:
    """Output of request-time monotonic data classification."""

    effective_class: DataClass
    caller_class: Optional[DataClass]
    tenant_floor: DataClass
    workload_floor: DataClass
    scanner_class: DataClass
    findings: Tuple[EntityFinding, ...]
    counts_by_type: Dict[str, int]
    escalated_from_caller: bool
    missing_metadata_fail_closed: bool
    bytes_scanned: int
    scan_duration_us: float


# Default tenant residency -> minimum sensitivity floor
DEFAULT_TENANT_FLOORS: Dict[str, DataClass] = {
    "PUBLIC_DEMO": DataClass.PUBLIC,
    "INTERNAL_OPS": DataClass.INTERNAL,
    "IN_CLIENT": DataClass.CONFIDENTIAL,
    "EU_CLIENT": DataClass.CONFIDENTIAL,
    "US_CLIENT": DataClass.CONFIDENTIAL,
    "EU_HEALTH_AIRGAP": DataClass.SOVEREIGN_REGULATED,
}

# Default workload -> minimum sensitivity floor
DEFAULT_WORKLOAD_FLOORS: Dict[str, DataClass] = {
    "invoice_extraction": DataClass.RESTRICTED_PII,
    "tax_notice_triage": DataClass.RESTRICTED_PII,
    "contract_review": DataClass.CONFIDENTIAL,
    "knowledge_assistant": DataClass.INTERNAL,
    "email_drafting": DataClass.INTERNAL,
    "meeting_summaries": DataClass.INTERNAL,
    "coding_assistant": DataClass.INTERNAL,
    "records_summarisation": DataClass.SOVEREIGN_REGULATED,
    "clinical_coding_hints": DataClass.SOVEREIGN_REGULATED,
    "diff_summary": DataClass.INTERNAL,
}

# Compiled regex patterns for deterministic scanning
_RE_GSTIN = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b")
_RE_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_RE_AADHAAR = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_RE_IBAN = re.compile(
    r"\b[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b"
)
_RE_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_RE_API_KEY = re.compile(
    r"(?:"
    r"\bsk-(?:live|proj|test|ant)?-?[A-Za-z0-9_-]{16,}\b"
    r"|\bghp_[A-Za-z0-9]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r")"
)
_RE_HEALTH_MARKER = re.compile(
    r"(?:"
    r"\bICD-10\s*[:#]?\s*[A-TV-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?\b"
    r"|\bKVNR\s*[:#]?\s*[A-Z][0-9]{9}\b"
    r"|\bPID\|\d+\|[A-Z0-9-]+\|"
    r")"
)
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class DeterministicClassifier:
    """Multi-layer deterministic scanner + monotonic sensitivity lattice join."""

    def __init__(
        self,
        client_entities: Sequence[str] = (),
        tenant_floors: Optional[Dict[str, DataClass]] = None,
        workload_floors: Optional[Dict[str, DataClass]] = None,
        unknown_metadata_class: DataClass = DataClass.SOVEREIGN_REGULATED,
    ) -> None:
        self.client_entities: Tuple[str, ...] = tuple(
            sorted({c.strip() for c in client_entities if c.strip()}, key=len, reverse=True)
        )
        if self.client_entities:
            escaped = [re.escape(name) for name in self.client_entities]
            self._client_re: Optional[re.Pattern[str]] = re.compile(
                r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)",
                re.IGNORECASE,
            )
        else:
            self._client_re = None

        self.tenant_floors = dict(DEFAULT_TENANT_FLOORS)
        if tenant_floors:
            self.tenant_floors.update(tenant_floors)

        self.workload_floors = dict(DEFAULT_WORKLOAD_FLOORS)
        if workload_floors:
            self.workload_floors.update(workload_floors)

        self.unknown_metadata_class = unknown_metadata_class

    def scan_text(self, text: str) -> Tuple[EntityFinding, ...]:
        """Run all deterministic detectors and resolve overlapping spans."""
        raw_findings: List[EntityFinding] = []

        for m in _RE_GSTIN.finditer(text):
            if validate_gstin(m.group(0)):
                raw_findings.append(
                    EntityFinding(
                        entity_type="GSTIN",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.RESTRICTED_PII,
                        validator="gstin_structure_and_pan",
                    )
                )

        for m in _RE_PAN.finditer(text):
            if validate_pan(m.group(0)):
                raw_findings.append(
                    EntityFinding(
                        entity_type="PAN",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.RESTRICTED_PII,
                        validator="pan_format_and_holder_code",
                    )
                )

        for m in _RE_AADHAAR.finditer(text):
            if validate_aadhaar(m.group(0)):
                raw_findings.append(
                    EntityFinding(
                        entity_type="AADHAAR",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.RESTRICTED_PII,
                        validator="verhoeff_d5_checksum",
                    )
                )

        for m in _RE_IBAN.finditer(text):
            if validate_iban(m.group(0)):
                raw_findings.append(
                    EntityFinding(
                        entity_type="IBAN",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.RESTRICTED_PII,
                        validator="iso7064_mod97_10",
                    )
                )

        for m in _RE_SSN.finditer(text):
            if validate_ssn(m.group(0)):
                raw_findings.append(
                    EntityFinding(
                        entity_type="SSN",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.RESTRICTED_PII,
                        validator="ssa_block_rules",
                    )
                )

        for m in _RE_API_KEY.finditer(text):
            raw_findings.append(
                EntityFinding(
                    entity_type="API_KEY",
                    value=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    data_class=DataClass.RESTRICTED_PII,
                    validator="secret_prefix_signature",
                )
            )

        for m in _RE_HEALTH_MARKER.finditer(text):
            raw_findings.append(
                EntityFinding(
                    entity_type="HEALTH_RECORD",
                    value=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    data_class=DataClass.SOVEREIGN_REGULATED,
                    validator="clinical_identifier_pattern",
                )
            )

        for m in _RE_EMAIL.finditer(text):
            raw_findings.append(
                EntityFinding(
                    entity_type="EMAIL",
                    value=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    data_class=DataClass.RESTRICTED_PII,
                    validator="rfc5322_subset",
                )
            )

        if self._client_re is not None:
            for m in self._client_re.finditer(text):
                raw_findings.append(
                    EntityFinding(
                        entity_type="CLIENT_ENTITY",
                        value=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        data_class=DataClass.CONFIDENTIAL,
                        validator="registered_client_dictionary",
                    )
                )

        return self._resolve_overlaps(raw_findings)

    @staticmethod
    def _resolve_overlaps(findings: List[EntityFinding]) -> Tuple[EntityFinding, ...]:
        """Resolve overlapping spans: prefer highest DataClass, then longest span, then earliest start."""
        if not findings:
            return ()
        ranked = sorted(
            findings,
            key=lambda f: (-int(f.data_class), -(f.end - f.start), f.start, f.entity_type),
        )
        accepted: List[EntityFinding] = []
        for cand in ranked:
            overlaps = any(
                not (cand.end <= ex.start or cand.start >= ex.end) for ex in accepted
            )
            if not overlaps:
                accepted.append(cand)
        accepted.sort(key=lambda f: (f.start, f.end))
        return tuple(accepted)

    def classify(
        self,
        text: str,
        *,
        caller_class: Optional[DataClass],
        tenant_tag: Optional[str],
        workload_id: Optional[str],
    ) -> ClassificationResult:
        """Compute monotonic least-upper-bound DataClass across all four sources.

        Missing or unknown metadata fails closed to ``unknown_metadata_class``.
        """
        t0 = time.perf_counter()
        findings = self.scan_text(text)
        elapsed_us = (time.perf_counter() - t0) * 1e6

        missing_meta = False
        if caller_class is None:
            missing_meta = True
            caller_effective = self.unknown_metadata_class
        else:
            caller_effective = caller_class

        if not tenant_tag or tenant_tag not in self.tenant_floors:
            missing_meta = True
            tenant_floor = self.unknown_metadata_class
        else:
            tenant_floor = self.tenant_floors[tenant_tag]

        if not workload_id or workload_id not in self.workload_floors:
            missing_meta = True
            workload_floor = self.unknown_metadata_class
        else:
            workload_floor = self.workload_floors[workload_id]

        scanner_class = (
            max((f.data_class for f in findings), default=DataClass.PUBLIC)
        )

        effective = max(caller_effective, tenant_floor, workload_floor, scanner_class)
        escalated = caller_class is not None and effective > caller_class

        counts: Dict[str, int] = {}
        for f in findings:
            counts[f.entity_type] = counts.get(f.entity_type, 0) + 1

        return ClassificationResult(
            effective_class=effective,
            caller_class=caller_class,
            tenant_floor=tenant_floor,
            workload_floor=workload_floor,
            scanner_class=scanner_class,
            findings=findings,
            counts_by_type=counts,
            escalated_from_caller=escalated,
            missing_metadata_fail_closed=missing_meta,
            bytes_scanned=len(text.encode("utf-8")),
            scan_duration_us=round(elapsed_us, 3),
        )


def compound_escape_probability(
    entity_count: int,
    per_entity_recall: float,
) -> float:
    """Exact probability that >= 1 sensitive entity escapes a detector of recall r.

    P_leak(m, r) = 1 - r^m
    """
    if entity_count < 0:
        raise ValueError("entity_count must be >= 0")
    if not (0.0 <= per_entity_recall <= 1.0):
        raise ValueError("per_entity_recall must lie in [0, 1]")
    if entity_count == 0:
        return 0.0
    return 1.0 - math.pow(per_entity_recall, entity_count)


def expected_leaking_requests(
    monthly_requests: int,
    entity_count: int,
    per_entity_recall: float,
) -> float:
    """Expected monthly requests leaking >= 1 sensitive entity."""
    if monthly_requests < 0:
        raise ValueError("monthly_requests must be >= 0")
    return monthly_requests * compound_escape_probability(
        entity_count, per_entity_recall
    )
