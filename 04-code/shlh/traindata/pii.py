"""Consent gating, deterministic PII detection, and format-preserving pseudonymisation.

Implements production-grade, deterministic (Tier T0 CPU) data-ingestion gates for
LLM specialisation pipelines:
- Purpose-limitation and engagement-letter consent gates (India DPDP / EU GDPR /
  client processor boundaries and open-source licence gates).
- High-precision PII detection with mathematical checksum verification:
  * Indian PAN (structure + 4th-character entity-type validation)
  * Indian GSTIN (valid state code + PAN body + ISO/GST mod-36 check digit)
  * Indian Aadhaar (12-digit + exact Verhoeff checksum)
  * EU IBAN (country length + ISO 7064 Mod-97-10 checksum)
  * US SSN (area/group/serial validation) & US EIN (valid IRS prefix)
  * Email addresses and E.164 / Indian phone numbers
- Deterministic HMAC-SHA256 format-preserving synthetic replacement (preserving
  intra-document coreference and realistic token structure without leaking PII).
- Residual PII leakage statistical upper bounds (exact Clopper-Pearson zero-leak
  bound and Wilson upper bound for manual QA audits).

Educational engineering tooling only; does not constitute legal advice.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Consent & Purpose-Limitation Gate
# ---------------------------------------------------------------------------

ALLOWED_PURPOSES = frozenset({"evaluation", "calibration", "training"})
PERMISSIVE_OSI_LICENCES = frozenset(
    {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0", "CC0-1.0"}
)


@dataclass(frozen=True)
class SourceRecord:
    """Metadata and payload for a candidate record entering the dataset pipeline."""

    record_id: str
    document_id: str
    source_type: str  # "client_production", "synthetic_internal", "public_diff", "clinical_ehr"
    jurisdiction: str  # "IN", "EU", "US"
    text: str
    engagement_letter_version: Optional[str] = None  # e.g., "2026-standard", "2027-renewal-v1"
    client_training_consent: bool = False
    consent_withdrawn: bool = False
    special_category_health: bool = False
    pseudonymised_upstream: bool = False
    dpia_approved: bool = False
    licence_id: Optional[str] = None
    entity_id: Optional[str] = None
    expected_json: Optional[Dict[str, object]] = None


@dataclass(frozen=True)
class ConsentPolicy:
    """Explicit admission rules for a dataset build."""

    target_purpose: str  # "evaluation", "calibration", or "training"
    allow_client_production_without_2027_clause: bool = False
    require_explicit_training_consent: bool = True
    require_dpia_for_special_category: bool = True
    require_upstream_pseudonymisation_for_health: bool = True
    allowed_jurisdictions: Tuple[str, ...] = ("IN", "EU", "US")
    require_osi_licence_for_public: bool = True


@dataclass(frozen=True)
class GateDecision:
    """Audit decision for a single candidate record."""

    record_id: str
    admitted: bool
    reason_code: str
    detail: str


class ConsentGate:
    """Deterministic purpose-limitation and legal-basis admission gate."""

    def __init__(self, policy: ConsentPolicy) -> None:
        if policy.target_purpose not in ALLOWED_PURPOSES:
            raise ValueError(f"Unsupported target_purpose: {policy.target_purpose!r}")
        self.policy = policy

    def evaluate(self, record: SourceRecord) -> GateDecision:
        """Evaluate whether a single record may enter the target pipeline."""
        p = self.policy

        if record.jurisdiction not in p.allowed_jurisdictions:
            return GateDecision(
                record.record_id,
                False,
                "BLOCK_JURISDICTION",
                f"Jurisdiction {record.jurisdiction!r} outside allowed {p.allowed_jurisdictions}",
            )

        if record.consent_withdrawn:
            return GateDecision(
                record.record_id,
                False,
                "BLOCK_CONSENT_WITHDRAWN",
                "Data principal or controller consent has been withdrawn",
            )

        if record.source_type == "public_diff":
            if p.require_osi_licence_for_public and (
                record.licence_id not in PERMISSIVE_OSI_LICENCES
            ):
                return GateDecision(
                    record.record_id,
                    False,
                    "BLOCK_NON_PERMISSIVE_LICENCE",
                    f"Public record licence {record.licence_id!r} not in approved permissive OSI set",
                )
            return GateDecision(
                record.record_id, True, "ADMIT_PUBLIC_PERMISSIVE", "Permissive OSI public source"
            )

        if record.source_type == "synthetic_internal":
            return GateDecision(
                record.record_id, True, "ADMIT_SYNTHETIC_INTERNAL", "Internally authored synthetic data"
            )

        if record.source_type == "clinical_ehr":
            if p.target_purpose == "training":
                if p.require_dpia_for_special_category and not record.dpia_approved:
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_MISSING_DPIA",
                        "Special-category health data requires approved DPIA before training",
                    )
                if p.require_upstream_pseudonymisation_for_health and not record.pseudonymised_upstream:
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_UNPSEUDONYMISED_HEALTH",
                        "Clinical EHR records must be pseudonymised upstream before training ingestion",
                    )
                if p.require_explicit_training_consent and not record.client_training_consent:
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_NO_ART9_BASIS",
                        "No documented Art. 9(2) training basis or consent recorded",
                    )
            return GateDecision(
                record.record_id,
                True,
                "ADMIT_CLINICAL_GOVERNED",
                "Clinical record satisfies pseudonymisation, DPIA, and basis gates",
            )

        if record.source_type == "client_production":
            # Saffron Ledger constraint: 2026-standard engagement letters permit
            # golden-set evaluation, NOT model training until 2027 renewal clauses.
            if p.target_purpose == "training":
                if (
                    record.engagement_letter_version == "2026-standard"
                    and not p.allow_client_production_without_2027_clause
                ):
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_ENGAGEMENT_LETTER_SILENT",
                        "2026-standard engagement letter silent on training; permitted for evaluation only",
                    )
                if p.require_explicit_training_consent and not record.client_training_consent:
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_NO_TRAINING_CONSENT",
                        "Missing explicit controller instruction / DPDP training consent",
                    )
            elif p.target_purpose == "calibration":
                # Chapter 12 Leena Kapoor rule: calibration for client-facing models
                # uses synthetic/public text until 2027 letters.
                if (
                    record.engagement_letter_version == "2026-standard"
                    and not p.allow_client_production_without_2027_clause
                ):
                    return GateDecision(
                        record.record_id,
                        False,
                        "BLOCK_CALIBRATION_POLICY",
                        "2026-standard client documents excluded from client-facing calibration sets",
                    )
            return GateDecision(
                record.record_id,
                True,
                f"ADMIT_CLIENT_{p.target_purpose.upper()}",
                f"Client production record cleared for {p.target_purpose}",
            )

        return GateDecision(
            record.record_id,
            False,
            "BLOCK_UNKNOWN_SOURCE_TYPE",
            f"Unrecognised source_type {record.source_type!r}",
        )

    def filter_batch(
        self, records: Iterable[SourceRecord]
    ) -> Tuple[List[SourceRecord], List[GateDecision]]:
        """Partition a batch into admitted records and full audit decisions."""
        admitted: List[SourceRecord] = []
        decisions: List[GateDecision] = []
        for rec in records:
            dec = self.evaluate(rec)
            decisions.append(dec)
            if dec.admitted:
                admitted.append(rec)
        return admitted, decisions


# ---------------------------------------------------------------------------
# Mathematical Checksum Validators for High-Precision PII Detection
# ---------------------------------------------------------------------------

# Verhoeff tables for 12-digit Indian Aadhaar validation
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

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_VALID_IN_STATE_CODES = frozenset(
    {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
)
_PAN_ENTITY_CHARS = frozenset("PCHFATBLJG")
_IBAN_LENGTHS: Dict[str, int] = {
    "DE": 22,
    "FR": 27,
    "NL": 18,
    "ES": 24,
    "IT": 27,
    "IE": 22,
    "BE": 16,
    "AT": 20,
    "PL": 28,
    "SE": 24,
    "GB": 22,
}
_VALID_EIN_PREFIXES = frozenset(
    {
        "01", "02", "03", "04", "05", "06", "10", "11", "12", "13", "14", "15",
        "16", "20", "21", "22", "23", "24", "25", "26", "27", "30", "31", "32",
        "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44",
        "45", "46", "47", "48", "50", "51", "52", "53", "54", "55", "56", "57",
        "58", "59", "60", "61", "62", "63", "64", "65", "66", "67", "68", "71",
        "72", "73", "74", "75", "76", "77", "80", "81", "82", "83", "84", "85",
        "86", "87", "88", "90", "91", "92", "93", "94", "95", "98", "99",
    }
)


def compute_verhoeff_check_digit(digits_11: str) -> str:
    """Compute the Verhoeff check digit for an 11-digit string."""
    if not (len(digits_11) == 11 and digits_11.isdigit()):
        raise ValueError("Expected exactly 11 decimal digits")
    c = 0
    for idx, ch in enumerate(reversed(digits_11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def verify_verhoeff(digits: str) -> bool:
    """Verify a Verhoeff-checksummed digit string (e.g. 12-digit Aadhaar)."""
    clean = re.sub(r"[\s-]", "", digits)
    if len(clean) != 12 or not clean.isdigit() or clean[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(clean)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def compute_gstin_check_digit(prefix_14: str) -> str:
    """Compute the official mod-36 GSTIN check character for the 14-char prefix."""
    p = prefix_14.upper()
    if len(p) != 14:
        raise ValueError("GSTIN prefix must be 14 characters")
    total = 0
    for idx, ch in enumerate(p):
        val = _GSTIN_CHARS.find(ch)
        if val < 0:
            raise ValueError(f"Invalid GSTIN character: {ch!r}")
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    remainder = total % 36
    check_val = (36 - remainder) % 36
    return _GSTIN_CHARS[check_val]


def verify_gstin(gstin: str) -> bool:
    """Validate Indian GSTIN: state code + PAN format + mod-36 check digit."""
    g = gstin.upper()
    if len(g) != 15:
        return False
    if g[:2] not in _VALID_IN_STATE_CODES:
        return False
    if not re.fullmatch(r"[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]", g[2:12]):
        return False
    if g[12] not in _GSTIN_CHARS[1:] or g[13] != "Z":
        return False
    return compute_gstin_check_digit(g[:14]) == g[14]


def compute_iban_check_digits(country: str, bban: str) -> str:
    """Compute ISO 7064 Mod-97-10 two-digit IBAN check code."""
    rearranged = (bban + country + "00").upper()
    expanded = "".join(
        str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged
    )
    rem = int(expanded) % 97
    return f"{98 - rem:02d}"


def verify_iban(iban: str) -> bool:
    """Validate EU/UK IBAN structure, country length, and ISO 7064 Mod-97-10 checksum."""
    clean = re.sub(r"\s+", "", iban).upper()
    if len(clean) < 15 or len(clean) > 34:
        return False
    country = clean[:2]
    if country in _IBAN_LENGTHS and len(clean) != _IBAN_LENGTHS[country]:
        return False
    if not (country.isalpha() and clean[2:4].isdigit() and clean[4:].isalnum()):
        return False
    rearranged = clean[4:] + clean[:4]
    expanded = "".join(
        str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged
    )
    return int(expanded) % 97 == 1


# ---------------------------------------------------------------------------
# Deterministic PII Redactor & Format-Preserving Pseudonymiser
# ---------------------------------------------------------------------------

_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    # Match GSTIN before PAN because GSTIN embeds a 10-character PAN!
    ("IN_GSTIN", re.compile(r"\b\d{2}[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    ("IN_PAN", re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b")),
    ("EU_IBAN", re.compile(r"\b(?:DE|FR|NL|ES|IT|IE|BE|AT|PL|SE|GB)\d{2}(?:[\s]?[A-Z0-9]{4}){2,7}(?:[\s]?[A-Z0-9]{1,4})?\b")),
    ("IN_AADHAAR", re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("US_SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("US_EIN", re.compile(r"\b\d{2}-\d{7}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+91[\s-]?[6-9]\d{9}|\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4})(?!\w)")),
)


@dataclass(frozen=True)
class PIIMatch:
    """Single verified PII span detected in text."""

    entity_type: str
    start: int
    end: int
    original: str
    replacement: str


@dataclass(frozen=True)
class RedactionResult:
    """Result of deterministic PII detection and redaction/pseudonymisation."""

    redacted_text: str
    matches: Tuple[PIIMatch, ...]
    counts_by_type: Dict[str, int]
    mode: str


class PIIRedactor:
    """Deterministic PII detector with mask and format-preserving synthetic modes."""

    def __init__(
        self,
        secret_salt: bytes = b"shlh-ch54-ephemeral-salt-v1",
        verify_checksums: bool = True,
    ) -> None:
        self._salt = secret_salt
        self._verify_checksums = verify_checksums

    def _hmac_bytes(self, entity_type: str, canonical_value: str) -> bytes:
        msg = f"{entity_type}:{canonical_value}".encode("utf-8")
        return hmac.new(self._salt, msg, hashlib.sha256).digest()

    def _is_valid_match(self, entity_type: str, value: str) -> bool:
        if not self._verify_checksums:
            return True
        if entity_type == "IN_GSTIN":
            return verify_gstin(value)
        if entity_type == "IN_AADHAAR":
            return verify_verhoeff(value)
        if entity_type == "EU_IBAN":
            return verify_iban(value)
        if entity_type == "US_EIN":
            return value[:2] in _VALID_EIN_PREFIXES
        return True

    def _synthetic_replacement(self, entity_type: str, original: str) -> str:
        """Generate a deterministic, format- and checksum-valid synthetic surrogate."""
        canon = re.sub(r"[\s-]", "", original).upper() if entity_type != "EMAIL" else original.lower()
        digest = self._hmac_bytes(entity_type, canon)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        digits = "0123456789"

        if entity_type == "IN_PAN":
            p0 = letters[digest[0] % 26]
            p1 = letters[digest[1] % 26]
            p2 = letters[digest[2] % 26]
            p3 = original[3]  # preserve entity class (C=Company, P=Person, etc.)
            p4 = letters[digest[3] % 26]
            num = "".join(digits[digest[4 + i] % 10] for i in range(4))
            p9 = letters[digest[8] % 26]
            return f"{p0}{p1}{p2}{p3}{p4}{num}{p9}"

        if entity_type == "IN_GSTIN":
            state = original[:2]  # preserve Indian state code for GST tax logic!
            pan_syn = self._synthetic_replacement("IN_PAN", original[2:12])
            reg_num = _GSTIN_CHARS[1 + (digest[9] % 35)]
            prefix14 = f"{state}{pan_syn}{reg_num}Z"
            chk = compute_gstin_check_digit(prefix14)
            return f"{prefix14}{chk}"

        if entity_type == "IN_AADHAAR":
            first = str(2 + (digest[0] % 8))  # Aadhaar never starts with 0 or 1
            rest10 = "".join(digits[digest[1 + i] % 10] for i in range(10))
            chk = compute_verhoeff_check_digit(first + rest10)
            raw12 = first + rest10 + chk
            if " " in original:
                return f"{raw12[:4]} {raw12[4:8]} {raw12[8:]}"
            if "-" in original:
                return f"{raw12[:4]}-{raw12[4:8]}-{raw12[8:]}"
            return raw12

        if entity_type == "EU_IBAN":
            clean = re.sub(r"\s+", "", original).upper()
            country = clean[:2]
            bban_len = len(clean) - 4
            bban = "".join(digits[digest[i % len(digest)] % 10] for i in range(bban_len))
            chk = compute_iban_check_digits(country, bban)
            syn = f"{country}{chk}{bban}"
            if " " in original:
                return " ".join(syn[i : i + 4] for i in range(0, len(syn), 4))
            return syn

        if entity_type == "US_SSN":
            area = 100 + (int.from_bytes(digest[0:2], "big") % 560)
            if area == 666:
                area = 665
            grp = 10 + (digest[2] % 89)
            ser = 1000 + (int.from_bytes(digest[3:5], "big") % 8999)
            return f"{area:03d}-{grp:02d}-{ser:04d}"

        if entity_type == "US_EIN":
            prefixes = sorted(_VALID_EIN_PREFIXES)
            pref = prefixes[digest[0] % len(prefixes)]
            tail = "".join(digits[digest[1 + i] % 10] for i in range(7))
            return f"{pref}-{tail}"

        if entity_type == "EMAIL":
            tag = digest[:4].hex()
            return f"user-{tag}@example.invalid"

        if entity_type == "PHONE":
            tail9 = "".join(digits[digest[i] % 10] for i in range(9))
            if original.startswith("+91"):
                return f"+91-9{tail9}"
            return f"+49-30-{tail9[:7]}"

        return f"<{entity_type}>"

    def redact(self, text: str, mode: str = "pseudonymise") -> RedactionResult:
        """Detect and replace all verified PII spans without overlapping replacements."""
        if mode not in ("mask", "pseudonymise"):
            raise ValueError(f"mode must be 'mask' or 'pseudonymise', got {mode!r}")

        raw_spans: List[Tuple[int, int, str, str]] = []
        for entity_type, pattern in _PATTERNS:
            for m in pattern.finditer(text):
                val = m.group(0)
                if self._is_valid_match(entity_type, val):
                    raw_spans.append((m.start(), m.end(), entity_type, val))

        # Sort by start offset ascending, then span length descending (so GSTIN wins over embedded PAN)
        raw_spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))

        accepted: List[Tuple[int, int, str, str]] = []
        cursor = 0
        for start, end, etype, val in raw_spans:
            if start >= cursor:
                accepted.append((start, end, etype, val))
                cursor = end

        mask_registry: Dict[Tuple[str, str], str] = {}
        type_counters: Dict[str, int] = {}
        counts_by_type: Dict[str, int] = {}
        matches: List[PIIMatch] = []
        parts: List[str] = []
        pos = 0

        for start, end, etype, val in accepted:
            parts.append(text[pos:start])
            canon = re.sub(r"[\s-]", "", val).upper() if etype != "EMAIL" else val.lower()
            if mode == "mask":
                key = (etype, canon)
                if key not in mask_registry:
                    type_counters[etype] = type_counters.get(etype, 0) + 1
                    mask_registry[key] = f"<{etype}_{type_counters[etype]}>"
                rep = mask_registry[key]
            else:
                rep = self._synthetic_replacement(etype, val)

            parts.append(rep)
            pos = end
            counts_by_type[etype] = counts_by_type.get(etype, 0) + 1
            matches.append(PIIMatch(etype, start, end, val, rep))

        parts.append(text[pos:])
        return RedactionResult(
            redacted_text="".join(parts),
            matches=tuple(matches),
            counts_by_type=counts_by_type,
            mode=mode,
        )


def residual_pii_upper_bound(
    inspected_records: int, leaks_found: int, confidence: float = 0.95
) -> float:
    """Compute one-sided upper confidence bound on residual PII leakage rate.

    For leaks_found == 0, uses the exact Clopper-Pearson upper bound:
        p_upper = 1 - (1 - confidence)**(1 / inspected_records)
    For leaks_found > 0, uses the Wilson score upper bound at normal quantile z.
    """
    if inspected_records <= 0:
        raise ValueError("inspected_records must be positive")
    if leaks_found < 0 or leaks_found > inspected_records:
        raise ValueError("leaks_found must be between 0 and inspected_records")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    alpha = 1.0 - confidence
    if leaks_found == 0:
        return 1.0 - (alpha ** (1.0 / inspected_records))

    # One-sided normal quantile z for common confidence levels via Acklam/erfcinv approximation
    z_table = {0.90: 1.281551565545, 0.95: 1.644853626951, 0.99: 2.326347874041}
    z = z_table.get(round(confidence, 2))
    if z is None:
        # Rational approximation for one-sided z = Phi^{-1}(confidence)
        # using binary search over math.erf for exactness with zero dependencies
        lo, hi = 0.0, 6.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < confidence:
                lo = mid
            else:
                hi = mid
        z = 0.5 * (lo + hi)

    n = float(inspected_records)
    phat = leaks_found / n
    denom = 1.0 + (z * z) / n
    centre = phat + (z * z) / (2.0 * n)
    margin = z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return min(1.0, (centre + margin) / denom)


def required_audit_sample_size(max_leak_rate: float, confidence: float = 0.95) -> int:
    """Minimum zero-leak manual audit sample size N so Clopper-Pearson upper bound <= max_leak_rate."""
    if not (0.0 < max_leak_rate < 1.0):
        raise ValueError("max_leak_rate must lie strictly in (0, 1)")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    alpha = 1.0 - confidence
    return math.ceil(math.log(alpha) / math.log(1.0 - max_leak_rate))
