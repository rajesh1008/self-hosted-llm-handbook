"""Reversible per-request pseudonymisation vault and quasi-identifier risk scorer.

Distinguishes irreversible redaction from ephemeral token-level pseudonymisation
with collision defence, response re-hydration integrity checking, secure memory
zeroisation, and information-theoretic residual re-identification risk scoring.
"""

from __future__ import annotations

import math
import re
import secrets
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.egress.classifier import EntityFinding


class TransformMode(str, Enum):
    """Supported payload sanitisation modes before external egress."""

    NONE = "NONE"
    REDACT = "REDACT"
    PSEUDONYMISE = "PSEUDONYMISE"


# Matches placeholders of the shape [TYPE_001] or [TYPE_001_ab12]
_PLACEHOLDER_PATTERN = re.compile(r"\[([A-Z_]+_\d{3}(?:_[0-9a-f]{4})?)\]")


@dataclass(frozen=True)
class TransformReport:
    """Metrics from redaction or reversible pseudonymisation."""

    mode: TransformMode
    transformed_text: str
    entities_masked: int
    unique_entities_mapped: int
    escaped_preexisting_placeholders: int
    original_bytes: int
    transformed_bytes: int
    byte_delta: int
    vault_id: Optional[str]


@dataclass(frozen=True)
class RehydrationReport:
    """Integrity report when re-hydrating a model response from an ephemeral vault."""

    rehydrated_text: str
    placeholders_restored: int
    unknown_placeholders: Tuple[str, ...]
    integrity_rate: float


@dataclass(frozen=True)
class QuasiIdentifierFeature:
    """Residual quasi-identifier surviving after direct-identifier substitution."""

    name: str
    category: str
    self_information_bits: float
    description: str


@dataclass(frozen=True)
class QuasiIdentifierRisk:
    """Information-theoretic re-identification risk after pseudonymisation."""

    population_size: int
    population_entropy_bits: float
    raw_qi_bits: float
    correlation_discount: float
    effective_qi_bits: float
    k_eff: float
    reid_probability: float
    features_detected: Tuple[QuasiIdentifierFeature, ...]
    exceeds_threshold: bool
    threshold: float


class EphemeralPseudonymVault:
    """Per-request in-memory reversible pseudonymisation vault.

    Key security invariants:
    1. Scoped strictly to one request via a random 128-bit ``vault_id`` and
       4-hex-char per-request salt tag embedded in placeholders to block
       injected placeholder spoofing.
    2. Canonical coreference preservation: identical raw values of the same
       entity type receive the same placeholder within one request, and NEVER
       across distinct requests.
    3. Zeroisable in memory via ``destroy()`` immediately after re-hydration
       or on TTL expiry.
    """

    def __init__(self, ttl_seconds: float = 120.0) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.vault_id: str = secrets.token_hex(16)
        self._tag: str = secrets.token_hex(2)  # 4 hex chars per request
        self._created_monotonic: float = time.monotonic()
        self.ttl_seconds: float = ttl_seconds
        self._destroyed: bool = False

        # (entity_type, canonical_value) -> placeholder string
        self._forward: Dict[Tuple[str, str], str] = {}
        # placeholder string -> mutable bytearray of raw UTF-8 value (for zeroisation)
        self._reverse: Dict[str, bytearray] = {}
        self._type_counters: Dict[str, int] = {}

    @property
    def is_active(self) -> bool:
        if self._destroyed:
            return False
        return (time.monotonic() - self._created_monotonic) <= self.ttl_seconds

    def _require_active(self) -> None:
        if self._destroyed:
            raise RuntimeError("Vault has already been destroyed and zeroised")
        if (time.monotonic() - self._created_monotonic) > self.ttl_seconds:
            self.destroy()
            raise RuntimeError("Vault TTL expired and entries were zeroised")

    def _allocate_placeholder(self, entity_type: str, value: str) -> str:
        key = (entity_type, value)
        if key in self._forward:
            return self._forward[key]
        idx = self._type_counters.get(entity_type, 0) + 1
        self._type_counters[entity_type] = idx
        placeholder = f"[{entity_type}_{idx:03d}_{self._tag}]"
        self._forward[key] = placeholder
        self._reverse[placeholder] = bytearray(value.encode("utf-8"))
        return placeholder

    def pseudonymise(
        self,
        text: str,
        findings: Sequence[EntityFinding],
    ) -> TransformReport:
        """Replace direct identifiers with consistent per-request placeholders."""
        self._require_active()
        original_bytes = len(text.encode("utf-8"))

        # Check for literal placeholder-like strings outside entity spans that
        # could collide with or spoof re-hydration.
        escaped_count = 0
        ordered = sorted(findings, key=lambda f: f.start)

        out_parts: List[str] = []
        cursor = 0
        for finding in ordered:
            prefix_chunk = text[cursor : finding.start]
            sanitised_chunk, n_esc = self._escape_collisions(prefix_chunk)
            escaped_count += n_esc
            out_parts.append(sanitised_chunk)

            placeholder = self._allocate_placeholder(
                finding.entity_type, finding.value
            )
            out_parts.append(placeholder)
            cursor = finding.end

        tail_chunk = text[cursor:]
        sanitised_tail, n_esc = self._escape_collisions(tail_chunk)
        escaped_count += n_esc
        out_parts.append(sanitised_tail)

        transformed = "".join(out_parts)
        transformed_bytes = len(transformed.encode("utf-8"))

        return TransformReport(
            mode=TransformMode.PSEUDONYMISE,
            transformed_text=transformed,
            entities_masked=len(ordered),
            unique_entities_mapped=len(self._reverse),
            escaped_preexisting_placeholders=escaped_count,
            original_bytes=original_bytes,
            transformed_bytes=transformed_bytes,
            byte_delta=transformed_bytes - original_bytes,
            vault_id=self.vault_id,
        )

    def _escape_collisions(self, chunk: str) -> Tuple[str, int]:
        """Neutralise any literal strings matching this vault's tag pattern."""
        tag_pat = re.compile(rf"\[([A-Z_]+_\d{{3}}_{self._tag})\]")
        count = 0

        def _repl(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return f"[LITERAL_{m.group(1)}]"

        return tag_pat.sub(_repl, chunk), count

    def rehydrate(self, response_text: str) -> RehydrationReport:
        """Restore original identifiers in a model response and audit integrity."""
        self._require_active()
        restored = 0
        unknown: List[str] = []

        def _replace(m: re.Match[str]) -> str:
            nonlocal restored
            token = m.group(0)
            raw_buf = self._reverse.get(token)
            if raw_buf is not None:
                restored += 1
                return raw_buf.decode("utf-8")
            # Track placeholder-shaped tokens that carry this vault's tag or
            # generic entity placeholder syntax but are not in the vault.
            unknown.append(token)
            return token

        rehydrated = _PLACEHOLDER_PATTERN.sub(_replace, response_text)
        total_seen = restored + len(unknown)
        integrity = 1.0 if total_seen == 0 else restored / total_seen

        return RehydrationReport(
            rehydrated_text=rehydrated,
            placeholders_restored=restored,
            unknown_placeholders=tuple(unknown),
            integrity_rate=round(integrity, 6),
        )

    def destroy(self) -> None:
        """Overwrite mutable secret buffers with zeroes and invalidate vault."""
        for buf in self._reverse.values():
            for i in range(len(buf)):
                buf[i] = 0
        self._reverse.clear()
        self._forward.clear()
        self._type_counters.clear()
        self._destroyed = True


def redact_irreversibly(
    text: str,
    findings: Sequence[EntityFinding],
) -> TransformReport:
    """Replace each finding with a flat, non-indexed irreversible marker."""
    original_bytes = len(text.encode("utf-8"))
    ordered = sorted(findings, key=lambda f: f.start)
    parts: List[str] = []
    cursor = 0
    for f in ordered:
        parts.append(text[cursor : f.start])
        parts.append(f"[REDACTED_{f.entity_type}]")
        cursor = f.end
    parts.append(text[cursor:])
    transformed = "".join(parts)
    transformed_bytes = len(transformed.encode("utf-8"))
    return TransformReport(
        mode=TransformMode.REDACT,
        transformed_text=transformed,
        entities_masked=len(ordered),
        unique_entities_mapped=0,
        escaped_preexisting_placeholders=0,
        original_bytes=original_bytes,
        transformed_bytes=transformed_bytes,
        byte_delta=transformed_bytes - original_bytes,
        vault_id=None,
    )


# Deterministic residual quasi-identifier extractors (operating on text AFTER
# direct identifiers have been masked).
_RE_EXACT_CURRENCY = re.compile(
    r"\b(?:EUR|USD|INR|GBP|CHF)\s?\d{1,3}(?:,\d{3})+(?:\.\d{2})?\b"
    r"|\b(?:EUR|USD|INR)\s?\d+(?:\.\d{2})?\s?(?:million|crore|lakh)\b",
    re.IGNORECASE,
)
_RE_EXACT_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
_RE_POSTCODE_CITY = re.compile(
    r"\b(?:Leipzig|Munich|Frankfurt|Stuttgart|Pune|Bengaluru|Coimbatore|Zurich|Hamburg)\s+\d{4,6}\b"
    r"|\b\d{5}\s+(?:Leipzig|Berlin|Munich|Frankfurt|Hamburg)\b",
    re.IGNORECASE,
)
_RE_UNIQUE_REF = re.compile(
    r"\b(?:Patent|Case|Docket|Deal|Merger|Order|Claim|Registry)\s*(?:No\.?|ID|#)\s*[A-Z0-9/-]{5,}\b",
    re.IGNORECASE,
)
_RE_RARE_CLINICAL = re.compile(
    r"\b(?:HbA1c\s+\d+\.\d+%|eGFR\s+\d+|stage\s+(?:III|IV)[AB]?|leuka?emia|glioblastoma|cardiomyopathy|transplantation)\b",
    re.IGNORECASE,
)
_RE_EXEC_ROLE_NARROW = re.compile(
    r"\b(?:Chief Executive Officer|Managing Director|Vorstandsvorsitzender|General Counsel|Chief Financial Officer)\s+(?:of|at)\b",
    re.IGNORECASE,
)


def extract_quasi_identifiers(masked_text: str) -> Tuple[QuasiIdentifierFeature, ...]:
    """Deterministically detect surviving quasi-identifiers in masked text."""
    features: List[QuasiIdentifierFeature] = []

    currencies = _RE_EXACT_CURRENCY.findall(masked_text)
    if currencies:
        # First exact amount carries ~7.5 bits; additional distinct amounts add diminishing bits
        unique_c = len(set(currencies))
        bits = 7.5 + 2.5 * min(unique_c - 1, 3)
        features.append(
            QuasiIdentifierFeature(
                name="exact_monetary_amounts",
                category="financial_qi",
                self_information_bits=round(bits, 3),
                description=f"{unique_c} exact currency amount(s) survive masking",
            )
        )

    dates = _RE_EXACT_DATE.findall(masked_text)
    if dates:
        unique_d = len(set(dates))
        # Exact calendar date over ~30-year span ~ log2(10950) ~= 13.4 bits,
        # conservatively priced at 6.5 bits for B2B event dates, +3.0 per extra date
        bits = 6.5 + 3.0 * min(unique_d - 1, 3)
        features.append(
            QuasiIdentifierFeature(
                name="exact_dates",
                category="temporal_qi",
                self_information_bits=round(bits, 3),
                description=f"{unique_d} exact calendar date(s) survive masking",
            )
        )

    geos = _RE_POSTCODE_CITY.findall(masked_text)
    if geos:
        unique_g = len(set(geos))
        bits = 8.0 + 2.0 * min(unique_g - 1, 2)
        features.append(
            QuasiIdentifierFeature(
                name="postcode_city_pair",
                category="geographic_qi",
                self_information_bits=round(bits, 3),
                description=f"{unique_g} city/postcode location(s) survive masking",
            )
        )

    refs = _RE_UNIQUE_REF.findall(masked_text)
    if refs:
        unique_r = len(set(refs))
        bits = 11.0 + 3.0 * min(unique_r - 1, 2)
        features.append(
            QuasiIdentifierFeature(
                name="unique_reference_ids",
                category="registry_qi",
                self_information_bits=round(bits, 3),
                description=f"{unique_r} unique docket/patent/deal reference(s)",
            )
        )

    clinical = _RE_RARE_CLINICAL.findall(masked_text)
    if clinical:
        unique_cl = len(set(c.lower() for c in clinical))
        bits = 6.0 + 3.5 * min(unique_cl - 1, 3)
        features.append(
            QuasiIdentifierFeature(
                name="rare_clinical_attributes",
                category="clinical_qi",
                self_information_bits=round(bits, 3),
                description=f"{unique_cl} rare clinical/lab marker(s) survive masking",
            )
        )

    roles = _RE_EXEC_ROLE_NARROW.findall(masked_text)
    if roles:
        features.append(
            QuasiIdentifierFeature(
                name="narrow_executive_role",
                category="organisational_qi",
                self_information_bits=4.0,
                description="Narrow singular executive title present",
            )
        )

    return tuple(features)


def score_quasi_identifier_risk(
    masked_text: str,
    *,
    population_size: int = 1_000_000,
    correlation_discount: float = 0.15,
    max_reid_threshold: float = 0.05,
    extra_features: Sequence[QuasiIdentifierFeature] = (),
) -> QuasiIdentifierRisk:
    """Estimate prosecutor re-identification probability from surviving QIs.

    Formula:
        H_pop   = log2(N_pop)
        I_raw   = sum_i I(q_i)
        I_eff   = I_raw * (1 - rho)
        k_eff   = max(1.0, N_pop * 2^(-I_eff))
        P_reid  = 1.0 / k_eff = min(1.0, 2^(I_eff) / N_pop)
    """
    if population_size < 1:
        raise ValueError("population_size must be >= 1")
    if not (0.0 <= correlation_discount < 1.0):
        raise ValueError("correlation_discount must lie in [0, 1)")
    if not (0.0 < max_reid_threshold <= 1.0):
        raise ValueError("max_reid_threshold must lie in (0, 1]")

    detected = list(extract_quasi_identifiers(masked_text))
    detected.extend(extra_features)

    pop_bits = math.log2(population_size)
    raw_bits = sum(f.self_information_bits for f in detected)
    eff_bits = raw_bits * (1.0 - correlation_discount)
    k_eff = max(1.0, population_size * math.pow(2.0, -eff_bits))
    reid_prob = min(1.0, 1.0 / k_eff)

    return QuasiIdentifierRisk(
        population_size=population_size,
        population_entropy_bits=round(pop_bits, 4),
        raw_qi_bits=round(raw_bits, 4),
        correlation_discount=correlation_discount,
        effective_qi_bits=round(eff_bits, 4),
        k_eff=round(k_eff, 4),
        reid_probability=round(reid_prob, 6),
        features_detected=tuple(detected),
        exceeds_threshold=reid_prob > max_reid_threshold,
        threshold=max_reid_threshold,
    )
