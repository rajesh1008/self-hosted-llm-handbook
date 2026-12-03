"""Machine-readable internal model catalogue, deprecation-policy validator,
and interactive playground cost/latency feedback engine.

All fictional case data (Saffron Ledger Services, Nilgiri Labs, Aldermoor
Health Data GmbH) is explicitly synthetic and deterministic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*:v[0-9]+$")


class LifecycleState(str, Enum):
    """Lifecycle stage of a published catalogue entry."""

    PREVIEW = "preview"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    SUNSET = "sunset"
    RETIRED = "retired"


class DataClassification(str, Enum):
    """Maximum data-sensitivity tier cleared for a model route."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL_IN = "confidential_in"
    RESTRICTED_EU = "restricted_eu"
    AIR_GAPPED_PHI = "air_gapped_phi"


CLEARANCE_RANK: Dict[DataClassification, int] = {
    DataClassification.PUBLIC: 0,
    DataClassification.INTERNAL: 1,
    DataClassification.CONFIDENTIAL_IN: 2,
    DataClassification.RESTRICTED_EU: 3,
    DataClassification.AIR_GAPPED_PHI: 4,
}


@dataclass(frozen=True)
class ModelSLO:
    """Published latency and availability commitments for a catalogue route.

    Units:
        ttft_p50_ms, ttft_p95_ms: milliseconds for a reference 2,000-token uncached prompt.
        tpot_p50_ms, tpot_p95_ms: milliseconds per generated output token.
        availability_pct: monthly target availability percentage in (0, 100].
        reference_prefill_tokens: prompt length at which reference TTFT is defined.
    """

    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    availability_pct: float
    reference_prefill_tokens: int = 2_000


@dataclass(frozen=True)
class TokenPricing:
    """Internal chargeback or external pass-through rates in USD per 1,000,000 tokens."""

    input_per_mtok_usd: float
    cached_input_per_mtok_usd: float
    output_per_mtok_usd: float


@dataclass(frozen=True)
class ModelCapabilities:
    """Declared protocol and modality capabilities verified against the golden suite."""

    chat: bool = True
    tool_calling: bool = False
    structured_json: bool = False
    vision: bool = False
    reasoning: bool = False
    embeddings: bool = False
    streaming_usage: bool = True


@dataclass(frozen=True)
class CatalogueEntry:
    """Contract record for a single discoverable model route in the internal catalogue."""

    model_id: str
    logical_alias: str
    display_name: str
    provider_runtime: str
    egress_zone: str
    weights_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    licence_spdx: str
    is_osi_approved: bool
    context_window_tokens: int
    max_output_tokens: int
    slo: ModelSLO
    pricing: TokenPricing
    capabilities: ModelCapabilities
    max_clearance: DataClassification
    client_facing_allowed: bool
    lifecycle: LifecycleState
    released_date: date
    owner_team: str
    golden_set_pass_rate: float
    deprecated_date: Optional[date] = None
    sunset_date: Optional[date] = None
    replacement_alias: Optional[str] = None
    high_impact_tier: bool = False
    playground_enabled: bool = True
    local_parity_alias: Optional[str] = None
    notes: str = ""

    def to_contract_dict(self) -> Dict[str, object]:
        """Serialise to a JSON-friendly machine-readable catalogue contract."""
        raw = asdict(self)
        raw["max_clearance"] = self.max_clearance.value
        raw["lifecycle"] = self.lifecycle.value
        raw["released_date"] = self.released_date.isoformat()
        raw["deprecated_date"] = (
            self.deprecated_date.isoformat() if self.deprecated_date else None
        )
        raw["sunset_date"] = self.sunset_date.isoformat() if self.sunset_date else None
        return raw


@dataclass(frozen=True)
class CataloguePolicy:
    """Governance constraints enforced by the catalogue CI gate."""

    min_deprecation_notice_days: int = 60
    high_impact_notice_days: int = 90
    sunset_warning_horizon_days: int = 14
    require_osi_for_client_facing: bool = True
    require_osi_strict_everywhere: bool = False
    require_pinned_digests: bool = True
    require_versioned_aliases: bool = True
    max_slo_ttft_p95_ms: float = 6_000.0
    min_golden_pass_rate: float = 0.90
    allowed_egress_zones: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation diagnostic emitted by `validate_catalogue`."""

    severity: str  # "ERROR" or "WARNING"
    code: str
    model_id: str
    message: str


@dataclass(frozen=True)
class CatalogueValidationReport:
    """Structured result from validating a full internal model catalogue."""

    as_of_date: date
    total_entries: int
    active_count: int
    deprecated_count: int
    sunset_count: int
    issues: Tuple[ValidationIssue, ...]

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "WARNING")

    @property
    def passed(self) -> bool:
        return self.error_count == 0


@dataclass(frozen=True)
class PlaygroundFeedback:
    """Real-time cost, context occupancy, and latency feedback for a playground prompt."""

    logical_alias: str
    system_tokens: int
    user_tokens: int
    expected_output_tokens: int
    uncached_input_tokens: int
    cached_input_tokens: int
    total_tokens_reserved: int
    context_window_tokens: int
    context_occupancy_pct: float
    context_overflow: bool
    output_limit_overflow: bool
    cost_per_request_usd: float
    cost_per_request_inr: float
    cost_per_10k_calls_usd: float
    estimated_ttft_ms: float
    estimated_decode_ms: float
    estimated_total_latency_ms: float
    meets_ttft_p95_slo: bool
    suggested_cheaper_alias: Optional[str]
    potential_savings_pct: float
    advisories: Tuple[str, ...] = field(default_factory=tuple)


def _is_valid_sha256(value: str) -> bool:
    return bool(SHA256_RE.match(value))


def validate_catalogue(
    entries: Sequence[CatalogueEntry],
    policy: Optional[CataloguePolicy] = None,
    as_of_date: date = date(2027, 3, 15),
) -> CatalogueValidationReport:
    """Validate an internal model catalogue against governance and deprecation rules."""
    pol = policy or CataloguePolicy()
    issues: List[ValidationIssue] = []

    seen_ids: Dict[str, int] = {}
    alias_map: Dict[str, CatalogueEntry] = {}

    for entry in entries:
        if entry.model_id in seen_ids:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "DUPLICATE_MODEL_ID",
                    entry.model_id,
                    f"Duplicate model_id '{entry.model_id}' in catalogue.",
                )
            )
        seen_ids[entry.model_id] = seen_ids.get(entry.model_id, 0) + 1

        if entry.logical_alias in alias_map:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "DUPLICATE_ALIAS",
                    entry.model_id,
                    f"Logical alias '{entry.logical_alias}' collides with '{alias_map[entry.logical_alias].model_id}'.",
                )
            )
        alias_map[entry.logical_alias] = entry

    for entry in entries:
        # 1. Alias naming discipline (no mutable :latest aliases)
        if pol.require_versioned_aliases and not ALIAS_RE.match(entry.logical_alias):
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "UNVERSIONED_ALIAS",
                    entry.model_id,
                    f"Alias '{entry.logical_alias}' must match '<namespace>/<name>:v<int>' (no mutable tags).",
                )
            )

        # 2. Cryptographic pinning checks
        if pol.require_pinned_digests:
            for field_name, digest in (
                ("weights_sha256", entry.weights_sha256),
                ("tokenizer_sha256", entry.tokenizer_sha256),
                ("template_sha256", entry.template_sha256),
            ):
                if not _is_valid_sha256(digest):
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "UNPINNED_DIGEST",
                            entry.model_id,
                            f"Field '{field_name}' is not a pinned 64-hex SHA-256 digest (got '{digest}').",
                        )
                    )

        # 3. Context window and output ceiling checks
        if entry.context_window_tokens <= 0 or entry.max_output_tokens <= 0:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "INVALID_CONTEXT_WINDOW",
                    entry.model_id,
                    "Context window and max_output_tokens must be strictly positive.",
                )
            )
        elif entry.max_output_tokens >= entry.context_window_tokens:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "OUTPUT_EXCEEDS_CONTEXT",
                    entry.model_id,
                    f"max_output_tokens ({entry.max_output_tokens}) must be strictly less than context_window_tokens ({entry.context_window_tokens}).",
                )
            )

        # 4. SLO monotonicity and bounds
        slo = entry.slo
        if slo.ttft_p50_ms <= 0 or slo.ttft_p95_ms < slo.ttft_p50_ms:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "INVALID_TTFT_SLO",
                    entry.model_id,
                    f"TTFT SLO invalid: p50={slo.ttft_p50_ms} ms, p95={slo.ttft_p95_ms} ms.",
                )
            )
        if slo.tpot_p50_ms <= 0 or slo.tpot_p95_ms < slo.tpot_p50_ms:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "INVALID_TPOT_SLO",
                    entry.model_id,
                    f"TPOT SLO invalid: p50={slo.tpot_p50_ms} ms, p95={slo.tpot_p95_ms} ms.",
                )
            )
        if not (0.0 < slo.availability_pct <= 100.0):
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "INVALID_AVAILABILITY_SLO",
                    entry.model_id,
                    f"Availability SLO must lie in (0, 100], got {slo.availability_pct}.",
                )
            )
        if slo.ttft_p95_ms > pol.max_slo_ttft_p95_ms and entry.lifecycle == LifecycleState.ACTIVE:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    "HIGH_TTFT_SLO",
                    entry.model_id,
                    f"Active route p95 TTFT ({slo.ttft_p95_ms:.0f} ms) exceeds interactive guideline ({pol.max_slo_ttft_p95_ms:.0f} ms).",
                )
            )

        # 5. Pricing invariants
        pr = entry.pricing
        if (
            pr.input_per_mtok_usd < 0
            or pr.cached_input_per_mtok_usd < 0
            or pr.output_per_mtok_usd < 0
        ):
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "NEGATIVE_PRICING",
                    entry.model_id,
                    "Token pricing cannot be negative.",
                )
            )
        if pr.cached_input_per_mtok_usd > pr.input_per_mtok_usd:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "CACHED_PRICE_EXCEEDS_UNCACHED",
                    entry.model_id,
                    f"Cached input price ({pr.cached_input_per_mtok_usd}) exceeds uncached input price ({pr.input_per_mtok_usd}).",
                )
            )

        # 6. Licence, egress zone, and golden-set clearance
        if pol.require_osi_strict_everywhere and not entry.is_osi_approved:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "OSI_LICENCE_REQUIRED",
                    entry.model_id,
                    f"Strict OSI policy rejects licence '{entry.licence_spdx}'.",
                )
            )
        elif pol.require_osi_for_client_facing and entry.client_facing_allowed and not entry.is_osi_approved:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "CLIENT_FACING_NON_OSI",
                    entry.model_id,
                    f"Client-facing route cannot use non-OSI licence '{entry.licence_spdx}' without counsel override.",
                )
            )

        if pol.allowed_egress_zones is not None and entry.egress_zone not in pol.allowed_egress_zones:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "DISALLOWED_EGRESS_ZONE",
                    entry.model_id,
                    f"Egress zone '{entry.egress_zone}' is forbidden by catalogue policy.",
                )
            )

        if entry.lifecycle == LifecycleState.ACTIVE and entry.golden_set_pass_rate < pol.min_golden_pass_rate:
            issues.append(
                ValidationIssue(
                    "ERROR",
                    "GOLDEN_SET_BELOW_THRESHOLD",
                    entry.model_id,
                    f"Golden-set pass rate {entry.golden_set_pass_rate:.3f} below threshold {pol.min_golden_pass_rate:.3f}.",
                )
            )

        # 7. Lifecycle & deprecation notice policy
        if entry.lifecycle in (LifecycleState.DEPRECATED, LifecycleState.SUNSET):
            required_days = (
                pol.high_impact_notice_days
                if entry.high_impact_tier
                else pol.min_deprecation_notice_days
            )
            if entry.deprecated_date is None or entry.sunset_date is None:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "MISSING_DEPRECATION_DATES",
                        entry.model_id,
                        "Deprecated or sunset entries must declare both deprecated_date and sunset_date.",
                    )
                )
            else:
                window_days = (entry.sunset_date - entry.deprecated_date).days
                if window_days < required_days:
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "INSUFFICIENT_NOTICE_WINDOW",
                            entry.model_id,
                            f"Notice window is {window_days} days, below required {required_days} days.",
                        )
                    )
                days_left = (entry.sunset_date - as_of_date).days
                if days_left < 0 and entry.lifecycle == LifecycleState.DEPRECATED:
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "PAST_SUNSET_STILL_DEPRECATED",
                            entry.model_id,
                            f"Sunset date {entry.sunset_date.isoformat()} passed {-days_left} days ago; transition to SUNSET or RETIRED.",
                        )
                    )
                elif 0 <= days_left <= pol.sunset_warning_horizon_days:
                    issues.append(
                        ValidationIssue(
                            "WARNING",
                            "IMMINENT_SUNSET",
                            entry.model_id,
                            f"Alias '{entry.logical_alias}' reaches sunset in {days_left} days ({entry.sunset_date.isoformat()}).",
                        )
                    )

            if not entry.replacement_alias:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "MISSING_REPLACEMENT_ALIAS",
                        entry.model_id,
                        "Deprecated or sunset entries must declare an active replacement_alias.",
                    )
                )
            else:
                target = alias_map.get(entry.replacement_alias)
                if target is None or target.lifecycle != LifecycleState.ACTIVE:
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "INVALID_REPLACEMENT_ALIAS",
                            entry.model_id,
                            f"Replacement alias '{entry.replacement_alias}' must exist in catalogue with lifecycle=ACTIVE.",
                        )
                    )

        if entry.lifecycle == LifecycleState.ACTIVE and entry.sunset_date is not None:
            issues.append(
                ValidationIssue(
                    "WARNING",
                    "ACTIVE_WITH_SUNSET_DATE",
                    entry.model_id,
                    "Active route has a sunset_date set; mark as DEPRECATED if retirement is scheduled.",
                )
            )

    active_count = sum(1 for e in entries if e.lifecycle == LifecycleState.ACTIVE)
    deprecated_count = sum(1 for e in entries if e.lifecycle == LifecycleState.DEPRECATED)
    sunset_count = sum(1 for e in entries if e.lifecycle == LifecycleState.SUNSET)

    return CatalogueValidationReport(
        as_of_date=as_of_date,
        total_entries=len(entries),
        active_count=active_count,
        deprecated_count=deprecated_count,
        sunset_count=sunset_count,
        issues=tuple(issues),
    )


def evaluate_playground_prompt(
    entry: CatalogueEntry,
    system_tokens: int,
    user_tokens: int,
    expected_output_tokens: int,
    cached_prefix_fraction: float = 0.0,
    concurrency_factor: float = 1.0,
    inr_per_usd: float = 90.0,
    catalogue_peers: Optional[Iterable[CatalogueEntry]] = None,
) -> PlaygroundFeedback:
    """Compute real-time cost, occupancy, latency, and cheaper-route feedback for a prompt.

    Prefill TTFT model (analytical lower-bound scaling from reference SLO):
        TTFT_est = TTFT_p50_ref * (0.15 + 0.85 * (uncached_input / ref_prefill_tokens)) * concurrency_factor
    Decode time:
        T_decode = expected_output_tokens * TPOT_p50_ms * (1 + 0.15 * (concurrency_factor - 1))
    """
    if system_tokens < 0 or user_tokens < 0 or expected_output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    if not (0.0 <= cached_prefix_fraction <= 1.0):
        raise ValueError("cached_prefix_fraction must lie in [0.0, 1.0].")
    if concurrency_factor < 1.0:
        raise ValueError("concurrency_factor must be >= 1.0.")

    total_input = system_tokens + user_tokens
    cached_input = int(round(system_tokens * cached_prefix_fraction))
    uncached_input = total_input - cached_input
    total_reserved = total_input + expected_output_tokens

    occupancy_pct = (total_reserved / entry.context_window_tokens) * 100.0
    context_overflow = total_reserved > entry.context_window_tokens
    output_overflow = expected_output_tokens > entry.max_output_tokens

    pr = entry.pricing
    cost_usd = (
        (uncached_input / 1_000_000.0) * pr.input_per_mtok_usd
        + (cached_input / 1_000_000.0) * pr.cached_input_per_mtok_usd
        + (expected_output_tokens / 1_000_000.0) * pr.output_per_mtok_usd
    )
    cost_inr = cost_usd * inr_per_usd
    cost_10k_usd = cost_usd * 10_000.0

    # Analytical TTFT and decode estimates
    prefill_ratio = uncached_input / max(1, entry.slo.reference_prefill_tokens)
    est_ttft_ms = entry.slo.ttft_p50_ms * (0.15 + 0.85 * prefill_ratio) * concurrency_factor
    decode_contention = 1.0 + 0.15 * (concurrency_factor - 1.0)
    est_decode_ms = expected_output_tokens * entry.slo.tpot_p50_ms * decode_contention
    est_total_ms = est_ttft_ms + est_decode_ms
    meets_ttft = est_ttft_ms <= entry.slo.ttft_p95_ms

    advisories: List[str] = []
    if context_overflow:
        advisories.append(
            f"Prompt + output ({total_reserved} tokens) exceeds context window ({entry.context_window_tokens})."
        )
    if output_overflow:
        advisories.append(
            f"Expected output ({expected_output_tokens}) exceeds route max_output_tokens ({entry.max_output_tokens})."
        )
    if entry.lifecycle == LifecycleState.DEPRECATED:
        advisories.append(
            f"Alias '{entry.logical_alias}' is DEPRECATED (sunset {entry.sunset_date}); migrate to '{entry.replacement_alias}'."
        )
    if cached_prefix_fraction == 0.0 and system_tokens >= 2_000:
        advisories.append(
            "Large system prompt (>=2,000 tokens) has 0% prefix caching; remove dynamic timestamps from prompt start."
        )
    if not meets_ttft:
        advisories.append(
            f"Estimated TTFT ({est_ttft_ms:.0f} ms) breaches p95 SLO ({entry.slo.ttft_p95_ms:.0f} ms)."
        )

    cheaper_alias: Optional[str] = None
    best_savings_pct = 0.0
    if catalogue_peers is not None and cost_usd > 0:
        for peer in catalogue_peers:
            if peer.logical_alias == entry.logical_alias:
                continue
            if peer.lifecycle != LifecycleState.ACTIVE:
                continue
            if CLEARANCE_RANK[peer.max_clearance] < CLEARANCE_RANK[entry.max_clearance]:
                continue
            if total_reserved > peer.context_window_tokens or expected_output_tokens > peer.max_output_tokens:
                continue
            if entry.capabilities.vision and not peer.capabilities.vision:
                continue
            if entry.capabilities.structured_json and not peer.capabilities.structured_json:
                continue
            peer_cost = (
                (uncached_input / 1_000_000.0) * peer.pricing.input_per_mtok_usd
                + (cached_input / 1_000_000.0) * peer.pricing.cached_input_per_mtok_usd
                + (expected_output_tokens / 1_000_000.0) * peer.pricing.output_per_mtok_usd
            )
            if peer_cost < cost_usd:
                savings = ((cost_usd - peer_cost) / cost_usd) * 100.0
                if savings > best_savings_pct:
                    best_savings_pct = savings
                    cheaper_alias = peer.logical_alias

    return PlaygroundFeedback(
        logical_alias=entry.logical_alias,
        system_tokens=system_tokens,
        user_tokens=user_tokens,
        expected_output_tokens=expected_output_tokens,
        uncached_input_tokens=uncached_input,
        cached_input_tokens=cached_input,
        total_tokens_reserved=total_reserved,
        context_window_tokens=entry.context_window_tokens,
        context_occupancy_pct=round(occupancy_pct, 2),
        context_overflow=context_overflow,
        output_limit_overflow=output_overflow,
        cost_per_request_usd=round(cost_usd, 6),
        cost_per_request_inr=round(cost_inr, 4),
        cost_per_10k_calls_usd=round(cost_10k_usd, 2),
        estimated_ttft_ms=round(est_ttft_ms, 1),
        estimated_decode_ms=round(est_decode_ms, 1),
        estimated_total_latency_ms=round(est_total_ms, 1),
        meets_ttft_p95_slo=meets_ttft,
        suggested_cheaper_alias=cheaper_alias,
        potential_savings_pct=round(best_savings_pct, 2),
        advisories=tuple(advisories),
    )


def _synthetic_sha(tag: str) -> str:
    """Deterministic 64-hex synthetic digest for handbook case fixtures."""
    import hashlib

    return hashlib.sha256(f"shlh-ch85-synthetic:{tag}".encode("utf-8")).hexdigest()


def saffron_ledger_catalogue() -> List[CatalogueEntry]:
    """Synthetic March 2027 Saffron Ledger internal model catalogue (case fixture)."""
    return [
        CatalogueEntry(
            model_id="sl-triage-gpt-oss-120b-v2",
            logical_alias="saffron/triage:v2",
            display_name="Tax-Notice Triage v2 (gpt-oss-120b Pune vLLM)",
            provider_runtime="vllm-pune-k8s",
            egress_zone="internal_pune",
            weights_sha256=_synthetic_sha("gpt-oss-120b-mxfp4-weights"),
            tokenizer_sha256=_synthetic_sha("gpt-oss-120b-tokenizer"),
            template_sha256=_synthetic_sha("gpt-oss-harmony-v2-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=32_768,
            max_output_tokens=2_048,
            slo=ModelSLO(
                ttft_p50_ms=260.0,
                ttft_p95_ms=720.0,
                tpot_p50_ms=14.0,
                tpot_p95_ms=26.0,
                availability_pct=99.9,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.22,
                cached_input_per_mtok_usd=0.04,
                output_per_mtok_usd=0.75,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                vision=False,
                reasoning=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.CONFIDENTIAL_IN,
            client_facing_allowed=True,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 15),
            owner_team="inference-platform",
            golden_set_pass_rate=0.964,
            high_impact_tier=True,
            local_parity_alias="saffron/triage:v2-local",
            notes="ADR-0001 production triage route with schema v1 and effort=low.",
        ),
        CatalogueEntry(
            model_id="sl-triage-gpt-oss-20b-v1",
            logical_alias="saffron/triage:v1",
            display_name="Tax-Notice Triage v1 (Legacy Pilot)",
            provider_runtime="vllm-pune-k8s",
            egress_zone="internal_pune",
            weights_sha256=_synthetic_sha("gpt-oss-20b-q4km-weights"),
            tokenizer_sha256=_synthetic_sha("gpt-oss-20b-tokenizer"),
            template_sha256=_synthetic_sha("gpt-oss-harmony-v1-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=16_384,
            max_output_tokens=1_024,
            slo=ModelSLO(
                ttft_p50_ms=340.0,
                ttft_p95_ms=980.0,
                tpot_p50_ms=18.0,
                tpot_p95_ms=34.0,
                availability_pct=99.5,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.18,
                cached_input_per_mtok_usd=0.05,
                output_per_mtok_usd=0.60,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=False,
                structured_json=True,
                vision=False,
                reasoning=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.CONFIDENTIAL_IN,
            client_facing_allowed=False,
            lifecycle=LifecycleState.DEPRECATED,
            released_date=date(2026, 11, 28),
            deprecated_date=date(2027, 1, 15),
            sunset_date=date(2027, 4, 20),
            replacement_alias="saffron/triage:v2",
            owner_team="inference-platform",
            golden_set_pass_rate=0.912,
            high_impact_tier=True,
            notes="95-day high-impact sunset window after v2 launch; schema v0 deprecated.",
        ),
        CatalogueEntry(
            model_id="sl-invoice-gemma4-31b-v1",
            logical_alias="saffron/invoice-vision:v1",
            display_name="Invoice Extraction Vision (Gemma 4 31B FP8)",
            provider_runtime="sglang-pune-k8s",
            egress_zone="internal_pune",
            weights_sha256=_synthetic_sha("gemma4-31b-fp8-weights"),
            tokenizer_sha256=_synthetic_sha("gemma4-31b-tokenizer"),
            template_sha256=_synthetic_sha("gemma4-vision-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=65_536,
            max_output_tokens=2_048,
            slo=ModelSLO(
                ttft_p50_ms=390.0,
                ttft_p95_ms=1_100.0,
                tpot_p50_ms=16.0,
                tpot_p95_ms=28.0,
                availability_pct=99.9,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.28,
                cached_input_per_mtok_usd=0.05,
                output_per_mtok_usd=0.90,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                vision=True,
                reasoning=False,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.CONFIDENTIAL_IN,
            client_facing_allowed=True,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 2, 1),
            owner_team="inference-platform",
            golden_set_pass_rate=0.971,
            high_impact_tier=True,
            local_parity_alias="saffron/invoice-vision:v1-local",
            notes="Primary multimodal invoice extraction route (1.2M monthly calls).",
        ),
        CatalogueEntry(
            model_id="sl-drafter-gemma4-26b-v2",
            logical_alias="saffron/drafter:v2",
            display_name="Internal Drafter & Policy Assistant (Gemma 4 26B-A4B)",
            provider_runtime="vllm-pune-k8s",
            egress_zone="internal_pune",
            weights_sha256=_synthetic_sha("gemma4-26b-a4b-fp8-weights"),
            tokenizer_sha256=_synthetic_sha("gemma4-26b-a4b-tokenizer"),
            template_sha256=_synthetic_sha("gemma4-drafter-v2-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=32_768,
            max_output_tokens=2_048,
            slo=ModelSLO(
                ttft_p50_ms=190.0,
                ttft_p95_ms=520.0,
                tpot_p50_ms=9.5,
                tpot_p95_ms=18.0,
                availability_pct=99.9,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.14,
                cached_input_per_mtok_usd=0.02,
                output_per_mtok_usd=0.45,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                vision=False,
                reasoning=False,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.CONFIDENTIAL_IN,
            client_facing_allowed=True,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 20),
            owner_team="inference-platform",
            golden_set_pass_rate=0.952,
            high_impact_tier=False,
            local_parity_alias="saffron/drafter:v2",
            notes="MoE fast-decode route for email drafting and ask-the-policy.",
        ),
        CatalogueEntry(
            model_id="sl-coder-qwen36-35b-v1",
            logical_alias="saffron/coder:v1",
            display_name="Engineering Coding Assistant (Qwen3.6-35B-A3B)",
            provider_runtime="vllm-pune-k8s",
            egress_zone="internal_pune",
            weights_sha256=_synthetic_sha("qwen36-35b-a3b-fp8-weights"),
            tokenizer_sha256=_synthetic_sha("qwen36-35b-a3b-tokenizer"),
            template_sha256=_synthetic_sha("qwen36-coder-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=65_536,
            max_output_tokens=4_096,
            slo=ModelSLO(
                ttft_p50_ms=220.0,
                ttft_p95_ms=640.0,
                tpot_p50_ms=10.5,
                tpot_p95_ms=20.0,
                availability_pct=99.8,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.16,
                cached_input_per_mtok_usd=0.02,
                output_per_mtok_usd=0.55,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                vision=False,
                reasoning=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.INTERNAL,
            client_facing_allowed=False,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 25),
            owner_team="developer-productivity",
            golden_set_pass_rate=0.938,
            high_impact_tier=False,
            local_parity_alias="saffron/coder:v1",
            notes="Matches local Q4_K_M / MLX coder persona on M5 Pro & M5 Max laptops.",
        ),
        CatalogueEntry(
            model_id="sl-contracts-eu-frontier-v1",
            logical_alias="saffron/contracts-eu:v1",
            display_name="EU Contract Review (Frontier EU Primary + Frankfurt Standby)",
            provider_runtime="envoy-eu-sovereign-router",
            egress_zone="eu_sovereign",
            weights_sha256=_synthetic_sha("eu-frontier-contract-pin-2027-02"),
            tokenizer_sha256=_synthetic_sha("eu-frontier-tokenizer-pin"),
            template_sha256=_synthetic_sha("eu-frontier-chat-template"),
            licence_spdx="Commercial-EU-DPA",
            is_osi_approved=False,
            context_window_tokens=131_072,
            max_output_tokens=8_192,
            slo=ModelSLO(
                ttft_p50_ms=850.0,
                ttft_p95_ms=2_400.0,
                tpot_p50_ms=24.0,
                tpot_p95_ms=45.0,
                availability_pct=99.95,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=10.00,
                cached_input_per_mtok_usd=1.00,
                output_per_mtok_usd=50.00,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                vision=False,
                reasoning=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.RESTRICTED_EU,
            client_facing_allowed=False,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2026, 12, 1),
            owner_team="legal-compliance-eng",
            golden_set_pass_rate=0.985,
            high_impact_tier=True,
            notes="ADR-0002 EU-only route; internal human-reviewed workflow (not client-typed).",
        ),
    ]


def nilgiri_labs_catalogue() -> List[CatalogueEntry]:
    """Synthetic Nilgiri Labs minimal 2-route desk-side + serverless catalogue."""
    return [
        CatalogueEntry(
            model_id="nl-deskside-gemma4-26b-v1",
            logical_alias="nilgiri/diff-fast:v1",
            display_name="Desk-Side 128 GB Gemma 4 26B-A4B",
            provider_runtime="bifrost-deskside-box",
            egress_zone="office_tailnet",
            weights_sha256=_synthetic_sha("nilgiri-gemma4-26b-q4km"),
            tokenizer_sha256=_synthetic_sha("nilgiri-gemma4-tokenizer"),
            template_sha256=_synthetic_sha("nilgiri-gemma4-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=32_768,
            max_output_tokens=2_048,
            slo=ModelSLO(
                ttft_p50_ms=410.0,
                ttft_p95_ms=1_450.0,
                tpot_p50_ms=19.0,
                tpot_p95_ms=38.0,
                availability_pct=98.5,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.05,
                cached_input_per_mtok_usd=0.01,
                output_per_mtok_usd=0.15,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.INTERNAL,
            client_facing_allowed=True,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 10),
            owner_team="nilgiri-founders",
            golden_set_pass_rate=0.940,
            local_parity_alias="nilgiri/diff-fast:v1",
        ),
        CatalogueEntry(
            model_id="nl-serverless-gpt-oss-20b-v1",
            logical_alias="nilgiri/commit-fallback:v1",
            display_name="Serverless Open-Weight Overflow (gpt-oss-20b)",
            provider_runtime="serverless-open-weight",
            egress_zone="commercial_zero_retention",
            weights_sha256=_synthetic_sha("nilgiri-gpt-oss-20b-serverless"),
            tokenizer_sha256=_synthetic_sha("nilgiri-gpt-oss-20b-tokenizer"),
            template_sha256=_synthetic_sha("nilgiri-gpt-oss-20b-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=32_768,
            max_output_tokens=1_024,
            slo=ModelSLO(
                ttft_p50_ms=320.0,
                ttft_p95_ms=950.0,
                tpot_p50_ms=15.0,
                tpot_p95_ms=30.0,
                availability_pct=99.5,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.15,
                cached_input_per_mtok_usd=0.03,
                output_per_mtok_usd=0.60,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=True,
                structured_json=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.INTERNAL,
            client_facing_allowed=True,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 10),
            owner_team="nilgiri-founders",
            golden_set_pass_rate=0.930,
        ),
    ]


def aldermoor_catalogue() -> List[CatalogueEntry]:
    """Synthetic Aldermoor Health Data air-gapped OSI-only catalogue."""
    return [
        CatalogueEntry(
            model_id="ah-airgap-gpt-oss-120b-v1",
            logical_alias="aldermoor/records-summary:v1",
            display_name="Clinical Records Summariser (gpt-oss-120b, 2x4 H100 Air-Gap)",
            provider_runtime="vllm-airgap-leipzig",
            egress_zone="airgap_leipzig",
            weights_sha256=_synthetic_sha("aldermoor-gpt-oss-120b-mxfp4"),
            tokenizer_sha256=_synthetic_sha("aldermoor-gpt-oss-120b-tokenizer"),
            template_sha256=_synthetic_sha("aldermoor-gpt-oss-120b-template"),
            licence_spdx="Apache-2.0",
            is_osi_approved=True,
            context_window_tokens=65_536,
            max_output_tokens=4_096,
            slo=ModelSLO(
                ttft_p50_ms=180.0,
                ttft_p95_ms=540.0,
                tpot_p50_ms=12.0,
                tpot_p95_ms=22.0,
                availability_pct=99.95,
            ),
            pricing=TokenPricing(
                input_per_mtok_usd=0.35,
                cached_input_per_mtok_usd=0.07,
                output_per_mtok_usd=1.10,
            ),
            capabilities=ModelCapabilities(
                chat=True,
                tool_calling=False,
                structured_json=True,
                reasoning=True,
                streaming_usage=True,
            ),
            max_clearance=DataClassification.AIR_GAPPED_PHI,
            client_facing_allowed=False,
            lifecycle=LifecycleState.ACTIVE,
            released_date=date(2027, 1, 5),
            owner_team="clinical-ai-changeboard",
            golden_set_pass_rate=0.978,
            high_impact_tier=True,
            notes="Transferred via signed manifest and one-way diode; OSI-only.",
        ),
    ]
