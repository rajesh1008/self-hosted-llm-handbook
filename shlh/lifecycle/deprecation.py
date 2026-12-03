"""Caller-aware deprecation, shadow-parity migration proof & cryptographic archival.

Implements the disciplined retirement protocol:
1. Gateway caller discovery & tiering from request telemetry
2. Paired shadow-parity migration proof (McNemar discordance test, non-inferiority
   CI, latency ratio, token expansion k, required paired sample size)
3. RFC 9745 Deprecation & RFC 8594 Sunset HTTP header generation
4. Phased grace-window enforcement schedule (announce -> brownout -> hard 410 Gone)
5. Content-addressed cryptographic long-term archival bundle & verifier
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date, datetime, time, timedelta, timezone
from email.utils import format_datetime
from enum import Enum
import json
import math
from typing import Any, Mapping, Sequence

from shlh.lifecycle.model_card import canonical_json_bytes, sha256_hex
from shlh.lifecycle.register import (
    ArtifactRecord,
    AuditLogEntry,
    ShadowParitySummary,
)

BYTES_PER_DECIMAL_GB = 1_000_000_000
BYTES_PER_BINARY_GIB = 1_073_741_824  # 2**30


class CallerTier(str, Enum):
    CRITICAL_HIGH_VOLUME = "CRITICAL_HIGH_VOLUME"
    STANDARD = "STANDARD"
    LONG_TAIL_BATCH = "LONG_TAIL_BATCH"
    ZOMBIE_UNKNOWN = "ZOMBIE_UNKNOWN"


@dataclass(frozen=True)
class GatewayCallRecord:
    """Aggregated gateway access record for one caller on a target artefact/route."""

    service_id: str
    team: str
    owner_email: str
    artifact_id: str
    requests_30d: int
    p95_latency_ms: float
    error_rate: float
    pinned_model_header: bool
    last_seen_on: date


@dataclass(frozen=True)
class CallerProfile:
    service_id: str
    team: str
    owner_email: str
    requests_30d: int
    traffic_share: float
    tier: CallerTier
    migration_priority: int
    pinned_model_header: bool


@dataclass(frozen=True)
class ShadowParityInput:
    """Paired outcomes on n shadow requests evaluated by both incumbent and candidate.

    both_pass: incumbent PASS & candidate PASS
    inc_only_pass (b): incumbent PASS & candidate FAIL (regressions)
    cand_only_pass (c): incumbent FAIL & candidate PASS (improvements)
    both_fail: incumbent FAIL & candidate FAIL
    """

    both_pass: int
    inc_only_pass: int
    cand_only_pass: int
    both_fail: int
    incumbent_p95_ms: float
    candidate_p95_ms: float
    incumbent_mean_tokens: float
    candidate_mean_tokens: float
    candidate_schema_error_rate: float = 0.0
    max_regression_tolerance: float = 0.010  # 1.0 percentage point non-inferiority margin
    max_latency_ratio: float = 1.15
    max_token_expansion_k: float = 1.50
    max_schema_error_rate: float = 0.005


@dataclass(frozen=True)
class ShadowParityResult:
    paired_requests: int
    incumbent_pass_rate: float
    candidate_pass_rate: float
    net_delta: float  # candidate - incumbent (positive = improvement)
    regression_ucb_95: float  # 95% upper confidence bound on (incumbent - candidate)
    mcnemar_chi2: float
    mcnemar_p_value: float
    discordance_rate: float
    latency_ratio_p95: float
    token_expansion_k: float
    passed: bool
    failure_reasons: tuple[str, ...]

    def to_summary(self, min_required_requests: int) -> ShadowParitySummary:
        return ShadowParitySummary(
            paired_requests=self.paired_requests,
            min_required_requests=min_required_requests,
            candidate_pass_rate=self.candidate_pass_rate,
            incumbent_pass_rate=self.incumbent_pass_rate,
            regression_ucb_95=self.regression_ucb_95,
            max_regression_tolerance=0.010,
            latency_ratio_p95=self.latency_ratio_p95,
            max_latency_ratio=1.15,
            token_expansion_k=self.token_expansion_k,
            max_token_expansion_k=1.50,
            passed=self.passed and self.paired_requests >= min_required_requests,
        )


@dataclass(frozen=True)
class DeprecationNotice:
    artifact_id: str
    replacement_artifact_id: str
    deprecated_on: date
    sunset_on: date
    migration_guide_url: str
    successor_url: str
    grace_days: int
    http_headers: Mapping[str, str]


@dataclass(frozen=True)
class EnforcementPhase:
    phase_name: str
    start_date: str
    end_date: str
    http_behaviour: str
    target_callers: str


@dataclass(frozen=True)
class DeprecationPlan:
    notice: DeprecationNotice
    discovered_callers: tuple[CallerProfile, ...]
    total_30d_requests: int
    unknown_owner_count: int
    phases: tuple[EnforcementPhase, ...]
    parity_verified: bool
    ready_to_announce: bool
    blocking_issues: tuple[str, ...]


@dataclass(frozen=True)
class ArchiveBundle:
    bundle_id: str
    artifact_id: str
    organisation: str
    archived_on: str
    retention_until: str
    weight_sha256: str
    weight_size_bytes: int
    weight_size_gb_decimal: float
    weight_size_gib_binary: float
    metadata_bundle_bytes: int
    audit_entries_count: int
    merkle_root_sha256: str
    leaf_digests: Mapping[str, str]
    payload: Mapping[str, Any]


def required_paired_shadow_samples(
    *,
    discordance_rate: float,
    non_inferiority_margin: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required paired shadow requests for McNemar / paired non-inferiority test.

    n_paired = ceil( (z_{1-alpha} + z_{1-beta})^2 * p_disc / delta_NI^2 )
    """
    if not (0.0 < discordance_rate <= 1.0):
        raise ValueError("discordance_rate must lie in (0, 1].")
    if non_inferiority_margin <= 0.0:
        raise ValueError("non_inferiority_margin must be positive.")

    # Inverse standard normal approximations for standard alpha/power levels
    z_table = {
        0.90: 1.2815515655446004,
        0.95: 1.6448536269514722,
        0.975: 1.959963984540054,
        0.99: 2.3263478740408408,
        0.80: 0.8416212335729143,
        0.85: 1.0364333894937898,
    }
    z_alpha = z_table.get(round(1.0 - alpha, 3), 1.6448536269514722)
    z_beta = z_table.get(round(power, 3), 0.8416212335729143)
    n_raw = ((z_alpha + z_beta) ** 2) * discordance_rate / (non_inferiority_margin ** 2)
    return int(math.ceil(n_raw))


def evaluate_shadow_parity(inp: ShadowParityInput) -> ShadowParityResult:
    """Statistically evaluate candidate vs incumbent on paired shadow traffic."""
    n = inp.both_pass + inp.inc_only_pass + inp.cand_only_pass + inp.both_fail
    if n <= 0:
        raise ValueError("Total paired shadow requests must be positive.")
    b = inp.inc_only_pass
    c = inp.cand_only_pass

    p_inc = (inp.both_pass + b) / n
    p_cand = (inp.both_pass + c) / n
    net_delta = p_cand - p_inc  # (c - b) / n
    regression = p_inc - p_cand  # (b - c) / n

    # Exact variance of paired difference d_i in {-1, 0, +1}:
    # Var(d_hat) = ( (b + c)/n - ((b - c)/n)^2 ) / n
    disc_rate = (b + c) / n
    var_reg = max(1e-12, (disc_rate - regression * regression) / n)
    se_reg = math.sqrt(var_reg)
    z_95_one_sided = 1.6448536269514722
    reg_ucb_95 = regression + z_95_one_sided * se_reg

    # Continuity-corrected McNemar chi-squared (1 df)
    if (b + c) > 0:
        mcnemar_chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / (b + c)
        # For chi2 with 1 df, p = erfc(sqrt(chi2 / 2))
        mcnemar_p = math.erfc(math.sqrt(mcnemar_chi2 / 2.0))
    else:
        mcnemar_chi2 = 0.0
        mcnemar_p = 1.0

    latency_ratio = inp.candidate_p95_ms / max(inp.incumbent_p95_ms, 1e-6)
    token_k = inp.candidate_mean_tokens / max(inp.incumbent_mean_tokens, 1e-6)

    failures: list[str] = []
    if reg_ucb_95 > inp.max_regression_tolerance:
        failures.append(
            f"95% UCB on regression {reg_ucb_95:.4f} exceeds margin {inp.max_regression_tolerance:.4f}."
        )
    if latency_ratio > inp.max_latency_ratio:
        failures.append(
            f"p95 latency ratio {latency_ratio:.3f}x exceeds ceiling {inp.max_latency_ratio:.3f}x."
        )
    if token_k > inp.max_token_expansion_k:
        failures.append(
            f"Token expansion factor k={token_k:.3f} exceeds ceiling {inp.max_token_expansion_k:.3f}."
        )
    if inp.candidate_schema_error_rate > inp.max_schema_error_rate:
        failures.append(
            f"Schema error rate {inp.candidate_schema_error_rate:.4f} exceeds ceiling {inp.max_schema_error_rate:.4f}."
        )

    return ShadowParityResult(
        paired_requests=n,
        incumbent_pass_rate=round(p_inc, 6),
        candidate_pass_rate=round(p_cand, 6),
        net_delta=round(net_delta, 6),
        regression_ucb_95=round(reg_ucb_95, 6),
        mcnemar_chi2=round(mcnemar_chi2, 4),
        mcnemar_p_value=round(mcnemar_p, 6),
        discordance_rate=round(disc_rate, 6),
        latency_ratio_p95=round(latency_ratio, 4),
        token_expansion_k=round(token_k, 4),
        passed=(len(failures) == 0),
        failure_reasons=tuple(failures),
    )


def discover_gateway_callers(
    records: Sequence[GatewayCallRecord],
    *,
    artifact_id: str,
) -> tuple[CallerProfile, ...]:
    """Aggregate and classify every gateway caller hitting artifact_id."""
    matching = [r for r in records if r.artifact_id == artifact_id and r.requests_30d > 0]
    total_reqs = sum(r.requests_30d for r in matching)
    if total_reqs == 0:
        return ()

    profiles: list[CallerProfile] = []
    for r in matching:
        share = r.requests_30d / total_reqs
        unknown = (not r.owner_email.strip()) or r.team.strip().lower() in {"", "unknown", "unassigned"}
        if unknown:
            tier = CallerTier.ZOMBIE_UNKNOWN
            prio = 1  # highest urgency to identify before brownout
        elif share >= 0.20 or r.requests_30d >= 50_000:
            tier = CallerTier.CRITICAL_HIGH_VOLUME
            prio = 2
        elif r.requests_30d >= 5_000:
            tier = CallerTier.STANDARD
            prio = 3
        else:
            tier = CallerTier.LONG_TAIL_BATCH
            prio = 4
        profiles.append(
            CallerProfile(
                service_id=r.service_id,
                team=r.team or "unknown",
                owner_email=r.owner_email or "unassigned",
                requests_30d=r.requests_30d,
                traffic_share=round(share, 4),
                tier=tier,
                migration_priority=prio,
                pinned_model_header=r.pinned_model_header,
            )
        )
    profiles.sort(key=lambda p: (p.migration_priority, -p.requests_30d, p.service_id))
    return tuple(profiles)


def build_deprecation_headers(
    *,
    artifact_id: str,
    replacement_artifact_id: str,
    deprecated_on: date,
    sunset_on: date,
    migration_guide_url: str,
    successor_url: str,
) -> dict[str, str]:
    """Build RFC 9745 Deprecation and RFC 8594 Sunset compliant HTTP response headers."""
    dep_dt = datetime.combine(deprecated_on, time(0, 0, 0), tzinfo=timezone.utc)
    sun_dt = datetime.combine(sunset_on, time(23, 59, 59), tzinfo=timezone.utc)
    dep_unix = int(dep_dt.timestamp())
    sunset_imf = format_datetime(sun_dt, usegmt=True)

    return {
        "Deprecation": f"@{dep_unix}",
        "Sunset": sunset_imf,
        "Link": f'<{migration_guide_url}>; rel="sunset", <{successor_url}>; rel="successor-version"',
        "X-Model-Lifecycle-State": "deprecated",
        "X-Model-Deprecated-Id": artifact_id,
        "X-Model-Replacement": replacement_artifact_id,
    }


def build_deprecation_plan(
    *,
    artifact_id: str,
    replacement_artifact_id: str,
    deprecated_on: date,
    grace_days: int,
    migration_guide_url: str,
    successor_url: str,
    gateway_logs: Sequence[GatewayCallRecord],
    parity_result: ShadowParityResult | None,
    min_grace_days: int = 30,
) -> DeprecationPlan:
    """Create a phased, caller-aware deprecation and grace-window enforcement plan."""
    sunset_on = deprecated_on + timedelta(days=grace_days)
    headers = build_deprecation_headers(
        artifact_id=artifact_id,
        replacement_artifact_id=replacement_artifact_id,
        deprecated_on=deprecated_on,
        sunset_on=sunset_on,
        migration_guide_url=migration_guide_url,
        successor_url=successor_url,
    )
    notice = DeprecationNotice(
        artifact_id=artifact_id,
        replacement_artifact_id=replacement_artifact_id,
        deprecated_on=deprecated_on,
        sunset_on=sunset_on,
        migration_guide_url=migration_guide_url,
        successor_url=successor_url,
        grace_days=grace_days,
        http_headers=headers,
    )
    callers = discover_gateway_callers(gateway_logs, artifact_id=artifact_id)
    total_reqs = sum(c.requests_30d for c in callers)
    unknown_count = sum(1 for c in callers if c.tier == CallerTier.ZOMBIE_UNKNOWN)

    p1_end = deprecated_on + timedelta(days=max(1, grace_days // 3))
    p2_start = p1_end + timedelta(days=1)
    p2_end = deprecated_on + timedelta(days=max(2, (2 * grace_days) // 3))
    p3_start = p2_end + timedelta(days=1)

    phases = (
        EnforcementPhase(
            phase_name="Phase 1: Announcement & Header Injection",
            start_date=deprecated_on.isoformat(),
            end_date=p1_end.isoformat(),
            http_behaviour="200 OK + RFC 9745 Deprecation & RFC 8594 Sunset headers; block new API key bindings.",
            target_callers="All discovered callers + owner discovery for ZOMBIE_UNKNOWN callers.",
        ),
        EnforcementPhase(
            phase_name="Phase 2: Controlled Brownouts & Canary Redirect",
            start_date=p2_start.isoformat(),
            end_date=p2_end.isoformat(),
            http_behaviour="Scheduled 15-min weekly brownouts (410 Gone) for unmigrated non-critical callers; opt-in successor alias.",
            target_callers="Unmigrated LONG_TAIL_BATCH and STANDARD callers.",
        ),
        EnforcementPhase(
            phase_name="Phase 3: Hard Sunset & Drain Verification",
            start_date=p3_start.isoformat(),
            end_date=sunset_on.isoformat(),
            http_behaviour="410 Gone for all callers at Sunset; route teardown once active_caller_count == 0.",
            target_callers="Residual CRITICAL_HIGH_VOLUME callers with executive sign-off.",
        ),
    )

    blocking: list[str] = []
    if grace_days < min_grace_days:
        blocking.append(f"Grace window {grace_days} days < minimum policy {min_grace_days} days.")
    parity_ok = parity_result is not None and parity_result.passed
    if not parity_ok:
        blocking.append("Shadow-parity migration proof is missing or did not pass.")
    if unknown_count > 0:
        blocking.append(
            f"{unknown_count} caller(s) classified as ZOMBIE_UNKNOWN; resolve owner before Phase 2 brownouts."
        )

    return DeprecationPlan(
        notice=notice,
        discovered_callers=callers,
        total_30d_requests=total_reqs,
        unknown_owner_count=unknown_count,
        phases=phases,
        parity_verified=parity_ok,
        ready_to_announce=(grace_days >= min_grace_days and parity_ok),
        blocking_issues=tuple(blocking),
    )


def _merkle_root(digests: Sequence[str]) -> str:
    """Compute deterministic SHA-256 binary Merkle root over sorted leaf hex digests."""
    if not digests:
        return sha256_hex(b"")
    level = list(digests)
    while len(level) > 1:
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            next_level.append(sha256_hex(f"{left}:{right}"))
        level = next_level
    return level[0]


def create_archive_bundle(
    record: ArtifactRecord,
    *,
    audit_entries: Sequence[AuditLogEntry],
    archived_on: date,
    retention_years: int = 7,
    deprecation_notice: DeprecationNotice | None = None,
) -> ArchiveBundle:
    """Seal a retired artefact's governance receipts, Model Card & audit slice into a Merkle archive."""
    retention_until = date(archived_on.year + retention_years, archived_on.month, archived_on.day)
    relevant_audit = [asdict(e) for e in audit_entries if e.artifact_id == record.artifact_id]

    card_dict = asdict(record.model_card) if record.model_card is not None else {}
    notice_dict = asdict(deprecation_notice) if deprecation_notice is not None else {}
    artifact_meta = {
        "artifact_id": record.artifact_id,
        "kind": record.kind.value,
        "organisation": record.organisation,
        "version": record.version,
        "content_sha256": record.content_sha256,
        "tokenizer_sha256": record.tokenizer_sha256,
        "dependencies": list(record.dependencies),
        "replacement_artifact_id": record.replacement_artifact_id,
        "deprecated_on": record.deprecated_on.isoformat() if record.deprecated_on else None,
        "sunset_on": record.sunset_on.isoformat() if record.sunset_on else None,
    }

    raw_payload: dict[str, Any] = {
        "artifact_meta": artifact_meta,
        "model_card": card_dict,
        "deprecation_notice": notice_dict,
        "audit_trail": relevant_audit,
    }
    # Normalise dates/enums to pure JSON-safe primitives for WORM serialisation
    payload: dict[str, Any] = json.loads(canonical_json_bytes(raw_payload).decode("utf-8"))

    leaf_digests = {
        "artifact_meta": sha256_hex(canonical_json_bytes(payload["artifact_meta"])),
        "model_card": sha256_hex(canonical_json_bytes(payload["model_card"])),
        "deprecation_notice": sha256_hex(canonical_json_bytes(payload["deprecation_notice"])),
        "audit_trail": sha256_hex(canonical_json_bytes(payload["audit_trail"])),
        "weight_manifest_pin": record.content_sha256,
    }
    sorted_leaves = [leaf_digests[k] for k in sorted(leaf_digests)]
    root = _merkle_root(sorted_leaves)

    weight_bytes = (
        record.model_card.weight_size_bytes if record.model_card is not None else 0
    )
    meta_bytes = len(canonical_json_bytes(payload))

    return ArchiveBundle(
        bundle_id=f"arc-{record.artifact_id.replace('/', '-').replace(':', '-')}-{archived_on.isoformat()}",
        artifact_id=record.artifact_id,
        organisation=record.organisation,
        archived_on=archived_on.isoformat(),
        retention_until=retention_until.isoformat(),
        weight_sha256=record.content_sha256,
        weight_size_bytes=weight_bytes,
        weight_size_gb_decimal=round(weight_bytes / BYTES_PER_DECIMAL_GB, 3),
        weight_size_gib_binary=round(weight_bytes / BYTES_PER_BINARY_GIB, 3),
        metadata_bundle_bytes=meta_bytes,
        audit_entries_count=len(relevant_audit),
        merkle_root_sha256=root,
        leaf_digests=leaf_digests,
        payload=payload,
    )


def verify_archive_bundle(bundle: ArchiveBundle) -> bool:
    """Recompute every leaf digest and the Merkle root to verify zero tampering."""
    recomputed: dict[str, str] = {}
    for section in ("artifact_meta", "model_card", "deprecation_notice", "audit_trail"):
        if section not in bundle.payload or section not in bundle.leaf_digests:
            return False
        recomputed[section] = sha256_hex(canonical_json_bytes(bundle.payload[section]))
        if recomputed[section] != bundle.leaf_digests[section]:
            return False

    if bundle.leaf_digests.get("weight_manifest_pin") != bundle.weight_sha256:
        return False
    recomputed["weight_manifest_pin"] = bundle.weight_sha256

    expected_root = _merkle_root([recomputed[k] for k in sorted(recomputed)])
    return expected_root == bundle.merkle_root_sha256
