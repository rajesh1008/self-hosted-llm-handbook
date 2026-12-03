"""Confused-deputy privilege-escalation detector, header-injection guard, and latency/staleness models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from shlh.reqidentity.tokens import CLASSIFICATION_RANK, IdentityTokenClaims

# Headers that must NEVER be trusted from external or unauthenticated hops.
UNTRUSTED_IDENTITY_HEADERS: FrozenSet[str] = frozenset(
    {
        "x-user-id",
        "x-tenant-id",
        "x-roles",
        "x-groups",
        "x-data-classification",
        "x-forwarded-user",
        "x-act-chain",
        "x-purpose",
        "x-human-confirmed",
    }
)


@dataclass(frozen=True)
class PrivilegeAmplificationResult:
    """Comparison of monotonic OBO attenuation vs naive service-account impersonation."""

    subject_permissions: FrozenSet[str]
    actor_permissions: FrozenSet[str]
    effective_obo_permissions: FrozenSet[str]
    naive_sa_permissions: FrozenSet[str]
    amplified_permissions: FrozenSet[str]
    privilege_amplification_ratio: float
    blast_radius_reduction_pct: float


def analyse_privilege_lattice(
    subject_permissions: Iterable[str],
    hop_actor_capabilities: Sequence[Iterable[str]],
    hop_requested_grants: Optional[Sequence[Iterable[str]]] = None,
) -> PrivilegeAmplificationResult:
    """Compute effective privilege set under monotonic RFC 8693 OBO attenuation vs naive SA.

    Monotonic OBO:
        P_eff(h) = P_sub ∩ ⋂_{i=1..h} (P_cap(a_i) ∩ S_grant(i))
    Naive shared service account (confused deputy):
        P_naive(h) = P_cap(a_h)  (the final hop's own broad service-account entitlements)
    """
    p_sub = frozenset(subject_permissions)
    if not hop_actor_capabilities:
        raise ValueError("hop_actor_capabilities must contain at least one hop")

    p_eff = set(p_sub)
    for idx, cap in enumerate(hop_actor_capabilities):
        cap_set = frozenset(cap)
        p_eff &= cap_set
        if hop_requested_grants is not None and idx < len(hop_requested_grants):
            p_eff &= frozenset(hop_requested_grants[idx])

    p_eff_frozen = frozenset(p_eff)
    p_naive = frozenset(hop_actor_capabilities[-1])
    amplified = p_naive - p_eff_frozen
    denom = max(len(p_eff_frozen), 1)
    par = len(amplified) / float(denom)
    naive_size = max(len(p_naive), 1)
    reduction_pct = (len(amplified) / float(naive_size)) * 100.0

    return PrivilegeAmplificationResult(
        subject_permissions=p_sub,
        actor_permissions=p_naive,
        effective_obo_permissions=p_eff_frozen,
        naive_sa_permissions=p_naive,
        amplified_permissions=amplified,
        privilege_amplification_ratio=par,
        blast_radius_reduction_pct=reduction_pct,
    )


@dataclass(frozen=True)
class HeaderSanitisationResult:
    """Outcome of gateway trust-boundary header stripping and spoofing detection."""

    sanitised_headers: Dict[str, str]
    stripped_headers: Tuple[str, ...]
    spoofing_detected: bool
    findings: Tuple[str, ...]


class HeaderInjectionGuard:
    """Strips client-supplied identity headers and detects CRLF / spoofing attempts."""

    def sanitise_and_check(
        self,
        raw_headers: Sequence[Tuple[str, str]],
        verified_claims: IdentityTokenClaims,
    ) -> HeaderSanitisationResult:
        seen_counts: Dict[str, int] = {}
        sanitised: Dict[str, str] = {}
        stripped: List[str] = []
        findings: List[str] = []

        for raw_name, raw_value in raw_headers:
            lower = raw_name.strip().lower()
            seen_counts[lower] = seen_counts.get(lower, 0) + 1

            # Check CRLF header injection on every header.
            if "\r" in raw_name or "\n" in raw_name or "\r" in raw_value or "\n" in raw_value:
                findings.append(f"CRLF_INJECTION:{lower}")
                stripped.append(raw_name)
                continue

            if lower in UNTRUSTED_IDENTITY_HEADERS:
                stripped.append(raw_name)
                if lower == "x-user-id" and raw_value.strip() != verified_claims.sub:
                    findings.append(
                        f"HEADER_SPOOFING:x-user-id={raw_value.strip()!r}!=sub={verified_claims.sub!r}"
                    )
                elif lower == "x-tenant-id" and raw_value.strip() != verified_claims.tenant_id:
                    findings.append(
                        f"HEADER_SPOOFING:x-tenant-id={raw_value.strip()!r}!=tenant={verified_claims.tenant_id!r}"
                    )
                elif lower == "x-data-classification" and raw_value.strip() != verified_claims.data_classification:
                    findings.append(
                        f"HEADER_SPOOFING:x-data-classification={raw_value.strip()!r}!=token={verified_claims.data_classification!r}"
                    )
                else:
                    findings.append(f"UNTRUSTED_IDENTITY_HEADER_SUPPLIED:{lower}")
                continue

            if seen_counts[lower] > 1:
                findings.append(f"DUPLICATE_HEADER_SMUGGLING:{lower}")
                continue

            sanitised[lower] = raw_value.strip()

        return HeaderSanitisationResult(
            sanitised_headers=sanitised,
            stripped_headers=tuple(stripped),
            spoofing_detected=len(findings) > 0,
            findings=tuple(findings),
        )


@dataclass(frozen=True)
class DetectionFinding:
    """Single security finding emitted by ConfusedDeputyDetector."""

    code: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM"
    hop_name: str
    detail: str


@dataclass(frozen=True)
class HopTelemetryEvent:
    """Minimal telemetry snapshot of a single hop for confused-deputy inspection."""

    hop_name: str
    expected_audience: str
    token_audience: str
    sub: str
    tenant_id: str
    data_classification: str
    purpose: str
    scopes: FrozenSet[str]
    actor_chain: Tuple[str, ...]
    presented_svid_thumbprint: Optional[str]
    token_cnf_thumbprint: Optional[str]
    used_shared_service_account: bool = False
    mcp_tool_side_effect: Optional[str] = None
    mcp_tool_requires_hitl: bool = False
    human_confirmed: bool = False
    header_spoofing_detected: bool = False


class ConfusedDeputyDetector:
    """Detects six confused-deputy and identity-spoofing failure modes across a hop sequence."""

    def inspect_chain(
        self,
        origin_claims: IdentityTokenClaims,
        hops: Sequence[HopTelemetryEvent],
    ) -> List[DetectionFinding]:
        findings: List[DetectionFinding] = []
        prev_scopes = origin_claims.scopes
        prev_class_rank = CLASSIFICATION_RANK[origin_claims.data_classification]

        for hop in hops:
            # 1. Forged identity header smuggling
            if hop.header_spoofing_detected:
                findings.append(
                    DetectionFinding(
                        code="HEADER_SPOOFING",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail="Untrusted client identity header injected or mismatched against signed JWT",
                    )
                )

            # 2. Shared god-mode service account impersonation (origin sub lost)
            if hop.used_shared_service_account or hop.sub != origin_claims.sub:
                findings.append(
                    DetectionFinding(
                        code="SHARED_SA_IMPERSONATION",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail=(
                            f"Downstream hop lost originating sub ({origin_claims.sub!r} -> {hop.sub!r}) "
                            "or invoked resource under shared service-account identity"
                        ),
                    )
                )

            # 3. Tenant boundary violation
            if hop.tenant_id != origin_claims.tenant_id:
                findings.append(
                    DetectionFinding(
                        code="TENANT_SUBSTITUTION",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail=f"Tenant mutated across hop: {origin_claims.tenant_id!r} -> {hop.tenant_id!r}",
                    )
                )

            # 4. Monotonic scope escalation
            escalated = hop.scopes - prev_scopes
            if escalated:
                findings.append(
                    DetectionFinding(
                        code="SCOPE_ESCALATION",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail=f"Non-monotonic scope expansion detected: {sorted(escalated)}",
                    )
                )

            # 5. Classification downgrade
            cur_rank = CLASSIFICATION_RANK.get(hop.data_classification, -1)
            if cur_rank < prev_class_rank:
                findings.append(
                    DetectionFinding(
                        code="CLASSIFICATION_DOWNGRADE",
                        severity="HIGH",
                        hop_name=hop.hop_name,
                        detail=f"Classification downgraded to {hop.data_classification!r}",
                    )
                )

            # 6. Audience confusion replay
            if hop.token_audience != hop.expected_audience:
                findings.append(
                    DetectionFinding(
                        code="AUDIENCE_CONFUSION_REPLAY",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail=f"Token aud={hop.token_audience!r} replayed against {hop.expected_audience!r}",
                    )
                )

            # 7. Unbound bearer token replay (mTLS cnf.x5t#S256 check)
            if hop.token_cnf_thumbprint is None or hop.presented_svid_thumbprint != hop.token_cnf_thumbprint:
                findings.append(
                    DetectionFinding(
                        code="UNBOUND_BEARER_REPLAY",
                        severity="HIGH",
                        hop_name=hop.hop_name,
                        detail="Missing or mismatched RFC 8705 cnf.x5t#S256 SPIFFE SVID binding",
                    )
                )

            # 8. Indirect prompt injection triggering mutating/egress MCP tool without HITL confirmation
            if (
                hop.mcp_tool_side_effect in {"state_mutating", "external_egress", "privileged_admin"}
                and len(hop.actor_chain) > 0
                and hop.mcp_tool_requires_hitl
                and not hop.human_confirmed
            ):
                findings.append(
                    DetectionFinding(
                        code="INDIRECT_PROMPT_INJECTION_TOOL_ESCALATION",
                        severity="CRITICAL",
                        hop_name=hop.hop_name,
                        detail=(
                            f"Delegated agent chain {list(hop.actor_chain)} invoked "
                            f"{hop.mcp_tool_side_effect} MCP tool without step-up human confirmation"
                        ),
                    )
                )

            prev_scopes = hop.scopes
            prev_class_rank = max(prev_class_rank, cur_rank)

        return findings


@dataclass(frozen=True)
class AuthLatencyBreakdown:
    """Analytical end-to-end authentication & authorisation latency across H hops."""

    profile_name: str
    hops: int
    total_verify_ms: float
    total_sts_exchange_ms: float
    total_pdp_ms: float
    total_mtls_amortised_ms: float
    total_auth_overhead_ms: float
    pct_of_ttft_100ms: float


def compute_auth_latency_budget(
    profile_name: str,
    hops: int,
    verify_ms_per_hop: float,
    sts_exchange_ms: float,
    sts_hops: int,
    pdp_ms_per_hop: float,
    mtls_handshake_ms: float,
    requests_per_connection: int,
    baseline_ttft_ms: float = 100.0,
) -> AuthLatencyBreakdown:
    """Compute request-path security overhead across H hops:

        L_auth(H) = H * L_verify + H_sts * L_sts + H * L_pdp + H * (L_mTLS / N_reuse)
    """
    if hops <= 0 or requests_per_connection <= 0:
        raise ValueError("hops and requests_per_connection must be positive")
    total_verify = hops * verify_ms_per_hop
    total_sts = sts_hops * sts_exchange_ms
    total_pdp = hops * pdp_ms_per_hop
    total_mtls = hops * (mtls_handshake_ms / float(requests_per_connection))
    total = total_verify + total_sts + total_pdp + total_mtls
    return AuthLatencyBreakdown(
        profile_name=profile_name,
        hops=hops,
        total_verify_ms=round(total_verify, 4),
        total_sts_exchange_ms=round(total_sts, 4),
        total_pdp_ms=round(total_pdp, 4),
        total_mtls_amortised_ms=round(total_mtls, 4),
        total_auth_overhead_ms=round(total, 4),
        pct_of_ttft_100ms=round((total / baseline_ttft_ms) * 100.0, 2),
    )


@dataclass(frozen=True)
class RevocationWindowMetrics:
    """Worst-case stale-access exposure window after principal or key revocation."""

    access_token_ttl_s: float
    hop_obo_ttl_s: float
    max_clock_skew_s: float
    revocation_cache_ttl_s: float
    stateless_worst_case_s: float
    obo_hop_worst_case_s: float
    push_revocation_worst_case_s: float


def compute_revocation_window(
    access_token_ttl_s: float,
    hop_obo_ttl_s: float,
    max_clock_skew_s: float = 5.0,
    revocation_cache_ttl_s: float = 15.0,
) -> RevocationWindowMetrics:
    """Derive worst-case stale access windows under stateless JWT, short OBO hops, and push CRL."""
    stateless = access_token_ttl_s + max_clock_skew_s
    obo_hop = min(access_token_ttl_s, hop_obo_ttl_s) + max_clock_skew_s
    push_rev = min(obo_hop, revocation_cache_ttl_s + max_clock_skew_s)
    return RevocationWindowMetrics(
        access_token_ttl_s=access_token_ttl_s,
        hop_obo_ttl_s=hop_obo_ttl_s,
        max_clock_skew_s=max_clock_skew_s,
        revocation_cache_ttl_s=revocation_cache_ttl_s,
        stateless_worst_case_s=stateless,
        obo_hop_worst_case_s=obo_hop,
        push_revocation_worst_case_s=push_rev,
    )
