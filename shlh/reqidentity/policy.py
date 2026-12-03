"""Fine-grained RBAC + ABAC policy engine across Models, LoRA adapters, RAG ACLs, and MCP tools.

Includes exact binomial/relevance-weighted analytical models for post-retrieval
versus pre-retrieval ACL recall collapse and ACL metadata staleness exposure.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from shlh.reqidentity.tokens import CLASSIFICATION_RANK, IdentityTokenClaims


@dataclass(frozen=True)
class ModelResource:
    """Authorisation metadata for a served base model endpoint."""

    model_id: str
    deployment_mode: str  # e.g. "self_hosted_gpu", "eu_sovereign_api", "airgap_node", "us_commercial_api"
    region: str  # e.g. "IN", "EU", "AIRGAP-DE", "US"
    max_classification: str
    allowed_purposes: FrozenSet[str]
    required_roles: FrozenSet[str] = field(default_factory=frozenset)
    required_scope: str = ""
    osi_licensed: bool = True
    us_jurisdiction_reach: bool = False


@dataclass(frozen=True)
class LoRAAdapterResource:
    """Authorisation metadata for a fine-tuned LoRA adapter served via multi-LoRA."""

    adapter_id: str
    base_model_id: str
    owner_tenant_id: str
    allowed_tenants: FrozenSet[str]
    max_classification: str
    allowed_purposes: FrozenSet[str]
    required_roles: FrozenSet[str] = field(default_factory=frozenset)
    required_scope: str = ""


@dataclass(frozen=True)
class DocumentChunk:
    """Indexed RAG chunk carrying document-level ACL metadata."""

    doc_id: str
    chunk_id: str
    tenant_id: str
    classification: str
    region: str
    allowed_principals: FrozenSet[str] = field(default_factory=frozenset)
    allowed_groups: FrozenSet[str] = field(default_factory=frozenset)
    deny_principals: FrozenSet[str] = field(default_factory=frozenset)
    relevance_score: float = 0.0
    acl_revoked_at: Optional[float] = None
    index_synced_at: float = 0.0


@dataclass(frozen=True)
class MCPToolResource:
    """Authorisation metadata for a Model Context Protocol (MCP) tool invocation."""

    tool_id: str
    server_spiffe_id: str
    side_effect: str  # "read_only" | "state_mutating" | "external_egress" | "privileged_admin"
    required_scopes: FrozenSet[str]
    allowed_purposes: FrozenSet[str]
    max_classification: str
    requires_human_confirmation: bool = False
    allow_autonomous_agent: bool = True
    allowed_regions: FrozenSet[str] = field(default_factory=lambda: frozenset({"IN", "EU", "AIRGAP-DE"}))


@dataclass(frozen=True)
class PolicyDecision:
    """Structured PDP decision returned by RBACABACPolicyEngine."""

    allowed: bool
    effect: str  # "ALLOW" or "DENY"
    resource_type: str
    resource_id: str
    reason_code: str
    matched_rule: str
    obligations: Tuple[str, ...] = ()
    eval_latency_us: float = 0.0


class RBACABACPolicyEngine:
    """Default-deny RBAC + ABAC Policy Decision Point (PDP) for the LLM request path.

    Explicit deny rules always override allow rules across all four planes:
    models, LoRA adapters, document-level RAG ACLs, and MCP tool invocations.
    """

    def __init__(
        self,
        airgap_osi_only_regions: Iterable[str] = ("AIRGAP-DE",),
        eu_block_us_reach: bool = True,
    ) -> None:
        self.airgap_osi_only_regions = frozenset(airgap_osi_only_regions)
        self.eu_block_us_reach = eu_block_us_reach

    def _decide(
        self,
        t0: float,
        allowed: bool,
        resource_type: str,
        resource_id: str,
        reason_code: str,
        matched_rule: str,
        obligations: Tuple[str, ...] = (),
    ) -> PolicyDecision:
        return PolicyDecision(
            allowed=allowed,
            effect="ALLOW" if allowed else "DENY",
            resource_type=resource_type,
            resource_id=resource_id,
            reason_code=reason_code,
            matched_rule=matched_rule,
            obligations=obligations,
            eval_latency_us=(time.perf_counter() - t0) * 1e6,
        )

    def evaluate_model(
        self, claims: IdentityTokenClaims, model: ModelResource
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        if model.required_scope and model.required_scope not in claims.scopes:
            return self._decide(
                t0, False, "model", model.model_id, "MISSING_SCOPE", "model.scope_check"
            )
        if model.required_roles and not (claims.roles & model.required_roles):
            return self._decide(
                t0, False, "model", model.model_id, "INSUFFICIENT_ROLE", "model.rbac_check"
            )
        if claims.purpose not in model.allowed_purposes:
            return self._decide(
                t0, False, "model", model.model_id, "PURPOSE_MISMATCH", "model.abac_purpose"
            )
        if CLASSIFICATION_RANK[claims.data_classification] > CLASSIFICATION_RANK[model.max_classification]:
            return self._decide(
                t0, False, "model", model.model_id, "CLASSIFICATION_EXCEEDS_MODEL_CEILING", "model.abac_classification"
            )
        # Sovereignty & residency guard: EU_RESTRICTED must remain in EU without US compulsion reach
        # unless explicitly exempted; CLINICAL_PHI must remain in AIRGAP-DE on OSI-licensed weights.
        if claims.data_classification == "EU_RESTRICTED":
            if model.region != "EU":
                return self._decide(
                    t0, False, "model", model.model_id, "EU_RESIDENCY_VIOLATION", "model.sovereignty_eu_region"
                )
            if self.eu_block_us_reach and model.us_jurisdiction_reach:
                return self._decide(
                    t0, False, "model", model.model_id, "EU_US_COMPULSION_BLOCKED", "model.sovereignty_no_us_reach"
                )
        if claims.data_classification == "CLINICAL_PHI":
            if model.region not in self.airgap_osi_only_regions:
                return self._decide(
                    t0, False, "model", model.model_id, "AIRGAP_RESIDENCY_VIOLATION", "model.sovereignty_airgap"
                )
            if not model.osi_licensed:
                return self._decide(
                    t0, False, "model", model.model_id, "AIRGAP_NON_OSI_LICENCE_BLOCKED", "model.airgap_osi_rule"
                )
        obligations = ("audit_log:metadata_only", f"prefix_cache_salt:{claims.tenant_id}")
        return self._decide(
            t0, True, "model", model.model_id, "ALLOWED", "model.allow", obligations=obligations
        )

    def evaluate_lora(
        self, claims: IdentityTokenClaims, adapter: LoRAAdapterResource
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        if adapter.required_scope and adapter.required_scope not in claims.scopes:
            return self._decide(
                t0, False, "lora", adapter.adapter_id, "MISSING_LORA_SCOPE", "lora.scope_check"
            )
        if claims.tenant_id not in adapter.allowed_tenants:
            return self._decide(
                t0, False, "lora", adapter.adapter_id, "CROSS_TENANT_LORA_DENIED", "lora.tenant_isolation"
            )
        if adapter.required_roles and not (claims.roles & adapter.required_roles):
            return self._decide(
                t0, False, "lora", adapter.adapter_id, "INSUFFICIENT_ROLE", "lora.rbac_check"
            )
        if claims.purpose not in adapter.allowed_purposes:
            return self._decide(
                t0, False, "lora", adapter.adapter_id, "PURPOSE_MISMATCH", "lora.abac_purpose"
            )
        if CLASSIFICATION_RANK[claims.data_classification] > CLASSIFICATION_RANK[adapter.max_classification]:
            return self._decide(
                t0, False, "lora", adapter.adapter_id, "CLASSIFICATION_EXCEEDS_LORA_CEILING", "lora.abac_classification"
            )
        return self._decide(
            t0,
            True,
            "lora",
            adapter.adapter_id,
            "ALLOWED",
            "lora.allow",
            obligations=(f"lora_tenant_binding:{adapter.owner_tenant_id}",),
        )

    def evaluate_document_acl(
        self,
        claims: IdentityTokenClaims,
        chunk: DocumentChunk,
        now: Optional[float] = None,
        enforce_live_revocation: bool = True,
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        ts = time.time() if now is None else float(now)

        # Explicit deny always wins.
        if claims.sub in chunk.deny_principals:
            return self._decide(
                t0, False, "document", chunk.chunk_id, "EXPLICIT_PRINCIPAL_DENY", "rag.explicit_deny"
            )
        # Strict tenant partition.
        if chunk.tenant_id != claims.tenant_id:
            return self._decide(
                t0, False, "document", chunk.chunk_id, "CROSS_TENANT_DOC_DENIED", "rag.tenant_isolation"
            )
        # Classification clearance: request token clearance must dominate chunk classification.
        if CLASSIFICATION_RANK[chunk.classification] > CLASSIFICATION_RANK[claims.data_classification]:
            return self._decide(
                t0, False, "document", chunk.chunk_id, "INSUFFICIENT_CLEARANCE", "rag.classification_ceiling"
            )
        # Region constraint.
        if chunk.region != claims.region:
            return self._decide(
                t0, False, "document", chunk.chunk_id, "REGION_MISMATCH", "rag.region_boundary"
            )
        # Live revocation check vs stale index metadata.
        if enforce_live_revocation and chunk.acl_revoked_at is not None and ts >= chunk.acl_revoked_at:
            return self._decide(
                t0, False, "document", chunk.chunk_id, "ACL_REVOKED_LIVE", "rag.live_acl_revocation"
            )
        # Principal or group membership match.
        principal_ok = claims.sub in chunk.allowed_principals
        group_ok = bool(claims.groups & chunk.allowed_groups)
        if not (principal_ok or group_ok):
            return self._decide(
                t0, False, "document", chunk.chunk_id, "NO_PRINCIPAL_OR_GROUP_GRANT", "rag.acl_membership"
            )
        return self._decide(t0, True, "document", chunk.chunk_id, "ALLOWED", "rag.allow")

    def evaluate_mcp_tool(
        self, claims: IdentityTokenClaims, tool: MCPToolResource
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        if not tool.required_scopes.issubset(claims.scopes):
            return self._decide(
                t0, False, "mcp_tool", tool.tool_id, "MISSING_TOOL_SCOPE", "mcp.scope_check"
            )
        if claims.purpose not in tool.allowed_purposes:
            return self._decide(
                t0, False, "mcp_tool", tool.tool_id, "PURPOSE_MISMATCH", "mcp.abac_purpose"
            )
        if claims.region not in tool.allowed_regions:
            return self._decide(
                t0, False, "mcp_tool", tool.tool_id, "REGION_NOT_ALLOWED", "mcp.abac_region"
            )
        if CLASSIFICATION_RANK[claims.data_classification] > CLASSIFICATION_RANK[tool.max_classification]:
            return self._decide(
                t0, False, "mcp_tool", tool.tool_id, "CLASSIFICATION_EXCEEDS_TOOL_CEILING", "mcp.abac_classification"
            )
        if claims.is_delegated and not tool.allow_autonomous_agent:
            return self._decide(
                t0, False, "mcp_tool", tool.tool_id, "AUTONOMOUS_AGENT_FORBIDDEN", "mcp.no_autonomous_invocation"
            )
        if tool.requires_human_confirmation and not claims.human_confirmed:
            return self._decide(
                t0,
                False,
                "mcp_tool",
                tool.tool_id,
                "STEP_UP_HUMAN_CONFIRMATION_REQUIRED",
                "mcp.step_up_hitl",
            )
        obligations: Tuple[str, ...] = (
            ("mcp_audit:full_parameter_hash", f"side_effect:{tool.side_effect}")
            if tool.side_effect != "read_only"
            else ("mcp_audit:read_event",)
        )
        return self._decide(
            t0, True, "mcp_tool", tool.tool_id, "ALLOWED", "mcp.allow", obligations=obligations
        )

    def retrieve_pre_filtered(
        self,
        claims: IdentityTokenClaims,
        corpus: Sequence[DocumentChunk],
        top_k: int,
        now: Optional[float] = None,
    ) -> List[DocumentChunk]:
        """Pre-retrieval security trimming: filter corpus by ACL predicate before top-k ranking."""
        permitted = [
            c for c in corpus if self.evaluate_document_acl(claims, c, now=now).allowed
        ]
        permitted.sort(key=lambda c: c.relevance_score, reverse=True)
        return permitted[:top_k]

    def retrieve_post_filtered(
        self,
        claims: IdentityTokenClaims,
        corpus: Sequence[DocumentChunk],
        top_k: int,
        now: Optional[float] = None,
    ) -> Tuple[List[DocumentChunk], int]:
        """Post-retrieval filtering (anti-pattern): rank global top-k first, then discard unauthorised."""
        ranked = sorted(corpus, key=lambda c: c.relevance_score, reverse=True)[:top_k]
        permitted = [
            c for c in ranked if self.evaluate_document_acl(claims, c, now=now).allowed
        ]
        dropped_count = len(ranked) - len(permitted)
        return permitted, dropped_count


@dataclass(frozen=True)
class PostFilterRecallMetrics:
    """Analytical post-retrieval ACL recall collapse and over-fetch multiplier metrics."""

    alpha: float
    k: int
    relevance_odds_ratio: float
    p_auth: float
    expected_surviving: float
    empty_context_prob: float
    prob_at_least_target: float
    target_min_chunks: int
    required_overfetch_k_99: int
    overfetch_multiplier_99: float


def _binom_pmf(n: int, r: int, p: float) -> float:
    if r < 0 or r > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if r == 0 else 0.0
    if p >= 1.0:
        return 1.0 if r == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)
    log_val = log_c + r * math.log(p) + (n - r) * math.log(1.0 - p)
    return math.exp(log_val)


def _binom_tail_at_least(n: int, target: int, p: float) -> float:
    if target <= 0:
        return 1.0
    if target > n:
        return 0.0
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    # Compute complement P(X < target) when target <= n / 2 for numerical speed & stability.
    if target <= n // 2:
        cdf_below = sum(_binom_pmf(n, r, p) for r in range(0, target))
        return max(0.0, min(1.0, 1.0 - cdf_below))
    return max(0.0, min(1.0, sum(_binom_pmf(n, r, p) for r in range(target, n + 1))))


def post_filter_recall_metrics(
    alpha: float,
    k: int,
    relevance_odds_ratio: float = 1.0,
    target_min_chunks: int = 5,
    confidence: float = 0.99,
) -> PostFilterRecallMetrics:
    """Compute exact recall collapse when applying ACL filtering after global top-k retrieval.

    Parameters
    ----------
    alpha : float
        Fraction of the shared vector corpus authorised for the requesting user (0 < alpha <= 1).
    k : int
        Nominal top-k retrieval budget.
    relevance_odds_ratio : float
        Odds ratio ``rho >= 1`` capturing how much more likely a user's own
        documents are to match their query relative to background corpus chunks.
    target_min_chunks : int
        Minimum authorised chunks required to answer the query without starvation.
    confidence : float
        Target probability ``1 - delta`` (default 0.99) that at least
        ``target_min_chunks`` survive post-filtering.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if k <= 0:
        raise ValueError("k must be positive")
    if relevance_odds_ratio <= 0.0:
        raise ValueError("relevance_odds_ratio must be positive")

    p_auth = (alpha * relevance_odds_ratio) / (alpha * relevance_odds_ratio + (1.0 - alpha))
    expected_surviving = k * p_auth
    empty_prob = (1.0 - p_auth) ** k
    prob_target = _binom_tail_at_least(k, target_min_chunks, p_auth)

    # Search minimal over-fetch size K* achieving confidence >= target.
    k_star = max(k, target_min_chunks)
    max_search = 10000
    while k_star < max_search and _binom_tail_at_least(k_star, target_min_chunks, p_auth) < confidence:
        # Use normal-approximation jump when far away to keep CPU time O(1)
        if k_star * p_auth < target_min_chunks:
            k_star = max(k_star + 1, int(math.ceil(target_min_chunks / p_auth)))
        else:
            k_star += 1

    return PostFilterRecallMetrics(
        alpha=alpha,
        k=k,
        relevance_odds_ratio=relevance_odds_ratio,
        p_auth=p_auth,
        expected_surviving=expected_surviving,
        empty_context_prob=empty_prob,
        prob_at_least_target=prob_target,
        target_min_chunks=target_min_chunks,
        required_overfetch_k_99=k_star,
        overfetch_multiplier_99=k_star / float(k),
    )


@dataclass(frozen=True)
class ACLStalenessMetrics:
    """Analytical risk metrics for asynchronous ACL sync lag in vector indexes."""

    sync_interval_s: float
    mean_exposure_window_s: float
    max_exposure_window_s: float
    expected_stale_reads_per_year: float
    prob_at_least_one_stale_read_per_year: float


def acl_staleness_exposure(
    revocations_per_day: float,
    sync_interval_s: float,
    queries_against_revoked_doc_per_day: float,
) -> ACLStalenessMetrics:
    """Model stale-ACL unauthorised retrieval exposure under periodic batch sync.

    A revocation arriving uniformly at random within a sync period of length
    ``T_sync`` remains unreflected in the vector index for mean duration
    ``T_sync / 2`` and worst-case duration ``T_sync``.
    """
    if sync_interval_s < 0 or revocations_per_day < 0 or queries_against_revoked_doc_per_day < 0:
        raise ValueError("Rates and intervals must be non-negative")
    mean_window_s = 0.5 * sync_interval_s
    query_rate_per_s = queries_against_revoked_doc_per_day / 86400.0
    expected_per_revocation = mean_window_s * query_rate_per_s
    expected_per_year = revocations_per_day * 365.0 * expected_per_revocation
    prob_at_least_one = 1.0 - math.exp(-expected_per_year)
    return ACLStalenessMetrics(
        sync_interval_s=sync_interval_s,
        mean_exposure_window_s=mean_window_s,
        max_exposure_window_s=sync_interval_s,
        expected_stale_reads_per_year=expected_per_year,
        prob_at_least_one_stale_read_per_year=prob_at_least_one,
    )
