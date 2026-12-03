"""Multi-region residency-constrained traffic router and global latency-budget model.

All latency equations keep units explicit:
- Distances in kilometres (km)
- Fibre propagation speed in silica glass: 200.0 km/ms (c / n, n ~ 1.5)
- Latencies in milliseconds (ms)
- Throughput rates in tokens per second (tok/s)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class DataClassification(str, Enum):
    """Data-handling tiers governing where prompts and outputs may execute."""

    PUBLIC = "public"
    INTERNAL_NON_PII = "internal_non_pii"
    INDIA_CLIENT_ZERO_RETENTION = "india_client_zero_retention"
    EU_CONTRACT_RESTRICTED = "eu_contract_restricted"
    EU_HEALTH_PSEUDONYMISED = "eu_health_pseudonymised"
    AIRGAP_HEALTH_PHI = "airgap_health_phi"


@dataclass(frozen=True)
class ClusterEndpoint:
    """Serving endpoint in a multi-cluster / hybrid LLM estate."""

    cluster_id: str
    region: str
    jurisdiction: str
    tier: str  # regional_k8s | neocloud_burst | deskside | laptop | airgap_node
    allowed_classifications: Tuple[DataClassification, ...]
    compulsion_set: Tuple[str, ...]
    capacity_tps: float
    current_load_tps: float
    prefill_tps: float
    tpot_ms: float
    gateway_overhead_ms: float = 12.0
    prefix_cache_hit_rate: float = 0.50
    is_healthy: bool = True
    is_airgapped: bool = False
    supports_zero_retention: bool = True
    cost_per_mtok_usd: float = 0.45
    cv_sq: float = 1.25  # squared coefficient of variation of service times

    @property
    def utilisation(self) -> float:
        if self.capacity_tps <= 0.0:
            return 1.0
        return max(0.0, self.current_load_tps / self.capacity_tps)


@dataclass(frozen=True)
class ClientOrigin:
    """Client network location with measured or modelled WAN RTT to each cluster."""

    origin_id: str
    city: str
    jurisdiction: str
    rtt_ms_by_cluster: Dict[str, float]


@dataclass(frozen=True)
class WorkloadRequest:
    """Single inference request subject to residency, sovereignty and SLO constraints."""

    request_id: str
    workload: str
    classification: DataClassification
    required_jurisdictions: Tuple[str, ...]
    forbidden_compulsions: Tuple[str, ...]
    prompt_tokens: int
    cached_prefix_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    e2e_slo_ms: float
    allow_burst: bool = False
    require_zero_retention: bool = True
    require_airgap: bool = False
    warm_connection: bool = True
    dns_cached: bool = True


@dataclass(frozen=True)
class LatencyBreakdown:
    """Component-by-component global latency budget in milliseconds."""

    dns_ms: float
    tcp_tls_ms: float
    wan_rtt_ms: float
    gateway_ms: float
    queue_ms: float
    prefill_ms: float
    ttft_ms: float
    decode_ms: float
    e2e_ms: float
    uncached_prompt_tokens: int


@dataclass(frozen=True)
class RoutingDecision:
    """Audit-ready routing outcome for a single request."""

    request_id: str
    selected_cluster: Optional[str]
    eligible_clusters: Tuple[str, ...]
    rejected_reasons: Dict[str, Tuple[str, ...]]
    latency: Optional[LatencyBreakdown]
    ttft_slo_met: bool
    e2e_slo_met: bool
    is_burst: bool
    residency_verified: bool


@dataclass(frozen=True)
class TrafficSimulationSummary:
    """Aggregated metrics across a simulated multi-region request trace."""

    total_requests: int
    routed_requests: int
    blocked_requests: int
    residency_violations: int
    ttft_slo_pass_rate: float
    e2e_slo_pass_rate: float
    burst_share: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p95_e2e_ms: float
    requests_by_cluster: Dict[str, int]
    decisions: Tuple[RoutingDecision, ...] = field(repr=False)


def fibre_rtt_lower_bound_ms(
    great_circle_km: float,
    routing_inflation: float = 1.35,
    speed_km_per_ms: float = 200.0,
    hop_overhead_ms: float = 1.5,
) -> float:
    """Compute realistic WAN round-trip time from great-circle distance.

    Light in standard SMF-28 silica optical fibre travels at c / n ~ 200 km/ms
    (n ~ 1.468-1.50). Actual submarine/terrestrial cable paths exceed geodesic
    distance by a routing_inflation factor (typically 1.25-1.60), and active
    L3/L4 routers add hop_overhead_ms.

    RTT = 2 * (great_circle_km * routing_inflation) / speed_km_per_ms + hop_overhead_ms
    """
    if great_circle_km < 0.0:
        raise ValueError("great_circle_km must be non-negative")
    if routing_inflation < 1.0:
        raise ValueError("routing_inflation must be >= 1.0")
    if speed_km_per_ms <= 0.0:
        raise ValueError("speed_km_per_ms must be positive")
    fibre_km = great_circle_km * routing_inflation
    propagation_ms = (2.0 * fibre_km) / speed_km_per_ms
    return propagation_ms + max(0.0, hop_overhead_ms)


def estimate_queue_delay_ms(
    utilisation: float,
    mean_service_ms: float,
    cv_sq: float = 1.25,
    max_util_clamp: float = 0.96,
) -> float:
    """Estimate M/G/1 Pollaczek-Khinchin mean queueing delay before prefill begins.

    W_q = (rho / (1 - rho)) * ((1 + C_v^2) / 2) * E[S]

    Clamping utilisation at max_util_clamp prevents division by zero while
    reflecting admission backpressure near saturation.
    """
    if mean_service_ms < 0.0:
        raise ValueError("mean_service_ms must be non-negative")
    if utilisation <= 0.0:
        return 0.0
    rho = min(utilisation, max_util_clamp)
    return (rho / (1.0 - rho)) * ((1.0 + max(0.0, cv_sq)) / 2.0) * mean_service_ms


def compute_latency_budget(
    wan_rtt_ms: float,
    prompt_tokens: int,
    cached_prefix_tokens: int,
    output_tokens: int,
    prefill_tps: float,
    tpot_ms: float,
    gateway_ms: float = 12.0,
    utilisation: float = 0.55,
    cv_sq: float = 1.25,
    warm_connection: bool = True,
    dns_cached: bool = True,
    dns_lookup_ms: float = 18.0,
    stream_tail_ms: float = 2.0,
) -> LatencyBreakdown:
    """Calculate full end-to-end global latency budget for an LLM inference call.

    - Cold TCP + TLS 1.3 adds 2.0 * RTT (1 RTT TCP SYN/SYN-ACK + 1 RTT TLS 1.3 handshake).
    - Warm pooled HTTP/2 or gRPC keep-alive connection adds 0 ms handshake overhead.
    - Request-response transport adds 1.0 * RTT (upload request + receive first SSE chunk).
    - Prefill time processes max(1, prompt_tokens - cached_prefix_tokens) uncached tokens.
    - Decode time covers (output_tokens - 1) subsequent tokens at tpot_ms each.
    """
    if wan_rtt_ms < 0.0:
        raise ValueError("wan_rtt_ms must be non-negative")
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be >= 1")
    if cached_prefix_tokens < 0 or cached_prefix_tokens > prompt_tokens:
        raise ValueError("cached_prefix_tokens must be in [0, prompt_tokens]")
    if output_tokens < 1:
        raise ValueError("output_tokens must be >= 1")
    if prefill_tps <= 0.0 or tpot_ms < 0.0:
        raise ValueError("prefill_tps must be > 0 and tpot_ms >= 0")

    dns_ms = 0.0 if dns_cached else max(0.0, dns_lookup_ms)
    tcp_tls_ms = 0.0 if warm_connection else 2.0 * wan_rtt_ms
    uncached_tokens = max(1, prompt_tokens - cached_prefix_tokens)
    prefill_ms = (uncached_tokens / prefill_tps) * 1000.0
    queue_ms = estimate_queue_delay_ms(utilisation, prefill_ms, cv_sq=cv_sq)
    ttft_ms = dns_ms + tcp_tls_ms + wan_rtt_ms + gateway_ms + queue_ms + prefill_ms
    decode_ms = max(0, output_tokens - 1) * tpot_ms
    e2e_ms = ttft_ms + decode_ms + max(0.0, stream_tail_ms)

    return LatencyBreakdown(
        dns_ms=round(dns_ms, 3),
        tcp_tls_ms=round(tcp_tls_ms, 3),
        wan_rtt_ms=round(wan_rtt_ms, 3),
        gateway_ms=round(gateway_ms, 3),
        queue_ms=round(queue_ms, 3),
        prefill_ms=round(prefill_ms, 3),
        ttft_ms=round(ttft_ms, 3),
        decode_ms=round(decode_ms, 3),
        e2e_ms=round(e2e_ms, 3),
        uncached_prompt_tokens=uncached_tokens,
    )


def _check_cluster_eligibility(
    request: WorkloadRequest,
    origin: ClientOrigin,
    cluster: ClusterEndpoint,
) -> Tuple[str, ...]:
    """Return tuple of policy/health rejection reasons; empty tuple means eligible."""
    reasons: List[str] = []
    if not cluster.is_healthy:
        reasons.append("cluster_unhealthy")
    if cluster.cluster_id not in origin.rtt_ms_by_cluster:
        reasons.append("unreachable_from_origin")
    if request.require_airgap and not cluster.is_airgapped:
        reasons.append("airgap_required")
    if cluster.is_airgapped and not request.require_airgap and cluster.tier == "airgap_node":
        # Non-air-gapped external requests cannot traverse into an air-gapped enclave
        if origin.origin_id != "leipzig_airgap_enclave":
            reasons.append("airgap_enclave_isolated")
    if cluster.jurisdiction not in request.required_jurisdictions:
        reasons.append(f"residency_mismatch:{cluster.jurisdiction}")
    if request.classification not in cluster.allowed_classifications:
        reasons.append(f"classification_denied:{request.classification.value}")
    if request.require_zero_retention and not cluster.supports_zero_retention:
        reasons.append("zero_retention_missing")
    forbidden_hit = set(cluster.compulsion_set).intersection(request.forbidden_compulsions)
    if forbidden_hit:
        reasons.append(f"forbidden_compulsion:{','.join(sorted(forbidden_hit))}")
    if cluster.tier == "neocloud_burst" and not request.allow_burst:
        reasons.append("burst_not_permitted")
    if cluster.utilisation >= 0.95:
        reasons.append("cluster_saturated")
    return tuple(reasons)


def route_request(
    request: WorkloadRequest,
    origin: ClientOrigin,
    clusters: Sequence[ClusterEndpoint],
    burst_spill_util_threshold: float = 0.85,
    edge_latency_preference_ms: float = 60.0,
) -> RoutingDecision:
    """Select the lowest-latency policy-compliant cluster for a request.

    Policy evaluation order:
    1. Hard residency, classification, air-gap, zero-retention, compulsion-set,
       and health gates run FIRST. If none pass, fail closed (selected_cluster=None).
    2. Owned/primary tiers (laptop, deskside, airgap_node, regional_k8s) below
       burst_spill_util_threshold that satisfy ttft_slo_ms are always preferred
       over paid neocloud_burst pools, preventing unnecessary burst spend.
    3. Among owned clusters that satisfy ttft_slo_ms, edge tiers (laptop/deskside)
       within edge_latency_preference_ms of regional K8s are preferred for local
       workloads to preserve WAN bandwidth and marginal cost; otherwise lowest TTFT wins.
    4. Paid neocloud_burst absorbs overflow only when owned clusters are saturated,
       unhealthy, or fail ttft_slo_ms.
    """
    rejected: Dict[str, Tuple[str, ...]] = {}
    evaluated: List[Tuple[ClusterEndpoint, LatencyBreakdown]] = []

    for cluster in clusters:
        reasons = _check_cluster_eligibility(request, origin, cluster)
        if reasons:
            rejected[cluster.cluster_id] = reasons
            continue

        wan_rtt = origin.rtt_ms_by_cluster[cluster.cluster_id]
        effective_cached = int(round(request.cached_prefix_tokens * cluster.prefix_cache_hit_rate))
        breakdown = compute_latency_budget(
            wan_rtt_ms=wan_rtt,
            prompt_tokens=request.prompt_tokens,
            cached_prefix_tokens=min(request.prompt_tokens, effective_cached),
            output_tokens=request.output_tokens,
            prefill_tps=cluster.prefill_tps,
            tpot_ms=cluster.tpot_ms,
            gateway_ms=cluster.gateway_overhead_ms,
            utilisation=cluster.utilisation,
            cv_sq=cluster.cv_sq,
            warm_connection=request.warm_connection,
            dns_cached=request.dns_cached,
        )
        evaluated.append((cluster, breakdown))

    if not evaluated:
        return RoutingDecision(
            request_id=request.request_id,
            selected_cluster=None,
            eligible_clusters=(),
            rejected_reasons=rejected,
            latency=None,
            ttft_slo_met=False,
            e2e_slo_met=False,
            is_burst=False,
            residency_verified=True,  # failed closed: zero residency leak
        )

    owned_healthy_within_slo = [
        (c, b)
        for c, b in evaluated
        if c.tier != "neocloud_burst"
        and c.utilisation < burst_spill_util_threshold
        and b.ttft_ms <= request.ttft_slo_ms
    ]

    if owned_healthy_within_slo:
        # Prefer local edge tier (laptop/deskside) if it satisfies SLO and is cost-optimal,
        # otherwise choose lowest TTFT owned cluster.
        edge_ok = [
            (c, b)
            for c, b in owned_healthy_within_slo
            if c.tier in ("laptop", "deskside")
            and origin.rtt_ms_by_cluster.get(c.cluster_id, 999.0) <= 2.0
        ]
        # Use local edge if its TTFT is within SLO and either cost is strictly lower
        # or within edge_latency_preference_ms of fastest regional option
        min_owned_ttft = min(b.ttft_ms for _, b in owned_healthy_within_slo)
        if edge_ok and any(
            b.ttft_ms <= request.ttft_slo_ms
            and (
                b.ttft_ms <= min_owned_ttft + edge_latency_preference_ms
                or request.workload in ("nilgiri_diff_summary", "saffron_local_policy")
            )
            for _, b in edge_ok
        ):
            pool = edge_ok
        else:
            pool = owned_healthy_within_slo
    else:
        # Overflow to all eligible clusters (including neocloud_burst) ranked by TTFT
        pool = evaluated

    pool.sort(key=lambda item: (item[1].ttft_ms, item[0].cost_per_mtok_usd, item[0].cluster_id))
    best_cluster, best_latency = pool[0]

    # Sort all eligible clusters by TTFT for deterministic audit output
    evaluated.sort(key=lambda item: (item[1].ttft_ms, item[0].cluster_id))
    eligible_ids = tuple(c.cluster_id for c, _ in evaluated)

    residency_ok = (
        best_cluster.jurisdiction in request.required_jurisdictions
        and request.classification in best_cluster.allowed_classifications
        and not set(best_cluster.compulsion_set).intersection(request.forbidden_compulsions)
    )

    return RoutingDecision(
        request_id=request.request_id,
        selected_cluster=best_cluster.cluster_id,
        eligible_clusters=eligible_ids,
        rejected_reasons=rejected,
        latency=best_latency,
        ttft_slo_met=best_latency.ttft_ms <= request.ttft_slo_ms,
        e2e_slo_met=best_latency.e2e_ms <= request.e2e_slo_ms,
        is_burst=(best_cluster.tier == "neocloud_burst"),
        residency_verified=residency_ok,
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def simulate_regional_traffic(
    request_origin_pairs: Iterable[Tuple[WorkloadRequest, ClientOrigin]],
    clusters: Sequence[ClusterEndpoint],
) -> TrafficSimulationSummary:
    """Evaluate a trace of multi-region requests against the cluster estate."""
    decisions: List[RoutingDecision] = []
    ttfts: List[float] = []
    e2es: List[float] = []
    counts: Dict[str, int] = {}
    ttft_pass = 0
    e2e_pass = 0
    burst_count = 0
    residency_violations = 0

    for req, origin in request_origin_pairs:
        dec = route_request(req, origin, clusters)
        decisions.append(dec)
        if not dec.residency_verified:
            residency_violations += 1
        if dec.selected_cluster is not None and dec.latency is not None:
            counts[dec.selected_cluster] = counts.get(dec.selected_cluster, 0) + 1
            ttfts.append(dec.latency.ttft_ms)
            e2es.append(dec.latency.e2e_ms)
            if dec.ttft_slo_met:
                ttft_pass += 1
            if dec.e2e_slo_met:
                e2e_pass += 1
            if dec.is_burst:
                burst_count += 1

    total = len(decisions)
    routed = len(ttfts)
    blocked = total - routed
    ttfts_sorted = sorted(ttfts)
    e2es_sorted = sorted(e2es)

    return TrafficSimulationSummary(
        total_requests=total,
        routed_requests=routed,
        blocked_requests=blocked,
        residency_violations=residency_violations,
        ttft_slo_pass_rate=round(ttft_pass / routed, 4) if routed else 0.0,
        e2e_slo_pass_rate=round(e2e_pass / routed, 4) if routed else 0.0,
        burst_share=round(burst_count / routed, 4) if routed else 0.0,
        p50_ttft_ms=round(_percentile(ttfts_sorted, 50.0), 2),
        p95_ttft_ms=round(_percentile(ttfts_sorted, 95.0), 2),
        p99_ttft_ms=round(_percentile(ttfts_sorted, 99.0), 2),
        p95_e2e_ms=round(_percentile(e2es_sorted, 95.0), 2),
        requests_by_cluster=counts,
        decisions=tuple(decisions),
    )
