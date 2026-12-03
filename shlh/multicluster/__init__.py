"""Multi-cluster, multi-region and hybrid LLM estate engineering toolkit (Unit 79).

Provides deterministic, CPU-executable (Tier T0) models for:
1. Residency-constrained multi-region traffic routing and global latency-budget arithmetic.
2. N+1 cross-region failover capacity sizing (including cold prefix-cache surge) and
   burst-to-neocloud TCO/SLO break-even analysis.
3. Cross-cluster and hybrid-fleet (Kubernetes, neocloud, desk-side, laptop, air-gap)
   OCI digest, tokenizer, chat-template, LoRA, and inference-config drift auditing.
"""

from shlh.multicluster.routing import (
    ClientOrigin,
    ClusterEndpoint,
    DataClassification,
    LatencyBreakdown,
    RoutingDecision,
    TrafficSimulationSummary,
    WorkloadRequest,
    compute_latency_budget,
    estimate_queue_delay_ms,
    fibre_rtt_lower_bound_ms,
    route_request,
    simulate_regional_traffic,
)
from shlh.multicluster.capacity import (
    BurstEconomicsInput,
    BurstEconomicsResult,
    FailoverSizingResult,
    FailoverTimelinePoint,
    RegionLoadProfile,
    analyse_burst_economics,
    cold_cache_prefill_multiplier,
    simulate_failover_event,
    size_n_plus_1_regions,
    symmetric_n_plus_1_overhead_ratio,
)
from shlh.multicluster.drift import (
    ArtifactBundle,
    AuditReport,
    DriftFinding,
    EstateNode,
    PromotionWave,
    TransferBudget,
    audit_estate_drift,
    check_storage_transfer_budget,
    compute_bundle_manifest_digest,
    plan_promotion_waves,
)

__all__ = [
    "ArtifactBundle",
    "AuditReport",
    "BurstEconomicsInput",
    "BurstEconomicsResult",
    "ClientOrigin",
    "ClusterEndpoint",
    "DataClassification",
    "DriftFinding",
    "EstateNode",
    "FailoverSizingResult",
    "FailoverTimelinePoint",
    "LatencyBreakdown",
    "PromotionWave",
    "RegionLoadProfile",
    "RoutingDecision",
    "TrafficSimulationSummary",
    "TransferBudget",
    "WorkloadRequest",
    "analyse_burst_economics",
    "audit_estate_drift",
    "check_storage_transfer_budget",
    "cold_cache_prefill_multiplier",
    "compute_bundle_manifest_digest",
    "compute_latency_budget",
    "estimate_queue_delay_ms",
    "fibre_rtt_lower_bound_ms",
    "plan_promotion_waves",
    "route_request",
    "simulate_failover_event",
    "simulate_regional_traffic",
    "size_n_plus_1_regions",
    "symmetric_n_plus_1_overhead_ratio",
]
