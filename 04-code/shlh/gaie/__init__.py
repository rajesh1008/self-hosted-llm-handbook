"""Gateway API Inference Extension (GAIE) routing simulator, scorer, and manifest linter.

Companion Python package for Chapter 75 (Consolidated Chapter 19.4:
Inference-aware routing with the Gateway API Inference Extension).
"""

from .manifests import (
    LintFinding,
    ObjectiveSpec,
    PoolManifestSpec,
    build_gaie_manifests,
    lint_gaie_manifests,
    lint_gaie_yaml,
    render_gaie_yaml,
)
from .models import (
    CriticalityTier,
    EPPConfig,
    InferenceRequest,
    PodTelemetry,
    ReplicaSpec,
    compute_composite_score,
    effective_cluster_kv_capacity,
    heterogeneous_work_ratio,
    is_pod_saturated_for_tier,
    kv_memory_bytes,
    multi_turn_unique_replicas_visited,
    random_routing_prefix_hit_prob,
    score_candidates,
)
from .simulator import (
    RequestOutcome,
    SimulationSummary,
    generate_saffron_workload,
    simulate_cluster,
)

__all__ = [
    "CriticalityTier",
    "EPPConfig",
    "InferenceRequest",
    "LintFinding",
    "ObjectiveSpec",
    "PodTelemetry",
    "PoolManifestSpec",
    "ReplicaSpec",
    "RequestOutcome",
    "SimulationSummary",
    "build_gaie_manifests",
    "compute_composite_score",
    "effective_cluster_kv_capacity",
    "generate_saffron_workload",
    "heterogeneous_work_ratio",
    "is_pod_saturated_for_tier",
    "kv_memory_bytes",
    "lint_gaie_manifests",
    "lint_gaie_yaml",
    "multi_turn_unique_replicas_visited",
    "random_routing_prefix_hit_prob",
    "render_gaie_yaml",
    "score_candidates",
    "simulate_cluster",
]
