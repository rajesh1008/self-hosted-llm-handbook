"""llm-d well-lit paths: architectural evaluator, simulators, and manifest validator.

Companion Python package for Unit 76 (Chapter 19.5) of
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
"""

from .paths import (
    AdoptionDecision,
    ClusterFabric,
    ModelArchitecture,
    PathEvaluation,
    WorkloadProfile,
    WIDE_EP_DEFAULT_MODELS,
    compute_kv_bytes_per_token,
    compute_kv_payload,
    compute_nixl_handoff_ms,
    compute_wide_ep_metrics,
    evaluate_all_paths,
    recommend_well_lit_path,
)
from .simulator import (
    FlowControlConfig,
    FlowControlMetrics,
    PDSimConfig,
    PDSimResult,
    RoutingMetrics,
    RoutingPolicyConfig,
    TenantSpec,
    simulate_flow_control,
    simulate_pd_vs_colocated,
    simulate_prefix_routing,
)
from .validator import (
    ManifestFinding,
    ValidationReport,
    build_reference_manifests,
    validate_llmd_manifests,
)

__all__ = [
    "AdoptionDecision",
    "ClusterFabric",
    "FlowControlConfig",
    "FlowControlMetrics",
    "ManifestFinding",
    "ModelArchitecture",
    "PDSimConfig",
    "PDSimResult",
    "PathEvaluation",
    "RoutingMetrics",
    "RoutingPolicyConfig",
    "TenantSpec",
    "ValidationReport",
    "WIDE_EP_DEFAULT_MODELS",
    "WorkloadProfile",
    "build_reference_manifests",
    "compute_kv_bytes_per_token",
    "compute_kv_payload",
    "compute_nixl_handoff_ms",
    "compute_wide_ep_metrics",
    "evaluate_all_paths",
    "recommend_well_lit_path",
    "simulate_flow_control",
    "simulate_pd_vs_colocated",
    "simulate_prefix_routing",
    "validate_llmd_manifests",
]
