"""Provider portability, IaC linting, security readiness, and network/storage sizing
for self-hosted LLM Kubernetes clusters (Unit 80 / Consolidated Ch. 20.3-20.4, E5.13).

All default pricing, quota lead-time, and case-study parameters are synthetic planning
assumptions anchored to late-2026 public list-price bands and the handbook's fictional
running cases (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH).
"""

from .providers import (
    HostingTier,
    ProviderProfile,
    ClusterDemand,
    TCOBreakdown,
    PortabilityAssessment,
    PROVIDERS,
    calculate_provider_tco,
    assess_portability,
    compare_providers,
)
from .hcl_linter import (
    Severity,
    LintFinding,
    LayerGraphResult,
    lint_hcl_source,
    lint_hcl_project,
    validate_layer_dag,
)
from .security_audit import (
    DriftSimulation,
    CertRotationAnalysis,
    SecretsControlState,
    ReadinessReport,
    simulate_configuration_drift,
    analyse_cert_rotation,
    audit_cluster_readiness,
)
from .net_storage import (
    FabricSpec,
    StorageTierSpec,
    TransferEstimate,
    ColdStartEstimate,
    CIDRPlan,
    FABRICS,
    STORAGE_TIERS,
    decimal_gb_to_binary_gib,
    binary_gib_to_decimal_gb,
    gbps_to_gb_per_s,
    gbps_to_gib_per_s,
    estimate_kv_transfer,
    estimate_allreduce_step,
    estimate_model_cold_start,
    raid0_annual_failure_prob,
    plan_vpc_cidr,
)

__all__ = [
    "HostingTier",
    "ProviderProfile",
    "ClusterDemand",
    "TCOBreakdown",
    "PortabilityAssessment",
    "PROVIDERS",
    "calculate_provider_tco",
    "assess_portability",
    "compare_providers",
    "Severity",
    "LintFinding",
    "LayerGraphResult",
    "lint_hcl_source",
    "lint_hcl_project",
    "validate_layer_dag",
    "DriftSimulation",
    "CertRotationAnalysis",
    "SecretsControlState",
    "ReadinessReport",
    "simulate_configuration_drift",
    "analyse_cert_rotation",
    "audit_cluster_readiness",
    "FabricSpec",
    "StorageTierSpec",
    "TransferEstimate",
    "ColdStartEstimate",
    "CIDRPlan",
    "FABRICS",
    "STORAGE_TIERS",
    "decimal_gb_to_binary_gib",
    "binary_gib_to_decimal_gb",
    "gbps_to_gb_per_s",
    "gbps_to_gib_per_s",
    "estimate_kv_transfer",
    "estimate_allreduce_step",
    "estimate_model_cold_start",
    "raid0_annual_failure_prob",
    "plan_vpc_cidr",
]
