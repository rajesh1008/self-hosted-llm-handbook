"""Capstone 2 (Unit 105): Nilgiri Labs Team Box reference architecture package.

Implements deterministic models, simulators, security/ACL verifiers, TCO payback
calculators, and zero-SRE runbook diagnostics for Reference Architectures 4-6
(shared desk-side AI server, project-ACL team RAG, and governed coding agent)
uniting Frameworks 1-5 on a 128 GB unified-memory server.

All company facts (Nilgiri Labs, Coimbatore) and hardware/pricing schedules are
synthetic planning artefacts labelled SIMULATED (Tier T0) unless verified by
live CPU execution (EXECUTED — PASS (Tier T0 CPU)).
"""

from .residency import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    HardwareSpec,
    ModelSpec,
    ResidencyComponent,
    ResidencyPlanResult,
    ConcurrencySimResult,
    NILGIRI_MAC_STUDIO_M5_MAX,
    NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL,
    build_residency_plans,
    evaluate_residency_plan,
    kv_cache_bytes_per_token,
    moe_active_weight_fraction,
    simulate_six_user_concurrency,
    analytical_mg1_wait_s,
    gb_to_gib,
    gib_to_gb,
)
from .gateway_rag import (
    GatewayConfig,
    GatewayAuditResult,
    RagDocument,
    RagQueryResult,
    AgentToolRequest,
    AgentDecision,
    UsageLedger,
    audit_gateway_config,
    TeamRagIndex,
    GovernedAgentPolicy,
    build_nilgiri_corpus,
)
from .economics import (
    BomItem,
    WorkloadLine,
    PaybackResult,
    SensitivityPoint,
    NILGIRI_BASELINE_API_USD,
    INR_PER_USD,
    LOADED_FTE_USD_MONTH,
    nilgiri_turnkey_bom,
    nilgiri_workload_portfolio,
    compute_payback,
    run_tco_sensitivity,
)
from .runbook import (
    BackupArtifactSpec,
    BackupVerificationResult,
    DrScenarioResult,
    verify_backup_manifest,
    simulate_ups_holdup,
    simulate_dr_scenarios,
    run_live_sqlite_backup_drill,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "HardwareSpec",
    "ModelSpec",
    "ResidencyComponent",
    "ResidencyPlanResult",
    "ConcurrencySimResult",
    "NILGIRI_MAC_STUDIO_M5_MAX",
    "NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL",
    "build_residency_plans",
    "evaluate_residency_plan",
    "kv_cache_bytes_per_token",
    "moe_active_weight_fraction",
    "simulate_six_user_concurrency",
    "analytical_mg1_wait_s",
    "gb_to_gib",
    "gib_to_gb",
    "GatewayConfig",
    "GatewayAuditResult",
    "RagDocument",
    "RagQueryResult",
    "AgentToolRequest",
    "AgentDecision",
    "UsageLedger",
    "audit_gateway_config",
    "TeamRagIndex",
    "GovernedAgentPolicy",
    "build_nilgiri_corpus",
    "BomItem",
    "WorkloadLine",
    "PaybackResult",
    "SensitivityPoint",
    "NILGIRI_BASELINE_API_USD",
    "INR_PER_USD",
    "LOADED_FTE_USD_MONTH",
    "nilgiri_turnkey_bom",
    "nilgiri_workload_portfolio",
    "compute_payback",
    "run_tco_sensitivity",
    "BackupArtifactSpec",
    "BackupVerificationResult",
    "DrScenarioResult",
    "verify_backup_manifest",
    "simulate_ups_holdup",
    "simulate_dr_scenarios",
    "run_live_sqlite_backup_drill",
]
