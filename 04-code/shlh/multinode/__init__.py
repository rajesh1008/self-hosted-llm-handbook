"""Multi-GPU and multi-node LLM serving models, validators, and calculators (Unit 49).

Implements deterministic Tier T0 CPU models for:
- Physical interconnect hierarchy and GPU/NIC topology + NCCL affinity auditing
- Collective communication latency, busbw/algbw efficiency, tail-latency amplification,
  and distributed weight-loading cold-start budgets
- Failure blast-radius, watchdog timeout impact, and replica/cluster availability
"""

from shlh.multinode.topology import (
    INTERCONNECT_CATALOG,
    InterconnectSpec,
    NCCLAuditFinding,
    NCCLAuditReport,
    TopologyMatrix,
    audit_nccl_config,
    gbps_to_gb_per_s,
    gb_to_gib,
    gib_to_gb,
    parse_nvidia_smi_topo,
    validate_topology,
    aldermoor_h100_topo_text,
    aldermoor_degraded_topo_text,
    saffron_rail_aligned_topo_text,
    saffron_misaligned_topo_text,
)
from shlh.multinode.collectives import (
    MODEL_PROFILES,
    STORAGE_TIERS,
    CollectiveResult,
    ColdStartBreakdown,
    DecodeOverheadResult,
    ModelCommProfile,
    StorageTierSpec,
    allreduce_busbw_factor,
    compound_stall_probability,
    model_allreduce,
    model_cold_start,
    model_decode_step_comm,
    model_hierarchical_allreduce,
    model_pp_stage_transfer,
)
from shlh.multinode.reliability import (
    ClusterLayout,
    FailureModelParams,
    ReliabilityReport,
    WatchdogComparison,
    compare_watchdog_configs,
    evaluate_cluster_reliability,
)

__all__ = [
    "INTERCONNECT_CATALOG",
    "InterconnectSpec",
    "NCCLAuditFinding",
    "NCCLAuditReport",
    "TopologyMatrix",
    "audit_nccl_config",
    "gbps_to_gb_per_s",
    "gb_to_gib",
    "gib_to_gb",
    "parse_nvidia_smi_topo",
    "validate_topology",
    "aldermoor_h100_topo_text",
    "aldermoor_degraded_topo_text",
    "saffron_rail_aligned_topo_text",
    "saffron_misaligned_topo_text",
    "MODEL_PROFILES",
    "STORAGE_TIERS",
    "CollectiveResult",
    "ColdStartBreakdown",
    "DecodeOverheadResult",
    "ModelCommProfile",
    "StorageTierSpec",
    "allreduce_busbw_factor",
    "compound_stall_probability",
    "model_allreduce",
    "model_cold_start",
    "model_decode_step_comm",
    "model_hierarchical_allreduce",
    "model_pp_stage_transfer",
    "ClusterLayout",
    "FailureModelParams",
    "ReliabilityReport",
    "WatchdogComparison",
    "compare_watchdog_configs",
    "evaluate_cluster_reliability",
]
