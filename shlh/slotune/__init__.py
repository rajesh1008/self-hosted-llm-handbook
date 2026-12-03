"""SLO-driven inference-server tuning engine for Unit 42.

Provides:
- Coupled physical performance model for vLLM / SGLang serving flags
  (gpu-memory-utilization, max-num-seqs, max-num-batched-tokens, chunked prefill,
  KV block size, automatic prefix caching, CUDA graph capture, FP8 KV cache,
  speculative decoding, and tensor-parallelism crossover).
- Preemption-thrash and ITL-jitter telemetry diagnostics.
- Pareto-optimal profile search, version-pinned YAML/CLI profile generation,
  and automated regression-gate diff checking.
"""

from shlh.slotune.diagnostics import (
    DiagnosticFinding,
    DiagnosisReport,
    TelemetrySnapshot,
    diagnose_telemetry,
    snapshot_from_simulation,
)
from shlh.slotune.model import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    HardwareSpec,
    ModelSpec,
    SLOContract,
    ServerFlags,
    SimulationResult,
    TPCrossoverRow,
    WorkloadProfile,
    aldermoor_hardware_and_model,
    aldermoor_workload_and_slo,
    compute_vram_partition,
    evaluate_config,
    evaluate_tp_crossover,
    saffron_hardware_and_model,
    saffron_workloads_and_slos,
)
from shlh.slotune.optimizer import (
    ParetoResult,
    ProfileDiff,
    RegressionGateResult,
    VersionedProfile,
    build_versioned_profile,
    check_regression_gate,
    compute_profile_fingerprint,
    diff_profiles,
    oat_sensitivity_sweep,
    render_profile_yaml,
    render_sglang_cli,
    render_vllm_cli,
    search_pareto_profiles,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "HardwareSpec",
    "ModelSpec",
    "WorkloadProfile",
    "SLOContract",
    "ServerFlags",
    "SimulationResult",
    "TPCrossoverRow",
    "compute_vram_partition",
    "evaluate_config",
    "evaluate_tp_crossover",
    "saffron_hardware_and_model",
    "saffron_workloads_and_slos",
    "aldermoor_hardware_and_model",
    "aldermoor_workload_and_slo",
    "TelemetrySnapshot",
    "DiagnosticFinding",
    "DiagnosisReport",
    "snapshot_from_simulation",
    "diagnose_telemetry",
    "ParetoResult",
    "VersionedProfile",
    "RegressionGateResult",
    "ProfileDiff",
    "search_pareto_profiles",
    "oat_sensitivity_sweep",
    "compute_profile_fingerprint",
    "build_versioned_profile",
    "render_profile_yaml",
    "render_vllm_cli",
    "render_sglang_cli",
    "check_regression_gate",
    "diff_profiles",
]
