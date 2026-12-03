"""Single-node LLM benchmarking methodology, simulation, statistical analysis, and provenance.

Companion package for Unit 41 (Benchmarking a single node) of
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
"""

from .analysis import (
    BootstrapCI,
    GoodputEnvelope,
    SweepPoint,
    WarmupDetectionResult,
    binomial_quantile_ci_ranks,
    bootstrap_percentile_ci,
    detect_warmup_steady_state,
    evaluate_goodput_sweep,
)
from .provenance import (
    BenchmarkReport,
    EnergySummary,
    GateValidationResult,
    GoodputSummary,
    HardwareSpec,
    SoftwareStackSpec,
    WorkloadSpec,
    build_guidellm_sweep_spec,
    build_vllm_bench_command,
    validate_report_for_gate,
    verify_reproducibility,
)
from .simulator import (
    NodeHardwareProfile,
    PauseEvent,
    RequestTrace,
    SLOSpec,
    SimulationRun,
    WorkloadDistribution,
    correct_coordinated_omission,
    nilgiri_deskside_profile,
    saffron_h100_profile,
    saffron_interactive_workload,
    simulate_closed_loop,
    simulate_open_loop,
    synthetic_100_100_workload,
)

__all__ = [
    "BenchmarkReport",
    "BootstrapCI",
    "EnergySummary",
    "GateValidationResult",
    "GoodputEnvelope",
    "GoodputSummary",
    "HardwareSpec",
    "NodeHardwareProfile",
    "PauseEvent",
    "RequestTrace",
    "SLOSpec",
    "SimulationRun",
    "SoftwareStackSpec",
    "SweepPoint",
    "WarmupDetectionResult",
    "WorkloadDistribution",
    "WorkloadSpec",
    "binomial_quantile_ci_ranks",
    "bootstrap_percentile_ci",
    "build_guidellm_sweep_spec",
    "build_vllm_bench_command",
    "correct_coordinated_omission",
    "detect_warmup_steady_state",
    "evaluate_goodput_sweep",
    "nilgiri_deskside_profile",
    "saffron_h100_profile",
    "saffron_interactive_workload",
    "simulate_closed_loop",
    "simulate_open_loop",
    "synthetic_100_100_workload",
    "validate_report_for_gate",
    "verify_reproducibility",
]
