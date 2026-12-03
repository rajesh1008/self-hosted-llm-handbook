"""Companion package for Unit 78: Autoscaling language models on Kubernetes.

Exports first-principles signal models, cold-start lag and control-theory
stability calculators, the discrete-time queueing + cold-start autoscaler
simulator, oscillation diagnostics, scale-to-zero break-even economics, and
the KEDA ScaledObject generator and static stability validator.
"""

from shlh.k8sscale.economics import (
    BreakEvenResult,
    PoissonOffPeakAnalysis,
    ScaleToZeroParams,
    compute_scale_to_zero_breakeven,
    default_scale_to_zero_scenarios,
    evaluate_poisson_scale_to_zero,
)
from shlh.k8sscale.keda import (
    KedaLlmSpec,
    ValidationFinding,
    ValidationReport,
    build_keda_scaledobject_dict,
    render_keda_scaledobject_yaml,
    validate_keda_scaledobject,
)
from shlh.k8sscale.signals import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    BYTES_PER_KIB,
    BYTES_PER_MIB,
    BYTES_PER_TB,
    ColdStartBudget,
    CompositeTargets,
    ControlLoopStability,
    GPUHardwareSpec,
    H100_SXM5,
    ModelServingSpec,
    SAFFRON_32B_FP8,
    SignalSnapshot,
    analyse_control_loop_stability,
    compute_composite_pressure,
    evaluate_signals_at_state,
    sweep_concurrency_signals,
)
from shlh.k8sscale.simulator import (
    ControllerConfig,
    OscillationReport,
    SimulationTrace,
    WorkloadConfig,
    analyze_oscillation,
    default_saffron_controllers,
    generate_saffron_diurnal_traffic,
    simulate_autoscaler,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "BYTES_PER_KIB",
    "BYTES_PER_MIB",
    "BYTES_PER_TB",
    "BreakEvenResult",
    "ColdStartBudget",
    "CompositeTargets",
    "ControlLoopStability",
    "ControllerConfig",
    "GPUHardwareSpec",
    "H100_SXM5",
    "KedaLlmSpec",
    "ModelServingSpec",
    "OscillationReport",
    "PoissonOffPeakAnalysis",
    "SAFFRON_32B_FP8",
    "ScaleToZeroParams",
    "SignalSnapshot",
    "SimulationTrace",
    "ValidationFinding",
    "ValidationReport",
    "WorkloadConfig",
    "analyse_control_loop_stability",
    "analyze_oscillation",
    "build_keda_scaledobject_dict",
    "compute_composite_pressure",
    "compute_scale_to_zero_breakeven",
    "default_saffron_controllers",
    "default_scale_to_zero_scenarios",
    "evaluate_poisson_scale_to_zero",
    "evaluate_signals_at_state",
    "generate_saffron_diurnal_traffic",
    "render_keda_scaledobject_yaml",
    "simulate_autoscaler",
    "sweep_concurrency_signals",
    "validate_keda_scaledobject",
]
