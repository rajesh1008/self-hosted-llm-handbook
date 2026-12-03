"""Local model comparison harness, bootstrap statistics, diagnostics and drift gates.

Companion package for Unit 19 (Comparing models locally and fixing what breaks)
of *The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
"""

from .diagnostics import (
    DiagnosticFinding,
    DriftItem,
    DriftReport,
    TelemetrySnapshot,
    detect_drift,
    diagnose_telemetry,
)
from .harness import (
    DEC_GB,
    GIB,
    BenchmarkSummary,
    HardwareProfile,
    LocalRunProfile,
    ProvenanceRecord,
    RunSample,
    compute_working_set_gib,
    effective_bandwidth_gbs,
    simulate_benchmark_series,
    simulate_thermal_trajectory,
    task_normalised_throughput,
)
from .stats import (
    BootstrapComparison,
    SeriesSummary,
    paired_bootstrap_ci,
    required_paired_samples,
    summarise_series,
)

__all__ = [
    "DEC_GB",
    "GIB",
    "BenchmarkSummary",
    "BootstrapComparison",
    "DiagnosticFinding",
    "DriftItem",
    "DriftReport",
    "HardwareProfile",
    "LocalRunProfile",
    "ProvenanceRecord",
    "RunSample",
    "SeriesSummary",
    "TelemetrySnapshot",
    "compute_working_set_gib",
    "detect_drift",
    "diagnose_telemetry",
    "effective_bandwidth_gbs",
    "paired_bootstrap_ci",
    "required_paired_samples",
    "simulate_benchmark_series",
    "simulate_thermal_trajectory",
    "summarise_series",
    "task_normalised_throughput",
]
