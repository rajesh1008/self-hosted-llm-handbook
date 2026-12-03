"""Unit 35 companion package: production vLLM endpoint validation, log reconciliation, and SSE conformance."""
from __future__ import annotations

from shlh.vllmserve.config import (
    CUDA_MIN_LINUX_DRIVER,
    GPU_COMPUTE_CAPABILITY,
    ConfigValidationReport,
    EconomicsComparison,
    ValidationFinding,
    VllmServeConfig,
    estimate_cuda_graph_capture_bytes,
    evaluate_dedicated_vllm_vs_serverless,
    parse_version_pair,
    render_cli_args,
    render_yaml_config,
    validate_vllm_config,
)
from shlh.vllmserve.logparse import (
    ProbeHealthDiagnosis,
    StartupReconciliation,
    VllmStartupTelemetry,
    diagnose_health_and_metrics,
    parse_prometheus_metrics,
    parse_vllm_startup_log,
    reconcile_startup_log_with_framework4,
)
from shlh.vllmserve.sse_client import (
    ConformanceCheckResult,
    IncrementalSSEParser,
    LoopbackVllmServer,
    SSEEvent,
    SSEStreamSummary,
    consume_openai_sse_chunks,
    run_api_conformance_suite,
)

__all__ = [
    "CUDA_MIN_LINUX_DRIVER",
    "GPU_COMPUTE_CAPABILITY",
    "ConfigValidationReport",
    "ConformanceCheckResult",
    "EconomicsComparison",
    "IncrementalSSEParser",
    "LoopbackVllmServer",
    "ProbeHealthDiagnosis",
    "SSEEvent",
    "SSEStreamSummary",
    "StartupReconciliation",
    "ValidationFinding",
    "VllmServeConfig",
    "VllmStartupTelemetry",
    "consume_openai_sse_chunks",
    "diagnose_health_and_metrics",
    "estimate_cuda_graph_capture_bytes",
    "evaluate_dedicated_vllm_vs_serverless",
    "parse_prometheus_metrics",
    "parse_version_pair",
    "parse_vllm_startup_log",
    "reconcile_startup_log_with_framework4",
    "render_cli_args",
    "render_yaml_config",
    "run_api_conformance_suite",
    "validate_vllm_config",
]
