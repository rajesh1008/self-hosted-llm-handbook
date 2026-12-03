"""Long-context serving physics, KV-cache quantisation, RoPE/YaRN extension, and RULER diagnostics.

Companion package for Unit 47 (Consolidated Chapter 12, sections 12.6-12.7) of
The Self-Hosted LLM Handbook -- Definitive Mastery Edition.
"""

from shlh.longctx.kvquant import (
    KVQuantBenchmarkResult,
    KVRiskCard,
    KVRiskGateThresholds,
    KVRiskVerdict,
    evaluate_kv_risk_card,
    generate_synthetic_kv_tensors,
    run_kv_quantisation_suite,
)
from shlh.longctx.physics import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    H100_SXM,
    B200_SXM,
    KVFormatSpec,
    KV_FORMATS,
    LongCtxHardware,
    ModelContextSpec,
    MODELS,
    ArchitectureComparisonRow,
    PrefillBreakdown,
    DecodeCrossoverResult,
    ConcurrencyResult,
    compare_sequence_architectures,
    decode_kv_weight_crossover,
    kv_memory_bytes,
    max_concurrency_in_budget,
    prefill_flops_breakdown,
    ssm_state_bytes,
)
from shlh.longctx.rope_eval import (
    ContextParallelComparison,
    RoPEComparisonRow,
    RULERProfileResult,
    compare_context_parallelism,
    compare_rope_methods,
    evaluate_effective_context_length,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "H100_SXM",
    "B200_SXM",
    "LongCtxHardware",
    "KVFormatSpec",
    "KV_FORMATS",
    "ModelContextSpec",
    "MODELS",
    "PrefillBreakdown",
    "DecodeCrossoverResult",
    "ConcurrencyResult",
    "ArchitectureComparisonRow",
    "prefill_flops_breakdown",
    "kv_memory_bytes",
    "ssm_state_bytes",
    "decode_kv_weight_crossover",
    "max_concurrency_in_budget",
    "compare_sequence_architectures",
    "KVQuantBenchmarkResult",
    "KVRiskCard",
    "KVRiskGateThresholds",
    "KVRiskVerdict",
    "generate_synthetic_kv_tensors",
    "run_kv_quantisation_suite",
    "evaluate_kv_risk_card",
    "RoPEComparisonRow",
    "ContextParallelComparison",
    "RULERProfileResult",
    "compare_rope_methods",
    "compare_context_parallelism",
    "evaluate_effective_context_length",
]
