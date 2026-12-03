"""Unit 43 companion package: serving engine comparison, TGI migration, and parity testing.

Exports:
- Scorecard & fleet economics: engine_catalogue, handbook_workloads, evaluate_engine,
  rank_engines_for_workload, compute_dual_engine_payback, compute_aot_amortisation
- TGI -> vLLM / SGLang migration: normalize_tgi_inputs, translate_tgi_config,
  verify_vram_headroom
- Shadow-traffic & API contract parity: diff_single_response, evaluate_shadow_parity,
  build_synthetic_nilgiri_tgi_to_vllm_shadow, build_synthetic_saffron_vllm_vs_sglang_shadow
"""

from shlh.engcompare.parity import (
    OPENAI_VALID_FINISH_REASONS,
    TGI_LEGACY_FINISH_REASONS,
    ContractDiffItem,
    CutoverVerdict,
    PairedRequestSample,
    ParityGateThresholds,
    ShadowParityReport,
    build_synthetic_nilgiri_tgi_to_vllm_shadow,
    build_synthetic_saffron_vllm_vs_sglang_shadow,
    diff_single_response,
    evaluate_shadow_parity,
)
from shlh.engcompare.scorecard import (
    DIMENSIONS,
    AotAmortisationResult,
    DualEnginePaybackResult,
    EngineEvaluation,
    EngineProfile,
    WorkloadProfile,
    WorkloadRanking,
    compute_aot_amortisation,
    compute_dual_engine_payback,
    engine_catalogue,
    evaluate_engine,
    handbook_workloads,
    rank_engines_for_workload,
    validate_weights,
)
from shlh.engcompare.tgi_migrate import (
    MappingStatus,
    MemoryCheckResult,
    MigrationPlan,
    TargetEngine,
    TranslatedFlag,
    normalize_tgi_inputs,
    translate_tgi_config,
    verify_vram_headroom,
)

__all__ = [
    "DIMENSIONS",
    "OPENAI_VALID_FINISH_REASONS",
    "TGI_LEGACY_FINISH_REASONS",
    "AotAmortisationResult",
    "ContractDiffItem",
    "CutoverVerdict",
    "DualEnginePaybackResult",
    "EngineEvaluation",
    "EngineProfile",
    "MappingStatus",
    "MemoryCheckResult",
    "MigrationPlan",
    "PairedRequestSample",
    "ParityGateThresholds",
    "ShadowParityReport",
    "TargetEngine",
    "TranslatedFlag",
    "WorkloadProfile",
    "WorkloadRanking",
    "build_synthetic_nilgiri_tgi_to_vllm_shadow",
    "build_synthetic_saffron_vllm_vs_sglang_shadow",
    "compute_aot_amortisation",
    "compute_dual_engine_payback",
    "diff_single_response",
    "engine_catalogue",
    "evaluate_engine",
    "evaluate_shadow_parity",
    "handbook_workloads",
    "normalize_tgi_inputs",
    "rank_engines_for_workload",
    "translate_tgi_config",
    "validate_weights",
    "verify_vram_headroom",
]
