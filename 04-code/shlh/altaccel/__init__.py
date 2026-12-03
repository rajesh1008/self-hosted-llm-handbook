"""Cross-vendor accelerator evaluation, FP8 dialect auditing, and portability engineering (Chapter 52).

Extends Frameworks 2, 3, and 4 across non-NVIDIA silicon (AMD Instinct CDNA3/CDNA4,
Google Cloud TPUs v5e/v5p/v6e, AWS Trainium2, Intel Gaudi 3, deterministic SRAM/wafer-scale
ASICs, and Apple Silicon unified-memory workstations).
"""

from __future__ import annotations

from .accelerators import (
    ACCELERATORS,
    MODELS,
    AcceleratorProfile,
    FitAnalysis,
    ModelSpec,
    ServingSimulation,
    XLABucketAnalysis,
    all_reduce_latency_ms,
    compare_accelerators_for_model,
    compute_kv_bytes_per_token,
    simulate_serving_point,
    single_card_fit,
    xla_bucket_waste,
)
from .checklist import (
    CHECKLIST_ITEMS,
    ChecklistItem,
    PortabilityAssessment,
    PortabilityProfile,
    evaluate_portability_checklist,
    render_checklist_markdown,
)
from .portability import (
    FP8DialectAudit,
    MigrationCostInputs,
    MigrationPaybackResult,
    ResilienceInputs,
    ResilienceResult,
    analyze_fp8_dialect_divergence,
    decode_e4m3fn,
    decode_e4m3fnuz,
    encode_e4m3fn,
    encode_e4m3fnuz,
    evaluate_migration_payback,
    evaluate_supply_resilience,
)

__all__ = [
    "ACCELERATORS",
    "MODELS",
    "AcceleratorProfile",
    "FitAnalysis",
    "ModelSpec",
    "ServingSimulation",
    "XLABucketAnalysis",
    "all_reduce_latency_ms",
    "compare_accelerators_for_model",
    "compute_kv_bytes_per_token",
    "simulate_serving_point",
    "single_card_fit",
    "xla_bucket_waste",
    "FP8DialectAudit",
    "MigrationCostInputs",
    "MigrationPaybackResult",
    "ResilienceInputs",
    "ResilienceResult",
    "analyze_fp8_dialect_divergence",
    "decode_e4m3fn",
    "decode_e4m3fnuz",
    "encode_e4m3fn",
    "encode_e4m3fnuz",
    "evaluate_migration_payback",
    "evaluate_supply_resilience",
    "CHECKLIST_ITEMS",
    "ChecklistItem",
    "PortabilityAssessment",
    "PortabilityProfile",
    "evaluate_portability_checklist",
    "render_checklist_markdown",
]
