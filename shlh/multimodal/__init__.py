"""Multimodal serving calculators, document pipeline evaluators, retrieval-model
budgets, and edge/browser feasibility checkers for Chapter 34.

All planning numbers and synthetic benchmarks in this package are deterministic
and labelled for Tier T0 CPU execution / simulation.
"""

from shlh.multimodal.documents import (
    DocumentStratum,
    InvoicePipelineResult,
    PipelineSpec,
    SaffronDocumentBenchmark,
    evaluate_aldermoor_clinical_forms,
    evaluate_saffron_invoice_pipelines,
)
from shlh.multimodal.edge import (
    EdgeDeviceProfile,
    EdgeFeasibilityResult,
    EdgeModelSpec,
    canonical_edge_devices,
    canonical_edge_models,
    evaluate_edge_feasibility,
    evaluate_edge_matrix,
)
from shlh.multimodal.retrieval_models import (
    AudioWorkloadResult,
    EmbeddingConfig,
    EmbeddingFootprintResult,
    RerankerBudgetResult,
    RerankerSpec,
    VoicePipelineLatency,
    canonical_rerankers,
    compute_embedding_footprint,
    compute_reranker_budget,
    evaluate_audio_transcription_workload,
    evaluate_voice_turn_latency,
    simulate_matryoshka_quantisation_tradeoff,
)
from shlh.multimodal.vision import (
    HardwareProfile,
    TilingResult,
    VisionEncoderSpec,
    VLMPrefillProfile,
    a4_pixels_at_dpi,
    canonical_hardware_profiles,
    canonical_vlm_specs,
    compute_dynamic_tiling,
    compute_visual_tokens_native,
    profile_vlm_prefill,
)

__all__ = [
    "AudioWorkloadResult",
    "DocumentStratum",
    "EdgeDeviceProfile",
    "EdgeFeasibilityResult",
    "EdgeModelSpec",
    "EmbeddingConfig",
    "EmbeddingFootprintResult",
    "HardwareProfile",
    "InvoicePipelineResult",
    "PipelineSpec",
    "RerankerBudgetResult",
    "RerankerSpec",
    "SaffronDocumentBenchmark",
    "TilingResult",
    "VLMPrefillProfile",
    "VisionEncoderSpec",
    "VoicePipelineLatency",
    "a4_pixels_at_dpi",
    "canonical_edge_devices",
    "canonical_edge_models",
    "canonical_hardware_profiles",
    "canonical_rerankers",
    "canonical_vlm_specs",
    "compute_dynamic_tiling",
    "compute_embedding_footprint",
    "compute_reranker_budget",
    "compute_visual_tokens_native",
    "evaluate_aldermoor_clinical_forms",
    "evaluate_audio_transcription_workload",
    "evaluate_edge_feasibility",
    "evaluate_edge_matrix",
    "evaluate_saffron_invoice_pipelines",
    "evaluate_voice_turn_latency",
    "profile_vlm_prefill",
    "simulate_matryoshka_quantisation_tradeoff",
]
