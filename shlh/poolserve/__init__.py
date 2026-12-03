"""Non-generative and multimodal serving pool calculators and simulators (Unit 44).

Provides Tier T0 deterministic analytical models and discrete-event simulators for:
  - Bi-encoder embedding serving (prefill-only roofline, token-bucket micro-batching,
    Matryoshka dimension slicing & int8/binary vector index storage).
  - Cross-encoder rerankers (pairwise latency budget, top-K solver, RAG TTFT waterfall).
  - Multimodal serving (ViT dynamic-tile bursts, content-addressed image embedding
    caches, and batched Whisper-class ASR transcription queues).
  - Co-location versus pool separation (CUDA stream contention, NVIDIA MIG slices,
    dedicated small GPUs, and CPU ONNX tiers).
"""

from shlh.poolserve.colocation import (
    ColocationSimResult,
    GenerativeInterferenceProfile,
    simulate_colocation_interference,
)
from shlh.poolserve.embeddings import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    BYTES_PER_MB,
    BYTES_PER_MIB,
    BatchingSimResult,
    BatchLatencyBreakdown,
    EmbeddingModelSpec,
    HardwareProfile,
    VectorStorageEstimate,
    embedding_model_catalogue,
    generate_bimodal_workload,
    hardware_catalogue,
    prefill_batch_latency,
    simulate_token_bucket_batcher,
    vector_index_footprint,
)
from shlh.poolserve.multimodal import (
    AsrBatchAnalysis,
    AsrModelSpec,
    ImageCacheSizing,
    VisionEncoderSpec,
    VisionRequestCost,
    analyze_asr_batch_queue,
    asr_model_catalogue,
    size_image_embedding_cache,
    vision_encoder_catalogue,
    vision_request_cost,
)
from shlh.poolserve.reranker import (
    RagTtftBreakdown,
    RerankerModelSpec,
    RerankLatencyResult,
    TopKSolverResult,
    rag_ttft_breakdown,
    rerank_latency,
    reranker_model_catalogue,
    solve_max_k_for_budget,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "BYTES_PER_MB",
    "BYTES_PER_MIB",
    "AsrBatchAnalysis",
    "AsrModelSpec",
    "BatchLatencyBreakdown",
    "BatchingSimResult",
    "ColocationSimResult",
    "EmbeddingModelSpec",
    "GenerativeInterferenceProfile",
    "HardwareProfile",
    "ImageCacheSizing",
    "RagTtftBreakdown",
    "RerankLatencyResult",
    "RerankerModelSpec",
    "TopKSolverResult",
    "VectorStorageEstimate",
    "VisionEncoderSpec",
    "VisionRequestCost",
    "analyze_asr_batch_queue",
    "asr_model_catalogue",
    "embedding_model_catalogue",
    "generate_bimodal_workload",
    "hardware_catalogue",
    "prefill_batch_latency",
    "rag_ttft_breakdown",
    "rerank_latency",
    "reranker_model_catalogue",
    "simulate_colocation_interference",
    "simulate_token_bucket_batcher",
    "size_image_embedding_cache",
    "solve_max_k_for_budget",
    "vector_index_footprint",
    "vision_encoder_catalogue",
    "vision_request_cost",
]
