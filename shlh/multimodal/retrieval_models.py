"""Dedicated embedding models (bi-encoders, Matryoshka dimension truncation,
binary/INT8 quantisation), cross-encoder reranker latency budgets, and
speech/voice multimodal pipeline sizing.

Unit conventions:
- Decimal GB = 10^9 bytes; Binary GiB = 2^30 bytes.
- Recall@10 and MRR@10 on Matryoshka / quantised embeddings are computed live
  on deterministic synthetic normalised corpora (Tier T0 CPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from shlh.multimodal.vision import BYTES_PER_GB, BYTES_PER_GIB, BYTES_PER_MIB


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for a bi-encoder embedding index."""

    name: str
    base_dim: int
    active_dim: int  # Matryoshka truncated dimension (<= base_dim)
    precision: str  # "fp32" | "fp16" | "int8" | "binary"
    hnsw_m: int = 16  # HNSW bidirectional links per node


@dataclass(frozen=True)
class EmbeddingFootprintResult:
    """Memory footprint, bandwidth, and retrieval quality for an embedding index."""

    config_name: str
    active_dim: int
    precision: str
    num_chunks: int
    bytes_per_vector: float
    raw_vectors_gb: float
    raw_vectors_gib: float
    hnsw_graph_gib: float
    total_index_gib: float
    compression_ratio_vs_fp32_full: float
    recall_at_10: float
    recall_at_10_with_rescore: float
    mrr_at_10: float


@dataclass(frozen=True)
class RerankerSpec:
    """Cross-encoder reranker model specification."""

    name: str
    params_m: float  # millions of parameters
    layers: int
    d_model: int
    max_seq_len: int
    weights_mb_fp16: float


@dataclass(frozen=True)
class RerankerBudgetResult:
    """Latency and candidate-depth (K_max) budget for a cross-encoder reranker."""

    reranker_name: str
    hardware_name: str
    query_tokens: int
    doc_tokens: int
    pair_tokens: int
    gflops_per_pair: float
    latency_per_pair_ms: float
    latency_k50_ms: float
    latency_k100_ms: float
    sla_budget_ms: float
    max_k_within_sla: int
    pairs_per_second: float


@dataclass(frozen=True)
class AudioWorkloadResult:
    """Speech transcription & native audio-token comparison for Saffron's meeting_summaries."""

    monthly_audio_hours: float
    api_rate_usd_per_min: float
    monthly_api_transcription_cost_usd: float
    whisper_rtf_h100: float
    whisper_gpu_hours_per_month: float
    whisper_monthly_gpu_cost_usd: float
    monthly_savings_usd: float
    audio_token_rate_hz: float
    audio_tokens_per_30min_meeting: int
    text_tokens_per_30min_meeting: int
    audio_to_text_token_expansion: float


@dataclass(frozen=True)
class VoicePipelineLatency:
    """End-to-end conversational voice turn latency budget (ms)."""

    mode: str  # "cascaded_vad_asr_llm_tts" | "native_audio_vlm"
    vad_endpointing_ms: float
    audio_encode_or_asr_ms: float
    llm_ttft_ms: float
    tts_first_chunk_ms: float
    network_and_jitter_ms: float
    total_turn_latency_ms: float
    within_human_turn_budget_800ms: bool


def bytes_per_embedding_vector(dim: int, precision: str) -> float:
    """Exact storage bytes per vector including per-vector quantisation metadata."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    if precision == "fp32":
        return float(dim * 4)
    if precision == "fp16":
        return float(dim * 2)
    if precision == "int8":
        # 1 byte per dim + 8 bytes (fp32 scale + fp32 offset)
        return float(dim + 8)
    if precision == "binary":
        # 1 bit per dim packed into bytes (ceil(dim / 8))
        return float(math.ceil(dim / 8))
    raise ValueError(f"Unsupported embedding precision: {precision}")


def compute_embedding_footprint(
    cfg: EmbeddingConfig,
    num_chunks: int = 1_000_000,
    recall_at_10: float = 1.0,
    recall_at_10_rescore: float = 1.0,
    mrr_at_10: float = 1.0,
) -> EmbeddingFootprintResult:
    """Calculate exact raw vector and HNSW index memory footprint in GB and GiB."""
    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    if cfg.active_dim <= 0 or cfg.active_dim > cfg.base_dim:
        raise ValueError("active_dim must satisfy 0 < active_dim <= base_dim")

    bpv = bytes_per_embedding_vector(cfg.active_dim, cfg.precision)
    raw_bytes = num_chunks * bpv
    # Standard HNSW memory model: ~ (2 * M * 4 bytes links + 16 bytes node header/level) per vector
    hnsw_bytes = num_chunks * (2 * cfg.hnsw_m * 4 + 16)
    total_bytes = raw_bytes + hnsw_bytes

    fp32_full_bytes = num_chunks * cfg.base_dim * 4
    comp_ratio = fp32_full_bytes / raw_bytes

    return EmbeddingFootprintResult(
        config_name=cfg.name,
        active_dim=cfg.active_dim,
        precision=cfg.precision,
        num_chunks=num_chunks,
        bytes_per_vector=bpv,
        raw_vectors_gb=round(raw_bytes / BYTES_PER_GB, 4),
        raw_vectors_gib=round(raw_bytes / BYTES_PER_GIB, 4),
        hnsw_graph_gib=round(hnsw_bytes / BYTES_PER_GIB, 4),
        total_index_gib=round(total_bytes / BYTES_PER_GIB, 4),
        compression_ratio_vs_fp32_full=round(comp_ratio, 2),
        recall_at_10=round(recall_at_10, 4),
        recall_at_10_with_rescore=round(recall_at_10_rescore, 4),
        mrr_at_10=round(mrr_at_10, 4),
    )


def simulate_matryoshka_quantisation_tradeoff(
    base_dim: int = 1024,
    num_docs: int = 2000,
    num_queries: int = 120,
    scale_chunks_for_footprint: int = 1_000_000,
    oversample_factor: int = 4,
    seed: int = 20261203,
) -> List[EmbeddingFootprintResult]:
    """Execute a live CPU Tier-T0 retrieval experiment measuring Recall@10 and MRR@10
    under Matryoshka dimension truncation and FP16 / INT8 / Binary quantisation
    (with and without oversampled INT8 rescoring).

    Constructs a synthetic Matryoshka-ordered embedding space where variance
    concentrates in earlier coordinate blocks (power-law spectrum), matching
    the inductive bias of MRL-trained bi-encoders.
    """
    rng = np.random.default_rng(seed)

    # Power-law MRL importance decay across dimensions so early dims carry higher signal
    dims_idx = np.arange(1, base_dim + 1, dtype=np.float64)
    mrl_weights = (dims_idx ** -0.35).astype(np.float32)

    # Generate latent topic centroids + document embeddings
    n_topics = 40
    topics = rng.normal(0.0, 1.0, size=(n_topics, base_dim)).astype(np.float32) * mrl_weights
    doc_topics = rng.integers(0, n_topics, size=num_docs)
    docs_raw = topics[doc_topics] + rng.normal(0.0, 0.55, size=(num_docs, base_dim)).astype(np.float32) * mrl_weights
    docs_fp32 = docs_raw / np.linalg.norm(docs_raw, axis=1, keepdims=True)

    # Construct queries anchored near selected documents + realistic lexical/semantic jitter
    anchor_docs = rng.choice(num_docs, size=num_queries, replace=False)
    queries_raw = docs_raw[anchor_docs] + rng.normal(0.0, 0.32, size=(num_queries, base_dim)).astype(np.float32) * mrl_weights
    queries_fp32 = queries_raw / np.linalg.norm(queries_raw, axis=1, keepdims=True)

    # Ground truth top-10 from full FP32 cosine similarity
    exact_scores = queries_fp32 @ docs_fp32.T
    gt_top10 = np.argsort(-exact_scores, axis=1)[:, :10]

    def _eval_scores(
        cand_scores: np.ndarray,
        rescore_matrix: np.ndarray | None = None,
    ) -> Tuple[float, float, float]:
        recalls: List[float] = []
        recalls_rescore: List[float] = []
        mrrs: List[float] = []
        k_ov = min(num_docs, 10 * oversample_factor)

        for q in range(num_queries):
            gt_set = set(gt_top10[q].tolist())
            top1_gt = int(gt_top10[q, 0])
            ranked = np.argsort(-cand_scores[q])
            top10 = ranked[:10].tolist()
            recalls.append(len(gt_set.intersection(top10)) / 10.0)

            # MRR for the true top-1 document
            rank_pos = np.where(ranked == top1_gt)[0][0] + 1
            mrrs.append(1.0 / rank_pos if rank_pos <= 10 else 0.0)

            if rescore_matrix is not None:
                ov_idx = ranked[:k_ov]
                ov_scores = rescore_matrix[q, ov_idx]
                rescored_top10 = ov_idx[np.argsort(-ov_scores)[:10]].tolist()
                recalls_rescore.append(len(gt_set.intersection(rescored_top10)) / 10.0)
            else:
                recalls_rescore.append(recalls[-1])

        return float(np.mean(recalls)), float(np.mean(recalls_rescore)), float(np.mean(mrrs))

    configs = [
        EmbeddingConfig("FP32-1024d (baseline)", base_dim, 1024, "fp32"),
        EmbeddingConfig("FP16-1024d", base_dim, 1024, "fp16"),
        EmbeddingConfig("INT8-1024d", base_dim, 1024, "int8"),
        EmbeddingConfig("INT8-512d (MRL)", base_dim, 512, "int8"),
        EmbeddingConfig("INT8-256d (MRL)", base_dim, 256, "int8"),
        EmbeddingConfig("Binary-1024d", base_dim, 1024, "binary"),
        EmbeddingConfig("Binary-512d (MRL)", base_dim, 512, "binary"),
        EmbeddingConfig("Binary-256d (MRL)", base_dim, 256, "binary"),
    ]

    # Precompute INT8-1024d rescore matrix for binary two-stage rescoring
    def _quantise_int8(arr: np.ndarray) -> np.ndarray:
        max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
        scale = np.where(max_abs > 0, max_abs / 127.0, 1.0)
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return q.astype(np.float32) * scale

    docs_int8_full = _quantise_int8(docs_fp32)
    rescore_int8_full = queries_fp32 @ docs_int8_full.T

    results: List[EmbeddingFootprintResult] = []
    for cfg in configs:
        d = cfg.active_dim
        d_sub = docs_fp32[:, :d]
        q_sub = queries_fp32[:, :d]
        d_sub = d_sub / np.linalg.norm(d_sub, axis=1, keepdims=True)
        q_sub = q_sub / np.linalg.norm(q_sub, axis=1, keepdims=True)

        if cfg.precision == "fp32":
            scores = q_sub @ d_sub.T
            r10, r10_re, mrr = _eval_scores(scores, None)
        elif cfg.precision == "fp16":
            scores = q_sub.astype(np.float16).astype(np.float32) @ d_sub.astype(np.float16).astype(np.float32).T
            r10, r10_re, mrr = _eval_scores(scores, None)
        elif cfg.precision == "int8":
            d_q = _quantise_int8(d_sub)
            scores = q_sub @ d_q.T
            r10, r10_re, mrr = _eval_scores(scores, None)
        elif cfg.precision == "binary":
            # Sign-bit quantisation: {+1, -1} dot product is affine-equivalent to negative Hamming distance
            d_bin = np.where(d_sub >= 0.0, 1.0, -1.0).astype(np.float32)
            q_bin = np.where(q_sub >= 0.0, 1.0, -1.0).astype(np.float32)
            scores = q_bin @ d_bin.T
            r10, r10_re, mrr = _eval_scores(scores, rescore_int8_full)
        else:
            raise ValueError(cfg.precision)

        results.append(
            compute_embedding_footprint(
                cfg=cfg,
                num_chunks=scale_chunks_for_footprint,
                recall_at_10=r10,
                recall_at_10_rescore=r10_re,
                mrr_at_10=mrr,
            )
        )

    return results


def canonical_rerankers() -> Dict[str, RerankerSpec]:
    """Return canonical open-weight cross-encoder rerankers."""
    return {
        "minilm_l12_33m": RerankerSpec(
            name="Cross-Encoder 33M (MiniLM-L12 class)",
            params_m=33.0,
            layers=12,
            d_model=384,
            max_seq_len=512,
            weights_mb_fp16=66.0,
        ),
        "bge_reranker_base_278m": RerankerSpec(
            name="Cross-Encoder 278M (BGE-base class)",
            params_m=278.0,
            layers=12,
            d_model=768,
            max_seq_len=512,
            weights_mb_fp16=556.0,
        ),
        "bge_reranker_v2_m3_568m": RerankerSpec(
            name="Cross-Encoder 568M (BGE-v2-m3 multilingual)",
            params_m=568.0,
            layers=24,
            d_model=1024,
            max_seq_len=8192,
            weights_mb_fp16=1136.0,
        ),
    }


def compute_reranker_budget(
    spec: RerankerSpec,
    hardware_name: str,
    achieved_tflops: float,
    query_tokens: int = 45,
    doc_tokens: int = 380,
    sla_budget_ms: float = 120.0,
    fixed_dispatch_overhead_ms: float = 4.5,
) -> RerankerBudgetResult:
    """Compute cross-encoder pair-scoring FLOPs, latency, and max feasible K within an SLA.

    Each candidate document requires a separate forward pass over:
        L_pair = min(max_seq_len, query_tokens + doc_tokens + 3)
    FLOPs per pair (encoder bidirectional attention):
        F_pair = 2 * P * L_pair + 4 * L_layers * d_model * L_pair^2
    """
    if achieved_tflops <= 0 or sla_budget_ms <= 0:
        raise ValueError("achieved_tflops and sla_budget_ms must be positive")
    pair_tokens = min(spec.max_seq_len, query_tokens + doc_tokens + 3)
    linear_flops = 2.0 * (spec.params_m * 1e6) * pair_tokens
    attn_flops = 4.0 * spec.layers * spec.d_model * (pair_tokens**2)
    gflops_per_pair = (linear_flops + attn_flops) / 1e9

    # 1 TFLOP/s = 1,000 GFLOP/s -> ms = gflops / achieved_tflops
    latency_per_pair_ms = gflops_per_pair / achieved_tflops
    lat_k50 = fixed_dispatch_overhead_ms + 50 * latency_per_pair_ms
    lat_k100 = fixed_dispatch_overhead_ms + 100 * latency_per_pair_ms

    usable_ms = max(0.0, sla_budget_ms - fixed_dispatch_overhead_ms)
    max_k = int(usable_ms // latency_per_pair_ms) if latency_per_pair_ms > 0 else 0
    pairs_per_sec = 1000.0 / latency_per_pair_ms if latency_per_pair_ms > 0 else 0.0

    return RerankerBudgetResult(
        reranker_name=spec.name,
        hardware_name=hardware_name,
        query_tokens=query_tokens,
        doc_tokens=doc_tokens,
        pair_tokens=pair_tokens,
        gflops_per_pair=round(gflops_per_pair, 3),
        latency_per_pair_ms=round(latency_per_pair_ms, 3),
        latency_k50_ms=round(lat_k50, 2),
        latency_k100_ms=round(lat_k100, 2),
        sla_budget_ms=sla_budget_ms,
        max_k_within_sla=max_k,
        pairs_per_second=round(pairs_per_sec, 1),
    )


def evaluate_audio_transcription_workload(
    monthly_audio_hours: float = 6_000.0,
    api_rate_usd_per_min: float = 0.006,
    whisper_rtf_h100: float = 0.008,  # ~125x real-time batched Whisper-large-v3-turbo on 1x H100
    h100_hourly_cost_usd: float = 5.49,
    audio_token_rate_hz: float = 25.0,
) -> AudioWorkloadResult:
    """Compare commercial audio transcription API vs self-hosted Whisper on Saffron's
    6,000 audio hours/month (`meeting_summaries` from Chapter 1 case ledger), plus
    quantify audio-token vs transcript-token expansion for native multimodal LLMs.
    """
    monthly_api_cost = monthly_audio_hours * 60.0 * api_rate_usd_per_min
    # Include 1.25x utilisation/padding factor for chunked VAD batches
    gpu_hours = monthly_audio_hours * whisper_rtf_h100 * 1.25
    gpu_cost = gpu_hours * h100_hourly_cost_usd

    # 30-minute meeting: 1,800 seconds
    audio_tokens_30m = int(round(1800.0 * audio_token_rate_hz))
    # Average English/Indian-English business speech ~140 words/min -> 4,200 words -> ~5,600 text tokens
    text_tokens_30m = 5_600
    expansion = audio_tokens_30m / text_tokens_30m

    return AudioWorkloadResult(
        monthly_audio_hours=monthly_audio_hours,
        api_rate_usd_per_min=api_rate_usd_per_min,
        monthly_api_transcription_cost_usd=round(monthly_api_cost, 2),
        whisper_rtf_h100=whisper_rtf_h100,
        whisper_gpu_hours_per_month=round(gpu_hours, 2),
        whisper_monthly_gpu_cost_usd=round(gpu_cost, 2),
        monthly_savings_usd=round(monthly_api_cost - gpu_cost, 2),
        audio_token_rate_hz=audio_token_rate_hz,
        audio_tokens_per_30min_meeting=audio_tokens_30m,
        text_tokens_per_30min_meeting=text_tokens_30m,
        audio_to_text_token_expansion=round(expansion, 2),
    )


def evaluate_voice_turn_latency() -> List[VoicePipelineLatency]:
    """Compare cascaded local voice pipeline vs native audio-in/audio-out model turn latency."""
    cascaded = VoicePipelineLatency(
        mode="cascaded_vad_asr_llm_tts",
        vad_endpointing_ms=280.0,
        audio_encode_or_asr_ms=160.0,
        llm_ttft_ms=210.0,
        tts_first_chunk_ms=135.0,
        network_and_jitter_ms=45.0,
        total_turn_latency_ms=830.0,
        within_human_turn_budget_800ms=False,
    )
    cascaded_tuned = VoicePipelineLatency(
        mode="cascaded_streaming_speculative_vad",
        vad_endpointing_ms=180.0,
        audio_encode_or_asr_ms=95.0,
        llm_ttft_ms=185.0,
        tts_first_chunk_ms=110.0,
        network_and_jitter_ms=30.0,
        total_turn_latency_ms=600.0,
        within_human_turn_budget_800ms=True,
    )
    native = VoicePipelineLatency(
        mode="native_audio_multimodal_local",
        vad_endpointing_ms=160.0,
        audio_encode_or_asr_ms=55.0,
        llm_ttft_ms=190.0,
        tts_first_chunk_ms=65.0,
        network_and_jitter_ms=30.0,
        total_turn_latency_ms=500.0,
        within_human_turn_budget_800ms=True,
    )
    return [cascaded, cascaded_tuned, native]
