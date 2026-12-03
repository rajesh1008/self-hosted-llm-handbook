"""Embedding serving: prefill-only roofline, token-bucket dynamic batching, and MRL storage.

All hardware curves produced by this module are Tier T0 analytical / discrete-event
simulations intended for capacity planning and architectural comparison; live GPU
measurements must be collected separately under Tier T1/T2 lab protocols.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BYTES_PER_GB = 1_000_000_000  # Decimal gigabyte (10^9 B, hardware bandwidth datasheets)
BYTES_PER_GIB = 1_073_741_824  # Binary gibibyte (2^30 B, OS / CUDA allocator reports)
BYTES_PER_MB = 1_000_000
BYTES_PER_MIB = 1_048_576


@dataclass(frozen=True)
class HardwareProfile:
    """Planning-grade hardware envelope for Tier T0 serving simulations.

    Compute is expressed in effective TFLOP/s (already incorporating sustained
    utilisation efficiency) and memory bandwidth in effective decimal GB/s.
    """

    name: str
    effective_tflops_bf16: float
    effective_bw_gb_s: float
    vram_gb: float
    kernel_overhead_ms: float
    hourly_cost_usd: float
    power_watts: float
    is_cpu: bool = False
    supports_mig: bool = False

    @property
    def vram_gib(self) -> float:
        return (self.vram_gb * BYTES_PER_GB) / BYTES_PER_GIB

    @property
    def ridge_point_flop_per_byte(self) -> float:
        """Hardware roofline ridge point I* = effective FLOP/s / effective B/s."""
        return (self.effective_tflops_bf16 * 1e12) / (self.effective_bw_gb_s * BYTES_PER_GB)

    @property
    def monthly_cost_usd(self) -> float:
        """730-hour dedicated month planning cost in USD."""
        return self.hourly_cost_usd * 730.0


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Architecture specification for a bi-encoder embedding model.

    Distinguishes ``params_millions`` (total parameters held in VRAM, including the
    vocabulary lookup table) from ``non_embed_params_millions`` (active transformer
    block weights that participate in 2 * P_non_emb * T matrix-multiply FLOPs).
    For multilingual encoders with 250k-token vocabularies (such as BGE-M3 /
    XLM-RoBERTa-large), the embedding table accounts for nearly half of total
    parameters yet contributes negligible compute per token.
    """

    name: str
    params_millions: float
    non_embed_params_millions: float
    num_layers: int
    hidden_dim: int
    precision_bytes: float  # e.g. 2.0 for BF16/FP16, 1.0 for INT8/FP8
    max_seq_len: int
    pooling: Literal["cls", "mean", "last_token"] = "cls"
    causal_attention: bool = False
    mrl_dims: tuple[int, ...] = (1024, 512, 256)

    @property
    def total_weight_bytes(self) -> float:
        """Total parameter bytes resident in VRAM (including token embedding table)."""
        return self.params_millions * 1e6 * self.precision_bytes

    @property
    def active_weight_bytes(self) -> float:
        """Transformer-block weight bytes streamed from HBM once per forward pass."""
        return self.non_embed_params_millions * 1e6 * self.precision_bytes

    @property
    def weight_gb(self) -> float:
        return self.total_weight_bytes / BYTES_PER_GB

    @property
    def weight_gib(self) -> float:
        return self.total_weight_bytes / BYTES_PER_GIB


@dataclass(frozen=True)
class BatchLatencyBreakdown:
    """Roofline breakdown for one prefill-only encoder batch."""

    num_sequences: int
    active_tokens: int
    padded_tokens: int
    padding_waste_fraction: float
    linear_flops: float
    attention_flops: float
    total_flops: float
    bytes_moved: float
    arithmetic_intensity: float
    compute_ms: float
    memory_ms: float
    overhead_ms: float
    total_ms: float
    regime: Literal["memory_bound", "compute_bound"]
    throughput_tok_s: float


@dataclass(frozen=True)
class BatchingSimResult:
    """Aggregate metrics from the discrete-event embedding batching simulator."""

    policy: Literal["sequence_padded", "token_bucket_unpadded"]
    arrival_rate_rps: float
    num_requests: int
    total_active_tokens: int
    total_processed_tokens: int
    padding_waste_fraction: float
    mean_batch_sequences: float
    mean_batch_tokens: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_queue_wait_ms: float
    mean_compute_ms: float
    effective_throughput_tok_s: float
    effective_throughput_rps: float
    gpu_busy_fraction: float
    saturated: bool


@dataclass(frozen=True)
class VectorStorageEstimate:
    """Memory and index footprint for storing N embedding vectors."""

    num_vectors: int
    dimension: int
    precision: Literal["fp32", "fp16", "int8", "binary"]
    bytes_per_vector_raw: float
    bytes_per_vector_hnsw: float
    total_bytes: float
    total_gb: float
    total_gib: float
    compression_vs_fp32_full: float


def hardware_catalogue() -> dict[str, HardwareProfile]:
    """Return synthetic planning profiles for Unit 44 accelerators and CPU tiers."""
    return {
        "h100_sxm_80gb": HardwareProfile(
            name="H100 SXM 80 GB (BF16)",
            effective_tflops_bf16=494.5,  # 50% of 989 TFLOP/s dense BF16
            effective_bw_gb_s=2412.0,  # 72% of 3,350 GB/s HBM3
            vram_gb=80.0,
            kernel_overhead_ms=0.35,
            hourly_cost_usd=5.49,  # Matches Ch2 ~USD 4,008/month dedicated H100
            power_watts=700.0,
            supports_mig=True,
        ),
        "h100_mig_1g10gb": HardwareProfile(
            name="H100 MIG 1g.10gb slice (BF16)",
            effective_tflops_bf16=70.6,  # 1/7th of H100 compute SMs
            effective_bw_gb_s=301.5,  # 1/8th of H100 memory channels
            vram_gb=10.0,
            kernel_overhead_ms=0.40,
            hourly_cost_usd=0.80,  # Proportional slice allocation
            power_watts=100.0,
            supports_mig=False,
        ),
        "h100_mig_2g20gb": HardwareProfile(
            name="H100 MIG 2g.20gb slice (BF16)",
            effective_tflops_bf16=141.3,  # 2/7th of H100 compute SMs
            effective_bw_gb_s=603.0,  # 2/8th of H100 memory channels
            vram_gb=20.0,
            kernel_overhead_ms=0.38,
            hourly_cost_usd=1.57,
            power_watts=200.0,
            supports_mig=False,
        ),
        "l40s_48gb": HardwareProfile(
            name="L40S 48 GB PCIe (BF16)",
            effective_tflops_bf16=181.0,  # 50% of 362 TFLOP/s dense BF16
            effective_bw_gb_s=622.0,  # 72% of 864 GB/s GDDR6
            vram_gb=48.0,
            kernel_overhead_ms=0.45,
            hourly_cost_usd=1.45,
            power_watts=350.0,
        ),
        "l4_24gb": HardwareProfile(
            name="L4 24 GB PCIe (BF16)",
            effective_tflops_bf16=60.5,  # 50% of 121 TFLOP/s dense BF16
            effective_bw_gb_s=216.0,  # 72% of 300 GB/s GDDR6
            vram_gb=24.0,
            kernel_overhead_ms=0.50,
            hourly_cost_usd=0.72,
            power_watts=72.0,
        ),
        "cpu_onnx_16vcpu_int8": HardwareProfile(
            name="CPU 16-vCPU AMX/AVX-512 (ONNX INT8)",
            effective_tflops_bf16=4.8,  # Effective INT8 VNNI/AMX sustained throughput
            effective_bw_gb_s=95.0,  # Effective DDR5 bandwidth
            vram_gb=32.0,
            kernel_overhead_ms=1.80,
            hourly_cost_usd=0.34,
            power_watts=120.0,
            is_cpu=True,
        ),
    }


def embedding_model_catalogue() -> dict[str, EmbeddingModelSpec]:
    """Return representative open-weight OSI-licensed embedding models."""
    return {
        "bge_m3_568m": EmbeddingModelSpec(
            name="BGE-M3 (568M total / 302M transformer, BF16)",
            params_millions=568.0,
            non_embed_params_millions=302.0,  # 24 * 12 * 1024^2 = 302.0M (266M is 250k vocab table)
            num_layers=24,
            hidden_dim=1024,
            precision_bytes=2.0,
            max_seq_len=8192,
            pooling="cls",
            causal_attention=False,
            mrl_dims=(1024, 512, 256),
        ),
        "bge_small_33m_int8": EmbeddingModelSpec(
            name="BGE-Small-en-v1.5 (33.4M total / 21.3M transformer, ONNX INT8)",
            params_millions=33.4,
            non_embed_params_millions=21.3,  # 12 * 12 * 384^2 = 21.23M
            num_layers=12,
            hidden_dim=384,
            precision_bytes=1.0,
            max_seq_len=512,
            pooling="cls",
            causal_attention=False,
            mrl_dims=(384, 256, 128),
        ),
        "qwen3_embed_0.6b": EmbeddingModelSpec(
            name="Qwen3-Embedding-0.6B (596M total / 440M transformer, BF16)",
            params_millions=596.0,
            non_embed_params_millions=440.0,
            num_layers=28,
            hidden_dim=1024,
            precision_bytes=2.0,
            max_seq_len=32768,
            pooling="last_token",
            causal_attention=True,
            mrl_dims=(1024, 512, 256, 128),
        ),
        "qwen3_embed_4b": EmbeddingModelSpec(
            name="Qwen3-Embedding-4B (4.02B total / 3.63B transformer, BF16)",
            params_millions=4020.0,
            non_embed_params_millions=3630.0,
            num_layers=36,
            hidden_dim=2560,
            precision_bytes=2.0,
            max_seq_len=32768,
            pooling="last_token",
            causal_attention=True,
            mrl_dims=(2560, 1024, 512, 256),
        ),
    }


def prefill_batch_latency(
    model: EmbeddingModelSpec,
    hw: HardwareProfile,
    token_lengths: list[int] | np.ndarray,
    unpadded: bool = True,
) -> BatchLatencyBreakdown:
    """Compute roofline latency for one prefill-only forward pass of an encoder batch.

    Unlike autoregressive decode, embeddings execute exactly one forward pass per
    batch with zero KV-cache persistence across steps. When ``unpadded=True``
    (FlashAttention varlen / cu_seqlens packing, as in TEI or vLLM), compute scales
    only with active tokens and sum(l_i^2). When ``unpadded=False`` (naive right
    padding to max(l_i)), every sequence executes at max(l_i).
    """
    lengths = np.asarray(token_lengths, dtype=np.int64)
    if lengths.ndim != 1 or lengths.size == 0:
        raise ValueError("token_lengths must be a non-empty 1D sequence of positive integers")
    if np.any(lengths <= 0):
        raise ValueError("All token lengths must be strictly positive")
    if int(np.max(lengths)) > model.max_seq_len:
        raise ValueError(
            f"Sequence length {int(np.max(lengths))} exceeds model max_seq_len {model.max_seq_len}"
        )

    num_seqs = int(lengths.size)
    active_tokens = int(np.sum(lengths))
    max_len = int(np.max(lengths))
    padded_tokens = active_tokens if unpadded else num_seqs * max_len
    padding_waste = 0.0 if padded_tokens == 0 else (padded_tokens - active_tokens) / padded_tokens

    # Linear projections: 2 * P_non_emb * T_processed FLOPs (QKV, O, MLP projections).
    # The token embedding lookup table does not perform dense GEMMs across the vocabulary.
    linear_flops = 2.0 * (model.non_embed_params_millions * 1e6) * float(padded_tokens)

    # Self-attention matmuls (QK^T and AV): 4 * L * d * sum(l_i^2) for bidirectional;
    # causal attention executes half the attention matrix (factor 0.5).
    attn_factor = 0.5 if model.causal_attention else 1.0
    if unpadded:
        sum_sq = float(np.sum(lengths.astype(np.float64) ** 2))
    else:
        sum_sq = float(num_seqs) * float(max_len**2)
    attention_flops = attn_factor * 4.0 * model.num_layers * model.hidden_dim * sum_sq

    total_flops = linear_flops + attention_flops

    # Memory traffic: active transformer weights read once per batch + activation traffic
    # (embedding lookup reads only T * d * b_w bytes, included in activation traffic).
    activation_bytes = (
        4.0 * model.num_layers * model.hidden_dim * float(padded_tokens) * 2.0
        + float(padded_tokens) * model.hidden_dim * model.precision_bytes
    )
    bytes_moved = model.active_weight_bytes + activation_bytes
    arithmetic_intensity = total_flops / bytes_moved

    compute_ms = (total_flops / (hw.effective_tflops_bf16 * 1e12)) * 1_000.0
    memory_ms = (bytes_moved / (hw.effective_bw_gb_s * BYTES_PER_GB)) * 1_000.0
    overhead_ms = hw.kernel_overhead_ms
    total_ms = overhead_ms + max(compute_ms, memory_ms)
    regime: Literal["memory_bound", "compute_bound"] = (
        "compute_bound" if compute_ms >= memory_ms else "memory_bound"
    )
    throughput_tok_s = active_tokens / (total_ms / 1_000.0)

    return BatchLatencyBreakdown(
        num_sequences=num_seqs,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        padding_waste_fraction=padding_waste,
        linear_flops=linear_flops,
        attention_flops=attention_flops,
        total_flops=total_flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=arithmetic_intensity,
        compute_ms=compute_ms,
        memory_ms=memory_ms,
        overhead_ms=overhead_ms,
        total_ms=total_ms,
        regime=regime,
        throughput_tok_s=throughput_tok_s,
    )


def generate_bimodal_workload(
    num_requests: int,
    arrival_rate_rps: float,
    seed: int = 20261144,
    query_fraction: float = 0.65,
    max_seq_len: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic arrival times (ms) and bimodal token lengths.

    Models a realistic enterprise RAG embedding endpoint mixing short user
    queries (median ~32 tokens) with longer ingestion/indexing chunks
    (median ~480 tokens, long tail up to 2,048 tokens).
    """
    if num_requests <= 0 or arrival_rate_rps <= 0:
        raise ValueError("num_requests and arrival_rate_rps must be positive")
    rng = np.random.default_rng(seed)
    inter_arrivals_ms = rng.exponential(scale=1_000.0 / arrival_rate_rps, size=num_requests)
    arrival_times_ms = np.cumsum(inter_arrivals_ms)

    is_query = rng.random(size=num_requests) < query_fraction
    short_lens = rng.lognormal(mean=np.log(32.0), sigma=0.45, size=num_requests)
    long_lens = rng.lognormal(mean=np.log(480.0), sigma=0.55, size=num_requests)
    raw_lens = np.where(is_query, short_lens, long_lens)
    token_lengths = np.clip(np.round(raw_lens).astype(np.int64), 8, min(2048, max_seq_len))
    return arrival_times_ms, token_lengths


def simulate_token_bucket_batcher(
    model: EmbeddingModelSpec,
    hw: HardwareProfile,
    arrival_times_ms: np.ndarray,
    token_lengths: np.ndarray,
    policy: Literal["sequence_padded", "token_bucket_unpadded"],
    max_batch_sequences: int = 32,
    max_batch_tokens: int = 8192,
    max_wait_ms: float = 8.0,
) -> BatchingSimResult:
    """Discrete-event simulator comparing naive sequence-count batching vs token-bucket batching."""
    arrivals = np.asarray(arrival_times_ms, dtype=np.float64)
    lengths = np.asarray(token_lengths, dtype=np.int64)
    n = int(arrivals.size)
    if n == 0 or n != lengths.size:
        raise ValueError("arrival_times_ms and token_lengths must have matching non-zero length")
    if max_batch_sequences <= 0 or max_batch_tokens <= 0 or max_wait_ms < 0:
        raise ValueError("Batch limits must be positive and max_wait_ms non-negative")

    unpadded = policy == "token_bucket_unpadded"
    idx = 0
    gpu_free_ms = 0.0
    latencies_ms = np.empty(n, dtype=np.float64)
    queue_waits_ms = np.empty(n, dtype=np.float64)
    compute_times_ms: list[float] = []
    batch_seq_counts: list[int] = []
    batch_tok_counts: list[int] = []
    total_active = 0
    total_processed = 0
    total_busy_ms = 0.0

    while idx < n:
        if gpu_free_ms < arrivals[idx]:
            gpu_free_ms = arrivals[idx]

        batch_start_ms = gpu_free_ms
        if max_wait_ms > 0.0:
            coalesce_deadline = arrivals[idx] + max_wait_ms
            if batch_start_ms < coalesce_deadline:
                probe = idx
                probe_tokens = 0
                probe_seqs = 0
                while probe < n and arrivals[probe] <= coalesce_deadline:
                    cand_len = int(lengths[probe])
                    if unpadded and probe_seqs > 0 and probe_tokens + cand_len > max_batch_tokens:
                        break
                    if probe_seqs >= max_batch_sequences:
                        break
                    probe_tokens += cand_len
                    probe_seqs += 1
                    batch_start_ms = max(batch_start_ms, float(arrivals[probe]))
                    probe += 1
                    if unpadded and probe_tokens >= max_batch_tokens:
                        break
                    if not unpadded and probe_seqs >= max_batch_sequences:
                        break

        batch_indices: list[int] = []
        batch_tokens = 0
        while idx < n and arrivals[idx] <= batch_start_ms:
            cand_len = int(lengths[idx])
            if batch_indices:
                if len(batch_indices) >= max_batch_sequences:
                    break
                if unpadded and (batch_tokens + cand_len > max_batch_tokens):
                    break
            batch_indices.append(idx)
            batch_tokens += cand_len
            idx += 1

        b_lens = lengths[batch_indices]
        breakdown = prefill_batch_latency(model, hw, b_lens, unpadded=unpadded)
        finish_ms = batch_start_ms + breakdown.total_ms

        for req_i in batch_indices:
            queue_waits_ms[req_i] = batch_start_ms - arrivals[req_i]
            latencies_ms[req_i] = finish_ms - arrivals[req_i]

        total_active += breakdown.active_tokens
        total_processed += breakdown.padded_tokens
        total_busy_ms += breakdown.total_ms
        compute_times_ms.append(breakdown.total_ms)
        batch_seq_counts.append(breakdown.num_sequences)
        batch_tok_counts.append(breakdown.active_tokens)
        gpu_free_ms = finish_ms

    span_s = max((gpu_free_ms - float(arrivals[0])) / 1_000.0, 1e-6)
    arrival_span_s = max((float(arrivals[-1]) - float(arrivals[0])) / 1_000.0, 1e-6)
    measured_arrival_rps = n / arrival_span_s
    busy_fraction = min(1.0, total_busy_ms / max(gpu_free_ms - float(arrivals[0]), 1e-6))
    padding_waste = (total_processed - total_active) / max(total_processed, 1)

    saturated = bool(np.percentile(queue_waits_ms, 95) > 250.0 or busy_fraction > 0.98)

    return BatchingSimResult(
        policy=policy,
        arrival_rate_rps=measured_arrival_rps,
        num_requests=n,
        total_active_tokens=total_active,
        total_processed_tokens=total_processed,
        padding_waste_fraction=padding_waste,
        mean_batch_sequences=float(np.mean(batch_seq_counts)),
        mean_batch_tokens=float(np.mean(batch_tok_counts)),
        p50_latency_ms=float(np.percentile(latencies_ms, 50)),
        p95_latency_ms=float(np.percentile(latencies_ms, 95)),
        p99_latency_ms=float(np.percentile(latencies_ms, 99)),
        mean_queue_wait_ms=float(np.mean(queue_waits_ms)),
        mean_compute_ms=float(np.mean(compute_times_ms)),
        effective_throughput_tok_s=total_active / span_s,
        effective_throughput_rps=n / span_s,
        gpu_busy_fraction=busy_fraction,
        saturated=saturated,
    )


def vector_index_footprint(
    num_vectors: int,
    dimension: int,
    precision: Literal["fp32", "fp16", "int8", "binary"],
    hnsw_m: int = 16,
    metadata_bytes_per_vec: int = 64,
    full_fp32_dim: int = 1024,
) -> VectorStorageEstimate:
    """Calculate exact vector storage + HNSW graph overhead in decimal GB and binary GiB."""
    if num_vectors <= 0 or dimension <= 0:
        raise ValueError("num_vectors and dimension must be strictly positive")
    if hnsw_m < 0 or metadata_bytes_per_vec < 0:
        raise ValueError("hnsw_m and metadata_bytes_per_vec must be non-negative")

    if precision == "fp32":
        raw_bytes = float(dimension * 4)
    elif precision == "fp16":
        raw_bytes = float(dimension * 2)
    elif precision == "int8":
        raw_bytes = float(dimension * 1 + 8)  # 1 B/dim + FP32 scale & zero-point
    elif precision == "binary":
        raw_bytes = float((dimension + 7) // 8)
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    hnsw_bytes = (
        float(round(2.2 * hnsw_m * 4)) + float(metadata_bytes_per_vec)
        if hnsw_m > 0
        else float(metadata_bytes_per_vec)
    )
    total_per_vec = raw_bytes + hnsw_bytes
    total_bytes = total_per_vec * float(num_vectors)

    baseline_fp32_bytes = float(full_fp32_dim * 4 + hnsw_bytes) * float(num_vectors)
    compression = baseline_fp32_bytes / total_bytes

    return VectorStorageEstimate(
        num_vectors=num_vectors,
        dimension=dimension,
        precision=precision,
        bytes_per_vector_raw=raw_bytes,
        bytes_per_vector_hnsw=hnsw_bytes,
        total_bytes=total_bytes,
        total_gb=total_bytes / BYTES_PER_GB,
        total_gib=total_bytes / BYTES_PER_GIB,
        compression_vs_fp32_full=compression,
    )
