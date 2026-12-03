"""Prefill/Decode (P/D) disaggregation physics, KV-transfer, E/P/D and ratio solver.

Deterministic Tier T0 analytical models for:
  - Exact KV-cache transfer footprint (GQA, hybrid sliding-window, and MLA architectures),
    explicitly distinguishing decimal GB (10^9 B) from binary GiB (2^30 B) and bits from bytes.
  - Interconnect transfer latency (NVLink, InfiniBand NDR, RoCEv2, Ethernet TCP) with
    optional layer-wise pipelined streaming (NIXL / Mooncake / LMCache connectors).
  - Compute-bound prefill vs memory-bandwidth-bound decode per-replica SLO capacity.
  - Optimal integer P:D replica ratio solver across homogeneous and heterogeneous GPU fleets.
  - 3-stage Encode/Prefill/Decode (E/P/D) multimodal pipeline sizing.
  - Honest viability boundary classifier (Aggregated Chunked Prefill vs Disaggregated P/D).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

BYTES_PER_KB: int = 1_000
BYTES_PER_MB: int = 1_000_000
BYTES_PER_GB: int = 1_000_000_000
BYTES_PER_KIB: int = 1_024
BYTES_PER_MIB: int = 1_048_576
BYTES_PER_GIB: int = 1_073_741_824
BITS_PER_BYTE: int = 8


@dataclass(frozen=True)
class ModelArchitecture:
    """Transformer serving geometry for prefill, decode, and KV-cache transfer."""

    name: str
    total_params_b: float
    active_params_b: float
    n_layers: int
    n_kv_heads: int
    head_dim: int
    kv_bytes_per_elem: float = 2.0  # 2.0 = BF16/FP16, 1.0 = FP8
    weight_bytes_per_param: float = 1.03125  # FP8 block-128 default (8.25 bits)
    unquantised_frac: float = 0.035
    # Optional hybrid sliding-window attention (e.g. Gemma 4 31B)
    global_layers: Optional[int] = None
    sliding_window_tokens: int = 0
    # Optional DeepSeek-style Multi-Head Latent Attention (MLA)
    mla_latent_dim: Optional[int] = None  # d_c + d_r stored per layer per token

    def kv_bytes_per_token(self, seq_len: int = 1) -> float:
        """Exact average KV-cache bytes per token for a sequence of length seq_len."""
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        return self.kv_total_bytes(seq_len) / seq_len

    def kv_total_bytes(self, seq_len: int, cached_prefix_tokens: int = 0) -> int:
        """Total uncached KV-cache bytes that must be transferred for a sequence.

        For standard GQA: 2 * n_layers * n_kv_heads * head_dim * kv_bytes_per_elem * uncached_len.
        For MLA: n_layers * mla_latent_dim * kv_bytes_per_elem * uncached_len.
        For hybrid global + sliding-window: global layers scale linearly with uncached tokens,
        while local sliding-window layers are capped at sliding_window_tokens.
        """
        if seq_len < 0 or cached_prefix_tokens < 0:
            raise ValueError("seq_len and cached_prefix_tokens must be non-negative")
        uncached = max(0, seq_len - cached_prefix_tokens)
        if uncached == 0:
            return 0

        if self.mla_latent_dim is not None:
            per_tok = self.n_layers * self.mla_latent_dim * self.kv_bytes_per_elem
            return int(round(per_tok * uncached))

        if self.global_layers is not None and self.sliding_window_tokens > 0:
            local_layers = self.n_layers - self.global_layers
            per_layer_per_tok = 2 * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem
            global_bytes = self.global_layers * per_layer_per_tok * uncached
            # Sliding-window layers only need the tail up to min(uncached, window)
            local_eff = min(uncached, self.sliding_window_tokens)
            local_bytes = local_layers * per_layer_per_tok * local_eff
            return int(round(global_bytes + local_bytes))

        per_tok = 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem
        return int(round(per_tok * uncached))

    def weight_footprint_bytes(self) -> int:
        """Total model weight footprint in bytes including unquantised BF16 layers."""
        quant_params = self.total_params_b * 1e9 * (1.0 - self.unquantised_frac)
        unquant_params = self.total_params_b * 1e9 * self.unquantised_frac
        return int(round(quant_params * self.weight_bytes_per_param + unquant_params * 2.0))


@dataclass(frozen=True)
class InterconnectSpec:
    """Physical interconnect specification for KV-cache transfer between P and D nodes."""

    name: str
    raw_bandwidth_gbps: float  # Gigabits per second (unidirectional)
    protocol_efficiency: float  # Fraction of line rate achieved for bulk KV payloads
    control_overhead_ms: float  # Handshake, descriptor registration, RDMA/NIXL setup (ms)
    connector: str = "NIXL"

    @property
    def raw_bandwidth_gb_s(self) -> float:
        """Unidirectional raw bandwidth in decimal GB/s (10^9 B/s)."""
        return self.raw_bandwidth_gbps / BITS_PER_BYTE

    @property
    def effective_bandwidth_gb_s(self) -> float:
        """Sustained goodput bandwidth in decimal GB/s (10^9 B/s)."""
        return self.raw_bandwidth_gb_s * self.protocol_efficiency

    @property
    def effective_bandwidth_gib_s(self) -> float:
        """Sustained goodput bandwidth in binary GiB/s (2^30 B/s)."""
        return (self.effective_bandwidth_gb_s * BYTES_PER_GB) / BYTES_PER_GIB


@dataclass(frozen=True)
class GPUProfile:
    """Single-GPU hardware roofline profile."""

    name: str
    hbm_capacity_gb: float  # Decimal GB as on vendor datasheet (e.g. 80.0 for H100)
    hbm_bandwidth_gb_s: float  # Decimal GB/s datasheet bandwidth
    compute_tflops: float  # Peak dense TFLOP/s at serving precision (e.g. FP8)
    mfu_prefill: float = 0.55  # Achieved compute utilisation in prefill
    hbm_util_decode: float = 0.72  # Achieved HBM bandwidth utilisation in decode
    hourly_cost_usd: float = 3.20
    cuda_overhead_gb: float = 4.5  # Runtime, activations, CUDA graphs reserve (decimal GB)

    @property
    def hbm_capacity_gib(self) -> float:
        return (self.hbm_capacity_gb * BYTES_PER_GB) / BYTES_PER_GIB

    @property
    def effective_tflops(self) -> float:
        return self.compute_tflops * self.mfu_prefill

    @property
    def effective_hbm_gb_s(self) -> float:
        return self.hbm_bandwidth_gb_s * self.hbm_util_decode


@dataclass(frozen=True)
class WorkloadProfile:
    """Serving workload characteristics and SLO targets."""

    name: str
    mean_prompt_tokens: int
    mean_output_tokens: int
    prefix_hit_ratio: float = 0.0
    cached_prefix_tokens: int = 0
    ttft_slo_ms: float = 1_000.0
    itl_slo_ms: float = 40.0
    target_rps: float = 10.0
    # Optional multimodal vision inputs (for E/P/D disaggregation)
    image_tiles_per_req: int = 0
    vit_flops_per_tile_gflop: float = 35.0
    vision_embed_mb_per_tile: float = 0.52  # ~256 tokens * 1024 dim * 2 B

    @property
    def effective_uncached_prompt(self) -> int:
        cached = int(round(self.cached_prefix_tokens * self.prefix_hit_ratio))
        return max(1, self.mean_prompt_tokens - cached)

    @property
    def prompt_to_output_ratio(self) -> float:
        return self.mean_prompt_tokens / max(1, self.mean_output_tokens)


@dataclass(frozen=True)
class KVTransferBreakdown:
    """Detailed KV-cache transfer sizing and latency breakdown."""

    model_name: str
    interconnect_name: str
    seq_len: int
    uncached_tokens: int
    kv_bytes: int
    kv_mb_decimal: float
    kv_mib_binary: float
    kv_gb_decimal: float
    kv_gib_binary: float
    effective_bw_gb_s: float
    raw_transfer_ms: float
    control_overhead_ms: float
    blocking_total_ms: float
    pipelined_exposed_ms: float
    prefill_compute_ms: float
    transfer_to_prefill_ratio: float
    bottleneck: str  # "COMPUTE_HIDDEN" | "NETWORK_BOUND"


@dataclass(frozen=True)
class ReplicaCapacity:
    """Per-replica throughput and concurrency limits under SLO constraints."""

    role: str  # "PREFILL" or "DECODE"
    gpu_name: str
    tp_degree: int
    weights_per_gpu_gb: float
    kv_headroom_per_gpu_gb: float
    max_kv_concurrent_seqs: int
    slo_max_batch_size: int
    service_time_ms: float  # Per-request prefill ms or per-step decode ms at SLO batch
    capacity_rps: float  # Requests per second per replica meeting SLO
    capacity_tok_s: float  # Tokens per second per replica (input for P, output for D)


@dataclass(frozen=True)
class PDRatioSolution:
    """Optimal disaggregated P:D fleet allocation."""

    total_gpus: int
    tp_prefill: int
    tp_decode: int
    num_prefill_replicas: int
    num_decode_replicas: int
    prefill_gpus: int
    decode_gpus: int
    unused_gpus: int
    prefill_pool_rps: float
    decode_pool_rps: float
    interconnect_cap_rps: float
    fleet_goodput_rps: float
    fleet_output_tok_s: float
    limiting_stage: str  # "PREFILL" | "DECODE" | "INTERCONNECT"
    kv_transfer_ms: float
    pipelined_kv_exposed_ms: float
    hourly_fleet_cost_usd: float
    cost_per_million_output_tokens_usd: float
    prefill_utilisation: float
    decode_utilisation: float


@dataclass(frozen=True)
class EPDStageSizing:
    """3-stage Encode / Prefill / Decode (E/P/D) multimodal pool sizing."""

    encode_gpus: int
    prefill_gpus: int
    decode_gpus: int
    encode_cap_rps: float
    prefill_cap_rps: float
    decode_cap_rps: float
    fleet_goodput_rps: float
    vision_embed_transfer_ms: float
    kv_transfer_ms: float
    limiting_stage: str
    hourly_cost_usd: float


@dataclass(frozen=True)
class ViabilityVerdict:
    """Honest architectural decision boundary: Aggregated Chunked Prefill vs Disaggregated P/D."""

    fleet_gpus: int
    workload_name: str
    interconnect_name: str
    aggregated_goodput_rps: float
    disaggregated_goodput_rps: float
    goodput_gain_pct: float
    kv_transfer_overhead_pct_of_ttft: float
    prompt_to_output_ratio: float
    recommended_architecture: str  # "AGGREGATED_CHUNKED_PREFILL" | "DISAGGREGATED_PD" | "BORDERLINE"
    reasons: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Standard reference catalogues (aligned with Chapters 8, 9, 42, 46)
# ---------------------------------------------------------------------------

def standard_models() -> Dict[str, ModelArchitecture]:
    """Return reference model architectures used across the handbook and Unit 51."""
    return {
        "qwen_32b_fp8": ModelArchitecture(
            name="Qwen-32B-class (FP8 weights, BF16 KV)",
            total_params_b=32.5,
            active_params_b=32.5,
            n_layers=64,
            n_kv_heads=8,
            head_dim=128,
            kv_bytes_per_elem=2.0,  # 262,144 B/tok = 256 KiB/tok
            weight_bytes_per_param=1.03125,
            unquantised_frac=0.035,
        ),
        "gemma4_31b_fp8": ModelArchitecture(
            name="Gemma 4 31B (FP8 weights, hybrid BF16 KV)",
            total_params_b=30.7,
            active_params_b=30.7,
            n_layers=60,
            n_kv_heads=16,
            head_dim=128,
            kv_bytes_per_elem=2.0,
            weight_bytes_per_param=1.03125,
            unquantised_frac=0.035,
            global_layers=10,
            sliding_window_tokens=4096,
        ),
        "llama33_70b_fp8": ModelArchitecture(
            name="Llama-3.3-70B-class (FP8 weights, BF16 KV)",
            total_params_b=70.6,
            active_params_b=70.6,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            kv_bytes_per_elem=2.0,  # 327,680 B/tok = 320 KiB/tok
            weight_bytes_per_param=1.03125,
            unquantised_frac=0.030,
        ),
        "llama33_70b_fp8_kv": ModelArchitecture(
            name="Llama-3.3-70B-class (FP8 weights, FP8 KV)",
            total_params_b=70.6,
            active_params_b=70.6,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            kv_bytes_per_elem=1.0,  # 163,840 B/tok = 160 KiB/tok
            weight_bytes_per_param=1.03125,
            unquantised_frac=0.030,
        ),
        "deepseek_mla_fp8": ModelArchitecture(
            name="DeepSeek-V3-class MoE (FP8 weights, BF16 MLA KV)",
            total_params_b=671.0,
            active_params_b=37.0,
            n_layers=61,
            n_kv_heads=1,
            head_dim=576,
            kv_bytes_per_elem=2.0,
            weight_bytes_per_param=1.03125,
            unquantised_frac=0.025,
            mla_latent_dim=576,  # d_c=512 + d_r=64 -> 70,272 B/tok
        ),
    }


def standard_interconnects() -> Dict[str, InterconnectSpec]:
    """Return physical interconnect specs for KV-cache transfer."""
    return {
        "nvlink4_intra": InterconnectSpec(
            name="NVLink 4.0 (intra-node, 450 GB/s uni)",
            raw_bandwidth_gbps=3_600.0,  # 450 GB/s * 8 bits/B
            protocol_efficiency=0.85,    # 382.5 GB/s sustained
            control_overhead_ms=0.25,
            connector="NIXL-NVLink",
        ),
        "ib_ndr_400g": InterconnectSpec(
            name="InfiniBand NDR 400 Gb/s RDMA",
            raw_bandwidth_gbps=400.0,    # 50.0 GB/s raw
            protocol_efficiency=0.88,    # 44.0 GB/s sustained
            control_overhead_ms=0.85,
            connector="NIXL-UCX/Mooncake",
        ),
        "roce_200g": InterconnectSpec(
            name="RoCEv2 200 Gb/s RDMA",
            raw_bandwidth_gbps=200.0,    # 25.0 GB/s raw
            protocol_efficiency=0.82,    # 20.5 GB/s sustained
            control_overhead_ms=1.20,
            connector="NIXL-RDMA",
        ),
        "eth_100g_tcp": InterconnectSpec(
            name="100 GbE TCP/IP (LMCache / socket)",
            raw_bandwidth_gbps=100.0,    # 12.5 GB/s raw
            protocol_efficiency=0.65,    # 8.125 GB/s sustained
            control_overhead_ms=3.50,
            connector="LMCache-TCP",
        ),
        "eth_25g_tcp": InterconnectSpec(
            name="25 GbE TCP/IP (commodity cloud NIC)",
            raw_bandwidth_gbps=25.0,     # 3.125 GB/s raw
            protocol_efficiency=0.60,    # 1.875 GB/s sustained
            control_overhead_ms=5.00,
            connector="LMCache-TCP",
        ),
    }


def standard_gpus() -> Dict[str, GPUProfile]:
    """Return GPU hardware profiles (all planning assumptions for Tier T0)."""
    return {
        "h100_sxm_fp8": GPUProfile(
            name="H100 SXM 80 GB (FP8)",
            hbm_capacity_gb=80.0,
            hbm_bandwidth_gb_s=3_350.0,
            compute_tflops=1_979.0,  # Dense FP8 Tensor Core peak
            mfu_prefill=0.52,
            hbm_util_decode=0.72,
            hourly_cost_usd=3.20,
            cuda_overhead_gb=4.5,
        ),
        "h200_sxm_fp8": GPUProfile(
            name="H200 SXM 141 GB (FP8)",
            hbm_capacity_gb=141.0,
            hbm_bandwidth_gb_s=4_800.0,
            compute_tflops=1_979.0,  # Same Hopper compute, +43% HBM BW, +76% HBM cap
            mfu_prefill=0.52,
            hbm_util_decode=0.74,
            hourly_cost_usd=3.95,
            cuda_overhead_gb=5.0,
        ),
        "l40s_48g_fp8": GPUProfile(
            name="L40S 48 GB (FP8)",
            hbm_capacity_gb=48.0,
            hbm_bandwidth_gb_s=864.0,
            compute_tflops=733.0,  # High FLOP/$ for prefill / ViT encode
            mfu_prefill=0.50,
            hbm_util_decode=0.70,
            hourly_cost_usd=1.15,
            cuda_overhead_gb=3.5,
        ),
        "b200_sxm_fp8": GPUProfile(
            name="B200 SXM 192 GB (FP8)",
            hbm_capacity_gb=192.0,
            hbm_bandwidth_gb_s=8_000.0,
            compute_tflops=4_500.0,
            mfu_prefill=0.50,
            hbm_util_decode=0.72,
            hourly_cost_usd=6.20,
            cuda_overhead_gb=6.5,
        ),
    }


# ---------------------------------------------------------------------------
# Core analytical physics functions
# ---------------------------------------------------------------------------

def prefill_compute_time_ms(
    model: ModelArchitecture,
    gpu: GPUProfile,
    uncached_tokens: int,
    total_context_tokens: int,
    tp_degree: int = 1,
) -> float:
    """Lower-bound prefill execution latency (ms) including GEMM + quadratic attention term.

    FLOPs = 2 * P_active * L_uncached + 4 * n_layers * n_q_heads_eff * d_h * L_uncached * L_total
    (approximating dense attention projection & flash-attention score cost).
    """
    if uncached_tokens <= 0:
        return 0.0
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    # Linear projection FLOPs: 2 FLOPs per active param per token
    gemm_flops = 2.0 * (model.active_params_b * 1e9) * uncached_tokens

    # Attention FLOPs: 2 * L_uncached * L_total * d_model * n_layers (approx with GQA ~4x kv_heads)
    est_hidden = max(4096, model.n_kv_heads * model.head_dim * 4)
    if model.global_layers is not None and model.sliding_window_tokens > 0:
        local_layers = model.n_layers - model.global_layers
        attn_flops = (
            2.0 * model.global_layers * est_hidden * uncached_tokens * total_context_tokens
            + 2.0 * local_layers * est_hidden * uncached_tokens * min(total_context_tokens, model.sliding_window_tokens)
        )
    else:
        attn_flops = 2.0 * model.n_layers * est_hidden * uncached_tokens * total_context_tokens

    total_flops = gemm_flops + attn_flops
    # Tensor-parallel all-reduce efficiency discount (~3% per doubling)
    tp_eff = 1.0 - 0.03 * math.log2(tp_degree) if tp_degree > 1 else 1.0
    eff_flops_per_s = tp_degree * gpu.effective_tflops * 1e12 * max(0.75, tp_eff)
    compute_ms = (total_flops / eff_flops_per_s) * 1_000.0
    # Add small kernel launch & all-reduce base overhead
    comm_ms = 0.0 if tp_degree == 1 else 0.12 * model.n_layers * math.log2(tp_degree) * 0.15
    return compute_ms + comm_ms


def kv_transfer_latency(
    model: ModelArchitecture,
    interconnect: InterconnectSpec,
    seq_len: int,
    cached_prefix_tokens: int = 0,
    gpu_for_overlap: Optional[GPUProfile] = None,
    tp_prefill: int = 1,
    kv_compression_ratio: float = 1.0,
) -> KVTransferBreakdown:
    """Compute exact KV-cache transfer footprint and blocking vs layer-pipelined latency."""
    if kv_compression_ratio <= 0:
        raise ValueError("kv_compression_ratio must be positive")
    uncached = max(0, seq_len - cached_prefix_tokens)
    raw_bytes = model.kv_total_bytes(seq_len, cached_prefix_tokens)
    xfer_bytes = int(round(raw_bytes / kv_compression_ratio))

    bw_gb_s = interconnect.effective_bandwidth_gb_s
    raw_xfer_ms = (xfer_bytes / (bw_gb_s * BYTES_PER_GB)) * 1_000.0 if xfer_bytes > 0 else 0.0
    blocking_ms = interconnect.control_overhead_ms + raw_xfer_ms if xfer_bytes > 0 else 0.0

    # Prefill compute time to evaluate overlap with layer-wise streaming
    if gpu_for_overlap is not None and uncached > 0:
        prefill_ms = prefill_compute_time_ms(model, gpu_for_overlap, uncached, seq_len, tp_prefill)
    else:
        prefill_ms = 0.0

    if xfer_bytes == 0:
        pipelined_ms = 0.0
    elif prefill_ms > 0.0 and model.n_layers > 1:
        # Layer i KV is pushed asynchronously while layer i+1 prefills.
        # Exposed tail is max(last layer transfer, total transfer - (L-1)/L * prefill_ms)
        last_layer_ms = raw_xfer_ms / model.n_layers
        overlap_window = ((model.n_layers - 1) / model.n_layers) * prefill_ms
        pipelined_ms = interconnect.control_overhead_ms + max(last_layer_ms, raw_xfer_ms - overlap_window)
    else:
        pipelined_ms = blocking_ms

    ratio = raw_xfer_ms / prefill_ms if prefill_ms > 0 else float("inf")
    bottleneck = "NETWORK_BOUND" if raw_xfer_ms > prefill_ms and prefill_ms > 0 else "COMPUTE_HIDDEN"

    return KVTransferBreakdown(
        model_name=model.name,
        interconnect_name=interconnect.name,
        seq_len=seq_len,
        uncached_tokens=uncached,
        kv_bytes=xfer_bytes,
        kv_mb_decimal=xfer_bytes / BYTES_PER_MB,
        kv_mib_binary=xfer_bytes / BYTES_PER_MIB,
        kv_gb_decimal=xfer_bytes / BYTES_PER_GB,
        kv_gib_binary=xfer_bytes / BYTES_PER_GIB,
        effective_bw_gb_s=bw_gb_s,
        raw_transfer_ms=raw_xfer_ms,
        control_overhead_ms=interconnect.control_overhead_ms if xfer_bytes > 0 else 0.0,
        blocking_total_ms=blocking_ms,
        pipelined_exposed_ms=pipelined_ms,
        prefill_compute_ms=prefill_ms,
        transfer_to_prefill_ratio=ratio,
        bottleneck=bottleneck,
    )


def decode_step_latency_ms(
    model: ModelArchitecture,
    gpu: GPUProfile,
    batch_size: int,
    mean_context_tokens: int,
    tp_degree: int = 1,
) -> float:
    """Roofline decode step latency (ITL, ms) for a pure decode batch of size B."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    # Memory bandwidth term: read weights once + read B sequences' KV caches
    weight_bytes = model.weight_footprint_bytes()
    kv_bytes_batch = batch_size * model.kv_total_bytes(mean_context_tokens)
    total_hbm_bytes = weight_bytes + kv_bytes_batch

    tp_bw_eff = 1.0 - 0.02 * math.log2(tp_degree) if tp_degree > 1 else 1.0
    eff_bw_bytes_s = tp_degree * gpu.effective_hbm_gb_s * BYTES_PER_GB * max(0.80, tp_bw_eff)
    mem_ms = (total_hbm_bytes / eff_bw_bytes_s) * 1_000.0

    # Compute term: 2 * P_active * B FLOPs
    flops = 2.0 * (model.active_params_b * 1e9) * batch_size
    tp_comp_eff = 1.0 - 0.03 * math.log2(tp_degree) if tp_degree > 1 else 1.0
    eff_flops_s = tp_degree * gpu.effective_tflops * 1e12 * max(0.75, tp_comp_eff)
    comp_ms = (flops / eff_flops_s) * 1_000.0

    # Fixed kernel launch + TP AllReduce latency per token step
    launch_ms = 1.6 + (0.0 if tp_degree == 1 else 0.45 * math.log2(tp_degree))
    return max(mem_ms, comp_ms) + launch_ms


def replica_prefill_capacity(
    model: ModelArchitecture,
    gpu: GPUProfile,
    workload: WorkloadProfile,
    tp_degree: int = 1,
    target_util: float = 0.85,
) -> ReplicaCapacity:
    """Compute SLO-compliant request capacity for one dedicated Prefill replica."""
    weights_per_gpu_gb = (model.weight_footprint_bytes() / BYTES_PER_GB) / tp_degree
    kv_headroom_gb = gpu.hbm_capacity_gb - weights_per_gpu_gb - gpu.cuda_overhead_gb
    if kv_headroom_gb <= 1.0:
        raise ValueError(
            f"Model {model.name} does not fit on {tp_degree}x {gpu.name} "
            f"(weights/GPU={weights_per_gpu_gb:.2f} GB, headroom={kv_headroom_gb:.2f} GB)"
        )

    uncached = workload.effective_uncached_prompt
    t_prefill_ms = prefill_compute_time_ms(
        model, gpu, uncached, workload.mean_prompt_tokens, tp_degree
    )
    kv_per_seq_gb = model.kv_total_bytes(workload.mean_prompt_tokens) / BYTES_PER_GB
    max_kv_seqs = max(1, int(kv_headroom_gb / max(1e-6, kv_per_seq_gb)))

    # M/D/1 queueing headroom: keep utilisation below target_util and ensure E[T_queue]+T_prefill <= TTFT SLO
    # E[W_q] = rho * T_p / (2 * (1 - rho)) -> solve for rho such that T_p + E[W_q] <= 0.85 * ttft_slo_ms
    budget_ms = workload.ttft_slo_ms * 0.85
    if t_prefill_ms >= budget_ms:
        eff_util = 0.0  # Even at zero queue, single-request prefill breaches TTFT SLO
    else:
        # T_p * (1 + rho / (2*(1-rho))) <= budget_ms  =>  rho / (2*(1-rho)) <= (budget/Tp - 1) = k
        # rho <= 2k / (1 + 2k)
        k = (budget_ms / t_prefill_ms) - 1.0
        rho_slo = (2.0 * k) / (1.0 + 2.0 * k)
        eff_util = min(target_util, rho_slo)

    cap_rps = (1_000.0 / t_prefill_ms) * eff_util if t_prefill_ms > 0 else 0.0
    cap_tok_s = cap_rps * uncached

    return ReplicaCapacity(
        role="PREFILL",
        gpu_name=gpu.name,
        tp_degree=tp_degree,
        weights_per_gpu_gb=weights_per_gpu_gb,
        kv_headroom_per_gpu_gb=kv_headroom_gb,
        max_kv_concurrent_seqs=max_kv_seqs,
        slo_max_batch_size=1,
        service_time_ms=t_prefill_ms,
        capacity_rps=cap_rps,
        capacity_tok_s=cap_tok_s,
    )


def replica_decode_capacity(
    model: ModelArchitecture,
    gpu: GPUProfile,
    workload: WorkloadProfile,
    tp_degree: int = 1,
    kv_safety_margin: float = 0.85,
) -> ReplicaCapacity:
    """Compute SLO-compliant request capacity for one dedicated Decode replica."""
    weights_per_gpu_gb = (model.weight_footprint_bytes() / BYTES_PER_GB) / tp_degree
    kv_headroom_gb = gpu.hbm_capacity_gb - weights_per_gpu_gb - gpu.cuda_overhead_gb
    if kv_headroom_gb <= 1.0:
        raise ValueError(
            f"Model {model.name} does not fit on {tp_degree}x {gpu.name} "
            f"(weights/GPU={weights_per_gpu_gb:.2f} GB, headroom={kv_headroom_gb:.2f} GB)"
        )

    # Mean context during decode = prompt + 0.5 * output; peak KV allocated = prompt + output
    peak_seq = workload.mean_prompt_tokens + workload.mean_output_tokens
    mean_seq = workload.mean_prompt_tokens + workload.mean_output_tokens // 2
    kv_peak_total_gb = model.kv_total_bytes(peak_seq) / BYTES_PER_GB
    total_kv_pool_gb = kv_headroom_gb * tp_degree * kv_safety_margin
    max_kv_seqs = max(1, int(total_kv_pool_gb / max(1e-6, kv_peak_total_gb)))

    # Search largest batch size B <= max_kv_seqs whose decode step ITL <= itl_slo_ms * 0.90 (leaving p99 margin)
    itl_target_ms = workload.itl_slo_ms * 0.90
    best_b = 0
    best_step_ms = decode_step_latency_ms(model, gpu, 1, mean_seq, tp_degree)
    for b in range(1, max_kv_seqs + 1):
        step_ms = decode_step_latency_ms(model, gpu, b, mean_seq, tp_degree)
        if step_ms <= itl_target_ms:
            best_b = b
            best_step_ms = step_ms
        else:
            break

    if best_b == 0:
        cap_tok_s = 0.0
        cap_rps = 0.0
    else:
        # At batch best_b, replica emits best_b output tokens every best_step_ms
        cap_tok_s = (best_b / best_step_ms) * 1_000.0
        cap_rps = cap_tok_s / max(1, workload.mean_output_tokens)

    return ReplicaCapacity(
        role="DECODE",
        gpu_name=gpu.name,
        tp_degree=tp_degree,
        weights_per_gpu_gb=weights_per_gpu_gb,
        kv_headroom_per_gpu_gb=kv_headroom_gb,
        max_kv_concurrent_seqs=max_kv_seqs,
        slo_max_batch_size=best_b,
        service_time_ms=best_step_ms,
        capacity_rps=cap_rps,
        capacity_tok_s=cap_tok_s,
    )


def solve_pd_ratio(
    total_gpus: int,
    prefill_gpu: GPUProfile,
    decode_gpu: GPUProfile,
    model: ModelArchitecture,
    workload: WorkloadProfile,
    interconnect: InterconnectSpec,
    tp_prefill: int = 1,
    tp_decode: int = 1,
    layerwise_pipelined: bool = True,
    kv_compression_ratio: float = 1.0,
) -> PDRatioSolution:
    """Solve integer (N_P, N_D) allocation maximising SLO-qualified fleet goodput."""
    if total_gpus < tp_prefill + tp_decode:
        raise ValueError(
            f"Need at least tp_prefill + tp_decode = {tp_prefill + tp_decode} GPUs for disaggregation, "
            f"got {total_gpus}"
        )

    xfer = kv_transfer_latency(
        model=model,
        interconnect=interconnect,
        seq_len=workload.mean_prompt_tokens,
        cached_prefix_tokens=int(round(workload.cached_prefix_tokens * workload.prefix_hit_ratio)),
        gpu_for_overlap=prefill_gpu,
        tp_prefill=tp_prefill,
        kv_compression_ratio=kv_compression_ratio,
    )
    eff_xfer_ms = xfer.pipelined_exposed_ms if layerwise_pipelined else xfer.blocking_total_ms

    # Subtract exposed KV transfer latency from prefill TTFT budget
    adj_ttft_ms = max(1.0, workload.ttft_slo_ms - eff_xfer_ms)
    prefill_workload = WorkloadProfile(
        name=workload.name,
        mean_prompt_tokens=workload.mean_prompt_tokens,
        mean_output_tokens=workload.mean_output_tokens,
        prefix_hit_ratio=workload.prefix_hit_ratio,
        cached_prefix_tokens=workload.cached_prefix_tokens,
        ttft_slo_ms=adj_ttft_ms,
        itl_slo_ms=workload.itl_slo_ms,
        target_rps=workload.target_rps,
    )

    p_cap = replica_prefill_capacity(model, prefill_gpu, prefill_workload, tp_prefill)
    d_cap = replica_decode_capacity(model, decode_gpu, workload, tp_decode)

    # Interconnect aggregate throughput ceiling per Prefill replica NIC/NVLink
    kv_gb_per_req = max(1e-9, xfer.kv_gb_decimal)
    link_rps_per_p = interconnect.effective_bandwidth_gb_s / kv_gb_per_req

    best_sol: Optional[PDRatioSolution] = None
    max_np = (total_gpus - tp_decode) // tp_prefill
    for n_p in range(1, max_np + 1):
        rem_gpus = total_gpus - n_p * tp_prefill
        n_d = rem_gpus // tp_decode
        if n_d < 1:
            continue
        used_p = n_p * tp_prefill
        used_d = n_d * tp_decode
        unused = total_gpus - used_p - used_d

        pool_p_rps = n_p * p_cap.capacity_rps
        pool_d_rps = n_d * d_cap.capacity_rps
        # Aggregate interconnect cap scales with min(n_p, n_d) links for point-to-point RDMA/NVLink
        link_cap_rps = min(n_p, n_d) * link_rps_per_p

        goodput_rps = min(pool_p_rps, pool_d_rps, link_cap_rps)
        if goodput_rps == link_cap_rps and link_cap_rps < min(pool_p_rps, pool_d_rps):
            limiting = "INTERCONNECT"
        elif pool_p_rps <= pool_d_rps:
            limiting = "PREFILL"
        else:
            limiting = "DECODE"

        out_tok_s = goodput_rps * workload.mean_output_tokens
        hourly_cost = used_p * prefill_gpu.hourly_cost_usd + used_d * decode_gpu.hourly_cost_usd
        if out_tok_s > 0:
            tokens_per_hour = out_tok_s * 3_600.0
            cost_per_m_tok = (hourly_cost / tokens_per_hour) * 1_000_000.0
        else:
            cost_per_m_tok = float("inf")

        p_util = goodput_rps / pool_p_rps if pool_p_rps > 0 else 0.0
        d_util = goodput_rps / pool_d_rps if pool_d_rps > 0 else 0.0

        cand = PDRatioSolution(
            total_gpus=total_gpus,
            tp_prefill=tp_prefill,
            tp_decode=tp_decode,
            num_prefill_replicas=n_p,
            num_decode_replicas=n_d,
            prefill_gpus=used_p,
            decode_gpus=used_d,
            unused_gpus=unused,
            prefill_pool_rps=pool_p_rps,
            decode_pool_rps=pool_d_rps,
            interconnect_cap_rps=link_cap_rps,
            fleet_goodput_rps=goodput_rps,
            fleet_output_tok_s=out_tok_s,
            limiting_stage=limiting,
            kv_transfer_ms=xfer.blocking_total_ms,
            pipelined_kv_exposed_ms=xfer.pipelined_exposed_ms,
            hourly_fleet_cost_usd=hourly_cost,
            cost_per_million_output_tokens_usd=cost_per_m_tok,
            prefill_utilisation=p_util,
            decode_utilisation=d_util,
        )
        if best_sol is None or cand.fleet_goodput_rps > best_sol.fleet_goodput_rps + 1e-9 or (
            abs(cand.fleet_goodput_rps - best_sol.fleet_goodput_rps) <= 1e-9
            and cand.hourly_fleet_cost_usd < best_sol.hourly_fleet_cost_usd
        ):
            best_sol = cand

    assert best_sol is not None
    return best_sol


def solve_epd_multimodal(
    total_gpus: int,
    encode_gpu: GPUProfile,
    prefill_gpu: GPUProfile,
    decode_gpu: GPUProfile,
    model: ModelArchitecture,
    workload: WorkloadProfile,
    interconnect: InterconnectSpec,
    tp_prefill: int = 1,
    tp_decode: int = 1,
) -> EPDStageSizing:
    """Solve 3-stage Encode (ViT) / Prefill / Decode allocation for high-res VLM pipelines."""
    if workload.image_tiles_per_req <= 0:
        raise ValueError("E/P/D requires image_tiles_per_req > 0")
    if total_gpus < 1 + tp_prefill + tp_decode:
        raise ValueError("total_gpus too small for 3-stage E/P/D split")

    # Vision encoder FLOPs per request
    vit_flops_req = workload.image_tiles_per_req * workload.vit_flops_per_tile_gflop * 1e9
    eff_vit_flops_s = encode_gpu.effective_tflops * 1e12 * 0.65  # ViT batching efficiency
    encode_time_s = vit_flops_req / eff_vit_flops_s
    encode_cap_per_gpu = (1.0 / encode_time_s) * 0.85

    # Vision embedding transfer E -> P (tiny compared to KV cache!)
    embed_bytes = workload.image_tiles_per_req * workload.vision_embed_mb_per_tile * BYTES_PER_MB
    embed_xfer_ms = interconnect.control_overhead_ms + (
        embed_bytes / (interconnect.effective_bandwidth_gb_s * BYTES_PER_GB)
    ) * 1_000.0

    # Reduce TTFT budget by encode + embed transfer
    rem_ttft_ms = max(10.0, workload.ttft_slo_ms - (encode_time_s * 1_000.0) - embed_xfer_ms)
    sub_wl = WorkloadProfile(
        name=workload.name,
        mean_prompt_tokens=workload.mean_prompt_tokens,
        mean_output_tokens=workload.mean_output_tokens,
        prefix_hit_ratio=workload.prefix_hit_ratio,
        cached_prefix_tokens=workload.cached_prefix_tokens,
        ttft_slo_ms=rem_ttft_ms,
        itl_slo_ms=workload.itl_slo_ms,
        target_rps=workload.target_rps,
    )

    best: Optional[EPDStageSizing] = None
    max_e = total_gpus - tp_prefill - tp_decode
    for n_e in range(1, max_e + 1):
        pd_gpus = total_gpus - n_e
        pd_sol = solve_pd_ratio(
            total_gpus=pd_gpus,
            prefill_gpu=prefill_gpu,
            decode_gpu=decode_gpu,
            model=model,
            workload=sub_wl,
            interconnect=interconnect,
            tp_prefill=tp_prefill,
            tp_decode=tp_decode,
            layerwise_pipelined=True,
        )
        e_cap = n_e * encode_cap_per_gpu
        goodput = min(e_cap, pd_sol.fleet_goodput_rps)
        limiting = "ENCODE" if e_cap < pd_sol.fleet_goodput_rps else pd_sol.limiting_stage
        hourly_cost = n_e * encode_gpu.hourly_cost_usd + pd_sol.hourly_fleet_cost_usd
        cand = EPDStageSizing(
            encode_gpus=n_e,
            prefill_gpus=pd_sol.prefill_gpus,
            decode_gpus=pd_sol.decode_gpus,
            encode_cap_rps=e_cap,
            prefill_cap_rps=pd_sol.prefill_pool_rps,
            decode_cap_rps=pd_sol.decode_pool_rps,
            fleet_goodput_rps=goodput,
            vision_embed_transfer_ms=embed_xfer_ms,
            kv_transfer_ms=pd_sol.pipelined_kv_exposed_ms,
            limiting_stage=limiting,
            hourly_cost_usd=hourly_cost,
        )
        if best is None or cand.fleet_goodput_rps > best.fleet_goodput_rps + 1e-9:
            best = cand

    assert best is not None
    return best


def aggregated_chunked_capacity_rps(
    total_gpus: int,
    gpu: GPUProfile,
    model: ModelArchitecture,
    workload: WorkloadProfile,
    tp_degree: int = 1,
    chunk_tokens: int = 512,
    auto_tune_chunk: bool = True,
) -> float:
    """Analytical SLO-compliant goodput ceiling for an aggregated chunked-prefill pool.

    Captures the true co-location penalty:
    - Each decode step piggybacks up to `chunk_tokens` of prefill, inflating decode step ITL.
    - Consequently, max decode batch B meeting ITL SLO shrinks relative to pure decode, AND
      a fraction of GPU cycles is spent on prefill chunks rather than pure decode steps.
    - When `auto_tune_chunk=True`, searches candidate chunk sizes {128, 256, 512, 1024, 2048}
      and returns the highest SLO-compliant goodput achievable by chunked prefill.
    """
    n_replicas = total_gpus // tp_degree
    if n_replicas < 1:
        return 0.0

    weights_per_gpu_gb = (model.weight_footprint_bytes() / BYTES_PER_GB) / tp_degree
    kv_headroom_gb = gpu.hbm_capacity_gb - weights_per_gpu_gb - gpu.cuda_overhead_gb
    if kv_headroom_gb <= 1.0:
        return 0.0

    mean_seq = workload.mean_prompt_tokens + workload.mean_output_tokens // 2
    peak_seq = workload.mean_prompt_tokens + workload.mean_output_tokens
    max_kv_seqs = max(
        1,
        int((kv_headroom_gb * tp_degree * 0.85) / max(1e-6, model.kv_total_bytes(peak_seq) / BYTES_PER_GB)),
    )
    uncached = workload.effective_uncached_prompt
    itl_budget = workload.itl_slo_ms * 0.90
    t_prefill_s = prefill_compute_time_ms(
        model, gpu, uncached, workload.mean_prompt_tokens, tp_degree
    ) / 1_000.0

    candidates = [128, 256, 512, 1024, 2048] if auto_tune_chunk else [chunk_tokens]
    best_fleet_rps = 0.0

    for c_tok in candidates:
        chunk_compute_ms = prefill_compute_time_ms(
            model, gpu, c_tok, workload.mean_prompt_tokens, tp_degree
        )
        chunks_per_req = math.ceil(uncached / c_tok)

        # Under co-located chunked prefill, mixed step time = pure_decode_step(B) + 0.82 * chunk_compute_ms
        best_b = 0
        best_mixed_step_ms = 0.0
        for b in range(1, max_kv_seqs + 1):
            pure_d_ms = decode_step_latency_ms(model, gpu, b, mean_seq, tp_degree)
            mixed_ms = pure_d_ms + 0.82 * chunk_compute_ms
            if mixed_ms <= itl_budget:
                best_b = b
                best_mixed_step_ms = mixed_ms
            else:
                break

        if best_b == 0:
            continue

        # A request needs chunks_per_req mixed steps to finish prefill (TTFT lower bound)
        ttft_chunked_ms = chunks_per_req * best_mixed_step_ms
        if ttft_chunked_ms > workload.ttft_slo_ms * 0.92:
            continue

        # Time-conservation bound per replica:
        # Each request consumes t_prefill_s of prefill + (L_out / best_b) * pure_d_s of decode,
        # plus co-location kernel & chunk scheduling overhead (~10%).
        pure_d_s = decode_step_latency_ms(model, gpu, best_b, mean_seq, tp_degree) / 1_000.0
        t_decode_req_s = (workload.mean_output_tokens / best_b) * pure_d_s
        r_per_replica = 0.82 / (1.10 * (t_prefill_s + t_decode_req_s))
        # Also bounded by decode concurrency ceiling under mixed steps
        decode_ceiling_rps = (best_b / (workload.mean_output_tokens * (best_mixed_step_ms / 1_000.0)))
        eff_r = min(r_per_replica, decode_ceiling_rps)
        best_fleet_rps = max(best_fleet_rps, n_replicas * eff_r)

    return best_fleet_rps


def evaluate_viability_boundary(
    fleet_gpus: int,
    gpu: GPUProfile,
    model: ModelArchitecture,
    workload: WorkloadProfile,
    interconnect: InterconnectSpec,
    tp_degree: int = 1,
    chunk_tokens: int = 1024,
) -> ViabilityVerdict:
    """Honest architectural boundary evaluator: Aggregated Chunked Prefill vs Disaggregated P/D."""
    agg_rps = aggregated_chunked_capacity_rps(
        total_gpus=fleet_gpus,
        gpu=gpu,
        model=model,
        workload=workload,
        tp_degree=tp_degree,
        chunk_tokens=chunk_tokens,
    )

    reasons: List[str] = []
    if fleet_gpus < 2 * tp_degree:
        return ViabilityVerdict(
            fleet_gpus=fleet_gpus,
            workload_name=workload.name,
            interconnect_name=interconnect.name,
            aggregated_goodput_rps=agg_rps,
            disaggregated_goodput_rps=0.0,
            goodput_gain_pct=-100.0,
            kv_transfer_overhead_pct_of_ttft=0.0,
            prompt_to_output_ratio=workload.prompt_to_output_ratio,
            recommended_architecture="AGGREGATED_CHUNKED_PREFILL",
            reasons=[
                f"Fleet size ({fleet_gpus} GPUs) cannot host at least 1 Prefill + 1 Decode replica at TP={tp_degree}."
            ],
        )

    pd_sol = solve_pd_ratio(
        total_gpus=fleet_gpus,
        prefill_gpu=gpu,
        decode_gpu=gpu,
        model=model,
        workload=workload,
        interconnect=interconnect,
        tp_prefill=tp_degree,
        tp_decode=tp_degree,
        layerwise_pipelined=True,
    )
    disagg_rps = pd_sol.fleet_goodput_rps
    if agg_rps > 0:
        gain_pct = ((disagg_rps - agg_rps) / agg_rps) * 100.0
    elif disagg_rps > 0:
        gain_pct = 100.0
    else:
        gain_pct = 0.0
    xfer_pct_ttft = (pd_sol.pipelined_kv_exposed_ms / workload.ttft_slo_ms) * 100.0

    # Quantisation/granularity penalty at tiny fleets (e.g. 2 GPUs forces 1:1 split even if optimal is 1:3)
    min_util = min(pd_sol.prefill_utilisation, pd_sol.decode_utilisation)
    if fleet_gpus <= 2 * tp_degree and min_util < 0.65:
        reasons.append(
            f"Small-fleet integer quantisation forces a {pd_sol.num_prefill_replicas}:{pd_sol.num_decode_replicas} split "
            f"(min pool utilisation {min_util*100:.1f}%), wasting idle capacity that an aggregated pool shares dynamically."
        )
    if xfer_pct_ttft > 20.0:
        reasons.append(
            f"Exposed KV transfer ({pd_sol.pipelined_kv_exposed_ms:.1f} ms) consumes {xfer_pct_ttft:.1f}% of the "
            f"{workload.ttft_slo_ms:.0f} ms TTFT SLO over {interconnect.name}."
        )
    if pd_sol.limiting_stage == "INTERCONNECT":
        reasons.append(
            f"Network fabric ({interconnect.effective_bandwidth_gb_s:.1f} GB/s effective) bottlenecks fleet goodput "
            f"below compute capacity."
        )
    if gain_pct >= 20.0 and xfer_pct_ttft <= 20.0 and fleet_gpus >= 4 * tp_degree:
        verdict = "DISAGGREGATED_PD"
        reasons.append(
            f"Disaggregated P/D delivers +{gain_pct:.1f}% SLO-qualified goodput "
            f"({disagg_rps:.2f} vs {agg_rps:.2f} req/s) with {pd_sol.num_prefill_replicas}P:{pd_sol.num_decode_replicas}D "
            f"and low KV transfer tax ({xfer_pct_ttft:.1f}% of TTFT SLO)."
        )
    elif gain_pct >= 10.0 and fleet_gpus >= 4 * tp_degree:
        verdict = "BORDERLINE"
        reasons.append(
            f"Modest +{gain_pct:.1f}% goodput gain; justify operational complexity (NIXL/RDMA + two pools) "
            f"only if strict ITL p99 isolation is contractually mandated."
        )
    else:
        verdict = "AGGREGATED_CHUNKED_PREFILL"
        reasons.append(
            f"Aggregated chunked prefill ({agg_rps:.2f} req/s) beats or matches disaggregated P/D "
            f"({disagg_rps:.2f} req/s; delta {gain_pct:+.1f}%) with far lower operational complexity."
        )

    return ViabilityVerdict(
        fleet_gpus=fleet_gpus,
        workload_name=workload.name,
        interconnect_name=interconnect.name,
        aggregated_goodput_rps=agg_rps,
        disaggregated_goodput_rps=disagg_rps,
        goodput_gain_pct=gain_pct,
        kv_transfer_overhead_pct_of_ttft=xfer_pct_ttft,
        prompt_to_output_ratio=workload.prompt_to_output_ratio,
        recommended_architecture=verdict,
        reasons=reasons,
    )
