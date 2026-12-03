"""Roofline, batch-scaling, and chunked-prefill interference engine (Chapter 23).

Implements the hardware and model physics underlying Framework 5 (The Capacity Envelope):
- Hardware ridge point I* = Peak FLOP/s / HBM Bandwidth (FLOP/byte), in both datasheet
  and realistic efficiency-adjusted (MFU / MBU) forms.
- Exact prefill latency (linear projections + quadratic/windowed causal attention + TP
  all-reduce overhead) and decode step latency (active weight read with MoE expert
  occupancy + KV-cache scan + TP all-reduce + kernel launch overhead).
- Batch-size scaling laws across the memory-bandwidth-bound and compute-bound regimes,
  critical batch size B*, single-sequence tok/s, ITL/TPOT, and aggregate tok/s.
- Chunked-prefill interference between piggybacked prefill chunks and active decode batches.

Unit conventions:
- Bandwidths are decimal GB/s (10^9 B/s) matching hardware data sheets.
- Compute peaks are dense (non-sparse) TFLOP/s (10^12 FLOP/s).
- Capacities are tracked in exact bytes with explicit decimal GB (10^9 B) and
  binary GiB (2^30 B) conversion helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

DECIMAL_GB = 10**9
BINARY_GIB = 2**30
TERA = 10**12


def bytes_to_gb(num_bytes: float) -> float:
    return float(num_bytes) / DECIMAL_GB


def bytes_to_gib(num_bytes: float) -> float:
    return float(num_bytes) / BINARY_GIB


@dataclass(frozen=True)
class HardwareSpec:
    """Published or planning specification for a serving accelerator."""

    key: str
    name: str
    vram_bytes: int
    hbm_bandwidth_gbs: float            # decimal GB/s (10^9 B/s)
    peak_tflops: Dict[str, float]       # dense TFLOP/s by compute precision: BF16, FP8, FP4
    interconnect_unidir_gbs: float      # per-GPU unidirectional NVLink/PCIe BW (GB/s)
    allreduce_alpha_us: float           # per-allreduce fixed sync latency (microseconds)
    kernel_overhead_ms: float = 0.45    # per-step host dispatch + launch floor (ms)
    default_mfu: float = 0.55           # realistic sustained compute utilisation (prefill / GEMM)
    default_mbu: float = 0.80           # realistic sustained HBM bandwidth utilisation (decode)
    is_unified_memory: bool = False
    usable_vram_fraction: float = 0.90
    notes: str = ""

    def __post_init__(self) -> None:
        if self.vram_bytes <= 0 or self.hbm_bandwidth_gbs <= 0:
            raise ValueError("vram_bytes and hbm_bandwidth_gbs must be positive")
        if not (0.0 < self.default_mfu <= 1.0) or not (0.0 < self.default_mbu <= 1.0):
            raise ValueError("default_mfu and default_mbu must lie in (0, 1]")

    def peak_flops(self, compute_precision: str) -> float:
        prec = compute_precision.upper()
        if prec not in self.peak_tflops:
            raise ValueError(
                f"{self.name} does not expose native compute precision {prec!r}; "
                f"available: {sorted(self.peak_tflops)}"
            )
        return self.peak_tflops[prec] * TERA

    @property
    def hbm_bandwidth_bps(self) -> float:
        return self.hbm_bandwidth_gbs * DECIMAL_GB

    def ridge_point(
        self,
        compute_precision: str,
        mfu: Optional[float] = None,
        mbu: Optional[float] = None,
        use_datasheet: bool = False,
    ) -> float:
        """Return hardware ridge point I* in FLOP/byte."""
        p_peak = self.peak_flops(compute_precision)
        b_peak = self.hbm_bandwidth_bps
        if use_datasheet:
            return p_peak / b_peak
        eta_c = self.default_mfu if mfu is None else mfu
        eta_b = self.default_mbu if mbu is None else mbu
        return (eta_c * p_peak) / (eta_b * b_peak)


@dataclass(frozen=True)
class ServingModelSpec:
    """Architectural and weight/KV footprint specification for roofline serving calculations."""

    key: str
    name: str
    total_params: int
    active_params: int
    num_layers: int
    num_full_attn_layers: int
    num_sliding_layers: int
    sliding_window: int
    hidden_size: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    kv_bytes_per_token_bf16: int        # unbounded KV bytes per token (replica total, BF16)
    kv_fixed_bytes_bf16: int            # fixed sliding-window / recurrent state per seq (BF16)
    is_moe: bool = False
    num_experts: int = 1
    active_experts: int = 1
    shared_non_expert_params: int = 0   # embeddings, attention, routers, shared experts
    # Realistic total replica weight bytes by weight precision key (matches Chapter 22)
    weight_bytes: Dict[str, int] = None  # type: ignore[assignment]
    default_weight_precision: str = "fp8"
    default_compute_precision: str = "FP8"
    max_context: int = 131072
    source_note: str = ""

    def __post_init__(self) -> None:
        if self.total_params <= 0 or self.active_params <= 0:
            raise ValueError("total_params and active_params must be positive")
        if self.active_params > self.total_params:
            raise ValueError("active_params cannot exceed total_params")
        if self.weight_bytes is None:
            raise ValueError("weight_bytes mapping is required")

    def replica_weight_bytes(self, weight_precision: str) -> int:
        key = weight_precision.lower()
        if key not in self.weight_bytes:
            raise ValueError(
                f"Model {self.key!r} has no weight footprint for {key!r}; "
                f"available: {sorted(self.weight_bytes)}"
            )
        return self.weight_bytes[key]

    def effective_bytes_per_param(self, weight_precision: str) -> float:
        return self.replica_weight_bytes(weight_precision) / float(self.total_params)

    def moe_expert_occupancy(self, num_tokens: int) -> float:
        """Expected fraction of routed experts touched across `num_tokens` tokens.

        Under uniform top-k routing over E experts, each token misses a given expert
        with probability (1 - k/E), so across T tokens the expected touched fraction is:
            f(T) = 1 - (1 - k/E)^T
        For dense models (E=1), returns 1.0.
        """
        if not self.is_moe or self.num_experts <= 1:
            return 1.0
        if num_tokens <= 0:
            return 0.0
        miss_prob = max(0.0, 1.0 - (self.active_experts / float(self.num_experts)))
        return 1.0 - (miss_prob ** num_tokens)

    def active_weight_read_bytes(
        self,
        num_tokens: int,
        weight_precision: str,
        tp_degree: int = 1,
    ) -> float:
        """Bytes of model weights read from HBM per GPU for a forward pass of `num_tokens`.

        Dense models read the full per-GPU weight shard once per step regardless of batch size.
        MoE models read shared (non-expert) weights plus the expected fraction of routed
        expert weights activated by `num_tokens`, approaching full weights at large batches.
        """
        if tp_degree < 1:
            raise ValueError("tp_degree must be >= 1")
        total_w = float(self.replica_weight_bytes(weight_precision))
        if not self.is_moe or self.num_experts <= 1:
            return total_w / tp_degree

        shared_frac = min(1.0, max(0.0, self.shared_non_expert_params / float(self.total_params)))
        expert_frac = 1.0 - shared_frac
        occ = self.moe_expert_occupancy(num_tokens)
        active_frac = shared_frac + expert_frac * occ
        return (total_w * active_frac) / tp_degree

    def kv_cache_bytes_per_seq(
        self,
        seq_len: int,
        kv_precision: str = "bf16",
        tp_degree: int = 1,
    ) -> float:
        """Per-GPU KV cache bytes held for one sequence of length `seq_len`."""
        if seq_len < 0 or tp_degree < 1:
            raise ValueError("seq_len must be >= 0 and tp_degree >= 1")
        prec = kv_precision.lower()
        scale = {"bf16": 1.0, "fp16": 1.0, "fp8": 0.5, "int8": 0.5}.get(prec)
        if scale is None:
            raise ValueError(f"Unsupported kv_precision: {kv_precision!r}")
        kv_shard = min(tp_degree, max(1, self.num_kv_heads))
        # Fixed sliding-window state saturates once seq_len >= sliding_window
        fixed_ratio = 1.0
        if self.num_sliding_layers > 0 and self.sliding_window > 0:
            fixed_ratio = min(1.0, seq_len / float(self.sliding_window))
        total_seq_bytes = (self.kv_bytes_per_token_bf16 * seq_len + self.kv_fixed_bytes_bf16 * fixed_ratio) * scale
        return total_seq_bytes / kv_shard


# ---- Built-in Hardware Catalogue (aligned with Chapters 20, 21, and 22) ----

HARDWARE: Dict[str, HardwareSpec] = {
    "a100_sxm4_80gb": HardwareSpec(
        key="a100_sxm4_80gb",
        name="NVIDIA A100 SXM4 80 GB",
        vram_bytes=80_000_000_000,
        hbm_bandwidth_gbs=2039.0,
        peak_tflops={"BF16": 312.0, "INT8": 624.0},
        interconnect_unidir_gbs=300.0,
        allreduce_alpha_us=12.0,
        kernel_overhead_ms=0.55,
        default_mfu=0.55,
        default_mbu=0.80,
        notes="Ampere HBM2e; no native FP8/FP4 Tensor Cores.",
    ),
    "l40s_48gb": HardwareSpec(
        key="l40s_48gb",
        name="NVIDIA L40S 48 GB (PCIe)",
        vram_bytes=48_000_000_000,
        hbm_bandwidth_gbs=864.0,
        peak_tflops={"BF16": 362.05, "FP8": 733.0},
        interconnect_unidir_gbs=32.0,   # PCIe Gen4 x16 unidirectional
        allreduce_alpha_us=35.0,
        kernel_overhead_ms=0.50,
        default_mfu=0.50,
        default_mbu=0.78,
        notes="Ada Lovelace GDDR6; high compute-to-bandwidth ridge point.",
    ),
    "h100_sxm_80gb": HardwareSpec(
        key="h100_sxm_80gb",
        name="NVIDIA H100 SXM5 80 GB",
        vram_bytes=80_000_000_000,
        hbm_bandwidth_gbs=3350.0,
        peak_tflops={"BF16": 989.4, "FP8": 1978.9},
        interconnect_unidir_gbs=450.0,  # NVLink 4.0 900 GB/s bidirectional
        allreduce_alpha_us=8.0,
        kernel_overhead_ms=0.45,
        default_mfu=0.55,
        default_mbu=0.80,
        notes="Hopper HBM3; dense non-sparse Tensor Core peaks.",
    ),
    "h200_sxm_141gb": HardwareSpec(
        key="h200_sxm_141gb",
        name="NVIDIA H200 SXM 141 GB",
        vram_bytes=141_000_000_000,
        hbm_bandwidth_gbs=4800.0,
        peak_tflops={"BF16": 989.4, "FP8": 1978.9},
        interconnect_unidir_gbs=450.0,
        allreduce_alpha_us=8.0,
        kernel_overhead_ms=0.45,
        default_mfu=0.55,
        default_mbu=0.80,
        notes="Identical Hopper compute die with 141 GB HBM3e (+43.3% bandwidth).",
    ),
    "b200_sxm_192gb": HardwareSpec(
        key="b200_sxm_192gb",
        name="NVIDIA B200 SXM 192 GB",
        vram_bytes=192_000_000_000,
        hbm_bandwidth_gbs=8000.0,
        peak_tflops={"BF16": 2250.0, "FP8": 4500.0, "FP4": 9000.0},
        interconnect_unidir_gbs=900.0,  # NVLink 5.0 1800 GB/s bidirectional
        allreduce_alpha_us=6.0,
        kernel_overhead_ms=0.40,
        default_mfu=0.55,
        default_mbu=0.80,
        notes="Blackwell HBM3e with native FP4 Tensor Cores.",
    ),
    "m5_pro_48gb": HardwareSpec(
        key="m5_pro_48gb",
        name="MacBook Pro M5 Pro 48 GB (Unified)",
        vram_bytes=48 * BINARY_GIB,
        hbm_bandwidth_gbs=307.0,
        peak_tflops={"BF16": 22.0},
        interconnect_unidir_gbs=10.0,
        allreduce_alpha_us=80.0,
        kernel_overhead_ms=0.80,
        default_mfu=0.50,
        default_mbu=0.78,
        is_unified_memory=True,
        usable_vram_fraction=0.75,
        notes="Saffron Ledger standard developer laptop (Ch 9/22 planning baseline).",
    ),
    "deskside_128gb": HardwareSpec(
        key="deskside_128gb",
        name="Desk-side 128 GB Unified-Memory Box",
        vram_bytes=128 * BINARY_GIB,
        hbm_bandwidth_gbs=614.0,
        peak_tflops={"BF16": 44.0},
        interconnect_unidir_gbs=15.0,
        allreduce_alpha_us=80.0,
        kernel_overhead_ms=0.70,
        default_mfu=0.50,
        default_mbu=0.80,
        is_unified_memory=True,
        usable_vram_fraction=0.75,
        notes="Nilgiri Labs shared desk-side box (Ch 5/20/22: 96 GiB GPU budget).",
    ),
}


# ---- Built-in Model Catalogue (aligned with Chapters 5, 8, 22) ----

MODELS: Dict[str, ServingModelSpec] = {
    "llama3_8b": ServingModelSpec(
        key="llama3_8b",
        name="8B-class dense GQA (Llama-3-8B style)",
        total_params=8_030_000_000,
        active_params=8_030_000_000,
        num_layers=32,
        num_full_attn_layers=32,
        num_sliding_layers=0,
        sliding_window=0,
        hidden_size=4096,
        num_query_heads=32,
        num_kv_heads=8,
        head_dim=128,
        kv_bytes_per_token_bf16=131_072,       # 128 KiB/tok
        kv_fixed_bytes_bf16=0,
        weight_bytes={
            "bf16": 16_060_000_000,
            "fp8": 9_083_000_000,
            "mxfp4": 5_813_000_000,
        },
        default_weight_precision="fp8",
        default_compute_precision="FP8",
        source_note="Aligned with Ch 8 & Ch 22 runs/ch22/summary.json.",
    ),
    "gemma4_31b": ServingModelSpec(
        key="gemma4_31b",
        name="Gemma 4 31B (Hybrid Sliding + Global K=V)",
        total_params=30_700_000_000,
        active_params=30_700_000_000,
        num_layers=60,
        num_full_attn_layers=10,
        num_sliding_layers=50,
        sliding_window=1024,
        hidden_size=5376,
        num_query_heads=32,
        num_kv_heads=4,
        head_dim=256,
        kv_bytes_per_token_bf16=40_960,        # 40 KiB/tok (10 global layers, K=V)
        kv_fixed_bytes_bf16=838_860_800,       # 800 MiB sliding cap (50 layers x 1024)
        weight_bytes={
            "bf16": 61_400_000_000,
            "fp8": 32_118_000_000,             # 30.7B with unquantised embeddings/norms
            "mxfp4": 18_385_000_000,
        },
        default_weight_precision="fp8",
        default_compute_precision="FP8",
        max_context=262144,
        source_note="Saffron EU fallback & knowledge-assistant candidate (Ch 8/22).",
    ),
    "gemma4_26b_a4b": ServingModelSpec(
        key="gemma4_26b_a4b",
        name="Gemma 4 26B-A4B (MoE Hybrid)",
        total_params=26_000_000_000,
        active_params=4_000_000_000,
        num_layers=42,
        num_full_attn_layers=7,
        num_sliding_layers=35,
        sliding_window=1024,
        hidden_size=3584,
        num_query_heads=16,
        num_kv_heads=4,
        head_dim=256,
        kv_bytes_per_token_bf16=28_672,        # 7 global layers x 4 kv x 512 x 2B
        kv_fixed_bytes_bf16=293_601_280,       # 35 sliding layers x 1024 x 2 x 8 x 256 x 2B
        is_moe=True,
        num_experts=64,
        active_experts=8,
        shared_non_expert_params=1_800_000_000,
        weight_bytes={
            "bf16": 52_000_000_000,
            "fp8": 26_940_000_000,
            "mxfp4": 15_200_000_000,
        },
        default_weight_precision="mxfp4",
        default_compute_precision="BF16",
        source_note="Nilgiri Labs & Saffron MoE candidate (26B total / 4B active).",
    ),
    "llama3_70b": ServingModelSpec(
        key="llama3_70b",
        name="70B-class dense GQA (Llama-3-70B style)",
        total_params=70_553_706_496,
        active_params=70_553_706_496,
        num_layers=80,
        num_full_attn_layers=80,
        num_sliding_layers=0,
        sliding_window=0,
        hidden_size=8192,
        num_query_heads=64,
        num_kv_heads=8,
        head_dim=128,
        kv_bytes_per_token_bf16=327_680,       # 320 KiB/tok
        kv_fixed_bytes_bf16=0,
        weight_bytes={
            "bf16": 141_107_412_992,
            "fp8": 72_670_000_000,             # Matches Ch 22 realistic FP8 footprint
            "mxfp4": 40_570_000_000,           # Matches Ch 22 realistic MXFP4 footprint
        },
        default_weight_precision="fp8",
        default_compute_precision="FP8",
        source_note="Matches Ch 8 & Ch 22 70B dense GQA baseline.",
    ),
    "gpt_oss_20b": ServingModelSpec(
        key="gpt_oss_20b",
        name="gpt-oss-20b (MoE 21B / 3.6B active)",
        total_params=20_910_000_000,
        active_params=3_610_000_000,
        num_layers=24,
        num_full_attn_layers=12,
        num_sliding_layers=12,
        sliding_window=128,
        hidden_size=2880,
        num_query_heads=64,
        num_kv_heads=8,
        head_dim=64,
        kv_bytes_per_token_bf16=24_576,        # 12 x 2 x 8 x 64 x 2B
        kv_fixed_bytes_bf16=3_145_728,         # 12 x 128 x 2 x 8 x 64 x 2B
        is_moe=True,
        num_experts=32,
        active_experts=4,
        shared_non_expert_params=1_500_000_000,
        weight_bytes={
            "bf16": 41_820_000_000,
            "fp8": 22_070_000_000,
            "mxfp4": 12_800_000_000,
        },
        default_weight_precision="mxfp4",
        default_compute_precision="BF16",
        source_note="Saffron triage/policy & Nilgiri candidate (Ch 11/15/22).",
    ),
    "gpt_oss_120b": ServingModelSpec(
        key="gpt_oss_120b",
        name="gpt-oss-120b (MoE 117B / 5.1B active)",
        total_params=116_830_000_000,
        active_params=5_100_000_000,
        num_layers=36,
        num_full_attn_layers=18,
        num_sliding_layers=18,
        sliding_window=128,
        hidden_size=2880,
        num_query_heads=64,
        num_kv_heads=8,
        head_dim=64,
        kv_bytes_per_token_bf16=36_864,        # 18 x 2 x 8 x 64 x 2B
        kv_fixed_bytes_bf16=4_718_592,         # 18 x 128 x 2 x 8 x 64 x 2B
        is_moe=True,
        num_experts=128,
        active_experts=4,
        shared_non_expert_params=2_200_000_000,
        weight_bytes={
            "bf16": 233_660_000_000,
            "fp8": 122_030_000_000,
            "mxfp4": 69_600_000_000,           # Matches Ch 5/8/22 Aldermoor planning upper bound
        },
        default_weight_precision="mxfp4",
        default_compute_precision="BF16",
        source_note="Aldermoor records summarisation & Saffron triage (Ch 8/22).",
    ),
}


@dataclass(frozen=True)
class PrefillResult:
    """Analytical roofline breakdown for a single prefill pass."""

    prompt_tokens: int
    tp_degree: int
    total_flops: float
    linear_flops: float
    attention_flops: float
    bytes_moved_per_gpu: float
    arithmetic_intensity: float
    ridge_point_eff: float
    regime: str                        # "compute_bound" | "bandwidth_bound"
    compute_time_s: float
    memory_time_s: float
    comm_time_s: float
    overhead_time_s: float
    prefill_time_s: float
    prefill_tok_per_s: float


@dataclass(frozen=True)
class DecodeStepResult:
    """Analytical roofline breakdown for one continuous-batching decode step."""

    batch_size: int
    context_len: int
    tp_degree: int
    total_flops: float
    linear_flops: float
    attention_flops: float
    weight_bytes_per_gpu: float
    kv_bytes_per_gpu: float
    total_bytes_per_gpu: float
    arithmetic_intensity: float
    ridge_point_eff: float
    regime: str                        # "bandwidth_bound" | "compute_bound"
    compute_time_ms: float
    memory_time_ms: float
    comm_time_ms: float
    overhead_time_ms: float
    itl_ms: float                      # step duration = per-user Inter-Token Latency (ms)
    per_user_tok_per_s: float          # 1000 / itl_ms
    aggregate_tok_per_s: float         # batch_size * per_user_tok_per_s


@dataclass(frozen=True)
class ChunkedStepResult:
    """Roofline analysis of a fused decode + chunked-prefill step (Sarathi / vLLM v1)."""

    decode_batch: int
    chunk_tokens: int
    prompt_len: int
    mean_decode_ctx: int
    tp_degree: int
    pure_decode_itl_ms: float
    mixed_step_itl_ms: float
    itl_inflation_factor: float
    chunks_per_prompt: int
    chunked_ttft_ms: float
    isolated_prefill_ms: float
    regime: str


def tp_allreduce_time_s(
    num_tokens: int,
    model: ServingModelSpec,
    hw: HardwareSpec,
    tp_degree: int,
    act_bytes_per_elem: int = 2,
) -> float:
    """Ring/NVSwitch all-reduce communication latency across all layers for one forward pass.

    Each transformer layer performs 2 all-reduces (post-attention O-proj and post-FFN down-proj).
    Message size per all-reduce is M = num_tokens * hidden_size * act_bytes_per_elem.
    Ring bandwidth term per all-reduce: 2 * (TP - 1) / TP * M / B_unidir.
    """
    if tp_degree <= 1 or num_tokens <= 0:
        return 0.0
    num_collectives = 2 * model.num_layers
    msg_bytes = float(num_tokens * model.hidden_size * act_bytes_per_elem)
    alpha_s = hw.allreduce_alpha_us * 1e-6
    bw_bps = hw.interconnect_unidir_gbs * DECIMAL_GB
    ring_factor = 2.0 * (tp_degree - 1.0) / float(tp_degree)
    per_collective_s = alpha_s + ring_factor * (msg_bytes / bw_bps)
    return num_collectives * per_collective_s


def evaluate_prefill(
    model: ServingModelSpec,
    hw: HardwareSpec,
    prompt_tokens: int,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
    cached_prefix_tokens: int = 0,
) -> PrefillResult:
    """Compute exact roofline prefill latency for a prompt (with optional KV prefix cache hit).

    Uncached tokens U = prompt_tokens - cached_prefix_tokens execute linear projections
    (2 * N_active * U FLOPs) and causal attention against both the cached prefix and themselves.
    """
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be >= 1")
    if cached_prefix_tokens < 0 or cached_prefix_tokens >= prompt_tokens:
        raise ValueError("cached_prefix_tokens must lie in [0, prompt_tokens - 1]")
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    w_prec = (weight_precision or model.default_weight_precision).lower()
    c_prec = (compute_precision or model.default_compute_precision).upper()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    eta_c = hw.default_mfu if mfu is None else mfu
    eta_b = hw.default_mbu if mbu is None else mbu

    uncached = prompt_tokens - cached_prefix_tokens
    # Linear projections: 2 FLOPs per MAC (multiply-add) per active parameter per uncached token
    linear_flops = 2.0 * float(model.active_params) * float(uncached)

    # Causal self-attention (QK^T and AV = 4 * d_attn per pair, half for causal triangle -> 2 * d_attn):
    # Uncached tokens attend to all cached_prefix_tokens (rectangle: uncached * cached_prefix)
    # plus causal lower triangle over themselves (0.5 * uncached^2).
    # Multiply by 4 * (n_q_heads * head_dim) for full rectangle, 2 * d_attn for causal triangle.
    d_attn = float(model.num_query_heads * model.head_dim)
    full_pairs = float(uncached) * float(cached_prefix_tokens) + 0.5 * float(uncached) * float(uncached)
    full_attn_flops = 4.0 * float(model.num_full_attn_layers) * d_attn * full_pairs

    # Sliding window layers cap attention span at min(context, window)
    if model.num_sliding_layers > 0 and model.sliding_window > 0:
        eff_span = min(float(prompt_tokens), float(model.sliding_window))
        slide_pairs = float(uncached) * eff_span * 0.5 if prompt_tokens <= model.sliding_window else float(uncached) * eff_span
        slide_attn_flops = 4.0 * float(model.num_sliding_layers) * d_attn * slide_pairs
    else:
        slide_attn_flops = 0.0

    attention_flops = full_attn_flops + slide_attn_flops
    total_flops = linear_flops + attention_flops

    # HBM bytes per GPU: read active weights once + write new KV + read cached prefix KV (if any)
    w_bytes = model.active_weight_read_bytes(uncached, w_prec, tp_degree=tp_degree)
    kv_write = model.kv_cache_bytes_per_seq(uncached, kv_precision=kv_precision, tp_degree=tp_degree)
    kv_prefix_read = (
        model.kv_cache_bytes_per_seq(cached_prefix_tokens, kv_precision=kv_precision, tp_degree=tp_degree)
        if cached_prefix_tokens > 0
        else 0.0
    )
    # Activation read/write traffic across layers (2 * layers * uncached * hidden * 2 bytes / TP)
    act_traffic = (4.0 * model.num_layers * uncached * model.hidden_size) / tp_degree
    bytes_per_gpu = w_bytes + kv_write + kv_prefix_read + act_traffic

    flops_per_gpu = total_flops / tp_degree
    ai = flops_per_gpu / bytes_per_gpu
    ridge_eff = hw.ridge_point(c_prec, mfu=eta_c, mbu=eta_b)

    compute_time_s = flops_per_gpu / (eta_c * hw.peak_flops(c_prec))
    memory_time_s = bytes_per_gpu / (eta_b * hw.hbm_bandwidth_bps)
    comm_time_s = tp_allreduce_time_s(uncached, model, hw, tp_degree)
    overhead_time_s = hw.kernel_overhead_ms * 1e-3

    regime = "compute_bound" if compute_time_s >= memory_time_s else "bandwidth_bound"
    prefill_time_s = max(compute_time_s, memory_time_s) + comm_time_s + overhead_time_s
    tok_per_s = uncached / prefill_time_s

    return PrefillResult(
        prompt_tokens=prompt_tokens,
        tp_degree=tp_degree,
        total_flops=total_flops,
        linear_flops=linear_flops,
        attention_flops=attention_flops,
        bytes_moved_per_gpu=bytes_per_gpu,
        arithmetic_intensity=ai,
        ridge_point_eff=ridge_eff,
        regime=regime,
        compute_time_s=compute_time_s,
        memory_time_s=memory_time_s,
        comm_time_s=comm_time_s,
        overhead_time_s=overhead_time_s,
        prefill_time_s=prefill_time_s,
        prefill_tok_per_s=tok_per_s,
    )


def evaluate_decode_step(
    model: ServingModelSpec,
    hw: HardwareSpec,
    batch_size: int,
    context_len: int,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
) -> DecodeStepResult:
    """Compute exact roofline latency and throughput for one batched decode step."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if context_len < 1:
        raise ValueError("context_len must be >= 1")
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    w_prec = (weight_precision or model.default_weight_precision).lower()
    c_prec = (compute_precision or model.default_compute_precision).upper()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    eta_c = hw.default_mfu if mfu is None else mfu
    eta_b = hw.default_mbu if mbu is None else mbu

    # Linear GEMM/GEMV FLOPs for B decode tokens
    linear_flops = 2.0 * float(model.active_params) * float(batch_size)

    # Attention FLOPs: each of B query tokens attends to context_len cached tokens
    # QK^T (2 * d_attn * L) + AV (2 * d_attn * L) = 4 * d_attn * L per full layer
    d_attn = float(model.num_query_heads * model.head_dim)
    full_attn_flops = 4.0 * float(model.num_full_attn_layers) * d_attn * float(batch_size) * float(context_len)
    if model.num_sliding_layers > 0 and model.sliding_window > 0:
        eff_win = min(context_len, model.sliding_window)
        slide_attn_flops = 4.0 * float(model.num_sliding_layers) * d_attn * float(batch_size) * float(eff_win)
    else:
        slide_attn_flops = 0.0
    attention_flops = full_attn_flops + slide_attn_flops
    total_flops = linear_flops + attention_flops

    # HBM traffic per GPU: read active model weights once + scan KV cache of all B sequences
    w_bytes_gpu = model.active_weight_read_bytes(batch_size, w_prec, tp_degree=tp_degree)
    kv_bytes_gpu = float(batch_size) * model.kv_cache_bytes_per_seq(
        context_len, kv_precision=kv_precision, tp_degree=tp_degree
    )
    total_bytes_gpu = w_bytes_gpu + kv_bytes_gpu

    flops_per_gpu = total_flops / tp_degree
    ai = flops_per_gpu / total_bytes_gpu
    ridge_eff = hw.ridge_point(c_prec, mfu=eta_c, mbu=eta_b)

    compute_ms = (flops_per_gpu / (eta_c * hw.peak_flops(c_prec))) * 1000.0
    memory_ms = (total_bytes_gpu / (eta_b * hw.hbm_bandwidth_bps)) * 1000.0
    comm_ms = tp_allreduce_time_s(batch_size, model, hw, tp_degree) * 1000.0
    overhead_ms = hw.kernel_overhead_ms

    regime = "compute_bound" if compute_ms >= memory_ms else "bandwidth_bound"
    itl_ms = max(compute_ms, memory_ms) + comm_ms + overhead_ms
    per_user_tps = 1000.0 / itl_ms
    agg_tps = batch_size * per_user_tps

    return DecodeStepResult(
        batch_size=batch_size,
        context_len=context_len,
        tp_degree=tp_degree,
        total_flops=total_flops,
        linear_flops=linear_flops,
        attention_flops=attention_flops,
        weight_bytes_per_gpu=w_bytes_gpu,
        kv_bytes_per_gpu=kv_bytes_gpu,
        total_bytes_per_gpu=total_bytes_gpu,
        arithmetic_intensity=ai,
        ridge_point_eff=ridge_eff,
        regime=regime,
        compute_time_ms=compute_ms,
        memory_time_ms=memory_ms,
        comm_time_ms=comm_ms,
        overhead_time_ms=overhead_ms,
        itl_ms=itl_ms,
        per_user_tok_per_s=per_user_tps,
        aggregate_tok_per_s=agg_tps,
    )


def critical_batch_size(
    model: ServingModelSpec,
    hw: HardwareSpec,
    context_len: int = 1,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
    max_search_batch: int = 4096,
) -> Optional[int]:
    """Find the smallest batch size B* at which decode becomes compute-bound.

    Returns None if KV-cache traffic caps decode arithmetic intensity strictly below
    the hardware ridge point for all B up to `max_search_batch` (which happens at
    very long contexts for models with large KV-per-token footprints).
    """
    for b in range(1, max_search_batch + 1):
        res = evaluate_decode_step(
            model,
            hw,
            batch_size=b,
            context_len=context_len,
            weight_precision=weight_precision,
            compute_precision=compute_precision,
            kv_precision=kv_precision,
            tp_degree=tp_degree,
            mfu=mfu,
            mbu=mbu,
        )
        if res.regime == "compute_bound":
            return b
    return None


def sweep_batch_scaling(
    model: ServingModelSpec,
    hw: HardwareSpec,
    batch_sizes: List[int],
    context_len: int,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
) -> List[DecodeStepResult]:
    """Evaluate decode roofline across a list of batch sizes."""
    return [
        evaluate_decode_step(
            model,
            hw,
            batch_size=b,
            context_len=context_len,
            weight_precision=weight_precision,
            compute_precision=compute_precision,
            kv_precision=kv_precision,
            tp_degree=tp_degree,
            mfu=mfu,
            mbu=mbu,
        )
        for b in batch_sizes
    ]


def evaluate_chunked_prefill_step(
    model: ServingModelSpec,
    hw: HardwareSpec,
    decode_batch: int,
    chunk_tokens: int,
    prompt_len: int,
    mean_decode_ctx: int,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
) -> ChunkedStepResult:
    """Model a fused chunked-prefill + decode iteration (Sarathi-Serve / vLLM v1).

    In a fused step, `decode_batch` running sequences advance by 1 token while a waiting
    prompt advances by `chunk_tokens`. Weights are read ONCE for all (decode_batch + chunk_tokens)
    tokens, saving HBM bandwidth compared with running prefill and decode separately,
    but the extra compute pushes the step past the ridge point and inflates per-user ITL.
    """
    if decode_batch < 0 or chunk_tokens < 1 or prompt_len < 1 or mean_decode_ctx < 1:
        raise ValueError("Invalid chunked-prefill parameters")

    w_prec = (weight_precision or model.default_weight_precision).lower()
    c_prec = (compute_precision or model.default_compute_precision).upper()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    eta_c = hw.default_mfu if mfu is None else mfu
    eta_b = hw.default_mbu if mbu is None else mbu

    # Baseline pure decode (if decode_batch > 0) and isolated prefill
    pure_decode = evaluate_decode_step(
        model, hw, max(1, decode_batch), mean_decode_ctx, w_prec, c_prec, kv_precision, tp_degree, eta_c, eta_b
    )
    iso_prefill = evaluate_prefill(
        model, hw, prompt_len, w_prec, c_prec, kv_precision, tp_degree, eta_c, eta_b
    )

    total_tokens = decode_batch + chunk_tokens
    linear_flops = 2.0 * float(model.active_params) * float(total_tokens)

    d_attn = float(model.num_query_heads * model.head_dim)
    # Decode attention FLOPs
    dec_full_attn = 4.0 * model.num_full_attn_layers * d_attn * decode_batch * mean_decode_ctx
    dec_slide_attn = (
        4.0 * model.num_sliding_layers * d_attn * decode_batch * min(mean_decode_ctx, model.sliding_window)
        if model.num_sliding_layers > 0
        else 0.0
    )
    # Chunk prefill attention FLOPs (average chunk attends to half the prompt length)
    mean_chunk_ctx = 0.5 * float(prompt_len)
    pre_full_attn = 4.0 * model.num_full_attn_layers * d_attn * chunk_tokens * mean_chunk_ctx
    pre_slide_attn = (
        4.0 * model.num_sliding_layers * d_attn * chunk_tokens * min(mean_chunk_ctx, float(model.sliding_window))
        if model.num_sliding_layers > 0
        else 0.0
    )
    total_flops = linear_flops + dec_full_attn + dec_slide_attn + pre_full_attn + pre_slide_attn

    # Fused HBM traffic: read weights ONCE for all total_tokens + decode KV scan + chunk KV read/write
    w_bytes_gpu = model.active_weight_read_bytes(total_tokens, w_prec, tp_degree=tp_degree)
    dec_kv_gpu = float(decode_batch) * model.kv_cache_bytes_per_seq(mean_decode_ctx, kv_precision, tp_degree)
    # Average chunk reads mean_chunk_ctx cached KV and writes chunk_tokens new KV
    pre_kv_gpu = model.kv_cache_bytes_per_seq(int(round(mean_chunk_ctx)) + chunk_tokens, kv_precision, tp_degree)
    total_bytes_gpu = w_bytes_gpu + dec_kv_gpu + pre_kv_gpu

    flops_per_gpu = total_flops / tp_degree
    compute_ms = (flops_per_gpu / (eta_c * hw.peak_flops(c_prec))) * 1000.0
    memory_ms = (total_bytes_gpu / (eta_b * hw.hbm_bandwidth_bps)) * 1000.0
    comm_ms = tp_allreduce_time_s(total_tokens, model, hw, tp_degree) * 1000.0
    overhead_ms = hw.kernel_overhead_ms

    regime = "compute_bound" if compute_ms >= memory_ms else "bandwidth_bound"
    mixed_step_ms = max(compute_ms, memory_ms) + comm_ms + overhead_ms
    chunks_per_prompt = math.ceil(prompt_len / float(chunk_tokens))
    chunked_ttft_ms = chunks_per_prompt * mixed_step_ms
    inflation = mixed_step_ms / pure_decode.itl_ms

    return ChunkedStepResult(
        decode_batch=decode_batch,
        chunk_tokens=chunk_tokens,
        prompt_len=prompt_len,
        mean_decode_ctx=mean_decode_ctx,
        tp_degree=tp_degree,
        pure_decode_itl_ms=pure_decode.itl_ms,
        mixed_step_itl_ms=mixed_step_ms,
        itl_inflation_factor=inflation,
        chunks_per_prompt=chunks_per_prompt,
        chunked_ttft_ms=chunked_ttft_ms,
        isolated_prefill_ms=iso_prefill.prefill_time_s * 1000.0,
        regime=regime,
    )
