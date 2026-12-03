"""Model, precision, and accelerator catalogue with exact unit conversions for Chapter 22.

All internal capacities are represented in exact integer bytes. Conversions explicitly
distinguish decimal gigabytes (1 GB = 10^9 B, used on hardware data sheets) from
binary gibibytes (1 GiB = 2^30 B = 1,073,741,824 B, reported by nvidia-smi and PyTorch).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

DECIMAL_KB = 10**3
DECIMAL_MB = 10**6
DECIMAL_GB = 10**9
DECIMAL_TB = 10**12

BINARY_KIB = 2**10
BINARY_MIB = 2**20
BINARY_GIB = 2**30
BINARY_TIB = 2**40


def bytes_to_gb(num_bytes: int | float) -> float:
    """Convert bytes to decimal gigabytes (10^9 bytes)."""
    return float(num_bytes) / DECIMAL_GB


def bytes_to_gib(num_bytes: int | float) -> float:
    """Convert bytes to binary gibibytes (2^30 bytes)."""
    return float(num_bytes) / BINARY_GIB


def bytes_to_mib(num_bytes: int | float) -> float:
    """Convert bytes to binary mebibytes (2^20 bytes)."""
    return float(num_bytes) / BINARY_MIB


def bytes_to_kib(num_bytes: int | float) -> float:
    """Convert bytes to binary kibibytes (2^10 bytes)."""
    return float(num_bytes) / BINARY_KIB


def gb_to_bytes(gb: float) -> int:
    """Convert decimal gigabytes (10^9 B) to exact integer bytes."""
    if gb < 0:
        raise ValueError("gb must be non-negative")
    return int(round(gb * DECIMAL_GB))


def gib_to_bytes(gib: float) -> int:
    """Convert binary gibibytes (2^30 B) to exact integer bytes."""
    if gib < 0:
        raise ValueError("gib must be non-negative")
    return int(round(gib * BINARY_GIB))


def gb_to_gib(gb: float) -> float:
    """Convert decimal GB to binary GiB (factor 10^9 / 2^30 ~= 0.93132257)."""
    return gb * DECIMAL_GB / BINARY_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary GiB to decimal GB (factor 2^30 / 10^9 = 1.073741824)."""
    return gib * BINARY_GIB / DECIMAL_GB


def format_capacity(num_bytes: int | float) -> str:
    """Format a byte count showing both decimal GB and binary GiB."""
    return f"{bytes_to_gb(num_bytes):.2f} GB ({bytes_to_gib(num_bytes):.2f} GiB)"


@dataclass(frozen=True)
class PrecisionSpec:
    """Numeric representation for weights or KV-cache elements.

    payload_bits: raw bits stored per element (e.g. 16 for BF16, 4 for MXFP4).
    scale_bits_per_group: total metadata bits (scales + optional zero-points) shared
        across `group_size` elements. Set to 0 for unscaled floating-point formats.
    group_size: number of elements sharing one metadata block (>= 1).
    """

    name: str
    payload_bits: float
    scale_bits_per_group: float = 0.0
    group_size: int = 1
    note: str = ""

    def __post_init__(self) -> None:
        if self.payload_bits <= 0:
            raise ValueError("payload_bits must be positive")
        if self.scale_bits_per_group < 0:
            raise ValueError("scale_bits_per_group must be non-negative")
        if self.group_size < 1:
            raise ValueError("group_size must be at least 1")

    @property
    def effective_bits_per_param(self) -> float:
        """Total average bits per parameter including block/group scale metadata."""
        return self.payload_bits + (self.scale_bits_per_group / self.group_size)

    @property
    def effective_bytes_per_param(self) -> float:
        """Total average bytes per parameter including block/group scale metadata."""
        return self.effective_bits_per_param / 8.0


PRECISIONS: Dict[str, PrecisionSpec] = {
    "fp32": PrecisionSpec(
        name="FP32",
        payload_bits=32.0,
        note="IEEE-754 single precision (4.000 B/param).",
    ),
    "bf16": PrecisionSpec(
        name="BF16",
        payload_bits=16.0,
        note="Brain floating point 16-bit (2.000 B/param).",
    ),
    "fp16": PrecisionSpec(
        name="FP16",
        payload_bits=16.0,
        note="IEEE-754 half precision (2.000 B/param).",
    ),
    "fp8": PrecisionSpec(
        name="FP8 (E4M3)",
        payload_bits=8.0,
        scale_bits_per_group=32.0,
        group_size=128 * 128,
        note="FP8 E4M3 with 128x128 FP32 block scale (~8.002 bits/param).",
    ),
    "fp8_raw": PrecisionSpec(
        name="FP8 (per-tensor)",
        payload_bits=8.0,
        scale_bits_per_group=0.0,
        group_size=1,
        note="FP8 E4M3 with negligible per-tensor scale (1.000 B/param exact).",
    ),
    "int8": PrecisionSpec(
        name="INT8 (per-channel)",
        payload_bits=8.0,
        scale_bits_per_group=16.0,
        group_size=1024,
        note="INT8 with FP16 per-channel scale (~8.016 bits/param).",
    ),
    "int4_awq_g128": PrecisionSpec(
        name="INT4 AWQ (g=128)",
        payload_bits=4.0,
        scale_bits_per_group=20.0,  # 16-bit FP16 scale + 4-bit zero-point
        group_size=128,
        note="4-bit asymmetric AWQ/GPTQ, group size 128: 4 + (16+4)/128 = 4.15625 bits/param.",
    ),
    "int4_g64": PrecisionSpec(
        name="INT4 (g=64, FP16 scale+zero)",
        payload_bits=4.0,
        scale_bits_per_group=32.0,  # 16-bit scale + 16-bit zero-point
        group_size=64,
        note="4-bit group-64 format: 4 + 32/64 = 4.500 bits/param.",
    ),
    "mxfp4": PrecisionSpec(
        name="MXFP4 (OCP E2M1)",
        payload_bits=4.0,
        scale_bits_per_group=8.0,  # 8-bit E8M0 shared exponent per 32 elements
        group_size=32,
        note="OCP Microscaling FP4: 4 + 8/32 = 4.250 bits/param (0.53125 B/param).",
    ),
    "nvfp4": PrecisionSpec(
        name="NVFP4 (Blackwell)",
        payload_bits=4.0,
        scale_bits_per_group=8.0,  # 8-bit FP8 E4M3 scale per 16 elements
        group_size=16,
        note="NVIDIA Blackwell FP4: 4 + 8/16 = 4.500 bits/param (0.5625 B/param).",
    ),
    "q4_k_m": PrecisionSpec(
        name="GGUF Q4_K_M",
        payload_bits=4.0,
        scale_bits_per_group=217.6,  # empirical ~4.85 bits/param effective across mixed 4/6-bit tensors
        group_size=256,
        note="Typical GGUF Q4_K_M effective average (~4.85 bits/param across mixed tensor types).",
    ),
}


@dataclass(frozen=True)
class LayerGroupSpec:
    """Attention or recurrent state layer group contributing to KV/state memory.

    kind:
      - 'mha' / 'mqa' / 'gqa': full-context attention layers; store K and V
        (or shared K=V if k_eq_v=True) for every token in the sequence.
      - 'sliding': sliding-window attention; retains at most `window` tokens.
      - 'mla': Multi-Head Latent Attention; stores compressed latent vector
        `latent_dim` + decoupled RoPE key `rope_dim` (+ optional `extra_per_token`).
      - 'state': constant-size recurrent state (e.g. Gated DeltaNet), independent of L.
    """

    kind: str
    layers: int
    n_kv_heads: int = 0
    head_dim: int = 0
    k_eq_v: bool = False
    window: int = 0
    latent_dim: int = 0
    rope_dim: int = 0
    extra_per_token: int = 0
    state_elements: int = 0

    def __post_init__(self) -> None:
        valid_kinds = {"mha", "mqa", "gqa", "sliding", "mla", "state"}
        if self.kind not in valid_kinds:
            raise ValueError(f"Unsupported layer group kind: {self.kind!r}")
        if self.layers < 1:
            raise ValueError("layers must be >= 1")
        if self.kind == "sliding" and self.window < 1:
            raise ValueError("sliding layer group requires window >= 1")

    def elements_per_token_per_layer(self) -> int:
        """Number of scalar elements cached per token in one layer of this group."""
        if self.kind in ("mha", "mqa", "gqa", "sliding"):
            factor = 1 if self.k_eq_v else 2
            return factor * self.n_kv_heads * self.head_dim
        if self.kind == "mla":
            return self.latent_dim + self.rope_dim + self.extra_per_token
        return 0

    def is_unbounded(self) -> bool:
        """Whether this group grows linearly with sequence length L."""
        return self.kind in ("mha", "mqa", "gqa", "mla")

    def tp_kv_shard_factor(self, tp_degree: int) -> int:
        """Effective divisor for KV memory per GPU under tensor parallelism.

        Standard tensor parallelism shards attention heads across TP ranks.
        - If tp_degree <= n_kv_heads, KV heads shard cleanly by tp_degree.
        - If tp_degree > n_kv_heads, each KV head must be replicated on
          tp_degree / n_kv_heads ranks, capping sharding at n_kv_heads.
        - MLA stores a single head-shared latent vector (c_t^KV, k_t^R) per layer,
          which cannot be head-sharded under standard TP and is replicated on every rank.
        """
        if tp_degree < 1:
            raise ValueError("tp_degree must be >= 1")
        if self.kind in ("mha", "mqa", "gqa", "sliding"):
            if self.n_kv_heads < 1:
                return 1
            return min(tp_degree, self.n_kv_heads)
        if self.kind == "mla":
            return 1
        # Recurrent state matrices typically shard across heads/channels up to TP
        return tp_degree


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for Framework 4 memory budgeting."""

    key: str
    name: str
    total_params: int
    active_params: int
    num_layers: int
    hidden_size: int
    ffn_intermediate_size: int
    vocab_size: int
    num_query_heads: int
    head_dim: int
    attention_groups: Tuple[LayerGroupSpec, ...]
    unquantised_params: int = 0
    is_moe: bool = False
    num_experts: int = 1
    active_experts: int = 1
    max_context: int = 131072
    override_mxfp4_weight_bytes: int | None = None
    source_note: str = ""

    def __post_init__(self) -> None:
        if self.total_params <= 0 or self.active_params <= 0:
            raise ValueError("Parameter counts must be positive")
        if self.active_params > self.total_params:
            raise ValueError("active_params cannot exceed total_params")
        if self.unquantised_params < 0 or self.unquantised_params > self.total_params:
            raise ValueError("unquantised_params must lie in [0, total_params]")

    @property
    def default_unquantised_params(self) -> int:
        """If unquantised_params is explicitly supplied, use it; otherwise estimate
        untied token embeddings + LM head + layer norms."""
        if self.unquantised_params > 0:
            return self.unquantised_params
        embeddings_and_head = 2 * self.vocab_size * self.hidden_size
        norms = (2 * self.num_layers + 1) * self.hidden_size
        return min(self.total_params, embeddings_and_head + norms)


@dataclass(frozen=True)
class AcceleratorSpec:
    """Hardware memory profile for GPU or unified-memory silicon."""

    key: str
    name: str
    vram_bytes: int
    nominal_gb: float
    bandwidth_gbps: float
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    is_unified_memory: bool = False
    default_os_reserve_bytes: int = 0
    default_app_reserve_bytes: int = 0
    default_gpu_fraction: float = 0.90
    base_cuda_context_bytes: int = 1_500_000_000  # 1.50 GB (~1.40 GiB) driver + cuBLAS/cuDNN
    nccl_buffer_per_gpu_bytes: int = 800_000_000  # 0.80 GB (~0.75 GiB) collective workspace when TP > 1
    source_note: str = ""

    def __post_init__(self) -> None:
        if self.vram_bytes <= 0:
            raise ValueError("vram_bytes must be positive")
        if not (0.0 < self.default_gpu_fraction <= 1.0):
            raise ValueError("default_gpu_fraction must be in (0, 1]")


# ---- Built-in Model Catalogue (aligned with Chapter 5, Chapter 8, and case-ledger.md) ----

MODELS: Dict[str, ModelSpec] = {
    "llama3_8b": ModelSpec(
        key="llama3_8b",
        name="8B-class dense GQA (Llama-3-8B style)",
        total_params=8_030_000_000,
        active_params=8_030_000_000,
        num_layers=32,
        hidden_size=4096,
        ffn_intermediate_size=14336,
        vocab_size=128256,
        num_query_heads=32,
        head_dim=128,
        attention_groups=(
            LayerGroupSpec(kind="gqa", layers=32, n_kv_heads=8, head_dim=128),
        ),
        unquantised_params=2 * 128256 * 4096 + 65 * 4096,  # ~1.05B embed+lm_head+norms
        max_context=131072,
        source_note="Matches Chapter 8 8B-class GQA: 131,072 B/tok (128 KiB/tok) at BF16.",
    ),
    "llama3_70b": ModelSpec(
        key="llama3_70b",
        name="70B-class dense GQA (Llama-3-70B style)",
        total_params=70_553_706_496,
        active_params=70_553_706_496,
        num_layers=80,
        hidden_size=8192,
        ffn_intermediate_size=28672,
        vocab_size=128256,
        num_query_heads=64,
        head_dim=128,
        attention_groups=(
            LayerGroupSpec(kind="gqa", layers=80, n_kv_heads=8, head_dim=128),
        ),
        unquantised_params=2 * 128256 * 8192 + 161 * 8192,  # ~2.10B embed+lm_head+norms
        max_context=131072,
        source_note="Matches Chapter 8 70B-class GQA: 327,680 B/tok (320 KiB/tok) at BF16.",
    ),
    "gemma4_31b": ModelSpec(
        key="gemma4_31b",
        name="Gemma 4 31B (Hybrid Sliding + Global K=V)",
        total_params=30_700_000_000,
        active_params=30_700_000_000,
        num_layers=60,
        hidden_size=5376,
        ffn_intermediate_size=21504,
        vocab_size=262144,
        num_query_heads=32,
        head_dim=256,
        attention_groups=(
            LayerGroupSpec(kind="sliding", layers=50, n_kv_heads=16, head_dim=256, window=1024),
            LayerGroupSpec(kind="gqa", layers=10, n_kv_heads=4, head_dim=512, k_eq_v=True),
        ),
        unquantised_params=262144 * 5376 + 121 * 5376,  # tied embeddings ~1.41B
        max_context=262144,
        source_note="Matches case-ledger & Ch 8: 30.7 GB at FP8; 800 MiB sliding cap + 40 KiB/tok global BF16.",
    ),
    "gemma4_26b_a4b": ModelSpec(
        key="gemma4_26b_a4b",
        name="Gemma 4 26B-A4B (MoE Hybrid)",
        total_params=26_000_000_000,
        active_params=4_000_000_000,
        num_layers=42,
        hidden_size=3584,
        ffn_intermediate_size=14336,
        vocab_size=262144,
        num_query_heads=16,
        head_dim=256,
        attention_groups=(
            LayerGroupSpec(kind="sliding", layers=35, n_kv_heads=8, head_dim=256, window=1024),
            LayerGroupSpec(kind="gqa", layers=7, n_kv_heads=4, head_dim=512, k_eq_v=True),
        ),
        unquantised_params=262144 * 3584 + 85 * 3584,
        is_moe=True,
        num_experts=64,
        active_experts=8,
        max_context=131072,
        source_note="Saffron & Nilgiri candidate MoE model (26B total, 4B active).",
    ),
    "gpt_oss_20b": ModelSpec(
        key="gpt_oss_20b",
        name="gpt-oss-20b (MoE 21B / 3.6B active)",
        total_params=20_910_000_000,
        active_params=3_610_000_000,
        num_layers=24,
        hidden_size=2880,
        ffn_intermediate_size=2880,
        vocab_size=201088,
        num_query_heads=64,
        head_dim=64,
        attention_groups=(
            LayerGroupSpec(kind="sliding", layers=12, n_kv_heads=8, head_dim=64, window=128),
            LayerGroupSpec(kind="gqa", layers=12, n_kv_heads=8, head_dim=64),
        ),
        unquantised_params=2 * 201088 * 2880,
        is_moe=True,
        num_experts=32,
        active_experts=4,
        max_context=131072,
        source_note="Saffron local triage/policy persona (Ch 9, 11, 15).",
    ),
    "gpt_oss_120b": ModelSpec(
        key="gpt_oss_120b",
        name="gpt-oss-120b (MoE 117B / 5.1B active)",
        total_params=116_830_000_000,
        active_params=5_100_000_000,
        num_layers=36,
        hidden_size=2880,
        ffn_intermediate_size=2880,
        vocab_size=201088,
        num_query_heads=64,
        head_dim=64,
        attention_groups=(
            LayerGroupSpec(kind="sliding", layers=18, n_kv_heads=8, head_dim=64, window=128),
            LayerGroupSpec(kind="gqa", layers=18, n_kv_heads=8, head_dim=64),
        ),
        unquantised_params=5_200_000_000,  # embeddings, lm_head, attention projections & routers kept BF16
        is_moe=True,
        num_experts=128,
        active_experts=4,
        max_context=131072,
        override_mxfp4_weight_bytes=69_600_000_000,  # Chapter 5/8 Aldermoor planning upper bound (69.6 GB)
        source_note="Matches Ch 5 & Ch 8 Aldermoor sizing: 69.6 GB planning upper bound; 36,864 B/tok full + 4.72 MB sliding.",
    ),
    "qwen3_5_397b_a17b": ModelSpec(
        key="qwen3_5_397b_a17b",
        name="Qwen3.5-397B-A17B (MoE Hybrid GQA + DeltaNet)",
        total_params=397_000_000_000,
        active_params=17_000_000_000,
        num_layers=60,
        hidden_size=5120,
        ffn_intermediate_size=1536,
        vocab_size=152064,
        num_query_heads=32,
        head_dim=256,
        attention_groups=(
            LayerGroupSpec(kind="gqa", layers=15, n_kv_heads=2, head_dim=256),
            LayerGroupSpec(kind="state", layers=45, state_elements=64 * 128 * 128),
        ),
        unquantised_params=4_500_000_000,
        is_moe=True,
        num_experts=512,
        active_experts=10,
        max_context=262144,
        source_note="Matches Ch 5 & Ch 8: 211 GB MXFP4 weights; 30 KiB/tok full + 90 MiB DeltaNet state at BF16.",
    ),
    "deepseek_v3": ModelSpec(
        key="deepseek_v3",
        name="DeepSeek-V3 (MoE 671B / 37B active, MLA)",
        total_params=671_000_000_000,
        active_params=37_000_000_000,
        num_layers=61,
        hidden_size=7168,
        ffn_intermediate_size=2048,
        vocab_size=129280,
        num_query_heads=128,
        head_dim=128,
        attention_groups=(
            LayerGroupSpec(kind="mla", layers=61, latent_dim=512, rope_dim=64),
        ),
        unquantised_params=8_000_000_000,
        is_moe=True,
        num_experts=256,
        active_experts=8,
        max_context=163840,
        source_note="Matches Ch 8 MLA: 61 x (512 + 64) x 2 B = 70,272 B/tok (68.625 KiB/tok) at BF16.",
    ),
}


# ---- Built-in Accelerator Catalogue ----
# Note: NVIDIA H100/H200/B200 data sheets quote capacity in decimal GB (80 GB, 141 GB, 192 GB),
# although physical HBM stacks are often power-of-two GiB or slightly trimmed by ECC/row-remapping.
# For exact continuity with Chapter 8 (where H100 usable = 0.90 x 80e9 = 72.0 GB), we store
# HBM nominal capacity in exact bytes matching the handbook's decimal-GB planning baseline and
# expose binary GiB equivalents explicitly everywhere.

ACCELERATORS: Dict[str, AcceleratorSpec] = {
    "h100_sxm_80gb": AcceleratorSpec(
        key="h100_sxm_80gb",
        name="NVIDIA H100 SXM 80 GB",
        vram_bytes=80_000_000_000,
        nominal_gb=80.0,
        bandwidth_gbps=3350.0,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        default_gpu_fraction=0.90,
        base_cuda_context_bytes=1_600_000_000,  # 1.60 GB (~1.49 GiB)
        nccl_buffer_per_gpu_bytes=800_000_000,
        source_note="NVIDIA H100 SXM data sheet: 80 GB HBM3 (74.51 GiB), 3.35 TB/s, 989 TFLOP/s BF16.",
    ),
    "h200_sxm_141gb": AcceleratorSpec(
        key="h200_sxm_141gb",
        name="NVIDIA H200 SXM 141 GB",
        vram_bytes=141_000_000_000,
        nominal_gb=141.0,
        bandwidth_gbps=4800.0,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        default_gpu_fraction=0.90,
        base_cuda_context_bytes=1_800_000_000,
        nccl_buffer_per_gpu_bytes=800_000_000,
        source_note="NVIDIA H200 SXM data sheet: 141 GB HBM3e (131.32 GiB), 4.8 TB/s.",
    ),
    "b200_192gb": AcceleratorSpec(
        key="b200_192gb",
        name="NVIDIA B200 192 GB",
        vram_bytes=192_000_000_000,
        nominal_gb=192.0,
        bandwidth_gbps=8000.0,
        peak_bf16_tflops=2250.0,
        peak_fp8_tflops=4500.0,
        default_gpu_fraction=0.90,
        base_cuda_context_bytes=2_000_000_000,
        nccl_buffer_per_gpu_bytes=1_000_000_000,
        source_note="NVIDIA B200 data sheet: 192 GB HBM3e (178.81 GiB), 8.0 TB/s.",
    ),
    "m5_pro_24gb": AcceleratorSpec(
        key="m5_pro_24gb",
        name="MacBook Pro M5 Pro 24 GB (Unified)",
        vram_bytes=gib_to_bytes(24.0),  # Apple RAM is binary GiB (24 GiB = 25.77 GB)
        nominal_gb=24.0,
        bandwidth_gbps=307.0,
        peak_bf16_tflops=22.0,
        peak_fp8_tflops=22.0,
        is_unified_memory=True,
        default_os_reserve_bytes=gib_to_bytes(6.0),
        default_app_reserve_bytes=gib_to_bytes(6.0),
        default_gpu_fraction=0.75,  # macOS default iogpu.wired_limit_mb (~75% = 18 GiB)
        base_cuda_context_bytes=gib_to_bytes(1.0),  # Metal/MLX/Ollama runtime overhead
        nccl_buffer_per_gpu_bytes=0,
        source_note="Nilgiri Labs developer laptop (Ch 9): 24 GiB unified, 12 GiB OS+apps reserve.",
    ),
    "m5_pro_48gb": AcceleratorSpec(
        key="m5_pro_48gb",
        name="MacBook Pro M5 Pro 48 GB (Unified)",
        vram_bytes=gib_to_bytes(48.0),
        nominal_gb=48.0,
        bandwidth_gbps=307.0,
        peak_bf16_tflops=22.0,
        peak_fp8_tflops=22.0,
        is_unified_memory=True,
        default_os_reserve_bytes=gib_to_bytes(6.0),
        default_app_reserve_bytes=gib_to_bytes(6.0),
        default_gpu_fraction=0.75,  # 36 GiB default wired limit
        base_cuda_context_bytes=gib_to_bytes(1.0),
        nccl_buffer_per_gpu_bytes=0,
        source_note="Saffron Ledger standard laptop (Ch 9): 48 GiB unified, 36 GiB GPU limit.",
    ),
    "deskside_128gb": AcceleratorSpec(
        key="deskside_128gb",
        name="Desk-side 128 GB Unified-Memory Box",
        vram_bytes=gib_to_bytes(128.0),
        nominal_gb=128.0,
        bandwidth_gbps=614.0,
        peak_bf16_tflops=44.0,
        peak_fp8_tflops=44.0,
        is_unified_memory=True,
        default_os_reserve_bytes=gib_to_bytes(8.0),
        default_app_reserve_bytes=gib_to_bytes(4.0),
        default_gpu_fraction=0.75,  # 96 GiB usable GPU budget (matches case-ledger Ch 5)
        base_cuda_context_bytes=gib_to_bytes(1.5),
        nccl_buffer_per_gpu_bytes=0,
        source_note="Nilgiri Labs desk-side box (Ch 5 & Ch 9): 128 GiB unified, 96 GiB (75%) GPU ceiling.",
    ),
}
