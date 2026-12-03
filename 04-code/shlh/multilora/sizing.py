"""Multi-LoRA serving parameter, memory, and SGMV FLOP/bandwidth sizing models.

All quantities distinguish explicitly between:
- Decimal SI units (MB = 10^6 B, GB = 10^9 B) used by hardware marketing sheets
  and model weight summaries; and
- Binary IEC units (MiB = 2^20 B, GiB = 2^30 B) used by CUDA/GPU memory allocators.
- Bits vs bytes (1 byte = 8 bits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3
BYTES_PER_MB = 1_000_000
BYTES_PER_GB = 1_000_000_000

ALL_LINEAR_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

ATTN_ONLY_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


@dataclass(frozen=True)
class BaseModelSpec:
    """Architectural specification of a decoder-only transformer base model.

    Attributes:
        name: Human-readable model identifier.
        num_layers: Number of transformer decoder layers (L).
        hidden_size: Residual stream dimension (d_model).
        num_q_heads: Number of query attention heads (n_q).
        num_kv_heads: Number of key/value attention heads (n_kv) for GQA.
        head_dim: Dimension per attention head (d_h).
        intermediate_size: SwiGLU FFN intermediate dimension (d_ffn).
        base_weight_gb_decimal: Published base weight footprint in decimal GB (10^9 B).
        base_bytes_per_param: Storage bytes per parameter of the deployed base model
            (e.g., 2.0 for BF16, 1.0 for FP8, 0.5625 for 4-bit group-64 AWQ).
        gpu_vram_gib: Physical GPU HBM capacity in binary GiB (e.g., 74.51 GiB for
            an 80 GB decimal H100, or 80.0 GiB for an 80 GiB H100 SXM5).
            Note: NVIDIA H100 80GB SXM5 physically provides 80 GiB = 85.899 GB
            (85,899,345,920 B); however, after CUDA context and activation workspace,
            usable memory is typically ~72–74 GiB (~77–80 GB decimal). We record
            ``gpu_vram_gib`` explicitly so callers never confuse decimal and binary.
        runtime_reserve_gib: CUDA context, activation buffers, and engine workspace (GiB).
        peak_hbm_bw_gbs: Effective sustained HBM bandwidth in decimal GB/s.
        peak_tensor_tflops: Effective sustained Tensor Core throughput in TFLOP/s (10^12 FLOP/s).
    """

    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    base_weight_gb_decimal: float
    base_bytes_per_param: float = 1.0
    gpu_vram_gib: float = 80.0
    runtime_reserve_gib: float = 6.0
    peak_hbm_bw_gbs: float = 2400.0
    peak_tensor_tflops: float = 495.0

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("Model dimensions must be strictly positive")
        if self.num_q_heads <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("Attention head dimensions must be strictly positive")
        if self.base_weight_gb_decimal <= 0 or self.gpu_vram_gib <= 0:
            raise ValueError("Memory sizes must be strictly positive")
        if self.runtime_reserve_gib < 0 or self.runtime_reserve_gib >= self.gpu_vram_gib:
            raise ValueError("runtime_reserve_gib must lie in [0, gpu_vram_gib)")

    @property
    def base_weight_bytes(self) -> int:
        return int(round(self.base_weight_gb_decimal * BYTES_PER_GB))

    @property
    def base_weight_gib(self) -> float:
        return self.base_weight_bytes / BYTES_PER_GIB

    @property
    def usable_after_base_gib(self) -> float:
        """GPU HBM remaining for KV cache and LoRA slot pool (GiB)."""
        return self.gpu_vram_gib - self.runtime_reserve_gib - self.base_weight_gib

    def module_dims(self) -> Dict[str, Tuple[int, int]]:
        """Return (d_in, d_out) for every linear projection in one decoder layer."""
        d_model = self.hidden_size
        d_q = self.num_q_heads * self.head_dim
        d_kv = self.num_kv_heads * self.head_dim
        d_ffn = self.intermediate_size
        return {
            "q_proj": (d_model, d_q),
            "k_proj": (d_model, d_kv),
            "v_proj": (d_model, d_kv),
            "o_proj": (d_q, d_model),
            "gate_proj": (d_model, d_ffn),
            "up_proj": (d_model, d_ffn),
            "down_proj": (d_ffn, d_model),
        }

    def kv_bytes_per_token(self, kv_dtype_bytes: int = 2) -> int:
        """Exact KV-cache bytes per token across all layers (K and V tensors)."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * kv_dtype_bytes


# Canonical reference models aligned with the handbook's synthetic fleet
PRESET_MODELS: Dict[str, BaseModelSpec] = {
    "llama_8b_class_bf16": BaseModelSpec(
        name="8B-class dense (BF16 on H100 80 GiB)",
        num_layers=32,
        hidden_size=4096,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        base_weight_gb_decimal=16.06,
        base_bytes_per_param=2.0,
        gpu_vram_gib=80.0,
        runtime_reserve_gib=6.0,
        peak_hbm_bw_gbs=2400.0,
        peak_tensor_tflops=495.0,
    ),
    "saffron_31b_fp8": BaseModelSpec(
        name="31B-class dense (FP8 on H100 80 GiB, Saffron synthetic fleet)",
        num_layers=60,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=24576,
        base_weight_gb_decimal=30.70,
        base_bytes_per_param=1.0,
        gpu_vram_gib=80.0,
        runtime_reserve_gib=12.94,  # Matches ~41.3 GB decimal (~38.46 GiB) free after 30.7 GB weights
        peak_hbm_bw_gbs=2400.0,
        peak_tensor_tflops=990.0,
    ),
    "qwen_32b_class_fp8": BaseModelSpec(
        name="32B-class dense (FP8 on H100 80 GiB)",
        num_layers=64,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=27648,
        base_weight_gb_decimal=32.76,
        base_bytes_per_param=1.0,
        gpu_vram_gib=80.0,
        runtime_reserve_gib=6.0,
        peak_hbm_bw_gbs=2400.0,
        peak_tensor_tflops=990.0,
    ),
}


@dataclass(frozen=True)
class LoRAAdapterSizing:
    """Exact parameter count and storage footprint for one LoRA adapter."""

    model_name: str
    rank: int
    dtype_bytes: int
    target_modules: Tuple[str, ...]
    params_per_layer: int
    total_params: int
    bytes_exact: int
    size_mb_decimal: float
    size_mib_binary: float
    pct_of_base_memory: float
    module_param_breakdown: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MultiLoRAPoolSizing:
    """Memory footprint of the GPU active slot pool and CPU hot adapter cache."""

    model_name: str
    max_loras: int
    max_cpu_loras: int
    max_lora_rank: int
    adapter_dtype_bytes: int
    single_slot_mib: float
    gpu_pool_bytes: int
    gpu_pool_mib: float
    gpu_pool_gib: float
    gpu_pool_gb_decimal: float
    gpu_pool_pct_of_base: float
    gpu_pool_pct_of_usable_kv: float
    cpu_pool_gib: float
    kv_tokens_displaced_bf16: int
    remaining_kv_gib: float


@dataclass(frozen=True)
class SGMVOverheadEstimate:
    """Analytical FLOP, memory-bandwidth, and step-latency overhead of Multi-LoRA SGMV."""

    batch_size: int
    active_distinct_adapters: int
    rank: int
    base_flops_per_token: int
    lora_flops_per_token: int
    flop_overhead_pct: float
    base_hbm_bytes_per_step: int
    lora_hbm_bytes_per_step: int
    hbm_bw_overhead_pct: float
    kernel_launch_overhead_ms: float
    base_decode_step_ms: float
    sgmv_decode_step_ms: float
    total_step_overhead_pct: float
    tokens_per_seg_mean: float
    tile_efficiency: float


def uniform_lora_memory_bytes(
    num_layers: int,
    num_modules: int,
    rank: int,
    d_in: int,
    d_out: int,
    bytes_per_elem: int = 2,
) -> int:
    """Closed-form uniform-dimension LoRA byte size:
    M_LoRA = L * n_mod * r * (d_in + d_out) * b_elem.
    """
    if min(num_layers, num_modules, rank, d_in, d_out, bytes_per_elem) <= 0:
        raise ValueError("All sizing arguments must be strictly positive integers")
    return num_layers * num_modules * rank * (d_in + d_out) * bytes_per_elem


def size_lora_adapter(
    model: BaseModelSpec,
    rank: int,
    target_modules: Sequence[str] = ALL_LINEAR_MODULES,
    dtype_bytes: int = 2,
) -> LoRAAdapterSizing:
    """Compute exact parameter count and memory footprint for a LoRA adapter.

    For each targeted linear module m with shape (d_in, d_out), the low-rank pair
    (A_m in R^{r x d_in}, B_m in R^{d_out x r}) has r * (d_in + d_out) parameters.
    """
    if rank <= 0:
        raise ValueError("rank must be strictly positive")
    if dtype_bytes not in (1, 2, 4):
        raise ValueError("dtype_bytes must be 1 (FP8), 2 (BF16/FP16), or 4 (FP32)")
    if not target_modules:
        raise ValueError("target_modules must be non-empty")

    dims = model.module_dims()
    breakdown: Dict[str, int] = {}
    params_per_layer = 0
    for mod in target_modules:
        if mod not in dims:
            raise ValueError(f"Unknown target module '{mod}'. Valid: {sorted(dims)}")
        d_in, d_out = dims[mod]
        p = rank * (d_in + d_out)
        breakdown[mod] = p * model.num_layers
        params_per_layer += p

    total_params = params_per_layer * model.num_layers
    bytes_exact = total_params * dtype_bytes
    pct_of_base = (bytes_exact / model.base_weight_bytes) * 100.0

    return LoRAAdapterSizing(
        model_name=model.name,
        rank=rank,
        dtype_bytes=dtype_bytes,
        target_modules=tuple(target_modules),
        params_per_layer=params_per_layer,
        total_params=total_params,
        bytes_exact=bytes_exact,
        size_mb_decimal=bytes_exact / BYTES_PER_MB,
        size_mib_binary=bytes_exact / BYTES_PER_MIB,
        pct_of_base_memory=pct_of_base,
        module_param_breakdown=breakdown,
    )


def size_multilora_pool(
    model: BaseModelSpec,
    max_loras: int,
    max_lora_rank: int,
    max_cpu_loras: int = 32,
    target_modules: Sequence[str] = ALL_LINEAR_MODULES,
    adapter_dtype_bytes: int = 2,
    kv_dtype_bytes: int = 2,
) -> MultiLoRAPoolSizing:
    """Size the pre-allocated GPU active LoRA slot pool and CPU hot cache.

    Inference engines such as vLLM pre-allocate contiguous slot tensors sized to
    (max_loras, max_lora_rank) so heterogeneous adapters with rank r_i <= max_lora_rank
    can be swapped in-place without GPU memory fragmentation.
    """
    if max_loras <= 0:
        raise ValueError("max_loras must be >= 1")
    if max_cpu_loras < max_loras:
        raise ValueError("max_cpu_loras must be >= max_loras")

    slot = size_lora_adapter(
        model=model,
        rank=max_lora_rank,
        target_modules=target_modules,
        dtype_bytes=adapter_dtype_bytes,
    )
    gpu_pool_bytes = max_loras * slot.bytes_exact
    cpu_pool_bytes = max_cpu_loras * slot.bytes_exact

    usable_gib = model.usable_after_base_gib
    if usable_gib <= 0:
        raise ValueError("Base model exceeds usable GPU VRAM")

    gpu_pool_gib = gpu_pool_bytes / BYTES_PER_GIB
    if gpu_pool_gib >= usable_gib:
        raise ValueError(
            f"GPU LoRA pool ({gpu_pool_gib:.2f} GiB) exceeds usable headroom ({usable_gib:.2f} GiB)"
        )

    kv_per_tok = model.kv_bytes_per_token(kv_dtype_bytes=kv_dtype_bytes)
    kv_tokens_displaced = gpu_pool_bytes // kv_per_tok

    return MultiLoRAPoolSizing(
        model_name=model.name,
        max_loras=max_loras,
        max_cpu_loras=max_cpu_loras,
        max_lora_rank=max_lora_rank,
        adapter_dtype_bytes=adapter_dtype_bytes,
        single_slot_mib=slot.size_mib_binary,
        gpu_pool_bytes=gpu_pool_bytes,
        gpu_pool_mib=gpu_pool_bytes / BYTES_PER_MIB,
        gpu_pool_gib=gpu_pool_gib,
        gpu_pool_gb_decimal=gpu_pool_bytes / BYTES_PER_GB,
        gpu_pool_pct_of_base=(gpu_pool_bytes / model.base_weight_bytes) * 100.0,
        gpu_pool_pct_of_usable_kv=(gpu_pool_gib / usable_gib) * 100.0,
        cpu_pool_gib=cpu_pool_bytes / BYTES_PER_GIB,
        kv_tokens_displaced_bf16=int(kv_tokens_displaced),
        remaining_kv_gib=usable_gib - gpu_pool_gib,
    )


def estimate_sgmv_decode_overhead(
    model: BaseModelSpec,
    batch_size: int,
    active_distinct_adapters: int,
    rank: int,
    mean_seq_len: int = 2048,
    target_modules: Sequence[str] = ALL_LINEAR_MODULES,
    adapter_dtype_bytes: int = 2,
    kv_dtype_bytes: int = 2,
    kernel_launch_us_per_layer: float = 18.0,
    min_efficient_segment: int = 16,
) -> SGMVOverheadEstimate:
    """Analytical roofline + launch-overhead model for one decode step with SGMV.

    Captures why unmerged Multi-LoRA decode overhead (typically 8–28%) is much larger
    than the tiny FLOP ratio (~0.5–1.5%):
      1. Distinct active adapters K_active <= batch_size each stream their own (A_i, B_i)
         weights from HBM once per decode step (whereas W_0 is streamed once for all B).
      2. Two extra kernel phases per fused projection group (shrink + expand) incur CUDA
         launch & intermediate activation memory traffic per layer.
      3. Small average segment size B / K_active underfills Tensor Core MMA tiles
         (e.g. M=16 tile granularity), penalising effective bandwidth/compute efficiency.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be >= 1")
    if active_distinct_adapters < 0 or active_distinct_adapters > batch_size:
        raise ValueError("active_distinct_adapters must lie in [0, batch_size]")
    if rank <= 0:
        raise ValueError("rank must be >= 1")
    if mean_seq_len <= 0:
        raise ValueError("mean_seq_len must be >= 1")

    dims = model.module_dims()
    base_flops_layer = 0
    lora_flops_layer = 0
    for mod in ALL_LINEAR_MODULES:
        d_in, d_out = dims[mod]
        base_flops_layer += 2 * d_in * d_out
        if mod in target_modules:
            lora_flops_layer += 2 * rank * (d_in + d_out)

    base_flops_per_tok = base_flops_layer * model.num_layers
    lora_flops_per_tok = lora_flops_layer * model.num_layers
    flop_overhead_pct = (lora_flops_per_tok / base_flops_per_tok) * 100.0

    # HBM bytes read in one decode step (memory-bandwidth bound regime)
    kv_step_bytes = batch_size * mean_seq_len * model.kv_bytes_per_token(kv_dtype_bytes)
    base_hbm_bytes = model.base_weight_bytes + kv_step_bytes

    # Base decode step time: max(HBM time, compute time) + base runtime floor
    hbm_bw_bytes_per_ms = (model.peak_hbm_bw_gbs * BYTES_PER_GB) / 1000.0
    tensor_flops_per_ms = (model.peak_tensor_tflops * 1e12) / 1000.0

    base_bw_ms = base_hbm_bytes / hbm_bw_bytes_per_ms
    base_compute_ms = (batch_size * base_flops_per_tok) / tensor_flops_per_ms
    base_step_ms = max(base_bw_ms, base_compute_ms) + 0.35  # 0.35 ms base CUDA-graph/attn floor

    if active_distinct_adapters == 0:
        return SGMVOverheadEstimate(
            batch_size=batch_size,
            active_distinct_adapters=0,
            rank=rank,
            base_flops_per_token=base_flops_per_tok,
            lora_flops_per_token=0,
            flop_overhead_pct=0.0,
            base_hbm_bytes_per_step=base_hbm_bytes,
            lora_hbm_bytes_per_step=0,
            hbm_bw_overhead_pct=0.0,
            kernel_launch_overhead_ms=0.0,
            base_decode_step_ms=base_step_ms,
            sgmv_decode_step_ms=base_step_ms,
            total_step_overhead_pct=0.0,
            tokens_per_seg_mean=float(batch_size),
            tile_efficiency=1.0,
        )

    adapter_sizing = size_lora_adapter(
        model=model,
        rank=rank,
        target_modules=target_modules,
        dtype_bytes=adapter_dtype_bytes,
    )
    # Each distinct adapter's weights are loaded once per decode step; intermediate shrink
    # activations (batch_size * rank * dtype * num_targeted_modules * layers * 2 read+write)
    # also traverse memory hierarchy.
    interm_bytes = (
        batch_size * rank * adapter_dtype_bytes * len(target_modules) * model.num_layers * 2
    )
    lora_hbm_bytes = active_distinct_adapters * adapter_sizing.bytes_exact + interm_bytes
    hbm_bw_overhead_pct = (lora_hbm_bytes / base_hbm_bytes) * 100.0

    tokens_per_seg = batch_size / active_distinct_adapters
    # Effective HBM/tile efficiency degrades smoothly when segments fall below tile size
    tile_efficiency = min(1.0, 0.45 + 0.55 * (tokens_per_seg / min_efficient_segment))
    lora_bw_ms = (lora_hbm_bytes / hbm_bw_bytes_per_ms) / tile_efficiency

    # Per-layer SGMV launch + gather/scatter index setup overhead (ms)
    # Scales mildly with distinct adapters due to segment metadata preparation
    launch_ms = (model.num_layers * kernel_launch_us_per_layer) / 1000.0
    launch_ms *= 1.0 + 0.03 * max(0, active_distinct_adapters - 1)

    sgmv_step_ms = base_step_ms + lora_bw_ms + launch_ms
    total_overhead_pct = ((sgmv_step_ms - base_step_ms) / base_step_ms) * 100.0

    return SGMVOverheadEstimate(
        batch_size=batch_size,
        active_distinct_adapters=active_distinct_adapters,
        rank=rank,
        base_flops_per_token=base_flops_per_tok,
        lora_flops_per_token=lora_flops_per_tok,
        flop_overhead_pct=flop_overhead_pct,
        base_hbm_bytes_per_step=base_hbm_bytes,
        lora_hbm_bytes_per_step=lora_hbm_bytes,
        hbm_bw_overhead_pct=hbm_bw_overhead_pct,
        kernel_launch_overhead_ms=launch_ms,
        base_decode_step_ms=base_step_ms,
        sgmv_decode_step_ms=sgmv_step_ms,
        total_step_overhead_pct=total_overhead_pct,
        tokens_per_seg_mean=tokens_per_seg,
        tile_efficiency=tile_efficiency,
    )
