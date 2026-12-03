"""Hardware-tier memory, KV-cache, residency, and bandwidth configurator.

Models Reference Architectures 1–3 for private developer workstations:
- Ref Arch 1: Personal offline AI workstation baseline (M5 Pro 24 GiB unified)
- Ref Arch 2a/2b: Apple Silicon unified-memory stack (M5 Pro 48 GiB, M5 Max 128 GiB)
- Ref Arch 3a/3b: Discrete GPU workstation (RTX 4090 24 GiB, RTX 5090 32 GiB)

All binary capacities use GiB (2**30 bytes); decimal capacities use GB (10**9 bytes).
All hardware figures are planning assumptions consistent with the handbook's case ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Tuple

BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB: int = 10**9
GB_PER_GIB: float = BYTES_PER_GIB / BYTES_PER_GB  # 1.073741824


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (GiB, 2^30 B) to decimal gigabytes (GB, 10^9 B)."""
    return gib * GB_PER_GIB


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (GB, 10^9 B) to binary gibibytes (GiB, 2^30 B)."""
    return gb / GB_PER_GIB


@dataclass(frozen=True)
class HardwareProfile:
    """Planning specification for a workstation hardware tier."""

    arch_id: str
    ref_arch_number: int
    name: str
    memory_architecture: str  # "unified" or "discrete"
    total_system_ram_gib: float
    gpu_memory_gib: float  # wired GPU ceiling for unified; VRAM for discrete
    os_reserve_gib: float
    ide_browser_reserve_gib: float
    runtime_overhead_gib: float
    gpu_bandwidth_gbs: float  # decimal GB/s
    host_ddr_bandwidth_gbs: float  # decimal GB/s (used when discrete GPU spills)
    pcie_h2d_bandwidth_gbs: float  # decimal GB/s (effective host-to-device PCIe)
    effective_prefill_tflops: float  # achieved FP16/dequant prefill TFLOP/s
    ssd_read_gbs: float = 5.0  # sustained NVMe read for cold model loads (GB/s)
    power_watts_load: float = 95.0
    notes: str = ""

    @property
    def usable_ai_memory_gib(self) -> float:
        """Safe AI residency ceiling (weights + KV + auxiliary) without swap or VRAM spill."""
        if self.memory_architecture == "unified":
            system_headroom = (
                self.total_system_ram_gib
                - self.os_reserve_gib
                - self.ide_browser_reserve_gib
                - self.runtime_overhead_gib
            )
            wired_headroom = self.gpu_memory_gib - self.runtime_overhead_gib
            return max(0.0, min(system_headroom, wired_headroom))
        if self.memory_architecture == "discrete":
            return max(0.0, self.gpu_memory_gib - self.runtime_overhead_gib)
        raise ValueError(f"Unknown memory_architecture: {self.memory_architecture}")

    @property
    def usable_host_spill_gib(self) -> float:
        """Available host RAM for discrete-GPU CPU offload without OS/IDE swap-thrash."""
        if self.memory_architecture == "unified":
            return 0.0
        return max(
            0.0,
            self.total_system_ram_gib
            - self.os_reserve_gib
            - self.ide_browser_reserve_gib
            - 2.0,  # safety margin for page cache and pinned transfer buffers
        )


@dataclass(frozen=True)
class ModelSpec:
    """Architectural and storage specification of a pinned local model."""

    model_id: str
    display_name: str
    role: str  # "coding", "writing", "reasoning", "vision", "embedding", "asr"
    format_family: str  # "MLX", "GGUF", "ONNX/FP16"
    quantisation: str
    total_params_b: float
    active_params_b: float
    weight_size_gb: float  # decimal GB on disk (matches GGUF/MLX file listings)
    n_layers: int
    n_global_layers: int
    n_sliding_layers: int
    sliding_window_tokens: int
    n_kv_heads: int
    head_dim: int
    max_context_tokens: int
    extra_buffer_gib: float = 0.0  # vision projector, audio mel buffer, or embedding workspace
    licence_id: str = "Apache-2.0"
    osi_approved: bool = True

    @property
    def weight_size_gib(self) -> float:
        return gb_to_gib(self.weight_size_gb)

    @property
    def active_weight_size_gb(self) -> float:
        """Approximate bytes read from memory per decode step for active weights."""
        if self.total_params_b <= 0:
            return self.weight_size_gb
        ratio = min(1.0, self.active_params_b / self.total_params_b)
        # Embeddings/router/norms add a small constant floor on MoE decode reads.
        effective_ratio = ratio if ratio >= 0.99 else min(1.0, ratio + 0.03)
        return self.weight_size_gb * effective_ratio


@dataclass(frozen=True)
class ResidencyAllocation:
    """One model loaded into workstation memory with its context and slot configuration."""

    model: ModelSpec
    context_tokens: int
    kv_dtype_bytes: int = 2  # 2 = FP16/BF16, 1 = Q8_0/FP8
    parallel_slots: int = 1
    always_resident: bool = True


@dataclass(frozen=True)
class ResidencyReport:
    """Detailed memory residency budget check for a hardware profile and model set."""

    arch_id: str
    usable_ai_memory_gib: float
    weights_gib: float
    kv_cache_gib: float
    extra_buffers_gib: float
    total_ai_gib: float
    total_ai_gb: float
    headroom_gib: float
    utilisation_pct: float
    status: str  # "SAFE", "TIGHT", "VRAM_SPILL", "SWAP_THRASH"
    offloaded_layers: int
    total_llm_layers: int
    recommendation: str


@dataclass(frozen=True)
class LatencyReport:
    """Analytical prefill and decode timing lower bounds for one turn."""

    arch_id: str
    model_id: str
    prompt_tokens: int
    cached_prefix_tokens: int
    uncached_tokens: int
    output_tokens: int
    offloaded_layers: int
    prefill_compute_s: float
    prefill_attention_s: float
    prefill_total_s: float
    decode_tokens_per_s: float
    decode_total_s: float
    ttft_s: float
    total_turn_s: float
    bottleneck: str


@dataclass(frozen=True)
class PortfolioPlan:
    """Residency scheduler output separating always-resident and on-demand models."""

    arch_id: str
    resident_models: Tuple[str, ...]
    on_demand_models: Tuple[str, ...]
    rejected_models: Tuple[str, ...]
    resident_report: ResidencyReport
    worst_case_swap_in_s: float
    keep_alive_minutes: int
    notes: Tuple[str, ...] = field(default_factory=tuple)


def kv_cache_bytes(
    model: ModelSpec,
    context_tokens: int,
    kv_dtype_bytes: int = 2,
    parallel_slots: int = 1,
) -> int:
    """Exact KV-cache allocation in bytes for dense or hybrid sliding-window attention.

    Formula:
        KV_bytes = S * [ 2 * L_global * H_kv * d_h * b_kv * N
                       + 2 * L_sliding * H_kv * d_h * b_kv * min(N, W) ]
    where S is parallel slots, N is context length, W is sliding window size,
    H_kv is KV head count, d_h is head dimension, and b_kv is bytes per KV element.
    """
    if context_tokens < 0 or kv_dtype_bytes <= 0 or parallel_slots <= 0:
        raise ValueError("context_tokens >= 0, kv_dtype_bytes > 0, and parallel_slots > 0 required.")
    if model.n_layers == 0 or model.n_kv_heads == 0 or model.head_dim == 0:
        return 0
    if model.n_global_layers + model.n_sliding_layers != model.n_layers:
        raise ValueError(
            f"Layer count mismatch for {model.model_id}: "
            f"{model.n_global_layers} + {model.n_sliding_layers} != {model.n_layers}"
        )
    per_layer_per_token = 2 * model.n_kv_heads * model.head_dim * kv_dtype_bytes
    global_bytes = model.n_global_layers * per_layer_per_token * context_tokens
    effective_window = min(context_tokens, model.sliding_window_tokens) if model.sliding_window_tokens > 0 else 0
    sliding_bytes = model.n_sliding_layers * per_layer_per_token * effective_window
    return parallel_slots * (global_bytes + sliding_bytes)


def kv_cache_read_bytes_per_step(
    model: ModelSpec,
    active_tokens: int,
    kv_dtype_bytes: int = 2,
) -> int:
    """Bytes of KV cache read during a single decode step at `active_tokens` context."""
    return kv_cache_bytes(model, context_tokens=active_tokens, kv_dtype_bytes=kv_dtype_bytes, parallel_slots=1)


def default_hardware_profiles() -> Dict[str, HardwareProfile]:
    """Return canonical planning profiles for Reference Architectures 1, 2a, 2b, 3a, 3b."""
    return {
        "ref_arch_1_m5pro_24g": HardwareProfile(
            arch_id="ref_arch_1_m5pro_24g",
            ref_arch_number=1,
            name="Ref Arch 1 — Personal Offline Baseline (M5 Pro 24 GiB Unified)",
            memory_architecture="unified",
            total_system_ram_gib=24.0,
            gpu_memory_gib=18.0,  # 75% default macOS wired GPU limit
            os_reserve_gib=6.0,
            ide_browser_reserve_gib=5.0,
            runtime_overhead_gib=1.0,
            gpu_bandwidth_gbs=307.0,
            host_ddr_bandwidth_gbs=307.0,
            pcie_h2d_bandwidth_gbs=307.0,
            effective_prefill_tflops=21.8,
            ssd_read_gbs=5.0,
            power_watts_load=48.0,
            notes="Nilgiri Labs developer laptop baseline; adheres to the 12 GiB total AI+overhead rule.",
        ),
        "ref_arch_2a_m5pro_48g": HardwareProfile(
            arch_id="ref_arch_2a_m5pro_48g",
            ref_arch_number=2,
            name="Ref Arch 2a — Apple Silicon Standard (M5 Pro 48 GiB Unified)",
            memory_architecture="unified",
            total_system_ram_gib=48.0,
            gpu_memory_gib=36.0,  # 75% default macOS wired GPU limit
            os_reserve_gib=6.0,
            ide_browser_reserve_gib=6.0,
            runtime_overhead_gib=1.0,
            gpu_bandwidth_gbs=307.0,
            host_ddr_bandwidth_gbs=307.0,
            pcie_h2d_bandwidth_gbs=307.0,
            effective_prefill_tflops=21.8,
            ssd_read_gbs=5.0,
            power_watts_load=55.0,
            notes="Saffron Ledger standard engineering laptop (Meera Iyer, Rohan Desai).",
        ),
        "ref_arch_2b_m5max_128g": HardwareProfile(
            arch_id="ref_arch_2b_m5max_128g",
            ref_arch_number=2,
            name="Ref Arch 2b — Apple Silicon Pilot (M5 Max 128 GiB Unified)",
            memory_architecture="unified",
            total_system_ram_gib=128.0,
            gpu_memory_gib=96.0,  # 75% default macOS wired GPU limit
            os_reserve_gib=8.0,
            ide_browser_reserve_gib=12.0,
            runtime_overhead_gib=2.0,
            gpu_bandwidth_gbs=614.0,
            host_ddr_bandwidth_gbs=614.0,
            pcie_h2d_bandwidth_gbs=614.0,
            effective_prefill_tflops=43.6,
            ssd_read_gbs=6.5,
            power_watts_load=95.0,
            notes="Saffron Ledger five-machine pilot (Kavya Menon et al.); holds full portfolio resident.",
        ),
        "ref_arch_3a_rtx4090_24g": HardwareProfile(
            arch_id="ref_arch_3a_rtx4090_24g",
            ref_arch_number=3,
            name="Ref Arch 3a — Discrete GPU Workstation (RTX 4090 24 GiB + 64 GiB DDR5)",
            memory_architecture="discrete",
            total_system_ram_gib=64.0,
            gpu_memory_gib=24.0,
            os_reserve_gib=8.0,
            ide_browser_reserve_gib=12.0,
            runtime_overhead_gib=1.8,  # CUDA context + desktop compositor VRAM reserve
            gpu_bandwidth_gbs=1008.0,
            host_ddr_bandwidth_gbs=80.0,
            pcie_h2d_bandwidth_gbs=24.0,
            effective_prefill_tflops=165.0,
            ssd_read_gbs=6.5,
            power_watts_load=450.0,
            notes="Linux/Windows CUDA workstation; fast inside 22.2 GiB VRAM, sharp cliff on spill.",
        ),
        "ref_arch_3b_rtx5090_32g": HardwareProfile(
            arch_id="ref_arch_3b_rtx5090_32g",
            ref_arch_number=3,
            name="Ref Arch 3b — Discrete GPU Workstation (RTX 5090 32 GiB + 64 GiB DDR5)",
            memory_architecture="discrete",
            total_system_ram_gib=64.0,
            gpu_memory_gib=32.0,
            os_reserve_gib=8.0,
            ide_browser_reserve_gib=12.0,
            runtime_overhead_gib=2.0,  # CUDA context + display compositor VRAM reserve
            gpu_bandwidth_gbs=1792.0,
            host_ddr_bandwidth_gbs=96.0,
            pcie_h2d_bandwidth_gbs=48.0,
            effective_prefill_tflops=209.0,
            ssd_read_gbs=7.0,
            power_watts_load=575.0,
            notes="High-bandwidth discrete workstation; fits 35B MoE + 32k KV + embeddings fully in VRAM.",
        ),
    }


def default_model_catalogue() -> Dict[str, ModelSpec]:
    """Return pinned workstation model portfolio matching handbook case ledger."""
    return {
        "qwen3_8b_q4": ModelSpec(
            model_id="qwen3_8b_q4",
            display_name="Qwen3-8B (Q4_K_M / MLX 4-bit g64)",
            role="coding",
            format_family="GGUF",
            quantisation="Q4_K_M",
            total_params_b=8.2,
            active_params_b=8.2,
            weight_size_gb=4.95,
            n_layers=36,
            n_global_layers=36,
            n_sliding_layers=0,
            sliding_window_tokens=0,
            n_kv_heads=4,
            head_dim=128,
            max_context_tokens=32768,
            licence_id="Apache-2.0",
            osi_approved=True,
        ),
        "gpt_oss_20b_q4": ModelSpec(
            model_id="gpt_oss_20b_q4",
            display_name="gpt-oss-20b (MXFP4 / Q4)",
            role="reasoning",
            format_family="GGUF",
            quantisation="MXFP4",
            total_params_b=20.0,
            active_params_b=3.61,
            weight_size_gb=12.10,
            n_layers=24,
            n_global_layers=12,
            n_sliding_layers=12,
            sliding_window_tokens=4096,
            n_kv_heads=4,
            head_dim=128,
            max_context_tokens=65536,
            licence_id="Apache-2.0",
            osi_approved=True,
        ),
        "gemma4_26b_a4b_q4_g64": ModelSpec(
            model_id="gemma4_26b_a4b_q4_g64",
            display_name="Gemma 4 26B-A4B (MLX 4-bit g64)",
            role="writing",
            format_family="MLX",
            quantisation="4-bit-g64",
            total_params_b=26.0,
            active_params_b=4.0,
            weight_size_gb=15.20,
            n_layers=30,
            n_global_layers=6,
            n_sliding_layers=24,
            sliding_window_tokens=4096,
            n_kv_heads=4,
            head_dim=256,
            max_context_tokens=131072,
            licence_id="Gemma-Terms",
            osi_approved=False,
        ),
        "qwen3_6_35b_a3b_q4_g64": ModelSpec(
            model_id="qwen3_6_35b_a3b_q4_g64",
            display_name="Qwen3.6-35B-A3B (MLX 4-bit g64 / Q4_K_M)",
            role="coding",
            format_family="MLX",
            quantisation="4-bit-g64",
            total_params_b=35.0,
            active_params_b=3.0,
            weight_size_gb=19.69,
            n_layers=40,
            n_global_layers=40,
            n_sliding_layers=0,
            sliding_window_tokens=0,
            n_kv_heads=4,
            head_dim=128,
            max_context_tokens=131072,
            licence_id="Apache-2.0",
            osi_approved=True,
        ),
        "gemma4_31b_q4": ModelSpec(
            model_id="gemma4_31b_q4",
            display_name="Gemma 4 31B Dense + Vision (Q4_K_M)",
            role="vision",
            format_family="GGUF",
            quantisation="Q4_K_M",
            total_params_b=31.0,
            active_params_b=31.0,
            weight_size_gb=18.60,
            n_layers=60,
            n_global_layers=10,
            n_sliding_layers=50,
            sliding_window_tokens=4096,
            n_kv_heads=4,
            head_dim=256,
            max_context_tokens=262144,
            extra_buffer_gib=0.85,  # vision encoder + image tile scratchpad
            licence_id="Gemma-Terms",
            osi_approved=False,
        ),
        "nomic_embed_v1_5": ModelSpec(
            model_id="nomic_embed_v1_5",
            display_name="nomic-embed-text-v1.5 (FP16)",
            role="embedding",
            format_family="GGUF",
            quantisation="F16",
            total_params_b=0.137,
            active_params_b=0.137,
            weight_size_gb=0.35,
            n_layers=0,
            n_global_layers=0,
            n_sliding_layers=0,
            sliding_window_tokens=0,
            n_kv_heads=0,
            head_dim=0,
            max_context_tokens=8192,
            extra_buffer_gib=0.25,  # HNSW/SQLite vector index working set
            licence_id="Apache-2.0",
            osi_approved=True,
        ),
        "whisper_large_v3_turbo": ModelSpec(
            model_id="whisper_large_v3_turbo",
            display_name="Whisper Large-v3-Turbo (Q8_0 / MLX)",
            role="asr",
            format_family="GGUF",
            quantisation="Q8_0",
            total_params_b=0.809,
            active_params_b=0.809,
            weight_size_gb=1.62,
            n_layers=0,
            n_global_layers=0,
            n_sliding_layers=0,
            sliding_window_tokens=0,
            n_kv_heads=0,
            head_dim=0,
            max_context_tokens=1500,
            extra_buffer_gib=0.35,  # 30 s mel-spectrogram + VAD buffers
            licence_id="MIT",
            osi_approved=True,
        ),
    }


def evaluate_residency(
    hw: HardwareProfile,
    allocations: Iterable[ResidencyAllocation],
) -> ResidencyReport:
    """Compute exact memory residency, headroom, spill layers, and swap risk."""
    alloc_list = list(allocations)
    weights_gib = sum(a.model.weight_size_gib for a in alloc_list)
    kv_gib = sum(
        kv_cache_bytes(
            a.model,
            context_tokens=a.context_tokens,
            kv_dtype_bytes=a.kv_dtype_bytes,
            parallel_slots=a.parallel_slots,
        )
        / BYTES_PER_GIB
        for a in alloc_list
    )
    extra_gib = sum(a.model.extra_buffer_gib for a in alloc_list)
    total_ai_gib = weights_gib + kv_gib + extra_gib
    total_ai_gb = gib_to_gb(total_ai_gib)
    usable = hw.usable_ai_memory_gib
    headroom_gib = usable - total_ai_gib
    utilisation_pct = (total_ai_gib / usable * 100.0) if usable > 0 else 999.0

    # Identify primary LLM layers for discrete-GPU spill calculation.
    llm_allocs = [a for a in alloc_list if a.model.n_layers > 0]
    total_llm_layers = sum(a.model.n_layers for a in llm_allocs)
    offloaded_layers = 0

    if headroom_gib >= 2.0:
        status = "SAFE"
        recommendation = "All resident models fit with >= 2.0 GiB buffer; IDE and browser stay swap-free."
    elif headroom_gib >= 0.0:
        status = "TIGHT"
        recommendation = (
            "Fits inside safe ceiling with < 2.0 GiB margin; keep parallel slots at 1 and consider "
            "Q8_0 KV cache or keep-alive eviction for auxiliary models."
        )
    else:
        deficit_gib = -headroom_gib
        if hw.memory_architecture == "discrete":
            if deficit_gib <= hw.usable_host_spill_gib and total_llm_layers > 0:
                status = "VRAM_SPILL"
                # Estimate layers spilled proportionally from the largest LLM's weights.
                largest_llm = max(llm_allocs, key=lambda a: a.model.weight_size_gib)
                gib_per_layer = largest_llm.model.weight_size_gib / largest_llm.model.n_layers
                offloaded_layers = min(
                    largest_llm.model.n_layers,
                    int(math.ceil(deficit_gib / max(gib_per_layer, 1e-6))),
                )
                recommendation = (
                    f"Exceeds usable VRAM by {deficit_gib:.2f} GiB; ~{offloaded_layers}/"
                    f"{largest_llm.model.n_layers} layers spill to host DDR5, causing severe decode slowdown."
                )
            else:
                status = "SWAP_THRASH"
                offloaded_layers = total_llm_layers
                recommendation = "Exceeds both usable VRAM and safe host RAM; reduce context or evict models."
        else:
            status = "SWAP_THRASH"
            recommendation = (
                f"Exceeds unified residency ceiling by {deficit_gib:.2f} GiB; OS compresses/swaps IDE "
                "and browser pages. Evict secondary personas, shorten num_ctx, or quantise KV cache."
            )

    return ResidencyReport(
        arch_id=hw.arch_id,
        usable_ai_memory_gib=round(usable, 4),
        weights_gib=round(weights_gib, 4),
        kv_cache_gib=round(kv_gib, 4),
        extra_buffers_gib=round(extra_gib, 4),
        total_ai_gib=round(total_ai_gib, 4),
        total_ai_gb=round(total_ai_gb, 4),
        headroom_gib=round(headroom_gib, 4),
        utilisation_pct=round(utilisation_pct, 2),
        status=status,
        offloaded_layers=offloaded_layers,
        total_llm_layers=total_llm_layers,
        recommendation=recommendation,
    )


def estimate_latency(
    hw: HardwareProfile,
    model: ModelSpec,
    prompt_tokens: int,
    cached_prefix_tokens: int = 0,
    output_tokens: int = 256,
    kv_dtype_bytes: int = 2,
    offloaded_layers: int = 0,
    bandwidth_eff: float = 0.75,
) -> LatencyReport:
    """Estimate prefill and decode latency bounds with optional discrete-GPU layer offload.

    Prefill FLOPs on uncached tokens:
        F_linear = 2 * P_active * N_uncached
        F_attn   = 2 * L_global * H_q * d_h * (N_uncached * (2 * N_cached + N_uncached))
    Here we approximate H_q = 4 * H_kv (GQA ratio 4) for the quadratic attention term.

    Decode per token reads active weights + active KV cache. When `offloaded_layers > 0`
    on a discrete GPU, the fraction f_off = offloaded_layers / n_layers is streamed at
    host DDR bandwidth plus a PCIe activation round-trip penalty per offloaded layer.
    """
    if prompt_tokens < 0 or cached_prefix_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    if cached_prefix_tokens > prompt_tokens:
        raise ValueError("cached_prefix_tokens cannot exceed prompt_tokens.")
    if not (0.0 < bandwidth_eff <= 1.0):
        raise ValueError("bandwidth_eff must lie in (0, 1].")
    if offloaded_layers < 0 or (model.n_layers > 0 and offloaded_layers > model.n_layers):
        raise ValueError("offloaded_layers out of range.")

    uncached = prompt_tokens - cached_prefix_tokens
    tflops_ops = hw.effective_prefill_tflops * 1e12

    # Linear projection FLOPs on uncached tokens
    linear_flops = 2.0 * (model.active_params_b * 1e9) * uncached
    # Quadratic attention FLOPs across global layers (assuming GQA query ratio 4)
    gqa_q_heads = model.n_kv_heads * 4
    attn_flops = (
        2.0
        * model.n_global_layers
        * gqa_q_heads
        * model.head_dim
        * uncached
        * (2.0 * cached_prefix_tokens + uncached)
    )
    prefill_compute_s = linear_flops / tflops_ops if uncached > 0 else 0.0
    prefill_attention_s = attn_flops / tflops_ops if uncached > 0 else 0.0
    # Offloaded layers slow prefill proportionally because CPU prefill is ~6x slower than GPU.
    offload_frac = (offloaded_layers / model.n_layers) if model.n_layers > 0 else 0.0
    prefill_offload_multiplier = 1.0 + 5.0 * offload_frac
    prefill_total_s = (prefill_compute_s + prefill_attention_s) * prefill_offload_multiplier

    # Decode step bandwidth model (evaluated at midpoint context prompt_tokens + output_tokens/2)
    mid_context = prompt_tokens + output_tokens // 2
    kv_read_gb = kv_cache_read_bytes_per_step(model, mid_context, kv_dtype_bytes=kv_dtype_bytes) / BYTES_PER_GB
    active_w_gb = model.active_weight_size_gb

    gpu_w_gb = active_w_gb * (1.0 - offload_frac)
    cpu_w_gb = active_w_gb * offload_frac
    gpu_kv_gb = kv_read_gb * (1.0 - offload_frac)
    cpu_kv_gb = kv_read_gb * offload_frac

    eff_gpu_bw = hw.gpu_bandwidth_gbs * bandwidth_eff
    eff_ddr_bw = hw.host_ddr_bandwidth_gbs * 0.70

    gpu_step_s = (gpu_w_gb + gpu_kv_gb) / eff_gpu_bw
    cpu_step_s = (cpu_w_gb + cpu_kv_gb) / eff_ddr_bw if offload_frac > 0 else 0.0
    # Per-layer activation boundary crossing over PCIe (bidirectional hidden state + sync overhead ~45 us)
    pcie_sync_s = (offloaded_layers * 0.000045) if offload_frac > 0 else 0.0

    step_s = max(gpu_step_s + cpu_step_s + pcie_sync_s, 1e-6)
    decode_tps = 1.0 / step_s
    decode_total_s = output_tokens * step_s
    ttft_s = prefill_total_s + step_s
    total_turn_s = prefill_total_s + decode_total_s

    if offload_frac > 0:
        bottleneck = "PCIE_DDR5_OFFLOAD"
    elif prefill_total_s > decode_total_s and uncached > 2048:
        bottleneck = "COMPUTE_PREFILL"
    else:
        bottleneck = "MEMORY_BANDWIDTH"

    return LatencyReport(
        arch_id=hw.arch_id,
        model_id=model.model_id,
        prompt_tokens=prompt_tokens,
        cached_prefix_tokens=cached_prefix_tokens,
        uncached_tokens=uncached,
        output_tokens=output_tokens,
        offloaded_layers=offloaded_layers,
        prefill_compute_s=round(prefill_compute_s, 4),
        prefill_attention_s=round(prefill_attention_s, 4),
        prefill_total_s=round(prefill_total_s, 4),
        decode_tokens_per_s=round(decode_tps, 2),
        decode_total_s=round(decode_total_s, 4),
        ttft_s=round(ttft_s, 4),
        total_turn_s=round(total_turn_s, 4),
        bottleneck=bottleneck,
    )


def plan_residency_schedule(
    hw: HardwareProfile,
    desired_allocations: List[ResidencyAllocation],
    keep_alive_minutes: int = 30,
) -> PortfolioPlan:
    """Partition a desired model portfolio into always-resident, on-demand, and rejected sets.

    Priority follows the order of `desired_allocations`. Always-resident models must fit
    simultaneously inside `hw.usable_ai_memory_gib` with SAFE/TIGHT status. Remaining models
    that fit alone (alongside embeddings if possible) are scheduled on-demand with cold-load
    estimates from sustained NVMe read speed (`hw.ssd_read_gbs`).
    """
    resident: List[ResidencyAllocation] = []
    on_demand: List[ResidencyAllocation] = []
    rejected: List[ResidencyAllocation] = []
    notes: List[str] = []

    for alloc in desired_allocations:
        if alloc.always_resident:
            candidate = resident + [alloc]
            rep = evaluate_residency(hw, candidate)
            if rep.status in ("SAFE", "TIGHT"):
                resident.append(alloc)
                continue
        # Cannot stay simultaneously resident; check whether it fits as an on-demand swap-in
        solo = evaluate_residency(hw, [alloc])
        if solo.status in ("SAFE", "TIGHT"):
            on_demand.append(alloc)
            notes.append(
                f"{alloc.model.model_id} scheduled on-demand (cold load "
                f"{alloc.model.weight_size_gb / hw.ssd_read_gbs:.2f} s at {hw.ssd_read_gbs:.1f} GB/s SSD)."
            )
        else:
            rejected.append(alloc)
            notes.append(
                f"{alloc.model.model_id} exceeds {hw.arch_id} safe ceiling even solo "
                f"({solo.total_ai_gib:.2f} GiB > {hw.usable_ai_memory_gib:.2f} GiB)."
            )

    final_report = evaluate_residency(hw, resident)
    worst_swap_s = (
        max(a.model.weight_size_gb / hw.ssd_read_gbs for a in on_demand) if on_demand else 0.0
    )

    return PortfolioPlan(
        arch_id=hw.arch_id,
        resident_models=tuple(a.model.model_id for a in resident),
        on_demand_models=tuple(a.model.model_id for a in on_demand),
        rejected_models=tuple(a.model.model_id for a in rejected),
        resident_report=final_report,
        worst_case_swap_in_s=round(worst_swap_s, 3),
        keep_alive_minutes=keep_alive_minutes,
        notes=tuple(notes),
    )
