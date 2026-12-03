"""Roofline, memory-footprint, and throughput models for post-training quantisation.

Distinguishes decimal gigabytes (GB = 10^9 bytes) from binary gibibytes
(GiB = 2^30 bytes), bits from bytes, and weight-only (W4A16, W8A16) from
weight-and-activation (W8A8, FP8, MXFP4/W4A4) quantisation across decode and
prefill operating regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BYTES_PER_GB = 1_000_000_000.0
BYTES_PER_GIB = float(1 << 30)


@dataclass(frozen=True)
class HardwareProfile:
    """Accelerator datasheet/planning profile (values explicitly labelled as assumptions)."""

    name: str
    vram_gb: float
    hbm_bw_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    fp4_tflops: float
    bw_efficiency: float = 0.80
    compute_efficiency: float = 0.65
    fixed_step_overhead_us: float = 120.0
    dequant_overhead_ns_per_mparam: float = 22.0


@dataclass(frozen=True)
class QuantFormatSpec:
    """Storage and execution specification for a PTQ format."""

    name: str
    weight_bits: float
    activation_bits: float
    group_size: int | None  # None means per-channel / per-tensor
    scale_bits: float
    zero_point_bits: float
    weight_only: bool
    tensor_core_mode: str  # "bf16", "fp8", "fp4"
    dequant_penalty_factor: float  # multiplicative penalty on effective compute FLOP/s during W4A16 dequant


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture parameters for PTQ sizing and roofline analysis."""

    name: str
    total_params_b: float
    active_params_b: float
    kv_bytes_per_token_bf16: int  # bytes per token across all layers (K + V)
    non_quantised_fraction: float = 0.03  # embeddings, lm_head, norms kept in BF16


@dataclass(frozen=True)
class MemoryBreakdown:
    """Exact storage footprint in bytes, decimal GB, and binary GiB."""

    format_name: str
    effective_bits_per_weight: float
    quantised_weights_bytes: float
    metadata_bytes: float
    non_quantised_bytes: float
    total_weights_bytes: float
    total_weights_gb: float
    total_weights_gib: float
    kv_cache_gb: float
    total_footprint_gb: float
    total_footprint_gib: float
    fits_single_gpu: bool
    headroom_gb: float


@dataclass(frozen=True)
class StepPerformance:
    """Single-step decode or prefill latency and throughput analysis."""

    format_name: str
    batch_size: int
    context_tokens: int
    regime: str  # "memory-bound" or "compute-bound"
    bytes_read_gb: float
    flops_tflop: float
    arithmetic_intensity: float
    hardware_ridge_point: float
    memory_time_ms: float
    compute_time_ms: float
    dequant_overhead_ms: float
    step_time_ms: float
    system_tok_s: float
    per_user_tok_s: float


def hardware_catalogue() -> dict[str, HardwareProfile]:
    """Return planning hardware profiles used across Unit 46."""
    return {
        "h100_sxm": HardwareProfile(
            name="H100 SXM 80 GB (datasheet planning)",
            vram_gb=80.0,
            hbm_bw_gb_s=3350.0,
            bf16_tflops=989.0,
            fp8_tflops=1979.0,
            fp4_tflops=989.0,  # Hopper lacks native FP4 Tensor Cores; falls back to dequant-to-FP8/BF16
            bw_efficiency=0.80,
            compute_efficiency=0.65,
            fixed_step_overhead_us=110.0,
            dequant_overhead_ns_per_mparam=24.0,
        ),
        "b200_sxm": HardwareProfile(
            name="B200 SXM 192 GB (datasheet planning)",
            vram_gb=192.0,
            hbm_bw_gb_s=8000.0,
            bf16_tflops=2250.0,
            fp8_tflops=4500.0,
            fp4_tflops=9000.0,  # Blackwell native MXFP4/NVFP4 Tensor Cores
            bw_efficiency=0.80,
            compute_efficiency=0.65,
            fixed_step_overhead_us=95.0,
            dequant_overhead_ns_per_mparam=14.0,
        ),
        "m5_max_128": HardwareProfile(
            name="Apple M5 Max 128 GB (planning)",
            vram_gb=96.0,  # usable GPU budget (75% of 128 GB unified memory)
            hbm_bw_gb_s=546.0,
            bf16_tflops=45.0,
            fp8_tflops=45.0,
            fp4_tflops=45.0,
            bw_efficiency=0.78,
            compute_efficiency=0.55,
            fixed_step_overhead_us=250.0,
            dequant_overhead_ns_per_mparam=90.0,
        ),
    }


def format_catalogue() -> dict[str, QuantFormatSpec]:
    """Return canonical PTQ format specifications."""
    return {
        "BF16": QuantFormatSpec(
            name="BF16",
            weight_bits=16.0,
            activation_bits=16.0,
            group_size=None,
            scale_bits=0.0,
            zero_point_bits=0.0,
            weight_only=False,
            tensor_core_mode="bf16",
            dequant_penalty_factor=1.0,
        ),
        "FP8_W8A8": QuantFormatSpec(
            name="FP8_W8A8",
            weight_bits=8.0,
            activation_bits=8.0,
            group_size=128,
            scale_bits=32.0,
            zero_point_bits=0.0,
            weight_only=False,
            tensor_core_mode="fp8",
            dequant_penalty_factor=1.0,
        ),
        "W8A8_INT8": QuantFormatSpec(
            name="W8A8_INT8",
            weight_bits=8.0,
            activation_bits=8.0,
            group_size=None,
            scale_bits=16.0,
            zero_point_bits=0.0,
            weight_only=False,
            tensor_core_mode="fp8",  # INT8 Tensor Core throughput matches FP8 on Hopper
            dequant_penalty_factor=1.0,
        ),
        "W4A16_AWQ_G128": QuantFormatSpec(
            name="W4A16_AWQ_G128",
            weight_bits=4.0,
            activation_bits=16.0,
            group_size=128,
            scale_bits=16.0,
            zero_point_bits=4.0,
            weight_only=True,
            tensor_core_mode="bf16",
            dequant_penalty_factor=0.82,  # dequantisation ALU pressure eats into BF16 Tensor Core peak
        ),
        "W4A16_AWQ_G64": QuantFormatSpec(
            name="W4A16_AWQ_G64",
            weight_bits=4.0,
            activation_bits=16.0,
            group_size=64,
            scale_bits=16.0,
            zero_point_bits=4.0,
            weight_only=True,
            tensor_core_mode="bf16",
            dequant_penalty_factor=0.80,
        ),
        "W4A16_G32": QuantFormatSpec(
            name="W4A16_G32",
            weight_bits=4.0,
            activation_bits=16.0,
            group_size=32,
            scale_bits=16.0,
            zero_point_bits=4.0,
            weight_only=True,
            tensor_core_mode="bf16",
            dequant_penalty_factor=0.78,
        ),
        "MXFP4_W4A4": QuantFormatSpec(
            name="MXFP4_W4A4",
            weight_bits=4.0,
            activation_bits=4.0,
            group_size=32,
            scale_bits=8.0,  # shared E8M0 exponent per 32-element microscaling block
            zero_point_bits=0.0,
            weight_only=False,
            tensor_core_mode="fp4",
            dequant_penalty_factor=0.95,
        ),
    }


def model_catalogue() -> dict[str, ModelSpec]:
    """Return case-ledger models with synthetic planning architecture parameters."""
    return {
        "gemma4_31b": ModelSpec(
            name="Gemma 4 31B (dense)",
            total_params_b=30.7,
            active_params_b=30.7,
            # Matches Chapter 8 case ledger: 40,960 B/tok on 10 global layers + sliding-window average
            kv_bytes_per_token_bf16=59_820,
            non_quantised_fraction=0.035,
        ),
        "gpt_oss_120b": ModelSpec(
            name="gpt-oss-120b (MoE planning)",
            total_params_b=117.0,
            active_params_b=14.6,  # active parameters per token (synthetic planning estimate)
            kv_bytes_per_token_bf16=37_018,  # ~1.213 GB at 32,768 tokens (matches Ch 8 Aldermoor note)
            non_quantised_fraction=0.025,
        ),
        "nilgiri_coder_8b": ModelSpec(
            name="Nilgiri 8B Coder (dense)",
            total_params_b=8.03,
            active_params_b=8.03,
            kv_bytes_per_token_bf16=131_072,  # 32 layers x 8 KV heads x 128 dim x 2 (K,V) x 2 bytes
            non_quantised_fraction=0.04,
        ),
    }


def effective_bits_per_weight(fmt: QuantFormatSpec) -> float:
    """Compute effective storage bits per quantised parameter including scale/zero metadata."""
    if fmt.group_size is None or fmt.group_size <= 0:
        # Per-channel scale over e.g. 4096-element row is < 0.004 bits/weight; ignore tiny overhead
        return float(fmt.weight_bits)
    return float(fmt.weight_bits + (fmt.scale_bits + fmt.zero_point_bits) / fmt.group_size)


def compute_memory_breakdown(
    model: ModelSpec,
    fmt: QuantFormatSpec,
    hw: HardwareProfile,
    batch_size: int = 1,
    context_tokens: int = 4096,
    kv_dtype_bytes_ratio: float = 1.0,
    runtime_overhead_gb: float = 3.0,
) -> MemoryBreakdown:
    """Compute exact weight, metadata, and KV-cache footprint in decimal GB and binary GiB."""
    if batch_size < 1 or context_tokens < 0:
        raise ValueError("batch_size must be >= 1 and context_tokens >= 0")

    total_params = model.total_params_b * 1e9
    non_q_params = total_params * model.non_quantised_fraction
    q_params = total_params - non_q_params

    eff_bits = effective_bits_per_weight(fmt)
    raw_q_bytes = q_params * (fmt.weight_bits / 8.0)
    meta_bits_per_param = eff_bits - fmt.weight_bits
    meta_bytes = q_params * (meta_bits_per_param / 8.0)
    non_q_bytes = non_q_params * 2.0  # BF16 = 2 bytes per parameter

    total_weight_bytes = raw_q_bytes + meta_bytes + non_q_bytes
    kv_bytes = float(batch_size) * float(context_tokens) * float(model.kv_bytes_per_token_bf16) * kv_dtype_bytes_ratio
    total_bytes = total_weight_bytes + kv_bytes + runtime_overhead_gb * BYTES_PER_GB

    total_weight_gb = total_weight_bytes / BYTES_PER_GB
    total_weight_gib = total_weight_bytes / BYTES_PER_GIB
    kv_gb = kv_bytes / BYTES_PER_GB
    total_gb = total_bytes / BYTES_PER_GB
    total_gib = total_bytes / BYTES_PER_GIB
    headroom_gb = hw.vram_gb - total_gb

    return MemoryBreakdown(
        format_name=fmt.name,
        effective_bits_per_weight=round(eff_bits, 4),
        quantised_weights_bytes=raw_q_bytes,
        metadata_bytes=meta_bytes,
        non_quantised_bytes=non_q_bytes,
        total_weights_bytes=total_weight_bytes,
        total_weights_gb=round(total_weight_gb, 3),
        total_weights_gib=round(total_weight_gib, 3),
        kv_cache_gb=round(kv_gb, 3),
        total_footprint_gb=round(total_gb, 3),
        total_footprint_gib=round(total_gib, 3),
        fits_single_gpu=(headroom_gb >= 0.0),
        headroom_gb=round(headroom_gb, 3),
    )


def _peak_tflops_for_format(hw: HardwareProfile, fmt: QuantFormatSpec) -> float:
    if fmt.tensor_core_mode == "fp4":
        base = hw.fp4_tflops
    elif fmt.tensor_core_mode == "fp8":
        base = hw.fp8_tflops
    else:
        base = hw.bf16_tflops
    return base * hw.compute_efficiency * fmt.dequant_penalty_factor


def predict_decode_step(
    model: ModelSpec,
    fmt: QuantFormatSpec,
    hw: HardwareProfile,
    batch_size: int,
    context_tokens: int = 4096,
    kv_dtype_bytes_ratio: float = 1.0,
) -> StepPerformance:
    """Predict single decode step latency and throughput for a given batch size.

    Each decode step reads active model weights once (or all expert weights as batch
    grows for MoE — here modelled as active_params scaling smoothly toward total_params
    with batch size) plus B * context_tokens of KV cache, and executes 2 * B * P_active FLOPs.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    # For MoE, higher batch activates more experts; for dense, active == total
    if model.active_params_b < model.total_params_b:
        # Smooth saturation: 1 - (1 - a/T)^B
        frac_active_weights = 1.0 - (1.0 - model.active_params_b / model.total_params_b) ** batch_size
        weights_read_params = model.total_params_b * frac_active_weights * 1e9
    else:
        weights_read_params = model.total_params_b * 1e9

    eff_bits = effective_bits_per_weight(fmt)
    non_q_frac = model.non_quantised_fraction
    avg_bytes_per_param = (1.0 - non_q_frac) * (eff_bits / 8.0) + non_q_frac * 2.0

    weight_bytes_read = weights_read_params * avg_bytes_per_param
    kv_bytes_read = float(batch_size) * float(context_tokens) * float(model.kv_bytes_per_token_bf16) * kv_dtype_bytes_ratio
    total_bytes_read = weight_bytes_read + kv_bytes_read

    # Compute FLOPs: 2 FLOPs per MAC per active parameter per token in batch
    flops = 2.0 * float(batch_size) * (model.active_params_b * 1e9)
    flops_tflop = flops / 1e12

    eff_bw_gb_s = hw.hbm_bw_gb_s * hw.bw_efficiency
    eff_tflops = _peak_tflops_for_format(hw, fmt)

    memory_time_ms = (total_bytes_read / (eff_bw_gb_s * BYTES_PER_GB)) * 1000.0
    compute_time_ms = (flops_tflop / eff_tflops) * 1000.0

    # Weight-only dequantisation adds register unpack / scale-multiply overhead
    dequant_ms = 0.0
    if fmt.weight_only:
        dequant_ms = (weights_read_params / 1e6) * (hw.dequant_overhead_ns_per_mparam / 1e6)

    overhead_ms = hw.fixed_step_overhead_us / 1000.0
    # Overlapped compute vs memory with additive dequant/launch overhead
    step_time_ms = max(memory_time_ms, compute_time_ms) + dequant_ms + overhead_ms
    regime = "memory-bound" if memory_time_ms >= compute_time_ms else "compute-bound"

    arithmetic_intensity = flops / total_bytes_read
    ridge_point = (eff_tflops * 1e12) / (eff_bw_gb_s * BYTES_PER_GB)

    system_tok_s = float(batch_size) / (step_time_ms / 1000.0)
    per_user_tok_s = 1.0 / (step_time_ms / 1000.0)

    return StepPerformance(
        format_name=fmt.name,
        batch_size=batch_size,
        context_tokens=context_tokens,
        regime=regime,
        bytes_read_gb=round(total_bytes_read / BYTES_PER_GB, 4),
        flops_tflop=round(flops_tflop, 4),
        arithmetic_intensity=round(arithmetic_intensity, 2),
        hardware_ridge_point=round(ridge_point, 2),
        memory_time_ms=round(memory_time_ms, 3),
        compute_time_ms=round(compute_time_ms, 3),
        dequant_overhead_ms=round(dequant_ms, 3),
        step_time_ms=round(step_time_ms, 3),
        system_tok_s=round(system_tok_s, 2),
        per_user_tok_s=round(per_user_tok_s, 2),
    )


def predict_prefill_time_ms(
    model: ModelSpec,
    fmt: QuantFormatSpec,
    hw: HardwareProfile,
    prompt_tokens: int,
) -> dict[str, Any]:
    """Predict prefill latency for a single prompt of length `prompt_tokens`."""
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be >= 1")
    step = predict_decode_step(
        model=model,
        fmt=fmt,
        hw=hw,
        batch_size=prompt_tokens,
        context_tokens=0,  # prefill reads weights once and processes prompt_tokens in GEMM
    )
    return {
        "format_name": fmt.name,
        "prompt_tokens": prompt_tokens,
        "regime": step.regime,
        "prefill_ms": step.step_time_ms,
        "prefill_tok_s": step.system_tok_s,
        "memory_time_ms": step.memory_time_ms,
        "compute_time_ms": step.compute_time_ms,
        "dequant_overhead_ms": step.dequant_overhead_ms,
    }


def ridge_batch_size(
    model: ModelSpec,
    fmt: QuantFormatSpec,
    hw: HardwareProfile,
    context_tokens: int = 4096,
) -> int:
    """Find the smallest batch size where decode transitions from memory-bound to compute-bound."""
    for b in range(1, 2049):
        perf = predict_decode_step(model, fmt, hw, batch_size=b, context_tokens=context_tokens)
        if perf.regime == "compute-bound":
            return b
    return 2049


def batch_sweep_comparison(
    model: ModelSpec,
    hw: HardwareProfile,
    format_names: list[str] | None = None,
    batch_sizes: list[int] | None = None,
    context_tokens: int = 4096,
) -> dict[str, Any]:
    """Sweep batch sizes across formats to reveal weight-only vs W8A8/FP8/MXFP4 crossover."""
    fmts = format_catalogue()
    if format_names is None:
        format_names = ["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "MXFP4_W4A4"]
    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    rows: list[dict[str, Any]] = []
    bf16_by_b: dict[int, float] = {}

    for b in batch_sizes:
        base = predict_decode_step(model, fmts["BF16"], hw, batch_size=b, context_tokens=context_tokens)
        bf16_by_b[b] = base.system_tok_s

    for name in format_names:
        fmt = fmts[name]
        for b in batch_sizes:
            perf = predict_decode_step(model, fmt, hw, batch_size=b, context_tokens=context_tokens)
            speedup = perf.system_tok_s / bf16_by_b[b]
            rows.append(
                {
                    "format": name,
                    "batch_size": b,
                    "regime": perf.regime,
                    "step_time_ms": perf.step_time_ms,
                    "system_tok_s": perf.system_tok_s,
                    "per_user_tok_s": perf.per_user_tok_s,
                    "speedup_vs_bf16": round(speedup, 3),
                    "arithmetic_intensity": perf.arithmetic_intensity,
                }
            )

    crossover_b = None
    for b in batch_sizes:
        w4 = next((r for r in rows if r["format"] == "W4A16_AWQ_G128" and r["batch_size"] == b), None)
        fp8 = next((r for r in rows if r["format"] == "FP8_W8A8" and r["batch_size"] == b), None)
        if w4 and fp8 and fp8["system_tok_s"] > w4["system_tok_s"]:
            crossover_b = b
            break

    return {
        "model": model.name,
        "hardware": hw.name,
        "context_tokens": context_tokens,
        "fp8_beats_w4a16_at_batch": crossover_b,
        "ridge_batches": {name: ridge_batch_size(model, fmts[name], hw, context_tokens) for name in format_names},
        "rows": rows,
    }
