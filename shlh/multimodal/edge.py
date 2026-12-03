"""Edge, mobile, and browser model serving feasibility checker.

Covers WebGPU/WASM browser tab limits, Core ML / Metal / iOS Jetsam limits,
Android NNAPI / Vulkan thermal-throttling envelopes, INT4 / palettised weight
overhead, battery drain per 1,000 tokens, and Nilgiri Labs' edge/laptop
multimodal document parser sizing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from shlh.multimodal.vision import BYTES_PER_GB, BYTES_PER_GIB, BYTES_PER_MB, BYTES_PER_MIB


@dataclass(frozen=True)
class EdgeDeviceProfile:
    """Hard memory, buffer, thermal, and battery envelope for an edge target."""

    device_id: str
    name: str
    runtime_stack: str  # "WebGPU/WASM" | "Core ML / Metal" | "Android NNAPI / Vulkan" | "Apple Silicon Laptop"
    total_ram_gib: float
    usable_model_budget_gib: float  # hard per-tab / jetsam / team-rule ceiling in GiB
    max_single_buffer_gib: float  # e.g., WebGPU maxBufferSize (~1.0-2.0 GiB) or Metal buffer cap
    peak_bandwidth_gb_s: float  # sustained memory bandwidth before throttling (decimal GB/s)
    thermal_throttle_factor: float  # fraction of peak speed sustained after thermal saturation (e.g. 0.55)
    thermal_onset_sec: int  # seconds until passive thermal throttling engages (0 = actively cooled / no throttle)
    sustained_soc_power_w: float  # average SoC power under inference (Watts)
    battery_capacity_wh: float  # 0.0 for mains-powered desktop
    first_load_bandwidth_mbps: float  # network bandwidth for browser download (0.0 for preinstalled local)


@dataclass(frozen=True)
class EdgeModelSpec:
    """On-device model specification with quantisation / palettisation overhead."""

    model_id: str
    name: str
    modality: str  # "text" | "vlm" | "embedding" | "asr"
    params_b: float
    quantisation: str  # "INT4-g64" | "INT4-palettised-CoreML" | "INT8" | "FP16"
    bits_per_weight_effective: float  # includes group-size scales/zeros or LUT codebook overhead
    vision_or_audio_encoder_mib: float
    kv_bytes_per_token: int
    target_context_tokens: int
    runtime_scratchpad_mib: float
    largest_single_tensor_gib: float


@dataclass(frozen=True)
class EdgeFeasibilityResult:
    """Comprehensive feasibility verdict for running a model on an edge target."""

    device_id: str
    device_name: str
    runtime_stack: str
    model_id: str
    model_name: str
    weights_gib: float
    kv_cache_gib: float
    total_footprint_gib: float
    usable_budget_gib: float
    headroom_gib: float
    fits_memory: bool
    passes_buffer_limit: bool
    feasible: bool
    blocking_reason: str
    burst_decode_tps: float
    sustained_decode_tps: float
    cold_download_sec: float
    energy_mwh_per_1k_tokens: float
    battery_pct_per_30min_active: float


def canonical_edge_devices() -> Dict[str, EdgeDeviceProfile]:
    """Return canonical edge, mobile, browser, and laptop targets."""
    return {
        "browser_webgpu_tab": EdgeDeviceProfile(
            device_id="browser_webgpu_tab",
            name="Desktop Browser Tab (WebGPU / WASM)",
            runtime_stack="WebGPU/WASM",
            total_ram_gib=16.0,
            usable_model_budget_gib=3.5,  # practical Chrome/Safari WebGPU per-tab VRAM+JS heap safety cap
            max_single_buffer_gib=1.0,    # conservative WebGPU maxBufferSize compatibility floor
            peak_bandwidth_gb_s=120.0,
            thermal_throttle_factor=0.85,
            thermal_onset_sec=180,
            sustained_soc_power_w=18.0,
            battery_capacity_wh=70.0,
            first_load_bandwidth_mbps=100.0,
        ),
        "ios_flagship_8gb": EdgeDeviceProfile(
            device_id="ios_flagship_8gb",
            name="Smartphone 8 GiB (iOS Core ML / Metal)",
            runtime_stack="Core ML / Metal",
            total_ram_gib=8.0,
            usable_model_budget_gib=3.6,  # iOS Jetsam kills foreground apps exceeding ~3.6-4.0 GiB
            max_single_buffer_gib=2.0,
            peak_bandwidth_gb_s=60.0,
            thermal_throttle_factor=0.55,
            thermal_onset_sec=90,
            sustained_soc_power_w=5.8,
            battery_capacity_wh=14.5,
            first_load_bandwidth_mbps=0.0,
        ),
        "android_12gb_nnapi": EdgeDeviceProfile(
            device_id="android_12gb_nnapi",
            name="Smartphone 12 GiB (Android NNAPI / Vulkan)",
            runtime_stack="Android NNAPI / Vulkan",
            total_ram_gib=12.0,
            usable_model_budget_gib=4.8,
            max_single_buffer_gib=2.0,
            peak_bandwidth_gb_s=68.0,
            thermal_throttle_factor=0.52,
            thermal_onset_sec=75,
            sustained_soc_power_w=6.5,
            battery_capacity_wh=19.2,
            first_load_bandwidth_mbps=0.0,
        ),
        "nilgiri_m5_pro_24gb": EdgeDeviceProfile(
            device_id="nilgiri_m5_pro_24gb",
            name="Nilgiri MacBook Pro M5 Pro 24 GB (12 GB rule)",
            runtime_stack="Apple Silicon Laptop",
            total_ram_gib=22.35,  # 24 GB decimal = 22.35 GiB; team rule caps model at 12.0 GB (~11.18 GiB)
            usable_model_budget_gib=11.18,
            max_single_buffer_gib=10.0,
            peak_bandwidth_gb_s=307.0,
            thermal_throttle_factor=0.92,
            thermal_onset_sec=300,
            sustained_soc_power_w=24.0,
            battery_capacity_wh=72.4,
            first_load_bandwidth_mbps=0.0,
        ),
    }


def canonical_edge_models() -> Dict[str, EdgeModelSpec]:
    """Return canonical edge/mobile/browser multimodal & retrieval models."""
    return {
        "embed_bge_small_int8": EdgeModelSpec(
            model_id="embed_bge_small_int8",
            name="Bi-Encoder 110M (INT8)",
            modality="embedding",
            params_b=0.11,
            quantisation="INT8",
            bits_per_weight_effective=8.2,
            vision_or_audio_encoder_mib=0.0,
            kv_bytes_per_token=0,
            target_context_tokens=512,
            runtime_scratchpad_mib=96.0,
            largest_single_tensor_gib=0.05,
        ),
        "vlm_2b_int4_palettised": EdgeModelSpec(
            model_id="vlm_2b_int4_palettised",
            name="Edge VLM 2B (INT4 palettised + 380M ViT)",
            modality="vlm",
            params_b=2.0,
            quantisation="INT4-palettised-CoreML",
            bits_per_weight_effective=4.35,  # 4-bit LUT + codebook + FP16 norms/embed
            vision_or_audio_encoder_mib=390.0,
            kv_bytes_per_token=32_768,  # 16 layers * 4 kv_heads * 128 dim * 2 * 2B
            target_context_tokens=4_096,
            runtime_scratchpad_mib=320.0,
            largest_single_tensor_gib=0.38,
        ),
        "vlm_4b_int4_webgpu": EdgeModelSpec(
            model_id="vlm_4b_int4_webgpu",
            name="Compact VLM 4B (INT4-g64 + 420M ViT)",
            modality="vlm",
            params_b=4.0,
            quantisation="INT4-g64",
            bits_per_weight_effective=4.65,
            vision_or_audio_encoder_mib=440.0,
            kv_bytes_per_token=65_536,
            target_context_tokens=8_192,
            runtime_scratchpad_mib=480.0,
            largest_single_tensor_gib=0.72,
        ),
        "qwen3_vl_8b_int4_nilgiri": EdgeModelSpec(
            model_id="qwen3_vl_8b_int4_nilgiri",
            name="Qwen-VL 8B-class (INT4-g64, Nilgiri doc parser)",
            modality="vlm",
            params_b=8.2,
            quantisation="INT4-g64",
            bits_per_weight_effective=4.65,
            vision_or_audio_encoder_mib=420.0,
            kv_bytes_per_token=147_456,  # 36 layers * 8 kv_heads * 128 dim * 2 * 2B
            target_context_tokens=8_192,
            runtime_scratchpad_mib=768.0,
            largest_single_tensor_gib=1.25,
        ),
        "gemma4_31b_int4": EdgeModelSpec(
            model_id="gemma4_31b_int4",
            name="Gemma 4 31B VLM (INT4-g64)",
            modality="vlm",
            params_b=30.7,
            quantisation="INT4-g64",
            bits_per_weight_effective=4.65,
            vision_or_audio_encoder_mib=460.0,
            kv_bytes_per_token=81_920,
            target_context_tokens=8_192,
            runtime_scratchpad_mib=1024.0,
            largest_single_tensor_gib=2.60,
        ),
    }


def evaluate_edge_feasibility(
    device: EdgeDeviceProfile,
    model: EdgeModelSpec,
) -> EdgeFeasibilityResult:
    """Evaluate memory/jetsam/buffer feasibility, sustained tok/s, download time, and battery impact."""
    weights_bytes = model.params_b * 1e9 * (model.bits_per_weight_effective / 8.0)
    weights_gib = (weights_bytes / BYTES_PER_GIB) + (model.vision_or_audio_encoder_mib / 1024.0)
    kv_bytes = model.kv_bytes_per_token * model.target_context_tokens
    kv_gib = kv_bytes / BYTES_PER_GIB
    scratch_gib = model.runtime_scratchpad_mib / 1024.0
    total_gib = weights_gib + kv_gib + scratch_gib
    headroom_gib = device.usable_model_budget_gib - total_gib

    fits_mem = total_gib <= device.usable_model_budget_gib
    passes_buf = model.largest_single_tensor_gib <= device.max_single_buffer_gib
    feasible = fits_mem and passes_buf

    if not fits_mem and not passes_buf:
        reason = f"Exceeds memory budget by {abs(headroom_gib):.2f} GiB and single-buffer cap ({device.max_single_buffer_gib:.1f} GiB)"
    elif not fits_mem:
        reason = f"Exceeds {device.runtime_stack} memory budget by {abs(headroom_gib):.2f} GiB"
    elif not passes_buf:
        reason = f"Largest tensor ({model.largest_single_tensor_gib:.2f} GiB) exceeds maxBufferSize ({device.max_single_buffer_gib:.1f} GiB)"
    else:
        reason = "PASS"

    # Memory-bandwidth bound decode tok/s (accounting for 70% effective bandwidth utilisation on edge runtimes)
    # Use decimal GB for bandwidth consistency: weights_gb + half-full KV cache
    active_read_gb = (weights_bytes + 0.5 * kv_bytes) / BYTES_PER_GB
    eff_bw_gb_s = device.peak_bandwidth_gb_s * 0.70
    if model.modality == "embedding":
        # Non-autoregressive single-pass encoder: report passages/s equivalent as burst_tps
        burst_tps = round(eff_bw_gb_s / max(active_read_gb, 0.05), 1)
    else:
        burst_tps = round(eff_bw_gb_s / max(active_read_gb, 0.1), 2)
    sustained_tps = round(burst_tps * device.thermal_throttle_factor, 2)

    # First-load browser network transfer time (seconds)
    if device.first_load_bandwidth_mbps > 0:
        download_bits = (weights_bytes + model.vision_or_audio_encoder_mib * BYTES_PER_MIB) * 8.0
        cold_download_sec = round(download_bits / (device.first_load_bandwidth_mbps * 1e6), 1)
    else:
        cold_download_sec = 0.0

    # Battery energy per 1,000 generated tokens (mWh) at sustained thermally throttled speed
    if sustained_tps > 0:
        sec_per_1k = 1000.0 / sustained_tps
        energy_wh_per_1k = device.sustained_soc_power_w * (sec_per_1k / 3600.0)
        energy_mwh_per_1k = round(energy_wh_per_1k * 1000.0, 2)
    else:
        energy_mwh_per_1k = 0.0

    if device.battery_capacity_wh > 0:
        # 30 minutes of active inference = 0.5 h * sustained_soc_power_w
        batt_pct_30m = round((0.5 * device.sustained_soc_power_w / device.battery_capacity_wh) * 100.0, 1)
    else:
        batt_pct_30m = 0.0

    return EdgeFeasibilityResult(
        device_id=device.device_id,
        device_name=device.name,
        runtime_stack=device.runtime_stack,
        model_id=model.model_id,
        model_name=model.name,
        weights_gib=round(weights_gib, 3),
        kv_cache_gib=round(kv_gib, 3),
        total_footprint_gib=round(total_gib, 3),
        usable_budget_gib=device.usable_model_budget_gib,
        headroom_gib=round(headroom_gib, 3),
        fits_memory=fits_mem,
        passes_buffer_limit=passes_buf,
        feasible=feasible,
        blocking_reason=reason,
        burst_decode_tps=burst_tps,
        sustained_decode_tps=sustained_tps,
        cold_download_sec=cold_download_sec,
        energy_mwh_per_1k_tokens=energy_mwh_per_1k,
        battery_pct_per_30min_active=batt_pct_30m,
    )


def evaluate_edge_matrix() -> List[EdgeFeasibilityResult]:
    """Evaluate all canonical edge devices against all canonical edge models."""
    devices = canonical_edge_devices()
    models = canonical_edge_models()
    out: List[EdgeFeasibilityResult] = []
    for dev in devices.values():
        for mod in models.values():
            out.append(evaluate_edge_feasibility(dev, mod))
    return out
