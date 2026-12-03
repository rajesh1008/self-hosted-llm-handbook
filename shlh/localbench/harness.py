"""Deterministic local LLM comparison harness and physics-grounded simulator.

Distinguishes decimal gigabytes (1 GB = 10^9 bytes) from binary gibibytes
(1 GiB = 2^30 = 1,073,741,824 bytes), models unified-memory pressure, PCIe
layer spill, thermal throttling under sustained load, warm-up vs steady-state
iterations, and tokeniser fertility normalisation.

All simulated profiles are explicitly labelled Tier T0 SIMULATED.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

DEC_GB: int = 1_000_000_000
GIB: int = 1_073_741_824  # 2**30 bytes
BYTES_PER_GIB_TO_GB: float = GIB / DEC_GB  # 1.073741824


@dataclass(frozen=True)
class ProvenanceRecord:
    """Immutable provenance record attached to every local benchmark run."""

    host_id: str
    host_os: str  # "macOS", "Linux", "Windows-WSL2"
    os_version: str
    chip_or_gpu: str
    total_memory_gib: float
    usable_gpu_gib: float
    runtime_name: str  # "ollama", "llama.cpp", "lmstudio", "mlx"
    runtime_version: str
    backend: str  # "metal", "cuda", "rocm", "vulkan", "cpu"
    power_source: str  # "mains", "battery"
    power_mode: str  # "high_power", "automatic", "low_power"
    model_id: str
    quant_format: str  # e.g. "Q4_K_M", "MLX-4bit-g64", "MLX-4bit-g32", "IQ4_XS"
    quant_group_size: int
    weights_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    generation_profile_fingerprint: str
    ctx_window: int
    num_parallel: int
    kv_cache_dtype: str  # "fp16", "q8_0", "q4_0"
    warmup_runs: int
    measured_runs: int
    offline_enforced: bool = True

    def canonical_dict(self) -> Dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Deterministic 16-hex-character SHA-256 prefix of the provenance."""
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def hygiene_violations(self, *, require_offline: bool = False) -> List[str]:
        """Return benchmark hygiene issues that invalidate apples-to-apples claims."""
        issues: List[str] = []
        if self.power_source != "mains":
            issues.append(f"power_source={self.power_source!r}; plug into mains before timing")
        if self.power_mode != "high_power":
            issues.append(f"power_mode={self.power_mode!r}; set High Power mode for stable clocks")
        if self.warmup_runs < 2:
            issues.append(f"warmup_runs={self.warmup_runs}; require >= 2 warm-up iterations")
        if self.measured_runs < 5:
            issues.append(f"measured_runs={self.measured_runs}; require >= 5 steady-state iterations")
        if self.num_parallel > 1:
            issues.append(
                f"num_parallel={self.num_parallel}; single-user laptop comparison requires num_parallel=1"
            )
        for field_name in ("weights_sha256", "tokenizer_sha256", "template_sha256"):
            val = getattr(self, field_name)
            if not val or len(val) < 12 or val.lower() in {"unknown", "latest", "none"}:
                issues.append(f"{field_name} is unpinned ({val!r})")
        if require_offline and not self.offline_enforced:
            issues.append("offline_enforced=False; air-gapped or zero-egress policy requires offline mode")
        return issues


@dataclass(frozen=True)
class HardwareProfile:
    """Planning hardware profile for local workstation/laptop simulation (Tier T0)."""

    name: str
    os_family: str  # "macOS", "Linux", "Windows-WSL2"
    unified_memory: bool
    total_memory_gib: float
    usable_gpu_gib: float  # wired GPU limit on macOS or dedicated VRAM on CUDA/ROCm
    os_and_apps_gib: float
    peak_mem_bw_gbs: float  # decimal GB/s
    pcie_or_cpu_bw_gbs: float  # fallback bandwidth when layers spill off GPU
    prefill_tflops_eff: float  # effective sustained prefill TFLOP/s
    ssd_read_gbs: float  # decimal GB/s for cold model load
    ambient_temp_c: float = 24.0
    steady_temp_c: float = 88.0
    throttle_onset_c: float = 92.0
    thermal_tau_s: float = 180.0
    max_throttle_drop: float = 0.28  # maximum fractional clock/BW drop when thermally saturated


@dataclass(frozen=True)
class LocalRunProfile:
    """Workload and model configuration for one local benchmark cell."""

    label: str
    runtime_name: str  # "ollama", "llama.cpp", "lmstudio", "mlx"
    model_id: str
    quant_format: str
    active_params_b: float  # active billions of parameters per token (e.g. 3.6 for MoE, 31 for dense)
    weights_gib: float  # binary GiB on disk / in memory
    kv_bytes_per_token: int  # bytes per token in KV cache at configured kv_cache_dtype
    runtime_overhead_gib: float  # Metal/CUDA scratch buffers + compute graph
    runtime_bw_efficiency: float  # fraction of peak memory bandwidth achieved cleanly (0..1)
    runtime_prefill_efficiency: float  # fraction of effective prefill TFLOP/s achieved (0..1)
    prompt_tokens: int
    output_tokens: int
    ctx_window: int
    num_parallel: int = 1
    fertility_k: float = 1.0  # tokens relative to reference tokeniser
    power_source: str = "mains"
    power_mode: str = "high_power"
    shader_compile_s: float = 0.65


@dataclass(frozen=True)
class RunSample:
    """Single timed iteration (warm-up or steady-state)."""

    iteration: int
    is_warmup: bool
    elapsed_session_s: float
    die_temp_c: float
    thermal_factor: float
    cold_load_s: float
    prefill_s: float
    decode_s: float
    total_s: float
    ttft_s: float
    prefill_tps: float
    decode_tps: float
    working_set_gib: float
    gpu_offload_pct: float
    swap_gib: float


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated result for one LocalRunProfile on one HardwareProfile."""

    label: str
    hardware_name: str
    runtime_name: str
    model_id: str
    quant_format: str
    working_set_gib: float
    kv_cache_gib: float
    gpu_offload_pct: float
    swap_gib: float
    oom_risk: bool
    cold_first_iter_s: float
    steady_decode_tps: List[float]
    steady_prefill_tps: List[float]
    steady_ttft_s: List[float]
    steady_total_s: List[float]
    mean_decode_tps: float
    mean_prefill_tps: float
    mean_ttft_s: float
    task_normalised_tps: float
    mean_task_time_s: float
    fertility_k: float
    end_die_temp_c: float
    thermal_droop_pct: float
    samples: List[RunSample] = field(default_factory=list)


def compute_working_set_gib(
    weights_gib: float,
    kv_bytes_per_token: int,
    ctx_window: int,
    num_parallel: int,
    runtime_overhead_gib: float,
) -> Tuple[float, float]:
    """Return (total_working_set_gib, kv_cache_gib) in binary GiB.

    Formula:
        M_kv (GiB) = (kv_bytes_per_token * ctx_window * num_parallel) / 2^30
        M_req (GiB) = weights_gib + M_kv + runtime_overhead_gib
    """
    if weights_gib < 0 or kv_bytes_per_token < 0 or ctx_window <= 0 or num_parallel <= 0:
        raise ValueError("Memory parameters must be non-negative and context/slots positive")
    kv_gib = (kv_bytes_per_token * ctx_window * num_parallel) / GIB
    total_gib = weights_gib + kv_gib + runtime_overhead_gib
    return total_gib, kv_gib


def effective_bandwidth_gbs(
    hw: HardwareProfile,
    working_set_gib: float,
    runtime_bw_efficiency: float,
    power_source: str = "mains",
    power_mode: str = "high_power",
) -> Tuple[float, float, float, bool]:
    """Compute effective memory bandwidth (GB/s), GPU offload %, swap GiB, and OOM risk.

    When working_set_gib exceeds hw.usable_gpu_gib:
    - On discrete GPU (Linux/WSL2 CUDA/ROCm): excess layers spill over PCIe,
      so effective bandwidth becomes the harmonic combination of GPU and PCIe paths.
    - On unified memory (macOS): excess pages trigger compressed memory and swap
      pressure once working_set_gib + hw.os_and_apps_gib > hw.total_memory_gib,
      or Ollama/llama.cpp forces a CPU/GPU split above wired_limit.
    """
    if working_set_gib <= 0:
        raise ValueError("working_set_gib must be positive")

    power_mult = 1.0
    if power_source == "battery":
        power_mult *= 0.91
    if power_mode == "automatic":
        power_mult *= 0.95
    elif power_mode == "low_power":
        power_mult *= 0.72

    clean_bw = hw.peak_mem_bw_gbs * runtime_bw_efficiency * power_mult

    # GPU offload fraction
    if working_set_gib <= hw.usable_gpu_gib:
        gpu_offload_frac = 1.0
    else:
        gpu_offload_frac = max(0.05, hw.usable_gpu_gib / working_set_gib)

    # Host memory / swap pressure
    if hw.unified_memory:
        host_total_demand = working_set_gib + hw.os_and_apps_gib
        swap_gib = max(0.0, host_total_demand - hw.total_memory_gib)
        oom_risk = host_total_demand > hw.total_memory_gib * 1.15
    else:
        # Discrete GPU: only spilled bytes consume host RAM beyond OS/apps
        spilled_gib = max(0.0, working_set_gib - hw.usable_gpu_gib)
        host_total_demand = spilled_gib + hw.os_and_apps_gib
        swap_gib = max(0.0, host_total_demand - hw.total_memory_gib)
        oom_risk = host_total_demand > hw.total_memory_gib * 1.05

    if gpu_offload_frac >= 1.0 and swap_gib == 0.0:
        return clean_bw, 100.0, 0.0, oom_risk

    # Harmonic time-weighted effective bandwidth across GPU-resident and spilled bytes
    gpu_time_per_gb = gpu_offload_frac / clean_bw
    spill_bw = hw.pcie_or_cpu_bw_gbs * power_mult
    spill_time_per_gb = (1.0 - gpu_offload_frac) / max(spill_bw, 1.0)
    eff_bw = 1.0 / (gpu_time_per_gb + spill_time_per_gb)

    # Additional swap-thrashing penalty when host RAM itself overflows into SSD swap
    if swap_gib > 0.0:
        swap_frac = min(0.85, swap_gib / max(working_set_gib, 1.0))
        eff_bw = eff_bw / (1.0 + 3.8 * swap_frac)

    return eff_bw, round(gpu_offload_frac * 100.0, 2), round(swap_gib, 3), oom_risk


def simulate_thermal_trajectory(
    hw: HardwareProfile,
    elapsed_s: float,
    sustained_load_factor: float = 1.0,
) -> Tuple[float, float]:
    """Return (die_temp_c, thermal_efficiency_factor) at elapsed_s under sustained load.

    First-order RC thermal model:
        T(t) = T_amb + (T_ss - T_amb) * load * (1 - exp(-t / tau))
    Above throttle_onset_c, frequency/bandwidth scales down linearly to (1 - max_throttle_drop).
    """
    t = max(0.0, elapsed_s)
    delta_t = (hw.steady_temp_c - hw.ambient_temp_c) * sustained_load_factor
    temp_c = hw.ambient_temp_c + delta_t * (1.0 - math.exp(-t / max(hw.thermal_tau_s, 1.0)))
    if temp_c <= hw.throttle_onset_c:
        return temp_c, 1.0
    # Smoothly saturate over a 10 C overshoot band above throttle_onset_c
    overshoot_frac = min(1.0, (temp_c - hw.throttle_onset_c) / 10.0)
    thermal_factor = 1.0 - hw.max_throttle_drop * overshoot_frac
    return temp_c, thermal_factor


def task_normalised_throughput(raw_decode_tps: float, fertility_k: float) -> float:
    """Convert raw tokens/sec into reference-token-equivalent tokens/sec.

    If a candidate tokeniser requires k times as many tokens to express the same
    semantic output, its effective task throughput is raw_decode_tps / k.
    """
    if fertility_k <= 0:
        raise ValueError("fertility_k must be positive")
    if raw_decode_tps < 0:
        raise ValueError("raw_decode_tps must be non-negative")
    return raw_decode_tps / fertility_k


def simulate_benchmark_series(
    hw: HardwareProfile,
    run: LocalRunProfile,
    *,
    warmup_runs: int = 2,
    measured_runs: int = 12,
    inter_run_gap_s: float = 2.0,
    jitter_cv: float = 0.015,
    seed: int = 20261203,
    sustained_load_factor: float = 1.0,
) -> BenchmarkSummary:
    """Run a deterministic Tier T0 simulation of warm-up + steady-state local iterations."""
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be >= 0 and measured_runs >= 1")

    rng = random.Random(seed)
    working_set_gib, kv_gib = compute_working_set_gib(
        run.weights_gib,
        run.kv_bytes_per_token,
        run.ctx_window,
        run.num_parallel,
        run.runtime_overhead_gib,
    )
    eff_bw_gbs, gpu_offload_pct, swap_gib, oom_risk = effective_bandwidth_gbs(
        hw,
        working_set_gib,
        run.runtime_bw_efficiency,
        power_source=run.power_source,
        power_mode=run.power_mode,
    )

    # Bytes read per decoded token = active weights (decimal GB) + active KV cache read
    active_weight_ratio = min(1.0, run.active_params_b / max(run.active_params_b, 1.0))
    # For MoE models where active_params_b << total weights, approximate active bytes/token
    # using active_params_b * bytes_per_param inferred from quant format.
    bpp = _bytes_per_param(run.quant_format)
    active_weights_gb = min(run.weights_gib * BYTES_PER_GIB_TO_GB, run.active_params_b * bpp)
    # Average context during decode = prompt_tokens + output_tokens / 2
    mean_decode_ctx = run.prompt_tokens + 0.5 * run.output_tokens
    active_kv_gb = (run.kv_bytes_per_token * mean_decode_ctx) / DEC_GB
    bytes_per_decode_token_gb = active_weights_gb + active_kv_gb

    # Prefill compute: 2 * active_params * prompt_tokens FLOPs + quadratic attention overhead
    prefill_flops = 2.0 * (run.active_params_b * 1e9) * run.prompt_tokens
    # Add realistic attention scaling term (calibrated to ~8% at 6k tokens, quadratic in L)
    attn_multiplier = 1.0 + 0.08 * ((run.prompt_tokens / 6000.0) ** 2)
    eff_prefill_tflops = hw.prefill_tflops_eff * run.runtime_prefill_efficiency
    if run.power_source == "battery":
        eff_prefill_tflops *= 0.90
    if run.power_mode == "automatic":
        eff_prefill_tflops *= 0.95
    elif run.power_mode == "low_power":
        eff_prefill_tflops *= 0.70
    # Penalise prefill if layers spill off GPU
    if gpu_offload_pct < 100.0:
        eff_prefill_tflops *= max(0.18, (gpu_offload_pct / 100.0) ** 1.4)
    if swap_gib > 0.0:
        eff_prefill_tflops /= 1.0 + 2.5 * min(0.85, swap_gib / max(working_set_gib, 1.0))

    total_iters = warmup_runs + measured_runs
    elapsed_s = 0.0
    samples: List[RunSample] = []

    for idx in range(total_iters):
        is_warmup = idx < warmup_runs
        die_temp_c, thermal_factor = simulate_thermal_trajectory(
            hw, elapsed_s, sustained_load_factor=sustained_load_factor
        )

        # First iteration includes cold SSD weight load + shader/graph compilation
        cold_load_s = 0.0
        if idx == 0:
            weights_dec_gb = run.weights_gib * BYTES_PER_GIB_TO_GB
            cold_load_s = (weights_dec_gb / max(hw.ssd_read_gbs, 0.5)) + run.shader_compile_s

        # Small deterministic Gaussian jitter representing OS scheduler noise
        noise_p = max(0.92, min(1.08, 1.0 + rng.gauss(0.0, jitter_cv)))
        noise_d = max(0.92, min(1.08, 1.0 + rng.gauss(0.0, jitter_cv)))

        prefill_s = (
            (prefill_flops * attn_multiplier) / (eff_prefill_tflops * 1e12 * thermal_factor)
        ) * noise_p
        decode_tps = (eff_bw_gbs * thermal_factor / max(bytes_per_decode_token_gb, 0.05)) * noise_d
        decode_s = run.output_tokens / max(decode_tps, 0.1)
        prefill_tps = run.prompt_tokens / max(prefill_s, 1e-6)
        ttft_s = cold_load_s + prefill_s + (1.0 / max(decode_tps, 0.1))
        total_s = cold_load_s + prefill_s + decode_s

        samples.append(
            RunSample(
                iteration=idx + 1,
                is_warmup=is_warmup,
                elapsed_session_s=round(elapsed_s, 2),
                die_temp_c=round(die_temp_c, 2),
                thermal_factor=round(thermal_factor, 4),
                cold_load_s=round(cold_load_s, 3),
                prefill_s=round(prefill_s, 3),
                decode_s=round(decode_s, 3),
                total_s=round(total_s, 3),
                ttft_s=round(ttft_s, 3),
                prefill_tps=round(prefill_tps, 2),
                decode_tps=round(decode_tps, 2),
                working_set_gib=round(working_set_gib, 3),
                gpu_offload_pct=gpu_offload_pct,
                swap_gib=swap_gib,
            )
        )
        elapsed_s += total_s + inter_run_gap_s

    steady = [s for s in samples if not s.is_warmup]
    steady_decode = [s.decode_tps for s in steady]
    steady_prefill = [s.prefill_tps for s in steady]
    steady_ttft = [s.ttft_s for s in steady]
    steady_total = [s.total_s for s in steady]

    mean_decode = sum(steady_decode) / len(steady_decode)
    mean_prefill = sum(steady_prefill) / len(steady_prefill)
    mean_ttft = sum(steady_ttft) / len(steady_ttft)
    mean_total = sum(steady_total) / len(steady_total)
    norm_tps = task_normalised_throughput(mean_decode, run.fertility_k)
    first_steady_tf = steady[0].thermal_factor
    last_steady_tf = steady[-1].thermal_factor
    droop_pct = max(0.0, (1.0 - last_steady_tf / max(first_steady_tf, 1e-6)) * 100.0)

    return BenchmarkSummary(
        label=run.label,
        hardware_name=hw.name,
        runtime_name=run.runtime_name,
        model_id=run.model_id,
        quant_format=run.quant_format,
        working_set_gib=round(working_set_gib, 3),
        kv_cache_gib=round(kv_gib, 3),
        gpu_offload_pct=gpu_offload_pct,
        swap_gib=swap_gib,
        oom_risk=oom_risk,
        cold_first_iter_s=samples[0].total_s,
        steady_decode_tps=steady_decode,
        steady_prefill_tps=steady_prefill,
        steady_ttft_s=steady_ttft,
        steady_total_s=steady_total,
        mean_decode_tps=round(mean_decode, 2),
        mean_prefill_tps=round(mean_prefill, 2),
        mean_ttft_s=round(mean_ttft, 3),
        task_normalised_tps=round(norm_tps, 2),
        mean_task_time_s=round(mean_total, 3),
        fertility_k=run.fertility_k,
        end_die_temp_c=samples[-1].die_temp_c,
        thermal_droop_pct=round(droop_pct, 2),
        samples=samples,
    )


def _bytes_per_param(quant_format: str) -> float:
    """Approximate effective bytes per parameter including scale/zero overhead."""
    qf = quant_format.upper()
    if "Q4_K_M" in qf:
        return 0.59  # ~4.72 bits/param effective
    if "G32" in qf:
        return 0.625  # 4-bit weights + fp16 scale/bias per 32 weights = 5.0 bits/param
    if "G64" in qf:
        return 0.5625  # 4-bit weights + fp16 scale/bias per 64 weights = 4.5 bits/param
    if "IQ4_XS" in qf:
        return 0.53  # ~4.25 bits/param
    if "Q8_0" in qf or "FP8" in qf:
        return 1.06
    if "FP16" in qf or "BF16" in qf:
        return 2.00
    return 0.58
