"""First-principles GPU/LLM scaling signals, roofline metrics, and control-theory stability.

Provides deterministic analytical models for:
1. Why CPU utilisation and GPU SM utilisation (DCGM_FI_DEV_GPU_UTIL) fail as
   autoscaling signals for decode-bound and KV-cache-bound LLM workloads.
2. Inference-native composite scaling indices (KV-cache occupancy, waiting queue
   depth, running-to-max-batch ratio, queued prompt tokens, and TTFT p95).
3. Cold-start actuation lag breakdown (tau_boot) with explicit decimal GB vs
   binary GiB accounting.
4. Feedback control-theory phase-margin and limit-cycle stability bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List


# Explicit binary vs decimal unit constants
BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024 ** 2
BYTES_PER_GIB = 1024 ** 3
BYTES_PER_GB = 10 ** 9
BYTES_PER_TB = 10 ** 12


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Single-GPU hardware specification (decimal SI units for bandwidth/FLOPs)."""

    name: str
    hbm_capacity_gb: float          # Decimal GB (e.g., 80.0 GB for H100 SXM5)
    hbm_bandwidth_gb_s: float       # Decimal GB/s (e.g., 3350.0 GB/s)
    fp8_tflops: float               # Dense FP8 TFLOP/s (e.g., 1979.0)
    bf16_tflops: float              # Dense BF16 TFLOP/s (e.g., 989.0)
    pcie_h2d_gb_s: float = 28.0     # Host-to-device PCIe Gen5 effective GB/s

    @property
    def hbm_capacity_gib(self) -> float:
        return (self.hbm_capacity_gb * BYTES_PER_GB) / BYTES_PER_GIB

    @property
    def fp8_ridge_point(self) -> float:
        """Compute-to-bandwidth ridge point in FLOPs per byte for dense FP8."""
        return (self.fp8_tflops * 1e12) / (self.hbm_bandwidth_gb_s * BYTES_PER_GB)

    @property
    def bf16_ridge_point(self) -> float:
        """Compute-to-bandwidth ridge point in FLOPs per byte for dense BF16."""
        return (self.bf16_tflops * 1e12) / (self.hbm_bandwidth_gb_s * BYTES_PER_GB)


@dataclass(frozen=True)
class ModelServingSpec:
    """Served LLM footprint and KV-cache geometry on a single replica."""

    name: str
    params_billion: float           # Total active parameters in billions (e.g., 31.0)
    weight_bytes_per_param: float   # 1.0 for FP8, 2.0 for BF16, 0.5 for INT4
    num_layers: int                 # Transformer layers (e.g., 64)
    num_kv_heads: int               # GQA KV heads (e.g., 8)
    head_dim: int                   # Attention head dimension (e.g., 128)
    kv_bytes_per_elem: float        # 2.0 for BF16 KV cache, 1.0 for FP8 KV cache
    block_size_tokens: int = 16     # PagedAttention block size
    runtime_overhead_gb: float = 7.70  # CUDA context, activations, CUDA graphs (decimal GB)
    max_num_seqs: int = 64          # Engine max concurrent running sequences

    @property
    def weights_gb(self) -> float:
        return self.params_billion * 1e9 * self.weight_bytes_per_param / BYTES_PER_GB

    @property
    def weights_gib(self) -> float:
        return self.params_billion * 1e9 * self.weight_bytes_per_param / BYTES_PER_GIB

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K and V) * L * H_kv * d_head * bytes_per_elem
        return int(2 * self.num_layers * self.num_kv_heads * self.head_dim * self.kv_bytes_per_elem)

    @property
    def kv_kib_per_token(self) -> float:
        return self.kv_bytes_per_token / BYTES_PER_KIB

    @property
    def block_bytes(self) -> int:
        return self.kv_bytes_per_token * self.block_size_tokens

    @property
    def block_mib(self) -> float:
        return self.block_bytes / BYTES_PER_MIB

    def usable_kv_gb(self, gpu: GPUHardwareSpec) -> float:
        return max(0.0, gpu.hbm_capacity_gb - self.weights_gb - self.runtime_overhead_gb)

    def usable_kv_gib(self, gpu: GPUHardwareSpec) -> float:
        return (self.usable_kv_gb(gpu) * BYTES_PER_GB) / BYTES_PER_GIB

    def total_kv_blocks(self, gpu: GPUHardwareSpec) -> int:
        usable_bytes = self.usable_kv_gb(gpu) * BYTES_PER_GB
        return int(usable_bytes // self.block_bytes)

    def total_kv_tokens(self, gpu: GPUHardwareSpec) -> int:
        return self.total_kv_blocks(gpu) * self.block_size_tokens

    def max_kv_concurrency(self, gpu: GPUHardwareSpec, mean_seq_tokens: int) -> int:
        blocks_per_seq = math.ceil(mean_seq_tokens / self.block_size_tokens)
        if blocks_per_seq <= 0:
            return 0
        return min(self.max_num_seqs, self.total_kv_blocks(gpu) // blocks_per_seq)


H100_SXM5 = GPUHardwareSpec(
    name="NVIDIA H100 SXM5 80GB",
    hbm_capacity_gb=80.0,
    hbm_bandwidth_gb_s=3350.0,
    fp8_tflops=1979.0,
    bf16_tflops=989.0,
    pcie_h2d_gb_s=28.0,
)

SAFFRON_32B_FP8 = ModelServingSpec(
    name="Saffron-31B-FP8 (Gemma-4-31B class)",
    params_billion=31.0,
    weight_bytes_per_param=1.0,
    num_layers=64,
    num_kv_heads=8,
    head_dim=128,
    kv_bytes_per_elem=2.0,
    block_size_tokens=16,
    runtime_overhead_gb=7.70,
    max_num_seqs=64,
)


@dataclass(frozen=True)
class SignalSnapshot:
    """Simultaneous infrastructure and inference-native metrics at a given concurrency."""

    batch_size: int
    mean_seq_tokens: int
    waiting_requests: int
    decode_arithmetic_intensity: float     # FLOPs / byte
    tensor_flop_util: float                # True FP8 Tensor Core utilisation [0, 1]
    hbm_bw_util: float                     # Effective HBM bandwidth utilisation [0, 1]
    dcgm_gpu_util: float                   # DCGM_FI_DEV_GPU_UTIL (warp-active %) [0, 1]
    cpu_util: float                        # Container CPU utilisation [0, 1]
    kv_cache_occupancy: float              # vllm:kv_cache_usage_perc [0, 1]
    batch_ratio: float                     # running / max_num_seqs [0, 1]
    queued_prompt_tokens: int              # Sum of waiting prompt tokens
    estimated_ttft_p95_s: float            # Estimated tail TTFT in seconds
    decode_tok_s_per_seq: float            # Per-sequence decode speed (tok/s)
    total_decode_tok_s: float              # Aggregate replica decode throughput (tok/s)


def evaluate_signals_at_state(
    batch_size: int,
    mean_seq_tokens: int = 4096,
    waiting_requests: int = 0,
    mean_prompt_tokens: int = 2400,
    gpu: GPUHardwareSpec = H100_SXM5,
    model: ModelServingSpec = SAFFRON_32B_FP8,
    bw_efficiency: float = 0.72,
    prefill_tok_s: float = 14500.0,
) -> SignalSnapshot:
    """Compute coupled roofline, DCGM, CPU, and inference-native metrics.

    Demonstrates both failure modes of naive GPU utilisation scaling:
    1. Low concurrency (B = 1..4): high DCGM_FI_DEV_GPU_UTIL (~78-92%) due to
       memory-stalled warps streaming 31 GB of weights every decode step, despite
       < 2% Tensor Core FLOP utilisation and < 11% KV-cache occupancy.
    2. KV-saturated concurrency (B near KV limit, waiting_requests > 0): KV cache
       reaches 95-99% and TTFT explodes while Tensor Core utilisation stays below
       20% and CPU utilisation stays flat around 18-28%.
    """
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if mean_seq_tokens <= 0:
        raise ValueError("mean_seq_tokens must be positive")
    if waiting_requests < 0:
        raise ValueError("waiting_requests must be non-negative")

    total_blocks = model.total_kv_blocks(gpu)
    blocks_per_seq = math.ceil(mean_seq_tokens / model.block_size_tokens)
    used_blocks = min(total_blocks, batch_size * blocks_per_seq)
    kv_occ = used_blocks / total_blocks if total_blocks > 0 else 1.0

    # Bytes moved per decode iteration: full weights + active KV cache read
    weight_bytes = model.params_billion * 1e9 * model.weight_bytes_per_param
    kv_read_bytes = batch_size * mean_seq_tokens * model.kv_bytes_per_token
    total_bytes_per_step = weight_bytes + kv_read_bytes

    # FLOPs per decode step: 2 * N_params * B + 4 * L * H_kv * d_head * B * S (attention)
    gemm_flops = 2.0 * model.params_billion * 1e9 * batch_size
    attn_flops = 4.0 * model.num_layers * model.num_kv_heads * model.head_dim * batch_size * mean_seq_tokens
    total_flops_per_step = gemm_flops + attn_flops

    if batch_size == 0:
        return SignalSnapshot(
            batch_size=0,
            mean_seq_tokens=mean_seq_tokens,
            waiting_requests=waiting_requests,
            decode_arithmetic_intensity=0.0,
            tensor_flop_util=0.0,
            hbm_bw_util=0.0,
            dcgm_gpu_util=0.0,
            cpu_util=0.08,
            kv_cache_occupancy=0.0,
            batch_ratio=0.0,
            queued_prompt_tokens=waiting_requests * mean_prompt_tokens,
            estimated_ttft_p95_s=0.18,
            decode_tok_s_per_seq=0.0,
            total_decode_tok_s=0.0,
        )

    ai = total_flops_per_step / total_bytes_per_step

    # Step time bounded by max(memory time, compute time)
    eff_bw_bytes_s = gpu.hbm_bandwidth_gb_s * BYTES_PER_GB * bw_efficiency
    mem_time_s = total_bytes_per_step / eff_bw_bytes_s
    eff_flops_s = gpu.fp8_tflops * 1e12 * 0.65
    compute_time_s = total_flops_per_step / eff_flops_s
    step_time_s = max(mem_time_s, compute_time_s) + 0.00045  # 0.45 ms kernel launch/scheduler floor

    tflops_achieved = (total_flops_per_step / step_time_s) / 1e12
    tensor_flop_util = min(1.0, tflops_achieved / gpu.fp8_tflops)
    hbm_bw_util = min(1.0, (total_bytes_per_step / step_time_s) / (gpu.hbm_bandwidth_gb_s * BYTES_PER_GB))

    # DCGM_FI_DEV_GPU_UTIL measures % of sample intervals with >= 1 active warp on any SM.
    # During continuous decode at even B=1, weight-streaming kernels keep warps resident on SMs
    # for ~81% of wall time; however, when KV saturation triggers block-table scans / preemption
    # stalls (waiting_requests > 0 at high KV occupancy), host scheduling bubbles slightly reduce
    # warp residency even as latency explodes.
    active_warp_duty = min(0.97, 0.78 + 0.18 * (1.0 - math.exp(-batch_size / 5.0)))
    if kv_occ >= 0.92 and waiting_requests > 0:
        # Preemption/recomputation & scheduler bubble penalty under KV exhaustion
        stall_penalty = min(0.28, 0.04 * math.log1p(waiting_requests) + 0.12 * max(0.0, kv_occ - 0.92) / 0.08)
        dcgm_gpu_util = max(0.45, active_warp_duty - stall_penalty)
    else:
        dcgm_gpu_util = active_warp_duty

    # Container CPU utilisation (4-vCPU pod): flat ~12-26%, weakly coupled to GPU batch
    cpu_util = min(0.42, 0.10 + 0.0028 * batch_size + 0.0015 * min(waiting_requests, 40))

    decode_tok_s_per_seq = 1.0 / step_time_s
    total_decode_tok_s = batch_size * decode_tok_s_per_seq

    # Estimated p95 TTFT: base prefill + queueing delay from waiting prompts + KV drain wait
    base_prefill_s = mean_prompt_tokens / prefill_tok_s
    queued_prompt_tokens = waiting_requests * mean_prompt_tokens
    # When KV cache is near full, waiting requests must also wait for running decodes to free blocks
    kv_drain_wait_s = 0.0
    if kv_occ > 0.85 and waiting_requests > 0:
        # Rough mean remaining decode time ~ 3.2 s across active batch; slots free at B / 3.2 req/s
        slot_release_rate = max(0.5, batch_size / 4.2)
        kv_drain_wait_s = (waiting_requests / slot_release_rate) * 0.85
    queue_prefill_wait_s = queued_prompt_tokens / prefill_tok_s
    estimated_ttft_p95_s = 1.35 * (base_prefill_s + queue_prefill_wait_s + kv_drain_wait_s)

    return SignalSnapshot(
        batch_size=batch_size,
        mean_seq_tokens=mean_seq_tokens,
        waiting_requests=waiting_requests,
        decode_arithmetic_intensity=ai,
        tensor_flop_util=tensor_flop_util,
        hbm_bw_util=hbm_bw_util,
        dcgm_gpu_util=dcgm_gpu_util,
        cpu_util=cpu_util,
        kv_cache_occupancy=kv_occ,
        batch_ratio=batch_size / model.max_num_seqs,
        queued_prompt_tokens=queued_prompt_tokens,
        estimated_ttft_p95_s=estimated_ttft_p95_s,
        decode_tok_s_per_seq=decode_tok_s_per_seq,
        total_decode_tok_s=total_decode_tok_s,
    )


@dataclass(frozen=True)
class CompositeTargets:
    """Normalised target thresholds for inference-native composite scaling."""

    kv_cache_target: float = 0.72           # Target KV occupancy (72%)
    waiting_queue_target: float = 4.0       # Target waiting requests per replica
    queued_tokens_target: float = 12000.0   # Target queued prompt tokens per replica
    ttft_p95_target_s: float = 1.20         # Target p95 TTFT (below 1.50 s SLO)
    batch_ratio_target: float = 0.75        # Running / max_num_seqs target


def compute_composite_pressure(
    kv_cache_occupancy: float,
    waiting_requests_per_replica: float,
    queued_prompt_tokens_per_replica: float,
    ttft_p95_s: float,
    batch_ratio: float = 0.0,
    targets: CompositeTargets = CompositeTargets(),
) -> Dict[str, float]:
    """Compute max-of-normalised-ratios composite scaling pressure S_comp.

    Using max rather than a weighted mean guarantees that acute exhaustion of
    ANY single physical bottleneck (KV HBM blocks, prefill queue, or TTFT tail)
    cannot be masked by low pressure on the remaining dimensions.
    """
    r_kv = kv_cache_occupancy / targets.kv_cache_target
    r_wait = waiting_requests_per_replica / targets.waiting_queue_target
    r_qtok = queued_prompt_tokens_per_replica / targets.queued_tokens_target
    r_ttft = ttft_p95_s / targets.ttft_p95_target_s
    r_batch = batch_ratio / targets.batch_ratio_target

    ratios = {
        "kv_ratio": r_kv,
        "wait_ratio": r_wait,
        "queued_tokens_ratio": r_qtok,
        "ttft_ratio": r_ttft,
        "batch_ratio": r_batch,
    }
    dominant_name = max(ratios, key=ratios.get)
    composite_max = ratios[dominant_name]
    # Also compute weighted mean for comparison (to illustrate dilution risk)
    weighted_mean = 0.35 * r_kv + 0.25 * r_wait + 0.20 * r_qtok + 0.15 * r_ttft + 0.05 * r_batch
    return {
        **ratios,
        "composite_max": composite_max,
        "weighted_mean": weighted_mean,
        "dominant_signal": dominant_name,
    }


@dataclass(frozen=True)
class ColdStartBudget:
    """Component breakdown of pod cold-start actuation lag tau_boot (seconds)."""

    node_provision_s: float       # 0 if warm GPU node available; 90-240 s with Karpenter/CA
    pod_schedule_s: float         # kube-scheduler + CNI + device plugin allocation
    image_pull_gb: float          # Container image bytes to pull (0 if pre-cached on node)
    image_pull_gb_s: float        # Registry pull + decompress throughput (decimal GB/s)
    weights_gb: float             # Model weights size (decimal GB)
    weights_read_gb_s: float      # Storage-to-RAM read throughput (NVMe vs PVC vs S3)
    pcie_h2d_gb_s: float          # Host RAM to GPU HBM transfer rate (decimal GB/s)
    cuda_graph_capture_s: float   # Engine init + KV allocation + CUDA graph capture
    readiness_probe_s: float      # initialDelaySeconds + probe verification

    @property
    def image_pull_s(self) -> float:
        return self.image_pull_gb / self.image_pull_gb_s if self.image_pull_gb > 0 else 0.0

    @property
    def weights_load_s(self) -> float:
        # Pipelined or sequential read + H2D transfer; model sequential upper bound with 0.35 overlap
        read_s = self.weights_gb / self.weights_read_gb_s
        h2d_s = self.weights_gb / self.pcie_h2d_gb_s
        return read_s + 0.65 * h2d_s

    @property
    def tau_boot_s(self) -> float:
        return (
            self.node_provision_s
            + self.pod_schedule_s
            + self.image_pull_s
            + self.weights_load_s
            + self.cuda_graph_capture_s
            + self.readiness_probe_s
        )

    def breakdown(self) -> Dict[str, float]:
        return {
            "node_provision_s": self.node_provision_s,
            "pod_schedule_s": self.pod_schedule_s,
            "image_pull_s": round(self.image_pull_s, 2),
            "weights_load_s": round(self.weights_load_s, 2),
            "cuda_graph_capture_s": self.cuda_graph_capture_s,
            "readiness_probe_s": self.readiness_probe_s,
            "tau_boot_s": round(self.tau_boot_s, 2),
        }


@dataclass(frozen=True)
class ControlLoopStability:
    """Linearised delay-differential stability metrics for a K8s autoscaler loop."""

    tau_obs_s: float              # Mean telemetry observation lag (scrape + rate window + poll + sync)
    tau_boot_s: float             # Actuation dead-time (pod boot)
    tau_eff_s: float              # Total loop dead-time tau_obs + tau_boot
    loop_gain_per_s: float        # Effective proportional/integral control gain K (1/s)
    delay_gain_product: float     # Dimensionless K * tau_eff (critical limit = pi/2 = 1.5708)
    phase_margin_deg: float       # Phase margin at gain crossover (negative => unstable oscillation)
    is_stable: bool               # True iff K * tau_eff < pi/2 and phase_margin_deg > 15
    predicted_osc_period_s: float # Theoretical limit-cycle period T_osc = 2*(tau_eff + T_down_stab)
    recommended_min_scaledown_window_s: int  # Safe asymmetric scale-down stabilisation (>= 3 * tau_eff)


def analyse_control_loop_stability(
    tau_boot_s: float,
    scrape_interval_s: float = 15.0,
    rate_window_s: float = 60.0,
    keda_poll_interval_s: float = 15.0,
    hpa_sync_period_s: float = 15.0,
    scaledown_stabilisation_s: float = 60.0,
    scaleup_eval_period_s: float = 30.0,
    ignores_pending_pods: bool = True,
    deadband_width: float = 0.0,
) -> ControlLoopStability:
    """Derive phase margin and limit-cycle stability for a delayed replica controller.

    In a continuous-time linearisation around operating point N*, a controller that
    evaluates every T_eval seconds and issues replica adjustments with actuation
    dead-time tau_eff has open-loop transfer function L(s) = (K / s) * exp(-s * tau_eff).
    Gain crossover occurs at omega_c = K, where phase lag is pi/2 + K * tau_eff.
    Phase margin is PM = pi/2 - K * tau_eff (in radians). Stability requires
    K * tau_eff < pi/2 (~1.5708); practical engineering margin requires PM >= 30 deg
    (K * tau_eff <= pi/3 ~ 1.047).
    """
    if tau_boot_s < 0 or scaleup_eval_period_s <= 0:
        raise ValueError("Invalid timing parameters")

    # Mean observation delay = half of each periodic sampling/window stage
    tau_obs_s = 0.5 * (scrape_interval_s + rate_window_s + keda_poll_interval_s + hpa_sync_period_s)
    tau_eff_s = tau_obs_s + tau_boot_s

    # Effective proportional-integral gain K (1/s):
    # Without in-flight pending-pod awareness, every T_eval the controller re-integrates
    # the full error (effective gain ~ 1 / T_eval). With pending-pod awareness and a
    # hysteresis deadband, effective small-signal loop gain is damped substantially.
    base_gain = 1.0 / scaleup_eval_period_s
    if ignores_pending_pods:
        gain_factor = 1.0
    else:
        # Smith-predictor-like pending-pod accounting limits new action to once per tau_boot
        gain_factor = min(1.0, scaleup_eval_period_s / max(tau_eff_s * 1.4, scaleup_eval_period_s))
    deadband_damping = max(0.35, 1.0 - 1.2 * deadband_width)
    loop_gain = base_gain * gain_factor * deadband_damping

    k_tau = loop_gain * tau_eff_s
    pm_rad = (math.pi / 2.0) - k_tau
    pm_deg = math.degrees(pm_rad)

    # Limit-cycle period for relay/saturation delayed feedback:
    # Half-cycle up (~tau_eff) + half-cycle down (~tau_obs + scaledown_stabilisation_s)
    # Plus residual queue build/drain dwell (~0.5 * tau_boot)
    predicted_osc_period_s = 2.0 * (tau_eff_s + 0.5 * scaledown_stabilisation_s)

    recommended_min_down = int(math.ceil(max(300.0, 3.0 * tau_eff_s) / 60.0) * 60)

    return ControlLoopStability(
        tau_obs_s=round(tau_obs_s, 2),
        tau_boot_s=round(tau_boot_s, 2),
        tau_eff_s=round(tau_eff_s, 2),
        loop_gain_per_s=round(loop_gain, 5),
        delay_gain_product=round(k_tau, 4),
        phase_margin_deg=round(pm_deg, 2),
        is_stable=(k_tau < math.pi / 2.0 and pm_deg >= 15.0),
        predicted_osc_period_s=round(predicted_osc_period_s, 1),
        recommended_min_scaledown_window_s=recommended_min_down,
    )


def sweep_concurrency_signals(
    batch_sizes: List[int] | None = None,
    mean_seq_tokens: int = 4096,
    gpu: GPUHardwareSpec = H100_SXM5,
    model: ModelServingSpec = SAFFRON_32B_FP8,
) -> List[SignalSnapshot]:
    """Sweep concurrency from idle (0) through KV saturation with waiting queue."""
    if batch_sizes is None:
        batch_sizes = [0, 1, 2, 4, 8, 16, 24, 32, 38, 38, 38]
        waiting_list = [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 25]
    else:
        max_kv_b = model.max_kv_concurrency(gpu, mean_seq_tokens)
        waiting_list = [max(0, b - max_kv_b) for b in batch_sizes]
        batch_sizes = [min(b, max_kv_b) for b in batch_sizes]

    return [
        evaluate_signals_at_state(
            batch_size=b,
            mean_seq_tokens=mean_seq_tokens,
            waiting_requests=w,
            gpu=gpu,
            model=model,
        )
        for b, w in zip(batch_sizes, waiting_list)
    ]
