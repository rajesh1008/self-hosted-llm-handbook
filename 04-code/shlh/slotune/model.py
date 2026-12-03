"""Coupled inference-server performance model for SLO-driven flag tuning.

Models the physical coupling between key serving flags in modern continuous-batching
engines (vLLM, SGLang, TensorRT-LLM):
  - gpu_memory_utilization -> VRAM budget -> KV block pool -> preemption threshold
  - max_num_seqs -> decode batch concurrency vs KV saturation & preemption thrash
  - max_num_batched_tokens & enable_chunked_prefill -> prefill TTFT vs decode ITL jitter
  - block_size -> internal fragmentation vs prefix-cache alignment & attention coalescing
  - enable_prefix_caching -> effective uncached prompt reduction & shared KV block savings
  - enforce_eager & cuda_graph_max_bs -> kernel-launch latency vs capture VRAM overhead
  - kv_cache_dtype ('bf16' vs 'fp8') -> 2x KV capacity & 0.5x KV attention bandwidth
  - speculative_enabled -> low-batch decode speedup vs high-batch roofline crossover
  - tensor_parallel_size -> weight/KV sharding & bandwidth scaling vs NVLink all-reduce

All hardware and workload simulations are analytical Tier T0 models (SIMULATED Tier T0).
Decimal gigabytes (1 GB = 10^9 B) and binary gibibytes (1 GiB = 2^30 B) are tracked
explicitly throughout.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

BYTES_PER_GB: float = 1_000_000_000.0
BYTES_PER_GIB: float = float(1 << 30)  # 1,073,741,824 bytes


@dataclass(frozen=True)
class HardwareSpec:
    """Single-GPU hardware planning envelope (SIMULATED Tier T0)."""

    name: str
    vram_gb: float  # Decimal GB (e.g., 80.0 GB = 74.51 GiB for H100 SXM)
    peak_tflops_fp8: float  # Nominal dense FP8 TFLOP/s
    compute_efficiency: float  # Sustained compute utilisation factor in (0, 1]
    hbm_bw_gbs: float  # Nominal HBM bandwidth in decimal GB/s
    bw_efficiency: float  # Sustained HBM bandwidth factor in (0, 1]
    nvlink_bw_gbs: float  # Unidirectional interconnect bandwidth (GB/s) for TP all-reduce
    nvlink_latency_us: float  # Base collective latency per all-reduce call (microseconds)
    hourly_usd_per_gpu: float  # Planning cost per GPU-hour (USD)
    supports_fp8_kv: bool = True

    @property
    def vram_gib(self) -> float:
        return (self.vram_gb * BYTES_PER_GB) / BYTES_PER_GIB

    @property
    def effective_tflops(self) -> float:
        return self.peak_tflops_fp8 * self.compute_efficiency

    @property
    def effective_bw_gbs(self) -> float:
        return self.hbm_bw_gbs * self.bw_efficiency

    @property
    def ridge_point_flop_per_byte(self) -> float:
        """Hardware roofline ridge point I* = effective FLOP/s / effective B/s."""
        return (self.effective_tflops * 1e12) / (self.effective_bw_gbs * 1e9)


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture & memory parameters (decimal GB for weights, B/tok for KV)."""

    name: str
    active_params_b: float  # Active parameters per token in billions
    weights_gb: float  # Total weight footprint in decimal GB across all GPUs
    num_layers: int
    hidden_dim: int
    kv_bytes_per_token_bf16: int  # Exact BF16 KV cache bytes per token across all layers
    max_model_len: int = 32_768
    runtime_base_gb: float = 2.20  # Fixed PyTorch + NCCL + allocator overhead per GPU

    @property
    def weights_gib(self) -> float:
        return (self.weights_gb * BYTES_PER_GB) / BYTES_PER_GIB

    def kv_bytes_per_token(self, kv_cache_dtype: str) -> int:
        if kv_cache_dtype == "bf16":
            return self.kv_bytes_per_token_bf16
        if kv_cache_dtype == "fp8":
            return max(1, self.kv_bytes_per_token_bf16 // 2)
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype!r}")


@dataclass(frozen=True)
class WorkloadProfile:
    """Synthetic production workload descriptor."""

    name: str
    category: str  # 'interactive', 'batch', 'agentic', 'mixed_conservative'
    mean_prompt_tokens: int
    p95_prompt_tokens: int
    shared_prefix_tokens: int
    prefix_hit_rate: float  # Potential hit probability when KV pool retains prefixes
    mean_output_tokens: int  # Includes visible + reasoning tokens
    target_concurrency: int  # Typical active concurrent requests (arrival pressure)
    concurrent_sessions_retaining_prefix: int  # Distinct active/idle sessions needing prefix retention
    spec_acceptance_alpha: float  # Per-token acceptance rate under zero-param suffix/lookup draft
    prompt_cv: float = 0.35  # Coefficient of variation of active sequence lengths


@dataclass(frozen=True)
class SLOContract:
    """Explicit Service-Level Objective contract for a serving pool."""

    name: str
    max_p95_ttft_ms: float
    max_p95_itl_ms: float
    max_p99_itl_ms: float
    max_preemption_rate_per_1k: float
    min_goodput_tok_per_s: float
    min_vram_headroom_gb: float = 4.0  # Safety margin below physical VRAM to prevent OOM


@dataclass(frozen=True)
class ServerFlags:
    """Version-pinnable serving-engine flag bundle (vLLM / SGLang equivalent)."""

    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 2048
    enable_chunked_prefill: bool = True
    block_size: int = 16
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    cuda_graph_max_bs: int = 256
    kv_cache_dtype: str = "bf16"  # 'bf16' or 'fp8'
    speculative_enabled: bool = False
    speculative_k: int = 5
    speculative_draft_cost_c: float = 0.004  # Zero-parameter suffix/prompt-lookup default
    tensor_parallel_size: int = 1

    def validate(self) -> None:
        if not (0.50 <= self.gpu_memory_utilization <= 0.98):
            raise ValueError(
                f"gpu_memory_utilization must be in [0.50, 0.98], got {self.gpu_memory_utilization}"
            )
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")
        if self.max_num_batched_tokens < 64:
            raise ValueError(
                f"max_num_batched_tokens must be >= 64, got {self.max_num_batched_tokens}"
            )
        if self.block_size not in (8, 16, 32, 64):
            raise ValueError(f"block_size must be in (8, 16, 32, 64), got {self.block_size}")
        if self.kv_cache_dtype not in ("bf16", "fp8"):
            raise ValueError(
                f"kv_cache_dtype must be 'bf16' or 'fp8', got {self.kv_cache_dtype!r}"
            )
        if self.cuda_graph_max_bs < 1:
            raise ValueError(f"cuda_graph_max_bs must be >= 1, got {self.cuda_graph_max_bs}")
        if self.tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError(
                f"tensor_parallel_size must be in (1, 2, 4, 8), got {self.tensor_parallel_size}"
            )
        if self.speculative_k < 1 or self.speculative_k > 16:
            raise ValueError(f"speculative_k must be in [1, 16], got {self.speculative_k}")


@dataclass(frozen=True)
class VRAMPartition:
    """Explicit per-GPU VRAM budget breakdown in decimal GB and binary GiB."""

    usable_budget_gb: float
    weights_per_gpu_gb: float
    runtime_base_gb: float
    activation_workspace_gb: float
    cuda_graph_gb: float
    kv_pool_per_gpu_gb: float
    unreserved_headroom_gb: float
    total_kv_tokens: int
    total_kv_blocks: int
    oom_infeasible: bool

    @property
    def kv_pool_per_gpu_gib(self) -> float:
        return (self.kv_pool_per_gpu_gb * BYTES_PER_GB) / BYTES_PER_GIB


@dataclass(frozen=True)
class SimulationResult:
    """Full coupled performance & SLO evaluation output for one flag bundle."""

    flags: dict[str, Any]
    vram: dict[str, Any]
    effective_batch_size: int
    effective_prefix_hit_rate: float
    uncached_prompt_tokens_mean: float
    uncached_prompt_tokens_p95: float
    kv_utilisation: float
    preemption_rate_per_1k: float
    recompute_overhead_frac: float
    pure_decode_step_ms: float
    mixed_step_ms: float
    prefill_overlap_frac: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p50_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    itl_jitter_ratio_p99_p50: float
    spec_expected_tau: float
    spec_effective_speedup: float
    raw_output_tok_per_s: float
    goodput_output_tok_per_s: float
    goodput_req_per_s: float
    output_tok_per_s_per_usd_hr: float
    usd_per_million_output_tokens: float
    slo_pass: bool
    slo_violations: tuple[str, ...]
    oom_infeasible: bool


@dataclass(frozen=True)
class TPCrossoverRow:
    """Comparison row for TP=1 replicas vs TP=2/4/8 across a fixed GPU budget."""

    total_gpus: int
    tp_size: int
    num_replicas: int
    kv_pool_total_tokens_per_replica: int
    single_req_ttft_p95_ms: float
    single_req_itl_p95_ms: float
    replica_goodput_tok_per_s: float
    cluster_goodput_tok_per_s: float
    cluster_tok_per_s_per_usd_hr: float
    all_reduce_overhead_ms_per_step: float
    slo_pass: bool


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_vram_partition(
    hw: HardwareSpec,
    model: ModelSpec,
    flags: ServerFlags,
) -> VRAMPartition:
    """Partition single-GPU VRAM into weights, runtime, workspace, CUDA graphs, and KV pool.

    Formulas (per GPU, decimal GB):
      usable_budget_gb = hw.vram_gb * gpu_memory_utilization
      weights_per_gpu_gb = model.weights_gb / TP
      activation_workspace_gb = 0.35 + 0.00025 * max_num_batched_tokens
      cuda_graph_gb = 0.0 if enforce_eager else (0.60 + 0.006 * cuda_graph_max_bs)
      kv_pool_per_gpu_gb = usable_budget_gb - weights - runtime_base - activation - cuda_graph
    """
    flags.validate()
    tp = flags.tensor_parallel_size
    usable_gb = hw.vram_gb * flags.gpu_memory_utilization
    weights_gpu_gb = model.weights_gb / tp
    runtime_gb = model.runtime_base_gb + (0.45 if tp > 1 else 0.0)
    activation_gb = 0.35 + 0.00025 * float(flags.max_num_batched_tokens)
    cuda_graph_gb = 0.0 if flags.enforce_eager else (0.60 + 0.006 * float(flags.cuda_graph_max_bs))
    unreserved_headroom_gb = hw.vram_gb - usable_gb
    kv_pool_gpu_gb = usable_gb - weights_gpu_gb - runtime_gb - activation_gb - cuda_graph_gb

    if kv_pool_gpu_gb <= 0.25:
        return VRAMPartition(
            usable_budget_gb=round(usable_gb, 4),
            weights_per_gpu_gb=round(weights_gpu_gb, 4),
            runtime_base_gb=round(runtime_gb, 4),
            activation_workspace_gb=round(activation_gb, 4),
            cuda_graph_gb=round(cuda_graph_gb, 4),
            kv_pool_per_gpu_gb=round(max(0.0, kv_pool_gpu_gb), 4),
            unreserved_headroom_gb=round(unreserved_headroom_gb, 4),
            total_kv_tokens=0,
            total_kv_blocks=0,
            oom_infeasible=True,
        )

    kv_bytes_tok_total = model.kv_bytes_per_token(flags.kv_cache_dtype)
    # KV cache heads are sharded across TP GPUs, so total KV pool bytes = kv_pool_gpu_gb * TP
    total_kv_bytes = kv_pool_gpu_gb * BYTES_PER_GB * tp
    block_bytes = kv_bytes_tok_total * flags.block_size
    total_blocks = int(total_kv_bytes // block_bytes)
    total_tokens = total_blocks * flags.block_size

    return VRAMPartition(
        usable_budget_gb=round(usable_gb, 4),
        weights_per_gpu_gb=round(weights_gpu_gb, 4),
        runtime_base_gb=round(runtime_gb, 4),
        activation_workspace_gb=round(activation_gb, 4),
        cuda_graph_gb=round(cuda_graph_gb, 4),
        kv_pool_per_gpu_gb=round(kv_pool_gpu_gb, 4),
        unreserved_headroom_gb=round(unreserved_headroom_gb, 4),
        total_kv_tokens=total_tokens,
        total_kv_blocks=total_blocks,
        oom_infeasible=False,
    )


def _block_size_attention_factor(block_size: int) -> float:
    """KV-attention read efficiency multiplier by block size (16 = baseline 1.00)."""
    return {8: 1.08, 16: 1.00, 32: 0.97, 64: 0.95}[block_size]


def _all_reduce_ms(
    hw: HardwareSpec,
    model: ModelSpec,
    tp: int,
    active_tokens_in_step: float,
) -> float:
    """Two all-reduces per transformer layer across TP GPUs (ring/tree latency + payload)."""
    if tp <= 1:
        return 0.0
    hop_factor = 1.0 + 0.25 * math.log2(tp)
    lat_ms_per_call = (hw.nvlink_latency_us * hop_factor) / 1000.0
    # Payload per all-reduce: active_tokens * hidden_dim * 2 bytes (BF16/FP16 activations)
    payload_gb = (active_tokens_in_step * model.hidden_dim * 2.0) / BYTES_PER_GB
    bw_ms_per_call = (2.0 * (tp - 1) / tp) * (payload_gb / hw.nvlink_bw_gbs) * 1000.0
    return 2.0 * model.num_layers * (lat_ms_per_call + bw_ms_per_call)


def _expected_spec_tau(alpha: float, k: int) -> float:
    if k <= 0:
        return 1.0
    if abs(alpha - 1.0) < 1e-12:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def evaluate_config(
    hw: HardwareSpec,
    model: ModelSpec,
    workload: WorkloadProfile,
    flags: ServerFlags,
    slo: SLOContract,
) -> SimulationResult:
    """Evaluate coupled memory, preemption, TTFT, ITL jitter, goodput, and SLO pass/fail."""
    flags.validate()
    if flags.kv_cache_dtype == "fp8" and not hw.supports_fp8_kv:
        raise ValueError(f"Hardware {hw.name} does not support FP8 KV cache")

    vram = compute_vram_partition(hw, model, flags)
    tp = flags.tensor_parallel_size
    b_blk = flags.block_size

    # Effective concurrent batch size capped by max_num_seqs
    b_eff = min(flags.max_num_seqs, workload.target_concurrency)
    queued_excess = max(0, workload.target_concurrency - flags.max_num_seqs)

    # Check hard OOM or inability to fit even a single p95 sequence
    min_single_seq_tokens = workload.p95_prompt_tokens + workload.mean_output_tokens
    if vram.oom_infeasible or vram.total_kv_tokens < min_single_seq_tokens:
        return SimulationResult(
            flags=asdict(flags),
            vram=asdict(vram),
            effective_batch_size=b_eff,
            effective_prefix_hit_rate=0.0,
            uncached_prompt_tokens_mean=float(workload.mean_prompt_tokens),
            uncached_prompt_tokens_p95=float(workload.p95_prompt_tokens),
            kv_utilisation=9.99,
            preemption_rate_per_1k=1000.0,
            recompute_overhead_frac=1.0,
            pure_decode_step_ms=9999.0,
            mixed_step_ms=9999.0,
            prefill_overlap_frac=1.0,
            p50_ttft_ms=99999.0,
            p95_ttft_ms=99999.0,
            p50_itl_ms=9999.0,
            p95_itl_ms=9999.0,
            p99_itl_ms=9999.0,
            itl_jitter_ratio_p99_p50=1.0,
            spec_expected_tau=1.0,
            spec_effective_speedup=1.0,
            raw_output_tok_per_s=0.0,
            goodput_output_tok_per_s=0.0,
            goodput_req_per_s=0.0,
            output_tok_per_s_per_usd_hr=0.0,
            usd_per_million_output_tokens=999999.0,
            slo_pass=False,
            slo_violations=("OOM_OR_KV_POOL_TOO_SMALL",),
            oom_infeasible=True,
        )

    # 1. Block-size fragmentation & prefix-cache effective hit rate
    # Mean internal fragmentation per active sequence = (block_size - 1) / 2 tokens
    frag_tokens_per_seq = 0.5 * (b_blk - 1)
    avg_active_len = workload.mean_prompt_tokens + 0.5 * workload.mean_output_tokens

    # Prefix alignment: APC only matches full hash-aligned blocks of size block_size.
    aligned_prefix_tokens = (workload.shared_prefix_tokens // b_blk) * b_blk
    alignment_efficiency = (
        aligned_prefix_tokens / workload.shared_prefix_tokens
        if workload.shared_prefix_tokens > 0
        else 0.0
    )

    # Compute raw active working-set blocks before idle-prefix retention
    # If APC is enabled, shared prefix blocks across concurrent requests in the same pool
    # are deduplicated across active sequences for the shared-system portion.
    if flags.enable_prefix_caching and workload.shared_prefix_tokens > 0:
        # Active sequences deduplicate the common shared prefix (system/schema) while
        # retaining distinct session-specific prefix tails.
        shared_system_dedup = min(
            aligned_prefix_tokens,
            int(aligned_prefix_tokens * (0.65 if workload.category != "agentic" else 0.25)),
        )
        unique_tokens_per_active_seq = (
            max(0.0, avg_active_len - shared_system_dedup) + frag_tokens_per_seq
        )
        active_blocks_needed = (
            math.ceil(shared_system_dedup / b_blk)
            + b_eff * math.ceil(unique_tokens_per_active_seq / b_blk)
        )
        # Idle/retained session prefix blocks needed to sustain prefix_hit_rate
        retained_prefix_blocks_needed = (
            workload.concurrent_sessions_retaining_prefix
            * math.ceil(aligned_prefix_tokens / b_blk)
        )
        spare_blocks_for_cache = max(0, vram.total_kv_blocks - active_blocks_needed)
        if retained_prefix_blocks_needed > 0:
            retention_ratio = min(1.0, spare_blocks_for_cache / retained_prefix_blocks_needed)
        else:
            retention_ratio = 1.0
        effective_prefix_hit_rate = (
            workload.prefix_hit_rate * alignment_efficiency * retention_ratio
        )
    else:
        unique_tokens_per_active_seq = avg_active_len + frag_tokens_per_seq
        active_blocks_needed = b_eff * math.ceil(unique_tokens_per_active_seq / b_blk)
        effective_prefix_hit_rate = 0.0

    # 2. KV saturation & preemption-thrash model
    kv_utilisation = active_blocks_needed / max(1, vram.total_kv_blocks)
    # Burstiness causes preemptions to kick in once mean utilisation approaches ~0.85
    if kv_utilisation <= 0.78:
        preempt_prob = 0.0
    else:
        z = (kv_utilisation - 0.90) / (0.055 * max(0.5, workload.prompt_cv / 0.35))
        preempt_prob = max(0.0, min(0.95, _normal_cdf(z)))
    preemption_rate_per_1k = preempt_prob * 1000.0
    # Each preempted request must recompute ~75% of its context on re-admission
    recompute_overhead_frac = preempt_prob * 0.75 * (
        avg_active_len / max(1.0, workload.mean_prompt_tokens)
    )

    # Effective uncached prompt tokens per request (including preemption recomputation)
    cached_tokens_mean = workload.shared_prefix_tokens * effective_prefix_hit_rate
    uncached_prompt_mean = max(
        float(b_blk),
        (workload.mean_prompt_tokens - cached_tokens_mean) * (1.0 + recompute_overhead_frac),
    )
    uncached_prompt_p95 = max(
        float(b_blk),
        (workload.p95_prompt_tokens - cached_tokens_mean) * (1.0 + 1.25 * recompute_overhead_frac),
    )

    # 3. Pure decode step timing (roofline + CUDA graphs + TP all-reduce + speculation)
    kv_bpt = model.kv_bytes_per_token(flags.kv_cache_dtype)
    attn_blk_factor = _block_size_attention_factor(b_blk)

    # Speculative decoding parameters
    if flags.speculative_enabled:
        k_spec = flags.speculative_k
        m_verify = k_spec + 1
        e_tau = _expected_spec_tau(workload.spec_acceptance_alpha, k_spec)
        draft_c = flags.speculative_draft_cost_c
    else:
        k_spec = 0
        m_verify = 1
        e_tau = 1.0
        draft_c = 0.0

    def _step_time_ms(num_tokens_in_step: float, decode_seqs: int, is_mixed: bool) -> float:
        weights_read_gb = model.weights_gb / tp
        # KV read during attention for decode sequences + prefill prefix reads
        kv_read_gb = (
            (decode_seqs * avg_active_len * kv_bpt * attn_blk_factor) / BYTES_PER_GB
        ) / tp
        if is_mixed:
            # Prefill chunk also reads cached prefix KV for the chunked sequence
            kv_read_gb += (cached_tokens_mean * kv_bpt * attn_blk_factor) / (BYTES_PER_GB * tp)
        t_mem_ms = ((weights_read_gb + kv_read_gb) / hw.effective_bw_gbs) * 1000.0

        # Compute FLOPs: 2 * P_active * tokens + attention QK^T / PV FLOPs
        linear_flops = 2.0 * (model.active_params_b * 1e9) * num_tokens_in_step
        attn_flops = 4.0 * model.num_layers * model.hidden_dim * num_tokens_in_step * avg_active_len
        t_comp_ms = ((linear_flops + attn_flops) / tp) / (hw.effective_tflops * 1e12) * 1000.0

        t_roof_ms = max(t_mem_ms, t_comp_ms)

        # Kernel launch overhead: CUDA graphs eliminate Python/CUDA launch latency on decode
        if flags.enforce_eager:
            t_launch_ms = 0.25 + 0.085 * model.num_layers
        elif is_mixed:
            # Piecewise CUDA graphs handle decode; prefill chunk incurs modest kernel dispatch
            t_launch_ms = 0.25 + 0.018 * model.num_layers
        elif decode_seqs <= flags.cuda_graph_max_bs:
            t_launch_ms = 0.25
        else:
            # Exceeding cuda_graph_max_bs falls back to eager dispatch
            t_launch_ms = 0.25 + 0.085 * model.num_layers

        t_ar_ms = _all_reduce_ms(hw, model, tp, num_tokens_in_step)
        return t_roof_ms + t_launch_ms + t_ar_ms

    # Baseline (non-speculative) pure decode step for reference speedup calculation
    baseline_pure_dec_ms = _step_time_ms(float(b_eff), b_eff, is_mixed=False)
    if flags.speculative_enabled:
        verify_step_ms = _step_time_ms(float(b_eff * m_verify), b_eff, is_mixed=False)
        t_ref_b1 = _step_time_ms(1.0, 1, is_mixed=False)
        draft_overhead_ms = k_spec * draft_c * t_ref_b1
        spec_step_ms = verify_step_ms + draft_overhead_ms
        pure_decode_per_token_ms = spec_step_ms / e_tau
        spec_effective_speedup = baseline_pure_dec_ms / pure_decode_per_token_ms
    else:
        spec_step_ms = baseline_pure_dec_ms
        pure_decode_per_token_ms = baseline_pure_dec_ms
        spec_effective_speedup = 1.0

    # 4. Coupled chunked prefill & decode-step interference (strictly FLOP-conserving)
    decode_steps_per_req = workload.mean_output_tokens / e_tau
    total_prefill_tokens_per_lifetime = b_eff * uncached_prompt_mean

    if flags.enable_chunked_prefill:
        prefill_chunk_cap = max(32, flags.max_num_batched_tokens - b_eff)
        chunks_mean = max(1, math.ceil(uncached_prompt_mean / prefill_chunk_cap))
        chunks_p95 = max(1, math.ceil(uncached_prompt_p95 / prefill_chunk_cap))
        # Pooled chunked prefill packs up to prefill_chunk_cap tokens across waiting prompts,
        # ensuring strict FLOP conservation: prefill_steps_needed * eff_chunk_tokens == total_prefill_tokens
        eff_chunk_tokens = min(float(prefill_chunk_cap), total_prefill_tokens_per_lifetime)
        mixed_step_ms = _step_time_ms(float(b_eff) + eff_chunk_tokens, b_eff, is_mixed=True)
        pure_prefill_step_ms = _step_time_ms(float(flags.max_num_batched_tokens), 0, is_mixed=True)
        mixed_itl_ms = mixed_step_ms

        # Number of prefill-carrying steps needed across one request lifetime
        prefill_steps_needed = total_prefill_tokens_per_lifetime / max(1.0, eff_chunk_tokens)
        if prefill_steps_needed <= decode_steps_per_req:
            prefill_overlap_frac = prefill_steps_needed / max(1.0, decode_steps_per_req)
            extra_pure_prefill_steps = 0.0
        else:
            prefill_overlap_frac = 1.0
            extra_pure_prefill_steps = prefill_steps_needed - decode_steps_per_req

        # Conservation of wall-clock time across the request lifetime
        lifetime_time_ms = (
            decode_steps_per_req * (
                (1.0 - prefill_overlap_frac) * spec_step_ms
                + prefill_overlap_frac * mixed_step_ms
            )
            + extra_pure_prefill_steps * pure_prefill_step_ms
        )
        mean_step_ms = lifetime_time_ms / max(1.0, decode_steps_per_req)
        # Pure steps emit e_tau tokens per seq; mixed steps run standard 1-token decode
        mean_tokens_per_step_per_seq = (
            (1.0 - prefill_overlap_frac) * e_tau + prefill_overlap_frac * 1.0
        )
        # Effective extra stall on ITL if prefill demand overflows decode steps
        extra_prefill_stall_ms = (
            (extra_pure_prefill_steps / max(1.0, decode_steps_per_req)) * pure_prefill_step_ms
        )
    else:
        # Legacy monolithic prefill stalls all in-flight decode sequences completely
        chunks_mean = 1
        chunks_p95 = 1
        mixed_step_ms = _step_time_ms(uncached_prompt_mean, 0, is_mixed=True)
        mono_p95_ms = _step_time_ms(uncached_prompt_p95, 0, is_mixed=True)
        mixed_itl_ms = pure_decode_per_token_ms + mono_p95_ms
        prefill_overlap_frac = min(1.0, b_eff / max(1.0, decode_steps_per_req))
        mono_stall_per_decode_step = (b_eff * mixed_step_ms) / max(1.0, decode_steps_per_req)
        mean_step_ms = spec_step_ms + mono_stall_per_decode_step
        mean_tokens_per_step_per_seq = e_tau
        extra_prefill_stall_ms = 0.0

    # Preemption stall penalty on tail ITL (evicted request freezes for recompute window)
    preempt_itl_penalty_ms = preempt_prob * (mixed_step_ms * max(1.0, min(4.0, chunks_mean * 0.5)))

    # ITL percentiles (p50, p95, p99)
    if flags.enable_chunked_prefill:
        if prefill_overlap_frac < 0.45:
            p50_itl_ms = pure_decode_per_token_ms * (1.0 + 0.12 * prefill_overlap_frac) + extra_prefill_stall_ms
        else:
            blend = (prefill_overlap_frac - 0.45) / 0.55
            p50_itl_ms = (
                pure_decode_per_token_ms * (1.0 - blend)
                + mixed_itl_ms * blend
                + extra_prefill_stall_ms
            )

        # Smoothly account for Poisson arrival bursts hitting p95 ITL even at moderate overlap
        w95 = min(1.0, prefill_overlap_frac / 0.05)
        mixed_p95_target = mixed_itl_ms * (0.88 + 0.14 * prefill_overlap_frac)
        blended_p95 = (1.0 - w95) * (p50_itl_ms * 1.15) + w95 * mixed_p95_target
        p95_itl_ms = max(
            p50_itl_ms * 1.06,
            blended_p95 + extra_prefill_stall_ms + 0.6 * preempt_itl_penalty_ms,
        )

        p99_itl_ms = max(
            p95_itl_ms * 1.08,
            mixed_itl_ms * (1.06 + 0.18 * prefill_overlap_frac)
            + 1.2 * extra_prefill_stall_ms
            + 1.4 * preempt_itl_penalty_ms,
        )
    else:
        p50_itl_ms = pure_decode_per_token_ms * 1.05
        p95_itl_ms = pure_decode_per_token_ms + 0.65 * mixed_step_ms + preempt_itl_penalty_ms
        p99_itl_ms = mixed_itl_ms + 1.5 * preempt_itl_penalty_ms

    # 5. TTFT (p50 and p95): chunked prefill execution + admission queue wait
    req_service_time_s = (
        (workload.mean_output_tokens / max(0.1, mean_tokens_per_step_per_seq))
        * (mean_step_ms / 1000.0)
    )
    if queued_excess > 0:
        admission_queue_p50_ms = (queued_excess / max(1, b_eff)) * req_service_time_s * 500.0
        admission_queue_p95_ms = (queued_excess / max(1, b_eff)) * req_service_time_s * 1150.0
    else:
        admission_queue_p50_ms = 0.0
        admission_queue_p95_ms = 0.0

    # Prefill execution latency across chunks (exact full chunks + final partial chunk)
    prefill_contention_factor = 1.0 + 0.35 * prefill_overlap_frac + 1.2 * preempt_prob
    if flags.enable_chunked_prefill:
        rem_mean = max(1.0, uncached_prompt_mean - (chunks_mean - 1) * prefill_chunk_cap)
        rem_p95 = max(1.0, uncached_prompt_p95 - (chunks_p95 - 1) * prefill_chunk_cap)
        full_chunk_ms = _step_time_ms(float(b_eff) + float(prefill_chunk_cap), b_eff, is_mixed=True)
        last_chunk_mean_ms = _step_time_ms(float(b_eff) + rem_mean, b_eff, is_mixed=True)
        last_chunk_p95_ms = _step_time_ms(float(b_eff) + rem_p95, b_eff, is_mixed=True)
        raw_prefill_mean_ms = (chunks_mean - 1) * full_chunk_ms + last_chunk_mean_ms
        raw_prefill_p95_ms = (chunks_p95 - 1) * full_chunk_ms + last_chunk_p95_ms
        p50_ttft_ms = (
            raw_prefill_mean_ms * prefill_contention_factor
            + admission_queue_p50_ms
        )
        p95_ttft_ms = (
            raw_prefill_p95_ms * (prefill_contention_factor * 1.18)
            + admission_queue_p95_ms
        )
    else:
        p50_ttft_ms = mixed_step_ms * prefill_contention_factor + admission_queue_p50_ms
        p95_ttft_ms = mono_p95_ms * (prefill_contention_factor * 1.25) + admission_queue_p95_ms

    # 6. Throughput, goodput, and cost efficiency (tok/s/USD)
    steps_per_sec = 1000.0 / max(0.01, mean_step_ms)
    raw_output_tok_per_s = b_eff * mean_tokens_per_step_per_seq * steps_per_sec
    # Preemptions waste compute and drop completed output throughput
    net_output_tok_per_s = raw_output_tok_per_s / (1.0 + 0.85 * preempt_prob)

    # Evaluate SLO compliance
    violations: list[str] = []
    if p95_ttft_ms > slo.max_p95_ttft_ms:
        violations.append(
            f"p95_ttft_ms={p95_ttft_ms:.1f} > {slo.max_p95_ttft_ms:.1f}"
        )
    if p95_itl_ms > slo.max_p95_itl_ms:
        violations.append(
            f"p95_itl_ms={p95_itl_ms:.2f} > {slo.max_p95_itl_ms:.2f}"
        )
    if p99_itl_ms > slo.max_p99_itl_ms:
        violations.append(
            f"p99_itl_ms={p99_itl_ms:.2f} > {slo.max_p99_itl_ms:.2f}"
        )
    if preemption_rate_per_1k > slo.max_preemption_rate_per_1k:
        violations.append(
            f"preemptions={preemption_rate_per_1k:.1f}/1k > {slo.max_preemption_rate_per_1k:.1f}/1k"
        )
    if vram.unreserved_headroom_gb < slo.min_vram_headroom_gb:
        violations.append(
            f"vram_headroom_gb={vram.unreserved_headroom_gb:.2f} < {slo.min_vram_headroom_gb:.2f}"
        )

    # Goodput: fraction of output throughput delivered within SLO bounds
    # If every SLO passes, goodput = 100% of net throughput. If any SLO fails,
    # estimate the degraded SLO-compliant fraction smoothly so comparisons remain informative,
    # while slo_pass strictly flags False.
    if not violations:
        goodput_output_tok_per_s = net_output_tok_per_s
    else:
        ttft_ratio = min(1.0, slo.max_p95_ttft_ms / max(1.0, p95_ttft_ms))
        itl_ratio = min(1.0, slo.max_p95_itl_ms / max(0.1, p95_itl_ms))
        preempt_penalty = max(0.1, 1.0 - preempt_prob)
        goodput_output_tok_per_s = net_output_tok_per_s * (ttft_ratio * itl_ratio * preempt_penalty)

    if goodput_output_tok_per_s < slo.min_goodput_tok_per_s:
        violations.append(
            f"goodput={goodput_output_tok_per_s:.1f} < {slo.min_goodput_tok_per_s:.1f} tok/s"
        )

    slo_pass = len(violations) == 0
    goodput_req_per_s = goodput_output_tok_per_s / max(1, workload.mean_output_tokens)
    hourly_cost_usd = hw.hourly_usd_per_gpu * tp
    tok_per_s_per_usd_hr = goodput_output_tok_per_s / hourly_cost_usd
    usd_per_million_out = (
        (hourly_cost_usd / (goodput_output_tok_per_s * 3600.0)) * 1_000_000.0
        if goodput_output_tok_per_s > 0.0
        else 999999.0
    )

    return SimulationResult(
        flags=asdict(flags),
        vram=asdict(vram),
        effective_batch_size=b_eff,
        effective_prefix_hit_rate=round(effective_prefix_hit_rate, 4),
        uncached_prompt_tokens_mean=round(uncached_prompt_mean, 1),
        uncached_prompt_tokens_p95=round(uncached_prompt_p95, 1),
        kv_utilisation=round(kv_utilisation, 4),
        preemption_rate_per_1k=round(preemption_rate_per_1k, 2),
        recompute_overhead_frac=round(recompute_overhead_frac, 4),
        pure_decode_step_ms=round(pure_decode_per_token_ms, 3),
        mixed_step_ms=round(mixed_step_ms, 3),
        prefill_overlap_frac=round(prefill_overlap_frac, 4),
        p50_ttft_ms=round(p50_ttft_ms, 2),
        p95_ttft_ms=round(p95_ttft_ms, 2),
        p50_itl_ms=round(p50_itl_ms, 3),
        p95_itl_ms=round(p95_itl_ms, 3),
        p99_itl_ms=round(p99_itl_ms, 3),
        itl_jitter_ratio_p99_p50=round(p99_itl_ms / max(0.01, p50_itl_ms), 3),
        spec_expected_tau=round(e_tau, 3),
        spec_effective_speedup=round(spec_effective_speedup, 3),
        raw_output_tok_per_s=round(raw_output_tok_per_s, 2),
        goodput_output_tok_per_s=round(goodput_output_tok_per_s, 2),
        goodput_req_per_s=round(goodput_req_per_s, 4),
        output_tok_per_s_per_usd_hr=round(tok_per_s_per_usd_hr, 2),
        usd_per_million_output_tokens=round(usd_per_million_out, 4),
        slo_pass=slo_pass,
        slo_violations=tuple(violations),
        oom_infeasible=False,
    )


def evaluate_tp_crossover(
    hw: HardwareSpec,
    model: ModelSpec,
    workload: WorkloadProfile,
    base_flags: ServerFlags,
    slo: SLOContract,
    total_gpus: int = 8,
    tp_candidates: tuple[int, ...] = (1, 2, 4, 8),
) -> list[TPCrossoverRow]:
    """Compare TP=1..8 across a fixed GPU node (e.g. 8x H100) for latency vs cluster goodput."""
    rows: list[TPCrossoverRow] = []
    for tp in tp_candidates:
        if total_gpus % tp != 0:
            continue
        replicas = total_gpus // tp
        per_replica_conc = max(1, math.ceil(workload.target_concurrency / replicas))
        per_replica_sessions = max(
            1, math.ceil(workload.concurrent_sessions_retaining_prefix / replicas)
        )
        replica_workload = WorkloadProfile(
            name=workload.name,
            category=workload.category,
            mean_prompt_tokens=workload.mean_prompt_tokens,
            p95_prompt_tokens=workload.p95_prompt_tokens,
            shared_prefix_tokens=workload.shared_prefix_tokens,
            prefix_hit_rate=workload.prefix_hit_rate,
            mean_output_tokens=workload.mean_output_tokens,
            target_concurrency=per_replica_conc,
            concurrent_sessions_retaining_prefix=per_replica_sessions,
            spec_acceptance_alpha=workload.spec_acceptance_alpha,
            prompt_cv=workload.prompt_cv,
        )
        replica_slo = SLOContract(
            name=slo.name,
            max_p95_ttft_ms=slo.max_p95_ttft_ms,
            max_p95_itl_ms=slo.max_p95_itl_ms,
            max_p99_itl_ms=slo.max_p99_itl_ms,
            max_preemption_rate_per_1k=slo.max_preemption_rate_per_1k,
            min_goodput_tok_per_s=slo.min_goodput_tok_per_s / replicas,
            min_vram_headroom_gb=slo.min_vram_headroom_gb,
        )
        f = ServerFlags(
            gpu_memory_utilization=base_flags.gpu_memory_utilization,
            max_num_seqs=base_flags.max_num_seqs,
            max_num_batched_tokens=base_flags.max_num_batched_tokens,
            enable_chunked_prefill=base_flags.enable_chunked_prefill,
            block_size=base_flags.block_size,
            enable_prefix_caching=base_flags.enable_prefix_caching,
            enforce_eager=base_flags.enforce_eager,
            cuda_graph_max_bs=base_flags.cuda_graph_max_bs,
            kv_cache_dtype=base_flags.kv_cache_dtype,
            speculative_enabled=base_flags.speculative_enabled,
            speculative_k=base_flags.speculative_k,
            speculative_draft_cost_c=base_flags.speculative_draft_cost_c,
            tensor_parallel_size=tp,
        )
        res = evaluate_config(hw, model, replica_workload, f, replica_slo)
        ar_ms = _all_reduce_ms(hw, model, tp, float(res.effective_batch_size))
        cluster_goodput = res.goodput_output_tok_per_s * replicas
        cluster_cost = hw.hourly_usd_per_gpu * total_gpus
        rows.append(
            TPCrossoverRow(
                total_gpus=total_gpus,
                tp_size=tp,
                num_replicas=replicas,
                kv_pool_total_tokens_per_replica=int(res.vram["total_kv_tokens"]),
                single_req_ttft_p95_ms=res.p95_ttft_ms,
                single_req_itl_p95_ms=res.p95_itl_ms,
                replica_goodput_tok_per_s=res.goodput_output_tok_per_s,
                cluster_goodput_tok_per_s=round(cluster_goodput, 2),
                cluster_tok_per_s_per_usd_hr=round(cluster_goodput / cluster_cost, 2),
                all_reduce_overhead_ms_per_step=round(ar_ms, 3),
                slo_pass=res.slo_pass,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Handbook synthetic case presets (Saffron Ledger & Aldermoor Health Data)
# ---------------------------------------------------------------------------

def saffron_hardware_and_model() -> tuple[HardwareSpec, ModelSpec]:
    """Saffron Ledger planning envelope: H100 SXM 80 GB FP8 + Gemma-4-31B-class FP8."""
    hw = HardwareSpec(
        name="H100 SXM 80 GB (FP8)",
        vram_gb=80.0,
        peak_tflops_fp8=1979.0,
        compute_efficiency=0.50,
        hbm_bw_gbs=3350.0,
        bw_efficiency=0.72,
        nvlink_bw_gbs=450.0,
        nvlink_latency_us=12.0,
        hourly_usd_per_gpu=3.00,
        supports_fp8_kv=True,
    )
    model = ModelSpec(
        name="gemma-4-31b-fp8",
        active_params_b=31.0,
        weights_gb=31.0,
        num_layers=60,
        hidden_dim=5376,
        kv_bytes_per_token_bf16=40_960,
        max_model_len=65_536,
        runtime_base_gb=2.20,
    )
    return hw, model


def saffron_workloads_and_slos() -> dict[str, tuple[WorkloadProfile, SLOContract]]:
    """Three canonical Saffron Ledger workloads & SLO contracts (synthetic case)."""
    return {
        "knowledge_assistant": (
            WorkloadProfile(
                name="knowledge_assistant",
                category="interactive",
                mean_prompt_tokens=9_000,
                p95_prompt_tokens=12_500,
                shared_prefix_tokens=3_500,
                prefix_hit_rate=0.50,
                mean_output_tokens=1_250,  # 450 visible + 800 reasoning (case ledger)
                target_concurrency=48,
                concurrent_sessions_retaining_prefix=32,
                spec_acceptance_alpha=0.45,
                prompt_cv=0.38,
            ),
            SLOContract(
                name="saffron_interactive_slo",
                max_p95_ttft_ms=1_500.0,
                max_p95_itl_ms=48.0,
                max_p99_itl_ms=65.0,
                max_preemption_rate_per_1k=5.0,
                min_goodput_tok_per_s=1_250.0,
                min_vram_headroom_gb=5.0,
            ),
        ),
        "invoice_extraction": (
            WorkloadProfile(
                name="invoice_extraction",
                category="batch",
                mean_prompt_tokens=1_800,
                p95_prompt_tokens=3_200,
                shared_prefix_tokens=600,
                prefix_hit_rate=0.70,
                mean_output_tokens=220,
                target_concurrency=192,
                concurrent_sessions_retaining_prefix=12,
                spec_acceptance_alpha=0.30,
                prompt_cv=0.28,
            ),
            SLOContract(
                name="saffron_batch_slo",
                max_p95_ttft_ms=6_000.0,
                max_p95_itl_ms=600.0,
                max_p99_itl_ms=780.0,
                max_preemption_rate_per_1k=10.0,
                min_goodput_tok_per_s=1_800.0,
                min_vram_headroom_gb=4.0,
            ),
        ),
        "coding_assistant": (
            WorkloadProfile(
                name="coding_assistant",
                category="agentic",
                mean_prompt_tokens=18_000,  # 12k base + growing 18-step tool history
                p95_prompt_tokens=19_600,
                shared_prefix_tokens=16_800,  # Steady-state multi-turn history prefix
                prefix_hit_rate=0.92,  # 17 warm tool turns vs 1 cold session start
                mean_output_tokens=800,  # 300 visible + 500 reasoning (case ledger)
                target_concurrency=24,
                concurrent_sessions_retaining_prefix=45,  # 45 Saffron engineers
                spec_acceptance_alpha=0.76,  # High verbatim code-diff acceptance
                prompt_cv=0.32,
            ),
            SLOContract(
                name="saffron_agentic_slo",
                max_p95_ttft_ms=650.0,
                max_p95_itl_ms=48.0,
                max_p99_itl_ms=62.0,
                max_preemption_rate_per_1k=2.0,
                min_goodput_tok_per_s=1_350.0,
                min_vram_headroom_gb=5.0,
            ),
        ),
    }


def aldermoor_hardware_and_model() -> tuple[HardwareSpec, ModelSpec]:
    """Aldermoor Leipzig air-gapped 8x H100 node serving OSI gpt-oss-120b (Chapter 8)."""
    hw = HardwareSpec(
        name="H100 SXM 80 GB (Air-Gapped EU Node)",
        vram_gb=80.0,
        peak_tflops_fp8=1979.0,
        compute_efficiency=0.50,
        hbm_bw_gbs=3350.0,
        bw_efficiency=0.72,
        nvlink_bw_gbs=450.0,
        nvlink_latency_us=12.0,
        hourly_usd_per_gpu=3.50,  # Air-gapped on-prem amortised planning equivalent
        supports_fp8_kv=True,
    )
    model = ModelSpec(
        name="gpt-oss-120b-mxfp4",
        active_params_b=5.1,  # MoE active parameters per token (Chapter 8)
        weights_gb=69.6,  # Chapter 8 exact sizing figure (4.25-bit MXFP4 upper bound)
        num_layers=36,  # 18 full + 18 sliding attention layers (Chapter 8)
        hidden_dim=4096,
        kv_bytes_per_token_bf16=36_864,  # 18 full layers * 2 * 8 kv heads * 64 * 2 B (Chapter 8)
        max_model_len=65_536,
        runtime_base_gb=2.60,
    )
    return hw, model


def aldermoor_workload_and_slo() -> tuple[WorkloadProfile, SLOContract]:
    """Aldermoor single change-controlled profile covering clinical queries + summaries."""
    workload = WorkloadProfile(
        name="airgap_clinical_records",
        category="mixed_conservative",
        mean_prompt_tokens=24_000,
        p95_prompt_tokens=32_768,
        shared_prefix_tokens=4_000,
        prefix_hit_rate=0.45,
        mean_output_tokens=650,
        target_concurrency=48,  # Per 4-GPU replica (96 across 2x TP=4 replicas)
        concurrent_sessions_retaining_prefix=24,
        spec_acceptance_alpha=0.50,
        prompt_cv=0.30,
    )
    slo = SLOContract(
        name="aldermoor_airgap_change_controlled_slo",
        max_p95_ttft_ms=800.0,
        max_p95_itl_ms=25.0,
        max_p99_itl_ms=35.0,
        max_preemption_rate_per_1k=0.5,  # Strict near-zero preemption tolerance
        min_goodput_tok_per_s=1_800.0,
        min_vram_headroom_gb=10.0,  # Conservative >= 10 GB/GPU unreserved safety floor
    )
    return workload, slo
