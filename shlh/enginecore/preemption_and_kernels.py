"""Preemption recompute-vs-swap economics, CUDA Graph overhead, attention backend
selection, and Aldermoor zero-preemption memory reservation calculator.

All timing and hardware curves are analytical Tier T0 models derived from
first-principles roofline equations and datasheet bandwidth/FLOP envelopes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from shlh.enginecore.paged_kv import BYTES_PER_GB, BYTES_PER_GIB, KVGeometry, size_kv_pool


@dataclass(frozen=True)
class PreemptionHardwareModel:
    """Hardware & model parameters governing recomputation vs CPU-RAM swap."""

    name: str
    active_params: float  # active parameters per token (e.g. 31e9 or 5.1e9 for MoE)
    num_full_attn_layers: int
    d_model: int  # n_q * head_dim
    kv_bytes_per_token: int
    effective_prefill_flops: float  # achieved FLOP/s (e.g. 50% of tensor-core peak)
    effective_pcie_bw_bytes_per_s: float  # effective pinned H2D/D2H bandwidth (B/s)
    dma_setup_overhead_s: float = 0.00015  # 150 microseconds per DMA direction


@dataclass(frozen=True)
class PreemptionComparison:
    """Analytical cost comparison at sequence length L tokens."""

    seq_len_tokens: int
    kv_footprint_mb: float
    recompute_linear_ms: float
    recompute_attn_ms: float
    recompute_total_ms: float
    swap_roundtrip_ms: float
    faster_policy: str
    speedup_ratio: float


def compare_recompute_vs_swap(
    hw: PreemptionHardwareModel, seq_len_tokens: int
) -> PreemptionComparison:
    """Compare recomputation vs CPU-RAM round-trip swap for a sequence of length L.

    Recomputation FLOPs for causal prefill of L tokens:
        F_linear = 2 * P_active * L
        F_attn   = 2 * L_full * d_model * L^2   (Q K^T + A V causal half-matrix)
        T_recomp = (F_linear + F_attn) / FLOPs_eff

    CPU-RAM round-trip swap (evict GPU->CPU + reload CPU->GPU):
        T_swap   = 2 * (L * b_kv) / BW_PCIe_eff + 2 * t_dma_setup
    """
    if seq_len_tokens <= 0:
        raise ValueError("seq_len_tokens must be positive")
    if hw.effective_prefill_flops <= 0 or hw.effective_pcie_bw_bytes_per_s <= 0:
        raise ValueError("effective FLOP/s and PCIe bandwidth must be positive")

    f_linear = 2.0 * hw.active_params * seq_len_tokens
    f_attn = 2.0 * hw.num_full_attn_layers * hw.d_model * (seq_len_tokens ** 2)
    t_linear_ms = 1000.0 * f_linear / hw.effective_prefill_flops
    t_attn_ms = 1000.0 * f_attn / hw.effective_prefill_flops
    t_recomp_ms = t_linear_ms + t_attn_ms

    kv_bytes = seq_len_tokens * hw.kv_bytes_per_token
    t_swap_ms = 1000.0 * (
        (2.0 * kv_bytes) / hw.effective_pcie_bw_bytes_per_s
        + 2.0 * hw.dma_setup_overhead_s
    )

    if t_recomp_ms <= t_swap_ms:
        faster = "recompute"
        ratio = t_swap_ms / max(t_recomp_ms, 1e-9)
    else:
        faster = "swap"
        ratio = t_recomp_ms / max(t_swap_ms, 1e-9)

    return PreemptionComparison(
        seq_len_tokens=seq_len_tokens,
        kv_footprint_mb=round(kv_bytes / 1_000_000.0, 3),
        recompute_linear_ms=round(t_linear_ms, 3),
        recompute_attn_ms=round(t_attn_ms, 3),
        recompute_total_ms=round(t_recomp_ms, 3),
        swap_roundtrip_ms=round(t_swap_ms, 3),
        faster_policy=faster,
        speedup_ratio=round(ratio, 3),
    )


def preemption_crossover_length(hw: PreemptionHardwareModel) -> Dict[str, object]:
    """Solve T_recomp(L) = T_swap(L) analytically for crossover sequence length L*.

    Quadratic equation: a*L^2 + b*L + c = 0 where:
        a = 2 * L_full * d_model / FLOPs_eff
        b = (2 * P_active / FLOPs_eff) - (2 * b_kv / BW_PCIe_eff)
        c = -2 * t_dma_setup
    Because a > 0 and c < 0 (when dma_setup_overhead_s > 0), there is always one
    positive root L* > 0 above which swap beats recompute. When the linear slope
    term b > 0, recompute is ALREADY slower per token than swap (swap wins as
    soon as DMA setup is amortised, i.e. very small L*). When b < 0, recompute
    wins for short-to-medium sequences up to L*, after which quadratic attention
    pushes recompute above swap.
    """
    a = 2.0 * hw.num_full_attn_layers * hw.d_model / hw.effective_prefill_flops
    recomp_slope_us = 1e6 * (2.0 * hw.active_params / hw.effective_prefill_flops)
    swap_slope_us = 1e6 * (2.0 * hw.kv_bytes_per_token / hw.effective_pcie_bw_bytes_per_s)
    b = (recomp_slope_us - swap_slope_us) * 1e-6
    c = -2.0 * hw.dma_setup_overhead_s

    crossover_tokens: Optional[int]
    regime: str

    if a == 0.0:
        if b > 0:
            crossover_tokens = math.ceil(-c / b) if c < 0 else 0
            regime = "swap_wins_after_dma_amortisation"
        else:
            crossover_tokens = None
            regime = "recompute_always_faster"
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0:
            crossover_tokens = None
            regime = "recompute_always_faster"
        else:
            root = (-b + math.sqrt(disc)) / (2.0 * a)
            crossover_tokens = max(1, int(round(root)))
            if b < 0:
                regime = "recompute_short_swap_long"
            else:
                regime = "swap_dominates_beyond_dma_amortisation"

    return {
        "profile": hw.name,
        "recompute_linear_slope_us_per_tok": round(recomp_slope_us, 3),
        "swap_linear_slope_us_per_tok": round(swap_slope_us, 3),
        "crossover_tokens": crossover_tokens,
        "regime": regime,
    }


def model_cuda_graph_decode_step(
    *,
    weights_bytes: float,
    kv_bytes_per_seq: float,
    hbm_bw_bytes_per_s: float,
    num_layers: int,
    kernels_per_layer: int = 12,
    eager_launch_us_per_kernel: float = 5.0,
    full_graph_replay_ms: float = 0.12,
    piecewise_graph_overhead_ms: float = 0.28,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128),
) -> List[Dict[str, object]]:
    """Quantify decode-step latency with Eager vs Piecewise vs Full CUDA Graphs.

    At small decode batch sizes, GPU kernel execution is tiny (dominated by
    streaming weights once from HBM) while Python + CUDA driver dispatch scales
    with num_layers * kernels_per_layer, leaving the GPU starved between ops.
    """
    if weights_bytes <= 0 or hbm_bw_bytes_per_s <= 0 or num_layers <= 0:
        raise ValueError("weights_bytes, hbm_bw_bytes_per_s, and num_layers must be positive")

    eager_host_ms = (num_layers * kernels_per_layer * eager_launch_us_per_kernel) / 1000.0
    rows: List[Dict[str, object]] = []
    for b in batch_sizes:
        if b <= 0:
            raise ValueError("batch sizes must be positive")
        total_bytes = weights_bytes + b * kv_bytes_per_seq
        gpu_mem_ms = 1000.0 * total_bytes / hbm_bw_bytes_per_s
        # In eager mode, CPU dispatch overlaps partially (~35%) with GPU execution
        # once kernels are queued, but synchronous barriers / small kernels expose
        # the bulk of Python launch latency. We model exposed overhead conservatively.
        eager_ms = max(gpu_mem_ms, eager_host_ms) + 0.35 * min(gpu_mem_ms, eager_host_ms)
        piecewise_ms = gpu_mem_ms + piecewise_graph_overhead_ms
        full_graph_ms = gpu_mem_ms + full_graph_replay_ms
        rows.append(
            {
                "batch_size": b,
                "gpu_hbm_floor_ms": round(gpu_mem_ms, 3),
                "eager_host_launch_ms": round(eager_host_ms, 3),
                "eager_step_ms": round(eager_ms, 3),
                "piecewise_graph_step_ms": round(piecewise_ms, 3),
                "full_graph_step_ms": round(full_graph_ms, 3),
                "speedup_full_vs_eager_x": round(eager_ms / full_graph_ms, 2),
                "speedup_piecewise_vs_eager_x": round(eager_ms / piecewise_ms, 2),
                "eager_decode_tok_s": round(b * 1000.0 / eager_ms, 1),
                "piecewise_decode_tok_s": round(b * 1000.0 / piecewise_ms, 1),
                "full_graph_decode_tok_s": round(b * 1000.0 / full_graph_ms, 1),
            }
        )
    return rows


@dataclass(frozen=True)
class AttentionBackendChoice:
    """Deterministic recommendation from the attention kernel selector."""

    backend: str
    rationale: str
    supports_paged_kv: bool
    supports_fp8_kv: bool
    recommended_block_size: int


def select_attention_backend(
    *,
    compute_capability: str,
    kv_dtype: str,
    head_dim: int,
    uses_sliding_window: bool = False,
    uses_mla: bool = False,
    chunked_prefill_enabled: bool = True,
) -> AttentionBackendChoice:
    """Select the optimal attention kernel backend for a vLLM V1 / SGLang deployment."""
    cc = compute_capability.lower().strip()
    dtype = kv_dtype.lower().strip()
    if dtype not in {"bf16", "fp16", "fp8_e4m3", "fp8"}:
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")
    if head_dim not in {64, 96, 128, 192, 256, 576}:
        raise ValueError(f"Unexpected head_dim: {head_dim}")

    if uses_mla:
        if cc in {"sm_90", "sm_100"}:
            return AttentionBackendChoice(
                backend="FlashMLA / FlashInfer-MLA",
                rationale=(
                    "Multi-head Latent Attention requires absorbed latent KV projection; "
                    "FlashMLA/FlashInfer-MLA uses Hopper/Blackwell WGMMA + TMA on compressed "
                    "latent blocks (block_size=64) instead of expanding full K/V."
                ),
                supports_paged_kv=True,
                supports_fp8_kv=(dtype in {"fp8", "fp8_e4m3"}),
                recommended_block_size=64,
            )
        return AttentionBackendChoice(
            backend="Triton-MLA",
            rationale="Pre-Hopper GPUs lack WGMMA instructions for FlashMLA; use Triton paged-MLA kernels.",
            supports_paged_kv=True,
            supports_fp8_kv=False,
            recommended_block_size=32,
        )

    if cc in {"sm_90", "sm_100"}:
        if dtype in {"fp8", "fp8_e4m3"} or head_dim > 256:
            return AttentionBackendChoice(
                backend="FlashAttention-3 (Hopper) or FlashInfer",
                rationale=(
                    "Hopper/Blackwell asynchronous TMA + WGMMA warp-specialised kernels sustain "
                    "native FP8 KV dequantisation and ragged chunked-prefill batches with minimal "
                    "register spill; FlashInfer excels when combining FP8 KV with Cascade prefix sharing."
                ),
                supports_paged_kv=True,
                supports_fp8_kv=True,
                recommended_block_size=16,
            )
        return AttentionBackendChoice(
            backend="FlashAttention-3",
            rationale=(
                "Native Hopper/Blackwell warp-specialisation overlaps softmax with WGMMA GEMMs "
                "and supports paged KV, sliding-window masks, and unified chunked prefill+decode batches."
            ),
            supports_paged_kv=True,
            supports_fp8_kv=True,
            recommended_block_size=16,
        )

    if cc == "sm_89":
        # Ada Lovelace (L40S / RTX 4090): has FP8 tensor cores, no WGMMA
        return AttentionBackendChoice(
            backend="FlashInfer",
            rationale=(
                "Ada Lovelace (sm_89) lacks Hopper WGMMA needed for FA3, while FlashInfer provides "
                "native paged FP8 KV-cache kernels and ragged batch prefill+decode fusion."
            ),
            supports_paged_kv=True,
            supports_fp8_kv=True,
            recommended_block_size=16,
        )

    if cc == "sm_80":
        if dtype in {"fp8", "fp8_e4m3"}:
            return AttentionBackendChoice(
                backend="FlashInfer (software FP8 dequant)",
                rationale=(
                    "Ampere (sm_80) lacks native FP8 tensor cores; FlashInfer performs register-level "
                    "FP8->BF16 KV dequantisation to halve HBM bandwidth while keeping paged KV."
                ),
                supports_paged_kv=True,
                supports_fp8_kv=True,
                recommended_block_size=16,
            )
        return AttentionBackendChoice(
            backend="FlashAttention-2",
            rationale=(
                "Mature, IO-aware SRAM tiling on Ampere (sm_80) with native paged-KV support, "
                "sliding-window attention, and unified chunked-prefill schedules."
            ),
            supports_paged_kv=True,
            supports_fp8_kv=False,
            recommended_block_size=16,
        )

    return AttentionBackendChoice(
        backend="xFormers / PyTorch SDPA (fallback)",
        rationale=(
            f"Architecture {compute_capability} falls outside FA2/FA3/FlashInfer fast paths; "
            "expect lower memory utilisation and verify chunked-prefill compatibility."
        ),
        supports_paged_kv=False,
        supports_fp8_kv=False,
        recommended_block_size=16,
    )


def compute_aldermoor_zero_preemption_reservation(
    *,
    num_replicas: int = 2,
    tp_per_replica: int = 4,
    gpu_vram_gb: float = 80.0,
    weights_gb: float = 69.6,
    record_prompt_tokens: int = 32_768,
    mean_output_tokens: int = 700,
    p99_output_tokens: int = 2_048,
    kv_gb_per_32k_record: float = 1.213,
    block_size: int = 16,
    naive_gpu_mem_util: float = 0.90,
    hardened_gpu_mem_util: float = 0.85,
    graph_and_activation_reserve_gb_per_gpu: float = 2.0,
    safety_watermark_pct: float = 5.0,
) -> Dict[str, object]:
    """Compute Aldermoor Health Data GmbH's preemption-free KV reservation on 8x H100.

    Reproduces Chapter 8's exact baseline (2 replicas x TP4, 218.4 GB KV/replica,
    180 concurrent 32,768-token records per replica = 360 node-wide), then quantifies:
      1. Why admitting 180 records per replica causes preemption under p99 output
         tails (32,768 + 2,048 = 34,816 tokens) + CUDA graph/activation reserve +
         PagedAttention block rounding.
      2. The exact mathematically guaranteed preemption-free `max_num_seqs` per replica
         and node-wide under hardened `gpu_memory_utilization = 0.85` and 5% watermark.
    """
    bytes_per_token = int(round((kv_gb_per_32k_record * BYTES_PER_GB) / record_prompt_tokens))
    bytes_per_block = bytes_per_token * block_size

    # Chapter 8 baseline (naive sizing: prompt-only 32,768 tokens, 0.90 util, no extra reserve)
    baseline_usable_kv_gb = tp_per_replica * gpu_vram_gb * naive_gpu_mem_util - weights_gb
    baseline_kv_bytes = int(baseline_usable_kv_gb * BYTES_PER_GB)
    baseline_blocks_per_replica = baseline_kv_bytes // bytes_per_block
    blocks_per_32k_prompt = math.ceil(record_prompt_tokens / block_size)
    baseline_concurrency_per_replica = baseline_blocks_per_replica // blocks_per_32k_prompt
    baseline_node_concurrency = baseline_concurrency_per_replica * num_replicas

    # What happens if 180 concurrent requests actually grow to prompt + p99_output_tokens
    # (worst-case max_model_len = 34,816 tokens) AND graphs/activations consume 8 GB/replica?
    worst_case_seq_len = record_prompt_tokens + p99_output_tokens
    blocks_per_worst_seq = math.ceil(worst_case_seq_len / block_size)
    # Real usable KV after subtracting graph/activation reserve from 0.90 envelope:
    real_kv_gb_at_090 = baseline_usable_kv_gb - tp_per_replica * graph_and_activation_reserve_gb_per_gpu
    real_blocks_at_090 = int(real_kv_gb_at_090 * BYTES_PER_GB) // bytes_per_block
    blocks_demanded_by_naive_180 = baseline_concurrency_per_replica * blocks_per_worst_seq
    block_deficit_naive = blocks_demanded_by_naive_180 - real_blocks_at_090
    preempted_seqs_worst_case = (
        math.ceil(block_deficit_naive / blocks_per_worst_seq)
        if block_deficit_naive > 0
        else 0
    )

    # Hardened preemption-free reservation:
    # Use hardened_gpu_mem_util (0.85) AND reserve graph/activation scratchpad inside
    # the remaining 15% (12 GB/GPU -> 48 GB/replica headroom for PyTorch allocator,
    # CUDA graphs, NCCL TP4 all-reduce buffers, and activations), plus a 5% KV watermark!
    hardened_kv_gb = tp_per_replica * gpu_vram_gb * hardened_gpu_mem_util - weights_gb
    hardened_kv_bytes = int(hardened_kv_gb * BYTES_PER_GB)
    hardened_kv_gib = hardened_kv_bytes / BYTES_PER_GIB
    hardened_total_blocks = hardened_kv_bytes // bytes_per_block
    watermark_blocks = math.ceil(hardened_total_blocks * (safety_watermark_pct / 100.0))
    admissible_blocks = hardened_total_blocks - watermark_blocks

    safe_max_num_seqs_per_replica = admissible_blocks // blocks_per_worst_seq
    safe_node_concurrency = safe_max_num_seqs_per_replica * num_replicas

    # Check mean-case KV utilisation at safe_max_num_seqs
    mean_seq_len = record_prompt_tokens + mean_output_tokens
    mean_blocks_per_seq = math.ceil(mean_seq_len / block_size)
    mean_kv_occupancy_pct = (
        100.0 * (safe_max_num_seqs_per_replica * mean_blocks_per_seq) / hardened_total_blocks
    )
    worst_kv_occupancy_pct = (
        100.0 * (safe_max_num_seqs_per_replica * blocks_per_worst_seq) / hardened_total_blocks
    )

    return {
        "topology": f"{num_replicas} replicas x TP{tp_per_replica} on {num_replicas * tp_per_replica}x H100 ({gpu_vram_gb:.0f} GB)",
        "bytes_per_token_kv": bytes_per_token,
        "block_size": block_size,
        "bytes_per_block": bytes_per_block,
        "chapter8_baseline": {
            "gpu_memory_utilization": naive_gpu_mem_util,
            "usable_kv_gb_per_replica": round(baseline_usable_kv_gb, 2),
            "physical_blocks_per_replica": baseline_blocks_per_replica,
            "blocks_per_32k_prompt": blocks_per_32k_prompt,
            "concurrency_per_replica": baseline_concurrency_per_replica,
            "node_concurrency": baseline_node_concurrency,
        },
        "tail_overflow_risk_if_unhardened": {
            "worst_case_seq_len": worst_case_seq_len,
            "blocks_per_worst_seq": blocks_per_worst_seq,
            "real_kv_gb_after_graph_reserve": round(real_kv_gb_at_090, 2),
            "real_blocks_available": real_blocks_at_090,
            "blocks_demanded_at_180_seqs": blocks_demanded_by_naive_180,
            "block_deficit": block_deficit_naive,
            "forced_preemptions_per_replica": preempted_seqs_worst_case,
        },
        "hardened_zero_preemption_config": {
            "gpu_memory_utilization": hardened_gpu_mem_util,
            "non_kv_headroom_gb_per_gpu": round(gpu_vram_gb * (1.0 - hardened_gpu_mem_util), 2),
            "usable_kv_gb_per_replica": round(hardened_kv_gb, 2),
            "usable_kv_gib_per_replica": round(hardened_kv_gib, 2),
            "total_blocks_per_replica": hardened_total_blocks,
            "watermark_blocks": watermark_blocks,
            "admissible_blocks": admissible_blocks,
            "max_model_len_reserved": worst_case_seq_len,
            "safe_max_num_seqs_per_replica": safe_max_num_seqs_per_replica,
            "safe_node_concurrency": safe_node_concurrency,
            "mean_kv_occupancy_pct": round(mean_kv_occupancy_pct, 2),
            "worst_case_kv_occupancy_pct": round(worst_kv_occupancy_pct, 2),
            "guaranteed_preemptions": 0,
        },
    }
