"""First-principles memory, communication and step-latency models for 5D LLM parallelism.

Covers Data Parallelism (DP), Tensor Parallelism (TP), Pipeline Parallelism (PP),
Context/Sequence Parallelism (CP: Ring Attention vs DeepSpeed Ulysses),
Expert Parallelism (EP), and hybrid 3D/4D layouts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from shlh.parallelism.collectives import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    FABRIC_PRESETS,
    LinkSpec,
    all_gather_cost,
    all_reduce_cost,
    all_to_all_cost,
    overlap_step_time_us,
    p2p_cost,
    reduce_scatter_cost,
)


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for a dense or MoE transformer LLM."""

    name: str
    label: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    d_model: int
    d_ff: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    weight_gb: float
    active_weight_gb: float
    kv_bytes_per_elem: float = 2.0
    act_bytes_per_elem: float = 2.0
    num_experts: int = 1
    top_k_experts: int = 1
    num_moe_layers: int = 0
    num_global_attn_layers: int | None = None
    sliding_window_size: int = 0
    precision_label: str = "BF16"

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 and self.num_moe_layers > 0

    @property
    def global_layers(self) -> int:
        return self.num_layers if self.num_global_attn_layers is None else self.num_global_attn_layers

    @property
    def sliding_layers(self) -> int:
        return self.num_layers - self.global_layers

    def kv_bytes_per_seq(self, context_tokens: int) -> float:
        """Exact KV-cache bytes for one sequence at context_tokens (full + sliding layers)."""
        if context_tokens < 0:
            raise ValueError(f"context_tokens must be >= 0, got {context_tokens}")
        per_layer_per_tok = 2.0 * self.num_kv_heads * self.head_dim * self.kv_bytes_per_elem
        global_bytes = self.global_layers * context_tokens * per_layer_per_tok
        if self.sliding_layers > 0 and self.sliding_window_size > 0:
            eff_window = min(context_tokens, self.sliding_window_size)
            sliding_bytes = self.sliding_layers * eff_window * per_layer_per_tok
        else:
            sliding_bytes = 0.0
        return global_bytes + sliding_bytes

    def kv_gb_per_seq(self, context_tokens: int) -> float:
        return self.kv_bytes_per_seq(context_tokens) / BYTES_PER_GB


@dataclass(frozen=True)
class GpuSpec:
    """Single-accelerator memory, bandwidth and compute specification (planning bounds)."""

    name: str
    label: str
    vram_gb: float
    usable_vram_gb: float
    hbm_bw_gbps: float
    bw_efficiency: float
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    compute_efficiency: float = 0.50

    @property
    def eff_hbm_gbps(self) -> float:
        return self.hbm_bw_gbps * self.bw_efficiency

    @property
    def eff_bf16_tflops(self) -> float:
        return self.peak_bf16_tflops * self.compute_efficiency

    @property
    def eff_fp8_tflops(self) -> float:
        return self.peak_fp8_tflops * self.compute_efficiency


GPU_PRESETS: dict[str, GpuSpec] = {
    "h100_80gb_sxm": GpuSpec(
        name="h100_80gb_sxm",
        label="NVIDIA H100 80 GB SXM5",
        vram_gb=80.0,
        usable_vram_gb=72.0,  # Matches Chapter 8 case-ledger (10% engine/activation reserve)
        hbm_bw_gbps=3350.0,
        bw_efficiency=0.75,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        compute_efficiency=0.50,
    ),
    "b200_180gb_sxm": GpuSpec(
        name="b200_180gb_sxm",
        label="NVIDIA B200 180 GB SXM",
        vram_gb=180.0,
        usable_vram_gb=162.0,
        hbm_bw_gbps=8000.0,
        bw_efficiency=0.75,
        peak_bf16_tflops=2250.0,
        peak_fp8_tflops=4500.0,
        compute_efficiency=0.50,
    ),
}

MODEL_PRESETS: dict[str, ModelSpec] = {
    "dense_70b_bf16": ModelSpec(
        name="dense_70b_bf16",
        label="Dense-70.55B (BF16)",
        total_params_b=70.55,
        active_params_b=70.55,
        num_layers=80,
        d_model=8192,
        d_ff=28672,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        weight_gb=141.10,
        active_weight_gb=141.10,
        kv_bytes_per_elem=2.0,
        act_bytes_per_elem=2.0,
        precision_label="BF16",
    ),
    "dense_70b_fp8": ModelSpec(
        name="dense_70b_fp8",
        label="Dense-70.55B (FP8 E4M3 + BF16 embed/head)",
        total_params_b=70.55,
        active_params_b=70.55,
        num_layers=80,
        d_model=8192,
        d_ff=28672,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        weight_gb=73.18,
        active_weight_gb=73.18,
        kv_bytes_per_elem=2.0,
        act_bytes_per_elem=2.0,
        precision_label="FP8",
    ),
    "dense_70b_mxfp4": ModelSpec(
        name="dense_70b_mxfp4",
        label="Dense-70.55B (MXFP4 + BF16 embed/head)",
        total_params_b=70.55,
        active_params_b=70.55,
        num_layers=80,
        d_model=8192,
        d_ff=28672,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        weight_gb=40.56,
        active_weight_gb=40.56,
        kv_bytes_per_elem=2.0,
        act_bytes_per_elem=2.0,
        precision_label="MXFP4",
    ),
    "gpt_oss_120b_mxfp4": ModelSpec(
        name="gpt_oss_120b_mxfp4",
        label="gpt-oss-120b (MoE 116.8B / 5.1B active, MXFP4)",
        total_params_b=116.8,
        active_params_b=5.1,
        num_layers=36,
        d_model=2880,
        d_ff=2880,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=64,
        vocab_size=201088,
        weight_gb=69.60,  # Exact Chapter 8 case-ledger conservative weight envelope
        active_weight_gb=3.40,
        kv_bytes_per_elem=2.0,
        act_bytes_per_elem=2.0,
        num_experts=128,
        top_k_experts=4,
        num_moe_layers=36,
        num_global_attn_layers=18,
        sliding_window_size=128,
        precision_label="MXFP4",
    ),
    "moe_671b_fp8": ModelSpec(
        name="moe_671b_fp8",
        label="Frontier-MoE-671B (37B active, FP8)",
        total_params_b=671.0,
        active_params_b=37.0,
        num_layers=61,
        d_model=7168,
        d_ff=2048,
        num_q_heads=128,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=129280,
        weight_gb=685.0,
        active_weight_gb=38.5,
        kv_bytes_per_elem=2.0,
        act_bytes_per_elem=2.0,
        num_experts=256,
        top_k_experts=8,
        num_moe_layers=58,
        precision_label="FP8",
    ),
}


@dataclass(frozen=True)
class ParallelLayout:
    """5D parallelism layout specification."""

    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    microbatches: int = 1
    virtual_stages: int = 1
    pp_schedule: str = "1f1b"  # 'gpipe' or '1f1b'
    cp_method: str = "ring_attention"  # 'ring_attention' or 'ulysses'
    tp_algorithm: str = "rabenseifner"  # 'ring', 'tree_binomial', 'rabenseifner', 'auto'
    ep_imbalance_factor: float = 1.0

    @property
    def gpus_per_replica(self) -> int:
        return self.tp * self.pp * self.cp

    @property
    def total_gpus(self) -> int:
        return self.dp * self.gpus_per_replica

    def validate(self, model: ModelSpec) -> list[str]:
        """Validate structural invariants; return non-fatal warnings."""
        if min(self.dp, self.tp, self.pp, self.cp, self.ep, self.microbatches, self.virtual_stages) < 1:
            raise ValueError("All parallelism degrees, microbatches and virtual_stages must be >= 1")
        if self.pp_schedule not in ("gpipe", "1f1b"):
            raise ValueError(f"Unsupported pp_schedule: {self.pp_schedule}")
        if self.cp_method not in ("ring_attention", "ulysses"):
            raise ValueError(f"Unsupported cp_method: {self.cp_method}")
        if model.num_q_heads % self.tp != 0:
            raise ValueError(
                f"tp={self.tp} must evenly divide num_q_heads={model.num_q_heads}"
            )
        if self.cp > 1 and self.cp_method == "ulysses" and model.num_q_heads % (self.tp * self.cp) != 0:
            raise ValueError(
                f"Ulysses CP={self.cp} with TP={self.tp} requires tp*cp to divide num_q_heads={model.num_q_heads}"
            )
        if self.ep > 1:
            if not model.is_moe:
                raise ValueError("Expert Parallelism (ep > 1) requires an MoE model")
            if model.num_experts % self.ep != 0:
                raise ValueError(
                    f"ep={self.ep} must divide num_experts={model.num_experts}"
                )
            if self.ep > self.dp * self.tp:
                raise ValueError(
                    f"ep={self.ep} cannot exceed attention DP*TP pool ({self.dp * self.tp})"
                )

        warnings: list[str] = []
        if self.tp > model.num_kv_heads:
            warnings.append(
                f"TP={self.tp} exceeds num_kv_heads={model.num_kv_heads}: KV heads replicated "
                f"{self.tp // model.num_kv_heads}x per GPU (KV sharding caps at {model.num_kv_heads}x)."
            )
        if model.num_layers % self.pp != 0:
            warnings.append(
                f"num_layers={model.num_layers} not divisible by PP={self.pp}: stage imbalance present."
            )
        if self.cp > 1 and self.cp_method == "ulysses" and self.cp > model.num_kv_heads:
            warnings.append(
                f"Ulysses CP={self.cp} exceeds num_kv_heads={model.num_kv_heads}: KV heads replicated across CP ranks."
            )
        return warnings


def tp_comm_volume_bytes(
    num_layers: int,
    tp_ranks: int,
    batch_size: int,
    seq_len: int,
    d_model: int,
    elem_bytes: float = 2.0,
) -> float:
    """Exact per-rank Megatron-LM TP communication volume per forward step.

    Two All-Reduces per transformer layer (post-attention W_O and post-MLP W_down),
    each moving 2 * ((P_TP - 1) / P_TP) * B * S * d_model * b_elem bytes per rank:
        V_TP = 2 * 2 * L * ((P_TP - 1) / P_TP) * B * S * d_model * b_elem
    """
    if tp_ranks < 1:
        raise ValueError(f"tp_ranks must be >= 1, got {tp_ranks}")
    if tp_ranks == 1 or num_layers == 0 or batch_size == 0 or seq_len == 0:
        return 0.0
    msg_bytes = float(batch_size) * float(seq_len) * float(d_model) * float(elem_bytes)
    return 2.0 * 2.0 * float(num_layers) * ((tp_ranks - 1) / tp_ranks) * msg_bytes


def pp_bubble_fraction(
    pp_ranks: int,
    microbatches: int,
    virtual_stages: int = 1,
) -> float:
    """Exact pipeline bubble fraction for GPipe, 1F1B and Interleaved 1F1B.

    f_bubble = (P_PP - 1) / (P_PP - 1 + v * M)
    """
    if pp_ranks < 1 or microbatches < 1 or virtual_stages < 1:
        raise ValueError("pp_ranks, microbatches and virtual_stages must be >= 1")
    if pp_ranks == 1:
        return 0.0
    num = float(pp_ranks - 1)
    den = float(pp_ranks - 1 + virtual_stages * microbatches)
    return num / den


def ep_all_to_all_volume_bytes(
    num_moe_layers: int,
    ep_ranks: int,
    batch_size: int,
    seq_len: int,
    top_k: int,
    d_model: int,
    elem_bytes: float = 2.0,
    imbalance_factor: float = 1.0,
) -> float:
    """Per-rank Expert Parallelism All-to-All communication volume (dispatch + combine)."""
    if ep_ranks < 1:
        raise ValueError(f"ep_ranks must be >= 1, got {ep_ranks}")
    if imbalance_factor < 1.0:
        raise ValueError(f"imbalance_factor must be >= 1.0, got {imbalance_factor}")
    if ep_ranks == 1 or num_moe_layers == 0 or batch_size == 0 or seq_len == 0:
        return 0.0
    msg_bytes = float(batch_size) * float(seq_len) * float(top_k) * float(d_model) * float(elem_bytes)
    # 2 All-to-Alls per MoE layer (dispatch + combine)
    return 2.0 * float(num_moe_layers) * imbalance_factor * ((ep_ranks - 1) / ep_ranks) * msg_bytes


def cp_ring_vs_ulysses_comparison(
    model: ModelSpec,
    cp_ranks: int,
    batch_size: int,
    seq_len: int,
    link: LinkSpec,
    gpu: GpuSpec,
) -> dict[str, Any]:
    """Compare Ring Attention vs DeepSpeed Ulysses Context Parallelism mathematically."""
    if cp_ranks < 1:
        raise ValueError(f"cp_ranks must be >= 1, got {cp_ranks}")
    if seq_len % cp_ranks != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by cp_ranks={cp_ranks}")

    chunk_len = seq_len / cp_ranks
    eff_tflops = gpu.eff_fp8_tflops if model.precision_label == "FP8" else gpu.eff_bf16_tflops
    eff_flops_s = eff_tflops * 1e12

    # Ring Attention: (P_CP - 1) ring steps passing local K and V blocks of chunk_len tokens
    kv_block_bytes = 2.0 * batch_size * chunk_len * model.num_kv_heads * model.head_dim * model.kv_bytes_per_elem
    ring_vol_per_layer = (cp_ranks - 1) * kv_block_bytes
    ring_step_comm = p2p_cost(kv_block_bytes, link, hops=1) if cp_ranks > 1 else p2p_cost(0.0, link, hops=0)
    ring_comm_per_layer_us = (cp_ranks - 1) * ring_step_comm.total_us

    # One attention block FLOPs per rank (Q_i @ K_j^T and P @ V_j): 4 * B * (S/P)^2 * H_q * d_h
    # Note: causal masking halves aggregate work across blocks (~2x factor), full-block worst-case is 4x.
    block_attn_flops = 4.0 * batch_size * (chunk_len ** 2) * model.num_q_heads * model.head_dim
    block_attn_us = (block_attn_flops / eff_flops_s) * 1e6
    ring_exposed_per_step_us = max(0.0, ring_step_comm.total_us - block_attn_us)
    ring_exposed_per_layer_us = (cp_ranks - 1) * ring_exposed_per_step_us

    # Exact critical chunk length (S / P_CP)* where block compute == KV transfer bandwidth time
    # 4 * (S/P)^2 * H_q * d_h / F_eff = 2 * (S/P) * H_kv * d_h * b_kv / B_eff
    # => (S/P)* = (b_kv * H_kv * F_eff) / (2 * H_q * B_eff)
    critical_chunk_tokens = (
        model.kv_bytes_per_elem * model.num_kv_heads * eff_flops_s
    ) / (2.0 * model.num_q_heads * link.eff_unidir_gbps * BYTES_PER_GB)

    # DeepSpeed Ulysses: 4 All-to-Alls per layer (Q, K, V before attention; O after attention)
    ulysses_feasible = (model.num_q_heads % cp_ranks == 0)
    q_o_buf = batch_size * chunk_len * model.num_q_heads * model.head_dim * model.act_bytes_per_elem
    # If cp_ranks > num_kv_heads, KV must be replicated to cp_ranks heads before All-to-All
    eff_kv_heads = max(model.num_kv_heads, cp_ranks) if cp_ranks > 1 else model.num_kv_heads
    k_v_buf = batch_size * chunk_len * eff_kv_heads * model.head_dim * model.act_bytes_per_elem
    a2a_q = all_to_all_cost(cp_ranks, q_o_buf, link)
    a2a_kv = all_to_all_cost(cp_ranks, k_v_buf, link)
    ulysses_vol_per_layer = 2.0 * a2a_q.per_rank_bytes_sent + 2.0 * a2a_kv.per_rank_bytes_sent
    ulysses_comm_per_layer_us = 2.0 * a2a_q.total_us + 2.0 * a2a_kv.total_us

    return {
        "model": model.name,
        "cp_ranks": cp_ranks,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "chunk_len": int(chunk_len),
        "link": link.name,
        "ring_attention": {
            "kv_block_bytes": kv_block_bytes,
            "comm_volume_per_layer_mb": ring_vol_per_layer / 1e6,
            "comm_volume_full_model_gb": (ring_vol_per_layer * model.global_layers) / BYTES_PER_GB,
            "raw_comm_per_layer_us": ring_comm_per_layer_us,
            "block_attn_compute_us": block_attn_us,
            "exposed_comm_per_layer_us": ring_exposed_per_layer_us,
            "comm_fully_hidden": ring_exposed_per_layer_us == 0.0,
            "critical_chunk_tokens": critical_chunk_tokens,
            "critical_total_seq_tokens": critical_chunk_tokens * cp_ranks,
        },
        "ulysses": {
            "feasible_without_q_pad": ulysses_feasible,
            "kv_head_replicated": cp_ranks > model.num_kv_heads,
            "comm_volume_per_layer_mb": ulysses_vol_per_layer / 1e6,
            "comm_volume_full_model_gb": (ulysses_vol_per_layer * model.global_layers) / BYTES_PER_GB,
            "exposed_comm_per_layer_us": ulysses_comm_per_layer_us,
            "max_cp_without_kv_rep": model.num_kv_heads,
            "max_cp_without_q_pad": model.num_q_heads,
        },
        "volume_ratio_ring_over_ulysses": (
            ring_vol_per_layer / ulysses_vol_per_layer if ulysses_vol_per_layer > 0 else 0.0
        ),
    }


@dataclass(frozen=True)
class LayoutEvaluation:
    """Complete memory, communication, latency and throughput evaluation of a 5D layout."""

    model_name: str
    gpu_name: str
    layout: dict[str, Any]
    phase: str
    batch_per_replica: int
    seq_len: int
    context_len: int
    fits_memory: bool
    weight_gb_per_gpu: float
    weight_gib_per_gpu: float
    free_kv_gb_per_gpu: float
    free_kv_gib_per_gpu: float
    kv_gb_per_seq_replica: float
    kv_gb_per_seq_per_gpu: float
    max_concurrent_seqs_per_replica: int
    max_concurrent_seqs_cluster: int
    tp_comm_volume_mb: float
    tp_comm_us: float
    pp_comm_us: float
    cp_comm_us: float
    ep_comm_us: float
    total_comm_us: float
    local_compute_us: float
    local_hbm_us: float
    local_exec_us: float
    step_latency_ms: float
    per_request_tok_s: float
    replica_throughput_tok_s: float
    cluster_throughput_tok_s: float
    comm_share_pct: float
    pp_bubble_fraction: float
    pp_peak_activation_microbatches: int
    tp_crosses_node: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hierarchical_tp_all_reduce_us(
    tp_ranks: int,
    msg_bytes: float,
    intra_link: LinkSpec,
    inter_link: LinkSpec,
    gpus_per_node: int,
    algorithm: str,
    force_inter_node_tp: bool,
) -> tuple[float, bool]:
    """Compute single TP All-Reduce time (us), accounting for intra-node vs cross-node hierarchy."""
    if tp_ranks <= 1 or msg_bytes == 0.0:
        return 0.0, False

    if force_inter_node_tp:
        cost = all_reduce_cost(tp_ranks, msg_bytes, inter_link, algorithm=algorithm)
        return cost.total_us, True

    if tp_ranks <= gpus_per_node:
        cost = all_reduce_cost(tp_ranks, msg_bytes, intra_link, algorithm=algorithm)
        return cost.total_us, False

    # Hierarchical 2D All-Reduce: intra-node RS -> inter-node AR on M/P_intra -> intra-node AG
    p_intra = gpus_per_node
    p_inter = math.ceil(tp_ranks / gpus_per_node)
    rs_alg = "rabenseifner" if algorithm == "rabenseifner" else "ring"
    intra_rs = reduce_scatter_cost(p_intra, msg_bytes, intra_link, algorithm=rs_alg)
    inter_ar = all_reduce_cost(p_inter, msg_bytes / p_intra, inter_link, algorithm=algorithm)
    intra_ag = all_gather_cost(p_intra, msg_bytes, intra_link, algorithm=rs_alg)
    return intra_rs.total_us + inter_ar.total_us + intra_ag.total_us, True


def evaluate_layout(
    model: ModelSpec,
    gpu: GpuSpec,
    layout: ParallelLayout,
    batch_per_replica: int = 1,
    seq_len: int = 1,
    context_len: int = 4096,
    phase: str = "decode",
    intra_link: LinkSpec | None = None,
    inter_link: LinkSpec | None = None,
    gpus_per_node: int = 8,
    overlap_efficiency: float = 0.0,
    force_inter_node_tp: bool = False,
) -> LayoutEvaluation:
    """Evaluate memory capacity, communication, step latency and cluster throughput."""
    if phase not in ("decode", "prefill"):
        raise ValueError(f"phase must be 'decode' or 'prefill', got {phase}")
    if batch_per_replica < 1 or seq_len < 1:
        raise ValueError("batch_per_replica and seq_len must be >= 1")

    warnings = layout.validate(model)
    intra = intra_link or FABRIC_PRESETS["nvlink4_sxm"]
    inter = inter_link or FABRIC_PRESETS["ib_ndr_400"]

    # 1. Memory per GPU (decimal GB and binary GiB)
    # Weights shard across TP and PP (and EP for routed MoE experts if EP > TP).
    if model.is_moe and layout.ep > layout.tp:
        shared_w = model.active_weight_gb * 0.25  # attention + embeddings approx
        expert_w = model.weight_gb - shared_w
        weight_gb_per_gpu = (shared_w / (layout.tp * layout.pp)) + (expert_w / (layout.ep * layout.pp))
    else:
        weight_gb_per_gpu = model.weight_gb / (layout.tp * layout.pp)
    weight_gib_per_gpu = (weight_gb_per_gpu * BYTES_PER_GB) / BYTES_PER_GIB

    free_kv_gb_per_gpu = gpu.usable_vram_gb - weight_gb_per_gpu
    free_kv_gib_per_gpu = (free_kv_gb_per_gpu * BYTES_PER_GB) / BYTES_PER_GIB
    fits_memory = free_kv_gb_per_gpu >= 0.0

    # KV-cache capacity (respecting GQA KV-head replication when TP > num_kv_heads)
    kv_gb_seq_replica = model.kv_gb_per_seq(context_len)
    kv_tp_shard = min(layout.tp, model.num_kv_heads)
    kv_shard_factor = kv_tp_shard * layout.pp * layout.cp
    kv_gb_seq_per_gpu = kv_gb_seq_replica / kv_shard_factor

    if fits_memory and kv_gb_seq_per_gpu > 0.0:
        max_seqs_replica = int(math.floor(free_kv_gb_per_gpu / kv_gb_seq_per_gpu))
    else:
        max_seqs_replica = 0
    max_seqs_cluster = max_seqs_replica * layout.dp

    # 2. Local compute and HBM bandwidth time per forward pass (per stage, then full replica)
    eff_tflops = gpu.eff_fp8_tflops if model.precision_label == "FP8" else gpu.eff_bf16_tflops
    eff_flops_s = eff_tflops * 1e12
    eff_hbm_bytes_s = gpu.eff_hbm_gbps * BYTES_PER_GB

    stage_layers = math.ceil(model.num_layers / layout.pp)
    layer_share = stage_layers / model.num_layers

    # Linear projection FLOPs: 2 * active_params * tokens_per_rank
    tokens_replica = batch_per_replica * seq_len
    tokens_per_cp = tokens_replica / layout.cp
    linear_flops_per_gpu = (2.0 * model.active_params_b * 1e9 * tokens_per_cp * layer_share) / layout.tp

    # Attention FLOPs
    if phase == "prefill":
        # Causal self-attention across seq_len
        attn_flops_full = 2.0 * model.global_layers * batch_per_replica * (seq_len ** 2) * model.num_q_heads * model.head_dim
        if model.sliding_layers > 0 and model.sliding_window_size > 0:
            w = min(seq_len, model.sliding_window_size)
            attn_flops_full += 2.0 * model.sliding_layers * batch_per_replica * seq_len * w * model.num_q_heads * model.head_dim
    else:
        # Decode: 1 query token attending over context_len keys/values
        attn_flops_full = 4.0 * model.global_layers * batch_per_replica * context_len * model.num_q_heads * model.head_dim
        if model.sliding_layers > 0 and model.sliding_window_size > 0:
            w = min(context_len, model.sliding_window_size)
            attn_flops_full += 4.0 * model.sliding_layers * batch_per_replica * w * model.num_q_heads * model.head_dim

    attn_flops_per_gpu = (attn_flops_full * layer_share) / (layout.tp * layout.cp)
    stage_compute_us = ((linear_flops_per_gpu + attn_flops_per_gpu) / eff_flops_s) * 1e6

    # HBM bytes read per GPU per stage
    if model.is_moe:
        # Coupon-collector expectation for fraction of routed experts touched in a batch of tokens
        p_miss = (1.0 - (model.top_k_experts / model.num_experts)) ** max(1.0, tokens_per_cp)
        touched_frac = 1.0 - p_miss
        # Shared attention/embed + touched experts
        shared_bytes = model.active_weight_gb * 0.25 * BYTES_PER_GB
        routed_bytes = (model.weight_gb - model.active_weight_gb * 0.25) * BYTES_PER_GB
        stage_weight_bytes_gpu = (
            (shared_bytes / layout.tp) + (routed_bytes * touched_frac / max(layout.tp, layout.ep))
        ) * layer_share
    else:
        stage_weight_bytes_gpu = (model.weight_gb * BYTES_PER_GB * layer_share) / layout.tp

    if phase == "decode":
        stage_kv_bytes_gpu = batch_per_replica * (model.kv_bytes_per_seq(context_len) * layer_share) / (kv_tp_shard * layout.cp)
    else:
        # Prefill writes KV cache once
        stage_kv_bytes_gpu = batch_per_replica * (model.kv_bytes_per_seq(seq_len) * layer_share) / (kv_tp_shard * layout.cp)

    stage_hbm_us = ((stage_weight_bytes_gpu + stage_kv_bytes_gpu) / eff_hbm_bytes_s) * 1e6
    stage_local_us = max(stage_compute_us, stage_hbm_us)

    # Full forward-pass local compute/HBM across all PP stages (sequential for a single microbatch)
    full_compute_us = stage_compute_us * layout.pp
    full_hbm_us = stage_hbm_us * layout.pp
    full_local_us = stage_local_us * layout.pp

    # 3. Collective communication costs across all active parallelism dimensions
    # TP: 2 All-Reduces per layer across L layers
    act_msg_bytes = batch_per_replica * (seq_len / layout.cp) * model.d_model * model.act_bytes_per_elem
    single_tp_ar_us, tp_crosses_node = _hierarchical_tp_all_reduce_us(
        tp_ranks=layout.tp,
        msg_bytes=act_msg_bytes,
        intra_link=intra,
        inter_link=inter,
        gpus_per_node=gpus_per_node,
        algorithm=layout.tp_algorithm,
        force_inter_node_tp=force_inter_node_tp,
    )
    tp_comm_us = 2.0 * model.num_layers * single_tp_ar_us
    tp_vol_bytes = tp_comm_volume_bytes(
        model.num_layers, layout.tp, batch_per_replica, int(seq_len / layout.cp), model.d_model, model.act_bytes_per_elem
    )

    # PP: (PP - 1) P2P activation sends across stage boundaries
    if layout.pp > 1:
        pp_link = inter if (layout.tp * layout.pp > gpus_per_node) else intra
        pp_msg_bytes = (batch_per_replica / layout.microbatches) * (seq_len / layout.cp) * model.d_model * model.act_bytes_per_elem
        pp_comm_us = p2p_cost(pp_msg_bytes, pp_link, hops=layout.pp - 1).total_us
    else:
        pp_comm_us = 0.0

    # CP: Ring Attention or Ulysses
    if layout.cp > 1:
        cp_link = inter if (layout.tp * layout.cp > gpus_per_node) else intra
        cp_res = cp_ring_vs_ulysses_comparison(model, layout.cp, batch_per_replica, seq_len, cp_link, gpu)
        if layout.cp_method == "ring_attention":
            cp_comm_us = model.global_layers * cp_res["ring_attention"]["exposed_comm_per_layer_us"]
        else:
            cp_comm_us = model.global_layers * cp_res["ulysses"]["exposed_comm_per_layer_us"]
    else:
        cp_comm_us = 0.0

    # EP: 2 All-to-Alls per MoE layer (dispatch + combine)
    if layout.ep > 1:
        ep_link = inter if layout.ep > gpus_per_node else intra
        ep_msg = batch_per_replica * (seq_len / layout.cp) * model.top_k_experts * model.d_model * model.act_bytes_per_elem
        ep_single = all_to_all_cost(layout.ep, ep_msg, ep_link, imbalance_factor=layout.ep_imbalance_factor)
        ep_comm_us = 2.0 * model.num_moe_layers * ep_single.total_us
    else:
        ep_comm_us = 0.0

    total_comm_us = tp_comm_us + pp_comm_us + cp_comm_us + ep_comm_us
    ov = overlap_step_time_us(full_local_us, total_comm_us, overlap_efficiency=overlap_efficiency)
    step_latency_ms = ov["step_us"] / 1000.0

    # PP bubble and steady-state throughput
    bubble = pp_bubble_fraction(layout.pp, layout.microbatches, layout.virtual_stages)
    peak_act_mb = layout.microbatches if layout.pp_schedule == "gpipe" else min(layout.microbatches, layout.pp)

    # Single-request token rate (decode: 1 / ITL; prefill: seq_len / TTFT)
    if phase == "decode":
        per_req_tok_s = 1000.0 / step_latency_ms if step_latency_ms > 0 else 0.0
        # For pipelined PP with M microbatches, each microbatch delivers batch/M tokens at stage cadence,
        # discounted by bubble fraction (1 - f_bubble)
        if layout.pp > 1:
            effective_step_ms = (step_latency_ms / layout.pp) / max(1e-9, (1.0 - bubble))
            # A batch of B requests split across M microbatches produces B tokens per effective pipeline sweep
            # Wait: for M microbatches of size B_micro, total tokens = M * B_micro = batch_per_replica
            # Total sweep time for M microbatches = (PP - 1 + M) * (stage_time)
            stage_step_ms = step_latency_ms / layout.pp
            sweep_ms = (layout.pp - 1 + layout.microbatches) * (stage_step_ms / layout.microbatches)
            # Note: batch_per_replica tokens in sweep_ms when batch_per_replica is split into M microbatches
            # More cleanly: M microbatches each with batch_per_replica/M sequences -> stage_time_micro ~ stage_local / M + comm
            # Using standard steady-state utilisation (1 - bubble) against aggregate PP throughput:
            replica_tok_s = (batch_per_replica * (1.0 - bubble)) * (1000.0 / (step_latency_ms / layout.pp)) if layout.microbatches >= layout.pp else (batch_per_replica * (1.0 - bubble) * 1000.0 / step_latency_ms)
            # Let's make PP throughput algebraically exact from (PP - 1 + M) stages:
            # Each microbatch of size B/M takes stage_t_micro; total time for M microbatches = (PP-1+M)*stage_t_micro
            # Using utilisation = M / (PP - 1 + M) = 1 - f_bubble, replica peak rate = (1 - f_bubble) * (batch / (step_latency_ms / pp))?
            # Wait: if PP=1, bubble=0 and rate = batch * 1000 / step_latency_ms.
            # If PP=4 and M=1 (no pipelining), bubble=3/4, rate MUST equal batch * 1000 / step_latency_ms (since 1 microbatch takes 4 stages = step_latency_ms)!
            # Check formula: (1 - 3/4) * 4 * (batch * 1000 / step_latency_ms) = (1/4) * 4 * rate_serial = rate_serial!
            # And if PP=4 and M=16, bubble=3/19, (1 - 3/19) * 4 = (16/19) * 4 = 3.368x faster throughput than serial!
            replica_tok_s = (1.0 - bubble) * layout.pp * (batch_per_replica * 1000.0 / step_latency_ms)
        else:
            replica_tok_s = batch_per_replica * 1000.0 / step_latency_ms if step_latency_ms > 0 else 0.0
    else:
        per_req_tok_s = (seq_len * 1000.0) / step_latency_ms if step_latency_ms > 0 else 0.0
        replica_tok_s = (1.0 - bubble) * layout.pp * (batch_per_replica * seq_len * 1000.0 / step_latency_ms) if step_latency_ms > 0 else 0.0

    cluster_tok_s = replica_tok_s * layout.dp

    return LayoutEvaluation(
        model_name=model.name,
        gpu_name=gpu.name,
        layout=asdict(layout),
        phase=phase,
        batch_per_replica=batch_per_replica,
        seq_len=seq_len,
        context_len=context_len,
        fits_memory=fits_memory,
        weight_gb_per_gpu=weight_gb_per_gpu,
        weight_gib_per_gpu=weight_gib_per_gpu,
        free_kv_gb_per_gpu=free_kv_gb_per_gpu,
        free_kv_gib_per_gpu=free_kv_gib_per_gpu,
        kv_gb_per_seq_replica=kv_gb_seq_replica,
        kv_gb_per_seq_per_gpu=kv_gb_seq_per_gpu,
        max_concurrent_seqs_per_replica=max_seqs_replica,
        max_concurrent_seqs_cluster=max_seqs_cluster,
        tp_comm_volume_mb=tp_vol_bytes / 1e6,
        tp_comm_us=tp_comm_us,
        pp_comm_us=pp_comm_us,
        cp_comm_us=cp_comm_us,
        ep_comm_us=ep_comm_us,
        total_comm_us=total_comm_us,
        local_compute_us=full_compute_us,
        local_hbm_us=full_hbm_us,
        local_exec_us=full_local_us,
        step_latency_ms=step_latency_ms,
        per_request_tok_s=per_req_tok_s,
        replica_throughput_tok_s=replica_tok_s,
        cluster_throughput_tok_s=cluster_tok_s,
        comm_share_pct=ov["comm_overhead_pct"],
        pp_bubble_fraction=bubble,
        pp_peak_activation_microbatches=peak_act_mb,
        tp_crosses_node=tp_crosses_node,
        warnings=warnings,
    )
