"""Wide-EP All-to-All communication model, MoE Sizing Worksheet, and MoE-vs-Dense comparator.

Extends Frameworks 4 (Memory & KV Sizing), 5 (Parallelism & Communication Topology),
and 7 (Serving Economics & TCO) to sparse Mixture-of-Experts fleets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from .activation import expected_active_experts_uniform, zipf_inclusion_probabilities
from .imbalance import build_eplb_plan, evaluate_deterministic_imbalance
from .models import GB_DECIMAL, GIB_BINARY, HardwareSpec, ModelSpec, QuantProfile


@dataclass(frozen=True)
class AllToAllStats:
    """Exact all-to-all dispatch + combine byte volume and latency for one MoE layer."""

    ep_size: int
    global_batch_tokens: int  # B * S across the entire EP group
    local_batch_tokens: float  # (B * S) / P_EP per rank
    top_k: int
    d_model: int
    dispatch_bytes_per_elem: float
    combine_bytes_per_elem: float
    total_cluster_volume_mb: float  # V_a2a across all ranks in decimal MB
    per_rank_traffic_mb: float  # Unidirectional bytes sent/received per rank (MB)
    effective_interconnect_gb_s: float
    fabric_regime: str  # "single_gpu", "intra_nvlink", or "inter_node_ib"
    unoverlapped_comm_ms_per_layer: float
    overlapped_comm_ms_per_layer: float
    total_moe_comm_ms_per_step: float
    overlapped_moe_comm_ms_per_step: float


def compute_all_to_all_layer(
    model: ModelSpec,
    quant: QuantProfile,
    hw: HardwareSpec,
    ep_size: int,
    global_batch_tokens: int,
    rho_rank: float = 1.0,
    overlap_efficiency: float = 0.0,
    compute_hide_budget_ms_per_layer: float = 0.0,
    node_limited_nodes: Optional[int] = None,
) -> AllToAllStats:
    """Compute exact all-to-all dispatch + combine byte volume and step latency.

    Formula (symmetric b_act):
        V_a2a = 2 * (B * S) * k * d_model * b_act * (1 - 1 / P_EP)
    Generalised for asymmetric dispatch/combine precision (e.g. DeepEP FP8 dispatch + BF16 combine):
        V_a2a = (B * S) * k * d_model * (b_disp + b_comb) * (1 - 1 / P_EP)

    Note:
        When EP crosses NVLink domain boundaries (ep_size > hw.nvlink_domain_gpus),
        inter-node IB traffic is bottlenecked by the fraction of remote tokens leaving
        the local node: (1 - nvlink_gpus / ep_size), optionally capped by node-limited
        routing (e.g. DeepSeek-V3's M=4 nodes per token).
    """
    if ep_size <= 0:
        raise ValueError("ep_size must be positive.")
    if global_batch_tokens <= 0:
        raise ValueError("global_batch_tokens must be positive.")
    if rho_rank < 1.0:
        raise ValueError("rho_rank must be >= 1.0.")

    if not model.is_moe or ep_size == 1:
        return AllToAllStats(
            ep_size=ep_size,
            global_batch_tokens=global_batch_tokens,
            local_batch_tokens=float(global_batch_tokens),
            top_k=model.top_k,
            d_model=model.d_model,
            dispatch_bytes_per_elem=quant.activation_bytes_dispatch,
            combine_bytes_per_elem=quant.activation_bytes_combine,
            total_cluster_volume_mb=0.0,
            per_rank_traffic_mb=0.0,
            effective_interconnect_gb_s=0.0,
            fabric_regime="single_gpu",
            unoverlapped_comm_ms_per_layer=0.0,
            overlapped_comm_ms_per_layer=0.0,
            total_moe_comm_ms_per_step=0.0,
            overlapped_moe_comm_ms_per_step=0.0,
        )

    b_disp = quant.activation_bytes_dispatch
    b_comb = quant.activation_bytes_combine
    remote_frac = 1.0 - (1.0 / ep_size)

    v_a2a_bytes = (
        global_batch_tokens
        * model.top_k
        * model.d_model
        * (b_disp + b_comb)
        * remote_frac
    )
    local_tokens = global_batch_tokens / ep_size
    # Unidirectional dispatch + combine bytes moved by the hottest rank (incast skew scales with rho_rank)
    per_rank_bytes_avg = v_a2a_bytes / ep_size
    per_rank_bytes_hot = per_rank_bytes_avg * rho_rank

    if ep_size <= hw.nvlink_domain_gpus:
        fabric_regime = "intra_nvlink"
        eff_bw_gb_s = hw.nvlink_unidir_gb_s * 0.78  # Realistic all-to-all fabric efficiency
        # Two collective phases per MoE layer (dispatch + combine)
        fixed_lat_ms = (2.0 * hw.a2a_latency_intra_us) / 1000.0
        bw_time_ms = (per_rank_bytes_hot / (eff_bw_gb_s * GB_DECIMAL)) * 1000.0
        layer_comm_ms = fixed_lat_ms + bw_time_ms
    else:
        fabric_regime = "inter_node_ib"
        num_nodes = math.ceil(ep_size / hw.nvlink_domain_gpus)
        inter_node_frac = 1.0 - (1.0 / num_nodes)
        # If node-limited routing (e.g. M=4 nodes) is active, remote tokens are deduplicated
        # across intra-node experts before traversing InfiniBand (DeepEP hierarchical dispatch).
        if node_limited_nodes is not None and 1 <= node_limited_nodes < num_nodes:
            # Each token visits at most M distinct nodes instead of k independent remote nodes
            dedup_factor = min(1.0, node_limited_nodes / max(1, model.top_k))
        else:
            dedup_factor = 1.0

        eff_ib_gb_s = hw.ib_unidir_gb_s * 0.72
        eff_nv_gb_s = hw.nvlink_unidir_gb_s * 0.78
        ib_bytes = per_rank_bytes_hot * inter_node_frac * dedup_factor
        nv_bytes = per_rank_bytes_hot * (1.0 - inter_node_frac)

        fixed_lat_ms = (2.0 * hw.a2a_latency_inter_us) / 1000.0
        ib_time_ms = (ib_bytes / (eff_ib_gb_s * GB_DECIMAL)) * 1000.0
        nv_time_ms = (nv_bytes / (eff_nv_gb_s * GB_DECIMAL)) * 1000.0
        layer_comm_ms = fixed_lat_ms + max(ib_time_ms, nv_time_ms)
        eff_bw_gb_s = eff_ib_gb_s

    # DeepEP / Two-Batch Overlap (TBO) hides up to overlap_efficiency * compute_hide_budget
    hidden_ms = overlap_efficiency * compute_hide_budget_ms_per_layer
    overlapped_layer_ms = max(fixed_lat_ms * 0.35, layer_comm_ms - hidden_ms) if overlap_efficiency > 0 else layer_comm_ms

    return AllToAllStats(
        ep_size=ep_size,
        global_batch_tokens=global_batch_tokens,
        local_batch_tokens=local_tokens,
        top_k=model.top_k,
        d_model=model.d_model,
        dispatch_bytes_per_elem=b_disp,
        combine_bytes_per_elem=b_comb,
        total_cluster_volume_mb=v_a2a_bytes / 1e6,
        per_rank_traffic_mb=per_rank_bytes_avg / 1e6,
        effective_interconnect_gb_s=eff_bw_gb_s,
        fabric_regime=fabric_regime,
        unoverlapped_comm_ms_per_layer=layer_comm_ms,
        overlapped_comm_ms_per_layer=overlapped_layer_ms,
        total_moe_comm_ms_per_step=layer_comm_ms * model.num_moe_layers,
        overlapped_moe_comm_ms_per_step=overlapped_layer_ms * model.num_moe_layers,
    )


@dataclass(frozen=True)
class MoESizingWorksheet:
    """Complete MoE Sizing Worksheet extending Frameworks 4, 5 & 7."""

    scenario_name: str
    model_name: str
    quant_name: str
    hardware_name: str
    num_gpus: int
    tp_size: int
    ep_size: int
    dp_attention_size: int
    redundant_experts: int
    zipf_alpha: float
    use_eplb: bool
    use_deepep_overlap: bool
    global_batch_size: int
    context_tokens: int
    # Memory breakdown per GPU (decimal GB and binary GiB)
    replicated_weights_gb: float
    sharded_expert_weights_gb: float
    eplb_redundant_weights_gb: float
    total_weights_per_gpu_gb: float
    total_weights_per_gpu_gib: float
    a2a_scratchpad_gb: float
    kv_headroom_per_gpu_gb: float
    kv_headroom_per_gpu_gib: float
    fits_memory: bool
    max_concurrent_sequences: int
    # Runtime & straggler breakdown
    expected_active_experts_per_gpu: float
    rho_rank: float
    compute_and_hbm_ms: float
    comm_exposed_ms: float
    straggler_penalty_ms: float
    step_itl_ms: float
    comm_fraction_of_step: float
    per_user_tok_s: float
    cluster_tok_s: float
    tok_s_per_gpu: float
    # Economics
    monthly_gpu_cost_usd: float
    monthly_ops_fte_usd: float
    monthly_total_tco_usd: float
    usd_per_million_output_tokens_at_50pct_util: float


def build_sizing_worksheet(
    scenario_name: str,
    model: ModelSpec,
    quant: QuantProfile,
    hw: HardwareSpec,
    num_gpus: int,
    tp_size: int = 1,
    ep_size: int = 1,
    redundant_experts: int = 0,
    global_batch_size: int = 64,
    context_tokens: int = 4096,
    zipf_alpha: float = 0.0,
    use_eplb: bool = False,
    use_deepep_overlap: bool = False,
    ops_fte_fraction: float = 0.25,
    fte_monthly_usd: float = 2829.0,
    node_limited_nodes: Optional[int] = None,
) -> MoESizingWorksheet:
    """Compute a complete MoE or dense serving sizing worksheet."""
    if num_gpus <= 0 or tp_size <= 0 or ep_size <= 0:
        raise ValueError("GPU counts and parallelism degrees must be positive.")
    if model.is_moe and ep_size > num_gpus:
        raise ValueError("ep_size cannot exceed num_gpus.")
    if tp_size > num_gpus:
        raise ValueError("tp_size cannot exceed num_gpus.")

    # Under Wide-EP with DP-Attention (DeepSeek-V3 style), attention is Data-Parallel
    # across DP_attn = num_gpus // tp_size ranks, while routed experts are sharded across ep_size.
    dp_attn = max(1, num_gpus // tp_size)

    # 1. Per-GPU Weight Memory Breakdown
    # Routed experts are sharded across ep_size * tp_size when orthogonal, capped at num_gpus.
    expert_shard_factor = min(num_gpus, ep_size * tp_size)
    if model.is_moe:
        dense_shared_bytes = model.dense_and_shared_bytes(quant)
        per_exp_bytes = model.per_expert_bytes(quant)
        # Attention + shared experts are sharded by tp_size (replicated across DP_attn)
        replicated_w_bytes = dense_shared_bytes / tp_size
        # Logical routed experts sharded across expert_shard_factor (TP and/or EP)
        sharded_exp_bytes = (model.num_routed_experts * per_exp_bytes) / expert_shard_factor
        eplb_bytes = (
            (redundant_experts * per_exp_bytes) / expert_shard_factor
            if (use_eplb and ep_size > 1)
            else 0.0
        )
    else:
        replicated_w_bytes = model.weight_bytes(quant) / tp_size
        sharded_exp_bytes = 0.0
        eplb_bytes = 0.0

    total_w_bytes = replicated_w_bytes + sharded_exp_bytes + eplb_bytes

    # Activation & all-to-all dispatch scratchpad buffer (scales with local batch & d_model)
    local_batch = max(1.0, global_batch_size / dp_attn)
    a2a_scratch_bytes = (
        (
            2.5
            * local_batch
            * max(1, model.top_k)
            * model.d_model
            * 4.0  # FP32 combine buffer + FP8/BF16 staging
            * 8.0  # Double-buffered micro-batches & alignment
        )
        if (model.is_moe and ep_size > 1)
        else (local_batch * model.d_model * 16.0)
    )
    # Minimum realistic workspace buffer (0.4 GB for dense/single-GPU, 1.5 GB for EP comms)
    min_scratch = (1.5 if (model.is_moe and ep_size > 1) else 0.4) * GB_DECIMAL
    a2a_scratch_bytes = max(a2a_scratch_bytes, min_scratch)

    usable_bytes = hw.usable_memory_gb * GB_DECIMAL
    kv_headroom_bytes = usable_bytes - total_w_bytes - a2a_scratch_bytes
    fits = kv_headroom_bytes > 0.0

    # Max concurrent sequences across the replica (KV cache sharded across TP, independent across DP_attn)
    kv_per_seq_per_gpu = (context_tokens * model.kv_bytes_per_token_bf16) / tp_size
    if fits and kv_per_seq_per_gpu > 0:
        seqs_per_dp_group = int(kv_headroom_bytes // kv_per_seq_per_gpu)
        max_concurrent = seqs_per_dp_group * dp_attn
    else:
        max_concurrent = 0

    # 2. Imbalance & EPLB
    if model.is_moe and ep_size > 1:
        probs = zipf_inclusion_probabilities(
            model.num_routed_experts, model.top_k, zipf_alpha
        )
        if use_eplb:
            plan = build_eplb_plan(probs, ep_size=ep_size, redundant_slots=redundant_experts)
        else:
            plan = None
        imb = evaluate_deterministic_imbalance(
            num_experts=model.num_experts if hasattr(model, "num_experts") else model.num_routed_experts,
            top_k=model.top_k,
            ep_size=ep_size,
            batch_size=global_batch_size,
            zipf_alpha=zipf_alpha,
            eplb_plan=plan,
        )
        rho_rank = imb.rho_rank
    else:
        rho_rank = 1.0

    # 3. Compute + HBM Decode Step Timing (per GPU)
    if model.is_moe:
        e_active_global = expected_active_experts_uniform(
            model.num_routed_experts, model.top_k, global_batch_size
        )
        e_active_per_gpu = e_active_global / ep_size
        # Bytes read per GPU in one decode step:
        # dense/shared weights + active local routed experts (sharded across TP if TP>1) + local KV cache
        local_active_exp_bytes = (
            e_active_global * model.per_expert_bytes(quant) / expert_shard_factor
        )
        local_kv_bytes = local_batch * context_tokens * model.kv_bytes_per_token_bf16 / tp_size
        bytes_read_base = replicated_w_bytes + local_active_exp_bytes + local_kv_bytes

        # Compute per GPU: attention/shared on local_batch + routed FFN on avg tokens/rank
        dense_flops_per_gpu = (
            2.0 * local_batch * (model.dense_and_shared_params_b * 1e9) / tp_size
        )
        routed_flops_avg_per_gpu = (
            2.0
            * global_batch_size
            * ((model.active_params_b - model.dense_and_shared_params_b) * 1e9)
            / expert_shard_factor
        )
        # Straggler GPU executes rho_rank * routed_flops_avg_per_gpu
        routed_flops_hot_per_gpu = routed_flops_avg_per_gpu * rho_rank

        eff_bw = hw.effective_hbm_bw_gb_s * GB_DECIMAL
        eff_flops = hw.effective_tflops(quant, is_prefill=False) * 1e12

        t_mem_base_ms = (bytes_read_base / eff_bw) * 1000.0
        t_comp_base_ms = ((dense_flops_per_gpu + routed_flops_avg_per_gpu) / eff_flops) * 1000.0
        t_base_ms = max(t_mem_base_ms, t_comp_base_ms)

        # Straggler penalty: hot rank executes extra routed FFN work (and reads extra hot-expert activations)
        t_comp_hot_ms = ((dense_flops_per_gpu + routed_flops_hot_per_gpu) / eff_flops) * 1000.0
        # Even when memory-bound, grouped GEMM token imbalance slows the hot rank proportionally
        # to the extra routed fraction when routed experts are hot.
        t_hot_ms = max(
            t_comp_hot_ms,
            t_mem_base_ms + ((local_active_exp_bytes / eff_bw) * 1000.0) * 0.25 * (rho_rank - 1.0),
        )
        straggler_ms = max(0.0, t_hot_ms - t_base_ms)
        # Compute budget per MoE layer available for DeepEP two-batch overlap
        compute_hide_per_layer_ms = t_base_ms / max(1, model.num_moe_layers)
    else:
        e_active_per_gpu = 0.0
        local_kv_bytes = local_batch * context_tokens * model.kv_bytes_per_token_bf16 / tp_size
        bytes_read_base = replicated_w_bytes + local_kv_bytes
        flops_per_gpu = 2.0 * local_batch * (model.active_params_b * 1e9) / tp_size
        eff_bw = hw.effective_hbm_bw_gb_s * GB_DECIMAL
        eff_flops = hw.effective_tflops(quant, is_prefill=False) * 1e12
        t_mem_base_ms = (bytes_read_base / eff_bw) * 1000.0
        t_comp_base_ms = (flops_per_gpu / eff_flops) * 1000.0
        t_base_ms = max(t_mem_base_ms, t_comp_base_ms)
        straggler_ms = 0.0
        compute_hide_per_layer_ms = 0.0

    # 4. Communication Overhead (EP all-to-all OR TP all-reduce)
    if model.is_moe and ep_size > 1:
        a2a = compute_all_to_all_layer(
            model=model,
            quant=quant,
            hw=hw,
            ep_size=ep_size,
            global_batch_tokens=global_batch_size,
            rho_rank=rho_rank,
            overlap_efficiency=0.72 if use_deepep_overlap else 0.0,
            compute_hide_budget_ms_per_layer=compute_hide_per_layer_ms,
            node_limited_nodes=node_limited_nodes,
        )
        comm_exposed_ms = a2a.overlapped_moe_comm_ms_per_step
    elif tp_size > 1:
        # Standard TP all-reduce: 2 all-reduces per layer (attention + FFN), ring 2*(TP-1)/TP
        ar_bytes = (
            2.0
            * local_batch
            * model.d_model
            * 2.0  # BF16 activations
            * 2.0
            * (1.0 - 1.0 / tp_size)
        )
        eff_nv = hw.nvlink_unidir_gb_s * 0.80 * GB_DECIMAL
        fixed_ar_ms = (2.0 * 14.0) / 1000.0  # ~14 us per NVLink all-reduce
        comm_exposed_ms = model.num_layers * (fixed_ar_ms + (ar_bytes / eff_nv) * 1000.0)
    else:
        comm_exposed_ms = 0.0

    step_itl_ms = t_base_ms + straggler_ms + comm_exposed_ms
    comm_frac = comm_exposed_ms / step_itl_ms if step_itl_ms > 0 else 0.0
    per_user_tps = 1000.0 / step_itl_ms if step_itl_ms > 0 else 0.0
    cluster_tps = per_user_tps * global_batch_size
    tps_per_gpu = cluster_tps / num_gpus

    # 5. Economics (Framework 7)
    monthly_gpu = num_gpus * hw.monthly_cost_usd_per_gpu
    monthly_ops = ops_fte_fraction * fte_monthly_usd
    monthly_total = monthly_gpu + monthly_ops
    # Monthly output tokens at 50% sustained cluster utilisation (30 days = 2,592,000 s)
    monthly_tokens_at_50pct = cluster_tps * 2_592_000.0 * 0.50
    usd_per_mtok = (
        (monthly_total / (monthly_tokens_at_50pct / 1e6))
        if monthly_tokens_at_50pct > 0
        else float("inf")
    )

    return MoESizingWorksheet(
        scenario_name=scenario_name,
        model_name=model.name,
        quant_name=quant.name,
        hardware_name=hw.name,
        num_gpus=num_gpus,
        tp_size=tp_size,
        ep_size=ep_size,
        dp_attention_size=dp_attn,
        redundant_experts=redundant_experts if use_eplb else 0,
        zipf_alpha=zipf_alpha,
        use_eplb=use_eplb,
        use_deepep_overlap=use_deepep_overlap,
        global_batch_size=global_batch_size,
        context_tokens=context_tokens,
        replicated_weights_gb=replicated_w_bytes / GB_DECIMAL,
        sharded_expert_weights_gb=sharded_exp_bytes / GB_DECIMAL,
        eplb_redundant_weights_gb=eplb_bytes / GB_DECIMAL,
        total_weights_per_gpu_gb=total_w_bytes / GB_DECIMAL,
        total_weights_per_gpu_gib=total_w_bytes / GIB_BINARY,
        a2a_scratchpad_gb=a2a_scratch_bytes / GB_DECIMAL,
        kv_headroom_per_gpu_gb=kv_headroom_bytes / GB_DECIMAL,
        kv_headroom_per_gpu_gib=kv_headroom_bytes / GIB_BINARY,
        fits_memory=fits,
        max_concurrent_sequences=max_concurrent,
        expected_active_experts_per_gpu=e_active_per_gpu,
        rho_rank=rho_rank,
        compute_and_hbm_ms=t_base_ms,
        comm_exposed_ms=comm_exposed_ms,
        straggler_penalty_ms=straggler_ms,
        step_itl_ms=step_itl_ms,
        comm_fraction_of_step=comm_frac,
        per_user_tok_s=per_user_tps,
        cluster_tok_s=cluster_tps,
        tok_s_per_gpu=tps_per_gpu,
        monthly_gpu_cost_usd=monthly_gpu,
        monthly_ops_fte_usd=monthly_ops,
        monthly_total_tco_usd=monthly_total,
        usd_per_million_output_tokens_at_50pct_util=usd_per_mtok,
    )


def compare_worksheets(worksheets: List[MoESizingWorksheet]) -> Dict[str, object]:
    """Compare candidate serving topologies and identify the operational winner per criterion."""
    feasible = [w for w in worksheets if w.fits_memory]
    if not feasible:
        return {"feasible_count": 0, "verdict": "none_fit"}

    lowest_tco = min(feasible, key=lambda w: w.monthly_total_tco_usd)
    best_usd_per_mtok = min(
        feasible, key=lambda w: w.usd_per_million_output_tokens_at_50pct_util
    )
    fastest_user = max(feasible, key=lambda w: w.per_user_tok_s)
    highest_concurrency = max(feasible, key=lambda w: w.max_concurrent_sequences)

    return {
        "feasible_count": len(feasible),
        "total_candidates": len(worksheets),
        "lowest_monthly_tco": lowest_tco.scenario_name,
        "lowest_usd_per_mtok": best_usd_per_mtok.scenario_name,
        "fastest_per_user_decode": fastest_user.scenario_name,
        "highest_concurrency": highest_concurrency.scenario_name,
    }
