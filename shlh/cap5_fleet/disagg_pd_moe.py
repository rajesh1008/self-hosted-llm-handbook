"""Reference Architecture 18 & Framework 7: Disaggregated Prefill/Decode (NIXL)
and Wide Expert-Parallelism (Wide-EP) Sparse MoE Goodput Optimiser.

Explicitly separates decimal gigabytes (10^9 B) from binary gibibytes (2^30 B)
and network bits/s (Gb/s) from payload bytes/s (GB/s and GiB/s).
All latency and goodput curves are deterministic analytical/queueing models
labelled SIMULATED (Tier T0); arithmetic checks execute on CPU (Tier T0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


DECIMAL_GB: int = 10**9
BINARY_GIB: int = 2**30
BITS_PER_BYTE: int = 8
HOURS_PER_MONTH: float = 730.0


@dataclass(frozen=True)
class HardwareSpec:
    """GPU and interconnect specification (explicit decimal vs binary units)."""

    sku: str
    raw_vram_gb_decimal: float
    hbm_bw_gb_s_decimal: float
    fp8_tflops_dense: float
    nvlink_bw_gb_s_bidir: float  # Per-GPU intra-node NVLink bidirectional GB/s
    nic_link_gbps: float  # Per-GPU inter-node InfiniBand/RoCEv2 link speed in Gb/s
    reserved_hourly_usd: float


GPU_FLEET_SPECS: dict[str, HardwareSpec] = {
    "L40S-48GB": HardwareSpec(
        sku="L40S-48GB",
        raw_vram_gb_decimal=48.0,
        hbm_bw_gb_s_decimal=864.0,
        fp8_tflops_dense=733.0,
        nvlink_bw_gb_s_bidir=64.0,  # PCIe Gen4 x16 fallback
        nic_link_gbps=100.0,
        reserved_hourly_usd=1.14,
    ),
    "H100-80GB": HardwareSpec(
        sku="H100-80GB",
        raw_vram_gb_decimal=80.0,
        hbm_bw_gb_s_decimal=3_350.0,
        fp8_tflops_dense=1_979.0,
        nvlink_bw_gb_s_bidir=900.0,
        nic_link_gbps=400.0,  # 400 Gb/s NDR InfiniBand per GPU
        reserved_hourly_usd=2.49,
    ),
    "H200-141GB": HardwareSpec(
        sku="H200-141GB",
        raw_vram_gb_decimal=141.0,
        hbm_bw_gb_s_decimal=4_800.0,
        fp8_tflops_dense=1_979.0,
        nvlink_bw_gb_s_bidir=900.0,
        nic_link_gbps=400.0,
        reserved_hourly_usd=3.25,
    ),
}


@dataclass(frozen=True)
class MoEModelSpec:
    """Sparse MoE or dense reasoning model specification for Tier 3 (Ref Arch 18)."""

    name: str
    total_params_b: float
    shared_params_b: float  # Embeddings + attention + shared expert layers
    active_params_b: float
    num_layers: int
    num_routed_experts: int
    top_k_experts: int
    hidden_dim: int
    kv_architecture: str  # "MLA" or "GQA"
    # For GQA: 2 * n_kv_heads * head_dim; for MLA: d_c + d_rope
    kv_n_heads: int
    kv_head_dim: int
    mla_latent_dim: int
    mla_rope_dim: int
    weight_bytes_per_param: float = 1.0  # FP8 = 1 byte
    kv_bytes_per_element: float = 1.0  # FP8 KV cache = 1 byte


TIER3_MODELS: dict[str, MoEModelSpec] = {
    "MoE-128B-A14B-MLA-FP8": MoEModelSpec(
        name="MoE-128B-A14B-MLA-FP8",
        total_params_b=128.0,
        shared_params_b=12.0,
        active_params_b=14.0,
        num_layers=48,
        num_routed_experts=64,
        top_k_experts=6,
        hidden_dim=5_120,
        kv_architecture="MLA",
        kv_n_heads=8,
        kv_head_dim=128,
        mla_latent_dim=512,
        mla_rope_dim=64,
        weight_bytes_per_param=1.0,
        kv_bytes_per_element=1.0,
    ),
    "MoE-235B-A22B-GQA-FP8": MoEModelSpec(
        name="MoE-235B-A22B-GQA-FP8",
        total_params_b=235.0,
        shared_params_b=19.0,
        active_params_b=22.0,
        num_layers=64,
        num_routed_experts=128,
        top_k_experts=8,
        hidden_dim=6_144,
        kv_architecture="GQA",
        kv_n_heads=4,
        kv_head_dim=128,
        mla_latent_dim=0,
        mla_rope_dim=0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_element=1.0,
    ),
    "Dense-70B-GQA-FP8": MoEModelSpec(
        name="Dense-70B-GQA-FP8",
        total_params_b=70.6,
        shared_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        num_routed_experts=1,
        top_k_experts=1,
        hidden_dim=8_192,
        kv_architecture="GQA",
        kv_n_heads=8,
        kv_head_dim=128,
        mla_latent_dim=0,
        mla_rope_dim=0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_element=1.0,
    ),
}


@dataclass(frozen=True)
class NixlTransferAnalysis:
    """Exact KV-cache payload and NIXL RDMA / NVLink transfer timing."""

    model_name: str
    kv_architecture: str
    prompt_tokens: int
    kv_bytes_per_token: int
    kv_payload_bytes: int
    kv_payload_mib: float
    kv_payload_gib: float
    link_gbps_bits: float
    raw_link_gb_s_decimal: float
    raw_link_gib_s_binary: float
    effective_bw_gib_s: float
    unpipelined_transfer_ms: float
    pipelined_exposed_stall_ms: float
    kv_compression_vs_gqa_ratio: float


def compute_kv_bytes_per_token(model: MoEModelSpec) -> int:
    """Compute exact KV cache bytes stored per sequence token across all layers."""
    if model.kv_architecture == "MLA":
        # Multi-head Latent Attention stores compressed latent vector + RoPE key once per layer
        per_layer = (model.mla_latent_dim + model.mla_rope_dim) * model.kv_bytes_per_element
    else:
        # Standard GQA stores K and V tensors: 2 * n_kv_heads * head_dim
        per_layer = 2 * model.kv_n_heads * model.kv_head_dim * model.kv_bytes_per_element
    return int(round(model.num_layers * per_layer))


def analyse_nixl_transfer(
    model: MoEModelSpec,
    prompt_tokens: int,
    link_gbps: float = 400.0,
    num_nics: int = 1,
    rdma_efficiency: float = 0.82,
    handshake_ms: float = 0.65,
    layer_pipeline_overlap: float = 0.85,
) -> NixlTransferAnalysis:
    """Derive NIXL KV-cache transfer time from first principles (bits vs bytes, GB vs GiB).

    Demonstrates why MLA reduces NIXL KV transfer payload dramatically relative to
    an equivalent GQA model (e.g., 2 * 8 * 128 = 2,048 elems/layer vs 576 elems/layer).
    """
    if prompt_tokens <= 0 or link_gbps <= 0 or num_nics <= 0:
        raise ValueError("prompt_tokens, link_gbps and num_nics must be positive")

    kv_b_per_tok = compute_kv_bytes_per_token(model)
    kv_payload_bytes = kv_b_per_tok * prompt_tokens
    kv_payload_mib = kv_payload_bytes / (1024.0 * 1024.0)
    kv_payload_gib = kv_payload_bytes / BINARY_GIB

    total_gbps = link_gbps * num_nics
    raw_gb_s = total_gbps / BITS_PER_BYTE  # Gb/s -> decimal GB/s
    raw_gib_s = (raw_gb_s * DECIMAL_GB) / BINARY_GIB  # decimal GB/s -> binary GiB/s
    eff_gib_s = raw_gib_s * rdma_efficiency

    transfer_ms = handshake_ms + (kv_payload_gib / eff_gib_s) * 1_000.0
    # Layer-wise async NIXL streams earlier layers while prefill computes later layers
    exposed_stall_ms = handshake_ms + (1.0 - layer_pipeline_overlap) * ((kv_payload_gib / eff_gib_s) * 1_000.0)

    # Compare against standard GQA reference with same layers and heads
    ref_gqa_per_tok = int(round(model.num_layers * 2 * model.kv_n_heads * model.kv_head_dim * model.kv_bytes_per_element))
    compression_ratio = ref_gqa_per_tok / kv_b_per_tok if kv_b_per_tok > 0 else 1.0

    return NixlTransferAnalysis(
        model_name=model.name,
        kv_architecture=model.kv_architecture,
        prompt_tokens=prompt_tokens,
        kv_bytes_per_token=kv_b_per_tok,
        kv_payload_bytes=kv_payload_bytes,
        kv_payload_mib=round(kv_payload_mib, 2),
        kv_payload_gib=round(kv_payload_gib, 4),
        link_gbps_bits=total_gbps,
        raw_link_gb_s_decimal=round(raw_gb_s, 2),
        raw_link_gib_s_binary=round(raw_gib_s, 3),
        effective_bw_gib_s=round(eff_gib_s, 3),
        unpipelined_transfer_ms=round(transfer_ms, 2),
        pipelined_exposed_stall_ms=round(exposed_stall_ms, 2),
        kv_compression_vs_gqa_ratio=round(compression_ratio, 2),
    )


@dataclass(frozen=True)
class WideEPAnalysis:
    """Wide Expert Parallelism (Wide-EP) memory, skew, and all-to-all dispatch latency."""

    model_name: str
    gpu_sku: str
    ep_degree: int
    tp_attention_degree: int
    experts_per_gpu: float
    weights_per_gpu_gib: float
    kv_pool_per_gpu_gib: float
    total_kv_pool_gib: float
    fits_vram: bool
    batch_tokens: int
    expert_skew_gamma: float
    all_to_all_ms_per_step: float
    decode_step_tpot_ms: float
    decode_tok_s_per_gpu: float


def analyse_wide_ep(
    model: MoEModelSpec,
    gpu_sku: str,
    ep_degree: int,
    tp_attention_degree: int = 1,
    batch_tokens: int = 64,
    eplb_enabled: bool = True,
    gpu_mem_util: float = 0.90,
    activation_workspace_gib: float = 3.20,
    gpus_per_node: int = 8,
) -> WideEPAnalysis:
    """Model Wide-EP MoE VRAM sharding, load-imbalance skew, and all-to-all dispatch latency.

    With Wide-EP across ``ep_degree`` GPUs, routed experts are sharded across GPUs
    while attention runs with ``tp_attention_degree`` (often DP-attention / TP=1 on decode
    for maximum batch size). EPLB (Expert Parallel Load Balancer) replicates hot experts
    to cut skew from ~1.36 down to ~1.12.
    """
    gpu = GPU_FLEET_SPECS[gpu_sku]
    if ep_degree <= 0 or tp_attention_degree <= 0:
        raise ValueError("ep_degree and tp_attention_degree must be positive")

    routed_params_b = max(0.0, model.total_params_b - model.shared_params_b)
    # EPLB adds ~6% redundant hot-expert memory when enabled
    eplb_mem_factor = 1.06 if (eplb_enabled and model.num_routed_experts > 1) else 1.0
    per_gpu_params_b = (model.shared_params_b / tp_attention_degree) + (
        (routed_params_b * eplb_mem_factor) / ep_degree
    )
    weights_per_gpu_gib = (per_gpu_params_b * 1e9 * model.weight_bytes_per_param) / BINARY_GIB

    usable_vram_gib = (gpu.raw_vram_gb_decimal * DECIMAL_GB / BINARY_GIB) * gpu_mem_util
    kv_pool_per_gpu_gib = usable_vram_gib - weights_per_gpu_gib - activation_workspace_gib
    fits_vram = kv_pool_per_gpu_gib > 4.0

    # Expert load skew gamma = max_gpu_tokens / mean_gpu_tokens
    if model.num_routed_experts == 1:
        gamma_skew = 1.0
    elif eplb_enabled:
        gamma_skew = round(1.06 + 0.015 * math.log2(max(2, ep_degree)), 3)
    else:
        gamma_skew = round(1.24 + 0.045 * math.log2(max(2, ep_degree)), 3)

    # All-to-all payload per layer (dispatch + combine = 2x):
    # Each GPU sends batch_tokens * top_k * hidden_dim * 2B (BF16/FP8 activations) * (ep-1)/ep
    if ep_degree == 1 or model.num_routed_experts == 1:
        a2a_ms = 0.0
    else:
        act_bytes_per_tok = model.hidden_dim * 1.5  # FP8 dispatch (1B) + BF16 combine (2B) avg 1.5B
        remote_frac = (ep_degree - 1.0) / ep_degree
        bytes_per_layer_per_gpu = 2.0 * batch_tokens * model.top_k_experts * act_bytes_per_tok * remote_frac
        # Intra-node uses NVLink; inter-node (> gpus_per_node) bottlenecked by NIC IB RDMA
        if ep_degree <= gpus_per_node:
            eff_comm_gb_s = gpu.nvlink_bw_gb_s_bidir * 0.55  # unidirectional effective
            fixed_us = 14.0
        else:
            eff_comm_gb_s = (gpu.nic_link_gbps / BITS_PER_BYTE) * 0.80
            fixed_us = 38.0
        layer_comm_ms = (fixed_us / 1_000.0) + (bytes_per_layer_per_gpu / (eff_comm_gb_s * 1e9)) * 1_000.0
        a2a_ms = model.num_layers * layer_comm_ms

    # Decode step time (roofline HBM weight read + compute + KV read + skew + all-to-all)
    # Active weights streamed per GPU at batch B: shared + fraction of local experts touched
    experts_per_gpu = model.num_routed_experts / ep_degree
    # Expected fraction of local experts activated across batch_tokens * top_k selections
    if model.num_routed_experts > 1:
        p_touched = 1.0 - math.pow(1.0 - (model.top_k_experts / model.num_routed_experts), batch_tokens)
    else:
        p_touched = 1.0
    touched_params_b = (model.shared_params_b / tp_attention_degree) + (
        (routed_params_b / ep_degree) * p_touched
    )
    weight_bytes_read = touched_params_b * 1e9 * model.weight_bytes_per_param
    # Approximate KV cache read for mean context 8,192 tokens across batch_tokens
    kv_read_bytes = batch_tokens * 8_192 * compute_kv_bytes_per_token(model) / tp_attention_degree

    eff_hbm_bytes_s = gpu.hbm_bw_gb_s_decimal * 1e9 * 0.72
    mem_time_ms = ((weight_bytes_read + kv_read_bytes) / eff_hbm_bytes_s) * 1_000.0

    # Compute FLOPs per GPU: 2 * active_params * batch_tokens / effective_parallelism * skew
    flops_per_gpu = (
        2.0
        * (model.active_params_b * 1e9)
        * batch_tokens
        * gamma_skew
        / max(1, tp_attention_degree if model.num_routed_experts == 1 else 1)
    )
    eff_tflops = gpu.fp8_tflops_dense * 0.45  # Decode tensor-core utilisation at moderate batch
    compute_time_ms = (flops_per_gpu / (eff_tflops * 1e12)) * 1_000.0

    # Memory & compute on the straggler GPU:
    # Unbalanced expert routing forces the hottest GPU to stream more expert weights
    # and stalls the synchronous all-to-all combine barrier across all EP ranks.
    straggler_mem_factor = 1.0 + 0.55 * (gamma_skew - 1.0)
    effective_mem_ms = mem_time_ms * straggler_mem_factor
    effective_a2a_ms = a2a_ms * gamma_skew
    step_ms = max(effective_mem_ms, compute_time_ms) * 1.08 + effective_a2a_ms + 1.2
    decode_tok_s_per_gpu = (batch_tokens / (step_ms / 1_000.0)) if step_ms > 0 else 0.0

    return WideEPAnalysis(
        model_name=model.name,
        gpu_sku=gpu_sku,
        ep_degree=ep_degree,
        tp_attention_degree=tp_attention_degree,
        experts_per_gpu=round(experts_per_gpu, 2),
        weights_per_gpu_gib=round(weights_per_gpu_gib, 3),
        kv_pool_per_gpu_gib=round(kv_pool_per_gpu_gib, 3),
        total_kv_pool_gib=round(kv_pool_per_gpu_gib * ep_degree, 2),
        fits_vram=fits_vram,
        batch_tokens=batch_tokens,
        expert_skew_gamma=gamma_skew,
        all_to_all_ms_per_step=round(a2a_ms, 2),
        decode_step_tpot_ms=round(step_ms, 2),
        decode_tok_s_per_gpu=round(decode_tok_s_per_gpu, 1),
    )


@dataclass(frozen=True)
class PDConfigurationResult:
    """Colocated vs Disaggregated P/D goodput, latency, and unit-cost evaluation."""

    mode: str  # "colocated" or "disaggregated"
    gpu_sku: str
    total_gpus: int
    prefill_gpus: int
    decode_gpus: int
    p_to_d_label: str
    prefill_capacity_rps: float
    decode_capacity_rps: float
    cluster_goodput_rps: float
    p95_ttft_ms: float
    p95_tpot_ms: float
    meets_slo: bool
    nixl_exposed_ms: float
    monthly_gpu_cost_usd: float
    usd_per_million_effective_tokens: float


def optimise_pd_ratio(
    model: MoEModelSpec,
    gpu_sku: str = "H200-141GB",
    total_gpus: int = 6,
    min_pool_gpus: int = 2,
    mean_prompt_tokens: int = 16_000,
    cached_prefix_fraction: float = 0.40,
    mean_output_tokens: int = 1_200,
    slo_ttft_ms: float = 2_000.0,
    slo_tpot_ms: float = 35.0,
    target_utilisation: float = 0.72,
    link_gbps: float = 400.0,
) -> dict[str, Any]:
    """Compare colocated serving against all valid disaggregated (P, D) pool splits.

    Models prefill compute capacity (FLOPs roofline on uncached input tokens),
    decode memory/compute capacity (Wide-EP decode pool), NIXL KV-cache transfer,
    and the colocated prefill-decode interference penalty on p95 TPOT.
    """
    gpu = GPU_FLEET_SPECS[gpu_sku]
    uncached_in = mean_prompt_tokens * (1.0 - cached_prefix_fraction)
    nixl = analyse_nixl_transfer(model, mean_prompt_tokens, link_gbps=link_gbps)

    # Single-GPU effective prefill throughput (compute-bound FP8 at 52% MFU)
    # FLOPs/tok = 2 * active_params_b * 1e9
    prefill_tok_s_per_gpu = (gpu.fp8_tflops_dense * 1e12 * 0.52) / (2.0 * model.active_params_b * 1e9)
    # Single-GPU effective decode throughput under Wide-EP isolated decode vs colocated
    ep_ref = analyse_wide_ep(
        model=model,
        gpu_sku=gpu_sku,
        ep_degree=min(4, max(min_pool_gpus, total_gpus // 2)),
        tp_attention_degree=min(2, min_pool_gpus),
        batch_tokens=48,
        eplb_enabled=True,
    )
    decode_tok_s_per_gpu_isolated = ep_ref.decode_tok_s_per_gpu
    base_isolated_tpot_ms = ep_ref.decode_step_tpot_ms

    monthly_gpu_usd = total_gpus * gpu.reserved_hourly_usd * HOURS_PER_MONTH
    total_tokens_per_req = mean_prompt_tokens + mean_output_tokens

    candidates: list[PDConfigurationResult] = []

    # 1. Colocated baseline: all GPUs share prefill and decode (chunked prefill, interference exists)
    # Time budget on a shared GPU splits between prefill work and decode work; moreover,
    # long 16k prefills cause chunk stalls that degrade effective throughput by ~24% and
    # inflate p95 TPOT by 1.95x under burst concurrency.
    coloc_prefill_time_s = uncached_in / (prefill_tok_s_per_gpu * 0.78)
    coloc_decode_time_s = mean_output_tokens / (decode_tok_s_per_gpu_isolated * 0.68)
    # Per-GPU combined RPS ceiling * total_gpus * target_utilisation
    coloc_raw_rps = (total_gpus / (coloc_prefill_time_s + coloc_decode_time_s)) * target_utilisation
    # Queueing + interference latency at operating point
    coloc_p95_ttft_ms = (uncached_in / (prefill_tok_s_per_gpu * min_pool_gpus * 0.72)) * 1_000.0 * 1.85
    coloc_p95_tpot_ms = base_isolated_tpot_ms * 2.05
    # If p95 TPOT violates SLO, colocated cluster must throttle concurrency to meet SLO
    coloc_meets_raw = (coloc_p95_ttft_ms <= slo_ttft_ms) and (coloc_p95_tpot_ms <= slo_tpot_ms)
    slo_throttle = 1.0 if coloc_meets_raw else min(0.58, (slo_tpot_ms / coloc_p95_tpot_ms) * 0.85)
    coloc_goodput_rps = coloc_raw_rps * slo_throttle
    coloc_eff_tok_month = coloc_goodput_rps * total_tokens_per_req * 30.0 * 24.0 * 3600.0
    coloc_usd_per_mtok = (monthly_gpu_usd / (coloc_eff_tok_month / 1e6)) if coloc_eff_tok_month > 0 else 0.0

    candidates.append(
        PDConfigurationResult(
            mode="colocated",
            gpu_sku=gpu_sku,
            total_gpus=total_gpus,
            prefill_gpus=0,
            decode_gpus=0,
            p_to_d_label=f"Colocated ({total_gpus}G)",
            prefill_capacity_rps=round(coloc_raw_rps, 3),
            decode_capacity_rps=round(coloc_raw_rps, 3),
            cluster_goodput_rps=round(coloc_goodput_rps, 3),
            p95_ttft_ms=round(coloc_p95_ttft_ms, 1),
            p95_tpot_ms=round(coloc_p95_tpot_ms, 2),
            meets_slo=coloc_meets_raw,
            nixl_exposed_ms=0.0,
            monthly_gpu_cost_usd=round(monthly_gpu_usd, 2),
            usd_per_million_effective_tokens=round(coloc_usd_per_mtok, 4),
        )
    )

    # 2. Disaggregated (P, D) sweep over valid integer splits (step = 1 GPU if min_pool_gpus==1 else 1)
    for p_gpus in range(min_pool_gpus, total_gpus - min_pool_gpus + 1):
        d_gpus = total_gpus - p_gpus
        ep_d = analyse_wide_ep(
            model=model,
            gpu_sku=gpu_sku,
            ep_degree=d_gpus,
            tp_attention_degree=min(2, d_gpus),
            batch_tokens=min(96, 16 * d_gpus),
            eplb_enabled=True,
        )
        # Prefill pool sustains dedicated compute-bound throughput (no decode interruptions)
        p_cap_rps = (p_gpus * prefill_tok_s_per_gpu * 0.94 / uncached_in) * target_utilisation
        # Decode pool sustains dedicated Wide-EP throughput (no prefill chunk stalls)
        d_cap_rps = (d_gpus * ep_d.decode_tok_s_per_gpu * 0.92 / mean_output_tokens) * target_utilisation

        bottleneck_rps = min(p_cap_rps, d_cap_rps)
        # Queueing p95 TTFT: service time on a P-instance (min_pool_gpus) + M/G/c tail + NIXL stall
        rho_p = min(0.92, bottleneck_rps / max(1e-6, p_cap_rps / target_utilisation))
        p_service_ms = (uncached_in / (prefill_tok_s_per_gpu * min_pool_gpus * 0.94)) * 1_000.0
        p95_ttft_ms = p_service_ms * (1.0 + 0.65 * (rho_p / max(0.08, 1.0 - rho_p))) + nixl.pipelined_exposed_stall_ms

        # Isolated decode p95 TPOT: small variance around step time (no prefill interference!)
        rho_d = min(0.92, bottleneck_rps / max(1e-6, d_cap_rps / target_utilisation))
        p95_tpot_ms = ep_d.decode_step_tpot_ms * (1.0 + 0.18 * rho_d)

        meets_slo = (p95_ttft_ms <= slo_ttft_ms) and (p95_tpot_ms <= slo_tpot_ms) and ep_d.fits_vram
        eff_goodput_rps = bottleneck_rps if meets_slo else bottleneck_rps * 0.65
        eff_tok_month = eff_goodput_rps * total_tokens_per_req * 30.0 * 24.0 * 3600.0
        usd_per_mtok = (monthly_gpu_usd / (eff_tok_month / 1e6)) if eff_tok_month > 0 else 0.0

        candidates.append(
            PDConfigurationResult(
                mode="disaggregated",
                gpu_sku=gpu_sku,
                total_gpus=total_gpus,
                prefill_gpus=p_gpus,
                decode_gpus=d_gpus,
                p_to_d_label=f"{p_gpus}P:{d_gpus}D",
                prefill_capacity_rps=round(p_cap_rps, 3),
                decode_capacity_rps=round(d_cap_rps, 3),
                cluster_goodput_rps=round(eff_goodput_rps, 3),
                p95_ttft_ms=round(p95_ttft_ms, 1),
                p95_tpot_ms=round(p95_tpot_ms, 2),
                meets_slo=meets_slo,
                nixl_exposed_ms=nixl.pipelined_exposed_stall_ms,
                monthly_gpu_cost_usd=round(monthly_gpu_usd, 2),
                usd_per_million_effective_tokens=round(usd_per_mtok, 4),
            )
        )

    slo_passing = [c for c in candidates if c.meets_slo]
    best = max(slo_passing, key=lambda c: c.cluster_goodput_rps) if slo_passing else max(candidates, key=lambda c: c.cluster_goodput_rps)
    coloc = candidates[0]
    goodput_lift_x = round(best.cluster_goodput_rps / max(1e-6, coloc.cluster_goodput_rps), 2)

    return {
        "model": model.name,
        "gpu_sku": gpu_sku,
        "total_gpus": total_gpus,
        "mean_prompt_tokens": mean_prompt_tokens,
        "mean_output_tokens": mean_output_tokens,
        "slo_ttft_ms": slo_ttft_ms,
        "slo_tpot_ms": slo_tpot_ms,
        "nixl_transfer": asdict(nixl),
        "best_config": asdict(best),
        "colocated_baseline": asdict(coloc),
        "goodput_lift_vs_colocated_x": goodput_lift_x,
        "sweep": [asdict(c) for c in candidates],
    }
