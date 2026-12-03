"""Quantitative Confidential Computing (CC) overhead simulator for LLM inference.

Models the physical bottlenecks of GPU Confidential Computing (Intel TDX / AMD SEV-SNP
paired with NVIDIA H100 SXM5 and Blackwell B200 SXM6):
  1. PCIe Gen5 x16 encrypted bounce-buffer copy + AES-256-GCM encrypt/decrypt penalty
     on host-to-device (H2D) and device-to-host (D2H) transfers (prompts, vision patches,
     LoRA adapter hot-swaps, KV-cache offload, and weight cold-loads).
  2. HBM-bound decode compute vs PCIe-bound prefill/offload regimes — demonstrating
     quantitatively why single-GPU decode-heavy workloads pay a modest (~2-6%) CC tax
     while long-prefill, vision-heavy, dynamic-adapter, or KV-offload workloads pay
     a markedly higher penalty.
  3. Multi-GPU Tensor Parallelism (TP=1, 2, 4, 8) collective AllReduce scaling across:
     - H100 without NVSwitch Protected PCIe (forced PCIe encrypted bounce fallback)
     - H100 HGX with Protected PCIe / NVSwitch CC
     - Blackwell B200 with native hardware-encrypted NVLink 5 CC.
  4. Capacity & TCO impact (effective GPUs required, USD per million tokens).

All figures produced by this module are analytical Tier T0 SIMULATED planning models
grounded in published architectural specifications; they are not live GPU benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

DECIMAL_GB = 1_000_000_000
BINARY_GIB = 1_073_741_824


@dataclass(frozen=True)
class GPUCCProfile:
    """Hardware architectural profile for non-CC and CC execution modes."""

    name: str
    hbm_capacity_gb: float  # decimal GB as advertised (e.g. 80, 192)
    hbm_bw_gb_s: float  # sustained achievable HBM bandwidth (decimal GB/s)
    compute_tflops_fp8: float  # sustained achievable FP8 Tensor TFLOPS (50% datasheet planning factor)
    pcie_plain_gb_s: float  # achievable unidirectional PCIe Gen5 x16 DMA (decimal GB/s)
    pcie_cc_bounce_gb_s: float  # achievable unidirectional PCIe under SWIOTLB + AES-GCM bounce (decimal GB/s)
    pcie_cc_fixed_us: float  # per-transfer bounce-buffer + AES-GCM setup latency (microseconds)
    nvlink_plain_unidir_gb_s: float  # per-GPU unidirectional NVLink bandwidth (decimal GB/s)
    nvlink_cc_unidir_gb_s: float  # per-GPU unidirectional NVLink bandwidth under CC (decimal GB/s)
    nvlink_cc_latency_overhead_us: float  # per-collective crypto framing overhead (microseconds)
    cvm_kernel_launch_overhead_pct: float  # host-to-GPU command-queue / launch overhead (%)
    spdm_boot_attestation_s: float  # one-time node boot + SPDM + KMS attestation handshake (seconds)
    hourly_rate_plain_usd: float  # planning GPU-hour rate without CC (USD)
    hourly_rate_cc_usd: float  # planning GPU-hour rate with CVM+GPU CC (USD)


GPU_PROFILES: Dict[str, GPUCCProfile] = {
    "H100_SXM5_NO_PPCIE": GPUCCProfile(
        name="H100_SXM5_NO_PPCIE",
        hbm_capacity_gb=80.0,
        hbm_bw_gb_s=2_680.0,  # ~80% of 3,350 GB/s datasheet HBM3
        compute_tflops_fp8=990.0,  # 50% of 1,979 TFLOPS dense FP8 planning factor
        pcie_plain_gb_s=52.0,
        pcie_cc_bounce_gb_s=19.5,  # SWIOTLB bounce + CPU/GPU AES-GCM serialisation
        pcie_cc_fixed_us=85.0,
        nvlink_plain_unidir_gb_s=450.0,  # NVLink 4 900 GB/s bidir = 450 GB/s unidir
        nvlink_cc_unidir_gb_s=19.5,  # WITHOUT PPCIe, multi-GPU CC falls back to encrypted host PCIe!
        nvlink_cc_latency_overhead_us=110.0,
        cvm_kernel_launch_overhead_pct=2.2,
        spdm_boot_attestation_s=6.8,
        hourly_rate_plain_usd=3.50,
        hourly_rate_cc_usd=4.05,
    ),
    "H100_SXM5_PPCIE": GPUCCProfile(
        name="H100_SXM5_PPCIE",
        hbm_capacity_gb=80.0,
        hbm_bw_gb_s=2_680.0,
        compute_tflops_fp8=990.0,
        pcie_plain_gb_s=52.0,
        pcie_cc_bounce_gb_s=19.5,
        pcie_cc_fixed_us=85.0,
        nvlink_plain_unidir_gb_s=450.0,
        nvlink_cc_unidir_gb_s=310.0,  # Protected PCIe / NVSwitch CC with bounce-encrypted fabric
        nvlink_cc_latency_overhead_us=14.0,
        cvm_kernel_launch_overhead_pct=2.2,
        spdm_boot_attestation_s=8.4,
        hourly_rate_plain_usd=3.50,
        hourly_rate_cc_usd=4.15,
    ),
    "B200_SXM6_NVLINK_CC": GPUCCProfile(
        name="B200_SXM6_NVLINK_CC",
        hbm_capacity_gb=192.0,
        hbm_bw_gb_s=6_400.0,  # ~80% of 8,000 GB/s datasheet HBM3e
        compute_tflops_fp8=2_250.0,  # 50% of 4,500 TFLOPS dense FP8 planning factor
        pcie_plain_gb_s=54.0,
        pcie_cc_bounce_gb_s=38.0,  # Blackwell TEE-I/O + inline hardware PCIe DMA crypto
        pcie_cc_fixed_us=32.0,
        nvlink_plain_unidir_gb_s=900.0,  # NVLink 5 1,800 GB/s bidir = 900 GB/s unidir
        nvlink_cc_unidir_gb_s=835.0,  # Hardware inline AES-GCM on NVLink 5 (~7.2% BW tax)
        nvlink_cc_latency_overhead_us=0.65,  # Hardware-pipelined PHY/link-layer AES-GCM framing
        cvm_kernel_launch_overhead_pct=1.4,
        spdm_boot_attestation_s=5.9,
        hourly_rate_plain_usd=6.20,
        hourly_rate_cc_usd=6.85,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Transformer model dimensions for roofline + collective arithmetic."""

    name: str
    active_params_b: float  # active parameters per token in billions
    total_weights_gb: float  # resident weights in decimal GB (e.g., FP8 or MXFP4)
    num_layers: int
    hidden_dim: int
    kv_bytes_per_token: int  # total KV cache bytes per token across all layers


MODELS: Dict[str, ModelSpec] = {
    "gemma4_31b_fp8": ModelSpec(
        name="Gemma 4 31B (FP8)",
        active_params_b=30.7,
        total_weights_gb=30.7,
        num_layers=60,
        hidden_dim=5376,
        kv_bytes_per_token=61_440,  # planning composite figure across global + sliding layers
    ),
    "gpt_oss_120b_mxfp4": ModelSpec(
        name="gpt-oss-120b (MXFP4)",
        active_params_b=14.0,  # MoE active parameters planning assumption
        total_weights_gb=69.6,
        num_layers=64,
        hidden_dim=6144,
        kv_bytes_per_token=37_020,  # ~1.213 GB at 32,768 tokens (matches Ch8 Aldermoor sizing)
    ),
}


@dataclass(frozen=True)
class WorkloadScenario:
    """Inference workload request shape and PCIe I/O profile."""

    name: str
    prompt_tokens: int
    output_tokens: int
    batch_size: int
    extra_pcie_h2d_mb: float  # e.g., vision image tensors, dynamic LoRA adapter load, or offloaded KV fetch
    kv_offload_fraction: float = 0.0  # fraction of prompt KV cache fetched/evicted over PCIe per request
    transfers_per_prefill: int = 4  # discrete H2D DMA submissions during prefill setup


@dataclass(frozen=True)
class CCOverheadResult:
    """Decomposed non-CC vs CC latency, throughput, and TCO comparison."""

    gpu_profile: str
    model_name: str
    workload_name: str
    tp_degree: int
    cold_load_plain_s: float
    cold_load_cc_s: float
    cold_load_overhead_pct: float
    ttft_plain_ms: float
    ttft_cc_ms: float
    ttft_overhead_pct: float
    tpot_plain_ms: float
    tpot_cc_ms: float
    tpot_overhead_pct: float
    e2e_plain_ms: float
    e2e_cc_ms: float
    e2e_overhead_pct: float
    decode_tok_s_plain: float
    decode_tok_s_cc: float
    throughput_penalty_pct: float
    usd_per_mtok_plain: float
    usd_per_mtok_cc: float
    tco_uplift_pct: float
    pcie_bounce_share_of_overhead_pct: float
    collective_share_of_overhead_pct: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "gpu_profile": self.gpu_profile,
            "model_name": self.model_name,
            "workload_name": self.workload_name,
            "tp_degree": self.tp_degree,
            "cold_load_plain_s": self.cold_load_plain_s,
            "cold_load_cc_s": self.cold_load_cc_s,
            "cold_load_overhead_pct": self.cold_load_overhead_pct,
            "ttft_plain_ms": self.ttft_plain_ms,
            "ttft_cc_ms": self.ttft_cc_ms,
            "ttft_overhead_pct": self.ttft_overhead_pct,
            "tpot_plain_ms": self.tpot_plain_ms,
            "tpot_cc_ms": self.tpot_cc_ms,
            "tpot_overhead_pct": self.tpot_overhead_pct,
            "e2e_plain_ms": self.e2e_plain_ms,
            "e2e_cc_ms": self.e2e_cc_ms,
            "e2e_overhead_pct": self.e2e_overhead_pct,
            "decode_tok_s_plain": self.decode_tok_s_plain,
            "decode_tok_s_cc": self.decode_tok_s_cc,
            "throughput_penalty_pct": self.throughput_penalty_pct,
            "usd_per_mtok_plain": self.usd_per_mtok_plain,
            "usd_per_mtok_cc": self.usd_per_mtok_cc,
            "tco_uplift_pct": self.tco_uplift_pct,
            "pcie_bounce_share_of_overhead_pct": self.pcie_bounce_share_of_overhead_pct,
            "collective_share_of_overhead_pct": self.collective_share_of_overhead_pct,
        }


def _allreduce_ring_time_ms(
    tp_degree: int,
    num_layers: int,
    tokens_in_step: int,
    hidden_dim: int,
    link_unidir_gb_s: float,
    per_collective_fixed_us: float,
    elem_bytes: int = 2,
    collectives_per_layer: int = 2,
) -> float:
    """Ring-AllReduce communication time across tp_degree GPUs in milliseconds.

    Each transformer layer performs two AllReduces (attention output projection + MLP down
    projection). Ring-AllReduce moves 2 * (TP - 1) / TP * message_bytes over each GPU's
    unidirectional link.
    """
    if tp_degree <= 1:
        return 0.0
    message_bytes = tokens_in_step * hidden_dim * elem_bytes
    total_collectives = num_layers * collectives_per_layer
    ring_factor = 2.0 * (tp_degree - 1) / tp_degree
    bytes_per_collective = ring_factor * message_bytes
    bw_ms = (bytes_per_collective / (link_unidir_gb_s * DECIMAL_GB)) * 1_000.0
    fixed_ms = per_collective_fixed_us / 1_000.0
    return total_collectives * (bw_ms + fixed_ms)


def simulate_cc_overhead(
    gpu_key: str,
    model_key: str,
    workload: WorkloadScenario,
    tp_degree: int = 1,
) -> CCOverheadResult:
    """Simulate non-CC vs CC latency, throughput, and TCO for a given GPU, model, and workload."""
    if gpu_key not in GPU_PROFILES:
        raise ValueError(f"Unknown GPU profile: {gpu_key}")
    if model_key not in MODELS:
        raise ValueError(f"Unknown model spec: {model_key}")
    if tp_degree not in (1, 2, 4, 8):
        raise ValueError("tp_degree must be one of 1, 2, 4, 8")
    if workload.prompt_tokens <= 0 or workload.output_tokens <= 0 or workload.batch_size <= 0:
        raise ValueError("prompt_tokens, output_tokens, and batch_size must be positive")
    if not 0.0 <= workload.kv_offload_fraction <= 1.0:
        raise ValueError("kv_offload_fraction must lie in [0, 1]")

    gpu = GPU_PROFILES[gpu_key]
    model = MODELS[model_key]

    # 1. Cold weight loading per GPU shard (decimal GB over PCIe Gen5)
    shard_gb = model.total_weights_gb / tp_degree
    cold_plain_s = shard_gb / gpu.pcie_plain_gb_s
    # Under CC, weights pass through encrypted PCIe bounce buffers + SPDM boot attestation
    cold_cc_s = (shard_gb / gpu.pcie_cc_bounce_gb_s) + gpu.spdm_boot_attestation_s
    cold_overhead_pct = ((cold_cc_s - cold_plain_s) / cold_plain_s) * 100.0

    # 2. PCIe H2D traffic during prefill (token IDs + extra payloads like vision/LoRA + offloaded KV)
    # Prompt token IDs + metadata: ~8 bytes/token; KV offload moves prompt_tokens * kv_bytes_per_token / tp_degree
    prompt_meta_bytes = workload.batch_size * workload.prompt_tokens * 8
    extra_h2d_bytes = workload.extra_pcie_h2d_mb * 1_000_000.0  # decimal MB
    kv_offload_bytes = (
        workload.kv_offload_fraction
        * workload.batch_size
        * workload.prompt_tokens
        * model.kv_bytes_per_token
        / tp_degree
    )
    total_prefill_h2d_bytes = prompt_meta_bytes + extra_h2d_bytes + kv_offload_bytes

    pcie_prefill_plain_ms = (total_prefill_h2d_bytes / (gpu.pcie_plain_gb_s * DECIMAL_GB)) * 1_000.0
    pcie_prefill_cc_ms = (
        (total_prefill_h2d_bytes / (gpu.pcie_cc_bounce_gb_s * DECIMAL_GB)) * 1_000.0
        + (workload.transfers_per_prefill * gpu.pcie_cc_fixed_us) / 1_000.0
    )

    # 3. Prefill compute: offloaded KV prefix blocks skip re-prefill; only uncached suffix is computed
    uncached_prompt_tokens = max(1.0, workload.prompt_tokens * (1.0 - workload.kv_offload_fraction))
    prefill_flops = 2.0 * (model.active_params_b * 1e9) * (workload.batch_size * uncached_prompt_tokens)
    prefill_compute_plain_ms = (prefill_flops / (tp_degree * gpu.compute_tflops_fp8 * 1e12)) * 1_000.0
    prefill_compute_cc_ms = prefill_compute_plain_ms * (1.0 + gpu.cvm_kernel_launch_overhead_pct / 100.0)

    # 4. Prefill TP collective AllReduce (only over computed uncached suffix tokens)
    prefill_comm_plain_ms = _allreduce_ring_time_ms(
        tp_degree=tp_degree,
        num_layers=model.num_layers,
        tokens_in_step=int(round(workload.batch_size * uncached_prompt_tokens)),
        hidden_dim=model.hidden_dim,
        link_unidir_gb_s=gpu.nvlink_plain_unidir_gb_s,
        per_collective_fixed_us=4.0,
    )
    prefill_comm_cc_ms = _allreduce_ring_time_ms(
        tp_degree=tp_degree,
        num_layers=model.num_layers,
        tokens_in_step=int(round(workload.batch_size * uncached_prompt_tokens)),
        hidden_dim=model.hidden_dim,
        link_unidir_gb_s=gpu.nvlink_cc_unidir_gb_s,
        per_collective_fixed_us=4.0 + gpu.nvlink_cc_latency_overhead_us,
    )

    ttft_plain_ms = pcie_prefill_plain_ms + prefill_compute_plain_ms + prefill_comm_plain_ms
    ttft_cc_ms = pcie_prefill_cc_ms + prefill_compute_cc_ms + prefill_comm_cc_ms
    ttft_overhead_pct = ((ttft_cc_ms - ttft_plain_ms) / ttft_plain_ms) * 100.0

    # 5. Decode per output token (HBM-bandwidth bound: active weights/TP + KV cache/TP)
    avg_ctx = workload.prompt_tokens + 0.5 * workload.output_tokens
    active_weight_bytes_per_gpu = (model.total_weights_gb * DECIMAL_GB) / tp_degree
    # For MoE (active_params_b < total), approximate active weight traffic scaled by active/total ratio (floor 0.35 for batching)
    weight_active_ratio = min(1.0, max(0.35, (model.active_params_b * 1.0) / max(model.active_params_b, model.total_weights_gb)))
    if model.total_weights_gb > 50.0 and model.active_params_b < 20.0:
        # MoE active expert subset read per decode step increases with batch size
        weight_active_ratio = min(1.0, 0.25 + 0.06 * workload.batch_size)
    else:
        weight_active_ratio = 1.0

    kv_bytes_per_gpu = (workload.batch_size * avg_ctx * model.kv_bytes_per_token) / tp_degree
    hbm_bytes_step = active_weight_bytes_per_gpu * weight_active_ratio + kv_bytes_per_gpu

    hbm_step_plain_ms = (hbm_bytes_step / (gpu.hbm_bw_gb_s * DECIMAL_GB)) * 1_000.0
    hbm_step_cc_ms = hbm_step_plain_ms * (1.0 + gpu.cvm_kernel_launch_overhead_pct / 100.0)

    # Per-token D2H return (batch_size * 4 bytes token IDs) + bounce setup
    d2h_bytes_step = workload.batch_size * 64  # token ID + small logprob struct
    d2h_plain_ms = (d2h_bytes_step / (gpu.pcie_plain_gb_s * DECIMAL_GB)) * 1_000.0 + 0.015
    d2h_cc_ms = (
        (d2h_bytes_step / (gpu.pcie_cc_bounce_gb_s * DECIMAL_GB)) * 1_000.0
        + 0.015
        + (gpu.pcie_cc_fixed_us / 1_000.0)
    )

    decode_comm_plain_ms = _allreduce_ring_time_ms(
        tp_degree=tp_degree,
        num_layers=model.num_layers,
        tokens_in_step=workload.batch_size,
        hidden_dim=model.hidden_dim,
        link_unidir_gb_s=gpu.nvlink_plain_unidir_gb_s,
        per_collective_fixed_us=4.0,
    )
    decode_comm_cc_ms = _allreduce_ring_time_ms(
        tp_degree=tp_degree,
        num_layers=model.num_layers,
        tokens_in_step=workload.batch_size,
        hidden_dim=model.hidden_dim,
        link_unidir_gb_s=gpu.nvlink_cc_unidir_gb_s,
        per_collective_fixed_us=4.0 + gpu.nvlink_cc_latency_overhead_us,
    )

    tpot_plain_ms = hbm_step_plain_ms + d2h_plain_ms + decode_comm_plain_ms
    tpot_cc_ms = hbm_step_cc_ms + d2h_cc_ms + decode_comm_cc_ms
    tpot_overhead_pct = ((tpot_cc_ms - tpot_plain_ms) / tpot_plain_ms) * 100.0

    # 6. End-to-end request time, system output throughput, and USD / M output tokens
    e2e_plain_ms = ttft_plain_ms + max(0, workload.output_tokens - 1) * tpot_plain_ms
    e2e_cc_ms = ttft_cc_ms + max(0, workload.output_tokens - 1) * tpot_cc_ms
    e2e_overhead_pct = ((e2e_cc_ms - e2e_plain_ms) / e2e_plain_ms) * 100.0

    total_out_tokens = workload.batch_size * workload.output_tokens
    decode_tok_s_plain = total_out_tokens / (e2e_plain_ms / 1_000.0)
    decode_tok_s_cc = total_out_tokens / (e2e_cc_ms / 1_000.0)
    throughput_penalty_pct = ((decode_tok_s_plain - decode_tok_s_cc) / decode_tok_s_plain) * 100.0

    # Cost per million total tokens (prompt + output) across tp_degree GPUs
    total_tokens_batch = workload.batch_size * (workload.prompt_tokens + workload.output_tokens)
    cost_plain_batch = tp_degree * gpu.hourly_rate_plain_usd * (e2e_plain_ms / 3_600_000.0)
    cost_cc_batch = tp_degree * gpu.hourly_rate_cc_usd * (e2e_cc_ms / 3_600_000.0)
    usd_per_mtok_plain = (cost_plain_batch / total_tokens_batch) * 1_000_000.0
    usd_per_mtok_cc = (cost_cc_batch / total_tokens_batch) * 1_000_000.0
    tco_uplift_pct = ((usd_per_mtok_cc - usd_per_mtok_plain) / usd_per_mtok_plain) * 100.0

    # Decompose total E2E CC overhead delta into PCIe bounce vs collective vs compute/launch
    delta_total_ms = max(1e-9, e2e_cc_ms - e2e_plain_ms)
    delta_pcie_ms = (pcie_prefill_cc_ms - pcie_prefill_plain_ms) + max(0, workload.output_tokens - 1) * (d2h_cc_ms - d2h_plain_ms)
    delta_comm_ms = (prefill_comm_cc_ms - prefill_comm_plain_ms) + max(0, workload.output_tokens - 1) * (decode_comm_cc_ms - decode_comm_plain_ms)

    return CCOverheadResult(
        gpu_profile=gpu.name,
        model_name=model.name,
        workload_name=workload.name,
        tp_degree=tp_degree,
        cold_load_plain_s=round(cold_plain_s, 3),
        cold_load_cc_s=round(cold_cc_s, 3),
        cold_load_overhead_pct=round(cold_overhead_pct, 2),
        ttft_plain_ms=round(ttft_plain_ms, 2),
        ttft_cc_ms=round(ttft_cc_ms, 2),
        ttft_overhead_pct=round(ttft_overhead_pct, 2),
        tpot_plain_ms=round(tpot_plain_ms, 3),
        tpot_cc_ms=round(tpot_cc_ms, 3),
        tpot_overhead_pct=round(tpot_overhead_pct, 2),
        e2e_plain_ms=round(e2e_plain_ms, 2),
        e2e_cc_ms=round(e2e_cc_ms, 2),
        e2e_overhead_pct=round(e2e_overhead_pct, 2),
        decode_tok_s_plain=round(decode_tok_s_plain, 2),
        decode_tok_s_cc=round(decode_tok_s_cc, 2),
        throughput_penalty_pct=round(throughput_penalty_pct, 2),
        usd_per_mtok_plain=round(usd_per_mtok_plain, 5),
        usd_per_mtok_cc=round(usd_per_mtok_cc, 5),
        tco_uplift_pct=round(tco_uplift_pct, 2),
        pcie_bounce_share_of_overhead_pct=round((delta_pcie_ms / delta_total_ms) * 100.0, 1),
        collective_share_of_overhead_pct=round((delta_comm_ms / delta_total_ms) * 100.0, 1),
    )


def sweep_multi_gpu_scaling(
    model_key: str,
    workload: WorkloadScenario,
    tp_degrees: Tuple[int, ...] = (1, 2, 4, 8),
) -> Dict[str, List[CCOverheadResult]]:
    """Compare H100 (no PPCIe), H100 (PPCIe), and B200 (NVLink CC) across TP degrees."""
    out: Dict[str, List[CCOverheadResult]] = {}
    for gpu_key in ("H100_SXM5_NO_PPCIE", "H100_SXM5_PPCIE", "B200_SXM6_NVLINK_CC"):
        out[gpu_key] = [
            simulate_cc_overhead(gpu_key=gpu_key, model_key=model_key, workload=workload, tp_degree=tp)
            for tp in tp_degrees
        ]
    return out
