"""Collective communication latency, busbw efficiency, tail-latency amplification,
and distributed weight-loading cold-start budget models (Unit 49).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional

from shlh.multinode.topology import INTERCONNECT_CATALOG, InterconnectSpec, gb_to_gib


def allreduce_busbw_factor(ranks: int) -> float:
    """Standard NCCL busbw normalisation factor 2 * (P - 1) / P for Ring AllReduce."""
    if ranks < 1:
        raise ValueError(f"ranks must be >= 1, got {ranks}")
    if ranks == 1:
        return 0.0
    return 2.0 * (ranks - 1) / ranks


def compound_stall_probability(per_collective_stall_prob: float, collectives_per_token: int) -> float:
    """Probability that at least one sequential collective in a decode token hits a tail stall.

    P(stall >= 1) = 1 - (1 - p)^K
    """
    if not (0.0 <= per_collective_stall_prob <= 1.0):
        raise ValueError(f"per_collective_stall_prob must be in [0, 1], got {per_collective_stall_prob}")
    if collectives_per_token < 0:
        raise ValueError(f"collectives_per_token must be >= 0, got {collectives_per_token}")
    if collectives_per_token == 0 or per_collective_stall_prob == 0.0:
        return 0.0
    return 1.0 - (1.0 - per_collective_stall_prob) ** collectives_per_token


@dataclass(frozen=True)
class CollectiveResult:
    """Predicted performance of a single AllReduce or P2P collective."""

    algorithm: str
    fabric_key: str
    ranks: int
    message_bytes: int
    latency_p50_us: float
    latency_p99_us: float
    algbw_gb_s: float
    busbw_gb_s: float
    busbw_efficiency: float  # busbw / effective_unidir_gb_s

    def to_dict(self) -> Dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "fabric_key": self.fabric_key,
            "ranks": self.ranks,
            "message_bytes": self.message_bytes,
            "latency_p50_us": round(self.latency_p50_us, 3),
            "latency_p99_us": round(self.latency_p99_us, 3),
            "algbw_gb_s": round(self.algbw_gb_s, 3),
            "busbw_gb_s": round(self.busbw_gb_s, 3),
            "busbw_efficiency": round(self.busbw_efficiency, 4),
        }


def model_allreduce(
    message_bytes: int,
    ranks: int,
    fabric_key: str,
    algorithm: str = "auto",
) -> CollectiveResult:
    """Model AllReduce latency and bandwidth using Hockney alpha-beta mechanics.

    Algorithms:
    - "ring": t = 2*(P - 1)*alpha + 2*((P - 1)/P) * M / beta_eff
    - "tree": t = 2*ceil(log2(P))*alpha + 2 * M / beta_eff  (double-binary tree)
    - "nvls": t = 2.0*alpha + 1.10 * M / beta_eff  (NVSwitch SHARP in-switch reduction)
    - "auto": selects the minimum p50 latency among valid algorithms for the fabric.
    """
    if message_bytes <= 0:
        raise ValueError(f"message_bytes must be > 0, got {message_bytes}")
    if ranks < 1:
        raise ValueError(f"ranks must be >= 1, got {ranks}")
    if fabric_key not in INTERCONNECT_CATALOG:
        raise ValueError(f"Unknown fabric_key: {fabric_key}")

    spec: InterconnectSpec = INTERCONNECT_CATALOG[fabric_key]
    if ranks == 1:
        return CollectiveResult(
            algorithm="none",
            fabric_key=fabric_key,
            ranks=1,
            message_bytes=message_bytes,
            latency_p50_us=0.0,
            latency_p99_us=0.0,
            algbw_gb_s=0.0,
            busbw_gb_s=0.0,
            busbw_efficiency=0.0,
        )

    alpha_s = spec.base_latency_us * 1e-6
    beta_b_s = spec.effective_unidir_gb_s * 1e9  # decimal GB/s -> bytes/s

    def _ring_time() -> float:
        return 2.0 * (ranks - 1) * alpha_s + allreduce_busbw_factor(ranks) * message_bytes / beta_b_s

    def _tree_time() -> float:
        depth = math.ceil(math.log2(ranks))
        # Double-binary tree has 2*log2(P) hops and ~2*M/beta_eff bandwidth term (10% tree scheduling tax)
        return 2.0 * depth * alpha_s + 2.10 * message_bytes / beta_b_s

    def _nvls_time() -> float:
        # In-switch SHARP reduction on NVSwitch Gen3/Gen4: 2 fabric hops + ~1.10*M/beta_eff
        return 2.2 * alpha_s + 1.10 * message_bytes / beta_b_s

    algo_norm = algorithm.strip().lower()
    if algo_norm == "ring":
        chosen, t_s = "ring", _ring_time()
    elif algo_norm == "tree":
        chosen, t_s = "tree", _tree_time()
    elif algo_norm == "nvls":
        if not spec.supports_nvls_sharp:
            raise ValueError(f"Fabric {fabric_key!r} does not support NVLS in-switch SHARP.")
        chosen, t_s = "nvls", _nvls_time()
    elif algo_norm == "auto":
        candidates = [("ring", _ring_time()), ("tree", _tree_time())]
        if spec.supports_nvls_sharp:
            candidates.append(("nvls", _nvls_time()))
        chosen, t_s = min(candidates, key=lambda item: item[1])
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}")

    t_p50_us = t_s * 1e6
    t_p99_us = t_p50_us * spec.tail_p99_multiplier
    algbw_gb_s = (message_bytes / t_s) / 1e9
    busbw_gb_s = algbw_gb_s * allreduce_busbw_factor(ranks)
    efficiency = busbw_gb_s / spec.effective_unidir_gb_s

    return CollectiveResult(
        algorithm=chosen,
        fabric_key=fabric_key,
        ranks=ranks,
        message_bytes=message_bytes,
        latency_p50_us=t_p50_us,
        latency_p99_us=t_p99_us,
        algbw_gb_s=algbw_gb_s,
        busbw_gb_s=busbw_gb_s,
        busbw_efficiency=efficiency,
    )


def model_hierarchical_allreduce(
    message_bytes: int,
    nodes: int,
    gpus_per_node: int,
    intra_fabric_key: str,
    inter_fabric_key: str,
    rails_per_node: Optional[int] = None,
) -> CollectiveResult:
    """Model a 2-level hierarchical AllReduce across `nodes` x `gpus_per_node` ranks.

    Stage 1: Intra-node reduce-scatter (half of an intra-node AllReduce)
    Stage 2: Inter-node AllReduce across `nodes` using rail-optimised NICs
             (each of `rails_per_node` NICs carries `message_bytes / rails_per_node`)
    Stage 3: Intra-node all-gather (half of an intra-node AllReduce)
    """
    if nodes < 1 or gpus_per_node < 1:
        raise ValueError("nodes and gpus_per_node must be >= 1")
    total_ranks = nodes * gpus_per_node
    if nodes == 1:
        return model_allreduce(message_bytes, gpus_per_node, intra_fabric_key, algorithm="auto")

    intra_spec = INTERCONNECT_CATALOG[intra_fabric_key]
    inter_spec = INTERCONNECT_CATALOG[inter_fabric_key]
    active_rails = rails_per_node if rails_per_node is not None else gpus_per_node
    if active_rails < 1:
        raise ValueError("rails_per_node must be >= 1")

    # Intra-node reduce-scatter + all-gather ~ 1 intra-node AllReduce over gpus_per_node
    intra_res = model_allreduce(message_bytes, gpus_per_node, intra_fabric_key, algorithm="auto")
    # Inter-node slice per rail (if fewer rails than GPUs, GPUs contend on shared NICs)
    inter_slice_bytes = max(1, math.ceil(message_bytes / min(active_rails, gpus_per_node)))
    # Contention factor when multiple GPUs share fewer rails
    contention = max(1.0, gpus_per_node / active_rails)
    # Inter-node AllReduce over `nodes` peers
    inter_res = model_allreduce(inter_slice_bytes, nodes, inter_fabric_key, algorithm="auto")
    inter_p50_us = inter_res.latency_p50_us * contention
    inter_p99_us = inter_res.latency_p99_us * contention

    total_p50_us = intra_res.latency_p50_us + inter_p50_us
    # Tail latency dominated by inter-node jitter + intra-node p50
    total_p99_us = intra_res.latency_p50_us + inter_p99_us
    t_s = total_p50_us * 1e-6

    algbw_gb_s = (message_bytes / t_s) / 1e9
    busbw_gb_s = algbw_gb_s * allreduce_busbw_factor(total_ranks)
    # Efficiency relative to aggregate node inter-node rail bandwidth
    agg_inter_bw = inter_spec.effective_unidir_gb_s * min(active_rails, gpus_per_node)
    efficiency = busbw_gb_s / min(intra_spec.effective_unidir_gb_s, agg_inter_bw)

    return CollectiveResult(
        algorithm=f"hierarchical({intra_res.algorithm}+{inter_res.algorithm})",
        fabric_key=f"{intra_fabric_key}+{inter_fabric_key}",
        ranks=total_ranks,
        message_bytes=message_bytes,
        latency_p50_us=total_p50_us,
        latency_p99_us=total_p99_us,
        algbw_gb_s=algbw_gb_s,
        busbw_gb_s=busbw_gb_s,
        busbw_efficiency=efficiency,
    )


def model_pp_stage_transfer(
    message_bytes: int,
    pp_stages: int,
    inter_fabric_key: str,
) -> Dict[str, float]:
    """Model inter-node P2P Send/Recv activation transfer for Pipeline Parallelism."""
    if pp_stages < 1:
        raise ValueError("pp_stages must be >= 1")
    if pp_stages == 1:
        return {"p50_us": 0.0, "p99_us": 0.0, "hops": 0.0}
    spec = INTERCONNECT_CATALOG[inter_fabric_key]
    hops = pp_stages - 1
    one_hop_p50_us = spec.base_latency_us + (message_bytes / (spec.effective_unidir_gb_s * 1e9)) * 1e6
    one_hop_p99_us = one_hop_p50_us * spec.tail_p99_multiplier
    return {
        "p50_us": round(hops * one_hop_p50_us, 3),
        "p99_us": round(hops * one_hop_p99_us, 3),
        "hops": float(hops),
    }


@dataclass(frozen=True)
class ModelCommProfile:
    """Architecture parameters relevant to multi-GPU decode communication and weight loading."""

    key: str
    name: str
    total_params_b: float
    num_layers: int
    hidden_size: int
    activation_bytes: int  # 2 for BF16/FP16
    weight_bytes_gb: float  # decimal GB of checkpoint weights at serving precision
    precision_label: str
    active_hbm_read_gb_per_tok: float  # weight + KV bytes read per decode step at nominal context
    gpu_hbm_bw_gb_s: float = 3350.0  # H100 SXM HBM3 datasheet (3.35 TB/s)
    hbm_efficiency: float = 0.72  # achieved HBM bandwidth fraction during decode GEMV


MODEL_PROFILES: Dict[str, ModelCommProfile] = {
    "gemma4_31b_fp8": ModelCommProfile(
        key="gemma4_31b_fp8",
        name="Gemma 4 31B (FP8, Saffron EU fallback)",
        total_params_b=31.0,
        num_layers=60,
        hidden_size=5376,
        activation_bytes=2,
        weight_bytes_gb=30.7,
        precision_label="FP8",
        active_hbm_read_gb_per_tok=33.4,
    ),
    "llama_70b_fp8": ModelCommProfile(
        key="llama_70b_fp8",
        name="70B-class Dense (FP8, Saffron 2-node scale-out)",
        total_params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        activation_bytes=2,
        weight_bytes_gb=72.8,
        precision_label="FP8",
        active_hbm_read_gb_per_tok=78.0,
    ),
    "gpt_oss_120b_mxfp4": ModelCommProfile(
        key="gpt_oss_120b_mxfp4",
        name="gpt-oss-120b (MXFP4, Aldermoor air-gapped node)",
        total_params_b=120.0,
        num_layers=80,
        hidden_size=8192,
        activation_bytes=2,
        weight_bytes_gb=69.6,
        precision_label="MXFP4",
        active_hbm_read_gb_per_tok=22.0,  # MoE active parameters + KV read
    ),
    "frontier_123b_bf16": ModelCommProfile(
        key="frontier_123b_bf16",
        name="123B-class Dense (BF16, 2-node multi-GPU reference)",
        total_params_b=123.0,
        num_layers=88,
        hidden_size=12288,
        activation_bytes=2,
        weight_bytes_gb=246.0,
        precision_label="BF16",
        active_hbm_read_gb_per_tok=256.0,
    ),
}


@dataclass(frozen=True)
class DecodeOverheadResult:
    """Breakdown of one decode token step into compute/HBM read and communication."""

    model_key: str
    layout_label: str
    tp: int
    pp: int
    nodes_per_replica: int
    batch_size: int
    message_bytes: int
    collectives_per_token: int
    compute_hbm_ms: float
    comm_p50_ms: float
    comm_p99_ms: float
    pp_bubble_overhead_ms: float
    total_p50_ms: float
    total_p99_ms: float
    comm_fraction_p50: float
    comm_fraction_p99: float
    tok_per_s_per_user_p50: float
    tok_per_s_per_user_p99: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_key": self.model_key,
            "layout_label": self.layout_label,
            "tp": self.tp,
            "pp": self.pp,
            "nodes_per_replica": self.nodes_per_replica,
            "batch_size": self.batch_size,
            "message_bytes": self.message_bytes,
            "collectives_per_token": self.collectives_per_token,
            "compute_hbm_ms": round(self.compute_hbm_ms, 3),
            "comm_p50_ms": round(self.comm_p50_ms, 3),
            "comm_p99_ms": round(self.comm_p99_ms, 3),
            "pp_bubble_overhead_ms": round(self.pp_bubble_overhead_ms, 3),
            "total_p50_ms": round(self.total_p50_ms, 3),
            "total_p99_ms": round(self.total_p99_ms, 3),
            "comm_fraction_p50": round(self.comm_fraction_p50, 4),
            "comm_fraction_p99": round(self.comm_fraction_p99, 4),
            "tok_per_s_per_user_p50": round(self.tok_per_s_per_user_p50, 2),
            "tok_per_s_per_user_p99": round(self.tok_per_s_per_user_p99, 2),
        }


def model_decode_step_comm(
    model_key: str,
    tp: int,
    pp: int,
    gpus_per_node: int,
    batch_size: int,
    intra_fabric_key: str,
    inter_fabric_key: str,
    layout_label: str,
    rails_per_node: Optional[int] = None,
    microbatches: int = 4,
) -> DecodeOverheadResult:
    """Compute per-token decode latency split between HBM-bound compute and distributed collectives."""
    if model_key not in MODEL_PROFILES:
        raise ValueError(f"Unknown model_key: {model_key}")
    if tp < 1 or pp < 1 or batch_size < 1:
        raise ValueError("tp, pp, and batch_size must be >= 1")

    prof = MODEL_PROFILES[model_key]
    total_gpus = tp * pp
    nodes_per_replica = math.ceil(total_gpus / gpus_per_node)

    # HBM-bound decode compute scales inversely with total parallel shards (TP * PP)
    eff_hbm_bw = prof.gpu_hbm_bw_gb_s * prof.hbm_efficiency
    # Slight batch growth for KV cache reads (small linear term per concurrent sequence)
    effective_read_gb = prof.active_hbm_read_gb_per_tok + 0.04 * (batch_size - 1)
    compute_hbm_ms = (effective_read_gb / (total_gpus * eff_hbm_bw)) * 1000.0

    # Activation tensor per AllReduce: B * H * activation_bytes
    message_bytes = batch_size * prof.hidden_size * prof.activation_bytes
    collectives_per_token = 2 * prof.num_layers if tp > 1 else 0

    if tp == 1:
        ar_p50_us = 0.0
        ar_p99_us = 0.0
    elif tp <= gpus_per_node:
        ar_res = model_allreduce(message_bytes, tp, intra_fabric_key, algorithm="auto")
        ar_p50_us = ar_res.latency_p50_us
        ar_p99_us = ar_res.latency_p99_us
    else:
        tp_nodes = math.ceil(tp / gpus_per_node)
        ar_res = model_hierarchical_allreduce(
            message_bytes=message_bytes,
            nodes=tp_nodes,
            gpus_per_node=gpus_per_node,
            intra_fabric_key=intra_fabric_key,
            inter_fabric_key=inter_fabric_key,
            rails_per_node=rails_per_node,
        )
        ar_p50_us = ar_res.latency_p50_us
        ar_p99_us = ar_res.latency_p99_us

    # Pipeline parallelism inter-stage P2P activation sends (only PP - 1 per token step)
    pp_comm = model_pp_stage_transfer(message_bytes, pp, inter_fabric_key)

    comm_p50_ms = (collectives_per_token * ar_p50_us + pp_comm["p50_us"]) / 1000.0
    # For p99 over K collectives, not every collective hits p99 simultaneously; use root-sum-square + mean tail shift
    if collectives_per_token > 0:
        excess_per_ar_us = max(0.0, ar_p99_us - ar_p50_us)
        # At high tail ratio (e.g. PFC congestion), stalls affect a sustained burst of collectives
        spec_ref = INTERCONNECT_CATALOG[inter_fabric_key if tp > gpus_per_node else intra_fabric_key]
        burst_factor = 0.25 if spec_ref.tail_p99_multiplier >= 3.0 else 0.08
        comm_p99_ms = comm_p50_ms + (collectives_per_token * burst_factor * excess_per_ar_us + max(0.0, pp_comm["p99_us"] - pp_comm["p50_us"])) / 1000.0
    else:
        comm_p99_ms = pp_comm["p99_us"] / 1000.0

    # Pipeline bubble penalty: (PP - 1) / (M + PP - 1) of compute time when PP > 1
    bubble_frac = (pp - 1) / (microbatches + pp - 1) if pp > 1 else 0.0
    pp_bubble_ms = compute_hbm_ms * bubble_frac

    total_p50_ms = compute_hbm_ms + comm_p50_ms + pp_bubble_ms
    total_p99_ms = compute_hbm_ms + comm_p99_ms + pp_bubble_ms

    return DecodeOverheadResult(
        model_key=model_key,
        layout_label=layout_label,
        tp=tp,
        pp=pp,
        nodes_per_replica=nodes_per_replica,
        batch_size=batch_size,
        message_bytes=message_bytes,
        collectives_per_token=collectives_per_token,
        compute_hbm_ms=compute_hbm_ms,
        comm_p50_ms=comm_p50_ms,
        comm_p99_ms=comm_p99_ms,
        pp_bubble_overhead_ms=pp_bubble_ms,
        total_p50_ms=total_p50_ms,
        total_p99_ms=total_p99_ms,
        comm_fraction_p50=comm_p50_ms / total_p50_ms if total_p50_ms > 0 else 0.0,
        comm_fraction_p99=comm_p99_ms / total_p99_ms if total_p99_ms > 0 else 0.0,
        tok_per_s_per_user_p50=1000.0 / total_p50_ms if total_p50_ms > 0 else 0.0,
        tok_per_s_per_user_p99=1000.0 / total_p99_ms if total_p99_ms > 0 else 0.0,
    )


@dataclass(frozen=True)
class StorageTierSpec:
    """Throughput and contention properties of a model-weight storage tier."""

    key: str
    name: str
    per_node_read_gb_s: float  # sustained single-node read ceiling (decimal GB/s)
    shared_cluster_read_gb_s: float  # aggregate backend ceiling shared across all nodes
    is_shared: bool
    metadata_open_overhead_s: float  # fixed shard listing / stat / TLS handshake overhead
    supports_direct_streaming: bool


STORAGE_TIERS: Dict[str, StorageTierSpec] = {
    "local_nvme_raid0": StorageTierSpec(
        key="local_nvme_raid0",
        name="Local NVMe RAID-0 (pre-staged safetensors)",
        per_node_read_gb_s=14.0,
        shared_cluster_read_gb_s=14.0,  # scales per node since is_shared=False
        is_shared=False,
        metadata_open_overhead_s=0.6,
        supports_direct_streaming=True,
    ),
    "lustre_wekafs": StorageTierSpec(
        key="lustre_wekafs",
        name="Parallel PFS (Lustre / WekaFS over NDR)",
        per_node_read_gb_s=12.0,
        shared_cluster_read_gb_s=40.0,
        is_shared=True,
        metadata_open_overhead_s=1.8,
        supports_direct_streaming=True,
    ),
    "object_s3_streamer": StorageTierSpec(
        key="object_s3_streamer",
        name="Parallel Object Store (S3/MinIO 100GbE + Run:ai Streamer)",
        per_node_read_gb_s=7.5,
        shared_cluster_read_gb_s=30.0,
        is_shared=True,
        metadata_open_overhead_s=2.5,
        supports_direct_streaming=True,
    ),
    "shared_nfs_25g": StorageTierSpec(
        key="shared_nfs_25g",
        name="Shared NFS v4.1 over 25GbE",
        per_node_read_gb_s=2.6,
        shared_cluster_read_gb_s=2.6,
        is_shared=True,
        metadata_open_overhead_s=4.0,
        supports_direct_streaming=False,
    ),
    "shared_nfs_10g": StorageTierSpec(
        key="shared_nfs_10g",
        name="Shared NFS v4.1 over 10GbE (Thundering-Herd Anti-Pattern)",
        per_node_read_gb_s=1.05,
        shared_cluster_read_gb_s=1.05,
        is_shared=True,
        metadata_open_overhead_s=6.0,
        supports_direct_streaming=False,
    ),
}


@dataclass(frozen=True)
class ColdStartBreakdown:
    """End-to-end distributed vLLM worker cold-start time decomposition (seconds)."""

    storage_key: str
    orchestrator: str  # "lws_native" or "ray"
    model_weights_gb: float
    model_weights_gib: float
    nodes: int
    gpus_per_node: int
    pre_sharded: bool
    bytes_read_per_node_gb: float
    effective_read_bw_per_node_gb_s: float
    orchestrator_init_s: float
    nccl_bootstrap_s: float
    weight_io_s: float
    deserialise_h2d_s: float
    cudagraph_capture_s: float
    warmup_probe_s: float
    total_cold_start_s: float
    meets_60s_slo: bool
    meets_180s_failover_slo: bool

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k in (
            "model_weights_gb",
            "model_weights_gib",
            "bytes_read_per_node_gb",
            "effective_read_bw_per_node_gb_s",
            "orchestrator_init_s",
            "nccl_bootstrap_s",
            "weight_io_s",
            "deserialise_h2d_s",
            "cudagraph_capture_s",
            "warmup_probe_s",
            "total_cold_start_s",
        ):
            d[k] = round(float(d[k]), 2)
        return d


def model_cold_start(
    model_weights_gb: float,
    storage_key: str,
    nodes: int,
    gpus_per_node: int,
    orchestrator: str = "lws_native",
    pre_sharded: bool = True,
    pcie_h2d_gb_s: float = 48.0,
    cudagraph_capture_s: float = 16.0,
    unsharded_read_amplification: Optional[float] = None,
) -> ColdStartBreakdown:
    """Compute distributed vLLM startup budget across storage tiers and orchestrators.

    When `pre_sharded=False` (default Hugging Face unsharded safetensors), every GPU worker
    on a node opens and scans the full checkpoint shards unless OS page cache absorbs duplicate
    reads. On local NVMe or page-cached PFS, amplification is ~1.15x per node; on uncached
    network NFS with multiple concurrent processes, read amplification rises sharply.
    """
    if model_weights_gb <= 0:
        raise ValueError("model_weights_gb must be > 0")
    if nodes < 1 or gpus_per_node < 1:
        raise ValueError("nodes and gpus_per_node must be >= 1")
    if storage_key not in STORAGE_TIERS:
        raise ValueError(f"Unknown storage_key: {storage_key}")
    if orchestrator not in ("lws_native", "ray"):
        raise ValueError("orchestrator must be 'lws_native' or 'ray'")

    tier = STORAGE_TIERS[storage_key]

    # Orchestration & NCCL bootstrap times
    if orchestrator == "lws_native":
        orch_init_s = 6.0 + 1.2 * (nodes - 1)
        nccl_boot_s = 3.0 + 1.8 * math.log2(nodes * gpus_per_node)
    else:  # Ray cluster actor scheduling + GCS registration overhead
        orch_init_s = 14.0 + 3.5 * (nodes - 1)
        nccl_boot_s = 4.5 + 2.2 * math.log2(nodes * gpus_per_node)

    # Bytes read per node
    if pre_sharded:
        # Each node reads only its assigned shard fraction (1 / nodes of weights for cross-node replica,
        # or full weights if each node hosts an independent DP replica; here we conservatively model
        # full model weights staged per replica-node when pre_sharded=True -> 1.0x weights for 1 node,
        # or 1.0x / nodes for a single cross-node sharded replica)
        bytes_per_node_gb = model_weights_gb / nodes if nodes > 1 else model_weights_gb
    else:
        if unsharded_read_amplification is not None:
            amp = unsharded_read_amplification
        else:
            # Unsharded safetensors: each worker scans shard headers/tensors; NFS lacks shared page cache across nodes
            amp = 1.15 if tier.supports_direct_streaming else min(float(gpus_per_node), 2.5)
        bytes_per_node_gb = model_weights_gb * amp

    if tier.is_shared:
        eff_bw_per_node = min(tier.per_node_read_gb_s, tier.shared_cluster_read_gb_s / nodes)
    else:
        eff_bw_per_node = tier.per_node_read_gb_s

    weight_io_s = tier.metadata_open_overhead_s + (bytes_per_node_gb / eff_bw_per_node)

    # Deserialisation + PCIe H2D transfer (overlapped if direct streaming is enabled)
    raw_h2d_s = (bytes_per_node_gb / pcie_h2d_gb_s) + (2.5 if pre_sharded else 5.5)
    deser_h2d_s = raw_h2d_s * (0.45 if tier.supports_direct_streaming else 1.0)

    warmup_s = 3.5
    total_s = orch_init_s + nccl_boot_s + weight_io_s + deser_h2d_s + cudagraph_capture_s + warmup_s

    return ColdStartBreakdown(
        storage_key=storage_key,
        orchestrator=orchestrator,
        model_weights_gb=model_weights_gb,
        model_weights_gib=gb_to_gib(model_weights_gb),
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        pre_sharded=pre_sharded,
        bytes_read_per_node_gb=bytes_per_node_gb,
        effective_read_bw_per_node_gb_s=eff_bw_per_node,
        orchestrator_init_s=orch_init_s,
        nccl_bootstrap_s=nccl_boot_s,
        weight_io_s=weight_io_s,
        deserialise_h2d_s=deser_h2d_s,
        cudagraph_capture_s=cudagraph_capture_s,
        warmup_probe_s=warmup_s,
        total_cold_start_s=total_s,
        meets_60s_slo=total_s <= 60.0,
        meets_180s_failover_slo=total_s <= 180.0,
    )
