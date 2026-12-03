"""Cold-start latency decomposition and 6-strategy concurrent-boot contention simulator.

Implements the exact six-term cold-start budget model for self-hosted LLM clusters:

    T_cold = T_node_prov + T_img_pull + T_weight_fetch + T_deserialize + T_kv_alloc + T_cuda_graph

explicitly separating decimal gigabytes (GB = 10^9 B) from binary gibibytes
(GiB = 2^30 B), and network gigabits per second (Gbps = 10^9 bits/s = 0.125 GB/s)
from storage gigabytes per second (GB/s = 10^9 B/s).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import math


BYTES_PER_GB: int = 1_000_000_000
BYTES_PER_GIB: int = 1_073_741_824
BITS_PER_BYTE: int = 8


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    if gb < 0:
        raise ValueError("Size in GB must be non-negative")
    return (gb * BYTES_PER_GB) / BYTES_PER_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    if gib < 0:
        raise ValueError("Size in GiB must be non-negative")
    return (gib * BYTES_PER_GIB) / BYTES_PER_GB


def gbps_to_gbps_bytes(gbps: float) -> float:
    """Convert network line rate in decimal Gbps (10^9 bits/s) to decimal GB/s (10^9 B/s)."""
    if gbps < 0:
        raise ValueError("Bandwidth in Gbps must be non-negative")
    return gbps / BITS_PER_BYTE


def gb_s_to_gib_s(gb_per_s: float) -> float:
    """Convert throughput in decimal GB/s to binary GiB/s."""
    if gb_per_s < 0:
        raise ValueError("Throughput must be non-negative")
    return (gb_per_s * BYTES_PER_GB) / BYTES_PER_GIB


@dataclass(frozen=True)
class ModelSpec:
    """Physical weight, tensor-parallelism, and engine-init characteristics of an LLM."""

    model_id: str
    display_name: str
    params_billions: float
    precision: str
    weight_gb: float                  # Decimal GB on disk (safetensors shards)
    num_shards: int
    tp_degree: int                    # Tensor-parallel GPUs per replica
    nodes_per_replica: int            # 1 for single-node; 2+ for multi-node
    kv_alloc_s: float                 # GPU VRAM KV block-table allocation time (s)
    cuda_graph_s: float               # CUDA graph capture + NCCL init time (s)
    h2d_bandwidth_gb_s: float         # Effective aggregate host-to-device PCIe DMA (GB/s across TP GPUs)
    cpu_deser_overhead_s: float       # Header parsing, weight sharding, tensor layout init (s)
    engine_image_gb: float = 12.0     # Base serving container image (vLLM/SGLang + CUDA runtime)

    @property
    def weight_gib(self) -> float:
        return gb_to_gib(self.weight_gb)


@dataclass(frozen=True)
class DistributionStrategy:
    """Configuration for one of the six cluster weight-distribution architectures."""

    strategy_id: str
    name: str
    short_label: str
    per_pod_bw_gb_s: float            # Maximum read/pull throughput for a single pod (GB/s)
    cluster_agg_bw_gb_s: float        # Aggregate backend ceiling shared by concurrent booting pods (GB/s)
    image_pull_bw_gb_s: float         # Container image pull/unpack rate if image not cached (GB/s)
    image_precached: bool             # Whether engine base image is already cached on node
    weights_in_image: bool            # True only for Strategy 1 (Baked OCI anti-pattern)
    unpack_write_amp: float           # Multiplier for layer decompression/overlayfs copy-up (1.0 = none)
    h2d_overlap_fraction: float       # Fraction of H2D PCIe transfer overlapped with weight fetch (0..1)
    per_shard_metadata_ms: float      # POSIX/HTTP metadata latency per shard (ms)
    contention_mode: str              # 'none' (local NVMe), 'shared_pool', 'p2p_swarm'
    p2p_piece_mb: float = 32.0        # Piece size for P2P swarm ramp-up calculation
    p2p_east_west_gb_s: float = 10.0  # Per-node east-west NIC throughput for P2P swarm (GB/s)
    p2p_tracker_overhead_s: float = 2.5
    local_disk_read_bw_gb_s: float = 6.0  # Local NVMe read speed after fetch when not direct-streamed
    direct_to_gpu: bool = False       # True if streaming directly into pinned buffers -> VRAM (no disk write)
    eager_cuda_graph_factor: float = 1.0  # 1.0 = full graph capture; <1.0 if cached/reduced buckets


@dataclass(frozen=True)
class ColdStartBreakdown:
    """Exact six-term cold-start breakdown for a (model, strategy, concurrency) point."""

    model_id: str
    strategy_id: str
    strategy_name: str
    concurrent_pods: int
    weight_gb: float
    weight_gib: float
    effective_fetch_bw_gb_s: float
    t_node_prov_s: float
    t_img_pull_s: float
    t_weight_fetch_s: float
    t_deserialize_s: float
    t_kv_alloc_s: float
    t_cuda_graph_s: float
    t_cold_s: float
    dominant_term: str
    dominant_share_pct: float
    meets_autoscale_sla: bool
    autoscale_sla_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical model catalogue covering 8B, 31B, 70B, 405B dense, and 671B MoE
MODEL_CATALOGUE: dict[str, ModelSpec] = {
    "llama3_8b_fp8": ModelSpec(
        model_id="llama3_8b_fp8",
        display_name="8B Dense (FP8)",
        params_billions=8.0,
        precision="FP8",
        weight_gb=8.5,
        num_shards=2,
        tp_degree=1,
        nodes_per_replica=1,
        kv_alloc_s=1.2,
        cuda_graph_s=7.5,
        h2d_bandwidth_gb_s=12.0,
        cpu_deser_overhead_s=1.8,
        engine_image_gb=12.0,
    ),
    "gemma4_31b_fp8": ModelSpec(
        model_id="gemma4_31b_fp8",
        display_name="Gemma 4 31B (FP8)",
        params_billions=31.0,
        precision="FP8",
        weight_gb=30.7,
        num_shards=7,
        tp_degree=1,
        nodes_per_replica=1,
        kv_alloc_s=2.0,
        cuda_graph_s=11.0,
        h2d_bandwidth_gb_s=14.0,
        cpu_deser_overhead_s=3.2,
        engine_image_gb=12.0,
    ),
    "llama3_70b_fp8": ModelSpec(
        model_id="llama3_70b_fp8",
        display_name="70B Dense (FP8)",
        params_billions=70.0,
        precision="FP8",
        weight_gb=72.0,
        num_shards=16,
        tp_degree=2,
        nodes_per_replica=1,
        kv_alloc_s=3.0,
        cuda_graph_s=15.0,
        h2d_bandwidth_gb_s=18.0,
        cpu_deser_overhead_s=4.0,
        engine_image_gb=12.0,
    ),
    "llama3_405b_fp8": ModelSpec(
        model_id="llama3_405b_fp8",
        display_name="405B Dense (FP8)",
        params_billions=405.0,
        precision="FP8",
        weight_gb=410.0,
        num_shards=88,
        tp_degree=8,
        nodes_per_replica=1,
        kv_alloc_s=6.5,
        cuda_graph_s=26.0,
        h2d_bandwidth_gb_s=48.0,
        cpu_deser_overhead_s=9.5,
        engine_image_gb=12.0,
    ),
    "moe_671b_fp8": ModelSpec(
        model_id="moe_671b_fp8",
        display_name="671B MoE (FP8)",
        params_billions=671.0,
        precision="FP8",
        weight_gb=685.0,
        num_shards=163,
        tp_degree=8,
        nodes_per_replica=1,
        kv_alloc_s=8.0,
        cuda_graph_s=32.0,
        h2d_bandwidth_gb_s=56.0,
        cpu_deser_overhead_s=14.0,
        engine_image_gb=12.0,
    ),
}


# Six canonical weight-distribution architectures + naive Hugging Face baseline
STRATEGY_CATALOGUE: dict[str, DistributionStrategy] = {
    "naive_hf_hub": DistributionStrategy(
        strategy_id="naive_hf_hub",
        name="0. Naive Hugging Face Hub Pull (Unoptimised Baseline)",
        short_label="Naive HF Hub",
        per_pod_bw_gb_s=0.30,           # 2.40 Gbps sustained through corporate NAT/TLS proxy
        cluster_agg_bw_gb_s=1.25,       # 10 Gbps shared NAT/internet egress ceiling
        image_pull_bw_gb_s=0.50,        # 12 GB image pulled & unpacked in 24.0 s
        image_precached=False,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.0,
        per_shard_metadata_ms=0.0,
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=3.6,    # Buffered overlayfs/page-cache read + serialised load
        direct_to_gpu=False,
    ),
    "baked_oci": DistributionStrategy(
        strategy_id="baked_oci",
        name="1. Baked into OCI Container Image",
        short_label="Baked OCI",
        per_pod_bw_gb_s=0.80,           # Registry pull + zstd/gzip decompress + overlayfs write
        cluster_agg_bw_gb_s=4.00,       # Registry ingress/NAT aggregate throughput (32 Gbps)
        image_pull_bw_gb_s=0.80,
        image_precached=False,          # Giant monolithic image busts layer cache on rebuild
        weights_in_image=True,
        unpack_write_amp=1.45,          # Decompression + overlayfs copy-up write amplification
        h2d_overlap_fraction=0.0,
        per_shard_metadata_ms=12.0,
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=4.0,
        direct_to_gpu=False,
    ),
    "nvme_daemonset": DistributionStrategy(
        strategy_id="nvme_daemonset",
        name="2. Node-Local NVMe DaemonSet Pre-Warmed Cache",
        short_label="Local NVMe Cache",
        per_pod_bw_gb_s=6.00,           # Parallel O_DIRECT / io_uring from local Gen4/Gen5 RAID-0 NVMe
        cluster_agg_bw_gb_s=10_000.0,   # Per-node isolated local NVMe; scales linearly with nodes
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.0,       # Overlapped only in direct-streamed variant; here we allow async H2D
        per_shard_metadata_ms=0.5,
        contention_mode="none",
        local_disk_read_bw_gb_s=6.0,
        direct_to_gpu=True,             # Direct NVMe->pinned->GPU pipeline (0 extra disk copy)
    ),
    "shared_rwx_cloud": DistributionStrategy(
        strategy_id="shared_rwx_cloud",
        name="3a. Shared RWX Cloud NFS (EFS / Filestore)",
        short_label="Shared RWX (NFS)",
        per_pod_bw_gb_s=2.50,           # Single-client NFS throughput cap
        cluster_agg_bw_gb_s=8.00,       # Provisioned aggregate cloud NFS ceiling (8 GB/s)
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.20,
        per_shard_metadata_ms=25.0,     # POSIX getattr/open lock amplification on multi-shard models
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=2.5,
        direct_to_gpu=True,
    ),
    "shared_rwx_parallel": DistributionStrategy(
        strategy_id="shared_rwx_parallel",
        name="3b. Shared RWX Parallel FS (Lustre / WEKA)",
        short_label="Shared RWX (Lustre)",
        per_pod_bw_gb_s=6.00,           # High-speed Lustre/WEKA client mount
        cluster_agg_bw_gb_s=24.00,      # Cluster-shared Lustre OST aggregate ceiling (24 GB/s)
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.35,
        per_shard_metadata_ms=6.0,
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=6.0,
        direct_to_gpu=True,
    ),
    "object_stream": DistributionStrategy(
        strategy_id="object_stream",
        name="4. Parallel Object-Storage Direct Streaming (S3/MinIO + Model Streamer)",
        short_label="Object Direct Stream",
        per_pod_bw_gb_s=4.80,           # Multi-part range GETs over 50-100GbE directly to pinned RAM->GPU
        cluster_agg_bw_gb_s=64.00,      # Regional S3/R2 or multi-node MinIO NVMe fabric (64 GB/s)
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.80,      # Pipelined range GETs overlapped with async CUDA H2D DMA
        per_shard_metadata_ms=8.0,
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=6.0,
        direct_to_gpu=True,
    ),
    "oci_model_artefact": DistributionStrategy(
        strategy_id="oci_model_artefact",
        name="5. OCI Model Artefacts (ORAS / ModelPack / Artifact Registry)",
        short_label="OCI Model Artefact",
        per_pod_bw_gb_s=2.40,           # Parallel blob pull with content-addressable registry mount
        cluster_agg_bw_gb_s=16.00,      # Regional OCI Artifact Registry egress ceiling (16 GB/s)
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.08,          # Minimal blob manifest + chunk assembly overhead
        h2d_overlap_fraction=0.30,
        per_shard_metadata_ms=14.0,
        contention_mode="shared_pool",
        local_disk_read_bw_gb_s=5.0,
        direct_to_gpu=False,
    ),
    "p2p_cluster_cache": DistributionStrategy(
        strategy_id="p2p_cluster_cache",
        name="6. Peer-to-Peer Cluster Cache (Dragonfly / Kraken)",
        short_label="P2P Cache (Dragonfly)",
        per_pod_bw_gb_s=4.50,           # East-west peer piece streaming over 50-100GbE cluster fabric
        cluster_agg_bw_gb_s=4.50,       # Seed origin bandwidth (back-to-source once); peers amplify!
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.40,
        per_shard_metadata_ms=4.0,
        contention_mode="p2p_swarm",
        p2p_piece_mb=32.0,
        p2p_east_west_gb_s=4.50,
        p2p_tracker_overhead_s=2.5,
        local_disk_read_bw_gb_s=5.5,
        direct_to_gpu=True,
    ),
}


def compute_effective_bandwidth(
    strategy: DistributionStrategy,
    concurrent_pods: int,
    weight_gb: float,
) -> tuple[float, float]:
    """Compute effective per-pod weight fetch bandwidth (GB/s) and extra protocol overhead (s).

    Returns (effective_bw_gb_s, extra_protocol_s).
    """
    if concurrent_pods < 1:
        raise ValueError("concurrent_pods must be >= 1")
    if weight_gb <= 0:
        raise ValueError("weight_gb must be positive")

    if strategy.contention_mode == "none":
        return strategy.per_pod_bw_gb_s, 0.0

    if strategy.contention_mode == "shared_pool":
        eff_bw = min(strategy.per_pod_bw_gb_s, strategy.cluster_agg_bw_gb_s / concurrent_pods)
        return eff_bw, 0.0

    if strategy.contention_mode == "p2p_swarm":
        # P2P tree/mesh distribution:
        # Origin feeds pieces at seed_bw; once pieces enter the cluster, K peers exchange
        # pieces at per-node east-west NIC rate. Ideal pipelined completion time for a
        # file of size W split into pieces of size p across K peers is:
        #   T_p2p = W / min(east_west_bw, origin_bw) + ceil(log2(K)) * (piece_gb / east_west_bw) + tracker_overhead
        # Wait: when K = 1, only the origin feeds the single peer (no peer amplification needed).
        # When K > 1, BitTorrent/Dragonfly rarest-first pipelining keeps steady-state rate near
        # min(origin_bw, east_west_bw) * (1 - small coordination loss) instead of dividing by K!
        piece_gb = strategy.p2p_piece_mb / 1000.0
        # Slight coordination discount as swarm grows (e.g. 2% per doubling)
        doublings = math.log2(concurrent_pods) if concurrent_pods > 1 else 0.0
        coord_efficiency = max(0.75, 1.0 - 0.03 * doublings)
        steady_bw = min(strategy.p2p_east_west_gb_s, strategy.cluster_agg_bw_gb_s) * coord_efficiency
        ramp_s = math.ceil(doublings) * (piece_gb / strategy.p2p_east_west_gb_s) * 4.0
        extra_s = strategy.p2p_tracker_overhead_s + ramp_s
        return steady_bw, extra_s

    raise ValueError(f"Unknown contention_mode: {strategy.contention_mode}")


def simulate_cold_start(
    model: ModelSpec,
    strategy: DistributionStrategy,
    concurrent_pods: int = 1,
    node_prov_s: float = 0.0,
    autoscale_sla_s: float = 45.0,
) -> ColdStartBreakdown:
    """Compute the exact six-term cold-start latency breakdown for a model and strategy.

    Parameters
    ----------
    model : ModelSpec
        Model weight size, shard count, TP degree, and GPU init timings.
    strategy : DistributionStrategy
        One of the six weight-distribution architectures (or naive baseline).
    concurrent_pods : int
        Number of pods booting simultaneously (e.g. 1 steady-state, 8 or 16 autoscaling storm).
    node_prov_s : float
        Cloud VM / Kubernetes node provisioning latency (0.0 for warm GPU pool).
    autoscale_sla_s : float
        Target cold-start ceiling for viable reactive autoscaling (default 45.0 s).
    """
    if node_prov_s < 0:
        raise ValueError("node_prov_s must be non-negative")
    if concurrent_pods < 1:
        raise ValueError("concurrent_pods must be >= 1")

    # 1. Node provisioning
    t_node_prov = float(node_prov_s)

    # 2. Container base image pull (excluding baked weights, which are accounted in weight_fetch)
    if strategy.image_precached:
        t_img_pull = 0.0
    else:
        img_bw = min(strategy.image_pull_bw_gb_s, strategy.cluster_agg_bw_gb_s / concurrent_pods)
        t_img_pull = model.engine_image_gb / img_bw

    # 3. Model weight fetch (network / storage / unpack)
    eff_bw, p2p_extra_s = compute_effective_bandwidth(strategy, concurrent_pods, model.weight_gb)
    metadata_s = (model.num_shards * strategy.per_shard_metadata_ms) / 1000.0
    if strategy.contention_mode == "shared_pool" and concurrent_pods > 1:
        # Metadata lock amplification on shared filesystems/registries scales gently with concurrency
        metadata_s *= 1.0 + 0.15 * (concurrent_pods - 1)

    t_weight_fetch = (model.weight_gb * strategy.unpack_write_amp) / eff_bw + metadata_s + p2p_extra_s

    # 4. Deserialisation + Host-to-Device (H2D) PCIe DMA
    # Raw H2D transfer time across TP GPUs
    t_h2d = model.weight_gb / model.h2d_bandwidth_gb_s
    if strategy.direct_to_gpu:
        # Direct streaming pipelines network/NVMe reads directly into pinned buffers -> GPU DMA.
        # Non-overlapped H2D tail + CPU header/shard overhead.
        if strategy.strategy_id == "nvme_daemonset":
            # Saffron exact calibration for local NVMe direct stream:
            # Non-overlapped H2D tail + header/shard materialisation = t_h2d + cpu_deser_overhead_s
            t_deserialize = t_h2d * (1.0 - strategy.h2d_overlap_fraction) + model.cpu_deser_overhead_s
        else:
            t_deserialize = t_h2d * (1.0 - strategy.h2d_overlap_fraction) + model.cpu_deser_overhead_s
    else:
        # Non-direct strategies write weights to local disk/overlayfs first, then read back to host RAM
        # and copy H2D over PCIe.
        t_disk_readback = model.weight_gb / strategy.local_disk_read_bw_gb_s
        t_deserialize = (
            t_disk_readback
            + t_h2d * (1.0 - strategy.h2d_overlap_fraction)
            + model.cpu_deser_overhead_s
        )

    # 5. KV-cache block-table allocation
    t_kv_alloc = model.kv_alloc_s

    # 6. CUDA graph capture + NCCL init
    t_cuda_graph = model.cuda_graph_s * strategy.eager_cuda_graph_factor

    t_cold = t_node_prov + t_img_pull + t_weight_fetch + t_deserialize + t_kv_alloc + t_cuda_graph

    terms = {
        "t_node_prov_s": t_node_prov,
        "t_img_pull_s": t_img_pull,
        "t_weight_fetch_s": t_weight_fetch,
        "t_deserialize_s": t_deserialize,
        "t_kv_alloc_s": t_kv_alloc,
        "t_cuda_graph_s": t_cuda_graph,
    }
    dominant_term = max(terms, key=lambda k: terms[k])
    dominant_share_pct = (terms[dominant_term] / t_cold) * 100.0 if t_cold > 0 else 0.0

    return ColdStartBreakdown(
        model_id=model.model_id,
        strategy_id=strategy.strategy_id,
        strategy_name=strategy.name,
        concurrent_pods=concurrent_pods,
        weight_gb=model.weight_gb,
        weight_gib=round(model.weight_gib, 3),
        effective_fetch_bw_gb_s=round(eff_bw, 4),
        t_node_prov_s=round(t_node_prov, 3),
        t_img_pull_s=round(t_img_pull, 3),
        t_weight_fetch_s=round(t_weight_fetch, 3),
        t_deserialize_s=round(t_deserialize, 3),
        t_kv_alloc_s=round(t_kv_alloc, 3),
        t_cuda_graph_s=round(t_cuda_graph, 3),
        t_cold_s=round(t_cold, 3),
        dominant_term=dominant_term,
        dominant_share_pct=round(dominant_share_pct, 2),
        meets_autoscale_sla=t_cold <= autoscale_sla_s,
        autoscale_sla_s=autoscale_sla_s,
    )


def simulate_saffron_70b_transformation() -> dict[str, Any]:
    """Reproduce Saffron Ledger's 70B FP8 cold-start transformation (310.0 s -> 38.0 s).

    Baseline: Naive Hugging Face Hub download on warm node (310.0 s total).
    Optimised: Node-local NVMe DaemonSet cache + parallel direct-to-GPU streaming (38.0 s total).
    """
    model = MODEL_CATALOGUE["llama3_70b_fp8"]
    baseline_strat = STRATEGY_CATALOGUE["naive_hf_hub"]
    # For Saffron's exact optimised local NVMe + parallel direct-to-GPU streaming profile:
    # 72.0 GB / 6.0 GB/s = 12.0 s fetch, zero shard metadata penalty on packed single-stream
    # or pre-indexed safetensors, 4.0 s H2D + 4.0 s deserialisation = 8.0 s, 3.0 s KV, 15.0 s CUDA graph.
    optimised_strat = DistributionStrategy(
        strategy_id="saffron_nvme_direct",
        name="Saffron Optimised (Local NVMe + Parallel Direct Stream)",
        short_label="Saffron NVMe+Stream",
        per_pod_bw_gb_s=6.00,
        cluster_agg_bw_gb_s=10_000.0,
        image_pull_bw_gb_s=2.00,
        image_precached=True,
        weights_in_image=False,
        unpack_write_amp=1.0,
        h2d_overlap_fraction=0.0,
        per_shard_metadata_ms=0.0,
        contention_mode="none",
        local_disk_read_bw_gb_s=6.0,
        direct_to_gpu=True,
    )

    baseline = simulate_cold_start(model, baseline_strat, concurrent_pods=1, node_prov_s=0.0, autoscale_sla_s=45.0)
    optimised = simulate_cold_start(model, optimised_strat, concurrent_pods=1, node_prov_s=0.0, autoscale_sla_s=45.0)

    speedup = baseline.t_cold_s / optimised.t_cold_s
    reduction_pct = (1.0 - optimised.t_cold_s / baseline.t_cold_s) * 100.0

    # Also evaluate 8-replica autoscaling storm
    baseline_k8 = simulate_cold_start(model, baseline_strat, concurrent_pods=8, node_prov_s=0.0, autoscale_sla_s=45.0)
    optimised_k8 = simulate_cold_start(model, optimised_strat, concurrent_pods=8, node_prov_s=0.0, autoscale_sla_s=45.0)

    return {
        "baseline_k1": baseline.to_dict(),
        "optimised_k1": optimised.to_dict(),
        "baseline_k8": baseline_k8.to_dict(),
        "optimised_k8": optimised_k8.to_dict(),
        "speedup_k1": round(speedup, 2),
        "reduction_pct_k1": round(reduction_pct, 2),
        "speedup_k8": round(baseline_k8.t_cold_s / optimised_k8.t_cold_s, 2),
    }


def sweep_concurrent_boot_storm(
    model_id: str,
    strategy_ids: list[str],
    concurrency_levels: list[int],
    node_prov_s: float = 0.0,
    autoscale_sla_s: float = 45.0,
) -> list[ColdStartBreakdown]:
    """Sweep concurrent pod boot storms across models and strategies."""
    model = MODEL_CATALOGUE[model_id]
    results: list[ColdStartBreakdown] = []
    for sid in strategy_ids:
        strat = STRATEGY_CATALOGUE[sid]
        for k in concurrency_levels:
            results.append(
                simulate_cold_start(
                    model=model,
                    strategy=strat,
                    concurrent_pods=k,
                    node_prov_s=node_prov_s,
                    autoscale_sla_s=autoscale_sla_s,
                )
            )
    return results


def evaluate_scale_dominant_terms(
    strategy_id: str = "object_stream",
    concurrent_pods: int = 1,
    node_prov_s: float = 0.0,
) -> list[ColdStartBreakdown]:
    """Evaluate cold-start decomposition across all 5 model scales (8B to 671B MoE)."""
    strat = STRATEGY_CATALOGUE[strategy_id]
    order = ["llama3_8b_fp8", "gemma4_31b_fp8", "llama3_70b_fp8", "llama3_405b_fp8", "moe_671b_fp8"]
    return [
        simulate_cold_start(
            model=MODEL_CATALOGUE[mid],
            strategy=strat,
            concurrent_pods=concurrent_pods,
            node_prov_s=node_prov_s,
        )
        for mid in order
    ]
