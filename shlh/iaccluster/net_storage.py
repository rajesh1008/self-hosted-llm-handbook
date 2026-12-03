"""Multi-tier networking (VPC/CNI/RDMA/InfiniBand/EFA/RoCEv2) and storage
(local NVMe RAID-0, parallel POSIX, block CSI, object store) sizing planner.

Strictly separates decimal SI units (GB = 10^9 B, Gbps = 10^9 bit/s) from binary IEC
units (GiB = 2^30 B, TiB = 2^40 B) and bits from bytes throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Dict


DECIMAL_GB = 1_000_000_000.0
BINARY_GIB = float(1024 ** 3)  # 1,073,741,824 bytes


def decimal_gb_to_binary_gib(gb: float) -> float:
    return (gb * DECIMAL_GB) / BINARY_GIB


def binary_gib_to_decimal_gb(gib: float) -> float:
    return (gib * BINARY_GIB) / DECIMAL_GB


def gbps_to_gb_per_s(gbps: float) -> float:
    """Convert gigabits per second (10^9 bit/s) to decimal gigabytes per second (10^9 B/s)."""
    return gbps / 8.0


def gbps_to_gib_per_s(gbps: float) -> float:
    """Convert gigabits per second (10^9 bit/s) to binary gibibytes per second (2^30 B/s)."""
    return decimal_gb_to_binary_gib(gbps / 8.0)


@dataclass(frozen=True)
class FabricSpec:
    fabric_id: str
    display_name: str
    line_rate_gbps: float           # per-NIC or aggregate inter-node link rate in Gbps (10^9 bit/s)
    effective_efficiency: float     # fraction of line rate achieved on large GPU payloads (0..1)
    base_latency_us: float          # one-way wire + stack latency in microseconds
    rdma_enabled: bool
    host_cpu_overhead_pct: float    # approximate host CPU consumption at saturation


FABRICS: Dict[str, FabricSpec] = {
    "vpc_tcp_25g": FabricSpec(
        fabric_id="vpc_tcp_25g",
        display_name="Standard VPC CNI TCP (25 Gbps)",
        line_rate_gbps=25.0,
        effective_efficiency=0.72,
        base_latency_us=85.0,
        rdma_enabled=False,
        host_cpu_overhead_pct=42.0,
    ),
    "vpc_tcp_100g": FabricSpec(
        fabric_id="vpc_tcp_100g",
        display_name="Enhanced VPC CNI TCP (100 Gbps)",
        line_rate_gbps=100.0,
        effective_efficiency=0.76,
        base_latency_us=55.0,
        rdma_enabled=False,
        host_cpu_overhead_pct=65.0,
    ),
    "aws_efav3_400g": FabricSpec(
        fabric_id="aws_efav3_400g",
        display_name="AWS EFAv3 SRD (single 400 Gbps NIC)",
        line_rate_gbps=400.0,
        effective_efficiency=0.84,
        base_latency_us=14.0,
        rdma_enabled=True,
        host_cpu_overhead_pct=6.0,
    ),
    "rocev2_400g": FabricSpec(
        fabric_id="rocev2_400g",
        display_name="RoCEv2 GPUDirect RDMA (single 400 Gbps NIC)",
        line_rate_gbps=400.0,
        effective_efficiency=0.88,
        base_latency_us=6.5,
        rdma_enabled=True,
        host_cpu_overhead_pct=3.5,
    ),
    "ib_ndr_400g": FabricSpec(
        fabric_id="ib_ndr_400g",
        display_name="InfiniBand NDR GPUDirect RDMA (single 400 Gbps rail)",
        line_rate_gbps=400.0,
        effective_efficiency=0.92,
        base_latency_us=2.8,
        rdma_enabled=True,
        host_cpu_overhead_pct=2.0,
    ),
    "ib_ndr_8rail_3200g": FabricSpec(
        fabric_id="ib_ndr_8rail_3200g",
        display_name="InfiniBand NDR 8-Rail Node Aggregate (3,200 Gbps)",
        line_rate_gbps=3200.0,
        effective_efficiency=0.90,
        base_latency_us=3.5,
        rdma_enabled=True,
        host_cpu_overhead_pct=4.0,
    ),
}


@dataclass(frozen=True)
class StorageTierSpec:
    tier_id: str
    display_name: str
    per_node_read_gb_s: float       # decimal GB/s sustained sequential read for one node
    cluster_aggregate_gb_s: float   # decimal GB/s cap shared across concurrent cold-starting pods
    access_mode: str                # Local / RWO / RWX / Object
    ephemeral: bool


STORAGE_TIERS: Dict[str, StorageTierSpec] = {
    "nvme_raid0_8x": StorageTierSpec(
        tier_id="nvme_raid0_8x",
        display_name="Local 8x NVMe RAID-0 Scratch (node-local)",
        per_node_read_gb_s=28.0,
        cluster_aggregate_gb_s=280.0,   # scales linearly across nodes (e.g. 10 nodes = 280 GB/s)
        access_mode="Local",
        ephemeral=True,
    ),
    "parallel_fs_lustre": StorageTierSpec(
        tier_id="parallel_fs_lustre",
        display_name="Parallel POSIX FS (FSx Lustre / Managed Lustre / Weka)",
        per_node_read_gb_s=12.0,
        cluster_aggregate_gb_s=40.0,    # 20 TB @ 2,000 MB/s per TB or provisioned 40 GB/s pool
        access_mode="RWX",
        ephemeral=False,
    ),
    "object_s3_streamer": StorageTierSpec(
        tier_id="object_s3_streamer",
        display_name="Object Store Direct Stream (S3/GCS + 100G NIC)",
        per_node_read_gb_s=8.5,
        cluster_aggregate_gb_s=80.0,
        access_mode="Object",
        ephemeral=False,
    ),
    "block_csi_gp3": StorageTierSpec(
        tier_id="block_csi_gp3",
        display_name="Block CSI Volume (EBS gp3 / PD Balanced, RWO)",
        per_node_read_gb_s=1.0,         # 1,000 MB/s max throughput per gp3 volume
        cluster_aggregate_gb_s=10.0,
        access_mode="RWO",
        ephemeral=False,
    ),
}


@dataclass(frozen=True)
class TransferEstimate:
    fabric_id: str
    payload_gb: float
    payload_gib: float
    effective_gb_per_s: float
    effective_gib_per_s: float
    transfer_time_ms: float
    rdma_enabled: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ColdStartEstimate:
    tier_id: str
    model_size_gb: float
    model_size_gib: float
    concurrent_pods: int
    effective_per_pod_gb_s: float
    weight_load_seconds: float
    engine_init_overhead_seconds: float
    total_ready_seconds: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CIDRPlan:
    cni_mode: str
    num_nodes: int
    max_pods_per_node: int
    service_count: int
    node_ips_required: int
    pod_ips_required: int
    total_vpc_routable_ips_required: int
    recommended_vpc_prefix: int
    vpc_usable_ips: int
    fits_slash_24: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_kv_transfer(
    payload_gb: float,
    fabric: FabricSpec,
) -> TransferEstimate:
    """Estimate disaggregated prefill->decode KV-cache transfer time over a fabric."""
    if payload_gb <= 0:
        raise ValueError("payload_gb must be positive")
    eff_gb_s = gbps_to_gb_per_s(fabric.line_rate_gbps) * fabric.effective_efficiency
    eff_gib_s = decimal_gb_to_binary_gib(eff_gb_s)
    transfer_ms = (payload_gb / eff_gb_s) * 1000.0 + (fabric.base_latency_us / 1000.0)
    return TransferEstimate(
        fabric_id=fabric.fabric_id,
        payload_gb=round(payload_gb, 4),
        payload_gib=round(decimal_gb_to_binary_gib(payload_gb), 4),
        effective_gb_per_s=round(eff_gb_s, 3),
        effective_gib_per_s=round(eff_gib_s, 3),
        transfer_time_ms=round(transfer_ms, 3),
        rdma_enabled=fabric.rdma_enabled,
    )


def estimate_allreduce_step(
    tensor_parallel_degree: int,
    batch_tokens: int,
    hidden_dim: int,
    element_bytes: int,
    fabric: FabricSpec,
    layers_per_forward: int = 1,
) -> Dict[str, float]:
    """Ring AllReduce communication volume and lower-bound time across inter-node fabric.

    Ring AllReduce transmits V = 2 * ((P - 1) / P) * M bytes per collective per rank,
    where M = batch_tokens * hidden_dim * element_bytes. Each transformer decoder layer
    performs 2 AllReduces (attention output + MLP output).
    """
    if tensor_parallel_degree < 2:
        raise ValueError("tensor_parallel_degree must be >= 2")
    if batch_tokens <= 0 or hidden_dim <= 0 or element_bytes <= 0 or layers_per_forward <= 0:
        raise ValueError("batch_tokens, hidden_dim, element_bytes, layers_per_forward must be positive")

    payload_bytes = batch_tokens * hidden_dim * element_bytes
    ring_factor = 2.0 * (tensor_parallel_degree - 1) / tensor_parallel_degree
    bytes_per_allreduce = ring_factor * payload_bytes
    collectives = 2 * layers_per_forward
    total_bytes = bytes_per_allreduce * collectives

    eff_bytes_per_s = gbps_to_gb_per_s(fabric.line_rate_gbps) * fabric.effective_efficiency * DECIMAL_GB
    # Ring steps = 2 * (P - 1) latency hops per AllReduce
    lat_ms_per_ar = (2.0 * (tensor_parallel_degree - 1) * fabric.base_latency_us) / 1000.0
    bw_ms_per_ar = (bytes_per_allreduce / eff_bytes_per_s) * 1000.0
    total_ms = collectives * (lat_ms_per_ar + bw_ms_per_ar)

    return {
        "payload_mb_per_collective": round(payload_bytes / 1e6, 4),
        "ring_volume_mb_per_collective": round(bytes_per_allreduce / 1e6, 4),
        "total_ring_volume_mb": round(total_bytes / 1e6, 4),
        "latency_component_ms": round(collectives * lat_ms_per_ar, 4),
        "bandwidth_component_ms": round(collectives * bw_ms_per_ar, 4),
        "total_comm_ms": round(total_ms, 4),
    }


def estimate_model_cold_start(
    model_size_gb: float,
    tier: StorageTierSpec,
    concurrent_pods: int = 1,
    engine_init_overhead_seconds: float = 18.0,
) -> ColdStartEstimate:
    """Estimate model weight load and pod readiness time under concurrent scale-out."""
    if model_size_gb <= 0:
        raise ValueError("model_size_gb must be positive")
    if concurrent_pods <= 0:
        raise ValueError("concurrent_pods must be positive")

    if tier.access_mode == "Local":
        # Node-local NVMe scales per node without shared bottleneck
        eff_per_pod = tier.per_node_read_gb_s
    else:
        eff_per_pod = min(
            tier.per_node_read_gb_s,
            tier.cluster_aggregate_gb_s / concurrent_pods,
        )

    load_s = model_size_gb / eff_per_pod
    total_s = load_s + engine_init_overhead_seconds

    return ColdStartEstimate(
        tier_id=tier.tier_id,
        model_size_gb=round(model_size_gb, 3),
        model_size_gib=round(decimal_gb_to_binary_gib(model_size_gb), 3),
        concurrent_pods=concurrent_pods,
        effective_per_pod_gb_s=round(eff_per_pod, 3),
        weight_load_seconds=round(load_s, 2),
        engine_init_overhead_seconds=engine_init_overhead_seconds,
        total_ready_seconds=round(total_s, 2),
    )


def raid0_annual_failure_prob(num_drives: int, single_drive_afr: float = 0.008) -> float:
    """Probability that at least one drive in a RAID-0 stripe fails within one year.

    P(array failure) = 1 - (1 - AFR)^k assuming independent drive failures.
    """
    if num_drives <= 0:
        raise ValueError("num_drives must be positive")
    if not (0.0 <= single_drive_afr <= 1.0):
        raise ValueError("single_drive_afr must be in [0, 1]")
    return round(1.0 - (1.0 - single_drive_afr) ** num_drives, 6)


def plan_vpc_cidr(
    cni_mode: str,
    num_nodes: int,
    max_pods_per_node: int,
    service_count: int = 128,
    headroom_factor: float = 1.5,
) -> CIDRPlan:
    """Size IPv4 VPC subnet allocation for AWS VPC CNI (routable pod IPs) vs overlay CNI.

    - `vpc_routable` (AWS VPC CNI / Azure CNI Node Subnet): every pod consumes a VPC IP,
      plus 1 IP per node + 5 cloud-reserved IPs per subnet (3 AZs = 15 reserved).
    - `overlay` (Cilium eBPF overlay / Calico VXLAN / Azure CNI Overlay): only nodes and
      load balancers consume VPC IPs; pods draw from a non-routable cluster pool (e.g. 100.64.0.0/16).
    """
    if num_nodes <= 0 or max_pods_per_node <= 0:
        raise ValueError("num_nodes and max_pods_per_node must be positive")
    if cni_mode not in ("vpc_routable", "overlay"):
        raise ValueError("cni_mode must be 'vpc_routable' or 'overlay'")

    node_ips = math.ceil(num_nodes * headroom_factor) + 15  # 3 AZs x 5 reserved + surge
    pod_ips = math.ceil(num_nodes * max_pods_per_node * headroom_factor)

    if cni_mode == "vpc_routable":
        total_vpc = node_ips + pod_ips + math.ceil(service_count * 0.25)
    else:
        total_vpc = node_ips + math.ceil(service_count * 0.25)

    # Find smallest IPv4 prefix /p such that (2^(32-p) - 5) >= total_vpc
    prefix = 28
    usable = 11
    for p in range(28, 15, -1):
        cap = (1 << (32 - p)) - 5
        if cap >= total_vpc:
            prefix = p
            usable = cap
            break

    return CIDRPlan(
        cni_mode=cni_mode,
        num_nodes=num_nodes,
        max_pods_per_node=max_pods_per_node,
        service_count=service_count,
        node_ips_required=node_ips,
        pod_ips_required=pod_ips,
        total_vpc_routable_ips_required=total_vpc,
        recommended_vpc_prefix=prefix,
        vpc_usable_ips=usable,
        fits_slash_24=(total_vpc <= 251),
    )
