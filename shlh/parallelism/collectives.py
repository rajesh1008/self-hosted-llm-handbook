"""Exact alpha-beta collective communication cost models (ring, tree, all-to-all, overlap).

Conventions:
- Bandwidths are decimal GB/s (1 GB = 10^9 bytes), matching networking and HBM datasheets.
- Binary conversions use GiB = 2^30 bytes (1 GiB = 1.073741824 GB).
- Wire bit-rates (Gb/s) divide by 8 to yield raw byte rates (GB/s); effective payload
  bandwidth accounts for protocol framing, ECC/link headers, and collective kernel overhead.
- Latencies are expressed in microseconds (us).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

BYTES_PER_GB = 1_000_000_000.0
BYTES_PER_GIB = float(1 << 30)


@dataclass(frozen=True)
class LinkSpec:
    """Interconnect fabric parameters for alpha-beta collective modelling."""

    name: str
    label: str
    alpha_us: float
    raw_unidir_gbps: float
    eff_unidir_gbps: float
    is_intra_node: bool
    wire_rate_gbit_s: float
    notes: str = ""

    @property
    def eff_unidir_gibps(self) -> float:
        """Effective unidirectional bandwidth in binary GiB/s."""
        return (self.eff_unidir_gbps * BYTES_PER_GB) / BYTES_PER_GIB

    @property
    def beta_us_per_byte(self) -> float:
        """Per-byte transfer time beta in microseconds/byte (1 / B_eff)."""
        return 1e6 / (self.eff_unidir_gbps * BYTES_PER_GB)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eff_unidir_gibps"] = round(self.eff_unidir_gibps, 4)
        d["beta_ns_per_kb"] = round(self.beta_us_per_byte * 1e6, 4)
        return d


FABRIC_PRESETS: dict[str, LinkSpec] = {
    "nvlink4_sxm": LinkSpec(
        name="nvlink4_sxm",
        label="NVLink 4.0 / NVSwitch (H100 SXM5)",
        alpha_us=2.0,
        raw_unidir_gbps=450.0,
        eff_unidir_gbps=380.0,
        is_intra_node=True,
        wire_rate_gbit_s=3600.0,
        notes="18 NVLink4 lanes x 25 GB/s unidir (900 GB/s bidir); planning bus eff ~84%.",
    ),
    "nvlink5_b200": LinkSpec(
        name="nvlink5_b200",
        label="NVLink 5.0 / NVSwitch (B200 SXM)",
        alpha_us=1.5,
        raw_unidir_gbps=900.0,
        eff_unidir_gbps=760.0,
        is_intra_node=True,
        wire_rate_gbit_s=7200.0,
        notes="18 NVLink5 lanes x 50 GB/s unidir (1,800 GB/s bidir); planning bus eff ~84%.",
    ),
    "pcie5_x16": LinkSpec(
        name="pcie5_x16",
        label="PCIe Gen 5 x16 (root-complex/switch)",
        alpha_us=6.0,
        raw_unidir_gbps=63.0,
        eff_unidir_gbps=50.0,
        is_intra_node=True,
        wire_rate_gbit_s=504.0,
        notes="64 GT/s x16 with 128b/130b encoding (~63 GB/s raw unidir); ~50 GB/s effective.",
    ),
    "ib_ndr_400": LinkSpec(
        name="ib_ndr_400",
        label="InfiniBand NDR 400 Gb/s (RDMA)",
        alpha_us=12.0,
        raw_unidir_gbps=50.0,
        eff_unidir_gbps=44.0,
        is_intra_node=False,
        wire_rate_gbit_s=400.0,
        notes="400 Gb/s = 50.0 GB/s wire; GPUDirect RDMA ~44 GB/s payload, ~12 us collective hop.",
    ),
    "roce_400g": LinkSpec(
        name="roce_400g",
        label="400 GbE RoCEv2 (RDMA over Ethernet)",
        alpha_us=18.0,
        raw_unidir_gbps=50.0,
        eff_unidir_gbps=40.0,
        is_intra_node=False,
        wire_rate_gbit_s=400.0,
        notes="400 GbE with PFC/ECN; slightly higher switch/NIC latency than native IB NDR.",
    ),
    "eth_100g_tcp": LinkSpec(
        name="eth_100g_tcp",
        label="100 GbE TCP/IP (no RDMA)",
        alpha_us=65.0,
        raw_unidir_gbps=12.5,
        eff_unidir_gbps=9.5,
        is_intra_node=False,
        wire_rate_gbit_s=100.0,
        notes="100 Gb/s = 12.5 GB/s wire; kernel TCP stack + host bounce buffer ~65 us/hop.",
    ),
    "eth_25g_tcp": LinkSpec(
        name="eth_25g_tcp",
        label="25 GbE TCP/IP (no RDMA)",
        alpha_us=85.0,
        raw_unidir_gbps=3.125,
        eff_unidir_gbps=2.4,
        is_intra_node=False,
        wire_rate_gbit_s=25.0,
        notes="25 Gb/s = 3.125 GB/s wire; standard enterprise rack Ethernet without RDMA.",
    ),
}


@dataclass(frozen=True)
class CollectiveCost:
    """Exact alpha-beta analytical cost breakdown for a collective or P2P operation."""

    primitive: str
    algorithm: str
    ranks: int
    message_bytes: float
    link_name: str
    steps: int
    per_rank_bytes_sent: float
    total_cluster_bytes: float
    latency_term_us: float
    bandwidth_term_us: float
    total_us: float
    algbw_gbps: float
    busbw_gbps: float
    regime: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_inputs(ranks: int, message_bytes: float) -> None:
    if ranks < 1:
        raise ValueError(f"ranks must be >= 1, got {ranks}")
    if message_bytes < 0:
        raise ValueError(f"message_bytes must be >= 0, got {message_bytes}")


def _classify_regime(latency_us: float, bandwidth_us: float) -> str:
    total = latency_us + bandwidth_us
    if total <= 0.0:
        return "zero"
    lat_share = latency_us / total
    if lat_share >= 0.70:
        return "latency_bound"
    if lat_share <= 0.30:
        return "bandwidth_bound"
    return "balanced"


def p2p_cost(message_bytes: float, link: LinkSpec, hops: int = 1) -> CollectiveCost:
    """Point-to-point Send/Recv cost across one or more sequential pipeline boundaries."""
    if message_bytes < 0:
        raise ValueError(f"message_bytes must be >= 0, got {message_bytes}")
    if hops < 0:
        raise ValueError(f"hops must be >= 0, got {hops}")
    if hops == 0 or message_bytes == 0.0:
        return CollectiveCost(
            primitive="p2p",
            algorithm="direct",
            ranks=hops + 1,
            message_bytes=float(message_bytes),
            link_name=link.name,
            steps=hops,
            per_rank_bytes_sent=0.0,
            total_cluster_bytes=0.0,
            latency_term_us=0.0,
            bandwidth_term_us=0.0,
            total_us=0.0,
            algbw_gbps=0.0,
            busbw_gbps=0.0,
            regime="zero",
        )
    lat_us = hops * link.alpha_us
    bw_us = hops * message_bytes * link.beta_us_per_byte
    total_us = lat_us + bw_us
    algbw = (message_bytes / (total_us * 1e-6)) / BYTES_PER_GB if total_us > 0 else 0.0
    busbw = (hops * message_bytes / (total_us * 1e-6)) / BYTES_PER_GB if total_us > 0 else 0.0
    return CollectiveCost(
        primitive="p2p",
        algorithm="direct",
        ranks=hops + 1,
        message_bytes=float(message_bytes),
        link_name=link.name,
        steps=hops,
        per_rank_bytes_sent=float(message_bytes),
        total_cluster_bytes=float(hops * message_bytes),
        latency_term_us=lat_us,
        bandwidth_term_us=bw_us,
        total_us=total_us,
        algbw_gbps=algbw,
        busbw_gbps=busbw,
        regime=_classify_regime(lat_us, bw_us),
    )


def reduce_scatter_cost(
    ranks: int,
    message_bytes: float,
    link: LinkSpec,
    algorithm: str = "ring",
) -> CollectiveCost:
    """Reduce-Scatter across P ranks: input M bytes/rank, output M/P reduced bytes/rank."""
    _validate_inputs(ranks, message_bytes)
    if ranks == 1 or message_bytes == 0.0:
        return CollectiveCost(
            primitive="reduce_scatter",
            algorithm=algorithm,
            ranks=ranks,
            message_bytes=float(message_bytes),
            link_name=link.name,
            steps=0,
            per_rank_bytes_sent=0.0,
            total_cluster_bytes=0.0,
            latency_term_us=0.0,
            bandwidth_term_us=0.0,
            total_us=0.0,
            algbw_gbps=0.0,
            busbw_gbps=0.0,
            regime="zero",
        )

    factor = (ranks - 1) / ranks
    per_rank_bytes = factor * message_bytes
    if algorithm == "ring":
        steps = ranks - 1
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    elif algorithm == "rabenseifner":
        steps = math.ceil(math.log2(ranks))
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    else:
        raise ValueError(f"Unsupported reduce_scatter algorithm: {algorithm}")

    total_us = lat_us + bw_us
    algbw = (message_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    busbw = (per_rank_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    return CollectiveCost(
        primitive="reduce_scatter",
        algorithm=algorithm,
        ranks=ranks,
        message_bytes=float(message_bytes),
        link_name=link.name,
        steps=steps,
        per_rank_bytes_sent=per_rank_bytes,
        total_cluster_bytes=ranks * per_rank_bytes,
        latency_term_us=lat_us,
        bandwidth_term_us=bw_us,
        total_us=total_us,
        algbw_gbps=algbw,
        busbw_gbps=busbw,
        regime=_classify_regime(lat_us, bw_us),
    )


def all_gather_cost(
    ranks: int,
    message_bytes: float,
    link: LinkSpec,
    algorithm: str = "ring",
) -> CollectiveCost:
    """All-Gather across P ranks: input M/P bytes/rank, output M gathered bytes/rank."""
    _validate_inputs(ranks, message_bytes)
    if ranks == 1 or message_bytes == 0.0:
        return CollectiveCost(
            primitive="all_gather",
            algorithm=algorithm,
            ranks=ranks,
            message_bytes=float(message_bytes),
            link_name=link.name,
            steps=0,
            per_rank_bytes_sent=0.0,
            total_cluster_bytes=0.0,
            latency_term_us=0.0,
            bandwidth_term_us=0.0,
            total_us=0.0,
            algbw_gbps=0.0,
            busbw_gbps=0.0,
            regime="zero",
        )

    factor = (ranks - 1) / ranks
    per_rank_bytes = factor * message_bytes
    if algorithm == "ring":
        steps = ranks - 1
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    elif algorithm == "rabenseifner":
        steps = math.ceil(math.log2(ranks))
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    else:
        raise ValueError(f"Unsupported all_gather algorithm: {algorithm}")

    total_us = lat_us + bw_us
    algbw = (message_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    busbw = (per_rank_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    return CollectiveCost(
        primitive="all_gather",
        algorithm=algorithm,
        ranks=ranks,
        message_bytes=float(message_bytes),
        link_name=link.name,
        steps=steps,
        per_rank_bytes_sent=per_rank_bytes,
        total_cluster_bytes=ranks * per_rank_bytes,
        latency_term_us=lat_us,
        bandwidth_term_us=bw_us,
        total_us=total_us,
        algbw_gbps=algbw,
        busbw_gbps=busbw,
        regime=_classify_regime(lat_us, bw_us),
    )


def all_reduce_cost(
    ranks: int,
    message_bytes: float,
    link: LinkSpec,
    algorithm: str = "ring",
) -> CollectiveCost:
    """All-Reduce across P ranks for message size M bytes.

    Algorithms:
    - 'ring': 2*(P-1)*alpha + 2*((P-1)/P)*M*beta (bandwidth-optimal on ring topologies).
    - 'tree_binomial': 2*ceil(log2(P))*(alpha + M*beta) (unpipelined reduce + broadcast tree;
      optimal for small messages when latency dominates).
    - 'rabenseifner': 2*ceil(log2(P))*alpha + 2*((P-1)/P)*M*beta (recursive halving-doubling
      / NCCL double-binary-tree lower bound on switched fabrics).
    - 'auto': chooses the faster of 'ring' and 'tree_binomial' (classic topology-agnostic selector).
    """
    _validate_inputs(ranks, message_bytes)
    if ranks == 1 or message_bytes == 0.0:
        return CollectiveCost(
            primitive="all_reduce",
            algorithm=algorithm,
            ranks=ranks,
            message_bytes=float(message_bytes),
            link_name=link.name,
            steps=0,
            per_rank_bytes_sent=0.0,
            total_cluster_bytes=0.0,
            latency_term_us=0.0,
            bandwidth_term_us=0.0,
            total_us=0.0,
            algbw_gbps=0.0,
            busbw_gbps=0.0,
            regime="zero",
        )

    if algorithm == "auto":
        c_ring = all_reduce_cost(ranks, message_bytes, link, algorithm="ring")
        c_tree = all_reduce_cost(ranks, message_bytes, link, algorithm="tree_binomial")
        return c_tree if c_tree.total_us < c_ring.total_us else c_ring

    log2_p = math.ceil(math.log2(ranks))
    bus_factor = 2.0 * (ranks - 1) / ranks
    if algorithm == "ring":
        steps = 2 * (ranks - 1)
        per_rank_bytes = bus_factor * message_bytes
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    elif algorithm == "tree_binomial":
        steps = 2 * log2_p
        per_rank_bytes = float(steps) * message_bytes
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    elif algorithm == "rabenseifner":
        steps = 2 * log2_p
        per_rank_bytes = bus_factor * message_bytes
        lat_us = steps * link.alpha_us
        bw_us = per_rank_bytes * link.beta_us_per_byte
    else:
        raise ValueError(f"Unsupported all_reduce algorithm: {algorithm}")

    total_us = lat_us + bw_us
    algbw = (message_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    # NCCL convention: busbw = 2*(P-1)/P * algbw regardless of algorithm
    busbw = bus_factor * algbw
    return CollectiveCost(
        primitive="all_reduce",
        algorithm=algorithm,
        ranks=ranks,
        message_bytes=float(message_bytes),
        link_name=link.name,
        steps=steps,
        per_rank_bytes_sent=per_rank_bytes,
        total_cluster_bytes=ranks * per_rank_bytes,
        latency_term_us=lat_us,
        bandwidth_term_us=bw_us,
        total_us=total_us,
        algbw_gbps=algbw,
        busbw_gbps=busbw,
        regime=_classify_regime(lat_us, bw_us),
    )


def all_to_all_cost(
    ranks: int,
    message_bytes: float,
    link: LinkSpec,
    imbalance_factor: float = 1.0,
) -> CollectiveCost:
    """All-to-All across P ranks: each rank exchanges M total bytes split across P peers.

    imbalance_factor >= 1.0 models MoE hot-expert routing skew on the straggler rank.
    """
    _validate_inputs(ranks, message_bytes)
    if imbalance_factor < 1.0:
        raise ValueError(f"imbalance_factor must be >= 1.0, got {imbalance_factor}")
    if ranks == 1 or message_bytes == 0.0:
        return CollectiveCost(
            primitive="all_to_all",
            algorithm="pairwise",
            ranks=ranks,
            message_bytes=float(message_bytes),
            link_name=link.name,
            steps=0,
            per_rank_bytes_sent=0.0,
            total_cluster_bytes=0.0,
            latency_term_us=0.0,
            bandwidth_term_us=0.0,
            total_us=0.0,
            algbw_gbps=0.0,
            busbw_gbps=0.0,
            regime="zero",
        )

    steps = ranks - 1
    base_bytes = ((ranks - 1) / ranks) * message_bytes
    straggler_bytes = imbalance_factor * base_bytes
    lat_us = steps * link.alpha_us
    bw_us = straggler_bytes * link.beta_us_per_byte
    total_us = lat_us + bw_us
    algbw = (message_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    busbw = (base_bytes / (total_us * 1e-6)) / BYTES_PER_GB
    return CollectiveCost(
        primitive="all_to_all",
        algorithm="pairwise",
        ranks=ranks,
        message_bytes=float(message_bytes),
        link_name=link.name,
        steps=steps,
        per_rank_bytes_sent=straggler_bytes,
        total_cluster_bytes=ranks * base_bytes,
        latency_term_us=lat_us,
        bandwidth_term_us=bw_us,
        total_us=total_us,
        algbw_gbps=algbw,
        busbw_gbps=busbw,
        regime=_classify_regime(lat_us, bw_us),
    )


def ring_vs_tree_crossover_bytes(ranks: int, link: LinkSpec) -> float:
    """Exact message size M* (bytes) where ring All-Reduce equals unpipelined binomial tree.

    For M < M*, binomial tree wins (fewer startup steps).
    For M > M*, ring wins (lower per-rank bandwidth factor 2*(P-1)/P < 2*ceil(log2(P))).
    Returns 0.0 for P <= 2 (identical step counts).
    """
    if ranks < 1:
        raise ValueError(f"ranks must be >= 1, got {ranks}")
    if ranks <= 2:
        return 0.0
    log2_p = math.ceil(math.log2(ranks))
    numerator = (ranks - 1 - log2_p) * link.alpha_us
    denominator = (log2_p - (ranks - 1) / ranks) * link.beta_us_per_byte
    if numerator <= 0.0 or denominator <= 0.0:
        return 0.0
    return numerator / denominator


def overlap_step_time_us(
    compute_us: float,
    comm_us: float,
    overlap_efficiency: float = 0.0,
) -> dict[str, float]:
    """Communication-computation overlap model.

    overlap_efficiency eta in [0, 1] is the fraction of compute time able to run
    concurrently with communication:
        T_exposed = max(0, T_comm - eta * T_comp)
        T_step    = T_comp + T_exposed

    Special cases:
    - eta = 0.0 (serial): T_step = T_comp + T_comm
    - eta = 1.0 (ideal):  T_step = max(T_comp, T_comm)
    """
    if compute_us < 0 or comm_us < 0:
        raise ValueError("compute_us and comm_us must be non-negative")
    if not (0.0 <= overlap_efficiency <= 1.0):
        raise ValueError(f"overlap_efficiency must be in [0, 1], got {overlap_efficiency}")
    hidden_us = min(comm_us, overlap_efficiency * compute_us)
    exposed_us = comm_us - hidden_us
    step_us = compute_us + exposed_us
    comm_overhead_pct = (exposed_us / step_us * 100.0) if step_us > 0 else 0.0
    return {
        "compute_us": compute_us,
        "comm_us": comm_us,
        "hidden_comm_us": hidden_us,
        "exposed_comm_us": exposed_us,
        "step_us": step_us,
        "comm_overhead_pct": comm_overhead_pct,
        "fully_hidden": float(exposed_us == 0.0),
    }
