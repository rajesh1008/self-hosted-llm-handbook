"""Failure blast-radius, watchdog timeout, and cluster availability calculus across DP/TP/PP layouts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict

HOURS_PER_YEAR = 8760.0
MINUTES_PER_YEAR = HOURS_PER_YEAR * 60.0


@dataclass(frozen=True)
class FailureModelParams:
    """Synthetic but realistic annualised failure-rate parameters for GPU cluster components.

    All failure rates are expressed as Annualised Failure Rate (AFR = expected fault events
    per component per year, including hardware Xid 79/94/95 hangs, ECC uncorrectable errors,
    NVLink flaps, NIC link resets, and kernel/node reboots requiring replica recovery).
    """

    gpu_afr: float = 0.08  # 8% per GPU-year (~1 fault per 12.5 GPU-years, incl. Xid hangs)
    nic_afr: float = 0.04  # 4% per active RDMA NIC-year
    node_afr: float = 0.12  # 12% per host OS / PSU / chassis-year
    fabric_switch_afr: float = 0.02  # 2% per top-of-rack / spine switch event-year (correlated)
    watchdog_detect_s: float = 90.0  # tuned TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC + probe
    drain_and_evict_s: float = 25.0  # graceful pod termination / LWS RecreateGroupOnPodRestart
    cold_start_s: float = 52.0  # weight load + CUDA graph capture + readiness probe
    node_recovery_s: float = 900.0  # 15 min automated host reboot / replacement + pod reload
    fabric_recovery_s: float = 1200.0  # 20 min switch failover / link recovery

    @property
    def replica_mttr_hours(self) -> float:
        return (self.watchdog_detect_s + self.drain_and_evict_s + self.cold_start_s) / 3600.0

    @property
    def node_mttr_hours(self) -> float:
        return (self.watchdog_detect_s + self.node_recovery_s + self.cold_start_s) / 3600.0

    @property
    def fabric_mttr_hours(self) -> float:
        return self.fabric_recovery_s / 3600.0


@dataclass(frozen=True)
class ClusterLayout:
    """Parallelism placement across nodes and GPUs."""

    name: str
    nodes: int
    gpus_per_node: int
    dp: int
    tp: int
    pp: int
    active_nics_per_cross_node_replica: int = 4

    def __post_init__(self) -> None:
        total = self.nodes * self.gpus_per_node
        assigned = self.dp * self.tp * self.pp
        if total != assigned:
            raise ValueError(
                f"Layout {self.name!r}: nodes*gpus_per_node ({total}) must equal dp*tp*pp ({assigned})."
            )
        if self.nodes < 1 or self.gpus_per_node < 1 or self.dp < 1 or self.tp < 1 or self.pp < 1:
            raise ValueError("All cluster dimensions and parallelism degrees must be >= 1.")

    @property
    def total_gpus(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def gpus_per_replica(self) -> int:
        return self.tp * self.pp

    @property
    def nodes_per_replica(self) -> int:
        return math.ceil(self.gpus_per_replica / self.gpus_per_node)

    @property
    def is_cross_node_replica(self) -> bool:
        return self.gpus_per_replica > self.gpus_per_node

    @property
    def replicas_per_node(self) -> int:
        if self.is_cross_node_replica:
            return 1
        return self.gpus_per_node // self.gpus_per_replica


@dataclass(frozen=True)
class ReliabilityReport:
    """Blast radius, MTBF, MTTR, and availability metrics for a distributed serving layout."""

    layout_name: str
    nodes: int
    gpus_per_node: int
    dp: int
    tp: int
    pp: int
    gpus_per_replica: int
    nodes_per_replica: int
    single_gpu_blast_radius: float  # fraction of cluster capacity lost on 1 GPU fault
    single_node_blast_radius: float  # fraction of cluster capacity lost on 1 node fault
    single_nic_blast_radius: float  # fraction lost on 1 RDMA NIC fault (0 if intra-node only)
    replica_mtbf_hours: float
    replica_mttr_minutes: float
    single_replica_availability: float
    cluster_full_outage_prob: float
    cluster_availability: float
    expected_annual_full_outage_minutes: float
    expected_annual_degraded_hours: float
    survives_single_gpu_fault: bool
    survives_single_node_fault: bool

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["single_gpu_blast_radius"] = round(self.single_gpu_blast_radius, 4)
        d["single_node_blast_radius"] = round(self.single_node_blast_radius, 4)
        d["single_nic_blast_radius"] = round(self.single_nic_blast_radius, 4)
        d["replica_mtbf_hours"] = round(self.replica_mtbf_hours, 1)
        d["replica_mttr_minutes"] = round(self.replica_mttr_minutes, 2)
        d["single_replica_availability"] = round(self.single_replica_availability, 6)
        d["cluster_full_outage_prob"] = round(self.cluster_full_outage_prob, 8)
        d["cluster_availability"] = round(self.cluster_availability, 6)
        d["expected_annual_full_outage_minutes"] = round(self.expected_annual_full_outage_minutes, 2)
        d["expected_annual_degraded_hours"] = round(self.expected_annual_degraded_hours, 3)
        return d


def evaluate_cluster_reliability(
    layout: ClusterLayout,
    params: FailureModelParams = FailureModelParams(),
) -> ReliabilityReport:
    """Compute blast radius and steady-state availability for a DP/TP/PP layout.

    Explicitly separates:
    1. Independent replica faults (GPU Xid hang / ECC / cross-node NIC flap), which
       bring down 1 replica (blast radius = 1 / DP).
    2. Node-correlated faults (host kernel panic / PSU / chassis), which simultaneously
       bring down every replica touching that node (crucial for single-node DP=2, TP=4,
       where a GPU fault kills 50% capacity while a node fault still kills 100%!).
    3. Fabric-correlated faults (cross-node switch outage), applicable only when replicas
       span multiple nodes.
    """
    r_gpu = layout.gpus_per_replica
    r_nodes = layout.nodes_per_replica
    cross_node = layout.is_cross_node_replica
    active_nics = layout.active_nics_per_cross_node_replica if cross_node else 0

    single_gpu_br = 1.0 / layout.dp
    single_nic_br = (1.0 / layout.dp) if cross_node else 0.0
    if cross_node:
        # Each node belongs to at least one multi-node replica; with symmetric placement
        # a single node fault kills ceil(dp / (nodes / r_nodes)) = 1 replica when disjoint,
        # or all replicas if nodes == r_nodes.
        disjoint_node_groups = max(1, layout.nodes // r_nodes)
        single_node_br = 1.0 / disjoint_node_groups
    else:
        single_node_br = min(1.0, layout.replicas_per_node / layout.dp)

    # Convert AFR (events/year) to hourly failure rates lambda (events/hour)
    lam_gpu = params.gpu_afr / HOURS_PER_YEAR
    lam_nic = params.nic_afr / HOURS_PER_YEAR
    lam_node = params.node_afr / HOURS_PER_YEAR
    lam_fabric = params.fabric_switch_afr / HOURS_PER_YEAR

    # Replica independent failure rate (GPU + NIC) and total replica failure rate (incl. host nodes)
    lam_rep_indep = r_gpu * lam_gpu + active_nics * lam_nic
    lam_rep_total = lam_rep_indep + r_nodes * lam_node + (lam_fabric if cross_node else 0.0)
    replica_mtbf_h = 1.0 / lam_rep_total

    # Steady-state unavailability of a single replica
    u_rep_indep = (lam_rep_indep * params.replica_mttr_hours) / (1.0 + lam_rep_indep * params.replica_mttr_hours)
    u_node = (lam_node * params.node_mttr_hours) / (1.0 + lam_node * params.node_mttr_hours)
    u_fabric = (lam_fabric * params.fabric_mttr_hours) / (1.0 + lam_fabric * params.fabric_mttr_hours) if cross_node else 0.0

    # Combined single-replica unavailability (1 - product of component availabilities)
    a_single_rep = (1.0 - u_rep_indep) * ((1.0 - u_node) ** r_nodes) * (1.0 - u_fabric)

    # Cluster full-outage probability (all DP replicas simultaneously unavailable)
    if not cross_node:
        # Each physical node holds `replicas_per_node` replicas.
        # A node is completely down if the host dies OR all replicas on that node suffer independent faults.
        u_all_reps_on_node = u_node + (1.0 - u_node) * (u_rep_indep ** layout.replicas_per_node)
        # Cluster suffers full outage iff ALL physical nodes are simultaneously down
        u_cluster_full = u_all_reps_on_node ** layout.nodes
    else:
        # Cross-node replicas: divide cluster into independent replica failure groups of `r_nodes` nodes each,
        # all sharing the inter-node fabric switch.
        u_group = 1.0 - (1.0 - u_rep_indep) * ((1.0 - u_node) ** r_nodes)
        u_cluster_full = u_fabric + (1.0 - u_fabric) * (u_group ** layout.dp)

    a_cluster = 1.0 - u_cluster_full
    annual_full_outage_min = u_cluster_full * MINUTES_PER_YEAR

    # Expected annual hours operating in a degraded state (at least 1 replica down, but not full outage)
    # Approximate probability at least one replica is down: 1 - (A_node_all_healthy)^nodes
    if not cross_node:
        a_all_healthy = ((1.0 - u_node) * ((1.0 - u_rep_indep) ** layout.replicas_per_node)) ** layout.nodes
    else:
        a_all_healthy = (1.0 - u_fabric) * (((1.0 - u_rep_indep) * ((1.0 - u_node) ** r_nodes)) ** layout.dp)
    u_any_degraded = max(0.0, (1.0 - a_all_healthy) - u_cluster_full)
    annual_degraded_h = u_any_degraded * HOURS_PER_YEAR

    # Weighted average MTTR for a single-replica event
    weighted_mttr_h = (
        (lam_rep_indep * params.replica_mttr_hours)
        + (r_nodes * lam_node * params.node_mttr_hours)
        + ((lam_fabric * params.fabric_mttr_hours) if cross_node else 0.0)
    ) / lam_rep_total

    return ReliabilityReport(
        layout_name=layout.name,
        nodes=layout.nodes,
        gpus_per_node=layout.gpus_per_node,
        dp=layout.dp,
        tp=layout.tp,
        pp=layout.pp,
        gpus_per_replica=r_gpu,
        nodes_per_replica=r_nodes,
        single_gpu_blast_radius=single_gpu_br,
        single_node_blast_radius=single_node_br,
        single_nic_blast_radius=single_nic_br,
        replica_mtbf_hours=replica_mtbf_h,
        replica_mttr_minutes=weighted_mttr_h * 60.0,
        single_replica_availability=a_single_rep,
        cluster_full_outage_prob=u_cluster_full,
        cluster_availability=a_cluster,
        expected_annual_full_outage_minutes=annual_full_outage_min,
        expected_annual_degraded_hours=annual_degraded_h,
        survives_single_gpu_fault=single_gpu_br < 1.0,
        survives_single_node_fault=single_node_br < 1.0,
    )


@dataclass(frozen=True)
class WatchdogComparison:
    """Comparison between default PyTorch 1,800 s NCCL timeout and tuned 90 s watchdog."""

    layout_name: str
    default_watchdog_s: float
    tuned_watchdog_s: float
    default_replica_mttr_min: float
    tuned_replica_mttr_min: float
    default_annual_outage_min: float
    tuned_annual_outage_min: float
    default_annual_degraded_h: float
    tuned_annual_degraded_h: float
    mttr_reduction_factor: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "layout_name": self.layout_name,
            "default_watchdog_s": self.default_watchdog_s,
            "tuned_watchdog_s": self.tuned_watchdog_s,
            "default_replica_mttr_min": round(self.default_replica_mttr_min, 2),
            "tuned_replica_mttr_min": round(self.tuned_replica_mttr_min, 2),
            "default_annual_outage_min": round(self.default_annual_outage_min, 2),
            "tuned_annual_outage_min": round(self.tuned_annual_outage_min, 2),
            "default_annual_degraded_h": round(self.default_annual_degraded_h, 3),
            "tuned_annual_degraded_h": round(self.tuned_annual_degraded_h, 3),
            "mttr_reduction_factor": round(self.mttr_reduction_factor, 2),
        }


def compare_watchdog_configs(
    layout: ClusterLayout,
    cold_start_s: float = 52.0,
    default_watchdog_s: float = 1800.0,
    tuned_watchdog_s: float = 90.0,
) -> WatchdogComparison:
    """Quantify the black-hole outage tax of leaving ProcessGroupNCCL at its 1,800 s default."""
    p_default = FailureModelParams(watchdog_detect_s=default_watchdog_s, cold_start_s=cold_start_s)
    p_tuned = FailureModelParams(watchdog_detect_s=tuned_watchdog_s, cold_start_s=cold_start_s)
    r_def = evaluate_cluster_reliability(layout, p_default)
    r_tun = evaluate_cluster_reliability(layout, p_tuned)
    default_indep_mttr = p_default.replica_mttr_hours * 60.0
    tuned_indep_mttr = p_tuned.replica_mttr_hours * 60.0
    return WatchdogComparison(
        layout_name=layout.name,
        default_watchdog_s=default_watchdog_s,
        tuned_watchdog_s=tuned_watchdog_s,
        default_replica_mttr_min=default_indep_mttr,
        tuned_replica_mttr_min=tuned_indep_mttr,
        default_annual_outage_min=r_def.expected_annual_full_outage_minutes,
        tuned_annual_outage_min=r_tun.expected_annual_full_outage_minutes,
        default_annual_degraded_h=r_def.expected_annual_degraded_hours,
        tuned_annual_degraded_h=r_tun.expected_annual_degraded_hours,
        mttr_reduction_factor=default_indep_mttr / tuned_indep_mttr,
    )
