"""Kubernetes scheduling, reconciliation loop, cold-start, and fleet break-even simulator.

All timings and costs produced here are deterministic analytical/simulated Tier T0
models — never live hardware or cluster telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ClusterNode:
    """Models a Kubernetes worker node with allocatable capacity, labels, and taints."""

    name: str
    zone: str
    cpu_capacity_m: int
    mem_capacity_gib: float
    gpu_capacity: int
    kube_reserved_cpu_m: int = 1000
    system_reserved_cpu_m: int = 1000
    kube_reserved_mem_gib: float = 4.0
    system_reserved_mem_gib: float = 4.0
    eviction_hard_mem_gib: float = 1.0
    labels: Dict[str, str] = field(default_factory=dict)
    taints: List[Dict[str, str]] = field(default_factory=list)
    unschedulable: bool = False
    allocated_cpu_m: int = 0
    allocated_mem_gib: float = 0.0
    allocated_gpus: int = 0
    hosted_pods: List[str] = field(default_factory=list)

    @property
    def allocatable_cpu_m(self) -> int:
        return max(0, self.cpu_capacity_m - self.kube_reserved_cpu_m - self.system_reserved_cpu_m)

    @property
    def allocatable_mem_gib(self) -> float:
        return max(
            0.0,
            self.mem_capacity_gib
            - self.kube_reserved_mem_gib
            - self.system_reserved_mem_gib
            - self.eviction_hard_mem_gib,
        )

    @property
    def free_cpu_m(self) -> int:
        return self.allocatable_cpu_m - self.allocated_cpu_m

    @property
    def free_mem_gib(self) -> float:
        return self.allocatable_mem_gib - self.allocated_mem_gib

    @property
    def free_gpus(self) -> int:
        return self.gpu_capacity - self.allocated_gpus


@dataclass(frozen=True)
class PodSpecSim:
    """Pod scheduling request for kube-scheduler filter + score simulation."""

    name: str
    workload: str
    cpu_req_m: int
    mem_req_gib: float
    gpu_req: int
    node_selector: Dict[str, str] = field(default_factory=dict)
    tolerations: List[Dict[str, str]] = field(default_factory=list)
    spread_max_skew: Optional[int] = None  # Across zones if set


@dataclass
class SchedulingDecision:
    pod_name: str
    scheduled: bool
    assigned_node: Optional[str]
    assigned_zone: Optional[str]
    reason: str
    candidate_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class SchedulingReport:
    strategy: str
    decisions: List[SchedulingDecision]
    scheduled_count: int
    pending_count: int
    total_gpus: int
    allocated_gpus: int
    free_gpus: int
    largest_contiguous_gpu_block: int
    stranded_for_tp4: int  # Free GPUs on nodes with < 4 free GPUs
    zone_distribution: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "scheduled_count": self.scheduled_count,
            "pending_count": self.pending_count,
            "total_gpus": self.total_gpus,
            "allocated_gpus": self.allocated_gpus,
            "free_gpus": self.free_gpus,
            "gpu_utilisation_pct": round(100.0 * self.allocated_gpus / max(1, self.total_gpus), 2),
            "largest_contiguous_gpu_block": self.largest_contiguous_gpu_block,
            "stranded_for_tp4": self.stranded_for_tp4,
            "zone_distribution": self.zone_distribution,
            "decisions": [
                {
                    "pod_name": d.pod_name,
                    "scheduled": d.scheduled,
                    "assigned_node": d.assigned_node,
                    "assigned_zone": d.assigned_zone,
                    "reason": d.reason,
                }
                for d in self.decisions
            ],
        }


def _tolerates_taint(tolerations: List[Dict[str, str]], taint: Dict[str, str]) -> bool:
    effect = taint.get("effect", "")
    if effect not in {"NoSchedule", "NoExecute"}:
        return True
    for tol in tolerations:
        tol_eff = tol.get("effect", "")
        if tol_eff and tol_eff != effect:
            continue
        op = tol.get("operator", "Equal")
        if op == "Exists":
            if not tol.get("key") or tol.get("key") == taint.get("key"):
                return True
        elif tol.get("key") == taint.get("key") and tol.get("value") == taint.get("value"):
            return True
    return False


def simulate_scheduling(
    nodes_template: List[ClusterNode],
    pods: List[PodSpecSim],
    strategy: str = "MostAllocated",  # MostAllocated (bin-pack) | LeastAllocated (spread)
) -> SchedulingReport:
    """Simulate kube-scheduler Filter and Score phases across a GPU cluster.

    Returns placement decisions and GPU fragmentation diagnostics (e.g. whether
    free GPUs are stranded across nodes unable to fit a TP=4 multi-GPU pod).
    """
    if strategy not in {"MostAllocated", "LeastAllocated"}:
        raise ValueError(f"Unsupported scheduling strategy: {strategy}")

    nodes = [
        ClusterNode(
            name=n.name,
            zone=n.zone,
            cpu_capacity_m=n.cpu_capacity_m,
            mem_capacity_gib=n.mem_capacity_gib,
            gpu_capacity=n.gpu_capacity,
            kube_reserved_cpu_m=n.kube_reserved_cpu_m,
            system_reserved_cpu_m=n.system_reserved_cpu_m,
            kube_reserved_mem_gib=n.kube_reserved_mem_gib,
            system_reserved_mem_gib=n.system_reserved_mem_gib,
            eviction_hard_mem_gib=n.eviction_hard_mem_gib,
            labels=dict(n.labels),
            taints=[dict(t) for t in n.taints],
            unschedulable=n.unschedulable,
            allocated_cpu_m=n.allocated_cpu_m,
            allocated_mem_gib=n.allocated_mem_gib,
            allocated_gpus=n.allocated_gpus,
            hosted_pods=list(n.hosted_pods),
        )
        for n in nodes_template
    ]

    decisions: List[SchedulingDecision] = []
    # Track per-workload counts by zone for topologySpreadConstraints
    wl_zone_counts: Dict[str, Dict[str, int]] = {}
    all_zones = sorted({n.zone for n in nodes})

    for pod in pods:
        wl_counts = wl_zone_counts.setdefault(pod.workload, {z: 0 for z in all_zones})
        feasible: List[ClusterNode] = []
        filter_reasons: List[str] = []

        for node in nodes:
            if node.unschedulable:
                filter_reasons.append(f"{node.name}:unschedulable")
                continue
            if not all(node.labels.get(k) == v for k, v in pod.node_selector.items()):
                filter_reasons.append(f"{node.name}:nodeSelector-mismatch")
                continue
            if any(not _tolerates_taint(pod.tolerations, t) for t in node.taints):
                filter_reasons.append(f"{node.name}:untolerated-taint")
                continue
            if node.free_cpu_m < pod.cpu_req_m:
                filter_reasons.append(f"{node.name}:insufficient-cpu")
                continue
            if node.free_mem_gib + 1e-9 < pod.mem_req_gib:
                filter_reasons.append(f"{node.name}:insufficient-memory")
                continue
            if node.free_gpus < pod.gpu_req:
                filter_reasons.append(f"{node.name}:insufficient-gpu")
                continue
            if pod.spread_max_skew is not None:
                min_z = min(wl_counts.values()) if wl_counts else 0
                new_skew = (wl_counts[node.zone] + 1) - min_z
                if new_skew > pod.spread_max_skew:
                    filter_reasons.append(f"{node.name}:topology-maxSkew-exceeded")
                    continue
            feasible.append(node)

        if not feasible:
            decisions.append(
                SchedulingDecision(
                    pod_name=pod.name,
                    scheduled=False,
                    assigned_node=None,
                    assigned_zone=None,
                    reason="Pending (" + "; ".join(filter_reasons[:4]) + ")",
                )
            )
            continue

        scores: Dict[str, float] = {}
        for node in feasible:
            gpu_frac = (
                (node.allocated_gpus + pod.gpu_req) / node.gpu_capacity
                if node.gpu_capacity > 0
                else 0.0
            )
            mem_frac = (node.allocated_mem_gib + pod.mem_req_gib) / max(1e-9, node.allocatable_mem_gib)
            cpu_frac = (node.allocated_cpu_m + pod.cpu_req_m) / max(1, node.allocatable_cpu_m)
            if node.gpu_capacity > 0 and pod.gpu_req > 0:
                util = 0.70 * gpu_frac + 0.20 * mem_frac + 0.10 * cpu_frac
            else:
                util = 0.50 * mem_frac + 0.50 * cpu_frac

            score = (100.0 * util) if strategy == "MostAllocated" else (100.0 * (1.0 - util))
            scores[node.name] = round(score, 3)

        # Deterministic tie-breaking by node name
        chosen = max(feasible, key=lambda n: (scores[n.name], -nodes.index(n)))
        chosen.allocated_cpu_m += pod.cpu_req_m
        chosen.allocated_mem_gib += pod.mem_req_gib
        chosen.allocated_gpus += pod.gpu_req
        chosen.hosted_pods.append(pod.name)
        wl_counts[chosen.zone] = wl_counts.get(chosen.zone, 0) + 1

        decisions.append(
            SchedulingDecision(
                pod_name=pod.name,
                scheduled=True,
                assigned_node=chosen.name,
                assigned_zone=chosen.zone,
                reason="Scheduled",
                candidate_scores=scores,
            )
        )

    total_gpus = sum(n.gpu_capacity for n in nodes)
    alloc_gpus = sum(n.allocated_gpus for n in nodes)
    free_gpus = total_gpus - alloc_gpus
    largest_block = max((n.free_gpus for n in nodes), default=0)
    stranded_tp4 = sum(n.free_gpus for n in nodes if 0 < n.free_gpus < 4)
    zone_dist: Dict[str, int] = {z: 0 for z in all_zones}
    for d in decisions:
        if d.scheduled and d.assigned_zone:
            zone_dist[d.assigned_zone] += 1

    return SchedulingReport(
        strategy=strategy,
        decisions=decisions,
        scheduled_count=sum(1 for d in decisions if d.scheduled),
        pending_count=sum(1 for d in decisions if not d.scheduled),
        total_gpus=total_gpus,
        allocated_gpus=alloc_gpus,
        free_gpus=free_gpus,
        largest_contiguous_gpu_block=largest_block,
        stranded_for_tp4=stranded_tp4,
        zone_distribution=zone_dist,
    )


@dataclass(frozen=True)
class ColdStartBreakdown:
    scenario: str
    schedule_s: float
    image_pull_s: float
    weight_load_s: float
    engine_warmup_s: float
    probe_ready_s: float
    total_ready_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario,
            "schedule_s": round(self.schedule_s, 2),
            "image_pull_s": round(self.image_pull_s, 2),
            "weight_load_s": round(self.weight_load_s, 2),
            "engine_warmup_s": round(self.engine_warmup_s, 2),
            "probe_ready_s": round(self.probe_ready_s, 2),
            "total_ready_s": round(self.total_ready_s, 2),
        }


def compute_cold_start_timeline(
    scenario: str,
    uncached_image_gib: float,
    registry_bandwidth_mbps: float,  # decimal megabits/s (e.g. 1000 Mbps = 125 MB/s)
    weights_gb: float,               # decimal GB (10^9 B), matching Chapter 5/8 weight files
    storage_read_gb_per_s: float,    # decimal GB/s
    engine_warmup_s: float = 18.0,   # CUDA init + torch.compile / CUDA graph capture
    schedule_s: float = 1.5,
    probe_ready_s: float = 10.0,
) -> ColdStartBreakdown:
    """Compute deterministic Pod cold-start time to Ready from first principles.

    Carefully converts binary GiB (2^30 B) and decimal Mbps (10^6 bits/s -> /8 B/s)
    versus decimal GB (10^9 B) and decimal GB/s.
    """
    if registry_bandwidth_mbps <= 0 or storage_read_gb_per_s <= 0:
        raise ValueError("Bandwidths must be positive")
    image_bytes = max(0.0, uncached_image_gib) * (2**30)
    registry_bytes_per_s = (registry_bandwidth_mbps * 1e6) / 8.0
    image_pull_s = image_bytes / registry_bytes_per_s

    weight_load_s = max(0.0, weights_gb) / storage_read_gb_per_s
    total = schedule_s + image_pull_s + weight_load_s + engine_warmup_s + probe_ready_s
    return ColdStartBreakdown(
        scenario=scenario,
        schedule_s=schedule_s,
        image_pull_s=image_pull_s,
        weight_load_s=weight_load_s,
        engine_warmup_s=engine_warmup_s,
        probe_ready_s=probe_ready_s,
        total_ready_s=total,
    )


def simulate_probe_crashloop(
    cold_load_s: float,
    liveness_initial_delay_s: int,
    liveness_period_s: int,
    liveness_failure_threshold: int,
    startup_period_s: Optional[int] = None,
    startup_failure_threshold: Optional[int] = None,
    cycles: int = 5,
) -> Dict[str, Any]:
    """Simulate whether a model server survives boot or enters CrashLoopBackOff.

    Models kubelet exponential backoff: 10s, 20s, 40s, 80s, 160s, capped at 300s.
    """
    if startup_period_s is not None and startup_failure_threshold is not None:
        boot_budget_s = startup_period_s * startup_failure_threshold
    else:
        boot_budget_s = liveness_initial_delay_s + liveness_period_s * liveness_failure_threshold

    if cold_load_s <= boot_budget_s:
        return {
            "enters_crashloop": False,
            "boot_budget_s": boot_budget_s,
            "cold_load_s": round(cold_load_s, 2),
            "ready_at_s": round(cold_load_s, 2),
            "restarts": 0,
            "wasted_s": 0.0,
            "backoff_schedule_s": [],
        }

    backoffs = [min(300, 10 * (2**i)) for i in range(cycles)]
    # Each failed attempt runs for boot_budget_s before SIGKILL, then waits backoff
    wasted_s = cycles * boot_budget_s + sum(backoffs)
    return {
        "enters_crashloop": True,
        "boot_budget_s": boot_budget_s,
        "cold_load_s": round(cold_load_s, 2),
        "ready_at_s": None,
        "restarts": cycles,
        "wasted_s": round(wasted_s, 2),
        "backoff_schedule_s": backoffs,
    }


@dataclass(frozen=True)
class GitOpsDriftRun:
    mode: str  # "argo-webhook" | "flux-poll-60s" | "manual-kubectl"
    drift_detected_s: float
    api_reconcile_s: float
    rollout_converged_s: float
    total_heal_s: float
    etcd_resource_versions: int
    self_healed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "drift_detected_s": round(self.drift_detected_s, 2),
            "api_reconcile_s": round(self.api_reconcile_s, 2),
            "rollout_converged_s": round(self.rollout_converged_s, 2),
            "total_heal_s": round(self.total_heal_s, 2),
            "etcd_resource_versions": self.etcd_resource_versions,
            "self_healed": self.self_healed,
        }


def simulate_gitops_reconciliation(
    mode: str,
    pod_cold_start_s: float,
    poll_interval_s: float = 180.0,
) -> GitOpsDriftRun:
    """Simulate level-triggered reconciliation of unauthorised drift (e.g. kubectl edit)."""
    if mode == "argo-selfheal-watch":
        # Watch stream sees live Deployment drift almost immediately; reconcile patches API server
        detect_s = 2.0
        api_s = 1.5
        # etcd rv increments: 1 drift write, 1 GitOps patch, 1 RS update, 1 Pod create, 1 bind, 1 Ready
        rvs = 6
        return GitOpsDriftRun(
            mode=mode,
            drift_detected_s=detect_s,
            api_reconcile_s=api_s,
            rollout_converged_s=pod_cold_start_s,
            total_heal_s=detect_s + api_s + pod_cold_start_s,
            etcd_resource_versions=rvs,
            self_healed=True,
        )
    if mode == "flux-poll-reconcile":
        # Expected detection time under uniform drift arrival is half the poll interval
        detect_s = poll_interval_s / 2.0
        api_s = 2.0
        return GitOpsDriftRun(
            mode=mode,
            drift_detected_s=detect_s,
            api_reconcile_s=api_s,
            rollout_converged_s=pod_cold_start_s,
            total_heal_s=detect_s + api_s + pod_cold_start_s,
            etcd_resource_versions=6,
            self_healed=True,
        )
    if mode == "manual-bare-vm":
        # Drift persists until next human audit or incident (modelled as 0 self-heal)
        return GitOpsDriftRun(
            mode=mode,
            drift_detected_s=float("inf"),
            api_reconcile_s=0.0,
            rollout_converged_s=0.0,
            total_heal_s=float("inf"),
            etcd_resource_versions=0,
            self_healed=False,
        )
    raise ValueError(f"Unknown GitOps mode: {mode}")


@dataclass(frozen=True)
class AdoptionBreakevenResult:
    organisation: str
    engineers: int
    service_env_units: int
    vm_monthly_fte: float
    k8s_monthly_fte: float
    vm_monthly_usd: float
    k8s_monthly_usd: float
    breakeven_units: float
    oncall_feasible: bool
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "organisation": self.organisation,
            "engineers": self.engineers,
            "service_env_units": self.service_env_units,
            "vm_monthly_fte": round(self.vm_monthly_fte, 3),
            "k8s_monthly_fte": round(self.k8s_monthly_fte, 3),
            "vm_monthly_usd": round(self.vm_monthly_usd, 2),
            "k8s_monthly_usd": round(self.k8s_monthly_usd, 2),
            "breakeven_units": round(self.breakeven_units, 2),
            "oncall_feasible": self.oncall_feasible,
            "recommendation": self.recommendation,
        }


def compute_k8s_adoption_breakeven(
    organisation: str,
    engineers: int,
    service_env_units: int,
    fte_monthly_usd: float = 2829.0,  # Chapter 3 Saffron Ledger planning figure
    vm_fixed_fte: float = 0.15,
    vm_per_unit_fte: float = 0.11,
    k8s_fixed_fte: float = 0.85,
    k8s_per_unit_fte: float = 0.035,
    min_engineers_for_k8s_oncall: int = 12,
    airgap_audit_mandate: bool = False,
) -> AdoptionBreakevenResult:
    """Compare monthly operating cost of bare-VM Docker vs Kubernetes + GitOps.

    Model:
      FTE_vm(W)  = vm_fixed_fte  + vm_per_unit_fte  * W
      FTE_k8s(W) = k8s_fixed_fte + k8s_per_unit_fte * W
      W* = (k8s_fixed_fte - vm_fixed_fte) / (vm_per_unit_fte - k8s_per_unit_fte)

    Uses Chapter 3's USD 2,829 / FTE-month planning figure by default.
    """
    if vm_per_unit_fte <= k8s_per_unit_fte:
        raise ValueError("vm_per_unit_fte must exceed k8s_per_unit_fte for a finite break-even")
    breakeven = (k8s_fixed_fte - vm_fixed_fte) / (vm_per_unit_fte - k8s_per_unit_fte)
    vm_fte = vm_fixed_fte + vm_per_unit_fte * service_env_units
    k8s_fte = k8s_fixed_fte + k8s_per_unit_fte * service_env_units
    vm_usd = vm_fte * fte_monthly_usd
    k8s_usd = k8s_fte * fte_monthly_usd
    oncall_ok = engineers >= min_engineers_for_k8s_oncall

    if airgap_audit_mandate:
        rec = "ADOPT_AIRGAP_K8S (audit & declarative drift mandate overrides unit break-even)"
    elif not oncall_ok:
        rec = "REJECT_K8S (fails engineering capacity / on-call gate; stay on Docker Compose + systemd)"
    elif service_env_units >= breakeven:
        rec = "ADOPT_K8S (crosses service-unit break-even and passes on-call capacity gate)"
    else:
        rec = "DEFER_K8S (below workload break-even; keep bare-VM Docker until fleet grows)"

    return AdoptionBreakevenResult(
        organisation=organisation,
        engineers=engineers,
        service_env_units=service_env_units,
        vm_monthly_fte=vm_fte,
        k8s_monthly_fte=k8s_fte,
        vm_monthly_usd=vm_usd,
        k8s_monthly_usd=k8s_usd,
        breakeven_units=breakeven,
        oncall_feasible=oncall_ok,
        recommendation=rec,
    )
