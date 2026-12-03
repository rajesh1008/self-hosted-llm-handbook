"""NVIDIA XID hardware/software fault classifier and Kubernetes node-remediation simulator.

Models DCGM + Node Problem Detector (NPD) triage, Kubernetes taint/cordon/drain
decisions, blast-radius circuit breakers, and MTTR / availability impact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class XIDClassification:
    """Structured triage metadata for a specific NVIDIA XID error code."""

    xid: int
    name: str
    category: str  # HARDWARE_MEMORY | HARDWARE_BUS | HARDWARE_FABRIC | SOFTWARE_FAULT
    severity: str  # FATAL_HARDWARE | FATAL_UNCONTAINED | CRITICAL_BUS_LOSS | CONTAINED_FAULT | WARNING_DEGRADED | SOFTWARE_FAULT
    recommended_action: str
    taint_node: bool
    cordon_node: bool
    drain_all_pods: bool
    force_terminate_stuck_pods: bool
    requires_gpu_reset: bool
    requires_rma_on_first_hit: bool
    expected_auto_mttr_minutes: float
    rationale: str


XID_CATALOG: Dict[int, XIDClassification] = {
    31: XIDClassification(
        xid=31,
        name="GPU memory page fault",
        category="SOFTWARE_FAULT",
        severity="SOFTWARE_FAULT",
        recommended_action="RESTART_OFFENDING_POD_ONLY",
        taint_node=False,
        cordon_node=False,
        drain_all_pods=False,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=False,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=1.5,
        rationale=(
            "Typically an illegal address dereference from application/kernel code (e.g. bad "
            "custom Triton kernel or OOB tensor index). Do NOT cordon or RMA an 8-GPU node "
            "on a single XID 31; attribute to pod and escalate only if recurring across distinct workloads."
        ),
    ),
    48: XIDClassification(
        xid=48,
        name="Double-bit ECC error (DBE)",
        category="HARDWARE_MEMORY",
        severity="FATAL_HARDWARE",
        recommended_action="TAINT_CORDON_DRAIN_RESET_DCGM_L3",
        taint_node=True,
        cordon_node=True,
        drain_all_pods=True,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=True,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=14.0,
        rationale=(
            "Uncorrectable HBM/SRAM memory bit flip. Taint and cordon node immediately, drain "
            "active workloads gracefully, reset GPU (activating dynamic row remapping), and pass "
            "DCGM Level 3 diagnostics before uncordon."
        ),
    ),
    63: XIDClassification(
        xid=63,
        name="ECC page retirement or row remapping recording event",
        category="HARDWARE_MEMORY",
        severity="WARNING_DEGRADED",
        recommended_action="ALERT_AND_SCHEDULE_MAINTENANCE_RESET",
        taint_node=False,
        cordon_node=False,
        drain_all_pods=False,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=True,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=10.0,
        rationale=(
            "Hardware successfully recorded a bad HBM row for remapping into spare capacity. "
            "Healthy pods may finish; schedule proactive drain and GPU reset at next maintenance "
            "window unless remapped-row budget approaches exhaustion or XID 64 follows."
        ),
    ),
    64: XIDClassification(
        xid=64,
        name="ECC page retirement or row remapping recording failure",
        category="HARDWARE_MEMORY",
        severity="FATAL_HARDWARE",
        recommended_action="TAINT_CORDON_DRAIN_AND_RMA",
        taint_node=True,
        cordon_node=True,
        drain_all_pods=True,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=False,
        requires_rma_on_first_hit=True,
        expected_auto_mttr_minutes=240.0,
        rationale=(
            "Hardware failed to record or remap a failing HBM row (spare rows exhausted or "
            "infoROM write failure). Software reset cannot heal this fault; immediately cordon, "
            "drain, and open hardware RMA."
        ),
    ),
    74: XIDClassification(
        xid=74,
        name="NVLink error",
        category="HARDWARE_FABRIC",
        severity="FATAL_HARDWARE",
        recommended_action="TAINT_CORDON_DRAIN_FABRIC_DIAG",
        taint_node=True,
        cordon_node=True,
        drain_all_pods=True,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=True,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=18.0,
        rationale=(
            "NVLink link/CRC/replay error degrades or severs tensor-parallel collectives across "
            "the NVSwitch domain. Cordon node, drain multi-GPU pods, reset fabric/GPUs, and verify "
            "NVLink active lane bandwidth via DCGM."
        ),
    ),
    79: XIDClassification(
        xid=79,
        name="GPU has fallen off the bus",
        category="HARDWARE_BUS",
        severity="CRITICAL_BUS_LOSS",
        recommended_action="TAINT_CORDON_FORCE_EVICT_IPMI_CYCLE",
        taint_node=True,
        cordon_node=True,
        drain_all_pods=True,
        force_terminate_stuck_pods=True,
        requires_gpu_reset=True,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=22.0,
        rationale=(
            "PCIe link lost due to power brownout, thermal trip, or board failure. Driver ioctls "
            "hang in uninterruptible D-state; gracefully draining stalls forever. Immediately taint, "
            "cordon, force-evict stuck pods, perform host IPMI power cycle, and RMA if recurring."
        ),
    ),
    94: XIDClassification(
        xid=94,
        name="Contained ECC error",
        category="HARDWARE_MEMORY",
        severity="CONTAINED_FAULT",
        recommended_action="RESTART_AFFECTED_SLICE_CHECK_REMAP",
        taint_node=False,
        cordon_node=False,
        drain_all_pods=False,
        force_terminate_stuck_pods=False,
        requires_gpu_reset=False,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=3.0,
        rationale=(
            "Hopper/Ampere error containment isolated the uncorrectable ECC fault to the offending "
            "process or MIG slice; unaffected co-resident slices remain unpoisoned. Restart only "
            "the affected pod/slice, and schedule drain/reset only if ROW_REMAP_PENDING is set or "
            "recurrence exceeds threshold."
        ),
    ),
    95: XIDClassification(
        xid=95,
        name="Uncontained ECC error",
        category="HARDWARE_MEMORY",
        severity="FATAL_UNCONTAINED",
        recommended_action="TAINT_CORDON_IMMEDIATE_QUARANTINE_RESET",
        taint_node=True,
        cordon_node=True,
        drain_all_pods=True,
        force_terminate_stuck_pods=True,
        requires_gpu_reset=True,
        requires_rma_on_first_hit=False,
        expected_auto_mttr_minutes=16.0,
        rationale=(
            "Hardware error containment failed; poisoned memory state may have propagated across "
            "processes, MIG slices, or NVLink peers. Immediately quarantine node, terminate all "
            "co-resident pods, reset all GPUs, and pass DCGM Level 3 before return to service."
        ),
    ),
}


def classify_xid(
    xid: int,
    row_remap_pending: bool = False,
    remapped_rows_count: int = 0,
    recurrence_24h: int = 1,
    max_remapped_rows_threshold: int = 48,
) -> XIDClassification:
    """Classify an NVIDIA XID error with stateful escalation rules."""
    if xid not in XID_CATALOG:
        return XIDClassification(
            xid=xid,
            name=f"Unclassified NVIDIA XID {xid}",
            category="UNKNOWN",
            severity="WARNING_DEGRADED",
            recommended_action="ALERT_OPERATOR_AND_RUN_DCGM_L2",
            taint_node=False,
            cordon_node=False,
            drain_all_pods=False,
            force_terminate_stuck_pods=False,
            requires_gpu_reset=False,
            requires_rma_on_first_hit=False,
            expected_auto_mttr_minutes=30.0,
            rationale="Unlisted XID code; alert on-call engineer and capture nvidia-bug-report.sh.",
        )

    base = XID_CATALOG[xid]

    # Escalation 1: XID 63 with exhausted/high remapped row count escalates to fatal cordon + RMA
    if xid == 63 and remapped_rows_count >= max_remapped_rows_threshold:
        return XIDClassification(
            xid=63,
            name=f"{base.name} (remapped-row threshold exceeded: {remapped_rows_count})",
            category="HARDWARE_MEMORY",
            severity="FATAL_HARDWARE",
            recommended_action="TAINT_CORDON_DRAIN_AND_RMA",
            taint_node=True,
            cordon_node=True,
            drain_all_pods=True,
            force_terminate_stuck_pods=False,
            requires_gpu_reset=False,
            requires_rma_on_first_hit=True,
            expected_auto_mttr_minutes=240.0,
            rationale=(
                f"Remapped rows ({remapped_rows_count}) reached threshold "
                f"({max_remapped_rows_threshold}); HBM bank degradation imminent—cordon and RMA."
            ),
        )

    # Escalation 2: XID 94 with ROW_REMAP_PENDING or >= 3 hits in 24h escalates to node cordon+reset
    if xid == 94 and (row_remap_pending or recurrence_24h >= 3):
        return XIDClassification(
            xid=94,
            name=f"{base.name} (escalated: remap_pending={row_remap_pending}, hits_24h={recurrence_24h})",
            category="HARDWARE_MEMORY",
            severity="FATAL_HARDWARE",
            recommended_action="TAINT_CORDON_DRAIN_RESET_DCGM_L3",
            taint_node=True,
            cordon_node=True,
            drain_all_pods=True,
            force_terminate_stuck_pods=False,
            requires_gpu_reset=True,
            requires_rma_on_first_hit=recurrence_24h >= 3,
            expected_auto_mttr_minutes=14.0,
            rationale=(
                "Contained ECC error requires GPU reset to activate pending HBM row remap "
                "(or repeated >= 3 times in 24h); escalate from slice restart to full node cordon."
            ),
        )

    # Escalation 3: Repeated XID 48 or XID 79 (>= 2 times in 24h) escalates to RMA
    if xid in (48, 79) and recurrence_24h >= 2:
        return XIDClassification(
            xid=xid,
            name=f"{base.name} (recurring: {recurrence_24h}x in 24h)",
            category=base.category,
            severity=base.severity,
            recommended_action="TAINT_CORDON_DRAIN_AND_RMA",
            taint_node=True,
            cordon_node=True,
            drain_all_pods=True,
            force_terminate_stuck_pods=base.force_terminate_stuck_pods,
            requires_gpu_reset=False,
            requires_rma_on_first_hit=True,
            expected_auto_mttr_minutes=240.0,
            rationale=(
                f"Recurring XID {xid} ({recurrence_24h}x in 24h) survived reset; "
                f"hardware board/HBM replacement required."
            ),
        )

    return base


@dataclass(frozen=True)
class NodeHealthEvent:
    """One DCGM / Node Problem Detector fault signal on a Kubernetes GPU node."""

    event_id: str
    node_name: str
    gpu_uuid: str
    xid: int
    row_remap_pending: bool = False
    remapped_rows_count: int = 0
    recurrence_24h: int = 1
    mig_slice: Optional[str] = None


@dataclass(frozen=True)
class RemediationDecision:
    """Controller action produced for one NodeHealthEvent."""

    event_id: str
    node_name: str
    xid: int
    severity: str
    action_taken: str
    node_cordoned: bool
    circuit_breaker_tripped: bool
    human_page_required: bool
    taint_applied: Optional[str]
    expected_mttr_minutes: float
    explanation: str


@dataclass(frozen=True)
class ClusterRemediationSummary:
    """Aggregate result of simulating automated XID remediation across a GPU cluster."""

    cluster_name: str
    total_nodes: int
    gpus_per_node: int
    max_unhealthy_node_fraction: float
    cordoned_nodes: Tuple[str, ...]
    healthy_nodes_remaining: int
    circuit_breaker_trips: int
    decisions: Tuple[RemediationDecision, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_name": self.cluster_name,
            "total_nodes": self.total_nodes,
            "gpus_per_node": self.gpus_per_node,
            "max_unhealthy_node_fraction": self.max_unhealthy_node_fraction,
            "cordoned_nodes": list(self.cordoned_nodes),
            "healthy_nodes_remaining": self.healthy_nodes_remaining,
            "circuit_breaker_trips": self.circuit_breaker_trips,
            "decisions": [asdict(d) for d in self.decisions],
        }


def simulate_remediation_fleet(
    cluster_name: str,
    node_names: Sequence[str],
    gpus_per_node: int,
    events: Sequence[NodeHealthEvent],
    max_unhealthy_node_fraction: float = 0.25,
    allow_auto_drain_last_node: bool = False,
) -> ClusterRemediationSummary:
    """Simulate a Kubernetes GPU remediation controller with blast-radius circuit breaker.

    Circuit breaker invariants:
    1. Never auto-cordon/drain a node if doing so would leave 0 healthy nodes
       (unless allow_auto_drain_last_node=True). Critical for single-node air-gapped
       deployments like Aldermoor!
    2. Never auto-cordon/drain beyond floor(total_nodes * max_unhealthy_node_fraction)
       nodes (minimum 1 when total_nodes >= 2), protecting the fleet against correlated
       bad-driver rollouts or false-positive storm cascades.
    """
    total_nodes = len(node_names)
    if total_nodes < 1:
        raise ValueError("Cluster must have at least 1 node.")
    known_nodes = set(node_names)
    max_auto_cordoned = (
        0
        if (total_nodes == 1 and not allow_auto_drain_last_node)
        else max(1, int(total_nodes * max_unhealthy_node_fraction))
    )

    cordoned: set[str] = set()
    decisions: List[RemediationDecision] = []
    breaker_trips = 0

    for ev in events:
        if ev.node_name not in known_nodes:
            raise ValueError(f"Event '{ev.event_id}' references unknown node '{ev.node_name}'.")
        cls = classify_xid(
            xid=ev.xid,
            row_remap_pending=ev.row_remap_pending,
            remapped_rows_count=ev.remapped_rows_count,
            recurrence_24h=ev.recurrence_24h,
        )

        if not cls.cordon_node:
            decisions.append(
                RemediationDecision(
                    event_id=ev.event_id,
                    node_name=ev.node_name,
                    xid=ev.xid,
                    severity=cls.severity,
                    action_taken=cls.recommended_action,
                    node_cordoned=ev.node_name in cordoned,
                    circuit_breaker_tripped=False,
                    human_page_required=cls.severity in {"WARNING_DEGRADED"},
                    taint_applied=None,
                    expected_mttr_minutes=cls.expected_auto_mttr_minutes,
                    explanation=cls.rationale,
                )
            )
            continue

        # Node wants cordon/drain: check if already cordoned or if circuit breaker trips
        already_cordoned = ev.node_name in cordoned
        projected_cordoned = len(cordoned) + (0 if already_cordoned else 1)
        last_node_blocked = (
            not already_cordoned
            and (total_nodes - projected_cordoned == 0)
            and not allow_auto_drain_last_node
        )
        budget_exceeded = (
            not already_cordoned and projected_cordoned > max_auto_cordoned
        )

        if last_node_blocked or budget_exceeded:
            breaker_trips += 1
            reason = (
                "CIRCUIT BREAKER: Refused auto-cordon/drain of sole surviving cluster node; "
                "applied warning annotation and paged on-call operator immediately."
                if last_node_blocked
                else (
                    f"CIRCUIT BREAKER: Auto-cordon budget exhausted ({len(cordoned)}/{max_auto_cordoned} "
                    f"nodes already cordoned under {int(max_unhealthy_node_fraction * 100)}% cap); "
                    f"halted automated drain and paged SRE to rule out fleet-wide driver/power fault."
                )
            )
            decisions.append(
                RemediationDecision(
                    event_id=ev.event_id,
                    node_name=ev.node_name,
                    xid=ev.xid,
                    severity=cls.severity,
                    action_taken="CIRCUIT_BREAKER_HOLD_AND_PAGE_HUMAN",
                    node_cordoned=False,
                    circuit_breaker_tripped=True,
                    human_page_required=True,
                    taint_applied=None,
                    expected_mttr_minutes=60.0,
                    explanation=reason,
                )
            )
            continue

        cordoned.add(ev.node_name)
        taint = f"nvidia.com/gpu-health=xid-{ev.xid}:NoSchedule"
        decisions.append(
            RemediationDecision(
                event_id=ev.event_id,
                node_name=ev.node_name,
                xid=ev.xid,
                severity=cls.severity,
                action_taken=cls.recommended_action,
                node_cordoned=True,
                circuit_breaker_tripped=False,
                human_page_required=cls.requires_rma_on_first_hit or cls.severity in {"CRITICAL_BUS_LOSS", "FATAL_UNCONTAINED"},
                taint_applied=taint,
                expected_mttr_minutes=cls.expected_auto_mttr_minutes,
                explanation=cls.rationale,
            )
        )

    return ClusterRemediationSummary(
        cluster_name=cluster_name,
        total_nodes=total_nodes,
        gpus_per_node=gpus_per_node,
        max_unhealthy_node_fraction=max_unhealthy_node_fraction,
        cordoned_nodes=tuple(sorted(cordoned)),
        healthy_nodes_remaining=total_nodes - len(cordoned),
        circuit_breaker_trips=breaker_trips,
        decisions=tuple(decisions),
    )


def compute_availability_metrics(
    failures_per_month: float,
    mttr_minutes: float,
    month_hours: float = 720.0,
) -> Dict[str, float]:
    """Compute steady-state service availability and monthly downtime (minutes)."""
    if failures_per_month < 0 or mttr_minutes < 0 or month_hours <= 0:
        raise ValueError("Inputs must be non-negative and month_hours > 0.")
    month_minutes = month_hours * 60.0
    downtime_minutes = min(month_minutes, failures_per_month * mttr_minutes)
    availability = (month_minutes - downtime_minutes) / month_minutes
    return {
        "failures_per_month": failures_per_month,
        "mttr_minutes": mttr_minutes,
        "downtime_minutes_per_month": round(downtime_minutes, 2),
        "availability_pct": round(availability * 100.0, 4),
    }
