"""Structured Fleet Architecture Blueprint and ADR generator + invariant validator."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from shlh.taskfleet.allocator import FleetReport, PoolSpec, WorkloadProfile
from shlh.taskfleet.bulkhead_sim import EUFailoverReport
from shlh.taskfleet.multilora_tradeoff import ConsolidationEvaluation


@dataclass(frozen=True)
class InvariantCheck:
    """One automated architectural invariant check on a fleet blueprint."""

    check_id: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FleetADR:
    """Canonical Architecture Decision Record for a multi-model task fleet."""

    adr_id: str
    title: str
    status: str
    date_iso: str
    organisation: str
    owners: Tuple[str, ...]
    summary: str
    total_gpus: int
    monthly_direct_usd: float
    monthly_loaded_tco_usd: float
    baseline_api_usd: float
    net_tco_savings_usd: float
    invariants: Tuple[InvariantCheck, ...]
    all_invariants_passed: bool
    markdown: str

    def to_dict(self) -> Dict:
        return asdict(self)


def validate_fleet_invariants(
    report: FleetReport,
    pools: List[PoolSpec],
    workloads: List[WorkloadProfile],
    failover: EUFailoverReport | None = None,
    max_interactive_utilisation: float = 0.72,
) -> Tuple[InvariantCheck, ...]:
    """Run deterministic architectural guardrails on a proposed fleet blueprint."""
    wmap = {w.name: w for w in workloads}
    checks: List[InvariantCheck] = []

    # 1. No cross-trust-zone co-location inside any single pool
    cross_zone_violations = []
    for p in pools:
        zones = {wmap[wn].trust_zone for wn in p.workloads if wn in wmap}
        if len(zones) > 1 or (zones and p.trust_zone not in zones):
            cross_zone_violations.append(f"{p.pool_id}:{sorted(zones)}")
    checks.append(
        InvariantCheck(
            check_id="INV-01-TRUST-ZONE-ISOLATION",
            passed=len(cross_zone_violations) == 0,
            detail=(
                "All pools strictly single-trust-zone."
                if not cross_zone_violations
                else f"Cross-zone violation: {', '.join(cross_zone_violations)}"
            ),
        )
    )

    # 2. No batch-vs-interactive mixing inside any single pool
    mixed_class_violations = []
    for p in pools:
        classes = {wmap[wn].traffic_class.value for wn in p.workloads if wn in wmap}
        if "batch" in classes and "interactive" in classes:
            mixed_class_violations.append(p.pool_id)
    checks.append(
        InvariantCheck(
            check_id="INV-02-BULKHEAD-CLASS-SEPARATION",
            passed=len(mixed_class_violations) == 0,
            detail=(
                "Zero pools mix interactive and batch traffic classes."
                if not mixed_class_violations
                else f"Mixed batch+interactive pool(s): {', '.join(mixed_class_violations)}"
            ),
        )
    )

    # 3. Interactive pool peak utilisation strictly below saturation threshold
    overloaded_interactive = [
        f"{r.pool_id} ({r.peak_utilisation:.2%})"
        for r in report.pool_reports
        if r.traffic_class.value == "interactive" and r.peak_utilisation > max_interactive_utilisation
    ]
    checks.append(
        InvariantCheck(
            check_id="INV-03-INTERACTIVE-HEADROOM",
            passed=len(overloaded_interactive) == 0,
            detail=(
                f"All interactive pools <= {max_interactive_utilisation:.0%} peak utilisation."
                if not overloaded_interactive
                else f"Overloaded interactive pools: {', '.join(overloaded_interactive)}"
            ),
        )
    )

    # 4. Production GPU pools enforce HA (>= 2 replicas) except desk-side single-box setups
    ha_violations = [
        f"{r.pool_id} (replicas={r.allocated_replicas})"
        for r in report.pool_reports
        if "DeskSide" not in r.gpu_name and r.allocated_replicas < 2
    ]
    checks.append(
        InvariantCheck(
            check_id="INV-04-PRODUCTION-HA-REPLICAS",
            passed=len(ha_violations) == 0,
            detail=(
                "All production cluster pools carry >= 2 active replicas."
                if not ha_violations
                else f"Single-replica SPOF pools: {', '.join(ha_violations)}"
            ),
        )
    )

    # 5. Every self-hosted workload is assigned to at least one pool
    assigned_names = {wn for p in pools for wn in p.workloads}
    unassigned = [
        w.name for w in workloads if w.self_hosted_fraction > 0.0 and w.name not in assigned_names
    ]
    checks.append(
        InvariantCheck(
            check_id="INV-05-COMPLETE-WORKLOAD-COVERAGE",
            passed=len(unassigned) == 0,
            detail=(
                "Every self-hosted workload mapped to an explicit pool."
                if not unassigned
                else f"Unassigned self-hosted workloads: {', '.join(unassigned)}"
            ),
        )
    )

    # 6. Optional EU continuity SLA gate
    if failover is not None:
        checks.append(
            InvariantCheck(
                check_id="INV-06-EU-CONTINUITY-SLA",
                passed=failover.sla_passed,
                detail=(
                    f"EU failover exit time {failover.total_exit_working_days:.1f} d "
                    f"<= {failover.continuity_sla_working_days} d SLA."
                ),
            )
        )

    return tuple(checks)


def generate_fleet_adr(
    adr_id: str,
    title: str,
    date_iso: str,
    owners: Tuple[str, ...],
    report: FleetReport,
    pools: List[PoolSpec],
    workloads: List[WorkloadProfile],
    consolidations: List[ConsolidationEvaluation] | None = None,
    failover: EUFailoverReport | None = None,
) -> FleetADR:
    """Build a verified, audit-ready Fleet Architecture Decision Record."""
    invariants = validate_fleet_invariants(report, pools, workloads, failover=failover)
    all_ok = all(inv.passed for inv in invariants)

    lines = [
        f"# {adr_id}: {title}",
        "",
        f"- **Status:** {'ACCEPTED' if all_ok else 'BLOCKED_INVARIANT_FAILURE'}",
        f"- **Date:** {date_iso}",
        f"- **Organisation:** {report.organisation}",
        f"- **Owners:** {', '.join(owners)}",
        "",
        "## Decision Summary",
        f"Deploy a heterogeneous task fleet of **{report.total_gpus} accelerators** across "
        f"**{len(report.pool_reports)} isolated pools**, reducing monthly direct spend from "
        f"**USD {report.baseline_api_usd:,.2f}** to **USD {report.monthly_direct_usd:,.2f}** "
        f"(net loaded TCO **USD {report.monthly_loaded_tco_usd:,.2f}/month**, saving "
        f"**USD {report.net_tco_savings_usd:,.2f}/month** or **{report.net_tco_savings_pct:.1f}%**).",
        "",
        "## Pool Allocation Blueprint",
        "| Pool ID | Tier | Class | Base Model | GPUs | Peak Util | Monthly Compute (USD) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for pr in report.pool_reports:
        lines.append(
            f"| `{pr.pool_id}` | {pr.tier.value} | {pr.traffic_class.value} | "
            f"{pr.base_model} | {pr.total_gpus}x {pr.gpu_name} | {pr.peak_utilisation*100:.1f}% | "
            f"{pr.monthly_compute_usd:,.2f} |"
        )

    if consolidations:
        lines.extend(["", "## Multi-LoRA Consolidation Decisions"])
        for c in consolidations:
            lines.append(
                f"- **{c.scenario_name}:** `{c.verdict.value}` "
                f"(Net USD {c.net_monthly_value_usd:,.2f}/mo) — {c.rationale}"
            )

    lines.extend(["", "## Automated Architectural Invariants"])
    for inv in invariants:
        mark = "PASS" if inv.passed else "FAIL"
        lines.append(f"- `[{mark}]` **{inv.check_id}:** {inv.detail}")

    summary = (
        f"{report.total_gpus} GPUs across {len(report.pool_reports)} pools; "
        f"direct USD {report.monthly_direct_usd:,.2f}/mo; "
        f"loaded TCO USD {report.monthly_loaded_tco_usd:,.2f}/mo; "
        f"{'all invariants pass' if all_ok else 'invariant failure'}."
    )

    return FleetADR(
        adr_id=adr_id,
        title=title,
        status="ACCEPTED" if all_ok else "BLOCKED_INVARIANT_FAILURE",
        date_iso=date_iso,
        organisation=report.organisation,
        owners=owners,
        summary=summary,
        total_gpus=report.total_gpus,
        monthly_direct_usd=report.monthly_direct_usd,
        monthly_loaded_tco_usd=report.monthly_loaded_tco_usd,
        baseline_api_usd=report.baseline_api_usd,
        net_tco_savings_usd=report.net_tco_savings_usd,
        invariants=invariants,
        all_invariants_passed=all_ok,
        markdown="\n".join(lines),
    )
