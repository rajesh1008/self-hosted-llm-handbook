"""Formal Team Charter generator, RACI matrix validator, segregation-of-duties
checker, and single-point-of-failure / bus-factor departure-shock auditor.

Models operating-model interfaces with Information Security (CISO), Data
Protection & Legal (DPO), and FinOps / Finance (CFO) across Nilgiri Labs,
Saffron Ledger Services, and Aldermoor Health Data GmbH.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class RaciCode(str, Enum):
    """Standard RACI responsibility assignment codes."""

    RESPONSIBLE = "R"
    ACCOUNTABLE = "A"
    CONSULTED = "C"
    INFORMED = "I"


class Proficiency(str, Enum):
    """Individual engineer qualification level for an activity or discipline."""

    PRIMARY = "primary"
    BACKUP = "backup"
    NONE = "none"


class InterfaceDomain(str, Enum):
    """Cross-functional enterprise interface boundaries."""

    INFOSEC = "information_security"
    DPO_LEGAL = "data_protection_and_legal"
    FINOPS_FINANCE = "finops_and_finance"


@dataclass(frozen=True)
class RosterMember:
    """A named team member or governance counterpart and their role coverage."""

    name: str
    title: str
    fte_allocation: float
    roles_held: Tuple[str, ...]
    backup_roles: Tuple[str, ...] = ()
    oncall_eligible: bool = False


@dataclass(frozen=True)
class ActivitySpec:
    """A critical inference platform operational or governance activity."""

    activity_id: str
    name: str
    category: str
    criticality: str  # "P0_CRITICAL", "P1_HIGH", "P2_STANDARD"
    requires_segregation_of_duties: bool = False
    sod_incompatible_pair: Optional[Tuple[str, str]] = None  # (R_role_prefix, A_role_prefix)


@dataclass(frozen=True)
class InterfaceContract:
    """Explicit operating-model contract between the platform team and an enterprise partner."""

    domain: InterfaceDomain
    counterpart_role: str
    counterpart_name: str
    joint_artefacts: Tuple[str, ...]
    review_sla_business_days: int
    emergency_escalation_hours: int
    veto_authority: str
    cadence: str


CANONICAL_ACTIVITIES: Tuple[ActivitySpec, ...] = (
    ActivitySpec("ACT-01", "Serving engine tuning & KV-cache sizing", "runtime", "P0_CRITICAL"),
    ActivitySpec("ACT-02", "Quantisation, calibration & weight pinning", "runtime", "P0_CRITICAL"),
    ActivitySpec("ACT-03", "AI gateway routing, authN & fallback rules", "platform", "P0_CRITICAL"),
    ActivitySpec("ACT-04", "GPU cluster provisioning & Kubernetes upgrades", "infra_sre", "P0_CRITICAL"),
    ActivitySpec("ACT-05", "DCGM/XID fault remediation & node cordoning", "infra_sre", "P0_CRITICAL"),
    ActivitySpec("ACT-06", "Sev-1 incident command & post-mortem actions", "infra_sre", "P0_CRITICAL"),
    ActivitySpec("ACT-07", "Quarterly DR failover & API fallback drill", "infra_sre", "P1_HIGH"),
    ActivitySpec("ACT-08", "Golden-set curation & statistical parity gate", "evaluation", "P0_CRITICAL", True),
    ActivitySpec("ACT-09", "Production drift monitoring & auto-demotion", "evaluation", "P0_CRITICAL"),
    ActivitySpec("ACT-10", "Model intake, SHA-256 manifest & Model Card", "governance", "P0_CRITICAL", True),
    ActivitySpec("ACT-11", "OSI / custom licence review & legal clearance", "governance", "P0_CRITICAL", True),
    ActivitySpec("ACT-12", "Red-team clearance & egress proof sign-off", "security", "P0_CRITICAL", True),
    ActivitySpec("ACT-13", "Data-residency, retention & DPIA approval", "privacy", "P0_CRITICAL", True),
    ActivitySpec("ACT-14", "GPU budget, token chargeback & TCO review", "finops", "P1_HIGH"),
    ActivitySpec("ACT-15", "Caller discovery & model deprecation retirement", "governance", "P1_HIGH"),
    ActivitySpec("ACT-16", "On-call toil review & error-budget freeze", "infra_sre", "P1_HIGH"),
)


@dataclass(frozen=True)
class RaciAuditFinding:
    """A structural, governance, or bus-factor defect detected in a RACI matrix."""

    severity: str       # "ERROR", "WARNING"
    code: str           # e.g. "NO_ACCOUNTABLE", "MULTI_ACCOUNTABLE", "BUS_FACTOR_ONE", "SOD_CONFLICT"
    activity_id: str
    message: str


@dataclass(frozen=True)
class DepartureShockResult:
    """Impact assessment if a single named individual leaves or is suddenly unavailable."""

    departed_member: str
    orphaned_r_activities: List[str]
    orphaned_a_activities: List[str]
    degraded_to_bus_factor_one: List[str]
    critical_outage_fraction: float


@dataclass(frozen=True)
class RaciAuditReport:
    """Complete RACI structural, segregation-of-duties, and bus-factor audit."""

    org_name: str
    total_activities: int
    bus_factor_by_activity: Dict[str, int]
    min_bus_factor: int
    critical_bus_factor_one_count: int
    spof_concentration_by_person: Dict[str, float]
    highest_concentration_person: str
    highest_concentration_share: float
    sod_violations: int
    structural_errors: int
    findings: List[RaciAuditFinding]
    departure_shocks: List[DepartureShockResult]
    audit_passed: bool

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        return out


def audit_raci_matrix(
    org_name: str,
    activities: Tuple[ActivitySpec, ...],
    raci_table: Dict[str, Dict[str, RaciCode]],
    roster: List[RosterMember],
    enforce_sod: bool = False,
    min_critical_bus_factor: int = 2,
) -> RaciAuditReport:
    """Audit a RACI matrix for structural soundness, SoD, and named-person bus factor.

    `raci_table` maps `activity_id -> {role_key: RaciCode}`.
    Each `RosterMember` lists `roles_held` (primary coverage) and `backup_roles`
    (cross-trained backup coverage able to step in during leave or departure).
    """
    findings: List[RaciAuditFinding] = []
    bus_factor_map: Dict[str, int] = {}
    sod_violations = 0
    structural_errors = 0

    # Map each role_key to qualified primary and backup named members
    role_to_primaries: Dict[str, Set[str]] = {}
    role_to_all_qualified: Dict[str, Set[str]] = {}
    for member in roster:
        for role in member.roles_held:
            role_to_primaries.setdefault(role, set()).add(member.name)
            role_to_all_qualified.setdefault(role, set()).add(member.name)
        for role in member.backup_roles:
            role_to_all_qualified.setdefault(role, set()).add(member.name)

    # Track per-person sole-R concentration across critical activities
    critical_activities = [a for a in activities if a.criticality == "P0_CRITICAL"]
    sole_owner_hits: Dict[str, int] = {m.name: 0 for m in roster}

    # Precompute qualified R and A person sets per activity for departure shocks
    act_r_people: Dict[str, Set[str]] = {}
    act_a_people: Dict[str, Set[str]] = {}

    for act in activities:
        assignments = raci_table.get(act.activity_id, {})
        r_roles = [role for role, code in assignments.items() if code == RaciCode.RESPONSIBLE]
        a_roles = [role for role, code in assignments.items() if code == RaciCode.ACCOUNTABLE]

        if len(a_roles) == 0:
            structural_errors += 1
            findings.append(
                RaciAuditFinding("ERROR", "NO_ACCOUNTABLE", act.activity_id, f"{act.name}: missing Accountable (A) role")
            )
        elif len(a_roles) > 1:
            structural_errors += 1
            findings.append(
                RaciAuditFinding(
                    "ERROR",
                    "MULTI_ACCOUNTABLE",
                    act.activity_id,
                    f"{act.name}: multiple Accountable (A) roles ({', '.join(a_roles)}) diffuse ownership",
                )
            )

        if len(r_roles) == 0:
            structural_errors += 1
            findings.append(
                RaciAuditFinding("ERROR", "NO_RESPONSIBLE", act.activity_id, f"{act.name}: missing Responsible (R) role")
            )

        # Qualified distinct individuals who can execute R
        r_people: Set[str] = set()
        for r_role in r_roles:
            r_people |= role_to_all_qualified.get(r_role, set())
        a_people: Set[str] = set()
        for a_role in a_roles:
            a_people |= role_to_all_qualified.get(a_role, set())

        act_r_people[act.activity_id] = r_people
        act_a_people[act.activity_id] = a_people

        bf = len(r_people)
        bus_factor_map[act.activity_id] = bf

        if bf == 0:
            structural_errors += 1
            findings.append(
                RaciAuditFinding("ERROR", "UNSTAFFED_ROLE", act.activity_id, f"{act.name}: no named roster member covers R")
            )
        elif act.criticality == "P0_CRITICAL" and bf < min_critical_bus_factor:
            sole_name = next(iter(r_people))
            sole_owner_hits[sole_name] = sole_owner_hits.get(sole_name, 0) + 1
            findings.append(
                RaciAuditFinding(
                    "WARNING",
                    "BUS_FACTOR_ONE",
                    act.activity_id,
                    f"{act.name}: P0 activity has bus factor {bf} (sole qualified engineer: {sole_name})",
                )
            )

        # Segregation-of-duties check: in regulated estates, the primary executor (R)
        # cannot be the sole approving authority (A) on SoD-sensitive gates.
        if enforce_sod and act.requires_segregation_of_duties and r_roles and a_roles:
            r_primaries: Set[str] = set()
            for r_role in r_roles:
                r_primaries |= role_to_primaries.get(r_role, set())
            a_primaries: Set[str] = set()
            for a_role in a_roles:
                a_primaries |= role_to_primaries.get(a_role, set())
            overlap = r_primaries & a_primaries
            if overlap and (len(a_primaries - r_primaries) == 0):
                sod_violations += 1
                findings.append(
                    RaciAuditFinding(
                        "ERROR",
                        "SOD_CONFLICT",
                        act.activity_id,
                        f"{act.name}: segregation-of-duties conflict — {', '.join(sorted(overlap))} holds both primary R and sole primary A",
                    )
                )

    # Departure shock analysis per roster member
    shocks: List[DepartureShockResult] = []
    crit_ids = {a.activity_id for a in critical_activities}
    denom_crit = max(1, len(crit_ids))
    for member in roster:
        orphaned_r: List[str] = []
        orphaned_a: List[str] = []
        degraded_bf1: List[str] = []
        for act in activities:
            r_set = act_r_people[act.activity_id]
            a_set = act_a_people[act.activity_id]
            if member.name in r_set:
                remaining_r = r_set - {member.name}
                if len(remaining_r) == 0:
                    orphaned_r.append(act.activity_id)
                elif len(remaining_r) == 1 and act.criticality == "P0_CRITICAL":
                    degraded_bf1.append(act.activity_id)
            if member.name in a_set and len(a_set - {member.name}) == 0:
                orphaned_a.append(act.activity_id)

        crit_orphaned = len([aid for aid in orphaned_r if aid in crit_ids])
        shocks.append(
            DepartureShockResult(
                departed_member=member.name,
                orphaned_r_activities=orphaned_r,
                orphaned_a_activities=orphaned_a,
                degraded_to_bus_factor_one=degraded_bf1,
                critical_outage_fraction=round(crit_orphaned / denom_crit, 4),
            )
        )

    spof_concentration = {
        name: round(hits / denom_crit, 4) for name, hits in sole_owner_hits.items()
    }
    if spof_concentration:
        top_person, top_share = max(spof_concentration.items(), key=lambda kv: (kv[1], kv[0]))
        if top_share == 0.0:
            top_person = "none"
    else:
        top_person, top_share = "none", 0.0

    min_bf = min(bus_factor_map.values()) if bus_factor_map else 0
    bf1_crit_count = sum(
        1 for a in critical_activities if bus_factor_map.get(a.activity_id, 0) < min_critical_bus_factor
    )
    audit_passed = (structural_errors == 0) and (sod_violations == 0) and (bf1_crit_count == 0)

    return RaciAuditReport(
        org_name=org_name,
        total_activities=len(activities),
        bus_factor_by_activity=bus_factor_map,
        min_bus_factor=min_bf,
        critical_bus_factor_one_count=bf1_crit_count,
        spof_concentration_by_person=spof_concentration,
        highest_concentration_person=top_person,
        highest_concentration_share=top_share,
        sod_violations=sod_violations,
        structural_errors=structural_errors,
        findings=findings,
        departure_shocks=shocks,
        audit_passed=audit_passed,
    )


@dataclass(frozen=True)
class TeamCharter:
    """Formal executable Inference Platform Team Charter artefact."""

    org_name: str
    effective_date: str
    mission: str
    operating_mode_summary: str
    slo_and_fallback_policy: str
    in_scope: Tuple[str, ...]
    explicit_non_goals: Tuple[str, ...]
    roster: List[RosterMember]
    interfaces: List[InterfaceContract]
    raci_table: Dict[str, Dict[str, str]]
    raci_audit: RaciAuditReport
    quarterly_review_triggers: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "org_name": self.org_name,
            "effective_date": self.effective_date,
            "mission": self.mission,
            "operating_mode_summary": self.operating_mode_summary,
            "slo_and_fallback_policy": self.slo_and_fallback_policy,
            "in_scope": list(self.in_scope),
            "explicit_non_goals": list(self.explicit_non_goals),
            "roster": [
                {
                    **asdict(m),
                    "roles_held": list(m.roles_held),
                    "backup_roles": list(m.backup_roles),
                }
                for m in self.roster
            ],
            "interfaces": [
                {
                    **asdict(ic),
                    "domain": ic.domain.value,
                    "joint_artefacts": list(ic.joint_artefacts),
                }
                for ic in self.interfaces
            ],
            "raci_table": self.raci_table,
            "raci_audit": self.raci_audit.to_dict(),
            "quarterly_review_triggers": list(self.quarterly_review_triggers),
        }


def generate_charter(
    org_name: str,
    effective_date: str,
    mission: str,
    operating_mode_summary: str,
    slo_and_fallback_policy: str,
    in_scope: Tuple[str, ...],
    explicit_non_goals: Tuple[str, ...],
    roster: List[RosterMember],
    interfaces: List[InterfaceContract],
    raci_table: Dict[str, Dict[str, RaciCode]],
    enforce_sod: bool = False,
    min_critical_bus_factor: int = 2,
    quarterly_review_triggers: Optional[Tuple[str, ...]] = None,
) -> TeamCharter:
    """Generate a validated Inference Platform Team Charter with embedded RACI audit."""
    audit = audit_raci_matrix(
        org_name=org_name,
        activities=CANONICAL_ACTIVITIES,
        raci_table=raci_table,
        roster=roster,
        enforce_sod=enforce_sod,
        min_critical_bus_factor=min_critical_bus_factor,
    )
    serialised_raci = {
        act_id: {role: code.value for role, code in mapping.items()}
        for act_id, mapping in raci_table.items()
    }
    triggers = quarterly_review_triggers or (
        "Monthly addressable API + GPU spend changes by > 25% quarter-over-quarter",
        "Operational SRE toil exceeds 40% for two consecutive sprints",
        "Any P0 activity drops to bus factor 1 due to resignation or extended leave",
        "Regulatory change alters data-residency, licence, or audit retention obligations",
    )
    return TeamCharter(
        org_name=org_name,
        effective_date=effective_date,
        mission=mission,
        operating_mode_summary=operating_mode_summary,
        slo_and_fallback_policy=slo_and_fallback_policy,
        in_scope=in_scope,
        explicit_non_goals=explicit_non_goals,
        roster=roster,
        interfaces=interfaces,
        raci_table=serialised_raci,
        raci_audit=audit,
        quarterly_review_triggers=triggers,
    )


def render_charter_markdown(charter: TeamCharter) -> str:
    """Render a TeamCharter into clean, audit-ready Markdown."""
    lines = [
        f"# Inference Platform Team Charter — {charter.org_name}",
        f"**Effective Date:** {charter.effective_date}",
        "",
        "## 1. Mission",
        charter.mission,
        "",
        "## 2. Operating Mode & SLO Policy",
        f"- **Operating Mode:** {charter.operating_mode_summary}",
        f"- **SLO & Fallback Policy:** {charter.slo_and_fallback_policy}",
        "",
        "## 3. Scope and Explicit Non-Goals",
        "**In Scope:**",
    ]
    lines.extend(f"- {item}" for item in charter.in_scope)
    lines.append("")
    lines.append("**Explicit Non-Goals:**")
    lines.extend(f"- {item}" for item in charter.explicit_non_goals)
    lines.append("")
    lines.append("## 4. Enterprise Interface Contracts")
    lines.append("| Domain | Counterpart | Review SLA | Emergency Escalation | Veto Authority |")
    lines.append("|---|---|---|---|---|")
    for ic in charter.interfaces:
        lines.append(
            f"| {ic.domain.value} | {ic.counterpart_name} ({ic.counterpart_role}) "
            f"| {ic.review_sla_business_days} bus. days | {ic.emergency_escalation_hours} h "
            f"| {ic.veto_authority} |"
        )
    lines.append("")
    lines.append(
        f"## 5. RACI Audit Summary — Passed: `{charter.raci_audit.audit_passed}` "
        f"(Min Bus Factor: {charter.raci_audit.min_bus_factor}, "
        f"SoD Violations: {charter.raci_audit.sod_violations}, "
        f"Top SPOF: {charter.raci_audit.highest_concentration_person} "
        f"at {charter.raci_audit.highest_concentration_share:.1%})"
    )
    return "\n".join(lines)


def _standard_raci_table() -> Dict[str, Dict[str, RaciCode]]:
    """Baseline five-discipline + three-interface RACI table."""
    R, A, C, I = RaciCode.RESPONSIBLE, RaciCode.ACCOUNTABLE, RaciCode.CONSULTED, RaciCode.INFORMED
    return {
        "ACT-01": {"inference": R, "platform_lead": A, "sre": C, "eval": C},
        "ACT-02": {"inference": R, "steward": A, "eval": C, "infosec": I},
        "ACT-03": {"platform": R, "platform_lead": A, "infosec": C, "sre": C},
        "ACT-04": {"sre": R, "platform_lead": A, "platform": C, "finops": I},
        "ACT-05": {"sre": R, "platform_lead": A, "inference": C},
        "ACT-06": {"sre": R, "platform_lead": A, "infosec": C, "dpo": I},
        "ACT-07": {"sre": R, "platform_lead": A, "platform": R, "finops": I},
        "ACT-08": {"eval": R, "eval_approver": A, "inference": C, "steward": C},
        "ACT-09": {"eval": R, "platform_lead": A, "sre": C, "inference": C},
        "ACT-10": {"steward": R, "steward_approver": A, "inference": C, "dpo": C},
        "ACT-11": {"steward": R, "dpo": A, "infosec": I},
        "ACT-12": {"infosec": A, "sre": R, "steward": C, "dpo": I},
        "ACT-13": {"dpo": A, "steward": R, "infosec": C, "platform": I},
        "ACT-14": {"finops": A, "platform_lead": R, "sre": C, "platform": C},
        "ACT-15": {"steward": R, "platform_lead": A, "platform": R, "dpo": I},
        "ACT-16": {"sre": R, "platform_lead": A, "finops": I},
    }


def build_saffron_charter_inputs(remediated: bool = True) -> Dict[str, object]:
    """Build Saffron Ledger Services charter inputs (before and after SPOF remediation)."""
    if not remediated:
        # Before remediation: Meera Iyer is the classic single point of failure across
        # inference, platform, stewardship, and technical leadership.
        roster = [
            RosterMember(
                "Meera Iyer", "Principal Inference & Platform Lead", 1.0,
                roles_held=("platform_lead", "inference", "platform", "steward", "steward_approver"),
                backup_roles=(), oncall_eligible=True,
            ),
            RosterMember(
                "Rohan Desai", "Platform / SRE Engineer", 1.0,
                roles_held=("sre",), backup_roles=(), oncall_eligible=True,
            ),
            RosterMember(
                "Kavya Menon", "Evaluation & Quantisation Engineer", 0.5,
                roles_held=("eval", "eval_approver"), backup_roles=(), oncall_eligible=False,
            ),
            RosterMember(
                "Arjun Rao", "Head of Engineering", 0.10,
                roles_held=(), backup_roles=("platform_lead",), oncall_eligible=False,
            ),
            RosterMember(
                "Daniel Okafor", "CISO", 0.10,
                roles_held=("infosec",), backup_roles=(), oncall_eligible=False,
            ),
            RosterMember(
                "Leena Kapoor", "Data Protection Officer", 0.15,
                roles_held=("dpo",), backup_roles=(), oncall_eligible=False,
            ),
            RosterMember(
                "Farah Siddiqui", "CFO / FinOps Sponsor", 0.05,
                roles_held=("finops",), backup_roles=(), oncall_eligible=False,
            ),
        ]
    else:
        # After remediation: cross-trained backups across every P0 role, dedicated evaluation
        # lead, deputy interfaces in InfoSec/DPO/FinOps, eliminating bus-factor-1 vulnerabilities.
        roster = [
            RosterMember(
                "Meera Iyer", "Lead Inference & Platform Engineer", 1.0,
                roles_held=("platform_lead", "inference"),
                backup_roles=("platform", "sre", "steward"), oncall_eligible=True,
            ),
            RosterMember(
                "Rohan Desai", "ML Platform & AI Infra SRE", 1.0,
                roles_held=("platform", "sre"),
                backup_roles=("inference", "platform_lead"), oncall_eligible=True,
            ),
            RosterMember(
                "Kavya Menon", "Inference & Evaluation Lead", 1.0,
                roles_held=("eval", "steward"),
                backup_roles=("inference", "platform", "sre"), oncall_eligible=True,
            ),
            RosterMember(
                "Arjun Rao", "Head of Engineering", 0.15,
                roles_held=("eval_approver", "steward_approver"),
                backup_roles=("platform_lead", "eval", "steward"), oncall_eligible=False,
            ),
            RosterMember(
                "Daniel Okafor", "CISO", 0.10,
                roles_held=("infosec",), backup_roles=("sre",), oncall_eligible=False,
            ),
            RosterMember(
                "Priya Nair", "Security Engineering Lead (InfoSec Deputy)", 0.10,
                roles_held=(), backup_roles=("infosec", "steward"), oncall_eligible=False,
            ),
            RosterMember(
                "Leena Kapoor", "Data Protection Officer", 0.15,
                roles_held=("dpo",), backup_roles=("steward_approver",), oncall_eligible=False,
            ),
            RosterMember(
                "Vikram Kulkarni", "Privacy Counsel (DPO Deputy)", 0.05,
                roles_held=(), backup_roles=("dpo", "eval_approver"), oncall_eligible=False,
            ),
            RosterMember(
                "Farah Siddiqui", "CFO / FinOps Sponsor", 0.05,
                roles_held=("finops",), backup_roles=(), oncall_eligible=False,
            ),
            RosterMember(
                "Neha Joshi", "Senior FinOps Analyst", 0.10,
                roles_held=(), backup_roles=("finops", "platform"), oncall_eligible=False,
            ),
        ]

    interfaces = [
        InterfaceContract(
            domain=InterfaceDomain.INFOSEC,
            counterpart_role="CISO",
            counterpart_name="Daniel Okafor",
            joint_artefacts=("Egress proof (Lab 4.2B)", "Red-team clearance", "Gateway authN & OLLAMA_NO_CLOUD policy"),
            review_sla_business_days=5,
            emergency_escalation_hours=2,
            veto_authority="Unilateral production block on egress breach, expired red-team receipt, or unauthenticated endpoint",
            cadence="Bi-weekly security sync + quarterly red-team recertification",
        ),
        InterfaceContract(
            domain=InterfaceDomain.DPO_LEGAL,
            counterpart_role="Data Protection Officer",
            counterpart_name="Leena Kapoor",
            joint_artefacts=("OSI/Custom Licence Register", "EU Residency & Transfer Map (ADR-0002)", "30-day Transcript Retention Policy"),
            review_sla_business_days=5,
            emergency_escalation_hours=4,
            veto_authority="Mandatory sign-off on any non-OSI licence, new client-data processing path, or EU cross-border route",
            cadence="Monthly governance review + pre-launch DPIA gate",
        ),
        InterfaceContract(
            domain=InterfaceDomain.FINOPS_FINANCE,
            counterpart_role="Chief Financial Officer",
            counterpart_name="Farah Siddiqui",
            joint_artefacts=("Monthly Token & GPU Chargeback Ledger", "Team+GPU vs API Break-Even Tracker", "Quarterly Capex/Reservation Review"),
            review_sla_business_days=7,
            emergency_escalation_hours=24,
            veto_authority="Budget freeze if unapproved GPU expansion or fallback spend exceeds +15% monthly variance",
            cadence="Monthly invoice reconciliation + quarterly TCO re-baseline",
        ),
    ]

    return {
        "org_name": "Saffron Ledger Services" + (" (Remediated Pod)" if remediated else " (Pre-Remediation SPOF)"),
        "effective_date": "2027-01-15",
        "mission": (
            "Operate Saffron Ledger's hybrid self-hosted and serverless inference gateway "
            "with verifiable cost discipline, EU/India compliance, and zero engineer burnout."
        ),
        "operating_mode_summary": "Stage 1 Lean Hybrid Pod (3.0 dedicated FTEs + 0.55 fractional governance); business-hours SLO with automated commercial API fallback.",
        "slo_and_fallback_policy": (
            "99.5% self-hosted availability during IST business hours (08:30-19:30 Mon-Fri); "
            "off-hours GPU faults automatically drain to zero-retention commercial/serverless API "
            "via gateway circuit-breaker; zero overnight waking pages until roster reaches >= 6 SRE/platform engineers."
        ),
        "in_scope": (
            "Production AI gateway, tenant metering, and generation-profile registry",
            "Self-hosted and serverless open-weight endpoints for tax-notice triage, invoice extraction, drafting, and policy assistant",
            "ADR-0002 EU 30-day standby fallback readiness and quarterly failover verification",
            "Golden-set release gating, quantisation pinning, and Model Card recertification",
        ),
        "explicit_non_goals": (
            "24/7 overnight self-hosted GPU paging before headcount reaches >= 6 rostered engineers",
            "Self-hosting frontier contract-review or coding-assistant workloads while API economics dominate",
            "Bespoke application UI ownership (owned by product teams consuming the gateway)",
            "Pre-training foundation models from scratch",
        ),
        "roster": roster,
        "interfaces": interfaces,
        "raci_table": _standard_raci_table(),
        "enforce_sod": True,
        "min_critical_bus_factor": 2,
    }


def build_nilgiri_charter_inputs() -> Dict[str, object]:
    """Build Nilgiri Labs lean startup charter inputs (6 total staff, fractional ownership)."""
    roster = [
        RosterMember(
            "Karthik Subramanian", "CTO & Founding Engineer", 0.20,
            roles_held=("platform_lead", "inference", "steward", "dpo", "finops", "steward_approver"),
            backup_roles=("platform", "sre", "eval", "infosec"), oncall_eligible=False,
        ),
        RosterMember(
            "Ananya Krishnan", "Senior Product & ML Engineer", 0.15,
            roles_held=("platform", "sre", "eval", "eval_approver", "infosec"),
            backup_roles=("inference", "platform_lead", "steward", "dpo", "finops"), oncall_eligible=False,
        ),
    ]
    interfaces = [
        InterfaceContract(
            domain=InterfaceDomain.INFOSEC,
            counterpart_role="CTO (Merged Security Hat)",
            counterpart_name="Karthik Subramanian",
            joint_artefacts=("Localhost binding check", "API key rotation", "Stop-token regression test"),
            review_sla_business_days=2,
            emergency_escalation_hours=4,
            veto_authority="Blocks release if desktop tool leaks keys or breaks streaming parser",
            cadence="Weekly Friday engineering checklist (with disk cache_report.py)",
        ),
        InterfaceContract(
            domain=InterfaceDomain.DPO_LEGAL,
            counterpart_role="External Startup Counsel (On-Demand)",
            counterpart_name="Retained Legal Counsel",
            joint_artefacts=("OSI-only model shortlist", "Hosted API customer ToS"),
            review_sla_business_days=5,
            emergency_escalation_hours=24,
            veto_authority="Blocks non-OSI weights in commercial desktop/MaaS products",
            cadence="Per new commercial model family or revenue threshold check",
        ),
        InterfaceContract(
            domain=InterfaceDomain.FINOPS_FINANCE,
            counterpart_role="CEO / Co-Founder",
            counterpart_name="Founding Team",
            joint_artefacts=("Monthly USD 1,900 API invoice tracker", "IndiaAI compute grant application"),
            review_sla_business_days=3,
            emergency_escalation_hours=24,
            veto_authority="Hard cap at USD 3,000/month API spend before re-evaluating routing",
            cadence="Monthly burn-rate review",
        ),
    ]
    return {
        "org_name": "Nilgiri Labs (Coimbatore, 6-Person Startup)",
        "effective_date": "2027-01-15",
        "mission": "Deliver low-cost coding-agent and diff-summary inference using serverless open-weight APIs and one desk-side 128 GB box without diverting product engineering into 24/7 infrastructure ops.",
        "operating_mode_summary": "Fractional Platform Ownership (0.35 combined FTE across 2 founders/senior engineers); serverless-first with local desk-side dev box.",
        "slo_and_fallback_policy": "Best-effort business-hours support on desk-side 128 GB box; production customer traffic routed through managed serverless open-weight endpoints with commercial API fallback; strictly zero 24/7 on-call rotation.",
        "in_scope": (
            "Serverless open-weight routing for narrow coding subtasks (commit messages, diff summaries)",
            "Desk-side 128 GB box maintenance, Friday cache cleanup, and OSI-only model shortlist",
            "Held-out diff regression test and streaming UTF-8 parser checks",
        ),
        "explicit_non_goals": (
            "Hiring dedicated SRE or Inference Engineers while API spend remains below USD 15,000/month",
            "Operating dedicated cloud H100 nodes or a 24/7 paging rota",
            "Custom non-OSI model licence negotiations",
        ),
        "roster": roster,
        "interfaces": interfaces,
        "raci_table": _standard_raci_table(),
        "enforce_sod": False,
        "min_critical_bus_factor": 2,
    }


def build_aldermoor_charter_inputs() -> Dict[str, object]:
    """Build Aldermoor Health Data GmbH strict regulated air-gap charter inputs."""
    roster = [
        RosterMember(
            "Dr. Lukas Weber", "Head of AI Infrastructure & Platform Lead", 1.0,
            roles_held=("platform_lead",), backup_roles=("sre", "platform"), oncall_eligible=True,
        ),
        RosterMember(
            "Hannah Lindner", "Lead Inference Engineer", 1.0,
            roles_held=("inference",), backup_roles=("platform",), oncall_eligible=True,
        ),
        RosterMember(
            "Tobias Brandt", "Inference & ML Platform Engineer", 1.0,
            roles_held=("platform",), backup_roles=("inference", "sre"), oncall_eligible=True,
        ),
        RosterMember(
            "Katrin Vogel", "Senior AI Infrastructure SRE", 1.0,
            roles_held=("sre",), backup_roles=("platform", "platform_lead"), oncall_eligible=True,
        ),
        RosterMember(
            "Stefan Richter", "AI Infrastructure SRE", 1.0,
            roles_held=("sre",), backup_roles=("inference",), oncall_eligible=True,
        ),
        RosterMember(
            "Dr. Miriam Hoffmann", "Independent Evaluation Lead", 0.75,
            roles_held=("eval",), backup_roles=("steward",), oncall_eligible=False,
        ),
        RosterMember(
            "Jonas Becker", "Clinical Validation Chair (Evaluation Approver)", 0.25,
            roles_held=("eval_approver",), backup_roles=("eval",), oncall_eligible=False,
        ),
        RosterMember(
            "Clara Neumann", "Dedicated Model Steward", 1.0,
            roles_held=("steward",), backup_roles=("eval",), oncall_eligible=False,
        ),
        RosterMember(
            "Dr. Martin Schulz", "Change Board Chair (Steward Approver)", 0.25,
            roles_held=("steward_approver",), backup_roles=("dpo",), oncall_eligible=False,
        ),
        RosterMember(
            "Anja Krause", "Chief Information Security Officer", 0.25,
            roles_held=("infosec",), backup_roles=("steward_approver",), oncall_eligible=False,
        ),
        RosterMember(
            "Dr. Felix Wagner", "Data Protection Officer (GDPR / EU AI Act)", 0.25,
            roles_held=("dpo",), backup_roles=("infosec",), oncall_eligible=False,
        ),
        RosterMember(
            "Sabine Albrecht", "Head of Finance & Controlling", 0.15,
            roles_held=("finops",), backup_roles=("platform_lead",), oncall_eligible=False,
        ),
    ]
    interfaces = [
        InterfaceContract(
            domain=InterfaceDomain.INFOSEC,
            counterpart_role="CISO & Air-Gap Security Officer",
            counterpart_name="Anja Krause",
            joint_artefacts=("Signed SHA-256 One-Way Transfer Manifest", "Zero-Egress Firewall Proof", "Offline Wheelhouse Digest"),
            review_sla_business_days=5,
            emergency_escalation_hours=1,
            veto_authority="Absolute block on any unverified binary, outbound connection attempt, or unpinned dependency",
            cadence="Every air-gap transfer window + monthly firewall audit",
        ),
        InterfaceContract(
            domain=InterfaceDomain.DPO_LEGAL,
            counterpart_role="EU Data Protection Officer",
            counterpart_name="Dr. Felix Wagner",
            joint_artefacts=("Strict OSI-Only Licence Proof", "GDPR Art. 35 DPIA", "EU AI Act Technical File & Nightly Replay Audit"),
            review_sla_business_days=10,
            emergency_escalation_hours=2,
            veto_authority="Absolute block on any custom/non-OSI licence inside the air gap or unapproved cross-border transfer",
            cadence="Monthly Change Board session + semi-annual regulatory audit",
        ),
        InterfaceContract(
            domain=InterfaceDomain.FINOPS_FINANCE,
            counterpart_role="Head of Finance & Controlling",
            counterpart_name="Sabine Albrecht",
            joint_artefacts=("Air-Gap Node 36-Month Capex Depreciation Schedule", "Sovereign Partition Exit-Cost Reserve"),
            review_sla_business_days=10,
            emergency_escalation_hours=24,
            veto_authority="Approves hardware refresh cycles and sovereign-cloud capacity commitments",
            cadence="Quarterly capital & compliance budget review",
        ),
    ]
    return {
        "org_name": "Aldermoor Health Data GmbH (Leipzig, Air-Gapped Regulated Estate)",
        "effective_date": "2027-01-15",
        "mission": "Operate air-gapped EU clinical records summarisation with strict segregation of duties, cryptographic provenance, OSI-only licensing, and audit-grade reproducibility.",
        "operating_mode_summary": "Regulated Segregated Team (6.5+ FTEs across five distinct disciplines + independent Change Board); clinical-shift support with local 2x4-GPU replica hot-standby.",
        "slo_and_fallback_policy": "99.9% clinical-window availability (06:00-22:00 CET) backed by 2 active 4-GPU replicas on the 8x H100 air-gapped node; overnight batch queue drains automatically if one replica degrades; zero external API fallback permitted inside the air gap.",
        "in_scope": (
            "Air-gapped 8x H100 serving node (2x4-GPU HA replicas) and offline Python wheelhouse",
            "One-way signed manifest ingestion of weights, tokenisers, templates, and OSI LICENSE files",
            "Nightly vLLM batch-invariant replay verification (2% output sample)",
            "Sovereign-cloud partition governance for pseudonymised clinical-coding hints (60-day exit SLA)",
        ),
        "explicit_non_goals": (
            "Any external API fallback or internet egress from the air-gapped clinical segment",
            "Custom non-OSI model licences inside the air gap",
            "Self-approval of model promotions by the engineer who built or quantised the artefact",
        ),
        "roster": roster,
        "interfaces": interfaces,
        "raci_table": _standard_raci_table(),
        "enforce_sod": True,
        "min_critical_bus_factor": 2,
    }
