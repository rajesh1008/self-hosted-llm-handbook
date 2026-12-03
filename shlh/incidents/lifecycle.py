"""Incident management lifecycle, causal-tree postmortem auditor, and regulatory breach clocks.

All synthetic incident timelines and organisational figures are deterministic Tier T0 CPU
reference models for the book's fictional running cases (Saffron Ledger Services,
Aldermoor Health Data GmbH, and Nilgiri Labs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple


class SeverityLevel(str, Enum):
    """Four-tier severity matrix calibrated for self-hosted LLM estates."""

    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"


# SLA matrix: (mtta_min, update_cadence_min, target_mitigation_min, postmortem_due_hours, requires_dpo_if_data)
SEVERITY_SLAS: Dict[SeverityLevel, Dict[str, object]] = {
    SeverityLevel.SEV1: {
        "name": "Critical production outage, sovereignty/PII breach, or severe silent semantic corruption",
        "mtta_min": 5,
        "update_cadence_min": 15,
        "target_mitigation_min": 60,
        "postmortem_due_hours": 48,
        "required_roles": ("IC", "OPS", "COMMS", "SCRIBE"),
        "exec_escalation_min": 15,
    },
    SeverityLevel.SEV2: {
        "name": "Major SLO degradation, single-AZ loss, or degraded fallback mode with user impact",
        "mtta_min": 15,
        "update_cadence_min": 30,
        "target_mitigation_min": 240,
        "postmortem_due_hours": 72,
        "required_roles": ("IC", "OPS", "COMMS"),
        "exec_escalation_min": 60,
    },
    SeverityLevel.SEV3: {
        "name": "Localised non-critical degradation, single redundant GPU loss with zero SLO breach",
        "mtta_min": 60,
        "update_cadence_min": 240,
        "target_mitigation_min": 1440,
        "postmortem_due_hours": 120,
        "required_roles": ("IC", "OPS"),
        "exec_escalation_min": None,
    },
    SeverityLevel.SEV4: {
        "name": "Minor operational hygiene defect, staging/tooling fault, no production SLO impact",
        "mtta_min": 480,
        "update_cadence_min": 1440,
        "target_mitigation_min": 4320,
        "postmortem_due_hours": None,
        "required_roles": ("OPS",),
        "exec_escalation_min": None,
    },
}

BLAME_ANTI_PATTERNS: Tuple[str, ...] = (
    "human error",
    "operator error",
    "engineer forgot",
    "developer forgot",
    "careless",
    "failed to check manually",
    "be more careful",
    "remind engineers",
    "retrain staff",
    "negligence",
)

VERIFIABLE_CONTROL_MARKERS: Tuple[str, ...] = (
    "ci",
    "test",
    "alert",
    "guard",
    "chaos",
    "lint",
    "policy",
    "opa",
    "kyverno",
    "terraform",
    "helm",
    "canary",
    "probe",
    "drill",
    "automated",
    "gate",
    "checksum",
    "sha256",
    "circuit",
    "slo",
)


@dataclass(frozen=True)
class IncidentRecord:
    """Structured incident record used for severity classification and regulatory clocks."""

    incident_id: str
    title: str
    detected_at_utc: datetime
    aware_at_utc: datetime
    availability_impact_pct: float  # 0.0 to 100.0 of production traffic failing or timed out
    ttft_p99_ratio_to_slo: float  # observed p99 TTFT / SLO threshold (e.g. 2.5 means 2.5x SLO)
    semantic_regression_pct: float  # drop in golden-set / schema-validity rate in percentage points
    involves_personal_data_breach: bool
    involves_high_risk_ai_serious_incident: bool
    affects_eu_data_subjects: bool
    affects_india_data_principals: bool
    is_indian_regulated_entity: bool
    critical_infrastructure_disruption: bool = False
    death_or_severe_harm: bool = False
    cross_tenant_leakage: bool = False
    has_active_workaround: bool = False


@dataclass(frozen=True)
class RoleAssignment:
    """Incident Command System (ICS) role assignment."""

    role: str  # IC, OPS, COMMS, SCRIBE, SEC_DPO
    assignee: str
    assigned_after_min: float


@dataclass(frozen=True)
class CausalNode:
    """Node in a blameless postmortem causal DAG."""

    node_id: str
    category: str  # trigger | contributing_factor | latent_condition | missing_barrier | impact
    description: str
    parents: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionItem:
    """Verifiable remediation item linked to at least one causal node."""

    action_id: str
    title: str
    owner: str
    due_days: int
    priority: str  # P0 | P1 | P2
    mitigates_node_id: str
    verification_artifact: str


@dataclass(frozen=True)
class PostmortemDocument:
    """Complete blameless postmortem representation."""

    incident_id: str
    severity: SeverityLevel
    summary: str
    t_detect_min: float
    t_ack_min: float
    t_diagnose_min: float
    t_mitigate_min: float
    t_verify_min: float
    causal_nodes: Tuple[CausalNode, ...]
    action_items: Tuple[ActionItem, ...]
    published_after_hours: float


@dataclass(frozen=True)
class PostmortemAuditResult:
    """Audit verdict on a blameless postmortem."""

    passed: bool
    score_pct: float
    mttr_min: float
    is_dag_acyclic: bool
    contributing_factor_count: int
    blame_findings: Tuple[str, ...]
    structural_findings: Tuple[str, ...]
    action_item_findings: Tuple[str, ...]
    sla_met: bool


@dataclass(frozen=True)
class RegulatoryClock:
    """Single statutory notification deadline derived from an incident's awareness timestamp."""

    regime: str
    authority: str
    article_or_rule: str
    window_hours: float
    deadline_utc: datetime
    elapsed_hours: float
    remaining_hours: float
    status: str  # ON_TRACK | URGENT | BREACHED
    mandatory_action: str


@dataclass(frozen=True)
class IncidentMetrics:
    """Availability and error-budget decomposition for an LLM serving tier."""

    slo_target: float
    mtbf_hours: float
    mttr_hours: float
    steady_state_availability: float
    monthly_error_budget_min: float
    single_incident_budget_burn_pct: float
    incidents_per_month_before_breach: float


def classify_severity(record: IncidentRecord) -> SeverityLevel:
    """Classify an AI-estate incident into SEV1-SEV4 using deterministic decision rules.

    Unlike stateless web services, LLM estates must escalate silent semantic corruption
    (e.g., broken stop tokens, schema failures, wrong LoRA adapter) and cross-tenant
    or regulated data leakage directly to SEV1/SEV2 even when HTTP 200 remains high.
    """
    if (
        record.cross_tenant_leakage
        or record.death_or_severe_harm
        or record.critical_infrastructure_disruption
        or (record.involves_personal_data_breach and not record.has_active_workaround)
        or record.availability_impact_pct >= 25.0
        or record.semantic_regression_pct >= 15.0
        or record.ttft_p99_ratio_to_slo >= 4.0
    ):
        return SeverityLevel.SEV1

    if (
        record.involves_personal_data_breach
        or record.involves_high_risk_ai_serious_incident
        or record.availability_impact_pct >= 5.0
        or record.semantic_regression_pct >= 5.0
        or record.ttft_p99_ratio_to_slo >= 2.0
    ):
        return SeverityLevel.SEV2

    if (
        record.availability_impact_pct > 0.0
        or record.semantic_regression_pct >= 1.0
        or record.ttft_p99_ratio_to_slo >= 1.25
    ):
        return SeverityLevel.SEV3

    return SeverityLevel.SEV4


def validate_ics_roles(
    severity: SeverityLevel,
    assignments: Sequence[RoleAssignment],
    requires_sec_dpo: bool = False,
) -> Dict[str, object]:
    """Verify ICS role coverage, separation of duties (IC != OPS on SEV1), and MTTA SLA."""
    sla = SEVERITY_SLAS[severity]
    required: Set[str] = set(sla["required_roles"])  # type: ignore[arg-type]
    if requires_sec_dpo:
        required.add("SEC_DPO")

    role_map: Dict[str, RoleAssignment] = {}
    findings: List[str] = []
    for a in assignments:
        role_upper = a.role.upper()
        if role_upper in role_map:
            findings.append(f"Duplicate assignment for role {role_upper}")
        role_map[role_upper] = a

    missing = sorted(required - set(role_map.keys()))
    if missing:
        findings.append(f"Missing required ICS roles for {severity.value}: {', '.join(missing)}")

    # Separation of duties: on SEV1, Incident Commander must not also be primary Operations Lead
    if severity == SeverityLevel.SEV1 and "IC" in role_map and "OPS" in role_map:
        if role_map["IC"].assignee.strip().lower() == role_map["OPS"].assignee.strip().lower():
            findings.append(
                "SEV1 separation-of-duties violation: IC and OPS assigned to the same person "
                f"({role_map['IC'].assignee}); IC must coordinate rather than debug live shells."
            )

    mtta_limit = float(sla["mtta_min"])  # type: ignore[arg-type]
    if "IC" in role_map and role_map["IC"].assigned_after_min > mtta_limit:
        findings.append(
            f"MTTA breach: IC assumed command at {role_map['IC'].assigned_after_min:.1f} min "
            f"(SLA <= {mtta_limit:.1f} min)."
        )

    return {
        "valid": len(findings) == 0,
        "severity": severity.value,
        "required_roles": sorted(required),
        "assigned_roles": sorted(role_map.keys()),
        "findings": findings,
    }


def _check_dag_acyclic(nodes: Sequence[CausalNode]) -> Tuple[bool, List[str]]:
    """Detect cycles and dangling parent references in a causal tree / DAG."""
    node_ids = {n.node_id for n in nodes}
    errors: List[str] = []
    adj: Dict[str, List[str]] = {n.node_id: [] for n in nodes}

    for n in nodes:
        for p in n.parents:
            if p not in node_ids:
                errors.append(f"Node '{n.node_id}' references unknown parent '{p}'")
            else:
                adj[p].append(n.node_id)

    # Kahn's topological sort for deterministic cycle detection
    in_degree: Dict[str, int] = {n.node_id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in node_ids:
                in_degree[n.node_id] += 1

    queue = [nid for nid, deg in in_degree.items() if deg == 0]
    visited = 0
    while queue:
        curr = queue.pop(0)
        visited += 1
        for nxt in adj[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    acyclic = visited == len(nodes)
    if not acyclic:
        errors.append("Causal graph contains a cycle; causal trees must be strictly acyclic DAGs.")
    return acyclic, errors


def audit_postmortem(doc: PostmortemDocument) -> PostmortemAuditResult:
    """Audit a postmortem for blameless language, multi-factor causal depth, and verifiable actions."""
    mttr_min = (
        doc.t_detect_min
        + doc.t_ack_min
        + doc.t_diagnose_min
        + doc.t_mitigate_min
        + doc.t_verify_min
    )
    if any(
        x < 0.0
        for x in (
            doc.t_detect_min,
            doc.t_ack_min,
            doc.t_diagnose_min,
            doc.t_mitigate_min,
            doc.t_verify_min,
        )
    ):
        raise ValueError("All MTTR phase durations must be non-negative.")

    blame_findings: List[str] = []
    structural_findings: List[str] = []
    action_findings: List[str] = []

    # 1. Blameless language check across summary, causal nodes, and action titles
    texts_to_scan: List[Tuple[str, str]] = [("summary", doc.summary)]
    for n in doc.causal_nodes:
        texts_to_scan.append((f"node:{n.node_id}", n.description))
    for a in doc.action_items:
        texts_to_scan.append((f"action:{a.action_id}", f"{a.title} {a.verification_artifact}"))

    for loc, text in texts_to_scan:
        lower = text.lower()
        for phrase in BLAME_ANTI_PATTERNS:
            if phrase in lower:
                blame_findings.append(f"Blame anti-pattern '{phrase}' detected in {loc}")

    # 2. Causal DAG structure & multi-factor requirement (reject single-root-cause fallacy)
    is_acyclic, dag_errors = _check_dag_acyclic(doc.causal_nodes)
    structural_findings.extend(dag_errors)

    node_ids = {n.node_id for n in doc.causal_nodes}
    categories = {n.category for n in doc.causal_nodes}
    contributing_count = sum(
        1
        for n in doc.causal_nodes
        if n.category in ("contributing_factor", "latent_condition", "missing_barrier")
    )
    if "trigger" not in categories:
        structural_findings.append("Causal tree is missing a 'trigger' node.")
    if "impact" not in categories:
        structural_findings.append("Causal tree is missing an 'impact' node.")
    if contributing_count < 2:
        structural_findings.append(
            f"Single-root-cause fallacy: only {contributing_count} contributing/latent/barrier "
            "node(s) identified (minimum 2 systemic factors required)."
        )

    # 3. Verifiable action items
    if not doc.action_items:
        action_findings.append("Postmortem has zero action items.")
    for item in doc.action_items:
        if not item.owner.strip():
            action_findings.append(f"Action {item.action_id} has no assigned owner.")
        if item.due_days <= 0 or (item.priority == "P0" and item.due_days > 14):
            action_findings.append(
                f"Action {item.action_id} has invalid due window ({item.due_days} d for {item.priority}; "
                "P0 must be <= 14 days)."
            )
        if item.mitigates_node_id not in node_ids:
            action_findings.append(
                f"Action {item.action_id} references unknown causal node '{item.mitigates_node_id}'."
            )
        verif_lower = item.verification_artifact.lower()
        if not any(marker in verif_lower for marker in VERIFIABLE_CONTROL_MARKERS):
            action_findings.append(
                f"Action {item.action_id} lacks an automated/verifiable control in verification_artifact "
                f"('{item.verification_artifact}')."
            )

    # 4. Publication SLA check
    due_hours = SEVERITY_SLAS[doc.severity]["postmortem_due_hours"]
    sla_met = True if due_hours is None else (doc.published_after_hours <= float(due_hours))  # type: ignore[arg-type]
    if not sla_met:
        structural_findings.append(
            f"Postmortem publication SLA missed: published at {doc.published_after_hours:.1f} h "
            f"(limit <= {due_hours} h for {doc.severity.value})."
        )

    total_penalties = (
        len(blame_findings) * 20
        + len(structural_findings) * 15
        + len(action_findings) * 15
    )
    score_pct = max(0.0, 100.0 - float(total_penalties))
    passed = (
        len(blame_findings) == 0
        and len(structural_findings) == 0
        and len(action_findings) == 0
        and is_acyclic
        and sla_met
    )

    return PostmortemAuditResult(
        passed=passed,
        score_pct=round(score_pct, 1),
        mttr_min=round(mttr_min, 2),
        is_dag_acyclic=is_acyclic,
        contributing_factor_count=contributing_count,
        blame_findings=tuple(blame_findings),
        structural_findings=tuple(structural_findings),
        action_item_findings=tuple(action_findings),
        sla_met=sla_met,
    )


def compute_regulatory_clocks(
    record: IncidentRecord,
    as_of_utc: datetime,
) -> List[RegulatoryClock]:
    """Compute all applicable statutory breach-notification clocks for an AI incident.

    Covers:
    - CERT-In Directions (28 Apr 2022): 6 hours for Indian regulated entities
    - EU GDPR Art. 33: 72 hours from awareness to supervisory authority
    - India DPDP Act 2023 & DPDP Rules: immediate intimation (modeled as <= 24 h operational
      ceiling for affected principals/DPBI) plus 72-hour detailed update to DPBI
    - EU AI Act (Reg. 2024/1689) Art. 73: 48 h (widespread infringement / critical infrastructure),
      240 h / 10 days (death), or 360 h / 15 days (standard serious incident)
    """
    if as_of_utc.tzinfo is None or record.aware_at_utc.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware UTC datetimes.")

    elapsed_hours = max(0.0, (as_of_utc - record.aware_at_utc).total_seconds() / 3600.0)
    clocks: List[RegulatoryClock] = []

    def _add_clock(
        regime: str,
        authority: str,
        article: str,
        window_h: float,
        action: str,
    ) -> None:
        deadline = record.aware_at_utc + timedelta(hours=window_h)
        remaining = window_h - elapsed_hours
        if remaining < 0.0:
            status = "BREACHED"
        elif remaining <= min(12.0, window_h * 0.25):
            status = "URGENT"
        else:
            status = "ON_TRACK"
        clocks.append(
            RegulatoryClock(
                regime=regime,
                authority=authority,
                article_or_rule=article,
                window_hours=window_h,
                deadline_utc=deadline,
                elapsed_hours=round(elapsed_hours, 2),
                remaining_hours=round(remaining, 2),
                status=status,
                mandatory_action=action,
            )
        )

    # 1. CERT-In 6-hour cyber-incident reporting clock (India entities)
    if record.is_indian_regulated_entity and (
        record.involves_personal_data_breach
        or record.cross_tenant_leakage
        or record.availability_impact_pct >= 25.0
    ):
        _add_clock(
            regime="India CERT-In Directions (2022)",
            authority="Indian Computer Emergency Response Team (CERT-In)",
            article="Direction (iv) & Annexure I (6-hour mandatory reporting)",
            window_h=6.0,
            action="Submit initial cyber-incident report and preserve 180-day ICT/gateway logs.",
        )

    # 2. EU GDPR Art. 33 (72 hours)
    if record.involves_personal_data_breach and record.affects_eu_data_subjects:
        _add_clock(
            regime="EU GDPR",
            authority="Lead EU Supervisory Authority (e.g. Sächsischer Datenschutzbeauftragter)",
            article="Article 33(1) (72 hours from awareness; Art. 34 for high-risk subjects)",
            window_h=72.0,
            action="File supervisory breach dossier (categories, approx. records, DPO contact, mitigation).",
        )

    # 3. India DPDP Act 2023 & DPDP Rules
    if record.involves_personal_data_breach and record.affects_india_data_principals:
        _add_clock(
            regime="India DPDP Act & Rules",
            authority="Data Protection Board of India (DPBI) & Affected Data Principals",
            article="Section 8(6) & DPDP Rule 7(1) (without delay initial intimation)",
            window_h=24.0,
            action="Send immediate plain-language notice to affected Data Principals and initial DPBI intimation.",
        )
        _add_clock(
            regime="India DPDP Act & Rules",
            authority="Data Protection Board of India (DPBI)",
            article="DPDP Rule 7(2) (72-hour detailed statutory update)",
            window_h=72.0,
            action="Submit updated facts, root-cause findings, risk mitigation, and remedial measures to DPBI.",
        )

    # 4. EU AI Act Art. 73 serious-incident clock
    if record.involves_high_risk_ai_serious_incident and record.affects_eu_data_subjects:
        if record.critical_infrastructure_disruption:
            window_h = 48.0
            art = "Article 73(3) (2 days / 48 hours — critical infrastructure or widespread infringement)"
        elif record.death_or_severe_harm:
            window_h = 240.0
            art = "Article 73(4) (10 days / 240 hours — death of a person)"
        else:
            window_h = 360.0
            art = "Article 73(2) (15 days / 360 hours — standard serious incident)"
        _add_clock(
            regime="EU AI Act (Reg. 2024/1689)",
            authority="National Market Surveillance Authority",
            article=art,
            window_h=window_h,
            action="Submit serious-incident causal notification and preserve immutable inference audit logs.",
        )

    clocks.sort(key=lambda c: c.window_hours)
    return clocks


def calculate_availability(
    slo_target: float,
    mtbf_hours: float,
    mttr_hours: float,
) -> IncidentMetrics:
    """Compute steady-state availability and monthly error-budget consumption.

    Uses a standard 30-day month (43,200 minutes = 720 hours).
    """
    if not (0.0 < slo_target < 1.0):
        raise ValueError("slo_target must be strictly between 0 and 1 (e.g. 0.999).")
    if mtbf_hours <= 0.0 or mttr_hours <= 0.0:
        raise ValueError("mtbf_hours and mttr_hours must be strictly positive.")

    availability = mtbf_hours / (mtbf_hours + mttr_hours)
    monthly_budget_min = (1.0 - slo_target) * 43_200.0
    mttr_min = mttr_hours * 60.0
    burn_pct = (mttr_min / monthly_budget_min) * 100.0
    incidents_before_breach = monthly_budget_min / mttr_min

    return IncidentMetrics(
        slo_target=slo_target,
        mtbf_hours=mtbf_hours,
        mttr_hours=mttr_hours,
        steady_state_availability=round(availability, 6),
        monthly_error_budget_min=round(monthly_budget_min, 2),
        single_incident_budget_burn_pct=round(burn_pct, 2),
        incidents_per_month_before_breach=round(incidents_before_breach, 2),
    )


def default_saffron_postmortem() -> PostmortemDocument:
    """Reference synthetic blameless postmortem for Saffron Ledger's mTLS + fallback incident."""
    return PostmortemDocument(
        incident_id="INC-2027-0318",
        severity=SeverityLevel.SEV1,
        summary=(
            "During Mumbai month-end tax-notice triage peak, an expired internal SPIFFE mTLS "
            "leaf certificate between the Inference Gateway and vLLM pods in Mumbai AZ-A "
            "triggered a 34% error spike across 18 minutes before automated circuit breaking "
            "drained traffic to Pune DR warm standby."
        ),
        t_detect_min=2.0,
        t_ack_min=3.0,
        t_diagnose_min=6.0,
        t_mitigate_min=5.0,
        t_verify_min=2.0,
        causal_nodes=(
            CausalNode(
                node_id="N1",
                category="latent_condition",
                description="cert-manager renewal webhook lost RBAC lease after cluster upgrade.",
                parents=(),
            ),
            CausalNode(
                node_id="N2",
                category="missing_barrier",
                description="No Prometheus SLO alert wired on x509_cert_expiry_seconds < 14 days.",
                parents=(),
            ),
            CausalNode(
                node_id="N3",
                category="trigger",
                description="Gateway-to-vLLM leaf certificate expired at 09:00 IST during peak load.",
                parents=("N1", "N2"),
            ),
            CausalNode(
                node_id="N4",
                category="contributing_factor",
                description="vLLM Envoy sidecar did not hot-reload rotated trust bundle without pod restart.",
                parents=("N3",),
            ),
            CausalNode(
                node_id="N5",
                category="impact",
                description="34% of Mumbai triage calls failed with TLS handshake 503 for 18 minutes.",
                parents=("N3", "N4"),
            ),
        ),
        action_items=(
            ActionItem(
                action_id="AI-1",
                title="Add Prometheus cert-expiry alert at 14d warning and 7d critical page",
                owner="Meera Iyer",
                due_days=5,
                priority="P0",
                mitigates_node_id="N2",
                verification_artifact="CI promtool unit test + synthetic expired-cert alert fire test",
            ),
            ActionItem(
                action_id="AI-2",
                title="Add monthly chaos game day injecting short-TTL mTLS cert expiry in canary",
                owner="Rohan Desai",
                due_days=10,
                priority="P0",
                mitigates_node_id="N4",
                verification_artifact="Automated chaos game-day scenario expired_mtls_cert in CI",
            ),
            ActionItem(
                action_id="AI-3",
                title="Enforce Kyverno policy blocking upgrades without cert-manager RBAC smoke probe",
                owner="Daniel Okafor",
                due_days=14,
                priority="P1",
                mitigates_node_id="N1",
                verification_artifact="Kyverno admission policy + Terraform post-upgrade probe test",
            ),
        ),
        published_after_hours=31.5,
    )
