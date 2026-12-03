"""Incident response, Disaster Recovery, and Chaos Engineering toolkit for Unit 98.

Implements Mandatory Mastery Expansion E5.15 for self-hosted LLM estates:
- SEV1-SEV4 severity classification, ICS role validation, blameless causal-tree
  postmortem auditing, and GDPR / India DPDP / CERT-In / EU AI Act breach clocks.
- Multi-tier RPO/RTO critical-path DAG calculator across all six stateful LLM
  components, cryptographic immutable backup-and-restore drill verification, and
  multi-region DR topology cost-vs-RTO Pareto frontier solver.
- Steady-state chaos experiment runner with pre-flight blast-radius containment,
  automatic abort guards, and six reproducible LLM cluster fault-injection game days.
"""

from shlh.incidents.lifecycle import (
    ActionItem,
    CausalNode,
    IncidentMetrics,
    IncidentRecord,
    PostmortemAuditResult,
    PostmortemDocument,
    RegulatoryClock,
    RoleAssignment,
    SeverityLevel,
    audit_postmortem,
    calculate_availability,
    classify_severity,
    compute_regulatory_clocks,
    default_saffron_postmortem,
    validate_ics_roles,
)
from shlh.incidents.dr_planner import (
    BackupArtifact,
    DRTopologySpec,
    ParetoPoint,
    RestoreDrillReport,
    StatefulComponent,
    build_aldermoor_components,
    build_saffron_components,
    compute_component_rpo_rto,
    compute_critical_path_rto,
    default_dr_topologies,
    run_restore_drill,
    solve_dr_pareto,
)
from shlh.incidents.chaos_engine import (
    AbortGuardPolicy,
    BlastRadiusBudget,
    ChaosExperimentResult,
    ChaosScenarioSpec,
    SteadyStateHypothesis,
    TickTelemetry,
    default_chaos_scenarios,
    evaluate_preflight_guards,
    run_chaos_experiment,
    run_full_gameday_suite,
)

__all__ = [
    # lifecycle
    "ActionItem",
    "CausalNode",
    "IncidentMetrics",
    "IncidentRecord",
    "PostmortemAuditResult",
    "PostmortemDocument",
    "RegulatoryClock",
    "RoleAssignment",
    "SeverityLevel",
    "audit_postmortem",
    "calculate_availability",
    "classify_severity",
    "compute_regulatory_clocks",
    "default_saffron_postmortem",
    "validate_ics_roles",
    # dr_planner
    "BackupArtifact",
    "DRTopologySpec",
    "ParetoPoint",
    "RestoreDrillReport",
    "StatefulComponent",
    "build_aldermoor_components",
    "build_saffron_components",
    "compute_component_rpo_rto",
    "compute_critical_path_rto",
    "default_dr_topologies",
    "run_restore_drill",
    "solve_dr_pareto",
    # chaos_engine
    "AbortGuardPolicy",
    "BlastRadiusBudget",
    "ChaosExperimentResult",
    "ChaosScenarioSpec",
    "SteadyStateHypothesis",
    "TickTelemetry",
    "default_chaos_scenarios",
    "evaluate_preflight_guards",
    "run_chaos_experiment",
    "run_full_gameday_suite",
]
