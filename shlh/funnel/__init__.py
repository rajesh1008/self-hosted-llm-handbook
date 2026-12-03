"""Unit 31 — Five-stage non-compensatory model selection funnel (shlh.funnel).

Integrates Frameworks 2, 3, 4, 5, 6, 7 and 11 into a repeatable, auditable
selection pipeline that narrows 30+ open-weight candidates to a Pareto-optimal
shortlist of three finalists and one formally promoted winner, with sensitivity
analysis, re-evaluation triggers, and SHA-256-sealed Selection Record ADRs.
"""

from shlh.funnel.catalog import (
    CandidateModel,
    GoldenEvalObservation,
    HardwareTarget,
    WorkloadSpec,
    build_aldermoor_airgap_workload,
    build_candidate_catalog,
    build_nilgiri_deskside_workload,
    build_saffron_invoice_workload,
    build_saffron_knowledge_workload,
    get_hardware_targets,
)
from shlh.funnel.gates import (
    CandidateFunnelTrace,
    FunnelResult,
    MemoryEnvelope,
    StageVerdict,
    compute_cpca,
    compute_memory_and_latency_envelope,
    run_selection_funnel,
    wilson_lower_bound,
)
from shlh.funnel.pareto import (
    ReevaluationEvent,
    SelectionRecordADR,
    SensitivityPoint,
    TriggerDecision,
    build_selection_record_adr,
    compute_pareto_frontier,
    evaluate_reevaluation_triggers,
    find_error_cost_crossover,
    find_fertility_crossover,
    sweep_error_cost_and_utilisation,
    sweep_fertility_sensitivity,
)

__all__ = [
    "CandidateModel",
    "GoldenEvalObservation",
    "HardwareTarget",
    "WorkloadSpec",
    "build_candidate_catalog",
    "get_hardware_targets",
    "build_saffron_invoice_workload",
    "build_saffron_knowledge_workload",
    "build_nilgiri_deskside_workload",
    "build_aldermoor_airgap_workload",
    "MemoryEnvelope",
    "StageVerdict",
    "CandidateFunnelTrace",
    "FunnelResult",
    "wilson_lower_bound",
    "compute_memory_and_latency_envelope",
    "compute_cpca",
    "run_selection_funnel",
    "SensitivityPoint",
    "ReevaluationEvent",
    "TriggerDecision",
    "SelectionRecordADR",
    "compute_pareto_frontier",
    "sweep_fertility_sensitivity",
    "sweep_error_cost_and_utilisation",
    "find_fertility_crossover",
    "find_error_cost_crossover",
    "evaluate_reevaluation_triggers",
    "build_selection_record_adr",
]
