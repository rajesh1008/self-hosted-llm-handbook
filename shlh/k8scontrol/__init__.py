"""shlh.k8scontrol — Kubernetes LLM inference control-plane selection toolkit.

Companion package for Original Unit 77 (Consolidated Chapter 19.6: Choosing the
control plane) in *The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
"""

from shlh.k8scontrol.adr import (
    ADRBundle,
    OrganisationProfile,
    build_case_profiles,
    generate_adr,
)
from shlh.k8scontrol.matrix import (
    BYTES_PER_GB_DEC,
    BYTES_PER_GIB_BIN,
    COGNITIVE_LOAD_COEFFS,
    CRITERIA_KEYS,
    CRITERIA_LABELS,
    GIB_TO_GB,
    ControlPlaneSpec,
    build_control_plane_catalogue,
)
from shlh.k8scontrol.portability import (
    HORIZON_MONTHS,
    K8S_MINOR_UPGRADES_3YR,
    WORKING_DAYS_PER_MONTH,
    ExitCostBreakdown,
    FleetEconomics,
    ThreeYearCostReport,
    estimate_exit_cost,
    estimate_three_year_tco,
    run_portability_sensitivity_grid,
)
from shlh.k8scontrol.scorer import (
    CandidateEvaluation,
    CriticalWeightThreshold,
    HardGates,
    PerturbationResult,
    ScoringReport,
    check_hard_gates,
    compute_oat_thresholds,
    compute_weighted_score,
    evaluate_control_planes,
    normalise_weights,
    run_weight_perturbation,
)

__all__ = [
    "ADRBundle",
    "BYTES_PER_GB_DEC",
    "BYTES_PER_GIB_BIN",
    "COGNITIVE_LOAD_COEFFS",
    "CRITERIA_KEYS",
    "CRITERIA_LABELS",
    "CandidateEvaluation",
    "ControlPlaneSpec",
    "CriticalWeightThreshold",
    "ExitCostBreakdown",
    "FleetEconomics",
    "GIB_TO_GB",
    "HORIZON_MONTHS",
    "HardGates",
    "K8S_MINOR_UPGRADES_3YR",
    "OrganisationProfile",
    "PerturbationResult",
    "ScoringReport",
    "ThreeYearCostReport",
    "WORKING_DAYS_PER_MONTH",
    "build_case_profiles",
    "build_control_plane_catalogue",
    "check_hard_gates",
    "compute_oat_thresholds",
    "compute_weighted_score",
    "estimate_exit_cost",
    "estimate_three_year_tco",
    "evaluate_control_planes",
    "generate_adr",
    "normalise_weights",
    "run_portability_sensitivity_grid",
    "run_weight_perturbation",
]
