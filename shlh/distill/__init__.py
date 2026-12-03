"""Knowledge distillation objectives, governance hard gates, and fleet economics.

Companion package for Unit 59 (Distillation: teaching small models from large
ones) of The Self-Hosted LLM Handbook. All simulations and case calculators are
deterministic on CPU (Tier T0) using NumPy and the Python standard library.
"""

from .economics import (
    DistillationCapex,
    LogitStorageEstimate,
    PathwaySpec,
    PathwayResult,
    AirGapPipelineEstimate,
    compute_logit_storage,
    evaluate_pathway,
    compare_pathways,
    compute_breakeven_volume,
    estimate_aldermoor_airgap_pipeline,
    build_saffron_triage_scenarios,
)
from .governance import (
    DistillationRequest,
    GateCheck,
    GateVerdict,
    ProvenanceManifest,
    TeacherSpec,
    evaluate_distillation_gate,
    verify_provenance_manifest,
    build_case_study_gate_scenarios,
)
from .objectives import (
    CapacityGapPoint,
    ExposureBiasResult,
    KLTrainResult,
    ReasoningDistillScenario,
    analyse_capacity_ceiling,
    analyse_reasoning_distillation,
    cross_entropy,
    forward_kl,
    generalised_jsd,
    kd_loss_and_grad,
    numeric_grad_kd_loss,
    reverse_kl,
    simulate_exposure_bias,
    softmax,
    train_kl_student,
)

__all__ = [
    "AirGapPipelineEstimate",
    "CapacityGapPoint",
    "DistillationCapex",
    "DistillationRequest",
    "ExposureBiasResult",
    "GateCheck",
    "GateVerdict",
    "KLTrainResult",
    "LogitStorageEstimate",
    "PathwayResult",
    "PathwaySpec",
    "ProvenanceManifest",
    "ReasoningDistillScenario",
    "TeacherSpec",
    "analyse_capacity_ceiling",
    "analyse_reasoning_distillation",
    "build_case_study_gate_scenarios",
    "build_saffron_triage_scenarios",
    "compare_pathways",
    "compute_breakeven_volume",
    "compute_logit_storage",
    "cross_entropy",
    "estimate_aldermoor_airgap_pipeline",
    "evaluate_distillation_gate",
    "evaluate_pathway",
    "forward_kl",
    "generalised_jsd",
    "kd_loss_and_grad",
    "numeric_grad_kd_loss",
    "reverse_kl",
    "simulate_exposure_bias",
    "softmax",
    "train_kl_student",
    "verify_provenance_manifest",
]
