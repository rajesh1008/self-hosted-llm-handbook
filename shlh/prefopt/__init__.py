"""Preference optimisation reference algorithms, dataset auditors, and VRAM calculators.

Original Unit 57 (Consolidated Chapter 17, Sections 17.1-17.3) of
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
All routines are pure NumPy / Python standard library for deterministic
Tier T0 CPU execution and verification.
"""

from shlh.prefopt.objectives import (
    PreferencePairBatch,
    UnpairedFeedbackBatch,
    LossAndGrad,
    TrainingTrace,
    log_sigmoid,
    sigmoid,
    bradley_terry_loss_and_grad,
    dpo_loss_and_grad,
    simpo_loss_and_grad,
    ipo_loss_and_grad,
    orpo_loss_and_grad,
    kto_loss_and_grad,
    SoftmaxPreferenceEnv,
    build_displacement_benchmark_env,
    build_saffron_email_env,
    simulate_preference_training,
    simulate_kto_unpaired_training,
)
from shlh.prefopt.audit import (
    PreferenceRecord,
    UnpairedRecord,
    DatasetAuditReport,
    ClinicalAuditReport,
    generate_saffron_email_pairs,
    generate_saffron_unpaired_telemetry,
    generate_aldermoor_clinical_pairs,
    audit_preference_dataset,
    audit_clinical_wording_pairs,
    estimate_verbosity_hacking_margin,
    compute_cdpo_loss,
)
from shlh.prefopt.resources import (
    ModelSpec,
    MethodMemoryReport,
    HardwareFitResult,
    CATALOG_MODELS,
    estimate_method_resources,
    compare_preference_methods,
    evaluate_hardware_fit,
    estimate_saffron_email_prefopt_roi,
)

__all__ = [
    "PreferencePairBatch",
    "UnpairedFeedbackBatch",
    "LossAndGrad",
    "TrainingTrace",
    "log_sigmoid",
    "sigmoid",
    "bradley_terry_loss_and_grad",
    "dpo_loss_and_grad",
    "simpo_loss_and_grad",
    "ipo_loss_and_grad",
    "orpo_loss_and_grad",
    "kto_loss_and_grad",
    "SoftmaxPreferenceEnv",
    "build_displacement_benchmark_env",
    "build_saffron_email_env",
    "simulate_preference_training",
    "simulate_kto_unpaired_training",
    "PreferenceRecord",
    "UnpairedRecord",
    "DatasetAuditReport",
    "ClinicalAuditReport",
    "generate_saffron_email_pairs",
    "generate_saffron_unpaired_telemetry",
    "generate_aldermoor_clinical_pairs",
    "audit_preference_dataset",
    "audit_clinical_wording_pairs",
    "estimate_verbosity_hacking_margin",
    "compute_cdpo_loss",
    "ModelSpec",
    "MethodMemoryReport",
    "HardwareFitResult",
    "CATALOG_MODELS",
    "estimate_method_resources",
    "compare_preference_methods",
    "evaluate_hardware_fit",
    "estimate_saffron_email_prefopt_roi",
]
