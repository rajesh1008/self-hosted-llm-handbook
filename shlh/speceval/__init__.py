"""Specialised-model evaluation, forgetting probes, robustness, and promotion records.

Companion package for Unit 60 (Evaluating a specialised model) of
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.

Modules
-------
paired_eval
    Paired base-vs-specialised statistical testing (exact McNemar, paired
    bootstrap CIs, non-inferiority gates, severe-failure zero-tolerance veto),
    catastrophic forgetting & safety-refusal probe evaluation, and analytical
    safety-replay recovery modelling.
robustness
    Distribution-shift slice robustness analysis, Simpson's-paradox aggregate
    masking detector, long-context degradation & calibration (ECE/Brier)
    diagnostics, and structured-output / tool-calling contract verification.
promotion
    Immutable cryptographic Promotion Record builder, canonical SHA-256
    digest and HMAC integrity verification, multi-axis promotion gate
    evaluator, and Aldermoor air-gap change-board dossier compliance checks.
"""

from shlh.speceval.paired_eval import (
    ForgettingAxisResult,
    ForgettingReport,
    McNemarResult,
    PairedBootstrapResult,
    PairedEvalReport,
    PairedItemOutcome,
    ReplayCurvePoint,
    SafetyProbeReport,
    evaluate_forgetting_suite,
    evaluate_paired_outcomes,
    exact_mcnemar_test,
    paired_bootstrap_ci,
    simulate_replay_recovery_curve,
)
from shlh.speceval.promotion import (
    ArtefactDigests,
    GateThresholds,
    PromotionRecord,
    SignOff,
    VerificationResult,
    build_promotion_record,
    canonical_record_bytes,
    verify_promotion_record,
)
from shlh.speceval.robustness import (
    CalibrationSummary,
    ContractCheckResult,
    ContractSuiteReport,
    RobustnessReport,
    SliceMetrics,
    SliceOutcome,
    compute_calibration_metrics,
    evaluate_contract_suite,
    evaluate_robustness_slices,
    validate_invoice_contract,
    validate_tool_call_contract,
)

__all__ = [
    "ArtefactDigests",
    "CalibrationSummary",
    "ContractCheckResult",
    "ContractSuiteReport",
    "ForgettingAxisResult",
    "ForgettingReport",
    "GateThresholds",
    "McNemarResult",
    "PairedBootstrapResult",
    "PairedEvalReport",
    "PairedItemOutcome",
    "PromotionRecord",
    "ReplayCurvePoint",
    "RobustnessReport",
    "SafetyProbeReport",
    "SignOff",
    "SliceMetrics",
    "SliceOutcome",
    "VerificationResult",
    "build_promotion_record",
    "canonical_record_bytes",
    "compute_calibration_metrics",
    "evaluate_contract_suite",
    "evaluate_forgetting_suite",
    "evaluate_paired_outcomes",
    "evaluate_robustness_slices",
    "exact_mcnemar_test",
    "paired_bootstrap_ci",
    "simulate_replay_recovery_curve",
    "validate_invoice_contract",
    "validate_tool_call_contract",
    "verify_promotion_record",
]
