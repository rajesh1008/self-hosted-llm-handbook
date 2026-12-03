"""Reinforcement fine-tuning with verifiable rewards (RLVR / GRPO) toolkit.

Unit 58 (Consolidated Chapter 17, Sections 17.4-17.5) reference library for
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.

Modules
-------
grpo
    Policy-gradient primitives: PPO GAE advantages, GRPO & Dr. GRPO group
    normalisation, Schulman k3 KL estimator, clipped surrogate objective with
    asymmetric Clip-Higher support, and a deterministic NumPy RLVR policy
    trainer on Saffron Ledger's synthetic tax-notice triage environment.
verifiers
    Deterministic programmatic verifiers for GST/TDS tax-notice structured
    triage (both flawed-fallback and hardened editions) and unit-test code
    patches, plus a five-pathology RLVR diagnostics monitor.
economics
    Exact binary-GiB VRAM budgets (PPO vs GRPO vs LoRA-GRPO), disaggregated
    rollout-vs-trainer step timing & weight-sync latency models, and honest
    SFT/DPO/RLVR payback calculators for Saffron Ledger, Nilgiri Labs and
    Aldermoor Health Data.
"""

from shlh.rlvr.economics import (
    ClusterTopologySpec,
    PaybackScenario,
    PaybackVerdict,
    StepTimingBreakdown,
    VRAMBreakdown,
    compare_rlvr_economics,
    estimate_rl_vram_gib,
    model_distributed_rlvr_step,
)
from shlh.rlvr.grpo import (
    GroupAdvantageResult,
    RLVRRunResult,
    SurrogateMetrics,
    TaxTriagePolicyEnv,
    compute_group_advantages,
    compute_ppo_gae_advantages,
    grpo_surrogate_loss,
    run_rlvr_training,
    schulman_k3_kl,
)
from shlh.rlvr.verifiers import (
    CodePatchResult,
    DiagnosticAlert,
    DiagnosticReport,
    RLVRDiagnosticsMonitor,
    StepTelemetry,
    TaxNoticeCase,
    VerificationResult,
    build_synthetic_tax_notice_cases,
    verify_code_patch_unit_tests,
    verify_tax_notice_output,
)

__all__ = [
    "ClusterTopologySpec",
    "CodePatchResult",
    "DiagnosticAlert",
    "DiagnosticReport",
    "GroupAdvantageResult",
    "PaybackScenario",
    "PaybackVerdict",
    "RLVRDiagnosticsMonitor",
    "RLVRRunResult",
    "StepTelemetry",
    "StepTimingBreakdown",
    "SurrogateMetrics",
    "TaxNoticeCase",
    "TaxTriagePolicyEnv",
    "VRAMBreakdown",
    "VerificationResult",
    "build_synthetic_tax_notice_cases",
    "compare_rlvr_economics",
    "compute_group_advantages",
    "compute_ppo_gae_advantages",
    "estimate_rl_vram_gib",
    "grpo_surrogate_loss",
    "model_distributed_rlvr_step",
    "run_rlvr_training",
    "schulman_k3_kl",
    "verify_code_patch_unit_tests",
    "verify_tax_notice_output",
]
