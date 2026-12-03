"""Unit 91: Prompt injection, jailbreaks and data extraction security toolkit.

Provides deterministic Tier-T0 calculators, simulators and enforcers for:
- Probabilistic guardrail ROC / false-positive-tax and adaptive multi-turn bypass analysis
- Capability-based privilege-separated tool-call enforcement and deterministic egress/canary filtering
- Indirect prompt-injection simulation and correlated multi-layer residual-risk calculation
"""

from shlh.promptsec.guardrail_roc import (
    BinormalGuardrail,
    OperationalEconomics,
    RocOperatingPoint,
    adaptive_multiturn_asr,
    attention_dilution_share,
    independent_multiturn_asr,
    trials_to_breach,
)
from shlh.promptsec.privilege_enforcer import (
    CapabilityEnforcer,
    CapabilityToken,
    DecisionCode,
    EgressAuditResult,
    EgressFilter,
    EnforcementDecision,
    FieldRule,
    PrincipalContext,
    TaintLevel,
    TaintedValue,
    ToolCallRequest,
    ToolSpec,
    compute_approval_digest,
    default_saffron_enforcer,
)
from shlh.promptsec.injection_sim import (
    AttackScenario,
    DefenceLayer,
    PostureSimulationSummary,
    ResidualRiskResult,
    build_saffron_attack_corpus,
    correlated_pair_bypass,
    evaluate_residual_risk,
    simulate_all_postures,
)

__all__ = [
    "BinormalGuardrail",
    "OperationalEconomics",
    "RocOperatingPoint",
    "adaptive_multiturn_asr",
    "attention_dilution_share",
    "independent_multiturn_asr",
    "trials_to_breach",
    "CapabilityEnforcer",
    "CapabilityToken",
    "DecisionCode",
    "EgressAuditResult",
    "EgressFilter",
    "EnforcementDecision",
    "FieldRule",
    "PrincipalContext",
    "TaintLevel",
    "TaintedValue",
    "ToolCallRequest",
    "ToolSpec",
    "compute_approval_digest",
    "default_saffron_enforcer",
    "AttackScenario",
    "DefenceLayer",
    "PostureSimulationSummary",
    "ResidualRiskResult",
    "build_saffron_attack_corpus",
    "correlated_pair_bypass",
    "evaluate_residual_risk",
    "simulate_all_postures",
]
