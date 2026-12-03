"""Framework 8 — The Specialisation Ladder (Unit 53 / Consolidated Ch 16.1).

Companion engineering package providing:
- Error-decomposition diagnostics with Wilson confidence intervals and
  analytical LoRA parameter / catastrophic-forgetting bounds.
- Prompt-compression break-even analysis, LoRA ROI, NPV, and base-model
  rotation re-training tax calculators.
- The Framework 8 rung-recommendation decision engine with hard capability,
  governance, data-rights, economic, and non-regression gates.
"""

from shlh.specladder.diagnostics import (
    ErrorCategory,
    ErrorDecompositionReport,
    ForgettingEstimate,
    decompose_errors,
    estimate_catastrophic_forgetting,
    lora_parameter_budget,
    wilson_interval,
)
from shlh.specladder.economics import (
    FRONTIER_TIER,
    MID_TIER,
    SMALL_TIER,
    LoRAInvestment,
    LoRAROIResult,
    PromptCompressionBreakeven,
    TokenPricing,
    WorkloadTraffic,
    compute_prompt_compression_breakeven,
    evaluate_lora_roi,
    monthly_api_cost,
    prompt_compression_saving_per_call,
    rotation_tax_sensitivity,
)
from shlh.specladder.ladder import (
    RUNG_SPECS,
    CapabilityProfile,
    GateCheck,
    LadderDecision,
    Rung,
    RungSpec,
    evaluate_escalation,
)

__all__ = [
    "CapabilityProfile",
    "ErrorCategory",
    "ErrorDecompositionReport",
    "FRONTIER_TIER",
    "ForgettingEstimate",
    "GateCheck",
    "LadderDecision",
    "LoRAInvestment",
    "LoRAROIResult",
    "MID_TIER",
    "PromptCompressionBreakeven",
    "RUNG_SPECS",
    "Rung",
    "RungSpec",
    "SMALL_TIER",
    "TokenPricing",
    "WorkloadTraffic",
    "compute_prompt_compression_breakeven",
    "decompose_errors",
    "estimate_catastrophic_forgetting",
    "evaluate_escalation",
    "evaluate_lora_roi",
    "lora_parameter_budget",
    "monthly_api_cost",
    "prompt_compression_saving_per_call",
    "rotation_tax_sensitivity",
    "wilson_interval",
]
