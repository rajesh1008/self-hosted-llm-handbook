"""Companion package for Original Unit 112 (Consolidated Chapter 25.9).

What changes next: enduring disciplines and the quarterly refresh methodology.
"""

from shlh.cap_future.refresh import (
    DISCIPLINE_NAMES,
    FRAMEWORKS_1_TO_12,
    DisciplineAssessment,
    FrameworkMapping,
    build_five_day_refresh_sprint,
    score_enduring_disciplines,
)
from shlh.cap_future.sensitivity import (
    EstateEconomicsBaseline,
    ShockVector,
    breakeven_surface_grid,
    build_default_case_baselines,
    commitment_lockin_analysis,
    mg1_queue_wait_s,
    simulate_shock_scenario,
)
from shlh.cap_future.shocks import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    FORMAT_EFFECTIVE_BITS,
    HybridModelSpec,
    QuarterlyObservation,
    ReasoningBudgetProfile,
    ShockEvaluationReport,
    TriggerEvent,
    TriggerThresholds,
    effective_bits_per_param,
    evaluate_quarterly_triggers,
    evaluate_reasoning_budget,
    kv_and_state_bytes_per_sequence,
    moe_hybrid_decode_envelope,
    optimal_reasoning_budget,
    weight_footprint,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "DISCIPLINE_NAMES",
    "FORMAT_EFFECTIVE_BITS",
    "FRAMEWORKS_1_TO_12",
    "DisciplineAssessment",
    "EstateEconomicsBaseline",
    "FrameworkMapping",
    "HybridModelSpec",
    "QuarterlyObservation",
    "ReasoningBudgetProfile",
    "ShockEvaluationReport",
    "ShockVector",
    "TriggerEvent",
    "TriggerThresholds",
    "breakeven_surface_grid",
    "build_default_case_baselines",
    "build_five_day_refresh_sprint",
    "commitment_lockin_analysis",
    "effective_bits_per_param",
    "evaluate_quarterly_triggers",
    "evaluate_reasoning_budget",
    "kv_and_state_bytes_per_sequence",
    "mg1_queue_wait_s",
    "moe_hybrid_decode_envelope",
    "optimal_reasoning_budget",
    "score_enduring_disciplines",
    "simulate_shock_scenario",
    "weight_footprint",
]
