"""Full-lifecycle economics of model specialisation (Unit 64 / Ch 17.8).

Provides exact calculators for:
- Loaded upfront specialisation cost (data/legal, labelling/teacher distillation,
  experiment-sweep GPU & engineering hours, eval/red-team, registry/rollout).
- Cost per delivered correct answer (CDCA) and quality-adjusted unit cost across
  specialised 8B LoRA/distilled models, unadapted medium models, and frontier APIs.
- Ongoing maintenance and base-model refresh tax (discrete refresh events and
  steady-state amortised drag).
- Closed-form break-even monthly volume V*, simple & discounted payback periods,
  double-dip refresh detection, 24-month DCF/NPV, API-deflation sensitivity, and
  tornado sensitivity analysis.
- Synthetic running-case portfolios for Saffron Ledger Services (all 7 workloads),
  Nilgiri Labs (cash-burn ceiling), and Aldermoor Health Data GmbH (air-gapped
  compliance-value and CapEx deferral accounting).
"""

from shlh.spececon.lifecycle import (
    FX_INR_PER_USD,
    LifecycleCostSpec,
    LoadedUpfrontBreakdown,
    ServingOptionSpec,
    ArchetypeComparisonRow,
    compute_upfront_lifecycle_cost,
    quality_adjusted_unit_cost,
    cost_per_delivered_correct_answer,
    compute_refresh_tax,
    compare_three_archetypes,
)
from shlh.spececon.payback import (
    MonthlyCashFlowRow,
    PaybackResult,
    TornadoDriver,
    DominanceCell,
    breakeven_monthly_volume,
    evaluate_specialisation_economics,
    run_tornado_sensitivity,
    compute_dominance_map,
)
from shlh.spececon.cases import (
    WorkloadSpecCase,
    NilgiriCaseResult,
    AldermoorCaseResult,
    build_saffron_seven_workloads,
    evaluate_saffron_portfolio,
    evaluate_nilgiri_cases,
    evaluate_aldermoor_cases,
    blueprint_worked_example_8,
)

__all__ = [
    "FX_INR_PER_USD",
    "LifecycleCostSpec",
    "LoadedUpfrontBreakdown",
    "ServingOptionSpec",
    "ArchetypeComparisonRow",
    "compute_upfront_lifecycle_cost",
    "quality_adjusted_unit_cost",
    "cost_per_delivered_correct_answer",
    "compute_refresh_tax",
    "compare_three_archetypes",
    "MonthlyCashFlowRow",
    "PaybackResult",
    "TornadoDriver",
    "DominanceCell",
    "breakeven_monthly_volume",
    "evaluate_specialisation_economics",
    "run_tornado_sensitivity",
    "compute_dominance_map",
    "WorkloadSpecCase",
    "NilgiriCaseResult",
    "AldermoorCaseResult",
    "build_saffron_seven_workloads",
    "evaluate_saffron_portfolio",
    "evaluate_nilgiri_cases",
    "evaluate_aldermoor_cases",
    "blueprint_worked_example_8",
]
