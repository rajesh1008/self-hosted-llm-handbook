"""Framework 11: The honest cost per million tokens (Unit 25 / Consolidated Ch. 24.2).

Pure-Python reference implementation for:
- Full loaded monthly TCO and honest cost per million useful tokens (`tco.py`)
- Equal-quality commercial API comparison, utilisation sweeps, and break-even solver (`comparator.py`)
- Sensitivity tornado analysis and Saffron Ledger / Nilgiri Labs / Aldermoor scenarios (`sensitivity.py`)

All monetary figures default to synthetic November 2026 planning assumptions
at the case-ledger exchange rate of Rs 90 per USD.
"""
from __future__ import annotations

from .tco import (
    HOURS_PER_MONTH,
    SECONDS_PER_MONTH,
    ComputeSpec,
    CostBreakdown,
    CurrencyConfig,
    FacilitySpec,
    LabourAndOpsSpec,
    OverheadSpec,
    TokenCostResult,
    capital_recovery_monthly,
    compute_honest_token_cost,
    effective_power_kw,
    useful_token_yield,
)
from .comparator import (
    ApiCostBreakdown,
    ApiPricingTier,
    BreakEvenResult,
    UtilisationPoint,
    WorkloadProfile,
    api_cost_breakdown,
    equal_quality_comparison,
    solve_breakeven_monthly_mtok,
    solve_breakeven_utilisation,
    utilisation_sweep,
)
from .sensitivity import (
    ScenarioSummary,
    TornadoBar,
    aldermoor_compliance_floor,
    baseline_h100_specs,
    nilgiri_cash_constrained_analysis,
    run_tornado_analysis,
    saffron_cfo_scrutiny,
    saffron_overnight_batch_invoice,
)

__all__ = [
    "HOURS_PER_MONTH",
    "SECONDS_PER_MONTH",
    "CurrencyConfig",
    "ComputeSpec",
    "FacilitySpec",
    "LabourAndOpsSpec",
    "OverheadSpec",
    "CostBreakdown",
    "TokenCostResult",
    "capital_recovery_monthly",
    "effective_power_kw",
    "useful_token_yield",
    "compute_honest_token_cost",
    "ApiPricingTier",
    "WorkloadProfile",
    "ApiCostBreakdown",
    "UtilisationPoint",
    "BreakEvenResult",
    "api_cost_breakdown",
    "utilisation_sweep",
    "solve_breakeven_utilisation",
    "solve_breakeven_monthly_mtok",
    "equal_quality_comparison",
    "TornadoBar",
    "ScenarioSummary",
    "baseline_h100_specs",
    "run_tornado_analysis",
    "saffron_cfo_scrutiny",
    "saffron_overnight_batch_invoice",
    "nilgiri_cash_constrained_analysis",
    "aldermoor_compliance_floor",
]
