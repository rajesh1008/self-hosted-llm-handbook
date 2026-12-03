"""FinOps for self-hosted LLM inference (Unit 99 / Chapter 24.6).

Provides:
  - Four-level GPU utilisation hierarchy and automated waste reclamation (`utilisation`)
  - Exact newsvendor / multi-tier GPU capacity portfolio optimiser (`portfolio`)
  - Monthly unit-cost CFO variance waterfall (chained + LMDI) and engineering ROI (`waterfall`)
  - Saffron Ledger Q4 CFO FinOps review and contrasting case analyses (`saffron_review`)
"""

from shlh.finops.portfolio import (
    CapacityPricing,
    PortfolioEvaluation,
    SpotPenaltyModel,
    critical_fractile_2tier,
    evaluate_portfolio,
    generate_synthetic_diurnal_demand,
    optimise_capacity_portfolio,
    solve_coupled_critical_reserve,
)
from shlh.finops.saffron_review import (
    SAFFRON_FTE_MONTHLY_USD,
    SAFFRON_INR_PER_USD,
    SAFFRON_OCT_API_SPEND_USD,
    ContrastingCaseSummary,
    build_saffron_q4_review,
)
from shlh.finops.utilisation import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    H100_MIG_PROFILES,
    HOURS_PER_MONTH,
    EndpointTelemetry,
    FleetWasteReport,
    ReclamationPolicy,
    UtilisationSnapshot,
    WasteFinding,
    audit_fleet_waste,
    evaluate_endpoint_waste,
    recommend_mig_profile,
)
from shlh.finops.waterfall import (
    EngineeringLever,
    LeverROI,
    VarianceWaterfall,
    WorkloadPeriodMetrics,
    compute_variance_waterfall,
    evaluate_engineering_roi,
    log_mean,
    speculative_decoding_speedup,
)

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "CapacityPricing",
    "ContrastingCaseSummary",
    "EndpointTelemetry",
    "EngineeringLever",
    "FleetWasteReport",
    "H100_MIG_PROFILES",
    "HOURS_PER_MONTH",
    "LeverROI",
    "PortfolioEvaluation",
    "ReclamationPolicy",
    "SAFFRON_FTE_MONTHLY_USD",
    "SAFFRON_INR_PER_USD",
    "SAFFRON_OCT_API_SPEND_USD",
    "SpotPenaltyModel",
    "UtilisationSnapshot",
    "VarianceWaterfall",
    "WasteFinding",
    "WorkloadPeriodMetrics",
    "audit_fleet_waste",
    "build_saffron_q4_review",
    "compute_variance_waterfall",
    "critical_fractile_2tier",
    "evaluate_endpoint_waste",
    "evaluate_engineering_roi",
    "evaluate_portfolio",
    "generate_synthetic_diurnal_demand",
    "log_mean",
    "optimise_capacity_portfolio",
    "recommend_mig_profile",
    "solve_coupled_critical_reserve",
    "speculative_decoding_speedup",
]
