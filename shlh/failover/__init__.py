"""Unit 68 / Chapter 68: Fallback, degradation and multi-provider failover.

Public package exports for:
- Multi-signal failure taxonomy and sliding-window circuit breakers (`breaker.py`)
- Analytical retry-storm amplification, decorrelated jitter, and retry budgets (`retry.py`)
- Priority load shedding, quality-tier degradation, egress/spend caps, and running cases (`degradation.py`)
"""

from shlh.failover.breaker import (
    BreakerConfig,
    BreakerSnapshot,
    BreakerState,
    FailureClass,
    OutcomeEvent,
    SlidingWindowCircuitBreaker,
    binomial_false_trip_probability,
    classify_inference_failure,
)
from shlh.failover.degradation import (
    DegradationDecision,
    DegradationPlan,
    EgressPolicy,
    EmergencySpendGuard,
    EndpointSpec,
    FailoverController,
    PriorityLoadShedder,
    PriorityTier,
    QualityTier,
    SpendCapConfig,
    WorkloadDemand,
    compute_degradation_economics,
    run_aldermoor_airgap_scenario,
    run_nilgiri_reboot_scenario,
    run_saffron_surge_failover_scenario,
)
from shlh.failover.retry import (
    BackoffStrategy,
    RetryBudget,
    RetryBudgetConfig,
    RetryStormResult,
    compute_backoff_ms,
    fixed_point_retry_amplification,
    nested_retry_effective_attempts,
    simulate_retry_storm,
)

__all__ = [
    # breaker
    "BreakerConfig",
    "BreakerSnapshot",
    "BreakerState",
    "FailureClass",
    "OutcomeEvent",
    "SlidingWindowCircuitBreaker",
    "binomial_false_trip_probability",
    "classify_inference_failure",
    # retry
    "BackoffStrategy",
    "RetryBudget",
    "RetryBudgetConfig",
    "RetryStormResult",
    "compute_backoff_ms",
    "fixed_point_retry_amplification",
    "nested_retry_effective_attempts",
    "simulate_retry_storm",
    # degradation & cases
    "DegradationDecision",
    "DegradationPlan",
    "EgressPolicy",
    "EmergencySpendGuard",
    "EndpointSpec",
    "FailoverController",
    "PriorityLoadShedder",
    "PriorityTier",
    "QualityTier",
    "SpendCapConfig",
    "WorkloadDemand",
    "compute_degradation_economics",
    "run_aldermoor_airgap_scenario",
    "run_nilgiri_reboot_scenario",
    "run_saffron_surge_failover_scenario",
]
