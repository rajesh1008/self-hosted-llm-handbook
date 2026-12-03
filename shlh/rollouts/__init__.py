"""Safe rollouts and rollbacks (Decision Framework 12) companion package.

Provides:
  - gates: Decision Framework 12 state machine, change-surface risk classifier,
    and atomic versioned alias + cache-epoch registry.
  - shadow: Dark-launch shadow traffic teeing simulator and divergence scorer.
  - msprt: Always-valid sequential hypothesis testing (Gaussian & Beta-Binomial
    mSPRT), monotonic session-sticky consistent routing, and automated canary
    rollback controller.
  - bluegreen: Cold-start anatomy, prefix-cache invalidation wave, and
    warm-standby cost/cutover calculator.
"""

from .bluegreen import (
    ColdStartBreakdown,
    CutoverStrategyComparison,
    ModelPoolSpec,
    compare_cutover_strategies,
    compute_cold_start_breakdown,
    compute_drain_window,
)
from .gates import (
    AliasRegistry,
    ChangeSurfaceAssessment,
    Gate1Evidence,
    Gate2Evidence,
    Gate3StageEvidence,
    Gate4Evidence,
    GatePolicy,
    ReleaseArtifact,
    RolloutState,
    RolloutStateMachine,
    TransitionRecord,
    assess_change_surface,
)
from .msprt import (
    AlwaysValidMonitor,
    CanaryControllerConfig,
    CanaryDecision,
    CanaryObservation,
    CanaryRollbackController,
    PeekingSimulationResult,
    SessionStickyRouter,
    beta_binomial_evalue,
    gaussian_msprt_evalue,
    one_sided_gaussian_msprt_evalue,
    simulate_canary_stream,
    simulate_peeking_inflation,
)
from .shadow import (
    ShadowDiffReport,
    ShadowObservation,
    ShadowTeeSimulation,
    evaluate_shadow_run,
    generate_synthetic_shadow_observations,
    has_stop_token_leak,
    jensen_shannon_divergence_bits,
    percentile,
    simulate_shadow_teeing,
    token_jaccard,
)

__all__ = [
    "AliasRegistry",
    "AlwaysValidMonitor",
    "CanaryControllerConfig",
    "CanaryDecision",
    "CanaryObservation",
    "CanaryRollbackController",
    "ChangeSurfaceAssessment",
    "ColdStartBreakdown",
    "CutoverStrategyComparison",
    "Gate1Evidence",
    "Gate2Evidence",
    "Gate3StageEvidence",
    "Gate4Evidence",
    "GatePolicy",
    "ModelPoolSpec",
    "PeekingSimulationResult",
    "ReleaseArtifact",
    "RolloutState",
    "RolloutStateMachine",
    "SessionStickyRouter",
    "ShadowDiffReport",
    "ShadowObservation",
    "ShadowTeeSimulation",
    "TransitionRecord",
    "assess_change_surface",
    "beta_binomial_evalue",
    "compare_cutover_strategies",
    "compute_cold_start_breakdown",
    "compute_drain_window",
    "evaluate_shadow_run",
    "gaussian_msprt_evalue",
    "generate_synthetic_shadow_observations",
    "has_stop_token_leak",
    "jensen_shannon_divergence_bits",
    "one_sided_gaussian_msprt_evalue",
    "percentile",
    "simulate_canary_stream",
    "simulate_peeking_inflation",
    "simulate_shadow_teeing",
    "token_jaccard",
]
