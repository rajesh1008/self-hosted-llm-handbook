"""Speculative decoding reference algorithms, analytical calculators, and simulators.

Companion package for Unit 40 (Speculative decoding) of
*The Self-Hosted LLM Handbook — Definitive Mastery Edition*.
"""

from shlh.specdecode.verifier import (
    DistributionMetrics,
    SequenceVerificationResult,
    SpeculativeStepResult,
    broken_threshold_sample,
    compute_acceptance_rate,
    compute_residual_distribution,
    exact_marginal_distribution,
    kl_divergence,
    run_tvd_convergence_experiment,
    speculative_sample_single,
    total_variation_distance,
    verify_draft_sequence,
)
from shlh.specdecode.economics import (
    CrossoverAnalysis,
    DraftFamilySpec,
    HardwareSpec,
    ModelWorkloadSpec,
    RooflinePoint,
    breakeven_acceptance_rate,
    draft_family_catalogue,
    expected_accepted_tokens,
    find_crossover_batch_size,
    hardware_catalogue,
    optimal_lookahead,
    simulate_batch_crossover,
    tree_expected_accepted_tokens,
    wall_clock_speedup,
)
from shlh.specdecode.ngram import (
    DraftCandidate,
    NgramBenchmarkResult,
    PromptLookupDrafter,
    SuffixAutomatonDrafter,
    benchmark_drafter_on_corpus,
    synthetic_saffron_corpora,
)

__all__ = [
    "DistributionMetrics",
    "SequenceVerificationResult",
    "SpeculativeStepResult",
    "broken_threshold_sample",
    "compute_acceptance_rate",
    "compute_residual_distribution",
    "exact_marginal_distribution",
    "kl_divergence",
    "run_tvd_convergence_experiment",
    "speculative_sample_single",
    "total_variation_distance",
    "verify_draft_sequence",
    "CrossoverAnalysis",
    "DraftFamilySpec",
    "HardwareSpec",
    "ModelWorkloadSpec",
    "RooflinePoint",
    "breakeven_acceptance_rate",
    "draft_family_catalogue",
    "expected_accepted_tokens",
    "find_crossover_batch_size",
    "hardware_catalogue",
    "optimal_lookahead",
    "simulate_batch_crossover",
    "tree_expected_accepted_tokens",
    "wall_clock_speedup",
    "DraftCandidate",
    "NgramBenchmarkResult",
    "PromptLookupDrafter",
    "SuffixAutomatonDrafter",
    "benchmark_drafter_on_corpus",
    "synthetic_saffron_corpora",
]
