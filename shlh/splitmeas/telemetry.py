"""Routed hybrid-fleet split telemetry, escalation matrices, CDCA and paired bootstrap CIs.

Implements exact accounting for multi-tier LLM routing and cascades across four canonical
tiers:
    - T1: Small / specialised local or on-device models (e.g. 4B–8B LoRA, laptop coder)
    - T2: Medium self-hosted models (e.g. 26B–32B FP8/BF16 multi-LoRA pool)
    - T3: Large self-hosted MoE models (e.g. 120B–235B MoE pool)
    - TF: Commercial frontier API (sovereign/EU-compliant fallback or primary)

Crucial accounting distinction enforced throughout:
    - Terminal traffic share w_k sums to 1.0 (counting timeouts/drops as an explicit
      terminal outcome when present) and records which tier delivered the final answer.
    - Invocation share a_k >= w_k sums to >= 1.0 because cascaded requests invoke an
      earlier tier, incur its latency and compute cost, and *also* invoke the escalated
      tier. Ignoring sunk cascade attempts systematically understates routed cost and
      tail latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import numpy as np


TIERS: Tuple[str, ...] = ("T1", "T2", "T3", "TF")
TERMINAL_STATES: Tuple[str, ...] = ("T1", "T2", "T3", "TF", "TIMEOUT")
TIER_INDEX: Dict[str, int] = {t: i for i, t in enumerate(TIERS)}
TERMINAL_INDEX: Dict[str, int] = {t: i for i, t in enumerate(TERMINAL_STATES)}


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and paired/unpaired bootstrap confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float
    std_err: float
    n_resamples: int
    confidence_level: float = 0.95

    def to_dict(self) -> Dict[str, float]:
        return {
            "estimate": round(self.estimate, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "std_err": round(self.std_err, 6),
            "n_resamples": int(self.n_resamples),
            "confidence_level": float(self.confidence_level),
        }


@dataclass(frozen=True)
class RequestTrace:
    """Single logged routed request trace from a heterogeneous fleet gateway.

    Attributes:
        request_id: Deterministic request identifier.
        workload: Workload name (e.g. ``invoice_extraction``).
        entry_tier: First inference tier invoked (one of ``TIERS``).
        terminal_tier: Final tier that produced the delivered response, or ``"TIMEOUT"``.
        hops: Ordered tuple of all inference tiers invoked (length >= 1).
        correct: Delivered correctness indicator (1.0 if correct, 0.0 if wrong or timed out).
        serve_cost_usd: Total variable serving cost across router, verifier, and ALL hops.
        sunk_cascade_cost_usd: Variable cost spent on non-terminal (rejected/escalated) hops.
        latency_ms: End-to-end wall-clock latency in milliseconds (router + all hops + verify).
        timed_out: True if client SLA deadline expired before a valid response was delivered.
        input_tokens: Total billable input tokens (primary request).
        output_tokens: Total billable output + reasoning tokens (delivered or terminal hop).
        error_cost_usd: Downstream business remediation cost incurred if ``correct == 0``.
        confidence_score: Router/Tier-1 confidence score in [0, 1] used by the escalation gate.
        slice_tag: Optional domain/language/traffic slice label for stratified diagnostics.
        weight: Scaling factor representing how many monthly requests this sample stands for.
    """

    request_id: int
    workload: str
    entry_tier: str
    terminal_tier: str
    hops: Tuple[str, ...]
    correct: float
    serve_cost_usd: float
    sunk_cascade_cost_usd: float
    latency_ms: float
    timed_out: bool
    input_tokens: int
    output_tokens: int
    error_cost_usd: float
    confidence_score: float = 1.0
    slice_tag: str = "default"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.entry_tier not in TIER_INDEX:
            raise ValueError(f"Unknown entry_tier: {self.entry_tier!r}")
        if self.terminal_tier not in TERMINAL_INDEX:
            raise ValueError(f"Unknown terminal_tier: {self.terminal_tier!r}")
        if not self.hops:
            raise ValueError("hops must be non-empty")
        for h in self.hops:
            if h not in TIER_INDEX:
                raise ValueError(f"Unknown hop tier: {h!r}")
        if not (0.0 <= self.correct <= 1.0):
            raise ValueError(f"correct must lie in [0, 1], got {self.correct}")
        if self.serve_cost_usd < 0.0 or self.sunk_cascade_cost_usd < 0.0:
            raise ValueError("Costs must be non-negative")
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms must be non-negative")
        if self.weight <= 0.0:
            raise ValueError("weight must be strictly positive")


@dataclass(frozen=True)
class TransitionMatrix:
    """Escalation transition counts and row-normalised probabilities (entry -> terminal)."""

    entry_tiers: Tuple[str, ...]
    terminal_states: Tuple[str, ...]
    counts: Tuple[Tuple[float, ...], ...]
    probabilities: Tuple[Tuple[float, ...], ...]
    overall_escalation_rate: float
    multi_hop_rate: float
    timeout_rate: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "entry_tiers": list(self.entry_tiers),
            "terminal_states": list(self.terminal_states),
            "counts": [[round(v, 2) for v in row] for row in self.counts],
            "probabilities": [[round(v, 6) for v in row] for row in self.probabilities],
            "overall_escalation_rate": round(self.overall_escalation_rate, 6),
            "multi_hop_rate": round(self.multi_hop_rate, 6),
            "timeout_rate": round(self.timeout_rate, 6),
        }


@dataclass(frozen=True)
class PerTierSummary:
    """Per-tier operational metrics for requests terminating at a given tier."""

    tier: str
    terminal_share: float
    invocation_share: float
    delivered_accuracy: float
    mean_serve_cost_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    total_weighted_requests: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "tier": self.tier,
            "terminal_share": round(self.terminal_share, 6),
            "invocation_share": round(self.invocation_share, 6),
            "delivered_accuracy": round(self.delivered_accuracy, 6),
            "mean_serve_cost_usd": round(self.mean_serve_cost_usd, 6),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "total_weighted_requests": round(self.total_weighted_requests, 2),
        }


@dataclass(frozen=True)
class SplitMetrics:
    """Complete split telemetry scorecard for a single workload or aggregated fleet."""

    name: str
    n_samples: int
    total_weighted_requests: float
    terminal_shares: Dict[str, float]
    invocation_shares: Dict[str, float]
    blended_accuracy: float
    mean_serve_cost_usd: float
    mean_sunk_cascade_cost_usd: float
    sunk_cost_fraction: float
    mean_error_cost_usd: float
    mean_total_cost_usd: float
    cdca_serve_usd: float
    cdca_full_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_latency_ms: float
    monthly_serve_spend_usd: float
    monthly_error_rework_usd: float
    monthly_total_economic_cost_usd: float
    transition_matrix: TransitionMatrix
    per_tier: Dict[str, PerTierSummary]

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "n_samples": self.n_samples,
            "total_weighted_requests": round(self.total_weighted_requests, 2),
            "terminal_shares": {k: round(v, 6) for k, v in self.terminal_shares.items()},
            "invocation_shares": {k: round(v, 6) for k, v in self.invocation_shares.items()},
            "blended_accuracy": round(self.blended_accuracy, 6),
            "mean_serve_cost_usd": round(self.mean_serve_cost_usd, 6),
            "mean_sunk_cascade_cost_usd": round(self.mean_sunk_cascade_cost_usd, 6),
            "sunk_cost_fraction": round(self.sunk_cost_fraction, 6),
            "mean_error_cost_usd": round(self.mean_error_cost_usd, 6),
            "mean_total_cost_usd": round(self.mean_total_cost_usd, 6),
            "cdca_serve_usd": round(self.cdca_serve_usd, 6),
            "cdca_full_usd": round(self.cdca_full_usd, 6),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "monthly_serve_spend_usd": round(self.monthly_serve_spend_usd, 2),
            "monthly_error_rework_usd": round(self.monthly_error_rework_usd, 2),
            "monthly_total_economic_cost_usd": round(self.monthly_total_economic_cost_usd, 2),
            "transition_matrix": self.transition_matrix.to_dict(),
            "per_tier": {k: v.to_dict() for k, v in self.per_tier.items()},
        }


@dataclass(frozen=True)
class PairedSplitComparison:
    """Paired bootstrap comparison of candidate routed policy A vs baseline policy B."""

    candidate_name: str
    baseline_name: str
    delta_accuracy: BootstrapCI
    delta_serve_cost_per_req_usd: BootstrapCI
    delta_cdca_serve_usd: BootstrapCI
    delta_cdca_full_usd: BootstrapCI
    monthly_serve_savings_usd: BootstrapCI
    monthly_total_economic_savings_usd: BootstrapCI
    serve_savings_pct: BootstrapCI
    delta_p95_latency_ms: BootstrapCI
    non_inferiority_margin: float
    non_inferiority_pass: bool
    tier_share_cis: Dict[str, BootstrapCI] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate_name": self.candidate_name,
            "baseline_name": self.baseline_name,
            "delta_accuracy": self.delta_accuracy.to_dict(),
            "delta_serve_cost_per_req_usd": self.delta_serve_cost_per_req_usd.to_dict(),
            "delta_cdca_serve_usd": self.delta_cdca_serve_usd.to_dict(),
            "delta_cdca_full_usd": self.delta_cdca_full_usd.to_dict(),
            "monthly_serve_savings_usd": self.monthly_serve_savings_usd.to_dict(),
            "monthly_total_economic_savings_usd": self.monthly_total_economic_savings_usd.to_dict(),
            "serve_savings_pct": self.serve_savings_pct.to_dict(),
            "delta_p95_latency_ms": self.delta_p95_latency_ms.to_dict(),
            "non_inferiority_margin": float(self.non_inferiority_margin),
            "non_inferiority_pass": bool(self.non_inferiority_pass),
            "tier_share_cis": {k: v.to_dict() for k, v in self.tier_share_cis.items()},
        }


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute an exact weighted quantile for q in [0, 1]."""
    if len(values) == 0:
        return 0.0
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return 0.0
    target = q * total_w
    idx = int(np.searchsorted(cum_w, target, side="left"))
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def compute_cdca(
    mean_serve_cost_usd: float,
    blended_accuracy: float,
    mean_error_cost_usd: float = 0.0,
) -> Tuple[float, float]:
    """Compute serving CDCA and error-inclusive full CDCA.

    Definitions:
        CDCA_serve = mean_serve_cost_usd / blended_accuracy
        CDCA_full  = (mean_serve_cost_usd + (1 - blended_accuracy) * c_err_effective) / blended_accuracy
                   = (mean_serve_cost_usd + mean_error_cost_usd) / blended_accuracy

    Returns ``(math.inf, math.inf)`` if ``blended_accuracy <= 0``.
    """
    if blended_accuracy <= 0.0:
        return (math.inf, math.inf)
    cdca_serve = mean_serve_cost_usd / blended_accuracy
    cdca_full = (mean_serve_cost_usd + mean_error_cost_usd) / blended_accuracy
    return (cdca_serve, cdca_full)


def compute_transition_matrix(traces: Sequence[RequestTrace]) -> TransitionMatrix:
    """Compute weighted entry->terminal transition counts and probabilities."""
    if not traces:
        raise ValueError("traces must be non-empty")

    counts = np.zeros((len(TIERS), len(TERMINAL_STATES)), dtype=np.float64)
    total_w = 0.0
    escalated_w = 0.0
    multi_hop_w = 0.0
    timeout_w = 0.0

    for tr in traces:
        i = TIER_INDEX[tr.entry_tier]
        j = TERMINAL_INDEX[tr.terminal_tier]
        w = tr.weight
        counts[i, j] += w
        total_w += w
        if len(tr.hops) > 1 or tr.terminal_tier != tr.entry_tier:
            escalated_w += w
        if len(tr.hops) >= 2:
            multi_hop_w += w
        if tr.timed_out or tr.terminal_tier == "TIMEOUT":
            timeout_w += w

    probs = np.zeros_like(counts)
    row_sums = counts.sum(axis=1)
    for i in range(len(TIERS)):
        if row_sums[i] > 0.0:
            probs[i, :] = counts[i, :] / row_sums[i]

    return TransitionMatrix(
        entry_tiers=TIERS,
        terminal_states=TERMINAL_STATES,
        counts=tuple(tuple(float(x) for x in row) for row in counts),
        probabilities=tuple(tuple(float(x) for x in row) for row in probs),
        overall_escalation_rate=float(escalated_w / total_w),
        multi_hop_rate=float(multi_hop_w / total_w),
        timeout_rate=float(timeout_w / total_w),
    )


def compute_split_metrics(traces: Sequence[RequestTrace], name: str = "fleet") -> SplitMetrics:
    """Compute full split telemetry, tier shares, CDCA, latency percentiles and transition matrix."""
    if not traces:
        raise ValueError("traces must be non-empty")

    weights = np.array([tr.weight for tr in traces], dtype=np.float64)
    total_w = float(weights.sum())
    correct = np.array([tr.correct for tr in traces], dtype=np.float64)
    serve_cost = np.array([tr.serve_cost_usd for tr in traces], dtype=np.float64)
    sunk_cost = np.array([tr.sunk_cascade_cost_usd for tr in traces], dtype=np.float64)
    err_cost = np.array([(1.0 - tr.correct) * tr.error_cost_usd for tr in traces], dtype=np.float64)
    latency = np.array([tr.latency_ms for tr in traces], dtype=np.float64)

    terminal_w: Dict[str, float] = {t: 0.0 for t in TERMINAL_STATES}
    invocation_w: Dict[str, float] = {t: 0.0 for t in TIERS}
    tier_indices: Dict[str, List[int]] = {t: [] for t in TERMINAL_STATES}

    for idx, tr in enumerate(traces):
        terminal_w[tr.terminal_tier] += tr.weight
        tier_indices[tr.terminal_tier].append(idx)
        for hop in tr.hops:
            invocation_w[hop] += tr.weight

    terminal_shares = {t: terminal_w[t] / total_w for t in TERMINAL_STATES}
    invocation_shares = {t: invocation_w[t] / total_w for t in TIERS}

    blended_acc = float(np.sum(weights * correct) / total_w)
    mean_serve = float(np.sum(weights * serve_cost) / total_w)
    mean_sunk = float(np.sum(weights * sunk_cost) / total_w)
    sunk_frac = mean_sunk / mean_serve if mean_serve > 0.0 else 0.0
    mean_err = float(np.sum(weights * err_cost) / total_w)
    mean_total = mean_serve + mean_err
    cdca_serve, cdca_full = compute_cdca(mean_serve, blended_acc, mean_err)

    p50 = weighted_quantile(latency, weights, 0.50)
    p95 = weighted_quantile(latency, weights, 0.95)
    p99 = weighted_quantile(latency, weights, 0.99)
    mean_lat = float(np.sum(weights * latency) / total_w)

    per_tier: Dict[str, PerTierSummary] = {}
    for t in TERMINAL_STATES:
        idxs = tier_indices[t]
        inv_share = invocation_shares.get(t, 0.0)
        if not idxs:
            per_tier[t] = PerTierSummary(
                tier=t,
                terminal_share=0.0,
                invocation_share=inv_share,
                delivered_accuracy=0.0,
                mean_serve_cost_usd=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                p99_latency_ms=0.0,
                total_weighted_requests=0.0,
            )
            continue
        sub_w = weights[idxs]
        sub_tw = float(sub_w.sum())
        sub_lat = latency[idxs]
        per_tier[t] = PerTierSummary(
            tier=t,
            terminal_share=sub_tw / total_w,
            invocation_share=inv_share,
            delivered_accuracy=float(np.sum(sub_w * correct[idxs]) / sub_tw),
            mean_serve_cost_usd=float(np.sum(sub_w * serve_cost[idxs]) / sub_tw),
            p50_latency_ms=weighted_quantile(sub_lat, sub_w, 0.50),
            p95_latency_ms=weighted_quantile(sub_lat, sub_w, 0.95),
            p99_latency_ms=weighted_quantile(sub_lat, sub_w, 0.99),
            total_weighted_requests=sub_tw,
        )

    return SplitMetrics(
        name=name,
        n_samples=len(traces),
        total_weighted_requests=total_w,
        terminal_shares=terminal_shares,
        invocation_shares=invocation_shares,
        blended_accuracy=blended_acc,
        mean_serve_cost_usd=mean_serve,
        mean_sunk_cascade_cost_usd=mean_sunk,
        sunk_cost_fraction=sunk_frac,
        mean_error_cost_usd=mean_err,
        mean_total_cost_usd=mean_total,
        cdca_serve_usd=cdca_serve,
        cdca_full_usd=cdca_full,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        mean_latency_ms=mean_lat,
        monthly_serve_spend_usd=mean_serve * total_w,
        monthly_error_rework_usd=mean_err * total_w,
        monthly_total_economic_cost_usd=mean_total * total_w,
        transition_matrix=compute_transition_matrix(traces),
        per_tier=per_tier,
    )


def _summarize_bootstrap(
    point_est: float,
    samples: np.ndarray,
    confidence_level: float,
) -> BootstrapCI:
    alpha = 1.0 - confidence_level
    low = float(np.quantile(samples, alpha / 2.0))
    high = float(np.quantile(samples, 1.0 - alpha / 2.0))
    se = float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
    return BootstrapCI(
        estimate=float(point_est),
        ci_low=low,
        ci_high=high,
        std_err=se,
        n_resamples=len(samples),
        confidence_level=confidence_level,
    )


def paired_bootstrap_split_comparison(
    candidate_traces: Sequence[RequestTrace],
    baseline_traces: Sequence[RequestTrace],
    candidate_name: str = "routed_hybrid",
    baseline_name: str = "all_frontier",
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    non_inferiority_margin: float = 0.005,
    seed: int = 2026069,
    fixed_overhead_delta_monthly_usd: float = 0.0,
) -> PairedSplitComparison:
    """Run paired non-parametric bootstrap comparing two policies on identical request sets.

    Pairing resamples request indices *jointly* across candidate and baseline traces so
    shared prompt difficulty covariance cancels out, tightening confidence intervals by
    2x-4x compared with unpaired comparisons.

    Args:
        candidate_traces: Traces under candidate routed policy A (length N).
        baseline_traces: Traces under baseline policy B (length N, aligned by request_id).
        candidate_name: Label for policy A.
        baseline_name: Label for policy B.
        n_resamples: Number of bootstrap replicates (default 2,000).
        confidence_level: Two-sided CI level (default 0.95).
        non_inferiority_margin: Max allowed accuracy drop delta (e.g. 0.005 = 0.5 pp).
        seed: Deterministic PRNG seed.
        fixed_overhead_delta_monthly_usd: Additional fixed monthly fleet/standby cost of
            candidate relative to baseline (subtracted from monthly savings).
    """
    n = len(candidate_traces)
    if n == 0 or n != len(baseline_traces):
        raise ValueError("candidate_traces and baseline_traces must be non-empty and equal length")
    if n_resamples < 50:
        raise ValueError("n_resamples must be >= 50")

    w_a = np.array([t.weight for t in candidate_traces], dtype=np.float64)
    w_b = np.array([t.weight for t in baseline_traces], dtype=np.float64)
    if not np.allclose(w_a, w_b, rtol=1e-6, atol=1e-6):
        raise ValueError("Paired traces must carry identical per-request weights")

    total_w = float(w_a.sum())
    y_a = np.array([t.correct for t in candidate_traces], dtype=np.float64)
    y_b = np.array([t.correct for t in baseline_traces], dtype=np.float64)
    c_a = np.array([t.serve_cost_usd for t in candidate_traces], dtype=np.float64)
    c_b = np.array([t.serve_cost_usd for t in baseline_traces], dtype=np.float64)
    e_a = np.array([(1.0 - t.correct) * t.error_cost_usd for t in candidate_traces], dtype=np.float64)
    e_b = np.array([(1.0 - t.correct) * t.error_cost_usd for t in baseline_traces], dtype=np.float64)
    lat_a = np.array([t.latency_ms for t in candidate_traces], dtype=np.float64)
    lat_b = np.array([t.latency_ms for t in baseline_traces], dtype=np.float64)

    term_idx_a = np.array([TERMINAL_INDEX[t.terminal_tier] for t in candidate_traces], dtype=np.int32)

    # Point estimates
    acc_a = float(np.sum(w_a * y_a) / total_w)
    acc_b = float(np.sum(w_a * y_b) / total_w)
    mc_a = float(np.sum(w_a * c_a) / total_w)
    mc_b = float(np.sum(w_a * c_b) / total_w)
    me_a = float(np.sum(w_a * e_a) / total_w)
    me_b = float(np.sum(w_a * e_b) / total_w)

    cdca_s_a, cdca_f_a = compute_cdca(mc_a, acc_a, me_a)
    cdca_s_b, cdca_f_b = compute_cdca(mc_b, acc_b, me_b)

    fixed_per_req = fixed_overhead_delta_monthly_usd / total_w
    pt_delta_acc = acc_a - acc_b
    pt_delta_c = (mc_a + fixed_per_req) - mc_b
    pt_delta_cdca_s = ((mc_a + fixed_per_req) / acc_a if acc_a > 0 else math.inf) - cdca_s_b
    pt_delta_cdca_f = ((mc_a + fixed_per_req + me_a) / acc_a if acc_a > 0 else math.inf) - cdca_f_b
    pt_serve_sav = (mc_b - mc_a) * total_w - fixed_overhead_delta_monthly_usd
    pt_total_sav = ((mc_b + me_b) - (mc_a + me_a)) * total_w - fixed_overhead_delta_monthly_usd
    pt_sav_pct = (pt_serve_sav / (mc_b * total_w) * 100.0) if mc_b > 0.0 else 0.0
    pt_delta_p95 = weighted_quantile(lat_a, w_a, 0.95) - weighted_quantile(lat_b, w_a, 0.95)

    # Vectorised multinomial/Poisson-equivalent paired bootstrap via index matrix in chunks
    rng = np.random.default_rng(seed)
    boot_delta_acc = np.empty(n_resamples, dtype=np.float64)
    boot_delta_c = np.empty(n_resamples, dtype=np.float64)
    boot_delta_cdca_s = np.empty(n_resamples, dtype=np.float64)
    boot_delta_cdca_f = np.empty(n_resamples, dtype=np.float64)
    boot_serve_sav = np.empty(n_resamples, dtype=np.float64)
    boot_total_sav = np.empty(n_resamples, dtype=np.float64)
    boot_sav_pct = np.empty(n_resamples, dtype=np.float64)
    boot_delta_p95 = np.empty(n_resamples, dtype=np.float64)
    boot_tier_shares = np.empty((n_resamples, len(TERMINAL_STATES)), dtype=np.float64)

    # Stratified-by-workload bootstrap if multiple workloads are present so workload mix
    # remains fixed at its deterministic monthly volume while per-request outcomes resample.
    wl_groups: Dict[str, np.ndarray] = {}
    for i, tr in enumerate(candidate_traces):
        wl_groups.setdefault(tr.workload, []).append(i)
    group_arrays = [np.array(idxs, dtype=np.int32) for idxs in wl_groups.values()]

    for b in range(n_resamples):
        if len(group_arrays) == 1:
            idx = rng.integers(0, n, size=n)
        else:
            parts = [g[rng.integers(0, len(g), size=len(g))] for g in group_arrays]
            idx = np.concatenate(parts)

        wb = w_a[idx]
        tw = float(wb.sum())
        ya_b = float(np.sum(wb * y_a[idx]) / tw)
        yb_b = float(np.sum(wb * y_b[idx]) / tw)
        ca_b = float(np.sum(wb * c_a[idx]) / tw)
        cb_b = float(np.sum(wb * c_b[idx]) / tw)
        ea_b = float(np.sum(wb * e_a[idx]) / tw)
        eb_b = float(np.sum(wb * e_b[idx]) / tw)

        boot_delta_acc[b] = ya_b - yb_b
        boot_delta_c[b] = (ca_b + fixed_per_req) - cb_b
        boot_delta_cdca_s[b] = ((ca_b + fixed_per_req) / ya_b if ya_b > 0 else math.inf) - (
            cb_b / yb_b if yb_b > 0 else math.inf
        )
        boot_delta_cdca_f[b] = (
            (ca_b + fixed_per_req + ea_b) / ya_b if ya_b > 0 else math.inf
        ) - ((cb_b + eb_b) / yb_b if yb_b > 0 else math.inf)

        sav_s = (cb_b - ca_b) * total_w - fixed_overhead_delta_monthly_usd
        sav_t = ((cb_b + eb_b) - (ca_b + ea_b)) * total_w - fixed_overhead_delta_monthly_usd
        boot_serve_sav[b] = sav_s
        boot_total_sav[b] = sav_t
        boot_sav_pct[b] = (sav_s / (cb_b * total_w) * 100.0) if cb_b > 0.0 else 0.0
        boot_delta_p95[b] = weighted_quantile(lat_a[idx], wb, 0.95) - weighted_quantile(
            lat_b[idx], wb, 0.95
        )

        # Tier shares
        t_idx = term_idx_a[idx]
        for k in range(len(TERMINAL_STATES)):
            boot_tier_shares[b, k] = float(np.sum(wb[t_idx == k]) / tw)

    pt_tier_shares = {
        t: float(np.sum(w_a[term_idx_a == k]) / total_w) for k, t in enumerate(TERMINAL_STATES)
    }
    tier_share_cis = {
        t: _summarize_bootstrap(pt_tier_shares[t], boot_tier_shares[:, k], confidence_level)
        for k, t in enumerate(TERMINAL_STATES)
    }

    delta_acc_ci = _summarize_bootstrap(pt_delta_acc, boot_delta_acc, confidence_level)
    ni_pass = delta_acc_ci.ci_low >= -non_inferiority_margin

    return PairedSplitComparison(
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        delta_accuracy=delta_acc_ci,
        delta_serve_cost_per_req_usd=_summarize_bootstrap(pt_delta_c, boot_delta_c, confidence_level),
        delta_cdca_serve_usd=_summarize_bootstrap(pt_delta_cdca_s, boot_delta_cdca_s, confidence_level),
        delta_cdca_full_usd=_summarize_bootstrap(pt_delta_cdca_f, boot_delta_cdca_f, confidence_level),
        monthly_serve_savings_usd=_summarize_bootstrap(pt_serve_sav, boot_serve_sav, confidence_level),
        monthly_total_economic_savings_usd=_summarize_bootstrap(
            pt_total_sav, boot_total_sav, confidence_level
        ),
        serve_savings_pct=_summarize_bootstrap(pt_sav_pct, boot_sav_pct, confidence_level),
        delta_p95_latency_ms=_summarize_bootstrap(pt_delta_p95, boot_delta_p95, confidence_level),
        non_inferiority_margin=non_inferiority_margin,
        non_inferiority_pass=ni_pass,
        tier_share_cis=tier_share_cis,
    )
