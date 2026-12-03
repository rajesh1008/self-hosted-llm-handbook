"""Statistical analysis for single-node LLM benchmarking.

Provides:
- Cold-start exclusion and steady-state warm-up detection (MSER-5 + sliding-window drift)
- Non-parametric bootstrap confidence intervals for tail quantiles (p50, p95, p99)
- Exact binomial order-statistic sample-size analysis for tail quantiles
- SLO-qualified Goodput limit & Kneedle-style knee-point finder
- Prefix-cache contamination inflation analyser
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .simulator import SLOSpec, SimulationRun


@dataclass(frozen=True)
class WarmupDetectionResult:
    """Result of automated cold-start and steady-state warm-up truncation."""

    recommended_exclude: int
    mser5_truncation_idx: int
    stationarity_idx: int
    total_samples: int
    cold_mean_ms: float
    steady_mean_ms: float
    full_untrimmed_p95_ms: float
    steady_p95_ms: float
    bias_pct_if_untrimmed: float
    converged: bool


def detect_warmup_steady_state(
    ttft_series_ms: Sequence[float],
    batch_size: int = 5,
    window_size: int = 40,
    rel_drift_tol: float = 0.08,
    max_discard_frac: float = 0.40,
) -> WarmupDetectionResult:
    """Detect the optimal warm-up truncation point using MSER-5 plus sliding-window drift.

    MSER-5 (Marginal Standard Error Rule over batches of size 5) chooses truncation index d
    minimising s^2(d) / (k - d), where k is the number of batches. We combine it with a
    consecutive sliding-window relative-mean stationarity check and cap discard at
    max_discard_frac of the series.
    """
    arr = np.asarray(ttft_series_ms, dtype=np.float64)
    n = len(arr)
    if n < 20:
        raise ValueError("Need at least 20 samples to detect warm-up steady state.")

    max_cut = max(batch_size, int(n * max_discard_frac))
    # 1) MSER-5 over batched means
    k = n // batch_size
    batched = arr[: k * batch_size].reshape(k, batch_size).mean(axis=1)
    max_d_batches = min(k - 4, max_cut // batch_size)
    best_d = 0
    best_mser = float("inf")
    for d in range(0, max(1, max_d_batches + 1)):
        tail = batched[d:]
        m = len(tail)
        if m < 4:
            break
        var = float(np.var(tail, ddof=1))
        score = var / m
        if score < best_mser:
            best_mser = score
            best_d = d
    mser_idx = best_d * batch_size

    # 2) Sliding-window stationarity check
    w = min(window_size, max(10, n // 8))
    stat_idx = 0
    converged = False
    for idx in range(0, max(1, max_cut - w + 1), max(1, batch_size)):
        if idx + 2 * w > n:
            break
        m1 = float(arr[idx : idx + w].mean())
        m2 = float(arr[idx + w : idx + 2 * w].mean())
        denom = max(abs(m2), 1e-6)
        if abs(m1 - m2) / denom <= rel_drift_tol:
            stat_idx = idx
            converged = True
            break
    if not converged:
        stat_idx = min(max_cut, mser_idx)

    # Combine conservatively (take max of MSER-5 and stationarity index, bounded by max_cut)
    rec = min(max_cut, max(mser_idx, stat_idx))
    cold_slice = arr[: max(rec, 1)]
    steady_slice = arr[rec:]
    full_p95 = float(np.percentile(arr, 95))
    steady_p95 = float(np.percentile(steady_slice, 95))
    bias_pct = ((full_p95 - steady_p95) / max(steady_p95, 1e-6)) * 100.0

    return WarmupDetectionResult(
        recommended_exclude=int(rec),
        mser5_truncation_idx=int(mser_idx),
        stationarity_idx=int(stat_idx),
        total_samples=int(n),
        cold_mean_ms=round(float(cold_slice.mean()), 2),
        steady_mean_ms=round(float(steady_slice.mean()), 2),
        full_untrimmed_p95_ms=round(full_p95, 2),
        steady_p95_ms=round(steady_p95, 2),
        bias_pct_if_untrimmed=round(bias_pct, 2),
        converged=converged,
    )


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and non-parametric bootstrap confidence interval for a percentile."""

    quantile: float
    point_estimate: float
    ci_low: float
    ci_high: float
    half_width_pct: float
    n_samples: int
    n_resamples: int
    confidence: float


def bootstrap_percentile_ci(
    samples: Sequence[float],
    quantile: float = 0.95,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 41999,
) -> BootstrapCI:
    """Compute a deterministic non-parametric percentile bootstrap CI for a latency quantile."""
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    if n < 5:
        raise ValueError("Need at least 5 samples for bootstrap CI.")
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0, 1).")
    if not (0.5 < confidence < 1.0):
        raise ValueError("confidence must be in (0.5, 1.0).")

    rng = np.random.default_rng(seed)
    point = float(np.percentile(arr, quantile * 100.0))

    # Vectorised resampling in chunks to keep memory modest even for large N
    boots = np.empty(n_resamples, dtype=np.float64)
    chunk = 200
    pos = 0
    while pos < n_resamples:
        b = min(chunk, n_resamples - pos)
        idx = rng.integers(0, n, size=(b, n))
        boots[pos : pos + b] = np.percentile(arr[idx], quantile * 100.0, axis=1)
        pos += b

    alpha = 1.0 - confidence
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    half_w_pct = (((hi - lo) / 2.0) / max(abs(point), 1e-9)) * 100.0
    return BootstrapCI(
        quantile=quantile,
        point_estimate=round(point, 2),
        ci_low=round(lo, 2),
        ci_high=round(hi, 2),
        half_width_pct=round(half_w_pct, 2),
        n_samples=n,
        n_resamples=n_resamples,
        confidence=confidence,
    )


def binomial_quantile_ci_ranks(
    n: int,
    quantile: float = 0.99,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Compute exact distribution-free order-statistic CI bounds for a quantile q at sample size N.

    For order statistics X_(1) <= ... <= X_(N), P(X_(l) <= x_q <= X_(u)) = sum_{k=l}^{u-1} Bin(N, q).
    Returns 1-based lower/upper rank indices, equivalent empirical quantiles, and exact coverage.
    """
    if n < 10:
        raise ValueError("n must be >= 10.")
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0, 1).")

    # Exact log-binomial PMF to avoid overflow
    ks = np.arange(0, n + 1)
    log_pmf = (
        np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in ks])
        + ks * math.log(quantile)
        + (n - ks) * math.log(1.0 - quantile)
    )
    pmf = np.exp(log_pmf)
    cdf = np.cumsum(pmf)

    alpha = 1.0 - confidence
    # Lower index l (1-based) such that P(K < l) <= alpha/2
    low_k = int(np.searchsorted(cdf, alpha / 2.0, side="right"))
    low_rank = max(1, low_k)
    # Upper index u (1-based) such that P(K >= u) <= alpha/2 -> cdf[u-1] >= 1 - alpha/2
    high_k = int(np.searchsorted(cdf, 1.0 - alpha / 2.0, side="left"))
    high_rank = min(n, high_k + 1)

    # Coverage P(low_rank <= K <= high_rank - 1) when using [X_(low_rank), X_(high_rank)]
    cov = float(pmf[low_rank : high_rank].sum()) if high_rank > low_rank else 0.0
    return {
        "n": float(n),
        "quantile": quantile,
        "low_rank": float(low_rank),
        "high_rank": float(high_rank),
        "low_equiv_q": round(low_rank / n, 4),
        "high_equiv_q": round(high_rank / n, 4),
        "tail_samples_above_q": round(n * (1.0 - quantile), 2),
        "exact_coverage": round(cov, 4),
    }


@dataclass(frozen=True)
class SweepPoint:
    """Single point on an open-loop arrival-rate sweep."""

    offered_rps: float
    achieved_rps: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p95_ttft_ci_low: float
    p95_ttft_ci_high: float
    p95_itl_ms: float
    p95_itl_ci_low: float
    p95_itl_ci_high: float
    raw_output_tok_s: float
    goodput_output_tok_s: float
    goodput_pct: float
    error_rate: float
    slo_pass: bool
    mean_power_w: float
    joules_per_output_token: float
    joules_per_good_output_token: float
    mean_active_seqs: float


@dataclass(frozen=True)
class GoodputEnvelope:
    """SLO-qualified Goodput capacity envelope and knee-point diagnostics."""

    max_passing_offered_rps: float
    max_passing_achieved_rps: float
    interpolated_lambda_max_rps: float
    recommended_prod_admission_rps: float
    knee_point_rps: float
    goodput_pct_at_max: float
    goodput_output_tok_s_at_max: float
    p95_ttft_ms_at_max: float
    p95_itl_ms_at_max: float
    min_joules_per_output_token: float
    optimal_energy_rps: float
    points: List[SweepPoint]


def evaluate_goodput_sweep(
    runs: Sequence[SimulationRun],
    slo: SLOSpec,
    exclude_first: int = 120,
    exclude_last: int = 80,
    bootstrap_resamples: int = 600,
    headroom_factor: float = 0.80,
    seed: int = 41500,
) -> GoodputEnvelope:
    """Evaluate a sorted sweep of open-loop SimulationRuns to find Goodput lambda_max and knee."""
    if not runs:
        raise ValueError("runs must be non-empty.")

    ordered = sorted(runs, key=lambda r: float(r.offered_rate_rps or 0.0))
    pts: List[SweepPoint] = []

    for idx, run in enumerate(ordered):
        eff_last = exclude_last if len(run.traces) > exclude_first + exclude_last + 50 else 0
        m = run.summary_metrics(slo, exclude_first=exclude_first, exclude_last=eff_last)
        trs = run.steady_traces(exclude_first=exclude_first, exclude_last=eff_last)
        ttfts = [t.ttft_ms for t in trs]
        itls = [t.p95_itl_ms for t in trs]
        ci_ttft = bootstrap_percentile_ci(ttfts, 0.95, n_resamples=bootstrap_resamples, seed=seed + idx)
        ci_itl = bootstrap_percentile_ci(itls, 0.95, n_resamples=bootstrap_resamples, seed=seed + 100 + idx)

        pts.append(
            SweepPoint(
                offered_rps=float(run.offered_rate_rps or m["achieved_rps"]),
                achieved_rps=m["achieved_rps"],
                p50_ttft_ms=m["p50_ttft_ms"],
                p95_ttft_ms=m["p95_ttft_ms"],
                p99_ttft_ms=m["p99_ttft_ms"],
                p95_ttft_ci_low=ci_ttft.ci_low,
                p95_ttft_ci_high=ci_ttft.ci_high,
                p95_itl_ms=m["p95_itl_ms"],
                p95_itl_ci_low=ci_itl.ci_low,
                p95_itl_ci_high=ci_itl.ci_high,
                raw_output_tok_s=m["raw_output_tok_s"],
                goodput_output_tok_s=m["goodput_output_tok_s"],
                goodput_pct=m["goodput_pct"],
                error_rate=m["error_rate"],
                slo_pass=bool(m["slo_pass"] >= 0.5),
                mean_power_w=m["mean_power_w"],
                joules_per_output_token=m["joules_per_output_token"],
                joules_per_good_output_token=m["joules_per_good_output_token"],
                mean_active_seqs=m["mean_active_seqs"],
            )
        )

    passing = [p for p in pts if p.slo_pass]
    if passing:
        best = max(passing, key=lambda p: p.offered_rps)
        max_pass_offered = best.offered_rps
        max_pass_achieved = best.achieved_rps
        gp_pct = best.goodput_pct
        gp_tok_s = best.goodput_output_tok_s
        p95_ttft_max = best.p95_ttft_ms
        p95_itl_max = best.p95_itl_ms
    else:
        max_pass_offered = 0.0
        max_pass_achieved = 0.0
        gp_pct = 0.0
        gp_tok_s = 0.0
        p95_ttft_max = pts[0].p95_ttft_ms
        p95_itl_max = pts[0].p95_itl_ms

    # Linear interpolation between last passing point and first failing point on p95 TTFT / ITL
    interp_rps = max_pass_offered
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a.slo_pass and not b.slo_pass:
            candidates = []
            if b.p95_ttft_ms > a.p95_ttft_ms and b.p95_ttft_ms > slo.ttft_p95_ms:
                f = (slo.ttft_p95_ms - a.p95_ttft_ms) / (b.p95_ttft_ms - a.p95_ttft_ms)
                candidates.append(a.offered_rps + max(0.0, min(1.0, f)) * (b.offered_rps - a.offered_rps))
            if b.p95_itl_ms > a.p95_itl_ms and b.p95_itl_ms > slo.itl_p95_ms:
                f = (slo.itl_p95_ms - a.p95_itl_ms) / (b.p95_itl_ms - a.p95_itl_ms)
                candidates.append(a.offered_rps + max(0.0, min(1.0, f)) * (b.offered_rps - a.offered_rps))
            if candidates:
                interp_rps = min(candidates)
            break

    # Kneedle normalised maximum perpendicular distance from chord on (offered_rps, p95_ttft_ms)
    xs = np.array([p.offered_rps for p in pts], dtype=np.float64)
    ys = np.array([p.p95_ttft_ms for p in pts], dtype=np.float64)
    if len(pts) >= 3 and (xs[-1] > xs[0]) and (ys.max() > ys.min()):
        xn = (xs - xs[0]) / (xs[-1] - xs[0])
        yn = (ys - ys.min()) / (ys.max() - ys.min())
        # Perpendicular distance below the diagonal y = x (convex elbow detector)
        diffs = xn - yn
        knee_idx = int(np.argmax(diffs))
        knee_rps = float(xs[knee_idx])
    else:
        knee_rps = max_pass_offered

    # Best energy efficiency point (minimum J per good output token among passing points, else raw)
    energy_pool = passing if passing else pts
    best_e = min(energy_pool, key=lambda p: p.joules_per_output_token)

    return GoodputEnvelope(
        max_passing_offered_rps=round(max_pass_offered, 2),
        max_passing_achieved_rps=round(max_pass_achieved, 2),
        interpolated_lambda_max_rps=round(interp_rps, 2),
        recommended_prod_admission_rps=round(interp_rps * headroom_factor, 2),
        knee_point_rps=round(knee_rps, 2),
        goodput_pct_at_max=round(gp_pct, 2),
        goodput_output_tok_s_at_max=round(gp_tok_s, 2),
        p95_ttft_ms_at_max=round(p95_ttft_max, 2),
        p95_itl_ms_at_max=round(p95_itl_max, 2),
        min_joules_per_output_token=round(best_e.joules_per_output_token, 4),
        optimal_energy_rps=round(best_e.offered_rps, 2),
        points=pts,
    )
