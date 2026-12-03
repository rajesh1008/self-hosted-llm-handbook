"""Paired statistical comparison, bootstrap confidence intervals and sample sizing.

Designed for comparing two local LLM configurations on the same prompt suite
(paired measurements), avoiding the noise inflation of unpaired comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Sequence


@dataclass(frozen=True)
class SeriesSummary:
    """Descriptive statistics and stability diagnostics for one measurement series."""

    n: int
    mean: float
    median: float
    std: float
    cv_pct: float
    iqr: float
    p05: float
    p50: float
    p95: float
    min_val: float
    max_val: float
    noisy_run_flag: bool


@dataclass(frozen=True)
class BootstrapComparison:
    """Result of a paired bootstrap comparison between baseline and candidate."""

    n_pairs: int
    n_resamples: int
    alpha: float
    baseline_mean: float
    candidate_mean: float
    mean_diff: float
    rel_change_pct: float
    ci_low: float
    ci_high: float
    rel_ci_low_pct: float
    rel_ci_high_pct: float
    p_value_two_sided: float
    cohens_dz: float
    higher_is_better: bool
    min_practical_pct: float
    verdict: str  # "MEETS_THRESHOLD", "SIGNIFICANT_GAIN", "SIGNIFICANT_REGRESSION", "INCONCLUSIVE"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile matching standard percentile definitions."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarise_series(values: Sequence[float], *, cv_threshold_pct: float = 5.0) -> SeriesSummary:
    """Compute descriptive summary and flag unstable runs (CV > threshold)."""
    if not values:
        raise ValueError("values must be non-empty")
    vals = [float(v) for v in values]
    n = len(vals)
    mean = sum(vals) / n
    s = sorted(vals)
    median = _quantile(s, 0.50)
    p05 = _quantile(s, 0.05)
    p25 = _quantile(s, 0.25)
    p75 = _quantile(s, 0.75)
    p95 = _quantile(s, 0.95)
    if n > 1:
        var = sum((x - mean) ** 2 for x in vals) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    cv_pct = (std / abs(mean) * 100.0) if abs(mean) > 1e-12 else 0.0
    return SeriesSummary(
        n=n,
        mean=round(mean, 4),
        median=round(median, 4),
        std=round(std, 4),
        cv_pct=round(cv_pct, 2),
        iqr=round(p75 - p25, 4),
        p05=round(p05, 4),
        p50=round(median, 4),
        p95=round(p95, 4),
        min_val=round(s[0], 4),
        max_val=round(s[-1], 4),
        noisy_run_flag=cv_pct > cv_threshold_pct,
    )


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    higher_is_better: bool = True,
    min_practical_pct: float = 0.0,
    seed: int = 20261203,
) -> BootstrapComparison:
    """Run a deterministic paired percentile bootstrap comparison.

    Pairs (baseline[i], candidate[i]) are resampled together with replacement,
    preserving prompt-level correlation. Computes both absolute difference
    (candidate - baseline) and relative percentage change
    (100 * (mean(candidate) - mean(baseline)) / mean(baseline)).
    """
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have equal length for paired comparison")
    n = len(baseline)
    if n < 2:
        raise ValueError("paired comparison requires at least 2 paired observations")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must lie in (0, 0.5)")

    b_vals = [float(x) for x in baseline]
    c_vals = [float(x) for x in candidate]
    diffs = [c - b for b, c in zip(b_vals, c_vals)]

    b_mean = sum(b_vals) / n
    c_mean = sum(c_vals) / n
    if abs(b_mean) < 1e-12:
        raise ValueError("baseline mean must be non-zero for relative change")

    mean_diff = c_mean - b_mean
    rel_change_pct = (mean_diff / abs(b_mean)) * 100.0

    # Paired Cohen's d_z
    var_d = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    std_d = math.sqrt(var_d)
    cohens_dz = (mean_diff / std_d) if std_d > 1e-12 else (math.copysign(999.0, mean_diff) if mean_diff != 0 else 0.0)

    rng = random.Random(seed)
    boot_diffs: List[float] = []
    boot_rels: List[float] = []

    for _ in range(n_resamples):
        b_sum = 0.0
        c_sum = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            b_sum += b_vals[idx]
            c_sum += c_vals[idx]
        mb = b_sum / n
        mc = c_sum / n
        md = mc - mb
        boot_diffs.append(md)
        boot_rels.append((md / abs(mb)) * 100.0 if abs(mb) > 1e-12 else 0.0)

    boot_diffs.sort()
    boot_rels.sort()

    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0
    ci_low = _quantile(boot_diffs, lo_q)
    ci_high = _quantile(boot_diffs, hi_q)
    rel_ci_low = _quantile(boot_rels, lo_q)
    rel_ci_high = _quantile(boot_rels, hi_q)

    # Two-sided bootstrap p-value under H0: mean_diff = 0
    # Shift diffs to mean 0 and count how often |boot_mean_null| >= |mean_diff|
    centered = [d - mean_diff for d in diffs]
    extreme = 0
    abs_obs = abs(mean_diff)
    for _ in range(n_resamples):
        s_null = 0.0
        for _ in range(n):
            s_null += centered[rng.randrange(n)]
        if abs(s_null / n) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_resamples + 1)

    # Directional verdict
    if higher_is_better:
        gain_lo = rel_ci_low
        gain_hi = rel_ci_high
    else:
        # Lower is better (e.g. latency): negative rel change is a gain
        gain_lo = -rel_ci_high
        gain_hi = -rel_ci_low

    if gain_lo > 0.0:
        if min_practical_pct > 0.0 and gain_lo >= min_practical_pct:
            verdict = "MEETS_THRESHOLD"
        else:
            verdict = "SIGNIFICANT_GAIN"
    elif gain_hi < 0.0:
        verdict = "SIGNIFICANT_REGRESSION"
    else:
        verdict = "INCONCLUSIVE"

    return BootstrapComparison(
        n_pairs=n,
        n_resamples=n_resamples,
        alpha=alpha,
        baseline_mean=round(b_mean, 4),
        candidate_mean=round(c_mean, 4),
        mean_diff=round(mean_diff, 4),
        rel_change_pct=round(rel_change_pct, 2),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        rel_ci_low_pct=round(rel_ci_low, 2),
        rel_ci_high_pct=round(rel_ci_high, 2),
        p_value_two_sided=round(p_val, 4),
        cohens_dz=round(cohens_dz, 3),
        higher_is_better=higher_is_better,
        min_practical_pct=min_practical_pct,
        verdict=verdict,
    )


def required_paired_samples(
    std_diff: float,
    min_detectable_diff: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Minimum number of paired prompts needed to detect min_detectable_diff.

    Uses the standard two-sided normal power approximation:
        n = ceil(((z_{1 - alpha/2} + z_{power}) * std_diff / delta)^2)
    """
    if std_diff < 0 or min_detectable_diff <= 0:
        raise ValueError("std_diff must be >= 0 and min_detectable_diff > 0")
    if std_diff == 0:
        return 2
    z_alpha = _inv_normal_cdf(1.0 - alpha / 2.0)
    z_beta = _inv_normal_cdf(power)
    n = math.ceil(((z_alpha + z_beta) * std_diff / min_detectable_diff) ** 2)
    return max(2, n)


def _inv_normal_cdf(p: float) -> float:
    """Acklam's rational approximation for the inverse standard normal CDF."""
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must lie in (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    )
