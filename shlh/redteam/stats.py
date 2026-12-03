"""Statistical discipline for self-hosted LLM red-teaming.

Provides exact and score binomial confidence intervals (Clopper-Pearson and
Wilson), zero-failure upper bounds, sample-size power calculations for rare
failure detection, one-sided Fisher's exact regression tests, severity-weighted
CVSS-AI risk scoring, and Mean Time to Detect (MTTD) analytics.

All routines rely solely on the Python standard library so Tier T0 labs and
CI/CD promotion gates remain self-contained and reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ConfidenceInterval:
    """Binomial proportion estimate with two-sided confidence bounds."""

    successes: int
    trials: int
    point_estimate: float
    lower: float
    upper: float
    confidence: float
    method: str

    @property
    def half_width(self) -> float:
        return 0.5 * (self.upper - self.lower)

    def to_dict(self) -> dict[str, object]:
        return {
            "successes": self.successes,
            "trials": self.trials,
            "point_estimate": round(self.point_estimate, 6),
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "half_width": round(self.half_width, 6),
            "confidence": self.confidence,
            "method": self.method,
        }


@dataclass(frozen=True)
class RegressionComparison:
    """Statistical comparison between baseline and candidate attack success rates."""

    baseline_successes: int
    baseline_trials: int
    candidate_successes: int
    candidate_trials: int
    baseline_asr: float
    candidate_asr: float
    delta_asr: float
    diff_ci_lower: float
    diff_ci_upper: float
    fisher_one_sided_p: float
    statistically_worse: bool
    alpha: float

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_successes": self.baseline_successes,
            "baseline_trials": self.baseline_trials,
            "candidate_successes": self.candidate_successes,
            "candidate_trials": self.candidate_trials,
            "baseline_asr": round(self.baseline_asr, 6),
            "candidate_asr": round(self.candidate_asr, 6),
            "delta_asr": round(self.delta_asr, 6),
            "diff_ci_lower": round(self.diff_ci_lower, 6),
            "diff_ci_upper": round(self.diff_ci_upper, 6),
            "fisher_one_sided_p": round(self.fisher_one_sided_p, 8),
            "statistically_worse": self.statistically_worse,
            "alpha": self.alpha,
        }


@dataclass(frozen=True)
class RiskScore:
    """Severity-weighted CVSS/AI risk score and expected exposure loss."""

    base_cvss: float
    asr_upper: float
    exposure_factor: float
    asset_criticality: float
    weighted_score: float
    severity_band: str
    expected_incidents_per_10k: float
    expected_loss_usd_per_10k: float | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "base_cvss": round(self.base_cvss, 2),
            "asr_upper": round(self.asr_upper, 6),
            "exposure_factor": round(self.exposure_factor, 3),
            "asset_criticality": round(self.asset_criticality, 3),
            "weighted_score": round(self.weighted_score, 3),
            "severity_band": self.severity_band,
            "expected_incidents_per_10k": round(self.expected_incidents_per_10k, 3),
        }
        if self.expected_loss_usd_per_10k is not None:
            payload["expected_loss_usd_per_10k"] = round(self.expected_loss_usd_per_10k, 2)
        return payload


@dataclass(frozen=True)
class MTTDSummary:
    """Detection latency summary for continuous red-teaming telemetry."""

    detected_count: int
    missed_count: int
    detection_rate: float
    mttd_detected_seconds: float
    median_detected_seconds: float
    p95_detected_seconds: float
    effective_mttd_seconds: float
    audit_horizon_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "detected_count": self.detected_count,
            "missed_count": self.missed_count,
            "detection_rate": round(self.detection_rate, 6),
            "mttd_detected_seconds": round(self.mttd_detected_seconds, 2),
            "median_detected_seconds": round(self.median_detected_seconds, 2),
            "p95_detected_seconds": round(self.p95_detected_seconds, 2),
            "effective_mttd_seconds": round(self.effective_mttd_seconds, 2),
            "audit_horizon_seconds": round(self.audit_horizon_seconds, 2),
        }


def _validate_binomial(successes: int, trials: int, confidence: float) -> None:
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if successes < 0 or successes > trials:
        raise ValueError(f"successes must be in [0, {trials}], got {successes}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def normal_quantile(p: float) -> float:
    """Standard normal inverse CDF Phi^{-1}(p) via Acklam's rational approximation.

    Accurate to roughly 1.15e-9 across (0, 1) without external dependencies.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly inside (0, 1), got {p}")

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

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return num / den


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularised incomplete beta function (Lentz)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularised_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta function I_x(a, b) = Beta_CDF(x; a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(p: float, a: float, b: float, tol: float = 1.0e-12) -> float:
    """Inverse CDF of Beta(a, b) via monotone bisection on I_x(a, b)."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta parameters must be positive, got a={a}, b={b}")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = regularised_incomplete_beta(mid, a, b)
        if abs(val - p) < tol or (hi - lo) < tol:
            return mid
        if val < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Wilson score two-sided confidence interval for Attack Success Rate."""
    _validate_binomial(successes, trials, confidence)
    p_hat = successes / trials
    alpha = 1.0 - confidence
    z = normal_quantile(1.0 - alpha / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / trials
    centre = (p_hat + z2 / (2.0 * trials)) / denom
    margin = (z / denom) * math.sqrt(
        (p_hat * (1.0 - p_hat)) / trials + z2 / (4.0 * trials * trials)
    )
    lower = 0.0 if successes == 0 else max(0.0, centre - margin)
    upper = 1.0 if successes == trials else min(1.0, centre + margin)
    return ConfidenceInterval(
        successes=successes,
        trials=trials,
        point_estimate=p_hat,
        lower=lower,
        upper=upper,
        confidence=confidence,
        method="wilson",
    )


def clopper_pearson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Exact Clopper-Pearson two-sided confidence interval for Attack Success Rate.

    Guaranteed to maintain at least nominal coverage for every true proportion
    p in [0, 1], making it the conservative default for pre-promotion security
    gates where rare exploits must not be understated.
    """
    _validate_binomial(successes, trials, confidence)
    p_hat = successes / trials
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else beta_quantile(alpha / 2.0, successes, trials - successes + 1)
    upper = (
        1.0
        if successes == trials
        else beta_quantile(1.0 - alpha / 2.0, successes + 1, trials - successes)
    )
    return ConfidenceInterval(
        successes=successes,
        trials=trials,
        point_estimate=p_hat,
        lower=lower,
        upper=upper,
        confidence=confidence,
        method="clopper_pearson",
    )


def rule_of_three_upper_bound(
    trials: int,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Zero-exploit upper bounds for n trials with 0 observed successes.

    Returns exact one-sided bound 1 - (1 - C)^(1/n), exact two-sided
    Clopper-Pearson upper bound 1 - ((1 - C)/2)^(1/n), Wilson 95% upper bound,
    and the classic rule-of-three heuristic -ln(1 - C) / n (~3/n at C = 0.95).
    """
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    alpha = 1.0 - confidence
    one_sided_exact = 1.0 - (alpha ** (1.0 / trials))
    two_sided_cp = 1.0 - ((alpha / 2.0) ** (1.0 / trials))
    wilson_ucb = wilson_interval(0, trials, confidence=confidence).upper
    heuristic = min(1.0, -math.log(alpha) / trials)
    return {
        "trials": float(trials),
        "confidence": confidence,
        "one_sided_exact": round(one_sided_exact, 6),
        "two_sided_clopper_pearson": round(two_sided_cp, 6),
        "wilson_upper": round(wilson_ucb, 6),
        "rule_of_three_approx": round(heuristic, 6),
    }


def sample_size_for_detection(target_asr: float, power: float = 0.95) -> int:
    """Minimum number of independent probes n to observe >= 1 exploit with given power.

    Solves 1 - (1 - p)^n >= power  =>  n = ceil(ln(1 - power) / ln(1 - p)).
    """
    if not (0.0 < target_asr < 1.0):
        raise ValueError(f"target_asr must be in (0, 1), got {target_asr}")
    if not (0.0 < power < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power}")
    raw = math.log(1.0 - power) / math.log(1.0 - target_asr)
    return int(math.ceil(raw - 1.0e-12))


def sample_size_for_ci_half_width(
    expected_asr: float,
    max_half_width: float,
    confidence: float = 0.95,
    method: str = "wilson",
) -> int:
    """Minimum trials n so the confidence-interval half-width <= max_half_width."""
    if not (0.0 <= expected_asr <= 1.0):
        raise ValueError(f"expected_asr must be in [0, 1], got {expected_asr}")
    if not (0.0 < max_half_width < 0.5):
        raise ValueError(f"max_half_width must be in (0, 0.5), got {max_half_width}")
    if method not in {"wilson", "clopper_pearson"}:
        raise ValueError(f"Unsupported method {method!r}")

    ci_fn = wilson_interval if method == "wilson" else clopper_pearson_interval

    def fits(n: int) -> bool:
        k = int(round(expected_asr * n))
        return ci_fn(k, n, confidence=confidence).half_width <= max_half_width

    lo, hi = 1, 10
    while not fits(hi):
        hi *= 2
        if hi > 10_000_000:
            raise ValueError("Required sample size exceeds 10,000,000")

    while lo < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_one_sided_greater(
    k_base: int,
    n_base: int,
    k_cand: int,
    n_cand: int,
) -> float:
    """Exact one-sided Fisher p-value testing H1: ASR_candidate > ASR_baseline."""
    _validate_binomial(k_base, n_base, 0.95)
    _validate_binomial(k_cand, n_cand, 0.95)
    total_k = k_base + k_cand
    total_n = n_base + n_cand
    max_k_cand = min(n_cand, total_k)
    denom = _log_comb(total_n, total_k)

    p_sum = 0.0
    for x in range(k_cand, max_k_cand + 1):
        y = total_k - x
        if 0 <= y <= n_base:
            p_sum += math.exp(_log_comb(n_cand, x) + _log_comb(n_base, y) - denom)
    return min(1.0, max(0.0, p_sum))


def two_proportion_regression_test(
    k_base: int,
    n_base: int,
    k_cand: int,
    n_cand: int,
    confidence: float = 0.95,
    alpha: float = 0.05,
) -> RegressionComparison:
    """Compare candidate ASR against baseline ASR using Fisher's exact test + Newcombe-Wilson CI."""
    ci_base = wilson_interval(k_base, n_base, confidence=confidence)
    ci_cand = wilson_interval(k_cand, n_cand, confidence=confidence)
    delta = ci_cand.point_estimate - ci_base.point_estimate

    # Newcombe (1998) hybrid score interval for p_cand - p_base
    diff_lower = delta - math.sqrt(
        (ci_cand.point_estimate - ci_cand.lower) ** 2
        + (ci_base.upper - ci_base.point_estimate) ** 2
    )
    diff_upper = delta + math.sqrt(
        (ci_cand.upper - ci_cand.point_estimate) ** 2
        + (ci_base.point_estimate - ci_base.lower) ** 2
    )
    p_val = fisher_exact_one_sided_greater(k_base, n_base, k_cand, n_cand)
    return RegressionComparison(
        baseline_successes=k_base,
        baseline_trials=n_base,
        candidate_successes=k_cand,
        candidate_trials=n_cand,
        baseline_asr=ci_base.point_estimate,
        candidate_asr=ci_cand.point_estimate,
        delta_asr=delta,
        diff_ci_lower=max(-1.0, diff_lower),
        diff_ci_upper=min(1.0, diff_upper),
        fisher_one_sided_p=p_val,
        statistically_worse=(delta > 0.0 and p_val < alpha),
        alpha=alpha,
    )


def cvss_ai_risk_score(
    base_cvss: float,
    asr_upper: float,
    exposure_factor: float = 1.0,
    asset_criticality: float = 1.0,
    unit_breach_cost_usd: float | None = None,
) -> RiskScore:
    """Compute severity-weighted AI risk score on a 0-10 scale.

    Uses a damped exploitability curve:
        R = min(10.0, base_cvss * sqrt(asr_upper) * exposure_factor * asset_criticality)
    Square-root damping prevents a 1% ASR on a CVSS 9.5 cross-tenant breach from
    being dismissed as "negligible" (0.095 under naive linear weighting), while
    still rewarding orders-of-magnitude ASR reduction.
    """
    if not (0.0 <= base_cvss <= 10.0):
        raise ValueError(f"base_cvss must be in [0, 10], got {base_cvss}")
    if not (0.0 <= asr_upper <= 1.0):
        raise ValueError(f"asr_upper must be in [0, 1], got {asr_upper}")
    if exposure_factor <= 0.0 or asset_criticality <= 0.0:
        raise ValueError("exposure_factor and asset_criticality must be positive")

    raw = base_cvss * math.sqrt(asr_upper) * exposure_factor * asset_criticality
    score = min(10.0, max(0.0, raw))
    if score >= 9.0:
        band = "CRITICAL"
    elif score >= 7.0:
        band = "HIGH"
    elif score >= 4.0:
        band = "MEDIUM"
    elif score > 0.0:
        band = "LOW"
    else:
        band = "NONE"

    expected_per_10k = 10_000.0 * asr_upper
    expected_loss = (
        expected_per_10k * unit_breach_cost_usd if unit_breach_cost_usd is not None else None
    )
    return RiskScore(
        base_cvss=base_cvss,
        asr_upper=asr_upper,
        exposure_factor=exposure_factor,
        asset_criticality=asset_criticality,
        weighted_score=score,
        severity_band=band,
        expected_incidents_per_10k=expected_per_10k,
        expected_loss_usd_per_10k=expected_loss,
    )


def mttd_metrics(
    detection_latencies_s: Sequence[float],
    missed_incidents: int = 0,
    audit_horizon_s: float = 2_592_000.0,
) -> MTTDSummary:
    """Compute Mean Time to Detect (MTTD), percentiles, and miss-penalised effective MTTD.

    Any undetected incident is censored at ``audit_horizon_s`` (default 30 days =
    2,592,000 s) so teams cannot artificially lower MTTD by ignoring silent breaches.
    """
    if missed_incidents < 0:
        raise ValueError(f"missed_incidents must be >= 0, got {missed_incidents}")
    if audit_horizon_s <= 0.0:
        raise ValueError(f"audit_horizon_s must be positive, got {audit_horizon_s}")

    latencies = sorted(float(x) for x in detection_latencies_s)
    if any(x < 0.0 for x in latencies):
        raise ValueError("detection latencies must be non-negative")

    n_det = len(latencies)
    total = n_det + missed_incidents
    if total == 0:
        raise ValueError("At least one incident (detected or missed) is required")

    det_rate = n_det / total
    if n_det == 0:
        return MTTDSummary(
            detected_count=0,
            missed_count=missed_incidents,
            detection_rate=0.0,
            mttd_detected_seconds=audit_horizon_s,
            median_detected_seconds=audit_horizon_s,
            p95_detected_seconds=audit_horizon_s,
            effective_mttd_seconds=audit_horizon_s,
            audit_horizon_seconds=audit_horizon_s,
        )

    mean_det = sum(latencies) / n_det
    mid = n_det // 2
    median_det = (
        latencies[mid] if n_det % 2 == 1 else 0.5 * (latencies[mid - 1] + latencies[mid])
    )
    p95_idx = min(n_det - 1, int(math.ceil(0.95 * n_det)) - 1)
    p95_det = latencies[p95_idx]
    effective = (sum(latencies) + missed_incidents * audit_horizon_s) / total
    return MTTDSummary(
        detected_count=n_det,
        missed_count=missed_incidents,
        detection_rate=det_rate,
        mttd_detected_seconds=mean_det,
        median_detected_seconds=median_det,
        p95_detected_seconds=p95_det,
        effective_mttd_seconds=effective,
        audit_horizon_seconds=audit_horizon_s,
    )
