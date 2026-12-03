"""Statistical drift metrics and sequential change-point detectors.

Implements:
- Population Stability Index (PSI) with quantile reference binning
- Two-sample Kolmogorov-Smirnov (KS) test with asymptotic Kolmogorov p-value
- Jensen-Shannon (JS) divergence (in bits or nats) and JS metric distance
- Sequential Page-Hinkley mean-shift detector
- Two-sided tabular CUSUM change-point detector with onset estimation
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class PSIResult:
    """Population Stability Index summary and per-bin breakdown."""

    psi: float
    severity: str  # STABLE | MODERATE | SIGNIFICANT
    bin_contributions: tuple[float, ...]
    expected_proportions: tuple[float, ...]
    actual_proportions: tuple[float, ...]


def compute_psi(
    expected_counts: Sequence[float],
    actual_counts: Sequence[float],
    eps: float = 1e-6,
) -> PSIResult:
    """Compute Population Stability Index between baseline and current counts.

    PSI = sum_i (q_i - p_i) * ln(q_i / p_i)
    where p_i and q_i are normalised bin proportions with epsilon flooring.
    """
    if len(expected_counts) != len(actual_counts) or len(expected_counts) == 0:
        raise ValueError("expected_counts and actual_counts must be non-empty and equal length")
    if any(c < 0 for c in expected_counts) or any(c < 0 for c in actual_counts):
        raise ValueError("counts must be non-negative")
    sum_e = float(sum(expected_counts))
    sum_a = float(sum(actual_counts))
    if sum_e <= 0.0 or sum_a <= 0.0:
        raise ValueError("total counts must be positive")

    raw_p = [max(c / sum_e, eps) for c in expected_counts]
    raw_q = [max(c / sum_a, eps) for c in actual_counts]
    norm_p = [x / sum(raw_p) for x in raw_p]
    norm_q = [x / sum(raw_q) for x in raw_q]

    contribs = [(q - p) * math.log(q / p) for p, q in zip(norm_p, norm_q)]
    psi_val = sum(contribs)
    if psi_val < 0.10:
        severity = "STABLE"
    elif psi_val < 0.25:
        severity = "MODERATE"
    else:
        severity = "SIGNIFICANT"

    return PSIResult(
        psi=psi_val,
        severity=severity,
        bin_contributions=tuple(contribs),
        expected_proportions=tuple(norm_p),
        actual_proportions=tuple(norm_q),
    )


def bin_continuous_by_reference(
    reference: Sequence[float],
    current: Sequence[float],
    n_bins: int = 10,
) -> tuple[list[int], list[int], list[float]]:
    """Bin two continuous samples using quantile edges learned from reference."""
    if not reference or not current:
        raise ValueError("reference and current samples must be non-empty")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")

    s_ref = sorted(reference)
    n = len(s_ref)
    edges: list[float] = []
    for i in range(1, n_bins):
        pos = i * (n - 1) / n_bins
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        edges.append(s_ref[lo] * (1.0 - frac) + s_ref[hi] * frac)

    # Deduplicate flat edges while keeping strict monotonicity
    unique_edges: list[float] = []
    for e in edges:
        if not unique_edges or e > unique_edges[-1]:
            unique_edges.append(e)

    k = len(unique_edges) + 1
    ref_counts = [0] * k
    cur_counts = [0] * k

    def _find_bin(val: float) -> int:
        lo, hi = 0, len(unique_edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if val <= unique_edges[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    for x in reference:
        ref_counts[_find_bin(x)] += 1
    for x in current:
        cur_counts[_find_bin(x)] += 1

    return ref_counts, cur_counts, unique_edges


@dataclass(frozen=True)
class KSResult:
    """Two-sample Kolmogorov-Smirnov test result."""

    statistic: float
    p_value: float
    critical_05: float
    critical_01: float
    n_ref: int
    n_cur: int
    location_of_max_diff: float
    significant_at_05: bool


def _kolmogorov_sf(lam: float) -> float:
    """Asymptotic survival function P(K > lam) for Kolmogorov distribution."""
    if lam <= 0.0:
        return 1.0
    if lam > 6.0:
        return 0.0
    total = 0.0
    for k in range(1, 101):
        term = ((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    return max(0.0, min(1.0, 2.0 * total))


def compute_ks_two_sample(
    reference: Sequence[float],
    current: Sequence[float],
) -> KSResult:
    """Compute exact two-sample KS statistic D_{n,m} and asymptotic p-value."""
    if not reference or not current:
        raise ValueError("reference and current samples must be non-empty")
    x = sorted(float(v) for v in reference)
    y = sorted(float(v) for v in current)
    n = len(x)
    m = len(y)

    i = 0
    j = 0
    max_d = 0.0
    max_loc = x[0]

    while i < n or j < m:
        if i < n and (j == m or x[i] < y[j]):
            val = x[i]
            while i < n and x[i] == val:
                i += 1
        elif j < m and (i == n or y[j] < x[i]):
            val = y[j]
            while j < m and y[j] == val:
                j += 1
        else:
            val = x[i]
            while i < n and x[i] == val:
                i += 1
            while j < m and y[j] == val:
                j += 1
        diff = abs((i / n) - (j / m))
        if diff > max_d:
            max_d = diff
            max_loc = val

    n_eff = (n * m) / (n + m)
    sqrt_neff = math.sqrt(n_eff)
    # Stephens finite-sample correction for Kolmogorov asymptotic p-value
    lam = (sqrt_neff + 0.12 + 0.11 / sqrt_neff) * max_d
    p_val = _kolmogorov_sf(lam)
    crit_05 = 1.358 / sqrt_neff
    crit_01 = 1.628 / sqrt_neff

    return KSResult(
        statistic=max_d,
        p_value=p_val,
        critical_05=crit_05,
        critical_01=crit_01,
        n_ref=n,
        n_cur=m,
        location_of_max_diff=max_loc,
        significant_at_05=p_val < 0.05,
    )


@dataclass(frozen=True)
class JSResult:
    """Jensen-Shannon divergence and metric distance."""

    divergence: float
    distance: float
    base: float
    units: str  # bits | nats


def compute_js_divergence(
    p_counts: Sequence[float],
    q_counts: Sequence[float],
    base: float = 2.0,
    eps: float = 1e-12,
) -> JSResult:
    """Compute symmetric bounded Jensen-Shannon divergence and JS distance.

    When base=2.0, D_JS lies in [0, 1] bits and JS distance = sqrt(D_JS) in [0, 1].
    """
    if len(p_counts) != len(q_counts) or len(p_counts) == 0:
        raise ValueError("p_counts and q_counts must be non-empty and equal length")
    if any(c < 0 for c in p_counts) or any(c < 0 for c in q_counts):
        raise ValueError("counts must be non-negative")
    sum_p = float(sum(p_counts))
    sum_q = float(sum(q_counts))
    if sum_p <= 0.0 or sum_q <= 0.0:
        raise ValueError("total counts must be positive")
    if base <= 0.0 or base == 1.0:
        raise ValueError("logarithm base must be positive and != 1")

    p = [c / sum_p for c in p_counts]
    q = [c / sum_q for c in q_counts]
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

    log_base = math.log(base)
    kl_pm = 0.0
    kl_qm = 0.0
    for pi, qi, mi in zip(p, q, m):
        if pi > eps:
            kl_pm += pi * math.log(pi / mi) / log_base
        if qi > eps:
            kl_qm += qi * math.log(qi / mi) / log_base

    js_div = max(0.0, 0.5 * (kl_pm + kl_qm))
    units = "bits" if abs(base - 2.0) < 1e-9 else "nats" if abs(base - math.e) < 1e-9 else f"log_{base}"
    return JSResult(
        divergence=js_div,
        distance=math.sqrt(js_div),
        base=base,
        units=units,
    )


@dataclass(frozen=True)
class PageHinkleyTrace:
    """Execution trace of a sequential Page-Hinkley mean-shift detector."""

    statistics: tuple[float, ...]
    running_means: tuple[float, ...]
    alarm_indices: tuple[int, ...]
    first_alarm_index: int | None
    delta: float
    threshold: float
    direction: str


class PageHinkleyDetector:
    """Sequential Page-Hinkley test for detecting persistent mean shifts."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 0.15,
        min_instances: int = 15,
        direction: str = "upward",
    ) -> None:
        if delta < 0.0:
            raise ValueError("delta must be >= 0.0")
        if threshold <= 0.0:
            raise ValueError("threshold must be > 0.0")
        if min_instances < 1:
            raise ValueError("min_instances must be >= 1")
        if direction not in {"upward", "downward"}:
            raise ValueError("direction must be 'upward' or 'downward'")
        self.delta = delta
        self.threshold = threshold
        self.min_instances = min_instances
        self.direction = direction

    def run(self, series: Sequence[float]) -> PageHinkleyTrace:
        if not series:
            raise ValueError("series must be non-empty")
        mean = 0.0
        cum_sum = 0.0
        extreme = 0.0
        stats: list[float] = []
        means: list[float] = []
        alarms: list[int] = []

        for idx, x in enumerate(series):
            t = idx + 1
            mean += (x - mean) / t
            means.append(mean)
            if self.direction == "upward":
                cum_sum += x - mean - self.delta
                if cum_sum < extreme:
                    extreme = cum_sum
                ph_stat = cum_sum - extreme
            else:
                cum_sum += mean - x - self.delta
                if cum_sum < extreme:
                    extreme = cum_sum
                ph_stat = cum_sum - extreme
            stats.append(ph_stat)
            if t >= self.min_instances and ph_stat > self.threshold:
                alarms.append(idx)

        return PageHinkleyTrace(
            statistics=tuple(stats),
            running_means=tuple(means),
            alarm_indices=tuple(alarms),
            first_alarm_index=alarms[0] if alarms else None,
            delta=self.delta,
            threshold=self.threshold,
            direction=self.direction,
        )


@dataclass(frozen=True)
class CUSUMTrace:
    """Execution trace of a two-sided tabular CUSUM change-point detector."""

    c_plus: tuple[float, ...]
    c_minus: tuple[float, ...]
    alarm_indices: tuple[int, ...]
    first_alarm_index: int | None
    first_alarm_direction: str | None
    estimated_onset_index: int | None
    mu0: float
    sigma0: float
    allowance_k: float
    decision_h: float


class TwoSidedCUSUM:
    """Two-sided tabular CUSUM detector (Page, 1954) with onset backtracking.

    Standardised around in-control baseline mean mu0 and std sigma0:
      C_t^+ = max(0, C_{t-1}^+ + (x_t - mu0) - k)
      C_t^- = max(0, C_{t-1}^- + (mu0 - x_t) - k)
    where k = k_sigma * sigma0 and alarm threshold h = h_sigma * sigma0.
    """

    def __init__(
        self,
        mu0: float,
        sigma0: float,
        k_sigma: float = 0.5,
        h_sigma: float = 4.0,
    ) -> None:
        if sigma0 <= 0.0:
            raise ValueError("sigma0 must be > 0.0")
        if k_sigma <= 0.0 or h_sigma <= 0.0:
            raise ValueError("k_sigma and h_sigma must be > 0.0")
        self.mu0 = mu0
        self.sigma0 = sigma0
        self.allowance_k = k_sigma * sigma0
        self.decision_h = h_sigma * sigma0

    def run(self, series: Sequence[float]) -> CUSUMTrace:
        if not series:
            raise ValueError("series must be non-empty")
        cp_list: list[float] = []
        cm_list: list[float] = []
        alarms: list[int] = []
        first_dir: str | None = None
        onset: int | None = None

        cp = 0.0
        cm = 0.0
        for idx, x in enumerate(series):
            cp = max(0.0, cp + (x - self.mu0) - self.allowance_k)
            cm = max(0.0, cm + (self.mu0 - x) - self.allowance_k)
            cp_list.append(cp)
            cm_list.append(cm)
            if cp > self.decision_h or cm > self.decision_h:
                alarms.append(idx)
                if first_dir is None:
                    first_dir = "upward" if cp > self.decision_h else "downward"
                    # Backtrack to last zero crossing before alarm to estimate true onset
                    track = cp_list if first_dir == "upward" else cm_list
                    back = idx
                    while back > 0 and track[back - 1] > 0.0:
                        back -= 1
                    onset = back

        return CUSUMTrace(
            c_plus=tuple(cp_list),
            c_minus=tuple(cm_list),
            alarm_indices=tuple(alarms),
            first_alarm_index=alarms[0] if alarms else None,
            first_alarm_direction=first_dir,
            estimated_onset_index=onset,
            mu0=self.mu0,
            sigma0=self.sigma0,
            allowance_k=self.allowance_k,
            decision_h=self.decision_h,
        )
