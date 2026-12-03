"""Statistical power, exact binomial bounds and minimum sample-size calculators.

Reconciles Chapter 3's Rule-of-Three verification floor (n >= 3 / g*) with exact
Clopper-Pearson binomial bounds, unpaired two-proportion power, and paired McNemar
sample-size formulas for golden-set evaluation sizing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Dict, List


_STD_NORM = NormalDist(0.0, 1.0)


def z_quantile(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be strictly in (0, 1), got {p}.")
    return _STD_NORM.inv_cdf(p)


def normal_cdf(x: float) -> float:
    """Standard normal CDF Phi(x)."""
    return _STD_NORM.cdf(x)


def rule_of_three_n(max_rate: float) -> int:
    """Optimistic zero-error sample size floor: n = ceil(3 / max_rate).

    Exact 95% zero-error bound is ceil(ln(0.05) / ln(1 - max_rate)) ~= ceil(2.9957 / max_rate).
    Chapter 3's ledger uses 3 / g* as a fast lower bound.
    """
    if max_rate <= 0.0 or max_rate >= 1.0:
        raise ValueError("max_rate must be strictly in (0, 1).")
    return math.ceil(3.0 / max_rate)


def exact_zero_error_n(max_rate: float, alpha: float = 0.05) -> int:
    """Exact minimum n such that observing 0 errors gives P(X=0 | p >= max_rate) <= alpha.

    Solves (1 - max_rate)^n <= alpha => n >= ln(alpha) / ln(1 - max_rate).
    """
    if not (0.0 < max_rate < 1.0):
        raise ValueError("max_rate must be in (0, 1).")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    return math.ceil(math.log(alpha) / math.log(1.0 - max_rate))


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(X <= k) for X ~ Binomial(n, p) using log-space stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for i in range(0, k + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_pmf)
    return min(1.0, total)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound on failure rate p.

    Finds p_U such that P(Binomial(n, p_U) <= k) = alpha via bisection.
    For k = 0, exact closed form is 1 - alpha^(1/n).
    """
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid k={k}, n={n}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))

    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if binomial_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def unpaired_sample_size(
    p0: float,
    delta: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """Minimum sample size n per arm for an unpaired two-proportion z-test.

    Tests H0: p1 = p2 = p0 against H1: |p2 - p1| = delta (or one-sided p2 - p1 = delta).
    Uses exact Fleiss/Kelsey pooled-null and unpooled-alternative variance terms:
        n = [ z_a * sqrt(2 * p_bar * (1 - p_bar)) + z_b * sqrt(p1(1-p1) + p2(1-p2)) ]^2 / delta^2
    """
    if not (0.0 < p0 < 1.0):
        raise ValueError("Baseline rate p0 must be strictly in (0, 1).")
    if delta <= 0.0:
        raise ValueError("Effect size delta must be positive.")
    p1 = p0
    # Move toward 0.5 when possible? Keep p2 = p0 - delta if p0 >= 0.5 else p0 + delta, clamped inside (0,1)
    p2 = p0 - delta if p0 >= 0.5 else p0 + delta
    if not (0.0 < p2 < 1.0):
        raise ValueError(f"p2={p2:.6f} falls outside (0, 1) for p0={p0}, delta={delta}.")

    z_a = z_quantile(1.0 - alpha / 2.0) if two_sided else z_quantile(1.0 - alpha)
    z_b = z_quantile(power)
    p_bar = 0.5 * (p1 + p2)
    num = (
        z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    return math.ceil(num / (delta * delta))


def paired_mcnemar_sample_size(
    delta: float,
    discordant_rate: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """Minimum paired golden-set size n for McNemar's test (Connor 1987).

    When incumbent and challenger run on the SAME n items, paired differences depend
    only on the discordant pair rate p_d = p_10 + p_01 (where one model succeeds and
    the other fails), with net gap delta = |p_10 - p_01| <= p_d:
        n = [ z_a * sqrt(p_d) + z_b * sqrt(p_d - delta^2) ]^2 / delta^2
    """
    if delta <= 0.0:
        raise ValueError("Effect size delta must be positive.")
    if not (delta <= discordant_rate <= 1.0):
        raise ValueError(
            f"discordant_rate ({discordant_rate}) must satisfy delta ({delta}) <= p_d <= 1.0."
        )
    z_a = z_quantile(1.0 - alpha / 2.0) if two_sided else z_quantile(1.0 - alpha)
    z_b = z_quantile(power)
    num = (z_a * math.sqrt(discordant_rate) + z_b * math.sqrt(max(0.0, discordant_rate - delta * delta))) ** 2
    return math.ceil(num / (delta * delta))


def paired_mde(
    n: int,
    discordant_rate: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> float:
    """Minimum Detectable Effect (MDE) delta for a fixed paired golden-set size n.

    Solves paired_mcnemar_sample_size(delta, p_d, alpha, power) == n by bisection.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError("discordant_rate must be in (0, 1].")
    z_a = z_quantile(1.0 - alpha / 2.0) if two_sided else z_quantile(1.0 - alpha)
    z_b = z_quantile(power)
    # Solve (z_a * sqrt(p_d) + z_b * sqrt(p_d - d^2))^2 / d^2 = n for d in (0, p_d]
    lo, hi = 1e-7, discordant_rate
    # Check if even at hi, required n exceeds n
    req_at_hi = ((z_a * math.sqrt(discordant_rate) + z_b * math.sqrt(max(0.0, discordant_rate - hi * hi))) ** 2) / (hi * hi)
    if req_at_hi > n:
        return discordant_rate
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        req = ((z_a * math.sqrt(discordant_rate) + z_b * math.sqrt(max(0.0, discordant_rate - mid * mid))) ** 2) / (mid * mid)
        if req > n:
            lo = mid
        else:
            hi = mid
    return hi


def unpaired_mde(
    n: int,
    p0: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> float:
    """Minimum Detectable Effect (MDE) delta for a fixed unpaired sample size n per arm."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if not (0.0 < p0 < 1.0):
        raise ValueError("p0 must be in (0, 1).")
    max_delta = (p0 - 1e-6) if p0 >= 0.5 else (1.0 - p0 - 1e-6)
    lo, hi = 1e-7, max_delta
    if unpaired_sample_size(p0, hi, alpha=alpha, power=power, two_sided=two_sided) > n:
        return max_delta
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if unpaired_sample_size(p0, mid, alpha=alpha, power=power, two_sided=two_sided) > n:
            lo = mid
        else:
            hi = mid
    return hi


def paired_power_at_delta(
    n: int,
    delta: float,
    discordant_rate: float,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Statistical power 1 - beta of a paired McNemar test of size n to detect gap delta."""
    if n <= 0 or delta <= 0.0:
        raise ValueError("n and delta must be positive.")
    if discordant_rate < delta:
        raise ValueError("discordant_rate must be >= delta.")
    z_a = z_quantile(1.0 - alpha / 2.0) if two_sided else z_quantile(1.0 - alpha)
    denom = math.sqrt(max(1e-12, discordant_rate - delta * delta))
    z_stat = (delta * math.sqrt(n) - z_a * math.sqrt(discordant_rate)) / denom
    return normal_cdf(z_stat)


@dataclass(frozen=True)
class WorkloadPowerSummary:
    """Reconciliation of economic tolerable gap g* with feasible golden-set power."""

    workload: str
    organisation: str
    feasible_n: int
    baseline_accuracy: float
    discordant_rate: float
    tolerable_gap_gstar: float
    rule_of_three_n: int
    exact_zero_error_n_95: int
    paired_n_one_sided_80: int
    paired_n_two_sided_80: int
    unpaired_n_two_sided_80: int
    clopper_pearson_zero_err_ub: float
    paired_mde_two_sided_80: float
    unpaired_mde_two_sided_80: float
    power_at_gstar_paired_one_sided: float
    verifiable_by_rule_of_three: bool
    verifiable_at_80pct_power: bool


def reconcile_workload_power(
    workload: str,
    organisation: str,
    feasible_n: int,
    baseline_accuracy: float,
    discordant_rate: float,
    tolerable_gap_gstar: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> WorkloadPowerSummary:
    """Compute all sample-size and power metrics for one workload's golden set."""
    r3 = rule_of_three_n(tolerable_gap_gstar)
    ez = exact_zero_error_n(tolerable_gap_gstar, alpha=alpha)
    p_d = max(discordant_rate, tolerable_gap_gstar)
    pn_1s = paired_mcnemar_sample_size(tolerable_gap_gstar, p_d, alpha=alpha, power=power, two_sided=False)
    pn_2s = paired_mcnemar_sample_size(tolerable_gap_gstar, p_d, alpha=alpha, power=power, two_sided=True)
    un_2s = unpaired_sample_size(baseline_accuracy, tolerable_gap_gstar, alpha=alpha, power=power, two_sided=True)
    cp_ub = clopper_pearson_upper(0, feasible_n, alpha=alpha)
    p_mde = paired_mde(feasible_n, p_d, alpha=alpha, power=power, two_sided=True)
    u_mde = unpaired_mde(feasible_n, baseline_accuracy, alpha=alpha, power=power, two_sided=True)
    pwr_1s = paired_power_at_delta(feasible_n, tolerable_gap_gstar, p_d, alpha=alpha, two_sided=False)
    return WorkloadPowerSummary(
        workload=workload,
        organisation=organisation,
        feasible_n=feasible_n,
        baseline_accuracy=baseline_accuracy,
        discordant_rate=p_d,
        tolerable_gap_gstar=tolerable_gap_gstar,
        rule_of_three_n=r3,
        exact_zero_error_n_95=ez,
        paired_n_one_sided_80=pn_1s,
        paired_n_two_sided_80=pn_2s,
        unpaired_n_two_sided_80=un_2s,
        clopper_pearson_zero_err_ub=cp_ub,
        paired_mde_two_sided_80=p_mde,
        unpaired_mde_two_sided_80=u_mde,
        power_at_gstar_paired_one_sided=pwr_1s,
        verifiable_by_rule_of_three=feasible_n >= r3,
        verifiable_at_80pct_power=feasible_n >= pn_1s,
    )


def handbook_power_reconciliation() -> List[WorkloadPowerSummary]:
    """Reconcile all five case-study golden sets from Chapters 3, 4 and 29.

    Synthetic case assumptions matching 04-code/runs/ch03/derived.txt:
    - Saffron tax_notice_triage (x1 serverless vs API): g* = 0.002626 (0.263 pts), n = 2,000
    - Saffron invoice_extraction (x1 serverless vs API): g* = 0.012363 (1.236 pts), n = 2,000
    - Saffron contract_review (x10 EU selfhost vs API): g* = 0.001175 (0.118 pts), n = 300
    - Saffron contract_review (ADR-0002 EU fallback vs USD 25 manual): g* = 25/400 = 0.0625 (6.25 pts), n = 300
    - Nilgiri Labs diff_summary_150 (local desk-side vs API): target delta = 0.05 (5.0 pts), n = 150
    - Aldermoor clinical_summary_400 (air-gapped H100 vs clinician gold): target delta = 0.025 (2.5 pts), n = 400
    """
    specs = [
        ("tax_notice_triage", "Saffron Ledger", 2000, 0.960, 0.030, 0.002626),
        ("invoice_extraction", "Saffron Ledger", 2000, 0.945, 0.045, 0.012363),
        ("contract_review_cost_arb", "Saffron Ledger", 300, 0.970, 0.035, 0.001175),
        ("contract_review_adr0002_fallback", "Saffron Ledger", 300, 0.970, 0.055, 0.0625),
        ("diff_summary_150", "Nilgiri Labs", 150, 0.900, 0.080, 0.0500),
        ("clinical_summary_400", "Aldermoor Health Data GmbH", 400, 0.965, 0.030, 0.0250),
    ]
    return [reconcile_workload_power(*s) for s in specs]
