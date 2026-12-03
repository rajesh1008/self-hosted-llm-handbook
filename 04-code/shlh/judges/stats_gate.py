"""Statistical acceptance gates, non-inferiority testing, and Neyman sampling (Unit 32).

Operationalises Framework 6 acceptance gates:
- McNemar's exact & continuity-corrected test for paired binary outcomes.
- Paired bootstrap confidence intervals.
- Non-inferiority hypothesis testing (preventing the p > 0.05 equivalence fallacy).
- Exact Clopper-Pearson upper bounds for zero-error clinical/safety gates (Aldermoor).
- Neyman / cost-weighted optimal stratified allocation for human adjudication.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.judges.calibration import _binomial_two_sided_pvalue, _normal_quantile


@dataclass(frozen=True)
class McNemarResult:
    """Paired 2x2 contingency table and McNemar's test result."""

    n_pairs: int
    n11_both_pass: int
    n10_baseline_only: int
    n01_candidate_only: int
    n00_both_fail: int
    baseline_rate: float
    candidate_rate: float
    paired_diff: float
    discordant_total: int
    chi2_edwards: float
    exact_two_sided_p: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def mcnemar_test(
    baseline_pass: Sequence[int],
    candidate_pass: Sequence[int],
) -> McNemarResult:
    """Run exact and Edwards continuity-corrected McNemar's test on paired binary outcomes."""
    n = len(baseline_pass)
    if n == 0 or len(candidate_pass) != n:
        raise ValueError("baseline_pass and candidate_pass must be non-empty and equal length")

    n11 = n10 = n01 = n00 = 0
    for b, c in zip(baseline_pass, candidate_pass):
        if b not in (0, 1) or c not in (0, 1):
            raise ValueError(f"Outcomes must be 0 or 1, got ({b}, {c})")
        if b == 1 and c == 1:
            n11 += 1
        elif b == 1 and c == 0:
            n10 += 1
        elif b == 0 and c == 1:
            n01 += 1
        else:
            n00 += 1

    disc = n10 + n01
    if disc == 0:
        chi2 = 0.0
        exact_p = 1.0
    else:
        num = max(0.0, abs(n10 - n01) - 1.0)
        chi2 = (num * num) / disc
        exact_p = _binomial_two_sided_pvalue(n01, disc, 0.5)

    base_rate = (n11 + n10) / n
    cand_rate = (n11 + n01) / n
    return McNemarResult(
        n_pairs=n,
        n11_both_pass=n11,
        n10_baseline_only=n10,
        n01_candidate_only=n01,
        n00_both_fail=n00,
        baseline_rate=base_rate,
        candidate_rate=cand_rate,
        paired_diff=cand_rate - base_rate,
        discordant_total=disc,
        chi2_edwards=chi2,
        exact_two_sided_p=exact_p,
    )


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap estimate for candidate minus baseline score difference."""

    n_pairs: int
    baseline_mean: float
    candidate_mean: float
    observed_diff: float
    bootstrap_se: float
    ci_two_sided_lower: float
    ci_two_sided_upper: float
    one_sided_lower_bound: float
    alpha: float
    n_resamples: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 32001,
) -> PairedBootstrapResult:
    """Compute paired bootstrap confidence intervals for (candidate - baseline).

    Returns both the two-sided (1 - alpha) CI and the one-sided (1 - alpha)
    lower confidence bound used in non-inferiority testing.
    """
    n = len(baseline_scores)
    if n == 0 or len(candidate_scores) != n:
        raise ValueError("baseline_scores and candidate_scores must be non-empty and equal length")
    if n_resamples < 500:
        raise ValueError("n_resamples must be at least 500")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")

    diffs = [float(c) - float(b) for b, c in zip(baseline_scores, candidate_scores)]
    base_mean = sum(baseline_scores) / n
    cand_mean = sum(candidate_scores) / n
    obs_diff = cand_mean - base_mean

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total / n)

    boot_means.sort()
    mean_b = sum(boot_means) / n_resamples
    se_b = math.sqrt(sum((x - mean_b) ** 2 for x in boot_means) / (n_resamples - 1))

    lo_2 = boot_means[max(0, int(math.floor((alpha / 2.0) * n_resamples)))]
    hi_2 = boot_means[min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)]
    lo_1 = boot_means[max(0, int(math.floor(alpha * n_resamples)))]

    return PairedBootstrapResult(
        n_pairs=n,
        baseline_mean=base_mean,
        candidate_mean=cand_mean,
        observed_diff=obs_diff,
        bootstrap_se=se_b,
        ci_two_sided_lower=lo_2,
        ci_two_sided_upper=hi_2,
        one_sided_lower_bound=lo_1,
        alpha=alpha,
        n_resamples=n_resamples,
    )


@dataclass(frozen=True)
class NonInferiorityResult:
    """Formal paired non-inferiority gate decision (H0: delta <= -margin)."""

    n_pairs: int
    margin_delta: float
    alpha_one_sided: float
    observed_diff: float
    paired_se_analytic: float
    analytic_one_sided_lower: float
    bootstrap_one_sided_lower: float
    mcnemar_two_sided_p: Optional[float]
    passed_analytic: bool
    passed_bootstrap: bool
    decision: str
    underpowered_equivalence_trap: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def non_inferiority_test(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    margin_delta: float,
    alpha_one_sided: float = 0.05,
    n_resamples: int = 6000,
    seed: int = 32001,
) -> NonInferiorityResult:
    """Test H0: (theta_cand - theta_base) <= -margin_delta vs H1: > -margin_delta.

    Rejects H0 (proves non-inferiority) only when BOTH the paired analytic and
    paired bootstrap one-sided (1 - alpha) lower confidence bounds exceed -margin_delta.
    Explicitly flags the classic statistical trap where a two-sided difference test
    is non-significant (p >= 0.05) yet the non-inferiority bound crosses -margin_delta.
    """
    if margin_delta <= 0.0:
        raise ValueError(f"margin_delta must be strictly positive, got {margin_delta}")
    n = len(baseline_scores)
    if n < 2 or len(candidate_scores) != n:
        raise ValueError("Require at least 2 paired observations of equal length")

    diffs = [float(c) - float(b) for b, c in zip(baseline_scores, candidate_scores)]
    obs_diff = sum(diffs) / n
    sample_var = sum((d - obs_diff) ** 2 for d in diffs) / (n - 1)
    se_analytic = math.sqrt(sample_var / n)
    z = _normal_quantile(1.0 - alpha_one_sided)
    analytic_lower = obs_diff - z * se_analytic

    boot = paired_bootstrap_ci(
        baseline_scores,
        candidate_scores,
        n_resamples=n_resamples,
        alpha=alpha_one_sided,
        seed=seed,
    )
    boot_lower = boot.one_sided_lower_bound

    is_binary = all(x in (0, 1, 0.0, 1.0) for x in baseline_scores) and all(
        x in (0, 1, 0.0, 1.0) for x in candidate_scores
    )
    mc_p: Optional[float] = None
    if is_binary:
        mc = mcnemar_test([int(x) for x in baseline_scores], [int(x) for x in candidate_scores])
        mc_p = mc.exact_two_sided_p

    passed_a = analytic_lower > -margin_delta
    passed_b = boot_lower > -margin_delta

    if passed_a and passed_b:
        decision = "NON_INFERIOR_PASS"
    elif obs_diff <= -margin_delta:
        decision = "REJECT_INFERIOR"
    else:
        decision = "HOLD_UNDERPOWERED"

    # Detect the fallacy: McNemar shows p >= 0.05 ("no significant difference") yet NI fails!
    trap = (mc_p is not None and mc_p >= 0.05) and not (passed_a and passed_b)

    return NonInferiorityResult(
        n_pairs=n,
        margin_delta=margin_delta,
        alpha_one_sided=alpha_one_sided,
        observed_diff=obs_diff,
        paired_se_analytic=se_analytic,
        analytic_one_sided_lower=analytic_lower,
        bootstrap_one_sided_lower=boot_lower,
        mcnemar_two_sided_p=mc_p,
        passed_analytic=passed_a,
        passed_bootstrap=passed_b,
        decision=decision,
        underpowered_equivalence_trap=trap,
    )


def required_paired_sample_size(
    margin_delta: float,
    discordant_rate: float,
    expected_diff: float = 0.0,
    alpha_one_sided: float = 0.05,
    power: float = 0.80,
) -> int:
    """Minimum paired golden-set size for a non-inferiority test at target power.

    Uses the paired binary variance approximation Var(d_i) ~= p_disc - expected_diff^2.
    """
    if margin_delta <= 0.0:
        raise ValueError("margin_delta must be positive")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError("discordant_rate must lie in (0, 1]")
    if margin_delta + expected_diff <= 0.0:
        raise ValueError("expected_diff cannot be worse than or equal to -margin_delta")
    if not (0.0 < alpha_one_sided < 0.5) or not (0.5 <= power < 1.0):
        raise ValueError("Invalid alpha_one_sided or power")

    z_a = _normal_quantile(1.0 - alpha_one_sided)
    z_b = _normal_quantile(power)
    var_d = max(1e-9, discordant_rate - expected_diff * expected_diff)
    n_req = ((z_a + z_b) ** 2) * var_d / ((margin_delta + expected_diff) ** 2)
    return int(math.ceil(n_req))


def required_unpaired_sample_size_per_arm(
    margin_delta: float,
    baseline_rate: float,
    expected_diff: float = 0.0,
    alpha_one_sided: float = 0.05,
    power: float = 0.80,
) -> int:
    """Unpaired two-sample size per arm for comparison with paired golden-set efficiency."""
    cand_rate = max(0.001, min(0.999, baseline_rate + expected_diff))
    if margin_delta + expected_diff <= 0.0:
        raise ValueError("expected_diff cannot be worse than or equal to -margin_delta")
    z_a = _normal_quantile(1.0 - alpha_one_sided)
    z_b = _normal_quantile(power)
    var_sum = baseline_rate * (1.0 - baseline_rate) + cand_rate * (1.0 - cand_rate)
    return int(math.ceil(((z_a + z_b) ** 2) * var_sum / ((margin_delta + expected_diff) ** 2)))


def clopper_pearson_upper_bound(k_errors: int, n_reviewed: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound on error rate.

    For k_errors == 0, simplifies analytically to 1 - alpha^(1 / n_reviewed).
    For k_errors > 0, solves sum_{i=0..k} C(n, i) p^i (1-p)^{n-i} = alpha by bisection.
    """
    if n_reviewed <= 0 or k_errors < 0 or k_errors > n_reviewed:
        raise ValueError(f"Invalid counts: k={k_errors}, n={n_reviewed}")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if k_errors == n_reviewed:
        return 1.0
    if k_errors == 0:
        return 1.0 - (alpha ** (1.0 / n_reviewed))

    def lower_tail(p: float) -> float:
        return sum(
            math.comb(n_reviewed, i) * (p ** i) * ((1.0 - p) ** (n_reviewed - i))
            for i in range(k_errors + 1)
        )

    lo, hi = k_errors / n_reviewed, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if lower_tail(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def zero_error_sample_size(max_tolerable_rate: float, alpha: float = 0.05) -> int:
    """Minimum n with 0 observed critical errors to guarantee upper bound <= max_tolerable_rate."""
    if not (0.0 < max_tolerable_rate < 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("max_tolerable_rate and alpha must lie in (0, 1)")
    return int(math.ceil(math.log(alpha) / math.log(1.0 - max_tolerable_rate)))


@dataclass(frozen=True)
class StratumSpec:
    """Specification of an evaluation slice for stratified human adjudication."""

    name: str
    population_size: int
    expected_pass_rate: float
    review_cost_usd: float = 1.0
    mandatory_full_review: bool = False


@dataclass(frozen=True)
class AllocationPlan:
    """Comparison of Neyman cost-optimal allocation vs SRS and proportional allocation."""

    allocations: Dict[str, int]
    total_samples: int
    total_cost_usd: float
    neyman_variance: float
    proportional_variance: float
    srs_variance: float
    variance_reduction_vs_srs_pct: float
    variance_reduction_vs_prop_pct: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def neyman_allocation(
    strata: Sequence[StratumSpec],
    total_sample_budget: int,
    min_per_stratum: int = 5,
    cost_weighted: bool = False,
) -> AllocationPlan:
    """Compute Neyman (or cost-weighted optimal) stratified human-review sample sizes.

    Neyman allocation (equal cost): n_h proportional to N_h * sigma_h.
    Cost-weighted optimal allocation: n_h proportional to N_h * sigma_h / sqrt(c_h).
    Respects mandatory_full_review strata (n_h = N_h) and caps n_h <= N_h.
    """
    if not strata:
        raise ValueError("strata must be non-empty")
    total_n = sum(s.population_size for s in strata)
    if total_sample_budget <= 0 or total_sample_budget > total_n:
        raise ValueError(f"total_sample_budget must lie in [1, {total_n}]")
    if min_per_stratum < 1:
        raise ValueError("min_per_stratum must be >= 1")

    alloc: Dict[str, int] = {}
    remaining = total_sample_budget
    flexible: List[StratumSpec] = []

    for s in strata:
        if s.mandatory_full_review:
            alloc[s.name] = s.population_size
            remaining -= s.population_size
        else:
            base = min(min_per_stratum, s.population_size)
            alloc[s.name] = base
            remaining -= base
            flexible.append(s)

    if remaining < 0:
        raise ValueError(
            "total_sample_budget is smaller than mandatory_full_review + min_per_stratum floor"
        )

    # Iterative water-filling respecting N_h upper caps
    while remaining > 0:
        open_strata = [s for s in flexible if alloc[s.name] < s.population_size]
        if not open_strata:
            break
        weights: Dict[str, float] = {}
        for s in open_strata:
            sigma = math.sqrt(max(1e-6, s.expected_pass_rate * (1.0 - s.expected_pass_rate)))
            denom = math.sqrt(s.review_cost_usd) if cost_weighted else 1.0
            weights[s.name] = (s.population_size * sigma) / denom
        w_sum = sum(weights.values())

        added_any = 0
        # Compute fractional additions and distribute remainder by largest fractional part
        raw_add = {s.name: remaining * (weights[s.name] / w_sum) for s in open_strata}
        floors = {}
        for s in open_strata:
            cap = s.population_size - alloc[s.name]
            inc = min(cap, int(math.floor(raw_add[s.name])))
            floors[s.name] = inc
            alloc[s.name] += inc
            remaining -= inc
            added_any += inc

        if remaining > 0:
            # Assign single units by highest fractional remainder among still-open strata
            candidates = sorted(
                (s for s in open_strata if alloc[s.name] < s.population_size),
                key=lambda s: (raw_add[s.name] - floors[s.name], weights[s.name]),
                reverse=True,
            )
            if not candidates:
                break
            for s in candidates:
                if remaining == 0:
                    break
                alloc[s.name] += 1
                remaining -= 1
                added_any += 1
        if added_any == 0:
            break

    # Compute exact finite-population stratified variance under Neyman, Proportional, and SRS
    def stratified_var(plan: Dict[str, int]) -> float:
        var = 0.0
        for s in strata:
            w_h = s.population_size / total_n
            n_h = plan[s.name]
            if n_h >= s.population_size:
                continue  # finite population correction = 0
            fpc = (s.population_size - n_h) / max(1, s.population_size - 1)
            sigma2 = s.expected_pass_rate * (1.0 - s.expected_pass_rate)
            var += (w_h * w_h) * fpc * (sigma2 / n_h)
        return var

    # Build proportional allocation of identical total sample size
    total_used = sum(alloc.values())
    prop_alloc: Dict[str, int] = {}
    rem_p = total_used
    for s in strata:
        n_h = max(1, min(s.population_size, int(math.floor(total_used * s.population_size / total_n))))
        prop_alloc[s.name] = n_h
        rem_p -= n_h
    if rem_p > 0:
        for s in sorted(strata, key=lambda x: x.population_size, reverse=True):
            while rem_p > 0 and prop_alloc[s.name] < s.population_size:
                prop_alloc[s.name] += 1
                rem_p -= 1
    elif rem_p < 0:
        for s in sorted(strata, key=lambda x: prop_alloc[x.name], reverse=True):
            while rem_p < 0 and prop_alloc[s.name] > 1:
                prop_alloc[s.name] -= 1
                rem_p += 1

    # SRS variance using pooled population variance (law of total variance)
    p_bar = sum((s.population_size / total_n) * s.expected_pass_rate for s in strata)
    srs_fpc = (total_n - total_used) / max(1, total_n - 1)
    srs_var = srs_fpc * (p_bar * (1.0 - p_bar)) / total_used

    ney_var = stratified_var(alloc)
    prop_var = stratified_var(prop_alloc)
    total_cost = sum(alloc[s.name] * s.review_cost_usd for s in strata)

    vr_srs = (1.0 - ney_var / srs_var) * 100.0 if srs_var > 0.0 else 0.0
    vr_prop = (1.0 - ney_var / prop_var) * 100.0 if prop_var > 0.0 else 0.0

    return AllocationPlan(
        allocations=alloc,
        total_samples=total_used,
        total_cost_usd=total_cost,
        neyman_variance=ney_var,
        proportional_variance=prop_var,
        srs_variance=srs_var,
        variance_reduction_vs_srs_pct=vr_srs,
        variance_reduction_vs_prop_pct=vr_prop,
    )


@dataclass(frozen=True)
class Framework6GateDecision:
    """Auditable Framework 6 acceptance gate decision record."""

    workload: str
    candidate_id: str
    baseline_id: str
    decision: str
    reasons: Tuple[str, ...]
    judge_youden_j: float
    debiased_candidate_rate: float
    non_inferiority_lower_bound: float
    margin_delta: float
    worst_slice_diff: float
    worst_slice_name: str
    critical_error_upper_bound: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_framework6_gate(
    workload: str,
    candidate_id: str,
    baseline_id: str,
    judge_youden_j: float,
    debiased_candidate_rate: float,
    ni_result: NonInferiorityResult,
    slice_diffs: Dict[str, float],
    max_slice_regression: float = 0.03,
    min_youden_j: float = 0.70,
    critical_errors_observed: Optional[int] = None,
    critical_items_reviewed: Optional[int] = None,
    max_critical_error_upper: Optional[float] = None,
) -> Framework6GateDecision:
    """Combine judge calibration, paired non-inferiority, slice guard, and safety bound."""
    reasons: List[str] = []
    worst_slice = min(slice_diffs.items(), key=lambda kv: kv[1]) if slice_diffs else ("none", 0.0)
    worst_name, worst_diff = worst_slice

    crit_upper: Optional[float] = None
    if critical_errors_observed is not None and critical_items_reviewed is not None:
        crit_upper = clopper_pearson_upper_bound(
            critical_errors_observed, critical_items_reviewed, alpha=0.05
        )

    if judge_youden_j < min_youden_j:
        reasons.append(f"calibration_invalid:J={judge_youden_j:.3f}<{min_youden_j:.2f}")
    if crit_upper is not None and max_critical_error_upper is not None:
        if crit_upper > max_critical_error_upper:
            reasons.append(
                f"critical_safety_bound_exceeded:{crit_upper:.4f}>{max_critical_error_upper:.4f}"
            )
    if worst_diff < -max_slice_regression:
        reasons.append(
            f"slice_regression:{worst_name}={worst_diff:+.4f}<-{max_slice_regression:.4f}"
        )
    if ni_result.decision == "REJECT_INFERIOR":
        reasons.append(
            f"non_inferiority_rejected:diff={ni_result.observed_diff:+.4f}<=-{ni_result.margin_delta:.4f}"
        )
    elif ni_result.decision == "HOLD_UNDERPOWERED":
        reasons.append(
            f"underpowered:lower_bound={ni_result.bootstrap_one_sided_lower:+.4f}<=-{ni_result.margin_delta:.4f}"
        )

    if not reasons:
        decision = "PROMOTE"
    elif any(r.startswith("calibration_invalid") for r in reasons):
        decision = "REJECT_CALIBRATION_INVALID"
    elif any(r.startswith("critical_safety") for r in reasons):
        decision = "REJECT_SAFETY_GATE"
    elif any(r.startswith("non_inferiority_rejected") for r in reasons):
        decision = "REJECT_INFERIOR"
    elif any(r.startswith("slice_regression") for r in reasons):
        decision = "REJECT_SLICE_REGRESSION"
    else:
        decision = "HOLD_UNDERPOWERED"

    return Framework6GateDecision(
        workload=workload,
        candidate_id=candidate_id,
        baseline_id=baseline_id,
        decision=decision,
        reasons=tuple(reasons),
        judge_youden_j=judge_youden_j,
        debiased_candidate_rate=debiased_candidate_rate,
        non_inferiority_lower_bound=min(
            ni_result.analytic_one_sided_lower, ni_result.bootstrap_one_sided_lower
        ),
        margin_delta=ni_result.margin_delta,
        worst_slice_diff=worst_diff,
        worst_slice_name=worst_name,
        critical_error_upper_bound=crit_upper,
    )
