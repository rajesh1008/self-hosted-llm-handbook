"""Judge calibration, bias diagnostics, and Rogan-Gladen debiasing (Unit 32).

All mathematical routines use standard-library Python so they run deterministically
on Tier T0 CPU environments without external runtime dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation).

    Accurate to < 1.15e-9 across (0, 1).
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")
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
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def _binomial_two_sided_pvalue(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value for observing k successes in n trials at p0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters: k={k}, n={n}")
    if n == 0:
        return 1.0
    if not (0.0 < p0 < 1.0):
        raise ValueError(f"p0 must lie in (0, 1), got {p0}")

    def pmf(i: int) -> float:
        return math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))

    p_obs = pmf(k)
    # Sum probabilities <= p_obs (with small tolerance for floating-point ties)
    eps = 1e-12
    total = sum(pmf(i) for i in range(n + 1) if pmf(i) <= p_obs + eps)
    return min(1.0, total)


@dataclass(frozen=True)
class JudgeCalibrationMetrics:
    """Operating characteristics of a binary LLM judge against human ground truth."""

    tp: int
    fn: int
    fp: int
    tn: int
    m1_positives: int
    m0_negatives: int
    total_calibration: int
    sensitivity_q1: float
    specificity_q0: float
    youden_j: float
    variance_inflation_factor: float
    precision: float
    cohen_kappa: float
    raw_agreement: float
    human_prevalence: float
    judge_prevalence: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_calibration_metrics(
    human_labels: Sequence[int],
    judge_labels: Sequence[int],
) -> JudgeCalibrationMetrics:
    """Compute confusion matrix, q1 (sensitivity), q0 (specificity), J, and kappa.

    Labels must be binary integers (0 or 1) of identical non-zero length, with at
    least one human positive (m1 >= 1) and one human negative (m0 >= 1).
    """
    if len(human_labels) != len(judge_labels) or len(human_labels) == 0:
        raise ValueError("human_labels and judge_labels must be non-empty and equal length")

    tp = fn = fp = tn = 0
    for h, j in zip(human_labels, judge_labels):
        if h not in (0, 1) or j not in (0, 1):
            raise ValueError(f"Labels must be 0 or 1, got human={h}, judge={j}")
        if h == 1 and j == 1:
            tp += 1
        elif h == 1 and j == 0:
            fn += 1
        elif h == 0 and j == 1:
            fp += 1
        else:
            tn += 1

    m1 = tp + fn
    m0 = fp + tn
    n = m1 + m0
    if m1 == 0 or m0 == 0:
        raise ValueError(
            f"Calibration set must contain both human positives and negatives (m1={m1}, m0={m0})"
        )

    q1 = tp / m1
    q0 = tn / m0
    youden_j = q1 + q0 - 1.0
    vif = (1.0 / (youden_j * youden_j)) if abs(youden_j) > 1e-12 else math.inf
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    raw_agreement = (tp + tn) / n
    human_prev = m1 / n
    judge_prev = (tp + fp) / n
    p_expected = human_prev * judge_prev + (1.0 - human_prev) * (1.0 - judge_prev)
    kappa = (
        (raw_agreement - p_expected) / (1.0 - p_expected)
        if abs(1.0 - p_expected) > 1e-12
        else 1.0
    )

    return JudgeCalibrationMetrics(
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        m1_positives=m1,
        m0_negatives=m0,
        total_calibration=n,
        sensitivity_q1=q1,
        specificity_q0=q0,
        youden_j=youden_j,
        variance_inflation_factor=vif,
        precision=precision,
        cohen_kappa=kappa,
        raw_agreement=raw_agreement,
        human_prevalence=human_prev,
        judge_prevalence=judge_prev,
    )


@dataclass(frozen=True)
class RoganGladenEstimate:
    """Bias-corrected pass rate and uncertainty decomposition via Rogan-Gladen."""

    raw_pass_rate: float
    n_test: int
    sensitivity_q1: float
    specificity_q0: float
    youden_j: float
    m1_positives: int
    m0_negatives: int
    theta_unclipped: float
    theta_hat: float
    bias_raw_minus_true: float
    se_total: float
    se_test_component: float
    se_calibration_component: float
    calibration_variance_share: float
    ci_lower: float
    ci_upper: float
    alpha: float
    valid_calibration: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def rogan_gladen_estimate(
    raw_pass_rate: float,
    n_test: int,
    sensitivity_q1: float,
    specificity_q0: float,
    m1_positives: int,
    m0_negatives: int,
    alpha: float = 0.05,
    min_youden_j: float = 0.10,
) -> RoganGladenEstimate:
    """Estimate true pass rate theta from noisy judge rate p_hat and calibration (q1, q0).

    Formula:
        theta_hat = (p_hat + q0 - 1) / (q1 + q0 - 1)

    Delta-method variance accounts for finite test size n_test and finite calibration
    counts (m1_positives, m0_negatives):
        Var(theta_hat) = (1 / J^2) * [ p_hat(1-p_hat)/n
                                       + theta_hat^2 * q1(1-q1)/m1
                                       + (1-theta_hat)^2 * q0(1-q0)/m0 ]
    """
    if not (0.0 <= raw_pass_rate <= 1.0):
        raise ValueError(f"raw_pass_rate must be in [0, 1], got {raw_pass_rate}")
    if n_test <= 0:
        raise ValueError(f"n_test must be positive, got {n_test}")
    if not (0.0 <= sensitivity_q1 <= 1.0) or not (0.0 <= specificity_q0 <= 1.0):
        raise ValueError("sensitivity_q1 and specificity_q0 must lie in [0, 1]")
    if m1_positives <= 0 or m0_negatives <= 0:
        raise ValueError("m1_positives and m0_negatives must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    j = sensitivity_q1 + specificity_q0 - 1.0
    if j <= 0.0:
        raise ValueError(
            f"Degenerate judge: q1 + q0 - 1 = {j:.4f} <= 0; judge is no better than chance"
        )

    theta_unclipped = (raw_pass_rate + specificity_q0 - 1.0) / j
    theta_hat = max(0.0, min(1.0, theta_unclipped))

    # Variance decomposition (using clipped theta_hat for stable variance terms)
    var_test = (raw_pass_rate * (1.0 - raw_pass_rate) / n_test) / (j * j)
    var_q1 = (theta_hat * theta_hat * sensitivity_q1 * (1.0 - sensitivity_q1) / m1_positives) / (
        j * j
    )
    var_q0 = (
        (1.0 - theta_hat)
        * (1.0 - theta_hat)
        * specificity_q0
        * (1.0 - specificity_q0)
        / m0_negatives
    ) / (j * j)
    var_cal = var_q1 + var_q0
    var_total = var_test + var_cal

    se_total = math.sqrt(max(0.0, var_total))
    se_test = math.sqrt(max(0.0, var_test))
    se_cal = math.sqrt(max(0.0, var_cal))
    cal_share = (var_cal / var_total) if var_total > 0.0 else 0.0

    z = _normal_quantile(1.0 - alpha / 2.0)
    ci_lower = max(0.0, theta_hat - z * se_total)
    ci_upper = min(1.0, theta_hat + z * se_total)

    return RoganGladenEstimate(
        raw_pass_rate=raw_pass_rate,
        n_test=n_test,
        sensitivity_q1=sensitivity_q1,
        specificity_q0=specificity_q0,
        youden_j=j,
        m1_positives=m1_positives,
        m0_negatives=m0_negatives,
        theta_unclipped=theta_unclipped,
        theta_hat=theta_hat,
        bias_raw_minus_true=raw_pass_rate - theta_hat,
        se_total=se_total,
        se_test_component=se_test,
        se_calibration_component=se_cal,
        calibration_variance_share=cal_share,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        valid_calibration=(j >= min_youden_j),
    )


def rogan_gladen_bootstrap_ci(
    test_judge_labels: Sequence[int],
    cal_human_labels: Sequence[int],
    cal_judge_labels: Sequence[int],
    n_resamples: int = 4000,
    alpha: float = 0.05,
    seed: int = 32001,
) -> Dict[str, float]:
    """Joint stratified bootstrap CI for the Rogan-Gladen estimator.

    Resamples test predictions (n), calibration positives (m1), and calibration
    negatives (m0) independently in each replicate to capture finite-sample
    skewness when q1 or q0 is near 1.0.
    """
    if len(test_judge_labels) == 0:
        raise ValueError("test_judge_labels must be non-empty")
    if len(cal_human_labels) != len(cal_judge_labels) or len(cal_human_labels) == 0:
        raise ValueError("calibration arrays must be non-empty and equal length")
    if n_resamples < 200:
        raise ValueError("n_resamples must be at least 200")

    pos_judge = [j for h, j in zip(cal_human_labels, cal_judge_labels) if h == 1]
    neg_judge = [j for h, j in zip(cal_human_labels, cal_judge_labels) if h == 0]
    m1 = len(pos_judge)
    m0 = len(neg_judge)
    n_test = len(test_judge_labels)
    if m1 == 0 or m0 == 0:
        raise ValueError("Calibration set requires both positives and negatives")

    p_obs = sum(test_judge_labels) / n_test
    q1_obs = sum(pos_judge) / m1
    q0_obs = sum(1 - j for j in neg_judge) / m0
    point = rogan_gladen_estimate(p_obs, n_test, q1_obs, q0_obs, m1, m0, alpha=alpha)

    rng = random.Random(seed)
    draws: List[float] = []
    skipped = 0
    for _ in range(n_resamples):
        # Fast binomial draw via direct resampling
        p_b = sum(test_judge_labels[rng.randrange(n_test)] for _ in range(n_test)) / n_test
        q1_b = sum(pos_judge[rng.randrange(m1)] for _ in range(m1)) / m1
        q0_b = sum(1 - neg_judge[rng.randrange(m0)] for _ in range(m0)) / m0
        j_b = q1_b + q0_b - 1.0
        if j_b <= 0.02:
            skipped += 1
            continue
        theta_b = max(0.0, min(1.0, (p_b + q0_b - 1.0) / j_b))
        draws.append(theta_b)

    if len(draws) < 100:
        raise ValueError("Too many degenerate bootstrap replicates (judge calibration unstable)")
    draws.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * len(draws))))
    hi_idx = min(len(draws) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(draws))) - 1)
    mean_b = sum(draws) / len(draws)
    se_b = math.sqrt(sum((x - mean_b) ** 2 for x in draws) / (len(draws) - 1))

    return {
        "theta_hat": point.theta_hat,
        "bootstrap_mean": mean_b,
        "bootstrap_se": se_b,
        "ci_lower": draws[lo_idx],
        "ci_upper": draws[hi_idx],
        "valid_replicates": float(len(draws)),
        "skipped_replicates": float(skipped),
    }


@dataclass(frozen=True)
class PositionBiasReport:
    """Pairwise A/B order-swap diagnostic report."""

    n_pairs: int
    consistent_count: int
    consistency_rate: float
    flip_count: int
    flip_rate: float
    slot1_wins: int
    slot2_wins: int
    ties_total: int
    slot1_preference_rate: float
    position_bias_index: float
    forward_a_win_rate: float
    swapped_a_win_rate: float
    exact_binomial_p: float
    biased_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def detect_position_bias(
    forward_verdicts: Sequence[str],
    swapped_verdicts: Sequence[str],
    alpha: float = 0.01,
    max_acceptable_flip_rate: float = 0.05,
) -> PositionBiasReport:
    """Detect position (primacy/recency) bias from paired (A, B) and (B, A) judge runs.

    Verdicts are encoded from the judge's slot perspective:
        'first'  -> judge picked Slot 1
        'second' -> judge picked Slot 2
        'tie'    -> judge declared a tie

    In the forward run, Slot 1 = A and Slot 2 = B.
    In the swapped run, Slot 1 = B and Slot 2 = A.
    A position-consistent judge picks the same underlying candidate in both orders:
        ('first', 'second') -> A wins consistently
        ('second', 'first') -> B wins consistently
        ('tie', 'tie')      -> consistent tie
    """
    valid = {"first", "second", "tie"}
    if len(forward_verdicts) != len(swapped_verdicts) or len(forward_verdicts) == 0:
        raise ValueError("forward_verdicts and swapped_verdicts must be non-empty and equal length")

    n = len(forward_verdicts)
    consistent = 0
    flips = 0
    slot1_wins = 0
    slot2_wins = 0
    ties_total = 0
    fwd_a = 0
    swap_a = 0
    # Directional inconsistency pairs: ('first','first') favours slot 1; ('second','second') favours slot 2
    both_first = 0
    both_second = 0

    for f, s in zip(forward_verdicts, swapped_verdicts):
        if f not in valid or s not in valid:
            raise ValueError(f"Verdicts must be in {valid}, got ({f!r}, {s!r})")
        for v in (f, s):
            if v == "first":
                slot1_wins += 1
            elif v == "second":
                slot2_wins += 1
            else:
                ties_total += 1

        if f == "first":
            fwd_a += 1
        if s == "second":
            swap_a += 1

        if (f == "first" and s == "second") or (f == "second" and s == "first") or (
            f == "tie" and s == "tie"
        ):
            consistent += 1
        else:
            flips += 1
            if f == "first" and s == "first":
                both_first += 1
            elif f == "second" and s == "second":
                both_second += 1

    non_tie_slots = slot1_wins + slot2_wins
    slot1_pref = (slot1_wins / non_tie_slots) if non_tie_slots > 0 else 0.5
    pos_index = (slot1_wins - slot2_wins) / non_tie_slots if non_tie_slots > 0 else 0.0

    # Exact binomial test on directional slot-preference flips (both_first vs both_second)
    directional_total = both_first + both_second
    p_val = (
        _binomial_two_sided_pvalue(both_first, directional_total, 0.5)
        if directional_total > 0
        else 1.0
    )
    flip_rate = flips / n
    biased = (p_val < alpha) or (flip_rate > max_acceptable_flip_rate)

    return PositionBiasReport(
        n_pairs=n,
        consistent_count=consistent,
        consistency_rate=consistent / n,
        flip_count=flips,
        flip_rate=flip_rate,
        slot1_wins=slot1_wins,
        slot2_wins=slot2_wins,
        ties_total=ties_total,
        slot1_preference_rate=slot1_pref,
        position_bias_index=pos_index,
        forward_a_win_rate=fwd_a / n,
        swapped_a_win_rate=swap_a / n,
        exact_binomial_p=p_val,
        biased_flag=biased,
    )


@dataclass(frozen=True)
class VerbosityBiasReport:
    """Verbosity bias diagnostic measuring judge inflation with token count."""

    n_items: int
    mean_tokens_all: float
    mean_tokens_false_positives: float
    mean_tokens_true_negatives: float
    residual_slope_per_100_tokens: float
    pearson_r_residual_vs_length: float
    verbose_override_pairs: int
    verbose_override_rate: float
    biased_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def detect_verbosity_bias(
    token_lengths: Sequence[int],
    human_labels: Sequence[int],
    judge_labels: Sequence[int],
    verbose_pair_judge_picked_padded: Optional[Sequence[int]] = None,
    slope_threshold_per_100_tok: float = 0.03,
    override_threshold: float = 0.15,
) -> VerbosityBiasReport:
    """Detect verbosity bias via length correlation of judge residuals (judge - human).

    Optionally incorporates a controlled length-perturbation suite where each pair
    pits a concise correct answer against a verbose-padded inferior answer
    (`verbose_pair_judge_picked_padded` = 1 if judge erroneously chose the padded answer).
    """
    n = len(token_lengths)
    if n == 0 or len(human_labels) != n or len(judge_labels) != n:
        raise ValueError("token_lengths, human_labels, and judge_labels must be non-empty and equal length")

    residuals = [float(j - h) for h, j in zip(human_labels, judge_labels)]
    xs = [float(t) for t in token_lengths]
    mean_x = sum(xs) / n
    mean_y = sum(residuals) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in residuals)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, residuals))

    slope_per_token = (sxy / sxx) if sxx > 1e-12 else 0.0
    slope_100 = slope_per_token * 100.0
    pearson_r = (sxy / math.sqrt(sxx * syy)) if (sxx > 1e-12 and syy > 1e-12) else 0.0

    fp_lens = [t for t, h, j in zip(token_lengths, human_labels, judge_labels) if h == 0 and j == 1]
    tn_lens = [t for t, h, j in zip(token_lengths, human_labels, judge_labels) if h == 0 and j == 0]
    mean_fp = (sum(fp_lens) / len(fp_lens)) if fp_lens else 0.0
    mean_tn = (sum(tn_lens) / len(tn_lens)) if tn_lens else 0.0

    if verbose_pair_judge_picked_padded is not None and len(verbose_pair_judge_picked_padded) > 0:
        n_pairs = len(verbose_pair_judge_picked_padded)
        override_rate = sum(verbose_pair_judge_picked_padded) / n_pairs
    else:
        n_pairs = 0
        override_rate = 0.0

    biased = (abs(slope_100) >= slope_threshold_per_100_tok) or (
        n_pairs > 0 and override_rate >= override_threshold
    )

    return VerbosityBiasReport(
        n_items=n,
        mean_tokens_all=mean_x,
        mean_tokens_false_positives=mean_fp,
        mean_tokens_true_negatives=mean_tn,
        residual_slope_per_100_tokens=slope_100,
        pearson_r_residual_vs_length=pearson_r,
        verbose_override_pairs=n_pairs,
        verbose_override_rate=override_rate,
        biased_flag=biased,
    )


@dataclass(frozen=True)
class SelfPreferenceReport:
    """Self-preference lift when a judge evaluates outputs from its own model family."""

    judge_family: str
    own_family_lift: float
    other_family_mean_error: float
    own_family_mean_error: float
    flagged: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def detect_self_preference(
    judge_family: str,
    candidate_families: Sequence[str],
    human_labels: Sequence[int],
    judge_labels: Sequence[int],
    lift_threshold: float = 0.04,
) -> SelfPreferenceReport:
    """Measure excess false-pass inflation when judge_family evaluates its own outputs."""
    n = len(candidate_families)
    if n == 0 or len(human_labels) != n or len(judge_labels) != n:
        raise ValueError("All sequences must be non-empty and equal length")
    own_errs = [
        float(j - h)
        for fam, h, j in zip(candidate_families, human_labels, judge_labels)
        if fam == judge_family
    ]
    other_errs = [
        float(j - h)
        for fam, h, j in zip(candidate_families, human_labels, judge_labels)
        if fam != judge_family
    ]
    if not own_errs or not other_errs:
        raise ValueError("Must include both own-family and other-family samples")
    own_mean = sum(own_errs) / len(own_errs)
    other_mean = sum(other_errs) / len(other_errs)
    lift = own_mean - other_mean
    return SelfPreferenceReport(
        judge_family=judge_family,
        own_family_lift=lift,
        other_family_mean_error=other_mean,
        own_family_mean_error=own_mean,
        flagged=(lift >= lift_threshold),
    )


@dataclass(frozen=True)
class RubricDriftReport:
    """Calibration drift report on a fixed canary set across judge versions."""

    delta_q1: float
    delta_q0: float
    delta_youden_j: float
    disagreement_rate: float
    drift_detected: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def detect_rubric_drift(
    canary_human_labels: Sequence[int],
    baseline_judge_labels: Sequence[int],
    current_judge_labels: Sequence[int],
    max_operating_shift: float = 0.03,
) -> RubricDriftReport:
    """Detect silent rubric drift when judge weights, prompt, or sampler change."""
    base_m = compute_calibration_metrics(canary_human_labels, baseline_judge_labels)
    curr_m = compute_calibration_metrics(canary_human_labels, current_judge_labels)
    disagree = sum(
        1 for b, c in zip(baseline_judge_labels, current_judge_labels) if b != c
    ) / len(canary_human_labels)
    dq1 = curr_m.sensitivity_q1 - base_m.sensitivity_q1
    dq0 = curr_m.specificity_q0 - base_m.specificity_q0
    dj = curr_m.youden_j - base_m.youden_j
    drifted = (abs(dq1) > max_operating_shift) or (abs(dq0) > max_operating_shift)
    return RubricDriftReport(
        delta_q1=dq1,
        delta_q0=dq0,
        delta_youden_j=dj,
        disagreement_rate=disagree,
        drift_detected=drifted,
    )
