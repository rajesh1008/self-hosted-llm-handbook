"""Label-free online quality monitoring, calibrated LLM-as-judge, and root-cause attribution.

Implements:
- Implicit behavioural signal monitoring with Wilson intervals and edit distance
- Stratified sampled LLM-as-judge with Rogan-Gladen bias correction, Neyman
  allocation, and canary-based judge-calibration drift detection
- 2x2 matched-slice counterfactual replay root-cause separator with Shapley
  attribution and component ablation
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return (lower, upper) Wilson score confidence interval for a proportion."""
    if total <= 0:
        raise ValueError("total must be > 0")
    if successes < 0 or successes > total:
        raise ValueError("successes must lie in [0, total]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == total else min(1.0, centre + half)
    return lo, hi


def normalised_token_edit_distance(source_tokens: Sequence[str], target_tokens: Sequence[str]) -> float:
    """Compute Levenshtein edit distance normalised by max(len(source), len(target))."""
    m = len(source_tokens)
    n = len(target_tokens)
    if m == 0 and n == 0:
        return 0.0
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        s_i = source_tokens[i - 1]
        for j in range(1, n + 1):
            cost = 0 if s_i == target_tokens[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[n] / max(m, n)


@dataclass(frozen=True)
class ImplicitSignalSnapshot:
    """Aggregated label-free production quality signals over a monitoring window."""

    window_label: str
    total_requests: int
    regeneration_rate: float
    regeneration_ci: tuple[float, float]
    mean_edit_distance: float
    abandonment_rate: float
    abandonment_ci: tuple[float, float]
    escalation_rate: float
    escalation_ci: tuple[float, float]
    schema_violation_rate: float
    schema_violation_ci: tuple[float, float]
    refusal_rate: float
    refusal_ci: tuple[float, float]


@dataclass(frozen=True)
class ImplicitSignalObservation:
    """Single production interaction's implicit behavioural signals."""

    regenerated: bool
    edit_distance: float
    abandoned: bool
    escalated: bool
    schema_violated: bool
    refusal_triggered: bool


def summarise_implicit_signals(
    window_label: str,
    observations: Sequence[ImplicitSignalObservation],
) -> ImplicitSignalSnapshot:
    """Compute rates, mean edit distance, and 95% Wilson CIs for a window."""
    n = len(observations)
    if n == 0:
        raise ValueError("observations must be non-empty")

    regen = sum(1 for o in observations if o.regenerated)
    aband = sum(1 for o in observations if o.abandoned)
    escal = sum(1 for o in observations if o.escalated)
    schema = sum(1 for o in observations if o.schema_violated)
    refus = sum(1 for o in observations if o.refusal_triggered)
    mean_ed = sum(o.edit_distance for o in observations) / n

    return ImplicitSignalSnapshot(
        window_label=window_label,
        total_requests=n,
        regeneration_rate=regen / n,
        regeneration_ci=wilson_interval(regen, n),
        mean_edit_distance=mean_ed,
        abandonment_rate=aband / n,
        abandonment_ci=wilson_interval(aband, n),
        escalation_rate=escal / n,
        escalation_ci=wilson_interval(escal, n),
        schema_violation_rate=schema / n,
        schema_violation_ci=wilson_interval(schema, n),
        refusal_rate=refus / n,
        refusal_ci=wilson_interval(refus, n),
    )


@dataclass(frozen=True)
class StratumJudgeStats:
    """Stratified LLM-as-judge sample for one traffic stratum."""

    stratum_name: str
    population_weight: float
    sample_size: int
    raw_passes: int
    judge_tpr: float  # q1 = P(judge=1 | human=1)
    judge_tnr: float  # q0 = P(judge=0 | human=0)
    canary_pos_n: int
    canary_neg_n: int


@dataclass(frozen=True)
class CalibratedJudgeEstimate:
    """Bias-corrected overall quality estimate from stratified LLM-as-judge."""

    raw_weighted_pass_rate: float
    corrected_pass_rate: float
    standard_error: float
    ci_95: tuple[float, float]
    stratum_corrected_rates: Mapping[str, float]


def rogan_gladen_correction(raw_rate: float, tpr: float, tnr: float) -> float:
    """Apply Rogan-Gladen prevalence correction for an imperfect binary judge.

    theta_hat = (p_raw + q0 - 1) / (q1 + q0 - 1), clipped to [0, 1].
    """
    youden_j = tpr + tnr - 1.0
    if youden_j <= 0.0:
        raise ValueError("Judge must beat random chance: tpr + tnr - 1 must be > 0")
    corrected = (raw_rate + tnr - 1.0) / youden_j
    return max(0.0, min(1.0, corrected))


def estimate_calibrated_judge_quality(
    strata: Sequence[StratumJudgeStats],
) -> CalibratedJudgeEstimate:
    """Compute stratified Rogan-Gladen bias-corrected pass rate and delta-method SE.

    Variance accounts for both production judge sampling error and finite
    calibration canary uncertainty on sensitivity (q1) and specificity (q0).
    """
    if not strata:
        raise ValueError("strata must be non-empty")
    weight_sum = sum(s.population_weight for s in strata)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"population weights must sum to 1.0 (got {weight_sum:.6f})")

    raw_total = 0.0
    corr_total = 0.0
    var_total = 0.0
    per_stratum: dict[str, float] = {}

    for s in strata:
        if s.sample_size <= 0 or s.canary_pos_n <= 0 or s.canary_neg_n <= 0:
            raise ValueError(f"sample and canary sizes must be positive in stratum {s.stratum_name}")
        p_raw = s.raw_passes / s.sample_size
        j = s.judge_tpr + s.judge_tnr - 1.0
        if j <= 0.0:
            raise ValueError(f"uninformative judge in stratum {s.stratum_name}")
        theta_h = rogan_gladen_correction(p_raw, s.judge_tpr, s.judge_tnr)
        raw_total += s.population_weight * p_raw
        corr_total += s.population_weight * theta_h
        per_stratum[s.stratum_name] = theta_h

        # Delta-method variance of Rogan-Gladen estimator per stratum:
        # Var(theta_hat) = [Var(p_raw) + theta^2 Var(q1) + (1-theta)^2 Var(q0)] / J^2
        var_p = p_raw * (1.0 - p_raw) / s.sample_size
        var_q1 = s.judge_tpr * (1.0 - s.judge_tpr) / s.canary_pos_n
        var_q0 = s.judge_tnr * (1.0 - s.judge_tnr) / s.canary_neg_n
        var_theta_h = (var_p + (theta_h ** 2) * var_q1 + ((1.0 - theta_h) ** 2) * var_q0) / (j * j)
        var_total += (s.population_weight ** 2) * var_theta_h

    se = math.sqrt(max(0.0, var_total))
    z = 1.959963984540054
    ci = (max(0.0, corr_total - z * se), min(1.0, corr_total + z * se))

    return CalibratedJudgeEstimate(
        raw_weighted_pass_rate=raw_total,
        corrected_pass_rate=corr_total,
        standard_error=se,
        ci_95=ci,
        stratum_corrected_rates=per_stratum,
    )


def neyman_stratum_allocation(
    total_budget: int,
    stratum_weights: Mapping[str, float],
    stratum_stds: Mapping[str, float],
    min_per_stratum: int = 10,
) -> dict[str, int]:
    """Allocate a fixed judge sample budget across strata via Neyman allocation."""
    if total_budget < min_per_stratum * len(stratum_weights):
        raise ValueError("total_budget too small to satisfy min_per_stratum")
    keys = list(stratum_weights.keys())
    scores = {k: stratum_weights[k] * max(stratum_stds[k], 1e-4) for k in keys}
    denom = sum(scores.values())
    remaining = total_budget - min_per_stratum * len(keys)
    alloc = {k: min_per_stratum for k in keys}
    raw_extra = {k: remaining * (scores[k] / denom) for k in keys}
    for k in keys:
        alloc[k] += int(math.floor(raw_extra[k]))
    leftover = total_budget - sum(alloc.values())
    by_frac = sorted(keys, key=lambda k: raw_extra[k] - math.floor(raw_extra[k]), reverse=True)
    for k in by_frac[:leftover]:
        alloc[k] += 1
    return alloc


@dataclass(frozen=True)
class JudgeDriftCheckResult:
    """Result of checking judge calibration stability on pinned human canaries."""

    baseline_tpr: float
    current_tpr: float
    baseline_tnr: float
    current_tnr: float
    tpr_z_score: float
    tnr_z_score: float
    drift_detected: bool
    diagnosis: str


def check_judge_calibration_drift(
    baseline_tpr: float,
    baseline_tnr: float,
    current_tp: int,
    current_pos_total: int,
    current_tn: int,
    current_neg_total: int,
    z_threshold: float = 2.576,
) -> JudgeDriftCheckResult:
    """Detect silent drift in an LLM-as-judge using a pinned human-labelled canary set."""
    if current_pos_total <= 0 or current_neg_total <= 0:
        raise ValueError("canary positive and negative totals must be > 0")
    cur_tpr = current_tp / current_pos_total
    cur_tnr = current_tn / current_neg_total
    se_tpr = math.sqrt(max(1e-9, baseline_tpr * (1.0 - baseline_tpr) / current_pos_total))
    se_tnr = math.sqrt(max(1e-9, baseline_tnr * (1.0 - baseline_tnr) / current_neg_total))
    z_tpr = (cur_tpr - baseline_tpr) / se_tpr
    z_tnr = (cur_tnr - baseline_tnr) / se_tnr
    drifted = abs(z_tpr) > z_threshold or abs(z_tnr) > z_threshold

    if not drifted:
        diag = "JUDGE_CALIBRATED"
    elif z_tpr < -z_threshold and z_tnr > z_threshold:
        diag = "JUDGE_BECAME_STRICTER_HARSH_BIAS"
    elif z_tpr > z_threshold and z_tnr < -z_threshold:
        diag = "JUDGE_BECAME_LENIENT_INFLATED_PASS"
    elif z_tnr < -z_threshold:
        diag = "JUDGE_SPECIFICITY_COLLAPSE"
    else:
        diag = "JUDGE_SENSITIVITY_DRIFT"

    return JudgeDriftCheckResult(
        baseline_tpr=baseline_tpr,
        current_tpr=cur_tpr,
        baseline_tnr=baseline_tnr,
        current_tnr=cur_tnr,
        tpr_z_score=z_tpr,
        tnr_z_score=z_tnr,
        drift_detected=drifted,
        diagnosis=diag,
    )


@dataclass(frozen=True)
class CounterfactualMatrix:
    """2x2 matched-slice counterfactual replay quality matrix.

    Cells record pass/quality rates (in [0, 1]) and sample sizes:
      q_s0_d0: baseline stack S0 on baseline traffic slice D0
      q_s1_d0: current stack  S1 on baseline traffic slice D0 (counterfactual replay)
      q_s0_d1: baseline stack S0 on current traffic slice  D1 (counterfactual replay)
      q_s1_d1: current stack  S1 on current traffic slice  D1 (live production)
    """

    q_s0_d0: float
    q_s1_d0: float
    q_s0_d1: float
    q_s1_d1: float
    n_d0: int
    n_d1: int


@dataclass(frozen=True)
class RootCauseAttribution:
    """Shapley decomposition separating data drift from serving-stack regression."""

    total_delta: float
    system_regression_effect: float
    data_drift_effect: float
    interaction_effect: float
    system_share_pct: float
    data_share_pct: float
    se_system_effect: float
    se_data_effect: float
    verdict: str  # SYSTEM_REGRESSION | DATA_DRIFT | MIXED_WITH_INTERACTION | NO_SIGNIFICANT_CHANGE
    recommended_action: str


def separate_drift_from_regression(
    matrix: CounterfactualMatrix,
    min_actionable_drop: float = 0.02,
) -> RootCauseAttribution:
    """Decompose an observed quality change using 2x2 matched-slice counterfactual replay.

    Exact Shapley identity:
      delta_total = Q(S1, D1) - Q(S0, D0)
      delta_sys   = 0.5 * [(Q(S1, D0) - Q(S0, D0)) + (Q(S1, D1) - Q(S0, D1))]
      delta_data  = 0.5 * [(Q(S0, D1) - Q(S0, D0)) + (Q(S1, D1) - Q(S1, D0))]
      delta_sys + delta_data == delta_total
      interaction = (Q(S1, D1) - Q(S1, D0)) - (Q(S0, D1) - Q(S0, D0))
    """
    if matrix.n_d0 <= 0 or matrix.n_d1 <= 0:
        raise ValueError("slice sample sizes n_d0 and n_d1 must be > 0")

    q00 = matrix.q_s0_d0
    q10 = matrix.q_s1_d0
    q01 = matrix.q_s0_d1
    q11 = matrix.q_s1_d1

    delta_total = q11 - q00
    delta_sys = 0.5 * ((q10 - q00) + (q11 - q01))
    delta_data = 0.5 * ((q01 - q00) + (q11 - q10))
    interaction = (q11 - q10) - (q01 - q00)

    # Conservative independent-cell SE bounds for the two Shapley components
    var_00 = q00 * (1.0 - q00) / matrix.n_d0
    var_10 = q10 * (1.0 - q10) / matrix.n_d0
    var_01 = q01 * (1.0 - q01) / matrix.n_d1
    var_11 = q11 * (1.0 - q11) / matrix.n_d1
    se_sys = 0.5 * math.sqrt(var_00 + var_10 + var_01 + var_11)
    se_data = se_sys

    abs_sum = abs(delta_sys) + abs(delta_data)
    if abs_sum < 1e-12:
        sys_share = 0.0
        data_share = 0.0
    else:
        sys_share = 100.0 * abs(delta_sys) / abs_sum
        data_share = 100.0 * abs(delta_data) / abs_sum

    if abs(delta_total) < min_actionable_drop and abs(delta_sys) < min_actionable_drop and abs(delta_data) < min_actionable_drop:
        verdict = "NO_SIGNIFICANT_CHANGE"
        action = "Continue passive monitoring; no rollback or retraining required."
    elif abs(interaction) >= 0.03 and abs(delta_sys) >= min_actionable_drop and abs(delta_data) >= min_actionable_drop:
        verdict = "MIXED_WITH_INTERACTION"
        action = (
            "Rollback candidate stack on affected traffic strata immediately, then "
            "expand the golden set with drifted slice records before re-qualifying."
        )
    elif abs(delta_sys) >= 0.70 * abs_sum and delta_sys < 0.0:
        verdict = "SYSTEM_REGRESSION"
        action = (
            "Roll back to pinned baseline stack S0 and run single-layer ablation "
            "across weights SHA-256, quantisation recipe, RAG index, and engine version."
        )
    elif abs(delta_data) >= 0.70 * abs_sum and delta_data < 0.0:
        verdict = "DATA_DRIFT"
        action = (
            "Do NOT roll back stack S1 (S0 fails similarly on D1); inspect upstream "
            "traffic shift, update prompt/retrieval coverage, and refresh golden set."
        )
    else:
        verdict = "MIXED_WITH_INTERACTION"
        action = (
            "Both stack changes and traffic shift contributed; isolate the stack "
            "change via ablation while adding drifted inputs to the evaluation suite."
        )

    return RootCauseAttribution(
        total_delta=delta_total,
        system_regression_effect=delta_sys,
        data_drift_effect=delta_data,
        interaction_effect=interaction,
        system_share_pct=sys_share,
        data_share_pct=data_share,
        se_system_effect=se_sys,
        se_data_effect=se_data,
        verdict=verdict,
        recommended_action=action,
    )


@dataclass(frozen=True)
class AblationLayerResult:
    """Single-factor replay ablation pinpointing which stack hash caused a regression."""

    layer_name: str
    baseline_value: str
    candidate_value: str
    quality_when_toggled: float
    delta_from_baseline: float
    is_primary_culprit: bool


def ablate_stack_layers(
    baseline_quality: float,
    layer_toggles: Sequence[tuple[str, str, str, float]],
    culprit_threshold: float = -0.02,
) -> tuple[AblationLayerResult, ...]:
    """Identify which individual serving-stack layer caused a confirmed regression.

    layer_toggles entries are (layer_name, baseline_hash, candidate_hash, replayed_quality).
    """
    if not layer_toggles:
        raise ValueError("layer_toggles must be non-empty")
    deltas = [q - baseline_quality for _, _, _, q in layer_toggles]
    worst_delta = min(deltas)
    results: list[AblationLayerResult] = []
    for (name, base_val, cand_val, q), d in zip(layer_toggles, deltas):
        is_culprit = d <= culprit_threshold and abs(d - worst_delta) < 1e-9
        results.append(
            AblationLayerResult(
                layer_name=name,
                baseline_value=base_val,
                candidate_value=cand_val,
                quality_when_toggled=q,
                delta_from_baseline=d,
                is_primary_culprit=is_culprit,
            )
        )
    return tuple(results)
