"""Five quantitative escalation signals, calibration, and optimal tau* solver (Unit 66).

Evaluates five concrete escalation signals on synthetic evaluation corpora:
  1. Deterministic verifier failure (schema, regex/GSTIN checksum, arithmetic)
  2. Token log-probability entropy & top-1/top-2 sequence margin (with temperature calibration)
  3. Lightweight calibrated post-hoc reward / verifier model
  4. Self-consistency / multi-sample agreement (M draws at T > 0)
  5. Explicit model abstention token

Derives and verifies the Bayes-optimal deferral threshold:
    tau* = a_2 - c_2 / L_err
and sweeps Pareto frontiers of blended cost vs blended accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar


@dataclass(frozen=True)
class SyntheticCorpus:
    """Deterministic synthetic evaluation dataset for comparing escalation signals."""

    name: str
    n_samples: int
    # Ground truth whether Tier 1 and Tier 2 outputs are correct
    t1_correct: np.ndarray  # bool, shape (N,)
    t2_correct: np.ndarray  # bool, shape (N,)
    # Signal 1: deterministic verifier (True = failed deterministic check)
    verifier_failed: np.ndarray  # bool, shape (N,)
    # Signal 2: raw uncalibrated decision-token logit margin & entropy (bits)
    raw_margin_logit: np.ndarray  # float, shape (N,)
    token_entropy_bits: np.ndarray  # float, shape (N,)
    # Signal 3: lightweight calibrated post-hoc reward/verifier score in [0, 1]
    reward_score: np.ndarray  # float, shape (N,)
    # Signal 4: self-consistency modal agreement across M=5 samples in [0.2, 1.0]
    self_consistency_agreement: np.ndarray  # float, shape (N,)
    # Signal 5: explicit model abstention flag
    model_abstained: np.ndarray  # bool, shape (N,)


@dataclass(frozen=True)
class SignalMetrics:
    """Quantitative performance of an escalation signal at a chosen operating point."""

    signal_name: str
    escalation_rate: float
    error_catch_recall: float  # P(escalate | t1_wrong)
    error_catch_precision: float  # P(t1_wrong | escalate)
    false_escalation_rate: float  # P(escalate | t1_correct)
    blended_accuracy: float
    blended_cost_usd: float
    verifier_overhead_usd: float
    expected_total_economic_cost_usd: float
    auroc_error_detection: float | None = None


@dataclass(frozen=True)
class OptimalThresholdResult:
    """Analytical and empirical optimal confidence deferral threshold tau*."""

    analytical_tau_star: float
    empirical_tau_star: float
    analytical_total_loss_usd: float
    empirical_total_loss_usd: float
    escalation_rate_at_tau: float
    blended_accuracy_at_tau: float
    blended_cost_at_tau_usd: float


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0
    out = np.empty_like(arr)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return float(out) if np.ndim(x) == 0 else out


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if probs.shape != labels.shape or probs.size == 0:
        raise ValueError("probs and labels must have matching non-empty shape.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = probs.size
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(labels[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Fit post-hoc temperature T > 0 to minimise binary cross-entropy (NLL).

    Returns (optimal_T, ece_before, ece_after).
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    ece_before = expected_calibration_error(sigmoid(logits), labels)

    def nll(temp: float) -> float:
        p = np.clip(sigmoid(logits / temp), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
    t_opt = float(res.x)
    ece_after = expected_calibration_error(sigmoid(logits / t_opt), labels)
    return t_opt, ece_before, ece_after


def compute_auroc(scores: np.ndarray, binary_targets: np.ndarray) -> float:
    """Compute exact AUROC via Mann-Whitney U rank statistic (higher score -> target=1)."""
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(binary_targets, dtype=bool)
    n_pos = int(targets.sum())
    n_neg = int((~targets).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_targets = targets[order]

    # Average ranks for ties
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    n = scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed average rank
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[sorted_targets].sum())
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def token_entropy_bits(probs: Sequence[float]) -> float:
    """Shannon entropy H = -sum_v p_v log2(p_v) in bits for a token distribution."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0 or np.any(arr < 0):
        raise ValueError("Probabilities must be non-empty and non-negative.")
    total = float(arr.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(f"Probabilities must sum to 1.0 (got {total:.6f}).")
    nz = arr[arr > 0.0]
    return float(-np.sum(nz * np.log2(nz)))


def generate_synthetic_corpus(
    name: str,
    n_samples: int = 4000,
    *,
    base_t1_accuracy: float = 0.875,
    base_t2_accuracy: float = 0.985,
    verifier_catch_fraction_of_errors: float = 0.58,
    seed: int = 20261128,
) -> SyntheticCorpus:
    """Generate a reproducible synthetic evaluation dataset with realistic signal correlations.

    Models latent item difficulty z ~ Normal(0, 1):
      - Easy items (low z): high Tier 1 accuracy, high logit margin, high reward score
      - Hard items (high z): lower Tier 1 accuracy, lower margin, higher entropy
      - Deterministic verifier catches a fraction of *actual* Tier 1 errors with
        ZERO false positives (precision == 1.0 for detecting invalidity)
      - Raw softmax logits are systematically overconfident (temperature ~2.6x too sharp),
        matching RLHF/post-trained model behaviour documented in the literature.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n_samples)

    # Calibrate intercept so mean(p_t1) matches base_t1_accuracy closely
    slope_t1 = -1.65
    # Solve intercept approximately by binary search
    lo, hi = -6.0, 8.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.mean(sigmoid(mid + slope_t1 * z))) < base_t1_accuracy:
            lo = mid
        else:
            hi = mid
    b1 = 0.5 * (lo + hi)
    p_t1 = sigmoid(b1 + slope_t1 * z)
    t1_correct = rng.random(n_samples) < p_t1

    # Tier 2 is much stronger even on hard items
    slope_t2 = -1.10
    lo, hi = -2.0, 10.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.mean(sigmoid(mid + slope_t2 * z))) < base_t2_accuracy:
            lo = mid
        else:
            hi = mid
    b2 = 0.5 * (lo + hi)
    p_t2 = sigmoid(b2 + slope_t2 * z)
    # If Tier 1 is right, Tier 2 is right with very high probability; on Tier 1 errors, p_t2 applies
    t2_correct = np.where(t1_correct, rng.random(n_samples) < np.maximum(p_t2, 0.995), rng.random(n_samples) < p_t2)

    # Signal 1: Deterministic verifier (schema / arithmetic / tax-code lookup)
    # Strictly zero false positives: ONLY fires when t1_correct is False!
    verifier_failed = (~t1_correct) & (rng.random(n_samples) < verifier_catch_fraction_of_errors)

    # Signal 2: Raw overconfident logit margin (true log-odds scaled by 2.4 + noise)
    true_log_odds = b1 + slope_t1 * z
    # Slightly correlated with actual outcome beyond difficulty alone
    outcome_signal = np.where(t1_correct, 0.55, -0.75)
    raw_margin_logit = 2.4 * (true_log_odds + outcome_signal + rng.normal(0.0, 0.70, size=n_samples))
    # Predictive entropy (bits) inversely related to margin
    token_entropy_bits_arr = np.clip(
        1.85 * (1.0 - sigmoid(raw_margin_logit / 2.4)) + rng.normal(0.0, 0.08, size=n_samples),
        0.01,
        3.50,
    )

    # Signal 3: Lightweight calibrated post-hoc reward/verifier model (stronger than raw logprobs)
    # Apply 2-parameter Platt calibration (slope + intercept) so reward_score is genuinely
    # calibrated to P(t1_correct | reward_score) with ECE < 0.015.
    rm_logit = true_log_odds + np.where(t1_correct, 1.05, -1.25) + rng.normal(0.0, 0.55, size=n_samples)
    y_f = t1_correct.astype(np.float64)

    def _platt_nll(params: np.ndarray) -> float:
        a_p, b_p = float(params[0]), float(params[1])
        p = np.clip(sigmoid(a_p * rm_logit + b_p), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))

    platt = minimize(_platt_nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a_opt, b_opt = float(platt.x[0]), float(platt.x[1])
    reward_score = np.clip(sigmoid(a_opt * rm_logit + b_opt), 0.001, 0.999)

    # Signal 4: Self-consistency across M=5 independent draws at T > 0
    # Draw 5 Bernoulli-like agreement indicators around item-specific consistency
    p_agree_item = np.clip(sigmoid(true_log_odds + np.where(t1_correct, 0.85, -0.95)), 0.25, 0.995)
    draws = rng.random((n_samples, 5)) < p_agree_item[:, None]
    # Modal agreement among 5 draws: max(k, 5-k) / 5 in {0.6, 0.8, 1.0}, or for multi-class allow 0.4
    k_true = draws.sum(axis=1)
    # In a multi-class task (e.g. 6 tax queues), disagreements split across classes
    self_consistency_agreement = np.where(
        k_true >= 3,
        k_true / 5.0,
        np.maximum(0.4, (5 - k_true) / 5.0 - 0.2),
    )

    # Signal 5: Explicit abstention token (untuned model abstains sparsely, often missing hallucinations)
    abstain_prob = np.where(
        t1_correct,
        0.015 * sigmoid(z - 1.2),
        0.34 * sigmoid(z + 0.2),
    )
    model_abstained = rng.random(n_samples) < abstain_prob

    return SyntheticCorpus(
        name=name,
        n_samples=n_samples,
        t1_correct=t1_correct,
        t2_correct=t2_correct,
        verifier_failed=verifier_failed,
        raw_margin_logit=raw_margin_logit,
        token_entropy_bits=token_entropy_bits_arr,
        reward_score=reward_score,
        self_consistency_agreement=self_consistency_agreement,
        model_abstained=model_abstained,
    )


def analytical_optimal_tau(
    tier2_accuracy: float,
    tier2_cost_usd: float,
    error_cost_usd: float,
) -> float:
    """Closed-form Bayes-optimal confidence deferral threshold tau*.

    Escalating a request with calibrated Tier 1 accuracy probability s is optimal
    when expected economic loss of escalating is strictly less than accepting:
        c_2 + (1 - a_2) * L_err < (1 - s) * L_err
    <=> s < a_2 - c_2 / L_err  =:  tau*.

    Note that c_1 is already sunk once Tier 1 has generated its candidate response.
    """
    if not (0.0 <= tier2_accuracy <= 1.0):
        raise ValueError("tier2_accuracy must be in [0, 1].")
    if tier2_cost_usd < 0:
        raise ValueError("tier2_cost_usd must be non-negative.")
    if error_cost_usd <= 0:
        raise ValueError("error_cost_usd must be strictly positive.")
    raw = tier2_accuracy - (tier2_cost_usd / error_cost_usd)
    return float(min(1.0, max(0.0, raw)))


def evaluate_escalation_mask(
    corpus: SyntheticCorpus,
    escalate_mask: np.ndarray,
    *,
    signal_name: str,
    c1_usd: float,
    c2_usd: float,
    error_cost_usd: float,
    verifier_overhead_usd: float = 0.0,
    continuous_risk_score: np.ndarray | None = None,
) -> SignalMetrics:
    """Evaluate any boolean escalation decision rule on a SyntheticCorpus."""
    mask = np.asarray(escalate_mask, dtype=bool)
    if mask.shape != corpus.t1_correct.shape:
        raise ValueError("escalate_mask shape mismatch.")

    t1_wrong = ~corpus.t1_correct
    n_wrong = int(t1_wrong.sum())
    n_right = int(corpus.t1_correct.sum())
    n_esc = int(mask.sum())

    tp = int((mask & t1_wrong).sum())
    fp = int((mask & corpus.t1_correct).sum())

    esc_rate = n_esc / corpus.n_samples
    recall = tp / n_wrong if n_wrong > 0 else 0.0
    precision = tp / n_esc if n_esc > 0 else 1.0
    fpr = fp / n_right if n_right > 0 else 0.0

    final_correct = np.where(mask, corpus.t2_correct, corpus.t1_correct)
    blended_acc = float(np.mean(final_correct))
    blended_cost = c1_usd + verifier_overhead_usd + esc_rate * c2_usd
    total_econ = blended_cost + (1.0 - blended_acc) * error_cost_usd

    auroc = (
        compute_auroc(continuous_risk_score, t1_wrong)
        if continuous_risk_score is not None
        else None
    )

    return SignalMetrics(
        signal_name=signal_name,
        escalation_rate=esc_rate,
        error_catch_recall=recall,
        error_catch_precision=precision,
        false_escalation_rate=fpr,
        blended_accuracy=blended_acc,
        blended_cost_usd=blended_cost,
        verifier_overhead_usd=verifier_overhead_usd,
        expected_total_economic_cost_usd=total_econ,
        auroc_error_detection=auroc,
    )


def optimize_threshold_empirical(
    corpus: SyntheticCorpus,
    confidence_scores: np.ndarray,
    *,
    c1_usd: float,
    c2_usd: float,
    error_cost_usd: float,
    verifier_overhead_usd: float = 0.0,
    deterministic_gate: np.ndarray | None = None,
    grid_points: int = 201,
) -> tuple[OptimalThresholdResult, list[dict[str, float]]]:
    """Sweep tau in [0, 1] to find the empirical optimal threshold and Pareto curve.

    If ``deterministic_gate`` is provided, items failing the deterministic check
    always escalate regardless of ``tau``.
    """
    scores = np.asarray(confidence_scores, dtype=np.float64)
    det = np.zeros_like(corpus.t1_correct, dtype=bool) if deterministic_gate is None else np.asarray(deterministic_gate, dtype=bool)

    a2_eff = float(np.mean(corpus.t2_correct))
    tau_anal = analytical_optimal_tau(a2_eff, c2_usd, error_cost_usd)

    taus = np.linspace(0.0, 1.0, grid_points)
    curve: list[dict[str, float]] = []

    best_loss = float("inf")
    best_tau = 0.0
    best_row: dict[str, float] | None = None

    for tau in taus:
        esc = det | (scores < tau)
        m = evaluate_escalation_mask(
            corpus,
            esc,
            signal_name="sweep",
            c1_usd=c1_usd,
            c2_usd=c2_usd,
            error_cost_usd=error_cost_usd,
            verifier_overhead_usd=verifier_overhead_usd,
        )
        row = {
            "tau": float(tau),
            "escalation_rate": m.escalation_rate,
            "blended_accuracy": m.blended_accuracy,
            "blended_cost_usd": m.blended_cost_usd,
            "total_economic_cost_usd": m.expected_total_economic_cost_usd,
        }
        curve.append(row)
        if m.expected_total_economic_cost_usd < best_loss:
            best_loss = m.expected_total_economic_cost_usd
            best_tau = float(tau)
            best_row = row

    # Evaluate exact analytical tau*
    anal_esc = det | (scores < tau_anal)
    m_anal = evaluate_escalation_mask(
        corpus,
        anal_esc,
        signal_name="analytical",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=verifier_overhead_usd,
    )

    assert best_row is not None
    return (
        OptimalThresholdResult(
            analytical_tau_star=tau_anal,
            empirical_tau_star=best_tau,
            analytical_total_loss_usd=m_anal.expected_total_economic_cost_usd,
            empirical_total_loss_usd=best_loss,
            escalation_rate_at_tau=best_row["escalation_rate"],
            blended_accuracy_at_tau=best_row["blended_accuracy"],
            blended_cost_at_tau_usd=best_row["blended_cost_usd"],
        ),
        curve,
    )


def evaluate_all_five_signals(
    corpus: SyntheticCorpus,
    *,
    c1_usd: float,
    c2_usd: float,
    error_cost_usd: float,
    reward_model_overhead_usd: float = 0.00004,
    self_consistency_decode_overhead_usd: float = 0.00020,
    target_tau: float | None = None,
) -> dict[str, object]:
    """Compare all five escalation signals plus the composite production gate."""
    t_cal, ece_before, ece_after = fit_temperature_scaling(
        corpus.raw_margin_logit,
        corpus.t1_correct.astype(np.float64),
    )
    uncal_probs = sigmoid(corpus.raw_margin_logit)
    cal_probs = sigmoid(corpus.raw_margin_logit / t_cal)

    a2 = float(np.mean(corpus.t2_correct))
    tau = analytical_optimal_tau(a2, c2_usd, error_cost_usd) if target_tau is None else target_tau

    # 1. Deterministic verifier alone
    m_det = evaluate_escalation_mask(
        corpus,
        corpus.verifier_failed,
        signal_name="1_deterministic_verifier",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=0.0,
        continuous_risk_score=corpus.verifier_failed.astype(np.float64),
    )

    # 2a. Uncalibrated log-prob margin at tau
    m_margin_uncal = evaluate_escalation_mask(
        corpus,
        uncal_probs < tau,
        signal_name="2a_logprob_margin_uncalibrated",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=0.0,
        continuous_risk_score=1.0 - uncal_probs,
    )

    # 2b. Temperature-calibrated log-prob margin at tau
    m_margin_cal = evaluate_escalation_mask(
        corpus,
        cal_probs < tau,
        signal_name="2b_logprob_margin_calibrated",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=0.0,
        continuous_risk_score=1.0 - cal_probs,
    )

    # 3. Lightweight calibrated post-hoc reward/verifier model at tau
    m_reward = evaluate_escalation_mask(
        corpus,
        corpus.reward_score < tau,
        signal_name="3_posthoc_reward_verifier",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=reward_model_overhead_usd,
        continuous_risk_score=1.0 - corpus.reward_score,
    )

    # 4. Self-consistency (M=5 draws; escalate if modal agreement < 0.80)
    m_sc = evaluate_escalation_mask(
        corpus,
        corpus.self_consistency_agreement < 0.80,
        signal_name="4_self_consistency_m5",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=self_consistency_decode_overhead_usd,
        continuous_risk_score=1.0 - corpus.self_consistency_agreement,
    )

    # 5. Explicit abstention token
    m_abstain = evaluate_escalation_mask(
        corpus,
        corpus.model_abstained,
        signal_name="5_explicit_abstention_token",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=0.0,
        continuous_risk_score=corpus.model_abstained.astype(np.float64),
    )

    # Composite gate: deterministic verifier OR calibrated reward < tau
    m_composite = evaluate_escalation_mask(
        corpus,
        corpus.verifier_failed | (corpus.reward_score < tau),
        signal_name="composite_verifier_plus_reward",
        c1_usd=c1_usd,
        c2_usd=c2_usd,
        error_cost_usd=error_cost_usd,
        verifier_overhead_usd=reward_model_overhead_usd,
        continuous_risk_score=np.where(corpus.verifier_failed, 1.0, 1.0 - corpus.reward_score),
    )

    return {
        "calibration": {
            "fitted_temperature": t_cal,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "reward_ece": expected_calibration_error(
                corpus.reward_score, corpus.t1_correct.astype(np.float64)
            ),
            "tau_used": tau,
        },
        "signals": [
            m_det,
            m_margin_uncal,
            m_margin_cal,
            m_reward,
            m_sc,
            m_abstain,
            m_composite,
        ],
    }
