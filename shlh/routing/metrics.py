"""Evaluation metrics, asymmetric regret, Pareto APGR and calibration for LLM routers.

Implements the statistical toolkit for evaluating a router *as a machine-learning
model* under asymmetric misroute costs:
  - Confusion matrix & asymmetric expected cost / regret vs clairvoyant oracle
  - Closed-form Bayes-optimal routing threshold tau*(x)
  - ROC-AUC, PR-AUC, Cost-Quality Pareto frontier & APGR
  - Brier score (with Murphy decomposition) and Expected Calibration Error (ECE)
  - Held-out NLL temperature scaling to correct overconfident router logits
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from shlh.routing.models import ModelEndpoint, RoutingRequest


@dataclass(frozen=True)
class ConfusionMetrics:
    """Confusion matrix and derived error rates for a binary tier router.

    Positive class (y=1): hard request requiring the strong model.
    Negative class (y=0): easy request safely handled by the small model.
    """

    tp: int  # Hard -> Strong (correct escalation)
    fn: int  # Hard -> Small  (FALSE DOWNGRADE: pays error rework C_err)
    fp: int  # Easy -> Strong (FALSE UPGRADE: wastes token delta C_over)
    tn: int  # Easy -> Small  (correct saving)

    @property
    def total(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def strong_rate(self) -> float:
        return (self.tp + self.fp) / max(self.total, 1)

    @property
    def recall(self) -> float:
        """True positive rate: fraction of hard queries caught and escalated."""
        return self.tp / max(self.tp + self.fn, 1)

    @property
    def false_downgrade_rate(self) -> float:
        """False negative rate: fraction of hard queries wrongly sent to small model."""
        return self.fn / max(self.tp + self.fn, 1)

    @property
    def false_upgrade_rate(self) -> float:
        """False positive rate: fraction of easy queries unnecessarily escalated."""
        return self.fp / max(self.fp + self.tn, 1)

    @property
    def precision(self) -> float:
        return self.tp / max(self.tp + self.fp, 1)

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / max(self.total, 1)


@dataclass(frozen=True)
class EconomicEvalResult:
    """Full economic and quality evaluation of a routing decision vector."""

    threshold: float
    confusion: ConfusionMetrics
    mean_inference_cost_usd: float
    mean_error_rework_usd: float
    mean_total_cost_usd: float
    oracle_total_cost_usd: float
    expected_regret_usd: float
    mean_quality: float
    small_only_quality: float
    strong_only_quality: float
    quality_recovery: float  # (Q - Q_small) / (Q_strong - Q_small)
    inference_cost_saving_vs_strong: float  # 1 - (C_inf / C_strong)
    total_cost_saving_vs_strong: float  # 1 - (C_tot / C_tot_strong)


@dataclass(frozen=True)
class CalibrationReport:
    """Probability calibration metrics for a router's p_hard predictions."""

    brier_score: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    ece_uniform: float
    ece_adaptive: float
    mce_uniform: float
    nll: float
    bin_stats: Tuple[Dict[str, float], ...]


@dataclass(frozen=True)
class ParetoSummary:
    """Cost-quality Pareto frontier metrics across a threshold sweep."""

    roc_auc: float
    pr_auc: float
    apgr: float  # Area Under Performance-Cost Gain Curve (normalised 0..1)
    apgr_random: float  # Analytical baseline for random routing (= 0.5)
    cost_saving_at_95pct_recovery: float
    cost_saving_at_98pct_recovery: float
    min_regret_threshold: float
    min_regret_usd: float
    points: Tuple[Dict[str, float], ...]


def bayes_optimal_threshold(
    cost_over_usd: float,
    cost_down_usd: float,
) -> float:
    """Compute exact Bayes-optimal escalation threshold tau*.

    Escalating to strong incurs deterministic token premium C_over = C_strong - C_small.
    Failing to escalate on a hard query incurs expected error cost C_down = delta_q * C_err.
    Expected cost of escalating = C_strong + (1 - q_strong) * C_err.
    Expected cost of staying small = C_small + (1 - q_small) * C_err.
    With posterior probability p = P(hard | x), escalating wins iff:
        p * C_down >= C_over  (when easy gap is negligible)
    Or in binary symmetric-loss notation where false upgrade costs C_over and
    false downgrade costs C_down:
        E[regret | strong] = (1 - p) * C_over
        E[regret | small]  = p * C_down
    Setting them equal yields:
        tau* = C_over / (C_over + C_down).
    """
    if cost_over_usd <= 0.0:
        return 0.0
    if cost_down_usd <= 0.0:
        return 1.0
    return cost_over_usd / (cost_over_usd + cost_down_usd)


def request_bayes_threshold(
    req: RoutingRequest,
    small: ModelEndpoint,
    strong: ModelEndpoint,
    delta_q_hard: float = 0.40,
    delta_q_easy: float = 0.0005,
) -> float:
    """Compute per-request Bayes-optimal threshold from observable tokens & workload constants.

    Uses NO ground-truth per-request labels (zero leakage at inference time).
    Given workload-level accuracy gaps estimated on the calibration split:
        delta_q_hard = E[q_strong - q_small | Y = 1]
        delta_q_easy = E[q_strong - q_small | Y = 0]
    Strong has lower expected total cost than Small iff:
        C_over(x) <= p * delta_q_hard * C_err + (1 - p) * delta_q_easy * C_err
    Solving for p yields:
        tau*(x) = (C_over(x) - delta_q_easy * C_err) / ((delta_q_hard - delta_q_easy) * C_err)
    """
    c_small = small.estimate_inference_cost_usd(
        req.prompt_tokens, req.expected_output_tokens, req.cached_tokens, req.expected_reasoning_tokens
    )
    c_strong = strong.estimate_inference_cost_usd(
        req.prompt_tokens, req.expected_output_tokens, req.cached_tokens, req.expected_reasoning_tokens
    )
    c_over = max(0.0, c_strong - c_small)
    denom = (delta_q_hard - delta_q_easy) * req.error_cost_usd
    if denom <= 1e-12:
        return 1.0
    numer = c_over - delta_q_easy * req.error_cost_usd
    return float(np.clip(numer / denom, 0.0, 1.0))


def compute_confusion(y_true: Sequence[bool], route_strong: Sequence[bool]) -> ConfusionMetrics:
    """Compute confusion matrix from ground-truth hardness and router decisions."""
    tp = fn = fp = tn = 0
    for hard, escalated in zip(y_true, route_strong):
        if hard and escalated:
            tp += 1
        elif hard and not escalated:
            fn += 1
        elif not hard and escalated:
            fp += 1
        else:
            tn += 1
    return ConfusionMetrics(tp=tp, fn=fn, fp=fp, tn=tn)


def evaluate_routing_decisions(
    requests: Sequence[RoutingRequest],
    route_strong: Sequence[bool],
    small: ModelEndpoint,
    strong: ModelEndpoint,
    threshold: float = 0.5,
) -> EconomicEvalResult:
    """Evaluate token cost, expected error rework, total cost, regret and quality."""
    n = len(requests)
    if n == 0:
        raise ValueError("requests must be non-empty")
    if len(route_strong) != n:
        raise ValueError("route_strong length must match requests length")

    y_true = [r.is_hard for r in requests]
    cm = compute_confusion(y_true, route_strong)

    inf_costs = np.zeros(n, dtype=float)
    err_costs = np.zeros(n, dtype=float)
    oracle_costs = np.zeros(n, dtype=float)
    strong_inf_costs = np.zeros(n, dtype=float)
    strong_tot_costs = np.zeros(n, dtype=float)
    qualities = np.zeros(n, dtype=float)
    q_small_arr = np.zeros(n, dtype=float)
    q_strong_arr = np.zeros(n, dtype=float)

    for i, (req, to_strong) in enumerate(zip(requests, route_strong)):
        c_sm = small.estimate_inference_cost_usd(
            req.prompt_tokens, req.expected_output_tokens, req.cached_tokens, req.expected_reasoning_tokens
        )
        c_st = strong.estimate_inference_cost_usd(
            req.prompt_tokens, req.expected_output_tokens, req.cached_tokens, req.expected_reasoning_tokens
        )
        e_sm = (1.0 - req.p_small_correct) * req.error_cost_usd
        e_st = (1.0 - req.p_strong_correct) * req.error_cost_usd

        tot_sm = c_sm + e_sm
        tot_st = c_st + e_st

        strong_inf_costs[i] = c_st
        strong_tot_costs[i] = tot_st
        oracle_costs[i] = min(tot_sm, tot_st)

        q_small_arr[i] = req.p_small_correct
        q_strong_arr[i] = req.p_strong_correct

        if to_strong:
            inf_costs[i] = c_st
            err_costs[i] = e_st
            qualities[i] = req.p_strong_correct
        else:
            inf_costs[i] = c_sm
            err_costs[i] = e_sm
            qualities[i] = req.p_small_correct

    mean_inf = float(np.mean(inf_costs))
    mean_err = float(np.mean(err_costs))
    mean_tot = mean_inf + mean_err
    mean_oracle = float(np.mean(oracle_costs))
    regret = mean_tot - mean_oracle

    mean_q = float(np.mean(qualities))
    mean_q_sm = float(np.mean(q_small_arr))
    mean_q_st = float(np.mean(q_strong_arr))
    q_denom = max(mean_q_st - mean_q_sm, 1e-12)
    q_rec = (mean_q - mean_q_sm) / q_denom

    mean_st_inf = float(np.mean(strong_inf_costs))
    mean_st_tot = float(np.mean(strong_tot_costs))

    return EconomicEvalResult(
        threshold=threshold,
        confusion=cm,
        mean_inference_cost_usd=mean_inf,
        mean_error_rework_usd=mean_err,
        mean_total_cost_usd=mean_tot,
        oracle_total_cost_usd=mean_oracle,
        expected_regret_usd=regret,
        mean_quality=mean_q,
        small_only_quality=mean_q_sm,
        strong_only_quality=mean_q_st,
        quality_recovery=q_rec,
        inference_cost_saving_vs_strong=1.0 - (mean_inf / max(mean_st_inf, 1e-12)),
        total_cost_saving_vs_strong=1.0 - (mean_tot / max(mean_st_tot, 1e-12)),
    )


def compute_roc_pr_auc(y_true: Sequence[bool], scores: Sequence[float]) -> Tuple[float, float]:
    """Compute exact ROC-AUC and PR-AUC via trapezoid/step integration without sklearn."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, float(n_pos / max(len(y), 1))

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Group ties
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    roc_auc = float(np.trapezoid(tpr, fpr))

    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / n_pos
    # Standard average precision (step-wise area under PR curve)
    rec_prev = np.r_[0.0, recall[:-1]]
    pr_auc = float(np.sum((recall - rec_prev) * precision))
    return roc_auc, pr_auc


def sweep_pareto_frontier(
    requests: Sequence[RoutingRequest],
    scores: Sequence[float],
    small: ModelEndpoint,
    strong: ModelEndpoint,
    n_thresholds: int = 101,
) -> ParetoSummary:
    """Sweep routing threshold from 1.0 down to 0.0 to trace cost-quality Pareto & APGR."""
    y_true = [r.is_hard for r in requests]
    s_arr = np.asarray(scores, dtype=float)
    roc_auc, pr_auc = compute_roc_pr_auc(y_true, s_arr)

    # Combine uniform grid with quantile points so steep low-tau regions are tightly resolved
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 1.0, n_thresholds),
                np.quantile(s_arr, np.linspace(0.0, 1.0, 61)),
                np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0001]),
            ]
        )
    )
    # Sort descending so cost increases monotonically from small-only to strong-only
    grid = np.sort(grid)[::-1]

    c_small_mean = float(
        np.mean(
            [
                small.estimate_inference_cost_usd(
                    r.prompt_tokens, r.expected_output_tokens, r.cached_tokens, r.expected_reasoning_tokens
                )
                for r in requests
            ]
        )
    )
    c_strong_mean = float(
        np.mean(
            [
                strong.estimate_inference_cost_usd(
                    r.prompt_tokens, r.expected_output_tokens, r.cached_tokens, r.expected_reasoning_tokens
                )
                for r in requests
            ]
        )
    )
    cost_span = max(c_strong_mean - c_small_mean, 1e-12)

    points: List[Dict[str, float]] = []
    norm_costs: List[float] = []
    q_recs: List[float] = []

    best_regret = float("inf")
    best_tau = 0.5

    for tau in grid:
        decisions = [bool(sc >= tau) for sc in s_arr]
        ev = evaluate_routing_decisions(requests, decisions, small, strong, threshold=float(tau))
        norm_c = float(np.clip((ev.mean_inference_cost_usd - c_small_mean) / cost_span, 0.0, 1.0))
        q_rec = float(np.clip(ev.quality_recovery, 0.0, 1.0))
        norm_costs.append(norm_c)
        q_recs.append(q_rec)
        points.append(
            {
                "threshold": float(tau),
                "strong_rate": ev.confusion.strong_rate,
                "norm_cost": norm_c,
                "mean_inference_cost_usd": ev.mean_inference_cost_usd,
                "mean_error_rework_usd": ev.mean_error_rework_usd,
                "mean_total_cost_usd": ev.mean_total_cost_usd,
                "expected_regret_usd": ev.expected_regret_usd,
                "mean_quality": ev.mean_quality,
                "quality_recovery": q_rec,
                "recall": ev.confusion.recall,
                "false_downgrade_rate": ev.confusion.false_downgrade_rate,
                "false_upgrade_rate": ev.confusion.false_upgrade_rate,
            }
        )
        if ev.expected_regret_usd < best_regret:
            best_regret = ev.expected_regret_usd
            best_tau = float(tau)

    # Sort by norm_cost ascending for clean integration
    order = np.argsort(norm_costs, kind="mergesort")
    x_c = np.asarray(norm_costs)[order]
    y_q = np.asarray(q_recs)[order]
    apgr = float(np.trapezoid(y_q, x_c))

    def saving_at_target(target_recovery: float) -> float:
        eligible = [p for p in points if p["quality_recovery"] >= target_recovery]
        if not eligible:
            return 0.0
        min_cost = min(p["mean_inference_cost_usd"] for p in eligible)
        return float(1.0 - min_cost / max(c_strong_mean, 1e-12))

    return ParetoSummary(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        apgr=apgr,
        apgr_random=0.5,
        cost_saving_at_95pct_recovery=saving_at_target(0.95),
        cost_saving_at_98pct_recovery=saving_at_target(0.98),
        min_regret_threshold=best_tau,
        min_regret_usd=best_regret,
        points=tuple(points),
    )


def compute_calibration_report(
    y_true: Sequence[bool],
    probs: Sequence[float],
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute Brier score (Murphy decomposition), uniform & adaptive ECE, MCE and NLL."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    n = len(y)
    if n == 0:
        raise ValueError("Empty arrays passed to compute_calibration_report")

    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    base_rate = float(np.mean(y))
    uncertainty = base_rate * (1.0 - base_rate)

    # Uniform-width bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_unif = 0.0
    mce_unif = 0.0
    reliability = 0.0
    resolution = 0.0
    bin_stats: List[Dict[str, float]] = []

    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        gap = abs(acc - conf)
        weight = cnt / n
        ece_unif += weight * gap
        mce_unif = max(mce_unif, gap)
        reliability += weight * ((conf - acc) ** 2)
        resolution += weight * ((acc - base_rate) ** 2)
        bin_stats.append(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "count": float(cnt),
                "mean_pred": conf,
                "empirical_rate": acc,
                "abs_gap": gap,
            }
        )

    # Adaptive (equal-mass) ECE — far more informative when positives are skewed or low-tau matters
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    chunks_p = np.array_split(p_sorted, n_bins)
    chunks_y = np.array_split(y_sorted, n_bins)
    ece_adapt = 0.0
    for cp, cy in zip(chunks_p, chunks_y):
        if len(cp) == 0:
            continue
        ece_adapt += (len(cp) / n) * abs(float(np.mean(cy)) - float(np.mean(cp)))

    return CalibrationReport(
        brier_score=brier,
        brier_reliability=reliability,
        brier_resolution=resolution,
        brier_uncertainty=uncertainty,
        ece_uniform=float(ece_unif),
        ece_adaptive=float(ece_adapt),
        mce_uniform=float(mce_unif),
        nll=nll,
        bin_stats=tuple(bin_stats),
    )


def fit_temperature_scaling(
    logits: Sequence[float],
    y_true: Sequence[bool],
    t_min: float = 0.2,
    t_max: float = 5.0,
    n_grid: int = 241,
) -> float:
    """Fit scalar temperature T > 0 minimising held-out NLL: p = sigmoid(logit / T)."""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y_true, dtype=float)

    def nll_for_t(temp: float) -> float:
        scaled = np.clip(z / temp, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # Coarse grid + golden-section refinement for deterministic exact minimum
    ts = np.linspace(t_min, t_max, n_grid)
    losses = [nll_for_t(float(t)) for t in ts]
    best_idx = int(np.argmin(losses))
    lo = float(ts[max(0, best_idx - 1)])
    hi = float(ts[min(n_grid - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if nll_for_t(c) < nll_for_t(d):
            hi = d
        else:
            lo = c
    return 0.5 * (lo + hi)
