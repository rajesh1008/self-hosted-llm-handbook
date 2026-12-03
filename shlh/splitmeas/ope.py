"""Counterfactual Off-Policy Policy Evaluation (OPE) for routed LLM fleets.

Implements Direct Method (DM), Inverse Propensity Scoring (IPS / Horvitz-Thompson),
Self-Normalised IPS (SNIPS / Hajek), Doubly-Robust (DR, Dudik-Langford-Li 2011), and
Weight-Clipped DR estimators over epsilon-greedy shadow/randomised exploration logs.

Enables platform teams to predict the exact accuracy, serving cost, latency, and
Cost per Delivered Correct Answer (CDCA) of a candidate routing threshold tau' BEFORE
deploying it to 100% of production traffic, while diagnosing positivity violations,
importance-weight explosion, and Kish Effective Sample Size (N_eff).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class LoggedExplorationEvent:
    """Single logged request from an epsilon-greedy exploration / shadow-logged router.

    Attributes:
        request_id: Unique request id.
        difficulty: Latent or proxy prompt complexity score in [0, 1] (used for synthetic oracle).
        confidence_score: Router/Tier-1 confidence score s(x) in [0, 1].
        logged_action: Action index executed by logging policy pi_b (0..K-1).
        logging_propensities: Full probability vector pi_b(. | x) over all K actions.
        observed_accuracy: Realised correctness y in {0, 1} for logged_action.
        observed_cost_usd: Realised serving cost (USD) for logged_action.
        observed_latency_ms: Realised latency (ms) for logged_action.
        dm_accuracy_preds: Reward-model predicted accuracies mu_hat_y(x, a) for all K actions.
        dm_cost_preds: Cost-model predicted costs mu_hat_c(x, a) for all K actions.
        dm_latency_preds: Latency-model predicted latencies mu_hat_l(x, a) for all K actions.
        oracle_accuracies: Optional ground-truth counterfactual accuracies (synthetic eval only).
        oracle_costs_usd: Optional ground-truth counterfactual costs (synthetic eval only).
        oracle_latencies_ms: Optional ground-truth counterfactual latencies (synthetic eval only).
    """

    request_id: int
    difficulty: float
    confidence_score: float
    logged_action: int
    logging_propensities: Tuple[float, ...]
    observed_accuracy: float
    observed_cost_usd: float
    observed_latency_ms: float
    dm_accuracy_preds: Tuple[float, ...]
    dm_cost_preds: Tuple[float, ...]
    dm_latency_preds: Tuple[float, ...]
    oracle_accuracies: Optional[Tuple[float, ...]] = None
    oracle_costs_usd: Optional[Tuple[float, ...]] = None
    oracle_latencies_ms: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class OPEEstimate:
    """Counterfactual value estimates from DM, IPS, SNIPS, DR, and Clipped-DR."""

    metric_name: str
    dm: float
    ips: float
    snips: float
    dr: float
    dr_clipped: float
    dr_ci_low: float
    dr_ci_high: float
    ips_std_err: float
    dr_std_err: float
    variance_reduction_ratio: float
    effective_sample_size: float
    max_importance_weight: float
    positivity_violations: int
    oracle: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "metric_name": self.metric_name,
            "dm": round(self.dm, 6),
            "ips": round(self.ips, 6),
            "snips": round(self.snips, 6),
            "dr": round(self.dr, 6),
            "dr_clipped": round(self.dr_clipped, 6),
            "dr_ci_low": round(self.dr_ci_low, 6),
            "dr_ci_high": round(self.dr_ci_high, 6),
            "ips_std_err": round(self.ips_std_err, 6),
            "dr_std_err": round(self.dr_std_err, 6),
            "variance_reduction_ratio": round(self.variance_reduction_ratio, 4),
            "effective_sample_size": round(self.effective_sample_size, 2),
            "max_importance_weight": round(self.max_importance_weight, 4),
            "positivity_violations": int(self.positivity_violations),
        }
        if self.oracle is not None:
            out["oracle"] = round(self.oracle, 6)
            out["dr_abs_error"] = round(abs(self.dr - self.oracle), 6)
            out["dm_abs_error"] = round(abs(self.dm - self.oracle), 6)
            out["ips_abs_error"] = round(abs(self.ips - self.oracle), 6)
        return out


@dataclass(frozen=True)
class ThresholdSweepPoint:
    """Single point on the counterfactual routing threshold sweep curve."""

    threshold_tau: float
    escalation_rate: float
    accuracy_ope: OPEEstimate
    cost_ope: OPEEstimate
    latency_ope: OPEEstimate
    dr_cdca_serve_usd: float
    dr_cdca_full_usd: float
    oracle_cdca_serve_usd: Optional[float]
    oracle_cdca_full_usd: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "threshold_tau": round(self.threshold_tau, 4),
            "escalation_rate": round(self.escalation_rate, 6),
            "accuracy_ope": self.accuracy_ope.to_dict(),
            "cost_ope": self.cost_ope.to_dict(),
            "latency_ope": self.latency_ope.to_dict(),
            "dr_cdca_serve_usd": round(self.dr_cdca_serve_usd, 6),
            "dr_cdca_full_usd": round(self.dr_cdca_full_usd, 6),
            "oracle_cdca_serve_usd": (
                round(self.oracle_cdca_serve_usd, 6)
                if self.oracle_cdca_serve_usd is not None
                else None
            ),
            "oracle_cdca_full_usd": (
                round(self.oracle_cdca_full_usd, 6)
                if self.oracle_cdca_full_usd is not None
                else None
            ),
        }


def kish_effective_sample_size(weights: np.ndarray) -> float:
    """Compute Kish's effective sample size N_eff = (sum w)^2 / sum(w^2)."""
    s1 = float(np.sum(weights))
    s2 = float(np.sum(weights * weights))
    if s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def evaluate_policy_ope(
    events: Sequence[LoggedExplorationEvent],
    target_policy_fn: Callable[[LoggedExplorationEvent], Sequence[float]],
    metric: str = "accuracy",
    clip_max_weight: float = 25.0,
    z_crit: float = 1.959963984540054,
) -> OPEEstimate:
    """Evaluate a target routing policy pi_e from logged data collected under pi_b.

    Args:
        events: Sequence of logged exploration events.
        target_policy_fn: Maps each event x to a probability vector pi_e(. | x) summing to 1.
        metric: One of ``"accuracy"``, ``"cost"``, or ``"latency"``.
        clip_max_weight: Cap M on importance weight w_i for Clipped-DR.
        z_crit: Normal critical value for Wald CI (1.96 for 95%).
    """
    n = len(events)
    if n == 0:
        raise ValueError("events must be non-empty")
    if metric not in ("accuracy", "cost", "latency"):
        raise ValueError(f"Unsupported metric: {metric!r}")
    if clip_max_weight <= 0.0:
        raise ValueError("clip_max_weight must be positive")

    dm_terms = np.empty(n, dtype=np.float64)
    ips_terms = np.empty(n, dtype=np.float64)
    dr_terms = np.empty(n, dtype=np.float64)
    dr_clip_terms = np.empty(n, dtype=np.float64)
    weights = np.empty(n, dtype=np.float64)
    rewards = np.empty(n, dtype=np.float64)
    has_oracle = events[0].oracle_accuracies is not None
    oracle_terms = np.empty(n, dtype=np.float64) if has_oracle else None

    positivity_violations = 0

    for i, ev in enumerate(events):
        pi_e = np.asarray(target_policy_fn(ev), dtype=np.float64)
        pi_b = np.asarray(ev.logging_propensities, dtype=np.float64)
        if len(pi_e) != len(pi_b):
            raise ValueError("Action dimension mismatch between pi_e and pi_b")
        if not math.isclose(float(pi_e.sum()), 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"Target policy probabilities must sum to 1, got {pi_e.sum()}")

        # Positivity check across all actions receiving positive target probability
        if np.any((pi_e > 1e-12) & (pi_b <= 1e-12)):
            positivity_violations += 1

        if metric == "accuracy":
            r_obs = ev.observed_accuracy
            mu_hat = np.asarray(ev.dm_accuracy_preds, dtype=np.float64)
            oracle_vec = ev.oracle_accuracies
        elif metric == "cost":
            r_obs = ev.observed_cost_usd
            mu_hat = np.asarray(ev.dm_cost_preds, dtype=np.float64)
            oracle_vec = ev.oracle_costs_usd
        else:
            r_obs = ev.observed_latency_ms
            mu_hat = np.asarray(ev.dm_latency_preds, dtype=np.float64)
            oracle_vec = ev.oracle_latencies_ms

        a = ev.logged_action
        p_b = float(pi_b[a])
        p_e = float(pi_e[a])
        w = (p_e / p_b) if p_b > 0.0 else 0.0
        w_clip = min(w, clip_max_weight)

        dm_i = float(np.dot(pi_e, mu_hat))
        ips_i = w * r_obs
        dr_i = dm_i + w * (r_obs - float(mu_hat[a]))
        dr_clip_i = dm_i + w_clip * (r_obs - float(mu_hat[a]))

        dm_terms[i] = dm_i
        ips_terms[i] = ips_i
        dr_terms[i] = dr_i
        dr_clip_terms[i] = dr_clip_i
        weights[i] = w
        rewards[i] = r_obs

        if oracle_terms is not None and oracle_vec is not None:
            oracle_terms[i] = float(np.dot(pi_e, np.asarray(oracle_vec, dtype=np.float64)))

    dm_val = float(np.mean(dm_terms))
    ips_val = float(np.mean(ips_terms))
    w_sum = float(np.sum(weights))
    snips_val = float(np.sum(weights * rewards) / w_sum) if w_sum > 0.0 else 0.0
    dr_val = float(np.mean(dr_terms))
    dr_clip_val = float(np.mean(dr_clip_terms))

    ips_se = float(np.std(ips_terms, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    dr_se = float(np.std(dr_terms, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    var_ratio = (ips_se * ips_se) / (dr_se * dr_se) if dr_se > 1e-12 else 1.0
    n_eff = kish_effective_sample_size(weights)
    max_w = float(np.max(weights))

    return OPEEstimate(
        metric_name=metric,
        dm=dm_val,
        ips=ips_val,
        snips=snips_val,
        dr=dr_val,
        dr_clipped=dr_clip_val,
        dr_ci_low=dr_val - z_crit * dr_se,
        dr_ci_high=dr_val + z_crit * dr_se,
        ips_std_err=ips_se,
        dr_std_err=dr_se,
        variance_reduction_ratio=var_ratio,
        effective_sample_size=n_eff,
        max_importance_weight=max_w,
        positivity_violations=positivity_violations,
        oracle=float(np.mean(oracle_terms)) if oracle_terms is not None else None,
    )


def generate_epsilon_greedy_cascade_log(
    n_requests: int = 8000,
    logging_threshold_tau: float = 0.78,
    epsilon: float = 0.02,
    t_local_cost_usd: float = 0.0085,
    t_frontier_cost_usd: float = 0.1450,
    router_overhead_usd: float = 0.0004,
    t_local_latency_ms: float = 420.0,
    t_frontier_latency_ms: float = 1650.0,
    dm_bias: float = 0.028,
    seed: int = 20266901,
) -> List[LoggedExplorationEvent]:
    """Generate a synthetic two-action cascade log under an epsilon-greedy logging policy.

    Action 0: Serve directly from self-hosted pool (Tier 3 MoE) without frontier escalation.
    Action 1: Cascade/escalate to commercial frontier API (paying sunk Tier-3 + Frontier cost
              and additive latency).

    Under an epsilon-greedy policy with exploration rate ``epsilon`` (e.g. 2%):
        - The greedy action chosen by ``logging_threshold_tau`` executes with probability
          ``1 - epsilon / 2`` (or ``1 - epsilon + epsilon / 2``).
        - The non-greedy counterfactual action executes with probability ``epsilon / 2``
          (wait: specifically, with probability ``1 - epsilon`` follow greedy; with
          probability ``epsilon`` pick uniformly among the 2 actions -> greedy prob
          ``1 - epsilon / 2``, explore prob ``epsilon / 2``).
    Wait: for shadow exploration of a 2% exploration slice where the alternate action is
    probed with probability ``epsilon`` (exact 2% counterfactual action rate), propensities
    are ``(1 - epsilon, epsilon)``! Using exact exploration propensity ``epsilon`` on the
    alternate action makes the 2% shadow budget directly interpretable: max importance
    weight is ``1 / epsilon = 50.0``.
    """
    if not (0.0 < epsilon < 0.5):
        raise ValueError("epsilon must lie strictly in (0, 0.5)")
    rng = np.random.default_rng(seed)

    # Latent difficulty d ~ Beta(2.2, 4.5) (most queries easy/moderate, heavy hard tail)
    difficulty = rng.beta(2.2, 4.5, size=n_requests)

    # Calibrated-with-noise confidence score s(x) negatively correlated with difficulty
    raw_conf = 1.0 - 0.85 * difficulty + rng.normal(0.0, 0.075, size=n_requests)
    confidence = np.clip(raw_conf, 0.02, 0.99)

    # True conditional correctness probabilities:
    # Self-hosted Tier 3 excels on easy/medium queries, degrades steeply on hardest tail.
    p_local = 1.0 / (1.0 + np.exp(-(-5.8 * (difficulty - 0.62))))
    p_local = np.clip(0.55 + 0.43 * p_local, 0.55, 0.985)
    # Frontier maintains high accuracy even on hard queries.
    p_frontier = 1.0 / (1.0 + np.exp(-(-2.6 * (difficulty - 0.88))))
    p_frontier = np.clip(0.84 + 0.145 * p_frontier, 0.84, 0.988)

    # Draw correlated counterfactual binary outcomes (shared latent U reduces variance)
    u_lat = rng.random(n_requests)
    y0_all = (u_lat < p_local).astype(np.float64)
    # Frontier gets hard ones right where local failed, with small independent noise
    y1_all = (rng.random(n_requests) < p_frontier).astype(np.float64)
    # Preserve monotonicity on easy queries where both succeed
    both_easy = (difficulty < 0.35) & (y0_all > 0.5)
    y1_all = np.where(both_easy, 1.0, y1_all)

    # Realised costs and latencies per request
    size_mult = rng.lognormal(mean=-0.04, sigma=0.28, size=n_requests)
    c0_all = router_overhead_usd + t_local_cost_usd * size_mult
    # Escalated cascade pays sunk local attempt + frontier call
    c1_all = router_overhead_usd + (t_local_cost_usd + t_frontier_cost_usd) * size_mult

    lat0_all = 18.0 + t_local_latency_ms * rng.lognormal(mean=-0.05, sigma=0.30, size=n_requests)
    lat1_all = lat0_all + t_frontier_latency_ms * rng.lognormal(
        mean=-0.04, sigma=0.28, size=n_requests
    )

    # Direct-Method (DM) outcome model: intentionally biased (+dm_bias optimistic on local
    # for hard slices, mimicking an uncalibrated verifier / outdated offline eval model)
    mu_y0 = np.clip(p_local + dm_bias * (0.4 + difficulty) + rng.normal(0.0, 0.02, n_requests), 0.05, 0.995)
    mu_y1 = np.clip(p_frontier - 0.008 + rng.normal(0.0, 0.015, n_requests), 0.05, 0.995)
    mu_c0 = router_overhead_usd + t_local_cost_usd * np.ones(n_requests)
    mu_c1 = router_overhead_usd + (t_local_cost_usd + t_frontier_cost_usd) * np.ones(n_requests)
    mu_l0 = 18.0 + t_local_latency_ms * np.ones(n_requests)
    mu_l1 = 18.0 + (t_local_latency_ms + t_frontier_latency_ms) * np.ones(n_requests)

    events: List[LoggedExplorationEvent] = []
    u_act = rng.random(n_requests)
    for i in range(n_requests):
        # Greedy logging action: escalate (1) if confidence < logging_threshold_tau
        greedy = 1 if confidence[i] < logging_threshold_tau else 0
        if greedy == 0:
            pi_b = (1.0 - epsilon, epsilon)
        else:
            pi_b = (epsilon, 1.0 - epsilon)

        logged_a = 0 if u_act[i] < pi_b[0] else 1
        y_obs = float(y0_all[i] if logged_a == 0 else y1_all[i])
        c_obs = float(c0_all[i] if logged_a == 0 else c1_all[i])
        l_obs = float(lat0_all[i] if logged_a == 0 else lat1_all[i])

        events.append(
            LoggedExplorationEvent(
                request_id=i,
                difficulty=float(difficulty[i]),
                confidence_score=float(confidence[i]),
                logged_action=logged_a,
                logging_propensities=pi_b,
                observed_accuracy=y_obs,
                observed_cost_usd=c_obs,
                observed_latency_ms=l_obs,
                dm_accuracy_preds=(float(mu_y0[i]), float(mu_y1[i])),
                dm_cost_preds=(float(mu_c0[i]), float(mu_c1[i])),
                dm_latency_preds=(float(mu_l0[i]), float(mu_l1[i])),
                oracle_accuracies=(float(y0_all[i]), float(y1_all[i])),
                oracle_costs_usd=(float(c0_all[i]), float(c1_all[i])),
                oracle_latencies_ms=(float(lat0_all[i]), float(lat1_all[i])),
            )
        )
    return events


def sweep_routing_thresholds(
    events: Sequence[LoggedExplorationEvent],
    thresholds: Sequence[float],
    error_cost_usd: float = 1.50,
    clip_max_weight: float = 25.0,
) -> List[ThresholdSweepPoint]:
    """Counterfactually evaluate a grid of confidence thresholds tau using DM, IPS, SNIPS, DR."""
    points: List[ThresholdSweepPoint] = []
    for tau in thresholds:
        def _policy(ev: LoggedExplorationEvent, t: float = tau) -> Tuple[float, float]:
            return (0.0, 1.0) if ev.confidence_score < t else (1.0, 0.0)

        esc_rate = float(np.mean([1.0 if ev.confidence_score < tau else 0.0 for ev in events]))
        acc_ope = evaluate_policy_ope(events, _policy, metric="accuracy", clip_max_weight=clip_max_weight)
        cost_ope = evaluate_policy_ope(events, _policy, metric="cost", clip_max_weight=clip_max_weight)
        lat_ope = evaluate_policy_ope(events, _policy, metric="latency", clip_max_weight=clip_max_weight)

        dr_acc = max(1e-6, min(1.0, acc_ope.dr))
        dr_cdca_s = cost_ope.dr / dr_acc
        dr_cdca_f = (cost_ope.dr + (1.0 - dr_acc) * error_cost_usd) / dr_acc

        ora_cdca_s: Optional[float] = None
        ora_cdca_f: Optional[float] = None
        if acc_ope.oracle is not None and cost_ope.oracle is not None and acc_ope.oracle > 0.0:
            ora_cdca_s = cost_ope.oracle / acc_ope.oracle
            ora_cdca_f = (cost_ope.oracle + (1.0 - acc_ope.oracle) * error_cost_usd) / acc_ope.oracle

        points.append(
            ThresholdSweepPoint(
                threshold_tau=float(tau),
                escalation_rate=esc_rate,
                accuracy_ope=acc_ope,
                cost_ope=cost_ope,
                latency_ope=lat_ope,
                dr_cdca_serve_usd=dr_cdca_s,
                dr_cdca_full_usd=dr_cdca_f,
                oracle_cdca_serve_usd=ora_cdca_s,
                oracle_cdca_full_usd=ora_cdca_f,
            )
        )
    return points


def minimum_exploration_rate_for_ci_width(
    target_half_width: float,
    n_logged: int,
    residual_std: float = 0.25,
    z_crit: float = 1.959963984540054,
) -> float:
    """Analytic lower bound on exploration propensity epsilon needed for target DR CI half-width.

    When evaluating a policy that shifts a fraction of traffic onto a rarely-explored action
    with logging propensity epsilon, the variance of the DR correction term scales as:
        Var_DR ~ residual_std^2 / (n_logged * epsilon)
    Setting z_crit * sqrt(Var_DR) <= target_half_width yields:
        epsilon_min = (z_crit^2 * residual_std^2) / (n_logged * target_half_width^2)
    """
    if target_half_width <= 0.0 or n_logged <= 0 or residual_std <= 0.0:
        raise ValueError("target_half_width, n_logged, and residual_std must be positive")
    eps = (z_crit * z_crit * residual_std * residual_std) / (
        n_logged * target_half_width * target_half_width
    )
    return min(0.5, float(eps))
