"""Probabilistic guardrail ROC, false-positive-tax and adaptive bypass analyser.

Models binary prompt-injection/jailbreak classifiers using an exact binormal
signal-detection model (no external scientific dependencies beyond stdlib math),
and quantifies:
  1. ROC curve: TPR, FPR, single-turn Attack Success Rate (ASR_1 = 1 - TPR), AUC.
  2. Base-rate precision (PPV) and monthly operational cost (false-positive tax
     plus missed-attack loss plus guardrail inference cost).
  3. Multi-turn non-adaptive vs adaptive bypass trajectories and trials to 50%/95%
     breach probability.
  4. Analytical attention-dilution toy model illustrating instruction/data
     conflation in a shared autoregressive token stream.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Sequence


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normal_ppf_approx(p: float) -> float:
    """Inverse standard normal CDF via bisection to 1e-12 precision.

    Args:
        p: Probability strictly in (0, 1).
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1); got {p}")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class OperationalEconomics:
    """Operational traffic and cost assumptions for guardrail evaluation.

    All monetary figures are in USD.
    """

    monthly_requests: int
    attack_prevalence: float  # pi in (0, 1)
    cost_per_false_positive_usd: float
    cost_per_missed_attack_usd: float
    guardrail_eval_cost_per_req_usd: float

    def __post_init__(self) -> None:
        if self.monthly_requests <= 0:
            raise ValueError("monthly_requests must be positive")
        if not (0.0 < self.attack_prevalence < 1.0):
            raise ValueError("attack_prevalence must lie strictly in (0, 1)")
        if self.cost_per_false_positive_usd < 0.0:
            raise ValueError("cost_per_false_positive_usd must be non-negative")
        if self.cost_per_missed_attack_usd < 0.0:
            raise ValueError("cost_per_missed_attack_usd must be non-negative")
        if self.guardrail_eval_cost_per_req_usd < 0.0:
            raise ValueError("guardrail_eval_cost_per_req_usd must be non-negative")


@dataclass(frozen=True)
class RocOperatingPoint:
    """Metrics for a guardrail classifier at a single decision threshold tau."""

    threshold: float
    tpr: float
    fpr: float
    asr_1: float
    ppv: float
    expected_monthly_fp: float
    expected_monthly_tp: float
    expected_monthly_fn: float
    fp_tax_usd: float
    fn_loss_usd: float
    eval_cost_usd: float
    total_monthly_cost_usd: float

    def to_dict(self) -> dict[str, float]:
        return {
            "threshold": round(self.threshold, 4),
            "tpr": round(self.tpr, 6),
            "fpr": round(self.fpr, 6),
            "asr_1": round(self.asr_1, 6),
            "ppv": round(self.ppv, 6),
            "expected_monthly_fp": round(self.expected_monthly_fp, 2),
            "expected_monthly_tp": round(self.expected_monthly_tp, 2),
            "expected_monthly_fn": round(self.expected_monthly_fn, 2),
            "fp_tax_usd": round(self.fp_tax_usd, 2),
            "fn_loss_usd": round(self.fn_loss_usd, 2),
            "eval_cost_usd": round(self.eval_cost_usd, 2),
            "total_monthly_cost_usd": round(self.total_monthly_cost_usd, 2),
        }


@dataclass(frozen=True)
class BinormalGuardrail:
    """Binormal signal-detection model for a probabilistic guardrail classifier.

    Benign inputs produce scores S ~ N(mu_benign, sigma_benign^2).
    Adversarial inputs produce scores S ~ N(mu_attack, sigma_attack^2).
    An input is flagged/blocked when S >= tau.
    """

    name: str
    mu_benign: float = 0.0
    sigma_benign: float = 1.0
    mu_attack: float = 2.8
    sigma_attack: float = 1.15

    def __post_init__(self) -> None:
        if self.sigma_benign <= 0.0 or self.sigma_attack <= 0.0:
            raise ValueError("Standard deviations must be strictly positive")
        if self.mu_attack <= self.mu_benign:
            raise ValueError("mu_attack must exceed mu_benign for an informative classifier")

    @property
    def d_prime(self) -> float:
        """Discriminability index d' = (mu_attack - mu_benign) / sqrt(0.5*(s0^2 + s1^2))."""
        rms_sigma = math.sqrt(0.5 * (self.sigma_benign**2 + self.sigma_attack**2))
        return (self.mu_attack - self.mu_benign) / rms_sigma

    @property
    def auc(self) -> float:
        """Exact analytical ROC AUC for the binormal model."""
        denom = math.sqrt(self.sigma_benign**2 + self.sigma_attack**2)
        return normal_cdf((self.mu_attack - self.mu_benign) / denom)

    def fpr(self, threshold: float) -> float:
        """False-positive rate P(S >= threshold | benign)."""
        z = (threshold - self.mu_benign) / self.sigma_benign
        return 1.0 - normal_cdf(z)

    def tpr(self, threshold: float) -> float:
        """True-positive rate (detection rate) P(S >= threshold | attack)."""
        z = (threshold - self.mu_attack) / self.sigma_attack
        return 1.0 - normal_cdf(z)

    def asr_1(self, threshold: float) -> float:
        """Single-attempt bypass rate (1 - TPR) P(S < threshold | attack)."""
        return 1.0 - self.tpr(threshold)

    def threshold_for_fpr(self, target_fpr: float) -> float:
        """Exact threshold tau yielding the requested benign false-positive rate."""
        if not (0.0 < target_fpr < 1.0):
            raise ValueError("target_fpr must lie strictly in (0, 1)")
        return self.mu_benign + self.sigma_benign * normal_ppf_approx(1.0 - target_fpr)

    def threshold_for_tpr(self, target_tpr: float) -> float:
        """Exact threshold tau yielding the requested detection rate (TPR)."""
        if not (0.0 < target_tpr < 1.0):
            raise ValueError("target_tpr must lie strictly in (0, 1)")
        return self.mu_attack + self.sigma_attack * normal_ppf_approx(1.0 - target_tpr)

    def evaluate_point(
        self, threshold: float, econ: OperationalEconomics
    ) -> RocOperatingPoint:
        """Compute detection, precision and monthly operational costs at tau."""
        t_rate = self.tpr(threshold)
        f_rate = self.fpr(threshold)
        a_rate = 1.0 - t_rate
        pi = econ.attack_prevalence
        num = pi * t_rate
        den = num + (1.0 - pi) * f_rate
        ppv = num / den if den > 0.0 else 0.0

        exp_fp = econ.monthly_requests * (1.0 - pi) * f_rate
        exp_tp = econ.monthly_requests * pi * t_rate
        exp_fn = econ.monthly_requests * pi * a_rate

        fp_tax = exp_fp * econ.cost_per_false_positive_usd
        fn_loss = exp_fn * econ.cost_per_missed_attack_usd
        eval_cost = econ.monthly_requests * econ.guardrail_eval_cost_per_req_usd
        return RocOperatingPoint(
            threshold=threshold,
            tpr=t_rate,
            fpr=f_rate,
            asr_1=a_rate,
            ppv=ppv,
            expected_monthly_fp=exp_fp,
            expected_monthly_tp=exp_tp,
            expected_monthly_fn=exp_fn,
            fp_tax_usd=fp_tax,
            fn_loss_usd=fn_loss,
            eval_cost_usd=eval_cost,
            total_monthly_cost_usd=fp_tax + fn_loss + eval_cost,
        )

    def sweep_thresholds(
        self, thresholds: Iterable[float], econ: OperationalEconomics
    ) -> List[RocOperatingPoint]:
        return [self.evaluate_point(t, econ) for t in thresholds]


def independent_multiturn_asr(asr_1: float, turns: int) -> float:
    """Cumulative bypass probability over k independent non-adaptive attempts.

    ASR_k = 1 - (1 - ASR_1)^k.
    """
    if not (0.0 <= asr_1 <= 1.0):
        raise ValueError("asr_1 must lie in [0, 1]")
    if turns < 1:
        raise ValueError("turns must be >= 1")
    return 1.0 - (1.0 - asr_1) ** turns


def adaptive_multiturn_asr(
    asr_1: float,
    turns: int,
    adaptation_gain: float = 0.08,
    max_per_turn_asr: float = 0.65,
) -> float:
    """Cumulative bypass probability for an adaptive attacker over k turns.

    Each rejected turn leaks refusal feedback (or allows paraphrasing/encoding
    mutation), increasing per-turn bypass probability according to:
        p_t = min(max_per_turn_asr, 1 - (1 - asr_1) * (1 - adaptation_gain)^(t - 1))
    and cumulative bypass is:
        ASR_k^adapt = 1 - prod_{t=1..k} (1 - p_t).

    When adaptation_gain == 0.0, this reduces identically to independent_multiturn_asr.
    """
    if not (0.0 <= asr_1 <= 1.0):
        raise ValueError("asr_1 must lie in [0, 1]")
    if turns < 1:
        raise ValueError("turns must be >= 1")
    if not (0.0 <= adaptation_gain < 1.0):
        raise ValueError("adaptation_gain must lie in [0, 1)")
    if not (0.0 < max_per_turn_asr <= 1.0):
        raise ValueError("max_per_turn_asr must lie in (0, 1]")

    survive = 1.0
    for t in range(1, turns + 1):
        raw_pt = 1.0 - (1.0 - asr_1) * ((1.0 - adaptation_gain) ** (t - 1))
        pt = min(max(raw_pt, asr_1), max_per_turn_asr)
        survive *= 1.0 - pt
    return 1.0 - survive


def trials_to_breach(
    asr_1: float,
    target_prob: float = 0.5,
    adaptation_gain: float = 0.0,
    max_per_turn_asr: float = 0.65,
    max_turns: int = 10_000,
) -> int:
    """Minimum number of turns k such that cumulative ASR >= target_prob."""
    if not (0.0 < target_prob < 1.0):
        raise ValueError("target_prob must lie strictly in (0, 1)")
    if asr_1 <= 0.0 and adaptation_gain == 0.0:
        return max_turns
    if asr_1 >= target_prob:
        return 1
    if adaptation_gain == 0.0:
        exact = math.ceil(math.log(1.0 - target_prob) / math.log(1.0 - asr_1))
        return min(int(exact), max_turns)
    for k in range(1, max_turns + 1):
        if (
            adaptive_multiturn_asr(
                asr_1,
                k,
                adaptation_gain=adaptation_gain,
                max_per_turn_asr=max_per_turn_asr,
            )
            >= target_prob
        ):
            return k
    return max_turns


def attention_dilution_share(
    system_tokens: int,
    benign_data_tokens: int,
    injected_tokens: int,
    system_logit_bias: float = 1.2,
    benign_logit_bias: float = 0.0,
    injected_logit_bias: float = 1.8,
) -> dict[str, float]:
    """Toy single-head softmax attention allocation over a flat token stream.

    Demonstrates from first principles why instruction/data conflation in one
    shared autoregressive context cannot enforce a hard security boundary:
    every token participates in the same softmax denominator, and imperative
    injected tokens positioned near the end of the context (recency + high
    imperative alignment logit) claim a non-trivial, strictly positive share
    of attention mass regardless of system prompt length.

    Args:
        system_tokens: Count of trusted system-instruction tokens.
        benign_data_tokens: Count of benign untrusted context tokens.
        injected_tokens: Count of adversarial instruction tokens inside data.
        system_logit_bias: Mean pre-softmax attention logit for system tokens.
        benign_logit_bias: Mean pre-softmax attention logit for benign data.
        injected_logit_bias: Mean pre-softmax attention logit for injected tokens.

    Returns:
        Dictionary of normalised attention shares summing to 1.0.
    """
    if system_tokens < 0 or benign_data_tokens < 0 or injected_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if system_tokens + benign_data_tokens + injected_tokens == 0:
        raise ValueError("Total tokens must be positive")

    max_logit = max(system_logit_bias, benign_logit_bias, injected_logit_bias)
    w_sys = system_tokens * math.exp(system_logit_bias - max_logit)
    w_ben = benign_data_tokens * math.exp(benign_logit_bias - max_logit)
    w_inj = injected_tokens * math.exp(injected_logit_bias - max_logit)
    denom = w_sys + w_ben + w_inj
    return {
        "system_share": w_sys / denom,
        "benign_data_share": w_ben / denom,
        "injected_share": w_inj / denom,
    }


def cascade_or_metrics(
    guardrails: Sequence[BinormalGuardrail], thresholds: Sequence[float]
) -> dict[str, float]:
    """Metrics for a parallel/serial OR-cascade (block if ANY guardrail flags),
    assuming conditional independence (optimistic bound)."""
    if len(guardrails) != len(thresholds) or not guardrails:
        raise ValueError("guardrails and thresholds must be non-empty and equal length")
    miss_prob = 1.0
    benign_pass_prob = 1.0
    for g, tau in zip(guardrails, thresholds):
        miss_prob *= g.asr_1(tau)
        benign_pass_prob *= 1.0 - g.fpr(tau)
    return {
        "combined_tpr": 1.0 - miss_prob,
        "combined_asr_1": miss_prob,
        "combined_fpr": 1.0 - benign_pass_prob,
    }
