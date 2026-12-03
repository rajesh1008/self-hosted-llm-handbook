"""Cost-per-correct-answer economics, retry chains, and two-tier cascade maths.

Implements the first-principles economic core of Framework 7 (The Model Size
Ladder) for Unit 33 of *The Self-Hosted LLM Handbook*:

    C_correct = C_call / p_pass + C_error * (1 - p_pass) / p_pass

along with closed-form break-even error costs, verifier-gated retry chains
with correlated retry pass rates, and two-tier escalation cascades separating
true-positive failure capture (d_1) from false-positive over-escalation (alpha_1).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TokenPriceCard:
    """Per-million-token pricing in USD for a model tier or serving endpoint."""

    name: str
    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float  # reasoning tokens bill at the output rate

    def call_cost_usd(
        self,
        mean_input_tokens: float,
        cached_prefix_tokens: float,
        cache_hit_rate: float,
        mean_output_tokens: float,
        mean_reasoning_tokens: float = 0.0,
    ) -> float:
        """Return direct inference cost C_call (USD) for one model attempt."""
        if mean_input_tokens < 0 or mean_output_tokens < 0 or mean_reasoning_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        if not (0.0 <= cache_hit_rate <= 1.0):
            raise ValueError("cache_hit_rate must lie in [0, 1].")
        eff_cached = min(mean_input_tokens, max(0.0, cached_prefix_tokens)) * cache_hit_rate
        uncached = max(0.0, mean_input_tokens - eff_cached)
        gen = mean_output_tokens + mean_reasoning_tokens
        return (
            (uncached * self.input_usd_per_mtok)
            + (eff_cached * self.cached_input_usd_per_mtok)
            + (gen * self.output_usd_per_mtok)
        ) / 1_000_000.0


@dataclass(frozen=True)
class SingleTierResult:
    """Exact cost-per-correct-answer decomposition for a single model tier."""

    c_call_usd: float
    p_pass: float
    c_error_usd: float
    compute_component_usd: float  # C_call / p_pass
    error_component_usd: float  # C_error * (1 - p_pass) / p_pass
    c_correct_usd: float  # compute_component + error_component
    expected_cost_per_attempt_usd: float  # C_call + C_error * (1 - p_pass)
    error_cost_share: float  # error_component / c_correct


@dataclass(frozen=True)
class RetryChainResult:
    """Verifier-gated retry chain economics over K maximum attempts."""

    max_attempts: int
    p_first: float
    p_retry: float
    verifier_recall: float
    p_pass_total: float
    p_silent_error: float
    p_exhausted_error: float
    expected_attempts: float
    expected_direct_cost_usd: float
    expected_error_cost_usd: float
    c_correct_usd: float
    p95_latency_ms: float
    mean_latency_ms: float


@dataclass(frozen=True)
class CascadeResult:
    """Two-tier router/cascade economics (Tier 1 -> gate -> Tier 2 escalation)."""

    tier1_name: str
    tier2_name: str
    escalation_rate: float
    true_escalation_share: float
    false_escalation_share: float
    p_pass_cascade: float
    p_silent_error: float
    p_tier2_residual_error: float
    direct_cost_per_attempt_usd: float
    error_cost_per_attempt_usd: float
    c_correct_usd: float
    mean_latency_ms: float
    p95_latency_ms: float


def compute_cost_per_correct(
    c_call_usd: float,
    p_pass: float,
    c_error_usd: float,
) -> SingleTierResult:
    """Compute C_correct = C_call / p_pass + C_error * (1 - p_pass) / p_pass.

    Parameters
    ----------
    c_call_usd:
        Direct inference cost of one attempt (USD, >= 0).
    p_pass:
        Measured first-pass accuracy / task pass probability in (0, 1].
    c_error_usd:
        Expected downstream business cost of one uncaught failure (USD, >= 0).
    """
    if c_call_usd < 0.0:
        raise ValueError("c_call_usd must be non-negative.")
    if c_error_usd < 0.0:
        raise ValueError("c_error_usd must be non-negative.")
    if not (0.0 < p_pass <= 1.0):
        raise ValueError("p_pass must lie in (0, 1].")

    compute_comp = c_call_usd / p_pass
    error_comp = c_error_usd * (1.0 - p_pass) / p_pass
    c_correct = compute_comp + error_comp
    per_attempt = c_call_usd + c_error_usd * (1.0 - p_pass)
    err_share = (error_comp / c_correct) if c_correct > 0.0 else 0.0
    return SingleTierResult(
        c_call_usd=c_call_usd,
        p_pass=p_pass,
        c_error_usd=c_error_usd,
        compute_component_usd=compute_comp,
        error_component_usd=error_comp,
        c_correct_usd=c_correct,
        expected_cost_per_attempt_usd=per_attempt,
        error_cost_share=err_share,
    )


def breakeven_error_cost(
    c_call_cheap: float,
    p_cheap: float,
    c_call_strong: float,
    p_strong: float,
) -> float:
    """Return C_error* (USD) where a cheaper tier ties a stronger tier on C_correct.

    Derivation:
        C_call_A / p_A + C* (1 - p_A) / p_A = C_call_B / p_B + C* (1 - p_B) / p_B
        => C* = (p_A * C_call_B - p_B * C_call_A) / (p_B - p_A)

    For C_error < C_error*, the cheaper tier wins; for C_error > C_error*,
    the stronger tier wins. Returns 0.0 if the stronger tier already has lower
    compute cost per correct answer (dominates at all error costs), or math.inf
    if the cheaper tier has accuracy >= the stronger tier and lower call cost.
    """
    if not (0.0 < p_cheap <= 1.0 and 0.0 < p_strong <= 1.0):
        raise ValueError("Accuracies must lie in (0, 1].")
    if c_call_cheap < 0.0 or c_call_strong < 0.0:
        raise ValueError("Call costs must be non-negative.")

    if math.isclose(p_strong, p_cheap, abs_tol=1e-12):
        return math.inf if c_call_cheap <= c_call_strong else 0.0
    if p_cheap > p_strong:
        # "Cheap" tier is actually more accurate too
        if c_call_cheap / p_cheap <= c_call_strong / p_strong:
            return math.inf
        # Otherwise cheap tier is more accurate AND pricier per pass (inverted roles)
        return max(0.0, (p_strong * c_call_cheap - p_cheap * c_call_strong) / (p_cheap - p_strong))

    raw = (p_cheap * c_call_strong - p_strong * c_call_cheap) / (p_strong - p_cheap)
    return max(0.0, raw)


def breakeven_accuracy_for_cheap_tier(
    c_call_cheap: float,
    c_call_strong: float,
    p_strong: float,
    c_error_usd: float,
) -> float:
    """Minimum pass probability p_cheap* needed for the cheap tier to match the strong tier.

    From (C_cheap + C_error) / p_cheap - C_error = (C_strong + C_error) / p_strong - C_error:
        p_cheap* = p_strong * (C_cheap + C_error) / (C_strong + C_error)
    """
    if not (0.0 < p_strong <= 1.0):
        raise ValueError("p_strong must lie in (0, 1].")
    if c_call_cheap < 0.0 or c_call_strong < 0.0 or c_error_usd < 0.0:
        raise ValueError("Costs must be non-negative.")
    denom = c_call_strong + c_error_usd
    if denom == 0.0:
        return p_strong
    return min(1.0, max(0.0, p_strong * (c_call_cheap + c_error_usd) / denom))


def compute_retry_chain(
    c_call_usd: float,
    p_first: float,
    c_error_usd: float,
    max_attempts: int = 2,
    verifier_recall: float = 0.85,
    p_retry: Optional[float] = None,
    c_verifier_usd: float = 0.0,
    c_error_exhausted_usd: Optional[float] = None,
    latency_ms: float = 250.0,
    verifier_latency_ms: float = 5.0,
) -> RetryChainResult:
    """Evaluate a verifier-gated retry loop up to `max_attempts` total attempts.

    Models correlated retries (`p_retry <= p_first`) because inputs that fail
    attempt 1 are structurally harder than average inputs, and distinguishes
    silent errors escaping the verifier (`(1 - p_first) * (1 - d)`) from
    detected errors that exhaust all retry attempts.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    if not (0.0 < p_first <= 1.0):
        raise ValueError("p_first must lie in (0, 1].")
    if not (0.0 <= verifier_recall <= 1.0):
        raise ValueError("verifier_recall must lie in [0, 1].")
    if c_call_usd < 0.0 or c_error_usd < 0.0 or c_verifier_usd < 0.0:
        raise ValueError("Costs must be non-negative.")

    pr = (0.55 * p_first) if p_retry is None else p_retry
    if not (0.0 <= pr <= 1.0):
        raise ValueError("p_retry must lie in [0, 1].")

    c_exh = c_error_usd if c_error_exhausted_usd is None else c_error_exhausted_usd
    if c_exh < 0.0:
        raise ValueError("c_error_exhausted_usd must be non-negative.")

    if max_attempts == 1:
        p_pass_tot = p_first
        p_silent = (1.0 - p_first) * (1.0 - verifier_recall)
        p_exh = (1.0 - p_first) * verifier_recall
        e_att = 1.0
    else:
        k_extra = max_attempts - 1
        fail_all_retries = (1.0 - pr) ** k_extra
        p_pass_tot = p_first + (1.0 - p_first) * verifier_recall * (1.0 - fail_all_retries)
        p_silent = (1.0 - p_first) * (1.0 - verifier_recall)
        p_exh = (1.0 - p_first) * verifier_recall * fail_all_retries
        if pr > 0.0:
            geom = (1.0 - fail_all_retries) / pr
        else:
            geom = float(k_extra)
        e_att = 1.0 + (1.0 - p_first) * verifier_recall * geom

    direct = e_att * (c_call_usd + c_verifier_usd)
    err_cost = p_silent * c_error_usd + p_exh * c_exh
    c_correct = (direct + err_cost) / p_pass_tot

    # Exact discrete distribution of attempt count for P95 latency
    attempt_cost_ms = latency_ms + verifier_latency_ms
    mean_lat = e_att * attempt_cost_ms
    cdf = p_first + p_silent
    p95_att = 1
    if cdf < 0.95 and max_attempts > 1:
        for att in range(2, max_attempts + 1):
            if att < max_attempts:
                prob_stop_here = (1.0 - p_first) * verifier_recall * ((1.0 - pr) ** (att - 2)) * pr
            else:
                prob_stop_here = (1.0 - p_first) * verifier_recall * ((1.0 - pr) ** (att - 2))
            cdf += prob_stop_here
            p95_att = att
            if cdf >= 0.95 - 1e-12:
                break
    p95_lat = p95_att * attempt_cost_ms

    return RetryChainResult(
        max_attempts=max_attempts,
        p_first=p_first,
        p_retry=pr,
        verifier_recall=verifier_recall,
        p_pass_total=p_pass_tot,
        p_silent_error=p_silent,
        p_exhausted_error=p_exh,
        expected_attempts=e_att,
        expected_direct_cost_usd=direct,
        expected_error_cost_usd=err_cost,
        c_correct_usd=c_correct,
        p95_latency_ms=p95_lat,
        mean_latency_ms=mean_lat,
    )


def compute_cascade_economics(
    tier1_name: str,
    c_call_1: float,
    p_1: float,
    latency_1_ms: float,
    tier2_name: str,
    c_call_2: float,
    p_2_on_fail: float,
    latency_2_ms: float,
    c_error_usd: float,
    gate_recall_on_fail: float,
    gate_false_escalation: float,
    c_gate_usd: float = 0.0,
    gate_latency_ms: float = 5.0,
    p_2_on_pass: Optional[float] = None,
) -> CascadeResult:
    """Compute exact cost per correct answer and latency for a two-tier cascade.

    Every request runs Tier 1 and the confidence/schema gate.
    - True-positive escalations: `(1 - p_1) * d_1`
    - False-positive escalations: `p_1 * alpha_1`
    - Total escalation rate: `e = (1 - p_1) * d_1 + p_1 * alpha_1`
    - Silent errors escaping Tier 1: `(1 - p_1) * (1 - d_1)`
    """
    for val, label in [
        (p_1, "p_1"),
        (p_2_on_fail, "p_2_on_fail"),
        (gate_recall_on_fail, "gate_recall_on_fail"),
        (gate_false_escalation, "gate_false_escalation"),
    ]:
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{label} must lie in [0, 1].")
    if c_call_1 < 0.0 or c_call_2 < 0.0 or c_error_usd < 0.0 or c_gate_usd < 0.0:
        raise ValueError("Costs must be non-negative.")

    p2_pass = max(p_2_on_fail, 0.995) if p_2_on_pass is None else p_2_on_pass
    if not (0.0 <= p2_pass <= 1.0):
        raise ValueError("p_2_on_pass must lie in [0, 1].")

    true_esc = (1.0 - p_1) * gate_recall_on_fail
    false_esc = p_1 * gate_false_escalation
    esc_rate = true_esc + false_esc

    p_accept_t1_ok = p_1 * (1.0 - gate_false_escalation)
    p_silent_err = (1.0 - p_1) * (1.0 - gate_recall_on_fail)
    p_t2_ok = false_esc * p2_pass + true_esc * p_2_on_fail
    p_t2_err = false_esc * (1.0 - p2_pass) + true_esc * (1.0 - p_2_on_fail)

    p_pass_tot = p_accept_t1_ok + p_t2_ok
    if p_pass_tot <= 0.0:
        raise ValueError("Cascade total pass probability must be strictly positive.")

    direct_cost = c_call_1 + c_gate_usd + esc_rate * c_call_2
    err_cost = (p_silent_err + p_t2_err) * c_error_usd
    c_correct = (direct_cost + err_cost) / p_pass_tot

    mean_lat = latency_1_ms + gate_latency_ms + esc_rate * latency_2_ms
    # If more than 5% of traffic escalates, the 95th percentile request pays both tiers sequentially.
    p95_lat = (
        latency_1_ms + gate_latency_ms + latency_2_ms
        if esc_rate >= 0.05
        else latency_1_ms + gate_latency_ms
    )

    return CascadeResult(
        tier1_name=tier1_name,
        tier2_name=tier2_name,
        escalation_rate=esc_rate,
        true_escalation_share=true_esc,
        false_escalation_share=false_esc,
        p_pass_cascade=p_pass_tot,
        p_silent_error=p_silent_err,
        p_tier2_residual_error=p_t2_err,
        direct_cost_per_attempt_usd=direct_cost,
        error_cost_per_attempt_usd=err_cost,
        c_correct_usd=c_correct,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
    )


def error_cost_sweep(
    tiers: List[Tuple[str, float, float]],
    error_costs_usd: List[float],
) -> List[Dict[str, object]]:
    """Sweep C_error across a set of (tier_name, c_call_usd, p_pass) tuples."""
    rows: List[Dict[str, object]] = []
    for c_err in error_costs_usd:
        tier_costs: Dict[str, float] = {}
        for name, c_call, p_pass in tiers:
            res = compute_cost_per_correct(c_call, p_pass, c_err)
            tier_costs[name] = round(res.c_correct_usd, 6)
        winner = min(tier_costs, key=tier_costs.get)  # type: ignore[arg-type]
        rows.append(
            {
                "c_error_usd": c_err,
                "winner": winner,
                "tier_c_correct_usd": tier_costs,
            }
        )
    return rows
