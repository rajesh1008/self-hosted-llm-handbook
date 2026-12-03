"""Retry-storm amplification mathematics, decorrelated jitter, and retry budgets.

Derives the exact fixed-point amplification equation for overloaded inference fleets
(including nested multi-layer retries and GPU goodput-degradation metastability),
implements AWS-style decorrelated jitter backoff, enforces a sliding-window fleet
retry budget, and simulates 120-second overload-and-recovery incidents.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple


class BackoffStrategy(str, Enum):
    """Retry delay schedules compared in Unit 68."""

    IMMEDIATE = "immediate"
    FIXED = "fixed"
    EXPONENTIAL_NO_JITTER = "exponential_no_jitter"
    FULL_JITTER = "full_jitter"
    DECORRELATED_JITTER = "decorrelated_jitter"


def nested_retry_effective_attempts(retries_per_layer: List[int]) -> Tuple[int, int]:
    """Compute total attempts and effective retries across stacked retry layers.

    If layer i performs up to R_i retries (R_i + 1 attempts), stacking L layers
    multiplies attempts: A_total = prod(R_i + 1), R_effective = A_total - 1.
    """
    if not retries_per_layer:
        return (1, 0)
    total_attempts = 1
    for r in retries_per_layer:
        if r < 0:
            raise ValueError("retries must be non-negative")
        total_attempts *= (r + 1)
    return (total_attempts, total_attempts - 1)


def fixed_point_retry_amplification(
    overload_ratio_rho0: float,
    max_retries: int,
    *,
    intrinsic_error_rate: float = 0.0,
    thrash_penalty_alpha: float = 0.0,
    retry_budget_fraction: Optional[float] = None,
) -> Dict[str, float]:
    """Solve the steady-state fixed point of an overloaded retrying fleet.

    Let rho_0 = lambda_0 / C_nominal be the baseline offered load relative to
    healthy capacity C_nominal, and rho_eff = lambda_eff / C_nominal be the
    total offered load including retries.

    Under overload, effective capacity degrades with wasted prefill/KV work:
        C_eff(rho_eff) = C_nominal / (1 + alpha * max(0, rho_eff - 1))
    Failure probability per attempt is:
        p(rho_eff) = 1 - (1 - p_0) * min(1, C_eff(rho_eff) / (rho_eff * C_nominal))
    Expected attempts per original request with up to R retries:
        A(p) = (1 - p^(R+1)) / (1 - p)   (with A(1) = R + 1)
    With a fleet-wide retry budget beta (fraction of primary requests), the
    retry multiplier is capped at (1 + beta):
        M = min(A(p), 1 + beta)   if beta is not None else A(p)
    Fixed point satisfies:
        rho_eff = rho_0 * M(rho_eff).

    Special exact closed form when p_0 = 0, alpha = 0, beta = None, rho_0 > 1:
        p* = (1 - 1 / rho_0) ** (1 / (R + 1))
        rho_eff* = 1 / (1 - p*)
        amplification M* = rho_eff* / rho_0.
    """
    if overload_ratio_rho0 <= 0:
        raise ValueError("overload_ratio_rho0 must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    if not (0.0 <= intrinsic_error_rate < 1.0):
        raise ValueError("intrinsic_error_rate must lie in [0, 1)")
    if thrash_penalty_alpha < 0:
        raise ValueError("thrash_penalty_alpha must be >= 0")
    if retry_budget_fraction is not None and retry_budget_fraction < 0:
        raise ValueError("retry_budget_fraction must be >= 0")

    def eval_state(rho_eff: float) -> Tuple[float, float, float, float]:
        c_eff_ratio = 1.0 / (1.0 + thrash_penalty_alpha * max(0.0, rho_eff - 1.0))
        accept_prob = min(1.0, c_eff_ratio / rho_eff)
        p_fail = 1.0 - (1.0 - intrinsic_error_rate) * accept_prob
        if p_fail >= 1.0 - 1e-12:
            attempts = float(max_retries + 1)
        elif p_fail <= 1e-12:
            attempts = 1.0
        else:
            attempts = (1.0 - (p_fail ** (max_retries + 1))) / (1.0 - p_fail)
        if retry_budget_fraction is not None:
            attempts = min(attempts, 1.0 + retry_budget_fraction)
        return p_fail, attempts, c_eff_ratio, accept_prob

    # Exact closed-form check for the canonical case
    if (
        intrinsic_error_rate == 0.0
        and thrash_penalty_alpha == 0.0
        and retry_budget_fraction is None
        and overload_ratio_rho0 > 1.0
    ):
        p_star = (1.0 - 1.0 / overload_ratio_rho0) ** (1.0 / (max_retries + 1))
        rho_star = 1.0 / (1.0 - p_star)
        amp_star = rho_star / overload_ratio_rho0
        goodput_ratio = rho_star * (1.0 - p_star)  # = 1.0 when alpha=0 and p0=0
        return {
            "rho_0": overload_ratio_rho0,
            "max_retries": float(max_retries),
            "rho_eff": rho_star,
            "amplification_factor": amp_star,
            "attempt_failure_prob": p_star,
            "effective_capacity_ratio": 1.0,
            "goodput_ratio_of_capacity": goodput_ratio,
            "request_success_prob": 1.0 - (p_star ** (max_retries + 1)),
        }

    # General fixed-point solver via monotone bracketed bisection on g(rho) = rho - rho_0 * M(rho)
    # Since M(rho) is non-decreasing in rho and bounded in [1, R+1], find the largest
    # equilibrium (worst-case congested branch) if multiple exist under thrashing.
    lo = overload_ratio_rho0
    hi = overload_ratio_rho0 * (max_retries + 1) + 1e-6

    # Check if high-load congested fixed point exists by scanning downward from hi
    def g(rho: float) -> float:
        _, mult, _, _ = eval_state(rho)
        return rho - overload_ratio_rho0 * mult

    # Sample grid to catch metastable high-congestion root if thrash_penalty_alpha > 0
    grid_n = 200
    bracket: Optional[Tuple[float, float]] = None
    prev_x = hi
    prev_g = g(hi)
    for i in range(1, grid_n + 1):
        cur_x = hi - (hi - lo) * (i / grid_n)
        cur_g = g(cur_x)
        if prev_g >= 0.0 and cur_g <= 0.0:
            bracket = (cur_x, prev_x)
            break
        prev_x, prev_g = cur_x, cur_g

    if bracket is None:
        rho_star = lo
    else:
        a, b = bracket
        for _ in range(80):
            mid = 0.5 * (a + b)
            if g(mid) >= 0.0:
                b = mid
            else:
                a = mid
        rho_star = 0.5 * (a + b)

    p_fail, mult, c_eff_ratio, _ = eval_state(rho_star)
    goodput_ratio = rho_star * (1.0 - p_fail)
    # Effective request-level success probability
    if retry_budget_fraction is not None and mult < ((1.0 - p_fail ** (max_retries + 1)) / max(1e-12, 1.0 - p_fail)):
        req_success = min(1.0, goodput_ratio / overload_ratio_rho0)
    else:
        req_success = 1.0 - (p_fail ** (max_retries + 1))

    return {
        "rho_0": overload_ratio_rho0,
        "max_retries": float(max_retries),
        "rho_eff": rho_star,
        "amplification_factor": rho_star / overload_ratio_rho0,
        "attempt_failure_prob": p_fail,
        "effective_capacity_ratio": c_eff_ratio,
        "goodput_ratio_of_capacity": goodput_ratio,
        "request_success_prob": req_success,
    }


def compute_backoff_ms(
    strategy: BackoffStrategy,
    attempt: int,
    *,
    base_ms: float = 200.0,
    cap_ms: float = 10_000.0,
    prev_sleep_ms: Optional[float] = None,
    rng: Optional[random.Random] = None,
) -> float:
    """Compute retry delay in milliseconds for attempt >= 1 (first retry = 1)."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if base_ms <= 0 or cap_ms < base_ms:
        raise ValueError("invalid backoff bounds")
    r = rng if rng is not None else random.Random(0)

    if strategy == BackoffStrategy.IMMEDIATE:
        return 0.0
    if strategy == BackoffStrategy.FIXED:
        return min(cap_ms, base_ms)
    exp_ceiling = min(cap_ms, base_ms * (2 ** (attempt - 1)))
    if strategy == BackoffStrategy.EXPONENTIAL_NO_JITTER:
        return exp_ceiling
    if strategy == BackoffStrategy.FULL_JITTER:
        return r.uniform(0.0, exp_ceiling)
    if strategy == BackoffStrategy.DECORRELATED_JITTER:
        prev = base_ms if prev_sleep_ms is None else max(base_ms, prev_sleep_ms)
        return min(cap_ms, r.uniform(base_ms, prev * 3.0))
    raise ValueError(f"unsupported strategy: {strategy}")


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Sliding-window fleet retry budget configuration."""

    window_s: float = 10.0
    max_retry_ratio: float = 0.10
    min_retries_per_window: int = 3

    def __post_init__(self) -> None:
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")
        if not (0.0 <= self.max_retry_ratio <= 1.0):
            raise ValueError("max_retry_ratio must lie in [0, 1]")
        if self.min_retries_per_window < 0:
            raise ValueError("min_retries_per_window must be >= 0")


class RetryBudget:
    """Sliding-window token/ratio retry budget preventing fleet retry storms.

    Guarantees that total admitted retries within any window of duration
    `window_s` never exceed `max(min_retries_per_window, floor(max_retry_ratio * primary_count))`.
    """

    def __init__(self, config: Optional[RetryBudgetConfig] = None) -> None:
        self.config = config or RetryBudgetConfig()
        self._primaries: Deque[float] = deque()
        self._retries: Deque[float] = deque()

    def _evict(self, now_s: float) -> None:
        cutoff = now_s - self.config.window_s
        while self._primaries and self._primaries[0] < cutoff:
            self._primaries.popleft()
        while self._retries and self._retries[0] < cutoff:
            self._retries.popleft()

    def record_primary(self, now_s: float) -> None:
        """Record an original (non-retry) request arrival."""
        self._evict(now_s)
        self._primaries.append(now_s)

    def try_consume_retry(self, now_s: float) -> bool:
        """Attempt to acquire budget for one retry; returns False if exhausted."""
        self._evict(now_s)
        allowance = max(
            self.config.min_retries_per_window,
            int(math.floor(self.config.max_retry_ratio * len(self._primaries))),
        )
        if len(self._retries) < allowance:
            self._retries.append(now_s)
            return True
        return False

    def utilisation(self, now_s: float) -> Dict[str, float]:
        """Return current sliding-window primary count, retry count, and ratio."""
        self._evict(now_s)
        p = len(self._primaries)
        r = len(self._retries)
        allowance = max(
            self.config.min_retries_per_window,
            int(math.floor(self.config.max_retry_ratio * p)),
        )
        return {
            "primary_count": float(p),
            "retry_count": float(r),
            "allowance": float(allowance),
            "retry_ratio": (r / p) if p > 0 else 0.0,
        }


@dataclass(frozen=True)
class RetryStormResult:
    """Time-series summary of a simulated overload-and-recovery episode."""

    label: str
    strategy: str
    max_retries: int
    retry_budget_ratio: Optional[float]
    peak_offered_rps: float
    peak_amplification_vs_primary: float
    shock_mean_goodput_rps: float
    shock_success_rate: float
    recovery_time_s: float
    metastable_collapse: bool
    time_s: List[int]
    primary_rps: List[float]
    offered_rps: List[float]
    goodput_rps: List[float]
    capacity_rps: List[float]


def simulate_retry_storm(
    *,
    label: str,
    strategy: BackoffStrategy,
    max_retries: int,
    retry_budget_ratio: Optional[float] = None,
    baseline_rps: float = 30.0,
    healthy_capacity_rps: float = 40.0,
    shock_primary_rps: float = 36.0,
    shock_capacity_rps: float = 30.0,
    thrash_penalty_alpha: float = 0.25,
    total_seconds: int = 120,
    shock_start_s: int = 30,
    shock_end_s: int = 75,
    base_backoff_ms: float = 500.0,
    cap_backoff_ms: float = 8_000.0,
    seed: int = 20261203,
) -> RetryStormResult:
    """Discrete 1-second simulation of overload + GPU thrashing + recovery.

    Models a 120-second episode:
    - [0, shock_start_s): normal load (30 req/s on 40 req/s capacity).
    - [shock_start_s, shock_end_s): 20% overload shock (36 req/s on 30 req/s
      capacity—e.g. a single-node failure during a traffic surge).
    - [shock_end_s, total_seconds): traffic and capacity return to normal
      (30 req/s on 40 req/s); measures whether retry backlog causes metastable
      collapse or recovers cleanly.
    """
    rng = random.Random(seed)
    budget = (
        RetryBudget(RetryBudgetConfig(window_s=10.0, max_retry_ratio=retry_budget_ratio, min_retries_per_window=2))
        if retry_budget_ratio is not None
        else None
    )

    # Scheduled retries keyed by target integer second -> list of (attempt_num, prev_sleep_ms)
    scheduled_retries: Dict[int, List[Tuple[int, float]]] = {}

    time_series: List[int] = []
    primary_series: List[float] = []
    offered_series: List[float] = []
    goodput_series: List[float] = []
    cap_series: List[float] = []

    shock_primaries_total = 0
    shock_goodput_total = 0.0

    for t in range(total_seconds):
        in_shock = shock_start_s <= t < shock_end_s
        p_rps = int(round(shock_primary_rps if in_shock else baseline_rps))
        nom_cap = shock_capacity_rps if in_shock else healthy_capacity_rps

        if budget is not None:
            for _ in range(p_rps):
                budget.record_primary(float(t))

        due_retries = scheduled_retries.pop(t, [])
        # Build list of (is_retry, attempt_num, prev_sleep_ms)
        batch: List[Tuple[bool, int, float]] = [(False, 0, base_backoff_ms)] * p_rps
        batch.extend((True, att, prev_ms) for (att, prev_ms) in due_retries)

        offered = len(batch)
        rho_eff = offered / nom_cap if nom_cap > 0 else 10.0
        # GPU KV-cache/timeout thrashing reduces effective goodput capacity when rho_eff > 1
        eff_cap = nom_cap / (1.0 + thrash_penalty_alpha * max(0.0, rho_eff - 1.0))
        accept_prob = min(1.0, eff_cap / offered) if offered > 0 else 1.0

        # Deterministic expected successes + exact failed items re-queued
        successes = int(round(offered * accept_prob))
        successes = min(offered, max(0, successes))
        failures = offered - successes

        if in_shock:
            shock_primaries_total += p_rps
            shock_goodput_total += successes

        # Select which items failed uniformly (shuffle deterministically)
        if failures > 0:
            rng.shuffle(batch)
            failed_items = batch[:failures]
            for _, att, prev_ms in failed_items:
                next_att = att + 1
                if next_att > max_retries:
                    continue
                if budget is not None and not budget.try_consume_retry(float(t)):
                    continue
                delay_ms = compute_backoff_ms(
                    strategy,
                    next_att,
                    base_ms=base_backoff_ms,
                    cap_ms=cap_backoff_ms,
                    prev_sleep_ms=prev_ms,
                    rng=rng,
                )
                # Minimum 1-second tick advance for retries so immediate retries hit next tick
                tick_offset = max(1, int(math.ceil(delay_ms / 1000.0))) if delay_ms > 0 else 1
                target_t = t + tick_offset
                if target_t < total_seconds:
                    scheduled_retries.setdefault(target_t, []).append((next_att, max(base_backoff_ms, delay_ms)))

        time_series.append(t)
        primary_series.append(float(p_rps))
        offered_series.append(float(offered))
        goodput_series.append(float(successes))
        cap_series.append(round(eff_cap, 3))

    shock_slice = slice(shock_start_s, shock_end_s)
    peak_offered = max(offered_series[shock_start_s:])
    peak_amp = max(
        o / p for o, p in zip(offered_series[shock_start_s:], primary_series[shock_start_s:]) if p > 0
    )
    shock_mean_goodput = sum(goodput_series[shock_slice]) / max(1, shock_end_s - shock_start_s)
    shock_success_rate = shock_goodput_total / max(1, shock_primaries_total)

    # Recovery time: first second >= shock_end_s where offered <= 1.05 * baseline_rps
    # AND stays recovered for at least 5 consecutive seconds.
    recovery_time = float(total_seconds - shock_end_s)
    metastable = True
    for t in range(shock_end_s, total_seconds - 4):
        if all(offered_series[k] <= 1.05 * baseline_rps for k in range(t, t + 5)):
            recovery_time = float(t - shock_end_s)
            metastable = False
            break

    return RetryStormResult(
        label=label,
        strategy=strategy.value,
        max_retries=max_retries,
        retry_budget_ratio=retry_budget_ratio,
        peak_offered_rps=round(peak_offered, 2),
        peak_amplification_vs_primary=round(peak_amp, 3),
        shock_mean_goodput_rps=round(shock_mean_goodput, 2),
        shock_success_rate=round(shock_success_rate, 4),
        recovery_time_s=recovery_time,
        metastable_collapse=metastable,
        time_s=time_series,
        primary_rps=primary_series,
        offered_rps=offered_series,
        goodput_rps=goodput_series,
        capacity_rps=cap_series,
    )
