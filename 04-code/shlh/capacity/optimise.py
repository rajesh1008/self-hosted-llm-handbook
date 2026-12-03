"""Critical-fractile (newsvendor) optimisation for reserved-versus-burst GPU capacity.

Derives and evaluates optimal reserved capacity C* under stochastic hourly demand D:
    min_C  J(C) = p_res * C + p_burst * E[(D - C)+]
yielding the first-order optimality condition:
    F_D(C*) = (p_burst - p_res) / p_burst = 1 - p_res / p_burst.

Supports both continuous empirical/analytical solutions and discrete integer-step
optimisation (1-GPU, 2-GPU, 4-GPU, or 8-GPU node granularity), as well as hard burst
caps (B_max) and shortage penalties (p_shortage) for rate-limited or air-gapped estates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence

import numpy as np

from shlh.capacity.forecast import HardwareServiceProfile


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) using math.erf (zero external dependencies)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF Phi^{-1}(p) via Acklam's rational approximation.

    Maximum absolute relative error < 1.15e-9 across (0, 1).
    """
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must lie strictly inside (0, 1).")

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

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return num / den


def critical_fractile(p_res: float, p_burst: float) -> float:
    """Compute the optimal newsvendor critical fractile q* = (p_burst - p_res) / p_burst.

    If p_res >= p_burst, reserving never beats bursting, so q* = 0.0 (reserve nothing).
    """
    if p_res <= 0 or p_burst <= 0:
        raise ValueError("Both p_res and p_burst must be strictly positive.")
    if p_res >= p_burst:
        return 0.0
    return float((p_burst - p_res) / p_burst)


@dataclass(frozen=True)
class HourlyCostBreakdown:
    """Expected hourly economics and operational profile for a given reserved capacity C."""

    reserved_capacity: float
    reserved_cost_hr: float
    burst_cost_hr: float
    shortage_cost_hr: float
    total_cost_hr: float
    mean_demand: float
    mean_reserved_utilisation: float
    burst_share_of_demand: float
    hours_in_burst_pct: float
    hours_in_shortage_pct: float


def expected_hourly_cost(
    capacity: float,
    demand_samples: Sequence[float] | np.ndarray,
    p_res: float,
    p_burst: float,
    burst_cap: float | None = None,
    p_shortage: float | None = None,
) -> HourlyCostBreakdown:
    """Evaluate expected hourly cost J(C) on an empirical hourly demand sample."""
    if capacity < 0:
        raise ValueError("capacity must be non-negative.")
    if p_res <= 0 or p_burst <= 0:
        raise ValueError("Rates must be strictly positive.")
    d = np.asarray(demand_samples, dtype=float)
    if d.size == 0:
        raise ValueError("demand_samples must be non-empty.")

    overflow = np.maximum(0.0, d - capacity)
    if burst_cap is None:
        burst_used = overflow
        shortage = np.zeros_like(overflow)
    else:
        if burst_cap < 0:
            raise ValueError("burst_cap must be non-negative.")
        burst_used = np.minimum(overflow, burst_cap)
        shortage = np.maximum(0.0, overflow - burst_cap)

    p_short = p_shortage if p_shortage is not None else (5.0 * p_burst)
    reserved_cost = p_res * capacity
    burst_cost = p_burst * float(burst_used.mean())
    shortage_cost = p_short * float(shortage.mean())
    total_cost = reserved_cost + burst_cost + shortage_cost

    mean_d = float(d.mean())
    served_by_res = np.minimum(d, capacity)
    util = float(served_by_res.mean() / capacity) if capacity > 0 else 0.0
    burst_share = float(burst_used.mean() / mean_d) if mean_d > 0 else 0.0
    hours_burst_pct = float((overflow > 1e-12).mean() * 100.0)
    hours_short_pct = float((shortage > 1e-12).mean() * 100.0)

    return HourlyCostBreakdown(
        reserved_capacity=float(capacity),
        reserved_cost_hr=reserved_cost,
        burst_cost_hr=burst_cost,
        shortage_cost_hr=shortage_cost,
        total_cost_hr=total_cost,
        mean_demand=mean_d,
        mean_reserved_utilisation=util,
        burst_share_of_demand=burst_share,
        hours_in_burst_pct=hours_burst_pct,
        hours_in_shortage_pct=hours_short_pct,
    )


def optimise_reserved_continuous(
    demand_samples: Sequence[float] | np.ndarray,
    p_res: float,
    p_burst: float,
    burst_cap: float | None = None,
    p_shortage: float | None = None,
) -> Dict[str, object]:
    """Compute the continuous optimal reserved capacity C* and compare against extremes."""
    d = np.asarray(demand_samples, dtype=float)
    q_star = critical_fractile(p_res, p_burst)

    if burst_cap is None:
        c_star = float(np.quantile(d, q_star)) if q_star > 0 else 0.0
    else:
        # With finite burst_cap, J(C) remains convex; find global minimum via dense sorted breakpoints.
        grid = np.unique(
            np.concatenate(
                [
                    np.array([0.0]),
                    d,
                    np.maximum(0.0, d - burst_cap),
                ]
            )
        )
        costs = [
            expected_hourly_cost(float(c), d, p_res, p_burst, burst_cap, p_shortage).total_cost_hr
            for c in grid
        ]
        c_star = float(grid[int(np.argmin(costs))])

    opt = expected_hourly_cost(c_star, d, p_res, p_burst, burst_cap, p_shortage)
    all_burst = expected_hourly_cost(0.0, d, p_res, p_burst, burst_cap, p_shortage)
    peak_c = float(d.max())
    all_peak = expected_hourly_cost(peak_c, d, p_res, p_burst, burst_cap, p_shortage)

    savings_vs_peak_pct = (
        100.0 * (all_peak.total_cost_hr - opt.total_cost_hr) / all_peak.total_cost_hr
        if all_peak.total_cost_hr > 0
        else 0.0
    )
    savings_vs_burst_pct = (
        100.0 * (all_burst.total_cost_hr - opt.total_cost_hr) / all_burst.total_cost_hr
        if all_burst.total_cost_hr > 0
        else 0.0
    )

    return {
        "critical_fractile": q_star,
        "optimal_capacity": c_star,
        "optimal": opt,
        "all_burst": all_burst,
        "all_peak": all_peak,
        "savings_vs_peak_pct": savings_vs_peak_pct,
        "savings_vs_burst_pct": savings_vs_burst_pct,
    }


def optimise_reserved_discrete(
    demand_samples: Sequence[float] | np.ndarray,
    p_res: float,
    p_burst: float,
    step_size: float = 1.0,
    max_capacity: float | None = None,
    burst_cap: float | None = None,
    p_shortage: float | None = None,
) -> Dict[str, object]:
    """Find the globally optimal discrete reserved capacity k * step_size (e.g., 1, 2, 4, or 8 GPUs)."""
    if step_size <= 0:
        raise ValueError("step_size must be strictly positive.")
    d = np.asarray(demand_samples, dtype=float)
    peak = float(d.max())
    upper = max_capacity if max_capacity is not None else (math.ceil(peak / step_size) + 2) * step_size
    n_steps = max(1, int(math.ceil(upper / step_size)))

    curve: List[HourlyCostBreakdown] = []
    for k in range(n_steps + 1):
        c = k * step_size
        curve.append(expected_hourly_cost(c, d, p_res, p_burst, burst_cap, p_shortage))

    best = min(curve, key=lambda row: row.total_cost_hr)
    peak_discrete = math.ceil(peak / step_size) * step_size
    peak_row = expected_hourly_cost(peak_discrete, d, p_res, p_burst, burst_cap, p_shortage)
    zero_row = curve[0]

    return {
        "step_size": float(step_size),
        "critical_fractile": critical_fractile(p_res, p_burst),
        "optimal": best,
        "all_burst": zero_row,
        "peak_discrete": peak_row,
        "savings_vs_peak_pct": (
            100.0 * (peak_row.total_cost_hr - best.total_cost_hr) / peak_row.total_cost_hr
            if peak_row.total_cost_hr > 0
            else 0.0
        ),
        "savings_vs_burst_pct": (
            100.0 * (zero_row.total_cost_hr - best.total_cost_hr) / zero_row.total_cost_hr
            if zero_row.total_cost_hr > 0
            else 0.0
        ),
        "curve": curve,
    }


def lognormal_critical_fractile(
    mean_demand: float,
    cv: float,
    p_res: float,
    p_burst: float,
) -> Dict[str, float]:
    """Closed-form newsvendor optimum for lognormal demand D ~ LogNormal(mu, sigma^2).

    Uses exact partial-expectation identity:
        E[(D - C)+] = E[D] * Phi(d1) - C * Phi(d2),
    where d2 = (mu - ln(C)) / sigma and d1 = d2 + sigma.
    """
    if mean_demand <= 0 or cv <= 0:
        raise ValueError("mean_demand and cv must be strictly positive.")
    q_star = critical_fractile(p_res, p_burst)
    sigma = math.sqrt(math.log(1.0 + cv * cv))
    mu = math.log(mean_demand) - 0.5 * sigma * sigma

    if q_star <= 0.0:
        return {
            "critical_fractile": 0.0,
            "mu": mu,
            "sigma": sigma,
            "optimal_capacity": 0.0,
            "expected_overflow": mean_demand,
            "optimal_cost_hr": p_burst * mean_demand,
            "all_burst_cost_hr": p_burst * mean_demand,
            "savings_vs_burst_pct": 0.0,
        }

    z_q = norm_ppf(q_star)
    c_star = math.exp(mu + sigma * z_q)
    d2 = (mu - math.log(c_star)) / sigma
    d1 = d2 + sigma
    expected_overflow = mean_demand * norm_cdf(d1) - c_star * norm_cdf(d2)
    opt_cost = p_res * c_star + p_burst * expected_overflow
    burst_only_cost = p_burst * mean_demand

    return {
        "critical_fractile": q_star,
        "mu": mu,
        "sigma": sigma,
        "optimal_capacity": c_star,
        "expected_overflow": expected_overflow,
        "optimal_cost_hr": opt_cost,
        "all_burst_cost_hr": burst_only_cost,
        "savings_vs_burst_pct": 100.0 * (burst_only_cost - opt_cost) / burst_only_cost,
    }


def serverless_to_gpu_hour_equivalent(
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
    hw: HardwareServiceProfile,
    uncached_input_share: float,
    output_share: float,
    cached_input_share: float = 0.0,
    cached_usd_per_mtok: float | None = None,
) -> Dict[str, float]:
    """Convert per-million-token serverless API pricing to equivalent USD/GPU-hour.

    Uses the hardware profile's SLO-bounded throughput (incorporating rho_max) so that
    1 GPU-equivalent-hour of self-hosted capacity and 1 GPU-equivalent-hour of serverless
    burst represent the exact same workload token volume.
    """
    total_share = uncached_input_share + cached_input_share + output_share
    if abs(total_share - 1.0) > 1e-6:
        raise ValueError("Token shares must sum to 1.0.")
    if input_usd_per_mtok < 0 or output_usd_per_mtok < 0:
        raise ValueError("Prices must be non-negative.")

    c_price = cached_usd_per_mtok if cached_usd_per_mtok is not None else 0.5 * input_usd_per_mtok
    # Compute GPU-seconds required for 1 million blended tokens at rho_max.
    _, _, raw_gpu_s_per_mtok = hw.gpu_seconds_for_tokens(
        uncached_input_share * 1e6,
        cached_input_share * 1e6,
        output_share * 1e6,
    )
    slo_gpu_s_per_mtok = raw_gpu_s_per_mtok / hw.rho_max
    mtok_per_gpu_hour = 3600.0 / slo_gpu_s_per_mtok

    blended_usd_per_mtok = (
        uncached_input_share * input_usd_per_mtok
        + cached_input_share * c_price
        + output_share * output_usd_per_mtok
    )
    equiv_usd_per_gpu_hr = mtok_per_gpu_hour * blended_usd_per_mtok

    return {
        "mtok_per_gpu_hour_at_slo": mtok_per_gpu_hour,
        "blended_usd_per_mtok": blended_usd_per_mtok,
        "equivalent_usd_per_gpu_hour": equiv_usd_per_gpu_hr,
    }


def sensitivity_sweep(
    demand_samples: Sequence[float] | np.ndarray,
    p_res: float,
    burst_ratios: Sequence[float],
    step_size: float = 1.0,
) -> List[Dict[str, float]]:
    """Sweep burst-to-reserved price ratios p_burst / p_res and compute optimal plans."""
    rows: List[Dict[str, float]] = []
    for ratio in burst_ratios:
        p_burst = p_res * float(ratio)
        cont = optimise_reserved_continuous(demand_samples, p_res, p_burst)
        disc = optimise_reserved_discrete(demand_samples, p_res, p_burst, step_size=step_size)
        opt_d: HourlyCostBreakdown = disc["optimal"]  # type: ignore[assignment]
        rows.append(
            {
                "burst_to_reserved_ratio": float(ratio),
                "p_res": float(p_res),
                "p_burst": p_burst,
                "critical_fractile": float(cont["critical_fractile"]),
                "continuous_c_star": float(cont["optimal_capacity"]),
                "discrete_c_star": opt_d.reserved_capacity,
                "discrete_total_cost_hr": opt_d.total_cost_hr,
                "mean_reserved_utilisation": opt_d.mean_reserved_utilisation,
                "burst_share_of_demand": opt_d.burst_share_of_demand,
                "savings_vs_peak_pct": float(disc["savings_vs_peak_pct"]),
                "savings_vs_burst_pct": float(disc["savings_vs_burst_pct"]),
            }
        )
    return rows
