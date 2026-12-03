"""Exact newsvendor and multi-tier GPU capacity portfolio optimiser.

Splits diurnal and seasonal inference demand (interactive SLO-bound sync traffic plus
spot-tolerant async/batch queues) across:
  - 3-year Reserved Instances (R3), sized against structural downside floor with lock-in risk
  - 1-year Reserved Instances (R1), bridging from R3 up to the critical-fractile reserve R*
  - Interruptible Spot / Preemptible GPUs, priced with explicit preemption drain-cost penalty
    and spot-drought spillover probability
  - On-Demand elastic GPUs, absorbing interactive peaks and spot droughts

Provides both closed-form critical-fractile analytical formulas and exact empirical
discrete optimisation over hourly demand series, plus benchmark strategy comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SpotPenaltyModel:
    """Explicit economic model of spot/preemptible GPU interruption costs.

    Every preemption event imposes:
      1. Replacement spin-up spillover onto On-Demand for `replacement_minutes`
      2. Recompute of lost in-flight KV-cache prefills / uncheckpointed batch items
      3. Expected SLA/retry penalty per event (zero for pure batch, high for interactive)
    """

    spot_hourly_usd: float  # nominal spot rental rate per GPU-hour
    on_demand_hourly_usd: float  # spillover rate during replacement or drought
    preemption_rate_per_hour: float  # Poisson hazard lambda (events / GPU-hour)
    replacement_minutes: float  # cold weight load + container warm-up time
    recompute_penalty_usd: float  # wasted prefill/batch GPU-seconds per preemption
    sla_penalty_usd: float = 0.0  # business/retry penalty per preemption
    drought_probability: float = 0.08  # fraction of hours spot capacity is unavailable

    def __post_init__(self) -> None:
        if self.spot_hourly_usd <= 0 or self.on_demand_hourly_usd <= 0:
            raise ValueError("hourly rates must be positive")
        if self.preemption_rate_per_hour < 0:
            raise ValueError("preemption_rate_per_hour must be non-negative")
        if self.replacement_minutes < 0:
            raise ValueError("replacement_minutes must be non-negative")
        if self.recompute_penalty_usd < 0 or self.sla_penalty_usd < 0:
            raise ValueError("penalties must be non-negative")
        if not (0.0 <= self.drought_probability <= 1.0):
            raise ValueError("drought_probability must be in [0, 1]")

    @property
    def drain_cost_per_event_usd(self) -> float:
        """Total dollar cost of a single spot preemption event."""
        replacement_spill = self.on_demand_hourly_usd * (self.replacement_minutes / 60.0)
        return replacement_spill + self.recompute_penalty_usd + self.sla_penalty_usd

    @property
    def effective_spot_hourly_usd(self) -> float:
        """Effective hourly cost while spot is running (base + expected drain penalty)."""
        return self.spot_hourly_usd + self.preemption_rate_per_hour * self.drain_cost_per_event_usd

    @property
    def blended_async_overflow_hourly_usd(self) -> float:
        """Expected hourly cost of async overflow accounting for spot droughts.

        If effective spot exceeds on-demand (e.g. under extreme preemption storms),
        a rational scheduler routes directly to on-demand instead of spot.
        """
        best_spot = min(self.effective_spot_hourly_usd, self.on_demand_hourly_usd)
        return (1.0 - self.drought_probability) * best_spot + self.drought_probability * self.on_demand_hourly_usd

    @property
    def breakeven_preemption_rate_per_hour(self) -> float:
        """Maximum preemption hazard before spot becomes more expensive than on-demand."""
        if self.drain_cost_per_event_usd <= 0:
            return float("inf")
        spread = self.on_demand_hourly_usd - self.spot_hourly_usd
        if spread <= 0:
            return 0.0
        return spread / self.drain_cost_per_event_usd


@dataclass(frozen=True)
class CapacityPricing:
    """Hourly pricing structure for a homogeneous GPU class (e.g. H100 80 GB)."""

    reserved_3yr_usd: float  # lowest rate, highest lock-in
    reserved_1yr_usd: float  # mid rate, 12-month flexibility
    on_demand_usd: float  # elastic rate
    spot_model: SpotPenaltyModel
    three_yr_lockin_risk_premium_usd: float = 0.25  # annualised obsolescence / contraction option cost
    structural_floor_fraction: float = 0.65  # share of R* safe to lock for 3 years

    def __post_init__(self) -> None:
        if not (0 < self.reserved_3yr_usd < self.reserved_1yr_usd < self.on_demand_usd):
            raise ValueError("Require 0 < reserved_3yr_usd < reserved_1yr_usd < on_demand_usd")
        if self.three_yr_lockin_risk_premium_usd < 0:
            raise ValueError("three_yr_lockin_risk_premium_usd must be non-negative")
        if not (0.0 <= self.structural_floor_fraction <= 1.0):
            raise ValueError("structural_floor_fraction must be in [0, 1]")

    @property
    def risk_adjusted_3yr_usd(self) -> float:
        """Effective 3-year hourly rate including hardware-generation obsolescence premium."""
        return self.reserved_3yr_usd + self.three_yr_lockin_risk_premium_usd


@dataclass(frozen=True)
class PortfolioEvaluation:
    """Detailed cost and utilisation outcome of a specific (R3, R1) capacity commitment."""

    strategy_name: str
    reserved_3yr_gpus: int
    reserved_1yr_gpus: int
    total_reserved_gpus: int
    hours: int
    total_demand_gpu_hours: float
    reserved_paid_gpu_hours: float
    reserved_used_gpu_hours: float
    reserved_idle_gpu_hours: float
    spot_gpu_hours: float
    on_demand_gpu_hours: float
    reserved_3yr_cost_usd: float
    reserved_1yr_cost_usd: float
    spot_cost_usd: float
    on_demand_cost_usd: float
    total_cost_usd: float
    blended_hourly_rate_usd: float  # total_cost_usd / total_demand_gpu_hours (cost per DEMANDED GPU-hr)
    paid_hourly_rate_usd: float  # total_cost_usd / total_paid_gpu_hours (cost per PAID GPU-hr)
    reserved_utilisation: float


def critical_fractile_2tier(reserved_rate: float, on_demand_rate: float) -> float:
    """Exact newsvendor critical fractile F(R*) = 1 - c_R / c_OD.

    Adding the R-th reserved GPU reduces expected hourly cost iff P(D > R) > c_R / c_OD,
    so optimal R* is the (1 - c_R / c_OD) quantile of hourly demand.
    """
    if reserved_rate <= 0 or on_demand_rate <= 0:
        raise ValueError("rates must be positive")
    if reserved_rate >= on_demand_rate:
        return 0.0
    return 1.0 - (reserved_rate / on_demand_rate)


def solve_coupled_critical_reserve(
    sync_demand: Sequence[float],
    async_demand: Sequence[float],
    reserved_rate: float,
    on_demand_rate: float,
    async_overflow_rate: float,
) -> tuple[int, float]:
    """Solve exact coupled first-order condition for optimal integer reserved GPUs R*.

    Marginal hourly saving of the k-th reserved GPU (for k = 1, 2, ...):
        MS(k) = c_OD * P(D_sync >= k) + c_async_ov * P(D_sync < k <= D_sync + D_async)
    (Using discrete unit GPUs: GPU k saves c_OD in hours where D_sync >= k, or fractional
    portion when continuous demand crosses [k-1, k].)
    Returns (optimal_R, marginal_saving_at_R_plus_1).
    """
    sync = np.asarray(sync_demand, dtype=float)
    async_d = np.asarray(async_demand, dtype=float)
    if sync.shape != async_d.shape or sync.size == 0:
        raise ValueError("sync_demand and async_demand must be non-empty arrays of identical length")
    if np.any(sync < 0) or np.any(async_d < 0):
        raise ValueError("demands must be non-negative")

    total = sync + async_d
    max_r = int(math.ceil(float(np.max(total))))
    best_r = 0
    next_ms = 0.0
    for k in range(1, max_r + 1):
        # Exact piecewise-linear marginal saving of going from (k-1) to k GPUs
        # Delta sync overflow displaced = clip(D_sync - (k-1), 0, 1)
        # Delta total overflow displaced = clip(D_total - (k-1), 0, 1)
        # Delta async overflow displaced = delta_total - delta_sync
        delta_sync = np.clip(sync - (k - 1), 0.0, 1.0)
        delta_total = np.clip(total - (k - 1), 0.0, 1.0)
        delta_async = delta_total - delta_sync
        ms_k = float(np.mean(on_demand_rate * delta_sync + async_overflow_rate * delta_async))
        if ms_k >= reserved_rate:
            best_r = k
        else:
            next_ms = ms_k
            break
    return best_r, next_ms


def evaluate_portfolio(
    sync_demand: Sequence[float],
    async_demand: Sequence[float],
    reserved_3yr: int,
    reserved_1yr: int,
    pricing: CapacityPricing,
    use_spot_for_async: bool = True,
    strategy_name: str = "custom",
) -> PortfolioEvaluation:
    """Evaluate exact hourly dispatch and monthly cost for a (R3, R1) commitment."""
    if reserved_3yr < 0 or reserved_1yr < 0:
        raise ValueError("reserved GPU counts must be non-negative")
    sync = np.asarray(sync_demand, dtype=float)
    async_d = np.asarray(async_demand, dtype=float)
    if sync.shape != async_d.shape or sync.size == 0:
        raise ValueError("sync_demand and async_demand must be non-empty arrays of identical length")

    hours = int(sync.size)
    r_total = reserved_3yr + reserved_1yr
    total_d = sync + async_d

    # Priority dispatch:
    # 1. Reserved capacity serves latency-strict sync traffic first.
    sync_on_reserved = np.minimum(sync, r_total)
    sync_on_demand = np.maximum(0.0, sync - r_total)

    # 2. Any leftover reserved capacity absorbs async/batch traffic at zero marginal cost.
    spare_reserved = np.maximum(0.0, r_total - sync_on_reserved)
    async_on_reserved = np.minimum(async_d, spare_reserved)
    async_overflow = np.maximum(0.0, async_d - async_on_reserved)

    # 3. Remaining async overflow goes to spot (when enabled & cheaper than OD), subject to drought spillover.
    spot_is_economic = (
        use_spot_for_async
        and pricing.spot_model.effective_spot_hourly_usd < pricing.on_demand_usd
    )
    if spot_is_economic:
        drought = pricing.spot_model.drought_probability
        spot_gpu_hrs = float(np.sum(async_overflow) * (1.0 - drought))
        async_od_hrs = float(np.sum(async_overflow) * drought)
    else:
        spot_gpu_hrs = 0.0
        async_od_hrs = float(np.sum(async_overflow))

    od_gpu_hrs = float(np.sum(sync_on_demand)) + async_od_hrs
    reserved_paid_hrs = float(r_total * hours)
    reserved_used_hrs = float(np.sum(sync_on_reserved + async_on_reserved))
    reserved_idle_hrs = max(0.0, reserved_paid_hrs - reserved_used_hrs)
    total_demand_hrs = float(np.sum(total_d))

    r3_cost = reserved_3yr * hours * pricing.reserved_3yr_usd
    r1_cost = reserved_1yr * hours * pricing.reserved_1yr_usd
    spot_cost = spot_gpu_hrs * pricing.spot_model.effective_spot_hourly_usd
    od_cost = od_gpu_hrs * pricing.on_demand_usd
    total_cost = r3_cost + r1_cost + spot_cost + od_cost

    paid_gpu_hrs = reserved_paid_hrs + spot_gpu_hrs + od_gpu_hrs
    blended_rate = total_cost / total_demand_hrs if total_demand_hrs > 0 else 0.0
    paid_rate = total_cost / paid_gpu_hrs if paid_gpu_hrs > 0 else 0.0
    res_util = reserved_used_hrs / reserved_paid_hrs if reserved_paid_hrs > 0 else 0.0

    return PortfolioEvaluation(
        strategy_name=strategy_name,
        reserved_3yr_gpus=reserved_3yr,
        reserved_1yr_gpus=reserved_1yr,
        total_reserved_gpus=r_total,
        hours=hours,
        total_demand_gpu_hours=round(total_demand_hrs, 2),
        reserved_paid_gpu_hours=round(reserved_paid_hrs, 2),
        reserved_used_gpu_hours=round(reserved_used_hrs, 2),
        reserved_idle_gpu_hours=round(reserved_idle_hrs, 2),
        spot_gpu_hours=round(spot_gpu_hrs, 2),
        on_demand_gpu_hours=round(od_gpu_hrs, 2),
        reserved_3yr_cost_usd=round(r3_cost, 2),
        reserved_1yr_cost_usd=round(r1_cost, 2),
        spot_cost_usd=round(spot_cost, 2),
        on_demand_cost_usd=round(od_cost, 2),
        total_cost_usd=round(total_cost, 2),
        blended_hourly_rate_usd=round(blended_rate, 4),
        paid_hourly_rate_usd=round(paid_rate, 4),
        reserved_utilisation=round(res_util, 4),
    )


def optimise_capacity_portfolio(
    sync_demand: Sequence[float],
    async_demand: Sequence[float],
    pricing: CapacityPricing,
) -> dict[str, PortfolioEvaluation]:
    """Compare four canonical GPU capacity strategies on the same hourly demand series.

    Strategies:
      1. all_on_demand: 0 reserved, no spot (pure cloud elasticity)
      2. peak_reserved_1yr: naive peak-provisioned 1-yr RI (eliminates OD, maximal idle waste)
      3. newsvendor_2tier_no_spot: optimal 1-yr RI + On-Demand using classic critical fractile
      4. optimal_4tier_portfolio: optimal 3-yr RI (structural floor) + 1-yr RI (coupled fractile)
         + Spot (async overflow with drain penalty) + On-Demand (sync peaks & spot droughts)
    """
    sync = np.asarray(sync_demand, dtype=float)
    async_d = np.asarray(async_demand, dtype=float)
    total = sync + async_d
    peak_gpus = int(math.ceil(float(np.max(total))))

    # 1. All On-Demand
    s_od = evaluate_portfolio(
        sync, async_d, 0, 0, pricing, use_spot_for_async=False, strategy_name="all_on_demand"
    )

    # 2. Naive Peak Reserved (1-yr)
    s_peak = evaluate_portfolio(
        sync, async_d, 0, peak_gpus, pricing, use_spot_for_async=False, strategy_name="peak_reserved_1yr"
    )

    # 3. Classic 2-Tier Newsvendor (1-yr RI + On-Demand, no spot)
    r_2tier, _ = solve_coupled_critical_reserve(
        sync,
        async_d,
        reserved_rate=pricing.reserved_1yr_usd,
        on_demand_rate=pricing.on_demand_usd,
        async_overflow_rate=pricing.on_demand_usd,
    )
    s_2tier = evaluate_portfolio(
        sync,
        async_d,
        0,
        r_2tier,
        pricing,
        use_spot_for_async=False,
        strategy_name="newsvendor_2tier_no_spot",
    )

    # 4. Optimal 4-Tier Portfolio (3-yr RI + 1-yr RI + Spot + On-Demand)
    # Total reserved R* solves the coupled critical-fractile equation at the 1-yr RI margin.
    # Structural 3-yr layer R3 is capped by BOTH the structural floor fraction and the risk-adjusted
    # 3-yr critical fractile against the downside demand scenario.
    async_ov_rate = pricing.spot_model.blended_async_overflow_hourly_usd
    r_total_opt, _ = solve_coupled_critical_reserve(
        sync,
        async_d,
        reserved_rate=pricing.reserved_1yr_usd,
        on_demand_rate=pricing.on_demand_usd,
        async_overflow_rate=async_ov_rate,
    )
    # Size 3-yr RI against structural floor (downside demand = structural_floor_fraction * demand)
    # using risk-adjusted 3-yr rate vs 1-yr rate if risk-adjusted 3-yr is cheaper than 1-yr.
    if pricing.risk_adjusted_3yr_usd < pricing.reserved_1yr_usd:
        r3_floor_cap = int(math.floor(r_total_opt * pricing.structural_floor_fraction))
        r3_opt = min(r_total_opt, max(0, r3_floor_cap))
    else:
        r3_opt = 0
    r1_opt = max(0, r_total_opt - r3_opt)

    s_4tier = evaluate_portfolio(
        sync,
        async_d,
        r3_opt,
        r1_opt,
        pricing,
        use_spot_for_async=True,
        strategy_name="optimal_4tier_portfolio",
    )

    return {
        "all_on_demand": s_od,
        "peak_reserved_1yr": s_peak,
        "newsvendor_2tier_no_spot": s_2tier,
        "optimal_4tier_portfolio": s_4tier,
    }


def generate_synthetic_diurnal_demand(
    days: int = 30,
    seed: int = 20261203,
    sync_base: float = 4.5,
    sync_diurnal_amp: float = 5.5,
    async_base: float = 3.0,
    month_end_multiplier: float = 2.2,
    month_end_start_day: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic synthetic hourly GPU demand for a 30-day enterprise month.

    Models:
      - IST business-hour diurnal wave for interactive sync workloads (peak ~10:00-18:00)
      - Weekend trough (55% lower interactive load on Sat/Sun)
      - Month-end compliance & tax-notice spike (2.2x from day 25, matching Saffron Ledger case)
      - Async/batch workload (invoice extraction, meeting summaries) shifted partly off-peak
    """
    rng = np.random.default_rng(seed)
    hours = days * 24
    sync = np.zeros(hours, dtype=float)
    async_d = np.zeros(hours, dtype=float)

    for h in range(hours):
        day = (h // 24) + 1  # 1..days
        hod = h % 24
        dow = (day - 1) % 7  # 0..4 weekday, 5..6 weekend

        # Diurnal business curve peaking at 14:00
        diurnal = 0.5 * (1.0 + math.sin(2.0 * math.pi * (hod - 8.0) / 24.0))
        weekend_factor = 0.45 if dow >= 5 else 1.0
        month_end_factor = month_end_multiplier if day >= month_end_start_day else 1.0

        noise_s = float(rng.normal(0.0, 0.35))
        s_val = (sync_base + sync_diurnal_amp * diurnal) * weekend_factor * (
            1.0 + 0.55 * (month_end_factor - 1.0)
        ) + noise_s
        sync[h] = max(1.0, round(s_val, 3))

        # Async batch queue runs heavier overnight (21:00-06:00) and spikes at month-end
        offpeak_boost = 1.45 if (hod >= 21 or hod <= 6) else 0.75
        noise_a = float(rng.normal(0.0, 0.25))
        a_val = async_base * offpeak_boost * (1.0 + 0.70 * (month_end_factor - 1.0)) + noise_a
        async_d[h] = max(0.5, round(a_val, 3))

    return sync, async_d
