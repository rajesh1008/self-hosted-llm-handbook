"""Business-driver demand forecasting and seasonal PAR decomposition for LLM capacity planning.

All running-case parameters for Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health
Data GmbH are synthetic planning assumptions anchored to the book's case ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class HardwareServiceProfile:
    """SLO-bounded serving throughput and memory ceiling for one GPU replica.

    Attributes:
        name: Human-readable hardware + model profile name.
        prefill_tok_per_s: Sustained uncached prefill throughput at SLO (tokens/s per GPU).
        cached_tok_per_s: Effective service rate for KV-cache prefix hits (tokens/s per GPU).
        decode_tok_per_s: Sustained batched decode throughput at TPOT SLO (tokens/s per GPU).
        rho_max: Latency-knee utilisation ceiling (e.g., 0.78 interactive, 0.90 batch).
        vram_gb: Decimal GB of GPU memory per device (e.g., 80.0 GB for H100 80 GB).
        weights_gb: Model weight footprint per GPU in decimal GB.
        kv_gb_per_req: Active KV cache per concurrent request in decimal GB.
        max_concurrent_reqs: Memory-bounded maximum concurrent sequences per GPU.
    """

    name: str
    prefill_tok_per_s: float
    cached_tok_per_s: float
    decode_tok_per_s: float
    rho_max: float
    vram_gb: float = 80.0
    weights_gb: float = 31.0
    kv_gb_per_req: float = 0.85
    max_concurrent_reqs: int = 48

    def __post_init__(self) -> None:
        if self.prefill_tok_per_s <= 0 or self.decode_tok_per_s <= 0 or self.cached_tok_per_s <= 0:
            raise ValueError("Service rates must be strictly positive.")
        if not (0.0 < self.rho_max <= 1.0):
            raise ValueError("rho_max must lie in (0, 1].")
        if self.weights_gb >= self.vram_gb:
            raise ValueError("Model weights cannot exceed GPU memory.")

    def gpu_seconds_for_tokens(
        self,
        uncached_input_tokens: float,
        cached_input_tokens: float,
        output_and_reasoning_tokens: float,
    ) -> Tuple[float, float, float]:
        """Return (prefill_gpu_s, decode_gpu_s, total_gpu_s) before rho_max headroom."""
        prefill_s = (
            uncached_input_tokens / self.prefill_tok_per_s
            + cached_input_tokens / self.cached_tok_per_s
        )
        decode_s = output_and_reasoning_tokens / self.decode_tok_per_s
        return prefill_s, decode_s, prefill_s + decode_s

    def slo_bounded_gpu_equivalents(
        self,
        uncached_input_tokens: float,
        cached_input_tokens: float,
        output_and_reasoning_tokens: float,
        period_seconds: float,
    ) -> float:
        """Convert token volume over period_seconds into SLO-bounded GPU-equivalents."""
        if period_seconds <= 0:
            raise ValueError("period_seconds must be strictly positive.")
        _, _, total_gpu_s = self.gpu_seconds_for_tokens(
            uncached_input_tokens, cached_input_tokens, output_and_reasoning_tokens
        )
        return total_gpu_s / (period_seconds * self.rho_max)


@dataclass(frozen=True)
class WorkloadDriverSpec:
    """Business-driver specification for a single self-hosted LLM workload."""

    name: str
    driver_name: str
    initial_driver_units: float
    monthly_driver_growth: float
    calls_per_driver_unit: float
    mean_input_tokens: float
    cacheable_prefix_tokens: float
    cache_hit_rate: float
    mean_output_tokens: float
    mean_reasoning_tokens: float
    retry_and_overhead_mult: float
    diurnal_peak_mult: float
    weekday_mult: float
    month_end_mult: float
    month_end_start_day: int = 25
    launch_month: int = 1
    ramp_midpoint_month: float | None = None
    ramp_steepness: float = 1.25
    is_interactive: bool = True

    def __post_init__(self) -> None:
        if self.initial_driver_units < 0 or self.calls_per_driver_unit < 0:
            raise ValueError("Driver units and calls per unit must be non-negative.")
        if not (0.0 <= self.cache_hit_rate <= 1.0):
            raise ValueError("cache_hit_rate must lie in [0, 1].")
        if self.retry_and_overhead_mult < 1.0:
            raise ValueError("retry_and_overhead_mult must be >= 1.0.")


def logistic_ramp(
    month: int,
    launch_month: int,
    midpoint_month: float | None,
    steepness: float = 1.25,
    ceiling: float = 1.0,
) -> float:
    """Compute product adoption fraction in [0, ceiling] using a logistic S-curve.

    Before launch_month, adoption is strictly 0.0. If midpoint_month is None, adoption
    is immediately at ceiling from launch_month onward (established workload).
    """
    if month < launch_month:
        return 0.0
    if midpoint_month is None:
        return float(ceiling)
    z = steepness * (float(month) - float(midpoint_month))
    # Clamp exponent for numerical stability.
    z = max(-40.0, min(40.0, z))
    return float(ceiling / (1.0 + math.exp(-z)))


@dataclass(frozen=True)
class WorkloadMonthForecast:
    """Monthly demand breakdown for a single workload."""

    month: int
    workload: str
    driver_units: float
    adoption_fraction: float
    total_calls: float
    uncached_input_tokens: float
    cached_input_tokens: float
    output_and_reasoning_tokens: float
    prefill_gpu_hours: float
    decode_gpu_hours: float
    raw_mean_gpus: float
    slo_mean_gpus: float


def compute_workload_month(
    spec: WorkloadDriverSpec,
    hw: HardwareServiceProfile,
    month: int,
    hours_per_month: float = 730.0,
) -> WorkloadMonthForecast:
    """Project one workload's token demand and GPU-equivalents for a given 1-indexed month."""
    if month < 1:
        raise ValueError("month must be >= 1.")
    adoption = logistic_ramp(
        month=month,
        launch_month=spec.launch_month,
        midpoint_month=spec.ramp_midpoint_month,
        steepness=spec.ramp_steepness,
    )
    driver_units = spec.initial_driver_units * ((1.0 + spec.monthly_driver_growth) ** (month - 1))
    total_calls = driver_units * adoption * spec.calls_per_driver_unit * spec.retry_and_overhead_mult

    cached_per_call = min(spec.mean_input_tokens, spec.cacheable_prefix_tokens) * spec.cache_hit_rate
    uncached_per_call = max(0.0, spec.mean_input_tokens - cached_per_call)
    out_per_call = spec.mean_output_tokens + spec.mean_reasoning_tokens

    uncached_in = total_calls * uncached_per_call
    cached_in = total_calls * cached_per_call
    out_total = total_calls * out_per_call

    prefill_s, decode_s, total_s = hw.gpu_seconds_for_tokens(uncached_in, cached_in, out_total)
    period_s = hours_per_month * 3600.0
    raw_mean_gpus = total_s / period_s
    slo_mean_gpus = total_s / (period_s * hw.rho_max)

    return WorkloadMonthForecast(
        month=month,
        workload=spec.name,
        driver_units=driver_units,
        adoption_fraction=adoption,
        total_calls=total_calls,
        uncached_input_tokens=uncached_in,
        cached_input_tokens=cached_in,
        output_and_reasoning_tokens=out_total,
        prefill_gpu_hours=prefill_s / 3600.0,
        decode_gpu_hours=decode_s / 3600.0,
        raw_mean_gpus=raw_mean_gpus,
        slo_mean_gpus=slo_mean_gpus,
    )


def build_diurnal_curve_24h(peak_mult: float = 2.25) -> np.ndarray:
    """Build a normalised 24-hour diurnal curve (mean = 1.0) with specified peak multiplier.

    Reflects India (IST) + EU overlap business-hour demand: overnight trough (00:00–06:00),
    morning ramp (07:00–11:00), midday/EU-overlap plateau (12:00–17:00), evening taper.
    """
    if peak_mult < 1.0:
        raise ValueError("peak_mult must be >= 1.0.")
    # Base dimensionless shape (24 hours, local Pune/Bengaluru IST clock).
    raw = np.array(
        [
            0.22, 0.18, 0.16, 0.15, 0.16, 0.20,  # 00:00-05:00 overnight batch & US tail
            0.35, 0.62, 0.95, 1.35, 1.65, 1.85,  # 06:00-11:00 India morning ramp
            2.05, 2.25, 2.35, 2.30, 2.10, 1.75,  # 12:00-17:00 India + EU overlap peak
            1.30, 0.95, 0.72, 0.55, 0.40, 0.28,  # 18:00-23:00 evening taper
        ],
        dtype=float,
    )
    raw = raw / raw.mean()
    # Linearly blend between flat (1.0) and raw shape to hit the requested peak_mult exactly,
    # provided peak_mult <= raw.max(). If peak_mult > raw.max(), sharpen with a power exponent.
    max_raw = float(raw.max())
    if abs(peak_mult - 1.0) < 1e-12:
        return np.ones(24, dtype=float)
    if peak_mult <= max_raw:
        alpha = (peak_mult - 1.0) / (max_raw - 1.0)
        curve = 1.0 + alpha * (raw - 1.0)
    else:
        # Solve for exponent p > 1 via bisection so (raw**p / mean(raw**p)).max() == peak_mult.
        lo, hi = 1.0, 12.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cand = raw ** mid
            cand /= cand.mean()
            if float(cand.max()) < peak_mult:
                lo = mid
            else:
                hi = mid
        curve = raw ** hi
        curve /= curve.mean()
    return curve


def synthesize_hourly_demand_profile(
    mean_gpus: float,
    diurnal_peak_mult: float = 2.25,
    weekend_ratio: float = 0.28,
    month_end_mult: float = 1.75,
    month_end_start_day: int = 25,
    stochastic_sigma: float = 0.08,
    days: int = 30,
    seed: int = 202701,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate a deterministic hourly GPU-equivalent demand trace and its PAR decomposition.

    Each seasonal factor (diurnal, day-of-week, month-end) is normalised to unit mean across
    the month so that multiplicative compounding preserves the monthly mean demand while
    accurately modelling phase-aligned peaks.
    """
    if mean_gpus < 0:
        raise ValueError("mean_gpus must be non-negative.")
    if days < 1:
        raise ValueError("days must be >= 1.")

    diurnal = build_diurnal_curve_24h(diurnal_peak_mult)
    # Day-of-week factor: 5 weekdays at 1.0, 2 weekend days at weekend_ratio, normalised to mean 1.
    dow_raw = np.array([1.0 if (d % 7) < 5 else weekend_ratio for d in range(days)], dtype=float)
    dow_factor = dow_raw / dow_raw.mean()

    # Month-end surge: days >= month_end_start_day (1-indexed) get month_end_mult, normalised to mean 1.
    me_raw = np.array(
        [month_end_mult if (d + 1) >= month_end_start_day else 1.0 for d in range(days)],
        dtype=float,
    )
    me_factor = me_raw / me_raw.mean()

    # Tile across all hours of the month (days * 24).
    total_hours = days * 24
    hourly_det = np.empty(total_hours, dtype=float)
    for d in range(days):
        hourly_det[d * 24 : (d + 1) * 24] = diurnal * dow_factor[d] * me_factor[d]
    # Re-normalise deterministic seasonal envelope to exact mean 1.0 (handles slight dow/me overlap).
    hourly_det /= hourly_det.mean()

    rng = np.random.default_rng(seed)
    if stochastic_sigma > 0:
        # Mean-1 lognormal multiplicative noise.
        noise = rng.lognormal(mean=-0.5 * stochastic_sigma**2, sigma=stochastic_sigma, size=total_hours)
        noise /= noise.mean()
    else:
        noise = np.ones(total_hours, dtype=float)

    demand = mean_gpus * hourly_det * noise
    emp_mean = float(demand.mean()) if mean_gpus > 0 else 0.0

    par_diurnal = float(diurnal.max())
    par_dow = float(dow_factor.max())
    par_me = float(me_factor.max())
    par_noise_p99 = float(np.percentile(noise, 99))
    par_compound_det = par_diurnal * par_dow * par_me

    stats = {
        "mean_gpus": emp_mean,
        "p50_gpus": float(np.percentile(demand, 50)),
        "p90_gpus": float(np.percentile(demand, 90)),
        "p95_gpus": float(np.percentile(demand, 95)),
        "p99_gpus": float(np.percentile(demand, 99)),
        "max_gpus": float(demand.max()) if total_hours > 0 else 0.0,
        "par_diurnal": par_diurnal,
        "par_dow": par_dow,
        "par_month_end": par_me,
        "par_noise_p99": par_noise_p99,
        "par_compound_deterministic": par_compound_det,
        "par_compound_with_p99_noise": par_compound_det * par_noise_p99,
        "par_empirical_p99": float(np.percentile(demand, 99) / emp_mean) if emp_mean > 0 else 0.0,
        "par_empirical_max": float(demand.max() / emp_mean) if emp_mean > 0 else 0.0,
    }
    return demand, stats


def naive_linear_extrapolation(
    historical_months: Sequence[float],
    historical_values: Sequence[float],
    forecast_months: Sequence[float],
) -> List[float]:
    """Ordinary least squares linear extrapolation from historical observations."""
    if len(historical_months) < 2 or len(historical_months) != len(historical_values):
        raise ValueError("Need at least two matching (month, value) observations.")
    x = np.asarray(historical_months, dtype=float)
    y = np.asarray(historical_values, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    return [float(max(0.0, intercept + slope * m)) for m in forecast_months]


def default_h100_31b_profile() -> HardwareServiceProfile:
    """Planning profile for one H100 80 GB SXM serving 31B–70B class FP8/MXFP4 at interactive SLO.

    Calibrated for mixed dense-VLM (Gemma 4 31B FP8 vision) and reasoning (gpt-oss-120b MXFP4)
    serving at strict interactive SLOs (TTFT <= 800 ms, TPOT <= 35 ms):
    - Sustained uncached prefill: 11,500 tok/s per GPU (including VLM vision-encoder overhead)
    - Cached prefix hit rate: 115,000 tok/s per GPU
    - Batched decode at SLO: 1,100 tok/s per GPU (~28 concurrent sequences at ~39 tok/s each)
    - Queueing latency-knee utilisation ceiling: rho_max = 0.78
    """
    return HardwareServiceProfile(
        name="H100-80GB-FP8-Mixed-SLO",
        prefill_tok_per_s=11_500.0,
        cached_tok_per_s=115_000.0,
        decode_tok_per_s=1_100.0,
        rho_max=0.78,
        vram_gb=80.0,
        weights_gb=31.0,
        kv_gb_per_req=0.90,
        max_concurrent_reqs=48,
    )


def build_saffron_2027_drivers() -> List[WorkloadDriverSpec]:
    """Synthetic 2027 business-driver plan for Saffron Ledger Services' self-hosted GPU fleet.

    Continues directly from the October 2026 case ledger (five eligible internal workloads
    migrating to self-hosted open-weight models, plus the two Chapter 6 2027 client-facing
    products: 'saffron_ask_portal' and 'erp_extraction_api', which ramp along logistic
    S-curves during Q1–Q2 2027 as enterprise clients onboard). Contract review remains on
    the EU-processed frontier API (+ ADR-0002 standby); coding assistant stays on developer
    MacBook Pro M5 Pro/Max laptops + frontier overflow.
    """
    return [
        WorkloadDriverSpec(
            name="invoice_extraction",
            driver_name="enterprise_clients",
            initial_driver_units=320.0,       # 320 accounting clients x 5,000 multi-page invoices = 1.6M/mo in Jan
            monthly_driver_growth=0.040,      # +4.0%/mo organic enterprise client & invoice volume growth
            calls_per_driver_unit=5_000.0,
            mean_input_tokens=4_500.0,        # 1,800 text + 2,700 multi-page VLM image-patch tokens (3 pages)
            cacheable_prefix_tokens=600.0,
            cache_hit_rate=0.70,
            mean_output_tokens=280.0,
            mean_reasoning_tokens=0.0,
            retry_and_overhead_mult=1.06,
            diurnal_peak_mult=2.20,
            weekday_mult=1.28,
            month_end_mult=1.65,
            month_end_start_day=25,
            launch_month=1,
            ramp_midpoint_month=None,
        ),
        WorkloadDriverSpec(
            name="tax_notice_triage",
            driver_name="enterprise_clients",
            initial_driver_units=320.0,       # 320 clients x 1,750 notices = 560k/mo in Jan
            monthly_driver_growth=0.035,
            calls_per_driver_unit=1_750.0,
            mean_input_tokens=1_250.0,        # English/Hindi/Marathi tokenizer fertility (~1.14x, Ch 7)
            cacheable_prefix_tokens=500.0,
            cache_hit_rate=0.60,
            mean_output_tokens=35.0,
            mean_reasoning_tokens=512.0,      # Ch 14 triage v2 capped reasoning budget at 512 tokens
            retry_and_overhead_mult=1.04,
            diurnal_peak_mult=2.35,
            weekday_mult=1.30,
            month_end_mult=2.20,              # Case ledger explicit x2.2 month-end spike from day 25
            month_end_start_day=25,
            launch_month=1,
            ramp_midpoint_month=None,
        ),
        WorkloadDriverSpec(
            name="knowledge_assistant",
            driver_name="internal_staff",
            initial_driver_units=900.0,       # 900 staff x 300 queries/mo = 270k/mo in Jan
            monthly_driver_growth=0.030,
            calls_per_driver_unit=300.0,
            mean_input_tokens=9_500.0,
            cacheable_prefix_tokens=3_500.0,
            cache_hit_rate=0.55,
            mean_output_tokens=480.0,
            mean_reasoning_tokens=720.0,
            retry_and_overhead_mult=1.12,     # 12% staging evaluation replay per case ledger
            diurnal_peak_mult=2.45,
            weekday_mult=1.35,
            month_end_mult=1.35,
            month_end_start_day=25,
            launch_month=1,
            ramp_midpoint_month=None,
        ),
        WorkloadDriverSpec(
            name="email_and_meetings",
            driver_name="internal_staff",
            initial_driver_units=900.0,       # Combined email_drafting + meeting_summaries
            monthly_driver_growth=0.025,
            calls_per_driver_unit=180.0,
            mean_input_tokens=5_200.0,
            cacheable_prefix_tokens=650.0,
            cache_hit_rate=0.45,
            mean_output_tokens=450.0,
            mean_reasoning_tokens=0.0,
            retry_and_overhead_mult=1.12,
            diurnal_peak_mult=2.20,
            weekday_mult=1.32,
            month_end_mult=1.25,
            month_end_start_day=25,
            launch_month=1,
            ramp_midpoint_month=None,
        ),
        WorkloadDriverSpec(
            name="saffron_ask_portal",
            driver_name="client_portal_users",
            initial_driver_units=3_800.0,     # Ch 6 case fact: 3,800 client portal users at launch
            monthly_driver_growth=0.065,      # Client seat expansion across India/EU/US accounts
            calls_per_driver_unit=520.0,      # Multi-turn compliance Q&A turns per active user/mo
            mean_input_tokens=7_200.0,
            cacheable_prefix_tokens=3_400.0,
            cache_hit_rate=0.65,
            mean_output_tokens=420.0,
            mean_reasoning_tokens=480.0,
            retry_and_overhead_mult=1.08,
            diurnal_peak_mult=2.40,
            weekday_mult=1.30,
            month_end_mult=1.85,
            month_end_start_day=25,
            launch_month=2,                   # Launches Feb 2027; steep S-curve inflection in Month 4
            ramp_midpoint_month=3.4,
            ramp_steepness=1.65,
        ),
        WorkloadDriverSpec(
            name="erp_extraction_api",
            driver_name="erp_integrated_clients",
            initial_driver_units=135.0,       # Ch 6 ERP extraction API enterprise client connectors
            monthly_driver_growth=0.080,
            calls_per_driver_unit=48_000.0,   # High-volume automated ERP invoice/ledger documents/client
            mean_input_tokens=3_800.0,
            cacheable_prefix_tokens=1_000.0,
            cache_hit_rate=0.75,
            mean_output_tokens=340.0,
            mean_reasoning_tokens=0.0,
            retry_and_overhead_mult=1.05,
            diurnal_peak_mult=2.10,
            weekday_mult=1.24,
            month_end_mult=1.95,              # Heavy month-end ERP close batching
            month_end_start_day=25,
            launch_month=3,                   # Launches Mar 2027; hits full stride Months 4–6
            ramp_midpoint_month=3.9,
            ramp_steepness=1.55,
        ),
    ]


def forecast_portfolio_12m(
    specs: Sequence[WorkloadDriverSpec],
    hw: HardwareServiceProfile,
    months: int = 12,
    hours_per_month: float = 730.0,
    base_seed: int = 202700,
) -> List[Dict[str, object]]:
    """Forecast monthly portfolio token totals, GPU-equivalents, and hourly traces."""
    results: List[Dict[str, object]] = []
    for m in range(1, months + 1):
        wl_rows = [compute_workload_month(s, hw, m, hours_per_month=hours_per_month) for s in specs]
        total_slo_gpus = sum(r.slo_mean_gpus for r in wl_rows)
        total_raw_gpus = sum(r.raw_mean_gpus for r in wl_rows)
        total_uncached_in = sum(r.uncached_input_tokens for r in wl_rows)
        total_cached_in = sum(r.cached_input_tokens for r in wl_rows)
        total_out = sum(r.output_and_reasoning_tokens for r in wl_rows)
        total_calls = sum(r.total_calls for r in wl_rows)

        # Demand-weighted seasonal multipliers across active workloads.
        if total_slo_gpus > 0:
            w_diurnal = sum(r.slo_mean_gpus * s.diurnal_peak_mult for r, s in zip(wl_rows, specs)) / total_slo_gpus
            w_me = sum(r.slo_mean_gpus * s.month_end_mult for r, s in zip(wl_rows, specs)) / total_slo_gpus
        else:
            w_diurnal, w_me = 2.2, 1.5

        hourly_trace, par_stats = synthesize_hourly_demand_profile(
            mean_gpus=total_slo_gpus,
            diurnal_peak_mult=w_diurnal,
            weekend_ratio=0.28,
            month_end_mult=w_me,
            month_end_start_day=25,
            stochastic_sigma=0.08,
            days=30,
            seed=base_seed + m,
        )

        results.append(
            {
                "month": m,
                "workloads": wl_rows,
                "total_calls": total_calls,
                "uncached_input_tokens": total_uncached_in,
                "cached_input_tokens": total_cached_in,
                "output_and_reasoning_tokens": total_out,
                "total_tokens": total_uncached_in + total_cached_in + total_out,
                "raw_mean_gpus": total_raw_gpus,
                "slo_mean_gpus": total_slo_gpus,
                "weighted_diurnal_peak": w_diurnal,
                "weighted_month_end_mult": w_me,
                "hourly_demand": hourly_trace,
                "par_stats": par_stats,
            }
        )
    return results
