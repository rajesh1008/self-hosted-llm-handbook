"""N+1 cross-region failover capacity sizing and burst-to-neocloud TCO/SLO analysis.

Models two fundamental multi-region economics and reliability problems:
1. Regional N+1 headroom sizing within a legal residency boundary, including the
   transient post-failover cold-prefix-cache prefill surge.
2. Dedicated idle GPU provisioning vs neocloud GPU bursting for periodic spikes
   (such as Saffron Ledger's month-end tax-notice triage 2.2x surge).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class RegionLoadProfile:
    """Demand and serving parameters for one region inside a residency boundary."""

    region_id: str
    jurisdiction: str
    peak_demand_tps: float
    steady_demand_tps: float
    gpu_unit_tps: float
    normal_util_cap: float = 0.65
    failover_util_cap: float = 0.85
    prefix_cache_hit_rate: float = 0.60


@dataclass(frozen=True)
class FailoverSizingResult:
    """Result of N+1 regional GPU sizing inside a residency zone."""

    jurisdiction: str
    per_region_gpus: Dict[str, int]
    total_gpus: int
    baseline_no_failover_gpus: int
    headroom_gpus: int
    headroom_pct: float
    worst_case_outage_region: str
    surviving_util_steady: float
    cold_cache_multiplier: float
    cold_cache_peak_util: float
    cold_cache_safe: bool


@dataclass(frozen=True)
class BurstEconomicsInput:
    """Parameters comparing dedicated GPU capacity against neocloud bursting."""

    monthly_dedicated_gpu_usd: float
    burst_hourly_gpu_usd: float
    hours_per_month: float = 730.0
    peak_duration_hours: float = 144.0  # e.g., 6 month-end days * 24 h
    burst_gpus_needed: int = 2
    egress_gb_per_month: float = 80.0
    egress_usd_per_gb: float = 0.09
    cold_start_minutes_per_event: float = 8.0
    burst_events_per_month: int = 12
    inr_per_usd: float = 90.0


@dataclass(frozen=True)
class BurstEconomicsResult:
    """TCO comparison and break-even utilisation for burst-to-neocloud."""

    breakeven_utilisation: float
    breakeven_hours_per_month: float
    dedicated_monthly_usd: float
    burst_compute_usd: float
    burst_cold_start_usd: float
    burst_egress_usd: float
    burst_total_monthly_usd: float
    monthly_savings_usd: float
    monthly_savings_inr: float
    effective_burst_hourly_usd: float
    recommendation: str


@dataclass(frozen=True)
class FailoverTimelinePoint:
    """Single minute of a simulated regional outage and traffic failover."""

    minute: int
    phase: str
    surviving_load_tps: float
    effective_prefix_hit_rate: float
    effective_util: float
    estimated_p95_ttft_ms: float
    slo_breached: bool


def cold_cache_prefill_multiplier(
    prefix_cache_hit_rate: float,
    prefill_compute_fraction: float = 0.35,
) -> float:
    """Compute effective cluster load multiplier immediately after failover.

    When traffic shifts to a surviving region whose KV prefix cache is cold for
    the shifted tenants, the uncached prefill work increases by 1 / (1 - h).
    If prefill represents fraction f_p of steady-state GPU compute, total load
    temporarily scales by:

        M_cold = (1 - f_p) + f_p / (1 - h)
    """
    if not (0.0 <= prefix_cache_hit_rate < 1.0):
        raise ValueError("prefix_cache_hit_rate must be in [0, 1)")
    if not (0.0 <= prefill_compute_fraction <= 1.0):
        raise ValueError("prefill_compute_fraction must be in [0, 1]")
    return (1.0 - prefill_compute_fraction) + (
        prefill_compute_fraction / (1.0 - prefix_cache_hit_rate)
    )


def symmetric_n_plus_1_overhead_ratio(
    num_regions: int,
    u_norm: float = 0.65,
    u_fail: float = 0.85,
) -> float:
    """Closed-form fleet overhead fraction for R symmetric active-active regions.

    Without failover, total capacity is D_total / u_norm.
    With N+1 regional failover at emergency ceiling u_fail, each of R regions
    needs C_r >= D_total / ((R - 1) * u_fail), so total capacity is
    max(D_total / u_norm, (R / (R - 1)) * (D_total / u_fail)).

    Returns extra fraction over baseline (>= 0.0).
    """
    if num_regions < 2:
        raise ValueError("num_regions must be >= 2 for N+1 regional failover")
    if not (0.0 < u_norm <= 1.0 and 0.0 < u_fail <= 1.0):
        raise ValueError("utilisation caps must be in (0, 1]")
    ratio = (num_regions / (num_regions - 1.0)) * (u_norm / u_fail)
    return max(0.0, ratio - 1.0)


def size_n_plus_1_regions(
    regions: Sequence[RegionLoadProfile],
    prefill_compute_fraction: float = 0.35,
) -> FailoverSizingResult:
    """Size integer GPU counts per region to survive any single-region outage.

    All regions must belong to the same legal jurisdiction (so traffic is legally
    permitted to fail over between them).

    Constraints satisfied for every region i:
    1. Normal peak: g_i * gpu_unit_tps * normal_util_cap >= peak_demand_tps_i
    2. Single-region outage j: sum_{i != j} (g_i * gpu_unit_tps * failover_util_cap) >= sum_k peak_demand_tps_k
    """
    if len(regions) < 2:
        raise ValueError("At least 2 regions are required for N+1 failover sizing")
    jurisdictions = {r.jurisdiction for r in regions}
    if len(jurisdictions) != 1:
        raise ValueError(
            f"Failover regions must share one jurisdiction; got {sorted(jurisdictions)}"
        )
    jurisdiction = next(iter(jurisdictions))

    # Step 1: baseline GPUs needed for normal peak without cross-region failover
    baseline: Dict[str, int] = {}
    for r in regions:
        if r.gpu_unit_tps <= 0.0:
            raise ValueError("gpu_unit_tps must be positive")
        if not (0.0 < r.normal_util_cap <= 1.0 and 0.0 < r.failover_util_cap <= 1.0):
            raise ValueError("utilisation caps must be in (0, 1]")
        baseline[r.region_id] = max(
            1, math.ceil(r.peak_demand_tps / (r.gpu_unit_tps * r.normal_util_cap))
        )

    gpus = dict(baseline)
    total_peak_tps = sum(r.peak_demand_tps for r in regions)
    region_by_id = {r.region_id: r for r in regions}

    # Step 2: iteratively add GPUs to surviving regions until every single-region outage passes
    max_iters = 5000
    for _ in range(max_iters):
        worst_deficit = 0.0
        worst_outage_id = None
        for outage in regions:
            surviving_cap = sum(
                gpus[r.region_id] * r.gpu_unit_tps * r.failover_util_cap
                for r in regions
                if r.region_id != outage.region_id
            )
            deficit = total_peak_tps - surviving_cap
            if deficit > worst_deficit:
                worst_deficit = deficit
                worst_outage_id = outage.region_id

        if worst_deficit <= 1e-9 or worst_outage_id is None:
            break

        # Add one GPU to the surviving region with the lowest current GPU count
        # (breaks ties by largest gpu_unit_tps, then region_id) to avoid creating
        # an even larger single-region outage bottleneck.
        survivors = [r for r in regions if r.region_id != worst_outage_id]
        survivors.sort(key=lambda r: (gpus[r.region_id], -r.gpu_unit_tps, r.region_id))
        gpus[survivors[0].region_id] += 1

    # Compute worst-case surviving utilisation and cold-cache surge metrics
    worst_util = 0.0
    worst_region_id = regions[0].region_id
    for outage in regions:
        surviving_raw_cap = sum(
            gpus[r.region_id] * r.gpu_unit_tps
            for r in regions
            if r.region_id != outage.region_id
        )
        util = total_peak_tps / surviving_raw_cap
        if util > worst_util:
            worst_util = util
            worst_region_id = outage.region_id

    # Weighted average prefix cache hit rate of displaced traffic from worst-case region
    outage_region = region_by_id[worst_region_id]
    displaced_share = outage_region.peak_demand_tps / total_peak_tps if total_peak_tps > 0 else 0.0
    displaced_mult = cold_cache_prefill_multiplier(
        outage_region.prefix_cache_hit_rate,
        prefill_compute_fraction=prefill_compute_fraction,
    )
    # Only the displaced traffic hits a cold cache; native traffic retains its warm cache
    effective_cold_mult = (1.0 - displaced_share) + displaced_share * displaced_mult
    cold_peak_util = worst_util * effective_cold_mult

    base_total = sum(baseline.values())
    final_total = sum(gpus.values())
    headroom_gpus = final_total - base_total
    headroom_pct = (headroom_gpus / base_total) * 100.0 if base_total > 0 else 0.0

    return FailoverSizingResult(
        jurisdiction=jurisdiction,
        per_region_gpus=gpus,
        total_gpus=final_total,
        baseline_no_failover_gpus=base_total,
        headroom_gpus=headroom_gpus,
        headroom_pct=round(headroom_pct, 2),
        worst_case_outage_region=worst_region_id,
        surviving_util_steady=round(worst_util, 4),
        cold_cache_multiplier=round(effective_cold_mult, 4),
        cold_cache_peak_util=round(cold_peak_util, 4),
        cold_cache_safe=(cold_peak_util <= 0.95),
    )


def analyse_burst_economics(inp: BurstEconomicsInput) -> BurstEconomicsResult:
    """Compare dedicated monthly GPU reservation against neocloud GPU bursting.

    Break-even utilisation u* = C_dedicated / (H_month * r_burst_eff).
    Includes billed cold-start spin-up minutes and cross-region data egress.
    """
    if inp.monthly_dedicated_gpu_usd <= 0.0 or inp.burst_hourly_gpu_usd <= 0.0:
        raise ValueError("GPU pricing must be positive")
    if inp.hours_per_month <= 0.0 or inp.burst_gpus_needed < 1:
        raise ValueError("hours_per_month must be > 0 and burst_gpus_needed >= 1")
    if inp.peak_duration_hours < 0.0 or inp.peak_duration_hours > inp.hours_per_month:
        raise ValueError("peak_duration_hours must be in [0, hours_per_month]")

    dedicated_total = inp.monthly_dedicated_gpu_usd * inp.burst_gpus_needed
    burst_compute = inp.peak_duration_hours * inp.burst_hourly_gpu_usd * inp.burst_gpus_needed
    cold_start_hours = (inp.cold_start_minutes_per_event / 60.0) * inp.burst_events_per_month
    burst_cold_start = cold_start_hours * inp.burst_hourly_gpu_usd * inp.burst_gpus_needed
    burst_egress = inp.egress_gb_per_month * inp.egress_usd_per_gb
    burst_total = burst_compute + burst_cold_start + burst_egress

    total_burst_gpu_hours = inp.peak_duration_hours * inp.burst_gpus_needed
    eff_hourly = (
        burst_total / total_burst_gpu_hours
        if total_burst_gpu_hours > 0.0
        else inp.burst_hourly_gpu_usd
    )

    # Pure compute break-even (hours per month where burst equals dedicated)
    # C_dedicated * G = (H* + cold_start_h) * r_burst * G + egress
    net_dedicated_after_fixed = (
        dedicated_total - burst_cold_start - burst_egress
    )
    if net_dedicated_after_fixed <= 0.0:
        breakeven_hours = 0.0
    else:
        breakeven_hours = min(
            inp.hours_per_month,
            net_dedicated_after_fixed / (inp.burst_hourly_gpu_usd * inp.burst_gpus_needed),
        )
    breakeven_util = breakeven_hours / inp.hours_per_month

    savings_usd = dedicated_total - burst_total
    savings_inr = savings_usd * inp.inr_per_usd
    rec = (
        "burst_to_neocloud"
        if savings_usd > 0.0
        else "provision_dedicated_gpus"
    )

    return BurstEconomicsResult(
        breakeven_utilisation=round(breakeven_util, 4),
        breakeven_hours_per_month=round(breakeven_hours, 2),
        dedicated_monthly_usd=round(dedicated_total, 2),
        burst_compute_usd=round(burst_compute, 2),
        burst_cold_start_usd=round(burst_cold_start, 2),
        burst_egress_usd=round(burst_egress, 2),
        burst_total_monthly_usd=round(burst_total, 2),
        monthly_savings_usd=round(savings_usd, 2),
        monthly_savings_inr=round(savings_inr, 2),
        effective_burst_hourly_usd=round(eff_hourly, 4),
        recommendation=rec,
    )


def simulate_failover_event(
    displaced_tps: float,
    native_tps: float,
    surviving_capacity_tps: float,
    steady_prefix_hit_rate: float = 0.60,
    prefill_compute_fraction: float = 0.35,
    dns_ttl_minutes: int = 3,
    cache_warmup_tau_minutes: float = 4.0,
    base_ttft_ms: float = 165.0,
    ttft_slo_ms: float = 500.0,
    total_minutes: int = 25,
) -> Tuple[FailoverTimelinePoint, ...]:
    """Simulate a 25-minute regional outage, DNS drain, and KV prefix-cache warm-up.

    - Minutes 0..2: Pre-outage steady state in surviving region.
    - Minutes 3..(3+dns_ttl_minutes): Traffic drains from failed region onto survivor
      as GeoDNS/anycast health checks trip and client DNS caches expire.
    - Immediately upon arrival, displaced tenants face a cold prefix cache (hit rate 0),
      which recovers exponentially with time constant cache_warmup_tau_minutes.
    """
    points: List[FailoverTimelinePoint] = []
    outage_start = 3

    for m in range(total_minutes):
        if m < outage_start:
            phase = "steady_state"
            shifted = 0.0
            eff_hit = steady_prefix_hit_rate
            total_load = native_tps
            eff_mult = 1.0
        else:
            elapsed = m - outage_start + 1
            # Fraction of displaced traffic that has swung over as DNS TTL expires
            drain_frac = min(1.0, elapsed / max(1, dns_ttl_minutes))
            shifted = displaced_tps * drain_frac
            total_load = native_tps + shifted

            # Displaced traffic prefix cache warms up exponentially
            displaced_hit = steady_prefix_hit_rate * (
                1.0 - math.exp(-elapsed / max(0.5, cache_warmup_tau_minutes))
            )
            eff_hit = (
                (native_tps * steady_prefix_hit_rate + shifted * displaced_hit) / total_load
                if total_load > 0.0
                else steady_prefix_hit_rate
            )

            # Extra prefill factor relative to warm steady state
            warm_prefill_work = 1.0 - steady_prefix_hit_rate
            curr_prefill_work = 1.0 - eff_hit
            prefill_ratio = curr_prefill_work / warm_prefill_work if warm_prefill_work > 0 else 1.0
            eff_mult = (1.0 - prefill_compute_fraction) + prefill_compute_fraction * prefill_ratio

            if drain_frac < 1.0:
                phase = "dns_drain_and_cold_surge"
            elif displaced_hit < 0.90 * steady_prefix_hit_rate:
                phase = "prefix_cache_warmup"
            else:
                phase = "stabilised_failover"

        raw_util = total_load / surviving_capacity_tps
        eff_util = raw_util * eff_mult

        # Queueing-inflated p95 TTFT model
        clamped_rho = min(eff_util, 0.96)
        queue_inflation = 1.0 + 1.8 * (clamped_rho / (1.0 - clamped_rho)) * 0.12
        est_p95_ttft = base_ttft_ms * eff_mult * queue_inflation

        points.append(
            FailoverTimelinePoint(
                minute=m,
                phase=phase,
                surviving_load_tps=round(total_load, 2),
                effective_prefix_hit_rate=round(eff_hit, 4),
                effective_util=round(eff_util, 4),
                estimated_p95_ttft_ms=round(est_p95_ttft, 2),
                slo_breached=(est_p95_ttft > ttft_slo_ms),
            )
        )

    return tuple(points)
