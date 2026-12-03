"""Fleet headroom modelling, N+1 availability, saturation simulation, and running cases.

Implements:
- N+1 failure-domain headroom and maintenance/upgrade drain headroom arithmetic.
- Queueing latency-knee TTFT simulator and month-by-month saturation checks.
- Saffron Ledger Services 12-month post-mortem (Failure 1: Month-1 static peak
  over-provisioning; Failure 2: Month-4 S-curve saturation) and corrected quarterly
  base-plus-burst capacity plan.
- Nilgiri Labs step-function capacity planning (desk-side 128 GB box + serverless
  overflow vs Box #2 / IndiaAI subsidised GPU break-even).
- Aldermoor Health Data GmbH air-gapped procurement lead-time buffer (24-week OEM +
  change-board qualification window, B_max = 0, 2x4-GPU replica N+1 arithmetic).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence

import numpy as np

from shlh.capacity.forecast import (
    HardwareServiceProfile,
    build_saffron_2027_drivers,
    default_h100_31b_profile,
    forecast_portfolio_12m,
    naive_linear_extrapolation,
    synthesize_hourly_demand_profile,
)
from shlh.capacity.optimise import (
    HourlyCostBreakdown,
    critical_fractile,
    optimise_reserved_discrete,
    serverless_to_gpu_hour_equivalent,
)


@dataclass(frozen=True)
class HeadroomPolicy:
    """Physical resilience and maintenance drain policy for a GPU fleet.

    Attributes:
        failure_domain_gpus: GPUs lost together on a single fault (e.g., 1 single-GPU replica,
            4 for a TP=4 replica, or 8 for a full HGX node).
        n_plus_k_fail: Number of spare failure domains kept for unplanned faults (typically 1).
        drain_domains: Number of spare domains reserved for business-hours rolling upgrades
            (0 if upgrades are restricted to verified off-peak troughs; 1 for daytime drains).
        offpeak_drain_threshold_ratio: Maximum fraction of monthly mean demand allowed during
            an off-peak maintenance window when drain_domains == 0.
        mtbf_gpu_days: Mean time between interruptions per GPU in GPU-days (Llama 3 planning
            anchor from Chapter 2: 2,112 GPU-days).
        mttr_hours: Mean time to restore one failed failure domain in hours.
        common_cause_beta: Common-cause failure share (IEC 61508 beta-factor, e.g., 0.05).
    """

    failure_domain_gpus: int = 1
    n_plus_k_fail: int = 1
    drain_domains: int = 0
    offpeak_drain_threshold_ratio: float = 0.50
    mtbf_gpu_days: float = 2_112.0
    mttr_hours: float = 4.0
    common_cause_beta: float = 0.05

    def __post_init__(self) -> None:
        if self.failure_domain_gpus < 1:
            raise ValueError("failure_domain_gpus must be >= 1.")
        if self.n_plus_k_fail < 0 or self.drain_domains < 0:
            raise ValueError("Headroom domain counts must be non-negative.")
        if self.mtbf_gpu_days <= 0 or self.mttr_hours <= 0:
            raise ValueError("MTBF and MTTR must be strictly positive.")
        if not (0.0 <= self.common_cause_beta < 1.0):
            raise ValueError("common_cause_beta must lie in [0, 1).")


@dataclass(frozen=True)
class PhysicalFleetSizing:
    """Physical GPU allocation decomposed into active, N+1 failure, and drain headroom."""

    active_gpus_target: int
    active_domains: int
    failure_headroom_gpus: int
    drain_headroom_gpus: int
    total_physical_gpus: int
    n1_safe_serving_gpus: int
    overhead_pct: float
    domain_failure_rate_per_month: float
    single_domain_unavailability: float
    fleet_n1_availability_pct: float
    expected_degraded_minutes_per_month: float


def compute_physical_fleet(
    active_gpus_needed: float,
    policy: HeadroomPolicy,
) -> PhysicalFleetSizing:
    """Translate active serving GPU count into physical GPUs with N+1 and drain headroom."""
    if active_gpus_needed < 0:
        raise ValueError("active_gpus_needed must be non-negative.")
    g = policy.failure_domain_gpus
    active_domains = int(math.ceil(active_gpus_needed / g)) if active_gpus_needed > 0 else 0
    active_gpus_rounded = active_domains * g
    fail_gpus = policy.n_plus_k_fail * g if active_domains > 0 else 0
    drain_gpus = policy.drain_domains * g if active_domains > 0 else 0
    total_gpus = active_gpus_rounded + fail_gpus + drain_gpus

    # Availability arithmetic using Chapter 2's Llama 3 interruption rate (1 per 2,112 GPU-days).
    # One failure domain of g GPUs fails at lambda_d = g / mtbf_gpu_days per day.
    hours_per_month = 730.0
    lambda_domain_hr = (g / policy.mtbf_gpu_days) / 24.0
    lambda_domain_mo = lambda_domain_hr * hours_per_month
    u_domain = (lambda_domain_hr * policy.mttr_hours) / (1.0 + lambda_domain_hr * policy.mttr_hours)

    total_domains = active_domains + policy.n_plus_k_fail + policy.drain_domains
    if total_domains == 0:
        unavail = 0.0
    elif policy.n_plus_k_fail == 0:
        # Any single domain failure degrades capacity below target.
        unavail = 1.0 - ((1.0 - u_domain) ** total_domains)
    else:
        # Independent 2-of-M concurrent failure + common-cause beta-factor contribution.
        # Exact binomial probability of >= (k+1) independent domain faults out of M domains.
        k_tol = policy.n_plus_k_fail
        u_indep = u_domain * (1.0 - policy.common_cause_beta)
        p_indep_loss = 0.0
        for r in range(k_tol + 1, total_domains + 1):
            p_indep_loss += (
                math.comb(total_domains, r)
                * (u_indep ** r)
                * ((1.0 - u_indep) ** (total_domains - r))
            )
        p_common = policy.common_cause_beta * u_domain
        unavail = min(1.0, p_indep_loss + p_common)

    overhead_pct = (
        100.0 * (total_gpus - active_gpus_rounded) / active_gpus_rounded
        if active_gpus_rounded > 0
        else 0.0
    )

    return PhysicalFleetSizing(
        active_gpus_target=active_gpus_rounded,
        active_domains=active_domains,
        failure_headroom_gpus=fail_gpus,
        drain_headroom_gpus=drain_gpus,
        total_physical_gpus=total_gpus,
        n1_safe_serving_gpus=active_gpus_rounded,
        overhead_pct=overhead_pct,
        domain_failure_rate_per_month=lambda_domain_mo,
        single_domain_unavailability=u_domain,
        fleet_n1_availability_pct=100.0 * (1.0 - unavail),
        expected_degraded_minutes_per_month=unavail * hours_per_month * 60.0,
    )


def simulate_month_fleet(
    hourly_demand: Sequence[float] | np.ndarray,
    physical_gpus: int,
    n1_safe_serving_gpus: int,
    p_res: float,
    p_burst: float,
    burst_enabled: bool = True,
    burst_cap: float | None = None,
    base_ttft_ms: float = 310.0,
    ttft_slo_ms: float = 800.0,
    hours_per_month: float = 730.0,
) -> Dict[str, float]:
    """Simulate hourly utilisation, burst spillover, queueing TTFT, and monthly cost.

    Note: hourly_demand is expressed in SLO-bounded GPU-equivalents (already incorporating
    rho_max = 0.78). Therefore, demand <= n1_safe_serving_gpus keeps local GPU utilisation
    at or below rho_max (0.78), preserving TTFT well below the SLO ceiling. When burst is
    disabled and demand exceeds n1_safe_serving_gpus, local utilisation climbs past 0.78
    toward 1.0 (and beyond), triggering severe queueing latency collapse.
    """
    d = np.asarray(hourly_demand, dtype=float)
    n_hrs = d.size
    if n_hrs == 0:
        raise ValueError("hourly_demand must be non-empty.")
    if physical_gpus < 0 or n1_safe_serving_gpus < 0:
        raise ValueError("GPU counts must be non-negative.")

    rho_design = 0.78
    if burst_enabled:
        overflow = np.maximum(0.0, d - float(n1_safe_serving_gpus))
        if burst_cap is not None:
            burst_gpus = np.minimum(overflow, float(burst_cap))
            unserved = np.maximum(0.0, overflow - float(burst_cap))
        else:
            burst_gpus = overflow
            unserved = np.zeros_like(overflow)
        local_demand = d - burst_gpus
    else:
        burst_gpus = np.zeros_like(d)
        # Without burst, all demand hits the local fleet up to physical capacity (at 100% raw);
        # physical_gpus at raw 1.0 equals physical_gpus / rho_design in SLO-bounded units,
        # but queueing explodes well before raw utilisation reaches 1.0!
        local_demand = d
        unserved = np.maximum(0.0, local_demand - (float(physical_gpus) / rho_design if physical_gpus > 0 else 0.0))

    # Effective raw GPU utilisation on the serving pool (when physical_gpus > 0).
    if n1_safe_serving_gpus > 0:
        # Under steady state, traffic spreads across active serving pool (and spare if degraded).
        # Against the N+1-safe serving budget:
        rho_raw = (local_demand / float(n1_safe_serving_gpus)) * rho_design
    elif physical_gpus > 0:
        rho_raw = (local_demand / float(physical_gpus)) * rho_design
    else:
        rho_raw = np.zeros_like(d)

    # Queueing TTFT model (M/G/c knee): smooth rise up to rho=0.78, steep knee >0.85, collapse >=0.98.
    ttft_ms = np.empty(n_hrs, dtype=float)
    for i in range(n_hrs):
        r = float(rho_raw[i])
        if unserved[i] > 1e-9 or r >= 0.985:
            # Saturated queue / timeout / backpressure regime.
            excess = max(0.0, r - 0.985)
            ttft_ms[i] = 4_800.0 + 3_500.0 * excess
        elif r <= 0.0:
            ttft_ms[i] = base_ttft_ms
        else:
            # Calibrated so at r=0.78: 310 * (1 + 0.34 * 0.6084 / 0.22) = 601 ms < 800 ms SLO;
            # at r=0.88: 310 * (1 + 0.34 * 0.7744 / 0.12) = 990 ms > 800 ms SLO!
            ttft_ms[i] = base_ttft_ms * (1.0 + 0.34 * (r * r) / (1.0 - r))

    scale = hours_per_month / float(n_hrs)
    reserved_gpu_hours = float(physical_gpus) * hours_per_month
    burst_gpu_hours = float(burst_gpus.sum()) * scale
    reserved_cost = reserved_gpu_hours * p_res
    burst_cost = burst_gpu_hours * p_burst
    total_cost = reserved_cost + burst_cost

    # Mean utilisation of total physical GPUs (raw load / total physical GPUs).
    served_local_slo = np.minimum(local_demand, float(physical_gpus) / rho_design) if physical_gpus > 0 else np.zeros_like(d)
    mean_physical_util_pct = (
        100.0 * float((served_local_slo * rho_design).mean()) / float(physical_gpus)
        if physical_gpus > 0
        else 0.0
    )
    mean_serving_util_pct = (
        100.0 * float(np.minimum(local_demand, float(n1_safe_serving_gpus)).mean()) / float(n1_safe_serving_gpus)
        if n1_safe_serving_gpus > 0
        else 0.0
    )
    slo_breach_hours = float((ttft_ms > ttft_slo_ms).sum()) * scale
    unserved_hours = float((unserved > 1e-6).sum()) * scale
    total_demand_gpu_hrs = float(d.sum()) * scale
    burst_share_pct = 100.0 * burst_gpu_hours / total_demand_gpu_hrs if total_demand_gpu_hrs > 0 else 0.0

    # Idle reserved cost = reserved hours not carrying raw workload (excluding necessary SLO/N+1 buffer).
    idle_physical_share = max(0.0, 1.0 - mean_physical_util_pct / 100.0)
    idle_reserved_usd = reserved_cost * idle_physical_share

    return {
        "physical_gpus": float(physical_gpus),
        "n1_safe_serving_gpus": float(n1_safe_serving_gpus),
        "mean_demand_slo_gpus": float(d.mean()),
        "p95_demand_slo_gpus": float(np.percentile(d, 95)),
        "p99_demand_slo_gpus": float(np.percentile(d, 99)),
        "max_demand_slo_gpus": float(d.max()),
        "mean_physical_util_pct": mean_physical_util_pct,
        "mean_serving_slo_util_pct": mean_serving_util_pct,
        "burst_gpu_hours": burst_gpu_hours,
        "burst_share_pct": burst_share_pct,
        "reserved_usd": reserved_cost,
        "burst_usd": burst_cost,
        "total_compute_usd": total_cost,
        "idle_reserved_usd": idle_reserved_usd,
        "p50_ttft_ms": float(np.percentile(ttft_ms, 50)),
        "p95_ttft_ms": float(np.percentile(ttft_ms, 95)),
        "p99_ttft_ms": float(np.percentile(ttft_ms, 99)),
        "slo_breach_hours": slo_breach_hours,
        "unserved_hours": unserved_hours,
        "offpeak_trough_ratio": float(np.percentile(d, 15) / d.mean()) if d.mean() > 0 else 0.0,
    }


def simulate_saffron_2027_scenarios(
    p_res: float = 2.85,
    p_burst: float = 7.60,
    ops_fte_usd_per_month: float = 2_829.0,
    full_team_ops_usd_per_month: float = 11_315.0,
    inr_per_usd: float = 90.0,
) -> Dict[str, object]:
    """Run Saffron Ledger's full 12-month (Q1–Q4 2027) post-mortem and corrected base+burst plan.

    Pricing anchors (synthetic, consistent with Chapters 2–3):
    - p_res = USD 2.85/GPU-hr (1-year reserved H100 80 GB commitment; USD 2,080.5/GPU-month).
    - p_burst = USD 7.60/GPU-hr equivalent zero-retention serverless / elastic on-demand burst
      (calibrated from USD 0.35/Mtok uncached input, USD 0.175/Mtok cached input, USD 1.35/Mtok
      output at Saffron's blended token mix and SLO-bounded H100 throughput).
    - ops_fte_usd_per_month = USD 2,829/month (1.0 FTE managed-rented cluster operations per
      Chapter 3 case ledger; 4-FTE 24x7 self-operated team at USD 11,315/month is also tracked
      in the sensitivity rollup).
    """
    hw = default_h100_31b_profile()
    specs = build_saffron_2027_drivers()
    portfolio = forecast_portfolio_12m(specs, hw, months=12, hours_per_month=730.0)

    # Verify serverless-to-GPU-hour equivalence on Month 6 blended token shares.
    m6 = portfolio[5]
    tot6 = float(m6["total_tokens"])
    srv_eq = serverless_to_gpu_hour_equivalent(
        input_usd_per_mtok=0.35,
        output_usd_per_mtok=1.35,
        hw=hw,
        uncached_input_share=float(m6["uncached_input_tokens"]) / tot6,
        cached_input_share=float(m6["cached_input_tokens"]) / tot6,
        output_share=float(m6["output_and_reasoning_tokens"]) / tot6,
        cached_usd_per_mtok=0.175,
    )

    # Compare naive linear extrapolation (fitted to Months 1-2) vs driver-based S-curve forecast.
    m12_means = [float(row["slo_mean_gpus"]) for row in portfolio]
    m12_p99s = [float(row["par_stats"]["p99_gpus"]) for row in portfolio]  # type: ignore[index]
    naive_linear_means = naive_linear_extrapolation(
        historical_months=[1.0, 2.0],
        historical_values=[m12_means[0], m12_means[1]],
        forecast_months=list(range(1, 13)),
    )

    policy_n1 = HeadroomPolicy(failure_domain_gpus=1, n_plus_k_fail=1, drain_domains=0)
    q_star = critical_fractile(p_res, p_burst)

    # Quarterly optimisation for Strategy D (Corrected Base+Burst):
    # Optimise active serving GPUs per quarter on pooled 3-month hourly demand (2,160 hours/quarter),
    # then add +1 GPU N+1 failure headroom (off-peak upgrades verified <50% mean).
    quarterly_opt_active: Dict[int, int] = {}
    quarterly_physical: Dict[int, PhysicalFleetSizing] = {}
    for q in range(1, 5):
        q_hours = np.concatenate([portfolio[(q - 1) * 3 + i]["hourly_demand"] for i in range(3)])  # type: ignore[arg-type]
        disc = optimise_reserved_discrete(q_hours, p_res=p_res, p_burst=p_burst, step_size=1.0)
        opt_b: HourlyCostBreakdown = disc["optimal"]  # type: ignore[assignment]
        active_gpus = max(1, int(round(opt_b.reserved_capacity)))
        quarterly_opt_active[q] = active_gpus
        quarterly_physical[q] = compute_physical_fleet(active_gpus, policy_n1)

    # Quarterly peak-chasing for Strategy B (No Burst, 100% Peak + N+1):
    quarterly_peak_physical: Dict[int, PhysicalFleetSizing] = {}
    for q in range(1, 5):
        q_max = max(float(portfolio[(q - 1) * 3 + i]["par_stats"]["max_gpus"]) for i in range(3))  # type: ignore[index]
        quarterly_peak_physical[q] = compute_physical_fleet(math.ceil(q_max), policy_n1)

    # Strategy A: Saffron's mis-sized first reservation — static 1x 8-GPU H100 node (7 serving + 1 N+1),
    # NO burst spillover wired into the gateway.
    strat_a_months: List[Dict[str, float]] = []
    strat_b_months: List[Dict[str, float]] = []
    strat_c_months: List[Dict[str, float]] = []
    strat_d_months: List[Dict[str, float]] = []

    for idx, row in enumerate(portfolio):
        m = int(row["month"])
        q = (m - 1) // 3 + 1
        h_dem = row["hourly_demand"]

        # A: Static 8 physical GPUs (7 N+1-safe serving + 1 fault headroom), no burst.
        sim_a = simulate_month_fleet(
            h_dem, physical_gpus=8, n1_safe_serving_gpus=7,
            p_res=p_res, p_burst=p_burst, burst_enabled=False,
        )
        sim_a["month"] = float(m)
        sim_a["ops_usd"] = ops_fte_usd_per_month
        sim_a["total_all_in_usd"] = sim_a["total_compute_usd"] + ops_fte_usd_per_month
        strat_a_months.append(sim_a)

        # B: Peak-chasing reserved quarterly (no burst).
        pk_sz = quarterly_peak_physical[q]
        sim_b = simulate_month_fleet(
            h_dem, physical_gpus=pk_sz.total_physical_gpus,
            n1_safe_serving_gpus=pk_sz.n1_safe_serving_gpus,
            p_res=p_res, p_burst=p_burst, burst_enabled=False,
        )
        sim_b["month"] = float(m)
        sim_b["ops_usd"] = ops_fte_usd_per_month
        sim_b["total_all_in_usd"] = sim_b["total_compute_usd"] + ops_fte_usd_per_month
        strat_b_months.append(sim_b)

        # C: 100% serverless (0 reserved GPUs; lower ops FTE: 0.25 FTE = USD 707/mo for gateway).
        sim_c = simulate_month_fleet(
            h_dem, physical_gpus=0, n1_safe_serving_gpus=0,
            p_res=p_res, p_burst=p_burst, burst_enabled=True,
        )
        sim_c["month"] = float(m)
        sim_c["ops_usd"] = 707.25  # 0.25 FTE at USD 2,829/FTE-month (Ch 3 ledger)
        sim_c["total_all_in_usd"] = sim_c["total_compute_usd"] + sim_c["ops_usd"]
        strat_c_months.append(sim_c)

        # D: Corrected critical-fractile Base+Burst + N+1 + off-peak drain.
        opt_sz = quarterly_physical[q]
        sim_d = simulate_month_fleet(
            h_dem, physical_gpus=opt_sz.total_physical_gpus,
            n1_safe_serving_gpus=opt_sz.n1_safe_serving_gpus,
            p_res=p_res, p_burst=p_burst, burst_enabled=True,
        )
        sim_d["month"] = float(m)
        sim_d["ops_usd"] = ops_fte_usd_per_month
        sim_d["total_all_in_usd"] = sim_d["total_compute_usd"] + ops_fte_usd_per_month
        strat_d_months.append(sim_d)

    def _rollup(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
        tot_comp = sum(r["total_compute_usd"] for r in rows)
        tot_all_in = sum(r["total_all_in_usd"] for r in rows)
        return {
            "annual_reserved_usd": sum(r["reserved_usd"] for r in rows),
            "annual_burst_usd": sum(r["burst_usd"] for r in rows),
            "annual_compute_usd": tot_comp,
            "annual_all_in_usd": tot_all_in,
            "annual_all_in_inr": tot_all_in * inr_per_usd,
            "annual_slo_breach_hours": sum(r["slo_breach_hours"] for r in rows),
            "annual_unserved_hours": sum(r["unserved_hours"] for r in rows),
            "mean_physical_util_pct": float(np.mean([r["mean_physical_util_pct"] for r in rows])),
            "max_p95_ttft_ms": max(r["p95_ttft_ms"] for r in rows),
        }

    return {
        "hardware_profile": hw,
        "p_res": p_res,
        "p_burst": p_burst,
        "critical_fractile": q_star,
        "ops_fte_usd_per_month": ops_fte_usd_per_month,
        "full_team_ops_usd_per_month": full_team_ops_usd_per_month,
        "d_all_in_with_4fte_usd": _rollup(strat_d_months)["annual_compute_usd"] + 12.0 * full_team_ops_usd_per_month,
        "serverless_equivalence_m6": srv_eq,
        "portfolio": portfolio,
        "naive_linear_means": naive_linear_means,
        "quarterly_optimal_sizing": {q: quarterly_physical[q] for q in range(1, 5)},
        "quarterly_peak_sizing": {q: quarterly_peak_physical[q] for q in range(1, 5)},
        "strategies": {
            "A_mis_sized_static_8gpu": {"months": strat_a_months, "annual": _rollup(strat_a_months)},
            "B_peak_chasing_no_burst": {"months": strat_b_months, "annual": _rollup(strat_b_months)},
            "C_all_serverless": {"months": strat_c_months, "annual": _rollup(strat_c_months)},
            "D_corrected_base_burst": {"months": strat_d_months, "annual": _rollup(strat_d_months)},
        },
    }


def simulate_nilgiri_step_function(
    months: int = 18,
    monthly_growth: float = 0.12,
    box_monthly_fixed_usd: float = 185.0,
    box_capacity_units: float = 1.0,
    initial_mean_units: float = 0.24,
    serverless_unit_hour_usd: float = 1.15,
    indiaai_gpu_hour_usd: float = 0.72,
    hours_per_month: float = 730.0,
) -> Dict[str, object]:
    """Model Nilgiri Labs' step-function capacity planning (desk-side 128 GB box + serverless).

    Coimbatore 6-person startup (Case Ledger: +12%/mo plan, one 128 GB unified-memory box
    amortised at USD 5,400 / 36 mo = USD 150 + USD 35 power = USD 185/mo). Demand is measured
    in desk-side-box equivalents (1.0 box unit = sustained SLO concurrency of one 128 GB box
    serving Gemma 4 26B-A4B / gpt-oss-20b). Compares:
      - 1 box + serverless overflow
      - 2 boxes + serverless overflow (step-function capital upgrade)
      - 1 box + IndiaAI subsidised GPU overflow (Rs 65/GPU-hr = USD 0.72/hr per Ch 2 & 4)
    """
    rows: List[Dict[str, float]] = []
    breakeven_box2_month: int | None = None

    for m in range(1, months + 1):
        mean_u = initial_mean_units * ((1.0 + monthly_growth) ** (m - 1))
        hourly, par = synthesize_hourly_demand_profile(
            mean_gpus=mean_u,
            diurnal_peak_mult=2.55,   # Small startup IST workday concentration
            weekend_ratio=0.18,
            month_end_mult=1.25,
            month_end_start_day=26,
            stochastic_sigma=0.12,
            days=30,
            seed=202800 + m,
        )
        scale = hours_per_month / float(hourly.size)
        ov1 = float(np.maximum(0.0, hourly - box_capacity_units).sum()) * scale
        ov2 = float(np.maximum(0.0, hourly - 2.0 * box_capacity_units).sum()) * scale

        cost_1box_srv = box_monthly_fixed_usd + ov1 * serverless_unit_hour_usd
        cost_2box_srv = 2.0 * box_monthly_fixed_usd + ov2 * serverless_unit_hour_usd
        cost_1box_indiaai = box_monthly_fixed_usd + ov1 * indiaai_gpu_hour_usd
        cost_all_srv = float(hourly.sum()) * scale * serverless_unit_hour_usd

        if breakeven_box2_month is None and cost_2box_srv < cost_1box_srv:
            breakeven_box2_month = m

        rows.append(
            {
                "month": float(m),
                "mean_box_units": mean_u,
                "p99_box_units": par["p99_gpus"],
                "overflow_hours_1box": ov1,
                "overflow_hours_2box": ov2,
                "cost_1box_serverless_usd": cost_1box_srv,
                "cost_2box_serverless_usd": cost_2box_srv,
                "cost_1box_indiaai_usd": cost_1box_indiaai,
                "cost_all_serverless_usd": cost_all_srv,
                "box1_util_pct": 100.0 * float(np.minimum(hourly, box_capacity_units).mean()) / box_capacity_units,
            }
        )

    # Box equivalent hourly cost = 185 / 730 = USD 0.2534/unit-hr.
    p_box_hr = box_monthly_fixed_usd / hours_per_month
    return {
        "box_effective_usd_per_hr": p_box_hr,
        "serverless_unit_hour_usd": serverless_unit_hour_usd,
        "critical_fractile_box_vs_serverless": critical_fractile(p_box_hr, serverless_unit_hour_usd),
        "breakeven_box2_month": breakeven_box2_month,
        "months": rows,
    }


def simulate_aldermoor_airgap_procurement(
    months: int = 24,
    initial_peak_replicas: float = 0.56,
    monthly_growth: float = 0.055,
    oem_lead_weeks: int = 18,
    change_board_weeks: int = 6,
    reorder_util_trigger: float = 0.80,
) -> Dict[str, object]:
    """Model Aldermoor Health Data GmbH's air-gapped procurement lead-time buffer.

    Case Ledger Ch 8 anchor: one air-gapped 8x H100 node configured as 2 replicas x 4 GPUs.
    Because B_max = 0 (strict air gap, zero cloud burst), losing one 4-GPU replica cuts
    capacity by 50%. Thus N+1-safe capacity on 1 node is 1.0 replica (50% of node), and on
    2 nodes (4 replicas x 4 GPUs) is 3.0 replicas (75% of 2-node cluster).
    Total procurement + change-board qualification lead time = 24 weeks (~6 months).
    """
    lead_months = int(math.ceil((oem_lead_weeks + change_board_weeks) / 4.33))
    n1_cap_1node = 1.0   # 1 of 2 four-GPU replicas survives a single replica fault
    n1_cap_2node = 3.0   # 3 of 4 four-GPU replicas survive a single replica fault

    rows: List[Dict[str, float]] = []
    # Proactive rule: trigger PO when projected demand at (m + lead_months) >= reorder_util_trigger * n1_cap_1node.
    proactive_trigger_month: int | None = None
    # Reactive anti-pattern: wait until CURRENT peak demand >= reorder_util_trigger * n1_cap_1node.
    reactive_trigger_month: int | None = None
    saturation_month_1node: int | None = None

    for m in range(1, months + 1):
        peak_now = initial_peak_replicas * ((1.0 + monthly_growth) ** (m - 1))
        peak_at_lead = initial_peak_replicas * ((1.0 + monthly_growth) ** (m - 1 + lead_months))

        if proactive_trigger_month is None and peak_at_lead >= reorder_util_trigger * n1_cap_1node:
            proactive_trigger_month = m
        if reactive_trigger_month is None and peak_now >= reorder_util_trigger * n1_cap_1node:
            reactive_trigger_month = m
        if saturation_month_1node is None and peak_now > n1_cap_1node:
            saturation_month_1node = m

        proactive_cap = n1_cap_2node if (proactive_trigger_month is not None and m >= proactive_trigger_month + lead_months) else n1_cap_1node
        reactive_cap = n1_cap_2node if (reactive_trigger_month is not None and m >= reactive_trigger_month + lead_months) else n1_cap_1node

        rows.append(
            {
                "month": float(m),
                "p995_peak_replicas": peak_now,
                "projected_lead_peak_replicas": peak_at_lead,
                "proactive_n1_capacity": proactive_cap,
                "reactive_n1_capacity": reactive_cap,
                "proactive_deficit": max(0.0, peak_now - proactive_cap),
                "reactive_deficit": max(0.0, peak_now - reactive_cap),
            }
        )

    reactive_deficit_months = sum(1 for r in rows if r["reactive_deficit"] > 1e-9)
    proactive_deficit_months = sum(1 for r in rows if r["proactive_deficit"] > 1e-9)

    return {
        "oem_lead_weeks": oem_lead_weeks,
        "change_board_weeks": change_board_weeks,
        "total_lead_months": lead_months,
        "node1_n1_safe_share_pct": 50.0,
        "node2_n1_safe_share_pct": 75.0,
        "proactive_trigger_month": proactive_trigger_month,
        "proactive_node2_live_month": (proactive_trigger_month + lead_months) if proactive_trigger_month else None,
        "reactive_trigger_month": reactive_trigger_month,
        "reactive_node2_live_month": (reactive_trigger_month + lead_months) if reactive_trigger_month else None,
        "saturation_month_1node": saturation_month_1node,
        "proactive_deficit_months": proactive_deficit_months,
        "reactive_deficit_months": reactive_deficit_months,
        "months": rows,
    }
