"""Multi-criteria sourcing evaluator, hard-gate filter, and Monte Carlo stress tester (Chapter 26).

Revisits Framework 2 (Chapter 3 decision ledger) and Framework 3 (Chapter 4 sovereignty control map)
specifically for infrastructure procurement and sourcing:
  - Layer 1: Non-compensatory hard gates (residency, compulsion set / data sovereignty,
    air-gap physical isolation, exit-time ceiling, operating-capacity FTE ceiling,
    procurement lead-time deadline, programme eligibility).
  - Layer 2: Full-loaded monthly economics & 36-month NPV (including single options and
    blended multi-tier portfolios that separate base load, spike burst, and sovereign standby).
  - Layer 3: Weighted residual scoring (latency predictability, architectural control,
    exit ease, lead-time agility) applied strictly within the tie band of Layer-1-passing options.
  - Stress testing: Deterministic +/-40% demand & GPU-price shock grid plus seeded Monte Carlo
    simulation reporting P50/P90/P95 NPV, CVaR(90%), win rate, and maximum ex-post regret.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import statistics

from shlh.sourcing.options import (
    HOURS_PER_MONTH,
    SourcingCostBreakdown,
    SourcingOption,
    WorkloadDemand,
    discount_factor,
    evaluate_option_monthly_cost,
)

GATE_STATES = ("pass", "fail", "unknown")


@dataclass(frozen=True)
class HardGateRequirement:
    """Non-compensatory procurement, sovereignty, and operational capacity gates."""
    allowed_processing_jurisdictions: frozenset[str] | None = None
    allowed_compulsion_jurisdictions: frozenset[str] | None = None
    contested_parent_ok: bool = True
    require_air_gap: bool = False
    max_exit_working_days: float | None = None
    max_ops_fte_available: float | None = None
    max_lead_time_days: float | None = None
    eligible_programmes: frozenset[str] = frozenset()
    min_evidence_level: str = "contractual"


EVIDENCE_ORDER: tuple[str, ...] = ("missing", "claimed", "contractual", "attested", "verified")


@dataclass(frozen=True)
class GateEvaluation:
    """Detailed hard-gate verdict for one sourcing option."""
    option_key: str
    overall_state: str               # "pass", "fail", "unknown"
    gate_results: dict[str, tuple[str, str]]  # gate_name -> (state, reason)
    failed_gates: tuple[str, ...]
    unknown_gates: tuple[str, ...]


def evaluate_hard_gates(
    option: SourcingOption,
    req: HardGateRequirement,
    exit_working_days: float,
) -> GateEvaluation:
    """Evaluate all Layer-1 non-compensatory gates for `option`."""
    results: dict[str, tuple[str, str]] = {}
    r = option.risk

    # 1. Residency gate
    if req.allowed_processing_jurisdictions is not None:
        outside = [j for j in r.processing_jurisdictions if j not in req.allowed_processing_jurisdictions]
        if outside:
            results["residency"] = ("fail", f"processing in {outside} outside allowed {sorted(req.allowed_processing_jurisdictions)}")
        else:
            results["residency"] = ("pass", f"processing confined to {list(r.processing_jurisdictions)}")
    else:
        results["residency"] = ("pass", "no strict residency restriction")

    # 2. Data sovereignty / compulsion set gate
    if req.allowed_compulsion_jurisdictions is not None:
        direct_bad = [
            j for j, reach in r.compulsion_set.items()
            if reach == "direct" and j not in req.allowed_compulsion_jurisdictions
        ]
        contested_bad = [
            j for j, reach in r.compulsion_set.items()
            if reach == "contested" and j not in req.allowed_compulsion_jurisdictions
        ]
        if direct_bad:
            results["data_sovereignty"] = ("fail", f"direct compulsion by {direct_bad}")
        elif contested_bad and not req.contested_parent_ok:
            results["data_sovereignty"] = ("fail", f"contested parent reach by {contested_bad} disallowed")
        elif contested_bad:
            results["data_sovereignty"] = ("pass", f"contested parent {contested_bad} accepted via transfer-impact note")
        else:
            results["data_sovereignty"] = ("pass", f"compulsion set {sorted(r.compulsion_set)} within allowed set")
    else:
        results["data_sovereignty"] = ("pass", "no compulsion-set restriction")

    # 3. Air-gap isolation gate
    if req.require_air_gap:
        if r.supports_air_gap:
            results["air_gap"] = ("pass", "supports physical air-gap deployment")
        else:
            results["air_gap"] = ("fail", "requires external network or provider control plane")
    else:
        results["air_gap"] = ("pass", "air gap not required")

    # 4. Operational sovereignty / exit-time ceiling
    if req.max_exit_working_days is not None:
        if exit_working_days <= req.max_exit_working_days:
            results["exit_time"] = ("pass", f"{exit_working_days:.1f} <= {req.max_exit_working_days:.1f} working days")
        else:
            results["exit_time"] = ("fail", f"{exit_working_days:.1f} > {req.max_exit_working_days:.1f} working days ceiling")
    else:
        results["exit_time"] = ("pass", "no exit-time ceiling specified")

    # 5. Operating-capacity (FTE) gate
    if req.max_ops_fte_available is not None:
        if r.ops_fte <= req.max_ops_fte_available + 1e-9:
            results["operating_capacity"] = ("pass", f"needs {r.ops_fte:.2f} FTE <= {req.max_ops_fte_available:.2f} available")
        else:
            results["operating_capacity"] = ("fail", f"needs {r.ops_fte:.2f} FTE > {req.max_ops_fte_available:.2f} available")
    else:
        results["operating_capacity"] = ("pass", "no ops-FTE cap specified")

    # 6. Procurement lead-time gate
    if req.max_lead_time_days is not None:
        if r.procurement_lead_days <= req.max_lead_time_days:
            results["lead_time"] = ("pass", f"{r.procurement_lead_days:.0f} <= {req.max_lead_time_days:.0f} working days")
        else:
            results["lead_time"] = ("fail", f"{r.procurement_lead_days:.0f} > {req.max_lead_time_days:.0f} working days deadline")
    else:
        results["lead_time"] = ("pass", "no lead-time deadline")

    # 7. Programme eligibility gate (e.g. IndiaAI Mission startup subsidy)
    if r.requires_programme_eligibility is not None:
        if r.requires_programme_eligibility in req.eligible_programmes:
            results["programme_eligibility"] = ("pass", f"eligible for {r.requires_programme_eligibility}")
        else:
            results["programme_eligibility"] = ("fail", f"ineligible for {r.requires_programme_eligibility}")
    else:
        results["programme_eligibility"] = ("pass", "open commercial option")

    # 8. Evidence floor (missing/claimed below contractual yields 'unknown' -> conditional test)
    if EVIDENCE_ORDER.index(r.evidence_level) < EVIDENCE_ORDER.index(req.min_evidence_level):
        results["evidence_floor"] = (
            "unknown",
            f"evidence '{r.evidence_level}' below required '{req.min_evidence_level}'; verify before cutover",
        )
    else:
        results["evidence_floor"] = ("pass", f"evidence '{r.evidence_level}' meets '{req.min_evidence_level}'")

    failed = tuple(k for k, (v, _) in results.items() if v == "fail")
    unknown = tuple(k for k, (v, _) in results.items() if v == "unknown")
    overall = "fail" if failed else ("unknown" if unknown else "pass")
    return GateEvaluation(
        option_key=option.key,
        overall_state=overall,
        gate_results=results,
        failed_gates=failed,
        unknown_gates=unknown,
    )


@dataclass(frozen=True)
class ResidualWeights:
    """Layer-3 tie-band weights (must sum to 1.0)."""
    latency_predictability: float = 0.30
    architectural_control: float = 0.25
    exit_ease: float = 0.25
    lead_time_agility: float = 0.20

    def __post_init__(self) -> None:
        total = self.latency_predictability + self.architectural_control + self.exit_ease + self.lead_time_agility
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"ResidualWeights must sum to 1.0, got {total}")


def residual_score(option: SourcingOption, weights: ResidualWeights) -> float:
    """Weighted Layer-3 residual score on a 1.0 to 5.0 scale."""
    r = option.risk
    return round(
        r.latency_predictability * weights.latency_predictability
        + r.architectural_control * weights.architectural_control
        + r.exit_ease * weights.exit_ease
        + r.lead_time_agility * weights.lead_time_agility,
        3,
    )


def option_horizon_npv(
    demand: WorkloadDemand,
    option: SourcingOption,
    fte_month_usd: float,
    horizon_months: int = 36,
    annual_wacc: float = 0.10,
    demand_multiplier: float = 1.0,
    annual_demand_growth: float = 0.0,
    initial_market_price_mult: float = 1.0,
    annual_gpu_price_drop: float = 0.0,
    power_price_multiplier: float = 1.0,
    preemption_multiplier: float = 1.0,
) -> float:
    """Compute discounted Net Present Cost (NPV, USD) over `horizon_months`.

    Explicitly captures take-or-pay lock-in versus falling market GPU rental prices:
    - During a contract's commitment window (`m <= commitment_months`), committed rates stay frozen.
    - When a 1-year contract renews at months 13 and 25, it re-prices to the prevailing market rate
      at that renewal month! (A 3-year contract stays frozen across all 36 months.)
    - Owned hardware CapEx stays fixed over `depreciation_months`.
    """
    if horizon_months <= 0:
        raise ValueError("horizon_months must be > 0")
    total_npv = 0.0
    c = option.contract

    for m in range(1, horizon_months + 1):
        years_elapsed = (m - 1) / 12.0
        d_mult = demand_multiplier * ((1.0 + annual_demand_growth) ** years_elapsed)
        mkt_mult = initial_market_price_mult * ((1.0 - annual_gpu_price_drop) ** years_elapsed)
        mkt_mult = max(0.20, mkt_mult)

        # Renewal re-pricing for 12-month contracts at months 13, 25, etc.
        if c.pricing_model == "per_gpu_hour" and c.commitment_months > 0 and m > c.commitment_months:
            renewal_block = ((m - 1) // c.commitment_months) * c.commitment_months
            renewal_years = renewal_block / 12.0
            renewal_mkt_mult = max(0.20, initial_market_price_mult * ((1.0 - annual_gpu_price_drop) ** renewal_years))
            renewed_contract = type(c)(
                **{**c.__dict__, "committed_gpu_hr_usd": c.committed_gpu_hr_usd * renewal_mkt_mult}
            )
            eff_option = SourcingOption(
                key=option.key,
                category=option.category,
                label=option.label,
                deployment_mode=option.deployment_mode,
                contract=renewed_contract,
                risk=option.risk,
                target_util=option.target_util,
            )
        else:
            eff_option = option

        bd = evaluate_option_monthly_cost(
            demand=demand,
            option=eff_option,
            fte_month_usd=fte_month_usd,
            demand_multiplier=d_mult,
            market_gpu_price_multiplier=mkt_mult,
            power_price_multiplier=power_price_multiplier,
            preemption_multiplier=preemption_multiplier,
        )
        total_npv += bd.total_monthly_usd * discount_factor(annual_wacc, m)
    return round(total_npv, 2)


@dataclass(frozen=True)
class EvaluatedOption:
    """Combined Layer-1, Layer-2, and Layer-3 evaluation for one sourcing option."""
    option: SourcingOption
    gates: GateEvaluation
    monthly: SourcingCostBreakdown
    npv_36m_usd: float
    residual: float
    within_tie_band: bool
    rank_among_eligible: int | None


@dataclass(frozen=True)
class EvaluationReport:
    """Structured multi-criteria evaluation across all candidate options."""
    case_name: str
    tie_band_fraction: float
    recommended_key: str | None
    entries: tuple[EvaluatedOption, ...]

    def eligible_entries(self) -> list[EvaluatedOption]:
        return [e for e in self.entries if e.gates.overall_state != "fail"]


def evaluate_sourcing_matrix(
    case_name: str,
    demand: WorkloadDemand,
    options: list[SourcingOption],
    req: HardGateRequirement,
    fte_month_usd: float,
    horizon_months: int = 36,
    annual_wacc: float = 0.10,
    annual_gpu_price_drop: float = 0.20,
    tie_band_fraction: float = 0.15,
    weights: ResidualWeights | None = None,
) -> EvaluationReport:
    """Run the 3-layer sourcing evaluation matrix across all candidate options."""
    w = weights or ResidualWeights()
    raw: list[tuple[SourcingOption, GateEvaluation, SourcingCostBreakdown, float, float]] = []

    for opt in options:
        bd = evaluate_option_monthly_cost(demand, opt, fte_month_usd)
        gate_ev = evaluate_hard_gates(opt, req, exit_working_days=bd.exit_working_days)
        npv = option_horizon_npv(
            demand=demand,
            option=opt,
            fte_month_usd=fte_month_usd,
            horizon_months=horizon_months,
            annual_wacc=annual_wacc,
            annual_gpu_price_drop=annual_gpu_price_drop,
        )
        res = residual_score(opt, w)
        raw.append((opt, gate_ev, bd, npv, res))

    eligible = [x for x in raw if x[1].overall_state != "fail"]
    min_npv = min((x[3] for x in eligible), default=None)

    # Sort eligible: first by inside tie band (if inside tie band, higher residual wins; else lower NPV wins)
    def sort_key(item: tuple[SourcingOption, GateEvaluation, SourcingCostBreakdown, float, float]) -> tuple:
        _, g, _, npv, res = item
        if g.overall_state == "fail":
            return (2, npv, -res)
        assert min_npv is not None
        in_band = npv <= min_npv * (1.0 + tie_band_fraction)
        if in_band:
            # Prefer passing over unknown slightly only on exact tie; primary tie-breaker is residual score
            return (0, -res, npv)
        return (1, npv, -res)

    ordered = sorted(raw, key=sort_key)

    entries: list[EvaluatedOption] = []
    rank_counter = 0
    for opt, g, bd, npv, res in ordered:
        in_band = (g.overall_state != "fail" and min_npv is not None and npv <= min_npv * (1.0 + tie_band_fraction))
        if g.overall_state != "fail":
            rank_counter += 1
            r_num: int | None = rank_counter
        else:
            r_num = None
        entries.append(
            EvaluatedOption(
                option=opt,
                gates=g,
                monthly=bd,
                npv_36m_usd=npv,
                residual=res,
                within_tie_band=in_band,
                rank_among_eligible=r_num,
            )
        )

    rec_key = entries[0].option.key if entries and entries[0].gates.overall_state != "fail" else None
    return EvaluationReport(
        case_name=case_name,
        tie_band_fraction=tie_band_fraction,
        recommended_key=rec_key,
        entries=tuple(entries),
    )


@dataclass(frozen=True)
class StressGridRow:
    """One deterministic stress scenario across candidate options."""
    scenario_id: str
    demand_multiplier: float
    market_price_multiplier: float
    annual_gpu_price_drop: float
    npv_by_option: dict[str, float]
    winner_key: str


def run_deterministic_stress_grid(
    demand: WorkloadDemand,
    options: list[SourcingOption],
    fte_month_usd: float,
    horizon_months: int = 36,
    annual_wacc: float = 0.10,
) -> list[StressGridRow]:
    """Run +/-40% demand shift x +/-40% GPU market price shift + steep compression scenarios."""
    scenarios = [
        ("baseline_20pct_drop", 1.0, 1.0, 0.20),
        ("demand_down_40", 0.60, 1.0, 0.20),
        ("demand_up_40", 1.40, 1.0, 0.20),
        ("gpu_price_down_40", 1.0, 0.60, 0.25),
        ("gpu_price_up_40", 1.0, 1.40, 0.05),
        ("demand_down_40_price_down_40", 0.60, 0.60, 0.30),
        ("demand_up_40_price_up_40", 1.40, 1.40, 0.05),
        ("steep_compression_35pct_yr", 1.0, 1.0, 0.35),
    ]
    rows: list[StressGridRow] = []
    for sid, d_m, p_m, drop in scenarios:
        npvs: dict[str, float] = {}
        for opt in options:
            npvs[opt.key] = option_horizon_npv(
                demand=demand,
                option=opt,
                fte_month_usd=fte_month_usd,
                horizon_months=horizon_months,
                annual_wacc=annual_wacc,
                demand_multiplier=d_m,
                initial_market_price_mult=p_m,
                annual_gpu_price_drop=drop,
            )
        winner = min(npvs, key=lambda k: npvs[k])
        rows.append(
            StressGridRow(
                scenario_id=sid,
                demand_multiplier=d_m,
                market_price_multiplier=p_m,
                annual_gpu_price_drop=drop,
                npv_by_option=npvs,
                winner_key=winner,
            )
        )
    return rows


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for seeded Monte Carlo sourcing simulation."""
    trials: int = 1000
    seed: int = 20261128
    horizon_months: int = 36
    annual_wacc: float = 0.10
    # Triangular / uniform uncertainty bounds matching +/-40% demand & GPU-price shifts
    demand_mult_low: float = 0.60
    demand_mult_mode: float = 1.00
    demand_mult_high: float = 1.40
    annual_demand_growth_low: float = -0.10
    annual_demand_growth_mode: float = 0.12
    annual_demand_growth_high: float = 0.35
    price_mult_low: float = 0.60
    price_mult_mode: float = 0.95
    price_mult_high: float = 1.40
    annual_price_drop_low: float = 0.05
    annual_price_drop_mode: float = 0.22
    annual_price_drop_high: float = 0.40
    power_mult_low: float = 0.90
    power_mult_high: float = 1.25
    preemption_mult_low: float = 0.50
    preemption_mult_high: float = 2.50


@dataclass(frozen=True)
class MonteCarloOptionSummary:
    """Distributional risk statistics for one option across Monte Carlo trials."""
    option_key: str
    mean_npv_usd: float
    p50_npv_usd: float
    p90_npv_usd: float
    p95_npv_usd: float
    cvar90_npv_usd: float
    win_rate: float
    mean_regret_usd: float
    p95_regret_usd: float
    max_regret_usd: float


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def run_monte_carlo_sourcing(
    demand: WorkloadDemand,
    options: list[SourcingOption],
    fte_month_usd: float,
    cfg: MonteCarloConfig | None = None,
) -> dict[str, MonteCarloOptionSummary]:
    """Run seeded Monte Carlo simulation across `options` using pure stdlib RNG (Tier T0 CPU).

    Evaluates NPV, CVaR(90%), win-rate, and ex-post regret across joint demand, GPU price
    compression, power tariff, and preemption shocks.
    """
    if not options:
        raise ValueError("options must be non-empty")
    c = cfg or MonteCarloConfig()
    rng = random.Random(c.seed)

    npv_samples: dict[str, list[float]] = {opt.key: [] for opt in options}
    regret_samples: dict[str, list[float]] = {opt.key: [] for opt in options}
    wins: dict[str, int] = {opt.key: 0 for opt in options}

    # Pre-sample scenario parameters once per trial so all options face identical market paths (common random numbers)
    for _ in range(c.trials):
        d_mult = rng.triangular(c.demand_mult_low, c.demand_mult_high, c.demand_mult_mode)
        d_growth = rng.triangular(c.annual_demand_growth_low, c.annual_demand_growth_high, c.annual_demand_growth_mode)
        p_mult = rng.triangular(c.price_mult_low, c.price_mult_high, c.price_mult_mode)
        p_drop = rng.triangular(c.annual_price_drop_low, c.annual_price_drop_high, c.annual_price_drop_mode)
        pwr_mult = rng.uniform(c.power_mult_low, c.power_mult_high)
        pre_mult = rng.uniform(c.preemption_mult_low, c.preemption_mult_high)

        trial_npvs: dict[str, float] = {}
        for opt in options:
            # Evaluate at representative mid-year points (months 6, 18, 30) weighted by 12-month annuity factors
            # for 3-year horizons to keep 2,000 trials fast (<0.5s) while remaining exact for piecewise-annual contracts.
            if c.horizon_months == 36:
                npv = 0.0
                for yr in range(3):
                    mid_y = yr + 0.5
                    ym_d = d_mult * ((1.0 + d_growth) ** mid_y)
                    ym_p = max(0.20, p_mult * ((1.0 - p_drop) ** mid_y))
                    # Renewal re-pricing for 12-month contracts
                    opt_yr = opt
                    if opt.contract.pricing_model == "per_gpu_hour" and opt.contract.commitment_months == 12 and yr > 0:
                        ren_p = max(0.20, p_mult * ((1.0 - p_drop) ** yr))
                        renewed_c = type(opt.contract)(
                            **{**opt.contract.__dict__, "committed_gpu_hr_usd": opt.contract.committed_gpu_hr_usd * ren_p}
                        )
                        opt_yr = SourcingOption(
                            key=opt.key,
                            category=opt.category,
                            label=opt.label,
                            deployment_mode=opt.deployment_mode,
                            contract=renewed_c,
                            risk=opt.risk,
                            target_util=opt.target_util,
                        )
                    bd = evaluate_option_monthly_cost(
                        demand=demand,
                        option=opt_yr,
                        fte_month_usd=fte_month_usd,
                        demand_multiplier=ym_d,
                        market_gpu_price_multiplier=ym_p,
                        power_price_multiplier=pwr_mult,
                        preemption_multiplier=pre_mult,
                    )
                    # Sum exact monthly discount factors for the 12 months of year `yr`
                    yr_df_sum = sum(discount_factor(c.annual_wacc, yr * 12 + m) for m in range(1, 13))
                    npv += bd.total_monthly_usd * yr_df_sum
                trial_npvs[opt.key] = npv
            else:
                trial_npvs[opt.key] = option_horizon_npv(
                    demand=demand,
                    option=opt,
                    fte_month_usd=fte_month_usd,
                    horizon_months=c.horizon_months,
                    annual_wacc=c.annual_wacc,
                    demand_multiplier=d_mult,
                    annual_demand_growth=d_growth,
                    initial_market_price_mult=p_mult,
                    annual_gpu_price_drop=p_drop,
                    power_price_multiplier=pwr_mult,
                    preemption_multiplier=pre_mult,
                )

        best_key = min(trial_npvs, key=lambda k: trial_npvs[k])
        best_val = trial_npvs[best_key]
        wins[best_key] += 1
        for k, val in trial_npvs.items():
            npv_samples[k].append(val)
            regret_samples[k].append(val - best_val)

    summaries: dict[str, MonteCarloOptionSummary] = {}
    for opt in options:
        k = opt.key
        s_npv = sorted(npv_samples[k])
        s_reg = sorted(regret_samples[k])
        tail_start = max(0, int(math.floor(0.90 * len(s_npv))))
        cvar90 = statistics.fmean(s_npv[tail_start:])
        summaries[k] = MonteCarloOptionSummary(
            option_key=k,
            mean_npv_usd=round(statistics.fmean(s_npv), 2),
            p50_npv_usd=round(_percentile(s_npv, 0.50), 2),
            p90_npv_usd=round(_percentile(s_npv, 0.90), 2),
            p95_npv_usd=round(_percentile(s_npv, 0.95), 2),
            cvar90_npv_usd=round(cvar90, 2),
            win_rate=round(wins[k] / c.trials, 4),
            mean_regret_usd=round(statistics.fmean(s_reg), 2),
            p95_regret_usd=round(_percentile(s_reg, 0.95), 2),
            max_regret_usd=round(s_reg[-1], 2),
        )
    return summaries


@dataclass(frozen=True)
class PortfolioSlice:
    """One workload slice assigned to a specific sourcing option inside a blended portfolio."""
    slice_name: str
    demand: WorkloadDemand
    option: SourcingOption


def evaluate_blended_portfolio(
    slices: list[PortfolioSlice],
    shared_ops_fte: float,
    fte_month_usd: float,
    shared_standby_usd: float = 0.0,
    demand_multiplier: float = 1.0,
    market_gpu_price_multiplier: float = 1.0,
) -> dict[str, object]:
    """Evaluate a blended sourcing portfolio avoiding double-counting of shared platform FTEs.

    Each slice pays its own compute, burst, egress, spares, preemption, and vendor-change reserve;
    shared platform engineering headcount (`shared_ops_fte`) and shared sovereign standby
    (`shared_standby_usd`) are accounted once at the portfolio level.
    """
    slice_results: list[dict[str, object]] = []
    direct_total = 0.0
    reserve_total = 0.0
    egress_total = 0.0
    max_exit_days = 0.0

    for sl in slices:
        # Evaluate slice with ops_fte=0 and standby=0 so shared overhead is counted once
        zero_shared_risk = type(sl.option.risk)(
            **{**sl.option.risk.__dict__, "ops_fte": 0.0, "standby_monthly_usd": 0.0}
        )
        slice_opt = SourcingOption(
            key=sl.option.key,
            category=sl.option.category,
            label=sl.option.label,
            deployment_mode=sl.option.deployment_mode,
            contract=sl.option.contract,
            risk=zero_shared_risk,
            target_util=sl.option.target_util,
        )
        bd = evaluate_option_monthly_cost(
            demand=sl.demand,
            option=slice_opt,
            fte_month_usd=fte_month_usd,
            demand_multiplier=demand_multiplier,
            market_gpu_price_multiplier=market_gpu_price_multiplier,
        )
        direct_total += (
            bd.compute_or_token_usd
            + bd.burst_or_overflow_usd
            + bd.power_and_colo_usd
            + bd.spares_and_rma_usd
            + bd.preemption_overhead_usd
            + bd.egress_usd
        )
        reserve_total += bd.vendor_change_reserve_usd
        egress_total += bd.egress_usd
        max_exit_days = max(max_exit_days, bd.exit_working_days)
        slice_results.append({
            "slice_name": sl.slice_name,
            "option_key": sl.option.key,
            "category": sl.option.category,
            "monthly_direct_usd": round(bd.total_monthly_usd, 2),
            "egress_usd": bd.egress_usd,
            "provisioned_gpus": bd.provisioned_gpus,
            "exit_working_days": bd.exit_working_days,
        })

    people_usd = round(shared_ops_fte * fte_month_usd, 2)
    total_monthly = round(direct_total + reserve_total + people_usd + shared_standby_usd, 2)
    return {
        "slices": slice_results,
        "direct_infra_usd": round(direct_total, 2),
        "egress_usd": round(egress_total, 2),
        "people_usd": people_usd,
        "vendor_change_reserve_usd": round(reserve_total, 2),
        "shared_standby_usd": round(shared_standby_usd, 2),
        "total_monthly_usd": total_monthly,
        "max_exit_working_days": round(max_exit_days, 2),
    }
