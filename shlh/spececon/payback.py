"""Specialisation payback period, break-even volume V*, 24-month DCF/NPV,
tornado sensitivity, and 2D economic dominance engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.spececon.lifecycle import (
    FX_INR_PER_USD,
    LifecycleCostSpec,
    LoadedUpfrontBreakdown,
    ServingOptionSpec,
    compare_three_archetypes,
    compute_upfront_lifecycle_cost,
    quality_adjusted_unit_cost,
)


@dataclass(frozen=True)
class MonthlyCashFlowRow:
    """Single month in the discounted cash-flow (DCF) schedule."""

    month: int
    incumbent_monthly_usd: float
    specialised_variable_usd: float
    fixed_and_ops_usd: float
    refresh_event_usd: float
    net_cash_flow_usd: float
    discounted_cash_flow_usd: float
    cumulative_cash_flow_usd: float
    cumulative_discounted_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PaybackResult:
    """Complete financial appraisal of a specialisation candidate."""

    workload: str
    incumbent_label: str
    specialised_label: str
    monthly_volume: int
    horizon_months: int
    annual_discount_rate: float
    annual_api_deflation_rate: float

    # Unit economics (Month 1 baseline)
    incumbent_unit_cost_usd: float
    specialised_unit_cost_usd: float
    compute_saving_per_call_usd: float
    quality_saving_per_call_usd: float
    net_unit_margin_delta_u_usd: float
    incumbent_cdca_usd: float
    specialised_cdca_usd: float

    # Upfront & steady-state maintenance
    upfront_breakdown: LoadedUpfrontBreakdown
    gross_monthly_variable_saving_usd: float
    steady_net_monthly_contribution_usd: float
    pre_refresh_operating_cash_flow_usd: float

    # Payback & break-even volumes
    simple_payback_months: Optional[float]
    operating_payback_months: Optional[float]
    discounted_payback_months: Optional[float]
    compute_only_payback_months: Optional[float]
    double_dip_after_refresh: bool
    breakeven_floor_volume: Optional[float]
    breakeven_simple_horizon_volume: Optional[float]
    breakeven_npv_volume: Optional[float]
    volume_headroom_ratio: Optional[float]

    # Horizon returns
    npv_12m_usd: float
    npv_24m_usd: float
    npv_24m_inr_lakh: float
    undiscounted_net_24m_usd: float
    total_refresh_tax_24m_usd: float
    profitability_index: float
    roi_24m_pct: float
    verdict: str
    schedule: Tuple[MonthlyCashFlowRow, ...]

    def to_summary_dict(self, include_schedule: bool = False) -> Dict[str, object]:
        d = asdict(self)
        if not include_schedule:
            d.pop("schedule", None)
        return d


def _annuity_factor(monthly_rate: float, periods: int) -> float:
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if abs(monthly_rate) < 1e-12:
        return float(periods)
    return (1.0 - (1.0 + monthly_rate) ** (-periods)) / monthly_rate


def breakeven_monthly_volume(
    upfront_c0_usd: float,
    net_unit_margin_delta_u_usd: float,
    ongoing_fixed_and_ops_monthly_usd: float,
    refresh_event_usd: float,
    refresh_cadence_months: int,
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
) -> Dict[str, Optional[float]]:
    """Compute exact closed-form break-even monthly volumes V*:

    1. ``v_floor``: steady-state volume covering ongoing ops, serving floor and
       amortised refresh tax alone (zero CapEx recovery).
    2. ``v_simple_horizon``: undiscounted volume that recovers C_0 plus steady
       maintenance over ``horizon_months``.
    3. ``v_npv``: exact discounted break-even volume where NPV(V*_NPV) = 0 with
       discrete refresh events at months m in {T_refresh, 2*T_refresh, ... < H}.

    Returns ``None`` (representing infinity / mathematically unreachable) when
    ``net_unit_margin_delta_u_usd <= 0``.
    """
    if upfront_c0_usd < 0 or refresh_event_usd < 0:
        raise ValueError("upfront_c0_usd and refresh_event_usd cannot be negative")
    if refresh_cadence_months < 1 or horizon_months < 1:
        raise ValueError("refresh_cadence_months and horizon_months must be >= 1")

    if net_unit_margin_delta_u_usd <= 0.0:
        return {
            "v_floor": None,
            "v_simple_horizon": None,
            "v_npv": None,
        }

    amort_refresh = refresh_event_usd / refresh_cadence_months
    steady_maint = ongoing_fixed_and_ops_monthly_usd + amort_refresh

    v_floor = max(0.0, steady_maint / net_unit_margin_delta_u_usd)
    v_simple = max(
        0.0,
        ((upfront_c0_usd / horizon_months) + steady_maint) / net_unit_margin_delta_u_usd,
    )

    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    ann = _annuity_factor(r_m, horizon_months)
    pv_fixed = ongoing_fixed_and_ops_monthly_usd * ann
    pv_refresh = sum(
        refresh_event_usd / ((1.0 + r_m) ** m)
        for m in range(refresh_cadence_months, horizon_months, refresh_cadence_months)
    )
    v_npv = max(0.0, (upfront_c0_usd + pv_fixed + pv_refresh) / (net_unit_margin_delta_u_usd * ann))

    return {
        "v_floor": round(v_floor, 1),
        "v_simple_horizon": round(v_simple, 1),
        "v_npv": round(v_npv, 1),
    }


def _first_crossing_month(
    series: Sequence[float],
    initial_balance: float,
) -> Optional[float]:
    """Interpolate the first month t >= 0 where cumulative balance crosses >= 0."""
    if initial_balance >= 0.0:
        return 0.0
    prev = initial_balance
    for idx, val in enumerate(series, start=1):
        if val >= 0.0:
            delta = val - prev
            if delta <= 0.0:
                return float(idx)
            frac = -prev / delta
            return round((idx - 1) + frac, 2)
        prev = val
    return None


def evaluate_specialisation_economics(
    workload: str,
    monthly_volume: int,
    incumbent_var_usd_per_call: float,
    incumbent_retry_rate: float,
    incumbent_accuracy: float,
    specialised_var_usd_per_call: float,
    specialised_retry_rate: float,
    specialised_accuracy: float,
    error_cost_usd: float,
    lifecycle_spec: LifecycleCostSpec,
    incumbent_fixed_monthly_usd: float = 0.0,
    incumbent_label: str = "Commercial API",
    specialised_label: str = "Specialised 8B LoRA",
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
    annual_api_deflation_rate: float = 0.0,
    fx_inr_per_usd: float = FX_INR_PER_USD,
) -> PaybackResult:
    """Run full-lifecycle specialisation payback, break-even and DCF/NPV appraisal."""
    if monthly_volume <= 0:
        raise ValueError("monthly_volume must be positive")
    if horizon_months < 1:
        raise ValueError("horizon_months must be >= 1")
    if not (-0.5 <= annual_api_deflation_rate < 0.9):
        raise ValueError("annual_api_deflation_rate out of reasonable bounds [-0.5, 0.9)")

    upfront = compute_upfront_lifecycle_cost(lifecycle_spec, fx_inr_per_usd=fx_inr_per_usd)
    c0 = upfront.total_upfront_c0_usd

    inc_inf_eff = incumbent_var_usd_per_call * (1.0 + incumbent_retry_rate)
    spec_inf_eff = specialised_var_usd_per_call * (1.0 + specialised_retry_rate)

    u_inc = quality_adjusted_unit_cost(
        incumbent_var_usd_per_call, incumbent_retry_rate, incumbent_accuracy, error_cost_usd
    )
    u_spec = quality_adjusted_unit_cost(
        specialised_var_usd_per_call,
        specialised_retry_rate,
        specialised_accuracy,
        error_cost_usd,
    )

    compute_delta = inc_inf_eff - spec_inf_eff
    quality_delta = (specialised_accuracy - incumbent_accuracy) * error_cost_usd
    delta_u = u_inc - u_spec

    inc_cdca = (u_inc + incumbent_fixed_monthly_usd / monthly_volume) / incumbent_accuracy
    spec_cdca = (
        u_spec
        + (upfront.steady_monthly_maintenance_usd + c0 / horizon_months) / monthly_volume
    ) / specialised_accuracy

    gross_monthly_var_saving = monthly_volume * delta_u + incumbent_fixed_monthly_usd
    fixed_ops_delta = (
        upfront.ongoing_ops_monthly_usd + upfront.fixed_serving_delta_monthly_usd
    )
    pre_refresh_op_cf = gross_monthly_var_saving - fixed_ops_delta
    steady_net_cf = gross_monthly_var_saving - upfront.steady_monthly_maintenance_usd

    simple_payback = (
        round(c0 / steady_net_cf, 2) if steady_net_cf > 0.0 else None
    )
    op_payback = (
        round(c0 / pre_refresh_op_cf, 2) if pre_refresh_op_cf > 0.0 else None
    )

    # Compute-only payback (setting accuracy delta = 0)
    compute_only_net = (
        monthly_volume * compute_delta
        + incumbent_fixed_monthly_usd
        - upfront.steady_monthly_maintenance_usd
    )
    compute_only_payback = (
        round(c0 / compute_only_net, 2) if compute_only_net > 0.0 else None
    )

    # Exact monthly DCF schedule with discrete refresh events & optional API deflation
    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    defl_m = (1.0 - annual_api_deflation_rate) ** (1.0 / 12.0)

    schedule: List[MonthlyCashFlowRow] = []
    cum_cf = -c0
    cum_dcf = -c0
    npv_12m = -c0
    total_refresh_24m = 0.0
    crossed_positive_once = False
    double_dip = False

    for m in range(1, horizon_months + 1):
        # Incumbent inference tokens deflate; human error rework remains constant
        inc_inf_m = inc_inf_eff * (defl_m ** (m - 1))
        inc_err_m = (1.0 - incumbent_accuracy) * error_cost_usd
        inc_month_cost = monthly_volume * (inc_inf_m + inc_err_m) + incumbent_fixed_monthly_usd

        spec_var_month = monthly_volume * u_spec
        is_refresh = (
            upfront.single_refresh_event_usd > 0.0
            and m < horizon_months
            and (m % lifecycle_spec.refresh_cadence_months == 0)
        )
        refresh_m = upfront.single_refresh_event_usd if is_refresh else 0.0
        total_refresh_24m += refresh_m

        net_cf_m = inc_month_cost - spec_var_month - fixed_ops_delta - refresh_m
        disc_cf_m = net_cf_m / ((1.0 + r_m) ** m)

        cum_cf += net_cf_m
        cum_dcf += disc_cf_m

        if cum_cf >= 0.0:
            crossed_positive_once = True
        elif crossed_positive_once and cum_cf < 0.0:
            double_dip = True

        if m == min(12, horizon_months):
            npv_12m = cum_dcf

        schedule.append(
            MonthlyCashFlowRow(
                month=m,
                incumbent_monthly_usd=round(inc_month_cost, 2),
                specialised_variable_usd=round(spec_var_month, 2),
                fixed_and_ops_usd=round(fixed_ops_delta, 2),
                refresh_event_usd=round(refresh_m, 2),
                net_cash_flow_usd=round(net_cf_m, 2),
                discounted_cash_flow_usd=round(disc_cf_m, 2),
                cumulative_cash_flow_usd=round(cum_cf, 2),
                cumulative_discounted_usd=round(cum_dcf, 2),
            )
        )

    disc_payback = _first_crossing_month(
        [row.cumulative_discounted_usd for row in schedule],
        initial_balance=-c0,
    )

    be = breakeven_monthly_volume(
        upfront_c0_usd=c0,
        net_unit_margin_delta_u_usd=delta_u,
        ongoing_fixed_and_ops_monthly_usd=max(0.0, fixed_ops_delta - incumbent_fixed_monthly_usd),
        refresh_event_usd=upfront.single_refresh_event_usd,
        refresh_cadence_months=lifecycle_spec.refresh_cadence_months,
        horizon_months=horizon_months,
        annual_discount_rate=annual_discount_rate,
    )

    v_npv = be["v_npv"]
    headroom = (
        round(monthly_volume / v_npv, 2) if (v_npv is not None and v_npv > 0) else None
    )

    npv_24m = cum_dcf
    pv_inflows = npv_24m + c0
    prof_idx = (pv_inflows / c0) if c0 > 0 else 0.0
    roi_pct = (100.0 * cum_cf / c0) if c0 > 0 else 0.0

    # Governance verdict classification
    if delta_u <= 0.0:
        verdict = "NO_GO_NEGATIVE_UNIT_MARGIN"
    elif npv_24m <= 0.0 or (disc_payback is None):
        verdict = "NO_GO_NEGATIVE_NPV"
    elif simple_payback is not None and simple_payback <= 4.0 and prof_idx >= 3.0 and not double_dip:
        verdict = "STRONG_GO"
    elif simple_payback is not None and simple_payback <= 9.0 and prof_idx >= 1.5:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "DEFER_UNADAPTED"

    return PaybackResult(
        workload=workload,
        incumbent_label=incumbent_label,
        specialised_label=specialised_label,
        monthly_volume=monthly_volume,
        horizon_months=horizon_months,
        annual_discount_rate=annual_discount_rate,
        annual_api_deflation_rate=annual_api_deflation_rate,
        incumbent_unit_cost_usd=round(u_inc, 6),
        specialised_unit_cost_usd=round(u_spec, 6),
        compute_saving_per_call_usd=round(compute_delta, 6),
        quality_saving_per_call_usd=round(quality_delta, 6),
        net_unit_margin_delta_u_usd=round(delta_u, 6),
        incumbent_cdca_usd=round(inc_cdca, 6),
        specialised_cdca_usd=round(spec_cdca, 6),
        upfront_breakdown=upfront,
        gross_monthly_variable_saving_usd=round(gross_monthly_var_saving, 2),
        steady_net_monthly_contribution_usd=round(steady_net_cf, 2),
        pre_refresh_operating_cash_flow_usd=round(pre_refresh_op_cf, 2),
        simple_payback_months=simple_payback,
        operating_payback_months=op_payback,
        discounted_payback_months=disc_payback,
        compute_only_payback_months=compute_only_payback,
        double_dip_after_refresh=double_dip,
        breakeven_floor_volume=be["v_floor"],
        breakeven_simple_horizon_volume=be["v_simple_horizon"],
        breakeven_npv_volume=v_npv,
        volume_headroom_ratio=headroom,
        npv_12m_usd=round(npv_12m, 2),
        npv_24m_usd=round(npv_24m, 2),
        npv_24m_inr_lakh=round((npv_24m * fx_inr_per_usd) / 100_000.0, 2),
        undiscounted_net_24m_usd=round(cum_cf, 2),
        total_refresh_tax_24m_usd=round(total_refresh_24m, 2),
        profitability_index=round(prof_idx, 2),
        roi_24m_pct=round(roi_pct, 1),
        verdict=verdict,
        schedule=tuple(schedule),
    )


@dataclass(frozen=True)
class TornadoDriver:
    """One-at-a-time (OAT) sensitivity driver for 24-month NPV tornado chart."""

    driver_name: str
    low_label: str
    high_label: str
    base_npv_usd: float
    low_case_npv_usd: float
    high_case_npv_usd: float
    swing_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_tornado_sensitivity(
    workload: str,
    monthly_volume: int,
    incumbent_var_usd_per_call: float,
    incumbent_retry_rate: float,
    incumbent_accuracy: float,
    specialised_var_usd_per_call: float,
    specialised_retry_rate: float,
    specialised_accuracy: float,
    error_cost_usd: float,
    lifecycle_spec: LifecycleCostSpec,
    incumbent_fixed_monthly_usd: float = 0.0,
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
) -> List[TornadoDriver]:
    """Compute ranked OAT tornado sensitivity drivers on 24-month NPV."""

    def _eval(**overrides) -> float:
        spec = overrides.pop("lifecycle_spec", lifecycle_spec)
        params = dict(
            workload=workload,
            monthly_volume=monthly_volume,
            incumbent_var_usd_per_call=incumbent_var_usd_per_call,
            incumbent_retry_rate=incumbent_retry_rate,
            incumbent_accuracy=incumbent_accuracy,
            specialised_var_usd_per_call=specialised_var_usd_per_call,
            specialised_retry_rate=specialised_retry_rate,
            specialised_accuracy=specialised_accuracy,
            error_cost_usd=error_cost_usd,
            lifecycle_spec=spec,
            incumbent_fixed_monthly_usd=incumbent_fixed_monthly_usd,
            horizon_months=horizon_months,
            annual_discount_rate=annual_discount_rate,
            annual_api_deflation_rate=0.0,
        )
        params.update(overrides)
        return evaluate_specialisation_economics(**params).npv_24m_usd

    base_npv = _eval()

    acc_low = max(0.01, specialised_accuracy - 0.005)
    acc_high = min(0.999, specialised_accuracy + 0.005)

    specs = [
        (
            "Accuracy delta (±0.5 pp)",
            f"{acc_low * 100:.2f}%",
            f"{acc_high * 100:.2f}%",
            _eval(specialised_accuracy=acc_low),
            _eval(specialised_accuracy=acc_high),
        ),
        (
            "Monthly call volume (±30%)",
            f"{int(round(monthly_volume * 0.7)):,}/mo",
            f"{int(round(monthly_volume * 1.3)):,}/mo",
            _eval(monthly_volume=max(1, int(round(monthly_volume * 0.7)))),
            _eval(monthly_volume=int(round(monthly_volume * 1.3))),
        ),
        (
            "API price deflation (0% vs 35%/yr)",
            "35%/yr drop",
            "0%/yr flat",
            _eval(annual_api_deflation_rate=0.35),
            base_npv,
        ),
        (
            "Base-model refresh cadence (6 vs 12 mo)",
            "Every 6 mo",
            "Every 12 mo",
            _eval(lifecycle_spec=replace(lifecycle_spec, refresh_cadence_months=6)),
            _eval(lifecycle_spec=replace(lifecycle_spec, refresh_cadence_months=12)),
        ),
        (
            "Ongoing ops FTE (±50%)",
            f"{lifecycle_spec.ongoing_ops_fte_fraction * 1.5:.2f} FTE",
            f"{lifecycle_spec.ongoing_ops_fte_fraction * 0.5:.2f} FTE",
            _eval(
                lifecycle_spec=replace(
                    lifecycle_spec,
                    ongoing_ops_fte_fraction=lifecycle_spec.ongoing_ops_fte_fraction * 1.5,
                )
            ),
            _eval(
                lifecycle_spec=replace(
                    lifecycle_spec,
                    ongoing_ops_fte_fraction=lifecycle_spec.ongoing_ops_fte_fraction * 0.5,
                )
            ),
        ),
        (
            "Experiment sweep multiplier (5x vs 15x)",
            "15x GPU sweep",
            "5x GPU sweep",
            _eval(lifecycle_spec=replace(lifecycle_spec, experiment_multiplier=15.0)),
            _eval(lifecycle_spec=replace(lifecycle_spec, experiment_multiplier=5.0)),
        ),
        (
            "Discount rate / WACC (8% vs 18%)",
            "18% WACC",
            "8% WACC",
            _eval(annual_discount_rate=0.18),
            _eval(annual_discount_rate=0.08),
        ),
    ]

    drivers = [
        TornadoDriver(
            driver_name=name,
            low_label=lo_lbl,
            high_label=hi_lbl,
            base_npv_usd=round(base_npv, 2),
            low_case_npv_usd=round(lo_npv, 2),
            high_case_npv_usd=round(hi_npv, 2),
            swing_usd=round(abs(hi_npv - lo_npv), 2),
        )
        for name, lo_lbl, hi_lbl, lo_npv, hi_npv in specs
    ]
    drivers.sort(key=lambda d: d.swing_usd, reverse=True)
    return drivers


@dataclass(frozen=True)
class DominanceCell:
    """Single point on the 2D economic dominance surface."""

    monthly_volume: int
    refresh_cadence_months: int
    winning_archetype: str
    frontier_npv_cost_usd: float
    unadapted_mid_npv_cost_usd: float
    specialised_8b_npv_cost_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_dominance_map(
    volumes: Sequence[int],
    refresh_cadences: Sequence[int],
    frontier_option: ServingOptionSpec,
    unadapted_mid_option: ServingOptionSpec,
    specialised_8b_option: ServingOptionSpec,
    error_cost_usd: float,
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
) -> List[DominanceCell]:
    """Evaluate lowest-NPV-cost archetype over a (volume x refresh_cadence) grid."""
    cells: List[DominanceCell] = []
    for cad in refresh_cadences:
        spec_opt = replace(specialised_8b_option, refresh_cadence_months=cad)
        for vol in volumes:
            rows = compare_three_archetypes(
                [frontier_option, unadapted_mid_option, spec_opt],
                monthly_volume=vol,
                error_cost_usd=error_cost_usd,
                horizon_months=horizon_months,
                annual_discount_rate=annual_discount_rate,
            )
            by_arch = {r.archetype: r.horizon_npv_cost_usd for r in rows}
            winner = min(rows, key=lambda r: r.horizon_npv_cost_usd).archetype
            cells.append(
                DominanceCell(
                    monthly_volume=int(vol),
                    refresh_cadence_months=int(cad),
                    winning_archetype=winner,
                    frontier_npv_cost_usd=by_arch["frontier_api"],
                    unadapted_mid_npv_cost_usd=by_arch["unadapted_medium"],
                    specialised_8b_npv_cost_usd=by_arch["specialised_8b"],
                )
            )
    return cells
