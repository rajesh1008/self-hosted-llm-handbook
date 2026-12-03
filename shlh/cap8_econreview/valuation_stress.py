"""Blueprint §14 #12 — Self-Hosted vs Commercial-Retained NPV/IRR/Payback & Price-Cut Stress-Tester.

Implements deterministic 36-month cash-flow modelling, discounted NPV, annualised IRR,
linear-interpolated simple and discounted payback, commercial API price-cut stress grids
(including Farah Siddiqui's mandatory 40% API price-cut test), exact break-even price-cut
thresholds, and a mathematical comparison against a dogmatic "100% self-hosted" counterfactual.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from shlh.cap8_econreview.pnl_reconciler import (
    FTE_FULLY_LOADED_MONTHLY_USD,
    STEADY_STATE_FTES,
    YEAR1_FTE_RAMP,
    YEAR1_MONTHLY_GROWTH_RATE,
    YEAR1_SEASONAL_FACTORS,
    default_non_recurring_events,
    default_ref_arch_20_fleet,
    default_saffron_workloads,
    reconcile_twelve_month_pnl,
    usd_to_inr_crore,
    usd_to_inr_lakh,
)

DEFAULT_ANNUAL_WACC: float = 0.12  # 12% Indian enterprise hurdle rate (synthetic case assumption)
HORIZON_MONTHS: int = 36


@dataclass(frozen=True)
class ValuationScenario:
    """Parameter set for a 36-month NPV/IRR/payback scenario."""

    name: str
    api_price_cut_pct: float  # e.g. 0.40 for a 40% commercial LLM API price cut
    api_cut_start_month: int  # 1-indexed month when API price cut takes effect (e.g., 13 = start of Year 2)
    annual_volume_growth_pct: float  # Year 2-3 annual organic volume growth
    fte_annual_inflation_pct: float = 0.08  # 8%/yr Indian engineering salary inflation in Y2-Y3
    gpu_renewal_delta_pct: float = -0.05  # 5%/yr GPU reservation deflation in Y2-Y3
    annual_wacc: float = DEFAULT_ANNUAL_WACC
    include_audio_in_cut: bool = False  # Audio ASR pricing typically moves slower than LLM token cards


def monthly_discount_rate(annual_wacc: float) -> float:
    """Convert effective annual WACC to equivalent monthly compounding rate."""
    if annual_wacc <= -1.0:
        raise ValueError("annual_wacc must be strictly greater than -1.0")
    return (1.0 + annual_wacc) ** (1.0 / 12.0) - 1.0


def compute_npv(cashflows: list[float], annual_wacc: float = DEFAULT_ANNUAL_WACC) -> float:
    """Compute exact 36-month NPV with end-of-month discounting from month 1..N."""
    r_m = monthly_discount_rate(annual_wacc)
    return sum(cf / ((1.0 + r_m) ** m) for m, cf in enumerate(cashflows, start=1))


def compute_irr(cashflows: list[float], tol: float = 1e-8, max_iter: int = 200) -> float | None:
    """Compute annualised IRR = (1 + r_m)^12 - 1 by bracketed bisection.

    Returns None when cash flows never change sign (e.g., always positive or always negative)
    or no finite real root exists in (-0.95, +1.0) monthly rate.
    """
    if not cashflows:
        return None
    has_neg = any(c < 0 for c in cashflows)
    has_pos = any(c > 0 for c in cashflows)
    if not (has_neg and has_pos):
        return None

    def _npv_m(r_m: float) -> float:
        return sum(cf / ((1.0 + r_m) ** m) for m, cf in enumerate(cashflows, start=1))

    # Find a bracket [low, high] where NPV changes sign
    low = -0.50
    high = 1.00
    f_low = _npv_m(low)
    f_high = _npv_m(high)
    if f_low * f_high > 0:
        # Try wider upper bound for very fast-payback projects
        for candidate_high in (2.0, 5.0, 10.0):
            f_high = _npv_m(candidate_high)
            if f_low * f_high <= 0:
                high = candidate_high
                break
        else:
            return None

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = _npv_m(mid)
        if abs(f_mid) < tol or (high - low) < tol:
            return (1.0 + mid) ** 12 - 1.0
        if f_low * f_mid <= 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid

    mid = 0.5 * (low + high)
    return (1.0 + mid) ** 12 - 1.0


def compute_mirr(
    cashflows: list[float],
    finance_rate: float = DEFAULT_ANNUAL_WACC,
    reinvest_rate: float = DEFAULT_ANNUAL_WACC,
) -> float | None:
    """Compute annualised Modified Internal Rate of Return (MIRR).

    Compounds positive cash inflows forward to horizon N at `reinvest_rate` (WACC)
    and discounts negative outflows to t=0 at `finance_rate` (WACC), eliminating the
    unrealistic reinvestment distortion of raw IRR on opex-heavy migrations.
    """
    n = len(cashflows)
    if n == 0:
        return None
    r_fin_m = monthly_discount_rate(finance_rate)
    r_reinv_m = monthly_discount_rate(reinvest_rate)

    pv_neg = sum(-cf / ((1.0 + r_fin_m) ** m) for m, cf in enumerate(cashflows, start=1) if cf < 0)
    fv_pos = sum(cf * ((1.0 + r_reinv_m) ** (n - m)) for m, cf in enumerate(cashflows, start=1) if cf > 0)
    if pv_neg <= 0.0 or fv_pos <= 0.0:
        return None
    mirr_m = (fv_pos / pv_neg) ** (1.0 / n) - 1.0
    return (1.0 + mirr_m) ** 12 - 1.0


def compute_payback_months(cashflows: list[float]) -> float | None:
    """Compute simple cumulative cash payback period in months (linear interpolation).

    Measures the first month where cumulative net cash flow crosses from negative to >= 0
    after initial investment outlay. Returns None if cumulative cash remains negative at horizon end.
    """
    cum = 0.0
    ever_negative = False
    for m, cf in enumerate(cashflows, start=1):
        prev = cum
        cum += cf
        if prev < 0:
            ever_negative = True
        if ever_negative and prev < 0 <= cum and cf > 0:
            frac = (-prev) / cf
            return round((m - 1) + frac, 2)
        if not ever_negative and m == 1 and cum >= 0:
            return 1.0
    return None


def compute_discounted_payback_months(
    cashflows: list[float], annual_wacc: float = DEFAULT_ANNUAL_WACC
) -> float | None:
    """Compute discounted payback period in months using monthly WACC discounting."""
    r_m = monthly_discount_rate(annual_wacc)
    disc_cfs = [cf / ((1.0 + r_m) ** m) for m, cf in enumerate(cashflows, start=1)]
    return compute_payback_months(disc_cfs)


def build_36_month_cashflows(scenario: ValuationScenario) -> dict[str, Any]:
    """Construct exact 36-month counterfactual vs Ref Arch 20 cash flows for a scenario."""
    if not (0.0 <= scenario.api_price_cut_pct < 1.0):
        raise ValueError("api_price_cut_pct must be in [0.0, 1.0)")

    workloads = default_saffron_workloads()
    fleet = default_ref_arch_20_fleet()
    events = default_non_recurring_events()

    steady_gpu = sum(f.monthly_steady_usd for f in fleet if f.category == "gpu_compute")
    steady_net = sum(f.monthly_steady_usd for f in fleet if f.category == "networking_gateway")
    steady_stor = sum(f.monthly_steady_usd for f in fleet if f.category == "storage_audit")
    steady_lap = sum(f.monthly_steady_usd for f in fleet if f.category == "local_m5_fleet")

    y23_monthly_growth = (1.0 + scenario.annual_volume_growth_pct) ** (1.0 / 12.0) - 1.0
    y1_monthly_growth = (
        YEAR1_MONTHLY_GROWTH_RATE if scenario.annual_volume_growth_pct > 0 else 0.0
    )

    monthly_series: list[dict[str, Any]] = []
    net_cashflows: list[float] = []
    cum_cf = 0.0

    # Track volume multiplier continuously from M1 to M36
    vol_base = 1.0
    for month in range(1, HORIZON_MONTHS + 1):
        if month == 1:
            vol_base = 1.0
        elif month <= 12:
            vol_base *= 1.0 + y1_monthly_growth
        else:
            vol_base *= 1.0 + y23_monthly_growth

        seasonal = YEAR1_SEASONAL_FACTORS[(month - 1) % 12] if scenario.annual_volume_growth_pct > 0 else 1.0
        vol_mult = vol_base * seasonal

        # API price factor (1.0 before cut onset, 1 - cut afterwards)
        api_price_mult = (
            1.0 - scenario.api_price_cut_pct if month >= scenario.api_cut_start_month else 1.0
        )
        audio_price_mult = api_price_mult if scenario.include_audio_in_cut else 1.0

        # Year index for GPU renewal and FTE salary escalation (Y1=0, Y2=1, Y3=2)
        year_idx = (month - 1) // 12
        fte_infl = (1.0 + scenario.fte_annual_inflation_pct) ** year_idx
        gpu_infl = (1.0 + scenario.gpu_renewal_delta_pct) ** year_idx

        # Hardware & platform team costs
        if month <= 12:
            m_gpu = sum(
                f.monthly_steady_usd
                for f in fleet
                if f.category == "gpu_compute" and month >= f.active_from_month
            )
            m_net = sum(
                f.monthly_steady_usd
                for f in fleet
                if f.category == "networking_gateway" and month >= f.active_from_month
            )
            m_stor = sum(
                f.monthly_steady_usd
                for f in fleet
                if f.category == "storage_audit" and month >= f.active_from_month
            )
            m_lap = sum(
                f.monthly_steady_usd
                for f in fleet
                if f.category == "local_m5_fleet" and month >= f.active_from_month
            )
            m_fte = YEAR1_FTE_RAMP[month - 1] * FTE_FULLY_LOADED_MONTHLY_USD
            m_non_rec = sum(e.amount_usd for e in events if e.month == month)
        else:
            # Year 2-3 capacity step-up: if volume multiplier exceeds 1.35x Oct 2026 baseline, add 1x H100 + 1x L40S
            extra_gpu = (1_715.50 + 693.50) if vol_base > 1.35 else 0.0
            m_gpu = (steady_gpu + extra_gpu) * gpu_infl
            m_net = steady_net * (1.0 + 0.05 * year_idx)
            m_stor = steady_stor * (1.0 + 0.08 * year_idx)
            m_lap = steady_lap
            m_fte = STEADY_STATE_FTES * FTE_FULLY_LOADED_MONTHLY_USD * fte_infl
            m_non_rec = 0.0

        # Counterfactual commercial API vs actual retained API + serverless burst + standby
        m_cf_api = 0.0
        m_ret_api = 0.0
        m_burst = 0.0
        m_standby = 0.0

        for w in workloads:
            if month < w.active_from_month:
                continue
            token_cf = (w.steady_counterfactual_api_usd - w.audio_component_usd) * vol_mult * api_price_mult
            audio_cf = w.audio_component_usd * vol_mult * audio_price_mult
            m_cf_api += token_cf + audio_cf

            if w.cutover_month is None or month < w.cutover_month:
                mig_frac = 0.0
            else:
                mig_frac = min(1.0, (month - w.cutover_month + 1) / max(1, w.ramp_months))

            m_ret_api += (1.0 - mig_frac) * (token_cf + audio_cf) + mig_frac * (token_cf * w.retained_api_fraction)
            m_burst += mig_frac * w.serverless_burst_usd * vol_mult * (0.5 + 0.5 * api_price_mult)
            if w.standby_insurance_usd > 0 and month >= 2:
                m_standby += w.standby_insurance_usd

        m_actual = m_gpu + m_net + m_stor + m_lap + m_fte + m_ret_api + m_burst + m_standby + m_non_rec
        m_net_cf = m_cf_api - m_actual
        cum_cf += m_net_cf
        net_cashflows.append(m_net_cf)

        monthly_series.append(
            {
                "month": month,
                "counterfactual_api_usd": round(m_cf_api, 2),
                "actual_hybrid_usd": round(m_actual, 2),
                "net_cashflow_usd": round(m_net_cf, 2),
                "cumulative_cashflow_usd": round(cum_cf, 2),
            }
        )

    npv = compute_npv(net_cashflows, scenario.annual_wacc)
    irr = compute_irr(net_cashflows)
    mirr = compute_mirr(net_cashflows, scenario.annual_wacc, scenario.annual_wacc)
    payback = compute_payback_months(net_cashflows)
    disc_payback = compute_discounted_payback_months(net_cashflows, scenario.annual_wacc)
    peak_trough = min(r["cumulative_cashflow_usd"] for r in monthly_series)

    y1_net = sum(net_cashflows[0:12])
    y2_net = sum(net_cashflows[12:24])
    y3_net = sum(net_cashflows[24:36])
    y2_avg_monthly = y2_net / 12.0

    return {
        "scenario": asdict(scenario),
        "year1_net_cash_usd": round(y1_net, 2),
        "year2_net_cash_usd": round(y2_net, 2),
        "year2_avg_monthly_savings_usd": round(y2_avg_monthly, 2),
        "year3_net_cash_usd": round(y3_net, 2),
        "total_3yr_undiscounted_savings_usd": round(sum(net_cashflows), 2),
        "peak_cash_trough_usd": round(peak_trough, 2),
        "npv_3yr_usd": round(npv, 2),
        "npv_3yr_inr_crore": usd_to_inr_crore(npv),
        "irr_annual_pct": round(irr * 100.0, 2) if irr is not None else None,
        "mirr_annual_pct": round(mirr * 100.0, 2) if mirr is not None else None,
        "simple_payback_months": payback,
        "discounted_payback_months": disc_payback,
        "monthly_series": monthly_series,
    }


def compute_breakeven_api_price_cut(
    annual_volume_growth_pct: float = 0.0,
    api_cut_start_month: int = 13,
    annual_wacc: float = DEFAULT_ANNUAL_WACC,
    target: str = "year2_monthly_savings",
) -> float:
    """Binary search for exact commercial API price-cut fraction where metric hits zero.

    `target`:
      - "year2_monthly_savings": Year-2 average monthly net savings == 0
      - "npv_3yr": 3-year discounted NPV == 0
    """
    low, high = 0.0, 0.99

    def _eval(cut: float) -> float:
        res = build_36_month_cashflows(
            ValuationScenario(
                name="breakeven_probe",
                api_price_cut_pct=cut,
                api_cut_start_month=api_cut_start_month,
                annual_volume_growth_pct=annual_volume_growth_pct,
                fte_annual_inflation_pct=0.0 if annual_volume_growth_pct == 0.0 else 0.08,
                gpu_renewal_delta_pct=0.0 if annual_volume_growth_pct == 0.0 else -0.05,
                annual_wacc=annual_wacc,
            )
        )
        return res["year2_avg_monthly_savings_usd"] if target == "year2_monthly_savings" else res["npv_3yr_usd"]

    if _eval(low) <= 0.0:
        return 0.0
    if _eval(high) >= 0.0:
        return 0.99

    for _ in range(40):
        mid = 0.5 * (low + high)
        if _eval(mid) > 0.0:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 4)


def compare_hybrid_vs_dogmatic_100pct_self_host() -> dict[str, Any]:
    """Quantify why retaining contract_review & executive_research on commercial APIs beats 100% self-hosting.

    In the dogmatic 100% self-host counterfactual:
      - contract_review (38k ctx, EU-only) requires dedicated 4x H100 EU active-active (USD 7,300/mo)
        + 1.0 extra FTE (USD 3,200/mo) + expected quality regression risk (1.0 pp * 6,000 * USD 400 = USD 24,000/mo)
      - executive_research (PMR 6.5x bursty frontier) requires dedicated 8x H100/H200 peak-sized node
        (USD 14,600/mo) + 0.5 extra FTE (USD 1,600/mo)
    """
    pnl = reconcile_twelve_month_pnl()
    flat = pnl["flat_steady_state"]
    hybrid_monthly = flat["cash_run_rate_monthly_usd"]
    cf_monthly = flat["counterfactual_8_workloads_usd"]

    # Retained commercial spend on those two workloads in Ref Arch 20
    retained_two_api = 4_350.00 + 3_623.50 + 260.00  # USD 8,233.50/mo

    # Dogmatic 100% self-hosted replacement infrastructure + FTE (excluding quality failure cost!)
    dogmatic_extra_infra_fte = (7_300.00 + 3_200.00) + (14_600.00 + 1_600.00)  # USD 26,700.00/mo
    dogmatic_quality_risk_usd = 24_000.00  # Conservative 1.0 pp regression on 6,000 contracts * USD 400

    dogmatic_monthly_ex_risk = hybrid_monthly - retained_two_api + dogmatic_extra_infra_fte
    dogmatic_monthly_with_risk = dogmatic_monthly_ex_risk + dogmatic_quality_risk_usd

    # Under a 40% commercial API price cut at flat volume:
    # Hybrid benefits because retained commercial API spend falls by 40%!
    api_token_cf = cf_monthly - 2_160.00
    cf_at_40pct_cut = 0.60 * api_token_cf + 2_160.00
    hybrid_at_40pct_cut = (
        flat["total_infra_usd"]
        + flat["platform_fte_usd"]
        + 0.60 * flat["retained_commercial_api_usd"]
        + flat["serverless_burst_usd"]
        + flat["standby_insurance_usd"]
    )
    dogmatic_at_40pct_cut = (
        dogmatic_monthly_ex_risk
        - 0.40 * (flat["retained_commercial_api_usd"] - (4_350.00 + 3_623.50))
    )

    return {
        "flat_counterfactual_api_usd": round(cf_monthly, 2),
        "hybrid_ref_arch_20_monthly_usd": round(hybrid_monthly, 2),
        "dogmatic_100pct_ex_quality_risk_usd": round(dogmatic_monthly_ex_risk, 2),
        "dogmatic_100pct_with_quality_risk_usd": round(dogmatic_monthly_with_risk, 2),
        "hybrid_advantage_monthly_ex_risk_usd": round(dogmatic_monthly_ex_risk - hybrid_monthly, 2),
        "hybrid_advantage_annual_ex_risk_usd": round((dogmatic_monthly_ex_risk - hybrid_monthly) * 12.0, 2),
        "at_40pct_api_price_cut": {
            "counterfactual_api_usd": round(cf_at_40pct_cut, 2),
            "hybrid_monthly_usd": round(hybrid_at_40pct_cut, 2),
            "hybrid_net_savings_usd": round(cf_at_40pct_cut - hybrid_at_40pct_cut, 2),
            "dogmatic_monthly_ex_risk_usd": round(dogmatic_at_40pct_cut, 2),
            "dogmatic_net_savings_usd": round(cf_at_40pct_cut - dogmatic_at_40pct_cut, 2),
        },
        "hybrid_hedge_explanation": (
            f"Retaining low-utilisation and bursty frontier workloads on commercial APIs creates "
            f"a natural financial hedge: when API vendors slash token prices by 40%, Saffron's "
            f"retained API spend automatically falls by USD {0.40 * flat['retained_commercial_api_usd']:,.2f}/month, "
            f"keeping Ref Arch 20 comfortably cash-positive (+USD {cf_at_40pct_cut - hybrid_at_40pct_cut:,.2f}/mo) "
            f"while a dogmatic 100% self-hosted estate sinks USD {abs(cf_at_40pct_cut - dogmatic_at_40pct_cut):,.2f}/mo underwater."
        ),
    }


def run_price_cut_stress_grid(annual_wacc: float = DEFAULT_ANNUAL_WACC) -> dict[str, Any]:
    """Run Farah Siddiqui's complete Blueprint §14 #12 valuation & API price-cut stress suite."""
    base_case = build_36_month_cashflows(
        ValuationScenario(
            name="Base Case (0% API cut, +15% Y2-Y3 growth)",
            api_price_cut_pct=0.0,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.15,
            annual_wacc=annual_wacc,
        )
    )
    cfo_40pct_cut = build_36_month_cashflows(
        ValuationScenario(
            name="CFO Stress Test (40% API cut at M13, +15% Y2-Y3 growth)",
            api_price_cut_pct=0.40,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.15,
            annual_wacc=annual_wacc,
        )
    )
    flat_0pct = build_36_month_cashflows(
        ValuationScenario(
            name="Flat Volume (0% API cut, 0% growth)",
            api_price_cut_pct=0.0,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.0,
            fte_annual_inflation_pct=0.0,
            gpu_renewal_delta_pct=0.0,
            annual_wacc=annual_wacc,
        )
    )
    flat_40pct = build_36_month_cashflows(
        ValuationScenario(
            name="Severe Flat Stress (40% API cut at M13, 0% growth)",
            api_price_cut_pct=0.40,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.0,
            fte_annual_inflation_pct=0.0,
            gpu_renewal_delta_pct=0.0,
            annual_wacc=annual_wacc,
        )
    )
    severe_60pct = build_36_month_cashflows(
        ValuationScenario(
            name="Extreme Commoditisation (60% API cut at M13, 0% growth)",
            api_price_cut_pct=0.60,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.0,
            fte_annual_inflation_pct=0.0,
            gpu_renewal_delta_pct=0.0,
            annual_wacc=annual_wacc,
        )
    )
    wage_shock = build_36_month_cashflows(
        ValuationScenario(
            name="Talent Inflation Shock (20% API cut + 18%/yr FTE wage inflation)",
            api_price_cut_pct=0.20,
            api_cut_start_month=13,
            annual_volume_growth_pct=0.15,
            fte_annual_inflation_pct=0.18,
            annual_wacc=annual_wacc,
        )
    )

    # Full 2D sensitivity matrix: API cuts x volume growth
    cut_levels = (0.0, 0.20, 0.40, 0.50, 0.60, 0.70)
    growth_levels = (0.0, 0.15, 0.30)
    matrix_rows: list[dict[str, Any]] = []
    for g in growth_levels:
        for cut in cut_levels:
            res = build_36_month_cashflows(
                ValuationScenario(
                    name=f"cut_{int(cut*100)}pct_growth_{int(g*100)}pct",
                    api_price_cut_pct=cut,
                    api_cut_start_month=13,
                    annual_volume_growth_pct=g,
                    fte_annual_inflation_pct=0.0 if g == 0.0 else 0.08,
                    gpu_renewal_delta_pct=0.0 if g == 0.0 else -0.05,
                    annual_wacc=annual_wacc,
                )
            )
            matrix_rows.append(
                {
                    "api_price_cut_pct": int(round(cut * 100)),
                    "annual_volume_growth_pct": int(round(g * 100)),
                    "year2_avg_monthly_savings_usd": res["year2_avg_monthly_savings_usd"],
                    "npv_3yr_usd": res["npv_3yr_usd"],
                    "irr_annual_pct": res["irr_annual_pct"],
                    "simple_payback_months": res["simple_payback_months"],
                }
            )

    be_flat_y2 = compute_breakeven_api_price_cut(0.0, 13, annual_wacc, "year2_monthly_savings")
    be_flat_npv = compute_breakeven_api_price_cut(0.0, 13, annual_wacc, "npv_3yr")
    be_growth_y2 = compute_breakeven_api_price_cut(0.15, 13, annual_wacc, "year2_monthly_savings")
    be_growth_npv = compute_breakeven_api_price_cut(0.15, 13, annual_wacc, "npv_3yr")

    return {
        "wacc_annual_pct": round(annual_wacc * 100.0, 2),
        "key_scenarios": {
            "base_case": base_case,
            "cfo_40pct_cut": cfo_40pct_cut,
            "flat_0pct": flat_0pct,
            "flat_40pct": flat_40pct,
            "severe_60pct": severe_60pct,
            "wage_shock": wage_shock,
        },
        "breakeven_api_price_cuts": {
            "flat_volume_year2_monthly_zero_pct": round(be_flat_y2 * 100.0, 2),
            "flat_volume_3yr_npv_zero_pct": round(be_flat_npv * 100.0, 2),
            "base_growth_year2_monthly_zero_pct": round(be_growth_y2 * 100.0, 2),
            "base_growth_3yr_npv_zero_pct": round(be_growth_npv * 100.0, 2),
        },
        "sensitivity_matrix": matrix_rows,
        "hybrid_vs_dogmatic_100pct": compare_hybrid_vs_dogmatic_100pct_self_host(),
    }
