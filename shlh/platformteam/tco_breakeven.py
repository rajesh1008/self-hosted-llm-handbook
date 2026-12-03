"""Fully-loaded inference platform team TCO and build-versus-buy break-even
solver, incorporating compensation loading, recruiting fees, onboarding ramp,
attrition backfill drag, on-call overhead, and multi-year NPV cash flows.

Case consistency:
- Saffron Ledger Services planning exchange rate: INR 90 per USD (case-ledger.md).
- Saffron mid-band loaded rate: USD 2,829 / FTE-month (loading 1.3x, Chapter 3).
- Saffron Oct 2026 commercial API spend: USD 68,376 / month.
- Nilgiri Labs Oct 2026 commercial API spend: USD 1,900 / month.
All numbers are synthetic planning assumptions for Tier T0 CPU runs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Dict, List, Optional


INR_PER_USD_PLANNING = 90.0


@dataclass(frozen=True)
class CompensationBand:
    """Loaded compensation and turnover parameters for a hiring market / band."""

    band_name: str
    region: str
    base_monthly_usd: float
    statutory_loading: float = 1.30           # Employer taxes, benefits, payroll overhead
    recruiting_fee_of_annual_base: float = 0.18  # External recruiter / sourcing cost
    expected_tenure_months: float = 30.0      # Mean tenure before attrition
    onboarding_ramp_months: float = 3.0       # Months to full inference-stack productivity
    ramp_avg_productivity: float = 0.50       # Mean effective output fraction during ramp
    annual_attrition_rate: float = 0.18       # Annual voluntary+involuntary turnover probability
    backfill_vacancy_months: float = 2.0      # Unfilled seat / handover drag during replacement
    tooling_and_hardware_monthly_usd: float = 260.0  # Laptop amortisation, observability, pager seats
    oncall_stipend_monthly_usd: float = 0.0   # Monthly on-call allowance per rostered FTE

    def __post_init__(self) -> None:
        if self.base_monthly_usd <= 0:
            raise ValueError("base_monthly_usd must be positive")
        if self.statutory_loading < 1.0:
            raise ValueError("statutory_loading must be >= 1.0")
        if self.expected_tenure_months <= 0:
            raise ValueError("expected_tenure_months must be positive")
        if not (0.0 <= self.ramp_avg_productivity <= 1.0):
            raise ValueError("ramp_avg_productivity must be in [0, 1]")
        if not (0.0 <= self.annual_attrition_rate < 1.0):
            raise ValueError("annual_attrition_rate must be in [0, 1)")


@dataclass(frozen=True)
class TeamCostModel:
    """A concrete team composition whose true monthly economic cost is priced."""

    scenario_name: str
    fte_count: float
    band: CompensationBand
    oncall_fte_count: float = 0.0
    governance_interface_fte: float = 0.15    # Fractional CISO / DPO / FinOps interface time
    governance_monthly_loaded_usd: float = 3_500.0  # Loaded rate for governance counterparts
    management_overhead_fraction: float = 0.12      # Engineering manager / programme tax

    def __post_init__(self) -> None:
        if self.fte_count < 0 or self.oncall_fte_count < 0:
            raise ValueError("FTE counts must be non-negative")
        if self.oncall_fte_count > self.fte_count + 1e-9:
            raise ValueError("oncall_fte_count cannot exceed fte_count")


@dataclass(frozen=True)
class LoadedTeamCostBreakdown:
    """Itemised monthly and annual fully-loaded economic cost of an inference team."""

    scenario_name: str
    fte_count: float
    direct_loaded_comp_monthly_usd: float
    recruiting_amortised_monthly_usd: float
    ramp_loss_amortised_monthly_usd: float
    attrition_backfill_monthly_usd: float
    tooling_and_oncall_monthly_usd: float
    governance_and_mgmt_monthly_usd: float
    total_effective_monthly_usd: float
    total_effective_annual_usd: float
    total_effective_monthly_inr: float
    effective_cost_per_fte_monthly_usd: float
    hidden_overhead_multiplier: float  # Ratio of total_effective to direct_loaded_comp

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_loaded_team_cost(model: TeamCostModel) -> LoadedTeamCostBreakdown:
    """Compute true economic monthly cost of a platform team, including hidden people costs.

    Formula per FTE (monthly):
      C_direct      = base_monthly * statutory_loading
      C_recruit     = (12 * base_monthly * recruiting_fee_of_annual_base) / expected_tenure_months
      C_ramp_amort  = (C_direct * onboarding_ramp_months * (1 - ramp_avg_productivity)) / expected_tenure_months
      C_attrition   = (annual_attrition_rate / 12) * [12 * base_monthly * recruiting_fee_of_annual_base
                       + C_direct * (onboarding_ramp_months * (1 - ramp_avg_productivity)
                                     + 0.35 * backfill_vacancy_months)]
                      Wait: to avoid double-counting initial tenure amortisation AND steady-state turnover,
                      we treat `C_recruit` + `C_ramp_amort` as steady-state replacement at `1 / expected_tenure_months`,
                      and `C_attrition` specifically as the *excess* risk of unplanned vacancy disruption,
                      knowledge-transfer drag on remaining peers (0.35x peer productivity loss during backfill),
                      and premium expedited backfill when `annual_attrition_rate > 0`.
    """
    b = model.band
    n = model.fte_count
    c_direct_per_fte = b.base_monthly_usd * b.statutory_loading
    direct_monthly = n * c_direct_per_fte

    # Steady-state recruiting fee amortised across expected tenure
    annual_base = 12.0 * b.base_monthly_usd
    recruit_per_hire = annual_base * b.recruiting_fee_of_annual_base
    recruit_monthly = n * (recruit_per_hire / b.expected_tenure_months)

    # Productivity loss during onboarding ramp amortised across expected tenure
    ramp_loss_per_hire = c_direct_per_fte * b.onboarding_ramp_months * (1.0 - b.ramp_avg_productivity)
    ramp_monthly = n * (ramp_loss_per_hire / b.expected_tenure_months)

    # Unplanned attrition disruption: peer mentoring/handover drag + incident risk during vacancy
    monthly_attrition_events = n * (b.annual_attrition_rate / 12.0)
    disruption_per_event = c_direct_per_fte * (0.45 * b.backfill_vacancy_months)
    attrition_monthly = monthly_attrition_events * disruption_per_event

    tooling_and_oncall = (
        n * b.tooling_and_hardware_monthly_usd
        + model.oncall_fte_count * b.oncall_stipend_monthly_usd
    )
    governance_and_mgmt = (
        model.governance_interface_fte * model.governance_monthly_loaded_usd
        + direct_monthly * model.management_overhead_fraction
    )

    total_monthly = (
        direct_monthly
        + recruit_monthly
        + ramp_monthly
        + attrition_monthly
        + tooling_and_oncall
        + governance_and_mgmt
    )
    eff_per_fte = total_monthly / n if n > 0 else 0.0
    hidden_mult = total_monthly / direct_monthly if direct_monthly > 0 else 0.0

    return LoadedTeamCostBreakdown(
        scenario_name=model.scenario_name,
        fte_count=n,
        direct_loaded_comp_monthly_usd=round(direct_monthly, 2),
        recruiting_amortised_monthly_usd=round(recruit_monthly, 2),
        ramp_loss_amortised_monthly_usd=round(ramp_monthly, 2),
        attrition_backfill_monthly_usd=round(attrition_monthly, 2),
        tooling_and_oncall_monthly_usd=round(tooling_and_oncall, 2),
        governance_and_mgmt_monthly_usd=round(governance_and_mgmt, 2),
        total_effective_monthly_usd=round(total_monthly, 2),
        total_effective_annual_usd=round(total_monthly * 12.0, 2),
        total_effective_monthly_inr=round(total_monthly * INR_PER_USD_PLANNING, 2),
        effective_cost_per_fte_monthly_usd=round(eff_per_fte, 2),
        hidden_overhead_multiplier=round(hidden_mult, 3),
    )


@dataclass(frozen=True)
class BreakEvenInputs:
    """Inputs for solving self-hosted team+infra TCO versus commercial API spend."""

    scenario_name: str
    team_model: TeamCostModel
    monthly_addressable_api_spend_usd: float  # Portion of API bill eligible for self-hosting
    fixed_gpu_infra_monthly_usd: float        # Dedicated GPU rental/depreciation + power/colocation
    variable_cost_ratio_alpha: float = 0.18   # Variable power/overflow/fallback cost as fraction of API spend
    api_baseline_ops_monthly_usd: float = 750.0  # Thin API-only governance & gateway cost
    migration_ramp_months: int = 4            # Months paying team + partial GPU while traffic stays on API
    upfront_migration_capex_usd: float = 12_000.0  # Initial recruiting/eval setup/cluster build one-off
    horizon_months: int = 36
    annual_discount_rate: float = 0.10        # Corporate WACC / hurdle rate for NPV

    def __post_init__(self) -> None:
        if self.monthly_addressable_api_spend_usd < 0:
            raise ValueError("monthly_addressable_api_spend_usd must be non-negative")
        if self.fixed_gpu_infra_monthly_usd < 0:
            raise ValueError("fixed_gpu_infra_monthly_usd must be non-negative")
        if not (0.0 <= self.variable_cost_ratio_alpha < 1.0):
            raise ValueError("variable_cost_ratio_alpha must be in [0, 1)")
        if self.migration_ramp_months < 0 or self.horizon_months < 1:
            raise ValueError("Invalid migration_ramp_months or horizon_months")


@dataclass(frozen=True)
class CashFlowPoint:
    """Single month of the migration and steady-state cash-flow simulation."""

    month: int
    migrated_traffic_share: float
    api_status_quo_cost_usd: float
    self_hosted_total_cost_usd: float
    monthly_net_savings_usd: float
    cumulative_net_savings_usd: float
    discounted_cumulative_npv_usd: float


@dataclass(frozen=True)
class BreakEvenResult:
    """Complete build-versus-buy TCO break-even and payback analysis."""

    scenario_name: str
    team_cost: LoadedTeamCostBreakdown
    monthly_addressable_api_spend_usd: float
    fixed_gpu_infra_monthly_usd: float
    steady_state_self_hosted_monthly_usd: float
    steady_state_api_monthly_usd: float
    steady_state_monthly_savings_usd: float
    breakeven_monthly_api_spend_usd: float
    spend_coverage_ratio: float               # actual_addressable_spend / breakeven_spend
    economically_viable_steady_state: bool
    payback_month: Optional[int]              # First month where cumulative net savings >= 0
    npv_36m_usd: float
    verdict: str

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["team_cost"] = self.team_cost.to_dict()
        return out


def simulate_migration_cashflow(inputs: BreakEvenInputs) -> List[CashFlowPoint]:
    """Simulate month-by-month cash flows across hiring ramp, migration, and steady state.

    During months 1..migration_ramp_months:
    - Month 1 includes upfront_migration_capex_usd.
    - Team is paid in full (or ramps linearly from 60% to 100% if ramp > 1), while
      migrated_traffic_share stays 0% in first half of ramp and steps linearly to 100%
      by month migration_ramp_months + 1.
    - Unmigrated traffic continues paying the commercial API (the "double-pay valley").
    """
    team_breakdown = compute_loaded_team_cost(inputs.team_model)
    c_team = team_breakdown.total_effective_monthly_usd
    c_gpu = inputs.fixed_gpu_infra_monthly_usd
    s_api = inputs.monthly_addressable_api_spend_usd
    alpha = inputs.variable_cost_ratio_alpha
    c_api_ops = inputs.api_baseline_ops_monthly_usd
    r_month = (1.0 + inputs.annual_discount_rate) ** (1.0 / 12.0) - 1.0

    points: List[CashFlowPoint] = []
    cum_savings = 0.0
    cum_npv = 0.0
    ramp = inputs.migration_ramp_months

    for m in range(1, inputs.horizon_months + 1):
        api_baseline = s_api + c_api_ops
        if ramp == 0 or m > ramp:
            share = 1.0
            gpu_active = c_gpu
        else:
            # First half of ramp: hiring, cluster build, golden sets (0% migrated, 50% GPU staging)
            half = max(1, ramp // 2)
            if m <= half:
                share = 0.0
                gpu_active = 0.50 * c_gpu
            else:
                share = (m - half) / float(ramp - half + 1)
                gpu_active = c_gpu

        upfront = inputs.upfront_migration_capex_usd if m == 1 else 0.0
        # Remaining API bill for unmigrated share + variable self-hosted cost on migrated share
        self_cost = (
            upfront
            + c_team
            + gpu_active
            + (1.0 - share) * s_api
            + share * alpha * s_api
        )
        net_savings = api_baseline - self_cost
        cum_savings += net_savings
        cum_npv += net_savings / ((1.0 + r_month) ** m)

        points.append(
            CashFlowPoint(
                month=m,
                migrated_traffic_share=round(share, 3),
                api_status_quo_cost_usd=round(api_baseline, 2),
                self_hosted_total_cost_usd=round(self_cost, 2),
                monthly_net_savings_usd=round(net_savings, 2),
                cumulative_net_savings_usd=round(cum_savings, 2),
                discounted_cumulative_npv_usd=round(cum_npv, 2),
            )
        )
    return points


def solve_api_breakeven(inputs: BreakEvenInputs) -> BreakEvenResult:
    """Solve closed-form monthly API-spend break-even S* and 36-month cash-flow payback.

    Closed-form break-even condition (steady state):
      S* + C_api_ops = C_team_eff + C_gpu_fixed + alpha * S*
      => S* = (C_team_eff + C_gpu_fixed - C_api_ops) / (1 - alpha)
    """
    team_breakdown = compute_loaded_team_cost(inputs.team_model)
    c_team = team_breakdown.total_effective_monthly_usd
    c_gpu = inputs.fixed_gpu_infra_monthly_usd
    c_api_ops = inputs.api_baseline_ops_monthly_usd
    alpha = inputs.variable_cost_ratio_alpha

    numerator = max(0.0, c_team + c_gpu - c_api_ops)
    s_star = numerator / (1.0 - alpha)

    steady_self = c_team + c_gpu + alpha * inputs.monthly_addressable_api_spend_usd
    steady_api = inputs.monthly_addressable_api_spend_usd + c_api_ops
    steady_savings = steady_api - steady_self
    viable = steady_savings > 0.0
    coverage = (
        inputs.monthly_addressable_api_spend_usd / s_star if s_star > 0 else math.inf
    )

    cashflows = simulate_migration_cashflow(inputs)
    payback_month: Optional[int] = None
    # Payback is the first month AFTER migration starts paying back where cumulative savings >= 0
    for pt in cashflows:
        if pt.month > inputs.migration_ramp_months and pt.cumulative_net_savings_usd >= 0.0:
            payback_month = pt.month
            break
    if inputs.migration_ramp_months == 0 and payback_month is None:
        for pt in cashflows:
            if pt.cumulative_net_savings_usd >= 0.0:
                payback_month = pt.month
                break

    npv_horizon = cashflows[-1].discounted_cumulative_npv_usd if cashflows else 0.0

    if not viable:
        verdict = "DO_NOT_BUILD_TEAM_ON_COST (stay on serverless/API or justify solely on sovereignty/compliance)"
    elif payback_month is None:
        verdict = "MARGINAL_STEADY_STATE_NO_PAYBACK_IN_HORIZON (double-pay valley exceeds 36m savings)"
    elif payback_month <= 18 and npv_horizon > 0:
        verdict = "STRONG_BUILD_CASE (positive 36m NPV and <= 18m payback)"
    else:
        verdict = "CONDITIONAL_BUILD_CASE (long payback > 18m; sensitive to attrition and API price cuts)"

    return BreakEvenResult(
        scenario_name=inputs.scenario_name,
        team_cost=team_breakdown,
        monthly_addressable_api_spend_usd=round(inputs.monthly_addressable_api_spend_usd, 2),
        fixed_gpu_infra_monthly_usd=round(c_gpu, 2),
        steady_state_self_hosted_monthly_usd=round(steady_self, 2),
        steady_state_api_monthly_usd=round(steady_api, 2),
        steady_state_monthly_savings_usd=round(steady_savings, 2),
        breakeven_monthly_api_spend_usd=round(s_star, 2),
        spend_coverage_ratio=round(coverage, 3),
        economically_viable_steady_state=viable,
        payback_month=payback_month,
        npv_36m_usd=round(npv_horizon, 2),
        verdict=verdict,
    )


def sensitivity_attrition_and_ramp(
    base_inputs: BreakEvenInputs,
    attrition_rates: List[float],
    ramp_months_list: List[int],
) -> List[Dict[str, object]]:
    """Run a 2D sensitivity sweep over annual attrition rate and onboarding ramp duration."""
    results: List[Dict[str, object]] = []
    b = base_inputs.team_model.band
    for att in attrition_rates:
        for ramp_m in ramp_months_list:
            # Higher attrition reduces expected tenure proportionally (floor 12 months)
            adj_tenure = max(12.0, min(60.0, 12.0 / max(att, 0.05))) if att > 0 else 60.0
            new_band = CompensationBand(
                band_name=b.band_name,
                region=b.region,
                base_monthly_usd=b.base_monthly_usd,
                statutory_loading=b.statutory_loading,
                recruiting_fee_of_annual_base=b.recruiting_fee_of_annual_base,
                expected_tenure_months=adj_tenure,
                onboarding_ramp_months=float(ramp_m),
                ramp_avg_productivity=b.ramp_avg_productivity,
                annual_attrition_rate=att,
                backfill_vacancy_months=b.backfill_vacancy_months,
                tooling_and_hardware_monthly_usd=b.tooling_and_hardware_monthly_usd,
                oncall_stipend_monthly_usd=b.oncall_stipend_monthly_usd,
            )
            new_team = TeamCostModel(
                scenario_name=base_inputs.team_model.scenario_name,
                fte_count=base_inputs.team_model.fte_count,
                band=new_band,
                oncall_fte_count=base_inputs.team_model.oncall_fte_count,
                governance_interface_fte=base_inputs.team_model.governance_interface_fte,
                governance_monthly_loaded_usd=base_inputs.team_model.governance_monthly_loaded_usd,
                management_overhead_fraction=base_inputs.team_model.management_overhead_fraction,
            )
            new_in = BreakEvenInputs(
                scenario_name=base_inputs.scenario_name,
                team_model=new_team,
                monthly_addressable_api_spend_usd=base_inputs.monthly_addressable_api_spend_usd,
                fixed_gpu_infra_monthly_usd=base_inputs.fixed_gpu_infra_monthly_usd,
                variable_cost_ratio_alpha=base_inputs.variable_cost_ratio_alpha,
                api_baseline_ops_monthly_usd=base_inputs.api_baseline_ops_monthly_usd,
                migration_ramp_months=base_inputs.migration_ramp_months,
                upfront_migration_capex_usd=base_inputs.upfront_migration_capex_usd,
                horizon_months=base_inputs.horizon_months,
                annual_discount_rate=base_inputs.annual_discount_rate,
            )
            res = solve_api_breakeven(new_in)
            results.append(
                {
                    "annual_attrition_rate": att,
                    "onboarding_ramp_months": ramp_m,
                    "effective_team_monthly_usd": res.team_cost.total_effective_monthly_usd,
                    "breakeven_monthly_api_spend_usd": res.breakeven_monthly_api_spend_usd,
                    "payback_month": res.payback_month,
                    "npv_36m_usd": res.npv_36m_usd,
                }
            )
    return results


def build_reference_cost_scenarios() -> Dict[str, BreakEvenInputs]:
    """Construct the five synthetic handbook TCO scenarios across cases and geographies."""
    # Saffron Chapter 3 exact case-ledger rate: USD 2,829 / FTE-month loaded at 1.30x => base 2,176.15
    india_mid_band = CompensationBand(
        band_name="India Mid-Band Engineer (Saffron Ch.3 S-0021)",
        region="Pune/Bengaluru, India",
        base_monthly_usd=2_829.0 / 1.30,
        statutory_loading=1.30,
        recruiting_fee_of_annual_base=0.16,
        expected_tenure_months=30.0,
        onboarding_ramp_months=3.0,
        ramp_avg_productivity=0.50,
        annual_attrition_rate=0.18,
        backfill_vacancy_months=2.0,
        tooling_and_hardware_monthly_usd=240.0,
        oncall_stipend_monthly_usd=180.0,
    )
    india_senior_blended = CompensationBand(
        band_name="India Senior/Staff Blended Inference Team",
        region="Pune/Bengaluru, India",
        base_monthly_usd=3_600.0,   # Loaded direct = USD 4,680 / mo (INR 4.21L / mo)
        statutory_loading=1.30,
        recruiting_fee_of_annual_base=0.20,
        expected_tenure_months=28.0,
        onboarding_ramp_months=3.5,
        ramp_avg_productivity=0.45,
        annual_attrition_rate=0.20,
        backfill_vacancy_months=2.5,
        tooling_and_hardware_monthly_usd=320.0,
        oncall_stipend_monthly_usd=280.0,
    )
    eu_leipzig_regulated = CompensationBand(
        band_name="EU Regulated Inference & SRE Specialist",
        region="Leipzig, Germany (EU)",
        base_monthly_usd=7_200.0,   # Loaded direct = USD 9,720 / mo at 1.35x social charges
        statutory_loading=1.35,
        recruiting_fee_of_annual_base=0.20,
        expected_tenure_months=36.0,
        onboarding_ramp_months=4.0,
        ramp_avg_productivity=0.45,
        annual_attrition_rate=0.12,
        backfill_vacancy_months=3.0,
        tooling_and_hardware_monthly_usd=420.0,
        oncall_stipend_monthly_usd=500.0,
    )
    us_benchmark_band = CompensationBand(
        band_name="US Tier-1 Market Inference Specialist",
        region="United States",
        base_monthly_usd=15_500.0,  # Loaded direct = USD 19,840 / mo at 1.28x
        statutory_loading=1.28,
        recruiting_fee_of_annual_base=0.22,
        expected_tenure_months=26.0,
        onboarding_ramp_months=3.5,
        ramp_avg_productivity=0.45,
        annual_attrition_rate=0.20,
        backfill_vacancy_months=2.5,
        tooling_and_hardware_monthly_usd=550.0,
        oncall_stipend_monthly_usd=750.0,
    )

    return {
        "nilgiri_hypothetical_2fte": BreakEvenInputs(
            scenario_name="Nilgiri Labs — Hypothetical 2-FTE Dedicated Team (Anti-Pattern)",
            team_model=TeamCostModel(
                scenario_name="Nilgiri 2-FTE Team",
                fte_count=2.0,
                band=india_mid_band,
                oncall_fte_count=0.0,
                governance_interface_fte=0.05,
                governance_monthly_loaded_usd=2_829.0,
                management_overhead_fraction=0.10,
            ),
            monthly_addressable_api_spend_usd=1_900.0,  # Exact Nilgiri Oct 2026 spend
            fixed_gpu_infra_monthly_usd=1_200.0,
            variable_cost_ratio_alpha=0.15,
            api_baseline_ops_monthly_usd=150.0,
            migration_ramp_months=3,
            upfront_migration_capex_usd=6_000.0,
        ),
        "saffron_lean_3fte_hybrid": BreakEvenInputs(
            scenario_name="Saffron Ledger — Stage 1 Lean Hybrid Pod (3 FTEs, Business-Hours + Fallback)",
            team_model=TeamCostModel(
                scenario_name="Saffron 3-FTE Lean Pod",
                fte_count=3.0,
                band=india_mid_band,
                oncall_fte_count=0.0,  # Business-hours SLO + automated commercial API fallback
                governance_interface_fte=0.25,
                governance_monthly_loaded_usd=3_800.0,
                management_overhead_fraction=0.12,
            ),
            # Of Saffron's USD 68,376 Oct 2026 spend, ~65% (USD 44,444) is self-hostable mid/invoice/triage/draft/knowledge;
            # contract_review & frontier coding stay on commercial API per Ch.1 & Ch.3.
            monthly_addressable_api_spend_usd=44_444.0,
            fixed_gpu_infra_monthly_usd=11_500.0,  # Managed/reserved GPU cluster + gateway + standby
            variable_cost_ratio_alpha=0.18,        # Off-hours API fallback bursts + power/egress
            api_baseline_ops_monthly_usd=900.0,
            migration_ramp_months=4,
            upfront_migration_capex_usd=15_000.0,
        ),
        "saffron_dedicated_6fte_24x7": BreakEvenInputs(
            scenario_name="Saffron Ledger — Stage 2 Dedicated 24/7 Team (6 FTEs, India Senior-Blended)",
            team_model=TeamCostModel(
                scenario_name="Saffron 6-FTE 24/7 Team",
                fte_count=6.0,
                band=india_senior_blended,
                oncall_fte_count=6.0,
                governance_interface_fte=0.35,
                governance_monthly_loaded_usd=4_200.0,
                management_overhead_fraction=0.14,
            ),
            monthly_addressable_api_spend_usd=54_700.0,  # 80% of USD 68,376 migrated
            fixed_gpu_infra_monthly_usd=18_500.0,        # HA multi-node GPU pool
            variable_cost_ratio_alpha=0.14,
            api_baseline_ops_monthly_usd=1_100.0,
            migration_ramp_months=5,
            upfront_migration_capex_usd=32_000.0,
        ),
        "aldermoor_airgap_6fte_eu": BreakEvenInputs(
            scenario_name="Aldermoor Health Data — Air-Gapped Regulated Team (6 FTEs, EU Leipzig)",
            team_model=TeamCostModel(
                scenario_name="Aldermoor 6-FTE Air-Gap Team",
                fte_count=6.0,
                band=eu_leipzig_regulated,
                oncall_fte_count=4.0,
                governance_interface_fte=0.50,
                governance_monthly_loaded_usd=9_720.0,
                management_overhead_fraction=0.15,
            ),
            # Commercial API is legally inadmissible inside the air gap; compared against hypothetical
            # USD 42,000/mo sovereign-cloud equivalent to show compliance, not cost, drives self-hosting.
            monthly_addressable_api_spend_usd=42_000.0,
            fixed_gpu_infra_monthly_usd=14_000.0,  # Amortised 8x H100 air-gapped node + power/cooling
            variable_cost_ratio_alpha=0.08,
            api_baseline_ops_monthly_usd=1_500.0,
            migration_ramp_months=6,
            upfront_migration_capex_usd=45_000.0,
        ),
        "us_enterprise_6fte_24x7": BreakEvenInputs(
            scenario_name="Reference US Enterprise — Dedicated 24/7 Team (6 FTEs, US Market)",
            team_model=TeamCostModel(
                scenario_name="US 6-FTE 24/7 Team",
                fte_count=6.0,
                band=us_benchmark_band,
                oncall_fte_count=6.0,
                governance_interface_fte=0.40,
                governance_monthly_loaded_usd=19_840.0,
                management_overhead_fraction=0.15,
            ),
            monthly_addressable_api_spend_usd=350_000.0,  # Large enterprise addressable API bill
            fixed_gpu_infra_monthly_usd=42_000.0,
            variable_cost_ratio_alpha=0.15,
            api_baseline_ops_monthly_usd=2_500.0,
            migration_ramp_months=5,
            upfront_migration_capex_usd=65_000.0,
        ),
    }
