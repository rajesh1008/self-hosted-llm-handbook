"""Loaded lifecycle cost and quality-adjusted unit economics for specialisation.

All monetary amounts are expressed in USD (with optional INR conversion at the
Saffron Ledger Case Ledger planning rate of INR 90 per USD). Memory capacities
distinguish decimal GB (10^9 bytes) from binary GiB (2^30 bytes) where relevant.
Every running-case rate in this package is explicitly synthetic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Sequence

FX_INR_PER_USD: float = 90.0
SAFFRON_FTE_MONTHLY_USD: float = 2829.0  # Case Ledger Ch 3 (mid band, 1.3x loaded)
SAFFRON_ENG_HOURLY_USD: float = SAFFRON_FTE_MONTHLY_USD / 160.0  # ~USD 17.68125/hr
SAFFRON_COUNSEL_HOURLY_USD: float = 300.0  # Case Ledger Ch 6


@dataclass(frozen=True)
class LifecycleCostSpec:
    """Full loaded upfront and ongoing lifecycle cost specification (USD).

    Unlike naive fine-tuning spreadsheets that count only the single winning GPU
    run, this specification tracks all six lifecycle stages plus the recurring
    base-model refresh and drift-maintenance tax.
    """

    # 1. Data curation, cleaning, schema conversion & legal/DPO review
    data_eng_hours: float
    legal_counsel_hours: float
    data_tooling_usd: float = 0.0

    # 2. Labelling, human adjudication & optional teacher-distillation API spend
    human_adjudication_usd: float = 0.0
    teacher_distillation_api_usd: float = 0.0

    # 3. Experimentation & hyperparameter sweep (NOT just the winning run!)
    single_run_gpu_hours: float = 0.0
    gpu_hourly_rate_usd: float = 3.50
    experiment_multiplier: float = 8.0
    experiment_eng_hours: float = 0.0

    # 4. Evaluation, golden-set audit & security red-teaming
    eval_eng_hours: float = 0.0
    eval_compute_and_audit_usd: float = 0.0
    red_team_usd: float = 0.0

    # 5. Adapter registry, manifest pinning, canary & rollout engineering
    rollout_eng_hours: float = 0.0
    rollout_infra_usd: float = 0.0

    # 6. Ongoing maintenance & base-model refresh tax
    ongoing_ops_fte_fraction: float = 0.0
    fixed_serving_delta_monthly_usd: float = 0.0
    refresh_cadence_months: int = 9
    refresh_cost_fraction_of_upfront: float = 0.35
    refresh_fixed_overhead_usd: float = 0.0

    # Labour rate assumptions
    eng_hourly_rate_usd: float = SAFFRON_ENG_HOURLY_USD
    fte_monthly_rate_usd: float = SAFFRON_FTE_MONTHLY_USD
    counsel_hourly_rate_usd: float = SAFFRON_COUNSEL_HOURLY_USD

    def __post_init__(self) -> None:
        non_neg = (
            ("data_eng_hours", self.data_eng_hours),
            ("legal_counsel_hours", self.legal_counsel_hours),
            ("data_tooling_usd", self.data_tooling_usd),
            ("human_adjudication_usd", self.human_adjudication_usd),
            ("teacher_distillation_api_usd", self.teacher_distillation_api_usd),
            ("single_run_gpu_hours", self.single_run_gpu_hours),
            ("gpu_hourly_rate_usd", self.gpu_hourly_rate_usd),
            ("experiment_eng_hours", self.experiment_eng_hours),
            ("eval_eng_hours", self.eval_eng_hours),
            ("eval_compute_and_audit_usd", self.eval_compute_and_audit_usd),
            ("red_team_usd", self.red_team_usd),
            ("rollout_eng_hours", self.rollout_eng_hours),
            ("rollout_infra_usd", self.rollout_infra_usd),
            ("ongoing_ops_fte_fraction", self.ongoing_ops_fte_fraction),
            ("refresh_cost_fraction_of_upfront", self.refresh_cost_fraction_of_upfront),
            ("refresh_fixed_overhead_usd", self.refresh_fixed_overhead_usd),
            ("eng_hourly_rate_usd", self.eng_hourly_rate_usd),
            ("fte_monthly_rate_usd", self.fte_monthly_rate_usd),
            ("counsel_hourly_rate_usd", self.counsel_hourly_rate_usd),
        )
        for name, val in non_neg:
            if val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")
        if self.experiment_multiplier < 1.0:
            raise ValueError(
                f"experiment_multiplier must be >= 1.0, got {self.experiment_multiplier}"
            )
        if self.refresh_cadence_months < 1:
            raise ValueError(
                f"refresh_cadence_months must be >= 1, got {self.refresh_cadence_months}"
            )


@dataclass(frozen=True)
class LoadedUpfrontBreakdown:
    """Itemised upfront lifecycle cost C_0 and ongoing maintenance/refresh tax."""

    data_and_legal_usd: float
    labelling_and_distillation_usd: float
    single_winning_gpu_run_usd: float
    experiment_sweep_gpu_usd: float
    experiment_eng_usd: float
    experiment_total_usd: float
    eval_and_red_team_usd: float
    registry_and_rollout_usd: float
    total_upfront_c0_usd: float
    total_upfront_c0_inr: float
    winning_run_share_pct: float
    single_refresh_event_usd: float
    amortised_refresh_monthly_usd: float
    ongoing_ops_monthly_usd: float
    fixed_serving_delta_monthly_usd: float
    steady_monthly_maintenance_usd: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def compute_upfront_lifecycle_cost(
    spec: LifecycleCostSpec,
    fx_inr_per_usd: float = FX_INR_PER_USD,
) -> LoadedUpfrontBreakdown:
    """Compute the full loaded upfront cost C_0 and steady-state refresh tax."""
    data_legal = (
        spec.data_eng_hours * spec.eng_hourly_rate_usd
        + spec.legal_counsel_hours * spec.counsel_hourly_rate_usd
        + spec.data_tooling_usd
    )
    labelling = spec.human_adjudication_usd + spec.teacher_distillation_api_usd

    single_run_gpu = spec.single_run_gpu_hours * spec.gpu_hourly_rate_usd
    sweep_gpu = single_run_gpu * spec.experiment_multiplier
    exp_eng = spec.experiment_eng_hours * spec.eng_hourly_rate_usd
    exp_total = sweep_gpu + exp_eng

    eval_total = (
        spec.eval_eng_hours * spec.eng_hourly_rate_usd
        + spec.eval_compute_and_audit_usd
        + spec.red_team_usd
    )
    rollout_total = (
        spec.rollout_eng_hours * spec.eng_hourly_rate_usd + spec.rollout_infra_usd
    )

    total_c0 = data_legal + labelling + exp_total + eval_total + rollout_total
    win_share = (100.0 * single_run_gpu / total_c0) if total_c0 > 0 else 0.0

    refresh_event = (
        total_c0 * spec.refresh_cost_fraction_of_upfront
        + spec.refresh_fixed_overhead_usd
    )
    amortised_refresh = refresh_event / spec.refresh_cadence_months
    ops_monthly = spec.ongoing_ops_fte_fraction * spec.fte_monthly_rate_usd
    steady_maint = (
        ops_monthly + spec.fixed_serving_delta_monthly_usd + amortised_refresh
    )

    return LoadedUpfrontBreakdown(
        data_and_legal_usd=round(data_legal, 2),
        labelling_and_distillation_usd=round(labelling, 2),
        single_winning_gpu_run_usd=round(single_run_gpu, 2),
        experiment_sweep_gpu_usd=round(sweep_gpu, 2),
        experiment_eng_usd=round(exp_eng, 2),
        experiment_total_usd=round(exp_total, 2),
        eval_and_red_team_usd=round(eval_total, 2),
        registry_and_rollout_usd=round(rollout_total, 2),
        total_upfront_c0_usd=round(total_c0, 2),
        total_upfront_c0_inr=round(total_c0 * fx_inr_per_usd, 2),
        winning_run_share_pct=round(win_share, 2),
        single_refresh_event_usd=round(refresh_event, 2),
        amortised_refresh_monthly_usd=round(amortised_refresh, 2),
        ongoing_ops_monthly_usd=round(ops_monthly, 2),
        fixed_serving_delta_monthly_usd=round(spec.fixed_serving_delta_monthly_usd, 2),
        steady_monthly_maintenance_usd=round(steady_maint, 2),
    )


def compute_refresh_tax(
    total_upfront_c0_usd: float,
    refresh_cadence_months: int,
    refresh_fraction: float,
    horizon_months: int = 24,
    refresh_fixed_overhead_usd: float = 0.0,
) -> Dict[str, object]:
    """Quantify discrete refresh events and cumulative refresh tax over a horizon."""
    if total_upfront_c0_usd < 0:
        raise ValueError("total_upfront_c0_usd cannot be negative")
    if refresh_cadence_months < 1:
        raise ValueError("refresh_cadence_months must be >= 1")
    if not (0.0 <= refresh_fraction <= 1.5):
        raise ValueError("refresh_fraction must be within [0.0, 1.5]")
    if horizon_months < 1:
        raise ValueError("horizon_months must be >= 1")

    event_cost = total_upfront_c0_usd * refresh_fraction + refresh_fixed_overhead_usd
    refresh_months = [
        m
        for m in range(refresh_cadence_months, horizon_months + 1, refresh_cadence_months)
        if m < horizon_months
    ]
    # Note: a refresh exactly on the final month of a 24-month horizon is excluded
    # from terminal-month replacement unless strictly inside (1..H-1); we also report
    # inclusive count for conservative budgeting.
    refresh_months_inclusive = list(
        range(refresh_cadence_months, horizon_months + 1, refresh_cadence_months)
    )
    return {
        "single_refresh_event_usd": round(event_cost, 2),
        "amortised_monthly_tax_usd": round(event_cost / refresh_cadence_months, 2),
        "refresh_months_active": refresh_months,
        "refresh_months_inclusive": refresh_months_inclusive,
        "cumulative_active_refresh_usd": round(len(refresh_months) * event_cost, 2),
        "cumulative_inclusive_refresh_usd": round(
            len(refresh_months_inclusive) * event_cost, 2
        ),
        "refresh_to_initial_capex_ratio": round(
            (len(refresh_months) * event_cost / total_upfront_c0_usd)
            if total_upfront_c0_usd > 0
            else 0.0,
            4,
        ),
    }


@dataclass(frozen=True)
class ServingOptionSpec:
    """Unit serving & quality parameters for one architectural archetype."""

    name: str
    archetype: str  # "frontier_api" | "unadapted_medium" | "specialised_8b"
    variable_inference_usd_per_call: float
    retry_rate: float
    first_pass_accuracy: float  # p_m in (0, 1]
    fixed_monthly_usd: float = 0.0
    upfront_c0_usd: float = 0.0
    refresh_event_usd: float = 0.0
    refresh_cadence_months: int = 12
    ongoing_ops_monthly_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.variable_inference_usd_per_call < 0:
            raise ValueError("variable_inference_usd_per_call cannot be negative")
        if self.retry_rate < 0:
            raise ValueError("retry_rate cannot be negative")
        if not (0.0 < self.first_pass_accuracy <= 1.0):
            raise ValueError("first_pass_accuracy must lie in (0, 1]")
        if self.fixed_monthly_usd < 0 or self.upfront_c0_usd < 0:
            raise ValueError("fixed_monthly_usd and upfront_c0_usd cannot be negative")
        if self.refresh_cadence_months < 1:
            raise ValueError("refresh_cadence_months must be >= 1")


def quality_adjusted_unit_cost(
    variable_inference_usd_per_call: float,
    retry_rate: float,
    first_pass_accuracy: float,
    error_cost_usd: float,
) -> float:
    """Expected total variable cost per processed business item (USD/item).

    u_m = c_var,m * (1 + alpha_m) + (1 - p_m) * c_err

    Every incoming business item consumes (1 + alpha_m) raw inference calls
    (initial attempt plus automatic schema/format retries) and incurs expected
    downstream remediation cost (1 - p_m) * c_err.
    """
    if variable_inference_usd_per_call < 0 or retry_rate < 0 or error_cost_usd < 0:
        raise ValueError("Costs and retry_rate must be non-negative")
    if not (0.0 < first_pass_accuracy <= 1.0):
        raise ValueError("first_pass_accuracy must lie in (0, 1]")
    return (
        variable_inference_usd_per_call * (1.0 + retry_rate)
        + (1.0 - first_pass_accuracy) * error_cost_usd
    )


def cost_per_delivered_correct_answer(
    variable_inference_usd_per_call: float,
    retry_rate: float,
    first_pass_accuracy: float,
    error_cost_usd: float = 0.0,
    fixed_monthly_usd: float = 0.0,
    monthly_volume: float = 1.0,
) -> float:
    """Exact cost per delivered unassisted correct answer (CDCA, USD/correct).

    CDCA_m = [c_var,m * (1 + alpha_m) + (1 - p_m) * c_err + F_m / V] / p_m

    Dividing total per-item loaded cost by first-pass correctness probability
    p_m puts low-accuracy cheap models and high-accuracy expensive models on an
    identical delivered-quality denominator.
    """
    if monthly_volume <= 0:
        raise ValueError("monthly_volume must be positive")
    u_m = quality_adjusted_unit_cost(
        variable_inference_usd_per_call=variable_inference_usd_per_call,
        retry_rate=retry_rate,
        first_pass_accuracy=first_pass_accuracy,
        error_cost_usd=error_cost_usd,
    )
    loaded_per_item = u_m + (fixed_monthly_usd / monthly_volume)
    return loaded_per_item / first_pass_accuracy


@dataclass(frozen=True)
class ArchetypeComparisonRow:
    """Three-way economic comparison row for a single workload & volume."""

    name: str
    archetype: str
    inference_usd_per_call_effective: float
    error_rework_usd_per_call: float
    quality_adjusted_unit_cost_usd: float
    cdca_usd: float
    monthly_variable_usd: float
    monthly_fixed_and_refresh_usd: float
    amortised_upfront_monthly_usd: float
    fully_loaded_monthly_tco_usd: float
    horizon_total_tco_usd: float
    horizon_npv_cost_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compare_three_archetypes(
    options: Sequence[ServingOptionSpec],
    monthly_volume: float,
    error_cost_usd: float,
    horizon_months: int = 24,
    annual_discount_rate: float = 0.12,
) -> List[ArchetypeComparisonRow]:
    """Compare serving archetypes (e.g. Frontier API vs Unadapted Medium vs 8B LoRA)
    at equal delivered-quality accounting over a fixed planning horizon.
    """
    if monthly_volume <= 0:
        raise ValueError("monthly_volume must be positive")
    if horizon_months < 1:
        raise ValueError("horizon_months must be >= 1")
    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0

    rows: List[ArchetypeComparisonRow] = []
    for opt in options:
        inf_eff = opt.variable_inference_usd_per_call * (1.0 + opt.retry_rate)
        err_per_call = (1.0 - opt.first_pass_accuracy) * error_cost_usd
        u_m = inf_eff + err_per_call
        monthly_var = monthly_volume * u_m

        amort_refresh = (
            opt.refresh_event_usd / opt.refresh_cadence_months
            if opt.refresh_event_usd > 0
            else 0.0
        )
        monthly_fixed = opt.fixed_monthly_usd + opt.ongoing_ops_monthly_usd + amort_refresh
        amort_upfront = opt.upfront_c0_usd / horizon_months
        loaded_monthly = monthly_var + monthly_fixed + amort_upfront

        cdca = cost_per_delivered_correct_answer(
            variable_inference_usd_per_call=opt.variable_inference_usd_per_call,
            retry_rate=opt.retry_rate,
            first_pass_accuracy=opt.first_pass_accuracy,
            error_cost_usd=error_cost_usd,
            fixed_monthly_usd=monthly_fixed + amort_upfront,
            monthly_volume=monthly_volume,
        )

        # Exact discrete undiscounted & discounted total cost over horizon
        total_tco = opt.upfront_c0_usd
        npv_cost = opt.upfront_c0_usd
        for m in range(1, horizon_months + 1):
            is_refresh = (
                opt.refresh_event_usd > 0
                and m < horizon_months
                and (m % opt.refresh_cadence_months == 0)
            )
            mc = (
                monthly_var
                + opt.fixed_monthly_usd
                + opt.ongoing_ops_monthly_usd
                + (opt.refresh_event_usd if is_refresh else 0.0)
            )
            total_tco += mc
            npv_cost += mc / ((1.0 + r_m) ** m)

        rows.append(
            ArchetypeComparisonRow(
                name=opt.name,
                archetype=opt.archetype,
                inference_usd_per_call_effective=round(inf_eff, 6),
                error_rework_usd_per_call=round(err_per_call, 6),
                quality_adjusted_unit_cost_usd=round(u_m, 6),
                cdca_usd=round(cdca, 6),
                monthly_variable_usd=round(monthly_var, 2),
                monthly_fixed_and_refresh_usd=round(monthly_fixed, 2),
                amortised_upfront_monthly_usd=round(amort_upfront, 2),
                fully_loaded_monthly_tco_usd=round(loaded_monthly, 2),
                horizon_total_tco_usd=round(total_tco, 2),
                horizon_npv_cost_usd=round(npv_cost, 2),
            )
        )
    return rows
