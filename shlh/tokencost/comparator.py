"""Equal-quality API comparator, utilisation-sweep engine, and break-even solver.

Compares self-hosted / rented GPU deployments against commercial API pricing
including:
  - Prompt-caching discounts (cached input price vs uncached input price)
  - Output-to-input pricing ratios (e.g., 5:1) with reasoning tokens billed as output
  - Tokeniser fertility mismatch (k_fert from Chapter 7)
  - Equal-quality adjustments (escalation rate to frontier API + error-rate delta cost)
  - Closed-form break-even utilisation U* and monthly volume M* solvers
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .tco import (
    ComputeSpec,
    CurrencyConfig,
    FacilitySpec,
    LabourAndOpsSpec,
    OverheadSpec,
    TokenCostResult,
    compute_honest_token_cost,
    effective_power_kw,
    useful_token_yield,
)


@dataclass(frozen=True)
class ApiPricingTier:
    """Commercial or serverless open-weight API price card (USD per million tokens)."""

    name: str
    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_write_usd_per_mtok: float = 0.0
    batch_discount_fraction: float = 0.0  # e.g., 0.50 for 24h async batch API

    def __post_init__(self) -> None:
        for field_name in (
            "input_usd_per_mtok",
            "cached_input_usd_per_mtok",
            "output_usd_per_mtok",
            "cache_write_usd_per_mtok",
        ):
            if getattr(self, field_name) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
        if not (0.0 <= self.batch_discount_fraction < 1.0):
            raise ValueError("batch_discount_fraction must be in [0, 1)")

    @property
    def output_to_input_ratio(self) -> float:
        if self.input_usd_per_mtok == 0.0:
            return 0.0
        return self.output_usd_per_mtok / self.input_usd_per_mtok


@dataclass(frozen=True)
class WorkloadProfile:
    """Workload token geometry and reliability/quality parameters."""

    name: str
    monthly_requests: int
    mean_input_tokens: float
    cached_prefix_tokens: float
    cache_hit_rate: float
    mean_output_tokens: float
    mean_reasoning_tokens: float = 0.0
    retry_rate: float = 0.0
    eval_replay_fraction: float = 0.0
    guardrail_calls_per_req: float = 0.0
    guardrail_cost_per_call_usd: float = 0.0
    tokenizer_fertility_ratio: float = 1.0  # k_fert for self-hosted model vs incumbent
    escalation_rate_to_api: float = 0.0  # fraction of calls escalated to achieve equal quality
    error_rate_delta: float = 0.0  # positive if self-hosted has higher error rate
    cost_per_error_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.monthly_requests <= 0:
            raise ValueError("monthly_requests must be positive")
        if self.mean_input_tokens <= 0:
            raise ValueError("mean_input_tokens must be positive")
        if self.cached_prefix_tokens < 0 or self.cached_prefix_tokens > self.mean_input_tokens:
            raise ValueError("cached_prefix_tokens must be in [0, mean_input_tokens]")
        if not (0.0 <= self.cache_hit_rate <= 1.0):
            raise ValueError("cache_hit_rate must be in [0, 1]")
        if self.mean_output_tokens < 0 or self.mean_reasoning_tokens < 0:
            raise ValueError("output and reasoning tokens must be non-negative")
        if self.tokenizer_fertility_ratio <= 0:
            raise ValueError("tokenizer_fertility_ratio must be positive")
        if not (0.0 <= self.escalation_rate_to_api <= 1.0):
            raise ValueError("escalation_rate_to_api must be in [0, 1]")


@dataclass(frozen=True)
class ApiCostBreakdown:
    """Monthly and per-million-token commercial API cost breakdown."""

    tier_name: str
    workload_name: str
    useful_input_mtok: float
    useful_output_mtok: float
    useful_total_mtok: float
    billed_uncached_input_mtok: float
    billed_cached_input_mtok: float
    billed_output_mtok: float
    uncached_input_usd: float
    cached_input_usd: float
    output_usd: float
    guardrail_usd: float
    total_monthly_usd: float
    total_monthly_inr: float
    blended_usd_per_useful_mtok: float
    blended_inr_per_useful_mtok: float
    uncached_baseline_usd: float
    cache_savings_usd: float
    cache_savings_pct: float


@dataclass(frozen=True)
class UtilisationPoint:
    """Result row for a single utilisation level in a sweep."""

    utilisation: float
    useful_mtok_month: float
    total_monthly_usd: float
    honest_usd_per_mtok: float
    honest_inr_per_mtok: float
    ratio_vs_api: float


@dataclass(frozen=True)
class BreakEvenResult:
    """Break-even utilisation U* and monthly volume M* against a target $/Mtok."""

    mode: str
    target_api_usd_per_mtok: float
    breakeven_utilisation: float | None  # None if unreachable even at U = 1.0
    breakeven_useful_mtok_month: float | None
    feasible_under_100pct: bool
    cost_at_100pct_usd_per_mtok: float
    margin_at_75pct_pct: float


def api_cost_breakdown(
    tier: ApiPricingTier,
    workload: WorkloadProfile,
    currency: CurrencyConfig = CurrencyConfig(),
    apply_fertility: bool = False,
) -> ApiCostBreakdown:
    """Compute exact monthly and blended per-Mtok commercial API cost.

    Reasoning tokens are billed at output_usd_per_mtok (case ledger rule).
    Retries and staging eval replays multiply billed token volume.
    """
    fert = workload.tokenizer_fertility_ratio if apply_fertility else 1.0
    n_req = float(workload.monthly_requests)
    traffic_mult = 1.0 + workload.retry_rate + workload.eval_replay_fraction
    discount = 1.0 - tier.batch_discount_fraction

    # Primary (useful) tokens before retry/eval overhead
    useful_in_mtok = (n_req * workload.mean_input_tokens * fert) / 1_000_000.0
    useful_out_mtok = (
        n_req * (workload.mean_output_tokens + workload.mean_reasoning_tokens) * fert
    ) / 1_000_000.0
    useful_total_mtok = useful_in_mtok + useful_out_mtok

    # Cached vs uncached split on input
    expected_cached_per_req = workload.cached_prefix_tokens * workload.cache_hit_rate * fert
    expected_uncached_per_req = (workload.mean_input_tokens * fert) - expected_cached_per_req

    billed_cached_in_mtok = (n_req * expected_cached_per_req * traffic_mult) / 1_000_000.0
    billed_uncached_in_mtok = (n_req * expected_uncached_per_req * traffic_mult) / 1_000_000.0
    billed_out_mtok = useful_out_mtok * traffic_mult

    uncached_in_usd = billed_uncached_in_mtok * tier.input_usd_per_mtok * discount
    cached_in_usd = billed_cached_in_mtok * tier.cached_input_usd_per_mtok * discount
    output_usd = billed_out_mtok * tier.output_usd_per_mtok * discount
    guardrail_usd = (
        n_req * workload.guardrail_calls_per_req * workload.guardrail_cost_per_call_usd
    )

    total_monthly_usd = uncached_in_usd + cached_in_usd + output_usd + guardrail_usd
    blended_usd_per_mtok = total_monthly_usd / useful_total_mtok

    # Counterfactual without prompt caching
    no_cache_in_usd = (
        (billed_uncached_in_mtok + billed_cached_in_mtok)
        * tier.input_usd_per_mtok
        * discount
    )
    uncached_baseline_usd = no_cache_in_usd + output_usd + guardrail_usd
    cache_savings_usd = uncached_baseline_usd - total_monthly_usd
    cache_savings_pct = (
        (cache_savings_usd / uncached_baseline_usd) * 100.0
        if uncached_baseline_usd > 0
        else 0.0
    )

    return ApiCostBreakdown(
        tier_name=tier.name,
        workload_name=workload.name,
        useful_input_mtok=useful_in_mtok,
        useful_output_mtok=useful_out_mtok,
        useful_total_mtok=useful_total_mtok,
        billed_uncached_input_mtok=billed_uncached_in_mtok,
        billed_cached_input_mtok=billed_cached_in_mtok,
        billed_output_mtok=billed_out_mtok,
        uncached_input_usd=uncached_in_usd,
        cached_input_usd=cached_in_usd,
        output_usd=output_usd,
        guardrail_usd=guardrail_usd,
        total_monthly_usd=total_monthly_usd,
        total_monthly_inr=currency.usd_to_inr(total_monthly_usd),
        blended_usd_per_useful_mtok=blended_usd_per_mtok,
        blended_inr_per_useful_mtok=currency.usd_to_inr(blended_usd_per_mtok),
        uncached_baseline_usd=uncached_baseline_usd,
        cache_savings_usd=cache_savings_usd,
        cache_savings_pct=cache_savings_pct,
    )


def utilisation_sweep(
    compute: ComputeSpec,
    facility: FacilitySpec,
    labour: LabourAndOpsSpec,
    base_overhead: OverheadSpec,
    utilisations: Iterable[float],
    reference_api_usd_per_mtok: float,
    currency: CurrencyConfig = CurrencyConfig(),
) -> list[UtilisationPoint]:
    """Evaluate honest $/Mtok across a grid of utilisation levels."""
    if reference_api_usd_per_mtok <= 0:
        raise ValueError("reference_api_usd_per_mtok must be positive")
    points: list[UtilisationPoint] = []
    for u in utilisations:
        ov = replace(base_overhead, utilisation=float(u))
        res = compute_honest_token_cost(compute, facility, labour, ov, currency)
        points.append(
            UtilisationPoint(
                utilisation=res.utilisation,
                useful_mtok_month=res.useful_mtok_month,
                total_monthly_usd=res.total_monthly_usd,
                honest_usd_per_mtok=res.honest_usd_per_mtok,
                honest_inr_per_mtok=res.honest_inr_per_mtok,
                ratio_vs_api=res.honest_usd_per_mtok / reference_api_usd_per_mtok,
            )
        )
    return points


def solve_breakeven_utilisation(
    compute: ComputeSpec,
    facility: FacilitySpec,
    labour: LabourAndOpsSpec,
    base_overhead: OverheadSpec,
    target_api_usd_per_mtok: float,
    currency: CurrencyConfig = CurrencyConfig(),
) -> BreakEvenResult:
    """Closed-form break-even utilisation U* where c_honest(U*) == target_api_usd_per_mtok.

    Since:
      c_honest(U) = (M_fixed * Omega) / (U * C_max_mtok) + (M_var_full * Omega) / C_max_mtok
    solving for U gives:
      U* = (M_fixed * Omega) / (C_max_mtok * (target - c_var))
    where c_var = (M_var_full * Omega) / C_max_mtok is the constant dynamic power cost per useful Mtok.
    """
    if target_api_usd_per_mtok <= 0:
        raise ValueError("target_api_usd_per_mtok must be positive")

    res_full = compute_honest_token_cost(
        compute, facility, labour, replace(base_overhead, utilisation=1.0), currency
    )
    res_75 = compute_honest_token_cost(
        compute, facility, labour, replace(base_overhead, utilisation=0.75), currency
    )

    omega, eta = useful_token_yield(base_overhead)
    c_max = res_full.max_capacity_mtok_month
    m_fixed = res_full.breakdown.fixed_monthly_usd

    # Variable power cost at U = 1.0
    _, var_kw_full = effective_power_kw(
        it_power_kw_per_gpu=facility.it_power_kw_per_gpu,
        gpu_count=compute.gpu_count,
        utilisation=1.0,
        idle_power_fraction=facility.idle_power_fraction,
        pue=facility.pue,
    )
    m_var_full = var_kw_full * compute.hours_per_month * facility.electricity_usd_per_kwh
    c_var_per_useful_mtok = (m_var_full * omega) / c_max

    denom = target_api_usd_per_mtok - c_var_per_useful_mtok
    if denom <= 0.0:
        u_star = None
        m_star = None
        feasible = False
    else:
        u_raw = (m_fixed * omega) / (c_max * denom)
        if u_raw <= 1.0:
            u_star = u_raw
            m_star = u_raw * c_max * eta
            feasible = True
        else:
            u_star = u_raw  # expose >1.0 value in diagnostic? No, clamp feasibility flag
            m_star = u_raw * c_max * eta
            feasible = False

    margin_75 = ((target_api_usd_per_mtok - res_75.honest_usd_per_mtok) / target_api_usd_per_mtok) * 100.0

    return BreakEvenResult(
        mode=compute.name,
        target_api_usd_per_mtok=target_api_usd_per_mtok,
        breakeven_utilisation=u_star if feasible else None,
        breakeven_useful_mtok_month=m_star if feasible else None,
        feasible_under_100pct=feasible,
        cost_at_100pct_usd_per_mtok=res_full.honest_usd_per_mtok,
        margin_at_75pct_pct=margin_75,
    )


def solve_breakeven_monthly_mtok(
    fixed_monthly_usd: float,
    variable_usd_per_useful_mtok: float,
    api_usd_per_useful_mtok: float,
) -> float | None:
    """Monthly useful Mtok volume where fixed + variable self-host cost equals API cost."""
    if fixed_monthly_usd < 0:
        raise ValueError("fixed_monthly_usd must be non-negative")
    spread = api_usd_per_useful_mtok - variable_usd_per_useful_mtok
    if spread <= 0:
        return None
    return fixed_monthly_usd / spread


def equal_quality_comparison(
    self_host_result: TokenCostResult,
    api_tier: ApiPricingTier,
    workload: WorkloadProfile,
    currency: CurrencyConfig = CurrencyConfig(),
) -> dict[str, float | str]:
    """Compare self-hosted honest cost against commercial API at equal measured quality.

    Adjusts self-hosted unit cost for:
      1. Tokeniser fertility ratio k_fert (more tokens emitted per task -> higher cost per task)
      2. Escalation rate p_esc to the reference API (hybrid routing to match golden-set accuracy)
      3. Residual error-rate delta * cost_per_error (Chapter 3 economic error floor)
    """
    api_bd = api_cost_breakdown(api_tier, workload, currency=currency, apply_fertility=False)
    k_fert = workload.tokenizer_fertility_ratio
    p_esc = workload.escalation_rate_to_api

    # Self-hosted effective cost per INCUMBENT-equivalent useful Mtok:
    # (1 - p_esc) handled locally at k_fert * c_honest, p_esc escalated to API
    local_part = (1.0 - p_esc) * k_fert * self_host_result.honest_usd_per_mtok
    esc_part = p_esc * api_bd.blended_usd_per_useful_mtok

    # Amortise any residual quality-gap error penalty over useful Mtok
    monthly_error_penalty_usd = (
        workload.monthly_requests * workload.error_rate_delta * workload.cost_per_error_usd
    )
    error_penalty_per_mtok = monthly_error_penalty_usd / api_bd.useful_total_mtok

    equal_quality_selfhost_usd_per_mtok = local_part + esc_part + error_penalty_per_mtok
    savings_pct = (
        (api_bd.blended_usd_per_useful_mtok - equal_quality_selfhost_usd_per_mtok)
        / api_bd.blended_usd_per_useful_mtok
    ) * 100.0

    return {
        "workload": workload.name,
        "self_host_label": self_host_result.label,
        "api_tier": api_tier.name,
        "raw_self_host_usd_per_mtok": self_host_result.honest_usd_per_mtok,
        "fertility_adjusted_local_usd_per_mtok": local_part,
        "escalation_component_usd_per_mtok": esc_part,
        "error_penalty_usd_per_mtok": error_penalty_per_mtok,
        "equal_quality_self_host_usd_per_mtok": equal_quality_selfhost_usd_per_mtok,
        "equal_quality_self_host_inr_per_mtok": currency.usd_to_inr(
            equal_quality_selfhost_usd_per_mtok
        ),
        "api_blended_usd_per_mtok": api_bd.blended_usd_per_useful_mtok,
        "api_blended_inr_per_mtok": api_bd.blended_inr_per_useful_mtok,
        "savings_vs_api_pct": savings_pct,
        "winner": "self_host" if equal_quality_selfhost_usd_per_mtok < api_bd.blended_usd_per_useful_mtok else "api",
    }
