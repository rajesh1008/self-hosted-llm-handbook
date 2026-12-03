"""Prompt-compression break-even, LoRA ROI, and base-model re-training tax.

All currency values are explicit in USD and optionally converted to INR using
the Saffron Ledger planning assumption (Rs 90 per USD). Token rates are in USD
per 1,000,000 tokens (decimal million), consistent with the Case Ledger.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class TokenPricing:
    """Per-million-token pricing tier in USD."""

    name: str
    input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float

    def __post_init__(self) -> None:
        if (
            self.input_per_mtok < 0
            or self.cached_input_per_mtok < 0
            or self.output_per_mtok < 0
        ):
            raise ValueError("Token prices cannot be negative")


# Illustrative November 2026 bands from Case Ledger (synthetic planning rates).
FRONTIER_TIER = TokenPricing("frontier", 10.0, 1.0, 50.0)
MID_TIER = TokenPricing("mid", 2.0, 0.10, 10.0)
SMALL_TIER = TokenPricing("small", 0.10, 0.01, 0.50)


@dataclass(frozen=True)
class WorkloadTraffic:
    """Monthly workload token profile (consistent with Case Ledger schema)."""

    name: str
    monthly_primary_calls: int
    mean_input_tokens: float
    cached_prefix_tokens: float
    cache_hit_rate: float
    mean_output_tokens: float
    mean_reasoning_tokens: float = 0.0
    retry_rate: float = 0.0
    staging_replay_rate: float = 0.0
    guardrail_cost_monthly_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.monthly_primary_calls <= 0:
            raise ValueError("monthly_primary_calls must be positive")
        if self.mean_input_tokens < 0 or self.cached_prefix_tokens < 0:
            raise ValueError("Token counts cannot be negative")
        if self.cached_prefix_tokens > self.mean_input_tokens:
            raise ValueError("cached_prefix_tokens cannot exceed mean_input_tokens")
        if not (0.0 <= self.cache_hit_rate <= 1.0):
            raise ValueError("cache_hit_rate must lie in [0, 1]")
        if self.retry_rate < 0 or self.staging_replay_rate < 0:
            raise ValueError("retry_rate and staging_replay_rate cannot be negative")

    @property
    def effective_monthly_calls(self) -> float:
        return self.monthly_primary_calls * (
            1.0 + self.retry_rate + self.staging_replay_rate
        )


@dataclass(frozen=True)
class MonthlyCostBreakdown:
    """Detailed monthly token and USD/INR breakdown for a workload."""

    workload: str
    tier: str
    effective_monthly_calls: float
    uncached_input_usd: float
    cached_input_usd: float
    output_and_reasoning_usd: float
    guardrail_usd: float
    total_monthly_usd: float
    total_monthly_inr: float
    cost_per_primary_call_usd: float
    retry_waste_monthly_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def monthly_api_cost(
    traffic: WorkloadTraffic,
    pricing: TokenPricing,
    fx_inr_per_usd: float = 90.0,
) -> MonthlyCostBreakdown:
    """Calculate exact monthly API token spend including retries and reasoning."""
    eff_calls = traffic.effective_monthly_calls
    cached_tok = traffic.cached_prefix_tokens * traffic.cache_hit_rate
    uncached_tok = traffic.mean_input_tokens - cached_tok
    billed_out_tok = traffic.mean_output_tokens + traffic.mean_reasoning_tokens

    uncached_usd = (eff_calls * uncached_tok / 1_000_000.0) * pricing.input_per_mtok
    cached_usd = (eff_calls * cached_tok / 1_000_000.0) * pricing.cached_input_per_mtok
    output_usd = (eff_calls * billed_out_tok / 1_000_000.0) * pricing.output_per_mtok
    token_total = uncached_usd + cached_usd + output_usd

    total_usd = token_total + traffic.guardrail_cost_monthly_usd
    # Portion of token spend purely caused by schema retries.
    denom = 1.0 + traffic.retry_rate + traffic.staging_replay_rate
    retry_waste_usd = token_total * (traffic.retry_rate / denom)

    return MonthlyCostBreakdown(
        workload=traffic.name,
        tier=pricing.name,
        effective_monthly_calls=eff_calls,
        uncached_input_usd=uncached_usd,
        cached_input_usd=cached_usd,
        output_and_reasoning_usd=output_usd,
        guardrail_usd=traffic.guardrail_cost_monthly_usd,
        total_monthly_usd=total_usd,
        total_monthly_inr=total_usd * fx_inr_per_usd,
        cost_per_primary_call_usd=total_usd / traffic.monthly_primary_calls,
        retry_waste_monthly_usd=retry_waste_usd,
    )


def prompt_compression_saving_per_call(
    saved_prompt_tokens: float,
    pricing: TokenPricing,
    cache_hit_rate: float = 0.0,
    retry_rate: float = 0.0,
) -> float:
    """Return USD saved per primary call by baking ``saved_prompt_tokens`` into weights.

    Accounts for the fact that a cached prefix already enjoys the discounted
    cached-input price with probability ``cache_hit_rate``.
    """
    if saved_prompt_tokens < 0:
        raise ValueError("saved_prompt_tokens cannot be negative")
    if not (0.0 <= cache_hit_rate <= 1.0):
        raise ValueError("cache_hit_rate must lie in [0, 1]")
    if retry_rate < 0:
        raise ValueError("retry_rate cannot be negative")

    effective_price_per_mtok = (
        (1.0 - cache_hit_rate) * pricing.input_per_mtok
        + cache_hit_rate * pricing.cached_input_per_mtok
    )
    return (
        (saved_prompt_tokens / 1_000_000.0)
        * effective_price_per_mtok
        * (1.0 + retry_rate)
    )


@dataclass(frozen=True)
class PromptCompressionBreakeven:
    """Closed-form break-even volume for compressing a prompt into LoRA weights."""

    saved_prompt_tokens: float
    cache_hit_rate: float
    saving_per_call_usd: float
    monthly_fixed_burden_usd: float
    breakeven_monthly_calls: float
    current_monthly_calls: int
    exceeds_breakeven: bool
    utilization_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_prompt_compression_breakeven(
    saved_prompt_tokens: float,
    pricing: TokenPricing,
    upfront_cost_usd: float,
    payback_horizon_months: float,
    retrain_cycle_cost_usd: float,
    base_rotation_months: float,
    monthly_adapter_ops_usd: float,
    current_monthly_calls: int,
    cache_hit_rate: float = 0.0,
    retry_rate: float = 0.0,
) -> PromptCompressionBreakeven:
    """Derive exact monthly call volume Q* where prompt compression pays back.

    Formula:
        monthly_fixed_burden = (upfront_cost / payback_horizon)
                             + (retrain_cycle_cost / base_rotation_months)
                             + monthly_adapter_ops
        Q* = monthly_fixed_burden / saving_per_call
    """
    if payback_horizon_months <= 0 or base_rotation_months <= 0:
        raise ValueError("Horizons and rotation periods must be positive")
    if current_monthly_calls <= 0:
        raise ValueError("current_monthly_calls must be positive")

    saving = prompt_compression_saving_per_call(
        saved_prompt_tokens=saved_prompt_tokens,
        pricing=pricing,
        cache_hit_rate=cache_hit_rate,
        retry_rate=retry_rate,
    )
    monthly_burden = (
        (upfront_cost_usd / payback_horizon_months)
        + (retrain_cycle_cost_usd / base_rotation_months)
        + monthly_adapter_ops_usd
    )
    if saving <= 0.0:
        q_star = math.inf
        ratio = 0.0
    else:
        q_star = monthly_burden / saving
        ratio = current_monthly_calls / q_star

    return PromptCompressionBreakeven(
        saved_prompt_tokens=saved_prompt_tokens,
        cache_hit_rate=cache_hit_rate,
        saving_per_call_usd=saving,
        monthly_fixed_burden_usd=monthly_burden,
        breakeven_monthly_calls=q_star,
        current_monthly_calls=current_monthly_calls,
        exceeds_breakeven=current_monthly_calls >= q_star,
        utilization_ratio=ratio,
    )


@dataclass(frozen=True)
class LoRAInvestment:
    """Full lifecycle cost structure for a Rung 4 LoRA fine-tuning project."""

    data_curation_usd: float
    engineering_usd: float
    gpu_training_usd: float
    eval_and_governance_usd: float
    retrain_cycle_cost_usd: float
    base_rotation_months: float
    monthly_adapter_ops_usd: float
    specialised_monthly_inference_usd: float
    quality_error_avoidance_monthly_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.base_rotation_months <= 0:
            raise ValueError("base_rotation_months must be positive")
        for field_name in (
            "data_curation_usd",
            "engineering_usd",
            "gpu_training_usd",
            "eval_and_governance_usd",
            "retrain_cycle_cost_usd",
            "monthly_adapter_ops_usd",
            "specialised_monthly_inference_usd",
            "quality_error_avoidance_monthly_usd",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} cannot be negative")

    @property
    def upfront_cost_usd(self) -> float:
        return (
            self.data_curation_usd
            + self.engineering_usd
            + self.gpu_training_usd
            + self.eval_and_governance_usd
        )

    @property
    def monthly_retrain_tax_usd(self) -> float:
        return (
            self.retrain_cycle_cost_usd / self.base_rotation_months
            + self.monthly_adapter_ops_usd
        )


@dataclass(frozen=True)
class LoRAROIResult:
    """Financial decision output including re-training tax and discounted NPV."""

    workload: str
    baseline_monthly_usd: float
    specialised_monthly_inference_usd: float
    gross_monthly_inference_saving_usd: float
    monthly_retrain_tax_usd: float
    net_monthly_inference_saving_usd: float
    net_monthly_total_saving_usd: float
    upfront_cost_usd: float
    upfront_cost_inr: float
    payback_months_inference_only: float
    payback_months_with_quality: float
    npv_inference_only_usd: float
    npv_with_quality_usd: float
    horizon_months: int
    annual_discount_rate: float
    fx_inr_per_usd: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _discounted_npv(
    upfront_usd: float,
    monthly_net_usd: float,
    horizon_months: int,
    annual_discount_rate: float,
) -> float:
    monthly_rate = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    pv = 0.0
    for m in range(1, horizon_months + 1):
        pv += monthly_net_usd / ((1.0 + monthly_rate) ** m)
    return pv - upfront_usd


def evaluate_lora_roi(
    baseline_traffic: WorkloadTraffic,
    baseline_pricing: TokenPricing,
    investment: LoRAInvestment,
    horizon_months: int = 18,
    annual_discount_rate: float = 0.10,
    fx_inr_per_usd: float = 90.0,
) -> LoRAROIResult:
    """Evaluate LoRA ROI, payback period, and NPV net of base-model rotation tax."""
    if horizon_months <= 0:
        raise ValueError("horizon_months must be positive")
    if annual_discount_rate < 0:
        raise ValueError("annual_discount_rate cannot be negative")

    base_cost = monthly_api_cost(
        baseline_traffic, baseline_pricing, fx_inr_per_usd=fx_inr_per_usd
    )
    gross_inf_saving = (
        base_cost.total_monthly_usd - investment.specialised_monthly_inference_usd
    )
    retrain_tax = investment.monthly_retrain_tax_usd
    net_inf_saving = gross_inf_saving - retrain_tax
    net_total_saving = (
        net_inf_saving + investment.quality_error_avoidance_monthly_usd
    )

    upfront = investment.upfront_cost_usd
    payback_inf = upfront / net_inf_saving if net_inf_saving > 0 else math.inf
    payback_total = upfront / net_total_saving if net_total_saving > 0 else math.inf

    npv_inf = _discounted_npv(
        upfront, net_inf_saving, horizon_months, annual_discount_rate
    )
    npv_total = _discounted_npv(
        upfront, net_total_saving, horizon_months, annual_discount_rate
    )

    return LoRAROIResult(
        workload=baseline_traffic.name,
        baseline_monthly_usd=base_cost.total_monthly_usd,
        specialised_monthly_inference_usd=investment.specialised_monthly_inference_usd,
        gross_monthly_inference_saving_usd=gross_inf_saving,
        monthly_retrain_tax_usd=retrain_tax,
        net_monthly_inference_saving_usd=net_inf_saving,
        net_monthly_total_saving_usd=net_total_saving,
        upfront_cost_usd=upfront,
        upfront_cost_inr=upfront * fx_inr_per_usd,
        payback_months_inference_only=payback_inf,
        payback_months_with_quality=payback_total,
        npv_inference_only_usd=npv_inf,
        npv_with_quality_usd=npv_total,
        horizon_months=horizon_months,
        annual_discount_rate=annual_discount_rate,
        fx_inr_per_usd=fx_inr_per_usd,
    )


def rotation_tax_sensitivity(
    baseline_traffic: WorkloadTraffic,
    baseline_pricing: TokenPricing,
    investment: LoRAInvestment,
    rotation_months_grid: Sequence[float] = (3.0, 6.0, 9.0, 12.0, 18.0),
    horizon_months: int = 18,
) -> List[Dict[str, float]]:
    """Sweep base-model rotation cadences to quantify re-training tax sensitivity."""
    rows: List[Dict[str, float]] = []
    for rot in rotation_months_grid:
        varied = LoRAInvestment(
            data_curation_usd=investment.data_curation_usd,
            engineering_usd=investment.engineering_usd,
            gpu_training_usd=investment.gpu_training_usd,
            eval_and_governance_usd=investment.eval_and_governance_usd,
            retrain_cycle_cost_usd=investment.retrain_cycle_cost_usd,
            base_rotation_months=rot,
            monthly_adapter_ops_usd=investment.monthly_adapter_ops_usd,
            specialised_monthly_inference_usd=investment.specialised_monthly_inference_usd,
            quality_error_avoidance_monthly_usd=investment.quality_error_avoidance_monthly_usd,
        )
        res = evaluate_lora_roi(
            baseline_traffic,
            baseline_pricing,
            varied,
            horizon_months=horizon_months,
        )
        rows.append(
            {
                "base_rotation_months": float(rot),
                "monthly_retrain_tax_usd": res.monthly_retrain_tax_usd,
                "net_monthly_inference_saving_usd": res.net_monthly_inference_saving_usd,
                "payback_months_inference_only": res.payback_months_inference_only,
                "npv_inference_only_usd": res.npv_inference_only_usd,
            }
        )
    return rows
