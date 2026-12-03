"""Multiplicative energy-optimisation waterfall: quantisation, batching, caching, routing.

Computes exact staged energy reductions from an unoptimised baseline (e.g., dense BF16,
batch size 1-4, no prefix caching, no small-model routing, low utilisation) through
successive engineering interventions, verifying zero-residual multiplicative and
additive closure at every stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from shlh.energy.physics import (
    JOULES_PER_KWH,
    JOULES_PER_WH,
    HardwareProfile,
    InferenceEnergyResult,
    ModelProfile,
    Precision,
    evaluate_inference_energy,
)


@dataclass(frozen=True)
class OptimisationStage:
    """One engineering lever in the sequential energy-reduction waterfall."""

    stage_name: str
    description: str
    j_per_total_tok_before: float
    j_per_total_tok_after: float
    wh_per_1k_tok_after: float
    step_reduction_factor: float        # before / after (>= 1.0 means energy saved)
    step_savings_j_per_tok: float       # before - after
    cumulative_factor: float            # baseline / after
    cumulative_savings_pct: float       # (1 - after/baseline) * 100
    annual_mwh_after: float
    annual_electricity_usd_after: float
    annual_electricity_inr_after: float


@dataclass(frozen=True)
class EnergyWaterfallReport:
    """Zero-residual staged energy-optimisation audit."""

    workload_label: str
    monthly_total_tokens: float
    electricity_usd_per_kwh: float
    inr_per_usd: float
    baseline_j_per_tok: float
    final_j_per_tok: float
    total_multiplicative_factor: float
    product_of_step_factors: float
    multiplicative_residual: float      # Must be ~0.0 (exact conservation check)
    additive_savings_j_per_tok: float
    additive_residual_j_per_tok: float  # Must be ~0.0
    baseline_annual_mwh: float
    final_annual_mwh: float
    annual_mwh_saved: float
    annual_usd_saved: float
    annual_inr_saved: float
    stages: List[OptimisationStage]


def routed_j_per_token(
    primary_result: InferenceEnergyResult,
    small_result: InferenceEnergyResult,
    small_route_fraction: float,
    router_overhead_j_per_request: float = 0.05,
) -> float:
    """Compute weighted J/total-token when routing routine fraction to a smaller model.

    ``router_overhead_j_per_request`` accounts for the lightweight classifier / embedding
    router executed per incoming request (typically 0.02-0.10 J on CPU/small encoder).
    """
    if not (0.0 <= small_route_fraction <= 1.0):
        raise ValueError("small_route_fraction must be in [0, 1]")
    if router_overhead_j_per_request < 0.0:
        raise ValueError("router_overhead_j_per_request must be non-negative")

    tokens_per_req = primary_result.prompt_tokens + primary_result.output_tokens
    router_j_per_tok = router_overhead_j_per_request / tokens_per_req
    weighted_model_j = (
        (1.0 - small_route_fraction) * primary_result.j_per_total_tok_all_in
        + small_route_fraction * small_result.j_per_total_tok_all_in
    )
    return weighted_model_j + router_j_per_tok


def run_energy_optimisation_waterfall(
    workload_label: str,
    hw: HardwareProfile,
    primary_model: ModelProfile,
    small_model: ModelProfile,
    monthly_total_tokens: float,
    prompt_tokens: int = 1_800,
    output_tokens: int = 250,
    baseline_precision: Precision = "bf16",
    target_precision: Precision = "fp8",
    baseline_batch: int = 2,
    target_batch: int = 32,
    prefix_cache_hit_ratio: float = 0.55,
    small_route_fraction: float = 0.72,
    baseline_utilisation: float = 0.35,
    target_utilisation: float = 0.72,
    pue: Optional[float] = None,
    electricity_usd_per_kwh: float = 0.12,
    inr_per_usd: float = 90.0,
    router_overhead_j_per_request: float = 0.05,
) -> EnergyWaterfallReport:
    """Run a 5-stage multiplicative energy-reduction waterfall with zero-residual closure.

    Stages:
      1. Quantisation (baseline_precision -> target_precision, plus FP8 KV cache)
      2. Continuous batching (baseline_batch -> target_batch)
      3. Prefix caching (0 -> prefix_cache_hit_ratio)
      4. Utilisation right-sizing (baseline_utilisation -> target_utilisation, cutting idle burn)
      5. Small-model routing (routing small_route_fraction of requests to small_model)
    """
    if monthly_total_tokens <= 0.0:
        raise ValueError("monthly_total_tokens must be positive")
    if electricity_usd_per_kwh < 0.0 or inr_per_usd <= 0.0:
        raise ValueError("Invalid electricity rate or FX rate")

    annual_tokens = monthly_total_tokens * 12.0

    def _annual_mwh(j_per_tok: float) -> float:
        return (j_per_tok * annual_tokens) / (JOULES_PER_KWH * 1_000.0)

    # Stage 0: Baseline
    s0 = evaluate_inference_energy(
        hw=hw,
        model=primary_model,
        precision=baseline_precision,
        batch_size=baseline_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=0.0,
        utilisation=baseline_utilisation,
        pue=pue,
    )
    baseline_j = s0.j_per_total_tok_all_in

    # Stage 1: Quantisation
    s1 = evaluate_inference_energy(
        hw=hw,
        model=primary_model,
        precision=target_precision,
        batch_size=baseline_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=0.0,
        utilisation=baseline_utilisation,
        pue=pue,
    )

    # Stage 2: Continuous batching
    s2 = evaluate_inference_energy(
        hw=hw,
        model=primary_model,
        precision=target_precision,
        batch_size=target_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=0.0,
        utilisation=baseline_utilisation,
        pue=pue,
    )

    # Stage 3: Prefix caching
    s3 = evaluate_inference_energy(
        hw=hw,
        model=primary_model,
        precision=target_precision,
        batch_size=target_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
        utilisation=baseline_utilisation,
        pue=pue,
    )

    # Stage 4: Utilisation right-sizing (eliminating idle cluster burn via autoscale/packing)
    s4 = evaluate_inference_energy(
        hw=hw,
        model=primary_model,
        precision=target_precision,
        batch_size=target_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
        utilisation=target_utilisation,
        pue=pue,
    )

    # Stage 5: Routine-query routing to smaller specialised model
    s5_small = evaluate_inference_energy(
        hw=hw,
        model=small_model,
        precision=target_precision,
        batch_size=target_batch,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
        utilisation=target_utilisation,
        pue=pue,
    )
    s5_j = routed_j_per_token(
        primary_result=s4,
        small_result=s5_small,
        small_route_fraction=small_route_fraction,
        router_overhead_j_per_request=router_overhead_j_per_request,
    )

    raw_steps = [
        (
            "Quantisation",
            f"{baseline_precision.upper()} -> {target_precision.upper()} weights & FP8 KV cache",
            s1.j_per_total_tok_all_in,
        ),
        (
            "Continuous batching",
            f"Steady-state batch size {baseline_batch} -> {target_batch}",
            s2.j_per_total_tok_all_in,
        ),
        (
            "Prefix caching",
            f"Shared system/document prefix hit rate 0% -> {prefix_cache_hit_ratio * 100:.0f}%",
            s3.j_per_total_tok_all_in,
        ),
        (
            "Utilisation right-sizing",
            f"Active fleet utilisation {baseline_utilisation * 100:.0f}% -> {target_utilisation * 100:.0f}%",
            s4.j_per_total_tok_all_in,
        ),
        (
            "Small-model routing",
            f"Route {small_route_fraction * 100:.0f}% of routine calls to {small_model.name}",
            s5_j,
        ),
    ]

    stages: List[OptimisationStage] = []
    prev_j = baseline_j
    prod_factors = 1.0
    sum_savings = 0.0

    for name, desc, after_j in raw_steps:
        step_factor = prev_j / after_j
        step_savings = prev_j - after_j
        cum_factor = baseline_j / after_j
        cum_pct = (1.0 - after_j / baseline_j) * 100.0
        ann_mwh = _annual_mwh(after_j)
        ann_usd = ann_mwh * 1_000.0 * electricity_usd_per_kwh
        ann_inr = ann_usd * inr_per_usd

        stages.append(
            OptimisationStage(
                stage_name=name,
                description=desc,
                j_per_total_tok_before=prev_j,
                j_per_total_tok_after=after_j,
                wh_per_1k_tok_after=after_j * 1_000.0 / JOULES_PER_WH,
                step_reduction_factor=step_factor,
                step_savings_j_per_tok=step_savings,
                cumulative_factor=cum_factor,
                cumulative_savings_pct=cum_pct,
                annual_mwh_after=ann_mwh,
                annual_electricity_usd_after=ann_usd,
                annual_electricity_inr_after=ann_inr,
            )
        )
        prod_factors *= step_factor
        sum_savings += step_savings
        prev_j = after_j

    final_j = prev_j
    total_factor = baseline_j / final_j
    base_mwh = _annual_mwh(baseline_j)
    final_mwh = _annual_mwh(final_j)
    saved_mwh = base_mwh - final_mwh
    saved_usd = saved_mwh * 1_000.0 * electricity_usd_per_kwh

    return EnergyWaterfallReport(
        workload_label=workload_label,
        monthly_total_tokens=monthly_total_tokens,
        electricity_usd_per_kwh=electricity_usd_per_kwh,
        inr_per_usd=inr_per_usd,
        baseline_j_per_tok=baseline_j,
        final_j_per_tok=final_j,
        total_multiplicative_factor=total_factor,
        product_of_step_factors=prod_factors,
        multiplicative_residual=abs(total_factor - prod_factors),
        additive_savings_j_per_tok=sum_savings,
        additive_residual_j_per_tok=abs((baseline_j - final_j) - sum_savings),
        baseline_annual_mwh=base_mwh,
        final_annual_mwh=final_mwh,
        annual_mwh_saved=saved_mwh,
        annual_usd_saved=saved_usd,
        annual_inr_saved=saved_usd * inr_per_usd,
        stages=stages,
    )
