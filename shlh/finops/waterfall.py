"""Monthly unit-cost-per-1M-tokens CFO variance waterfall and engineering ROI engine.

Decomposes blended estate unit cost (USD per 1M SLO-compliant goodput tokens):
    u_bar = sum_w s_w * (r_w / (U_w * eta_w))
into four exact, zero-residual drivers:
  1. Mix variance (s_w shift, including small-model routing)
  2. Rate variance (r_w shift from RI/Spot portfolio optimisation)
  3. Utilisation variance (U_w shift from waste reclamation, MIG right-sizing, autoscaling)
  4. Efficiency variance (eta_w shift from FP8, prefix caching, speculative decoding)

Implements both:
  - Executive chained bridge (standard management-accounting presentation)
  - Order-invariant Logarithmic Mean Divisia Index (LMDI) decomposition (zero interaction bias)
Plus a CFO ROI / payback / NPV evaluator for engineering inference optimisations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class WorkloadPeriodMetrics:
    """Monthly FinOps unit-economics state for one inference workload."""

    workload: str
    goodput_mtok: float  # monthly SLO-compliant goodput volume (million tokens)
    blended_gpu_rate_usd: float  # effective all-in USD per GPU-hour
    goodput_utilisation: float  # U_good in (0, 1]
    efficiency_mtok_per_gpu_hr: float  # eta: Mtok/GPU-hr at 100% goodput utilisation

    def __post_init__(self) -> None:
        if self.goodput_mtok <= 0:
            raise ValueError("goodput_mtok must be positive")
        if self.blended_gpu_rate_usd <= 0:
            raise ValueError("blended_gpu_rate_usd must be positive")
        if not (0.0 < self.goodput_utilisation <= 1.0):
            raise ValueError("goodput_utilisation must be in (0, 1]")
        if self.efficiency_mtok_per_gpu_hr <= 0:
            raise ValueError("efficiency_mtok_per_gpu_hr must be positive")

    @property
    def unit_cost_usd_per_mtok(self) -> float:
        """Unit cost u_w = r_w / (U_w * eta_w) in USD per 1M goodput tokens."""
        return self.blended_gpu_rate_usd / (self.goodput_utilisation * self.efficiency_mtok_per_gpu_hr)

    @property
    def total_spend_usd(self) -> float:
        """Monthly GPU spend for this workload (USD)."""
        return self.goodput_mtok * self.unit_cost_usd_per_mtok

    @property
    def paid_gpu_hours(self) -> float:
        """Implied monthly paid GPU-hours for this workload."""
        return self.total_spend_usd / self.blended_gpu_rate_usd


@dataclass(frozen=True)
class VarianceWaterfall:
    """Exact CFO unit-cost and total-spend variance bridge from baseline to target month."""

    baseline_unit_cost_usd: float
    target_unit_cost_usd: float
    total_unit_cost_delta_usd: float
    mix_variance_usd: float
    rate_variance_usd: float
    utilisation_variance_usd: float
    efficiency_variance_usd: float
    residual_usd: float  # guaranteed ~0.0 (< 1e-10)

    baseline_volume_mtok: float
    target_volume_mtok: float
    baseline_spend_usd: float
    target_spend_usd: float
    total_spend_delta_usd: float
    volume_spend_effect_usd: float
    mix_spend_effect_usd: float
    rate_spend_effect_usd: float
    utilisation_spend_effect_usd: float
    efficiency_spend_effect_usd: float

    # Order-invariant LMDI cross-check on the within-workload unit-cost deltas
    lmdi_rate_variance_usd: float
    lmdi_utilisation_variance_usd: float
    lmdi_efficiency_variance_usd: float
    lmdi_mix_variance_usd: float
    lmdi_residual_usd: float


def log_mean(a: float, b: float) -> float:
    """Logarithmic mean L(a, b) = (a - b) / (ln(a) - ln(b)), continuous at a == b."""
    if a <= 0 or b <= 0:
        raise ValueError("log_mean requires strictly positive arguments")
    if abs(a - b) <= 1e-12 * max(a, b):
        return 0.5 * (a + b)
    return (a - b) / (math.log(a) - math.log(b))


def compute_variance_waterfall(
    baseline: Sequence[WorkloadPeriodMetrics],
    target: Sequence[WorkloadPeriodMetrics],
) -> VarianceWaterfall:
    """Compute exact chained CFO waterfall and order-invariant LMDI cross-check.

    Both sequences must contain the same workload names (matched by workload key).
    """
    b_map = {w.workload: w for w in baseline}
    t_map = {w.workload: w for w in target}
    if not b_map or set(b_map.keys()) != set(t_map.keys()):
        raise ValueError("baseline and target must contain identical non-empty workload sets")

    workloads = sorted(b_map.keys())
    v0 = sum(b_map[k].goodput_mtok for k in workloads)
    v1 = sum(t_map[k].goodput_mtok for k in workloads)

    def _blended(shares: dict[str, float], rates: dict[str, float], utils: dict[str, float], effs: dict[str, float]) -> float:
        return sum(shares[k] * (rates[k] / (utils[k] * effs[k])) for k in workloads)

    s0 = {k: b_map[k].goodput_mtok / v0 for k in workloads}
    s1 = {k: t_map[k].goodput_mtok / v1 for k in workloads}
    r0 = {k: b_map[k].blended_gpu_rate_usd for k in workloads}
    r1 = {k: t_map[k].blended_gpu_rate_usd for k in workloads}
    u0 = {k: b_map[k].goodput_utilisation for k in workloads}
    u1 = {k: t_map[k].goodput_utilisation for k in workloads}
    e0 = {k: b_map[k].efficiency_mtok_per_gpu_hr for k in workloads}
    e1 = {k: t_map[k].efficiency_mtok_per_gpu_hr for k in workloads}

    # Chained bridge: Baseline -> Mix -> Rate -> Utilisation -> Efficiency -> Target
    step0 = _blended(s0, r0, u0, e0)
    step1 = _blended(s1, r0, u0, e0)
    step2 = _blended(s1, r1, u0, e0)
    step3 = _blended(s1, r1, u1, e0)
    step4 = _blended(s1, r1, u1, e1)

    d_mix = step1 - step0
    d_rate = step2 - step1
    d_util = step3 - step2
    d_eff = step4 - step3
    total_delta = step4 - step0
    residual = total_delta - (d_mix + d_rate + d_util + d_eff)

    # Spend bridge: Spend_1 - Spend_0 = (V1 - V0) * u_bar_0 + V1 * (u_bar_1 - u_bar_0)
    spend0 = v0 * step0
    spend1 = v1 * step4
    vol_spend = (v1 - v0) * step0
    mix_spend = v1 * d_mix
    rate_spend = v1 * d_rate
    util_spend = v1 * d_util
    eff_spend = v1 * d_eff

    # Order-invariant LMDI decomposition for unit cost:
    # u_bar_1 - u_bar_0 = sum_w (s1_w * u1_w - s0_w * u0_w)
    #                   = sum_w [ (s1_w - s0_w) * 0.5*(u0_w + u1_w) + 0.5*(s0_w + s1_w) * (u1_w - u0_w) ]
    # Notice Bennet's exact identity splits mix vs within-workload cost symmetrically!
    # Then each workload's (u1_w - u0_w) is split via exact LMDI:
    # u1_w - u0_w = L(u1_w, u0_w) * [ ln(r1/r0) - ln(U1/U0) - ln(eta1/eta0) ]
    lmdi_mix = 0.0
    lmdi_rate = 0.0
    lmdi_util = 0.0
    lmdi_eff = 0.0
    for k in workloads:
        uw0 = b_map[k].unit_cost_usd_per_mtok
        uw1 = t_map[k].unit_cost_usd_per_mtok
        lmdi_mix += (s1[k] - s0[k]) * 0.5 * (uw0 + uw1)
        avg_share = 0.5 * (s0[k] + s1[k])
        lm = log_mean(uw1, uw0)
        lmdi_rate += avg_share * lm * math.log(r1[k] / r0[k])
        lmdi_util += avg_share * lm * (-math.log(u1[k] / u0[k]))
        lmdi_eff += avg_share * lm * (-math.log(e1[k] / e0[k]))

    lmdi_res = total_delta - (lmdi_mix + lmdi_rate + lmdi_util + lmdi_eff)

    return VarianceWaterfall(
        baseline_unit_cost_usd=round(step0, 6),
        target_unit_cost_usd=round(step4, 6),
        total_unit_cost_delta_usd=round(total_delta, 6),
        mix_variance_usd=round(d_mix, 6),
        rate_variance_usd=round(d_rate, 6),
        utilisation_variance_usd=round(d_util, 6),
        efficiency_variance_usd=round(d_eff, 6),
        residual_usd=residual,
        baseline_volume_mtok=round(v0, 3),
        target_volume_mtok=round(v1, 3),
        baseline_spend_usd=round(spend0, 2),
        target_spend_usd=round(spend1, 2),
        total_spend_delta_usd=round(spend1 - spend0, 2),
        volume_spend_effect_usd=round(vol_spend, 2),
        mix_spend_effect_usd=round(mix_spend, 2),
        rate_spend_effect_usd=round(rate_spend, 2),
        utilisation_spend_effect_usd=round(util_spend, 2),
        efficiency_spend_effect_usd=round(eff_spend, 2),
        lmdi_rate_variance_usd=round(lmdi_rate, 6),
        lmdi_utilisation_variance_usd=round(lmdi_util, 6),
        lmdi_efficiency_variance_usd=round(lmdi_eff, 6),
        lmdi_mix_variance_usd=round(lmdi_mix, 6),
        lmdi_residual_usd=lmdi_res,
    )


@dataclass(frozen=True)
class EngineeringLever:
    """CFO business-case specification for an inference optimisation lever."""

    name: str
    lever_type: str  # "efficiency" | "mix" | "utilisation"
    addressed_monthly_spend_usd: float  # baseline spend of workloads targeted by this lever
    cost_reduction_fraction: float  # net fractional cost drop on addressed spend, in (0, 1)
    engineering_fte_months: float  # build + golden-set validation + rollout effort
    fte_monthly_cost_usd: float  # loaded FTE-month cost (Saffron: USD 2,829)
    ongoing_monthly_ops_usd: float = 0.0  # recurring router/calibration/monitoring overhead
    eval_compute_oneoff_usd: float = 0.0  # one-off golden-set GPU validation cost
    notes: str = ""

    def __post_init__(self) -> None:
        if self.addressed_monthly_spend_usd < 0:
            raise ValueError("addressed_monthly_spend_usd must be non-negative")
        if not (0.0 <= self.cost_reduction_fraction < 1.0):
            raise ValueError("cost_reduction_fraction must be in [0, 1)")
        if self.engineering_fte_months < 0 or self.fte_monthly_cost_usd < 0:
            raise ValueError("FTE inputs must be non-negative")


@dataclass(frozen=True)
class LeverROI:
    """Financial ROI metrics for one engineering optimisation lever."""

    name: str
    lever_type: str
    gross_monthly_saving_usd: float
    net_monthly_saving_usd: float
    net_monthly_saving_inr: float
    oneoff_investment_usd: float
    payback_months: float
    payback_days: float
    npv_12m_usd: float
    annualised_roi_pct: float
    verdict: str


def evaluate_engineering_roi(
    lever: EngineeringLever,
    annual_discount_rate: float = 0.12,
    inr_per_usd: float = 90.0,
) -> LeverROI:
    """Compute payback, 12-month NPV, and annualised ROI in CFO terms."""
    gross_save = lever.addressed_monthly_spend_usd * lever.cost_reduction_fraction
    net_save = gross_save - lever.ongoing_monthly_ops_usd
    oneoff = lever.engineering_fte_months * lever.fte_monthly_cost_usd + lever.eval_compute_oneoff_usd

    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    pv_12m = sum(net_save / ((1.0 + r_m) ** m) for m in range(1, 13))
    npv_12m = pv_12m - oneoff

    if net_save <= 0:
        payback_m = float("inf")
        payback_d = float("inf")
        roi_pct = -100.0 if oneoff > 0 else 0.0
        verdict = "REJECT_NEGATIVE_NET_SAVING"
    else:
        payback_m = oneoff / net_save if oneoff > 0 else 0.0
        payback_d = payback_m * 30.0
        roi_pct = ((12.0 * net_save - oneoff) / oneoff * 100.0) if oneoff > 0 else float("inf")
        if payback_m <= 3.0 and npv_12m > 0:
            verdict = "APPROVE_PRIORITY_1"
        elif payback_m <= 6.0 and npv_12m > 0:
            verdict = "APPROVE_PRIORITY_2"
        elif npv_12m > 0:
            verdict = "DEFER_LOW_VELOCITY"
        else:
            verdict = "REJECT_NEGATIVE_NPV"

    return LeverROI(
        name=lever.name,
        lever_type=lever.lever_type,
        gross_monthly_saving_usd=round(gross_save, 2),
        net_monthly_saving_usd=round(net_save, 2),
        net_monthly_saving_inr=round(net_save * inr_per_usd, 2),
        oneoff_investment_usd=round(oneoff, 2),
        payback_months=round(payback_m, 2) if math.isfinite(payback_m) else float("inf"),
        payback_days=round(payback_d, 1) if math.isfinite(payback_d) else float("inf"),
        npv_12m_usd=round(npv_12m, 2),
        annualised_roi_pct=round(roi_pct, 1) if math.isfinite(roi_pct) else float("inf"),
        verdict=verdict,
    )


def speculative_decoding_speedup(
    mean_accepted_tokens: float,
    draft_steps: int,
    draft_to_target_cost_ratio: float,
    batch_saturation_penalty: float = 1.0,
) -> float:
    """Compute effective speculative decoding throughput multiplier.

    Under memory-bound low-batch decode, verifying `draft_steps` tokens alongside 1 target
    step costs ~1 target forward pass plus `draft_steps * draft_to_target_cost_ratio`.
    At high batch sizes (compute-bound), extra verification FLOPs incur `batch_saturation_penalty > 1`,
    which can push effective speedup below 1.0 (net slowdown!).
    """
    if mean_accepted_tokens < 0 or draft_steps <= 0 or draft_to_target_cost_ratio < 0:
        raise ValueError("invalid speculative decoding parameters")
    if batch_saturation_penalty <= 0:
        raise ValueError("batch_saturation_penalty must be positive")
    tokens_per_cycle = 1.0 + min(mean_accepted_tokens, float(draft_steps))
    cycle_cost = batch_saturation_penalty + draft_steps * draft_to_target_cost_ratio
    return tokens_per_cycle / cycle_cost
