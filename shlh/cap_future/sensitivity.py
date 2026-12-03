"""Multi-shock break-even sensitivity simulator (API collapse vs HW perf/W vs model efficiency).

Models the interplay of:
- Commercial API price collapse factor k_api in (0, 1]
- Hardware performance-per-dollar and performance-per-Watt gain factor k_hw >= 1
- Model / routing efficiency gain factor k_eff >= 1 (MoE, hybrid SSM, distillation, cascades)
- Utilisation shift u in (0.05, 0.95) and M/G/1 queueing tail latency
- Irreducible platform engineering FTE floor and sovereignty override
- Multi-year commitment lock-in (3-year reserved vs 1-year vs on-demand) under API price deflation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class EstateEconomicsBaseline:
    """Monthly baseline economics for a candidate self-hosted portfolio."""

    estate_name: str
    portfolio_label: str
    monthly_api_spend_usd: float          # Baseline commercial API spend at k_api = 1.0
    monthly_gpu_infra_usd: float          # Dedicated GPU rent/amortisation + networking at k_hw=1, k_eff=1
    monthly_energy_usd: float             # Power + cooling (PUE-adjusted) at k_hw=1, k_eff=1
    monthly_fte_usd: float                # Loaded platform engineering headcount (invariant to silicon!)
    monthly_overhead_risk_usd: float      # Observability, eval harness, residual error/compliance buffer
    baseline_utilisation: float           # Mean cluster utilisation (0..1)
    mean_service_time_s: float            # Mean per-request service time at baseline
    service_cv_sq: float                  # Squared CV of service time (c_s^2) for M/G/1 queueing
    p95_queue_slo_s: float                # Target upper bound on mean/tail queueing wait
    hard_sovereignty_mandate: bool = False
    inr_per_usd: float = 90.0             # Case-ledger planning rate


@dataclass(frozen=True)
class ShockVector:
    """Simultaneous multi-axis technology shock specification."""

    label: str
    api_price_factor: float = 1.0         # e.g. 0.50 means -50% API price collapse
    hw_perf_per_dollar: float = 1.0       # e.g. 1.50 means +50% sustained goodput/$
    hw_perf_per_watt: float = 1.0         # e.g. 1.60 means +60% sustained goodput/W
    model_efficiency_gain: float = 1.0    # e.g. 1.40 means 40% more throughput per GPU (MoE/SSM/cascade)
    utilisation_override: Optional[float] = None


def mg1_queue_wait_s(utilisation: float, mean_service_time_s: float, service_cv_sq: float = 1.5) -> float:
    """Exact Pollaczek-Khinchine mean queueing wait time W_q for an M/G/1 server.

    W_q = (rho * S_bar * (1 + c_s^2)) / (2 * (1 - rho))
    """
    if not (0.0 <= utilisation < 1.0):
        raise ValueError(f"utilisation must lie in [0, 1), got {utilisation}")
    if mean_service_time_s <= 0.0 or service_cv_sq < 0.0:
        raise ValueError("mean_service_time_s must be > 0 and service_cv_sq >= 0")
    return (utilisation * mean_service_time_s * (1.0 + service_cv_sq)) / (2.0 * (1.0 - utilisation))


def simulate_shock_scenario(
    base: EstateEconomicsBaseline,
    shock: ShockVector,
) -> Dict[str, object]:
    """Evaluate self-hosted vs commercial API TCO, break-even thresholds, and queueing health."""
    if shock.api_price_factor <= 0.0:
        raise ValueError("api_price_factor must be > 0")
    if shock.hw_perf_per_dollar <= 0.0 or shock.hw_perf_per_watt <= 0.0 or shock.model_efficiency_gain <= 0.0:
        raise ValueError("hardware and model efficiency multipliers must be > 0")

    util = base.baseline_utilisation if shock.utilisation_override is None else shock.utilisation_override
    if not (0.05 <= util < 0.99):
        raise ValueError("utilisation must lie in [0.05, 0.99)")

    # Effective utilisation scaling relative to baseline: lower utilisation wastes fixed capacity
    # (or equivalently, to hold fixed workload throughput, required GPU count scales inversely with
    # k_hw * k_eff, while an unexpected drop in demand leaves provisioned GPUs idle until resized).
    util_ratio = base.baseline_utilisation / util  # >1 if utilisation dropped (cost per served unit rises)

    api_monthly_usd = base.monthly_api_spend_usd * shock.api_price_factor

    # Infra scales down with hw_perf_per_dollar * model_efficiency_gain, but shifts with util_ratio
    # when capacity isn't instantaneously elastic.
    infra_monthly_usd = (
        base.monthly_gpu_infra_usd / (shock.hw_perf_per_dollar * shock.model_efficiency_gain)
    ) * util_ratio
    energy_monthly_usd = (
        base.monthly_energy_usd / (shock.hw_perf_per_watt * shock.model_efficiency_gain)
    ) * util_ratio

    # Human engineering FTEs and baseline governance/eval overhead are invariant to silicon!
    fte_monthly_usd = base.monthly_fte_usd
    overhead_monthly_usd = base.monthly_overhead_risk_usd

    self_hosted_monthly_usd = infra_monthly_usd + energy_monthly_usd + fte_monthly_usd + overhead_monthly_usd
    monthly_savings_usd = api_monthly_usd - self_hosted_monthly_usd
    savings_pct = (monthly_savings_usd / api_monthly_usd * 100.0) if api_monthly_usd > 0 else 0.0

    # Closed-form break-even API price factor k_api* where self_hosted == k_api* * base_api
    breakeven_api_factor = self_hosted_monthly_usd / base.monthly_api_spend_usd
    breakeven_api_drop_pct = (1.0 - breakeven_api_factor) * 100.0

    # Irreducible human + governance floor (as k_hw -> infinity and k_eff -> infinity)
    fte_floor_api_factor = (fte_monthly_usd + overhead_monthly_usd) / base.monthly_api_spend_usd
    fte_share_of_tco_pct = (fte_monthly_usd / self_hosted_monthly_usd) * 100.0

    # Queueing health
    effective_service_s = base.mean_service_time_s / math.sqrt(shock.hw_perf_per_dollar * shock.model_efficiency_gain)
    mean_queue_wait_s = mg1_queue_wait_s(util, effective_service_s, base.service_cv_sq)
    # Approximate p95 wait via exponential tail proxy 3.0 * W_q for planning diagnostics
    approx_p95_wait_s = 3.0 * mean_queue_wait_s
    slo_pass = approx_p95_wait_s <= base.p95_queue_slo_s

    if base.hard_sovereignty_mandate:
        verdict = "SELF_HOST_MANDATED_SOVEREIGNTY"
    elif not slo_pass:
        verdict = "SCALE_OUT_REQUIRED_SLO_BREACH"
    elif monthly_savings_usd > 0:
        verdict = "SELF_HOST_ECONOMICAL"
    else:
        verdict = "REVERT_OR_HYBRID_API"

    return {
        "estate_name": base.estate_name,
        "portfolio_label": base.portfolio_label,
        "shock_label": shock.label,
        "api_price_factor": shock.api_price_factor,
        "hw_perf_per_dollar": shock.hw_perf_per_dollar,
        "hw_perf_per_watt": shock.hw_perf_per_watt,
        "model_efficiency_gain": shock.model_efficiency_gain,
        "utilisation": util,
        "api_monthly_usd": round(api_monthly_usd, 2),
        "infra_monthly_usd": round(infra_monthly_usd, 2),
        "energy_monthly_usd": round(energy_monthly_usd, 2),
        "fte_monthly_usd": round(fte_monthly_usd, 2),
        "overhead_monthly_usd": round(overhead_monthly_usd, 2),
        "self_hosted_monthly_usd": round(self_hosted_monthly_usd, 2),
        "monthly_savings_usd": round(monthly_savings_usd, 2),
        "monthly_savings_inr_lakh": round((monthly_savings_usd * base.inr_per_usd) / 100_000.0, 2),
        "savings_pct": round(savings_pct, 2),
        "breakeven_api_factor": round(breakeven_api_factor, 4),
        "breakeven_api_drop_pct": round(breakeven_api_drop_pct, 2),
        "fte_floor_api_factor": round(fte_floor_api_factor, 4),
        "fte_share_of_tco_pct": round(fte_share_of_tco_pct, 2),
        "mean_queue_wait_s": round(mean_queue_wait_s, 3),
        "approx_p95_wait_s": round(approx_p95_wait_s, 3),
        "slo_pass": slo_pass,
        "verdict": verdict,
    }


def breakeven_surface_grid(
    base: EstateEconomicsBaseline,
    api_factors: Tuple[float, ...],
    hw_multipliers: Tuple[float, ...],
    model_efficiency_gain: float = 1.0,
) -> List[Dict[str, float]]:
    """Compute a 2D sensitivity grid over (api_price_factor, hw_perf_per_dollar)."""
    rows: List[Dict[str, float]] = []
    for k_api in api_factors:
        for k_hw in hw_multipliers:
            res = simulate_shock_scenario(
                base,
                ShockVector(
                    label=f"api={k_api:.2f}_hw={k_hw:.2f}",
                    api_price_factor=k_api,
                    hw_perf_per_dollar=k_hw,
                    hw_perf_per_watt=k_hw,
                    model_efficiency_gain=model_efficiency_gain,
                ),
            )
            rows.append(
                {
                    "api_price_factor": k_api,
                    "hw_perf_per_dollar": k_hw,
                    "monthly_savings_usd": float(res["monthly_savings_usd"]),
                    "self_hosted_monthly_usd": float(res["self_hosted_monthly_usd"]),
                    "api_monthly_usd": float(res["api_monthly_usd"]),
                    "fte_share_of_tco_pct": float(res["fte_share_of_tco_pct"]),
                }
            )
    return rows


def commitment_lockin_analysis(
    monthly_ondemand_gpu_usd: float,
    monthly_api_start_usd: float,
    monthly_fixed_fte_and_oh_usd: float,
    annual_api_deflation_rate: float = 0.40,
    annual_hw_perf_gain_rate: float = 0.35,
    discount_rate_annual: float = 0.10,
    horizon_months: int = 36,
    one_yr_discount: float = 0.22,
    three_yr_discount: float = 0.42,
) -> Dict[str, float]:
    """Compare 36-month Net Present Cost (NPC) of 3-yr lock-in vs 1-yr rolling vs hybrid/API.

    Under rapid API price deflation and annual silicon improvements, a 3-year rigid GPU
    reservation locks in Year-1 hardware economics and removes the option to migrate to
    next-generation silicon or cheaper APIs in Months 13–36.
    """
    if not (0.0 <= annual_api_deflation_rate < 1.0):
        raise ValueError("annual_api_deflation_rate must lie in [0, 1)")
    if horizon_months < 12:
        raise ValueError("horizon_months must be >= 12")

    r_m = (1.0 + discount_rate_annual) ** (1.0 / 12.0) - 1.0
    api_m_decay = (1.0 - annual_api_deflation_rate) ** (1.0 / 12.0)
    hw_yr_factor = 1.0 + annual_hw_perf_gain_rate

    npc_3yr_lock = 0.0
    npc_1yr_rolling = 0.0
    npc_adaptive_hybrid = 0.0
    npc_api_only = 0.0
    adaptive_switch_month = 0

    for m in range(horizon_months):
        disc = 1.0 / ((1.0 + r_m) ** m)
        year_idx = m // 12  # 0, 1, 2

        # 1. Pure API decaying monthly
        api_m = monthly_api_start_usd * (api_m_decay ** m)
        npc_api_only += api_m * disc

        # 2. 3-year locked reservation: fixed GPU rate for all 36 months + FTEs
        c_3yr = monthly_ondemand_gpu_usd * (1.0 - three_yr_discount) + monthly_fixed_fte_and_oh_usd
        npc_3yr_lock += c_3yr * disc

        # 3. 1-year rolling reservation: re-prices onto newer silicon each year
        gpu_1yr_gen = (monthly_ondemand_gpu_usd / (hw_yr_factor ** year_idx)) * (1.0 - one_yr_discount)
        c_1yr = gpu_1yr_gen + monthly_fixed_fte_and_oh_usd
        npc_1yr_rolling += c_1yr * disc

        # 4. Adaptive quarterly-refresh option (1-yr tranches + option to switch back to API at annual boundary)
        if year_idx == 0:
            c_adapt = c_1yr
        else:
            # At start of each year, compare rolling 1-yr self-host vs API (with 1-month exit overhead amortised)
            if api_m < c_1yr:
                c_adapt = api_m
                if adaptive_switch_month == 0:
                    adaptive_switch_month = m + 1
            else:
                c_adapt = c_1yr
        npc_adaptive_hybrid += c_adapt * disc

    option_value_usd = npc_3yr_lock - npc_adaptive_hybrid
    rolling_vs_3yr_gain_usd = npc_3yr_lock - npc_1yr_rolling

    return {
        "horizon_months": float(horizon_months),
        "annual_api_deflation_rate": annual_api_deflation_rate,
        "annual_hw_perf_gain_rate": annual_hw_perf_gain_rate,
        "npc_3yr_lock_usd": round(npc_3yr_lock, 2),
        "npc_1yr_rolling_usd": round(npc_1yr_rolling, 2),
        "npc_adaptive_hybrid_usd": round(npc_adaptive_hybrid, 2),
        "npc_api_only_usd": round(npc_api_only, 2),
        "option_value_of_flexibility_usd": round(option_value_usd, 2),
        "rolling_vs_3yr_gain_usd": round(rolling_vs_3yr_gain_usd, 2),
        "adaptive_switch_month": float(adaptive_switch_month),
    }


def build_default_case_baselines() -> Dict[str, EstateEconomicsBaseline]:
    """Synthetic running-case baselines consistent with the handbook's Case Ledger."""
    return {
        "saffron_core_cloud": EstateEconomicsBaseline(
            estate_name="Saffron Ledger Services",
            portfolio_label="RA7+RA8 Core Cloud Self-Hosted (invoice_extraction + knowledge_assistant)",
            monthly_api_spend_usd=33_947.47,   # Matches ch106 RA7 (6,362.54) + RA8 (27,584.93)
            monthly_gpu_infra_usd=5_640.00,    # Dedicated cloud GPU + HA + retrieval infra
            monthly_energy_usd=420.00,         # Embedded/attributed power+PUE slice
            monthly_fte_usd=4_243.50,          # 1.5 FTEs at USD 2,829/FTE-month (case ledger)
            monthly_overhead_risk_usd=1_360.00,  # Observability, golden-set refresh, residual risk
            baseline_utilisation=0.52,
            mean_service_time_s=1.05,
            service_cv_sq=1.80,
            p95_queue_slo_s=6.00,
            hard_sovereignty_mandate=False,
        ),
        "saffron_full_portfolio": EstateEconomicsBaseline(
            estate_name="Saffron Ledger Services",
            portfolio_label="Full 7-Workload Hybrid Estate (Oct 2026 API Baseline)",
            monthly_api_spend_usd=68_376.00,   # Exact case ledger Oct 2026 invoice
            monthly_gpu_infra_usd=11_400.00,   # Multi-node cluster + serverless overflow + EU standby
            monthly_energy_usd=880.00,
            monthly_fte_usd=11_316.00,         # 4.0 FTE inference team at USD 2,829/FTE-month
            monthly_overhead_risk_usd=3_200.00,
            baseline_utilisation=0.55,
            mean_service_time_s=1.10,
            service_cv_sq=2.00,
            p95_queue_slo_s=7.00,
            hard_sovereignty_mandate=False,
        ),
        "nilgiri_labs": EstateEconomicsBaseline(
            estate_name="Nilgiri Labs",
            portfolio_label="Coimbatore 6-Person Startup (Desk-Side 128 GB + Serverless vs Self-Hosted Cloud)",
            monthly_api_spend_usd=1_900.00,    # Exact case ledger Oct 2026 spend
            monthly_gpu_infra_usd=1_450.00,    # Single dedicated cloud GPU / amortised ops
            monthly_energy_usd=95.00,
            monthly_fte_usd=2_829.00,          # Even 1.0 FTE opportunity cost overwhelms USD 1,900 spend
            monthly_overhead_risk_usd=250.00,
            baseline_utilisation=0.22,
            mean_service_time_s=0.95,
            service_cv_sq=1.40,
            p95_queue_slo_s=4.50,
            hard_sovereignty_mandate=False,
        ),
        "aldermoor_health": EstateEconomicsBaseline(
            estate_name="Aldermoor Health Data GmbH",
            portfolio_label="Leipzig Air-Gapped 8x H100 Clinical Node (Strict EU Sovereignty & OSI-Only)",
            monthly_api_spend_usd=18_500.00,   # Hypothetical equivalent commercial API volume
            monthly_gpu_infra_usd=14_200.00,   # Amortised 8x H100 air-gapped node + support
            monthly_energy_usd=2_650.00,       # German industrial electricity + DC cooling PUE 1.35
            monthly_fte_usd=8_487.00,          # 3.0 FTE air-gap / change-board ops
            monthly_overhead_risk_usd=2_400.00,  # Air-gap manifest validation + nightly replay
            baseline_utilisation=0.46,
            mean_service_time_s=1.80,
            service_cv_sq=1.20,
            p95_queue_slo_s=8.00,
            hard_sovereignty_mandate=True,     # Inelastic to API price cuts!
        ),
    }
