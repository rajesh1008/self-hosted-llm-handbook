"""Framework 11: CFO investment dossier, break-even utilisation, sensitivity tornado & GO/NO-GO engine.

Reconciles commercial API pricing with Chapter 1's case ledger (mid 2/0.10/10, frontier
10/1.00/50, small 0.10/0.01/0.50 USD per Mtok; reasoning billed as output; INR 90/USD;
engineering FTE loaded at USD 2,829/month) and compares honestly against both commercial
APIs and managed serverless open-weight APIs (USD 0.15/0.60 per Mtok).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shlh.cap3_cloud.sizing_parity import (
    HOURS_PER_MONTH,
    SECONDS_PER_MONTH,
    SizingResult,
    WorkloadProfile,
)

INR_PER_USD = 90.0                    # Case ledger planning exchange rate
FTE_MONTHLY_USD = 2_829.0             # Case ledger Ch 3: mid-band engineer, 1.3x loading

# Commercial API price bands (USD per 1M tokens: uncached_in, cached_in, output_and_reasoning)
API_PRICE_TIERS: dict[str, tuple[float, float, float]] = {
    "frontier": (10.00, 1.00, 50.00),
    "mid": (2.00, 0.10, 10.00),
    "small": (0.10, 0.01, 0.50),
}

# Managed serverless open-weight planning band (Chapter 2 case ledger: USD 0.15 in / 0.60 out)
SERVERLESS_OPEN_WEIGHT_PRICE = (0.15, 0.03, 0.60)
# Guardrail request token profile (small tier: 600 input + 40 output)
GUARDRAIL_INPUT_TOKENS = 600
GUARDRAIL_OUTPUT_TOKENS = 40


def compute_commercial_api_monthly_cost(
    workload: WorkloadProfile,
    api_price_multiplier: float = 1.0,
    traffic_multiplier: float = 1.0,
) -> dict[str, float]:
    """Compute monthly commercial API spend reconciled with Chapter 1's cost structure."""
    if workload.api_tier not in API_PRICE_TIERS:
        raise ValueError(f"Unknown api_tier: {workload.api_tier}")

    p_in, p_cached, p_out = API_PRICE_TIERS[workload.api_tier]
    p_in *= api_price_multiplier
    p_cached *= api_price_multiplier
    p_out *= api_price_multiplier

    base_calls = workload.monthly_primary_calls * traffic_multiplier
    billed_calls = base_calls * (1.0 + workload.schema_retry_rate) * (1.0 + workload.eval_replay_fraction)

    cached_tok = workload.cached_prefix_tokens * workload.prefix_cache_hit_rate
    uncached_in_tok = max(0.0, workload.mean_input_tokens - cached_tok)
    out_and_reason_tok = workload.mean_output_tokens + workload.mean_reasoning_tokens

    primary_in_usd = (billed_calls * uncached_in_tok / 1e6) * p_in
    primary_cached_usd = (billed_calls * cached_tok / 1e6) * p_cached
    primary_out_usd = (billed_calls * out_and_reason_tok / 1e6) * p_out

    # Guardrail cost on small tier
    g_in, _, g_out = API_PRICE_TIERS["small"]
    guardrail_usd = (
        billed_calls
        * workload.guardrail_calls_per_req
        * ((GUARDRAIL_INPUT_TOKENS * g_in + GUARDRAIL_OUTPUT_TOKENS * g_out) / 1e6)
        * api_price_multiplier
    )

    total_usd = primary_in_usd + primary_cached_usd + primary_out_usd + guardrail_usd

    # Managed serverless open-weight comparison (note: vision workloads carry +30% multimodal premium)
    s_in, s_cached, s_out = SERVERLESS_OPEN_WEIGHT_PRICE
    vision_mult = 1.30 if workload.requires_vision else 1.0
    serverless_usd = (
        billed_calls
        * (
            (uncached_in_tok * s_in + cached_tok * s_cached + out_and_reason_tok * s_out) / 1e6
        )
        * vision_mult
        + guardrail_usd
    )

    return {
        "billed_calls": round(billed_calls, 1),
        "primary_uncached_input_usd": round(primary_in_usd, 2),
        "primary_cached_input_usd": round(primary_cached_usd, 2),
        "primary_output_reasoning_usd": round(primary_out_usd, 2),
        "guardrail_usd": round(guardrail_usd, 2),
        "total_commercial_api_usd": round(total_usd, 2),
        "total_commercial_api_inr_lakh": round((total_usd * INR_PER_USD) / 1e5, 2),
        "managed_serverless_open_weight_usd": round(serverless_usd, 2),
        "cost_per_1k_primary_calls_usd": round((total_usd / max(base_calls, 1.0)) * 1000.0, 4),
    }


@dataclass(frozen=True)
class SelfHostedFinancialInputs:
    """Fully loaded cloud GPU endpoint operating and migration cost assumptions."""

    fte_allocation: float             # Platform engineering FTE share (e.g. 0.40 or 1.00)
    infra_overhead_monthly_usd: float # Load balancer, NAT/egress, Prometheus/OTel, NVMe/S3 weights
    rag_vector_store_monthly_usd: float  # Hybrid search / reranker / citation verifier infra (0 if non-RAG)
    one_time_migration_capex_usd: float  # Golden-set labelling, IaC, shadow soak, security review
    amortisation_months: int = 12
    use_reserved_1yr: bool = True
    quality_error_delta_pct_pts: float = 0.0  # Positive means candidate has higher error rate than API


def compute_self_hosted_tco(
    workload: WorkloadProfile,
    sizing: SizingResult,
    fin: SelfHostedFinancialInputs,
    gpu_price_multiplier: float = 1.0,
    fte_multiplier: float = 1.0,
    traffic_multiplier: float = 1.0,
    error_delta_override_pct_pts: float | None = None,
) -> dict[str, float]:
    """Compute fully loaded monthly and 12-month TCO for a dedicated cloud GPU endpoint."""
    base_gpu_monthly = (
        sizing.monthly_gpu_reserved_usd if fin.use_reserved_1yr else sizing.monthly_gpu_ondemand_usd
    )
    gpu_compute_usd = base_gpu_monthly * gpu_price_multiplier
    fte_usd = fin.fte_allocation * FTE_MONTHLY_USD * fte_multiplier
    infra_usd = fin.infra_overhead_monthly_usd + fin.rag_vector_store_monthly_usd
    amortised_capex_usd = fin.one_time_migration_capex_usd / max(fin.amortisation_months, 1)

    err_delta_pp = (
        error_delta_override_pct_pts
        if error_delta_override_pct_pts is not None
        else fin.quality_error_delta_pct_pts
    )
    err_delta_frac = max(0.0, err_delta_pp / 100.0)
    error_risk_usd = workload.monthly_primary_calls * traffic_multiplier * err_delta_frac * workload.error_cost_usd

    monthly_opex_usd = gpu_compute_usd + fte_usd + infra_usd + error_risk_usd
    monthly_fully_loaded_usd = monthly_opex_usd + amortised_capex_usd

    return {
        "gpu_compute_monthly_usd": round(gpu_compute_usd, 2),
        "engineering_fte_monthly_usd": round(fte_usd, 2),
        "infra_and_rag_monthly_usd": round(infra_usd, 2),
        "error_risk_monthly_usd": round(error_risk_usd, 2),
        "amortised_capex_monthly_usd": round(amortised_capex_usd, 2),
        "monthly_opex_usd": round(monthly_opex_usd, 2),
        "monthly_fully_loaded_usd": round(monthly_fully_loaded_usd, 2),
        "annual_fully_loaded_usd": round(monthly_fully_loaded_usd * 12.0, 2),
        "annual_fully_loaded_inr_lakh": round((monthly_fully_loaded_usd * 12.0 * INR_PER_USD) / 1e5, 2),
    }


def compute_breakeven_utilisation(
    workload: WorkloadProfile,
    sizing: SizingResult,
    tco: dict[str, float],
    api_baseline: dict[str, float],
) -> dict[str, float]:
    """Derive exact break-even GPU utilisation U* where self-hosted TCO == API spend.

    At 100% average cluster utilisation (lambda_max = ha_replicas * replica_capacity_rps),
    the cluster handles N_max = lambda_max * SECONDS_PER_MONTH primary-equivalent calls/month.
    Commercial API spend scales linearly with utilisation U in [0, 1]:
        C_api(U) = U * N_max * c_api_per_call
    Dedicated self-hosted cost C_self is fixed for a provisioned HA cluster.
    Setting C_api(U*) = C_self yields:
        U* = C_self / (N_max * c_api_per_call) = U_forecast * (C_self / C_api_forecast)
    """
    api_cost = api_baseline["total_commercial_api_usd"]
    self_cost = tco["monthly_fully_loaded_usd"]
    forecast_util_pct = sizing.avg_utilisation_pct

    if api_cost <= 0 or forecast_util_pct <= 0:
        return {
            "forecast_utilisation_pct": forecast_util_pct,
            "breakeven_utilisation_vs_api_pct": 999.0,
            "utilisation_margin_vs_api_pct_pts": -999.0,
            "utilisation_safety_ratio": 0.0,
            "breakeven_utilisation_vs_serverless_pct": 999.0,
        }

    u_star_api = forecast_util_pct * (self_cost / api_cost)
    serverless_cost = api_baseline["managed_serverless_open_weight_usd"]
    u_star_serverless = forecast_util_pct * (self_cost / max(serverless_cost, 1e-6))
    safety_ratio = forecast_util_pct / max(u_star_api, 1e-6)

    return {
        "forecast_utilisation_pct": round(forecast_util_pct, 2),
        "breakeven_utilisation_vs_api_pct": round(u_star_api, 2),
        "utilisation_margin_vs_api_pct_pts": round(forecast_util_pct - u_star_api, 2),
        "utilisation_safety_ratio": round(safety_ratio, 2),
        "breakeven_utilisation_vs_serverless_pct": round(u_star_serverless, 2),
    }


def run_sensitivity_tornado(
    workload: WorkloadProfile,
    sizing: SizingResult,
    fin: SelfHostedFinancialInputs,
) -> list[dict[str, Any]]:
    """Compute 12-month net-savings sensitivity across 6 CFO risk drivers, sorted by swing."""
    base_api = compute_commercial_api_monthly_cost(workload)
    base_tco = compute_self_hosted_tco(workload, sizing, fin)
    base_annual_savings = (base_api["total_commercial_api_usd"] - base_tco["monthly_fully_loaded_usd"]) * 12.0

    def _annual_net(
        api_mult: float = 1.0,
        gpu_mult: float = 1.0,
        traffic_mult: float = 1.0,
        fte_mult: float = 1.0,
        err_delta_pp: float = 0.0,
        use_ondemand: bool = False,
    ) -> float:
        api = compute_commercial_api_monthly_cost(workload, api_price_multiplier=api_mult, traffic_multiplier=traffic_mult)
        fin_local = SelfHostedFinancialInputs(
            fte_allocation=fin.fte_allocation,
            infra_overhead_monthly_usd=fin.infra_overhead_monthly_usd,
            rag_vector_store_monthly_usd=fin.rag_vector_store_monthly_usd,
            one_time_migration_capex_usd=fin.one_time_migration_capex_usd,
            amortisation_months=fin.amortisation_months,
            use_reserved_1yr=not use_ondemand,
            quality_error_delta_pct_pts=err_delta_pp,
        )
        tco = compute_self_hosted_tco(
            workload, sizing, fin_local,
            gpu_price_multiplier=gpu_mult,
            fte_multiplier=fte_mult,
            traffic_multiplier=traffic_mult,
            error_delta_override_pct_pts=err_delta_pp,
        )
        return (api["total_commercial_api_usd"] - tco["monthly_fully_loaded_usd"]) * 12.0

    drivers = [
        (
            "Commercial API price movement (-50% cut vs +10% hike)",
            _annual_net(api_mult=0.50),
            _annual_net(api_mult=1.10),
        ),
        (
            "Traffic volume / utilisation (-40% drop vs +40% growth)",
            _annual_net(traffic_mult=0.60),
            _annual_net(traffic_mult=1.40),
        ),
        (
            "Cloud GPU rate (+25% premium vs -25% discount)",
            _annual_net(gpu_mult=1.25),
            _annual_net(gpu_mult=0.75),
        ),
        (
            "Reservation commitment (On-demand vs 1-yr reserved)",
            _annual_net(use_ondemand=True),
            base_annual_savings,
        ),
        (
            "Quality error-rate regression (+0.50 pp vs 0.00 pp parity)",
            _annual_net(err_delta_pp=0.50),
            base_annual_savings,
        ),
        (
            "Platform engineering FTE loading (+35% vs -20%)",
            _annual_net(fte_mult=1.35),
            _annual_net(fte_mult=0.80),
        ),
    ]

    rows = []
    for label, low_val, high_val in drivers:
        lo = min(low_val, high_val)
        hi = max(low_val, high_val)
        rows.append({
            "driver": label,
            "base_annual_savings_usd": round(base_annual_savings, 2),
            "downside_annual_savings_usd": round(lo, 2),
            "upside_annual_savings_usd": round(hi, 2),
            "swing_usd": round(hi - lo, 2),
            "stays_positive_in_downside": lo > 0.0,
        })

    rows.sort(key=lambda r: r["swing_usd"], reverse=True)
    return rows


def evaluate_go_nogo(
    workload: WorkloadProfile,
    model_is_osi: bool,
    licence_counsel_cleared: bool,
    parity_passed: bool,
    golden_set_verifiable: bool,
    peak_goodput_pct: float,
    sizing: SizingResult,
    fin: SelfHostedFinancialInputs,
    min_savings_pct: float = 25.0,
    max_payback_months: float = 6.0,
    min_util_safety_ratio: float = 1.50,
    min_peak_goodput_pct: float = 98.5,
) -> dict[str, Any]:
    """Six-gate CFO & Principal Architect GO / NO-GO decision engine."""
    api = compute_commercial_api_monthly_cost(workload)
    tco = compute_self_hosted_tco(workload, sizing, fin)
    be = compute_breakeven_utilisation(workload, sizing, tco, api)

    monthly_savings_opex = api["total_commercial_api_usd"] - tco["monthly_opex_usd"]
    monthly_savings_loaded = api["total_commercial_api_usd"] - tco["monthly_fully_loaded_usd"]
    savings_pct = (monthly_savings_loaded / max(api["total_commercial_api_usd"], 1e-6)) * 100.0
    payback_months = (
        fin.one_time_migration_capex_usd / monthly_savings_opex
        if monthly_savings_opex > 0
        else 999.0
    )

    # Gate 1: Quality parity & statistical verifiability
    g1_pass = parity_passed and golden_set_verifiable

    # Gate 2: Peak SLO goodput
    g2_pass = sizing.fits and (peak_goodput_pct >= min_peak_goodput_pct)

    # Gate 3: Financial return (or sovereignty/air-gap legal mandate)
    g3_financial = (savings_pct >= min_savings_pct) and (payback_months <= max_payback_months)
    g3_pass = True if workload.air_gapped_mandate else g3_financial

    # Gate 4: Break-even utilisation safety ratio U_forecast / U* >= 1.50x (33%+ volume buffer)
    g4_margin = be["utilisation_safety_ratio"] >= min_util_safety_ratio
    g4_pass = True if workload.air_gapped_mandate else g4_margin

    # Gate 5: Licence & Sovereignty
    if workload.strict_osi_only:
        g5_pass = model_is_osi
    else:
        g5_pass = model_is_osi or licence_counsel_cleared

    # Gate 6: Operational capacity (on-call rota must not consume >25% of engineering headcount)
    oncall_fraction = workload.oncall_rota_size / max(workload.engineering_headcount, 1)
    g6_pass = oncall_fraction <= 0.25

    gates = {
        "gate_1_quality_parity_and_verifiability": g1_pass,
        "gate_2_peak_slo_goodput": g2_pass,
        "gate_3_financial_return_or_mandate": g3_pass,
        "gate_4_breakeven_utilisation_margin": g4_pass,
        "gate_5_licence_and_sovereignty": g5_pass,
        "gate_6_operational_oncall_capacity": g6_pass,
    }
    failed_gates = [k for k, v in gates.items() if not v]

    if not failed_gates:
        decision = "GO_SOVEREIGNTY_MANDATED" if workload.air_gapped_mandate else "GO"
    else:
        decision = "NO_GO"

    # Recommend best fallback when NO_GO
    if decision == "NO_GO":
        if not g1_pass and workload.error_cost_usd >= 100.0:
            recommendation = "STAY_ON_COMMERCIAL_FRONTIER_API_WITH_STANDBY_FALLBACK"
        elif not g6_pass:
            recommendation = "STAY_ON_API_AND_SERVERLESS_PLUS_DESKSIDE_BOX"
        elif api["managed_serverless_open_weight_usd"] < api["total_commercial_api_usd"] * 0.60:
            recommendation = "ROUTE_TO_MANAGED_SERVERLESS_OPEN_WEIGHT_API"
        else:
            recommendation = "STAY_ON_COMMERCIAL_API"
    else:
        recommendation = (
            "DEPLOY_AIRGAPPED_ON_PREM_H100_NODE"
            if workload.air_gapped_mandate
            else f"DEPLOY_DEDICATED_{sizing.gpu_sku}_VLLM_ENDPOINT"
        )

    return {
        "workload_id": workload.workload_id,
        "ref_arch": workload.ref_arch,
        "organisation": workload.organisation,
        "decision": decision,
        "recommendation": recommendation,
        "failed_gates": failed_gates,
        "gates": gates,
        "commercial_api_monthly_usd": api["total_commercial_api_usd"],
        "managed_serverless_monthly_usd": api["managed_serverless_open_weight_usd"],
        "self_hosted_monthly_loaded_usd": tco["monthly_fully_loaded_usd"],
        "monthly_net_savings_usd": round(monthly_savings_loaded, 2),
        "annual_net_savings_usd": round(monthly_savings_loaded * 12.0, 2),
        "annual_net_savings_inr_lakh": round((monthly_savings_loaded * 12.0 * INR_PER_USD) / 1e5, 2),
        "savings_pct": round(savings_pct, 2),
        "payback_months": round(payback_months, 2),
        "forecast_utilisation_pct": be["forecast_utilisation_pct"],
        "breakeven_utilisation_vs_api_pct": be["breakeven_utilisation_vs_api_pct"],
        "utilisation_margin_pct_pts": be["utilisation_margin_vs_api_pct_pts"],
        "utilisation_safety_ratio": be["utilisation_safety_ratio"],
        "peak_goodput_pct": round(peak_goodput_pct, 2),
        "oncall_headcount_fraction": round(oncall_fraction, 3),
        "api_breakdown": api,
        "tco_breakdown": tco,
    }
