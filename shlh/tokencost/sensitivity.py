"""Sensitivity tornado analysis and running-case economic models (Unit 25).

Covers:
  1. Standardised H100-80GB SXM baseline configurations (Owned CapEx, 3-Yr Reserved,
     1-Yr Reserved, On-Demand, Spot) for Blueprint §14 #6 worked example.
  2. One-at-a-time sensitivity tornado analysis ranked by $/Mtok swing.
  3. Saffron Ledger CFO Farah Siddiqui's scrutiny across invoice_extraction,
     tax_notice_triage, and contract_review (API vs serverless vs dedicated vs owned).
  4. Nilgiri Labs cash-constrained startup desk-side vs cloud vs API calculation.
  5. Aldermoor Health Data GmbH air-gapped EU compliance cost floor.

All case numbers are explicitly synthetic planning assumptions (Nov 2026).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from .comparator import (
    ApiPricingTier,
    WorkloadProfile,
    api_cost_breakdown,
    equal_quality_comparison,
    solve_breakeven_utilisation,
)
from .tco import (
    ComputeSpec,
    CurrencyConfig,
    FacilitySpec,
    LabourAndOpsSpec,
    OverheadSpec,
    TokenCostResult,
    compute_honest_token_cost,
)


@dataclass(frozen=True)
class TornadoBar:
    """Single factor swing in a sensitivity tornado analysis."""

    factor: str
    low_label: str
    high_label: str
    baseline_usd_per_mtok: float
    low_case_usd_per_mtok: float
    high_case_usd_per_mtok: float
    swing_usd_per_mtok: float
    swing_inr_per_mtok: float


@dataclass(frozen=True)
class ScenarioSummary:
    """Compact cross-mode monthly and per-Mtok summary for a running case."""

    workload: str
    useful_mtok_month: float
    api_monthly_usd: float
    api_usd_per_mtok: float
    serverless_monthly_usd: float | None
    serverless_usd_per_mtok: float | None
    reserved_monthly_usd: float
    reserved_usd_per_mtok: float
    reserved_utilisation: float
    owned_monthly_usd: float
    owned_usd_per_mtok: float
    owned_utilisation: float
    recommended_mode: str
    rationale: str


# Standard illustrative API tiers from case-ledger.md (Nov 2026 planning bands)
FRONTIER_API = ApiPricingTier(
    name="Frontier API (10/1/50)",
    input_usd_per_mtok=10.0,
    cached_input_usd_per_mtok=1.0,
    output_usd_per_mtok=50.0,
)
MID_API = ApiPricingTier(
    name="Mid-tier API (2/0.10/10)",
    input_usd_per_mtok=2.0,
    cached_input_usd_per_mtok=0.10,
    output_usd_per_mtok=10.0,
)
SERVERLESS_OPEN_API = ApiPricingTier(
    name="Serverless open-weight (0.15/0.0375/0.60)",
    input_usd_per_mtok=0.15,
    cached_input_usd_per_mtok=0.0375,
    output_usd_per_mtok=0.60,
)
SERVERLESS_VISION_API = ApiPricingTier(
    name="Serverless open-vision proxy (0.25/0.0625/0.90)",
    input_usd_per_mtok=0.25,
    cached_input_usd_per_mtok=0.0625,
    output_usd_per_mtok=0.90,
)


def baseline_h100_specs(
    sustained_tok_per_sec: float = 800.0,
    utilisation: float = 0.40,
    fte_per_gpu_owned: float = 0.25,
    fte_per_gpu_cloud: float = 0.20,
) -> dict[str, tuple[ComputeSpec, FacilitySpec, LabourAndOpsSpec, OverheadSpec]]:
    """Return standardised 1x H100-80GB SXM production slice configs (illustrative Nov 2026).

    Represents 1/8th slice of an 8x H100 HGX production cluster serving a 70B-120B class
    open-weight model under interactive latency SLOs (default 800 blended tok/s/GPU).
    """
    base_overhead = OverheadSpec(
        utilisation=utilisation,
        retry_fraction=0.06,
        guardrail_fraction=0.03,
        eval_replay_fraction=0.04,
        failed_abandoned_fraction=0.02,
        finetune_amort_monthly_usd=150.0,
        output_token_share=0.15,
        decode_to_prefill_cost_ratio=5.0,
    )

    owned_compute = ComputeSpec(
        name="Owned H100-80GB (3-yr CapEx)",
        mode="owned_capex",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=sustained_tok_per_sec,
        capex_per_gpu_usd=35_000.0,  # 1/8 of USD 280,000 8xH100 HGX node
        depreciation_months=36,
        cost_of_capital_apr=0.10,
        residual_value_fraction=0.15,
        annual_warranty_fraction=0.06,
    )
    owned_facility = FacilitySpec(
        it_power_kw_per_gpu=1.35,  # 10.8 kW 8-GPU node / 8
        idle_power_fraction=0.30,
        pue=1.35,
        electricity_usd_per_kwh=0.12,  # Rs 10.80/kWh Pune/Bengaluru Tier-3 colo
        colocation_rack_monthly_usd=175.0,  # 1/8 of USD 1,400/mo 10kW rack
        network_egress_monthly_usd=45.0,
        storage_monthly_usd=40.0,
        software_licence_monthly_usd=100.0,
    )
    owned_labour = LabourAndOpsSpec(
        fte_count=fte_per_gpu_owned,
        fte_monthly_loaded_usd=2829.0,
        on_call_allowance_monthly_usd=60.0,
    )

    cloud_facility = FacilitySpec(
        it_power_kw_per_gpu=0.0,  # bundled into cloud hourly rate
        pue=1.0,
        electricity_usd_per_kwh=0.0,
        colocation_rack_monthly_usd=0.0,
        network_egress_monthly_usd=110.0,
        storage_monthly_usd=100.0,
        software_licence_monthly_usd=100.0,
    )
    cloud_labour = LabourAndOpsSpec(
        fte_count=fte_per_gpu_cloud,
        fte_monthly_loaded_usd=2829.0,
        on_call_allowance_monthly_usd=50.0,
    )

    reserved_3yr_compute = ComputeSpec(
        name="3-Yr Reserved H100-80GB",
        mode="reserved_3yr",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=sustained_tok_per_sec,
        hourly_rate_per_gpu_usd=1.80,
    )
    reserved_1yr_compute = ComputeSpec(
        name="1-Yr Reserved H100-80GB",
        mode="reserved_1yr",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=sustained_tok_per_sec,
        hourly_rate_per_gpu_usd=2.35,
    )
    on_demand_compute = ComputeSpec(
        name="On-Demand H100-80GB",
        mode="on_demand",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=sustained_tok_per_sec,
        hourly_rate_per_gpu_usd=3.50,
    )
    spot_compute = ComputeSpec(
        name="Spot / Preemptible H100-80GB",
        mode="spot",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=sustained_tok_per_sec,
        hourly_rate_per_gpu_usd=1.45,
        spot_interruption_tax=0.12,  # re-warmup, drain, and fallback buffer
    )

    return {
        "owned": (owned_compute, owned_facility, owned_labour, base_overhead),
        "reserved_3yr": (reserved_3yr_compute, cloud_facility, cloud_labour, base_overhead),
        "reserved_1yr": (reserved_1yr_compute, cloud_facility, cloud_labour, base_overhead),
        "on_demand": (on_demand_compute, cloud_facility, cloud_labour, base_overhead),
        "spot": (spot_compute, cloud_facility, cloud_labour, base_overhead),
    }


def run_tornado_analysis(
    compute: ComputeSpec,
    facility: FacilitySpec,
    labour: LabourAndOpsSpec,
    overhead: OverheadSpec,
    currency: CurrencyConfig = CurrencyConfig(),
) -> list[TornadoBar]:
    """One-at-a-time sensitivity tornado around the baseline Owned H100 configuration.

    Returns bars sorted descending by total USD/Mtok swing.
    """
    base_res = compute_honest_token_cost(compute, facility, labour, overhead, currency)
    base_cost = base_res.honest_usd_per_mtok

    cases: list[tuple[str, str, str, TokenCostResult, TokenCostResult]] = [
        (
            "GPU utilisation (U)",
            "75% (high batching)",
            "15% (diurnal / peak-sized)",
            compute_honest_token_cost(
                compute, facility, labour, replace(overhead, utilisation=0.75), currency
            ),
            compute_honest_token_cost(
                compute, facility, labour, replace(overhead, utilisation=0.15), currency
            ),
        ),
        (
            "Sustained throughput (tok/s/GPU)",
            "1,400 tok/s (FP8/MoE tuned)",
            "500 tok/s (long-ctx / BF16)",
            compute_honest_token_cost(
                replace(compute, sustained_tok_per_sec_per_gpu=1400.0),
                facility,
                labour,
                overhead,
                currency,
            ),
            compute_honest_token_cost(
                replace(compute, sustained_tok_per_sec_per_gpu=500.0),
                facility,
                labour,
                overhead,
                currency,
            ),
        ),
        (
            "Engineering & on-call FTE",
            "0.125 FTE (mature 8-GPU fleet)",
            "1.00 FTE (dedicated 1st workload)",
            compute_honest_token_cost(
                compute, facility, replace(labour, fte_count=0.125), overhead, currency
            ),
            compute_honest_token_cost(
                compute, facility, replace(labour, fte_count=1.00), overhead, currency
            ),
        ),
        (
            "Hardware CapEx & depreciation",
            "$28k / 48 mo",
            "$45k / 24 mo",
            compute_honest_token_cost(
                replace(compute, capex_per_gpu_usd=28_000.0, depreciation_months=48),
                facility,
                labour,
                overhead,
                currency,
            ),
            compute_honest_token_cost(
                replace(compute, capex_per_gpu_usd=45_000.0, depreciation_months=24),
                facility,
                labour,
                overhead,
                currency,
            ),
        ),
        (
            "Token overhead multiplier (Omega)",
            "1.04x (minimal retries)",
            "1.40x (retries + guard + eval)",
            compute_honest_token_cost(
                compute,
                facility,
                labour,
                replace(
                    overhead,
                    retry_fraction=0.02,
                    guardrail_fraction=0.01,
                    eval_replay_fraction=0.00,
                    failed_abandoned_fraction=0.01,
                ),
                currency,
            ),
            compute_honest_token_cost(
                compute,
                facility,
                labour,
                replace(
                    overhead,
                    retry_fraction=0.12,
                    guardrail_fraction=0.08,
                    eval_replay_fraction=0.15,
                    failed_abandoned_fraction=0.05,
                ),
                currency,
            ),
        ),
        (
            "Power, PUE & colo tariff",
            "$0.07/kWh, PUE 1.20",
            "$0.24/kWh, PUE 1.60",
            compute_honest_token_cost(
                compute,
                replace(facility, electricity_usd_per_kwh=0.07, pue=1.20),
                labour,
                overhead,
                currency,
            ),
            compute_honest_token_cost(
                compute,
                replace(facility, electricity_usd_per_kwh=0.24, pue=1.60),
                labour,
                overhead,
                currency,
            ),
        ),
        (
            "Fine-tuning & eval amortisation",
            "$0/mo (zero-shot)",
            "$500/mo (monthly LoRA + eval)",
            compute_honest_token_cost(
                compute,
                facility,
                labour,
                replace(overhead, finetune_amort_monthly_usd=0.0),
                currency,
            ),
            compute_honest_token_cost(
                compute,
                facility,
                labour,
                replace(overhead, finetune_amort_monthly_usd=500.0),
                currency,
            ),
        ),
    ]

    bars: list[TornadoBar] = []
    for factor, low_lbl, high_lbl, low_res, high_res in cases:
        lo = low_res.honest_usd_per_mtok
        hi = high_res.honest_usd_per_mtok
        swing = abs(hi - lo)
        bars.append(
            TornadoBar(
                factor=factor,
                low_label=low_lbl,
                high_label=high_lbl,
                baseline_usd_per_mtok=base_cost,
                low_case_usd_per_mtok=lo,
                high_case_usd_per_mtok=hi,
                swing_usd_per_mtok=swing,
                swing_inr_per_mtok=currency.usd_to_inr(swing),
            )
        )

    bars.sort(key=lambda b: b.swing_usd_per_mtok, reverse=True)
    return bars


def saffron_cfo_scrutiny(
    volume_multiplier: float = 1.0,
    currency: CurrencyConfig = CurrencyConfig(),
) -> list[ScenarioSummary]:
    """CFO Farah Siddiqui's scrutiny across Saffron Ledger's three flagship workloads.

    Matches case-ledger.md October 2026 workload volumes at volume_multiplier == 1.0:
      - invoice_extraction: 1,200,000 calls/mo, 1,800 in (600 cached @ 70%), 220 out, 6% retry
      - tax_notice_triage:    400,000 calls/mo, 1,100 in (500 cached @ 60%), 30 out + 650 reasoning
      - contract_review:        6,000 calls/mo, 38,000 in (2,000 cached @ 30%), 2,500 out + 4,000 reasoning, 4% retry
    """
    if volume_multiplier <= 0:
        raise ValueError("volume_multiplier must be positive")

    # 1. Invoice extraction (mid vision tier; Gemma 4 31B FP8 candidate on 1x H100 @ 1,600 tok/s)
    inv_wf = WorkloadProfile(
        name="invoice_extraction",
        monthly_requests=int(round(1_200_000 * volume_multiplier)),
        mean_input_tokens=1800.0,
        cached_prefix_tokens=600.0,
        cache_hit_rate=0.70,
        mean_output_tokens=220.0,
        mean_reasoning_tokens=0.0,
        retry_rate=0.06,
        tokenizer_fertility_ratio=1.05,
    )
    inv_api = api_cost_breakdown(MID_API, inv_wf, currency)
    inv_srv = api_cost_breakdown(SERVERLESS_VISION_API, inv_wf, currency, apply_fertility=True)

    # 2. Tax notice triage (mid tier; gpt-oss-120b MXFP4 candidate on 1x H100 @ 1,100 tok/s; month-end 2.2x spike)
    triage_wf = WorkloadProfile(
        name="tax_notice_triage",
        monthly_requests=int(round(400_000 * volume_multiplier)),
        mean_input_tokens=1100.0,
        cached_prefix_tokens=500.0,
        cache_hit_rate=0.60,
        mean_output_tokens=30.0,
        mean_reasoning_tokens=650.0,
        retry_rate=0.0,
        tokenizer_fertility_ratio=1.15,  # Ch 7: 70% EN / 20% HI / 10% MR fertility
    )
    triage_api = api_cost_breakdown(MID_API, triage_wf, currency)
    triage_srv = api_cost_breakdown(SERVERLESS_OPEN_API, triage_wf, currency, apply_fertility=True)

    # 3. Contract review (frontier tier, EU residency required -> shared US serverless fails gate)
    contract_wf = WorkloadProfile(
        name="contract_review",
        monthly_requests=int(round(6_000 * volume_multiplier)),
        mean_input_tokens=38_000.0,
        cached_prefix_tokens=2000.0,
        cache_hit_rate=0.30,
        mean_output_tokens=2500.0,
        mean_reasoning_tokens=4000.0,
        retry_rate=0.04,
        tokenizer_fertility_ratio=1.05,
        # Even a small 0.5% missed-clause delta at $400/error = $12,000/mo at 1x!
        error_rate_delta=0.005,
        cost_per_error_usd=400.0,
    )
    contract_api = api_cost_breakdown(FRONTIER_API, contract_wf, currency)

    # Helper to size minimum GPUs for a workload with peak/diurnal factor
    def _size_gpu_option(
        wf: WorkloadProfile,
        useful_mtok: float,
        sustained_tok_s: float,
        peak_to_avg: float,
        mode_key: str,
        fte_base: float,
        ft_monthly: float,
        api_ops_fte: float = 0.05,
    ) -> tuple[float, float, float]:
        # Tokens executed on self-hosted hardware include fertility + retries + evals
        exec_mtok = useful_mtok * wf.tokenizer_fertility_ratio * (1.0 + wf.retry_rate + 0.04)
        cap_1gpu_mtok = (sustained_tok_s * 730.0 * 3600.0) / 1_000_000.0
        # Need enough GPUs so peak_to_avg * avg_u <= 0.75 (headroom cap)
        required_gpus = max(1, math.ceil((exec_mtok * peak_to_avg) / (0.75 * cap_1gpu_mtok)))
        actual_u = min(0.95, exec_mtok / (required_gpus * cap_1gpu_mtok))

        specs = baseline_h100_specs(sustained_tok_per_sec=sustained_tok_s, utilisation=actual_u)
        comp, fac, lab, ov = specs[mode_key]
        comp = replace(comp, gpu_count=required_gpus)
        # Scale colo/net/storage linearly with GPUs; FTE scales sub-linearly
        fac = replace(
            fac,
            colocation_rack_monthly_usd=fac.colocation_rack_monthly_usd * required_gpus,
            network_egress_monthly_usd=fac.network_egress_monthly_usd * required_gpus,
            storage_monthly_usd=fac.storage_monthly_usd * required_gpus,
            software_licence_monthly_usd=fac.software_licence_monthly_usd * required_gpus,
        )
        total_fte = fte_base + 0.10 * max(0, required_gpus - 1)
        lab = replace(lab, fte_count=total_fte)
        ov = replace(
            ov,
            utilisation=actual_u,
            retry_fraction=wf.retry_rate,
            guardrail_fraction=0.0,
            eval_replay_fraction=0.04,
            failed_abandoned_fraction=0.0,
            finetune_amort_monthly_usd=ft_monthly,
        )
        res = compute_honest_token_cost(comp, fac, lab, ov, currency)
        # Express cost per INCUMBENT useful Mtok (so fertility tax is included honestly)
        monthly = res.total_monthly_usd
        # Add quality-error penalty if applicable
        monthly_with_quality = monthly + (
            wf.monthly_requests * wf.error_rate_delta * wf.cost_per_error_usd
        )
        return monthly_with_quality, monthly_with_quality / useful_mtok, actual_u

    summaries: list[ScenarioSummary] = []

    # Add 0.05 FTE ($141.45/mo) ops overhead to API and 0.10 FTE ($282.90/mo) to serverless (Ch 3 parity)
    api_ops = 0.05 * 2829.0
    srv_ops = 0.10 * 2829.0

    # --- Invoice extraction ---
    # Overnight batch possible? Under weekday diurnal traffic peak/avg = 1.8
    inv_res_mo, inv_res_mtok, inv_res_u = _size_gpu_option(
        inv_wf, inv_api.useful_total_mtok, 1600.0, 1.8, "reserved_1yr", 0.50, 200.0
    )
    inv_own_mo, inv_own_mtok, inv_own_u = _size_gpu_option(
        inv_wf, inv_api.useful_total_mtok, 1600.0, 1.8, "owned", 0.75, 200.0
    )
    inv_api_total = inv_api.total_monthly_usd + api_ops
    inv_srv_total = inv_srv.total_monthly_usd + srv_ops
    inv_opts = {
        "api": inv_api_total,
        "serverless_open": inv_srv_total,
        "reserved_1yr": inv_res_mo,
        "owned_capex": inv_own_mo,
    }
    inv_win = min(inv_opts, key=inv_opts.get)
    summaries.append(
        ScenarioSummary(
            workload="invoice_extraction",
            useful_mtok_month=inv_api.useful_total_mtok,
            api_monthly_usd=inv_api_total,
            api_usd_per_mtok=inv_api_total / inv_api.useful_total_mtok,
            serverless_monthly_usd=inv_srv_total,
            serverless_usd_per_mtok=inv_srv_total / inv_api.useful_total_mtok,
            reserved_monthly_usd=inv_res_mo,
            reserved_usd_per_mtok=inv_res_mtok,
            reserved_utilisation=inv_res_u,
            owned_monthly_usd=inv_own_mo,
            owned_usd_per_mtok=inv_own_mtok,
            owned_utilisation=inv_own_u,
            recommended_mode=inv_win,
            rationale=(
                "If serverless open-vision passes Leena's zero-retention gate, it wins on cost; "
                "against the commercial mid-tier API alone, self-hosted Owned H100 already wins at 1x "
                "(and saves 45% at 5x, or >60% if accounts approves overnight batching)."
            ),
        )
    )

    # --- Tax notice triage ---
    # Severe month-end spike (2.2x from day 25) plus weekday skew -> peak/avg = 3.2
    tri_res_mo, tri_res_mtok, tri_res_u = _size_gpu_option(
        triage_wf, triage_api.useful_total_mtok, 1100.0, 3.2, "reserved_1yr", 0.50, 150.0
    )
    tri_own_mo, tri_own_mtok, tri_own_u = _size_gpu_option(
        triage_wf, triage_api.useful_total_mtok, 1100.0, 3.2, "owned", 0.75, 150.0
    )
    tri_api_total = triage_api.total_monthly_usd + api_ops
    tri_srv_total = triage_srv.total_monthly_usd + srv_ops
    tri_opts = {
        "api": tri_api_total,
        "serverless_open": tri_srv_total,
        "reserved_1yr": tri_res_mo,
        "owned_capex": tri_own_mo,
    }
    tri_win = min(tri_opts, key=tri_opts.get)
    summaries.append(
        ScenarioSummary(
            workload="tax_notice_triage",
            useful_mtok_month=triage_api.useful_total_mtok,
            api_monthly_usd=tri_api_total,
            api_usd_per_mtok=tri_api_total / triage_api.useful_total_mtok,
            serverless_monthly_usd=tri_srv_total,
            serverless_usd_per_mtok=tri_srv_total / triage_api.useful_total_mtok,
            reserved_monthly_usd=tri_res_mo,
            reserved_usd_per_mtok=tri_res_mtok,
            reserved_utilisation=tri_res_u,
            owned_monthly_usd=tri_own_mo,
            owned_usd_per_mtok=tri_own_mtok,
            owned_utilisation=tri_own_u,
            recommended_mode=tri_win,
            rationale=(
                "Severe month-end x2.2 burst caps average GPU utilisation near 25%-30%; "
                "serverless open-weight (ADR-0001) avoids paying for idle GPUs during days 1-24."
            ),
        )
    )

    # --- Contract review ---
    # 6,000 calls x 44,500 tok = 267 Mtok/mo; EU residency blocks US shared serverless;
    # High error cost ($400/missed clause) dominates raw token savings!
    con_res_mo, con_res_mtok, con_res_u = _size_gpu_option(
        contract_wf, contract_api.useful_total_mtok, 650.0, 2.0, "reserved_1yr", 0.50, 300.0
    )
    con_own_mo, con_own_mtok, con_own_u = _size_gpu_option(
        contract_wf, contract_api.useful_total_mtok, 650.0, 2.0, "owned", 0.75, 300.0
    )
    con_api_total = contract_api.total_monthly_usd + api_ops
    con_opts = {
        "api": con_api_total,
        "reserved_1yr": con_res_mo,
        "owned_capex": con_own_mo,
    }
    con_win = min(con_opts, key=con_opts.get)
    summaries.append(
        ScenarioSummary(
            workload="contract_review",
            useful_mtok_month=contract_api.useful_total_mtok,
            api_monthly_usd=con_api_total,
            api_usd_per_mtok=con_api_total / contract_api.useful_total_mtok,
            serverless_monthly_usd=None,  # fails EU residency gate
            serverless_usd_per_mtok=None,
            reserved_monthly_usd=con_res_mo,
            reserved_usd_per_mtok=con_res_mtok,
            reserved_utilisation=con_res_u,
            owned_monthly_usd=con_own_mo,
            owned_usd_per_mtok=con_own_mtok,
            owned_utilisation=con_own_u,
            recommended_mode=con_win,
            rationale=(
                "At 267 Mtok/mo (16% GPU utilisation) plus a USD 400/missed-clause quality risk "
                "(0.5% delta = USD 12,000/mo), frontier API with EU residency stays decisively cheaper."
            ),
        )
    )

    return summaries


def saffron_overnight_batch_invoice(
    currency: CurrencyConfig = CurrencyConfig(),
) -> dict[str, float | str]:
    """Model invoice_extraction (1x = 2.424 Btok/mo) when overnight batching removes diurnal peaks.

    Demonstrates how scheduling flexibility raises utilisation from 33.3% (2 GPUs diurnal)
    to 66.6% (1 GPU batched) on a shared Saffron fleet (0.25 FTE allocated), slashing
    self-hosted cost per million tokens by more than half vs commercial vision API.
    """
    inv_wf = WorkloadProfile(
        name="invoice_extraction_batched",
        monthly_requests=1_200_000,
        mean_input_tokens=1800.0,
        cached_prefix_tokens=600.0,
        cache_hit_rate=0.70,
        mean_output_tokens=220.0,
        mean_reasoning_tokens=0.0,
        retry_rate=0.06,
        tokenizer_fertility_ratio=1.05,
    )
    inv_api = api_cost_breakdown(MID_API, inv_wf, currency)
    api_monthly = inv_api.total_monthly_usd + 0.05 * 2829.0

    # 1x H100 @ 1,600 tok/s -> 4,204.8 Mtok/mo raw capacity.
    # Executed tokens = 2,424 * 1.05 * (1 + 0.06 + 0.04) = 2,799.72 Mtok/mo -> U = 66.58%
    exec_mtok = inv_api.useful_total_mtok * inv_wf.tokenizer_fertility_ratio * 1.10
    cap_1gpu = (1600.0 * 730.0 * 3600.0) / 1_000_000.0
    u_batched = exec_mtok / cap_1gpu

    specs = baseline_h100_specs(sustained_tok_per_sec=1600.0, utilisation=u_batched)
    own_c, own_f, own_l, own_ov = specs["owned"]
    own_ov = replace(
        own_ov,
        retry_fraction=0.06,
        guardrail_fraction=0.0,
        eval_replay_fraction=0.04,
        failed_abandoned_fraction=0.0,
        finetune_amort_monthly_usd=200.0,
    )
    own_res = compute_honest_token_cost(own_c, own_f, own_l, own_ov, currency)

    res1_c, res1_f, res1_l, _ = specs["reserved_1yr"]
    res1_res = compute_honest_token_cost(res1_c, res1_f, res1_l, own_ov, currency)

    # Also compare commercial 24h Batch API (50% discount)
    mid_batch_tier = replace(MID_API, name="Mid-tier Batch API (50% off)", batch_discount_fraction=0.50)
    inv_batch_api = api_cost_breakdown(mid_batch_tier, inv_wf, currency)
    batch_api_monthly = inv_batch_api.total_monthly_usd + 0.05 * 2829.0

    return {
        "useful_mtok_month": inv_api.useful_total_mtok,
        "batched_gpu_count": 1,
        "batched_utilisation": u_batched,
        "commercial_sync_api_monthly_usd": api_monthly,
        "commercial_sync_api_usd_per_mtok": api_monthly / inv_api.useful_total_mtok,
        "commercial_batch_api_monthly_usd": batch_api_monthly,
        "commercial_batch_api_usd_per_mtok": batch_api_monthly / inv_api.useful_total_mtok,
        "owned_batched_monthly_usd": own_res.total_monthly_usd,
        "owned_batched_usd_per_mtok": own_res.total_monthly_usd / inv_api.useful_total_mtok,
        "reserved_1yr_batched_monthly_usd": res1_res.total_monthly_usd,
        "reserved_1yr_batched_usd_per_mtok": res1_res.total_monthly_usd / inv_api.useful_total_mtok,
        "savings_owned_vs_sync_api_pct": ((api_monthly - own_res.total_monthly_usd) / api_monthly) * 100.0,
        "savings_owned_vs_batch_api_pct": ((batch_api_monthly - own_res.total_monthly_usd) / batch_api_monthly) * 100.0,
    }


def nilgiri_cash_constrained_analysis(
    currency: CurrencyConfig = CurrencyConfig(),
) -> dict[str, float | str]:
    """Nilgiri Labs (6-person Coimbatore startup, USD 1,900/mo API spend, desk-side 128 GB box).

    Compares:
      - Current API spend (USD 1,900/mo, ~380 Mtok/mo blended coding & diff workloads)
      - Desk-side 128 GB unified-memory box (USD 4,800 CapEx, 36-month amortisation,
        0.18 kW peak / 0.04 kW idle at Rs 9/kWh = USD 0.10/kWh, 0.05 FTE maintenance,
        sustained 180 blended tok/s on Gemma 4 26B-A4B / Qwen3.6-35B-A3B)
      - Self-operated 1x cloud H100 (fails Ch 3 operating-capacity gate: 4 of 6 staff for on-call)
      - Hybrid routing (70% narrow coding subtasks on desk-side box + 30% hard tasks on frontier API)
    """
    useful_mtok_month = 380.0
    current_api_usd = 1900.0

    # Desk-side 128 GB box (CapEx $4,800, 36 mo, 12% startup cost of capital, 20% residual)
    desk_compute = ComputeSpec(
        name="Nilgiri Desk-side 128 GB Unified Box",
        mode="owned_capex",
        gpu_count=1,
        sustained_tok_per_sec_per_gpu=180.0,
        capex_per_gpu_usd=4800.0,
        depreciation_months=36,
        cost_of_capital_apr=0.12,
        residual_value_fraction=0.20,
        annual_warranty_fraction=0.04,
    )
    desk_facility = FacilitySpec(
        it_power_kw_per_gpu=0.18,
        idle_power_fraction=0.22,
        pue=1.15,  # office AC overhead
        electricity_usd_per_kwh=0.10,  # Rs 9/kWh Coimbatore commercial tariff
        colocation_rack_monthly_usd=0.0,
        network_egress_monthly_usd=0.0,
        storage_monthly_usd=10.0,
        software_licence_monthly_usd=0.0,
    )
    desk_labour = LabourAndOpsSpec(
        fte_count=0.05,  # ~2 hrs/week developer upkeep, no 24/7 on-call
        fte_monthly_loaded_usd=2200.0,
        on_call_allowance_monthly_usd=0.0,
    )
    # 70% of 380 Mtok = 266 Mtok/mo routed locally; with 1.08x overhead = 287.28 Mtok executed
    max_desk_mtok = (180.0 * 730.0 * 3600.0) / 1_000_000.0  # 473.04 Mtok/mo
    desk_u = (266.0 * 1.08) / max_desk_mtok
    desk_ov = OverheadSpec(
        utilisation=desk_u,
        retry_fraction=0.04,
        guardrail_fraction=0.0,
        eval_replay_fraction=0.02,
        failed_abandoned_fraction=0.02,
        finetune_amort_monthly_usd=0.0,
    )
    desk_res = compute_honest_token_cost(desk_compute, desk_facility, desk_labour, desk_ov, currency)

    # Hybrid total: desk-side box + 30% frontier API calls ($570/mo)
    residual_api_usd = current_api_usd * 0.30
    hybrid_monthly_usd = desk_res.total_monthly_usd + residual_api_usd
    monthly_cash_saving_usd = current_api_usd - hybrid_monthly_usd
    capex_payback_months = 4800.0 / monthly_cash_saving_usd

    # Counterfactual: 1x 1-Yr Reserved H100 with 1.0 FTE (fails operating-capacity gate)
    specs = baseline_h100_specs(sustained_tok_per_sec=800.0, utilisation=0.18)
    r_comp, r_fac, _, r_ov = specs["reserved_1yr"]
    cloud_h100_res = compute_honest_token_cost(
        r_comp,
        r_fac,
        LabourAndOpsSpec(fte_count=1.0, fte_monthly_loaded_usd=2200.0, on_call_allowance_monthly_usd=150.0),
        r_ov,
        currency,
    )

    return {
        "current_api_monthly_usd": current_api_usd,
        "current_api_usd_per_mtok": current_api_usd / useful_mtok_month,
        "deskside_utilisation": desk_u,
        "deskside_monthly_usd": desk_res.total_monthly_usd,
        "deskside_honest_usd_per_mtok": desk_res.honest_usd_per_mtok,
        "hybrid_monthly_usd": hybrid_monthly_usd,
        "hybrid_monthly_inr_lakh": currency.usd_to_inr_lakh(hybrid_monthly_usd),
        "hybrid_blended_usd_per_mtok": hybrid_monthly_usd / useful_mtok_month,
        "monthly_cash_saving_usd": monthly_cash_saving_usd,
        "capex_payback_months": capex_payback_months,
        "cloud_h100_monthly_usd": cloud_h100_res.total_monthly_usd,
        "cloud_h100_usd_per_mtok": cloud_h100_res.honest_usd_per_mtok,
        "verdict": (
            "Hybrid desk-side box + 30% API cuts monthly burn from USD 1,900 to "
            f"USD {hybrid_monthly_usd:.0f} (payback {capex_payback_months:.1f} months) "
            "without violating the 6-person operating-capacity gate."
        ),
    }


def aldermoor_compliance_floor(
    currency: CurrencyConfig = CurrencyConfig(),
) -> dict[str, float | str]:
    """Aldermoor Health Data GmbH (Leipzig EU air-gapped 8x H100-class node).

    Commercial APIs are barred by regulatory gates in the air-gapped segment, so FinOps
    establishes a compliance-driven cost floor per million tokens and per clinical record.
    Parameters align with case-ledger.md:
      - 8x H100-class node (2 replicas x 4 GPUs for gpt-oss-120b, 32,768-tok records)
      - German industrial electricity ~EUR 0.22/kWh -> USD 0.24/kWh, PUE 1.30
      - EU senior infrastructure + compliance FTEs: 1.5 FTE @ USD 9,500/FTE-mo
      - Nightly 2% batch-invariant replay audit (Ch 14: 3.23% of node time)
      - Two operating regimes: current pilot (22% U) vs full hospital onboarding (60% U)
    """
    node_compute = ComputeSpec(
        name="Aldermoor Air-Gapped 8x H100 Node",
        mode="owned_capex",
        gpu_count=8,
        sustained_tok_per_sec_per_gpu=650.0,  # 5,200 blended tok/s across 8-GPU node
        capex_per_gpu_usd=38_000.0,  # USD 304,000 air-gapped EU-delivered node
        depreciation_months=48,  # conservative 4-yr healthcare capital cycle
        cost_of_capital_apr=0.06,
        residual_value_fraction=0.10,
        annual_warranty_fraction=0.09,  # on-site next-business-day hardware SLA
    )
    node_facility = FacilitySpec(
        it_power_kw_per_gpu=1.35,  # 10.8 kW node
        idle_power_fraction=0.30,
        pue=1.30,
        electricity_usd_per_kwh=0.24,  # German data-centre power tariff
        colocation_rack_monthly_usd=1850.0,  # ISO-27001 / BSI-C5 EU cage
        network_egress_monthly_usd=0.0,  # air-gapped
        storage_monthly_usd=450.0,  # encrypted NVMe + immutable audit WORM
        software_licence_monthly_usd=600.0,  # HSM / signed-manifest tooling (OSI models only)
    )
    node_labour = LabourAndOpsSpec(
        fte_count=1.5,
        fte_monthly_loaded_usd=9500.0,  # Leipzig EU loaded senior engineer + change-board ops
        on_call_allowance_monthly_usd=900.0,
    )

    def _eval_at(u: float) -> TokenCostResult:
        ov = OverheadSpec(
            utilisation=u,
            retry_fraction=0.02,
            guardrail_fraction=0.03,
            eval_replay_fraction=0.0323,  # Ch 14 nightly batch-invariant audit replay
            failed_abandoned_fraction=0.01,
            finetune_amort_monthly_usd=400.0,  # internal calibration & validation cycles
            output_token_share=0.08,
            decode_to_prefill_cost_ratio=5.0,
        )
        return compute_honest_token_cost(node_compute, node_facility, node_labour, ov, currency)

    pilot = _eval_at(0.22)
    mature = _eval_at(0.60)
    tokens_per_record = 32_768.0 + 1_200.0  # 32k clinical record + 1.2k summary
    records_pilot = (pilot.useful_mtok_month * 1_000_000.0) / tokens_per_record
    records_mature = (mature.useful_mtok_month * 1_000_000.0) / tokens_per_record

    return {
        "pilot_utilisation": 0.22,
        "pilot_monthly_usd": pilot.total_monthly_usd,
        "pilot_honest_usd_per_mtok": pilot.honest_usd_per_mtok,
        "pilot_records_per_month": records_pilot,
        "pilot_usd_per_record": pilot.total_monthly_usd / records_pilot,
        "mature_utilisation": 0.60,
        "mature_monthly_usd": mature.total_monthly_usd,
        "mature_honest_usd_per_mtok": mature.honest_usd_per_mtok,
        "mature_records_per_month": records_mature,
        "mature_usd_per_record": mature.total_monthly_usd / records_mature,
        "labour_share_of_pilot_pct": (pilot.breakdown.labour_ops_usd / pilot.total_monthly_usd) * 100.0,
        "power_share_of_pilot_pct": (pilot.breakdown.power_cooling_total_usd / pilot.total_monthly_usd) * 100.0,
        "capex_share_of_pilot_pct": (pilot.breakdown.compute_monthly_usd / pilot.total_monthly_usd) * 100.0,
    }
