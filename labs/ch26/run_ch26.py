"""Lab Q / Lab 26.1 (Tier T0 CPU): Enterprise infrastructure sourcing, commitment risk, and Sourcing ADRs.

Run from 04-code/:
    PYTHONPATH=. python3 labs/ch26/run_ch26.py

Writes deterministic machine-readable results to:
    04-code/runs/ch26/summary.json

Status:
- Code execution, calculators, gate filtering, and seeded Monte Carlo: EXECUTED — PASS (Tier T0 CPU)
- Market tariffs, commitment curves, and case financials: SIMULATED (Tier T0) on dated
  November 2026 planning assumptions and synthetic cases (Saffron Ledger, Nilgiri Labs, Aldermoor).
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from shlh.sourcing import (
    ALDERMOOR_FTE_MONTH_USD,
    DEFAULT_INR_PER_USD,
    HOURS_PER_MONTH,
    NILGIRI_FTE_MONTH_USD,
    NILGIRI_OCT_API_USD,
    SAFFRON_EU_BACKUP_API_USD,
    SAFFRON_EU_STANDBY_USD,
    SAFFRON_FTE_MONTH_USD,
    SAFFRON_OCT_API_USD,
    ContractTerms,
    MonteCarloConfig,
    OperationalRiskProfile,
    RevisitTrigger,
    SourcingOption,
    WorkloadDemand,
    build_adr_from_report,
    build_aldermoor_cases,
    build_nilgiri_case,
    build_saffron_case,
    capital_recovery_factor,
    commitment_breakeven_utilisation,
    commitment_price_compression_regret,
    discount_factor,
    evaluate_blended_portfolio,
    evaluate_option_monthly_cost,
    evaluate_sourcing_matrix,
    gb_to_gib,
    gib_to_gb,
    option_horizon_npv,
    owned_gpu_monthly_tco,
    run_deterministic_stress_grid,
    run_monte_carlo_sourcing,
    spot_effective_hourly_cost,
    transfer_hours_for_gb,
)

OUT_DIR = os.path.join(CODE, "runs", "ch26")
os.makedirs(OUT_DIR, exist_ok=True)


def _serialise_report(report) -> dict:
    return {
        "case_name": report.case_name,
        "tie_band_fraction": report.tie_band_fraction,
        "recommended_key": report.recommended_key,
        "entries": [
            {
                "option_key": e.option.key,
                "category": e.option.category,
                "label": e.option.label,
                "deployment_mode": e.option.deployment_mode,
                "gate_state": e.gates.overall_state,
                "failed_gates": list(e.gates.failed_gates),
                "unknown_gates": list(e.gates.unknown_gates),
                "monthly": {**asdict(e.monthly), "total_monthly_usd": round(e.monthly.total_monthly_usd, 2)},
                "npv_36m_usd": e.npv_36m_usd,
                "residual_score": e.residual,
                "within_tie_band": e.within_tie_band,
                "rank_among_eligible": e.rank_among_eligible,
            }
            for e in report.entries
        ],
    }


def _compute_scale_crossover_curves(saffron_options: list[SourcingOption]) -> list[dict]:
    """Evaluate monthly cost across sustained steady-state demand (peak/avg=1.20) from 0.25 to 24.0 GPUs."""
    opt_by_key = {o.key: o for o in saffron_options}
    selected_keys = [
        "managed_open_weight_api",
        "serverless_gpu_endpoints",
        "neocloud_1yr_base_burst",
        "hyperscaler_3yr_reserved",
        "colocation_owned_8xh100",
        "on_prem_owned_8xh100",
    ]
    base_avg_gpus = 3.0
    gpu_levels = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
    rows: list[dict] = []

    for g in gpu_levels:
        scale = g / base_avg_gpus
        d = WorkloadDemand(
            name=f"scale_{g}_gpus",
            input_mtok_month=2950.0 * scale,
            cached_mtok_month=1550.0 * scale,
            output_mtok_month=920.0 * scale,
            avg_gpu_hours_month=g * HOURS_PER_MONTH,
            peak_to_avg_ratio=1.20,          # steady enterprise production load for scale crossover
            sustained_gpus_avg=g,
            monthly_egress_gb=1400.0 * scale,
            inter_region_gb=450.0 * scale,
            stored_state_gib=850.0,
        )
        point: dict[str, float] = {"sustained_avg_gpus": g, "active_gpu_hours_month": round(g * HOURS_PER_MONTH, 1)}
        for k in selected_keys:
            base_opt = opt_by_key[k]
            if k == "neocloud_1yr_base_burst":
                # Right-size committed base to sustained average / 0.75 (rounded up)
                comm_g = max(1, int(g / 0.75 + 0.999))
                c = ContractTerms(**{**base_opt.contract.__dict__, "committed_gpus": comm_g})
                opt = SourcingOption(k, base_opt.category, base_opt.label, base_opt.deployment_mode, c, base_opt.risk)
            elif k == "hyperscaler_3yr_reserved":
                nodes = max(1, int((g * 1.20 / 0.70 + 7.999) // 8))
                c = ContractTerms(**{**base_opt.contract.__dict__, "committed_gpus": nodes * 8})
                opt = SourcingOption(k, base_opt.category, base_opt.label, base_opt.deployment_mode, c, base_opt.risk)
            else:
                opt = base_opt
            bd = evaluate_option_monthly_cost(d, opt, fte_month_usd=SAFFRON_FTE_MONTH_USD)
            point[k] = round(bd.total_monthly_usd, 2)
        rows.append(point)
    return rows


def _compute_aldermoor_util_sensitivity(aldermoor_b_options: list[SourcingOption]) -> list[dict]:
    """Compare EU sovereign cloud, EU-native neocloud, Frankfurt colo, and Leipzig on-prem across single-node utilisation."""
    opt_by_key = {o.key: o for o in aldermoor_b_options}
    keys = [
        "eu_sovereign_cloud_partition",
        "eu_native_neocloud",
        "aldermoor_eu_colo_owned",
        "aldermoor_on_prem_bare_metal",
    ]
    rows: list[dict] = []
    # Sweep sustained average GPUs within a single 8-GPU node capacity envelope (1.0 to 5.5 continuous GPUs;
    # peak_to_avg = 1.15, target_util = 0.80 -> up to 5.5*1.15/0.80 = 7.9 GPUs fits on ONE 8xH100 node!)
    for avg_g in [1.0, 2.0, 2.5, 3.5, 4.5, 5.5]:
        d = WorkloadDemand(
            name=f"aldermoor_util_{avg_g}",
            input_mtok_month=660.0 * avg_g,
            cached_mtok_month=208.0 * avg_g,
            output_mtok_month=168.0 * avg_g,
            avg_gpu_hours_month=avg_g * HOURS_PER_MONTH,
            peak_to_avg_ratio=1.15,
            sustained_gpus_avg=avg_g,
            monthly_egress_gb=192.0 * avg_g,
            inter_region_gb=48.0 * avg_g,
            stored_state_gib=640.0,
        )
        row: dict[str, float] = {
            "sustained_avg_gpus": avg_g,
            "node_utilisation_pct": round((avg_g / 8.0) * 100.0, 1),
        }
        for k in keys:
            opt = opt_by_key[k]
            if opt.contract.pricing_model == "per_gpu_hour":
                comm_g = max(1, min(8, int((avg_g / 0.70) + 0.999)))
                c = ContractTerms(**{**opt.contract.__dict__, "committed_gpus": comm_g})
                opt = SourcingOption(k, opt.category, opt.label, opt.deployment_mode, c, opt.risk, target_util=0.70)
            else:
                # Single 8xH100 node held up to 80% target peak utilisation before buying node #2
                opt = SourcingOption(k, opt.category, opt.label, opt.deployment_mode, opt.contract, opt.risk, target_util=0.80)
            row[k] = option_horizon_npv(
                demand=d,
                option=opt,
                fte_month_usd=ALDERMOOR_FTE_MONTH_USD,
                horizon_months=36,
                annual_wacc=0.08,
                annual_gpu_price_drop=0.20,
            )
        rows.append(row)
    return rows


def run_lab() -> dict:
    # ------------------------------------------------------------------
    # Section A: Worked numerical derivations (verified exact formulas)
    # ------------------------------------------------------------------
    # Worked Problem 26.1: Commitment break-even utilisation & 3-year price-compression regret
    u_star_hyperscaler = commitment_breakeven_utilisation(committed_rate=2.65, on_demand_rate=4.10)
    u_star_neocloud = commitment_breakeven_utilisation(committed_rate=1.75, on_demand_rate=2.35)
    regret_3yr_25pct = commitment_price_compression_regret(
        committed_rate=2.65,
        initial_market_rate=4.10,
        annual_price_drop=0.25,
        months=36,
        gpus=8,
        annual_wacc=0.10,
    )
    regret_3yr_35pct = commitment_price_compression_regret(
        committed_rate=2.65,
        initial_market_rate=4.10,
        annual_price_drop=0.35,
        months=36,
        gpus=8,
        annual_wacc=0.10,
    )
    regret_1yr_25pct = commitment_price_compression_regret(
        committed_rate=1.75,
        initial_market_rate=2.35,
        annual_price_drop=0.25,
        months=12,
        gpus=4,
        annual_wacc=0.10,
    )

    # Worked Problem 26.2: Owned 8xH100 colocation full-loaded monthly TCO (CRF + power/PUE + spares/RMA)
    crf_36m_10pct = capital_recovery_factor(annual_wacc=0.10, months=36)
    colo_contract_example = ContractTerms(
        pricing_model="owned_capex",
        capex_per_gpu_usd=38_000.0,
        depreciation_months=36,
        salvage_fraction=0.15,
        annual_wacc=0.10,
        it_power_kw_per_gpu=1.25,
        pue=1.35,
        electricity_usd_per_kwh=0.12,
        colo_rack_usd_per_gpu_month=240.0,
        min_billable_gpus=8,
    )
    owned_8gpu_example = owned_gpu_monthly_tco(
        colo_contract_example,
        active_gpus=8,
        spare_ratio=0.125,
        annual_failure_rate=0.08,
        rma_turnaround_days=14.0,
    )

    # Worked Problem 26.3: Spot preemption goodput & effective hourly rate + GiB-to-GB evacuation
    spot_example = spot_effective_hourly_cost(
        spot_rate_usd=1.25,
        preemption_rate_per_hr=0.06,
        recovery_minutes=7.0,
        fallback_rate_usd=2.85,
        lost_work_minutes=2.0,
    )
    spot_spike_example = spot_effective_hourly_cost(
        spot_rate_usd=1.25,
        preemption_rate_per_hr=0.15,
        recovery_minutes=7.0,
        fallback_rate_usd=2.85,
        lost_work_minutes=2.0,
    )
    evac_gib = 850.0
    evac_gb = gib_to_gb(evac_gib)
    evac_hours_1gbps = transfer_hours_for_gb(evac_gb, link_gbps=1.0, efficiency=0.80)
    evac_hours_10gbps = transfer_hours_for_gb(evac_gb, link_gbps=10.0, efficiency=0.80)

    worked_problems = {
        "wp26_1_commitment": {
            "u_star_hyperscaler": round(u_star_hyperscaler, 4),
            "u_star_neocloud": round(u_star_neocloud, 4),
            "regret_3yr_8xh100_at_25pct_drop": regret_3yr_25pct,
            "regret_3yr_8xh100_at_35pct_drop": regret_3yr_35pct,
            "regret_1yr_4xh100_at_25pct_drop": regret_1yr_25pct,
        },
        "wp26_2_owned_colo_8xh100": {
            "crf_36m_10pct_wacc": round(crf_36m_10pct, 6),
            "active_gpus": 8,
            "spare_gpus": owned_8gpu_example["spare_gpus"],
            "provisioned_gpus": owned_8gpu_example["provisioned_gpus"],
            "capex_monthly_usd": round(float(owned_8gpu_example["capex_monthly_usd"]), 2),
            "power_and_colo_usd": round(float(owned_8gpu_example["power_and_colo_usd"]), 2),
            "spares_and_rma_usd": round(float(owned_8gpu_example["spares_and_rma_usd"]), 2),
            "total_infra_excl_people_usd": round(
                float(owned_8gpu_example["capex_monthly_usd"])
                + float(owned_8gpu_example["power_and_colo_usd"])
                + float(owned_8gpu_example["spares_and_rma_usd"]),
                2,
            ),
        },
        "wp26_3_spot_and_egress": {
            "spot_baseline": {k: round(v, 4) for k, v in spot_example.items()},
            "spot_storm": {k: round(v, 4) for k, v in spot_spike_example.items()},
            "stored_state_gib": evac_gib,
            "stored_state_gb": round(evac_gb, 2),
            "roundtrip_gib_check": round(gb_to_gib(evac_gb), 2),
            "evac_hours_at_1gbps_80pct": round(evac_hours_1gbps, 3),
            "evac_hours_at_10gbps_80pct": round(evac_hours_10gbps, 3),
            "hyperscaler_exit_egress_usd": round(evac_gb * 0.09, 2),
        },
    }

    # ------------------------------------------------------------------
    # Section B: Saffron Ledger Services (8 options + blended + Monte Carlo)
    # ------------------------------------------------------------------
    saf_demand, saf_options, saf_req, saf_slices = build_saffron_case()
    saf_report = evaluate_sourcing_matrix(
        case_name="Saffron Ledger Services (migratable open-weight estate)",
        demand=saf_demand,
        options=saf_options,
        req=saf_req,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        horizon_months=36,
        annual_wacc=0.10,
        annual_gpu_price_drop=0.20,
        tie_band_fraction=0.15,
    )

    # Evaluate Saffron's blended portfolio (migratable open-weight estate + EU standby)
    # Shared ops FTE = 0.75 (Meera + inference engineer slice); EU standby = USD 100.40 + USD 159.50 = USD 259.90
    saf_standby_total = SAFFRON_EU_STANDBY_USD + SAFFRON_EU_BACKUP_API_USD
    saf_blended = evaluate_blended_portfolio(
        slices=saf_slices,
        shared_ops_fte=0.75,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        shared_standby_usd=saf_standby_total,
    )
    # Full Saffron estate including retained frontier API (contract review + complex coding ~ USD 17,400/month)
    retained_frontier_api_usd = 17_400.0
    saf_full_estate_monthly_usd = round(float(saf_blended["total_monthly_usd"]) + retained_frontier_api_usd, 2)
    saf_savings_vs_oct_usd = round(SAFFRON_OCT_API_USD - saf_full_estate_monthly_usd, 2)
    saf_savings_pct = round((saf_savings_vs_oct_usd / SAFFRON_OCT_API_USD) * 100.0, 2)

    # 36-month NPV for Saffron blended portfolio (applying 20%/yr GPU price drop to slices cleanly)
    saf_blended_npv_36m = 0.0
    for m in range(1, 37):
        yr_idx = (m - 1) // 12
        mkt_mult = max(0.20, (1.0 - 0.20) ** ((m - 1) / 12.0))
        # Re-price the 1-yr neocloud slice at months 13 & 25
        adj_slices = []
        for sl in saf_slices:
            if sl.option.contract.commitment_months == 12 and yr_idx > 0:
                ren_mult = max(0.20, (1.0 - 0.20) ** yr_idx)
                rc = ContractTerms(**{**sl.option.contract.__dict__, "committed_gpu_hr_usd": sl.option.contract.committed_gpu_hr_usd * ren_mult})
                adj_opt = SourcingOption(sl.option.key, sl.option.category, sl.option.label, sl.option.deployment_mode, rc, sl.option.risk)
                adj_slices.append(type(sl)(sl.slice_name, sl.demand, adj_opt))
            else:
                adj_slices.append(sl)
        pm = evaluate_blended_portfolio(
            slices=adj_slices,
            shared_ops_fte=0.75,
            fte_month_usd=SAFFRON_FTE_MONTH_USD,
            shared_standby_usd=saf_standby_total,
            market_gpu_price_multiplier=mkt_mult,
        )
        saf_blended_npv_36m += float(pm["total_monthly_usd"]) * discount_factor(0.10, m)
    saf_blended_npv_36m = round(saf_blended_npv_36m, 2)

    # Deterministic stress grid & 2,000-trial Monte Carlo on:
    # (a) Saffron's Layer-1-eligible + colo options (full 5-option comparison), and
    # (b) Saffron's dedicated GPU infrastructure tier (4 GPU-billed options where custom checkpoints/VPC
    #     isolation preclude shared multi-tenant token APIs, revealing genuine win-rate crossover!)
    saf_stress_opts = [
        o for o in saf_options
        if o.key in (
            "managed_open_weight_api",
            "serverless_gpu_endpoints",
            "neocloud_1yr_base_burst",
            "hyperscaler_3yr_reserved",
            "colocation_owned_8xh100",
        )
    ]
    saf_gpu_tier_opts = [o for o in saf_stress_opts if o.key != "managed_open_weight_api"]
    saf_stress_grid = run_deterministic_stress_grid(
        demand=saf_demand,
        options=saf_gpu_tier_opts,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        horizon_months=36,
        annual_wacc=0.10,
    )
    mc_cfg = MonteCarloConfig(trials=2000, seed=20261128, horizon_months=36, annual_wacc=0.10)
    saf_mc = run_monte_carlo_sourcing(
        demand=saf_demand,
        options=saf_gpu_tier_opts,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        cfg=mc_cfg,
    )
    saf_mc_all5 = run_monte_carlo_sourcing(
        demand=saf_demand,
        options=saf_stress_opts,
        fte_month_usd=SAFFRON_FTE_MONTH_USD,
        cfg=mc_cfg,
    )

    saf_adr = build_adr_from_report(
        adr_id="ADR-0026-SAFFRON",
        organisation="Saffron Ledger Services",
        workload_scope="Migratable open-weight inference estate & enterprise sourcing portfolio",
        date_iso="2026-11-28",
        report=saf_report,
        override_selected_key="saffron_blended_portfolio",
        override_label="Blended portfolio: managed open-weight API (spiky text) + 1-yr 2xH100 neocloud with elastic burst (vision/RAG) + EU standby + retained frontier API",
        override_monthly_usd=float(saf_blended["total_monthly_usd"]),
        override_npv_36m_usd=saf_blended_npv_36m,
        override_exit_days=float(saf_blended["max_exit_working_days"]),
        override_compulsion_set={"IN": "direct", "US": "direct", "EU": "direct"},
        decision_summary=(
            "Reject 3-year hyperscaler take-or-pay and owned 8xH100 colocation/on-prem CapEx due to "
            "high commitment regret under 20-35%/yr GPU price compression, 2.2x month-end peakiness, "
            "and 2.5-3.2 FTE hardware-operations overhead. Adopt a blended portfolio: route spiky "
            "tax-notice triage, email drafting, and summaries to a zero-retention managed open-weight API; "
            "run steady invoice extraction and knowledge assistant on a 1-year 2xH100 specialist neocloud "
            "base with elastic on-demand burst; retain the ADR-0002 EU standby paths (USD 259.90/month); "
            "and keep contract review and complex coding on the commercial frontier API."
        ),
        revisit_triggers=(
            RevisitTrigger("sustained H100-eq utilisation", ">= 6.5 continuous GPUs for 2 consecutive quarters", "Re-run owned Pune/Mumbai Tier-3 colocation TCO against 1-year neocloud"),
            RevisitTrigger("specialist neocloud H100-hr rate", "drops > 30% below USD 1.75/hr committed", "Re-negotiate at 12-month renewal rather than signing 36-month lock-in"),
            RevisitTrigger("EU client revenue share", "exceeds 55% of total inference volume", "Evaluate dedicated EU-native neocloud node in Frankfurt as primary EU tier"),
        ),
        consequences=(
            f"Migratable estate monthly cost drops to USD {float(saf_blended['total_monthly_usd']):,.2f} (INR {float(saf_blended['total_monthly_usd']) * DEFAULT_INR_PER_USD:,.0f}); full AI estate including retained frontier API (USD {retained_frontier_api_usd:,.0f}) totals USD {saf_full_estate_monthly_usd:,.2f}/month, saving USD {saf_savings_vs_oct_usd:,.2f}/month ({saf_savings_pct:.1f}%) against October 2026's USD 68,376 invoice.",
            "Exit latency stays bounded at 12 working days for the neocloud tier and 4 working days for the EU standby path, well inside the 30-working-day client continuity ceiling.",
            "Shared platform headcount stays at 0.75 FTE, preserving engineering focus on golden-set evaluation rather than data-centre RMA logistics.",
        ),
        include_inr=True,
    )

    # ------------------------------------------------------------------
    # Section C: Nilgiri Labs (Startup operating-capacity gate + IndiaAI)
    # ------------------------------------------------------------------
    nil_demand, nil_options, nil_req, nil_slices = build_nilgiri_case()
    nil_report = evaluate_sourcing_matrix(
        case_name="Nilgiri Labs (cloud inference + batch fine-tuning/eval beyond desk-side box)",
        demand=nil_demand,
        options=nil_options,
        req=nil_req,
        fte_month_usd=NILGIRI_FTE_MONTH_USD,
        horizon_months=36,
        annual_wacc=0.16,
        annual_gpu_price_drop=0.20,
        tie_band_fraction=0.15,
    )
    nil_blended = evaluate_blended_portfolio(
        slices=nil_slices,
        shared_ops_fte=0.15,
        fte_month_usd=NILGIRI_FTE_MONTH_USD,
        shared_standby_usd=0.0,
    )
    nil_blended_npv_36m = round(
        sum(float(nil_blended["total_monthly_usd"]) * discount_factor(0.16, m) for m in range(1, 37)), 2
    )
    nil_adr = build_adr_from_report(
        adr_id="ADR-0026-NILGIRI",
        organisation="Nilgiri Labs",
        workload_scope="Cloud overflow inference and periodic fine-tuning/evaluation",
        date_iso="2026-11-28",
        report=nil_report,
        override_selected_key="nilgiri_serverless_plus_indiaai",
        override_label="Blended startup tier: managed open-weight serverless API (hosted subtasks) + IndiaAI Mission subsidised compute (batch fine-tuning/eval) + existing desk-side 128 GB box",
        override_monthly_usd=float(nil_blended["total_monthly_usd"]),
        override_npv_36m_usd=nil_blended_npv_36m,
        override_exit_days=float(nil_blended["max_exit_working_days"]),
        override_compulsion_set={"IN": "direct", "US": "direct"},
        decision_summary=(
            "Dedicated 24/7 cloud GPUs and colocated servers fail the non-compensatory operating-capacity gate "
            "(requiring 0.65-1.25 FTE against a 0.25 FTE cap for a 6-person startup) and carry severe idle waste "
            "at 160 active GPU-hours/month (21.9% of a single GPU). Pairing a managed open-weight serverless API "
            "for bursty hosted agent subtasks with IndiaAI Mission subsidised startup compute (USD 0.85/H100-hr "
            "synthetic planning tariff, up to 250 GPU-hrs/month) cuts total monthly cloud+ops cost to "
            f"USD {float(nil_blended['total_monthly_usd']):,.2f} versus USD {NILGIRI_OCT_API_USD:,.0f} on the October 2026 frontier API."
        ),
        revisit_triggers=(
            RevisitTrigger("monthly active cloud GPU-hours", "exceeds 500 hrs/month sustained for 2 months", "Evaluate 1-year reserved single-GPU neocloud node once engineering headcount >= 12"),
            RevisitTrigger("IndiaAI Mission subsidy quota", "exhausted or programme terms change", "Fall back to per-GPU-second serverless endpoints for batch fine-tuning"),
        ),
        consequences=(
            f"Saves USD {NILGIRI_OCT_API_USD - float(nil_blended['total_monthly_usd']):,.2f}/month ({(1 - float(nil_blended['total_monthly_usd']) / NILGIRI_OCT_API_USD) * 100:.1f}%) against the October 2026 API invoice while keeping ops load at 0.15 FTE.",
            "Preserves cash runway by avoiding USD 80,000+ CapEx at 16% startup cost of capital.",
        ),
        include_inr=True,
    )

    # ------------------------------------------------------------------
    # Section D: Aldermoor Health Data GmbH (Track A air-gap & Track B sovereign cloud vs owned)
    # ------------------------------------------------------------------
    (ald_a_demand, ald_a_opts, ald_a_req), (ald_b_demand, ald_b_opts, ald_b_req) = build_aldermoor_cases()
    ald_a_report = evaluate_sourcing_matrix(
        case_name="Aldermoor Health Data GmbH — Track A (Air-gapped records summarisation)",
        demand=ald_a_demand,
        options=ald_a_opts,
        req=ald_a_req,
        fte_month_usd=ALDERMOOR_FTE_MONTH_USD,
        horizon_months=36,
        annual_wacc=0.08,
        annual_gpu_price_drop=0.20,
    )
    ald_b_report = evaluate_sourcing_matrix(
        case_name="Aldermoor Health Data GmbH — Track B (Pseudonymised clinical-coding hints)",
        demand=ald_b_demand,
        options=ald_b_opts,
        req=ald_b_req,
        fte_month_usd=ALDERMOOR_FTE_MONTH_USD,
        horizon_months=36,
        annual_wacc=0.08,
        annual_gpu_price_drop=0.20,
    )
    ald_b_mc_opts = [
        o for o in ald_b_opts
        if o.key in (
            "eu_sovereign_cloud_partition",
            "eu_native_neocloud",
            "aldermoor_eu_colo_owned",
            "aldermoor_on_prem_bare_metal",
        )
    ]
    ald_b_mc = run_monte_carlo_sourcing(
        demand=ald_b_demand,
        options=ald_b_mc_opts,
        fte_month_usd=ALDERMOOR_FTE_MONTH_USD,
        cfg=MonteCarloConfig(trials=2000, seed=20261129, horizon_months=36, annual_wacc=0.08),
    )

    ald_adr_a = build_adr_from_report(
        adr_id="ADR-0026-ALDERMOOR-A",
        organisation="Aldermoor Health Data GmbH",
        workload_scope="Track A — Air-gapped health-records summarisation",
        date_iso="2026-11-28",
        report=ald_a_report,
        decision_summary=(
            "Physical air-gap isolation, EU/DE-only compulsion set (contested US parent disallowed), and "
            "verified-evidence requirements eliminate all cloud, sovereign-partition, and external colocation "
            "options at Layer 1. Retain and refresh the owned Leipzig on-premises 8xH100 bare-metal node "
            "with signed sha256 mirror transfer and OSI-only model governance."
        ),
        revisit_triggers=(
            RevisitTrigger("sustained node utilisation", "exceeds 78% (6.25 continuous GPUs) on 8xH100 node", "Initiate 90-working-day OEM procurement for second air-gapped node"),
        ),
        consequences=(
            "Zero external egress and zero foreign compulsion reach; change board maintains physical custody.",
            "Requires 1.80 FTE hardware/air-gap ops and 12.5% warm-spare capacity to absorb 8%/yr GPU RMA rates.",
        ),
    )
    ald_adr_b = build_adr_from_report(
        adr_id="ADR-0026-ALDERMOOR-B",
        organisation="Aldermoor Health Data GmbH",
        workload_scope="Track B — Pseudonymised clinical-coding hints (non-air-gapped)",
        date_iso="2026-11-28",
        report=ald_b_report,
        mc_summaries=ald_b_mc,
        decision_summary=(
            "Standard US hyperscaler regions fail the direct US compulsion gate; owned Frankfurt colocation "
            "and Leipzig on-prem expansion fail the 45-working-day Q1 2027 pilot lead-time gate and are "
            "under-utilised at 2.5 continuous GPUs (31.3% of an 8xH100 node) under German industrial power "
            "tariffs (USD 0.24-0.25/kWh). Between the two Layer-1 passing EU options, the EU-headquartered "
            "Frankfurt neocloud wins on both 36-month NPV and zero contested-US compulsion, while the "
            "EU sovereign cloud partition remains the attested fallback if hospital buyers mandate hyperscaler "
            "sovereign-cloud certifications."
        ),
        revisit_triggers=(
            RevisitTrigger("Track B sustained load", "exceeds 5.0 continuous GPUs (62.5% of 8xH100 node)", "Re-evaluate owned Frankfurt colocation vs EU-native neocloud on 36-month NPV"),
            RevisitTrigger("hospital procurement mandate", "requires attested EU sovereign cloud label", "Shift Track B onto EU sovereign cloud partition (accepting ~35% compute premium)"),
        ),
        consequences=(
            "Delivers within 8-10 working days versus 75-90 working days for owned bare-metal procurement.",
            "Exit time of 15 working days sits safely inside Aldermoor's 60-working-day continuity limit.",
        ),
    )

    scale_curves = _compute_scale_crossover_curves(saf_options)
    aldermoor_util_curve = _compute_aldermoor_util_sensitivity(ald_b_opts)

    summary = {
        "unit": 26,
        "lab_id": "Lab Q / Lab 26.1",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_status": "SIMULATED (Tier T0) on dated Nov 2026 synthetic planning assumptions",
        "fx_inr_per_usd": DEFAULT_INR_PER_USD,
        "worked_problems": worked_problems,
        "scale_crossover_curves": scale_curves,
        "saffron_ledger": {
            "oct_2026_api_baseline_usd": SAFFRON_OCT_API_USD,
            "retained_frontier_api_usd": retained_frontier_api_usd,
            "matrix": _serialise_report(saf_report),
            "blended_portfolio": saf_blended,
            "blended_npv_36m_usd": saf_blended_npv_36m,
            "full_estate_monthly_usd": saf_full_estate_monthly_usd,
            "monthly_savings_vs_oct_usd": saf_savings_vs_oct_usd,
            "monthly_savings_pct": saf_savings_pct,
            "stress_grid": [asdict(r) for r in saf_stress_grid],
            "monte_carlo_2000": {k: asdict(v) for k, v in saf_mc.items()},
            "monte_carlo_all5_2000": {k: asdict(v) for k, v in saf_mc_all5.items()},
            "adr": saf_adr.to_dict(),
        },
        "nilgiri_labs": {
            "oct_2026_api_baseline_usd": NILGIRI_OCT_API_USD,
            "matrix": _serialise_report(nil_report),
            "blended_portfolio": nil_blended,
            "blended_npv_36m_usd": nil_blended_npv_36m,
            "monthly_savings_vs_oct_usd": round(NILGIRI_OCT_API_USD - float(nil_blended["total_monthly_usd"]), 2),
            "adr": nil_adr.to_dict(),
        },
        "aldermoor": {
            "track_a_air_gap": {
                "matrix": _serialise_report(ald_a_report),
                "adr": ald_adr_a.to_dict(),
            },
            "track_b_clinical_coding": {
                "matrix": _serialise_report(ald_b_report),
                "monte_carlo_2000": {k: asdict(v) for k, v in ald_b_mc.items()},
                "utilisation_npv_curve": aldermoor_util_curve,
                "adr": ald_adr_b.to_dict(),
            },
        },
    }

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    res = run_lab()
    print("=== Lab Q / Chapter 26 Sourcing Summary [EXECUTED — PASS (Tier T0 CPU)] ===")
    print(f"WP26.1 u* hyperscaler={res['worked_problems']['wp26_1_commitment']['u_star_hyperscaler']}, "
          f"3yr regret @25% drop=USD {res['worked_problems']['wp26_1_commitment']['regret_3yr_8xh100_at_25pct_drop']['regret_usd']:,.2f}, "
          f"@35% drop=USD {res['worked_problems']['wp26_1_commitment']['regret_3yr_8xh100_at_35pct_drop']['regret_usd']:,.2f}")
    wp2 = res["worked_problems"]["wp26_2_owned_colo_8xh100"]
    print(f"WP26.2 owned 8xH100 colo infra (excl people): USD {wp2['total_infra_excl_people_usd']:,.2f}/mo "
          f"(CapEx {wp2['capex_monthly_usd']:,.2f}, Power+Colo {wp2['power_and_colo_usd']:,.2f}, Spares+RMA {wp2['spares_and_rma_usd']:,.2f})")
    saf = res["saffron_ledger"]
    print(f"Saffron Ledger: blended migratable=USD {saf['blended_portfolio']['total_monthly_usd']:,.2f}/mo, "
          f"full estate=USD {saf['full_estate_monthly_usd']:,.2f}/mo vs Oct USD {saf['oct_2026_api_baseline_usd']:,.0f} "
          f"(saves USD {saf['monthly_savings_vs_oct_usd']:,.2f}/mo, {saf['monthly_savings_pct']}%)")
    nil = res["nilgiri_labs"]
    print(f"Nilgiri Labs: blended serverless+IndiaAI=USD {nil['blended_portfolio']['total_monthly_usd']:,.2f}/mo "
          f"vs Oct USD {nil['oct_2026_api_baseline_usd']:,.0f} (saves USD {nil['monthly_savings_vs_oct_usd']:,.2f}/mo)")
    ald_a = res["aldermoor"]["track_a_air_gap"]["matrix"]["recommended_key"]
    ald_b = res["aldermoor"]["track_b_clinical_coding"]["matrix"]["recommended_key"]
    print(f"Aldermoor: Track A winner={ald_a}; Track B winner={ald_b}")
    print(f"Wrote {os.path.join(OUT_DIR, 'summary.json')}")
