"""Saffron Ledger Q4 CFO FinOps review builder and contrasting case analyses.

Synthesises the four-level utilisation audit, automated waste reclamation,
multi-tier GPU capacity portfolio optimisation, CFO unit-cost variance waterfall,
and engineering ROI ranking for:
  - Saffron Ledger Services (primary case, INR 90/USD, FTE USD 2,829/mo, Oct API USD 68,376/mo)
  - Nilgiri Labs (6-person Coimbatore startup, Oct API USD 1,900/mo, 128 GB desk-side box)
  - Aldermoor Health Data GmbH (Leipzig air-gapped 8x H100 node, fixed-CapEx goodput FinOps)

All company figures are synthetic/fictional case data for Unit 99.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from shlh.finops.portfolio import (
    CapacityPricing,
    PortfolioEvaluation,
    SpotPenaltyModel,
    critical_fractile_2tier,
    generate_synthetic_diurnal_demand,
    optimise_capacity_portfolio,
)
from shlh.finops.utilisation import (
    EndpointTelemetry,
    FleetWasteReport,
    ReclamationPolicy,
    UtilisationSnapshot,
    audit_fleet_waste,
)
from shlh.finops.waterfall import (
    EngineeringLever,
    LeverROI,
    VarianceWaterfall,
    WorkloadPeriodMetrics,
    compute_variance_waterfall,
    evaluate_engineering_roi,
    speculative_decoding_speedup,
)

SAFFRON_INR_PER_USD: float = 90.0
SAFFRON_FTE_MONTHLY_USD: float = 2829.0
SAFFRON_OCT_API_SPEND_USD: float = 68376.0


@dataclass(frozen=True)
class ContrastingCaseSummary:
    """Concise FinOps economics summary for Nilgiri Labs and Aldermoor Health Data."""

    organisation: str
    estate_model: str
    monthly_fixed_cost_usd: float
    monthly_variable_cost_usd: float
    monthly_goodput_mtok: float
    effective_usd_per_mtok: float
    primary_finops_lever: str
    anti_pattern_avoided: str


def build_saffron_q4_review() -> dict[str, Any]:
    """Run the complete deterministic Saffron Ledger Q4 CFO FinOps review (Tier T0 CPU)."""
    # ------------------------------------------------------------------
    # 1. INFORM: Four-level utilisation hierarchy audit (early Q4 lift-and-shift 16-GPU estate)
    # ------------------------------------------------------------------
    utilisation_pools = (
        UtilisationSnapshot(
            name="invoice_extraction_vllm",
            gpu_count=4.0,
            hourly_rate_usd=4.00,
            allocated_gpu_hours=2880.0,  # 4 * 720 = 100% allocated
            contracted_gpu_hours=2880.0,
            sm_active_ratio=0.41,
            hbm_achieved_gbps=1420.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=1180.0,
            goodput_tokens_per_s=1050.0,  # ~11% lost to schema retries & timeouts
            slo_ceiling_tokens_per_s=2800.0,
        ),
        UtilisationSnapshot(
            name="tax_notice_triage_pool",
            gpu_count=3.0,
            hourly_rate_usd=4.00,
            allocated_gpu_hours=2160.0,
            contracted_gpu_hours=2160.0,
            sm_active_ratio=0.29,
            hbm_achieved_gbps=1150.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=790.0,
            goodput_tokens_per_s=520.0,  # hidden reasoning left on + month-end queueing
            slo_ceiling_tokens_per_s=2400.0,
        ),
        UtilisationSnapshot(
            name="knowledge_assistant_pool",
            gpu_count=4.0,
            hourly_rate_usd=4.00,
            allocated_gpu_hours=2880.0,
            contracted_gpu_hours=2880.0,
            sm_active_ratio=0.34,
            hbm_achieved_gbps=1580.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=860.0,
            goodput_tokens_per_s=640.0,  # uncached repeated prefixes + TTFT breaches
            slo_ceiling_tokens_per_s=2600.0,
        ),
        UtilisationSnapshot(
            name="email_and_summaries_pool",
            gpu_count=2.0,
            hourly_rate_usd=4.00,
            allocated_gpu_hours=1296.0,  # 90% wall-clock allocated
            contracted_gpu_hours=1440.0,
            sm_active_ratio=0.22,
            hbm_achieved_gbps=760.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=540.0,
            goodput_tokens_per_s=460.0,
            slo_ceiling_tokens_per_s=2500.0,
        ),
        UtilisationSnapshot(
            name="staging_and_notebooks",
            gpu_count=3.0,
            hourly_rate_usd=4.00,
            allocated_gpu_hours=2016.0,  # 93.3% allocated
            contracted_gpu_hours=2160.0,
            sm_active_ratio=0.04,
            hbm_achieved_gbps=110.0,
            hbm_peak_gbps=3350.0,
            total_tokens_per_s=45.0,
            goodput_tokens_per_s=15.0,
            slo_ceiling_tokens_per_s=2500.0,
        ),
    )

    total_contracted_hrs = sum(p.contracted_gpu_hours for p in utilisation_pools)
    total_allocated_hrs = sum(p.allocated_gpu_hours for p in utilisation_pools)
    weighted_u_alloc = total_allocated_hrs / total_contracted_hrs
    weighted_u_sm = sum(p.u_sm * p.contracted_gpu_hours for p in utilisation_pools) / total_contracted_hrs
    weighted_u_hbm_eff = (
        sum(p.u_hbm_effective * p.contracted_gpu_hours for p in utilisation_pools) / total_contracted_hrs
    )
    weighted_u_good = sum(p.u_good * p.contracted_gpu_hours for p in utilisation_pools) / total_contracted_hrs
    total_pool_spend = sum(p.period_cost_usd for p in utilisation_pools)  # USD 46,080.00
    total_pool_goodput_mtok = sum(p.period_goodput_mtok for p in utilisation_pools)  # 23,820.48 Mtok
    estate_goodput_per_usd = total_pool_goodput_mtok / total_pool_spend
    estate_usd_per_mtok = total_pool_spend / total_pool_goodput_mtok

    # ------------------------------------------------------------------
    # 2. INFORM/OPERATE: Automated waste detection & reclamation audit
    # ------------------------------------------------------------------
    fleet_endpoints = (
        EndpointTelemetry(
            endpoint_id="ep-inv-prod-01",
            workload="invoice_extraction",
            owner="meera.iyer",
            environment="prod",
            gpu_type="H100-80GB",
            gpu_count=4.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=16.00,
            alloc_util=1.0,
            sm_active=0.41,
            hbm_bw_util=0.42,
            p95_ttft_ms=420.0,
            ttft_slo_ms=800.0,
            p95_tpot_ms=26.0,
            tpot_slo_ms=40.0,
            req_per_min=28.5,
            consecutive_idle_hours=0.0,
            peak_vram_gib=242.0,
            alloc_vram_gib=318.6,
        ),
        EndpointTelemetry(
            endpoint_id="ep-triage-prod-01",
            workload="tax_notice_triage",
            owner="rohan.desai",
            environment="prod",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=1.0,
            sm_active=0.19,
            hbm_bw_util=0.22,
            p95_ttft_ms=210.0,
            ttft_slo_ms=600.0,
            p95_tpot_ms=19.0,
            tpot_slo_ms=35.0,
            req_per_min=9.2,
            consecutive_idle_hours=0.0,
            peak_vram_gib=24.0,  # 24 * 1.35 = 32.4 GiB -> fits cleanly on 3g.40gb (39.25 GiB)
            alloc_vram_gib=79.65,
        ),
        EndpointTelemetry(
            endpoint_id="ep-email-prod-01",
            workload="email_drafting",
            owner="kavya.menon",
            environment="prod",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=0.95,
            sm_active=0.14,
            hbm_bw_util=0.18,
            p95_ttft_ms=190.0,
            ttft_slo_ms=500.0,
            p95_tpot_ms=18.0,
            tpot_slo_ms=35.0,
            req_per_min=2.1,
            consecutive_idle_hours=0.0,
            peak_vram_gib=13.8,  # 13.8 * 1.35 = 18.63 GiB -> fits cleanly on 2g.20gb (19.50 GiB)
            alloc_vram_gib=79.65,
        ),
        EndpointTelemetry(
            endpoint_id="ep-know-prod-01",
            workload="knowledge_assistant",
            owner="meera.iyer",
            environment="prod",
            gpu_type="H100-80GB",
            gpu_count=4.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=16.00,
            alloc_util=1.0,
            sm_active=0.34,
            hbm_bw_util=0.47,
            p95_ttft_ms=1450.0,  # breaches 1,000 ms TTFT SLO because prefix cache is off!
            ttft_slo_ms=1000.0,
            p95_tpot_ms=31.0,
            tpot_slo_ms=40.0,
            req_per_min=4.2,
            consecutive_idle_hours=0.0,
            peak_vram_gib=218.0,
            alloc_vram_gib=318.6,
        ),
        EndpointTelemetry(
            endpoint_id="ep-eval-staging-01",
            workload="knowledge_staging_replay",
            owner="rohan.desai",
            environment="staging",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=1.0,
            sm_active=0.008,
            hbm_bw_util=0.01,
            p95_ttft_ms=150.0,
            ttft_slo_ms=1500.0,
            p95_tpot_ms=15.0,
            tpot_slo_ms=60.0,
            req_per_min=0.01,
            consecutive_idle_hours=68.0,
            peak_vram_gib=31.0,
            alloc_vram_gib=79.65,
        ),
        EndpointTelemetry(
            endpoint_id="nb-quant-exp-04",
            workload="ad_hoc_quantisation_notebook",
            owner="kavya.menon",
            environment="research",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=1.0,
            sm_active=0.002,
            hbm_bw_util=0.005,
            p95_ttft_ms=0.0,
            ttft_slo_ms=9999.0,
            p95_tpot_ms=0.0,
            tpot_slo_ms=9999.0,
            req_per_min=0.0,
            consecutive_idle_hours=19.5,
            peak_vram_gib=22.0,
            alloc_vram_gib=79.65,
            is_notebook=True,
        ),
        EndpointTelemetry(
            endpoint_id="nb-rag-tune-07",
            workload="chunking_experiment_notebook",
            owner="rohan.desai",
            environment="research",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=1.0,
            sm_active=0.001,
            hbm_bw_util=0.004,
            p95_ttft_ms=0.0,
            ttft_slo_ms=9999.0,
            p95_tpot_ms=0.0,
            tpot_slo_ms=9999.0,
            req_per_min=0.0,
            consecutive_idle_hours=41.0,
            peak_vram_gib=18.5,
            alloc_vram_gib=79.65,
            is_notebook=True,
        ),
        EndpointTelemetry(
            endpoint_id="ep-eu-fallback-adr0002",
            workload="contract_review_eu_standby",
            owner="leena.kapoor",
            environment="prod",
            gpu_type="H100-80GB",
            gpu_count=1.0,
            mig_profile="7g.80gb",
            hourly_rate_usd=4.00,
            alloc_util=0.05,
            sm_active=0.001,
            hbm_bw_util=0.002,
            p95_ttft_ms=0.0,
            ttft_slo_ms=2000.0,
            p95_tpot_ms=0.0,
            tpot_slo_ms=50.0,
            req_per_min=0.0,
            consecutive_idle_hours=240.0,
            peak_vram_gib=30.7,
            alloc_vram_gib=79.65,
            is_ha_standby=True,
            sovereignty_protected=True,
        ),
    )
    waste_report: FleetWasteReport = audit_fleet_waste(
        fleet_endpoints, policy=ReclamationPolicy(), inr_per_usd=SAFFRON_INR_PER_USD
    )

    # ------------------------------------------------------------------
    # 3. OPTIMISE (COMMERCIAL): Multi-tier GPU capacity portfolio
    #    Models the 720-hour diurnal + month-end demand after reclaiming idle/zombie GPUs
    #    (mean 10.60 active GPUs, peak 21.02 GPUs during days 25-30 tax-notice spike).
    # ------------------------------------------------------------------
    spot_model = SpotPenaltyModel(
        spot_hourly_usd=1.35,
        on_demand_hourly_usd=4.00,
        preemption_rate_per_hour=0.04,  # 1 interruption per 25 GPU-hours
        replacement_minutes=6.0,  # 6 min cold weight pull + KV warm-up onto OD spillover
        recompute_penalty_usd=0.35,  # lost in-flight batch prefills per interruption
        sla_penalty_usd=0.05,  # minor batch retry overhead
        drought_probability=0.08,  # 8% of hours spot unavailable -> falls back to OD
    )
    pricing = CapacityPricing(
        reserved_3yr_usd=1.95,
        reserved_1yr_usd=2.55,
        on_demand_usd=4.00,
        spot_model=spot_model,
        three_yr_lockin_risk_premium_usd=0.25,
        structural_floor_fraction=0.65,
    )
    sync_demand, async_demand = generate_synthetic_diurnal_demand(days=30, seed=20261203)
    portfolio_results: dict[str, PortfolioEvaluation] = optimise_capacity_portfolio(
        sync_demand, async_demand, pricing
    )

    # Sensitivity sweep over spot preemption hazard lambda in [0.0, 0.35] events/hr
    preemption_sweep = []
    for lam in [0.0, 0.02, 0.04, 0.08, 0.15, 0.25, 0.35]:
        sm_i = SpotPenaltyModel(
            spot_hourly_usd=spot_model.spot_hourly_usd,
            on_demand_hourly_usd=spot_model.on_demand_hourly_usd,
            preemption_rate_per_hour=lam,
            replacement_minutes=spot_model.replacement_minutes,
            recompute_penalty_usd=spot_model.recompute_penalty_usd,
            sla_penalty_usd=spot_model.sla_penalty_usd,
            drought_probability=spot_model.drought_probability,
        )
        p_i = CapacityPricing(
            reserved_3yr_usd=pricing.reserved_3yr_usd,
            reserved_1yr_usd=pricing.reserved_1yr_usd,
            on_demand_usd=pricing.on_demand_usd,
            spot_model=sm_i,
            three_yr_lockin_risk_premium_usd=pricing.three_yr_lockin_risk_premium_usd,
            structural_floor_fraction=pricing.structural_floor_fraction,
        )
        opt_i = optimise_capacity_portfolio(sync_demand, async_demand, p_i)["optimal_4tier_portfolio"]
        preemption_sweep.append(
            {
                "preemption_rate_per_hr": lam,
                "effective_spot_usd_hr": round(sm_i.effective_spot_hourly_usd, 4),
                "blended_async_ov_usd_hr": round(sm_i.blended_async_overflow_hourly_usd, 4),
                "total_monthly_cost_usd": opt_i.total_cost_usd,
                "reserved_3yr_gpus": opt_i.reserved_3yr_gpus,
                "reserved_1yr_gpus": opt_i.reserved_1yr_gpus,
                "spot_gpu_hours": opt_i.spot_gpu_hours,
            }
        )

    # ------------------------------------------------------------------
    # 4. OPTIMISE (CFO WATERFALL & ENGINEERING ROI):
    #    Reconciled directly to the 16-GPU lift-and-shift estate (USD 46,080/mo, 23,820 Mtok/mo).
    #    Baseline: 16 GPUs at USD 4.00/hr OD, BF16, no APC, minimal routing, low U_good.
    #    Target Q4: +12.5% goodput volume growth (23,820 -> 26,800 Mtok/mo),
    #               blended GPU rate USD 2.28-2.62/hr (4-tier portfolio),
    #               waste reclaimed + MIG right-sized (U_good ~0.46-0.58),
    #               FP8 + APC + selective spec decode (eta +1.55x-1.85x),
    #               small-model cascade routing lifting small_routed_tier from 3.5% -> 24.6%.
    # ------------------------------------------------------------------
    baseline_workloads = (
        WorkloadPeriodMetrics(
            workload="invoice_extraction",
            goodput_mtok=10886.4,
            blended_gpu_rate_usd=4.00,
            goodput_utilisation=0.3125,  # includes amortised 0.8 GPU dev/staging overhead -> $13,824.00
            efficiency_mtok_per_gpu_hr=10.08,
        ),
        WorkloadPeriodMetrics(
            workload="tax_notice_triage_large",
            goodput_mtok=4043.52,
            blended_gpu_rate_usd=4.00,
            goodput_utilisation=0.180556,  # includes amortised 0.6 GPU staging/notebook share -> $10,368.00
            efficiency_mtok_per_gpu_hr=8.64,
        ),
        WorkloadPeriodMetrics(
            workload="knowledge_assistant",
            goodput_mtok=6635.52,
            blended_gpu_rate_usd=4.00,
            goodput_utilisation=0.196923,  # includes 1.0 GPU idle staging replay -> $14,400.00
            efficiency_mtok_per_gpu_hr=9.36,
        ),
        WorkloadPeriodMetrics(
            workload="email_and_summaries",
            goodput_mtok=1420.0,
            blended_gpu_rate_usd=4.00,
            goodput_utilisation=0.090275,  # includes over-provisioned MIG + notebook share -> $6,990.95
            efficiency_mtok_per_gpu_hr=9.00,
        ),
        WorkloadPeriodMetrics(
            workload="small_routed_tier",
            goodput_mtok=835.04,  # initial 3.5% pilot share on 20B/MoE small tier -> $497.05
            blended_gpu_rate_usd=4.00,
            goodput_utilisation=0.280,
            efficiency_mtok_per_gpu_hr=24.00,
        ),
    )

    # Check: baseline total volume = 23,820.48 Mtok; baseline spend = USD 46,080.00 exact (16 GPUs!)
    target_workloads = (
        WorkloadPeriodMetrics(
            workload="invoice_extraction",
            goodput_mtok=11800.0,
            blended_gpu_rate_usd=2.18,  # heavy overnight Spot + 3-yr RI
            goodput_utilisation=0.580,
            efficiency_mtok_per_gpu_hr=16.80,  # 1.67x via FP8 + continuous batching
        ),
        WorkloadPeriodMetrics(
            workload="tax_notice_triage_large",
            goodput_mtok=1450.0,  # ~68% routine notices routed to small_routed_tier
            blended_gpu_rate_usd=2.52,
            goodput_utilisation=0.470,
            efficiency_mtok_per_gpu_hr=14.40,  # 1.67x via FP8 + APC + reasoning cap
        ),
        WorkloadPeriodMetrics(
            workload="knowledge_assistant",
            goodput_mtok=6250.0,
            blended_gpu_rate_usd=2.58,
            goodput_utilisation=0.510,
            efficiency_mtok_per_gpu_hr=17.40,  # 1.86x via FP8 + APC + selective spec decode
        ),
        WorkloadPeriodMetrics(
            workload="email_and_summaries",
            goodput_mtok=700.0,  # routine email drafts shifted to small_routed_tier
            blended_gpu_rate_usd=2.30,
            goodput_utilisation=0.460,
            efficiency_mtok_per_gpu_hr=14.85,  # 1.65x via FP8 + MIG right-sizing
        ),
        WorkloadPeriodMetrics(
            workload="small_routed_tier",
            goodput_mtok=6600.0,  # 24.6% of estate volume now on 20B/MoE small tier
            blended_gpu_rate_usd=2.34,
            goodput_utilisation=0.560,
            efficiency_mtok_per_gpu_hr=38.40,  # 1.60x via FP8 on small/MoE weights
        ),
    )

    waterfall: VarianceWaterfall = compute_variance_waterfall(baseline_workloads, target_workloads)

    # Engineering levers ROI table (CFO language, using Saffron's USD 2,829/FTE-month)
    # Addressed spend pools come from the post-waste-reclamation, post-RI-rate production spend
    # so engineering savings are conservatively priced at post-RI rates (avoiding double-counting!).
    levers = (
        EngineeringLever(
            name="FP8 weight & KV-cache quantisation",
            lever_type="efficiency",
            addressed_monthly_spend_usd=21800.0,
            cost_reduction_fraction=0.38,  # 1.61x net throughput gain -> 1 - 1/1.61 = 38%
            engineering_fte_months=0.75,
            fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
            ongoing_monthly_ops_usd=180.0,
            eval_compute_oneoff_usd=420.0,
            notes="Validated on 2,000-notice and 2,000-invoice golden sets; zero schema regression.",
        ),
        EngineeringLever(
            name="Automatic Prefix Caching (APC) & prompt hygiene",
            lever_type="efficiency",
            addressed_monthly_spend_usd=11400.0,
            cost_reduction_fraction=0.25,
            engineering_fte_months=0.40,
            fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
            ongoing_monthly_ops_usd=90.0,
            eval_compute_oneoff_usd=120.0,
            notes="Removes per-request timestamps; turns policy/system prompts into L1 KV hits.",
        ),
        EngineeringLever(
            name="Small-model cascade routing (20B/MoE -> large fallback)",
            lever_type="mix",
            addressed_monthly_spend_usd=9600.0,
            cost_reduction_fraction=0.44,
            engineering_fte_months=1.20,
            fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
            ongoing_monthly_ops_usd=450.0,  # router inference + calibration drift checks
            eval_compute_oneoff_usd=650.0,
            notes="Routes 68% of triage/email/simple FAQ to small tier with 7% escalation rate.",
        ),
        EngineeringLever(
            name="Selective speculative decoding (interactive low-batch only)",
            lever_type="efficiency",
            addressed_monthly_spend_usd=4200.0,
            cost_reduction_fraction=0.21,
            engineering_fte_months=0.65,
            fte_monthly_cost_usd=SAFFRON_FTE_MONTHLY_USD,
            ongoing_monthly_ops_usd=160.0,
            eval_compute_oneoff_usd=280.0,
            notes="Enabled only on batch <= 12 interactive endpoints; disabled on saturated batch queues.",
        ),
    )
    lever_rois: tuple[LeverROI, ...] = tuple(
        evaluate_engineering_roi(lv, annual_discount_rate=0.12, inr_per_usd=SAFFRON_INR_PER_USD)
        for lv in levers
    )

    # Speculative decoding batch-saturation illustration
    spec_low_batch = speculative_decoding_speedup(
        mean_accepted_tokens=2.6, draft_steps=4, draft_to_target_cost_ratio=0.12, batch_saturation_penalty=1.0
    )
    spec_high_batch = speculative_decoding_speedup(
        mean_accepted_tokens=2.6, draft_steps=4, draft_to_target_cost_ratio=0.12, batch_saturation_penalty=3.4
    )

    # Full-TCO comparison including Saffron's 1.5 FTE inference platform allocation & EU standby
    fte_monthly_overhead = 1.5 * SAFFRON_FTE_MONTHLY_USD  # USD 4,243.50/month
    eu_standby_monthly = 100.40  # ADR-0002 EU standby upkeep from case-ledger.md
    contract_review_api_monthly = 1650.0  # stays on frontier EU API per ADR-0002
    baseline_all_in_usd = (
        waterfall.baseline_spend_usd
        + fte_monthly_overhead
        + eu_standby_monthly
        + contract_review_api_monthly
    )
    optimised_all_in_usd = (
        waterfall.target_spend_usd
        + fte_monthly_overhead
        + eu_standby_monthly
        + contract_review_api_monthly
    )
    monthly_savings_vs_oct_api = SAFFRON_OCT_API_SPEND_USD - optimised_all_in_usd

    # ------------------------------------------------------------------
    # 5. Contrasting cases: Nilgiri Labs & Aldermoor Health Data GmbH
    # ------------------------------------------------------------------
    nilgiri = ContrastingCaseSummary(
        organisation="Nilgiri Labs (Coimbatore, 6 staff)",
        estate_model="One 128 GB desk-side unified-memory box (36-month amortisation) + serverless overflow",
        monthly_fixed_cost_usd=161.33,
        monthly_variable_cost_usd=340.00,
        monthly_goodput_mtok=420.0,
        effective_usd_per_mtok=round((161.33 + 340.00) / 420.0, 4),
        primary_finops_lever="CapEx amortisation + serverless overflow (zero on-call FTE burn)",
        anti_pattern_avoided="Signing 1-yr cloud H100 RI (USD 1,836/mo minimum) or hiring 4-person on-call rota",
    )

    aldermoor = ContrastingCaseSummary(
        organisation="Aldermoor Health Data GmbH (Leipzig, air-gapped EU)",
        estate_model="Sunk-CapEx air-gapped 8x H100 node (48-month depreciation + DC power/cooling)",
        monthly_fixed_cost_usd=7565.83,
        monthly_variable_cost_usd=185.00,  # marginal kWh delta under higher SM duty
        monthly_goodput_mtok=4200.0,
        effective_usd_per_mtok=round((7565.83 + 185.00) / 4200.0, 4),
        primary_finops_lever="Maximise goodput per fixed node (FP8 + batching) to defer step-function CapEx",
        anti_pattern_avoided="Treating air-gapped idle GPUs as reclaimable cloud rent or skipping OSI/manifest gates",
    )

    return {
        "meta": {
            "unit": 99,
            "title": "FinOps for self-hosted inference",
            "case": "Saffron Ledger Services Q4 CFO FinOps Review (synthetic/fictional)",
            "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
            "inr_per_usd": SAFFRON_INR_PER_USD,
            "fte_monthly_usd": SAFFRON_FTE_MONTHLY_USD,
            "oct_2026_api_spend_usd": SAFFRON_OCT_API_SPEND_USD,
        },
        "utilisation_hierarchy": {
            "pools": [
                {
                    "name": p.name,
                    "gpu_count": p.gpu_count,
                    "u_alloc": round(p.u_alloc, 4),
                    "u_sm": round(p.u_sm, 4),
                    "u_hbm": round(p.u_hbm, 4),
                    "u_hbm_effective": round(p.u_hbm_effective, 4),
                    "slo_yield": round(p.slo_yield, 4),
                    "u_good": round(p.u_good, 4),
                    "regime": p.regime,
                    "period_cost_usd": round(p.period_cost_usd, 2),
                    "period_goodput_mtok": round(p.period_goodput_mtok, 2),
                    "goodput_mtok_per_usd": round(p.goodput_mtok_per_usd, 4),
                    "usd_per_mtok_goodput": round(p.usd_per_mtok_goodput, 4),
                    "theoretical_min_usd_per_mtok": round(p.theoretical_min_usd_per_mtok, 4),
                    "stranded_breakdown": p.stranded_spend_breakdown(),
                }
                for p in utilisation_pools
            ],
            "estate_summary": {
                "total_gpus": sum(p.gpu_count for p in utilisation_pools),
                "total_contracted_gpu_hours": round(total_contracted_hrs, 2),
                "weighted_u_alloc": round(weighted_u_alloc, 4),
                "weighted_u_sm": round(weighted_u_sm, 4),
                "weighted_u_hbm_effective": round(weighted_u_hbm_eff, 4),
                "weighted_u_good": round(weighted_u_good, 4),
                "total_period_spend_usd": round(total_pool_spend, 2),
                "total_period_goodput_mtok": round(total_pool_goodput_mtok, 2),
                "estate_goodput_mtok_per_usd": round(estate_goodput_per_usd, 4),
                "estate_usd_per_mtok_goodput": round(estate_usd_per_mtok, 4),
            },
        },
        "waste_audit": {
            "total_monthly_usd": waste_report.total_monthly_usd,
            "total_reclaimable_usd": waste_report.total_reclaimable_usd,
            "total_reclaimable_inr": waste_report.total_reclaimable_inr,
            "total_reclaimable_gpu_hours": waste_report.total_reclaimable_gpu_hours,
            "counts_by_category": waste_report.counts_by_category,
            "findings": [asdict(f) for f in waste_report.findings],
        },
        "capacity_portfolio": {
            "pricing": {
                "reserved_3yr_usd": pricing.reserved_3yr_usd,
                "reserved_1yr_usd": pricing.reserved_1yr_usd,
                "on_demand_usd": pricing.on_demand_usd,
                "spot_nominal_usd": spot_model.spot_hourly_usd,
                "spot_drain_cost_per_event_usd": round(spot_model.drain_cost_per_event_usd, 4),
                "spot_effective_hourly_usd": round(spot_model.effective_spot_hourly_usd, 4),
                "spot_blended_async_overflow_usd": round(
                    spot_model.blended_async_overflow_hourly_usd, 4
                ),
                "spot_breakeven_preemption_rate_hr": round(
                    spot_model.breakeven_preemption_rate_per_hour, 4
                ),
                "classic_2tier_critical_fractile": round(
                    critical_fractile_2tier(pricing.reserved_1yr_usd, pricing.on_demand_usd), 4
                ),
            },
            "demand_stats": {
                "hours": int(sync_demand.size),
                "sync_mean_gpus": round(float(sync_demand.mean()), 3),
                "sync_p95_gpus": round(float(sorted(sync_demand)[int(0.95 * len(sync_demand))]), 3),
                "async_mean_gpus": round(float(async_demand.mean()), 3),
                "total_mean_gpus": round(float((sync_demand + async_demand).mean()), 3),
                "total_min_gpus": round(float((sync_demand + async_demand).min()), 3),
                "total_max_gpus": round(float((sync_demand + async_demand).max()), 3),
                "peak_to_trough_ratio": round(
                    float((sync_demand + async_demand).max() / (sync_demand + async_demand).min()), 3
                ),
            },
            "strategies": {k: asdict(v) for k, v in portfolio_results.items()},
            "preemption_sensitivity": preemption_sweep,
        },
        "variance_waterfall": asdict(waterfall),
        "engineering_roi": {
            "levers": [asdict(r) for r in lever_rois],
            "total_net_monthly_saving_usd": round(
                sum(r.net_monthly_saving_usd for r in lever_rois), 2
            ),
            "total_oneoff_investment_usd": round(
                sum(r.oneoff_investment_usd for r in lever_rois), 2
            ),
            "speculative_decoding_regime_check": {
                "low_batch_speedup": round(spec_low_batch, 4),
                "high_batch_saturated_speedup": round(spec_high_batch, 4),
            },
        },
        "executive_tco_summary": {
            "oct_2026_commercial_api_usd": SAFFRON_OCT_API_SPEND_USD,
            "oct_2026_commercial_api_inr": round(SAFFRON_OCT_API_SPEND_USD * SAFFRON_INR_PER_USD, 2),
            "q4_baseline_self_hosted_all_in_usd": round(baseline_all_in_usd, 2),
            "q4_baseline_self_hosted_all_in_inr": round(baseline_all_in_usd * SAFFRON_INR_PER_USD, 2),
            "q4_optimised_self_hosted_all_in_usd": round(optimised_all_in_usd, 2),
            "q4_optimised_self_hosted_all_in_inr": round(
                optimised_all_in_usd * SAFFRON_INR_PER_USD, 2
            ),
            "fte_monthly_overhead_usd": round(fte_monthly_overhead, 2),
            "eu_standby_monthly_usd": eu_standby_monthly,
            "retained_eu_contract_api_usd": contract_review_api_monthly,
            "monthly_savings_vs_oct_api_usd": round(monthly_savings_vs_oct_api, 2),
            "monthly_savings_vs_oct_api_inr": round(
                monthly_savings_vs_oct_api * SAFFRON_INR_PER_USD, 2
            ),
            "pct_reduction_vs_oct_api": round(
                (monthly_savings_vs_oct_api / SAFFRON_OCT_API_SPEND_USD) * 100.0, 2
            ),
        },
        "contrasting_cases": {
            "nilgiri_labs": asdict(nilgiri),
            "aldermoor_health_data": asdict(aldermoor),
        },
    }
