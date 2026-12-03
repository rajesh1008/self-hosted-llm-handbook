"""Structured Sourcing Decision Record (ADR) generator and running-case catalogues (Chapter 26).

Provides:
  - `SourcingADR`: auditable Architecture Decision Record schema linking Framework 2
    (hard gates, monthly/36-month NPV economics, tie-band residuals) and Framework 3
    (sovereignty compulsion sets, exit working days, evidence ladder), plus explicit
    quantitative re-evaluation triggers.
  - Synthetic running-case builders for:
      1. Saffron Ledger Services (Pune & Bengaluru; Oct 2026 API spend USD 68,376; INR 90/USD)
      2. Nilgiri Labs (Coimbatore; 6-person startup; Oct 2026 spend USD 1,900; IndiaAI eligible)
      3. Aldermoor Health Data GmbH (Leipzig; Track A air-gap & Track B clinical-coding hints)

All case figures, market prices, and subsidy parameters are dated November 2026 synthetic
planning assumptions for educational modelling -- never live vendor quotes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from shlh.sourcing.evaluator import (
    EvaluationReport,
    HardGateRequirement,
    MonteCarloOptionSummary,
    PortfolioSlice,
    ResidualWeights,
    evaluate_blended_portfolio,
)
from shlh.sourcing.options import (
    ContractTerms,
    DEFAULT_INR_PER_USD,
    OperationalRiskProfile,
    SourcingOption,
    WorkloadDemand,
)

# Planning constants matching case-ledger.md (synthetic)
SAFFRON_FTE_MONTH_USD: float = 2829.0       # Ch 3 mid band S-0021, loading 1.3
SAFFRON_OCT_API_USD: float = 68376.0        # Ch 1 case fact
SAFFRON_EU_STANDBY_USD: float = 100.40      # Ch 4 ADR-0002 EU open-weight standby
SAFFRON_EU_BACKUP_API_USD: float = 159.50   # Ch 4 ADR-0002 pre-qualified EU API
NILGIRI_FTE_MONTH_USD: float = 2400.0       # synthetic startup engineer loaded monthly cost
NILGIRI_OCT_API_USD: float = 1900.0         # Ch 2 case fact
ALDERMOOR_FTE_MONTH_USD: float = 6800.0     # synthetic Leipzig EU senior infra FTE loaded monthly cost


@dataclass(frozen=True)
class RevisitTrigger:
    """Quantitative condition that invalidates the ADR and forces re-evaluation."""
    metric: str
    threshold: str
    action: str


@dataclass(frozen=True)
class SourcingADR:
    """Formal Sourcing Architecture Decision Record."""
    adr_id: str
    organisation: str
    workload_scope: str
    date_iso: str
    status: str
    synthetic_disclaimer: str
    selected_option_key: str
    selected_label: str
    decision_summary: str
    monthly_cost_usd: float
    monthly_cost_inr: float | None
    npv_36m_usd: float
    exit_working_days: float
    compulsion_set: dict[str, str]
    rejected_at_layer1: dict[str, tuple[str, ...]]
    monte_carlo_p95_regret_usd: float | None
    revisit_triggers: tuple[RevisitTrigger, ...]
    consequences: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"# {self.adr_id}: {self.organisation} — {self.workload_scope}",
            f"- **Date:** {self.date_iso} | **Status:** {self.status}",
            f"- **Selected architecture:** {self.selected_label} (`{self.selected_option_key}`)",
            f"- **Monthly run-rate (baseline):** USD {self.monthly_cost_usd:,.2f}"
            + (f" (INR {self.monthly_cost_inr:,.0f} at Rs {DEFAULT_INR_PER_USD:.0f}/USD)" if self.monthly_cost_inr else ""),
            f"- **36-month NPV (10% WACC):** USD {self.npv_36m_usd:,.2f}",
            f"- **Exit latency:** {self.exit_working_days:.1f} working days",
            f"- **Compulsion set:** {self.compulsion_set}",
        ]
        if self.monte_carlo_p95_regret_usd is not None:
            lines.append(f"- **Monte Carlo P95 regret:** USD {self.monte_carlo_p95_regret_usd:,.2f}")
        lines.append(f"\n**Decision:** {self.decision_summary}\n")
        if self.rejected_at_layer1:
            lines.append("**Eliminated at Layer 1 (non-compensatory hard gates):**")
            for k, reasons in self.rejected_at_layer1.items():
                lines.append(f"- `{k}`: {', '.join(reasons)}")
            lines.append("")
        lines.append("**Revisit triggers:**")
        for trig in self.revisit_triggers:
            lines.append(f"- If {trig.metric} crosses {trig.threshold} -> {trig.action}")
        lines.append("\n**Operational consequences:**")
        for cons in self.consequences:
            lines.append(f"- {cons}")
        lines.append(f"\n*Note: {self.synthetic_disclaimer}*")
        return "\n".join(lines)


def build_adr_from_report(
    adr_id: str,
    organisation: str,
    workload_scope: str,
    date_iso: str,
    report: EvaluationReport,
    decision_summary: str,
    revisit_triggers: tuple[RevisitTrigger, ...],
    consequences: tuple[str, ...],
    mc_summaries: dict[str, MonteCarloOptionSummary] | None = None,
    override_selected_key: str | None = None,
    override_monthly_usd: float | None = None,
    override_npv_36m_usd: float | None = None,
    override_label: str | None = None,
    override_exit_days: float | None = None,
    override_compulsion_set: dict[str, str] | None = None,
    include_inr: bool = False,
) -> SourcingADR:
    """Assemble an auditable SourcingADR from an EvaluationReport and optional Monte Carlo summary."""
    chosen_key = override_selected_key or report.recommended_key
    if chosen_key is None:
        raise ValueError(f"No eligible option passed Layer-1 gates for {organisation}")

    by_key = {e.option.key: e for e in report.entries}
    rejected = {e.option.key: e.gates.failed_gates for e in report.entries if e.gates.overall_state == "fail"}

    if chosen_key in by_key:
        entry = by_key[chosen_key]
        monthly = override_monthly_usd if override_monthly_usd is not None else entry.monthly.total_monthly_usd
        npv = override_npv_36m_usd if override_npv_36m_usd is not None else entry.npv_36m_usd
        label = override_label or entry.option.label
        exit_days = override_exit_days if override_exit_days is not None else entry.monthly.exit_working_days
        compulsion = dict(override_compulsion_set) if override_compulsion_set is not None else dict(entry.option.risk.compulsion_set)
        p95_regret = mc_summaries[chosen_key].p95_regret_usd if (mc_summaries and chosen_key in mc_summaries) else None
    else:
        assert override_monthly_usd is not None and override_npv_36m_usd is not None and override_label is not None
        monthly = override_monthly_usd
        npv = override_npv_36m_usd
        label = override_label
        exit_days = override_exit_days if override_exit_days is not None else 15.0
        compulsion = dict(override_compulsion_set) if override_compulsion_set is not None else {"IN": "direct", "US": "direct"}
        p95_regret = mc_summaries[chosen_key].p95_regret_usd if (mc_summaries and chosen_key in mc_summaries) else None

    return SourcingADR(
        adr_id=adr_id,
        organisation=organisation,
        workload_scope=workload_scope,
        date_iso=date_iso,
        status="Proposed (Nov 2026 synthetic planning baseline)",
        synthetic_disclaimer=(
            "All company facts, workload volumes, GPU tariffs, and exchange rates (INR 90/USD) "
            "are synthetic planning assumptions modelled for Tier T0 evaluation."
        ),
        selected_option_key=chosen_key,
        selected_label=label,
        decision_summary=decision_summary,
        monthly_cost_usd=round(monthly, 2),
        monthly_cost_inr=round(monthly * DEFAULT_INR_PER_USD, 2) if include_inr else None,
        npv_36m_usd=round(npv, 2),
        exit_working_days=round(exit_days, 2),
        compulsion_set=compulsion,
        rejected_at_layer1=rejected,
        monte_carlo_p95_regret_usd=p95_regret,
        revisit_triggers=revisit_triggers,
        consequences=consequences,
    )


# ---------------------------------------------------------------------------
# Case 1: Saffron Ledger Services (All 8 Sourcing Options + Blended Portfolio)
# ---------------------------------------------------------------------------
def build_saffron_case() -> tuple[WorkloadDemand, list[SourcingOption], HardGateRequirement, list[PortfolioSlice]]:
    """Build Saffron Ledger's migratable open-weight workload bundle & all 8 sourcing options.

    Migratable open-weight estate (invoices + triage + knowledge assistant + drafting + summaries):
      - Input (uncached): 2,950 Mtok/month; Cached prefix: 1,550 Mtok/month; Output+reasoning: 920 Mtok/month
      - Reference H100-class self-hosted compute load: 2,190 active GPU-hours/month (= 3.0 continuous GPUs avg)
      - Month-end statutory filing peak-to-average ratio: 2.20x (6.6 peak equiv GPUs -> 10 GPUs @ 70% util)
      - Outbound egress: 1,400 decimal GB/month; inter-region sync: 450 decimal GB/month; stored state: 850 GiB.
    """
    demand = WorkloadDemand(
        name="saffron_migratable_estate",
        input_mtok_month=2950.0,
        cached_mtok_month=1550.0,
        output_mtok_month=920.0,
        avg_gpu_hours_month=2190.0,
        peak_to_avg_ratio=2.20,
        sustained_gpus_avg=3.0,
        monthly_egress_gb=1400.0,
        inter_region_gb=450.0,
        stored_state_gib=850.0,
        monthly_calls=1_894_000.0,
    )

    # All 8 canonical infrastructure sourcing vehicles (dated Nov 2026 synthetic rates)
    options = [
        # 1. Hyperscaler cloud GPUs (3-year Savings Plan / take-or-pay for 8xH100 node + OD burst)
        SourcingOption(
            key="hyperscaler_3yr_reserved",
            category="hyperscaler_cloud",
            label="Hyperscaler cloud GPUs (3-yr 8xH100 take-or-pay + OD burst)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=4.10,
                committed_gpu_hr_usd=2.65,
                commitment_months=36,
                committed_gpus=8,
                min_billable_gpus=8,
                burst_gpu_hr_usd=4.10,
                egress_usd_per_gb=0.09,
                inter_region_usd_per_gb=0.02,
            ),
            risk=OperationalRiskProfile(
                ops_fte=1.20,
                forced_migrations_per_year=0.10,
                migration_engineer_days=15.0,
                procurement_lead_days=5.0,
                contract_notice_days=30.0,
                reprovision_days=18.0,
                exit_link_gbps=2.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN", "EU"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=4,
                exit_ease=2,
                lead_time_agility=4,
            ),
        ),
        # 2. Specialist GPU neocloud (1-year 4xH100 base + elastic on-demand burst)
        SourcingOption(
            key="neocloud_1yr_base_burst",
            category="gpu_neocloud",
            label="Specialist GPU neocloud (1-yr 4xH100 reserved + elastic burst)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=2.35,
                committed_gpu_hr_usd=1.75,
                commitment_months=12,
                committed_gpus=4,
                min_billable_gpus=1,
                burst_gpu_hr_usd=2.35,
                egress_usd_per_gb=0.01,
                inter_region_usd_per_gb=0.01,
            ),
            risk=OperationalRiskProfile(
                ops_fte=1.00,
                forced_migrations_per_year=0.25,
                migration_engineer_days=12.0,
                procurement_lead_days=5.0,
                contract_notice_days=15.0,
                reprovision_days=12.0,
                exit_link_gbps=5.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN", "EU"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=4,
                exit_ease=4,
                lead_time_agility=4,
            ),
        ),
        # 3. GPU marketplace (brokered / spot-like hosts)
        SourcingOption(
            key="gpu_marketplace_brokered",
            category="gpu_marketplace",
            label="GPU marketplace (brokered hosts, spot-class pricing)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=1.25,
                min_billable_gpus=1,
                egress_usd_per_gb=0.00,
                inter_region_usd_per_gb=0.00,
            ),
            risk=OperationalRiskProfile(
                spot_preemption_rate_per_hr=0.06,  # ~1 interruption every 16.7 GPU-hours
                preemption_recovery_minutes=7.0,
                preemption_fallback_rate_usd=2.85,
                ops_fte=1.50,
                forced_migrations_per_year=1.00,
                migration_engineer_days=10.0,
                procurement_lead_days=1.0,
                contract_notice_days=1.0,
                reprovision_days=8.0,
                exit_link_gbps=1.0,
                processing_jurisdictions=("IN", "US", "UNSPECIFIED"),
                compulsion_set={"IN": "direct", "US": "direct", "UNKNOWN_HOST": "direct"},
                evidence_level="claimed",
                latency_predictability=1,
                architectural_control=3,
                exit_ease=4,
                lead_time_agility=5,
            ),
        ),
        # 4. Serverless GPU endpoints (scale-to-zero containers billed per GPU-second)
        SourcingOption(
            key="serverless_gpu_endpoints",
            category="serverless_gpu",
            label="Serverless GPU endpoints (per-GPU-second autoscaling)",
            deployment_mode="5b",
            contract=ContractTerms(
                pricing_model="per_gpu_second",
                serverless_active_gpu_hr_usd=2.95,
                cold_start_overhead_frac=0.14,  # 14% warm-pool + cold-start overhead
                egress_usd_per_gb=0.02,
                inter_region_usd_per_gb=0.01,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.45,
                forced_migrations_per_year=0.35,
                migration_engineer_days=8.0,
                procurement_lead_days=2.0,
                contract_notice_days=5.0,
                reprovision_days=7.0,
                exit_link_gbps=2.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN", "EU"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=3,
                exit_ease=4,
                lead_time_agility=5,
            ),
        ),
        # 5. Managed open-weight token API (per-million-token billing, zero-retention contract)
        SourcingOption(
            key="managed_open_weight_api",
            category="managed_token_api",
            label="Managed open-weight token API (zero-retention contract)",
            deployment_mode="5a",
            contract=ContractTerms(
                pricing_model="per_token",
                token_in_usd=0.22,
                token_cached_usd=0.05,
                token_out_usd=0.80,
                egress_usd_per_gb=0.00,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.20,
                forced_migrations_per_year=0.50,
                migration_engineer_days=6.0,
                procurement_lead_days=2.0,
                contract_notice_days=5.0,
                reprovision_days=6.0,
                exit_link_gbps=5.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN", "EU"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=2,
                exit_ease=5,
                lead_time_agility=5,
            ),
        ),
        # 6. Sovereign / national compute programme (IndiaAI Mission -- ineligible for Saffron!)
        SourcingOption(
            key="indiaai_mission_subsidised",
            category="sovereign_programme",
            label="IndiaAI Mission subsidised compute (startup/academic tier)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=0.85,          # ~INR 76.5/H100-hr synthetic Nov 2026 planning rate
                max_subsidised_gpu_hours_month=500.0,
                overflow_gpu_hr_usd=2.35,
                min_billable_gpus=1,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.80,
                procurement_lead_days=25.0,
                contract_notice_days=15.0,
                reprovision_days=12.0,
                exit_link_gbps=2.0,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct"},
                requires_programme_eligibility="indiaai_startup",
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=4,
                exit_ease=3,
                lead_time_agility=2,
            ),
        ),
        # 7. Colocation with owned 8xH100-class server (Pune/Mumbai Tier-3 colo)
        SourcingOption(
            key="colocation_owned_8xh100",
            category="colocation_owned",
            label="Colocation with owned 8xH100-class server (36-mo amortisation)",
            deployment_mode="4",
            contract=ContractTerms(
                pricing_model="owned_capex",
                capex_per_gpu_usd=38_000.0,         # USD 304k per 8-GPU server + IB/NVMe
                depreciation_months=36,
                salvage_fraction=0.15,
                annual_wacc=0.10,
                it_power_kw_per_gpu=1.25,           # 10 kW IT per 8-GPU node
                pue=1.35,
                electricity_usd_per_kwh=0.12,
                colo_rack_usd_per_gpu_month=240.0,  # USD 1,920/mo rack + cross-connect for 8-GPU node
                min_billable_gpus=8,
                burst_gpu_hr_usd=2.50,
                egress_usd_per_gb=0.01,
            ),
            risk=OperationalRiskProfile(
                annual_gpu_failure_rate=0.08,
                rma_turnaround_days=14.0,
                spare_ratio=0.125,                  # 1 cold/warm spare GPU equivalent per 8 GPUs
                ops_fte=2.50,
                forced_migrations_per_year=0.05,
                migration_engineer_days=20.0,
                procurement_lead_days=70.0,         # ~14 weeks OEM delivery + rack commissioning
                contract_notice_days=60.0,
                reprovision_days=20.0,
                exit_link_gbps=10.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct"},
                supports_air_gap=False,
                evidence_level="verified",
                latency_predictability=5,
                architectural_control=5,
                exit_ease=2,
                lead_time_agility=1,
            ),
        ),
        # 8. On-premises bare metal (Pune head-office server room retrofit + 8xH100)
        SourcingOption(
            key="on_prem_owned_8xh100",
            category="on_prem_bare_metal",
            label="On-premises bare metal (owned 8xH100 + Pune room retrofit)",
            deployment_mode="4",
            contract=ContractTerms(
                pricing_model="owned_capex",
                capex_per_gpu_usd=38_000.0,
                facility_retrofit_usd_per_gpu=9_500.0,  # USD 76k cooling/UPS/PDU retrofit
                depreciation_months=36,
                salvage_fraction=0.12,
                annual_wacc=0.10,
                it_power_kw_per_gpu=1.25,
                pue=1.55,                               # office server room less efficient than colo
                electricity_usd_per_kwh=0.13,
                min_billable_gpus=8,
                burst_gpu_hr_usd=2.50,
                egress_usd_per_gb=0.00,
            ),
            risk=OperationalRiskProfile(
                annual_gpu_failure_rate=0.08,
                rma_turnaround_days=18.0,
                spare_ratio=0.125,
                ops_fte=3.20,
                forced_migrations_per_year=0.02,
                migration_engineer_days=25.0,
                procurement_lead_days=95.0,
                contract_notice_days=0.0,
                reprovision_days=24.0,
                exit_link_gbps=1.0,
                standby_monthly_usd=SAFFRON_EU_STANDBY_USD,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct"},
                supports_air_gap=True,
                evidence_level="verified",
                latency_predictability=5,
                architectural_control=5,
                exit_ease=1,
                lead_time_agility=1,
            ),
        ),
    ]

    # Saffron Ledger Layer-1 gates (DPO policy: IN/EU approved regions, exit <= 30 working days,
    # ops team cap 2.5 FTEs before hiring dedicated data-centre facilities engineers, not eligible for IndiaAI)
    req = HardGateRequirement(
        allowed_processing_jurisdictions=frozenset({"IN", "EU"}),
        allowed_compulsion_jurisdictions=frozenset({"IN", "EU", "US"}),  # US allowed for IN workloads + EU standby covers EU
        contested_parent_ok=True,
        require_air_gap=False,
        max_exit_working_days=30.0,
        max_ops_fte_available=2.50,
        max_lead_time_days=60.0,
        eligible_programmes=frozenset(),  # Saffron judged ineligible for IndiaAI in Ch 4
        min_evidence_level="contractual",
    )

    # Saffron Blended Portfolio (the recommended architecture):
    # Slice A: Triage + drafting + summaries -> managed open-weight token API (high burst, zero GPU idle)
    # Slice B: Invoice extraction + knowledge assistant -> 1-yr 2xH100 neocloud reserved base + elastic burst
    # Slice C: Retained commercial frontier API (contract review + complex coding subset = ~USD 17,400/mo)
    opt_by_key = {o.key: o for o in options}
    slice_triage_draft = WorkloadDemand(
        name="saffron_spiky_text",
        input_mtok_month=1120.0,
        cached_mtok_month=420.0,
        output_mtok_month=410.0,
        avg_gpu_hours_month=620.0,
        peak_to_avg_ratio=2.40,
        sustained_gpus_avg=0.85,
        monthly_egress_gb=350.0,
        stored_state_gib=120.0,
    )
    slice_vision_rag = WorkloadDemand(
        name="saffron_steady_vision_rag",
        input_mtok_month=1830.0,
        cached_mtok_month=1130.0,
        output_mtok_month=510.0,
        avg_gpu_hours_month=1570.0,
        peak_to_avg_ratio=1.65,
        sustained_gpus_avg=2.15,
        monthly_egress_gb=1050.0,
        inter_region_gb=450.0,
        stored_state_gib=730.0,
    )
    neocloud_2gpu_base = SourcingOption(
        key="neocloud_1yr_2gpu_base",
        category="gpu_neocloud",
        label="Specialist neocloud (1-yr 2xH100 base + elastic burst)",
        deployment_mode="3",
        contract=ContractTerms(
            pricing_model="per_gpu_hour",
            on_demand_gpu_hr_usd=2.35,
            committed_gpu_hr_usd=1.75,
            commitment_months=12,
            committed_gpus=2,
            min_billable_gpus=1,
            burst_gpu_hr_usd=2.35,
            egress_usd_per_gb=0.01,
            inter_region_usd_per_gb=0.01,
        ),
        risk=opt_by_key["neocloud_1yr_base_burst"].risk,
    )
    blended_slices = [
        PortfolioSlice("spiky_text_to_serverless_api", slice_triage_draft, opt_by_key["managed_open_weight_api"]),
        PortfolioSlice("vision_rag_to_neocloud_base_burst", slice_vision_rag, neocloud_2gpu_base),
    ]
    return demand, options, req, blended_slices


# ---------------------------------------------------------------------------
# Case 2: Nilgiri Labs (6-person Coimbatore startup, IndiaAI eligible)
# ---------------------------------------------------------------------------
def build_nilgiri_case() -> tuple[WorkloadDemand, list[SourcingOption], HardGateRequirement, list[PortfolioSlice]]:
    """Build Nilgiri Labs' sourcing evaluation (periodic batch/fine-tuning + hosted agent subtasks)."""
    # Total cloud/overflow load beyond the desk-side 128 GB box:
    # 160 active H100-eq GPU-hours/month (bursty: 120 hrs IndiaAI batch/eval + 40 hrs peak hosted agent),
    # or equivalently 185 Mtok input / 65 Mtok cached / 75 Mtok output per month for hosted inference.
    demand = WorkloadDemand(
        name="nilgiri_cloud_and_batch",
        input_mtok_month=185.0,
        cached_mtok_month=65.0,
        output_mtok_month=75.0,
        avg_gpu_hours_month=160.0,
        peak_to_avg_ratio=3.50,
        sustained_gpus_avg=160.0 / 730.0,
        monthly_egress_gb=85.0,
        inter_region_gb=0.0,
        stored_state_gib=120.0,
        monthly_calls=140_000.0,
    )

    options = [
        SourcingOption(
            key="nilgiri_keep_frontier_api",
            category="managed_token_api",
            label="Keep commercial frontier API (Oct 2026 baseline)",
            deployment_mode="6",
            contract=ContractTerms(pricing_model="per_token", fixed_api_monthly_usd=NILGIRI_OCT_API_USD),
            risk=OperationalRiskProfile(
                ops_fte=0.05,
                procurement_lead_days=0.0,
                contract_notice_days=0.0,
                reprovision_days=3.0,
                processing_jurisdictions=("US", "IN"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=1,
                exit_ease=4,
                lead_time_agility=5,
            ),
        ),
        SourcingOption(
            key="nilgiri_managed_open_api",
            category="managed_token_api",
            label="Managed open-weight token API (serverless)",
            deployment_mode="5a",
            contract=ContractTerms(
                pricing_model="per_token",
                token_in_usd=0.20,
                token_cached_usd=0.05,
                token_out_usd=0.70,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.08,
                forced_migrations_per_year=0.50,
                migration_engineer_days=4.0,
                procurement_lead_days=1.0,
                contract_notice_days=1.0,
                reprovision_days=4.0,
                processing_jurisdictions=("IN", "US"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=2,
                exit_ease=5,
                lead_time_agility=5,
            ),
        ),
        SourcingOption(
            key="nilgiri_indiaai_startup",
            category="sovereign_programme",
            label="IndiaAI Mission subsidised startup compute (batch/eval + overflow)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=0.85,          # synthetic dated Nov 2026 subsidised H100-hr rate
                max_subsidised_gpu_hours_month=250.0,
                overflow_gpu_hr_usd=2.35,
                min_billable_gpus=1,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.15,
                forced_migrations_per_year=0.25,
                migration_engineer_days=4.0,
                procurement_lead_days=15.0,
                contract_notice_days=5.0,
                reprovision_days=5.0,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct"},
                requires_programme_eligibility="indiaai_startup",
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=4,
                exit_ease=4,
                lead_time_agility=3,
            ),
        ),
        SourcingOption(
            key="nilgiri_serverless_gpu",
            category="serverless_gpu",
            label="Serverless GPU endpoints (per-GPU-second)",
            deployment_mode="5b",
            contract=ContractTerms(
                pricing_model="per_gpu_second",
                serverless_active_gpu_hr_usd=2.95,
                cold_start_overhead_frac=0.18,
                egress_usd_per_gb=0.02,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.12,
                procurement_lead_days=1.0,
                contract_notice_days=1.0,
                reprovision_days=4.0,
                processing_jurisdictions=("IN", "US"),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=3,
                architectural_control=3,
                exit_ease=4,
                lead_time_agility=5,
            ),
        ),
        SourcingOption(
            key="nilgiri_dedicated_cloud_gpu",
            category="hyperscaler_cloud",
            label="Dedicated 1xH100 hyperscaler cloud VM (24/7 on-demand)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=4.10,
                min_billable_gpus=1,
                egress_usd_per_gb=0.09,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.65,                       # fails Nilgiri's 0.25 FTE cap!
                procurement_lead_days=2.0,
                contract_notice_days=1.0,
                reprovision_days=10.0,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct", "US": "direct"},
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=4,
                exit_ease=3,
                lead_time_agility=4,
            ),
        ),
        SourcingOption(
            key="nilgiri_colo_owned_gpu",
            category="colocation_owned",
            label="Owned 2xH100 server in Chennai colocation",
            deployment_mode="4",
            contract=ContractTerms(
                pricing_model="owned_capex",
                capex_per_gpu_usd=40_000.0,
                depreciation_months=36,
                salvage_fraction=0.15,
                annual_wacc=0.16,                   # startup cost of capital is higher!
                it_power_kw_per_gpu=1.25,
                pue=1.40,
                electricity_usd_per_kwh=0.12,
                colo_rack_usd_per_gpu_month=280.0,
                min_billable_gpus=2,
            ),
            risk=OperationalRiskProfile(
                annual_gpu_failure_rate=0.08,
                rma_turnaround_days=14.0,
                spare_ratio=0.0,
                ops_fte=1.25,                       # fails 0.25 FTE cap!
                procurement_lead_days=60.0,
                contract_notice_days=60.0,
                reprovision_days=15.0,
                processing_jurisdictions=("IN",),
                compulsion_set={"IN": "direct"},
                evidence_level="verified",
                latency_predictability=5,
                architectural_control=5,
                exit_ease=1,
                lead_time_agility=1,
            ),
        ),
    ]

    req = HardGateRequirement(
        allowed_processing_jurisdictions=None,
        allowed_compulsion_jurisdictions=None,
        max_exit_working_days=20.0,
        max_ops_fte_available=0.25,                 # 6-person team; cannot run 24/7 cluster on-call
        max_lead_time_days=30.0,
        eligible_programmes=frozenset({"indiaai_startup"}),
        min_evidence_level="contractual",
    )

    opt_by_key = {o.key: o for o in options}
    slice_hosted = WorkloadDemand(
        name="nilgiri_hosted_subtasks",
        input_mtok_month=140.0,
        cached_mtok_month=50.0,
        output_mtok_month=55.0,
        avg_gpu_hours_month=40.0,
        peak_to_avg_ratio=3.50,
        sustained_gpus_avg=40.0 / 730.0,
        monthly_egress_gb=40.0,
        stored_state_gib=40.0,
    )
    slice_finetune_eval = WorkloadDemand(
        name="nilgiri_indiaai_batch_eval",
        input_mtok_month=45.0,
        cached_mtok_month=15.0,
        output_mtok_month=20.0,
        avg_gpu_hours_month=120.0,
        peak_to_avg_ratio=2.00,
        sustained_gpus_avg=120.0 / 730.0,
        monthly_egress_gb=45.0,
        stored_state_gib=80.0,
    )
    blended_slices = [
        PortfolioSlice("hosted_agent_subtasks_serverless_api", slice_hosted, opt_by_key["nilgiri_managed_open_api"]),
        PortfolioSlice("batch_eval_finetune_indiaai", slice_finetune_eval, opt_by_key["nilgiri_indiaai_startup"]),
    ]
    return demand, options, req, blended_slices


# ---------------------------------------------------------------------------
# Case 3: Aldermoor Health Data GmbH (Leipzig EU; Track A air-gap & Track B sovereign cloud vs owned)
# ---------------------------------------------------------------------------
def build_aldermoor_cases() -> tuple[
    tuple[WorkloadDemand, list[SourcingOption], HardGateRequirement],
    tuple[WorkloadDemand, list[SourcingOption], HardGateRequirement],
]:
    """Build both Aldermoor tracks: Track A (air-gapped) and Track B (pseudonymised clinical coding)."""
    # Track A: Air-gapped health-records summarisation (single 8xH100 node already owned/refreshed:
    # 4.2 continuous GPUs avg = 52.5% average utilisation, peak-to-avg 1.25x -> peak 7.5 GPUs @ 70% util <= 8 GPUs)
    demand_a = WorkloadDemand(
        name="aldermoor_airgap_summarisation",
        input_mtok_month=2800.0,
        cached_mtok_month=520.0,
        output_mtok_month=650.0,
        avg_gpu_hours_month=3066.0,          # 4.2 continuous GPUs avg on 1x (8xH100) node
        peak_to_avg_ratio=1.25,
        sustained_gpus_avg=4.2,
        monthly_egress_gb=0.0,               # zero egress inside air gap
        stored_state_gib=1200.0,
    )
    # Track B: Pseudonymised clinical-coding hints (non-air-gapped, EU residency, exit <= 60 working days)
    demand_b = WorkloadDemand(
        name="aldermoor_clinical_coding",
        input_mtok_month=1650.0,
        cached_mtok_month=520.0,
        output_mtok_month=420.0,
        avg_gpu_hours_month=1825.0,          # 2.5 continuous GPUs avg (31.25% of an 8xH100 node)
        peak_to_avg_ratio=1.80,
        sustained_gpus_avg=2.5,
        monthly_egress_gb=480.0,
        inter_region_gb=120.0,
        stored_state_gib=640.0,
    )

    options = [
        SourcingOption(
            key="eu_sovereign_cloud_partition",
            category="sovereign_programme",
            label="EU sovereign cloud partition (ring-fenced EU operator, 1-yr 4xH100 + burst)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=4.65,   # ~15% sovereign compliance premium over standard EU hyperscaler
                committed_gpu_hr_usd=3.35,
                commitment_months=12,
                committed_gpus=4,
                min_billable_gpus=1,
                burst_gpu_hr_usd=4.65,
                egress_usd_per_gb=0.08,
                inter_region_usd_per_gb=0.02,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.60,
                forced_migrations_per_year=0.10,
                migration_engineer_days=14.0,
                procurement_lead_days=10.0,
                contract_notice_days=30.0,
                reprovision_days=18.0,
                exit_link_gbps=5.0,
                processing_jurisdictions=("DE", "EU"),
                compulsion_set={"DE": "direct", "EU": "direct", "US": "contested"},
                supports_air_gap=False,
                evidence_level="attested",
                latency_predictability=4,
                architectural_control=3,
                exit_ease=4,
                lead_time_agility=4,
            ),
        ),
        SourcingOption(
            key="eu_native_neocloud",
            category="gpu_neocloud",
            label="EU-headquartered GPU neocloud (Frankfurt, 1-yr 4xH100 + burst)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=2.85,
                committed_gpu_hr_usd=2.15,
                commitment_months=12,
                committed_gpus=4,
                min_billable_gpus=1,
                burst_gpu_hr_usd=2.85,
                egress_usd_per_gb=0.01,
                inter_region_usd_per_gb=0.01,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.80,
                forced_migrations_per_year=0.20,
                migration_engineer_days=14.0,
                procurement_lead_days=8.0,
                contract_notice_days=15.0,
                reprovision_days=14.0,
                exit_link_gbps=10.0,
                processing_jurisdictions=("DE", "EU"),
                compulsion_set={"DE": "direct", "EU": "direct"},
                supports_air_gap=False,
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=4,
                exit_ease=4,
                lead_time_agility=4,
            ),
        ),
        SourcingOption(
            key="aldermoor_eu_colo_owned",
            category="colocation_owned",
            label="Frankfurt Tier-3 colocation with owned 8xH100 server",
            deployment_mode="4",
            contract=ContractTerms(
                pricing_model="owned_capex",
                capex_per_gpu_usd=39_500.0,
                depreciation_months=36,
                salvage_fraction=0.15,
                annual_wacc=0.08,
                it_power_kw_per_gpu=1.25,
                pue=1.30,
                electricity_usd_per_kwh=0.24,       # German industrial power tariff (higher than India!)
                colo_rack_usd_per_gpu_month=290.0,
                min_billable_gpus=8,
                burst_gpu_hr_usd=3.50,
                egress_usd_per_gb=0.01,
            ),
            risk=OperationalRiskProfile(
                annual_gpu_failure_rate=0.08,
                rma_turnaround_days=10.0,
                spare_ratio=0.125,
                ops_fte=1.50,
                forced_migrations_per_year=0.05,
                migration_engineer_days=20.0,
                procurement_lead_days=75.0,
                contract_notice_days=60.0,
                reprovision_days=20.0,
                exit_link_gbps=10.0,
                processing_jurisdictions=("DE", "EU"),
                compulsion_set={"DE": "direct", "EU": "direct"},
                supports_air_gap=False,
                evidence_level="verified",
                latency_predictability=5,
                architectural_control=5,
                exit_ease=2,
                lead_time_agility=1,
            ),
        ),
        SourcingOption(
            key="aldermoor_on_prem_bare_metal",
            category="on_prem_bare_metal",
            label="Leipzig on-premises bare metal (air-gapped 8xH100 node)",
            deployment_mode="4",
            contract=ContractTerms(
                pricing_model="owned_capex",
                capex_per_gpu_usd=39_500.0,
                facility_retrofit_usd_per_gpu=7_500.0,
                depreciation_months=36,
                salvage_fraction=0.12,
                annual_wacc=0.08,
                it_power_kw_per_gpu=1.25,
                pue=1.45,
                electricity_usd_per_kwh=0.25,
                min_billable_gpus=8,
                burst_gpu_hr_usd=4.65,
                egress_usd_per_gb=0.00,
            ),
            risk=OperationalRiskProfile(
                annual_gpu_failure_rate=0.08,
                rma_turnaround_days=12.0,
                spare_ratio=0.125,
                ops_fte=1.80,
                forced_migrations_per_year=0.02,
                migration_engineer_days=22.0,
                procurement_lead_days=90.0,
                contract_notice_days=0.0,
                reprovision_days=25.0,
                exit_link_gbps=1.0,
                processing_jurisdictions=("DE", "EU"),
                compulsion_set={"DE": "direct", "EU": "direct"},
                supports_air_gap=True,
                evidence_level="verified",
                latency_predictability=5,
                architectural_control=5,
                exit_ease=2,
                lead_time_agility=1,
            ),
        ),
        SourcingOption(
            key="us_hyperscaler_standard",
            category="hyperscaler_cloud",
            label="Standard US hyperscaler EU region (direct US parent control)",
            deployment_mode="3",
            contract=ContractTerms(
                pricing_model="per_gpu_hour",
                on_demand_gpu_hr_usd=4.10,
                committed_gpu_hr_usd=2.90,
                commitment_months=12,
                committed_gpus=4,
                min_billable_gpus=1,
                burst_gpu_hr_usd=4.10,
                egress_usd_per_gb=0.09,
                inter_region_usd_per_gb=0.02,
            ),
            risk=OperationalRiskProfile(
                ops_fte=0.55,
                procurement_lead_days=3.0,
                contract_notice_days=30.0,
                reprovision_days=15.0,
                exit_link_gbps=5.0,
                processing_jurisdictions=("DE", "EU"),
                compulsion_set={"DE": "direct", "EU": "direct", "US": "direct"},
                supports_air_gap=False,
                evidence_level="contractual",
                latency_predictability=4,
                architectural_control=3,
                exit_ease=3,
                lead_time_agility=5,
            ),
        ),
    ]

    req_a = HardGateRequirement(
        allowed_processing_jurisdictions=frozenset({"DE", "EU"}),
        allowed_compulsion_jurisdictions=frozenset({"DE", "EU"}),
        contested_parent_ok=False,
        require_air_gap=True,
        max_exit_working_days=60.0,
        max_ops_fte_available=3.00,
        max_lead_time_days=120.0,
        min_evidence_level="verified",
    )
    req_b = HardGateRequirement(
        allowed_processing_jurisdictions=frozenset({"DE", "EU"}),
        allowed_compulsion_jurisdictions=frozenset({"DE", "EU"}),
        contested_parent_ok=True,           # Ch 4 transfer-impact note accepts contested US parent for pseudonymised coding
        require_air_gap=False,
        max_exit_working_days=60.0,
        max_ops_fte_available=2.00,
        max_lead_time_days=45.0,            # Q1 2027 clinical pilot deadline rules out 75-90 day hardware procurement!
        min_evidence_level="contractual",
    )
    return (demand_a, options, req_a), (demand_b, options, req_b)
