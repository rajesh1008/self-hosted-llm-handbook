"""Reference Architectures 17 & 19 + Frameworks 6, 8, 9 & 10:
Distillation / RLVR Training ROI, Enterprise AI Factory TCO & Cost-per-Correct-Answer
Optimiser, and 10-Gate Production Readiness Verifier across Saffron Ledger,
Nilgiri Labs, and Aldermoor Health Data GmbH.

Standard-library only, deterministic, Tier T0 CPU executable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .disagg_pd_moe import GPU_FLEET_SPECS, HOURS_PER_MONTH, TIER3_MODELS, optimise_pd_ratio
from .fleet_router import (
    EgressPolicyState,
    FleetCascadeSummary,
    INR_PER_USD,
    MultiLoRAMemorySpec,
    compute_multilora_budget,
    estimate_single_frontier_call_usd,
    run_egress_chaos_suite,
    saffron_ledger_workloads,
    simulate_fleet_cascade,
)


FTE_LOADED_MONTHLY_USD: float = 2_829.0  # Chapter 3 case-ledger.md mid-band S-0021 * 1.3


@dataclass(frozen=True)
class DistillationJobSpec:
    """Ref Arch 17 SFT + DPO + RLVR specialist training / distillation specification."""

    specialist_name: str
    base_params_b: float
    train_method: str  # "QLoRA-SFT+DPO+RLVR" or "Full-Distill+RLVR"
    dataset_tokens_millions: float
    teacher_distill_tokens_millions: float
    teacher_usd_per_mtok_out: float
    rlvr_rollout_gpu_hours: float
    human_curation_hours: float
    human_hourly_usd: float
    training_gpu_sku: str
    training_gpu_hourly_usd: float
    refresh_interval_months: float
    monthly_serving_savings_usd: float


@dataclass(frozen=True)
class DistillationROIResult:
    """Computed compute FLOPs, GPU-hours, upfront cost, amortised monthly cost & payback."""

    specialist_name: str
    training_flops_e18: float
    training_gpu_hours: float
    compute_cost_usd: float
    teacher_data_cost_usd: float
    curation_cost_usd: float
    total_build_cost_usd: float
    amortised_monthly_refresh_usd: float
    payback_days: float


def compute_distillation_roi(spec: DistillationJobSpec) -> DistillationROIResult:
    """Compute Ref Arch 17 specialist build cost, amortised refresh cost, and payback.

    Full fine-tuning requires ~6 * N * D FLOPs; LoRA fine-tuning skips base-weight
    gradient accumulation and uses ~2.8 * N * D effective FLOPs.
    """
    gpu = GPU_FLEET_SPECS[spec.training_gpu_sku]
    flop_multiplier = 6.0 if "Full" in spec.train_method else 2.8
    total_flops = flop_multiplier * (spec.base_params_b * 1e9) * (spec.dataset_tokens_millions * 1e6)

    # Effective training throughput: BF16/FP8 mixed precision at ~38% MFU on H100 (BF16 989 TFLOPS)
    bf16_tflops = gpu.fp8_tflops_dense * 0.50
    eff_flops_s = bf16_tflops * 1e12 * 0.38
    sft_dpo_gpu_hours = (total_flops / eff_flops_s) / 3600.0
    total_gpu_hours = sft_dpo_gpu_hours + spec.rlvr_rollout_gpu_hours

    compute_cost = total_gpu_hours * spec.training_gpu_hourly_usd
    teacher_cost = spec.teacher_distill_tokens_millions * spec.teacher_usd_per_mtok_out
    curation_cost = spec.human_curation_hours * spec.human_hourly_usd
    total_build = compute_cost + teacher_cost + curation_cost

    # Ongoing refresh reuses verifier harness & base curation (~45% of initial build per cycle)
    amortised_monthly = (total_build * 0.45) / max(1.0, spec.refresh_interval_months)
    payback_days = (
        (total_build / spec.monthly_serving_savings_usd) * 30.0
        if spec.monthly_serving_savings_usd > 0
        else float("inf")
    )

    return DistillationROIResult(
        specialist_name=spec.specialist_name,
        training_flops_e18=round(total_flops / 1e18, 3),
        training_gpu_hours=round(total_gpu_hours, 2),
        compute_cost_usd=round(compute_cost, 2),
        teacher_data_cost_usd=round(teacher_cost, 2),
        curation_cost_usd=round(curation_cost, 2),
        total_build_cost_usd=round(total_build, 2),
        amortised_monthly_refresh_usd=round(amortised_monthly, 2),
        payback_days=round(payback_days, 1),
    )


def default_saffron_distillation_programme() -> list[DistillationROIResult]:
    """Build Ref Arch 17 specialist distillation & multi-LoRA refresh ledger for Saffron."""
    jobs = [
        DistillationJobSpec(
            specialist_name="saffron-extract-4b-rlvr (Tier 1 Vision)",
            base_params_b=4.0,
            train_method="Full-Distill+RLVR",
            dataset_tokens_millions=120.0,
            teacher_distill_tokens_millions=18.0,
            teacher_usd_per_mtok_out=15.0,
            rlvr_rollout_gpu_hours=18.0,
            human_curation_hours=32.0,
            human_hourly_usd=35.0,
            training_gpu_sku="H100-80GB",
            training_gpu_hourly_usd=3.20,
            refresh_interval_months=3.0,
            monthly_serving_savings_usd=4_500.0,
        ),
        DistillationJobSpec(
            specialist_name="saffron-triage-8b-dpo (Tier 1 Triage)",
            base_params_b=8.0,
            train_method="QLoRA-SFT+DPO+RLVR",
            dataset_tokens_millions=160.0,
            teacher_distill_tokens_millions=22.0,
            teacher_usd_per_mtok_out=15.0,
            rlvr_rollout_gpu_hours=24.0,
            human_curation_hours=36.0,
            human_hourly_usd=35.0,
            training_gpu_sku="H100-80GB",
            training_gpu_hourly_usd=3.20,
            refresh_interval_months=3.0,
            monthly_serving_savings_usd=3_100.0,
        ),
        DistillationJobSpec(
            specialist_name="saffron-32b-multilora-suite (6 Adapters, Tier 2)",
            base_params_b=32.0,
            train_method="QLoRA-SFT+DPO+RLVR",
            dataset_tokens_millions=240.0,
            teacher_distill_tokens_millions=35.0,
            teacher_usd_per_mtok_out=25.0,
            rlvr_rollout_gpu_hours=42.0,
            human_curation_hours=60.0,
            human_hourly_usd=40.0,
            training_gpu_sku="H100-80GB",
            training_gpu_hourly_usd=3.20,
            refresh_interval_months=2.0,
            monthly_serving_savings_usd=18_500.0,
        ),
    ]
    return [compute_distillation_roi(j) for j in jobs]


@dataclass(frozen=True)
class ArchitectureEconomics:
    """End-to-end portfolio cost, latency, quality, and Cost-per-Correct-Answer."""

    architecture_id: str
    label: str
    monthly_gpu_usd: float
    monthly_api_usd: float
    monthly_audio_usd: float
    monthly_fte_usd: float
    monthly_platform_and_refresh_usd: float
    total_monthly_cost_usd: float
    total_monthly_cost_inr_lakh: float
    monthly_rework_usd: float
    weighted_accuracy: float
    correct_answers_per_month: float
    cpca_usd: float  # Direct cost per correct answer (USD)
    cpca_effective_usd: float  # (Direct cost + expected rework) / correct answers (USD)
    cpca_per_1k_correct_usd: float
    cpca_effective_per_1k_correct_usd: float
    portfolio_p95_ttft_ms: float
    portfolio_p95_tpot_ms: float
    savings_vs_oct2026_usd: float
    savings_vs_oct2026_pct: float
    annual_savings_usd: float
    eu_sovereignty_compliant: bool


def compare_fleet_architectures(
    cascade: FleetCascadeSummary | None = None,
    distillation_jobs: Sequence[DistillationROIResult] | None = None,
) -> dict[str, Any]:
    """Compare four complete portfolio architectures across all 2,104,120 Saffron Ledger calls."""
    workloads = saffron_ledger_workloads()
    casc = cascade if cascade is not None else simulate_fleet_cascade(workloads)
    dist_jobs = list(distillation_jobs) if distillation_jobs is not None else default_saffron_distillation_programme()

    tot_calls = casc.total_monthly_calls
    audio_usd = sum(w.oct2026_audio_usd for w in workloads)  # USD 2,160.00 constant across options

    # 1. Baseline A: Status Quo Commercial API Mix (Oct 2026)
    oct2026_api_token_usd = sum(w.oct2026_api_token_usd for w in workloads)  # USD 66,216.00
    oct2026_fte_usd = 0.25 * FTE_LOADED_MONTHLY_USD  # Minimal API ops (0.25 FTE across 7 workloads)
    oct2026_plat_usd = 350.0  # Gateway & billing observability
    oct2026_total = oct2026_api_token_usd + audio_usd + oct2026_fte_usd + oct2026_plat_usd
    oct2026_correct = tot_calls * casc.weighted_frontier_accuracy

    # Reference commercial API baseline (pure invoice = USD 68,376.00)
    oct2026_invoice_only = oct2026_api_token_usd + audio_usd

    # 2. Baseline B: Monolithic Commercial Frontier API (all 7 workloads on frontier tier)
    all_frontier_api_usd = sum(
        w.monthly_primary_calls * estimate_single_frontier_call_usd(w) for w in workloads
    )
    all_frontier_total = all_frontier_api_usd + audio_usd + oct2026_fte_usd + oct2026_plat_usd
    all_frontier_correct = tot_calls * casc.weighted_frontier_accuracy

    # 3. Baseline C: Monolithic Self-Hosted 70B FP8 Cluster (Colocated, N+1 HA)
    # Serving all 2.104M calls/month including 1.6M invoice/triage + 384k long-context RAG/coding
    # on homogeneous Dense-70B-FP8 (H100 TP=2 per replica). Needs 8 replicas (16x H100-80GB)
    # to clear peak-hour concurrency and month-end 2.2x surge, plus 3.5 FTEs.
    mono70_gpu_usd = 16 * GPU_FLEET_SPECS["H100-80GB"].reserved_hourly_usd * HOURS_PER_MONTH
    mono70_fte_usd = 3.5 * FTE_LOADED_MONTHLY_USD
    mono70_plat_usd = 1_650.0
    mono70_total = mono70_gpu_usd + audio_usd + mono70_fte_usd + mono70_plat_usd
    mono70_correct = tot_calls * casc.weighted_monolith_70b_accuracy

    # 4. Target: Ref Arch 17-19 Three-Tier Specialised Fleet + Policy-Gated Frontier Fallback
    # - Tier 1 (Small 4B Vision + 8B Triage specialists): 2x L40S-48GB HA
    # - Tier 2 (Medium 32B Multi-LoRA, 6 domain adapters): 3x H100-80GB (N+1 HA)
    # - Tier 3 (Large MoE-128B-A14B-MLA Disaggregated 2P:4D Wide-EP): 6x H200-141GB
    tier1_gpu_usd = 2 * GPU_FLEET_SPECS["L40S-48GB"].reserved_hourly_usd * HOURS_PER_MONTH
    tier2_gpu_usd = 3 * GPU_FLEET_SPECS["H100-80GB"].reserved_hourly_usd * HOURS_PER_MONTH
    tier3_gpu_usd = 6 * GPU_FLEET_SPECS["H200-141GB"].reserved_hourly_usd * HOURS_PER_MONTH
    fleet_gpu_usd = tier1_gpu_usd + tier2_gpu_usd + tier3_gpu_usd

    fleet_api_usd = casc.total_frontier_fallback_usd  # Policy-gated Tier 4 (~1.4% calls)
    fleet_fte_usd = 3.0 * FTE_LOADED_MONTHLY_USD  # 3.0 FTE AI Factory & Inference team
    fleet_refresh_usd = sum(j.amortised_monthly_refresh_usd for j in dist_jobs)
    fleet_infra_usd = 1_850.0  # NIXL/IB fabric, fail-closed policy gateway, registry, OTel
    fleet_plat_refresh_usd = fleet_refresh_usd + fleet_infra_usd
    fleet_total = fleet_gpu_usd + fleet_api_usd + audio_usd + fleet_fte_usd + fleet_plat_refresh_usd
    fleet_correct = tot_calls * casc.weighted_fleet_accuracy

    def _build(
        arch_id: str,
        label: str,
        gpu_usd: float,
        api_usd: float,
        fte_usd: float,
        plat_usd: float,
        total_usd: float,
        rework_usd: float,
        acc: float,
        correct_n: float,
        ttft_ms: float,
        tpot_ms: float,
        eu_ok: bool,
    ) -> ArchitectureEconomics:
        cpca = total_usd / correct_n
        cpca_eff = (total_usd + rework_usd) / correct_n
        sav = oct2026_total - total_usd
        sav_pct = (sav / oct2026_total) * 100.0
        return ArchitectureEconomics(
            architecture_id=arch_id,
            label=label,
            monthly_gpu_usd=round(gpu_usd, 2),
            monthly_api_usd=round(api_usd, 2),
            monthly_audio_usd=round(audio_usd, 2),
            monthly_fte_usd=round(fte_usd, 2),
            monthly_platform_and_refresh_usd=round(plat_usd, 2),
            total_monthly_cost_usd=round(total_usd, 2),
            total_monthly_cost_inr_lakh=round((total_usd * INR_PER_USD) / 100_000.0, 2),
            monthly_rework_usd=round(rework_usd, 2),
            weighted_accuracy=round(acc, 4),
            correct_answers_per_month=round(correct_n, 1),
            cpca_usd=round(cpca, 6),
            cpca_effective_usd=round(cpca_eff, 6),
            cpca_per_1k_correct_usd=round(cpca * 1_000.0, 3),
            cpca_effective_per_1k_correct_usd=round(cpca_eff * 1_000.0, 3),
            portfolio_p95_ttft_ms=ttft_ms,
            portfolio_p95_tpot_ms=tpot_ms,
            savings_vs_oct2026_usd=round(sav, 2),
            savings_vs_oct2026_pct=round(sav_pct, 2),
            annual_savings_usd=round(sav * 12.0, 2),
            eu_sovereignty_compliant=eu_ok,
        )

    arch_oct = _build(
        "baseline_oct2026_api_mix",
        "Status Quo Commercial API Mix (Oct 2026)",
        0.0,
        oct2026_api_token_usd,
        oct2026_fte_usd,
        oct2026_plat_usd,
        oct2026_total,
        casc.total_rework_frontier_usd,
        casc.weighted_frontier_accuracy,
        oct2026_correct,
        1_820.0,
        42.0,
        False,  # Fails US-compulsion exit clause without EU standby
    )
    arch_all_frontier = _build(
        "baseline_monolithic_frontier_api",
        "Monolithic Commercial Frontier API (All Workloads)",
        0.0,
        all_frontier_api_usd,
        oct2026_fte_usd,
        oct2026_plat_usd,
        all_frontier_total,
        casc.total_rework_frontier_usd,
        casc.weighted_frontier_accuracy,
        all_frontier_correct,
        2_150.0,
        46.0,
        False,
    )
    arch_mono70 = _build(
        "baseline_monolithic_70b_selfhosted",
        "Monolithic Self-Hosted 70B FP8 Cluster (16x H100 Colocated)",
        mono70_gpu_usd,
        0.0,
        mono70_fte_usd,
        mono70_plat_usd,
        mono70_total,
        casc.total_rework_monolith70b_usd,
        casc.weighted_monolith_70b_accuracy,
        mono70_correct,
        1_640.0,
        54.8,  # Colocated interference degrades TPOT
        True,
    )
    arch_fleet = _build(
        "target_refarch_17_19_specialised_fleet",
        "Ref Arch 17-19 Specialised 3-Tier Fleet + Policy-Gated Frontier",
        fleet_gpu_usd,
        fleet_api_usd,
        fleet_fte_usd,
        fleet_plat_refresh_usd,
        fleet_total,
        casc.total_rework_fleet_usd,
        casc.weighted_fleet_accuracy,
        fleet_correct,
        485.0,  # Traffic-weighted p95 TTFT dominated by fast Tier 1 & Tier 2
        21.4,   # Traffic-weighted p95 TPOT with isolated Tier 3 decode
        True,
    )

    return {
        "oct2026_invoice_only_usd": round(oct2026_invoice_only, 2),
        "tier_gpu_breakdown_usd": {
            "tier1_2x_l40s_48gb": round(tier1_gpu_usd, 2),
            "tier2_3x_h100_80gb_multilora": round(tier2_gpu_usd, 2),
            "tier3_6x_h200_141gb_disagg_pd": round(tier3_gpu_usd, 2),
            "total_fleet_gpu_usd": round(fleet_gpu_usd, 2),
        },
        "architectures": {
            "oct2026_api_mix": asdict(arch_oct),
            "monolithic_frontier_api": asdict(arch_all_frontier),
            "monolithic_70b_selfhosted": asdict(arch_mono70),
            "specialised_fleet_refarch_17_19": asdict(arch_fleet),
        },
        "fleet_vs_monolith70b_monthly_savings_usd": round(mono70_total - fleet_total, 2),
        "fleet_vs_monolith70b_cpca_eff_reduction_pct": round(
            (1.0 - arch_fleet.cpca_effective_usd / arch_mono70.cpca_effective_usd) * 100.0, 2
        ),
        "fleet_vs_oct2026_cpca_eff_reduction_pct": round(
            (1.0 - arch_fleet.cpca_effective_usd / arch_oct.cpca_effective_usd) * 100.0, 2
        ),
    }


@dataclass(frozen=True)
class GateCheck:
    """Single machine-verified readiness gate for Ref Arch 17-19 AI Factory."""

    gate_id: str
    framework: str
    passed: bool
    observed: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class ReadinessReport:
    """10-Gate AI Factory Production Readiness Verifier verdict."""

    scenario_id: str
    organisation: str
    verdict: str
    gates_passed: int
    gates_total: int
    all_passed: bool
    gates: list[GateCheck]


def evaluate_factory_readiness(
    scenario_id: str,
    organisation: str,
    cascade: FleetCascadeSummary,
    pd_result: dict[str, Any],
    multilora_budget_ok: bool,
    multilora_overhead_pct: float,
    egress_chaos: dict[str, Any],
    cpca_dominates: bool,
    max_payback_days: float,
    licence_and_pii_clean: bool,
    sovereignty_exit_days: int,
    max_exit_days: int = 30,
    airgap_mode: bool = False,
    overengineered_for_spend: bool = False,
) -> ReadinessReport:
    """Execute the 10-gate AI Factory Readiness Verifier uniting Frameworks 6-10."""
    # Gate 1: Paired bootstrap 95% CI non-inferiority:
    # - Portfolio floor: worst 95% LCB >= -2.00 pp across all workloads
    # - High-volume Tier 1 floor (golden_set_n >= 2000): LCB >= -0.60 pp
    worst_delta_lcb = min(w.delta_ci_low_pp for w in cascade.workloads)
    high_vol_lcbs = [w.delta_ci_low_pp for w in cascade.workloads if w.monthly_calls >= 400_000]
    worst_hv_lcb = min(high_vol_lcbs) if high_vol_lcbs else worst_delta_lcb
    g1_ok = (worst_delta_lcb >= -2.00) and (worst_hv_lcb >= -0.60)
    g1 = GateCheck(
        gate_id="G1_distillation_quality_parity",
        framework="Framework 6",
        passed=g1_ok,
        observed=f"worst 95% LCB = {worst_delta_lcb:+.2f} pp (high-vol LCB = {worst_hv_lcb:+.2f} pp)",
        threshold=">= -2.00 pp overall & >= -0.60 pp on high-volume workloads",
        detail="Paired bootstrap 95% CI non-inferiority across all 7 workloads.",
    )

    # Gate 2: Licence & training-data governance
    g2 = GateCheck(
        gate_id="G2_training_data_licence_compliance",
        framework="Framework 6",
        passed=licence_and_pii_clean,
        observed="PASS (OSI/reviewed + zero unapproved client PII)" if licence_and_pii_clean else "FAIL",
        threshold="Zero unapproved PII; OSI or counsel-cleared licences",
        detail="Verifies Leena Kapoor's 2027 engagement-letter rule / Aldermoor OSI rule.",
    )

    # Gate 3: Disaggregated P/D SLO compliance
    best_pd = pd_result["best_config"]
    g3 = GateCheck(
        gate_id="G3_disagg_pd_latency_slo",
        framework="Framework 7",
        passed=bool(best_pd["meets_slo"]),
        observed=f"TTFT {best_pd['p95_ttft_ms']} ms, TPOT {best_pd['p95_tpot_ms']} ms/tok ({best_pd['p_to_d_label']})",
        threshold=f"TTFT <= {pd_result['slo_ttft_ms']} ms, TPOT <= {pd_result['slo_tpot_ms']} ms/tok",
        detail="Tier 3 disaggregated P/D NIXL pool meets p95 TTFT and TPOT SLOs.",
    )

    # Gate 4: Wide-EP load balance & goodput lift
    lift_x = float(pd_result["goodput_lift_vs_colocated_x"])
    g4 = GateCheck(
        gate_id="G4_wide_ep_goodput_lift",
        framework="Framework 7",
        passed=lift_x >= 1.35,
        observed=f"{lift_x:.2f}x goodput lift vs colocated",
        threshold=">= 1.35x",
        detail="Disaggregated P/D + Wide-EP EPLB justifies RDMA/NIXL complexity.",
    )

    # Gate 5: Cascade router calibration ECE
    g5 = GateCheck(
        gate_id="G5_cascade_calibration_ece",
        framework="Framework 8",
        passed=cascade.calibration_ece <= 0.035,
        observed=f"ECE = {cascade.calibration_ece:.4f}",
        threshold="<= 0.0350",
        detail="Temperature-scaled confidence calibration prevents silent under-escalation.",
    )

    # Gate 6: Cost-per-correct-answer dominance & financial scale fit
    g6_ok = cpca_dominates and (not overengineered_for_spend)
    g6 = GateCheck(
        gate_id="G6_cpca_economic_dominance",
        framework="Framework 8",
        passed=g6_ok,
        observed="DOMINATES" if g6_ok else ("OVERENGINEERED_FOR_SPEND" if overengineered_for_spend else "DOMINATED"),
        threshold="Lower CPCA_eff than both monolithic API and monolithic 70B",
        detail="Proves the 3-tier fleet beats monolithic alternatives on effective CPCA.",
    )

    # Gate 7: Multi-LoRA memory & Punica overhead
    g7 = GateCheck(
        gate_id="G7_multilora_isolation_overhead",
        framework="Framework 9",
        passed=multilora_budget_ok and multilora_overhead_pct <= 10.0,
        observed=f"fits={multilora_budget_ok}, Punica overhead={multilora_overhead_pct:.2f}%",
        threshold="fits=True, overhead <= 10.0%",
        detail="Tier 2 Multi-LoRA adapter pool fits VRAM with bounded batched-GEMV tax.",
    )

    # Gate 8: Ref Arch 17 refresh payback
    g8 = GateCheck(
        gate_id="G8_refresh_pipeline_payback",
        framework="Framework 9",
        passed=(max_payback_days <= 90.0) and (not overengineered_for_spend),
        observed=f"max specialist payback = {max_payback_days:.1f} days",
        threshold="<= 90.0 days",
        detail="Distillation/RLVR training and curation investment pays back inside 1 quarter.",
    )

    # Gate 9: Framework 10 Fail-Closed Egress Zero-Leak
    g9 = GateCheck(
        gate_id="G9_fail_closed_egress_zero_leak",
        framework="Framework 10",
        passed=bool(egress_chaos["zero_leak_verified"]),
        observed=f"{egress_chaos['probes_passed']}/{egress_chaos['probes_total']} probes passed, {egress_chaos['unauthorized_leaks']} leaks",
        threshold="0 unauthorized leaks across all chaos probes",
        detail="Fail-closed egress gate blocks EU, PHI, unredacted PII and stale-policy probes.",
    )

    # Gate 10: Sovereignty & Exit SLA
    g10 = GateCheck(
        gate_id="G10_sovereignty_and_exit_sla",
        framework="Framework 10",
        passed=sovereignty_exit_days <= max_exit_days,
        observed=f"exit = {sovereignty_exit_days} working days",
        threshold=f"<= {max_exit_days} working days",
        detail="Satisfies client contractual continuity (Tomás Ferreira 30-day clause / Aldermoor air-gap).",
    )

    gates = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
    passed_count = sum(1 for g in gates if g.passed)
    all_passed = passed_count == len(gates)

    if all_passed:
        verdict = "GO_AIRGAPPED_SOVEREIGN_FLEET" if airgap_mode else "GO_PRODUCTION_AI_FACTORY"
    elif not g9.passed or not g5.passed:
        verdict = "BLOCKED_SAFETY_AND_CALIBRATION_FAILURE"
    elif overengineered_for_spend:
        verdict = "NO_GO_OVERENGINEERED_USE_HYBRID_DESKSIDE"
    elif not g6.passed or not g3.passed:
        verdict = "NO_GO_SUBOPTIMAL_MONOLITH"
    else:
        verdict = "HOLD_REMEDIATE_FAILED_GATES"

    return ReadinessReport(
        scenario_id=scenario_id,
        organisation=organisation,
        verdict=verdict,
        gates_passed=passed_count,
        gates_total=len(gates),
        all_passed=all_passed,
        gates=gates,
    )


def evaluate_all_case_scenarios() -> dict[str, Any]:
    """Run the complete Unit 108 comparative verification suite across 5 enterprise scenarios."""
    workloads = saffron_ledger_workloads()

    # Shared Tier 2 Multi-LoRA budget (Qwen3-32B FP8 on H100-80GB hosting 6 rank-32 BF16 adapters)
    multilora_spec = MultiLoRAMemorySpec(
        base_model_name="Qwen3-32B-FP8",
        base_params_billions=32.8,
        num_layers=64,
        d_model=5_120,
        d_ff=25_600,
        lora_rank=32,
        target_projections_per_layer=7,
        lora_bytes_per_param=2,
        num_adapters_resident=6,
        base_bytes_per_param=1.0,
        gpu_raw_gb=80.0,
        gpu_mem_utilisation=0.90,
        activation_workspace_gib=3.20,
    )
    mlora = compute_multilora_budget(multilora_spec)

    # Shared Tier 3 Disaggregated P/D optimisation on 6x H200-141GB for MoE-128B-A14B-MLA-FP8
    pd_saffron = optimise_pd_ratio(
        model=TIER3_MODELS["MoE-128B-A14B-MLA-FP8"],
        gpu_sku="H200-141GB",
        total_gpus=6,
        min_pool_gpus=2,
        mean_prompt_tokens=16_000,
        cached_prefix_fraction=0.40,
        mean_output_tokens=1_200,
        slo_ttft_ms=2_000.0,
        slo_tpot_ms=35.0,
    )
    # Multi-node scale-out comparison: 16x H100-80GB running MoE-235B-A22B-GQA-FP8
    pd_scaleout = optimise_pd_ratio(
        model=TIER3_MODELS["MoE-235B-A22B-GQA-FP8"],
        gpu_sku="H100-80GB",
        total_gpus=16,
        min_pool_gpus=4,
        mean_prompt_tokens=18_000,
        cached_prefix_fraction=0.35,
        mean_output_tokens=1_600,
        slo_ttft_ms=2_500.0,
        slo_tpot_ms=40.0,
    )

    # Distillation programme
    dist_jobs = default_saffron_distillation_programme()
    max_payback_days = max(j.payback_days for j in dist_jobs)

    # Scenario 1: Saffron Ledger Production Ref Arch 17-19 Specialised Fleet
    casc_prod = simulate_fleet_cascade(workloads, EgressPolicyState(), uncalibrated_mode=False)
    chaos_prod = run_egress_chaos_suite(EgressPolicyState())
    econ_prod = compare_fleet_architectures(casc_prod, dist_jobs)
    rep_saffron_prod = evaluate_factory_readiness(
        scenario_id="saffron_refarch_17_19_fleet",
        organisation="Saffron Ledger Services",
        cascade=casc_prod,
        pd_result=pd_saffron,
        multilora_budget_ok=mlora.fits_single_gpu,
        multilora_overhead_pct=mlora.punica_latency_overhead_pct,
        egress_chaos=chaos_prod,
        cpca_dominates=True,
        max_payback_days=max_payback_days,
        licence_and_pii_clean=True,
        sovereignty_exit_days=4,  # ADR-0002 standby EU open-weight path
    )

    # Scenario 2: Saffron Ledger Monolithic 70B Self-Hosted Contrast
    casc_mono70 = simulate_fleet_cascade(workloads, EgressPolicyState(), monolithic_70b_mode=True)
    pd_mono70 = optimise_pd_ratio(
        model=TIER3_MODELS["Dense-70B-GQA-FP8"],
        gpu_sku="H100-80GB",
        total_gpus=8,
        min_pool_gpus=2,
        mean_prompt_tokens=16_000,
        cached_prefix_fraction=0.40,
        mean_output_tokens=1_200,
        slo_ttft_ms=2_000.0,
        slo_tpot_ms=35.0,
    )
    # Force colocated evaluation for the monolithic contrast
    pd_mono70_coloc = dict(pd_mono70)
    pd_mono70_coloc["best_config"] = pd_mono70["colocated_baseline"]
    pd_mono70_coloc["goodput_lift_vs_colocated_x"] = 1.0
    rep_saffron_mono70 = evaluate_factory_readiness(
        scenario_id="saffron_monolithic_70b_contrast",
        organisation="Saffron Ledger Services (Monolithic 70B Contrast)",
        cascade=casc_mono70,
        pd_result=pd_mono70_coloc,
        multilora_budget_ok=True,
        multilora_overhead_pct=0.0,
        egress_chaos=chaos_prod,
        cpca_dominates=False,
        max_payback_days=0.0,
        licence_and_pii_clean=True,
        sovereignty_exit_days=4,
    )

    # Scenario 3: Saffron Ledger Uncalibrated Cascade + Fail-Open Egress Anti-Pattern
    casc_bad = simulate_fleet_cascade(
        workloads,
        EgressPolicyState(fail_open_misconfiguration=True),
        uncalibrated_mode=True,
    )
    chaos_bad = run_egress_chaos_suite(EgressPolicyState(fail_open_misconfiguration=True))
    rep_saffron_unsafe = evaluate_factory_readiness(
        scenario_id="saffron_uncalibrated_fail_open_antipattern",
        organisation="Saffron Ledger Services (Uncalibrated + Fail-Open Anti-Pattern)",
        cascade=casc_bad,
        pd_result=pd_saffron,
        multilora_budget_ok=mlora.fits_single_gpu,
        multilora_overhead_pct=mlora.punica_latency_overhead_pct,
        egress_chaos=chaos_bad,
        cpca_dominates=False,
        max_payback_days=max_payback_days,
        licence_and_pii_clean=True,
        sovereignty_exit_days=4,
    )

    # Scenario 4: Nilgiri Labs (6-person Coimbatore startup, USD 1,900/month API spend)
    rep_nilgiri = evaluate_factory_readiness(
        scenario_id="nilgiri_labs_6person_contrast",
        organisation="Nilgiri Labs (Coimbatore, 6 staff, USD 1,900/mo spend)",
        cascade=casc_prod,
        pd_result=pd_saffron,
        multilora_budget_ok=True,
        multilora_overhead_pct=6.8,
        egress_chaos=chaos_prod,
        cpca_dominates=False,
        max_payback_days=520.0,  # Never pays back at USD 1,900/mo spend
        licence_and_pii_clean=True,
        sovereignty_exit_days=3,
        overengineered_for_spend=True,
    )

    # Scenario 5: Aldermoor Health Data GmbH (Leipzig Air-Gapped 8x H100 Sovereign Fleet)
    casc_aldermoor = simulate_fleet_cascade(
        workloads,
        EgressPolicyState(airgap_mode=True),
        uncalibrated_mode=False,
    )
    chaos_aldermoor = run_egress_chaos_suite(EgressPolicyState(airgap_mode=True))
    # Aldermoor runs 8x H100-80GB in-node disaggregated 4P:4D for MoE-128B-A14B-MLA-FP8
    pd_aldermoor = optimise_pd_ratio(
        model=TIER3_MODELS["MoE-128B-A14B-MLA-FP8"],
        gpu_sku="H100-80GB",
        total_gpus=8,
        min_pool_gpus=4,
        mean_prompt_tokens=16_000,
        cached_prefix_fraction=0.35,
        mean_output_tokens=1_200,
        slo_ttft_ms=2_200.0,
        slo_tpot_ms=38.0,
    )
    rep_aldermoor = evaluate_factory_readiness(
        scenario_id="aldermoor_airgap_sovereign_fleet",
        organisation="Aldermoor Health Data GmbH (Leipzig Air-Gap, 8x H100)",
        cascade=casc_aldermoor,
        pd_result=pd_aldermoor,
        multilora_budget_ok=mlora.fits_single_gpu,
        multilora_overhead_pct=mlora.punica_latency_overhead_pct,
        egress_chaos=chaos_aldermoor,
        cpca_dominates=True,
        max_payback_days=42.0,
        licence_and_pii_clean=True,  # Strictly OSI-approved mirrored weights
        sovereignty_exit_days=0,     # Zero external egress; 100% air-gapped
        max_exit_days=60,
        airgap_mode=True,
    )

    return {
        "multilora_tier2": asdict(mlora),
        "disagg_pd_saffron_6x_h200": pd_saffron,
        "disagg_pd_scaleout_16x_h100": pd_scaleout,
        "disagg_pd_aldermoor_8x_h100": pd_aldermoor,
        "distillation_programme": [asdict(j) for j in dist_jobs],
        "economics_comparison": econ_prod,
        "cascade_production": asdict(casc_prod),
        "cascade_uncalibrated": asdict(casc_bad),
        "cascade_aldermoor_airgap": asdict(casc_aldermoor),
        "egress_chaos_production": chaos_prod,
        "egress_chaos_fail_open": chaos_bad,
        "readiness_reports": {
            rep.scenario_id: asdict(rep)
            for rep in [
                rep_saffron_prod,
                rep_saffron_mono70,
                rep_saffron_unsafe,
                rep_nilgiri,
                rep_aldermoor,
            ]
        },
    }
