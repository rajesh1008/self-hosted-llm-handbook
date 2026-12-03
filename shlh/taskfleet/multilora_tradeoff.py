"""Quantitative decision model: Shared-Base Multi-LoRA Pool vs Separate Dedicated Models.

Weighs five explicit operational and financial forces:
1. GPU consolidation savings (shared HA replicas vs K separate HA pools).
2. Correlated blast-radius outage risk (shared CUDA/engine failure hits K workloads).
3. Noisy-neighbour tail-latency SLA coupling (SGMV overhead + burst contention).
4. Base-model upgrade lockstep tax (coordinated adapter retraining + security delay).
5. Hard per-tenant / data-sovereignty isolation gate (veto across incompatible trust zones).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple

from shlh.taskfleet.allocator import HOURS_PER_MONTH, INR_PER_USD


class ConsolidationVerdict(str, Enum):
    """Decision output of the Multi-LoRA vs Dedicated Pool comparator."""

    CONSOLIDATE_MULTILORA = "consolidate_multilora"
    SPLIT_DEDICATED = "split_dedicated"
    VETO_ISOLATION_GATE = "veto_isolation_gate"


@dataclass(frozen=True)
class AdapterCandidate:
    """One candidate workload evaluated for shared-base Multi-LoRA consolidation."""

    name: str
    trust_zone: str
    traffic_class: str  # "interactive" or "batch"
    dedicated_gpus_ha: int
    peak_gpu_equiv_load: float
    outage_cost_per_hour_usd: float
    sla_breach_cost_monthly_usd: float  # penalty if noisy neighbour pushes p99 above SLO
    retrain_and_eval_cost_usd: float  # one-time cost to retrain & qualify LoRA on new base
    prompt_cv: float  # coefficient of variation of prompt lengths / traffic


@dataclass(frozen=True)
class ConsolidationConfig:
    """Global operational parameters for the consolidation decision model."""

    gpu_hourly_usd: float = 3.00
    shared_pool_gpus: int = 2
    monthly_incident_rate: float = 0.5  # expected pool-wide outage events/month (Ch 2/infra)
    mttr_hours: float = 1.5  # mean time to restore one serving pool
    base_rotations_per_year: float = 2.0  # shared base-model refresh cadence
    lockstep_coordination_usd_per_adapter_rotation: float = 450.0
    sgmv_overhead_fraction: float = 0.08  # ~8% SGMV decode overhead when mixing adapters
    batch_interactive_interference_penalty_mult: float = 1.0  # 1.0 = full SLA breach if mixed


@dataclass(frozen=True)
class ConsolidationEvaluation:
    """Complete quantitative breakdown comparing Shared-Base Multi-LoRA vs Dedicated Pools."""

    scenario_name: str
    verdict: ConsolidationVerdict
    workload_names: Tuple[str, ...]
    dedicated_total_gpus: int
    shared_total_gpus: int
    gpus_saved: int
    monthly_gpu_savings_usd: float
    dedicated_expected_outage_usd: float
    shared_expected_outage_usd: float
    monthly_blast_radius_delta_usd: float
    monthly_noisy_neighbour_penalty_usd: float
    monthly_lockstep_tax_usd: float
    net_monthly_value_usd: float
    net_monthly_value_inr: float
    trust_zones_distinct: Tuple[str, ...]
    mixed_batch_and_interactive: bool
    rationale: str


def evaluate_multilora_vs_dedicated(
    scenario_name: str,
    candidates: List[AdapterCandidate],
    cfg: ConsolidationConfig,
) -> ConsolidationEvaluation:
    """Quantify net monthly value and hard gates for Multi-LoRA pooling vs dedicated pools."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if cfg.shared_pool_gpus < 1:
        raise ValueError("shared_pool_gpus must be >= 1")

    names = tuple(c.name for c in candidates)
    trust_zones = tuple(sorted({c.trust_zone for c in candidates}))
    classes = {c.traffic_class for c in candidates}
    mixed_batch_interactive = ("batch" in classes) and ("interactive" in classes)

    dedicated_gpus = sum(c.dedicated_gpus_ha for c in candidates)
    gpus_saved = dedicated_gpus - cfg.shared_pool_gpus
    monthly_gpu_savings = gpus_saved * HOURS_PER_MONTH * cfg.gpu_hourly_usd

    # 1. Blast-radius risk model:
    # Separate pools fail independently (each pool has failure rate lambda_p);
    # a shared pool introduces a correlated multi-workload failure plus slightly higher
    # failure rate from adapter-manager complexity (+10% per extra adapter beyond 1).
    ded_outage_usd = sum(
        cfg.monthly_incident_rate * cfg.mttr_hours * c.outage_cost_per_hour_usd
        for c in candidates
    )
    correlated_rate_mult = 1.0 + 0.10 * max(0, len(candidates) - 1)
    # Correlated outage hits all K workloads simultaneously; simultaneous incident
    # escalates business impact by a 1.35x coordination/reputation multiplier when K >= 2.
    simultaneity_mult = 1.35 if len(candidates) >= 2 else 1.0
    shared_outage_usd = (
        cfg.monthly_incident_rate
        * correlated_rate_mult
        * cfg.mttr_hours
        * sum(c.outage_cost_per_hour_usd for c in candidates)
        * simultaneity_mult
    )
    blast_radius_delta = shared_outage_usd - ded_outage_usd

    # 2. Noisy-neighbour tail-latency coupling penalty:
    # Computed from SGMV capacity tax + burst/class mismatch SLA breach exposure.
    total_peak_load = sum(c.peak_gpu_equiv_load for c in candidates)
    effective_util_with_sgmv = (
        total_peak_load * (1.0 + cfg.sgmv_overhead_fraction) / cfg.shared_pool_gpus
    )
    noisy_penalty = 0.0
    if mixed_batch_interactive:
        # Mixing heavy batch dumps with interactive SLA workloads triggers full SLA penalty
        noisy_penalty += sum(
            c.sla_breach_cost_monthly_usd * cfg.batch_interactive_interference_penalty_mult
            for c in candidates
            if c.traffic_class == "interactive"
        )
    if effective_util_with_sgmv > 0.70:
        # Nonlinear queueing tail penalty as pool approaches saturation
        overload_ratio = min(2.0, (effective_util_with_sgmv - 0.70) / 0.20)
        noisy_penalty += sum(c.sla_breach_cost_monthly_usd for c in candidates) * 0.45 * overload_ratio
    else:
        # Mild SGMV + minor prompt-CV variance friction
        avg_cv = sum(c.prompt_cv for c in candidates) / len(candidates)
        noisy_penalty += sum(c.sla_breach_cost_monthly_usd for c in candidates) * 0.04 * avg_cv

    # 3. Base-model upgrade lockstep tax:
    # Dedicated pools upgrade independently; a shared base forces synchronised retraining
    # + cross-team release freeze coordination proportional to K*(K-1)/2 interactions.
    k = len(candidates)
    rotations_per_month = cfg.base_rotations_per_year / 12.0
    coord_overhead = (
        cfg.lockstep_coordination_usd_per_adapter_rotation * k * max(0, k - 1) / 2.0
    )
    # Only the *incremental* lockstep coordination & forced-synchronisation tax is charged
    # (individual retraining cost would happen eventually, but lockstep adds ~25% premature retrain)
    premature_retrain_tax = 0.25 * sum(c.retrain_and_eval_cost_usd for c in candidates)
    monthly_lockstep_tax = rotations_per_month * (coord_overhead + premature_retrain_tax)

    net_value = (
        monthly_gpu_savings
        - blast_radius_delta
        - noisy_penalty
        - monthly_lockstep_tax
    )

    # Hard security / compliance isolation gate
    if len(trust_zones) > 1:
        return ConsolidationEvaluation(
            scenario_name=scenario_name,
            verdict=ConsolidationVerdict.VETO_ISOLATION_GATE,
            workload_names=names,
            dedicated_total_gpus=dedicated_gpus,
            shared_total_gpus=cfg.shared_pool_gpus,
            gpus_saved=gpus_saved,
            monthly_gpu_savings_usd=round(monthly_gpu_savings, 2),
            dedicated_expected_outage_usd=round(ded_outage_usd, 2),
            shared_expected_outage_usd=round(shared_outage_usd, 2),
            monthly_blast_radius_delta_usd=round(blast_radius_delta, 2),
            monthly_noisy_neighbour_penalty_usd=round(noisy_penalty, 2),
            monthly_lockstep_tax_usd=round(monthly_lockstep_tax, 2),
            net_monthly_value_usd=round(net_value, 2),
            net_monthly_value_inr=round(net_value * INR_PER_USD, 2),
            trust_zones_distinct=trust_zones,
            mixed_batch_and_interactive=mixed_batch_interactive,
            rationale=(
                f"HARD VETO: candidates span incompatible trust zones {trust_zones}; "
                f"shared KV/VRAM pooling violates per-tenant or EU sovereignty isolation."
            ),
        )

    if net_value > 0.0 and not mixed_batch_interactive and effective_util_with_sgmv <= 0.78:
        verdict = ConsolidationVerdict.CONSOLIDATE_MULTILORA
        rationale = (
            f"CONSOLIDATE: saves {gpus_saved} GPUs (USD {monthly_gpu_savings:,.2f}/mo) "
            f"for net positive value USD {net_value:,.2f}/mo after blast-radius, SGMV, "
            f"and lockstep taxes; single trust zone and compatible interactive SLA class."
        )
    else:
        verdict = ConsolidationVerdict.SPLIT_DEDICATED
        reasons = []
        if mixed_batch_interactive:
            reasons.append("batch-vs-interactive noisy-neighbour SLA coupling")
        if effective_util_with_sgmv > 0.78:
            reasons.append(f"effective SGMV peak utilisation {effective_util_with_sgmv:.2f} > 0.78")
        if net_value <= 0.0:
            reasons.append(f"negative net monthly value (USD {net_value:,.2f}/mo)")
        rationale = "SPLIT DEDICATED: " + "; ".join(reasons) + "."

    return ConsolidationEvaluation(
        scenario_name=scenario_name,
        verdict=verdict,
        workload_names=names,
        dedicated_total_gpus=dedicated_gpus,
        shared_total_gpus=cfg.shared_pool_gpus,
        gpus_saved=gpus_saved,
        monthly_gpu_savings_usd=round(monthly_gpu_savings, 2),
        dedicated_expected_outage_usd=round(ded_outage_usd, 2),
        shared_expected_outage_usd=round(shared_outage_usd, 2),
        monthly_blast_radius_delta_usd=round(blast_radius_delta, 2),
        monthly_noisy_neighbour_penalty_usd=round(noisy_penalty, 2),
        monthly_lockstep_tax_usd=round(monthly_lockstep_tax, 2),
        net_monthly_value_usd=round(net_value, 2),
        net_monthly_value_inr=round(net_value * INR_PER_USD, 2),
        trust_zones_distinct=trust_zones,
        mixed_batch_and_interactive=mixed_batch_interactive,
        rationale=rationale,
    )


def run_saffron_consolidation_matrix() -> List[ConsolidationEvaluation]:
    """Evaluate Saffron's three canonical Multi-LoRA consolidation decisions."""
    triage = AdapterCandidate(
        name="tax_notice_triage",
        trust_zone="india_internal",
        traffic_class="interactive",
        dedicated_gpus_ha=2,
        peak_gpu_equiv_load=0.22,
        outage_cost_per_hour_usd=380.0,
        sla_breach_cost_monthly_usd=1_800.0,
        retrain_and_eval_cost_usd=1_400.0,
        prompt_cv=0.35,
    )
    email = AdapterCandidate(
        name="email_drafting",
        trust_zone="india_internal",
        traffic_class="interactive",
        dedicated_gpus_ha=2,
        peak_gpu_equiv_load=0.07,
        outage_cost_per_hour_usd=90.0,
        sla_breach_cost_monthly_usd=400.0,
        retrain_and_eval_cost_usd=600.0,
        prompt_cv=0.40,
    )
    meetings = AdapterCandidate(
        name="meeting_summaries",
        trust_zone="india_internal",
        traffic_class="interactive",
        dedicated_gpus_ha=2,
        peak_gpu_equiv_load=0.08,
        outage_cost_per_hour_usd=70.0,
        sla_breach_cost_monthly_usd=300.0,
        retrain_and_eval_cost_usd=550.0,
        prompt_cv=0.45,
    )
    invoices = AdapterCandidate(
        name="invoice_extraction",
        trust_zone="india_internal",
        traffic_class="batch",
        dedicated_gpus_ha=2,
        peak_gpu_equiv_load=0.72,
        outage_cost_per_hour_usd=210.0,
        sla_breach_cost_monthly_usd=450.0,
        retrain_and_eval_cost_usd=1_600.0,
        prompt_cv=0.55,
    )
    eu_contracts = AdapterCandidate(
        name="eu_contract_standby",
        trust_zone="eu_restricted",
        traffic_class="interactive",
        dedicated_gpus_ha=2,
        peak_gpu_equiv_load=0.14,
        outage_cost_per_hour_usd=950.0,
        sla_breach_cost_monthly_usd=3_500.0,
        retrain_and_eval_cost_usd=2_800.0,
        prompt_cv=0.60,
    )

    # Case 1: Interactive medium triad -> CONSOLIDATE (saves 4 GPUs, clean single trust zone)
    case1 = evaluate_multilora_vs_dedicated(
        scenario_name="Case A: Interactive Medium Triad (Triage + Email + Meetings)",
        candidates=[triage, email, meetings],
        cfg=ConsolidationConfig(gpu_hourly_usd=3.00, shared_pool_gpus=2),
    )
    # Case 2: Folding batch invoice_extraction onto the same 2-GPU pool -> SPLIT (noisy neighbour + overload)
    case2 = evaluate_multilora_vs_dedicated(
        scenario_name="Case B: Mixing Batch Invoices onto Interactive Triad (2 GPUs)",
        candidates=[triage, email, meetings, invoices],
        cfg=ConsolidationConfig(gpu_hourly_usd=3.00, shared_pool_gpus=2),
    )
    # Case 3: Folding EU-restricted contract review onto Indian pool -> HARD VETO
    case3 = evaluate_multilora_vs_dedicated(
        scenario_name="Case C: Co-locating EU Contracts with Indian Interactive Triad",
        candidates=[triage, email, eu_contracts],
        cfg=ConsolidationConfig(gpu_hourly_usd=3.00, shared_pool_gpus=2),
    )
    return [case1, case2, case3]


def sweep_adapter_count_economics(
    max_adapters: int = 8,
    gpu_hourly_usd: float = 3.00,
) -> List[dict]:
    """Sweep K=1..max_adapters to show where consolidation savings peak and lockstep/blast taxes bite."""
    rows = []
    for k in range(1, max_adapters + 1):
        candidates = [
            AdapterCandidate(
                name=f"workload_{i+1}",
                trust_zone="india_internal",
                traffic_class="interactive",
                dedicated_gpus_ha=2,
                peak_gpu_equiv_load=0.12,
                outage_cost_per_hour_usd=220.0,
                sla_breach_cost_monthly_usd=700.0,
                retrain_and_eval_cost_usd=900.0,
                prompt_cv=0.40,
            )
            for i in range(k)
        ]
        # Scale shared pool GPUs to maintain HA and keep raw peak load <= 0.65
        shared_gpus = max(2, int((k * 0.12) / 0.60) + 1) if k * 0.12 > 1.2 else 2
        ev = evaluate_multilora_vs_dedicated(
            scenario_name=f"K={k} adapters",
            candidates=candidates,
            cfg=ConsolidationConfig(gpu_hourly_usd=gpu_hourly_usd, shared_pool_gpus=shared_gpus),
        )
        rows.append(
            {
                "k_adapters": k,
                "dedicated_gpus": ev.dedicated_total_gpus,
                "shared_gpus": ev.shared_total_gpus,
                "gpu_savings_usd": ev.monthly_gpu_savings_usd,
                "blast_radius_delta_usd": ev.monthly_blast_radius_delta_usd,
                "noisy_neighbour_usd": ev.monthly_noisy_neighbour_penalty_usd,
                "lockstep_tax_usd": ev.monthly_lockstep_tax_usd,
                "net_value_usd": ev.net_monthly_value_usd,
                "verdict": ev.verdict.value,
            }
        )
    return rows
