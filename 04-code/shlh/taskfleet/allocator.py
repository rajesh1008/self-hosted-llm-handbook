"""Multi-tier task-fleet workload allocator, capacity sizer, and TCO reconciler.

Companion module for Original Unit 61 (*Designing the task fleet*, Consolidated
Chapter 18, Sections 18.1--18.2) of *The Self-Hosted LLM Handbook -- Definitive
Mastery Edition*.

All financial rates, traffic volumes, and organisational parameters for Saffron
Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH are fictional
synthetic planning assumptions aligned with ``00-plan/case-ledger.md``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

# Exact unit constants (distinguish decimal GB vs binary GiB everywhere)
GB_BYTES: int = 1_000_000_000
GIB_BYTES: int = 1_073_741_824  # 2**30
BYTES_PER_GIB: float = float(GIB_BYTES)
GB_TO_GIB: float = GB_BYTES / GIB_BYTES  # ~0.9313225746
GIB_TO_GB: float = GIB_BYTES / GB_BYTES  # ~1.073741824

INR_PER_USD: float = 90.0
HOURS_PER_MONTH: float = 730.0
BUSINESS_HOURS_PER_MONTH: float = 21.0 * 9.0  # 189 business hours / month
SECONDS_PER_BUSINESS_MONTH: float = BUSINESS_HOURS_PER_MONTH * 3600.0


class FleetTier(str, Enum):
    """Framework 7 + Task Fleet serving tiers."""

    ON_DEVICE = "on_device"
    TIER_0_SLM_ENCODER = "tier_0_slm_encoder"
    TIER_1_MEDIUM = "tier_1_medium"
    TIER_2_LARGE_MOE = "tier_2_large_moe"
    TIER_3_FRONTIER_API = "tier_3_frontier_api"


class TrafficClass(str, Enum):
    """Scheduling and SLA isolation class."""

    INTERACTIVE = "interactive"
    BATCH = "batch"
    AUDIT_EVAL = "audit_eval"


@dataclass(frozen=True)
class GPUProfile:
    """Hardware profile for one accelerator device (illustrative planning specs)."""

    name: str
    vram_gb_decimal: float
    hourly_usd: float
    cuda_overhead_frac: float = 0.08
    fp8_prefill_tok_s_32b: float = 16_000.0
    fp8_decode_tok_s_32b: float = 2_400.0

    @property
    def vram_gib(self) -> float:
        """Binary GiB corresponding to marketing decimal GB capacity."""
        return self.vram_gb_decimal * GB_TO_GIB

    @property
    def usable_vram_gib(self) -> float:
        """Usable GiB after CUDA context, runtime buffers, and fragmentation reserve."""
        return self.vram_gib * (1.0 - self.cuda_overhead_frac)

    @property
    def monthly_usd(self) -> float:
        """Monthly direct compute cost for one 24x7 device (730 h)."""
        return self.hourly_usd * HOURS_PER_MONTH


# Canonical hardware profiles (illustrative planning rates aligned with Ch 2/5/8/9)
GPU_L4_24GB = GPUProfile(
    name="L4-24GB",
    vram_gb_decimal=24.0,
    hourly_usd=0.75,
    cuda_overhead_frac=0.10,
    fp8_prefill_tok_s_32b=4_200.0,
    fp8_decode_tok_s_32b=650.0,
)
GPU_L40S_48GB = GPUProfile(
    name="L40S-48GB",
    vram_gb_decimal=48.0,
    hourly_usd=1.50,
    cuda_overhead_frac=0.08,
    fp8_prefill_tok_s_32b=9_500.0,
    fp8_decode_tok_s_32b=1_350.0,
)
GPU_H100_80GB = GPUProfile(
    name="H100-80GB",
    vram_gb_decimal=80.0,
    hourly_usd=3.00,  # illustrative committed/reserved cluster rate (Ch 2)
    cuda_overhead_frac=0.08,
    fp8_prefill_tok_s_32b=18_500.0,
    fp8_decode_tok_s_32b=2_850.0,
)
GPU_H100_80GB_ONDEMAND = GPUProfile(
    name="H100-80GB-OnDemand",
    vram_gb_decimal=80.0,
    hourly_usd=3.99,  # Ch 2 raw on-demand cluster rate
    cuda_overhead_frac=0.08,
    fp8_prefill_tok_s_32b=18_500.0,
    fp8_decode_tok_s_32b=2_850.0,
)
GPU_DESK_128GB = GPUProfile(
    name="Unified-128GB-DeskSide",
    vram_gb_decimal=128.0,
    hourly_usd=202.0 / HOURS_PER_MONTH,  # Amortised USD 167/mo + USD 35/mo power
    cuda_overhead_frac=0.25,  # Ch 5: 75% usable = 96 GB decimal
    fp8_prefill_tok_s_32b=2_100.0,
    fp8_decode_tok_s_32b=340.0,
)


@dataclass(frozen=True)
class WorkloadProfile:
    """Synthetic traffic, latency, governance, and cost profile for one workload."""

    name: str
    monthly_calls: int
    mean_input_tokens: int
    cached_prefix_tokens: int
    cache_hit_rate: float
    mean_output_tokens: int
    mean_reasoning_tokens: int
    peak_burst_multiplier: float  # peak-hour / business-hour mean ratio
    traffic_class: TrafficClass
    p99_ttft_slo_ms: float
    error_cost_usd: float
    baseline_api_usd: float
    trust_zone: str  # e.g. "india_internal", "eu_restricted", "airgap_clinical"
    requires_vision: bool = False
    requires_osi_licence: bool = True
    requires_frontier_reasoning: bool = False
    golden_set_verified: bool = True
    max_context_tokens: int = 16_384
    retry_or_extra_multiplier: float = 1.0
    self_hosted_fraction: float = 1.0  # fraction routed to self-hosted pool (rest escalates or on-device)
    frontier_escalation_fraction: float = 0.0
    on_device_fraction: float = 0.0
    baseline_audio_usd: float = 0.0

    @property
    def effective_monthly_calls(self) -> float:
        return self.monthly_calls * self.retry_or_extra_multiplier * self.self_hosted_fraction

    @property
    def uncached_input_per_call(self) -> float:
        return max(
            1.0,
            self.mean_input_tokens - self.cached_prefix_tokens * self.cache_hit_rate,
        )

    @property
    def generated_tokens_per_call(self) -> float:
        return float(self.mean_output_tokens + self.mean_reasoning_tokens)

    @property
    def mean_business_rps(self) -> float:
        """Mean requests/second across business hours (189 h/mo)."""
        return self.effective_monthly_calls / SECONDS_PER_BUSINESS_MONTH

    @property
    def peak_rps(self) -> float:
        """Peak-hour requests/second including month-end or burst factor."""
        return self.mean_business_rps * self.peak_burst_multiplier

    @property
    def peak_uncached_prefill_tok_s(self) -> float:
        return self.peak_rps * self.uncached_input_per_call

    @property
    def peak_decode_tok_s(self) -> float:
        return self.peak_rps * self.generated_tokens_per_call


@dataclass(frozen=True)
class PoolSpec:
    """Specification of a single serving pool (bulkhead) in a task fleet."""

    pool_id: str
    tier: FleetTier
    traffic_class: TrafficClass
    base_model: str
    licence: str
    gpu: GPUProfile
    tp_degree: int
    min_ha_replicas: int
    target_utilisation: float  # rho_target (e.g. 0.65 interactive, 0.85 batch)
    weights_gb_decimal: float
    kv_bytes_per_token: int  # total KV bytes across all layers per sequence token
    prefill_tok_s_per_replica: float
    decode_tok_s_per_replica: float
    lora_adapter_count: int = 0
    lora_slot_mb_decimal: float = 350.0  # per active LoRA slot in VRAM
    trust_zone: str = "india_internal"
    workloads: Tuple[str, ...] = ()
    fixed_replicas_override: Optional[int] = None


@dataclass(frozen=True)
class TierAssignment:
    """Framework 7 + governance tier assignment verdict for a single workload."""

    workload_name: str
    recommended_tier: FleetTier
    deployment_mode: str
    rationale: str
    escalation_fraction: float


@dataclass(frozen=True)
class PoolCapacityReport:
    """Derived VRAM, throughput, replica, and cost sizing for a serving pool."""

    pool_id: str
    tier: FleetTier
    traffic_class: TrafficClass
    base_model: str
    gpu_name: str
    tp_degree: int
    weights_gib_per_replica: float
    lora_gib_per_replica: float
    usable_vram_gib_per_replica: float
    kv_pool_gib_per_replica: float
    kv_gib_per_max_seq: float
    max_concurrent_seqs_per_replica: int
    peak_prefill_tok_s: float
    peak_decode_tok_s: float
    peak_compute_equiv_replicas: float
    required_peak_concurrency: int
    compute_driven_replicas: int
    memory_driven_replicas: int
    allocated_replicas: int
    total_gpus: int
    peak_utilisation: float
    monthly_compute_usd: float
    monthly_compute_inr: float
    workloads: Tuple[str, ...]


@dataclass(frozen=True)
class FleetReport:
    """Complete reconciled financial and capacity summary of a fleet blueprint."""

    blueprint_name: str
    organisation: str
    pool_reports: Tuple[PoolCapacityReport, ...]
    total_gpus: int
    gpus_by_type: Dict[str, int]
    monthly_compute_usd: float
    monthly_frontier_api_usd: float
    monthly_standby_usd: float
    monthly_audio_api_usd: float
    monthly_direct_usd: float
    monthly_ops_fte_usd: float
    monthly_loaded_tco_usd: float
    baseline_api_usd: float
    direct_savings_usd: float
    direct_savings_pct: float
    net_tco_savings_usd: float
    net_tco_savings_pct: float
    monthly_direct_inr_lakh: float
    net_tco_savings_inr_lakh: float
    ops_coverage_ratio: float


def assign_workload_tier(w: WorkloadProfile) -> TierAssignment:
    """Apply Framework 7 (Size Ladder) + sovereignty/error-cost gates to a workload."""
    if w.requires_frontier_reasoning or (w.error_cost_usd >= 250.0 and not w.golden_set_verified):
        return TierAssignment(
            workload_name=w.name,
            recommended_tier=FleetTier.TIER_3_FRONTIER_API,
            deployment_mode="commercial_frontier_api_with_standby",
            rationale=(
                f"High error cost (USD {w.error_cost_usd:.0f}/error) or unverified frontier "
                f"reasoning gate; retains commercial frontier API with EU standby fallback."
            ),
            escalation_fraction=1.0,
        )

    if w.mean_input_tokens <= 800 and w.mean_output_tokens <= 32 and w.mean_reasoning_tokens == 0:
        return TierAssignment(
            workload_name=w.name,
            recommended_tier=FleetTier.TIER_0_SLM_ENCODER,
            deployment_mode="self_hosted_slm_encoder_pool",
            rationale="Short classification/guardrail payload with zero reasoning; optimal on Tier 0 SLM/encoder.",
            escalation_fraction=0.0,
        )

    if w.on_device_fraction > 0.0 and w.frontier_escalation_fraction > 0.0:
        return TierAssignment(
            workload_name=w.name,
            recommended_tier=FleetTier.TIER_2_LARGE_MOE,
            deployment_mode="hybrid_on_device_plus_tier2_plus_frontier_escalation",
            rationale=(
                f"Hybrid 3-tier split: {w.on_device_fraction*100:.0f}% on-device laptop, "
                f"{w.self_hosted_fraction*100:.0f}% Tier 2 MoE pool, "
                f"{w.frontier_escalation_fraction*100:.0f}% frontier escalation."
            ),
            escalation_fraction=w.frontier_escalation_fraction,
        )

    if w.mean_reasoning_tokens >= 400 or (w.mean_input_tokens >= 6_000 and w.error_cost_usd >= 2.0):
        return TierAssignment(
            workload_name=w.name,
            recommended_tier=FleetTier.TIER_2_LARGE_MOE,
            deployment_mode="self_hosted_large_moe_with_escalation",
            rationale=(
                f"Long-context ({w.mean_input_tokens:,} tok) or deep reasoning ({w.mean_reasoning_tokens} tok) "
                f"synthesis workload; assigned to Tier 2 Large/MoE pool with "
                f"{w.frontier_escalation_fraction*100:.0f}% frontier fallback."
            ),
            escalation_fraction=w.frontier_escalation_fraction,
        )

    return TierAssignment(
        workload_name=w.name,
        recommended_tier=FleetTier.TIER_1_MEDIUM,
        deployment_mode="self_hosted_medium_lora_pool" if not w.requires_vision else "self_hosted_medium_batch_vlm",
        rationale=(
            f"Narrow structured or medium-context workload ({w.mean_input_tokens:,} tok input); "
            f"fits Tier 1 31B-class pool with LoRA specialisation."
        ),
        escalation_fraction=w.frontier_escalation_fraction,
    )


def size_pool_capacity(
    pool: PoolSpec,
    workload_map: Dict[str, WorkloadProfile],
) -> PoolCapacityReport:
    """Compute exact VRAM budget (GiB), peak throughput, concurrency, and GPU count."""
    if pool.tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")
    if not (0.1 <= pool.target_utilisation <= 0.95):
        raise ValueError("target_utilisation must be in [0.1, 0.95]")

    assigned = [workload_map[wname] for wname in pool.workloads if wname in workload_map]

    usable_vram_gib_per_replica = pool.gpu.usable_vram_gib * pool.tp_degree
    weights_gib_per_replica = pool.weights_gb_decimal * GB_TO_GIB
    lora_gib_per_replica = (pool.lora_adapter_count * pool.lora_slot_mb_decimal * 1_000_000.0) / BYTES_PER_GIB
    kv_pool_gib_per_replica = usable_vram_gib_per_replica - weights_gib_per_replica - lora_gib_per_replica

    if kv_pool_gib_per_replica <= 0.0:
        raise ValueError(
            f"Pool {pool.pool_id} OOM: weights ({weights_gib_per_replica:.2f} GiB) + "
            f"LoRA ({lora_gib_per_replica:.2f} GiB) exceed usable VRAM "
            f"({usable_vram_gib_per_replica:.2f} GiB)."
        )

    max_ctx = max((w.max_context_tokens for w in assigned), default=8_192)
    kv_gib_per_max_seq = (pool.kv_bytes_per_token * max_ctx) / BYTES_PER_GIB
    max_concurrent_seqs = max(1, int(math.floor(kv_pool_gib_per_replica / kv_gib_per_max_seq)))

    peak_prefill = sum(w.peak_uncached_prefill_tok_s for w in assigned)
    peak_decode = sum(w.peak_decode_tok_s for w in assigned)

    # Equivalent replica busy fraction = prefill GPU-s/s + decode GPU-s/s
    peak_compute_equiv = (
        peak_prefill / pool.prefill_tok_s_per_replica
        + peak_decode / pool.decode_tok_s_per_replica
    )

    # Little's Law peak concurrency estimate: L = lambda * W_service
    required_peak_conc = 0
    for w in assigned:
        service_s = (
            w.uncached_input_per_call / pool.prefill_tok_s_per_replica
            + w.generated_tokens_per_call / pool.decode_tok_s_per_replica
        )
        # Include queueing multiplier 1 / (1 - target_utilisation) for interactive safety
        q_mult = 1.0 / (1.0 - pool.target_utilisation)
        required_peak_conc += math.ceil(w.peak_rps * service_s * q_mult)
    required_peak_conc = max(1, required_peak_conc) if assigned else 0

    compute_replicas = max(1, int(math.ceil(peak_compute_equiv / pool.target_utilisation))) if assigned else 1
    memory_replicas = max(1, int(math.ceil(required_peak_conc / max_concurrent_seqs))) if assigned else 1

    if pool.fixed_replicas_override is not None:
        allocated_replicas = pool.fixed_replicas_override
    else:
        allocated_replicas = max(pool.min_ha_replicas, compute_replicas, memory_replicas)

    total_gpus = allocated_replicas * pool.tp_degree
    peak_util = peak_compute_equiv / allocated_replicas if allocated_replicas > 0 else 0.0
    monthly_usd = total_gpus * pool.gpu.monthly_usd

    return PoolCapacityReport(
        pool_id=pool.pool_id,
        tier=pool.tier,
        traffic_class=pool.traffic_class,
        base_model=pool.base_model,
        gpu_name=pool.gpu.name,
        tp_degree=pool.tp_degree,
        weights_gib_per_replica=round(weights_gib_per_replica, 3),
        lora_gib_per_replica=round(lora_gib_per_replica, 3),
        usable_vram_gib_per_replica=round(usable_vram_gib_per_replica, 3),
        kv_pool_gib_per_replica=round(kv_pool_gib_per_replica, 3),
        kv_gib_per_max_seq=round(kv_gib_per_max_seq, 4),
        max_concurrent_seqs_per_replica=max_concurrent_seqs,
        peak_prefill_tok_s=round(peak_prefill, 1),
        peak_decode_tok_s=round(peak_decode, 1),
        peak_compute_equiv_replicas=round(peak_compute_equiv, 4),
        required_peak_concurrency=required_peak_conc,
        compute_driven_replicas=compute_replicas,
        memory_driven_replicas=memory_replicas,
        allocated_replicas=allocated_replicas,
        total_gpus=total_gpus,
        peak_utilisation=round(peak_util, 4),
        monthly_compute_usd=round(monthly_usd, 2),
        monthly_compute_inr=round(monthly_usd * INR_PER_USD, 2),
        workloads=pool.workloads,
    )


def evaluate_fleet_blueprint(
    blueprint_name: str,
    organisation: str,
    pools: List[PoolSpec],
    workloads: List[WorkloadProfile],
    monthly_standby_usd: float = 0.0,
    monthly_ops_fte_usd: float = 0.0,
    self_hosted_audio_replaced: bool = True,
) -> FleetReport:
    """Reconcile GPU counts, monthly direct spend, loaded TCO, and baseline savings."""
    wmap = {w.name: w for w in workloads}
    reports = tuple(size_pool_capacity(p, wmap) for p in pools)

    total_gpus = sum(r.total_gpus for r in reports)
    gpus_by_type: Dict[str, int] = {}
    for r in reports:
        gpus_by_type[r.gpu_name] = gpus_by_type.get(r.gpu_name, 0) + r.total_gpus

    monthly_compute_usd = round(sum(r.monthly_compute_usd for r in reports), 2)
    monthly_frontier_api_usd = round(
        sum(w.baseline_api_usd * w.frontier_escalation_fraction for w in workloads), 2
    )
    monthly_standby_usd = round(monthly_standby_usd, 2)
    monthly_audio_api_usd = (
        0.0
        if self_hosted_audio_replaced
        else round(sum(w.baseline_audio_usd for w in workloads), 2)
    )
    baseline_api_usd = round(sum(w.baseline_api_usd + w.baseline_audio_usd for w in workloads), 2)

    monthly_direct_usd = round(
        monthly_compute_usd
        + monthly_frontier_api_usd
        + monthly_standby_usd
        + monthly_audio_api_usd,
        2,
    )
    monthly_ops_fte_usd = round(monthly_ops_fte_usd, 2)
    monthly_loaded_tco_usd = round(monthly_direct_usd + monthly_ops_fte_usd, 2)

    direct_savings_usd = round(baseline_api_usd - monthly_direct_usd, 2)
    direct_savings_pct = (direct_savings_usd / baseline_api_usd * 100.0) if baseline_api_usd > 0 else 0.0
    net_tco_savings_usd = round(baseline_api_usd - monthly_loaded_tco_usd, 2)
    net_tco_savings_pct = (net_tco_savings_usd / baseline_api_usd * 100.0) if baseline_api_usd > 0 else 0.0
    ops_coverage_ratio = (
        direct_savings_usd / monthly_ops_fte_usd if monthly_ops_fte_usd > 0 else float("inf")
    )

    return FleetReport(
        blueprint_name=blueprint_name,
        organisation=organisation,
        pool_reports=reports,
        total_gpus=total_gpus,
        gpus_by_type=gpus_by_type,
        monthly_compute_usd=round(monthly_compute_usd, 2),
        monthly_frontier_api_usd=round(monthly_frontier_api_usd, 2),
        monthly_standby_usd=round(monthly_standby_usd, 2),
        monthly_audio_api_usd=round(monthly_audio_api_usd, 2),
        monthly_direct_usd=round(monthly_direct_usd, 2),
        monthly_ops_fte_usd=round(monthly_ops_fte_usd, 2),
        monthly_loaded_tco_usd=round(monthly_loaded_tco_usd, 2),
        baseline_api_usd=round(baseline_api_usd, 2),
        direct_savings_usd=round(direct_savings_usd, 2),
        direct_savings_pct=round(direct_savings_pct, 2),
        net_tco_savings_usd=round(net_tco_savings_usd, 2),
        net_tco_savings_pct=round(net_tco_savings_pct, 2),
        monthly_direct_inr_lakh=round((monthly_direct_usd * INR_PER_USD) / 100_000.0, 2),
        net_tco_savings_inr_lakh=round((net_tco_savings_usd * INR_PER_USD) / 100_000.0, 2),
        ops_coverage_ratio=round(ops_coverage_ratio, 2) if math.isfinite(ops_coverage_ratio) else 999.0,
    )


def saffron_workloads() -> List[WorkloadProfile]:
    """Saffron Ledger Services' seven October 2026 workloads (synthetic case ledger)."""
    return [
        WorkloadProfile(
            name="guardrail_router",
            monthly_calls=270_000,  # 180k knowledge + 90k email guardrail calls
            mean_input_tokens=600,
            cached_prefix_tokens=200,
            cache_hit_rate=0.80,
            mean_output_tokens=5,
            mean_reasoning_tokens=0,
            peak_burst_multiplier=2.5,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=40.0,
            error_cost_usd=1.00,
            baseline_api_usd=0.0,  # Already accounted inside parent workload API bills
            trust_zone="india_internal",
            max_context_tokens=2_048,
        ),
        WorkloadProfile(
            name="tax_notice_triage",
            monthly_calls=400_000,
            mean_input_tokens=1_100,
            cached_prefix_tokens=500,
            cache_hit_rate=0.60,
            mean_output_tokens=30,
            mean_reasoning_tokens=190,  # Optimised down from 650 default via Ch 14/58 RLVR
            peak_burst_multiplier=3.2,  # 2.2x month-end spike x intraday peak
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=400.0,
            error_cost_usd=3.00,
            baseline_api_usd=3_381.0,
            trust_zone="india_internal",
            max_context_tokens=8_192,
        ),
        WorkloadProfile(
            name="email_drafting",
            monthly_calls=90_000,
            mean_input_tokens=2_500,
            cached_prefix_tokens=800,
            cache_hit_rate=0.50,
            mean_output_tokens=350,
            mean_reasoning_tokens=0,
            peak_burst_multiplier=2.0,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=600.0,
            error_cost_usd=0.50,
            baseline_api_usd=803.0,
            trust_zone="india_internal",
            retry_or_extra_multiplier=1.15,
            max_context_tokens=8_192,
        ),
        WorkloadProfile(
            name="meeting_summaries",
            monthly_calls=24_000,
            mean_input_tokens=14_000,
            cached_prefix_tokens=0,
            cache_hit_rate=0.0,
            mean_output_tokens=700,
            mean_reasoning_tokens=0,
            peak_burst_multiplier=1.8,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=2_000.0,
            error_cost_usd=0.75,
            baseline_api_usd=839.0,
            baseline_audio_usd=2_160.0,
            trust_zone="india_internal",
            max_context_tokens=24_576,
        ),
        WorkloadProfile(
            name="invoice_extraction",
            monthly_calls=1_200_000,
            mean_input_tokens=1_800,
            cached_prefix_tokens=600,
            cache_hit_rate=0.70,
            mean_output_tokens=220,
            mean_reasoning_tokens=0,
            peak_burst_multiplier=3.5,  # ERP batch dump bursts
            traffic_class=TrafficClass.BATCH,
            p99_ttft_slo_ms=5_000.0,
            error_cost_usd=0.37,
            baseline_api_usd=6_328.0,
            trust_zone="india_internal",
            requires_vision=True,
            retry_or_extra_multiplier=1.06,
            max_context_tokens=8_192,
        ),
        WorkloadProfile(
            name="knowledge_assistant",
            monthly_calls=180_000,
            mean_input_tokens=9_000,
            cached_prefix_tokens=3_500,
            cache_hit_rate=0.50,
            mean_output_tokens=450,
            mean_reasoning_tokens=450,  # Tuned reasoning budget
            peak_burst_multiplier=2.2,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=1_200.0,
            error_cost_usd=2.50,
            baseline_api_usd=27_739.0,
            trust_zone="india_internal",
            retry_or_extra_multiplier=1.12,  # +12% staging eval replay
            self_hosted_fraction=0.95,
            frontier_escalation_fraction=0.05,
            max_context_tokens=32_768,
        ),
        WorkloadProfile(
            name="coding_assistant",
            monthly_calls=204_120,  # 45 eng x 21 d x 12 sess x 18 steps
            mean_input_tokens=20_500,
            cached_prefix_tokens=16_000,
            cache_hit_rate=0.80,
            mean_output_tokens=300,
            mean_reasoning_tokens=500,
            peak_burst_multiplier=2.4,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=1_500.0,
            error_cost_usd=5.00,
            baseline_api_usd=22_776.5,  # Matches exact Ch 1 USD 66,216.5 token total
            trust_zone="india_internal",
            self_hosted_fraction=0.30,  # 55% local M5 Pro/Max laptops, 30% Tier 2, 15% frontier
            on_device_fraction=0.55,
            frontier_escalation_fraction=0.15,
            max_context_tokens=32_768,
        ),
        WorkloadProfile(
            name="contract_review",
            monthly_calls=6_000,
            mean_input_tokens=38_000,
            cached_prefix_tokens=2_000,
            cache_hit_rate=0.30,
            mean_output_tokens=2_500,
            mean_reasoning_tokens=4_000,
            peak_burst_multiplier=1.8,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=4_000.0,
            error_cost_usd=400.0,
            baseline_api_usd=4_350.0,
            trust_zone="eu_restricted",
            requires_frontier_reasoning=True,
            golden_set_verified=False,
            retry_or_extra_multiplier=1.04,
            self_hosted_fraction=0.0,
            frontier_escalation_fraction=1.0,
            max_context_tokens=65_536,
        ),
    ]


def build_saffron_fleet() -> Tuple[FleetReport, List[PoolSpec], List[WorkloadProfile]]:
    """Saffron Ledger's canonical 4-pool heterogeneous Task Fleet (10 GPUs total)."""
    workloads = saffron_workloads()
    pools = [
        PoolSpec(
            pool_id="pool-slm-guard",
            tier=FleetTier.TIER_0_SLM_ENCODER,
            traffic_class=TrafficClass.INTERACTIVE,
            base_model="DeBERTa-v3-Large + Qwen3-4B-Instruct-FP8",
            licence="Apache-2.0",
            gpu=GPU_L4_24GB,
            tp_degree=1,
            min_ha_replicas=2,
            target_utilisation=0.60,
            weights_gb_decimal=5.4,
            kv_bytes_per_token=32_768,
            prefill_tok_s_per_replica=14_000.0,
            decode_tok_s_per_replica=2_200.0,
            lora_adapter_count=0,
            trust_zone="india_internal",
            workloads=("guardrail_router",),
        ),
        PoolSpec(
            pool_id="pool-med-interactive",
            tier=FleetTier.TIER_1_MEDIUM,
            traffic_class=TrafficClass.INTERACTIVE,
            base_model="Gemma-4-31B-FP8 (Shared Base + 3 LoRA)",
            licence="Apache-2.0",
            gpu=GPU_H100_80GB,
            tp_degree=1,
            min_ha_replicas=2,
            target_utilisation=0.65,
            weights_gb_decimal=30.7,
            kv_bytes_per_token=65_536,  # Hybrid sliding + global GQA FP8/BF16 effective
            prefill_tok_s_per_replica=18_500.0,
            decode_tok_s_per_replica=2_850.0,
            lora_adapter_count=3,
            lora_slot_mb_decimal=384.0,
            trust_zone="india_internal",
            workloads=("tax_notice_triage", "email_drafting", "meeting_summaries"),
        ),
        PoolSpec(
            pool_id="pool-batch-vision",
            tier=FleetTier.TIER_1_MEDIUM,
            traffic_class=TrafficClass.BATCH,
            base_model="Gemma-4-26B-A4B-VLM-FP8 + Whisper-v3-Turbo",
            licence="Apache-2.0",
            gpu=GPU_H100_80GB,
            tp_degree=1,
            min_ha_replicas=2,
            target_utilisation=0.85,
            weights_gb_decimal=28.2,  # VLM FP8 + Whisper-v3-turbo co-resident off-peak
            kv_bytes_per_token=49_152,
            prefill_tok_s_per_replica=21_000.0,
            decode_tok_s_per_replica=4_600.0,
            lora_adapter_count=1,
            lora_slot_mb_decimal=384.0,
            trust_zone="india_internal",
            workloads=("invoice_extraction",),
        ),
        PoolSpec(
            pool_id="pool-large-interactive",
            tier=FleetTier.TIER_2_LARGE_MOE,
            traffic_class=TrafficClass.INTERACTIVE,
            base_model="gpt-oss-120B-MXFP4 (TP=2 HA)",
            licence="Apache-2.0",
            gpu=GPU_H100_80GB,
            tp_degree=2,
            min_ha_replicas=2,
            target_utilisation=0.65,
            weights_gb_decimal=69.6,
            kv_bytes_per_token=37_018,  # Ch 8 exact: 1.213 GB (decimal) / 32,768 tok = 37,018 B/tok (~1.1297 GiB/record)
            prefill_tok_s_per_replica=24_000.0,
            decode_tok_s_per_replica=4_200.0,
            lora_adapter_count=2,
            lora_slot_mb_decimal=512.0,
            trust_zone="india_internal",
            workloads=("knowledge_assistant", "coding_assistant"),
        ),
    ]
    # ADR-0002 warm-standby EU failover upkeep (Ch 4: USD 100.40 open-weight + USD 159.50 EU API)
    eu_standby_usd = 100.40 + 159.50
    # Chapter 3 inference team: 4 FTEs at USD 2,828.75/mo = USD 11,315/mo
    ops_fte_usd = 11_315.0
    report = evaluate_fleet_blueprint(
        blueprint_name="Saffron Heterogeneous Task Fleet (ADR-0061)",
        organisation="Saffron Ledger Services",
        pools=pools,
        workloads=workloads,
        monthly_standby_usd=eu_standby_usd,
        monthly_ops_fte_usd=ops_fte_usd,
        self_hosted_audio_replaced=True,
    )
    return report, pools, workloads


def build_saffron_monolith_baseline() -> FleetReport:
    """Naive single-tier homogeneous 70B+/120B monolith serving all non-contract workloads."""
    # All non-contract workloads forced onto one dense 70B+ TP=4 monolith (no laptop offload, no SLM tier)
    workloads = []
    for w in saffron_workloads():
        if w.name == "contract_review":
            workloads.append(w)
        elif w.name == "coding_assistant":
            workloads.append(
                WorkloadProfile(
                    **{
                        **w.__dict__,
                        "self_hosted_fraction": 0.85,
                        "on_device_fraction": 0.0,
                        "frontier_escalation_fraction": 0.15,
                    }
                )
            )
        else:
            workloads.append(w)

    monolith_pool = PoolSpec(
        pool_id="pool-monolith-70b-plus",
        tier=FleetTier.TIER_2_LARGE_MOE,
        traffic_class=TrafficClass.INTERACTIVE,
        base_model="Dense-70B-FP8-VLM-Monolith (TP=4)",
        licence="Apache-2.0",
        gpu=GPU_H100_80GB,
        tp_degree=4,
        min_ha_replicas=4,  # 16 H100s needed to hold combined burst + KV + HA without bulkheads
        target_utilisation=0.65,
        weights_gb_decimal=74.0,
        kv_bytes_per_token=163_840,
        prefill_tok_s_per_replica=16_000.0,
        decode_tok_s_per_replica=1_850.0,
        lora_adapter_count=5,
        lora_slot_mb_decimal=640.0,
        trust_zone="india_internal",
        workloads=(
            "guardrail_router",
            "tax_notice_triage",
            "email_drafting",
            "meeting_summaries",
            "invoice_extraction",
            "knowledge_assistant",
            "coding_assistant",
        ),
    )
    return evaluate_fleet_blueprint(
        blueprint_name="Saffron Naive Monolith Baseline (Single-Tier TP=4)",
        organisation="Saffron Ledger Services",
        pools=[monolith_pool],
        workloads=workloads,
        monthly_standby_usd=259.90,
        monthly_ops_fte_usd=11_315.0,
        self_hosted_audio_replaced=False,
    )


def build_nilgiri_fleet() -> FleetReport:
    """Nilgiri Labs' lean 2-tier (desk-side 128 GB + serverless/frontier) fleet."""
    workloads = [
        WorkloadProfile(
            name="internal_diff_and_commits",
            monthly_calls=18_000,
            mean_input_tokens=2_600,
            cached_prefix_tokens=800,
            cache_hit_rate=0.65,
            mean_output_tokens=180,
            mean_reasoning_tokens=0,
            peak_burst_multiplier=2.5,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=800.0,
            error_cost_usd=0.10,
            baseline_api_usd=620.0,
            trust_zone="coimbatore_internal",
            self_hosted_fraction=1.0,
            frontier_escalation_fraction=0.0,
            max_context_tokens=16_384,
        ),
        WorkloadProfile(
            name="hosted_maas_agent_api",
            monthly_calls=45_000,
            mean_input_tokens=3_200,
            cached_prefix_tokens=1_000,
            cache_hit_rate=0.50,
            mean_output_tokens=320,
            mean_reasoning_tokens=150,
            peak_burst_multiplier=3.0,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=1_000.0,
            error_cost_usd=0.50,
            baseline_api_usd=1_280.0,
            trust_zone="external_maas",
            self_hosted_fraction=0.0,  # Routed to managed serverless (USD 480) + frontier (USD 380)
            frontier_escalation_fraction=0.671875,  # USD 860 / 1280 blended serverless+frontier
            max_context_tokens=16_384,
        ),
    ]
    desk_pool = PoolSpec(
        pool_id="pool-nilgiri-deskside",
        tier=FleetTier.TIER_1_MEDIUM,
        traffic_class=TrafficClass.INTERACTIVE,
        base_model="Gemma-4-31B-Q4 + 2 LoRA (Desk-Side 128 GB)",
        licence="Apache-2.0",
        gpu=GPU_DESK_128GB,
        tp_degree=1,
        min_ha_replicas=1,
        target_utilisation=0.70,
        weights_gb_decimal=20.5,
        kv_bytes_per_token=65_536,
        prefill_tok_s_per_replica=2_100.0,
        decode_tok_s_per_replica=340.0,
        lora_adapter_count=2,
        lora_slot_mb_decimal=256.0,
        trust_zone="coimbatore_internal",
        workloads=("internal_diff_and_commits",),
    )
    return evaluate_fleet_blueprint(
        blueprint_name="Nilgiri Labs Lean 2-Tier Fleet (Desk-Side + Serverless)",
        organisation="Nilgiri Labs",
        pools=[desk_pool],
        workloads=workloads,
        monthly_standby_usd=0.0,
        monthly_ops_fte_usd=0.0,  # Zero 24x7 cluster ops team; developer self-managed
        self_hosted_audio_replaced=True,
    )


def build_aldermoor_fleet() -> FleetReport:
    """Aldermoor Health Data GmbH's air-gapped 2-pool isolated clinical fleet (8x H100)."""
    workloads = [
        WorkloadProfile(
            name="records_summarisation",
            monthly_calls=85_000,
            mean_input_tokens=24_000,
            cached_prefix_tokens=1_500,
            cache_hit_rate=0.40,
            mean_output_tokens=650,
            mean_reasoning_tokens=300,
            peak_burst_multiplier=2.2,
            traffic_class=TrafficClass.INTERACTIVE,
            p99_ttft_slo_ms=1_500.0,
            error_cost_usd=45.0,
            baseline_api_usd=0.0,  # Air-gapped: commercial API prohibited
            trust_zone="airgap_clinical_live",
            self_hosted_fraction=1.0,
            max_context_tokens=32_768,
        ),
        WorkloadProfile(
            name="clinical_coding_extraction",
            monthly_calls=140_000,
            mean_input_tokens=6_500,
            cached_prefix_tokens=1_200,
            cache_hit_rate=0.70,
            mean_output_tokens=240,
            mean_reasoning_tokens=120,
            peak_burst_multiplier=2.8,
            traffic_class=TrafficClass.BATCH,
            p99_ttft_slo_ms=3_000.0,
            error_cost_usd=18.0,
            baseline_api_usd=0.0,
            trust_zone="airgap_clinical_batch",
            self_hosted_fraction=1.0,
            max_context_tokens=16_384,
        ),
        WorkloadProfile(
            name="batch_invariant_audit_replay",
            monthly_calls=4_500,
            mean_input_tokens=24_000,
            cached_prefix_tokens=0,
            cache_hit_rate=0.0,
            mean_output_tokens=650,
            mean_reasoning_tokens=300,
            peak_burst_multiplier=1.5,
            traffic_class=TrafficClass.AUDIT_EVAL,
            p99_ttft_slo_ms=10_000.0,
            error_cost_usd=100.0,
            baseline_api_usd=0.0,
            trust_zone="airgap_audit_replay",
            self_hosted_fraction=1.0,
            max_context_tokens=32_768,
        ),
    ]
    pools = [
        PoolSpec(
            pool_id="pool-aldermoor-clinical-live",
            tier=FleetTier.TIER_2_LARGE_MOE,
            traffic_class=TrafficClass.INTERACTIVE,
            base_model="gpt-oss-120B-MXFP4 (OSI Apache-2.0, 2x TP2)",
            licence="Apache-2.0",
            gpu=GPU_H100_80GB,
            tp_degree=2,
            min_ha_replicas=2,
            target_utilisation=0.60,
            weights_gb_decimal=69.6,
            kv_bytes_per_token=37_018,  # Ch 8 exact: 1.213 GB / 32,768 tok = 37,018 B/tok
            prefill_tok_s_per_replica=24_000.0,
            decode_tok_s_per_replica=4_200.0,
            lora_adapter_count=0,
            trust_zone="airgap_clinical_live",
            workloads=("records_summarisation",),
            fixed_replicas_override=2,  # 4x H100 hard hardware partition
        ),
        PoolSpec(
            pool_id="pool-aldermoor-coding-audit",
            tier=FleetTier.TIER_1_MEDIUM,
            traffic_class=TrafficClass.BATCH,
            base_model="Gemma-4-31B-FP8 (OSI Apache-2.0, 2x HA + 2x Audit)",
            licence="Apache-2.0",
            gpu=GPU_H100_80GB,
            tp_degree=1,
            min_ha_replicas=4,  # 2x coding extraction HA + 2x batch-invariant audit/canary
            target_utilisation=0.75,
            weights_gb_decimal=30.7,
            kv_bytes_per_token=65_536,
            prefill_tok_s_per_replica=18_500.0,
            decode_tok_s_per_replica=2_850.0,
            lora_adapter_count=2,
            lora_slot_mb_decimal=384.0,
            trust_zone="airgap_clinical_batch",
            workloads=("clinical_coding_extraction", "batch_invariant_audit_replay"),
            fixed_replicas_override=4,  # 4x H100 hard hardware partition (8 GPUs total on node)
        ),
    ]
    return evaluate_fleet_blueprint(
        blueprint_name="Aldermoor Air-Gapped 2-Pool Isolated Clinical Fleet (8x H100)",
        organisation="Aldermoor Health Data GmbH",
        pools=pools,
        workloads=workloads,
        monthly_standby_usd=0.0,
        monthly_ops_fte_usd=0.0,  # Amortised in clinical platform CapEx/OpEx
        self_hosted_audio_replaced=True,
    )
