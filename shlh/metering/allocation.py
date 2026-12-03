"""Blueprint §14 #11: Shared-GPU Allocation & Chargeback Engine.

Models a shared 8x H100 (80 GB HBM3 each) production inference cluster serving
four heterogeneous internal Saffron Ledger Services tenants and compares three
cost-allocation methods:
  1. Pure token share
  2. GPU-seconds / KV-weighted compute share
  3. Reserved-capacity + elastic burst share

All hardware cost figures and tenant volumes are synthetic/fictional case
assumptions derived from the Saffron Ledger Services case ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

INR_PER_USD = 90.0  # Case-ledger planning exchange rate (synthetic)
SECONDS_PER_MONTH_30D = 30 * 24 * 3600  # 2,592,000 s (720 h)


@dataclass(frozen=True)
class ClusterSpec:
    """Physical and financial specification of a shared GPU inference cluster."""

    name: str
    gpu_count: int
    gpus_per_replica: int
    hbm_gib_usable_per_gpu: float  # Binary GiB usable after ECC/driver reserve
    model_weights_gib_per_replica: float
    runtime_overhead_gib_per_replica: float
    effective_hbm_bw_gb_s_per_replica: float  # Decimal GB/s effective decode BW
    prefill_tok_s_per_replica: float  # Base uncached prefill throughput (tok/s)
    quad_attention_alpha: float  # Attention slowdown factor per 32,768 ctx tokens
    kv_bytes_per_token: int  # Exact KV-cache bytes per token across all layers

    # Monthly fully loaded cluster cost breakdown (USD, synthetic)
    monthly_compute_hardware_usd: float
    monthly_colo_power_net_usd: float
    monthly_platform_obs_usd: float
    monthly_ops_fte_usd: float

    # Reserved vs elastic burst pool split (fraction of total cluster GPUs)
    reserved_pool_gpus: float
    kv_weight_alpha: float = 0.50  # Weight on compute GPU-s; (1-alpha) on KV-GiB-s

    def __post_init__(self) -> None:
        if self.gpu_count <= 0 or self.gpus_per_replica <= 0:
            raise ValueError("GPU counts must be positive.")
        if self.gpu_count % self.gpus_per_replica != 0:
            raise ValueError("gpu_count must be divisible by gpus_per_replica.")
        if not (0.0 <= self.kv_weight_alpha <= 1.0):
            raise ValueError("kv_weight_alpha must lie in [0, 1].")
        if not (0.0 < self.reserved_pool_gpus <= self.gpu_count):
            raise ValueError("reserved_pool_gpus must lie in (0, gpu_count].")

    @property
    def replica_count(self) -> int:
        return self.gpu_count // self.gpus_per_replica

    @property
    def replica_kv_pool_gib(self) -> float:
        """Usable binary GiB for KV cache on one replica."""
        total = self.gpus_per_replica * self.hbm_gib_usable_per_gpu
        kv = total - self.model_weights_gib_per_replica - self.runtime_overhead_gib_per_replica
        if kv <= 0:
            raise ValueError("Model weights + overhead exceed replica HBM capacity.")
        return kv

    @property
    def cluster_kv_pool_gib(self) -> float:
        return self.replica_count * self.replica_kv_pool_gib

    @property
    def monthly_total_cost_usd(self) -> float:
        return (
            self.monthly_compute_hardware_usd
            + self.monthly_colo_power_net_usd
            + self.monthly_platform_obs_usd
            + self.monthly_ops_fte_usd
        )

    @property
    def reserved_pool_cost_usd(self) -> float:
        return self.monthly_total_cost_usd * (self.reserved_pool_gpus / self.gpu_count)

    @property
    def burst_pool_cost_usd(self) -> float:
        return self.monthly_total_cost_usd - self.reserved_pool_cost_usd

    @property
    def monthly_available_gpu_seconds(self) -> float:
        return float(self.gpu_count * SECONDS_PER_MONTH_30D)


@dataclass(frozen=True)
class TenantProfile:
    """Workload and capacity profile for one internal tenant sharing the cluster."""

    tenant_id: str
    business_unit: str
    cost_centre: str
    workload: str
    monthly_requests: int
    mean_prompt_tokens: float
    mean_cached_prefix_tokens: float
    mean_visible_output_tokens: float
    mean_reasoning_output_tokens: float
    effective_batch_concurrency: float  # Mean active decode batch size on replica
    reserved_gpus: float  # Committed SLO headroom share (sum <= reserved_pool_gpus)
    peak_to_mean_burst_multiplier: float  # Peak surge factor (e.g., 2.2x month-end)
    burst_activity_fraction: float  # Fraction of monthly compute occurring in burst windows
    standalone_min_gpus: float  # Minimum dedicated GPUs needed if tenant ran alone
    business_unit_outcome_label: str  # CFO KPI denominator (e.g. "1,000 invoices")
    business_unit_outcome_divisor: float  # e.g., 1000.0 for per-1k invoices, 1.0 per contract

    def __post_init__(self) -> None:
        if self.monthly_requests < 0:
            raise ValueError("monthly_requests must be non-negative.")
        if self.mean_cached_prefix_tokens > self.mean_prompt_tokens:
            raise ValueError("mean_cached_prefix_tokens cannot exceed mean_prompt_tokens.")
        if self.effective_batch_concurrency <= 0:
            raise ValueError("effective_batch_concurrency must be positive.")
        if self.reserved_gpus < 0:
            raise ValueError("reserved_gpus must be non-negative.")
        if not (0.0 <= self.burst_activity_fraction <= 1.0):
            raise ValueError("burst_activity_fraction must lie in [0, 1].")
        if self.peak_to_mean_burst_multiplier < 1.0:
            raise ValueError("peak_to_mean_burst_multiplier must be >= 1.0.")

    @property
    def mean_uncached_prompt_tokens(self) -> float:
        return self.mean_prompt_tokens - self.mean_cached_prefix_tokens

    @property
    def mean_total_output_tokens(self) -> float:
        return self.mean_visible_output_tokens + self.mean_reasoning_output_tokens

    @property
    def mean_total_tokens(self) -> float:
        return self.mean_prompt_tokens + self.mean_total_output_tokens

    @property
    def monthly_total_tokens(self) -> float:
        return self.monthly_requests * self.mean_total_tokens

    @property
    def monthly_prompt_tokens(self) -> float:
        return self.monthly_requests * self.mean_prompt_tokens

    @property
    def monthly_output_tokens(self) -> float:
        return self.monthly_requests * self.mean_total_output_tokens


@dataclass(frozen=True)
class TenantPhysicalMetrics:
    """First-principles physical resource consumption derived for one tenant."""

    tenant_id: str
    business_unit: str
    cost_centre: str
    workload: str
    monthly_requests: int
    monthly_total_tokens: float
    monthly_uncached_prompt_tokens: float
    monthly_output_tokens: float
    mean_kv_gib_per_request: float
    kv_pool_share_per_request: float
    prefill_ms_per_request: float
    decode_rate_tok_s_per_seq: float
    decode_ms_per_request: float
    dominant_decode_share: float
    compute_gpu_seconds_per_request: float
    monthly_compute_gpu_seconds: float
    monthly_kv_gib_seconds: float
    monthly_burst_weighted_units: float
    gpu_seconds_per_million_tokens: float
    kv_gib_seconds_per_million_tokens: float


@dataclass(frozen=True)
class TenantChargeComparison:
    """Side-by-side monthly chargeback across all three Blueprint §14 #11 methods."""

    tenant_id: str
    business_unit: str
    cost_centre: str
    workload: str

    # Method 1: Pure token share
    token_share_pct: float
    token_method_usd: float

    # Method 2: GPU-seconds / KV-weighted compute share
    compute_gpu_s_share_pct: float
    kv_gib_s_share_pct: float
    kv_weighted_share_pct: float
    kv_weighted_method_usd: float

    # Method 3: Reserved-capacity + burst share
    reserved_component_usd: float
    burst_component_usd: float
    reserved_burst_share_pct: float
    reserved_burst_method_usd: float

    # Cross-subsidy diagnostics (Method 1 vs Method 2 truth baseline)
    token_vs_kv_delta_usd: float  # Positive = overcharged by naive token billing
    token_vs_kv_delta_inr: float
    token_vs_kv_distortion_pct: float

    # Cross-subsidy diagnostics (Method 1 vs Method 3 chosen policy)
    token_vs_rb_delta_usd: float
    token_vs_rb_delta_inr: float

    # Cooperative game-theory stand-alone cost test
    standalone_cost_usd: float
    passes_standalone_test_m1: bool
    passes_standalone_test_m2: bool
    passes_standalone_test_m3: bool

    # Effective unit rates under chosen Method 3
    effective_usd_per_mtok_m1: float
    effective_usd_per_mtok_m2: float
    effective_usd_per_mtok_m3: float
    cost_per_business_outcome_usd_m3: float
    cost_per_business_outcome_inr_m3: float
    business_unit_outcome_label: str


@dataclass(frozen=True)
class AllocationAnalysis:
    """Complete Blueprint §14 #11 analysis across a cluster and its tenants."""

    cluster: ClusterSpec
    physical: tuple[TenantPhysicalMetrics, ...]
    comparisons: tuple[TenantChargeComparison, ...]
    total_monthly_tokens: float
    total_compute_gpu_seconds: float
    total_kv_gib_seconds: float
    mean_cluster_utilisation_pct: float
    total_cross_subsidy_m1_vs_m2_usd: float  # Sum of positive overcharges (half L1)
    total_cross_subsidy_m1_vs_m3_usd: float
    max_distortion_ratio_m1_vs_m2: float  # Max(M1/M2) / Min(M1/M2)


def default_saffron_cluster() -> ClusterSpec:
    """Saffron Ledger Services shared 8x H100 80 GB cluster (synthetic)."""
    return ClusterSpec(
        name="saffron-prod-h100x8-pune-01",
        gpu_count=8,
        gpus_per_replica=4,  # Two TP=4 replicas serving 70B-class FP8 weights
        hbm_gib_usable_per_gpu=79.1,  # 80 GB nominal HBM3 -> 79.1 GiB usable
        model_weights_gib_per_replica=72.0,  # ~70.6B FP8 weights + scales
        runtime_overhead_gib_per_replica=24.4,  # Activations, CUDA graphs, workspace
        effective_hbm_bw_gb_s_per_replica=8710.0,  # 4 x 3350 GB/s x 0.65 eff
        prefill_tok_s_per_replica=14000.0,  # Sustained TP4 uncached prefill tok/s
        quad_attention_alpha=0.45,  # O(L^2) prefill slowdown per 32k ctx
        kv_bytes_per_token=327680,  # 2 * 80 layers * 8 kv_heads * 128 dim * 2 B = 320 KiB/tok
        monthly_compute_hardware_usd=24000.0,  # Amortised/leased 8x H100 SXM5 node
        monthly_colo_power_net_usd=2800.0,  # 10.2 kW rack power, cooling, InfiniBand/NIC
        monthly_platform_obs_usd=1200.0,  # Gateway, Prometheus/ClickHouse metering, storage
        monthly_ops_fte_usd=4000.0,  # ~1.41 loaded FTE inference/FinOps operations
        reserved_pool_gpus=6.0,  # 75% reserved for BU SLOs; 2.0 GPUs (25%) elastic burst
        kv_weight_alpha=0.50,  # 50% compute GPU-s + 50% KV-cache GiB-s
    )


def default_saffron_tenants() -> tuple[TenantProfile, ...]:
    """Four heterogeneous internal Saffron Ledger tenants (synthetic case ledger).

    Parameters align with the Saffron Ledger Services October 2026 workload
    inventory in 00-plan/case-ledger.md (with 12% staging evaluation replay
    included in Knowledge Assistant, total 201,600 monthly requests).
    """
    return (
        TenantProfile(
            tenant_id="ap_invoice_ops",
            business_unit="Accounts Payable Operations",
            cost_centre="CC-2100",
            workload="invoice_extraction",
            monthly_requests=1_200_000,
            mean_prompt_tokens=1800.0,
            mean_cached_prefix_tokens=420.0,  # 600 prefix * 70% hit
            mean_visible_output_tokens=220.0,
            mean_reasoning_output_tokens=0.0,
            effective_batch_concurrency=64.0,
            reserved_gpus=1.00,
            peak_to_mean_burst_multiplier=1.25,
            burst_activity_fraction=0.12,
            standalone_min_gpus=2.0,
            business_unit_outcome_label="1,000 invoices extracted",
            business_unit_outcome_divisor=1000.0,
        ),
        TenantProfile(
            tenant_id="tax_triage",
            business_unit="Tax Advisory & Filing",
            cost_centre="CC-2200",
            workload="tax_notice_triage",
            monthly_requests=400_000,
            mean_prompt_tokens=1100.0,
            mean_cached_prefix_tokens=300.0,  # 500 prefix * 60% hit
            mean_visible_output_tokens=30.0,
            mean_reasoning_output_tokens=650.0,  # Hidden reasoning on by default
            effective_batch_concurrency=48.0,
            reserved_gpus=1.00,
            peak_to_mean_burst_multiplier=2.20,  # Case-ledger month-end spike day 25-31
            burst_activity_fraction=0.45,
            standalone_min_gpus=2.0,
            business_unit_outcome_label="1,000 tax notices triaged",
            business_unit_outcome_divisor=1000.0,
        ),
        TenantProfile(
            tenant_id="legal_contracts",
            business_unit="Legal & Contract Assurance",
            cost_centre="CC-3100",
            workload="contract_review",
            monthly_requests=6_000,
            mean_prompt_tokens=38000.0,
            mean_cached_prefix_tokens=600.0,  # 2,000 prefix * 30% hit
            mean_visible_output_tokens=2500.0,
            mean_reasoning_output_tokens=4000.0,
            effective_batch_concurrency=10.0,  # KV-capacity capped on TP4
            reserved_gpus=1.75,
            peak_to_mean_burst_multiplier=1.60,
            burst_activity_fraction=0.25,
            standalone_min_gpus=4.0,  # Needs full TP4 replica for 70B FP8 + long-ctx KV
            business_unit_outcome_label="contract reviewed",
            business_unit_outcome_divisor=1.0,
        ),
        TenantProfile(
            tenant_id="client_advisory",
            business_unit="Client Advisory & Research",
            cost_centre="CC-3200",
            workload="knowledge_assistant",
            monthly_requests=201_600,  # 180k prod + 12% staging eval replay
            mean_prompt_tokens=9000.0,
            mean_cached_prefix_tokens=1750.0,  # 3,500 prefix * 50% hit
            mean_visible_output_tokens=450.0,
            mean_reasoning_output_tokens=800.0,
            effective_batch_concurrency=24.0,
            reserved_gpus=2.25,
            peak_to_mean_burst_multiplier=1.40,
            burst_activity_fraction=0.18,
            standalone_min_gpus=4.0,
            business_unit_outcome_label="1,000 advisory answers",
            business_unit_outcome_divisor=1000.0,
        ),
    )


def derive_tenant_physics(
    cluster: ClusterSpec,
    tenant: TenantProfile,
) -> TenantPhysicalMetrics:
    """Derive exact prefill, decode, KV-cache, and GPU-second metrics from first principles."""
    gib_div = float(1024 ** 3)
    gb_per_gib = gib_div / 1e9  # 1.073741824 decimal GB per binary GiB

    # Mean active sequence length during decode: prompt + half of generated output
    mean_active_tokens = tenant.mean_prompt_tokens + 0.5 * tenant.mean_total_output_tokens
    mean_kv_gib = (mean_active_tokens * cluster.kv_bytes_per_token) / gib_div
    kv_pool_share = min(1.0, mean_kv_gib / cluster.replica_kv_pool_gib)

    # Prefill time (ms) on one replica, including quadratic attention overhead
    quad_factor = 1.0 + cluster.quad_attention_alpha * (tenant.mean_prompt_tokens / 32768.0)
    prefill_s = (tenant.mean_uncached_prompt_tokens / cluster.prefill_tok_s_per_replica) * quad_factor
    prefill_ms = prefill_s * 1000.0

    # Memory-bandwidth roofline for batched decode step on one replica (decimal GB / GB/s)
    weights_gb = cluster.model_weights_gib_per_replica * gb_per_gib
    kv_batch_gb = tenant.effective_batch_concurrency * mean_kv_gib * gb_per_gib
    step_time_s = (weights_gb + kv_batch_gb) / cluster.effective_hbm_bw_gb_s_per_replica
    decode_rate_tok_s = 1.0 / step_time_s
    decode_s = tenant.mean_total_output_tokens / decode_rate_tok_s
    decode_ms = decode_s * 1000.0

    # Dominant resource share during decode: max(KV HBM fraction, compute slot fraction)
    slot_share = 1.0 / tenant.effective_batch_concurrency
    dominant_decode_share = max(kv_pool_share, slot_share)

    # Compute GPU-seconds per request (replica GPUs * active time * resource share)
    prefill_gpu_s = cluster.gpus_per_replica * prefill_s
    decode_gpu_s = cluster.gpus_per_replica * decode_s * dominant_decode_share
    compute_gpu_s_per_req = prefill_gpu_s + decode_gpu_s

    monthly_compute_gpu_s = tenant.monthly_requests * compute_gpu_s_per_req

    # KV-cache memory-time integral (binary GiB-seconds) across prefill + decode dwell
    # During prefill KV grows linearly (~0.5 * mean_kv_gib); during decode holds mean_kv_gib.
    kv_gib_s_per_req = mean_kv_gib * (0.5 * prefill_s + decode_s)
    monthly_kv_gib_s = tenant.monthly_requests * kv_gib_s_per_req

    # Burst-weighted demand: burst activity multiplied by peak-to-mean surge pressure
    # Combines KV-weighted normalized work occurring inside peak/burst windows.
    burst_units = (
        monthly_compute_gpu_s
        * tenant.burst_activity_fraction
        * tenant.peak_to_mean_burst_multiplier
    )

    mtok = tenant.monthly_total_tokens / 1e6
    gpu_s_per_mtok = (monthly_compute_gpu_s / mtok) if mtok > 0 else 0.0
    kv_gib_s_per_mtok = (monthly_kv_gib_s / mtok) if mtok > 0 else 0.0

    return TenantPhysicalMetrics(
        tenant_id=tenant.tenant_id,
        business_unit=tenant.business_unit,
        cost_centre=tenant.cost_centre,
        workload=tenant.workload,
        monthly_requests=tenant.monthly_requests,
        monthly_total_tokens=tenant.monthly_total_tokens,
        monthly_uncached_prompt_tokens=tenant.monthly_requests * tenant.mean_uncached_prompt_tokens,
        monthly_output_tokens=tenant.monthly_output_tokens,
        mean_kv_gib_per_request=mean_kv_gib,
        kv_pool_share_per_request=kv_pool_share,
        prefill_ms_per_request=prefill_ms,
        decode_rate_tok_s_per_seq=decode_rate_tok_s,
        decode_ms_per_request=decode_ms,
        dominant_decode_share=dominant_decode_share,
        compute_gpu_seconds_per_request=compute_gpu_s_per_req,
        monthly_compute_gpu_seconds=monthly_compute_gpu_s,
        monthly_kv_gib_seconds=monthly_kv_gib_s,
        monthly_burst_weighted_units=burst_units,
        gpu_seconds_per_million_tokens=gpu_s_per_mtok,
        kv_gib_seconds_per_million_tokens=kv_gib_s_per_mtok,
    )


def allocate_cluster_costs(
    cluster: ClusterSpec,
    tenants: Sequence[TenantProfile],
    *,
    inr_per_usd: float = INR_PER_USD,
) -> AllocationAnalysis:
    """Allocate shared cluster cost across tenants under all three methods.

    Method 1 (Pure Token Share):
        C_{1,i} = C_total * (T_i / sum_j T_j)

    Method 2 (GPU-Seconds / KV-Weighted Compute Share):
        w_i = alpha * (G_i / sum_j G_j) + (1 - alpha) * (K_i / sum_j K_j)
        C_{2,i} = C_total * w_i
      where G_i is monthly dominant-resource compute GPU-seconds and K_i is
      monthly KV-cache occupancy in binary GiB-seconds.

    Method 3 (Reserved-Capacity + Elastic Burst Share):
        C_{3,i} = C_reserved * (R_i / sum_j R_j) + C_burst * (B_i / sum_j B_j)
      where R_i is tenant reserved GPU commitment and B_i is burst-window
      peak-weighted compute draw.
    """
    if not tenants:
        raise ValueError("At least one tenant is required.")

    total_reserved = sum(t.reserved_gpus for t in tenants)
    if total_reserved <= 0:
        raise ValueError("Sum of tenant reserved_gpus must be positive.")
    if total_reserved > cluster.reserved_pool_gpus + 1e-9:
        raise ValueError(
            f"Sum of tenant reserved_gpus ({total_reserved:.2f}) exceeds "
            f"cluster reserved_pool_gpus ({cluster.reserved_pool_gpus:.2f})."
        )

    physics = tuple(derive_tenant_physics(cluster, t) for t in tenants)
    total_tokens = sum(p.monthly_total_tokens for p in physics)
    total_gpu_s = sum(p.monthly_compute_gpu_seconds for p in physics)
    total_kv_s = sum(p.monthly_kv_gib_seconds for p in physics)
    total_burst = sum(p.monthly_burst_weighted_units for p in physics)

    if total_tokens <= 0 or total_gpu_s <= 0 or total_kv_s <= 0:
        raise ValueError("Aggregate tenant consumption must be strictly positive.")

    c_total = cluster.monthly_total_cost_usd
    c_reserved = cluster.reserved_pool_cost_usd
    c_burst = cluster.burst_pool_cost_usd
    cost_per_gpu = c_total / cluster.gpu_count
    alpha = cluster.kv_weight_alpha

    comparisons: list[TenantChargeComparison] = []
    ratios_m1_m2: list[float] = []

    for t, p in zip(tenants, physics):
        # Method 1: Pure token share
        s_tok = p.monthly_total_tokens / total_tokens
        m1_usd = c_total * s_tok

        # Method 2: KV-weighted compute share
        s_gpu = p.monthly_compute_gpu_seconds / total_gpu_s
        s_kv = p.monthly_kv_gib_seconds / total_kv_s
        s_m2 = alpha * s_gpu + (1.0 - alpha) * s_kv
        m2_usd = c_total * s_m2

        # Method 3: Reserved + Elastic Burst
        res_usd = c_reserved * (t.reserved_gpus / total_reserved)
        burst_share = (p.monthly_burst_weighted_units / total_burst) if total_burst > 0 else (1.0 / len(tenants))
        burst_usd = c_burst * burst_share
        m3_usd = res_usd + burst_usd
        s_m3 = m3_usd / c_total

        delta_12 = m1_usd - m2_usd
        dist_12_pct = (100.0 * delta_12 / m2_usd) if m2_usd > 0 else 0.0
        delta_13 = m1_usd - m3_usd
        ratios_m1_m2.append(m1_usd / m2_usd)

        # Stand-alone cost test: minimum dedicated GPU slice + proportional ops
        standalone_usd = t.standalone_min_gpus * cost_per_gpu

        mtok = p.monthly_total_tokens / 1e6
        outcomes = t.monthly_requests / t.business_unit_outcome_divisor
        outcome_usd_m3 = (m3_usd / outcomes) if outcomes > 0 else 0.0

        comparisons.append(
            TenantChargeComparison(
                tenant_id=t.tenant_id,
                business_unit=t.business_unit,
                cost_centre=t.cost_centre,
                workload=t.workload,
                token_share_pct=100.0 * s_tok,
                token_method_usd=m1_usd,
                compute_gpu_s_share_pct=100.0 * s_gpu,
                kv_gib_s_share_pct=100.0 * s_kv,
                kv_weighted_share_pct=100.0 * s_m2,
                kv_weighted_method_usd=m2_usd,
                reserved_component_usd=res_usd,
                burst_component_usd=burst_usd,
                reserved_burst_share_pct=100.0 * s_m3,
                reserved_burst_method_usd=m3_usd,
                token_vs_kv_delta_usd=delta_12,
                token_vs_kv_delta_inr=delta_12 * inr_per_usd,
                token_vs_kv_distortion_pct=dist_12_pct,
                token_vs_rb_delta_usd=delta_13,
                token_vs_rb_delta_inr=delta_13 * inr_per_usd,
                standalone_cost_usd=standalone_usd,
                passes_standalone_test_m1=(m1_usd <= standalone_usd + 1e-6),
                passes_standalone_test_m2=(m2_usd <= standalone_usd + 1e-6),
                passes_standalone_test_m3=(m3_usd <= standalone_usd + 1e-6),
                effective_usd_per_mtok_m1=m1_usd / mtok,
                effective_usd_per_mtok_m2=m2_usd / mtok,
                effective_usd_per_mtok_m3=m3_usd / mtok,
                cost_per_business_outcome_usd_m3=outcome_usd_m3,
                cost_per_business_outcome_inr_m3=outcome_usd_m3 * inr_per_usd,
                business_unit_outcome_label=t.business_unit_outcome_label,
            )
        )

    total_subsidy_12 = sum(max(0.0, c.token_vs_kv_delta_usd) for c in comparisons)
    total_subsidy_13 = sum(max(0.0, c.token_vs_rb_delta_usd) for c in comparisons)
    max_ratio = max(ratios_m1_m2) / min(ratios_m1_m2)
    mean_util = 100.0 * total_gpu_s / cluster.monthly_available_gpu_seconds

    return AllocationAnalysis(
        cluster=cluster,
        physical=physics,
        comparisons=tuple(comparisons),
        total_monthly_tokens=total_tokens,
        total_compute_gpu_seconds=total_gpu_s,
        total_kv_gib_seconds=total_kv_s,
        mean_cluster_utilisation_pct=mean_util,
        total_cross_subsidy_m1_vs_m2_usd=total_subsidy_12,
        total_cross_subsidy_m1_vs_m3_usd=total_subsidy_13,
        max_distortion_ratio_m1_vs_m2=max_ratio,
    )
