"""Four-level GPU utilisation hierarchy and automated waste reclamation engine.

Distinguishes:
  Level 1: Wall-clock allocation utilisation (U_alloc)
  Level 2: Streaming-multiprocessor active duty cycle (U_sm)
  Level 3: HBM memory-bandwidth utilisation (U_hbm)
  Level 4: SLO-compliant goodput utilisation (U_good) and goodput tokens per GPU-dollar

Also provides deterministic reclamation rules for idle endpoints, zombie notebooks,
and over-provisioned MIG slices while honouring HA/sovereignty standby exemptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

HOURS_PER_MONTH: float = 720.0
BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB: int = 10**9

# H100 SXM5 80 GB (decimal GB = 80e9 B; binary GiB = 80 * 10^9 / 2^30 = 74.506 GiB;
# NVIDIA H100 80 GB HBM3 physically has 80 GiB = 85.9 GB -> note NVIDIA reports 80 GB
# binary-aligned HBM3 = 81,559 MiB ≈ 79.65 GiB usable VRAM in nvidia-smi).
# Planning MIG profiles for H100 80 GB class (synthetic planning table):
H100_MIG_PROFILES: tuple[tuple[str, float, float], ...] = (
    # (profile_name, usable_vram_gib, fraction_of_gpu)
    ("1g.10gb", 9.75, 1.0 / 7.0),
    ("2g.20gb", 19.50, 2.0 / 7.0),
    ("3g.40gb", 39.25, 3.0 / 7.0),
    ("4g.40gb", 39.25, 4.0 / 7.0),
    ("7g.80gb", 79.65, 1.0),
)


@dataclass(frozen=True)
class UtilisationSnapshot:
    """Four-level utilisation measurement for one serving pool or endpoint."""

    name: str
    gpu_count: float
    hourly_rate_usd: float  # all-in rate per GPU-hour (compute + storage + network share)
    allocated_gpu_hours: float  # wall-clock GPU-hours assigned in period
    contracted_gpu_hours: float  # total paid GPU-hours in period
    sm_active_ratio: float  # [0, 1] DCGM SM active duty cycle while allocated
    hbm_achieved_gbps: float  # decimal GB/s achieved during active cycles
    hbm_peak_gbps: float  # decimal GB/s hardware ceiling (e.g., 3350 GB/s H100 SXM5)
    total_tokens_per_s: float  # raw generated + prefill-equivalent tokens/s per GPU
    goodput_tokens_per_s: float  # SLO-compliant, non-retried, non-truncated tokens/s per GPU
    slo_ceiling_tokens_per_s: float  # max sustainable goodput tokens/s per GPU at SLO knee

    def __post_init__(self) -> None:
        if self.gpu_count <= 0:
            raise ValueError("gpu_count must be positive")
        if self.hourly_rate_usd <= 0:
            raise ValueError("hourly_rate_usd must be positive")
        if self.contracted_gpu_hours <= 0:
            raise ValueError("contracted_gpu_hours must be positive")
        if not (0.0 <= self.allocated_gpu_hours <= self.contracted_gpu_hours * 1.0001):
            raise ValueError("allocated_gpu_hours must lie within [0, contracted_gpu_hours]")
        if not (0.0 <= self.sm_active_ratio <= 1.0):
            raise ValueError("sm_active_ratio must be in [0, 1]")
        if self.hbm_peak_gbps <= 0 or self.hbm_achieved_gbps < 0:
            raise ValueError("hbm bandwidth values must be non-negative with positive peak")
        if self.slo_ceiling_tokens_per_s <= 0:
            raise ValueError("slo_ceiling_tokens_per_s must be positive")
        if self.goodput_tokens_per_s < 0 or self.total_tokens_per_s < 0:
            raise ValueError("token rates must be non-negative")
        if self.goodput_tokens_per_s > self.total_tokens_per_s + 1e-9:
            raise ValueError("goodput_tokens_per_s cannot exceed total_tokens_per_s")

    @property
    def u_alloc(self) -> float:
        """Level 1: Wall-clock allocation utilisation."""
        return min(1.0, self.allocated_gpu_hours / self.contracted_gpu_hours)

    @property
    def u_sm(self) -> float:
        """Level 2: Effective SM active duty cycle over contracted wall-clock time."""
        return self.u_alloc * self.sm_active_ratio

    @property
    def u_hbm(self) -> float:
        """Level 3: HBM memory-bandwidth utilisation during active execution (capped at 1)."""
        return min(1.0, self.hbm_achieved_gbps / self.hbm_peak_gbps)

    @property
    def u_hbm_effective(self) -> float:
        """Wall-clock-weighted HBM bandwidth utilisation over contracted hours."""
        return self.u_sm * self.u_hbm

    @property
    def slo_yield(self) -> float:
        """Fraction of raw tokens that are SLO-compliant goodput."""
        if self.total_tokens_per_s == 0.0:
            return 0.0
        return self.goodput_tokens_per_s / self.total_tokens_per_s

    @property
    def u_good(self) -> float:
        """Level 4: SLO-compliant goodput utilisation relative to contracted capacity."""
        active_good_ratio = min(1.0, self.goodput_tokens_per_s / self.slo_ceiling_tokens_per_s)
        return self.u_alloc * active_good_ratio

    @property
    def regime(self) -> str:
        """Classify dominant hardware regime from SM vs HBM utilisation."""
        if self.sm_active_ratio < 0.05:
            return "idle_or_underloaded"
        if self.u_hbm >= 0.55 and self.sm_active_ratio < 0.60:
            return "memory_bandwidth_bound_decode"
        if self.sm_active_ratio >= 0.65 and self.u_hbm < 0.50:
            return "compute_bound_prefill"
        if self.sm_active_ratio >= 0.65 and self.u_hbm >= 0.55:
            return "balanced_saturated"
        return "latency_or_batch_starved"

    @property
    def period_cost_usd(self) -> float:
        """Total paid spend in the observation period (USD)."""
        return self.contracted_gpu_hours * self.hourly_rate_usd

    @property
    def period_goodput_mtok(self) -> float:
        """Total SLO-compliant goodput million-tokens delivered over the period."""
        return (self.goodput_tokens_per_s * 3600.0 * self.allocated_gpu_hours) / 1_000_000.0

    @property
    def goodput_mtok_per_usd(self) -> float:
        """Goodput efficiency: million SLO-compliant tokens per GPU-dollar."""
        if self.period_cost_usd <= 0:
            return 0.0
        return self.period_goodput_mtok / self.period_cost_usd

    @property
    def usd_per_mtok_goodput(self) -> float:
        """Unit cost per 1M SLO-compliant goodput tokens (USD)."""
        if self.period_goodput_mtok <= 0:
            return float("inf")
        return self.period_cost_usd / self.period_goodput_mtok

    @property
    def theoretical_min_usd_per_mtok(self) -> float:
        """Theoretical floor unit cost at 100% goodput utilisation (USD/Mtok)."""
        ceiling_mtok_per_gpu_hr = (self.slo_ceiling_tokens_per_s * 3600.0) / 1_000_000.0
        return self.hourly_rate_usd / ceiling_mtok_per_gpu_hr

    def stranded_spend_breakdown(self) -> dict[str, float]:
        """Decompose period spend (USD) into productive goodput vs stranded stages."""
        total = self.period_cost_usd
        unallocated_usd = total * (1.0 - self.u_alloc)
        # Among allocated spend, split into productive goodput, non-SLO/retry waste, and headroom/starvation
        allocated_usd = total * self.u_alloc
        raw_ratio = min(1.0, self.total_tokens_per_s / self.slo_ceiling_tokens_per_s)
        good_ratio = min(1.0, self.goodput_tokens_per_s / self.slo_ceiling_tokens_per_s)
        productive_usd = allocated_usd * good_ratio
        slo_waste_usd = allocated_usd * max(0.0, raw_ratio - good_ratio)
        idle_or_batch_starved_usd = allocated_usd * max(0.0, 1.0 - raw_ratio)
        return {
            "total_usd": round(total, 2),
            "productive_goodput_usd": round(productive_usd, 2),
            "unallocated_reserve_usd": round(unallocated_usd, 2),
            "idle_or_batch_starved_usd": round(idle_or_batch_starved_usd, 2),
            "slo_and_retry_waste_usd": round(slo_waste_usd, 2),
        }


@dataclass(frozen=True)
class EndpointTelemetry:
    """Fleet-level telemetry record for automated FinOps waste detection."""

    endpoint_id: str
    workload: str
    owner: str
    environment: str  # "prod", "staging", "dev", "research"
    gpu_type: str
    gpu_count: float
    mig_profile: str  # e.g. "7g.80gb", "3g.40gb", "1g.10gb"
    hourly_rate_usd: float  # total hourly rate for this endpoint (all GPUs/slices)
    alloc_util: float  # [0, 1]
    sm_active: float  # [0, 1]
    hbm_bw_util: float  # [0, 1]
    p95_ttft_ms: float
    ttft_slo_ms: float
    p95_tpot_ms: float
    tpot_slo_ms: float
    req_per_min: float
    consecutive_idle_hours: float
    peak_vram_gib: float
    alloc_vram_gib: float
    is_notebook: bool = False
    is_ha_standby: bool = False
    sovereignty_protected: bool = False
    active_training_job: bool = False


@dataclass(frozen=True)
class ReclamationPolicy:
    """Thresholds for automated waste detection and safe reclamation."""

    idle_endpoint_hours: float = 24.0
    idle_req_per_min_max: float = 0.05
    idle_sm_max: float = 0.02
    zombie_notebook_hours: float = 4.0
    zombie_notebook_sm_max: float = 0.01
    mig_vram_ratio_max: float = 0.42
    mig_sm_max: float = 0.28
    mig_hbm_max: float = 0.32
    vram_headroom_multiplier: float = 1.35  # 35% safety headroom for KV burst


@dataclass(frozen=True)
class WasteFinding:
    """Single actionable FinOps waste finding."""

    endpoint_id: str
    workload: str
    owner: str
    category: str  # IDLE_ENDPOINT | ZOMBIE_NOTEBOOK | OVERPROVISIONED_MIG | SLO_BREACH_WASTE | PROTECTED_STANDBY | HEALTHY
    recommended_action: str
    target_mig_profile: str | None
    current_monthly_usd: float
    reclaimable_monthly_usd: float
    reclaimable_gpu_hours_month: float
    confidence: float
    rationale: str


def recommend_mig_profile(peak_vram_gib: float, headroom_multiplier: float = 1.35) -> tuple[str, float]:
    """Select smallest H100 MIG slice that holds peak VRAM with safety headroom."""
    required = peak_vram_gib * headroom_multiplier
    for profile, vram_gib, fraction in H100_MIG_PROFILES:
        if vram_gib >= required:
            return profile, fraction
    return "7g.80gb", 1.0


def evaluate_endpoint_waste(
    ep: EndpointTelemetry,
    policy: ReclamationPolicy | None = None,
    hours_per_month: float = HOURS_PER_MONTH,
) -> WasteFinding:
    """Classify a single endpoint against FinOps waste and safety rules."""
    pol = policy or ReclamationPolicy()
    monthly_usd = ep.hourly_rate_usd * hours_per_month

    # Safety rule 1: Protect regulatory exit standbys and HA failover pools
    if ep.is_ha_standby or ep.sovereignty_protected:
        return WasteFinding(
            endpoint_id=ep.endpoint_id,
            workload=ep.workload,
            owner=ep.owner,
            category="PROTECTED_STANDBY",
            recommended_action="exempt_from_auto_reclamation",
            target_mig_profile=None,
            current_monthly_usd=round(monthly_usd, 2),
            reclaimable_monthly_usd=0.0,
            reclaimable_gpu_hours_month=0.0,
            confidence=1.0,
            rationale=(
                "Protected HA or regulatory exit standby; excluded from idle reaping "
                "to preserve contractual continuity SLA."
            ),
        )

    # Rule 2: Zombie notebook detection (interactive sessions left attached to GPUs)
    if (
        ep.is_notebook
        and not ep.active_training_job
        and ep.consecutive_idle_hours >= pol.zombie_notebook_hours
        and ep.sm_active <= pol.zombie_notebook_sm_max
    ):
        return WasteFinding(
            endpoint_id=ep.endpoint_id,
            workload=ep.workload,
            owner=ep.owner,
            category="ZOMBIE_NOTEBOOK",
            recommended_action="snapshot_volume_and_reclaim_gpu",
            target_mig_profile=None,
            current_monthly_usd=round(monthly_usd, 2),
            reclaimable_monthly_usd=round(monthly_usd, 2),
            reclaimable_gpu_hours_month=round(ep.gpu_count * hours_per_month, 2),
            confidence=0.96,
            rationale=(
                f"Interactive notebook idle for {ep.consecutive_idle_hours:.1f} h with "
                f"SM active {ep.sm_active:.1%}; auto-checkpoint and release {ep.gpu_count:g} GPU(s)."
            ),
        )

    # Rule 3: Idle serving endpoint (staging/dev or abandoned prod shadow)
    if (
        ep.consecutive_idle_hours >= pol.idle_endpoint_hours
        and ep.req_per_min <= pol.idle_req_per_min_max
        and ep.sm_active <= pol.idle_sm_max
    ):
        # Retain 5% cost allowance for warm container image / snapshot storage
        reclaim_frac = 0.95
        return WasteFinding(
            endpoint_id=ep.endpoint_id,
            workload=ep.workload,
            owner=ep.owner,
            category="IDLE_ENDPOINT",
            recommended_action="scale_to_zero_with_warm_artifact_cache",
            target_mig_profile=None,
            current_monthly_usd=round(monthly_usd, 2),
            reclaimable_monthly_usd=round(monthly_usd * reclaim_frac, 2),
            reclaimable_gpu_hours_month=round(ep.gpu_count * hours_per_month * reclaim_frac, 2),
            confidence=0.93,
            rationale=(
                f"Endpoint averaged {ep.req_per_min:.3f} req/min over {ep.consecutive_idle_hours:.1f} idle hours "
                f"(SM {ep.sm_active:.1%}); scale to zero and keep weights cached on NVMe."
            ),
        )

    # Rule 4: SLO breach waste (burning GPU-dollars while failing TTFT or TPOT targets)
    ttft_breach = ep.p95_ttft_ms > ep.ttft_slo_ms
    tpot_breach = ep.p95_tpot_ms > ep.tpot_slo_ms
    if ttft_breach or tpot_breach:
        return WasteFinding(
            endpoint_id=ep.endpoint_id,
            workload=ep.workload,
            owner=ep.owner,
            category="SLO_BREACH_WASTE",
            recommended_action="do_not_downsize_optimise_prefill_or_scale_out",
            target_mig_profile=None,
            current_monthly_usd=round(monthly_usd, 2),
            reclaimable_monthly_usd=0.0,
            reclaimable_gpu_hours_month=0.0,
            confidence=0.90,
            rationale=(
                f"Endpoint breaches SLO (p95 TTFT {ep.p95_ttft_ms:.0f}/{ep.ttft_slo_ms:.0f} ms, "
                f"TPOT {ep.p95_tpot_ms:.1f}/{ep.tpot_slo_ms:.1f} ms); downsizing blocked until goodput recovers."
            ),
        )

    # Rule 5: Over-provisioned GPU / MIG slice
    vram_ratio = ep.peak_vram_gib / max(ep.alloc_vram_gib, 1e-6)
    if (
        vram_ratio <= pol.mig_vram_ratio_max
        and ep.sm_active <= pol.mig_sm_max
        and ep.hbm_bw_util <= pol.mig_hbm_max
    ):
        target_profile, target_frac = recommend_mig_profile(
            ep.peak_vram_gib / max(ep.gpu_count, 1.0), pol.vram_headroom_multiplier
        )
        current_frac = next((f for p, _, f in H100_MIG_PROFILES if p == ep.mig_profile), 1.0)
        if target_frac < current_frac - 1e-6:
            saved_frac = (current_frac - target_frac) / current_frac
            return WasteFinding(
                endpoint_id=ep.endpoint_id,
                workload=ep.workload,
                owner=ep.owner,
                category="OVERPROVISIONED_MIG",
                recommended_action=f"rightsize_mig_to_{target_profile}",
                target_mig_profile=target_profile,
                current_monthly_usd=round(monthly_usd, 2),
                reclaimable_monthly_usd=round(monthly_usd * saved_frac, 2),
                reclaimable_gpu_hours_month=round(ep.gpu_count * hours_per_month * saved_frac, 2),
                confidence=0.86,
                rationale=(
                    f"Peak VRAM {ep.peak_vram_gib:.1f}/{ep.alloc_vram_gib:.1f} GiB ({vram_ratio:.1%}), "
                    f"SM {ep.sm_active:.1%}, HBM {ep.hbm_bw_util:.1%}; right-size {ep.mig_profile} -> {target_profile}."
                ),
            )

    return WasteFinding(
        endpoint_id=ep.endpoint_id,
        workload=ep.workload,
        owner=ep.owner,
        category="HEALTHY",
        recommended_action="retain_current_allocation",
        target_mig_profile=None,
        current_monthly_usd=round(monthly_usd, 2),
        reclaimable_monthly_usd=0.0,
        reclaimable_gpu_hours_month=0.0,
        confidence=0.95,
        rationale="Endpoint meets SLO targets with proportionate VRAM, SM, and HBM utilisation.",
    )


@dataclass(frozen=True)
class FleetWasteReport:
    """Aggregated waste detection summary across a GPU estate."""

    findings: tuple[WasteFinding, ...]
    total_monthly_usd: float
    total_reclaimable_usd: float
    total_reclaimable_inr: float
    total_reclaimable_gpu_hours: float
    counts_by_category: dict[str, int] = field(default_factory=dict)


def audit_fleet_waste(
    endpoints: Iterable[EndpointTelemetry],
    policy: ReclamationPolicy | None = None,
    inr_per_usd: float = 90.0,
    hours_per_month: float = HOURS_PER_MONTH,
) -> FleetWasteReport:
    """Run automated waste detection across all endpoints in a fleet."""
    findings = tuple(
        evaluate_endpoint_waste(ep, policy=policy, hours_per_month=hours_per_month)
        for ep in endpoints
    )
    total_monthly = sum(f.current_monthly_usd for f in findings)
    total_reclaim = sum(f.reclaimable_monthly_usd for f in findings)
    total_gpu_hrs = sum(f.reclaimable_gpu_hours_month for f in findings)
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.category] = counts.get(f.category, 0) + 1
    return FleetWasteReport(
        findings=findings,
        total_monthly_usd=round(total_monthly, 2),
        total_reclaimable_usd=round(total_reclaim, 2),
        total_reclaimable_inr=round(total_reclaim * inr_per_usd, 2),
        total_reclaimable_gpu_hours=round(total_gpu_hrs, 2),
        counts_by_category=counts,
    )
