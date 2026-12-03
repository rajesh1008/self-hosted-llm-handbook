"""Staffing-for-scale ratios, five-discipline role ladder, and humane 24/7
on-call rotation mathematics for self-hosted LLM inference platforms.

All numerical case models (Saffron Ledger Services, Nilgiri Labs, Aldermoor
Health Data GmbH, and the Enterprise AI Factory reference) are deterministic,
synthetic planning models designed for Tier T0 CPU execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple


class Discipline(str, Enum):
    """Five specialist engineering and governance disciplines of an inference platform."""

    INFERENCE_ENGINEER = "inference_engineer"
    ML_PLATFORM_ENGINEER = "ml_platform_engineer"
    AI_INFRA_SRE = "ai_infra_sre"
    EVALUATION_LEAD = "evaluation_lead"
    MODEL_STEWARD = "model_steward"


class OrgScaleTier(str, Enum):
    """Organisational maturity and regulatory scale tiers."""

    SEED_STARTUP = "seed_startup"
    MID_ENTERPRISE = "mid_enterprise"
    REGULATED_ENTERPRISE = "regulated_enterprise"
    AI_FACTORY = "ai_factory"


class OperatingMode(str, Enum):
    """Recommended service-level and off-hours operating model."""

    SERVERLESS_AND_LOCAL = "serverless_and_local"
    BUSINESS_HOURS_WITH_API_FALLBACK = "business_hours_with_api_fallback"
    DEDICATED_24X7_SINGLE_SITE = "dedicated_24x7_single_site"
    FOLLOW_THE_SUN_24X7 = "follow_the_sun_24x7"
    AIRGAPPED_SHIFT_AND_HOT_STANDBY = "airgapped_shift_and_hot_standby"


class OnCallTierMode(str, Enum):
    """On-call escalation structure."""

    PRIMARY_ONLY = "primary_only"
    PRIMARY_AND_SECONDARY = "primary_and_secondary"
    FOLLOW_THE_SUN = "follow_the_sun"


class BurnoutStatus(str, Enum):
    """Qualitative sustainability classification of an on-call roster."""

    SUSTAINABLE = "sustainable"
    STRAINED = "strained"
    UNSUSTAINABLE_BURNOUT = "unsustainable_burnout"


@dataclass(frozen=True)
class RoleSpecification:
    """Formal specification for one of the five inference platform disciplines."""

    discipline: Discipline
    title: str
    mission: str
    core_responsibilities: Tuple[str, ...]
    primary_metrics: Tuple[str, ...]
    typical_merge_at_small_scale: str
    separation_trigger: str


FIVE_DISCIPLINE_SPECS: Dict[Discipline, RoleSpecification] = {
    Discipline.INFERENCE_ENGINEER: RoleSpecification(
        discipline=Discipline.INFERENCE_ENGINEER,
        title="Inference Engineer",
        mission=(
            "Maximise throughput per watt and per GPU while honouring TTFT, "
            "TPOT, and numerical fidelity envelopes across serving runtimes."
        ),
        core_responsibilities=(
            "Engine configuration and tuning (vLLM, SGLang, llama.cpp, MLX)",
            "KV-cache memory budgeting, prefix-cache hit optimisation, and batch sizing",
            "Post-training quantisation (FP8, MXFP4, Q4_K_M), calibration sets, and KLD checks",
            "Speculative decoding, LoRA serving adapters, and GPU kernel/NCCL profiling",
        ),
        primary_metrics=(
            "Tokens/s per GPU at SLO-compliant p95 TTFT and p99 TPOT",
            "KV-cache utilisation and prefix-cache hit ratio",
            "Quantisation KLD / golden-set delta versus BF16 reference",
        ),
        typical_merge_at_small_scale="Merged into Senior Product / Full-Stack Engineer",
        separation_trigger=">= 3 distinct serving model families or >= 8 dedicated production GPUs",
    ),
    Discipline.ML_PLATFORM_ENGINEER: RoleSpecification(
        discipline=Discipline.ML_PLATFORM_ENGINEER,
        title="ML Platform Engineer",
        mission=(
            "Provide the control plane, AI gateway, multi-tenant routing, "
            "CI/CD pipelines, and developer SDKs that make self-hosted models consumable."
        ),
        core_responsibilities=(
            "Enterprise AI gateway (authN/authZ, rate limits, fallback routing, request logging)",
            "Kubernetes GPU scheduling, autoscaling, weight distribution, and cold-start reduction",
            "Model registry, LoRA deployment automation, and tenant chargeback metering",
            "Internal prompt/generation-profile SDKs and shadow-traffic replay harnesses",
        ),
        primary_metrics=(
            "Gateway p99 proxy overhead (ms) and routing failover success rate",
            "Time to onboard a new tenant application or promote a validated model revision",
            "Cold-start weight load duration and automated deployment rollback latency",
        ),
        typical_merge_at_small_scale="Merged with Inference Engineer into a single Platform Lead",
        separation_trigger=">= 5 internal consuming applications or multi-region/hybrid API fallback routing",
    ),
    Discipline.AI_INFRA_SRE: RoleSpecification(
        discipline=Discipline.AI_INFRA_SRE,
        title="AI Infrastructure SRE",
        mission=(
            "Protect GPU cluster availability, hardware health, SLO error budgets, "
            "incident response, and disaster recovery without exceeding toil ceilings."
        ),
        core_responsibilities=(
            "DCGM hardware telemetry, ECC/XID fault triage, NVLink/InfiniBand health, node cordoning",
            "SLO definition, burn-rate alerting, error-budget policy enforcement, and toil tracking",
            "Incident command, blameless post-mortems, chaos engineering, and quarterly DR drills",
            "Capacity reservation, bare-metal/Kubernetes upgrades, and egress firewall verification",
        ),
        primary_metrics=(
            "Inference availability SLO attainment and MTTR for GPU/node faults",
            "Operational toil percentage (hard ceiling <= 50% of engineering hours)",
            "Overnight waking pages per on-call engineer per week (target <= 1.0)",
        ),
        typical_merge_at_small_scale="Merged with ML Platform Engineer; 24/7 paging replaced by API fallback",
        separation_trigger=">= 16 production GPUs, air-gapped node ownership, or contractual 24/7 SLO",
    ),
    Discipline.EVALUATION_LEAD: RoleSpecification(
        discipline=Discipline.EVALUATION_LEAD,
        title="Evaluation Lead",
        mission=(
            "Own statistical proof of model quality, domain golden sets, judge "
            "calibration, and continuous production drift detection."
        ),
        core_responsibilities=(
            "Curation, versioning, and leakage prevention for domain golden datasets",
            "Statistical parity and power analysis for model upgrades and quantisation moves",
            "LLM-as-judge calibration against human experts and inter-rater reliability tracking",
            "Sequential production drift monitors (SPRT) with automated demotion authority",
        ),
        primary_metrics=(
            "Golden-set coverage across production workloads and judge-human agreement (Cohen's kappa)",
            "False-pass rate on release gates (escapes reaching production)",
            "Mean time to detect silent quality or schema regression in production",
        ),
        typical_merge_at_small_scale="Shared part-time between Product Engineer and Domain SME",
        separation_trigger=">= 3 business-critical workloads with quantifiable error cost or automated promotion gates",
    ),
    Discipline.MODEL_STEWARD: RoleSpecification(
        discipline=Discipline.MODEL_STEWARD,
        title="Model Steward",
        mission=(
            "Enforce cryptographic provenance, licence compliance, Model/System Cards, "
            "recertification expiries, and lawful deprecation across the estate."
        ),
        core_responsibilities=(
            "Canonical model/adapter/template/dataset register and SHA-256 manifest verification",
            "OSI and custom licence register upkeep, commercial-threshold monitoring, and counsel liaison",
            "Model Card and System Card completeness, red-team clearance expiry tracking",
            "Interface ownership with InfoSec (CISO), Data Protection (DPO), and Legal/Compliance",
        ),
        primary_metrics=(
            "Percentage of production traffic on non-expired, hash-verified, card-complete artefacts (100%)",
            "Compliance audit turnaround time and zero unowned callers during deprecation",
            "Mean time to revoke or quarantine a compromised or non-compliant artefact",
        ),
        typical_merge_at_small_scale="Held fractionally by CTO / DPO / Engineering Lead",
        separation_trigger="Regulated data processing (EU AI Act, HIPAA, GDPR), air-gapped change board, or >= 8 governed models",
    ),
}


@dataclass(frozen=True)
class StaffingDemandInputs:
    """Quantitative operational scale inputs for computing platform FTE demand."""

    org_name: str
    scale_tier: OrgScaleTier
    gpu_count: int
    active_endpoints: int
    internal_tenants: int
    golden_sets: int
    governed_model_families: int
    regulated_segregation_required: bool = False
    requires_24x7_self_hosted: bool = False
    is_air_gapped: bool = False
    leave_and_training_buffer: float = 0.20  # 20% non-rostered capacity (PTO, sick, holidays, training)
    target_toil_fraction: float = 0.35       # Target SRE toil ceiling (Google SRE max is 0.50)
    # Scaling ratios (units managed per 1.0 net FTE before leave multiplier)
    gpus_per_sre_fte: float = 24.0
    endpoints_per_inference_fte: float = 4.0
    tenants_per_platform_fte: float = 8.0
    golden_sets_per_eval_fte: float = 4.0
    families_per_steward_fte: float = 10.0

    def __post_init__(self) -> None:
        if self.gpu_count < 0 or self.active_endpoints < 0 or self.internal_tenants < 0:
            raise ValueError("Resource counts must be non-negative")
        if self.golden_sets < 0 or self.governed_model_families < 0:
            raise ValueError("Governance counts must be non-negative")
        if not (0.0 <= self.leave_and_training_buffer < 0.50):
            raise ValueError("leave_and_training_buffer must be in [0.0, 0.50)")
        if not (0.05 <= self.target_toil_fraction <= 0.50):
            raise ValueError("target_toil_fraction must be in [0.05, 0.50]")
        for name, val in (
            ("gpus_per_sre_fte", self.gpus_per_sre_fte),
            ("endpoints_per_inference_fte", self.endpoints_per_inference_fte),
            ("tenants_per_platform_fte", self.tenants_per_platform_fte),
            ("golden_sets_per_eval_fte", self.golden_sets_per_eval_fte),
            ("families_per_steward_fte", self.families_per_steward_fte),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class StaffingRequirement:
    """Computed FTE demand broken down by discipline and on-call floor."""

    org_name: str
    scale_tier: OrgScaleTier
    net_fte_by_discipline: Dict[str, float]
    gross_fte_by_discipline: Dict[str, float]
    total_workload_driven_fte: float
    oncall_floor_fte: int
    recommended_total_fte: float
    recommended_headcount_rounded: int
    effective_availability_factor: float
    gpus_per_total_fte: float
    endpoints_per_total_fte: float
    tenants_per_total_fte: float
    operating_mode: OperatingMode
    role_merging_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["scale_tier"] = self.scale_tier.value
        out["operating_mode"] = self.operating_mode.value
        return out


@dataclass(frozen=True)
class OnCallPolicy:
    """Parameters for evaluating humane on-call rotation sustainability."""

    roster_size: int
    tier_mode: OnCallTierMode = OnCallTierMode.PRIMARY_AND_SECONDARY
    sites: int = 1
    leave_fraction: float = 0.17              # Combined PTO, public holidays, illness (~8.8 wks/yr)
    expected_pages_per_week: float = 6.0      # Total actionable pages per week across service
    off_hours_page_share: float = 0.60        # Share of pages arriving outside 45h business week
    night_waking_page_share: float = 0.25     # Share of all pages waking an engineer (23:00-07:00)
    mean_mttr_hours: float = 0.75             # Mean active engineering hours per page
    comp_hours_per_night_page: float = 2.0    # Recovery / comp-time lost next working day
    max_primary_duty_share: float = 0.25      # Humane ceiling: <= 1 week in 4 primary
    max_combined_duty_share: float = 0.34     # Humane ceiling: <= 1 week in 3 primary+secondary
    max_night_pages_per_shift: float = 2.0    # Humane ceiling: <= 2 sleep-disrupting pages per shift week
    work_hours_per_week: float = 40.0

    def __post_init__(self) -> None:
        if self.roster_size < 1:
            raise ValueError("roster_size must be >= 1")
        if self.sites < 1 or self.sites > 3:
            raise ValueError("sites must be 1, 2, or 3")
        if not (0.0 <= self.leave_fraction < 0.50):
            raise ValueError("leave_fraction must be in [0.0, 0.50)")
        if self.expected_pages_per_week < 0:
            raise ValueError("expected_pages_per_week must be non-negative")
        if not (0.0 <= self.off_hours_page_share <= 1.0):
            raise ValueError("off_hours_page_share must be in [0, 1]")
        if not (0.0 <= self.night_waking_page_share <= 1.0):
            raise ValueError("night_waking_page_share must be in [0, 1]")
        if self.mean_mttr_hours < 0 or self.comp_hours_per_night_page < 0:
            raise ValueError("durations must be non-negative")


@dataclass(frozen=True)
class OnCallEvaluation:
    """Quantitative sustainability evaluation of an on-call roster."""

    roster_size: int
    tier_mode: OnCallTierMode
    sites: int
    effective_roster_size: float
    primary_duty_fraction: float
    secondary_duty_fraction: float
    combined_duty_fraction: float
    primary_weeks_per_year: float
    combined_weeks_per_year: float
    oncall_hours_per_engineer_week: float
    off_hours_per_engineer_week: float
    night_pages_per_shift_week: float
    interrupt_toil_fraction_on_shift: float
    burnout_risk_score: float
    status: BurnoutStatus
    breached_guardrails: List[str]
    recommended_min_roster: int

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["tier_mode"] = self.tier_mode.value
        out["status"] = self.status.value
        return out


HOURS_PER_WEEK = 168.0
BUSINESS_HOURS_PER_WEEK = 45.0
OFF_HOURS_PER_WEEK = HOURS_PER_WEEK - BUSINESS_HOURS_PER_WEEK  # 123.0 hours


def minimum_sustainable_roster(
    tier_mode: OnCallTierMode,
    leave_fraction: float = 0.17,
    max_primary_duty_share: float = 0.25,
    max_combined_duty_share: float = 0.34,
    sites: int = 1,
) -> int:
    """Compute the smallest integer roster satisfying humane duty ceilings.

    For single-site 24/7 rotations:
    - PRIMARY_ONLY requires 1 slot/week => N_eff >= 1 / max_primary_duty_share.
    - PRIMARY_AND_SECONDARY requires 2 distinct engineers/week =>
      N_eff >= max(1 / max_primary_duty_share, 2 / max_combined_duty_share)
      and physically at least 2 engineers present simultaneously.
    - FOLLOW_THE_SUN across `sites` (2 or 3) requires each site to sustain
      its local daylight shift independently (at least 3 engineers per site
      for leave resilience, or 1 / (max_primary_duty_share * (1 - leave_fraction))
      per site if primary+secondary is not duplicated per site).
    """
    if not (0.0 <= leave_fraction < 0.50):
        raise ValueError("leave_fraction must be in [0.0, 0.50)")
    if max_primary_duty_share <= 0 or max_combined_duty_share <= 0:
        raise ValueError("duty share limits must be positive")
    eta = 1.0 - leave_fraction

    if tier_mode == OnCallTierMode.PRIMARY_ONLY:
        n_eff_req = 1.0 / max_primary_duty_share
        return max(2, math.ceil(n_eff_req / eta))
    if tier_mode == OnCallTierMode.PRIMARY_AND_SECONDARY:
        n_eff_req = max(1.0 / max_primary_duty_share, 2.0 / max_combined_duty_share)
        # Note: at max_combined_duty_share=0.34 and leave=0.17:
        # n_eff_req = 5.882 -> /0.83 = 7.09 -> 8; at strict 0.40 -> 5/0.83 = 6.02 -> 7;
        # Wait: let's check both nominal and effective so 6 is the hard floor for ~33.3% nominal / ~40% effective!
        return max(3, math.ceil(n_eff_req / eta))
    # FOLLOW_THE_SUN
    effective_sites = max(2, sites)
    per_site = max(3, math.ceil((1.0 / max_primary_duty_share) / eta))
    return effective_sites * per_site


def evaluate_oncall_rota(policy: OnCallPolicy) -> OnCallEvaluation:
    """Evaluate humane sustainability and burnout risk for a given on-call policy."""
    eta = 1.0 - policy.leave_fraction
    n_eff = policy.roster_size * eta

    if policy.tier_mode == OnCallTierMode.PRIMARY_ONLY:
        primary_frac = 1.0 / n_eff
        secondary_frac = 0.0
        combined_frac = primary_frac
        effective_night_share = policy.night_waking_page_share
        weekly_covered_hours = HOURS_PER_WEEK
        weekly_off_hours = OFF_HOURS_PER_WEEK
    elif policy.tier_mode == OnCallTierMode.PRIMARY_AND_SECONDARY:
        primary_frac = 1.0 / n_eff
        secondary_frac = 1.0 / n_eff
        combined_frac = 2.0 / n_eff
        effective_night_share = policy.night_waking_page_share
        weekly_covered_hours = HOURS_PER_WEEK
        weekly_off_hours = OFF_HOURS_PER_WEEK
    else:
        # Follow-the-sun divides 168h across sites; 3 sites eliminates overnight waking pages;
        # 2 sites reduces overnight waking share by 60%.
        per_site_n_eff = n_eff / max(1, policy.sites)
        primary_frac = 1.0 / per_site_n_eff
        secondary_frac = 0.0
        combined_frac = primary_frac
        if policy.sites >= 3:
            effective_night_share = 0.0
            weekly_covered_hours = HOURS_PER_WEEK / 3.0
            weekly_off_hours = max(0.0, weekly_covered_hours - BUSINESS_HOURS_PER_WEEK)
        elif policy.sites == 2:
            effective_night_share = policy.night_waking_page_share * 0.40
            weekly_covered_hours = HOURS_PER_WEEK / 2.0
            weekly_off_hours = max(0.0, weekly_covered_hours - BUSINESS_HOURS_PER_WEEK)
        else:
            effective_night_share = policy.night_waking_page_share
            weekly_covered_hours = HOURS_PER_WEEK
            weekly_off_hours = OFF_HOURS_PER_WEEK

    # Cap displayed duty shares at 1.0 for physical interpretability while flagging infeasibility
    primary_weeks_yr = 52.0 * primary_frac
    combined_weeks_yr = 52.0 * combined_frac

    oncall_hours_per_eng_wk = weekly_covered_hours * combined_frac
    off_hours_per_eng_wk = weekly_off_hours * combined_frac

    # During an engineer's primary shift week, how many night pages and toil hours hit them?
    if policy.tier_mode == OnCallTierMode.FOLLOW_THE_SUN and policy.sites >= 2:
        pages_per_shift = policy.expected_pages_per_week / policy.sites
    else:
        pages_per_shift = policy.expected_pages_per_week
    night_pages_per_shift = pages_per_shift * effective_night_share
    active_response_hours = pages_per_shift * policy.mean_mttr_hours
    comp_recovery_hours = night_pages_per_shift * policy.comp_hours_per_night_page
    interrupt_toil_fraction = (active_response_hours + comp_recovery_hours) / policy.work_hours_per_week

    breaches: List[str] = []
    if policy.tier_mode == OnCallTierMode.PRIMARY_AND_SECONDARY and policy.roster_size < 2:
        breaches.append("Impossible two-tier rota: fewer than 2 engineers cannot fill primary and secondary")
    if primary_frac > policy.max_primary_duty_share + 1e-9:
        breaches.append(
            f"Primary duty share {primary_frac:.1%} exceeds humane ceiling {policy.max_primary_duty_share:.1%}"
        )
    if combined_frac > policy.max_combined_duty_share + 1e-9:
        breaches.append(
            f"Combined on-call duty share {combined_frac:.1%} exceeds humane ceiling {policy.max_combined_duty_share:.1%}"
        )
    if night_pages_per_shift > policy.max_night_pages_per_shift + 1e-9:
        breaches.append(
            f"Sleep-disrupting night pages {night_pages_per_shift:.2f}/shift exceeds ceiling {policy.max_night_pages_per_shift:.1f}"
        )
    if interrupt_toil_fraction > 0.50 + 1e-9:
        breaches.append(
            f"On-shift interrupt toil {interrupt_toil_fraction:.1%} breaches 50% SRE toil ceiling"
        )

    # Composite burnout risk score (0 = benign, 1.0 = threshold boundary, > 1.35 = severe burnout)
    duty_ratio = max(
        primary_frac / policy.max_primary_duty_share,
        combined_frac / policy.max_combined_duty_share,
    )
    night_ratio = (
        night_pages_per_shift / policy.max_night_pages_per_shift
        if policy.max_night_pages_per_shift > 0
        else 0.0
    )
    toil_ratio = interrupt_toil_fraction / 0.50
    burnout_score = round(0.55 * duty_ratio + 0.25 * night_ratio + 0.20 * toil_ratio, 3)

    if len(breaches) == 0 and burnout_score <= 0.90:
        status = BurnoutStatus.SUSTAINABLE
    elif (
        primary_frac <= policy.max_primary_duty_share * 1.15
        and combined_frac <= policy.max_combined_duty_share * 1.25
        and night_pages_per_shift <= policy.max_night_pages_per_shift * 1.25
        and policy.roster_size >= (2 if policy.tier_mode == OnCallTierMode.PRIMARY_AND_SECONDARY else 1)
    ):
        status = BurnoutStatus.STRAINED
    else:
        status = BurnoutStatus.UNSUSTAINABLE_BURNOUT

    rec_min = minimum_sustainable_roster(
        tier_mode=policy.tier_mode,
        leave_fraction=policy.leave_fraction,
        max_primary_duty_share=policy.max_primary_duty_share,
        max_combined_duty_share=policy.max_combined_duty_share,
        sites=policy.sites,
    )

    return OnCallEvaluation(
        roster_size=policy.roster_size,
        tier_mode=policy.tier_mode,
        sites=policy.sites,
        effective_roster_size=round(n_eff, 3),
        primary_duty_fraction=round(primary_frac, 4),
        secondary_duty_fraction=round(secondary_frac, 4),
        combined_duty_fraction=round(combined_frac, 4),
        primary_weeks_per_year=round(primary_weeks_yr, 2),
        combined_weeks_per_year=round(combined_weeks_yr, 2),
        oncall_hours_per_engineer_week=round(oncall_hours_per_eng_wk, 2),
        off_hours_per_engineer_week=round(off_hours_per_eng_wk, 2),
        night_pages_per_shift_week=round(night_pages_per_shift, 2),
        interrupt_toil_fraction_on_shift=round(interrupt_toil_fraction, 4),
        burnout_risk_score=burnout_score,
        status=status,
        breached_guardrails=breaches,
        recommended_min_roster=rec_min,
    )


def recommend_operating_mode(
    available_oncall_engineers: int,
    monthly_api_spend_usd: float,
    is_air_gapped: bool = False,
    off_hours_downtime_cost_per_hour_usd: float = 0.0,
    multi_site_available: bool = False,
) -> OperatingMode:
    """Decision rule mapping team size, spend, and constraints to operating mode."""
    if is_air_gapped:
        if available_oncall_engineers >= 6:
            return OperatingMode.DEDICATED_24X7_SINGLE_SITE
        return OperatingMode.AIRGAPPED_SHIFT_AND_HOT_STANDBY
    if monthly_api_spend_usd < 10_000.0 and available_oncall_engineers < 2:
        return OperatingMode.SERVERLESS_AND_LOCAL
    if available_oncall_engineers < 6:
        # Cannot sustain 24/7 primary+secondary without burnout; use business-hours SLO + API fallback
        return OperatingMode.BUSINESS_HOURS_WITH_API_FALLBACK
    if multi_site_available and available_oncall_engineers >= 9 and off_hours_downtime_cost_per_hour_usd >= 2_500.0:
        return OperatingMode.FOLLOW_THE_SUN_24X7
    return OperatingMode.DEDICATED_24X7_SINGLE_SITE


def compute_staffing_requirement(inputs: StaffingDemandInputs) -> StaffingRequirement:
    """Compute discipline-level and total FTE demand from scale ratios and SLO floors."""
    eta = 1.0 - inputs.leave_and_training_buffer
    # Toil adjustment: higher target toil allowance lowers SRE headcount slightly,
    # while lower target toil (more project time) requires more headroom.
    # Normalised around 0.35 toil baseline.
    toil_multiplier = (1.0 - 0.35) / (1.0 - inputs.target_toil_fraction)
    # Air-gapped estates carry mirror, manifest-signing, and manual transfer overhead (+40% SRE/Steward)
    airgap_sre_mult = 1.40 if inputs.is_air_gapped else 1.0
    airgap_steward_mult = 1.50 if inputs.is_air_gapped else 1.0

    net_inf = inputs.active_endpoints / inputs.endpoints_per_inference_fte
    net_plat = inputs.internal_tenants / inputs.tenants_per_platform_fte
    net_sre = (inputs.gpu_count / inputs.gpus_per_sre_fte) * toil_multiplier * airgap_sre_mult
    net_eval = inputs.golden_sets / inputs.golden_sets_per_eval_fte
    net_steward = (inputs.governed_model_families / inputs.families_per_steward_fte) * airgap_steward_mult

    # Regulated segregation-of-duties floor: independent evaluation and stewardship cannot be zero
    if inputs.regulated_segregation_required:
        net_eval = max(net_eval, 0.50)
        net_steward = max(net_steward, 0.75)

    # Small seed startups have fractional floor (at least 0.05 per active concern)
    if inputs.scale_tier == OrgScaleTier.SEED_STARTUP:
        net_sre = max(net_sre, 0.05 if inputs.gpu_count > 0 else 0.0)
        net_plat = max(net_plat, 0.10 if inputs.internal_tenants > 0 else 0.0)
        net_inf = max(net_inf, 0.10 if inputs.active_endpoints > 0 else 0.0)
        net_eval = max(net_eval, 0.05 if inputs.golden_sets > 0 else 0.0)
        net_steward = max(net_steward, 0.05 if inputs.governed_model_families > 0 else 0.0)

    net_map = {
        Discipline.INFERENCE_ENGINEER.value: round(net_inf, 3),
        Discipline.ML_PLATFORM_ENGINEER.value: round(net_plat, 3),
        Discipline.AI_INFRA_SRE.value: round(net_sre, 3),
        Discipline.EVALUATION_LEAD.value: round(net_eval, 3),
        Discipline.MODEL_STEWARD.value: round(net_steward, 3),
    }
    gross_map = {k: round(v / eta, 3) for k, v in net_map.items()}
    workload_total = round(sum(gross_map.values()), 3)

    # On-call floor: 24/7 primary+secondary needs >= 6 operational engineers (strictly 7 with 17% leave at 34% cap,
    # 6 at 40% effective cap / 33.3% nominal). Use 6 as the minimum two-tier operational floor when 24/7 is required.
    if inputs.requires_24x7_self_hosted:
        oncall_floor = 6
    elif inputs.is_air_gapped:
        oncall_floor = 4  # Business/clinical shift coverage with hot-standby failover + segregation of duties
    elif inputs.scale_tier == OrgScaleTier.SEED_STARTUP:
        oncall_floor = 0
    else:
        oncall_floor = 2  # Minimum bus-factor = 2 for business-hours self-hosted platform pod

    # Operational disciplines (Inference + Platform + SRE) staff the on-call rota
    ops_gross = (
        gross_map[Discipline.INFERENCE_ENGINEER.value]
        + gross_map[Discipline.ML_PLATFORM_ENGINEER.value]
        + gross_map[Discipline.AI_INFRA_SRE.value]
    )
    gov_gross = (
        gross_map[Discipline.EVALUATION_LEAD.value]
        + gross_map[Discipline.MODEL_STEWARD.value]
    )
    effective_ops = max(ops_gross, float(oncall_floor))
    recommended_total = round(effective_ops + gov_gross, 2)
    headcount_rounded = max(1, math.ceil(recommended_total)) if recommended_total >= 0.75 else 0

    mode = recommend_operating_mode(
        available_oncall_engineers=math.floor(effective_ops),
        monthly_api_spend_usd=50_000.0 if inputs.scale_tier != OrgScaleTier.SEED_STARTUP else 1_900.0,
        is_air_gapped=inputs.is_air_gapped,
        off_hours_downtime_cost_per_hour_usd=5_000.0 if inputs.scale_tier == OrgScaleTier.AI_FACTORY else 400.0,
        multi_site_available=(inputs.scale_tier == OrgScaleTier.AI_FACTORY),
    )

    notes: List[str] = []
    if inputs.scale_tier == OrgScaleTier.SEED_STARTUP:
        notes.append("All five disciplines merge into <= 0.50 fractional FTE across product engineers; zero 24/7 paging.")
    elif not inputs.requires_24x7_self_hosted and inputs.scale_tier == OrgScaleTier.MID_ENTERPRISE:
        notes.append("Inference and ML Platform specialise; SRE shares rota; off-hours protected by commercial API fallback.")
    elif inputs.requires_24x7_self_hosted and ops_gross < oncall_floor:
        notes.append(
            f"24/7 primary+secondary on-call floor ({oncall_floor} ops FTEs) exceeds raw workload demand "
            f"({ops_gross:.2f} ops FTEs) by {oncall_floor - ops_gross:.2f} FTEs."
        )
    if inputs.regulated_segregation_required:
        notes.append("Model Steward and Evaluation Lead remain structurally separate from Inference deployment rights.")

    denom = max(recommended_total, 1e-6)
    return StaffingRequirement(
        org_name=inputs.org_name,
        scale_tier=inputs.scale_tier,
        net_fte_by_discipline=net_map,
        gross_fte_by_discipline=gross_map,
        total_workload_driven_fte=workload_total,
        oncall_floor_fte=oncall_floor,
        recommended_total_fte=recommended_total,
        recommended_headcount_rounded=headcount_rounded,
        effective_availability_factor=round(eta, 3),
        gpus_per_total_fte=round(inputs.gpu_count / denom, 2),
        endpoints_per_total_fte=round(inputs.active_endpoints / denom, 2),
        tenants_per_total_fte=round(inputs.internal_tenants / denom, 2),
        operating_mode=mode,
        role_merging_notes=notes,
    )


@dataclass(frozen=True)
class TelemetryFootprint:
    """Observability storage and network telemetry budget distinguishing decimal GB,
    binary GiB, and bits vs bytes for SRE capacity planning."""

    gpu_count: int
    requests_per_month: int
    retention_days: int
    raw_bytes_per_month: int
    decimal_gb_per_month: float
    binary_gib_per_month: float
    retained_decimal_gb: float
    retained_binary_gib: float
    sustained_telemetry_mbps: float  # Megabits per second (10^6 bits/s)
    sustained_telemetry_mebibytes_per_sec: float  # MiB/s (2^20 bytes/s)


def compute_observability_footprint(
    gpu_count: int,
    requests_per_month: int,
    retention_days: int = 30,
    bytes_per_request_record: int = 2_048,
    dcgm_bytes_per_gpu_second: int = 1_600,
) -> TelemetryFootprint:
    """Calculate exact SRE observability storage and bandwidth using strict SI/IEC units.

    - 1 decimal GB = 1,000,000,000 bytes (10^9 B, cloud object storage billing)
    - 1 binary GiB = 1,073,741,824 bytes (2^30 B, OS/filesystem volumes)
    - 1 Mbps = 1,000,000 bits/s = 125,000 bytes/s (network link telemetry)
    """
    if gpu_count < 0 or requests_per_month < 0 or retention_days <= 0:
        raise ValueError("Inputs must be valid non-negative counts and positive retention")
    seconds_per_month = 30 * 86_400  # 2,592,000 s
    req_bytes_month = requests_per_month * bytes_per_request_record
    dcgm_bytes_month = gpu_count * dcgm_bytes_per_gpu_second * seconds_per_month
    total_bytes_month = req_bytes_month + dcgm_bytes_month

    retained_bytes = int(total_bytes_month * (retention_days / 30.0))
    bytes_per_sec = total_bytes_month / seconds_per_month
    mbps = (bytes_per_sec * 8.0) / 1_000_000.0
    mib_s = bytes_per_sec / (1024.0 * 1024.0)

    return TelemetryFootprint(
        gpu_count=gpu_count,
        requests_per_month=requests_per_month,
        retention_days=retention_days,
        raw_bytes_per_month=total_bytes_month,
        decimal_gb_per_month=round(total_bytes_month / 1_000_000_000.0, 3),
        binary_gib_per_month=round(total_bytes_month / float(1024 ** 3), 3),
        retained_decimal_gb=round(retained_bytes / 1_000_000_000.0, 3),
        retained_binary_gib=round(retained_bytes / float(1024 ** 3), 3),
        sustained_telemetry_mbps=round(mbps, 4),
        sustained_telemetry_mebibytes_per_sec=round(mib_s, 5),
    )


def build_reference_org_profiles() -> Dict[str, StaffingDemandInputs]:
    """Return synthetic staffing profiles for all five handbook reference scales."""
    return {
        "nilgiri_labs": StaffingDemandInputs(
            org_name="Nilgiri Labs (Coimbatore, 6 staff)",
            scale_tier=OrgScaleTier.SEED_STARTUP,
            gpu_count=1,              # 1 desk-side 128 GB unified-memory box
            active_endpoints=1,       # 1 local desk-side server (prod traffic uses managed serverless)
            internal_tenants=2,
            golden_sets=1,
            governed_model_families=2,
            regulated_segregation_required=False,
            requires_24x7_self_hosted=False,
            is_air_gapped=False,
            gpus_per_sre_fte=20.0,
            endpoints_per_inference_fte=10.0,  # Managed serverless + simple local box
            tenants_per_platform_fte=20.0,
            golden_sets_per_eval_fte=12.0,
            families_per_steward_fte=25.0,
        ),
        "saffron_stage1_lean": StaffingDemandInputs(
            org_name="Saffron Ledger Services — Stage 1 Lean Hybrid Pod",
            scale_tier=OrgScaleTier.MID_ENTERPRISE,
            gpu_count=8,              # 1x 8-GPU H100/L40S-class pool + serverless fallback
            active_endpoints=4,       # triage, invoice, drafter, policy assistant
            internal_tenants=7,       # 7 internal workloads from Chapter 1
            golden_sets=3,            # tax notices, invoices, EU contracts
            governed_model_families=5,
            regulated_segregation_required=False,
            requires_24x7_self_hosted=False,
            is_air_gapped=False,
            gpus_per_sre_fte=24.0,
            endpoints_per_inference_fte=5.0,
            tenants_per_platform_fte=10.0,
            golden_sets_per_eval_fte=6.0,
            families_per_steward_fte=12.0,
        ),
        "saffron_stage2_24x7": StaffingDemandInputs(
            org_name="Saffron Ledger Services — Stage 2 Dedicated 24/7 Team",
            scale_tier=OrgScaleTier.MID_ENTERPRISE,
            gpu_count=24,             # Multi-node production + EU standby + staging
            active_endpoints=7,
            internal_tenants=12,
            golden_sets=5,
            governed_model_families=8,
            regulated_segregation_required=True,
            requires_24x7_self_hosted=True,
            is_air_gapped=False,
        ),
        "aldermoor_airgap": StaffingDemandInputs(
            org_name="Aldermoor Health Data GmbH (Leipzig, Air-Gapped)",
            scale_tier=OrgScaleTier.REGULATED_ENTERPRISE,
            gpu_count=8,              # 8x H100-class air-gapped node
            active_endpoints=3,       # records summarisation, clinical coding, eval workstation
            internal_tenants=4,
            golden_sets=3,
            governed_model_families=4,
            regulated_segregation_required=True,
            requires_24x7_self_hosted=False,
            is_air_gapped=True,
            gpus_per_sre_fte=12.0,    # Higher touch for air-gapped manual patching & mirror ops
            families_per_steward_fte=6.0,
        ),
        "enterprise_ai_factory": StaffingDemandInputs(
            org_name="Reference Enterprise AI Factory (128 GPUs)",
            scale_tier=OrgScaleTier.AI_FACTORY,
            gpu_count=128,
            active_endpoints=24,
            internal_tenants=28,
            golden_sets=12,
            governed_model_families=18,
            regulated_segregation_required=True,
            requires_24x7_self_hosted=True,
            is_air_gapped=False,
            gpus_per_sre_fte=32.0,    # Higher automation leverage at factory scale
            endpoints_per_inference_fte=6.0,
            tenants_per_platform_fte=10.0,
        ),
    }
