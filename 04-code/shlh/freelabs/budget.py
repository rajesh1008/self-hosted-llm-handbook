"""Spot/per-second budget guardrail, preemption renewal math, idle leakage, and teardown validator.

Unit 27 (Cheap and free laboratories) — Self-Hosted LLM Handbook.
All prices are explicit inputs or labelled illustrative planning assumptions (never live quotes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FreeTierSpec:
    """Illustrative operational constraints for a free hosted GPU notebook tier."""

    provider: str
    gpu_name: str
    gpu_count: int
    vram_gib_per_gpu: float
    max_session_hours: float
    idle_disconnect_minutes: int
    weekly_quota_hours: float | None  # None when dynamic/unspecified
    persistent_disk: bool
    supports_bf16: bool
    supports_fp8: bool


# Illustrative catalog of common free notebook tiers (planning reference, not live SLA).
FREE_TIER_CATALOG: dict[str, FreeTierSpec] = {
    "colab_free_t4": FreeTierSpec(
        provider="Google Colab (Free, illustrative)",
        gpu_name="NVIDIA T4",
        gpu_count=1,
        vram_gib_per_gpu=15.0,  # ~15.0 GiB usable of 16 GiB nominal
        max_session_hours=4.0,  # dynamic; conservative planning cap
        idle_disconnect_minutes=30,
        weekly_quota_hours=None,
        persistent_disk=False,
        supports_bf16=False,
        supports_fp8=False,
    ),
    "kaggle_free_t4x2": FreeTierSpec(
        provider="Kaggle Notebooks (Free, illustrative)",
        gpu_name="NVIDIA T4",
        gpu_count=2,
        vram_gib_per_gpu=15.0,
        max_session_hours=12.0,
        idle_disconnect_minutes=60,
        weekly_quota_hours=30.0,
        persistent_disk=False,
        supports_bf16=False,
        supports_fp8=False,
    ),
    "colab_pro_l4": FreeTierSpec(
        provider="Google Colab Paid Compute Units (L4, illustrative)",
        gpu_name="NVIDIA L4",
        gpu_count=1,
        vram_gib_per_gpu=22.5,  # ~22.5 GiB usable of 24 GiB nominal
        max_session_hours=12.0,
        idle_disconnect_minutes=90,
        weekly_quota_hours=None,
        persistent_disk=False,
        supports_bf16=True,
        supports_fp8=True,
    ),
}


@dataclass(frozen=True)
class BillingModel:
    """Cloud GPU billing rate and granularity."""

    label: str
    hourly_rate_usd: float
    gpu_count: int = 1
    billing_quantum_seconds: int = 1  # 1=per-second, 60=per-minute, 3600=hourly
    minimum_bill_seconds: int = 60
    storage_rate_usd_per_gib_month: float = 0.10
    egress_rate_usd_per_gb: float = 0.09


@dataclass(frozen=True)
class RunCostBreakdown:
    """Exact billed runtime and cost breakdown for a single cloud GPU run."""

    actual_seconds: int
    billed_seconds: int
    compute_cost_usd: float
    storage_cost_usd: float
    egress_cost_usd: float
    total_cost_usd: float
    total_cost_inr: float
    billing_waste_seconds: int
    billing_efficiency: float


@dataclass(frozen=True)
class PreemptionCostReport:
    """Expected completion time and cost under Poisson spot preemption hazard."""

    attempt_seconds: float
    hazard_per_hour: float
    survival_probability: float
    expected_attempts: float
    expected_total_seconds: float
    expected_cost_usd: float
    expected_cost_inr: float
    overhead_multiplier: float


@dataclass(frozen=True)
class BudgetGuardrail:
    """Hard wall-clock TTL and staged budget alarms for a fixed spend cap."""

    budget_inr: float
    budget_usd: float
    fx_inr_per_usd: float
    hourly_burn_usd: float
    max_compute_seconds: int
    safe_ttl_seconds: int  # accounts for safety buffer & teardown margin
    soft_alarm_usd: float
    hard_drain_usd: float
    force_kill_usd: float
    soft_alarm_seconds: int
    hard_drain_seconds: int
    complete_sweeps_possible: int


@dataclass(frozen=True)
class OrphanLeakageReport:
    """Cost leaked by a forgotten GPU instance and/or unattached persistent volume."""

    orphan_gpu_hours: float
    orphan_gpu_cost_usd: float
    orphan_gpu_cost_inr: float
    orphan_volume_gib: float
    orphan_volume_days: float
    orphan_volume_cost_usd: float
    orphan_volume_cost_inr: float
    total_leakage_usd: float
    total_leakage_inr: float
    multiple_of_budget: float | None


@dataclass(frozen=True)
class TeardownConfig:
    """Declarative spend-hygiene and automated teardown specification for a lab run."""

    auto_shutdown_seconds: int
    idle_watchdog_enabled: bool
    idle_gpu_util_threshold_pct: float
    idle_grace_seconds: int
    weights_on_ephemeral_disk: bool
    artifacts_on_persistent_store: bool
    delete_volume_on_termination: bool
    budget_alarm_usd: float
    hard_budget_cap_usd: float
    teardown_trap_registered: bool
    uses_short_lived_token: bool


@dataclass(frozen=True)
class TeardownValidationReport:
    """Result of auditing a TeardownConfig before launching a paid cloud GPU."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    worst_case_compute_usd: float
    worst_case_compute_inr: float


def compute_run_cost(
    *,
    setup_seconds: int,
    model_load_seconds: int,
    experiment_seconds: int,
    teardown_seconds: int,
    billing: BillingModel,
    attached_volume_gib: float = 0.0,
    egress_gb: float = 0.0,
    fx_inr_per_usd: float = 90.0,
) -> RunCostBreakdown:
    """Compute exact compute, storage, and egress cost under a billing quantum."""
    for name, val in (
        ("setup_seconds", setup_seconds),
        ("model_load_seconds", model_load_seconds),
        ("experiment_seconds", experiment_seconds),
        ("teardown_seconds", teardown_seconds),
    ):
        if val < 0:
            raise ValueError(f"{name} must be non-negative.")
    if billing.hourly_rate_usd < 0 or billing.gpu_count <= 0:
        raise ValueError("Invalid billing rate or GPU count.")
    if billing.billing_quantum_seconds <= 0:
        raise ValueError("billing_quantum_seconds must be positive.")

    actual_seconds = setup_seconds + model_load_seconds + experiment_seconds + teardown_seconds
    if actual_seconds == 0:
        billed_seconds = 0
    else:
        quantised = (
            math.ceil(actual_seconds / billing.billing_quantum_seconds)
            * billing.billing_quantum_seconds
        )
        billed_seconds = max(billing.minimum_bill_seconds, quantised)

    compute_usd = (billed_seconds / 3600.0) * billing.hourly_rate_usd * billing.gpu_count
    # 730 hours per average month for block storage prorating
    storage_usd = (
        (billed_seconds / (730.0 * 3600.0))
        * attached_volume_gib
        * billing.storage_rate_usd_per_gib_month
    )
    egress_usd = egress_gb * billing.egress_rate_usd_per_gb
    total_usd = compute_usd + storage_usd + egress_usd
    waste = max(0, billed_seconds - actual_seconds)
    efficiency = (actual_seconds / billed_seconds) if billed_seconds > 0 else 1.0

    return RunCostBreakdown(
        actual_seconds=actual_seconds,
        billed_seconds=billed_seconds,
        compute_cost_usd=round(compute_usd, 6),
        storage_cost_usd=round(storage_usd, 6),
        egress_cost_usd=round(egress_usd, 6),
        total_cost_usd=round(total_usd, 6),
        total_cost_inr=round(total_usd * fx_inr_per_usd, 4),
        billing_waste_seconds=waste,
        billing_efficiency=round(efficiency, 6),
    )


def compute_preemption_expected_cost(
    *,
    attempt_seconds: float,
    hazard_per_hour: float,
    hourly_rate_usd: float,
    gpu_count: int = 1,
    fx_inr_per_usd: float = 90.0,
) -> PreemptionCostReport:
    """Compute exact expected completion time and cost under Poisson spot preemption.

    Renewal formula: for attempt duration D (hours) and constant hazard lambda (1/hour),
    survival probability p = exp(-lambda * D), expected time per attempt is
    E[min(X, D)] = (1 - exp(-lambda * D)) / lambda, and by Wald's identity:
        E[T_complete] = (exp(lambda * D) - 1) / lambda.
    """
    if attempt_seconds <= 0:
        raise ValueError("attempt_seconds must be positive.")
    if hazard_per_hour < 0:
        raise ValueError("hazard_per_hour must be non-negative.")

    d_hours = attempt_seconds / 3600.0
    if hazard_per_hour == 0.0:
        expected_hours = d_hours
        surv = 1.0
        expected_attempts = 1.0
    else:
        lam_d = hazard_per_hour * d_hours
        surv = math.exp(-lam_d)
        expected_attempts = math.exp(lam_d)
        expected_hours = math.expm1(lam_d) / hazard_per_hour

    expected_seconds = expected_hours * 3600.0
    expected_usd = expected_hours * hourly_rate_usd * gpu_count
    overhead_mult = expected_hours / d_hours

    return PreemptionCostReport(
        attempt_seconds=attempt_seconds,
        hazard_per_hour=hazard_per_hour,
        survival_probability=round(surv, 6),
        expected_attempts=round(expected_attempts, 6),
        expected_total_seconds=round(expected_seconds, 2),
        expected_cost_usd=round(expected_usd, 6),
        expected_cost_inr=round(expected_usd * fx_inr_per_usd, 4),
        overhead_multiplier=round(overhead_mult, 6),
    )


def compute_checkpointed_expected_time(
    *,
    total_work_seconds: float,
    checkpoint_interval_seconds: float,
    checkpoint_save_seconds: float,
    resume_boot_seconds: float,
    hazard_per_hour: float,
) -> float:
    """Exact expected wall-clock seconds to finish chunked work with checkpointing.

    Splits work into K = ceil(total_work / checkpoint_interval) segments. Each segment
    requires resume_boot (on first/retry) + work_slice + checkpoint_save; we apply the
    exact renewal formula to each segment. When a segment succeeds, the next segment
    does not incur resume_boot unless preempted, so we model the exact expected time
    of segment k as:
        First attempt (already running): D_hot = work_slice + save
        Retry attempts after preemption: D_cold = resume_boot + work_slice + save
    For exact closed form:
        p_hot = exp(-lam * D_hot), E_hot = (1 - p_hot) / lam
        If first attempt fails (prob 1 - p_hot), remaining expected time is
        (exp(lam * D_cold) - 1) / lam.
    First segment always starts cold (D_cold).
    """
    if total_work_seconds <= 0 or checkpoint_interval_seconds <= 0:
        raise ValueError("total_work_seconds and checkpoint_interval_seconds must be positive.")
    if hazard_per_hour < 0:
        raise ValueError("hazard_per_hour must be non-negative.")

    lam = hazard_per_hour / 3600.0  # hazard per second
    k_segments = math.ceil(total_work_seconds / checkpoint_interval_seconds)
    remaining = total_work_seconds
    total_expected = 0.0

    for idx in range(k_segments):
        work_slice = min(checkpoint_interval_seconds, remaining)
        remaining -= work_slice
        d_hot = work_slice + checkpoint_save_seconds
        d_cold = resume_boot_seconds + work_slice + checkpoint_save_seconds

        if lam == 0.0:
            total_expected += d_cold if idx == 0 else d_hot
        elif idx == 0:
            total_expected += math.expm1(lam * d_cold) / lam
        else:
            p_hot = math.exp(-lam * d_hot)
            e_first = (1.0 - p_hot) / lam
            e_retry = math.expm1(lam * d_cold) / lam
            total_expected += e_first + (1.0 - p_hot) * e_retry

    return round(total_expected, 2)


def compute_budget_guardrail(
    *,
    budget_inr: float,
    billing: BillingModel,
    sweep_duration_seconds: int,
    fx_inr_per_usd: float = 90.0,
    safety_margin_fraction: float = 0.10,
    soft_alarm_fraction: float = 0.50,
    hard_drain_fraction: float = 0.80,
    force_kill_fraction: float = 0.90,
) -> BudgetGuardrail:
    """Translate a hard INR budget cap into wall-clock TTL and staged alarm thresholds."""
    if budget_inr <= 0 or fx_inr_per_usd <= 0:
        raise ValueError("budget_inr and fx_inr_per_usd must be positive.")
    if billing.hourly_rate_usd <= 0 or billing.gpu_count <= 0:
        raise ValueError("hourly_rate_usd and gpu_count must be positive.")
    if not (0.0 <= safety_margin_fraction < 0.5):
        raise ValueError("safety_margin_fraction must lie in [0, 0.5).")
    if not (0.0 < soft_alarm_fraction < hard_drain_fraction < force_kill_fraction <= 1.0):
        raise ValueError("Alarm fractions must satisfy 0 < soft < hard_drain < force_kill <= 1.")
    if sweep_duration_seconds <= 0:
        raise ValueError("sweep_duration_seconds must be positive.")

    budget_usd = budget_inr / fx_inr_per_usd
    hourly_burn_usd = billing.hourly_rate_usd * billing.gpu_count
    max_compute_seconds = int(math.floor((budget_usd / hourly_burn_usd) * 3600.0))
    safe_ttl_seconds = int(math.floor(max_compute_seconds * (1.0 - safety_margin_fraction)))

    soft_usd = budget_usd * soft_alarm_fraction
    hard_drain_usd = budget_usd * hard_drain_fraction
    force_kill_usd = budget_usd * force_kill_fraction

    soft_sec = int(math.floor((soft_usd / hourly_burn_usd) * 3600.0))
    hard_sec = int(math.floor((hard_drain_usd / hourly_burn_usd) * 3600.0))
    sweeps = safe_ttl_seconds // sweep_duration_seconds

    return BudgetGuardrail(
        budget_inr=round(budget_inr, 2),
        budget_usd=round(budget_usd, 4),
        fx_inr_per_usd=fx_inr_per_usd,
        hourly_burn_usd=round(hourly_burn_usd, 4),
        max_compute_seconds=max_compute_seconds,
        safe_ttl_seconds=safe_ttl_seconds,
        soft_alarm_usd=round(soft_usd, 4),
        hard_drain_usd=round(hard_drain_usd, 4),
        force_kill_usd=round(force_kill_usd, 4),
        soft_alarm_seconds=soft_sec,
        hard_drain_seconds=hard_sec,
        complete_sweeps_possible=sweeps,
    )


def compute_orphan_leakage(
    *,
    orphan_gpu_hours: float,
    gpu_hourly_rate_usd: float,
    gpu_count: int = 1,
    orphan_volume_gib: float = 0.0,
    orphan_volume_days: float = 0.0,
    volume_rate_usd_per_gib_month: float = 0.10,
    fx_inr_per_usd: float = 90.0,
    reference_budget_inr: float | None = None,
) -> OrphanLeakageReport:
    """Calculate financial leakage from forgotten GPU instances and orphan block volumes."""
    if orphan_gpu_hours < 0 or orphan_volume_gib < 0 or orphan_volume_days < 0:
        raise ValueError("Orphan durations and volume size must be non-negative.")

    gpu_usd = orphan_gpu_hours * gpu_hourly_rate_usd * gpu_count
    vol_usd = (orphan_volume_days / 30.0) * orphan_volume_gib * volume_rate_usd_per_gib_month
    total_usd = gpu_usd + vol_usd
    total_inr = total_usd * fx_inr_per_usd
    mult = (
        round(total_inr / reference_budget_inr, 2)
        if reference_budget_inr and reference_budget_inr > 0
        else None
    )

    return OrphanLeakageReport(
        orphan_gpu_hours=orphan_gpu_hours,
        orphan_gpu_cost_usd=round(gpu_usd, 4),
        orphan_gpu_cost_inr=round(gpu_usd * fx_inr_per_usd, 2),
        orphan_volume_gib=orphan_volume_gib,
        orphan_volume_days=orphan_volume_days,
        orphan_volume_cost_usd=round(vol_usd, 4),
        orphan_volume_cost_inr=round(vol_usd * fx_inr_per_usd, 2),
        total_leakage_usd=round(total_usd, 4),
        total_leakage_inr=round(total_inr, 2),
        multiple_of_budget=mult,
    )


def validate_teardown_config(
    config: TeardownConfig,
    billing: BillingModel,
    fx_inr_per_usd: float = 90.0,
) -> TeardownValidationReport:
    """Audit a run's automated teardown, storage hygiene, and budget alarm configuration."""
    errors: list[str] = []
    warnings: list[str] = []

    if config.auto_shutdown_seconds <= 0:
        errors.append(
            "MISSING_DEAD_MANS_SWITCH: auto_shutdown_seconds must be a positive hard TTL."
        )

    worst_case_usd = (
        (max(0, config.auto_shutdown_seconds) / 3600.0)
        * billing.hourly_rate_usd
        * billing.gpu_count
    )
    if config.hard_budget_cap_usd <= 0:
        errors.append("INVALID_BUDGET_CAP: hard_budget_cap_usd must be positive.")
    elif worst_case_usd > config.hard_budget_cap_usd:
        errors.append(
            f"TTL_EXCEEDS_BUDGET_CAP: auto_shutdown_seconds={config.auto_shutdown_seconds}s "
            f"can spend USD {worst_case_usd:.4f} > hard cap USD {config.hard_budget_cap_usd:.4f}."
        )

    if config.budget_alarm_usd <= 0 or config.budget_alarm_usd >= config.hard_budget_cap_usd:
        errors.append(
            "INVALID_BUDGET_ALARM: budget_alarm_usd must be positive and strictly below "
            "hard_budget_cap_usd."
        )

    if not config.idle_watchdog_enabled:
        errors.append(
            "IDLE_WATCHDOG_DISABLED: idle GPU watchdog must be enabled to terminate hung runs."
        )
    elif config.idle_grace_seconds <= 0 or config.idle_grace_seconds > 1800:
        warnings.append(
            f"UNUSUAL_IDLE_GRACE: idle_grace_seconds={config.idle_grace_seconds}s; "
            "recommended range is 300-900 s for short experiments."
        )

    if not config.weights_on_ephemeral_disk:
        warnings.append(
            "WEIGHTS_ON_PERSISTENT_VOLUME: storing multi-GB model weights on persistent "
            "block storage causes recurring orphan storage bills after compute stops."
        )

    if not config.artifacts_on_persistent_store:
        errors.append(
            "EPHEMERAL_ARTIFACTS: experiment_record.json and metrics must be synced to "
            "persistent object storage or Git before shutdown."
        )

    if not config.delete_volume_on_termination:
        errors.append(
            "ORPHAN_VOLUME_RISK: delete_volume_on_termination must be true for scratch "
            "lab volumes."
        )

    if not config.teardown_trap_registered:
        errors.append(
            "MISSING_EXIT_TRAP: launch script must register a shell EXIT/SIGTERM trap "
            "that flushes artifacts and invokes provider self-termination."
        )

    if not config.uses_short_lived_token:
        warnings.append(
            "LONG_LIVED_CREDENTIAL: prefer short-lived, scoped tokens over permanent "
            "personal API keys on ephemeral lab hosts."
        )

    return TeardownValidationReport(
        passed=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
        worst_case_compute_usd=round(worst_case_usd, 4),
        worst_case_compute_inr=round(worst_case_usd * fx_inr_per_usd, 2),
    )
