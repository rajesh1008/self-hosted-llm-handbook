"""Recertification-expiry, drift-triggered demotion & portfolio governance auditor.

Implements:
- Recertification expiry status & automated demotion rules
- Wilson score bounds, one-sided regression Z-test, and Sequential Probability
  Ratio Test (SPRT) for production accuracy / schema-compliance drift
- Automated governance sweep that demotes expired or drifted production artefacts
- Portfolio governance debt, daily risk exposure, and engineering burden ratio
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Mapping, Sequence

from shlh.lifecycle.register import (
    ArtifactRecord,
    LifecycleRegister,
    LifecycleState,
)


class RecertificationStatus(str, Enum):
    HEALTHY = "HEALTHY"
    EXPIRING_SOON = "EXPIRING_SOON"
    OVERDUE = "OVERDUE"
    HARD_EXPIRED = "HARD_EXPIRED"


class DemotionAction(str, Enum):
    NONE = "NONE"
    ALERT = "ALERT"
    DEMOTE_TO_SHADOW = "DEMOTE_TO_SHADOW"
    QUARANTINE_TO_SANDBOX = "QUARANTINE_TO_SANDBOX"


@dataclass(frozen=True)
class RecertificationAssessment:
    artifact_id: str
    status: RecertificationStatus
    days_remaining: int
    recommended_action: DemotionAction
    reason: str


@dataclass(frozen=True)
class DriftObservation:
    """Live canary/production telemetry sample compared against qualified baseline."""

    artifact_id: str
    live_requests_sampled: int
    live_passes: int
    baseline_pass_rate: float
    baseline_sample_size: int
    p95_latency_ratio: float = 1.0
    schema_failure_rate: float = 0.0
    max_schema_failure_rate: float = 0.02
    max_latency_ratio: float = 1.25


@dataclass(frozen=True)
class DriftVerdict:
    artifact_id: str
    live_pass_rate: float
    baseline_pass_rate: float
    observed_drop: float
    wilson_low: float
    wilson_high: float
    z_stat: float
    p_value_one_sided: float
    sprt_llr: float
    sprt_upper_threshold: float
    sprt_lower_threshold: float
    sprt_decision: str  # "DRIFT_DETECTED", "IN_CONTROL", "CONTINUE"
    action: DemotionAction
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PortfolioSweepResult:
    as_of: str
    inspected_production_count: int
    recertification_assessments: tuple[RecertificationAssessment, ...]
    drift_verdicts: tuple[DriftVerdict, ...]
    demotions_applied: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class GovernanceDebtReport:
    organisation: str
    active_production_count: int
    expired_count: int
    expiring_soon_count: int
    expected_daily_drift_exposure_usd: float
    monthly_recertification_hours: float
    available_platform_hours_month: float
    governance_burden_ratio: float


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def wilson_interval(passes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if passes < 0 or passes > n:
        raise ValueError(f"passes ({passes}) must lie in [0, {n}].")
    p_hat = passes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if passes == 0 else max(0.0, centre - half)
    hi = 1.0 if passes == n else min(1.0, centre + half)
    return (lo, hi)


def compute_sprt_drift(
    *,
    passes: int,
    n: int,
    p0: float,
    delta_min: float = 0.02,
    alpha: float = 0.01,
    beta: float = 0.05,
) -> tuple[float, float, float, str]:
    """Sequential Probability Ratio Test for accuracy regression H0: p=p0 vs H1: p=p0-delta_min.

    Returns (log_likelihood_ratio, upper_bound_A, lower_bound_B, decision).
    Positive LLR favours H1 (regression / drift); negative LLR favours H0 (in control).
    """
    if n <= 0 or passes < 0 or passes > n:
        raise ValueError("Invalid passes/n for SPRT.")
    p1 = max(1e-6, min(1.0 - 1e-6, p0 - delta_min))
    p0_c = max(1e-6, min(1.0 - 1e-6, p0))
    if p1 >= p0_c:
        raise ValueError("delta_min must be strictly positive.")

    fails = n - passes
    # LLR = ln( P(data | H1) / P(data | H0) )
    llr = passes * math.log(p1 / p0_c) + fails * math.log((1.0 - p1) / (1.0 - p0_c))
    bound_a = math.log((1.0 - beta) / alpha)
    bound_b = math.log(beta / (1.0 - alpha))

    if llr >= bound_a:
        decision = "DRIFT_DETECTED"
    elif llr <= bound_b:
        decision = "IN_CONTROL"
    else:
        decision = "CONTINUE"
    return (llr, bound_a, bound_b, decision)


def evaluate_recertification_status(
    record: ArtifactRecord,
    *,
    as_of: date,
    warn_lead_days: int = 14,
    hard_expiry_grace_days: int = 14,
) -> RecertificationAssessment:
    """Assess red-team and evaluation recertification status for a registered artefact."""
    if record.model_card is None or record.model_card.red_team_receipt is None:
        return RecertificationAssessment(
            artifact_id=record.artifact_id,
            status=RecertificationStatus.HARD_EXPIRED,
            days_remaining=-999,
            recommended_action=DemotionAction.QUARANTINE_TO_SANDBOX,
            reason="Missing signed red-team receipt on production artefact.",
        )

    expires_on = record.model_card.red_team_receipt.expires_on
    days_remaining = (expires_on - as_of).days

    if days_remaining > warn_lead_days:
        return RecertificationAssessment(
            artifact_id=record.artifact_id,
            status=RecertificationStatus.HEALTHY,
            days_remaining=days_remaining,
            recommended_action=DemotionAction.NONE,
            reason=f"Red-team certification valid for {days_remaining} more days.",
        )
    if 0 <= days_remaining <= warn_lead_days:
        return RecertificationAssessment(
            artifact_id=record.artifact_id,
            status=RecertificationStatus.EXPIRING_SOON,
            days_remaining=days_remaining,
            recommended_action=DemotionAction.ALERT,
            reason=f"Red-team certification expires in {days_remaining} days ({expires_on.isoformat()}).",
        )
    overdue_days = -days_remaining
    if overdue_days <= hard_expiry_grace_days:
        return RecertificationAssessment(
            artifact_id=record.artifact_id,
            status=RecertificationStatus.OVERDUE,
            days_remaining=days_remaining,
            recommended_action=DemotionAction.DEMOTE_TO_SHADOW,
            reason=(
                f"Certification overdue by {overdue_days} days (<= {hard_expiry_grace_days}-day "
                f"grace); demote to Shadow pending recertification."
            ),
        )
    return RecertificationAssessment(
        artifact_id=record.artifact_id,
        status=RecertificationStatus.HARD_EXPIRED,
        days_remaining=days_remaining,
        recommended_action=DemotionAction.QUARANTINE_TO_SANDBOX,
        reason=(
            f"Certification hard-expired by {overdue_days} days (> {hard_expiry_grace_days}-day "
            f"grace); quarantine to Sandboxed immediately."
        ),
    )


def evaluate_drift_trigger(
    obs: DriftObservation,
    *,
    delta_min: float = 0.02,
    severe_drop: float = 0.05,
    alpha: float = 0.01,
    beta: float = 0.05,
) -> DriftVerdict:
    """Evaluate live telemetry for statistically significant regression or SLO breach."""
    p_live = obs.live_passes / obs.live_requests_sampled
    p0 = obs.baseline_pass_rate
    drop = p0 - p_live

    w_low, w_high = wilson_interval(obs.live_passes, obs.live_requests_sampled)

    # Pooled two-proportion one-sided Z-test for regression (p_live < p0)
    base_passes = int(round(p0 * obs.baseline_sample_size))
    p_pool = (obs.live_passes + base_passes) / (
        obs.live_requests_sampled + obs.baseline_sample_size
    )
    se = math.sqrt(
        max(
            1e-12,
            p_pool
            * (1.0 - p_pool)
            * (1.0 / obs.live_requests_sampled + 1.0 / obs.baseline_sample_size),
        )
    )
    z_stat = (p_live - p0) / se  # negative when live < baseline
    p_val = _normal_cdf(z_stat)

    llr, bound_a, bound_b, sprt_dec = compute_sprt_drift(
        passes=obs.live_passes,
        n=obs.live_requests_sampled,
        p0=p0,
        delta_min=delta_min,
        alpha=alpha,
        beta=beta,
    )

    reasons: list[str] = []
    action = DemotionAction.NONE

    if drop >= severe_drop and p_val < alpha:
        action = DemotionAction.QUARANTINE_TO_SANDBOX
        reasons.append(
            f"Severe accuracy drop {drop:.4f} (>= {severe_drop:.4f}, p={p_val:.2e}); quarantine to Sandboxed."
        )
    elif sprt_dec == "DRIFT_DETECTED" or (drop >= delta_min and p_val < alpha):
        action = DemotionAction.DEMOTE_TO_SHADOW
        reasons.append(
            f"Significant accuracy regression {drop:.4f} (SPRT={sprt_dec}, LLR={llr:.2f} >= {bound_a:.2f}, p={p_val:.2e})."
        )

    if obs.schema_failure_rate > obs.max_schema_failure_rate:
        reasons.append(
            f"Schema failure rate {obs.schema_failure_rate:.4f} exceeds ceiling {obs.max_schema_failure_rate:.4f}."
        )
        if action == DemotionAction.NONE:
            action = DemotionAction.DEMOTE_TO_SHADOW

    if obs.p95_latency_ratio > obs.max_latency_ratio:
        reasons.append(
            f"p95 latency ratio {obs.p95_latency_ratio:.2f}x exceeds ceiling {obs.max_latency_ratio:.2f}x."
        )
        if action == DemotionAction.NONE:
            action = DemotionAction.ALERT

    if not reasons:
        reasons.append("Telemetry within qualified baseline bounds.")

    return DriftVerdict(
        artifact_id=obs.artifact_id,
        live_pass_rate=round(p_live, 6),
        baseline_pass_rate=round(p0, 6),
        observed_drop=round(drop, 6),
        wilson_low=round(w_low, 6),
        wilson_high=round(w_high, 6),
        z_stat=round(z_stat, 4),
        p_value_one_sided=p_val,
        sprt_llr=round(llr, 4),
        sprt_upper_threshold=round(bound_a, 4),
        sprt_lower_threshold=round(bound_b, 4),
        sprt_decision=sprt_dec,
        action=action,
        reasons=tuple(reasons),
    )


def enforce_governance_sweep(
    register: LifecycleRegister,
    *,
    as_of: date,
    drift_observations: Sequence[DriftObservation] = (),
    actor: str = "governance-auditor-bot",
    warn_lead_days: int = 14,
    hard_expiry_grace_days: int = 14,
) -> PortfolioSweepResult:
    """Run automated recertification & drift checks across all Production model artefacts."""
    prod_models = [
        r
        for r in register.list_artifacts(state=LifecycleState.PRODUCTION)
        if r.model_card is not None
    ]
    recert_list: list[RecertificationAssessment] = []
    drift_list: list[DriftVerdict] = []
    demotions: list[dict[str, str]] = []

    obs_by_id: Mapping[str, DriftObservation] = {o.artifact_id: o for o in drift_observations}

    for rec in prod_models:
        assess = evaluate_recertification_status(
            rec,
            as_of=as_of,
            warn_lead_days=warn_lead_days,
            hard_expiry_grace_days=hard_expiry_grace_days,
        )
        recert_list.append(assess)

        chosen_action = assess.recommended_action
        chosen_reason = assess.reason

        if rec.artifact_id in obs_by_id:
            verdict = evaluate_drift_trigger(obs_by_id[rec.artifact_id])
            drift_list.append(verdict)
            # Pick stricter action between expiry and drift
            severity_rank = {
                DemotionAction.NONE: 0,
                DemotionAction.ALERT: 1,
                DemotionAction.DEMOTE_TO_SHADOW: 2,
                DemotionAction.QUARANTINE_TO_SANDBOX: 3,
            }
            if severity_rank[verdict.action] > severity_rank[chosen_action]:
                chosen_action = verdict.action
                chosen_reason = " ".join(verdict.reasons)

        if chosen_action == DemotionAction.QUARANTINE_TO_SANDBOX:
            register.transition(
                rec.artifact_id,
                LifecycleState.SANDBOXED,
                actor=actor,
                reason=chosen_reason,
                as_of=as_of,
            )
            demotions.append(
                {
                    "artifact_id": rec.artifact_id,
                    "from_state": LifecycleState.PRODUCTION.value,
                    "to_state": LifecycleState.SANDBOXED.value,
                    "reason": chosen_reason,
                }
            )
        elif chosen_action == DemotionAction.DEMOTE_TO_SHADOW:
            register.transition(
                rec.artifact_id,
                LifecycleState.SHADOW,
                actor=actor,
                reason=chosen_reason,
                as_of=as_of,
            )
            demotions.append(
                {
                    "artifact_id": rec.artifact_id,
                    "from_state": LifecycleState.PRODUCTION.value,
                    "to_state": LifecycleState.SHADOW.value,
                    "reason": chosen_reason,
                }
            )

    return PortfolioSweepResult(
        as_of=as_of.isoformat(),
        inspected_production_count=len(prod_models),
        recertification_assessments=tuple(recert_list),
        drift_verdicts=tuple(drift_list),
        demotions_applied=tuple(demotions),
    )


def audit_portfolio_debt(
    register: LifecycleRegister,
    *,
    organisation: str,
    as_of: date,
    available_platform_hours_month: float,
    unmonitored_drift_delta: float = 0.015,
    warn_lead_days: int = 14,
) -> GovernanceDebtReport:
    """Compute governance burden ratio and daily expected financial risk exposure.

    Expected daily drift exposure for expired/unrecertified production models:
        E_day = sum_i (monthly_requests_i / 30) * unmonitored_drift_delta * unit_error_cost_i
    Monthly recertification workload (hours/month):
        H_recert = sum_i recertification_hours_i * (30 / cadence_days_i)
    Governance Burden Ratio:
        GBR = H_recert / available_platform_hours_month
    """
    records = [
        r
        for r in register.list_artifacts(organisation=organisation)
        if r.state == LifecycleState.PRODUCTION and r.model_card is not None
    ]
    expired_count = 0
    expiring_soon_count = 0
    daily_exposure = 0.0
    monthly_recert_hours = 0.0

    for rec in records:
        assess = evaluate_recertification_status(rec, as_of=as_of, warn_lead_days=warn_lead_days)
        cadence = rec.model_card.recertification_cadence_days if rec.model_card else 90
        monthly_recert_hours += rec.recertification_hours * (30.0 / max(cadence, 1))
        if assess.status in {RecertificationStatus.OVERDUE, RecertificationStatus.HARD_EXPIRED}:
            expired_count += 1
            daily_requests = rec.monthly_requests / 30.0
            daily_exposure += daily_requests * unmonitored_drift_delta * rec.unit_error_cost_usd
        elif assess.status == RecertificationStatus.EXPIRING_SOON:
            expiring_soon_count += 1

    gbr = monthly_recert_hours / max(available_platform_hours_month, 1e-6)
    return GovernanceDebtReport(
        organisation=organisation,
        active_production_count=len(records),
        expired_count=expired_count,
        expiring_soon_count=expiring_soon_count,
        expected_daily_drift_exposure_usd=round(daily_exposure, 2),
        monthly_recertification_hours=round(monthly_recert_hours, 2),
        available_platform_hours_month=round(available_platform_hours_month, 2),
        governance_burden_ratio=round(gbr, 4),
    )
