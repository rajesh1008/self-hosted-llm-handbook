"""Value-delivered platform adoption analytics and onboarding funnel models.

Exposes vanity-seat traps (MAU vs Value-Active Users), computes Cost per Completed
Task (CPCT), Latency-Adjusted Acceptance Rate (LAAR), Shadow-AI Spend Displacement
(SDR), and Time-to-First-Token-in-Code (TTFTC) onboarding funnels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class TaskRecord:
    """Single unit of developer/workflow telemetry observed at the platform gateway."""

    user_id: str
    workflow_name: str
    completed: bool
    accepted_by_user: bool
    retries: int
    ttft_ms: float
    token_cost_usd: float
    infra_amortised_usd: float = 0.0
    human_review_usd: float = 0.0


@dataclass(frozen=True)
class LatencyBucket:
    """Empirical acceptance telemetry grouped by TTFT latency band."""

    label: str
    ttft_min_ms: float
    ttft_max_ms: float
    midpoint_ms: float
    requests: int
    accepted: int
    empirical_acceptance_rate: float
    modelled_acceptance_rate: float


@dataclass(frozen=True)
class TeamAdoptionMetrics:
    """Outcome-oriented platform adoption metrics for a given observation window."""

    period_label: str
    total_engineers: int
    mau_users: int
    value_active_users: int
    mau_pct: float
    vau_pct: float
    vanity_seat_inflation_ratio: float
    vanity_gap_pct: float
    attempted_tasks: int
    completed_tasks: int
    workflow_completion_rate: float
    mean_retries_per_attempt: float
    raw_cost_per_call_usd: float
    cost_per_completed_task_usd: float
    retry_and_abandon_multiplier: float
    overall_acceptance_rate: float
    latency_tax_pct: float
    baseline_shadow_ai_usd: float
    current_shadow_ai_usd: float
    platform_spend_usd: float
    shadow_displacement_ratio: float
    governed_spend_share_pct: float


@dataclass(frozen=True)
class VanityAuditReport:
    """Diagnostic breakdown separating vanity seats from real value delivery."""

    mau_users: int
    value_active_users: int
    dabblers_count: int
    vanity_seat_inflation_ratio: float
    vanity_gap_pct: float
    verdict: str


@dataclass(frozen=True)
class FunnelStage:
    """Single step in the Time-to-First-Token-in-Code developer onboarding funnel."""

    name: str
    entered: int
    completed: int
    median_minutes: float
    p90_minutes: float

    @property
    def step_conversion_rate(self) -> float:
        return self.completed / self.entered if self.entered > 0 else 0.0


@dataclass(frozen=True)
class OnboardingFunnelReport:
    """End-to-end onboarding funnel conversion, elapsed time, and bottleneck analysis."""

    label: str
    stages: Tuple[FunnelStage, ...]
    initial_cohort: int
    final_shipped: int
    end_to_end_conversion_pct: float
    total_median_minutes: float
    total_p90_minutes: float
    bottleneck_stage: str
    bottleneck_drop_pct: float


@dataclass(frozen=True)
class AdoptionSnapshot:
    """Container pairing task records with monthly shadow-AI and platform spend."""

    period_label: str
    total_engineers: int
    tasks: Tuple[TaskRecord, ...]
    baseline_shadow_ai_usd: float
    current_shadow_ai_usd: float
    platform_spend_usd: float


def compute_cost_per_completed_task(
    token_cost_usd: float,
    infra_amortised_usd: float,
    human_review_usd: float,
    completed_tasks: int,
) -> float:
    """Compute true all-in unit cost per verified completed workflow task."""
    if completed_tasks <= 0:
        raise ValueError("completed_tasks must be strictly positive to compute CPCT.")
    total_cost = token_cost_usd + infra_amortised_usd + human_review_usd
    if total_cost < 0:
        raise ValueError("Total cost components cannot be negative.")
    return total_cost / completed_tasks


def compute_latency_adjusted_acceptance(
    ttft_ms: float,
    base_acceptance: float = 0.88,
    patience_threshold_ms: float = 1_200.0,
    decay_per_second: float = 0.28,
) -> float:
    """Analytical exponential-decay model for Latency-Adjusted Acceptance Rate (LAAR).

    Formula:
        A(t) = A_0 * exp(-lambda * max(0, (t - T_thresh) / 1000))
    where:
        A_0 = intrinsic quality acceptance when TTFT <= T_thresh
        T_thresh = developer interactive patience ceiling (ms)
        lambda = abandonment hazard rate per extra second of TTFT (s^-1)
    """
    if ttft_ms < 0:
        raise ValueError("ttft_ms must be non-negative.")
    if not (0.0 <= base_acceptance <= 1.0):
        raise ValueError("base_acceptance must lie in [0, 1].")
    if decay_per_second < 0:
        raise ValueError("decay_per_second must be non-negative.")

    excess_s = max(0.0, (ttft_ms - patience_threshold_ms) / 1_000.0)
    return base_acceptance * math.exp(-decay_per_second * excess_s)


def evaluate_vanity_seat_trap(
    tasks: Sequence[TaskRecord],
    min_completed_tasks_for_vau: int = 10,
) -> VanityAuditReport:
    """Audit active users to expose the gap between MAU (vanity seats) and VAU (real work)."""
    if min_completed_tasks_for_vau <= 0:
        raise ValueError("min_completed_tasks_for_vau must be >= 1.")

    any_activity: set[str] = set()
    completed_by_user: Dict[str, int] = {}
    for rec in tasks:
        any_activity.add(rec.user_id)
        if rec.completed and rec.accepted_by_user:
            completed_by_user[rec.user_id] = completed_by_user.get(rec.user_id, 0) + 1

    mau = len(any_activity)
    vau = sum(1 for c in completed_by_user.values() if c >= min_completed_tasks_for_vau)
    dabblers = mau - vau

    if vau == 0:
        inflation = float("inf") if mau > 0 else 1.0
    else:
        inflation = mau / vau
    gap_pct = ((mau - vau) / mau * 100.0) if mau > 0 else 0.0

    if gap_pct >= 40.0:
        verdict = "SEVERE_VANITY_TRAP: High seat count masks stalled onboarding or broken workflows."
    elif gap_pct >= 20.0:
        verdict = "MODERATE_VANITY_GAP: Investigate friction between playground trials and production SDK adoption."
    else:
        verdict = "HEALTHY_VALUE_CONVERSION: Most active seats deliver verified recurring workflow completions."

    return VanityAuditReport(
        mau_users=mau,
        value_active_users=vau,
        dabblers_count=dabblers,
        vanity_seat_inflation_ratio=round(inflation, 3) if math.isfinite(inflation) else inflation,
        vanity_gap_pct=round(gap_pct, 2),
        verdict=verdict,
    )


def compute_adoption_metrics(
    snapshot: AdoptionSnapshot,
    min_completed_tasks_for_vau: int = 10,
    base_acceptance_ceiling: float = 0.88,
) -> TeamAdoptionMetrics:
    """Compute the complete suite of value-delivered adoption metrics for a snapshot."""
    vanity = evaluate_vanity_seat_trap(snapshot.tasks, min_completed_tasks_for_vau)

    attempted = len(snapshot.tasks)
    if attempted == 0:
        raise ValueError("AdoptionSnapshot must contain at least one TaskRecord.")

    completed_tasks = sum(1 for r in snapshot.tasks if r.completed)
    accepted_tasks = sum(1 for r in snapshot.tasks if r.completed and r.accepted_by_user)
    total_retries = sum(r.retries for r in snapshot.tasks)
    total_calls = attempted + total_retries

    total_token_cost = sum(r.token_cost_usd for r in snapshot.tasks)
    total_infra_cost = sum(r.infra_amortised_usd for r in snapshot.tasks)
    total_human_cost = sum(r.human_review_usd for r in snapshot.tasks)
    total_direct_cost = total_token_cost + total_infra_cost + total_human_cost

    wcr = completed_tasks / attempted
    raw_cost_per_call = total_direct_cost / total_calls
    cpct = (
        compute_cost_per_completed_task(
            total_token_cost, total_infra_cost, total_human_cost, completed_tasks
        )
        if completed_tasks > 0
        else float("inf")
    )
    multiplier = (cpct / raw_cost_per_call) if (raw_cost_per_call > 0 and math.isfinite(cpct)) else 0.0

    overall_acc = accepted_tasks / completed_tasks if completed_tasks > 0 else 0.0
    latency_tax_pct = max(0.0, (base_acceptance_ceiling - overall_acc) / base_acceptance_ceiling * 100.0)

    sdr = (
        (snapshot.baseline_shadow_ai_usd - snapshot.current_shadow_ai_usd)
        / snapshot.baseline_shadow_ai_usd
        if snapshot.baseline_shadow_ai_usd > 0
        else 0.0
    )
    total_org_ai_spend = snapshot.platform_spend_usd + snapshot.current_shadow_ai_usd
    governed_share = (
        (snapshot.platform_spend_usd / total_org_ai_spend) * 100.0
        if total_org_ai_spend > 0
        else 0.0
    )

    return TeamAdoptionMetrics(
        period_label=snapshot.period_label,
        total_engineers=snapshot.total_engineers,
        mau_users=vanity.mau_users,
        value_active_users=vanity.value_active_users,
        mau_pct=round(vanity.mau_users / snapshot.total_engineers * 100.0, 2),
        vau_pct=round(vanity.value_active_users / snapshot.total_engineers * 100.0, 2),
        vanity_seat_inflation_ratio=vanity.vanity_seat_inflation_ratio,
        vanity_gap_pct=vanity.vanity_gap_pct,
        attempted_tasks=attempted,
        completed_tasks=completed_tasks,
        workflow_completion_rate=round(wcr, 4),
        mean_retries_per_attempt=round(total_retries / attempted, 3),
        raw_cost_per_call_usd=round(raw_cost_per_call, 5),
        cost_per_completed_task_usd=round(cpct, 5) if math.isfinite(cpct) else cpct,
        retry_and_abandon_multiplier=round(multiplier, 3),
        overall_acceptance_rate=round(overall_acc, 4),
        latency_tax_pct=round(latency_tax_pct, 2),
        baseline_shadow_ai_usd=round(snapshot.baseline_shadow_ai_usd, 2),
        current_shadow_ai_usd=round(snapshot.current_shadow_ai_usd, 2),
        platform_spend_usd=round(snapshot.platform_spend_usd, 2),
        shadow_displacement_ratio=round(sdr, 4),
        governed_spend_share_pct=round(governed_share, 2),
    )


def analyse_onboarding_funnel(label: str, stages: Sequence[FunnelStage]) -> OnboardingFunnelReport:
    """Compute cumulative conversion, elapsed times, and worst drop-off bottleneck."""
    if not stages:
        raise ValueError("Onboarding funnel requires at least one stage.")

    initial = stages[0].entered
    final = stages[-1].completed
    e2e_pct = (final / initial * 100.0) if initial > 0 else 0.0
    med_total = sum(s.median_minutes for s in stages)
    p90_total = sum(s.p90_minutes for s in stages)

    worst_stage = stages[0]
    worst_drop = 1.0 - worst_stage.step_conversion_rate
    for s in stages[1:]:
        drop = 1.0 - s.step_conversion_rate
        if drop > worst_drop:
            worst_drop = drop
            worst_stage = s

    return OnboardingFunnelReport(
        label=label,
        stages=tuple(stages),
        initial_cohort=initial,
        final_shipped=final,
        end_to_end_conversion_pct=round(e2e_pct, 2),
        total_median_minutes=round(med_total, 2),
        total_p90_minutes=round(p90_total, 2),
        bottleneck_stage=worst_stage.name,
        bottleneck_drop_pct=round(worst_drop * 100.0, 2),
    )


def build_latency_acceptance_curve(
    tasks: Sequence[TaskRecord],
    base_acceptance: float = 0.88,
    patience_threshold_ms: float = 1_200.0,
    decay_per_second: float = 0.28,
) -> List[LatencyBucket]:
    """Bucket completed tasks by TTFT band and compare empirical vs modelled LAAR."""
    bands: Tuple[Tuple[str, float, float], ...] = (
        ("0-500 ms", 0.0, 500.0),
        ("500-1200 ms", 500.0, 1_200.0),
        ("1200-2500 ms", 1_200.0, 2_500.0),
        ("2500-4500 ms", 2_500.0, 4_500.0),
        ("4500-8000 ms", 4_500.0, 8_000.0),
    )
    out: List[LatencyBucket] = []
    for label, lo, hi in bands:
        subset = [r for r in tasks if r.completed and lo <= r.ttft_ms < hi]
        req_count = len(subset)
        acc_count = sum(1 for r in subset if r.accepted_by_user)
        mid = 0.5 * (lo + hi)
        emp = (acc_count / req_count) if req_count > 0 else 0.0
        mod = compute_latency_adjusted_acceptance(
            mid,
            base_acceptance=base_acceptance,
            patience_threshold_ms=patience_threshold_ms,
            decay_per_second=decay_per_second,
        )
        out.append(
            LatencyBucket(
                label=label,
                ttft_min_ms=lo,
                ttft_max_ms=hi,
                midpoint_ms=mid,
                requests=req_count,
                accepted=acc_count,
                empirical_acceptance_rate=round(emp, 4),
                modelled_acceptance_rate=round(mod, 4),
            )
        )
    return out


def saffron_before_self_service_snapshot() -> AdoptionSnapshot:
    """Synthetic February 2027 Saffron Ledger snapshot BEFORE self-service DX overhaul.

    45 total engineers:
    - 41 MAU (91.1% vanity seat count)
    - Only 15 Value-Active Users (33.3%) completing >=10 accepted workflows; 26 dabblers (1-4 calls)
    - High TTFT on uncached playground/legacy routes (mean ~2,950 ms) driving latency tax
    - Persistent USD 11,400/month shadow-AI spend (against USD 14,000 Dec 2026 shadow baseline)
    """
    records: List[TaskRecord] = []

    # 15 Value-Active Engineers (each 24 attempted workflows; 18 completed (75%), 11 accepted (~61.1%))
    # Plus 26 dabblers (3 prompts each, 2 completed, 1 accepted) -> 41 MAU vs 15 VAU (63.41% vanity gap)
    for u in range(1, 16):
        uid = f"eng-{u:02d}"
        for t in range(24):
            completed = (t % 4) != 3  # 18 of 24 completed (75.0%)
            # Latency spread across all 5 bands; deterministic acceptance tracking exponential LAAR
            if t in (0, 4, 8, 12):  # 4 fast tasks (900 ms) -> all 4 accepted
                ttft = 900.0
                accepted = True
            elif t in (1, 5, 9, 13, 16):  # 5 moderate tasks (2,100 ms) -> 4 accepted
                ttft = 2_100.0
                accepted = completed and (t != 16)
            elif t in (2, 6, 10, 14, 17, 20):  # 6 slow tasks (3,400 ms) -> 2 accepted
                ttft = 3_400.0
                accepted = completed and (t in (2, 10))
            elif t in (18, 21, 22):  # 3 very slow completed tasks (5,200 ms) -> 1 accepted
                ttft = 5_200.0
                accepted = completed and (t == 18)
            else:  # 6 failed/timed-out tasks (t in 3,7,11,15,19,23)
                ttft = 5_800.0
                accepted = False
            retries = 2 if not completed else (1 if ttft > 2_500.0 else 0)
            records.append(
                TaskRecord(
                    user_id=uid,
                    workflow_name="triage_or_coding",
                    completed=completed,
                    accepted_by_user=accepted,
                    retries=retries,
                    ttft_ms=ttft,
                    token_cost_usd=0.0085 * (1 + retries),
                    infra_amortised_usd=0.0030 * (1 + retries),
                    human_review_usd=0.0040 if completed else 0.0,
                )
            )

    # 26 Dabbler Engineers (sent 2-3 exploratory prompts, never integrated SDK; 1-2 accepted)
    for u in range(16, 42):
        uid = f"eng-{u:02d}"
        for t in range(3):
            completed = t < 2
            accepted = t == 0
            ttft = 4_100.0 if t == 0 else 5_600.0
            retries = 1 if not completed else 0
            records.append(
                TaskRecord(
                    user_id=uid,
                    workflow_name="playground_trial",
                    completed=completed,
                    accepted_by_user=accepted,
                    retries=retries,
                    ttft_ms=ttft,
                    token_cost_usd=0.0110 * (1 + retries),
                    infra_amortised_usd=0.0035 * (1 + retries),
                    human_review_usd=0.0,
                )
            )

    return AdoptionSnapshot(
        period_label="2027-02 (Before Self-Service DX)",
        total_engineers=45,
        tasks=tuple(records),
        baseline_shadow_ai_usd=14_000.0,
        current_shadow_ai_usd=11_400.0,
        platform_spend_usd=21_800.0,
    )


def saffron_after_self_service_snapshot() -> AdoptionSnapshot:
    """Synthetic May 2027 Saffron Ledger snapshot AFTER model catalogue, SDK parity & self-service keys.

    45 total engineers:
    - 42 MAU (93.3%)
    - 37 Value-Active Users (82.2%) completing >=10 accepted workflows; only 5 dabblers
    - Prefix-cached routes + fast MoE coder/drafter cut TTFT to 280-1,100 ms -> high LAAR
    - Shadow-AI spend displaced from USD 14,000 down to USD 1,850/month (86.8% displacement)
    """
    records: List[TaskRecord] = []

    # 37 Value-Active Engineers (each 25 attempted workflows; 92% complete; ~84% accepted)
    for u in range(1, 38):
        uid = f"eng-{u:02d}"
        for t in range(25):
            completed = (t % 12) != 11  # 23 of 25 completed (92.0%)
            if t % 5 != 4:
                ttft = 360.0 + (t % 4) * 140.0  # 360-780 ms
                accepted = completed and ((u + t) % 9 != 0)
            else:
                ttft = 1_450.0 + (t % 3) * 250.0  # 1450-1950 ms
                accepted = completed and ((u + t) % 5 != 0)
            retries = 1 if not completed else (1 if t % 10 == 0 else 0)
            records.append(
                TaskRecord(
                    user_id=uid,
                    workflow_name="production_sdk_workflow",
                    completed=completed,
                    accepted_by_user=accepted,
                    retries=retries,
                    ttft_ms=ttft,
                    token_cost_usd=0.0042 * (1 + retries),
                    infra_amortised_usd=0.0022 * (1 + retries),
                    human_review_usd=0.0025 if completed else 0.0,
                )
            )

    # 5 Light/Dabbler Engineers (new hires or non-AI infra specialists; 4 prompts each)
    for u in range(38, 43):
        uid = f"eng-{u:02d}"
        for t in range(4):
            completed = t < 3
            accepted = t < 2
            ttft = 620.0
            records.append(
                TaskRecord(
                    user_id=uid,
                    workflow_name="onboarding_sandbox",
                    completed=completed,
                    accepted_by_user=accepted,
                    retries=0,
                    ttft_ms=ttft,
                    token_cost_usd=0.0045,
                    infra_amortised_usd=0.0020,
                    human_review_usd=0.0,
                )
            )

    return AdoptionSnapshot(
        period_label="2027-05 (After Self-Service DX)",
        total_engineers=45,
        tasks=tuple(records),
        baseline_shadow_ai_usd=14_000.0,
        current_shadow_ai_usd=1_850.0,
        platform_spend_usd=34_200.0,
    )


def saffron_funnels_comparison() -> Tuple[OnboardingFunnelReport, OnboardingFunnelReport]:
    """Compare ticket-driven onboarding (Feb 2027) vs self-service catalogue + SDK parity (May 2027)."""
    before = analyse_onboarding_funnel(
        "Ticket-Driven Onboarding (Feb 2027)",
        (
            FunnelStage("1. Model discovery (wiki/Slack)", entered=45, completed=41, median_minutes=45.0, p90_minutes=180.0),
            FunnelStage("2. Key & quota approval (Jira)", entered=41, completed=31, median_minutes=2_400.0, p90_minutes=5_760.0),
            FunnelStage("3. Local-to-platform SDK wiring", entered=31, completed=21, median_minutes=420.0, p90_minutes=1_200.0),
            FunnelStage("4. First streaming token in code", entered=21, completed=18, median_minutes=180.0, p90_minutes=480.0),
            FunnelStage("5. Production workflow merged", entered=18, completed=15, median_minutes=225.0, p90_minutes=720.0),
        ),
    )
    after = analyse_onboarding_funnel(
        "Self-Service Platform DX (May 2027)",
        (
            FunnelStage("1. Internal model catalogue", entered=45, completed=44, median_minutes=2.0, p90_minutes=5.0),
            FunnelStage("2. Instant self-service key", entered=44, completed=42, median_minutes=1.5, p90_minutes=4.0),
            FunnelStage("3. Drop-in .env SDK parity", entered=42, completed=40, median_minutes=3.5, p90_minutes=12.0),
            FunnelStage("4. First streaming token in code", entered=40, completed=39, median_minutes=2.5, p90_minutes=8.0),
            FunnelStage("5. Production workflow merged", entered=39, completed=37, median_minutes=2.0, p90_minutes=15.0),
        ),
    )
    return before, after
