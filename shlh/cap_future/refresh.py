"""Enduring-discipline maturity scorecard, Frameworks 1-12 unification map, and 5-day refresh sprint runner.

Implements:
- The Five Enduring Engineering Disciplines maturity scorecard (15 verifiable criteria, 0..4 scale)
- Frameworks 1-12 invariant mapping (linking every framework to disciplines and triggers)
- Repeatable 5-Day Quarterly Refresh Sprint orchestrator with effort budgeting and gate verdicts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from shlh.cap_future.shocks import ShockEvaluationReport


@dataclass(frozen=True)
class FrameworkMapping:
    """Canonical handbook framework entry uniting Frameworks 1-12."""

    number: int
    name: str
    section_ref: str
    owning_discipline: str           # D1..D5
    invariant_law: str
    refresh_triggers: Tuple[str, ...]
    quarterly_check: str


FRAMEWORKS_1_TO_12: Tuple[FrameworkMapping, ...] = (
    FrameworkMapping(
        number=1,
        name="Token bill decomposition",
        section_ref="§1.1–1.2 (Unit 1)",
        owning_discipline="D1",
        invariant_law="Bill = Sum_w N_w * (T_in,uncached*p_in + T_cached*p_cache + (T_out + T_reason)*p_out)",
        refresh_triggers=("T1_API_PRICE_DROP", "T4_UTILISATION_SHIFT"),
        quarterly_check="Re-decompose actual invoice by workload, retries, guardrails, and reasoning ratio.",
    ),
    FrameworkMapping(
        number=2,
        name="Self-host decision ledger",
        section_ref="§1.4–1.5 (Unit 3)",
        owning_discipline="D5",
        invariant_law="Gate order: Legal/Sovereignty -> Capacity/Ops -> Quality Verifiability -> TCO",
        refresh_triggers=("T1_API_PRICE_DROP", "T4_UTILISATION_SHIFT", "T5_REGULATORY_AMENDMENT"),
        quarterly_check="Re-score every workload across the 7 deployment modes and verify GO/NO-GO gates.",
    ),
    FrameworkMapping(
        number=3,
        name="Sovereignty control map",
        section_ref="§1.6 (Unit 4)",
        owning_discipline="D5",
        invariant_law="Compulsion set intersection with policy == empty; exit_time <= contract_SLA",
        refresh_triggers=("T5_REGULATORY_AMENDMENT",),
        quarterly_check="Re-verify compulsion jurisdictions, egress proofs, and standby exit drill duration.",
    ),
    FrameworkMapping(
        number=4,
        name="Memory budget equation",
        section_ref="§4.4–4.5 (Unit 22)",
        owning_discipline="D2",
        invariant_law="W_total + B * M_KV_or_SSM(C) + M_overhead <= M_usable (strict GiB vs GB)",
        refresh_triggers=("T3_HW_PERF_PER_DOLLAR", "T2_MODEL_GOLDEN_JUMP"),
        quarterly_check="Re-compute weight + KV/SSM footprint for new MoE, hybrid-SSM, and FP4/MXFP4 weights.",
    ),
    FrameworkMapping(
        number=5,
        name="Capacity envelope",
        section_ref="§4.6–4.7 (Unit 23)",
        owning_discipline="D2",
        invariant_law="Roofline goodput + M/G/1 queueing W_q <= SLO at diurnal peak and month-end burst",
        refresh_triggers=("T3_HW_PERF_PER_DOLLAR", "T4_UTILISATION_SHIFT"),
        quarterly_check="Re-measure p50/p95/p99 TTFT and TPOT at peak concurrency; update headroom margin.",
    ),
    FrameworkMapping(
        number=6,
        name="Golden set and acceptance contract",
        section_ref="§22.1 (Unit 29)",
        owning_discipline="D3",
        invariant_law="n_req >= ceil(6.1826 * p_d / Delta^2) paired items; Delta <= min(g*, Delta_cap)",
        refresh_triggers=("T2_MODEL_GOLDEN_JUMP",),
        quarterly_check="Run paired McNemar non-inferiority test on refreshed golden set; check drift.",
    ),
    FrameworkMapping(
        number=7,
        name="Model size ladder",
        section_ref="§2.6 & §18.1–18.2 (Units 33, 61)",
        owning_discipline="D4",
        invariant_law="Deploy smallest active-parameter model passing golden-set contract at lowest cost",
        refresh_triggers=("T2_MODEL_GOLDEN_JUMP",),
        quarterly_check="Test whether next-gen 7B–35B or ultra-sparse MoE can demote a frontier or 70B+ slot.",
    ),
    FrameworkMapping(
        number=8,
        name="Specialisation ladder",
        section_ref="§16.1 (Unit 53)",
        owning_discipline="D4",
        invariant_law="Prompting -> RAG -> LoRA/SFT -> Distillation -> RLVR (escalate only on evidence)",
        refresh_triggers=("T2_MODEL_GOLDEN_JUMP",),
        quarterly_check="Check if a newer base model retires a maintained fine-tune or enables cheaper distillation.",
    ),
    FrameworkMapping(
        number=9,
        name="Quantisation risk card",
        section_ref="§12.3–12.5 (Unit 46)",
        owning_discipline="D3",
        invariant_law="Measure task delta, KLD, and numeric/citation integrity per format (FP8/MXFP4/Q4)",
        refresh_triggers=("T2_MODEL_GOLDEN_JUMP", "T3_HW_PERF_PER_DOLLAR"),
        quarterly_check="Verify FP4/MXFP4 hardware kernels against BF16/FP8 reference on task golden sets.",
    ),
    FrameworkMapping(
        number=10,
        name="Routing and egress policy",
        section_ref="§18.5–18.6 (Units 66, 67)",
        owning_discipline="D4",
        invariant_law="Cascade small->large by calibrated confidence; enforce zero unauthorised egress",
        refresh_triggers=("T1_API_PRICE_DROP", "T4_UTILISATION_SHIFT", "T5_REGULATORY_AMENDMENT"),
        quarterly_check="Re-tune cascade escalation thresholds and verify gateway egress policy logs.",
    ),
    FrameworkMapping(
        number=11,
        name="Honest cost per million tokens",
        section_ref="§24.2 (Unit 25)",
        owning_discipline="D5",
        invariant_law="TCO = (GPU + Energy + FTE + Governance + Risk) / Effective_Goodput_Tokens",
        refresh_triggers=("T1_API_PRICE_DROP", "T3_HW_PERF_PER_DOLLAR", "T4_UTILISATION_SHIFT"),
        quarterly_check="Re-run CFO break-even dossier, FTE floor check, and reservation lock-in option value.",
    ),
    FrameworkMapping(
        number=12,
        name="Promotion and rollback gate",
        section_ref="§23.5 (Unit 97)",
        owning_discipline="D1",
        invariant_law="Pinned hashes + shadow/canary telemetry + automatic rollback on SLO or drift breach",
        refresh_triggers=("T2_MODEL_GOLDEN_JUMP", "T5_REGULATORY_AMENDMENT"),
        quarterly_check="Re-verify lockfiles (weights, tokeniser, templates, engine) and rehearse rollback.",
    ),
)


DISCIPLINE_NAMES: Dict[str, str] = {
    "D1": "Measurement over folklore",
    "D2": "First-principles memory, bandwidth & queueing arithmetic",
    "D3": "Task-specific evaluation before deployment",
    "D4": "Specialisation and hybrid routing over monolithic model worship",
    "D5": "Security, sovereignty & economics anchored in verifiable evidence",
}

DISCIPLINE_WEIGHTS: Dict[str, float] = {
    "D1": 0.20,
    "D2": 0.20,
    "D3": 0.20,
    "D4": 0.20,
    "D5": 0.20,
}


@dataclass(frozen=True)
class DisciplineAssessment:
    """Three 0..4 scores for each of the five enduring disciplines (15 criteria total)."""

    estate_name: str
    quarter_label: str
    scores: Dict[str, Tuple[int, int, int]]  # Keys D1..D5, each tuple of 3 integers in 0..4


def score_enduring_disciplines(assessment: DisciplineAssessment) -> Dict[str, object]:
    """Compute per-discipline percentages, weighted maturity index (0..100), band, and weakest link."""
    expected_keys = set(DISCIPLINE_NAMES.keys())
    if set(assessment.scores.keys()) != expected_keys:
        raise ValueError(f"scores must contain exact keys {sorted(expected_keys)}")

    per_discipline: Dict[str, Dict[str, object]] = {}
    weighted_total = 0.0
    weakest_id = ""
    weakest_pct = 101.0

    for d_id in ("D1", "D2", "D3", "D4", "D5"):
        triple = assessment.scores[d_id]
        if len(triple) != 3 or any(not (0 <= s <= 4) for s in triple):
            raise ValueError(f"{d_id} must be a 3-tuple of integer scores in 0..4")
        raw_sum = sum(triple)
        pct = (raw_sum / 12.0) * 100.0
        weighted_total += pct * DISCIPLINE_WEIGHTS[d_id]
        per_discipline[d_id] = {
            "name": DISCIPLINE_NAMES[d_id],
            "criteria_scores": list(triple),
            "raw_sum": raw_sum,
            "max_sum": 12,
            "pct": round(pct, 2),
        }
        if pct < weakest_pct:
            weakest_pct = pct
            weakest_id = d_id

    composite = round(weighted_total, 2)
    if composite < 40.0:
        band = "FRAGILE"
    elif composite < 60.0:
        band = "REACTIVE"
    elif composite < 75.0:
        band = "DISCIPLINED"
    elif composite < 90.0:
        band = "RESILIENT"
    else:
        band = "ANTI_FRAGILE"

    # Weakest-link guardrail: an estate cannot claim RESILIENT or ANTI_FRAGILE if any discipline < 50%
    capped = False
    if weakest_pct < 50.0 and band in ("RESILIENT", "ANTI_FRAGILE"):
        band = "DISCIPLINED"
        capped = True

    return {
        "estate_name": assessment.estate_name,
        "quarter_label": assessment.quarter_label,
        "composite_score": composite,
        "maturity_band": band,
        "weakest_link_capped": capped,
        "weakest_discipline_id": weakest_id,
        "weakest_discipline_name": DISCIPLINE_NAMES[weakest_id],
        "weakest_discipline_pct": round(weakest_pct, 2),
        "disciplines": per_discipline,
    }


@dataclass(frozen=True)
class SprintDayPlan:
    """Single day in the repeatable 5-day Quarterly Refresh Sprint."""

    day: int
    title: str
    frameworks_in_scope: Tuple[int, ...]
    owner_roles: Tuple[str, ...]
    engineer_hours: float
    deliverables: Tuple[str, ...]
    exit_gate: str


def build_five_day_refresh_sprint(
    shock_report: ShockEvaluationReport,
    maturity_report: Dict[str, object],
    estate_mode: str = "enterprise",  # "enterprise" | "startup_lite" | "airgapped"
) -> Dict[str, object]:
    """Generate a tailored, deterministic 5-day Quarterly Refresh Sprint schedule."""
    if estate_mode not in ("enterprise", "startup_lite", "airgapped"):
        raise ValueError("estate_mode must be 'enterprise', 'startup_lite', or 'airgapped'")

    scale = {"enterprise": 1.0, "startup_lite": 0.25, "airgapped": 1.35}[estate_mode]
    affected = set(shock_report.affected_frameworks)

    base_days: List[Tuple[int, str, Tuple[int, ...], Tuple[str, ...], float, Tuple[str, ...], str]] = [
        (
            1,
            "Intake, Telemetry Ingestion & Shock Detection",
            (1, 12),
            ("Platform Engineer", "FinOps Analyst"),
            8.0,
            (
                "Updated model, hardware & commercial API price tracker snapshot",
                "Quarter-over-quarter token bill decomposition & utilisation histogram",
                "Signed ShockEvaluationReport locking sprint scope",
            ),
            "All 5 triggers computed from verified logs; zero unpinned claims admitted.",
        ),
        (
            2,
            "First-Principles Arithmetic, Roofline & Multi-Shock TCO",
            (4, 5, 11),
            ("Inference Engineer", "FinOps Analyst"),
            8.0,
            (
                "Memory & KV/SSM concurrency envelopes (GB vs GiB) for shortlisted candidates",
                "Multi-shock break-even grid (API collapse vs HW perf/$ vs model efficiency)",
                "Commitment lock-in option value check (3-yr vs 1-yr vs hybrid)",
            ),
            "Candidates failing VRAM, M/G/1 SLO, or FTE-floor TCO eliminated before GPU spend.",
        ),
        (
            3,
            "Paired Golden-Set Parity, Size Ladder & Quantisation Risk",
            (6, 7, 8, 9),
            ("Evaluation Lead", "Inference Engineer"),
            10.0,
            (
                "Paired McNemar non-inferiority results with tokeniser k-factor normalisation",
                "Quantisation risk card (BF16/FP8 vs MXFP4/Q4 KLD and exact-decision replay)",
                "Size-ladder demotion and reasoning-budget Pareto sweep",
            ),
            "Every candidate passes paired non-inferiority margin Delta <= min(g*, Delta_cap).",
        ),
        (
            4,
            "Sovereignty, Licence, Egress & Hybrid Routing Audit",
            (2, 3, 10),
            ("CISO / Security", "DPO / Legal", "Platform Engineer"),
            8.0,
            (
                "Refreshed OSI/custom licence register and SHA-256 weight/tokeniser manifests",
                "Compulsion-set map, egress proof log, and standby exit-time drill record",
                "Re-tuned cascade confidence thresholds and gateway egress policy diff",
            ),
            "Zero unauthorised egress; compulsion set clean; exit time <= contractual SLA.",
        ),
        (
            5,
            "Executive ADR, Rollout Plan & Maturity Scorecard Close",
            (2, 11, 12),
            ("Head of Engineering", "CFO", "Platform Engineer"),
            6.0,
            (
                "Dated Quarterly Refresh ADR with GO / HOLD / REBALANCE / MIGRATE verdict",
                "Canary/shadow rollout manifest with automated rollback triggers",
                "Updated 5-Discipline Maturity Scorecard & next-quarter remediation backlog",
            ),
            "Executive sign-off recorded; lockfiles tagged; rollback drill verified.",
        ),
    ]

    days: List[Dict[str, object]] = []
    total_hours = 0.0
    active_days = 0
    for day_num, title, fws, roles, base_h, delivs, gate in base_days:
        in_scope_fws = tuple(fw for fw in fws if (not affected or fw in affected or day_num in (1, 5)))
        # If NO_ACTION, compress Days 2-4 to lightweight verification checkpoints (25% hours)
        if shock_report.urgency == "NO_ACTION" and day_num in (2, 3, 4):
            hours = round(base_h * scale * 0.25, 1)
            status = "LIGHTWEIGHT_CHECKPOINT"
        elif shock_report.urgency == "TARGETED_AUDIT" and not any(fw in affected for fw in fws) and day_num not in (1, 5):
            hours = round(base_h * scale * 0.25, 1)
            status = "SKIPPED_NOT_IN_SHOCK_SCOPE"
        else:
            hours = round(base_h * scale, 1)
            status = "FULL_EXECUTION"
            active_days += 1

        total_hours += hours
        days.append(
            {
                "day": day_num,
                "title": title,
                "status": status,
                "frameworks_in_scope": list(in_scope_fws),
                "owner_roles": list(roles),
                "engineer_hours": hours,
                "deliverables": list(delivs),
                "exit_gate": gate,
            }
        )

    # Approximate quarterly engineering cost at Saffron's USD 2,829 / 160h = USD 17.68/hr loaded
    hourly_rate_usd = 2829.0 / 160.0
    sprint_cost_usd = round(total_hours * hourly_rate_usd, 2)

    return {
        "estate_name": shock_report.estate_name,
        "quarter_label": shock_report.quarter_label,
        "estate_mode": estate_mode,
        "urgency": shock_report.urgency,
        "triggered_count": shock_report.triggered_count,
        "affected_frameworks": list(shock_report.affected_frameworks),
        "active_execution_days": active_days,
        "total_engineer_hours": round(total_hours, 1),
        "estimated_sprint_cost_usd": sprint_cost_usd,
        "maturity_band": maturity_report["maturity_band"],
        "weakest_discipline_focus": maturity_report["weakest_discipline_id"],
        "days": days,
    }
