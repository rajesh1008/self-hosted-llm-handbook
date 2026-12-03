"""Multi-objective Pareto solver, sensitivity analysis, triggers and Selection Record ADR.

Provides:
1. Exact 3-objective Pareto frontier extraction over
   (maximise quality q, minimise CPCA, minimise p95 latency) with dominance
   witnesses so engineers can see *which* candidate strictly dominates another.
2. Sensitivity and regime-flip sweeps over tokenizer fertility k, error cost
   C_err and GPU utilisation u — proving analytically when the CPCA-optimal
   winner flips without ever reviving a candidate eliminated by a hard gate.
3. Re-evaluation trigger engine enforcing quarterly cadence plus event-driven
   re-runs (new model family, licence mutation, drift/severe-failure alert,
   hardware refresh).
4. Immutable SHA-256-sealed Selection Record ADR generator designed to survive
   staff turnover and rapid open-weight release cycles.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shlh.funnel.catalog import WorkloadSpec
from shlh.funnel.gates import (
    CandidateFunnelTrace,
    FunnelResult,
    compute_cpca,
)


@dataclass(frozen=True)
class SensitivityPoint:
    """One grid point in a fertility, error-cost or utilisation sensitivity sweep."""

    parameter_value: float
    winner_model_id: str
    winner_cpca_usd: float
    candidate_cpca_map: Dict[str, float]


@dataclass(frozen=True)
class ReevaluationEvent:
    """An external or operational event evaluated against trigger policy."""

    event_id: str
    event_type: str  # "quarterly_schedule", "new_release", "licence_change",
    #                  "drift_alert", "hardware_refresh", "engine_deprecation"
    description: str
    days_since_last_run: int = 0
    claimed_cpca_reduction_pct: float = 0.0
    claimed_quality_gain_pts: float = 0.0
    affects_promoted_licence: bool = False
    observed_severe_failure_rate: float = 0.0
    hardware_cost_delta_pct: float = 0.0


@dataclass(frozen=True)
class TriggerDecision:
    """Deterministic decision on whether to trigger a full funnel re-run."""

    event_id: str
    should_rerun: bool
    scope: str  # "none", "stage1_audit", "stage3_4_rescore", "full_funnel"
    triggered_rules: Tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class SelectionRecordADR:
    """Immutable Architecture Decision Record for a completed selection funnel."""

    adr_id: str
    recorded_date: str
    next_review_date: str
    organisation: str
    workload_id: str
    promoted_winner_id: Optional[str]
    shortlist_ids: Tuple[str, ...]
    stage_survivor_counts: Dict[int, int]
    pareto_frontier_ids: Tuple[str, ...]
    content_sha256: str
    payload: Dict[str, Any]
    markdown: str


def _dominates(a: CandidateFunnelTrace, b: CandidateFunnelTrace) -> bool:
    """Return True iff candidate a strictly Pareto-dominates candidate b.

    Objectives:
      1. Maximise quality_rate (higher is better)
      2. Minimise cpca_usd (lower is better)
      3. Minimise e2e_ms_p95 (lower is better)

    a dominates b iff a is at least as good on all three objectives and
    strictly better on at least one.
    """
    assert a.economics is not None and b.economics is not None
    assert a.memory_envelope is not None and b.memory_envelope is not None

    ge_qual = a.economics.quality_rate >= b.economics.quality_rate
    le_cpca = a.economics.cpca_usd <= b.economics.cpca_usd
    le_lat = a.memory_envelope.e2e_ms_p95 <= b.memory_envelope.e2e_ms_p95

    strictly_better = (
        (a.economics.quality_rate > b.economics.quality_rate)
        or (a.economics.cpca_usd < b.economics.cpca_usd)
        or (a.memory_envelope.e2e_ms_p95 < b.memory_envelope.e2e_ms_p95)
    )
    return ge_qual and le_cpca and le_lat and strictly_better


def compute_pareto_frontier(
    survivors: Sequence[CandidateFunnelTrace],
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Compute Pareto-optimal candidate IDs and exact dominance witnesses."""
    valid = [
        t for t in survivors if t.economics is not None and t.memory_envelope is not None
    ]
    dominance_map: Dict[str, List[str]] = {t.model.model_id: [] for t in valid}

    for b in valid:
        for a in valid:
            if a.model.model_id == b.model.model_id:
                continue
            if _dominates(a, b):
                dominance_map[b.model.model_id].append(a.model.model_id)

    frontier = [
        t.model.model_id
        for t in sorted(valid, key=lambda x: x.economics.cpca_usd)  # type: ignore[union-attr]
        if len(dominance_map[t.model.model_id]) == 0
    ]
    return frontier, dominance_map


def sweep_fertility_sensitivity(
    result: FunnelResult,
    fertility_grid: Sequence[float],
    target_model_ids: Optional[Sequence[str]] = None,
) -> List[SensitivityPoint]:
    """Sweep tokenizer fertility ratio k across Stage-5 survivors only.

    Hard-gate invariant: candidates eliminated at Stages 1-4 are NEVER included
    in sensitivity sweeps. By default, sweeps the multiplier applied to each
    survivor's baseline fertility (or overrides k uniformly if evaluating a
    single-language shift). Here each survivor's fertility scales as:
      - If a candidate is Indic-optimised (fertility < 0.90), its relative
        fertility rises at half the slope of English-centric tokenizers when
        non-English traffic grows, modelling real multilingual divergence.
    """
    spec = result.workload
    eligible = [
        t
        for t in result.traces
        if t.eliminated_at_stage is None
        and t.memory_envelope is not None
        and (target_model_ids is None or t.model.model_id in target_model_ids)
    ]
    points: List[SensitivityPoint] = []
    for k_mult in fertility_grid:
        cpca_map: Dict[str, float] = {}
        for t in eligible:
            obs = spec.evals[t.model.model_id]
            # Scale candidate fertility relative to English-heavy baseline (k=1.0).
            # Indic-optimised tokenizers (k_base < 0.90) grow at 0.35x the slope
            # when Indic document share increases.
            if obs.measured_fertility_k < 0.90:
                eff_k = obs.measured_fertility_k * (1.0 + 0.35 * (k_mult - 1.0))
            else:
                eff_k = obs.measured_fertility_k * k_mult
            eff_k = max(0.50, eff_k)
            econ = compute_cpca(
                t.model,
                spec,
                obs,
                t.memory_envelope,  # type: ignore[arg-type]
                fertility_override=eff_k,
            )
            cpca_map[t.model.model_id] = econ.cpca_usd
        winner = min(cpca_map, key=lambda mid: cpca_map[mid])
        points.append(
            SensitivityPoint(
                parameter_value=round(float(k_mult), 4),
                winner_model_id=winner,
                winner_cpca_usd=cpca_map[winner],
                candidate_cpca_map=cpca_map,
            )
        )
    return points


def find_fertility_crossover(
    result: FunnelResult,
    model_a_id: str,
    model_b_id: str,
    k_min: float = 0.70,
    k_max: float = 2.60,
    steps: int = 1900,
) -> Optional[float]:
    """Locate the fertility multiplier k where model_a and model_b have equal CPCA."""
    grid = [k_min + i * (k_max - k_min) / steps for i in range(steps + 1)]
    sweep = sweep_fertility_sensitivity(
        result, grid, target_model_ids=(model_a_id, model_b_id)
    )
    prev_diff: Optional[float] = None
    prev_k: Optional[float] = None
    for pt in sweep:
        diff = pt.candidate_cpca_map[model_a_id] - pt.candidate_cpca_map[model_b_id]
        if prev_diff is not None and prev_k is not None:
            if diff == 0.0 or (prev_diff < 0.0 < diff) or (prev_diff > 0.0 > diff):
                # Linear interpolation between adjacent grid points
                denom = abs(prev_diff) + abs(diff)
                frac = abs(prev_diff) / denom if denom > 0 else 0.5
                return round(prev_k + frac * (pt.parameter_value - prev_k), 4)
        prev_diff = diff
        prev_k = pt.parameter_value
    return None


def find_error_cost_crossover(
    c_inf_a: float,
    q_a: float,
    c_inf_b: float,
    q_b: float,
) -> Optional[float]:
    """Closed-form error cost C_err* where CPCA(A) == CPCA(B).

    From CPCA = (C_inf + (1 - q) * C_err) / q = C_inf/q + (1/q - 1) * C_err:
        C_inf_a/q_a + (1/q_a - 1) * C_err = C_inf_b/q_b + (1/q_b - 1) * C_err
        C_err* = (C_inf_b/q_b - C_inf_a/q_a) / (1/q_a - 1/q_b)

    Returns None if q_a == q_b or if the crossover is negative (one model
    strictly cheaper in both compute and error rate).
    """
    if abs(q_a - q_b) < 1e-12:
        return None
    num = (c_inf_b / q_b) - (c_inf_a / q_a)
    den = (1.0 / q_a) - (1.0 / q_b)
    c_star = num / den
    if c_star < 0.0:
        return None
    return round(c_star, 6)


def sweep_error_cost_and_utilisation(
    result: FunnelResult,
    error_cost_grid: Sequence[float],
    utilisation_grid: Sequence[float],
) -> Dict[str, Any]:
    """Compute a 2D winner phase map over (GPU utilisation u, error cost C_err).

    Only Stage-5 survivors participate; eliminated candidates can never appear.
    """
    spec = result.workload
    eligible = [
        t
        for t in result.traces
        if t.eliminated_at_stage is None and t.memory_envelope is not None
    ]
    winner_grid: List[List[str]] = []
    winner_counts: Dict[str, int] = {}

    for c_err in error_cost_grid:
        row: List[str] = []
        for u in utilisation_grid:
            best_id = ""
            best_cpca = float("inf")
            for t in eligible:
                obs = spec.evals[t.model.model_id]
                econ = compute_cpca(
                    t.model,
                    spec,
                    obs,
                    t.memory_envelope,  # type: ignore[arg-type]
                    error_cost_override=c_err,
                    utilisation_override=u,
                )
                if econ.cpca_usd < best_cpca:
                    best_cpca = econ.cpca_usd
                    best_id = t.model.model_id
            row.append(best_id)
            winner_counts[best_id] = winner_counts.get(best_id, 0) + 1
        winner_grid.append(row)

    return {
        "error_cost_grid": [round(float(x), 4) for x in error_cost_grid],
        "utilisation_grid": [round(float(x), 4) for x in utilisation_grid],
        "winner_grid": winner_grid,
        "winner_cell_counts": winner_counts,
        "eligible_models": [t.model.model_id for t in eligible],
    }


def evaluate_reevaluation_triggers(
    events: Sequence[ReevaluationEvent],
    spec: WorkloadSpec,
    cadence_days: int = 90,
    min_cpca_improvement_pct: float = 20.0,
    min_quality_gain_pts: float = 1.5,
    min_hardware_cost_delta_pct: float = 25.0,
) -> List[TriggerDecision]:
    """Evaluate operational and release events against explicit re-run rules.

    Designed so the selection process survives rapid model releases without
    benchmark-chasing churn and survives staff turnover through written rules.
    """
    decisions: List[TriggerDecision] = []
    for ev in events:
        rules: List[str] = []
        scope = "none"

        if ev.event_type == "quarterly_schedule" and ev.days_since_last_run >= cadence_days:
            rules.append(f"cadence_due:{ev.days_since_last_run}d>={cadence_days}d")
            scope = "full_funnel"

        elif ev.event_type == "licence_change" and ev.affects_promoted_licence:
            rules.append("promoted_licence_mutated")
            scope = "stage1_audit"

        elif ev.event_type == "drift_alert":
            if ev.observed_severe_failure_rate > spec.max_severe_failure_rate:
                rules.append(
                    f"severe_failure_breach:{ev.observed_severe_failure_rate:.4f}>{spec.max_severe_failure_rate:.4f}"
                )
                scope = "full_funnel"

        elif ev.event_type == "new_release":
            if ev.claimed_cpca_reduction_pct >= min_cpca_improvement_pct:
                rules.append(
                    f"cpca_step_change:{ev.claimed_cpca_reduction_pct:.1f}%>={min_cpca_improvement_pct:.1f}%"
                )
            if ev.claimed_quality_gain_pts >= min_quality_gain_pts:
                rules.append(
                    f"quality_step_change:+{ev.claimed_quality_gain_pts:.1f}pts>={min_quality_gain_pts:.1f}pts"
                )
            if rules:
                scope = "full_funnel"

        elif ev.event_type == "hardware_refresh":
            if abs(ev.hardware_cost_delta_pct) >= min_hardware_cost_delta_pct:
                rules.append(
                    f"hardware_economics_shift:{ev.hardware_cost_delta_pct:+.1f}%"
                )
                scope = "stage3_4_rescore"

        elif ev.event_type == "engine_deprecation":
            rules.append("serving_engine_eol")
            scope = "stage3_4_rescore"

        should_rerun = len(rules) > 0
        rationale = (
            f"Trigger fired ({scope}): {', '.join(rules)}."
            if should_rerun
            else "No trigger threshold crossed; record in tracker and hold until quarterly review."
        )
        decisions.append(
            TriggerDecision(
                event_id=ev.event_id,
                should_rerun=should_rerun,
                scope=scope,
                triggered_rules=tuple(rules),
                rationale=rationale,
            )
        )
    return decisions


def build_selection_record_adr(
    result: FunnelResult,
    adr_id: str,
    recorded_date: str = "2026-12-03",
    next_review_date: str = "2027-03-03",
    owner_role: str = "Platform Technical Owner",
    approver_roles: Sequence[str] = ("Head of Engineering", "Data Protection Officer", "CISO"),
) -> SelectionRecordADR:
    """Generate a canonical, SHA-256-sealed Selection Record ADR."""
    spec = result.workload
    shortlist_details: List[Dict[str, Any]] = []
    for t in result.traces:
        if t.model.model_id in result.shortlist_ids:
            shortlist_details.append(
                {
                    "rank": t.promoted_rank,
                    "model_id": t.model.model_id,
                    "family": t.model.family,
                    "licence": t.model.licence_name,
                    "origin": t.model.origin_country,
                    "quant": t.memory_envelope.quant_used if t.memory_envelope else None,
                    "weights_gb": t.memory_envelope.weights_gb if t.memory_envelope else None,
                    "max_slots": t.memory_envelope.max_concurrent_slots if t.memory_envelope else None,
                    "ttft_p95_ms": t.memory_envelope.ttft_ms_p95 if t.memory_envelope else None,
                    "e2e_p95_ms": t.memory_envelope.e2e_ms_p95 if t.memory_envelope else None,
                    "quality_rate": t.economics.quality_rate if t.economics else None,
                    "wilson_lower_95": t.economics.wilson_lower_95 if t.economics else None,
                    "severe_failure_rate": t.economics.severe_failure_rate if t.economics else None,
                    "cpca_usd": t.economics.cpca_usd if t.economics else None,
                    "monthly_economic_cost_usd": (
                        t.economics.monthly_total_economic_cost_usd if t.economics else None
                    ),
                    "is_pareto_optimal": t.is_pareto_optimal,
                }
            )
    shortlist_details.sort(key=lambda x: x["rank"] or 99)

    payload: Dict[str, Any] = {
        "adr_id": adr_id,
        "recorded_date": recorded_date,
        "next_review_date": next_review_date,
        "organisation": spec.organisation,
        "workload_id": spec.workload_id,
        "hardware_target": spec.hardware.target_id,
        "owner_role": owner_role,
        "approver_roles": list(approver_roles),
        "hard_gates": {
            "require_osi_only": spec.require_osi_only,
            "require_external_api_rights": spec.require_external_api_rights,
            "require_airgap_license_mirror": spec.require_airgap_license_mirror,
            "required_modalities": list(spec.required_modalities),
            "min_context_tokens": spec.min_context_tokens,
            "target_concurrency": spec.target_concurrency,
            "max_ttft_ms": spec.max_ttft_ms,
            "max_p95_e2e_ms": spec.max_p95_e2e_ms,
            "min_quality_rate": spec.min_quality_rate,
            "max_severe_failure_rate": spec.max_severe_failure_rate,
        },
        "stage_survivor_counts": {str(k): v for k, v in result.stage_survivor_counts.items()},
        "pareto_frontier_ids": list(result.pareto_frontier_ids),
        "promoted_winner_id": result.promoted_winner_id,
        "shortlist": shortlist_details,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    lines = [
        f"# {adr_id}: Model Selection Record — {spec.title}",
        "",
        f"- **Organisation:** {spec.organisation}",
        f"- **Workload:** `{spec.workload_id}` on `{spec.hardware.label}`",
        f"- **Recorded:** {recorded_date} | **Next scheduled re-run:** {next_review_date}",
        f"- **Owner role:** {owner_role} | **Approvers:** {', '.join(approver_roles)}",
        f"- **Promoted winner:** `{result.promoted_winner_id}`",
        f"- **Warm runner-ups:** {', '.join(f'`{m}`' for m in result.shortlist_ids[1:]) or 'none'}",
        f"- **Record SHA-256:** `{digest}`",
        "",
        "## Funnel Attrition",
        f"32 candidates -> S1: {result.stage_survivor_counts[1]} -> "
        f"S2: {result.stage_survivor_counts[2]} -> S3: {result.stage_survivor_counts[3]} -> "
        f"S4: {result.stage_survivor_counts[4]} -> S5: {result.stage_survivor_counts[5]}",
        "",
        "## Finalist Scorecard",
        "| Rank | Model | Licence | Quality | Wilson 95% LB | Severe | CPCA (USD) | p95 E2E (ms) | Pareto |",
        "|---:|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for item in shortlist_details:
        lines.append(
            f"| {item['rank']} | `{item['model_id']}` | {item['licence']} | "
            f"{item['quality_rate']*100:.2f}% | {item['wilson_lower_95']*100:.2f}% | "
            f"{item['severe_failure_rate']*100:.2f}% | ${item['cpca_usd']:.5f} | "
            f"{item['e2e_p95_ms']:.0f} | {'Yes' if item['is_pareto_optimal'] else 'No'} |"
        )

    return SelectionRecordADR(
        adr_id=adr_id,
        recorded_date=recorded_date,
        next_review_date=next_review_date,
        organisation=spec.organisation,
        workload_id=spec.workload_id,
        promoted_winner_id=result.promoted_winner_id,
        shortlist_ids=tuple(result.shortlist_ids),
        stage_survivor_counts=dict(result.stage_survivor_counts),
        pareto_frontier_ids=tuple(result.pareto_frontier_ids),
        content_sha256=digest,
        payload=payload,
        markdown="\n".join(lines),
    )
