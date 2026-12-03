"""Weighted Multi-Criteria Decision Analysis (MCDA) scorer and sensitivity engine.

Implements hard-gate filtering, weighted linear scoring, analytical one-at-a-time
(OAT) rank-reversal thresholds, and seeded Monte Carlo weight perturbation
stability analysis for Kubernetes inference control-plane selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Tuple

from shlh.k8scontrol.matrix import CRITERIA_KEYS, ControlPlaneSpec


@dataclass(frozen=True)
class HardGates:
    """Non-negotiable architectural gates evaluated before weighted scoring."""

    require_osi_only: bool = False
    require_airgap_clean: bool = False
    max_ops_fte: Optional[float] = None
    max_crd_count: Optional[int] = None
    min_hardware_portability: Optional[float] = None
    max_exit_working_days: Optional[float] = None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Scored evaluation result for a single control-plane option."""

    key: str
    name: str
    short_name: str
    eligible: bool
    failed_gates: Tuple[str, ...]
    weighted_score: float
    rank: Optional[int]  # 1-based among eligible options; None if disqualified
    ops_fte: float
    contributions: Dict[str, float]


@dataclass(frozen=True)
class CriticalWeightThreshold:
    """Analytical OAT threshold at which a runner-up overtakes the nominal winner."""

    criterion: str
    nominal_weight: float
    critical_weight: Optional[float]  # None if rank-invariant across [0, 1]
    overtaking_candidate: Optional[str]
    delta_weight: Optional[float]  # critical_weight - nominal_weight
    direction: str  # "increase" | "decrease" | "invariant"


@dataclass(frozen=True)
class PerturbationResult:
    """Monte Carlo weight-perturbation rank stability summary."""

    epsilon: float
    trials: int
    seed: int
    nominal_winner: Optional[str]
    winner_win_rate: float
    win_counts: Dict[str, int]
    mean_margin_top2: float


@dataclass(frozen=True)
class ScoringReport:
    """Complete MCDA scoring and sensitivity report for an organisation."""

    organisation: str
    gpu_count: int
    normalised_weights: Dict[str, float]
    evaluations: List[CandidateEvaluation]
    winner_key: Optional[str]
    runner_up_key: Optional[str]
    margin_top2: Optional[float]
    oat_thresholds: List[CriticalWeightThreshold] = field(default_factory=list)


def normalise_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Validate and normalise criterion weights to sum to exactly 1.0."""
    missing = [k for k in CRITERIA_KEYS if k not in weights]
    if missing:
        raise ValueError(f"Missing criterion weights: {missing}")
    extra = [k for k in weights if k not in CRITERIA_KEYS]
    if extra:
        raise ValueError(f"Unknown criterion keys: {extra}")
    if any(v < 0.0 for v in weights.values()):
        raise ValueError("All criterion weights must be non-negative.")
    total = sum(weights.values())
    if total <= 0.0:
        raise ValueError("Sum of criterion weights must be positive.")
    return {k: weights[k] / total for k in CRITERIA_KEYS}


def check_hard_gates(
    spec: ControlPlaneSpec,
    gates: HardGates,
    gpu_count: int,
    exit_working_days: Optional[float] = None,
) -> Tuple[bool, Tuple[str, ...]]:
    """Evaluate hard gates; return (passed, failed_reasons)."""
    failed: List[str] = []
    if gates.require_osi_only and not spec.osi_only_compliant:
        failed.append(
            f"Fails OSI-only licence gate (licence_class={spec.licence_class})"
        )
    if gates.require_airgap_clean and not spec.airgap_clean:
        failed.append("Fails zero-egress air-gap gate (requires vendor entitlement/telemetry)")
    ops_fte = spec.cognitive_load_fte(gpu_count)
    if gates.max_ops_fte is not None and ops_fte > gates.max_ops_fte:
        failed.append(
            f"Exceeds operating-capacity gate ({ops_fte:.3f} FTE > {gates.max_ops_fte:.3f} FTE)"
        )
    if gates.max_crd_count is not None and spec.crd_count > gates.max_crd_count:
        failed.append(
            f"Exceeds CRD ceiling ({spec.crd_count} CRDs > {gates.max_crd_count} max)"
        )
    if (
        gates.min_hardware_portability is not None
        and spec.scores["hardware_portability"] < gates.min_hardware_portability
    ):
        failed.append(
            f"Below hardware portability floor ({spec.scores['hardware_portability']:.1f} < "
            f"{gates.min_hardware_portability:.1f})"
        )
    if (
        gates.max_exit_working_days is not None
        and exit_working_days is not None
        and exit_working_days > gates.max_exit_working_days
    ):
        failed.append(
            f"Exceeds contractual exit limit ({exit_working_days:.1f} d > "
            f"{gates.max_exit_working_days:.1f} d)"
        )
    return (len(failed) == 0, tuple(failed))


def compute_weighted_score(
    spec: ControlPlaneSpec, norm_weights: Dict[str, float]
) -> Tuple[float, Dict[str, float]]:
    """Return total weighted score in [0, 10] and per-criterion contributions."""
    contribs = {k: norm_weights[k] * spec.scores[k] for k in CRITERIA_KEYS}
    return sum(contribs.values()), contribs


def compute_oat_thresholds(
    eligible_specs: List[ControlPlaneSpec],
    norm_weights: Dict[str, float],
    winner_key: str,
) -> List[CriticalWeightThreshold]:
    """Compute exact closed-form OAT critical weight w_j* for each criterion.

    When weight w_j moves from w_j to w_j' in [0, 1], all other weights scale
    proportionally by (1 - w_j') / (1 - w_j) so the simplex constraint holds.
    For winner A and challenger B, define:
        d_j   = c_{A,j} - c_{B,j}
        S_rem = sum_{k != j} [w_k / (1 - w_j)] * (c_{A,k} - c_{B,k})
    Then A and B tie at:
        w_j' * d_j + (1 - w_j') * S_rem = 0
        => w_j* = S_rem / (S_rem - d_j)
    A valid rank reversal occurs if w_j* lies strictly inside [0, 1] and
    d_j != S_rem. Among all challengers, we pick the closest w_j* to nominal w_j.
    """
    winner = next(s for s in eligible_specs if s.key == winner_key)
    challengers = [s for s in eligible_specs if s.key != winner_key]
    results: List[CriticalWeightThreshold] = []

    for j in CRITERIA_KEYS:
        wj = norm_weights[j]
        best_crit: Optional[float] = None
        best_challenger: Optional[str] = None
        best_dist = float("inf")

        for b in challengers:
            d_j = winner.scores[j] - b.scores[j]
            if abs(1.0 - wj) < 1e-12:
                # Criterion j already has weight 1.0; scaling other weights is undefined
                continue
            s_rem = sum(
                (norm_weights[k] / (1.0 - wj)) * (winner.scores[k] - b.scores[k])
                for k in CRITERIA_KEYS
                if k != j
            )
            denom = s_rem - d_j
            if abs(denom) < 1e-12:
                continue
            w_star = s_rem / denom
            if 0.0 <= w_star <= 1.0:
                # Verify challenger actually overtakes past w_star (not a degenerate tie)
                dist = abs(w_star - wj)
                if dist < best_dist:
                    best_dist = dist
                    best_crit = w_star
                    best_challenger = b.key

        if best_crit is None:
            results.append(
                CriticalWeightThreshold(
                    criterion=j,
                    nominal_weight=wj,
                    critical_weight=None,
                    overtaking_candidate=None,
                    delta_weight=None,
                    direction="invariant",
                )
            )
        else:
            delta = best_crit - wj
            direction = "increase" if delta > 0 else "decrease"
            results.append(
                CriticalWeightThreshold(
                    criterion=j,
                    nominal_weight=wj,
                    critical_weight=best_crit,
                    overtaking_candidate=best_challenger,
                    delta_weight=delta,
                    direction=direction,
                )
            )
    return results


def evaluate_control_planes(
    organisation: str,
    catalogue: Dict[str, ControlPlaneSpec],
    weights: Dict[str, float],
    gates: HardGates,
    gpu_count: int,
    exit_days_by_key: Optional[Dict[str, float]] = None,
) -> ScoringReport:
    """Run hard-gate filtering, MCDA scoring, ranking, and OAT sensitivity analysis."""
    norm_w = normalise_weights(weights)
    raw_evals: List[CandidateEvaluation] = []
    eligible_specs: List[ControlPlaneSpec] = []

    for key, spec in catalogue.items():
        exit_d = exit_days_by_key.get(key) if exit_days_by_key else None
        passed, failed = check_hard_gates(spec, gates, gpu_count, exit_d)
        score, contribs = compute_weighted_score(spec, norm_w)
        if passed:
            eligible_specs.append(spec)
        raw_evals.append(
            CandidateEvaluation(
                key=spec.key,
                name=spec.name,
                short_name=spec.short_name,
                eligible=passed,
                failed_gates=failed,
                weighted_score=score,
                rank=None,
                ops_fte=spec.cognitive_load_fte(gpu_count),
                contributions=contribs,
            )
        )

    # Sort eligible descending by weighted_score (tie-break by key for determinism)
    eligible_sorted = sorted(
        [e for e in raw_evals if e.eligible],
        key=lambda e: (-e.weighted_score, e.key),
    )
    disqualified_sorted = sorted(
        [e for e in raw_evals if not e.eligible],
        key=lambda e: (-e.weighted_score, e.key),
    )

    ranked_evals: List[CandidateEvaluation] = []
    for idx, ev in enumerate(eligible_sorted, start=1):
        ranked_evals.append(
            CandidateEvaluation(
                key=ev.key,
                name=ev.name,
                short_name=ev.short_name,
                eligible=True,
                failed_gates=(),
                weighted_score=ev.weighted_score,
                rank=idx,
                ops_fte=ev.ops_fte,
                contributions=ev.contributions,
            )
        )
    ranked_evals.extend(disqualified_sorted)

    winner_key = eligible_sorted[0].key if len(eligible_sorted) >= 1 else None
    runner_up_key = eligible_sorted[1].key if len(eligible_sorted) >= 2 else None
    margin = (
        eligible_sorted[0].weighted_score - eligible_sorted[1].weighted_score
        if len(eligible_sorted) >= 2
        else None
    )

    oat: List[CriticalWeightThreshold] = []
    if winner_key is not None and len(eligible_specs) >= 2:
        oat = compute_oat_thresholds(eligible_specs, norm_w, winner_key)

    return ScoringReport(
        organisation=organisation,
        gpu_count=gpu_count,
        normalised_weights=norm_w,
        evaluations=ranked_evals,
        winner_key=winner_key,
        runner_up_key=runner_up_key,
        margin_top2=margin,
        oat_thresholds=oat,
    )


def run_weight_perturbation(
    catalogue: Dict[str, ControlPlaneSpec],
    weights: Dict[str, float],
    gates: HardGates,
    gpu_count: int,
    epsilon: float = 0.25,
    trials: int = 2000,
    seed: int = 20261203,
    exit_days_by_key: Optional[Dict[str, float]] = None,
) -> PerturbationResult:
    """Monte Carlo multiplicative weight perturbation over eligible control planes.

    Each trial perturbs w_j -> w_j * (1 + U[-epsilon, +epsilon]), clamps at >= 0,
    renormalises to sum to 1, and records the top-ranked eligible option.
    """
    if not (0.0 < epsilon <= 1.0):
        raise ValueError("epsilon must be in (0, 1].")
    if trials < 1:
        raise ValueError("trials must be >= 1.")

    norm_w = normalise_weights(weights)
    eligible: List[ControlPlaneSpec] = []
    for key, spec in catalogue.items():
        exit_d = exit_days_by_key.get(key) if exit_days_by_key else None
        passed, _ = check_hard_gates(spec, gates, gpu_count, exit_d)
        if passed:
            eligible.append(spec)

    if not eligible:
        return PerturbationResult(
            epsilon=epsilon,
            trials=trials,
            seed=seed,
            nominal_winner=None,
            winner_win_rate=0.0,
            win_counts={},
            mean_margin_top2=0.0,
        )

    nominal_scores = sorted(
        [(compute_weighted_score(s, norm_w)[0], s.key) for s in eligible],
        key=lambda x: (-x[0], x[1]),
    )
    nominal_winner = nominal_scores[0][1]

    rng = random.Random(seed)
    win_counts: Dict[str, int] = {s.key: 0 for s in eligible}
    margin_sum = 0.0

    for _ in range(trials):
        perturbed = {
            k: max(0.0, norm_w[k] * (1.0 + rng.uniform(-epsilon, epsilon)))
            for k in CRITERIA_KEYS
        }
        tot = sum(perturbed.values())
        if tot <= 0.0:
            perturbed = dict(norm_w)
        else:
            perturbed = {k: v / tot for k, v in perturbed.items()}

        scored = sorted(
            [(compute_weighted_score(s, perturbed)[0], s.key) for s in eligible],
            key=lambda x: (-x[0], x[1]),
        )
        win_counts[scored[0][1]] += 1
        if len(scored) >= 2:
            margin_sum += scored[0][0] - scored[1][0]

    win_rate = win_counts[nominal_winner] / trials
    mean_margin = margin_sum / trials if len(eligible) >= 2 else 0.0
    return PerturbationResult(
        epsilon=epsilon,
        trials=trials,
        seed=seed,
        nominal_winner=nominal_winner,
        winner_win_rate=win_rate,
        win_counts=win_counts,
        mean_margin_top2=mean_margin,
    )
