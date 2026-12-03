"""Bradley-Terry / Elo rating solver, style-confounding regression,
bootstrap confidence-interval rank bands, and Goodhart's Law drift simulator.

All algorithms are deterministic when seeded and use only the Python standard
library so Tier T0 CPU labs reproduce identically across platforms.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

ELO_SCALE = 400.0 / math.log(10.0)  # ~173.71779276130073


@dataclass(frozen=True)
class PairwiseMatch:
    """Single pairwise evaluation outcome between two models.

    outcome: 1.0 if model_a wins, 0.0 if model_b wins, 0.5 for a tie.
    style_diffs: optional mapping of style feature differences (feature_a - feature_b),
        e.g. {"log_len": +0.65, "markdown_density": +1.2, "bullet_list": +1.0}.
    """

    model_a: str
    model_b: str
    outcome: float
    style_diffs: Mapping[str, float] | None = None


@dataclass(frozen=True)
class RatingResult:
    """Point estimate and optional bootstrap uncertainty for one model."""

    model: str
    theta: float
    elo: float
    ci_low: float
    ci_high: float
    point_rank: int
    rank_low: int
    rank_high: int
    games: int
    win_rate: float


@dataclass(frozen=True)
class StyleControlledResult:
    """Joint Bradley-Terry fit controlling for style covariates."""

    models: Tuple[str, ...]
    raw_elo: Dict[str, float]
    controlled_elo: Dict[str, float]
    elo_shift: Dict[str, float]
    style_betas: Dict[str, float]
    style_se: Dict[str, float]
    raw_log_likelihood: float
    controlled_log_likelihood: float
    iterations: int


@dataclass(frozen=True)
class GoodhartPoint:
    """Single point on a Goodhart's Law optimisation trajectory."""

    optimisation_step: float
    true_capability: float
    proxy_leaderboard_score: float
    true_task_utility: float
    divergence_gap: float


def expected_win_prob(elo_a: float, elo_b: float) -> float:
    """Return Bradley-Terry / Elo win probability P(A beats B)."""
    diff = (elo_a - elo_b) / 400.0
    if diff >= 30.0:
        return 1.0
    if diff <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.pow(10.0, -diff))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-14:
            raise ValueError("Singular or ill-conditioned linear system in BT solver.")
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
        pivot = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def fit_bradley_terry(
    matches: Sequence[PairwiseMatch],
    models: Sequence[str] | None = None,
    *,
    base_elo: float = 1200.0,
    l2_reg: float = 1e-3,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """Fit Bradley-Terry log-strengths (theta) and Elo ratings by penalised MLE.

    Uses Newton-Raphson with ridge penalty ``0.5 * l2_reg * sum(theta_i^2)``
    anchored via mean(theta) == 0. Returns ``(theta_map, elo_map, log_likelihood)``.
    """
    if not matches:
        raise ValueError("matches must be non-empty.")

    if models is None:
        seen: Dict[str, None] = {}
        for m in matches:
            seen[m.model_a] = None
            seen[m.model_b] = None
        model_list = sorted(seen.keys())
    else:
        model_list = list(models)
    if len(model_list) < 2:
        raise ValueError("At least two models are required.")

    idx = {name: i for i, name in enumerate(model_list)}
    n = len(model_list)

    # Aggregate pairwise win and count matrices for fast likelihood/Hessian evaluation
    wins = [[0.0] * n for _ in range(n)]
    counts = [[0.0] * n for _ in range(n)]
    for m in matches:
        if m.model_a not in idx or m.model_b not in idx:
            raise ValueError(f"Unknown model in match: {m.model_a} vs {m.model_b}")
        if m.model_a == m.model_b:
            raise ValueError("Self-play match with identical models is invalid.")
        if not (0.0 <= m.outcome <= 1.0):
            raise ValueError(f"Match outcome must lie in [0, 1], got {m.outcome}")
        ia, ib = idx[m.model_a], idx[m.model_b]
        wins[ia][ib] += m.outcome
        wins[ib][ia] += 1.0 - m.outcome
        counts[ia][ib] += 1.0
        counts[ib][ia] += 1.0

    # Parameterise theta[0..n-2] freely and pin theta[n-1] = -sum(theta[0..n-2])?
    # Simpler and symmetric: solve full n x n with zero-sum Lagrange constraint or
    # fix theta[n-1] = 0 during Newton steps and re-centre afterwards.
    theta = [0.0] * n
    dim = n - 1  # free parameters theta[0..n-2], theta[n-1] anchored at 0

    for _ in range(max_iter):
        grad = [0.0] * dim
        hess = [[0.0] * dim for _ in range(dim)]
        for i in range(n):
            for j in range(i + 1, n):
                nij = counts[i][j]
                if nij == 0.0:
                    continue
                p = _sigmoid(theta[i] - theta[j])
                wij = wins[i][j]
                diff_w = wij - nij * p
                info = nij * p * (1.0 - p)
                if i < dim:
                    grad[i] += diff_w
                    hess[i][i] += info
                if j < dim:
                    grad[j] -= diff_w
                    hess[j][j] += info
                if i < dim and j < dim:
                    hess[i][j] -= info
                    hess[j][i] -= info

        # Ridge penalty around current mean to keep symmetric regularisation
        mean_t = sum(theta) / n
        for i in range(dim):
            grad[i] -= l2_reg * (theta[i] - mean_t)
            hess[i][i] += l2_reg

        step = _solve_linear_system(hess, grad)
        max_step = max(abs(s) for s in step)
        # Backtracking damping if step is huge
        scale = 1.0 if max_step <= 2.0 else 2.0 / max_step
        for i in range(dim):
            theta[i] += scale * step[i]
        if max_step < tol:
            break

    # Centre theta so sum(theta) == 0
    mean_t = sum(theta) / n
    theta = [t - mean_t for t in theta]

    ll = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            nij = counts[i][j]
            if nij == 0.0:
                continue
            p = max(1e-15, min(1.0 - 1e-15, _sigmoid(theta[i] - theta[j])))
            wij = wins[i][j]
            ll += wij * math.log(p) + (nij - wij) * math.log(1.0 - p)

    theta_map = {model_list[i]: theta[i] for i in range(n)}
    elo_map = {model_list[i]: base_elo + ELO_SCALE * theta[i] for i in range(n)}
    return theta_map, elo_map, ll


def bootstrap_bradley_terry(
    matches: Sequence[PairwiseMatch],
    models: Sequence[str] | None = None,
    *,
    n_bootstrap: int = 300,
    ci_level: float = 0.95,
    base_elo: float = 1200.0,
    l2_reg: float = 1e-3,
    seed: int = 20261203,
) -> Tuple[List[RatingResult], Dict[str, object]]:
    """Compute Bradley-Terry point ratings, bootstrap CIs, and rank-overlap bands.

    Returns ``(sorted_results, diagnostics)`` where diagnostics reports the number
    of overlapping CI pairs and the count of statistically separable rank tiers.
    """
    if n_bootstrap < 20:
        raise ValueError("n_bootstrap must be at least 20.")
    if not (0.5 < ci_level < 1.0):
        raise ValueError("ci_level must lie strictly between 0.5 and 1.0.")

    theta_pt, elo_pt, ll_pt = fit_bradley_terry(
        matches, models=models, base_elo=base_elo, l2_reg=l2_reg
    )
    model_list = list(elo_pt.keys())
    n_matches = len(matches)

    games: Dict[str, int] = {m: 0 for m in model_list}
    wins_total: Dict[str, float] = {m: 0.0 for m in model_list}
    for m in matches:
        games[m.model_a] += 1
        games[m.model_b] += 1
        wins_total[m.model_a] += m.outcome
        wins_total[m.model_b] += 1.0 - m.outcome

    rng = random.Random(seed)
    boot_elos: Dict[str, List[float]] = {m: [] for m in model_list}
    boot_ranks: Dict[str, List[int]] = {m: [] for m in model_list}

    for _ in range(n_bootstrap):
        sample = [matches[rng.randrange(n_matches)] for _ in range(n_matches)]
        _, elo_b, _ = fit_bradley_terry(
            sample, models=model_list, base_elo=base_elo, l2_reg=max(l2_reg, 1e-2)
        )
        ranked = sorted(model_list, key=lambda name: (-elo_b[name], name))
        rank_of = {name: pos + 1 for pos, name in enumerate(ranked)}
        for name in model_list:
            boot_elos[name].append(elo_b[name])
            boot_ranks[name].append(rank_of[name])

    alpha = 1.0 - ci_level
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_bootstrap)))
    hi_idx = min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * n_bootstrap)) - 1)

    ordered_models = sorted(model_list, key=lambda name: (-elo_pt[name], name))
    results: List[RatingResult] = []
    for pos, name in enumerate(ordered_models, start=1):
        elos_s = sorted(boot_elos[name])
        ranks_s = sorted(boot_ranks[name])
        g = games[name]
        results.append(
            RatingResult(
                model=name,
                theta=theta_pt[name],
                elo=elo_pt[name],
                ci_low=elos_s[lo_idx],
                ci_high=elos_s[hi_idx],
                point_rank=pos,
                rank_low=ranks_s[lo_idx],
                rank_high=ranks_s[hi_idx],
                games=g,
                win_rate=(wins_total[name] / g) if g > 0 else 0.0,
            )
        )

    # Pairwise CI overlap and greedy resolved-tier count
    overlapping_pairs: List[Tuple[str, str]] = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a, b = results[i], results[j]
            if b.ci_high >= a.ci_low:
                overlapping_pairs.append((a.model, b.model))

    # Count non-overlapping tiers: start a new tier whenever next model's CI high
    # falls strictly below the current tier leader's CI low.
    tiers = 1
    tier_anchor_low = results[0].ci_low
    for r in results[1:]:
        if r.ci_high < tier_anchor_low:
            tiers += 1
            tier_anchor_low = r.ci_low

    mean_half_width = sum((r.ci_high - r.ci_low) / 2.0 for r in results) / len(results)
    diagnostics = {
        "log_likelihood": ll_pt,
        "n_matches": n_matches,
        "n_models": len(results),
        "n_bootstrap": n_bootstrap,
        "ci_level": ci_level,
        "overlapping_pairs_count": len(overlapping_pairs),
        "total_pairs_count": len(results) * (len(results) - 1) // 2,
        "overlapping_pairs": overlapping_pairs,
        "resolved_tiers": tiers,
        "mean_ci_half_width_elo": mean_half_width,
    }
    return results, diagnostics


def fit_style_controlled_bt(
    matches: Sequence[PairwiseMatch],
    style_features: Sequence[str],
    models: Sequence[str] | None = None,
    *,
    base_elo: float = 1200.0,
    l2_reg: float = 1e-3,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> StyleControlledResult:
    """Fit joint Bradley-Terry logistic regression controlling for style covariates.

    Model:
        logit P(A beats B | z_A - z_B) = (theta_A - theta_B) + beta^T (z_A - z_B)

    Decomposes raw Arena Elo into style-controlled capability Elo plus style-induced
    inflation (verbosity, markdown formatting, bulleted structure).
    """
    if not matches:
        raise ValueError("matches must be non-empty.")
    if not style_features:
        raise ValueError("style_features must be non-empty.")

    _, raw_elo, raw_ll = fit_bradley_terry(
        matches, models=models, base_elo=base_elo, l2_reg=l2_reg
    )
    model_list = tuple(sorted(raw_elo.keys()))
    n_models = len(model_list)
    n_feat = len(style_features)
    idx = {name: i for i, name in enumerate(model_list)}

    # Free params: theta[0..n_models-2] (anchor theta[n_models-1]=0) + beta[0..n_feat-1]
    n_theta_free = n_models - 1
    dim = n_theta_free + n_feat
    params = [0.0] * dim

    # Pre-extract feature vectors per match
    match_rows: List[Tuple[int, int, float, Tuple[float, ...]]] = []
    for m in matches:
        ia, ib = idx[m.model_a], idx[m.model_b]
        sd = m.style_diffs or {}
        feats = tuple(float(sd.get(f, 0.0)) for f in style_features)
        match_rows.append((ia, ib, m.outcome, feats))

    iters = 0
    hess: List[List[float]] = [[0.0] * dim for _ in range(dim)]
    for it in range(1, max_iter + 1):
        iters = it
        grad = [0.0] * dim
        hess = [[0.0] * dim for _ in range(dim)]
        for ia, ib, y, feats in match_rows:
            ta = params[ia] if ia < n_theta_free else 0.0
            tb = params[ib] if ib < n_theta_free else 0.0
            eta = ta - tb
            for k in range(n_feat):
                eta += params[n_theta_free + k] * feats[k]
            p = _sigmoid(eta)
            r = y - p
            w = p * (1.0 - p)

            # Sparse active indices for this observation
            active: List[Tuple[int, float]] = []
            if ia < n_theta_free:
                active.append((ia, 1.0))
            if ib < n_theta_free:
                active.append((ib, -1.0))
            for k in range(n_feat):
                fv = feats[k]
                if fv != 0.0:
                    active.append((n_theta_free + k, fv))

            for i_pos, vi in active:
                grad[i_pos] += r * vi
                for j_pos, vj in active:
                    hess[i_pos][j_pos] += w * vi * vj

        for d in range(dim):
            grad[d] -= l2_reg * params[d]
            hess[d][d] += l2_reg

        step = _solve_linear_system(hess, grad)
        max_step = max(abs(s) for s in step)
        scale = 1.0 if max_step <= 2.0 else 2.0 / max_step
        for d in range(dim):
            params[d] += scale * step[d]
        if max_step < tol:
            break

    # Invert Hessian for Wald SEs of style betas
    style_se: Dict[str, float] = {}
    for k, fname in enumerate(style_features):
        e_vec = [0.0] * dim
        e_vec[n_theta_free + k] = 1.0
        col = _solve_linear_system(hess, e_vec)
        var = max(0.0, col[n_theta_free + k])
        style_se[fname] = math.sqrt(var)

    raw_thetas = [params[i] for i in range(n_theta_free)] + [0.0]
    mean_t = sum(raw_thetas) / n_models
    centred_thetas = [t - mean_t for t in raw_thetas]
    controlled_elo = {
        model_list[i]: base_elo + ELO_SCALE * centred_thetas[i] for i in range(n_models)
    }
    elo_shift = {m: controlled_elo[m] - raw_elo[m] for m in model_list}
    style_betas = {
        style_features[k]: params[n_theta_free + k] for k in range(n_feat)
    }

    ctrl_ll = 0.0
    for ia, ib, y, feats in match_rows:
        eta = centred_thetas[ia] - centred_thetas[ib]
        for k in range(n_feat):
            eta += params[n_theta_free + k] * feats[k]
        p = max(1e-15, min(1.0 - 1e-15, _sigmoid(eta)))
        ctrl_ll += y * math.log(p) + (1.0 - y) * math.log(1.0 - p)

    return StyleControlledResult(
        models=model_list,
        raw_elo=raw_elo,
        controlled_elo=controlled_elo,
        elo_shift=elo_shift,
        style_betas=style_betas,
        style_se=style_se,
        raw_log_likelihood=raw_ll,
        controlled_log_likelihood=ctrl_ll,
        iterations=iters,
    )


def simulate_goodhart_drift(
    steps: Iterable[float] | None = None,
    *,
    base_capability: float = 72.0,
    true_gain_max: float = 11.0,
    true_gain_rate: float = 0.65,
    proxy_gaming_slope: float = 2.6,
    overfit_penalty_coeff: float = 0.24,
) -> List[GoodhartPoint]:
    """Simulate Goodhart's Law divergence under sustained leaderboard optimisation.

    As optimisation intensity g >= 0 increases:
      - Genuine capability improves with diminishing returns:
            C(g) = base + true_gain_max * (1 - exp(-true_gain_rate * g))
      - Public leaderboard proxy adds linear gaming/verbosity/template lift:
            S_pub(g) = min(99.5, C(g) + proxy_gaming_slope * g)
      - True production task utility suffers quadratic over-specialisation drag:
            U_task(g) = C(g) - overfit_penalty_coeff * g^2

    Produces the classic inverted-U true-utility curve alongside a monotonically
    rising public leaderboard score.
    """
    if steps is None:
        steps = [i * 0.5 for i in range(17)]  # 0.0 to 8.0 in 0.5 increments
    points: List[GoodhartPoint] = []
    for g in steps:
        if g < 0.0:
            raise ValueError("optimisation steps must be non-negative.")
        cap = base_capability + true_gain_max * (1.0 - math.exp(-true_gain_rate * g))
        proxy = min(99.5, cap + proxy_gaming_slope * g)
        utility = cap - overfit_penalty_coeff * (g * g)
        points.append(
            GoodhartPoint(
                optimisation_step=g,
                true_capability=cap,
                proxy_leaderboard_score=proxy,
                true_task_utility=utility,
                divergence_gap=proxy - utility,
            )
        )
    return points


def generate_synthetic_arena_matches(
    true_elos: Mapping[str, float],
    model_styles: Mapping[str, Mapping[str, float]],
    true_style_betas: Mapping[str, float],
    *,
    matches_per_pair: int = 50,
    tie_band: float = 0.08,
    seed: int = 20261203,
) -> List[PairwiseMatch]:
    """Generate synthetic crowdsourced Arena matches with style confounding.

    Used in Tier T0 labs to demonstrate how verbosity and markdown density inflate
    raw Elo ratings and how style-controlled Bradley-Terry recovers true strength.
    """
    rng = random.Random(seed)
    names = sorted(true_elos.keys())
    features = sorted(true_style_betas.keys())
    matches: List[PairwiseMatch] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ma, mb = names[i], names[j]
            theta_diff = (true_elos[ma] - true_elos[mb]) / ELO_SCALE
            for _ in range(matches_per_pair):
                # Per-match style realisation with mild Gaussian jitter around model mean
                diffs: Dict[str, float] = {}
                style_term = 0.0
                for f in features:
                    sa = model_styles[ma].get(f, 0.0) + rng.gauss(0.0, 0.20)
                    sb = model_styles[mb].get(f, 0.0) + rng.gauss(0.0, 0.20)
                    d = sa - sb
                    diffs[f] = d
                    style_term += true_style_betas[f] * d
                p_win = _sigmoid(theta_diff + style_term)
                u = rng.random()
                # Symmetric tie band around the decision threshold
                if abs(u - p_win) <= tie_band / 2.0:
                    outcome = 0.5
                elif u < p_win:
                    outcome = 1.0
                else:
                    outcome = 0.0
                matches.append(PairwiseMatch(ma, mb, outcome, diffs))
    return matches
