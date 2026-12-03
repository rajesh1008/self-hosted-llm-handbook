"""Inter-annotator agreement mathematics for golden-set rubric verification.

Implements from first principles:
- Cohen's kappa (nominal) with standard error, 95% CI, and PABAK diagnostic
- Weighted Cohen's kappa (linear and quadratic ordinal weights)
- Fleiss' kappa for m >= 2 fixed raters across k nominal categories
- Krippendorff's alpha for nominal, ordinal and interval scales with missing data
  and deterministic bootstrap confidence intervals
- Disagreement adjudication queue builder
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CohenKappaResult:
    """Complete diagnostic summary for two-rater Cohen's kappa."""

    n_items: int
    categories: Tuple[Any, ...]
    observed_agreement: float
    expected_agreement: float
    kappa: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    pabak: float  # Prevalence-Adjusted Bias-Adjusted Kappa (2*p_o - 1 for k=2, or generalised)
    confusion_matrix: Dict[str, Dict[str, int]]


@dataclass(frozen=True)
class FleissKappaResult:
    """Complete diagnostic summary for multi-rater Fleiss' kappa."""

    n_items: int
    n_raters: int
    categories: Tuple[Any, ...]
    mean_observed_agreement: float
    expected_agreement: float
    kappa: float
    standard_error: float
    z_score: float


@dataclass(frozen=True)
class KrippendorffAlphaResult:
    """Complete diagnostic summary for Krippendorff's alpha (supports missing ratings)."""

    n_items_used: int
    n_pairable_values: int
    metric: str
    observed_disagreement: float
    expected_disagreement: float
    alpha: float
    ci_95_low: Optional[float] = None
    ci_95_high: Optional[float] = None


def cohen_kappa(
    rater_a: Sequence[Hashable],
    rater_b: Sequence[Hashable],
    categories: Optional[Sequence[Hashable]] = None,
) -> CohenKappaResult:
    """Compute nominal Cohen's kappa, asymptotic SE (Fleiss-Cohen-Everitt), 95% CI and PABAK.

    kappa = (p_o - p_e) / (1 - p_e)
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("Rater sequences must have equal length.")
    n = len(rater_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences.")

    if categories is None:
        cats = tuple(sorted(set(rater_a) | set(rater_b), key=str))
    else:
        cats = tuple(categories)
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}

    mat = [[0 for _ in range(k)] for _ in range(k)]
    for a, b in zip(rater_a, rater_b):
        if a not in idx or b not in idx:
            raise ValueError(f"Rating ({a}, {b}) outside supplied categories {cats}.")
        mat[idx[a]][idx[b]] += 1

    row_sums = [sum(mat[i]) for i in range(k)]
    col_sums = [sum(mat[i][j] for i in range(k)) for j in range(k)]
    p_o = sum(mat[i][i] for i in range(k)) / n
    p_e = sum((row_sums[i] / n) * (col_sums[i] / n) for i in range(k))

    if abs(1.0 - p_e) < 1e-15:
        # Degenerate single-class marginal distribution
        kappa = 1.0 if abs(p_o - 1.0) < 1e-15 else 0.0
        se = 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
        # Fleiss, Cohen & Everitt (1969) large-sample variance for kappa != 0
        p_mat = [[mat[i][j] / n for j in range(k)] for i in range(k)]
        p_i_dot = [r / n for r in row_sums]
        p_dot_j = [c / n for c in col_sums]
        term_a = sum(
            p_mat[i][i] * (1.0 - (p_i_dot[i] + p_dot_j[i]) * (1.0 - kappa)) ** 2
            for i in range(k)
        )
        term_b = (1.0 - kappa) ** 2 * sum(
            p_mat[i][j] * (p_i_dot[j] + p_dot_j[i]) ** 2
            for i in range(k)
            for j in range(k)
            if i != j
        )
        term_c = (kappa - p_e * (1.0 - kappa)) ** 2
        var_k = max(0.0, (term_a + term_b - term_c) / (n * (1.0 - p_e) ** 2))
        se = math.sqrt(var_k)

    ci_low = max(-1.0, kappa - 1.959963984540054 * se)
    ci_high = min(1.0, kappa + 1.959963984540054 * se)
    # Generalised k-category PABAK: (k * p_o - 1) / (k - 1) for k >= 2 (equals 2*p_o - 1 when k = 2)
    pabak = ((k * p_o - 1.0) / (k - 1.0)) if k >= 2 else 1.0

    cm_dict: Dict[str, Dict[str, int]] = {
        str(cats[i]): {str(cats[j]): mat[i][j] for j in range(k)}
        for i in range(k)
    }
    return CohenKappaResult(
        n_items=n,
        categories=cats,
        observed_agreement=p_o,
        expected_agreement=p_e,
        kappa=kappa,
        standard_error=se,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        pabak=pabak,
        confusion_matrix=cm_dict,
    )


def weighted_cohen_kappa(
    rater_a: Sequence[int],
    rater_b: Sequence[int],
    weights: str = "quadratic",
    min_level: Optional[int] = None,
    max_level: Optional[int] = None,
) -> float:
    """Compute linear or quadratic weighted Cohen's kappa for ordered integer ratings."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    if weights not in ("linear", "quadratic"):
        raise ValueError("weights must be 'linear' or 'quadratic'.")

    lo = min(min(rater_a), min(rater_b)) if min_level is None else min_level
    hi = max(max(rater_a), max(rater_b)) if max_level is None else max_level
    span = hi - lo
    if span <= 0:
        return 1.0

    k = span + 1
    n = len(rater_a)
    mat = [[0 for _ in range(k)] for _ in range(k)]
    for a, b in zip(rater_a, rater_b):
        mat[a - lo][b - lo] += 1

    row_sums = [sum(mat[i]) for i in range(k)]
    col_sums = [sum(mat[i][j] for i in range(k)) for j in range(k)]

    obs_dis = 0.0
    exp_dis = 0.0
    for i in range(k):
        for j in range(k):
            d = abs(i - j) / span
            w_dis = d if weights == "linear" else d * d
            obs_dis += w_dis * (mat[i][j] / n)
            exp_dis += w_dis * (row_sums[i] / n) * (col_sums[j] / n)

    if abs(exp_dis) < 1e-15:
        return 1.0 if abs(obs_dis) < 1e-15 else 0.0
    return 1.0 - (obs_dis / exp_dis)


def fleiss_kappa(
    ratings_matrix: Sequence[Sequence[Hashable]],
    categories: Optional[Sequence[Hashable]] = None,
) -> FleissKappaResult:
    """Compute Fleiss' kappa for N items each rated by the same fixed number m >= 2 of raters.

    Parameters
    ----------
    ratings_matrix:
        Sequence of N items, where each item is a sequence of m category labels.
    """
    n_items = len(ratings_matrix)
    if n_items == 0:
        raise ValueError("ratings_matrix must not be empty.")
    m = len(ratings_matrix[0])
    if m < 2:
        raise ValueError("Fleiss' kappa requires at least 2 raters per item.")
    for idx_row, row in enumerate(ratings_matrix):
        if len(row) != m:
            raise ValueError(
                f"Item {idx_row} has {len(row)} ratings; Fleiss' kappa requires a constant {m} raters per item. "
                "Use krippendorff_alpha for variable rater counts or missing ratings."
            )

    if categories is None:
        all_vals = {val for row in ratings_matrix for val in row}
        cats = tuple(sorted(all_vals, key=str))
    else:
        cats = tuple(categories)
    k = len(cats)
    c_idx = {c: i for i, c in enumerate(cats)}

    counts = [[0 for _ in range(k)] for _ in range(n_items)]
    for i, row in enumerate(ratings_matrix):
        for val in row:
            if val not in c_idx:
                raise ValueError(f"Rating '{val}' not in categories {cats}.")
            counts[i][c_idx[val]] += 1

    # Category marginal proportions p_j
    total_ratings = n_items * m
    p_j = [sum(counts[i][j] for i in range(n_items)) / total_ratings for j in range(k)]
    p_e = sum(p * p for p in p_j)

    # Per-item agreement P_i
    p_i = [
        (sum(c * c for c in counts[i]) - m) / (m * (m - 1))
        for i in range(n_items)
    ]
    p_bar = sum(p_i) / n_items

    if abs(1.0 - p_e) < 1e-15:
        kappa = 1.0 if abs(p_bar - 1.0) < 1e-15 else 0.0
        se = 0.0
        z = 0.0
    else:
        kappa = (p_bar - p_e) / (1.0 - p_e)
        # Fleiss, Nee & Landis (1979) null-hypothesis variance of Fleiss' kappa
        sum_p2 = p_e
        sum_p3 = sum(p ** 3 for p in p_j)
        num = 2.0 * (sum_p2 - (2.0 * m - 3.0) * (sum_p2 ** 2) + 2.0 * (m - 2.0) * sum_p3)
        den = n_items * m * (m - 1) * ((1.0 - sum_p2) ** 2)
        se = math.sqrt(max(0.0, num / den)) if den > 0 else 0.0
        z = kappa / se if se > 0 else 0.0

    return FleissKappaResult(
        n_items=n_items,
        n_raters=m,
        categories=cats,
        mean_observed_agreement=p_bar,
        expected_agreement=p_e,
        kappa=kappa,
        standard_error=se,
        z_score=z,
    )


def _krippendorff_alpha_core(
    units: Sequence[Sequence[Any]],
    metric: str,
) -> Tuple[int, int, float, float, float]:
    """Compute Krippendorff's alpha from a list of per-unit non-missing rating lists.

    Uses the exact coincidence-matrix formulation (Krippendorff 2011):
        alpha = 1 - D_o / D_e
    """
    valid_units = [u for u in units if len(u) >= 2]
    if not valid_units:
        raise ValueError("Krippendorff's alpha requires at least one item with >= 2 non-missing ratings.")

    if metric == "nominal":
        values = sorted({v for u in valid_units for v in u}, key=str)
    else:
        try:
            values = sorted({float(v) for u in valid_units for v in u})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Metric '{metric}' requires numeric values.") from exc

    k = len(values)
    val_idx = {v: i for i, v in enumerate(values)}

    # Build coincidence matrix O[c][q]
    coinc = [[0.0 for _ in range(k)] for _ in range(k)]
    n_total = 0
    for u in valid_units:
        m_u = len(u)
        n_total += m_u
        u_mapped = [val_idx[v if metric == "nominal" else float(v)] for v in u]
        # Count occurrences within unit u
        local_counts: Dict[int, int] = {}
        for idx_v in u_mapped:
            local_counts[idx_v] = local_counts.get(idx_v, 0) + 1
        denom = float(m_u - 1)
        for c, n_c in local_counts.items():
            # Diagonal pairs: c paired with c inside same unit
            if n_c > 1:
                coinc[c][c] += (n_c * (n_c - 1)) / denom
            for q, n_q in local_counts.items():
                if c != q:
                    coinc[c][q] += (n_c * n_q) / denom

    # Marginals n_c = sum_q O[c][q]
    n_c_vec = [sum(coinc[c]) for c in range(k)]

    # Difference function delta^2(c, q)
    delta2 = [[0.0 for _ in range(k)] for _ in range(k)]
    if metric == "nominal":
        for c in range(k):
            for q in range(k):
                delta2[c][q] = 0.0 if c == q else 1.0
    elif metric == "interval":
        for c in range(k):
            for q in range(k):
                diff = float(values[c]) - float(values[q])
                delta2[c][q] = diff * diff
    elif metric == "ordinal":
        # Krippendorff ordinal metric:
        # delta^2(c, q) = (sum_{g=c..q} n_g - (n_c + n_q)/2)^2 for c <= q
        for c in range(k):
            for q in range(k):
                if c == q:
                    delta2[c][q] = 0.0
                else:
                    lo, hi = (c, q) if c < q else (q, c)
                    mid_sum = sum(n_c_vec[g] for g in range(lo, hi + 1)) - 0.5 * (n_c_vec[c] + n_c_vec[q])
                    delta2[c][q] = mid_sum * mid_sum
    else:
        raise ValueError(f"Unsupported metric '{metric}'; choose 'nominal', 'ordinal' or 'interval'.")

    # Observed disagreement D_o and expected disagreement D_e
    num_obs = 0.0
    num_exp = 0.0
    for c in range(k):
        for q in range(c + 1, k):
            num_obs += coinc[c][q] * delta2[c][q]
            num_exp += n_c_vec[c] * n_c_vec[q] * delta2[c][q]

    d_o = (2.0 * num_obs) / n_total
    d_e = (2.0 * num_exp) / (n_total * (n_total - 1)) if n_total > 1 else 0.0

    if abs(d_e) < 1e-15:
        alpha = 1.0 if abs(d_o) < 1e-15 else 0.0
    else:
        alpha = 1.0 - (d_o / d_e)

    return len(valid_units), n_total, d_o, d_e, alpha


def krippendorff_alpha(
    rater_by_item: Sequence[Sequence[Optional[Any]]],
    metric: str = "nominal",
    bootstrap_iters: int = 0,
    seed: int = 20261128,
) -> KrippendorffAlphaResult:
    """Compute Krippendorff's alpha from an R x N matrix (raters x items) with None for missing values.

    Parameters
    ----------
    rater_by_item:
        Outer sequence = raters, inner sequence = items (all inner sequences equal length N).
        Use ``None`` for items not judged by a given rater.
    metric:
        ``"nominal"``, ``"ordinal"``, or ``"interval"``.
    bootstrap_iters:
        If > 0, computes a deterministic percentile 95% CI by resampling items with replacement.
    """
    if not rater_by_item:
        raise ValueError("rater_by_item must not be empty.")
    n_items = len(rater_by_item[0])
    if n_items == 0:
        raise ValueError("Items dimension must not be empty.")
    for r_idx, row in enumerate(rater_by_item):
        if len(row) != n_items:
            raise ValueError(f"Rater {r_idx} has {len(row)} entries, expected {n_items}.")

    units: List[List[Any]] = []
    for j in range(n_items):
        u = [rater_by_item[r][j] for r in range(len(rater_by_item)) if rater_by_item[r][j] is not None]
        units.append(u)

    used, n_pairable, d_o, d_e, alpha = _krippendorff_alpha_core(units, metric=metric)

    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    if bootstrap_iters > 0:
        valid_units = [u for u in units if len(u) >= 2]
        rng = random.Random(seed)
        draws: List[float] = []
        m_u = len(valid_units)
        for _ in range(bootstrap_iters):
            sample = [valid_units[rng.randrange(m_u)] for _ in range(m_u)]
            try:
                _, _, _, _, a_b = _krippendorff_alpha_core(sample, metric=metric)
                draws.append(a_b)
            except ValueError:
                continue
        if draws:
            draws.sort()
            lo_idx = max(0, int(0.025 * len(draws)))
            hi_idx = min(len(draws) - 1, int(0.975 * len(draws)))
            ci_low = draws[lo_idx]
            ci_high = draws[hi_idx]

    return KrippendorffAlphaResult(
        n_items_used=used,
        n_pairable_values=n_pairable,
        metric=metric,
        observed_disagreement=d_o,
        expected_disagreement=d_e,
        alpha=alpha,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
    )


def build_adjudication_queue(
    item_ids: Sequence[str],
    rater_by_item: Sequence[Sequence[Optional[Any]]],
) -> List[Dict[str, Any]]:
    """Identify every item where non-missing raters disagree, for senior adjudication."""
    n_items = len(item_ids)
    queue: List[Dict[str, Any]] = []
    for j in range(n_items):
        ratings = [rater_by_item[r][j] for r in range(len(rater_by_item)) if rater_by_item[r][j] is not None]
        unique = set(ratings)
        if len(unique) > 1:
            queue.append(
                {
                    "item_id": item_ids[j],
                    "n_raters": len(ratings),
                    "ratings": ratings,
                    "distinct_labels": sorted(str(x) for x in unique),
                }
            )
    return queue
