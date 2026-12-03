"""Benchmark contamination, saturation/ceiling effects, temporal leakage,
and prompt/formatting sensitivity diagnostics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ContaminationReport:
    """Summary of n-gram contamination audit and decontaminated accuracy."""

    n_gram: int
    total_items: int
    contaminated_items: int
    clean_items: int
    contamination_rate: float
    raw_accuracy: float
    contaminated_accuracy: float
    clean_accuracy: float
    contamination_lift_pp: float


@dataclass(frozen=True)
class TemporalLeakageReport:
    """Comparison of pre-cutoff vs post-cutoff benchmark accuracy."""

    cutoff_date: str
    pre_count: int
    pre_accuracy: float
    pre_ci: Tuple[float, float]
    post_count: int
    post_accuracy: float
    post_ci: Tuple[float, float]
    leakage_drop_pp: float
    z_stat: float
    p_value_two_sided: float


@dataclass(frozen=True)
class SaturationReport:
    """Headroom, annotation noise floor, and statistical resolution on a benchmark."""

    benchmark_name: str
    n_items: int
    top_score: float
    runner_up_score: float
    noise_floor_error: float
    theoretical_clean_ceiling: float
    effective_headroom_pp: float
    mde_unpaired_pp: float
    mde_paired_pp: float
    observed_gap_pp: float
    statistically_separable_unpaired: bool
    statistically_separable_paired: bool
    above_clean_ceiling: bool


@dataclass(frozen=True)
class PromptSensitivitySummary:
    """Accuracy spread and rank inversions across prompt/harness templates."""

    templates: Tuple[str, ...]
    per_model_min: Dict[str, float]
    per_model_max: Dict[str, float]
    per_model_mean: Dict[str, float]
    per_model_swing_pp: Dict[str, float]
    max_swing_pp: float
    mean_swing_pp: float
    template_pair_rank_flips: Dict[str, int]
    total_rank_flips: int


def _normalise_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _extract_ngrams(tokens: Sequence[str], n: int) -> set[Tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n-gram length must be positive.")
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_overlap_audit(
    eval_items: Sequence[Tuple[str, bool]],
    pretraining_corpus: Sequence[str],
    *,
    n: int = 8,
    min_matching_ngrams: int = 1,
) -> ContaminationReport:
    """Detect n-gram overlap between benchmark items and a pretraining corpus.

    Each entry in ``eval_items`` is ``(item_text, is_correct)``. An item is
    flagged contaminated when at least ``min_matching_ngrams`` distinct n-grams
    occur verbatim in ``pretraining_corpus``.
    """
    if not eval_items:
        raise ValueError("eval_items must be non-empty.")
    if n < 1:
        raise ValueError("n must be >= 1.")
    if min_matching_ngrams < 1:
        raise ValueError("min_matching_ngrams must be >= 1.")

    corpus_ngrams: set[Tuple[str, ...]] = set()
    for doc in pretraining_corpus:
        corpus_ngrams.update(_extract_ngrams(_normalise_tokens(doc), n))

    contam_correct = 0
    contam_total = 0
    clean_correct = 0
    clean_total = 0

    for text, correct in eval_items:
        item_ngrams = _extract_ngrams(_normalise_tokens(text), n)
        hits = len(item_ngrams & corpus_ngrams)
        if hits >= min_matching_ngrams:
            contam_total += 1
            if correct:
                contam_correct += 1
        else:
            clean_total += 1
            if correct:
                clean_correct += 1

    total = len(eval_items)
    raw_acc = (contam_correct + clean_correct) / total
    contam_acc = (contam_correct / contam_total) if contam_total > 0 else 0.0
    clean_acc = (clean_correct / clean_total) if clean_total > 0 else 0.0
    lift_pp = (raw_acc - clean_acc) * 100.0 if clean_total > 0 else 0.0

    return ContaminationReport(
        n_gram=n,
        total_items=total,
        contaminated_items=contam_total,
        clean_items=clean_total,
        contamination_rate=contam_total / total,
        raw_accuracy=raw_acc,
        contaminated_accuracy=contam_acc,
        clean_accuracy=clean_acc,
        contamination_lift_pp=lift_pp,
    )


def min_k_percent_score(token_logprobs: Sequence[float], k_percent: float = 20.0) -> float:
    """Compute Shi et al. (2024) Min-K% Prob score (mean of lowest k% log-probs).

    Less negative (higher) Min-K% values indicate fewer surprising outlier tokens,
    a statistical signal of training-set memorisation.
    """
    if not token_logprobs:
        raise ValueError("token_logprobs must be non-empty.")
    if not (0.0 < k_percent <= 100.0):
        raise ValueError("k_percent must lie in (0, 100].")
    for lp in token_logprobs:
        if lp > 1e-12:
            raise ValueError(f"Log-probability cannot be positive: {lp}")
    sorted_lp = sorted(token_logprobs)
    count = max(1, int(math.ceil(len(sorted_lp) * (k_percent / 100.0))))
    return sum(sorted_lp[:count]) / count


def perplexity_ratio_probe(
    original_logprobs: Sequence[float],
    paraphrase_logprobs: Sequence[float],
) -> Dict[str, float]:
    """Compare sequence perplexity on original benchmark phrasing vs clean paraphrase.

    Memorised items exhibit abnormally low perplexity on verbatim benchmark text
    and a sharp jump (ratio >> 1.0) on meaning-preserving paraphrases.
    """
    if not original_logprobs or not paraphrase_logprobs:
        raise ValueError("Log-probability sequences must be non-empty.")
    ppl_orig = math.exp(-sum(original_logprobs) / len(original_logprobs))
    ppl_para = math.exp(-sum(paraphrase_logprobs) / len(paraphrase_logprobs))
    ratio = ppl_para / ppl_orig
    min_k_orig = min_k_percent_score(original_logprobs, 20.0)
    min_k_para = min_k_percent_score(paraphrase_logprobs, 20.0)
    return {
        "ppl_original": ppl_orig,
        "ppl_paraphrase": ppl_para,
        "ppl_ratio": ratio,
        "min_20pct_original": min_k_orig,
        "min_20pct_paraphrase": min_k_para,
        "min_20pct_gap": min_k_orig - min_k_para,
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive.")
    if not (0 <= successes <= total):
        raise ValueError("successes must lie in [0, total].")
    p = successes / total
    denom = 1.0 + (z * z) / total
    centre = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return (max(0.0, centre - half), min(1.0, centre + half))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def temporal_leakage_audit(
    items: Sequence[Tuple[str, bool]],
    cutoff_date: str,
) -> TemporalLeakageReport:
    """Stratify benchmark accuracy before vs after a model's knowledge cutoff.

    Each item is ``(iso_date_YYYY_MM_DD, is_correct)``.
    """
    pre = [c for d, c in items if d <= cutoff_date]
    post = [c for d, c in items if d > cutoff_date]
    if not pre or not post:
        raise ValueError("Both pre-cutoff and post-cutoff strata must be non-empty.")

    pre_k, pre_n = sum(1 for c in pre if c), len(pre)
    post_k, post_n = sum(1 for c in post if c), len(post)
    p1 = pre_k / pre_n
    p2 = post_k / post_n
    p_pool = (pre_k + post_k) / (pre_n + post_n)
    se_pool = math.sqrt(max(1e-15, p_pool * (1.0 - p_pool) * (1.0 / pre_n + 1.0 / post_n)))
    z_stat = (p1 - p2) / se_pool
    p_val = 2.0 * (1.0 - _norm_cdf(abs(z_stat)))

    return TemporalLeakageReport(
        cutoff_date=cutoff_date,
        pre_count=pre_n,
        pre_accuracy=p1,
        pre_ci=wilson_ci(pre_k, pre_n),
        post_count=post_n,
        post_accuracy=p2,
        post_ci=wilson_ci(post_k, post_n),
        leakage_drop_pp=(p1 - p2) * 100.0,
        z_stat=z_stat,
        p_value_two_sided=p_val,
    )


def mde_two_proportion(
    p_base: float,
    n_items: int,
    *,
    z_alpha: float = 1.959963984540054,
    z_beta: float = 0.8416212335729143,
    paired_corr: float = 0.0,
) -> float:
    """Minimum Detectable Effect (percentage points) between two models on n_items.

    For unpaired evaluation (paired_corr = 0):
        MDE = (z_alpha + z_beta) * sqrt(2 * p * (1 - p) / n)
    For paired evaluation on identical items with item-level outcome correlation rho:
        MDE = (z_alpha + z_beta) * sqrt(2 * p * (1 - p) * (1 - rho) / n)
    """
    if not (0.0 < p_base < 1.0):
        raise ValueError("p_base must lie strictly in (0, 1).")
    if n_items <= 0:
        raise ValueError("n_items must be positive.")
    if not (0.0 <= paired_corr < 1.0):
        raise ValueError("paired_corr must lie in [0, 1).")
    se = math.sqrt(2.0 * p_base * (1.0 - p_base) * (1.0 - paired_corr) / n_items)
    return (z_alpha + z_beta) * se * 100.0


def saturation_headroom_report(
    benchmark_name: str,
    n_items: int,
    top_score: float,
    runner_up_score: float,
    noise_floor_error: float,
    *,
    paired_corr: float = 0.50,
) -> SaturationReport:
    """Assess ceiling compression, annotation noise floor, and statistical separability.

    Scores and ``noise_floor_error`` are fractions in (0, 1), e.g., 0.915 and 0.065.
    """
    if not (0.0 < runner_up_score <= top_score < 1.0):
        raise ValueError("Expected 0 < runner_up_score <= top_score < 1.")
    if not (0.0 <= noise_floor_error < 0.5):
        raise ValueError("noise_floor_error must lie in [0, 0.5).")

    clean_ceiling = 1.0 - noise_floor_error
    headroom_pp = (clean_ceiling - top_score) * 100.0
    mde_unp = mde_two_proportion(top_score, n_items, paired_corr=0.0)
    mde_pair = mde_two_proportion(top_score, n_items, paired_corr=paired_corr)
    gap_pp = (top_score - runner_up_score) * 100.0

    return SaturationReport(
        benchmark_name=benchmark_name,
        n_items=n_items,
        top_score=top_score,
        runner_up_score=runner_up_score,
        noise_floor_error=noise_floor_error,
        theoretical_clean_ceiling=clean_ceiling,
        effective_headroom_pp=headroom_pp,
        mde_unpaired_pp=mde_unp,
        mde_paired_pp=mde_pair,
        observed_gap_pp=gap_pp,
        statistically_separable_unpaired=gap_pp >= mde_unp,
        statistically_separable_paired=gap_pp >= mde_pair,
        above_clean_ceiling=top_score > clean_ceiling,
    )


def prompt_sensitivity_analysis(
    scores_by_model: Mapping[str, Mapping[str, float]],
) -> PromptSensitivitySummary:
    """Quantify accuracy swings (in pp) and pairwise rank flips across prompt templates.

    ``scores_by_model[model][template]`` holds accuracy as a percentage (0..100).
    """
    if len(scores_by_model) < 2:
        raise ValueError("At least two models are required.")
    models = sorted(scores_by_model.keys())
    templates = tuple(sorted(next(iter(scores_by_model.values())).keys()))
    if len(templates) < 2:
        raise ValueError("At least two prompt templates are required.")
    for m in models:
        if tuple(sorted(scores_by_model[m].keys())) != templates:
            raise ValueError(f"Model {m} has mismatched template keys.")

    per_min: Dict[str, float] = {}
    per_max: Dict[str, float] = {}
    per_mean: Dict[str, float] = {}
    per_swing: Dict[str, float] = {}

    for m in models:
        vals = [float(scores_by_model[m][t]) for t in templates]
        per_min[m] = min(vals)
        per_max[m] = max(vals)
        per_mean[m] = sum(vals) / len(vals)
        per_swing[m] = per_max[m] - per_min[m]

    # Count discordant model pairs between every pair of templates
    pair_flips: Dict[str, int] = {}
    total_flips = 0
    for ti in range(len(templates)):
        for tj in range(ti + 1, len(templates)):
            t1, t2 = templates[ti], templates[tj]
            flips = 0
            for mi in range(len(models)):
                for mj in range(mi + 1, len(models)):
                    m1, m2 = models[mi], models[mj]
                    d1 = scores_by_model[m1][t1] - scores_by_model[m2][t1]
                    d2 = scores_by_model[m1][t2] - scores_by_model[m2][t2]
                    if d1 * d2 < 0.0:
                        flips += 1
            pair_flips[f"{t1} vs {t2}"] = flips
            total_flips += flips

    return PromptSensitivitySummary(
        templates=templates,
        per_model_min=per_min,
        per_model_max=per_max,
        per_model_mean=per_mean,
        per_model_swing_pp=per_swing,
        max_swing_pp=max(per_swing.values()),
        mean_swing_pp=sum(per_swing.values()) / len(per_swing),
        template_pair_rank_flips=pair_flips,
        total_rank_flips=total_flips,
    )
