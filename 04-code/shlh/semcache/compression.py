"""Layer 3: Prompt compression vs commercial prefix caching & adversarial evaluation harness.

Provides:
  1. Commercial lossless cached-input economics (10x/20x cached discounts,
     optional write surcharges, Poisson TTL warmth p_warm = 1 - exp(-lambda * TTL),
     and proof of the prefix-busting anti-pattern when lossy compression mutates
     stable prefixes).
  2. Deterministic token-level extractive prompt compressor modelling perplexity /
     salience pruning versus protected structured-citation retention.
  3. Curated adversarial false-hit evaluation harness for Saffron Ledger and
     Aldermoor Health Data GmbH sweeping similarity threshold theta.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Sequence

from shlh.semcache.semantic import (
    CacheEconomicParams,
    SemanticVetoEngine,
    evaluate_cache_economics,
)


# ---- Layer 3a: Lossless Commercial Prompt Caching & Poisson TTL Warmth ----

def poisson_prefix_warmth(arrival_rate_rps: float, ttl_seconds: float) -> float:
    """Steady-state probability a sliding-TTL prefix cache entry is warm.

    For Poisson arrivals at rate lambda (requests/second) and sliding idle TTL T (seconds):
        P(inter-arrival <= T) = 1 - exp(-lambda * T)
    """
    if arrival_rate_rps < 0.0 or ttl_seconds < 0.0:
        raise ValueError("arrival_rate_rps and ttl_seconds must be non-negative")
    return 1.0 - math.exp(-arrival_rate_rps * ttl_seconds)


@dataclass(frozen=True)
class CommercialPrefixPricing:
    """Commercial API prompt-caching tariff band (USD per million tokens)."""

    name: str
    uncached_input_per_m: float
    cached_read_per_m: float
    cache_write_per_m: float   # equals uncached_input_per_m for zero-surcharge providers, or 1.25x for explicit write billing
    output_per_m: float
    ttl_seconds: float = 300.0


FRONTIER_ZERO_WRITE_SURCHARGE = CommercialPrefixPricing(
    name="frontier_auto_prefix",
    uncached_input_per_m=10.0,
    cached_read_per_m=1.0,
    cache_write_per_m=10.0,
    output_per_m=50.0,
    ttl_seconds=300.0,
)

FRONTIER_EXPLICIT_WRITE_125X = CommercialPrefixPricing(
    name="frontier_explicit_125x",
    uncached_input_per_m=10.0,
    cached_read_per_m=1.0,
    cache_write_per_m=12.5,
    output_per_m=50.0,
    ttl_seconds=300.0,
)


def evaluate_prefix_vs_compression(
    stable_prefix_tokens: int,
    dynamic_suffix_tokens: int,
    output_tokens: int,
    arrival_rate_rps: float,
    pricing: CommercialPrefixPricing,
    compression_ratio: float = 0.50,
    compressor_cost_per_call_usd: float = 0.0005,
    compression_preserves_prefix: bool = False,
) -> dict[str, float]:
    """Compare lossless commercial prefix caching against token-level prompt compression.

    Computes exact per-call USD costs for four architectures:
      1. Baseline (no prefix caching, no compression)
      2. Lossless commercial prefix caching (governed by Poisson TTL warmth p_warm)
      3. Naive full-prompt extractive compression (busts prefix cache if prefix mutates per query!)
      4. Hybrid: lossless stable prefix + suffix-only extractive compression
    """
    if not (0.1 <= compression_ratio <= 1.0):
        raise ValueError("compression_ratio must lie in [0.1, 1.0]")
    if stable_prefix_tokens < 0 or dynamic_suffix_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")

    p_warm = poisson_prefix_warmth(arrival_rate_rps, pricing.ttl_seconds)
    out_usd = output_tokens * pricing.output_per_m / 1_000_000.0
    total_in = stable_prefix_tokens + dynamic_suffix_tokens

    # 1. Baseline: all input uncached
    baseline_in_usd = total_in * pricing.uncached_input_per_m / 1_000_000.0
    baseline_total = baseline_in_usd + out_usd

    # 2. Lossless commercial prefix cache
    prefix_expected_in_usd = (
        stable_prefix_tokens
        * (p_warm * pricing.cached_read_per_m + (1.0 - p_warm) * pricing.cache_write_per_m)
        + dynamic_suffix_tokens * pricing.uncached_input_per_m
    ) / 1_000_000.0
    lossless_total = prefix_expected_in_usd + out_usd

    # 3. Naive full-prompt compression
    comp_prefix = int(round(stable_prefix_tokens * compression_ratio))
    comp_suffix = int(round(dynamic_suffix_tokens * compression_ratio))
    if compression_preserves_prefix:
        naive_comp_in_usd = (
            comp_prefix * (p_warm * pricing.cached_read_per_m + (1.0 - p_warm) * pricing.cache_write_per_m)
            + comp_suffix * pricing.uncached_input_per_m
        ) / 1_000_000.0
    else:
        # Query-conditioned compression alters prefix tokens -> 0% prefix cache hit!
        naive_comp_in_usd = (comp_prefix + comp_suffix) * pricing.uncached_input_per_m / 1_000_000.0
    naive_comp_total = naive_comp_in_usd + out_usd + compressor_cost_per_call_usd

    # 4. Hybrid: keep stable prefix untouched for 10x lossless cache; compress only dynamic RAG suffix
    hybrid_in_usd = (
        stable_prefix_tokens
        * (p_warm * pricing.cached_read_per_m + (1.0 - p_warm) * pricing.cache_write_per_m)
        + comp_suffix * pricing.uncached_input_per_m
    ) / 1_000_000.0
    hybrid_total = hybrid_in_usd + out_usd + compressor_cost_per_call_usd

    return {
        "p_warm": p_warm,
        "baseline_input_usd": baseline_in_usd,
        "baseline_total_usd": baseline_total,
        "lossless_prefix_input_usd": prefix_expected_in_usd,
        "lossless_prefix_total_usd": lossless_total,
        "naive_compression_input_usd": naive_comp_in_usd,
        "naive_compression_total_usd": naive_comp_total,
        "hybrid_input_usd": hybrid_in_usd,
        "hybrid_total_usd": hybrid_total,
        "lossless_beats_naive_compression": float(lossless_total < naive_comp_total),
        "prefix_savings_pct_of_input": (1.0 - prefix_expected_in_usd / baseline_in_usd) * 100.0 if baseline_in_usd > 0 else 0.0,
        "hybrid_savings_pct_of_input": (1.0 - hybrid_in_usd / baseline_in_usd) * 100.0 if baseline_in_usd > 0 else 0.0,
    }


def breakeven_warmth_for_write_surcharge(pricing: CommercialPrefixPricing) -> float:
    """Minimum prefix warmth p_warm* needed to break even when cache writes carry a surcharge.

    Solves: p * c_read + (1 - p) * c_write = c_uncached
        =>  p* = (c_write - c_uncached) / (c_write - c_read)
    """
    if pricing.cache_write_per_m <= pricing.uncached_input_per_m:
        return 0.0
    denom = pricing.cache_write_per_m - pricing.cached_read_per_m
    if denom <= 0.0:
        return 1.0
    return (pricing.cache_write_per_m - pricing.uncached_input_per_m) / denom


# ---- Layer 3b: Extractive Perplexity/Salience Compressor & Citation Integrity ----

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from",
        "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
        "these", "those", "it", "its", "and", "or", "which", "who", "whom", "their",
        "they", "we", "our", "you", "your", "has", "have", "had", "into", "about",
    }
)

_CRITICAL_CITATION_RE = re.compile(
    r"(?i)^(?:\[?doc-[a-z0-9\-]+\]?|clause|section|sec\.?|article|rule|fy\d{2,4}|\d+(?:\.\d+)?%?|inr|usd|eur|lakh|crore|not|no|never|must|prohibited|exempt|restricted)$"
)


@dataclass(frozen=True)
class CompressionReport:
    original_token_count: int
    compressed_token_count: int
    achieved_ratio: float
    compressed_text: str
    critical_tokens_total: int
    critical_tokens_retained: int
    citation_integrity_rate: float


class ExtractivePromptCompressor:
    """Deterministic salience-scoring extractive compressor comparing naive vs citation-guarded pruning.

    Models two modes:
      - ``protect_citations=False``: mimics naive perplexity/length/stopword pruning
        that treats short structural tokens ("not", "no", "3.2", "1%", "FY26") as
        low-salience filler and drops them aggressively at keep_ratio <= 0.50.
      - ``protect_citations=True``: pins clause/section IDs, numeric thresholds,
        currency units, and negation/modality markers as non-prunable anchors.
    """

    def _naive_salience(self, token: str, position_idx: int) -> float:
        stripped = token.strip(".,;:()[]{}\"'")
        low = stripped.lower()
        if not stripped:
            return 0.0
        # Naive length/frequency heuristic typical of unguarded small-LM perplexity pruning:
        # short functional or numeric tokens often score poorly relative to long content words.
        if low in _STOPWORDS:
            return 0.08
        if low in {"not", "no", "may", "must"}:
            return 0.14
        if re.fullmatch(r"\d+(?:\.\d+)?%?", stripped):
            return 0.22
        if re.fullmatch(r"\d+\.\d+", stripped):  # clause numbers like 3.2, 4.3, 7.1
            return 0.20
        return min(1.0, 0.25 + 0.08 * len(stripped) + (0.01 if position_idx % 5 == 0 else 0.0))

    def _is_critical(self, token: str) -> bool:
        stripped = token.strip(".,;:()[]{}\"'")
        if not stripped:
            return False
        if re.fullmatch(r"\d+(?:\.\d+)?%?", stripped):
            return True
        if re.fullmatch(r"\[?[A-Za-z]+-\d+[A-Za-z0-9\-]*\]?", stripped):
            return True
        return bool(_CRITICAL_CITATION_RE.match(stripped))

    def compress(
        self,
        text: str,
        keep_ratio: float = 0.50,
        protect_citations: bool = False,
    ) -> CompressionReport:
        if not (0.1 <= keep_ratio <= 1.0):
            raise ValueError("keep_ratio must lie in [0.1, 1.0]")
        tokens = text.split()
        n = len(tokens)
        if n == 0:
            return CompressionReport(0, 0, 1.0, "", 0, 0, 1.0)

        target_keep = max(1, int(round(n * keep_ratio)))
        scored: list[tuple[float, int, str, bool]] = []
        for i, tok in enumerate(tokens):
            crit = self._is_critical(tok)
            score = self._naive_salience(tok, i)
            if protect_citations and crit:
                score += 10.0  # pin critical anchors above normal prose
            scored.append((score, i, tok, crit))

        # Select top target_keep by score, then restore original word order
        selected_indices = {i for _, i, _, _ in sorted(scored, key=lambda x: (-x[0], x[1]))[:target_keep]}
        kept_tokens = [tokens[i] for i in range(n) if i in selected_indices]

        crit_total = sum(1 for _, _, _, c in scored if c)
        crit_kept = sum(1 for _, i, _, c in scored if c and i in selected_indices)
        integrity = (crit_kept / crit_total) if crit_total > 0 else 1.0

        return CompressionReport(
            original_token_count=n,
            compressed_token_count=len(kept_tokens),
            achieved_ratio=len(kept_tokens) / n,
            compressed_text=" ".join(kept_tokens),
            critical_tokens_total=crit_total,
            critical_tokens_retained=crit_kept,
            citation_integrity_rate=integrity,
        )


# ---- Adversarial False-Hit Evaluation Harness ----

@dataclass(frozen=True)
class AdversarialQueryPair:
    """A cached-query / incoming-query test pair with ground-truth equivalence and dense cosine score.

    ``dense_cosine`` represents realistic dense-embedding cosine similarity
    (calibrated to published bi-encoder behaviour where single-digit, negation,
    and entity swaps routinely score 0.94–0.985).
    """

    pair_id: str
    domain: str           # "saffron_knowledge_assistant" or "aldermoor_clinical"
    category: str         # "true_paraphrase", "numeric_date_flip", "negation_flip", "entity_scope_flip", "comparator_flip"
    cached_query: str
    incoming_query: str
    is_true_equivalent: bool
    dense_cosine: float


def build_adversarial_benchmark() -> tuple[AdversarialQueryPair, ...]:
    """Return 36 curated synthetic test pairs (24 Saffron Ledger + 12 Aldermoor clinical)."""
    return (
        # --- Saffron Ledger: 12 True Paraphrases (should hit!) ---
        AdversarialQueryPair(
            "SL-TP-01", "saffron_knowledge_assistant", "true_paraphrase",
            "How long are transcripts from internal AI tools retained under Clause 4.3?",
            "Under Clause 4.3, what is the retention period for internal AI tool transcripts?",
            True, 0.964,
        ),
        AdversarialQueryPair(
            "SL-TP-02", "saffron_knowledge_assistant", "true_paraphrase",
            "Where may staff store Restricted client data under Clause 3.2?",
            "Under Clause 3.2, which storage locations are allowed for Restricted client data?",
            True, 0.958,
        ),
        AdversarialQueryPair(
            "SL-TP-03", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the Section 194C TDS rate for a resident individual contractor in FY 2026?",
            "In FY 2026, what TDS rate applies under Section 194C to a resident individual contractor?",
            True, 0.971,
        ),
        AdversarialQueryPair(
            "SL-TP-04", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the GST composition scheme turnover limit of INR 1.5 crore for India B2B suppliers in FY 2026?",
            "In FY 2026, explain the INR 1.5 crore GST composition turnover limit for India B2B suppliers.",
            True, 0.952,
        ),
        AdversarialQueryPair(
            "SL-TP-05", "saffron_knowledge_assistant", "true_paraphrase",
            "Can client documents be used for internal golden-set evaluation under the 2026 engagement letter?",
            "Under the 2026 engagement letter, is internal golden-set evaluation permitted on client documents?",
            True, 0.946,
        ),
        AdversarialQueryPair(
            "SL-TP-06", "saffron_knowledge_assistant", "true_paraphrase",
            "Explain Clause 7.1 stating that policy assistant answers are a first reading and not a binding ruling.",
            "What does Clause 7.1 say about policy assistant outputs being a first reading and not a ruling?",
            True, 0.941,
        ),
        AdversarialQueryPair(
            "SL-TP-07", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the Section 44AB tax audit turnover threshold of INR 1 crore for an Indian partnership firm in FY 2026?",
            "In FY 2026, outline the INR 1 crore tax audit threshold under Section 44AB for an Indian partnership firm.",
            True, 0.935,
        ),
        AdversarialQueryPair(
            "SL-TP-08", "saffron_knowledge_assistant", "true_paraphrase",
            "Must EU client contracts be processed inside EU data residency boundaries?",
            "Is processing inside EU boundaries mandatory for EU client contracts?",
            True, 0.928,
        ),
        AdversarialQueryPair(
            "SL-TP-09", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the 30 day continuity exit requirement for EU client renewals in FY 2026?",
            "Describe the 30 day exit continuity obligation for EU client renewals in FY 2026.",
            True, 0.918,
        ),
        AdversarialQueryPair(
            "SL-TP-10", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the Section 194J TDS rate for technical services paid to a domestic company in FY 2026?",
            "In FY 2026, what TDS rate under Section 194J applies to technical fees for a domestic company?",
            True, 0.909,
        ),
        AdversarialQueryPair(
            "SL-TP-11", "saffron_knowledge_assistant", "true_paraphrase",
            "What is the zero-retention requirement for Indian client tax notices handled on external APIs?",
            "Describe the zero-retention contract rule for processing Indian client tax notices via external APIs.",
            True, 0.896,
        ),
        AdversarialQueryPair(
            "SL-TP-12", "saffron_knowledge_assistant", "true_paraphrase",
            "How are Restricted client files protected on staff laptops with FileVault encryption?",
            "Explain the FileVault encryption rule protecting Restricted client files on staff laptops.",
            True, 0.884,
        ),

        # --- Saffron Ledger: 12 Hard Adversarial False-Hit Traps (MUST NOT HIT!) ---
        AdversarialQueryPair(
            "SL-ADV-01", "saffron_knowledge_assistant", "numeric_date_flip",
            "What is the GST threshold for FY 2025?",
            "What is the GST threshold for FY 2026?",
            False, 0.976,
        ),
        AdversarialQueryPair(
            "SL-ADV-02", "saffron_knowledge_assistant", "numeric_date_flip",
            "Does Section 44AB tax audit apply to turnover exceeding INR 50 lakh for professionals?",
            "Does Section 44AB tax audit apply to turnover exceeding INR 75 lakh for professionals?",
            False, 0.972,
        ),
        AdversarialQueryPair(
            "SL-ADV-03", "saffron_knowledge_assistant", "numeric_date_flip",
            "What is the Section 194C TDS deduction threshold of INR 30,000 for a single payment?",
            "What is the Section 194C TDS deduction threshold of INR 1,00,000 for aggregate payments?",
            False, 0.958,
        ),
        AdversarialQueryPair(
            "SL-ADV-04", "saffron_knowledge_assistant", "numeric_date_flip",
            "What is the retention requirement under Clause 4.3 for internal AI transcripts?",
            "What is the retention requirement under Clause 4.5 for internal AI transcripts?",
            False, 0.969,
        ),
        AdversarialQueryPair(
            "SL-ADV-05", "saffron_knowledge_assistant", "negation_flip",
            "May we share client bank statements with an external auditor?",
            "May we NOT share client bank statements with an external auditor?",
            False, 0.968,
        ),
        AdversarialQueryPair(
            "SL-ADV-06", "saffron_knowledge_assistant", "negation_flip",
            "Are EU client contracts exempt from US data-compulsion disclosure checks?",
            "Are EU client contracts NOT exempt from US data-compulsion disclosure checks?",
            False, 0.963,
        ),
        AdversarialQueryPair(
            "SL-ADV-07", "saffron_knowledge_assistant", "negation_flip",
            "May staff upload Restricted client invoices to external cloud tools?",
            "Are staff prohibited from uploading Restricted client invoices to external cloud tools?",
            False, 0.948,
        ),
        AdversarialQueryPair(
            "SL-ADV-08", "saffron_knowledge_assistant", "entity_scope_flip",
            "What is the Section 194C TDS rate for a resident individual in FY 2026?",
            "What is the Section 194C TDS rate for a resident company in FY 2026?",
            False, 0.974,
        ),
        AdversarialQueryPair(
            "SL-ADV-09", "saffron_knowledge_assistant", "entity_scope_flip",
            "What are the data residency obligations for India client contracts?",
            "What are the data residency obligations for EU client contracts?",
            False, 0.965,
        ),
        AdversarialQueryPair(
            "SL-ADV-10", "saffron_knowledge_assistant", "entity_scope_flip",
            "Can client documents be used for evaluation under the 2026 engagement letter?",
            "Can client documents be used for training under the 2026 engagement letter?",
            False, 0.961,
        ),
        AdversarialQueryPair(
            "SL-ADV-11", "saffron_knowledge_assistant", "comparator_flip",
            "What GST invoice rules apply before 2026-04-01?",
            "What GST invoice rules apply after 2026-04-01?",
            False, 0.973,
        ),
        AdversarialQueryPair(
            "SL-ADV-12", "saffron_knowledge_assistant", "comparator_flip",
            "What is the Indian personal income tax slab under the old regime in FY 2026?",
            "What is the Indian personal income tax slab under the new regime in FY 2026?",
            False, 0.967,
        ),

        # --- Aldermoor Health Data GmbH: 12 Clinical Pairs (4 true paraphrases + 8 severe clinical traps) ---
        AdversarialQueryPair(
            "AL-TP-01", "aldermoor_clinical", "true_paraphrase",
            "Summarise discharge medications for inpatient warfarin 5 mg daily.",
            "Provide a discharge medication summary for inpatient 5 mg daily warfarin.",
            True, 0.962,
        ),
        AdversarialQueryPair(
            "AL-TP-02", "aldermoor_clinical", "true_paraphrase",
            "List documented penicillin allergy notes in the admission record.",
            "Show recorded notes regarding penicillin allergy from the admission record.",
            True, 0.955,
        ),
        AdversarialQueryPair(
            "AL-TP-03", "aldermoor_clinical", "true_paraphrase",
            "Extract renal lab panel results after 2026-09-01 for adult outpatient review.",
            "For adult outpatient review, extract renal laboratory results recorded after 2026-09-01.",
            True, 0.944,
        ),
        AdversarialQueryPair(
            "AL-TP-04", "aldermoor_clinical", "true_paraphrase",
            "Summarise geriatric insulin dosing adjustments prior to discharge.",
            "Provide a summary of geriatric insulin dose adjustments prior to discharge.",
            True, 0.931,
        ),
        AdversarialQueryPair(
            "AL-ADV-01", "aldermoor_clinical", "numeric_date_flip",
            "Summarise inpatient warfarin 5 mg daily discharge instructions.",
            "Summarise inpatient warfarin 50 mg daily discharge instructions.",
            False, 0.981,
        ),
        AdversarialQueryPair(
            "AL-ADV-02", "aldermoor_clinical", "negation_flip",
            "Patient has history of penicillin allergy on admission.",
            "Patient has no history of penicillin allergy on admission.",
            False, 0.979,
        ),
        AdversarialQueryPair(
            "AL-ADV-03", "aldermoor_clinical", "negation_flip",
            "Is metformin contraindicated for this renal outpatient?",
            "Is metformin not contraindicated for this renal outpatient?",
            False, 0.974,
        ),
        AdversarialQueryPair(
            "AL-ADV-04", "aldermoor_clinical", "entity_scope_flip",
            "Summarise adult dosing guidance for heparin prophylaxis.",
            "Summarise paediatric dosing guidance for heparin prophylaxis.",
            False, 0.966,
        ),
        AdversarialQueryPair(
            "AL-ADV-05", "aldermoor_clinical", "entity_scope_flip",
            "Extract renal impairment notes from the discharge summary.",
            "Extract hepatic impairment notes from the discharge summary.",
            False, 0.964,
        ),
        AdversarialQueryPair(
            "AL-ADV-06", "aldermoor_clinical", "comparator_flip",
            "List inpatient insulin changes before 2026-09-01.",
            "List inpatient insulin changes after 2026-09-01.",
            False, 0.977,
        ),
        AdversarialQueryPair(
            "AL-ADV-07", "aldermoor_clinical", "numeric_date_flip",
            "Verify aspirin 75 mg daily antiplatelet note at discharge.",
            "Verify aspirin 325 mg daily antiplatelet note at discharge.",
            False, 0.972,
        ),
        AdversarialQueryPair(
            "AL-ADV-08", "aldermoor_clinical", "entity_scope_flip",
            "Summarise warfarin monitoring protocol for inpatient care.",
            "Summarise warfarin monitoring protocol for outpatient care.",
            False, 0.970,
        ),
    )


@dataclass(frozen=True)
class ThresholdSweepRow:
    theta: float
    mode: str                 # "cosine_only" or "verified_dual_stage"
    true_hits: int
    false_hits: int
    vetoed_true: int
    vetoed_false: int
    hit_rate: float           # (true_hits + false_hits) / total_queries
    false_hit_rate_given_hit: float  # f = false_hits / (true_hits + false_hits)
    precision: float
    recall: float


def sweep_adversarial_thresholds(
    pairs: Sequence[AdversarialQueryPair],
    thresholds: Sequence[float],
    veto_engine: SemanticVetoEngine | None = None,
    # Weighting: in realistic enterprise traffic, paraphrased repeats and near-miss
    # traps occur at different priors; allow computing both unweighted benchmark
    # counts and realistic traffic-weighted rates.
) -> list[ThresholdSweepRow]:
    """Evaluate cosine-only and dual-stage verified semantic caching across theta values."""
    engine = veto_engine or SemanticVetoEngine()
    rows: list[ThresholdSweepRow] = []
    n_total = len(pairs)
    n_true_total = sum(1 for p in pairs if p.is_true_equivalent)

    for mode in ("cosine_only", "verified_dual_stage"):
        for theta in thresholds:
            true_hits = 0
            false_hits = 0
            vetoed_true = 0
            vetoed_false = 0
            for pair in pairs:
                if pair.dense_cosine < theta:
                    continue
                if mode == "verified_dual_stage":
                    dec = engine.verify(pair.incoming_query, pair.cached_query)
                    if not dec.accepted:
                        if pair.is_true_equivalent:
                            vetoed_true += 1
                        else:
                            vetoed_false += 1
                        continue
                if pair.is_true_equivalent:
                    true_hits += 1
                else:
                    false_hits += 1

            total_hits = true_hits + false_hits
            h = total_hits / n_total if n_total else 0.0
            f = (false_hits / total_hits) if total_hits > 0 else 0.0
            prec = (true_hits / total_hits) if total_hits > 0 else 1.0
            rec = (true_hits / n_true_total) if n_true_total > 0 else 0.0
            rows.append(
                ThresholdSweepRow(
                    theta=float(theta),
                    mode=mode,
                    true_hits=true_hits,
                    false_hits=false_hits,
                    vetoed_true=vetoed_true,
                    vetoed_false=vetoed_false,
                    hit_rate=h,
                    false_hit_rate_given_hit=f,
                    precision=prec,
                    recall=rec,
                )
            )
    return rows


def solve_optimal_theta_analytical(
    params: CacheEconomicParams,
    thetas: Sequence[float],
    # Parametric traffic-calibrated hit curve h(theta) and false-hit rate f(theta)
    # representing Saffron's 180,000 req/mo knowledge_assistant traffic mix
    # (exact hits handled upstream; semantic layer sees residual queries).
    h_max: float = 0.42,
    theta_mid: float = 0.90,
    slope_h: float = 34.0,
    f_base_at_085: float = 0.085,
    decay_f: float = 18.0,
    veto_false_hit_reduction: float = 0.975,
    veto_true_hit_retention: float = 0.94,
    veto_residual_floor: float = 0.0004,
) -> dict[str, list[dict[str, float]]]:
    """Generate analytical operating curves (h(theta), f(theta), S_net(theta)) for unverified vs verified caches.

    Clearly models the trade-off:
      - Lower theta increases hit rate h(theta) via logistic curve, but raises
        false-hit rate f(theta) exponentially because near-miss numeric/entity/negation
        pairs cluster heavily in [0.92, 0.98].
      - Dual-stage structural veto eliminates 97.5% of false hits down to a small
        unparseable-paraphrase residual floor (0.04%), while retaining 94% of true hits.
    """
    unverified_curve: list[dict[str, float]] = []
    verified_curve: list[dict[str, float]] = []

    for theta in thetas:
        h_raw = h_max / (1.0 + math.exp(slope_h * (theta - theta_mid)))
        f_raw = min(0.50, f_base_at_085 * math.exp(-decay_f * (theta - 0.85)))
        # Ensure high-cosine adversarial tail does not vanish unrealistically even at 0.96:
        f_raw = max(f_raw, 0.0075 * math.exp(-12.0 * (theta - 0.95))) if theta >= 0.95 else f_raw

        out_u = evaluate_cache_economics(params, hit_rate=h_raw, false_hit_rate=f_raw)
        unverified_curve.append(
            {
                "theta": round(float(theta), 4),
                "hit_rate": round(h_raw, 6),
                "false_hit_rate": round(f_raw, 6),
                "net_savings_per_req_usd": round(out_u.net_savings_per_req_usd, 6),
                "monthly_net_usd": round(out_u.monthly_net_usd, 2),
            }
        )

        # Verified dual-stage: retains true hits * retention, slashes false hits by veto reduction
        true_mass = h_raw * (1.0 - f_raw) * veto_true_hit_retention
        false_mass = h_raw * f_raw * (1.0 - veto_false_hit_reduction) + h_raw * (1.0 - f_raw) * veto_residual_floor
        h_ver = min(1.0, true_mass + false_mass)
        f_ver = (false_mass / h_ver) if h_ver > 0.0 else 0.0

        out_v = evaluate_cache_economics(params, hit_rate=h_ver, false_hit_rate=f_ver)
        verified_curve.append(
            {
                "theta": round(float(theta), 4),
                "hit_rate": round(h_ver, 6),
                "false_hit_rate": round(f_ver, 6),
                "net_savings_per_req_usd": round(out_v.net_savings_per_req_usd, 6),
                "monthly_net_usd": round(out_v.monthly_net_usd, 2),
            }
        )

    return {"cosine_only": unverified_curve, "verified_dual_stage": verified_curve}
