"""Layer 2: Dual-stage verified semantic response cache, false-hit veto & net-economic-value solver.

Models:
  1. Partition-scoped vector similarity lookup (pre-filtered by tenant, ACL,
     model, adapter, generation profile, and corpus epoch).
  2. Structural & lexical mismatch veto catching subtle numeric, fiscal-year,
     threshold, negation/modality, entity/jurisdiction, and comparator flips
     that frequently score >0.95 cosine similarity in dense embedding spaces.
  3. Exact net-economic-value solver:
       S_net = h * (1 - f) * c_saved - h * f * C_err - c_lookup
     and break-even false-hit ceiling f*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Iterable, Sequence

import numpy as np

from shlh.semcache.exact import CacheKeyComponents, EpochRegistry


# ---- Slot extraction patterns for Stage-2 false-hit veto ----

_NUMBER_UNIT_RE = re.compile(
    r"(?i)(?:(?:rs\.?|inr|usd|eur|gbp|\$|€|₹)\s*)?"
    r"\b\d+(?:,\d{2,3})*(?:\.\d+)?(?:\s*(?:%|percent|per\s+cent|lakh|lakhs|crore|crores|"
    r"thousand|million|billion|days?|months?|years?|mg|mcg|g|ml|hours?|mins?|minutes?|gb|gib|mb|mib))?\b"
)
_FISCAL_YEAR_RE = re.compile(r"(?i)\b(?:fy|ay|cy)\s*[-]?\s*(?:20\d{2}(?:[-/]\d{2,4})?|\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SECTION_CODE_RE = re.compile(
    r"(?i)\b(?:section|sec\.?|clause|rule|article|art\.?|schedule|form)\s+(?=\S*\d)[0-9a-zA-Z]+(?:[.\-][0-9a-zA-Z]+)*\b"
)
_QUARTER_RE = re.compile(r"(?i)\bq[1-4]\b")

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "cannot",
        "can't",
        "cannot",
        "mustn't",
        "shouldn't",
        "won't",
        "don't",
        "doesn't",
        "prohibit",
        "prohibited",
        "forbid",
        "forbidden",
        "ban",
        "banned",
        "exempt",
        "exempted",
        "exclude",
        "excluded",
        "excluding",
        "except",
        "unless",
        "disallow",
        "disallowed",
        "non",
        "absent",
        "negative",
    }
)

_MODALITY_GROUPS = {
    "mandatory": frozenset({"must", "mandatory", "required", "shall", "obligatory"}),
    "permissive": frozenset({"may", "optional", "permitted", "allowed", "can"}),
}

_COMPARATOR_TOKENS = frozenset(
    {
        "before",
        "after",
        "prior",
        "following",
        "above",
        "below",
        "over",
        "exceed",
        "exceeds",
        "exceeding",
        "minimum",
        "maximum",
        "min",
        "max",
        "less",
        "more",
        "greater",
        "fewer",
        "atleast",
        "atmost",
        "old",
        "new",
        "pre",
        "post",
        "increase",
        "decrease",
        "higher",
        "lower",
    }
)

_SCOPE_ENTITY_TOKENS = frozenset(
    {
        # Jurisdictions & tax entities
        "india",
        "indian",
        "eu",
        "european",
        "us",
        "usa",
        "uk",
        "germany",
        "german",
        "individual",
        "individuals",
        "company",
        "companies",
        "corporate",
        "huf",
        "llp",
        "partnership",
        "firm",
        "resident",
        "non-resident",
        "nri",
        "domestic",
        "foreign",
        "b2b",
        "b2c",
        "interstate",
        "intrastate",
        "igst",
        "cgst",
        "sgst",
        "gst",
        "tds",
        "tcs",
        # Data classification & organisational scope
        "restricted",
        "confidential",
        "internal",
        "external",
        "public",
        "client",
        "employee",
        "staff",
        "contractor",
        "auditor",
        "vendor",
        "air-gapped",
        "cloud",
        "laptop",
        "server",
        "training",
        "evaluation",
        # Clinical / Aldermoor high-risk scope markers
        "warfarin",
        "heparin",
        "metformin",
        "insulin",
        "penicillin",
        "aspirin",
        "allergy",
        "allergic",
        "paediatric",
        "pediatric",
        "adult",
        "geriatric",
        "pregnant",
        "renal",
        "hepatic",
        "inpatient",
        "outpatient",
        "discharge",
        "admission",
        "contraindicated",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*")


@dataclass(frozen=True)
class InvarianceSlots:
    """High-salience factual slots extracted from a query for Stage-2 mismatch veto."""

    numbers_and_dates: frozenset[str]
    sections_and_clauses: frozenset[str]
    negations: frozenset[str]
    modalities: frozenset[str]
    comparators: frozenset[str]
    scope_entities: frozenset[str]


def _normalise_numeric_token(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().lower())
    s = s.replace(",", "")
    s = s.replace("per cent", "%").replace("percent", "%")
    s = s.replace("rs.", "inr").replace("rs ", "inr ").replace("₹", "inr ")
    s = s.replace("$", "usd ").replace("€", "eur ")
    s = re.sub(r"\blakhs\b", "lakh", s)
    s = re.sub(r"\bcrores\b", "crore", s)
    s = re.sub(r"\bdays\b", "day", s)
    s = re.sub(r"\bmonths\b", "month", s)
    s = re.sub(r"\byears\b", "year", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_invariance_slots(text: str) -> InvarianceSlots:
    """Extract numeric, date, statutory section, negation, modality, comparator, and entity slots."""
    lower = text.lower()
    raw_tokens = _TOKEN_RE.findall(lower)
    token_set = set(raw_tokens)

    # Normalised numbers, currency amounts, thresholds, years, dates, quarters
    nums = {_normalise_numeric_token(m.group(0)) for m in _NUMBER_UNIT_RE.finditer(text)}
    fys = {re.sub(r"\s+", "", m.group(0).lower()) for m in _FISCAL_YEAR_RE.finditer(text)}
    dates = {m.group(0) for m in _ISO_DATE_RE.finditer(text)}
    quarters = {m.group(0).lower() for m in _QUARTER_RE.finditer(text)}
    sections = {re.sub(r"\s+", " ", m.group(0).lower()).replace("sec.", "section").replace("art.", "article") for m in _SECTION_CODE_RE.finditer(text)}

    negations = frozenset(t for t in token_set if t in _NEGATION_TOKENS or t.startswith("non-"))
    modalities = frozenset(
        group for group, words in _MODALITY_GROUPS.items() if token_set & words
    )
    comparators = frozenset(t for t in token_set if t in _COMPARATOR_TOKENS)
    scope_entities = frozenset(t for t in token_set if t in _SCOPE_ENTITY_TOKENS)

    return InvarianceSlots(
        numbers_and_dates=frozenset(nums | fys | dates | quarters),
        sections_and_clauses=frozenset(sections),
        negations=negations,
        modalities=modalities,
        comparators=comparators,
        scope_entities=scope_entities,
    )


@dataclass(frozen=True)
class VetoDecision:
    """Result of Stage-2 structural/lexical mismatch verification."""

    accepted: bool
    veto_reasons: tuple[str, ...]
    query_slots: InvarianceSlots
    candidate_slots: InvarianceSlots


class SemanticVetoEngine:
    """Stage-2 deterministic structural mismatch veto for semantic response caching."""

    def __init__(
        self,
        veto_numbers: bool = True,
        veto_sections: bool = True,
        veto_negations: bool = True,
        veto_comparators: bool = True,
        veto_entities: bool = True,
    ) -> None:
        self.veto_numbers = veto_numbers
        self.veto_sections = veto_sections
        self.veto_negations = veto_negations
        self.veto_comparators = veto_comparators
        self.veto_entities = veto_entities

    def verify(self, query_text: str, candidate_text: str) -> VetoDecision:
        q_slots = extract_invariance_slots(query_text)
        c_slots = extract_invariance_slots(candidate_text)
        reasons: list[str] = []

        if self.veto_numbers and q_slots.numbers_and_dates != c_slots.numbers_and_dates:
            reasons.append("numeric_or_date_mismatch")
        if self.veto_sections and q_slots.sections_and_clauses != c_slots.sections_and_clauses:
            reasons.append("statutory_section_mismatch")
        if self.veto_negations:
            q_neg = bool(q_slots.negations)
            c_neg = bool(c_slots.negations)
            if q_neg != c_neg or q_slots.negations != c_slots.negations:
                reasons.append("negation_polarity_flip")
            elif q_slots.modalities != c_slots.modalities and (q_slots.modalities and c_slots.modalities):
                reasons.append("modality_strength_flip")
        if self.veto_comparators and q_slots.comparators != c_slots.comparators:
            reasons.append("comparator_or_temporal_mismatch")
        if self.veto_entities and q_slots.scope_entities != c_slots.scope_entities:
            reasons.append("entity_or_scope_mismatch")

        return VetoDecision(
            accepted=(len(reasons) == 0),
            veto_reasons=tuple(reasons),
            query_slots=q_slots,
            candidate_slots=c_slots,
        )


# ---- Deterministic CPU embedder (Tier T0) ----

class CharNgramEmbedder:
    """Deterministic character 3/4-gram + word-hash L2-normalised embedder for Tier T0 CPU runs.

    Demonstrates natively why bag-of-subword / dense semantic encoders assign
    very high cosine similarity (>0.92–0.98) to near-identical sentences that
    differ by a single digit, negation word, or entity token.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        cleaned = " " + re.sub(r"\s+", " ", text.strip().lower()) + " "
        # Character 3-grams and 4-grams
        for n, weight in ((3, 1.0), (4, 0.8)):
            for i in range(max(0, len(cleaned) - n + 1)):
                gram = cleaned[i : i + n]
                h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
                idx = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                vec[idx] += sign * weight
        # Word unigrams (weighted)
        for tok in _TOKEN_RE.findall(cleaned):
            h = int.from_bytes(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * 1.5
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class SemanticCacheRecord:
    partition_key: str
    tenant_id: str
    epoch_token: str
    query_text: str
    embedding: np.ndarray
    response_text: str
    cited_doc_ids: tuple[str, ...]
    created_at_s: float
    ttl_s: float


@dataclass
class SemanticLookupResult:
    hit: bool
    similarity: float
    matched_query: str | None
    response_text: str | None
    veto_decision: VetoDecision | None
    status: str  # "hit", "miss_below_threshold", "miss_empty_partition", "vetoed"


@dataclass
class SemanticCacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    vetoed: int = 0
    epoch_evictions: int = 0
    tombstone_blocks: int = 0
    stale_write_rejections: int = 0


class VerifiedSemanticCache:
    """Layer 2 partition-scoped semantic response cache with optional Stage-2 veto."""

    def __init__(
        self,
        epoch_registry: EpochRegistry,
        threshold: float = 0.92,
        veto_engine: SemanticVetoEngine | None = None,
        embedder: CharNgramEmbedder | None = None,
        default_ttl_s: float = 86_400.0,
    ) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must lie in (0, 1]")
        self.epoch_registry = epoch_registry
        self.threshold = threshold
        self.veto_engine = veto_engine
        self.embedder = embedder or CharNgramEmbedder()
        self.default_ttl_s = default_ttl_s
        # Hard-partitioned by partition_key (pre-filter isolation!)
        self._partitions: dict[str, list[SemanticCacheRecord]] = {}
        self.stats = SemanticCacheStats()

    def put(
        self,
        components: CacheKeyComponents,
        query_text: str,
        response_text: str,
        now_s: float,
        embedding: np.ndarray | None = None,
        cited_doc_ids: Sequence[str] = (),
        ttl_s: float | None = None,
    ) -> bool:
        part_key = components.partition_key()
        if not self.epoch_registry.is_epoch_current(components.tenant_id, components.doc_corpus_epoch):
            self.stats.stale_write_rejections += 1
            return False
        if self.epoch_registry.has_tombstoned_citation(components.tenant_id, cited_doc_ids):
            self.stats.tombstone_blocks += 1
            return False
        vec = self.embedder.embed(query_text) if embedding is None else np.asarray(embedding, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise ValueError("embedding must have non-zero norm")
        vec = vec / norm

        rec = SemanticCacheRecord(
            partition_key=part_key,
            tenant_id=components.tenant_id,
            epoch_token=components.doc_corpus_epoch,
            query_text=query_text,
            embedding=vec,
            response_text=response_text,
            cited_doc_ids=tuple(cited_doc_ids),
            created_at_s=now_s,
            ttl_s=self.default_ttl_s if ttl_s is None else ttl_s,
        )
        self._partitions.setdefault(part_key, []).append(rec)
        return True

    def get(
        self,
        components: CacheKeyComponents,
        query_text: str,
        now_s: float,
        embedding: np.ndarray | None = None,
    ) -> SemanticLookupResult:
        self.stats.lookups += 1
        part_key = components.partition_key()
        bucket = self._partitions.get(part_key, [])
        if not bucket:
            self.stats.misses += 1
            return SemanticLookupResult(False, 0.0, None, None, None, "miss_empty_partition")

        q_vec = self.embedder.embed(query_text) if embedding is None else np.asarray(embedding, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            self.stats.misses += 1
            return SemanticLookupResult(False, 0.0, None, None, None, "miss_below_threshold")
        q_vec = q_vec / q_norm

        valid_records: list[SemanticCacheRecord] = []
        best_sim = -1.0
        best_rec: SemanticCacheRecord | None = None

        for rec in bucket:
            if (now_s - rec.created_at_s) >= rec.ttl_s:
                continue
            if not self.epoch_registry.is_epoch_current(rec.tenant_id, rec.epoch_token):
                self.stats.epoch_evictions += 1
                continue
            if self.epoch_registry.has_tombstoned_citation(rec.tenant_id, rec.cited_doc_ids):
                self.stats.tombstone_blocks += 1
                continue
            valid_records.append(rec)
            sim = float(np.dot(q_vec, rec.embedding))
            if sim > best_sim:
                best_sim = sim
                best_rec = rec

        self._partitions[part_key] = valid_records

        if best_rec is None or best_sim < self.threshold:
            self.stats.misses += 1
            return SemanticLookupResult(
                False,
                max(0.0, best_sim),
                best_rec.query_text if best_rec else None,
                None,
                None,
                "miss_below_threshold",
            )

        if self.veto_engine is not None:
            decision = self.veto_engine.verify(query_text, best_rec.query_text)
            if not decision.accepted:
                self.stats.vetoed += 1
                self.stats.misses += 1
                return SemanticLookupResult(
                    False,
                    best_sim,
                    best_rec.query_text,
                    None,
                    decision,
                    "vetoed",
                )
            self.stats.hits += 1
            return SemanticLookupResult(True, best_sim, best_rec.query_text, best_rec.response_text, decision, "hit")

        self.stats.hits += 1
        return SemanticLookupResult(True, best_sim, best_rec.query_text, best_rec.response_text, None, "hit")


# ---- Net-Economic-Value Solver ----

@dataclass(frozen=True)
class CacheEconomicParams:
    """Economic inputs for a single workload's semantic or exact cache evaluation."""

    workload_name: str
    monthly_requests: int
    c_saved_usd: float      # marginal inference + guardrail cost saved on a true cache hit (USD/req)
    c_err_usd: float        # expected business/remediation cost of a single false cache hit (USD/false hit)
    c_lookup_usd: float = 0.0   # per-request embedding + ANN + veto lookup variable cost (USD/req)
    fixed_monthly_infra_usd: float = 0.0  # fixed vector-store + cache cluster monthly operating cost (USD/mo)


@dataclass(frozen=True)
class CacheEconomicOutcome:
    hit_rate: float
    false_hit_rate: float
    net_savings_per_req_usd: float
    gross_true_hit_savings_per_req_usd: float
    expected_error_cost_per_req_usd: float
    lookup_cost_per_req_usd: float
    monthly_net_usd: float
    breakeven_false_hit_rate_pure: float
    breakeven_false_hit_rate_with_lookup: float
    economically_viable: bool


def breakeven_false_hit_rate(
    c_saved_usd: float,
    c_err_usd: float,
    hit_rate: float | None = None,
    c_lookup_usd: float = 0.0,
) -> float:
    """Compute exact break-even false-hit rate f* where S_net = 0.

    Pure hit-economics form (c_lookup = 0):
        f* = c_saved / (c_saved + C_err)

    Full form including per-request lookup overhead c_lookup at hit rate h > 0:
        f*_full = (h * c_saved - c_lookup) / (h * (c_saved + C_err))
    """
    if c_saved_usd < 0 or c_err_usd < 0 or c_lookup_usd < 0:
        raise ValueError("Costs must be non-negative")
    denom = c_saved_usd + c_err_usd
    if denom == 0.0:
        return 0.0
    if hit_rate is None or c_lookup_usd == 0.0:
        return c_saved_usd / denom
    if hit_rate <= 0.0:
        return 0.0
    f_star = (hit_rate * c_saved_usd - c_lookup_usd) / (hit_rate * denom)
    return max(0.0, min(1.0, f_star))


def evaluate_cache_economics(
    params: CacheEconomicParams,
    hit_rate: float,
    false_hit_rate: float,
) -> CacheEconomicOutcome:
    """Evaluate exact per-request and monthly net economic value of caching.

    Implements:
        S_net = h * (1 - f) * c_saved - h * f * C_err - c_lookup
        Monthly_net = N_monthly * S_net - fixed_monthly_infra_usd
    """
    if not (0.0 <= hit_rate <= 1.0):
        raise ValueError("hit_rate must lie in [0, 1]")
    if not (0.0 <= false_hit_rate <= 1.0):
        raise ValueError("false_hit_rate must lie in [0, 1]")
    if params.monthly_requests < 0:
        raise ValueError("monthly_requests must be non-negative")

    gross_true = hit_rate * (1.0 - false_hit_rate) * params.c_saved_usd
    err_cost = hit_rate * false_hit_rate * params.c_err_usd
    s_net = gross_true - err_cost - params.c_lookup_usd
    monthly_net = params.monthly_requests * s_net - params.fixed_monthly_infra_usd

    f_pure = breakeven_false_hit_rate(params.c_saved_usd, params.c_err_usd)
    f_full = breakeven_false_hit_rate(params.c_saved_usd, params.c_err_usd, hit_rate=hit_rate, c_lookup_usd=params.c_lookup_usd)

    return CacheEconomicOutcome(
        hit_rate=hit_rate,
        false_hit_rate=false_hit_rate,
        net_savings_per_req_usd=s_net,
        gross_true_hit_savings_per_req_usd=gross_true,
        expected_error_cost_per_req_usd=err_cost,
        lookup_cost_per_req_usd=params.c_lookup_usd,
        monthly_net_usd=monthly_net,
        breakeven_false_hit_rate_pure=f_pure,
        breakeven_false_hit_rate_with_lookup=f_full,
        economically_viable=(monthly_net > 0.0),
    )


def compute_saffron_knowledge_assistant_call_cost(
    mean_input_tokens: int = 9000,
    cached_prefix_tokens: int = 3500,
    prefix_cache_hit_prob: float = 0.50,
    mean_output_tokens: int = 450,
    mean_reasoning_tokens: int = 800,
    frontier_input_per_m: float = 10.0,
    frontier_cached_per_m: float = 1.0,
    frontier_output_per_m: float = 50.0,
    small_input_per_m: float = 0.10,
    small_output_per_m: float = 0.50,
    guardrail_output_tokens: int = 50,
) -> dict[str, float]:
    """Compute exact per-call variable cost for Saffron Ledger's knowledge_assistant.

    Matches Case Ledger October 2026 workload parameters:
      9,000 input (3,500 cached prefix @ 50% hit), 450 visible + 800 reasoning output,
      plus 1 small-tier guardrail call per request.
    """
    eff_cached_in = cached_prefix_tokens * prefix_cache_hit_prob
    eff_uncached_in = mean_input_tokens - eff_cached_in
    primary_input_usd = (eff_uncached_in * frontier_input_per_m + eff_cached_in * frontier_cached_per_m) / 1_000_000.0
    primary_output_usd = ((mean_output_tokens + mean_reasoning_tokens) * frontier_output_per_m) / 1_000_000.0
    guardrail_usd = (mean_input_tokens * small_input_per_m + guardrail_output_tokens * small_output_per_m) / 1_000_000.0
    total_usd = primary_input_usd + primary_output_usd + guardrail_usd
    return {
        "effective_cached_input_tokens": eff_cached_in,
        "effective_uncached_input_tokens": eff_uncached_in,
        "primary_input_usd": primary_input_usd,
        "primary_output_usd": primary_output_usd,
        "guardrail_usd": guardrail_usd,
        "total_per_call_usd": total_usd,
    }
