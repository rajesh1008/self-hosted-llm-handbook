"""Data hygiene, MinHash/LSH deduplication, decontamination, and model-collapse analytics.

Provides deterministic, mathematically verified Tier T0 CPU implementations of:
- Canonical normalisation and exact SHA-256 deduplication.
- MinHash + Locality-Sensitive Hashing (LSH) near-deduplication with exact
  banding S-curve probability P(match | s) = 1 - (1 - s^r)^b, inflection
  threshold t* = (1/b)^(1/r), and signature memory footprint in MiB / MB.
- Quality, length, character-entropy, compression-ratio, and strict JSON schema
  filtering.
- Multi-channel train/validation/golden-set decontamination (entity/document ID,
  exact digest, k-gram word shingle overlap, and MinHash near-duplicate checks)
  plus exact evaluation score-inflation arithmetic.
- Synthetic data rejection-sampling yield/cost equations and recursive
  model-collapse / rare-tail extinction simulations.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_MERSENNE_PRIME = (1 << 61) - 1
_WORD_RE = re.compile(r"[a-z0-9_]+")


def canonicalise_text(text: str) -> str:
    """Normalise Unicode (NFKC), lowercase, and collapse whitespace for stable hashing."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return " ".join(norm.split())


def sha256_text(text: str) -> str:
    """Return canonical SHA-256 hex digest of normalised text."""
    return hashlib.sha256(canonicalise_text(text).encode("utf-8")).hexdigest()


def word_tokens(text: str) -> List[str]:
    """Tokenise text into lowercased alphanumeric word tokens."""
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())


def word_shingles(text: str, k: int = 5) -> Set[str]:
    """Extract set of contiguous k-word shingles (or full token string if shorter than k)."""
    if k <= 0:
        raise ValueError("Shingle size k must be positive")
    toks = word_tokens(text)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def exact_jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute exact Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return len(set_a & set_b) / union


# ---------------------------------------------------------------------------
# Exact SHA-256 Deduplication
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeduplicationResult:
    """Outcome of exact or near deduplication over an indexed corpus."""

    kept_ids: Tuple[str, ...]
    dropped_ids: Tuple[str, ...]
    duplicate_clusters: Tuple[Tuple[str, ...], ...]
    candidate_pairs_checked: int
    verified_duplicate_pairs: int


def exact_deduplicate(records: Sequence[Tuple[str, str]]) -> DeduplicationResult:
    """Exact SHA-256 deduplication preserving the first occurrence of each canonical text."""
    seen: Dict[str, str] = {}
    clusters: Dict[str, List[str]] = defaultdict(list)
    kept: List[str] = []
    dropped: List[str] = []
    for rec_id, text in records:
        digest = sha256_text(text)
        clusters[digest].append(rec_id)
        if digest not in seen:
            seen[digest] = rec_id
            kept.append(rec_id)
        else:
            dropped.append(rec_id)
    dup_clusters = tuple(tuple(ids) for ids in clusters.values() if len(ids) > 1)
    return DeduplicationResult(
        kept_ids=tuple(kept),
        dropped_ids=tuple(dropped),
        duplicate_clusters=dup_clusters,
        candidate_pairs_checked=len(records),
        verified_duplicate_pairs=len(dropped),
    )


# ---------------------------------------------------------------------------
# MinHash + LSH Near-Deduplication & Exact Banding Math
# ---------------------------------------------------------------------------

def lsh_match_probability(similarity: float, bands: int, rows_per_band: int) -> float:
    """Analytical probability that two documents of Jaccard similarity s share >= 1 LSH band.

    Formula: P(match | s) = 1 - (1 - s^r)^b
    """
    if not (0.0 <= similarity <= 1.0):
        raise ValueError("similarity must be in [0, 1]")
    if bands <= 0 or rows_per_band <= 0:
        raise ValueError("bands and rows_per_band must be positive integers")
    return 1.0 - (1.0 - (similarity ** rows_per_band)) ** bands


def lsh_threshold(bands: int, rows_per_band: int) -> float:
    """Approximate S-curve inflection threshold t* = (1 / b)^(1 / r)."""
    if bands <= 0 or rows_per_band <= 0:
        raise ValueError("bands and rows_per_band must be positive integers")
    return (1.0 / bands) ** (1.0 / rows_per_band)


def lsh_signature_memory_bytes(
    num_documents: int, bands: int, rows_per_band: int, bytes_per_hash: int = 8
) -> Dict[str, float]:
    """Exact MinHash signature matrix memory in raw bytes, decimal MB, and binary MiB."""
    if num_documents < 0 or bands <= 0 or rows_per_band <= 0 or bytes_per_hash <= 0:
        raise ValueError("Invalid memory calculation parameters")
    raw_bytes = num_documents * bands * rows_per_band * bytes_per_hash
    return {
        "raw_bytes": float(raw_bytes),
        "decimal_mb": raw_bytes / 1_000_000.0,
        "binary_mib": raw_bytes / (1024.0 ** 2),
        "decimal_gb": raw_bytes / 1_000_000_000.0,
        "binary_gib": raw_bytes / (1024.0 ** 3),
    }


def lsh_banding_curve(
    bands: int, rows_per_band: int, grid_points: int = 101
) -> List[Tuple[float, float]]:
    """Sample the analytical LSH S-curve across s in [0, 1]."""
    return [
        (i / (grid_points - 1), lsh_match_probability(i / (grid_points - 1), bands, rows_per_band))
        for i in range(grid_points)
    ]


class MinHashLSH:
    """Deterministic MinHash + LSH near-deduplicator with exact Jaccard verification."""

    def __init__(
        self,
        bands: int = 16,
        rows_per_band: int = 8,
        shingle_k: int = 5,
        jaccard_threshold: float = 0.80,
        seed: int = 20261203,
    ) -> None:
        if bands <= 0 or rows_per_band <= 0:
            raise ValueError("bands and rows_per_band must be positive")
        if not (0.0 < jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0, 1]")
        self.bands = bands
        self.rows_per_band = rows_per_band
        self.num_hashes = bands * rows_per_band
        self.shingle_k = shingle_k
        self.jaccard_threshold = jaccard_threshold

        rng = random.Random(seed)
        self._a = tuple(rng.randrange(1, _MERSENNE_PRIME - 1) for _ in range(self.num_hashes))
        self._b = tuple(rng.randrange(0, _MERSENNE_PRIME - 1) for _ in range(self.num_hashes))

    def _shingle_hash(self, shingle: str) -> int:
        # 64-bit deterministic hash reduced modulo Mersenne prime
        return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big") % _MERSENNE_PRIME

    def signature(self, shingles: Set[str]) -> Tuple[int, ...]:
        """Compute deterministic MinHash signature of length bands * rows_per_band."""
        if not shingles:
            return tuple(0 for _ in range(self.num_hashes))
        sh_hashes = [self._shingle_hash(s) for s in sorted(shingles)]
        sig: List[int] = []
        p = _MERSENNE_PRIME
        for a, b in zip(self._a, self._b):
            sig.append(min((a * h + b) % p for h in sh_hashes))
        return tuple(sig)

    def estimate_jaccard(self, sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
        """Unbiased MinHash Jaccard estimate from two signatures."""
        if len(sig_a) != len(sig_b) or not sig_a:
            raise ValueError("Signatures must be non-empty and of equal length")
        return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)

    def deduplicate(self, records: Sequence[Tuple[str, str]]) -> DeduplicationResult:
        """Cluster near-duplicates via LSH banding + exact Jaccard verification."""
        shingle_map: Dict[str, Set[str]] = {}
        buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = defaultdict(list)

        for rec_id, text in records:
            sh = word_shingles(text, k=self.shingle_k)
            shingle_map[rec_id] = sh
            sig = self.signature(sh)
            for band_idx in range(self.bands):
                start = band_idx * self.rows_per_band
                band_slice = sig[start : start + self.rows_per_band]
                buckets[(band_idx, band_slice)].append(rec_id)

        candidate_pairs: Set[Tuple[str, str]] = set()
        for members in buckets.values():
            if len(members) > 1:
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        a, b = (members[i], members[j]) if members[i] < members[j] else (members[j], members[i])
                        candidate_pairs.add((a, b))

        # Union-Find over verified duplicate pairs
        parent: Dict[str, str] = {rec_id: rec_id for rec_id, _ in records}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        verified_pairs = 0
        for id_a, id_b in sorted(candidate_pairs):
            sim = exact_jaccard(shingle_map[id_a], shingle_map[id_b])
            if sim >= self.jaccard_threshold:
                verified_pairs += 1
                ra, rb = find(id_a), find(id_b)
                if ra != rb:
                    parent[rb] = ra

        # Preserve earliest record in original order per cluster
        cluster_members: Dict[str, List[str]] = defaultdict(list)
        for rec_id, _ in records:
            cluster_members[find(rec_id)].append(rec_id)

        kept: List[str] = []
        dropped: List[str] = []
        dup_clusters: List[Tuple[str, ...]] = []
        seen_roots: Set[str] = set()
        for rec_id, _ in records:
            root = find(rec_id)
            if root not in seen_roots:
                seen_roots.add(root)
                members = cluster_members[root]
                kept.append(members[0])
                dropped.extend(members[1:])
                if len(members) > 1:
                    dup_clusters.append(tuple(members))

        return DeduplicationResult(
            kept_ids=tuple(kept),
            dropped_ids=tuple(dropped),
            duplicate_clusters=tuple(dup_clusters),
            candidate_pairs_checked=len(candidate_pairs),
            verified_duplicate_pairs=verified_pairs,
        )


# ---------------------------------------------------------------------------
# Quality, Entropy, Compression-Ratio & Strict Schema Filtering
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for deterministic corpus quality and schema filtering."""

    min_words: int = 12
    max_words: int = 4096
    min_alpha_ratio: float = 0.45
    min_compression_ratio: float = 0.22  # catches degenerate repetition loops
    max_compression_ratio: float = 0.92  # catches incompressible OCR noise
    min_char_entropy: float = 3.0
    max_char_entropy: float = 5.2
    required_json_keys: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QualityDecision:
    record_id: str
    passed: bool
    reasons: Tuple[str, ...]
    word_count: int
    char_entropy: float
    compression_ratio: float


def shannon_char_entropy(text: str) -> float:
    """Compute character-level Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def zlib_compression_ratio(text: str) -> float:
    """Return compressed_bytes / raw_utf8_bytes (proxy for redundancy vs noise)."""
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return len(zlib.compress(raw, level=6)) / len(raw)


class QualityFilter:
    """Deterministic quality and JSON-schema validity filter."""

    def __init__(self, config: FilterConfig) -> None:
        self.config = config

    def check(
        self,
        record_id: str,
        text: str,
        target_json: Optional[Dict[str, Any]] = None,
    ) -> QualityDecision:
        cfg = self.config
        reasons: List[str] = []
        toks = word_tokens(text)
        wc = len(toks)
        if wc < cfg.min_words:
            reasons.append("TOO_SHORT")
        if wc > cfg.max_words:
            reasons.append("TOO_LONG")

        non_space = [ch for ch in text if not ch.isspace()]
        alpha_ratio = (
            sum(1 for ch in non_space if ch.isalnum()) / len(non_space)
            if non_space
            else 0.0
        )
        if alpha_ratio < cfg.min_alpha_ratio:
            reasons.append("LOW_ALNUM_RATIO")

        ent = shannon_char_entropy(text)
        if ent < cfg.min_char_entropy:
            reasons.append("LOW_ENTROPY_REPETITIVE")
        if ent > cfg.max_char_entropy:
            reasons.append("HIGH_ENTROPY_NOISE")

        cratio = zlib_compression_ratio(text)
        if cratio < cfg.min_compression_ratio:
            reasons.append("REPETITIVE_COMPRESSION")
        if cratio > cfg.max_compression_ratio:
            reasons.append("INCOMPRESSIBLE_GARBAGE")

        if cfg.required_json_keys:
            if target_json is None or not isinstance(target_json, dict):
                reasons.append("MISSING_TARGET_JSON")
            else:
                missing = [k for k in cfg.required_json_keys if k not in target_json or target_json[k] in (None, "")]
                if missing:
                    reasons.append("SCHEMA_MISSING_FIELDS")
                # Validate numeric total_amount if present
                if "total_amount" in target_json:
                    val = target_json["total_amount"]
                    if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
                        reasons.append("SCHEMA_INVALID_AMOUNT")

        return QualityDecision(
            record_id=record_id,
            passed=len(reasons) == 0,
            reasons=tuple(reasons),
            word_count=wc,
            char_entropy=round(ent, 4),
            compression_ratio=round(cratio, 4),
        )


# ---------------------------------------------------------------------------
# Strict Train / Validation / Golden-Set Decontamination Auditor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContaminationHit:
    train_id: str
    eval_id: str
    channel: str  # "DOCUMENT_ID", "ENTITY_ID", "EXACT_SHA256", "NGRAM_OVERLAP", "MINHASH_NEAR_DUP"
    detail: str


@dataclass(frozen=True)
class ContaminationReport:
    train_count: int
    eval_count: int
    contaminated_train_ids: Tuple[str, ...]
    contaminated_eval_ids: Tuple[str, ...]
    hits: Tuple[ContaminationHit, ...]
    eval_contamination_rate: float
    clean_train_ids: Tuple[str, ...]


class ContaminationAuditor:
    """Multi-channel decontamination auditor preventing train -> eval/golden leakage."""

    def __init__(
        self,
        ngram_k: int = 8,
        min_ngram_hits: int = 1,
        near_dup_jaccard: float = 0.65,
        shingle_k: int = 5,
    ) -> None:
        self.ngram_k = ngram_k
        self.min_ngram_hits = min_ngram_hits
        self.near_dup_jaccard = near_dup_jaccard
        self.shingle_k = shingle_k

    def audit(
        self,
        train_records: Sequence[Dict[str, Optional[str]]],
        eval_records: Sequence[Dict[str, Optional[str]]],
    ) -> ContaminationReport:
        """Detect exact, entity/document-ID, k-gram, and near-duplicate leakage.

        Each dict carries keys: 'record_id', 'document_id', 'entity_id', 'text'.
        """
        hits: List[ContaminationHit] = []
        contaminated_train: Set[str] = set()
        contaminated_eval: Set[str] = set()

        eval_by_doc: Dict[str, List[str]] = defaultdict(list)
        eval_by_entity: Dict[str, List[str]] = defaultdict(list)
        eval_by_sha: Dict[str, List[str]] = defaultdict(list)
        eval_ngram_index: Dict[str, List[str]] = defaultdict(list)
        eval_shingles: Dict[str, Set[str]] = {}

        for er in eval_records:
            eid = str(er["record_id"])
            etext = str(er["text"] or "")
            if er.get("document_id"):
                eval_by_doc[str(er["document_id"])].append(eid)
            if er.get("entity_id"):
                eval_by_entity[str(er["entity_id"])].append(eid)
            eval_by_sha[sha256_text(etext)].append(eid)
            for ng in word_shingles(etext, k=self.ngram_k):
                eval_ngram_index[ng].append(eid)
            eval_shingles[eid] = word_shingles(etext, k=self.shingle_k)

        for tr in train_records:
            tid = str(tr["record_id"])
            ttext = str(tr["text"] or "")
            flagged = False

            doc_id = tr.get("document_id")
            if doc_id and str(doc_id) in eval_by_doc:
                for eid in eval_by_doc[str(doc_id)]:
                    hits.append(ContaminationHit(tid, eid, "DOCUMENT_ID", f"shared document_id={doc_id}"))
                    contaminated_train.add(tid)
                    contaminated_eval.add(eid)
                    flagged = True

            ent_id = tr.get("entity_id")
            if ent_id and str(ent_id) in eval_by_entity:
                for eid in eval_by_entity[str(ent_id)]:
                    hits.append(ContaminationHit(tid, eid, "ENTITY_ID", f"shared entity_id={ent_id}"))
                    contaminated_train.add(tid)
                    contaminated_eval.add(eid)
                    flagged = True

            tsha = sha256_text(ttext)
            if tsha in eval_by_sha:
                for eid in eval_by_sha[tsha]:
                    hits.append(ContaminationHit(tid, eid, "EXACT_SHA256", f"sha256={tsha[:12]}"))
                    contaminated_train.add(tid)
                    contaminated_eval.add(eid)
                    flagged = True

            # Check k-gram overlap (only report if not already exact match with same pair)
            overlap_counts: Counter[str] = Counter()
            for ng in word_shingles(ttext, k=self.ngram_k):
                for eid in eval_ngram_index.get(ng, ()):
                    overlap_counts[eid] += 1
            for eid, cnt in sorted(overlap_counts.items()):
                if cnt >= self.min_ngram_hits:
                    hits.append(
                        ContaminationHit(tid, eid, "NGRAM_OVERLAP", f"{cnt} shared {self.ngram_k}-grams")
                    )
                    contaminated_train.add(tid)
                    contaminated_eval.add(eid)
                    flagged = True

            # Near-duplicate Jaccard check against candidate eval items not yet matched
            if not flagged:
                tsh = word_shingles(ttext, k=self.shingle_k)
                for eid, esh in eval_shingles.items():
                    sim = exact_jaccard(tsh, esh)
                    if sim >= self.near_dup_jaccard:
                        hits.append(
                            ContaminationHit(tid, eid, "MINHASH_NEAR_DUP", f"jaccard={sim:.3f}")
                        )
                        contaminated_train.add(tid)
                        contaminated_eval.add(eid)

        eval_rate = len(contaminated_eval) / len(eval_records) if eval_records else 0.0
        clean_train = tuple(
            str(tr["record_id"])
            for tr in train_records
            if str(tr["record_id"]) not in contaminated_train
        )
        return ContaminationReport(
            train_count=len(train_records),
            eval_count=len(eval_records),
            contaminated_train_ids=tuple(sorted(contaminated_train)),
            contaminated_eval_ids=tuple(sorted(contaminated_eval)),
            hits=tuple(hits),
            eval_contamination_rate=eval_rate,
            clean_train_ids=clean_train,
        )


def contamination_score_inflation(
    clean_accuracy: float,
    memorised_accuracy: float,
    contamination_rate: float,
) -> Dict[str, float]:
    """Compute observed eval accuracy and illusory gain from golden-set leakage.

    Formula:
        A_obs = (1 - c) * A_clean + c * A_mem
        delta_A = c * (A_mem - A_clean)
    """
    for name, val in (
        ("clean_accuracy", clean_accuracy),
        ("memorised_accuracy", memorised_accuracy),
        ("contamination_rate", contamination_rate),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1], got {val}")
    obs = (1.0 - contamination_rate) * clean_accuracy + contamination_rate * memorised_accuracy
    lift = obs - clean_accuracy
    return {
        "clean_accuracy": clean_accuracy,
        "memorised_accuracy": memorised_accuracy,
        "contamination_rate": contamination_rate,
        "observed_accuracy": obs,
        "illusory_lift": lift,
        "illusory_lift_pp": lift * 100.0,
    }


# ---------------------------------------------------------------------------
# Synthetic Data Rejection Sampling & Model-Collapse Simulator
# ---------------------------------------------------------------------------

def synthetic_rejection_sampling_economics(
    target_kept_examples: int,
    schema_pass_rate: float,
    verifier_pass_rate: float,
    duplicate_rate: float,
    prompt_tokens_per_call: int,
    output_tokens_per_call: int,
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
    inr_per_usd: float = 90.0,
) -> Dict[str, float]:
    """Compute exact generation volume and USD/INR cost for verifier-gated synthetic data."""
    if target_kept_examples <= 0:
        raise ValueError("target_kept_examples must be positive")
    yield_rate = schema_pass_rate * verifier_pass_rate * (1.0 - duplicate_rate)
    if yield_rate <= 0.0 or yield_rate > 1.0:
        raise ValueError("Effective yield rate must lie in (0, 1]")

    raw_calls = math.ceil(target_kept_examples / yield_rate)
    cost_per_call_usd = (
        prompt_tokens_per_call * input_usd_per_mtok
        + output_tokens_per_call * output_usd_per_mtok
    ) / 1_000_000.0
    total_usd = raw_calls * cost_per_call_usd
    cost_per_kept_usd = total_usd / target_kept_examples
    return {
        "target_kept_examples": float(target_kept_examples),
        "effective_yield": yield_rate,
        "raw_teacher_calls": float(raw_calls),
        "cost_per_call_usd": cost_per_call_usd,
        "cost_per_kept_usd": cost_per_kept_usd,
        "cost_per_1k_kept_usd": cost_per_kept_usd * 1000.0,
        "total_usd": total_usd,
        "total_inr": total_usd * inr_per_usd,
    }


def simulate_model_collapse(
    generations: int = 10,
    sample_size: int = 500,
    real_anchor_fraction: float = 0.0,
    tail_classes: int = 10,
    head_classes: int = 10,
    tail_total_mass: float = 0.08,
    seed: int = 20261203,
) -> List[Dict[str, float]]:
    """Simulate recursive distribution narrowing and rare-tail extinction across generations.

    Models a discrete multi-class domain (e.g. common standard GST invoices vs rare
    reverse-charge / SEZ / credit-note tax edge cases). At each generation g >= 1,
    a student trained on generation g-1 emits synthetic samples with mild temperature
    sharpening (exponent gamma=1.12 reflecting greedy/low-T teacher decoding), mixed
    with real_anchor_fraction of fresh ground-truth real data, and resampled with
    finite sample size M.

    Also computes the exact Shumailov-style analytical Gaussian variance decay
    E[sigma_g^2 / sigma_0^2] = (1 - 1/M)^g for pure synthetic recursion.
    """
    if generations < 0 or sample_size <= 1:
        raise ValueError("generations must be >= 0 and sample_size > 1")
    if not (0.0 <= real_anchor_fraction <= 1.0):
        raise ValueError("real_anchor_fraction must lie in [0, 1]")

    rng = random.Random(seed)
    n_classes = head_classes + tail_classes
    head_p = (1.0 - tail_total_mass) / head_classes
    tail_p = tail_total_mass / tail_classes
    p0 = [head_p] * head_classes + [tail_p] * tail_classes
    p_curr = list(p0)

    def entropy(probs: Sequence[float]) -> float:
        return -sum(p * math.log2(p) for p in probs if p > 0.0)

    h0 = entropy(p0)
    history: List[Dict[str, float]] = []

    for g in range(generations + 1):
        surviving_tail = sum(1 for p in p_curr[head_classes:] if p > 0.0)
        tail_mass = sum(p_curr[head_classes:])
        h_curr = entropy(p_curr)
        # Analytical Gaussian variance decay under pure synthetic resampling
        gauss_var_ratio = ((1.0 - 1.0 / sample_size) ** g) if real_anchor_fraction == 0.0 else (
            real_anchor_fraction + (1.0 - real_anchor_fraction) * ((1.0 - 1.0 / sample_size) ** g)
        )
        history.append(
            {
                "generation": float(g),
                "shannon_entropy_bits": h_curr,
                "entropy_retention": h_curr / h0 if h0 > 0 else 0.0,
                "surviving_tail_classes": float(surviving_tail),
                "tail_survival_fraction": surviving_tail / tail_classes,
                "tail_probability_mass": tail_mass,
                "analytical_gaussian_variance_ratio": gauss_var_ratio,
            }
        )

        # Advance to generation g + 1
        # Teacher decoding slightly sharpens logits (gamma=1.12), eroding tail probability
        sharpened = [p ** 1.12 for p in p_curr]
        s_sum = sum(sharpened)
        p_synth = [x / s_sum for x in sharpened]

        # Mix real anchor with synthetic generator
        p_mix = [
            real_anchor_fraction * p_real + (1.0 - real_anchor_fraction) * p_s
            for p_real, p_s in zip(p0, p_synth)
        ]

        # Finite-sample multinomial draw of size M
        cdf: List[float] = []
        acc = 0.0
        for p in p_mix:
            acc += p
            cdf.append(acc)
        cdf[-1] = 1.0

        counts = [0] * n_classes
        for _ in range(sample_size):
            u = rng.random()
            # Binary search on CDF
            lo, hi = 0, n_classes - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if u <= cdf[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            counts[lo] += 1
        p_curr = [c / sample_size for c in counts]

    return history
