"""Hard-negative mining with false-negative filtering and cross-encoder reranker
fine-tuning (Pointwise BCE, Pairwise RankNet, Pairwise MarginMSE, Listwise KL).

Covers both Saffron Ledger compliance retrieval and Aldermoor Health Data GmbH's
offline air-gapped clinical-term reranker.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from shlh.retft.contrastive import DomainCorpus, mrr_at_k, ndcg_at_k, recall_at_k


# ---------------------------------------------------------------------------
# Okapi BM25 lexical retriever (for lexical distractor mining)
# ---------------------------------------------------------------------------


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?")


def _tokenise(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def bm25_scores(
    queries: Sequence[str],
    passages: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute exact Okapi BM25 score matrix of shape (len(queries), len(passages))."""
    n_docs = len(passages)
    if n_docs == 0:
        return np.zeros((len(queries), 0), dtype=np.float64)

    doc_tokens = [_tokenise(p) for p in passages]
    doc_lens = np.array([len(t) for t in doc_tokens], dtype=np.float64)
    avgdl = float(np.mean(doc_lens)) if n_docs > 0 else 1.0
    doc_tfs = [Counter(t) for t in doc_tokens]

    df: Counter[str] = Counter()
    for tf in doc_tfs:
        for term in tf:
            df[term] += 1

    idf = {
        term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for term, freq in df.items()
    }

    scores = np.zeros((len(queries), n_docs), dtype=np.float64)
    for qi, q_text in enumerate(queries):
        q_terms = _tokenise(q_text)
        for di in range(n_docs):
            dl = doc_lens[di]
            tf_map = doc_tfs[di]
            s = 0.0
            for term in q_terms:
                f = tf_map.get(term, 0)
                if f == 0:
                    continue
                term_idf = idf.get(term, 0.0)
                denom = f + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-9)))
                s += term_idf * (f * (k1 + 1.0)) / denom
            scores[qi, di] = s
    return scores


# ---------------------------------------------------------------------------
# False-Negative-Filtered Hard Negative Miner
# ---------------------------------------------------------------------------


@dataclass
class MiningFilterResult:
    """Mined hard-negative ID matrix plus audit statistics on false-negative leakage."""

    hard_neg_ids: np.ndarray  # (N_train, K)
    false_negative_rate: float
    same_family_hard_rate: float
    candidates_inspected: int
    candidates_rejected_as_fn: int
    strategy: str


def mine_hard_negatives(
    corpus: DomainCorpus,
    k_negatives: int = 4,
    strategy: str = "filtered_hybrid",
    rel_margin_alpha: float = 0.85,
    abs_ceiling: float = 0.65,
    seed: int = 20261203,
) -> MiningFilterResult:
    """Mine K hard negatives per training query using one of four strategies:

    - 'random': uniform random passages excluding the labelled positive.
    - 'bm25_unfiltered': top BM25 lexical matches excluding only the labelled positive.
    - 'dense_unfiltered': top unadapted dense matches excluding only the labelled positive.
    - 'filtered_hybrid': hybrid BM25 + dense pool filtered by teacher cross-encoder margin
      (rejects candidate d^- if s_T(q, d^-) > alpha * s_T(q, d^+) OR s_T(q, d^-) > abs_ceiling).
    """
    valid = {"random", "bm25_unfiltered", "dense_unfiltered", "filtered_hybrid"}
    if strategy not in valid:
        raise ValueError(f"Unknown mining strategy {strategy!r}; expected one of {sorted(valid)}")
    if k_negatives <= 0:
        raise ValueError("k_negatives must be positive")

    rng = np.random.default_rng(seed)
    n_train = len(corpus.train_query_texts)
    n_docs = len(corpus.passage_texts)

    bm25_mat = bm25_scores(corpus.train_query_texts, corpus.passage_texts)
    dense_mat = corpus.train_query_emb @ corpus.passage_base_emb.T

    # Normalise each query row to [0, 1] for hybrid scoring
    def _row_norm(mat: np.ndarray) -> np.ndarray:
        lo = np.min(mat, axis=1, keepdims=True)
        hi = np.max(mat, axis=1, keepdims=True)
        return (mat - lo) / np.maximum(hi - lo, 1e-12)

    hybrid_mat = 0.5 * _row_norm(bm25_mat) + 0.5 * _row_norm(dense_mat)

    mined = np.zeros((n_train, k_negatives), dtype=np.int64)
    fn_count = 0
    hard_family_count = 0
    inspected = 0
    rejected = 0

    for qi in range(n_train):
        pos_id = corpus.train_pos_ids[qi]
        pos_clause = corpus.passage_clauses[pos_id]
        pos_fam = corpus.passage_families[pos_id]
        pos_teacher = corpus.train_teacher_scores[qi, pos_id]

        if strategy == "random":
            pool = [d for d in range(n_docs) if d != pos_id]
            chosen = list(rng.choice(pool, size=k_negatives, replace=False))
            inspected += k_negatives
        elif strategy == "bm25_unfiltered":
            order = np.argsort(-bm25_mat[qi], kind="mergesort")
            chosen = [int(d) for d in order if int(d) != pos_id][:k_negatives]
            inspected += len(chosen)
        elif strategy == "dense_unfiltered":
            order = np.argsort(-dense_mat[qi], kind="mergesort")
            chosen = [int(d) for d in order if int(d) != pos_id][:k_negatives]
            inspected += len(chosen)
        else:
            # Teacher-margin false-negative filtering (NV-Retriever / Perc-Pos rule)
            order = np.argsort(-hybrid_mat[qi], kind="mergesort")
            chosen = []
            threshold = min(rel_margin_alpha * pos_teacher, abs_ceiling)
            for d in order:
                di = int(d)
                if di == pos_id:
                    continue
                inspected += 1
                if corpus.train_teacher_scores[qi, di] > threshold:
                    rejected += 1
                    continue
                chosen.append(di)
                if len(chosen) == k_negatives:
                    break
            if len(chosen) < k_negatives:
                # Fallback fill from lowest teacher scores
                fallback = np.argsort(corpus.train_teacher_scores[qi], kind="mergesort")
                for d in fallback:
                    di = int(d)
                    if di != pos_id and di not in chosen:
                        chosen.append(di)
                        if len(chosen) == k_negatives:
                            break

        mined[qi] = chosen
        for di in chosen:
            if corpus.passage_clauses[di] == pos_clause:
                fn_count += 1
            elif corpus.passage_families[di] == pos_fam:
                hard_family_count += 1

    total_mined = float(n_train * k_negatives)
    return MiningFilterResult(
        hard_neg_ids=mined,
        false_negative_rate=fn_count / total_mined,
        same_family_hard_rate=hard_family_count / total_mined,
        candidates_inspected=inspected,
        candidates_rejected_as_fn=rejected,
        strategy=strategy,
    )


# ---------------------------------------------------------------------------
# Cross-Encoder Reranker Loss Functions (Exact Forward + Analytical Gradients)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def pointwise_bce_loss(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, np.ndarray]:
    """Pointwise binary cross-entropy loss and dL/d(logits)."""
    # Stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
    loss_vec = np.maximum(logits, 0.0) - logits * labels + np.log1p(np.exp(-np.abs(logits)))
    probs = _sigmoid(logits)
    grad = (probs - labels) / float(logits.size)
    return float(np.mean(loss_vec)), grad


def pairwise_ranknet_loss(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Pairwise RankNet loss: mean log(1 + exp(-(s+ - s-)))."""
    diff = pos_scores - neg_scores
    loss_vec = np.logaddexp(0.0, -diff)
    sig_neg = _sigmoid(-diff)
    n = float(diff.size)
    grad_pos = -sig_neg / n
    grad_neg = sig_neg / n
    return float(np.mean(loss_vec)), grad_pos, grad_neg


def pairwise_margin_mse_loss(
    student_pos: np.ndarray,
    student_neg: np.ndarray,
    teacher_pos: np.ndarray,
    teacher_neg: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Pairwise MarginMSE distillation loss (Hofstätter et al. 2020):
    mean(((s_S+ - s_S-) - (s_T+ - s_T-))^2).
    """
    student_margin = student_pos - student_neg
    teacher_margin = teacher_pos - teacher_neg
    err = student_margin - teacher_margin
    loss = float(np.mean(err * err))
    n = float(err.size)
    grad_pos = (2.0 * err) / n
    grad_neg = (-2.0 * err) / n
    return loss, grad_pos, grad_neg


def listwise_kl_loss(
    student_scores: np.ndarray,
    teacher_scores: np.ndarray,
    tau_student: float = 1.0,
    tau_teacher: float = 1.0,
) -> Tuple[float, np.ndarray]:
    """Listwise KL divergence D_KL(P_teacher || P_student) across candidate lists (B, M)."""
    if tau_student <= 0.0 or tau_teacher <= 0.0:
        raise ValueError("Temperatures must be positive")
    t_logits = teacher_scores / tau_teacher
    t_logits = t_logits - np.max(t_logits, axis=1, keepdims=True)
    p_t = np.exp(t_logits)
    p_t = p_t / np.sum(p_t, axis=1, keepdims=True)

    s_logits = student_scores / tau_student
    s_logits = s_logits - np.max(s_logits, axis=1, keepdims=True)
    log_z_s = np.log(np.sum(np.exp(s_logits), axis=1, keepdims=True))
    log_p_s = s_logits - log_z_s
    p_s = np.exp(log_p_s)

    log_p_t = np.log(np.maximum(p_t, 1e-12))
    kl_per_query = np.sum(p_t * (log_p_t - log_p_s), axis=1)
    loss = float(np.mean(kl_per_query))
    # d(KL)/d(student_scores) = (p_s - p_t) / (B * tau_student)
    B = float(student_scores.shape[0])
    grad_s = (p_s - p_t) / (B * tau_student)
    return loss, grad_s


# ---------------------------------------------------------------------------
# Aldermoor Health Data GmbH Offline Clinical-Term Reranker Dataset & Trainer
# ---------------------------------------------------------------------------


@dataclass
class ClinicalRerankDataset:
    """Synthetic offline German/English clinical-term reranking benchmark for Aldermoor.

    Each query retrieves a top-M bi-encoder candidate slate (M=12). Surface lexical
    overlap (feature 0) and bi-encoder cosine (feature 1) strongly favour negation
    traps ("Ausschluss Lungenembolie", "Z.n. Myokardinfarkt", "Kontraindikation"),
    whereas cross-attention interaction features (exact ICD-10-GM code match,
    active-vs-negated clinical assertion polarity, temporal acuity match, dosage/
    contraindication polarity, anatomical laterality match) separate true clinical
    evidence from dangerous traps.
    """

    feature_names: Tuple[str, ...]
    train_features: np.ndarray  # (N_train, M, F)
    train_labels: np.ndarray  # (N_train, M) binary {0, 1}
    train_teacher_logits: np.ndarray  # (N_train, M) graded teacher scores
    test_features: np.ndarray  # (N_test, M, F)
    test_biencoder_scores: np.ndarray  # (N_test, M)
    test_rel_sets: List[set[int]]
    test_graded_rels: List[Dict[int, float]]
    case_examples: List[Dict[str, str]]


def build_aldermoor_clinical_dataset(
    n_train: int = 160,
    n_test: int = 80,
    slate_size: int = 12,
    seed: int = 20261204,
) -> ClinicalRerankDataset:
    """Build deterministic Aldermoor offline clinical-term reranking benchmark."""
    rng = np.random.default_rng(seed)
    feature_names = (
        "lexical_overlap",
        "biencoder_cosine",
        "icd10_exact_match",
        "negation_conflict_flag",
        "historical_zn_flag",
        "acuity_match",
        "contraindication_conflict",
        "laterality_match",
        "section_header_match",
        "unit_dosage_consistency",
    )
    n_feat = len(feature_names)

    # True clinical relevance weights (teacher model distinguishes graded clinical evidence
    # from high-lexical negation/history/contraindication traps)
    true_w = np.array([0.20, 0.30, 2.35, -2.90, -2.25, 1.55, -2.65, 1.30, 0.95, 1.05], dtype=np.float64)

    def _gen_split(n_queries: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[set[int]], List[Dict[int, float]]]:
        feats = np.zeros((n_queries, slate_size, n_feat), dtype=np.float64)
        labels = np.zeros((n_queries, slate_size), dtype=np.float64)
        teacher = np.zeros((n_queries, slate_size), dtype=np.float64)
        bi_scores = np.zeros((n_queries, slate_size), dtype=np.float64)
        rel_sets: List[set[int]] = []
        graded_rels: List[Dict[int, float]] = []

        for qi in range(n_queries):
            # Slot assignment per query:
            # 1 definitive active-diagnosis + guideline match (grade 3, binary label 1)
            # 1 supporting active clinical note (grade 2, binary label 1)
            # 1 tangential differential mention (grade 1, binary label 1 in noisy binary sets!)
            # 3 high-lexical negation/history/contraindication traps (grade 0 — bi-encoder ranks top-3!)
            # 6 background distractors (grade 0)
            perm = rng.permutation(slate_size)
            primary_idx = int(perm[0])
            support_idx = int(perm[1])
            partial_idx = int(perm[2])
            trap_indices = set(int(x) for x in perm[3:6])

            rel_sets.append({primary_idx, support_idx})
            graded_rels.append({primary_idx: 3.0, support_idx: 2.0, partial_idx: 1.0})

            for ci in range(slate_size):
                if ci == primary_idx:
                    f = np.array(
                        [0.72, 0.75, 1.00, 0.00, 0.00, 0.95, 0.00, 0.95, 0.90, 0.95]
                    ) + rng.normal(0.0, 0.34, size=n_feat)
                    labels[qi, ci] = 1.0
                elif ci == support_idx:
                    f = np.array(
                        [0.65, 0.70, 0.65, 0.05, 0.10, 0.75, 0.00, 0.65, 0.65, 0.65]
                    ) + rng.normal(0.0, 0.36, size=n_feat)
                    labels[qi, ci] = 1.0
                elif ci == partial_idx:
                    # Borderline differential: weak ICD/acuity match; binary clicks often mark it 1
                    f = np.array(
                        [0.80, 0.79, 0.25, 0.15, 0.25, 0.35, 0.10, 0.30, 0.45, 0.30]
                    ) + rng.normal(0.0, 0.36, size=n_feat)
                    labels[qi, ci] = 1.0
                elif ci in trap_indices:
                    neg_flag = 1.0 if (ci + qi) % 3 == 0 else 0.0
                    zn_flag = 1.0 if (ci + qi) % 3 == 1 else 0.0
                    contra_flag = 1.0 if (ci + qi) % 3 == 2 else 0.0
                    f = np.array(
                        [0.92, 0.90, 0.45, neg_flag, zn_flag, 0.15, contra_flag, 0.25, 0.35, 0.20]
                    ) + rng.normal(0.0, 0.34, size=n_feat)
                    labels[qi, ci] = 0.0
                else:
                    f = np.array(
                        [0.45, 0.50, 0.05, 0.25, 0.25, 0.20, 0.15, 0.20, 0.20, 0.25]
                    ) + rng.normal(0.0, 0.36, size=n_feat)
                    labels[qi, ci] = 0.0

                feats[qi, ci] = f
                bi_scores[qi, ci] = float(f[1] + 0.18 * f[0])
                # Teacher cross-encoder logit encodes true graded clinical relevance
                interaction = 0.9 * f[2] * (1.0 - max(f[3], f[4]))
                grade_bonus = 1.6 if ci == primary_idx else (0.5 if ci == support_idx else (-0.4 if ci == partial_idx else -1.2))
                teacher[qi, ci] = float(f @ true_w + interaction + grade_bonus + rng.normal(0.0, 0.20))

        return feats, labels, teacher, bi_scores, rel_sets, graded_rels

    tr_f, tr_y, tr_t, _, _, _ = _gen_split(n_train)
    te_f, _, _, te_bi, te_rel, te_graded = _gen_split(n_test)

    case_examples = [
        {
            "query": "Akute Lungenembolie (ICD-10-GM I26.9) Antikoagulation",
            "biencoder_trap": "CT-Angiographie: Ausschluss einer zentralen Lungenembolie; keine Antikoagulation indiziert.",
            "true_positive": "Diagnose I26.9: Akute segmentale Lungenembolie rechts, Beginn therapeutischer Antikoagulation.",
        },
        {
            "query": "Akuter Myokardinfarkt (I21.0) Troponin-Verlauf",
            "biencoder_trap": "Anamnese: Z.n. Myokardinfarkt 2019, aktuell normwertiges Troponin T.",
            "true_positive": "Akuter Vorderwand-STEMI (I21.0), hs-Troponin T dynamisch steigend auf 840 ng/L.",
        },
        {
            "query": "Metformin Dosierung bei Niereninsuffizienz eGFR",
            "biencoder_trap": "Kontraindikation: Metformin bei eGFR < 30 mL/min sofort absetzen (Laktatazidose-Risiko).",
            "true_positive": "Dosisanpassung Metformin bei eGFR 30-44 mL/min: Tageshöchstdosis 1000 mg in zwei Gaben.",
        },
    ]

    return ClinicalRerankDataset(
        feature_names=feature_names,
        train_features=tr_f,
        train_labels=tr_y,
        train_teacher_logits=tr_t,
        test_features=te_f,
        test_biencoder_scores=te_bi,
        test_rel_sets=te_rel,
        test_graded_rels=te_graded,
        case_examples=case_examples,
    )


@dataclass
class RerankerEvalResult:
    objective: str
    recall_at_3: float
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    trap_top1_rate: float
    final_loss: float
    weights: List[float]


def _eval_reranker_scores(
    scores: np.ndarray,
    dataset: ClinicalRerankDataset,
) -> Tuple[float, float, float, float, float]:
    ranked = [list(np.argsort(-row, kind="mergesort")) for row in scores]
    r3 = recall_at_k(ranked, dataset.test_rel_sets, 3)
    r5 = recall_at_k(ranked, dataset.test_rel_sets, 5)
    mrr = mrr_at_k(ranked, dataset.test_rel_sets, 10)
    ndcg = ndcg_at_k(ranked, dataset.test_graded_rels, 10)
    # Trap-at-rank-1 rate: how often rank-1 candidate is a non-relevant item with high bi-encoder score
    trap_hits = 0
    for qi, r_list in enumerate(ranked):
        top1 = r_list[0]
        if top1 not in dataset.test_rel_sets[qi]:
            trap_hits += 1
    trap_rate = trap_hits / float(len(ranked))
    return r3, r5, mrr, ndcg, trap_rate


def evaluate_reranker_objectives(
    dataset: ClinicalRerankDataset,
    epochs: int = 80,
    lr: float = 0.08,
    l2_reg: float = 1e-3,
    seed: int = 20261204,
) -> Dict[str, RerankerEvalResult]:
    """Compare bi-encoder baseline vs cross-encoder trained with BCE, RankNet, MarginMSE, and Listwise KL."""
    results: Dict[str, RerankerEvalResult] = {}

    # 0. Bi-encoder-only baseline (no cross-encoder reranking)
    r3, r5, mrr, ndcg, trap = _eval_reranker_scores(dataset.test_biencoder_scores, dataset)
    results["biencoder_only"] = RerankerEvalResult(
        objective="biencoder_only",
        recall_at_3=r3,
        recall_at_5=r5,
        mrr_at_10=mrr,
        ndcg_at_10=ndcg,
        trap_top1_rate=trap,
        final_loss=0.0,
        weights=[],
    )

    n_train, slate_size, n_feat = dataset.train_features.shape

    for obj in ("pointwise_bce", "pairwise_ranknet", "pairwise_margin_mse", "listwise_kl"):
        rng = np.random.default_rng(seed)
        w = rng.normal(0.0, 0.01, size=n_feat)
        b = 0.0
        final_loss = 0.0

        for _ in range(epochs):
            scores = np.einsum("qmf,f->qm", dataset.train_features, w) + b
            if obj == "pointwise_bce":
                loss, dscores = pointwise_bce_loss(scores.reshape(-1), dataset.train_labels.reshape(-1))
                dscores = dscores.reshape(n_train, slate_size)
            elif obj == "pairwise_ranknet":
                pos_list, neg_list = [], []
                pos_coords, neg_coords = [], []
                for qi in range(n_train):
                    pos_idx = np.where(dataset.train_labels[qi] > 0.5)[0]
                    neg_idx = np.where(dataset.train_labels[qi] <= 0.5)[0]
                    for pi in pos_idx:
                        for ni in neg_idx:
                            pos_list.append(scores[qi, pi])
                            neg_list.append(scores[qi, ni])
                            pos_coords.append((qi, pi))
                            neg_coords.append((qi, ni))
                loss, g_pos, g_neg = pairwise_ranknet_loss(np.array(pos_list), np.array(neg_list))
                dscores = np.zeros_like(scores)
                for (qi, pi), gp in zip(pos_coords, g_pos):
                    dscores[qi, pi] += gp
                for (qi, ni), gn in zip(neg_coords, g_neg):
                    dscores[qi, ni] += gn
            elif obj == "pairwise_margin_mse":
                # Distil rich graded margins from teacher cross-encoder across all top/bottom pairs
                s_pos, s_neg, t_pos, t_neg = [], [], [], []
                pos_coords, neg_coords = [], []
                for qi in range(n_train):
                    pos_idx = np.where(dataset.train_labels[qi] > 0.5)[0]
                    neg_idx = np.where(dataset.train_labels[qi] <= 0.5)[0]
                    # Also include primary-vs-support ordering from teacher scores!
                    order_p = sorted(pos_idx, key=lambda idx: -dataset.train_teacher_logits[qi, idx])
                    if len(order_p) >= 2:
                        p0, p1 = order_p[0], order_p[1]
                        s_pos.append(scores[qi, p0])
                        s_neg.append(scores[qi, p1])
                        t_pos.append(dataset.train_teacher_logits[qi, p0])
                        t_neg.append(dataset.train_teacher_logits[qi, p1])
                        pos_coords.append((qi, p0))
                        neg_coords.append((qi, p1))
                    for pi in pos_idx:
                        for ni in neg_idx:
                            s_pos.append(scores[qi, pi])
                            s_neg.append(scores[qi, ni])
                            t_pos.append(dataset.train_teacher_logits[qi, pi])
                            t_neg.append(dataset.train_teacher_logits[qi, ni])
                            pos_coords.append((qi, pi))
                            neg_coords.append((qi, ni))
                loss, g_pos, g_neg = pairwise_margin_mse_loss(
                    np.array(s_pos), np.array(s_neg), np.array(t_pos), np.array(t_neg)
                )
                dscores = np.zeros_like(scores)
                for (qi, pi), gp in zip(pos_coords, g_pos):
                    dscores[qi, pi] += gp
                for (qi, ni), gn in zip(neg_coords, g_neg):
                    dscores[qi, ni] += gn
            else:  # listwise_kl
                loss, dscores = listwise_kl_loss(
                    scores, dataset.train_teacher_logits, tau_student=1.0, tau_teacher=1.0
                )

            final_loss = loss
            gw = np.einsum("qm,qmf->f", dscores, dataset.train_features) + l2_reg * w
            gb = float(np.sum(dscores)) if obj == "pointwise_bce" else 0.0
            w -= lr * gw
            b -= lr * gb

        test_scores = np.einsum("qmf,f->qm", dataset.test_features, w) + b
        r3, r5, mrr, ndcg, trap = _eval_reranker_scores(test_scores, dataset)
        results[obj] = RerankerEvalResult(
            objective=obj,
            recall_at_3=r3,
            recall_at_5=r5,
            mrr_at_10=mrr,
            ndcg_at_10=ndcg,
            trap_top1_rate=trap,
            final_loss=float(final_loss),
            weights=[float(x) for x in w],
        )

    return results
