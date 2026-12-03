"""Contrastive embedding specialisation: InfoNCE / Multiple Negatives Ranking (MNR),
Matryoshka Representation Learning (MRL), temperature calibration, and embedding
quantisation trade-offs on CPU NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Information Retrieval metrics
# ---------------------------------------------------------------------------


def recall_at_k(ranked_doc_ids: Sequence[Sequence[int]], relevant_sets: Sequence[set[int]], k: int) -> float:
    """Mean Recall@k across queries (fraction of relevant docs retrieved in top k)."""
    if k <= 0:
        raise ValueError("k must be positive")
    if len(ranked_doc_ids) != len(relevant_sets):
        raise ValueError("ranked_doc_ids and relevant_sets must have equal length")
    if not ranked_doc_ids:
        return 0.0
    hits = []
    for ranked, rel in zip(ranked_doc_ids, relevant_sets):
        if not rel:
            continue
        top_k = set(ranked[:k])
        hits.append(len(top_k & rel) / len(rel))
    return float(np.mean(hits)) if hits else 0.0


def mrr_at_k(ranked_doc_ids: Sequence[Sequence[int]], relevant_sets: Sequence[set[int]], k: int) -> float:
    """Mean Reciprocal Rank at cutoff k."""
    if k <= 0:
        raise ValueError("k must be positive")
    if len(ranked_doc_ids) != len(relevant_sets):
        raise ValueError("ranked_doc_ids and relevant_sets must have equal length")
    if not ranked_doc_ids:
        return 0.0
    rrs = []
    for ranked, rel in zip(ranked_doc_ids, relevant_sets):
        rr = 0.0
        for rank_idx, doc_id in enumerate(ranked[:k], start=1):
            if doc_id in rel:
                rr = 1.0 / rank_idx
                break
        rrs.append(rr)
    return float(np.mean(rrs))


def ndcg_at_k(
    ranked_doc_ids: Sequence[Sequence[int]],
    graded_rels: Sequence[Dict[int, float]],
    k: int,
) -> float:
    """Normalised Discounted Cumulative Gain at cutoff k with 2^rel - 1 gains."""
    if k <= 0:
        raise ValueError("k must be positive")
    if len(ranked_doc_ids) != len(graded_rels):
        raise ValueError("ranked_doc_ids and graded_rels must have equal length")
    if not ranked_doc_ids:
        return 0.0
    scores = []
    for ranked, rel_map in zip(ranked_doc_ids, graded_rels):
        dcg = 0.0
        for idx, doc_id in enumerate(ranked[:k], start=1):
            rel = rel_map.get(doc_id, 0.0)
            if rel > 0.0:
                dcg += (2.0**rel - 1.0) / np.log2(idx + 1.0)
        ideal_rels = sorted((r for r in rel_map.values() if r > 0.0), reverse=True)[:k]
        idcg = sum((2.0**r - 1.0) / np.log2(idx + 1.0) for idx, r in enumerate(ideal_rels, start=1))
        scores.append(dcg / idcg if idcg > 0.0 else 0.0)
    return float(np.mean(scores))


def l2_normalise(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation with numerical safety."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def l2_normalise_backward(raw: np.ndarray, grad_normed: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Exact vector-Jacobian product through row-wise L2 normalisation.

    For y = x / ||x||, dy/dx = (I - y y^T) / ||x||, so
    dL/dx = (g - (g . y) y) / ||x||.
    """
    norms = np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), eps)
    y = raw / norms
    dot = np.sum(grad_normed * y, axis=-1, keepdims=True)
    return (grad_normed - dot * y) / norms


# ---------------------------------------------------------------------------
# InfoNCE / Multiple Negatives Ranking (MNR) loss and exact gradients
# ---------------------------------------------------------------------------


def info_nce_loss_and_grads(
    q_emb: np.ndarray,
    d_pos_emb: np.ndarray,
    temperature: float = 0.05,
    d_neg_emb: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Compute exact InfoNCE / MNR loss and analytical gradients w.r.t. L2-normalised embeddings.

    Parameters
    ----------
    q_emb:
        (B, d) L2-normalised query embeddings.
    d_pos_emb:
        (B, d) L2-normalised positive passage embeddings aligned by index i.
    temperature:
        Scalar temperature tau > 0 dividing cosine similarities.
    d_neg_emb:
        Optional (B, K, d) L2-normalised explicit hard negatives per query i.

    Returns
    -------
    loss, grad_q, grad_d_pos, grad_d_neg
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if q_emb.ndim != 2 or d_pos_emb.ndim != 2 or q_emb.shape != d_pos_emb.shape:
        raise ValueError("q_emb and d_pos_emb must have identical 2D shape (B, d)")

    B, _ = q_emb.shape
    inv_tau = 1.0 / temperature

    # In-batch similarity logits: (B, B)
    logits_ib = (q_emb @ d_pos_emb.T) * inv_tau

    if d_neg_emb is not None:
        if d_neg_emb.ndim != 3 or d_neg_emb.shape[0] != B or d_neg_emb.shape[2] != q_emb.shape[1]:
            raise ValueError("d_neg_emb must have shape (B, K, d)")
        # Explicit hard negative logits: (B, K)
        logits_hn = np.einsum("bd,bkd->bk", q_emb, d_neg_emb) * inv_tau
        logits = np.concatenate([logits_ib, logits_hn], axis=1)
    else:
        logits = logits_ib

    # Numerically stable log-softmax
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)
    probs = exp_shifted / sum_exp
    log_probs = shifted - np.log(sum_exp)

    # Positive target for row i is column i
    pos_log_probs = log_probs[np.arange(B), np.arange(B)]
    loss = float(-np.mean(pos_log_probs))

    # dL / d(logits) = (probs - one_hot(i)) / B
    dlogits = probs.copy()
    dlogits[np.arange(B), np.arange(B)] -= 1.0
    dlogits /= float(B)

    dlogits_ib = dlogits[:, :B]
    grad_q = (dlogits_ib @ d_pos_emb) * inv_tau
    grad_d_pos = (dlogits_ib.T @ q_emb) * inv_tau

    grad_d_neg: Optional[np.ndarray] = None
    if d_neg_emb is not None:
        dlogits_hn = dlogits[:, B:]  # (B, K)
        grad_q = grad_q + np.einsum("bk,bkd->bd", dlogits_hn, d_neg_emb) * inv_tau
        grad_d_neg = np.einsum("bk,bd->bkd", dlogits_hn, q_emb) * inv_tau

    return loss, grad_q, grad_d_pos, grad_d_neg


def temperature_sensitivity_sweep(
    q_emb: np.ndarray,
    d_pos_emb: np.ndarray,
    d_neg_emb: Optional[np.ndarray],
    temperatures: Sequence[float] = (0.01, 0.02, 0.05, 0.07, 0.10, 0.20, 0.50),
) -> List[Dict[str, float]]:
    """Measure InfoNCE loss, mean gradient norm, and top-negative probability mass across tau."""
    rows: List[Dict[str, float]] = []
    B = q_emb.shape[0]
    for tau in temperatures:
        loss, gq, _, _ = info_nce_loss_and_grads(q_emb, d_pos_emb, temperature=tau, d_neg_emb=d_neg_emb)
        sim_ib = q_emb @ d_pos_emb.T
        if d_neg_emb is not None:
            sim_hn = np.einsum("bd,bkd->bk", q_emb, d_neg_emb)
            all_sim = np.concatenate([sim_ib, sim_hn], axis=1)
        else:
            all_sim = sim_ib
        logits = all_sim / tau
        logits = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        # Mask out positive diagonal to inspect concentration on hardest negative
        neg_probs = probs.copy()
        neg_probs[np.arange(B), np.arange(B)] = 0.0
        neg_mass = np.sum(neg_probs, axis=1)
        top1_neg_share = np.max(neg_probs, axis=1) / np.maximum(neg_mass, 1e-12)
        entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
        rows.append(
            {
                "tau": float(tau),
                "loss": float(loss),
                "mean_grad_norm": float(np.mean(np.linalg.norm(gq, axis=1))),
                "top1_neg_share": float(np.mean(top1_neg_share)),
                "mean_entropy": float(np.mean(entropy)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Synthetic Domain Compliance Corpus (Saffron Ledger: Indian Tax + EU GDPR)
# ---------------------------------------------------------------------------


@dataclass
class DomainCorpus:
    """Synthetic domain retrieval corpus for Saffron Ledger knowledge_assistant."""

    dim: int
    passage_texts: List[str]
    passage_clauses: List[str]
    passage_families: List[str]
    passage_base_emb: np.ndarray  # (N_docs, d) unadapted off-the-shelf embeddings
    train_query_texts: List[str]
    train_query_emb: np.ndarray  # (N_train, d)
    train_pos_ids: List[int]
    train_true_rel_sets: List[set[int]]
    test_query_texts: List[str]
    test_query_emb: np.ndarray  # (N_test, d)
    test_rel_sets: List[set[int]]
    test_graded_rels: List[Dict[int, float]]
    # Teacher cross-encoder relevance matrix (N_train, N_docs) in [0, 1] for FN filtering
    train_teacher_scores: np.ndarray
    # Hidden semantic subspace basis used to generate ground-truth domain distinctions
    clause_prototypes: np.ndarray


_SAFFRON_CLAUSE_SPECS: List[Tuple[str, str, List[str], List[str]]] = [
    (
        "GSTIN_VALIDATION",
        "GST_ID",
        ["GSTIN", "15-digit", "PAN", "state-code", "Rule-8", "check-digit", "registration"],
        [
            "GSTIN format check 15-digit alphanumeric state-code PAN structure validation",
            "Verify supplier GSTIN check-digit and state-code prefix under Rule-8",
        ],
    ),
    (
        "GSTIN_CANCELLATION",
        "GST_ID",
        ["GSTIN", "cancellation", "Section-29", "REG-16", "revocation", "suo-motu", "suspension"],
        [
            "GSTIN cancellation procedure under Section-29 and Form REG-16 revocation timeline",
            "Supplier GSTIN suspended suo-motu effect on invoice registration validity",
        ],
    ),
    (
        "GSTIN_COMPOSITION",
        "GST_ID",
        ["GSTIN", "composition", "Section-10", "CMP-08", "turnover-150L", "bill-of-supply", "no-ITC"],
        [
            "GSTIN composition levy under Section-10 CMP-08 quarterly statement and no-ITC rule",
            "Eligibility turnover-150L for composition dealer issuing bill-of-supply",
        ],
    ),
    (
        "GSTR_2B_ITC",
        "GST_RETURN",
        ["GSTR-2B", "ITC", "auto-drafted", "Rule-36-4", "14th", "reconciliation", "supplier-filing"],
        [
            "GSTR-2B auto-drafted input tax credit reconciliation deadline 14th under Rule-36-4",
            "ITC restriction when supplier invoice missing from GSTR-2B statement",
        ],
    ),
    (
        "GSTR_3B_FILING",
        "GST_RETURN",
        ["GSTR-3B", "monthly-summary", "Section-39", "20th", "late-fee", "cash-ledger", "offset"],
        [
            "GSTR-3B monthly-summary return filing 20th due date and electronic cash-ledger offset",
            "Interest under Section-50 for delayed GSTR-3B tax payment",
        ],
    ),
    (
        "GSTR_1_OUTWARD",
        "GST_RETURN",
        ["GSTR-1", "outward-supplies", "11th", "B2B-invoice", "IFF", "credit-note", "HSN-summary"],
        [
            "GSTR-1 outward-supplies B2B-invoice reporting deadline 11th and HSN-summary",
            "Reporting credit-note adjustments in GSTR-1 and QRMP IFF upload",
        ],
    ),
    (
        "GSTR_9_ANNUAL",
        "GST_RETURN",
        ["GSTR-9", "annual-return", "GSTR-9C", "reconciliation-statement", "31-December", "5-crore", "turnover"],
        [
            "GSTR-9 annual-return and GSTR-9C self-certified reconciliation-statement above 5-crore",
            "Due date 31-December for GSTR-9 turnover reconciliation with audited books",
        ],
    ),
    (
        "SEC_143_1_INTIMATION",
        "IT_ASSESSMENT",
        ["Section-143-1", "CPC", "intimation", "arithmetical-error", "Form-26AS", "AIS-mismatch", "prima-facie"],
        [
            "Section-143-1 CPC Bengaluru automated intimation mismatch with Form-26AS and AIS-mismatch",
            "Prima-facie adjustment under Section-143-1 30-day response window",
        ],
    ),
    (
        "SEC_143_3_SCRUTINY",
        "IT_ASSESSMENT",
        ["Section-143-3", "scrutiny", "faceless", "Section-143-2", "assessment-order", "hearing", "NFAC"],
        [
            "Section-143-3 faceless scrutiny assessment-order notice under Section-143-2",
            "NFAC show-cause hearing and draft order procedure in Section-143-3 scrutiny",
        ],
    ),
    (
        "SEC_148_REASSESSMENT",
        "IT_ASSESSMENT",
        ["Section-148", "Section-148A", "escaped-income", "reassessment", "sanction", "three-years", "50-lakh"],
        [
            "Section-148A inquiry notice prior to Section-148 reassessment of escaped-income",
            "Limitation period three-years vs 50-lakh asset threshold for Section-148 sanction",
        ],
    ),
    (
        "SEC_154_RECTIFICATION",
        "IT_ASSESSMENT",
        ["Section-154", "rectification", "mistake-apparent", "four-years", "TDS-credit", "demand-reduction"],
        [
            "Section-154 rectification application for mistake-apparent on record and missing TDS-credit",
            "Four-years time limit for filing Section-154 demand-reduction request",
        ],
    ),
    (
        "TDS_194J_PROF",
        "TDS_DEDUCTION",
        ["TDS-194J", "professional-fees", "technical-services", "10-percent", "2-percent", "30000", "SAC-9983"],
        [
            "TDS-194J rate 10-percent professional-fees vs 2-percent technical-services threshold 30000",
            "Applicability of TDS-194J on audit consultancy and SAC-9983 invoices",
        ],
    ),
    (
        "TDS_194C_CONTRACT",
        "TDS_DEDUCTION",
        ["TDS-194C", "contractor", "works-contract", "1-percent", "2-percent", "single-30000", "aggregate-100000"],
        [
            "TDS-194C rate 1-percent individual HUF vs 2-percent company works-contract aggregate-100000",
            "Distinction between TDS-194C contractor payment and professional service",
        ],
    ),
    (
        "TDS_194I_RENT",
        "TDS_DEDUCTION",
        ["TDS-194I", "rent", "plant-machinery", "2-percent", "land-building", "10-percent", "240000"],
        [
            "TDS-194I deduction on office lease rent 10-percent land-building vs 2-percent plant-machinery",
            "Annual threshold 240000 for TDS-194I co-owned property rent deduction",
        ],
    ),
    (
        "TDS_206AB_NONFILER",
        "TDS_DEDUCTION",
        ["Section-206AB", "specified-person", "higher-rate", "twice-rate", "5-percent", "ITR-nonfiler"],
        [
            "Section-206AB higher-rate TDS for ITR-nonfiler specified-person twice-rate or 5-percent",
            "Compliance check portal verification for Section-206AB applicability",
        ],
    ),
    (
        "TDS_195_NONRESIDENT",
        "TDS_DEDUCTION",
        ["Section-195", "non-resident", "Form-15CA", "Form-15CB", "DTAA", "TRC", "remittance"],
        [
            "Section-195 withholding tax on foreign remittance with Form-15CA Form-15CB and DTAA TRC",
            "CA certificate requirement in Form-15CB for non-resident service payments under Section-195",
        ],
    ),
    (
        "IGST_EXPORT_LUT",
        "GST_CROSSBORDER",
        ["IGST", "zero-rated", "Section-16", "LUT", "RFD-11", "export-services", "foreign-exchange"],
        [
            "IGST zero-rated export-services without tax payment under LUT Form RFD-11",
            "Section-16 IGST Act refund eligibility on export invoices in convertible foreign-exchange",
        ],
    ),
    (
        "RCM_IMPORT_SERVICES",
        "GST_CROSSBORDER",
        ["RCM", "reverse-charge", "Section-5-3", "import-services", "IGST", "self-invoice", "cash-ledger"],
        [
            "Reverse-charge mechanism RCM IGST liability on import-services under Section-5-3",
            "Self-invoice and ITC claim timing after paying RCM tax through cash-ledger",
        ],
    ),
    (
        "PLACE_OF_SUPPLY_S13",
        "GST_CROSSBORDER",
        ["Section-13", "place-of-supply", "intermediary", "recipient-location", "IGST-Act", "cross-border"],
        [
            "Section-13 IGST-Act place-of-supply rules for cross-border intermediary and advisory services",
            "Determining recipient-location when client operates EU branch and Indian subsidiary",
        ],
    ),
    (
        "GDPR_ART_28_DPA",
        "EU_PRIVACY",
        ["GDPR-Art-28", "processor", "controller", "DPA", "sub-processor", "documented-instructions", "audit"],
        [
            "GDPR-Art-28 data processing agreement mandatory clauses and sub-processor approval",
            "Controller audit rights and deletion on termination under GDPR-Art-28",
        ],
    ),
    (
        "GDPR_ART_44_SCC",
        "EU_PRIVACY",
        ["GDPR-Art-44", "Art-46", "SCC", "Module-2", "TIA", "third-country", "transfer"],
        [
            "GDPR-Art-44 and Art-46 cross-border transfer to India using SCC Module-2 and TIA",
            "Transfer impact assessment supplementary measures for EU client accounting files",
        ],
    ),
    (
        "GDPR_ART_33_BREACH",
        "EU_PRIVACY",
        ["GDPR-Art-33", "72-hours", "supervisory-authority", "data-breach", "Art-34", "notification"],
        [
            "GDPR-Art-33 personal data-breach notification within 72-hours to supervisory-authority",
            "High-risk breach communication to data subjects under GDPR-Art-34",
        ],
    ),
    (
        "GDPR_ART_17_ERASURE",
        "EU_PRIVACY",
        ["GDPR-Art-17", "erasure", "right-to-be-forgotten", "statutory-retention", "backup-purge", "Art-17-3"],
        [
            "GDPR-Art-17 right of erasure conflict with Indian statutory-retention obligations under Art-17-3",
            "Handling client backup-purge requests under GDPR-Art-17",
        ],
    ),
    (
        "DPDP_SEC_8_FIDUCIARY",
        "IN_PRIVACY",
        ["DPDP-Act", "Section-8", "Data-Fiduciary", "security-safeguards", "erasure", "consent", "DPBI"],
        [
            "India DPDP-Act Section-8 Data-Fiduciary obligations reasonable security-safeguards erasure",
            "Breach reporting to Data Protection Board DPBI under DPDP-Act Section-8",
        ],
    ),
]


def build_saffron_compliance_corpus(
    dim: int = 768,
    passages_per_clause: int = 4,
    train_queries_per_clause: int = 10,
    test_queries_per_clause: int = 6,
    seed: int = 20261203,
) -> DomainCorpus:
    """Build a deterministic synthetic Saffron Ledger compliance retrieval benchmark.

    24 statutory clauses x `passages_per_clause` (4) = 96 core passages plus
    96 cross-clause / archived / commentary distractor passages = 192 passages.

    Design of the off-the-shelf embedding geometry (synthetic):
    - A general-purpose multilingual bi-encoder allocates most of its variance to
      broad topic families (GST_ID, GST_RETURN, IT_ASSESSMENT, TDS_DEDUCTION,
      GST_CROSSBORDER, EU_PRIVACY, IN_PRIVACY) in the leading coordinates [0:128],
      nuisance phrasing style in [128:256], and places fine-grained statutory
      clause distinctions (e.g., TDS-194J vs TDS-194C, Section-143-1 vs 143-3,
      GSTR-2B vs GSTR-3B, GDPR-Art-28 vs Art-44) in weakly weighted tail
      coordinates [256:768].
    - Consequently, off-the-shelf dense retrieval suffers sibling-clause confusion
      at 768d and collapses sharply when naively truncated to 64d or 128d.
    - Full-768-only InfoNCE separates clauses in the tail dims [256:768] (high
      768d recall, poor 64d/128d recall), whereas Matryoshka (MRL) rotates the
      statutory clause subspace into the leading coordinates [0:64]..[0:768].
    """
    if dim < 128:
        raise ValueError("dim must be at least 128 to partition family, style, and clause subspaces")

    rng = np.random.default_rng(seed)
    n_clauses = len(_SAFFRON_CLAUSE_SPECS)
    families = sorted({spec[1] for spec in _SAFFRON_CLAUSE_SPECS})
    fam_to_idx = {f: i for i, f in enumerate(families)}

    fam_end = dim // 6  # 128 when dim == 768
    style_end = dim // 3  # 256 when dim == 768
    style_len = style_end - fam_end
    tail_len = dim - style_end

    # Broad family prototypes live strongly in leading dims [0:fam_end]
    family_vecs = np.zeros((len(families), dim), dtype=np.float64)
    for fi in range(len(families)):
        raw = rng.normal(0.0, 1.0, size=fam_end)
        raw /= np.linalg.norm(raw)
        family_vecs[fi, :fam_end] = raw

    # Clause-specific statutory signal lives in weak tail dimensions [style_end:dim]
    clause_vecs = np.zeros((n_clauses, dim), dtype=np.float64)
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(tail_len, n_clauses)))
    for ci in range(n_clauses):
        clause_vecs[ci, style_end:] = q_mat[:, ci]

    # Nuisance phrasing style subspace in dims [fam_end:style_end]
    n_styles = 6
    style_vecs = np.zeros((n_styles, dim), dtype=np.float64)
    for si in range(n_styles):
        s_raw = rng.normal(0.0, 1.0, size=style_len)
        s_raw /= np.linalg.norm(s_raw)
        style_vecs[si, fam_end:style_end] = s_raw

    passage_texts: List[str] = []
    passage_clauses: List[str] = []
    passage_families: List[str] = []
    passage_embs: List[np.ndarray] = []
    clause_to_doc_ids: Dict[int, List[int]] = {ci: [] for ci in range(n_clauses)}

    roles = ["statute-text", "rate-schedule", "procedural-circular", "exception-note"]
    for ci, (clause_id, fam, kws, _) in enumerate(_SAFFRON_CLAUSE_SPECS):
        fi = fam_to_idx[fam]
        # Find sibling clauses in the same family for realistic cross-references
        same_fam_indices = [j for j, sp in enumerate(_SAFFRON_CLAUSE_SPECS) if sp[1] == fam and j != ci]
        for pi in range(passages_per_clause):
            doc_id = len(passage_texts)
            clause_to_doc_ids[ci].append(doc_id)
            style_idx = (ci + pi) % n_styles
            role = roles[pi % len(roles)]
            sib_ci = same_fam_indices[pi % len(same_fam_indices)] if same_fam_indices else ci
            sib_kw = _SAFFRON_CLAUSE_SPECS[sib_ci][2][0]
            kw_sample = " ".join(kws[:4] + [kws[(pi + 2) % len(kws)], kws[(pi + 4) % len(kws)]])
            text = (
                f"[{clause_id}#{role}] Saffron compliance handbook: {kw_sample}. "
                f"Compare with {sib_kw} in {fam}; revision 2026.{pi + 1}."
            )
            passage_texts.append(text)
            passage_clauses.append(clause_id)
            passage_families.append(fam)

            # Unadapted off-the-shelf embedding:
            # strong family weight (1.05), strong style weight (0.58), weak tail clause weight (0.42)
            # plus isotropic background noise across all 768 dims
            vec = (
                1.05 * family_vecs[fi]
                + 0.58 * style_vecs[style_idx]
                + 0.42 * clause_vecs[ci]
                + rng.normal(0.0, 0.048, size=dim)
            )
            passage_embs.append(vec)

    # Add 96 hard non-relevant distractor passages (archived / superseded / commentary)
    # that share family vocabulary and keyword mentions but do NOT answer current statutory queries
    for di in range(n_clauses * 4):
        ci = di % n_clauses
        clause_id, fam, kws, _ = _SAFFRON_CLAUSE_SPECS[ci]
        fi = fam_to_idx[fam]
        style_idx = (ci + di + 1) % n_styles
        same_fam_indices = [j for j, sp in enumerate(_SAFFRON_CLAUSE_SPECS) if sp[1] == fam and j != ci]
        sib_ci = same_fam_indices[di % len(same_fam_indices)] if same_fam_indices else ci
        sib_clause_id, _, sib_kws, _ = _SAFFRON_CLAUSE_SPECS[sib_ci]
        text = (
            f"[ARCHIVE_{fam}_{di}] Superseded commentary mentioning {kws[0]} and {sib_kws[0]} "
            f"for {fam} client onboarding checklist (pre-2023 historical note)."
        )
        passage_texts.append(text)
        passage_clauses.append(f"ARCHIVE_{sib_clause_id}")
        passage_families.append(fam)

        # Distractor mixes family vector + style vector + sibling clause trace
        vec = (
            1.10 * family_vecs[fi]
            + 0.58 * style_vecs[style_idx]
            + 0.22 * clause_vecs[sib_ci]
            - 0.10 * clause_vecs[ci]
            + rng.normal(0.0, 0.048, size=dim)
        )
        passage_embs.append(vec)

    passage_base_emb = l2_normalise(np.vstack(passage_embs))

    def _make_queries(
        n_per_clause: int, split_tag: str
    ) -> Tuple[List[str], np.ndarray, List[int], List[set[int]], List[Dict[int, float]]]:
        q_texts: List[str] = []
        q_embs: List[np.ndarray] = []
        q_pos: List[int] = []
        q_rel_sets: List[set[int]] = []
        q_graded: List[Dict[int, float]] = []
        # Operational paraphrases that omit exact statutory code tokens (where BM25 struggles)
        paraphrase_map = {
            "GSTIN_VALIDATION": "Verify vendor registration number checksum and state prefix on new supplier onboarding",
            "GSTIN_CANCELLATION": "Vendor tax ID revoked by authorities mid-quarter impact on booked invoices",
            "GSTIN_COMPOSITION": "Small turnover dealer quarterly flat-rate scheme without claiming credit",
            "GSTR_2B_ITC": "Monthly auto-populated supplier credit statement cutoff date before claiming credit",
            "GSTR_3B_FILING": "Monthly self-assessed tax liability summary due twentieth and cash ledger offset",
            "GSTR_1_OUTWARD": "Outward customer invoice upload schedule eleventh of month and credit adjustments",
            "GSTR_9_ANNUAL": "Yearly tax return and self-certified turnover reconciliation above five crore",
            "SEC_143_1_INTIMATION": "Automated Bengaluru processing centre adjustment notice for credit mismatch",
            "SEC_143_3_SCRUTINY": "Faceless detailed audit assessment show-cause hearing and final order",
            "SEC_148_REASSESSMENT": "Reopening prior financial year filing for escaped income inquiry notice",
            "SEC_154_RECTIFICATION": "Correcting obvious clerical tax credit error on earlier assessment order",
            "TDS_194J_PROF": "Withholding tax rate when paying external chartered accountants or IT consultants",
            "TDS_194C_CONTRACT": "Deduction rate on housekeeping or maintenance vendor agreements over annual cap",
            "TDS_194I_RENT": "Withholding obligation on Bengaluru office lease payments above annual threshold",
            "TDS_206AB_NONFILER": "Penal double withholding rate for vendors who skipped prior income tax filings",
            "TDS_195_NONRESIDENT": "Withholding compliance and chartered accountant certificate for overseas wire remittance",
            "IGST_EXPORT_LUT": "Zero-rated overseas advisory billing without paying upfront tax via undertaking",
            "RCM_IMPORT_SERVICES": "Self-assessed tax liability in cash when purchasing overseas cloud software",
            "PLACE_OF_SUPPLY_S13": "Determining taxable jurisdiction for cross-border advisory billed to European office",
            "GDPR_ART_28_DPA": "Mandatory vendor data-processing contract terms and sub-processor sign-off rules",
            "GDPR_ART_44_SCC": "Legal safeguards and transfer assessment to process European client books in Pune",
            "GDPR_ART_33_BREACH": "Mandatory seventy-two hour regulator reporting timeline after personal data exposure",
            "GDPR_ART_17_ERASURE": "Balancing client deletion demand against mandatory Indian statutory archive retention",
            "DPDP_SEC_8_FIDUCIARY": "Indian data fiduciary safeguard duties and breach notice to protection board",
        }
        for ci, (clause_id, fam, kws, templates) in enumerate(_SAFFRON_CLAUSE_SPECS):
            fi = fam_to_idx[fam]
            doc_ids = clause_to_doc_ids[ci]
            for qi in range(n_per_clause):
                # Operational query uses a different phrasing style than the primary passage
                q_style = (ci + qi + 3) % n_styles
                if split_tag == "test" and qi % 2 == 1:
                    q_texts.append(f"({split_tag}-{ci}-{qi}) {paraphrase_map[clause_id]}")
                else:
                    tmpl = templates[qi % len(templates)]
                    q_texts.append(f"({split_tag}-{ci}-{qi}) {tmpl} ({kws[qi % len(kws)]})")
                vec = (
                    1.00 * family_vecs[fi]
                    + 0.54 * style_vecs[q_style]
                    + 0.46 * clause_vecs[ci]
                    + rng.normal(0.0, 0.048, size=dim)
                )
                q_embs.append(vec)
                primary_doc = doc_ids[qi % len(doc_ids)]
                q_pos.append(primary_doc)
                # All passages belonging to the target statutory clause are genuinely relevant
                q_rel_sets.append(set(doc_ids))
                graded = {d: (2.0 if d == primary_doc else 1.0) for d in doc_ids}
                q_graded.append(graded)
        return q_texts, l2_normalise(np.vstack(q_embs)), q_pos, q_rel_sets, q_graded

    tr_texts, tr_emb, tr_pos, tr_rel, _ = _make_queries(train_queries_per_clause, "train")
    te_texts, te_emb, _, te_rel, te_graded = _make_queries(test_queries_per_clause, "test")

    # Simulated strong cross-encoder teacher scores for training queries vs all corpus docs
    n_train = len(tr_texts)
    n_docs = len(passage_texts)
    teacher = np.zeros((n_train, n_docs), dtype=np.float64)
    for qi in range(n_train):
        q_clause = passage_clauses[tr_pos[qi]]
        q_fam = passage_families[tr_pos[qi]]
        for di in range(n_docs):
            if di == tr_pos[qi]:
                teacher[qi, di] = float(np.clip(0.93 + rng.normal(0.0, 0.02), 0.86, 0.98))
            elif passage_clauses[di] == q_clause:
                # Same statutory clause -> latent false negative if mined as negative!
                teacher[qi, di] = float(np.clip(0.85 + rng.normal(0.0, 0.025), 0.78, 0.92))
            elif passage_families[di] == q_fam:
                # Same family, different statutory clause or archived note -> ideal hard negative!
                teacher[qi, di] = float(np.clip(0.35 + rng.normal(0.0, 0.05), 0.18, 0.50))
            else:
                teacher[qi, di] = float(np.clip(0.06 + rng.normal(0.0, 0.02), 0.01, 0.15))

    return DomainCorpus(
        dim=dim,
        passage_texts=passage_texts,
        passage_clauses=passage_clauses,
        passage_families=passage_families,
        passage_base_emb=passage_base_emb,
        train_query_texts=tr_texts,
        train_query_emb=tr_emb,
        train_pos_ids=tr_pos,
        train_true_rel_sets=tr_rel,
        test_query_texts=te_texts,
        test_query_emb=te_emb,
        test_rel_sets=te_rel,
        test_graded_rels=te_graded,
        train_teacher_scores=teacher,
        clause_prototypes=clause_vecs,
    )


# ---------------------------------------------------------------------------
# LoRA Residual Projection Encoder + Matryoshka (MRL) Trainer
# ---------------------------------------------------------------------------


@dataclass
class LoRAProjectionEncoder:
    """Low-rank residual embedding adapter: h(x) = x + (x @ A) @ B^T.

    Models fine-tuning an off-the-shelf bi-encoder with a parameter-efficient
    LoRA projection layer so that full-dimension and Matryoshka prefixes align
    statutory domain features into the leading coordinates.
    """

    dim: int
    rank: int
    A: np.ndarray  # (dim, rank)
    B: np.ndarray  # (dim, rank)

    @classmethod
    def create(cls, dim: int, rank: int = 32, seed: int = 42, init_scale: float = 0.02) -> "LoRAProjectionEncoder":
        rng = np.random.default_rng(seed)
        A = rng.normal(0.0, init_scale, size=(dim, rank))
        B = np.zeros((dim, rank), dtype=np.float64)
        return cls(dim=dim, rank=rank, A=A, B=B)

    def raw_forward(self, x: np.ndarray) -> np.ndarray:
        """Compute unnormalised adapted vectors h(x) = x + (x A) B^T."""
        return x + (x @ self.A) @ self.B.T

    def encode(self, x: np.ndarray, prefix_dim: Optional[int] = None) -> np.ndarray:
        """Encode inputs and L2-normalise at full or truncated Matryoshka prefix dimension."""
        h = self.raw_forward(x)
        if prefix_dim is not None:
            if prefix_dim <= 0 or prefix_dim > self.dim:
                raise ValueError(f"prefix_dim {prefix_dim} out of range [1, {self.dim}]")
            h = h[:, :prefix_dim]
        return l2_normalise(h)

    def param_count(self) -> int:
        return int(self.A.size + self.B.size)


@dataclass
class MRLTrainingConfig:
    """Hyperparameters for CPU InfoNCE/MNR + Matryoshka training."""

    prefixes: Tuple[int, ...] = (64, 128, 256, 512, 768)
    prefix_weights: Optional[Tuple[float, ...]] = None
    rank: int = 32
    temperature: float = 0.07
    learning_rate: float = 0.045
    weight_decay: float = 1e-4
    epochs: int = 35
    batch_size: int = 24
    deduplicate_inbatch: bool = True
    seed: int = 20261203


@dataclass
class MRLTrainingResult:
    encoder: LoRAProjectionEncoder
    loss_history: List[float]
    metrics_by_prefix: Dict[int, Dict[str, float]]
    config: MRLTrainingConfig


def evaluate_retrieval(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    rel_sets: Sequence[set[int]],
    graded_rels: Sequence[Dict[int, float]],
) -> Dict[str, float]:
    """Compute exact cosine-similarity retrieval metrics (Recall@5, Recall@10, MRR@10, nDCG@10)."""
    sims = q_emb @ d_emb.T
    # Descending sort per query (stable tie-breaking by doc index)
    ranked = [list(np.argsort(-row, kind="mergesort")) for row in sims]
    return {
        "recall_at_5": recall_at_k(ranked, rel_sets, 5),
        "recall_at_10": recall_at_k(ranked, rel_sets, 10),
        "mrr_at_10": mrr_at_k(ranked, rel_sets, 10),
        "ndcg_at_10": ndcg_at_k(ranked, graded_rels, 10),
    }


def train_contrastive_mrl(
    corpus: DomainCorpus,
    config: MRLTrainingConfig,
    hard_neg_ids: Optional[np.ndarray] = None,
    eval_prefixes: Sequence[int] = (64, 128, 256, 512, 768),
) -> MRLTrainingResult:
    """Train a LoRAProjectionEncoder with exact InfoNCE/MNR summed across Matryoshka prefixes.

    Uses Adam optimisation over mini-batches with optional explicit hard negatives
    (shape (N_train, K) of passage indices).
    """
    prefixes = tuple(config.prefixes)
    if config.prefix_weights is None:
        weights = tuple(1.0 / len(prefixes) for _ in prefixes)
    else:
        if len(config.prefix_weights) != len(prefixes):
            raise ValueError("prefix_weights length must match prefixes length")
        w_sum = sum(config.prefix_weights)
        weights = tuple(w / w_sum for w in config.prefix_weights)

    enc = LoRAProjectionEncoder.create(dim=corpus.dim, rank=config.rank, seed=config.seed)
    rng = np.random.default_rng(config.seed)

    # Adam state
    mA = np.zeros_like(enc.A)
    vA = np.zeros_like(enc.A)
    mB = np.zeros_like(enc.B)
    vB = np.zeros_like(enc.B)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    n_train = corpus.train_query_emb.shape[0]
    pos_ids = np.asarray(corpus.train_pos_ids, dtype=np.int64)
    train_clauses = [corpus.passage_clauses[int(pid)] for pid in pos_ids]
    loss_history: List[float] = []

    def _build_epoch_batches() -> List[np.ndarray]:
        if not config.deduplicate_inbatch:
            perm = rng.permutation(n_train)
            return [perm[s : s + config.batch_size] for s in range(0, n_train, config.batch_size)]
        # Clause-deduplicated batching (Sentence-Transformers NoDuplicatesBatchSampler):
        # ensures at most one query per statutory clause inside any mini-batch,
        # preventing accidental in-batch false-negative collisions.
        by_clause: Dict[str, List[int]] = {}
        for idx_q, cl in enumerate(train_clauses):
            by_clause.setdefault(cl, []).append(idx_q)
        for q_list in by_clause.values():
            rng.shuffle(q_list)
        clauses = list(by_clause.keys())
        batches: List[np.ndarray] = []
        while True:
            rng.shuffle(clauses)
            cur: List[int] = []
            for cl in clauses:
                if by_clause[cl]:
                    cur.append(by_clause[cl].pop())
                    if len(cur) == config.batch_size:
                        batches.append(np.array(cur, dtype=np.int64))
                        cur = []
            if len(cur) >= 2:
                batches.append(np.array(cur, dtype=np.int64))
            if not any(by_clause.values()):
                break
        return batches

    for _ in range(config.epochs):
        epoch_losses: List[float] = []
        for idx in _build_epoch_batches():
            if len(idx) < 2:
                continue
            q_in = corpus.train_query_emb[idx]  # (B, d)
            p_in = corpus.passage_base_emb[pos_ids[idx]]  # (B, d)

            q_raw = enc.raw_forward(q_in)
            p_raw = enc.raw_forward(p_in)

            if hard_neg_ids is not None:
                neg_idx = hard_neg_ids[idx]  # (B, K)
                n_in = corpus.passage_base_emb[neg_idx]  # (B, K, d)
                B_cur, K_cur, d_cur = n_in.shape
                n_flat = n_in.reshape(B_cur * K_cur, d_cur)
                n_raw = enc.raw_forward(n_flat).reshape(B_cur, K_cur, d_cur)
            else:
                n_in = None
                n_raw = None

            grad_q_raw = np.zeros_like(q_raw)
            grad_p_raw = np.zeros_like(p_raw)
            grad_n_raw = np.zeros_like(n_raw) if n_raw is not None else None
            total_loss = 0.0

            for m_dim, w_m in zip(prefixes, weights):
                q_m_raw = q_raw[:, :m_dim]
                p_m_raw = p_raw[:, :m_dim]
                q_m = l2_normalise(q_m_raw)
                p_m = l2_normalise(p_m_raw)

                if n_raw is not None:
                    n_m_raw = n_raw[:, :, :m_dim]
                    n_m = l2_normalise(n_m_raw)
                else:
                    n_m_raw = None
                    n_m = None

                loss_m, gq_m, gp_m, gn_m = info_nce_loss_and_grads(
                    q_m, p_m, temperature=config.temperature, d_neg_emb=n_m
                )
                total_loss += w_m * loss_m

                grad_q_raw[:, :m_dim] += w_m * l2_normalise_backward(q_m_raw, gq_m)
                grad_p_raw[:, :m_dim] += w_m * l2_normalise_backward(p_m_raw, gp_m)
                if gn_m is not None and grad_n_raw is not None and n_m_raw is not None:
                    grad_n_raw[:, :, :m_dim] += w_m * l2_normalise_backward(n_m_raw, gn_m)

            epoch_losses.append(total_loss)

            # Accumulate gradients w.r.t. A and B across queries, positives, and hard negatives
            # h(x) = x + (x @ A) @ B^T
            # dL/dB = dL/dh^T @ (x @ A)
            # dL/dA = x^T @ (dL/dh @ B)
            qA = q_in @ enc.A
            pA = p_in @ enc.A
            gB = grad_q_raw.T @ qA + grad_p_raw.T @ pA
            gA = q_in.T @ (grad_q_raw @ enc.B) + p_in.T @ (grad_p_raw @ enc.B)

            if n_in is not None and grad_n_raw is not None:
                n_flat_in = n_in.reshape(-1, corpus.dim)
                gn_flat = grad_n_raw.reshape(-1, corpus.dim)
                nA = n_flat_in @ enc.A
                gB += gn_flat.T @ nA
                gA += n_flat_in.T @ (gn_flat @ enc.B)

            # Weight decay
            gA += config.weight_decay * enc.A
            gB += config.weight_decay * enc.B

            step += 1
            mA = beta1 * mA + (1.0 - beta1) * gA
            vA = beta2 * vA + (1.0 - beta2) * (gA * gA)
            mB = beta1 * mB + (1.0 - beta1) * gB
            vB = beta2 * vB + (1.0 - beta2) * (gB * gB)

            mA_hat = mA / (1.0 - beta1**step)
            vA_hat = vA / (1.0 - beta2**step)
            mB_hat = mB / (1.0 - beta1**step)
            vB_hat = vB / (1.0 - beta2**step)

            enc.A -= config.learning_rate * mA_hat / (np.sqrt(vA_hat) + eps)
            enc.B -= config.learning_rate * mB_hat / (np.sqrt(vB_hat) + eps)

        loss_history.append(float(np.mean(epoch_losses)))

    metrics_by_prefix: Dict[int, Dict[str, float]] = {}
    for m_dim in eval_prefixes:
        q_te = enc.encode(corpus.test_query_emb, prefix_dim=m_dim)
        d_all = enc.encode(corpus.passage_base_emb, prefix_dim=m_dim)
        metrics_by_prefix[int(m_dim)] = evaluate_retrieval(
            q_te, d_all, corpus.test_rel_sets, corpus.test_graded_rels
        )

    return MRLTrainingResult(
        encoder=enc,
        loss_history=loss_history,
        metrics_by_prefix=metrics_by_prefix,
        config=config,
    )


# ---------------------------------------------------------------------------
# Embedding Quantisation (FP32, INT8 scalar, 1-bit Binary + Two-Stage Rescore)
# ---------------------------------------------------------------------------


def quantise_int8(emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-vector INT8 scalar quantisation into [-127, 127]."""
    max_abs = np.maximum(np.max(np.abs(emb), axis=-1, keepdims=True), 1e-12)
    scale = max_abs / 127.0
    q = np.clip(np.round(emb / scale), -127, 127).astype(np.int8)
    return q, scale.squeeze(-1)


def quantise_binary(emb: np.ndarray) -> np.ndarray:
    """1-bit sign quantisation into {-1, +1} (packed storage is dim/8 bytes)."""
    return np.where(emb >= 0.0, 1, -1).astype(np.int8)


@dataclass
class QuantisationEvalRow:
    prefix_dim: int
    precision: str
    bytes_per_vector: float
    compression_vs_fp32_768: float
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float


def evaluate_quantisation_tradeoffs(
    encoder: LoRAProjectionEncoder,
    corpus: DomainCorpus,
    prefixes: Sequence[int] = (64, 128, 256, 512, 768),
    rescore_top_k: int = 20,
) -> List[QuantisationEvalRow]:
    """Evaluate FP32, INT8, 1-bit Binary, and Binary-retrieve + FP32-rescore across MRL prefixes."""
    rows: List[QuantisationEvalRow] = []
    full_fp32_bytes = float(corpus.dim * 4)

    for m_dim in prefixes:
        q_fp32 = encoder.encode(corpus.test_query_emb, prefix_dim=m_dim)
        d_fp32 = encoder.encode(corpus.passage_base_emb, prefix_dim=m_dim)

        # 1. FP32
        m_fp32 = evaluate_retrieval(q_fp32, d_fp32, corpus.test_rel_sets, corpus.test_graded_rels)
        rows.append(
            QuantisationEvalRow(
                prefix_dim=m_dim,
                precision="fp32",
                bytes_per_vector=float(m_dim * 4),
                compression_vs_fp32_768=full_fp32_bytes / float(m_dim * 4),
                recall_at_5=m_fp32["recall_at_5"],
                mrr_at_10=m_fp32["mrr_at_10"],
                ndcg_at_10=m_fp32["ndcg_at_10"],
            )
        )

        # 2. INT8 scalar (1 byte/dim + 4-byte float32 scale)
        d_i8, d_scale = quantise_int8(d_fp32)
        d_deq = d_i8.astype(np.float64) * d_scale[:, None]
        m_i8 = evaluate_retrieval(q_fp32, d_deq, corpus.test_rel_sets, corpus.test_graded_rels)
        i8_bytes = float(m_dim + 4)
        rows.append(
            QuantisationEvalRow(
                prefix_dim=m_dim,
                precision="int8",
                bytes_per_vector=i8_bytes,
                compression_vs_fp32_768=full_fp32_bytes / i8_bytes,
                recall_at_5=m_i8["recall_at_5"],
                mrr_at_10=m_i8["mrr_at_10"],
                ndcg_at_10=m_i8["ndcg_at_10"],
            )
        )

        # 3. 1-bit binary (Hamming similarity equivalent to dot product on {-1, +1})
        q_bin = quantise_binary(q_fp32).astype(np.float64)
        d_bin = quantise_binary(d_fp32).astype(np.float64)
        bin_sims = q_bin @ d_bin.T
        bin_ranked = [list(np.argsort(-row, kind="mergesort")) for row in bin_sims]
        bin_bytes = float(m_dim / 8.0)
        rows.append(
            QuantisationEvalRow(
                prefix_dim=m_dim,
                precision="binary_1bit",
                bytes_per_vector=bin_bytes,
                compression_vs_fp32_768=full_fp32_bytes / bin_bytes,
                recall_at_5=recall_at_k(bin_ranked, corpus.test_rel_sets, 5),
                mrr_at_10=mrr_at_k(bin_ranked, corpus.test_rel_sets, 10),
                ndcg_at_10=ndcg_at_k(bin_ranked, corpus.test_graded_rels, 10),
            )
        )

        # 4. Binary retrieve top-K + FP32 rescore (disk-backed full vector rescoring)
        fp32_sims = q_fp32 @ d_fp32.T
        rescored_ranked = []
        for qi, cand_list in enumerate(bin_ranked):
            shortlist = cand_list[:rescore_top_k]
            shortlist_sorted = sorted(shortlist, key=lambda di: -fp32_sims[qi, di])
            rescored_ranked.append(shortlist_sorted + cand_list[rescore_top_k:])
        rows.append(
            QuantisationEvalRow(
                prefix_dim=m_dim,
                precision=f"binary_rescore_top{rescore_top_k}",
                bytes_per_vector=bin_bytes,
                compression_vs_fp32_768=full_fp32_bytes / bin_bytes,
                recall_at_5=recall_at_k(rescored_ranked, corpus.test_rel_sets, 5),
                mrr_at_10=mrr_at_k(rescored_ranked, corpus.test_rel_sets, 10),
                ndcg_at_10=ndcg_at_k(rescored_ranked, corpus.test_graded_rels, 10),
            )
        )

    return rows
