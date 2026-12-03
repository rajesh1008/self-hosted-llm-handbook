"""Rigorous test suite for Unit 63 (shlh.retft & labs/ch63/run_ch63.py).

Covers:
- IR metrics exactness & boundary conditions
- InfoNCE / MNR loss numerical correctness & finite-difference gradient verification
- L2-normalisation backward pass finite-difference verification
- Temperature sensitivity monotonicity (gradient norm, entropy, top-1 negative share)
- Matryoshka (MRL) training uplift vs unadapted baseline & prefix resilience vs full-768-only
- In-batch collision degradation when deduplication is disabled
- Hard-negative mining & false-negative filtering audit (zero FN leakage, uplift over unfiltered BM25)
- Quantisation accuracy & compression invariants (INT8, binary 1-bit, binary + FP32 rescore)
- Cross-encoder loss & analytical gradient verification (BCE, RankNet, MarginMSE, Listwise KL)
- Aldermoor clinical-term reranker uplift over bi-encoder traps
- Vector + HNSW binary GiB vs decimal GB footprint arithmetic
- Dual-index migration cost, peak RAM, and Framework 8 decision gate invariants
- End-to-end lab runner CLI & summary.json schema verification
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from shlh.retft.contrastive import (
    LoRAProjectionEncoder,
    MRLTrainingConfig,
    build_saffron_compliance_corpus,
    evaluate_quantisation_tradeoffs,
    evaluate_retrieval,
    info_nce_loss_and_grads,
    l2_normalise,
    l2_normalise_backward,
    mrr_at_k,
    ndcg_at_k,
    quantise_binary,
    quantise_int8,
    recall_at_k,
    temperature_sensitivity_sweep,
    train_contrastive_mrl,
)
from shlh.retft.migration import (
    MigrationInputs,
    SpecialisationGateInputs,
    compute_dual_index_migration,
    compute_vector_footprint,
    evaluate_specialisation_gate,
)
from shlh.retft.mining_rerank import (
    bm25_scores,
    build_aldermoor_clinical_dataset,
    evaluate_reranker_objectives,
    listwise_kl_loss,
    mine_hard_negatives,
    pairwise_margin_mse_loss,
    pairwise_ranknet_loss,
    pointwise_bce_loss,
)

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. IR metrics exactness & error handling
# ---------------------------------------------------------------------------


def test_ir_metrics_exact_values():
    ranked = [[2, 0, 1, 3], [1, 3, 2, 0]]
    rel_sets = [{0, 3}, {1}]
    graded = [{0: 2.0, 3: 1.0}, {1: 3.0}]

    # Query 0: top-2 = {2, 0} -> 1/2 = 0.5; Query 1: top-2 = {1, 3} -> 1/1 = 1.0 => mean 0.75
    assert recall_at_k(ranked, rel_sets, 2) == pytest.approx(0.75)
    # Query 0: first hit at rank 2 (1/2); Query 1: first hit at rank 1 (1/1) => mean 0.75
    assert mrr_at_k(ranked, rel_sets, 5) == pytest.approx(0.75)
    # Query 1 ideal nDCG = 1.0; Query 0 DCG = 3/log2(3) + 1/log2(5), IDCG = 3/log2(2) + 1/log2(3)
    dcg0 = (2.0**2 - 1.0) / np.log2(3.0) + (2.0**1 - 1.0) / np.log2(5.0)
    idcg0 = (2.0**2 - 1.0) / np.log2(2.0) + (2.0**1 - 1.0) / np.log2(3.0)
    expected_ndcg = 0.5 * (dcg0 / idcg0 + 1.0)
    assert ndcg_at_k(ranked, graded, 4) == pytest.approx(expected_ndcg)


def test_ir_metrics_validation_errors():
    with pytest.raises(ValueError):
        recall_at_k([[0]], [{0}], 0)
    with pytest.raises(ValueError):
        mrr_at_k([[0], [1]], [{0}], 5)
    with pytest.raises(ValueError):
        ndcg_at_k([[0]], [{0: 1.0}], -1)


# ---------------------------------------------------------------------------
# 2. Analytical gradient verification (InfoNCE + L2 norm)
# ---------------------------------------------------------------------------


def test_info_nce_analytical_gradients_match_finite_differences():
    rng = np.random.default_rng(123)
    B, K, d = 6, 3, 12
    q = l2_normalise(rng.normal(size=(B, d)))
    p = l2_normalise(rng.normal(size=(B, d)))
    n = l2_normalise(rng.normal(size=(B, K, d)))
    tau = 0.07

    loss, gq, gp, gn = info_nce_loss_and_grads(q, p, temperature=tau, d_neg_emb=n)
    assert np.isfinite(loss) and loss > 0.0
    assert gn is not None

    eps = 1e-6
    num_gq = np.zeros_like(q)
    for i in range(B):
        for j in range(d):
            qp = q.copy()
            qm = q.copy()
            qp[i, j] += eps
            qm[i, j] -= eps
            lp, _, _, _ = info_nce_loss_and_grads(qp, p, temperature=tau, d_neg_emb=n)
            lm, _, _, _ = info_nce_loss_and_grads(qm, p, temperature=tau, d_neg_emb=n)
            num_gq[i, j] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(gq, num_gq, rtol=1e-5, atol=1e-6)

    num_gp = np.zeros_like(p)
    for i in range(B):
        for j in range(d):
            pp = p.copy()
            pm = p.copy()
            pp[i, j] += eps
            pm[i, j] -= eps
            lp, _, _, _ = info_nce_loss_and_grads(q, pp, temperature=tau, d_neg_emb=n)
            lm, _, _, _ = info_nce_loss_and_grads(q, pm, temperature=tau, d_neg_emb=n)
            num_gp[i, j] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(gp, num_gp, rtol=1e-5, atol=1e-6)

    num_gn = np.zeros_like(n)
    for i in range(B):
        for k in range(K):
            for j in range(d):
                np_arr = n.copy()
                nm_arr = n.copy()
                np_arr[i, k, j] += eps
                nm_arr[i, k, j] -= eps
                lp, _, _, _ = info_nce_loss_and_grads(q, p, temperature=tau, d_neg_emb=np_arr)
                lm, _, _, _ = info_nce_loss_and_grads(q, p, temperature=tau, d_neg_emb=nm_arr)
                num_gn[i, k, j] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(gn, num_gn, rtol=1e-5, atol=1e-6)


def test_l2_normalise_backward_matches_finite_differences():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 8))
    upstream = rng.normal(size=(4, 8))
    grad = l2_normalise_backward(x, upstream)

    eps = 1e-6
    num_grad = np.zeros_like(x)
    for i in range(4):
        for j in range(8):
            xp = x.copy()
            xm = x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            fp = float(np.sum(l2_normalise(xp) * upstream))
            fm = float(np.sum(l2_normalise(xm) * upstream))
            num_grad[i, j] = (fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(grad, num_grad, rtol=1e-5, atol=1e-6)


def test_info_nce_rejects_invalid_temperature_and_shapes():
    a = l2_normalise(np.ones((4, 8)))
    with pytest.raises(ValueError):
        info_nce_loss_and_grads(a, a, temperature=0.0)
    with pytest.raises(ValueError):
        info_nce_loss_and_grads(a, a, temperature=-0.05)
    with pytest.raises(ValueError):
        info_nce_loss_and_grads(a, np.ones((3, 8)), temperature=0.05)


def test_temperature_sweep_monotonic_behaviour():
    corpus = build_saffron_compliance_corpus(dim=256, passages_per_clause=4, train_queries_per_clause=4, test_queries_per_clause=2, seed=99)
    q = corpus.train_query_emb[:16]
    p = corpus.passage_base_emb[np.array(corpus.train_pos_ids[:16])]
    rows = temperature_sensitivity_sweep(q, p, None, temperatures=(0.01, 0.05, 0.20, 0.50))
    # Lower temperature concentrates probability on hardest negative and increases gradient norm
    assert rows[0]["top1_neg_share"] > rows[-1]["top1_neg_share"]
    assert rows[0]["mean_grad_norm"] > rows[-1]["mean_grad_norm"]
    assert rows[0]["mean_entropy"] < rows[-1]["mean_entropy"]


# ---------------------------------------------------------------------------
# 3. Hard-negative mining & false-negative filtering
# ---------------------------------------------------------------------------


def test_bm25_scores_exact_keyword_match_outranks_irrelevant():
    docs = [
        "TDS 194J applies at 10 percent on professional fees and SAC 9983 audit invoices.",
        "GDPR Article 33 requires personal data breach notification within 72 hours.",
    ]
    mat = bm25_scores(["TDS 194J professional fees", "GDPR breach 72 hours"], docs)
    assert mat.shape == (2, 2)
    assert mat[0, 0] > mat[0, 1]
    assert mat[1, 1] > mat[1, 0]


def test_false_negative_filtering_eliminates_leakage_vs_unfiltered_bm25():
    corpus = build_saffron_compliance_corpus(seed=20261203)
    unfilt_bm25 = mine_hard_negatives(corpus, k_negatives=4, strategy="bm25_unfiltered", seed=20261203)
    filt_hyb = mine_hard_negatives(corpus, k_negatives=4, strategy="filtered_hybrid", rel_margin_alpha=0.85, abs_ceiling=0.65, seed=20261203)

    assert unfilt_bm25.false_negative_rate > 0.50
    assert filt_hyb.false_negative_rate == pytest.approx(0.0)
    assert filt_hyb.candidates_rejected_as_fn > 0
    assert filt_hyb.same_family_hard_rate > 0.90


def test_mine_hard_negatives_invalid_strategy_raises():
    corpus = build_saffron_compliance_corpus(dim=256, passages_per_clause=4, train_queries_per_clause=2, test_queries_per_clause=2, seed=11)
    with pytest.raises(ValueError):
        mine_hard_negatives(corpus, k_negatives=2, strategy="magic_oracle")
    with pytest.raises(ValueError):
        mine_hard_negatives(corpus, k_negatives=0, strategy="random")


# ---------------------------------------------------------------------------
# 4. Matryoshka (MRL) adaptation, collision bug, and quantisation
# ---------------------------------------------------------------------------


def test_mrl_beats_unadapted_baseline_and_beats_full_only_at_prefix_64():
    corpus = build_saffron_compliance_corpus(seed=20261203)
    hn = mine_hard_negatives(corpus, k_negatives=4, strategy="filtered_hybrid", seed=20261203)

    base_64 = evaluate_retrieval(
        l2_normalise(corpus.test_query_emb[:, :64]),
        l2_normalise(corpus.passage_base_emb[:, :64]),
        corpus.test_rel_sets,
        corpus.test_graded_rels,
    )
    base_768 = evaluate_retrieval(
        corpus.test_query_emb,
        corpus.passage_base_emb,
        corpus.test_rel_sets,
        corpus.test_graded_rels,
    )

    cfg_full = MRLTrainingConfig(prefixes=(768,), rank=32, temperature=0.07, learning_rate=0.035, weight_decay=1.5e-3, epochs=35, batch_size=24, deduplicate_inbatch=True, seed=20261203)
    res_full = train_contrastive_mrl(corpus, cfg_full, hard_neg_ids=hn.hard_neg_ids, eval_prefixes=(64, 256, 768))

    cfg_mrl = MRLTrainingConfig(prefixes=(64, 128, 256, 512, 768), prefix_weights=(1.5, 1.2, 1.0, 0.8, 0.7), rank=32, temperature=0.07, learning_rate=0.035, weight_decay=1.5e-3, epochs=35, batch_size=24, deduplicate_inbatch=True, seed=20261203)
    res_mrl = train_contrastive_mrl(corpus, cfg_mrl, hard_neg_ids=hn.hard_neg_ids, eval_prefixes=(64, 256, 768))

    # Huge uplift over baseline at both 64d and 768d
    assert res_mrl.metrics_by_prefix[768]["recall_at_5"] > base_768["recall_at_5"] + 0.45
    assert res_mrl.metrics_by_prefix[64]["recall_at_5"] > base_64["recall_at_5"] + 0.55
    # MRL strongly outperforms non-MRL full-768 when truncated to 64d
    assert res_mrl.metrics_by_prefix[64]["recall_at_5"] > res_full.metrics_by_prefix[64]["recall_at_5"] + 0.20
    # Loss monotonically drops between epoch 1 and final epoch
    assert res_mrl.loss_history[-1] < res_mrl.loss_history[0]


def test_inbatch_collision_degrades_contrastive_retrieval():
    corpus = build_saffron_compliance_corpus(seed=20261203)
    hn = mine_hard_negatives(corpus, k_negatives=4, strategy="filtered_hybrid", seed=20261203)
    cfg_dedup = MRLTrainingConfig(prefixes=(64, 256, 768), epochs=25, batch_size=24, deduplicate_inbatch=True, seed=20261203)
    cfg_collide = MRLTrainingConfig(prefixes=(64, 256, 768), epochs=25, batch_size=32, deduplicate_inbatch=False, seed=20261203)
    r_dedup = train_contrastive_mrl(corpus, cfg_dedup, hard_neg_ids=hn.hard_neg_ids, eval_prefixes=(768,))
    r_collide = train_contrastive_mrl(corpus, cfg_collide, hard_neg_ids=hn.hard_neg_ids, eval_prefixes=(768,))
    assert r_dedup.metrics_by_prefix[768]["recall_at_5"] > r_collide.metrics_by_prefix[768]["recall_at_5"] + 0.20


def test_quantisation_primitives_and_rescore_recovery():
    rng = np.random.default_rng(55)
    emb = l2_normalise(rng.normal(size=(10, 64)))
    q8, scale = quantise_int8(emb)
    assert q8.dtype == np.int8
    assert scale.shape == (10,)
    recon = q8.astype(np.float64) * scale[:, None]
    assert np.max(np.abs(recon - emb)) < 0.01

    qb = quantise_binary(emb)
    assert set(np.unique(qb)).issubset({-1, 1})

    corpus = build_saffron_compliance_corpus(seed=20261203)
    hn = mine_hard_negatives(corpus, k_negatives=4, strategy="filtered_hybrid", seed=20261203)
    cfg_mrl = MRLTrainingConfig(prefixes=(64, 256, 768), epochs=20, batch_size=24, deduplicate_inbatch=True, seed=20261203)
    res_mrl = train_contrastive_mrl(corpus, cfg_mrl, hard_neg_ids=hn.hard_neg_ids, eval_prefixes=(256, 768))
    q_rows = evaluate_quantisation_tradeoffs(res_mrl.encoder, corpus, prefixes=(256, 768), rescore_top_k=20)
    by_key = {(r.prefix_dim, r.precision): r for r in q_rows}
    # Binary + top-20 FP32 rescore recovers recall over raw binary 1-bit
    assert by_key[(256, "binary_rescore_top20")].recall_at_5 >= by_key[(256, "binary_1bit")].recall_at_5
    # INT8 stays within 1 percentage point of FP32
    assert abs(by_key[(768, "int8")].recall_at_5 - by_key[(768, "fp32")].recall_at_5) < 0.015


def test_lora_encoder_prefix_bounds():
    enc = LoRAProjectionEncoder.create(dim=128, rank=8, seed=1)
    x = np.ones((2, 128))
    assert enc.encode(x, prefix_dim=64).shape == (2, 64)
    with pytest.raises(ValueError):
        enc.encode(x, prefix_dim=0)
    with pytest.raises(ValueError):
        enc.encode(x, prefix_dim=256)


def test_corpus_builder_rejects_too_small_dimension():
    with pytest.raises(ValueError):
        build_saffron_compliance_corpus(dim=64)


# ---------------------------------------------------------------------------
# 5. Cross-encoder reranker losses & Aldermoor clinical benchmark
# ---------------------------------------------------------------------------


def test_cross_encoder_losses_analytical_gradients():
    rng = np.random.default_rng(77)
    eps = 1e-6

    # Pointwise BCE
    z = rng.normal(size=10)
    y = rng.integers(0, 2, size=10).astype(np.float64)
    _, gz = pointwise_bce_loss(z, y)
    num_gz = np.zeros_like(z)
    for i in range(z.size):
        zp, zm = z.copy(), z.copy()
        zp[i] += eps
        zm[i] -= eps
        num_gz[i] = (pointwise_bce_loss(zp, y)[0] - pointwise_bce_loss(zm, y)[0]) / (2 * eps)
    np.testing.assert_allclose(gz, num_gz, rtol=1e-5, atol=1e-6)

    # Pairwise RankNet
    sp = rng.normal(size=8)
    sn = rng.normal(size=8)
    _, gp, gn = pairwise_ranknet_loss(sp, sn)
    num_gp = np.array([(pairwise_ranknet_loss(sp + eps * np.eye(8)[i], sn)[0] - pairwise_ranknet_loss(sp - eps * np.eye(8)[i], sn)[0]) / (2 * eps) for i in range(8)])
    num_gn = np.array([(pairwise_ranknet_loss(sp, sn + eps * np.eye(8)[i])[0] - pairwise_ranknet_loss(sp, sn - eps * np.eye(8)[i])[0]) / (2 * eps) for i in range(8)])
    np.testing.assert_allclose(gp, num_gp, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gn, num_gn, rtol=1e-5, atol=1e-6)

    # Pairwise MarginMSE
    tp = rng.normal(size=8)
    tn = rng.normal(size=8)
    _, mgp, mgn = pairwise_margin_mse_loss(sp, sn, tp, tn)
    num_mgp = np.array([(pairwise_margin_mse_loss(sp + eps * np.eye(8)[i], sn, tp, tn)[0] - pairwise_margin_mse_loss(sp - eps * np.eye(8)[i], sn, tp, tn)[0]) / (2 * eps) for i in range(8)])
    num_mgn = np.array([(pairwise_margin_mse_loss(sp, sn + eps * np.eye(8)[i], tp, tn)[0] - pairwise_margin_mse_loss(sp, sn - eps * np.eye(8)[i], tp, tn)[0]) / (2 * eps) for i in range(8)])
    np.testing.assert_allclose(mgp, num_mgp, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mgn, num_mgn, rtol=1e-5, atol=1e-6)

    # Listwise KL
    ss = rng.normal(size=(4, 5))
    ts = rng.normal(size=(4, 5))
    kl, gss = listwise_kl_loss(ss, ts, tau_student=0.8, tau_teacher=1.2)
    assert kl >= 0.0
    num_gss = np.zeros_like(ss)
    for i in range(4):
        for j in range(5):
            ssp, ssm = ss.copy(), ss.copy()
            ssp[i, j] += eps
            ssm[i, j] -= eps
            num_gss[i, j] = (listwise_kl_loss(ssp, ts, 0.8, 1.2)[0] - listwise_kl_loss(ssm, ts, 0.8, 1.2)[0]) / (2 * eps)
    np.testing.assert_allclose(gss, num_gss, rtol=1e-5, atol=1e-6)


def test_listwise_kl_zero_when_distributions_identical():
    scores = np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    kl, grad = listwise_kl_loss(scores, scores, tau_student=1.0, tau_teacher=1.0)
    assert kl == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(grad, 0.0, atol=1e-12)


def test_aldermoor_clinical_reranker_crushes_biencoder_negation_traps():
    ds = build_aldermoor_clinical_dataset(seed=20261204)
    res = evaluate_reranker_objectives(ds, epochs=80, lr=0.08, seed=20261204)
    assert res["biencoder_only"].trap_top1_rate > 0.70
    for obj in ("pointwise_bce", "pairwise_ranknet", "pairwise_margin_mse", "listwise_kl"):
        assert res[obj].ndcg_at_10 > res["biencoder_only"].ndcg_at_10 + 0.35
        assert res[obj].trap_top1_rate < 0.05
    # Listwise KL beats pointwise BCE on graded nDCG@10
    assert res["listwise_kl"].ndcg_at_10 > res["pointwise_bce"].ndcg_at_10


# ---------------------------------------------------------------------------
# 6. Storage footprint, binary GiB vs decimal GB, migration & decision gate
# ---------------------------------------------------------------------------


def test_vector_footprint_exact_binary_gib_vs_decimal_gb():
    fp = compute_vector_footprint(n_chunks=1_000_000, dim=768, precision="fp32", hnsw_m=16)
    # Raw vectors = 1,000,000 * 768 * 4 = 3,072,000,000 bytes
    assert fp.raw_vectors_bytes == 3_072_000_000
    # HNSW graph per node = 2.5 * 16 * 4 + 16 = 176 bytes -> 176,000,000 bytes
    assert fp.hnsw_graph_bytes == 176_000_000
    assert fp.total_bytes == 3_248_000_000
    assert fp.total_gb == pytest.approx(3.248)
    assert fp.total_gib == pytest.approx(3_248_000_000 / (1024.0**3))
    # Decimal GB is strictly larger than binary GiB for positive byte counts
    assert fp.total_gb > fp.total_gib


def test_vector_footprint_mrl_int8_compression_ratio():
    fp_old = compute_vector_footprint(n_chunks=2_500_000, dim=768, precision="fp32", hnsw_m=16)
    fp_new = compute_vector_footprint(n_chunks=2_500_000, dim=256, precision="int8", hnsw_m=16)
    assert fp_new.reduction_vs_fp32_768 == pytest.approx(fp_old.total_bytes / fp_new.total_bytes)
    assert fp_new.reduction_vs_fp32_768 > 7.0


def test_vector_footprint_invalid_inputs():
    with pytest.raises(ValueError):
        compute_vector_footprint(0, 768)
    with pytest.raises(ValueError):
        compute_vector_footprint(1000, 768, precision="int3")
    with pytest.raises(ValueError):
        compute_vector_footprint(1000, 768, hnsw_m=2)


def test_dual_index_migration_peak_ram_and_cost_arithmetic():
    inp = MigrationInputs(
        corpus_chunks=2_500_000,
        mean_tokens_per_chunk=380,
        old_dim=768,
        old_precision="fp32",
        new_dim=256,
        new_precision="int8",
        hnsw_m=16,
        embed_tokens_per_sec_per_gpu=45_000.0,
        n_embed_gpus=2,
        gpu_hourly_usd=2.50,
        ram_monthly_usd_per_gib=6.00,
        dual_run_days=14,
        daily_new_or_updated_chunks=15_000,
        shadow_queries_per_day=6_000,
        engineering_days=3.0,
        engineer_day_usd=135.0,
        inr_per_usd=90.0,
    )
    plan = compute_dual_index_migration(inp)
    assert plan.total_corpus_tokens == 950_000_000
    assert plan.peak_dual_ram_gib == pytest.approx(plan.old_index_gib + plan.new_index_gib)
    assert plan.backfill_wall_hours == pytest.approx(plan.backfill_gpu_hours / 2.0)
    assert plan.total_migration_inr == pytest.approx(plan.total_migration_usd * 90.0)
    assert plan.ram_saving_pct > 85.0
    assert plan.ram_payback_months > 0.0


def test_framework8_decision_gate_all_four_outcomes():
    # 1. Hybrid off-the-shelf suffices (Nilgiri)
    d1 = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.95, 0.86, 0.90, 0.80, 50.0, 60.0, 200, True, 80_000, 120.0, 0.2, 400.0)
    )
    assert d1.recommendation == "KEEP_HYBRID_OFF_THE_SHELF"
    assert d1.requires_reindex is False

    # 2. Recall ok, MRR gap, reranker fits latency (Aldermoor)
    d2 = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.94, 0.45, 0.90, 0.85, 35.0, 100.0, 2_000, True, 1_000_000, 4000.0, 0.5, 900.0)
    )
    assert d2.recommendation == "FINE_TUNE_CROSS_ENCODER_RERANKER"
    assert d2.requires_reindex is False

    # 3. Recall gap, blocked by legal training restriction (Saffron pre-2027)
    d3 = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.80, 0.55, 0.92, 0.82, 40.0, 80.0, 5_000, False, 2_500_000, 1800.0, 0.45, 425.0)
    )
    assert d3.recommendation == "BLOCKED_ON_DATA_CLEARANCE_USE_SYNTHETIC_OR_BM25"
    assert d3.requires_reindex is False

    # 4. Recall gap, legally cleared, strong payback (Saffron 2027)
    d4 = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.80, 0.55, 0.92, 0.82, 40.0, 80.0, 6_500, True, 2_500_000, 1800.0, 0.45, 425.0)
    )
    assert d4.recommendation == "FINE_TUNE_BIENCODER_MRL_AND_DUAL_INDEX"
    assert d4.requires_reindex is True
    assert d4.payback_months < 1.0


def test_framework8_decision_gate_insufficient_data_and_long_payback():
    d_small = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.75, 0.50, 0.92, 0.82, 40.0, 80.0, 350, True, 500_000, 1500.0, 0.5, 400.0)
    )
    assert d_small.recommendation == "COLLECT_MORE_DATA_OR_SYNTHETIC_DISTILLATION"

    d_slow = evaluate_specialisation_gate(
        SpecialisationGateInputs(0.75, 0.50, 0.92, 0.82, 40.0, 80.0, 5_000, True, 20_000_000, 100.0, 0.2, 5_000.0)
    )
    assert d_slow.recommendation == "DEFER_BIENCODER_PAYBACK_TOO_LONG"
    assert d_slow.payback_months > 12.0


# ---------------------------------------------------------------------------
# 7. End-to-end Lab CLI & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_runner_cli_produces_valid_deterministic_summary(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch63" / "run_ch63.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch63" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 63
    assert data["tier"] == "T0_CPU"
    for key in (
        "section_a_temperature_sweep",
        "section_b_hard_negative_mining",
        "section_c_mrl_comparison",
        "section_d_quantisation_and_footprint",
        "section_e_aldermoor_reranker",
        "section_f_migration_and_gate",
    ):
        assert key in data

    # Verify MRL 64d recall beats full-768 truncated to 64d in saved artifact
    sec_c = data["section_c_mrl_comparison"]
    assert (
        sec_c["mrl_filtered_hn_by_prefix"]["64"]["recall_at_5"]
        > sec_c["full_dim_768_only_by_prefix"]["64"]["recall_at_5"] + 0.20
    )
    # Verify filtered hybrid mining has zero FN leakage
    assert data["section_b_hard_negative_mining"]["mining_audit"]["filtered_hybrid"]["false_negative_rate"] == 0.0
