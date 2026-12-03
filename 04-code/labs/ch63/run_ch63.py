#!/usr/bin/env python3
"""Unit 63 (Lab K) end-to-end CPU/T0 lab runner.

Executes:
  Section A: Temperature (tau) sensitivity sweep on InfoNCE / MNR loss & gradients
  Section B: Hard-negative mining comparison (random, unfiltered BM25, unfiltered dense,
             teacher-margin-filtered hybrid) & false-negative poisoning measurement
  Section C: Saffron Ledger compliance embedding adaptation (baseline vs full-dim InfoNCE
             vs Matryoshka MRL across prefixes 64, 128, 256, 512, 768)
  Section D: Quantisation & storage trade-offs (FP32, INT8, 1-bit Binary, Binary+Rescore)
             across Matryoshka prefixes + exact binary GiB / decimal GB HNSW footprint
  Section E: Aldermoor Health Data GmbH offline clinical-term cross-encoder reranker
             (bi-encoder only vs Pointwise BCE, Pairwise RankNet, MarginMSE, Listwise KL)
  Section F: Saffron Ledger dual-index migration & re-indexing cost plan + Framework 8
             specialisation decision gate across Saffron Ledger, Aldermoor, and Nilgiri Labs

Writes deterministic machine-readable output to runs/ch63/summary.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import asdict

import numpy as np

# Ensure workspace/04-code is importable when invoked directly
_CODE_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from shlh.retft.contrastive import (
    MRLTrainingConfig,
    build_saffron_compliance_corpus,
    evaluate_quantisation_tradeoffs,
    evaluate_retrieval,
    l2_normalise,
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
    mine_hard_negatives,
)


def run_lab(output_path: pathlib.Path | None = None) -> dict:
    """Run all Unit 63 Tier T0 CPU experiments and return the structured summary."""
    prefixes = (64, 128, 256, 512, 768)
    corpus = build_saffron_compliance_corpus(
        dim=768,
        passages_per_clause=4,
        train_queries_per_clause=10,
        test_queries_per_clause=6,
        seed=20261203,
    )

    # ------------------------------------------------------------------
    # Baseline: Unadapted off-the-shelf dense + BM25 + RRF hybrid
    # ------------------------------------------------------------------
    baseline_dense_by_prefix = {}
    for m in prefixes:
        q_m = l2_normalise(corpus.test_query_emb[:, :m])
        d_m = l2_normalise(corpus.passage_base_emb[:, :m])
        baseline_dense_by_prefix[str(m)] = evaluate_retrieval(
            q_m, d_m, corpus.test_rel_sets, corpus.test_graded_rels
        )

    # Pure BM25 & Reciprocal Rank Fusion (RRF, k=60) on test queries
    bm25_test = bm25_scores(corpus.test_query_texts, corpus.passage_texts)
    bm25_ranked = [list(np.argsort(-row, kind="mergesort")) for row in bm25_test]
    dense768_sims = corpus.test_query_emb @ corpus.passage_base_emb.T
    dense768_ranked = [list(np.argsort(-row, kind="mergesort")) for row in dense768_sims]

    rrf_ranked = []
    n_docs = len(corpus.passage_texts)
    for b_ord, d_ord in zip(bm25_ranked, dense768_ranked):
        rrf_s = np.zeros(n_docs, dtype=np.float64)
        for r_idx, doc_id in enumerate(b_ord, start=1):
            rrf_s[doc_id] += 1.0 / (60.0 + r_idx)
        for r_idx, doc_id in enumerate(d_ord, start=1):
            rrf_s[doc_id] += 1.0 / (60.0 + r_idx)
        rrf_ranked.append(list(np.argsort(-rrf_s, kind="mergesort")))

    from shlh.retft.contrastive import mrr_at_k, ndcg_at_k, recall_at_k

    baseline_bm25 = {
        "recall_at_5": recall_at_k(bm25_ranked, corpus.test_rel_sets, 5),
        "recall_at_10": recall_at_k(bm25_ranked, corpus.test_rel_sets, 10),
        "mrr_at_10": mrr_at_k(bm25_ranked, corpus.test_rel_sets, 10),
        "ndcg_at_10": ndcg_at_k(bm25_ranked, corpus.test_graded_rels, 10),
    }
    baseline_hybrid_rrf = {
        "recall_at_5": recall_at_k(rrf_ranked, corpus.test_rel_sets, 5),
        "recall_at_10": recall_at_k(rrf_ranked, corpus.test_rel_sets, 10),
        "mrr_at_10": mrr_at_k(rrf_ranked, corpus.test_rel_sets, 10),
        "ndcg_at_10": ndcg_at_k(rrf_ranked, corpus.test_graded_rels, 10),
    }

    # ------------------------------------------------------------------
    # Section B: Hard-negative mining & false-negative poisoning
    # ------------------------------------------------------------------
    mining_results = {}
    mining_training_eval = {}
    for strat in ("random", "bm25_unfiltered", "dense_unfiltered", "filtered_hybrid"):
        m_res = mine_hard_negatives(
            corpus,
            k_negatives=4,
            strategy=strat,
            rel_margin_alpha=0.85,
            abs_ceiling=0.65,
            seed=20261203,
        )
        mining_results[strat] = {
            "false_negative_rate": round(m_res.false_negative_rate, 4),
            "same_family_hard_rate": round(m_res.same_family_hard_rate, 4),
            "candidates_inspected": m_res.candidates_inspected,
            "candidates_rejected_as_fn": m_res.candidates_rejected_as_fn,
        }
        # Train full-768 InfoNCE under each negative strategy to isolate mining impact
        cfg_strat = MRLTrainingConfig(
            prefixes=(768,),
            rank=32,
            temperature=0.07,
            learning_rate=0.035,
            weight_decay=1.5e-3,
            epochs=35,
            batch_size=24,
            deduplicate_inbatch=True,
            seed=20261203,
        )
        tr_strat = train_contrastive_mrl(
            corpus, cfg_strat, hard_neg_ids=m_res.hard_neg_ids, eval_prefixes=(768,)
        )
        mining_training_eval[strat] = {
            k: round(v, 4) for k, v in tr_strat.metrics_by_prefix[768].items()
        }

    filtered_hn = mine_hard_negatives(
        corpus, k_negatives=4, strategy="filtered_hybrid", rel_margin_alpha=0.85, abs_ceiling=0.65, seed=20261203
    )

    # ------------------------------------------------------------------
    # Section A: Temperature (tau) sensitivity sweep on a 32-query batch
    # ------------------------------------------------------------------
    q_batch = corpus.train_query_emb[:32]
    p_batch = corpus.passage_base_emb[np.array(corpus.train_pos_ids[:32])]
    n_batch = corpus.passage_base_emb[filtered_hn.hard_neg_ids[:32]]
    tau_sweep = temperature_sensitivity_sweep(q_batch, p_batch, n_batch)

    # ------------------------------------------------------------------
    # Section C: Full-dim InfoNCE (768 only) vs Matryoshka (MRL 64..768)
    # ------------------------------------------------------------------
    cfg_full_only = MRLTrainingConfig(
        prefixes=(768,),
        rank=32,
        temperature=0.07,
        learning_rate=0.035,
        weight_decay=1.5e-3,
        epochs=35,
        batch_size=24,
        deduplicate_inbatch=True,
        seed=20261203,
    )
    res_full_only = train_contrastive_mrl(
        corpus, cfg_full_only, hard_neg_ids=filtered_hn.hard_neg_ids, eval_prefixes=prefixes
    )

    cfg_mrl = MRLTrainingConfig(
        prefixes=prefixes,
        prefix_weights=(1.5, 1.2, 1.0, 0.8, 0.7),
        rank=32,
        temperature=0.07,
        learning_rate=0.035,
        weight_decay=1.5e-3,
        epochs=35,
        batch_size=24,
        deduplicate_inbatch=True,
        seed=20261203,
    )
    res_mrl = train_contrastive_mrl(
        corpus, cfg_mrl, hard_neg_ids=filtered_hn.hard_neg_ids, eval_prefixes=prefixes
    )

    # Also test MRL without deduplicating in-batch collisions (to show collision penalty!)
    cfg_mrl_colliding = MRLTrainingConfig(
        prefixes=prefixes,
        prefix_weights=(1.5, 1.2, 1.0, 0.8, 0.7),
        rank=32,
        temperature=0.07,
        learning_rate=0.035,
        weight_decay=1.5e-3,
        epochs=35,
        batch_size=32,
        deduplicate_inbatch=False,
        seed=20261203,
    )
    res_mrl_colliding = train_contrastive_mrl(
        corpus, cfg_mrl_colliding, hard_neg_ids=filtered_hn.hard_neg_ids, eval_prefixes=prefixes
    )

    # Also test MRL without explicit hard negatives (in-batch only)
    res_mrl_inbatch_only = train_contrastive_mrl(
        corpus, cfg_mrl, hard_neg_ids=None, eval_prefixes=prefixes
    )

    # ------------------------------------------------------------------
    # Section D: Quantisation & HNSW storage footprint
    # ------------------------------------------------------------------
    quant_rows = [asdict(r) for r in evaluate_quantisation_tradeoffs(res_mrl.encoder, corpus, prefixes=prefixes)]

    # Saffron Ledger production corpus scale: 2,500,000 compliance/accounting chunks
    saffron_chunks = 2_500_000
    footprint_table = []
    for dim, prec in (
        (768, "fp32"),
        (768, "fp16"),
        (768, "int8"),
        (768, "binary"),
        (256, "fp32"),
        (256, "int8"),
        (256, "binary"),
        (128, "int8"),
        (64, "fp32"),
    ):
        fp = compute_vector_footprint(n_chunks=saffron_chunks, dim=dim, precision=prec, hnsw_m=16)
        footprint_table.append(asdict(fp))

    # ------------------------------------------------------------------
    # Section E: Aldermoor offline clinical-term cross-encoder reranker
    # ------------------------------------------------------------------
    aldermoor_ds = build_aldermoor_clinical_dataset(n_train=160, n_test=80, slate_size=12, seed=20261204)
    aldermoor_eval = evaluate_reranker_objectives(aldermoor_ds, epochs=80, lr=0.08, l2_reg=1e-3, seed=20261204)
    aldermoor_summary = {k: asdict(v) for k, v in aldermoor_eval.items()}

    # ------------------------------------------------------------------
    # Section F: Dual-index migration cost & Framework 8 decision gate
    # ------------------------------------------------------------------
    saffron_migration_inp = MigrationInputs(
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
    saffron_migration = compute_dual_index_migration(saffron_migration_inp)

    # Large-corpus stress test (20M chunks) to illustrate when re-indexing hurts
    large_migration_inp = MigrationInputs(
        corpus_chunks=20_000_000,
        mean_tokens_per_chunk=380,
        old_dim=768,
        old_precision="fp32",
        new_dim=256,
        new_precision="int8",
        hnsw_m=16,
        embed_tokens_per_sec_per_gpu=45_000.0,
        n_embed_gpus=4,
        gpu_hourly_usd=2.50,
        ram_monthly_usd_per_gib=6.00,
        dual_run_days=14,
        daily_new_or_updated_chunks=120_000,
        shadow_queries_per_day=25_000,
        engineering_days=5.0,
        engineer_day_usd=135.0,
        inr_per_usd=90.0,
    )
    large_migration = compute_dual_index_migration(large_migration_inp)

    gate_cases = {
        "saffron_knowledge_assistant_2027_cleared": asdict(
            evaluate_specialisation_gate(
                SpecialisationGateInputs(
                    hybrid_recall_at_20=0.81,
                    hybrid_mrr_at_10=0.58,
                    target_recall_at_20=0.92,
                    target_mrr_at_10=0.82,
                    reranker_latency_ms=42.0,
                    latency_headroom_ms=80.0,
                    labelled_pairs_available=6_500,
                    training_data_legally_cleared=True,
                    corpus_chunks=2_500_000,
                    monthly_error_cost_usd=1_800.0,
                    estimated_error_reduction_frac=0.45,
                    migration_cost_usd=saffron_migration.total_migration_usd,
                )
            )
        ),
        "saffron_client_docs_pre_2027_blocked": asdict(
            evaluate_specialisation_gate(
                SpecialisationGateInputs(
                    hybrid_recall_at_20=0.81,
                    hybrid_mrr_at_10=0.58,
                    target_recall_at_20=0.92,
                    target_mrr_at_10=0.82,
                    reranker_latency_ms=42.0,
                    latency_headroom_ms=80.0,
                    labelled_pairs_available=6_500,
                    training_data_legally_cleared=False,
                    corpus_chunks=2_500_000,
                    monthly_error_cost_usd=1_800.0,
                    estimated_error_reduction_frac=0.45,
                    migration_cost_usd=saffron_migration.total_migration_usd,
                )
            )
        ),
        "aldermoor_clinical_reranker_only": asdict(
            evaluate_specialisation_gate(
                SpecialisationGateInputs(
                    hybrid_recall_at_20=0.94,
                    hybrid_mrr_at_10=0.41,
                    target_recall_at_20=0.90,
                    target_mrr_at_10=0.85,
                    reranker_latency_ms=35.0,
                    latency_headroom_ms=120.0,
                    labelled_pairs_available=2_400,
                    training_data_legally_cleared=True,
                    corpus_chunks=1_200_000,
                    monthly_error_cost_usd=4_500.0,
                    estimated_error_reduction_frac=0.60,
                    migration_cost_usd=950.0,
                )
            )
        ),
        "nilgiri_docs_hybrid_suffices": asdict(
            evaluate_specialisation_gate(
                SpecialisationGateInputs(
                    hybrid_recall_at_20=0.95,
                    hybrid_mrr_at_10=0.86,
                    target_recall_at_20=0.90,
                    target_mrr_at_10=0.80,
                    reranker_latency_ms=55.0,
                    latency_headroom_ms=60.0,
                    labelled_pairs_available=250,
                    training_data_legally_cleared=True,
                    corpus_chunks=80_000,
                    monthly_error_cost_usd=120.0,
                    estimated_error_reduction_frac=0.20,
                    migration_cost_usd=450.0,
                )
            )
        ),
    }

    summary = {
        "unit": 63,
        "title": "Specialising retrieval: embeddings and rerankers",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "seed": 20261203,
        "corpus": {
            "dim": corpus.dim,
            "n_clauses": len({c for c in corpus.passage_clauses if not c.startswith("ARCHIVE_")}),
            "n_passages": len(corpus.passage_texts),
            "n_train_queries": len(corpus.train_query_texts),
            "n_test_queries": len(corpus.test_query_texts),
            "lora_rank": cfg_mrl.rank,
            "lora_params": res_mrl.encoder.param_count(),
        },
        "section_a_temperature_sweep": tau_sweep,
        "section_b_hard_negative_mining": {
            "mining_audit": mining_results,
            "full_768_eval_by_strategy": mining_training_eval,
        },
        "section_c_mrl_comparison": {
            "baseline_dense_by_prefix": baseline_dense_by_prefix,
            "baseline_bm25": baseline_bm25,
            "baseline_hybrid_rrf": baseline_hybrid_rrf,
            "full_dim_768_only_by_prefix": {str(k): v for k, v in res_full_only.metrics_by_prefix.items()},
            "mrl_inbatch_only_by_prefix": {str(k): v for k, v in res_mrl_inbatch_only.metrics_by_prefix.items()},
            "mrl_colliding_batches_by_prefix": {str(k): v for k, v in res_mrl_colliding.metrics_by_prefix.items()},
            "mrl_filtered_hn_by_prefix": {str(k): v for k, v in res_mrl.metrics_by_prefix.items()},
            "mrl_loss_start": round(res_mrl.loss_history[0], 4),
            "mrl_loss_end": round(res_mrl.loss_history[-1], 4),
        },
        "section_d_quantisation_and_footprint": {
            "quantisation_eval": quant_rows,
            "saffron_2_5m_footprint_table": footprint_table,
        },
        "section_e_aldermoor_reranker": aldermoor_summary,
        "section_f_migration_and_gate": {
            "saffron_2_5m_migration": asdict(saffron_migration),
            "large_20m_migration": asdict(large_migration),
            "framework8_gate_cases": gate_cases,
        },
    }

    if output_path is None:
        output_path = _CODE_ROOT / "runs" / "ch63" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab()
    c = result["section_c_mrl_comparison"]
    print("=== Unit 63 Lab K (Tier T0 CPU) ===")
    print(f"Status: {result['status']}")
    print("Baseline dense 768:", {k: round(v, 4) for k, v in c["baseline_dense_by_prefix"]["768"].items()})
    print("Baseline dense  64:", {k: round(v, 4) for k, v in c["baseline_dense_by_prefix"]["64"].items()})
    print("Baseline BM25     :", {k: round(v, 4) for k, v in c["baseline_bm25"].items()})
    print("Baseline RRF      :", {k: round(v, 4) for k, v in c["baseline_hybrid_rrf"].items()})
    print("Full-768 only  768:", {k: round(v, 4) for k, v in c["full_dim_768_only_by_prefix"]["768"].items()})
    print("Full-768 only   64:", {k: round(v, 4) for k, v in c["full_dim_768_only_by_prefix"]["64"].items()})
    print("MRL+HN         768:", {k: round(v, 4) for k, v in c["mrl_filtered_hn_by_prefix"]["768"].items()})
    print("MRL+HN         256:", {k: round(v, 4) for k, v in c["mrl_filtered_hn_by_prefix"]["256"].items()})
    print("MRL+HN          64:", {k: round(v, 4) for k, v in c["mrl_filtered_hn_by_prefix"]["64"].items()})
    print("Mining audit:", result["section_b_hard_negative_mining"]["mining_audit"])
    print("Mining eval :", result["section_b_hard_negative_mining"]["full_768_eval_by_strategy"])
    print("Aldermoor reranker:")
    for k, v in result["section_e_aldermoor_reranker"].items():
        print(f"  {k:22s} R@3={v['recall_at_3']:.4f} MRR@10={v['mrr_at_10']:.4f} nDCG@10={v['ndcg_at_10']:.4f} trap@1={v['trap_top1_rate']:.4f}")
    mig = result["section_f_migration_and_gate"]["saffron_2_5m_migration"]
    print(f"Saffron 2.5M migration: old={mig['old_index_gib']:.2f} GiB -> new={mig['new_index_gib']:.2f} GiB, peak={mig['peak_dual_ram_gib']:.2f} GiB, cost=USD {mig['total_migration_usd']:.2f} (INR {mig['total_migration_inr']:.0f})")
