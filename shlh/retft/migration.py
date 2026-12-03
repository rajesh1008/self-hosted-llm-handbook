"""Vector storage/ANN footprint, full re-indexing and zero-downtime dual-index
migration cost calculator, and Framework 8 retrieval specialisation decision gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


_BYTES_PER_GIB = 1024.0**3
_BYTES_PER_GB = 1_000_000_000.0
_BYTES_PER_MIB = 1024.0**2


@dataclass
class VectorFootprint:
    """Exact vector + HNSW index RAM/disk footprint in both binary GiB and decimal GB."""

    n_chunks: int
    dim: int
    precision: str
    hnsw_m: int
    bytes_per_vector: float
    raw_vectors_bytes: int
    hnsw_graph_bytes: int
    total_bytes: int
    raw_vectors_gib: float
    hnsw_graph_gib: float
    total_gib: float
    total_gb: float
    reduction_vs_fp32_768: float


def compute_vector_footprint(
    n_chunks: int,
    dim: int,
    precision: str = "fp32",
    hnsw_m: int = 16,
    id_overhead_bytes: int = 16,
) -> VectorFootprint:
    """Compute exact raw vector bytes and HNSW graph memory footprint.

    HNSW graph edge model (standard in-memory bidirectional graph):
    - Layer 0 stores up to 2*M 4-byte neighbour IDs per node = 8*M bytes.
    - Upper layers add an expected geometric overhead factor of 1/(M - 1) of layer-0
      links when level multiplier m_L = 1 / ln(M); we use the standard practical
      allocation of (2*M + M/2) * 4 bytes = 10*M bytes plus `id_overhead_bytes`
      (internal node ID, level metadata, and alignment padding).
    """
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    if dim <= 0:
        raise ValueError("dim must be positive")
    if hnsw_m < 4:
        raise ValueError("hnsw_m must be at least 4")

    prec = precision.lower()
    if prec == "fp32":
        bpv = float(dim * 4)
    elif prec in ("fp16", "bf16"):
        bpv = float(dim * 2)
    elif prec == "int8":
        bpv = float(dim + 4)  # 1 byte/dim + 4-byte float32 scale
    elif prec in ("binary", "binary_1bit"):
        bpv = float(dim / 8.0)
    else:
        raise ValueError(f"Unsupported precision {precision!r}")

    raw_bytes = int(round(n_chunks * bpv))
    # 2*M layer-0 links + ~0.5*M upper-layer links, 4 bytes per link + per-node metadata
    graph_bytes_per_node = int(round((2.5 * hnsw_m) * 4 + id_overhead_bytes))
    graph_bytes = int(n_chunks * graph_bytes_per_node)
    total_bytes = raw_bytes + graph_bytes

    baseline_fp32_768 = n_chunks * (768 * 4 + graph_bytes_per_node)
    return VectorFootprint(
        n_chunks=n_chunks,
        dim=dim,
        precision=prec,
        hnsw_m=hnsw_m,
        bytes_per_vector=bpv,
        raw_vectors_bytes=raw_bytes,
        hnsw_graph_bytes=graph_bytes,
        total_bytes=total_bytes,
        raw_vectors_gib=raw_bytes / _BYTES_PER_GIB,
        hnsw_graph_gib=graph_bytes / _BYTES_PER_GIB,
        total_gib=total_bytes / _BYTES_PER_GIB,
        total_gb=total_bytes / _BYTES_PER_GB,
        reduction_vs_fp32_768=baseline_fp32_768 / float(total_bytes),
    )


@dataclass
class MigrationInputs:
    """Operational inputs for zero-downtime dual-index migration when embedding space rotates."""

    corpus_chunks: int
    mean_tokens_per_chunk: int
    old_dim: int = 768
    old_precision: str = "fp32"
    new_dim: int = 256
    new_precision: str = "int8"
    hnsw_m: int = 16
    embed_tokens_per_sec_per_gpu: float = 45_000.0
    n_embed_gpus: int = 1
    gpu_hourly_usd: float = 2.50
    ram_monthly_usd_per_gib: float = 6.00
    dual_run_days: int = 14
    daily_new_or_updated_chunks: int = 15_000
    shadow_queries_per_day: int = 6_000
    engineering_days: float = 3.0
    engineer_day_usd: float = 135.0  # ~USD 2,829 / 21 workdays (Saffron Ledger case ledger)
    inr_per_usd: float = 90.0


@dataclass
class DualIndexMigrationPlan:
    """Quantified cost, duration, and peak resource plan for dual-index migration."""

    total_corpus_tokens: int
    backfill_gpu_hours: float
    backfill_wall_hours: float
    backfill_compute_usd: float
    old_index_gib: float
    new_index_gib: float
    peak_dual_ram_gib: float
    steady_state_ram_gib: float
    ram_saving_pct: float
    dual_index_extra_ram_usd: float
    dual_write_chunks_during_window: int
    dual_write_gpu_hours: float
    shadow_eval_queries: int
    engineering_usd: float
    total_migration_usd: float
    total_migration_inr: float
    monthly_steady_ram_saving_usd: float
    ram_payback_months: float


def compute_dual_index_migration(inp: MigrationInputs) -> DualIndexMigrationPlan:
    """Calculate exact backfill time, peak dual-index RAM, and migration cost."""
    if inp.corpus_chunks <= 0 or inp.mean_tokens_per_chunk <= 0:
        raise ValueError("corpus_chunks and mean_tokens_per_chunk must be positive")
    if inp.embed_tokens_per_sec_per_gpu <= 0 or inp.n_embed_gpus <= 0:
        raise ValueError("Throughput and GPU count must be positive")

    old_fp = compute_vector_footprint(inp.corpus_chunks, inp.old_dim, inp.old_precision, inp.hnsw_m)
    new_fp = compute_vector_footprint(inp.corpus_chunks, inp.new_dim, inp.new_precision, inp.hnsw_m)

    total_tokens = inp.corpus_chunks * inp.mean_tokens_per_chunk
    backfill_gpu_hours = total_tokens / (inp.embed_tokens_per_sec_per_gpu * 3600.0)
    backfill_wall_hours = backfill_gpu_hours / float(inp.n_embed_gpus)
    backfill_compute_usd = backfill_gpu_hours * inp.gpu_hourly_usd

    # Dual-write incremental chunks arriving during the shadow/validation window
    dual_write_chunks = inp.daily_new_or_updated_chunks * inp.dual_run_days
    dual_write_tokens = dual_write_chunks * inp.mean_tokens_per_chunk
    dual_write_gpu_hours = dual_write_tokens / (inp.embed_tokens_per_sec_per_gpu * 3600.0)
    dual_write_compute_usd = dual_write_gpu_hours * inp.gpu_hourly_usd

    peak_dual_ram_gib = old_fp.total_gib + new_fp.total_gib
    steady_state_ram_gib = new_fp.total_gib
    ram_saving_pct = 100.0 * (old_fp.total_gib - new_fp.total_gib) / old_fp.total_gib

    # Extra RAM rented during dual-run window (prorated out of a 30-day month)
    dual_index_extra_ram_usd = new_fp.total_gib * inp.ram_monthly_usd_per_gib * (inp.dual_run_days / 30.0)
    engineering_usd = inp.engineering_days * inp.engineer_day_usd

    total_migration_usd = (
        backfill_compute_usd + dual_write_compute_usd + dual_index_extra_ram_usd + engineering_usd
    )
    total_migration_inr = total_migration_usd * inp.inr_per_usd

    monthly_ram_saving_usd = max(0.0, (old_fp.total_gib - new_fp.total_gib) * inp.ram_monthly_usd_per_gib)
    ram_payback_months = (
        total_migration_usd / monthly_ram_saving_usd if monthly_ram_saving_usd > 0.0 else float("inf")
    )

    return DualIndexMigrationPlan(
        total_corpus_tokens=total_tokens,
        backfill_gpu_hours=backfill_gpu_hours,
        backfill_wall_hours=backfill_wall_hours,
        backfill_compute_usd=backfill_compute_usd,
        old_index_gib=old_fp.total_gib,
        new_index_gib=new_fp.total_gib,
        peak_dual_ram_gib=peak_dual_ram_gib,
        steady_state_ram_gib=steady_state_ram_gib,
        ram_saving_pct=ram_saving_pct,
        dual_index_extra_ram_usd=dual_index_extra_ram_usd,
        dual_write_chunks_during_window=dual_write_chunks,
        dual_write_gpu_hours=dual_write_gpu_hours,
        shadow_eval_queries=inp.shadow_queries_per_day * inp.dual_run_days,
        engineering_usd=engineering_usd,
        total_migration_usd=total_migration_usd,
        total_migration_inr=total_migration_inr,
        monthly_steady_ram_saving_usd=monthly_ram_saving_usd,
        ram_payback_months=ram_payback_months,
    )


# ---------------------------------------------------------------------------
# Framework 8 Extension: Retrieval Specialisation Decision Gate
# ---------------------------------------------------------------------------


@dataclass
class SpecialisationGateInputs:
    """Decision-gate inputs extending Framework 8 to embeddings and rerankers."""

    hybrid_recall_at_20: float
    hybrid_mrr_at_10: float
    target_recall_at_20: float
    target_mrr_at_10: float
    reranker_latency_ms: float
    latency_headroom_ms: float
    labelled_pairs_available: int
    training_data_legally_cleared: bool
    corpus_chunks: int
    monthly_error_cost_usd: float
    estimated_error_reduction_frac: float
    migration_cost_usd: float


@dataclass
class SpecialisationDecision:
    recommendation: str
    reasons: List[str]
    payback_months: float
    requires_reindex: bool


def evaluate_specialisation_gate(inp: SpecialisationGateInputs) -> SpecialisationDecision:
    """Determine whether off-the-shelf + hybrid BM25 suffices, reranker-only wins,
    or full bi-encoder fine-tuning (with MRL) is justified.
    """
    reasons: List[str] = []
    recall_ok = inp.hybrid_recall_at_20 >= inp.target_recall_at_20
    mrr_ok = inp.hybrid_mrr_at_10 >= inp.target_mrr_at_10

    if recall_ok and mrr_ok:
        reasons.append(
            f"Off-the-shelf multilingual dense + BM25 hybrid already meets both targets "
            f"(Recall@20 {inp.hybrid_recall_at_20:.3f} >= {inp.target_recall_at_20:.3f}, "
            f"MRR@10 {inp.hybrid_mrr_at_10:.3f} >= {inp.target_mrr_at_10:.3f})."
        )
        reasons.append("Avoids full corpus re-indexing and dual-index operational risk.")
        return SpecialisationDecision(
            recommendation="KEEP_HYBRID_OFF_THE_SHELF",
            reasons=reasons,
            payback_months=0.0,
            requires_reindex=False,
        )

    monthly_benefit = inp.monthly_error_cost_usd * inp.estimated_error_reduction_frac

    if recall_ok and not mrr_ok:
        reasons.append(
            f"First-stage Recall@20 ({inp.hybrid_recall_at_20:.3f}) meets target "
            f"({inp.target_recall_at_20:.3f}), so the relevant chunk is already in the candidate slate."
        )
        reasons.append(
            f"MRR@10 ({inp.hybrid_mrr_at_10:.3f}) falls short of target ({inp.target_mrr_at_10:.3f}): "
            "this is a precision/ranking gap, not a recall ceiling."
        )
        if inp.reranker_latency_ms <= inp.latency_headroom_ms:
            reasons.append(
                f"Cross-encoder reranking ({inp.reranker_latency_ms:.1f} ms) fits within "
                f"latency headroom ({inp.latency_headroom_ms:.1f} ms) with zero re-indexing."
            )
            if not inp.training_data_legally_cleared:
                reasons.append(
                    "Training data is not yet legally cleared: deploy an OSI-licensed off-the-shelf "
                    "cross-encoder reranker first; defer domain reranker fine-tuning until legal clearance."
                )
                return SpecialisationDecision(
                    recommendation="ADD_OFF_THE_SHELF_RERANKER",
                    reasons=reasons,
                    payback_months=0.0,
                    requires_reindex=False,
                )
            return SpecialisationDecision(
                recommendation="FINE_TUNE_CROSS_ENCODER_RERANKER",
                reasons=reasons,
                payback_months=0.0,
                requires_reindex=False,
            )
        reasons.append(
            f"Cross-encoder reranking ({inp.reranker_latency_ms:.1f} ms) exceeds latency headroom "
            f"({inp.latency_headroom_ms:.1f} ms); distil cross-encoder teacher into bi-encoder instead."
        )

    # First-stage Recall@20 misses target (or reranker exceeds latency budget): bi-encoder adaptation needed
    if not inp.training_data_legally_cleared:
        reasons.append(
            "Recall@20 gap requires bi-encoder adaptation, but training data lacks legal clearance "
            "(e.g. client engagement letter restriction)."
        )
        reasons.append(
            "Use public/statutory synthetic pairs or domain-specific BM25 synonym/query expansion "
            "until engagement letters clear training use."
        )
        return SpecialisationDecision(
            recommendation="BLOCKED_ON_DATA_CLEARANCE_USE_SYNTHETIC_OR_BM25",
            reasons=reasons,
            payback_months=float("inf"),
            requires_reindex=False,
        )

    if inp.labelled_pairs_available < 1_000:
        reasons.append(
            f"Only {inp.labelled_pairs_available} labelled pairs available (< 1,000 minimum "
            "for stable contrastive adaptation without overfitting)."
        )
        return SpecialisationDecision(
            recommendation="COLLECT_MORE_DATA_OR_SYNTHETIC_DISTILLATION",
            reasons=reasons,
            payback_months=float("inf"),
            requires_reindex=False,
        )

    payback = inp.migration_cost_usd / monthly_benefit if monthly_benefit > 0.0 else float("inf")
    reasons.append(
        f"First-stage Recall@20 ({inp.hybrid_recall_at_20:.3f} < {inp.target_recall_at_20:.3f}) "
        "cannot be repaired by reranking alone."
    )
    reasons.append(
        f"Bi-encoder MRL fine-tuning + dual-index migration costs USD {inp.migration_cost_usd:,.2f} "
        f"with estimated error-cost reduction USD {monthly_benefit:,.2f}/month "
        f"(payback {payback:.2f} months)."
    )
    if payback > 12.0:
        reasons.append("Payback exceeds 12 months: defer re-indexing unless compliance risk mandates it.")
        return SpecialisationDecision(
            recommendation="DEFER_BIENCODER_PAYBACK_TOO_LONG",
            reasons=reasons,
            payback_months=payback,
            requires_reindex=False,
        )

    return SpecialisationDecision(
        recommendation="FINE_TUNE_BIENCODER_MRL_AND_DUAL_INDEX",
        reasons=reasons,
        payback_months=payback,
        requires_reindex=True,
    )
