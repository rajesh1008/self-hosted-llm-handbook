"""Cross-encoder reranker latency-budget solver and multi-stage RAG TTFT waterfall.

Models the exact O(K * (L_q + L_d)^2) cross-attention and linear-projection cost of
pairwise rerankers, solves for the maximum top-K candidates sustainable within an
interactive RAG TTFT SLA, and quantifies 2-stage vs 3-stage retrieval cascades.
"""

from __future__ import annotations

from dataclasses import dataclass

from shlh.poolserve.embeddings import (
    EmbeddingModelSpec,
    HardwareProfile,
    prefill_batch_latency,
)


@dataclass(frozen=True)
class RerankerModelSpec:
    """Architecture profile of a pairwise cross-encoder reranker."""

    name: str
    params_millions: float
    non_embed_params_millions: float
    num_layers: int
    hidden_dim: int
    precision_bytes: float
    max_seq_len: int
    causal_attention: bool = False
    separator_tokens: int = 4  # [CLS] query [SEP] doc [SEP] or chat prompt wrapper

    def as_encoder_spec(self) -> EmbeddingModelSpec:
        return EmbeddingModelSpec(
            name=self.name,
            params_millions=self.params_millions,
            non_embed_params_millions=self.non_embed_params_millions,
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            precision_bytes=self.precision_bytes,
            max_seq_len=self.max_seq_len,
            pooling="cls" if not self.causal_attention else "last_token",
            causal_attention=self.causal_attention,
        )


@dataclass(frozen=True)
class RerankLatencyResult:
    """Detailed latency breakdown for scoring K (query, document) pairs."""

    model_name: str
    hardware_name: str
    top_k: int
    query_tokens: int
    doc_tokens: int
    pair_tokens: int
    total_tokens: int
    num_microbatches: int
    pairs_per_batch: int
    t_pair_ms: float
    total_rerank_ms: float
    regime: str


@dataclass(frozen=True)
class TopKSolverResult:
    """Result of solving for the maximum candidate count K* within a latency budget."""

    budget_ms: float
    max_k: int
    achieved_ms: float
    t_pair_ms: float
    pair_tokens: int
    exceeds_budget_at_k100: bool
    latency_at_k100_ms: float


@dataclass(frozen=True)
class RagTtftBreakdown:
    """End-to-end interactive RAG Time-To-First-Token (TTFT) waterfall."""

    query_embed_ms: float
    ann_search_ms: float
    rerank_ms: float
    gen_prefill_ms: float
    network_gateway_ms: float
    total_ttft_ms: float
    rerank_share_pct: float
    sla_target_ms: float
    meets_sla: bool


def reranker_model_catalogue() -> dict[str, RerankerModelSpec]:
    """Return representative OSI-licensed cross-encoder rerankers."""
    return {
        "bge_reranker_v2_m3": RerankerModelSpec(
            name="BGE-Reranker-v2-M3 (568M total / 302M transformer, BF16)",
            params_millions=568.0,
            non_embed_params_millions=302.0,
            num_layers=24,
            hidden_dim=1024,
            precision_bytes=2.0,
            max_seq_len=8192,
            causal_attention=False,
            separator_tokens=4,
        ),
        "ms_marco_minilm_l6_int8": RerankerModelSpec(
            name="MiniLM-L6-v2 Cross-Encoder (22.7M total / 10.6M transformer, ONNX INT8)",
            params_millions=22.7,
            non_embed_params_millions=10.6,  # 6 * 12 * 384^2 = 10.62M
            num_layers=6,
            hidden_dim=384,
            precision_bytes=1.0,
            max_seq_len=512,
            causal_attention=False,
            separator_tokens=4,
        ),
        "qwen3_reranker_0.6b": RerankerModelSpec(
            name="Qwen3-Reranker-0.6B (596M total / 440M transformer, BF16)",
            params_millions=596.0,
            non_embed_params_millions=440.0,
            num_layers=28,
            hidden_dim=1024,
            precision_bytes=2.0,
            max_seq_len=32768,
            causal_attention=True,
            separator_tokens=28,
        ),
        "qwen3_reranker_4b": RerankerModelSpec(
            name="Qwen3-Reranker-4B (4.02B total / 3.63B transformer, BF16)",
            params_millions=4020.0,
            non_embed_params_millions=3630.0,
            num_layers=36,
            hidden_dim=2560,
            precision_bytes=2.0,
            max_seq_len=32768,
            causal_attention=True,
            separator_tokens=28,
        ),
    }


def rerank_latency(
    model: RerankerModelSpec,
    hw: HardwareProfile,
    top_k: int,
    query_tokens: int,
    doc_tokens: int,
    max_batch_tokens: int = 16_384,
) -> RerankLatencyResult:
    """Compute cross-encoder reranking latency T_rerank(K, L_q, L_d)."""
    if top_k <= 0 or query_tokens <= 0 or doc_tokens <= 0:
        raise ValueError("top_k, query_tokens, and doc_tokens must be strictly positive")
    pair_tokens = query_tokens + doc_tokens + model.separator_tokens
    if pair_tokens > model.max_seq_len:
        raise ValueError(
            f"Pair length {pair_tokens} exceeds reranker max_seq_len {model.max_seq_len}"
        )
    if max_batch_tokens < pair_tokens:
        raise ValueError(
            f"max_batch_tokens ({max_batch_tokens}) must be >= pair_tokens ({pair_tokens})"
        )

    pairs_per_batch = max(1, max_batch_tokens // pair_tokens)
    enc_spec = model.as_encoder_spec()

    remaining = top_k
    total_ms = 0.0
    num_batches = 0
    last_regime = "memory_bound"
    while remaining > 0:
        batch_n = min(remaining, pairs_per_batch)
        breakdown = prefill_batch_latency(
            enc_spec,
            hw,
            [pair_tokens] * batch_n,
            unpadded=True,
        )
        total_ms += breakdown.total_ms
        last_regime = breakdown.regime
        num_batches += 1
        remaining -= batch_n

    t_pair_ms = total_ms / float(top_k)
    return RerankLatencyResult(
        model_name=model.name,
        hardware_name=hw.name,
        top_k=top_k,
        query_tokens=query_tokens,
        doc_tokens=doc_tokens,
        pair_tokens=pair_tokens,
        total_tokens=top_k * pair_tokens,
        num_microbatches=num_batches,
        pairs_per_batch=pairs_per_batch,
        t_pair_ms=t_pair_ms,
        total_rerank_ms=total_ms,
        regime=last_regime,
    )


def solve_max_k_for_budget(
    model: RerankerModelSpec,
    hw: HardwareProfile,
    query_tokens: int,
    doc_tokens: int,
    budget_ms: float,
    max_batch_tokens: int = 16_384,
    k_upper_bound: int = 200,
) -> TopKSolverResult:
    """Solve for the largest integer K* such that T_rerank(K*, L_q, L_d) <= budget_ms."""
    if budget_ms <= 0:
        raise ValueError("budget_ms must be strictly positive")

    k100 = rerank_latency(model, hw, 100, query_tokens, doc_tokens, max_batch_tokens)

    best_k = 0
    best_ms = 0.0
    best_t_pair = k100.t_pair_ms
    lo, hi = 1, k_upper_bound
    while lo <= hi:
        mid = (lo + hi) // 2
        res = rerank_latency(model, hw, mid, query_tokens, doc_tokens, max_batch_tokens)
        if res.total_rerank_ms <= budget_ms:
            best_k = mid
            best_ms = res.total_rerank_ms
            best_t_pair = res.t_pair_ms
            lo = mid + 1
        else:
            hi = mid - 1

    return TopKSolverResult(
        budget_ms=budget_ms,
        max_k=best_k,
        achieved_ms=best_ms,
        t_pair_ms=best_t_pair,
        pair_tokens=k100.pair_tokens,
        exceeds_budget_at_k100=k100.total_rerank_ms > budget_ms,
        latency_at_k100_ms=k100.total_rerank_ms,
    )


def rag_ttft_breakdown(
    query_embed_ms: float,
    ann_search_ms: float,
    rerank_ms: float,
    gen_prefill_ms: float,
    network_gateway_ms: float = 18.0,
    sla_target_ms: float = 800.0,
) -> RagTtftBreakdown:
    """Assemble the end-to-end interactive RAG TTFT waterfall."""
    vals = (query_embed_ms, ann_search_ms, rerank_ms, gen_prefill_ms, network_gateway_ms)
    if any(v < 0 for v in vals):
        raise ValueError("All latency components must be non-negative")
    total = sum(vals)
    rerank_share = 0.0 if total == 0 else (rerank_ms / total) * 100.0
    return RagTtftBreakdown(
        query_embed_ms=query_embed_ms,
        ann_search_ms=ann_search_ms,
        rerank_ms=rerank_ms,
        gen_prefill_ms=gen_prefill_ms,
        network_gateway_ms=network_gateway_ms,
        total_ttft_ms=total,
        rerank_share_pct=rerank_share,
        sla_target_ms=sla_target_ms,
        meets_sla=total <= sla_target_ms,
    )
