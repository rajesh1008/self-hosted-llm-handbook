"""Framework 4 — The Memory Budget Equation.

M_total = M_weights + M_kv_cache + M_activations + M_runtime_overhead + M_fragmentation_headroom

Every quantity is computed in exact integer bytes, with per-GPU and aggregate-replica
accounting, explicit attention-family KV sizing (MHA, MQA, GQA, Hybrid Sliding+Global,
MLA, and recurrent state), block-scaled quantisation metadata, PagedAttention internal
fragmentation, chunked-prefill activation capping, and unified-memory OS/app reserves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from shlh.membudget.catalog import (
    AcceleratorSpec,
    LayerGroupSpec,
    ModelSpec,
    PrecisionSpec,
    bytes_to_gb,
    bytes_to_gib,
)


@dataclass(frozen=True)
class WeightMemoryBreakdown:
    """Exact decomposition of model-weight memory on one GPU and across the replica."""

    total_replica_bytes: int
    per_gpu_bytes: int
    payload_bytes: int
    metadata_bytes: int
    unquantised_bytes: int
    replicated_norm_bytes_per_gpu: int
    effective_bits_per_param: float
    used_override: bool = False


@dataclass(frozen=True)
class KvCacheBreakdown:
    """Exact decomposition of KV-cache memory including PagedAttention waste."""

    unbounded_bytes_per_token_replica: int
    fixed_bytes_per_seq_replica: int
    logical_bytes_per_seq_replica: int
    allocated_bytes_per_seq_replica: int
    logical_total_replica_bytes: int
    allocated_total_replica_bytes: int
    paged_waste_replica_bytes: int
    per_gpu_logical_bytes: int
    per_gpu_allocated_bytes: int
    per_gpu_paged_waste_bytes: int
    replicated_due_to_tp: bool


@dataclass(frozen=True)
class ActivationBreakdown:
    """Peak temporary activation memory during prefill or decode."""

    effective_tokens: int
    hidden_and_proj_bytes: int
    ffn_intermediate_bytes: int
    attention_workspace_bytes: int
    logits_buffer_bytes: int
    per_gpu_bytes: int
    total_replica_bytes: int


@dataclass(frozen=True)
class RuntimeOverheadBreakdown:
    """Non-tensor memory consumed by CUDA/Metal runtime, collectives, and graphs."""

    context_and_workspace_bytes: int
    nccl_collective_bytes: int
    cuda_graph_pool_bytes: int
    os_and_app_reserve_bytes: int
    per_gpu_bytes: int


@dataclass(frozen=True)
class MemoryBudgetBreakdown:
    """Complete Framework 4 memory budget evaluation for one serving replica."""

    model_name: str
    accelerator_name: str
    tp_degree: int
    weight_precision: str
    kv_precision: str
    batch_size: int
    seq_len: int

    gpu_physical_bytes: int
    gpu_usable_ceiling_bytes: int

    weights: WeightMemoryBreakdown
    kv_cache: KvCacheBreakdown
    activations: ActivationBreakdown
    runtime: RuntimeOverheadBreakdown
    allocator_headroom_bytes: int
    total_fragmentation_and_headroom_bytes: int

    per_gpu_required_bytes: int
    per_gpu_headroom_bytes: int
    fits: bool
    utilisation_of_physical_pct: float
    utilisation_of_usable_pct: float
    binding_component: str
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialise key figures in bytes, decimal GB, and binary GiB for JSON reports."""
        return {
            "model": self.model_name,
            "accelerator": self.accelerator_name,
            "tp_degree": self.tp_degree,
            "weight_precision": self.weight_precision,
            "kv_precision": self.kv_precision,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "fits": self.fits,
            "gpu_physical_gb": round(bytes_to_gb(self.gpu_physical_bytes), 3),
            "gpu_physical_gib": round(bytes_to_gib(self.gpu_physical_bytes), 3),
            "per_gpu_weights_gb": round(bytes_to_gb(self.weights.per_gpu_bytes), 3),
            "per_gpu_weights_gib": round(bytes_to_gib(self.weights.per_gpu_bytes), 3),
            "per_gpu_kv_logical_gb": round(bytes_to_gb(self.kv_cache.per_gpu_logical_bytes), 3),
            "per_gpu_kv_allocated_gb": round(bytes_to_gb(self.kv_cache.per_gpu_allocated_bytes), 3),
            "per_gpu_activations_gb": round(bytes_to_gb(self.activations.per_gpu_bytes), 3),
            "per_gpu_runtime_gb": round(bytes_to_gb(self.runtime.per_gpu_bytes), 3),
            "per_gpu_headroom_reserve_gb": round(
                bytes_to_gb(self.total_fragmentation_and_headroom_bytes), 3
            ),
            "per_gpu_total_required_gb": round(bytes_to_gb(self.per_gpu_required_bytes), 3),
            "per_gpu_total_required_gib": round(bytes_to_gib(self.per_gpu_required_bytes), 3),
            "per_gpu_spare_gb": round(bytes_to_gb(self.per_gpu_headroom_bytes), 3),
            "utilisation_of_physical_pct": round(self.utilisation_of_physical_pct, 2),
            "binding_component": self.binding_component,
            "warnings": list(self.warnings),
        }


def compute_weight_memory(
    model: ModelSpec,
    precision: PrecisionSpec,
    tp_degree: int = 1,
    include_unquantised_floor: bool = True,
    use_model_override: bool = False,
) -> WeightMemoryBreakdown:
    """Compute exact model-weight memory across precisions, block scales, and TP sharding.

    For Mixture-of-Experts models, ALL total_params (every expert) must reside in HBM,
    not merely active_params.
    """
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    # Optional handbook continuity override (e.g. Aldermoor Ch 5/8 69.6 GB bound for gpt-oss-120b)
    if (
        use_model_override
        and model.override_mxfp4_weight_bytes is not None
        and precision.name.startswith("MXFP4")
    ):
        total_bytes = model.override_mxfp4_weight_bytes
        norm_bytes = (2 * model.num_layers + 1) * model.hidden_size * 2
        per_gpu = math.ceil(total_bytes / tp_degree) + (norm_bytes if tp_degree > 1 else 0)
        eff_bits = (total_bytes * 8.0) / model.total_params
        return WeightMemoryBreakdown(
            total_replica_bytes=total_bytes,
            per_gpu_bytes=per_gpu,
            payload_bytes=total_bytes,
            metadata_bytes=0,
            unquantised_bytes=0,
            replicated_norm_bytes_per_gpu=norm_bytes if tp_degree > 1 else 0,
            effective_bits_per_param=eff_bits,
            used_override=True,
        )

    # Unquantised floor applies when target precision is sub-16-bit (FP8/INT8/4-bit)
    if include_unquantised_floor and precision.payload_bits < 16.0:
        unquant_params = model.default_unquantised_params
    else:
        unquant_params = 0

    quant_params = model.total_params - unquant_params

    # Payload bytes for quantised parameters
    payload_bytes = math.ceil(quant_params * precision.payload_bits / 8.0)

    # Explicit block/group scale + zero-point metadata bytes
    if precision.scale_bits_per_group > 0 and quant_params > 0:
        num_groups = math.ceil(quant_params / precision.group_size)
        metadata_bytes = math.ceil(num_groups * precision.scale_bits_per_group / 8.0)
    else:
        metadata_bytes = 0

    # Unquantised embeddings, lm_head, norms, and routers stored in BF16 (2 B/param)
    unquantised_bytes = unquant_params * 2

    total_replica_bytes = payload_bytes + metadata_bytes + unquantised_bytes

    # Layer norms and small bias vectors are replicated on every TP rank
    replicated_norms = (2 * model.num_layers + 1) * model.hidden_size * 2 if tp_degree > 1 else 0
    shardable_bytes = max(0, total_replica_bytes - replicated_norms)
    per_gpu_bytes = math.ceil(shardable_bytes / tp_degree) + replicated_norms

    effective_bits = (total_replica_bytes * 8.0) / model.total_params

    return WeightMemoryBreakdown(
        total_replica_bytes=total_replica_bytes,
        per_gpu_bytes=per_gpu_bytes,
        payload_bytes=payload_bytes,
        metadata_bytes=metadata_bytes,
        unquantised_bytes=unquantised_bytes,
        replicated_norm_bytes_per_gpu=replicated_norms,
        effective_bits_per_param=effective_bits,
        used_override=False,
    )


def _group_bytes_for_tokens(
    group: LayerGroupSpec,
    tokens: int,
    kv_precision: PrecisionSpec,
) -> int:
    """Exact bytes stored by one LayerGroupSpec for `tokens` sequence positions."""
    bpe = kv_precision.effective_bytes_per_param
    if group.kind == "state":
        # Recurrent state matrices (e.g. Gated DeltaNet) remain fixed in size regardless of L.
        # Keep minimum 2 B (BF16) for recurrent state stability unless explicitly FP32.
        state_bpe = max(2.0, bpe)
        return int(math.ceil(group.layers * group.state_elements * state_bpe))
    kept = min(tokens, group.window) if group.kind == "sliding" else tokens
    elems = group.layers * group.elements_per_token_per_layer() * kept
    return int(math.ceil(elems * bpe))


def compute_kv_per_token_unbounded(
    model: ModelSpec,
    kv_precision: PrecisionSpec,
) -> int:
    """Bytes per token across all unbounded attention layers (MHA, MQA, GQA, MLA)."""
    bpe = kv_precision.effective_bytes_per_param
    total_elems = sum(
        g.layers * g.elements_per_token_per_layer()
        for g in model.attention_groups
        if g.is_unbounded()
    )
    return int(math.ceil(total_elems * bpe))


def compute_kv_memory(
    model: ModelSpec,
    kv_precision: PrecisionSpec,
    batch_size: int,
    seq_len: int,
    block_size: int = 16,
    tp_degree: int = 1,
    paged_waste_mode: str = "exact",
    prefix_shared_tokens: int = 0,
) -> KvCacheBreakdown:
    """Compute exact logical and PagedAttention-allocated KV-cache memory.

    paged_waste_mode:
      - 'exact': each sequence allocates ceil(L / block_size) * block_size slots
        for unbounded layers (exact worst-boundary block rounding).
      - 'expected': adds expected half-block internal waste (block_size - 1) / 2
        tokens per sequence (useful when sequences have uniformly distributed lengths).
      - 'none': zero block rounding (contiguous / logical lower bound).

    prefix_shared_tokens:
      Number of leading tokens shared across all sequences in the batch via Automatic
      Prefix Caching (APC). Shared tokens are stored once rather than `batch_size` times
      for unbounded layers, rounded up to full blocks.
    """
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")
    if paged_waste_mode not in ("exact", "expected", "none"):
        raise ValueError(f"Unsupported paged_waste_mode: {paged_waste_mode!r}")
    if prefix_shared_tokens < 0 or prefix_shared_tokens > seq_len:
        raise ValueError("prefix_shared_tokens must lie in [0, seq_len]")

    unbounded_per_tok = compute_kv_per_token_unbounded(model, kv_precision)

    # Fixed part per sequence (sliding-window capped at min(L, W) + recurrent states)
    fixed_per_seq = sum(
        _group_bytes_for_tokens(g, seq_len, kv_precision)
        for g in model.attention_groups
        if not g.is_unbounded()
    )

    if batch_size == 0 or seq_len == 0:
        return KvCacheBreakdown(
            unbounded_bytes_per_token_replica=unbounded_per_tok,
            fixed_bytes_per_seq_replica=0 if seq_len == 0 else fixed_per_seq,
            logical_bytes_per_seq_replica=0,
            allocated_bytes_per_seq_replica=0,
            logical_total_replica_bytes=0,
            allocated_total_replica_bytes=0,
            paged_waste_replica_bytes=0,
            per_gpu_logical_bytes=0,
            per_gpu_allocated_bytes=0,
            per_gpu_paged_waste_bytes=0,
            replicated_due_to_tp=False,
        )

    # Effective allocated token count per sequence on unbounded layers
    unique_tokens = seq_len - prefix_shared_tokens
    if paged_waste_mode == "exact":
        alloc_seq_tokens = math.ceil(seq_len / block_size) * block_size
        alloc_shared_tokens = (
            math.ceil(prefix_shared_tokens / block_size) * block_size
            if prefix_shared_tokens > 0
            else 0
        )
        alloc_unique_tokens = (
            math.ceil(unique_tokens / block_size) * block_size
            if unique_tokens > 0
            else 0
        )
    elif paged_waste_mode == "expected":
        expected_pad = (block_size - 1) / 2.0
        alloc_seq_tokens = seq_len + expected_pad
        alloc_shared_tokens = (
            prefix_shared_tokens + expected_pad if prefix_shared_tokens > 0 else 0.0
        )
        alloc_unique_tokens = unique_tokens + expected_pad if unique_tokens > 0 else 0.0
    else:
        alloc_seq_tokens = seq_len
        alloc_shared_tokens = prefix_shared_tokens
        alloc_unique_tokens = unique_tokens

    logical_per_seq = fixed_per_seq + unbounded_per_tok * seq_len
    allocated_per_seq = fixed_per_seq + int(math.ceil(unbounded_per_tok * alloc_seq_tokens))

    # Aggregate across batch (accounting for optional shared prefix deduplication)
    if prefix_shared_tokens > 0:
        logical_total = (
            batch_size * fixed_per_seq
            + unbounded_per_tok * (prefix_shared_tokens + batch_size * unique_tokens)
        )
        allocated_total = (
            batch_size * fixed_per_seq
            + int(math.ceil(unbounded_per_tok * (alloc_shared_tokens + batch_size * alloc_unique_tokens)))
        )
    else:
        logical_total = batch_size * logical_per_seq
        allocated_total = batch_size * allocated_per_seq

    paged_waste_replica = max(0, allocated_total - logical_total)

    # Per-GPU KV bytes after tensor-parallel head sharding (or replication for MLA / TP > n_kv)
    per_gpu_logical = 0
    per_gpu_allocated = 0
    replicated_due_to_tp = False
    bpe = kv_precision.effective_bytes_per_param

    for g in model.attention_groups:
        shard = g.tp_kv_shard_factor(tp_degree)
        if tp_degree > 1 and shard < tp_degree:
            replicated_due_to_tp = True

        if g.is_unbounded():
            g_per_tok = g.layers * g.elements_per_token_per_layer() * bpe
            if prefix_shared_tokens > 0:
                g_log = g_per_tok * (prefix_shared_tokens + batch_size * unique_tokens)
                g_alloc = g_per_tok * (alloc_shared_tokens + batch_size * alloc_unique_tokens)
            else:
                g_log = batch_size * g_per_tok * seq_len
                g_alloc = batch_size * g_per_tok * alloc_seq_tokens
            per_gpu_logical += int(math.ceil(g_log / shard))
            per_gpu_allocated += int(math.ceil(g_alloc / shard))
        else:
            g_fixed_total = batch_size * _group_bytes_for_tokens(g, seq_len, kv_precision)
            per_gpu_logical += int(math.ceil(g_fixed_total / shard))
            per_gpu_allocated += int(math.ceil(g_fixed_total / shard))

    per_gpu_waste = max(0, per_gpu_allocated - per_gpu_logical)

    return KvCacheBreakdown(
        unbounded_bytes_per_token_replica=unbounded_per_tok,
        fixed_bytes_per_seq_replica=fixed_per_seq,
        logical_bytes_per_seq_replica=logical_per_seq,
        allocated_bytes_per_seq_replica=allocated_per_seq,
        logical_total_replica_bytes=logical_total,
        allocated_total_replica_bytes=allocated_total,
        paged_waste_replica_bytes=paged_waste_replica,
        per_gpu_logical_bytes=per_gpu_logical,
        per_gpu_allocated_bytes=per_gpu_allocated,
        per_gpu_paged_waste_bytes=per_gpu_waste,
        replicated_due_to_tp=replicated_due_to_tp,
    )


def compute_activation_memory(
    model: ModelSpec,
    prefill_tokens: int,
    batch_size: int = 1,
    tp_degree: int = 1,
    use_flash_attention: bool = True,
    chunked_prefill_tokens: int | None = 8192,
    compute_all_prompt_logits: bool = False,
    act_bpe: int = 2,
) -> ActivationBreakdown:
    """Estimate peak per-GPU activation memory during forward execution (prefill peak).

    During inference, activations are freed layer by layer, so peak memory equals the
    maximum live working set inside one transformer block plus the output logits buffer:
      1. Residual + norm + QKV/O projections: ~4 * T * d_model * act_bpe
      2. SwiGLU MLP intermediates (gate + up + silu-product): 3 * T * (d_ff_active / TP) * act_bpe
         For MoE, each token activates `active_experts` FFN slots.
      3. Attention workspace:
         - FlashAttention: O(T) tiled softmax accumulators + Q/O tile buffers (~2 * T * d_model * act_bpe)
         - Naive unfused attention: O(n_heads / TP * T^2 * act_bpe) attention score + probability matrix!
      4. Output logits buffer (FP32 = 4 B/elem):
         - Standard serving (last token per sequence): batch_size * vocab_size * 4
         - All-token prompt logprobs / naive full-sequence lm_head: T * vocab_size * 4
    """
    if prefill_tokens < 0:
        raise ValueError("prefill_tokens must be non-negative")
    if batch_size < 0 or tp_degree < 1:
        raise ValueError("batch_size >= 0 and tp_degree >= 1 required")
    if chunked_prefill_tokens is not None and chunked_prefill_tokens < 1:
        raise ValueError("chunked_prefill_tokens must be >= 1 when set")

    if prefill_tokens == 0 and batch_size == 0:
        return ActivationBreakdown(0, 0, 0, 0, 0, 0, 0)

    # Effective concurrent prefill tokens processed in one engine forward pass
    eff_tokens = max(prefill_tokens, batch_size)
    if chunked_prefill_tokens is not None:
        eff_tokens = min(eff_tokens, chunked_prefill_tokens)

    # 1. Hidden states, RMSNorm output, QKV projection, attention output
    # Residual + norm stay replicated on TP ranks (~2 * T * d); QKV/O shard across TP
    replicated_hidden = 2 * eff_tokens * model.hidden_size * act_bpe
    sharded_qkv = math.ceil((3 * eff_tokens * model.hidden_size * act_bpe) / tp_degree)
    hidden_and_proj = replicated_hidden + sharded_qkv

    # 2. SwiGLU FFN intermediates (gate, up, multiplied output)
    # In MoE, each token routes to active_experts experts simultaneously.
    active_ffn_width = model.ffn_intermediate_size * (
        model.active_experts if model.is_moe else 1
    )
    ffn_intermediate = math.ceil((3 * eff_tokens * active_ffn_width * act_bpe) / tp_degree)

    # 3. Attention score workspace
    if use_flash_attention:
        # FlashAttention keeps QK^T tiles in SRAM; HBM only holds O(T) softmax LSE + scratch
        q_heads_local = max(1, math.ceil(model.num_query_heads / tp_degree))
        attn_workspace = (
            eff_tokens * q_heads_local * 4  # FP32 logsumexp per query token & head
            + eff_tokens * q_heads_local * model.head_dim * act_bpe  # output accumulator
        )
    else:
        # Naive unfused attention materialises two T x T matrices (scores + softmax probs) per head
        q_heads_local = max(1, math.ceil(model.num_query_heads / tp_degree))
        attn_workspace = 2 * q_heads_local * eff_tokens * eff_tokens * act_bpe

    # 4. Output logits buffer (FP32 for numerical stability in sampling)
    logit_rows = eff_tokens if compute_all_prompt_logits else max(1, batch_size)
    # Vocab-parallel lm_head shards logits across TP ranks before all-gather/sampling,
    # though gathered logits per batch row still live on rank 0; use conservative full row for small batch
    logits_bytes = math.ceil((logit_rows * model.vocab_size * 4) / max(1, tp_degree if compute_all_prompt_logits else 1))

    per_gpu = hidden_and_proj + ffn_intermediate + attn_workspace + logits_bytes
    return ActivationBreakdown(
        effective_tokens=eff_tokens,
        hidden_and_proj_bytes=hidden_and_proj,
        ffn_intermediate_bytes=ffn_intermediate,
        attention_workspace_bytes=attn_workspace,
        logits_buffer_bytes=logits_bytes,
        per_gpu_bytes=per_gpu,
        total_replica_bytes=per_gpu * tp_degree,
    )


def compute_runtime_overhead(
    accel: AcceleratorSpec,
    tp_degree: int = 1,
    cuda_graph_capture: bool = True,
    cuda_graph_max_batch: int = 64,
    include_unified_reserves: bool = True,
) -> RuntimeOverheadBreakdown:
    """Compute CUDA/Metal runtime context, NCCL buffers, CUDA graph pool, and OS reserves."""
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")

    context_bytes = accel.base_cuda_context_bytes
    nccl_bytes = accel.nccl_buffer_per_gpu_bytes if tp_degree > 1 else 0

    if accel.is_unified_memory:
        cuda_graph_bytes = 0
        os_app_bytes = (
            accel.default_os_reserve_bytes + accel.default_app_reserve_bytes
            if include_unified_reserves
            else 0
        )
    else:
        if cuda_graph_capture:
            # Captured graph memory pool grows modestly with captured batch-size ladder
            # Typical vLLM / SGLang capture overhead: ~0.60 GB base + ~15 MB per captured max batch
            cuda_graph_bytes = 600_000_000 + 15_000_000 * min(cuda_graph_max_batch, 256)
        else:
            cuda_graph_bytes = 0
        os_app_bytes = 0

    per_gpu = context_bytes + nccl_bytes + cuda_graph_bytes + os_app_bytes
    return RuntimeOverheadBreakdown(
        context_and_workspace_bytes=context_bytes,
        nccl_collective_bytes=nccl_bytes,
        cuda_graph_pool_bytes=cuda_graph_bytes,
        os_and_app_reserve_bytes=os_app_bytes,
        per_gpu_bytes=per_gpu,
    )


def evaluate_memory_budget(
    model: ModelSpec,
    accel: AcceleratorSpec,
    weight_precision: PrecisionSpec,
    kv_precision: PrecisionSpec,
    batch_size: int,
    seq_len: int,
    tp_degree: int = 1,
    block_size: int = 16,
    paged_waste_mode: str = "exact",
    prefix_shared_tokens: int = 0,
    use_flash_attention: bool = True,
    chunked_prefill_tokens: int | None = 8192,
    compute_all_prompt_logits: bool = False,
    cuda_graph_capture: bool = True,
    cuda_graph_max_batch: int = 64,
    allocator_headroom_frac: float = 0.05,
    gpu_memory_utilization: float | None = None,
    include_unquantised_floor: bool = True,
    use_model_override: bool = False,
) -> MemoryBudgetBreakdown:
    """Evaluate Framework 4 end-to-end for a specific serving configuration.

    M_total = M_weights + M_kv_cache + M_activations + M_runtime_overhead + M_fragmentation_headroom

    When `gpu_memory_utilization` is supplied (e.g. vLLM's 0.90), the allocator headroom
    enforces the engine ceiling `gpu_memory_utilization * vram_bytes` in addition to
    explicit PyTorch/allocator fragmentation slack.
    """
    if not (0.0 <= allocator_headroom_frac < 0.5):
        raise ValueError("allocator_headroom_frac must lie in [0.0, 0.5)")
    if gpu_memory_utilization is not None and not (0.1 <= gpu_memory_utilization <= 1.0):
        raise ValueError("gpu_memory_utilization must lie in [0.1, 1.0]")

    weights = compute_weight_memory(
        model=model,
        precision=weight_precision,
        tp_degree=tp_degree,
        include_unquantised_floor=include_unquantised_floor,
        use_model_override=use_model_override,
    )

    kv = compute_kv_memory(
        model=model,
        kv_precision=kv_precision,
        batch_size=batch_size,
        seq_len=seq_len,
        block_size=block_size,
        tp_degree=tp_degree,
        paged_waste_mode=paged_waste_mode,
        prefix_shared_tokens=prefix_shared_tokens,
    )

    # Peak activation occurs when prefilling a prompt of length `seq_len` (capped by chunked prefill)
    prefill_len = seq_len if batch_size > 0 else 0
    acts = compute_activation_memory(
        model=model,
        prefill_tokens=prefill_len,
        batch_size=batch_size,
        tp_degree=tp_degree,
        use_flash_attention=use_flash_attention,
        chunked_prefill_tokens=chunked_prefill_tokens,
        compute_all_prompt_logits=compute_all_prompt_logits,
    )

    runtime = compute_runtime_overhead(
        accel=accel,
        tp_degree=tp_degree,
        cuda_graph_capture=cuda_graph_capture,
        cuda_graph_max_batch=cuda_graph_max_batch,
    )

    # Allocator fragmentation & safety headroom
    allocator_headroom = int(math.ceil(accel.vram_bytes * allocator_headroom_frac))

    # Framework 4 sum on one GPU:
    # Note: kv.per_gpu_allocated_bytes already includes kv.per_gpu_paged_waste_bytes,
    # so we add logical KV + paged waste + allocator headroom without double counting.
    total_frag_and_headroom = kv.per_gpu_paged_waste_bytes + allocator_headroom
    per_gpu_required = (
        weights.per_gpu_bytes
        + kv.per_gpu_logical_bytes
        + acts.per_gpu_bytes
        + runtime.per_gpu_bytes
        + total_frag_and_headroom
    )

    # Usable ceiling:
    # For discrete GPUs, `gpu_memory_utilization` (if given) sets the engine cap;
    # otherwise full physical HBM is the ceiling because runtime + headroom are explicitly itemised.
    # For unified memory, macOS default GPU wired limit is accel.default_gpu_fraction * vram_bytes
    # AND total system memory (weights + kv + acts + runtime incl. OS/apps + headroom) <= vram_bytes.
    if accel.is_unified_memory:
        wired_limit = int(math.floor(accel.vram_bytes * accel.default_gpu_fraction))
        gpu_only_required = (
            weights.per_gpu_bytes
            + kv.per_gpu_allocated_bytes
            + acts.per_gpu_bytes
            + runtime.context_and_workspace_bytes
            + allocator_headroom
        )
        usable_ceiling = accel.vram_bytes
        fits = (per_gpu_required <= accel.vram_bytes) and (gpu_only_required <= wired_limit)
        spare = min(accel.vram_bytes - per_gpu_required, wired_limit - gpu_only_required)
    else:
        if gpu_memory_utilization is not None:
            usable_ceiling = int(math.floor(accel.vram_bytes * gpu_memory_utilization))
            # Engine ceiling already reserves (1 - u) of HBM; compare non-allocator-reserve terms against ceiling,
            # while also requiring full Framework 4 sum <= physical HBM.
            engine_demand = (
                weights.per_gpu_bytes
                + kv.per_gpu_allocated_bytes
                + acts.per_gpu_bytes
                + runtime.per_gpu_bytes
            )
            fits = (engine_demand <= usable_ceiling) and (per_gpu_required <= accel.vram_bytes)
            spare = min(usable_ceiling - engine_demand, accel.vram_bytes - per_gpu_required)
        else:
            usable_ceiling = accel.vram_bytes
            fits = per_gpu_required <= accel.vram_bytes
            spare = accel.vram_bytes - per_gpu_required

    components = {
        "weights": weights.per_gpu_bytes,
        "kv_cache": kv.per_gpu_allocated_bytes,
        "activations": acts.per_gpu_bytes,
        "runtime_overhead": runtime.per_gpu_bytes,
        "fragmentation_headroom": allocator_headroom,
    }
    binding = max(components, key=components.get)

    warnings: List[str] = []
    if kv.replicated_due_to_tp:
        warnings.append("kv_replicated_tp_exceeds_kv_heads_or_mla")
    if not use_flash_attention and seq_len >= 8192:
        warnings.append("naive_attention_quadratic_activation_spike")
    if chunked_prefill_tokens is None and seq_len >= 32768:
        warnings.append("unchunked_prefill_activation_risk")
    if accel.is_unified_memory and not fits:
        warnings.append("unified_memory_swap_or_wired_limit_exceeded")
    if weights.per_gpu_bytes > accel.vram_bytes:
        warnings.append("weights_alone_exceed_physical_hbm")

    return MemoryBudgetBreakdown(
        model_name=model.name,
        accelerator_name=accel.name,
        tp_degree=tp_degree,
        weight_precision=weight_precision.name,
        kv_precision=kv_precision.name,
        batch_size=batch_size,
        seq_len=seq_len,
        gpu_physical_bytes=accel.vram_bytes,
        gpu_usable_ceiling_bytes=usable_ceiling,
        weights=weights,
        kv_cache=kv,
        activations=acts,
        runtime=runtime,
        allocator_headroom_bytes=allocator_headroom,
        total_fragmentation_and_headroom_bytes=total_frag_and_headroom,
        per_gpu_required_bytes=per_gpu_required,
        per_gpu_headroom_bytes=spare,
        fits=fits,
        utilisation_of_physical_pct=(per_gpu_required / accel.vram_bytes) * 100.0,
        utilisation_of_usable_pct=(per_gpu_required / usable_ceiling) * 100.0,
        binding_component=binding,
        warnings=tuple(warnings),
    )
