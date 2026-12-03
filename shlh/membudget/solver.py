"""Concurrency solver, maximum-context solver, topology optimiser, and OOM diagnostics.

Implements Lab E (GPU sizing and performance diagnosis) using Framework 4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from shlh.membudget.budget import (
    MemoryBudgetBreakdown,
    evaluate_memory_budget,
)
from shlh.membudget.catalog import (
    AcceleratorSpec,
    ModelSpec,
    PrecisionSpec,
    bytes_to_gb,
    bytes_to_gib,
)


@dataclass(frozen=True)
class ConcurrencyResult:
    """Maximum safe concurrency B_max for one replica under Framework 4."""

    model_key: str
    accelerator_key: str
    tp_degree: int
    weight_precision: str
    kv_precision: str
    seq_len: int
    max_batch_per_replica: int
    status: str  # OOM_WEIGHTS | OOM_OVERHEAD | KV_STARVED | VIABLE | HEADROOM_RICH
    kv_free_per_gpu_bytes: int
    kv_per_seq_per_gpu_bytes: int
    breakdown_at_max: MemoryBudgetBreakdown


@dataclass(frozen=True)
class NodeTopologyResult:
    """Comparison of replica-by-TP splits on a fixed multi-GPU node (e.g. 8x H100)."""

    num_gpus: int
    tp_degree: int
    num_replicas: int
    max_batch_per_replica: int
    total_node_concurrency: int
    kv_free_per_gpu_gb: float
    weights_per_gpu_gb: float
    status: str


def solve_max_concurrency(
    model: ModelSpec,
    accel: AcceleratorSpec,
    weight_precision: PrecisionSpec,
    kv_precision: PrecisionSpec,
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
    upper_bound: int = 4096,
) -> ConcurrencyResult:
    """Binary-search the exact maximum concurrent sequences B_max that satisfy Framework 4."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")

    def _eval(b: int) -> MemoryBudgetBreakdown:
        return evaluate_memory_budget(
            model=model,
            accel=accel,
            weight_precision=weight_precision,
            kv_precision=kv_precision,
            batch_size=b,
            seq_len=seq_len,
            tp_degree=tp_degree,
            block_size=block_size,
            paged_waste_mode=paged_waste_mode,
            prefix_shared_tokens=prefix_shared_tokens,
            use_flash_attention=use_flash_attention,
            chunked_prefill_tokens=chunked_prefill_tokens,
            compute_all_prompt_logits=compute_all_prompt_logits,
            cuda_graph_capture=cuda_graph_capture,
            cuda_graph_max_batch=cuda_graph_max_batch,
            allocator_headroom_frac=allocator_headroom_frac,
            gpu_memory_utilization=gpu_memory_utilization,
            include_unquantised_floor=include_unquantised_floor,
            use_model_override=use_model_override,
        )

    b0 = _eval(0)
    b1 = _eval(1)

    if b0.weights.per_gpu_bytes > accel.vram_bytes:
        return ConcurrencyResult(
            model_key=model.key,
            accelerator_key=accel.key,
            tp_degree=tp_degree,
            weight_precision=weight_precision.name,
            kv_precision=kv_precision.name,
            seq_len=seq_len,
            max_batch_per_replica=0,
            status="OOM_WEIGHTS",
            kv_free_per_gpu_bytes=b0.per_gpu_headroom_bytes,
            kv_per_seq_per_gpu_bytes=b1.kv_cache.per_gpu_allocated_bytes,
            breakdown_at_max=b0,
        )

    if not b1.fits:
        # Weights alone fit in physical VRAM, but weights + overhead + 1 sequence OOMs
        status = "OOM_OVERHEAD" if not b0.fits else "KV_STARVED"
        return ConcurrencyResult(
            model_key=model.key,
            accelerator_key=accel.key,
            tp_degree=tp_degree,
            weight_precision=weight_precision.name,
            kv_precision=kv_precision.name,
            seq_len=seq_len,
            max_batch_per_replica=0,
            status=status,
            kv_free_per_gpu_bytes=b0.per_gpu_headroom_bytes,
            kv_per_seq_per_gpu_bytes=b1.kv_cache.per_gpu_allocated_bytes,
            breakdown_at_max=b1,
        )

    # Exponentially grow upper bound if needed
    lo, hi = 1, upper_bound
    while _eval(hi).fits and hi < 65536:
        lo = hi
        hi *= 2

    best = lo
    best_bd = _eval(lo)
    while lo <= hi:
        mid = (lo + hi) // 2
        bd = _eval(mid)
        if bd.fits:
            best = mid
            best_bd = bd
            lo = mid + 1
        else:
            hi = mid - 1

    # Free KV headroom available at B=0 (after weights, runtime, headroom; before activations of seqs)
    # Use b1 to capture activation cost of 1 sequence so kv_free reflects true usable KV pool
    kv_free = b1.per_gpu_headroom_bytes + b1.kv_cache.per_gpu_allocated_bytes

    if best < 4:
        status = "KV_STARVED"
    elif best < 32:
        status = "VIABLE"
    else:
        status = "HEADROOM_RICH"

    return ConcurrencyResult(
        model_key=model.key,
        accelerator_key=accel.key,
        tp_degree=tp_degree,
        weight_precision=weight_precision.name,
        kv_precision=kv_precision.name,
        seq_len=seq_len,
        max_batch_per_replica=best,
        status=status,
        kv_free_per_gpu_bytes=kv_free,
        kv_per_seq_per_gpu_bytes=b1.kv_cache.per_gpu_allocated_bytes,
        breakdown_at_max=best_bd,
    )


def solve_max_context(
    model: ModelSpec,
    accel: AcceleratorSpec,
    weight_precision: PrecisionSpec,
    kv_precision: PrecisionSpec,
    batch_size: int,
    tp_degree: int = 1,
    block_size: int = 16,
    paged_waste_mode: str = "exact",
    use_flash_attention: bool = True,
    chunked_prefill_tokens: int | None = 8192,
    allocator_headroom_frac: float = 0.05,
    gpu_memory_utilization: float | None = None,
    include_unquantised_floor: bool = True,
    use_model_override: bool = False,
    max_search_context: int | None = None,
) -> int:
    """Binary-search the maximum context length L_max that fits for a fixed batch_size."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    hi = max_search_context if max_search_context is not None else model.max_context
    lo = 1

    def _fits(length: int) -> bool:
        return evaluate_memory_budget(
            model=model,
            accel=accel,
            weight_precision=weight_precision,
            kv_precision=kv_precision,
            batch_size=batch_size,
            seq_len=length,
            tp_degree=tp_degree,
            block_size=block_size,
            paged_waste_mode=paged_waste_mode,
            use_flash_attention=use_flash_attention,
            chunked_prefill_tokens=chunked_prefill_tokens,
            allocator_headroom_frac=allocator_headroom_frac,
            gpu_memory_utilization=gpu_memory_utilization,
            include_unquantised_floor=include_unquantised_floor,
            use_model_override=use_model_override,
        ).fits

    if not _fits(1):
        return 0
    if _fits(hi):
        return hi

    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def compare_node_topologies(
    model: ModelSpec,
    accel: AcceleratorSpec,
    weight_precision: PrecisionSpec,
    kv_precision: PrecisionSpec,
    seq_len: int,
    num_gpus: int = 8,
    tp_candidates: Sequence[int] = (1, 2, 4, 8),
    **solver_kwargs,
) -> List[NodeTopologyResult]:
    """Compare all valid (num_replicas x TP) splits on a multi-GPU node."""
    results: List[NodeTopologyResult] = []
    for tp in tp_candidates:
        if tp < 1 or num_gpus % tp != 0:
            continue
        replicas = num_gpus // tp
        sol = solve_max_concurrency(
            model=model,
            accel=accel,
            weight_precision=weight_precision,
            kv_precision=kv_precision,
            seq_len=seq_len,
            tp_degree=tp,
            **solver_kwargs,
        )
        results.append(
            NodeTopologyResult(
                num_gpus=num_gpus,
                tp_degree=tp,
                num_replicas=replicas,
                max_batch_per_replica=sol.max_batch_per_replica,
                total_node_concurrency=replicas * sol.max_batch_per_replica,
                kv_free_per_gpu_gb=round(bytes_to_gb(max(0, sol.kv_free_per_gpu_bytes)), 3),
                weights_per_gpu_gb=round(
                    bytes_to_gb(sol.breakdown_at_max.weights.per_gpu_bytes), 3
                ),
                status=sol.status,
            )
        )
    return results


def simulate_prefill_cliff(
    model: ModelSpec,
    accel: AcceleratorSpec,
    weight_precision: PrecisionSpec,
    kv_precision: PrecisionSpec,
    prompt_lengths: Sequence[int],
    tp_degree: int = 1,
    chunk_size: int = 4096,
    **budget_kwargs,
) -> List[Dict[str, object]]:
    """Sweep prompt length across 4 execution modes to expose the prefill OOM cliff:
      1. FlashAttention + chunked prefill (production default)
      2. FlashAttention + unchunked prefill
      3. FlashAttention + unchunked + all-prompt logits (common misconfiguration)
      4. Naive unfused attention + unchunked (quadratic activation explosion)
    """
    rows: List[Dict[str, object]] = []
    for length in prompt_lengths:
        modes = [
            ("flash_chunked", True, chunk_size, False),
            ("flash_unchunked", True, None, False),
            ("flash_unchunked_all_logits", True, None, True),
            ("naive_unchunked", False, None, False),
        ]
        row: Dict[str, object] = {"prompt_tokens": length}
        for label, use_fa, chunk, all_logits in modes:
            bd = evaluate_memory_budget(
                model=model,
                accel=accel,
                weight_precision=weight_precision,
                kv_precision=kv_precision,
                batch_size=1,
                seq_len=length,
                tp_degree=tp_degree,
                use_flash_attention=use_fa,
                chunked_prefill_tokens=chunk,
                compute_all_prompt_logits=all_logits,
                **budget_kwargs,
            )
            row[f"{label}_act_gb"] = round(bytes_to_gb(bd.activations.per_gpu_bytes), 3)
            row[f"{label}_total_gb"] = round(bytes_to_gb(bd.per_gpu_required_bytes), 3)
            row[f"{label}_total_gib"] = round(bytes_to_gib(bd.per_gpu_required_bytes), 3)
            row[f"{label}_fits"] = bd.fits
        rows.append(row)
    return rows
