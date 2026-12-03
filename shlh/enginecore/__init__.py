"""shlh.enginecore — Modern LLM inference engine internals (Chapter 36).

Provides deterministic Tier T0 CPU reference implementations and analytical models for:
  - PagedAttention physical/logical KV block tables & Copy-on-Write (`paged_kv`)
  - Iteration-level continuous batching, chunked prefill, and request lifecycle
    state-machine discrete-event simulation (`scheduler`)
  - Preemption recompute-vs-swap crossover economics, CUDA Graph / torch.compile
    piecewise decode overhead, attention backend selection, and Aldermoor's
    zero-preemption KV reservation calculator (`preemption_and_kernels`)
"""

from shlh.enginecore.paged_kv import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    FragmentationReport,
    KVExhaustedError,
    KVGeometry,
    KVPoolSizing,
    PagedKVManager,
    PhysicalBlock,
    SequenceKVState,
    block_size_sweep,
    evaluate_contiguous_vs_paged,
    simulate_cow_parallel_sampling,
    size_kv_pool,
)
from shlh.enginecore.preemption_and_kernels import (
    AttentionBackendChoice,
    PreemptionComparison,
    PreemptionHardwareModel,
    compare_recompute_vs_swap,
    compute_aldermoor_zero_preemption_reservation,
    model_cuda_graph_decode_step,
    preemption_crossover_length,
    select_attention_backend,
)
from shlh.enginecore.scheduler import (
    VALID_TRANSITIONS,
    EngineHardwareProfile,
    RequestSpec,
    RequestState,
    SchedulerConfig,
    build_saffron_mixed_workload,
    estimate_iteration_ms,
    simulate_engine,
)

__all__ = [
    "AttentionBackendChoice",
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "EngineHardwareProfile",
    "FragmentationReport",
    "KVExhaustedError",
    "KVGeometry",
    "KVPoolSizing",
    "PagedKVManager",
    "PhysicalBlock",
    "PreemptionComparison",
    "PreemptionHardwareModel",
    "RequestSpec",
    "RequestState",
    "SchedulerConfig",
    "SequenceKVState",
    "VALID_TRANSITIONS",
    "block_size_sweep",
    "build_saffron_mixed_workload",
    "compare_recompute_vs_swap",
    "compute_aldermoor_zero_preemption_reservation",
    "estimate_iteration_ms",
    "evaluate_contiguous_vs_paged",
    "model_cuda_graph_decode_step",
    "preemption_crossover_length",
    "select_attention_backend",
    "simulate_cow_parallel_sampling",
    "simulate_engine",
    "size_kv_pool",
]
