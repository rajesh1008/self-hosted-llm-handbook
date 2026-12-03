"""Blue/green warm-standby cost, cold-start anatomy, and prefix-cache cutover calculator.

Distinguishes binary GiB (2^30 bytes) from decimal GB (10^9 bytes) and bits vs bytes
when calculating weight load times, CUDA-graph capture overhead, warm-standby GPU-hour
expenditure, graceful SSE stream draining, and post-cutover prefix-cache cold-miss waves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


GIB_BYTES = 1024 ** 3  # 1,073,741,824 bytes (binary GiB)
GB_BYTES = 1000 ** 3   # 1,000,000,000 bytes (decimal GB)


@dataclass(frozen=True)
class ModelPoolSpec:
    """Hardware and model sizing specification for one serving pool (Blue or Green)."""

    name: str
    gpus_per_replica: int
    replicas: int
    gpu_hourly_usd: float
    weights_gib: float  # Binary GiB per model copy loaded across the replica
    nvme_read_gb_per_s: float  # Decimal GB/s sustained storage read bandwidth
    nccl_init_s: float
    kv_pool_alloc_s: float
    cuda_graph_capture_s: float
    prefix_prewarm_prompts: int
    avg_system_prefix_tokens: int
    prefill_tok_per_s_per_replica: float
    steady_rps: float
    prefix_hit_rate: float
    mean_stream_duration_s: float
    p99_stream_duration_s: float


@dataclass(frozen=True)
class ColdStartBreakdown:
    """Exact second-by-second anatomy of bringing a cold GPU LLM replica to Ready."""

    weights_bytes: int
    weights_decimal_gb: float
    weight_load_s: float
    nccl_init_s: float
    kv_pool_alloc_s: float
    cuda_graph_capture_s: float
    prefix_prewarm_s: float
    total_cold_ready_s: float
    total_cold_without_prewarm_s: float


@dataclass(frozen=True)
class CutoverStrategyComparison:
    """Comparison of rolling, cold blue/green, and pre-warmed blue/green rollouts."""

    strategy: str
    cutover_time_s: float
    rollback_time_s: float
    duplicate_gpu_hours: float
    extra_rollout_cost_usd: float
    extra_rollout_cost_inr: float
    cold_cache_miss_tokens_first_60s: int
    post_cutover_ttft_spike_ms: float
    dropped_inflight_streams: int


def compute_cold_start_breakdown(spec: ModelPoolSpec) -> ColdStartBreakdown:
    """Compute cold-start time from immutable weights in GiB and NVMe speed in GB/s."""
    if spec.nvme_read_gb_per_s <= 0.0 or spec.prefill_tok_per_s_per_replica <= 0.0:
        raise ValueError("Bandwidth and prefill throughput must be strictly positive")
    weights_bytes = int(round(spec.weights_gib * GIB_BYTES))
    weights_decimal_gb = weights_bytes / GB_BYTES
    weight_load_s = weights_decimal_gb / spec.nvme_read_gb_per_s
    prewarm_tokens = spec.prefix_prewarm_prompts * spec.avg_system_prefix_tokens
    prefix_prewarm_s = prewarm_tokens / spec.prefill_tok_per_s_per_replica
    without_prewarm = weight_load_s + spec.nccl_init_s + spec.kv_pool_alloc_s + spec.cuda_graph_capture_s
    total = without_prewarm + prefix_prewarm_s

    return ColdStartBreakdown(
        weights_bytes=weights_bytes,
        weights_decimal_gb=round(weights_decimal_gb, 3),
        weight_load_s=round(weight_load_s, 2),
        nccl_init_s=round(spec.nccl_init_s, 2),
        kv_pool_alloc_s=round(spec.kv_pool_alloc_s, 2),
        cuda_graph_capture_s=round(spec.cuda_graph_capture_s, 2),
        prefix_prewarm_s=round(prefix_prewarm_s, 2),
        total_cold_ready_s=round(total, 2),
        total_cold_without_prewarm_s=round(without_prewarm, 2),
    )


def compare_cutover_strategies(
    spec: ModelPoolSpec,
    canary_and_soak_hours: float = 4.0,
    post_cutover_warm_hold_hours: float = 2.0,
    inr_per_usd: float = 90.0,
    alias_switch_s: float = 0.15,
    prefix_cache_invalidated: bool = True,
) -> List[CutoverStrategyComparison]:
    """Compare three rollout/cutover topologies on time, cost, and TTFT shock.

    Strategies:
      1. 'rolling_in_place': replaces replicas sequentially without duplicate fleet;
         cheapest in GPU-hours but loses capacity during reload and requires full
         cold reload on rollback.
      2. 'blue_green_cold_standby': spins up green for cutover, tears down blue
         immediately after drain; fast cutover, slow rollback (must reload blue).
      3. 'blue_green_warm_standby': pre-warms CUDA graphs AND top-K prefixes on
         green before cutover and keeps blue warm for `post_cutover_warm_hold_hours`
         so rollback is an atomic alias pointer flip (~150 ms) with zero cold wave.
    """
    if canary_and_soak_hours < 0.0 or post_cutover_warm_hold_hours < 0.0:
        raise ValueError("Duration hours must be non-negative")
    cold = compute_cold_start_breakdown(spec)
    fleet_gpus = spec.gpus_per_replica * spec.replicas
    cluster_prefill_tok_s = spec.prefill_tok_per_s_per_replica * spec.replicas

    # Cold-cache miss burst in first 60 seconds when prefix cache is invalidated and NOT pre-warmed.
    # Each unique active prefix (approximated by prefix_prewarm_prompts) plus incoming hits
    # during the first 60s warming window must be re-prefilled from scratch.
    reqs_60s = int(round(spec.steady_rps * 60.0))
    if prefix_cache_invalidated:
        # Without pre-warming, the first wave of requests matching hot prefixes misses cache.
        cold_miss_reqs = min(reqs_60s, max(spec.prefix_prewarm_prompts * 4, int(reqs_60s * spec.prefix_hit_rate * 0.35)))
        cold_miss_tokens_unwarmed = cold_miss_reqs * spec.avg_system_prefix_tokens
        # Transient extra prefill queueing delay averaged across the burst (ms)
        extra_prefill_s_unwarmed = (cold_miss_tokens_unwarmed / cluster_prefill_tok_s)
        # Convert burst work into effective p95 TTFT spike over a 10-second burst window
        ttft_spike_unwarmed_ms = round((extra_prefill_s_unwarmed / 10.0) * 1000.0 + (spec.avg_system_prefix_tokens / spec.prefill_tok_per_s_per_replica) * 1000.0, 1)
    else:
        cold_miss_tokens_unwarmed = 0
        ttft_spike_unwarmed_ms = 0.0

    # With pre-warming of top-K prefixes, only long-tail cold prefixes (~8% of misses) miss.
    cold_miss_tokens_warmed = int(round(cold_miss_tokens_unwarmed * 0.08))
    ttft_spike_warmed_ms = round(ttft_spike_unwarmed_ms * 0.08, 1)

    # 1. Rolling in-place (one replica reloaded at a time; assumes graceful drain = p99_stream_duration_s)
    rolling_cutover_s = spec.replicas * (spec.p99_stream_duration_s + cold.total_cold_without_prewarm_s)
    rolling_rollback_s = rolling_cutover_s
    rolling_dup_gpu_h = 0.0
    rolling_cost_usd = 0.0

    # 2. Blue/Green cold standby (green runs during soak + cutover; blue torn down right after drain)
    cold_bg_dup_hours = canary_and_soak_hours + (cold.total_cold_without_prewarm_s + spec.p99_stream_duration_s) / 3600.0
    cold_bg_dup_gpu_h = round(fleet_gpus * cold_bg_dup_hours, 2)
    cold_bg_cost_usd = round(cold_bg_dup_gpu_h * spec.gpu_hourly_usd, 2)
    cold_bg_cutover_s = round(alias_switch_s, 3)
    cold_bg_rollback_s = round(cold.total_cold_without_prewarm_s + alias_switch_s, 2)

    # 3. Blue/Green warm standby (pre-warmed CUDA graphs + pre-warmed prefixes + blue held warm post-cutover)
    warm_bg_dup_hours = (
        canary_and_soak_hours
        + post_cutover_warm_hold_hours
        + (cold.total_cold_ready_s + spec.p99_stream_duration_s) / 3600.0
    )
    warm_bg_dup_gpu_h = round(fleet_gpus * warm_bg_dup_hours, 2)
    warm_bg_cost_usd = round(warm_bg_dup_gpu_h * spec.gpu_hourly_usd, 2)
    warm_bg_cutover_s = round(alias_switch_s, 3)
    warm_bg_rollback_s = round(alias_switch_s, 3)

    return [
        CutoverStrategyComparison(
            strategy="rolling_in_place",
            cutover_time_s=round(rolling_cutover_s, 2),
            rollback_time_s=round(rolling_rollback_s, 2),
            duplicate_gpu_hours=rolling_dup_gpu_h,
            extra_rollout_cost_usd=rolling_cost_usd,
            extra_rollout_cost_inr=round(rolling_cost_usd * inr_per_usd, 2),
            cold_cache_miss_tokens_first_60s=cold_miss_tokens_unwarmed,
            post_cutover_ttft_spike_ms=ttft_spike_unwarmed_ms,
            dropped_inflight_streams=0,
        ),
        CutoverStrategyComparison(
            strategy="blue_green_cold_standby",
            cutover_time_s=cold_bg_cutover_s,
            rollback_time_s=cold_bg_rollback_s,
            duplicate_gpu_hours=cold_bg_dup_gpu_h,
            extra_rollout_cost_usd=cold_bg_cost_usd,
            extra_rollout_cost_inr=round(cold_bg_cost_usd * inr_per_usd, 2),
            cold_cache_miss_tokens_first_60s=cold_miss_tokens_unwarmed,
            post_cutover_ttft_spike_ms=ttft_spike_unwarmed_ms,
            dropped_inflight_streams=0,
        ),
        CutoverStrategyComparison(
            strategy="blue_green_warm_standby",
            cutover_time_s=warm_bg_cutover_s,
            rollback_time_s=warm_bg_rollback_s,
            duplicate_gpu_hours=warm_bg_dup_gpu_h,
            extra_rollout_cost_usd=warm_bg_cost_usd,
            extra_rollout_cost_inr=round(warm_bg_cost_usd * inr_per_usd, 2),
            cold_cache_miss_tokens_first_60s=cold_miss_tokens_warmed,
            post_cutover_ttft_spike_ms=ttft_spike_warmed_ms,
            dropped_inflight_streams=0,
        ),
    ]


def compute_drain_window(
    steady_rps: float,
    mean_stream_duration_s: float,
    p99_stream_duration_s: float,
    safety_factor: float = 1.5,
) -> Dict[str, float]:
    """Compute Little's Law in-flight SSE streams and safe graceful drain timeout."""
    if steady_rps < 0.0 or mean_stream_duration_s <= 0.0 or p99_stream_duration_s <= 0.0:
        raise ValueError("Invalid RPS or stream duration")
    inflight_mean = steady_rps * mean_stream_duration_s
    recommended_drain_s = p99_stream_duration_s * safety_factor
    return {
        "inflight_streams_mean": round(inflight_mean, 2),
        "p99_stream_duration_s": round(p99_stream_duration_s, 2),
        "recommended_drain_timeout_s": round(recommended_drain_s, 2),
    }


def strategy_list_to_dicts(items: List[CutoverStrategyComparison]) -> List[Dict[str, object]]:
    """Convert comparison dataclass list to JSON-serialisable dicts."""
    return [asdict(item) for item in items]
