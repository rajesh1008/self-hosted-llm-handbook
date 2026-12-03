"""Three-tier GPU/CPU/Storage Multi-LoRA LRU slot cache & scheduling simulator.

Simulates dynamic adapter lifecycle across:
  - Tier 1: GPU HBM active slot pool (max_loras slots, 0 ms load penalty)
  - Tier 2: CPU pinned host RAM cache (max_cpu_loras slots, PCIe transfer latency)
  - Tier 3: Cold NVMe SSD or object store (I/O + safetensors deserialisation latency)

Compares adapter-agnostic FIFO dispatch against LoRA-aware affinity batching with
bounded starvation prevention (max_wait_windows), exposing LRU slot thrashing when
concurrent active adapters exceed max_loras.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class AdapterTierConfig:
    """Hardware and tier sizing parameters for Multi-LoRA adapter caching."""

    max_loras: int
    max_cpu_loras: int
    adapter_size_mb: float  # decimal MB (10^6 bytes)
    pcie_bw_gbs: float = 32.0  # effective pinned H2D PCIe Gen4/5 GB/s
    pcie_sync_ms: float = 1.2  # CUDA stream sync & slot table update overhead
    cold_read_bw_gbs: float = 2.5  # NVMe or local cache read GB/s
    cold_deser_ms: float = 45.0  # safetensors parse + tensor packing overhead
    base_batch_service_ms: float = 65.0  # baseline service time for one scheduling batch
    batch_capacity: int = 8  # requests dispatched per scheduling window

    def __post_init__(self) -> None:
        if self.max_loras <= 0:
            raise ValueError("max_loras must be >= 1")
        if self.max_cpu_loras < self.max_loras:
            raise ValueError("max_cpu_loras must be >= max_loras")
        if self.adapter_size_mb <= 0:
            raise ValueError("adapter_size_mb must be > 0")
        if self.pcie_bw_gbs <= 0 or self.cold_read_bw_gbs <= 0:
            raise ValueError("Transfer bandwidths must be > 0")
        if self.batch_capacity <= 0:
            raise ValueError("batch_capacity must be >= 1")

    @property
    def cpu_to_gpu_ms(self) -> float:
        """Latency (ms) to promote one adapter from pinned CPU RAM to a GPU slot."""
        return (self.adapter_size_mb / self.pcie_bw_gbs) + self.pcie_sync_ms

    @property
    def cold_to_gpu_ms(self) -> float:
        """Latency (ms) to load one cold adapter from disk/object store into CPU then GPU."""
        disk_ms = (self.adapter_size_mb / self.cold_read_bw_gbs) + self.cold_deser_ms
        return disk_ms + self.cpu_to_gpu_ms


@dataclass(frozen=True)
class CacheSimResult:
    """Aggregate metrics from one Multi-LoRA cache & scheduling simulation run."""

    policy: str
    max_loras: int
    max_cpu_loras: int
    num_requests: int
    num_distinct_adapters_seen: int
    gpu_hits: int
    cpu_hits: int
    cold_misses: int
    gpu_evictions: int
    gpu_hit_rate: float
    cpu_hit_rate: float
    cold_miss_rate: float
    steady_state_swap_rate: float
    total_swap_stall_ms: float
    steady_state_swap_stall_ms: float
    mean_ttft_overhead_ms: float
    p50_ttft_overhead_ms: float
    p95_ttft_overhead_ms: float
    p99_ttft_overhead_ms: float
    steady_state_efficiency: float
    thrashing_status: str


def generate_zipf_adapter_trace(
    num_requests: int,
    num_adapters: int,
    zipf_alpha: float = 0.85,
    seed: int = 20261203,
) -> List[str]:
    """Generate a deterministic Zipfian request trace over N named adapters."""
    if num_requests <= 0 or num_adapters <= 0:
        raise ValueError("num_requests and num_adapters must be >= 1")
    if zipf_alpha < 0:
        raise ValueError("zipf_alpha must be >= 0")

    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_adapters + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, zipf_alpha)
    probs = weights / weights.sum()
    ids = rng.choice(num_adapters, size=num_requests, p=probs)
    return [f"adapter_{i:03d}" for i in ids]


def generate_saffron_fleet_trace(
    num_requests: int = 2000,
    seed: int = 20261203,
) -> List[str]:
    """Generate a deterministic request trace matching Saffron's 5-adapter traffic shares."""
    names = [
        "invoice_extraction",
        "tax_notice_triage",
        "email_drafting",
        "clause_tagger",
        "policy_qa",
    ]
    counts = np.array([1_200_000, 400_000, 90_000, 60_000, 45_000], dtype=np.float64)
    probs = counts / counts.sum()
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(names), size=num_requests, p=probs)
    return [names[int(i)] for i in choices]


def _classify_thrashing(gpu_hit_rate: float, steady_swap_rate: float) -> str:
    if gpu_hit_rate >= 0.90 and steady_swap_rate <= 0.10:
        return "HEALTHY"
    if gpu_hit_rate >= 0.70 and steady_swap_rate <= 0.30:
        return "ELEVATED"
    return "THRASHING"


def simulate_adapter_cache(
    trace: Sequence[str],
    config: AdapterTierConfig,
    policy: str = "fifo",
    lookahead_batches: int = 4,
    max_wait_windows: int = 4,
    prewarm_cpu_tier: bool = False,
) -> CacheSimResult:
    """Simulate GPU/CPU/Cold LRU adapter slot management over a request trace.

    Requests arrive in steady waves of ``config.batch_capacity`` per scheduling step.
    Policies:
      - ``fifo``: Dispatches each arriving batch strictly in arrival order.
      - ``lora_aware``: Maintains a bounded scheduling queue (up to ``lookahead_batches``
        waves ahead during burst/congestion) and packs requests targeting GPU-resident
        adapters first, then clusters queued requests by the most frequent adapter,
        subject to a strict starvation bound ``max_wait_windows``. When all queued
        adapters are already GPU-resident, zero extra deferral is incurred.
    """
    if not trace:
        raise ValueError("trace must be non-empty")
    if policy not in ("fifo", "lora_aware"):
        raise ValueError("policy must be 'fifo' or 'lora_aware'")

    gpu_lru: OrderedDict[str, None] = OrderedDict()
    cpu_lru: OrderedDict[str, None] = OrderedDict()

    if prewarm_cpu_tier:
        for aid in dict.fromkeys(trace):
            if len(cpu_lru) < config.max_cpu_loras:
                cpu_lru[aid] = None

    gpu_hits = 0
    cpu_hits = 0
    cold_misses = 0
    gpu_evictions = 0
    total_swap_stall_ms = 0.0
    steady_swap_stall_ms = 0.0
    ttft_overheads: List[float] = []

    def access_adapter(aid: str) -> float:
        nonlocal gpu_hits, cpu_hits, cold_misses, gpu_evictions
        nonlocal total_swap_stall_ms, steady_swap_stall_ms

        if aid in gpu_lru:
            gpu_lru.move_to_end(aid)
            gpu_hits += 1
            return 0.0

        # Miss in GPU pool: check CPU pinned host cache
        if aid in cpu_lru:
            cpu_lru.move_to_end(aid)
            cpu_hits += 1
            stall = config.cpu_to_gpu_ms
            is_cold = False
        else:
            cold_misses += 1
            stall = config.cold_to_gpu_ms
            is_cold = True
            if len(cpu_lru) >= config.max_cpu_loras:
                cpu_lru.popitem(last=False)
            cpu_lru[aid] = None

        if len(gpu_lru) >= config.max_loras:
            evicted_id, _ = gpu_lru.popitem(last=False)
            gpu_evictions += 1
            if evicted_id in cpu_lru:
                cpu_lru.move_to_end(evicted_id)
            else:
                if len(cpu_lru) >= config.max_cpu_loras:
                    cpu_lru.popitem(last=False)
                cpu_lru[evicted_id] = None

        gpu_lru[aid] = None
        total_swap_stall_ms += stall
        if not is_cold:
            steady_swap_stall_ms += stall
        return stall

    num_windows = 0
    step_reorder_overhead_ms = 4.0  # small micro-batching deferral penalty per deferred wave

    if policy == "fifo":
        for start in range(0, len(trace), config.batch_capacity):
            window = trace[start : start + config.batch_capacity]
            num_windows += 1
            window_stall = 0.0
            for aid in window:
                window_stall += access_adapter(aid)
            for _ in window:
                ttft_overheads.append(window_stall)
    else:
        # Realistic arrival-indexed micro-batching lookahead:
        # Requests enter a lookahead buffer of size lookahead_batches * batch_capacity;
        # each request's natural arrival wave is idx // batch_capacity.
        # If the current wave's adapters are already all GPU-resident, dispatch immediately
        # with zero extra deferral; otherwise coalesce matching adapters from the lookahead
        # buffer to slash GPU slot evictions while enforcing max_wait_windows.
        lookahead_cap = lookahead_batches * config.batch_capacity
        pending: List[Tuple[int, str]] = []
        cursor = 0
        window_idx = 0

        while cursor < len(trace) or pending:
            while cursor < len(trace) and len(pending) < lookahead_cap:
                arr_wave = cursor // config.batch_capacity
                pending.append((arr_wave, trace[cursor]))
                cursor += 1

            # Fast path: if the head batch_capacity items are all already GPU-resident,
            # dispatch them immediately without reordering delay.
            head = pending[: config.batch_capacity]
            if head and all(aid in gpu_lru for _, aid in head):
                selected = head
                pending = pending[config.batch_capacity :]
            else:
                selected = []
                remaining: List[Tuple[int, str]] = []

                # Priority 1: Starvation guard
                for item in pending:
                    if len(selected) < config.batch_capacity and (
                        window_idx - item[0] >= max_wait_windows
                    ):
                        selected.append(item)
                    else:
                        remaining.append(item)

                # Priority 2: Already GPU-resident adapters (zero swap cost)
                still_remaining: List[Tuple[int, str]] = []
                for item in remaining:
                    if len(selected) < config.batch_capacity and item[1] in gpu_lru:
                        selected.append(item)
                    else:
                        still_remaining.append(item)

                # Priority 3: Coalesce remaining requests by highest adapter frequency
                if len(selected) < config.batch_capacity and still_remaining:
                    freq: Dict[str, int] = {}
                    for _, aid in still_remaining:
                        freq[aid] = freq.get(aid, 0) + 1
                    first_seen: Dict[str, int] = {}
                    for pos, (_, aid) in enumerate(still_remaining):
                        if aid not in first_seen:
                            first_seen[aid] = pos
                    ranked = sorted(
                        still_remaining,
                        key=lambda it: (-freq[it[1]], first_seen[it[1]], it[0]),
                    )
                    need = config.batch_capacity - len(selected)
                    selected.extend(ranked[:need])
                    pending = ranked[need:]
                else:
                    pending = still_remaining

            num_windows += 1
            # Deduplicate adapter loads within one coalesced batch (load each unique adapter once)
            window_stall = 0.0
            for _, aid in selected:
                window_stall += access_adapter(aid)

            for arr_wave, _ in selected:
                deferred_waves = max(0, window_idx - arr_wave)
                queue_delay_ms = deferred_waves * step_reorder_overhead_ms
                ttft_overheads.append(window_stall + queue_delay_ms)

            window_idx += 1

    n = len(trace)
    arr = np.asarray(ttft_overheads, dtype=np.float64)
    total_base_time_ms = num_windows * config.base_batch_service_ms
    steady_eff = total_base_time_ms / (total_base_time_ms + steady_swap_stall_ms)

    gpu_hit_rate = gpu_hits / n
    cpu_hit_rate = cpu_hits / n
    cold_miss_rate = cold_misses / n
    steady_swap_rate = cpu_hits / n

    return CacheSimResult(
        policy=policy,
        max_loras=config.max_loras,
        max_cpu_loras=config.max_cpu_loras,
        num_requests=n,
        num_distinct_adapters_seen=len(set(trace)),
        gpu_hits=gpu_hits,
        cpu_hits=cpu_hits,
        cold_misses=cold_misses,
        gpu_evictions=gpu_evictions,
        gpu_hit_rate=gpu_hit_rate,
        cpu_hit_rate=cpu_hit_rate,
        cold_miss_rate=cold_miss_rate,
        steady_state_swap_rate=steady_swap_rate,
        total_swap_stall_ms=total_swap_stall_ms,
        steady_state_swap_stall_ms=steady_swap_stall_ms,
        mean_ttft_overhead_ms=float(np.mean(arr)),
        p50_ttft_overhead_ms=float(np.percentile(arr, 50)),
        p95_ttft_overhead_ms=float(np.percentile(arr, 95)),
        p99_ttft_overhead_ms=float(np.percentile(arr, 99)),
        steady_state_efficiency=steady_eff,
        thrashing_status=_classify_thrashing(gpu_hit_rate, steady_swap_rate),
    )


def sweep_max_loras(
    trace: Sequence[str],
    base_config: AdapterTierConfig,
    slot_counts: Sequence[int],
    policy: str = "fifo",
    prewarm_cpu_tier: bool = False,
) -> List[CacheSimResult]:
    """Run cache simulation across multiple max_loras slot counts to locate the thrashing cliff."""
    results: List[CacheSimResult] = []
    for k in slot_counts:
        cfg = AdapterTierConfig(
            max_loras=k,
            max_cpu_loras=max(base_config.max_cpu_loras, k),
            adapter_size_mb=base_config.adapter_size_mb,
            pcie_bw_gbs=base_config.pcie_bw_gbs,
            pcie_sync_ms=base_config.pcie_sync_ms,
            cold_read_bw_gbs=base_config.cold_read_bw_gbs,
            cold_deser_ms=base_config.cold_deser_ms,
            base_batch_service_ms=base_config.base_batch_service_ms,
            batch_capacity=base_config.batch_capacity,
        )
        results.append(
            simulate_adapter_cache(
                trace,
                cfg,
                policy=policy,
                prewarm_cpu_tier=prewarm_cpu_tier,
            )
        )
    return results
