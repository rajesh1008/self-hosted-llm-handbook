"""Co-location versus pool separation interference simulator and TCO comparator.

Quantifies CUDA stream contention, generative prefill head-of-line blocking, L2/HBM
bandwidth interference, and VRAM headroom across four deployment topologies:
  1. Uncoordinated co-location on a shared generative H100 (no chunked prefill)
  2. Co-location on a shared generative H100 with chunked prefill (2,048-token chunks)
  3. Hardware-isolated NVIDIA MIG partition (H100 1g.10gb / 2g.20gb slice)
  4. Dedicated small-GPU pool (L4 24 GB or L40S 48 GB) or CPU ONNX INT8 tier

Extends Frameworks 4, 5, and 7 to non-generative retrieval and multimodal pools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from shlh.poolserve.embeddings import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    HardwareProfile,
)
from shlh.poolserve.reranker import RerankerModelSpec, rerank_latency


@dataclass(frozen=True)
class GenerativeInterferenceProfile:
    """Traffic parameters of a co-located generative LLM sharing the same GPU."""

    name: str
    prefill_arrival_rps: float
    mean_prefill_tokens: int
    prefill_burst_ms: float  # Duration one unchunked generative prefill saturates SMs
    chunked_prefill_ms: float  # Duration of one chunked prefill step (e.g. 2,048 tokens)
    active_decode_duty_cycle: float  # Fraction of non-prefill time running decode kernels
    bandwidth_contention_factor: float  # Slowdown multiplier on co-located kernels during decode
    gen_vram_footprint_gb: float  # Weights + KV cache pool reserved by generative engine


@dataclass(frozen=True)
class ColocationSimResult:
    """Tail-latency, SLA compliance, VRAM headroom, and monthly TCO for one topology."""

    topology: str
    isolation_class: Literal["shared_cuda", "mig_hardware", "dedicated_gpu", "dedicated_cpu"]
    num_retrieval_requests: int
    isolated_service_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    sla_target_ms: float
    sla_violation_rate: float
    vram_headroom_gib: float
    oom_risk: bool
    incremental_monthly_usd: float
    incremental_monthly_inr: float
    verdict: str


def simulate_colocation_interference(
    reranker: RerankerModelSpec,
    retrieval_hw: HardwareProfile,
    retrieval_rps: float,
    top_k: int,
    query_tokens: int,
    doc_tokens: int,
    sla_target_ms: float,
    topology_name: str,
    isolation_class: Literal["shared_cuda", "mig_hardware", "dedicated_gpu", "dedicated_cpu"],
    gen_interference: GenerativeInterferenceProfile | None = None,
    use_chunked_prefill: bool = False,
    incremental_monthly_usd: float = 0.0,
    inr_per_usd: float = 90.0,
    num_requests: int = 2500,
    seed: int = 20261244,
    retrieval_vram_gb: float = 3.2,
) -> ColocationSimResult:
    """Discrete-event simulation of retrieval reranker tail latency under GPU contention.

    When ``isolation_class == "shared_cuda"`` and ``gen_interference`` is provided,
    generative prefill bursts act as non-preemptive high-priority CUDA stream blocks
    that stall co-located reranker kernels until the prefill block completes, while
    ongoing decode steps inflate memory-bound execution time by
    ``bandwidth_contention_factor``. Hardware-isolated topologies (MIG, dedicated GPU,
    dedicated CPU) experience zero cross-workload SM/HBM interference.
    """
    if retrieval_rps <= 0 or num_requests <= 0 or sla_target_ms <= 0:
        raise ValueError("retrieval_rps, num_requests, and sla_target_ms must be positive")

    rng = np.random.default_rng(seed)
    base_res = rerank_latency(reranker, retrieval_hw, top_k, query_tokens, doc_tokens)
    base_service_ms = base_res.total_rerank_ms

    # Generate Poisson retrieval request arrival times (ms)
    inter_ms = rng.exponential(scale=1_000.0 / retrieval_rps, size=num_requests)
    arrivals_ms = np.cumsum(inter_ms)
    horizon_ms = float(arrivals_ms[-1]) + 5_000.0

    # Generate generative prefill blocking intervals if co-located on a shared CUDA context
    prefill_starts: np.ndarray
    prefill_ends: np.ndarray
    if isolation_class == "shared_cuda" and gen_interference is not None:
        if use_chunked_prefill:
            # Chunked prefill splits each long prompt into N_chunks smaller bursts spaced across decode steps
            chunks_per_req = max(1, int(round(gen_interference.prefill_burst_ms / gen_interference.chunked_prefill_ms)))
            eff_rate_rps = gen_interference.prefill_arrival_rps * chunks_per_req
            burst_mean_ms = gen_interference.chunked_prefill_ms
        else:
            eff_rate_rps = gen_interference.prefill_arrival_rps
            burst_mean_ms = gen_interference.prefill_burst_ms

        n_gen_est = max(10, int(eff_rate_rps * (horizon_ms / 1_000.0) * 1.4))
        gen_inter = rng.exponential(scale=1_000.0 / eff_rate_rps, size=n_gen_est)
        raw_starts = np.cumsum(gen_inter)
        raw_starts = raw_starts[raw_starts < horizon_ms]
        # Log-normal jitter around burst mean (sigma=0.35 reflects prompt-length variance)
        durations = rng.lognormal(
            mean=np.log(burst_mean_ms) - 0.5 * (0.35**2),
            sigma=0.35,
            size=raw_starts.size,
        )
        # Merge overlapping generative prefill bursts on the GPU compute queue
        merged_s: list[float] = []
        merged_e: list[float] = []
        for s_val, d_val in zip(raw_starts, durations):
            s_f = float(s_val)
            e_f = s_f + float(d_val)
            if merged_e and s_f <= merged_e[-1]:
                merged_e[-1] = max(merged_e[-1], e_f)
            else:
                merged_s.append(s_f)
                merged_e.append(e_f)
        prefill_starts = np.asarray(merged_s, dtype=np.float64)
        prefill_ends = np.asarray(merged_e, dtype=np.float64)
    else:
        prefill_starts = np.empty(0, dtype=np.float64)
        prefill_ends = np.empty(0, dtype=np.float64)

    # Simulate single-worker retrieval queue subject to generative CUDA stream contention
    latencies_ms = np.empty(num_requests, dtype=np.float64)
    worker_free_ms = 0.0
    p_idx = 0
    n_prefills = prefill_starts.size

    for i in range(num_requests):
        arr = float(arrivals_ms[i])
        start = max(arr, worker_free_ms)

        # Advance prefill cursor to first interval that ends after `start`
        while p_idx < n_prefills and prefill_ends[p_idx] <= start:
            p_idx += 1

        # Service time with modest kernel jitter (+ decode HBM contention if co-located)
        jitter = float(rng.normal(loc=1.0, scale=0.04))
        jitter = max(0.88, min(1.18, jitter))
        service_ms = base_service_ms * jitter

        if isolation_class == "shared_cuda" and gen_interference is not None:
            # Ongoing autoregressive decode steals HBM bandwidth and L2 cache lines
            if rng.random() < gen_interference.active_decode_duty_cycle:
                service_ms *= gen_interference.bandwidth_contention_factor

            # Execute retrieval micro-batches around non-preemptive generative prefill bursts
            # If a prefill burst is active at `start`, the retrieval kernel blocks until it finishes;
            # if a prefill burst begins during the retrieval pass, CUDA stream contention stalls completion.
            remaining_work = service_ms
            cur = start
            scan = p_idx
            while remaining_work > 1e-9:
                if scan < n_prefills and prefill_starts[scan] <= cur < prefill_ends[scan]:
                    cur = float(prefill_ends[scan])
                    scan += 1
                    continue
                next_block = float(prefill_starts[scan]) if scan < n_prefills else float("inf")
                if cur + remaining_work <= next_block:
                    cur += remaining_work
                    remaining_work = 0.0
                else:
                    # Complete the portion before the generative prefill burst, then stall
                    done_before = max(0.0, next_block - cur)
                    remaining_work -= done_before
                    cur = float(prefill_ends[scan])
                    scan += 1
            finish = cur
        else:
            finish = start + service_ms

        latencies_ms[i] = finish - arr
        worker_free_ms = finish

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    p99 = float(np.percentile(latencies_ms, 99))
    max_lat = float(np.max(latencies_ms))
    violation_rate = float(np.mean(latencies_ms > sla_target_ms))

    # VRAM headroom check (explicit decimal GB -> binary GiB conversion)
    used_gb = retrieval_vram_gb + (
        gen_interference.gen_vram_footprint_gb
        if (isolation_class == "shared_cuda" and gen_interference is not None)
        else 0.0
    )
    headroom_gb = retrieval_hw.vram_gb - used_gb
    headroom_gib = (headroom_gb * BYTES_PER_GB) / BYTES_PER_GIB
    oom_risk = headroom_gib < 4.0

    if oom_risk:
        verdict = "REJECT: OOM / VRAM headroom < 4 GiB"
    elif p99 > sla_target_ms:
        verdict = f"FAIL SLA: p99 {p99:.1f} ms > {sla_target_ms:.0f} ms target"
    elif violation_rate > 0.01:
        verdict = f"MARGINAL: {violation_rate * 100:.2f}% SLA violations"
    else:
        verdict = "PASS: deterministic SLA met"

    return ColocationSimResult(
        topology=topology_name,
        isolation_class=isolation_class,
        num_retrieval_requests=num_requests,
        isolated_service_ms=base_service_ms,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        max_latency_ms=max_lat,
        sla_target_ms=sla_target_ms,
        sla_violation_rate=violation_rate,
        vram_headroom_gib=headroom_gib,
        oom_risk=oom_risk,
        incremental_monthly_usd=incremental_monthly_usd,
        incremental_monthly_inr=incremental_monthly_usd * inr_per_usd,
        verdict=verdict,
    )
