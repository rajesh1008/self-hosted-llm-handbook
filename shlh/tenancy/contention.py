"""Noisy-neighbour multi-resource contention model and fair-share Deficit Round-Robin
(DRR) discrete-event LLM scheduler simulator.

Simulates HBM capacity pressure, HBM bandwidth contention, GPU prefill head-of-line
blocking, PCIe LoRA swap stalls, and NIC egress pressure across competing tenants.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Mapping, Sequence


class SchedulingPolicy(str, Enum):
    """Queueing and admission disciplines evaluated against noisy-neighbour bursts."""

    FIFO = "fifo"
    STRICT_PRIORITY = "strict_priority"
    TOKEN_DRR = "token_drr"


@dataclass(frozen=True)
class TenantWorkloadSpec:
    """Synthetic traffic and SLO profile for one tenant sharing an inference pool."""

    tenant_id: str
    priority_class: str  # "tenant-critical", "tenant-standard", "tenant-batch"
    priority_rank: int  # 0 = highest, 2 = lowest
    drr_weight: float  # Relative token quantum weight for Token-DRR
    hbm_quota_fraction: float  # Soft/hard HBM KV-cache share in [0, 1]
    base_rps: float
    burst_rps: float
    prompt_tokens_mean: int
    output_tokens_mean: int
    ttft_slo_ms: float
    lora_miss_prob: float = 0.05


@dataclass(frozen=True)
class SimulatedRequest:
    """Single deterministic synthetic request entering the multi-tenant pool."""

    req_id: int
    tenant_id: str
    priority_rank: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    service_prefill_ms: float
    lora_swap_ms: float
    kv_tokens_peak: int
    ttft_slo_ms: float


@dataclass(frozen=True)
class TenantSimulationMetrics:
    """Per-tenant latency, fairness, SLO attainment, and preemption metrics."""

    tenant_id: str
    priority_class: str
    requests_submitted: int
    requests_completed: int
    requests_shed: int
    tokens_served: int
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    max_ttft_ms: float
    slo_attainment_pct: float
    kv_preemptions: int
    max_starvation_gap_ms: float


@dataclass(frozen=True)
class ContentionSimulationSummary:
    """Aggregated outcome for a scheduling policy under noisy-neighbour burst."""

    policy: str
    horizon_s: float
    burst_window_s: tuple[float, float]
    total_requests: int
    total_shed: int
    jains_fairness_throughput: float
    jains_fairness_slo: float
    per_tenant: dict[str, TenantSimulationMetrics]
    window_p95_ttft_ms: dict[str, dict[str, float]]  # tenant_id -> {"pre_burst", "burst", "post_burst"}


@dataclass(frozen=True)
class ResourceContentionBreakdown:
    """Analytical five-axis contention metrics on a shared GPU node."""

    hbm_capacity_utilisation_pct: float
    hbm_bw_decode_slowdown_factor: float
    prefill_hol_block_ms: float
    pcie_lora_swap_stall_ms: float
    nic_egress_utilisation_pct: float
    dominant_bottleneck: str


def analyze_five_axis_contention(
    active_kv_tokens: int,
    kv_capacity_tokens: int,
    active_decode_batch: int,
    mean_seq_len_tokens: int,
    kv_bytes_per_token: int = 131_072,
    hbm_bw_gb_per_s: float = 2_400.0,
    model_weights_gb: float = 32.0,
    noisy_prefill_tokens: int = 24_000,
    prefill_tok_per_s: float = 22_000.0,
    lora_adapter_mb: float = 256.0,
    concurrent_lora_swaps: int = 4,
    pcie_eff_gb_per_s: float = 48.0,
    concurrent_streams: int = 120,
    stream_tok_per_s: float = 65.0,
    bytes_per_sse_token: int = 180,
    nic_gbps: float = 25.0,
) -> ResourceContentionBreakdown:
    """Compute analytical contention pressure across all five physical axes:
    HBM capacity, HBM bandwidth, GPU prefill compute, PCIe bus, and NIC egress.
    """
    if kv_capacity_tokens <= 0 or hbm_bw_gb_per_s <= 0 or prefill_tok_per_s <= 0:
        raise ValueError("capacities and rates must be positive")

    # 1. HBM capacity utilisation (%)
    hbm_cap_pct = (active_kv_tokens / kv_capacity_tokens) * 100.0

    # 2. HBM bandwidth decode slowdown vs single-sequence decode
    # Single step reads model weights + batch KV cache
    solo_bytes_gb = model_weights_gb + (mean_seq_len_tokens * kv_bytes_per_token) / 1e9
    batch_bytes_gb = model_weights_gb + (active_decode_batch * mean_seq_len_tokens * kv_bytes_per_token) / 1e9
    solo_step_ms = (solo_bytes_gb / hbm_bw_gb_per_s) * 1_000.0
    batch_step_ms = (batch_bytes_gb / hbm_bw_gb_per_s) * 1_000.0
    bw_slowdown = batch_step_ms / solo_step_ms

    # 3. GPU compute head-of-line blocking from a noisy uncached prefill
    prefill_hol_ms = (noisy_prefill_tokens / prefill_tok_per_s + 4.0e-10 * (noisy_prefill_tokens ** 2)) * 1_000.0

    # 4. PCIe bus stall when multiple LoRA adapters swap concurrently
    total_lora_gb = (lora_adapter_mb * concurrent_lora_swaps) / 1_000.0
    pcie_stall_ms = (total_lora_gb / pcie_eff_gb_per_s) * 1_000.0

    # 5. NIC egress utilisation (%) for SSE streaming (decimal Gbps = 10^9 bits/s)
    egress_bps = concurrent_streams * stream_tok_per_s * bytes_per_sse_token * 8.0
    nic_util_pct = (egress_bps / (nic_gbps * 1e9)) * 100.0

    # Identify dominant bottleneck
    scores = {
        "hbm_capacity": hbm_cap_pct / 85.0,
        "gpu_compute_hol": prefill_hol_ms / 500.0,
        "hbm_bandwidth": (bw_slowdown - 1.0) / 0.5,
        "pcie_lora_bus": pcie_stall_ms / 50.0,
        "nic_egress": nic_util_pct / 80.0,
    }
    dominant = max(scores, key=lambda k: scores[k])

    return ResourceContentionBreakdown(
        hbm_capacity_utilisation_pct=round(hbm_cap_pct, 2),
        hbm_bw_decode_slowdown_factor=round(bw_slowdown, 4),
        prefill_hol_block_ms=round(prefill_hol_ms, 2),
        pcie_lora_swap_stall_ms=round(pcie_stall_ms, 2),
        nic_egress_utilisation_pct=round(nic_util_pct, 4),
        dominant_bottleneck=dominant,
    )


def jains_fairness_index(values: Sequence[float]) -> float:
    """Compute Jain's fairness index J(x) = (sum x_i)^2 / (n * sum x_i^2) in [1/n, 1]."""
    n = len(values)
    if n == 0:
        return 1.0
    s1 = sum(values)
    s2 = sum(v * v for v in values)
    if s2 == 0.0:
        return 1.0
    return (s1 * s1) / (n * s2)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def generate_multi_tenant_trace(
    tenants: Sequence[TenantWorkloadSpec],
    horizon_s: float = 60.0,
    burst_window_s: tuple[float, float] = (18.0, 38.0),
    prefill_tok_per_s: float = 22_000.0,
    lora_swap_ms: float = 120.0,
    seed: int = 20270502,
) -> list[SimulatedRequest]:
    """Generate a deterministic Poisson multi-tenant arrival trace with a noisy-neighbour burst."""
    rng = random.Random(seed)
    requests: list[SimulatedRequest] = []
    b_start, b_end = burst_window_s

    for spec in tenants:
        t = 0.0
        while t < horizon_s:
            rate = spec.burst_rps if (b_start <= t < b_end) else spec.base_rps
            if rate <= 0:
                t = b_start if t < b_start else horizon_s
                continue
            dt = rng.expovariate(rate)
            t += dt
            if t >= horizon_s:
                break
            # Mild lognormal spread around mean prompt & output lengths
            p_tok = max(64, int(round(spec.prompt_tokens_mean * rng.uniform(0.75, 1.30))))
            o_tok = max(16, int(round(spec.output_tokens_mean * rng.uniform(0.75, 1.25))))
            prefill_ms = (p_tok / prefill_tok_per_s + 4.0e-10 * (p_tok ** 2)) * 1_000.0 + 18.0
            swap_ms = lora_swap_ms if rng.random() < spec.lora_miss_prob else 0.0
            requests.append(
                SimulatedRequest(
                    req_id=0,
                    tenant_id=spec.tenant_id,
                    priority_rank=spec.priority_rank,
                    arrival_ms=t * 1_000.0,
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    service_prefill_ms=prefill_ms,
                    lora_swap_ms=swap_ms,
                    kv_tokens_peak=p_tok + o_tok,
                    ttft_slo_ms=spec.ttft_slo_ms,
                )
            )

    requests.sort(key=lambda r: (r.arrival_ms, r.priority_rank, r.tenant_id))
    return [
        SimulatedRequest(
            req_id=idx,
            tenant_id=r.tenant_id,
            priority_rank=r.priority_rank,
            arrival_ms=r.arrival_ms,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            service_prefill_ms=r.service_prefill_ms,
            lora_swap_ms=r.lora_swap_ms,
            kv_tokens_peak=r.kv_tokens_peak,
            ttft_slo_ms=r.ttft_slo_ms,
        )
        for idx, r in enumerate(requests)
    ]


def simulate_noisy_neighbour(
    tenants: Sequence[TenantWorkloadSpec],
    policy: SchedulingPolicy,
    horizon_s: float = 60.0,
    burst_window_s: tuple[float, float] = (18.0, 38.0),
    num_replicas: int = 2,
    replica_kv_capacity_tokens: int = 120_000,
    prefill_tok_per_s: float = 22_000.0,
    base_drr_quantum_tokens: float = 6_000.0,
    max_queue_wait_shed_ms: float = 2_500.0,
    seed: int = 20270502,
) -> ContentionSimulationSummary:
    """Simulate multi-tenant execution under FIFO, Strict Priority, or Token-Weighted DRR.

    Models:
      - Multi-replica prefill engines (``num_replicas`` workers).
      - Per-replica KV-cache capacity pressure: when total active KV exceeds capacity,
        FIFO/Strict Priority trigger KV preemption recomputation penalties on lowest-priority
        or oldest active requests; Token-DRR enforces per-tenant HBM quota admission and
        sheds excess low-priority batch overload once queue backlog exceeds its cap.
      - Token-Weighted Deficit Round-Robin (DRR): each active tenant accumulates deficit
        proportional to ``drr_weight * base_drr_quantum_tokens`` and pays ``prompt_tokens``
        when dispatched, preventing massive 20k-token prompts from monopolising scheduling turns.
    """
    if num_replicas <= 0:
        raise ValueError("num_replicas must be positive")
    trace = generate_multi_tenant_trace(
        tenants=tenants,
        horizon_s=horizon_s,
        burst_window_s=burst_window_s,
        prefill_tok_per_s=prefill_tok_per_s,
        seed=seed,
    )
    spec_by_id: dict[str, TenantWorkloadSpec] = {t.tenant_id: t for t in tenants}
    tenant_ids = [t.tenant_id for t in tenants]

    # Per-tenant waiting queues
    queues: dict[str, deque[SimulatedRequest]] = {tid: deque() for tid in tenant_ids}
    fifo_queue: deque[SimulatedRequest] = deque()

    # Worker state: next free time (ms) and active decode KV holds [(release_ms, tenant_id, kv_tokens)]
    worker_free_ms: list[float] = [0.0 for _ in range(num_replicas)]
    active_kv: list[tuple[float, str, int]] = []  # (release_time_ms, tenant_id, kv_tokens)
    total_kv_cap = num_replicas * replica_kv_capacity_tokens

    # DRR state
    deficits: dict[str, float] = {tid: 0.0 for tid in tenant_ids}
    rr_order: list[str] = list(tenant_ids)
    rr_cursor = 0

    # Metrics tracking
    ttfts: dict[str, list[float]] = {tid: [] for tid in tenant_ids}
    window_ttfts: dict[str, dict[str, list[float]]] = {
        tid: {"pre_burst": [], "burst": [], "post_burst": []} for tid in tenant_ids
    }
    completion_times: dict[str, list[float]] = {tid: [] for tid in tenant_ids}
    submitted: dict[str, int] = {tid: 0 for tid in tenant_ids}
    shed: dict[str, int] = {tid: 0 for tid in tenant_ids}
    tokens_served: dict[str, int] = {tid: 0 for tid in tenant_ids}
    preemptions: dict[str, int] = {tid: 0 for tid in tenant_ids}

    for r in trace:
        submitted[r.tenant_id] += 1

    trace_idx = 0
    n_trace = len(trace)
    b_start_ms, b_end_ms = burst_window_s[0] * 1_000.0, burst_window_s[1] * 1_000.0

    def _prune_kv(now_ms: float) -> None:
        nonlocal active_kv
        active_kv = [item for item in active_kv if item[0] > now_ms]

    def _active_kv_usage() -> tuple[int, dict[str, int]]:
        total = 0
        by_t: dict[str, int] = {tid: 0 for tid in tenant_ids}
        for _rel, tid, kv in active_kv:
            total += kv
            by_t[tid] += kv
        return total, by_t

    def _has_queued() -> bool:
        if policy == SchedulingPolicy.FIFO:
            return len(fifo_queue) > 0
        return any(len(q) > 0 for q in queues.values())

    def _enqueue_up_to(now_ms: float) -> None:
        nonlocal trace_idx
        while trace_idx < n_trace and trace[trace_idx].arrival_ms <= now_ms:
            req = trace[trace_idx]
            trace_idx += 1
            if policy == SchedulingPolicy.FIFO:
                fifo_queue.append(req)
            else:
                queues[req.tenant_id].append(req)

    def _pick_next(now_ms: float) -> SimulatedRequest | None:
        nonlocal rr_cursor
        if policy == SchedulingPolicy.FIFO:
            return fifo_queue.popleft() if fifo_queue else None

        if policy == SchedulingPolicy.STRICT_PRIORITY:
            # Always pick highest priority (lowest priority_rank), oldest arrival tie-break
            best_tid: str | None = None
            best_key: tuple[int, float] | None = None
            for tid, q in queues.items():
                if q:
                    cand = q[0]
                    k = (cand.priority_rank, cand.arrival_ms)
                    if best_key is None or k < best_key:
                        best_key = k
                        best_tid = tid
            return queues[best_tid].popleft() if best_tid is not None else None

        # TOKEN_DRR: Hierarchical Token-Weighted Deficit Round-Robin with
        # capped deficits, per-tenant HBM quota enforcement, and batch overload shedding.
        # 1. Admission/queue shedding for lowest-priority batch tier when backlog exceeds budget
        for tid in tenant_ids:
            spec = spec_by_id[tid]
            if spec.priority_rank >= 2:
                q = queues[tid]
                while q and (now_ms - q[0].arrival_ms) > max_queue_wait_shed_ms:
                    q.popleft()
                    shed[tid] += 1
                # Also shed excess tail if batch queue depth exceeds 2 concurrent requests
                # while higher-priority interactive/standard tenants are waiting
                higher_waiting = any(
                    len(queues[other]) > 0 for other in tenant_ids if spec_by_id[other].priority_rank < 2
                )
                if higher_waiting:
                    while len(q) > 2:
                        q.pop()
                        shed[tid] += 1

        # 2. Check HBM per-tenant usage for soft/hard quota enforcement
        total_kv, by_t_kv = _active_kv_usage()

        # 3. Reset deficit for empty queues (classic DRR invariant: no deficit hoarding)
        for tid in rr_order:
            if not queues[tid]:
                deficits[tid] = 0.0

        non_empty = [tid for tid in rr_order if queues[tid]]
        if not non_empty:
            return None

        # 4. Enforce per-tenant HBM quota and batch concurrency guard on batch tiers
        #    so massive 16k-token batch prefills cannot occupy all replicas simultaneously
        #    or push interactive KV blocks into preemption.
        eligible: list[str] = []
        active_batch_kv = sum(by_t_kv[t] for t in tenant_ids if spec_by_id[t].priority_rank >= 2)
        for tid in non_empty:
            spec = spec_by_id[tid]
            head = queues[tid][0]
            tenant_cap = int(total_kv_cap * spec.hbm_quota_fraction)
            if spec.priority_rank >= 2:
                if (by_t_kv[tid] + head.kv_tokens_peak) > tenant_cap and total_kv > int(0.60 * total_kv_cap):
                    continue
                if active_batch_kv > tenant_cap:
                    continue
            eligible.append(tid)

        if not eligible:
            # All waiting tenants are batch tenants over HBM quota; shed stale head or dispatch oldest
            chosen = min(non_empty, key=lambda t: queues[t][0].arrival_ms)
            return queues[chosen].popleft()

        for _round in range(25):
            for step in range(len(rr_order)):
                idx = (rr_cursor + step) % len(rr_order)
                tid = rr_order[idx]
                if tid not in eligible or not queues[tid]:
                    continue
                head = queues[tid][0]
                if deficits[tid] >= head.prompt_tokens:
                    deficits[tid] -= head.prompt_tokens
                    popped = queues[tid].popleft()
                    # True DRR invariant: stay on tid if it still has queued work and enough deficit
                    if not queues[tid] or deficits[tid] < queues[tid][0].prompt_tokens:
                        rr_cursor = (idx + 1) % len(rr_order)
                    else:
                        rr_cursor = idx
                    return popped
            # Top up deficits for eligible queues, capped so idle/batch flows cannot hoard credit
            for tid in eligible:
                spec = spec_by_id[tid]
                inc = spec.drr_weight * base_drr_quantum_tokens
                max_cap = max(inc * 1.5, float(queues[tid][0].prompt_tokens))
                deficits[tid] = min(max_cap, deficits[tid] + inc)

        eligible.sort(key=lambda t: (spec_by_id[t].priority_rank, queues[t][0].arrival_ms))
        return queues[eligible[0]].popleft()

    while trace_idx < n_trace or _has_queued():
        # Find earliest free worker
        w_idx = min(range(num_replicas), key=lambda i: worker_free_ms[i])
        now_ms = worker_free_ms[w_idx]

        _enqueue_up_to(now_ms)
        if not _has_queued():
            if trace_idx < n_trace:
                # Jump clock to next arrival
                next_arr = trace[trace_idx].arrival_ms
                worker_free_ms[w_idx] = max(worker_free_ms[w_idx], next_arr)
                now_ms = worker_free_ms[w_idx]
                _enqueue_up_to(now_ms)
            else:
                break

        _prune_kv(now_ms)
        req = _pick_next(now_ms)
        if req is None:
            # All queued requests were shed
            continue

        total_kv, _ = _active_kv_usage()
        # HBM capacity pressure check: if admitting this request overflows HBM, apply preemption penalty
        preempt_penalty_ms = 0.0
        if total_kv + req.kv_tokens_peak > total_kv_cap:
            preemptions[req.tenant_id] += 1
            # Re-prefill / swap stall proportional to overflow pressure
            preempt_penalty_ms = 140.0 if policy != SchedulingPolicy.TOKEN_DRR else 35.0

        # HBM bandwidth contention slowdown proportional to pool KV occupancy
        kv_util = min(1.2, total_kv / total_kv_cap)
        bw_factor = 1.0 + 0.35 * kv_util

        queue_wait_ms = max(0.0, now_ms - req.arrival_ms)
        exec_prefill_ms = (req.service_prefill_ms * bw_factor) + req.lora_swap_ms + preempt_penalty_ms
        ttft_ms = queue_wait_ms + exec_prefill_ms

        # Worker finishes prefill chunk + small decode dispatch slice (~15 ms per 100 output tokens)
        decode_hold_ms = (req.output_tokens / 55.0) * 1_000.0 * bw_factor
        worker_free_ms[w_idx] = now_ms + exec_prefill_ms
        active_kv.append((now_ms + exec_prefill_ms + decode_hold_ms, req.tenant_id, req.kv_tokens_peak))

        ttfts[req.tenant_id].append(ttft_ms)
        completion_times[req.tenant_id].append(now_ms + exec_prefill_ms)
        tokens_served[req.tenant_id] += req.prompt_tokens + req.output_tokens

        if req.arrival_ms < b_start_ms:
            window_ttfts[req.tenant_id]["pre_burst"].append(ttft_ms)
        elif req.arrival_ms < b_end_ms:
            window_ttfts[req.tenant_id]["burst"].append(ttft_ms)
        else:
            window_ttfts[req.tenant_id]["post_burst"].append(ttft_ms)

    per_tenant: dict[str, TenantSimulationMetrics] = {}
    window_p95: dict[str, dict[str, float]] = {}
    norm_throughputs: list[float] = []
    slo_rates: list[float] = []

    for spec in tenants:
        tid = spec.tenant_id
        vals = sorted(ttfts[tid])
        comp = len(vals)
        slo_hits = sum(1 for v in vals if v <= spec.ttft_slo_ms)
        slo_pct = (slo_hits / submitted[tid] * 100.0) if submitted[tid] > 0 else 100.0
        slo_rates.append(slo_pct / 100.0)

        # Normalise tokens served by tenant weight for weighted Jain's fairness
        norm_throughputs.append(tokens_served[tid] / max(spec.drr_weight, 1e-6))

        # Max inter-completion starvation gap during burst window
        burst_comps = sorted(c for c in completion_times[tid] if b_start_ms <= c <= b_end_ms)
        if len(burst_comps) >= 2:
            gaps = [burst_comps[i + 1] - burst_comps[i] for i in range(len(burst_comps) - 1)]
            gaps.append(burst_comps[0] - b_start_ms)
            gaps.append(b_end_ms - burst_comps[-1])
            max_gap = max(gaps)
        elif len(burst_comps) == 1:
            max_gap = max(burst_comps[0] - b_start_ms, b_end_ms - burst_comps[0])
        else:
            max_gap = b_end_ms - b_start_ms

        per_tenant[tid] = TenantSimulationMetrics(
            tenant_id=tid,
            priority_class=spec.priority_class,
            requests_submitted=submitted[tid],
            requests_completed=comp,
            requests_shed=shed[tid],
            tokens_served=tokens_served[tid],
            p50_ttft_ms=round(_percentile(vals, 0.50), 2),
            p95_ttft_ms=round(_percentile(vals, 0.95), 2),
            p99_ttft_ms=round(_percentile(vals, 0.99), 2),
            max_ttft_ms=round(vals[-1] if vals else 0.0, 2),
            slo_attainment_pct=round(slo_pct, 2),
            kv_preemptions=preemptions[tid],
            max_starvation_gap_ms=round(max_gap, 2),
        )
        window_p95[tid] = {
            w: round(_percentile(sorted(w_vals), 0.95), 2)
            for w, w_vals in window_ttfts[tid].items()
        }

    return ContentionSimulationSummary(
        policy=policy.value,
        horizon_s=horizon_s,
        burst_window_s=burst_window_s,
        total_requests=n_trace,
        total_shed=sum(shed.values()),
        jains_fairness_throughput=round(jains_fairness_index(norm_throughputs), 4),
        jains_fairness_slo=round(jains_fairness_index(slo_rates), 4),
        per_tenant=per_tenant,
        window_p95_ttft_ms=window_p95,
    )
