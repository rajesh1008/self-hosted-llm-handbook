"""Discrete-event serving simulator: Aggregated FCFS vs Chunked Prefill vs Disaggregated P/D.

Simulates step-level GPU execution on identical synthetic Poisson/bursty request traces
so that co-location interference (prefill stalling decode ITL; decode starving prefill TTFT)
and disaggregated KV-transfer pipelines can be compared head-to-head on SLO-qualified goodput.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

from shlh.disagg.physics import (
    BYTES_PER_GB,
    GPUProfile,
    InterconnectSpec,
    ModelArchitecture,
    WorkloadProfile,
    decode_step_latency_ms,
    kv_transfer_latency,
    prefill_compute_time_ms,
)


@dataclass(frozen=True)
class SimRequest:
    """Single synthetic inference request in a replayable workload trace."""

    req_id: int
    arrival_ms: float
    prompt_tokens: int
    uncached_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    itl_slo_ms: float
    workload_tag: str = "default"


@dataclass
class RequestOutcome:
    """Measured latency telemetry for one completed request."""

    req_id: int
    arrival_ms: float
    first_token_ms: float
    finish_ms: float
    ttft_ms: float
    kv_xfer_ms: float
    mean_itl_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    ttft_slo_met: bool
    itl_slo_met: bool
    slo_met: bool
    output_tokens: int


@dataclass(frozen=True)
class ServingSimResult:
    """Aggregate metrics for a single serving architecture at a given arrival rate."""

    mode: str  # "AGGREGATED_FCFS" | "AGGREGATED_CHUNKED" | "DISAGGREGATED_PD"
    total_gpus: int
    num_prefill_replicas: int
    num_decode_replicas: int
    offered_rps: float
    completed_requests: int
    slo_qualified_requests: int
    slo_pass_rate: float
    goodput_rps: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    kv_xfer_p95_ms: float
    prefill_busy_frac: float
    decode_busy_frac: float
    cost_per_million_slo_output_tokens_usd: float


def percentile(values: List[float], pct: float) -> float:
    """Linear-interpolated percentile helper (no external dependency required)."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(k))
    hi = min(len(xs) - 1, lo + 1)
    frac = k - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


def generate_request_trace(
    workload: WorkloadProfile,
    offered_rps: float,
    num_requests: int = 240,
    seed: int = 20261203,
    burst_prob: float = 0.15,
    burst_prompt_multiplier: float = 2.2,
) -> List[SimRequest]:
    """Generate a deterministic Poisson request trace with occasional long-context bursts."""
    if offered_rps <= 0:
        raise ValueError("offered_rps must be positive")
    if num_requests <= 0:
        raise ValueError("num_requests must be positive")

    rng = random.Random(seed)
    t_ms = 0.0
    trace: List[SimRequest] = []
    mean_interarrival_ms = 1_000.0 / offered_rps

    for i in range(num_requests):
        # Exponential inter-arrival times
        dt = rng.expovariate(1.0 / mean_interarrival_ms)
        t_ms += dt

        # Log-normal jitter around mean prompt and output lengths, plus long-prompt burst tail
        p_mult = rng.lognormvariate(0.0, 0.22)
        if rng.random() < burst_prob:
            p_mult *= burst_prompt_multiplier
        prompt_len = max(128, int(round(workload.mean_prompt_tokens * p_mult)))

        cached = 0
        if workload.cached_prefix_tokens > 0 and rng.random() < workload.prefix_hit_ratio:
            cached = min(prompt_len - 64, workload.cached_prefix_tokens)
        uncached = max(64, prompt_len - max(0, cached))

        o_mult = rng.lognormvariate(0.0, 0.25)
        out_len = max(16, int(round(workload.mean_output_tokens * o_mult)))

        trace.append(
            SimRequest(
                req_id=i,
                arrival_ms=t_ms,
                prompt_tokens=prompt_len,
                uncached_tokens=uncached,
                output_tokens=out_len,
                ttft_slo_ms=workload.ttft_slo_ms,
                itl_slo_ms=workload.itl_slo_ms,
                workload_tag=workload.name,
            )
        )
    return trace


@dataclass
class _AggActiveReq:
    req: SimRequest
    rem_prefill_tokens: int
    rem_output_tokens: int
    first_token_ms: Optional[float] = None
    last_token_ms: Optional[float] = None
    itls: List[float] = field(default_factory=list)


def _simulate_aggregated_replica(
    reqs: List[SimRequest],
    gpu: GPUProfile,
    model: ModelArchitecture,
    tp_degree: int,
    chunk_tokens: Optional[int],  # None => FCFS blocking prefill; int => chunked prefill
) -> Tuple[List[RequestOutcome], float]:
    """Step-level simulator for one co-located (aggregated) replica."""
    if not reqs:
        return [], 0.0

    weights_per_gpu_gb = (model.weight_footprint_bytes() / BYTES_PER_GB) / tp_degree
    kv_headroom_gb = max(1.0, (gpu.hbm_capacity_gb - weights_per_gpu_gb - gpu.cuda_overhead_gb) * tp_degree * 0.88)

    waiting: List[SimRequest] = sorted(reqs, key=lambda r: r.arrival_ms)
    w_idx = 0
    prefill_q: List[_AggActiveReq] = []
    decode_active: List[_AggActiveReq] = []
    outcomes: List[RequestOutcome] = []

    now_ms = waiting[0].arrival_ms
    busy_ms = 0.0
    start_ms = waiting[0].arrival_ms

    def active_kv_gb() -> float:
        total = 0.0
        for a in decode_active:
            cur_len = a.req.prompt_tokens + (a.req.output_tokens - a.rem_output_tokens)
            total += model.kv_total_bytes(cur_len) / BYTES_PER_GB
        for a in prefill_q:
            if a.rem_prefill_tokens < a.req.uncached_tokens:
                total += model.kv_total_bytes(a.req.prompt_tokens) / BYTES_PER_GB
        return total

    while w_idx < len(waiting) or prefill_q or decode_active:
        # Enqueue arrived requests
        while w_idx < len(waiting) and waiting[w_idx].arrival_ms <= now_ms + 1e-9:
            r = waiting[w_idx]
            prefill_q.append(_AggActiveReq(req=r, rem_prefill_tokens=r.uncached_tokens, rem_output_tokens=r.output_tokens))
            w_idx += 1

        if not prefill_q and not decode_active:
            now_ms = waiting[w_idx].arrival_ms
            continue

        # Check if we can admit prefill work given KV headroom
        can_admit_prefill = False
        if prefill_q:
            head = prefill_q[0]
            needed_gb = model.kv_total_bytes(head.req.prompt_tokens + head.req.output_tokens) / BYTES_PER_GB
            if not decode_active or (active_kv_gb() + needed_gb <= kv_headroom_gb):
                can_admit_prefill = True

        if chunk_tokens is None:
            # --- Mode 1: Aggregated FCFS (prefill-prioritised non-chunked) ---
            if can_admit_prefill:
                item = prefill_q.pop(0)
                p_ms = prefill_compute_time_ms(
                    model, gpu, item.rem_prefill_tokens, item.req.prompt_tokens, tp_degree
                )
                now_ms += p_ms
                busy_ms += p_ms
                item.rem_prefill_tokens = 0
                item.first_token_ms = now_ms
                item.last_token_ms = now_ms
                item.rem_output_tokens -= 1
                # Notice: all active decode_active streams just sat stalled for p_ms!
                if item.rem_output_tokens <= 0:
                    outcomes.append(_build_outcome(item, 0.0, now_ms))
                else:
                    decode_active.append(item)
            else:
                # Run one decode step across decode_active
                b = len(decode_active)
                mean_ctx = int(sum(
                    a.req.prompt_tokens + (a.req.output_tokens - a.rem_output_tokens)
                    for a in decode_active
                ) / b)
                step_ms = decode_step_latency_ms(model, gpu, b, mean_ctx, tp_degree)
                now_ms += step_ms
                busy_ms += step_ms
                still_active: List[_AggActiveReq] = []
                for a in decode_active:
                    assert a.last_token_ms is not None
                    a.itls.append(now_ms - a.last_token_ms)
                    a.last_token_ms = now_ms
                    a.rem_output_tokens -= 1
                    if a.rem_output_tokens <= 0:
                        outcomes.append(_build_outcome(a, 0.0, now_ms))
                    else:
                        still_active.append(a)
                decode_active = still_active
        else:
            # --- Mode 2: Aggregated Chunked Prefill (fused prefill chunk + decode batch) ---
            chunk_ms = 0.0
            finished_prefill_item: Optional[_AggActiveReq] = None
            if can_admit_prefill:
                head = prefill_q[0]
                take = min(chunk_tokens, head.rem_prefill_tokens)
                chunk_ms = prefill_compute_time_ms(
                    model, gpu, take, head.req.prompt_tokens, tp_degree
                )
                head.rem_prefill_tokens -= take
                if head.rem_prefill_tokens <= 0:
                    finished_prefill_item = prefill_q.pop(0)

            decode_ms = 0.0
            if decode_active:
                b = len(decode_active)
                mean_ctx = int(sum(
                    a.req.prompt_tokens + (a.req.output_tokens - a.rem_output_tokens)
                    for a in decode_active
                ) / b)
                decode_ms = decode_step_latency_ms(model, gpu, b, mean_ctx, tp_degree)

            # Coupled interference: fused chunked-prefill + decode step
            if chunk_ms > 0 and decode_ms > 0:
                step_ms = decode_ms + 0.82 * chunk_ms
            else:
                step_ms = decode_ms + chunk_ms

            now_ms += step_ms
            busy_ms += step_ms

            still_active = []
            for a in decode_active:
                assert a.last_token_ms is not None
                a.itls.append(now_ms - a.last_token_ms)
                a.last_token_ms = now_ms
                a.rem_output_tokens -= 1
                if a.rem_output_tokens <= 0:
                    outcomes.append(_build_outcome(a, 0.0, now_ms))
                else:
                    still_active.append(a)
            decode_active = still_active

            if finished_prefill_item is not None:
                finished_prefill_item.first_token_ms = now_ms
                finished_prefill_item.last_token_ms = now_ms
                finished_prefill_item.rem_output_tokens -= 1
                if finished_prefill_item.rem_output_tokens <= 0:
                    outcomes.append(_build_outcome(finished_prefill_item, 0.0, now_ms))
                else:
                    decode_active.append(finished_prefill_item)

    span_ms = max(1.0, now_ms - start_ms)
    return outcomes, min(1.0, busy_ms / span_ms)


@dataclass
class _DecodeReadyItem:
    req: SimRequest
    decode_ready_ms: float
    kv_xfer_ms: float
    first_token_ms: float


def _simulate_disaggregated_pool(
    trace: List[SimRequest],
    prefill_gpu: GPUProfile,
    decode_gpu: GPUProfile,
    model: ModelArchitecture,
    interconnect: InterconnectSpec,
    n_p: int,
    n_d: int,
    tp_p: int = 1,
    tp_d: int = 1,
    layerwise_pipelined: bool = True,
) -> Tuple[List[RequestOutcome], float, float]:
    """Discrete-event simulator for a disaggregated N_P Prefill + N_D Decode pool."""
    if not trace:
        return [], 0.0, 0.0

    # Stage 1: Prefill pool (least-loaded replica dispatch)
    p_free_ms = [0.0 for _ in range(n_p)]
    p_busy_ms = [0.0 for _ in range(n_p)]
    decode_arrivals: List[_DecodeReadyItem] = []

    for req in sorted(trace, key=lambda r: r.arrival_ms):
        # Pick prefill replica with earliest free time
        idx = min(range(n_p), key=lambda k: p_free_ms[k])
        start_p = max(req.arrival_ms, p_free_ms[idx])
        p_dur = prefill_compute_time_ms(model, prefill_gpu, req.uncached_tokens, req.prompt_tokens, tp_p)
        end_p = start_p + p_dur
        p_free_ms[idx] = end_p
        p_busy_ms[idx] += p_dur

        xfer = kv_transfer_latency(
            model=model,
            interconnect=interconnect,
            seq_len=req.prompt_tokens,
            cached_prefix_tokens=max(0, req.prompt_tokens - req.uncached_tokens),
            gpu_for_overlap=prefill_gpu,
            tp_prefill=tp_p,
        )
        eff_xfer = xfer.pipelined_exposed_ms if layerwise_pipelined else xfer.blocking_total_ms
        # First token is emitted immediately upon KV arrival at Decode replica
        first_tok_ms = end_p + eff_xfer
        decode_arrivals.append(
            _DecodeReadyItem(
                req=req,
                decode_ready_ms=first_tok_ms,
                kv_xfer_ms=eff_xfer,
                first_token_ms=first_tok_ms,
            )
        )

    # Dispatch decode-ready items across N_D decode replicas round-robin by arrival order
    decode_arrivals.sort(key=lambda x: x.decode_ready_ms)
    d_buckets: List[List[_DecodeReadyItem]] = [[] for _ in range(n_d)]
    for i, item in enumerate(decode_arrivals):
        d_buckets[i % n_d].append(item)

    weights_per_gpu_gb = (model.weight_footprint_bytes() / BYTES_PER_GB) / tp_d
    kv_headroom_gb = max(1.0, (decode_gpu.hbm_capacity_gb - weights_per_gpu_gb - decode_gpu.cuda_overhead_gb) * tp_d * 0.88)

    all_outcomes: List[RequestOutcome] = []
    d_busy_fracs: List[float] = []

    for bucket in d_buckets:
        if not bucket:
            d_busy_fracs.append(0.0)
            continue
        waiting = sorted(bucket, key=lambda x: x.decode_ready_ms)
        w_idx = 0
        # Pair of (_AggActiveReq, kv_xfer_ms)
        active: List[Tuple[_AggActiveReq, float]] = []
        pending_kv: List[_DecodeReadyItem] = []

        now_ms = waiting[0].decode_ready_ms
        start_d = now_ms
        busy_d = 0.0

        def cur_d_kv_gb() -> float:
            tot = 0.0
            for a, _ in active:
                cur_len = a.req.prompt_tokens + (a.req.output_tokens - a.rem_output_tokens)
                tot += model.kv_total_bytes(cur_len) / BYTES_PER_GB
            return tot

        while w_idx < len(waiting) or pending_kv or active:
            while w_idx < len(waiting) and waiting[w_idx].decode_ready_ms <= now_ms + 1e-9:
                pending_kv.append(waiting[w_idx])
                w_idx += 1

            # Admit pending requests if KV memory headroom permits
            admitted_next: List[_DecodeReadyItem] = []
            for item in pending_kv:
                need_gb = model.kv_total_bytes(item.req.prompt_tokens + item.req.output_tokens) / BYTES_PER_GB
                if not active or (cur_d_kv_gb() + need_gb <= kv_headroom_gb):
                    act = _AggActiveReq(
                        req=item.req,
                        rem_prefill_tokens=0,
                        rem_output_tokens=max(0, item.req.output_tokens - 1),
                        first_token_ms=max(now_ms, item.first_token_ms),
                        last_token_ms=max(now_ms, item.first_token_ms),
                    )
                    if act.rem_output_tokens <= 0:
                        all_outcomes.append(_build_outcome(act, item.kv_xfer_ms, act.first_token_ms))
                    else:
                        active.append((act, item.kv_xfer_ms))
                else:
                    admitted_next.append(item)
            pending_kv = admitted_next

            if not active:
                if w_idx < len(waiting):
                    now_ms = waiting[w_idx].decode_ready_ms
                    continue
                break

            b = len(active)
            mean_ctx = int(sum(
                a.req.prompt_tokens + (a.req.output_tokens - a.rem_output_tokens)
                for a, _ in active
            ) / b)
            step_ms = decode_step_latency_ms(model, decode_gpu, b, mean_ctx, tp_d)
            now_ms += step_ms
            busy_d += step_ms

            next_active: List[Tuple[_AggActiveReq, float]] = []
            for a, xfer_ms in active:
                assert a.last_token_ms is not None
                a.itls.append(now_ms - a.last_token_ms)
                a.last_token_ms = now_ms
                a.rem_output_tokens -= 1
                if a.rem_output_tokens <= 0:
                    all_outcomes.append(_build_outcome(a, xfer_ms, now_ms))
                else:
                    next_active.append((a, xfer_ms))
            active = next_active

        d_busy_fracs.append(min(1.0, busy_d / max(1.0, now_ms - start_d)))

    trace_span_ms = max(1.0, max(p_free_ms) - trace[0].arrival_ms)
    mean_p_busy = sum(min(1.0, b / trace_span_ms) for b in p_busy_ms) / max(1, n_p)
    mean_d_busy = sum(d_busy_fracs) / max(1, len(d_busy_fracs))
    return all_outcomes, mean_p_busy, mean_d_busy


def _build_outcome(active_req: _AggActiveReq, kv_xfer_ms: float, finish_ms: float) -> RequestOutcome:
    ft = active_req.first_token_ms if active_req.first_token_ms is not None else finish_ms
    ttft = max(0.0, ft - active_req.req.arrival_ms)
    mean_itl = (sum(active_req.itls) / len(active_req.itls)) if active_req.itls else 0.0
    p99_itl = percentile(active_req.itls, 99.0) if active_req.itls else 0.0
    max_itl = max(active_req.itls) if active_req.itls else 0.0
    ttft_ok = ttft <= active_req.req.ttft_slo_ms
    itl_ok = p99_itl <= active_req.req.itl_slo_ms
    return RequestOutcome(
        req_id=active_req.req.req_id,
        arrival_ms=active_req.req.arrival_ms,
        first_token_ms=ft,
        finish_ms=finish_ms,
        ttft_ms=ttft,
        kv_xfer_ms=kv_xfer_ms,
        mean_itl_ms=mean_itl,
        p99_itl_ms=p99_itl,
        max_itl_ms=max_itl,
        ttft_slo_met=ttft_ok,
        itl_slo_met=itl_ok,
        slo_met=ttft_ok and itl_ok,
        output_tokens=active_req.req.output_tokens,
    )


def simulate_serving_mode(
    mode: str,
    trace: List[SimRequest],
    gpu: GPUProfile,
    model: ModelArchitecture,
    total_gpus: int,
    offered_rps: float,
    interconnect: Optional[InterconnectSpec] = None,
    n_p: int = 1,
    n_d: int = 1,
    tp_degree: int = 1,
    chunk_tokens: int = 1024,
    decode_gpu: Optional[GPUProfile] = None,
    layerwise_pipelined: bool = True,
) -> ServingSimResult:
    """Run one serving mode on a fixed request trace and return aggregate SLO telemetry."""
    d_gpu = decode_gpu or gpu

    if mode in ("AGGREGATED_FCFS", "AGGREGATED_CHUNKED"):
        n_replicas = max(1, total_gpus // tp_degree)
        buckets: List[List[SimRequest]] = [[] for _ in range(n_replicas)]
        for i, r in enumerate(sorted(trace, key=lambda x: x.arrival_ms)):
            buckets[i % n_replicas].append(r)

        outcomes: List[RequestOutcome] = []
        busies: List[float] = []
        c_tok = None if mode == "AGGREGATED_FCFS" else chunk_tokens
        for bkt in buckets:
            out, bfrac = _simulate_aggregated_replica(bkt, gpu, model, tp_degree, c_tok)
            outcomes.extend(out)
            busies.append(bfrac)
        p_busy = sum(busies) / len(busies)
        d_busy = p_busy
        rep_p, rep_d = n_replicas, n_replicas
        hourly_cost = total_gpus * gpu.hourly_cost_usd
    elif mode == "DISAGGREGATED_PD":
        if interconnect is None:
            raise ValueError("DISAGGREGATED_PD requires interconnect")
        outcomes, p_busy, d_busy = _simulate_disaggregated_pool(
            trace=trace,
            prefill_gpu=gpu,
            decode_gpu=d_gpu,
            model=model,
            interconnect=interconnect,
            n_p=n_p,
            n_d=n_d,
            tp_p=tp_degree,
            tp_d=tp_degree,
            layerwise_pipelined=layerwise_pipelined,
        )
        rep_p, rep_d = n_p, n_d
        hourly_cost = (n_p * tp_degree * gpu.hourly_cost_usd) + (n_d * tp_degree * d_gpu.hourly_cost_usd)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    ttfts = [o.ttft_ms for o in outcomes]
    itls = [o.p99_itl_ms for o in outcomes]
    xfers = [o.kv_xfer_ms for o in outcomes]
    slo_ok = [o for o in outcomes if o.slo_met]
    pass_rate = len(slo_ok) / max(1, len(outcomes))

    # Effective wall-clock window from first arrival to last completion (or arrival span for goodput rate)
    arrival_span_s = max(0.1, (trace[-1].arrival_ms - trace[0].arrival_ms) / 1_000.0)
    finish_span_s = max(arrival_span_s, (max(o.finish_ms for o in outcomes) - trace[0].arrival_ms) / 1_000.0)
    goodput_rps = len(slo_ok) / finish_span_s

    slo_output_tokens = sum(o.output_tokens for o in slo_ok)
    if slo_output_tokens > 0:
        slo_tok_per_hr = (slo_output_tokens / finish_span_s) * 3_600.0
        cost_per_m_slo_tok = (hourly_cost / slo_tok_per_hr) * 1_000_000.0
    else:
        cost_per_m_slo_tok = float("inf")

    return ServingSimResult(
        mode=mode,
        total_gpus=total_gpus,
        num_prefill_replicas=rep_p,
        num_decode_replicas=rep_d,
        offered_rps=offered_rps,
        completed_requests=len(outcomes),
        slo_qualified_requests=len(slo_ok),
        slo_pass_rate=pass_rate,
        goodput_rps=goodput_rps,
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        ttft_p99_ms=percentile(ttfts, 99.0),
        itl_p50_ms=percentile(itls, 50.0),
        itl_p95_ms=percentile(itls, 95.0),
        itl_p99_ms=percentile(itls, 99.0),
        kv_xfer_p95_ms=percentile(xfers, 95.0),
        prefill_busy_frac=p_busy,
        decode_busy_frac=d_busy,
        cost_per_million_slo_output_tokens_usd=cost_per_m_slo_tok,
    )
