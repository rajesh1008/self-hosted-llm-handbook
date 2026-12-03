"""Queueing theory and discrete-event LLM serving simulator (Chapter 23).

Provides exact closed-form queueing formulae and a deterministic continuous-batching
discrete-event simulator (Tier T0 CPU, stdlib-only RNG) for LLM inference:
- Little's Law: L = lambda * W
- M/M/1 utilisation, mean wait, mean response time, and exact tail quantiles (p90/p95/p99)
- M/G/1 Pollaczek-Khinchine mean wait showing heavy-tailed service variance (Cv^2 > 1)
- M/M/c (Erlang-C) multi-replica / multi-slot pooling gains
- Continuous-batching discrete-event simulator measuring empirical TTFT, ITL, E2E,
  SLO-qualified goodput, and Little's Law consistency under Poisson arrivals and
  heavy-tailed (log-normal) prompt and output length distributions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Tuple

from shlh.roofline.model import (
    HardwareSpec,
    ServingModelSpec,
    evaluate_decode_step,
    evaluate_prefill,
)


def littles_law_concurrency(arrival_rate_rps: float, mean_latency_s: float) -> float:
    """Return mean in-flight concurrency L = lambda * W (Little's Law)."""
    if arrival_rate_rps < 0 or mean_latency_s < 0:
        raise ValueError("arrival_rate_rps and mean_latency_s must be non-negative")
    return arrival_rate_rps * mean_latency_s


@dataclass(frozen=True)
class MM1Result:
    arrival_rate_rps: float
    service_rate_rps: float
    utilisation: float
    mean_service_s: float
    mean_wait_s: float
    mean_sojourn_s: float
    mean_queue_len: float
    mean_system_len: float
    p50_sojourn_s: float
    p90_sojourn_s: float
    p95_sojourn_s: float
    p99_sojourn_s: float


def mm1_metrics(arrival_rate_rps: float, service_rate_rps: float) -> MM1Result:
    """Exact M/M/1 queue performance including exact exponential sojourn quantiles.

    In an M/M/1 queue, total sojourn time W ~ Exponential(mu - lambda), so the exact
    p-th quantile (0 < p < 1) is W_p = -ln(1 - p) / (mu * (1 - rho)).
    """
    if arrival_rate_rps < 0 or service_rate_rps <= 0:
        raise ValueError("arrival_rate_rps >= 0 and service_rate_rps > 0 required")
    rho = arrival_rate_rps / service_rate_rps
    if rho >= 1.0:
        raise ValueError(f"Unstable M/M/1 queue: utilisation rho={rho:.4f} >= 1.0")
    mean_s = 1.0 / service_rate_rps
    mean_w = 1.0 / (service_rate_rps * (1.0 - rho))
    mean_wq = rho * mean_w
    rate_eff = service_rate_rps * (1.0 - rho)
    return MM1Result(
        arrival_rate_rps=arrival_rate_rps,
        service_rate_rps=service_rate_rps,
        utilisation=rho,
        mean_service_s=mean_s,
        mean_wait_s=mean_wq,
        mean_sojourn_s=mean_w,
        mean_queue_len=arrival_rate_rps * mean_wq,
        mean_system_len=arrival_rate_rps * mean_w,
        p50_sojourn_s=-math.log(0.50) / rate_eff,
        p90_sojourn_s=-math.log(0.10) / rate_eff,
        p95_sojourn_s=-math.log(0.05) / rate_eff,
        p99_sojourn_s=-math.log(0.01) / rate_eff,
    )


@dataclass(frozen=True)
class MG1Result:
    arrival_rate_rps: float
    mean_service_s: float
    cv_squared: float
    utilisation: float
    mean_wait_s: float
    mean_sojourn_s: float
    mean_queue_len: float
    mean_system_len: float
    variance_multiplier_vs_mm1: float


def mg1_pollaczek_khinchine(
    arrival_rate_rps: float,
    mean_service_s: float,
    cv_squared: float,
) -> MG1Result:
    """Exact M/G/1 Pollaczek-Khinchine mean wait and sojourn time.

    W_q = (rho * E[S] / (2 * (1 - rho))) * (1 + C_v^2)
    where C_v^2 = Var(S) / E[S]^2 is the squared coefficient of variation.
    - C_v^2 = 0 (M/D/1 deterministic): half the wait of M/M/1
    - C_v^2 = 1 (M/M/1 exponential): exact M/M/1 wait
    - C_v^2 > 1 (heavy-tailed prompts/outputs): wait multiplies by (1 + C_v^2) / 2
    """
    if arrival_rate_rps < 0 or mean_service_s <= 0 or cv_squared < 0:
        raise ValueError("Invalid M/G/1 parameters")
    rho = arrival_rate_rps * mean_service_s
    if rho >= 1.0:
        raise ValueError(f"Unstable M/G/1 queue: utilisation rho={rho:.4f} >= 1.0")
    wq = (rho * mean_service_s / (2.0 * (1.0 - rho))) * (1.0 + cv_squared)
    w = wq + mean_service_s
    return MG1Result(
        arrival_rate_rps=arrival_rate_rps,
        mean_service_s=mean_service_s,
        cv_squared=cv_squared,
        utilisation=rho,
        mean_wait_s=wq,
        mean_sojourn_s=w,
        mean_queue_len=arrival_rate_rps * wq,
        mean_system_len=arrival_rate_rps * w,
        variance_multiplier_vs_mm1=0.5 * (1.0 + cv_squared),
    )


@dataclass(frozen=True)
class MMcResult:
    servers: int
    arrival_rate_rps: float
    per_server_rate_rps: float
    utilisation: float
    erlang_c_prob_wait: float
    mean_wait_s: float
    mean_sojourn_s: float
    p95_wait_s: float


def erlang_c_metrics(
    arrival_rate_rps: float,
    per_server_rate_rps: float,
    servers: int,
) -> MMcResult:
    """Exact M/M/c (Erlang-C) queueing metrics for a pooled replica/slot group."""
    if servers < 1 or arrival_rate_rps < 0 or per_server_rate_rps <= 0:
        raise ValueError("Invalid M/M/c parameters")
    offered_load = arrival_rate_rps / per_server_rate_rps  # a = lambda / mu
    rho = offered_load / float(servers)
    if rho >= 1.0:
        raise ValueError(f"Unstable M/M/c queue: utilisation rho={rho:.4f} >= 1.0")

    # Stable computation using log-space / iterative term ratio
    terms = [1.0]
    for k in range(1, servers):
        terms.append(terms[-1] * offered_load / float(k))
    c_term = terms[-1] * offered_load / float(servers)
    tail = c_term / (1.0 - rho)
    p0 = 1.0 / (sum(terms) + tail)
    prob_wait = tail * p0

    mean_wait = prob_wait / (servers * per_server_rate_rps * (1.0 - rho))
    mean_sojourn = mean_wait + (1.0 / per_server_rate_rps)
    # Exact wait-time tail P(W_q > t) = C(c,a) * exp(-c * mu * (1 - rho) * t)
    if prob_wait <= 0.05:
        p95_wait = 0.0
    else:
        p95_wait = math.log(prob_wait / 0.05) / (servers * per_server_rate_rps * (1.0 - rho))

    return MMcResult(
        servers=servers,
        arrival_rate_rps=arrival_rate_rps,
        per_server_rate_rps=per_server_rate_rps,
        utilisation=rho,
        erlang_c_prob_wait=prob_wait,
        mean_wait_s=mean_wait,
        mean_sojourn_s=mean_sojourn,
        p95_wait_s=p95_wait,
    )


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _sample_lognormal_int(rng: random.Random, mean: float, cv: float, minimum: int, maximum: int) -> int:
    if cv <= 1e-6:
        return max(minimum, min(maximum, int(round(mean))))
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    val = rng.lognormvariate(mu, sigma)
    return max(minimum, min(maximum, int(round(val))))


@dataclass(frozen=True)
class SimulationSummary:
    """Output of the continuous-batching discrete-event replica simulator."""

    arrival_rate_rps: float
    num_requests: int
    completed_requests: int
    slo_met_requests: int
    raw_throughput_rps: float
    raw_output_tok_per_s: float
    goodput_rps: float
    goodput_output_tok_per_s: float
    slo_attainment_pct: float
    mean_queue_wait_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p50_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    p50_e2e_s: float
    p95_e2e_s: float
    p99_e2e_s: float
    mean_active_batch: float
    max_active_batch: int
    busy_utilisation: float
    littles_law_observed_l: float
    littles_law_predicted_l: float
    littles_law_rel_error_pct: float
    effective_cv_squared_service: float


def simulate_continuous_batching(
    model: ServingModelSpec,
    hw: HardwareSpec,
    arrival_rate_rps: float,
    mean_prompt_tokens: int,
    mean_output_tokens: int,
    max_batch_size: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    slo_e2e_s: Optional[float] = None,
    num_requests: int = 400,
    warmup_requests: int = 50,
    prompt_cv: float = 0.5,
    output_cv: float = 0.8,
    cached_prefix_fraction: float = 0.0,
    chunk_size: Optional[int] = None,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    seed: int = 20261203,
) -> SimulationSummary:
    """Discrete-event simulator of a single continuous-batching LLM replica.

    Models:
    - Poisson arrivals at rate `arrival_rate_rps`
    - Log-normal prompt and output lengths with controlled CV (heavy-tailed variance)
    - Admission cap `max_batch_size` (derived from Framework 4 KV memory budget)
    - Roofline prefill (isolated or chunked with `chunk_size`) and roofline decode steps
    - Exact per-request TTFT, mean ITL, E2E latency, and SLO attainment -> Goodput
    """
    if arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive")
    if max_batch_size < 1 or num_requests < 10:
        raise ValueError("max_batch_size >= 1 and num_requests >= 10 required")

    rng = random.Random(seed)
    total_reqs = warmup_requests + num_requests
    w_prec = (weight_precision or model.default_weight_precision).lower()
    c_prec = (compute_precision or model.default_compute_precision).upper()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    # Pre-generate arrival schedule and token lengths deterministically
    arrivals: List[Tuple[float, int, int, int]] = []  # (t_arr, prompt_tok, uncached_tok, out_tok)
    t_now = 0.0
    for _ in range(total_reqs):
        t_now += rng.expovariate(arrival_rate_rps)
        p_tok = _sample_lognormal_int(rng, mean_prompt_tokens, prompt_cv, 32, model.max_context - 256)
        uncached = max(16, int(round(p_tok * (1.0 - cached_prefix_fraction))))
        o_tok = _sample_lognormal_int(rng, mean_output_tokens, output_cv, 8, 4096)
        arrivals.append((t_now, p_tok, uncached, o_tok))

    # Cache decode step durations on (batch_size, quantised_ctx) for fast T0 execution
    decode_cache: Dict[Tuple[int, int], float] = {}

    def get_decode_step_s(b: int, ctx: int) -> float:
        q_ctx = max(128, ((ctx + 255) // 256) * 256)
        key = (b, q_ctx)
        if key not in decode_cache:
            res = evaluate_decode_step(
                model, hw, b, q_ctx, w_prec, c_prec, kv_precision, tp_degree
            )
            decode_cache[key] = res.itl_ms * 1e-3
        return decode_cache[key]

    prefill_cache: Dict[Tuple[int, int], float] = {}

    def get_prefill_s(p_tok: int, cached_tok: int) -> float:
        qp = max(64, ((p_tok + 127) // 128) * 128)
        qc = min(qp - 16, max(0, ((cached_tok + 127) // 128) * 128))
        key = (qp, qc)
        if key not in prefill_cache:
            res = evaluate_prefill(
                model, hw, qp, w_prec, c_prec, kv_precision, tp_degree, cached_prefix_tokens=qc
            )
            prefill_cache[key] = res.prefill_time_s
        return prefill_cache[key]

    # Active request record:
    # [req_id, t_arr, prompt_tok, rem_prefill, out_tok, gen_tok, t_first_tok, sum_itl_s, started]
    waiting: List[List[float]] = []
    active: List[List[float]] = []
    next_idx = 0
    sim_time = 0.0

    completed: List[Dict[str, float]] = []
    busy_time_s = 0.0
    area_active_batch = 0.0
    area_in_system = 0.0
    max_active_seen = 0
    measure_start_t: Optional[float] = None
    measure_end_t: float = 0.0

    # Simulate until all requests complete
    while next_idx < total_reqs or waiting or active:
        # Enqueue any arrivals up to sim_time
        while next_idx < total_reqs and arrivals[next_idx][0] <= sim_time:
            t_arr, p_tok, uncached, o_tok = arrivals[next_idx]
            waiting.append([float(next_idx), t_arr, float(p_tok), float(uncached), float(o_tok), 0.0, -1.0, 0.0, 0.0])
            next_idx += 1

        # If completely idle, jump to next arrival
        if not active and not waiting:
            next_arr = arrivals[next_idx][0]
            sim_time = next_arr
            continue

        # Admit waiting requests up to max_batch_size
        while waiting and len(active) < max_batch_size:
            req = waiting.pop(0)
            req[8] = sim_time  # admission time
            active.append(req)

        b_cur = len(active)
        if b_cur > max_active_seen:
            max_active_seen = b_cur

        # Separate requests still needing prefill from those decoding
        prefilling = [r for r in active if r[3] > 0]
        decoding = [r for r in active if r[3] <= 0]

        if prefilling and chunk_size is None:
            # Non-chunked prefill-prioritised step: execute one waiting prefill completely
            # (this models classic stall-prone prefill interference on active decode sequences)
            r = prefilling[0]
            p_tok = int(r[2])
            uncached = int(r[3])
            cached = max(0, p_tok - uncached)
            dt = get_prefill_s(p_tok, cached)
            r[3] = 0.0
            r[5] = 1.0  # first token produced at end of prefill
            r[6] = sim_time + dt
            # Active decoding requests stall during unchunked prefill!
            for d in decoding:
                d[7] += dt
        elif prefilling and chunk_size is not None:
            # Chunked prefill fused with active decode batch
            r = prefilling[0]
            chunk = min(int(r[3]), chunk_size)
            p_tok = int(r[2])
            mean_dec_ctx = (
                int(sum(d[2] + d[5] for d in decoding) / len(decoding)) if decoding else p_tok
            )
            # Compute fused step time directly via roofline approximation
            dec_t = get_decode_step_s(max(1, len(decoding)), mean_dec_ctx) if decoding else 0.0
            pre_t = get_prefill_s(chunk + 64, 64)
            # Fused step shares weight read; compute dominates when chunk is large
            dt = max(dec_t, pre_t) + 0.25 * min(dec_t, pre_t)
            r[3] -= chunk
            if r[3] <= 0:
                r[3] = 0.0
                r[5] = 1.0
                r[6] = sim_time + dt
            for d in decoding:
                d[5] += 1.0
                d[7] += dt
        else:
            # Pure decode step for all active requests
            mean_ctx = int(sum(d[2] + d[5] for d in decoding) / len(decoding))
            dt = get_decode_step_s(len(decoding), mean_ctx)
            for d in decoding:
                d[5] += 1.0
                d[7] += dt

        # Track time-averaged concurrency during measurement window
        if measure_start_t is not None:
            busy_time_s += dt
            area_active_batch += len(active) * dt
            area_in_system += (len(active) + len(waiting)) * dt

        sim_time += dt

        # Retire completed requests
        still_active: List[List[float]] = []
        for r in active:
            if r[3] <= 0 and r[5] >= r[4]:
                req_id = int(r[0])
                t_arr = r[1]
                t_first = r[6] if r[6] > 0 else sim_time
                out_tok = r[4]
                ttft_s = t_first - t_arr
                queue_wait_s = r[8] - t_arr
                gen_steps = max(1.0, out_tok - 1.0)
                mean_itl_s = r[7] / gen_steps
                e2e_s = sim_time - t_arr
                if req_id >= warmup_requests:
                    if measure_start_t is None:
                        measure_start_t = t_arr
                    measure_end_t = max(measure_end_t, sim_time)
                    completed.append({
                        "queue_wait_ms": queue_wait_s * 1000.0,
                        "ttft_ms": ttft_s * 1000.0,
                        "itl_ms": mean_itl_s * 1000.0,
                        "e2e_s": e2e_s,
                        "service_s": e2e_s - queue_wait_s,
                        "out_tok": out_tok,
                    })
            else:
                still_active.append(r)
        active = still_active

    # Aggregate statistics over measured requests
    n_comp = len(completed)
    window_s = max(1e-6, (measure_end_t - (measure_start_t or 0.0)))
    ttfts = sorted(c["ttft_ms"] for c in completed)
    itls = sorted(c["itl_ms"] for c in completed)
    e2es = sorted(c["e2e_s"] for c in completed)
    waits = [c["queue_wait_ms"] for c in completed]
    services = [c["service_s"] for c in completed]

    slo_met = []
    for c in completed:
        ok_ttft = c["ttft_ms"] <= slo_ttft_ms
        ok_itl = c["itl_ms"] <= slo_itl_ms
        ok_e2e = True if slo_e2e_s is None else (c["e2e_s"] <= slo_e2e_s)
        if ok_ttft and ok_itl and ok_e2e:
            slo_met.append(c)

    raw_rps = n_comp / window_s
    raw_out_tps = sum(c["out_tok"] for c in completed) / window_s
    goodput_rps = len(slo_met) / window_s
    goodput_out_tps = sum(c["out_tok"] for c in slo_met) / window_s
    slo_pct = (100.0 * len(slo_met) / n_comp) if n_comp > 0 else 0.0

    mean_e2e = sum(e2es) / n_comp
    obs_l = area_in_system / window_s
    pred_l = raw_rps * mean_e2e
    rel_err = abs(obs_l - pred_l) / max(1e-9, pred_l) * 100.0

    mean_svc = sum(services) / n_comp
    var_svc = sum((s - mean_svc) ** 2 for s in services) / max(1, n_comp - 1)
    cv2_svc = var_svc / (mean_svc * mean_svc) if mean_svc > 0 else 0.0

    return SimulationSummary(
        arrival_rate_rps=arrival_rate_rps,
        num_requests=num_requests,
        completed_requests=n_comp,
        slo_met_requests=len(slo_met),
        raw_throughput_rps=raw_rps,
        raw_output_tok_per_s=raw_out_tps,
        goodput_rps=goodput_rps,
        goodput_output_tok_per_s=goodput_out_tps,
        slo_attainment_pct=slo_pct,
        mean_queue_wait_ms=sum(waits) / n_comp,
        p50_ttft_ms=_percentile(ttfts, 0.50),
        p95_ttft_ms=_percentile(ttfts, 0.95),
        p99_ttft_ms=_percentile(ttfts, 0.99),
        p50_itl_ms=_percentile(itls, 0.50),
        p95_itl_ms=_percentile(itls, 0.95),
        p99_itl_ms=_percentile(itls, 0.99),
        p50_e2e_s=_percentile(e2es, 0.50),
        p95_e2e_s=_percentile(e2es, 0.95),
        p99_e2e_s=_percentile(e2es, 0.99),
        mean_active_batch=area_active_batch / window_s,
        max_active_batch=max_active_seen,
        busy_utilisation=min(1.0, busy_time_s / window_s),
        littles_law_observed_l=obs_l,
        littles_law_predicted_l=pred_l,
        littles_law_rel_error_pct=rel_err,
        effective_cv_squared_service=cv2_svc,
    )
