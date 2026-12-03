"""Queueing, slot allocation, prefix-sharing, and concurrency-ceiling simulator for shared desk-side servers (Chapter 20).

Models a small-to-medium team (6 to 60 users) sharing a single desk-side inference host:
- Analytical M/G/1 Pollaczek-Khinchine wait-time bound for serialised prefill/single-slot queues.
- Deterministic discrete-event simulator with explicit slot admission, KV-cache capacity cap,
  prefix-cache sharing vs slot-eviction thrashing, prefill-decode interference (non-chunked or
  chunked prefill), and batch-dependent decode latency from `shlh.deskside.catalogue`.
- Concurrency ceiling finder that identifies both the maximum sustainable team size and the
  exact physical bottleneck (memory slots, prefill queueing / TTFT p95, or decode bandwidth floor).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional

from shlh.mac.capacity import MacModel
from shlh.deskside.catalogue import (
    HardwareProfile,
    decode_metrics,
    fit_check,
    prefill_time_s,
)


@dataclass(frozen=True)
class TeamWorkload:
    """Synthetic interactive team workload profile for a peak working hour."""

    name: str
    active_users: int
    requests_per_user_per_hour: float
    mean_prompt_tokens: int
    shared_prefix_tokens: int
    mean_output_tokens: int
    context_window: int
    prompt_cv: float = 0.35
    output_cv: float = 0.35
    ttft_p95_sla_s: float = 3.0
    min_per_user_tok_s: float = 15.0
    burst_multiplier: float = 1.0


@dataclass(frozen=True)
class SimulationResult:
    """Aggregated deterministic metrics from a desk-side team serving simulation."""

    hardware_key: str
    model_name: str
    active_users: int
    configured_slots: int
    max_memory_slots: int
    fits_memory: bool
    requests_completed: int
    arrival_rate_req_s: float
    effective_prefix_hit_rate: float
    ttft_p50_s: float
    ttft_p95_s: float
    ttft_p99_s: float
    queue_wait_p50_s: float
    queue_wait_p95_s: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    itl_max_ms: float
    per_user_tok_s_p50: float
    per_user_tok_s_p05: float
    aggregate_tok_s_mean: float
    mean_active_slots: float
    peak_queue_depth: int
    slot_utilisation: float
    sla_pass: bool
    binding_bottleneck: str


def mg1_mean_wait_s(arrival_rate_s: float, mean_service_s: float, service_cv: float = 0.5) -> float:
    """Pollaczek-Khinchine mean queueing wait time W_q for an M/G/1 queue.

    W_q = (rho * E[S] / (2 * (1 - rho))) * (1 + C_s^2), where rho = lambda * E[S].
    Returns math.inf when rho >= 1 (unstable queue).
    """
    if arrival_rate_s < 0 or mean_service_s <= 0 or service_cv < 0:
        raise ValueError("Invalid M/G/1 parameters")
    rho = arrival_rate_s * mean_service_s
    if rho >= 1.0:
        return math.inf
    return (rho * mean_service_s / (2.0 * (1.0 - rho))) * (1.0 + service_cv**2)


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _sample_lognormal_int(rng: random.Random, mean: float, cv: float, lo: int, hi: int) -> int:
    if cv <= 0 or mean <= 0:
        return max(lo, min(hi, int(round(mean))))
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    val = int(round(rng.lognormvariate(mu, sigma)))
    return max(lo, min(hi, val))


def simulate_team_workload(
    hw: HardwareProfile,
    model: MacModel,
    fmt: str,
    workload: TeamWorkload,
    *,
    configured_slots: int = 4,
    bpe: int = 2,
    shared_prefix_memory: bool = True,
    radix_prefix_cache: bool = True,
    chunked_prefill_tokens: int = 0,
    num_requests: int = 240,
    seed: int = 20261128,
) -> SimulationResult:
    """Run a deterministic discrete-event simulation of concurrent team requests on one host.

    Physical mechanics modelled:
    1. Memory check: verifies `configured_slots` against `fit_check`. If memory cannot hold
       `configured_slots`, marks `fits_memory=False` and `binding_bottleneck="memory_slots"`.
    2. Arrivals: Poisson arrivals at rate `active_users * requests_per_user_per_hour * burst_multiplier / 3600`.
    3. Prefix reuse vs slot eviction:
       - With `radix_prefix_cache=True` (paged radix cache), the shared system prefix stays
         warm after the first request unless memory pressure evicts it (modelled when active
         slots == configured_slots and queue_depth > configured_slots).
       - With `radix_prefix_cache=False` (naive per-slot LRU prefix cache without cross-slot
         sharing), a returning user gets a prefix hit only if their previous slot was not
         overwritten by another user (probability roughly `min(1.0, configured_slots / active_users)`
         for distinct user prefixes, or warm on the same slot if the shared system prompt matches).
    4. Prefill-decode interference:
       - While the engine prefills a newly admitted request (either whole prompt if
         `chunked_prefill_tokens == 0`, or in chunks), active decoding slots stall for that
         prefill duration, adding to their inter-token latency (ITL).
       - Between prefills, all currently active slots decode together in lockstep continuous
         batching at step time `decode_metrics(hw, model, fmt, avg_ctx, batch_size=k)["step_ms"]`.
    """
    if configured_slots < 1:
        raise ValueError("configured_slots must be >= 1")
    if num_requests < 10:
        raise ValueError("num_requests must be >= 10")

    prefix_for_mem = workload.shared_prefix_tokens if shared_prefix_memory else 0
    fit = fit_check(
        hw,
        model,
        fmt,
        workload.context_window,
        slots=configured_slots,
        bpe=bpe,
        shared_prefix_tokens=prefix_for_mem,
    )
    max_mem_slots = int(fit["max_slots"])
    fits_memory = bool(fit["fits"])

    lam = (
        workload.active_users
        * workload.requests_per_user_per_hour
        * workload.burst_multiplier
        / 3600.0
    )

    if not fits_memory:
        return SimulationResult(
            hardware_key=hw.key,
            model_name=model.name,
            active_users=workload.active_users,
            configured_slots=configured_slots,
            max_memory_slots=max_mem_slots,
            fits_memory=False,
            requests_completed=0,
            arrival_rate_req_s=round(lam, 5),
            effective_prefix_hit_rate=0.0,
            ttft_p50_s=math.inf,
            ttft_p95_s=math.inf,
            ttft_p99_s=math.inf,
            queue_wait_p50_s=math.inf,
            queue_wait_p95_s=math.inf,
            itl_p50_ms=math.inf,
            itl_p95_ms=math.inf,
            itl_p99_ms=math.inf,
            itl_max_ms=math.inf,
            per_user_tok_s_p50=0.0,
            per_user_tok_s_p05=0.0,
            aggregate_tok_s_mean=0.0,
            mean_active_slots=0.0,
            peak_queue_depth=0,
            slot_utilisation=0.0,
            sla_pass=False,
            binding_bottleneck="memory_slots",
        )

    rng = random.Random(seed)

    # Pre-generate deterministic request stream
    requests = []
    t_arr = 0.0
    for req_id in range(num_requests):
        if req_id > 0 and lam > 0:
            t_arr += rng.expovariate(lam)
        prompt_tok = _sample_lognormal_int(
            rng,
            workload.mean_prompt_tokens,
            workload.prompt_cv,
            max(64, workload.shared_prefix_tokens + 32),
            workload.context_window - 64,
        )
        out_tok = _sample_lognormal_int(
            rng,
            workload.mean_output_tokens,
            workload.output_cv,
            16,
            max(64, workload.context_window - prompt_tok),
        )
        user_id = rng.randrange(max(1, workload.active_users))
        requests.append(
            {
                "id": req_id,
                "user": user_id,
                "arrival": t_arr,
                "prompt_tokens": prompt_tok,
                "output_tokens": out_tok,
                "tokens_done": 0,
                "admitted": None,
                "first_token": None,
                "finished": None,
                "uncached_prompt": prompt_tok,
                "prefill_rem_tokens": 0,
                "prefill_done": False,
                "itl_samples_ms": [],
                "last_tok_time": None,
                "prefix_hit": False,
            }
        )

    # Pre-compute decode step times by batch size (1..configured_slots) at representative context
    rep_ctx = min(
        workload.context_window,
        workload.mean_prompt_tokens + workload.mean_output_tokens // 2,
    )
    step_s_by_batch: Dict[int, float] = {}
    for b in range(1, configured_slots + 1):
        dm = decode_metrics(
            hw,
            model,
            fmt,
            rep_ctx,
            batch_size=b,
            bpe=bpe,
            shared_prefix_tokens=prefix_for_mem,
        )
        step_s_by_batch[b] = dm["step_ms"] / 1e3

    # Track per-slot last user for naive slot-bound caching
    slot_last_user: List[Optional[int]] = [None] * configured_slots
    radix_warm = False

    pending_idx = 0
    waiting: List[dict] = []
    # active slots map slot_idx -> req dict
    active: Dict[int, dict] = {}
    completed: List[dict] = []

    now = 0.0
    peak_queue = 0
    total_output_tokens = 0
    slot_time_integral = 0.0
    sim_start = requests[0]["arrival"]

    def admit_waiting(current_t: float) -> List[dict]:
        nonlocal radix_warm
        newly_admitted = []
        while waiting and len(active) < configured_slots:
            req = waiting.pop(0)
            # Pick a free slot; prefer slot previously used by same user
            free_slots = [s for s in range(configured_slots) if s not in active]
            chosen = free_slots[0]
            for s in free_slots:
                if slot_last_user[s] == req["user"]:
                    chosen = s
                    break
            # Determine prefix hit
            if workload.shared_prefix_tokens > 0:
                if radix_prefix_cache:
                    # Radix cache stays warm unless severe queue pressure caused eviction
                    evicted = len(waiting) > configured_slots * 2 and not radix_warm
                    hit = radix_warm and not evicted
                    radix_warm = True
                else:
                    # Naive per-slot cache: hit only if slot already held this user's prefix
                    hit = slot_last_user[chosen] == req["user"]
            else:
                hit = False

            req["prefix_hit"] = hit
            cached_pref = workload.shared_prefix_tokens if hit else 0
            uncached = max(16, req["prompt_tokens"] - cached_pref)
            req["uncached_prompt"] = uncached
            req["prefill_pos"] = cached_pref
            req["prefill_rem_tokens"] = uncached
            req["admitted"] = current_t
            req["slot"] = chosen
            slot_last_user[chosen] = req["user"]
            active[chosen] = req
            newly_admitted.append(req)
        return newly_admitted

    while len(completed) < num_requests:
        # Enqueue arrivals up to `now`
        while pending_idx < num_requests and requests[pending_idx]["arrival"] <= now + 1e-12:
            waiting.append(requests[pending_idx])
            pending_idx += 1
        if len(waiting) > peak_queue:
            peak_queue = len(waiting)

        admit_waiting(now)

        if not active:
            if pending_idx < num_requests:
                now = requests[pending_idx]["arrival"]
                continue
            break

        # Check if any active request still needs prefill
        prefilling = [r for r in active.values() if not r["prefill_done"]]
        if prefilling:
            # Serve the earliest-admitted prefilling request (chunked or whole)
            prefilling.sort(key=lambda r: r["admitted"])
            target = prefilling[0]
            toks_to_run = (
                min(target["prefill_rem_tokens"], chunked_prefill_tokens)
                if chunked_prefill_tokens > 0
                else target["prefill_rem_tokens"]
            )
            dt = prefill_time_s(
                hw,
                model,
                toks_to_run,
                fmt=fmt,
                include_attn_flops=True,
                cached_prefix_tokens=target["prefill_pos"],
            )
            slot_time_integral += len(active) * dt
            now += dt
            target["prefill_pos"] += toks_to_run
            target["prefill_rem_tokens"] -= toks_to_run
            if target["prefill_rem_tokens"] <= 0:
                target["prefill_done"] = True
                target["first_token"] = now
                target["tokens_done"] = 1
                target["last_tok_time"] = now
                total_output_tokens += 1
                if target["tokens_done"] >= target["output_tokens"]:
                    target["finished"] = now
                    del active[target["slot"]]
                    completed.append(target)
            # If chunked prefill is active, interleave one decode step for already-decoding slots
            if chunked_prefill_tokens > 0:
                decoding = [r for r in active.values() if r["prefill_done"]]
                if decoding:
                    b = len(decoding)
                    step_dt = step_s_by_batch[b]
                    slot_time_integral += len(active) * step_dt
                    now += step_dt
                    for r in decoding:
                        if r["last_tok_time"] is not None:
                            r["itl_samples_ms"].append((now - r["last_tok_time"]) * 1e3)
                        r["last_tok_time"] = now
                        r["tokens_done"] += 1
                        total_output_tokens += 1
                        if r["tokens_done"] >= r["output_tokens"]:
                            r["finished"] = now
                            del active[r["slot"]]
                            completed.append(r)
            continue

        # Otherwise, all active requests are decoding together in one continuous-batching step
        b = len(active)
        step_dt = step_s_by_batch[b]
        slot_time_integral += b * step_dt
        now += step_dt
        for slot_idx in list(active.keys()):
            r = active[slot_idx]
            if r["last_tok_time"] is not None:
                r["itl_samples_ms"].append((now - r["last_tok_time"]) * 1e3)
            r["last_tok_time"] = now
            r["tokens_done"] += 1
            total_output_tokens += 1
            if r["tokens_done"] >= r["output_tokens"]:
                r["finished"] = now
                del active[slot_idx]
                completed.append(r)

    total_time = max(1e-6, now - sim_start)
    ttfts = [r["first_token"] - r["arrival"] for r in completed]
    waits = [r["admitted"] - r["arrival"] for r in completed]
    all_itls = [x for r in completed for x in r["itl_samples_ms"]]
    per_user_rates = [
        (r["output_tokens"] - 1) / max(1e-6, r["finished"] - r["first_token"])
        for r in completed
        if r["output_tokens"] > 1
    ]
    prefix_hits = sum(1 for r in completed if r["prefix_hit"])

    ttft_p50 = _percentile(ttfts, 0.50)
    ttft_p95 = _percentile(ttfts, 0.95)
    ttft_p99 = _percentile(ttfts, 0.99)
    wait_p50 = _percentile(waits, 0.50)
    wait_p95 = _percentile(waits, 0.95)
    itl_p50 = _percentile(all_itls, 0.50)
    itl_p95 = _percentile(all_itls, 0.95)
    itl_p99 = _percentile(all_itls, 0.99)
    itl_max = max(all_itls) if all_itls else 0.0
    rate_p50 = _percentile(per_user_rates, 0.50)
    rate_p05 = _percentile(per_user_rates, 0.05)
    mean_slots = slot_time_integral / total_time
    slot_util = mean_slots / configured_slots
    agg_tok_s = total_output_tokens / total_time

    ttft_ok = ttft_p95 <= workload.ttft_p95_sla_s
    decode_ok = rate_p50 >= workload.min_per_user_tok_s
    sla_pass = ttft_ok and decode_ok

    if sla_pass:
        bottleneck = "none"
    elif not ttft_ok and wait_p95 > 0.4 * ttft_p95:
        bottleneck = "slot_queue_saturation"
    elif not ttft_ok:
        bottleneck = "prefill_compute_ttft"
    else:
        bottleneck = "decode_bandwidth"

    return SimulationResult(
        hardware_key=hw.key,
        model_name=model.name,
        active_users=workload.active_users,
        configured_slots=configured_slots,
        max_memory_slots=max_mem_slots,
        fits_memory=True,
        requests_completed=len(completed),
        arrival_rate_req_s=round(lam, 5),
        effective_prefix_hit_rate=round(prefix_hits / len(completed), 4),
        ttft_p50_s=round(ttft_p50, 3),
        ttft_p95_s=round(ttft_p95, 3),
        ttft_p99_s=round(ttft_p99, 3),
        queue_wait_p50_s=round(wait_p50, 3),
        queue_wait_p95_s=round(wait_p95, 3),
        itl_p50_ms=round(itl_p50, 2),
        itl_p95_ms=round(itl_p95, 2),
        itl_p99_ms=round(itl_p99, 2),
        itl_max_ms=round(itl_max, 2),
        per_user_tok_s_p50=round(rate_p50, 2),
        per_user_tok_s_p05=round(rate_p05, 2),
        aggregate_tok_s_mean=round(agg_tok_s, 2),
        mean_active_slots=round(mean_slots, 2),
        peak_queue_depth=peak_queue,
        slot_utilisation=round(slot_util, 4),
        sla_pass=sla_pass,
        binding_bottleneck=bottleneck,
    )


def find_concurrency_ceiling(
    hw: HardwareProfile,
    model: MacModel,
    fmt: str,
    base_workload: TeamWorkload,
    user_counts: List[int],
    *,
    configured_slots: int = 4,
    bpe: int = 2,
    radix_prefix_cache: bool = True,
    chunked_prefill_tokens: int = 512,
    num_requests: int = 200,
    seed: int = 20261128,
) -> Dict[str, object]:
    """Sweep team sizes in `user_counts` and return the maximum passing team size and first failure."""
    sweep: List[SimulationResult] = []
    max_passing_users = 0
    first_failure: Optional[SimulationResult] = None

    for n_users in sorted(user_counts):
        wl = TeamWorkload(
            name=base_workload.name,
            active_users=n_users,
            requests_per_user_per_hour=base_workload.requests_per_user_per_hour,
            mean_prompt_tokens=base_workload.mean_prompt_tokens,
            shared_prefix_tokens=base_workload.shared_prefix_tokens,
            mean_output_tokens=base_workload.mean_output_tokens,
            context_window=base_workload.context_window,
            prompt_cv=base_workload.prompt_cv,
            output_cv=base_workload.output_cv,
            ttft_p95_sla_s=base_workload.ttft_p95_sla_s,
            min_per_user_tok_s=base_workload.min_per_user_tok_s,
            burst_multiplier=base_workload.burst_multiplier,
        )
        res = simulate_team_workload(
            hw,
            model,
            fmt,
            wl,
            configured_slots=configured_slots,
            bpe=bpe,
            radix_prefix_cache=radix_prefix_cache,
            chunked_prefill_tokens=chunked_prefill_tokens,
            num_requests=num_requests,
            seed=seed,
        )
        sweep.append(res)
        if res.sla_pass:
            max_passing_users = n_users
        elif first_failure is None:
            first_failure = res

    return {
        "hardware": hw.key,
        "model": model.name,
        "configured_slots": configured_slots,
        "max_passing_users": max_passing_users,
        "first_failing_users": first_failure.active_users if first_failure else None,
        "first_failure_bottleneck": first_failure.binding_bottleneck if first_failure else "none",
        "sweep": sweep,
    }
