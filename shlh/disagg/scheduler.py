"""Multi-tenant fair scheduling (VTC/DRR), cache-aware routing & overload control.

Extends Framework 5 (Serving Pool & Scheduling Governance) to disaggregated P/D pools:
  1. Virtual Token Counter (VTC) fair scheduler with anti-hoarding lift-on-arrival rule
     versus naive FCFS and strict static priority queues.
  2. Cache-aware prefix routing balancing radix-tree prefix affinity against queue depth.
  3. Adaptive backpressure, predictive queue-wait admission control, and priority-tiered
     graceful load shedding under 2x-5x traffic surges.
  4. Framework 5 Extended Decision Scorecard for Saffron Ledger and Aldermoor Health Data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

from shlh.disagg.simulator import percentile


@dataclass(frozen=True)
class TenantSpec:
    """Multi-tenant SLA and fair-share weight specification."""

    tenant_id: str
    priority_class: int  # 0 = CRITICAL (P0), 1 = INTERACTIVE (P1), 2 = BATCH (P2)
    weight: float        # Relative fair-share weight w_i in VTC
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    offered_rps: float


@dataclass
class TenantRequest:
    """Single multi-tenant request entering the scheduling queue."""

    req_id: int
    tenant_id: str
    priority_class: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    service_ms: float  # Effective GPU service time (ms) on the scheduling pool
    prefix_key: str = "shared"


@dataclass(frozen=True)
class TenantMetrics:
    """Per-tenant scheduling outcome under a given policy."""

    tenant_id: str
    priority_class: int
    offered: int
    admitted: int
    shed_429: int
    completed: int
    slo_met: int
    slo_pass_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    served_weighted_tokens: float


@dataclass(frozen=True)
class FairScheduleResult:
    """Aggregate result comparing FCFS, Strict Priority, and VTC Fair Scheduling."""

    policy: str  # "FCFS" | "STRICT_PRIORITY" | "VTC_FAIR"
    total_requests: int
    total_slo_met: int
    overall_slo_pass_rate: float
    jains_fairness_index: float
    starved_tenants: List[str]
    tenant_metrics: Dict[str, TenantMetrics]


@dataclass(frozen=True)
class CacheRoutingResult:
    """Comparison of Random vs Pure-Affinity vs Balanced Cache-Aware prefix routing."""

    strategy: str  # "RANDOM" | "PURE_AFFINITY" | "CACHE_AWARE_BALANCED"
    num_replicas: int
    total_requests: int
    prefix_cache_hit_rate: float
    mean_uncached_tokens: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    max_replica_load_share: float
    load_imbalance_ratio: float


@dataclass(frozen=True)
class OverloadSurgePoint:
    """Goodput and SLA protection telemetry under a traffic surge multiplier."""

    surge_multiplier: float
    offered_rps: float
    mode: str  # "UNBOUNDED_QUEUE" | "ADAPTIVE_SHEDDING"
    admitted_count: int
    shed_429_count: int
    slo_qualified_count: int
    goodput_rps: float
    p0_slo_pass_rate: float
    p1_slo_pass_rate: float
    p2_slo_pass_rate: float
    wasted_zombie_work_frac: float
    ttft_p99_admitted_ms: float


@dataclass(frozen=True)
class Framework5DisaggCard:
    """Extended Framework 5 Scorecard for Disaggregated Serving & SLA Scheduling."""

    deployment_name: str
    fleet_gpus: int
    recommended_topology: str  # "AGGREGATED_CHUNKED_PREFILL" | "DISAGGREGATED_PD"
    pd_split_label: str
    interconnect: str
    scheduler_policy: str
    overload_control: str
    estimated_goodput_rps: float
    p0_surge_slo_rate: float
    jains_fairness: float
    gates_passed: Dict[str, bool]
    overall_verdict: str  # "PROMOTE" | "STAY_AGGREGATED" | "BLOCK"
    rationale: List[str] = field(default_factory=list)


def jains_fairness_index(shares: List[float]) -> float:
    """Compute Jain's Fairness Index J = (sum x_i)^2 / (n * sum x_i^2) in [1/n, 1.0]."""
    if not shares:
        return 1.0
    n = len(shares)
    s1 = sum(shares)
    s2 = sum(x * x for x in shares)
    if s2 <= 0.0:
        return 1.0
    return (s1 * s1) / (n * s2)


def generate_multitenant_trace(
    tenants: List[TenantSpec],
    duration_s: float = 20.0,
    service_tok_per_s: float = 35_000.0,
    seed: int = 20261203,
) -> List[TenantRequest]:
    """Generate a deterministic multi-tenant trace where a batch tenant bursts heavily."""
    rng = random.Random(seed)
    reqs: List[TenantRequest] = []
    req_id = 0
    for t in tenants:
        cur_ms = 0.0
        mean_dt_ms = 1_000.0 / max(1e-6, t.offered_rps)
        while cur_ms < duration_s * 1_000.0:
            cur_ms += rng.expovariate(1.0 / mean_dt_ms)
            if cur_ms >= duration_s * 1_000.0:
                break
            # Effective pool service work in ms (input cost 1x + output cost 2x normalised)
            work_tokens = t.prompt_tokens + 2.0 * t.output_tokens
            svc_ms = (work_tokens / service_tok_per_s) * 1_000.0
            reqs.append(
                TenantRequest(
                    req_id=req_id,
                    tenant_id=t.tenant_id,
                    priority_class=t.priority_class,
                    arrival_ms=cur_ms,
                    prompt_tokens=t.prompt_tokens,
                    output_tokens=t.output_tokens,
                    ttft_slo_ms=t.ttft_slo_ms,
                    service_ms=svc_ms,
                )
            )
            req_id += 1
    reqs.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return reqs


def simulate_fair_scheduler(
    trace: List[TenantRequest],
    tenants: List[TenantSpec],
    policy: str = "VTC_FAIR",
    c_in: float = 1.0,
    c_out: float = 2.0,
    num_workers: int = 2,
) -> FairScheduleResult:
    """Simulate FCFS, STRICT_PRIORITY, or VTC_FAIR on a shared multi-tenant pool.

    VTC update rule:
        v_i <- v_i + (c_in * L_p + c_out * L_o) / w_i
    Anti-credit-hoarding lift-on-arrival:
        if tenant i becomes active while other tenants are active:
            v_i <- max(v_i, min_{j in active} v_j)
    """
    if policy not in ("FCFS", "STRICT_PRIORITY", "VTC_FAIR"):
        raise ValueError(f"Unsupported scheduler policy: {policy}")

    t_map = {t.tenant_id: t for t in tenants}
    v_counter: Dict[str, float] = {t.tenant_id: 0.0 for t in tenants}
    served_wtok: Dict[str, float] = {t.tenant_id: 0.0 for t in tenants}
    ttfts_by_t: Dict[str, List[float]] = {t.tenant_id: [] for t in tenants}
    slo_ok_by_t: Dict[str, int] = {t.tenant_id: 0 for t in tenants}
    offered_by_t: Dict[str, int] = {t.tenant_id: 0 for t in tenants}
    for r in trace:
        offered_by_t[r.tenant_id] += 1

    waiting_q: Dict[str, List[TenantRequest]] = {t.tenant_id: [] for t in tenants}
    worker_free_ms = [0.0 for _ in range(max(1, num_workers))]
    idx = 0
    n_total = len(trace)

    def has_waiting() -> bool:
        return any(waiting_q[tid] for tid in waiting_q)

    def push_arrival(req: TenantRequest) -> None:
        tid = req.tenant_id
        was_idle = len(waiting_q[tid]) == 0
        if policy == "VTC_FAIR" and was_idle:
            active_others = [ot for ot, q in waiting_q.items() if q and ot != tid]
            if active_others:
                min_active_v = min(v_counter[ot] for ot in active_others)
                v_counter[tid] = max(v_counter[tid], min_active_v)
        waiting_q[tid].append(req)

    while idx < n_total or has_waiting():
        # Earliest available worker
        w_idx = min(range(len(worker_free_ms)), key=lambda k: worker_free_ms[k])
        now_ms = worker_free_ms[w_idx]

        # Admit all arrivals up to now_ms
        while idx < n_total and trace[idx].arrival_ms <= now_ms + 1e-9:
            push_arrival(trace[idx])
            idx += 1

        if not has_waiting():
            # Jump clock to next arrival
            next_t = trace[idx].arrival_ms
            worker_free_ms[w_idx] = next_t
            push_arrival(trace[idx])
            idx += 1
            while idx < n_total and trace[idx].arrival_ms <= next_t + 1e-9:
                push_arrival(trace[idx])
                idx += 1

        now_ms = worker_free_ms[w_idx]
        active_tids = [tid for tid, q in waiting_q.items() if q]

        if policy == "FCFS":
            chosen_tid = min(active_tids, key=lambda tid: waiting_q[tid][0].arrival_ms)
        elif policy == "STRICT_PRIORITY":
            chosen_tid = min(
                active_tids,
                key=lambda tid: (t_map[tid].priority_class, waiting_q[tid][0].arrival_ms),
            )
        else:  # VTC_FAIR
            chosen_tid = min(
                active_tids,
                key=lambda tid: (v_counter[tid], t_map[tid].priority_class, waiting_q[tid][0].arrival_ms),
            )

        req = waiting_q[chosen_tid].pop(0)
        start_ms = max(now_ms, req.arrival_ms)
        # TTFT = queueing wait + prefill portion (~75% of service_ms)
        ttft_ms = (start_ms - req.arrival_ms) + 0.75 * req.service_ms
        finish_ms = start_ms + req.service_ms
        worker_free_ms[w_idx] = finish_ms

        ttfts_by_t[chosen_tid].append(ttft_ms)
        if ttft_ms <= req.ttft_slo_ms:
            slo_ok_by_t[chosen_tid] += 1

        w_tok = c_in * req.prompt_tokens + c_out * req.output_tokens
        served_wtok[chosen_tid] += w_tok
        v_counter[chosen_tid] += w_tok / max(1e-6, t_map[chosen_tid].weight)

    # Compute normalised service-share ratios (weighted throughput relative to entitlement)
    # Use SLO-met share per unit weight so fairness reflects real usable service
    norm_shares: List[float] = []
    t_metrics: Dict[str, TenantMetrics] = {}
    starved: List[str] = []
    total_slo = 0

    for t in tenants:
        tid = t.tenant_id
        comp = len(ttfts_by_t[tid])
        slo_ok = slo_ok_by_t[tid]
        total_slo += slo_ok
        rate = slo_ok / max(1, comp)
        if rate < 0.25 and offered_by_t[tid] > 0:
            starved.append(tid)
        # Normalised SLO-weighted service received relative to offered demand
        norm_shares.append(rate)
        t_metrics[tid] = TenantMetrics(
            tenant_id=tid,
            priority_class=t.priority_class,
            offered=offered_by_t[tid],
            admitted=comp,
            shed_429=0,
            completed=comp,
            slo_met=slo_ok,
            slo_pass_rate=rate,
            ttft_p50_ms=percentile(ttfts_by_t[tid], 50.0),
            ttft_p95_ms=percentile(ttfts_by_t[tid], 95.0),
            ttft_p99_ms=percentile(ttfts_by_t[tid], 99.0),
            served_weighted_tokens=served_wtok[tid],
        )

    return FairScheduleResult(
        policy=policy,
        total_requests=n_total,
        total_slo_met=total_slo,
        overall_slo_pass_rate=total_slo / max(1, n_total),
        jains_fairness_index=jains_fairness_index(norm_shares),
        starved_tenants=starved,
        tenant_metrics=t_metrics,
    )


def simulate_cache_aware_routing(
    num_replicas: int = 4,
    num_requests: int = 400,
    offered_rps: float = 44.0,
    prefix_tokens: int = 6_000,
    suffix_tokens: int = 1_500,
    prefill_tok_per_s_per_replica: float = 42_000.0,
    hot_prefix_prob: float = 0.72,
    strategy: str = "CACHE_AWARE_BALANCED",
    alpha_affinity: float = 1.0,
    beta_queue: float = 0.85,
    queue_scale_tokens: float = 6_000.0,
    lru_slots_per_replica: int = 2,
    seed: int = 20261203,
) -> CacheRoutingResult:
    """Compare Random vs Pure-Affinity vs Balanced Cache-Aware routing on skewed prefixes.

    Score(r, q) = alpha * HitFrac(r, q) - beta * (PendingTokens(r) / queue_scale_tokens)
    """
    if strategy not in ("RANDOM", "PURE_AFFINITY", "CACHE_AWARE_BALANCED"):
        raise ValueError(f"Unknown routing strategy: {strategy}")

    rng = random.Random(seed)
    prefix_pool = ["sys_policy_hot", "sys_coder_repoA", "sys_coder_repoB", "sys_contract_eu", "sys_tax_in"]
    # Zipf-like skewed distribution: hot_prefix_prob on prefix 0, rest split evenly
    other_p = (1.0 - hot_prefix_prob) / (len(prefix_pool) - 1)
    cdf = [hot_prefix_prob]
    for _ in range(1, len(prefix_pool)):
        cdf.append(cdf[-1] + other_p)

    # Replica state: free_time_ms, LRU list of cached prefixes, assigned count
    rep_free_ms = [0.0 for _ in range(num_replicas)]
    rep_lru: List[List[str]] = [[] for _ in range(num_replicas)]
    rep_counts = [0 for _ in range(num_replicas)]

    t_ms = 0.0
    mean_dt_ms = 1_000.0 / offered_rps
    hits = 0
    uncached_list: List[int] = []
    ttfts: List[float] = []

    for _ in range(num_requests):
        t_ms += rng.expovariate(1.0 / mean_dt_ms)
        u = rng.random()
        p_idx = 0
        for j, threshold in enumerate(cdf):
            if u <= threshold:
                p_idx = j
                break
        pkey = prefix_pool[p_idx]

        # Compute pending queue tokens on each replica at time t_ms
        pending_toks = [
            max(0.0, (rep_free_ms[r] - t_ms) / 1_000.0 * prefill_tok_per_s_per_replica)
            for r in range(num_replicas)
        ]

        if strategy == "RANDOM":
            chosen = rng.randrange(num_replicas)
        elif strategy == "PURE_AFFINITY":
            # Deterministic consistent-hash home replica per prefix (causes hot-replica pileup!)
            chosen = hash(pkey) % num_replicas
            # Make deterministic across Python hash randomisation via prefix index
            chosen = p_idx % num_replicas
        else:  # CACHE_AWARE_BALANCED
            best_r = 0
            best_score = -1e18
            for r in range(num_replicas):
                hit_frac = (prefix_tokens / (prefix_tokens + suffix_tokens)) if pkey in rep_lru[r] else 0.0
                score = alpha_affinity * hit_frac - beta_queue * (pending_toks[r] / queue_scale_tokens)
                if score > best_score:
                    best_score = score
                    best_r = r
            chosen = best_r

        is_hit = pkey in rep_lru[chosen]
        if is_hit:
            hits += 1
            uncached = suffix_tokens
            rep_lru[chosen].remove(pkey)
            rep_lru[chosen].append(pkey)
        else:
            uncached = prefix_tokens + suffix_tokens
            rep_lru[chosen].append(pkey)
            if len(rep_lru[chosen]) > lru_slots_per_replica:
                rep_lru[chosen].pop(0)

        uncached_list.append(uncached)
        rep_counts[chosen] += 1

        start_ms = max(t_ms, rep_free_ms[chosen])
        dur_ms = (uncached / prefill_tok_per_s_per_replica) * 1_000.0
        end_ms = start_ms + dur_ms
        rep_free_ms[chosen] = end_ms
        ttfts.append(end_ms - t_ms)

    max_share = max(rep_counts) / max(1, num_requests)
    ideal_share = 1.0 / num_replicas
    return CacheRoutingResult(
        strategy=strategy,
        num_replicas=num_replicas,
        total_requests=num_requests,
        prefix_cache_hit_rate=hits / max(1, num_requests),
        mean_uncached_tokens=sum(uncached_list) / max(1, len(uncached_list)),
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        ttft_p99_ms=percentile(ttfts, 99.0),
        max_replica_load_share=max_share,
        load_imbalance_ratio=max_share / ideal_share,
    )


def simulate_overload_surge(
    base_capacity_rps: float = 12.0,
    surge_multipliers: Optional[List[float]] = None,
    duration_s: float = 30.0,
    p0_share: float = 0.25,
    p1_share: float = 0.45,
    p2_share: float = 0.30,
    p0_slo_ms: float = 400.0,
    p1_slo_ms: float = 1_000.0,
    p2_slo_ms: float = 2_500.0,
    seed: int = 20261203,
) -> List[OverloadSurgePoint]:
    """Compare UNBOUNDED_QUEUE vs ADAPTIVE_SHEDDING across 1x-5x traffic surges.

    Under UNBOUNDED_QUEUE, queues grow linearly during overload so wait time exceeds
    every request's TTFT SLO -> GPUs burn 100% of cycles on expired 'zombie' work,
    collapsing SLO-qualified goodput toward zero.

    Under ADAPTIVE_SHEDDING, an admission controller predicts queue wait via
    Little's Law (W_hat = queued_work / cap), sheds P2 first, then P1, then P0
    with HTTP 429 + Retry-After before wait violates SLO, preserving peak goodput.
    """
    if surge_multipliers is None:
        surge_multipliers = [0.6, 0.85, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

    mean_service_ms = 1_000.0 / base_capacity_rps  # Aggregate fleet service spacing
    results: List[OverloadSurgePoint] = []

    for mult in surge_multipliers:
        offered_rps = base_capacity_rps * mult
        rng = random.Random(seed + int(round(mult * 100)))
        # Build deterministic trace of (arrival_ms, priority_class, slo_ms, service_ms)
        events: List[Tuple[float, int, float, float]] = []
        t_ms = 0.0
        mean_dt_ms = 1_000.0 / offered_rps
        while t_ms < duration_s * 1_000.0:
            t_ms += rng.expovariate(1.0 / mean_dt_ms)
            if t_ms >= duration_s * 1_000.0:
                break
            u = rng.random()
            if u < p0_share:
                p_cls, slo = 0, p0_slo_ms
                svc = mean_service_ms * 0.70
            elif u < p0_share + p1_share:
                p_cls, slo = 1, p1_slo_ms
                svc = mean_service_ms * 1.00
            else:
                p_cls, slo = 2, p2_slo_ms
                svc = mean_service_ms * 1.25
            events.append((t_ms, p_cls, slo, svc))

        for mode in ("UNBOUNDED_QUEUE", "ADAPTIVE_SHEDDING"):
            server_free_ms = 0.0
            admitted = 0
            shed = 0
            slo_ok = 0
            zombie_work = 0
            p_tot = {0: 0, 1: 0, 2: 0}
            p_ok = {0: 0, 1: 0, 2: 0}
            admitted_ttfts: List[float] = []

            # Priority-aware queue headroom caps for adaptive shedding
            # Reserve headroom so P0 is protected even at 5x overload
            shed_thresholds_ms = {
                0: p0_slo_ms * 0.85,  # Admit P0 if predicted TTFT <= 85% of P0 SLO
                1: p1_slo_ms * 0.65,  # Shed P1 earlier to keep buffer clean for P0
                2: p2_slo_ms * 0.35,  # Shed P2 aggressively as soon as queue builds
            }
            # Additional priority queue simulation for adaptive mode: maintain 3 priority queues
            if mode == "UNBOUNDED_QUEUE":
                for arr_ms, p_cls, slo_ms, svc_ms in events:
                    p_tot[p_cls] += 1
                    admitted += 1
                    start_ms = max(arr_ms, server_free_ms)
                    ttft_ms = (start_ms - arr_ms) + svc_ms
                    server_free_ms = start_ms + svc_ms
                    admitted_ttfts.append(ttft_ms)
                    if ttft_ms <= slo_ms:
                        slo_ok += 1
                        p_ok[p_cls] += 1
                    else:
                        zombie_work += 1
            else:
                # Priority-scheduled + predictive admission control
                pq: List[Tuple[int, float, float, float]] = []  # (p_cls, arr_ms, slo_ms, svc_ms)
                ev_idx = 0
                now_ms = 0.0
                queued_svc_ms = 0.0

                def drain_until(target_ms: float) -> None:
                    nonlocal now_ms, queued_svc_ms, slo_ok, zombie_work
                    while pq and now_ms <= target_ms:
                        pq.sort(key=lambda x: (x[0], x[1]))
                        p_c, a_ms, s_ms, sv_ms = pq.pop(0)
                        queued_svc_ms = max(0.0, queued_svc_ms - sv_ms)
                        st_ms = max(now_ms, a_ms)
                        ttft = (st_ms - a_ms) + sv_ms
                        now_ms = st_ms + sv_ms
                        admitted_ttfts.append(ttft)
                        if ttft <= s_ms:
                            slo_ok += 1
                            p_ok[p_c] += 1
                        else:
                            zombie_work += 1

                for arr_ms, p_cls, slo_ms, svc_ms in events:
                    p_tot[p_cls] += 1
                    drain_until(arr_ms)
                    # Predict wait for this priority class = remaining current job + same/higher priority queued work
                    rem_cur = max(0.0, now_ms - arr_ms)
                    ahead_ms = sum(x[3] for x in pq if x[0] <= p_cls)
                    pred_ttft_ms = rem_cur + ahead_ms + svc_ms
                    # Also cap total queue depth for lower classes so P0 never waits long behind P1/P2
                    total_q_ms = rem_cur + queued_svc_ms

                    admit_ok = pred_ttft_ms <= shed_thresholds_ms[p_cls]
                    if p_cls == 2 and total_q_ms > p0_slo_ms * 0.60:
                        admit_ok = False
                    elif p_cls == 1 and total_q_ms > p0_slo_ms * 1.10:
                        admit_ok = False

                    if admit_ok:
                        admitted += 1
                        pq.append((p_cls, arr_ms, slo_ms, svc_ms))
                        queued_svc_ms += svc_ms
                        if now_ms < arr_ms:
                            now_ms = arr_ms
                    else:
                        shed += 1

                drain_until(1e15)

            goodput_rps = slo_ok / duration_s
            results.append(
                OverloadSurgePoint(
                    surge_multiplier=mult,
                    offered_rps=offered_rps,
                    mode=mode,
                    admitted_count=admitted,
                    shed_429_count=shed,
                    slo_qualified_count=slo_ok,
                    goodput_rps=goodput_rps,
                    p0_slo_pass_rate=p_ok[0] / max(1, p_tot[0]),
                    p1_slo_pass_rate=p_ok[1] / max(1, p_tot[1]),
                    p2_slo_pass_rate=p_ok[2] / max(1, p_tot[2]),
                    wasted_zombie_work_frac=zombie_work / max(1, admitted),
                    ttft_p99_admitted_ms=percentile(admitted_ttfts, 99.0),
                )
            )

    return results


def evaluate_framework5_disagg(
    deployment_name: str,
    fleet_gpus: int,
    recommended_topology: str,
    pd_split_label: str,
    interconnect: str,
    estimated_goodput_rps: float,
    goodput_gain_pct: float,
    kv_transfer_pct_of_ttft: float,
    p0_surge_slo_rate: float,
    jains_fairness: float,
    has_adaptive_shedding: bool = True,
    scheduler_policy: str = "VTC_FAIR",
) -> Framework5DisaggCard:
    """Extended Framework 5 promotion gate for disaggregated P/D and SLA-aware scheduling."""
    gates = {
        "G1_min_fleet_granularity": fleet_gpus >= 4 if recommended_topology == "DISAGGREGATED_PD" else True,
        "G2_goodput_gain_ge_20pct": (goodput_gain_pct >= 20.0) if recommended_topology == "DISAGGREGATED_PD" else True,
        "G3_kv_xfer_under_20pct_ttft": (kv_transfer_pct_of_ttft <= 20.0) if recommended_topology == "DISAGGREGATED_PD" else True,
        "G4_tenant_fairness_ge_085": jains_fairness >= 0.85,
        "G5_surge_p0_protection_ge_95pct": has_adaptive_shedding and p0_surge_slo_rate >= 0.95,
    }

    rationale: List[str] = []
    if recommended_topology == "AGGREGATED_CHUNKED_PREFILL":
        verdict = "STAY_AGGREGATED" if (gates["G4_tenant_fairness_ge_085"] and gates["G5_surge_p0_protection_ge_95pct"]) else "BLOCK"
        rationale.append(
            f"Fleet size ({fleet_gpus} GPUs) or workload ratio makes aggregated chunked prefill superior "
            f"(disagg delta {goodput_gain_pct:+.1f}%); retain single-pool simplicity with VTC + adaptive shedding."
        )
    elif all(gates.values()):
        verdict = "PROMOTE"
        rationale.append(
            f"All 5 Framework-5 Extended gates pass: +{goodput_gain_pct:.1f}% goodput via {pd_split_label}, "
            f"KV transfer {kv_transfer_pct_of_ttft:.1f}% of TTFT, Jain fairness {jains_fairness:.3f}, "
            f"P0 3x-surge protection {p0_surge_slo_rate*100:.1f}%."
        )
    else:
        verdict = "BLOCK"
        failed = [k for k, v in gates.items() if not v]
        rationale.append(f"Blocked on Framework-5 Extended gates: {', '.join(failed)}.")

    return Framework5DisaggCard(
        deployment_name=deployment_name,
        fleet_gpus=fleet_gpus,
        recommended_topology=recommended_topology,
        pd_split_label=pd_split_label,
        interconnect=interconnect,
        scheduler_policy=scheduler_policy,
        overload_control="ADAPTIVE_SHEDDING" if has_adaptive_shedding else "UNBOUNDED_QUEUE",
        estimated_goodput_rps=estimated_goodput_rps,
        p0_surge_slo_rate=p0_surge_slo_rate,
        jains_fairness=jains_fairness,
        gates_passed=gates,
        overall_verdict=verdict,
        rationale=rationale,
    )
