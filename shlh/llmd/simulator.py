"""Deterministic discrete-event simulators for llm-d scheduling, P/D handoff, and flow control.

Provides CPU-runnable (Tier T0) simulations of:
1. EPP composite scoring (prefix-cache + KV utilisation + queue depth + LoRA affinity)
   versus round-robin, least-queue, and naive sticky prefix routing.
2. Co-located chunked-prefill serving versus P/D disaggregation with NIXL KV handoff
   over 25 Gbps TCP versus 200 Gbps RoCEv2 RDMA.
3. Multi-tenant EPP flow control (priority bands + Deficit Round Robin + SLO load shedding)
   under a synthetic Saffron Ledger month-end traffic burst.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

from .paths import ClusterFabric, ModelArchitecture, compute_nixl_handoff_ms


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _jain_fairness(values: Sequence[float]) -> float:
    if not values:
        return 1.0
    total = sum(values)
    sq_total = sum(v * v for v in values)
    if sq_total <= 0:
        return 1.0
    return (total * total) / (len(values) * sq_total)


@dataclass(frozen=True)
class RoutingPolicyConfig:
    """Weights for the llm-d EPP composite endpoint scorer."""

    policy_name: str  # round_robin | least_queue | sticky_prefix_only | llmd_epp_composite
    w_prefix: float = 0.35
    w_kv: float = 0.25
    w_queue: float = 0.30
    w_lora: float = 0.10
    queue_cap: int = 4
    kv_capacity_blocks: int = 10  # Warm prefix-group slots per pod (fleet 4x10=40 > working set 32)


@dataclass(frozen=True)
class RoutingMetrics:
    """Aggregated performance of an EPP routing policy across simulated requests."""

    policy_name: str
    num_requests: int
    prefix_hit_rate: float
    lora_hit_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    goodput_pct: float
    load_skew_max_over_mean: float
    max_queue_depth: int


def simulate_prefix_routing(
    config: RoutingPolicyConfig,
    num_pods: int = 4,
    num_requests: int = 800,
    arrival_rps: float = 10.5,
    num_hot_prefixes: int = 32,
    num_loras: int = 4,
    loras_per_pod: int = 2,
    prompt_tokens: int = 6144,
    shared_prefix_tokens: int = 4608,
    prefill_tok_s: float = 14000.0,
    ttft_slo_ms: float = 550.0,
    hot_prefix_prob: float = 0.38,
    seed: int = 20261203,
) -> RoutingMetrics:
    """Simulate request routing across N vLLM replicas with KV-event prefix tracking.

    Notice how `hot_prefix_prob` models realistic skew (e.g., Saffron's shared
    policy/tax system prompt dominating traffic): `sticky_prefix_only` routes all
    hot requests onto the single pod holding that prefix, triggering severe queueing,
    while `round_robin` scatters prefixes and loses cache reuse. `llmd_epp_composite`
    balances prefix affinity against live queue depth and KV utilisation.
    """
    if num_pods <= 0 or num_requests <= 0:
        raise ValueError("num_pods and num_requests must be positive")
    rng = random.Random(seed)

    # Pod state: busy_until timestamp (s), LRU prefix cache list, resident LoRAs, served count
    pod_busy_until = [0.0 for _ in range(num_pods)]
    pod_prefix_lru: List[List[int]] = [[] for _ in range(num_pods)]
    pod_loras: List[set] = [
        set((p + k) % num_loras for k in range(min(loras_per_pod, num_loras)))
        for p in range(num_pods)
    ]
    pod_counts = [0 for _ in range(num_pods)]
    pod_active_reqs: List[List[float]] = [[] for _ in range(num_pods)]

    ttft_list: List[float] = []
    prefix_hits = 0
    lora_hits = 0
    slo_met = 0
    max_q_seen = 0

    now = 0.0
    rr_cursor = 0

    for _ in range(num_requests):
        # Poisson inter-arrival time
        now += rng.expovariate(arrival_rps)
        # Skewed prefix selection (prefix 0 is the hot shared system prompt)
        if rng.random() < hot_prefix_prob:
            prefix_id = 0
        else:
            prefix_id = rng.randint(1, max(1, num_hot_prefixes - 1))
        lora_id = prefix_id % num_loras

        # Expire finished requests on each pod to get live queue depth & KV utilisation
        q_depths: List[int] = []
        kv_utils: List[float] = []
        for p in range(num_pods):
            pod_active_reqs[p] = [t for t in pod_active_reqs[p] if t > now]
            qd = len(pod_active_reqs[p])
            q_depths.append(qd)
            if qd > max_q_seen:
                max_q_seen = qd
            kv_utils.append(min(1.0, (qd * 0.14) + (len(pod_prefix_lru[p]) / (config.kv_capacity_blocks * 4.0))))

        # Choose target pod according to policy
        if config.policy_name == "round_robin":
            chosen = rr_cursor % num_pods
            rr_cursor += 1
        elif config.policy_name == "least_queue":
            chosen = min(range(num_pods), key=lambda p: (q_depths[p], pod_busy_until[p], p))
        elif config.policy_name == "sticky_prefix_only":
            # Always route to deterministic owner of prefix_id (maximises cache hit, causes hot-spot)
            chosen = prefix_id % num_pods
        elif config.policy_name == "llmd_epp_composite":
            best_score = -1e9
            chosen = 0
            for p in range(num_pods):
                h_prefix = 1.0 if prefix_id in pod_prefix_lru[p] else 0.0
                a_lora = 1.0 if lora_id in pod_loras[p] else 0.0
                q_term = 1.0 - min(1.0, q_depths[p] / float(max(1, config.queue_cap)))
                kv_term = 1.0 - kv_utils[p]
                score = (
                    config.w_prefix * h_prefix
                    + config.w_kv * kv_term
                    + config.w_queue * q_term
                    + config.w_lora * a_lora
                )
                # Slight deterministic tie-break on least busy
                score -= 1e-4 * max(0.0, pod_busy_until[p] - now)
                if score > best_score:
                    best_score = score
                    chosen = p
        else:
            raise ValueError(f"Unknown routing policy: {config.policy_name}")

        # Evaluate prefix hit & LoRA hit on chosen pod
        is_prefix_hit = prefix_id in pod_prefix_lru[chosen]
        is_lora_hit = lora_id in pod_loras[chosen]
        if is_prefix_hit:
            prefix_hits += 1
            pod_prefix_lru[chosen].remove(prefix_id)
            pod_prefix_lru[chosen].append(prefix_id)
        else:
            pod_prefix_lru[chosen].append(prefix_id)
            if len(pod_prefix_lru[chosen]) > config.kv_capacity_blocks:
                pod_prefix_lru[chosen].pop(0)

        if is_lora_hit:
            lora_hits += 1
            lora_swap_ms = 0.0
        else:
            lora_swap_ms = 18.0  # Host-to-HBM LoRA adapter load penalty
            # LRU update on LoRA slot if full
            if len(pod_loras[chosen]) >= loras_per_pod and pod_loras[chosen]:
                pod_loras[chosen].pop()
            pod_loras[chosen].add(lora_id)

        uncached_tokens = (prompt_tokens - shared_prefix_tokens) if is_prefix_hit else prompt_tokens
        prefill_s = uncached_tokens / prefill_tok_s
        epp_ms = 2.5 if config.policy_name == "llmd_epp_composite" else 0.6

        # Serialised prefill service on the pod (decode runs overlapped, adding ~15% contention)
        start_t = max(now, pod_busy_until[chosen])
        queue_wait_ms = (start_t - now) * 1000.0
        service_s = prefill_s * (1.0 + 0.08 * q_depths[chosen]) + (lora_swap_ms / 1000.0)
        finish_prefill_t = start_t + service_s
        pod_busy_until[chosen] = finish_prefill_t
        # Active slot stays occupied through simulated decode phase (~0.22 s)
        pod_active_reqs[chosen].append(finish_prefill_t + 0.22)
        pod_counts[chosen] += 1

        ttft_ms = queue_wait_ms + (service_s * 1000.0) + epp_ms
        ttft_list.append(ttft_ms)
        if ttft_ms <= ttft_slo_ms:
            slo_met += 1

    mean_count = sum(pod_counts) / float(num_pods)
    skew = max(pod_counts) / mean_count if mean_count > 0 else 1.0

    return RoutingMetrics(
        policy_name=config.policy_name,
        num_requests=num_requests,
        prefix_hit_rate=round(prefix_hits / num_requests, 4),
        lora_hit_rate=round(lora_hits / num_requests, 4),
        ttft_p50_ms=round(_percentile(ttft_list, 50), 2),
        ttft_p95_ms=round(_percentile(ttft_list, 95), 2),
        ttft_p99_ms=round(_percentile(ttft_list, 99), 2),
        goodput_pct=round((slo_met / num_requests) * 100.0, 2),
        load_skew_max_over_mean=round(skew, 3),
        max_queue_depth=max_q_seen,
    )


@dataclass(frozen=True)
class PDSimConfig:
    """Configuration for co-located vs P/D disaggregation simulation."""

    mode: str  # colocated | pd_disaggregated
    total_gpus: int = 12
    prefill_gpus: int = 4
    decode_gpus: int = 8
    num_requests: int = 600
    arrival_rps: float = 7.5
    long_prompt_prob: float = 0.40  # Fraction of requests that are long RAG/coding prompts
    short_prompt_tokens: int = 1800
    long_prompt_tokens: int = 12000
    mean_output_tokens: int = 320
    prefix_hit_prob: float = 0.50
    ttft_slo_ms: float = 1000.0
    itl_slo_ms: float = 45.0
    seed: int = 20261204


@dataclass(frozen=True)
class PDSimResult:
    """Latency and SLO goodput outcomes from P/D vs co-located simulation."""

    mode: str
    fabric_label: str
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p99_ms: float
    nixl_handoff_p50_ms: float
    nixl_handoff_p99_ms: float
    ttft_slo_pass_pct: float
    itl_slo_pass_pct: float
    joint_goodput_pct: float


def simulate_pd_vs_colocated(
    config: PDSimConfig,
    model: ModelArchitecture,
    fabric: ClusterFabric,
) -> PDSimResult:
    """Simulate mixed short/long requests under co-located chunked prefill vs P/D NIXL."""
    if config.mode not in ("colocated", "pd_disaggregated"):
        raise ValueError(f"Unsupported mode: {config.mode}")
    if config.mode == "pd_disaggregated" and (config.prefill_gpus <= 0 or config.decode_gpus <= 0):
        raise ValueError("P/D mode requires positive prefill_gpus and decode_gpus")

    rng = random.Random(config.seed)
    base_itl_ms = 1000.0 / model.decode_tok_s_per_gpu_at_batch1

    ttfts: List[float] = []
    itls: List[float] = []
    handoffs: List[float] = []
    ttft_pass = 0
    itl_pass = 0
    joint_pass = 0

    if config.mode == "colocated":
        num_pods = config.total_gpus // model.min_gpus_per_replica
        pod_busy = [0.0 for _ in range(num_pods)]
        now = 0.0
        for _ in range(config.num_requests):
            now += rng.expovariate(config.arrival_rps)
            is_long = rng.random() < config.long_prompt_prob
            prompt_len = config.long_prompt_tokens if is_long else config.short_prompt_tokens
            hit_frac = 0.45 if rng.random() < config.prefix_hit_prob else 0.0
            uncached = int(prompt_len * (1.0 - hit_frac))

            chosen = min(range(num_pods), key=lambda p: pod_busy[p])
            start_t = max(now, pod_busy[chosen])
            q_ms = (start_t - now) * 1000.0
            prefill_s = uncached / (model.prefill_tok_s_per_gpu * model.min_gpus_per_replica)
            pod_busy[chosen] = start_t + prefill_s

            ttft_ms = q_ms + prefill_s * 1000.0 + 3.0
            # Co-located chunked prefill interference: concurrent long prefills stall active decode steps
            concurrent_long = 1 if rng.random() < min(0.95, config.long_prompt_prob * 1.35) else 0
            stall_ms = (
                (0.0044 * config.long_prompt_tokens * rng.uniform(0.65, 1.25))
                if concurrent_long
                else rng.uniform(2.0, 9.0)
            )
            itl_ms = base_itl_ms * rng.uniform(1.05, 1.30) + stall_ms

            ttfts.append(ttft_ms)
            itls.append(itl_ms)
            handoffs.append(0.0)
            t_ok = ttft_ms <= config.ttft_slo_ms
            i_ok = itl_ms <= config.itl_slo_ms
            ttft_pass += int(t_ok)
            itl_pass += int(i_ok)
            joint_pass += int(t_ok and i_ok)
    else:
        p_pods = config.prefill_gpus // model.min_gpus_per_replica
        d_pods = config.decode_gpus // model.min_gpus_per_replica
        p_busy = [0.0 for _ in range(p_pods)]
        d_active: List[List[float]] = [[] for _ in range(d_pods)]
        now = 0.0
        for _ in range(config.num_requests):
            now += rng.expovariate(config.arrival_rps)
            is_long = rng.random() < config.long_prompt_prob
            prompt_len = config.long_prompt_tokens if is_long else config.short_prompt_tokens
            p_hit_frac = 0.50 if rng.random() < config.prefix_hit_prob else 0.0
            uncached_p = int(prompt_len * (1.0 - p_hit_frac))

            p_chosen = min(range(p_pods), key=lambda p: p_busy[p])
            start_p = max(now, p_busy[p_chosen])
            q_p_ms = (start_p - now) * 1000.0
            prefill_s = uncached_p / (model.prefill_tok_s_per_gpu * model.min_gpus_per_replica)
            p_busy[p_chosen] = start_p + prefill_s

            # NIXL KV transfer from chosen Prefill pod to least-loaded Decode pod
            d_hit_tokens = int(prompt_len * (0.35 if rng.random() < config.prefix_hit_prob else 0.0))
            ho = compute_nixl_handoff_ms(model, fabric, prompt_len, cached_prefix_tokens=d_hit_tokens)
            # Slight network jitter (+/- 12%)
            ho_ms = ho["total_handoff_ms"] * rng.uniform(0.92, 1.12)

            arrive_d = start_p + prefill_s + (ho_ms / 1000.0)
            for d in range(d_pods):
                d_active[d] = [t for t in d_active[d] if t > arrive_d]
            d_chosen = min(range(d_pods), key=lambda d: len(d_active[d]))
            batch_load = len(d_active[d_chosen])

            # Pure decode pod: ITL grows gently with decode batch size, zero prefill-chunk stall!
            itl_ms = base_itl_ms * (1.0 + 0.032 * batch_load) * rng.uniform(0.96, 1.12)
            decode_dur_s = (config.mean_output_tokens * itl_ms) / 1000.0
            d_active[d_chosen].append(arrive_d + decode_dur_s)

            ttft_ms = q_p_ms + prefill_s * 1000.0 + ho_ms + 3.5
            ttfts.append(ttft_ms)
            itls.append(itl_ms)
            handoffs.append(ho_ms)
            t_ok = ttft_ms <= config.ttft_slo_ms
            i_ok = itl_ms <= config.itl_slo_ms
            ttft_pass += int(t_ok)
            itl_pass += int(i_ok)
            joint_pass += int(t_ok and i_ok)

    n = float(config.num_requests)
    return PDSimResult(
        mode=config.mode,
        fabric_label=f"{fabric.interconnect_gbps:.0f}Gbps {'RDMA' if fabric.rdma_enabled else 'TCP'}",
        ttft_p50_ms=round(_percentile(ttfts, 50), 2),
        ttft_p99_ms=round(_percentile(ttfts, 99), 2),
        itl_p50_ms=round(_percentile(itls, 50), 2),
        itl_p99_ms=round(_percentile(itls, 99), 2),
        nixl_handoff_p50_ms=round(_percentile(handoffs, 50), 2),
        nixl_handoff_p99_ms=round(_percentile(handoffs, 99), 2),
        ttft_slo_pass_pct=round((ttft_pass / n) * 100.0, 2),
        itl_slo_pass_pct=round((itl_pass / n) * 100.0, 2),
        joint_goodput_pct=round((joint_pass / n) * 100.0, 2),
    )


@dataclass(frozen=True)
class TenantSpec:
    """Workload tenant specification for EPP flow control & fairness simulation."""

    tenant_id: str
    priority: int  # Higher value = higher priority (e.g., 10=critical, 5=standard, 1=batch)
    weight: float  # DRR fairness weight within same priority band
    arrival_rps: float
    service_ms: float  # Mean prefill+slot service time
    ttft_slo_ms: float


@dataclass(frozen=True)
class FlowControlConfig:
    """Gateway EPP flow control mode and shedding thresholds."""

    mode: str  # unprotected_fifo | epp_flow_control
    fleet_service_capacity_slots: int = 4
    max_queue_wait_ms_shed_batch: float = 400.0
    max_queue_wait_ms_shed_standard: float = 900.0
    duration_s: float = 40.0
    seed: int = 20261205


@dataclass(frozen=True)
class FlowControlMetrics:
    """Per-tenant and aggregate fairness/goodput outputs of EPP flow control."""

    mode: str
    total_arrived: int
    total_admitted: int
    total_shed_429: int
    overall_goodput_pct: float
    critical_ttft_p99_ms: float
    critical_slo_pass_pct: float
    standard_jain_fairness: float
    per_tenant: Dict[str, Dict[str, float]]


def simulate_flow_control(
    tenants: Sequence[TenantSpec],
    config: FlowControlConfig,
) -> FlowControlMetrics:
    """Simulate multi-tenant burst contention with FIFO vs EPP Priority + DRR + Load Shedding."""
    if not tenants:
        raise ValueError("At least one tenant is required")
    if config.mode not in ("unprotected_fifo", "epp_flow_control"):
        raise ValueError(f"Unsupported flow control mode: {config.mode}")

    rng = random.Random(config.seed)
    # Generate all arrival events deterministically
    # Tuple: (arrival_time_s, tenant_index, service_time_s)
    arrivals: List[Tuple[float, int, float]] = []
    for idx, t in enumerate(tenants):
        t_cur = 0.0
        while True:
            t_cur += rng.expovariate(t.arrival_rps)
            if t_cur > config.duration_s:
                break
            svc = max(0.015, rng.gauss(t.service_ms, t.service_ms * 0.15) / 1000.0)
            arrivals.append((t_cur, idx, svc))
    arrivals.sort(key=lambda x: x[0])

    # Discrete-event server slots + waiting queue
    slot_free_at = [0.0 for _ in range(config.fleet_service_capacity_slots)]
    waiting: List[Tuple[float, int, float]] = []  # (arrival_s, tenant_idx, svc_s)
    drr_deficit = {idx: 0.0 for idx in range(len(tenants))}

    per_t_arrived = {t.tenant_id: 0 for t in tenants}
    per_t_admitted = {t.tenant_id: 0 for t in tenants}
    per_t_shed = {t.tenant_id: 0 for t in tenants}
    per_t_slo_ok = {t.tenant_id: 0 for t in tenants}
    per_t_ttfts: Dict[str, List[float]] = {t.tenant_id: [] for t in tenants}

    def _estimate_backlog_ms(now_s: float) -> float:
        queued_work_s = sum(item[2] for item in waiting)
        in_flight_s = sum(max(0.0, ft - now_s) for ft in slot_free_at)
        return ((queued_work_s + in_flight_s) / float(config.fleet_service_capacity_slots)) * 1000.0

    def _dispatch_ready(up_to_t: float) -> None:
        while waiting:
            earliest_slot = min(range(len(slot_free_at)), key=lambda i: slot_free_at[i])
            if slot_free_at[earliest_slot] > up_to_t:
                break
            dispatch_t = max(slot_free_at[earliest_slot], min(item[0] for item in waiting))
            if dispatch_t > up_to_t:
                break
            # Select next request from waiting queue
            if config.mode == "unprotected_fifo":
                pick_idx = 0
            else:
                # Strict priority band first; within highest present priority band, DRR by tenant weight
                max_prio = max(tenants[item[1]].priority for item in waiting)
                band_indices = [i for i, item in enumerate(waiting) if tenants[item[1]].priority == max_prio]
                # Credit DRR deficit to active tenants in this band
                active_t_ids = {waiting[i][1] for i in band_indices}
                for tid in active_t_ids:
                    drr_deficit[tid] += tenants[tid].weight * 0.25
                # Pick queued item whose tenant holds highest deficit (tie-break earliest arrival)
                pick_idx = max(
                    band_indices,
                    key=lambda i: (drr_deficit[waiting[i][1]], -waiting[i][0]),
                )
                chosen_tid = waiting[pick_idx][1]
                drr_deficit[chosen_tid] -= waiting[pick_idx][2]

            arr_t, t_idx, svc_s = waiting.pop(pick_idx)
            start_t = max(arr_t, slot_free_at[earliest_slot])
            slot_free_at[earliest_slot] = start_t + svc_s
            wait_ms = (start_t - arr_t) * 1000.0
            ttft_ms = wait_ms + (svc_s * 1000.0)
            spec = tenants[t_idx]
            per_t_admitted[spec.tenant_id] += 1
            per_t_ttfts[spec.tenant_id].append(ttft_ms)
            if ttft_ms <= spec.ttft_slo_ms:
                per_t_slo_ok[spec.tenant_id] += 1

    for arr_t, t_idx, svc_s in arrivals:
        _dispatch_ready(arr_t)
        spec = tenants[t_idx]
        per_t_arrived[spec.tenant_id] += 1

        if config.mode == "epp_flow_control":
            est_wait_ms = _estimate_backlog_ms(arr_t)
            if spec.priority <= 1 and est_wait_ms > config.max_queue_wait_ms_shed_batch:
                per_t_shed[spec.tenant_id] += 1
                continue
            if 1 < spec.priority < 10 and est_wait_ms > config.max_queue_wait_ms_shed_standard:
                per_t_shed[spec.tenant_id] += 1
                continue

        waiting.append((arr_t, t_idx, svc_s))

    # Drain remaining queue
    _dispatch_ready(1e9)

    total_arrived = sum(per_t_arrived.values())
    total_admitted = sum(per_t_admitted.values())
    total_shed = sum(per_t_shed.values())
    total_slo_ok = sum(per_t_slo_ok.values())

    critical_ttfts: List[float] = []
    critical_arr = 0
    critical_ok = 0
    standard_rates: List[float] = []
    per_tenant_out: Dict[str, Dict[str, float]] = {}

    for spec in tenants:
        tid = spec.tenant_id
        arr = per_t_arrived[tid]
        adm = per_t_admitted[tid]
        ok = per_t_slo_ok[tid]
        p99 = _percentile(per_t_ttfts[tid], 99) if per_t_ttfts[tid] else 0.0
        p50 = _percentile(per_t_ttfts[tid], 50) if per_t_ttfts[tid] else 0.0
        slo_pct = (ok / arr * 100.0) if arr > 0 else 100.0
        per_tenant_out[tid] = {
            "priority": float(spec.priority),
            "arrived": float(arr),
            "admitted": float(adm),
            "shed_429": float(per_t_shed[tid]),
            "ttft_p50_ms": round(p50, 2),
            "ttft_p99_ms": round(p99, 2),
            "slo_pass_pct": round(slo_pct, 2),
        }
        if spec.priority >= 10:
            critical_ttfts.extend(per_t_ttfts[tid])
            critical_arr += arr
            critical_ok += ok
        elif 1 < spec.priority < 10:
            standard_rates.append(adm / max(1.0, float(arr)))

    return FlowControlMetrics(
        mode=config.mode,
        total_arrived=total_arrived,
        total_admitted=total_admitted,
        total_shed_429=total_shed,
        overall_goodput_pct=round((total_slo_ok / max(1, total_arrived)) * 100.0, 2),
        critical_ttft_p99_ms=round(_percentile(critical_ttfts, 99), 2),
        critical_slo_pass_pct=round((critical_ok / max(1, critical_arr)) * 100.0, 2),
        standard_jain_fairness=round(_jain_fairness(standard_rates), 4),
        per_tenant=per_tenant_out,
    )
