"""Bulkhead capacity-partitioning, queue-interference, and EU failover simulator.

Models three GPU-pool isolation topologies under bursty batch invoice dumps:
  1. Unpartitioned FIFO shared pool (interactive + batch compete on same GPUs).
  2. Logical priority queue on shared GPUs (non-preemptive prefill HoL blocking
     + KV-cache churn still leak batch bursts into interactive p99 TTFT).
  3. Physical GPU bulkhead isolation (dedicated interactive pool + dedicated batch pool).

Also models ADR-0002 warm-standby EU failover readiness against a 30-working-day SLA.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class SimRequest:
    """One synthetic arrival event in the discrete-event bulkhead simulator."""

    arrival_s: float
    workload: str
    is_interactive: bool
    prefill_s: float
    decode_s: float
    slo_ttft_ms: float


@dataclass(frozen=True)
class BulkheadSimResult:
    """Latency, SLO compliance, and utilisation metrics for one topology & burst factor."""

    topology: str
    batch_burst_multiplier: float
    interactive_count: int
    batch_count: int
    interactive_p50_ttft_ms: float
    interactive_p95_ttft_ms: float
    interactive_p99_ttft_ms: float
    interactive_max_ttft_ms: float
    interactive_slo_pass_pct: float
    batch_p99_queue_ms: float
    batch_throughput_rps: float


@dataclass(frozen=True)
class EUFailoverReport:
    """Warm-standby EU failover timeline and contract drain verification (ADR-0002)."""

    continuity_sla_working_days: int
    exit_steps_working_days: Dict[str, float]
    total_exit_working_days: float
    sla_passed: bool
    eu_contracts_per_day: float
    gpu_hours_per_fallback_day: float
    fallback_day_manual_avoided_usd: float
    monthly_standby_upkeep_usd: float
    warm_boot_and_smoke_minutes: float


def generate_mixed_traffic(
    duration_s: float = 1_800.0,
    interactive_rps: float = 4.2,
    base_batch_rps: float = 6.0,
    batch_burst_multiplier: float = 3.0,
    seed: int = 20261128,
) -> List[SimRequest]:
    """Generate deterministic Poisson interactive arrivals + bursty ERP batch dumps."""
    rng = np.random.default_rng(seed)
    reqs: List[SimRequest] = []

    # Interactive stream: tax_notice_triage + email_drafting (short prefill, strict 400 ms SLO)
    t = 0.0
    while t < duration_s:
        t += float(rng.exponential(1.0 / interactive_rps))
        if t >= duration_s:
            break
        prefill_s = float(np.clip(rng.lognormal(np.log(0.055), 0.30), 0.02, 0.25))
        decode_s = float(np.clip(rng.lognormal(np.log(0.11), 0.35), 0.03, 0.45))
        reqs.append(
            SimRequest(
                arrival_s=t,
                workload="tax_notice_triage",
                is_interactive=True,
                prefill_s=prefill_s,
                decode_s=decode_s,
                slo_ttft_ms=400.0,
            )
        )

    # Batch stream: invoice_extraction (heavy vision-encoder + VLM prefill chunks)
    # Burst occurs in two ERP dump windows: [300s, 720s] and [1100s, 1460s]
    t = 0.0
    while t < duration_s:
        in_burst = (300.0 <= t <= 720.0) or (1_100.0 <= t <= 1_460.0)
        rate = base_batch_rps * (batch_burst_multiplier if in_burst else 0.55)
        t += float(rng.exponential(1.0 / max(0.1, rate)))
        if t >= duration_s:
            break
        # Multimodal invoice pages require heavier ViT + text prefill
        prefill_s = float(np.clip(rng.lognormal(np.log(0.24), 0.35), 0.09, 0.95))
        decode_s = float(np.clip(rng.lognormal(np.log(0.18), 0.30), 0.06, 0.65))
        reqs.append(
            SimRequest(
                arrival_s=t,
                workload="invoice_extraction",
                is_interactive=False,
                prefill_s=prefill_s,
                decode_s=decode_s,
                slo_ttft_ms=5_000.0,
            )
        )

    reqs.sort(key=lambda r: r.arrival_s)
    return reqs


def _simulate_pool_queue(
    requests: List[SimRequest],
    num_servers: int,
    priority_interactive: bool,
    kv_eviction_penalty_s: float = 0.0,
) -> Tuple[List[float], List[float]]:
    """Run a deterministic M/G/c-style continuous-batching slot queue.

    Each GPU exposes parallel prefill/decode execution slots modelled as ``num_servers``
    effective service lanes. When ``priority_interactive`` is True, waiting interactive
    requests jump ahead of waiting batch requests, but cannot preempt an already
    running multimodal prefill chunk and incur ``kv_eviction_penalty_s`` if batch
    traffic displaced prefix KV blocks.
    """
    if num_servers < 1:
        raise ValueError("num_servers must be >= 1")

    # Min-heap of server free times
    free_times = [0.0] * num_servers
    heapq.heapify(free_times)

    # Waiting queue: (priority_key, arrival_s, seq_id, request)
    waiting: List[Tuple[int, float, int, SimRequest]] = []
    idx = 0
    n = len(requests)
    seq_counter = 0

    interactive_ttft_ms: List[float] = []
    batch_queue_ms: List[float] = []

    while idx < n or waiting:
        earliest_free = free_times[0]

        # Enqueue all arrivals up to earliest_free (or next arrival if queue empty)
        if not waiting and idx < n and requests[idx].arrival_s > earliest_free:
            # Advance servers that are already idle to next arrival
            next_arr = requests[idx].arrival_s
            while free_times[0] < next_arr:
                heapq.heapreplace(free_times, next_arr)
            earliest_free = free_times[0]

        while idx < n and requests[idx].arrival_s <= earliest_free:
            r = requests[idx]
            prio = 0 if (priority_interactive and r.is_interactive) else 1
            heapq.heappush(waiting, (prio, r.arrival_s, seq_counter, r))
            seq_counter += 1
            idx += 1

        if not waiting:
            continue

        _, _, _, req = heapq.heappop(waiting)
        start_s = heapq.heappop(free_times)
        wait_s = max(0.0, start_s - req.arrival_s)

        # In shared priority mode under heavy batch queue depth, KV cache eviction
        # forces re-prefill of cached prefix tokens.
        extra_prefill = (
            kv_eviction_penalty_s
            if (priority_interactive and req.is_interactive and len(waiting) >= 6)
            else 0.0
        )
        ttft_s = wait_s + req.prefill_s + extra_prefill
        # Continuous batching overlaps decode across multiple concurrent sequences;
        # effective lane occupancy is prefill + 0.35 * decode.
        lane_busy_s = req.prefill_s + extra_prefill + 0.35 * req.decode_s
        finish_s = start_s + lane_busy_s
        heapq.heappush(free_times, finish_s)

        if req.is_interactive:
            interactive_ttft_ms.append(ttft_s * 1_000.0)
        else:
            batch_queue_ms.append(wait_s * 1_000.0)

    return interactive_ttft_ms, batch_queue_ms


def run_bulkhead_comparison(
    batch_burst_multiplier: float = 3.0,
    duration_s: float = 1_800.0,
    seed: int = 20261128,
) -> List[BulkheadSimResult]:
    """Compare Shared FIFO, Shared Priority, and Physical Bulkhead on identical arrivals.

    Total compute budget is held fixed at 4 H100 GPUs across all three topologies
    (e.g., 4 shared GPUs vs 2 interactive GPUs + 2 batch GPUs) so the comparison
    measures pure architectural isolation rather than extra hardware spend!
    """
    reqs = generate_mixed_traffic(
        duration_s=duration_s,
        interactive_rps=4.2,
        base_batch_rps=6.0,
        batch_burst_multiplier=batch_burst_multiplier,
        seed=seed,
    )
    n_inter = sum(1 for r in reqs if r.is_interactive)
    n_batch = len(reqs) - n_inter

    # Model 4 GPUs = 4 effective prefill/compute lanes (1 per GPU)
    # 1. Shared FIFO on 4 GPUs
    fifo_i, fifo_b = _simulate_pool_queue(reqs, num_servers=4, priority_interactive=False)

    # 2. Shared Priority Queue on 4 GPUs (still vulnerable to HoL prefill & KV churn)
    prio_i, prio_b = _simulate_pool_queue(
        reqs, num_servers=4, priority_interactive=True, kv_eviction_penalty_s=0.14
    )

    # 3. Physical Bulkhead: 2 GPUs dedicated interactive + 2 GPUs dedicated batch
    inter_reqs = [r for r in reqs if r.is_interactive]
    batch_reqs = [r for r in reqs if not r.is_interactive]
    bh_i, _ = _simulate_pool_queue(inter_reqs, num_servers=2, priority_interactive=False)
    _, bh_b = _simulate_pool_queue(batch_reqs, num_servers=2, priority_interactive=False)

    def _summarise(name: str, i_ms: List[float], b_ms: List[float]) -> BulkheadSimResult:
        arr_i = np.array(i_ms, dtype=float)
        arr_b = np.array(b_ms, dtype=float) if b_ms else np.array([0.0])
        slo_pass = float(np.mean(arr_i <= 400.0) * 100.0)
        return BulkheadSimResult(
            topology=name,
            batch_burst_multiplier=batch_burst_multiplier,
            interactive_count=n_inter,
            batch_count=n_batch,
            interactive_p50_ttft_ms=round(float(np.percentile(arr_i, 50)), 1),
            interactive_p95_ttft_ms=round(float(np.percentile(arr_i, 95)), 1),
            interactive_p99_ttft_ms=round(float(np.percentile(arr_i, 99)), 1),
            interactive_max_ttft_ms=round(float(np.max(arr_i)), 1),
            interactive_slo_pass_pct=round(slo_pass, 2),
            batch_p99_queue_ms=round(float(np.percentile(arr_b, 99)), 1),
            batch_throughput_rps=round(n_batch / duration_s, 2),
        )

    return [
        _summarise("shared_fifo_4gpu", fifo_i, fifo_b),
        _summarise("shared_priority_4gpu", prio_i, prio_b),
        _summarise("physical_bulkhead_2plus2gpu", bh_i, bh_b),
    ]


def sweep_burst_interference(
    multipliers: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0),
    seed: int = 20261128,
) -> List[dict]:
    """Sweep batch burst multiplier to trace p99 TTFT cliff across topologies."""
    rows = []
    for m in multipliers:
        res = run_bulkhead_comparison(batch_burst_multiplier=m, duration_s=1_800.0, seed=seed)
        row = {"burst_multiplier": m}
        for r in res:
            row[f"{r.topology}_p99_ms"] = r.interactive_p99_ttft_ms
            row[f"{r.topology}_slo_pct"] = r.interactive_slo_pass_pct
        rows.append(row)
    return rows


def simulate_eu_failover(
    eu_monthly_contracts: int = 2_400,  # 40% of 6,000 monthly contracts
    working_days_per_month: int = 21,
    manual_review_usd_per_contract: float = 25.0,
    continuity_sla_working_days: int = 30,
) -> EUFailoverReport:
    """Verify ADR-0002 warm-standby EU failover timeline and capacity (Ch 4 & Ch 8 continuity)."""
    contracts_per_day = eu_monthly_contracts / working_days_per_month  # 114.29/day
    # Chapter 8 lower bound: 0.47 GPU-hours per fallback day on 1x H100 (Gemma 4 31B FP8)
    # Apply 1.6x practical operational overhead -> 0.75 GPU-hours/day
    gpu_hours_per_day = round(0.47 * (contracts_per_day / 114.2857) * 1.60, 2)

    exit_steps = {
        "eu_tenant_trigger_and_freeze": 0.5,
        "standby_h100_provision_and_weights_verify": 0.5,
        "golden_set_300_contract_smoke_gate": 1.0,
        "gateway_route_cutover_and_shadow_audit": 1.0,
        "client_compliance_signoff_and_cutover": 1.0,
    }
    total_exit_days = sum(exit_steps.values())  # 4.0 working days (matches Ch 4 ADR-0002)

    # Warm-boot technical timeline (container pull + 30.7 GB weight load at 5 GB/s + smoke test)
    warm_boot_minutes = round(12.0 + (30.7 / 5.0) / 60.0 + 18.0, 1)

    return EUFailoverReport(
        continuity_sla_working_days=continuity_sla_working_days,
        exit_steps_working_days=exit_steps,
        total_exit_working_days=total_exit_days,
        sla_passed=total_exit_days <= continuity_sla_working_days,
        eu_contracts_per_day=round(contracts_per_day, 2),
        gpu_hours_per_fallback_day=gpu_hours_per_day,
        fallback_day_manual_avoided_usd=round(contracts_per_day * manual_review_usd_per_contract, 2),
        monthly_standby_upkeep_usd=259.90,  # USD 100.40 open-weight + USD 159.50 EU API
        warm_boot_and_smoke_minutes=warm_boot_minutes,
    )
