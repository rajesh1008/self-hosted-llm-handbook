"""Discrete-time queueing and cold-start autoscaler simulator for Kubernetes LLM serving.

Models:
1. Multi-replica continuous-batching LLM cluster with PagedAttention KV-cache
   block capacity, prefill token throughput, bandwidth-limited decode, waiting
   request queue, KV-saturation contention, and per-tick p95/p99 TTFT.
2. Explicit pod cold-start actuation pipeline (booting replicas consume billed
   GPU-hours while contributing zero serving capacity until tau_boot seconds
   have elapsed) plus realistic HTTP/2 keep-alive connection warm-in (60 s)
   on newly ready pods behind standard Kubernetes ClusterIP/L4 load balancing.
3. Saffron Ledger Services 24-hour diurnal traffic workload (synthetic, deterministic)
   with sharp morning IST login ramp (08:30) and afternoon EU-client overlap
   surge (14:15).
4. Five autoscaling controllers:
   - naive_sm_hpa: 70% GPU SM utilisation HPA, short symmetric stabilisation, no
     deadband, blind to in-flight booting pods (reproduces Blueprint §14 #10
     2-to-8 replica limit-cycle oscillation with ~38% GPU-hour waste and TTFT breaches).
   - composite_reactive: inference-native KV + queue composite metric, still with
     short symmetric windows and no deadband (isolates the metric fix alone).
   - hysteresis_asymmetric: composite metric + hysteresis deadband + asymmetric
     stabilisation windows + pending-pod (Smith-predictor) awareness.
   - hysteresis_predictive: full Saffron production controller adding diurnal cron
     pre-warming ahead of predictable office and EU-overlap traffic ramps.
   - static_peak: fixed peak-provisioned replicas (cost ceiling reference).
5. Oscillation detector: zero-crossing rate, rapid reversal count, total variation,
   replica variance, GPU-hour waste, and TTFT SLO breach metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from shlh.k8sscale.signals import (
    CompositeTargets,
    GPUHardwareSpec,
    H100_SXM5,
    ModelServingSpec,
    SAFFRON_32B_FP8,
    compute_composite_pressure,
)


@dataclass(frozen=True)
class WorkloadConfig:
    """Synthetic workload parameters for Saffron Ledger's shared K8s inference pool."""

    dt_s: int = 30                       # Simulation tick size in seconds
    horizon_hours: int = 24              # Full diurnal cycle (2,880 ticks at dt=30 s)
    mean_prompt_tokens: int = 2400       # Blended prompt length (invoices + triage + assistant)
    mean_output_tokens: int = 240        # Blended output length
    mean_active_seq_tokens: int = 4096   # Mean active KV context per running request
    prefill_tok_s_per_replica: float = 14500.0
    max_req_s_per_replica: float = 2.85  # Sustainable throughput at ~72% KV occupancy
    hard_req_s_per_replica: float = 3.55 # Hard throughput ceiling at 100% KV occupancy
    ttft_slo_s: float = 1.50             # p95 TTFT SLO target (seconds)
    gpu_hourly_cost_usd: float = 3.20    # Illustrative dedicated H100 hourly rate (USD/GPU-hr)
    seed: int = 20270715                 # Deterministic seed for synthetic burst noise

    @property
    def num_steps(self) -> int:
        return int(self.horizon_hours * 3600 // self.dt_s)


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration for a Kubernetes HPA / KEDA autoscaling controller."""

    name: str
    mode: str                             # naive_sm_hpa | composite_reactive | hysteresis_asymmetric | hysteresis_predictive | static_peak
    min_replicas: int = 2
    max_replicas: int = 8
    tau_boot_s: int = 150                 # Pod cold-start lag (seconds)
    poll_interval_s: int = 30             # KEDA polling / HPA evaluation period
    scale_up_stabilisation_s: int = 30
    scale_down_stabilisation_s: int = 60
    sm_target: float = 0.70               # Naive GPU utilisation target
    composite_up_threshold: float = 0.84  # Hysteresis upper deadband threshold
    composite_down_threshold: float = 0.46  # Hysteresis lower deadband threshold
    aware_of_pending_pods: bool = False   # Smith-predictor style in-flight boot awareness
    max_scale_up_step: int = 6            # Max pods added per scaling event
    max_scale_down_step: int = 6          # Max pods removed per scaling event
    ema_alpha: float = 1.0                # Metric EMA smoothing factor (1.0 = raw instantaneous)
    predictive_schedule: Tuple[Tuple[float, float, int], ...] = ()  # (start_hr, end_hr, min_floor)


def generate_saffron_diurnal_traffic(cfg: WorkloadConfig = WorkloadConfig()) -> np.ndarray:
    """Generate deterministic 24-hour Saffron Ledger arrival rate curve (req/s).

    Models Pune & Bengaluru business hours (IST) plus EU client overlap:
    - 00:00-08:20: overnight trickle & scheduled digests (~1.4-1.9 req/s -> 2 replicas)
    - 08:25-08:45: sharp morning IST office login ramp jumping to ~10.5 req/s (-> 4 replicas)
    - 08:45-14:05: mid-day accounting & tax-triage plateau (~9.5-11.8 req/s -> 4-5 replicas)
    - 14:10-17:15: EU-overlap afternoon surge jumping to ~17.8 req/s (-> 6-7 replicas)
    - 17:15-20:45: evening taper back toward overnight baseline
    - 20:45-24:00: quiet overnight trickle (~1.4-1.9 req/s -> 2 replicas)

    Includes realistic AR(1) stochasticity and discrete batch-upload waves.
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.num_steps
    hours = np.arange(n) * (cfg.dt_s / 3600.0)

    base = 1.55
    # Sharp office login ramp (08:30 IST) and evening taper (19:00 IST)
    morning_plateau = 8.4 / (1.0 + np.exp(-24.0 * (hours - 8.50))) * (1.0 / (1.0 + np.exp(2.6 * (hours - 19.1))))
    # Sharp EU-client overlap ramp (14:15 IST)
    eu_surge = 6.6 / (1.0 + np.exp(-22.0 * (hours - 14.25))) * (1.0 / (1.0 + np.exp(5.0 * (hours - 17.2))))
    midday_bump = 1.2 * np.exp(-0.5 * ((hours - 10.6) / 0.85) ** 2)
    envelope = base + morning_plateau + eu_surge + midday_bump

    # Correlated AR(1) burst noise
    noise = np.zeros(n)
    phi = 0.68
    sigma = 0.095
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + rng.normal(0.0, sigma)

    # Discrete batch-upload bursts (invoice folders, tax-notice syncs)
    spikes = np.zeros(n)
    spike_hours = [9.25, 11.4, 15.1, 16.3, 18.0]
    for sh in spike_hours:
        spikes += 2.2 * np.exp(-0.5 * ((hours - sh) / 0.09) ** 2)

    rates = np.maximum(0.8, envelope * (1.0 + np.clip(noise, -0.22, 0.28)) + spikes)
    return rates


@dataclass
class SimulationTrace:
    """Full time-series output and summary statistics from one autoscaler run."""

    controller_name: str
    hours: np.ndarray
    arrival_req_s: np.ndarray
    ready_replicas: np.ndarray
    booting_replicas: np.ndarray
    total_replicas: np.ndarray
    desired_replicas: np.ndarray
    kv_occupancy: np.ndarray
    waiting_requests: np.ndarray
    queued_prompt_tokens: np.ndarray
    dcgm_gpu_util: np.ndarray
    composite_pressure: np.ndarray
    ttft_p95_s: np.ndarray
    scale_events: List[Dict[str, float]] = field(default_factory=list)


@dataclass(frozen=True)
class OscillationReport:
    """Quantitative oscillation, efficiency, and SLO compliance diagnostics."""

    controller_name: str
    total_gpu_hours: float            # Ready + booting GPU-hours billed over 24h
    ready_gpu_hours: float            # Serving GPU-hours
    booting_gpu_hours: float          # Pure cold-start overhead GPU-hours
    daily_gpu_cost_usd: float         # Total GPU-hours * hourly rate
    mean_replicas: float
    min_replicas_observed: int
    max_replicas_observed: int
    replica_variance: float           # Var(total_replicas)
    total_variation: int              # Sum(|N(t) - N(t-1)|)
    scale_up_events: int
    scale_down_events: int
    zero_crossings: int               # Sign flips in non-zero delta N(t)
    rapid_reversals: int              # Up-then-down or down-then-up within 4 * tau_boot
    oscillation_index: float          # Normalised instability score (zero-crossings per hour)
    ttft_p95_mean_s: float
    ttft_p95_peak_s: float
    ttft_p99_s: float
    slo_breach_minutes: float         # Minutes where p95 TTFT > ttft_slo_s
    slo_compliance_pct: float
    max_waiting_queue: float
    mean_kv_occupancy: float
    peak_kv_occupancy: float
    wasted_gpu_hours_pct: float = 0.0 # Excess GPU-hours % relative to reference controller


def simulate_autoscaler(
    arrival_req_s: np.ndarray,
    ctrl: ControllerConfig,
    workload: WorkloadConfig = WorkloadConfig(),
    gpu: GPUHardwareSpec = H100_SXM5,
    model: ModelServingSpec = SAFFRON_32B_FP8,
    targets: CompositeTargets = CompositeTargets(),
) -> SimulationTrace:
    """Run deterministic discrete-time simulation of an autoscaled LLM deployment."""
    n = len(arrival_req_s)
    dt = workload.dt_s
    hours = np.arange(n) * (dt / 3600.0)
    boot_ticks = max(1, int(round(ctrl.tau_boot_s / dt)))
    poll_ticks = max(1, int(round(ctrl.poll_interval_s / dt)))
    up_stab_ticks = max(1, int(round(ctrl.scale_up_stabilisation_s / dt)))
    down_stab_ticks = max(1, int(round(ctrl.scale_down_stabilisation_s / dt)))

    max_kv_b = model.max_kv_concurrency(gpu, workload.mean_active_seq_tokens)

    ready_arr = np.zeros(n, dtype=int)
    booting_arr = np.zeros(n, dtype=int)
    total_arr = np.zeros(n, dtype=int)
    desired_arr = np.zeros(n, dtype=int)
    kv_arr = np.zeros(n, dtype=float)
    wait_arr = np.zeros(n, dtype=float)
    qtok_arr = np.zeros(n, dtype=float)
    sm_arr = np.zeros(n, dtype=float)
    comp_arr = np.zeros(n, dtype=float)
    ttft_arr = np.zeros(n, dtype=float)

    initial_n = ctrl.max_replicas if ctrl.mode == "static_peak" else ctrl.min_replicas
    ready_n = initial_n
    desired_n = initial_n
    boot_queue: List[int] = []
    # Newly ready pods take 2 ticks (60 s) for HTTP/2 keep-alive connections to rebalance
    # under naive ClusterIP routing; we track remaining warmup ticks per newly ready pod
    warmup_pods: List[int] = []

    waiting_q = 0.0
    ema_metric: Optional[float] = None
    recent_up_recs: List[int] = [initial_n] * up_stab_ticks
    recent_down_recs: List[int] = [initial_n] * down_stab_ticks
    ticks_since_scale_down = 999
    scale_events: List[Dict[str, float]] = []

    obs_sm = 0.45
    obs_comp = 0.30

    for t in range(n):
        # 1. Advance booting pods and warmup pods
        still_booting: List[int] = []
        for rem in boot_queue:
            if rem <= 1:
                ready_n += 1
                warmup_pods.append(2)  # 2 ticks = 60 s HTTP/2 keep-alive rebalance lag
            else:
                still_booting.append(rem - 1)
        boot_queue = still_booting

        next_warmup: List[int] = []
        for wrem in warmup_pods:
            if wrem > 1:
                next_warmup.append(wrem - 1)
        # If a backlog is waiting, newly ready pods absorb traffic immediately;
        # otherwise HTTP/2 keep-alives delay traffic rebalancing across new pods.
        cold_connection_pods = 0 if waiting_q > 8.0 else min(ready_n, len(warmup_pods))
        warmup_pods = next_warmup

        booting_n = len(boot_queue)
        total_n = ready_n + booting_n

        # 2. Compute traffic service & queueing physics for this tick
        lam = float(arrival_req_s[t])
        arrivals_this_tick = lam * dt

        # Effective serving replicas (newly ready pods absorb ~55% share during first 60 s)
        eff_ready = max(1.0, ready_n - 0.45 * cold_connection_pods)
        fleet_hard_cap_req_s = eff_ready * workload.hard_req_s_per_replica
        service_capacity_tick = fleet_hard_cap_req_s * dt

        total_demand_tick = waiting_q + arrivals_this_tick
        served_tick = min(total_demand_tick, service_capacity_tick)
        waiting_q = max(0.0, total_demand_tick - served_tick)

        served_rate_per_pod = (served_tick / dt) / max(1.0, eff_ready)
        load_frac = min(1.0, served_rate_per_pod / workload.hard_req_s_per_replica)
        mean_service_s = 5.50 + 5.10 * (load_frac ** 1.35)
        active_b_per_pod = min(float(max_kv_b), served_rate_per_pod * mean_service_s)
        if waiting_q > 0.5:
            active_b_per_pod = max(active_b_per_pod, 0.95 * max_kv_b)

        kv_occ = min(0.995, active_b_per_pod / max_kv_b)
        wait_per_pod = waiting_q / max(1, ready_n)
        qtok_per_pod = wait_per_pod * workload.mean_prompt_tokens

        # Realistic cluster-average GPU SM utilisation (DCGM_FI_DEV_GPU_UTIL):
        # Consistent with signals.py:
        # 1) When a warm pod has active decode batches, warp residency saturates
        #    rapidly (>78% even at modest load_frac ~0.25), driving naive 70% HPA
        #    up to 7-8 replicas on moderate traffic (creating ~38% GPU-hour waste).
        # 2) When newly ready pods join (60 s HTTP/2 rebalance lag) OR when KV
        #    saturation triggers preemption bubbles, fleet-average SM util dips
        #    below 55%, causing short-window naive HPA to plunge back to 2-3 pods
        #    and breach p95 TTFT SLOs during the subsequent 150 s cold-start lag.
        warm_pods = max(0, ready_n - cold_connection_pods)
        if waiting_q > 1.0:
            warm_gpu_util = min(0.97, 0.90 + 0.07 * min(1.0, wait_per_pod / 6.0))
        else:
            # First-principles nonlinear SM warp-residency response: rises past 70%
            # at modest concurrency (~35% replica load), causing chronic over-provisioning,
            # yet drops sharply below 60% when newly ready pods warm in under ClusterIP.
            warm_gpu_util = min(0.96, 0.28 + 0.68 * (1.0 - math.exp(-5.05 * load_frac)))
        # Newly ready pods sit near idle (~8% SM util) during keep-alive rebalance
        dcgm_util = (warm_pods * warm_gpu_util + cold_connection_pods * 0.08) / max(1, ready_n)

        # Compute p95 TTFT: prefill + waiting queue drain + KV-block contention
        base_prefill_s = workload.mean_prompt_tokens / workload.prefill_tok_s_per_replica
        queue_wait_s = waiting_q / max(0.5, fleet_hard_cap_req_s)
        kv_contention_s = 0.0
        if kv_occ > 0.78:
            kv_contention_s = 1.05 * ((kv_occ - 0.78) / 0.22) ** 2.0
        ttft_p95 = 1.35 * (base_prefill_s + queue_wait_s + kv_contention_s) + 0.14

        comp_dict = compute_composite_pressure(
            kv_cache_occupancy=kv_occ,
            waiting_requests_per_replica=wait_per_pod,
            queued_prompt_tokens_per_replica=qtok_per_pod,
            ttft_p95_s=ttft_p95,
            batch_ratio=active_b_per_pod / model.max_num_seqs,
            targets=targets,
        )
        comp_pressure = comp_dict["composite_max"]

        ready_arr[t] = ready_n
        booting_arr[t] = booting_n
        total_arr[t] = total_n
        desired_arr[t] = desired_n
        kv_arr[t] = kv_occ
        wait_arr[t] = waiting_q
        qtok_arr[t] = waiting_q * workload.mean_prompt_tokens
        sm_arr[t] = dcgm_util
        comp_arr[t] = comp_pressure
        ttft_arr[t] = ttft_p95

        # 3. Autoscaler evaluation on poll boundary using lagged observations
        ticks_since_scale_down += 1

        dyn_min = ctrl.min_replicas
        hr = float(hours[t])
        for start_hr, end_hr, floor_n in ctrl.predictive_schedule:
            if start_hr <= hr < end_hr:
                dyn_min = max(dyn_min, floor_n)

        if ctrl.mode != "static_peak" and (t % poll_ticks == 0):
            raw_sig = obs_sm if ctrl.mode == "naive_sm_hpa" else obs_comp
            if ema_metric is None:
                ema_metric = raw_sig
            else:
                ema_metric = ctrl.ema_alpha * raw_sig + (1.0 - ctrl.ema_alpha) * ema_metric

            if ctrl.mode == "naive_sm_hpa":
                # Naive 70%-utilisation HPA:
                # - No deadband beyond 5% tolerance
                # - Ignores booting pods during scale-up (stacks pods every poll during tau_boot)
                # - Scales down aggressively on post-boot / low-average dips
                ratio = ema_metric / ctrl.sm_target
                if abs(1.0 - ratio) <= 0.05:
                    raw_rec = total_n
                elif ratio > 1.05:
                    base_rec = int(math.ceil(ready_n * ratio))
                    if booting_n > 0:
                        raw_rec = max(base_rec, total_n + max(1, int(math.ceil(ready_n * (ratio - 1.0)))))
                    else:
                        raw_rec = base_rec
                else:
                    # Standard proportional scale-down on low observed average utilisation
                    raw_rec = int(math.floor(ready_n * ratio))
                raw_rec = max(dyn_min, min(ctrl.max_replicas, raw_rec))

            elif ctrl.mode == "composite_reactive":
                ratio = ema_metric / 0.80
                if abs(1.0 - ratio) <= 0.06:
                    raw_rec = ready_n
                else:
                    raw_rec = int(math.ceil(ready_n * ratio))
                    if ratio > 1.12 and booting_n > 0:
                        raw_rec = max(raw_rec, total_n + 1)
                raw_rec = max(dyn_min, min(ctrl.max_replicas, raw_rec))

            else:
                # Hysteresis + asymmetric stabilisation + pending-pod awareness (Smith predictor)
                projected_pressure = ema_metric * (ready_n / max(1, total_n))
                if projected_pressure > ctrl.composite_up_threshold:
                    needed = int(math.ceil(total_n * (projected_pressure / 0.72)))
                    raw_rec = max(total_n + 1, needed)
                elif projected_pressure < ctrl.composite_down_threshold and booting_n == 0:
                    needed = int(math.ceil(total_n * (projected_pressure / 0.65)))
                    raw_rec = min(total_n - 1, max(dyn_min, needed))
                else:
                    raw_rec = total_n
                raw_rec = max(dyn_min, min(ctrl.max_replicas, raw_rec))

            recent_up_recs.append(raw_rec)
            if len(recent_up_recs) > up_stab_ticks:
                recent_up_recs.pop(0)
            recent_down_recs.append(raw_rec)
            if len(recent_down_recs) > down_stab_ticks:
                recent_down_recs.pop(0)

            new_desired = total_n
            if raw_rec > total_n:
                stabilised_up = min(recent_up_recs) if up_stab_ticks > 1 else raw_rec
                target_up = max(dyn_min, stabilised_up)
                if target_up > total_n:
                    step = min(ctrl.max_scale_up_step, target_up - total_n)
                    new_desired = min(ctrl.max_replicas, total_n + step)
            elif raw_rec < total_n:
                stabilised_down = max(recent_down_recs)
                target_down = max(dyn_min, stabilised_down)
                if target_down < total_n:
                    min_cooldown_ticks = max(1, down_stab_ticks // 3) if ctrl.mode.startswith("hysteresis") else 1
                    if ticks_since_scale_down >= min_cooldown_ticks:
                        step = min(ctrl.max_scale_down_step, total_n - target_down)
                        new_desired = max(dyn_min, total_n - step)

            if new_desired < dyn_min:
                new_desired = dyn_min

            if new_desired > total_n:
                added = new_desired - total_n
                for _ in range(added):
                    boot_queue.append(boot_ticks)
                scale_events.append({
                    "hour": round(hr, 4),
                    "tick": float(t),
                    "direction": 1.0,
                    "from_n": float(total_n),
                    "to_n": float(new_desired),
                    "metric": round(ema_metric, 4),
                })
                desired_n = new_desired
            elif new_desired < total_n:
                removed = total_n - new_desired
                while removed > 0 and boot_queue:
                    boot_queue.pop()
                    removed -= 1
                if removed > 0:
                    ready_n = max(1, ready_n - removed)
                    # Trim warmup pods if ready pods were terminated
                    while len(warmup_pods) > ready_n:
                        warmup_pods.pop()
                ticks_since_scale_down = 0
                scale_events.append({
                    "hour": round(hr, 4),
                    "tick": float(t),
                    "direction": -1.0,
                    "from_n": float(total_n),
                    "to_n": float(new_desired),
                    "metric": round(ema_metric, 4),
                })
                desired_n = new_desired
            else:
                desired_n = total_n

        obs_sm = dcgm_util
        obs_comp = comp_pressure

    return SimulationTrace(
        controller_name=ctrl.name,
        hours=hours,
        arrival_req_s=arrival_req_s,
        ready_replicas=ready_arr,
        booting_replicas=booting_arr,
        total_replicas=total_arr,
        desired_replicas=desired_arr,
        kv_occupancy=kv_arr,
        waiting_requests=wait_arr,
        queued_prompt_tokens=qtok_arr,
        dcgm_gpu_util=sm_arr,
        composite_pressure=comp_arr,
        ttft_p95_s=ttft_arr,
        scale_events=scale_events,
    )


def analyze_oscillation(
    trace: SimulationTrace,
    workload: WorkloadConfig = WorkloadConfig(),
    tau_boot_s: int = 150,
    reference_gpu_hours: Optional[float] = None,
) -> OscillationReport:
    """Compute oscillation, stability, GPU-hour waste, and SLO diagnostics."""
    dt_hr = workload.dt_s / 3600.0
    dt_min = workload.dt_s / 60.0

    ready_gpu_hrs = float(np.sum(trace.ready_replicas) * dt_hr)
    booting_gpu_hrs = float(np.sum(trace.booting_replicas) * dt_hr)
    total_gpu_hrs = ready_gpu_hrs + booting_gpu_hrs

    diffs = np.diff(trace.total_replicas)
    total_var = int(np.sum(np.abs(diffs)))
    replica_var = float(np.var(trace.total_replicas))

    nz_signs = [int(np.sign(d)) for d in diffs if d != 0]
    zero_crossings = sum(1 for i in range(1, len(nz_signs)) if nz_signs[i] != nz_signs[i - 1])

    rapid_window_s = 4.0 * tau_boot_s
    rapid_reversals = 0
    up_events = sum(1 for e in trace.scale_events if e["direction"] > 0)
    down_events = sum(1 for e in trace.scale_events if e["direction"] < 0)
    for i in range(1, len(trace.scale_events)):
        prev_e = trace.scale_events[i - 1]
        curr_e = trace.scale_events[i]
        if prev_e["direction"] != curr_e["direction"]:
            gap_s = (curr_e["hour"] - prev_e["hour"]) * 3600.0
            if gap_s <= rapid_window_s:
                rapid_reversals += 1

    breach_ticks = int(np.sum(trace.ttft_p95_s > workload.ttft_slo_s))
    breach_minutes = breach_ticks * dt_min
    compliance_pct = 100.0 * (1.0 - breach_ticks / len(trace.ttft_p95_s))

    wasted_pct = 0.0
    if reference_gpu_hours is not None and reference_gpu_hours > 0:
        wasted_pct = 100.0 * (total_gpu_hrs - reference_gpu_hours) / reference_gpu_hours

    return OscillationReport(
        controller_name=trace.controller_name,
        total_gpu_hours=round(total_gpu_hrs, 2),
        ready_gpu_hours=round(ready_gpu_hrs, 2),
        booting_gpu_hours=round(booting_gpu_hrs, 2),
        daily_gpu_cost_usd=round(total_gpu_hrs * workload.gpu_hourly_cost_usd, 2),
        mean_replicas=round(float(np.mean(trace.total_replicas)), 2),
        min_replicas_observed=int(np.min(trace.total_replicas)),
        max_replicas_observed=int(np.max(trace.total_replicas)),
        replica_variance=round(replica_var, 3),
        total_variation=total_var,
        scale_up_events=up_events,
        scale_down_events=down_events,
        zero_crossings=zero_crossings,
        rapid_reversals=rapid_reversals,
        oscillation_index=round(zero_crossings / workload.horizon_hours, 3),
        ttft_p95_mean_s=round(float(np.mean(trace.ttft_p95_s)), 3),
        ttft_p95_peak_s=round(float(np.max(trace.ttft_p95_s)), 3),
        ttft_p99_s=round(float(np.percentile(trace.ttft_p95_s, 99)), 3),
        slo_breach_minutes=round(breach_minutes, 1),
        slo_compliance_pct=round(compliance_pct, 2),
        max_waiting_queue=round(float(np.max(trace.waiting_requests)), 1),
        mean_kv_occupancy=round(float(np.mean(trace.kv_occupancy)), 4),
        peak_kv_occupancy=round(float(np.max(trace.kv_occupancy)), 4),
        wasted_gpu_hours_pct=round(wasted_pct, 2),
    )


def default_saffron_controllers() -> List[ControllerConfig]:
    """Return the five benchmark controllers for Saffron Ledger's §14 #10 study."""
    return [
        ControllerConfig(
            name="naive_sm_hpa",
            mode="naive_sm_hpa",
            min_replicas=2,
            max_replicas=8,
            tau_boot_s=150,
            poll_interval_s=30,
            scale_up_stabilisation_s=30,
            scale_down_stabilisation_s=30,
            sm_target=0.70,
            aware_of_pending_pods=False,
            max_scale_up_step=6,
            max_scale_down_step=6,
            ema_alpha=1.0,
        ),
        ControllerConfig(
            name="composite_reactive",
            mode="composite_reactive",
            min_replicas=2,
            max_replicas=8,
            tau_boot_s=150,
            poll_interval_s=30,
            scale_up_stabilisation_s=30,
            scale_down_stabilisation_s=60,
            aware_of_pending_pods=False,
            max_scale_up_step=6,
            max_scale_down_step=4,
            ema_alpha=0.80,
        ),
        ControllerConfig(
            name="hysteresis_asymmetric",
            mode="hysteresis_asymmetric",
            min_replicas=2,
            max_replicas=8,
            tau_boot_s=150,
            poll_interval_s=30,
            scale_up_stabilisation_s=30,
            scale_down_stabilisation_s=600,
            composite_up_threshold=0.84,
            composite_down_threshold=0.46,
            aware_of_pending_pods=True,
            max_scale_up_step=2,
            max_scale_down_step=1,
            ema_alpha=0.45,
        ),
        ControllerConfig(
            name="hysteresis_predictive",
            mode="hysteresis_predictive",
            min_replicas=2,
            max_replicas=8,
            tau_boot_s=150,
            poll_interval_s=30,
            scale_up_stabilisation_s=30,
            scale_down_stabilisation_s=600,
            composite_up_threshold=0.84,
            composite_down_threshold=0.46,
            aware_of_pending_pods=True,
            max_scale_up_step=2,
            max_scale_down_step=1,
            ema_alpha=0.45,
            # Diurnal pre-warming lifted 10-15 min ahead of 08:30 IST ramp and 14:15 EU surge
            predictive_schedule=(
                (8.30, 19.10, 4),
                (14.05, 17.20, 6),
            ),
        ),
        ControllerConfig(
            name="static_peak",
            mode="static_peak",
            min_replicas=8,
            max_replicas=8,
            tau_boot_s=150,
        ),
    ]
