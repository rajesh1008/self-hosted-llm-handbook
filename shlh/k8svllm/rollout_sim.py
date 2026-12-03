"""Discrete-event simulators for Kubernetes LLM pod lifecycle events:

1. Probe / CrashLoopBackOff simulator: reproduces kubelet startupProbe and
   livenessProbe evaluation + exponential CrashLoopBackOff (10s -> 300s cap).
2. Rolling-update & graceful SSE stream drain simulator: models Poisson SSE
   arrivals, heavy-tailed generation durations, endpoint-removal propagation
   race windows, SIGKILL mid-stream severances, and capacity availability
   across naive, zero-spare graceful, surge zero-downtime, and deadlocked
   strategies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CrashLoopAttempt:
    attempt: int
    start_s: float
    kill_s: float | None
    ready_s: float | None
    backoff_after_s: float
    outcome: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "start_s": round(self.start_s, 2),
            "kill_s": round(self.kill_s, 2) if self.kill_s is not None else None,
            "ready_s": round(self.ready_s, 2) if self.ready_s is not None else None,
            "backoff_after_s": round(self.backoff_after_s, 2),
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class ProbeSimulationResult:
    cold_start_s: float
    startup_budget_s: float | None
    liveness_deadline_s: float
    became_ready: bool
    ready_at_s: float | None
    restarts: int
    total_elapsed_s: float
    attempts: tuple[CrashLoopAttempt, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cold_start_s": round(self.cold_start_s, 2),
            "startup_budget_s": round(self.startup_budget_s, 2) if self.startup_budget_s is not None else None,
            "liveness_deadline_s": round(self.liveness_deadline_s, 2),
            "became_ready": self.became_ready,
            "ready_at_s": round(self.ready_at_s, 2) if self.ready_at_s is not None else None,
            "restarts": self.restarts,
            "total_elapsed_s": round(self.total_elapsed_s, 2),
            "attempts": [a.to_dict() for a in self.attempts],
        }


def simulate_probe_lifecycle(
    cold_start_s: float,
    *,
    startup_initial_delay_s: int | None,
    startup_period_s: int | None,
    startup_failure_threshold: int | None,
    liveness_initial_delay_s: int,
    liveness_period_s: int,
    liveness_failure_threshold: int,
    horizon_s: float = 900.0,
) -> ProbeSimulationResult:
    """Simulate kubelet probe evaluation and CrashLoopBackOff over horizon_s."""
    if cold_start_s <= 0:
        raise ValueError("cold_start_s must be positive")

    has_startup = (
        startup_initial_delay_s is not None
        and startup_period_s is not None
        and startup_failure_threshold is not None
    )
    startup_budget = (
        float(startup_initial_delay_s + startup_period_s * startup_failure_threshold)  # type: ignore[operator]
        if has_startup
        else None
    )
    liveness_deadline = float(liveness_initial_delay_s + liveness_period_s * liveness_failure_threshold)

    # Effective deadline before kubelet kills the container during cold start
    kill_deadline = startup_budget if has_startup else liveness_deadline

    attempts: list[CrashLoopAttempt] = []
    t = 0.0
    attempt = 0
    backoff = 10.0

    while t < horizon_s:
        attempt += 1
        if cold_start_s <= kill_deadline:
            # Determine exact probe poll tick when startup/readiness observes HTTP 200
            if has_startup:
                assert startup_initial_delay_s is not None and startup_period_s is not None
                if cold_start_s <= startup_initial_delay_s:
                    obs_delay = float(startup_initial_delay_s)
                else:
                    steps = math.ceil((cold_start_s - startup_initial_delay_s) / startup_period_s)
                    obs_delay = float(startup_initial_delay_s + steps * startup_period_s)
            else:
                obs_delay = cold_start_s

            ready_t = t + obs_delay
            attempts.append(
                CrashLoopAttempt(
                    attempt=attempt,
                    start_s=t,
                    kill_s=None,
                    ready_s=ready_t,
                    backoff_after_s=0.0,
                    outcome="READY",
                )
            )
            return ProbeSimulationResult(
                cold_start_s=cold_start_s,
                startup_budget_s=startup_budget,
                liveness_deadline_s=liveness_deadline,
                became_ready=True,
                ready_at_s=ready_t,
                restarts=attempt - 1,
                total_elapsed_s=ready_t,
                attempts=tuple(attempts),
            )

        # Container is killed by probe failure before model finishes loading
        kill_t = t + kill_deadline
        if kill_t > horizon_s:
            break
        cur_backoff = min(300.0, backoff)
        attempts.append(
            CrashLoopAttempt(
                attempt=attempt,
                start_s=t,
                kill_s=kill_t,
                ready_s=None,
                backoff_after_s=cur_backoff,
                outcome="KILLED_BY_STARTUP_PROBE" if has_startup else "KILLED_BY_LIVENESS_PROBE",
            )
        )
        t = kill_t + cur_backoff
        backoff = min(300.0, backoff * 2.0)

    return ProbeSimulationResult(
        cold_start_s=cold_start_s,
        startup_budget_s=startup_budget,
        liveness_deadline_s=liveness_deadline,
        became_ready=False,
        ready_at_s=None,
        restarts=len(attempts),
        total_elapsed_s=horizon_s,
        attempts=tuple(attempts),
    )


@dataclass(frozen=True)
class RolloutSimConfig:
    """Scenario parameters for discrete-event rolling-upgrade SSE drain simulation."""

    scenario_name: str
    replicas: int
    gpus_per_pod: int
    spare_gpus: int
    max_surge: int
    max_unavailable: int
    cold_start_s: float
    prestop_sleep_s: float
    termination_grace_s: float
    endpoint_prop_s: float = 12.0
    arrival_rate_rps: float = 1.5
    stream_lognorm_mu: float = 3.05  # median ~21.1 s, p95 ~67 s, p99 ~112 s
    stream_lognorm_sigma: float = 0.72
    max_stream_cap_s: float = 150.0
    seed: int = 20270515


@dataclass(frozen=True)
class RolloutSimResult:
    """Measured reliability and availability metrics for one rolling upgrade."""

    scenario_name: str
    deadlocked: bool
    rollout_duration_s: float | None
    total_requests: int
    completed_cleanly: int
    endpoint_race_502: int
    severed_sse_sigkill: int
    error_rate_pct: float
    min_ready_replicas: int
    min_capacity_pct: float
    time_below_full_capacity_s: float
    p99_stream_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "deadlocked": self.deadlocked,
            "rollout_duration_s": round(self.rollout_duration_s, 2)
            if self.rollout_duration_s is not None
            else None,
            "total_requests": self.total_requests,
            "completed_cleanly": self.completed_cleanly,
            "endpoint_race_502": self.endpoint_race_502,
            "severed_sse_sigkill": self.severed_sse_sigkill,
            "error_rate_pct": round(self.error_rate_pct, 4),
            "min_ready_replicas": self.min_ready_replicas,
            "min_capacity_pct": round(self.min_capacity_pct, 2),
            "time_below_full_capacity_s": round(self.time_below_full_capacity_s, 2),
            "p99_stream_duration_s": round(self.p99_stream_duration_s, 2),
        }


def simulate_rolling_upgrade(cfg: RolloutSimConfig) -> RolloutSimResult:
    """Simulate a full rolling upgrade of all replicas under live SSE streaming traffic.

    Timeline mechanics modelled faithfully from Kubernetes kubelet + Endpoints controller:
      1. When pod termination begins at t_term:
         - EndpointSlice removal is asynchronous: kube-proxy / Envoy keeps routing
           a fraction of requests to the terminating pod for [t_term, t_term + endpoint_prop_s].
         - Simultaneously, kubelet runs preStop for [t_term, t_term + prestop_sleep_s],
           and ONLY AFTER preStop completes does kubelet send SIGTERM to vLLM.
         - Any request arriving AFTER SIGTERM (t > t_term + prestop_sleep_s) while
           endpoints are still stale (t < t_term + endpoint_prop_s) hits a closing
           socket / rejecting server -> HTTP 502/503 endpoint-race failure!
         - Requests accepted before SIGTERM continue streaming during graceful drain
           until either they finish or t_term + termination_grace_s arrives, at which
           point kubelet sends SIGKILL, severing any still-active SSE stream!
    """
    if cfg.replicas < 1:
        raise ValueError("replicas must be >= 1")

    # Check scheduling deadlock first
    if cfg.max_unavailable == 0 and cfg.spare_gpus < cfg.gpus_per_pod:
        return RolloutSimResult(
            scenario_name=cfg.scenario_name,
            deadlocked=True,
            rollout_duration_s=None,
            total_requests=0,
            completed_cleanly=0,
            endpoint_race_502=0,
            severed_sse_sigkill=0,
            error_rate_pct=0.0,
            min_ready_replicas=cfg.replicas,
            min_capacity_pct=100.0,
            time_below_full_capacity_s=0.0,
            p99_stream_duration_s=0.0,
        )

    rng = np.random.default_rng(cfg.seed)

    # Pre-generate Poisson arrival stream over a wide window [0, 2000 s]
    # Use a 200 s warm-up so active long SSE streams are already in flight at t_rollout = 200 s
    warmup_s = 200.0
    max_sim_s = 2200.0
    inter_arrivals = rng.exponential(1.0 / cfg.arrival_rate_rps, size=int(max_sim_s * cfg.arrival_rate_rps * 1.6))
    arrivals = np.cumsum(inter_arrivals)
    arrivals = arrivals[arrivals < max_sim_s]
    durations = np.minimum(
        rng.lognormal(mean=cfg.stream_lognorm_mu, sigma=cfg.stream_lognorm_sigma, size=len(arrivals)),
        cfg.max_stream_cap_s,
    )
    p99_stream = float(np.percentile(durations, 99)) if len(durations) else 0.0

    # Schedule pod lifecycle intervals for each replica replacement step.
    # Each replica i in 0..replicas-1 gets replaced sequentially (step size 1 for GPU pools).
    # Record each old pod's [t_term, t_sigkill] and the active ready pod count over time.
    t_cursor = warmup_s
    old_pod_terms: list[tuple[int, float, float]] = []  # (pod_idx, t_term, t_done)
    degraded_intervals: list[tuple[float, float]] = []
    min_ready = cfg.replicas

    for rep_idx in range(cfg.replicas):
        if cfg.max_unavailable == 0:
            # Surge first: boot replacement pod while all old replicas serve
            t_new_ready = t_cursor + cfg.cold_start_s
            t_term = t_new_ready
        else:
            # Zero spare GPU: terminate old pod first, wait for pod exit to free GPU, then boot new
            t_term = t_cursor

        # Determine how long the old pod actually stays alive draining:
        # Find requests routed to this pod prior to SIGTERM
        t_sigterm = t_term + cfg.prestop_sleep_s
        t_sigkill = t_term + cfg.termination_grace_s
        # In-flight requests on this pod before SIGTERM (each request routed round-robin / uniform)
        # Deterministic pod assignment via index % replicas during steady state
        pod_indices = np.arange(len(arrivals)) % cfg.replicas
        inflight_mask = (
            (pod_indices == rep_idx)
            & (arrivals <= t_sigterm)
            & (arrivals + durations > t_term)
        )
        if np.any(inflight_mask):
            last_finish = float(np.max(arrivals[inflight_mask] + durations[inflight_mask]))
            t_pod_exit = min(t_sigkill, max(t_sigterm, last_finish))
        else:
            t_pod_exit = t_sigterm

        old_pod_terms.append((rep_idx, t_term, t_pod_exit))

        if cfg.max_unavailable == 0:
            # New pod was already Ready at t_term, so ready count stays >= replicas
            t_cursor = t_pod_exit
        else:
            # Old pod stops being Ready at t_term; GPU is only freed at t_pod_exit;
            # replacement pod becomes Ready at t_pod_exit + cfg.cold_start_s
            t_new_ready = t_pod_exit + cfg.cold_start_s
            degraded_intervals.append((t_term, t_new_ready))
            min_ready = min(min_ready, cfg.replicas - 1)
            t_cursor = t_new_ready

    rollout_end_s = t_cursor
    rollout_duration_s = rollout_end_s - warmup_s

    # Measure all requests active during or arriving during [warmup_s, rollout_end_s]
    eval_mask = (arrivals + durations >= warmup_s) & (arrivals <= rollout_end_s)
    eval_indices = np.nonzero(eval_mask)[0]

    total_reqs = len(eval_indices)
    race_502 = 0
    severed = 0
    clean = 0

    for idx in eval_indices:
        t_arr = float(arrivals[idx])
        t_end = t_arr + float(durations[idx])
        assigned_pod = int(idx % cfg.replicas)

        # Check if this request interacted with its pod's termination window
        _, t_term, _ = old_pod_terms[assigned_pod]
        t_sigterm = t_term + cfg.prestop_sleep_s
        t_sigkill = t_term + cfg.termination_grace_s
        t_ep_gone = t_term + cfg.endpoint_prop_s

        if t_sigterm < t_arr <= t_ep_gone:
            # Stale kube-proxy / Envoy sent request AFTER SIGTERM arrived -> 502/503!
            race_502 += 1
        elif t_arr <= t_sigterm and t_end > t_sigkill:
            # Accepted stream was still generating when kubelet sent SIGKILL -> severed!
            severed += 1
        else:
            clean += 1

    time_degraded = sum(b - a for a, b in degraded_intervals)
    err_pct = (100.0 * (race_502 + severed) / total_reqs) if total_reqs > 0 else 0.0

    return RolloutSimResult(
        scenario_name=cfg.scenario_name,
        deadlocked=False,
        rollout_duration_s=rollout_duration_s,
        total_requests=total_reqs,
        completed_cleanly=clean,
        endpoint_race_502=race_502,
        severed_sse_sigkill=severed,
        error_rate_pct=err_pct,
        min_ready_replicas=min_ready,
        min_capacity_pct=100.0 * min_ready / cfg.replicas,
        time_below_full_capacity_s=time_degraded,
        p99_stream_duration_s=p99_stream,
    )
