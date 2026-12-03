"""Production sizing calculators for Kubernetes-hosted vLLM/SGLang/TRT-LLM pods.

All memory calculations explicitly distinguish binary gibibytes/mebibytes
(GiB = 2**30 B, MiB = 2**20 B) used by Kubernetes cgroups and Linux tmpfs
from decimal gigabytes/megabytes (GB = 10**9 B, MB = 10**6 B) used by
storage vendors, network links, and model weight cards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

BYTES_PER_MB = 1_000_000
BYTES_PER_GB = 1_000_000_000
BYTES_PER_MIB = 1_048_576
BYTES_PER_GIB = 1_073_741_824

DEFAULT_DOCKER_SHM_MIB = 64.0


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    if gb < 0:
        raise ValueError("gb must be non-negative")
    return (gb * BYTES_PER_GB) / BYTES_PER_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    if gib < 0:
        raise ValueError("gib must be non-negative")
    return (gib * BYTES_PER_GIB) / BYTES_PER_GB


@dataclass(frozen=True)
class ColdStartInput:
    """Inputs for modelling container cold start of an LLM serving pod."""

    weights_gb: float
    storage_read_mb_s: float
    tp_size: int = 1
    image_size_gib: float = 14.0
    image_pull_mbps: float = 2000.0
    image_prewarmed: bool = True
    cuda_graph_s: float = 22.0
    engine_overhead_s: float = 11.6
    nccl_base_s: float = 6.0
    nccl_per_gpu_s: float = 2.0
    safety_factor: float = 1.40

    def validate(self) -> None:
        if self.weights_gb <= 0:
            raise ValueError("weights_gb must be positive")
        if self.storage_read_mb_s <= 0:
            raise ValueError("storage_read_mb_s must be positive")
        if self.tp_size < 1:
            raise ValueError("tp_size must be >= 1")
        if self.image_size_gib < 0:
            raise ValueError("image_size_gib must be non-negative")
        if not self.image_prewarmed and self.image_pull_mbps <= 0:
            raise ValueError("image_pull_mbps must be positive when image is not prewarmed")
        if self.safety_factor < 1.0:
            raise ValueError("safety_factor must be >= 1.0")


@dataclass(frozen=True)
class ColdStartBreakdown:
    """Component-level cold-start latency breakdown in seconds."""

    t_image_pull_s: float
    t_weights_load_s: float
    t_nccl_init_s: float
    t_cuda_graph_s: float
    t_engine_overhead_s: float
    t_expected_s: float
    t_worst_case_s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "t_image_pull_s": round(self.t_image_pull_s, 3),
            "t_weights_load_s": round(self.t_weights_load_s, 3),
            "t_nccl_init_s": round(self.t_nccl_init_s, 3),
            "t_cuda_graph_s": round(self.t_cuda_graph_s, 3),
            "t_engine_overhead_s": round(self.t_engine_overhead_s, 3),
            "t_expected_s": round(self.t_expected_s, 3),
            "t_worst_case_s": round(self.t_worst_case_s, 3),
        }


def compute_cold_start(inp: ColdStartInput) -> ColdStartBreakdown:
    """Compute expected and worst-case cold start time for a vLLM pod."""
    inp.validate()
    if inp.image_prewarmed or inp.image_size_gib == 0:
        t_image = 0.0
    else:
        # image_size_gib is binary GiB; image_pull_mbps is decimal megabits/s
        bytes_to_pull = inp.image_size_gib * BYTES_PER_GIB
        bytes_per_s = (inp.image_pull_mbps * 1_000_000.0) / 8.0
        t_image = bytes_to_pull / bytes_per_s

    t_weights = (inp.weights_gb * BYTES_PER_GB) / (inp.storage_read_mb_s * BYTES_PER_MB)
    t_nccl = 0.0 if inp.tp_size == 1 else (inp.nccl_base_s + inp.nccl_per_gpu_s * inp.tp_size)
    t_expected = t_image + t_weights + t_nccl + inp.cuda_graph_s + inp.engine_overhead_s
    t_worst = t_expected * inp.safety_factor
    return ColdStartBreakdown(
        t_image_pull_s=t_image,
        t_weights_load_s=t_weights,
        t_nccl_init_s=t_nccl,
        t_cuda_graph_s=inp.cuda_graph_s,
        t_engine_overhead_s=inp.engine_overhead_s,
        t_expected_s=t_expected,
        t_worst_case_s=t_worst,
    )


@dataclass(frozen=True)
class ProbePlan:
    """Calculated Kubernetes startup, readiness, and liveness probe parameters."""

    startup_initial_delay_s: int
    startup_period_s: int
    startup_timeout_s: int
    startup_failure_threshold: int
    startup_budget_s: int
    readiness_period_s: int
    readiness_timeout_s: int
    readiness_failure_threshold: int
    readiness_evict_s: int
    liveness_period_s: int
    liveness_timeout_s: int
    liveness_failure_threshold: int
    liveness_stall_tolerance_s: int

    def to_dict(self) -> dict[str, int]:
        return {
            "startup_initial_delay_s": self.startup_initial_delay_s,
            "startup_period_s": self.startup_period_s,
            "startup_timeout_s": self.startup_timeout_s,
            "startup_failure_threshold": self.startup_failure_threshold,
            "startup_budget_s": self.startup_budget_s,
            "readiness_period_s": self.readiness_period_s,
            "readiness_timeout_s": self.readiness_timeout_s,
            "readiness_failure_threshold": self.readiness_failure_threshold,
            "readiness_evict_s": self.readiness_evict_s,
            "liveness_period_s": self.liveness_period_s,
            "liveness_timeout_s": self.liveness_timeout_s,
            "liveness_failure_threshold": self.liveness_failure_threshold,
            "liveness_stall_tolerance_s": self.liveness_stall_tolerance_s,
        }


def size_probes(
    cold_start_worst_s: float,
    p999_prefill_or_gc_stall_s: float = 18.0,
    startup_initial_delay_s: int = 10,
    startup_period_s: int = 10,
    liveness_period_s: int = 20,
    liveness_stall_safety_factor: float = 3.0,
) -> ProbePlan:
    """Derive safe startup, readiness, and liveness probe thresholds.

    Enforces:
      startup_initial_delay_s + startup_failure_threshold * startup_period_s > cold_start_worst_s
      liveness_failure_threshold * liveness_period_s >= liveness_stall_safety_factor * p999_stall
    """
    if cold_start_worst_s <= 0:
        raise ValueError("cold_start_worst_s must be positive")
    if p999_prefill_or_gc_stall_s < 0:
        raise ValueError("p999_prefill_or_gc_stall_s must be non-negative")
    if startup_period_s < 1 or liveness_period_s < 1:
        raise ValueError("probe periods must be >= 1")

    remaining = max(0.0, cold_start_worst_s - startup_initial_delay_s)
    # Add +1 threshold step so the inequality is strict even on exact multiples
    startup_ft = int(math.floor(remaining / startup_period_s)) + 1
    startup_ft = max(startup_ft, 3)
    startup_budget = startup_initial_delay_s + startup_ft * startup_period_s

    required_liveness_window = max(60.0, p999_prefill_or_gc_stall_s * liveness_stall_safety_factor)
    liveness_ft = max(3, int(math.ceil(required_liveness_window / liveness_period_s)))
    liveness_window = liveness_ft * liveness_period_s

    readiness_period = 5
    readiness_ft = 2
    return ProbePlan(
        startup_initial_delay_s=startup_initial_delay_s,
        startup_period_s=startup_period_s,
        startup_timeout_s=5,
        startup_failure_threshold=startup_ft,
        startup_budget_s=startup_budget,
        readiness_period_s=readiness_period,
        readiness_timeout_s=5,
        readiness_failure_threshold=readiness_ft,
        readiness_evict_s=readiness_period * readiness_ft,
        liveness_period_s=liveness_period_s,
        liveness_timeout_s=10,
        liveness_failure_threshold=liveness_ft,
        liveness_stall_tolerance_s=liveness_window,
    )


@dataclass(frozen=True)
class HostResourcePlan:
    """Guaranteed QoS CPU, host RAM, and /dev/shm allocation plan (in binary GiB)."""

    gpus: int
    cpu_cores: int
    weights_gib: float
    process_rss_gib: float
    shm_gib: int
    kv_swap_gib: float
    headroom_gib: float
    memory_limit_gib: int
    memory_limit_gb_decimal: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": self.gpus,
            "cpu_cores": self.cpu_cores,
            "weights_gib": round(self.weights_gib, 3),
            "process_rss_gib": round(self.process_rss_gib, 3),
            "shm_gib": self.shm_gib,
            "kv_swap_gib": round(self.kv_swap_gib, 3),
            "headroom_gib": round(self.headroom_gib, 3),
            "memory_limit_gib": self.memory_limit_gib,
            "memory_limit_gb_decimal": round(self.memory_limit_gb_decimal, 3),
        }


def size_guaranteed_resources(
    weights_gb: float,
    tp_size: int,
    cpu_per_gpu: int = 8,
    host_stage_fraction: float = 0.75,
    worker_rss_gib: float = 6.0,
    kv_swap_gib: float = 4.0,
    headroom_fraction: float = 0.20,
    shm_override_gib: int | None = None,
) -> HostResourcePlan:
    """Compute Guaranteed QoS CPU, RAM, and /dev/shm tmpfs sizing.

    Crucially, Kubernetes charges emptyDir(medium: Memory) usage against the
    pod's cgroup memory limit, so memory_limit_gib MUST include shm_gib on top
    of process RSS and swap space to avoid silent exit-137 OOMKills.
    """
    if weights_gb <= 0 or tp_size < 1:
        raise ValueError("weights_gb must be positive and tp_size >= 1")
    weights_gib = gb_to_gib(weights_gb)

    # /dev/shm recommendation: avoid 64 MiB Linux default SIGBUS under NCCL/Ray
    if shm_override_gib is not None:
        if shm_override_gib < 1:
            raise ValueError("shm_override_gib must be >= 1")
        shm_gib = int(shm_override_gib)
    else:
        # TP=1 still benefits from 4-8 GiB for Ray/multiproc/PyTorch IPC;
        # multi-GPU TP needs generous NCCL SHM buffers (~4-8 GiB per GPU)
        shm_gib = 8 if tp_size == 1 else int(max(8, 8 * tp_size))

    # Host process RSS during safetensors loading + worker runtime
    process_rss_gib = weights_gib * host_stage_fraction + tp_size * worker_rss_gib
    base_ram = process_rss_gib + shm_gib + kv_swap_gib
    headroom_gib = base_ram * headroom_fraction
    # Round up to next multiple of 8 GiB for clean node bin-packing
    raw_total = base_ram + headroom_gib
    memory_limit_gib = int(math.ceil(raw_total / 8.0) * 8)
    cpu_cores = tp_size * cpu_per_gpu

    return HostResourcePlan(
        gpus=tp_size,
        cpu_cores=cpu_cores,
        weights_gib=weights_gib,
        process_rss_gib=process_rss_gib,
        shm_gib=shm_gib,
        kv_swap_gib=kv_swap_gib,
        headroom_gib=headroom_gib,
        memory_limit_gib=memory_limit_gib,
        memory_limit_gb_decimal=gib_to_gb(memory_limit_gib),
    )


@dataclass(frozen=True)
class DrainBudget:
    """Graceful SSE stream drain and terminationGracePeriodSeconds calculation."""

    t_endpoint_prop_s: float
    prestop_sleep_s: int
    t_queue_p99_s: float
    t_prefill_p99_s: float
    t_decode_p99_s: float
    t_stream_p99_s: float
    t_flush_margin_s: float
    min_termination_grace_s: int
    recommended_termination_grace_s: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_endpoint_prop_s": round(self.t_endpoint_prop_s, 3),
            "prestop_sleep_s": self.prestop_sleep_s,
            "t_queue_p99_s": round(self.t_queue_p99_s, 3),
            "t_prefill_p99_s": round(self.t_prefill_p99_s, 3),
            "t_decode_p99_s": round(self.t_decode_p99_s, 3),
            "t_stream_p99_s": round(self.t_stream_p99_s, 3),
            "t_flush_margin_s": round(self.t_flush_margin_s, 3),
            "min_termination_grace_s": self.min_termination_grace_s,
            "recommended_termination_grace_s": self.recommended_termination_grace_s,
        }


def size_graceful_drain(
    p99_output_tokens: int,
    min_decode_tok_s: float,
    t_queue_p99_s: float = 4.0,
    t_prefill_p99_s: float = 6.0,
    t_endpoint_prop_s: float = 12.0,
    prestop_margin_s: float = 3.0,
    t_flush_margin_s: float = 15.0,
) -> DrainBudget:
    """Compute preStop sleep and terminationGracePeriodSeconds for SSE streams."""
    if p99_output_tokens <= 0 or min_decode_tok_s <= 0:
        raise ValueError("p99_output_tokens and min_decode_tok_s must be positive")
    prestop_sleep_s = int(math.ceil(t_endpoint_prop_s + prestop_margin_s))
    t_decode_p99 = p99_output_tokens / min_decode_tok_s
    t_stream_p99 = t_queue_p99_s + t_prefill_p99_s + t_decode_p99
    min_grace = int(math.ceil(prestop_sleep_s + t_stream_p99 + t_flush_margin_s))
    # Round up to next multiple of 30 s for clean ops policy
    recommended_grace = int(math.ceil(min_grace / 30.0) * 30)
    return DrainBudget(
        t_endpoint_prop_s=t_endpoint_prop_s,
        prestop_sleep_s=prestop_sleep_s,
        t_queue_p99_s=t_queue_p99_s,
        t_prefill_p99_s=t_prefill_p99_s,
        t_decode_p99_s=t_decode_p99,
        t_stream_p99_s=t_stream_p99,
        t_flush_margin_s=t_flush_margin_s,
        min_termination_grace_s=min_grace,
        recommended_termination_grace_s=recommended_grace,
    )


@dataclass(frozen=True)
class RolloutFeasibility:
    """Scheduling deadlock and serving capacity analysis for RollingUpdate + PDB."""

    replicas: int
    gpus_per_pod: int
    spare_gpus: int
    max_surge: int
    max_unavailable: int
    pdb_min_available: int
    surge_deadlock: bool
    pdb_eviction_deadlock: bool
    zero_downtime_capacity: bool
    min_serving_replicas_during_rollout: int
    min_capacity_fraction: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "replicas": self.replicas,
            "gpus_per_pod": self.gpus_per_pod,
            "spare_gpus": self.spare_gpus,
            "max_surge": self.max_surge,
            "max_unavailable": self.max_unavailable,
            "pdb_min_available": self.pdb_min_available,
            "surge_deadlock": self.surge_deadlock,
            "pdb_eviction_deadlock": self.pdb_eviction_deadlock,
            "zero_downtime_capacity": self.zero_downtime_capacity,
            "min_serving_replicas_during_rollout": self.min_serving_replicas_during_rollout,
            "min_capacity_fraction": round(self.min_capacity_fraction, 4),
            "verdict": self.verdict,
        }


def analyse_rollout_feasibility(
    replicas: int,
    gpus_per_pod: int,
    spare_gpus: int,
    max_surge: int,
    max_unavailable: int,
    pdb_min_available: int,
) -> RolloutFeasibility:
    """Check GPU surge scheduling deadlocks, PDB eviction deadlocks, and capacity floor."""
    if replicas < 1 or gpus_per_pod < 1 or spare_gpus < 0:
        raise ValueError("replicas >= 1, gpus_per_pod >= 1, spare_gpus >= 0 required")
    if max_surge < 0 or max_unavailable < 0:
        raise ValueError("max_surge and max_unavailable must be non-negative")
    if max_surge == 0 and max_unavailable == 0:
        raise ValueError("max_surge and max_unavailable cannot both be 0")

    # Deadlock 1: maxUnavailable == 0 requires creating a surge pod first.
    # If spare_gpus < gpus_per_pod, the surge pod stays Pending forever.
    surge_deadlock = (max_unavailable == 0) and (spare_gpus < gpus_per_pod)

    # Deadlock 2: PDB blocks voluntary node drains if minAvailable >= replicas
    # (Kubernetes Eviction API allows 0 disruptions when minAvailable == replicas).
    pdb_eviction_deadlock = pdb_min_available >= replicas

    min_serving = max(0, replicas - max_unavailable)
    min_cap_frac = min_serving / replicas
    zero_downtime = (not surge_deadlock) and (min_serving >= replicas)

    if surge_deadlock:
        verdict = "DEADLOCK_INSUFFICIENT_GPU"
    elif pdb_eviction_deadlock:
        verdict = "DEADLOCK_PDB_BLOCKS_EVICTION"
    elif min_serving == 0:
        verdict = "FULL_OUTAGE_ROLLOUT"
    elif zero_downtime:
        verdict = "ZERO_DOWNTIME_FULL_CAPACITY"
    else:
        verdict = "DEGRADED_CAPACITY_ZERO_OUTAGE"

    return RolloutFeasibility(
        replicas=replicas,
        gpus_per_pod=gpus_per_pod,
        spare_gpus=spare_gpus,
        max_surge=max_surge,
        max_unavailable=max_unavailable,
        pdb_min_available=pdb_min_available,
        surge_deadlock=surge_deadlock,
        pdb_eviction_deadlock=pdb_eviction_deadlock,
        zero_downtime_capacity=zero_downtime,
        min_serving_replicas_during_rollout=min_serving,
        min_capacity_fraction=min_cap_frac,
        verdict=verdict,
    )
