"""Core data models, analytical equations, and EPP composite scoring for GAIE.

Implements the mathematical foundations of Chapter 75 (Consolidated Chapter 19.4):
- Criticality tiers and priority bands for Gateway API Inference Extension (GAIE)
- Analytical prefix-cache fragmentation under stateless random/round-robin routing
- Decimal GB vs binary GiB KV-cache memory sizing
- Composite weighted Endpoint Picker (EPP) scorer (queue + KV% + prefix + LoRA)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Mapping, Optional, Tuple


class CriticalityTier(str, Enum):
    """GAIE InferenceObjective criticality tiers.

    In GAIE's InferenceObjective specification, numeric priority bands determine
    admission order and load-shedding eligibility under cluster saturation:
      - CRITICAL  (priority > 0, default +100): interactive revenue/user-facing traffic
      - STANDARD  (priority == 0): normal operational traffic
      - SHEDDABLE (priority < 0, default -10): batch, evaluation replay, background jobs
    """

    CRITICAL = "Critical"
    STANDARD = "Standard"
    SHEDDABLE = "Sheddable"

    @property
    def default_priority(self) -> int:
        if self is CriticalityTier.CRITICAL:
            return 100
        if self is CriticalityTier.STANDARD:
            return 0
        return -10


@dataclass(frozen=True)
class ReplicaSpec:
    """Physical and serving parameters of a homogeneous model-server pod.

    All capacities are explicit so every analytical check and discrete-event
    simulation can distinguish decimal GB (10^9 B) from binary GiB (2^30 B).
    Default models one H100-class 80 GB replica serving a 32B/35B-class model
    with ~36.6 GiB (39.3 GB decimal) allocated to paged KV-cache blocks.
    """

    replica_id: str
    kv_capacity_tokens: int = 300_000
    kv_bytes_per_token: int = 131_072  # 128 KiB/token (paged GQA BF16/FP16 KV)
    prefill_tok_per_s: float = 28_000.0  # tokens/s effective prefill throughput per replica
    decode_tok_per_s_base: float = 80.0  # per-request decode tok/s at low batch
    max_running_batch: int = 24
    max_lora_slots: int = 2  # resident HBM LoRA slots per GPU replica
    lora_load_ms: float = 160.0  # PCIe host->HBM adapter load stall (ms)
    kv_block_tokens: int = 256  # paged-attention / prefix-cache block size

    @property
    def kv_capacity_bytes(self) -> int:
        return self.kv_capacity_tokens * self.kv_bytes_per_token

    @property
    def kv_capacity_gib(self) -> float:
        return self.kv_capacity_bytes / float(1024 ** 3)

    @property
    def kv_capacity_gb(self) -> float:
        return self.kv_capacity_bytes / 1e9


@dataclass(frozen=True)
class InferenceRequest:
    """A single inference request arriving at the Kubernetes Gateway."""

    request_id: str
    arrival_time_s: float
    workload: str
    session_id: str
    turn_index: int
    criticality: CriticalityTier
    model_name: str
    lora_adapter: Optional[str]
    prefix_blocks: Tuple[str, ...]  # ordered sequence of block hashes (each kv_block_tokens)
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: float = 600.0
    tpot_slo_ms: float = 40.0


@dataclass
class PodTelemetry:
    """Point-in-time Prometheus /metrics snapshot scraped from a model-server pod.

    Maps directly to vLLM / SGLang exported metrics consumed by GAIE EPP:
      - vllm:num_requests_waiting -> queue_waiting
      - vllm:num_requests_running -> requests_running
      - vllm:kv_cache_usage_perc  -> kv_cache_usage_perc (in [0.0, 1.0])
      - vllm:lora_requests_info   -> active_loras
    """

    pod_id: str
    queue_waiting: int = 0
    requests_running: int = 0
    kv_cache_usage_perc: float = 0.0
    warm_cache_usage_perc: float = 0.0
    active_loras: Tuple[str, ...] = ()
    inflight_prefill_tokens: int = 0
    scrape_timestamp_s: float = 0.0
    healthy: bool = True

    @property
    def active_connections(self) -> int:
        return self.queue_waiting + self.requests_running


@dataclass(frozen=True)
class EPPConfig:
    """Endpoint Picker (EPP) filter, scoring, shedding, and scraping parameters."""

    # Composite scorer weights (must be non-negative and sum > 0)
    w_queue: float = 0.30
    w_kv: float = 0.22
    w_prefix: float = 0.44
    w_lora: float = 0.04

    # Normalisation constants for sub-scorers
    queue_norm: float = 6.0  # effective load units where queue sub-score reaches 0.0
    running_weight: float = 0.25  # weight of requests_running in effective queue load
    kv_floor: float = 0.0  # KV occupancy below which KV penalty is 0
    kv_ceil: float = 0.90  # KV occupancy at or above which KV sub-score reaches 0.0
    inflight_token_equiv: float = 5_000.0  # prefill tokens treated as +1 queue unit

    # Criticality-aware load shedding thresholds (applied when ALL healthy pods exceed)
    enable_shedding: bool = True
    sheddable_kv_thresh: float = 0.72
    sheddable_queue_thresh: int = 3
    standard_kv_thresh: float = 0.88
    standard_queue_thresh: int = 10
    critical_kv_thresh: float = 0.98
    critical_queue_thresh: int = 24

    # Control-plane scraping & ext-proc latency
    scrape_interval_ms: float = 100.0
    optimistic_inflight: bool = True
    epp_overhead_ms: float = 1.8  # Envoy ext-proc + EPP scoring overhead
    prefix_index_max_blocks: int = 8_192  # EPP approximate prefix-block table size per pod

    def validate(self) -> None:
        weights = (self.w_queue, self.w_kv, self.w_prefix, self.w_lora)
        if any(w < 0.0 for w in weights):
            raise ValueError("EPP scorer weights must be non-negative")
        if sum(weights) <= 0.0:
            raise ValueError("EPP scorer weights must sum to a positive value")
        if not (0.0 <= self.kv_floor < self.kv_ceil <= 1.0):
            raise ValueError("Require 0.0 <= kv_floor < kv_ceil <= 1.0")
        if self.queue_norm <= 0.0:
            raise ValueError("queue_norm must be strictly positive")
        if self.scrape_interval_ms <= 0.0:
            raise ValueError("scrape_interval_ms must be strictly positive")


def kv_memory_bytes(tokens: int, bytes_per_token: int) -> Dict[str, float]:
    """Return KV-cache footprint in bytes, decimal GB (10^9 B), binary GiB (2^30 B), and MiB."""
    if tokens < 0 or bytes_per_token < 0:
        raise ValueError("tokens and bytes_per_token must be non-negative")
    total_bytes = tokens * bytes_per_token
    return {
        "bytes": float(total_bytes),
        "megabytes_decimal": total_bytes / 1e6,
        "mib_binary": total_bytes / float(1024 ** 2),
        "gb_decimal": total_bytes / 1e9,
        "gib_binary": total_bytes / float(1024 ** 3),
    }


def random_routing_prefix_hit_prob(
    num_replicas: int,
    cache_survival_prob: float = 1.0,
) -> float:
    """Closed-form single-turn prefix hit probability under stateless uniform/RR routing.

    Under uniform random or stateless round-robin routing across R homogeneous
    replicas, turn t >= 2 lands on the replica that processed turn t - 1 with
    probability 1 / R. Multiplied by the probability s in [0, 1] that the KV
    prefix has not been evicted by LRU pressure before turn t arrives, the
    expected hit probability is s / R.
    """
    if num_replicas < 1:
        raise ValueError("num_replicas must be >= 1")
    if not (0.0 <= cache_survival_prob <= 1.0):
        raise ValueError("cache_survival_prob must lie in [0.0, 1.0]")
    return cache_survival_prob / float(num_replicas)


def multi_turn_unique_replicas_visited(num_turns: int, num_replicas: int) -> float:
    """Expected number of distinct replicas holding duplicate prefix copies after T turns.

    Under independent uniform routing across R replicas, each replica avoids being
    selected across T turns with probability (1 - 1/R)^T, so the expected number
    of duplicate copies of a single session's system/RAG prefix stored across the
    cluster is:
        E[D(T, R)] = R * (1 - (1 - 1/R)^T)
    """
    if num_turns < 0 or num_replicas < 1:
        raise ValueError("num_turns >= 0 and num_replicas >= 1 required")
    return float(num_replicas) * (1.0 - (1.0 - 1.0 / float(num_replicas)) ** num_turns)


def effective_cluster_kv_capacity(
    num_replicas: int,
    per_replica_tokens: int,
    mean_duplication_factor: float,
) -> float:
    """Effective unique-token KV cache capacity across R replicas under duplication D >= 1."""
    if num_replicas < 1 or per_replica_tokens <= 0:
        raise ValueError("num_replicas >= 1 and per_replica_tokens > 0 required")
    if mean_duplication_factor < 1.0 or mean_duplication_factor > float(num_replicas):
        raise ValueError("mean_duplication_factor must lie in [1.0, num_replicas]")
    return (num_replicas * per_replica_tokens) / mean_duplication_factor


def heterogeneous_work_ratio(
    short_prefill_tokens: int,
    long_prefill_tokens: int,
    prefill_tok_per_s: float,
    quadratic_coeff_s_per_tok2: float = 0.0,
) -> Dict[str, float]:
    """Compare prefill compute time of two single connections with different prompt lengths.

    Demonstrates why L4/L7 Least-Connections sees two active sockets as identical
    ('1 connection each') while actual GPU prefill work differs by 10x to >100x.
    """
    if short_prefill_tokens <= 0 or long_prefill_tokens <= 0 or prefill_tok_per_s <= 0:
        raise ValueError("Token counts and prefill throughput must be strictly positive")
    t_short = (
        short_prefill_tokens / prefill_tok_per_s
        + quadratic_coeff_s_per_tok2 * (short_prefill_tokens ** 2)
    )
    t_long = (
        long_prefill_tokens / prefill_tok_per_s
        + quadratic_coeff_s_per_tok2 * (long_prefill_tokens ** 2)
    )
    return {
        "token_ratio": long_prefill_tokens / float(short_prefill_tokens),
        "short_prefill_ms": t_short * 1000.0,
        "long_prefill_ms": t_long * 1000.0,
        "work_time_ratio": t_long / t_short,
    }


def is_pod_saturated_for_tier(
    telemetry: PodTelemetry,
    criticality: CriticalityTier,
    cfg: EPPConfig,
    optimistic_queue_add: int = 0,
    optimistic_inflight_tokens: int = 0,
    kv_capacity_tokens: int = 300_000,
) -> bool:
    """Evaluate whether a single pod is saturated for the given criticality tier."""
    if not telemetry.healthy:
        return True
    eff_queue = (
        float(telemetry.queue_waiting)
        + float(telemetry.inflight_prefill_tokens) / cfg.inflight_token_equiv
    )
    if cfg.optimistic_inflight:
        eff_queue += float(optimistic_queue_add)
        eff_queue += float(optimistic_inflight_tokens) / cfg.inflight_token_equiv

    eff_kv = telemetry.kv_cache_usage_perc
    if cfg.optimistic_inflight and optimistic_inflight_tokens > 0:
        eff_kv = min(1.0, eff_kv + optimistic_inflight_tokens / float(kv_capacity_tokens))

    if criticality is CriticalityTier.SHEDDABLE:
        return (
            eff_kv >= cfg.sheddable_kv_thresh
            or eff_queue >= float(cfg.sheddable_queue_thresh)
        )
    if criticality is CriticalityTier.STANDARD:
        return (
            eff_kv >= cfg.standard_kv_thresh
            or eff_queue >= float(cfg.standard_queue_thresh)
        )
    # CRITICAL
    return (
        eff_kv >= cfg.critical_kv_thresh
        or eff_queue >= float(cfg.critical_queue_thresh)
    )


def compute_composite_score(
    req: InferenceRequest,
    telemetry: PodTelemetry,
    prefix_hit_fraction: float,
    cfg: EPPConfig,
    optimistic_queue_add: int = 0,
    optimistic_inflight_tokens: int = 0,
) -> Dict[str, float]:
    """Compute the GAIE Endpoint Picker composite score S(x, i) in [0, 1].

    S(x, i) = (w_q * s_queue + w_k * s_kv + w_p * s_prefix + w_l * s_lora) / W_sum

    where:
      - s_queue  = max(0, 1 - eff_queue / queue_norm)
      - s_kv     = 1 - clamp((u_i - kv_floor) / (kv_ceil - kv_floor), 0, 1)
      - s_prefix = clamp(prefix_hit_fraction, 0, 1)
      - s_lora   = 1.0 if req.lora_adapter is None or in telemetry.active_loras else 0.0
    """
    cfg.validate()
    eff_queue = (
        float(telemetry.queue_waiting)
        + cfg.running_weight * float(telemetry.requests_running)
        + float(telemetry.inflight_prefill_tokens) / cfg.inflight_token_equiv
    )
    if cfg.optimistic_inflight:
        eff_queue += float(optimistic_queue_add)
        eff_queue += float(optimistic_inflight_tokens) / cfg.inflight_token_equiv

    s_queue = max(0.0, 1.0 - eff_queue / cfg.queue_norm)

    kv_u = min(
        1.0,
        telemetry.kv_cache_usage_perc + 0.60 * telemetry.warm_cache_usage_perc,
    )
    if kv_u <= cfg.kv_floor:
        s_kv = 1.0
    elif kv_u >= cfg.kv_ceil:
        s_kv = 0.0
    else:
        s_kv = 1.0 - (kv_u - cfg.kv_floor) / (cfg.kv_ceil - cfg.kv_floor)

    s_prefix = max(0.0, min(1.0, prefix_hit_fraction))

    if req.lora_adapter is None:
        s_lora = 1.0
    else:
        s_lora = 1.0 if req.lora_adapter in telemetry.active_loras else 0.0

    w_sum = cfg.w_queue + cfg.w_kv + cfg.w_prefix + cfg.w_lora
    total = (
        cfg.w_queue * s_queue
        + cfg.w_kv * s_kv
        + cfg.w_prefix * s_prefix
        + cfg.w_lora * s_lora
    ) / w_sum

    return {
        "s_queue": round(s_queue, 6),
        "s_kv": round(s_kv, 6),
        "s_prefix": round(s_prefix, 6),
        "s_lora": round(s_lora, 6),
        "composite": round(total, 6),
    }


def score_candidates(
    req: InferenceRequest,
    pods: Iterable[PodTelemetry],
    prefix_hits_by_pod: Mapping[str, float],
    cfg: EPPConfig,
    optimistic_queues: Optional[Mapping[str, int]] = None,
    optimistic_tokens: Optional[Mapping[str, int]] = None,
    kv_capacity_tokens: int = 300_000,
    tie_break_counts: Optional[Mapping[str, int]] = None,
) -> Tuple[Optional[str], bool, Dict[str, Dict[str, float]]]:
    """Run the GAIE EPP filter -> score -> pick pipeline on a candidate pod list.

    Returns:
      (chosen_pod_id_or_None, was_shed, per_pod_score_breakdown)
    """
    cfg.validate()
    opt_q = optimistic_queues or {}
    opt_t = optimistic_tokens or {}
    tb = tie_break_counts or {}
    healthy_pods = [p for p in pods if p.healthy]
    if not healthy_pods:
        return None, True, {}

    # Filter stage: check criticality-aware saturation gate
    non_saturated = [
        p
        for p in healthy_pods
        if not is_pod_saturated_for_tier(
            p,
            req.criticality,
            cfg,
            optimistic_queue_add=opt_q.get(p.pod_id, 0),
            optimistic_inflight_tokens=opt_t.get(p.pod_id, 0),
            kv_capacity_tokens=kv_capacity_tokens,
        )
    ]

    if cfg.enable_shedding and not non_saturated:
        # All healthy pods exceed saturation threshold for this criticality tier -> HTTP 429
        return None, True, {}

    candidates = non_saturated if non_saturated else healthy_pods

    # Score stage
    breakdown: Dict[str, Dict[str, float]] = {}
    for pod in candidates:
        breakdown[pod.pod_id] = compute_composite_score(
            req=req,
            telemetry=pod,
            prefix_hit_fraction=prefix_hits_by_pod.get(pod.pod_id, 0.0),
            cfg=cfg,
            optimistic_queue_add=opt_q.get(pod.pod_id, 0),
            optimistic_inflight_tokens=opt_t.get(pod.pod_id, 0),
        )

    # Pick stage: highest composite score, breaking ties by lowest KV usage,
    # lowest effective queue, and lowest historical dispatch count.
    pod_map = {p.pod_id: p for p in candidates}
    best_id = max(
        breakdown.keys(),
        key=lambda pid: (
            round(breakdown[pid]["composite"], 5),
            -round(pod_map[pid].kv_cache_usage_perc, 4),
            -(pod_map[pid].queue_waiting + opt_q.get(pid, 0)),
            -tb.get(pid, 0),
        ),
    )
    return best_id, False, breakdown
