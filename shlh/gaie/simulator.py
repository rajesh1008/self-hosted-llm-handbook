"""Discrete-event multi-replica LLM cluster routing simulator for GAIE.

Compares five Kubernetes routing strategies under identical seeded workloads:
  1. round_robin       - Standard kube-proxy / Envoy stateless Round-Robin
  2. least_connections - Standard L7 Least-Connections (running + waiting sockets)
  3. p2c               - Envoy Power-of-Two-Choices on open connections
  4. epp_no_shed       - GAIE EPP composite scoring without load shedding
  5. gaie_epp          - Full GAIE EPP (queue + KV% + prefix + LoRA + shedding)

Models reference-counted paged KV-cache blocks (vLLM Automatic Prefix Caching /
SGLang RadixAttention semantics), multi-LoRA HBM LRU residency, chunked prefill
interference, periodic Prometheus telemetry scraping, and optimistic inflight
accounting inside the Endpoint Picker.

Every simulation run is deterministic on CPU (Tier T0) with explicit RNG seeds.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from .models import (
    CriticalityTier,
    EPPConfig,
    InferenceRequest,
    PodTelemetry,
    ReplicaSpec,
    score_candidates,
)


@dataclass
class RequestOutcome:
    """Measured telemetry for one simulated inference request."""

    request_id: str
    workload: str
    criticality: CriticalityTier
    routed_pod: Optional[str]
    shed: bool
    prompt_tokens: int
    matched_prefix_tokens: int
    uncached_prefill_tokens: int
    output_tokens: int
    lora_hit: bool
    queue_wait_ms: float
    prefill_ms: float
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    ttft_slo_met: bool


@dataclass
class SimulationSummary:
    """Aggregated cluster and per-workload metrics from one simulation run."""

    policy: str
    num_replicas: int
    total_requests: int
    admitted_requests: int
    shed_requests: int
    shed_rate: float
    prefix_cache_hit_rate: float  # token-weighted matched_prefix / prompt_tokens
    lora_cache_hit_rate: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p95_tpot_ms: float
    slo_attainment_overall: float
    critical_p95_ttft_ms: float
    critical_slo_attainment: float
    critical_shed_count: int
    sheddable_shed_count: int
    peak_kv_util: float
    mean_kv_util: float
    replica_request_counts: Dict[str, int]
    per_workload: Dict[str, Dict[str, float]]


class _ReplicaState:
    """Physical state of a single vLLM/SGLang model-server replica pod.

    Uses reference-counted paged KV blocks matching vLLM Automatic Prefix
    Caching (APC):
      - Active (pinned) KV blocks are shared across concurrent requests with
        identical prefix hashes (deduplicated in HBM).
      - When a request finishes, its prefix blocks with refcount 0 transition
        to the evictable LRU warm prefix cache rather than being discarded.
      - Warm LRU blocks are evicted strictly when pinned + decode + warm
        blocks exceed `kv_capacity_tokens`.
    """

    def __init__(self, spec: ReplicaSpec) -> None:
        self.spec = spec
        self.pod_id = spec.replica_id
        self.healthy = True

        # Running requests: req_id -> (req, list_of_(block_hash, tokens), decode_tokens)
        self.running_requests: Dict[
            str, Tuple[InferenceRequest, List[Tuple[str, int]], int]
        ] = {}

        # Reference-counted pinned prefix blocks currently held by active requests
        self.pinned_refs: Dict[str, int] = {}
        self.pinned_block_tokens: Dict[str, int] = {}
        self.pinned_tokens_total: int = 0
        self.active_decode_tokens: int = 0

        # Warm (evictable, refcount == 0) LRU prefix blocks
        self.warm_cache: OrderedDict[str, int] = OrderedDict()
        self.warm_tokens_total: int = 0

        # Waiting queue (FCFS inside the engine)
        self.waiting: Deque[InferenceRequest] = deque()

        # Prefill compute timeline
        self.prefill_free_at_s: float = 0.0

        # Multi-LoRA HBM resident LRU cache
        self.active_loras: OrderedDict[str, None] = OrderedDict()

        # Accounting
        self.requests_served: int = 0
        self.peak_kv_util: float = 0.0
        self.kv_util_samples: List[float] = []

    @property
    def active_kv_tokens(self) -> int:
        return self.pinned_tokens_total + self.active_decode_tokens

    @property
    def kv_usage_perc(self) -> float:
        """Matches vLLM `vllm:kv_cache_usage_perc` (active/pinned KV occupancy)."""
        return min(1.0, self.active_kv_tokens / float(self.spec.kv_capacity_tokens))

    @property
    def open_connections(self) -> int:
        return len(self.running_requests) + len(self.waiting)

    def _request_block_sizes(self, req: InferenceRequest) -> List[Tuple[str, int]]:
        block_size = self.spec.kv_block_tokens
        rem = req.prompt_tokens
        out: List[Tuple[str, int]] = []
        for bhash in req.prefix_blocks:
            btoks = min(block_size, rem)
            rem -= btoks
            if btoks <= 0:
                break
            out.append((bhash, btoks))
        return out

    def _marginal_new_active_tokens(self, req: InferenceRequest) -> int:
        new_toks = req.output_tokens
        for bhash, btoks in self._request_block_sizes(req):
            if bhash not in self.pinned_refs:
                new_toks += btoks
        return new_toks

    def can_admit(self, req: InferenceRequest) -> bool:
        if len(self.running_requests) >= self.spec.max_running_batch:
            return False
        marginal = self._marginal_new_active_tokens(req)
        return (self.active_kv_tokens + marginal) <= self.spec.kv_capacity_tokens

    def _evict_warm_to_fit(self) -> None:
        budget = max(0, self.spec.kv_capacity_tokens - self.active_kv_tokens)
        while self.warm_tokens_total > budget and self.warm_cache:
            _, toks = self.warm_cache.popitem(last=False)
            self.warm_tokens_total -= toks

    def pin_and_match_prefix(
        self, req: InferenceRequest
    ) -> Tuple[int, List[Tuple[str, int]]]:
        """Compute exact longest-common-prefix hit, pin blocks, and evict LRU if needed."""
        blocks = self._request_block_sizes(req)
        matched_tokens = 0
        still_matching = True

        for bhash, btoks in blocks:
            in_pinned = bhash in self.pinned_refs
            in_warm = bhash in self.warm_cache
            if still_matching and (in_pinned or in_warm):
                matched_tokens += btoks
            else:
                still_matching = False

        # Pin all blocks for the lifetime of this request
        for bhash, btoks in blocks:
            if bhash in self.pinned_refs:
                self.pinned_refs[bhash] += 1
            else:
                if bhash in self.warm_cache:
                    warm_t = self.warm_cache.pop(bhash)
                    self.warm_tokens_total -= warm_t
                self.pinned_refs[bhash] = 1
                self.pinned_block_tokens[bhash] = btoks
                self.pinned_tokens_total += btoks

        self.active_decode_tokens += req.output_tokens
        self._evict_warm_to_fit()
        return matched_tokens, blocks

    def release_request(self, req_id: str) -> None:
        entry = self.running_requests.pop(req_id, None)
        if entry is None:
            return
        _, blocks, decode_toks = entry
        self.active_decode_tokens = max(0, self.active_decode_tokens - decode_toks)
        for bhash, btoks in blocks:
            cnt = self.pinned_refs.get(bhash, 0)
            if cnt <= 1:
                self.pinned_refs.pop(bhash, None)
                removed_t = self.pinned_block_tokens.pop(bhash, btoks)
                self.pinned_tokens_total = max(0, self.pinned_tokens_total - removed_t)
                # Move released prefix block into evictable warm LRU cache
                if bhash not in self.warm_cache:
                    self.warm_cache[bhash] = removed_t
                    self.warm_tokens_total += removed_t
                else:
                    self.warm_cache.move_to_end(bhash)
            else:
                self.pinned_refs[bhash] = cnt - 1
        self._evict_warm_to_fit()

    def touch_lora(self, adapter: Optional[str]) -> Tuple[bool, float]:
        """Return (was_resident, swap_stall_seconds)."""
        if adapter is None:
            return True, 0.0
        if adapter in self.active_loras:
            self.active_loras.move_to_end(adapter)
            return True, 0.0
        if len(self.active_loras) >= self.spec.max_lora_slots:
            self.active_loras.popitem(last=False)
        self.active_loras[adapter] = None
        return False, self.spec.lora_load_ms / 1000.0

    def snapshot(self, now_s: float) -> PodTelemetry:
        rem_prefill_s = max(0.0, self.prefill_free_at_s - now_s)
        rem_prefill_tokens = int(rem_prefill_s * self.spec.prefill_tok_per_s)
        warm_u = min(1.0, self.warm_tokens_total / float(self.spec.kv_capacity_tokens))
        return PodTelemetry(
            pod_id=self.pod_id,
            queue_waiting=len(self.waiting),
            requests_running=len(self.running_requests),
            kv_cache_usage_perc=self.kv_usage_perc,
            warm_cache_usage_perc=warm_u,
            active_loras=tuple(self.active_loras.keys()),
            inflight_prefill_tokens=rem_prefill_tokens,
            scrape_timestamp_s=now_s,
            healthy=self.healthy,
        )


class _EPPPrefixIndexer:
    """In-memory approximate prefix-block indexer maintained by the Endpoint Picker."""

    def __init__(self, pod_ids: Sequence[str], max_blocks_per_pod: int = 8_192) -> None:
        self._max_blocks = max_blocks_per_pod
        self._tables: Dict[str, OrderedDict[str, None]] = {
            pid: OrderedDict() for pid in pod_ids
        }

    def estimate_hit_fraction(self, pod_id: str, req: InferenceRequest) -> float:
        if not req.prefix_blocks or req.prompt_tokens <= 0:
            return 0.0
        tbl = self._tables[pod_id]
        matched_blocks = 0
        for bhash in req.prefix_blocks:
            if bhash in tbl:
                matched_blocks += 1
            else:
                break
        return min(1.0, matched_blocks / float(len(req.prefix_blocks)))

    def indexed_block_count(self, pod_id: str) -> int:
        return len(self._tables[pod_id])

    def record_dispatch(self, pod_id: str, req: InferenceRequest) -> None:
        tbl = self._tables[pod_id]
        for bhash in req.prefix_blocks:
            if bhash in tbl:
                tbl.move_to_end(bhash)
            else:
                tbl[bhash] = None
                if len(tbl) > self._max_blocks:
                    tbl.popitem(last=False)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def generate_saffron_workload(
    seed: int = 20270319,
    duration_s: float = 180.0,
    arrival_scale: float = 1.0,
    include_surge_batch: bool = False,
) -> List[InferenceRequest]:
    """Generate a deterministic synthetic multi-turn workload trace for Saffron Ledger.

    Models Saffron Ledger's four concurrent cluster workloads operating in the
    classic multi-replica working-set regime (C < W < R*C, where per-replica KV
    capacity C < aggregate multi-turn prefix working set W < cluster capacity R*C):
      - coding_assistant   (Critical, multi-turn sessions 5-7 turns, ~12k base + 1k/turn,
                            LoRA saffron-code-lora, TTFT SLO 600 ms)
      - knowledge_assistant (Critical, multi-turn sessions 4-6 turns, ~8.5k dossier+policy
                             prefix + growing history, LoRA saffron-policy-lora,
                             TTFT SLO 550 ms)
      - tax_notice_triage  (Standard, 1-turn calls, 512-tok shared system prefix + 600 tok,
                            LoRA saffron-tax-lora, TTFT SLO 800 ms)
      - invoice_eval_batch (Sheddable, staging replay & overnight batch extraction,
                            2,048-3,840 tok prompts, LoRA saffron-invoice-lora, TTFT SLO 2000 ms)
    """
    rng = random.Random(seed)
    requests: List[InferenceRequest] = []
    block_tok = 256
    req_counter = 0

    def make_blocks(
        prefix_tag: str, n_tokens: int, shared_prefix_blocks: Sequence[str] = ()
    ) -> Tuple[str, ...]:
        total_blocks = max(1, math.ceil(n_tokens / block_tok))
        blocks = list(shared_prefix_blocks[:total_blocks])
        idx = len(blocks)
        while len(blocks) < total_blocks:
            blocks.append(f"{prefix_tag}:b{idx}")
            idx += 1
        return tuple(blocks)

    tax_shared = tuple(f"saffron_tax_sys:b{i}" for i in range(2))  # 512 tokens
    invoice_shared = tuple(f"saffron_inv_sys:b{i}" for i in range(3))  # 768 tokens

    # 1. Coding assistant multi-turn sessions (Critical)
    # 25 concurrent engineering sessions, 10-14 turns (matching Case Ledger's long coding loops)
    num_coding_sessions = max(3, int(round(25 * arrival_scale)))
    for s_idx in range(num_coding_sessions):
        workspace_base = [
            f"code_ws_s{s_idx}:b{i}" for i in range(44)
        ]  # 11,264 tokens base
        n_turns = rng.randint(10, 14)
        t_cur = rng.uniform(0.3, max(1.0, duration_s * 0.25))
        session_blocks: List[str] = list(workspace_base)
        for turn in range(1, n_turns + 1):
            if t_cur > duration_s:
                break
            add_blocks = rng.randint(2, 3)  # 512-768 new tokens per step
            for k in range(add_blocks):
                session_blocks.append(f"code_s{s_idx}_t{turn}_k{k}")
            prompt_toks = len(session_blocks) * block_tok
            output_toks = rng.randint(150, 250)
            req_counter += 1
            requests.append(
                InferenceRequest(
                    request_id=f"req-{req_counter:05d}",
                    arrival_time_s=round(t_cur, 6),
                    workload="coding_assistant",
                    session_id=f"code-s{s_idx}",
                    turn_index=turn,
                    criticality=CriticalityTier.CRITICAL,
                    model_name="qwen3.6-35b-a3b",
                    lora_adapter="saffron-code-lora",
                    prefix_blocks=tuple(session_blocks),
                    prompt_tokens=prompt_toks,
                    output_tokens=output_toks,
                    ttft_slo_ms=600.0,
                    tpot_slo_ms=35.0,
                )
            )
            t_cur += rng.uniform(8.5, 13.0)

    # 2. Knowledge assistant multi-turn sessions (Critical)
    # 34 concurrent client-dossier sessions, 7-10 turns (~8.7k base + growing Q&A)
    num_ka_sessions = max(4, int(round(34 * arrival_scale)))
    for s_idx in range(num_ka_sessions):
        n_turns = rng.randint(7, 10)
        t_cur = rng.uniform(0.2, max(1.0, duration_s * 0.30))
        dossier_blocks = [
            f"ka_s{s_idx}_rag:b{i}" for i in range(34)
        ]  # 8,704 tokens base
        for turn in range(1, n_turns + 1):
            if t_cur > duration_s:
                break
            add_blocks = rng.randint(2, 3)  # 512-768 new tokens per turn
            for k in range(add_blocks):
                dossier_blocks.append(f"ka_s{s_idx}_t{turn}_k{k}")
            prompt_toks = len(dossier_blocks) * block_tok
            output_toks = rng.randint(160, 260)
            req_counter += 1
            requests.append(
                InferenceRequest(
                    request_id=f"req-{req_counter:05d}",
                    arrival_time_s=round(t_cur, 6),
                    workload="knowledge_assistant",
                    session_id=f"ka-s{s_idx}",
                    turn_index=turn,
                    criticality=CriticalityTier.CRITICAL,
                    model_name="qwen3.6-35b-a3b",
                    lora_adapter="saffron-policy-lora",
                    prefix_blocks=tuple(dossier_blocks),
                    prompt_tokens=prompt_toks,
                    output_tokens=output_toks,
                    ttft_slo_ms=550.0,
                    tpot_slo_ms=38.0,
                )
            )
            t_cur += rng.uniform(10.0, 15.0)

    # 3. Tax notice triage single-turn calls (Standard)
    num_tax = max(8, int(round(110 * arrival_scale)))
    for idx in range(num_tax):
        t_cur = rng.uniform(0.0, duration_s)
        prompt_toks = rng.randint(900, 1_350)
        output_toks = rng.randint(150, 240)
        req_counter += 1
        requests.append(
            InferenceRequest(
                request_id=f"req-{req_counter:05d}",
                arrival_time_s=round(t_cur, 6),
                workload="tax_notice_triage",
                session_id=f"tax-{idx}",
                turn_index=1,
                criticality=CriticalityTier.STANDARD,
                model_name="qwen3.6-35b-a3b",
                lora_adapter="saffron-tax-lora",
                prefix_blocks=make_blocks(f"tax_{idx}", prompt_toks, tax_shared),
                prompt_tokens=prompt_toks,
                output_tokens=output_toks,
                ttft_slo_ms=800.0,
                tpot_slo_ms=45.0,
            )
        )

    # 4. Invoice extraction / staging evaluation replay (Sheddable)
    num_batch = max(8, int(round((220 if include_surge_batch else 70) * arrival_scale)))
    for idx in range(num_batch):
        if include_surge_batch and idx < int(num_batch * 0.78):
            # Concentrated surge wave mimicking staging evaluation replay + month-end invoice batch
            t_cur = rng.uniform(duration_s * 0.25, duration_s * 0.65)
            prompt_toks = rng.randint(6_500, 11_000)
            output_toks = rng.randint(280, 520)
        else:
            t_cur = rng.uniform(0.0, duration_s)
            prompt_toks = rng.randint(1_800, 3_200)
            output_toks = rng.randint(140, 240)
        req_counter += 1
        requests.append(
            InferenceRequest(
                request_id=f"req-{req_counter:05d}",
                arrival_time_s=round(t_cur, 6),
                workload="invoice_eval_batch",
                session_id=f"batch-{idx}",
                turn_index=1,
                criticality=CriticalityTier.SHEDDABLE,
                model_name="qwen3.6-35b-a3b",
                lora_adapter="saffron-invoice-lora",
                prefix_blocks=make_blocks(f"batch_{idx}", prompt_toks, invoice_shared),
                prompt_tokens=prompt_toks,
                output_tokens=output_toks,
                ttft_slo_ms=2000.0,
                tpot_slo_ms=80.0,
            )
        )

    requests.sort(key=lambda r: (r.arrival_time_s, r.request_id))
    return requests


def simulate_cluster(
    requests: Sequence[InferenceRequest],
    policy: str,
    num_replicas: int = 4,
    replica_template: Optional[ReplicaSpec] = None,
    epp_config: Optional[EPPConfig] = None,
    seed: int = 42,
) -> Tuple[SimulationSummary, List[RequestOutcome]]:
    """Run deterministic discrete-event simulation for one routing policy.

    Supported policies:
      - 'round_robin'
      - 'least_connections'
      - 'p2c'
      - 'epp_no_shed'
      - 'gaie_epp'
    """
    valid_policies = {"round_robin", "least_connections", "p2c", "epp_no_shed", "gaie_epp"}
    if policy not in valid_policies:
        raise ValueError(f"Unknown policy '{policy}'. Expected one of {sorted(valid_policies)}")
    if num_replicas < 1:
        raise ValueError("num_replicas must be >= 1")

    base_spec = replica_template or ReplicaSpec(replica_id="replica-0")
    cfg = epp_config or EPPConfig()
    if policy == "epp_no_shed":
        cfg = EPPConfig(
            w_queue=cfg.w_queue,
            w_kv=cfg.w_kv,
            w_prefix=cfg.w_prefix,
            w_lora=cfg.w_lora,
            queue_norm=cfg.queue_norm,
            running_weight=cfg.running_weight,
            kv_floor=cfg.kv_floor,
            kv_ceil=cfg.kv_ceil,
            inflight_token_equiv=cfg.inflight_token_equiv,
            enable_shedding=False,
            sheddable_kv_thresh=cfg.sheddable_kv_thresh,
            sheddable_queue_thresh=cfg.sheddable_queue_thresh,
            standard_kv_thresh=cfg.standard_kv_thresh,
            standard_queue_thresh=cfg.standard_queue_thresh,
            critical_kv_thresh=cfg.critical_kv_thresh,
            critical_queue_thresh=cfg.critical_queue_thresh,
            scrape_interval_ms=cfg.scrape_interval_ms,
            optimistic_inflight=cfg.optimistic_inflight,
            epp_overhead_ms=cfg.epp_overhead_ms,
            prefix_index_max_blocks=cfg.prefix_index_max_blocks,
        )
    cfg.validate()

    rng = random.Random(seed)
    replicas: List[_ReplicaState] = [
        _ReplicaState(
            ReplicaSpec(
                replica_id=f"vllm-pod-{i}",
                kv_capacity_tokens=base_spec.kv_capacity_tokens,
                kv_bytes_per_token=base_spec.kv_bytes_per_token,
                prefill_tok_per_s=base_spec.prefill_tok_per_s,
                decode_tok_per_s_base=base_spec.decode_tok_per_s_base,
                max_running_batch=base_spec.max_running_batch,
                max_lora_slots=base_spec.max_lora_slots,
                lora_load_ms=base_spec.lora_load_ms,
                kv_block_tokens=base_spec.kv_block_tokens,
            )
        )
        for i in range(num_replicas)
    ]
    replica_map: Dict[str, _ReplicaState] = {r.pod_id: r for r in replicas}
    pod_ids = [r.pod_id for r in replicas]

    # EPP state
    indexer = _EPPPrefixIndexer(pod_ids, max_blocks_per_pod=cfg.prefix_index_max_blocks)
    telemetry_cache: Dict[str, PodTelemetry] = {r.pod_id: r.snapshot(0.0) for r in replicas}
    opt_queue: Dict[str, int] = {pid: 0 for pid in pod_ids}
    opt_tokens: Dict[str, int] = {pid: 0 for pid in pod_ids}
    dispatch_counts: Dict[str, int] = {pid: 0 for pid in pod_ids}
    rr_cursor = 0

    # Event priority queue: (event_time_s, event_type, seq, payload)
    # event_type priority at equal timestamps: 0=COMPLETE, 1=SCRAPE, 2=ARRIVAL
    events: List[Tuple[float, int, int, Any]] = []
    seq = 0

    max_arrival_s = max((r.arrival_time_s for r in requests), default=0.0)
    for req in requests:
        seq += 1
        heapq.heappush(events, (req.arrival_time_s, 2, seq, req))

    scrape_period_s = cfg.scrape_interval_ms / 1000.0
    if policy in ("epp_no_shed", "gaie_epp") and requests:
        t_scrape = scrape_period_s
        while t_scrape <= max_arrival_s + 2.0:
            seq += 1
            heapq.heappush(events, (t_scrape, 1, seq, None))
            t_scrape += scrape_period_s

    outcomes: List[RequestOutcome] = []
    routing_overhead_ms = (
        cfg.epp_overhead_ms if policy in ("epp_no_shed", "gaie_epp") else 0.4
    )

    def start_on_replica(rep: _ReplicaState, req: InferenceRequest, now_s: float) -> None:
        nonlocal seq
        matched_tokens, blocks = rep.pin_and_match_prefix(req)
        rep.running_requests[req.request_id] = (req, blocks, req.output_tokens)
        rep.requests_served += 1
        u = rep.kv_usage_perc
        if u > rep.peak_kv_util:
            rep.peak_kv_util = u
        rep.kv_util_samples.append(u)

        uncached_tokens = max(0, req.prompt_tokens - matched_tokens)
        lora_hit, lora_stall_s = rep.touch_lora(req.lora_adapter)

        batch_n = len(rep.running_requests)
        kv_pressure_factor = 1.0 + (2.0 * max(0.0, u - 0.78))
        eff_prefill_tps = rep.spec.prefill_tok_per_s / (
            (1.0 + 0.03 * max(0, batch_n - 1)) * kv_pressure_factor
        )
        prefill_compute_s = (max(32, uncached_tokens) / eff_prefill_tps) + lora_stall_s

        prefill_start_s = max(now_s, rep.prefill_free_at_s)
        prefill_end_s = prefill_start_s + prefill_compute_s
        rep.prefill_free_at_s = prefill_end_s

        eff_decode_tps = rep.spec.decode_tok_per_s_base / (
            (1.0 + 0.04 * max(0, batch_n - 1)) * (1.0 + 0.5 * max(0.0, u - 0.75))
        )
        decode_s = req.output_tokens / max(5.0, eff_decode_tps)
        finish_s = prefill_end_s + decode_s

        queue_wait_ms = max(0.0, (prefill_start_s - req.arrival_time_s) * 1000.0)
        prefill_ms = prefill_compute_s * 1000.0
        ttft_ms = (prefill_end_s - req.arrival_time_s) * 1000.0 + routing_overhead_ms
        tpot_ms = (decode_s * 1000.0) / max(1, req.output_tokens)
        total_ms = (finish_s - req.arrival_time_s) * 1000.0 + routing_overhead_ms

        outcomes.append(
            RequestOutcome(
                request_id=req.request_id,
                workload=req.workload,
                criticality=req.criticality,
                routed_pod=rep.pod_id,
                shed=False,
                prompt_tokens=req.prompt_tokens,
                matched_prefix_tokens=matched_tokens,
                uncached_prefill_tokens=uncached_tokens,
                output_tokens=req.output_tokens,
                lora_hit=lora_hit,
                queue_wait_ms=round(queue_wait_ms, 3),
                prefill_ms=round(prefill_ms, 3),
                ttft_ms=round(ttft_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                total_latency_ms=round(total_ms, 3),
                ttft_slo_met=(ttft_ms <= req.ttft_slo_ms),
            )
        )

        seq += 1
        heapq.heappush(events, (finish_s, 0, seq, (rep.pod_id, req.request_id)))

    def select_pod(req: InferenceRequest) -> Tuple[Optional[str], bool]:
        nonlocal rr_cursor
        if policy == "round_robin":
            chosen = pod_ids[rr_cursor % num_replicas]
            rr_cursor += 1
            return chosen, False
        if policy == "least_connections":
            chosen_rep = min(
                replicas,
                key=lambda r: (r.open_connections, dispatch_counts[r.pod_id], r.pod_id),
            )
            dispatch_counts[chosen_rep.pod_id] += 1
            return chosen_rep.pod_id, False
        if policy == "p2c":
            if num_replicas == 1:
                return pod_ids[0], False
            a, b = rng.sample(replicas, 2)
            chosen_rep = a if a.open_connections <= b.open_connections else b
            dispatch_counts[chosen_rep.pod_id] += 1
            return chosen_rep.pod_id, False

        # GAIE EPP
        prefix_hits = {
            pid: indexer.estimate_hit_fraction(pid, req) for pid in pod_ids
        }
        indexed_blocks = {pid: indexer.indexed_block_count(pid) for pid in pod_ids}
        chosen, was_shed, _ = score_candidates(
            req=req,
            pods=telemetry_cache.values(),
            prefix_hits_by_pod=prefix_hits,
            cfg=cfg,
            optimistic_queues=opt_queue,
            optimistic_tokens=opt_tokens,
            kv_capacity_tokens=base_spec.kv_capacity_tokens,
            tie_break_counts=indexed_blocks,
        )
        if chosen is not None and not was_shed:
            dispatch_counts[chosen] += 1
            if cfg.optimistic_inflight:
                opt_queue[chosen] += 1
                est_uncached = int(req.prompt_tokens * (1.0 - prefix_hits[chosen]))
                opt_tokens[chosen] += est_uncached
            indexer.record_dispatch(chosen, req)
        return chosen, was_shed

    while events:
        now_s, etype, _, payload = heapq.heappop(events)

        if etype == 0:
            pod_id, req_id = payload
            rep = replica_map[pod_id]
            rep.release_request(req_id)
            while rep.waiting and rep.can_admit(rep.waiting[0]):
                next_req = rep.waiting.popleft()
                start_on_replica(rep, next_req, now_s)

        elif etype == 1:
            for rep in replicas:
                telemetry_cache[rep.pod_id] = rep.snapshot(now_s)
                opt_queue[rep.pod_id] = 0
                opt_tokens[rep.pod_id] = 0

        elif etype == 2:
            req = payload
            chosen_id, was_shed = select_pod(req)
            if was_shed or chosen_id is None:
                outcomes.append(
                    RequestOutcome(
                        request_id=req.request_id,
                        workload=req.workload,
                        criticality=req.criticality,
                        routed_pod=None,
                        shed=True,
                        prompt_tokens=req.prompt_tokens,
                        matched_prefix_tokens=0,
                        uncached_prefill_tokens=0,
                        output_tokens=0,
                        lora_hit=False,
                        queue_wait_ms=0.0,
                        prefill_ms=0.0,
                        ttft_ms=round(routing_overhead_ms, 3),
                        tpot_ms=0.0,
                        total_latency_ms=round(routing_overhead_ms, 3),
                        ttft_slo_met=False,
                    )
                )
                continue

            rep = replica_map[chosen_id]
            if not rep.waiting and rep.can_admit(req):
                start_on_replica(rep, req, now_s)
            else:
                rep.waiting.append(req)

    summary = _aggregate_outcomes(policy, replicas, outcomes)
    return summary, outcomes


def _aggregate_outcomes(
    policy: str,
    replicas: Sequence[_ReplicaState],
    outcomes: Sequence[RequestOutcome],
) -> SimulationSummary:
    total = len(outcomes)
    admitted = [o for o in outcomes if not o.shed]
    shed = [o for o in outcomes if o.shed]

    total_prompt_toks = sum(o.prompt_tokens for o in admitted)
    total_matched_toks = sum(o.matched_prefix_tokens for o in admitted)
    prefix_hit_rate = (
        total_matched_toks / float(total_prompt_toks) if total_prompt_toks > 0 else 0.0
    )
    lora_hit_rate = (
        sum(1 for o in admitted if o.lora_hit) / float(len(admitted))
        if admitted
        else 0.0
    )

    ttfts = [o.ttft_ms for o in admitted]
    tpots = [o.tpot_ms for o in admitted]
    slo_overall = (
        sum(1 for o in admitted if o.ttft_slo_met) / float(len(admitted))
        if admitted
        else 0.0
    )

    crit_all = [o for o in outcomes if o.criticality is CriticalityTier.CRITICAL]
    crit_admitted = [o for o in crit_all if not o.shed]
    crit_ttfts = [o.ttft_ms for o in crit_admitted]
    crit_slo = (
        sum(1 for o in crit_admitted if o.ttft_slo_met) / float(len(crit_all))
        if crit_all
        else 0.0
    )
    crit_shed = sum(1 for o in crit_all if o.shed)
    sheddable_shed = sum(
        1 for o in shed if o.criticality is CriticalityTier.SHEDDABLE
    )

    all_kv_samples = [u for r in replicas for u in r.kv_util_samples]
    peak_kv = max((r.peak_kv_util for r in replicas), default=0.0)
    mean_kv = (
        sum(all_kv_samples) / float(len(all_kv_samples)) if all_kv_samples else 0.0
    )

    workloads = sorted({o.workload for o in outcomes})
    per_wl: Dict[str, Dict[str, float]] = {}
    for wl in workloads:
        wl_all = [o for o in outcomes if o.workload == wl]
        wl_adm = [o for o in wl_all if not o.shed]
        wl_prompt = sum(o.prompt_tokens for o in wl_adm)
        wl_match = sum(o.matched_prefix_tokens for o in wl_adm)
        wl_ttft = [o.ttft_ms for o in wl_adm]
        per_wl[wl] = {
            "total": float(len(wl_all)),
            "admitted": float(len(wl_adm)),
            "shed": float(len(wl_all) - len(wl_adm)),
            "shed_rate": round((len(wl_all) - len(wl_adm)) / float(len(wl_all)), 4)
            if wl_all
            else 0.0,
            "prefix_hit_rate": round(wl_match / float(wl_prompt), 4)
            if wl_prompt > 0
            else 0.0,
            "lora_hit_rate": round(
                sum(1 for o in wl_adm if o.lora_hit) / float(len(wl_adm)), 4
            )
            if wl_adm
            else 0.0,
            "mean_ttft_ms": round(sum(wl_ttft) / float(len(wl_ttft)), 2)
            if wl_ttft
            else 0.0,
            "p50_ttft_ms": round(_percentile(wl_ttft, 50), 2),
            "p95_ttft_ms": round(_percentile(wl_ttft, 95), 2),
            "p99_ttft_ms": round(_percentile(wl_ttft, 99), 2),
            "slo_attainment": round(
                sum(1 for o in wl_adm if o.ttft_slo_met) / float(len(wl_all)), 4
            )
            if wl_all
            else 0.0,
        }

    return SimulationSummary(
        policy=policy,
        num_replicas=len(replicas),
        total_requests=total,
        admitted_requests=len(admitted),
        shed_requests=len(shed),
        shed_rate=round(len(shed) / float(total), 4) if total > 0 else 0.0,
        prefix_cache_hit_rate=round(prefix_hit_rate, 4),
        lora_cache_hit_rate=round(lora_hit_rate, 4),
        mean_ttft_ms=round(sum(ttfts) / float(len(ttfts)), 2) if ttfts else 0.0,
        p50_ttft_ms=round(_percentile(ttfts, 50), 2),
        p95_ttft_ms=round(_percentile(ttfts, 95), 2),
        p99_ttft_ms=round(_percentile(ttfts, 99), 2),
        p95_tpot_ms=round(_percentile(tpots, 95), 2),
        slo_attainment_overall=round(slo_overall, 4),
        critical_p95_ttft_ms=round(_percentile(crit_ttfts, 95), 2),
        critical_slo_attainment=round(crit_slo, 4),
        critical_shed_count=crit_shed,
        sheddable_shed_count=sheddable_shed,
        peak_kv_util=round(peak_kv, 4),
        mean_kv_util=round(mean_kv, 4),
        replica_request_counts={r.pod_id: r.requests_served for r in replicas},
        per_workload=per_wl,
    )
