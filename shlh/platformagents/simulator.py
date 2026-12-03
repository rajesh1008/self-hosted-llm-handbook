"""Discrete-event simulator and analytical models for platform-scale agentic serving.

Covers:
- Quadratic multi-turn token accumulation and within-session/cross-session prefix reuse.
- KV-cache eviction physics during external tool waits (including the LRU fixed-point
  thrashing cascade and Tier-2 host-DRAM KV offload mitigation).
- Runaway loop heavy-tail token and cost amplification.
- Multi-replica routing comparison: Round-Robin vs Pure Sticky Session Affinity vs
  Prefix-Aware Bounded-Load Consistent Hashing (PABL) under normal load and fan-out
  subagent bursts.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


BYTES_PER_GIB: int = 1024 ** 3
BYTES_PER_GB: int = 1000 ** 3


@dataclass(frozen=True)
class ModelKvSpec:
    """Hardware and KV-cache geometry for a self-hosted coding model replica."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int  # 2 for BF16/FP16, 1 for FP8
    hbm_kv_pool_gib: float
    dram_offload_gib: float = 0.0
    prefill_tok_per_s: float = 22_000.0
    decode_tok_per_s: float = 65.0
    batched_decode_tok_per_s: float = 2_600.0  # Continuous-batching aggregate decode tok/s per replica
    dram_restore_gb_per_s: float = 40.0  # decimal GB/s effective unidirectional PCIe Gen5 DMA
    fixed_overhead_ms: float = 18.0

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact bytes per token across K and V tensors for all layers."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes

    @property
    def hbm_capacity_tokens(self) -> int:
        """Maximum KV tokens storable in HBM pool (binary GiB converted to bytes)."""
        return int((self.hbm_kv_pool_gib * BYTES_PER_GIB) // self.kv_bytes_per_token)

    @property
    def dram_capacity_tokens(self) -> int:
        """Maximum KV tokens storable in host-DRAM Tier-2 offload pool."""
        return int((self.dram_offload_gib * BYTES_PER_GIB) // self.kv_bytes_per_token)

    def dram_restore_ms(self, tokens: int) -> float:
        """Time in milliseconds to DMA-restore cached KV blocks from host DRAM to HBM."""
        if tokens <= 0 or self.dram_restore_gb_per_s <= 0:
            return 0.0
        total_bytes = tokens * self.kv_bytes_per_token
        seconds = total_bytes / (self.dram_restore_gb_per_s * BYTES_PER_GB)
        return seconds * 1000.0

    def prefill_ms(self, uncached_tokens: int) -> float:
        """Lower-bound prefill time in milliseconds for uncached tokens."""
        if uncached_tokens <= 0:
            return 0.0
        return (uncached_tokens / self.prefill_tok_per_s) * 1000.0


def saffron_coding_model_spec(dram_offload_gib: float = 0.0) -> ModelKvSpec:
    """Synthetic planning spec for Saffron Ledger's self-hosted 35B-class coding replica.

    40 layers, 8 GQA KV heads, head_dim 128, BF16 KV cache (163,840 B/token = 160 KiB/token),
    36.0 GiB HBM KV pool on an 80 GB (74.51 GiB) H100-class GPU after FP8 weights and runtime.
    """
    return ModelKvSpec(
        name="saffron/coder-35b-fp8",
        num_layers=40,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,
        hbm_kv_pool_gib=36.0,
        dram_offload_gib=dram_offload_gib,
        prefill_tok_per_s=22_000.0,
        decode_tok_per_s=65.0,
        batched_decode_tok_per_s=2_600.0,
        dram_restore_gb_per_s=40.0,
        fixed_overhead_ms=18.0,
    )


@dataclass(frozen=True)
class MultiTurnSessionMath:
    """Closed-form token accounting for an agentic multi-turn session."""

    steps: int
    base_prompt_tokens: int
    delta_tokens_per_step: int
    shared_system_tokens: int
    visible_output_per_step: int
    reasoning_output_per_step: int
    total_prompt_tokens: int
    final_context_tokens: int
    resend_amplification: float
    within_session_shareable_tokens: int
    within_session_max_hit_rate: float
    cross_session_max_hit_rate: float
    total_output_tokens: int


def compute_multiturn_session_math(
    steps: int = 18,
    base_prompt_tokens: int = 12_000,
    delta_tokens_per_step: int = 1_000,
    shared_system_tokens: int = 8_000,
    visible_output_per_step: int = 300,
    reasoning_output_per_step: int = 500,
) -> MultiTurnSessionMath:
    """Derive exact quadratic prompt growth and theoretical prefix-reuse ceilings."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if base_prompt_tokens < 0 or delta_tokens_per_step < 0:
        raise ValueError("token counts must be non-negative")
    if shared_system_tokens > base_prompt_tokens:
        raise ValueError("shared_system_tokens cannot exceed base_prompt_tokens")

    total_prompt = steps * base_prompt_tokens + delta_tokens_per_step * (steps * (steps - 1) // 2)
    final_ctx = base_prompt_tokens + (steps - 1) * delta_tokens_per_step
    resend_amp = total_prompt / final_ctx if final_ctx > 0 else 0.0

    # Within-session prefix reuse: step k >= 2 shares exact prefix L_{k-1}
    within_shareable = (steps - 1) * base_prompt_tokens + delta_tokens_per_step * (
        (steps - 1) * (steps - 2) // 2
    )
    within_max_hit = within_shareable / total_prompt if total_prompt > 0 else 0.0

    # Cross-session prefix reuse adds shared_system_tokens hit on step 1
    cross_shareable = within_shareable + shared_system_tokens
    cross_max_hit = cross_shareable / total_prompt if total_prompt > 0 else 0.0

    total_output = steps * (visible_output_per_step + reasoning_output_per_step)
    return MultiTurnSessionMath(
        steps=steps,
        base_prompt_tokens=base_prompt_tokens,
        delta_tokens_per_step=delta_tokens_per_step,
        shared_system_tokens=shared_system_tokens,
        visible_output_per_step=visible_output_per_step,
        reasoning_output_per_step=reasoning_output_per_step,
        total_prompt_tokens=total_prompt,
        final_context_tokens=final_ctx,
        resend_amplification=round(resend_amp, 4),
        within_session_shareable_tokens=within_shareable,
        within_session_max_hit_rate=round(within_max_hit, 6),
        cross_session_max_hit_rate=round(cross_max_hit, 6),
        total_output_tokens=total_output,
    )


@dataclass(frozen=True)
class RunawayTailImpact:
    """Impact of a heavy-tail runaway loop fraction on fleet prompt tokens and cost."""

    normal_steps: int
    runaway_steps: int
    runaway_fraction: float
    normal_session_prompt_tokens: int
    runaway_session_prompt_tokens: int
    per_run_amplification: float
    runaway_share_of_fleet_prompts: float
    fleet_prompt_inflation_factor: float
    monthly_sessions: int
    baseline_monthly_cost_usd: float
    inflated_monthly_cost_usd: float


def compute_runaway_tail_impact(
    normal_steps: int = 18,
    runaway_steps: int = 100,
    runaway_fraction: float = 0.03,
    base_prompt_tokens: int = 12_000,
    delta_tokens_per_step: int = 1_000,
    output_per_step: int = 800,
    cache_hit_rate: float = 0.80,
    monthly_sessions: int = 11_340,
    input_usd_per_mtok: float = 10.0,
    cached_usd_per_mtok: float = 1.0,
    output_usd_per_mtok: float = 50.0,
) -> RunawayTailImpact:
    """Quantify how a small fraction of runaway loops dominates fleet token volume and spend."""
    if not (0.0 <= runaway_fraction <= 1.0):
        raise ValueError("runaway_fraction must be in [0, 1]")
    norm = compute_multiturn_session_math(
        steps=normal_steps,
        base_prompt_tokens=base_prompt_tokens,
        delta_tokens_per_step=delta_tokens_per_step,
        visible_output_per_step=output_per_step,
        reasoning_output_per_step=0,
    )
    run = compute_multiturn_session_math(
        steps=runaway_steps,
        base_prompt_tokens=base_prompt_tokens,
        delta_tokens_per_step=delta_tokens_per_step,
        visible_output_per_step=output_per_step,
        reasoning_output_per_step=0,
    )
    f = runaway_fraction
    weighted_prompt = (1.0 - f) * norm.total_prompt_tokens + f * run.total_prompt_tokens
    runaway_share = (f * run.total_prompt_tokens) / weighted_prompt if weighted_prompt > 0 else 0.0
    inflation = weighted_prompt / norm.total_prompt_tokens

    def _cost(prompt_tok: float, out_tok: float) -> float:
        uncached = prompt_tok * (1.0 - cache_hit_rate)
        cached = prompt_tok * cache_hit_rate
        return (
            (uncached / 1e6) * input_usd_per_mtok
            + (cached / 1e6) * cached_usd_per_mtok
            + (out_tok / 1e6) * output_usd_per_mtok
        )

    base_monthly = monthly_sessions * _cost(norm.total_prompt_tokens, norm.total_output_tokens)
    weighted_out = (1.0 - f) * norm.total_output_tokens + f * run.total_output_tokens
    inflated_monthly = monthly_sessions * _cost(weighted_prompt, weighted_out)

    return RunawayTailImpact(
        normal_steps=normal_steps,
        runaway_steps=runaway_steps,
        runaway_fraction=runaway_fraction,
        normal_session_prompt_tokens=norm.total_prompt_tokens,
        runaway_session_prompt_tokens=run.total_prompt_tokens,
        per_run_amplification=round(run.total_prompt_tokens / norm.total_prompt_tokens, 4),
        runaway_share_of_fleet_prompts=round(runaway_share, 6),
        fleet_prompt_inflation_factor=round(inflation, 4),
        monthly_sessions=monthly_sessions,
        baseline_monthly_cost_usd=round(base_monthly, 2),
        inflated_monthly_cost_usd=round(inflated_monthly, 2),
    )


@dataclass(frozen=True)
class KvEvictionFixedPoint:
    """Self-consistent LRU eviction lifetime and miss probability under tool wait."""

    hbm_kv_pool_gib: float
    dram_offload_gib: float
    tool_wait_s: float
    turn_arrival_rate_hz: float
    hbm_eviction_lifetime_s: float
    dram_eviction_lifetime_s: float
    hbm_hit_prob: float
    dram_hit_prob: float
    cold_miss_prob: float
    effective_alloc_tok_per_s: float
    expected_ttft_ms: float
    thrashing: bool


def solve_kv_eviction_fixed_point(
    spec: ModelKvSpec,
    tool_wait_s: float,
    turn_arrival_rate_hz: float = 2.5,
    mean_prefix_tokens: int = 20_000,
    delta_tokens: int = 1_000,
    output_tokens: int = 800,
    active_pinned_fraction: float = 0.32,
    wait_cv: float = 0.45,
    max_iters: int = 120,
) -> KvEvictionFixedPoint:
    """Solve the self-consistent LRU KV-eviction fixed point on a single replica.

    Uses a smooth log-normal CDF for the tool-wait distribution centred at `tool_wait_s`
    with coefficient of variation `wait_cv` to compute P(T_tool > tau_evict) and iterate
    R_alloc = lambda * (delta + output + p_hbm_miss * mean_prefix) to convergence.
    Note that DRAM offload restores evicted blocks into HBM without recomputing prefill,
    still allocating HBM blocks upon return, while DRAM itself uses its much larger pool
    to decide whether the block must be recomputed from scratch.
    """
    if tool_wait_s <= 0:
        raise ValueError("tool_wait_s must be positive")
    if turn_arrival_rate_hz <= 0:
        raise ValueError("turn_arrival_rate_hz must be positive")

    c_hbm_inactive = max(1.0, spec.hbm_capacity_tokens * (1.0 - active_pinned_fraction))
    c_dram = float(spec.dram_capacity_tokens)

    sigma = math.sqrt(math.log(1.0 + wait_cv * wait_cv))
    mu = math.log(tool_wait_s) - 0.5 * sigma * sigma

    def _prob_wait_le(tau: float) -> float:
        if tau <= 0:
            return 0.0
        z = (math.log(tau) - mu) / (sigma * math.sqrt(2.0))
        return 0.5 * (1.0 + math.erf(z))

    # Fixed-point damped iteration for HBM allocation rate R_alloc
    r_alloc = turn_arrival_rate_hz * (delta_tokens + output_tokens + 0.1 * mean_prefix_tokens)
    tau_hbm = c_hbm_inactive / max(1.0, r_alloc)
    p_hbm_hit = _prob_wait_le(tau_hbm)

    for _ in range(max_iters):
        p_hbm_miss = 1.0 - p_hbm_hit
        r_target = turn_arrival_rate_hz * (
            delta_tokens + output_tokens + p_hbm_miss * mean_prefix_tokens
        )
        prev_r = r_alloc
        r_alloc = 0.5 * r_alloc + 0.5 * r_target
        tau_hbm = c_hbm_inactive / max(1.0, r_alloc)
        new_p = _prob_wait_le(tau_hbm)
        if abs(new_p - p_hbm_hit) < 1e-7 and abs(r_alloc - prev_r) < 1e-3:
            p_hbm_hit = new_p
            break
        p_hbm_hit = new_p

    # Tier-2 Host-DRAM eviction lifetime: DRAM absorbs blocks evicted from HBM at rate R_alloc
    if c_dram > 0:
        tau_dram = (c_hbm_inactive + c_dram) / max(1.0, r_alloc)
        p_within_dram = _prob_wait_le(tau_dram)
        p_dram_hit = max(0.0, p_within_dram - p_hbm_hit)
    else:
        tau_dram = tau_hbm
        p_dram_hit = 0.0

    p_cold = max(0.0, 1.0 - p_hbm_hit - p_dram_hit)

    ttft_hbm_hit = spec.fixed_overhead_ms + spec.prefill_ms(delta_tokens)
    ttft_dram_hit = (
        spec.fixed_overhead_ms + spec.dram_restore_ms(mean_prefix_tokens) + spec.prefill_ms(delta_tokens)
    )
    ttft_cold = spec.fixed_overhead_ms + spec.prefill_ms(mean_prefix_tokens + delta_tokens)

    expected_ttft = (
        p_hbm_hit * ttft_hbm_hit + p_dram_hit * ttft_dram_hit + p_cold * ttft_cold
    )
    return KvEvictionFixedPoint(
        hbm_kv_pool_gib=spec.hbm_kv_pool_gib,
        dram_offload_gib=spec.dram_offload_gib,
        tool_wait_s=round(tool_wait_s, 3),
        turn_arrival_rate_hz=round(turn_arrival_rate_hz, 3),
        hbm_eviction_lifetime_s=round(tau_hbm, 3),
        dram_eviction_lifetime_s=round(tau_dram, 3),
        hbm_hit_prob=round(p_hbm_hit, 4),
        dram_hit_prob=round(p_dram_hit, 4),
        cold_miss_prob=round(p_cold, 4),
        effective_alloc_tok_per_s=round(r_alloc, 1),
        expected_ttft_ms=round(expected_ttft, 2),
        thrashing=(p_hbm_hit < 0.35 and p_dram_hit < 0.35),
    )


@dataclass
class _LruKvCache:
    """Byte-accurate per-replica LRU prefix block cache (HBM + optional DRAM offload)."""

    hbm_capacity_tokens: int
    dram_capacity_tokens: int
    _hbm: Dict[str, Tuple[int, float]] = field(default_factory=dict)  # key -> (tokens, last_access)
    _dram: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    _hbm_used: int = 0
    _dram_used: int = 0
    evictions_hbm: int = 0
    evictions_dram: int = 0

    def lookup(self, key: str, now_s: float) -> Tuple[str, int]:
        """Return ('hbm', tokens), ('dram', tokens), or ('miss', 0)."""
        if key in self._hbm:
            toks, _ = self._hbm[key]
            self._hbm[key] = (toks, now_s)
            return ("hbm", toks)
        if key in self._dram:
            toks, _ = self._dram.pop(key)
            self._dram_used -= toks
            self.insert(key, toks, now_s)
            return ("dram", toks)
        return ("miss", 0)

    def insert(self, key: str, tokens: int, now_s: float) -> None:
        """Insert or update a session prefix in HBM, evicting oldest entries to DRAM or drop."""
        if tokens <= 0:
            return
        if key in self._hbm:
            old_toks, _ = self._hbm[key]
            self._hbm_used -= old_toks
        if key in self._dram:
            old_toks, _ = self._dram.pop(key)
            self._dram_used -= old_toks

        if tokens > self.hbm_capacity_tokens:
            # Too large for single HBM cache pool; cannot retain
            return

        while self._hbm_used + tokens > self.hbm_capacity_tokens and self._hbm:
            victim_key = min(self._hbm.items(), key=lambda kv: kv[1][1])[0]
            v_toks, v_ts = self._hbm.pop(victim_key)
            self._hbm_used -= v_toks
            self.evictions_hbm += 1
            if self.dram_capacity_tokens > 0 and v_toks <= self.dram_capacity_tokens:
                self._insert_dram(victim_key, v_toks, v_ts)

        self._hbm[key] = (tokens, now_s)
        self._hbm_used += tokens

    def _insert_dram(self, key: str, tokens: int, ts: float) -> None:
        while self._dram_used + tokens > self.dram_capacity_tokens and self._dram:
            victim_key = min(self._dram.items(), key=lambda kv: kv[1][1])[0]
            v_toks, _ = self._dram.pop(victim_key)
            self._dram_used -= v_toks
            self.evictions_dram += 1
        self._dram[key] = (tokens, ts)
        self._dram_used += tokens


@dataclass(frozen=True)
class RoutingSimConfig:
    """Configuration for the multi-replica agentic serving discrete-event simulation."""

    num_replicas: int = 4
    num_sessions: int = 64
    steps_per_session: int = 18
    base_prompt_tokens: int = 12_000
    shared_system_tokens: int = 8_000
    delta_tokens_per_step: int = 1_000
    output_tokens_per_step: int = 800
    fanout_burst_multiplier: float = 1.0  # 1.0 = steady, 3.0 = 3x subagent fan-out burst
    bounded_load_gamma: float = 1.25
    arrival_window_s: float = 260.0
    active_pinned_fraction: float = 0.35
    seed: int = 20261203
    # Tool wait mixture: (probability, min_s, max_s) representing fast IO, search, lint, pytest/build
    tool_wait_mixture: Tuple[Tuple[float, float, float], ...] = (
        (0.45, 0.15, 0.60),   # read_file / git_status
        (0.30, 0.90, 3.20),   # ripgrep / AST symbol lookup / lint
        (0.15, 4.50, 11.00),  # unit test subset / MCP schema query
        (0.10, 14.00, 28.00), # full pytest suite / build / slow DB MCP
    )


@dataclass(frozen=True)
class RoutingSimResult:
    """Aggregate performance and load-balance metrics for one routing policy."""

    policy: str
    fanout_burst_multiplier: float
    dram_offload_gib: float
    total_turns: int
    total_prompt_tokens: int
    total_cached_hbm_tokens: int
    total_cached_dram_tokens: int
    total_uncached_tokens: int
    prefix_hit_rate: float
    hbm_hit_rate: float
    dram_hit_rate: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    mean_ttft_ms: float
    mean_queue_wait_ms: float
    max_to_mean_replica_load: float
    jains_fairness_index: float
    replica_turns: Tuple[int, ...]
    hbm_evictions_total: int


def _consistent_hash_ring(key: str, num_replicas: int) -> List[int]:
    """Deterministic preference ordering of replicas for a given session/prefix key."""
    scored = []
    for r in range(num_replicas):
        h = hashlib.sha256(f"{key}::replica-{r}".encode("utf-8")).digest()
        score = int.from_bytes(h[:8], "big")
        scored.append((score, r))
    scored.sort(key=lambda item: item[0])
    return [r for _, r in scored]


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _sample_tool_wait(rng: random.Random, mixture: Sequence[Tuple[float, float, float]]) -> float:
    u = rng.random()
    acc = 0.0
    for prob, lo, hi in mixture:
        acc += prob
        if u <= acc:
            return rng.uniform(lo, hi)
    _, lo, hi = mixture[-1]
    return rng.uniform(lo, hi)


def simulate_agentic_routing(
    policy: str,
    spec: ModelKvSpec,
    config: RoutingSimConfig,
) -> RoutingSimResult:
    """Run a deterministic discrete-event simulation of multi-turn agentic sessions across replicas.

    Policies supported:
    - ``round_robin``: stateless turn-by-turn rotation across replicas.
    - ``sticky_affinity``: pure consistent-hash session/parent affinity (no overflow).
    - ``prefix_bounded_load``: consistent-hash prefix affinity with bounded-load overflow
      ceiling ``config.bounded_load_gamma`` (spills to secondary ring replica when primary
      backlog exceeds gamma * cluster mean).
    """
    if policy not in ("round_robin", "sticky_affinity", "prefix_bounded_load"):
        raise ValueError(f"Unsupported routing policy: {policy}")
    if config.num_replicas < 1:
        raise ValueError("num_replicas must be >= 1")

    rng = random.Random(config.seed)
    n_rep = config.num_replicas

    # Per-replica state: discrete-event next-free timestamp for prefill/decode compute pipe,
    # LRU KV cache, and active backlog metric (estimated remaining compute seconds).
    # Effective inactive HBM prefix cache capacity after reserving active running slots
    inactive_hbm_cap = max(
        1, int(spec.hbm_capacity_tokens * (1.0 - config.active_pinned_fraction))
    )
    caches = [
        _LruKvCache(
            hbm_capacity_tokens=inactive_hbm_cap,
            dram_capacity_tokens=spec.dram_capacity_tokens,
        )
        for _ in range(n_rep)
    ]
    # Model a replica with parallel decode slots: compute-busy timeline tracks prefill + batched decode
    replica_free_at = [0.0 for _ in range(n_rep)]
    replica_turns = [0 for _ in range(n_rep)]
    replica_compute_s = [0.0 for _ in range(n_rep)]
    system_prefix_warm = [False for _ in range(n_rep)]

    # Pre-generate sessions, including fan-out subagent bursts anchored to parent session keys
    # Event tuple: (arrival_time_s, event_seq, session_id, affinity_key, step_idx, steps_total)
    events: List[Tuple[float, int, str, str, int, int]] = []
    seq = 0

    for s_idx in range(config.num_sessions):
        start_t = rng.uniform(0.0, config.arrival_window_s)
        parent_id = f"sess-{s_idx:04d}"
        steps = max(4, int(round(rng.gauss(config.steps_per_session, 2.5))))
        heapq.heappush(events, (start_t, seq, parent_id, parent_id, 1, steps))
        seq += 1

        # Under fan-out burst multiplier > 1.0, a subset of sessions spawn clustered subagents
        # sharing the parent's repo/session affinity key at a burst epoch
        if config.fanout_burst_multiplier > 1.0 and (s_idx % 4 == 0):
            n_children = int(round((config.fanout_burst_multiplier - 1.0) * 3.0))
            burst_t = start_t + rng.uniform(5.0, 20.0)
            shared_burst_key = f"repo-hot-{s_idx % max(1, n_rep // 2)}"
            for c_idx in range(n_children):
                child_id = f"{parent_id}-sub-{c_idx}"
                child_steps = max(4, steps // 2)
                heapq.heappush(
                    events,
                    (burst_t + rng.uniform(0.0, 2.5), seq, child_id, shared_burst_key, 1, child_steps),
                )
                seq += 1

    rr_cursor = 0
    # Track per-session sticky target when spilled on prefix_bounded_load so subagent keeps new affinity
    spilled_affinity: Dict[str, int] = {}

    ttft_samples: List[float] = []
    queue_wait_samples: List[float] = []
    total_prompt = 0
    total_hbm_cached = 0
    total_dram_cached = 0
    total_uncached = 0
    total_turns = 0

    while events:
        now_s, _, session_id, affinity_key, step_idx, steps_total = heapq.heappop(events)
        prompt_len = config.base_prompt_tokens + (step_idx - 1) * config.delta_tokens_per_step

        # Select replica
        if policy == "round_robin":
            rep = rr_cursor % n_rep
            rr_cursor += 1
        elif policy == "sticky_affinity":
            rep = _consistent_hash_ring(affinity_key, n_rep)[0]
        else:  # prefix_bounded_load
            backlogs = [max(0.0, replica_free_at[r] - now_s) for r in range(n_rep)]
            mean_backlog = sum(backlogs) / n_rep
            mean_comp = max(1e-6, sum(replica_compute_s) / n_rep)
            ring = _consistent_hash_ring(affinity_key, n_rep)
            preferred = spilled_affinity.get(session_id, ring[0])

            pref_backlog = backlogs[preferred]
            pref_ratio = replica_compute_s[preferred] / mean_comp if sum(replica_compute_s) > 15.0 else 1.0
            overloaded = (pref_backlog > max(0.30, config.bounded_load_gamma * mean_backlog)) or (
                pref_ratio > config.bounded_load_gamma and pref_backlog > 0.15
            )
            if not overloaded:
                rep = preferred
            else:
                rep = min(ring, key=lambda r: (backlogs[r], replica_compute_s[r]))
                spilled_affinity[session_id] = rep

        # Check KV cache on chosen replica
        cache = caches[rep]
        hit_tier, cached_len = cache.lookup(session_id, now_s)
        if hit_tier == "miss":
            if system_prefix_warm[rep]:
                cached_hbm = min(config.shared_system_tokens, prompt_len)
                cached_dram = 0
            else:
                cached_hbm = 0
                cached_dram = 0
        elif hit_tier == "hbm":
            cached_hbm = min(cached_len, prompt_len)
            cached_dram = 0
        else:  # dram
            cached_hbm = 0
            cached_dram = min(cached_len, prompt_len)

        uncached = max(0, prompt_len - cached_hbm - cached_dram)
        system_prefix_warm[rep] = True

        # Compute queue wait, restore time, prefill time, and batched decode GPU time
        queue_wait_s = max(0.0, replica_free_at[rep] - now_s)
        restore_ms = spec.dram_restore_ms(cached_dram)
        prefill_ms = spec.prefill_ms(uncached)
        ttft_ms = queue_wait_s * 1000.0 + spec.fixed_overhead_ms + restore_ms + prefill_ms

        decode_compute_s = config.output_tokens_per_step / spec.batched_decode_tok_per_s
        session_decode_wall_s = config.output_tokens_per_step / spec.decode_tok_per_s
        step_compute_s = (spec.fixed_overhead_ms + restore_ms + prefill_ms) / 1000.0 + decode_compute_s

        start_service_s = max(now_s, replica_free_at[rep])
        replica_free_at[rep] = start_service_s + step_compute_s
        replica_turns[rep] += 1
        replica_compute_s[rep] += step_compute_s

        # Store reasoning-stripped reusable prefix L_k in replica KV cache at end of turn
        turn_end_s = start_service_s + (spec.fixed_overhead_ms + restore_ms + prefill_ms) / 1000.0 + session_decode_wall_s
        cache.insert(session_id, prompt_len, turn_end_s)

        # Record metrics
        ttft_samples.append(ttft_ms)
        queue_wait_samples.append(queue_wait_s * 1000.0)
        total_prompt += prompt_len
        total_hbm_cached += cached_hbm
        total_dram_cached += cached_dram
        total_uncached += uncached
        total_turns += 1

        # Schedule next step after external tool wait
        if step_idx < steps_total:
            tool_wait_s = _sample_tool_wait(rng, config.tool_wait_mixture)
            next_arrival = turn_end_s + tool_wait_s
            heapq.heappush(
                events,
                (next_arrival, seq, session_id, affinity_key, step_idx + 1, steps_total),
            )
            seq += 1

    ttft_samples.sort()
    mean_compute = sum(replica_compute_s) / n_rep if n_rep else 1.0
    max_to_mean = (max(replica_compute_s) / mean_compute) if mean_compute > 0 else 1.0
    sum_x = sum(replica_compute_s)
    sum_x2 = sum(x * x for x in replica_compute_s)
    jains = (sum_x * sum_x) / (n_rep * sum_x2) if sum_x2 > 0 else 1.0

    prefix_hit = (total_hbm_cached + total_dram_cached) / total_prompt if total_prompt else 0.0
    hbm_hit = total_hbm_cached / total_prompt if total_prompt else 0.0
    dram_hit = total_dram_cached / total_prompt if total_prompt else 0.0

    return RoutingSimResult(
        policy=policy,
        fanout_burst_multiplier=config.fanout_burst_multiplier,
        dram_offload_gib=spec.dram_offload_gib,
        total_turns=total_turns,
        total_prompt_tokens=total_prompt,
        total_cached_hbm_tokens=total_hbm_cached,
        total_cached_dram_tokens=total_dram_cached,
        total_uncached_tokens=total_uncached,
        prefix_hit_rate=round(prefix_hit, 4),
        hbm_hit_rate=round(hbm_hit, 4),
        dram_hit_rate=round(dram_hit, 4),
        p50_ttft_ms=round(_percentile(ttft_samples, 50.0), 2),
        p95_ttft_ms=round(_percentile(ttft_samples, 95.0), 2),
        p99_ttft_ms=round(_percentile(ttft_samples, 99.0), 2),
        mean_ttft_ms=round(sum(ttft_samples) / len(ttft_samples), 2) if ttft_samples else 0.0,
        mean_queue_wait_ms=round(sum(queue_wait_samples) / len(queue_wait_samples), 2)
        if queue_wait_samples
        else 0.0,
        max_to_mean_replica_load=round(max_to_mean, 4),
        jains_fairness_index=round(jains, 4),
        replica_turns=tuple(replica_turns),
        hbm_evictions_total=sum(c.evictions_hbm for c in caches),
    )
