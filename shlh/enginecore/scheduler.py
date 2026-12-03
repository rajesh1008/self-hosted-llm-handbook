"""Iteration-level continuous batching, chunked prefill, and request-lifecycle
state-machine discrete-event simulator.

Models three scheduling regimes on a shared roofline GPU step model backed by
PagedKVManager:
  1. `static`          — fixed-batch drain-to-longest scheduling
  2. `continuous`      — Orca / vLLM V0 iteration-level batching (unchunked prefill)
  3. `chunked_prefill` — vLLM V1 unified token-budget scheduler interleaving
                         decode tokens with bounded prefill chunks

Also tracks the complete UML request lifecycle state machine:
    WAITING -> PREFILLING -> DECODING -> PREEMPTED -> FINISHED / ABORTED
and enforces KV block-pool exhaustion with FCFS tail preemption.

All outputs are deterministic Tier T0 simulations.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.enginecore.paged_kv import PagedKVManager


class RequestState(str, Enum):
    """Lifecycle states of a request inside a modern inference engine."""

    WAITING = "WAITING"
    PREFILLING = "PREFILLING"
    DECODING = "DECODING"
    PREEMPTED = "PREEMPTED"
    FINISHED = "FINISHED"
    ABORTED = "ABORTED"


VALID_TRANSITIONS: Dict[RequestState, Tuple[RequestState, ...]] = {
    RequestState.WAITING: (RequestState.PREFILLING, RequestState.ABORTED),
    RequestState.PREFILLING: (
        RequestState.DECODING,
        RequestState.FINISHED,
        RequestState.PREEMPTED,
        RequestState.ABORTED,
    ),
    RequestState.DECODING: (
        RequestState.FINISHED,
        RequestState.PREEMPTED,
        RequestState.ABORTED,
    ),
    RequestState.PREEMPTED: (
        RequestState.WAITING,
        RequestState.PREFILLING,
        RequestState.ABORTED,
    ),
    RequestState.FINISHED: (),
    RequestState.ABORTED: (),
}


@dataclass(frozen=True)
class RequestSpec:
    """Immutable specification of one arriving inference request."""

    request_id: str
    workload_class: str  # e.g. "tax_notice_triage" or "contract_review"
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    abort_at_ms: Optional[float] = None  # optional client cancellation timestamp


@dataclass(frozen=True)
class EngineHardwareProfile:
    """Roofline GPU parameters for the discrete-event iteration simulator."""

    name: str
    active_params: float  # e.g. 30.7e9 for Gemma 4 31B FP8
    weights_bytes: float  # e.g. 30.7e9 bytes at FP8
    num_full_attn_layers: int  # e.g. 10 global layers for Gemma 4 31B
    d_model: int  # e.g. 5120
    kv_bytes_per_token: int  # e.g. 40960 bytes/token BF16 on 10 global layers
    effective_flops: float  # e.g. 990e12 FLOP/s (50% of H100 FP8 peak)
    effective_hbm_bw: float  # e.g. 2500e9 B/s (75% of H100 3.35 TB/s HBM3)
    step_overhead_ms: float = 0.28  # piecewise CUDA graph + V1 async core overhead
    swap_bw_bytes_per_s: float = 24e9  # PCIe Gen4 pinned DMA if swap preemption used
    fixed_sw_kv_bytes_per_seq: int = 0  # optional hybrid sliding-window bytes read per active seq

    @property
    def ridge_tokens(self) -> float:
        """Token batch size where compute time equals weight-streaming HBM time."""
        # 2 * P_active * N / FLOPs = weights_bytes / BW_hbm
        return (self.weights_bytes * self.effective_flops) / (
            2.0 * self.active_params * self.effective_hbm_bw
        )


@dataclass
class _SimRequest:
    """Mutable runtime state of a request inside the engine scheduler."""

    spec: RequestSpec
    state: RequestState = RequestState.WAITING
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    first_token_ms: Optional[float] = None
    last_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    itl_samples_ms: List[float] = field(default_factory=list)
    preemptions: int = 0
    transitions: List[Tuple[float, RequestState, RequestState]] = field(default_factory=list)

    def transition(self, now_ms: float, new_state: RequestState) -> None:
        if new_state == self.state:
            return
        allowed = VALID_TRANSITIONS[self.state]
        if new_state not in allowed:
            raise RuntimeError(
                f"Illegal state transition for {self.spec.request_id}: "
                f"{self.state.value} -> {new_state.value}"
            )
        self.transitions.append((round(now_ms, 3), self.state, new_state))
        self.state = new_state

    @property
    def current_kv_tokens(self) -> int:
        return self.prefilled_tokens + self.generated_tokens


@dataclass(frozen=True)
class SchedulerConfig:
    """Configuration for one discrete-event engine simulation run."""

    policy: str  # "static", "continuous", "chunked_prefill"
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 2048  # used by chunked_prefill
    static_batch_size: int = 8  # used by static
    kv_pool_blocks: int = 60_000
    block_size: int = 16
    preemption_mode: str = "recompute"  # "recompute" or "swap"
    ttft_sla_ms: float = 2000.0
    itl_sla_ms: float = 50.0
    short_workload_class: str = "tax_notice_triage"


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def estimate_iteration_ms(
    hw: EngineHardwareProfile,
    *,
    prefill_chunks: Sequence[Tuple[int, int]],
    decode_kv_lengths: Sequence[int],
) -> Tuple[float, float, float]:
    """Roofline GPU iteration time (ms) for a mixed prefill+decode batch.

    Args:
        prefill_chunks: list of (chunk_tokens, existing_prefix_tokens) for each
            request executing prefill in this iteration.
        decode_kv_lengths: list of current KV lengths for each request executing
            a single decode token in this iteration.

    Returns:
        (total_step_ms, compute_ms, memory_ms)
    """
    n_prefill = sum(c for c, _ in prefill_chunks)
    n_decode = len(decode_kv_lengths)
    n_total = n_prefill + n_decode
    if n_total == 0:
        return 0.0, 0.0, 0.0

    # Linear projection FLOPs: 2 * P_active * n_total
    linear_flops = 2.0 * hw.active_params * n_total

    # Causal attention FLOPs:
    # For a prefill chunk of size c attending over prefix p + causal chunk c:
    # average attended length is (p + c/2), costing 4 * L_full * d_model * c * (p + c/2) FLOPs
    # (check: when p=0, 4 * L_full * d_model * c * (c/2) = 2 * L_full * d_model * c^2, exact!).
    # For each decode token attending over length L: 4 * L_full * d_model * L FLOPs.
    attn_flops = 0.0
    for c, p in prefill_chunks:
        attn_flops += 4.0 * hw.num_full_attn_layers * hw.d_model * c * (p + 0.5 * c)
    for k_len in decode_kv_lengths:
        attn_flops += 4.0 * hw.num_full_attn_layers * hw.d_model * k_len

    compute_ms = 1000.0 * (linear_flops + attn_flops) / hw.effective_flops

    # HBM traffic: read weights once + read KV cache for decode & prefix chunks
    # + write new KV tokens for n_total tokens
    kv_read_tokens = sum(decode_kv_lengths) + sum(p + c for c, p in prefill_chunks)
    kv_bytes = (kv_read_tokens + n_total) * hw.kv_bytes_per_token
    sw_bytes = (len(decode_kv_lengths) + len(prefill_chunks)) * hw.fixed_sw_kv_bytes_per_seq
    memory_ms = 1000.0 * (hw.weights_bytes + kv_bytes + sw_bytes) / hw.effective_hbm_bw

    step_ms = max(compute_ms, memory_ms) + hw.step_overhead_ms
    return step_ms, compute_ms, memory_ms


def simulate_engine(
    requests: Sequence[RequestSpec],
    hw: EngineHardwareProfile,
    cfg: SchedulerConfig,
) -> Dict[str, object]:
    """Run the discrete-event inference engine simulation and return full metrics."""
    if cfg.policy not in {"static", "continuous", "chunked_prefill"}:
        raise ValueError(f"Unknown policy: {cfg.policy}")
    if cfg.preemption_mode not in {"recompute", "swap"}:
        raise ValueError(f"Unknown preemption_mode: {cfg.preemption_mode}")
    if not requests:
        raise ValueError("requests must be non-empty")

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.request_id))
    sim_reqs = [_SimRequest(spec=r) for r in ordered]
    kv = PagedKVManager(num_physical_blocks=cfg.kv_pool_blocks, block_size=cfg.block_size)

    pending_idx = 0
    waiting: List[_SimRequest] = []
    running: List[_SimRequest] = []
    finished: List[_SimRequest] = []
    aborted: List[_SimRequest] = []

    now_ms = ordered[0].arrival_ms
    gpu_busy_ms = 0.0
    total_iterations = 0
    compute_bound_iterations = 0
    batch_size_sum = 0
    total_preemptions = 0
    swapped_pause_ms = 0.0

    def _enqueue_arrivals(up_to_ms: float) -> None:
        nonlocal pending_idx
        while pending_idx < len(sim_reqs) and sim_reqs[pending_idx].spec.arrival_ms <= up_to_ms + 1e-9:
            waiting.append(sim_reqs[pending_idx])
            pending_idx += 1

    def _process_aborts(current_ms: float) -> None:
        # Check waiting queue
        still_waiting: List[_SimRequest] = []
        for r in waiting:
            if r.spec.abort_at_ms is not None and current_ms >= r.spec.abort_at_ms:
                r.transition(current_ms, RequestState.ABORTED)
                r.finish_ms = current_ms
                if r.spec.request_id in kv.sequences:
                    kv.free_sequence(r.spec.request_id)
                aborted.append(r)
            else:
                still_waiting.append(r)
        waiting[:] = still_waiting

        # Check running queue
        still_running: List[_SimRequest] = []
        for r in running:
            if r.spec.abort_at_ms is not None and current_ms >= r.spec.abort_at_ms:
                r.transition(current_ms, RequestState.ABORTED)
                r.finish_ms = current_ms
                if r.spec.request_id in kv.sequences:
                    kv.free_sequence(r.spec.request_id)
                aborted.append(r)
            else:
                still_running.append(r)
        running[:] = still_running

    def _preempt_victim(current_ms: float) -> float:
        """Evict the most-recently admitted running request (vLLM FCFS LIFO eviction)."""
        nonlocal total_preemptions
        victim = running.pop()
        victim_kv_tokens = victim.current_kv_tokens
        victim.preemptions += 1
        total_preemptions += 1
        victim.transition(current_ms, RequestState.PREEMPTED)
        if victim.spec.request_id in kv.sequences:
            kv.free_sequence(victim.spec.request_id)

        extra_pause_ms = 0.0
        if cfg.preemption_mode == "recompute":
            # Discard KV; must re-prefill prompt + already-generated tokens upon resumption
            victim.prefilled_tokens = 0
            # Keep generated_tokens counted into effective prompt on re-prefill by resetting
            # prefilled_tokens to 0; we preserve generated_tokens as already emitted output
            # so effective prompt to recompute is prompt_tokens + generated_tokens.
            # (Handled cleanly via effective_prompt_needed helper below.)
        else:
            # Swap mode: round-trip PCIe cost paid across evict + reload
            kv_bytes = victim_kv_tokens * hw.kv_bytes_per_token
            extra_pause_ms = 1000.0 * (2.0 * kv_bytes / hw.swap_bw_bytes_per_s)
        victim.transition(current_ms, RequestState.WAITING)
        # Re-insert at front of waiting queue so it resumes as soon as space frees
        waiting.insert(0, victim)
        return extra_pause_ms

    def _effective_prompt_target(r: _SimRequest) -> int:
        # If preempted in recompute mode after emitting g tokens, engine must
        # recompute prompt + g tokens before emitting token g+1.
        return r.spec.prompt_tokens + r.generated_tokens

    _enqueue_arrivals(now_ms)

    max_safety_steps = 500_000
    while (waiting or running or pending_idx < len(sim_reqs)) and total_iterations < max_safety_steps:
        _enqueue_arrivals(now_ms)
        _process_aborts(now_ms)

        if not waiting and not running:
            if pending_idx < len(sim_reqs):
                now_ms = sim_reqs[pending_idx].spec.arrival_ms
                _enqueue_arrivals(now_ms)
                continue
            break

        # ---- STATIC BATCHING REGIME ----
        if cfg.policy == "static":
            if not running:
                # Form a new static batch up to static_batch_size (drains waiting immediately
                # if no more arrivals? In static batching without artificial holdout timeout,
                # take up to static_batch_size currently waiting requests; if batch runs,
                # no new request can join until ALL requests in the batch finish).
                batch_limit = min(cfg.static_batch_size, cfg.max_num_seqs)
                while waiting and len(running) < batch_limit:
                    cand = waiting[0]
                    total_need = cand.spec.prompt_tokens + cand.spec.output_tokens
                    if kv.can_allocate(total_need):
                        waiting.pop(0)
                        kv.allocate_sequence(cand.spec.request_id, cand.spec.prompt_tokens)
                        cand.transition(now_ms, RequestState.PREFILLING)
                        running.append(cand)
                    else:
                        break
                if not running and waiting:
                    # Single request exceeds pool? Allocate what's needed or raise
                    raise RuntimeError(
                        f"KV pool ({cfg.kv_pool_blocks} blocks) too small for single static request"
                    )

            # In static batching, first step prefills the entire batch together;
            # subsequent steps decode until max(output_tokens) completes, padding
            # shorter sequences in the batch (GPU still runs batch_size rows until drain!).
            prefilling = [r for r in running if r.state == RequestState.PREFILLING]
            if prefilling:
                chunks = [(r.spec.prompt_tokens, 0) for r in prefilling]
                step_ms, comp_ms, mem_ms = estimate_iteration_ms(
                    hw, prefill_chunks=chunks, decode_kv_lengths=[]
                )
                now_ms += step_ms
                gpu_busy_ms += step_ms
                total_iterations += 1
                batch_size_sum += len(prefilling)
                if comp_ms >= mem_ms:
                    compute_bound_iterations += 1
                for r in prefilling:
                    r.prefilled_tokens = r.spec.prompt_tokens
                    r.generated_tokens = 1
                    r.first_token_ms = now_ms
                    r.last_token_ms = now_ms
                    if r.generated_tokens >= r.spec.output_tokens:
                        r.transition(now_ms, RequestState.FINISHED)
                        r.finish_ms = now_ms
                    else:
                        r.transition(now_ms, RequestState.DECODING)
            else:
                # Static decode step: ALL slots in the static batch stay occupied
                # (padded) until the longest request finishes!
                decode_lens = [r.current_kv_tokens for r in running]
                step_ms, comp_ms, mem_ms = estimate_iteration_ms(
                    hw, prefill_chunks=[], decode_kv_lengths=decode_lens
                )
                now_ms += step_ms
                gpu_busy_ms += step_ms
                total_iterations += 1
                active_decoding = [r for r in running if r.state == RequestState.DECODING]
                batch_size_sum += len(active_decoding)
                if comp_ms >= mem_ms:
                    compute_bound_iterations += 1

                for r in active_decoding:
                    kv.append_tokens(r.spec.request_id, 1)
                    r.generated_tokens += 1
                    assert r.last_token_ms is not None
                    r.itl_samples_ms.append(now_ms - r.last_token_ms)
                    r.last_token_ms = now_ms
                    if r.generated_tokens >= r.spec.output_tokens:
                        r.transition(now_ms, RequestState.FINISHED)
                        r.finish_ms = now_ms

            # Only release the batch once EVERY request in `running` is FINISHED
            if running and all(r.state == RequestState.FINISHED for r in running):
                for r in running:
                    kv.free_sequence(r.spec.request_id)
                    finished.append(r)
                running.clear()
            continue

        # ---- CONTINUOUS (UNCHUNKED PREFILL) REGIME ----
        if cfg.policy == "continuous":
            # Admit waiting requests if slots & KV blocks allow; in vLLM V0
            # prefill-prioritised scheduling, newly admitted prefills execute
            # monolithically in a prefill step, pausing decode requests!
            newly_prefilled: List[_SimRequest] = []
            while waiting and len(running) < cfg.max_num_seqs:
                cand = waiting[0]
                target = _effective_prompt_target(cand)
                if kv.can_allocate(target):
                    waiting.pop(0)
                    kv.allocate_sequence(cand.spec.request_id, target)
                    cand.transition(now_ms, RequestState.PREFILLING)
                    running.append(cand)
                    newly_prefilled.append(cand)
                else:
                    break

            if newly_prefilled:
                chunks = [(_effective_prompt_target(r), 0) for r in newly_prefilled]
                step_ms, comp_ms, mem_ms = estimate_iteration_ms(
                    hw, prefill_chunks=chunks, decode_kv_lengths=[]
                )
                now_ms += step_ms
                gpu_busy_ms += step_ms
                total_iterations += 1
                batch_size_sum += len(newly_prefilled)
                if comp_ms >= mem_ms:
                    compute_bound_iterations += 1

                completed_now: List[_SimRequest] = []
                for r in newly_prefilled:
                    r.prefilled_tokens = _effective_prompt_target(r)
                    r.generated_tokens += 1
                    if r.first_token_ms is None:
                        r.first_token_ms = now_ms
                    else:
                        assert r.last_token_ms is not None
                        r.itl_samples_ms.append(now_ms - r.last_token_ms)
                    r.last_token_ms = now_ms
                    if r.generated_tokens >= r.spec.output_tokens:
                        r.transition(now_ms, RequestState.FINISHED)
                        r.finish_ms = now_ms
                        completed_now.append(r)
                    else:
                        r.transition(now_ms, RequestState.DECODING)

                for r in completed_now:
                    kv.free_sequence(r.spec.request_id)
                    running.remove(r)
                    finished.append(r)
                continue

            # Otherwise execute one decode iteration across all running DECODING requests
            decoding = [r for r in running if r.state == RequestState.DECODING]
            # Check KV blocks for +1 token per decoding request; preempt tail if exhausted
            while decoding:
                blocks_needed = 0
                for r in decoding:
                    seq = kv.sequences[r.spec.request_id]
                    if seq.num_tokens % cfg.block_size == 0:
                        blocks_needed += 1
                if blocks_needed <= kv.num_free_blocks:
                    break
                if len(running) <= 1:
                    raise RuntimeError("KV pool exhausted with only 1 running request")
                pause_ms = _preempt_victim(now_ms)
                swapped_pause_ms += pause_ms
                now_ms += pause_ms
                decoding = [r for r in running if r.state == RequestState.DECODING]

            if not decoding:
                continue

            decode_lens = [r.current_kv_tokens for r in decoding]
            step_ms, comp_ms, mem_ms = estimate_iteration_ms(
                hw, prefill_chunks=[], decode_kv_lengths=decode_lens
            )
            now_ms += step_ms
            gpu_busy_ms += step_ms
            total_iterations += 1
            batch_size_sum += len(decoding)
            if comp_ms >= mem_ms:
                compute_bound_iterations += 1

            completed_now = []
            for r in decoding:
                kv.append_tokens(r.spec.request_id, 1)
                r.generated_tokens += 1
                assert r.last_token_ms is not None
                r.itl_samples_ms.append(now_ms - r.last_token_ms)
                r.last_token_ms = now_ms
                if r.generated_tokens >= r.spec.output_tokens:
                    r.transition(now_ms, RequestState.FINISHED)
                    r.finish_ms = now_ms
                    completed_now.append(r)

            for r in completed_now:
                kv.free_sequence(r.spec.request_id)
                running.remove(r)
                finished.append(r)
            continue

        # ---- CHUNKED PREFILL (vLLM V1 UNIFIED TOKEN-BUDGET) REGIME ----
        budget = cfg.max_num_batched_tokens
        # Step 1: Schedule active DECODING requests first (1 token each) so ITL stays bounded
        decoding_batch: List[_SimRequest] = []
        prefill_batch: List[Tuple[_SimRequest, int, int]] = []  # (req, chunk_tokens, prefix_len)

        active_decoders = [r for r in running if r.state == RequestState.DECODING]
        # Ensure KV blocks exist for active decoders (preempt tail if exhausted)
        while active_decoders:
            blocks_needed = sum(
                1
                for r in active_decoders
                if kv.sequences[r.spec.request_id].num_tokens % cfg.block_size == 0
            )
            if blocks_needed <= kv.num_free_blocks:
                break
            if len(running) <= 1:
                raise RuntimeError("KV pool exhausted with only 1 running request")
            pause_ms = _preempt_victim(now_ms)
            swapped_pause_ms += pause_ms
            now_ms += pause_ms
            active_decoders = [r for r in running if r.state == RequestState.DECODING]

        for r in active_decoders:
            if budget <= 0:
                break
            decoding_batch.append(r)
            budget -= 1

        # Step 2: Continue any already-admitted PREFILLING request with remaining token budget
        active_prefillers = [r for r in running if r.state == RequestState.PREFILLING]
        for r in active_prefillers:
            if budget <= 0:
                break
            target = _effective_prompt_target(r)
            rem = target - r.prefilled_tokens
            chunk = min(rem, budget)
            if chunk <= 0:
                continue
            # Check KV append capacity
            while not kv.can_append(r.spec.request_id, chunk):
                # Try shrinking chunk to fit available blocks, else preempt
                avail_tokens = kv.num_free_blocks * cfg.block_size
                if avail_tokens >= cfg.block_size:
                    chunk = min(chunk, avail_tokens)
                    if kv.can_append(r.spec.request_id, chunk):
                        break
                if len(running) > 1:
                    pause_ms = _preempt_victim(now_ms)
                    swapped_pause_ms += pause_ms
                    now_ms += pause_ms
                    # Refresh decoding_batch in case a decoder was preempted
                    decoding_batch = [d for d in decoding_batch if d in running]
                else:
                    raise RuntimeError("KV pool too small for single chunked prefill request")
            prefill_batch.append((r, chunk, r.prefilled_tokens))
            budget -= chunk

        # Step 3: Admit new WAITING requests into any remaining token budget
        while budget > 0 and waiting and len(running) < cfg.max_num_seqs:
            cand = waiting[0]
            target = _effective_prompt_target(cand)
            chunk = min(target, budget)
            if kv.can_allocate(chunk):
                waiting.pop(0)
                kv.allocate_sequence(cand.spec.request_id, chunk)
                cand.transition(now_ms, RequestState.PREFILLING)
                running.append(cand)
                prefill_batch.append((cand, chunk, 0))
                budget -= chunk
            else:
                break

        # Allocate KV appends for prefill continuations and decoders before stepping clock
        for r, chunk, prefix in prefill_batch:
            if prefix > 0:
                kv.append_tokens(r.spec.request_id, chunk)
        for r in decoding_batch:
            kv.append_tokens(r.spec.request_id, 1)

        step_ms, comp_ms, mem_ms = estimate_iteration_ms(
            hw,
            prefill_chunks=[(c, p) for _, c, p in prefill_batch],
            decode_kv_lengths=[r.current_kv_tokens for r in decoding_batch],
        )
        now_ms += step_ms
        gpu_busy_ms += step_ms
        total_iterations += 1
        batch_size_sum += len(decoding_batch) + len(prefill_batch)
        if comp_ms >= mem_ms:
            compute_bound_iterations += 1

        completed_now = []
        # Advance decoders
        for r in decoding_batch:
            r.generated_tokens += 1
            assert r.last_token_ms is not None
            r.itl_samples_ms.append(now_ms - r.last_token_ms)
            r.last_token_ms = now_ms
            if r.generated_tokens >= r.spec.output_tokens:
                r.transition(now_ms, RequestState.FINISHED)
                r.finish_ms = now_ms
                completed_now.append(r)

        # Advance prefillers
        for r, chunk, _ in prefill_batch:
            r.prefilled_tokens += chunk
            target = _effective_prompt_target(r)
            if r.prefilled_tokens >= target:
                r.generated_tokens += 1
                if r.first_token_ms is None:
                    r.first_token_ms = now_ms
                else:
                    assert r.last_token_ms is not None
                    r.itl_samples_ms.append(now_ms - r.last_token_ms)
                r.last_token_ms = now_ms
                if r.generated_tokens >= r.spec.output_tokens:
                    r.transition(now_ms, RequestState.FINISHED)
                    r.finish_ms = now_ms
                    completed_now.append(r)
                else:
                    r.transition(now_ms, RequestState.DECODING)

        for r in completed_now:
            kv.free_sequence(r.spec.request_id)
            if r in running:
                running.remove(r)
            finished.append(r)

    # Verify zero KV leaks at end of simulation
    assert kv.num_used_blocks == 0, f"KV block leak detected: {kv.num_used_blocks} blocks still held"

    # Aggregate metrics
    start_ms = ordered[0].arrival_ms
    makespan_s = max((now_ms - start_ms) / 1000.0, 1e-6)

    all_ttft = [
        (r.first_token_ms - r.spec.arrival_ms)
        for r in finished
        if r.first_token_ms is not None
    ]
    short_ttft = [
        (r.first_token_ms - r.spec.arrival_ms)
        for r in finished
        if r.first_token_ms is not None and r.spec.workload_class == cfg.short_workload_class
    ]
    long_ttft = [
        (r.first_token_ms - r.spec.arrival_ms)
        for r in finished
        if r.first_token_ms is not None and r.spec.workload_class != cfg.short_workload_class
    ]
    all_itl = [x for r in finished for x in r.itl_samples_ms]
    short_itl = [
        x
        for r in finished
        if r.spec.workload_class == cfg.short_workload_class
        for x in r.itl_samples_ms
    ]

    # Goodput: fraction of finished short-class requests meeting BOTH TTFT SLA and p99 ITL SLA
    # (and overall goodput across all requests meeting ITL SLA and reasonable TTFT)
    short_reqs = [r for r in finished if r.spec.workload_class == cfg.short_workload_class]
    short_sla_pass = 0
    for r in short_reqs:
        req_ttft = (r.first_token_ms - r.spec.arrival_ms) if r.first_token_ms is not None else 1e9
        req_itl_p99 = _percentile(r.itl_samples_ms, 0.99) if r.itl_samples_ms else 0.0
        if req_ttft <= cfg.ttft_sla_ms and req_itl_p99 <= cfg.itl_sla_ms:
            short_sla_pass += 1

    total_output_tokens = sum(r.generated_tokens for r in finished)
    total_prompt_tokens = sum(r.spec.prompt_tokens for r in finished)

    # Collect sample state-transition audit log for first 3 requests + any preempted/aborted
    lifecycle_audit: List[Dict[str, object]] = []
    for r in sim_reqs:
        if r.preemptions > 0 or r.state == RequestState.ABORTED or len(lifecycle_audit) < 3:
            lifecycle_audit.append(
                {
                    "request_id": r.spec.request_id,
                    "workload_class": r.spec.workload_class,
                    "final_state": r.state.value,
                    "preemptions": r.preemptions,
                    "transitions": [
                        {"t_ms": t, "from": a.value, "to": b.value}
                        for t, a, b in r.transitions
                    ],
                }
            )

    return {
        "policy": cfg.policy,
        "max_num_batched_tokens": cfg.max_num_batched_tokens if cfg.policy == "chunked_prefill" else None,
        "static_batch_size": cfg.static_batch_size if cfg.policy == "static" else None,
        "requests_total": len(sim_reqs),
        "requests_finished": len(finished),
        "requests_aborted": len(aborted),
        "makespan_s": round(makespan_s, 3),
        "total_iterations": total_iterations,
        "compute_bound_pct": round(
            100.0 * compute_bound_iterations / max(total_iterations, 1), 2
        ),
        "mean_active_batch": round(batch_size_sum / max(total_iterations, 1), 2),
        "gpu_busy_pct": round(100.0 * (gpu_busy_ms / 1000.0) / makespan_s, 2),
        "peak_kv_blocks_used": kv.peak_allocated_blocks,
        "kv_pool_blocks": cfg.kv_pool_blocks,
        "preemption_count": total_preemptions,
        "swap_pause_ms": round(swapped_pause_ms, 2),
        "output_tok_per_s": round(total_output_tokens / makespan_s, 2),
        "total_tok_per_s": round((total_prompt_tokens + total_output_tokens) / makespan_s, 2),
        "all_ttft_p50_ms": round(_percentile(all_ttft, 0.50), 2),
        "all_ttft_p95_ms": round(_percentile(all_ttft, 0.95), 2),
        "short_ttft_p50_ms": round(_percentile(short_ttft, 0.50), 2),
        "short_ttft_p95_ms": round(_percentile(short_ttft, 0.95), 2),
        "long_ttft_p50_ms": round(_percentile(long_ttft, 0.50), 2),
        "long_ttft_p95_ms": round(_percentile(long_ttft, 0.95), 2),
        "all_itl_p50_ms": round(_percentile(all_itl, 0.50), 2),
        "all_itl_p95_ms": round(_percentile(all_itl, 0.95), 2),
        "all_itl_p99_ms": round(_percentile(all_itl, 0.99), 2),
        "all_itl_max_ms": round(max(all_itl) if all_itl else 0.0, 2),
        "short_itl_p50_ms": round(_percentile(short_itl, 0.50), 2),
        "short_itl_p95_ms": round(_percentile(short_itl, 0.95), 2),
        "short_itl_p99_ms": round(_percentile(short_itl, 0.99), 2),
        "short_itl_max_ms": round(max(short_itl) if short_itl else 0.0, 2),
        "short_goodput_pct": round(
            100.0 * short_sla_pass / max(len(short_reqs), 1), 2
        ),
        "lifecycle_audit_sample": lifecycle_audit[:6],
    }


def build_saffron_mixed_workload(
    *,
    num_triage: int = 36,
    num_contracts: int = 3,
    triage_interarrival_ms: float = 350.0,
    seed: int = 20261203,
) -> List[RequestSpec]:
    """Build Saffron Ledger's synthetic mixed workload (tax_notice_triage + contract_review).

    Short `tax_notice_triage` requests (around 1,100 input tokens, 90-180 output tokens
    matching Saffron's low-effort triage profile) arrive steadily while three 38,000-token
    `contract_review` prompts land mid-stream at t = 2.0 s, 6.0 s, and 10.0 s.
    """
    rng = random.Random(seed)
    reqs: List[RequestSpec] = []
    t = 0.0
    for i in range(num_triage):
        prompt = max(600, int(rng.gauss(1100, 140)))
        out = max(48, int(rng.gauss(120, 28)))
        reqs.append(
            RequestSpec(
                request_id=f"triage-{i:03d}",
                workload_class="tax_notice_triage",
                arrival_ms=round(t, 2),
                prompt_tokens=prompt,
                output_tokens=out,
            )
        )
        t += triage_interarrival_ms

    contract_times = [2000.0, 6000.0, 10000.0][:num_contracts]
    for j, ct in enumerate(contract_times):
        reqs.append(
            RequestSpec(
                request_id=f"contract-{j:02d}",
                workload_class="contract_review",
                arrival_ms=ct,
                prompt_tokens=38_000,
                output_tokens=180,  # bounded output slice for 20-second trace window
            )
        )
    return sorted(reqs, key=lambda r: (r.arrival_ms, r.request_id))
