"""Single-node LLM inference discrete-event simulator with open-loop and closed-loop load generation.

Models continuous batching with chunked prefill, KV-cache capacity limits, prefix-cache
hit separation, server pause / GC stall injection (for quantifying coordinated omission),
and dynamic GPU power / Joule-per-token instrumentation.

All hardware performance numbers produced by this module are analytical/simulated
planning models (SIMULATED Tier T0) and must be labelled accordingly in reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class NodeHardwareProfile:
    """Physical and serving-engine configuration for a single inference node.

    Units are explicit:
    - weight_gb: decimal gigabytes (1 GB = 10^9 bytes)
    - kv_bytes_per_token: bytes per token across all layers (e.g. 40,960 B/tok for Gemma-4-31B global layers)
    - kv_budget_gb: decimal gigabytes reserved for KV cache
    - effective_bandwidth_gb_s: sustained HBM/unified-memory bandwidth in decimal GB/s
    - effective_tflops: sustained dense compute throughput in TFLOP/s (10^12 FLOP/s)
    - active_params_b: active parameters per forward pass in billions (10^9)
    - kernel_overhead_ms: fixed per-iteration launch + scheduler overhead in milliseconds
    - idle_power_w, tdp_power_w, power_cap_w: GPU electrical power in Watts
    - host_overhead_w: amortised host CPU/DRAM/fan overhead in Watts (optional)
    """

    name: str
    gpu_sku: str
    gpu_count: int
    weight_gb: float
    kv_bytes_per_token: float
    kv_budget_gb: float
    effective_bandwidth_gb_s: float
    effective_tflops: float
    active_params_b: float
    kernel_overhead_ms: float = 0.35
    max_num_seqs: int = 96
    max_num_batched_tokens: int = 512
    attn_quad_coeff_ms_per_mtok2: float = 0.012
    idle_power_w: float = 95.0
    tdp_power_w: float = 700.0
    power_cap_w: float = 700.0
    host_overhead_w: float = 120.0
    power_exponent: float = 0.85

    @property
    def max_kv_tokens(self) -> int:
        """Maximum concurrent KV tokens fitting inside the KV cache budget."""
        return max(1, int((self.kv_budget_gb * 1e9) // self.kv_bytes_per_token))

    @property
    def effective_power_ceiling_w(self) -> float:
        """Effective GPU peak power limited by the configured power cap."""
        return min(self.tdp_power_w, self.power_cap_w)

    @property
    def power_cap_compute_scale(self) -> float:
        """Approximate compute throughput derating when power-capped below TDP.

        A modest sub-linear frequency derating (power scales roughly as f^2.3 in
        modern GPUs, so throughput scales as (P_cap / P_tdp)^0.42 when capped).
        """
        if self.power_cap_w >= self.tdp_power_w:
            return 1.0
        ratio = max(0.35, self.power_cap_w / self.tdp_power_w)
        return ratio ** 0.42

    def step_duration_ms(
        self,
        prefill_tokens: int,
        decode_tokens: int,
        active_kv_tokens: int,
        prefill_context_avg: float = 650.0,
    ) -> Tuple[float, float]:
        """Compute continuous-batching iteration time (ms) and GPU utilisation [0, 1].

        Uses a smooth roofline model combining HBM weight + KV reads with tensor-core
        FLOPs and quadratic prefill attention overhead.
        """
        total_tokens = prefill_tokens + decode_tokens
        if total_tokens <= 0:
            return self.kernel_overhead_ms, 0.0

        # Memory traffic in decimal GB
        kv_read_gb = (active_kv_tokens * self.kv_bytes_per_token) / 1e9
        act_gb = (total_tokens * 65_536) / 1e9  # ~64 KB activation read/write per token
        mem_gb = self.weight_gb + kv_read_gb + act_gb
        t_mem_ms = (mem_gb / self.effective_bandwidth_gb_s) * 1000.0

        # Compute time in ms (2 * P_active FLOPs per token + quadratic prefill attention)
        eff_tflops = self.effective_tflops * self.power_cap_compute_scale
        linear_flops = 2.0 * (self.active_params_b * 1e9) * total_tokens
        t_comp_linear_ms = (linear_flops / (eff_tflops * 1e12)) * 1000.0
        t_attn_ms = (
            self.attn_quad_coeff_ms_per_mtok2
            * (prefill_tokens * prefill_context_avg)
            / 1e6
        )
        t_comp_ms = t_comp_linear_ms + t_attn_ms

        # Smooth roofline blend (strictly >= max(t_mem, t_comp))
        t_compute_or_mem = math.sqrt(t_mem_ms * t_mem_ms + t_comp_ms * t_comp_ms)
        # Note: sqrt(a^2 + b^2) slightly overstates when a≈b; blend 0.65*max + 0.35*L2
        t_roof = 0.65 * max(t_mem_ms, t_comp_ms) + 0.35 * t_compute_or_mem
        dt_ms = self.kernel_overhead_ms + t_roof

        # Instantaneous GPU utilisation proxy for dynamic power modelling
        comp_util = min(1.0, t_comp_ms / max(dt_ms, 1e-6))
        mem_util = min(1.0, t_mem_ms / max(dt_ms, 1e-6))
        util = min(1.0, 0.60 * comp_util + 0.40 * mem_util)
        return dt_ms, util

    def instantaneous_power_w(self, util: float, include_host: bool = False) -> float:
        """Estimate GPU electrical power draw (W) at utilisation u in [0, 1]."""
        u = max(0.0, min(1.0, util))
        p_dyn = (self.effective_power_ceiling_w - self.idle_power_w) * (u ** self.power_exponent)
        gpu_p = (self.idle_power_w + p_dyn) * self.gpu_count
        return gpu_p + (self.host_overhead_w if include_host else 0.0)


def saffron_h100_profile(
    power_cap_w: float = 700.0,
    max_num_seqs: int = 76,
    max_num_batched_tokens: int = 320,
) -> NodeHardwareProfile:
    """Saffron Ledger's synthetic first single-GPU H100 SXM 80 GB vLLM node (FP8 31B-class)."""
    return NodeHardwareProfile(
        name="Saffron-H100-SXM-FP8-31B",
        gpu_sku="NVIDIA H100 SXM5 80GB HBM3",
        gpu_count=1,
        weight_gb=31.0,
        kv_bytes_per_token=40_960.0,  # Chapter 8 Gemma-4-31B global layers
        kv_budget_gb=41.3,
        effective_bandwidth_gb_s=2412.0,  # 72% of 3,350 GB/s
        effective_tflops=989.5,           # 50% of 1,979 TFLOP/s FP8
        active_params_b=31.0,
        kernel_overhead_ms=0.35,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        attn_quad_coeff_ms_per_mtok2=0.015,
        idle_power_w=95.0,
        tdp_power_w=700.0,
        power_cap_w=power_cap_w,
        host_overhead_w=120.0,
    )


def nilgiri_deskside_profile(power_cap_w: float = 160.0) -> NodeHardwareProfile:
    """Nilgiri Labs' synthetic 128 GB unified-memory desk-side workstation (4-bit 26B-A4B MoE)."""
    return NodeHardwareProfile(
        name="Nilgiri-128GB-Unified-Q4-26B-A4B",
        gpu_sku="Desk-side 128GB Unified Memory SoC",
        gpu_count=1,
        weight_gb=14.5,
        kv_bytes_per_token=32_768.0,
        kv_budget_gb=64.0,
        effective_bandwidth_gb_s=409.5,   # 75% of 546 GB/s
        effective_tflops=29.25,           # 45% of 65 TFLOP/s
        active_params_b=4.0,              # Gemma-4-26B-A4B active parameters
        kernel_overhead_ms=0.60,
        max_num_seqs=16,
        max_num_batched_tokens=128,
        attn_quad_coeff_ms_per_mtok2=0.14,
        idle_power_w=24.0,
        tdp_power_w=160.0,
        power_cap_w=power_cap_w,
        host_overhead_w=20.0,
    )


@dataclass(frozen=True)
class WorkloadDistribution:
    """Joint prompt/output length distribution and prefix-cache model."""

    name: str
    mode: Literal["lognormal_joint", "fixed"] = "lognormal_joint"
    prompt_median: float = 640.0
    prompt_sigma: float = 0.55
    output_median: float = 128.0
    output_sigma: float = 0.48
    prompt_output_corr: float = 0.35
    prompt_min: int = 64
    prompt_max: int = 4096
    output_min: int = 16
    output_max: int = 1024
    prefix_cache_hit_ratio: float = 0.45
    fixed_prompt_tokens: int = 100
    fixed_output_tokens: int = 100

    def sample(self, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return arrays of (prompt_tokens, uncached_prompt_tokens, output_tokens)."""
        if self.mode == "fixed":
            prompts = np.full(n, self.fixed_prompt_tokens, dtype=np.int64)
            outputs = np.full(n, self.fixed_output_tokens, dtype=np.int64)
        else:
            # Correlated bivariate normal -> correlated log-normal joint distribution
            cov = np.array(
                [
                    [self.prompt_sigma ** 2, self.prompt_output_corr * self.prompt_sigma * self.output_sigma],
                    [self.prompt_output_corr * self.prompt_sigma * self.output_sigma, self.output_sigma ** 2],
                ]
            )
            z = rng.multivariate_normal([0.0, 0.0], cov, size=n)
            prompts = np.rint(self.prompt_median * np.exp(z[:, 0])).astype(np.int64)
            outputs = np.rint(self.output_median * np.exp(z[:, 1])).astype(np.int64)
            prompts = np.clip(prompts, self.prompt_min, self.prompt_max)
            outputs = np.clip(outputs, self.output_min, self.output_max)

        hit = max(0.0, min(0.98, self.prefix_cache_hit_ratio))
        # Per-request hit variation around mean hit ratio (Beta-like bounded spread)
        if hit <= 0.0:
            uncached = prompts.copy()
        elif self.mode == "fixed":
            uncached = np.maximum(1, np.rint(prompts * (1.0 - hit)).astype(np.int64))
        else:
            noise = rng.uniform(-0.08, 0.08, size=n)
            eff_hit = np.clip(hit + noise, 0.0, 0.98)
            uncached = np.maximum(16, np.rint(prompts * (1.0 - eff_hit)).astype(np.int64))
        return prompts, uncached, outputs


def saffron_interactive_workload(prefix_cache_hit_ratio: float = 0.45) -> WorkloadDistribution:
    """Realistic Saffron Ledger interactive mixture (triage + extraction + portal queries)."""
    return WorkloadDistribution(
        name="saffron_interactive_mix",
        mode="lognormal_joint",
        prompt_median=585.0,
        prompt_sigma=0.42,
        output_median=115.0,
        output_sigma=0.38,
        prompt_output_corr=0.30,
        prompt_min=96,
        prompt_max=2560,
        output_min=24,
        output_max=512,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
    )


def synthetic_100_100_workload(prefix_cache_hit_ratio: float = 0.0) -> WorkloadDistribution:
    """Naive fixed 100-input / 100-output synthetic benchmark distribution."""
    return WorkloadDistribution(
        name="synthetic_fixed_100_100",
        mode="fixed",
        fixed_prompt_tokens=100,
        fixed_output_tokens=100,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
    )


@dataclass(frozen=True)
class SLOSpec:
    """Service-Level Objective gates defining SLO-qualified Goodput."""

    ttft_p95_ms: float = 500.0
    itl_p95_ms: float = 25.0
    max_error_rate: float = 0.005
    request_timeout_ms: float = 15_000.0
    per_req_ttft_limit_ms: float = 500.0
    per_req_itl_limit_ms: float = 25.0


@dataclass(frozen=True)
class PauseEvent:
    """Deterministic server pause / GC / KV-preemption stall event in seconds."""

    start_s: float
    duration_s: float


@dataclass
class RequestTrace:
    """Per-request timing, token, and SLO telemetry."""

    req_id: int
    scheduled_s: float
    dispatched_s: float
    first_token_s: float
    completed_s: float
    prompt_tokens: int
    uncached_prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    e2e_ms: float
    timed_out: bool
    is_warmup: bool = False
    is_cold_start_penalty: bool = False

    def meets_slo(self, slo: SLOSpec) -> bool:
        if self.timed_out:
            return False
        return self.ttft_ms <= slo.per_req_ttft_limit_ms and self.p95_itl_ms <= slo.per_req_itl_limit_ms


@dataclass
class SimulationRun:
    """Complete output of a single open-loop or closed-loop load test."""

    mode: Literal["open_loop_poisson", "open_loop_trace", "closed_loop"]
    offered_rate_rps: Optional[float]
    concurrency: Optional[int]
    profile_name: str
    workload_name: str
    prefix_cache_hit_ratio: float
    seed: int
    traces: List[RequestTrace]
    total_energy_j: float
    total_energy_with_host_j: float
    duration_s: float
    mean_power_w: float
    mean_active_seqs: float
    peak_active_seqs: int
    peak_kv_tokens: int
    warmup_excluded: int = 0
    step_count: int = 0

    def steady_traces(
        self,
        exclude_first: Optional[int] = None,
        exclude_last: int = 0,
    ) -> List[RequestTrace]:
        cut = self.warmup_excluded if exclude_first is None else exclude_first
        end = len(self.traces) - exclude_last if exclude_last > 0 else len(self.traces)
        return self.traces[cut:end] if cut < end else []

    def summary_metrics(
        self,
        slo: SLOSpec,
        exclude_first: Optional[int] = None,
        exclude_last: int = 0,
    ) -> Dict[str, float]:
        """Compute aggregate latency, throughput, goodput, and energy metrics."""
        trs = self.steady_traces(exclude_first, exclude_last=exclude_last)
        if not trs:
            raise ValueError("No steady-state traces available after warm-up exclusion.")

        ttfts = np.array([t.ttft_ms for t in trs], dtype=np.float64)
        itls = np.array([t.mean_itl_ms for t in trs], dtype=np.float64)
        req_p95_itls = np.array([t.p95_itl_ms for t in trs], dtype=np.float64)
        e2es = np.array([t.e2e_ms for t in trs], dtype=np.float64)
        errors = sum(1 for t in trs if t.timed_out)
        good_reqs = sum(1 for t in trs if t.meets_slo(slo))

        # Steady-state window [t_win_start, t_win_end] to avoid numerator/denominator mismatch
        # when requests finish out of arrival order (long outputs vs short outputs).
        t_win_start = trs[0].completed_s
        if exclude_last > 0 and len(self.traces) > (exclude_first or self.warmup_excluded) + exclude_last:
            t_win_end = trs[-1].scheduled_s
            if t_win_end <= t_win_start:
                t_win_end = max(t.completed_s for t in trs)
            win_completed = [
                t for t in self.traces if t_win_start <= t.completed_s <= t_win_end
            ]
        else:
            t_win_end = max(t.completed_s for t in trs)
            win_completed = trs

        window_s = max(t_win_end - t_win_start, 1e-6)
        n_win = max(len(win_completed), 1)

        total_out = sum(t.output_tokens for t in win_completed if not t.timed_out)
        total_in = sum(t.prompt_tokens for t in win_completed if not t.timed_out)
        good_out = sum(t.output_tokens for t in win_completed if t.meets_slo(slo))

        achieved_rps = n_win / window_s
        raw_out_tok_s = total_out / window_s
        raw_total_tok_s = (total_in + total_out) / window_s
        good_out_tok_s = good_out / window_s
        goodput_fraction = good_reqs / len(trs)
        error_rate = errors / len(trs)

        # Energy scaled proportionally to steady-state window fraction
        frac = min(1.0, window_s / max(self.duration_s, 1e-6))
        steady_energy_j = self.total_energy_j * frac
        steady_energy_host_j = self.total_energy_with_host_j * frac
        j_per_out_tok = steady_energy_j / max(total_out, 1)
        j_per_total_tok = steady_energy_j / max(total_in + total_out, 1)
        j_per_good_out_tok = steady_energy_j / max(good_out, 1) if good_out > 0 else float("inf")

        p50_ttft = float(np.percentile(ttfts, 50))
        p95_ttft = float(np.percentile(ttfts, 95))
        p99_ttft = float(np.percentile(ttfts, 99))
        p50_itl = float(np.percentile(itls, 50))
        p95_itl = float(np.percentile(req_p95_itls, 95))
        p99_itl = float(np.percentile(req_p95_itls, 99))
        p50_e2e = float(np.percentile(e2es, 50))
        p95_e2e = float(np.percentile(e2es, 95))

        slo_pass = (
            p95_ttft <= slo.ttft_p95_ms
            and p95_itl <= slo.itl_p95_ms
            and error_rate <= slo.max_error_rate
        )

        return {
            "n_measured": float(len(trs)),
            "window_s": round(window_s, 4),
            "achieved_rps": round(achieved_rps, 4),
            "raw_output_tok_s": round(raw_out_tok_s, 2),
            "raw_total_tok_s": round(raw_total_tok_s, 2),
            "goodput_output_tok_s": round(good_out_tok_s, 2),
            "goodput_fraction": round(goodput_fraction, 6),
            "goodput_pct": round(goodput_fraction * 100.0, 3),
            "error_rate": round(error_rate, 6),
            "p50_ttft_ms": round(p50_ttft, 2),
            "p95_ttft_ms": round(p95_ttft, 2),
            "p99_ttft_ms": round(p99_ttft, 2),
            "p50_itl_ms": round(p50_itl, 2),
            "p95_itl_ms": round(p95_itl, 2),
            "p99_itl_ms": round(p99_itl, 2),
            "p50_e2e_ms": round(p50_e2e, 2),
            "p95_e2e_ms": round(p95_e2e, 2),
            "slo_pass": 1.0 if slo_pass else 0.0,
            "mean_power_w": round(self.mean_power_w, 2),
            "joules_per_output_token": round(j_per_out_tok, 4),
            "joules_per_total_token": round(j_per_total_tok, 5),
            "joules_per_good_output_token": (
                round(j_per_good_out_tok, 4) if math.isfinite(j_per_good_out_tok) else float("inf")
            ),
            "joules_per_output_token_with_host": round(steady_energy_host_j / max(total_out, 1), 4),
            "mean_active_seqs": round(self.mean_active_seqs, 2),
            "peak_active_seqs": float(self.peak_active_seqs),
            "peak_kv_tokens": float(self.peak_kv_tokens),
        }


@dataclass
class _ActiveReq:
    req_id: int
    scheduled_s: float
    dispatched_s: float
    prompt_tokens: int
    uncached_remaining: int
    output_target: int
    output_done: int = 0
    first_token_s: float = -1.0
    last_token_s: float = -1.0
    itl_samples: List[float] = field(default_factory=list)
    is_cold_start_penalty: bool = False


def _advance_engine_step(
    now_s: float,
    waiting: List[_ActiveReq],
    active: List[_ActiveReq],
    profile: NodeHardwareProfile,
    cold_start_remaining: int,
    pauses: Sequence[PauseEvent],
    pause_idx: int,
) -> Tuple[float, float, float, int, int, List[_ActiveReq]]:
    """Advance the continuous-batching scheduler by one iteration.

    Returns (new_now_s, energy_gpu_j, energy_total_j, new_cold_remaining, new_pause_idx, finished).
    """
    # Check if we hit a deterministic pause / stall event
    if pause_idx < len(pauses) and now_s >= pauses[pause_idx].start_s:
        ev = pauses[pause_idx]
        stall_s = ev.duration_s
        p_idle_gpu = profile.instantaneous_power_w(0.08, include_host=False)
        p_idle_all = profile.instantaneous_power_w(0.08, include_host=True)
        return (
            now_s + stall_s,
            p_idle_gpu * stall_s,
            p_idle_all * stall_s,
            cold_start_remaining,
            pause_idx + 1,
            [],
        )

    # Admit waiting requests up to max_num_seqs and KV cache budget
    kv_in_use = sum(r.prompt_tokens + r.output_done for r in active)
    max_kv = profile.max_kv_tokens
    while waiting and len(active) < profile.max_num_seqs:
        nxt = waiting[0]
        if kv_in_use + nxt.prompt_tokens <= max_kv or not active:
            waiting.pop(0)
            active.append(nxt)
            kv_in_use += nxt.prompt_tokens
        else:
            break

    # Allocate token budget: decode requests first, then chunked prefill
    decode_reqs = [r for r in active if r.uncached_remaining <= 0]
    prefill_reqs = [r for r in active if r.uncached_remaining > 0]

    decode_tokens = len(decode_reqs)
    prefill_budget = max(0, profile.max_num_batched_tokens - decode_tokens)
    if prefill_budget == 0 and prefill_reqs and decode_tokens < profile.max_num_seqs:
        prefill_budget = min(64, profile.max_num_batched_tokens // 4)

    prefill_done_total = 0
    prefill_ctx_sum = 0.0
    prefill_started_or_progressed: List[_ActiveReq] = []
    for r in prefill_reqs:
        if prefill_budget <= 0:
            break
        take = min(r.uncached_remaining, prefill_budget)
        r.uncached_remaining -= take
        prefill_budget -= take
        prefill_done_total += take
        prefill_ctx_sum += r.prompt_tokens * take
        prefill_started_or_progressed.append(r)

    avg_prefill_ctx = (prefill_ctx_sum / prefill_done_total) if prefill_done_total > 0 else 600.0
    dt_ms, util = profile.step_duration_ms(
        prefill_tokens=prefill_done_total,
        decode_tokens=decode_tokens,
        active_kv_tokens=kv_in_use,
        prefill_context_avg=avg_prefill_ctx,
    )

    # Cold-start CUDA-graph capture / JIT compilation penalty on first few iterations
    if cold_start_remaining > 0:
        dt_ms += 45.0 * (cold_start_remaining / 12.0)
        cold_start_remaining -= 1

    dt_s = dt_ms / 1000.0
    new_now_s = now_s + dt_s
    e_gpu = profile.instantaneous_power_w(util, include_host=False) * dt_s
    e_all = profile.instantaneous_power_w(util, include_host=True) * dt_s

    finished: List[_ActiveReq] = []
    # Requests that just completed prefill emit their first token on this step
    for r in prefill_started_or_progressed:
        if r.uncached_remaining <= 0 and r.first_token_s < 0.0:
            r.first_token_s = new_now_s
            r.last_token_s = new_now_s
            r.output_done = 1
            if r.output_done >= r.output_target:
                finished.append(r)

    # Decode requests advance by 1 token
    for r in decode_reqs:
        itl_ms = (new_now_s - r.last_token_s) * 1000.0
        r.itl_samples.append(itl_ms)
        r.last_token_s = new_now_s
        r.output_done += 1
        if r.output_done >= r.output_target:
            finished.append(r)

    if finished:
        done_ids = {r.req_id for r in finished}
        active[:] = [r for r in active if r.req_id not in done_ids]

    return new_now_s, e_gpu, e_all, cold_start_remaining, pause_idx, finished


def _to_trace(r: _ActiveReq, completed_s: float, timeout_ms: float) -> RequestTrace:
    ttft_ms = (r.first_token_s - r.scheduled_s) * 1000.0
    e2e_ms = (completed_s - r.scheduled_s) * 1000.0
    if r.itl_samples:
        arr = np.asarray(r.itl_samples, dtype=np.float64)
        mean_itl = float(arr.mean())
        p95_itl = float(np.percentile(arr, 95))
    else:
        mean_itl = 0.0
        p95_itl = 0.0
    timed_out = e2e_ms > timeout_ms
    return RequestTrace(
        req_id=r.req_id,
        scheduled_s=r.scheduled_s,
        dispatched_s=r.dispatched_s,
        first_token_s=r.first_token_s,
        completed_s=completed_s,
        prompt_tokens=r.prompt_tokens,
        uncached_prompt_tokens=0,  # overwritten by caller with original uncached count
        output_tokens=r.output_target,
        ttft_ms=ttft_ms,
        mean_itl_ms=mean_itl,
        p95_itl_ms=p95_itl,
        e2e_ms=e2e_ms,
        timed_out=timed_out,
        is_cold_start_penalty=r.is_cold_start_penalty,
    )


def simulate_open_loop(
    profile: NodeHardwareProfile,
    workload: WorkloadDistribution,
    arrival_rate_rps: float,
    n_requests: int = 800,
    seed: int = 41001,
    slo: Optional[SLOSpec] = None,
    cold_start_steps: int = 12,
    pauses: Sequence[PauseEvent] = (),
    burstiness_cv: float = 1.0,
    custom_arrivals_s: Optional[Sequence[float]] = None,
) -> SimulationRun:
    """Run an open-loop (Poisson, Gamma-bursty, or trace-replayed) single-node simulation.

    Each request's scheduled arrival timestamp t_sched is generated independently of server
    completion time, eliminating coordinated omission.
    """
    if arrival_rate_rps <= 0.0 and custom_arrivals_s is None:
        raise ValueError("arrival_rate_rps must be strictly positive.")
    if n_requests < 1:
        raise ValueError("n_requests must be >= 1.")

    slo = slo or SLOSpec()
    rng = np.random.default_rng(seed)
    prompts, uncached, outputs = workload.sample(n_requests, rng)

    if custom_arrivals_s is not None:
        arrivals = np.asarray(custom_arrivals_s, dtype=np.float64)
        if len(arrivals) != n_requests:
            raise ValueError("custom_arrivals_s length must match n_requests.")
        arrivals = np.sort(arrivals)
        mode: Literal["open_loop_poisson", "open_loop_trace", "closed_loop"] = "open_loop_trace"
    else:
        mean_ia = 1.0 / arrival_rate_rps
        if abs(burstiness_cv - 1.0) < 1e-9:
            inter = rng.exponential(scale=mean_ia, size=n_requests)
        else:
            shape = 1.0 / (burstiness_cv ** 2)
            scale = mean_ia / shape
            inter = rng.gamma(shape=shape, scale=scale, size=n_requests)
        arrivals = np.cumsum(inter)
        arrivals -= arrivals[0]
        mode = "open_loop_poisson"

    pauses_sorted = sorted(pauses, key=lambda p: p.start_s)
    pause_idx = 0

    waiting: List[_ActiveReq] = []
    active: List[_ActiveReq] = []
    traces: List[RequestTrace] = []
    uncached_map = {i: int(uncached[i]) for i in range(n_requests)}

    now_s = 0.0
    next_arrival_idx = 0
    cold_rem = cold_start_steps
    total_e_gpu = 0.0
    total_e_all = 0.0
    weighted_seqs = 0.0
    peak_seqs = 0
    peak_kv = 0
    steps = 0

    while next_arrival_idx < n_requests or waiting or active:
        # Enqueue all arrivals up to now_s
        while next_arrival_idx < n_requests and arrivals[next_arrival_idx] <= now_s + 1e-12:
            i = next_arrival_idx
            waiting.append(
                _ActiveReq(
                    req_id=i,
                    scheduled_s=float(arrivals[i]),
                    dispatched_s=float(arrivals[i]),
                    prompt_tokens=int(prompts[i]),
                    uncached_remaining=int(uncached[i]),
                    output_target=int(outputs[i]),
                    is_cold_start_penalty=(cold_rem > 0),
                )
            )
            next_arrival_idx += 1

        if not waiting and not active:
            # Fast-forward idle period to next arrival
            if next_arrival_idx < n_requests:
                idle_s = float(arrivals[next_arrival_idx]) - now_s
                if idle_s > 0.0:
                    total_e_gpu += profile.instantaneous_power_w(0.0, include_host=False) * idle_s
                    total_e_all += profile.instantaneous_power_w(0.0, include_host=True) * idle_s
                    now_s = float(arrivals[next_arrival_idx])
                continue
            break

        prev_now = now_s
        now_s, eg, ea, cold_rem, pause_idx, finished = _advance_engine_step(
            now_s, waiting, active, profile, cold_rem, pauses_sorted, pause_idx
        )
        dt_s = now_s - prev_now
        total_e_gpu += eg
        total_e_all += ea
        weighted_seqs += len(active) * dt_s
        peak_seqs = max(peak_seqs, len(active))
        kv_now = sum(r.prompt_tokens + r.output_done for r in active)
        peak_kv = max(peak_kv, kv_now)
        steps += 1

        for r in finished:
            tr = _to_trace(r, now_s, slo.request_timeout_ms)
            tr.uncached_prompt_tokens = uncached_map[r.req_id]
            traces.append(tr)

    traces.sort(key=lambda t: t.req_id)
    duration_s = max(now_s, 1e-6)
    return SimulationRun(
        mode=mode,
        offered_rate_rps=arrival_rate_rps,
        concurrency=None,
        profile_name=profile.name,
        workload_name=workload.name,
        prefix_cache_hit_ratio=workload.prefix_cache_hit_ratio,
        seed=seed,
        traces=traces,
        total_energy_j=total_e_gpu,
        total_energy_with_host_j=total_e_all,
        duration_s=duration_s,
        mean_power_w=total_e_gpu / duration_s,
        mean_active_seqs=weighted_seqs / duration_s,
        peak_active_seqs=peak_seqs,
        peak_kv_tokens=peak_kv,
        step_count=steps,
    )


def simulate_closed_loop(
    profile: NodeHardwareProfile,
    workload: WorkloadDistribution,
    concurrency: int,
    n_requests: int = 800,
    think_time_ms: float = 0.0,
    seed: int = 41001,
    slo: Optional[SLOSpec] = None,
    cold_start_steps: int = 12,
    pauses: Sequence[PauseEvent] = (),
) -> SimulationRun:
    """Run a closed-loop (fixed concurrency C) single-node load simulation.

    Each of the C workers submits a new request only after its previous request finishes
    (plus think_time_ms). This reproduces coordinated omission naturally during stalls
    and saturation.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1.")
    if n_requests < 1:
        raise ValueError("n_requests must be >= 1.")

    slo = slo or SLOSpec()
    rng = np.random.default_rng(seed)
    prompts, uncached, outputs = workload.sample(n_requests, rng)
    uncached_map = {i: int(uncached[i]) for i in range(n_requests)}

    pauses_sorted = sorted(pauses, key=lambda p: p.start_s)
    pause_idx = 0

    waiting: List[_ActiveReq] = []
    active: List[_ActiveReq] = []
    traces: List[RequestTrace] = []

    # Pending worker ready timestamps (for think_time_ms > 0)
    ready_times: List[float] = [0.0] * min(concurrency, n_requests)
    next_req_id = 0

    now_s = 0.0
    cold_rem = cold_start_steps
    total_e_gpu = 0.0
    total_e_all = 0.0
    weighted_seqs = 0.0
    peak_seqs = 0
    peak_kv = 0
    steps = 0
    think_s = think_time_ms / 1000.0

    while next_req_id < n_requests or waiting or active:
        # Dispatch any worker whose think time has elapsed
        ready_times.sort()
        while ready_times and ready_times[0] <= now_s + 1e-12 and next_req_id < n_requests:
            ready_times.pop(0)
            i = next_req_id
            next_req_id += 1
            waiting.append(
                _ActiveReq(
                    req_id=i,
                    scheduled_s=now_s,
                    dispatched_s=now_s,
                    prompt_tokens=int(prompts[i]),
                    uncached_remaining=int(uncached[i]),
                    output_target=int(outputs[i]),
                    is_cold_start_penalty=(cold_rem > 0),
                )
            )

        if not waiting and not active:
            if ready_times and next_req_id < n_requests:
                next_t = min(ready_times)
                idle_s = max(0.0, next_t - now_s)
                total_e_gpu += profile.instantaneous_power_w(0.0, include_host=False) * idle_s
                total_e_all += profile.instantaneous_power_w(0.0, include_host=True) * idle_s
                now_s = next_t
                continue
            break

        prev_now = now_s
        now_s, eg, ea, cold_rem, pause_idx, finished = _advance_engine_step(
            now_s, waiting, active, profile, cold_rem, pauses_sorted, pause_idx
        )
        dt_s = now_s - prev_now
        total_e_gpu += eg
        total_e_all += ea
        weighted_seqs += len(active) * dt_s
        peak_seqs = max(peak_seqs, len(active))
        kv_now = sum(r.prompt_tokens + r.output_done for r in active)
        peak_kv = max(peak_kv, kv_now)
        steps += 1

        for r in finished:
            tr = _to_trace(r, now_s, slo.request_timeout_ms)
            tr.uncached_prompt_tokens = uncached_map[r.req_id]
            traces.append(tr)
            if next_req_id + len(ready_times) < n_requests:
                ready_times.append(now_s + think_s)

    traces.sort(key=lambda t: t.req_id)
    duration_s = max(now_s, 1e-6)
    return SimulationRun(
        mode="closed_loop",
        offered_rate_rps=None,
        concurrency=concurrency,
        profile_name=profile.name,
        workload_name=workload.name,
        prefix_cache_hit_ratio=workload.prefix_cache_hit_ratio,
        seed=seed,
        traces=traces,
        total_energy_j=total_e_gpu,
        total_energy_with_host_j=total_e_all,
        duration_s=duration_s,
        mean_power_w=total_e_gpu / duration_s,
        mean_active_seqs=weighted_seqs / duration_s,
        peak_active_seqs=peak_seqs,
        peak_kv_tokens=peak_kv,
        step_count=steps,
    )


def correct_coordinated_omission(
    observed_latencies_ms: Sequence[float],
    expected_interval_ms: float,
) -> np.ndarray:
    """Apply Gil Tene's HdrHistogram-style coordinated-omission correction to a latency series.

    Whenever an observed response duration L exceeds expected_interval_ms (1000 / lambda),
    a real open-loop arrival stream would have produced additional queued requests at
    L - dt, L - 2*dt, ... down to > dt. Returns the augmented latency array.
    """
    if expected_interval_ms <= 0.0:
        raise ValueError("expected_interval_ms must be > 0.")
    out: List[float] = []
    for val in observed_latencies_ms:
        v = float(val)
        out.append(v)
        rem = v - expected_interval_ms
        while rem > expected_interval_ms:
            out.append(rem)
            rem -= expected_interval_ms
    return np.asarray(out, dtype=np.float64)
