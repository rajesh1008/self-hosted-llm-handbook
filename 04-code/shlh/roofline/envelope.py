"""Framework 5: Capacity Envelope, Goodput Curves, and Replica Sizing Solver (Chapter 23).

Combines:
1. Framework 4 memory concurrency ceiling B_mem (weights + KV + runtime + headroom <= VRAM)
2. Framework 5 roofline decode ITL ceiling B_itl (step time <= SLO ITL budget)
3. Prefill compute budget and queueing headroom (M/G/1 Pollaczek-Khinchine + Little's Law)

to compute sustainable per-replica SLO-qualified Goodput, identify the binding constraint
(memory KV, decode ITL, prefill compute, or queue tail), and solve for the minimum replica
count R_min (and N+1 resilient count) for both interactive and batch workloads.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from shlh.roofline.model import (
    DECIMAL_GB,
    HardwareSpec,
    ServingModelSpec,
    evaluate_chunked_prefill_step,
    evaluate_decode_step,
    evaluate_prefill,
)
from shlh.roofline.queueing import (
    SimulationSummary,
    littles_law_concurrency,
    mg1_pollaczek_khinchine,
    simulate_continuous_batching,
)


@dataclass(frozen=True)
class WorkloadProfile:
    """Traffic and SLO definition for a production LLM serving workload."""

    name: str
    workload_class: str               # "interactive" | "batch"
    peak_arrival_rps: float           # forecast peak arrival rate lambda (req/s)
    mean_prompt_tokens: int
    cached_prefix_fraction: float     # fraction of prompt tokens served from prefix cache
    mean_output_tokens: int           # visible + reasoning output tokens
    prompt_cv: float                  # coefficient of variation of prompt length
    output_cv: float                  # coefficient of variation of output length
    slo_p95_ttft_ms: float            # target p95 TTFT (ms)
    slo_p95_itl_ms: float             # target p95 ITL / TPOT (ms)
    slo_p95_e2e_s: Optional[float] = None
    target_utilisation_cap: float = 0.75   # queueing headroom cap rho_max (interactive ~0.70-0.75, batch ~0.90)

    def __post_init__(self) -> None:
        if self.peak_arrival_rps <= 0:
            raise ValueError("peak_arrival_rps must be positive")
        if self.mean_prompt_tokens < 1 or self.mean_output_tokens < 1:
            raise ValueError("token counts must be positive")
        if not (0.0 <= self.cached_prefix_fraction < 1.0):
            raise ValueError("cached_prefix_fraction must lie in [0, 1)")
        if not (0.1 <= self.target_utilisation_cap <= 0.98):
            raise ValueError("target_utilisation_cap must lie in [0.1, 0.98]")

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(1, int(round(self.mean_prompt_tokens * (1.0 - self.cached_prefix_fraction))))

    @property
    def mean_total_context(self) -> int:
        return self.mean_prompt_tokens + (self.mean_output_tokens // 2)

    @property
    def peak_context_per_seq(self) -> int:
        return self.mean_prompt_tokens + self.mean_output_tokens


@dataclass(frozen=True)
class EnvelopeResult:
    """Full Framework 5 capacity envelope and replica sizing verdict."""

    workload_name: str
    model_key: str
    hardware_key: str
    tp_degree: int
    weight_precision: str
    kv_precision: str
    # Concurrency ceilings
    b_max_memory: int
    b_max_itl: int
    b_operating: int
    # Single-replica roofline speeds at operating point
    prefill_time_ms: float
    itl_at_b_op_ms: float
    e2e_at_b_op_s: float
    # Per-replica capacity bounds (req/s)
    cap_rps_decode: float
    cap_rps_prefill: float
    cap_rps_joint: float              # GPU time-shared between prefill and decode
    sustainable_rps_per_replica: float
    sustainable_output_tps_per_replica: float
    binding_constraint: str           # "memory_kv" | "decode_itl" | "prefill_compute" | "infeasible_single_req"
    # Queueing & Little's Law
    expected_inflight_per_replica: float
    mg1_mean_wait_ms: float
    # Fleet sizing
    min_replicas: int
    resilient_replicas: int           # N + 1
    total_gpus_min: int
    total_gpus_resilient: int
    achieved_utilisation: float
    feasible: bool
    reason: str


def compute_memory_concurrency_cap(
    model: ServingModelSpec,
    hw: HardwareSpec,
    seq_len: int,
    weight_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    runtime_overhead_gb: Optional[float] = None,
) -> int:
    """Framework 4 memory-budget concurrency ceiling B_mem on one GPU rank."""
    w_prec = (weight_precision or model.default_weight_precision).lower()
    usable_bytes = hw.vram_bytes * hw.usable_vram_fraction
    if runtime_overhead_gb is None:
        overhead_gb = 3.5 if not hw.is_unified_memory else 2.5
        if tp_degree > 1:
            overhead_gb += 0.8
    else:
        overhead_gb = runtime_overhead_gb
    overhead_bytes = overhead_gb * DECIMAL_GB
    w_bytes_per_gpu = model.replica_weight_bytes(w_prec) / float(tp_degree)
    avail_kv_bytes = usable_bytes - w_bytes_per_gpu - overhead_bytes
    if avail_kv_bytes <= 0:
        return 0
    kv_per_seq = model.kv_cache_bytes_per_seq(seq_len, kv_precision=kv_precision, tp_degree=tp_degree)
    if kv_per_seq <= 0:
        return 0
    # Include 5% PagedAttention + fragmentation safety margin (Framework 4)
    return int(avail_kv_bytes / (kv_per_seq * 1.05))


def compute_itl_concurrency_cap(
    model: ServingModelSpec,
    hw: HardwareSpec,
    context_len: int,
    slo_itl_ms: float,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    tp_degree: int = 1,
    chunk_tokens: int = 0,
    max_search: int = 1024,
) -> int:
    """Maximum decode batch size B_itl whose step ITL stays <= slo_itl_ms."""
    best = 0
    for b in range(1, max_search + 1):
        if chunk_tokens > 0:
            step = evaluate_chunked_prefill_step(
                model,
                hw,
                decode_batch=b,
                chunk_tokens=chunk_tokens,
                prompt_len=context_len,
                mean_decode_ctx=context_len,
                weight_precision=weight_precision,
                compute_precision=compute_precision,
                kv_precision=kv_precision,
                tp_degree=tp_degree,
            )
            itl = step.mixed_step_itl_ms
        else:
            step_d = evaluate_decode_step(
                model,
                hw,
                batch_size=b,
                context_len=context_len,
                weight_precision=weight_precision,
                compute_precision=compute_precision,
                kv_precision=kv_precision,
                tp_degree=tp_degree,
            )
            itl = step_d.itl_ms
        if itl <= slo_itl_ms:
            best = b
        else:
            break
    return best


def solve_capacity_envelope(
    workload: WorkloadProfile,
    model: ServingModelSpec,
    hw: HardwareSpec,
    tp_degree: int = 1,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    chunk_tokens: int = 0,
) -> EnvelopeResult:
    """Solve Framework 5 capacity envelope and minimum replica count."""
    w_prec = (weight_precision or model.default_weight_precision).lower()
    c_prec = (compute_precision or model.default_compute_precision).upper()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    # 1. Check single-request feasibility (prefill vs TTFT SLO, single-seq ITL vs ITL SLO)
    cached_tok = workload.mean_prompt_tokens - workload.uncached_prompt_tokens
    prefill_res = evaluate_prefill(
        model,
        hw,
        prompt_tokens=workload.mean_prompt_tokens,
        weight_precision=w_prec,
        compute_precision=c_prec,
        kv_precision=kv_precision,
        tp_degree=tp_degree,
        cached_prefix_tokens=cached_tok,
    )
    prefill_ms = prefill_res.prefill_time_s * 1000.0

    # 2. Memory concurrency cap (Framework 4) evaluated at peak per-sequence context
    b_mem = compute_memory_concurrency_cap(
        model,
        hw,
        seq_len=workload.peak_context_per_seq,
        weight_precision=w_prec,
        kv_precision=kv_precision,
        tp_degree=tp_degree,
    )

    # 3. ITL concurrency cap (Framework 5 roofline) evaluated at mean decode context
    b_itl = compute_itl_concurrency_cap(
        model,
        hw,
        context_len=workload.mean_total_context,
        slo_itl_ms=workload.slo_p95_itl_ms,
        weight_precision=w_prec,
        compute_precision=c_prec,
        kv_precision=kv_precision,
        tp_degree=tp_degree,
        chunk_tokens=chunk_tokens,
    )

    if b_mem == 0 or b_itl == 0 or prefill_ms > workload.slo_p95_ttft_ms:
        reasons = []
        if b_mem == 0:
            reasons.append("model + KV does not fit in GPU HBM")
        if b_itl == 0:
            reasons.append(f"even B=1 ITL exceeds {workload.slo_p95_itl_ms:.1f} ms SLO")
        if prefill_ms > workload.slo_p95_ttft_ms:
            reasons.append(
                f"unloaded prefill {prefill_ms:.1f} ms exceeds TTFT SLO {workload.slo_p95_ttft_ms:.1f} ms"
            )
        return EnvelopeResult(
            workload_name=workload.name,
            model_key=model.key,
            hardware_key=hw.key,
            tp_degree=tp_degree,
            weight_precision=w_prec,
            kv_precision=kv_precision,
            b_max_memory=b_mem,
            b_max_itl=b_itl,
            b_operating=0,
            prefill_time_ms=prefill_ms,
            itl_at_b_op_ms=float("inf"),
            e2e_at_b_op_s=float("inf"),
            cap_rps_decode=0.0,
            cap_rps_prefill=0.0,
            cap_rps_joint=0.0,
            sustainable_rps_per_replica=0.0,
            sustainable_output_tps_per_replica=0.0,
            binding_constraint="infeasible_single_req",
            expected_inflight_per_replica=0.0,
            mg1_mean_wait_ms=float("inf"),
            min_replicas=0,
            resilient_replicas=0,
            total_gpus_min=0,
            total_gpus_resilient=0,
            achieved_utilisation=1.0,
            feasible=False,
            reason="; ".join(reasons),
        )

    b_op = min(b_mem, b_itl)
    dec_res = evaluate_decode_step(
        model,
        hw,
        batch_size=b_op,
        context_len=workload.mean_total_context,
        weight_precision=w_prec,
        compute_precision=c_prec,
        kv_precision=kv_precision,
        tp_degree=tp_degree,
    )

    # 4. Time-sharing conservation law on one replica:
    # Each request consumes:
    #   - prefill GPU-seconds: t_prefill = prefill_res.prefill_time_s
    #   - decode GPU-seconds (amortised across B_op concurrent sequences):
    #       t_decode_amort = (mean_output_tokens - 1) * (dec_res.itl_ms / 1000) / b_op
    # Maximum saturated request rate on one replica is 1 / (t_prefill + t_decode_amort).
    t_pre_s = prefill_res.prefill_time_s
    t_dec_amort_s = max(1, workload.mean_output_tokens - 1) * (dec_res.itl_ms * 1e-3) / float(b_op)

    cap_rps_prefill = 1.0 / t_pre_s
    cap_rps_decode = 1.0 / t_dec_amort_s
    cap_rps_joint = 1.0 / (t_pre_s + t_dec_amort_s)

    # 5. Apply queueing headroom (utilisation cap AND Pollaczek-Khinchine TTFT budget)
    # Under continuous batching with chunked prefill, decode consumes fraction rho_dec = lam * t_dec_amort_s
    # of GPU time, leaving residual capacity (1 - rho_dec) for prefill arrivals.
    # Thus prefill experiences effective service time t_pre_eff = t_pre_s / (1 - rho_dec)
    # and effective utilisation rho_pre_eff = (lam * t_pre_s) / (1 - rho_dec).
    # We bisect the maximum sustainable arrival rate lam_sust <= rho_cap * cap_rps_joint
    # such that predicted p95 TTFT = t_pre_s + 2.2 * W_q_mg1(lam) <= slo_p95_ttft_ms.
    cv2_pre = max(0.05, workload.prompt_cv ** 2)
    ttft_slo_s = workload.slo_p95_ttft_ms * 1e-3
    lam_hi = cap_rps_joint * workload.target_utilisation_cap
    lam_lo = 1e-6

    def _pred_p95_ttft_s(lam_test: float) -> Tuple[float, float]:
        rho_dec = lam_test * t_dec_amort_s
        if rho_dec >= 0.99:
            return float("inf"), float("inf")
        t_pre_eff = t_pre_s / (1.0 - rho_dec)
        rho_pre_eff = lam_test * t_pre_eff
        if rho_pre_eff >= 0.99:
            return float("inf"), float("inf")
        mg1_pre = mg1_pollaczek_khinchine(
            arrival_rate_rps=lam_test,
            mean_service_s=t_pre_eff,
            cv_squared=cv2_pre,
        )
        return t_pre_s + 2.2 * mg1_pre.mean_wait_s, mg1_pre.mean_wait_s

    p95_at_cap, _ = _pred_p95_ttft_s(lam_hi)
    if p95_at_cap <= ttft_slo_s:
        sust_rps = lam_hi
    else:
        lo, hi = lam_lo, lam_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p95_mid, _ = _pred_p95_ttft_s(mid)
            if p95_mid <= ttft_slo_s:
                lo = mid
            else:
                hi = mid
        sust_rps = lo
    sust_out_tps = sust_rps * workload.mean_output_tokens

    # Identify binding constraint
    if p95_at_cap > ttft_slo_s and sust_rps < 0.95 * lam_hi:
        binding = "queue_tail_ttft"
    elif b_mem <= b_itl and cap_rps_decode <= cap_rps_prefill:
        binding = "memory_kv"
    elif b_itl < b_mem and cap_rps_decode <= cap_rps_prefill:
        binding = "decode_itl"
    else:
        binding = "prefill_compute"

    # Fleet replica count
    min_reps = max(1, math.ceil(workload.peak_arrival_rps / sust_rps))
    res_reps = min_reps + 1
    lam_per_rep = workload.peak_arrival_rps / float(min_reps)
    achieved_rho = lam_per_rep / cap_rps_joint

    # M/G/1 mean wait at actual operating load and Little's Law in-flight concurrency per replica
    _, mean_wait_s = _pred_p95_ttft_s(lam_per_rep)
    e2e_s = (mean_wait_s + t_pre_s) + max(1, workload.mean_output_tokens - 1) * (dec_res.itl_ms * 1e-3)
    inflight_per_rep = littles_law_concurrency(lam_per_rep, e2e_s)

    return EnvelopeResult(
        workload_name=workload.name,
        model_key=model.key,
        hardware_key=hw.key,
        tp_degree=tp_degree,
        weight_precision=w_prec,
        kv_precision=kv_precision,
        b_max_memory=b_mem,
        b_max_itl=b_itl,
        b_operating=b_op,
        prefill_time_ms=prefill_ms,
        itl_at_b_op_ms=dec_res.itl_ms,
        e2e_at_b_op_s=e2e_s,
        cap_rps_decode=cap_rps_decode,
        cap_rps_prefill=cap_rps_prefill,
        cap_rps_joint=cap_rps_joint,
        sustainable_rps_per_replica=sust_rps,
        sustainable_output_tps_per_replica=sust_out_tps,
        binding_constraint=binding,
        expected_inflight_per_replica=inflight_per_rep,
        mg1_mean_wait_ms=mean_wait_s * 1000.0,
        min_replicas=min_reps,
        resilient_replicas=res_reps,
        total_gpus_min=min_reps * tp_degree,
        total_gpus_resilient=res_reps * tp_degree,
        achieved_utilisation=achieved_rho,
        feasible=True,
        reason=(
            f"Feasible at B_op={b_op} (B_mem={b_mem}, B_itl={b_itl}); "
            f"binding={binding}; {min_reps} min replicas ({min_reps * tp_degree} GPUs)."
        ),
    )


def sweep_goodput_curve(
    workload: WorkloadProfile,
    model: ServingModelSpec,
    hw: HardwareSpec,
    arrival_rates_rps: List[float],
    tp_degree: int = 1,
    weight_precision: Optional[str] = None,
    compute_precision: Optional[str] = None,
    kv_precision: str = "bf16",
    chunk_size: Optional[int] = 512,
    num_requests: int = 250,
    seed: int = 20261203,
) -> List[SimulationSummary]:
    """Sweep arrival rate lambda on one replica to map raw throughput vs SLO goodput."""
    b_mem = compute_memory_concurrency_cap(
        model,
        hw,
        seq_len=workload.peak_context_per_seq,
        weight_precision=weight_precision,
        kv_precision=kv_precision,
        tp_degree=tp_degree,
    )
    b_cap = max(1, b_mem)
    results: List[SimulationSummary] = []
    for idx, lam in enumerate(arrival_rates_rps):
        sim = simulate_continuous_batching(
            model=model,
            hw=hw,
            arrival_rate_rps=lam,
            mean_prompt_tokens=workload.mean_prompt_tokens,
            mean_output_tokens=workload.mean_output_tokens,
            max_batch_size=b_cap,
            slo_ttft_ms=workload.slo_p95_ttft_ms,
            slo_itl_ms=workload.slo_p95_itl_ms,
            slo_e2e_s=workload.slo_p95_e2e_s,
            num_requests=num_requests,
            warmup_requests=40,
            prompt_cv=workload.prompt_cv,
            output_cv=workload.output_cv,
            cached_prefix_fraction=workload.cached_prefix_fraction,
            chunk_size=chunk_size,
            weight_precision=weight_precision,
            compute_precision=compute_precision,
            kv_precision=kv_precision,
            tp_degree=tp_degree,
            seed=seed + idx * 17,
        )
        results.append(sim)
    return results
