"""Five-stage deterministic non-compensatory model selection funnel.

Non-compensatory design principle:
A failure or unverified 'unknown' at any hard gate (Stage 1 licence/sovereignty,
Stage 2 modality/context/engine, Stage 3 memory/latency envelope, Stage 4
quality floor or severe-failure veto, Stage 5 operational readiness) permanently
eliminates the candidate. No weighted sum or downstream cost advantage may
average away a hard gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from shlh.funnel.catalog import (
    CandidateModel,
    GoldenEvalObservation,
    HardwareTarget,
    WorkloadSpec,
)

# Exact bytes per parameter including block/group scale metadata overhead.
QUANT_BYTES_PER_PARAM: Dict[str, float] = {
    "bf16": 2.0000,  # 16 bits/param
    "fp8": 1.0000,  # 8 bits/param (FP8 E4M3)
    "mxfp4": 0.5625,  # 4 bits/param + 1 E8M0 scale byte per 32 params (4.5 bpp)
    "q4_k_m": 0.5900,  # ~4.72 bpp effective average across K-quant tensors
}

BYTES_PER_GB = 1e9
BYTES_PER_GIB = float(1024**3)


@dataclass(frozen=True)
class StageVerdict:
    """Audit verdict for a single candidate at one funnel stage."""

    stage: int
    stage_name: str
    passed: bool
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryEnvelope:
    """Hardware memory and latency feasibility calculations (Frameworks 4 & 5)."""

    quant_used: str
    weights_gb: float
    weights_gib: float
    kv_per_seq_gb: float
    kv_per_seq_gib: float
    headroom_after_weights_gb: float
    headroom_after_weights_gib: float
    max_concurrent_slots: int
    prefill_tok_per_s: float
    decode_tok_per_s_batch: float
    ttft_ms_p50: float
    ttft_ms_p95: float
    e2e_ms_p95: float
    gpu_seconds_per_call: float
    fits_memory: bool
    meets_concurrency: bool
    meets_latency_slo: bool


@dataclass(frozen=True)
class CandidateEconomics:
    """Stage 4 golden-set quality and Cost per Correct Answer (CPCA)."""

    quality_rate: float
    wilson_lower_95: float
    severe_failure_rate: float
    fertility_k: float
    compute_cost_per_call_usd: float
    error_cost_per_call_usd: float
    total_cost_per_call_usd: float
    cpca_usd: float  # Cost Per Correct Answer = (C_inf + (1 - q) * C_err) / q
    monthly_total_economic_cost_usd: float


@dataclass
class CandidateFunnelTrace:
    """Complete stage-by-stage audit trail for one candidate model."""

    model: CandidateModel
    verdicts: List[StageVerdict] = field(default_factory=list)
    eliminated_at_stage: Optional[int] = None
    memory_envelope: Optional[MemoryEnvelope] = None
    economics: Optional[CandidateEconomics] = None
    is_pareto_optimal: bool = False
    dominated_by: List[str] = field(default_factory=list)
    promoted_rank: Optional[int] = None  # 1 = winner, 2..k = warm finalists


@dataclass
class FunnelResult:
    """Complete deterministic output of running the 5-stage funnel."""

    workload: WorkloadSpec
    total_candidates: int
    stage_survivor_counts: Dict[int, int]
    stage_elimination_reasons: Dict[int, Dict[str, int]]
    traces: List[CandidateFunnelTrace]
    pareto_frontier_ids: List[str]
    shortlist_ids: List[str]
    promoted_winner_id: Optional[str]


def wilson_lower_bound(successes: int, total: int, z: float = 1.959963984540054) -> float:
    """Exact Wilson score 95% lower confidence bound for a binomial proportion."""
    if total <= 0:
        return 0.0
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = p_hat + z2 / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return max(0.0, (centre - margin) / denom)


def _evaluate_stage1(model: CandidateModel, spec: WorkloadSpec) -> StageVerdict:
    """Stage 1: Licence, origin & sovereignty hard gates (Frameworks 2 & 3)."""
    reasons: List[str] = []
    if spec.require_commercial and not model.allows_commercial:
        reasons.append(f"non_commercial_licence:{model.licence_name}")
    if spec.require_osi_only and not model.is_osi:
        reasons.append(f"non_osi_licence:{model.licence_name}")
    if spec.require_external_api_rights and not model.allows_external_api:
        reasons.append(f"external_api_restricted:{model.licence_name}")
    if (
        not spec.require_osi_only
        and model.requires_counsel_review
        and not spec.allow_counsel_reviewed_custom
    ):
        reasons.append(f"counsel_review_blocked:{model.licence_name}")
    if model.origin_country in spec.disallowed_origins:
        reasons.append(f"origin_disallowed:{model.origin_country}")
    if spec.require_airgap_license_mirror and not model.airgap_license_mirrored:
        reasons.append("airgap_license_not_mirrored")
    if spec.require_16bit_source_weights and not model.has_16bit_weights_available:
        reasons.append("missing_16bit_source_weights")
    return StageVerdict(
        stage=1,
        stage_name="Licence, Origin & Sovereignty",
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def _evaluate_stage2(model: CandidateModel, spec: WorkloadSpec) -> StageVerdict:
    """Stage 2: Modality, context window, structured output & engine support."""
    reasons: List[str] = []
    missing_mods = [m for m in spec.required_modalities if m not in model.modalities]
    if missing_mods:
        reasons.append(f"missing_modality:{'+'.join(missing_mods)}")
    if model.max_context < spec.min_context_tokens:
        reasons.append(
            f"context_too_short:{model.max_context}<{spec.min_context_tokens}"
        )
    if spec.require_structured_json and not model.supports_structured_json:
        reasons.append("no_structured_json")
    if spec.require_tool_calling and not model.supports_tool_calling:
        reasons.append("no_tool_calling")
    if not any(eng in model.supported_engines for eng in spec.required_engines):
        reasons.append(
            f"unsupported_engine:need_one_of_{'+'.join(spec.required_engines)}"
        )
    return StageVerdict(
        stage=2,
        stage_name="Modality, Context & Engine",
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def compute_memory_and_latency_envelope(
    model: CandidateModel,
    spec: WorkloadSpec,
    fertility_override: Optional[float] = None,
    reasoning_override: Optional[int] = None,
) -> MemoryEnvelope:
    """Compute exact memory budget (GB & GiB) and prefill/decode latency bounds.

    Applies Frameworks 4 (Memory Budget Equation) and 5 (Capacity Envelope):
      - Weights = total_params_b * 10^9 * bpp(quant)
      - KV per sequence = sliding_window_fixed_gb + kv_bytes_per_token * eff_ctx
      - Prefill throughput bounded by effective FP8/compute FLOP/s:
          R_prefill = (N_dev * Peak_FLOPS * eta_compute) / (2 * N_active_params)
      - Decode throughput per sequence bounded by HBM bandwidth reading active
        weights plus per-sequence KV cache; batched decode scales with sublinear
        compute/bandwidth efficiency up to target concurrency.
    """
    hw: HardwareTarget = spec.hardware
    quant = spec.quant_override or model.preferred_quant
    if quant not in QUANT_BYTES_PER_PARAM:
        raise ValueError(f"Unknown quantisation format: {quant}")
    bpp = QUANT_BYTES_PER_PARAM[quant]

    weights_bytes = model.total_params_b * 1e9 * bpp
    weights_gb = weights_bytes / BYTES_PER_GB
    weights_gib = weights_bytes / BYTES_PER_GIB

    k = fertility_override if fertility_override is not None else model.fertility_ratio_en_in
    reasoning_tok = (
        reasoning_override
        if reasoning_override is not None
        else spec.typical_reasoning_tokens
    )
    eff_prompt = int(round(spec.typical_prompt_tokens * k))
    eff_cached = int(round(spec.cached_prefix_tokens * k * spec.cache_hit_rate))
    eff_uncached = max(1, eff_prompt - eff_cached)
    eff_gen = int(round((spec.typical_output_tokens + reasoning_tok) * k))
    eff_ctx = eff_prompt + eff_gen

    kv_scale = spec.kv_precision_bytes / 2.0  # Relative to BF16 (2 bytes/elem)
    kv_per_seq_bytes = (
        model.sliding_window_fixed_gb * BYTES_PER_GB * kv_scale
        + model.kv_bytes_per_token_bf16 * kv_scale * eff_ctx
    )
    kv_per_seq_gb = kv_per_seq_bytes / BYTES_PER_GB
    kv_per_seq_gib = kv_per_seq_bytes / BYTES_PER_GIB

    usable_gb = hw.usable_memory_gb
    headroom_gb = usable_gb - weights_gb
    headroom_gib = (headroom_gb * BYTES_PER_GB) / BYTES_PER_GIB

    fits_memory = headroom_gb > kv_per_seq_gb
    max_slots = int(headroom_gb // kv_per_seq_gb) if fits_memory else 0

    # Prefill rate (tok/s) across the hardware pool: 2 * active_params FLOPs/tok
    # Tensor-parallel communication overhead scales modestly with num_devices.
    tp_eff = 1.0 if hw.num_devices == 1 else (0.94 ** math.log2(hw.num_devices))
    effective_flops = (
        hw.num_devices
        * hw.peak_fp8_tflops_per_device
        * 1e12
        * hw.effective_compute_efficiency
        * tp_eff
    )
    flops_per_token = 2.0 * model.active_params_b * 1e9
    # Vision encoder patch overhead for multimodal workloads
    vision_factor = 0.85 if "image" in spec.required_modalities else 1.0
    prefill_tok_per_s = (effective_flops / flops_per_token) * vision_factor

    # Decode rate (aggregate tok/s across active batch) bounded by HBM bandwidth
    # reading active weights once per batch step + KV cache for active sequences.
    eff_bw_bytes_s = (
        hw.num_devices
        * hw.hbm_bandwidth_gb_s_per_device
        * 1e9
        * hw.effective_bw_efficiency
        * tp_eff
    )
    active_weight_bytes = model.active_params_b * 1e9 * bpp
    # For MoE under batching, multiple experts are activated simultaneously.
    batch_conc = max(1, min(spec.target_concurrency, max(1, max_slots)))
    if model.arch in ("moe", "hybrid-moe"):
        # Effective fraction of total weights touched per batched decode step
        # rises sub-linearly with concurrency due to Zipfian expert hot-spotting.
        frac_active = model.active_params_b / model.total_params_b
        eff_batch = min(batch_conc, 12) ** 0.75
        eff_weight_frac = 1.0 - (1.0 - frac_active) ** eff_batch
        step_weight_bytes = model.total_params_b * 1e9 * bpp * eff_weight_frac
    else:
        step_weight_bytes = active_weight_bytes

    # Mean KV cache read per decode step across batch_conc sequences
    step_kv_bytes = batch_conc * kv_per_seq_bytes * 0.75
    step_time_s = (step_weight_bytes + step_kv_bytes) / eff_bw_bytes_s
    # Compute-bound floor when batch size is large
    compute_step_s = (batch_conc * flops_per_token) / effective_flops
    actual_step_s = max(step_time_s, compute_step_s)
    decode_tok_per_s_batch = batch_conc / actual_step_s
    decode_tok_per_s_per_user = 1.0 / actual_step_s

    # Latency bounds including M/M/1-like queueing inflation at rho_max
    # At utilisation rho, queueing factor 1 / (1 - rho) scales wait component.
    cached_prefill_rate = prefill_tok_per_s * 10.0
    prefill_s_p50 = eff_uncached / prefill_tok_per_s + eff_cached / cached_prefill_rate
    # P95 TTFT accounts for continuous-batching chunk queueing at latency knee
    queue_mult = 1.0 + 0.45 * (spec.latency_knee_rho / max(0.05, 1.0 - spec.latency_knee_rho))
    ttft_ms_p50 = prefill_s_p50 * 1000.0
    ttft_ms_p95 = ttft_ms_p50 * queue_mult

    decode_s_p50 = eff_gen / decode_tok_per_s_per_user
    # P95 end-to-end includes 1.25x tail output length & jitter
    e2e_ms_p95 = ttft_ms_p95 + (decode_s_p50 * 1.25) * 1000.0

    # Raw GPU-seconds consumed per call across the pool (in pool-seconds)
    gpu_seconds_per_call = (
        eff_uncached / prefill_tok_per_s
        + eff_cached / cached_prefill_rate
        + eff_gen / decode_tok_per_s_batch
    )

    meets_concurrency = max_slots >= spec.target_concurrency
    meets_latency = (ttft_ms_p95 <= spec.max_ttft_ms) and (
        e2e_ms_p95 <= spec.max_p95_e2e_ms
    )

    return MemoryEnvelope(
        quant_used=quant,
        weights_gb=round(weights_gb, 3),
        weights_gib=round(weights_gib, 3),
        kv_per_seq_gb=round(kv_per_seq_gb, 4),
        kv_per_seq_gib=round(kv_per_seq_gib, 4),
        headroom_after_weights_gb=round(headroom_gb, 3),
        headroom_after_weights_gib=round(headroom_gib, 3),
        max_concurrent_slots=max_slots,
        prefill_tok_per_s=round(prefill_tok_per_s, 1),
        decode_tok_per_s_batch=round(decode_tok_per_s_batch, 1),
        ttft_ms_p50=round(ttft_ms_p50, 1),
        ttft_ms_p95=round(ttft_ms_p95, 1),
        e2e_ms_p95=round(e2e_ms_p95, 1),
        gpu_seconds_per_call=round(gpu_seconds_per_call, 6),
        fits_memory=fits_memory,
        meets_concurrency=meets_concurrency,
        meets_latency_slo=meets_latency,
    )


def _evaluate_stage3(
    model: CandidateModel, spec: WorkloadSpec
) -> Tuple[StageVerdict, MemoryEnvelope]:
    """Stage 3: Hardware memory & latency feasibility envelope."""
    env = compute_memory_and_latency_envelope(model, spec)
    reasons: List[str] = []
    if not env.fits_memory:
        reasons.append(
            f"oom_weights:{env.weights_gb:.1f}GB>{spec.hardware.usable_memory_gb:.1f}GB"
        )
    elif not env.meets_concurrency:
        reasons.append(
            f"insufficient_kv_slots:{env.max_concurrent_slots}<{spec.target_concurrency}"
        )
    if env.ttft_ms_p95 > spec.max_ttft_ms:
        reasons.append(f"ttft_slo_breach:{env.ttft_ms_p95:.0f}ms>{spec.max_ttft_ms:.0f}ms")
    if env.e2e_ms_p95 > spec.max_p95_e2e_ms:
        reasons.append(
            f"e2e_slo_breach:{env.e2e_ms_p95:.0f}ms>{spec.max_p95_e2e_ms:.0f}ms"
        )
    return (
        StageVerdict(
            stage=3,
            stage_name="Memory & Latency Envelope",
            passed=len(reasons) == 0,
            reasons=tuple(reasons),
        ),
        env,
    )


def compute_cpca(
    model: CandidateModel,
    spec: WorkloadSpec,
    obs: GoldenEvalObservation,
    env: MemoryEnvelope,
    fertility_override: Optional[float] = None,
    error_cost_override: Optional[float] = None,
    utilisation_override: Optional[float] = None,
) -> CandidateEconomics:
    """Compute Cost Per Correct Answer (CPCA) and monthly total economic cost.

    Formula:
        C_inf(k, u) = (1 + retry_rate) * [pool_cost_per_s * gpu_s_per_call / u]
        CPCA = (C_inf(k, u) + (1 - q) * C_err) / q

    Where:
      - k is the candidate's tokenizer fertility ratio vs baseline
      - u in (0, 1] is the effective hardware utilisation (Framework 11)
      - q is the golden-set pass rate (correct answers / golden_n)
      - C_err is the downstream remediation cost per incorrect answer
    """
    k = fertility_override if fertility_override is not None else obs.measured_fertility_k
    c_err = error_cost_override if error_cost_override is not None else spec.error_cost_usd
    u = utilisation_override if utilisation_override is not None else spec.target_gpu_utilisation
    if u <= 0.0 or u > 1.0:
        raise ValueError(f"GPU utilisation u ({u}) must be in (0, 1]")

    # Recompute GPU seconds if fertility or reasoning tokens differ from default env
    eff_env = compute_memory_and_latency_envelope(
        model,
        spec,
        fertility_override=k,
        reasoning_override=obs.mean_reasoning_tokens,
    )
    q = obs.pass_count / obs.golden_n
    if q <= 0.0:
        raise ValueError(f"Quality rate must be positive for {model.model_id}")
    w_low = wilson_lower_bound(obs.pass_count, obs.golden_n)
    sev_rate = obs.severe_failure_count / obs.golden_n

    retry_mult = 1.0 + obs.retry_rate
    hw = spec.hardware
    if (
        spec.use_serverless_pricing
        and hw.serverless_input_usd_per_mtok is not None
        and hw.serverless_output_usd_per_mtok is not None
    ):
        in_tok = spec.typical_prompt_tokens * k
        out_tok = (spec.typical_output_tokens + obs.mean_reasoning_tokens) * k
        c_inf = retry_mult * (
            in_tok * hw.serverless_input_usd_per_mtok / 1e6
            + out_tok * hw.serverless_output_usd_per_mtok / 1e6
        )
    else:
        pool_cost_per_s = hw.hourly_cost_usd_total / 3600.0
        # Dividing by utilisation u allocates idle hardware hours honestly (Framework 11)
        c_inf = retry_mult * (pool_cost_per_s * eff_env.gpu_seconds_per_call / u)

    c_err_expected = (1.0 - q) * c_err
    total_per_call = c_inf + c_err_expected
    cpca = total_per_call / q
    monthly_total = total_per_call * spec.monthly_primary_calls

    return CandidateEconomics(
        quality_rate=round(q, 5),
        wilson_lower_95=round(w_low, 5),
        severe_failure_rate=round(sev_rate, 5),
        fertility_k=round(k, 4),
        compute_cost_per_call_usd=round(c_inf, 6),
        error_cost_per_call_usd=round(c_err_expected, 6),
        total_cost_per_call_usd=round(total_per_call, 6),
        cpca_usd=round(cpca, 6),
        monthly_total_economic_cost_usd=round(monthly_total, 2),
    )


def _evaluate_stage4(
    model: CandidateModel, spec: WorkloadSpec, env: MemoryEnvelope
) -> Tuple[StageVerdict, Optional[CandidateEconomics], MemoryEnvelope]:
    """Stage 4: Golden-set quality floor and non-compensatory severe-failure veto.

    Calibrates the latency/memory envelope with the measured golden-set
    fertility k and measured reasoning token length before Pareto ranking.
    """
    obs = spec.evals.get(model.model_id)
    if obs is None:
        return (
            StageVerdict(
                stage=4,
                stage_name="Golden-Set Quality & Veto",
                passed=False,
                reasons=("missing_golden_evaluation",),
            ),
            None,
            env,
        )
    measured_env = compute_memory_and_latency_envelope(
        model,
        spec,
        fertility_override=obs.measured_fertility_k,
        reasoning_override=obs.mean_reasoning_tokens,
    )
    econ = compute_cpca(model, spec, obs, measured_env)
    reasons: List[str] = []
    if econ.severe_failure_rate > spec.max_severe_failure_rate:
        reasons.append(
            f"severe_failure_veto:{econ.severe_failure_rate:.4f}>{spec.max_severe_failure_rate:.4f}"
        )
    if econ.quality_rate < spec.min_quality_rate:
        reasons.append(
            f"quality_below_floor:{econ.quality_rate:.4f}<{spec.min_quality_rate:.4f}"
        )
    if econ.wilson_lower_95 < spec.min_wilson_lower_bound:
        reasons.append(
            f"wilson_ci_below_floor:{econ.wilson_lower_95:.4f}<{spec.min_wilson_lower_bound:.4f}"
        )
    return (
        StageVerdict(
            stage=4,
            stage_name="Golden-Set Quality & Veto",
            passed=len(reasons) == 0,
            reasons=tuple(reasons),
        ),
        econ,
        measured_env,
    )


def _evaluate_stage5(model: CandidateModel, spec: WorkloadSpec) -> StageVerdict:
    """Stage 5: Operational readiness, artefact pinning & shadow verification."""
    reasons: List[str] = []
    obs = spec.evals.get(model.model_id)
    if not model.weights_sha256_pinned:
        reasons.append("weights_hash_unpinned")
    if not model.tokenizer_pinned:
        reasons.append("tokenizer_unpinned")
    if not model.profile_lint_passed:
        reasons.append("generation_profile_lint_failed")
    if model.standby_exit_days > spec.max_exit_days:
        reasons.append(
            f"exit_time_breach:{model.standby_exit_days}d>{spec.max_exit_days}d"
        )
    if model.shadow_divergence_pct > spec.max_shadow_divergence_pct:
        reasons.append(
            f"shadow_divergence_high:{model.shadow_divergence_pct:.2f}%>{spec.max_shadow_divergence_pct:.2f}%"
        )
    if obs is None or not obs.shadow_verified:
        reasons.append("shadow_mode_unverified")
    return StageVerdict(
        stage=5,
        stage_name="Operational Readiness & Shadow Mode",
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def run_selection_funnel(
    candidates: List[CandidateModel],
    spec: WorkloadSpec,
) -> FunnelResult:
    """Execute the complete 5-stage non-compensatory selection funnel."""
    from shlh.funnel.pareto import compute_pareto_frontier

    traces: List[CandidateFunnelTrace] = []
    stage_survivors: Dict[int, int] = {0: len(candidates), 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    elim_reasons: Dict[int, Dict[str, int]] = {1: {}, 2: {}, 3: {}, 4: {}, 5: {}}

    for model in candidates:
        trace = CandidateFunnelTrace(model=model)

        # Stage 1
        v1 = _evaluate_stage1(model, spec)
        trace.verdicts.append(v1)
        if not v1.passed:
            trace.eliminated_at_stage = 1
            for r in v1.reasons:
                key = r.split(":")[0]
                elim_reasons[1][key] = elim_reasons[1].get(key, 0) + 1
            traces.append(trace)
            continue
        stage_survivors[1] += 1

        # Stage 2
        v2 = _evaluate_stage2(model, spec)
        trace.verdicts.append(v2)
        if not v2.passed:
            trace.eliminated_at_stage = 2
            for r in v2.reasons:
                key = r.split(":")[0]
                elim_reasons[2][key] = elim_reasons[2].get(key, 0) + 1
            traces.append(trace)
            continue
        stage_survivors[2] += 1

        # Stage 3
        v3, env = _evaluate_stage3(model, spec)
        trace.memory_envelope = env
        trace.verdicts.append(v3)
        if not v3.passed:
            trace.eliminated_at_stage = 3
            for r in v3.reasons:
                key = r.split(":")[0]
                elim_reasons[3][key] = elim_reasons[3].get(key, 0) + 1
            traces.append(trace)
            continue
        stage_survivors[3] += 1

        # Stage 4
        v4, econ, measured_env = _evaluate_stage4(model, spec, env)
        trace.memory_envelope = measured_env
        trace.economics = econ
        trace.verdicts.append(v4)
        if not v4.passed:
            trace.eliminated_at_stage = 4
            for r in v4.reasons:
                key = r.split(":")[0]
                elim_reasons[4][key] = elim_reasons[4].get(key, 0) + 1
            traces.append(trace)
            continue
        stage_survivors[4] += 1

        # Stage 5
        v5 = _evaluate_stage5(model, spec)
        trace.verdicts.append(v5)
        if not v5.passed:
            trace.eliminated_at_stage = 5
            for r in v5.reasons:
                key = r.split(":")[0]
                elim_reasons[5][key] = elim_reasons[5].get(key, 0) + 1
            traces.append(trace)
            continue
        stage_survivors[5] += 1
        traces.append(trace)

    # Compute Pareto frontier over Stage 4+ survivors (all passed quality + veto)
    stage4_survivors = [
        t for t in traces if t.eliminated_at_stage is None or t.eliminated_at_stage == 5
    ]
    frontier_ids, dominance_map = compute_pareto_frontier(stage4_survivors)
    for t in stage4_survivors:
        t.is_pareto_optimal = t.model.model_id in frontier_ids
        t.dominated_by = dominance_map.get(t.model.model_id, [])

    # Rank Stage 5 survivors: Pareto-optimal first, then lowest CPCA, then highest quality
    stage5_survivors = [t for t in traces if t.eliminated_at_stage is None]
    stage5_survivors.sort(
        key=lambda t: (
            0 if t.is_pareto_optimal else 1,
            t.economics.cpca_usd if t.economics else 1e9,
            -(t.economics.quality_rate if t.economics else 0.0),
            t.memory_envelope.e2e_ms_p95 if t.memory_envelope else 1e9,
        )
    )

    shortlist = stage5_survivors[: spec.shortlist_size]
    for idx, t in enumerate(shortlist, start=1):
        t.promoted_rank = idx

    shortlist_ids = [t.model.model_id for t in shortlist]
    winner_id = shortlist_ids[0] if shortlist_ids else None

    return FunnelResult(
        workload=spec,
        total_candidates=len(candidates),
        stage_survivor_counts=stage_survivors,
        stage_elimination_reasons=elim_reasons,
        traces=traces,
        pareto_frontier_ids=frontier_ids,
        shortlist_ids=shortlist_ids,
        promoted_winner_id=winner_id,
    )
