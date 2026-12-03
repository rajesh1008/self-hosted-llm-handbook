"""Framework 7 (The Model Size Ladder): tier definitions, hardware fit, and encoder-vs-decoder physics.

Defines the five operational rungs of the Size Ladder—Tier 0 (Specialised Encoder),
Tier 1 (Small Language Model, ~1B–9B), Tier 2 (Medium Open-Weight, ~14B–35B dense
or active-3B–4B MoE), Tier 3 (Large Open-Weight, ~70B–120B+), and Tier 4 (Frontier
Fallback)—by measured task capability, latency envelope, hardware footprint
(strictly distinguishing decimal GB from binary GiB and bits from bytes), and
cost per correct answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from shlh.sizeladder.economics import (
    CascadeResult,
    SingleTierResult,
    compute_cascade_economics,
    compute_cost_per_correct,
)

GIB_BYTES = 1024 ** 3  # 1,073,741,824 bytes (binary GiB)
GB_BYTES = 1000 ** 3  # 1,000,000,000 bytes (decimal GB)


class LadderTier(str, Enum):
    """Canonical rungs of Framework 7 — The Model Size Ladder."""

    TIER_0_ENCODER = "Tier 0: Specialised Encoder"
    TIER_1_SLM = "Tier 1: Small Language Model (1B-9B)"
    TIER_2_MEDIUM = "Tier 2: Medium Open-Weight (14B-35B / MoE)"
    TIER_3_LARGE = "Tier 3: Large Open-Weight (70B-120B+)"
    TIER_4_FRONTIER = "Tier 4: Frontier Fallback"


@dataclass(frozen=True)
class HardwareTarget:
    """Physical inference hardware envelope with explicit decimal GB and binary GiB."""

    name: str
    total_memory_gb: float  # decimal GB (as marketed on datasheets)
    usable_memory_gb: float  # decimal GB available for weights + KV cache + runtime
    memory_bandwidth_gb_s: float  # sustained effective bandwidth (GB/s)
    compute_tflops_fp8: float  # effective sustained TFLOP/s (or FP16 on Apple Silicon)
    hourly_cost_usd: float  # amortised or rented USD/hr for full target
    accelerator_count: int = 1
    air_gap_capable: bool = True

    @property
    def total_memory_gib(self) -> float:
        return self.total_memory_gb * GB_BYTES / GIB_BYTES

    @property
    def usable_memory_gib(self) -> float:
        return self.usable_memory_gb * GB_BYTES / GIB_BYTES


@dataclass(frozen=True)
class ModelProfile:
    """Architectural and quantisation profile of a candidate model on the ladder."""

    name: str
    tier: LadderTier
    total_params_b: float  # billions of total parameters
    active_params_b: float  # billions of active parameters per token (equals total for dense)
    weight_bits: float  # nominal bit-width per parameter (4.0, 8.0, 16.0)
    quant_overhead_ratio: float  # scales/zeros/metadata overhead (e.g. 0.12 for 4-bit g64)
    kv_bytes_per_token: int  # total KV cache bytes per token across all attention layers (0 for encoder)
    is_encoder_only: bool = False
    osi_licensed: bool = True
    supports_vision: bool = False
    max_context_tokens: int = 32_768
    runtime_overhead_gb: float = 1.0  # CUDA / Metal workspace + activation scratchpad

    def weights_gb(self) -> float:
        """Weight storage in decimal GB (bytes = params * bits / 8 * (1 + overhead))."""
        bytes_per_param = (self.weight_bits / 8.0) * (1.0 + self.quant_overhead_ratio)
        return self.total_params_b * bytes_per_param  # 10^9 params * bytes / 10^9 = GB

    def weights_gib(self) -> float:
        """Weight storage in binary GiB."""
        return self.weights_gb() * GB_BYTES / GIB_BYTES

    def kv_cache_gb(self, context_tokens: int, concurrency: int = 1) -> float:
        """KV cache footprint in decimal GB for `concurrency` active sequences."""
        if self.is_encoder_only or self.kv_bytes_per_token == 0:
            return 0.0
        return (self.kv_bytes_per_token * context_tokens * concurrency) / GB_BYTES


@dataclass(frozen=True)
class HardwareFitReport:
    """Explicit memory-fit and latency-envelope report for a (model, hardware) pair."""

    model_name: str
    hardware_name: str
    fits: bool
    weights_gb: float
    weights_gib: float
    kv_cache_gb: float
    total_required_gb: float
    total_required_gib: float
    usable_gb: float
    usable_gib: float
    headroom_gb: float
    max_concurrent_sequences: int
    est_prefill_ms: float
    est_decode_tok_s: float
    est_e2e_latency_ms: float
    reason: str


def check_hardware_fit(
    model: ModelProfile,
    hardware: HardwareTarget,
    prompt_tokens: int,
    output_tokens: int,
    concurrency: int = 1,
    compute_efficiency: float = 0.45,
    bandwidth_efficiency: float = 0.72,
) -> HardwareFitReport:
    """Check whether `model` fits on `hardware` at given context and concurrency.

    Always states context length and concurrency (Aldermoor Chapter 8 rule),
    distinguishes decimal GB vs binary GiB, and estimates prefill + decode latency
    from first-principles compute/bandwidth ceilings.
    """
    if prompt_tokens < 0 or output_tokens < 0 or concurrency < 1:
        raise ValueError("prompt_tokens >= 0, output_tokens >= 0, concurrency >= 1 required.")

    w_gb = model.weights_gb()
    w_gib = model.weights_gib()
    ctx = prompt_tokens + output_tokens
    kv_one = model.kv_cache_gb(ctx, concurrency=1)
    kv_total = kv_one * concurrency
    req_gb = w_gb + kv_total + model.runtime_overhead_gb
    req_gib = req_gb * GB_BYTES / GIB_BYTES
    headroom = hardware.usable_memory_gb - req_gb
    fits = (headroom >= 0.0) and (ctx <= model.max_context_tokens)

    avail_for_kv = hardware.usable_memory_gb - w_gb - model.runtime_overhead_gb
    if avail_for_kv < 0.0:
        max_conc = 0
    elif kv_one == 0.0:
        # Encoders are activation-bounded, not KV-cache-bounded; model batch capacity conservatively.
        max_conc = max(1, int(avail_for_kv / 0.08))
    else:
        max_conc = int(avail_for_kv // kv_one)

    # First-principles prefill time: 2 * active_params * prompt_tokens / achieved_FLOPs
    # Note: for an encoder, bidirectional attention is one forward pass of 2 * N * L FLOPs.
    achieved_flops = hardware.compute_tflops_fp8 * 1e12 * compute_efficiency
    prefill_flops = 2.0 * (model.active_params_b * 1e9) * max(1, prompt_tokens)
    est_prefill_ms = (prefill_flops / achieved_flops) * 1000.0

    # Decode speed: memory-bandwidth bound reading active weights + active KV cache per token
    if model.is_encoder_only or output_tokens == 0:
        est_decode_tok_s = 0.0
        est_decode_ms = 0.0
    else:
        active_bytes_per_step_gb = (
            model.active_params_b * (model.weight_bits / 8.0) * (1.0 + model.quant_overhead_ratio)
        ) + kv_one
        eff_bw = hardware.memory_bandwidth_gb_s * bandwidth_efficiency
        est_decode_tok_s = eff_bw / max(1e-6, active_bytes_per_step_gb)
        est_decode_ms = (output_tokens / est_decode_tok_s) * 1000.0

    e2e_ms = est_prefill_ms + est_decode_ms

    if ctx > model.max_context_tokens:
        reason = f"context {ctx} exceeds max_context_tokens {model.max_context_tokens}"
    elif headroom < 0.0:
        reason = (
            f"needs {req_gb:.2f} GB ({req_gib:.2f} GiB) at ctx={ctx}, conc={concurrency} "
            f"vs usable {hardware.usable_memory_gb:.2f} GB ({hardware.usable_memory_gib:.2f} GiB)"
        )
    else:
        reason = (
            f"fits with {headroom:.2f} GB headroom at ctx={ctx}, conc={concurrency} "
            f"(max concurrency {max_conc})"
        )

    return HardwareFitReport(
        model_name=model.name,
        hardware_name=hardware.name,
        fits=fits,
        weights_gb=w_gb,
        weights_gib=w_gib,
        kv_cache_gb=kv_total,
        total_required_gb=req_gb,
        total_required_gib=req_gib,
        usable_gb=hardware.usable_memory_gb,
        usable_gib=hardware.usable_memory_gib,
        headroom_gb=headroom,
        max_concurrent_sequences=max_conc,
        est_prefill_ms=est_prefill_ms,
        est_decode_tok_s=est_decode_tok_s,
        est_e2e_latency_ms=e2e_ms,
        reason=reason,
    )


@dataclass(frozen=True)
class CandidateTierOption:
    """Measured or modelled candidate tier for a specific workload."""

    tier: LadderTier
    model_name: str
    hardware_name: str
    c_call_usd: float
    p_pass: float
    p95_latency_ms: float
    osi_licensed: bool = True
    sovereignty_compliant: bool = True
    supports_required_modality: bool = True
    hardware_fits: bool = True
    golden_set_verified: bool = True


@dataclass(frozen=True)
class WorkloadSpec:
    """Enterprise workload specification for Framework 7 tier classification."""

    name: str
    monthly_calls: int
    c_error_usd: float
    p95_latency_slo_ms: float
    min_acceptable_accuracy: float
    require_osi_only: bool = False
    require_sovereignty: bool = True
    reasoning_hops: int = 1
    output_ambiguity_score: float = 0.2  # 0 = closed taxonomy/schema, 1 = open synthesis
    context_synthesis_tokens: int = 2_000
    agentic_steps: int = 1
    baseline_monthly_spend_usd: float = 0.0


@dataclass(frozen=True)
class SLMCollapseDiagnostic:
    """Structured risk assessment of where Small Language Models collapse."""

    workload_name: str
    risk_score: float  # 0 to 100
    risk_band: str  # "LOW", "MODERATE", "HIGH", "COLLAPSE"
    dominant_failure_driver: str
    slm_standalone_allowed: bool
    notes: Tuple[str, ...]


def diagnose_slm_collapse_risk(workload: WorkloadSpec) -> SLMCollapseDiagnostic:
    """Score five structural dimensions that separate SLM sweet spots from SLM collapse.

    Dimensions:
      1. Multi-hop reasoning depth (hops >= 3 degrades 1B-9B SLMs sharply)
      2. Output ambiguity / open-ended synthesis (0 = fixed schema, 1 = legal/strategic prose)
      3. Long-context cross-document synthesis span (> 8k tokens)
      4. Long-horizon agentic recovery (multi-step error compounding p^T)
      5. Error consequence severity C_error (high C_error magnifies tiny accuracy gaps)
    """
    hop_score = min(25.0, max(0.0, (workload.reasoning_hops - 1) * 8.5))
    amb_score = min(25.0, max(0.0, workload.output_ambiguity_score * 25.0))
    ctx_score = min(20.0, max(0.0, ((workload.context_synthesis_tokens - 4_000) / 30_000.0) * 20.0))
    agent_score = min(15.0, max(0.0, (workload.agentic_steps - 1) * 1.5))
    if workload.c_error_usd <= 2.0:
        err_score = 2.0
    elif workload.c_error_usd <= 15.0:
        err_score = 7.0
    elif workload.c_error_usd <= 50.0:
        err_score = 11.0
    else:
        err_score = 15.0

    components = {
        "multi_hop_reasoning": hop_score,
        "output_ambiguity": amb_score,
        "long_context_synthesis": ctx_score,
        "agentic_horizon": agent_score,
        "error_consequence": err_score,
    }
    total = sum(components.values())
    dominant = max(components, key=components.get)  # type: ignore[arg-type]

    notes: List[str] = []
    if workload.reasoning_hops >= 3:
        notes.append(f"{workload.reasoning_hops}-hop reasoning exceeds 1B-9B SLM reliability boundary")
    if workload.output_ambiguity_score >= 0.65:
        notes.append("High open-ended synthesis ambiguity prevents deterministic schema verification")
    if workload.context_synthesis_tokens >= 12_000:
        notes.append(f"{workload.context_synthesis_tokens:,}-token synthesis risks mid-context omission on SLMs")
    if workload.agentic_steps >= 6:
        notes.append(
            f"{workload.agentic_steps}-step agent horizon compounds per-step SLM errors exponentially (p^T)"
        )
    if workload.c_error_usd >= 50.0:
        notes.append(f"High error consequence (USD {workload.c_error_usd:.2f}) penalises every 1% accuracy gap heavily")
    if not notes:
        notes.append("Bounded schema/classification scope well inside SLM/encoder sweet spot")

    if total < 25.0:
        band = "LOW"
        allowed = True
    elif total < 45.0:
        band = "MODERATE"
        allowed = True
    elif total < 65.0:
        band = "HIGH"
        allowed = False
    else:
        band = "COLLAPSE"
        allowed = False

    return SLMCollapseDiagnostic(
        workload_name=workload.name,
        risk_score=round(total, 2),
        risk_band=band,
        dominant_failure_driver=dominant,
        slm_standalone_allowed=allowed,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class LadderDecision:
    """Framework 7 selection outcome for one workload."""

    workload_name: str
    selected_tier: str
    selected_model: str
    selected_hardware: str
    is_cascade: bool
    c_correct_usd: float
    c_call_effective_usd: float
    effective_p_pass: float
    p95_latency_ms: float
    monthly_direct_compute_usd: float
    monthly_total_risk_adjusted_usd: float
    collapse_diagnostic: SLMCollapseDiagnostic
    evaluated_candidates: Tuple[Dict[str, object], ...]
    rejected_candidates: Tuple[Dict[str, str], ...]


def classify_workload_tier(
    workload: WorkloadSpec,
    candidates: List[CandidateTierOption],
    cascade_options: Optional[List[Tuple[CascadeResult, str, str, bool, bool]]] = None,
) -> LadderDecision:
    """Apply Framework 7: enforce hard gates first, then minimise C_correct.

    `cascade_options` is an optional list of:
        (CascadeResult, label_tier, hardware_label, osi_ok, sovereignty_ok)
    """
    diag = diagnose_slm_collapse_risk(workload)
    eligible: List[Dict[str, object]] = []
    rejected: List[Dict[str, str]] = []

    for cand in candidates:
        reasons: List[str] = []
        if not cand.supports_required_modality:
            reasons.append("fails modality gate")
        if workload.require_osi_only and not cand.osi_licensed:
            reasons.append("fails OSI-only licence gate")
        if workload.require_sovereignty and not cand.sovereignty_compliant:
            reasons.append("fails sovereignty/residency gate")
        if not cand.hardware_fits:
            reasons.append("fails hardware memory-fit gate")
        if cand.p95_latency_ms > workload.p95_latency_slo_ms:
            reasons.append(
                f"p95 latency {cand.p95_latency_ms:.0f} ms > SLO {workload.p95_latency_slo_ms:.0f} ms"
            )
        if cand.p_pass < workload.min_acceptable_accuracy:
            reasons.append(
                f"accuracy {cand.p_pass:.3f} < floor {workload.min_acceptable_accuracy:.3f}"
            )

        econ: SingleTierResult = compute_cost_per_correct(
            cand.c_call_usd, cand.p_pass, workload.c_error_usd
        )
        if reasons:
            rejected.append(
                {
                    "tier": cand.tier.value,
                    "model": cand.model_name,
                    "c_correct_usd": f"{econ.c_correct_usd:.6f}",
                    "reason": "; ".join(reasons),
                }
            )
            continue

        eligible.append(
            {
                "tier": cand.tier.value,
                "model": cand.model_name,
                "hardware": cand.hardware_name,
                "is_cascade": False,
                "c_call_effective_usd": round(cand.c_call_usd, 6),
                "p_pass": round(cand.p_pass, 5),
                "p95_latency_ms": round(cand.p95_latency_ms, 1),
                "c_correct_usd": round(econ.c_correct_usd, 6),
                "compute_component_usd": round(econ.compute_component_usd, 6),
                "error_component_usd": round(econ.error_component_usd, 6),
                "monthly_direct_usd": round(cand.c_call_usd * workload.monthly_calls, 2),
                "monthly_risk_adjusted_usd": round(
                    econ.expected_cost_per_attempt_usd * workload.monthly_calls, 2
                ),
            }
        )

    if cascade_options:
        for casc, label_tier, hw_label, osi_ok, sov_ok in cascade_options:
            reasons = []
            if workload.require_osi_only and not osi_ok:
                reasons.append("cascade fails OSI-only licence gate")
            if workload.require_sovereignty and not sov_ok:
                reasons.append("cascade fails sovereignty gate")
            if casc.p95_latency_ms > workload.p95_latency_slo_ms:
                reasons.append(
                    f"cascade p95 {casc.p95_latency_ms:.0f} ms > SLO {workload.p95_latency_slo_ms:.0f} ms"
                )
            if casc.p_pass_cascade < workload.min_acceptable_accuracy:
                reasons.append(
                    f"cascade accuracy {casc.p_pass_cascade:.3f} < floor {workload.min_acceptable_accuracy:.3f}"
                )
            if reasons:
                rejected.append(
                    {
                        "tier": label_tier,
                        "model": f"{casc.tier1_name} -> {casc.tier2_name}",
                        "c_correct_usd": f"{casc.c_correct_usd:.6f}",
                        "reason": "; ".join(reasons),
                    }
                )
                continue

            eligible.append(
                {
                    "tier": label_tier,
                    "model": f"{casc.tier1_name} -> {casc.tier2_name}",
                    "hardware": hw_label,
                    "is_cascade": True,
                    "escalation_rate": round(casc.escalation_rate, 4),
                    "c_call_effective_usd": round(casc.direct_cost_per_attempt_usd, 6),
                    "p_pass": round(casc.p_pass_cascade, 5),
                    "p95_latency_ms": round(casc.p95_latency_ms, 1),
                    "c_correct_usd": round(casc.c_correct_usd, 6),
                    "compute_component_usd": round(
                        casc.direct_cost_per_attempt_usd / casc.p_pass_cascade, 6
                    ),
                    "error_component_usd": round(
                        casc.error_cost_per_attempt_usd / casc.p_pass_cascade, 6
                    ),
                    "monthly_direct_usd": round(
                        casc.direct_cost_per_attempt_usd * workload.monthly_calls, 2
                    ),
                    "monthly_risk_adjusted_usd": round(
                        (casc.direct_cost_per_attempt_usd + casc.error_cost_per_attempt_usd)
                        * workload.monthly_calls,
                        2,
                    ),
                }
            )

    if not eligible:
        raise ValueError(
            f"No eligible candidate passed hard gates for workload '{workload.name}': {rejected}"
        )

    eligible.sort(key=lambda row: (float(row["c_correct_usd"]), float(row["p95_latency_ms"])))
    best = eligible[0]

    return LadderDecision(
        workload_name=workload.name,
        selected_tier=str(best["tier"]),
        selected_model=str(best["model"]),
        selected_hardware=str(best["hardware"]),
        is_cascade=bool(best["is_cascade"]),
        c_correct_usd=float(best["c_correct_usd"]),
        c_call_effective_usd=float(best["c_call_effective_usd"]),
        effective_p_pass=float(best["p_pass"]),
        p95_latency_ms=float(best["p95_latency_ms"]),
        monthly_direct_compute_usd=float(best["monthly_direct_usd"]),
        monthly_total_risk_adjusted_usd=float(best["monthly_risk_adjusted_usd"]),
        collapse_diagnostic=diag,
        evaluated_candidates=tuple(eligible),
        rejected_candidates=tuple(rejected),
    )


@dataclass(frozen=True)
class EncoderVsDecoderOption:
    """Specification for comparing an encoder classifier against SLM/decoder LLMs."""

    name: str
    architecture: str  # "encoder" or "decoder"
    params_b: float
    weight_bits: float
    input_tokens: int
    output_tokens: int  # 0 for encoder classification head
    p_pass: float
    ece_calibration_error: float  # Expected Calibration Error (lower is better)
    p95_latency_ms: float
    throughput_docs_per_s_per_gpu: float
    gpu_hourly_usd: float
    c_error_usd: float
    vram_gb: float
    supports_zero_shot_new_labels: bool
    supports_free_text_rationale: bool


@dataclass(frozen=True)
class EncoderVsDecoderComparison:
    """Quantitative comparison table row for encoder vs decoder evaluation."""

    name: str
    architecture: str
    params_b: float
    flops_per_doc_gflops: float
    vram_gb: float
    vram_gib: float
    throughput_docs_per_s: float
    p95_latency_ms: float
    p_pass: float
    ece_calibration_error: float
    c_call_usd: float
    c_correct_usd: float
    speedup_vs_70b_decoder: float
    cost_advantage_vs_70b_decoder: float


def compare_encoder_vs_decoder(
    options: List[EncoderVsDecoderOption],
    utilisation_ceiling: float = 0.78,
) -> List[EncoderVsDecoderComparison]:
    """Compare dedicated encoders against SLM and Large decoders from first principles.

    Computes exact forward-pass FLOPs (encoder = 2 * N * L_in, decoder = 2 * N * (L_in + L_out)),
    SLO-bounded GPU cost per document (gpu_hourly_usd / (3600 * throughput * rho_max)),
    and C_correct.
    """
    if not options:
        raise ValueError("options list must be non-empty.")
    if not (0.0 < utilisation_ceiling <= 1.0):
        raise ValueError("utilisation_ceiling must lie in (0, 1].")

    # Identify largest decoder as reference baseline for relative speedup/cost ratios
    ref = max(options, key=lambda o: o.params_b)
    ref_call = ref.gpu_hourly_usd / (3600.0 * ref.throughput_docs_per_s_per_gpu * utilisation_ceiling)
    ref_cc = compute_cost_per_correct(ref_call, ref.p_pass, ref.c_error_usd).c_correct_usd

    results: List[EncoderVsDecoderComparison] = []
    for opt in options:
        eff_tps = opt.throughput_docs_per_s_per_gpu * utilisation_ceiling
        c_call = opt.gpu_hourly_usd / (3600.0 * eff_tps)
        cc = compute_cost_per_correct(c_call, opt.p_pass, opt.c_error_usd).c_correct_usd
        total_toks = opt.input_tokens + (0 if opt.architecture == "encoder" else opt.output_tokens)
        gflops = 2.0 * opt.params_b * total_toks  # (10^9 * tokens) / 10^9 = GFLOPs
        results.append(
            EncoderVsDecoderComparison(
                name=opt.name,
                architecture=opt.architecture,
                params_b=opt.params_b,
                flops_per_doc_gflops=round(gflops, 2),
                vram_gb=opt.vram_gb,
                vram_gib=round(opt.vram_gb * GB_BYTES / GIB_BYTES, 2),
                throughput_docs_per_s=opt.throughput_docs_per_s_per_gpu,
                p95_latency_ms=opt.p95_latency_ms,
                p_pass=opt.p_pass,
                ece_calibration_error=opt.ece_calibration_error,
                c_call_usd=round(c_call, 7),
                c_correct_usd=round(cc, 6),
                speedup_vs_70b_decoder=round(opt.throughput_docs_per_s_per_gpu / ref.throughput_docs_per_s_per_gpu, 2),
                cost_advantage_vs_70b_decoder=round(ref_cc / cc, 2) if cc > 0 else 0.0,
            )
        )
    return results
