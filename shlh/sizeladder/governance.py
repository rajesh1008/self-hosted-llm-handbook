"""Tier promotion/demotion governance engine and running-case scenarios.

Implements statistical promotion and demotion gates (Wilson score bounds,
two-proportion non-inferiority sample-size power checks, hysteresis margins,
and cooldown windows) plus complete synthetic scenarios for:
  1. Saffron Ledger Services (all 7 workloads mapped onto Framework 7)
  2. Nilgiri Labs (24 GB MacBook vs 128 GB desk-side box & IQ4_XS regression catch)
  3. Aldermoor Health Data GmbH (clinical coding hints: encoder vs SLM vs 70B+ decoder)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple

from shlh.sizeladder.economics import (
    TokenPriceCard,
    breakeven_accuracy_for_cheap_tier,
    breakeven_error_cost,
    compute_cascade_economics,
    compute_cost_per_correct,
    compute_retry_chain,
)
from shlh.sizeladder.ladder import (
    CandidateTierOption,
    EncoderVsDecoderOption,
    HardwareTarget,
    LadderTier,
    ModelProfile,
    WorkloadSpec,
    check_hardware_fit,
    classify_workload_tier,
    compare_encoder_vs_decoder,
)

INR_PER_USD = 90.0  # Case-ledger planning exchange rate (synthetic assumption)


@dataclass(frozen=True)
class TransitionPolicy:
    """Governance thresholds for promoting up or demoting down the Size Ladder."""

    min_c_correct_improvement_ratio: float = 0.15  # >= 15% savings required to demote (hysteresis)
    max_accuracy_drop_tolerable: float = 0.015  # max 1.5 percentage-point drop at 95% confidence
    confidence_z: float = 1.96  # two-sided 95% / one-sided 97.5%
    power_z: float = 0.8416  # 80% statistical power
    max_cascade_escalation_rate: float = 0.25  # promote tier-1 if escalation > 25%
    min_cooldown_days: int = 14  # prevent tier oscillation
    consecutive_breach_windows_to_promote: int = 3


@dataclass(frozen=True)
class TransitionDecision:
    """Auditable outcome of a promotion or demotion gate evaluation."""

    workload_name: str
    direction: str  # "DEMOTE", "PROMOTE", or "HOLD"
    from_tier: str
    to_tier: str
    approved: bool
    required_golden_samples: int
    observed_golden_samples: int
    current_c_correct_usd: float
    candidate_c_correct_usd: float
    c_correct_savings_ratio: float
    accuracy_drop_ucl: float
    reasons: Tuple[str, ...]


def wilson_interval(passes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Return exact Wilson score confidence interval (lower, upper) for a binomial rate."""
    if total <= 0:
        raise ValueError("total must be > 0.")
    if not (0 <= passes <= total):
        raise ValueError("passes must lie in [0, total].")
    p_hat = passes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p_hat + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def required_non_inferiority_samples(
    p_incumbent: float,
    margin_delta: float,
    z_alpha: float = 1.96,
    z_beta: float = 0.8416,
) -> int:
    """Minimum paired golden-set size to bound a drop <= margin_delta with 80% power.

    Using standard two-proportion variance approximation:
        n >= (z_alpha + z_beta)^2 * 2 * p * (1 - p) / delta^2
    """
    if not (0.0 < p_incumbent < 1.0):
        raise ValueError("p_incumbent must lie strictly in (0, 1).")
    if margin_delta <= 0.0:
        raise ValueError("margin_delta must be > 0.")
    n_exact = ((z_alpha + z_beta) ** 2) * 2.0 * p_incumbent * (1.0 - p_incumbent) / (margin_delta ** 2)
    return int(math.ceil(n_exact))


def evaluate_demotion(
    workload_name: str,
    from_tier: str,
    to_tier: str,
    incumbent_c_call: float,
    incumbent_p_pass: float,
    candidate_c_call: float,
    candidate_passes: int,
    golden_set_size: int,
    c_error_usd: float,
    candidate_p95_latency_ms: float,
    latency_slo_ms: float,
    days_since_last_change: int,
    licence_and_sovereignty_ok: bool,
    policy: TransitionPolicy = TransitionPolicy(),
) -> TransitionDecision:
    """Decide whether a workload may safely demote to a smaller, cheaper tier."""
    if golden_set_size <= 0:
        raise ValueError("golden_set_size must be positive.")
    p_cand = candidate_passes / golden_set_size
    inc_res = compute_cost_per_correct(incumbent_c_call, incumbent_p_pass, c_error_usd)
    cand_res = compute_cost_per_correct(candidate_c_call, max(1e-6, p_cand), c_error_usd)

    # Upper confidence limit on accuracy drop (incumbent - candidate)
    se_diff = math.sqrt(
        (incumbent_p_pass * (1.0 - incumbent_p_pass) / golden_set_size)
        + (p_cand * (1.0 - p_cand) / golden_set_size)
    )
    drop_point = incumbent_p_pass - p_cand
    drop_ucl = drop_point + policy.confidence_z * se_diff

    # Also check economic break-even delta: how small an accuracy drop would erase the cost saving?
    p_be = breakeven_accuracy_for_cheap_tier(
        candidate_c_call, incumbent_c_call, incumbent_p_pass, c_error_usd
    )
    econ_tolerable_drop = max(1e-4, incumbent_p_pass - p_be)
    effective_margin = min(policy.max_accuracy_drop_tolerable, econ_tolerable_drop)
    n_req = required_non_inferiority_samples(
        incumbent_p_pass, effective_margin, policy.confidence_z, policy.power_z
    )

    savings_ratio = (
        (inc_res.c_correct_usd - cand_res.c_correct_usd) / inc_res.c_correct_usd
        if inc_res.c_correct_usd > 0
        else 0.0
    )

    failures: List[str] = []
    if not licence_and_sovereignty_ok:
        failures.append("candidate fails OSI/licence or sovereignty gate")
    if days_since_last_change < policy.min_cooldown_days:
        failures.append(
            f"cooldown active ({days_since_last_change}d < {policy.min_cooldown_days}d)"
        )
    if candidate_p95_latency_ms > latency_slo_ms:
        failures.append(
            f"p95 latency {candidate_p95_latency_ms:.0f} ms > SLO {latency_slo_ms:.0f} ms"
        )
    if golden_set_size < n_req:
        failures.append(
            f"underpowered golden set ({golden_set_size} < {n_req} needed for {effective_margin*100:.2f} pp margin)"
        )
    if drop_ucl > policy.max_accuracy_drop_tolerable:
        failures.append(
            f"95% UCL accuracy drop {drop_ucl*100:.2f} pp > limit {policy.max_accuracy_drop_tolerable*100:.2f} pp"
        )
    if savings_ratio < policy.min_c_correct_improvement_ratio:
        failures.append(
            f"C_correct saving {savings_ratio*100:.1f}% < hysteresis floor {policy.min_c_correct_improvement_ratio*100:.1f}%"
        )

    approved = len(failures) == 0
    reasons = (
        ("All demotion gates passed: verified accuracy, power, latency, sovereignty, and >=15% C_correct saving",)
        if approved
        else tuple(failures)
    )
    return TransitionDecision(
        workload_name=workload_name,
        direction="DEMOTE" if approved else "HOLD",
        from_tier=from_tier,
        to_tier=to_tier,
        approved=approved,
        required_golden_samples=n_req,
        observed_golden_samples=golden_set_size,
        current_c_correct_usd=round(inc_res.c_correct_usd, 6),
        candidate_c_correct_usd=round(cand_res.c_correct_usd, 6),
        c_correct_savings_ratio=round(savings_ratio, 4),
        accuracy_drop_ucl=round(drop_ucl, 5),
        reasons=reasons,
    )


def evaluate_promotion(
    workload_name: str,
    from_tier: str,
    to_tier: str,
    current_c_call: float,
    rolling_passes: int,
    rolling_total: int,
    higher_c_call: float,
    higher_p_pass: float,
    c_error_usd: float,
    consecutive_breach_windows: int,
    cascade_escalation_rate: float = 0.0,
    scope_expanded: bool = False,
    policy: TransitionPolicy = TransitionPolicy(),
) -> TransitionDecision:
    """Decide whether telemetry drift, escalation surge, or scope growth forces promotion up."""
    if rolling_total <= 0:
        raise ValueError("rolling_total must be positive.")
    p_roll = rolling_passes / rolling_total
    _, p_roll_ucl = wilson_interval(rolling_passes, rolling_total, policy.confidence_z)
    p_be = breakeven_accuracy_for_cheap_tier(current_c_call, higher_c_call, higher_p_pass, c_error_usd)

    curr_res = compute_cost_per_correct(current_c_call, max(1e-6, p_roll), c_error_usd)
    high_res = compute_cost_per_correct(higher_c_call, higher_p_pass, c_error_usd)
    savings_ratio = (
        (curr_res.c_correct_usd - high_res.c_correct_usd) / curr_res.c_correct_usd
        if curr_res.c_correct_usd > 0
        else 0.0
    )

    triggers: List[str] = []
    if scope_expanded:
        triggers.append("task scope expanded beyond lower-tier capability (e.g. dynamic taxonomy or rationale)")
    if cascade_escalation_rate > policy.max_cascade_escalation_rate and (
        consecutive_breach_windows >= policy.consecutive_breach_windows_to_promote
    ):
        triggers.append(
            f"cascade escalation {cascade_escalation_rate*100:.1f}% > {policy.max_cascade_escalation_rate*100:.1f}% "
            f"for {consecutive_breach_windows} windows"
        )
    if p_roll < p_be and consecutive_breach_windows >= policy.consecutive_breach_windows_to_promote:
        triggers.append(
            f"rolling accuracy {p_roll*100:.2f}% fell below break-even {p_be*100:.2f}% "
            f"(higher tier lowers C_correct by {savings_ratio*100:.1f}%)"
        )
    if p_roll_ucl < p_be:
        triggers.append(
            f"95% Wilson upper bound {p_roll_ucl*100:.2f}% is strictly below economic break-even {p_be*100:.2f}%"
        )

    promote = len(triggers) > 0
    return TransitionDecision(
        workload_name=workload_name,
        direction="PROMOTE" if promote else "HOLD",
        from_tier=from_tier,
        to_tier=to_tier,
        approved=promote,
        required_golden_samples=rolling_total,
        observed_golden_samples=rolling_total,
        current_c_correct_usd=round(curr_res.c_correct_usd, 6),
        candidate_c_correct_usd=round(high_res.c_correct_usd, 6),
        c_correct_savings_ratio=round(savings_ratio, 4),
        accuracy_drop_ucl=round(max(0.0, higher_p_pass - p_roll), 5),
        reasons=tuple(triggers) if promote else ("Current tier remains inside accuracy, escalation, and C_correct guardrails",),
    )


# ---------------------------------------------------------------------------
# Reference hardware catalog and model catalog (aligned with case-ledger.md)
# ---------------------------------------------------------------------------

def default_hardware_catalog() -> Dict[str, HardwareTarget]:
    """Hardware targets matching Saffron Ledger, Nilgiri Labs, and Aldermoor."""
    return {
        "cpu_8core_xeon": HardwareTarget(
            name="CPU 8-core Xeon / Server",
            total_memory_gb=32.0,
            usable_memory_gb=24.0,
            memory_bandwidth_gb_s=75.0,
            compute_tflops_fp8=2.2,
            hourly_cost_usd=0.32,
            accelerator_count=0,
        ),
        "m5_pro_24gb": HardwareTarget(
            name="MacBook Pro M5 Pro 24 GB (Nilgiri)",
            total_memory_gb=24.0,
            usable_memory_gb=12.0,  # Nilgiri 12 GB team rule (24 - 12 GB OS/apps)
            memory_bandwidth_gb_s=307.0,
            compute_tflops_fp8=21.8,
            hourly_cost_usd=0.14,  # amortised workstation
            accelerator_count=1,
        ),
        "m5_pro_48gb": HardwareTarget(
            name="MacBook Pro M5 Pro 48 GB (Saffron std)",
            total_memory_gb=48.0,
            usable_memory_gb=35.0,  # 48 - 6 OS - 6 apps - 1 overhead (Ch 9)
            memory_bandwidth_gb_s=307.0,
            compute_tflops_fp8=21.8,
            hourly_cost_usd=0.22,
            accelerator_count=1,
        ),
        "deskside_128gb": HardwareTarget(
            name="Desk-Side 128 GB Unified Memory (Nilgiri / M5 Max pilot)",
            total_memory_gb=128.0,
            usable_memory_gb=96.0,  # 75% usable per Ch 5 case ledger
            memory_bandwidth_gb_s=546.0,
            compute_tflops_fp8=44.0,
            hourly_cost_usd=0.45,
            accelerator_count=1,
        ),
        "l40s_48gb": HardwareTarget(
            name="1x NVIDIA L40S 48 GB",
            total_memory_gb=48.0,
            usable_memory_gb=44.0,
            memory_bandwidth_gb_s=864.0,
            compute_tflops_fp8=733.0,
            hourly_cost_usd=1.20,
            accelerator_count=1,
        ),
        "h100_80gb": HardwareTarget(
            name="1x NVIDIA H100 80 GB SXM",
            total_memory_gb=80.0,
            usable_memory_gb=72.0,
            memory_bandwidth_gb_s=3350.0,
            compute_tflops_fp8=1979.0,
            hourly_cost_usd=2.85,
            accelerator_count=1,
        ),
        "h100_4gpu_replica": HardwareTarget(
            name="4x NVIDIA H100 80 GB Replica (Aldermoor / Large)",
            total_memory_gb=320.0,
            usable_memory_gb=288.0,
            memory_bandwidth_gb_s=13_400.0,
            compute_tflops_fp8=7916.0,
            hourly_cost_usd=11.40,
            accelerator_count=4,
        ),
    }


def default_model_catalog() -> Dict[str, ModelProfile]:
    """Representative open-weight models spanning Tiers 0 through 3."""
    return {
        "xlm_roberta_large": ModelProfile(
            name="XLM-RoBERTa-Large / ModernBERT-Multilingual (0.56B)",
            tier=LadderTier.TIER_0_ENCODER,
            total_params_b=0.56,
            active_params_b=0.56,
            weight_bits=16.0,
            quant_overhead_ratio=0.05,
            kv_bytes_per_token=0,
            is_encoder_only=True,
            osi_licensed=True,
            max_context_tokens=8_192,
            runtime_overhead_gb=0.40,
        ),
        "slm_8b_q4": ModelProfile(
            name="SLM-8B-Instruct (4-bit Q4_K_M)",
            tier=LadderTier.TIER_1_SLM,
            total_params_b=8.0,
            active_params_b=8.0,
            weight_bits=4.0,
            quant_overhead_ratio=0.18,  # ~4.72 GB weights
            kv_bytes_per_token=131_072,  # 32 layers * 8 kv_heads * 128 * 2 * 2B = 128 KiB/tok
            osi_licensed=True,
            supports_vision=True,
            max_context_tokens=32_768,
            runtime_overhead_gb=0.90,
        ),
        "gemma4_26b_a4b": ModelProfile(
            name="Gemma 4 26B-A4B (4-bit g64)",
            tier=LadderTier.TIER_2_MEDIUM,
            total_params_b=26.0,
            active_params_b=4.0,
            weight_bits=4.0,
            quant_overhead_ratio=0.14,  # ~14.8 GB weights
            kv_bytes_per_token=65_536,  # hybrid sliding+global effective average
            osi_licensed=True,
            supports_vision=True,
            max_context_tokens=131_072,
            runtime_overhead_gb=1.20,
        ),
        "gemma4_31b_fp8": ModelProfile(
            name="Gemma 4 31B (FP8)",
            tier=LadderTier.TIER_2_MEDIUM,
            total_params_b=30.7,  # Ch 5: 30.7 GB weights at FP8
            active_params_b=30.7,
            weight_bits=8.0,
            quant_overhead_ratio=0.0,
            kv_bytes_per_token=59_820,  # Ch 8: 2.662 GB / 44,500 tok
            osi_licensed=True,
            supports_vision=True,
            max_context_tokens=131_072,
            runtime_overhead_gb=1.20,  # leaves 40.1 GB KV -> 15 concurrent 44.5k contracts on 72 GB usable H100
        ),
        "qwen36_35b_a3b": ModelProfile(
            name="Qwen3.6-35B-A3B (4-bit Q4_K_M)",
            tier=LadderTier.TIER_2_MEDIUM,
            total_params_b=35.0,
            active_params_b=3.0,
            weight_bits=4.0,
            quant_overhead_ratio=0.125,  # ~19.69 GB weights (Ch 13)
            kv_bytes_per_token=98_304,
            osi_licensed=True,
            max_context_tokens=131_072,
            runtime_overhead_gb=1.40,
        ),
        "gpt_oss_120b_mxfp4": ModelProfile(
            name="gpt-oss-120b (MXFP4)",
            tier=LadderTier.TIER_3_LARGE,
            total_params_b=120.0,
            active_params_b=12.0,
            weight_bits=4.0,
            quant_overhead_ratio=0.16,  # 69.6 GB weights (Ch 8)
            kv_bytes_per_token=37_018,  # Ch 8: 1.213 GB / 32,768 tok
            osi_licensed=True,
            max_context_tokens=131_072,
            runtime_overhead_gb=0.0,  # 8 GB/GPU runtime already excluded in 288 GB usable (72 GB x 4)
        ),
    }


# ---------------------------------------------------------------------------
# Running Case 1: Saffron Ledger Services — All 7 Workloads on Framework 7
# ---------------------------------------------------------------------------

def run_saffron_size_ladder() -> Dict[str, object]:
    """Map all 7 Saffron Ledger workloads (Oct 2026 baseline USD 68,376) onto Framework 7.

    Returns exact per-workload classifications, monthly direct and error-adjusted
    economics, break-even error costs, and portfolio savings in USD and INR.
    """
    # Exact October 2026 baseline spend from Chapter 1 (04-code/runs/ch01/triage.csv + audio)
    oct_baseline_usd = {
        "invoice_extraction": 6_328.0,
        "tax_notice_triage": 3_381.0,
        "knowledge_assistant": 27_739.0,
        "contract_review": 4_350.0,
        "email_drafting": 803.0,
        "meeting_summaries": 839.0,  # token spend; USD 2,160 audio transcription tracked separately
        "coding_assistant": 22_776.0,
    }
    audio_usd = 2_160.0

    # Price cards aligned with case-ledger.md
    frontier_card = TokenPriceCard("Frontier API", 10.0, 1.0, 50.0)
    mid_api_card = TokenPriceCard("Mid API", 2.0, 0.10, 10.0)
    serverless_large = TokenPriceCard("Large Open-Weight (Serverless)", 0.35, 0.175, 1.35)
    serverless_med = TokenPriceCard("Medium Open-Weight (Self-Hosted/Serverless)", 0.15, 0.05, 0.60)
    self_slm = TokenPriceCard("SLM-8B (Self-Hosted L40S/H100)", 0.06, 0.02, 0.22)

    decisions: List[Dict[str, object]] = []

    # 1. Invoice Extraction (1.2M calls/mo, C_error = USD 0.37)
    w_inv = WorkloadSpec(
        name="invoice_extraction",
        monthly_calls=1_200_000,
        c_error_usd=0.37,
        p95_latency_slo_ms=2_500.0,
        min_acceptable_accuracy=0.93,
        reasoning_hops=1,
        output_ambiguity_score=0.10,
        context_synthesis_tokens=1_800,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["invoice_extraction"],
    )
    c_inv_slm = 0.00055  # 8B vision SLM self-hosted/serverless
    c_inv_med = 0.00110  # Gemma 4 31B / 26B-A4B
    c_inv_front = frontier_card.call_cost_usd(1_800, 600, 0.70, 220, 0)  # USD 0.02522
    casc_inv = compute_cascade_economics(
        tier1_name="SLM-8B-Vision (4-bit)",
        c_call_1=c_inv_slm,
        p_1=0.940,
        latency_1_ms=340.0,
        tier2_name="Gemma 4 31B (FP8)",
        c_call_2=c_inv_med,
        p_2_on_fail=0.915,
        latency_2_ms=890.0,
        c_error_usd=0.37,
        gate_recall_on_fail=0.88,  # deterministic JSON schema + GSTIN/total checksum verifier
        gate_false_escalation=0.02,
        c_gate_usd=0.00001,
        gate_latency_ms=4.0,
        p_2_on_pass=0.995,
    )
    dec_inv = classify_workload_tier(
        w_inv,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Vision (4-bit)", "1x L40S 48 GB", c_inv_slm, 0.940, 340.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 31B (FP8)", "1x H100 80 GB", c_inv_med, 0.972, 890.0),
            CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Frontier Vision API", "Closed API", c_inv_front, 0.980, 1_900.0),
        ],
        cascade_options=[
            (casc_inv, "Cascade: Tier 1 SLM -> Verifier -> Tier 2 Medium", "1x L40S + 1x H100", True, True)
        ],
    )
    decisions.append(asdict(dec_inv))

    # 2. Tax Notice Triage (400k calls/mo, C_error = USD 3.00, 70% EN / 20% HI / 10% MR)
    w_tax = WorkloadSpec(
        name="tax_notice_triage",
        monthly_calls=400_000,
        c_error_usd=3.00,
        p95_latency_slo_ms=1_500.0,
        min_acceptable_accuracy=0.95,
        reasoning_hops=1,
        output_ambiguity_score=0.15,
        context_synthesis_tokens=1_100,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["tax_notice_triage"],
    )
    c_tax_enc = 0.00004  # XLM-RoBERTa-Large on CPU/L40S
    c_tax_slm = self_slm.call_cost_usd(1_100, 500, 0.60, 40, 0)
    c_tax_med = serverless_med.call_cost_usd(1_100, 500, 0.60, 40, 200)  # gpt-oss-20b reasoning low
    c_tax_large = serverless_large.call_cost_usd(1_100, 500, 0.60, 40, 250)  # gpt-oss-120b reasoning low
    casc_tax = compute_cascade_economics(
        tier1_name="XLM-RoBERTa-Large (0.56B)",
        c_call_1=c_tax_enc,
        p_1=0.935,
        latency_1_ms=14.0,
        tier2_name="gpt-oss-120b (Serverless, effort=low)",
        c_call_2=c_tax_large,
        p_2_on_fail=0.930,
        latency_2_ms=780.0,
        c_error_usd=3.00,
        gate_recall_on_fail=0.90,  # entropy / softmax confidence threshold
        gate_false_escalation=0.12,  # conservative threshold escalates ~17.1% total
        c_gate_usd=0.000005,
        gate_latency_ms=1.0,
        p_2_on_pass=0.996,
    )
    dec_tax = classify_workload_tier(
        w_tax,
        candidates=[
            CandidateTierOption(LadderTier.TIER_0_ENCODER, "XLM-RoBERTa-Large (0.56B)", "1x L40S / CPU", c_tax_enc, 0.935, 14.0),
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct (4-bit)", "1x L40S 48 GB", c_tax_slm, 0.954, 180.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "gpt-oss-20b (Serverless)", "1x H100 / Serverless", c_tax_med, 0.976, 520.0),
            CandidateTierOption(LadderTier.TIER_3_LARGE, "gpt-oss-120b (Serverless)", "Serverless H100", c_tax_large, 0.986, 780.0),
        ],
        cascade_options=[
            (casc_tax, "Cascade: Tier 0 Encoder -> Confidence Gate -> Tier 3 Large", "CPU/L40S + Serverless H100", True, True)
        ],
    )
    decisions.append(asdict(dec_tax))

    # 3. Email Drafting (90k calls/mo, C_error = USD 1.50, plus Tier 0 guardrail encoder)
    w_email = WorkloadSpec(
        name="email_drafting",
        monthly_calls=90_000,
        c_error_usd=1.50,
        p95_latency_slo_ms=2_000.0,
        min_acceptable_accuracy=0.92,
        reasoning_hops=1,
        output_ambiguity_score=0.40,
        context_synthesis_tokens=2_500,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["email_drafting"],
    )
    guardrail_enc_cost = 0.00003
    c_em_slm = self_slm.call_cost_usd(2_500, 800, 0.50, 350, 0) + guardrail_enc_cost
    c_em_med = serverless_med.call_cost_usd(2_500, 800, 0.50, 350, 0) + guardrail_enc_cost
    c_em_api = mid_api_card.call_cost_usd(2_500, 800, 0.50, 350, 0) + 0.00006
    dec_email = classify_workload_tier(
        w_email,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct + Tier 0 Guardrail", "1x L40S 48 GB", c_em_slm, 0.932, 420.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 26B-A4B + Tier 0 Guardrail", "1x H100 / M5 Max", c_em_med, 0.974, 740.0),
            CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Mid Commercial API", "Closed API", c_em_api, 0.978, 1_450.0),
        ],
    )
    decisions.append(asdict(dec_email))

    # 4. Meeting Summaries (24k calls/mo, 14k input tokens, C_error = USD 4.00)
    w_meet = WorkloadSpec(
        name="meeting_summaries",
        monthly_calls=24_000,
        c_error_usd=4.00,
        p95_latency_slo_ms=6_000.0,
        min_acceptable_accuracy=0.93,
        reasoning_hops=2,
        output_ambiguity_score=0.55,
        context_synthesis_tokens=14_000,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["meeting_summaries"],
    )
    c_mt_slm = self_slm.call_cost_usd(14_000, 0, 0.0, 700, 0)
    c_mt_med = serverless_med.call_cost_usd(14_000, 0, 0.0, 700, 0)
    c_mt_large = serverless_large.call_cost_usd(14_000, 0, 0.0, 700, 0)
    dec_meet = classify_workload_tier(
        w_meet,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct (4-bit)", "1x L40S 48 GB", c_mt_slm, 0.865, 1_150.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 26B-A4B (4-bit)", "1x H100 / Serverless", c_mt_med, 0.958, 2_100.0),
            CandidateTierOption(LadderTier.TIER_3_LARGE, "gpt-oss-120b (Serverless)", "Serverless H100", c_mt_large, 0.968, 3_400.0),
        ],
    )
    decisions.append(asdict(dec_meet))

    # 5. Knowledge Assistant (180k calls/mo, 9k input, C_error = USD 12.00)
    w_ka = WorkloadSpec(
        name="knowledge_assistant",
        monthly_calls=180_000,
        c_error_usd=12.00,
        p95_latency_slo_ms=4_500.0,
        min_acceptable_accuracy=0.95,
        reasoning_hops=3,
        output_ambiguity_score=0.60,
        context_synthesis_tokens=9_000,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["knowledge_assistant"],
    )
    c_ka_med = serverless_med.call_cost_usd(9_000, 3_500, 0.50, 450, 350) + guardrail_enc_cost
    c_ka_large = serverless_large.call_cost_usd(9_000, 3_500, 0.50, 450, 600) + guardrail_enc_cost
    c_ka_front = frontier_card.call_cost_usd(9_000, 3_500, 0.50, 450, 800) + 0.00006
    casc_ka = compute_cascade_economics(
        tier1_name="Gemma 4 26B-A4B (RAG Lookup)",
        c_call_1=c_ka_med,
        p_1=0.910,
        latency_1_ms=1_180.0,
        tier2_name="gpt-oss-120b (Cross-Doc Synthesis)",
        c_call_2=c_ka_large,
        p_2_on_fail=0.890,
        latency_2_ms=2_650.0,
        c_error_usd=12.00,
        gate_recall_on_fail=0.85,  # Tier 0 query-complexity & citation-grounding gate
        gate_false_escalation=0.22,  # ~27.7% escalated to Tier 3 Large
        c_gate_usd=0.00005,
        gate_latency_ms=18.0,
        p_2_on_pass=0.992,
    )
    dec_ka = classify_workload_tier(
        w_ka,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct", "1x L40S 48 GB", 0.0008, 0.810, 650.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 26B-A4B", "1x H100 80 GB", c_ka_med, 0.910, 1_180.0),
            CandidateTierOption(LadderTier.TIER_3_LARGE, "gpt-oss-120b (Serverless)", "Serverless H100", c_ka_large, 0.964, 2_650.0),
            CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Frontier API", "Closed API", c_ka_front, 0.978, 3_900.0),
        ],
        cascade_options=[
            (casc_ka, "Cascade: Tier 0 Router -> Tier 2 Medium / Tier 3 Large", "1x H100 + Serverless H100", True, True)
        ],
    )
    decisions.append(asdict(dec_ka))

    # 6. Coding Assistant (~204,120 agent steps/mo: 45 eng * 21 d * 12 sess * 18 steps, C_error = USD 18.00)
    coding_steps = 45 * 21 * 12 * 18
    w_code = WorkloadSpec(
        name="coding_assistant",
        monthly_calls=coding_steps,
        c_error_usd=18.00,
        p95_latency_slo_ms=5_000.0,
        min_acceptable_accuracy=0.94,
        reasoning_hops=4,
        output_ambiguity_score=0.75,
        context_synthesis_tokens=21_000,
        agentic_steps=18,
        baseline_monthly_spend_usd=oct_baseline_usd["coding_assistant"],
    )
    # Per-step mean input ~21k (80% of 20k prefix = 16k cached, 5k uncached), 300 out + 500 reasoning
    c_cd_local = 0.0012  # Qwen3.6-35B-A3B amortised on M5 Pro 48 GB / M5 Max
    c_cd_large = serverless_large.call_cost_usd(21_000, 20_000, 0.80, 300, 500)
    c_cd_front = frontier_card.call_cost_usd(21_000, 20_000, 0.80, 300, 500)
    # Split routing: narrow single-file/docstring/commit steps (~35%) stay local; complex multi-file steps route to Frontier
    casc_code = compute_cascade_economics(
        tier1_name="Qwen3.6-35B-A3B (Local M5 Pro/Max)",
        c_call_1=c_cd_local,
        p_1=0.760,
        latency_1_ms=920.0,
        tier2_name="Frontier Coding API",
        c_call_2=c_cd_front,
        p_2_on_fail=0.960,
        latency_2_ms=3_400.0,
        c_error_usd=18.00,
        gate_recall_on_fail=0.94,  # AST/test-runner/task-complexity pre-router
        gate_false_escalation=0.56,  # ~65.1% routed to Frontier, ~34.9% handled locally
        c_gate_usd=0.00002,
        gate_latency_ms=12.0,
        p_2_on_pass=0.985,
    )
    dec_code = classify_workload_tier(
        w_code,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Coder (Local)", "M5 Pro 48 GB", 0.0005, 0.610, 480.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Qwen3.6-35B-A3B (Local)", "M5 Pro 48 GB / M5 Max", c_cd_local, 0.760, 920.0),
            CandidateTierOption(LadderTier.TIER_3_LARGE, "gpt-oss-120b (Serverless)", "Serverless H100", c_cd_large, 0.885, 2_300.0),
            CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Frontier Coding API", "Closed API", c_cd_front, 0.965, 3_400.0),
        ],
        cascade_options=[
            (casc_code, "Hybrid Split: Tier 2 Local MoE (35% narrow) + Tier 4 Frontier (65% agentic)", "M5 Pro 48 GB + Frontier API", True, True)
        ],
    )
    decisions.append(asdict(dec_code))

    # 7. Contract Review (6,000 calls/mo, 38k input, 2.5k out + 4k reasoning, C_error = USD 400.00)
    w_cr = WorkloadSpec(
        name="contract_review",
        monthly_calls=6_000,
        c_error_usd=400.00,
        p95_latency_slo_ms=25_000.0,
        min_acceptable_accuracy=0.975,
        reasoning_hops=5,
        output_ambiguity_score=0.90,
        context_synthesis_tokens=38_000,
        agentic_steps=1,
        baseline_monthly_spend_usd=oct_baseline_usd["contract_review"],
    )
    c_cr_slm = 0.0070
    c_cr_med = serverless_med.call_cost_usd(38_000, 2_000, 0.30, 2_500, 4_000)
    c_cr_large = serverless_large.call_cost_usd(38_000, 2_000, 0.30, 2_500, 4_000)
    c_cr_front = frontier_card.call_cost_usd(38_000, 2_000, 0.30, 2_500, 4_000)  # USD 0.6996
    dec_cr = classify_workload_tier(
        w_cr,
        candidates=[
            CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct (4-bit)", "1x L40S 48 GB", c_cr_slm, 0.780, 3_800.0),
            CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 31B (EU Standby)", "1x H100 80 GB EU", c_cr_med, 0.925, 9_500.0),
            CandidateTierOption(LadderTier.TIER_3_LARGE, "gpt-oss-120b (EU Host)", "2x H100 80 GB EU", c_cr_large, 0.955, 13_500.0),
            CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Frontier API (EU Processing)", "Closed EU API", c_cr_front, 0.980, 18_500.0),
        ],
    )
    decisions.append(asdict(dec_cr))

    # Contrast proof explicitly called out in blueprint: 94% SLM vs 98% Frontier on Invoice vs Contract
    inv_94_slm = compute_cost_per_correct(c_inv_slm, 0.94, 0.37)
    inv_98_front = compute_cost_per_correct(c_inv_front, 0.98, 0.37)
    inv_be = breakeven_error_cost(c_inv_slm, 0.94, c_inv_front, 0.98)

    cr_94_slm_optimistic = compute_cost_per_correct(c_cr_slm, 0.94, 400.0)
    cr_78_slm_realistic = compute_cost_per_correct(c_cr_slm, 0.78, 400.0)
    cr_98_front = compute_cost_per_correct(c_cr_front, 0.98, 400.0)
    cr_be_optimistic = breakeven_error_cost(c_cr_slm, 0.94, c_cr_front, 0.98)

    # Retry proof on invoice extraction (SLM with 88% schema/checksum verifier, K=1..3)
    inv_retry_k1 = compute_retry_chain(c_inv_slm, 0.94, 0.37, max_attempts=1, verifier_recall=0.88, p_retry=0.60, latency_ms=340.0)
    inv_retry_k2 = compute_retry_chain(c_inv_slm, 0.94, 0.37, max_attempts=2, verifier_recall=0.88, p_retry=0.60, latency_ms=340.0)
    inv_retry_k3 = compute_retry_chain(c_inv_slm, 0.94, 0.37, max_attempts=3, verifier_recall=0.88, p_retry=0.60, latency_ms=340.0)

    # Portfolio totals (including USD 2,160 audio + USD 100.4 EU standby upkeep from ADR-0002)
    eu_standby_upkeep_usd = 100.4
    baseline_token_total = sum(oct_baseline_usd.values())
    baseline_all_in = baseline_token_total + audio_usd
    ladder_direct_token_total = sum(float(d["monthly_direct_compute_usd"]) for d in decisions)
    ladder_all_in = ladder_direct_token_total + audio_usd + eu_standby_upkeep_usd
    monthly_saving_usd = baseline_all_in - ladder_all_in

    # Governance checks: try demoting contract_review (must FAIL power + cost) vs invoice_extraction (PASS)
    gov_contract_demote = evaluate_demotion(
        workload_name="contract_review",
        from_tier=LadderTier.TIER_4_FRONTIER.value,
        to_tier=LadderTier.TIER_2_MEDIUM.value,
        incumbent_c_call=c_cr_front,
        incumbent_p_pass=0.980,
        candidate_c_call=c_cr_med,
        candidate_passes=278,  # 92.67% on 300-contract golden set
        golden_set_size=300,
        c_error_usd=400.0,
        candidate_p95_latency_ms=9_500.0,
        latency_slo_ms=25_000.0,
        days_since_last_change=45,
        licence_and_sovereignty_ok=True,
    )
    c_tax_oct_api = mid_api_card.call_cost_usd(1_100, 500, 0.60, 30, 650)  # Oct 2026 Mid API with reasoning left on (~USD 0.00843/call)
    gov_triage_demote = evaluate_demotion(
        workload_name="tax_notice_triage",
        from_tier="Incumbent: Mid Commercial API (reasoning on)",
        to_tier="Cascade: Tier 0 Encoder -> Tier 3 Large",
        incumbent_c_call=c_tax_oct_api,
        incumbent_p_pass=0.985,
        candidate_c_call=casc_tax.direct_cost_per_attempt_usd,
        candidate_passes=1_978,  # 98.90% on 2,000-notice golden set (matching cascade p_pass=0.989)
        golden_set_size=2_000,
        c_error_usd=3.0,
        candidate_p95_latency_ms=795.0,
        latency_slo_ms=1_500.0,
        days_since_last_change=30,
        licence_and_sovereignty_ok=True,
    )

    gov_invoice_demote = evaluate_demotion(
        workload_name="invoice_extraction",
        from_tier=LadderTier.TIER_4_FRONTIER.value,
        to_tier="Cascade: Tier 1 SLM -> Verifier -> Tier 2 Medium",
        incumbent_c_call=c_inv_front,
        incumbent_p_pass=0.980,
        candidate_c_call=casc_inv.direct_cost_per_attempt_usd,
        candidate_passes=1_976,  # 98.80% on 2,000-invoice golden set
        golden_set_size=2_000,
        c_error_usd=0.37,
        candidate_p95_latency_ms=1_234.0,
        latency_slo_ms=2_500.0,
        days_since_last_change=30,
        licence_and_sovereignty_ok=True,
    )

    return {
        "workloads": decisions,
        "portfolio_summary": {
            "oct_2026_baseline_token_usd": round(baseline_token_total, 2),
            "oct_2026_audio_usd": audio_usd,
            "oct_2026_baseline_total_usd": round(baseline_all_in, 2),
            "ladder_direct_token_usd": round(ladder_direct_token_total, 2),
            "eu_standby_upkeep_usd": eu_standby_upkeep_usd,
            "ladder_total_usd": round(ladder_all_in, 2),
            "monthly_direct_saving_usd": round(monthly_saving_usd, 2),
            "monthly_direct_saving_pct": round(100.0 * monthly_saving_usd / baseline_all_in, 2),
            "monthly_direct_saving_inr_lakh": round((monthly_saving_usd * INR_PER_USD) / 100_000.0, 2),
            "annual_direct_saving_usd": round(monthly_saving_usd * 12.0, 2),
        },
        "slm_vs_frontier_paradox": {
            "invoice_extraction": {
                "c_error_usd": 0.37,
                "slm_94_c_correct_usd": round(inv_94_slm.c_correct_usd, 6),
                "frontier_98_c_correct_usd": round(inv_98_front.c_correct_usd, 6),
                "breakeven_c_error_usd": round(inv_be, 4),
                "slm_advantage_pct": round(
                    100.0 * (inv_98_front.c_correct_usd - inv_94_slm.c_correct_usd) / inv_98_front.c_correct_usd,
                    2,
                ),
            },
            "contract_review": {
                "c_error_usd": 400.0,
                "slm_94_optimistic_c_correct_usd": round(cr_94_slm_optimistic.c_correct_usd, 4),
                "slm_78_realistic_c_correct_usd": round(cr_78_slm_realistic.c_correct_usd, 4),
                "frontier_98_c_correct_usd": round(cr_98_front.c_correct_usd, 4),
                "breakeven_c_error_at_94_usd": round(cr_be_optimistic, 4),
                "slm_94_penalty_ratio": round(
                    cr_94_slm_optimistic.c_correct_usd / cr_98_front.c_correct_usd, 2
                ),
                "slm_78_penalty_ratio": round(
                    cr_78_slm_realistic.c_correct_usd / cr_98_front.c_correct_usd, 2
                ),
            },
            "invoice_retry_progression": [
                asdict(inv_retry_k1),
                asdict(inv_retry_k2),
                asdict(inv_retry_k3),
            ],
        },
        "governance_examples": {
            "invoice_extraction_demotion_attempt": asdict(gov_invoice_demote),
            "tax_notice_triage_demotion_attempt": asdict(gov_triage_demote),
            "contract_review_demotion_attempt": asdict(gov_contract_demote),
        },
    }


# ---------------------------------------------------------------------------
# Running Case 2: Nilgiri Labs — Desktop Tool & 24 GB vs 128 GB Hardware Ladder
# ---------------------------------------------------------------------------

def run_nilgiri_desktop_ladder() -> Dict[str, object]:
    """Evaluate Nilgiri Labs' small-model desktop tool and IQ4_XS promotion trigger."""
    hw = default_hardware_catalog()
    models = default_model_catalog()

    # Hardware-fit matrix across M5 Pro 24 GB (12 GB usable rule) vs 128 GB desk-side box (96 GB usable)
    fit_matrix: List[Dict[str, object]] = []
    checks = [
        ("xlm_roberta_large", "m5_pro_24gb", 1_024, 0, 1),
        ("slm_8b_q4", "m5_pro_24gb", 16_384, 256, 1),  # Ch 11: 16k diff summary on 24 GB laptop
        ("gemma4_26b_a4b", "m5_pro_24gb", 16_384, 256, 1),  # exceeds 12 GB rule!
        ("gemma4_26b_a4b", "deskside_128gb", 32_768, 512, 4),  # fits desk-side box easily
        ("qwen36_35b_a3b", "deskside_128gb", 32_768, 512, 4),
    ]
    for m_key, h_key, p_tok, o_tok, conc in checks:
        rep = check_hardware_fit(models[m_key], hw[h_key], p_tok, o_tok, conc)
        fit_matrix.append(asdict(rep))

    # Three Nilgiri desktop-tool tasks: inline secret/lint check, commit message, large diff summary
    # Plus promotion gate catching Chapter 12's IQ4_XS README-calibration degradation (91.5% -> 82.0%)
    nilgiri_tasks = []
    for task_name, calls, c_err, slo_ms, min_acc, cands in [
        (
            "inline_secret_and_lint_gate",
            220_000,
            0.80,
            50.0,
            0.94,
            [
                CandidateTierOption(LadderTier.TIER_0_ENCODER, "ModernBERT-Base (0.15B)", "M5 Pro 24 GB", 0.000015, 0.968, 9.0),
                CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-Instruct (Q4_K_M)", "M5 Pro 24 GB", 0.00018, 0.952, 210.0),
            ],
        ),
        (
            "commit_message_generator",
            85_000,
            0.45,
            800.0,
            0.91,
            [
                CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-DiffTuned (Q4_K_M)", "M5 Pro 24 GB", 0.00022, 0.942, 480.0),
                CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 26B-A4B (Desk-Side)", "Desk-Side 128 GB", 0.00065, 0.958, 720.0),
                CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Commercial API", "Closed API", 0.0110, 0.965, 1_400.0),
            ],
        ),
        (
            "large_diff_summary_16k",
            32_000,
            2.20,
            2_500.0,
            0.90,
            [
                CandidateTierOption(LadderTier.TIER_1_SLM, "SLM-8B-DiffTuned (Q4_K_M, 16k)", "M5 Pro 24 GB", 0.00055, 0.915, 1_850.0),
                CandidateTierOption(LadderTier.TIER_2_MEDIUM, "Gemma 4 26B-A4B (Desk-Side, 32k)", "Desk-Side 128 GB", 0.00140, 0.956, 1_620.0),
                CandidateTierOption(LadderTier.TIER_4_FRONTIER, "Commercial API", "Closed API", 0.0245, 0.968, 2_900.0),
            ],
        ),
    ]:
        w = WorkloadSpec(
            name=task_name,
            monthly_calls=calls,
            c_error_usd=c_err,
            p95_latency_slo_ms=slo_ms,
            min_acceptable_accuracy=min_acc,
            baseline_monthly_spend_usd=1_900.0 / 3.0,
        )
        nilgiri_tasks.append(asdict(classify_workload_tier(w, cands)))

    # Chapter 12 IQ4_XS calibration bug: accuracy drops to 82% on 400 held-out diffs -> promotion triggered!
    iq4_promotion_trigger = evaluate_promotion(
        workload_name="large_diff_summary_16k",
        from_tier="Tier 1: SLM-8B (IQ4_XS, README-calibrated)",
        to_tier="Tier 2: Gemma 4 26B-A4B (Desk-Side 128 GB)",
        current_c_call=0.00050,
        rolling_passes=328,  # 82.0% on 400 diffs
        rolling_total=400,
        higher_c_call=0.00140,
        higher_p_pass=0.956,
        c_error_usd=2.20,
        consecutive_breach_windows=3,
    )

    return {
        "hardware_fit_matrix": fit_matrix,
        "task_classifications": nilgiri_tasks,
        "iq4_xs_regression_promotion": asdict(iq4_promotion_trigger),
        "oct_2026_api_spend_usd": 1_900.0,
        "ladder_monthly_direct_usd": round(
            sum(float(t["monthly_direct_compute_usd"]) for t in nilgiri_tasks), 2
        ),
    }


# ---------------------------------------------------------------------------
# Running Case 3: Aldermoor Health Data GmbH — Encoder vs SLM Clinical Coding
# ---------------------------------------------------------------------------

def run_aldermoor_encoder_vs_slm() -> Dict[str, object]:
    """Evaluate Aldermoor's clinical coding hints (ICD-10-GM) and air-gapped records summary."""
    # Pseudonymised clinical coding hints: 1.5M notes/month, German medical notes (~900 tokens),
    # C_error = USD 8.50 (coding specialist rework + DRG reimbursement audit correction).
    c_err_clinical = 8.50
    options = [
        EncoderVsDecoderOption(
            name="Bio-XLM-RoBERTa-Large (0.56B, FP16)",
            architecture="encoder",
            params_b=0.56,
            weight_bits=16.0,
            input_tokens=900,
            output_tokens=0,
            p_pass=0.946,
            ece_calibration_error=0.018,
            p95_latency_ms=16.0,
            throughput_docs_per_s_per_gpu=210.0,
            gpu_hourly_usd=2.85,
            c_error_usd=c_err_clinical,
            vram_gb=1.8,
            supports_zero_shot_new_labels=False,
            supports_free_text_rationale=False,
        ),
        EncoderVsDecoderOption(
            name="SLM-8B-Medical-LoRA (4-bit)",
            architecture="decoder",
            params_b=8.0,
            weight_bits=4.0,
            input_tokens=900,
            output_tokens=110,
            p_pass=0.922,
            ece_calibration_error=0.074,
            p95_latency_ms=295.0,
            throughput_docs_per_s_per_gpu=24.0,
            gpu_hourly_usd=2.85,
            c_error_usd=c_err_clinical,
            vram_gb=6.4,
            supports_zero_shot_new_labels=True,
            supports_free_text_rationale=True,
        ),
        EncoderVsDecoderOption(
            name="Gemma 4 31B (FP8, Sovereign H100)",
            architecture="decoder",
            params_b=31.0,
            weight_bits=8.0,
            input_tokens=900,
            output_tokens=140,
            p_pass=0.958,
            ece_calibration_error=0.055,
            p95_latency_ms=810.0,
            throughput_docs_per_s_per_gpu=7.5,
            gpu_hourly_usd=2.85,
            c_error_usd=c_err_clinical,
            vram_gb=35.5,
            supports_zero_shot_new_labels=True,
            supports_free_text_rationale=True,
        ),
        EncoderVsDecoderOption(
            name="Large-70B-Decoder (FP8, 2x H100)",
            architecture="decoder",
            params_b=70.0,
            weight_bits=8.0,
            input_tokens=900,
            output_tokens=160,
            p_pass=0.966,
            ece_calibration_error=0.048,
            p95_latency_ms=1_580.0,
            throughput_docs_per_s_per_gpu=3.2,
            gpu_hourly_usd=5.70,
            c_error_usd=c_err_clinical,
            vram_gb=78.0,
            supports_zero_shot_new_labels=True,
            supports_free_text_rationale=True,
        ),
    ]
    comparison = compare_encoder_vs_decoder(options, utilisation_ceiling=0.78)

    # Optimal Aldermoor hybrid architecture: Bio-XLM-RoBERTa encoder proposes top-k ICD-10-GM codes
    # with calibrated softmax probabilities; low-confidence cases (14% total) escalate to Gemma 4 31B
    # for multi-comorbidity synthesis & clinical rationale.
    enc_row = comparison[0]
    med_row = comparison[2]
    clinical_cascade = compute_cascade_economics(
        tier1_name=enc_row.name,
        c_call_1=enc_row.c_call_usd,
        p_1=enc_row.p_pass,
        latency_1_ms=enc_row.p95_latency_ms,
        tier2_name=med_row.name,
        c_call_2=med_row.c_call_usd,
        p_2_on_fail=0.895,
        latency_2_ms=med_row.p95_latency_ms,
        c_error_usd=c_err_clinical,
        gate_recall_on_fail=0.92,  # calibrated encoder entropy catches 92% of ambiguous notes
        gate_false_escalation=0.095,  # ~14.0% total escalation rate
        c_gate_usd=0.0,
        gate_latency_ms=1.0,
        p_2_on_pass=0.996,
    )

    # Air-gapped records summarisation stays on Tier 3 (gpt-oss-120b on 2x 4-GPU H100 replicas, 32,768 total tokens)
    hw = default_hardware_catalog()
    models = default_model_catalog()
    airgap_fit = check_hardware_fit(
        models["gpt_oss_120b_mxfp4"], hw["h100_4gpu_replica"], prompt_tokens=31_744, output_tokens=1_024, concurrency=180
    )

    return {
        "clinical_coding_c_error_usd": c_err_clinical,
        "monthly_clinical_notes": 1_500_000,
        "encoder_vs_decoder_table": [asdict(r) for r in comparison],
        "recommended_clinical_cascade": asdict(clinical_cascade),
        "airgap_records_summary_fit": asdict(airgap_fit),
    }
