"""Quarterly technology-shock trigger engine and next-generation physics shifts.

Implements deterministic, first-principles calculators for Unit 112 (Chapter 25.9):
- Five canonical quarterly re-evaluation triggers (API price drop, model golden-set
  jump, hardware perf/dollar jump, utilisation shift, regulatory amendment).
- Ultra-sparse MoE memory vs decode-bandwidth decoupling.
- Hybrid linear-attention / SSM KV-cache memory compression.
- Test-time compute (reasoning token) utility, marginal cost, and TTFVT latency.
- FP4 / MXFP4 / NVFP4 block-scaled quantisation exact byte accounting (GB vs GiB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1_073_741_824


@dataclass(frozen=True)
class TriggerThresholds:
    """Canonical quarterly re-evaluation thresholds from Unit 112."""

    api_price_drop_pct: float = 30.0          # Trigger if API price falls > 30%
    golden_score_gain_pp: float = 5.0         # Trigger if new weight gen >= +5.0 pp
    hw_perf_per_dollar_ratio: float = 1.50    # Trigger if new HW perf/$ >= 1.5x
    utilisation_shift_pp: float = 15.0        # Trigger if |delta utilisation| > 15 pp
    regulatory_severity_min: int = 1          # Trigger if >= 1 binding amendment


@dataclass(frozen=True)
class QuarterlyObservation:
    """Observed quarterly telemetry and external market signals for one estate."""

    estate_name: str
    quarter_label: str
    api_price_change_pct: float               # Negative means drop, e.g. -38.0
    best_candidate_golden_gain_pp: float      # Positive means improvement, e.g. +6.2
    hw_perf_per_dollar_ratio: float           # Relative to deployed baseline, e.g. 1.72
    baseline_utilisation_pct: float           # Prior quarter mean utilisation (0..100)
    current_utilisation_pct: float            # Current quarter mean utilisation (0..100)
    regulatory_amendments: Tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class TriggerEvent:
    """Result of evaluating a single re-evaluation trigger."""

    trigger_id: str
    name: str
    triggered: bool
    observed_value: float
    threshold_value: float
    unit: str
    affected_frameworks: Tuple[int, ...]
    rationale: str


@dataclass(frozen=True)
class ShockEvaluationReport:
    """Complete quarterly trigger evaluation and sprint-scope verdict."""

    estate_name: str
    quarter_label: str
    events: Tuple[TriggerEvent, ...]
    triggered_count: int
    affected_frameworks: Tuple[int, ...]
    urgency: str                              # NO_ACTION | TARGETED_AUDIT | FULL_5DAY_SPRINT | IMMEDIATE_EMERGENCY
    recommended_action: str


def evaluate_quarterly_triggers(
    obs: QuarterlyObservation,
    thresholds: TriggerThresholds = TriggerThresholds(),
) -> ShockEvaluationReport:
    """Evaluate all five quarterly re-evaluation triggers deterministically."""
    if not (0.0 <= obs.baseline_utilisation_pct <= 100.0):
        raise ValueError("baseline_utilisation_pct must lie in [0, 100]")
    if not (0.0 <= obs.current_utilisation_pct <= 100.0):
        raise ValueError("current_utilisation_pct must lie in [0, 100]")
    if obs.hw_perf_per_dollar_ratio <= 0.0:
        raise ValueError("hw_perf_per_dollar_ratio must be positive")

    api_drop_magnitude = -obs.api_price_change_pct  # e.g. -38% -> +38% drop
    api_triggered = api_drop_magnitude > thresholds.api_price_drop_pct

    model_triggered = obs.best_candidate_golden_gain_pp >= thresholds.golden_score_gain_pp

    hw_triggered = obs.hw_perf_per_dollar_ratio >= thresholds.hw_perf_per_dollar_ratio

    util_delta_pp = obs.current_utilisation_pct - obs.baseline_utilisation_pct
    util_abs_shift = abs(util_delta_pp)
    util_triggered = util_abs_shift > thresholds.utilisation_shift_pp

    reg_count = len(obs.regulatory_amendments)
    reg_triggered = reg_count >= thresholds.regulatory_severity_min

    events = (
        TriggerEvent(
            trigger_id="T1_API_PRICE_DROP",
            name="Commercial API blended price drop",
            triggered=api_triggered,
            observed_value=round(api_drop_magnitude, 2),
            threshold_value=thresholds.api_price_drop_pct,
            unit="% drop",
            affected_frameworks=(1, 2, 10, 11),
            rationale=(
                f"API blended price fell {api_drop_magnitude:.1f}% (threshold > {thresholds.api_price_drop_pct:.1f}%): "
                "re-run break-even TCO and hybrid routing split."
                if api_triggered
                else f"API price change ({obs.api_price_change_pct:+.1f}%) within tolerance."
            ),
        ),
        TriggerEvent(
            trigger_id="T2_MODEL_GOLDEN_JUMP",
            name="New open-weight generation golden-set jump",
            triggered=model_triggered,
            observed_value=round(obs.best_candidate_golden_gain_pp, 2),
            threshold_value=thresholds.golden_score_gain_pp,
            unit="pp",
            affected_frameworks=(6, 7, 8, 9, 12),
            rationale=(
                f"Candidate open-weight model gained +{obs.best_candidate_golden_gain_pp:.1f} pp "
                f"(threshold >= +{thresholds.golden_score_gain_pp:.1f} pp): run paired parity and size-ladder demotion check."
                if model_triggered
                else f"Best candidate gain ({obs.best_candidate_golden_gain_pp:+.1f} pp) below promotion trigger."
            ),
        ),
        TriggerEvent(
            trigger_id="T3_HW_PERF_PER_DOLLAR",
            name="Hardware sustained goodput per dollar jump",
            triggered=hw_triggered,
            observed_value=round(obs.hw_perf_per_dollar_ratio, 3),
            threshold_value=thresholds.hw_perf_per_dollar_ratio,
            unit="x baseline",
            affected_frameworks=(4, 5, 9, 11),
            rationale=(
                f"New silicon/format yields {obs.hw_perf_per_dollar_ratio:.2f}x goodput/$ "
                f"(threshold >= {thresholds.hw_perf_per_dollar_ratio:.2f}x): re-size fleet and test lease/purchase refresh."
                if hw_triggered
                else f"Hardware perf/$ ratio ({obs.hw_perf_per_dollar_ratio:.2f}x) below refresh threshold."
            ),
        ),
        TriggerEvent(
            trigger_id="T4_UTILISATION_SHIFT",
            name="Observed cluster utilisation shift",
            triggered=util_triggered,
            observed_value=round(util_delta_pp, 2),
            threshold_value=thresholds.utilisation_shift_pp,
            unit="pp shift",
            affected_frameworks=(1, 2, 5, 10, 11),
            rationale=(
                f"Mean utilisation shifted {util_delta_pp:+.1f} pp ({obs.baseline_utilisation_pct:.1f}% -> "
                f"{obs.current_utilisation_pct:.1f}%, |delta| > {thresholds.utilisation_shift_pp:.1f} pp): "
                + ("audit queueing saturation and scale-out." if util_delta_pp > 0 else "audit stranded GPU capacity and consolidate.")
                if util_triggered
                else f"Utilisation shift ({util_delta_pp:+.1f} pp) within steady-state band."
            ),
        ),
        TriggerEvent(
            trigger_id="T5_REGULATORY_AMENDMENT",
            name="Regulatory or compliance amendment",
            triggered=reg_triggered,
            observed_value=float(reg_count),
            threshold_value=float(thresholds.regulatory_severity_min),
            unit="amendments",
            affected_frameworks=(2, 3, 10, 12),
            rationale=(
                f"{reg_count} binding regulatory amendment(s) ({'; '.join(obs.regulatory_amendments)}): "
                "re-audit sovereignty control map, compulsion sets, and egress proofs."
                if reg_triggered
                else "No material regulatory amendments this quarter."
            ),
        ),
    )

    triggered_events = [e for e in events if e.triggered]
    triggered_count = len(triggered_events)
    fw_set = sorted({fw for e in triggered_events for fw in e.affected_frameworks})

    if reg_triggered and triggered_count >= 2:
        urgency = "IMMEDIATE_EMERGENCY"
        action = (
            "Convene immediate compliance-and-architecture sprint (do not wait for quarter-end); "
            "re-verify sovereignty gates before executing economic rebalancing."
        )
    elif triggered_count >= 2 or reg_triggered:
        urgency = "FULL_5DAY_SPRINT"
        action = (
            "Execute full 5-day Quarterly Refresh Sprint across affected frameworks "
            f"({', '.join(f'F{fw}' for fw in fw_set)}) and publish updated ADR."
        )
    elif triggered_count == 1:
        urgency = "TARGETED_AUDIT"
        action = (
            f"Run targeted 2-day framework audit on {', '.join(f'F{fw}' for fw in fw_set)} "
            f"for {triggered_events[0].trigger_id}; full migration only if gate criteria flip."
        )
    else:
        urgency = "NO_ACTION"
        action = (
            "Record telemetry snapshot, confirm golden-set drift and egress proofs remain green, "
            "and defer re-architecture to next quarterly checkpoint."
        )

    return ShockEvaluationReport(
        estate_name=obs.estate_name,
        quarter_label=obs.quarter_label,
        events=events,
        triggered_count=triggered_count,
        affected_frameworks=tuple(fw_set),
        urgency=urgency,
        recommended_action=action,
    )


# ---------------------------------------------------------------------------
# Next-generation format, MoE, hybrid-SSM, and test-time compute physics
# ---------------------------------------------------------------------------

FORMAT_EFFECTIVE_BITS: Dict[str, float] = {
    "BF16": 16.0,
    "FP8": 8.0,
    "Q4_K_M": 4.85,        # Typical llama.cpp mixed 4/6-bit block average
    "NVFP4": 4.50,         # 4-bit E2M1 + 8-bit E4M3 scale per 16 elements = 4 + 8/16
    "MXFP4": 4.25,         # 4-bit E2M1 + 8-bit E8M0 shared exponent per 32 elements = 4 + 8/32
    "INT4_G64": 4.25,      # 4-bit + FP16 scale per 64 elements = 4 + 16/64
    "INT4_G128": 4.125,    # 4-bit + FP16 scale per 128 elements = 4 + 16/128
}


def effective_bits_per_param(fmt: str) -> float:
    """Return exact effective bits per parameter including block-scaling metadata."""
    key = fmt.upper()
    if key not in FORMAT_EFFECTIVE_BITS:
        raise ValueError(f"Unknown format {fmt!r}; expected one of {sorted(FORMAT_EFFECTIVE_BITS)}")
    return FORMAT_EFFECTIVE_BITS[key]


def weight_footprint(params_billions: float, fmt: str) -> Dict[str, float]:
    """Compute exact weight memory in bytes, decimal GB, and binary GiB."""
    if params_billions <= 0.0:
        raise ValueError("params_billions must be positive")
    bits = effective_bits_per_param(fmt)
    total_bytes = params_billions * 1e9 * (bits / 8.0)
    return {
        "params_billions": params_billions,
        "format": fmt.upper(),
        "effective_bits": bits,
        "bytes": total_bytes,
        "gb_decimal": total_bytes / BYTES_PER_GB,
        "gib_binary": total_bytes / BYTES_PER_GIB,
    }


@dataclass(frozen=True)
class HybridModelSpec:
    """Architecture spec supporting dense, ultra-sparse MoE, and hybrid linear/SSM models."""

    name: str
    total_params_b: float
    active_params_b: float
    weight_format: str
    total_layers: int
    full_attention_layers: int
    n_kv_heads: int
    head_dim: int
    kv_bytes_per_elem: float = 2.0            # 2.0 for BF16/FP16, 1.0 for FP8 KV
    ssm_state_bytes_per_layer: int = 0        # Fixed recurrent state bytes per SSM/linear layer


def kv_and_state_bytes_per_sequence(spec: HybridModelSpec, context_tokens: int) -> Dict[str, float]:
    """Exact per-sequence cache/state footprint distinguishing full-attention vs SSM layers."""
    if context_tokens < 0:
        raise ValueError("context_tokens must be non-negative")
    if spec.full_attention_layers > spec.total_layers or spec.full_attention_layers < 0:
        raise ValueError("full_attention_layers must lie in [0, total_layers]")

    ssm_layers = spec.total_layers - spec.full_attention_layers
    kv_bytes_per_token_per_layer = 2.0 * spec.n_kv_heads * spec.head_dim * spec.kv_bytes_per_elem
    full_attn_bytes = spec.full_attention_layers * kv_bytes_per_token_per_layer * context_tokens
    ssm_state_bytes = ssm_layers * spec.ssm_state_bytes_per_layer
    total_bytes = full_attn_bytes + ssm_state_bytes

    # Compare against an equivalent pure-attention transformer with all layers using full attention
    pure_transformer_bytes = spec.total_layers * kv_bytes_per_token_per_layer * context_tokens
    compression_ratio = (pure_transformer_bytes / total_bytes) if total_bytes > 0 else 1.0

    return {
        "context_tokens": float(context_tokens),
        "full_attention_layers": float(spec.full_attention_layers),
        "ssm_layers": float(ssm_layers),
        "full_attn_bytes": full_attn_bytes,
        "ssm_state_bytes": float(ssm_state_bytes),
        "total_bytes": total_bytes,
        "total_gb": total_bytes / BYTES_PER_GB,
        "total_gib": total_bytes / BYTES_PER_GIB,
        "pure_transformer_gib": pure_transformer_bytes / BYTES_PER_GIB,
        "kv_compression_ratio": compression_ratio,
    }


def moe_hybrid_decode_envelope(
    spec: HybridModelSpec,
    device_usable_gib: float,
    device_bandwidth_gb_s: float,
    context_tokens: int,
    concurrency: int = 1,
    bandwidth_efficiency: float = 0.72,
    runtime_overhead_gib: float = 2.5,
) -> Dict[str, float]:
    """Apply invariant memory-budget and bandwidth-roofline laws to MoE / hybrid-SSM / FP4 models.

    Note: device_usable_gib is binary GiB (1024^3 B); device_bandwidth_gb_s is decimal GB/s (10^9 B/s),
    matching hardware datasheets (e.g., H100 SXM 3,350 GB/s, B200 8,000 GB/s, M5 Max 546 GB/s).
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if device_bandwidth_gb_s <= 0.0 or not (0.0 < bandwidth_efficiency <= 1.0):
        raise ValueError("bandwidth and efficiency must be positive (efficiency <= 1)")

    total_w = weight_footprint(spec.total_params_b, spec.weight_format)
    active_w = weight_footprint(spec.active_params_b, spec.weight_format)
    seq_mem = kv_and_state_bytes_per_sequence(spec, context_tokens)

    total_kv_gib = seq_mem["total_gib"] * concurrency
    required_gib = total_w["gib_binary"] + total_kv_gib + runtime_overhead_gib
    fits = required_gib <= device_usable_gib

    max_concurrency = 0
    headroom_after_weights = device_usable_gib - total_w["gib_binary"] - runtime_overhead_gib
    if headroom_after_weights > 0 and seq_mem["total_gib"] > 0:
        max_concurrency = int(math.floor(headroom_after_weights / seq_mem["total_gib"]))

    # Per decode step across `concurrency` sequences:
    # Active weights are read once per step (shared across batch for dense; for MoE at low concurrency
    # active routed experts scale mildly with batch up to total weights — we model conservative union:
    # effective_active_w = min(total_w, active_w * (1 + 0.18 * (concurrency - 1))) for MoE).
    is_moe = spec.active_params_b < spec.total_params_b * 0.95
    if is_moe:
        moe_batch_expansion = min(
            total_w["bytes"],
            active_w["bytes"] * (1.0 + 0.18 * (concurrency - 1)),
        )
    else:
        moe_batch_expansion = active_w["bytes"]

    bytes_read_per_step = moe_batch_expansion + seq_mem["total_bytes"] * concurrency
    effective_bw_bytes_s = device_bandwidth_gb_s * 1e9 * bandwidth_efficiency
    step_time_s = bytes_read_per_step / effective_bw_bytes_s
    per_stream_tok_s = 1.0 / step_time_s
    aggregate_tok_s = concurrency * per_stream_tok_s

    return {
        "fits": 1.0 if fits else 0.0,
        "total_weights_gib": total_w["gib_binary"],
        "active_weights_gib": active_w["gib_binary"],
        "per_seq_state_gib": seq_mem["total_gib"],
        "total_state_gib": total_kv_gib,
        "required_gib": required_gib,
        "headroom_gib": device_usable_gib - required_gib,
        "max_concurrency": float(max_concurrency),
        "bytes_read_per_step_gb": bytes_read_per_step / BYTES_PER_GB,
        "per_stream_tok_s": per_stream_tok_s,
        "aggregate_tok_s": aggregate_tok_s,
        "kv_compression_ratio": seq_mem["kv_compression_ratio"],
    }


@dataclass(frozen=True)
class ReasoningBudgetProfile:
    """Test-time compute (reasoning scaling) economics and latency model."""

    base_accuracy_pct: float        # Accuracy with zero reasoning tokens
    max_gain_pp: float              # Asymptotic accuracy gain from unbounded reasoning
    saturation_tokens: float        # Characteristic decay constant tau (tokens)
    visible_output_tokens: int
    prefill_ttft_s: float
    decode_tok_s: float
    cost_per_mtok_output_usd: float
    error_cost_usd: float           # Business cost per task error


def evaluate_reasoning_budget(
    profile: ReasoningBudgetProfile,
    reasoning_tokens: int,
) -> Dict[str, float]:
    """Compute accuracy, TTFVT latency, token cost, and net expected value at a reasoning budget."""
    if reasoning_tokens < 0:
        raise ValueError("reasoning_tokens must be non-negative")
    if profile.decode_tok_s <= 0.0 or profile.saturation_tokens <= 0.0:
        raise ValueError("decode_tok_s and saturation_tokens must be positive")

    gain_pp = profile.max_gain_pp * (1.0 - math.exp(-reasoning_tokens / profile.saturation_tokens))
    accuracy_pct = min(100.0, profile.base_accuracy_pct + gain_pp)
    error_rate = max(0.0, 1.0 - accuracy_pct / 100.0)

    total_gen_tokens = profile.visible_output_tokens + reasoning_tokens
    token_cost_usd = (total_gen_tokens / 1e6) * profile.cost_per_mtok_output_usd
    expected_error_cost_usd = error_rate * profile.error_cost_usd
    total_expected_cost_usd = token_cost_usd + expected_error_cost_usd

    ttfvt_s = profile.prefill_ttft_s + (reasoning_tokens / profile.decode_tok_s)
    total_latency_s = profile.prefill_ttft_s + (total_gen_tokens / profile.decode_tok_s)

    # Analytical marginal accuracy gain d(acc)/d(T_reason) in pp per 100 reasoning tokens
    marginal_pp_per_100_tok = (
        (profile.max_gain_pp / profile.saturation_tokens)
        * math.exp(-reasoning_tokens / profile.saturation_tokens)
        * 100.0
    )

    return {
        "reasoning_tokens": float(reasoning_tokens),
        "total_generated_tokens": float(total_gen_tokens),
        "reasoning_to_visible_ratio": reasoning_tokens / max(1, profile.visible_output_tokens),
        "accuracy_pct": accuracy_pct,
        "error_rate": error_rate,
        "token_cost_usd": token_cost_usd,
        "expected_error_cost_usd": expected_error_cost_usd,
        "total_expected_cost_usd": total_expected_cost_usd,
        "ttfvt_s": ttfvt_s,
        "total_latency_s": total_latency_s,
        "marginal_pp_per_100_tok": marginal_pp_per_100_tok,
    }


def optimal_reasoning_budget(
    profile: ReasoningBudgetProfile,
    max_ttfvt_s: Optional[float] = None,
    max_reasoning_tokens: int = 8192,
    step: int = 64,
) -> Dict[str, float]:
    """Find the reasoning token budget minimising total expected cost subject to TTFVT SLO."""
    best: Optional[Dict[str, float]] = None
    for tokens in range(0, max_reasoning_tokens + 1, step):
        res = evaluate_reasoning_budget(profile, tokens)
        if max_ttfvt_s is not None and res["ttfvt_s"] > max_ttfvt_s:
            continue
        if best is None or res["total_expected_cost_usd"] < best["total_expected_cost_usd"]:
            best = res
    if best is None:
        raise ValueError("No reasoning budget satisfies the requested max_ttfvt_s constraint")
    return best
