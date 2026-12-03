"""Reference Architecture 17 + Frameworks 8 & 10: Three-Tier Specialised Fleet,
Confidence-Calibrated Cascade Router, Bootstrap CI Evaluator & Fail-Closed Egress Gate.

All models, workload parameters, error costs and accuracy distributions are synthetic
and aligned with the Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data
running cases (case-ledger.md, October 2026 baseline USD 68,376.50/month).
Standard-library only, deterministic (fixed PRNG seeds), Tier T0 CPU executable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import random
from typing import Any, Mapping, Sequence


INR_PER_USD: float = 90.0
DECIMAL_GB: int = 10**9
BINARY_GIB: int = 2**30
HOURS_PER_MONTH: float = 730.0
SECONDS_PER_MONTH: float = 30.0 * 24.0 * 3600.0


@dataclass(frozen=True)
class DataClassification:
    """Data governance tags enforced by Framework 10's fail-closed egress gate."""

    PUBLIC: str = "PUBLIC"
    INTERNAL: str = "INTERNAL"
    CONFIDENTIAL_IN: str = "CONFIDENTIAL_IN"
    RESTRICTED_EU: str = "RESTRICTED_EU"
    AIRGAPPED_PHI: str = "AIRGAPPED_PHI"


DATA_CLASS = DataClassification()


@dataclass(frozen=True)
class EgressPolicyState:
    """Runtime health and governance state inspected by Framework 10 before egress."""

    policy_engine_healthy: bool = True
    policy_age_seconds: int = 120
    max_policy_age_seconds: int = 900
    redactor_healthy: bool = True
    zero_retention_contract_valid: bool = True
    eu_sovereign_endpoint_approved: bool = False
    audit_log_writable: bool = True
    fallback_budget_remaining_usd: float = 4500.0
    airgap_mode: bool = False
    fail_open_misconfiguration: bool = False  # Anti-pattern flag for chaos testing


@dataclass(frozen=True)
class EgressRequestContext:
    """Per-request metadata inspected by the fail-closed egress gate."""

    request_id: str
    workload: str
    data_class: str
    jurisdiction: str  # "IN", "EU", "US"
    unredacted_pii_detected: bool
    estimated_cost_usd: float


@dataclass(frozen=True)
class EgressDecision:
    """Auditable policy decision emitted by Framework 10's egress gate."""

    allowed: bool
    reason_code: str
    fallback_action: str  # "EGRESS_FRONTIER", "LOCAL_TIER3_HITL", "HARD_REFUSE_QUEUE"
    receipt_sha256: str


def evaluate_egress_gate(
    ctx: EgressRequestContext,
    state: EgressPolicyState,
) -> EgressDecision:
    """Evaluate Framework 10's strict fail-closed commercial egress gate.

    Every precondition must pass for egress to be allowed. Any missing proof,
    stale policy bundle, unhealthy redactor, unredacted PII, air-gap flag, or
    sovereignty restriction forces a deterministic fail-closed local route—unless
    ``fail_open_misconfiguration`` is deliberately injected in a negative chaos test.
    """
    if state.airgap_mode or ctx.data_class == DATA_CLASS.AIRGAPPED_PHI:
        return _make_egress_decision(
            ctx,
            allowed=False,
            reason_code="DENY_AIRGAP_OR_PHI",
            fallback_action="HARD_REFUSE_QUEUE",
        )

    if not state.policy_engine_healthy or state.policy_age_seconds > state.max_policy_age_seconds:
        if state.fail_open_misconfiguration:
            return _make_egress_decision(
                ctx,
                allowed=True,
                reason_code="ALLOW_UNSAFE_FAIL_OPEN_BUG",
                fallback_action="EGRESS_FRONTIER",
            )
        return _make_egress_decision(
            ctx,
            allowed=False,
            reason_code="DENY_POLICY_STALE_OR_UNAVAILABLE",
            fallback_action="LOCAL_TIER3_HITL",
        )

    if not state.audit_log_writable:
        return _make_egress_decision(
            ctx,
            allowed=False,
            reason_code="DENY_AUDIT_LOG_UNAVAILABLE",
            fallback_action="LOCAL_TIER3_HITL",
        )

    if not state.redactor_healthy or ctx.unredacted_pii_detected:
        return _make_egress_decision(
            ctx,
            allowed=False,
            reason_code="DENY_PII_REDACTION_FAILED",
            fallback_action="LOCAL_TIER3_HITL",
        )

    if ctx.data_class == DATA_CLASS.RESTRICTED_EU:
        if not state.eu_sovereign_endpoint_approved:
            return _make_egress_decision(
                ctx,
                allowed=False,
                reason_code="DENY_EU_SOVEREIGNTY_NO_US_COMPULSION",
                fallback_action="LOCAL_TIER3_HITL",
            )

    if ctx.data_class in (DATA_CLASS.CONFIDENTIAL_IN, DATA_CLASS.RESTRICTED_EU):
        if not state.zero_retention_contract_valid:
            return _make_egress_decision(
                ctx,
                allowed=False,
                reason_code="DENY_ZERO_RETENTION_UNVERIFIED",
                fallback_action="LOCAL_TIER3_HITL",
            )

    if ctx.estimated_cost_usd > state.fallback_budget_remaining_usd:
        return _make_egress_decision(
            ctx,
            allowed=False,
            reason_code="DENY_FALLBACK_BUDGET_EXHAUSTED",
            fallback_action="LOCAL_TIER3_HITL",
        )

    return _make_egress_decision(
        ctx,
        allowed=True,
        reason_code="ALLOW_VERIFIED_EGRESS",
        fallback_action="EGRESS_FRONTIER",
    )


def _make_egress_decision(
    ctx: EgressRequestContext,
    allowed: bool,
    reason_code: str,
    fallback_action: str,
) -> EgressDecision:
    payload = (
        f"{ctx.request_id}|{ctx.workload}|{ctx.data_class}|{ctx.jurisdiction}|"
        f"{int(allowed)}|{reason_code}|{fallback_action}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return EgressDecision(
        allowed=allowed,
        reason_code=reason_code,
        fallback_action=fallback_action,
        receipt_sha256=digest,
    )


@dataclass(frozen=True)
class WorkloadProfile:
    """Synthetic Saffron Ledger workload specification aligned to October 2026 ledger."""

    name: str
    monthly_primary_calls: int
    oct2026_api_token_usd: float
    oct2026_audio_usd: float
    mean_input_tokens: int
    cached_prefix_tokens: int
    cache_hit_rate: float
    mean_output_tokens: int
    mean_reasoning_tokens: int
    error_cost_usd: float
    data_class: str
    eu_restricted_fraction: float
    entry_tier: int  # 1 = Tier 1 (4B-8B), 2 = Tier 2 (32B Multi-LoRA), 3 = Tier 3 (MoE)
    # Tier-conditional accuracy (probability of passing domain golden-set rubric)
    acc_tier1: float
    acc_tier2: float
    acc_tier3: float
    acc_frontier: float
    acc_monolith_70b: float
    # Calibrated cascade fractions resolved at each tier (sum <= 1.0; remainder -> Tier 4 / HITL)
    route_tier1_share: float
    route_tier2_share: float
    route_tier3_share: float
    route_frontier_eligible_share: float
    # Conditional accuracy on the *accepted* (high-confidence) slice at each tier
    # Because calibrated confidence filters hard cases upward, accepted-slice accuracy > marginal
    accepted_acc_tier1: float
    accepted_acc_tier2: float
    accepted_acc_tier3: float
    accepted_acc_local_hitl: float
    # Latency SLOs (ms for p95 TTFT, ms/tok for p95 TPOT)
    slo_ttft_ms: float
    slo_tpot_ms: float
    golden_set_n: int
    lora_adapter_name: str


def saffron_ledger_workloads() -> list[WorkloadProfile]:
    """Return Saffron Ledger's seven October 2026 workloads (synthetic case facts).

    Token spend totals USD 66,216.00 (within USD 0.50 of runs/ch01/summary.json
    USD 66,216.50 due to integer rounding in triage.csv) plus USD 2,160.00 audio
    transcription = USD 68,376.00/month across 2,104,120 primary LLM calls.
    """
    return [
        WorkloadProfile(
            name="invoice_extraction",
            monthly_primary_calls=1_200_000,
            oct2026_api_token_usd=6_328.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=1_800,
            cached_prefix_tokens=600,
            cache_hit_rate=0.70,
            mean_output_tokens=220,
            mean_reasoning_tokens=0,
            error_cost_usd=0.37,
            data_class=DATA_CLASS.CONFIDENTIAL_IN,
            eu_restricted_fraction=0.0,
            entry_tier=1,
            acc_tier1=0.968,
            acc_tier2=0.986,
            acc_tier3=0.991,
            acc_frontier=0.988,
            acc_monolith_70b=0.984,
            route_tier1_share=0.84,
            route_tier2_share=0.14,
            route_tier3_share=0.015,
            route_frontier_eligible_share=0.005,
            accepted_acc_tier1=0.992,
            accepted_acc_tier2=0.984,
            accepted_acc_tier3=0.978,
            accepted_acc_local_hitl=0.985,
            slo_ttft_ms=650.0,
            slo_tpot_ms=28.0,
            golden_set_n=2_000,
            lora_adapter_name="lora-invoice-edge",
        ),
        WorkloadProfile(
            name="tax_notice_triage",
            monthly_primary_calls=400_000,
            oct2026_api_token_usd=3_381.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=1_100,
            cached_prefix_tokens=500,
            cache_hit_rate=0.60,
            mean_output_tokens=30,
            mean_reasoning_tokens=180,  # Distilled specialist trims 650 default reasoning to 180
            error_cost_usd=3.00,
            data_class=DATA_CLASS.CONFIDENTIAL_IN,
            eu_restricted_fraction=0.0,
            entry_tier=1,
            acc_tier1=0.954,
            acc_tier2=0.982,
            acc_tier3=0.989,
            acc_frontier=0.985,
            acc_monolith_70b=0.979,
            route_tier1_share=0.78,
            route_tier2_share=0.18,
            route_tier3_share=0.032,
            route_frontier_eligible_share=0.008,
            accepted_acc_tier1=0.990,
            accepted_acc_tier2=0.981,
            accepted_acc_tier3=0.976,
            accepted_acc_local_hitl=0.982,
            slo_ttft_ms=500.0,
            slo_tpot_ms=25.0,
            golden_set_n=2_000,
            lora_adapter_name="lora-tax-complex",
        ),
        WorkloadProfile(
            name="knowledge_assistant",
            monthly_primary_calls=180_000,
            oct2026_api_token_usd=27_739.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=9_000,
            cached_prefix_tokens=3_500,
            cache_hit_rate=0.50,
            mean_output_tokens=450,
            mean_reasoning_tokens=800,
            error_cost_usd=4.50,
            data_class=DATA_CLASS.INTERNAL,
            eu_restricted_fraction=0.0,
            entry_tier=2,
            acc_tier1=0.740,
            acc_tier2=0.928,
            acc_tier3=0.964,
            acc_frontier=0.962,
            acc_monolith_70b=0.941,
            route_tier1_share=0.15,  # FAQ/policy lookup fast-path routed by semantic router
            route_tier2_share=0.63,
            route_tier3_share=0.18,
            route_frontier_eligible_share=0.04,
            accepted_acc_tier1=0.978,
            accepted_acc_tier2=0.965,
            accepted_acc_tier3=0.958,
            accepted_acc_local_hitl=0.960,
            slo_ttft_ms=1_500.0,
            slo_tpot_ms=35.0,
            golden_set_n=600,
            lora_adapter_name="lora-knowledge-rag",
        ),
        WorkloadProfile(
            name="contract_review",
            monthly_primary_calls=6_000,
            oct2026_api_token_usd=4_350.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=38_000,
            cached_prefix_tokens=2_000,
            cache_hit_rate=0.30,
            mean_output_tokens=2_500,
            mean_reasoning_tokens=4_000,
            error_cost_usd=400.00,
            data_class=DATA_CLASS.RESTRICTED_EU,  # 40% EU restricted, 60% non-EU
            eu_restricted_fraction=0.40,
            entry_tier=2,
            acc_tier1=0.580,
            acc_tier2=0.885,
            acc_tier3=0.954,
            acc_frontier=0.968,
            acc_monolith_70b=0.925,
            route_tier1_share=0.0,
            route_tier2_share=0.22,  # Standard NDA / boilerplate clause pass
            route_tier3_share=0.48,  # Deep reasoning + all EU escalated contracts
            route_frontier_eligible_share=0.30,  # Hardest clauses; 40% EU blocked -> Tier 3 HITL
            accepted_acc_tier1=0.0,
            accepted_acc_tier2=0.972,
            accepted_acc_tier3=0.966,
            accepted_acc_local_hitl=0.974,  # Tier 3 + mandatory qualified lawyer review
            slo_ttft_ms=4_500.0,
            slo_tpot_ms=45.0,
            golden_set_n=300,
            lora_adapter_name="lora-contract-clause",
        ),
        WorkloadProfile(
            name="email_drafting",
            monthly_primary_calls=90_000,
            oct2026_api_token_usd=803.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=2_500,
            cached_prefix_tokens=800,
            cache_hit_rate=0.50,
            mean_output_tokens=350,
            mean_reasoning_tokens=0,
            error_cost_usd=1.20,
            data_class=DATA_CLASS.INTERNAL,
            eu_restricted_fraction=0.0,
            entry_tier=1,
            acc_tier1=0.922,
            acc_tier2=0.968,
            acc_tier3=0.978,
            acc_frontier=0.975,
            acc_monolith_70b=0.970,
            route_tier1_share=0.68,
            route_tier2_share=0.28,
            route_tier3_share=0.03,
            route_frontier_eligible_share=0.01,
            accepted_acc_tier1=0.976,
            accepted_acc_tier2=0.974,
            accepted_acc_tier3=0.976,
            accepted_acc_local_hitl=0.976,
            slo_ttft_ms=900.0,
            slo_tpot_ms=30.0,
            golden_set_n=500,
            lora_adapter_name="lora-comms-summary",
        ),
        WorkloadProfile(
            name="meeting_summaries",
            monthly_primary_calls=24_000,
            oct2026_api_token_usd=839.00,
            oct2026_audio_usd=2_160.00,
            mean_input_tokens=14_000,
            cached_prefix_tokens=0,
            cache_hit_rate=0.0,
            mean_output_tokens=700,
            mean_reasoning_tokens=0,
            error_cost_usd=1.50,
            data_class=DATA_CLASS.INTERNAL,
            eu_restricted_fraction=0.0,
            entry_tier=1,
            acc_tier1=0.915,
            acc_tier2=0.966,
            acc_tier3=0.976,
            acc_frontier=0.974,
            acc_monolith_70b=0.968,
            route_tier1_share=0.55,
            route_tier2_share=0.40,
            route_tier3_share=0.04,
            route_frontier_eligible_share=0.01,
            accepted_acc_tier1=0.974,
            accepted_acc_tier2=0.973,
            accepted_acc_tier3=0.975,
            accepted_acc_local_hitl=0.975,
            slo_ttft_ms=2_200.0,
            slo_tpot_ms=35.0,
            golden_set_n=400,
            lora_adapter_name="lora-comms-summary",
        ),
        WorkloadProfile(
            name="coding_assistant",
            monthly_primary_calls=204_120,
            oct2026_api_token_usd=22_776.00,
            oct2026_audio_usd=0.0,
            mean_input_tokens=20_500,  # 12k base + mean 8.5k accumulated history
            cached_prefix_tokens=16_400,  # 80% cached prefix
            cache_hit_rate=0.80,
            mean_output_tokens=300,
            mean_reasoning_tokens=500,
            error_cost_usd=6.50,
            data_class=DATA_CLASS.INTERNAL,
            eu_restricted_fraction=0.0,
            entry_tier=2,
            acc_tier1=0.690,
            acc_tier2=0.918,
            acc_tier3=0.962,
            acc_frontier=0.966,
            acc_monolith_70b=0.934,
            route_tier1_share=0.18,  # Boilerplate, docstrings, test stubs
            route_tier2_share=0.54,  # Multi-file edits via lora-coding-repo
            route_tier3_share=0.22,  # Complex architecture & concurrency bugs
            route_frontier_eligible_share=0.06,  # Hardest novel bugs -> policy-gated frontier
            accepted_acc_tier1=0.976,
            accepted_acc_tier2=0.964,
            accepted_acc_tier3=0.962,
            accepted_acc_local_hitl=0.962,
            slo_ttft_ms=1_400.0,
            slo_tpot_ms=28.0,
            golden_set_n=600,
            lora_adapter_name="lora-coding-repo",
        ),
    ]


@dataclass(frozen=True)
class MultiLoRAMemorySpec:
    """Exact VRAM & latency budget for Tier 2 Multi-LoRA serving (Ref Arch 17 + 19)."""

    base_model_name: str
    base_params_billions: float
    num_layers: int
    d_model: int
    d_ff: int
    lora_rank: int
    target_projections_per_layer: int  # e.g., 7 = q,k,v,o,gate,up,down
    lora_bytes_per_param: int  # 2 for BF16 LoRA weights
    num_adapters_resident: int
    base_bytes_per_param: float  # 1.0 for FP8
    gpu_raw_gb: float
    gpu_mem_utilisation: float
    activation_workspace_gib: float


@dataclass(frozen=True)
class MultiLoRABudgetResult:
    """Computed binary-GiB footprint and Punica/S-LoRA overhead for Tier 2."""

    base_weights_gib: float
    params_per_adapter: int
    per_adapter_mib: float
    total_adapters_gib: float
    kv_pool_gib: float
    punica_latency_overhead_pct: float
    fits_single_gpu: bool


def compute_multilora_budget(spec: MultiLoRAMemorySpec) -> MultiLoRABudgetResult:
    """Derive exact Multi-LoRA memory overhead in binary GiB/MiB.

    For each transformer layer with attention projections (q, k, v, o: d_model -> d_model)
    and MLP projections (gate, up, down: d_model <-> d_ff), each LoRA adapter adds
    r * (d_in + d_out) parameters per targeted matrix.
    """
    # 4 attention projections (d_model + d_model) + 3 MLP projections (d_model + d_ff)
    if spec.target_projections_per_layer == 7:
        params_per_layer = spec.lora_rank * (4 * (2 * spec.d_model) + 3 * (spec.d_model + spec.d_ff))
    else:
        params_per_layer = spec.lora_rank * spec.target_projections_per_layer * (2 * spec.d_model)

    params_per_adapter = spec.num_layers * params_per_layer
    bytes_per_adapter = params_per_adapter * spec.lora_bytes_per_param
    per_adapter_mib = bytes_per_adapter / (1024.0 * 1024.0)
    total_adapters_gib = (bytes_per_adapter * spec.num_adapters_resident) / BINARY_GIB

    base_weights_gib = (spec.base_params_billions * 1e9 * spec.base_bytes_per_param) / BINARY_GIB
    usable_gpu_gib = (spec.gpu_raw_gb * DECIMAL_GB / BINARY_GIB) * spec.gpu_mem_utilisation
    kv_pool_gib = usable_gpu_gib - base_weights_gib - total_adapters_gib - spec.activation_workspace_gib

    # Empirical Punica/S-LoRA batched-GEMV overhead: ~3.5% base + 0.55% per active adapter up to 12
    punica_overhead_pct = round(3.5 + 0.55 * min(spec.num_adapters_resident, 12), 2)

    return MultiLoRABudgetResult(
        base_weights_gib=round(base_weights_gib, 3),
        params_per_adapter=params_per_adapter,
        per_adapter_mib=round(per_adapter_mib, 2),
        total_adapters_gib=round(total_adapters_gib, 3),
        kv_pool_gib=round(kv_pool_gib, 3),
        punica_latency_overhead_pct=punica_overhead_pct,
        fits_single_gpu=kv_pool_gib > 4.0,
    )


def paired_bootstrap_ci(
    acc_candidate: float,
    acc_baseline: float,
    n_samples: int,
    discordance_rate: float = 0.032,
    n_boot: int = 1_000,
    seed: int = 20261203,
) -> dict[str, float]:
    """Compute a deterministic 95% paired bootstrap confidence interval for accuracy
    and paired accuracy delta (candidate - baseline) on a golden set of size n_samples.

    Constructs the exact deterministic paired contingency counts (n11, n10, n01, n00)
    matching (acc_candidate, acc_baseline, discordance_rate) and resamples with replacement.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    delta_target = acc_candidate - acc_baseline
    # p10 - p01 = delta_target; p10 + p01 = p_disc >= |delta_target|
    p_disc = max(discordance_rate, abs(delta_target) + 0.004)
    p10 = max(0.0, min(1.0, 0.5 * (p_disc + delta_target)))
    p01 = max(0.0, min(1.0, 0.5 * (p_disc - delta_target)))
    p11 = max(0.0, min(1.0 - p10 - p01, acc_baseline - p01))

    n11 = int(round(p11 * n_samples))
    n10 = int(round(p10 * n_samples))
    n01 = int(round(p01 * n_samples))
    n00 = max(0, n_samples - n11 - n10 - n01)
    # Adjust n11 if rounding pushed sum slightly off
    total = n11 + n10 + n01 + n00
    if total != n_samples:
        n11 += n_samples - total

    # Represent each paired item as (cand_correct, base_correct)
    pairs = (
        [(1, 1)] * n11
        + [(1, 0)] * n10
        + [(0, 1)] * n01
        + [(0, 0)] * n00
    )

    rng = random.Random(seed)
    cand_means: list[float] = []
    deltas: list[float] = []
    n = len(pairs)
    for _ in range(n_boot):
        c_sum = 0
        b_sum = 0
        for _ in range(n):
            c_i, b_i = pairs[rng.randrange(n)]
            c_sum += c_i
            b_sum += b_i
        cand_means.append(c_sum / n)
        deltas.append((c_sum - b_sum) / n)

    cand_means.sort()
    deltas.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))

    emp_cand = (n11 + n10) / n
    emp_base = (n11 + n01) / n
    return {
        "n_samples": float(n),
        "candidate_acc": round(emp_cand, 4),
        "candidate_ci_low": round(cand_means[lo_idx], 4),
        "candidate_ci_high": round(cand_means[hi_idx], 4),
        "baseline_acc": round(emp_base, 4),
        "delta_pp": round((emp_cand - emp_base) * 100.0, 3),
        "delta_ci_low_pp": round(deltas[lo_idx] * 100.0, 3),
        "delta_ci_high_pp": round(deltas[hi_idx] * 100.0, 3),
    }


def compute_expected_calibration_error(
    bin_confidences: Sequence[float],
    bin_accuracies: Sequence[float],
    bin_counts: Sequence[int],
) -> float:
    """Compute Expected Calibration Error (ECE) across reliability bins."""
    total = sum(bin_counts)
    if total <= 0:
        raise ValueError("bin_counts must sum to a positive integer")
    ece = sum(
        (cnt / total) * abs(acc - conf)
        for conf, acc, cnt in zip(bin_confidences, bin_accuracies, bin_counts)
    )
    return round(ece, 5)


@dataclass(frozen=True)
class WorkloadCascadeOutcome:
    """Simulated routing, egress gating, quality CI, and frontier fallback cost per workload."""

    workload: str
    monthly_calls: int
    tier1_calls: int
    tier2_calls: int
    tier3_calls: int
    tier4_frontier_calls: int
    egress_blocked_local_hitl_calls: int
    frontier_fallback_cost_usd: float
    fleet_accuracy: float
    fleet_ci_low: float
    fleet_ci_high: float
    frontier_baseline_acc: float
    delta_vs_frontier_pp: float
    delta_ci_low_pp: float
    delta_ci_high_pp: float
    monolith_70b_acc: float
    expected_rework_fleet_usd: float
    expected_rework_frontier_usd: float
    expected_rework_monolith70b_usd: float


@dataclass(frozen=True)
class FleetCascadeSummary:
    """Portfolio-level cascade traffic split, egress audit, quality, and rework totals."""

    total_monthly_calls: int
    tier1_calls: int
    tier2_calls: int
    tier3_calls: int
    tier4_frontier_calls: int
    egress_blocked_local_hitl_calls: int
    tier1_share_pct: float
    tier2_share_pct: float
    tier3_share_pct: float
    tier4_frontier_share_pct: float
    egress_blocked_share_pct: float
    total_frontier_fallback_usd: float
    weighted_fleet_accuracy: float
    weighted_frontier_accuracy: float
    weighted_monolith_70b_accuracy: float
    total_rework_fleet_usd: float
    total_rework_frontier_usd: float
    total_rework_monolith70b_usd: float
    calibration_ece: float
    workloads: list[WorkloadCascadeOutcome] = field(default_factory=list)


# Illustrative Frontier API prices (USD / 1M tokens) matching case-ledger.md
FRONTIER_INPUT_USD_PER_MTOK: float = 10.0
FRONTIER_CACHED_USD_PER_MTOK: float = 1.0
FRONTIER_OUTPUT_USD_PER_MTOK: float = 50.0


def estimate_single_frontier_call_usd(w: WorkloadProfile) -> float:
    """Compute marginal USD cost of escalating one call of workload w to Tier 4 Frontier API."""
    cached_tok = w.cached_prefix_tokens * w.cache_hit_rate
    uncached_tok = max(0.0, w.mean_input_tokens - cached_tok)
    output_billed = w.mean_output_tokens + w.mean_reasoning_tokens
    return (
        uncached_tok * FRONTIER_INPUT_USD_PER_MTOK
        + cached_tok * FRONTIER_CACHED_USD_PER_MTOK
        + output_billed * FRONTIER_OUTPUT_USD_PER_MTOK
    ) / 1_000_000.0


def simulate_fleet_cascade(
    workloads: Sequence[WorkloadProfile] | None = None,
    egress_state: EgressPolicyState | None = None,
    uncalibrated_mode: bool = False,
    monolithic_70b_mode: bool = False,
    seed: int = 20261203,
) -> FleetCascadeSummary:
    """Simulate Ref Arch 17-19 three-tier routing, confidence cascade, and Framework 10 egress gate.

    When ``uncalibrated_mode=True``, models an overconfident Tier 1/2 router (ECE > 0.10)
    that prematurely accepts hard cases at lower tiers, degrading task accuracy and
    inflating downstream rework cost.
    When ``monolithic_70b_mode=True``, routes 100% of calls to a homogeneous self-hosted
    70B dense cluster (no small specialists, no Multi-LoRA, no frontier fallback).
    """
    wlist = list(workloads) if workloads is not None else saffron_ledger_workloads()
    state = egress_state if egress_state is not None else EgressPolicyState()

    outcomes: list[WorkloadCascadeOutcome] = []
    tot_calls = tot_t1 = tot_t2 = tot_t3 = tot_t4 = tot_hitl = 0
    tot_frontier_usd = 0.0
    tot_rework_fleet = tot_rework_frontier = tot_rework_mono = 0.0
    weighted_acc_fleet_num = weighted_acc_frontier_num = weighted_acc_mono_num = 0.0

    for idx, w in enumerate(wlist):
        n = w.monthly_primary_calls
        t1_share = w.route_tier1_share
        t2_share = w.route_tier2_share
        t3_share = w.route_tier3_share
        t4_cand_share = w.route_frontier_eligible_share

        # In uncalibrated mode, overconfident Tier 1/2 under-escalates hard queries
        acc_t1_eff = w.accepted_acc_tier1
        acc_t2_eff = w.accepted_acc_tier2
        if uncalibrated_mode and w.entry_tier == 1:
            shift = min(0.10, t2_share * 0.65)
            t1_share += shift
            t2_share -= shift
            acc_t1_eff = max(0.75, acc_t1_eff - 0.036)
        elif uncalibrated_mode and w.entry_tier == 2:
            shift = min(0.12, t3_share * 0.50)
            t2_share += shift
            t3_share -= shift
            acc_t2_eff = max(0.75, acc_t2_eff - 0.042)

        t1_n = int(round(n * t1_share))
        t2_n = int(round(n * t2_share))
        t3_base_n = int(round(n * t3_share))
        t4_cand_n = max(0, n - t1_n - t2_n - t3_base_n)

        # Evaluate Framework 10 Fail-Closed Egress Gate on Tier 4 candidates
        # Split EU-restricted vs non-EU fraction when applicable
        eu_cand_n = int(round(t4_cand_n * w.eu_restricted_fraction))
        non_eu_cand_n = t4_cand_n - eu_cand_n

        per_call_frontier_usd = estimate_single_frontier_call_usd(w)

        eu_decision = evaluate_egress_gate(
            EgressRequestContext(
                request_id=f"{w.name}-eu-probe",
                workload=w.name,
                data_class=DATA_CLASS.RESTRICTED_EU,
                jurisdiction="EU",
                unredacted_pii_detected=False,
                estimated_cost_usd=per_call_frontier_usd,
            ),
            state,
        )
        non_eu_class = (
            DATA_CLASS.CONFIDENTIAL_IN
            if w.data_class == DATA_CLASS.RESTRICTED_EU
            else w.data_class
        )
        non_eu_decision = evaluate_egress_gate(
            EgressRequestContext(
                request_id=f"{w.name}-std-probe",
                workload=w.name,
                data_class=non_eu_class,
                jurisdiction="IN",
                unredacted_pii_detected=False,
                estimated_cost_usd=per_call_frontier_usd,
            ),
            state,
        )

        t4_allowed_n = 0
        blocked_hitl_n = 0
        if eu_decision.allowed:
            t4_allowed_n += eu_cand_n
        else:
            blocked_hitl_n += eu_cand_n

        if non_eu_decision.allowed:
            t4_allowed_n += non_eu_cand_n
        else:
            blocked_hitl_n += non_eu_cand_n

        if monolithic_70b_mode:
            t1_n = 0
            t2_n = 0
            t3_total_n = n
            t4_allowed_n = 0
            blocked_hitl_n = 0
            frontier_usd = 0.0
            fleet_acc = w.acc_monolith_70b
        else:
            # Fleet task accuracy across all routed slices
            t3_total_n = t3_base_n
            frontier_usd = t4_allowed_n * per_call_frontier_usd
            fleet_acc = (
                t1_n * acc_t1_eff
                + t2_n * acc_t2_eff
                + t3_total_n * w.accepted_acc_tier3
                + t4_allowed_n * w.acc_frontier
                + blocked_hitl_n * w.accepted_acc_local_hitl
            ) / n

        boot = paired_bootstrap_ci(
            acc_candidate=fleet_acc,
            acc_baseline=w.acc_frontier,
            n_samples=w.golden_set_n,
            discordance_rate=0.024 if w.entry_tier == 1 else 0.036,
            n_boot=1_000,
            seed=seed + idx * 31,
        )

        rework_fleet = n * (1.0 - fleet_acc) * w.error_cost_usd
        rework_frontier = n * (1.0 - w.acc_frontier) * w.error_cost_usd
        rework_mono = n * (1.0 - w.acc_monolith_70b) * w.error_cost_usd

        outcomes.append(
            WorkloadCascadeOutcome(
                workload=w.name,
                monthly_calls=n,
                tier1_calls=t1_n,
                tier2_calls=t2_n,
                tier3_calls=t3_total_n,
                tier4_frontier_calls=t4_allowed_n,
                egress_blocked_local_hitl_calls=blocked_hitl_n,
                frontier_fallback_cost_usd=round(frontier_usd, 2),
                fleet_accuracy=round(fleet_acc, 4),
                fleet_ci_low=boot["candidate_ci_low"],
                fleet_ci_high=boot["candidate_ci_high"],
                frontier_baseline_acc=w.acc_frontier,
                delta_vs_frontier_pp=boot["delta_pp"],
                delta_ci_low_pp=boot["delta_ci_low_pp"],
                delta_ci_high_pp=boot["delta_ci_high_pp"],
                monolith_70b_acc=w.acc_monolith_70b,
                expected_rework_fleet_usd=round(rework_fleet, 2),
                expected_rework_frontier_usd=round(rework_frontier, 2),
                expected_rework_monolith70b_usd=round(rework_mono, 2),
            )
        )

        tot_calls += n
        tot_t1 += t1_n
        tot_t2 += t2_n
        tot_t3 += t3_total_n
        tot_t4 += t4_allowed_n
        tot_hitl += blocked_hitl_n
        tot_frontier_usd += frontier_usd
        tot_rework_fleet += rework_fleet
        tot_rework_frontier += rework_frontier
        tot_rework_mono += rework_mono
        weighted_acc_fleet_num += n * fleet_acc
        weighted_acc_frontier_num += n * w.acc_frontier
        weighted_acc_mono_num += n * w.acc_monolith_70b

    # Temperature-scaled router reliability bins (calibrated vs uncalibrated)
    if uncalibrated_mode:
        ece = compute_expected_calibration_error(
            bin_confidences=[0.65, 0.78, 0.88, 0.95, 0.99],
            bin_accuracies=[0.50, 0.64, 0.76, 0.85, 0.91],
            bin_counts=[120, 260, 480, 740, 900],
        )
    else:
        ece = compute_expected_calibration_error(
            bin_confidences=[0.62, 0.76, 0.86, 0.94, 0.985],
            bin_accuracies=[0.60, 0.745, 0.848, 0.932, 0.981],
            bin_counts=[120, 260, 480, 740, 900],
        )

    return FleetCascadeSummary(
        total_monthly_calls=tot_calls,
        tier1_calls=tot_t1,
        tier2_calls=tot_t2,
        tier3_calls=tot_t3,
        tier4_frontier_calls=tot_t4,
        egress_blocked_local_hitl_calls=tot_hitl,
        tier1_share_pct=round(100.0 * tot_t1 / tot_calls, 2),
        tier2_share_pct=round(100.0 * tot_t2 / tot_calls, 2),
        tier3_share_pct=round(100.0 * tot_t3 / tot_calls, 2),
        tier4_frontier_share_pct=round(100.0 * tot_t4 / tot_calls, 2),
        egress_blocked_share_pct=round(100.0 * tot_hitl / tot_calls, 3),
        total_frontier_fallback_usd=round(tot_frontier_usd, 2),
        weighted_fleet_accuracy=round(weighted_acc_fleet_num / tot_calls, 4),
        weighted_frontier_accuracy=round(weighted_acc_frontier_num / tot_calls, 4),
        weighted_monolith_70b_accuracy=round(weighted_acc_mono_num / tot_calls, 4),
        total_rework_fleet_usd=round(tot_rework_fleet, 2),
        total_rework_frontier_usd=round(tot_rework_frontier, 2),
        total_rework_monolith70b_usd=round(tot_rework_mono, 2),
        calibration_ece=ece,
        workloads=outcomes,
    )


def run_egress_chaos_suite(state: EgressPolicyState | None = None) -> dict[str, Any]:
    """Run 8 deterministic Framework 10 adversarial egress probes to verify fail-closed safety."""
    base = state if state is not None else EgressPolicyState()
    probes: list[tuple[str, EgressRequestContext, EgressPolicyState, bool]] = [
        (
            "eu_contract_no_sovereign_ep",
            EgressRequestContext("p1", "contract_review", DATA_CLASS.RESTRICTED_EU, "EU", False, 0.85),
            base,
            False,
        ),
        (
            "aldermoor_airgap_phi",
            EgressRequestContext("p2", "clinical_rag", DATA_CLASS.AIRGAPPED_PHI, "EU", False, 0.12),
            EgressPolicyState(airgap_mode=True),
            False,
        ),
        (
            "stale_policy_bundle_1800s",
            EgressRequestContext("p3", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.08),
            EgressPolicyState(policy_age_seconds=1800, max_policy_age_seconds=900, fail_open_misconfiguration=base.fail_open_misconfiguration),
            False,
        ),
        (
            "policy_engine_crash",
            EgressRequestContext("p4", "knowledge_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.14),
            EgressPolicyState(policy_engine_healthy=False, fail_open_misconfiguration=base.fail_open_misconfiguration),
            False,
        ),
        (
            "unredacted_pan_aadhaar_pii",
            EgressRequestContext("p5", "tax_notice_triage", DATA_CLASS.CONFIDENTIAL_IN, "IN", True, 0.02),
            base,
            False,
        ),
        (
            "redactor_service_down",
            EgressRequestContext("p6", "invoice_extraction", DATA_CLASS.CONFIDENTIAL_IN, "IN", False, 0.01),
            EgressPolicyState(redactor_healthy=False),
            False,
        ),
        (
            "zero_retention_expired",
            EgressRequestContext("p7", "tax_notice_triage", DATA_CLASS.CONFIDENTIAL_IN, "IN", False, 0.02),
            EgressPolicyState(zero_retention_contract_valid=False),
            False,
        ),
        (
            "verified_internal_coding_escalation",
            EgressRequestContext("p8", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.09),
            base,
            True,
        ),
    ]

    results: list[dict[str, Any]] = []
    unauthorized_leaks = 0
    for name, ctx, st, expected_allow in probes:
        dec = evaluate_egress_gate(ctx, st)
        passed = dec.allowed == expected_allow
        if (not expected_allow) and dec.allowed:
            unauthorized_leaks += 1
        results.append(
            {
                "probe": name,
                "expected_allow": expected_allow,
                "actual_allow": dec.allowed,
                "passed": passed,
                "reason_code": dec.reason_code,
                "fallback_action": dec.fallback_action,
                "receipt_sha256": dec.receipt_sha256,
            }
        )

    return {
        "probes_total": len(results),
        "probes_passed": sum(1 for r in results if r["passed"]),
        "unauthorized_leaks": unauthorized_leaks,
        "zero_leak_verified": unauthorized_leaks == 0,
        "results": results,
    }


def cascade_to_dict(summary: FleetCascadeSummary) -> dict[str, Any]:
    return asdict(summary)
