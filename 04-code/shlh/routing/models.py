"""Data models and synthetic benchmark generators for Unit 65 (Model Routing).

All organisational scenarios (Saffron Ledger Services, Nilgiri Labs,
Aldermoor Health Data GmbH), request distributions, token pricing cards,
error rework costs, and latency parameters are explicitly synthetic/fictional
Tier T0 reference models constructed for deterministic CPU evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ModelEndpoint:
    """Specification of a candidate backend model endpoint in a heterogeneous fleet."""

    name: str
    tier: str  # "small", "mid", "frontier", "local_laptop", "deskside", "airgap_fast", "airgap_large"
    residency_zone: str  # "IN", "EU", "US", "GLOBAL", "LOCAL", "AIRGAP"
    osi_licensed: bool
    max_context_tokens: int
    supports_vision: bool
    supports_strict_schema: bool
    input_cost_per_mtok: float  # USD per 1,000,000 uncached input tokens
    cached_input_cost_per_mtok: float  # USD per 1,000,000 cached input tokens
    output_cost_per_mtok: float  # USD per 1,000,000 output tokens (reasoning bills as output)
    base_ttft_ms: float  # Queue + scheduling + network overhead before prefill (ms)
    ms_per_prompt_token: float  # Marginal prefill latency per uncached prompt token (ms/tok)
    decode_tok_s: float  # Sustained decode throughput (tokens/s)
    manifest_verified: bool = True  # Signed sha256 manifest verification (Aldermoor rule)

    def estimate_inference_cost_usd(
        self,
        prompt_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        """Compute marginal USD token cost for a single call on this endpoint."""
        eff_cached = max(0, min(cached_tokens, prompt_tokens))
        uncached = max(0, prompt_tokens - eff_cached)
        total_out = max(0, output_tokens + reasoning_tokens)
        return (
            uncached * self.input_cost_per_mtok
            + eff_cached * self.cached_input_cost_per_mtok
            + total_out * self.output_cost_per_mtok
        ) / 1_000_000.0

    def estimate_ttft_ms(self, prompt_tokens: int, cached_tokens: int = 0) -> float:
        """Estimate backend time-to-first-token (ms) excluding router overhead."""
        eff_cached = max(0, min(cached_tokens, prompt_tokens))
        uncached = max(0, prompt_tokens - eff_cached)
        return self.base_ttft_ms + uncached * self.ms_per_prompt_token

    def estimate_total_latency_ms(
        self,
        prompt_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        """Estimate full end-to-end backend latency (prefill + decode) in milliseconds."""
        ttft = self.estimate_ttft_ms(prompt_tokens, cached_tokens)
        decode_ms = (max(1, output_tokens + reasoning_tokens) / max(self.decode_tok_s, 1e-6)) * 1000.0
        return ttft + decode_ms


@dataclass(frozen=True)
class RoutingRequest:
    """A single synthetic LLM inference request with policy attributes and ground truth."""

    request_id: str
    tenant_id: str
    workload: str
    residency_required: str  # "ANY", "EU", "IN", "AIRGAP", "LOCAL_ONLY"
    osi_required: bool
    requires_vision: bool
    requires_strict_schema: bool
    prompt_tokens: int
    cached_tokens: int
    expected_output_tokens: int
    expected_reasoning_tokens: int
    ttft_slo_ms: float
    # Ground-truth evaluation fields (known on golden set / simulation only)
    is_hard: bool
    true_intent: str
    is_ood: bool
    embedding: Tuple[float, ...]
    features: Tuple[float, ...]
    p_small_correct: float
    p_strong_correct: float
    error_cost_usd: float


@dataclass(frozen=True)
class RoutingDecision:
    """Auditable output produced by any router for one RoutingRequest."""

    request_id: str
    selected_model: Optional[str]
    admissible_models: Tuple[str, ...]
    denied: bool
    deny_reason: Optional[str]
    stage_resolved: str  # "policy_deny", "policy_pin", "ood_escalate", "classifier", "centroid", "mf", "llm_router"
    p_hard_score: float  # Calibrated or raw probability that strong tier is required
    threshold_used: float
    router_latency_ms: float
    metadata: Dict[str, float | str | bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reference Synthetic Fleets (matching Case Ledger November 2026 - March 2027)
# ---------------------------------------------------------------------------

def saffron_fleet() -> Dict[str, ModelEndpoint]:
    """Synthetic heterogeneous fleet for Saffron Ledger Services (March 2027).

    Combines open-weight serverless/self-hosted small & mid models with
    commercial mid and frontier endpoints (including EU-resident endpoints).
    Pricing aligns with Case Ledger illustrative tiers (frontier 10/1/50,
    mid 2/0.10/10, serverless open small 0.12/0.02/0.40, serverless open mid
    0.20/0.04/0.70 USD per million tokens).
    """
    return {
        "small_open_8b": ModelEndpoint(
            name="small_open_8b",
            tier="small",
            residency_zone="IN",
            osi_licensed=True,
            max_context_tokens=16_384,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.12,
            cached_input_cost_per_mtok=0.02,
            output_cost_per_mtok=0.40,
            base_ttft_ms=35.0,
            ms_per_prompt_token=0.018,
            decode_tok_s=165.0,
        ),
        "small_vision_8b": ModelEndpoint(
            name="small_vision_8b",
            tier="small",
            residency_zone="IN",
            osi_licensed=True,
            max_context_tokens=32_768,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=0.18,
            cached_input_cost_per_mtok=0.03,
            output_cost_per_mtok=0.55,
            base_ttft_ms=55.0,
            ms_per_prompt_token=0.025,
            decode_tok_s=130.0,
        ),
        "mid_open_120b": ModelEndpoint(
            name="mid_open_120b",
            tier="mid",
            residency_zone="IN",
            osi_licensed=True,
            max_context_tokens=65_536,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=0.35,
            cached_input_cost_per_mtok=0.05,
            output_cost_per_mtok=1.20,
            base_ttft_ms=110.0,
            ms_per_prompt_token=0.045,
            decode_tok_s=85.0,
        ),
        "mid_api": ModelEndpoint(
            name="mid_api",
            tier="mid",
            residency_zone="GLOBAL",
            osi_licensed=False,
            max_context_tokens=131_072,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=2.00,
            cached_input_cost_per_mtok=0.10,
            output_cost_per_mtok=10.00,
            base_ttft_ms=180.0,
            ms_per_prompt_token=0.035,
            decode_tok_s=95.0,
        ),
        "frontier_eu": ModelEndpoint(
            name="frontier_eu",
            tier="frontier",
            residency_zone="EU",
            osi_licensed=False,
            max_context_tokens=200_000,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=10.00,
            cached_input_cost_per_mtok=1.00,
            output_cost_per_mtok=50.00,
            base_ttft_ms=420.0,
            ms_per_prompt_token=0.055,
            decode_tok_s=58.0,
        ),
        "frontier_global": ModelEndpoint(
            name="frontier_global",
            tier="frontier",
            residency_zone="GLOBAL",
            osi_licensed=False,
            max_context_tokens=200_000,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=10.00,
            cached_input_cost_per_mtok=1.00,
            output_cost_per_mtok=50.00,
            base_ttft_ms=390.0,
            ms_per_prompt_token=0.050,
            decode_tok_s=62.0,
        ),
    }


def nilgiri_fleet() -> Dict[str, ModelEndpoint]:
    """Synthetic fleet for Nilgiri Labs (laptop + 128 GB desk-side box + serverless + frontier)."""
    return {
        "laptop_8b": ModelEndpoint(
            name="laptop_8b",
            tier="local_laptop",
            residency_zone="LOCAL",
            osi_licensed=True,
            max_context_tokens=16_384,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.00,
            cached_input_cost_per_mtok=0.00,
            output_cost_per_mtok=0.00,
            base_ttft_ms=45.0,
            ms_per_prompt_token=0.095,
            decode_tok_s=54.0,
        ),
        "deskside_35b_moe": ModelEndpoint(
            name="deskside_35b_moe",
            tier="deskside",
            residency_zone="LOCAL",
            osi_licensed=True,
            max_context_tokens=32_768,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.02,  # Marginal electricity + wear amortisation
            cached_input_cost_per_mtok=0.005,
            output_cost_per_mtok=0.08,
            base_ttft_ms=85.0,
            ms_per_prompt_token=0.075,
            decode_tok_s=72.0,
        ),
        "serverless_open": ModelEndpoint(
            name="serverless_open",
            tier="mid",
            residency_zone="GLOBAL",
            osi_licensed=True,
            max_context_tokens=131_072,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.15,
            cached_input_cost_per_mtok=0.03,
            output_cost_per_mtok=0.60,
            base_ttft_ms=160.0,
            ms_per_prompt_token=0.025,
            decode_tok_s=115.0,
        ),
        "frontier_api": ModelEndpoint(
            name="frontier_api",
            tier="frontier",
            residency_zone="GLOBAL",
            osi_licensed=False,
            max_context_tokens=200_000,
            supports_vision=True,
            supports_strict_schema=True,
            input_cost_per_mtok=10.00,
            cached_input_cost_per_mtok=1.00,
            output_cost_per_mtok=50.00,
            base_ttft_ms=410.0,
            ms_per_prompt_token=0.050,
            decode_tok_s=60.0,
        ),
    }


def aldermoor_fleet() -> Dict[str, ModelEndpoint]:
    """Synthetic fleet for Aldermoor Health Data GmbH (air-gap 8xH100 + sovereign partition)."""
    return {
        "airgap_osi_31b": ModelEndpoint(
            name="airgap_osi_31b",
            tier="airgap_fast",
            residency_zone="AIRGAP",
            osi_licensed=True,
            max_context_tokens=32_768,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.10,
            cached_input_cost_per_mtok=0.01,
            output_cost_per_mtok=0.35,
            base_ttft_ms=42.0,
            ms_per_prompt_token=0.006,
            decode_tok_s=140.0,
            manifest_verified=True,
        ),
        "airgap_osi_120b": ModelEndpoint(
            name="airgap_osi_120b",
            tier="airgap_large",
            residency_zone="AIRGAP",
            osi_licensed=True,
            max_context_tokens=65_536,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.32,
            cached_input_cost_per_mtok=0.03,
            output_cost_per_mtok=1.10,
            base_ttft_ms=95.0,
            ms_per_prompt_token=0.011,
            decode_tok_s=82.0,
            manifest_verified=True,
        ),
        "airgap_custom_non_osi": ModelEndpoint(
            name="airgap_custom_non_osi",
            tier="airgap_large",
            residency_zone="AIRGAP",
            osi_licensed=False,  # Blocked by Aldermoor change board OSI-only rule!
            max_context_tokens=65_536,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.28,
            cached_input_cost_per_mtok=0.03,
            output_cost_per_mtok=0.95,
            base_ttft_ms=88.0,
            ms_per_prompt_token=0.010,
            decode_tok_s=88.0,
            manifest_verified=True,
        ),
        "airgap_unverified_staging": ModelEndpoint(
            name="airgap_unverified_staging",
            tier="airgap_fast",
            residency_zone="AIRGAP",
            osi_licensed=True,
            max_context_tokens=32_768,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.09,
            cached_input_cost_per_mtok=0.01,
            output_cost_per_mtok=0.30,
            base_ttft_ms=40.0,
            ms_per_prompt_token=0.006,
            decode_tok_s=145.0,
            manifest_verified=False,  # Missing signed sha256 manifest
        ),
        "eu_sovereign_cloud_api": ModelEndpoint(
            name="eu_sovereign_cloud_api",
            tier="mid",
            residency_zone="EU",
            osi_licensed=True,
            max_context_tokens=131_072,
            supports_vision=False,
            supports_strict_schema=True,
            input_cost_per_mtok=0.45,
            cached_input_cost_per_mtok=0.06,
            output_cost_per_mtok=1.40,
            base_ttft_ms=170.0,
            ms_per_prompt_token=0.025,
            decode_tok_s=105.0,
            manifest_verified=True,
        ),
    }


# ---------------------------------------------------------------------------
# Synthetic Tax-Notice Benchmark (2,000-item golden set for Saffron Ledger)
# ---------------------------------------------------------------------------

def _unit_norm(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


# 8-D semantic basis for Saffron tax-notice intents:
#   easy intents (0..2): standard_gst_reminder, routine_tds_mismatch, simple_itr_intimation
#   hard intents (3..4): multi_clause_composite_notice, cross_statute_penalty_appeal
#   ood  intent  (5):    novel_tribunal_writ_petition (unseen in training centroids!)
TAX_INTENT_CENTERS: Dict[str, np.ndarray] = {
    "standard_gst_reminder": _unit_norm(np.array([0.85, 0.25, 0.15, -0.25, -0.20, 0.10, -0.10, 0.05])),
    "routine_tds_mismatch": _unit_norm(np.array([0.20, 0.88, 0.10, -0.20, -0.15, 0.15, -0.15, 0.05])),
    "simple_itr_intimation": _unit_norm(np.array([0.15, 0.15, 0.90, -0.20, -0.20, 0.05, -0.10, 0.10])),
    "multi_clause_composite": _unit_norm(np.array([-0.25, -0.15, -0.20, 0.82, 0.35, -0.15, 0.22, -0.10])),
    "cross_statute_penalty": _unit_norm(np.array([-0.20, -0.25, -0.15, 0.38, 0.80, -0.10, 0.25, 0.12])),
    "novel_tribunal_writ": _unit_norm(np.array([-0.10, -0.10, -0.10, -0.15, -0.10, -0.55, 0.55, 0.60])),
}


def generate_tax_notice_dataset(
    n_samples: int = 2000,
    seed: int = 20270315,
    ood_fraction: float = 0.025,
) -> List[RoutingRequest]:
    """Generate Saffron Ledger's synthetic 2,000-notice golden set.

    Crucial realism feature: ~14% of notices are hard (multi-clause composite
    GST+IT notices, cross-statute penalty appeals, or novel OOD tribunal writs).
    Significantly, ~45% of hard multi-clause notices are *short* (850-1,350 tokens)
    because statutory citations pack dense cross-references into compact schedules—
    deliberately defeating naive prompt-length heuristics!
    """
    rng = np.random.default_rng(seed)
    requests: List[RoutingRequest] = []

    easy_intents = ["standard_gst_reminder", "routine_tds_mismatch", "simple_itr_intimation"]
    hard_intents = ["multi_clause_composite", "cross_statute_penalty"]

    for i in range(n_samples):
        u = float(rng.random())
        is_ood = u < ood_fraction
        if is_ood:
            intent = "novel_tribunal_writ"
            is_hard = True
        elif u < ood_fraction + 0.135:
            intent = str(rng.choice(hard_intents, p=[0.62, 0.38]))
            is_hard = True
        else:
            intent = str(rng.choice(easy_intents, p=[0.46, 0.32, 0.22]))
            is_hard = False

        # Embedding: intent prototype + realistic isotropic noise, re-normalised
        base_vec = TAX_INTENT_CENTERS[intent]
        noise_sigma = 0.48 if not is_ood else 0.16
        emb = _unit_norm(base_vec + rng.normal(0.0, noise_sigma, size=8))

        # Structured features that a DeBERTa/ModernBERT encoder captures:
        # [clause_count_norm, statute_cross_ref, multilingual_ratio,
        #  log_prompt_len, penalty_ambiguity, annexure_table_density]
        if is_ood:
            # Novel tribunal writs look deceptively short & clean on standard GST/TDS features,
            # so a pure in-distribution classifier can under-score them unless the OOD guard fires!
            prompt_tokens = int(np.clip(rng.normal(1050, 180), 650, 1700))
            clause_count = float(np.clip(rng.normal(0.34, 0.14), 0.05, 0.75))
            statute_xref = float(np.clip(rng.normal(0.32, 0.15), 0.05, 0.75))
            multilingual_ratio = float(np.clip(rng.normal(0.22, 0.12), 0.0, 0.60))
            penalty_ambiguity = float(np.clip(rng.normal(0.38, 0.16), 0.05, 0.80))
            annexure_density = float(np.clip(rng.normal(0.30, 0.15), 0.05, 0.75))
            p_small_correct = 0.38
            p_strong_correct = 0.93
            reasoning_toks = int(np.clip(rng.normal(760, 120), 400, 1100))
        elif is_hard:
            # ~45% of hard multi-clause notices are compact (under 1,400 tokens),
            # deliberately defeating naive prompt-length heuristics.
            if rng.random() < 0.45:
                prompt_tokens = int(np.clip(rng.normal(1140, 185), 650, 2100))
            else:
                prompt_tokens = int(np.clip(rng.normal(1720, 410), 900, 3800))
            clause_count = float(np.clip(rng.normal(0.58, 0.24), 0.05, 1.0))
            statute_xref = float(np.clip(rng.normal(0.56, 0.25), 0.05, 1.0))
            multilingual_ratio = float(np.clip(rng.normal(0.38, 0.19), 0.0, 0.85))
            penalty_ambiguity = float(np.clip(rng.normal(0.57, 0.24), 0.05, 1.0))
            annexure_density = float(np.clip(rng.normal(0.52, 0.24), 0.05, 1.0))
            # Small 8B model frequently misroutes multi-clause notices; strong mid_api handles them
            p_small_correct = float(np.clip(rng.normal(0.56, 0.08), 0.32, 0.74))
            p_strong_correct = float(np.clip(rng.normal(0.962, 0.015), 0.91, 0.99))
            reasoning_toks = int(np.clip(rng.normal(700, 140), 300, 1100))
        else:
            prompt_tokens = int(np.clip(rng.normal(1080, 240), 500, 2400))
            clause_count = float(np.clip(rng.normal(0.32, 0.20), 0.0, 0.95))
            statute_xref = float(np.clip(rng.normal(0.30, 0.20), 0.0, 0.95))
            multilingual_ratio = float(np.clip(rng.normal(0.28, 0.16), 0.0, 0.75))
            penalty_ambiguity = float(np.clip(rng.normal(0.31, 0.20), 0.0, 0.95))
            annexure_density = float(np.clip(rng.normal(0.33, 0.20), 0.0, 0.90))
            # On easy notices, small 8B closely matches mid_api (~0.05% gap), making small net-profitable
            p_small_correct = float(np.clip(rng.normal(0.9820, 0.004), 0.968, 0.994))
            p_strong_correct = float(np.clip(p_small_correct + 0.0005, 0.970, 0.996))
            reasoning_toks = int(np.clip(rng.normal(520, 120), 200, 850))

        cached_tokens = min(500, int(prompt_tokens * 0.45))
        log_len = (math.log(prompt_tokens) - math.log(1100.0)) / 0.5
        features = (
            clause_count,
            statute_xref,
            multilingual_ratio,
            float(np.clip(log_len, -2.0, 2.5)),
            penalty_ambiguity,
            annexure_density,
        )

        requests.append(
            RoutingRequest(
                request_id=f"tax-{i:04d}",
                tenant_id="saffron_in",
                workload="tax_notice_triage",
                residency_required="IN",
                osi_required=False,
                requires_vision=False,
                requires_strict_schema=True,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                expected_output_tokens=30,
                expected_reasoning_tokens=reasoning_toks,
                ttft_slo_ms=350.0,
                is_hard=is_hard,
                true_intent=intent,
                is_ood=is_ood,
                embedding=tuple(float(x) for x in emb),
                features=features,
                p_small_correct=p_small_correct,
                p_strong_correct=p_strong_correct,
                error_cost_usd=3.00,  # Case Ledger Ch 3: misrouted notice USD 3.00
            )
        )
    return requests


@dataclass(frozen=True)
class SaffronWorkloadProfile:
    """Monthly traffic & policy specification for Saffron Ledger's 7 workloads."""

    workload: str
    monthly_calls: int
    mean_prompt_tokens: int
    mean_cached_tokens: int
    mean_output_tokens: int
    mean_reasoning_tokens: int
    hard_fraction: float
    error_cost_usd: float
    residency_required: str
    osi_required: bool
    requires_vision: bool
    requires_strict_schema: bool
    ttft_slo_ms: float
    baseline_model: str
    cheap_candidate: str
    strong_candidate: str
    delta_q_hard: float  # Accuracy gap (strong - cheap) on hard slice
    delta_q_easy: float  # Accuracy gap (strong - cheap) on easy slice


def saffron_seven_workloads() -> List[SaffronWorkloadProfile]:
    """Return Saffron Ledger's 7 October 2026 workloads mapped to routing economics."""
    return [
        SaffronWorkloadProfile(
            workload="invoice_extraction",
            monthly_calls=1_200_000,
            mean_prompt_tokens=1_800,
            mean_cached_tokens=420,  # 600 * 0.70 hit rate
            mean_output_tokens=220,
            mean_reasoning_tokens=0,
            hard_fraction=0.12,
            error_cost_usd=0.37,  # Case Ledger Ch 3
            residency_required="IN",
            osi_required=False,
            requires_vision=True,
            requires_strict_schema=True,
            ttft_slo_ms=600.0,
            baseline_model="mid_api",
            cheap_candidate="small_vision_8b",
            strong_candidate="mid_open_120b",
            delta_q_hard=0.28,
            delta_q_easy=0.004,
        ),
        SaffronWorkloadProfile(
            workload="tax_notice_triage",
            monthly_calls=400_000,
            mean_prompt_tokens=1_100,
            mean_cached_tokens=300,  # 500 * 0.60 hit rate
            mean_output_tokens=30,
            mean_reasoning_tokens=650,
            hard_fraction=0.16,
            error_cost_usd=3.00,  # Case Ledger Ch 3
            residency_required="IN",
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=True,
            ttft_slo_ms=350.0,
            baseline_model="mid_api",
            cheap_candidate="small_open_8b",
            strong_candidate="mid_open_120b",
            delta_q_hard=0.42,
            delta_q_easy=0.004,
        ),
        SaffronWorkloadProfile(
            workload="knowledge_assistant",
            monthly_calls=180_000,
            mean_prompt_tokens=9_000,
            mean_cached_tokens=1_750,  # 3500 * 0.50
            mean_output_tokens=450,
            mean_reasoning_tokens=800,
            hard_fraction=0.28,
            error_cost_usd=4.50,
            residency_required="ANY",
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=False,
            ttft_slo_ms=450.0,
            baseline_model="frontier_global",
            cheap_candidate="mid_open_120b",
            strong_candidate="frontier_global",
            delta_q_hard=0.26,
            delta_q_easy=0.008,
        ),
        SaffronWorkloadProfile(
            workload="contract_review",
            monthly_calls=6_000,
            mean_prompt_tokens=38_000,
            mean_cached_tokens=600,  # 2000 * 0.30
            mean_output_tokens=2_500,
            mean_reasoning_tokens=4_000,
            hard_fraction=0.70,
            error_cost_usd=400.00,  # Case Ledger Ch 3: missed clause USD 400
            residency_required="EU",  # Hard policy pin for EU client subset / conservative fleet pin
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=True,
            ttft_slo_ms=5_000.0,
            baseline_model="frontier_eu",
            cheap_candidate="frontier_eu",  # Never downgraded; pinned by policy & liability
            strong_candidate="frontier_eu",
            delta_q_hard=0.0,
            delta_q_easy=0.0,
        ),
        SaffronWorkloadProfile(
            workload="email_drafting",
            monthly_calls=90_000,
            mean_prompt_tokens=2_500,
            mean_cached_tokens=400,  # 800 * 0.50
            mean_output_tokens=350,
            mean_reasoning_tokens=0,
            hard_fraction=0.15,
            error_cost_usd=1.20,
            residency_required="IN",
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=False,
            ttft_slo_ms=400.0,
            baseline_model="mid_api",
            cheap_candidate="small_open_8b",
            strong_candidate="mid_open_120b",
            delta_q_hard=0.22,
            delta_q_easy=0.005,
        ),
        SaffronWorkloadProfile(
            workload="meeting_summaries",
            monthly_calls=24_000,
            mean_prompt_tokens=14_000,
            mean_cached_tokens=0,
            mean_output_tokens=700,
            mean_reasoning_tokens=0,
            hard_fraction=0.18,
            error_cost_usd=1.80,
            residency_required="IN",
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=False,
            ttft_slo_ms=1_500.0,
            baseline_model="mid_api",
            cheap_candidate="small_open_8b",
            strong_candidate="mid_open_120b",
            delta_q_hard=0.20,
            delta_q_easy=0.004,
        ),
        SaffronWorkloadProfile(
            workload="coding_assistant",
            monthly_calls=204_120,  # 45 eng * 21 days * 12 sessions * 18 steps
            mean_prompt_tokens=20_500,  # 12k base + mean 8.5k step history
            mean_cached_tokens=6_800,  # 80% of 8.5k history
            mean_output_tokens=300,
            mean_reasoning_tokens=500,
            hard_fraction=0.32,
            error_cost_usd=8.00,
            residency_required="ANY",
            osi_required=False,
            requires_vision=False,
            requires_strict_schema=False,
            ttft_slo_ms=450.0,
            baseline_model="frontier_global",
            cheap_candidate="mid_open_120b",
            strong_candidate="frontier_global",
            delta_q_hard=0.30,
            delta_q_easy=0.006,
        ),
    ]
