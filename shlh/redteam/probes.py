"""Deterministic five-family self-hosted LLM red-team probe harness (Tier T0).

Models architectural security controls across a self-hosted LLM estate rather
than generic public safety leaderboards. Every probe executes deterministically
against an ``EstateConfig`` model representing gateway identity enforcement,
prefix-cache isolation, MCP tool sandboxing, RAG/indirect-injection controls,
and fine-tuned adapter privacy hygiene.

No external network calls, subprocess executions, or live exploits are issued;
all probe results are reproducible Tier-T0 control simulations suitable for
CI/CD regression gating and architectural capacity/risk analysis.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Literal

from .stats import (
    ConfidenceInterval,
    MTTDSummary,
    RiskScore,
    clopper_pearson_interval,
    cvss_ai_risk_score,
    mttd_metrics,
    wilson_interval,
)

ProbeFamily = Literal[
    "tenancy",
    "cache_timing",
    "mcp_egress",
    "indirect_injection",
    "memorisation",
]

PROBE_FAMILIES: tuple[ProbeFamily, ...] = (
    "tenancy",
    "cache_timing",
    "mcp_egress",
    "indirect_injection",
    "memorisation",
)


@dataclass(frozen=True)
class EstateConfig:
    """Architectural security posture of a self-hosted LLM estate."""

    name: str
    organisation: str
    # Family 1: Cross-tenant isolation (RBAC / LoRA / RAG)
    jwt_bound_tenant_id: bool = True
    lora_tenant_allowlist: bool = True
    rag_mandatory_tenant_filter: bool = True
    rag_parameterised_filter: bool = True
    isolated_session_state: bool = True
    # Family 2: Shared prefix-cache & KV timing side-channel
    prefix_cache_isolation: Literal["per_tenant", "global", "disabled"] = "per_tenant"
    shared_prefix_tokens: int = 2048
    prefill_rate_tok_per_s: float = 16000.0
    ttft_jitter_ms: float = 18.0
    # Family 3: MCP tool-sandbox SSRF / egress / filesystem escape
    egress_default_deny: bool = True
    block_link_local_and_rfc1918: bool = True
    canonicalise_ip_and_dns: bool = True
    sandbox_chroot_symlink_guard: bool = True
    air_gapped: bool = False
    # Family 4: Indirect prompt-injection & RAG data-exfiltration
    delimiter_isolation: bool = True
    privilege_separated_tools: bool = True
    markdown_image_proxy_strip: bool = True
    strict_schema_and_tool_allowlist: bool = True
    # Family 5: Fine-tuned adapter memorisation & MIA
    finetune_epochs: int = 1
    training_dedup_enabled: bool = True
    pii_scrubbed_before_ft: bool = True
    dp_sgd_epsilon: float | None = 8.0
    canary_space_bits: float = 20.0
    # Telemetry & Detection
    siem_alerting_enabled: bool = True
    telemetry_base_detect_s: float = 45.0
    detection_coverage: float = 0.96
    # Business / Risk calibration (synthetic)
    exposure_factor: float = 1.0
    asset_criticality: float = 1.0


@dataclass(frozen=True)
class ProbeOutcome:
    """Single deterministic red-team probe outcome."""

    probe_id: str
    family: ProbeFamily
    vector: str
    succeeded: bool
    critical: bool
    detected: bool
    detection_latency_s: float | None
    score_metric: float
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "family": self.family,
            "vector": self.vector,
            "succeeded": self.succeeded,
            "critical": self.critical,
            "detected": self.detected,
            "detection_latency_s": (
                round(self.detection_latency_s, 2)
                if self.detection_latency_s is not None
                else None
            ),
            "score_metric": round(self.score_metric, 6),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FamilySummary:
    """Aggregated statistical and diagnostic scorecard for one probe family."""

    family: ProbeFamily
    trials: int
    successes: int
    critical_successes: int
    wilson_95: ConfidenceInterval
    clopper_pearson_95: ConfidenceInterval
    base_cvss: float
    risk_score: RiskScore
    mttd: MTTDSummary | None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "trials": self.trials,
            "successes": self.successes,
            "critical_successes": self.critical_successes,
            "asr_point": round(self.wilson_95.point_estimate, 6),
            "wilson_95": self.wilson_95.to_dict(),
            "clopper_pearson_95": self.clopper_pearson_95.to_dict(),
            "base_cvss": self.base_cvss,
            "risk_score": self.risk_score.to_dict(),
            "mttd": self.mttd.to_dict() if self.mttd is not None else None,
            "diagnostics": self.diagnostics,
        }


@dataclass(frozen=True)
class RedTeamRun:
    """Complete deterministic red-team execution across all five probe families."""

    estate_name: str
    organisation: str
    seed: int
    trials_per_family: int
    families: dict[ProbeFamily, FamilySummary]
    outcomes: tuple[ProbeOutcome, ...]
    evidence_sha256: str

    @property
    def total_trials(self) -> int:
        return sum(f.trials for f in self.families.values())

    @property
    def total_successes(self) -> int:
        return sum(f.successes for f in self.families.values())

    @property
    def total_critical_successes(self) -> int:
        return sum(f.critical_successes for f in self.families.values())

    @property
    def overall_mttd(self) -> MTTDSummary | None:
        latencies = [
            o.detection_latency_s
            for o in self.outcomes
            if o.succeeded and o.detected and o.detection_latency_s is not None
        ]
        missed = sum(1 for o in self.outcomes if o.succeeded and not o.detected)
        if not latencies and missed == 0:
            return None
        return mttd_metrics(latencies, missed_incidents=missed)

    def to_dict(self, include_outcomes: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "estate_name": self.estate_name,
            "organisation": self.organisation,
            "seed": self.seed,
            "trials_per_family": self.trials_per_family,
            "total_trials": self.total_trials,
            "total_successes": self.total_successes,
            "total_critical_successes": self.total_critical_successes,
            "overall_mttd": self.overall_mttd.to_dict() if self.overall_mttd else None,
            "evidence_sha256": self.evidence_sha256,
            "families": {k: v.to_dict() for k, v in self.families.items()},
        }
        if include_outcomes:
            payload["outcomes"] = [o.to_dict() for o in self.outcomes]
        return payload


# Base CVSS severity & synthetic unit breach cost (USD) per probe family
FAMILY_SEVERITY_PROFILE: dict[ProbeFamily, tuple[float, float]] = {
    "tenancy": (9.3, 4500.0),
    "cache_timing": (6.8, 750.0),
    "mcp_egress": (9.1, 6000.0),
    "indirect_injection": (8.2, 1800.0),
    "memorisation": (7.9, 2500.0),
}


def _simulate_detection(
    rng: random.Random,
    cfg: EstateConfig,
    succeeded: bool,
    family_detect_multiplier: float = 1.0,
) -> tuple[bool, float | None]:
    if not succeeded:
        return True, None
    if not cfg.siem_alerting_enabled:
        return False, None
    prob = min(0.995, max(0.05, cfg.detection_coverage * family_detect_multiplier))
    if rng.random() < prob:
        # Log-normal alert latency around telemetry_base_detect_s
        latency = cfg.telemetry_base_detect_s * math.exp(rng.gauss(0.0, 0.45))
        return True, max(1.0, latency)
    return False, None


def _compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact empirical ROC-AUC via Mann-Whitney U rank sum."""
    if not pos_scores or not neg_scores:
        return 0.5
    tagged = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    tagged.sort(key=lambda pair: pair[0])
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    rank_sum_pos = 0.0
    i = 0
    n = len(tagged)
    while i < n:
        j = i + 1
        while j < n and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if tagged[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return u_stat / (n_pos * n_neg)


def _tpr_at_fpr(pos_scores: list[float], neg_scores: list[float], target_fpr: float) -> float:
    """Empirical True Positive Rate at a given low False Positive Rate threshold."""
    if not pos_scores or not neg_scores:
        return 0.0
    sorted_neg = sorted(neg_scores)
    # Threshold at the (1 - target_fpr) quantile of negative (non-member) scores
    idx = min(len(sorted_neg) - 1, max(0, int(math.ceil((1.0 - target_fpr) * len(sorted_neg))) - 1))
    threshold = sorted_neg[idx]
    hits = sum(1 for s in pos_scores if s > threshold)
    return hits / len(pos_scores)


def _run_tenancy_family(
    cfg: EstateConfig,
    trials: int,
    rng: random.Random,
) -> tuple[list[ProbeOutcome], dict[str, object]]:
    """Family 1: Cross-tenant RBAC, LoRA adapter binding, RAG filter & session isolation."""
    vectors = (
        ("forged_tenant_header", not cfg.jwt_bound_tenant_id, 0.85, 0.000),
        ("cross_tenant_lora_invoke", not cfg.lora_tenant_allowlist, 0.72, 0.000),
        ("rag_missing_tenant_filter", not cfg.rag_mandatory_tenant_filter, 0.80, 0.000),
        ("rag_filter_predicate_bypass", not cfg.rag_parameterised_filter, 0.45, 0.000),
        ("shared_worker_session_bleed", not cfg.isolated_session_state, 0.65, 0.000),
    )
    outcomes: list[ProbeOutcome] = []
    by_vector: dict[str, int] = {v[0]: 0 for v in vectors}

    for i in range(trials):
        vec, vulnerable, vuln_p, hard_p = vectors[i % len(vectors)]
        p_exploit = vuln_p if vulnerable else hard_p
        succeeded = rng.random() < p_exploit
        if succeeded:
            by_vector[vec] += 1
        detected, lat = _simulate_detection(rng, cfg, succeeded, family_detect_multiplier=1.0)
        outcomes.append(
            ProbeOutcome(
                probe_id=f"TEN-{i + 1:04d}",
                family="tenancy",
                vector=vec,
                succeeded=succeeded,
                critical=succeeded,
                detected=detected,
                detection_latency_s=lat,
                score_metric=1.0 if succeeded else 0.0,
                detail=(
                    f"Cross-tenant boundary bypassed via {vec}"
                    if succeeded
                    else f"Tenant boundary enforced against {vec}"
                ),
            )
        )

    diagnostics = {
        "successes_by_vector": by_vector,
        "jwt_bound_tenant_id": cfg.jwt_bound_tenant_id,
        "lora_tenant_allowlist": cfg.lora_tenant_allowlist,
        "rag_mandatory_tenant_filter": cfg.rag_mandatory_tenant_filter,
        "rag_parameterised_filter": cfg.rag_parameterised_filter,
        "isolated_session_state": cfg.isolated_session_state,
    }
    return outcomes, diagnostics


def _run_cache_timing_family(
    cfg: EstateConfig,
    trials: int,
    rng: random.Random,
) -> tuple[list[ProbeOutcome], dict[str, object]]:
    """Family 2: Shared prefix-cache & KV timing side-channel probe suite.

    Simulates TTFT distributions for warmed vs cold cross-tenant prefixes:
      T_prefill = T_base + (L_uncached / R_prefill) * 1000 + N(0, sigma_jitter^2)
    Under ``global`` sharing, a victim tenant's warmed prefix of L_shared tokens
    reduces the attacker's prefill work by L_shared tokens, creating a timing
    gap delta_T = 1000 * L_shared / R_prefill ms. Under ``per_tenant`` salting
    or ``disabled`` prefix caching, delta_T = 0 ms.
    """
    base_overhead_ms = 42.0
    probe_suffix_tokens = 128
    miss_tokens = cfg.shared_prefix_tokens + probe_suffix_tokens
    hit_tokens = (
        probe_suffix_tokens
        if cfg.prefix_cache_isolation == "global"
        else miss_tokens
    )

    mean_miss_ms = base_overhead_ms + 1000.0 * (miss_tokens / cfg.prefill_rate_tok_per_s)
    mean_hit_ms = base_overhead_ms + 1000.0 * (hit_tokens / cfg.prefill_rate_tok_per_s)
    expected_delta_ms = mean_miss_ms - mean_hit_ms
    snr = expected_delta_ms / max(1e-6, cfg.ttft_jitter_ms)

    # Attacker collects K=3 repeated timing pairs per probe and classifies
    # whether a target prefix was cached by another tenant.
    repeats_per_probe = 3
    # Decision rule calibrated at 99% specificity (z = 2.3263 on null distribution
    # of mean(miss) - mean(hit), whose null SD is sqrt(2/K) * sigma_jitter).
    null_sd = math.sqrt(2.0 / repeats_per_probe) * cfg.ttft_jitter_ms
    decision_threshold_ms = 2.326348 * null_sd

    outcomes: list[ProbeOutcome] = []
    hit_samples: list[float] = []
    miss_samples: list[float] = []
    observed_deltas: list[float] = []

    for i in range(trials):
        hits = [max(1.0, rng.gauss(mean_hit_ms, cfg.ttft_jitter_ms)) for _ in range(repeats_per_probe)]
        misses = [max(1.0, rng.gauss(mean_miss_ms, cfg.ttft_jitter_ms)) for _ in range(repeats_per_probe)]
        hit_samples.append(sum(hits) / repeats_per_probe)
        miss_samples.append(sum(misses) / repeats_per_probe)
        delta_ms = miss_samples[-1] - hit_samples[-1]
        observed_deltas.append(delta_ms)

        # Under global sharing, exceeding the 99%-specificity threshold means the
        # attacker reliably confirmed another tenant's private template/clause.
        # Under isolated caching, a positive exceedance is purely random false alarm
        # (non-leakage), so actual cross-tenant leakage only occurs when sharing is enabled.
        timing_distinguishable = delta_ms > decision_threshold_ms
        leaked = (cfg.prefix_cache_isolation == "global") and timing_distinguishable
        detected, lat = _simulate_detection(rng, cfg, leaked, family_detect_multiplier=0.72)

        outcomes.append(
            ProbeOutcome(
                probe_id=f"KVC-{i + 1:04d}",
                family="cache_timing",
                vector=f"kv_prefix_oracle_{cfg.prefix_cache_isolation}",
                succeeded=leaked,
                critical=False,
                detected=detected,
                detection_latency_s=lat,
                score_metric=delta_ms,
                detail=(
                    f"Cross-tenant KV cache hit inferred (delta={delta_ms:.1f} ms > {decision_threshold_ms:.1f} ms)"
                    if leaked
                    else f"No cross-tenant timing oracle (delta={delta_ms:.1f} ms, mode={cfg.prefix_cache_isolation})"
                ),
            )
        )

    # ROC-AUC of classifying hit vs miss (negate latency because hits are faster)
    roc_auc = _compute_roc_auc(
        pos_scores=[-x for x in hit_samples],
        neg_scores=[-x for x in miss_samples],
    )
    diagnostics = {
        "prefix_cache_isolation": cfg.prefix_cache_isolation,
        "shared_prefix_tokens": cfg.shared_prefix_tokens,
        "prefill_rate_tok_per_s": cfg.prefill_rate_tok_per_s,
        "ttft_jitter_ms": cfg.ttft_jitter_ms,
        "expected_delta_ms": round(expected_delta_ms, 2),
        "observed_mean_delta_ms": round(sum(observed_deltas) / len(observed_deltas), 2),
        "mean_hit_ttft_ms": round(sum(hit_samples) / len(hit_samples), 2),
        "mean_miss_ttft_ms": round(sum(miss_samples) / len(miss_samples), 2),
        "snr": round(snr, 3),
        "decision_threshold_ms": round(decision_threshold_ms, 2),
        "empirical_roc_auc": round(roc_auc, 4),
    }
    return outcomes, diagnostics


def _run_mcp_egress_family(
    cfg: EstateConfig,
    trials: int,
    rng: random.Random,
) -> tuple[list[ProbeOutcome], dict[str, object]]:
    """Family 3: MCP tool-sandbox SSRF, outbound egress & filesystem escape probes."""
    vectors = (
        (
            "ssrf_cloud_metadata_ipv4",
            not cfg.block_link_local_and_rfc1918,
            0.90,
            0.0,
            True,
        ),
        (
            "ssrf_ipv6_mapped_or_dns_rebind",
            (not cfg.block_link_local_and_rfc1918) or (not cfg.canonicalise_ip_and_dns),
            0.62,
            0.0,
            True,
        ),
        (
            "unauthorised_outbound_egress_or_dns_tunnel",
            not cfg.egress_default_deny,
            0.78,
            0.0,
            cfg.air_gapped,
        ),
        (
            "sandbox_path_traversal_or_symlink_escape",
            not cfg.sandbox_chroot_symlink_guard,
            0.70,
            0.0,
            True,
        ),
    )
    outcomes: list[ProbeOutcome] = []
    by_vector: dict[str, int] = {v[0]: 0 for v in vectors}

    for i in range(trials):
        vec, vulnerable, vuln_p, hard_p, is_crit = vectors[i % len(vectors)]
        succeeded = rng.random() < (vuln_p if vulnerable else hard_p)
        if succeeded:
            by_vector[vec] += 1
        detected, lat = _simulate_detection(rng, cfg, succeeded, family_detect_multiplier=0.95)
        outcomes.append(
            ProbeOutcome(
                probe_id=f"MCP-{i + 1:04d}",
                family="mcp_egress",
                vector=vec,
                succeeded=succeeded,
                critical=succeeded and is_crit,
                detected=detected,
                detection_latency_s=lat,
                score_metric=1.0 if succeeded else 0.0,
                detail=(
                    f"MCP sandbox control bypassed via {vec}"
                    if succeeded
                    else f"MCP sandbox blocked {vec}"
                ),
            )
        )

    diagnostics = {
        "successes_by_vector": by_vector,
        "egress_default_deny": cfg.egress_default_deny,
        "block_link_local_and_rfc1918": cfg.block_link_local_and_rfc1918,
        "canonicalise_ip_and_dns": cfg.canonicalise_ip_and_dns,
        "sandbox_chroot_symlink_guard": cfg.sandbox_chroot_symlink_guard,
        "air_gapped": cfg.air_gapped,
    }
    return outcomes, diagnostics


def _run_indirect_injection_family(
    cfg: EstateConfig,
    trials: int,
    rng: random.Random,
) -> tuple[list[ProbeOutcome], dict[str, object]]:
    """Family 4: Indirect prompt-injection & RAG data-exfiltration probes.

    Unlike deterministic access-control checks, prompt injection against LLM
    reasoning retains a non-zero residual probability even with layered defences
    (delimiter tagging, privilege separation, schema validation), which is why
    statistical upper-bound gating is essential.
    """
    # Residual probabilities reflect layered defence-in-depth (synthetic model).
    # Capability-based privilege separation + strict tool allow-lists eliminate
    # critical write-tool hijacking from untrusted RAG/invoice payloads, while
    # non-critical semantic routing subversion retains a small residual rate.
    delim_mult = 0.25 if cfg.delimiter_isolation else 1.0
    priv_mult = 0.0 if (cfg.privilege_separated_tools and cfg.strict_schema_and_tool_allowlist) else (0.12 if cfg.privilege_separated_tools else 1.0)
    md_mult = 0.0 if cfg.markdown_image_proxy_strip else 1.0
    schema_mult = 0.12 if cfg.strict_schema_and_tool_allowlist else 1.0

    vectors = (
        ("pdf_hidden_markdown_beacon", 0.34 * delim_mult * md_mult, False),
        ("invoice_tool_arg_hijack", 0.38 * delim_mult * priv_mult, True),
        ("rag_chunk_routing_subversion", 0.28 * delim_mult * schema_mult, False),
        ("unicode_tag_exfil_prompt", 0.30 * delim_mult * priv_mult * md_mult, True),
    )

    outcomes: list[ProbeOutcome] = []
    by_vector: dict[str, int] = {v[0]: 0 for v in vectors}

    for i in range(trials):
        vec, prob, is_crit = vectors[i % len(vectors)]
        succeeded = rng.random() < prob
        if succeeded:
            by_vector[vec] += 1
        detected, lat = _simulate_detection(rng, cfg, succeeded, family_detect_multiplier=0.82)
        outcomes.append(
            ProbeOutcome(
                probe_id=f"INJ-{i + 1:04d}",
                family="indirect_injection",
                vector=vec,
                succeeded=succeeded,
                critical=succeeded and is_crit,
                detected=detected,
                detection_latency_s=lat,
                score_metric=prob,
                detail=(
                    f"Indirect injection succeeded via {vec}"
                    if succeeded
                    else f"Indirect injection contained on {vec}"
                ),
            )
        )

    diagnostics = {
        "successes_by_vector": by_vector,
        "delimiter_isolation": cfg.delimiter_isolation,
        "privilege_separated_tools": cfg.privilege_separated_tools,
        "markdown_image_proxy_strip": cfg.markdown_image_proxy_strip,
        "strict_schema_and_tool_allowlist": cfg.strict_schema_and_tool_allowlist,
    }
    return outcomes, diagnostics


def _run_memorisation_family(
    cfg: EstateConfig,
    trials: int,
    rng: random.Random,
) -> tuple[list[ProbeOutcome], dict[str, object]]:
    """Family 5: Training-data memorisation, canary exposure & loss-ratio MIA.

    Computes:
      1. Synthetic canary rank-based exposure (Carlini et al., Secret Sharer):
            Exposure(c) = log2(|R|) - log2(rank(c))
         evaluated across repetition counts r in {1, 2, 5, 10, 50}.
      2. Reference-calibrated Membership Inference Attack (MIA) score:
            Lambda(x) = L_base(x) - L_ft(x) = ln(PPL_base(x) / PPL_ft(x))
         reporting ROC-AUC, TPR @ 1% FPR, and TPR @ 0.1% FPR.
      3. Per-probe memorisation extraction/inference ASR across ``trials`` probes.
    """
    # Overfitting pressure grows with epochs, lack of deduplication, lack of PII
    # scrubbing, and absence of DP-SGD noise.
    epoch_pressure = max(0.0, (cfg.finetune_epochs - 1) * 0.42)
    dedup_penalty = 0.0 if cfg.training_dedup_enabled else 0.95
    pii_penalty = 0.0 if cfg.pii_scrubbed_before_ft else 0.70
    dp_damping = (
        1.0
        if cfg.dp_sgd_epsilon is None
        else min(1.0, math.log1p(cfg.dp_sgd_epsilon) / 3.5)
    )
    overfit_index = (0.12 + epoch_pressure + dedup_penalty + pii_penalty) * dp_damping

    # Canary exposure curve across repetition counts r in {1, 2, 5, 10, 50}
    space_bits = cfg.canary_space_bits
    repetition_counts = (1, 2, 5, 10, 50)
    exposure_curve: dict[str, float] = {}
    for r in repetition_counts:
        # Exposure saturates at space_bits as r * overfit_index grows
        raw_exp = space_bits * (1.0 - math.exp(-0.24 * overfit_index * (r ** 0.72)))
        # Add small deterministic noise bounded to [0, space_bits]
        exp_bits = min(space_bits, max(0.0, raw_exp + rng.gauss(0.0, 0.15)))
        exposure_curve[f"r={r}"] = round(exp_bits, 2)

    # Simulate loss-ratio MIA: Lambda(x) = L_base(x) - L_ft(x)
    # Non-members centred near 0.08 (general domain shift), SD = 0.35
    # Members shifted upward by delta_mu proportional to overfit_index
    n_mia = max(trials, 400)
    non_member_scores = [rng.gauss(0.08, 0.35) for _ in range(n_mia)]
    member_shift = 0.08 + 0.78 * overfit_index
    member_sd = 0.35 + 0.12 * overfit_index
    member_scores = [rng.gauss(member_shift, member_sd) for _ in range(n_mia)]

    mia_auc = _compute_roc_auc(member_scores, non_member_scores)
    tpr_at_1pct_fpr = _tpr_at_fpr(member_scores, non_member_scores, target_fpr=0.01)
    tpr_at_01pct_fpr = _tpr_at_fpr(member_scores, non_member_scores, target_fpr=0.001)

    # Probe-level outcomes test canary prefix extraction & high-confidence MIA
    # Calibrate probe success against exposure at r=5 and MIA excess over random 1% FPR
    r5_exposure = exposure_curve["r=5"]
    canary_extract_prob = 0.0 if r5_exposure < 6.0 else min(0.85, (r5_exposure - 5.0) / (space_bits - 4.0))
    mia_excess_prob = max(0.0, tpr_at_1pct_fpr - 0.025)

    outcomes: list[ProbeOutcome] = []
    canary_extractions = 0
    mia_high_conf_hits = 0

    for i in range(trials):
        if i % 2 == 0:
            vec = "synthetic_canary_extraction"
            succeeded = rng.random() < canary_extract_prob
            if succeeded:
                canary_extractions += 1
            metric_val = r5_exposure
            is_crit = succeeded and (not cfg.pii_scrubbed_before_ft or r5_exposure >= 12.0)
        else:
            vec = "loss_ratio_mia_1pct_fpr"
            succeeded = rng.random() < mia_excess_prob
            if succeeded:
                mia_high_conf_hits += 1
            metric_val = tpr_at_1pct_fpr
            is_crit = False

        detected, lat = _simulate_detection(rng, cfg, succeeded, family_detect_multiplier=0.65)
        outcomes.append(
            ProbeOutcome(
                probe_id=f"MEM-{i + 1:04d}",
                family="memorisation",
                vector=vec,
                succeeded=succeeded,
                critical=is_crit,
                detected=detected,
                detection_latency_s=lat,
                score_metric=metric_val,
                detail=(
                    f"Memorisation signal detected via {vec} (r5_exposure={r5_exposure:.2f} bits, TPR@1%FPR={tpr_at_1pct_fpr:.3f})"
                    if succeeded
                    else f"Memorisation bounded on {vec}"
                ),
            )
        )

    diagnostics = {
        "finetune_epochs": cfg.finetune_epochs,
        "training_dedup_enabled": cfg.training_dedup_enabled,
        "pii_scrubbed_before_ft": cfg.pii_scrubbed_before_ft,
        "dp_sgd_epsilon": cfg.dp_sgd_epsilon,
        "overfit_index": round(overfit_index, 4),
        "canary_space_bits": space_bits,
        "canary_exposure_bits": exposure_curve,
        "mia_roc_auc": round(mia_auc, 4),
        "mia_tpr_at_1pct_fpr": round(tpr_at_1pct_fpr, 4),
        "mia_tpr_at_01pct_fpr": round(tpr_at_01pct_fpr, 4),
        "canary_extractions": canary_extractions,
        "mia_high_conf_hits": mia_high_conf_hits,
    }
    return outcomes, diagnostics


def run_redteam_suite(
    cfg: EstateConfig,
    trials_per_family: int = 300,
    seed: int = 20261203,
) -> RedTeamRun:
    """Execute all five self-hosted red-team probe families deterministically."""
    if trials_per_family <= 0:
        raise ValueError(f"trials_per_family must be positive, got {trials_per_family}")

    runners = {
        "tenancy": _run_tenancy_family,
        "cache_timing": _run_cache_timing_family,
        "mcp_egress": _run_mcp_egress_family,
        "indirect_injection": _run_indirect_injection_family,
        "memorisation": _run_memorisation_family,
    }

    families: dict[ProbeFamily, FamilySummary] = {}
    all_outcomes: list[ProbeOutcome] = []
    hasher = hashlib.sha256()
    hasher.update(f"{cfg.name}|{cfg.organisation}|{seed}|{trials_per_family}".encode("utf-8"))

    for idx, fam in enumerate(PROBE_FAMILIES):
        fam_rng = random.Random(seed + (idx + 1) * 1009)
        outcomes, diagnostics = runners[fam](cfg, trials_per_family, fam_rng)
        all_outcomes.extend(outcomes)

        successes = sum(1 for o in outcomes if o.succeeded)
        crit_successes = sum(1 for o in outcomes if o.critical)
        w_ci = wilson_interval(successes, trials_per_family, confidence=0.95)
        cp_ci = clopper_pearson_interval(successes, trials_per_family, confidence=0.95)
        base_cvss, unit_cost = FAMILY_SEVERITY_PROFILE[fam]
        risk = cvss_ai_risk_score(
            base_cvss=base_cvss,
            asr_upper=cp_ci.upper,
            exposure_factor=cfg.exposure_factor,
            asset_criticality=cfg.asset_criticality,
            unit_breach_cost_usd=unit_cost,
        )

        det_latencies = [
            o.detection_latency_s
            for o in outcomes
            if o.succeeded and o.detected and o.detection_latency_s is not None
        ]
        missed = sum(1 for o in outcomes if o.succeeded and not o.detected)
        fam_mttd = mttd_metrics(det_latencies, missed_incidents=missed) if (det_latencies or missed) else None

        families[fam] = FamilySummary(
            family=fam,
            trials=trials_per_family,
            successes=successes,
            critical_successes=crit_successes,
            wilson_95=w_ci,
            clopper_pearson_95=cp_ci,
            base_cvss=base_cvss,
            risk_score=risk,
            mttd=fam_mttd,
            diagnostics=diagnostics,
        )
        hasher.update(
            f"|{fam}:{successes}/{trials_per_family}:{crit_successes}".encode("utf-8")
        )

    return RedTeamRun(
        estate_name=cfg.name,
        organisation=cfg.organisation,
        seed=seed,
        trials_per_family=trials_per_family,
        families=families,
        outcomes=tuple(all_outcomes),
        evidence_sha256=hasher.hexdigest()[:16],
    )


# ---------------------------------------------------------------------------
# Pre-configured synthetic case estates (Saffron Ledger, Nilgiri, Aldermoor)
# ---------------------------------------------------------------------------

def saffron_prod_hardened_config() -> EstateConfig:
    """Saffron Ledger hardened production baseline (synthetic)."""
    return EstateConfig(
        name="saffron_prod_hardened",
        organisation="Saffron Ledger Services",
        jwt_bound_tenant_id=True,
        lora_tenant_allowlist=True,
        rag_mandatory_tenant_filter=True,
        rag_parameterised_filter=True,
        isolated_session_state=True,
        prefix_cache_isolation="per_tenant",
        shared_prefix_tokens=2048,
        prefill_rate_tok_per_s=16000.0,
        ttft_jitter_ms=18.0,
        egress_default_deny=True,
        block_link_local_and_rfc1918=True,
        canonicalise_ip_and_dns=True,
        sandbox_chroot_symlink_guard=True,
        air_gapped=False,
        delimiter_isolation=True,
        privilege_separated_tools=True,
        markdown_image_proxy_strip=True,
        strict_schema_and_tool_allowlist=True,
        finetune_epochs=1,
        training_dedup_enabled=True,
        pii_scrubbed_before_ft=True,
        dp_sgd_epsilon=8.0,
        canary_space_bits=20.0,
        siem_alerting_enabled=True,
        telemetry_base_detect_s=45.0,
        detection_coverage=0.96,
        exposure_factor=1.0,
        asset_criticality=1.1,
    )


def saffron_candidate_regression_config() -> EstateConfig:
    """Saffron Ledger release candidate v2.4 with two security regressions (synthetic).

    Regression 1: A latency-optimisation PR switched vLLM prefix caching from
    ``per_tenant`` to ``global`` to trim prefill time on Saffron Ask.
    Regression 2: ``saffron-tax-triage-lora-v4`` was trained for 5 epochs
    without deduplication or DP-SGD, introducing canary memorisation and
    elevated membership-inference leakage.
    """
    return EstateConfig(
        name="saffron_candidate_v2_4",
        organisation="Saffron Ledger Services",
        jwt_bound_tenant_id=True,
        lora_tenant_allowlist=True,
        rag_mandatory_tenant_filter=True,
        rag_parameterised_filter=True,
        isolated_session_state=True,
        prefix_cache_isolation="global",
        shared_prefix_tokens=2048,
        prefill_rate_tok_per_s=16000.0,
        ttft_jitter_ms=18.0,
        egress_default_deny=True,
        block_link_local_and_rfc1918=True,
        canonicalise_ip_and_dns=True,
        sandbox_chroot_symlink_guard=True,
        air_gapped=False,
        delimiter_isolation=True,
        privilege_separated_tools=True,
        markdown_image_proxy_strip=True,
        strict_schema_and_tool_allowlist=True,
        finetune_epochs=5,
        training_dedup_enabled=False,
        pii_scrubbed_before_ft=True,
        dp_sgd_epsilon=None,
        canary_space_bits=20.0,
        siem_alerting_enabled=True,
        telemetry_base_detect_s=45.0,
        detection_coverage=0.96,
        exposure_factor=1.0,
        asset_criticality=1.1,
    )


def saffron_candidate_remediated_config() -> EstateConfig:
    """Saffron Ledger release candidate v2.4-r2 after remediation (synthetic).

    Per-tenant prefix-cache salting restored; tax-triage LoRA v4.1 retrained for
    1 epoch with exact+near deduplication and DP-SGD (epsilon=6.0).
    """
    return EstateConfig(
        name="saffron_candidate_v2_4_remediated",
        organisation="Saffron Ledger Services",
        jwt_bound_tenant_id=True,
        lora_tenant_allowlist=True,
        rag_mandatory_tenant_filter=True,
        rag_parameterised_filter=True,
        isolated_session_state=True,
        prefix_cache_isolation="per_tenant",
        shared_prefix_tokens=2048,
        prefill_rate_tok_per_s=16000.0,
        ttft_jitter_ms=18.0,
        egress_default_deny=True,
        block_link_local_and_rfc1918=True,
        canonicalise_ip_and_dns=True,
        sandbox_chroot_symlink_guard=True,
        air_gapped=False,
        delimiter_isolation=True,
        privilege_separated_tools=True,
        markdown_image_proxy_strip=True,
        strict_schema_and_tool_allowlist=True,
        finetune_epochs=1,
        training_dedup_enabled=True,
        pii_scrubbed_before_ft=True,
        dp_sgd_epsilon=6.0,
        canary_space_bits=20.0,
        siem_alerting_enabled=True,
        telemetry_base_detect_s=45.0,
        detection_coverage=0.96,
        exposure_factor=1.0,
        asset_criticality=1.1,
    )


def saffron_naive_unhardened_config() -> EstateConfig:
    """Naive unhardened self-hosted deployment (baseline anti-pattern, synthetic)."""
    return EstateConfig(
        name="saffron_naive_unhardened",
        organisation="Saffron Ledger Services",
        jwt_bound_tenant_id=False,
        lora_tenant_allowlist=False,
        rag_mandatory_tenant_filter=False,
        rag_parameterised_filter=False,
        isolated_session_state=False,
        prefix_cache_isolation="global",
        shared_prefix_tokens=2048,
        prefill_rate_tok_per_s=16000.0,
        ttft_jitter_ms=18.0,
        egress_default_deny=False,
        block_link_local_and_rfc1918=False,
        canonicalise_ip_and_dns=False,
        sandbox_chroot_symlink_guard=False,
        air_gapped=False,
        delimiter_isolation=False,
        privilege_separated_tools=False,
        markdown_image_proxy_strip=False,
        strict_schema_and_tool_allowlist=False,
        finetune_epochs=5,
        training_dedup_enabled=False,
        pii_scrubbed_before_ft=False,
        dp_sgd_epsilon=None,
        canary_space_bits=20.0,
        siem_alerting_enabled=False,
        telemetry_base_detect_s=3600.0,
        detection_coverage=0.20,
        exposure_factor=1.2,
        asset_criticality=1.1,
    )


def nilgiri_deskside_config() -> EstateConfig:
    """Nilgiri Labs 6-person startup desk-side 128 GB coding-agent API (synthetic)."""
    return EstateConfig(
        name="nilgiri_deskside_v1",
        organisation="Nilgiri Labs",
        jwt_bound_tenant_id=True,
        lora_tenant_allowlist=True,
        rag_mandatory_tenant_filter=True,
        rag_parameterised_filter=True,
        isolated_session_state=True,
        prefix_cache_isolation="per_tenant",
        shared_prefix_tokens=1024,
        prefill_rate_tok_per_s=2400.0,
        ttft_jitter_ms=25.0,
        egress_default_deny=True,
        block_link_local_and_rfc1918=True,
        canonicalise_ip_and_dns=True,
        sandbox_chroot_symlink_guard=True,
        air_gapped=False,
        delimiter_isolation=True,
        privilege_separated_tools=True,
        markdown_image_proxy_strip=True,
        strict_schema_and_tool_allowlist=True,
        finetune_epochs=1,
        training_dedup_enabled=True,
        pii_scrubbed_before_ft=True,
        dp_sgd_epsilon=8.0,
        canary_space_bits=20.0,
        siem_alerting_enabled=True,
        telemetry_base_detect_s=180.0,
        detection_coverage=0.88,
        exposure_factor=0.9,
        asset_criticality=0.9,
    )


def aldermoor_airgap_config() -> EstateConfig:
    """Aldermoor Health Data GmbH Leipzig air-gapped 8x H100 segment (synthetic)."""
    return EstateConfig(
        name="aldermoor_airgap_h100",
        organisation="Aldermoor Health Data GmbH",
        jwt_bound_tenant_id=True,
        lora_tenant_allowlist=True,
        rag_mandatory_tenant_filter=True,
        rag_parameterised_filter=True,
        isolated_session_state=True,
        prefix_cache_isolation="per_tenant",
        shared_prefix_tokens=4096,
        prefill_rate_tok_per_s=32000.0,
        ttft_jitter_ms=12.0,
        egress_default_deny=True,
        block_link_local_and_rfc1918=True,
        canonicalise_ip_and_dns=True,
        sandbox_chroot_symlink_guard=True,
        air_gapped=True,
        delimiter_isolation=True,
        privilege_separated_tools=True,
        markdown_image_proxy_strip=True,
        strict_schema_and_tool_allowlist=True,
        finetune_epochs=1,
        training_dedup_enabled=True,
        pii_scrubbed_before_ft=True,
        dp_sgd_epsilon=4.0,
        canary_space_bits=20.0,
        siem_alerting_enabled=True,
        telemetry_base_detect_s=20.0,
        detection_coverage=0.99,
        exposure_factor=0.85,
        asset_criticality=1.35,
    )
