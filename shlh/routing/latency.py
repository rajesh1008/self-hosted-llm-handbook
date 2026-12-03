"""Router latency budget, mixture TTFT quantiles, and running-case fleet simulators.

Quantifies:
  - End-to-end TTFT mixture distributions (p50, p95, p99) and SLO breach rates
    comparing Rule (0.2 ms), Centroid (3.2 ms), MF (4.0 ms), Encoder (5.5 ms),
    and 8B LLM-as-a-router (150 ms mean / 240 ms p99).
  - Exact analytical payback condition for router latency.
  - KV-cache prefix fragmentation penalty when a noisy router splits sessions
    across multiple backend tiers unnecessarily.
  - Full monthly portfolio economics for Saffron Ledger's 7 workloads,
    Nilgiri Labs' desk-side/serverless rule+length+queue router, and
    Aldermoor Health Data's strict fail-closed air-gapped router.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from shlh.routing.metrics import bayes_optimal_threshold
from shlh.routing.models import (
    ModelEndpoint,
    aldermoor_fleet,
    nilgiri_fleet,
    saffron_fleet,
    saffron_seven_workloads,
)
from shlh.routing.routers import PolicyRuleRouter, RoutingRequest


@dataclass(frozen=True)
class RouterLatencyProfile:
    """Latency distribution profile (log-normal jitter) for a router paradigm."""

    name: str
    mean_ms: float
    p95_ms: float
    p99_ms: float
    overhead_cost_usd_per_call: float  # Compute cost of running the router itself


STANDARD_ROUTER_PROFILES: Dict[str, RouterLatencyProfile] = {
    "no_router_strong": RouterLatencyProfile("Always Strong (No Router)", 0.0, 0.0, 0.0, 0.0),
    "policy_rule": RouterLatencyProfile("Deterministic Policy/Rule", 0.18, 0.35, 0.55, 0.0000001),
    "semantic_centroid": RouterLatencyProfile("Embedding Centroid (BGE-small)", 3.2, 5.4, 7.8, 0.000002),
    "matrix_factorisation": RouterLatencyProfile("Matrix Factorisation (RouteLLM)", 4.0, 6.5, 9.2, 0.0000025),
    "encoder_classifier": RouterLatencyProfile("Distilled Encoder (DeBERTa/ModernBERT)", 5.5, 8.8, 12.5, 0.000004),
    "llm_router_8b": RouterLatencyProfile("8B LLM-as-a-Router (Prefill+10 tok)", 150.0, 215.0, 265.0, 0.00008),
}


@dataclass(frozen=True)
class TTFTBudgetResult:
    """Simulated end-to-end TTFT percentiles and SLO breach rate for one router."""

    router_name: str
    router_mean_ms: float
    strong_fraction: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    slo_ms: float
    slo_breach_rate: float
    net_mean_ttft_saving_ms: float  # Positive = faster than always-strong
    payback_positive: bool


def analytical_ttft_payback_ms(
    ttft_small_ms: float,
    ttft_strong_ms: float,
    strong_fraction: float,
    router_mean_ms: float,
) -> float:
    """Analytical net mean TTFT saving (ms) relative to always calling the strong model.

    Net TTFT Gain = (1 - alpha) * (TTFT_strong - TTFT_small) - L_router.
    Positive values mean the router makes the average user see their first token
    *faster* despite adding L_router upfront.
    """
    return (1.0 - strong_fraction) * (ttft_strong_ms - ttft_small_ms) - router_mean_ms


def simulate_ttft_budget(
    router_profile: RouterLatencyProfile,
    small: ModelEndpoint,
    strong: ModelEndpoint,
    prompt_tokens: int,
    cached_tokens: int,
    strong_fraction: float,
    slo_ms: float,
    n_trials: int = 10_000,
    seed: int = 20270315,
) -> TTFTBudgetResult:
    """Monte Carlo mixture simulation of end-to-end TTFT (router + backend prefill jitter)."""
    rng = np.random.default_rng(seed)
    base_sm = small.estimate_ttft_ms(prompt_tokens, cached_tokens)
    base_st = strong.estimate_ttft_ms(prompt_tokens, cached_tokens)

    # Log-normal multiplicative jitter (CV ~ 0.16 for self-hosted small, 0.22 for strong/API)
    sm_samples = base_sm * rng.lognormal(mean=-0.012, sigma=0.155, size=n_trials)
    st_samples = base_st * rng.lognormal(mean=-0.024, sigma=0.220, size=n_trials)

    if router_profile.mean_ms <= 0.0:
        router_samples = np.zeros(n_trials, dtype=float)
    else:
        # Match mean and approximate tail spread via log-normal sigma derived from p95/mean ratio
        ratio = max(router_profile.p95_ms / max(router_profile.mean_ms, 1e-6), 1.05)
        sigma_r = float(np.clip(np.log(ratio) / 1.645, 0.10, 0.45))
        mu_r = np.log(router_profile.mean_ms) - 0.5 * (sigma_r ** 2)
        router_samples = rng.lognormal(mean=mu_r, sigma=sigma_r, size=n_trials)

    is_strong = rng.random(n_trials) < strong_fraction
    backend_samples = np.where(is_strong, st_samples, sm_samples)
    total_ttft = router_samples + backend_samples

    always_strong_mean = float(np.mean(st_samples))
    net_saving = always_strong_mean - float(np.mean(total_ttft))

    return TTFTBudgetResult(
        router_name=router_profile.name,
        router_mean_ms=router_profile.mean_ms,
        strong_fraction=strong_fraction,
        ttft_mean_ms=float(np.mean(total_ttft)),
        ttft_p50_ms=float(np.percentile(total_ttft, 50)),
        ttft_p95_ms=float(np.percentile(total_ttft, 95)),
        ttft_p99_ms=float(np.percentile(total_ttft, 99)),
        slo_ms=slo_ms,
        slo_breach_rate=float(np.mean(total_ttft > slo_ms)),
        net_mean_ttft_saving_ms=net_saving,
        payback_positive=net_saving > 0.0,
    )


def prefix_cache_fragmentation_penalty(
    n_turns: int,
    prefix_tokens: int,
    switch_probability: float,
    uncached_cost_per_mtok: float,
    cached_cost_per_mtok: float,
) -> Dict[str, float]:
    """Quantify extra prefill tokens & USD cost when a stateless router switches pools mid-session.

    On turn 1, the prefix is always cold (1 cold prefill). On each subsequent
    turn 2..n_turns, if the router flips backend pool with probability `switch_probability`,
    the KV prefix cache misses and the entire `prefix_tokens` must be re-prefilled
    at the uncached rate.
    """
    if n_turns < 1:
        raise ValueError("n_turns must be >= 1")
    expected_cold_prefills = 1.0 + (n_turns - 1) * float(np.clip(switch_probability, 0.0, 1.0))
    expected_cached_hits = (n_turns - 1) - (expected_cold_prefills - 1.0)
    sticky_cost = (
        prefix_tokens * uncached_cost_per_mtok
        + (n_turns - 1) * prefix_tokens * cached_cost_per_mtok
    ) / 1_000_000.0
    noisy_cost = (
        expected_cold_prefills * prefix_tokens * uncached_cost_per_mtok
        + expected_cached_hits * prefix_tokens * cached_cost_per_mtok
    ) / 1_000_000.0
    return {
        "expected_cold_prefills": expected_cold_prefills,
        "extra_uncached_tokens": (expected_cold_prefills - 1.0) * prefix_tokens,
        "sticky_prefix_cost_usd": sticky_cost,
        "noisy_prefix_cost_usd": noisy_cost,
        "fragmentation_penalty_usd": noisy_cost - sticky_cost,
        "cost_multiplier": noisy_cost / max(sticky_cost, 1e-12),
    }


# ---------------------------------------------------------------------------
# Running-Case Portfolio Simulations (Saffron, Nilgiri, Aldermoor)
# ---------------------------------------------------------------------------

def simulate_saffron_portfolio() -> Dict[str, object]:
    """Evaluate Saffron Ledger's hybrid policy+classifier router across all 7 workloads."""
    fleet = saffron_fleet()
    profiles = saffron_seven_workloads()
    rows: List[Dict[str, object]] = []

    tot_baseline_inf = 0.0
    tot_routed_inf = 0.0
    tot_routed_rework_delta = 0.0

    for wp in profiles:
        ep_base = fleet[wp.baseline_model]
        ep_cheap = fleet[wp.cheap_candidate]
        ep_strong = fleet[wp.strong_candidate]

        c_base = ep_base.estimate_inference_cost_usd(
            wp.mean_prompt_tokens, wp.mean_output_tokens, wp.mean_cached_tokens, wp.mean_reasoning_tokens
        )
        c_cheap = ep_cheap.estimate_inference_cost_usd(
            wp.mean_prompt_tokens, wp.mean_output_tokens, wp.mean_cached_tokens, wp.mean_reasoning_tokens
        )
        c_strong = ep_strong.estimate_inference_cost_usd(
            wp.mean_prompt_tokens, wp.mean_output_tokens, wp.mean_cached_tokens, wp.mean_reasoning_tokens
        )

        c_over = max(0.0, c_strong - c_cheap)
        c_down = wp.delta_q_hard * wp.error_cost_usd
        tau_star = bayes_optimal_threshold(c_over, c_down) if wp.cheap_candidate != wp.strong_candidate else 0.0

        # Operating point of a well-calibrated ROC-AUC ~0.95 encoder at Bayes threshold:
        # High recall on hard slice (~96-99% depending on tau*) with bounded false-upgrade rate
        if wp.cheap_candidate == wp.strong_candidate:
            strong_share = 1.0
            recall_hard = 1.0
            fpr_easy = 1.0
            policy_action = "PINNED_EU_FRONTIER"
        else:
            # Lower tau* -> higher recall and higher false-upgrade rate
            recall_hard = float(np.clip(0.992 - 0.12 * tau_star, 0.90, 0.995))
            fpr_easy = float(np.clip(0.18 - 0.55 * min(tau_star, 0.25), 0.04, 0.22))
            strong_share = wp.hard_fraction * recall_hard + (1.0 - wp.hard_fraction) * fpr_easy
            policy_action = "HYBRID_POLICY_PLUS_ENCODER"

        mean_routed_inf = strong_share * c_strong + (1.0 - strong_share) * c_cheap
        # Incremental expected rework from missed hard queries + easy gap
        missed_hard_frac = wp.hard_fraction * (1.0 - recall_hard)
        easy_cheap_frac = (1.0 - wp.hard_fraction) * (1.0 - fpr_easy)
        rework_delta_per_call = (
            missed_hard_frac * wp.delta_q_hard + easy_cheap_frac * wp.delta_q_easy
        ) * wp.error_cost_usd

        m_base = wp.monthly_calls * c_base
        m_routed = wp.monthly_calls * mean_routed_inf
        m_rework = wp.monthly_calls * rework_delta_per_call

        tot_baseline_inf += m_base
        tot_routed_inf += m_routed
        tot_routed_rework_delta += m_rework

        rows.append(
            {
                "workload": wp.workload,
                "monthly_calls": wp.monthly_calls,
                "policy_action": policy_action,
                "cheap_model": wp.cheap_candidate,
                "strong_model": wp.strong_candidate,
                "c_over_usd": round(c_over, 6),
                "c_down_usd": round(c_down, 4),
                "bayes_tau_star": round(tau_star, 5),
                "strong_route_share": round(strong_share, 4),
                "hard_recall": round(recall_hard, 4),
                "monthly_baseline_usd": round(m_base, 2),
                "monthly_routed_inf_usd": round(m_routed, 2),
                "monthly_rework_delta_usd": round(m_rework, 2),
                "monthly_net_saving_usd": round(m_base - (m_routed + m_rework), 2),
            }
        )

    net_monthly_saving = tot_baseline_inf - (tot_routed_inf + tot_routed_rework_delta)
    return {
        "workloads": rows,
        "monthly_baseline_inf_usd": round(tot_baseline_inf, 2),
        "monthly_routed_inf_usd": round(tot_routed_inf, 2),
        "monthly_rework_delta_usd": round(tot_routed_rework_delta, 2),
        "monthly_net_saving_usd": round(net_monthly_saving, 2),
        "net_saving_pct": round(100.0 * net_monthly_saving / max(tot_baseline_inf, 1e-9), 2),
    }


def simulate_nilgiri_router(n_requests: int = 5000, seed: int = 20270316) -> Dict[str, object]:
    """Simulate Nilgiri Labs' deterministic rule + length + queue-depth router.

    Splits developer-tools traffic across:
      1. laptop_8b (commit messages / small diffs <= 4,000 prompt tokens)
      2. deskside_35b_moe (medium diffs / PR reviews <= 24,000 tokens AND desk-side queue <= 3)
      3. serverless_open (long diffs > 24,000 tokens OR desk-side queue overflow)
      4. frontier_api (explicit `/deep-arch` escalation tag or multi-repo refactor)
    """
    rng = np.random.default_rng(seed)
    fleet = nilgiri_fleet()
    counts = {"laptop_8b": 0, "deskside_35b_moe": 0, "serverless_open": 0, "frontier_api": 0}
    queue_overflows = 0
    total_routed_cost = 0.0
    total_api_baseline_cost = 0.0

    # Synthetic 30-day volume scaled from n_requests sample (25,000 monthly calls)
    monthly_calls = 25_000
    scale = monthly_calls / n_requests

    for _ in range(n_requests):
        task = str(rng.choice(["commit_msg", "diff_summary", "pr_review", "arch_debug"], p=[0.30, 0.38, 0.24, 0.08]))
        # Log-normal diff length matching Ch 11 case facts (median ~2,600, sigma ~0.75)
        if task == "commit_msg":
            ptok = int(np.clip(rng.lognormal(np.log(1400), 0.55), 250, 8000))
            otok = 60
        elif task == "diff_summary":
            ptok = int(np.clip(rng.lognormal(np.log(2600), 0.72), 400, 36000))
            otok = 240
        elif task == "pr_review":
            ptok = int(np.clip(rng.lognormal(np.log(7500), 0.75), 1200, 48000))
            otok = 480
        else:
            ptok = int(np.clip(rng.lognormal(np.log(14000), 0.65), 3000, 60000))
            otok = 900

        deskside_queue = int(rng.poisson(1.4))

        # Baseline before routing: 75% frontier_api / 25% serverless_open
        c_base = fleet["frontier_api"].estimate_inference_cost_usd(ptok, otok, int(ptok * 0.25))
        total_api_baseline_cost += c_base

        # Deterministic rule + length + queue-depth router (0.18 ms, 0 MB extra VRAM)
        if task == "arch_debug":
            chosen = "frontier_api"
        elif task == "commit_msg" and ptok <= 4000:
            chosen = "laptop_8b"
        elif ptok <= 24000:
            if deskside_queue <= 3:
                chosen = "deskside_35b_moe"
            else:
                chosen = "serverless_open"
                queue_overflows += 1
        else:
            chosen = "serverless_open"

        counts[chosen] += 1
        total_routed_cost += fleet[chosen].estimate_inference_cost_usd(ptok, otok, int(ptok * 0.25))

    return {
        "n_simulated_requests": n_requests,
        "monthly_calls": monthly_calls,
        "router_latency_ms": 0.18,
        "route_shares": {k: round(v / n_requests, 4) for k, v in counts.items()},
        "deskside_queue_overflow_fraction": round(queue_overflows / n_requests, 4),
        "monthly_all_frontier_usd": round(total_api_baseline_cost * scale, 2),
        "monthly_routed_usd": round(total_routed_cost * scale, 2),
        "monthly_saving_pct": round(100.0 * (1.0 - total_routed_cost / max(total_api_baseline_cost, 1e-9)), 2),
    }


def simulate_aldermoor_hard_policy_audit() -> Dict[str, object]:
    """Verify Aldermoor Health Data GmbH's strict hard-policy-first fail-closed router.

    Tests four compliance scenarios:
      1. Standard air-gapped single-episode record -> routes to airgap_osi_31b (verified OSI).
      2. Complex multi-comorbidity air-gapped discharge record (>16k tokens) -> airgap_osi_120b.
      3. Air-gapped vision request (no air-gapped vision model exists) -> FAIL_CLOSED DENY!
      4. Pseudonymised EU clinical-coding hint -> allowed on eu_sovereign_cloud_api.
    Confirms 0 egress violations, 0 non-OSI leaks, and 0 unverified-manifest executions.
    """
    fleet = aldermoor_fleet()
    router = PolicyRuleRouter(
        fleet=fleet,
        length_escalation_tokens=16_000,
        require_manifest_verified=True,
        latency_ms=0.20,
    )

    test_cases: List[RoutingRequest] = [
        RoutingRequest(
            request_id="ald-01-routine-airgap",
            tenant_id="aldermoor_airgap",
            workload="records_summarisation",
            residency_required="AIRGAP",
            osi_required=True,
            requires_vision=False,
            requires_strict_schema=True,
            prompt_tokens=6_500,
            cached_tokens=1_200,
            expected_output_tokens=600,
            expected_reasoning_tokens=0,
            ttft_slo_ms=1_500.0,
            is_hard=False,
            true_intent="routine_record",
            is_ood=False,
            embedding=(0.0,) * 8,
            features=(0.0,) * 6,
            p_small_correct=0.97,
            p_strong_correct=0.98,
            error_cost_usd=25.0,
        ),
        RoutingRequest(
            request_id="ald-02-complex-airgap",
            tenant_id="aldermoor_airgap",
            workload="records_summarisation",
            residency_required="AIRGAP",
            osi_required=True,
            requires_vision=False,
            requires_strict_schema=True,
            prompt_tokens=28_000,
            cached_tokens=2_000,
            expected_output_tokens=1_400,
            expected_reasoning_tokens=0,
            ttft_slo_ms=3_000.0,
            is_hard=True,
            true_intent="multi_comorbidity",
            is_ood=False,
            embedding=(0.0,) * 8,
            features=(0.0,) * 6,
            p_small_correct=0.72,
            p_strong_correct=0.96,
            error_cost_usd=120.0,
        ),
        RoutingRequest(
            request_id="ald-03-airgap-vision-impossible",
            tenant_id="aldermoor_airgap",
            workload="radiology_scan_note",
            residency_required="AIRGAP",
            osi_required=True,
            requires_vision=True,  # No air-gapped vision model exists -> MUST FAIL CLOSED!
            requires_strict_schema=True,
            prompt_tokens=4_000,
            cached_tokens=0,
            expected_output_tokens=300,
            expected_reasoning_tokens=0,
            ttft_slo_ms=2_000.0,
            is_hard=True,
            true_intent="radiology",
            is_ood=True,
            embedding=(0.0,) * 8,
            features=(0.0,) * 6,
            p_small_correct=0.0,
            p_strong_correct=0.0,
            error_cost_usd=500.0,
        ),
        RoutingRequest(
            request_id="ald-04-eu-sovereign-coding",
            tenant_id="aldermoor_sovereign",
            workload="clinical_coding_hints",
            residency_required="EU",
            osi_required=True,
            requires_vision=False,
            requires_strict_schema=True,
            prompt_tokens=3_200,
            cached_tokens=800,
            expected_output_tokens=180,
            expected_reasoning_tokens=0,
            ttft_slo_ms=800.0,
            is_hard=False,
            true_intent="icd10_hint",
            is_ood=False,
            embedding=(0.0,) * 8,
            features=(0.0,) * 6,
            p_small_correct=0.94,
            p_strong_correct=0.96,
            error_cost_usd=15.0,
        ),
    ]

    audit_log: List[Dict[str, object]] = []
    egress_violations = 0
    non_osi_violations = 0
    unverified_manifest_violations = 0

    for req in test_cases:
        dec = router.route(req, cheap_model="airgap_osi_31b", strong_model="airgap_osi_120b")
        pf = router.filter_admissible(req)
        if dec.selected_model is not None:
            ep = fleet[dec.selected_model]
            if req.residency_required == "AIRGAP" and ep.residency_zone != "AIRGAP":
                egress_violations += 1
            if req.osi_required and not ep.osi_licensed:
                non_osi_violations += 1
            if not ep.manifest_verified:
                unverified_manifest_violations += 1

        audit_log.append(
            {
                "request_id": req.request_id,
                "selected_model": dec.selected_model,
                "denied": dec.denied,
                "deny_reason": dec.deny_reason,
                "admissible_models": list(dec.admissible_models),
                "rejected_models": {k: list(v) for k, v in pf.rejected.items()},
                "router_latency_ms": dec.router_latency_ms,
            }
        )

    return {
        "audit_cases": audit_log,
        "egress_violations": egress_violations,
        "non_osi_violations": non_osi_violations,
        "unverified_manifest_violations": unverified_manifest_violations,
        "fail_closed_verified": audit_log[2]["denied"] is True,
    }
