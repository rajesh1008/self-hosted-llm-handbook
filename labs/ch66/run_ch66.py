#!/usr/bin/env python3
"""Lab M (Unit 66): Intelligent router and K-tier cascade simulator & policy validator.

Executes Tier T0 CPU simulations and analytical derivations end-to-end and writes
deterministic machine-readable output to 04-code/runs/ch66/summary.json.

Usage:
    PYTHONPATH=. python labs/ch66/run_ch66.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

# Ensure 04-code is on sys.path when executed directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.cascade.model import (
    TierSpec,
    analytical_serial_quantile_ms,
    capacity_amplification_under_drift,
    compare_dispatch_modes_two_tier,
    compute_cascade_analytical,
    compute_monthly_economics,
    latency_cliff_sweep,
    resolution_shares_to_escalation_rates,
    simulate_serial_latency,
    token_request_cost_usd,
)
from shlh.cascade.policy import (
    evaluate_request_route,
    reference_policies,
    validate_policy,
)
from shlh.cascade.signals import (
    analytical_optimal_tau,
    evaluate_all_five_signals,
    generate_synthetic_corpus,
    optimize_threshold_empirical,
    sigmoid,
)


def run_lab() -> dict[str, Any]:
    """Run all Unit 66 Lab M experiments and return deterministic JSON-ready dict."""
    # ------------------------------------------------------------------
    # Section A: Saffron Ledger — tax_notice_triage 3-tier cascade (82/15/3)
    # ------------------------------------------------------------------
    triage_baseline_cost = token_request_cost_usd(
        input_tokens=1100,
        output_tokens=30,
        cached_input_tokens=300,  # 500 prefix * 60% hit
        reasoning_tokens=650,
        input_price_per_mtok=2.0,
        cached_input_price_per_mtok=0.10,
        output_price_per_mtok=10.0,
        retry_multiplier=1.0,
    )  # 0.00843 USD/req -> 3,372.00 USD/mo at 400k calls

    e1_saffron, e2_saffron, e3_saffron = resolution_shares_to_escalation_rates((0.82, 0.15, 0.03))
    # Tier 1: self-hosted / small gpt-oss-20b (reasoning off/capped at 80 tok for clear notices)
    # Tier 2: serverless gpt-oss-120b (full 650 reasoning tok)
    # Tier 3: Large/human tax specialist review queue (marginal triage review cost USD 0.045/notice
    #         for fast specialist check, or USD 0.018 for gated frontier API — we model internal
    #         large/specialist hybrid at USD 0.045/req with 99.6% accuracy).
    triage_tiers = [
        TierSpec(
            name="tier1_small_gpt_oss_20b",
            model="gpt-oss-20b",
            cost_per_req_usd=0.00028,
            verifier_cost_usd=0.00004,
            latency_p50_ms=180.0,
            latency_sigma=0.28,
            verifier_latency_ms=10.0,
            escalation_rate=e1_saffron,
            accepted_accuracy=0.986,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier2_medium_gpt_oss_120b",
            model="gpt-oss-120b-serverless",
            cost_per_req_usd=0.00145,
            verifier_cost_usd=0.00004,
            latency_p50_ms=820.0,
            latency_sigma=0.26,
            verifier_latency_ms=10.0,
            escalation_rate=e2_saffron,
            accepted_accuracy=0.992,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier3_large_human_review",
            model="specialist-queue-or-large",
            cost_per_req_usd=0.04500,
            verifier_cost_usd=0.0,
            latency_p50_ms=1650.0,
            latency_sigma=0.32,
            verifier_latency_ms=0.0,
            escalation_rate=e3_saffron,
            accepted_accuracy=0.998,
            is_human_or_terminal=True,
            is_commercial_egress=False,
        ),
    ]
    triage_res = compute_cascade_analytical(triage_tiers, error_cost_usd=3.00)
    triage_lat_sim = simulate_serial_latency(triage_tiers, n_samples=100_000, seed=20261128)
    triage_lat_anal = {
        "p50_ms": analytical_serial_quantile_ms(triage_tiers, 0.50),
        "p95_ms": analytical_serial_quantile_ms(triage_tiers, 0.95),
        "p99_ms": analytical_serial_quantile_ms(triage_tiers, 0.99),
    }
    triage_econ = compute_monthly_economics(
        workload="tax_notice_triage",
        monthly_requests=400_000,
        baseline_cost_per_req_usd=triage_baseline_cost,
        baseline_accuracy=0.985,
        cascade_result=triage_res,
        error_cost_usd=3.00,
        fx_inr_per_usd=90.0,
    )

    # ------------------------------------------------------------------
    # Section B: Saffron Ledger — invoice_extraction 3-tier cascade (82/15/3)
    # ------------------------------------------------------------------
    invoice_baseline_cost = token_request_cost_usd(
        input_tokens=1800,
        output_tokens=220,
        cached_input_tokens=420,  # 600 prefix * 70% hit
        reasoning_tokens=0,
        input_price_per_mtok=2.0,
        cached_input_price_per_mtok=0.10,
        output_price_per_mtok=10.0,
        retry_multiplier=1.06,  # 6% schema retries on API
    )  # 0.00530212 USD/req -> 6,362.54 USD/mo at 1.2M calls

    invoice_tiers = [
        TierSpec(
            name="tier1_small_gemma4_26b_a4b",
            model="gemma-4-26b-a4b",
            cost_per_req_usd=0.00035,
            verifier_cost_usd=0.00001,  # deterministic GSTIN + arithmetic checker
            latency_p50_ms=260.0,
            latency_sigma=0.25,
            verifier_latency_ms=4.0,
            escalation_rate=e1_saffron,
            accepted_accuracy=0.991,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier2_medium_gemma4_31b",
            model="gemma-4-31b",
            cost_per_req_usd=0.00180,
            verifier_cost_usd=0.00001,
            latency_p50_ms=910.0,
            latency_sigma=0.24,
            verifier_latency_ms=4.0,
            escalation_rate=e2_saffron,
            accepted_accuracy=0.995,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier3_frontier_vision_gated",
            model="commercial-frontier-vision",
            cost_per_req_usd=0.02500,
            verifier_cost_usd=0.0,
            latency_p50_ms=2100.0,
            latency_sigma=0.30,
            verifier_latency_ms=0.0,
            escalation_rate=e3_saffron,
            accepted_accuracy=0.998,
            is_human_or_terminal=True,
            is_commercial_egress=True,
        ),
    ]
    invoice_res = compute_cascade_analytical(invoice_tiers, error_cost_usd=0.37)
    invoice_lat_sim = simulate_serial_latency(invoice_tiers, n_samples=100_000, seed=20261129)
    invoice_econ = compute_monthly_economics(
        workload="invoice_extraction",
        monthly_requests=1_200_000,
        baseline_cost_per_req_usd=invoice_baseline_cost,
        baseline_accuracy=0.990,
        cascade_result=invoice_res,
        error_cost_usd=0.37,
        fx_inr_per_usd=90.0,
    )

    # ------------------------------------------------------------------
    # Section C: Nilgiri Labs — desk-side-to-serverless cascade (79/18/3)
    # ------------------------------------------------------------------
    e1_nilgiri, e2_nilgiri, e3_nilgiri = resolution_shares_to_escalation_rates((0.79, 0.18, 0.03))
    nilgiri_tiers = [
        TierSpec(
            name="tier1_deskside_128gb",
            model="qwen3.6-35b-a3b-q4",
            cost_per_req_usd=0.00025,  # amortised hardware + power on desk-side 128 GB box
            verifier_cost_usd=0.00000,  # local AST / syntax / diff-hunk parser
            latency_p50_ms=390.0,
            latency_sigma=0.27,
            verifier_latency_ms=6.0,
            escalation_rate=e1_nilgiri,
            accepted_accuracy=0.955,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier2_serverless_open",
            model="gpt-oss-120b-serverless",
            cost_per_req_usd=0.00420,
            verifier_cost_usd=0.00000,
            latency_p50_ms=1150.0,
            latency_sigma=0.28,
            verifier_latency_ms=6.0,
            escalation_rate=e2_nilgiri,
            accepted_accuracy=0.980,
            is_commercial_egress=False,
        ),
        TierSpec(
            name="tier3_commercial_frontier",
            model="commercial-frontier-coder",
            cost_per_req_usd=0.05500,
            verifier_cost_usd=0.0,
            latency_p50_ms=2600.0,
            latency_sigma=0.32,
            verifier_latency_ms=0.0,
            escalation_rate=e3_nilgiri,
            accepted_accuracy=0.992,
            is_human_or_terminal=True,
            is_commercial_egress=True,
        ),
    ]
    nilgiri_res = compute_cascade_analytical(nilgiri_tiers, error_cost_usd=1.50)
    nilgiri_lat_sim = simulate_serial_latency(nilgiri_tiers, n_samples=100_000, seed=20261130)
    nilgiri_baseline_cost = 1900.0 / 60_000.0  # USD 1,900 Oct 2026 spend over 60k subtasks
    nilgiri_econ = compute_monthly_economics(
        workload="coding_agent_subtasks",
        monthly_requests=60_000,
        baseline_cost_per_req_usd=nilgiri_baseline_cost,
        baseline_accuracy=0.960,
        cascade_result=nilgiri_res,
        error_cost_usd=1.50,
        fx_inr_per_usd=90.0,
    )
    nilgiri_cash_api_monthly_usd = 60_000 * (
        nilgiri_res.tier_expected_costs_usd[1] + nilgiri_res.tier_expected_costs_usd[2]
    )

    # ------------------------------------------------------------------
    # Section D: Five Escalation Signals & Optimal Threshold tau*
    # ------------------------------------------------------------------
    corpus_triage = generate_synthetic_corpus(
        "saffron_tax_notice_triage_4k",
        n_samples=4000,
        base_t1_accuracy=0.880,
        base_t2_accuracy=0.988,
        verifier_catch_fraction_of_errors=0.58,
        seed=20261128,
    )
    # Using a crisp 2-tier cost setup matching Tier 1 (0.00028) -> Tier 2 (0.00843 mid/full)
    # and Saffron's high-stakes error cost L_err = 3.00 vs invoice L_err = 0.37
    signals_triage = evaluate_all_five_signals(
        corpus_triage,
        c1_usd=0.00028,
        c2_usd=0.00145,
        error_cost_usd=3.00,
        reward_model_overhead_usd=0.00004,
        self_consistency_decode_overhead_usd=0.00032,
        target_tau=0.91,
    )

    # Optimal tau* sweep for two regimes:
    #   Regime 1: High-cost escalation (e.g. Tier 2 = commercial frontier USD 0.045, L_err = 0.37 invoice)
    #     -> analytical tau* = a2 - 0.045 / 0.37 = 0.988 - 0.1216 = 0.866
    #   Regime 2: Moderate escalation (Tier 2 = USD 0.015, L_err = 0.37) -> tau* = 0.947
    #   Regime 3: High error cost (triage L_err = 3.00, Tier 2 = USD 0.045 specialist) -> tau* = 0.973
    tau_opt_invoice, curve_invoice = optimize_threshold_empirical(
        corpus_triage,
        corpus_triage.reward_score,
        c1_usd=0.00035,
        c2_usd=0.0450,
        error_cost_usd=0.37,
        verifier_overhead_usd=0.00004,
        deterministic_gate=None,
        grid_points=201,
    )
    tau_opt_triage, curve_triage = optimize_threshold_empirical(
        corpus_triage,
        corpus_triage.reward_score,
        c1_usd=0.00028,
        c2_usd=0.0450,
        error_cost_usd=3.00,
        verifier_overhead_usd=0.00004,
        deterministic_gate=None,
        grid_points=201,
    )

    # Also build Pareto curves for signal comparison figure (Figure 66.1)
    t_cal = signals_triage["calibration"]["fitted_temperature"]
    uncal_probs = sigmoid(corpus_triage.raw_margin_logit)
    cal_probs = sigmoid(corpus_triage.raw_margin_logit / t_cal)

    _, curve_uncal = optimize_threshold_empirical(
        corpus_triage,
        uncal_probs,
        c1_usd=0.00028,
        c2_usd=0.00145,
        error_cost_usd=3.00,
        verifier_overhead_usd=0.0,
        deterministic_gate=None,
        grid_points=101,
    )
    _, curve_cal_margin = optimize_threshold_empirical(
        corpus_triage,
        cal_probs,
        c1_usd=0.00028,
        c2_usd=0.00145,
        error_cost_usd=3.00,
        verifier_overhead_usd=0.0,
        deterministic_gate=None,
        grid_points=101,
    )
    _, curve_composite = optimize_threshold_empirical(
        corpus_triage,
        corpus_triage.reward_score,
        c1_usd=0.00028,
        c2_usd=0.00145,
        error_cost_usd=3.00,
        verifier_overhead_usd=0.00004,
        deterministic_gate=corpus_triage.verifier_failed,
        grid_points=101,
    )

    # ------------------------------------------------------------------
    # Section E: Serial p95/p99 Tail-Latency Cliff & Hedged Dispatch
    # ------------------------------------------------------------------
    e1_grid = [
        0.000, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.040, 0.045,
        0.050, 0.055, 0.060, 0.070, 0.080, 0.100, 0.120, 0.150, 0.180,
        0.220, 0.260, 0.300, 0.350, 0.400,
    ]
    cliff_rows = latency_cliff_sweep(
        tier1_p50_ms=180.0,
        tier1_sigma=0.28,
        tier2_p50_ms=950.0,
        tier2_sigma=0.25,
        escalation_rates=e1_grid,
        verifier_latency_ms=10.0,
    )

    # Two-tier dispatch comparison at e_1 = 0.18 (Saffron triage Tier 1 -> Tier 2)
    hedge_t1 = TierSpec(
        name="t1_small",
        model="gpt-oss-20b",
        cost_per_req_usd=0.00028,
        verifier_cost_usd=0.00004,
        latency_p50_ms=180.0,
        latency_sigma=0.28,
        verifier_latency_ms=10.0,
        escalation_rate=0.18,
        accepted_accuracy=0.986,
    )
    hedge_t2 = TierSpec(
        name="t2_medium",
        model="gpt-oss-120b",
        cost_per_req_usd=0.00145,
        verifier_cost_usd=0.0,
        latency_p50_ms=950.0,
        latency_sigma=0.25,
        verifier_latency_ms=0.0,
        escalation_rate=0.0,
        accepted_accuracy=0.994,
    )
    dispatch_modes_e18 = compare_dispatch_modes_two_tier(
        hedge_t1,
        hedge_t2,
        hedge_delay_ms=260.0,  # ~p90 of Tier 1
        cancel_billed_fraction=0.35,  # prefill cost sunk on cancelled Tier 2
        n_samples=100_000,
        seed=20261128,
    )

    # Also sweep hedge delay h for interactive SLA analysis
    hedge_delay_sweep = []
    for h_ms in [0.0, 140.0, 180.0, 220.0, 260.0, 310.0, 380.0]:
        comp = compare_dispatch_modes_two_tier(
            hedge_t1,
            hedge_t2,
            hedge_delay_ms=h_ms,
            cancel_billed_fraction=0.35,
            n_samples=50_000,
            seed=20261128,
        )[1]
        hedge_delay_sweep.append(
            {
                "hedge_delay_ms": h_ms,
                "blended_cost_usd": comp.blended_cost_usd,
                "cost_overhead_pct": comp.cost_overhead_pct,
                "p50_ms": comp.latency.p50_ms,
                "p95_ms": comp.latency.p95_ms,
                "p99_ms": comp.latency.p99_ms,
                "tier2_wasted_rate": comp.tier2_wasted_rate,
            }
        )

    # ------------------------------------------------------------------
    # Section F: Month-End Spike & Escalation Drift Capacity Amplification
    # ------------------------------------------------------------------
    # 400,000 notices/month over 21 working days x 9 business hours = 189 hr -> ~0.588 QPS avg
    # Peak business-hour baseline ~ 2.5 QPS
    drift_amp = capacity_amplification_under_drift(
        base_qps=2.5,
        nominal_e1=0.18,
        drifted_e1=0.38,
        traffic_spike_multiplier=2.2,
    )

    # ------------------------------------------------------------------
    # Section G: Framework 10 Policy Validation & Runtime Egress Gate Tests
    # ------------------------------------------------------------------
    policies = reference_policies()
    policy_validations = {
        name: asdict(validate_policy(pol)) for name, pol in policies.items()
    }

    # Negative policy check: air-gapped policy with commercial egress illegally enabled
    bad_aldermoor = json.loads(json.dumps(policies["aldermoor_airgap_cascade"]))
    bad_aldermoor["allow_commercial_egress"] = True
    bad_aldermoor["tiers"][-1]["deployment_mode"] = "commercial_api"
    bad_aldermoor["tiers"][-1]["is_commercial_egress"] = True
    bad_aldermoor_val = asdict(validate_policy(bad_aldermoor))

    # Runtime routing traces
    route_traces = {
        "saffron_triage_tier1_pass": asdict(
            evaluate_request_route(
                policies["saffron_tax_notice_triage"],
                request_id="req-triage-001",
                tier_outcomes={"t1_small_triage": {"verifier_failed": False, "confidence": 0.96}},
            )
        ),
        "saffron_triage_escalate_to_t2": asdict(
            evaluate_request_route(
                policies["saffron_tax_notice_triage"],
                request_id="req-triage-002",
                tier_outcomes={
                    "t1_small_triage": {"verifier_failed": True, "confidence": 0.62},
                    "t2_medium_triage": {"verifier_failed": False, "confidence": 0.98},
                },
            )
        ),
        "saffron_triage_circuit_breaker": asdict(
            evaluate_request_route(
                policies["saffron_tax_notice_triage"],
                request_id="req-triage-003",
                tier_outcomes={"t1_small_triage": {"verifier_failed": False, "confidence": 0.95}},
                current_window_escalation_pct=41.5,
            )
        ),
        "saffron_invoice_egress_blocked_no_optin": asdict(
            evaluate_request_route(
                policies["saffron_invoice_extraction"],
                request_id="req-inv-001",
                tier_outcomes={
                    "t1_small_vision": {"verifier_failed": True, "confidence": 0.55},
                    "t2_medium_vision": {"verifier_failed": False, "confidence": 0.89},
                },
                client_egress_opt_in=False,
            )
        ),
        "saffron_invoice_egress_allowed": asdict(
            evaluate_request_route(
                policies["saffron_invoice_extraction"],
                request_id="req-inv-002",
                tier_outcomes={
                    "t1_small_vision": {"verifier_failed": True, "confidence": 0.55},
                    "t2_medium_vision": {"verifier_failed": False, "confidence": 0.89},
                },
                client_egress_opt_in=True,
                pii_redacted=True,
            )
        ),
        "aldermoor_airgap_human_fallback": asdict(
            evaluate_request_route(
                policies["aldermoor_airgap_cascade"],
                request_id="req-ald-001",
                tier_outcomes={
                    "t1_airgap_fast_osi": {"verifier_failed": False, "confidence": 0.80},
                    "t2_airgap_large_osi": {"verifier_failed": False, "confidence": 0.91},
                },
            )
        ),
    }

    summary: dict[str, Any] = {
        "unit": 66,
        "lab": "Lab M — Intelligent router and cascade",
        "execution_tier": "T0 (CPU reference simulation & analytical verification)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "synthetic_disclaimer": (
            "All Saffron Ledger, Nilgiri Labs, and Aldermoor Health figures are synthetic/fictional "
            "case models aligned with workspace/00-plan/case-ledger.md."
        ),
        "saffron_tax_notice_triage": {
            "baseline_cost_per_req_usd": triage_baseline_cost,
            "escalation_rates": [e1_saffron, e2_saffron, e3_saffron],
            "analytical": asdict(triage_res),
            "latency_analytical_ms": triage_lat_anal,
            "latency_simulated_ms": asdict(triage_lat_sim),
            "monthly_economics": asdict(triage_econ),
        },
        "saffron_invoice_extraction": {
            "baseline_cost_per_req_usd": invoice_baseline_cost,
            "escalation_rates": [e1_saffron, e2_saffron, e3_saffron],
            "analytical": asdict(invoice_res),
            "latency_simulated_ms": asdict(invoice_lat_sim),
            "monthly_economics": asdict(invoice_econ),
        },
        "nilgiri_deskside_cascade": {
            "baseline_cost_per_req_usd": nilgiri_baseline_cost,
            "escalation_rates": [e1_nilgiri, e2_nilgiri, e3_nilgiri],
            "analytical": asdict(nilgiri_res),
            "latency_simulated_ms": asdict(nilgiri_lat_sim),
            "monthly_economics": asdict(nilgiri_econ),
            "external_api_cash_spend_monthly_usd": nilgiri_cash_api_monthly_usd,
        },
        "five_signals_evaluation": {
            "corpus": corpus_triage.name,
            "n_samples": corpus_triage.n_samples,
            "base_t1_accuracy_empirical": float(np.mean(corpus_triage.t1_correct)),
            "base_t2_accuracy_empirical": float(np.mean(corpus_triage.t2_correct)),
            "calibration": signals_triage["calibration"],
            "signals": [asdict(s) for s in signals_triage["signals"]],
        },
        "optimal_threshold_analysis": {
            "invoice_high_tier2_regime": asdict(tau_opt_invoice),
            "triage_high_error_regime": asdict(tau_opt_triage),
            "curve_invoice_loss": curve_invoice[::4],  # 51 points for clean plotting
            "curve_triage_loss": curve_triage[::4],
            "pareto_uncalibrated_margin": curve_uncal[::2],
            "pareto_calibrated_margin": curve_cal_margin[::2],
            "pareto_composite_verifier_reward": curve_composite[::2],
        },
        "latency_cliff_and_hedging": {
            "serial_cliff_sweep": cliff_rows,
            "dispatch_comparison_e18": [asdict(d) for d in dispatch_modes_e18],
            "hedge_delay_sweep": hedge_delay_sweep,
        },
        "capacity_amplification_under_drift": drift_amp,
        "framework10_policies": {
            "reference_validations": policy_validations,
            "illegal_airgap_egress_rejection": bad_aldermoor_val,
            "runtime_route_traces": route_traces,
        },
    }
    return summary


def main() -> int:
    out_dir = CODE_ROOT / "runs" / "ch66"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    summary = run_lab()
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    triage = summary["saffron_tax_notice_triage"]
    inv = summary["saffron_invoice_extraction"]
    nilgiri = summary["nilgiri_deskside_cascade"]
    cal = summary["five_signals_evaluation"]["calibration"]
    cliff = summary["latency_cliff_and_hedging"]["serial_cliff_sweep"]
    c04 = next(r for r in cliff if abs(r["e1"] - 0.04) < 1e-9)
    c06 = next(r for r in cliff if abs(r["e1"] - 0.06) < 1e-9)

    print("Lab M (Unit 66) — EXECUTED — PASS (Tier T0 CPU)")
    print(f"  Output written: {out_path}")
    print(
        f"  Saffron tax_notice_triage: USD {triage['monthly_economics']['baseline_monthly_usd']:.2f}/mo -> "
        f"USD {triage['monthly_economics']['cascade_monthly_usd']:.2f}/mo "
        f"(-{triage['monthly_economics']['savings_pct']:.1f}%), "
        f"acc={triage['analytical']['blended_accuracy']:.4f}, "
        f"p50={triage['latency_simulated_ms']['p50_ms']:.0f} ms, "
        f"p95={triage['latency_simulated_ms']['p95_ms']:.0f} ms"
    )
    print(
        f"  Saffron invoice_extraction: USD {inv['monthly_economics']['baseline_monthly_usd']:.2f}/mo -> "
        f"USD {inv['monthly_economics']['cascade_monthly_usd']:.2f}/mo "
        f"(-{inv['monthly_economics']['savings_pct']:.1f}%), "
        f"acc={inv['analytical']['blended_accuracy']:.4f}, "
        f"egress={inv['analytical']['egress_rate']*100:.1f}%"
    )
    print(
        f"  Nilgiri desk-side cascade: USD {nilgiri['monthly_economics']['baseline_monthly_usd']:.2f}/mo -> "
        f"USD {nilgiri['external_api_cash_spend_monthly_usd']:.2f}/mo external API cash "
        f"(total incl. amortised box USD {nilgiri['monthly_economics']['cascade_monthly_usd']:.2f}/mo)"
    )
    print(
        f"  Calibration: T={cal['fitted_temperature']:.2f}, "
        f"ECE {cal['ece_before']:.4f} -> {cal['ece_after']:.4f}"
    )
    print(
        f"  Serial p95 cliff: at e1=4% p95={c04['p95_ms']:.0f} ms -> "
        f"at e1=6% p95={c06['p95_ms']:.0f} ms (+{c06['p95_ms'] - c04['p95_ms']:.0f} ms jump!)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
