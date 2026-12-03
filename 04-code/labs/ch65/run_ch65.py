"""Lab M (Unit 65): Routing from first principles — Tier T0 CPU executable runner.

Runs all four routing paradigms plus the layered hybrid policy+classifier router
on synthetic Saffron Ledger, Nilgiri Labs, and Aldermoor Health Data scenarios,
evaluates asymmetric misroute regret, Pareto APGR, calibration (ECE/Brier),
and TTFT latency budgets, and writes deterministic output to
`runs/ch65/summary.json`.

Usage:
    cd workspace/04-code
    PYTHONPATH=. python labs/ch65/run_ch65.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from shlh.routing import (
    STANDARD_ROUTER_PROFILES,
    EncoderClassifierRouter,
    HybridPolicyClassifierRouter,
    MatrixFactorisationRouter,
    PolicyRuleRouter,
    SemanticCentroidRouter,
    analytical_ttft_payback_ms,
    bayes_optimal_threshold,
    compute_calibration_report,
    evaluate_routing_decisions,
    generate_tax_notice_dataset,
    prefix_cache_fragmentation_penalty,
    request_bayes_threshold,
    saffron_fleet,
    simulate_aldermoor_hard_policy_audit,
    simulate_nilgiri_router,
    simulate_saffron_portfolio,
    simulate_ttft_budget,
    sweep_pareto_frontier,
)


def _eval_to_dict(ev: Any, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    out = {
        "threshold": round(float(ev.threshold), 6),
        "tp": ev.confusion.tp,
        "fn": ev.confusion.fn,
        "fp": ev.confusion.fp,
        "tn": ev.confusion.tn,
        "strong_rate": round(ev.confusion.strong_rate, 4),
        "recall": round(ev.confusion.recall, 4),
        "false_downgrade_rate": round(ev.confusion.false_downgrade_rate, 4),
        "false_upgrade_rate": round(ev.confusion.false_upgrade_rate, 4),
        "precision": round(ev.confusion.precision, 4),
        "mean_inference_cost_usd": round(ev.mean_inference_cost_usd, 6),
        "mean_error_rework_usd": round(ev.mean_error_rework_usd, 6),
        "mean_total_cost_usd": round(ev.mean_total_cost_usd, 6),
        "oracle_total_cost_usd": round(ev.oracle_total_cost_usd, 6),
        "expected_regret_usd": round(ev.expected_regret_usd, 6),
        "monthly_400k_inf_usd": round(ev.mean_inference_cost_usd * 400_000, 2),
        "monthly_400k_rework_usd": round(ev.mean_error_rework_usd * 400_000, 2),
        "monthly_400k_total_usd": round(ev.mean_total_cost_usd * 400_000, 2),
        "monthly_400k_regret_usd": round(ev.expected_regret_usd * 400_000, 2),
        "mean_quality": round(ev.mean_quality, 5),
        "quality_recovery": round(ev.quality_recovery, 4),
        "inference_cost_saving_vs_strong": round(ev.inference_cost_saving_vs_strong, 4),
        "total_cost_saving_vs_strong": round(ev.total_cost_saving_vs_strong, 4),
    }
    if extra:
        out.update(extra)
    return out


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute the full Unit 65 Tier T0 CPU lab deterministically."""
    fleet = saffron_fleet()
    # Tax-notice triage routes between open small_open_8b and commercial mid_api (the Ch 1 baseline)
    small = fleet["small_open_8b"]
    strong = fleet["mid_api"]

    # 1. Generate Saffron Ledger's synthetic 2,000-notice golden set (train / cal / test)
    dataset = generate_tax_notice_dataset(n_samples=2000, seed=20270315, ood_fraction=0.025)
    # Train and calibrate ONLY on in-distribution labelled history; test includes unseen OOD writs!
    in_dist = [r for r in dataset if not r.is_ood]
    ood_all = [r for r in dataset if r.is_ood]
    train_set = in_dist[:1000]
    cal_set = in_dist[1000:1400]
    test_set = in_dist[1400:1950] + ood_all[:25]  # 575 held-out notices (550 ID + 25 novel OOD writs)

    y_test = [r.is_hard for r in test_set]
    n_hard_test = sum(1 for r in test_set if r.is_hard)
    n_ood_test = sum(1 for r in test_set if r.is_ood)
    n_short_hard_test = sum(1 for r in test_set if r.is_hard and r.prompt_tokens < 1400)

    # Compute mean Bayes threshold on test set
    mean_tau_star = float(np.mean([request_bayes_threshold(r, small, strong) for r in test_set]))
    # Typical tax notice (1100 prompt, 300 cached, 30 out, 650 reasoning)
    c_sm_typ = small.estimate_inference_cost_usd(1100, 30, 300, 650)
    c_st_typ = strong.estimate_inference_cost_usd(1100, 30, 300, 650)
    typ_c_over = c_st_typ - c_sm_typ
    typ_c_down = 0.42 * 3.00  # 42% accuracy gap * USD 3.00 misroute cost
    typ_tau_star = bayes_optimal_threshold(typ_c_over, typ_c_down)

    # Worked problem 65.1 thresholds across 3 workloads (tax, invoice, EU contract)
    wp65_1 = {
        "tax_notice_triage": {
            "c_small_usd": round(c_sm_typ, 6),
            "c_strong_usd": round(c_st_typ, 6),
            "c_over_usd": round(typ_c_over, 6),
            "c_down_usd": round(typ_c_down, 4),
            "tau_star": round(typ_tau_star, 6),
        },
        "invoice_extraction": {
            "c_small_usd": round(fleet["small_vision_8b"].estimate_inference_cost_usd(1800, 220, 420, 0), 6),
            "c_strong_usd": round(fleet["mid_open_120b"].estimate_inference_cost_usd(1800, 220, 420, 0), 6),
            "c_over_usd": round(
                fleet["mid_open_120b"].estimate_inference_cost_usd(1800, 220, 420, 0)
                - fleet["small_vision_8b"].estimate_inference_cost_usd(1800, 220, 420, 0),
                6,
            ),
            "c_down_usd": round(0.28 * 0.37, 4),
            "tau_star": round(
                bayes_optimal_threshold(
                    fleet["mid_open_120b"].estimate_inference_cost_usd(1800, 220, 420, 0)
                    - fleet["small_vision_8b"].estimate_inference_cost_usd(1800, 220, 420, 0),
                    0.28 * 0.37,
                ),
                6,
            ),
        },
        "contract_review_eu": {
            "c_small_usd": round(fleet["mid_open_120b"].estimate_inference_cost_usd(38000, 2500, 600, 4000), 6),
            "c_strong_usd": round(fleet["frontier_eu"].estimate_inference_cost_usd(38000, 2500, 600, 4000), 6),
            "c_over_usd": round(
                fleet["frontier_eu"].estimate_inference_cost_usd(38000, 2500, 600, 4000)
                - fleet["mid_open_120b"].estimate_inference_cost_usd(38000, 2500, 600, 4000),
                6,
            ),
            "c_down_usd": round(0.18 * 400.0, 4),
            "tau_star": round(
                bayes_optimal_threshold(
                    fleet["frontier_eu"].estimate_inference_cost_usd(38000, 2500, 600, 4000)
                    - fleet["mid_open_120b"].estimate_inference_cost_usd(38000, 2500, 600, 4000),
                    0.18 * 400.0,
                ),
                6,
            ),
        },
    }

    # 2. Fit all four paradigms
    policy_len_router = PolicyRuleRouter(
        fleet=fleet,
        length_escalation_tokens=1400,
        latency_ms=0.18,
    )

    # Overconfident raw encoder (simulating deep fine-tuned transformer logit sharpening 3.5x)
    encoder_router = EncoderClassifierRouter(
        l2_reg=0.003,
        lr=0.45,
        n_iters=700,
        latency_ms=5.5,
        simulate_overconfidence_factor=3.5,
    ).fit(train_set, cal_requests=cal_set)

    centroid_router = SemanticCentroidRouter(
        softmax_temp=0.18,
        ood_cosine_threshold=0.52,
        latency_ms=3.2,
    ).fit(train_set)

    centroid_no_ood = SemanticCentroidRouter(
        softmax_temp=0.18,
        ood_cosine_threshold=-1.0,  # Disabled OOD guard to measure ablation
        latency_ms=3.2,
    ).fit(train_set)

    mf_router = MatrixFactorisationRouter(
        latent_dim=6,
        l2_reg=0.005,
        lr=0.30,
        n_iters=700,
        latency_ms=4.0,
        seed=20270315,
    ).fit_pairwise(train_set, small_name="small_open_8b", strong_name="mid_api", cal_requests=cal_set)

    hybrid_router = HybridPolicyClassifierRouter(
        policy_router=PolicyRuleRouter(fleet=fleet, latency_ms=0.18),
        encoder_router=encoder_router,
        centroid_router=centroid_router,
        override_threshold=None,  # Uses exact per-request Bayes tau*(x)
        total_router_latency_ms=5.8,
    )

    # 3. Score test set across all paradigms
    enc_raw_probs = encoder_router.predict_proba(test_set, calibrated=False)
    enc_cal_probs = encoder_router.predict_proba(test_set, calibrated=True)
    cen_probs = centroid_router.predict_proba(test_set)
    cen_no_ood_probs = centroid_no_ood.predict_proba(test_set)
    mf_probs = mf_router.predict_strong_needed_proba(test_set, "small_open_8b", "mid_api", calibrated=True)

    # Hybrid decisions
    hybrid_decisions = [hybrid_router.route(r, "small_open_8b", "mid_api") for r in test_set]
    hybrid_route_strong = [d.selected_model == "mid_api" for d in hybrid_decisions]
    hybrid_ood_caught = sum(1 for r, d in zip(test_set, hybrid_decisions) if r.is_ood and d.stage_resolved == "ood_escalate")

    # Length-only rule decisions
    len_decisions = [policy_len_router.route(r, "small_open_8b", "mid_api") for r in test_set]
    len_route_strong = [d.selected_model == "mid_api" for d in len_decisions]

    # Evaluate baselines and all paradigms
    comparisons: Dict[str, Dict[str, Any]] = {
        "always_small_8b": _eval_to_dict(
            evaluate_routing_decisions(test_set, [False] * len(test_set), small, strong, threshold=1.0),
            {"router_latency_ms": 0.0},
        ),
        "always_strong_mid_api": _eval_to_dict(
            evaluate_routing_decisions(test_set, [True] * len(test_set), small, strong, threshold=0.0),
            {"router_latency_ms": 0.0},
        ),
        "rule_length_1400": _eval_to_dict(
            evaluate_routing_decisions(test_set, len_route_strong, small, strong, threshold=1400.0),
            {"router_latency_ms": 0.18},
        ),
        "centroid_no_ood_bayes": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= typ_tau_star) for p in cen_no_ood_probs], small, strong, threshold=typ_tau_star
            ),
            {"router_latency_ms": 3.2},
        ),
        "centroid_with_ood_bayes": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= typ_tau_star) for p in cen_probs], small, strong, threshold=typ_tau_star
            ),
            {"router_latency_ms": 3.2},
        ),
        "encoder_raw_tau_050": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= 0.50) for p in enc_raw_probs], small, strong, threshold=0.50
            ),
            {"router_latency_ms": 5.5},
        ),
        "encoder_raw_bayes_tau": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= typ_tau_star) for p in enc_raw_probs], small, strong, threshold=typ_tau_star
            ),
            {"router_latency_ms": 5.5},
        ),
        "encoder_cal_tau_050": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= 0.50) for p in enc_cal_probs], small, strong, threshold=0.50
            ),
            {"router_latency_ms": 5.5},
        ),
        "encoder_cal_bayes_tau": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= typ_tau_star) for p in enc_cal_probs], small, strong, threshold=typ_tau_star
            ),
            {"router_latency_ms": 5.5},
        ),
        "mf_routellm_cal_bayes": _eval_to_dict(
            evaluate_routing_decisions(
                test_set, [bool(p >= typ_tau_star) for p in mf_probs], small, strong, threshold=typ_tau_star
            ),
            {"router_latency_ms": 4.0},
        ),
        "hybrid_policy_ood_encoder": _eval_to_dict(
            evaluate_routing_decisions(test_set, hybrid_route_strong, small, strong, threshold=mean_tau_star),
            {
                "router_latency_ms": 5.8,
                "ood_total": n_ood_test,
                "ood_caught_by_guard": hybrid_ood_caught,
            },
        ),
    }

    # 4. Pareto frontier & APGR for each scoring paradigm
    # For length heuristic, use normalised prompt_tokens as continuous score
    len_scores = np.asarray([r.prompt_tokens / 4000.0 for r in test_set], dtype=float)
    pareto_len = sweep_pareto_frontier(test_set, len_scores, small, strong)
    pareto_cen = sweep_pareto_frontier(test_set, cen_probs, small, strong)
    pareto_enc = sweep_pareto_frontier(test_set, enc_cal_probs, small, strong)
    pareto_mf = sweep_pareto_frontier(test_set, mf_probs, small, strong)

    def _pareto_dict(p: Any) -> Dict[str, Any]:
        return {
            "roc_auc": round(p.roc_auc, 4),
            "pr_auc": round(p.pr_auc, 4),
            "apgr": round(p.apgr, 4),
            "apgr_random": p.apgr_random,
            "cost_saving_at_95pct_recovery": round(p.cost_saving_at_95pct_recovery, 4),
            "cost_saving_at_98pct_recovery": round(p.cost_saving_at_98pct_recovery, 4),
            "min_regret_threshold": round(p.min_regret_threshold, 5),
            "min_regret_usd": round(p.min_regret_usd, 6),
        }

    pareto_summary = {
        "length_heuristic": _pareto_dict(pareto_len),
        "semantic_centroid_ood": _pareto_dict(pareto_cen),
        "encoder_calibrated": _pareto_dict(pareto_enc),
        "mf_routellm_calibrated": _pareto_dict(pareto_mf),
    }

    # 5. Calibration diagnostics (Before vs After temperature scaling on in-distribution test slice)
    test_id = [r for r in test_set if not r.is_ood]
    y_test_id = [r.is_hard for r in test_id]
    enc_raw_id = encoder_router.predict_proba(test_id, calibrated=False)
    enc_cal_id = encoder_router.predict_proba(test_id, calibrated=True)
    mf_cal_id = mf_router.predict_strong_needed_proba(test_id, "small_open_8b", "mid_api", calibrated=True)

    cal_before_id = compute_calibration_report(y_test_id, enc_raw_id, n_bins=10)
    cal_after_id = compute_calibration_report(y_test_id, enc_cal_id, n_bins=10)
    cal_mf_id = compute_calibration_report(y_test_id, mf_cal_id, n_bins=10)

    # Also evaluate raw vs calibrated encoder on ID-only slice at Bayes tau* to isolate calibration gain
    id_eval_raw_bayes = _eval_to_dict(
        evaluate_routing_decisions(
            test_id, [bool(p >= typ_tau_star) for p in enc_raw_id], small, strong, threshold=typ_tau_star
        )
    )
    id_eval_cal_bayes = _eval_to_dict(
        evaluate_routing_decisions(
            test_id, [bool(p >= typ_tau_star) for p in enc_cal_id], small, strong, threshold=typ_tau_star
        )
    )

    def _cal_dict(c: Any, temp: float | None = None) -> Dict[str, Any]:
        d = {
            "brier_score": round(c.brier_score, 5),
            "brier_reliability": round(c.brier_reliability, 5),
            "brier_resolution": round(c.brier_resolution, 5),
            "brier_uncertainty": round(c.brier_uncertainty, 5),
            "ece_uniform": round(c.ece_uniform, 5),
            "ece_adaptive": round(c.ece_adaptive, 5),
            "mce_uniform": round(c.mce_uniform, 5),
            "nll": round(c.nll, 5),
        }
        if temp is not None:
            d["temperature"] = round(temp, 4)
        return d

    calibration = {
        "in_dist_test_size": len(test_id),
        "encoder_raw_overconfident_id": _cal_dict(cal_before_id, temp=1.0),
        "encoder_temp_scaled_id": _cal_dict(cal_after_id, temp=encoder_router.temperature_),
        "mf_routellm_temp_scaled_id": _cal_dict(cal_mf_id, temp=mf_router.temperature_),
        "id_slice_raw_at_bayes_tau": id_eval_raw_bayes,
        "id_slice_cal_at_bayes_tau": id_eval_cal_bayes,
    }

    # 6. Router latency budget & interactive TTFT SLO simulation
    # Interactive tax-notice / agentic triage: 1,100 prompt, 300 cached, alpha=0.22 strong rate, SLO=250 ms
    ttft_results: List[Dict[str, Any]] = []
    for key in [
        "no_router_strong",
        "policy_rule",
        "semantic_centroid",
        "matrix_factorisation",
        "encoder_classifier",
        "llm_router_8b",
    ]:
        prof = STANDARD_ROUTER_PROFILES[key]
        alpha = 1.0 if key == "no_router_strong" else 0.22
        res = simulate_ttft_budget(
            router_profile=prof,
            small=small,
            strong=strong,
            prompt_tokens=1100,
            cached_tokens=300,
            strong_fraction=alpha,
            slo_ms=250.0,
            n_trials=20_000,
            seed=20270315,
        )
        ttft_results.append(
            {
                "key": key,
                "router_name": res.router_name,
                "router_mean_ms": res.router_mean_ms,
                "strong_fraction": res.strong_fraction,
                "ttft_mean_ms": round(res.ttft_mean_ms, 2),
                "ttft_p50_ms": round(res.ttft_p50_ms, 2),
                "ttft_p95_ms": round(res.ttft_p95_ms, 2),
                "ttft_p99_ms": round(res.ttft_p99_ms, 2),
                "slo_ms": res.slo_ms,
                "slo_breach_rate": round(res.slo_breach_rate, 4),
                "net_mean_ttft_saving_ms": round(res.net_mean_ttft_saving_ms, 2),
                "payback_positive": res.payback_positive,
            }
        )

    # Analytical TTFT payback check
    sm_ttft = small.estimate_ttft_ms(1100, 300)
    st_ttft = strong.estimate_ttft_ms(1100, 300)
    ttft_analytical = {
        "small_ttft_ms": round(sm_ttft, 2),
        "strong_ttft_ms": round(st_ttft, 2),
        "strong_fraction": 0.22,
        "max_tolerable_router_ms": round(analytical_ttft_payback_ms(sm_ttft, st_ttft, 0.22, 0.0), 2),
        "encoder_5_5ms_net_gain_ms": round(analytical_ttft_payback_ms(sm_ttft, st_ttft, 0.22, 5.5), 2),
        "llm_150ms_net_gain_ms": round(analytical_ttft_payback_ms(sm_ttft, st_ttft, 0.22, 150.0), 2),
    }

    # Prefix-cache fragmentation penalty on a 15-turn coding session (12,000-token prefix)
    prefix_frag = prefix_cache_fragmentation_penalty(
        n_turns=15,
        prefix_tokens=12_000,
        switch_probability=0.35,
        uncached_cost_per_mtok=10.0,
        cached_cost_per_mtok=1.0,
    )
    prefix_frag = {k: round(v, 5) for k, v in prefix_frag.items()}

    # 7. Running cases
    saffron_portfolio = simulate_saffron_portfolio()
    nilgiri_case = simulate_nilgiri_router(n_requests=5000, seed=20270316)
    aldermoor_case = simulate_aldermoor_hard_policy_audit()

    summary: Dict[str, Any] = {
        "unit": 65,
        "title": "Routing from first principles",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": "All organisations, traffic volumes, token prices, error costs, and latency profiles are synthetic/fictional Tier T0 models.",
        "dataset_summary": {
            "total_notices": len(dataset),
            "train_size": len(train_set),
            "cal_size": len(cal_set),
            "test_size": len(test_set),
            "test_hard_count": n_hard_test,
            "test_hard_fraction": round(n_hard_test / len(test_set), 4),
            "test_ood_count": n_ood_test,
            "test_short_hard_under_1400_tok": n_short_hard_test,
            "typical_bayes_tau_star": round(typ_tau_star, 6),
            "mean_test_bayes_tau_star": round(mean_tau_star, 6),
        },
        "worked_problem_65_1_thresholds": wp65_1,
        "tax_notice_paradigm_comparison": comparisons,
        "pareto_apgr_summary": pareto_summary,
        "calibration_diagnostics": calibration,
        "ttft_latency_budget": {
            "analytical": ttft_analytical,
            "simulated_20k_trials": ttft_results,
            "prefix_cache_fragmentation_15turn": prefix_frag,
        },
        "running_cases": {
            "saffron_ledger_7_workloads": saffron_portfolio,
            "nilgiri_labs_deskside_split": nilgiri_case,
            "aldermoor_hard_policy_audit": aldermoor_case,
        },
    }

    if output_path is None:
        output_path = Path(__file__).resolve().parents[2] / "runs" / "ch65" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_lab()
    print(f"Unit {res['unit']} lab completed: {res['execution_status']}")
    ds = res["dataset_summary"]
    print(
        f"Test split: {ds['test_size']} notices ({ds['test_hard_count']} hard, "
        f"{ds['test_ood_count']} OOD, {ds['test_short_hard_under_1400_tok']} short hard <1400 tok), "
        f"typical tau*={ds['typical_bayes_tau_star']:.5f}"
    )
    for name, row in res["tax_notice_paradigm_comparison"].items():
        print(
            f"  {name:28s} strong={row['strong_rate']*100:5.1f}% "
            f"recall={row['recall']*100:5.1f}% "
            f"tot_400k=${row['monthly_400k_total_usd']:9,.2f} "
            f"regret_400k=${row['monthly_400k_regret_usd']:8,.2f}"
        )
