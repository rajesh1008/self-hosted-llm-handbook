#!/usr/bin/env python3
"""Unit 30 Tier T0 CPU Lab: Critical Anatomy of Benchmarks, Leaderboards & Governance.

Executes all numerical derivations, synthetic Arena style-confounding simulations,
contamination/saturation/prompt-sensitivity diagnostics, rank-correlation audits
for Saffron Ledger and Nilgiri Labs, and model-card governance scoring for
Saffron Ledger and Aldermoor Health Data GmbH.

Usage:
    cd workspace/04-code
    PYTHONPATH=. python labs/ch30/run_ch30.py
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from shlh.benchcritique import (
    audit_model_card,
    bootstrap_bradley_terry,
    compare_leaderboard_vs_task,
    default_model_card_samples,
    default_saffron_candidates,
    fit_style_controlled_bt,
    generate_synthetic_arena_matches,
    ngram_overlap_audit,
    perplexity_ratio_probe,
    prompt_sensitivity_analysis,
    saturation_headroom_report,
    simulate_goodhart_drift,
    temporal_leakage_audit,
)

LAB_SEED = 20261203


def _build_synthetic_contamination_corpus(seed: int) -> Tuple[List[Tuple[str, bool]], List[str]]:
    """Construct a deterministic 200-item benchmark + pretraining corpus with 22% overlap."""
    rng = random.Random(seed)
    topics = [
        "gst credit reconciliation",
        "depreciation asset block",
        "withholding tax treaty",
        "audit materiality standard",
        "delayed payment disallowance",
        "gdpr processor liability",
        "json patch validation",
        "quantisation group scaling",
    ]

    pretraining_docs: List[str] = []
    eval_items: List[Tuple[str, bool]] = []

    for idx in range(200):
        topic = topics[idx % len(topics)]
        # Unique 10+ token sentence per item so clean items never share an 8-gram
        variant = (
            f"docket {idx:03d} assessment {2020 + (idx % 6)} regarding {topic} "
            f"section {idx + 11} subsection {(idx % 7) + 1} ruling verify"
        )
        is_contaminated = idx < 44  # 22.0% exact 8-gram overlap
        if is_contaminated:
            pretraining_docs.append(f"archived forum post discussing {variant} with final answer key")
            # Memorised items answered correctly 41 / 44 = 93.18%
            is_correct = idx < 41
        else:
            # Unrelated background document in corpus
            pretraining_docs.append(
                f"general textbook note {idx:03d} overview on macroeconomics inflation and trade balances"
            )
            # Clean unseen items answered correctly 112 / 156 = 71.79%
            is_correct = (idx - 44) < 112
        eval_items.append((variant, is_correct))

    rng.shuffle(eval_items)
    return eval_items, pretraining_docs


def _build_temporal_items() -> List[Tuple[str, bool]]:
    """180 synthetic coding/regulatory items stratified before and after 2025-12-31."""
    items: List[Tuple[str, bool]] = []
    # 100 pre-cutoff items (2025-01-15 to 2025-12-20): 84/100 correct (84.0%)
    for i in range(100):
        month = (i % 12) + 1
        day = (i % 25) + 1
        items.append((f"2025-{month:02d}-{day:02d}", i < 84))
    # 80 post-cutoff items (2026-01-10 to 2026-10-25): 51/80 correct (63.75%)
    for i in range(80):
        month = (i % 10) + 1
        day = (i % 25) + 1
        items.append((f"2026-{month:02d}-{day:02d}", i < 51))
    return items


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute all Unit 30 Tier T0 analyses and persist summary.json."""
    # ------------------------------------------------------------------
    # Section A: Synthetic Arena Bradley-Terry, Bootstrap CIs & Style Control
    # ------------------------------------------------------------------
    true_elos = {
        "Qwen3.5-397B-A17B": 1318.0,
        "Mistral-Large-4": 1308.0,
        "gpt-oss-120b": 1302.0,
        "Gemma-4-31B": 1296.0,
        "DeepSeek-V4-Flash": 1290.0,
        "Qwen3.6-35B-A3B": 1286.0,
        "Gemma-4-26B-A4B": 1274.0,
        "ChatterMax-72B-Arena": 1252.0,  # Weakest true capability, heavily style-tuned
    }
    model_styles = {
        "ChatterMax-72B-Arena": {"log_len": 0.90, "markdown_density": 1.15, "bullet_list": 0.95},
        "Qwen3.5-397B-A17B": {"log_len": 0.10, "markdown_density": 0.10, "bullet_list": 0.10},
        "Mistral-Large-4": {"log_len": 0.05, "markdown_density": 0.05, "bullet_list": 0.05},
        "DeepSeek-V4-Flash": {"log_len": 0.18, "markdown_density": 0.22, "bullet_list": 0.15},
        "gpt-oss-120b": {"log_len": -0.22, "markdown_density": -0.30, "bullet_list": -0.20},
        "Gemma-4-31B": {"log_len": -0.30, "markdown_density": -0.38, "bullet_list": -0.28},
        "Qwen3.6-35B-A3B": {"log_len": -0.34, "markdown_density": -0.42, "bullet_list": -0.32},
        "Gemma-4-26B-A4B": {"log_len": -0.37, "markdown_density": -0.42, "bullet_list": -0.45},
    }
    true_style_betas = {
        "log_len": 0.26,
        "markdown_density": 0.19,
        "bullet_list": 0.12,
    }
    matches = generate_synthetic_arena_matches(
        true_elos,
        model_styles,
        true_style_betas,
        matches_per_pair=50,
        tie_band=0.08,
        seed=LAB_SEED,
    )
    raw_ratings, boot_diag = bootstrap_bradley_terry(
        matches,
        n_bootstrap=300,
        ci_level=0.95,
        base_elo=1290.0,
        seed=LAB_SEED,
    )
    style_fit = fit_style_controlled_bt(
        matches,
        style_features=("log_len", "markdown_density", "bullet_list"),
        base_elo=1290.0,
    )

    # ------------------------------------------------------------------
    # Section B: Goodhart's Law Optimisation Trajectory
    # ------------------------------------------------------------------
    goodhart_curve = simulate_goodhart_drift()
    best_utility_pt = max(goodhart_curve, key=lambda p: p.true_task_utility)
    final_pt = goodhart_curve[-1]

    # ------------------------------------------------------------------
    # Section C: Contamination, Min-K% Prob & Temporal Leakage
    # ------------------------------------------------------------------
    eval_items, corpus_docs = _build_synthetic_contamination_corpus(LAB_SEED)
    contam_report = ngram_overlap_audit(eval_items, corpus_docs, n=8, min_matching_ngrams=1)

    # Synthetic token log-probabilities for verbatim leaked item vs clean paraphrase
    orig_logprobs = [
        -0.18, -0.24, -0.15, -0.31, -0.22, -0.40, -0.19, -0.28, -0.35, -0.16,
        -0.25, -0.44, -0.21, -0.33, -0.29, -0.52, -0.17, -0.26, -0.38, -0.48,
    ]
    para_logprobs = [
        -0.65, -1.42, -0.88, -2.15, -1.10, -1.94, -0.74, -1.62, -2.48, -0.95,
        -1.31, -2.85, -0.82, -1.76, -1.24, -3.12, -0.91, -1.55, -2.30, -2.68,
    ]
    ppl_probe = perplexity_ratio_probe(orig_logprobs, para_logprobs)

    temporal_report = temporal_leakage_audit(_build_temporal_items(), cutoff_date="2025-12-31")

    # ------------------------------------------------------------------
    # Section D: Benchmark Saturation, Noise Floor & MDE Analysis
    # ------------------------------------------------------------------
    saturation_cases = [
        saturation_headroom_report("HumanEval-164", 164, 0.927, 0.909, 0.030, paired_corr=0.50),
        saturation_headroom_report("MATH-500", 500, 0.942, 0.928, 0.025, paired_corr=0.50),
        saturation_headroom_report("MMLU-Classic-Subset-1000", 1000, 0.918, 0.905, 0.065, paired_corr=0.50),
        saturation_headroom_report("GPQA-Diamond-198", 198, 0.788, 0.758, 0.040, paired_corr=0.50),
        saturation_headroom_report("Saffron-Triage-Golden-2000", 2000, 0.924, 0.895, 0.010, paired_corr=0.50),
    ]

    # ------------------------------------------------------------------
    # Section E: Prompt, Few-Shot & Harness Template Sensitivity
    # ------------------------------------------------------------------
    prompt_matrix = {
        "ChatterMax-72B-Arena": {
            "zero_shot_cloze": 81.2,
            "five_shot_abcd": 88.6,
            "five_shot_1234": 83.4,
            "chat_wrapped_gen": 89.4,
            "cot_strict_extract": 79.8,
        },
        "Qwen3.5-397B-A17B": {
            "zero_shot_cloze": 86.1,
            "five_shot_abcd": 88.2,
            "five_shot_1234": 87.5,
            "chat_wrapped_gen": 87.9,
            "cot_strict_extract": 88.8,
        },
        "Mistral-Large-4": {
            "zero_shot_cloze": 83.9,
            "five_shot_abcd": 87.4,
            "five_shot_1234": 84.8,
            "chat_wrapped_gen": 86.5,
            "cot_strict_extract": 85.1,
        },
        "gpt-oss-120b": {
            "zero_shot_cloze": 85.0,
            "five_shot_abcd": 85.8,
            "five_shot_1234": 85.4,
            "chat_wrapped_gen": 83.6,
            "cot_strict_extract": 87.2,
        },
        "Gemma-4-31B": {
            "zero_shot_cloze": 81.8,
            "five_shot_abcd": 84.5,
            "five_shot_1234": 83.9,
            "chat_wrapped_gen": 80.7,
            "cot_strict_extract": 86.1,
        },
        "Qwen3.6-35B-A3B": {
            "zero_shot_cloze": 80.4,
            "five_shot_abcd": 83.8,
            "five_shot_1234": 82.9,
            "chat_wrapped_gen": 79.6,
            "cot_strict_extract": 85.4,
        },
    }
    prompt_summary = prompt_sensitivity_analysis(prompt_matrix)

    # ------------------------------------------------------------------
    # Section F: Public Leaderboard Rank vs Enterprise Task Utility
    # ------------------------------------------------------------------
    candidates = default_saffron_candidates()
    corr_invoice = compare_leaderboard_vs_task(
        candidates,
        task_name="saffron_invoice_extraction",
        public_metric="public_composite_score",
        task_metric="invoice_utility_score",
        monthly_volume=1_200_000,
        error_unit_cost_usd=0.37,
        units_per_call=1.0,
    )
    corr_invoice_arena = compare_leaderboard_vs_task(
        candidates,
        task_name="saffron_invoice_vs_raw_arena",
        public_metric="arena_elo_raw",
        task_metric="invoice_utility_score",
        monthly_volume=1_200_000,
        error_unit_cost_usd=0.37,
        units_per_call=1.0,
    )
    corr_triage = compare_leaderboard_vs_task(
        candidates,
        task_name="saffron_tax_notice_triage",
        public_metric="public_composite_score",
        task_metric="triage_multilingual_acc_pct",
        monthly_volume=400_000,
        error_unit_cost_usd=3.00,
        units_per_call=1.0,
    )
    corr_nilgiri = compare_leaderboard_vs_task(
        candidates,
        task_name="nilgiri_json_diff_compliance",
        public_metric="arena_elo_raw",
        task_metric="nilgiri_json_diff_pass_pct",
        monthly_volume=18_000,
        error_unit_cost_usd=1.20,
        units_per_call=1.0,
    )

    # ------------------------------------------------------------------
    # Section G: Structured Model-Card & Technical-Report Audit
    # ------------------------------------------------------------------
    card_audits = [audit_model_card(c) for c in default_model_card_samples()]

    summary: Dict[str, Any] = {
        "unit": 30,
        "chapter_title": "Benchmarks, leaderboards and what they cannot tell you",
        "consolidated_section": "22.2",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "data_provenance": "SYNTHETIC / SIMULATED (Tier T0 CPU)",
        "seed": LAB_SEED,
        "section_a_arena": {
            "true_elos": true_elos,
            "true_style_betas": true_style_betas,
            "raw_ratings": [asdict(r) for r in raw_ratings],
            "bootstrap_diagnostics": {
                **boot_diag,
                "overlapping_pairs": [list(p) for p in boot_diag["overlapping_pairs"]],
            },
            "style_controlled": {
                "raw_elo": style_fit.raw_elo,
                "controlled_elo": style_fit.controlled_elo,
                "elo_shift": style_fit.elo_shift,
                "style_betas": style_fit.style_betas,
                "style_se": style_fit.style_se,
                "raw_log_likelihood": style_fit.raw_log_likelihood,
                "controlled_log_likelihood": style_fit.controlled_log_likelihood,
                "ll_gain": style_fit.controlled_log_likelihood - style_fit.raw_log_likelihood,
                "iterations": style_fit.iterations,
            },
        },
        "section_b_goodhart": {
            "peak_utility_step": best_utility_pt.optimisation_step,
            "peak_utility_score": best_utility_pt.true_task_utility,
            "peak_utility_proxy": best_utility_pt.proxy_leaderboard_score,
            "final_step": final_pt.optimisation_step,
            "final_proxy_score": final_pt.proxy_leaderboard_score,
            "final_true_utility": final_pt.true_task_utility,
            "final_divergence_gap": final_pt.divergence_gap,
            "trajectory": [asdict(pt) for pt in goodhart_curve],
        },
        "section_c_contamination": {
            "ngram_audit": asdict(contam_report),
            "perplexity_min_k_probe": ppl_probe,
            "temporal_leakage": asdict(temporal_report),
        },
        "section_d_saturation": [asdict(s) for s in saturation_cases],
        "section_e_prompt_sensitivity": {
            "scores_by_model": prompt_matrix,
            "summary": asdict(prompt_summary),
        },
        "section_f_rank_correlation": {
            "candidates": [asdict(c) for c in candidates],
            "invoice_vs_public_composite": asdict(corr_invoice),
            "invoice_vs_raw_arena": asdict(corr_invoice_arena),
            "triage_vs_public_composite": asdict(corr_triage),
            "nilgiri_json_diff_vs_raw_arena": asdict(corr_nilgiri),
        },
        "section_g_model_card_audits": [asdict(a) for a in card_audits],
    }

    if output_path is None:
        code_root = Path(__file__).resolve().parents[2]
        output_path = code_root / "runs" / "ch30" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    out_env = os.environ.get("SHLH_CH30_SUMMARY")
    out_path = Path(out_env) if out_env else None
    summary = run_lab(out_path)

    a = summary["section_a_arena"]
    top_raw = a["raw_ratings"][0]
    shift_cm = a["style_controlled"]["elo_shift"]["ChatterMax-72B-Arena"]
    b = summary["section_b_goodhart"]
    c_ng = summary["section_c_contamination"]["ngram_audit"]
    c_tl = summary["section_c_contamination"]["temporal_leakage"]
    e = summary["section_e_prompt_sensitivity"]["summary"]
    f_inv = summary["section_f_rank_correlation"]["invoice_vs_public_composite"]
    f_tri = summary["section_f_rank_correlation"]["triage_vs_public_composite"]
    f_nil = summary["section_f_rank_correlation"]["nilgiri_json_diff_vs_raw_arena"]

    print("=== Unit 30 Tier T0 Lab: EXECUTED — PASS (Tier T0 CPU) ===")
    print(
        f"[A] Arena raw #1: {top_raw['model']} (Elo {top_raw['elo']:.1f}, 95% CI "
        f"[{top_raw['ci_low']:.1f}, {top_raw['ci_high']:.1f}]); "
        f"style-control shift={shift_cm:+.1f} Elo; "
        f"overlapping pairs={a['bootstrap_diagnostics']['overlapping_pairs_count']}/"
        f"{a['bootstrap_diagnostics']['total_pairs_count']}, "
        f"resolved tiers={a['bootstrap_diagnostics']['resolved_tiers']}"
    )
    print(
        f"[B] Goodhart peak utility={b['peak_utility_score']:.2f} at step {b['peak_utility_step']:.1f}; "
        f"at step {b['final_step']:.1f}: proxy={b['final_proxy_score']:.2f} vs "
        f"utility={b['final_true_utility']:.2f} (gap={b['final_divergence_gap']:.2f} pp)"
    )
    print(
        f"[C] Contamination 8-gram rate={c_ng['contamination_rate']*100:.1f}% "
        f"(raw={c_ng['raw_accuracy']*100:.2f}%, clean={c_ng['clean_accuracy']*100:.2f}%, "
        f"lift=+{c_ng['contamination_lift_pp']:.2f} pp); "
        f"Temporal drop={c_tl['leakage_drop_pp']:.2f} pp (z={c_tl['z_stat']:.2f}, p={c_tl['p_value_two_sided']:.4g})"
    )
    print(
        f"[E] Prompt sensitivity: max swing={e['max_swing_pp']:.1f} pp, "
        f"mean swing={e['mean_swing_pp']:.2f} pp, total rank flips={e['total_rank_flips']}"
    )
    print(
        f"[F] Saffron Invoice vs Composite: rho={f_inv['spearman_rho']:+.3f}, "
        f"tau_b={f_inv['kendall_tau_b']:+.3f}, top-1 regret={f_inv['top1_regret_pp']:.2f} pp "
        f"(USD {f_inv['monthly_error_cost_regret_usd']:,.0f}/mo)"
    )
    print(
        f"[F] Saffron Triage vs Composite:  rho={f_tri['spearman_rho']:+.3f}, "
        f"tau_b={f_tri['kendall_tau_b']:+.3f}, top-1 regret={f_tri['top1_regret_pp']:.2f} pp "
        f"(USD {f_tri['monthly_error_cost_regret_usd']:,.0f}/mo)"
    )
    print(
        f"[F] Nilgiri JSON-Diff vs Arena:   rho={f_nil['spearman_rho']:+.3f}, "
        f"tau_b={f_nil['kendall_tau_b']:+.3f}, top-1 regret={f_nil['top1_regret_pp']:.2f} pp"
    )
    for card in summary["section_g_model_card_audits"]:
        print(
            f"[G] Audit {card['model_name']}: score={card['score_0_to_100']:.0f}/100 | "
            f"Saffron={card['verdict_saffron']} | Aldermoor={card['verdict_aldermoor']}"
        )


if __name__ == "__main__":
    main()
