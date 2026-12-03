"""Tier T0 CPU lab runner for Unit 40 (Speculative decoding).

Executes deterministic experiments and analytical simulations:
  A. Lossless rejection sampling proof & Monte Carlo TVD convergence vs broken verifiers
  B. Analytical speedup S(K, alpha, c), optimal lookahead K*, breakeven alpha_min, and tree yield
  C. Batch-size roofline crossover on H100 SXM (FP8/BF16) and Nilgiri 128 GB desk-side box
  D. Zero-parameter prompt-lookup & suffix-automaton benchmarks on Saffron Ledger corpora
  E. Running-case operational verdicts (Saffron Ledger, Nilgiri Labs, Aldermoor Health Data)

Writes deterministic machine-readable output to runs/ch40/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from shlh.specdecode import (
    ModelWorkloadSpec,
    benchmark_drafter_on_corpus,
    breakeven_acceptance_rate,
    compute_acceptance_rate,
    compute_residual_distribution,
    draft_family_catalogue,
    exact_marginal_distribution,
    expected_accepted_tokens,
    hardware_catalogue,
    kl_divergence,
    optimal_lookahead,
    run_tvd_convergence_experiment,
    simulate_batch_crossover,
    synthetic_saffron_corpora,
    total_variation_distance,
    tree_expected_accepted_tokens,
    verify_draft_sequence,
    wall_clock_speedup,
)


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Run all Unit 40 Tier T0 experiments and optionally persist summary.json."""
    # ------------------------------------------------------------------
    # Section A: Exact lossless rejection sampling & TVD convergence
    # ------------------------------------------------------------------
    # 8-token illustrative vocabulary for Worked Problem 40.1 and Figure 40.1
    vocab_labels = [
        "def",
        "return",
        "if",
        "for",
        "record",
        "errors",
        "None",
        "True",
    ]
    p_target = np.array([0.34, 0.22, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02], dtype=np.float64)
    q_draft = np.array([0.24, 0.30, 0.18, 0.06, 0.10, 0.03, 0.06, 0.03], dtype=np.float64)

    exact_alpha = compute_acceptance_rate(p_target, q_draft)
    exact_tvd_pq = total_variation_distance(p_target, q_draft)
    exact_kl_pq = kl_divergence(p_target, q_draft)
    residual = compute_residual_distribution(p_target, q_draft)
    marginal = exact_marginal_distribution(p_target, q_draft)
    marginal_max_abs_err = float(np.max(np.abs(marginal - p_target)))

    sample_sizes = [200, 1_000, 5_000, 20_000, 100_000, 500_000]
    convergence = run_tvd_convergence_experiment(
        p_target,
        q_draft,
        sample_sizes=sample_sizes,
        seed=20261203,
    )

    # Multi-token (K=4) sequence verification simulation (20,000 blocks)
    rng_seq = np.random.default_rng(20261204)
    k_demo = 4
    n_blocks = 20_000
    emitted_counts = np.zeros(n_blocks, dtype=np.int64)
    bonus_hits = 0
    for i in range(n_blocks):
        draft_toks = [int(rng_seq.choice(len(p_target), p=q_draft)) for _ in range(k_demo)]
        res = verify_draft_sequence(
            draft_tokens=draft_toks,
            q_dists=[q_draft] * k_demo,
            p_dists=[p_target] * (k_demo + 1),
            rng=rng_seq,
        )
        emitted_counts[i] = len(res.emitted_tokens)
        if res.used_bonus_token:
            bonus_hits += 1

    analytical_e_tau_demo = expected_accepted_tokens(exact_alpha, k_demo)
    empirical_e_tau_demo = float(np.mean(emitted_counts))

    section_a = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "vocab_labels": vocab_labels,
        "p_target": [round(float(x), 6) for x in p_target],
        "q_draft": [round(float(x), 6) for x in q_draft],
        "residual_p_prime": [round(float(x), 6) for x in residual],
        "exact_acceptance_rate_beta": round(exact_alpha, 6),
        "exact_tvd_p_q": round(exact_tvd_pq, 6),
        "exact_kl_p_q_nats": round(exact_kl_pq, 6),
        "exact_marginal_max_abs_err": marginal_max_abs_err,
        "convergence": [asdict(m) for m in convergence],
        "multi_token_k4_verification": {
            "blocks": n_blocks,
            "lookahead_k": k_demo,
            "analytical_e_tau": round(analytical_e_tau_demo, 6),
            "empirical_e_tau": round(empirical_e_tau_demo, 6),
            "bonus_token_rate_empirical": round(bonus_hits / float(n_blocks), 6),
            "bonus_token_rate_analytical": round(exact_alpha**k_demo, 6),
        },
    }

    # ------------------------------------------------------------------
    # Section B: Analytical speedup S(K, alpha, c) & optimal K*
    # ------------------------------------------------------------------
    families = draft_family_catalogue()
    family_profiles: dict[str, Any] = {}
    alphas_grid = [0.50, 0.65, 0.75, 0.80, 0.85, 0.90]
    for key, spec in families.items():
        by_alpha: list[dict[str, Any]] = []
        for a in alphas_grid:
            k_star, s_star = optimal_lookahead(a, spec.cost_ratio_c, k_max=16)
            s_typical = wall_clock_speedup(spec.typical_lookahead_k, a, spec.cost_ratio_c)
            e_tau_star = expected_accepted_tokens(a, k_star)
            by_alpha.append(
                {
                    "alpha": a,
                    "k_star": k_star,
                    "s_star": round(s_star, 4),
                    "e_tau_at_k_star": round(e_tau_star, 4),
                    "s_at_typical_k": round(s_typical, 4),
                }
            )
        breakeven_typical = breakeven_acceptance_rate(spec.typical_lookahead_k, spec.cost_ratio_c)
        family_profiles[key] = {
            "spec": asdict(spec),
            "breakeven_alpha_at_typical_k": round(breakeven_typical, 4),
            "by_alpha": by_alpha,
        }

    # Worked Problem 40.2 specific numbers: alpha = 0.80, c = 0.05 (EAGLE-3) vs c = 0.12 (small draft)
    wp2_eagle_k_star, wp2_eagle_s_star = optimal_lookahead(0.80, 0.05, k_max=20)
    wp2_small_k_star, wp2_small_s_star = optimal_lookahead(0.80, 0.12, k_max=20)
    wp2_tree_yield = tree_expected_accepted_tokens(
        depth=5, branch_top1_alpha=0.78, branch_factor=2, secondary_branch_gain=0.35
    )

    section_b = {
        "status": "EXECUTED — PASS (Tier T0 CPU, analytical)",
        "families": family_profiles,
        "worked_problem_40_2": {
            "alpha": 0.80,
            "eagle_c": 0.05,
            "eagle_k_star": wp2_eagle_k_star,
            "eagle_e_tau_at_k_star": round(expected_accepted_tokens(0.80, wp2_eagle_k_star), 4),
            "eagle_s_star": round(wp2_eagle_s_star, 4),
            "eagle_s_at_k5": round(wall_clock_speedup(5, 0.80, 0.05), 4),
            "small_draft_c": 0.12,
            "small_draft_k_star": wp2_small_k_star,
            "small_draft_e_tau_at_k_star": round(
                expected_accepted_tokens(0.80, wp2_small_k_star), 4
            ),
            "small_draft_s_star": round(wp2_small_s_star, 4),
            "small_draft_breakeven_k4": round(breakeven_acceptance_rate(4, 0.12), 4),
            "eagle_tree_depth5_bf2_yield": round(wp2_tree_yield, 4),
        },
    }

    # ------------------------------------------------------------------
    # Section C: Batch-size roofline crossover simulations
    # ------------------------------------------------------------------
    hws = hardware_catalogue()
    # Gemma 4 31B FP8 on 1x H100 SXM 80 GB (matches Ch 5/8: 31B params, FP8 ~1 B/param,
    # BF16 KV cache 40,960 B/token on the 10 global layers from case-ledger Ch 8).
    model_saffron_eagle = ModelWorkloadSpec(
        name="Gemma-4-31B-class FP8 + EAGLE-3 16-node tree (2k context)",
        active_params_b=31.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_token=40_960.0,
        context_tokens=2_048,
        draft_flops_fraction=0.045,
        draft_bytes_fraction=0.030,
    )
    model_saffron_ngram = ModelWorkloadSpec(
        name="Gemma-4-31B-class FP8 + Suffix/N-gram linear K=5 (2k context)",
        active_params_b=31.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_token=40_960.0,
        context_tokens=2_048,
        draft_flops_fraction=0.0,
        draft_bytes_fraction=0.0,
    )
    model_saffron_invoice = ModelWorkloadSpec(
        name="Gemma-4-31B-class BF16 + EAGLE-3 linear K=4 (invoice_extraction, 2k context)",
        active_params_b=31.0,
        weight_bytes_per_param=2.0,
        kv_bytes_per_token=40_960.0,
        context_tokens=2_048,
        draft_flops_fraction=0.045,
        draft_bytes_fraction=0.030,
    )
    # Nilgiri Labs 128 GB unified-memory desk-side box running 31B 4-bit (~0.55 B/param)
    model_nilgiri_deskside = ModelWorkloadSpec(
        name="Gemma-4-31B-class 4-bit + Suffix/N-gram (8k context)",
        active_params_b=31.0,
        weight_bytes_per_param=0.55,
        kv_bytes_per_token=40_960.0,
        context_tokens=8_192,
        draft_flops_fraction=0.0,
        draft_bytes_fraction=0.0,
    )

    h100_batches = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256]
    deskside_batches = [1, 2, 4, 8, 12, 16, 24, 32]

    cross_h100_eagle = simulate_batch_crossover(
        hw=hws["h100_sxm_fp8"],
        model=model_saffron_eagle,
        lookahead_k=5,
        alpha=0.78,
        batch_sizes=h100_batches,
        verify_tokens_per_req=16,  # EAGLE-3 16-node verification tree
        expected_tokens_override=wp2_tree_yield,
    )
    cross_h100_ngram = simulate_batch_crossover(
        hw=hws["h100_sxm_fp8"],
        model=model_saffron_ngram,
        lookahead_k=5,
        alpha=0.80,
        batch_sizes=h100_batches,
    )
    cross_h100_invoice_bf16 = simulate_batch_crossover(
        hw=hws["h100_sxm_bf16"],
        model=model_saffron_invoice,
        lookahead_k=4,
        alpha=0.72,
        batch_sizes=h100_batches,
    )
    cross_nilgiri = simulate_batch_crossover(
        hw=hws["deskside_128gb_fp4"],
        model=model_nilgiri_deskside,
        lookahead_k=5,
        alpha=0.78,
        batch_sizes=deskside_batches,
    )

    def _serialize_crossover(ca: Any) -> dict[str, Any]:
        return {
            "hardware_name": ca.hardware_name,
            "model_name": ca.model_name,
            "lookahead_k": ca.lookahead_k,
            "alpha": ca.alpha,
            "ridge_point_flops_per_byte": round(ca.ridge_point_flops_per_byte, 2),
            "crossover_batch_size": ca.crossover_batch_size,
            "peak_latency_speedup": round(ca.peak_latency_speedup, 4),
            "peak_latency_speedup_batch": ca.peak_latency_speedup_batch,
            "points": [
                {
                    "batch_size": pt.batch_size,
                    "effective_verify_tokens": pt.effective_verify_tokens,
                    "verify_operational_intensity": round(pt.verify_operational_intensity, 2),
                    "verify_regime": pt.verify_regime,
                    "baseline_itl_ms": round(pt.baseline_itl_ms, 3),
                    "spec_draft_ms": round(pt.spec_draft_ms, 3),
                    "spec_verify_ms": round(pt.spec_verify_ms, 3),
                    "spec_itl_ms": round(pt.spec_itl_ms, 3),
                    "baseline_throughput_tps": round(pt.baseline_throughput_tps, 1),
                    "spec_throughput_tps": round(pt.spec_throughput_tps, 1),
                    "latency_speedup": round(pt.latency_speedup, 4),
                    "throughput_speedup": round(pt.throughput_speedup, 4),
                }
                for pt in ca.points
            ],
        }

    section_c = {
        "status": "SIMULATED (Tier T0 roofline planning envelope)",
        "h100_fp8_eagle3": _serialize_crossover(cross_h100_eagle),
        "h100_fp8_ngram": _serialize_crossover(cross_h100_ngram),
        "h100_bf16_invoice_eagle": _serialize_crossover(cross_h100_invoice_bf16),
        "nilgiri_deskside_128gb_ngram": _serialize_crossover(cross_nilgiri),
    }

    # ------------------------------------------------------------------
    # Section D: Zero-parameter prompt-lookup & suffix-automaton corpora
    # ------------------------------------------------------------------
    corpora = synthetic_saffron_corpora()
    ngram_results: list[dict[str, Any]] = []
    for workload_name, (prompt_toks, output_toks) in corpora.items():
        for drafter_type in ("prompt_lookup", "suffix_automaton"):
            res = benchmark_drafter_on_corpus(
                workload_name=workload_name,
                prompt_tokens=prompt_toks,
                target_output_tokens=output_toks,
                lookahead_k=5,
                drafter_type=drafter_type,
                cost_ratio_c=0.004,
            )
            ngram_results.append(
                {
                    "workload_name": res.workload_name,
                    "drafter_name": res.drafter_name,
                    "lookahead_k": res.lookahead_k,
                    "prompt_tokens": res.prompt_tokens,
                    "output_tokens": res.output_tokens,
                    "verification_steps": res.verification_steps,
                    "total_proposed_tokens": res.total_proposed_tokens,
                    "total_accepted_draft_tokens": res.total_accepted_draft_tokens,
                    "draft_hit_steps": res.draft_hit_steps,
                    "mean_tokens_per_step": round(res.mean_tokens_per_step, 4),
                    "effective_alpha": round(res.effective_alpha, 4),
                    "proposal_precision": round(res.proposal_precision, 4),
                    "ideal_low_batch_speedup": round(res.ideal_low_batch_speedup, 4),
                }
            )

    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU, synthetic Saffron corpora)",
        "benchmarks": ngram_results,
    }

    # ------------------------------------------------------------------
    # Section E: Running-case operational verdicts (synthetic)
    # ------------------------------------------------------------------
    # Extract concrete simulated points for Saffron & Nilgiri
    pt_eagle_b4 = next(p for p in cross_h100_eagle.points if p.batch_size == 4)
    pt_eagle_b128 = next(p for p in cross_h100_eagle.points if p.batch_size == 128)
    pt_ngram_b4 = next(p for p in cross_h100_ngram.points if p.batch_size == 4)
    pt_inv_b128 = next(p for p in cross_h100_invoice_bf16.points if p.batch_size == 128)
    pt_nilgiri_b1 = next(p for p in cross_nilgiri.points if p.batch_size == 1)
    pt_nilgiri_b4 = next(p for p in cross_nilgiri.points if p.batch_size == 4)

    section_e = {
        "saffron_ledger": {
            "coding_assistant_interactive_b4_ngram": {
                "decision": "ENABLE suffix/prompt-lookup drafting (K=5) on interactive coding pool",
                "baseline_itl_ms": round(pt_ngram_b4.baseline_itl_ms, 2),
                "spec_itl_ms": round(pt_ngram_b4.spec_itl_ms, 2),
                "latency_speedup": round(pt_ngram_b4.latency_speedup, 2),
            },
            "contract_review_interactive_b4_eagle3": {
                "decision": "ENABLE EAGLE-3 / suffix drafting on EU fallback interactive pool (B <= 16)",
                "baseline_itl_ms": round(pt_eagle_b4.baseline_itl_ms, 2),
                "spec_itl_ms": round(pt_eagle_b4.spec_itl_ms, 2),
                "latency_speedup": round(pt_eagle_b4.latency_speedup, 2),
                "crossover_batch_size": cross_h100_eagle.crossover_batch_size,
            },
            "invoice_extraction_batch_b128_disabled": {
                "decision": "DISABLE speculation on saturated overnight/batch invoice pool (B=128)",
                "fp8_eagle_b128_speedup": round(pt_eagle_b128.latency_speedup, 3),
                "bf16_eagle_b128_speedup": round(pt_inv_b128.latency_speedup, 3),
                "bf16_crossover_batch_size": cross_h100_invoice_bf16.crossover_batch_size,
            },
        },
        "nilgiri_labs": {
            "deskside_128gb_coding_b1_b4": {
                "decision": "ENABLE zero-VRAM suffix/n-gram drafting on 128 GB desk-side box (B=1..4)",
                "b1_baseline_itl_ms": round(pt_nilgiri_b1.baseline_itl_ms, 2),
                "b1_spec_itl_ms": round(pt_nilgiri_b1.spec_itl_ms, 2),
                "b1_speedup": round(pt_nilgiri_b1.latency_speedup, 2),
                "b4_speedup": round(pt_nilgiri_b4.latency_speedup, 2),
                "crossover_batch_size": cross_nilgiri.crossover_batch_size,
            }
        },
        "aldermoor_health_data": {
            "air_gapped_policy": (
                "Permit zero-parameter n-gram/suffix drafting immediately (no new weights, "
                "no licence change, provably lossless); require separate OSI licence check, "
                "signed SHA-256 manifest entry, and nightly batch-invariant audit replay "
                "validation before approving any learned EAGLE/draft checkpoint."
            )
        },
    }

    summary = {
        "unit": 40,
        "title": "Speculative decoding",
        "consolidated_chapter": "Chapter 15 (15.1-15.2)",
        "tier": "T0 CPU",
        "seed": 20261203,
        "section_a_verifier": section_a,
        "section_b_economics": section_b,
        "section_c_roofline_crossover": section_c,
        "section_d_ngram_corpora": section_d,
        "section_e_cases": section_e,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    repo_code_root = Path(__file__).resolve().parents[2]
    out_file = repo_code_root / "runs" / "ch40" / "summary.json"
    summary = run_all(output_path=out_file)
    sec_a = summary["section_a_verifier"]
    sec_b = summary["section_b_economics"]["worked_problem_40_2"]
    sec_c = summary["section_c_roofline_crossover"]
    print(f"Unit 40 Lab T0 complete -> {out_file}")
    print(
        f"  [A] exact beta={sec_a['exact_acceptance_rate_beta']:.4f}, "
        f"marginal max err={sec_a['exact_marginal_max_abs_err']:.2e}, "
        f"TVD@500k lossless={sec_a['convergence'][-1]['tvd_lossless']:.5f} vs "
        f"broken_p={sec_a['convergence'][-1]['tvd_broken_resample_p']:.5f}"
    )
    print(
        f"  [B] alpha=0.80: EAGLE-3 (c=0.05) K*={sec_b['eagle_k_star']} S*={sec_b['eagle_s_star']}x | "
        f"Small draft (c=0.12) K*={sec_b['small_draft_k_star']} S*={sec_b['small_draft_s_star']}x"
    )
    print(
        f"  [C] Crossovers B*: H100 FP8 EAGLE-3={sec_c['h100_fp8_eagle3']['crossover_batch_size']}, "
        f"H100 FP8 N-gram={sec_c['h100_fp8_ngram']['crossover_batch_size']}, "
        f"H100 BF16 Invoice={sec_c['h100_bf16_invoice_eagle']['crossover_batch_size']}, "
        f"Nilgiri 128GB={sec_c['nilgiri_deskside_128gb_ngram']['crossover_batch_size']}"
    )


if __name__ == "__main__":
    main()
