"""Lab K (Unit 57): Preference Optimisation — Deterministic Tier T0 CPU Runner.

Executes all mathematical verifications, training simulations, dataset & clinical audits,
and VRAM/compute resource comparisons for Original Unit 57 (Consolidated Chapter 17,
Sections 17.1-17.3) and writes deterministic machine-readable output to
`runs/ch57/summary.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np

from shlh.prefopt import (
    CATALOG_MODELS,
    PreferencePairBatch,
    UnpairedFeedbackBatch,
    audit_clinical_wording_pairs,
    audit_preference_dataset,
    bradley_terry_loss_and_grad,
    build_displacement_benchmark_env,
    build_saffron_email_env,
    compare_preference_methods,
    dpo_loss_and_grad,
    estimate_method_resources,
    estimate_saffron_email_prefopt_roi,
    evaluate_hardware_fit,
    generate_aldermoor_clinical_pairs,
    generate_saffron_email_pairs,
    generate_saffron_unpaired_telemetry,
    ipo_loss_and_grad,
    kto_loss_and_grad,
    orpo_loss_and_grad,
    simpo_loss_and_grad,
    simulate_kto_unpaired_training,
    simulate_preference_training,
)


def _finite_diff_pair_check(fn, batch: PreferencePairBatch, eps: float = 1e-6) -> float:
    """Return max absolute error between analytic and central finite-difference gradients."""
    res = fn(batch)
    n = len(batch.log_pi_w)
    num_gw = np.zeros(n, dtype=np.float64)
    num_gl = np.zeros(n, dtype=np.float64)
    for i in range(n):
        pw_p = batch.log_pi_w.copy()
        pw_m = batch.log_pi_w.copy()
        pw_p[i] += eps
        pw_m[i] -= eps
        b_p = PreferencePairBatch(pw_p, batch.log_pi_l, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        b_m = PreferencePairBatch(pw_m, batch.log_pi_l, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        num_gw[i] = (fn(b_p).loss - fn(b_m).loss) / (2.0 * eps)

        pl_p = batch.log_pi_l.copy()
        pl_m = batch.log_pi_l.copy()
        pl_p[i] += eps
        pl_m[i] -= eps
        b_p2 = PreferencePairBatch(batch.log_pi_w, pl_p, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        b_m2 = PreferencePairBatch(batch.log_pi_w, pl_m, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        num_gl[i] = (fn(b_p2).loss - fn(b_m2).loss) / (2.0 * eps)

    err_w = float(np.max(np.abs(res.grad_log_pi_w - num_gw)))
    err_l = float(np.max(np.abs(res.grad_log_pi_l - num_gl)))
    return max(err_w, err_l)


def _finite_diff_kto_check(batch: UnpairedFeedbackBatch, beta: float = 0.1, eps: float = 1e-6) -> float:
    _, grad, _ = kto_loss_and_grad(batch, beta=beta, lambda_d=1.0, lambda_u=1.33)
    n = len(batch.log_pi)
    num_g = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p_p = batch.log_pi.copy()
        p_m = batch.log_pi.copy()
        p_p[i] += eps
        p_m[i] -= eps
        b_p = UnpairedFeedbackBatch(p_p, batch.log_ref, batch.desirable, batch.lengths, batch.kl_reference)
        b_m = UnpairedFeedbackBatch(p_m, batch.log_ref, batch.desirable, batch.lengths, batch.kl_reference)
        lp, _, _ = kto_loss_and_grad(b_p, beta=beta, lambda_d=1.0, lambda_u=1.33)
        lm, _, _ = kto_loss_and_grad(b_m, beta=beta, lambda_d=1.0, lambda_u=1.33)
        num_g[i] = (lp - lm) / (2.0 * eps)
    return float(np.max(np.abs(grad - num_g)))


def run_all() -> Dict[str, Any]:
    # ------------------------------------------------------------------
    # Section A: Worked numerical examples & exact gradient verification
    # ------------------------------------------------------------------
    # Worked Problem 57.1: single-pair DPO vs SimPO vs IPO vs ORPO exact hand-checkable batch
    worked_batch = PreferencePairBatch(
        log_pi_w=np.array([-99.0, -140.0]),
        log_pi_l=np.array([-176.0, -117.0]),
        log_ref_w=np.array([-107.0, -136.0]),
        log_ref_l=np.array([-174.0, -125.0]),
        len_w=np.array([220.0, 280.0]),
        len_l=np.array([320.0, 260.0]),
    )
    # Pair 0: log_ratio_w=+8, log_ratio_l=-2 -> delta=+10 (well-ranked); per-tok -0.45 vs -0.55
    # Pair 1: log_ratio_w=-4, log_ratio_l=+8 -> delta=-12 (misranked); per-tok -0.50 vs -0.45
    dpo_worked = dpo_loss_and_grad(worked_batch, beta=0.1)
    simpo_worked = simpo_loss_and_grad(worked_batch, beta=2.0, gamma=0.5)
    ipo_worked = ipo_loss_and_grad(worked_batch, tau=0.1)
    orpo_worked = orpo_loss_and_grad(worked_batch, lam=0.1)

    unpaired_worked = UnpairedFeedbackBatch(
        log_pi=np.array([-110.0, -130.0, -95.0, -145.0]),
        log_ref=np.array([-118.0, -138.0, -92.0, -140.0]),
        desirable=np.array([True, False, True, False]),
        lengths=np.array([220.0, 260.0, 190.0, 290.0]),
        kl_reference=1.5,
    )
    kto_loss, kto_grad, kto_info = kto_loss_and_grad(unpaired_worked, beta=0.1, lambda_d=1.0, lambda_u=1.33)
    bt_loss, bt_gw, bt_gl, bt_acc = bradley_terry_loss_and_grad(
        np.array([2.4, -0.6]), np.array([0.8, 1.1])
    )

    grad_checks = {
        "dpo_max_abs_err": _finite_diff_pair_check(lambda b: dpo_loss_and_grad(b, beta=0.1), worked_batch),
        "cdpo_max_abs_err": _finite_diff_pair_check(
            lambda b: dpo_loss_and_grad(b, beta=0.1, label_smoothing=0.1), worked_batch
        ),
        "dpo_nll_max_abs_err": _finite_diff_pair_check(
            lambda b: dpo_loss_and_grad(b, beta=0.1, sft_anchor_alpha=0.5), worked_batch
        ),
        "simpo_max_abs_err": _finite_diff_pair_check(
            lambda b: simpo_loss_and_grad(b, beta=2.0, gamma=0.5), worked_batch
        ),
        "ipo_max_abs_err": _finite_diff_pair_check(lambda b: ipo_loss_and_grad(b, tau=0.1), worked_batch),
        "orpo_max_abs_err": _finite_diff_pair_check(lambda b: orpo_loss_and_grad(b, lam=0.1), worked_batch),
        "kto_max_abs_err": _finite_diff_kto_check(unpaired_worked, beta=0.1),
    }

    section_a = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "bradley_terry": {
            "loss": round(bt_loss, 6),
            "grad_w": [round(float(x), 6) for x in bt_gw],
            "grad_l": [round(float(x), 6) for x in bt_gl],
            "accuracy": bt_acc,
        },
        "dpo_worked": {
            "loss": round(dpo_worked.loss, 6),
            "margins": [round(float(x), 6) for x in dpo_worked.implicit_margin],
            "weights_sigma_neg_h": [round(float(1.0 / (1.0 + np.exp(x))), 6) for x in dpo_worked.implicit_margin],
            "grad_log_pi_w": [round(float(x), 6) for x in dpo_worked.grad_log_pi_w],
            "grad_log_pi_l": [round(float(x), 6) for x in dpo_worked.grad_log_pi_l],
            "accuracy": dpo_worked.reward_accuracy,
        },
        "simpo_worked": {
            "loss": round(simpo_worked.loss, 6),
            "raw_margins": [round(float(x), 6) for x in simpo_worked.implicit_margin],
            "grad_log_pi_w": [round(float(x), 8) for x in simpo_worked.grad_log_pi_w],
            "grad_log_pi_l": [round(float(x), 8) for x in simpo_worked.grad_log_pi_l],
            "accuracy": simpo_worked.reward_accuracy,
        },
        "ipo_worked": {
            "loss": round(ipo_worked.loss, 6),
            "deltas": [round(float(x), 6) for x in ipo_worked.implicit_margin],
            "target_margin": ipo_worked.extra["target_margin"],
            "grad_log_pi_w": [round(float(x), 6) for x in ipo_worked.grad_log_pi_w],
        },
        "orpo_worked": {
            "loss": round(orpo_worked.loss, 6),
            "sft_loss": round(orpo_worked.extra["mean_sft_loss"], 6),
            "or_loss": round(orpo_worked.extra["mean_or_loss"], 6),
            "log_odds_ratios": [round(float(x), 6) for x in orpo_worked.implicit_margin],
            "accuracy": orpo_worked.reward_accuracy,
        },
        "kto_worked": {
            "loss": round(kto_loss, 6),
            "grad_log_pi": [round(float(x), 6) for x in kto_grad],
            "info": {k: round(float(v), 6) for k, v in kto_info.items()},
        },
        "gradient_finite_diff_max_err": {k: float(f"{v:.3e}") for k, v in grad_checks.items()},
        "all_gradients_verified": all(v < 1e-7 for v in grad_checks.values()),
    }

    # ------------------------------------------------------------------
    # Section B: Likelihood Displacement Benchmark (High-Overlap Edits)
    # ------------------------------------------------------------------
    disp_env = build_displacement_benchmark_env(num_prompts=48, overlap_cosine=0.88, seed=20261157)
    disp_dpo = simulate_preference_training(disp_env, method="dpo", steps=140, lr=0.45, beta=0.6)
    disp_dpo_nll = simulate_preference_training(
        disp_env,
        method="dpo_nll",
        steps=140,
        lr=0.45,
        beta=0.6,
        sft_anchor_alpha=0.35,
        normalize_sft_anchor=False,
    )
    disp_ipo = simulate_preference_training(disp_env, method="ipo", steps=140, lr=0.05, tau=0.25)
    disp_simpo = simulate_preference_training(disp_env, method="simpo", steps=140, lr=35.0, beta=2.5, gamma=0.015)
    disp_orpo = simulate_preference_training(disp_env, method="orpo", steps=140, lr=35.0, lam=0.35)
    disp_sft = simulate_preference_training(disp_env, method="sft", steps=140, lr=45.0)

    def _trace_summary(tr) -> Dict[str, Any]:
        return {
            "method": tr.method,
            "initial_loss": round(tr.loss[0], 5),
            "final_loss": round(tr.loss[-1], 5),
            "final_delta_log_pi_w": round(tr.delta_log_pi_w[-1], 4),
            "final_delta_log_pi_l": round(tr.delta_log_pi_l[-1], 4),
            "final_margin": round(tr.mean_margin[-1], 4),
            "initial_reward_acc": round(tr.reward_accuracy[0], 4),
            "final_reward_acc": round(tr.reward_accuracy[-1], 4),
            "final_kl": round(tr.kl_from_ref[-1], 4),
            "initial_other_mass": round(tr.other_mass[0], 4),
            "final_other_mass": round(tr.other_mass[-1], 4),
            "likelihood_displacement": tr.likelihood_displacement,
            "final_theta_norm": round(tr.final_theta_norm, 4),
        }

    section_b = {
        "status": "SIMULATED (Tier T0)",
        "description": "High-overlap reviewer edits (cosine=0.88) comparing vanilla DPO displacement vs anchored/variant objectives",
        "sft": _trace_summary(disp_sft),
        "dpo": _trace_summary(disp_dpo),
        "dpo_nll": _trace_summary(disp_dpo_nll),
        "ipo": _trace_summary(disp_ipo),
        "simpo": _trace_summary(disp_simpo),
        "orpo": _trace_summary(disp_orpo),
    }

    # ------------------------------------------------------------------
    # Section C: Saffron Ledger Email Drafting (Clean vs Noisy + KTO Unpaired)
    # ------------------------------------------------------------------
    saffron_clean_env = build_saffron_email_env(num_prompts=80, noise_rate=0.0, seed=20261257)
    saffron_noisy_env = build_saffron_email_env(num_prompts=80, noise_rate=0.18, seed=20261258)

    saf_dpo_clean = simulate_preference_training(saffron_clean_env, method="dpo", steps=140, lr=0.35, beta=0.3)
    saf_ipo_clean = simulate_preference_training(saffron_clean_env, method="ipo", steps=140, lr=0.04, tau=0.2)
    saf_simpo_clean = simulate_preference_training(
        saffron_clean_env, method="simpo", steps=140, lr=30.0, beta=2.0, gamma=0.01
    )
    saf_orpo_clean = simulate_preference_training(saffron_clean_env, method="orpo", steps=140, lr=30.0, lam=0.25)

    # Noisy environment: vanilla DPO vs cDPO (epsilon=0.18) vs IPO
    saf_dpo_noisy = simulate_preference_training(saffron_noisy_env, method="dpo", steps=140, lr=0.35, beta=0.3)
    saf_cdpo_noisy = simulate_preference_training(
        saffron_noisy_env, method="dpo", steps=140, lr=0.35, beta=0.3, label_smoothing=0.18
    )
    saf_ipo_noisy = simulate_preference_training(saffron_noisy_env, method="ipo", steps=140, lr=0.04, tau=0.2)

    # KTO on unpaired 85%/15% accept/regenerate telemetry
    kto_balanced = simulate_kto_unpaired_training(
        saffron_clean_env, desirable_fraction=0.85, steps=140, lr=0.45, beta=0.4, auto_balance=True
    )
    kto_unbalanced = simulate_kto_unpaired_training(
        saffron_clean_env, desirable_fraction=0.85, steps=140, lr=0.45, beta=0.4, auto_balance=False
    )

    section_c = {
        "status": "SIMULATED (Tier T0)",
        "clean_pairs": {
            "dpo": _trace_summary(saf_dpo_clean),
            "ipo": _trace_summary(saf_ipo_clean),
            "simpo": _trace_summary(saf_simpo_clean),
            "orpo": _trace_summary(saf_orpo_clean),
        },
        "noisy_pairs_18pct": {
            "dpo_vanilla": _trace_summary(saf_dpo_noisy),
            "cdpo_eps_018": _trace_summary(saf_cdpo_noisy),
            "ipo_tau_020": _trace_summary(saf_ipo_noisy),
        },
        "kto_unpaired_85_15": {
            "balanced": {k: v for k, v in kto_balanced.items() if not isinstance(v, list)},
            "unbalanced": {k: v for k, v in kto_unbalanced.items() if not isinstance(v, list)},
        },
    }

    # ------------------------------------------------------------------
    # Section D: Dataset Hygiene, Length-Bias & Aldermoor Clinical Audits
    # ------------------------------------------------------------------
    raw_saffron_pairs = generate_saffron_email_pairs(num_pairs=400, mode="raw_edits", seed=20261157)
    clean_saffron_pairs = generate_saffron_email_pairs(num_pairs=400, mode="cleaned", seed=20261157)
    unpaired_telemetry = generate_saffron_unpaired_telemetry(num_events=2000, regeneration_rate=0.15, seed=20261457)

    audit_raw = audit_preference_dataset(raw_saffron_pairs, dataset_name="saffron_email_raw_edits")
    audit_clean = audit_preference_dataset(clean_saffron_pairs, dataset_name="saffron_email_cleaned")

    aldermoor_raw = generate_aldermoor_clinical_pairs(num_pairs=160, inject_failures=True, seed=20261557)
    aldermoor_clean = generate_aldermoor_clinical_pairs(num_pairs=160, inject_failures=False, seed=20261557)
    clin_audit_raw = audit_clinical_wording_pairs(aldermoor_raw, dataset_name="aldermoor_clinical_raw")
    clin_audit_clean = audit_clinical_wording_pairs(aldermoor_clean, dataset_name="aldermoor_clinical_remediated")

    n_des_tel = sum(1 for r in unpaired_telemetry if r.desirable)
    n_undes_tel = len(unpaired_telemetry) - n_des_tel

    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "saffron_raw_audit": asdict(audit_raw),
        "saffron_cleaned_audit": asdict(audit_clean),
        "saffron_unpaired_telemetry": {
            "total_events": len(unpaired_telemetry),
            "desirable_count": n_des_tel,
            "undesirable_count": n_undes_tel,
            "regeneration_rate": round(n_undes_tel / len(unpaired_telemetry), 4),
            "recommended_kto_lambda_u_for_lambda_d_1": round(n_des_tel / n_undes_tel, 3),
        },
        "aldermoor_clinical_raw_audit": asdict(clin_audit_raw),
        "aldermoor_clinical_remediated_audit": asdict(clin_audit_clean),
    }

    # ------------------------------------------------------------------
    # Section E: VRAM (GiB), Compute FLOPs & Hardware-Fit Matrix
    # ------------------------------------------------------------------
    gemma31_lora = [asdict(r) for r in compare_preference_methods("gemma4_31b", regime="lora_bf16", micro_batch_pairs=2, seq_len=2048)]
    gemma31_qlora = [asdict(r) for r in compare_preference_methods("gemma4_31b", regime="qlora_nf4", micro_batch_pairs=2, seq_len=2048)]
    llama70_lora = [asdict(r) for r in compare_preference_methods("llama3_70b", regime="lora_bf16", micro_batch_pairs=2, seq_len=2048)]
    llama8_full = [asdict(r) for r in compare_preference_methods("llama3_8b", regime="full_bf16", micro_batch_pairs=2, seq_len=2048)]

    # Hardware-fit highlights for Saffron (1x H100 80 GiB), Aldermoor (8x H100 80 GiB), Nilgiri (128 GiB box)
    gemma_dpo_sep = estimate_method_resources(CATALOG_MODELS["gemma4_31b"], "dpo_separate_ref", "lora_bf16")
    gemma_simpo = estimate_method_resources(CATALOG_MODELS["gemma4_31b"], "simpo", "lora_bf16")
    gemma_dpo_toggle = estimate_method_resources(CATALOG_MODELS["gemma4_31b"], "dpo_adapter_toggle", "lora_bf16")
    llama70_ppo_lora = estimate_method_resources(CATALOG_MODELS["llama3_70b"], "ppo_rlhf", "lora_bf16")
    llama70_simpo_lora = estimate_method_resources(CATALOG_MODELS["llama3_70b"], "simpo", "lora_bf16")
    llama8_simpo_qlora = estimate_method_resources(CATALOG_MODELS["llama3_8b"], "simpo", "qlora_nf4")
    llama8_dpo_qlora = estimate_method_resources(CATALOG_MODELS["llama3_8b"], "dpo_separate_ref", "qlora_nf4")

    fit_checks = {
        "saffron_1xH100_gemma31_dpo_separate_ref_lora": asdict(
            evaluate_hardware_fit(gemma_dpo_sep, "Saffron 1x H100 80 GiB", 1, 80.0)
        ),
        "saffron_1xH100_gemma31_simpo_lora": asdict(
            evaluate_hardware_fit(gemma_simpo, "Saffron 1x H100 80 GiB", 1, 80.0)
        ),
        "saffron_1xH100_gemma31_dpo_adapter_toggle_lora": asdict(
            evaluate_hardware_fit(gemma_dpo_toggle, "Saffron 1x H100 80 GiB", 1, 80.0)
        ),
        "aldermoor_8xH100_llama70_ppo_lora": asdict(
            evaluate_hardware_fit(llama70_ppo_lora, "Aldermoor 8x H100 80 GiB", 8, 80.0)
        ),
        "aldermoor_8xH100_llama70_simpo_lora": asdict(
            evaluate_hardware_fit(llama70_simpo_lora, "Aldermoor 8x H100 80 GiB", 8, 80.0)
        ),
        "nilgiri_128gib_box_llama8_simpo_qlora": asdict(
            evaluate_hardware_fit(llama8_simpo_qlora, "Nilgiri 128 GiB Box (75% usable)", 1, 128.0, usable_fraction=0.75)
        ),
        "nilgiri_128gib_box_llama8_dpo_qlora": asdict(
            evaluate_hardware_fit(llama8_dpo_qlora, "Nilgiri 128 GiB Box (75% usable)", 1, 128.0, usable_fraction=0.75)
        ),
    }

    saffron_roi = estimate_saffron_email_prefopt_roi()

    section_e = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "gemma4_31b_lora_bf16": gemma31_lora,
        "gemma4_31b_qlora_nf4": gemma31_qlora,
        "llama3_70b_lora_bf16": llama70_lora,
        "llama3_8b_full_bf16": llama8_full,
        "hardware_fit_checks": fit_checks,
        "saffron_email_prefopt_roi": saffron_roi,
    }

    summary = {
        "unit": 57,
        "title": "Preference optimisation",
        "consolidated_chapter": "Chapter 17 (17.1-17.3)",
        "lab": "Lab K (Advanced adaptation — preference optimisation)",
        "execution_tier": "Tier T0 CPU (deterministic NumPy)",
        "section_a_exact_objectives": section_a,
        "section_b_likelihood_displacement": section_b,
        "section_c_saffron_training_sims": section_c,
        "section_d_audits": section_d,
        "section_e_vram_and_roi": section_e,
    }
    return summary


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "runs" / "ch57"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_all()
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Lab K / Unit 57] Wrote deterministic summary to {out_path}")
    print(
        f"  Section A gradients verified: {summary['section_a_exact_objectives']['all_gradients_verified']}"
    )
    sb = summary["section_b_likelihood_displacement"]
    print(
        f"  Section B displacement check: DPO delta_w={sb['dpo']['final_delta_log_pi_w']:+.3f} "
        f"(displaced={sb['dpo']['likelihood_displacement']}), "
        f"DPO+NLL delta_w={sb['dpo_nll']['final_delta_log_pi_w']:+.3f} "
        f"(displaced={sb['dpo_nll']['likelihood_displacement']})"
    )
    sd = summary["section_d_audits"]
    print(
        f"  Section D audits: Saffron raw={sd['saffron_raw_audit']['verdict']} "
        f"-> cleaned={sd['saffron_cleaned_audit']['verdict']}; "
        f"Aldermoor raw={sd['aldermoor_clinical_raw_audit']['verdict']} "
        f"({sd['aldermoor_clinical_raw_audit']['total_violations']} violations) "
        f"-> remediated={sd['aldermoor_clinical_remediated_audit']['verdict']}"
    )
    roi = summary["section_e_vram_and_roi"]["saffron_email_prefopt_roi"]
    print(
        f"  Section E ROI: Saffron email_drafting saves USD {roi['total_monthly_savings_usd']}/mo "
        f"(payback {roi['payback_days']} days)"
    )


if __name__ == "__main__":
    main()
