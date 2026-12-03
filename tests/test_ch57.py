"""Rigorous pytest suite for Original Unit 57 (Preference optimisation) — Lab K."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
    compute_cdpo_loss,
    dpo_loss_and_grad,
    estimate_method_resources,
    estimate_saffron_email_prefopt_roi,
    estimate_verbosity_hacking_margin,
    evaluate_hardware_fit,
    generate_aldermoor_clinical_pairs,
    generate_saffron_email_pairs,
    generate_saffron_unpaired_telemetry,
    ipo_loss_and_grad,
    kto_loss_and_grad,
    log_sigmoid,
    orpo_loss_and_grad,
    sigmoid,
    simpo_loss_and_grad,
    simulate_kto_unpaired_training,
    simulate_preference_training,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_batch() -> PreferencePairBatch:
    return PreferencePairBatch(
        log_pi_w=np.array([-99.0, -140.0, -85.0]),
        log_pi_l=np.array([-176.0, -117.0, -95.0]),
        log_ref_w=np.array([-107.0, -136.0, -88.0]),
        log_ref_l=np.array([-174.0, -125.0, -90.0]),
        len_w=np.array([220.0, 280.0, 170.0]),
        len_l=np.array([320.0, 260.0, 190.0]),
    )


def _central_diff_pair(fn, batch: PreferencePairBatch, eps: float = 1e-6):
    n = len(batch.log_pi_w)
    gw = np.zeros(n)
    gl = np.zeros(n)
    for i in range(n):
        for sign, target in ((+1.0, "p"), (-1.0, "m")):
            pass
        pw_p = batch.log_pi_w.copy()
        pw_m = batch.log_pi_w.copy()
        pw_p[i] += eps
        pw_m[i] -= eps
        bp = PreferencePairBatch(pw_p, batch.log_pi_l, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        bm = PreferencePairBatch(pw_m, batch.log_pi_l, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        gw[i] = (fn(bp).loss - fn(bm).loss) / (2.0 * eps)

        pl_p = batch.log_pi_l.copy()
        pl_m = batch.log_pi_l.copy()
        pl_p[i] += eps
        pl_m[i] -= eps
        bp2 = PreferencePairBatch(batch.log_pi_w, pl_p, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        bm2 = PreferencePairBatch(batch.log_pi_w, pl_m, batch.log_ref_w, batch.log_ref_l, batch.len_w, batch.len_l)
        gl[i] = (fn(bp2).loss - fn(bm2).loss) / (2.0 * eps)
    return gw, gl


def test_01_sigmoid_and_log_sigmoid_extreme_stability():
    xs = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    s = sigmoid(xs)
    ls = log_sigmoid(xs)
    assert np.all(np.isfinite(s))
    assert np.all(np.isfinite(ls))
    assert np.isclose(s[2], 0.5)
    assert np.isclose(ls[2], -np.log(2.0))
    assert np.isclose(ls[0], -1000.0)
    assert np.isclose(ls[-1], 0.0)


def test_02_bradley_terry_exact_loss_and_gradient():
    rw = np.array([2.0, -0.5, 1.2])
    rl = np.array([0.5, 1.5, 1.2])
    loss, gw, gl, acc = bradley_terry_loss_and_grad(rw, rl)
    assert np.isclose(acc, 1.0 / 3.0)
    assert np.allclose(gw, -gl)
    eps = 1e-6
    for i in range(len(rw)):
        rw_p, rw_m = rw.copy(), rw.copy()
        rw_p[i] += eps
        rw_m[i] -= eps
        num = (bradley_terry_loss_and_grad(rw_p, rl)[0] - bradley_terry_loss_and_grad(rw_m, rl)[0]) / (2 * eps)
        assert np.isclose(gw[i], num, atol=1e-7)


def test_03_dpo_gradient_weighting_favours_misranked_pairs():
    batch = _make_sample_batch()
    res = dpo_loss_and_grad(batch, beta=0.1)
    # Pair 0 margin = +1.0 (well-ranked), Pair 1 margin = -1.2 (misranked)
    assert res.implicit_margin[0] == pytest.approx(1.0)
    assert res.implicit_margin[1] == pytest.approx(-1.2)
    # Misranked pair 1 must receive strictly larger gradient magnitude than well-ranked pair 0
    assert abs(res.grad_log_pi_w[1]) > abs(res.grad_log_pi_w[0]) * 2.5
    # Exact symmetry: grad_w = -grad_l for pure DPO
    assert np.allclose(res.grad_log_pi_w, -res.grad_log_pi_l)
    num_gw, num_gl = _central_diff_pair(lambda b: dpo_loss_and_grad(b, beta=0.1), batch)
    assert np.allclose(res.grad_log_pi_w, num_gw, atol=1e-7)
    assert np.allclose(res.grad_log_pi_l, num_gl, atol=1e-7)


def test_04_cdpo_and_dpo_nll_analytic_gradients():
    batch = _make_sample_batch()
    for kwargs in (
        {"beta": 0.1, "label_smoothing": 0.15},
        {"beta": 0.1, "sft_anchor_alpha": 0.5, "normalize_sft_anchor": True},
        {"beta": 0.1, "sft_anchor_alpha": 0.35, "normalize_sft_anchor": False},
    ):
        res = dpo_loss_and_grad(batch, **kwargs)
        num_gw, num_gl = _central_diff_pair(lambda b, kw=kwargs: dpo_loss_and_grad(b, **kw), batch)
        assert np.allclose(res.grad_log_pi_w, num_gw, atol=1e-7)
        assert np.allclose(res.grad_log_pi_l, num_gl, atol=1e-7)
    # cDPO loss matches standalone compute_cdpo_loss helper
    pure_dpo = dpo_loss_and_grad(batch, beta=0.1)
    cdpo = dpo_loss_and_grad(batch, beta=0.1, label_smoothing=0.15)
    assert cdpo.loss == pytest.approx(compute_cdpo_loss(pure_dpo.implicit_margin, 0.15))


def test_05_simpo_is_strictly_reference_free_and_length_normalised():
    batch = _make_sample_batch()
    res1 = simpo_loss_and_grad(batch, beta=2.0, gamma=0.5)
    # Perturb log_ref wildly; SimPO must be 100% invariant
    batch_perturbed_ref = PreferencePairBatch(
        log_pi_w=batch.log_pi_w,
        log_pi_l=batch.log_pi_l,
        log_ref_w=batch.log_ref_w - 999.0,
        log_ref_l=batch.log_ref_l - 123.0,
        len_w=batch.len_w,
        len_l=batch.len_l,
    )
    res2 = simpo_loss_and_grad(batch_perturbed_ref, beta=2.0, gamma=0.5)
    assert res1.loss == pytest.approx(res2.loss)
    assert np.allclose(res1.grad_log_pi_w, res2.grad_log_pi_w)
    assert np.allclose(res1.grad_log_pi_l, res2.grad_log_pi_l)

    # Exact finite-difference check
    num_gw, num_gl = _central_diff_pair(lambda b: simpo_loss_and_grad(b, beta=2.0, gamma=0.5), batch)
    assert np.allclose(res1.grad_log_pi_w, num_gw, atol=1e-7)
    assert np.allclose(res1.grad_log_pi_l, num_gl, atol=1e-7)


def test_06_ipo_has_finite_zero_gradient_optimum_and_reverses_on_overshoot():
    # At tau = 0.1, target margin is 1/(2*0.1) = 5.0
    exact_batch = PreferencePairBatch(
        log_pi_w=np.array([-100.0]),
        log_pi_l=np.array([-110.0]),
        log_ref_w=np.array([-105.0]),  # log_ratio_w = +5
        log_ref_l=np.array([-110.0]),  # log_ratio_l = 0 => delta = 5.0 == target
        len_w=np.array([200.0]),
        len_l=np.array([200.0]),
    )
    res_opt = ipo_loss_and_grad(exact_batch, tau=0.1)
    assert res_opt.loss == pytest.approx(0.0, abs=1e-12)
    assert res_opt.grad_log_pi_w[0] == pytest.approx(0.0, abs=1e-12)

    # Overshoot: delta = 10.0 > 5.0 => grad_log_pi_w must be POSITIVE (pulling log_pi_w back down!)
    overshoot_batch = PreferencePairBatch(
        log_pi_w=np.array([-95.0]),
        log_pi_l=np.array([-110.0]),
        log_ref_w=np.array([-105.0]),
        log_ref_l=np.array([-110.0]),
        len_w=np.array([200.0]),
        len_l=np.array([200.0]),
    )
    res_over = ipo_loss_and_grad(overshoot_batch, tau=0.1)
    assert res_over.grad_log_pi_w[0] > 0.0
    assert res_over.grad_log_pi_l[0] < 0.0

    batch = _make_sample_batch()
    res = ipo_loss_and_grad(batch, tau=0.1)
    num_gw, num_gl = _central_diff_pair(lambda b: ipo_loss_and_grad(b, tau=0.1), batch)
    assert np.allclose(res.grad_log_pi_w, num_gw, atol=1e-6)
    assert np.allclose(res.grad_log_pi_l, num_gl, atol=1e-6)


def test_07_orpo_exact_gradient_and_sft_limit():
    batch = _make_sample_batch()
    res = orpo_loss_and_grad(batch, lam=0.2)
    num_gw, num_gl = _central_diff_pair(lambda b: orpo_loss_and_grad(b, lam=0.2), batch)
    assert np.allclose(res.grad_log_pi_w, num_gw, atol=1e-7)
    assert np.allclose(res.grad_log_pi_l, num_gl, atol=1e-7)

    # At lambda=0, ORPO reduces exactly to pure length-normalised SFT on y_w (zero grad on y_l)
    res_sft = orpo_loss_and_grad(batch, lam=0.0)
    expected_sft = float(np.mean(-batch.log_pi_w / batch.len_w))
    assert res_sft.loss == pytest.approx(expected_sft)
    assert np.allclose(res_sft.grad_log_pi_l, 0.0)


def test_08_kto_unpaired_loss_and_gradient():
    ubatch = UnpairedFeedbackBatch(
        log_pi=np.array([-110.0, -130.0, -95.0, -145.0]),
        log_ref=np.array([-118.0, -138.0, -92.0, -140.0]),
        desirable=np.array([True, False, True, False]),
        lengths=np.array([220.0, 260.0, 190.0, 290.0]),
        kl_reference=1.5,
    )
    loss, grad, info = kto_loss_and_grad(ubatch, beta=0.1, lambda_d=1.0, lambda_u=1.33)
    assert loss > 0.0
    # Desirable samples get negative gradient w.r.t. log_pi (pushing log_pi UP); undesirable get positive
    assert grad[0] < 0.0 and grad[2] < 0.0
    assert grad[1] > 0.0 and grad[3] > 0.0

    eps = 1e-6
    for i in range(len(ubatch.log_pi)):
        pp, pm = ubatch.log_pi.copy(), ubatch.log_pi.copy()
        pp[i] += eps
        pm[i] -= eps
        lp = kto_loss_and_grad(
            UnpairedFeedbackBatch(pp, ubatch.log_ref, ubatch.desirable, ubatch.lengths, ubatch.kl_reference),
            beta=0.1, lambda_d=1.0, lambda_u=1.33,
        )[0]
        lm = kto_loss_and_grad(
            UnpairedFeedbackBatch(pm, ubatch.log_ref, ubatch.desirable, ubatch.lengths, ubatch.kl_reference),
            beta=0.1, lambda_d=1.0, lambda_u=1.33,
        )[0]
        assert grad[i] == pytest.approx((lp - lm) / (2 * eps), abs=1e-7)


def test_09_input_validation_and_error_handling():
    with pytest.raises(ValueError):
        PreferencePairBatch(np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        PreferencePairBatch(
            np.array([1.0]), np.array([-5.0]), np.array([-5.0]), np.array([-5.0]), np.array([10.0]), np.array([10.0])
        )
    with pytest.raises(ValueError):
        UnpairedFeedbackBatch(
            np.array([-5.0]), np.array([-5.0]), np.array([True]), np.array([10.0]), kl_reference=-0.1
        )
    batch = _make_sample_batch()
    with pytest.raises(ValueError):
        dpo_loss_and_grad(batch, beta=0.0)
    with pytest.raises(ValueError):
        dpo_loss_and_grad(batch, beta=0.1, label_smoothing=0.5)
    with pytest.raises(ValueError):
        simpo_loss_and_grad(batch, beta=2.0, gamma=-0.1)
    with pytest.raises(ValueError):
        ipo_loss_and_grad(batch, tau=-0.1)
    with pytest.raises(ValueError):
        orpo_loss_and_grad(batch, lam=-0.5)
    with pytest.raises(ValueError):
        estimate_method_resources(CATALOG_MODELS["gemma4_31b"], "dpo_adapter_toggle", "full_bf16")


def test_10_likelihood_displacement_reproduced_and_mitigated():
    env = build_displacement_benchmark_env(num_prompts=48, overlap_cosine=0.88, seed=20261157)
    tr_dpo = simulate_preference_training(env, method="dpo", steps=140, lr=0.45, beta=0.6)
    tr_nll = simulate_preference_training(
        env, method="dpo_nll", steps=140, lr=0.45, beta=0.6, sft_anchor_alpha=0.35, normalize_sft_anchor=False
    )
    tr_orpo = simulate_preference_training(env, method="orpo", steps=140, lr=35.0, lam=0.35)

    # Vanilla DPO reaches 100% reward accuracy YET collapses chosen log-prob and leaks >85% mass to y_other
    assert tr_dpo.reward_accuracy[-1] == pytest.approx(1.0)
    assert tr_dpo.likelihood_displacement is True
    assert tr_dpo.delta_log_pi_w[-1] < -1.0
    assert tr_dpo.other_mass[-1] > 0.85

    # Properly scaled DPO+NLL and ORPO both prevent likelihood displacement while keeping 100% accuracy
    assert tr_nll.reward_accuracy[-1] == pytest.approx(1.0)
    assert tr_nll.likelihood_displacement is False
    assert tr_nll.delta_log_pi_w[-1] > 0.5
    assert tr_nll.other_mass[-1] < 0.15

    assert tr_orpo.reward_accuracy[-1] == pytest.approx(1.0)
    assert tr_orpo.likelihood_displacement is False
    assert tr_orpo.delta_log_pi_w[-1] > 0.5


def test_11_noisy_preferences_cdpo_and_ipo_control_kl_drift():
    noisy_env = build_saffron_email_env(num_prompts=80, noise_rate=0.18, seed=20261258)
    tr_dpo = simulate_preference_training(noisy_env, method="dpo", steps=140, lr=0.35, beta=0.3)
    tr_cdpo = simulate_preference_training(
        noisy_env, method="dpo", steps=140, lr=0.35, beta=0.3, label_smoothing=0.18
    )
    tr_ipo = simulate_preference_training(noisy_env, method="ipo", steps=140, lr=0.04, tau=0.2)

    assert tr_cdpo.kl_from_ref[-1] < tr_dpo.kl_from_ref[-1]
    assert tr_ipo.kl_from_ref[-1] < tr_dpo.kl_from_ref[-1]
    assert tr_cdpo.final_theta_norm < tr_dpo.final_theta_norm
    assert tr_ipo.final_theta_norm < tr_dpo.final_theta_norm


def test_12_kto_unpaired_recovers_latent_ranking_and_balances_imbalance():
    env = build_saffron_email_env(num_prompts=80, noise_rate=0.0, seed=20261257)
    res_bal = simulate_kto_unpaired_training(env, desirable_fraction=0.85, steps=140, lr=0.45, beta=0.4, auto_balance=True)
    res_unbal = simulate_kto_unpaired_training(env, desirable_fraction=0.85, steps=140, lr=0.45, beta=0.4, auto_balance=False)

    assert res_bal["initial_latent_pair_acc"] == pytest.approx(0.0)
    assert res_bal["final_latent_pair_acc"] == pytest.approx(1.0)
    assert res_bal["final_reward_gap"] > res_unbal["final_reward_gap"]
    assert res_bal["lambda_u"] == pytest.approx(res_bal["n_desirable"] / res_bal["n_undesirable"])


def test_13_saffron_raw_vs_cleaned_dataset_audit():
    raw = generate_saffron_email_pairs(num_pairs=400, mode="raw_edits", seed=20261157)
    cleaned = generate_saffron_email_pairs(num_pairs=400, mode="cleaned", seed=20261157)
    rep_raw = audit_preference_dataset(raw, "saffron_raw")
    rep_clean = audit_preference_dataset(cleaned, "saffron_clean")

    assert rep_raw.verdict == "FAIL"
    assert rep_raw.identical_pair_count == 4
    assert rep_raw.contradictory_prompt_count == 6
    assert rep_raw.length_label_corr < -0.70
    assert rep_raw.high_overlap_fraction > 0.90

    assert rep_clean.verdict == "PASS"
    assert rep_clean.identical_pair_count == 0
    assert rep_clean.contradictory_prompt_count == 0
    assert abs(rep_clean.length_label_corr) < 0.25
    assert rep_clean.warnings == []


def test_14_aldermoor_clinical_wording_zero_tolerance_gate():
    raw = generate_aldermoor_clinical_pairs(num_pairs=160, inject_failures=True, seed=20261557)
    clean = generate_aldermoor_clinical_pairs(num_pairs=160, inject_failures=False, seed=20261557)
    rep_raw = audit_clinical_wording_pairs(raw, "aldermoor_raw")
    rep_clean = audit_clinical_wording_pairs(clean, "aldermoor_clean")

    assert rep_raw.verdict == "FAIL"
    assert rep_raw.hedging_stripped_count == 5
    assert rep_raw.prohibited_definitive_claim_count == 3
    assert rep_raw.numeric_drift_count == 2
    assert rep_raw.disclaimer_dropped_count == 2
    assert rep_raw.total_violations == 12

    assert rep_clean.verdict == "PASS"
    assert rep_clean.total_violations == 0
    assert rep_clean.flagged_ids == []


def test_15_saffron_unpaired_telemetry_matches_ledger_regen_rate():
    events = generate_saffron_unpaired_telemetry(num_events=2000, regeneration_rate=0.15, seed=20261457)
    regen_rate = sum(1 for e in events if not e.desirable) / len(events)
    assert 0.12 <= regen_rate <= 0.18


def test_16_verbosity_hacking_margin_scaling():
    m1 = estimate_verbosity_hacking_margin(100.0, beta=0.1, mean_token_logprob=-0.5)
    m2 = estimate_verbosity_hacking_margin(200.0, beta=0.1, mean_token_logprob=-0.5)
    assert m1 == pytest.approx(5.0)
    assert m2 == pytest.approx(2.0 * m1)


def test_17_vram_ordering_and_gib_to_gb_conversion():
    reports = {r.method: r for r in compare_preference_methods("gemma4_31b", regime="lora_bf16")}
    assert reports["ppo_rlhf"].total_vram_gib > reports["dpo_separate_ref"].total_vram_gib
    assert reports["dpo_separate_ref"].total_vram_gib > reports["kto_separate_ref"].total_vram_gib
    assert reports["kto_separate_ref"].total_vram_gib > reports["simpo"].total_vram_gib
    assert reports["simpo"].total_vram_gib == pytest.approx(reports["orpo"].total_vram_gib)
    assert reports["simpo"].total_vram_gib == pytest.approx(reports["dpo_adapter_toggle"].total_vram_gib)

    # Exact binary GiB to decimal GB conversion check (1.073741824)
    simpo_r = reports["simpo"]
    assert simpo_r.total_vram_decimal_gb == pytest.approx(simpo_r.total_vram_gib * (1024**3 / 1e9), abs=0.05)


def test_18_compute_flops_reduction_for_reference_free_methods():
    reports = {r.method: r for r in compare_preference_methods("llama3_70b", regime="lora_bf16")}
    assert reports["simpo"].relative_compute_vs_dpo == pytest.approx(0.75)
    assert reports["orpo"].relative_compute_vs_dpo == pytest.approx(0.75)
    assert reports["dpo_cached_ref"].relative_compute_vs_dpo == pytest.approx(0.75)
    assert reports["dpo_adapter_toggle"].relative_compute_vs_dpo == pytest.approx(1.0)
    assert reports["ppo_rlhf"].relative_compute_vs_dpo == pytest.approx(2.25)


def test_19_saffron_single_h100_cliff_dpo_fails_simpo_fits():
    gemma = CATALOG_MODELS["gemma4_31b"]
    r_dpo = estimate_method_resources(gemma, "dpo_separate_ref", "lora_bf16")
    r_simpo = estimate_method_resources(gemma, "simpo", "lora_bf16")
    fit_dpo = evaluate_hardware_fit(r_dpo, "1x H100 80 GiB", 1, 80.0)
    fit_simpo = evaluate_hardware_fit(r_simpo, "1x H100 80 GiB", 1, 80.0)
    assert fit_dpo.fits is False
    assert fit_dpo.headroom_gib < -40.0
    assert fit_simpo.fits is True
    assert fit_simpo.headroom_gib > 0.0


def test_20_saffron_email_roi_calculator_invariants():
    roi = estimate_saffron_email_prefopt_roi()
    assert roi["monthly_token_savings_usd"] > 0.0
    assert roi["monthly_labour_savings_usd"] > roi["monthly_token_savings_usd"]
    assert roi["total_monthly_savings_usd"] == pytest.approx(
        roi["monthly_token_savings_usd"] + roi["monthly_labour_savings_usd"], abs=0.02
    )
    assert 5.0 < roi["payback_days"] < 20.0


def test_21_sft_ceiling_positive_only_retains_rejected_mass_vs_dpo():
    # In a high-overlap environment, positive-only SFT leaves strictly higher mass on rejected y_l
    # than DPO+NLL / ORPO because SFT never applies an explicit negative gradient to y_l.
    env = build_displacement_benchmark_env(num_prompts=48, overlap_cosine=0.88, seed=20261157)
    tr_sft = simulate_preference_training(env, method="sft", steps=140, lr=45.0)
    tr_orpo = simulate_preference_training(env, method="orpo", steps=140, lr=35.0, lam=0.35)
    assert tr_orpo.delta_log_pi_l[-1] < tr_sft.delta_log_pi_l[-1] - 1.0


def test_22_lab_runner_cli_and_summary_json_schema():
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch57" / "run_ch57.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Lab K / Unit 57]" in proc.stdout
    summary_path = CODE_ROOT / "runs" / "ch57" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 57
    assert data["section_a_exact_objectives"]["all_gradients_verified"] is True
    assert data["section_b_likelihood_displacement"]["dpo"]["likelihood_displacement"] is True
    assert data["section_b_likelihood_displacement"]["dpo_nll"]["likelihood_displacement"] is False
    assert data["section_d_audits"]["saffron_raw_audit"]["verdict"] == "FAIL"
    assert data["section_d_audits"]["saffron_cleaned_audit"]["verdict"] == "PASS"
    assert data["section_d_audits"]["aldermoor_clinical_raw_audit"]["verdict"] == "FAIL"
    assert data["section_d_audits"]["aldermoor_clinical_remediated_audit"]["verdict"] == "PASS"
