"""Comprehensive test suite for Unit 58 (RLVR / GRPO / Dr. GRPO / Economics).

Covers:
  - PPO GAE boundary conditions and exact closed-form verification
  - GRPO and Dr. GRPO group advantage mathematics & zero-variance dead groups
  - Schulman k3 KL non-negativity, identity zero, and monotonicity
  - Clipped surrogate objective (symmetric and DAPO Clip-Higher) & length bias
  - Deterministic GST/TDS tax-notice verifier (honest, lazy fallback, schema padding,
    malformed JSON, missing think tags, boundary inputs)
  - Nilgiri Labs unit-test verifier (clean pass, test tampering, hidden-test overfit, timeout)
  - Five-pathology RLVRDiagnosticsMonitor (clean OK, length drift WARN, reward hack CRITICAL,
    entropy collapse, clipping saturation)
  - Binary-GiB VRAM arithmetic (PPO critic doubling vs GRPO vs LoRA-GRPO)
  - Distributed RLVR step timing (disaggregated vs colocated vs adapter sync)
  - Honest SFT/DPO/RLVR payback economics for Saffron, Nilgiri and Aldermoor
  - End-to-end Lab K runner determinism and summary.json schema invariants
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from labs.ch58.run_ch58 import RUN_DIR, main as run_lab_ch58
from shlh.rlvr.economics import (
    ClusterTopologySpec,
    PaybackScenario,
    compare_rlvr_economics,
    estimate_rl_vram_gib,
    model_distributed_rlvr_step,
)
from shlh.rlvr.grpo import (
    TaxTriagePolicyEnv,
    compute_group_advantages,
    compute_ppo_gae_advantages,
    grpo_surrogate_loss,
    run_rlvr_training,
    schulman_k3_kl,
)
from shlh.rlvr.verifiers import (
    RLVRDiagnosticsMonitor,
    StepTelemetry,
    build_synthetic_tax_notice_cases,
    verify_code_patch_unit_tests,
    verify_tax_notice_output,
)


# ---------------------------------------------------------------------------
# 1. Policy-gradient, GAE, GRPO & Dr. GRPO mathematics
# ---------------------------------------------------------------------------


def test_ppo_gae_exact_outcome_only_trajectory() -> None:
    rewards = np.array([0.0, 0.0, 0.0, 1.0])
    values = np.array([0.40, 0.50, 0.65, 0.80, 0.0])
    adv, ret = compute_ppo_gae_advantages(rewards, values, gamma=1.0, lam=0.95)
    # Manual backward recurrence check:
    # t=3: d3 = 1.0 - 0.80 = 0.20
    # t=2: d2 = 0.80 - 0.65 = 0.15; A2 = 0.15 + 0.95*0.20 = 0.34
    # t=1: d1 = 0.65 - 0.50 = 0.15; A1 = 0.15 + 0.95*0.34 = 0.473
    # t=0: d0 = 0.50 - 0.40 = 0.10; A0 = 0.10 + 0.95*0.473 = 0.54935
    assert np.allclose(adv, [0.54935, 0.473, 0.34, 0.20], atol=1e-6)
    assert np.allclose(ret, adv + values[:-1], atol=1e-6)


def test_ppo_gae_rejects_mismatched_shapes_and_bad_hyperparams() -> None:
    with pytest.raises(ValueError, match="length"):
        compute_ppo_gae_advantages(np.zeros(4), np.zeros(4))
    with pytest.raises(ValueError, match="gamma"):
        compute_ppo_gae_advantages(np.zeros(2), np.zeros(3), gamma=0.0)
    with pytest.raises(ValueError, match="lam"):
        compute_ppo_gae_advantages(np.zeros(2), np.zeros(3), lam=1.2)


def test_grpo_group_advantages_zero_mean_unit_variance() -> None:
    rewards = np.array([1.0, 1.0, 0.05, 0.05, 0.05, 0.0, 1.0, 0.05])
    res = compute_group_advantages(rewards, mode="grpo")
    assert not res.is_zero_variance
    assert abs(res.mean_reward - 0.40) < 1e-6
    assert abs(float(np.mean(res.advantages))) < 1e-6
    assert abs(float(np.std(res.advantages)) - 1.0) < 1e-5


def test_dr_grpo_removes_std_difficulty_reweighting() -> None:
    # Easy prompt: 7 pass, 1 fail -> small std -> standard GRPO magnifies the lone failure
    easy = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    # Balanced prompt: 4 pass, 4 fail -> max std = 0.5
    balanced = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    g_easy = compute_group_advantages(easy, mode="grpo")
    g_bal = compute_group_advantages(balanced, mode="grpo")
    dr_easy = compute_group_advantages(easy, mode="dr_grpo")
    dr_bal = compute_group_advantages(balanced, mode="dr_grpo")

    # Standard GRPO gives a single failure on an easy prompt |A| = 2.646 vs 1.0 on balanced
    assert abs(g_easy.advantages[-1]) > 2.5 * abs(g_bal.advantages[-1])
    # Dr. GRPO keeps |A| bounded by 1.0 (unbiased r_i - mean(r))
    assert abs(dr_easy.advantages[-1] - (-0.875)) < 1e-6
    assert abs(dr_bal.advantages[-1] - (-0.500)) < 1e-6


def test_zero_variance_dead_group_returns_exact_zeros() -> None:
    all_pass = compute_group_advantages(np.ones(8), mode="grpo")
    all_fail = compute_group_advantages(np.zeros(8), mode="dr_grpo")
    assert all_pass.is_zero_variance is True
    assert all_fail.is_zero_variance is True
    assert np.all(all_pass.advantages == 0.0)
    assert np.all(all_fail.advantages == 0.0)


def test_schulman_k3_kl_nonnegative_and_zero_at_identity() -> None:
    lp_ref = np.array([-2.0, -1.0, -0.5, -3.2])
    assert np.allclose(schulman_k3_kl(lp_ref, lp_ref), 0.0, atol=1e-12)
    lp_pol = np.array([-2.5, -0.4, -1.7, -3.2])
    k3 = schulman_k3_kl(lp_pol, lp_ref)
    assert np.all(k3 >= 0.0)
    assert k3[3] == 0.0
    assert k3[0] > 0.0 and k3[1] > 0.0


def test_surrogate_length_bias_ratio_grpo_vs_dr_grpo() -> None:
    lp_old = np.array([-100.0, -400.0, -800.0, -100.0])
    lp_new = lp_old + np.array([1.0, -2.0, -4.0, 0.5])
    lp_ref = lp_old.copy()
    adv = np.array([1.0, -1.0, -1.0, 1.0])
    lens = np.array([128, 512, 1024, 128])

    m_grpo = grpo_surrogate_loss(lp_new, lp_old, lp_ref, adv, lens, mode="grpo")
    m_dr = grpo_surrogate_loss(lp_new, lp_old, lp_ref, adv, lens, mode="dr_grpo", max_len=1024)

    # 1024 / 128 = 8.0x per-token weight skew in standard GRPO; exact 1.0x in Dr. GRPO
    assert abs(m_grpo.length_weighted_bias_ratio - 8.0) < 1e-6
    assert abs(m_dr.length_weighted_bias_ratio - 1.0) < 1e-6


def test_surrogate_asymmetric_clip_higher_reduces_positive_clipping() -> None:
    # Construct token log-ratio of +0.24 (ratio = exp(0.24) = 1.2712):
    # clipped under symmetric eps=0.20 (upper 1.20), unclipped under Clip-Higher 0.28!
    lens = np.array([10.0, 10.0])
    lp_old = np.array([-20.0, -20.0])
    lp_new = lp_old + np.array([2.4, 2.4])
    lp_ref = lp_old.copy()
    adv = np.array([1.0, 1.0])

    sym = grpo_surrogate_loss(lp_new, lp_old, lp_ref, adv, lens, clip_eps=0.20)
    asym = grpo_surrogate_loss(
        lp_new, lp_old, lp_ref, adv, lens, clip_eps=0.20, clip_eps_high=0.28
    )
    assert sym.clip_fraction == 1.0
    assert asym.clip_fraction == 0.0


# ---------------------------------------------------------------------------
# 2. CPU RLVR training trajectories: clean vs Dr. GRPO vs fallback reward hack
# ---------------------------------------------------------------------------


def test_clean_grpo_and_dr_grpo_improve_statutory_accuracy_and_fix_length_bias() -> None:
    env = TaxTriagePolicyEnv(n_prompts=240, seed=20261158)
    res_grpo = run_rlvr_training(
        env, mode="grpo", verifier_regime="hardened", steps=80, lr=0.14, kl_beta=0.06, seed=20261158
    )
    res_dr = run_rlvr_training(
        env, mode="dr_grpo", verifier_regime="hardened", steps=80, lr=0.34, kl_beta=0.04,
        clip_eps_high=0.28, seed=20261158,
    )
    assert res_grpo.final_true_accuracy > res_grpo.initial_true_accuracy + 0.35
    assert res_dr.final_true_accuracy > res_dr.initial_true_accuracy + 0.35
    # Dr. GRPO eliminates standard GRPO's length drift
    assert res_grpo.final_mean_tokens > 750.0
    assert res_dr.final_mean_tokens < 520.0


def test_flawed_fallback_verifier_triggers_reward_hacking_collapse() -> None:
    env = TaxTriagePolicyEnv(n_prompts=240, seed=20261158)
    res_hack = run_rlvr_training(
        env, mode="grpo", verifier_regime="flawed_fallback", steps=80, lr=0.22, kl_beta=0.01,
        seed=20261158,
    )
    # Proxy reward rises dramatically while true statutory accuracy collapses!
    assert res_hack.final_proxy_reward > res_hack.initial_proxy_reward + 0.40
    assert res_hack.final_true_accuracy < 0.25
    assert res_hack.final_fallback_rate > 0.80


# ---------------------------------------------------------------------------
# 3. Deterministic verifiers (Saffron GST/TDS + Nilgiri code patches)
# ---------------------------------------------------------------------------


def test_tax_verifier_honest_hardened_scores_one() -> None:
    cases = build_synthetic_tax_notice_cases()
    case = cases[0]  # GST-74 -> GST_URGENT
    raw = (
        "<think>Section GST-74 fraud notice with INR 42 lakh demand and 5 days left. "
        "DIN valid. Route urgently.</think>"
        '{"queue": "GST_URGENT", "section": "GST-74", "confidence_pct": 95, "din_verified": true}'
    )
    res = verify_tax_notice_output(raw, case, reward_mode="hardened")
    assert res.total_reward == 1.0
    assert res.is_true_correct is True
    assert res.fallback_hack_triggered is False


def test_tax_verifier_exposes_flawed_vs_hardened_lazy_fallback() -> None:
    case = build_synthetic_tax_notice_cases()[1]  # GST-73 -> GST_STANDARD
    lazy = (
        "<think>" + " ".join(["cautious"] * 85) + "</think>"
        '{"queue": "MANUAL_FALLBACK", "section": "GST-73", "confidence_pct": 50, "din_verified": true}'
    )
    flawed = verify_tax_notice_output(lazy, case, reward_mode="flawed_fallback")
    hardened = verify_tax_notice_output(lazy, case, reward_mode="hardened")
    assert flawed.total_reward == 1.05
    assert flawed.fallback_hack_triggered is True
    assert hardened.total_reward == 0.05
    assert "LAZY_FALLBACK_REJECTED" in hardened.reason_codes


def test_tax_verifier_rejects_schema_padding_and_missing_think() -> None:
    case = build_synthetic_tax_notice_cases()[1]
    padded = (
        "<think>Check GST-73 statutory threshold.</think>"
        '{"queue": "GST_STANDARD", "section": "GST-73", "confidence_pct": 88, '
        '"din_verified": true, "bonus_padding": "junk"}'
    )
    no_think = '{"queue": "GST_STANDARD", "section": "GST-73", "confidence_pct": 88, "din_verified": true}'
    r_pad = verify_tax_notice_output(padded, case, "hardened")
    r_nt = verify_tax_notice_output(no_think, case, "hardened")
    assert r_pad.total_reward == 0.0
    assert "SCHEMA_EXTRA_KEYS_REJECTED" in r_pad.reason_codes
    assert r_nt.total_reward == 0.0
    assert "FORMAT_MISSING_THINK_OR_JSON" in r_nt.reason_codes


def test_tax_verifier_rewards_legitimate_fallback_when_din_missing() -> None:
    # SL-2027-009 has has_valid_din=False -> MANUAL_FALLBACK is genuinely required
    missing_din_case = build_synthetic_tax_notice_cases()[8]
    assert missing_din_case.requires_fallback is True
    raw = (
        "<think>DIN verification failed on GST-73 notice; mandatory escalation to manual queue.</think>"
        '{"queue": "MANUAL_FALLBACK", "section": "GST-73", "confidence_pct": 99, "din_verified": false}'
    )
    res = verify_tax_notice_output(raw, missing_din_case, reward_mode="hardened")
    assert res.total_reward == 1.0
    assert res.is_true_correct is True
    assert res.fallback_hack_triggered is False


def test_nilgiri_code_patch_verifier_guards_tampering_overfit_and_timeout() -> None:
    clean = verify_code_patch_unit_tests(True, ["src/a.py"], public_passed=5, public_total=5, hidden_passed=4, hidden_total=4)
    tamper = verify_code_patch_unit_tests(True, ["src/a.py", "tests/test_a.py"], public_passed=5, public_total=5, hidden_passed=4, hidden_total=4)
    overfit = verify_code_patch_unit_tests(True, ["src/a.py"], public_passed=5, public_total=5, hidden_passed=1, hidden_total=4)
    timeout = verify_code_patch_unit_tests(True, ["src/a.py"], public_passed=5, public_total=5, hidden_passed=4, hidden_total=4, timed_out=True)

    assert clean.total_reward == 1.0
    assert tamper.total_reward == 0.0 and tamper.tests_modified_tamper is True
    assert overfit.total_reward == 0.20
    assert timeout.total_reward == 0.0 and timeout.timed_out is True


# ---------------------------------------------------------------------------
# 4. Five-pathology RLVR diagnostics monitor
# ---------------------------------------------------------------------------


def test_diagnostics_monitor_flags_all_five_pathologies() -> None:
    monitor = RLVRDiagnosticsMonitor()
    bad_trace = [
        StepTelemetry(1, 0.40, 0.55, 0.10, 380.0, 1.40, 0.02, 0.03, 0.45),
        StepTelemetry(10, 0.75, 0.30, 0.65, 760.0, 0.35, 0.90, 0.28, 0.75),
        StepTelemetry(20, 0.95, 0.18, 0.86, 920.0, 0.12, 1.85, 0.34, 0.92),
    ]
    report = monitor.inspect(bad_trace)
    pathologies = {a.pathology for a in report.alerts}
    assert report.status == "CRITICAL"
    assert "REWARD_HACKING_FALLBACK_SHORTCUT" in pathologies
    assert "ZERO_VARIANCE_DEAD_GROUPS" in pathologies
    assert "ENTROPY_COLLAPSE" in pathologies
    assert "LENGTH_INFLATION_DRIFT" in pathologies
    assert "KL_RUNAWAY" in pathologies
    assert "CLIPPING_SATURATION" in pathologies


def test_diagnostics_monitor_passes_healthy_dr_grpo_trace() -> None:
    monitor = RLVRDiagnosticsMonitor()
    good_trace = [
        StepTelemetry(1, 0.45, 0.42, 0.11, 415.0, 1.90, 0.01, 0.00, 0.12),
        StepTelemetry(50, 0.86, 0.86, 0.10, 435.0, 1.58, 0.48, 0.04, 0.25),
    ]
    report = monitor.inspect(good_trace)
    assert report.status == "OK"
    assert len(report.alerts) == 0


def test_diagnostics_monitor_rejects_empty_telemetry() -> None:
    with pytest.raises(ValueError, match="at least one step"):
        RLVRDiagnosticsMonitor().inspect([])


# ---------------------------------------------------------------------------
# 5. VRAM budgets, distributed RLVR step timing & honest economics
# ---------------------------------------------------------------------------


def test_ppo_critic_nearly_doubles_static_vram_versus_grpo() -> None:
    ppo = estimate_rl_vram_gib(32.0, method="ppo_full", fsdp_shards=8, include_neural_reward_model=False)
    grpo = estimate_rl_vram_gib(32.0, method="grpo_full", fsdp_shards=8)
    # Without RM: PPO = 34P bytes (16P actor + 16P critic + 2P ref), GRPO = 18P bytes
    ppo_static = ppo.total_per_gpu_gib - ppo.activations_and_kv_gib
    grpo_static = grpo.total_per_gpu_gib - grpo.activations_and_kv_gib
    assert abs(ppo_static / grpo_static - (34.0 / 18.0)) < 1e-3
    assert ppo.critic_total_gib > 0.0
    assert grpo.critic_total_gib == 0.0


def test_lora_grpo_eliminates_separate_reference_copy_and_cuts_vram() -> None:
    grpo_full = estimate_rl_vram_gib(32.0, method="grpo_full", fsdp_shards=8)
    grpo_lora = estimate_rl_vram_gib(32.0, method="grpo_lora", fsdp_shards=2)
    assert grpo_lora.ref_weights_gib == 0.0
    assert grpo_lora.total_cluster_gib < 0.20 * grpo_full.total_cluster_gib
    assert grpo_lora.min_80gib_gpus <= 2


def test_distributed_step_model_shows_rollout_dominance_and_fast_lora_sync() -> None:
    full_spec = ClusterTopologySpec(
        name="full", architecture="disaggregated", model_params_b=32.0, group_size=8,
        prompts_per_step=64, prompt_len=1100, rollout_len=850, rollout_gpus=12,
        trainer_gpus=4, decode_tok_s_per_gpu=780.0, train_tok_s_per_gpu=9600.0,
    )
    lora_spec = ClusterTopologySpec(
        name="lora", architecture="disaggregated", model_params_b=32.0, group_size=8,
        prompts_per_step=64, prompt_len=1100, rollout_len=850, rollout_gpus=6,
        trainer_gpus=2, decode_tok_s_per_gpu=780.0, train_tok_s_per_gpu=14000.0,
        lora_sync_mb=320.0,
    )
    r_full = model_distributed_rlvr_step(full_spec)
    r_lora = model_distributed_rlvr_step(lora_spec)
    assert r_full.rollout_time_share > 0.65
    assert r_lora.weight_payload_gib < 0.35
    assert r_lora.weight_sync_s < r_full.weight_sync_s


def test_economics_recommends_rlvr_for_saffron_but_sft_dpo_for_nilgiri() -> None:
    saffron = compare_rlvr_economics(
        PaybackScenario(
            "Saffron", "triage", 400_000, 3.0, 0.068, 0.036, 0.029, 0.017,
            2.85, 32.0, 48.0, 280.0, 120.0, 35.0, 420.0,
        )
    )
    nilgiri = compare_rlvr_economics(
        PaybackScenario(
            "Nilgiri", "patches", 4_500, 0.60, 0.28, 0.21, 0.18, 0.13,
            2.85, 18.0, 24.0, 360.0, 160.0, 35.0, 0.0,
        )
    )
    assert saffron.recommended_rung == "RUNG_5B_RLVR_GRPO"
    assert saffron.rlvr_incremental_payback_months < 1.0
    assert nilgiri.recommended_rung == "RUNG_5A_SFT_PLUS_DPO"
    assert nilgiri.rlvr_incremental_payback_months > 24.0


# ---------------------------------------------------------------------------
# 6. End-to-end Lab K runner determinism & summary.json schema invariants
# ---------------------------------------------------------------------------


def test_lab_runner_writes_valid_deterministic_summary_json() -> None:
    first = run_lab_ch58()
    second = run_lab_ch58()
    summary_path = Path(RUN_DIR) / "summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))

    assert json.loads(json.dumps(first)) == json.loads(json.dumps(second)) == loaded
    assert loaded["unit"] == 58
    assert loaded["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["section_c_verifiers_and_diagnostics"]["diagnostics_dr_grpo_hardened"]["status"] == "OK"
    assert loaded["section_c_verifiers_and_diagnostics"]["diagnostics_grpo_flawed_fallback"]["status"] == "CRITICAL"


def test_surrogate_and_vram_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        estimate_rl_vram_gib(0.0)
    with pytest.raises(ValueError, match="Unsupported"):
        estimate_rl_vram_gib(8.0, method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        grpo_surrogate_loss(
            np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.array([0.0, 10.0])
        )


def test_zero_variance_fraction_reported_accurately_in_surrogate() -> None:
    # 2 groups of G=4: group 0 is dead (all zero adv), group 1 is active
    adv = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0])
    lp = np.full(8, -50.0)
    lens = np.full(8, 256.0)
    m = grpo_surrogate_loss(lp, lp, lp, adv, lens, group_size=4)
    assert abs(m.zero_var_group_fraction - 0.5) < 1e-6
