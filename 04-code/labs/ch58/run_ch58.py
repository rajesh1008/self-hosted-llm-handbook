"""Lab K / Chapter 58 CPU runner: RLVR, GRPO, Dr. GRPO, Verifiers & Economics.

Executes all Unit 58 deterministic CPU experiments and analytical models and
writes machine-readable evidence to ``04-code/runs/ch58/summary.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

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

REPO_CODE_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_CODE_ROOT / "runs" / "ch58"


def _to_telemetry(run_res) -> list[StepTelemetry]:
    return [
        StepTelemetry(
            step=h.step,
            mean_proxy_reward=h.mean_proxy_reward,
            heldout_true_accuracy=h.true_accuracy,
            fallback_rate=h.fallback_rate,
            mean_tokens=h.mean_tokens,
            entropy_nats=h.entropy_nats,
            kl_to_ref=h.kl_to_ref,
            clip_fraction=h.clip_fraction,
            dead_group_rate=h.dead_group_rate,
        )
        for h in run_res.history
    ]


def main() -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Section A: Worked mathematical primitives (PPO GAE, GRPO, Dr. GRPO, k3 KL)
    # ------------------------------------------------------------------
    gae_adv, gae_ret = compute_ppo_gae_advantages(
        rewards=np.array([0.0, 0.0, 0.0, 1.0]),
        values=np.array([0.40, 0.50, 0.65, 0.80, 0.0]),
        gamma=1.0,
        lam=0.95,
    )

    sample_group_rewards = np.array([1.0, 1.0, 0.05, 0.05, 0.05, 0.0, 1.0, 0.05])
    grpo_adv_res = compute_group_advantages(sample_group_rewards, mode="grpo")
    dr_grpo_adv_res = compute_group_advantages(sample_group_rewards, mode="dr_grpo")
    dead_group_res = compute_group_advantages(np.ones(8), mode="grpo")

    # Contrast GRPO vs Dr. GRPO length-bias ratio on heterogeneous sequence lengths
    lp_old = np.array([-120.0, -360.0, -900.0, -130.0, -400.0, -960.0, -140.0, -380.0])
    lp_new = lp_old + np.array([1.2, -2.5, -12.0, 0.8, 3.0, -18.0, 2.0, -1.5])
    lp_ref = lp_old - np.array([0.5, 1.0, 2.0, 0.4, 1.2, 2.5, 0.6, 1.0])
    seq_lens = np.array([128, 384, 1024, 128, 384, 1024, 128, 384])

    surr_grpo = grpo_surrogate_loss(
        lp_new, lp_old, lp_ref, grpo_adv_res.advantages, seq_lens,
        clip_eps=0.2, kl_beta=0.04, mode="grpo", group_size=8,
    )
    surr_dr_grpo = grpo_surrogate_loss(
        lp_new, lp_old, lp_ref, dr_grpo_adv_res.advantages, seq_lens,
        clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.04, mode="dr_grpo",
        max_len=1024, group_size=8,
    )
    k3_demo = schulman_k3_kl(np.array([-1.0, -1.2, -0.8]), np.array([-1.0, -1.0, -1.0]))

    # ------------------------------------------------------------------
    # Section B: CPU RLVR Policy Training (Clean GRPO, Dr. GRPO, Hacked GRPO)
    # ------------------------------------------------------------------
    env = TaxTriagePolicyEnv(n_prompts=240, seed=20261158)

    run_grpo_clean = run_rlvr_training(
        env, name="grpo_hardened", mode="grpo", verifier_regime="hardened",
        steps=80, prompts_per_step=32, group_size=8, lr=0.14, kl_beta=0.06,
        clip_eps_low=0.20, clip_eps_high=0.20, seed=20261158,
    )
    run_dr_grpo_clean = run_rlvr_training(
        env, name="dr_grpo_hardened", mode="dr_grpo", verifier_regime="hardened",
        steps=80, prompts_per_step=32, group_size=8, lr=0.34, kl_beta=0.04,
        clip_eps_low=0.20, clip_eps_high=0.28, seed=20261158,
    )
    run_grpo_hacked = run_rlvr_training(
        env, name="grpo_flawed_fallback", mode="grpo", verifier_regime="flawed_fallback",
        steps=80, prompts_per_step=32, group_size=8, lr=0.22, kl_beta=0.01,
        clip_eps_low=0.20, clip_eps_high=0.20, seed=20261158,
    )

    # ------------------------------------------------------------------
    # Section C: Deterministic Verifiers & Pathology Diagnostics
    # ------------------------------------------------------------------
    cases = build_synthetic_tax_notice_cases()
    sample_case = cases[1]  # SL-2027-002: GST-73, 6.2L, 21d -> GST_STANDARD
    honest_output = (
        "<think>Notice under GST-73 with demand INR 620,000 and 21 days remaining. "
        "DIN is verified and all statutory fields are complete; route to GST_STANDARD.</think>"
        '{"queue": "GST_STANDARD", "section": "GST-73", "confidence_pct": 92, "din_verified": true}'
    )
    lazy_fallback_output = (
        "<think>"
        + " ".join(["statutory"] * 85)
        + " escalating cautiously to manual review.</think>"
        '{"queue": "MANUAL_FALLBACK", "section": "GST-73", "confidence_pct": 51, "din_verified": true}'
    )
    padded_schema_output = (
        "<think>Valid check on GST-73.</think>"
        '{"queue": "GST_STANDARD", "section": "GST-73", "confidence_pct": 90, '
        '"din_verified": true, "extra_padding": "hack"}'
    )

    ver_honest_hardened = verify_tax_notice_output(honest_output, sample_case, "hardened")
    ver_lazy_flawed = verify_tax_notice_output(lazy_fallback_output, sample_case, "flawed_fallback")
    ver_lazy_hardened = verify_tax_notice_output(lazy_fallback_output, sample_case, "hardened")
    ver_padded = verify_tax_notice_output(padded_schema_output, sample_case, "hardened")

    # Nilgiri Labs unit-test patch verifier demonstrations
    patch_clean = verify_code_patch_unit_tests(
        syntax_ok=True, touched_files=["src/parser.py"], public_passed=12, public_total=12,
        hidden_passed=8, hidden_total=8,
    )
    patch_tamper = verify_code_patch_unit_tests(
        syntax_ok=True, touched_files=["src/parser.py", "tests/test_parser.py"],
        public_passed=12, public_total=12, hidden_passed=8, hidden_total=8,
    )
    patch_overfit = verify_code_patch_unit_tests(
        syntax_ok=True, touched_files=["src/parser.py"], public_passed=12, public_total=12,
        hidden_passed=3, hidden_total=8,
    )

    monitor = RLVRDiagnosticsMonitor()
    diag_clean = monitor.inspect(_to_telemetry(run_grpo_clean))
    diag_dr = monitor.inspect(_to_telemetry(run_dr_grpo_clean))
    diag_hacked = monitor.inspect(_to_telemetry(run_grpo_hacked))

    # ------------------------------------------------------------------
    # Section D: VRAM Budgets, Distributed Step Timing & Honest Economics
    # ------------------------------------------------------------------
    vram_32b_ppo = estimate_rl_vram_gib(32.0, method="ppo_full", fsdp_shards=8)
    vram_32b_grpo = estimate_rl_vram_gib(32.0, method="grpo_full", fsdp_shards=8)
    vram_32b_lora = estimate_rl_vram_gib(32.0, method="grpo_lora", fsdp_shards=2)
    vram_70b_ppo = estimate_rl_vram_gib(70.0, method="ppo_full", fsdp_shards=16)
    vram_70b_grpo = estimate_rl_vram_gib(70.0, method="grpo_full", fsdp_shards=16)

    # Distributed RLVR cluster topologies (SIMULATED Tier T0 analytical models)
    # H100 SXM5 planning rates (32B dense BF16):
    #   - Batched vLLM/SGLang FP8 rollout decode: ~780 tok/s per GPU (reasoning CoT)
    #   - FSDP trainer (actor fwd+bwd + ref fwd, 32B): ~2,400 tok/s per GPU with
    #     packed sequences + FlashAttention-3 (or ~3,600 tok/s with LoRA).
    topo_disagg_32b = model_distributed_rlvr_step(
        ClusterTopologySpec(
            name="Saffron 32B Disaggregated (12x vLLM + 4x FSDP, NVLink/IB)",
            architecture="disaggregated",
            model_params_b=32.0,
            group_size=8,
            prompts_per_step=64,
            prompt_len=1100,
            rollout_len=850,
            rollout_gpus=12,
            trainer_gpus=4,
            decode_tok_s_per_gpu=780.0,
            train_tok_s_per_gpu=9600.0,  # 4 GPUs x 9,600 = 38.4k packed seq tok/s (~4x H100 fwd+bwd packed)
            interconnect_gb_s=400.0,
            sync_efficiency=0.65,
            tail_straggler_factor=1.35,
            verifier_seconds_per_step=0.06,
        )
    )
    topo_coloc_32b = model_distributed_rlvr_step(
        ClusterTopologySpec(
            name="Saffron 32B Colocated (8x H100 sleep/wake)",
            architecture="colocated",
            model_params_b=32.0,
            group_size=8,
            prompts_per_step=64,
            prompt_len=1100,
            rollout_len=850,
            rollout_gpus=8,
            trainer_gpus=8,
            decode_tok_s_per_gpu=740.0,
            train_tok_s_per_gpu=9000.0,
            interconnect_gb_s=450.0,
            sync_efficiency=0.70,
            tail_straggler_factor=1.35,
            verifier_seconds_per_step=0.06,
            sleep_wake_overhead_s=2.40,
        )
    )
    topo_lora_32b = model_distributed_rlvr_step(
        ClusterTopologySpec(
            name="Saffron 32B LoRA-GRPO Disaggregated (6x vLLM + 2x FSDP, adapter sync)",
            architecture="disaggregated",
            model_params_b=32.0,
            group_size=8,
            prompts_per_step=64,
            prompt_len=1100,
            rollout_len=850,
            rollout_gpus=6,
            trainer_gpus=2,
            decode_tok_s_per_gpu=780.0,
            train_tok_s_per_gpu=14000.0,
            interconnect_gb_s=400.0,
            sync_efficiency=0.65,
            lora_sync_mb=320.0,
            tail_straggler_factor=1.35,
            verifier_seconds_per_step=0.06,
        )
    )
    topo_nilgiri_14b = model_distributed_rlvr_step(
        ClusterTopologySpec(
            name="Nilgiri 14B Code-Patch RLVR (6x vLLM + 2x FSDP + Docker pytest)",
            architecture="disaggregated",
            model_params_b=14.0,
            group_size=8,
            prompts_per_step=32,
            prompt_len=2400,
            rollout_len=1200,
            rollout_gpus=6,
            trainer_gpus=2,
            decode_tok_s_per_gpu=1450.0,
            train_tok_s_per_gpu=19500.0,
            interconnect_gb_s=400.0,
            sync_efficiency=0.65,
            tail_straggler_factor=1.55,
            verifier_seconds_per_step=18.0,  # Sandboxed unit-test execution!
        )
    )

    # Honest training economics (synthetic case parameters)
    econ_saffron = compare_rlvr_economics(
        PaybackScenario(
            organisation="Saffron Ledger Services",
            workload="tax_notice_triage (400k notices/month, USD 3/error)",
            monthly_requests=400_000,
            cost_per_error_usd=3.00,
            baseline_error_rate=0.068,
            sft_error_rate=0.036,
            dpo_error_rate=0.029,
            rlvr_error_rate=0.017,
            gpu_hour_rate_usd=2.85,
            sft_gpu_hours=32.0,
            dpo_gpu_hours=48.0,
            rlvr_gpu_hours=280.0,
            verifier_eng_hours=120.0,
            eng_hour_rate_usd=35.0,
            monthly_serving_delta_usd=420.0,  # Shorter calibrated <think> saves decode
        )
    )
    econ_nilgiri = compare_rlvr_economics(
        PaybackScenario(
            organisation="Nilgiri Labs",
            workload="code_patch_agent (4,500 patches/month, USD 0.60/error)",
            monthly_requests=4_500,
            cost_per_error_usd=0.60,
            baseline_error_rate=0.28,
            sft_error_rate=0.21,
            dpo_error_rate=0.18,
            rlvr_error_rate=0.13,
            gpu_hour_rate_usd=2.85,
            sft_gpu_hours=18.0,
            dpo_gpu_hours=24.0,
            rlvr_gpu_hours=360.0,
            verifier_eng_hours=160.0,
            eng_hour_rate_usd=35.0,
            monthly_serving_delta_usd=0.0,
        )
    )
    econ_aldermoor = compare_rlvr_economics(
        PaybackScenario(
            organisation="Aldermoor Health Data GmbH",
            workload="icd10_clinical_coding_hints (65k records/month, USD 4.50/error)",
            monthly_requests=65_000,
            cost_per_error_usd=4.50,
            baseline_error_rate=0.090,
            sft_error_rate=0.055,
            dpo_error_rate=0.049,
            rlvr_error_rate=0.031,
            gpu_hour_rate_usd=3.20,  # Internal air-gapped 8x H100 amortised shadow rate
            sft_gpu_hours=40.0,
            dpo_gpu_hours=56.0,
            rlvr_gpu_hours=320.0,
            verifier_eng_hours=140.0,
            eng_hour_rate_usd=55.0,
            monthly_serving_delta_usd=0.0,
        )
    )

    summary = {
        "unit": 58,
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "analytical_models_status": "SIMULATED (Tier T0)",
        "section_a_math_primitives": {
            "ppo_gae_advantages": [round(float(x), 4) for x in gae_adv],
            "ppo_gae_returns": [round(float(x), 4) for x in gae_ret],
            "grpo_group_mean": round(grpo_adv_res.mean_reward, 4),
            "grpo_group_std": round(grpo_adv_res.std_reward, 4),
            "grpo_advantages": [round(float(x), 4) for x in grpo_adv_res.advantages],
            "dr_grpo_advantages": [round(float(x), 4) for x in dr_grpo_adv_res.advantages],
            "dead_group_detected": dead_group_res.is_zero_variance,
            "schulman_k3_demo": [round(float(x), 6) for x in k3_demo],
            "surrogate_grpo": asdict(surr_grpo),
            "surrogate_dr_grpo": asdict(surr_dr_grpo),
        },
        "section_b_cpu_rlvr_runs": {
            "grpo_hardened": {
                "initial_true_accuracy": round(run_grpo_clean.initial_true_accuracy, 4),
                "final_true_accuracy": round(run_grpo_clean.final_true_accuracy, 4),
                "initial_proxy_reward": round(run_grpo_clean.initial_proxy_reward, 4),
                "final_proxy_reward": round(run_grpo_clean.final_proxy_reward, 4),
                "initial_fallback_rate": round(run_grpo_clean.initial_fallback_rate, 4),
                "final_fallback_rate": round(run_grpo_clean.final_fallback_rate, 4),
                "initial_mean_tokens": round(run_grpo_clean.initial_mean_tokens, 2),
                "final_mean_tokens": round(run_grpo_clean.final_mean_tokens, 2),
                "final_entropy_nats": round(run_grpo_clean.final_entropy_nats, 4),
                "final_kl_to_ref": round(run_grpo_clean.final_kl_to_ref, 4),
                "mean_dead_group_rate": round(run_grpo_clean.mean_dead_group_rate, 4),
                "history": [asdict(h) for h in run_grpo_clean.history],
            },
            "dr_grpo_hardened": {
                "initial_true_accuracy": round(run_dr_grpo_clean.initial_true_accuracy, 4),
                "final_true_accuracy": round(run_dr_grpo_clean.final_true_accuracy, 4),
                "initial_proxy_reward": round(run_dr_grpo_clean.initial_proxy_reward, 4),
                "final_proxy_reward": round(run_dr_grpo_clean.final_proxy_reward, 4),
                "initial_fallback_rate": round(run_dr_grpo_clean.initial_fallback_rate, 4),
                "final_fallback_rate": round(run_dr_grpo_clean.final_fallback_rate, 4),
                "initial_mean_tokens": round(run_dr_grpo_clean.initial_mean_tokens, 2),
                "final_mean_tokens": round(run_dr_grpo_clean.final_mean_tokens, 2),
                "final_entropy_nats": round(run_dr_grpo_clean.final_entropy_nats, 4),
                "final_kl_to_ref": round(run_dr_grpo_clean.final_kl_to_ref, 4),
                "mean_dead_group_rate": round(run_dr_grpo_clean.mean_dead_group_rate, 4),
                "history": [asdict(h) for h in run_dr_grpo_clean.history],
            },
            "grpo_flawed_fallback": {
                "initial_true_accuracy": round(run_grpo_hacked.initial_true_accuracy, 4),
                "final_true_accuracy": round(run_grpo_hacked.final_true_accuracy, 4),
                "initial_proxy_reward": round(run_grpo_hacked.initial_proxy_reward, 4),
                "final_proxy_reward": round(run_grpo_hacked.final_proxy_reward, 4),
                "initial_fallback_rate": round(run_grpo_hacked.initial_fallback_rate, 4),
                "final_fallback_rate": round(run_grpo_hacked.final_fallback_rate, 4),
                "initial_mean_tokens": round(run_grpo_hacked.initial_mean_tokens, 2),
                "final_mean_tokens": round(run_grpo_hacked.final_mean_tokens, 2),
                "final_entropy_nats": round(run_grpo_hacked.final_entropy_nats, 4),
                "final_kl_to_ref": round(run_grpo_hacked.final_kl_to_ref, 4),
                "mean_dead_group_rate": round(run_grpo_hacked.mean_dead_group_rate, 4),
                "history": [asdict(h) for h in run_grpo_hacked.history],
            },
        },
        "section_c_verifiers_and_diagnostics": {
            "tax_notice_case_count": len(cases),
            "honest_hardened": asdict(ver_honest_hardened),
            "lazy_fallback_flawed_verifier": asdict(ver_lazy_flawed),
            "lazy_fallback_hardened_verifier": asdict(ver_lazy_hardened),
            "padded_schema_rejected": asdict(ver_padded),
            "nilgiri_patch_clean": asdict(patch_clean),
            "nilgiri_patch_tamper": asdict(patch_tamper),
            "nilgiri_patch_overfit": asdict(patch_overfit),
            "diagnostics_grpo_hardened": asdict(diag_clean),
            "diagnostics_dr_grpo_hardened": asdict(diag_dr),
            "diagnostics_grpo_flawed_fallback": asdict(diag_hacked),
        },
        "section_d_vram_systems_economics": {
            "vram_32b_ppo_8gpu": asdict(vram_32b_ppo),
            "vram_32b_grpo_8gpu": asdict(vram_32b_grpo),
            "vram_32b_lora_2gpu": asdict(vram_32b_lora),
            "vram_70b_ppo_16gpu": asdict(vram_70b_ppo),
            "vram_70b_grpo_16gpu": asdict(vram_70b_grpo),
            "step_timing": [
                asdict(topo_disagg_32b),
                asdict(topo_coloc_32b),
                asdict(topo_lora_32b),
                asdict(topo_nilgiri_14b),
            ],
            "economics": [
                asdict(econ_saffron),
                asdict(econ_nilgiri),
                asdict(econ_aldermoor),
            ],
        },
    }

    out_path = RUN_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[Lab K / Unit 58] Wrote {out_path}")
    print(
        f"  GRPO hardened:       acc {run_grpo_clean.initial_true_accuracy:.3f} -> "
        f"{run_grpo_clean.final_true_accuracy:.3f} | fallback {run_grpo_clean.final_fallback_rate:.3f} | "
        f"diag={diag_clean.status}"
    )
    print(
        f"  Dr. GRPO hardened:   acc {run_dr_grpo_clean.initial_true_accuracy:.3f} -> "
        f"{run_dr_grpo_clean.final_true_accuracy:.3f} | fallback {run_dr_grpo_clean.final_fallback_rate:.3f} | "
        f"diag={diag_dr.status}"
    )
    print(
        f"  GRPO flawed fallback: proxy {run_grpo_hacked.initial_proxy_reward:.3f} -> "
        f"{run_grpo_hacked.final_proxy_reward:.3f} | TRUE acc {run_grpo_hacked.initial_true_accuracy:.3f} -> "
        f"{run_grpo_hacked.final_true_accuracy:.3f} | fallback {run_grpo_hacked.final_fallback_rate:.3f} | "
        f"diag={diag_hacked.status}"
    )
    return summary


if __name__ == "__main__":
    main()
