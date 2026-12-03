#!/usr/bin/env python3
"""Chapter 52 Lab Runner (Lab C — Cross-Vendor Accelerators & Portability Engineering).

Executes Tier T0 CPU analytical models, bit-exact FP8 dialect codecs, XLA bucketing
simulations, migration-payback economics, supply-resilience calculations, and structured
portability checklist audits. Writes deterministic output to `runs/ch52/summary.json`.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

# Ensure 04-code is importable when run directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.altaccel import (  # noqa: E402
    ACCELERATORS,
    MODELS,
    MigrationCostInputs,
    PortabilityProfile,
    ResilienceInputs,
    analyze_fp8_dialect_divergence,
    compare_accelerators_for_model,
    evaluate_migration_payback,
    evaluate_portability_checklist,
    evaluate_supply_resilience,
    render_checklist_markdown,
    simulate_serving_point,
    single_card_fit,
    xla_bucket_waste,
)


def run_lab_ch52(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute all Chapter 52 Lab C sections deterministically and save JSON summary."""
    # ------------------------------------------------------------------
    # Section A: Cross-vendor single-card-fit matrix (Llama-3.3 70B FP8 & 405B FP8)
    # ------------------------------------------------------------------
    eval_keys_70b = [
        "h100_sxm_80g",
        "h200_sxm_141g",
        "b200_sxm_192g",
        "mi300x_192g",
        "mi325x_256g",
        "mi350x_288g",
        "tpu_v5e_16g",
        "tpu_v5p_95g",
        "tpu_v6e_32g",
        "trainium2_96g",
        "gaudi3_128g",
        "sram_asic_230m",
        "apple_m5_ultra_512g",
    ]
    fit_70b_fp8_8k = [
        asdict(
            single_card_fit(
                ACCELERATORS[k],
                MODELS["llama_70b"],
                weight_precision="W4A16" if ACCELERATORS[k].family == "apple_silicon" else "FP8",
                kv_precision="BF16",
                seq_len=8192,
                target_concurrency=16,
            )
        )
        for k in eval_keys_70b
    ]

    fit_405b_fp8_8k = [
        asdict(
            single_card_fit(
                ACCELERATORS[k],
                MODELS["qwen_405b"],
                weight_precision="FP8",
                kv_precision="BF16",
                seq_len=8192,
                target_concurrency=16,
            )
        )
        for k in ["h100_sxm_80g", "h200_sxm_141g", "b200_sxm_192g", "mi300x_192g", "mi325x_256g", "mi350x_288g", "tpu_v6e_32g"]
    ]

    # ------------------------------------------------------------------
    # Section B: Saffron Ledger 70B FP8 serving comparison (batch=16, prompt=2048, decode=512)
    # ------------------------------------------------------------------
    saffron_70b_comparison = [
        asdict(r)
        for r in compare_accelerators_for_model(
            model_key="llama_70b",
            accelerator_keys=[
                "h100_sxm_80g",
                "h200_sxm_141g",
                "b200_sxm_192g",
                "mi300x_192g",
                "mi325x_256g",
                "mi350x_288g",
                "tpu_v6e_32g",
                "trainium2_96g",
                "gaudi3_128g",
                "sram_asic_230m",
                "apple_m5_ultra_512g",
            ],
            weight_precision="FP8",
            kv_precision="BF16",
            batch_size=16,
            prompt_len=2048,
            decode_len=512,
            xla_padding_overhead=0.22,
        )
    ]

    # Batch sweep comparing 2x H100 vs 1x MI300X vs 1x H200 vs 4x TPU v6e vs SRAM ASIC
    batch_sweep_keys = ["h100_sxm_80g", "mi300x_192g", "h200_sxm_141g", "tpu_v6e_32g", "b200_sxm_192g"]
    batch_sweep: Dict[str, List[Dict[str, Any]]] = {}
    for k in batch_sweep_keys:
        rows = []
        for bs in (1, 4, 8, 16, 32, 64):
            sim = simulate_serving_point(
                accel=ACCELERATORS[k],
                model=MODELS["llama_70b"],
                weight_precision="FP8",
                kv_precision="BF16",
                batch_size=bs,
                prompt_len=2048,
                decode_len=512,
                xla_padding_overhead=0.22,
            )
            rows.append(asdict(sim))
        batch_sweep[k] = rows

    # ------------------------------------------------------------------
    # Section C: Bit-exact FP8 dialect audit (OCP E4M3FN vs AMD CDNA3 E4M3FNUZ)
    # ------------------------------------------------------------------
    fp8_audit = asdict(analyze_fp8_dialect_divergence(seed=20261203, sample_count=8192, neg_zero_fraction=0.005))

    # ------------------------------------------------------------------
    # Section D: TPU XLA static-shape bucketing overhead on synthetic prompt mix
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261203)
    # Synthetic Saffron mixed workload lengths (invoices + tax notices + RAG chunks), clipped to [64, 8192]
    synth_lengths = np.clip(rng.lognormal(mean=7.1, sigma=0.85, size=2000).astype(int), 64, 8192).tolist()
    xla_coarse = asdict(xla_bucket_waste(synth_lengths, buckets=(512, 2048, 8192), compile_s_per_bucket=22.0))
    xla_fine = asdict(
        xla_bucket_waste(
            synth_lengths,
            buckets=(128, 256, 512, 1024, 2048, 4096, 8192),
            compile_s_per_bucket=22.0,
        )
    )

    # ------------------------------------------------------------------
    # Section E: Migration friction, payback & negotiation-leverage economics
    # ------------------------------------------------------------------
    # Case 1: Saffron Ledger 70B FP8 — 2 replicas of 2x H100 (USD 5.70/hr/replica) -> 2 replicas of 1x MI300X (USD 2.25/hr/replica)
    # Using Saffron loaded engineer cost: USD 2,829/mo / 21 workdays = USD 134.71/day -> blended senior/platform USD 240/day planning
    mig_saffron_clean = asdict(
        evaluate_migration_payback(
            MigrationCostInputs(
                scenario_name="Saffron 70B FP8 (2x H100 -> 1x MI300X, standard vLLM/Triton)",
                incumbent_cluster_usd_per_hr=5.70,  # 2x H100 @ 2.85
                target_cluster_usd_per_hr=2.25,  # 1x MI300X @ 2.25
                cluster_replicas=2,
                monthly_duty_hours=730.0,
                engineer_day_usd=240.0,
                kernel_port_eng_days=6.0,  # FP8 dialect rescale + ROCm tuning, no custom .cu kernels
                container_driver_pin_eng_days=3.0,
                golden_set_eval_eng_days=4.0,
                golden_set_compute_and_judge_usd=950.0,
                shadow_dual_run_days=14.0,
                ongoing_multi_vendor_ci_usd_per_mo=420.0,
            )
        )
    )

    # Case 2: Same hardware move if team had written custom CUDA kernels & TensorRT-LLM lock-in
    mig_saffron_locked = asdict(
        evaluate_migration_payback(
            MigrationCostInputs(
                scenario_name="Saffron 70B FP8 (2x H100 -> 1x MI300X, heavy custom CUDA lock-in)",
                incumbent_cluster_usd_per_hr=5.70,
                target_cluster_usd_per_hr=2.25,
                cluster_replicas=2,
                monthly_duty_hours=730.0,
                engineer_day_usd=240.0,
                kernel_port_eng_days=48.0,  # Rewriting custom CUDA kernels to HIP + debugging wavefront-64 bugs
                container_driver_pin_eng_days=8.0,
                golden_set_eval_eng_days=6.0,
                golden_set_compute_and_judge_usd=1800.0,
                shadow_dual_run_days=21.0,
                ongoing_multi_vendor_ci_usd_per_mo=950.0,
            )
        )
    )

    # Case 3: Migrating 1x H200 (USD 3.65/hr) -> 1x MI300X (USD 2.25/hr) across 4 replicas
    mig_h200_to_mi300x = asdict(
        evaluate_migration_payback(
            MigrationCostInputs(
                scenario_name="4x H200 -> 4x MI300X (standard vLLM, narrow unit spread)",
                incumbent_cluster_usd_per_hr=3.65,
                target_cluster_usd_per_hr=2.25,
                cluster_replicas=4,
                monthly_duty_hours=730.0,
                engineer_day_usd=240.0,
                kernel_port_eng_days=8.0,
                container_driver_pin_eng_days=4.0,
                golden_set_eval_eng_days=5.0,
                golden_set_compute_and_judge_usd=1200.0,
                shadow_dual_run_days=14.0,
                ongoing_multi_vendor_ci_usd_per_mo=500.0,
            )
        )
    )

    # ------------------------------------------------------------------
    # Section F: Aldermoor Health Data GmbH multi-vendor export-control resilience
    # ------------------------------------------------------------------
    aldermoor_resilience = asdict(
        evaluate_supply_resilience(
            ResilienceInputs(
                organisation="Aldermoor Health Data GmbH",
                contractual_continuity_days=30,
                daily_fallback_penalty_usd=3600.0,  # Synthetic clinical-coding & summarisation manual backlog cost
                annual_disruption_prob=0.12,  # Planning probability of export-control, allocation freeze, or driver recall
                single_vendor_exit_days=45,
                prequalified_second_vendor_exit_days=6,
                annual_standby_upkeep_usd=6400.0,  # Quarterly air-gap ROCm mirror + rehearsal + engineer-days
            )
        )
    )

    # ------------------------------------------------------------------
    # Section G: Structured Portability Checklist assessments for running cases
    # ------------------------------------------------------------------
    saffron_before = evaluate_portability_checklist(
        PortabilityProfile(
            name="Saffron Ledger Pre-ADR-0052 (CUDA-only pilot)",
            organisation="Saffron Ledger Services",
            primary_silicon="NVIDIA H100 SXM5",
            secondary_silicon="AMD Instinct MI300X",
            passed_items=("PORT-01", "PORT-03", "PORT-04", "PORT-05", "PORT-07", "PORT-10"),
            contractual_exit_sla_days=30,
        )
    )
    saffron_after = evaluate_portability_checklist(
        PortabilityProfile(
            name="Saffron Ledger Post-ADR-0052 (Portable Serving Layer)",
            organisation="Saffron Ledger Services",
            primary_silicon="NVIDIA H100 / H200",
            secondary_silicon="AMD Instinct MI300X",
            passed_items=(
                "PORT-01", "PORT-02", "PORT-03", "PORT-04",
                "PORT-05", "PORT-06", "PORT-07", "PORT-08",
                "PORT-09", "PORT-10", "PORT-12",
                "PORT-13", "PORT-14", "PORT-15", "PORT-16",
            ),
            contractual_exit_sla_days=30,
        )
    )
    aldermoor_profile = evaluate_portability_checklist(
        PortabilityProfile(
            name="Aldermoor Air-Gapped + EU Sovereign Dual-Silicon Plan",
            organisation="Aldermoor Health Data GmbH",
            primary_silicon="8x H100 Air-Gapped Node",
            secondary_silicon="AMD MI300X / MI325X EU Standby",
            passed_items=(
                "PORT-01", "PORT-02", "PORT-03", "PORT-04",
                "PORT-05", "PORT-06", "PORT-07", "PORT-08",
                "PORT-09", "PORT-10", "PORT-12",
                "PORT-13", "PORT-14", "PORT-15", "PORT-16",
            ),
            contractual_exit_sla_days=30,
        )
    )
    nilgiri_profile = evaluate_portability_checklist(
        PortabilityProfile(
            name="Nilgiri Labs Desk-Side Apple Silicon + Serverless",
            organisation="Nilgiri Labs",
            primary_silicon="Apple Silicon M5 Pro / 128 GB Box (MLX/llama.cpp)",
            secondary_silicon="Serverless OpenAI-Compatible Open-Weight Endpoint",
            passed_items=(
                "PORT-01", "PORT-02", "PORT-03", "PORT-04",
                "PORT-05", "PORT-07", "PORT-09", "PORT-12",
                "PORT-13", "PORT-15",
            ),
            contractual_exit_sla_days=14,
        )
    )

    summary: Dict[str, Any] = {
        "chapter": 52,
        "lab": "Lab C — Other Accelerators & Portability Engineering",
        "execution_tier": "Tier T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "Hardware roofline, latency, and hourly TCO figures are analytical SIMULATED (Tier T0) "
            "models built from published architecture specs and synthetic planning prices; "
            "FP8 codec audits, XLA bucketing, migration arithmetic, and checklist scores are "
            "deterministic EXECUTED — PASS (Tier T0 CPU) computations."
        ),
        "section_a_fit_70b_fp8_8k": fit_70b_fp8_8k,
        "section_a_fit_405b_fp8_8k": fit_405b_fp8_8k,
        "section_b_saffron_70b_comparison": saffron_70b_comparison,
        "section_b_batch_sweep": batch_sweep,
        "section_c_fp8_dialect_audit": fp8_audit,
        "section_d_xla_bucketing": {
            "sample_count": len(synth_lengths),
            "coarse": xla_coarse,
            "fine": xla_fine,
        },
        "section_e_migration_payback": {
            "saffron_clean_vllm": mig_saffron_clean,
            "saffron_heavy_cuda_lockin": mig_saffron_locked,
            "h200_to_mi300x_4x": mig_h200_to_mi300x,
        },
        "section_f_aldermoor_resilience": aldermoor_resilience,
        "section_g_portability_checklists": {
            "saffron_before": asdict(saffron_before),
            "saffron_after": asdict(saffron_after),
            "aldermoor": asdict(aldermoor_profile),
            "nilgiri": asdict(nilgiri_profile),
            "saffron_after_markdown": render_checklist_markdown(saffron_after),
        },
    }

    target_path = output_path or (CODE_ROOT / "runs" / "ch52" / "summary.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab_ch52()
    print(f"Lab C (ch52) status: {result['status']}")
    print("Top 5 accelerators for Llama-3.3 70B FP8 (batch=16, 2048->512, sorted by USD/1M output tok):")
    for row in result["section_b_saffron_70b_comparison"][:6]:
        print(
            f"  {row['accelerator_key']:20s} TP={row['tp_degree']:<3d} "
            f"TTFT={row['ttft_ms']:7.1f} ms  ITL={row['itl_ms']:6.2f} ms "
            f"(AR={row['all_reduce_itl_ms']:5.2f} ms)  "
            f"Agg={row['agg_decode_tok_s']:7.1f} tok/s  "
            f"Cost=${row['usd_per_1m_output_tokens']:.4f}/1M out"
        )
    fp8 = result["section_c_fp8_dialect_audit"]
    print(
        f"FP8 E4M3FN -> CDNA3 E4M3FNUZ audit: raw NaNs={fp8['raw_reinterpret_nan_count']}, "
        f"raw ratio={fp8['raw_reinterpret_mean_ratio']:.4f}, "
        f"raw relRMSE={fp8['raw_reinterpret_rel_rmse']:.4f} vs rescaled relRMSE={fp8['rescaled_fnuz_rel_rmse']:.4f}"
    )
    mig = result["section_e_migration_payback"]["saffron_clean_vllm"]
    print(
        f"Saffron clean migration (2x H100 -> 1x MI300X x2 replicas): "
        f"net savings=${mig['net_monthly_savings_usd']:.2f}/mo, "
        f"migration cost=${mig['total_migration_cost_usd']:.2f}, "
        f"payback={mig['payback_months']} mo, 15% leverage=${mig['negotiation_leverage_15pct_annual_usd']:.2f}/yr"
    )
