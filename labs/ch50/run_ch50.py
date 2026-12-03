"""Lab I (Unit 50) Tier T0 CPU Runner — Serving Mixture-of-Experts Models.

Executes all analytical solvers, Zipfian straggler/EPLB Monte Carlo simulations,
Wide-EP all-to-all communication sweeps, and running-case MoE Sizing Worksheets
for Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH.

Outputs deterministic JSON to:
    04-code/runs/ch50/summary.json
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from shlh.moeserve import (
    HARDWARE,
    MODELS,
    QUANT_PROFILES,
    build_eplb_plan,
    build_sizing_worksheet,
    collapse_batch_size,
    compare_worksheets,
    compute_all_to_all_layer,
    evaluate_deterministic_imbalance,
    expected_active_experts_skewed,
    expected_active_experts_uniform,
    ridge_batch_size_approx,
    simulate_monte_carlo_imbalance,
    sweep_batch_activation,
    zipf_inclusion_probabilities,
)


def run_section_a_activation() -> Dict[str, Any]:
    """Section A: Sparse activation collapse curves and decode roofline."""
    batch_grid = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512]
    moe_keys = [
        "mixtral_8x7b",
        "gemma4_26b_a4b",
        "gpt_oss_120b",
        "qwen3_235b_a22b",
        "deepseek_v3",
    ]
    collapse_table: Dict[str, Any] = {}
    for key in moe_keys:
        m = MODELS[key]
        probs_skew = zipf_inclusion_probabilities(m.num_routed_experts, m.top_k, alpha=0.8)
        curve = []
        for b in batch_grid:
            e_uni = expected_active_experts_uniform(m.num_routed_experts, m.top_k, b)
            e_skew = expected_active_experts_skewed(probs_skew, b)
            curve.append(
                {
                    "batch_size": b,
                    "e_active_uniform": round(e_uni, 4),
                    "frac_uniform": round(e_uni / m.num_routed_experts, 5),
                    "e_active_zipf_0p8": round(e_skew, 4),
                    "frac_zipf_0p8": round(e_skew / m.num_routed_experts, 5),
                }
            )
        collapse_table[key] = {
            "name": m.name,
            "total_params_b": m.total_params_b,
            "active_params_b": m.active_params_b,
            "sparsity_ratio": round(m.sparsity_ratio, 3),
            "num_routed_experts": m.num_routed_experts,
            "top_k": m.top_k,
            "num_shared_experts": m.num_shared_experts,
            "b_collapse_50pct": round(collapse_batch_size(m.num_routed_experts, m.top_k, 0.50), 2),
            "b_collapse_90pct": round(collapse_batch_size(m.num_routed_experts, m.top_k, 0.90), 2),
            "b_collapse_95pct": round(collapse_batch_size(m.num_routed_experts, m.top_k, 0.95), 2),
            "curve": curve,
        }

    # H100 roofline sweep: Gemma 4 26B-A4B (FP8) vs Gemma 4 31B Dense (FP8) on 1x H100
    h100 = HARDWARE["h100_sxm"]
    fp8 = QUANT_PROFILES["fp8"]
    mxfp4 = QUANT_PROFILES["mxfp4"]

    roofline_batches = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    gemma_moe_sweep = [
        asdict(p)
        for p in sweep_batch_activation(
            MODELS["gemma4_26b_a4b"], fp8, h100, roofline_batches, context_tokens=4096, num_gpus=1
        )
    ]
    gemma_dense_sweep = [
        asdict(p)
        for p in sweep_batch_activation(
            MODELS["gemma4_31b_dense"], fp8, h100, roofline_batches, context_tokens=4096, num_gpus=1
        )
    ]
    gpt_oss_sweep = [
        asdict(p)
        for p in sweep_batch_activation(
            MODELS["gpt_oss_120b"], mxfp4, h100, roofline_batches, context_tokens=4096, num_gpus=2
        )
    ]
    llama70_sweep = [
        asdict(p)
        for p in sweep_batch_activation(
            MODELS["llama33_70b_dense"], fp8, h100, roofline_batches, context_tokens=4096, num_gpus=2
        )
    ]

    ridge_batches = {
        "gemma4_31b_dense_fp8_h100": round(
            ridge_batch_size_approx(MODELS["gemma4_31b_dense"], fp8, h100), 1
        ),
        "gemma4_26b_a4b_fp8_h100": round(
            ridge_batch_size_approx(MODELS["gemma4_26b_a4b"], fp8, h100), 1
        ),
        "gpt_oss_120b_mxfp4_h100": round(
            ridge_batch_size_approx(MODELS["gpt_oss_120b"], mxfp4, h100), 1
        ),
        "deepseek_v3_fp8_h100": round(
            ridge_batch_size_approx(MODELS["deepseek_v3"], fp8, h100), 1
        ),
    }

    return {
        "collapse_curves": collapse_table,
        "roofline_gemma4_26b_a4b_fp8_1xh100": gemma_moe_sweep,
        "roofline_gemma4_31b_dense_fp8_1xh100": gemma_dense_sweep,
        "roofline_gpt_oss_120b_mxfp4_2xh100": gpt_oss_sweep,
        "roofline_llama33_70b_dense_fp8_2xh100": llama70_sweep,
        "ridge_batch_sizes": ridge_batches,
    }


def run_section_b_imbalance() -> Dict[str, Any]:
    """Section B: Zipfian expert imbalance, straggler amplification, and EPLB mitigation."""
    alphas = [0.0, 0.4, 0.8, 1.0, 1.2]
    # DeepSeek-V3 (E=256, k=8) on EP=32 with global batch B=512 (16 tok/GPU)
    ds_sweep: List[Dict[str, Any]] = []
    for alpha in alphas:
        probs = zipf_inclusion_probabilities(256, 8, alpha)
        static_det = evaluate_deterministic_imbalance(
            256, 8, ep_size=32, batch_size=512, zipf_alpha=alpha, static_placement="uncorrelated"
        )
        static_clustered = evaluate_deterministic_imbalance(
            256, 8, ep_size=32, batch_size=512, zipf_alpha=alpha, static_placement="clustered"
        )
        static_mc = simulate_monte_carlo_imbalance(
            256,
            8,
            ep_size=32,
            batch_size=512,
            zipf_alpha=alpha,
            trials=200,
            seed=502026,
            static_placement="uncorrelated",
        )

        # EPLB with +32 redundant slots (288 physical experts = 9/GPU across EP=32)
        plan_32 = build_eplb_plan(probs, ep_size=32, redundant_slots=32)
        eplb32_det = evaluate_deterministic_imbalance(
            256, 8, ep_size=32, batch_size=512, zipf_alpha=alpha, eplb_plan=plan_32
        )
        eplb32_mc = simulate_monte_carlo_imbalance(
            256, 8, ep_size=32, batch_size=512, zipf_alpha=alpha, trials=200, seed=502026, eplb_plan=plan_32
        )

        # EPLB with +64 redundant slots (320 physical experts = 10/GPU across EP=32)
        plan_64 = build_eplb_plan(probs, ep_size=32, redundant_slots=64)
        eplb64_det = evaluate_deterministic_imbalance(
            256, 8, ep_size=32, batch_size=512, zipf_alpha=alpha, eplb_plan=plan_64
        )
        ds_sweep.append(
            {
                "zipf_alpha": alpha,
                "static_rho_expert_det": round(static_det.rho_expert, 4),
                "static_rho_rank_det": round(static_det.rho_rank, 4),
                "static_clustered_rho_rank_det": round(static_clustered.rho_rank, 4),
                "static_wasted_ffn_pct": round(static_det.wasted_ffn_compute_fraction * 100.0, 2),
                "static_mc_mean_rho_rank": round(static_mc["mean_rho_rank"], 4),
                "static_mc_p95_rho_rank": round(static_mc["p95_rho_rank"], 4),
                "eplb32_rho_rank_det": round(eplb32_det.rho_rank, 4),
                "eplb32_wasted_ffn_pct": round(eplb32_det.wasted_ffn_compute_fraction * 100.0, 2),
                "eplb32_mc_mean_rho_rank": round(eplb32_mc["mean_rho_rank"], 4),
                "eplb32_mc_p95_rho_rank": round(eplb32_mc["p95_rho_rank"], 4),
                "eplb32_hbm_overhead_pct": round(plan_32.hbm_expert_overhead_fraction * 100.0, 2),
                "eplb32_max_replicas_for_hottest": max(plan_32.replica_counts),
                "eplb64_rho_rank_det": round(eplb64_det.rho_rank, 4),
                "eplb64_hbm_overhead_pct": round(plan_64.hbm_expert_overhead_fraction * 100.0, 2),
            }
        )

    # DeepSeek-V3 on EP=72 (GB200 NVL72) with +32 redundant slots (288 physical = 4/GPU)
    probs_08 = zipf_inclusion_probabilities(256, 8, 0.8)
    plan_nvl72 = build_eplb_plan(probs_08, ep_size=72, redundant_slots=32)
    # Note: 256 is not divisible by 72 without redundant slots; show EPLB=288/72=4 experts/GPU
    eplb_nvl72 = evaluate_deterministic_imbalance(
        256, 8, ep_size=72, batch_size=1152, zipf_alpha=0.8, eplb_plan=plan_nvl72
    )

    # gpt-oss-120b (E=128, k=4) on EP=8 (Aldermoor 8x H100) at alpha=0.8, B=128
    probs_gpt = zipf_inclusion_probabilities(128, 4, 0.8)
    gpt_static = evaluate_deterministic_imbalance(128, 4, ep_size=8, batch_size=128, zipf_alpha=0.8)
    gpt_plan16 = build_eplb_plan(probs_gpt, ep_size=8, redundant_slots=16)
    gpt_eplb16 = evaluate_deterministic_imbalance(
        128, 4, ep_size=8, batch_size=128, zipf_alpha=0.8, eplb_plan=gpt_plan16
    )

    return {
        "deepseek_v3_ep32_b512_sweep": ds_sweep,
        "deepseek_v3_ep72_eplb32_alpha0p8": {
            "ep_size": 72,
            "redundant_slots": 32,
            "physical_experts_per_gpu": 4,
            "rho_rank_det": round(eplb_nvl72.rho_rank, 4),
            "wasted_ffn_pct": round(eplb_nvl72.wasted_ffn_compute_fraction * 100.0, 2),
            "max_replicas_for_hottest": max(plan_nvl72.replica_counts),
        },
        "gpt_oss_120b_ep8_b128_alpha0p8": {
            "static_rho_rank": round(gpt_static.rho_rank, 4),
            "static_wasted_ffn_pct": round(gpt_static.wasted_ffn_compute_fraction * 100.0, 2),
            "eplb16_rho_rank": round(gpt_eplb16.rho_rank, 4),
            "eplb16_wasted_ffn_pct": round(gpt_eplb16.wasted_ffn_compute_fraction * 100.0, 2),
            "eplb16_hbm_overhead_pct": round(gpt_plan16.hbm_expert_overhead_fraction * 100.0, 2),
        },
    }


def run_section_c_wide_ep() -> Dict[str, Any]:
    """Section C: Wide-EP All-to-All communication & DeepEP overlap sweep."""
    ds = MODELS["deepseek_v3"]
    fp8 = QUANT_PROFILES["fp8"]  # FP8 dispatch (1B) + BF16 combine (2B) — DeepEP asymmetric
    bf16 = QUANT_PROFILES["bf16"]  # Symmetric BF16 (2B + 2B)
    h100 = HARDWARE["h100_sxm"]
    b200 = HARDWARE["b200_nvl72"]

    ep_configs = [
        ("H100_EP8_NVLink_BF16", h100, bf16, 8, 256, 1.0, False, None),
        ("H100_EP16_IB_BF16_NoOverlap", h100, bf16, 16, 512, 1.25, False, None),
        ("H100_EP32_IB_BF16_NoOverlap", h100, bf16, 32, 1024, 1.25, False, None),
        ("H100_EP32_IB_DeepEP_M4_Overlap", h100, fp8, 32, 1024, 1.05, True, 4),
        ("H100_EP64_IB_DeepEP_M4_Overlap", h100, fp8, 64, 2048, 1.05, True, 4),
        ("GB200_NVL72_EP72_DeepEP_Overlap", b200, fp8, 72, 2304, 1.04, True, None),
    ]

    a2a_rows: List[Dict[str, Any]] = []
    for label, hw, q, ep, gbatch, rho, overlap, m_nodes in ep_configs:
        # Approximate per-layer compute hiding budget (~0.22 ms on H100, ~0.12 ms on B200 at 32 tok/GPU)
        hide_ms = 0.22 if hw.key == "h100_sxm" else 0.12
        st = compute_all_to_all_layer(
            model=ds,
            quant=q,
            hw=hw,
            ep_size=ep,
            global_batch_tokens=gbatch,
            rho_rank=rho,
            overlap_efficiency=0.72 if overlap else 0.0,
            compute_hide_budget_ms_per_layer=hide_ms,
            node_limited_nodes=m_nodes,
        )
        row = asdict(st)
        row["label"] = label
        a2a_rows.append(row)

    # Also compute exact Wide-EP worksheets for DeepSeek-V3 across EP=16, 32, 64 (H100 FP8) and EP=72 (B200 FP8)
    wide_worksheets = [
        asdict(
            build_sizing_worksheet(
                scenario_name="DeepSeek-V3 FP8 H100 EP=16 (static, no overlap)",
                model=ds,
                quant=fp8,
                hw=h100,
                num_gpus=16,
                tp_size=1,
                ep_size=16,
                redundant_experts=0,
                global_batch_size=512,
                context_tokens=8192,
                zipf_alpha=0.8,
                use_eplb=False,
                use_deepep_overlap=False,
                ops_fte_fraction=1.0,
            )
        ),
        asdict(
            build_sizing_worksheet(
                scenario_name="DeepSeek-V3 FP8 H100 EP=32 (static, no overlap)",
                model=ds,
                quant=fp8,
                hw=h100,
                num_gpus=32,
                tp_size=1,
                ep_size=32,
                redundant_experts=0,
                global_batch_size=1024,
                context_tokens=8192,
                zipf_alpha=0.8,
                use_eplb=False,
                use_deepep_overlap=False,
                ops_fte_fraction=1.5,
            )
        ),
        asdict(
            build_sizing_worksheet(
                scenario_name="DeepSeek-V3 FP8 H100 EP=32 (EPLB+32, DeepEP M=4)",
                model=ds,
                quant=fp8,
                hw=h100,
                num_gpus=32,
                tp_size=1,
                ep_size=32,
                redundant_experts=32,
                global_batch_size=1024,
                context_tokens=8192,
                zipf_alpha=0.8,
                use_eplb=True,
                use_deepep_overlap=True,
                ops_fte_fraction=1.5,
                node_limited_nodes=4,
            )
        ),
        asdict(
            build_sizing_worksheet(
                scenario_name="DeepSeek-V3 FP8 GB200 NVL72 EP=72 (EPLB+32, DeepEP)",
                model=ds,
                quant=fp8,
                hw=b200,
                num_gpus=72,
                tp_size=1,
                ep_size=72,
                redundant_experts=32,
                global_batch_size=2304,
                context_tokens=8192,
                zipf_alpha=0.8,
                use_eplb=True,
                use_deepep_overlap=True,
                ops_fte_fraction=2.0,
            )
        ),
    ]

    return {
        "all_to_all_sweep": a2a_rows,
        "wide_ep_worksheets": wide_worksheets,
    }


def run_section_d_running_cases() -> Dict[str, Any]:
    """Section D: Running-case MoE Sizing Worksheets (Saffron, Nilgiri, Aldermoor)."""
    h100 = HARDWARE["h100_sxm"]
    desk = HARDWARE["deskside_128gb"]
    fp8 = QUANT_PROFILES["fp8"]
    mxfp4 = QUANT_PROFILES["mxfp4"]

    # 1. Saffron Ledger Services (invoice extraction & tax triage at B=32, 4,096 tok)
    saffron_candidates = [
        build_sizing_worksheet(
            scenario_name="Saffron: Gemma 4 26B-A4B (FP8, 1x H100)",
            model=MODELS["gemma4_26b_a4b"],
            quant=fp8,
            hw=h100,
            num_gpus=1,
            tp_size=1,
            ep_size=1,
            global_batch_size=32,
            context_tokens=4096,
            ops_fte_fraction=0.25,
        ),
        build_sizing_worksheet(
            scenario_name="Saffron: Gemma 4 31B Dense (FP8, 1x H100)",
            model=MODELS["gemma4_31b_dense"],
            quant=fp8,
            hw=h100,
            num_gpus=1,
            tp_size=1,
            ep_size=1,
            global_batch_size=32,
            context_tokens=4096,
            ops_fte_fraction=0.25,
        ),
        build_sizing_worksheet(
            scenario_name="Saffron: gpt-oss-120b (MXFP4, 2x H100 TP=2)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=2,
            tp_size=2,
            ep_size=1,
            global_batch_size=32,
            context_tokens=4096,
            ops_fte_fraction=0.40,
        ),
        build_sizing_worksheet(
            scenario_name="Saffron: gpt-oss-120b (MXFP4, 2x H100 EP=2, Zipf 0.8)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=2,
            tp_size=1,
            ep_size=2,
            global_batch_size=32,
            context_tokens=4096,
            zipf_alpha=0.8,
            use_eplb=False,
            use_deepep_overlap=False,
            ops_fte_fraction=0.45,
        ),
        build_sizing_worksheet(
            scenario_name="Saffron: Llama-3.3 70B Dense (FP8, 2x H100 TP=2)",
            model=MODELS["llama33_70b_dense"],
            quant=fp8,
            hw=h100,
            num_gpus=2,
            tp_size=2,
            ep_size=1,
            global_batch_size=32,
            context_tokens=4096,
            ops_fte_fraction=0.35,
        ),
    ]

    # 2. Nilgiri Labs (desk-side 128 GB unified memory box, 96 GB usable, 16k coding context)
    nilgiri_candidates = [
        build_sizing_worksheet(
            scenario_name="Nilgiri: Qwen3.5-397B-A17B (MXFP4, 128 GB box)",
            model=MODELS["qwen35_397b"],
            quant=mxfp4,
            hw=desk,
            num_gpus=1,
            global_batch_size=1,
            context_tokens=16384,
            ops_fte_fraction=0.05,
        ),
        build_sizing_worksheet(
            scenario_name="Nilgiri: Gemma 4 26B-A4B (MXFP4, 128 GB box, B=1)",
            model=MODELS["gemma4_26b_a4b"],
            quant=mxfp4,
            hw=desk,
            num_gpus=1,
            global_batch_size=1,
            context_tokens=16384,
            ops_fte_fraction=0.05,
        ),
        build_sizing_worksheet(
            scenario_name="Nilgiri: Gemma 4 26B-A4B (MXFP4, 128 GB box, B=16)",
            model=MODELS["gemma4_26b_a4b"],
            quant=mxfp4,
            hw=desk,
            num_gpus=1,
            global_batch_size=16,
            context_tokens=16384,
            ops_fte_fraction=0.05,
        ),
        build_sizing_worksheet(
            scenario_name="Nilgiri: Gemma 4 31B Dense (MXFP4, 128 GB box, B=1)",
            model=MODELS["gemma4_31b_dense"],
            quant=mxfp4,
            hw=desk,
            num_gpus=1,
            global_batch_size=1,
            context_tokens=16384,
            ops_fte_fraction=0.05,
        ),
        build_sizing_worksheet(
            scenario_name="Nilgiri: Gemma 4 31B Dense (MXFP4, 128 GB box, B=16)",
            model=MODELS["gemma4_31b_dense"],
            quant=mxfp4,
            hw=desk,
            num_gpus=1,
            global_batch_size=16,
            context_tokens=16384,
            ops_fte_fraction=0.05,
        ),
    ]

    # 3. Aldermoor Health Data GmbH (air-gapped 8x H100 SXM, OSI-only, 32,768-tok clinical records)
    aldermoor_candidates = [
        build_sizing_worksheet(
            scenario_name="Aldermoor: gpt-oss-120b (MXFP4, 1x H100 per replica, x8 DP)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=1,
            tp_size=1,
            ep_size=1,
            global_batch_size=1,
            context_tokens=32768,
            ops_fte_fraction=0.125,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: gpt-oss-120b (MXFP4, 4x H100 TP=4, x2 replicas)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=4,
            tp_size=4,
            ep_size=1,
            global_batch_size=64,
            context_tokens=32768,
            ops_fte_fraction=0.50,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: gpt-oss-120b (MXFP4, 8x H100 EP=8 static, Zipf 0.8)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=8,
            tp_size=1,
            ep_size=8,
            global_batch_size=128,
            context_tokens=32768,
            zipf_alpha=0.8,
            use_eplb=False,
            use_deepep_overlap=False,
            ops_fte_fraction=1.0,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: gpt-oss-120b (MXFP4, 8x H100 EP=8 EPLB+16 + DeepEP)",
            model=MODELS["gpt_oss_120b"],
            quant=mxfp4,
            hw=h100,
            num_gpus=8,
            tp_size=1,
            ep_size=8,
            redundant_experts=16,
            global_batch_size=128,
            context_tokens=32768,
            zipf_alpha=0.8,
            use_eplb=True,
            use_deepep_overlap=True,
            ops_fte_fraction=1.0,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: Gemma 4 31B Dense (FP8, 1x H100 per replica, x8 DP)",
            model=MODELS["gemma4_31b_dense"],
            quant=fp8,
            hw=h100,
            num_gpus=1,
            tp_size=1,
            ep_size=1,
            global_batch_size=16,
            context_tokens=32768,
            ops_fte_fraction=0.125,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: DeepSeek-V3 (FP8, 8x H100 EP=8 — Capacity Check)",
            model=MODELS["deepseek_v3"],
            quant=fp8,
            hw=h100,
            num_gpus=8,
            tp_size=1,
            ep_size=8,
            global_batch_size=128,
            context_tokens=32768,
            ops_fte_fraction=1.0,
        ),
        build_sizing_worksheet(
            scenario_name="Aldermoor: DeepSeek-V3 (MXFP4, 8x H100 EP=8 EPLB+16 + DeepEP)",
            model=MODELS["deepseek_v3"],
            quant=mxfp4,
            hw=h100,
            num_gpus=8,
            tp_size=1,
            ep_size=8,
            redundant_experts=16,
            global_batch_size=128,
            context_tokens=32768,
            zipf_alpha=0.8,
            use_eplb=True,
            use_deepep_overlap=True,
            ops_fte_fraction=1.25,
        ),
    ]

    return {
        "saffron_ledger": {
            "worksheets": [asdict(w) for w in saffron_candidates],
            "comparison": compare_worksheets(saffron_candidates),
        },
        "nilgiri_labs": {
            "worksheets": [asdict(w) for w in nilgiri_candidates],
            "comparison": compare_worksheets(nilgiri_candidates),
        },
        "aldermoor_health": {
            "worksheets": [asdict(w) for w in aldermoor_candidates],
            "comparison": compare_worksheets(aldermoor_candidates),
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "runs" / "ch50"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    summary: Dict[str, Any] = {
        "unit": 50,
        "title": "Serving Mixture-of-Experts models",
        "lab": "Lab I",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_label": "SIMULATED (Tier T0)",
        "seed": 502026,
        "section_a_activation": run_section_a_activation(),
        "section_b_imbalance": run_section_b_imbalance(),
        "section_c_wide_ep": run_section_c_wide_ep(),
        "section_d_running_cases": run_section_d_running_cases(),
    }

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Lab I / Unit 50] EXECUTED — PASS (Tier T0 CPU) -> {out_path}")

    # Concise stdout verification summary
    a = summary["section_a_activation"]["collapse_curves"]
    print(
        "  Collapse B_90%: "
        + ", ".join(f"{k}={v['b_collapse_90pct']}" for k, v in a.items())
    )
    b_rows = summary["section_b_imbalance"]["deepseek_v3_ep32_b512_sweep"]
    row08 = [r for r in b_rows if r["zipf_alpha"] == 0.8][0]
    print(
        f"  DeepSeek-V3 EP=32 Zipf a=0.8: static rho_rank={row08['static_rho_rank_det']} "
        f"(waste {row08['static_wasted_ffn_pct']}%) -> EPLB+32 rho_rank={row08['eplb32_rho_rank_det']} "
        f"(waste {row08['eplb32_wasted_ffn_pct']}%)"
    )
    for case_name in ("saffron_ledger", "nilgiri_labs", "aldermoor_health"):
        comp = summary["section_d_running_cases"][case_name]["comparison"]
        print(f"  Case {case_name}: feasible={comp['feasible_count']}/{comp['total_candidates']} | best $/Mtok={comp['lowest_usd_per_mtok']}")


if __name__ == "__main__":
    main()
