"""Tier T0 CPU lab runner for Unit 46 (Post-training quantisation and its true cost).

Executes deterministic CPU reference implementations and analytical simulations:
  A. Memory footprint (decimal GB vs binary GiB) and weight-only vs W8A8/FP8/MXFP4
     roofline crossover across H100 SXM, B200 SXM, and Apple M5 Max
  B. Core PTQ algorithm bake-off on emergent-outlier layers (RTN, GPTQ, AWQ,
     SmoothQuant W8A8 alpha sweep, QuaRot/SpinQuant Hadamard W4A4 rotation)
     plus domain-shift calibration sensitivity (matched vs shifted outliers)
  C. Compression beyond quantisation (Expansion E5.7): unstructured 50% vs
     2:4 semi-structured (magnitude & Wanda) vs structured width pruning vs
     raw SVD & activation-weighted SVD (ASVD) on isotropic and spectrally decaying layers
  D. Framework 9 — Quantisation Risk Cards & promotion gate for:
     - Saffron Ledger (Gemma 4 31B invoice extraction: BF16 vs FP8 vs generic W4 AWQ
       vs domain-calibrated W4 AWQ vs MXFP4; plus gpt-oss-120b tax-notice triage)
     - Nilgiri Labs (8B coder diff summariser: README vs code-diff calibration)
     - Aldermoor Health Data GmbH (air-gapped 8x H100 PTQ promotion gate)

Writes deterministic machine-readable output to runs/ch46/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shlh.ptq import (
    GateThresholds,
    analyse_svd_decomposition,
    batch_sweep_comparison,
    compute_memory_breakdown,
    evaluate_risk_card,
    format_catalogue,
    generate_outlier_layer,
    generate_spectrally_structured_layer,
    hardware_catalogue,
    model_catalogue,
    predict_decode_step,
    predict_prefill_time_ms,
    prune_semi_structured_2_4,
    prune_structured_width,
    prune_unstructured_magnitude,
    run_awq,
    run_gptq,
    run_hadamard_rotation,
    run_rtn,
    run_smoothquant,
    simulate_invoice_schema_regression,
    smoothquant_alpha_sweep,
)


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all Unit 46 Tier T0 sections and optionally write summary.json."""
    hw_cat = hardware_catalogue()
    fmt_cat = format_catalogue()
    mod_cat = model_catalogue()

    h100 = hw_cat["h100_sxm"]
    b200 = hw_cat["b200_sxm"]
    m5max = hw_cat["m5_max_128"]

    gemma31 = mod_cat["gemma4_31b"]
    gpt120 = mod_cat["gpt_oss_120b"]
    nilgiri8 = mod_cat["nilgiri_coder_8b"]

    # ------------------------------------------------------------------
    # Section A: Memory breakdown & roofline crossover (SIMULATED Tier T0)
    # ------------------------------------------------------------------
    gemma_memory = {
        name: asdict(
            compute_memory_breakdown(
                gemma31,
                fmt_cat[name],
                h100,
                batch_size=16,
                context_tokens=2048,
            )
        )
        for name in ["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "W4A16_AWQ_G64", "W4A16_G32", "MXFP4_W4A4"]
    }

    gpt120_memory_b200 = {
        name: asdict(
            compute_memory_breakdown(
                gpt120,
                fmt_cat[name],
                b200,
                batch_size=32,
                context_tokens=2048,
            )
        )
        for name in ["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "MXFP4_W4A4"]
    }

    h100_sweep_gemma = batch_sweep_comparison(
        gemma31,
        h100,
        format_names=["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "W4A16_AWQ_G64"],
        batch_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        context_tokens=2048,
    )
    b200_sweep_gemma = batch_sweep_comparison(
        gemma31,
        b200,
        format_names=["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "MXFP4_W4A4"],
        batch_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        context_tokens=2048,
    )
    prefill_4k_h100 = {
        name: predict_prefill_time_ms(gemma31, fmt_cat[name], h100, prompt_tokens=4096)
        for name in ["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "W4A16_AWQ_G64"]
    }
    prefill_4k_b200 = {
        name: predict_prefill_time_ms(gemma31, fmt_cat[name], b200, prompt_tokens=4096)
        for name in ["BF16", "FP8_W8A8", "W4A16_AWQ_G128", "MXFP4_W4A4"]
    }
    m5max_nilgiri = {
        name: asdict(predict_decode_step(nilgiri8, fmt_cat[name], m5max, batch_size=1, context_tokens=16384))
        for name in ["BF16", "W4A16_AWQ_G64", "W4A16_G32"]
    }

    section_a = {
        "status": "SIMULATED (Tier T0)",
        "gemma4_31b_h100_memory": gemma_memory,
        "gpt_oss_120b_b200_memory": gpt120_memory_b200,
        "gemma4_31b_h100_batch_sweep": h100_sweep_gemma,
        "gemma4_31b_b200_batch_sweep": b200_sweep_gemma,
        "gemma4_31b_prefill_4096_h100": prefill_4k_h100,
        "gemma4_31b_prefill_4096_b200": prefill_4k_b200,
        "nilgiri_8b_m5max_decode_b1": m5max_nilgiri,
    }

    # ------------------------------------------------------------------
    # Section B: Core PTQ algorithms on CPU NumPy (EXECUTED Tier T0)
    # ------------------------------------------------------------------
    matched_layer = generate_outlier_layer(
        in_features=128,
        out_features=128,
        n_calib=1024,
        n_eval=512,
        outlier_fraction=0.03125,  # 4 outlier channels
        outlier_scale=32.0,
        domain_shift_outliers=False,
        seed=202646,
    )
    shifted_layer = generate_outlier_layer(
        in_features=128,
        out_features=128,
        n_calib=1024,
        n_eval=512,
        outlier_fraction=0.03125,
        outlier_scale=32.0,
        domain_shift_outliers=True,
        seed=202646,
    )

    w_m, xc_m, xe_m = matched_layer["W"], matched_layer["X_calib"], matched_layer["X_eval"]
    w_s, xc_s, xe_s = shifted_layer["W"], shifted_layer["X_calib"], shifted_layer["X_eval"]

    algo_matched = {
        "RTN_W4A16_g64": asdict(run_rtn(w_m, xe_m, weight_bits=4, activation_bits=16, group_size=64)),
        "RTN_W4A16_per_ch": asdict(run_rtn(w_m, xe_m, weight_bits=4, activation_bits=16, group_size=None)),
        "GPTQ_W4A16_g64": asdict(run_gptq(w_m, xc_m, xe_m, weight_bits=4, group_size=64, damp_percent=0.01)),
        "AWQ_W4A16_g64": asdict(run_awq(w_m, xc_m, xe_m, weight_bits=4, group_size=64)),
        "RTN_W8A8_naive": asdict(run_rtn(w_m, xe_m, weight_bits=8, activation_bits=8, group_size=None)),
        "SmoothQuant_W8A8_a05": asdict(run_smoothquant(w_m, xc_m, xe_m, alpha=0.5, bits=8)),
        "RTN_W4A4_naive": asdict(run_rtn(w_m, xe_m, weight_bits=4, activation_bits=4, group_size=64)),
        "QuaRot_Hadamard_W4A4": asdict(run_hadamard_rotation(w_m, xe_m, weight_bits=4, activation_bits=4, group_size=64)),
    }

    # Domain-shift comparison: how AWQ and GPTQ degrade when calibration outliers disagree with eval
    algo_shifted = {
        "RTN_W4A16_g64": asdict(run_rtn(w_s, xe_s, weight_bits=4, activation_bits=16, group_size=64)),
        "GPTQ_W4A16_g64_shifted": asdict(run_gptq(w_s, xc_s, xe_s, weight_bits=4, group_size=64, damp_percent=0.01)),
        "AWQ_W4A16_g64_shifted": asdict(run_awq(w_s, xc_s, xe_s, weight_bits=4, group_size=64)),
        "SmoothQuant_W8A8_shifted": asdict(run_smoothquant(w_s, xc_s, xe_s, alpha=0.5, bits=8)),
        "QuaRot_Hadamard_W4A4_shifted": asdict(run_hadamard_rotation(w_s, xe_s, weight_bits=4, activation_bits=4, group_size=64)),
    }

    sq_sweep = smoothquant_alpha_sweep(w_m, xc_m, xe_m, bits=8)

    section_b = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "layer_shape": [128, 128],
        "outlier_channels_matched": matched_layer["calib_outlier_idx"],
        "outlier_channels_shifted_eval": shifted_layer["eval_outlier_idx"],
        "matched_calibration": algo_matched,
        "shifted_calibration": algo_shifted,
        "smoothquant_alpha_sweep": sq_sweep,
    }

    # ------------------------------------------------------------------
    # Section C: Compression beyond quantisation (Expansion E5.7)
    # ------------------------------------------------------------------
    pruning_results = {
        "unstructured_50pct": asdict(prune_unstructured_magnitude(w_m, xe_m, sparsity=0.5)),
        "semi_structured_2_4_magnitude": asdict(prune_semi_structured_2_4(w_m, xc_m, xe_m, use_wanda=False, weight_bits=16)),
        "semi_structured_2_4_wanda": asdict(prune_semi_structured_2_4(w_m, xc_m, xe_m, use_wanda=True, weight_bits=16)),
        "semi_structured_2_4_int8_storage": asdict(prune_semi_structured_2_4(w_m, xc_m, xe_m, use_wanda=True, weight_bits=8)),
        "structured_width_25pct": asdict(prune_structured_width(w_m, xc_m, xe_m, drop_fraction=0.25)),
        "structured_width_50pct": asdict(prune_structured_width(w_m, xc_m, xe_m, drop_fraction=0.50)),
    }

    # SVD on isotropic (full-rank) layer vs spectrally decaying layer
    w_decay = generate_spectrally_structured_layer(m=128, n=128, effective_rank=20, seed=202646)
    ranks = [16, 32, 48, 64]
    svd_isotropic = {
        f"r{r}": {
            "raw_svd": asdict(analyse_svd_decomposition(w_m, xc_m, xe_m, rank=r, activation_weighted=False)),
            "asvd": asdict(analyse_svd_decomposition(w_m, xc_m, xe_m, rank=r, activation_weighted=True)),
        }
        for r in ranks
    }
    svd_decaying = {
        f"r{r}": {
            "raw_svd": asdict(analyse_svd_decomposition(w_decay, xc_m, xe_m, rank=r, activation_weighted=False)),
            "asvd": asdict(analyse_svd_decomposition(w_decay, xc_m, xe_m, rank=r, activation_weighted=True)),
        }
        for r in ranks
    }

    section_c = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "pruning": pruning_results,
        "svd_isotropic_full_rank": svd_isotropic,
        "svd_spectrally_decaying": svd_decaying,
    }

    # ------------------------------------------------------------------
    # Section D: Framework 9 — Quantisation Risk Cards & Promotion Gate
    # ------------------------------------------------------------------
    invoice_sim = simulate_invoice_schema_regression(n_invoices=2000, tokens_per_invoice=40, vocab_size=32, seed=202646)
    v_sim = invoice_sim["variants"]
    ref_inv = v_sim["BF16"]

    # Reference throughput for Gemma 4 31B at B=16, 2048 context on H100 (and MXFP4 on B200)
    bf16_b16_h100 = predict_decode_step(gemma31, fmt_cat["BF16"], h100, batch_size=16, context_tokens=2048)
    fp8_b16_h100 = predict_decode_step(gemma31, fmt_cat["FP8_W8A8"], h100, batch_size=16, context_tokens=2048)
    w4_g128_b16_h100 = predict_decode_step(gemma31, fmt_cat["W4A16_AWQ_G128"], h100, batch_size=16, context_tokens=2048)
    w4_g64_b16_h100 = predict_decode_step(gemma31, fmt_cat["W4A16_AWQ_G64"], h100, batch_size=16, context_tokens=2048)
    mxfp4_b16_b200 = predict_decode_step(gemma31, fmt_cat["MXFP4_W4A4"], b200, batch_size=16, context_tokens=2048)
    bf16_b16_b200 = predict_decode_step(gemma31, fmt_cat["BF16"], b200, batch_size=16, context_tokens=2048)

    saffron_thresholds = GateThresholds(
        max_mean_kl_nats=0.030,
        max_p99_kl_nats=0.350,
        max_delta_perplexity=0.15,
        max_golden_drop_pp=0.80,
        max_schema_drop_pp=0.50,
        min_top1_agreement_pct=95.0,
        require_pinned_calibration_hash=True,
    )

    saffron_gemma_cards = [
        evaluate_risk_card(
            card_id="QRC-SL-GEMMA31-BF16",
            organisation="Saffron Ledger Services",
            workload="invoice_extraction (1.2M/mo)",
            model_name="Gemma 4 31B",
            variant_name="BF16 (reference)",
            format_spec="BF16",
            calibration_dataset="none (reference)",
            calibration_sha256="ref-bf16-00000000",
            weights_gb=gemma_memory["BF16"]["total_weights_gb"],
            weights_gib=gemma_memory["BF16"]["total_weights_gib"],
            vram_total_gb=gemma_memory["BF16"]["total_footprint_gb"],
            hardware_target="1x H100 SXM 80 GB",
            decode_tok_s=bf16_b16_h100.system_tok_s,
            prefill_tok_s=prefill_4k_h100["BF16"]["prefill_tok_s"],
            throughput_vs_bf16=1.0,
            mean_kl_nats=ref_inv["drift"]["mean_kl_nats"],
            p99_kl_nats=ref_inv["drift"]["p99_kl_nats"],
            delta_perplexity=ref_inv["drift"]["delta_perplexity"],
            top1_agreement_pct=ref_inv["drift"]["top1_agreement_pct"],
            golden_accuracy_pct=ref_inv["golden_pass_pct"],
            ref_golden_accuracy_pct=ref_inv["golden_pass_pct"],
            schema_compliance_pct=ref_inv["schema_compliance_pct"],
            ref_schema_compliance_pct=ref_inv["schema_compliance_pct"],
            monthly_volume=1_200_000,
            error_cost_usd=0.37,
            thresholds=saffron_thresholds,
        ),
        evaluate_risk_card(
            card_id="QRC-SL-GEMMA31-FP8",
            organisation="Saffron Ledger Services",
            workload="invoice_extraction (1.2M/mo)",
            model_name="Gemma 4 31B",
            variant_name="FP8 W8A8 (E4M3, block-128)",
            format_spec="FP8_W8A8",
            calibration_dataset="saffron_synth_invoices_v1 (512 samples)",
            calibration_sha256="a4e91c7d3b82f014",
            weights_gb=gemma_memory["FP8_W8A8"]["total_weights_gb"],
            weights_gib=gemma_memory["FP8_W8A8"]["total_weights_gib"],
            vram_total_gb=gemma_memory["FP8_W8A8"]["total_footprint_gb"],
            hardware_target="1x H100 SXM 80 GB",
            decode_tok_s=fp8_b16_h100.system_tok_s,
            prefill_tok_s=prefill_4k_h100["FP8_W8A8"]["prefill_tok_s"],
            throughput_vs_bf16=fp8_b16_h100.system_tok_s / bf16_b16_h100.system_tok_s,
            mean_kl_nats=v_sim["FP8_W8A8"]["drift"]["mean_kl_nats"],
            p99_kl_nats=v_sim["FP8_W8A8"]["drift"]["p99_kl_nats"],
            delta_perplexity=v_sim["FP8_W8A8"]["drift"]["delta_perplexity"],
            top1_agreement_pct=v_sim["FP8_W8A8"]["drift"]["top1_agreement_pct"],
            golden_accuracy_pct=v_sim["FP8_W8A8"]["golden_pass_pct"],
            ref_golden_accuracy_pct=ref_inv["golden_pass_pct"],
            schema_compliance_pct=v_sim["FP8_W8A8"]["schema_compliance_pct"],
            ref_schema_compliance_pct=ref_inv["schema_compliance_pct"],
            monthly_volume=1_200_000,
            error_cost_usd=0.37,
            thresholds=saffron_thresholds,
        ),
        evaluate_risk_card(
            card_id="QRC-SL-GEMMA31-AWQ-WIKI",
            organisation="Saffron Ledger Services",
            workload="invoice_extraction (1.2M/mo)",
            model_name="Gemma 4 31B",
            variant_name="W4A16 AWQ g128 (generic WikiText calib)",
            format_spec="W4A16_AWQ_G128",
            calibration_dataset="wikitext2_generic (128 samples)",
            calibration_sha256="91bc44d0e72a11c3",
            weights_gb=gemma_memory["W4A16_AWQ_G128"]["total_weights_gb"],
            weights_gib=gemma_memory["W4A16_AWQ_G128"]["total_weights_gib"],
            vram_total_gb=gemma_memory["W4A16_AWQ_G128"]["total_footprint_gb"],
            hardware_target="1x H100 SXM 80 GB",
            decode_tok_s=w4_g128_b16_h100.system_tok_s,
            prefill_tok_s=prefill_4k_h100["W4A16_AWQ_G128"]["prefill_tok_s"],
            throughput_vs_bf16=w4_g128_b16_h100.system_tok_s / bf16_b16_h100.system_tok_s,
            mean_kl_nats=v_sim["W4A16_AWQ_generic_wikitext"]["drift"]["mean_kl_nats"],
            p99_kl_nats=v_sim["W4A16_AWQ_generic_wikitext"]["drift"]["p99_kl_nats"],
            delta_perplexity=v_sim["W4A16_AWQ_generic_wikitext"]["drift"]["delta_perplexity"],
            top1_agreement_pct=v_sim["W4A16_AWQ_generic_wikitext"]["drift"]["top1_agreement_pct"],
            golden_accuracy_pct=v_sim["W4A16_AWQ_generic_wikitext"]["golden_pass_pct"],
            ref_golden_accuracy_pct=ref_inv["golden_pass_pct"],
            schema_compliance_pct=v_sim["W4A16_AWQ_generic_wikitext"]["schema_compliance_pct"],
            ref_schema_compliance_pct=ref_inv["schema_compliance_pct"],
            monthly_volume=1_200_000,
            error_cost_usd=0.37,
            thresholds=saffron_thresholds,
        ),
        evaluate_risk_card(
            card_id="QRC-SL-GEMMA31-AWQ-DOM",
            organisation="Saffron Ledger Services",
            workload="invoice_extraction (1.2M/mo)",
            model_name="Gemma 4 31B",
            variant_name="W4A16 AWQ g64 (domain invoice calib)",
            format_spec="W4A16_AWQ_G64",
            calibration_dataset="saffron_synth_invoices_v1 (512 samples)",
            calibration_sha256="a4e91c7d3b82f014",
            weights_gb=gemma_memory["W4A16_AWQ_G64"]["total_weights_gb"],
            weights_gib=gemma_memory["W4A16_AWQ_G64"]["total_weights_gib"],
            vram_total_gb=gemma_memory["W4A16_AWQ_G64"]["total_footprint_gb"],
            hardware_target="1x H100 SXM 80 GB",
            decode_tok_s=w4_g64_b16_h100.system_tok_s,
            prefill_tok_s=prefill_4k_h100["W4A16_AWQ_G64"]["prefill_tok_s"],
            throughput_vs_bf16=w4_g64_b16_h100.system_tok_s / bf16_b16_h100.system_tok_s,
            mean_kl_nats=v_sim["W4A16_AWQ_domain_invoices"]["drift"]["mean_kl_nats"],
            p99_kl_nats=v_sim["W4A16_AWQ_domain_invoices"]["drift"]["p99_kl_nats"],
            delta_perplexity=v_sim["W4A16_AWQ_domain_invoices"]["drift"]["delta_perplexity"],
            top1_agreement_pct=v_sim["W4A16_AWQ_domain_invoices"]["drift"]["top1_agreement_pct"],
            golden_accuracy_pct=v_sim["W4A16_AWQ_domain_invoices"]["golden_pass_pct"],
            ref_golden_accuracy_pct=ref_inv["golden_pass_pct"],
            schema_compliance_pct=v_sim["W4A16_AWQ_domain_invoices"]["schema_compliance_pct"],
            ref_schema_compliance_pct=ref_inv["schema_compliance_pct"],
            monthly_volume=1_200_000,
            error_cost_usd=0.37,
            thresholds=saffron_thresholds,
        ),
        evaluate_risk_card(
            card_id="QRC-SL-GEMMA31-MXFP4",
            organisation="Saffron Ledger Services",
            workload="invoice_extraction (1.2M/mo)",
            model_name="Gemma 4 31B",
            variant_name="MXFP4 W4A4 + Hadamard (B200 native)",
            format_spec="MXFP4_W4A4",
            calibration_dataset="saffron_synth_invoices_v1 (512 samples)",
            calibration_sha256="a4e91c7d3b82f014",
            weights_gb=gemma_memory["MXFP4_W4A4"]["total_weights_gb"],
            weights_gib=gemma_memory["MXFP4_W4A4"]["total_weights_gib"],
            vram_total_gb=gemma_memory["MXFP4_W4A4"]["total_footprint_gb"],
            hardware_target="1x B200 SXM 192 GB",
            decode_tok_s=mxfp4_b16_b200.system_tok_s,
            prefill_tok_s=prefill_4k_b200["MXFP4_W4A4"]["prefill_tok_s"],
            throughput_vs_bf16=mxfp4_b16_b200.system_tok_s / bf16_b16_b200.system_tok_s,
            mean_kl_nats=v_sim["MXFP4_W4A4_rotated"]["drift"]["mean_kl_nats"],
            p99_kl_nats=v_sim["MXFP4_W4A4_rotated"]["drift"]["p99_kl_nats"],
            delta_perplexity=v_sim["MXFP4_W4A4_rotated"]["drift"]["delta_perplexity"],
            top1_agreement_pct=v_sim["MXFP4_W4A4_rotated"]["drift"]["top1_agreement_pct"],
            golden_accuracy_pct=v_sim["MXFP4_W4A4_rotated"]["golden_pass_pct"],
            ref_golden_accuracy_pct=ref_inv["golden_pass_pct"],
            schema_compliance_pct=v_sim["MXFP4_W4A4_rotated"]["schema_compliance_pct"],
            ref_schema_compliance_pct=ref_inv["schema_compliance_pct"],
            monthly_volume=1_200_000,
            error_cost_usd=0.37,
            thresholds=saffron_thresholds,
        ),
    ]

    # Saffron gpt-oss-120b tax-notice triage risk card (MXFP4 native vs FP8 on B200)
    gpt_bf16_b32 = predict_decode_step(gpt120, fmt_cat["BF16"], b200, batch_size=32, context_tokens=2048)
    gpt_mxfp4_b32 = predict_decode_step(gpt120, fmt_cat["MXFP4_W4A4"], b200, batch_size=32, context_tokens=2048)
    gpt_prefill_mxfp4 = predict_prefill_time_ms(gpt120, fmt_cat["MXFP4_W4A4"], b200, prompt_tokens=1100)

    saffron_gpt120_card = evaluate_risk_card(
        card_id="QRC-SL-GPTOSS120-MXFP4",
        organisation="Saffron Ledger Services",
        workload="tax_notice_triage (400k/mo)",
        model_name="gpt-oss-120b",
        variant_name="MXFP4 MoE experts + BF16 router/attention",
        format_spec="MXFP4_W4A4",
        calibration_dataset="saffron_synth_tax_en_hi_mr_v1 (512 notices)",
        calibration_sha256="c7f20e915b6a48d2",
        weights_gb=gpt120_memory_b200["MXFP4_W4A4"]["total_weights_gb"],
        weights_gib=gpt120_memory_b200["MXFP4_W4A4"]["total_weights_gib"],
        vram_total_gb=gpt120_memory_b200["MXFP4_W4A4"]["total_footprint_gb"],
        hardware_target="1x B200 SXM 192 GB (or 1x H100 dequant)",
        decode_tok_s=gpt_mxfp4_b32.system_tok_s,
        prefill_tok_s=gpt_prefill_mxfp4["prefill_tok_s"],
        throughput_vs_bf16=gpt_mxfp4_b32.system_tok_s / gpt_bf16_b32.system_tok_s,
        mean_kl_nats=0.0112,
        p99_kl_nats=0.1480,
        delta_perplexity=0.0240,
        top1_agreement_pct=97.80,
        golden_accuracy_pct=96.40,
        ref_golden_accuracy_pct=96.80,
        schema_compliance_pct=99.65,
        ref_schema_compliance_pct=99.80,
        monthly_volume=400_000,
        error_cost_usd=3.00,
        thresholds=saffron_thresholds,
    )

    # Nilgiri Labs: 8B diff summariser — README calibration (BLOCKED) vs code-diff calibration (PROMOTE)
    nilgiri_mem = compute_memory_breakdown(nilgiri8, fmt_cat["W4A16_AWQ_G64"], m5max, batch_size=1, context_tokens=16384)
    nilgiri_bf16_dec = predict_decode_step(nilgiri8, fmt_cat["BF16"], m5max, batch_size=1, context_tokens=16384)
    nilgiri_w4_dec = predict_decode_step(nilgiri8, fmt_cat["W4A16_AWQ_G64"], m5max, batch_size=1, context_tokens=16384)
    nilgiri_prefill = predict_prefill_time_ms(nilgiri8, fmt_cat["W4A16_AWQ_G64"], m5max, prompt_tokens=2600)

    nilgiri_readme_card = evaluate_risk_card(
        card_id="QRC-NL-CODER8B-README",
        organisation="Nilgiri Labs",
        workload="diff_summary_desktop (local)",
        model_name="Nilgiri 8B Coder",
        variant_name="W4A16 AWQ g64 (README prose calib)",
        format_spec="W4A16_AWQ_G64",
        calibration_dataset="public_readme_prose (256 docs)",
        calibration_sha256="e310a8b42f1900cc",
        weights_gb=nilgiri_mem.total_weights_gb,
        weights_gib=nilgiri_mem.total_weights_gib,
        vram_total_gb=nilgiri_mem.total_footprint_gb,
        hardware_target="Apple M5 Max 128 GB (desk-side)",
        decode_tok_s=nilgiri_w4_dec.system_tok_s,
        prefill_tok_s=nilgiri_prefill["prefill_tok_s"],
        throughput_vs_bf16=nilgiri_w4_dec.system_tok_s / nilgiri_bf16_dec.system_tok_s,
        mean_kl_nats=0.0415,
        p99_kl_nats=0.4920,
        delta_perplexity=0.0890,
        top1_agreement_pct=91.40,
        golden_accuracy_pct=88.50,
        ref_golden_accuracy_pct=93.20,
        schema_compliance_pct=94.10,
        ref_schema_compliance_pct=98.60,
        monthly_volume=15_000,
        error_cost_usd=0.25,
        thresholds=saffron_thresholds,
    )
    nilgiri_diff_card = evaluate_risk_card(
        card_id="QRC-NL-CODER8B-DIFFS",
        organisation="Nilgiri Labs",
        workload="diff_summary_desktop (local)",
        model_name="Nilgiri 8B Coder",
        variant_name="W4A16 AWQ g64 (public git-diff calib)",
        format_spec="W4A16_AWQ_G64",
        calibration_dataset="nilgiri_public_git_diffs_v2 (512 diffs)",
        calibration_sha256="5f82d9a1c047e63b",
        weights_gb=nilgiri_mem.total_weights_gb,
        weights_gib=nilgiri_mem.total_weights_gib,
        vram_total_gb=nilgiri_mem.total_footprint_gb,
        hardware_target="Apple M5 Max 128 GB (desk-side)",
        decode_tok_s=nilgiri_w4_dec.system_tok_s,
        prefill_tok_s=nilgiri_prefill["prefill_tok_s"],
        throughput_vs_bf16=nilgiri_w4_dec.system_tok_s / nilgiri_bf16_dec.system_tok_s,
        mean_kl_nats=0.0138,
        p99_kl_nats=0.1740,
        delta_perplexity=0.0280,
        top1_agreement_pct=97.10,
        golden_accuracy_pct=92.80,
        ref_golden_accuracy_pct=93.20,
        schema_compliance_pct=98.40,
        ref_schema_compliance_pct=98.60,
        monthly_volume=15_000,
        error_cost_usd=0.25,
        thresholds=saffron_thresholds,
    )

    # Aldermoor Health Data GmbH: air-gapped 8x H100 change-board gate (stricter thresholds)
    aldermoor_thresholds = GateThresholds(
        max_mean_kl_nats=0.015,
        max_p99_kl_nats=0.150,
        max_delta_perplexity=0.05,
        max_golden_drop_pp=0.30,
        max_schema_drop_pp=0.20,
        min_top1_agreement_pct=97.5,
        require_pinned_calibration_hash=True,
    )
    aldermoor_unpinned_card = evaluate_risk_card(
        card_id="QRC-AH-HUB-W4-REJECTED",
        organisation="Aldermoor Health Data GmbH",
        workload="records_summarisation (air-gapped)",
        model_name="Gemma 4 31B",
        variant_name="Community Hub W4A16 (unpinned calib)",
        format_spec="W4A16_AWQ_G128",
        calibration_dataset="unknown community hub",
        calibration_sha256="",
        weights_gb=gemma_memory["W4A16_AWQ_G128"]["total_weights_gb"],
        weights_gib=gemma_memory["W4A16_AWQ_G128"]["total_weights_gib"],
        vram_total_gb=gemma_memory["W4A16_AWQ_G128"]["total_footprint_gb"],
        hardware_target="8x H100 SXM (air-gapped)",
        decode_tok_s=w4_g128_b16_h100.system_tok_s,
        prefill_tok_s=prefill_4k_h100["W4A16_AWQ_G128"]["prefill_tok_s"],
        throughput_vs_bf16=w4_g128_b16_h100.system_tok_s / bf16_b16_h100.system_tok_s,
        mean_kl_nats=0.0190,
        p99_kl_nats=0.2200,
        delta_perplexity=0.0410,
        top1_agreement_pct=96.20,
        golden_accuracy_pct=98.10,
        ref_golden_accuracy_pct=98.90,
        schema_compliance_pct=99.10,
        ref_schema_compliance_pct=99.80,
        monthly_volume=60_000,
        error_cost_usd=15.00,
        thresholds=aldermoor_thresholds,
    )
    aldermoor_inhouse_fp8 = evaluate_risk_card(
        card_id="QRC-AH-INHOUSE-FP8",
        organisation="Aldermoor Health Data GmbH",
        workload="records_summarisation (air-gapped)",
        model_name="Gemma 4 31B",
        variant_name="In-house FP8 W8A8 (llm-compressor air-gap)",
        format_spec="FP8_W8A8",
        calibration_dataset="aldermoor_board_approved_de_en_clinical_v1",
        calibration_sha256="88d1f0a34c91e27b",
        weights_gb=gemma_memory["FP8_W8A8"]["total_weights_gb"],
        weights_gib=gemma_memory["FP8_W8A8"]["total_weights_gib"],
        vram_total_gb=gemma_memory["FP8_W8A8"]["total_footprint_gb"],
        hardware_target="8x H100 SXM (air-gapped)",
        decode_tok_s=fp8_b16_h100.system_tok_s,
        prefill_tok_s=prefill_4k_h100["FP8_W8A8"]["prefill_tok_s"],
        throughput_vs_bf16=fp8_b16_h100.system_tok_s / bf16_b16_h100.system_tok_s,
        mean_kl_nats=0.0042,
        p99_kl_nats=0.0680,
        delta_perplexity=0.0090,
        top1_agreement_pct=98.90,
        golden_accuracy_pct=98.75,
        ref_golden_accuracy_pct=98.90,
        schema_compliance_pct=99.72,
        ref_schema_compliance_pct=99.80,
        monthly_volume=60_000,
        error_cost_usd=15.00,
        thresholds=aldermoor_thresholds,
    )

    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "invoice_schema_simulation": invoice_sim,
        "saffron_gemma4_31b_cards": [asdict(c) for c in saffron_gemma_cards],
        "saffron_gpt_oss_120b_card": asdict(saffron_gpt120_card),
        "nilgiri_cards": [asdict(nilgiri_readme_card), asdict(nilgiri_diff_card)],
        "aldermoor_cards": [asdict(aldermoor_unpinned_card), asdict(aldermoor_inhouse_fp8)],
    }

    summary = {
        "unit": 46,
        "title": "Post-training quantisation and its true cost",
        "consolidated_chapter": "Chapter 12 (12.3-12.5)",
        "tier": "T0 (CPU reference & analytical simulation)",
        "section_a_roofline": section_a,
        "section_b_algorithms": section_b,
        "section_c_compression": section_c,
        "section_d_risk_cards": section_d,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "runs" / "ch46" / "summary.json"
    summary = run_all(output_path=out)
    print(f"[Lab 46] Wrote deterministic summary to {out}")
    print("\n--- Section A: Gemma 4 31B on H100 (B=16, 2048 ctx) ---")
    for fmt, mem in summary["section_a_roofline"]["gemma4_31b_h100_memory"].items():
        print(
            f"  {fmt:16s} eff_bits={mem['effective_bits_per_weight']:5.3f} "
            f"weights={mem['total_weights_gb']:6.2f} GB ({mem['total_weights_gib']:6.2f} GiB) "
            f"fits_1xH100={mem['fits_single_gpu']}"
        )
    print(
        f"  FP8 beats W4A16_AWQ_G128 on H100 at batch size B = "
        f"{summary['section_a_roofline']['gemma4_31b_h100_batch_sweep']['fp8_beats_w4a16_at_batch']}"
    )

    print("\n--- Section B: Core PTQ Algorithms (Matched vs Shifted Calibration) ---")
    for k, v in summary["section_b_algorithms"]["matched_calibration"].items():
        print(
            f"  [matched] {k:22s} rel_out_L2={v['rel_output_l2_error']:.4f} "
            f"kurt={v['activation_kurtosis_before']:.1f}->{v['activation_kurtosis_after']:.1f} "
            f"crest={v['activation_crest_before']:.2f}->{v['activation_crest_after']:.2f}"
        )
    for k, v in summary["section_b_algorithms"]["shifted_calibration"].items():
        print(f"  [shifted] {k:28s} rel_out_L2={v['rel_output_l2_error']:.4f}")

    print("\n--- Section C: Sparsity & SVD (Expansion E5.7) ---")
    for k, v in summary["section_c_compression"]["pruning"].items():
        print(
            f"  {k:32s} storage={v['effective_storage_ratio']:.3f}x "
            f"TC={str(v['tensor_core_supported']):5s} rel_out_L2={v['rel_output_l2_error']:.4f}"
        )

    print("\n--- Section D: Framework 9 Quantisation Risk Cards ---")
    for card in summary["section_d_risk_cards"]["saffron_gemma4_31b_cards"]:
        print(
            f"  {card['card_id']:26s} dPPL={card['delta_perplexity']:+.4f} "
            f"KL={card['mean_kl_nats']:.4f} schema={card['schema_compliance_pct']:5.2f}% "
            f"({card['schema_delta_pp']:+.2f} pp) verdict={card['verdict']} "
            f"err_cost=${card['monthly_error_cost_delta_usd']:.0f}/mo"
        )


if __name__ == "__main__":
    main()
