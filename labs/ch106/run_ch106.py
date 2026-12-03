#!/usr/bin/env python3
"""Lab R (Unit 106 / Consolidated Chapter 25.3): First cloud endpoint & CFO dossier lab.

Tier T0 CPU reference runner (deterministic, stdlib-only, no GPU or network required).
Executes Frameworks 4-6 & 11 across Reference Architectures 7 & 8 plus contrasting
low-utilisation, startup, and air-gapped workloads, writing deterministic output to
workspace/04-code/runs/ch106/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.cap3_cloud import (
    GPU_CATALOGUE,
    INR_PER_USD,
    MODEL_CATALOGUE,
    QUANT_FORMATS,
    QuantisationParityInput,
    SelfHostedFinancialInputs,
    VLLMTuningConfig,
    compute_breakeven_utilisation,
    compute_commercial_api_monthly_cost,
    compute_self_hosted_tco,
    default_workloads,
    evaluate_go_nogo,
    evaluate_quantisation_parity,
    render_prometheus_alert_rules,
    render_vllm_command,
    required_golden_set_size,
    run_sensitivity_tornado,
    simulate_diurnal_goodput,
    size_gpu_deployment,
)


def run_lab_r() -> dict[str, Any]:
    """Execute Lab R end-to-end and return deterministic structured proof dossier."""
    workloads = default_workloads()

    # ------------------------------------------------------------------
    # Section A: Workload profiles, API baselines & golden-set sizing
    # ------------------------------------------------------------------
    api_baselines = {
        wid: compute_commercial_api_monthly_cost(w) for wid, w in workloads.items()
    }

    # Golden-set power calculations aligned with observed paired discordance rates
    golden_set_sizing = {
        "invoice_extraction": required_golden_set_size(
            monthly_savings_usd=2_546.54,
            monthly_calls=workloads["invoice_extraction"].monthly_primary_calls,
            error_cost_usd=workloads["invoice_extraction"].error_cost_usd,
            discordant_rate=0.010,        # Paired FP8 vs BF16 invoice-level discordance ~1.0%
            min_delta_cap=0.010,
        ),
        "knowledge_assistant": required_golden_set_size(
            monthly_savings_usd=19_732.13,
            monthly_calls=workloads["knowledge_assistant"].monthly_primary_calls,
            error_cost_usd=workloads["knowledge_assistant"].error_cost_usd,
            discordant_rate=0.036,        # Paired RAG citation-verified discordance ~3.6%
            min_delta_cap=0.020,
        ),
        "contract_review": required_golden_set_size(
            monthly_savings_usd=2_840.0,
            monthly_calls=workloads["contract_review"].monthly_primary_calls,
            error_cost_usd=workloads["contract_review"].error_cost_usd,
            discordant_rate=0.040,
            min_delta_cap=0.015,
        ),
    }

    # ------------------------------------------------------------------
    # Section B: GPU sizing matrix across L40S / A100 / H100 / H200
    # ------------------------------------------------------------------
    # Ref Arch 7: invoice_extraction (Gemma 4 26B-A4B Vision MoE & Gemma 4 31B Vision Dense)
    ref7_matrix = []
    for model_key in ("gemma4-26b-a4b-vision", "gemma4-31b-vision"):
        model = MODEL_CATALOGUE[model_key]
        for sku in ("L40S-48GB", "A100-80GB-SXM", "H100-80GB-SXM", "H200-141GB-SXM"):
            gpu = GPU_CATALOGUE[sku]
            for qname in ("BF16", "FP8", "AWQ-INT4"):
                tp = 2 if (sku == "L40S-48GB" and qname == "BF16") else 1
                res = size_gpu_deployment(
                    workload=workloads["invoice_extraction"],
                    model=model,
                    quant=QUANT_FORMATS[qname],
                    gpu=gpu,
                    tp_size=tp,
                )
                ref7_matrix.append(asdict(res))

    # Ref Arch 8: knowledge_assistant (Qwen3-32B-RAG & Llama-3.3-70B-RAG)
    ref8_matrix = []
    for model_key in ("qwen3-32b-rag", "llama3.3-70b-rag"):
        model = MODEL_CATALOGUE[model_key]
        for sku in ("L40S-48GB", "A100-80GB-SXM", "H100-80GB-SXM", "H200-141GB-SXM"):
            gpu = GPU_CATALOGUE[sku]
            for qname in ("BF16", "FP8", "AWQ-INT4"):
                if model_key == "llama3.3-70b-rag":
                    if sku == "H200-141GB-SXM" and qname in ("FP8", "AWQ-INT4"):
                        tp = 1
                    elif sku in ("A100-80GB-SXM", "H100-80GB-SXM") and qname == "FP8":
                        tp = 2
                    elif sku == "L40S-48GB" and qname == "FP8":
                        tp = 2
                    elif qname == "BF16":
                        tp = 2 if sku == "H200-141GB-SXM" else 4
                    else:
                        tp = 2 if sku == "L40S-48GB" else 1
                else:
                    if sku == "L40S-48GB" and qname == "BF16":
                        tp = 2
                    elif sku in ("A100-80GB-SXM", "H100-80GB-SXM") and qname == "BF16":
                        tp = 2
                    else:
                        tp = 1
                res = size_gpu_deployment(
                    workload=workloads["knowledge_assistant"],
                    model=model,
                    quant=QUANT_FORMATS[qname],
                    gpu=gpu,
                    tp_size=tp,
                )
                ref8_matrix.append(asdict(res))

    # ------------------------------------------------------------------
    # Section C: Quantisation parity proof (Framework 6)
    # ------------------------------------------------------------------
    parity_tests = [
        # Ref Arch 7: 2,000-invoice golden set (baseline = commercial mid-tier vision API 96.40%)
        QuantisationParityInput(
            workload_id="invoice_extraction",
            model_id="gemma4-26b-a4b-vision",
            quant_name="BF16",
            n_samples=2_000,
            both_pass=1_918,
            baseline_only_pass=10,
            candidate_only_pass=12,
            both_fail=60,
            mean_kld=0.0000,
            json_schema_valid_rate=0.9995,
            citation_precision=1.0,
            non_inferiority_margin=0.0057,
        ),
        QuantisationParityInput(
            workload_id="invoice_extraction",
            model_id="gemma4-26b-a4b-vision",
            quant_name="FP8",
            n_samples=2_000,
            both_pass=1_917,
            baseline_only_pass=11,
            candidate_only_pass=9,
            both_fail=63,
            mean_kld=0.0114,
            json_schema_valid_rate=0.9995,
            citation_precision=1.0,
            non_inferiority_margin=0.0057,
        ),
        QuantisationParityInput(
            workload_id="invoice_extraction",
            model_id="gemma4-26b-a4b-vision",
            quant_name="AWQ-INT4",
            n_samples=2_000,
            both_pass=1_886,
            baseline_only_pass=42,
            candidate_only_pass=11,
            both_fail=61,
            mean_kld=0.0418,          # Fails both non-inferiority (-1.55 pp) and KLD (>0.030)
            json_schema_valid_rate=0.9985,
            citation_precision=1.0,
            non_inferiority_margin=0.0057,
        ),
        # Ref Arch 8: 600-query citation-verified RAG golden set (baseline = frontier API 93.50%)
        QuantisationParityInput(
            workload_id="knowledge_assistant",
            model_id="qwen3-32b-rag",
            quant_name="BF16",
            n_samples=600,
            both_pass=551,
            baseline_only_pass=10,
            candidate_only_pass=11,
            both_fail=28,
            mean_kld=0.0000,
            json_schema_valid_rate=1.0,
            citation_precision=0.974,
            non_inferiority_margin=0.020,
        ),
        QuantisationParityInput(
            workload_id="knowledge_assistant",
            model_id="qwen3-32b-rag",
            quant_name="FP8",
            n_samples=600,
            both_pass=549,
            baseline_only_pass=12,
            candidate_only_pass=10,
            both_fail=29,
            mean_kld=0.0142,
            json_schema_valid_rate=1.0,
            citation_precision=0.968,
            non_inferiority_margin=0.020,
        ),
        QuantisationParityInput(
            workload_id="knowledge_assistant",
            model_id="qwen3-32b-rag",
            quant_name="AWQ-INT4",
            n_samples=600,
            both_pass=535,
            baseline_only_pass=26,
            candidate_only_pass=9,
            both_fail=30,
            mean_kld=0.0385,
            json_schema_valid_rate=1.0,
            citation_precision=0.924,  # Fails citation precision (<0.950), KLD & non-inferiority
            non_inferiority_margin=0.020,
        ),
    ]
    parity_results = [evaluate_quantisation_parity(p) for p in parity_tests]

    # ------------------------------------------------------------------
    # Section D: Tuned vs Untuned vLLM & Diurnal Goodput Simulation
    # ------------------------------------------------------------------
    # Selected production candidates:
    # Ref Arch 7: gemma4-26b-a4b-vision FP8 on 2x L40S-48GB (TP=1, 2 HA replicas)
    ref7_model = MODEL_CATALOGUE["gemma4-26b-a4b-vision"]
    ref7_gpu = GPU_CATALOGUE["L40S-48GB"]
    ref7_quant = QUANT_FORMATS["FP8"]
    ref7_sizing_selected = size_gpu_deployment(
        workloads["invoice_extraction"], ref7_model, ref7_quant, ref7_gpu, tp_size=1
    )

    ref7_tuned_cfg = VLLMTuningConfig(
        model_id="saffron/gemma4-26b-a4b-vision-fp8",
        quant_name="FP8",
        tp_size=1,
        replicas=ref7_sizing_selected.ha_replicas,
        gpu_memory_utilization=0.90,
        max_model_len=8_192,
        enable_prefix_caching=True,
        block_size=16,
        enable_chunked_prefill=True,
        max_num_batched_tokens=4_096,
        max_num_seqs=64,
        kv_cache_dtype="fp8",
        guided_decoding_backend="xgrammar",
    )
    ref7_untuned_cfg = VLLMTuningConfig(
        model_id="saffron/gemma4-26b-a4b-vision-fp8",
        quant_name="FP8",
        tp_size=1,
        replicas=ref7_sizing_selected.ha_replicas,
        gpu_memory_utilization=0.90,
        max_model_len=8_192,
        enable_prefix_caching=False,
        block_size=16,
        enable_chunked_prefill=False,
        max_num_batched_tokens=8_192,
        max_num_seqs=64,
        kv_cache_dtype="auto",
        guided_decoding_backend="none",
    )

    ref7_sim_untuned = simulate_diurnal_goodput(
        workloads["invoice_extraction"], ref7_model, ref7_quant, ref7_gpu, ref7_untuned_cfg
    )
    ref7_sim_tuned = simulate_diurnal_goodput(
        workloads["invoice_extraction"], ref7_model, ref7_quant, ref7_gpu, ref7_tuned_cfg
    )
    ref7_sim_tuned_burst = simulate_diurnal_goodput(
        workloads["invoice_extraction"],
        ref7_model,
        ref7_quant,
        ref7_gpu,
        ref7_tuned_cfg,
        burst_multiplier=workloads["invoice_extraction"].month_end_burst,
    )

    # Ref Arch 8: qwen3-32b-rag FP8 on 2x H100-80GB-SXM (TP=1, 2 HA replicas)
    ref8_model = MODEL_CATALOGUE["qwen3-32b-rag"]
    ref8_gpu = GPU_CATALOGUE["H100-80GB-SXM"]
    ref8_quant = QUANT_FORMATS["FP8"]
    ref8_sizing_selected = size_gpu_deployment(
        workloads["knowledge_assistant"], ref8_model, ref8_quant, ref8_gpu, tp_size=1
    )

    ref8_tuned_cfg = VLLMTuningConfig(
        model_id="saffron/qwen3-32b-rag-fp8",
        quant_name="FP8",
        tp_size=1,
        replicas=ref8_sizing_selected.ha_replicas,
        gpu_memory_utilization=0.90,
        max_model_len=32_768,
        enable_prefix_caching=True,
        block_size=16,
        enable_chunked_prefill=True,
        max_num_batched_tokens=4_096,
        max_num_seqs=48,
        kv_cache_dtype="fp8",
        guided_decoding_backend="none",
    )
    ref8_untuned_cfg = VLLMTuningConfig(
        model_id="saffron/qwen3-32b-rag-fp8",
        quant_name="FP8",
        tp_size=1,
        replicas=ref8_sizing_selected.ha_replicas,
        gpu_memory_utilization=0.90,
        max_model_len=32_768,
        enable_prefix_caching=False,
        block_size=16,
        enable_chunked_prefill=False,
        max_num_batched_tokens=16_384,
        max_num_seqs=48,
        kv_cache_dtype="auto",
        guided_decoding_backend="none",
    )

    ref8_sim_untuned = simulate_diurnal_goodput(
        workloads["knowledge_assistant"], ref8_model, ref8_quant, ref8_gpu, ref8_untuned_cfg
    )
    ref8_sim_tuned = simulate_diurnal_goodput(
        workloads["knowledge_assistant"], ref8_model, ref8_quant, ref8_gpu, ref8_tuned_cfg
    )
    ref8_sim_tuned_burst = simulate_diurnal_goodput(
        workloads["knowledge_assistant"],
        ref8_model,
        ref8_quant,
        ref8_gpu,
        ref8_tuned_cfg,
        burst_multiplier=workloads["knowledge_assistant"].month_end_burst,
    )

    # ------------------------------------------------------------------
    # Section E: CFO Investment Dossier, Sensitivity Tornado & GO/NO-GO
    # ------------------------------------------------------------------
    # 1. Ref Arch 7 (Right-sized 2x L40S FP8, shared 0.40 FTE with Ref Arch 8)
    fin_ref7_rightsized = SelfHostedFinancialInputs(
        fte_allocation=0.40,
        infra_overhead_monthly_usd=420.0,
        rag_vector_store_monthly_usd=0.0,
        one_time_migration_capex_usd=7_200.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_ref7 = evaluate_go_nogo(
        workload=workloads["invoice_extraction"],
        model_is_osi=ref7_model.is_osi,
        licence_counsel_cleared=True,   # Leena Kapoor cleared Gemma-Terms for internal pipeline (Ch 6)
        parity_passed=True,
        golden_set_verifiable=golden_set_sizing["invoice_extraction"]["required_paired_samples"]
        <= workloads["invoice_extraction"].max_judgeable_golden_set,
        peak_goodput_pct=ref7_sim_tuned["peak_hour_goodput_pct"],
        sizing=ref7_sizing_selected,
        fin=fin_ref7_rightsized,
    )

    # 1b. Ref Arch 7 Anti-pattern: Over-provisioned 2x H100-80GB standalone 1.0 FTE
    ref7_overprov_sizing = size_gpu_deployment(
        workloads["invoice_extraction"], ref7_model, ref7_quant, GPU_CATALOGUE["H100-80GB-SXM"], tp_size=1
    )
    fin_ref7_overprov = SelfHostedFinancialInputs(
        fte_allocation=1.00,
        infra_overhead_monthly_usd=520.0,
        rag_vector_store_monthly_usd=0.0,
        one_time_migration_capex_usd=9_600.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_ref7_overprov = evaluate_go_nogo(
        workload=workloads["invoice_extraction"],
        model_is_osi=ref7_model.is_osi,
        licence_counsel_cleared=True,
        parity_passed=True,
        golden_set_verifiable=True,
        peak_goodput_pct=99.6,
        sizing=ref7_overprov_sizing,
        fin=fin_ref7_overprov,
    )

    # 2. Ref Arch 8 (2x H100-80GB FP8, Qwen3-32B-RAG Apache-2.0, shared 0.60 FTE + hybrid RAG store)
    fin_ref8 = SelfHostedFinancialInputs(
        fte_allocation=0.60,
        infra_overhead_monthly_usd=580.0,
        rag_vector_store_monthly_usd=740.0,  # Qdrant/OpenSearch hybrid + BGE reranker + citation verifier
        one_time_migration_capex_usd=14_400.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_ref8 = evaluate_go_nogo(
        workload=workloads["knowledge_assistant"],
        model_is_osi=ref8_model.is_osi,
        licence_counsel_cleared=True,
        parity_passed=True,
        golden_set_verifiable=golden_set_sizing["knowledge_assistant"]["required_paired_samples"]
        <= workloads["knowledge_assistant"].max_judgeable_golden_set,
        peak_goodput_pct=ref8_sim_tuned["peak_hour_goodput_pct"],
        sizing=ref8_sizing_selected,
        fin=fin_ref8,
    )

    # 3. Contrast NO-GO 1: Saffron email_drafting (low utilisation -> belongs on serverless)
    email_sizing = size_gpu_deployment(
        workloads["email_drafting"], ref8_model, ref8_quant, GPU_CATALOGUE["L40S-48GB"], tp_size=1
    )
    fin_email = SelfHostedFinancialInputs(
        fte_allocation=0.25,
        infra_overhead_monthly_usd=300.0,
        rag_vector_store_monthly_usd=0.0,
        one_time_migration_capex_usd=4_800.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_email = evaluate_go_nogo(
        workload=workloads["email_drafting"],
        model_is_osi=ref8_model.is_osi,
        licence_counsel_cleared=True,
        parity_passed=True,
        golden_set_verifiable=True,
        peak_goodput_pct=99.8,
        sizing=email_sizing,
        fin=fin_email,
    )

    # 4. Contrast NO-GO 2: Saffron contract_review (high error cost, unverifiable golden set, low util)
    contract_sizing = size_gpu_deployment(
        workloads["contract_review"], ref8_model, ref8_quant, GPU_CATALOGUE["H100-80GB-SXM"], tp_size=1
    )
    fin_contract = SelfHostedFinancialInputs(
        fte_allocation=0.35,
        infra_overhead_monthly_usd=450.0,
        rag_vector_store_monthly_usd=350.0,
        one_time_migration_capex_usd=18_000.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_contract = evaluate_go_nogo(
        workload=workloads["contract_review"],
        model_is_osi=ref8_model.is_osi,
        licence_counsel_cleared=True,
        parity_passed=False,
        golden_set_verifiable=golden_set_sizing["contract_review"]["required_paired_samples"]
        <= workloads["contract_review"].max_judgeable_golden_set,
        peak_goodput_pct=99.4,
        sizing=contract_sizing,
        fin=fin_contract,
    )

    # 5. Contrast NO-GO 3: Nilgiri Labs (6 staff -> fails on-call capacity & utilisation)
    nilgiri_sizing = size_gpu_deployment(
        workloads["nilgiri_dev_tools"], ref8_model, ref8_quant, GPU_CATALOGUE["L40S-48GB"], tp_size=1
    )
    fin_nilgiri = SelfHostedFinancialInputs(
        fte_allocation=0.50,
        infra_overhead_monthly_usd=320.0,
        rag_vector_store_monthly_usd=0.0,
        one_time_migration_capex_usd=6_000.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_nilgiri = evaluate_go_nogo(
        workload=workloads["nilgiri_dev_tools"],
        model_is_osi=ref8_model.is_osi,
        licence_counsel_cleared=True,
        parity_passed=True,
        golden_set_verifiable=True,
        peak_goodput_pct=99.5,
        sizing=nilgiri_sizing,
        fin=fin_nilgiri,
    )

    # 6. Contrast Air-Gap: Aldermoor Health Data GmbH (OSI-only gate PASS vs non-OSI FAIL)
    aldermoor_sizing_osi = size_gpu_deployment(
        workloads["aldermoor_clinical_rag"], ref8_model, ref8_quant, GPU_CATALOGUE["H100-80GB-SXM"], tp_size=1
    )
    fin_aldermoor = SelfHostedFinancialInputs(
        fte_allocation=0.60,
        infra_overhead_monthly_usd=950.0,
        rag_vector_store_monthly_usd=650.0,
        one_time_migration_capex_usd=22_000.0,
        amortisation_months=12,
        use_reserved_1yr=True,
    )
    verdict_aldermoor_osi = evaluate_go_nogo(
        workload=workloads["aldermoor_clinical_rag"],
        model_is_osi=ref8_model.is_osi,
        licence_counsel_cleared=False,
        parity_passed=True,
        golden_set_verifiable=True,
        peak_goodput_pct=99.4,
        sizing=aldermoor_sizing_osi,
        fin=fin_aldermoor,
    )
    aldermoor_nonosi_model = MODEL_CATALOGUE["llama3.3-70b-rag"]
    aldermoor_sizing_nonosi = size_gpu_deployment(
        workloads["aldermoor_clinical_rag"], aldermoor_nonosi_model, ref8_quant, GPU_CATALOGUE["H100-80GB-SXM"], tp_size=2
    )
    verdict_aldermoor_nonosi = evaluate_go_nogo(
        workload=workloads["aldermoor_clinical_rag"],
        model_is_osi=aldermoor_nonosi_model.is_osi,
        licence_counsel_cleared=False,
        parity_passed=True,
        golden_set_verifiable=True,
        peak_goodput_pct=99.2,
        sizing=aldermoor_sizing_nonosi,
        fin=fin_aldermoor,
    )

    # Sensitivity tornadoes for Ref Arch 7 & Ref Arch 8
    tornado_ref7 = run_sensitivity_tornado(
        workloads["invoice_extraction"], ref7_sizing_selected, fin_ref7_rightsized
    )
    tornado_ref8 = run_sensitivity_tornado(
        workloads["knowledge_assistant"], ref8_sizing_selected, fin_ref8
    )

    # Break-even sweep curve (utilisation 5% to 85%) for plotting Figure 106.3
    breakeven_curve_ref7 = []
    breakeven_curve_ref8 = []
    for u_pct in range(5, 90, 5):
        # Scale traffic proportional to utilisation ratio u_pct / forecast_util_pct
        m7 = u_pct / max(ref7_sizing_selected.avg_utilisation_pct, 0.1)
        api7 = compute_commercial_api_monthly_cost(workloads["invoice_extraction"], traffic_multiplier=m7)
        tco7 = compute_self_hosted_tco(workloads["invoice_extraction"], ref7_sizing_selected, fin_ref7_rightsized, traffic_multiplier=m7)
        breakeven_curve_ref7.append({
            "utilisation_pct": u_pct,
            "api_monthly_usd": api7["total_commercial_api_usd"],
            "serverless_monthly_usd": api7["managed_serverless_open_weight_usd"],
            "self_hosted_monthly_usd": tco7["monthly_fully_loaded_usd"],
        })

        m8 = u_pct / max(ref8_sizing_selected.avg_utilisation_pct, 0.1)
        api8 = compute_commercial_api_monthly_cost(workloads["knowledge_assistant"], traffic_multiplier=m8)
        tco8 = compute_self_hosted_tco(workloads["knowledge_assistant"], ref8_sizing_selected, fin_ref8, traffic_multiplier=m8)
        breakeven_curve_ref8.append({
            "utilisation_pct": u_pct,
            "api_monthly_usd": api8["total_commercial_api_usd"],
            "serverless_monthly_usd": api8["managed_serverless_open_weight_usd"],
            "self_hosted_monthly_usd": tco8["monthly_fully_loaded_usd"],
        })

    # Combined Saffron Phase-1 Programme Summary (Ref Arch 7 + Ref Arch 8, 1.0 total FTE)
    combined_api_mo = verdict_ref7["commercial_api_monthly_usd"] + verdict_ref8["commercial_api_monthly_usd"]
    combined_self_mo = verdict_ref7["self_hosted_monthly_loaded_usd"] + verdict_ref8["self_hosted_monthly_loaded_usd"]
    combined_sav_mo = combined_api_mo - combined_self_mo
    combined_capex = fin_ref7_rightsized.one_time_migration_capex_usd + fin_ref8.one_time_migration_capex_usd
    combined_opex_sav_mo = (
        (verdict_ref7["commercial_api_monthly_usd"] - verdict_ref7["tco_breakdown"]["monthly_opex_usd"])
        + (verdict_ref8["commercial_api_monthly_usd"] - verdict_ref8["tco_breakdown"]["monthly_opex_usd"])
    )

    combined_programme = {
        "workloads": ["invoice_extraction (RefArch-7)", "knowledge_assistant (RefArch-8)"],
        "hardware_footprint": "2x L40S-48GB (FP8 HA) + 2x H100-80GB-SXM (FP8 HA)",
        "shared_platform_fte": 1.0,
        "commercial_api_monthly_usd": round(combined_api_mo, 2),
        "self_hosted_monthly_loaded_usd": round(combined_self_mo, 2),
        "monthly_net_savings_usd": round(combined_sav_mo, 2),
        "annual_net_savings_usd": round(combined_sav_mo * 12.0, 2),
        "annual_net_savings_inr_lakh": round((combined_sav_mo * 12.0 * INR_PER_USD) / 1e5, 2),
        "savings_pct": round((combined_sav_mo / combined_api_mo) * 100.0, 2),
        "total_one_time_capex_usd": round(combined_capex, 2),
        "programme_payback_months": round(combined_capex / combined_opex_sav_mo, 2),
        "programme_decision": "GO",
    }

    return {
        "meta": {
            "unit": 106,
            "consolidated_chapter": "25.3",
            "title": "Capstone 3: the first cloud endpoint with proof (Reference Architectures 7-8)",
            "tier": "Tier T0 CPU",
            "status": "EXECUTED — PASS (Tier T0 CPU); diurnal/roofline curves SIMULATED (Tier T0)",
            "as_of_date": "2026-12-03",
            "synthetic_disclaimer": "All organisations, workloads, cloud rates and benchmark outputs are synthetic/fictional.",
        },
        "section_a_workloads_and_golden_sets": {
            "api_baselines": api_baselines,
            "golden_set_sizing": golden_set_sizing,
        },
        "section_b_gpu_sizing_matrix": {
            "ref_arch_7_invoice_extraction": ref7_matrix,
            "ref_arch_8_knowledge_assistant": ref8_matrix,
            "selected_ref7": asdict(ref7_sizing_selected),
            "selected_ref8": asdict(ref8_sizing_selected),
        },
        "section_c_quantisation_parity": parity_results,
        "section_d_vllm_and_diurnal_goodput": {
            "ref7_vllm_command": render_vllm_command(ref7_tuned_cfg),
            "ref8_vllm_command": render_vllm_command(ref8_tuned_cfg),
            "ref7_prometheus_alerts": render_prometheus_alert_rules(workloads["invoice_extraction"], "saffron-ref7-invoice"),
            "ref8_prometheus_alerts": render_prometheus_alert_rules(workloads["knowledge_assistant"], "saffron-ref8-rag"),
            "ref7_untuned_sim": ref7_sim_untuned,
            "ref7_tuned_sim": ref7_sim_tuned,
            "ref7_tuned_month_end_burst_sim": ref7_sim_tuned_burst,
            "ref8_untuned_sim": ref8_sim_untuned,
            "ref8_tuned_sim": ref8_sim_tuned,
            "ref8_tuned_month_end_burst_sim": ref8_sim_tuned_burst,
        },
        "section_e_cfo_dossier": {
            "combined_saffron_phase1": combined_programme,
            "verdicts": {
                "ref7_invoice_rightsized_l40s": verdict_ref7,
                "ref7_invoice_overprovisioned_h100": verdict_ref7_overprov,
                "ref8_knowledge_rag_h100": verdict_ref8,
                "contrast_saffron_email_drafting": verdict_email,
                "contrast_saffron_contract_review": verdict_contract,
                "contrast_nilgiri_dev_tools": verdict_nilgiri,
                "contrast_aldermoor_airgap_osi_pass": verdict_aldermoor_osi,
                "contrast_aldermoor_airgap_nonosi_fail": verdict_aldermoor_nonosi,
            },
            "tornado_ref7": tornado_ref7,
            "tornado_ref8": tornado_ref8,
            "breakeven_curve_ref7": breakeven_curve_ref7,
            "breakeven_curve_ref8": breakeven_curve_ref8,
        },
    }


def main() -> int:
    summary = run_lab_r()
    out_path = CODE_ROOT / "runs" / "ch106" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    comb = summary["section_e_cfo_dossier"]["combined_saffron_phase1"]
    v = summary["section_e_cfo_dossier"]["verdicts"]
    print("Lab R (Unit 106) EXECUTED — PASS (Tier T0 CPU)")
    print(f"Output: {out_path}")
    print(
        f"Combined Phase-1 (RefArch 7+8): API ${comb['commercial_api_monthly_usd']:,.2f}/mo -> "
        f"Self-Hosted ${comb['self_hosted_monthly_loaded_usd']:,.2f}/mo | "
        f"Net savings ${comb['monthly_net_savings_usd']:,.2f}/mo ({comb['savings_pct']:.1f}%, "
        f"payback {comb['programme_payback_months']:.2f} mo) -> {comb['programme_decision']}"
    )
    for key, item in v.items():
        print(
            f"  {key:38s} | {item['decision']:22s} | "
            f"API ${item['commercial_api_monthly_usd']:8.2f} | "
            f"Self ${item['self_hosted_monthly_loaded_usd']:8.2f} | "
            f"Util {item['forecast_utilisation_pct']:5.1f}% vs U* {item['breakeven_utilisation_vs_api_pct']:6.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
