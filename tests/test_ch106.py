"""Rigorous unit and integration test suite for Unit 106 (Capstone 3: shlh.cap3_cloud).

Covers mathematical derivations, binary vs decimal memory units, GPU sizing across
L40S/A100/H100/H200, quantisation parity statistics, vLLM CLI/Prometheus generators,
diurnal goodput simulation, CFO break-even/tornado/GO-NO-GO gates, boundary conditions,
error handling, and Lab R end-to-end summary.json invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from labs.ch106.run_ch106 import run_lab_r
from shlh.cap3_cloud import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    GPU_CATALOGUE,
    MODEL_CATALOGUE,
    QUANT_FORMATS,
    QuantisationParityInput,
    SelfHostedFinancialInputs,
    VLLMTuningConfig,
    compute_breakeven_utilisation,
    compute_commercial_api_monthly_cost,
    compute_self_hosted_tco,
    default_workloads,
    diurnal_load_curve,
    evaluate_go_nogo,
    evaluate_quantisation_parity,
    kv_cache_bytes_per_sequence,
    model_weight_bytes,
    render_prometheus_alert_rules,
    render_vllm_command,
    required_golden_set_size,
    run_sensitivity_tornado,
    simulate_diurnal_goodput,
    size_gpu_deployment,
)


def test_decimal_gb_vs_binary_gib_conversion_exact() -> None:
    """Verify exact 10^9 vs 2^30 distinction and 7.37% gap on model weights."""
    model = MODEL_CATALOGUE["qwen3-32b-rag"]
    mem = model_weight_bytes(model, QUANT_FORMATS["FP8"])
    assert math.isclose(mem["total_bytes"], 32.5e9, rel_tol=1e-9)
    assert math.isclose(mem["decimal_gb"], 32.5, rel_tol=1e-9)
    assert math.isclose(mem["binary_gib"], 32.5e9 / BYTES_PER_GIB, rel_tol=1e-9)
    assert mem["decimal_gb"] > mem["binary_gib"]
    assert math.isclose(BYTES_PER_GIB / BYTES_PER_GB, 1.073741824, rel_tol=1e-9)


def test_awq_int4_effective_bits_includes_group_scale_metadata() -> None:
    """AWQ-INT4 with group_size=128 and 20 metadata bits must exceed nominal 4.0 bits."""
    q = QUANT_FORMATS["AWQ-INT4"]
    assert math.isclose(q.effective_bits_per_param, 4.0 + 20.0 / 128.0, rel_tol=1e-9)
    assert math.isclose(q.effective_bytes_per_param, 4.15625 / 8.0, rel_tol=1e-9)


def test_kv_cache_hybrid_sliding_window_vs_pure_global() -> None:
    """Verify exact 2 * L * n_kv * d_head * ctx * b_kv formula for hybrid and pure global models."""
    qwen = MODEL_CATALOGUE["qwen3-32b-rag"]
    kv_qwen = kv_cache_bytes_per_sequence(qwen, context_tokens=10_250, kv_bytes_per_elem=1.0)
    expected_qwen = 2 * 64 * 8 * 128 * 10_250 * 1.0
    assert math.isclose(kv_qwen["total_bytes"], expected_qwen, rel_tol=1e-9)

    gemma = MODEL_CATALOGUE["gemma4-26b-a4b-vision"]
    kv_gemma = kv_cache_bytes_per_sequence(gemma, context_tokens=2_020, kv_bytes_per_elem=1.0)
    per_layer_tok = 2 * 8 * 256 * 1.0
    expected_gemma = (7 * 2_020 + 35 * 1_024) * per_layer_tok
    assert math.isclose(kv_gemma["total_bytes"], expected_gemma, rel_tol=1e-9)


def test_kv_cache_rejects_non_positive_context() -> None:
    with pytest.raises(ValueError, match="context_tokens"):
        kv_cache_bytes_per_sequence(MODEL_CATALOGUE["qwen3-32b-rag"], 0, 2.0)


def test_a100_lacks_native_fp8_while_hopper_and_ada_support_it() -> None:
    """A100 must fall back to BF16 compute for FP8; H100/L40S/H200 use native FP8 Tensor Cores."""
    w = default_workloads()["knowledge_assistant"]
    m = MODEL_CATALOGUE["qwen3-32b-rag"]
    a100 = size_gpu_deployment(w, m, QUANT_FORMATS["FP8"], GPU_CATALOGUE["A100-80GB-SXM"], tp_size=1)
    h100 = size_gpu_deployment(w, m, QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"], tp_size=1)
    assert a100.fit_reason == "OK_W8A16_FALLBACK_NO_NATIVE_FP8"
    assert h100.fit_reason == "OK_NATIVE_FP8"
    assert h100.prefill_tok_s_per_replica > 5.0 * a100.prefill_tok_s_per_replica


def test_h200_eliminates_tp2_for_70b_fp8_beating_h100_on_monthly_cost() -> None:
    """70B FP8 cannot fit TP=1 on H100-80GB (forces TP=2), but fits TP=1 on H200-141GB for less cost."""
    w = default_workloads()["knowledge_assistant"]
    m70 = MODEL_CATALOGUE["llama3.3-70b-rag"]
    h100_tp1 = size_gpu_deployment(w, m70, QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"], tp_size=1)
    h100_tp2 = size_gpu_deployment(w, m70, QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"], tp_size=2)
    h200_tp1 = size_gpu_deployment(w, m70, QUANT_FORMATS["FP8"], GPU_CATALOGUE["H200-141GB-SXM"], tp_size=1)
    assert not h100_tp1.fits
    assert h100_tp2.fits and h200_tp1.fits
    assert h200_tp1.total_gpus_ha < h100_tp2.total_gpus_ha
    assert h200_tp1.monthly_gpu_reserved_usd < h100_tp2.monthly_gpu_reserved_usd


def test_vision_modality_gate_blocks_text_only_model() -> None:
    """Text-only model must be rejected immediately for Ref Arch 7 invoice extraction."""
    w = default_workloads()["invoice_extraction"]
    res = size_gpu_deployment(w, MODEL_CATALOGUE["qwen3-32b-rag"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["L40S-48GB"])
    assert not res.fits
    assert res.fit_reason == "MODEL_LACKS_VISION_MODALITY"


def test_golden_set_sample_size_g_star_matches_economic_formula() -> None:
    """Verify g* = (savings / calls) / error_cost and contract_review unverifiability."""
    g_contract = required_golden_set_size(2_840.0, 6_000, 400.0, discordant_rate=0.04)
    expected_g_star_pct = ((2_840.0 / 6_000.0) / 400.0) * 100.0
    assert math.isclose(g_contract["g_star_pct_pts"], expected_g_star_pct, rel_tol=1e-3)
    assert g_contract["required_paired_samples"] > 100_000

    with pytest.raises(ValueError):
        required_golden_set_size(1000.0, 0, 1.0)


def test_quantisation_parity_fp8_passes_and_awq_int4_fails() -> None:
    """Paired non-inferiority gate must pass FP8 and reject degraded AWQ-INT4."""
    fp8 = evaluate_quantisation_parity(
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
        )
    )
    assert fp8["passed"] is True
    assert fp8["failure_reasons"] == []
    assert fp8["ci95_lower_pct_pts"] >= -0.57

    awq = evaluate_quantisation_parity(
        QuantisationParityInput(
            workload_id="invoice_extraction",
            model_id="gemma4-26b-a4b-vision",
            quant_name="AWQ-INT4",
            n_samples=2_000,
            both_pass=1_886,
            baseline_only_pass=42,
            candidate_only_pass=11,
            both_fail=61,
            mean_kld=0.0418,
            json_schema_valid_rate=0.9985,
            citation_precision=1.0,
            non_inferiority_margin=0.0057,
        )
    )
    assert awq["passed"] is False
    assert any("NON_INFERIORITY_FAIL" in r for r in awq["failure_reasons"])
    assert any("KLD_EXCEEDS_LIMIT" in r for r in awq["failure_reasons"])


def test_quantisation_parity_rejects_mismatched_contingency_sum() -> None:
    with pytest.raises(ValueError, match="Contingency table sum"):
        evaluate_quantisation_parity(
            QuantisationParityInput(
                workload_id="x", model_id="m", quant_name="FP8",
                n_samples=100, both_pass=50, baseline_only_pass=10,
                candidate_only_pass=10, both_fail=10,
                mean_kld=0.01, json_schema_valid_rate=1.0,
                citation_precision=1.0, non_inferiority_margin=0.01,
            )
        )


def test_diurnal_load_curve_normalisation_and_pmr() -> None:
    """24-hour diurnal curve must have mean ~1.0, peak ~PMR, and reject PMR < 1."""
    curve = diurnal_load_curve(2.60)
    assert len(curve) == 24
    assert math.isclose(sum(curve) / 24.0, 1.0, abs_tol=1e-3)
    assert math.isclose(max(curve), 2.60, abs_tol=0.05)
    assert min(curve) > 0.0
    assert diurnal_load_curve(1.0) == [1.0] * 24
    with pytest.raises(ValueError, match="pmr"):
        diurnal_load_curve(0.8)


def test_vllm_command_and_prometheus_alerts_invariants() -> None:
    """Verify rendered vLLM CLI flags and PromQL alert schema."""
    w = default_workloads()["invoice_extraction"]
    cfg = VLLMTuningConfig(
        model_id="saffron/gemma4-26b-a4b-vision-fp8",
        quant_name="FP8",
        tp_size=1,
        replicas=2,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        guided_decoding_backend="xgrammar",
    )
    cmd = render_vllm_command(cfg)
    assert "--enable-prefix-caching" in cmd
    assert "--enable-chunked-prefill" in cmd
    assert "--guided-decoding-backend" in cmd and "xgrammar" in cmd
    assert "--quantization" in cmd and "fp8" in cmd

    alerts = render_prometheus_alert_rules(w, "saffron-ref7-invoice")
    assert len(alerts["alerts"]) == 4
    assert "vllm:time_to_first_token_seconds_bucket" in alerts["metrics_scraped"]
    assert any("TTFT_P95_Breach" in a["name"] for a in alerts["alerts"])


def test_chunked_prefill_and_prefix_caching_rescue_rag_goodput() -> None:
    """On 9,000-token RAG prompts, tuned vLLM must sharply cut peak TPOT and raise goodput."""
    w = default_workloads()["knowledge_assistant"]
    m = MODEL_CATALOGUE["qwen3-32b-rag"]
    q = QUANT_FORMATS["FP8"]
    g = GPU_CATALOGUE["H100-80GB-SXM"]

    untuned = simulate_diurnal_goodput(
        w, m, q, g,
        VLLMTuningConfig(m.model_id, "FP8", 1, 2, enable_prefix_caching=False, enable_chunked_prefill=False, guided_decoding_backend="none"),
    )
    tuned = simulate_diurnal_goodput(
        w, m, q, g,
        VLLMTuningConfig(m.model_id, "FP8", 1, 2, enable_prefix_caching=True, enable_chunked_prefill=True, max_num_batched_tokens=4096, guided_decoding_backend="none"),
    )
    assert tuned["peak_tpot_p95_ms"] < untuned["peak_tpot_p95_ms"] * 0.5
    assert tuned["peak_ttft_p95_ms"] < untuned["peak_ttft_p95_ms"]
    assert tuned["peak_hour_goodput_pct"] > 99.0
    assert untuned["peak_hour_goodput_pct"] < 70.0


def test_guided_json_eliminates_schema_retries_on_ref7() -> None:
    """Guided JSON must remove 6% schema retries and lift peak goodput above 99.5%."""
    w = default_workloads()["invoice_extraction"]
    m = MODEL_CATALOGUE["gemma4-26b-a4b-vision"]
    q = QUANT_FORMATS["FP8"]
    g = GPU_CATALOGUE["L40S-48GB"]

    untuned = simulate_diurnal_goodput(
        w, m, q, g,
        VLLMTuningConfig(m.model_id, "FP8", 1, 2, enable_prefix_caching=False, enable_chunked_prefill=False, guided_decoding_backend="none"),
    )
    tuned = simulate_diurnal_goodput(
        w, m, q, g,
        VLLMTuningConfig(m.model_id, "FP8", 1, 2, enable_prefix_caching=True, enable_chunked_prefill=True, guided_decoding_backend="xgrammar"),
    )
    assert tuned["peak_hour_goodput_pct"] > untuned["peak_hour_goodput_pct"]
    assert tuned["mean_gpu_util_pct"] < untuned["mean_gpu_util_pct"]
    assert tuned["peak_hour_goodput_pct"] >= 99.5


def test_commercial_api_baseline_reconciles_with_chapter_1() -> None:
    """Synthetic API monthly spend must align closely with Chapter 1's triage.csv."""
    wl = default_workloads()
    inv = compute_commercial_api_monthly_cost(wl["invoice_extraction"])
    ka = compute_commercial_api_monthly_cost(wl["knowledge_assistant"])
    em = compute_commercial_api_monthly_cost(wl["email_drafting"])
    cr = compute_commercial_api_monthly_cost(wl["contract_review"])
    # Within 1.5% of Chapter 1 stochastic run (6328, 27739, 803, 4350)
    assert 6_250 <= inv["total_commercial_api_usd"] <= 6_450
    assert 27_300 <= ka["total_commercial_api_usd"] <= 28_000
    assert 790 <= em["total_commercial_api_usd"] <= 830
    assert 4_250 <= cr["total_commercial_api_usd"] <= 4_450


def test_breakeven_utilisation_exact_identity() -> None:
    """At utilisation U == U*, scaled API spend must exactly equal self-hosted TCO."""
    w = default_workloads()["knowledge_assistant"]
    sizing = size_gpu_deployment(w, MODEL_CATALOGUE["qwen3-32b-rag"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"])
    fin = SelfHostedFinancialInputs(0.60, 580.0, 740.0, 14_400.0)
    api = compute_commercial_api_monthly_cost(w)
    tco = compute_self_hosted_tco(w, sizing, fin)
    be = compute_breakeven_utilisation(w, sizing, tco, api)

    ratio = be["breakeven_utilisation_vs_api_pct"] / sizing.avg_utilisation_pct
    api_at_be = compute_commercial_api_monthly_cost(w, traffic_multiplier=ratio)
    assert math.isclose(api_at_be["total_commercial_api_usd"], tco["monthly_fully_loaded_usd"], rel_tol=1e-2)


def test_sensitivity_tornado_sorted_descending_and_identifies_api_cut_risk() -> None:
    """Tornado must be sorted by swing descending and expose Ref7's -50% API price cut risk."""
    wl = default_workloads()
    s7 = size_gpu_deployment(wl["invoice_extraction"], MODEL_CATALOGUE["gemma4-26b-a4b-vision"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["L40S-48GB"])
    t7 = run_sensitivity_tornado(wl["invoice_extraction"], s7, SelfHostedFinancialInputs(0.40, 420.0, 0.0, 7_200.0))
    swings = [r["swing_usd"] for r in t7]
    assert swings == sorted(swings, reverse=True)
    api_row = next(r for r in t7 if "API price" in r["driver"])
    assert api_row["stays_positive_in_downside"] is False

    s8 = size_gpu_deployment(wl["knowledge_assistant"], MODEL_CATALOGUE["qwen3-32b-rag"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"])
    t8 = run_sensitivity_tornado(wl["knowledge_assistant"], s8, SelfHostedFinancialInputs(0.60, 580.0, 740.0, 14_400.0))
    assert all(r["stays_positive_in_downside"] for r in t8)


def test_go_nogo_rightsized_ref7_go_vs_overprovisioned_h100_nogo() -> None:
    """GPU SKU right-sizing must flip Ref Arch 7 from NO-GO (overprovisioned H100) to GO (L40S)."""
    w = default_workloads()["invoice_extraction"]
    m = MODEL_CATALOGUE["gemma4-26b-a4b-vision"]
    q = QUANT_FORMATS["FP8"]

    s_l40s = size_gpu_deployment(w, m, q, GPU_CATALOGUE["L40S-48GB"])
    v_go = evaluate_go_nogo(w, m.is_osi, True, True, True, 99.8, s_l40s, SelfHostedFinancialInputs(0.40, 420.0, 0.0, 7_200.0))
    assert v_go["decision"] == "GO"
    assert v_go["failed_gates"] == []

    s_h100 = size_gpu_deployment(w, m, q, GPU_CATALOGUE["H100-80GB-SXM"])
    v_nogo = evaluate_go_nogo(w, m.is_osi, True, True, True, 99.6, s_h100, SelfHostedFinancialInputs(1.00, 520.0, 0.0, 9_600.0))
    assert v_nogo["decision"] == "NO_GO"
    assert "gate_3_financial_return_or_mandate" in v_nogo["failed_gates"]


def test_nilgiri_labs_fails_oncall_capacity_gate() -> None:
    """6-person startup with 4-person on-call rota must fail Gate 6 operational capacity."""
    w = default_workloads()["nilgiri_dev_tools"]
    m = MODEL_CATALOGUE["qwen3-32b-rag"]
    s = size_gpu_deployment(w, m, QUANT_FORMATS["FP8"], GPU_CATALOGUE["L40S-48GB"])
    v = evaluate_go_nogo(w, True, True, True, True, 99.5, s, SelfHostedFinancialInputs(0.50, 320.0, 0.0, 6_000.0))
    assert v["decision"] == "NO_GO"
    assert "gate_6_operational_oncall_capacity" in v["failed_gates"]
    assert v["oncall_headcount_fraction"] > 0.25


def test_aldermoor_airgap_enforces_strict_osi_licence_gate() -> None:
    """Aldermoor air-gap mandates self-hosting for Apache-2.0 but blocks custom Llama licence."""
    w = default_workloads()["aldermoor_clinical_rag"]
    fin = SelfHostedFinancialInputs(0.60, 950.0, 650.0, 22_000.0)

    s_osi = size_gpu_deployment(w, MODEL_CATALOGUE["qwen3-32b-rag"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"])
    v_pass = evaluate_go_nogo(w, True, False, True, True, 99.4, s_osi, fin)
    assert v_pass["decision"] == "GO_SOVEREIGNTY_MANDATED"

    s_non = size_gpu_deployment(w, MODEL_CATALOGUE["llama3.3-70b-rag"], QUANT_FORMATS["FP8"], GPU_CATALOGUE["H100-80GB-SXM"], tp_size=2)
    v_fail = evaluate_go_nogo(w, False, True, True, True, 99.2, s_non, fin)
    assert v_fail["decision"] == "NO_GO"
    assert v_fail["failed_gates"] == ["gate_5_licence_and_sovereignty"]


def test_invalid_sizing_parameters_raise_value_error() -> None:
    w = default_workloads()["invoice_extraction"]
    m = MODEL_CATALOGUE["gemma4-26b-a4b-vision"]
    q = QUANT_FORMATS["FP8"]
    g = GPU_CATALOGUE["L40S-48GB"]
    with pytest.raises(ValueError, match="tp_size"):
        size_gpu_deployment(w, m, q, g, tp_size=0)
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        size_gpu_deployment(w, m, q, g, gpu_memory_utilization=0.99)


def test_lab_r_runner_output_determinism_and_schema() -> None:
    """Verify runs/ch106/summary.json exists, matches fresh deterministic run, and passes invariants."""
    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch106" / "summary.json"
    assert summary_path.exists(), "Run labs/ch106/run_ch106.py before running pytest"
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    fresh = run_lab_r()
    assert on_disk == fresh

    verdicts = on_disk["section_e_cfo_dossier"]["verdicts"]
    assert verdicts["ref7_invoice_rightsized_l40s"]["decision"] == "GO"
    assert verdicts["ref7_invoice_overprovisioned_h100"]["decision"] == "NO_GO"
    assert verdicts["ref8_knowledge_rag_h100"]["decision"] == "GO"
    assert verdicts["contrast_saffron_email_drafting"]["decision"] == "NO_GO"
    assert verdicts["contrast_saffron_contract_review"]["decision"] == "NO_GO"
    assert verdicts["contrast_nilgiri_dev_tools"]["decision"] == "NO_GO"
    assert verdicts["contrast_aldermoor_airgap_osi_pass"]["decision"] == "GO_SOVEREIGNTY_MANDATED"
    assert verdicts["contrast_aldermoor_airgap_nonosi_fail"]["decision"] == "NO_GO"
