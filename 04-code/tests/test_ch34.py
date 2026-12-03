"""Comprehensive pytest suite for Chapter 34 (shlh.multimodal & Lab 34.1 / Lab D).

Covers:
- ViT patch tokenisation exact arithmetic, ceiling alignment, and dynamic tiling grids
- Prefill compute (ViT + LLM linear + quadratic attention) and decimal/binary KV-cache units
- Document understanding pipeline evaluation, determinism, arithmetic invariants, and hybrid dominance
- Aldermoor air-gapped OSI clinical form extraction invariants
- Live CPU Matryoshka truncation, INT8/Binary quantisation compression, and oversampled rescoring
- Cross-encoder reranker FLOPs, SLA budget K_max monotonicity, and audio/voice latency checks
- Edge/mobile/browser memory, maxBufferSize, thermal throttling, and battery arithmetic
- End-to-end Lab 34.1 execution and JSON schema verification
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.multimodal.documents import (
    SAFFRON_ERROR_COST_USD,
    SAFFRON_MONTHLY_INVOICES,
    evaluate_aldermoor_clinical_forms,
    evaluate_saffron_invoice_pipelines,
)
from shlh.multimodal.edge import (
    canonical_edge_devices,
    canonical_edge_models,
    evaluate_edge_feasibility,
    evaluate_edge_matrix,
)
from shlh.multimodal.retrieval_models import (
    EmbeddingConfig,
    bytes_per_embedding_vector,
    canonical_rerankers,
    compute_embedding_footprint,
    compute_reranker_budget,
    evaluate_audio_transcription_workload,
    evaluate_voice_turn_latency,
    simulate_matryoshka_quantisation_tradeoff,
)
from shlh.multimodal.vision import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    a4_pixels_at_dpi,
    canonical_hardware_profiles,
    canonical_vlm_specs,
    compute_dynamic_tiling,
    compute_kv_cache_bytes,
    compute_visual_tokens_native,
    profile_vlm_prefill,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# --- 1. Vision Tokenisation, Tiling & Prefill/KV-Memory Tests ---


def test_native_visual_tokens_exact_divisible() -> None:
    # 448x448 with P=14, r=2 -> ceil(448/14)=32 patches/side -> (32*32)/4 = 256 visual tokens
    res = compute_visual_tokens_native(448, 448, patch_size=14, spatial_merge=2, overhead_tokens=2)
    assert res.total_patches == 1024
    assert res.visual_tokens_raw == 256.0
    assert res.visual_tokens == 256
    assert res.total_image_tokens == 258


def test_native_visual_tokens_non_divisible_padding() -> None:
    # 300x300 with P=14 -> ceil(300/14)=22 patches/side (divisible by r=2) -> 11*11 = 121 tokens
    res = compute_visual_tokens_native(300, 300, patch_size=14, spatial_merge=2)
    assert res.visual_tokens == 121
    assert res.visual_tokens_raw == 121.0

    # 290x290 with P=14 -> ceil(290/14)=21 patches/side -> padded to 22 for r=2 -> 121 padded vs 110.25 raw
    res_odd = compute_visual_tokens_native(290, 290, patch_size=14, spatial_merge=2)
    assert res_odd.visual_tokens_raw == pytest.approx(110.25)
    assert res_odd.visual_tokens == 121


def test_native_visual_tokens_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_visual_tokens_native(0, 448, 14, 2)
    with pytest.raises(ValueError):
        compute_visual_tokens_native(448, 448, 0, 2)
    with pytest.raises(ValueError):
        a4_pixels_at_dpi(-150)


def test_a4_dpi_scaling_and_dynamic_tiling_bounds() -> None:
    spec = canonical_vlm_specs()["gemma4_31b_fp8"]
    w150, h150 = a4_pixels_at_dpi(150)
    w300, h300 = a4_pixels_at_dpi(300)
    assert w150 == 1240 and h150 == 1754
    assert w300 == 2480 and h300 == 3508

    t_fixed = compute_dynamic_tiling(w300, h300, spec, strategy="fixed_resize")
    t_dyn = compute_dynamic_tiling(w300, h300, spec, strategy="dynamic_tiling")
    t_nat = compute_dynamic_tiling(w300, h300, spec, strategy="native")

    assert t_fixed.visual_tokens == 256
    assert 1 <= t_dyn.highres_tiles <= spec.max_tiles
    assert t_dyn.total_tiles == t_dyn.highres_tiles + 1  # thumbnail included
    assert t_fixed.visual_tokens < t_dyn.visual_tokens < t_nat.visual_tokens
    assert t_dyn.effective_dpi_scale > t_fixed.effective_dpi_scale


def test_kv_cache_decimal_vs_binary_and_sliding_window() -> None:
    spec = canonical_vlm_specs()["gemma4_31b_fp8"]
    # Gemma 4 31B: 10 global layers, 50 sliding-window (W=1024), kv_heads=8, head_dim=256, BF16 (2 B)
    # bytes_per_layer_per_token = 2 * 8 * 256 * 2 = 8,192 B
    # At seq_len = 2048: global = 10 * 2048 = 20,480; sliding = 50 * 1024 = 51,200; total = 71,680 * 8192 = 587,202,560 B
    kv_bytes = compute_kv_cache_bytes(spec, 2048)
    assert kv_bytes == 587_202_560

    hw = canonical_hardware_profiles()["h100_80gb"]
    prof = profile_vlm_prefill(spec, hw, dpi=200, pages=1)
    assert prof.kv_cache_gb == pytest.approx(prof.kv_cache_bytes / BYTES_PER_GB, rel=1e-4)
    assert prof.kv_cache_gib == pytest.approx(prof.kv_cache_bytes / BYTES_PER_GIB, rel=1e-4)
    assert prof.kv_cache_gb > prof.kv_cache_gib  # decimal GB always numerically larger than binary GiB
    assert prof.headroom_after_weights_gb == pytest.approx(41.3, abs=0.01)


def test_moe_vlm_prefills_faster_than_dense_vlm() -> None:
    specs = canonical_vlm_specs()
    hw = canonical_hardware_profiles()["h100_80gb"]
    p_dense = profile_vlm_prefill(specs["gemma4_31b_fp8"], hw, dpi=200, pages=3)
    p_moe = profile_vlm_prefill(specs["gemma4_26b_a4b_fp8"], hw, dpi=200, pages=3)
    assert p_moe.llm_linear_gflops < p_dense.llm_linear_gflops * 0.2
    assert p_moe.total_prefill_time_ms < p_dense.total_prefill_time_ms
    assert p_moe.kv_cache_bytes < p_dense.kv_cache_bytes


def test_unknown_tiling_strategy_raises() -> None:
    spec = canonical_vlm_specs()["gemma4_31b_fp8"]
    with pytest.raises(ValueError):
        compute_dynamic_tiling(1000, 1400, spec, strategy="invalid_mode")


# --- 2. Document Understanding & Saffron/Aldermoor Economics Tests ---


def test_saffron_invoice_benchmark_determinism_and_invariants() -> None:
    run1 = evaluate_saffron_invoice_pipelines(seed=20261203)
    run2 = evaluate_saffron_invoice_pipelines(seed=20261203)
    assert run1 == run2
    assert len(run1.pipelines) == 5
    for p in run1.pipelines:
        assert sum(s.sample_invoices for s in p.stratum_breakdown) == 2_000
        assert 0.0 < p.weighted_field_f1 <= 1.0
        assert p.monthly_total_economic_cost_usd == pytest.approx(
            p.monthly_compute_cost_usd + p.monthly_error_cost_usd, abs=0.02
        )
        assert p.monthly_total_economic_cost_inr == pytest.approx(
            p.monthly_total_economic_cost_usd * 90.0, abs=10.0
        )


def test_ocr_degrades_sharply_on_stamps_and_handwriting_while_vlm_holds() -> None:
    bench = evaluate_saffron_invoice_pipelines(seed=20261203)
    ocr = next(p for p in bench.pipelines if p.pipeline_id == "ocr_plus_text_llm")
    vlm = next(p for p in bench.pipelines if p.pipeline_id == "vlm_gemma4_31b")

    ocr_s1 = next(s for s in ocr.stratum_breakdown if s.stratum_id == "S1_clean_digital")
    ocr_s4 = next(s for s in ocr.stratum_breakdown if s.stratum_id == "S4_handwritten_marginalia")
    vlm_s4 = next(s for s in vlm.stratum_breakdown if s.stratum_id == "S4_handwritten_marginalia")

    assert ocr_s1.field_f1 > 0.98
    assert ocr_s4.field_f1 < 0.75  # severe OCR degradation on handwritten marginalia
    assert vlm_s4.field_f1 > ocr_s4.field_f1 + 0.15


def test_hybrid_cascade_wins_total_economic_cost() -> None:
    bench = evaluate_saffron_invoice_pipelines(
        golden_set_size=2_000,
        monthly_invoices=SAFFRON_MONTHLY_INVOICES,
        error_cost_usd=SAFFRON_ERROR_COST_USD,
        seed=20261203,
    )
    assert bench.recommended_pipeline_id == "hybrid_ocr_gemma4_31b"
    assert bench.monthly_savings_vs_api_usd > 0.0
    assert bench.monthly_savings_vs_pure_ocr_usd > 0.0

    ocr = next(p for p in bench.pipelines if p.pipeline_id == "ocr_plus_text_llm")
    hybrid = next(p for p in bench.pipelines if p.pipeline_id == "hybrid_ocr_gemma4_31b")
    # Pure OCR looks cheaper on GPU bills but loses heavily on error cost
    assert ocr.monthly_compute_cost_usd < hybrid.monthly_compute_cost_usd
    assert ocr.monthly_error_cost_usd > hybrid.monthly_error_cost_usd * 2.0


def test_aldermoor_clinical_forms_fits_airgapped_node() -> None:
    res = evaluate_aldermoor_clinical_forms(monthly_forms=85_000, seed=20261203)
    assert res["checkbox_accuracy_osi_vlm"] > res["checkbox_accuracy_ocr_only"] + 0.25
    assert res["handwritten_dosage_accuracy_osi_vlm"] > res["handwritten_dosage_accuracy_ocr_only"] + 0.35
    assert res["post_gate_dosage_accuracy_with_human_review"] >= 0.98
    assert res["node_capacity_utilisation_pct"] < 25.0
    assert res["max_concurrent_forms_8gpu_node"] >= 64


# --- 3. Embeddings (Matryoshka / Quantisation), Rerankers & Audio Tests ---


def test_embedding_bytes_and_compression_ratios() -> None:
    assert bytes_per_embedding_vector(1024, "fp32") == 4096.0
    assert bytes_per_embedding_vector(1024, "fp16") == 2048.0
    assert bytes_per_embedding_vector(1024, "int8") == 1032.0  # 1024 + 8 bytes scale/offset
    assert bytes_per_embedding_vector(1024, "binary") == 128.0  # 1024 bits / 8

    fp32_res = compute_embedding_footprint(EmbeddingConfig("fp32", 1024, 1024, "fp32"), num_chunks=1_000_000)
    bin_res = compute_embedding_footprint(EmbeddingConfig("bin256", 1024, 256, "binary"), num_chunks=1_000_000)
    assert fp32_res.raw_vectors_gb == pytest.approx(4.096, abs=1e-4)
    assert bin_res.compression_ratio_vs_fp32_full == pytest.approx(128.0, abs=0.01)


def test_live_cpu_matryoshka_and_binary_rescore_improves_recall() -> None:
    rows = simulate_matryoshka_quantisation_tradeoff(
        base_dim=1024, num_docs=1000, num_queries=60, seed=20261203
    )
    by_name = {r.config_name: r for r in rows}
    assert by_name["FP32-1024d (baseline)"].recall_at_10 == pytest.approx(1.0)
    assert by_name["INT8-1024d"].recall_at_10 >= 0.97
    # Binary-1024d oversampled rescoring must strictly improve or match raw binary recall
    bin1024 = by_name["Binary-1024d"]
    assert bin1024.recall_at_10_with_rescore >= bin1024.recall_at_10
    assert bin1024.recall_at_10_with_rescore > 0.90
    # Matryoshka monotonic degradation as dimension shrinks
    assert by_name["INT8-1024d"].recall_at_10 >= by_name["INT8-512d (MRL)"].recall_at_10
    assert by_name["INT8-512d (MRL)"].recall_at_10 >= by_name["INT8-256d (MRL)"].recall_at_10


def test_cross_encoder_reranker_sla_monotonicity() -> None:
    rerankers = canonical_rerankers()
    r_small = compute_reranker_budget(rerankers["minilm_l12_33m"], "M5 Pro", achieved_tflops=21.8, sla_budget_ms=120.0)
    r_large = compute_reranker_budget(rerankers["bge_reranker_v2_m3_568m"], "M5 Pro", achieved_tflops=21.8, sla_budget_ms=120.0)
    r_large_h100 = compute_reranker_budget(rerankers["bge_reranker_v2_m3_568m"], "H100", achieved_tflops=495.0, sla_budget_ms=120.0)

    assert r_small.max_k_within_sla > r_large.max_k_within_sla
    assert r_large_h100.max_k_within_sla > r_large.max_k_within_sla * 10
    assert r_large.pair_tokens == 45 + 380 + 3


def test_saffron_audio_workload_and_voice_latency() -> None:
    audio = evaluate_audio_transcription_workload()
    # 6,000 hours * 60 min * $0.006 = $2,160.00 exact match to Ch1 case ledger
    assert audio.monthly_api_transcription_cost_usd == pytest.approx(2160.0, abs=0.01)
    assert audio.whisper_monthly_gpu_cost_usd < 400.0
    assert audio.monthly_savings_usd > 1700.0
    assert audio.audio_tokens_per_30min_meeting == 45_000
    assert audio.audio_to_text_token_expansion > 7.5

    voice_modes = evaluate_voice_turn_latency()
    assert len(voice_modes) == 3
    assert voice_modes[0].within_human_turn_budget_800ms is False
    assert voice_modes[2].within_human_turn_budget_800ms is True
    assert voice_modes[2].total_turn_latency_ms < voice_modes[0].total_turn_latency_ms


# --- 4. Edge, Mobile & Browser Feasibility Tests ---


def test_nilgiri_24gb_laptop_fits_8b_vlm_rejects_31b_vlm() -> None:
    devices = canonical_edge_devices()
    models = canonical_edge_models()
    nilgiri_laptop = devices["nilgiri_m5_pro_24gb"]

    r_8b = evaluate_edge_feasibility(nilgiri_laptop, models["qwen3_vl_8b_int4_nilgiri"])
    r_31b = evaluate_edge_feasibility(nilgiri_laptop, models["gemma4_31b_int4"])

    assert r_8b.feasible is True
    assert r_8b.headroom_gib > 3.0
    assert r_31b.feasible is False
    assert r_31b.fits_memory is False


def test_browser_webgpu_buffer_and_memory_limits() -> None:
    devices = canonical_edge_devices()
    models = canonical_edge_models()
    webgpu = devices["browser_webgpu_tab"]

    r_embed = evaluate_edge_feasibility(webgpu, models["embed_bge_small_int8"])
    r_2b = evaluate_edge_feasibility(webgpu, models["vlm_2b_int4_palettised"])
    r_8b = evaluate_edge_feasibility(webgpu, models["qwen3_vl_8b_int4_nilgiri"])

    assert r_embed.feasible is True
    assert r_2b.feasible is True
    assert r_2b.cold_download_sec > 80.0  # browser first-load download penalty
    assert r_8b.feasible is False
    assert r_8b.passes_buffer_limit is False  # 1.25 GiB > 1.0 GiB WebGPU cap


def test_mobile_thermal_throttling_and_battery_drain() -> None:
    devices = canonical_edge_devices()
    models = canonical_edge_models()
    ios = devices["ios_flagship_8gb"]
    r_2b = evaluate_edge_feasibility(ios, models["vlm_2b_int4_palettised"])

    assert r_2b.feasible is True
    assert r_2b.sustained_decode_tps == pytest.approx(r_2b.burst_decode_tps * ios.thermal_throttle_factor, abs=0.05)
    assert r_2b.energy_mwh_per_1k_tokens > 0.0
    assert 10.0 < r_2b.battery_pct_per_30min_active < 30.0


def test_edge_matrix_completeness() -> None:
    matrix = evaluate_edge_matrix()
    assert len(matrix) == len(canonical_edge_devices()) * len(canonical_edge_models())


# --- 5. Invalid Parameter Boundary Tests ---


def test_invalid_embedding_and_reranker_args_raise() -> None:
    with pytest.raises(ValueError):
        bytes_per_embedding_vector(1024, "int4_unknown")
    with pytest.raises(ValueError):
        compute_embedding_footprint(EmbeddingConfig("bad", 512, 1024, "fp32"))
    with pytest.raises(ValueError):
        compute_reranker_budget(canonical_rerankers()["minilm_l12_33m"], "bad", achieved_tflops=0.0)


# --- 6. End-to-End Lab Runner CLI & Output Schema Verification ---


def test_lab_runner_executes_and_writes_valid_summary(tmp_path: Path) -> None:
    runner = CODE_ROOT / "labs" / "ch34" / "run_ch34.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch34" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 34
    assert data["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_vlm_tiling",
        "section_b_saffron_invoices",
        "section_c_aldermoor_clinical",
        "section_d_embeddings_mrl_quant",
        "section_e_reranker_budgets",
        "section_f_speech_and_voice",
        "section_g_edge_feasibility",
    ):
        assert key in data
    assert data["section_b_saffron_invoices"]["recommended_pipeline_id"] == "hybrid_ocr_gemma4_31b"
