"""Rigorous pytest suite for Unit 44 (shlh.poolserve & Lab G / run_ch44.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from labs.ch44.run_ch44 import run_all
from shlh.poolserve import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    GenerativeInterferenceProfile,
    analyze_asr_batch_queue,
    asr_model_catalogue,
    embedding_model_catalogue,
    generate_bimodal_workload,
    hardware_catalogue,
    prefill_batch_latency,
    rag_ttft_breakdown,
    rerank_latency,
    reranker_model_catalogue,
    simulate_colocation_interference,
    simulate_token_bucket_batcher,
    size_image_embedding_cache,
    solve_max_k_for_budget,
    vector_index_footprint,
    vision_encoder_catalogue,
    vision_request_cost,
)


def test_hardware_decimal_gb_vs_binary_gib_and_ridge_point() -> None:
    hw = hardware_catalogue()["h100_sxm_80gb"]
    expected_gib = (80.0 * BYTES_PER_GB) / BYTES_PER_GIB
    assert math.isclose(hw.vram_gib, expected_gib, rel_tol=1e-9)
    assert hw.vram_gib < hw.vram_gb  # 80 GB decimal == 74.51 GiB binary
    expected_ridge = (hw.effective_tflops_bf16 * 1e12) / (hw.effective_bw_gb_s * BYTES_PER_GB)
    assert math.isclose(hw.ridge_point_flop_per_byte, expected_ridge, rel_tol=1e-9)
    assert math.isclose(hw.monthly_cost_usd, hw.hourly_cost_usd * 730.0, rel_tol=1e-9)


def test_embedding_non_embed_params_separation() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    assert bge.non_embed_params_millions < bge.params_millions
    assert bge.active_weight_bytes < bge.total_weight_bytes
    assert math.isclose(bge.weight_gb, 568.0 * 2.0 / 1000.0, rel_tol=1e-9)
    assert math.isclose(bge.weight_gib, bge.total_weight_bytes / BYTES_PER_GIB, rel_tol=1e-9)


def test_prefill_roofline_memory_to_compute_transition() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    l4 = hardware_catalogue()["l4_24gb"]
    small = prefill_batch_latency(bge, l4, [32], unpadded=True)
    large = prefill_batch_latency(bge, l4, [512] * 16, unpadded=True)
    assert small.regime == "memory_bound"
    assert large.regime == "compute_bound"
    assert large.arithmetic_intensity > l4.ridge_point_flop_per_byte
    assert large.throughput_tok_s > small.throughput_tok_s * 5.0


def test_prefill_unpadded_vs_padded_waste_exact_math() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    l4 = hardware_catalogue()["l4_24gb"]
    lengths = [32] * 15 + [1024]
    padded = prefill_batch_latency(bge, l4, lengths, unpadded=False)
    unpadded = prefill_batch_latency(bge, l4, lengths, unpadded=True)

    assert padded.active_tokens == 1504
    assert padded.padded_tokens == 16 * 1024
    expected_waste = (16 * 1024 - 1504) / (16 * 1024)
    assert math.isclose(padded.padding_waste_fraction, expected_waste, rel_tol=1e-9)
    assert unpadded.padding_waste_fraction == 0.0
    assert padded.total_ms / unpadded.total_ms > 10.0


def test_causal_attention_halves_attention_flops() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    qwen = embedding_model_catalogue()["qwen3_embed_0.6b"]
    l40s = hardware_catalogue()["l40s_48gb"]
    # Directly verify formula for causal vs bidirectional attention factor
    r_bi = prefill_batch_latency(bge, l40s, [1024], unpadded=True)
    r_ca = prefill_batch_latency(qwen, l40s, [1024], unpadded=True)
    assert math.isclose(r_bi.attention_flops, 4.0 * bge.num_layers * bge.hidden_dim * (1024**2), rel_tol=1e-9)
    assert math.isclose(r_ca.attention_flops, 0.5 * 4.0 * qwen.num_layers * qwen.hidden_dim * (1024**2), rel_tol=1e-9)


def test_prefill_validation_errors() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    l4 = hardware_catalogue()["l4_24gb"]
    with pytest.raises(ValueError):
        prefill_batch_latency(bge, l4, [])
    with pytest.raises(ValueError):
        prefill_batch_latency(bge, l4, [0, 32])
    with pytest.raises(ValueError):
        prefill_batch_latency(bge, l4, [bge.max_seq_len + 1])


def test_token_bucket_batcher_beats_sequence_padded_under_load() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    l4 = hardware_catalogue()["l4_24gb"]
    arr, lens = generate_bimodal_workload(num_requests=1000, arrival_rate_rps=160.0, seed=42)
    sim_pad = simulate_token_bucket_batcher(
        bge, l4, arr, lens, policy="sequence_padded", max_batch_sequences=32, max_batch_tokens=8192
    )
    sim_tok = simulate_token_bucket_batcher(
        bge, l4, arr, lens, policy="token_bucket_unpadded", max_batch_sequences=64, max_batch_tokens=8192
    )
    assert sim_pad.padding_waste_fraction > 0.65
    assert sim_tok.padding_waste_fraction == 0.0
    assert sim_pad.saturated is True
    assert sim_tok.saturated is False
    assert sim_tok.p99_latency_ms < sim_pad.p99_latency_ms / 10.0


def test_vector_index_footprint_monotonicity_and_hnsw_wall() -> None:
    n = 12_000_000
    fp32 = vector_index_footprint(n, 1024, "fp32", hnsw_m=16)
    fp16 = vector_index_footprint(n, 1024, "fp16", hnsw_m=16)
    int8_1024 = vector_index_footprint(n, 1024, "int8", hnsw_m=16)
    int8_512 = vector_index_footprint(n, 512, "int8", hnsw_m=16)
    bin_512 = vector_index_footprint(n, 512, "binary", hnsw_m=16)

    assert fp32.total_bytes > fp16.total_bytes > int8_1024.total_bytes > int8_512.total_bytes > bin_512.total_bytes
    assert math.isclose(fp32.compression_vs_fp32_full, 1.0, rel_tol=1e-9)
    assert bin_512.compression_vs_fp32_full > 15.0
    # At 512-dim binary (64 B payload), HNSW graph + metadata (205 B) dominates storage!
    assert bin_512.bytes_per_vector_hnsw > bin_512.bytes_per_vector_raw * 3.0
    assert math.isclose(fp32.total_gib, fp32.total_bytes / BYTES_PER_GIB, rel_tol=1e-9)


def test_vector_index_validation_errors() -> None:
    with pytest.raises(ValueError):
        vector_index_footprint(0, 1024, "fp32")
    with pytest.raises(ValueError):
        vector_index_footprint(100, -1, "fp32")
    with pytest.raises(ValueError):
        vector_index_footprint(100, 512, "int4")  # type: ignore[arg-type]


def test_reranker_latency_monotonic_in_k_and_doc_length() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    l4 = hardware_catalogue()["l4_24gb"]
    r20 = rerank_latency(rr, l4, 20, 64, 512)
    r40 = rerank_latency(rr, l4, 40, 64, 512)
    r100 = rerank_latency(rr, l4, 100, 64, 512)
    r40_long = rerank_latency(rr, l4, 40, 64, 768)

    assert r20.total_rerank_ms < r40.total_rerank_ms < r100.total_rerank_ms
    assert r40_long.total_rerank_ms > r40.total_rerank_ms
    assert math.isclose(r40.t_pair_ms * 40, r40.total_rerank_ms, rel_tol=1e-9)


def test_reranker_validation_errors() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    l4 = hardware_catalogue()["l4_24gb"]
    with pytest.raises(ValueError):
        rerank_latency(rr, l4, 0, 64, 512)
    with pytest.raises(ValueError):
        rerank_latency(rr, l4, 10, 64, 9000)
    with pytest.raises(ValueError):
        rerank_latency(rr, l4, 10, 64, 512, max_batch_tokens=200)


def test_topk_solver_exact_boundary() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    l40s = hardware_catalogue()["l40s_48gb"]
    sol = solve_max_k_for_budget(rr, l40s, query_tokens=64, doc_tokens=768, budget_ms=150.0)
    assert sol.max_k > 0
    assert sol.achieved_ms <= 150.0
    assert sol.exceeds_budget_at_k100 is True
    # Confirm K* + 1 strictly exceeds the 150 ms budget
    next_k = rerank_latency(rr, l40s, sol.max_k + 1, 64, 768)
    assert next_k.total_rerank_ms > 150.0


def test_rag_ttft_waterfall_identities() -> None:
    wf = rag_ttft_breakdown(5.8, 14.0, 951.2, 420.0, 18.0, sla_target_ms=800.0)
    assert math.isclose(wf.total_ttft_ms, 5.8 + 14.0 + 951.2 + 420.0 + 18.0, rel_tol=1e-9)
    assert math.isclose(wf.rerank_share_pct, (951.2 / wf.total_ttft_ms) * 100.0, rel_tol=1e-9)
    assert wf.meets_sla is False
    with pytest.raises(ValueError):
        rag_ttft_breakdown(-1.0, 14.0, 100.0, 420.0)


def test_vision_encoder_dynamic_tiling_and_merge_math() -> None:
    siglip = vision_encoder_catalogue()["siglip_400m_tile448"]
    l40s = hardware_catalogue()["l40s_48gb"]
    h100 = hardware_catalogue()["h100_sxm_80gb"]

    # 896x1344 -> 2x3 = 6 tiles + 1 thumbnail = 7 tiles
    # 448/14 = 32 patches/side -> 1024 raw patches/tile -> 256 merged tokens/tile (2x2 merge)
    vc = vision_request_cost(siglip, l40s, 896, 1344, llm_active_params_billions=31.0, llm_prefill_hw=h100)
    assert vc.num_tiles == 7
    assert vc.raw_patches_total == 7 * 1024
    assert vc.merged_visual_tokens == 7 * 256
    # Embedding size: 1792 * 5120 * 2 bytes = 18,350,080 B = 18.35008 MB = 17.5 MiB
    assert math.isclose(vc.projector_embedding_mb, 18.35008, rel_tol=1e-6)
    assert math.isclose(vc.projector_embedding_mib, 17.5, rel_tol=1e-6)
    assert vc.total_warm_cache_ms < vc.total_cold_vision_ms
    assert math.isclose(vc.cache_saving_ms, vc.total_cold_vision_ms - vc.total_warm_cache_ms, rel_tol=1e-9)


def test_image_cache_sizing_and_combined_hit_rate() -> None:
    siglip = vision_encoder_catalogue()["siglip_400m_tile448"]
    l40s = hardware_catalogue()["l40s_48gb"]
    h100 = hardware_catalogue()["h100_sxm_80gb"]
    vc = vision_request_cost(siglip, l40s, 896, 1344, llm_prefill_hw=h100)
    sizing = size_image_embedding_cache(vc, cache_budget_gib=4.0, monthly_requests=1_200_000, retry_rate=0.06, multi_turn_repeat_rate=0.25)
    assert sizing.cached_pages_capacity == int((4.0 * 1024.0) // 17.5)
    expected_hit = 1.0 - (1.0 - 0.06) * (1.0 - 0.25)
    assert math.isclose(sizing.effective_hit_rate, expected_hit, rel_tol=1e-9)
    assert sizing.mean_vision_ms_with_cache < sizing.mean_vision_ms_no_cache
    assert sizing.vit_gpu_hours_saved_per_month > 0.0


def test_asr_batch_queue_rtf_and_savings_identities() -> None:
    turbo = asr_model_catalogue()["whisper_large_v3_turbo"]
    full = asr_model_catalogue()["whisper_large_v3"]
    l4 = hardware_catalogue()["l4_24gb"]

    r_turbo = analyze_asr_batch_queue(turbo, l4, monthly_audio_hours=6000.0, batch_chunks=32, vad_silence_fraction=0.18)
    r_full = analyze_asr_batch_queue(full, l4, monthly_audio_hours=6000.0, batch_chunks=32, vad_silence_fraction=0.18)

    assert math.isclose(r_turbo.real_time_factor * r_turbo.speed_multiplier_x_realtime, 1.0, rel_tol=1e-9)
    assert math.isclose(r_turbo.commercial_api_monthly_usd, 2160.0, rel_tol=1e-9)
    assert math.isclose(r_turbo.monthly_savings_usd, 2160.0 - l4.monthly_cost_usd, rel_tol=1e-9)
    assert r_turbo.monthly_savings_usd > 1500.0
    # 4-layer turbo decoder must be strictly faster than 32-layer full decoder
    assert r_turbo.speed_multiplier_x_realtime > r_full.speed_multiplier_x_realtime * 2.0


def test_colocation_interference_vs_chunked_and_isolated() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    hw_cat = hardware_catalogue()
    h100 = hw_cat["h100_sxm_80gb"]
    l40s = hw_cat["l40s_48gb"]
    gen = GenerativeInterferenceProfile(
        name="gen",
        prefill_arrival_rps=1.6,
        mean_prefill_tokens=9000,
        prefill_burst_ms=185.0,
        chunked_prefill_ms=34.0,
        active_decode_duty_cycle=0.82,
        bandwidth_contention_factor=1.35,
        gen_vram_footprint_gb=74.5,
    )

    unchunked = simulate_colocation_interference(
        rr, h100, 3.0, 25, 64, 384, 180.0, "unchunked", "shared_cuda", gen, False, num_requests=1200, seed=7
    )
    chunked = simulate_colocation_interference(
        rr, h100, 3.0, 25, 64, 384, 180.0, "chunked", "shared_cuda", gen, True, num_requests=1200, seed=7
    )
    isolated = simulate_colocation_interference(
        rr, l40s, 3.0, 25, 64, 384, 180.0, "l40s", "dedicated_gpu", None, False, incremental_monthly_usd=l40s.monthly_cost_usd, num_requests=1200, seed=7
    )

    # Unchunked prefill causes severe tail inflation compared with chunked and isolated
    assert unchunked.p99_latency_ms > chunked.p99_latency_ms * 2.5
    assert unchunked.p99_latency_ms > isolated.p99_latency_ms * 3.5
    # Both co-located runs trigger OOM risk (< 4 GiB headroom)
    assert unchunked.oom_risk is True
    assert chunked.oom_risk is True
    assert isolated.oom_risk is False
    assert isolated.verdict.startswith("PASS")
    assert math.isclose(isolated.incremental_monthly_inr, isolated.incremental_monthly_usd * 90.0, rel_tol=1e-9)


def test_colocation_determinism() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    mig = hardware_catalogue()["h100_mig_2g20gb"]
    a = simulate_colocation_interference(rr, mig, 2.5, 25, 64, 512, 180.0, "mig", "mig_hardware", num_requests=500, seed=99)
    b = simulate_colocation_interference(rr, mig, 2.5, 25, 64, 512, 180.0, "mig", "mig_hardware", num_requests=500, seed=99)
    assert a == b


def test_aldermoor_mig_beats_colocation() -> None:
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    hw_cat = hardware_catalogue()
    gen = GenerativeInterferenceProfile(
        name="aldermoor",
        prefill_arrival_rps=0.85,
        mean_prefill_tokens=32768,
        prefill_burst_ms=260.0,
        chunked_prefill_ms=42.0,
        active_decode_duty_cycle=0.88,
        bandwidth_contention_factor=1.40,
        gen_vram_footprint_gb=75.2,
    )
    coloc = simulate_colocation_interference(
        rr, hw_cat["h100_sxm_80gb"], 2.5, 25, 64, 512, 180.0, "coloc", "shared_cuda", gen, False, num_requests=1000, seed=11
    )
    mig = simulate_colocation_interference(
        rr, hw_cat["h100_mig_2g20gb"], 2.5, 25, 64, 512, 180.0, "mig", "mig_hardware", None, False, num_requests=1000, seed=11
    )
    assert coloc.oom_risk is True
    assert mig.oom_risk is False
    assert coloc.p99_latency_ms / mig.p99_latency_ms > 2.5
    assert mig.verdict.startswith("PASS")


def test_nilgiri_cpu_onnx_passes_low_qps_sla() -> None:
    rr = reranker_model_catalogue()["ms_marco_minilm_l6_int8"]
    cpu = hardware_catalogue()["cpu_onnx_16vcpu_int8"]
    res = simulate_colocation_interference(
        rr, cpu, 0.3, 20, 48, 384, 250.0, "nilgiri_cpu", "dedicated_cpu", num_requests=600, seed=123
    )
    assert res.verdict.startswith("PASS")
    assert res.p99_latency_ms < 100.0
    assert res.sla_violation_rate == 0.0


def test_batcher_and_colocation_input_validation() -> None:
    bge = embedding_model_catalogue()["bge_m3_568m"]
    rr = reranker_model_catalogue()["bge_reranker_v2_m3"]
    l4 = hardware_catalogue()["l4_24gb"]
    with pytest.raises(ValueError):
        generate_bimodal_workload(0, 10.0)
    with pytest.raises(ValueError):
        simulate_token_bucket_batcher(bge, l4, np.array([1.0, 2.0]), np.array([32]), "token_bucket_unpadded")
    with pytest.raises(ValueError):
        simulate_colocation_interference(rr, l4, -1.0, 10, 64, 384, 150.0, "bad", "dedicated_gpu")


def test_lab_runner_end_to_end_and_summary_schema(tmp_path: Path) -> None:
    out_file = tmp_path / "summary.json"
    summary = run_all(output_path=out_file)
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["unit"] == 44
    assert loaded["consolidated_section"] == "13.9"
    assert loaded["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "hardware_profiles",
        "section_a_embeddings",
        "section_b_rerankers",
        "section_c_multimodal",
        "section_d_colocation",
        "section_e_case_verdicts",
    ):
        assert key in loaded
    assert loaded["section_a_embeddings"]["mixed_batch_demo"]["speedup_ratio"] > 10.0
    assert loaded["section_b_rerankers"]["saffron_rag_ttft_waterfalls"]["unbounded_k100_d768_l4"]["meets_sla"] is False
    assert loaded["section_b_rerankers"]["saffron_rag_ttft_waterfalls"]["bounded_k40_d768_l40s"]["meets_sla"] is True
    assert loaded["section_c_multimodal"]["saffron_meeting_asr"]["whisper_turbo_l4"]["monthly_savings_usd"] > 1600.0
    assert loaded["section_e_case_verdicts"]["aldermoor_health_data"]["p99_reduction_factor"] > 2.5


def test_persisted_repo_summary_json_matches_runner() -> None:
    repo_summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch44" / "summary.json"
    assert repo_summary_path.exists()
    persisted = json.loads(repo_summary_path.read_text(encoding="utf-8"))
    fresh = run_all(output_path=None)
    assert persisted == fresh
