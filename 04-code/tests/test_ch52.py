"""Comprehensive pytest suite for Chapter 52 (shlh.altaccel and Lab C)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from shlh.altaccel import (
    ACCELERATORS,
    CHECKLIST_ITEMS,
    MODELS,
    MigrationCostInputs,
    PortabilityProfile,
    ResilienceInputs,
    all_reduce_latency_ms,
    analyze_fp8_dialect_divergence,
    compare_accelerators_for_model,
    compute_kv_bytes_per_token,
    decode_e4m3fn,
    decode_e4m3fnuz,
    encode_e4m3fn,
    encode_e4m3fnuz,
    evaluate_migration_payback,
    evaluate_portability_checklist,
    evaluate_supply_resilience,
    render_checklist_markdown,
    simulate_serving_point,
    single_card_fit,
    xla_bucket_waste,
)
from shlh.altaccel.accelerators import GIB, GB_DEC, model_weight_bytes
from shlh.altaccel.checklist import TOTAL_CHECKLIST_WEIGHT


# ---------------------------------------------------------------------------
# 1. Hardware Specs, Units & Memory-Fit Invariants
# ---------------------------------------------------------------------------

def test_binary_gib_vs_decimal_gb_conversion():
    h100 = ACCELERATORS["h100_sxm_80g"]
    assert h100.memory_gib == 80.0
    # 80 GiB = 85.89934592 decimal GB
    assert math.isclose(h100.memory_decimal_gb, 80.0 * GIB / GB_DEC, rel_tol=1e-9)
    assert h100.memory_decimal_gb > 85.89


def test_ridge_point_physics_for_hopper_and_cdna3():
    h100 = ACCELERATORS["h100_sxm_80g"]
    mi300x = ACCELERATORS["mi300x_192g"]
    # H100 BF16 ridge point = 989.4e12 / 3350e9 ~= 295.34 FLOP/byte
    assert math.isclose(h100.ridge_point_bf16, 989.4e12 / 3350e9, rel_tol=1e-6)
    assert math.isclose(h100.ridge_point_fp8, 2.0 * h100.ridge_point_bf16, rel_tol=1e-3)
    # MI300X has higher HBM bandwidth (5300 GB/s), so lower ridge point (~246.7 BF16)
    assert mi300x.ridge_point_bf16 < h100.ridge_point_bf16


def test_model_weight_bytes_includes_metadata_and_unquantised_layers():
    m = MODELS["llama_70b"]
    bf16_b = model_weight_bytes(m, "BF16")
    fp8_b = model_weight_bytes(m, "FP8")
    # BF16 is exact 2 bytes/param
    assert math.isclose(bf16_b, 70.6e9 * 2.0, rel_tol=1e-9)
    # FP8 is strictly more than 1.0 byte/param due to 8.25 b_eff + 3% BF16 unquantised layers
    assert fp8_b > 70.6e9 * 1.0
    expected_fp8 = 70.6e9 * (0.97 * (8.25 / 8.0) + 0.03 * 2.0)
    assert math.isclose(fp8_b, expected_fp8, rel_tol=1e-9)


def test_kv_cache_bytes_standard_gqa_vs_hybrid_sliding_window():
    llama = MODELS["llama_70b"]
    # 80 layers * 2 (K,V) * 8 kv_heads * 128 head_dim * 2 bytes = 327,680 B/tok
    assert compute_kv_bytes_per_token(llama, "BF16", 8192) == 327680.0
    assert compute_kv_bytes_per_token(llama, "FP8", 8192) == 163840.0

    # Gemma 4 31B hybrid sliding window: average bytes/tok decreases as seq_len exceeds 4096
    gemma = MODELS["gemma4_31b"]
    b_4k = compute_kv_bytes_per_token(gemma, "BF16", 4096)
    b_32k = compute_kv_bytes_per_token(gemma, "BF16", 32768)
    assert b_32k < b_4k


def test_70b_fp8_single_card_fit_eliminates_tp_on_mi300x_vs_h100():
    fit_h100 = single_card_fit(ACCELERATORS["h100_sxm_80g"], MODELS["llama_70b"], "FP8", "BF16", 8192, 16)
    fit_mi300x = single_card_fit(ACCELERATORS["mi300x_192g"], MODELS["llama_70b"], "FP8", "BF16", 8192, 16)
    fit_h200 = single_card_fit(ACCELERATORS["h200_sxm_141g"], MODELS["llama_70b"], "FP8", "BF16", 8192, 16)

    assert fit_h100.fits_single_chip is False
    assert fit_h100.min_chips == 2
    assert fit_mi300x.fits_single_chip is True
    assert fit_mi300x.min_chips == 1
    assert fit_h200.fits_single_chip is True
    assert fit_mi300x.max_concurrency_at_min_chips > fit_h200.max_concurrency_at_min_chips


def test_mi325x_fits_70b_bf16_on_one_card():
    fit_mi325x_bf16 = single_card_fit(ACCELERATORS["mi325x_256g"], MODELS["llama_70b"], "BF16", "BF16", 8192, 16)
    fit_mi300x_bf16 = single_card_fit(ACCELERATORS["mi300x_192g"], MODELS["llama_70b"], "BF16", "BF16", 8192, 16)
    assert fit_mi325x_bf16.fits_single_chip is True
    assert fit_mi300x_bf16.fits_single_chip is False
    assert fit_mi300x_bf16.min_chips == 2


def test_sram_asic_requires_large_chip_fanout_for_70b():
    fit_sram = single_card_fit(ACCELERATORS["sram_asic_230m"], MODELS["llama_70b"], "FP8", "BF16", 2560, 16)
    assert fit_sram.fits_single_chip is False
    assert fit_sram.min_chips >= 400
    assert fit_sram.min_chips % 8 == 0


def test_single_card_fit_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        single_card_fit(ACCELERATORS["h100_sxm_80g"], MODELS["llama_70b"], "FP8", "BF16", 0, 16)
    with pytest.raises(ValueError):
        single_card_fit(ACCELERATORS["h100_sxm_80g"], MODELS["llama_70b"], "FP8", "BF16", 4096, -1)
    with pytest.raises(ValueError):
        model_weight_bytes(MODELS["llama_70b"], "INVALID_FMT")


# ---------------------------------------------------------------------------
# 2. All-Reduce, XLA Bucketing & Roofline Simulation Tests
# ---------------------------------------------------------------------------

def test_all_reduce_latency_zero_at_tp1_and_scales_monotonically():
    assert all_reduce_latency_ms(1, 8192, 16, 80) == 0.0
    t2 = all_reduce_latency_ms(2, 8192, 16, 80, interconnect_bidir_gbs=900.0)
    t4 = all_reduce_latency_ms(4, 8192, 16, 80, interconnect_bidir_gbs=900.0)
    t8 = all_reduce_latency_ms(8, 8192, 16, 80, interconnect_bidir_gbs=900.0)
    assert 0.0 < t2 < t4 < t8
    # Doubling interconnect bandwidth strictly reduces collective time
    t4_fast = all_reduce_latency_ms(4, 8192, 16, 80, interconnect_bidir_gbs=1800.0)
    assert t4_fast < t4


def test_xla_bucket_waste_exact_match_and_granularity_tradeoff():
    # Exact matches produce 0% padding waste
    exact = xla_bucket_waste([512, 1024, 2048], buckets=(512, 1024, 2048))
    assert exact.padding_waste_fraction == 0.0
    assert exact.effective_compute_multiplier == 1.0

    # Finer buckets reduce padding waste at the cost of higher cold compile time
    seqs = [150, 300, 600, 1100, 2200, 4500]
    coarse = xla_bucket_waste(seqs, buckets=(512, 2048, 8192), compile_s_per_bucket=20.0)
    fine = xla_bucket_waste(seqs, buckets=(256, 512, 1024, 2048, 4096, 8192), compile_s_per_bucket=20.0)
    assert fine.padding_waste_fraction < coarse.padding_waste_fraction
    assert fine.estimated_cold_compile_s > coarse.estimated_cold_compile_s


def test_xla_bucket_waste_rejects_empty_or_nonpositive():
    with pytest.raises(ValueError):
        xla_bucket_waste([])
    with pytest.raises(ValueError):
        xla_bucket_waste([100, 0])
    with pytest.raises(ValueError):
        xla_bucket_waste([100], buckets=())


def test_serving_simulation_mi300x_zero_all_reduce_vs_h100_tp2():
    sim_mi300x = simulate_serving_point(ACCELERATORS["mi300x_192g"], MODELS["llama_70b"], "FP8", "BF16", 16, 2048, 512)
    sim_h100 = simulate_serving_point(ACCELERATORS["h100_sxm_80g"], MODELS["llama_70b"], "FP8", "BF16", 16, 2048, 512)
    assert sim_mi300x.tp_degree == 1
    assert sim_mi300x.all_reduce_itl_ms == 0.0
    assert sim_h100.tp_degree == 2
    assert sim_h100.all_reduce_itl_ms > 0.0
    # Single-card MI300X beats 2x H100 on USD per 1M output tokens under planning rates
    assert sim_mi300x.usd_per_1m_output_tokens < sim_h100.usd_per_1m_output_tokens


def test_serving_simulation_rejects_insufficient_tp_override():
    with pytest.raises(ValueError, match="cannot fit"):
        simulate_serving_point(
            ACCELERATORS["h100_sxm_80g"],
            MODELS["llama_70b"],
            "FP8",
            "BF16",
            batch_size=16,
            prompt_len=2048,
            decode_len=512,
            tp_override=1,
        )


def test_apple_silicon_vs_sram_asic_architectural_extremes():
    sim_apple = simulate_serving_point(ACCELERATORS["apple_m5_ultra_512g"], MODELS["llama_70b"], "W4A16", "BF16", 16, 2048, 512)
    sim_sram = simulate_serving_point(ACCELERATORS["sram_asic_230m"], MODELS["llama_70b"], "FP8", "BF16", 16, 2048, 512)
    # Apple Silicon has very long prefill TTFT (>3 s) at low cost
    assert sim_apple.ttft_ms > 3000.0
    # SRAM ASIC delivers sub-5 ms ITL at much higher hourly cluster cost and power per tok/s
    assert sim_sram.itl_ms < 5.0
    assert sim_sram.per_user_tok_s > 200.0
    assert sim_sram.usd_per_1m_output_tokens > sim_apple.usd_per_1m_output_tokens * 5.0


def test_compare_accelerators_returns_sorted_by_token_cost():
    ranked = compare_accelerators_for_model(
        "llama_70b",
        ["h100_sxm_80g", "mi300x_192g", "tpu_v6e_32g", "h200_sxm_141g"],
    )
    costs = [r.usd_per_1m_output_tokens for r in ranked]
    assert costs == sorted(costs)
    assert len(ranked) == 4


# ---------------------------------------------------------------------------
# 3. Bit-Exact FP8 Dialect Codec & Divergence Tests (E4M3FN vs E4M3FNUZ)
# ---------------------------------------------------------------------------

def test_fp8_e4m3fn_and_e4m3fnuz_exact_bit_boundaries():
    # OCP E4M3FN: 0x7E = +448.0, 0xFE = -448.0, 0x7F/0xFF = NaN, 0x80 = -0.0
    assert decode_e4m3fn(0x7E) == 448.0
    assert decode_e4m3fn(0xFE) == -448.0
    assert math.isnan(decode_e4m3fn(0x7F))
    assert math.isnan(decode_e4m3fn(0xFF))
    neg_zero = decode_e4m3fn(0x80)
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0

    # AMD CDNA3 E4M3FNUZ: 0x7F = +240.0, 0xFF = -240.0, 0x80 = sole NaN, 0x00 = +0.0
    assert decode_e4m3fnuz(0x7F) == 240.0
    assert decode_e4m3fnuz(0xFF) == -240.0
    assert math.isnan(decode_e4m3fnuz(0x80))
    assert decode_e4m3fnuz(0x00) == 0.0


def test_fp8_bias_shift_is_exact_half_on_normal_codes():
    # For any normal exponent (e in 1..14) and mantissa m, E4M3FNUZ has bias 8 vs E4M3FN bias 7 -> exact 0.5x
    for exp in range(1, 15):
        for mant in range(8):
            code = (exp << 3) | mant
            assert math.isclose(decode_e4m3fnuz(code), 0.5 * decode_e4m3fn(code), rel_tol=1e-12)


def test_fp8_dialect_audit_detects_nans_and_recovers_accuracy_on_rescale():
    audit = analyze_fp8_dialect_divergence(seed=20261203, sample_count=4096, neg_zero_fraction=0.01)
    assert audit.raw_reinterpret_nan_count >= 40
    assert math.isclose(audit.raw_reinterpret_mean_ratio, 0.5, abs_tol=1e-3)
    assert audit.raw_reinterpret_rel_rmse > 0.45
    # Proper rescaling reduces RMSE by more than 10x and matches native E4M3FN closely
    assert audit.rescaled_fnuz_rel_rmse < 0.04
    assert abs(audit.rescaled_fnuz_rel_rmse - audit.e4m3fn_self_rel_rmse) < 0.01


def test_fp8_encoders_preserve_neg_zero_in_fn_and_map_cleanly_in_fnuz():
    arr = np.array([-0.0, 0.0, 1.0, -240.0, 448.0])
    fn_codes = encode_e4m3fn(arr)
    assert int(fn_codes[0]) == 0x80
    fnuz_codes = encode_e4m3fnuz(arr)
    # E4M3FNUZ never emits 0x80 (NaN) for finite values including -0.0
    assert 0x80 not in fnuz_codes


# ---------------------------------------------------------------------------
# 4. Migration Payback, Resilience & Portability Checklist Tests
# ---------------------------------------------------------------------------

def test_migration_payback_clean_vs_cuda_lockin():
    clean = evaluate_migration_payback(
        MigrationCostInputs(
            scenario_name="clean",
            incumbent_cluster_usd_per_hr=5.70,
            target_cluster_usd_per_hr=2.25,
            cluster_replicas=2,
            monthly_duty_hours=730.0,
            engineer_day_usd=240.0,
            kernel_port_eng_days=6.0,
            container_driver_pin_eng_days=3.0,
            golden_set_eval_eng_days=4.0,
            golden_set_compute_and_judge_usd=950.0,
            shadow_dual_run_days=14.0,
            ongoing_multi_vendor_ci_usd_per_mo=420.0,
        )
    )
    locked = evaluate_migration_payback(
        MigrationCostInputs(
            scenario_name="locked",
            incumbent_cluster_usd_per_hr=5.70,
            target_cluster_usd_per_hr=2.25,
            cluster_replicas=2,
            monthly_duty_hours=730.0,
            engineer_day_usd=240.0,
            kernel_port_eng_days=48.0,
            container_driver_pin_eng_days=8.0,
            golden_set_eval_eng_days=6.0,
            golden_set_compute_and_judge_usd=1800.0,
            shadow_dual_run_days=21.0,
            ongoing_multi_vendor_ci_usd_per_mo=950.0,
        )
    )
    assert clean.payback_months is not None and clean.payback_months < 2.0
    assert locked.payback_months is not None and locked.payback_months > clean.payback_months * 3.0
    assert clean.negotiation_leverage_15pct_annual_usd > 0.0
    assert locked.negotiation_leverage_15pct_annual_usd < 0.0


def test_migration_payback_handles_negative_net_savings():
    res = evaluate_migration_payback(
        MigrationCostInputs(
            scenario_name="more_expensive_target",
            incumbent_cluster_usd_per_hr=2.00,
            target_cluster_usd_per_hr=2.50,
            cluster_replicas=1,
            monthly_duty_hours=730.0,
            engineer_day_usd=240.0,
            kernel_port_eng_days=5.0,
            container_driver_pin_eng_days=2.0,
            golden_set_eval_eng_days=2.0,
            golden_set_compute_and_judge_usd=500.0,
            shadow_dual_run_days=7.0,
            ongoing_multi_vendor_ci_usd_per_mo=300.0,
        )
    )
    assert res.net_monthly_savings_usd < 0.0
    assert res.payback_months is None


def test_supply_resilience_aldermoor_sla_and_expected_value():
    res = evaluate_supply_resilience(
        ResilienceInputs(
            organisation="Aldermoor",
            contractual_continuity_days=30,
            daily_fallback_penalty_usd=3600.0,
            annual_disruption_prob=0.12,
            single_vendor_exit_days=45,
            prequalified_second_vendor_exit_days=6,
            annual_standby_upkeep_usd=6400.0,
        )
    )
    assert res.single_vendor_passes_sla is False
    assert res.multi_vendor_passes_sla is True
    assert res.days_saved_on_exit == 39
    assert math.isclose(res.expected_annual_risk_reduction_usd, 0.12 * 39 * 3600.0, rel_tol=1e-6)
    assert res.net_annual_expected_benefit_usd > 10000.0


def test_portability_checklist_weights_tiers_and_markdown():
    assert TOTAL_CHECKLIST_WEIGHT == 100
    assert len(CHECKLIST_ITEMS) == 16

    # All items passed -> 100/100 PRODUCTION_MULTI_VENDOR
    all_ids = tuple(item.item_id for item in CHECKLIST_ITEMS)
    full = evaluate_portability_checklist(
        PortabilityProfile("Full", "Org", "H100", "MI300X", all_ids, 30)
    )
    assert full.score == 100
    assert full.readiness_tier == "PRODUCTION_MULTI_VENDOR"
    assert full.blocking_gaps == ()
    assert full.meets_exit_sla is True

    # Missing a blocking item prevents PRODUCTION_MULTI_VENDOR even with high score
    missing_block = tuple(i.item_id for i in CHECKLIST_ITEMS if i.item_id != "PORT-16")
    partial = evaluate_portability_checklist(
        PortabilityProfile("NoDrill", "Org", "H100", "MI300X", missing_block, 30)
    )
    assert partial.score == 86
    assert partial.readiness_tier == "CREDIBLE_LEVERAGE"
    assert partial.blocking_gaps == ("PORT-16",)

    md = render_checklist_markdown(partial)
    assert "CREDIBLE_LEVERAGE" in md
    assert "PORT-16" in md

    with pytest.raises(ValueError, match="Unknown checklist item"):
        evaluate_portability_checklist(
            PortabilityProfile("Bad", "Org", "H100", "MI300X", ("PORT-99",), 30)
        )


# ---------------------------------------------------------------------------
# 5. End-to-End Lab C Output Artifact Verification
# ---------------------------------------------------------------------------

def test_lab_ch52_summary_json_schema_and_determinism():
    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch52" / "summary.json"
    assert summary_path.exists(), f"Missing {summary_path}; run labs/ch52/run_ch52.py first"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["chapter"] == 52
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_fit_70b_fp8_8k",
        "section_a_fit_405b_fp8_8k",
        "section_b_saffron_70b_comparison",
        "section_b_batch_sweep",
        "section_c_fp8_dialect_audit",
        "section_d_xla_bucketing",
        "section_e_migration_payback",
        "section_f_aldermoor_resilience",
        "section_g_portability_checklists",
    ):
        assert key in data
    assert data["section_c_fp8_dialect_audit"]["raw_reinterpret_nan_count"] == 40
    assert data["section_g_portability_checklists"]["saffron_after"]["score"] == 96
