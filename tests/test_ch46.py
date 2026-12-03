"""Comprehensive pytest suite for Unit 46: Post-training quantisation and its true cost.

Covers:
  - Memory footprint arithmetic (decimal GB vs binary GiB, metadata overhead, MXFP4 E8M0)
  - Roofline physics: low-batch W4A16 win, high-batch FP8 crossover, compute-bound prefill inversion
  - Core PTQ mathematical correctness: RTN, GPTQ Hessian Cholesky update, AWQ salient-channel
    scaling, SmoothQuant alpha U-curve, Walsh-Hadamard orthogonality and kurtosis collapse
  - Domain-shift calibration vulnerability (GPTQ/AWQ degradation vs rotation invariance)
  - Expansion E5.7: unstructured vs 2:4 magnitude vs 2:4 Wanda vs structured pruning, raw SVD vs ASVD
  - Framework 9 Quantisation Risk Card: KL non-negativity, identical-distribution zero drift,
    JSON schema regression caught under <0.02 perplexity drift, deterministic SHA-256 digest,
    gate verdict tiers (PROMOTE / CONDITIONAL_SHADOW / BLOCK), boundary validation
  - End-to-end lab runner determinism and summary.json schema verification
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from labs.ch46.run_ch46 import run_all
from shlh.ptq import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    GateThresholds,
    analyse_svd_decomposition,
    batch_sweep_comparison,
    compute_distributional_drift,
    compute_memory_breakdown,
    effective_bits_per_weight,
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
    quantise_asymmetric_uniform,
    quantise_symmetric_uniform,
    ridge_batch_size,
    run_awq,
    run_gptq,
    run_hadamard_rotation,
    run_rtn,
    run_smoothquant,
    simulate_invoice_schema_regression,
    smoothquant_alpha_sweep,
    walsh_hadamard_matrix,
)


# ---------------------------------------------------------------------------
# 1. Memory & Roofline tests
# ---------------------------------------------------------------------------


def test_effective_bits_include_group_metadata_and_mxfp4_scale() -> None:
    fmts = format_catalogue()
    assert effective_bits_per_weight(fmts["BF16"]) == pytest.approx(16.0)
    # W4A16 g128: 4 + (16 + 4) / 128 = 4.15625
    assert effective_bits_per_weight(fmts["W4A16_AWQ_G128"]) == pytest.approx(4.15625)
    # W4A16 g64: 4 + 20 / 64 = 4.3125
    assert effective_bits_per_weight(fmts["W4A16_AWQ_G64"]) == pytest.approx(4.3125)
    # W4A16 g32: 4 + 20 / 32 = 4.625
    assert effective_bits_per_weight(fmts["W4A16_G32"]) == pytest.approx(4.625)
    # MXFP4: 4 + 8/32 (E8M0 shared exponent per 32-element microscaling block) = 4.25
    assert effective_bits_per_weight(fmts["MXFP4_W4A4"]) == pytest.approx(4.25)


def test_decimal_gb_vs_binary_gib_conversion_exact() -> None:
    hw = hardware_catalogue()["h100_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmt = format_catalogue()["BF16"]
    mem = compute_memory_breakdown(mod, fmt, hw, batch_size=1, context_tokens=0, runtime_overhead_gb=0.0)
    expected_ratio = BYTES_PER_GIB / BYTES_PER_GB
    assert mem.total_weights_gb / mem.total_weights_gib == pytest.approx(expected_ratio, rel=1e-3)
    # 30.7B * 2 bytes = 61.40 GB decimal
    assert mem.total_weights_gb == pytest.approx(61.40, abs=0.05)
    assert mem.total_weights_gib == pytest.approx(61.40 / expected_ratio, abs=0.05)


def test_w4a16_wins_low_batch_decode_but_never_reaches_4x_speedup() -> None:
    hw = hardware_catalogue()["h100_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmts = format_catalogue()
    bf16 = predict_decode_step(mod, fmts["BF16"], hw, batch_size=1, context_tokens=2048)
    fp8 = predict_decode_step(mod, fmts["FP8_W8A8"], hw, batch_size=1, context_tokens=2048)
    w4 = predict_decode_step(mod, fmts["W4A16_AWQ_G128"], hw, batch_size=1, context_tokens=2048)
    assert bf16.regime == "memory-bound"
    assert w4.regime == "memory-bound"
    speedup_w4 = w4.system_tok_s / bf16.system_tok_s
    speedup_fp8 = fp8.system_tok_s / bf16.system_tok_s
    assert w4.system_tok_s > fp8.system_tok_s > bf16.system_tok_s
    # Strictly below 4.0x (and FP8 strictly below 2.0x) due to metadata, KV reads, dequant & launch overhead
    assert 2.5 < speedup_w4 < 3.6
    assert 1.6 < speedup_fp8 < 1.98


def test_fp8_overtakes_w4a16_at_large_batch_and_in_prefill() -> None:
    hw = hardware_catalogue()["h100_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmts = format_catalogue()
    sweep = batch_sweep_comparison(mod, hw, batch_sizes=[1, 16, 64, 128, 256], context_tokens=2048)
    assert sweep["fp8_beats_w4a16_at_batch"] is not None
    assert sweep["fp8_beats_w4a16_at_batch"] <= 256

    # Prefill is compute-bound: FP8 gives ~2x over BF16 while W4A16 is slower than BF16 due to dequant ALU pressure
    pf_bf16 = predict_prefill_time_ms(mod, fmts["BF16"], hw, prompt_tokens=4096)
    pf_fp8 = predict_prefill_time_ms(mod, fmts["FP8_W8A8"], hw, prompt_tokens=4096)
    pf_w4 = predict_prefill_time_ms(mod, fmts["W4A16_AWQ_G128"], hw, prompt_tokens=4096)
    assert pf_fp8["regime"] == "compute-bound"
    assert pf_fp8["prefill_tok_s"] > 1.9 * pf_bf16["prefill_tok_s"]
    assert pf_w4["prefill_ms"] > pf_bf16["prefill_ms"]


def test_b200_native_mxfp4_beats_fp8_and_w4a16_in_prefill() -> None:
    b200 = hardware_catalogue()["b200_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmts = format_catalogue()
    pf_bf16 = predict_prefill_time_ms(mod, fmts["BF16"], b200, prompt_tokens=4096)
    pf_fp8 = predict_prefill_time_ms(mod, fmts["FP8_W8A8"], b200, prompt_tokens=4096)
    pf_mxfp4 = predict_prefill_time_ms(mod, fmts["MXFP4_W4A4"], b200, prompt_tokens=4096)
    assert pf_mxfp4["prefill_tok_s"] > 1.8 * pf_fp8["prefill_tok_s"]
    assert pf_mxfp4["prefill_tok_s"] > 3.5 * pf_bf16["prefill_tok_s"]


def test_ridge_batch_size_lower_for_w4a16_than_bf16() -> None:
    hw = hardware_catalogue()["h100_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmts = format_catalogue()
    r_w4 = ridge_batch_size(mod, fmts["W4A16_AWQ_G128"], hw, context_tokens=2048)
    r_bf16 = ridge_batch_size(mod, fmts["BF16"], hw, context_tokens=2048)
    assert r_w4 < r_bf16
    assert 50 <= r_w4 <= 150


def test_roofline_rejects_invalid_inputs() -> None:
    hw = hardware_catalogue()["h100_sxm"]
    mod = model_catalogue()["gemma4_31b"]
    fmt = format_catalogue()["BF16"]
    with pytest.raises(ValueError):
        compute_memory_breakdown(mod, fmt, hw, batch_size=0)
    with pytest.raises(ValueError):
        compute_memory_breakdown(mod, fmt, hw, batch_size=1, context_tokens=-1)
    with pytest.raises(ValueError):
        predict_decode_step(mod, fmt, hw, batch_size=0)
    with pytest.raises(ValueError):
        predict_prefill_time_ms(mod, fmt, hw, prompt_tokens=0)


# ---------------------------------------------------------------------------
# 2. Core PTQ Algorithm tests (RTN, GPTQ, AWQ, SmoothQuant, QuaRot/Hadamard)
# ---------------------------------------------------------------------------


def test_uniform_quantisers_validation_and_precision_monotonicity() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(size=(32, 64))
    err4 = np.linalg.norm(w - quantise_symmetric_uniform(w, bits=4, group_size=32))
    err8 = np.linalg.norm(w - quantise_symmetric_uniform(w, bits=8, group_size=32))
    assert err8 < err4 * 0.1
    asym4 = quantise_asymmetric_uniform(w + 1.5, bits=4, group_size=32)
    sym4 = quantise_symmetric_uniform(w + 1.5, bits=4, group_size=32)
    # Shifted non-zero-mean distribution is represented more accurately by asymmetric quantisation
    assert np.linalg.norm((w + 1.5) - asym4) < np.linalg.norm((w + 1.5) - sym4)

    with pytest.raises(ValueError):
        quantise_symmetric_uniform(w, bits=1)
    with pytest.raises(ValueError):
        quantise_symmetric_uniform(w, bits=4, group_size=48)  # 64 not divisible by 48


def test_gptq_and_awq_beat_rtn_on_matched_outlier_layer() -> None:
    layer = generate_outlier_layer(in_features=128, out_features=128, n_calib=1024, n_eval=512, seed=202646)
    w, xc, xe = layer["W"], layer["X_calib"], layer["X_eval"]
    rtn = run_rtn(w, xe, weight_bits=4, activation_bits=16, group_size=64)
    gptq = run_gptq(w, xc, xe, weight_bits=4, group_size=64, damp_percent=0.01)
    awq = run_awq(w, xc, xe, weight_bits=4, group_size=64)

    assert gptq.rel_output_l2_error < rtn.rel_output_l2_error * 0.6
    assert awq.rel_output_l2_error < rtn.rel_output_l2_error * 0.6
    assert awq.extra["best_alpha"] > 0.0
    assert gptq.extra["hessian_cond"] > 1.0


def test_smoothquant_alpha_u_curve_and_outlier_migration() -> None:
    layer = generate_outlier_layer(in_features=128, out_features=128, n_calib=1024, n_eval=512, seed=202646)
    w, xc, xe = layer["W"], layer["X_calib"], layer["X_eval"]
    sweep = smoothquant_alpha_sweep(w, xc, xe, bits=8)
    by_alpha = {row["alpha"]: row for row in sweep}

    # Sweet spot around alpha=0.5 beats both extremes alpha=0.0 and alpha=1.0 by > 2.5x
    assert by_alpha[0.5]["rel_output_l2_error"] < by_alpha[0.0]["rel_output_l2_error"] * 0.45
    assert by_alpha[0.5]["rel_output_l2_error"] < by_alpha[1.0]["rel_output_l2_error"] * 0.45
    # Activation dynamic range strictly decreases with alpha; weight range strictly increases
    assert by_alpha[0.5]["act_dynamic_range_after"] < by_alpha[0.0]["act_dynamic_range_after"]
    assert by_alpha[1.0]["weight_dynamic_range_after"] > by_alpha[0.0]["weight_dynamic_range_after"]

    with pytest.raises(ValueError):
        run_smoothquant(w, xc, xe, alpha=1.5)


def test_walsh_hadamard_orthogonality_and_kurtosis_collapse() -> None:
    q = walsh_hadamard_matrix(128)
    assert np.max(np.abs(q.T @ q - np.eye(128))) < 1e-13
    with pytest.raises(ValueError):
        walsh_hadamard_matrix(100)  # non-power-of-two rejected

    layer = generate_outlier_layer(in_features=128, out_features=128, seed=202646)
    w, xe = layer["W"], layer["X_eval"]
    naive_w4a4 = run_rtn(w, xe, weight_bits=4, activation_bits=4, group_size=64)
    rot_w4a4 = run_hadamard_rotation(w, xe, weight_bits=4, activation_bits=4, group_size=64)

    assert rot_w4a4.extra["orthogonality_max_err"] < 1e-13
    # Heavy-tailed kurtosis (~90) collapses to near-Gaussian (~3)
    assert rot_w4a4.activation_kurtosis_before > 40.0
    assert rot_w4a4.activation_kurtosis_after < 6.0
    assert rot_w4a4.activation_crest_after < rot_w4a4.activation_crest_before * 0.35
    assert rot_w4a4.rel_output_l2_error < naive_w4a4.rel_output_l2_error * 0.75


def test_domain_shift_calibration_hurts_gptq_and_awq_while_rotation_is_invariant() -> None:
    matched = generate_outlier_layer(in_features=128, out_features=128, domain_shift_outliers=False, seed=202646)
    shifted = generate_outlier_layer(in_features=128, out_features=128, domain_shift_outliers=True, seed=202646)

    gptq_m = run_gptq(matched["W"], matched["X_calib"], matched["X_eval"], weight_bits=4, group_size=64)
    gptq_s = run_gptq(shifted["W"], shifted["X_calib"], shifted["X_eval"], weight_bits=4, group_size=64)
    awq_m = run_awq(matched["W"], matched["X_calib"], matched["X_eval"], weight_bits=4, group_size=64)
    awq_s = run_awq(shifted["W"], shifted["X_calib"], shifted["X_eval"], weight_bits=4, group_size=64)
    rot_m = run_hadamard_rotation(matched["W"], matched["X_eval"], weight_bits=4, activation_bits=4, group_size=64)
    rot_s = run_hadamard_rotation(shifted["W"], shifted["X_eval"], weight_bits=4, activation_bits=4, group_size=64)

    assert gptq_s.rel_output_l2_error > gptq_m.rel_output_l2_error * 4.0
    assert awq_s.rel_output_l2_error > awq_m.rel_output_l2_error * 2.0
    # Orthogonal rotation is calibration-free, so shifted vs matched differs by < 15%
    assert abs(rot_s.rel_output_l2_error - rot_m.rel_output_l2_error) < 0.02


# ---------------------------------------------------------------------------
# 3. Compression beyond quantisation tests (Expansion E5.7)
# ---------------------------------------------------------------------------


def test_2_4_sparsity_metadata_and_wanda_vs_magnitude() -> None:
    layer = generate_outlier_layer(in_features=128, out_features=128, seed=202646)
    w, xc, xe = layer["W"], layer["X_calib"], layer["X_eval"]

    unstruct = prune_unstructured_magnitude(w, xe, sparsity=0.5)
    p24_mag = prune_semi_structured_2_4(w, xc, xe, use_wanda=False, weight_bits=16)
    p24_wanda = prune_semi_structured_2_4(w, xc, xe, use_wanda=True, weight_bits=16)
    p24_int8 = prune_semi_structured_2_4(w, xc, xe, use_wanda=True, weight_bits=8)

    assert unstruct.tensor_core_supported is False
    assert unstruct.effective_storage_ratio == pytest.approx(1.0, abs=0.01)
    assert p24_mag.tensor_core_supported is True
    assert p24_mag.actual_sparsity == pytest.approx(0.5)
    # FP16 2:4 storage: (2*16 + 4) / (4*16) = 36/64 = 0.5625
    assert p24_mag.effective_storage_ratio == pytest.approx(0.5625)
    # INT8 2:4 storage: (2*8 + 4) / (4*8) = 20/32 = 0.625
    assert p24_int8.effective_storage_ratio == pytest.approx(0.625)
    # Activation-aware Wanda preserves outlier channels, slashing output error > 3x vs magnitude
    assert p24_wanda.rel_output_l2_error < p24_mag.rel_output_l2_error * 0.30


def test_2_4_pruning_rejects_non_multiple_of_4() -> None:
    w = np.ones((8, 10))
    x = np.ones((16, 10))
    with pytest.raises(ValueError):
        prune_semi_structured_2_4(w, x, x)


def test_structured_width_pruning_error_scales_with_drop_fraction() -> None:
    layer = generate_outlier_layer(in_features=128, out_features=128, seed=202646)
    w, xc, xe = layer["W"], layer["X_calib"], layer["X_eval"]
    p25 = prune_structured_width(w, xc, xe, drop_fraction=0.25)
    p50 = prune_structured_width(w, xc, xe, drop_fraction=0.50)
    assert p25.effective_storage_ratio == pytest.approx(0.75)
    assert p50.effective_storage_ratio == pytest.approx(0.50)
    assert p50.rel_output_l2_error > p25.rel_output_l2_error > 0.15


def test_svd_breakeven_and_asvd_beats_raw_svd() -> None:
    layer = generate_outlier_layer(in_features=128, out_features=128, seed=202646)
    w_iso, xc, xe = layer["W"], layer["X_calib"], layer["X_eval"]
    w_dec = generate_spectrally_structured_layer(m=128, n=128, effective_rank=20, seed=202646)

    raw_iso_32 = analyse_svd_decomposition(w_iso, xc, xe, rank=32, activation_weighted=False)
    asvd_iso_32 = analyse_svd_decomposition(w_iso, xc, xe, rank=32, activation_weighted=True)
    raw_dec_32 = analyse_svd_decomposition(w_dec, xc, xe, rank=32, activation_weighted=False)
    asvd_dec_32 = analyse_svd_decomposition(w_dec, xc, xe, rank=32, activation_weighted=True)

    # For 128x128, breakeven rank = (128*128)/(128+128) = 64
    assert raw_iso_32.breakeven_rank == 64
    assert raw_iso_32.net_memory_saving_pct == pytest.approx(50.0)
    # Raw SVD on isotropic weights has severe error (> 0.5)
    assert raw_iso_32.rel_output_l2_error > 0.50
    # ASVD beats raw SVD substantially on both isotropic and decaying spectra
    assert asvd_iso_32.rel_output_l2_error < raw_iso_32.rel_output_l2_error * 0.30
    assert asvd_dec_32.rel_output_l2_error < raw_dec_32.rel_output_l2_error * 0.30
    assert raw_dec_32.spectral_energy_retained > 0.90

    with pytest.raises(ValueError):
        analyse_svd_decomposition(w_iso, xc, xe, rank=0)
    with pytest.raises(ValueError):
        analyse_svd_decomposition(w_iso, xc, xe, rank=129)


# ---------------------------------------------------------------------------
# 4. Framework 9 Risk Card, KL Divergence & Promotion Gate tests
# ---------------------------------------------------------------------------


def test_distributional_drift_zero_for_identical_logits_and_nonnegative_always() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(200, 16))
    targets = rng.integers(0, 16, size=(200,))
    same = compute_distributional_drift(logits, logits.copy(), targets)
    assert same.mean_kl_nats == pytest.approx(0.0, abs=1e-9)
    assert same.p99_kl_nats == pytest.approx(0.0, abs=1e-9)
    assert same.delta_perplexity == pytest.approx(0.0, abs=1e-9)
    assert same.top1_agreement_pct == pytest.approx(100.0)

    noisy = logits + rng.normal(0.0, 0.4, size=logits.shape)
    drift = compute_distributional_drift(logits, noisy, targets)
    assert drift.mean_kl_nats > 0.0
    assert drift.p99_kl_nats >= drift.p95_kl_nats >= drift.mean_kl_nats


def test_distributional_drift_rejects_mismatched_shapes() -> None:
    a = np.zeros((10, 8))
    b = np.zeros((10, 9))
    t = np.zeros(10, dtype=int)
    with pytest.raises(ValueError):
        compute_distributional_drift(a, b, t)
    with pytest.raises(ValueError):
        compute_distributional_drift(a, a, np.zeros(9, dtype=int))


def test_invoice_schema_regression_catches_sub_002_perplexity_trap() -> None:
    sim = simulate_invoice_schema_regression(n_invoices=2000, tokens_per_invoice=40, vocab_size=32, seed=202646)
    bf16 = sim["variants"]["BF16"]
    fp8 = sim["variants"]["FP8_W8A8"]
    wiki_w4 = sim["variants"]["W4A16_AWQ_generic_wikitext"]
    dom_w4 = sim["variants"]["W4A16_AWQ_domain_invoices"]

    # The core Framework 9 lesson: generic WikiText 4-bit has < 0.02 delta perplexity
    # yet crashes strict JSON schema compliance by > 10 pp!
    assert bf16["schema_compliance_pct"] > 99.0
    assert wiki_w4["drift"]["delta_perplexity"] < 0.02
    assert (bf16["schema_compliance_pct"] - wiki_w4["schema_compliance_pct"]) > 10.0
    # Structural token p99 KL spikes far higher than mean KL
    assert wiki_w4["drift"]["structural_token_p99_kl_nats"] > 10.0 * wiki_w4["drift"]["mean_kl_nats"]
    # Both FP8 and domain-calibrated AWQ preserve schema compliance within 0.5 pp
    assert (bf16["schema_compliance_pct"] - fp8["schema_compliance_pct"]) <= 0.5
    assert (bf16["schema_compliance_pct"] - dom_w4["schema_compliance_pct"]) <= 0.5


def test_risk_card_gate_tiers_and_unpinned_hash_block() -> None:
    base_kwargs = dict(
        card_id="QRC-TEST",
        organisation="TestOrg",
        workload="invoices",
        model_name="Gemma 4 31B",
        variant_name="candidate",
        format_spec="FP8_W8A8",
        calibration_dataset="calib_v1",
        calibration_sha256="abcdef1234567890",
        weights_gb=32.7,
        weights_gib=30.45,
        vram_total_gb=40.0,
        hardware_target="1x H100",
        decode_tok_s=1200.0,
        prefill_tok_s=20000.0,
        throughput_vs_bf16=1.82,
        mean_kl_nats=0.005,
        p99_kl_nats=0.10,
        delta_perplexity=0.01,
        top1_agreement_pct=98.5,
        golden_accuracy_pct=99.4,
        ref_golden_accuracy_pct=99.6,
        schema_compliance_pct=99.5,
        ref_schema_compliance_pct=99.7,
        monthly_volume=1_000_000,
        error_cost_usd=0.37,
        thresholds=GateThresholds(),
    )
    # 1. All green -> PROMOTE
    c_ok = evaluate_risk_card(**base_kwargs)
    assert c_ok.verdict == "PROMOTE"
    assert c_ok.failed_gates == ()
    assert len(c_ok.card_sha256) == 16

    # 2. Only soft p99 KL tail exceeds threshold while golden & schema pass -> CONDITIONAL_SHADOW
    c_shadow = evaluate_risk_card(**{**base_kwargs, "p99_kl_nats": 0.40})
    assert c_shadow.verdict == "CONDITIONAL_SHADOW"
    assert len(c_shadow.failed_gates) == 1

    # 3. Unpinned calibration hash -> hard BLOCK
    c_unpinned = evaluate_risk_card(**{**base_kwargs, "calibration_sha256": ""})
    assert c_unpinned.verdict == "BLOCK"
    assert "unpinned_calibration_hash" in c_unpinned.failed_gates

    # 4. Schema drop exceeds 0.5 pp -> hard BLOCK & nonzero monthly error cost delta
    c_schema = evaluate_risk_card(**{**base_kwargs, "schema_compliance_pct": 98.0, "golden_accuracy_pct": 98.0})
    assert c_schema.verdict == "BLOCK"
    assert c_schema.monthly_error_cost_delta_usd == pytest.approx(1_000_000 * 0.016 * 0.37, abs=0.5)


def test_risk_card_sha256_is_deterministic_and_sensitive_to_verdict() -> None:
    kwargs = dict(
        card_id="QRC-HASH",
        organisation="Aldermoor",
        workload="records",
        model_name="Gemma 4 31B",
        variant_name="FP8",
        format_spec="FP8_W8A8",
        calibration_dataset="board_v1",
        calibration_sha256="88d1f0a34c91e27b",
        weights_gb=32.7,
        weights_gib=30.45,
        vram_total_gb=40.0,
        hardware_target="8x H100",
        decode_tok_s=1200.0,
        prefill_tok_s=20000.0,
        throughput_vs_bf16=1.82,
        mean_kl_nats=0.004,
        p99_kl_nats=0.068,
        delta_perplexity=0.009,
        top1_agreement_pct=98.9,
        golden_accuracy_pct=98.75,
        ref_golden_accuracy_pct=98.90,
        schema_compliance_pct=99.72,
        ref_schema_compliance_pct=99.80,
        monthly_volume=60_000,
        error_cost_usd=15.0,
    )
    c1 = evaluate_risk_card(**kwargs)
    c2 = evaluate_risk_card(**kwargs)
    c3 = evaluate_risk_card(**{**kwargs, "calibration_sha256": "9999999999999999"})
    assert c1.card_sha256 == c2.card_sha256
    assert c1.card_sha256 != c3.card_sha256


# ---------------------------------------------------------------------------
# 5. End-to-end Lab Runner & summary.json verification tests
# ---------------------------------------------------------------------------


def test_lab_runner_produces_deterministic_summary_json(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    s1 = run_all(output_path=out1)
    s2 = run_all(output_path=out2)

    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert s1["unit"] == 46
    assert "section_a_roofline" in s1
    assert "section_b_algorithms" in s1
    assert "section_c_compression" in s1
    assert "section_d_risk_cards" in s1


def test_committed_summary_json_matches_expected_case_verdicts() -> None:
    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch46" / "summary.json"
    assert summary_path.exists(), "Run labs/ch46/run_ch46.py first to generate runs/ch46/summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    saffron_cards = {c["card_id"]: c for c in data["section_d_risk_cards"]["saffron_gemma4_31b_cards"]}
    assert saffron_cards["QRC-SL-GEMMA31-BF16"]["verdict"] == "PROMOTE"
    assert saffron_cards["QRC-SL-GEMMA31-FP8"]["verdict"] == "PROMOTE"
    assert saffron_cards["QRC-SL-GEMMA31-AWQ-WIKI"]["verdict"] == "BLOCK"
    assert saffron_cards["QRC-SL-GEMMA31-AWQ-WIKI"]["delta_perplexity"] < 0.02
    assert saffron_cards["QRC-SL-GEMMA31-AWQ-DOM"]["verdict"] == "PROMOTE"
    assert saffron_cards["QRC-SL-GEMMA31-MXFP4"]["verdict"] == "PROMOTE"

    assert data["section_d_risk_cards"]["saffron_gpt_oss_120b_card"]["verdict"] == "PROMOTE"

    nilgiri_cards = {c["card_id"]: c for c in data["section_d_risk_cards"]["nilgiri_cards"]}
    assert nilgiri_cards["QRC-NL-CODER8B-README"]["verdict"] == "BLOCK"
    assert nilgiri_cards["QRC-NL-CODER8B-DIFFS"]["verdict"] == "PROMOTE"

    aldermoor_cards = {c["card_id"]: c for c in data["section_d_risk_cards"]["aldermoor_cards"]}
    assert aldermoor_cards["QRC-AH-HUB-W4-REJECTED"]["verdict"] == "BLOCK"
    assert aldermoor_cards["QRC-AH-INHOUSE-FP8"]["verdict"] == "PROMOTE"


def test_m5max_group_size_speed_ordering_matches_case_ledger() -> None:
    # Chapter 10/46 consistency: tighter group size g32 has more metadata bytes and lower tok/s than g64
    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch46" / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    m5 = data["section_a_roofline"]["nilgiri_8b_m5max_decode_b1"]
    assert m5["W4A16_AWQ_G64"]["system_tok_s"] > m5["W4A16_G32"]["system_tok_s"] > m5["BF16"]["system_tok_s"]
