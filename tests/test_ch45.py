"""Rigorous pytest suite for Unit 45 (shlh.numformats & Lab H runner)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.numformats import (
    BF16_SPEC,
    BINARY_GIB,
    DECIMAL_GB,
    E8M0_SPEC,
    FP4_E2M1_POSITIVE_GRID,
    FP4_E2M1_SPEC,
    FP8_E4M3_SPEC,
    FP8_E4M3FNUZ_SPEC,
    FP8_E5M2_SPEC,
    FP16_SPEC,
    FP32_SPEC,
    audit_model_footprint,
    bits_to_fp32,
    clipping_vs_rounding_sweep,
    compute_kurtosis,
    decode_float_bits,
    decode_fp32_fields,
    encode_float_bits,
    enumerate_small_format,
    evaluate_all_formats,
    fp32_to_bits,
    generate_synthetic_tensor,
    hardware_format_matrix,
    quantisation_metrics,
    quantise_bf16,
    quantise_fp8_e4m3,
    quantise_fp8_e5m2,
    quantise_fp16,
    quantise_int_asymmetric,
    quantise_int_symmetric,
    quantise_mxfp4,
    quantise_nvfp4,
    standard_effective_bit_specs,
    uniform_quantisation_theory,
)

REPO_CODE_ROOT = Path(__file__).resolve().parents[1]


def test_fp32_bit_dissection_exact() -> None:
    """Verify IEEE 754 FP32 sign, exponent, mantissa, and special classifications."""
    d_pi = decode_fp32_fields(-3.1415927)
    assert d_pi["sign"] == 1
    assert d_pi["exp_raw"] == 128
    assert d_pi["unbiased_exp"] == 1
    assert d_pi["kind"] == "normal"
    assert d_pi["hex"] == "0xC0490FDB"

    d_exact = decode_fp32_fields(0.15625)  # 1.25 * 2^-3
    assert d_exact["sign"] == 0
    assert d_exact["unbiased_exp"] == -3
    assert d_exact["exp_raw"] == 124
    assert d_exact["mant_raw"] == (1 << 21)

    d_sub = decode_fp32_fields(2.0**-149)
    assert d_sub["kind"] == "subnormal"
    assert d_sub["exp_raw"] == 0
    assert d_sub["mant_raw"] == 1

    assert decode_fp32_fields(float("inf"))["kind"] == "inf"
    assert decode_fp32_fields(float("nan"))["kind"] == "nan"
    assert bits_to_fp32(fp32_to_bits(1.5)) == 1.5


def test_bf16_round_to_nearest_ties_to_even() -> None:
    """BF16 RNE must round half-ULP ties to even LSB and preserve FP32 exponent range."""
    # Between 1.0 (0x3F80) and 1.0 + 2^-7 (0x3F81): midpoint is 1.0 + 2^-8 -> ties to even 1.0
    tie_to_even_down = 1.0 + 2.0**-8
    assert encode_float_bits(tie_to_even_down, BF16_SPEC) == 0x3F80

    # Between 1.0 + 2^-7 (0x3F81, odd) and 1.0 + 2*2^-7 (0x3F82, even): midpoint ties up to 0x3F82
    tie_to_even_up = 1.0 + 2.0**-7 + 2.0**-8
    assert encode_float_bits(tie_to_even_up, BF16_SPEC) == 0x3F82

    # Vectorised quantise_bf16 matches scalar RNE
    arr = np.array([tie_to_even_down, tie_to_even_up, -3.1415927, 65520.0], dtype=np.float64)
    q = quantise_bf16(arr)
    assert q[0] == 1.0
    assert q[1] == 1.0 + 2.0**-6
    assert q[3] == 65536.0  # No FP16 overflow!


def test_fp16_dynamic_range_and_overflow() -> None:
    """FP16 represents 65504 exactly and overflows to +Inf at 65520 (max + 0.5*ULP)."""
    assert decode_float_bits(encode_float_bits(65504.0, FP16_SPEC), FP16_SPEC) == 65504.0
    assert math.isinf(decode_float_bits(encode_float_bits(65520.0, FP16_SPEC), FP16_SPEC))
    assert decode_float_bits(0x0001, FP16_SPEC) == 2.0**-24
    assert decode_float_bits(0x0400, FP16_SPEC) == 2.0**-14

    sat = quantise_fp16(np.array([65520.0, -70000.0]), saturate=True)
    assert np.allclose(sat, [65504.0, -65504.0])


def test_fp8_e4m3fn_complete_256_enumeration() -> None:
    """OCP FP8 E4M3FN has 254 finite codes, 2 NaNs (0x7F, 0xFF), 0 Infs, max 448.0."""
    codes, vals = enumerate_small_format(FP8_E4M3_SPEC)
    assert len(codes) == 256
    assert int(np.sum(np.isfinite(vals))) == 254
    assert int(np.sum(np.isnan(vals))) == 2
    assert int(np.sum(np.isinf(vals))) == 0
    assert math.isnan(decode_float_bits(0x7F, FP8_E4M3_SPEC))
    assert math.isnan(decode_float_bits(0xFF, FP8_E4M3_SPEC))
    assert decode_float_bits(0x7E, FP8_E4M3_SPEC) == 448.0
    assert decode_float_bits(0x01, FP8_E4M3_SPEC) == 2.0**-9
    assert decode_float_bits(0x08, FP8_E4M3_SPEC) == 2.0**-6


def test_fp8_e5m2_complete_256_enumeration() -> None:
    """OCP FP8 E5M2 has 248 finite codes, 2 Infs, 6 NaNs, max 57344.0."""
    codes, vals = enumerate_small_format(FP8_E5M2_SPEC)
    assert len(codes) == 256
    assert int(np.sum(np.isfinite(vals))) == 248
    assert int(np.sum(np.isinf(vals))) == 2
    assert int(np.sum(np.isnan(vals))) == 6
    assert decode_float_bits(0x7B, FP8_E5M2_SPEC) == 57344.0
    assert math.isinf(decode_float_bits(0x7C, FP8_E5M2_SPEC))
    assert decode_float_bits(0x01, FP8_E5M2_SPEC) == 2.0**-16


def test_amd_cdna3_e4m3fnuz_vs_ocp_e4m3fn_incompatibility() -> None:
    """Prove exact bit-level divergence between OCP E4M3FN and AMD CDNA3 E4M3FNUZ."""
    _, fnuz_vals = enumerate_small_format(FP8_E4M3FNUZ_SPEC)
    assert int(np.sum(np.isfinite(fnuz_vals))) == 255
    assert int(np.sum(np.isnan(fnuz_vals))) == 1

    # Byte 0x7E is 448.0 in OCP E4M3FN but 224.0 (2x smaller) in FNUZ due to bias 8 vs 7
    assert decode_float_bits(0x7E, FP8_E4M3_SPEC) == 448.0
    assert decode_float_bits(0x7E, FP8_E4M3FNUZ_SPEC) == 224.0

    # Byte 0x7F is NaN in OCP E4M3FN but 240.0 in FNUZ
    assert math.isnan(decode_float_bits(0x7F, FP8_E4M3_SPEC))
    assert decode_float_bits(0x7F, FP8_E4M3FNUZ_SPEC) == 240.0

    # Byte 0x80 is -0.0 in OCP E4M3FN but NaN in FNUZ!
    assert decode_float_bits(0x80, FP8_E4M3_SPEC) == 0.0
    assert math.copysign(1.0, decode_float_bits(0x80, FP8_E4M3_SPEC)) == -1.0
    assert math.isnan(decode_float_bits(0x80, FP8_E4M3FNUZ_SPEC))


def test_fp4_e2m1_exact_16_grid_and_rne_ties() -> None:
    """FP4 E2M1 encodes exactly {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} with RNE ties."""
    codes, vals = enumerate_small_format(FP4_E2M1_SPEC)
    assert len(codes) == 16
    assert np.all(np.isfinite(vals))
    assert np.array_equal(vals[:8], FP4_E2M1_POSITIVE_GRID)
    assert np.array_equal(vals[8:], -FP4_E2M1_POSITIVE_GRID)

    # Exact ties-to-even midpoints on positive codes (even LSB codes: 0->0, 2->1, 4->2, 6->4)
    ties = [
        (0.25, 0.0),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (5.0, 4.0),
    ]
    for inp, expected in ties:
        c = encode_float_bits(inp, FP4_E2M1_SPEC)
        assert decode_float_bits(c, FP4_E2M1_SPEC) == expected


def test_e8m0_scale_encoding_and_decoding() -> None:
    """E8M0 represents exact pure powers of two from 2^-127 to 2^127, with 0xFF as NaN."""
    assert decode_float_bits(0, E8M0_SPEC) == 2.0**-127
    assert decode_float_bits(127, E8M0_SPEC) == 1.0
    assert decode_float_bits(130, E8M0_SPEC) == 8.0
    assert decode_float_bits(254, E8M0_SPEC) == 2.0**127
    assert math.isnan(decode_float_bits(255, E8M0_SPEC))
    assert encode_float_bits(0.25, E8M0_SPEC) == 125
    assert encode_float_bits(0.0, E8M0_SPEC) == 255


def test_int_symmetric_bounds_and_non_multiple_group_length() -> None:
    """Symmetric INT8/INT4 preserves zero, respects [-Qmax, Qmax], and handles odd lengths."""
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, size=137)  # Not divisible by 32 or 128
    q8, s8, d8 = quantise_int_symmetric(x, bits=8, group_size=32)
    assert q8.shape == x.shape
    assert d8.shape == x.shape
    assert len(s8) == math.ceil(137 / 32)
    assert int(np.min(q8)) >= -127 and int(np.max(q8)) <= 127

    q4, _, d4 = quantise_int_symmetric(np.array([0.0, 7.0, -7.0]), bits=4, group_size=None)
    assert np.array_equal(q4, [0, 7, -7])
    assert np.allclose(d4, [0.0, 7.0, -7.0])


def test_int_asymmetric_beats_symmetric_on_shifted_distribution() -> None:
    """Asymmetric INT4 gains >= 3 dB SQNR over symmetric INT4 on shifted distributions."""
    x = generate_synthetic_tensor(16_384, distribution="asymmetric_shifted", sigma=0.02, seed=42)
    _, _, d_sym = quantise_int_symmetric(x, bits=4, group_size=128)
    q_asym, _, zp, d_asym = quantise_int_asymmetric(x, bits=4, group_size=128)

    assert int(np.min(q_asym)) >= 0 and int(np.max(q_asym)) <= 15
    assert int(np.min(zp)) >= 0 and int(np.max(zp)) <= 15
    m_sym = quantisation_metrics(x, d_sym)
    m_asym = quantisation_metrics(x, d_asym)
    assert m_asym.sqnr_db - m_sym.sqnr_db > 3.5


def test_mxfp4_effective_bits_and_scale_modes() -> None:
    """OCP MXFP4 has exact 4.25 bits/param; ocp_floor saturates (6,8) while ceil_noclip does not."""
    block = np.linspace(-0.5, 0.5, 32)
    block[0] = 7.5  # Lies in (6*2^0, 8*2^0): tests OCP floor vs ceil difference

    res_ocp = quantise_mxfp4(block, block_size=32, scale_mode="ocp_floor")
    res_ceil = quantise_mxfp4(block, block_size=32, scale_mode="ceil_noclip")

    assert res_ocp["effective_bits_per_param"] == 4.25
    assert res_ocp["scales_float"][0] == 1.0  # floor(log2(7.5)) - 2 = 2 - 2 = 0 -> 2^0 = 1.0
    assert res_ocp["dequantised"][0] == 6.0  # Saturated to max E2M1 = 6.0
    assert res_ocp["clipped_elements"] == 1

    assert res_ceil["scales_float"][0] == 2.0  # ceil(log2(7.5/6.0)) = 1 -> 2^1 = 2.0
    assert res_ceil["dequantised"][0] == 8.0  # 4.0 * 2.0 = 8.0 (nearest grid point to 7.5)
    assert res_ceil["clipped_elements"] == 0


def test_nvfp4_effective_bits_and_outlier_isolation() -> None:
    """NVFP4 uses 4.50 asymptotic bits/param and isolates an outlier to its 16-element half."""
    rng = np.random.default_rng(20261245)
    block = np.clip(rng.normal(0.0, 0.18, size=32), -0.45, 0.45)
    block[21] = 5.80

    nv = quantise_nvfp4(block, block_size=16)
    mx = quantise_mxfp4(block, block_size=32, scale_mode="ocp_floor")

    assert nv["asymptotic_bits_per_param"] == 4.5
    assert len(nv["e4m3_scales"]) == 2
    assert nv["scales_float"][0] < 0.2 * nv["scales_float"][1]

    # Clean sub-block 0 RMSE under NVFP4 must be dramatically lower than under MXFP4
    rmse_nv_sub0 = quantisation_metrics(block[:16], nv["dequantised"][:16]).rmse
    rmse_mx_sub0 = quantisation_metrics(block[:16], mx["dequantised"][:16]).rmse
    assert rmse_nv_sub0 < 0.25 * rmse_mx_sub0
    assert math.isclose(nv["dequantised"][21], 5.80, abs_tol=1e-3)


def test_uniform_noise_variance_delta2_over_12() -> None:
    """Empirical MSE of uniform quantisation matches analytical Delta^2 / 12 within 1.5%."""
    rng = np.random.default_rng(777)
    u = rng.uniform(-1.0, 1.0, size=200_000)
    for bits in (4, 8):
        th = uniform_quantisation_theory(bits=bits, full_scale_amplitude=1.0, signal_model="uniform")
        _, _, deq = quantise_int_symmetric(u, bits=bits, group_size=None)
        emp = quantisation_metrics(u, deq)
        ratio = emp.mse / th["noise_variance_delta2_over_12"]
        assert 0.985 <= ratio <= 1.015
        assert abs(emp.sqnr_db - th["sqnr_db"]) < 0.10


def test_six_db_per_mantissa_bit_law() -> None:
    """FP16 vs BF16 (3 mantissa bits) differs by ~18.06 dB; E4M3 vs E5M2 (1 bit) by ~6.02 dB."""
    x = generate_synthetic_tensor(65_536, distribution="gaussian", sigma=0.02, seed=20261203)
    m_fp16 = quantisation_metrics(x, quantise_fp16(x))
    m_bf16 = quantisation_metrics(x, quantise_bf16(x))
    m_e4m3 = quantisation_metrics(x, quantise_fp8_e4m3(x)[2])
    m_e5m2 = quantisation_metrics(x, quantise_fp8_e5m2(x)[2])

    assert abs((m_fp16.sqnr_db - m_bf16.sqnr_db) - 18.06) < 0.30
    assert abs((m_e4m3.sqnr_db - m_e5m2.sqnr_db) - 6.02) < 0.20


def test_floating_point_outlier_invariance_vs_integer_collapse() -> None:
    """FP8 E4M3 stays invariant under emergent outliers while per-tensor INT8 degrades sharply."""
    g = generate_synthetic_tensor(65_536, distribution="gaussian", sigma=0.02, seed=20261203)
    o = generate_synthetic_tensor(65_536, distribution="outlier_channels", sigma=0.02, seed=20261205)

    e4_g = quantisation_metrics(g, quantise_fp8_e4m3(g)[2]).sqnr_db
    e4_o = quantisation_metrics(o, quantise_fp8_e4m3(o)[2]).sqnr_db
    i8_g = quantisation_metrics(g, quantise_int_symmetric(g, bits=8)[2]).sqnr_db
    i8_o = quantisation_metrics(o, quantise_int_symmetric(o, bits=8)[2]).sqnr_db

    assert abs(e4_g - e4_o) < 0.5
    assert (i8_g - i8_o) > 8.0
    assert e4_o > i8_o  # FP8 overtakes INT8 when outliers appear!


def test_clipping_vs_rounding_decomposition_identity_and_optimum() -> None:
    """Total MSE equals rounding + clipping MSE exactly, and optimal clipping beats min-max."""
    x = generate_synthetic_tensor(32_768, distribution="gaussian", sigma=0.02, seed=101)
    sweep = clipping_vs_rounding_sweep(x, bits=4)
    for pt in sweep:
        assert math.isclose(pt.mse_total, pt.mse_rounding + pt.mse_clipping, rel_tol=1e-12)
        assert pt.mse_rounding >= 0.0 and pt.mse_clipping >= 0.0

    best = max(sweep, key=lambda p: p.sqnr_db)
    minmax = sweep[-1]
    assert best.clip_ratio < 1.0
    assert best.sqnr_db > minmax.sqnr_db + 3.0


def test_effective_bits_per_parameter_exact_identities() -> None:
    """Verify exact closed-form effective bit-widths for MXFP4, NVFP4, MLX, AWQ, and GGUF."""
    specs = standard_effective_bit_specs()
    assert specs["OCP_MXFP4"].effective_bits_per_param == 4.25
    assert specs["OCP_MXFP4"].effective_bytes_per_param == 0.53125
    assert specs["NVIDIA_NVFP4"].effective_bits_per_param == 4.50
    assert specs["NVIDIA_NVFP4"].effective_bytes_per_param == 0.5625
    assert specs["INT4_sym_g128"].effective_bits_per_param == 4.125
    assert specs["INT4_asym_g128_packed_zp"].effective_bits_per_param == 4.15625
    assert specs["INT4_asym_g64_mlx"].effective_bits_per_param == 4.50
    assert specs["INT4_asym_g32_mlx"].effective_bits_per_param == 5.00
    assert specs["GGUF_Q4_0"].effective_bits_per_param == 4.50
    assert specs["GGUF_Q4_K"].effective_bits_per_param == 4.50


def test_decimal_gb_vs_binary_gib_and_unquantised_layers() -> None:
    """Footprint audit distinguishes GB vs GiB exactly and catches unquantised-layer excess."""
    specs = standard_effective_bit_specs()
    audit = audit_model_footprint(
        model_name="Dense-70.55B",
        total_params=70_550_000_000,
        unquantised_params=2_100_000_000,
        quant_spec=specs["OCP_MXFP4"],
        unquantised_bits=16.0,
    )
    assert math.isclose(
        audit.actual_gb_decimal / audit.actual_gib_binary,
        BINARY_GIB / DECIMAL_GB,
        rel_tol=1e-9,
    )
    # Must exceed naive 70.55B * 0.5 B = 35.275 GB by ~15%
    assert audit.actual_gb_decimal > 40.0
    assert audit.excess_over_naive_pct > 14.0
    assert audit.fits_single_h100_80gb is True


def test_hardware_format_matrix_completeness() -> None:
    """Hardware matrix covers Ampere, Hopper, Blackwell, Rubin, CDNA3, CDNA4, Apple Silicon."""
    mat = hardware_format_matrix()
    names = [m.architecture for m in mat]
    assert len(mat) == 7
    assert any("Ampere" in n for n in names)
    assert any("Hopper" in n for n in names)
    assert any("Blackwell" in n for n in names)
    assert any("Rubin" in n for n in names)
    assert any("CDNA3" in n for n in names)
    assert any("CDNA4" in n for n in names)
    assert any("Apple Silicon" in n for n in names)

    hopper = next(m for m in mat if "Hopper" in m.architecture)
    blackwell = next(m for m in mat if "Blackwell" in m.architecture)
    cdna3 = next(m for m in mat if "CDNA3" in m.architecture)
    assert "Software" in hopper.mxfp4_nvfp4
    assert "Native" in blackwell.mxfp4_nvfp4
    assert "FNUZ" in cdna3.fp8_e4m3_e5m2


def test_zero_tensor_stability() -> None:
    """All quantisers handle all-zero tensors without division-by-zero or NaN."""
    z = np.zeros(64, dtype=np.float64)
    assert np.all(quantise_bf16(z) == 0.0)
    assert np.all(quantise_fp16(z) == 0.0)
    assert np.all(quantise_fp8_e4m3(z)[2] == 0.0)
    assert np.all(quantise_fp8_e5m2(z)[2] == 0.0)
    assert np.all(quantise_int_symmetric(z, bits=4, group_size=32)[2] == 0.0)
    assert np.all(quantise_int_asymmetric(z, bits=4, group_size=32)[3] == 0.0)
    assert np.all(quantise_mxfp4(z)["dequantised"] == 0.0)
    assert np.all(quantise_nvfp4(z)["dequantised"] == 0.0)


def test_invalid_argument_guards() -> None:
    """Invalid parameters raise ValueError cleanly."""
    x = np.ones(16)
    with pytest.raises(ValueError):
        quantise_int_symmetric(x, bits=1)
    with pytest.raises(ValueError):
        quantise_int_symmetric(x, bits=4, clip_ratio=0.0)
    with pytest.raises(ValueError):
        quantise_int_asymmetric(x, bits=4, clip_ratio=1.5)
    with pytest.raises(ValueError):
        quantise_mxfp4(x, block_size=0)
    with pytest.raises(ValueError):
        quantise_mxfp4(x, scale_mode="unknown")
    with pytest.raises(ValueError):
        quantise_nvfp4(x, block_size=-16)
    with pytest.raises(ValueError):
        enumerate_small_format(FP32_SPEC)
    with pytest.raises(ValueError):
        generate_synthetic_tensor(100, distribution="nonexistent")
    with pytest.raises(ValueError):
        quantisation_metrics(np.ones(4), np.ones(5))
    with pytest.raises(ValueError):
        audit_model_footprint("bad", 100, 101, standard_effective_bit_specs()["OCP_MXFP4"])


def test_kurtosis_gaussian_vs_heavy_tail() -> None:
    """Kurtosis is ~3.0 for Gaussian and >> 10 for Student-t(3) and outlier channels."""
    g = generate_synthetic_tensor(50_000, distribution="gaussian", seed=9)
    t = generate_synthetic_tensor(50_000, distribution="student_t_df3", seed=9)
    o = generate_synthetic_tensor(50_000, distribution="outlier_channels", seed=9)
    assert 2.8 <= compute_kurtosis(g) <= 3.2
    assert compute_kurtosis(t) > 15.0
    assert compute_kurtosis(o) > 40.0


def test_evaluate_all_formats_complete_and_ordered() -> None:
    """evaluate_all_formats returns all 13 format rows with finite SQNRs and monotonic 16b>8b>4b."""
    x = generate_synthetic_tensor(8_192, distribution="gaussian", sigma=0.02, seed=7)
    rows = evaluate_all_formats(x)
    assert len(rows) == 13
    by_name = {r.format_name: r for r in rows}
    assert by_name["FP16"].sqnr_db > by_name["BF16"].sqnr_db > by_name["FP8_E4M3 (per-tensor)"].sqnr_db
    assert by_name["NVFP4 (g16, E4M3+FP32)"].sqnr_db > by_name["MXFP4 (g32, E8M0 OCP)"].sqnr_db


def test_lab_runner_cli_determinism_and_schema(tmp_path: Path) -> None:
    """Running labs/ch45/run_ch45.py exits 0, writes valid summary.json, and is deterministic."""
    cmd = [sys.executable, str(REPO_CODE_ROOT / "labs" / "ch45" / "run_ch45.py")]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = REPO_CODE_ROOT / "runs" / "ch45" / "summary.json"
    assert summary_path.exists()
    first_text = summary_path.read_text(encoding="utf-8")
    data = json.loads(first_text)

    assert data["unit"] == 45
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in [
        "section_a_bit_formats",
        "section_b_cross_format_accuracy",
        "section_c_outlier_block_trace",
        "section_d_noise_theory_and_clipping",
        "section_e_memory_and_hardware",
    ]:
        assert key in data

    # Re-run to verify byte-for-byte determinism
    subprocess.run(cmd, cwd=str(REPO_CODE_ROOT), capture_output=True, text=True, check=True)
    second_text = summary_path.read_text(encoding="utf-8")
    assert first_text == second_text
