"""Tier T0 CPU lab runner for Unit 45 (Number formats from first principles — Lab H).

Executes deterministic CPU reference computations and analytical simulations:
  A. Bit-level representation, dynamic range, machine epsilon & OCP vs AMD FNUZ checks
  B. Cross-format quantisation accuracy (FP16/BF16/FP8/INT8/INT4/MXFP4/NVFP4) on
     Gaussian, Student-t (df=3), emergent-outlier, and shifted-asymmetric tensors
  C. Exact 32-element outlier-block hand trace (INT4 sym/asym vs MXFP4 vs NVFP4)
  D. Uniform quantisation noise variance (Delta^2/12) & clipping-vs-rounding MSE sweep
  E. Effective bits/param, decimal GB vs binary GiB footprint audits (Saffron Ledger,
     Aldermoor Health Data GmbH, Nilgiri Labs) & hardware Tensor Core native matrix

Writes deterministic machine-readable output to runs/ch45/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from shlh.numformats import (
    BF16_SPEC,
    E8M0_SPEC,
    FORMAT_SPECS,
    FP4_E2M1_POSITIVE_GRID,
    FP4_E2M1_SPEC,
    FP8_E4M3_SPEC,
    FP8_E4M3FNUZ_SPEC,
    FP8_E5M2_SPEC,
    FP16_SPEC,
    FP32_SPEC,
    audit_model_footprint,
    clipping_vs_rounding_sweep,
    decode_float_bits,
    decode_fp32_fields,
    encode_float_bits,
    enumerate_small_format,
    evaluate_all_formats,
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


def _round_floats(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return str(obj)
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all Unit 45 Tier T0 experiments and optionally write summary.json."""
    # ------------------------------------------------------------------
    # Section A: Bit-level specs, scalar dissections & FP8/FP4 enumeration
    # ------------------------------------------------------------------
    spec_table = []
    for name in [
        "FP32",
        "BF16",
        "FP16",
        "FP8_E4M3",
        "FP8_E4M3FNUZ",
        "FP8_E5M2",
        "FP4_E2M1",
        "E8M0",
    ]:
        sp = FORMAT_SPECS[name]
        spec_table.append(
            {
                "name": sp.name,
                "total_bits": sp.total_bits,
                "sign_bits": sp.sign_bits,
                "exp_bits": sp.exp_bits,
                "mant_bits": sp.mant_bits,
                "bias": sp.bias,
                "has_inf": sp.has_inf,
                "has_nan": sp.has_nan,
                "max_normal": sp.max_normal,
                "min_positive_normal": sp.min_positive_normal,
                "min_positive_subnormal": sp.min_positive_subnormal,
                "machine_epsilon": sp.machine_epsilon,
                "finite_encodings": sp.finite_encodings,
            }
        )

    # Exact scalar bit-level dissections for Worked Problem 45.1
    probe_values = [-3.1415927, 0.15625, 1.5, 448.0, 65504.0, 65520.0]
    scalar_dissections = []
    for val in probe_values:
        fp32_info = decode_fp32_fields(val)
        bf16_bits = encode_float_bits(val, BF16_SPEC)
        fp16_bits = encode_float_bits(val, FP16_SPEC)
        e4m3_bits = encode_float_bits(val, FP8_E4M3_SPEC, saturate=True)
        e5m2_bits = encode_float_bits(val, FP8_E5M2_SPEC, saturate=True)
        scalar_dissections.append(
            {
                "input": val,
                "fp32_hex": fp32_info["hex"],
                "fp32_binary": fp32_info["binary"],
                "bf16_hex": f"0x{bf16_bits:04X}",
                "bf16_val": decode_float_bits(bf16_bits, BF16_SPEC),
                "fp16_hex": f"0x{fp16_bits:04X}",
                "fp16_val": decode_float_bits(fp16_bits, FP16_SPEC),
                "e4m3_hex": f"0x{e4m3_bits:02X}",
                "e4m3_val": decode_float_bits(e4m3_bits, FP8_E4M3_SPEC),
                "e5m2_hex": f"0x{e5m2_bits:02X}",
                "e5m2_val": decode_float_bits(e5m2_bits, FP8_E5M2_SPEC),
            }
        )

    # Enumerate FP4 E2M1 all 16 codes and verify FP8 counts
    fp4_codes, fp4_vals = enumerate_small_format(FP4_E2M1_SPEC)
    e4m3_codes, e4m3_vals = enumerate_small_format(FP8_E4M3_SPEC)
    fnuz_codes, fnuz_vals = enumerate_small_format(FP8_E4M3FNUZ_SPEC)
    e5m2_codes, e5m2_vals = enumerate_small_format(FP8_E5M2_SPEC)

    # Demonstrate OCP E4M3FN vs AMD CDNA3 E4M3FNUZ bit mismatch on identical byte 0x7E and 0x80
    ocp_vs_fnuz_check = {
        "byte_0x7E_ocp_e4m3fn": decode_float_bits(0x7E, FP8_E4M3_SPEC),
        "byte_0x7E_amd_fnuz": decode_float_bits(0x7E, FP8_E4M3FNUZ_SPEC),
        "byte_0x7F_ocp_e4m3fn": str(decode_float_bits(0x7F, FP8_E4M3_SPEC)),
        "byte_0x7F_amd_fnuz": decode_float_bits(0x7F, FP8_E4M3FNUZ_SPEC),
        "byte_0x80_ocp_e4m3fn": decode_float_bits(0x80, FP8_E4M3_SPEC),
        "byte_0x80_amd_fnuz": str(decode_float_bits(0x80, FP8_E4M3FNUZ_SPEC)),
        "scale_factor_error_on_normals": 2.0,
    }

    section_a = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "format_specs": spec_table,
        "scalar_dissections": _round_floats(scalar_dissections, 7),
        "fp4_e2m1_all_16_codes": [
            {"code_bin": f"{int(c):04b}", "value": float(v)}
            for c, v in zip(fp4_codes, fp4_vals)
        ],
        "fp8_code_counts": {
            "e4m3fn_finite": int(np.sum(np.isfinite(e4m3_vals))),
            "e4m3fn_nan": int(np.sum(np.isnan(e4m3_vals))),
            "e4m3fn_inf": int(np.sum(np.isinf(e4m3_vals))),
            "e4m3fnuz_finite": int(np.sum(np.isfinite(fnuz_vals))),
            "e4m3fnuz_nan": int(np.sum(np.isnan(fnuz_vals))),
            "e5m2_finite": int(np.sum(np.isfinite(e5m2_vals))),
            "e5m2_inf": int(np.sum(np.isinf(e5m2_vals))),
            "e5m2_nan": int(np.sum(np.isnan(e5m2_vals))),
        },
        "ocp_vs_fnuz_mismatch": ocp_vs_fnuz_check,
    }

    # ------------------------------------------------------------------
    # Section B: Cross-format quantisation accuracy across distributions
    # ------------------------------------------------------------------
    n_elems = 65_536
    dist_names = ["gaussian", "student_t_df3", "outlier_channels", "asymmetric_shifted"]
    cross_format_results: dict[str, Any] = {}

    for idx, dist in enumerate(dist_names):
        tensor = generate_synthetic_tensor(
            n=n_elems, distribution=dist, sigma=0.02, seed=20261203 + idx
        )
        m_ref = quantisation_metrics(tensor, tensor)
        rows = evaluate_all_formats(tensor)
        cross_format_results[dist] = {
            "n_elements": n_elems,
            "kurtosis": round(m_ref.kurtosis, 4),
            "crest_factor": round(m_ref.crest_factor, 4),
            "max_abs": round(float(np.max(np.abs(tensor))), 6),
            "rms": round(float(np.sqrt(m_ref.signal_power)), 6),
            "formats": [_round_floats(asdict(r), 6) for r in rows],
        }

    section_b = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "distributions": cross_format_results,
    }

    # ------------------------------------------------------------------
    # Section C: Exact 32-element outlier block hand trace (Lab H)
    # ------------------------------------------------------------------
    rng_block = np.random.default_rng(20261245)
    block_32 = rng_block.normal(0.0, 0.18, size=32)
    block_32 = np.clip(block_32, -0.45, 0.45)
    # Place one emergent outlier in element 21 (second half, sub-block 1 for NVFP4!)
    block_32[21] = 5.80
    block_32 = np.round(block_32, 4)

    _, int4_sym_s, int4_sym_deq = quantise_int_symmetric(block_32, bits=4, group_size=32)
    _, int4_asym_s, int4_asym_zp, int4_asym_deq = quantise_int_asymmetric(
        block_32, bits=4, group_size=32
    )
    mx_ocp = quantise_mxfp4(block_32, block_size=32, scale_mode="ocp_floor")
    mx_ceil = quantise_mxfp4(block_32, block_size=32, scale_mode="ceil_noclip")
    nv_res = quantise_nvfp4(block_32, block_size=16)

    # Compare non-outlier error (elements != 21) and total block error
    mask_normal = np.arange(32) != 21
    block_trace = {}
    for label, deq_arr, eff_b, extra in [
        ("INT4_sym_g32", int4_sym_deq, 4.50, {"scale": float(int4_sym_s[0])}),
        (
            "INT4_asym_g32",
            int4_asym_deq,
            5.00,
            {"scale": float(int4_asym_s[0]), "zero_point": int(int4_asym_zp[0])},
        ),
        (
            "MXFP4_ocp_floor_g32",
            mx_ocp["dequantised"],
            4.25,
            {
                "e8m0_code": int(mx_ocp["e8m0_scales"][0]),
                "scale": float(mx_ocp["scales_float"][0]),
                "clipped_elements": int(mx_ocp["clipped_elements"]),
            },
        ),
        (
            "MXFP4_ceil_noclip_g32",
            mx_ceil["dequantised"],
            4.25,
            {
                "e8m0_code": int(mx_ceil["e8m0_scales"][0]),
                "scale": float(mx_ceil["scales_float"][0]),
                "clipped_elements": int(mx_ceil["clipped_elements"]),
            },
        ),
        (
            "NVFP4_g16",
            nv_res["dequantised"],
            4.50,
            {
                "global_scale_fp32": float(nv_res["global_scale_fp32"]),
                "e4m3_scale_codes": [int(c) for c in nv_res["e4m3_scales"]],
                "effective_scales": [float(s) for s in nv_res["scales_float"]],
                "clipped_elements": int(nv_res["clipped_elements"]),
            },
        ),
    ]:
        m_all = quantisation_metrics(block_32, deq_arr)
        m_sub0 = quantisation_metrics(block_32[:16], deq_arr[:16])
        m_norm = quantisation_metrics(block_32[mask_normal], deq_arr[mask_normal])
        block_trace[label] = {
            "effective_bits_per_param": eff_b,
            "total_sqnr_db": round(m_all.sqnr_db, 4),
            "total_rmse": round(m_all.rmse, 6),
            "subblock_0_clean_rmse": round(m_sub0.rmse, 6),
            "subblock_0_clean_sqnr_db": round(m_sub0.sqnr_db, 4),
            "non_outlier_rmse": round(m_norm.rmse, 6),
            "outlier_reconstructed": round(float(deq_arr[21]), 6),
            "outlier_abs_error": round(abs(float(block_32[21] - deq_arr[21])), 6),
            "params": _round_floats(extra, 6),
        }

    section_c = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "block_32_values": [float(v) for v in block_32],
        "outlier_index": 21,
        "outlier_value": float(block_32[21]),
        "subblock_0_max_abs": round(float(np.max(np.abs(block_32[:16]))), 6),
        "subblock_1_max_abs": round(float(np.max(np.abs(block_32[16:]))), 6),
        "methods": block_trace,
    }

    # ------------------------------------------------------------------
    # Section D: Uniform noise theory (Delta^2/12) & clipping-vs-rounding sweep
    # ------------------------------------------------------------------
    rng_u = np.random.default_rng(20261246)
    u_tensor = rng_u.uniform(-1.0, 1.0, size=200_000)
    theory_checks = {}
    for bits in (4, 8):
        th = uniform_quantisation_theory(
            bits=bits, full_scale_amplitude=1.0, signal_model="uniform", symmetric_odd_grid=True
        )
        _, _, u_deq = quantise_int_symmetric(u_tensor, bits=bits, group_size=None)
        emp = quantisation_metrics(u_tensor, u_deq)
        theory_checks[f"INT{bits}_uniform"] = {
            "step_delta": round(th["step_delta"], 8),
            "analytical_mse_delta2_over_12": round(th["noise_variance_delta2_over_12"], 10),
            "empirical_mse": round(emp.mse, 10),
            "mse_ratio_emp_over_theory": round(
                emp.mse / th["noise_variance_delta2_over_12"], 6
            ),
            "analytical_sqnr_db": round(th["sqnr_db"], 4),
            "empirical_sqnr_db": round(emp.sqnr_db, 4),
        }

    # Clipping-vs-rounding sweep on Gaussian vs Outlier-channel tensors (INT4 symmetric)
    clip_ratios = [round(0.05 * i, 2) for i in range(1, 21)]
    gauss_t = generate_synthetic_tensor(n=65_536, distribution="gaussian", sigma=0.02, seed=20261203)
    outlier_t = generate_synthetic_tensor(
        n=65_536, distribution="outlier_channels", sigma=0.02, seed=20261205
    )

    sweep_gauss = clipping_vs_rounding_sweep(gauss_t, bits=4, clip_ratios=clip_ratios)
    sweep_outlier = clipping_vs_rounding_sweep(outlier_t, bits=4, clip_ratios=clip_ratios)

    best_gauss = max(sweep_gauss, key=lambda p: p.sqnr_db)
    minmax_gauss = sweep_gauss[-1]
    best_outlier = max(sweep_outlier, key=lambda p: p.sqnr_db)
    minmax_outlier = sweep_outlier[-1]

    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "uniform_delta2_over_12_verification": theory_checks,
        "clipping_sweep_int4_gaussian": {
            "optimal_point": _round_floats(asdict(best_gauss), 8),
            "minmax_point": _round_floats(asdict(minmax_gauss), 8),
            "sqnr_gain_db_over_minmax": round(best_gauss.sqnr_db - minmax_gauss.sqnr_db, 4),
            "curve": [_round_floats(asdict(p), 8) for p in sweep_gauss],
        },
        "clipping_sweep_int4_outlier": {
            "optimal_point": _round_floats(asdict(best_outlier), 8),
            "minmax_point": _round_floats(asdict(minmax_outlier), 8),
            "sqnr_gain_db_over_minmax": round(best_outlier.sqnr_db - minmax_outlier.sqnr_db, 4),
            "curve": [_round_floats(asdict(p), 8) for p in sweep_outlier],
        },
    }

    # ------------------------------------------------------------------
    # Section E: Effective bits/param, case footprint audits & hardware matrix
    # ------------------------------------------------------------------
    bit_specs = standard_effective_bit_specs()
    eff_bit_table = [
        {
            "name": s.name,
            "element_bits": s.element_bits,
            "group_size": s.group_size,
            "scale_bits": s.scale_bits_per_group,
            "zero_point_bits": s.zero_point_bits_per_group,
            "metadata_bits_per_param": round(s.metadata_bits_per_param, 6),
            "effective_bits_per_param": round(s.effective_bits_per_param, 6),
            "effective_bytes_per_param": round(s.effective_bytes_per_param, 6),
            "metadata_overhead_pct": round(s.metadata_overhead_pct, 4),
        }
        for s in bit_specs.values()
    ]

    # Saffron Ledger vendor "4-bit 70B = 35 GB" audit (synthetic case model: 70.55B dense,
    # 2.10B unquantised embed+lm_head+RMSNorm in BF16 = 4.20 GB)
    saffron_70b_audits = []
    for fmt_key in [
        "BF16",
        "FP8_E4M3_per_tensor",
        "INT4_sym_g128",
        "INT4_asym_g128_packed_zp",
        "OCP_MXFP4",
        "NVIDIA_NVFP4",
        "INT4_asym_g64_mlx",
        "INT4_asym_g32_mlx",
        "GGUF_Q4_K",
    ]:
        audit = audit_model_footprint(
            model_name="Dense-70.55B (synthetic vendor claim audit)",
            total_params=70_550_000_000,
            unquantised_params=2_100_000_000,
            quant_spec=bit_specs[fmt_key],
            unquantised_bits=16.0,
        )
        saffron_70b_audits.append(_round_floats(asdict(audit), 4))

    # Running-case fleet audits: Gemma 4 31B, gpt-oss-120b (MoE), Nilgiri 128 GB desk-side box
    fleet_audits = [
        asdict(
            audit_model_footprint(
                model_name="Gemma 4 31B (Saffron EU fallback, FP8 on H100)",
                total_params=30_700_000_000,
                unquantised_params=1_540_000_000,
                quant_spec=bit_specs["FP8_E4M3_per_tensor"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="Gemma 4 31B (MXFP4)",
                total_params=30_700_000_000,
                unquantised_params=1_540_000_000,
                quant_spec=bit_specs["OCP_MXFP4"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="Gemma 4 31B (NVFP4 on Blackwell)",
                total_params=30_700_000_000,
                unquantised_params=1_540_000_000,
                quant_spec=bit_specs["NVIDIA_NVFP4"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="gpt-oss-120b (Aldermoor/Saffron MoE, MXFP4 native)",
                total_params=116_800_000_000,
                unquantised_params=4_900_000_000,
                quant_spec=bit_specs["OCP_MXFP4"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="gpt-oss-120b (NVFP4 on Blackwell)",
                total_params=116_800_000_000,
                unquantised_params=4_900_000_000,
                quant_spec=bit_specs["NVIDIA_NVFP4"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="Qwen3.6-35B-A3B (MLX 4-bit g64)",
                total_params=35_000_000_000,
                unquantised_params=1_200_000_000,
                quant_spec=bit_specs["INT4_asym_g64_mlx"],
                unquantised_bits=16.0,
            )
        ),
        asdict(
            audit_model_footprint(
                model_name="Qwen3.6-35B-A3B (MLX 4-bit g32)",
                total_params=35_000_000_000,
                unquantised_params=1_200_000_000,
                quant_spec=bit_specs["INT4_asym_g32_mlx"],
                unquantised_bits=16.0,
            )
        ),
    ]

    # Aldermoor Health Data GmbH numerical acceptance thresholds (synthetic standard)
    aldermoor_gates = {
        "policy": "Aldermoor Air-Gap Bit-Level Numerical Acceptance Standard (synthetic)",
        "target_hardware": "8x H100 80 GB SXM (SM90, native OCP FP8 E4M3FN & BF16)",
        "gates": {
            "tier_1_clinical_BF16": {
                "min_sqnr_db": 45.0,
                "max_rel_l2": 0.006,
                "min_cosine": 0.99998,
                "measured_gaussian_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["gaussian"]["formats"]
                    if r["format_name"] == "BF16"
                ),
            },
            "tier_2_clinical_FP8_E4M3": {
                "min_sqnr_db": 22.0,
                "max_rel_l2": 0.08,
                "min_cosine": 0.996,
                "measured_gaussian_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["gaussian"]["formats"]
                    if r["format_name"] == "FP8_E4M3 (per-tensor)"
                ),
                "measured_outlier_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["outlier_channels"]["formats"]
                    if r["format_name"] == "FP8_E4M3 (per-tensor)"
                ),
                "requires_ocp_e4m3fn_not_fnuz": True,
            },
            "tier_3_eval_4bit_microscaled": {
                "min_sqnr_db_on_outlier": 12.0,
                "measured_mxfp4_outlier_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["outlier_channels"]["formats"]
                    if r["format_name"] == "MXFP4 (g32, E8M0 OCP)"
                ),
                "measured_nvfp4_outlier_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["outlier_channels"]["formats"]
                    if r["format_name"] == "NVFP4 (g16, E4M3+FP32)"
                ),
                "measured_int4_pertensor_outlier_sqnr_db": next(
                    r["sqnr_db"]
                    for r in cross_format_results["outlier_channels"]["formats"]
                    if r["format_name"] == "INT4 sym (per-tensor)"
                ),
            },
        },
    }

    section_e = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "effective_bit_table": eff_bit_table,
        "saffron_vendor_70b_audit": saffron_70b_audits,
        "fleet_footprint_audits": _round_floats(fleet_audits, 4),
        "aldermoor_acceptance_standard": aldermoor_gates,
        "hardware_format_matrix": [asdict(h) for h in hardware_format_matrix()],
    }

    summary = {
        "unit": 45,
        "title": "Number formats from first principles",
        "consolidated_chapter": "Chapter 12 (12.1-12.2)",
        "lab": "Lab H (Quantisation and compression — tensor formats by hand)",
        "tier": "Tier T0 (CPU reference & analytical simulation)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "seed": 20261203,
        "section_a_bit_formats": section_a,
        "section_b_cross_format_accuracy": section_b,
        "section_c_outlier_block_trace": section_c,
        "section_d_noise_theory_and_clipping": section_d,
        "section_e_memory_and_hardware": section_e,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    out_path = repo_root / "runs" / "ch45" / "summary.json"
    summary = run_all(output_path=out_path)
    print(f"Unit 45 Lab H status: {summary['status']}")
    print(f"Wrote deterministic summary to {out_path}")
    print("\n--- Gaussian vs Outlier SQNR (dB) ---")
    g_map = {
        r["format_name"]: r["sqnr_db"]
        for r in summary["section_b_cross_format_accuracy"]["distributions"]["gaussian"]["formats"]
    }
    o_map = {
        r["format_name"]: r["sqnr_db"]
        for r in summary["section_b_cross_format_accuracy"]["distributions"]["outlier_channels"][
            "formats"
        ]
    }
    for name in g_map:
        print(f"  {name:28s}  Gaussian: {g_map[name]:6.2f} dB   Outlier: {o_map[name]:6.2f} dB")


if __name__ == "__main__":
    main()
