"""Executable Tier T0 CPU Lab runner for Chapter 21 (GPU architecture for inference engineers).

Executes:
  Section A (SIMULATED / analytical): Accelerator ridge points & roofline sweep across
      A100, H100, H200, B200, Rubin (roadmap), MI300X, MI325X, MI350X, TPU v5p/v6e, M5 Pro/Max.
  Section B (SIMULATED / analytical): GEMM arithmetic intensity and critical batch size M*
      for LLM projection matrices (N=K=8192) across BF16, FP8, W4A16 (MXFP4), and NVFP4.
  Section C (SIMULATED / analytical): SM occupancy, register pressure, wave quantisation,
      shared-memory bank conflicts, and HBM coalescing efficiency on H100 SXM5.
  Section D (EXECUTED — PASS, Tier T0 CPU): NumPy FlashAttention-2 online softmax tiled
      implementation verified numerically against naive O(N^2) attention across causal and
      non-causal modes, plus analytical HBM IO scaling up to N=32,768.
  Section E (SIMULATED / analytical): Interconnect transfers (PCIe Gen4/5 pinned vs pageable,
      NVLink 4.0 vs PCIe ring all-reduce) and CUDA Graph decode launch-overhead model.
  Section F (SIMULATED / analytical): Running-case diagnostics for Saffron Ledger (H100 vs H200
      for ADR-0002 EU contract fallback & invoice extraction), Aldermoor (8x H100 profiler trace
      triage), and Nilgiri Labs (M5 Pro/Max unified memory vs discrete H100 roofline).

Writes deterministic output to 04-code/runs/ch21/summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from shlh.gpuarch import (
    ACCELERATORS,
    SYNTHETIC_CASE_PROFILES,
    analytical_attention_hbm_report,
    classify_profile,
    coalescing_efficiency,
    compute_sm_occupancy,
    critical_batch_size,
    decode_step_launch_overhead,
    flash_attention_tiled,
    gemm_analysis,
    naive_attention,
    pcie_transfer_time_us,
    ridge_point_flops_per_byte,
    ring_allreduce_time_us,
    shared_memory_bank_conflicts,
    wave_quantisation_efficiency,
)

ROOT = Path(__file__).resolve().parents[2]  # 04-code
OUT_DIR = ROOT / "runs" / "ch21"
SUMMARY_PATH = OUT_DIR / "summary.json"


def run_section_a_accelerators() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for key, spec in ACCELERATORS.items():
        bf16_ridge = ridge_point_flops_per_byte(spec, "BF16")
        fp8_ridge = ridge_point_flops_per_byte(spec, "FP8") if "FP8" in spec.dense_tflops else None
        fp4_ridge = ridge_point_flops_per_byte(spec, "FP4") if "FP4" in spec.dense_tflops else None
        rows.append({
            "key": key,
            "name": spec.name,
            "vendor": spec.vendor,
            "architecture": spec.architecture,
            "status": spec.status,
            "sm_or_cu": spec.sm_or_cu_count,
            "warp_size": spec.warp_size,
            "memory_gib": spec.memory_gib,
            "memory_decimal_gb": round(spec.memory_decimal_gb, 2),
            "hbm_type": spec.hbm_type,
            "bandwidth_gbs": spec.bandwidth_gbs,
            "bf16_tflops": spec.dense_tflops.get("BF16"),
            "fp8_tflops": spec.dense_tflops.get("FP8"),
            "fp4_tflops": spec.dense_tflops.get("FP4"),
            "bf16_ridge_flops_per_byte": round(bf16_ridge, 2),
            "fp8_ridge_flops_per_byte": round(fp8_ridge, 2) if fp8_ridge is not None else None,
            "fp4_ridge_flops_per_byte": round(fp4_ridge, 2) if fp4_ridge is not None else None,
            "interconnect_bidir_gbs": spec.interconnect_bidir_gbs,
            "tdp_watts": spec.tdp_watts,
        })
    return {
        "provenance": "SIMULATED (Tier T0) — analytical bounds from published/roadmap specs",
        "accelerators": rows,
    }


def run_section_b_gemm_roofline() -> Dict[str, Any]:
    h100 = ACCELERATORS["h100_sxm5_80g"]
    h200 = ACCELERATORS["h200_sxm_141g"]
    b200 = ACCELERATORS["b200_sxm_192g"]
    n, k = 8192, 8192
    batches = [1, 8, 32, 64, 128, 256, 320, 512, 1024, 4096]

    def sweep(spec, precision, act_b=None, w_b=None, out_b=None):
        out = []
        for m in batches:
            res = gemm_analysis(m, n, k, spec, precision, act_bytes=act_b, weight_bytes=w_b, out_bytes=out_b)
            out.append({
                "m": m,
                "arithmetic_intensity": round(res.arithmetic_intensity, 2),
                "regime": res.regime,
                "achieved_tflops": round(res.achieved_tflops, 2),
                "achieved_bw_gbs": round(res.achieved_bandwidth_gbs, 1),
                "compute_util_pct": round(res.compute_utilisation_pct, 2),
                "bw_util_pct": round(res.bandwidth_utilisation_pct, 2),
                "roofline_time_us": round(res.roofline_time_us, 2),
            })
        m_star = critical_batch_size(n, k, spec, precision, act_bytes=act_b, weight_bytes=w_b, out_bytes=out_b)
        return {
            "critical_m": round(m_star, 2) if m_star is not None else None,
            "ridge_point": round(ridge_point_flops_per_byte(spec, precision), 2),
            "points": out,
        }

    return {
        "provenance": "SIMULATED (Tier T0) — exact GEMM roofline for N=K=8192",
        "matrix_shape": {"n": n, "k": k},
        "h100_bf16": sweep(h100, "BF16"),
        "h100_fp8": sweep(h100, "FP8"),
        "h100_w4a16_mxfp4": sweep(h100, "BF16", act_b=2.0, w_b=4.25 / 8.0, out_b=2.0),
        "h200_bf16": sweep(h200, "BF16"),
        "h200_fp8": sweep(h200, "FP8"),
        "b200_nvfp4": sweep(b200, "FP4", act_b=4.5 / 8.0, w_b=4.5 / 8.0, out_b=2.0),
    }


def run_section_c_execution_hierarchy() -> Dict[str, Any]:
    h100 = ACCELERATORS["h100_sxm5_80g"]
    # Occupancy sweep across register counts at 256 threads/block (8 warps/block) and 32 KiB shared mem
    occ_cases = [
        ("low_reg_32_32kib", 256, 32, 32 * 1024),
        ("med_reg_64_48kib", 256, 64, 48 * 1024),
        ("high_reg_128_32kib", 256, 128, 32 * 1024),
        ("flash_style_128t_168r_112kib", 128, 168, 112 * 1024),
        ("shared_mem_heavy_256t_48r_128kib", 256, 48, 128 * 1024),
    ]
    occ_rows = []
    for label, tpb, regs, smem in occ_cases:
        res = compute_sm_occupancy(h100, tpb, regs, smem)
        occ_rows.append({
            "case": label,
            "threads_per_block": tpb,
            "regs_per_thread": regs,
            "shared_kib": round(smem / 1024.0, 1),
            "active_blocks_per_sm": res.active_blocks_per_sm,
            "active_warps_per_sm": res.active_warps_per_sm,
            "occupancy_pct": round(res.theoretical_occupancy * 100.0, 2),
            "limiting_resource": res.limiting_resource,
        })

    # Wave quantisation on H100 (132 SMs, 2 blocks/SM => wave size 264 blocks)
    wave_examples = {
        "blocks_264_exact_1_wave": round(wave_quantisation_efficiency(264, 132, 2), 4),
        "blocks_265_tail_1_block": round(wave_quantisation_efficiency(265, 132, 2), 4),
        "blocks_512_power_of_two": round(wave_quantisation_efficiency(512, 132, 2), 4),
        "blocks_528_exact_2_waves": round(wave_quantisation_efficiency(528, 132, 2), 4),
    }

    # Shared memory bank conflicts (FP32 = 4B, 32 banks)
    bank_rows = []
    for stride in (0, 1, 2, 4, 8, 16, 32, 33):
        bc = shared_memory_bank_conflicts(stride_elements=stride, element_bytes=4)
        bank_rows.append({
            "stride_elements": stride,
            "max_ways_per_bank": bc.max_ways_per_bank,
            "distinct_banks": bc.distinct_banks_touched,
            "broadcast_words": bc.broadcast_words,
            "efficiency_pct": round(bc.efficiency * 100.0, 2),
        })

    # Global memory coalescing (32 threads, FP32 = 4B, 32-byte sectors)
    coal_cases = {
        "coalesced_aligned": [i * 4 for i in range(32)],
        "misaligned_plus_4b": [4 + i * 4 for i in range(32)],
        "stride_2_fp32": [i * 8 for i in range(32)],
        "stride_8_fp32": [i * 32 for i in range(32)],
        "stride_32_fp32": [i * 128 for i in range(32)],
    }
    coal_rows = {}
    for name, addrs in coal_cases.items():
        c = coalescing_efficiency(addrs, element_bytes=4, sector_bytes=32)
        coal_rows[name] = {
            "useful_bytes": c.useful_bytes,
            "sectors_touched": c.sectors_touched,
            "bytes_fetched": c.bytes_fetched,
            "efficiency_pct": round(c.coalescing_efficiency * 100.0, 2),
        }

    return {
        "provenance": "SIMULATED (Tier T0) — exact CUDA SM resource equations",
        "occupancy_h100": occ_rows,
        "wave_quantisation_h100_2blk": wave_examples,
        "shared_memory_bank_conflicts": bank_rows,
        "global_memory_coalescing": coal_rows,
    }


def run_section_d_flash_attention() -> Dict[str, Any]:
    rng = np.random.default_rng(20261203)
    verified_runs = []
    for seq_len, head_dim, bq, bkv, causal in (
        (128, 64, 32, 32, False),
        (128, 64, 32, 32, True),
        (256, 64, 64, 32, True),
        (197, 48, 32, 24, True),  # non-multiple tile boundary test
    ):
        q = rng.standard_normal((seq_len, head_dim)).astype(np.float64) * 0.5
        k = rng.standard_normal((seq_len, head_dim)).astype(np.float64) * 0.5
        v = rng.standard_normal((seq_len, head_dim)).astype(np.float64) * 0.5
        o_naive, st_naive = naive_attention(q, k, v, causal=causal)
        o_flash, st_flash = flash_attention_tiled(q, k, v, block_q=bq, block_kv=bkv, causal=causal)
        max_abs_err = float(np.max(np.abs(o_naive - o_flash)))
        assert max_abs_err < 1e-12, f"FlashAttention mismatch: {max_abs_err}"
        verified_runs.append({
            "seq_len": seq_len,
            "head_dim": head_dim,
            "block_q": bq,
            "block_kv": bkv,
            "causal": causal,
            "max_abs_error": max_abs_err,
            "naive_hbm_elements": st_naive.total_hbm_elements,
            "flash_hbm_elements": st_flash.total_hbm_elements,
            "io_reduction_factor": round(st_naive.total_hbm_elements / st_flash.total_hbm_elements, 2),
            "naive_peak_intermediate_elements": st_naive.peak_hbm_intermediate_elements,
            "flash_peak_intermediate_elements": st_flash.peak_hbm_intermediate_elements,
            "status": "EXECUTED — PASS (Tier T0 CPU)",
        })

    # Analytical HBM IO scaling for 32 heads, d=128, FP16/BF16 (2 B), Hopper 128 KiB SRAM tile budget
    scaling = []
    for n_tok in (1024, 4096, 8192, 16384, 32768):
        rep = analytical_attention_hbm_report(
            seq_len=n_tok, head_dim=128, num_heads=32, sram_bytes_per_block=128 * 1024, element_bytes=2, causal=True
        )
        scaling.append({
            "seq_len": n_tok,
            "block_q": rep.block_q,
            "naive_hbm_gb": round(rep.naive_hbm_bytes / 1e9, 3),
            "flash_hbm_gb": round(rep.flash_hbm_bytes / 1e9, 3),
            "naive_peak_intermediate_gb": round(rep.naive_peak_intermediate_bytes / 1e9, 3),
            "hbm_reduction_factor": round(rep.hbm_reduction_factor, 2),
            "naive_ai_flops_per_byte": round(rep.naive_arithmetic_intensity, 2),
            "flash_ai_flops_per_byte": round(rep.flash_arithmetic_intensity, 2),
        })

    return {
        "cpu_reference_provenance": "EXECUTED — PASS (Tier T0 CPU)",
        "analytical_scaling_provenance": "SIMULATED (Tier T0)",
        "verified_cpu_runs": verified_runs,
        "analytical_scaling_32h_d128_causal": scaling,
    }


def run_section_e_interconnect_and_graphs() -> Dict[str, Any]:
    # 1 GiB weight shard / activation transfer across PCIe Gen4/Gen5 pinned vs pageable
    one_gib = float(1024 ** 3)
    pcie = {
        "gen4_x16_pageable_1gib": round(pcie_transfer_time_us(one_gib, gen=4, lanes=16, pinned=False).transfer_time_us / 1000.0, 2),
        "gen4_x16_pinned_1gib": round(pcie_transfer_time_us(one_gib, gen=4, lanes=16, pinned=True).transfer_time_us / 1000.0, 2),
        "gen5_x16_pageable_1gib": round(pcie_transfer_time_us(one_gib, gen=5, lanes=16, pinned=False).transfer_time_us / 1000.0, 2),
        "gen5_x16_pinned_1gib": round(pcie_transfer_time_us(one_gib, gen=5, lanes=16, pinned=True).transfer_time_us / 1000.0, 2),
    }

    # TP4 and TP8 all-reduce for hidden_dim=8192, BF16 (2 B), batch=32 tokens -> 524,288 B payload per layer (2x per layer * 64 layers = 128 all-reduces)
    payload_b32 = 32 * 8192 * 2  # 524,288 bytes (512 KiB)
    payload_b1024 = 1024 * 8192 * 2  # 16 MiB prefill chunk
    nvlink4_unidir = 450.0  # 900 GB/s bidir -> 450 GB/s unidir per H100
    pcie5_unidir = 52.0     # effective PCIe Gen5 x16 unidirectional
    collectives = {
        "tp4_b32_nvlink4_us": round(ring_allreduce_time_us(payload_b32, 4, nvlink4_unidir).transfer_time_us, 2),
        "tp8_b32_nvlink4_us": round(ring_allreduce_time_us(payload_b32, 8, nvlink4_unidir).transfer_time_us, 2),
        "tp8_b32_pcie5_fallback_us": round(ring_allreduce_time_us(payload_b32, 8, pcie5_unidir, fixed_latency_us=35.0).transfer_time_us, 2),
        "tp8_b1024_nvlink4_us": round(ring_allreduce_time_us(payload_b1024, 8, nvlink4_unidir).transfer_time_us, 2),
        "tp8_b1024_pcie5_fallback_us": round(ring_allreduce_time_us(payload_b1024, 8, pcie5_unidir, fixed_latency_us=35.0).transfer_time_us, 2),
    }

    # CUDA Graph launch-overhead comparison for a 64-layer model (5 kernels/layer = 320 kernels/step)
    graph_small_batch = decode_step_launch_overhead(
        num_kernels=320, mean_kernel_gpu_us=8.0, eager_host_launch_us=16.0, graph_launch_overhead_us=20.0, graph_inter_kernel_gap_us=0.5
    )
    graph_large_batch = decode_step_launch_overhead(
        num_kernels=320, mean_kernel_gpu_us=45.0, eager_host_launch_us=16.0, graph_launch_overhead_us=20.0, graph_inter_kernel_gap_us=0.5
    )

    return {
        "provenance": "SIMULATED (Tier T0) — analytical interconnect and CUDA Graph models",
        "pcie_transfer_ms": pcie,
        "allreduce_us": collectives,
        "cuda_graph_small_batch_b1": {
            "num_kernels": graph_small_batch.num_kernels,
            "gpu_work_ms": round(graph_small_batch.gpu_compute_time_us / 1000.0, 3),
            "eager_wall_ms": round(graph_small_batch.eager_wall_time_us / 1000.0, 3),
            "eager_gpu_util_pct": round(graph_small_batch.eager_gpu_utilisation_pct, 1),
            "graph_wall_ms": round(graph_small_batch.graph_wall_time_us / 1000.0, 3),
            "graph_gpu_util_pct": round(graph_small_batch.graph_gpu_utilisation_pct, 1),
            "speedup": round(graph_small_batch.speedup, 2),
        },
        "cuda_graph_large_batch_b64": {
            "num_kernels": graph_large_batch.num_kernels,
            "gpu_work_ms": round(graph_large_batch.gpu_compute_time_us / 1000.0, 3),
            "eager_wall_ms": round(graph_large_batch.eager_wall_time_us / 1000.0, 3),
            "eager_gpu_util_pct": round(graph_large_batch.eager_gpu_utilisation_pct, 1),
            "graph_wall_ms": round(graph_large_batch.graph_wall_time_us / 1000.0, 3),
            "graph_gpu_util_pct": round(graph_large_batch.graph_gpu_utilisation_pct, 1),
            "speedup": round(graph_large_batch.speedup, 2),
        },
    }


def run_section_f_running_cases() -> Dict[str, Any]:
    h100 = ACCELERATORS["h100_sxm5_80g"]
    h200 = ACCELERATORS["h200_sxm_141g"]
    m5_pro = ACCELERATORS["m5_pro_48g"]
    m5_max = ACCELERATORS["m5_max_128g"]

    # Saffron Ledger: ADR-0002 EU fallback (Gemma 4 31B FP8 weights = 30.7 GB, 2.662 GB BF16 KV/contract at 44.5k)
    # Compare single-GPU H100 (80 GiB = 85.90 GB dec; 72 GB usable after 8 GB CUDA/engine reserve) vs H200 (141 GiB = 151.40 GB dec; 133 GB usable)
    weights_gb = 30.7
    kv_per_contract_gb = 2.662
    h100_usable_gb = 72.0  # Matches Ch 5 & Ch 8 case ledger (30.7 + 41.3 = 72.0 GB)
    h200_usable_gb = 133.0  # 141 GiB (~151.4 GB) minus ~18.4 GB conservative headroom / matching 94% of GiB
    h100_max_conc = int((h100_usable_gb - weights_gb) // kv_per_contract_gb)
    h200_max_conc = int((h200_usable_gb - weights_gb) // kv_per_contract_gb)

    # Analytical decode ceiling at batch=1 (weights + 1 contract KV) and batch=15 (weights + 15 contracts KV) at 75% BW efficiency
    def decode_tok_s(spec, batch, bw_eff=0.75):
        bytes_per_step_gb = weights_gb + batch * kv_per_contract_gb
        step_s = bytes_per_step_gb / (spec.bandwidth_gbs * bw_eff)
        return batch / step_s, 1.0 / step_s

    h100_b1_tot, h100_b1_usr = decode_tok_s(h100, 1)
    h200_b1_tot, h200_b1_usr = decode_tok_s(h200, 1)
    h100_b15_tot, h100_b15_usr = decode_tok_s(h100, 15)
    h200_b15_tot, h200_b15_usr = decode_tok_s(h200, 15)

    # Aldermoor: classify all 5 synthetic profiler traces
    diagnostics = {}
    for key, snap in SYNTHETIC_CASE_PROFILES.items():
        v = classify_profile(snap)
        diagnostics[key] = {
            "snapshot_name": v.snapshot_name,
            "primary_bottleneck": v.primary_bottleneck,
            "secondary_flags": list(v.secondary_flags),
            "headroom_multiplier_bound": v.headroom_multiplier_bound,
            "evidence": list(v.evidence),
            "recommended_actions": list(v.recommended_actions),
        }

    # Nilgiri Labs: Unified memory (M5 Pro 48 GB / M5 Max 128 GB) vs H100 SXM5 comparison
    nilgiri_compare = {
        "m5_pro_ridge_bf16": round(ridge_point_flops_per_byte(m5_pro, "BF16"), 2),
        "m5_max_ridge_bf16": round(ridge_point_flops_per_byte(m5_max, "BF16"), 2),
        "h100_ridge_bf16": round(ridge_point_flops_per_byte(h100, "BF16"), 2),
        "h100_over_m5_pro_bw_ratio": round(h100.bandwidth_gbs / m5_pro.bandwidth_gbs, 2),
        "h100_over_m5_max_bw_ratio": round(h100.bandwidth_gbs / m5_max.bandwidth_gbs, 2),
        "h100_over_m5_max_compute_ratio": round(h100.peak_tflops("BF16") / m5_max.peak_tflops("BF16"), 2),
    }

    return {
        "provenance": "SIMULATED (Tier T0) — synthetic running-case calculations",
        "saffron_h100_vs_h200": {
            "weights_gb": weights_gb,
            "kv_per_contract_gb": kv_per_contract_gb,
            "h100_max_concurrent_contracts": h100_max_conc,
            "h200_max_concurrent_contracts": h200_max_conc,
            "h100_b1_user_tok_s": round(h100_b1_usr, 1),
            "h200_b1_user_tok_s": round(h200_b1_usr, 1),
            "h100_b15_total_tok_s": round(h100_b15_tot, 1),
            "h100_b15_user_tok_s": round(h100_b15_usr, 1),
            "h200_b15_total_tok_s": round(h200_b15_tot, 1),
            "h200_b15_user_tok_s": round(h200_b15_usr, 1),
            "h200_bw_speedup_over_h100": round(h200.bandwidth_gbs / h100.bandwidth_gbs, 3),
        },
        "profiler_diagnostics": diagnostics,
        "nilgiri_unified_vs_discrete": nilgiri_compare,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "chapter": 21,
        "title": "GPU architecture for inference engineers",
        "tier": "T0 (CPU reference + analytical/simulated models)",
        "section_a_accelerators": run_section_a_accelerators(),
        "section_b_gemm_roofline": run_section_b_gemm_roofline(),
        "section_c_execution_hierarchy": run_section_c_execution_hierarchy(),
        "section_d_flash_attention": run_section_d_flash_attention(),
        "section_e_interconnect_and_graphs": run_section_e_interconnect_and_graphs(),
        "section_f_running_cases": run_section_f_running_cases(),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote deterministic Chapter 21 lab summary to {SUMMARY_PATH}")
    # Quick console verification summary
    d_runs = summary["section_d_flash_attention"]["verified_cpu_runs"]
    max_err = max(r["max_abs_error"] for r in d_runs)
    print(f"FlashAttention CPU reference runs: {len(d_runs)} PASS, max_abs_error={max_err:.2e}")
    print(f"H100 BF16 M*={summary['section_b_gemm_roofline']['h100_bf16']['critical_m']}, "
          f"FP8 M*={summary['section_b_gemm_roofline']['h100_fp8']['critical_m']}, "
          f"W4A16 M*={summary['section_b_gemm_roofline']['h100_w4a16_mxfp4']['critical_m']}")
    print(f"Saffron H100 vs H200 max contracts: {summary['section_f_running_cases']['saffron_h100_vs_h200']['h100_max_concurrent_contracts']} "
          f"vs {summary['section_f_running_cases']['saffron_h100_vs_h200']['h200_max_concurrent_contracts']}")


if __name__ == "__main__":
    main()
