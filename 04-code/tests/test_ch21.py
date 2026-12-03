"""Pytest suite for Chapter 21 (GPU architecture for inference engineers)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shlh.gpuarch import (
    ACCELERATORS,
    GB_DEC,
    GIB,
    PRECISIONS,
    SYNTHETIC_CASE_PROFILES,
    ProfileSnapshot,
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
    roofline_curve,
    shared_memory_bank_conflicts,
    wave_quantisation_efficiency,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch21" / "run_ch21.py"
SUMMARY_PATH = CODE_ROOT / "runs" / "ch21" / "summary.json"


# --- 1. Precision & hardware specification invariants ---

def test_binary_gib_vs_decimal_gb_conversion():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    assert h100.memory_gib == 80.0
    assert math.isclose(h100.memory_decimal_gb, 80.0 * GIB / GB_DEC, rel_tol=1e-9)
    assert h100.memory_decimal_gb > h100.memory_gib  # 85.90 decimal GB > 80 GiB


def test_precision_effective_bit_widths():
    assert PRECISIONS["BF16"].bytes_per_element == 2.0
    assert PRECISIONS["FP8_E4M3"].bytes_per_element == 1.0
    assert math.isclose(PRECISIONS["MXFP4"].effective_bits, 4.25, rel_tol=1e-9)
    assert math.isclose(PRECISIONS["NVFP4"].effective_bits, 4.5, rel_tol=1e-9)


def test_unsupported_precision_raises_value_error():
    a100 = ACCELERATORS["a100_sxm4_80g"]
    with pytest.raises(ValueError, match="FP8"):
        a100.peak_tflops("FP8")
    with pytest.raises(ValueError, match="FP4"):
        ACCELERATORS["h100_sxm5_80g"].peak_tflops("FP4")


# --- 2. Roofline & GEMM arithmetic-intensity maths ---

def test_h100_and_h200_ridge_points_exact():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    h200 = ACCELERATORS["h200_sxm_141g"]
    assert math.isclose(ridge_point_flops_per_byte(h100, "BF16"), 989.4 * 1000 / 3350.0, rel_tol=1e-9)
    assert math.isclose(ridge_point_flops_per_byte(h100, "FP8"), 1978.9 * 1000 / 3350.0, rel_tol=1e-9)
    assert math.isclose(ridge_point_flops_per_byte(h200, "BF16"), 989.4 * 1000 / 4800.0, rel_tol=1e-9)
    # H200 has strictly lower ridge point than H100 because compute is identical and BW is 1.433x higher
    assert ridge_point_flops_per_byte(h200, "BF16") < ridge_point_flops_per_byte(h100, "BF16")


def test_gemm_critical_batch_invariance_bf16_vs_fp8():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    m_bf16 = critical_batch_size(8192, 8192, h100, "BF16")
    m_fp8 = critical_batch_size(8192, 8192, h100, "FP8")
    assert m_bf16 is not None and m_fp8 is not None
    # Moving both weights/activations and Tensor Cores from BF16 -> FP8 doubles both FLOP/s and AI,
    # leaving M* invariant (~318.3 tokens for N=K=8192).
    assert math.isclose(m_bf16, m_fp8, rel_tol=1e-3)
    assert math.isclose(m_bf16, 318.29, abs_tol=0.1)


def test_gemm_w4a16_reduces_critical_batch_nearly_4x():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    m_bf16 = critical_batch_size(8192, 8192, h100, "BF16")
    m_w4a16 = critical_batch_size(8192, 8192, h100, "BF16", act_bytes=2.0, weight_bytes=4.25 / 8.0, out_bytes=2.0)
    assert m_bf16 is not None and m_w4a16 is not None
    assert math.isclose(m_bf16 / m_w4a16, 16.0 / 4.25, rel_tol=1e-6)


def test_gemm_regime_transition_and_utilization_bounds():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    low_m = gemm_analysis(16, 8192, 8192, h100, "BF16")
    high_m = gemm_analysis(1024, 8192, 8192, h100, "BF16")
    assert low_m.regime == "memory_bound"
    assert math.isclose(low_m.bandwidth_utilisation_pct, 100.0, rel_tol=1e-6)
    assert low_m.compute_utilisation_pct < 10.0

    assert high_m.regime == "compute_bound"
    assert math.isclose(high_m.compute_utilisation_pct, 100.0, rel_tol=1e-6)
    assert high_m.bandwidth_utilisation_pct < 50.0


def test_critical_batch_returns_none_when_matrix_too_small_for_compute_bound():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    # N=64, K=64 cannot ever reach 295.34 FLOP/byte in BF16 (asymptotic AI = 64/2 = 32 FLOP/byte)
    assert critical_batch_size(64, 64, h100, "BF16") is None


def test_roofline_curve_monotonic_and_capped():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    pts = roofline_curve(h100, "BF16", [1.0, 10.0, 100.0, 295.34, 1000.0, 5000.0])
    tflops = [y for _, y in pts]
    assert tflops == sorted(tflops)
    assert math.isclose(tflops[-1], h100.peak_tflops("BF16"), rel_tol=1e-9)
    assert math.isclose(tflops[0], 3.35, rel_tol=1e-9)


def test_roofline_invalid_inputs_rejected():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    with pytest.raises(ValueError):
        gemm_analysis(0, 8192, 8192, h100, "BF16")
    with pytest.raises(ValueError):
        ridge_point_flops_per_byte(h100, "BF16", compute_eff=0.0)
    with pytest.raises(ValueError):
        roofline_curve(h100, "BF16", [-5.0])


# --- 3. SM occupancy, wave quantisation, bank conflicts, coalescing ---

def test_h100_sm_occupancy_register_vs_shared_memory_limits():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    reg_bound = compute_sm_occupancy(h100, threads_per_block=256, registers_per_thread=128, shared_mem_bytes_per_block=16 * 1024)
    assert reg_bound.active_blocks_per_sm == 2
    assert reg_bound.active_warps_per_sm == 16
    assert math.isclose(reg_bound.theoretical_occupancy, 0.25, rel_tol=1e-9)
    assert reg_bound.limiting_resource == "registers"

    smem_bound = compute_sm_occupancy(h100, threads_per_block=256, registers_per_thread=32, shared_mem_bytes_per_block=128 * 1024)
    assert smem_bound.active_blocks_per_sm == 1
    assert smem_bound.limiting_resource == "shared_memory"


def test_occupancy_rejects_excessive_registers_or_threads():
    h100 = ACCELERATORS["h100_sxm5_80g"]
    with pytest.raises(ValueError):
        compute_sm_occupancy(h100, threads_per_block=2048, registers_per_thread=32)
    with pytest.raises(ValueError):
        compute_sm_occupancy(h100, threads_per_block=256, registers_per_thread=300)


def test_wave_quantisation_tail_effect_on_132_sms():
    # 132 SMs * 2 blocks/SM = 264 blocks/wave
    assert math.isclose(wave_quantisation_efficiency(264, 132, 2), 1.0, rel_tol=1e-9)
    eff_tail = wave_quantisation_efficiency(265, 132, 2)
    assert math.isclose(eff_tail, 265.0 / 528.0, rel_tol=1e-9)
    assert eff_tail < 0.51


def test_shared_memory_bank_conflicts_and_plus_one_padding():
    broadcast = shared_memory_bank_conflicts(stride_elements=0, element_bytes=4)
    assert broadcast.max_ways_per_bank == 1
    assert broadcast.broadcast_words == 1

    unit_stride = shared_memory_bank_conflicts(stride_elements=1, element_bytes=4)
    assert unit_stride.max_ways_per_bank == 1
    assert unit_stride.distinct_banks_touched == 32

    worst = shared_memory_bank_conflicts(stride_elements=32, element_bytes=4)
    assert worst.max_ways_per_bank == 32
    assert math.isclose(worst.efficiency, 1.0 / 32.0, rel_tol=1e-9)

    padded = shared_memory_bank_conflicts(stride_elements=33, element_bytes=4)
    assert padded.max_ways_per_bank == 1
    assert padded.efficiency == 1.0


def test_global_memory_coalescing_sectors():
    aligned = coalescing_efficiency([i * 4 for i in range(32)], element_bytes=4, sector_bytes=32)
    assert aligned.sectors_touched == 4
    assert aligned.coalescing_efficiency == 1.0

    misaligned = coalescing_efficiency([4 + i * 4 for i in range(32)], element_bytes=4, sector_bytes=32)
    assert misaligned.sectors_touched == 5
    assert math.isclose(misaligned.coalescing_efficiency, 0.8, rel_tol=1e-9)

    strided = coalescing_efficiency([i * 128 for i in range(32)], element_bytes=4, sector_bytes=32)
    assert strided.sectors_touched == 32
    assert math.isclose(strided.coalescing_efficiency, 0.125, rel_tol=1e-9)


# --- 4. FlashAttention CPU numerical equivalence & HBM IO reduction ---

@pytest.mark.parametrize("seq_len,head_dim,bq,bkv,causal", [
    (64, 32, 16, 16, False),
    (64, 32, 16, 16, True),
    (137, 48, 32, 24, False),
    (137, 48, 32, 24, True),
])
def test_flash_attention_matches_naive_to_machine_precision(seq_len, head_dim, bq, bkv, causal):
    rng = np.random.default_rng(42 + seq_len + int(causal))
    q = rng.standard_normal((seq_len, head_dim)) * 0.8
    k = rng.standard_normal((seq_len, head_dim)) * 0.8
    v = rng.standard_normal((seq_len, head_dim)) * 0.8

    o_naive, st_naive = naive_attention(q, k, v, causal=causal)
    o_flash, st_flash = flash_attention_tiled(q, k, v, block_q=bq, block_kv=bkv, causal=causal)

    assert o_flash.shape == o_naive.shape
    assert np.allclose(o_flash, o_naive, atol=1e-12, rtol=1e-12)
    assert st_flash.peak_hbm_intermediate_elements == 0
    assert st_naive.peak_hbm_intermediate_elements == 2 * seq_len * seq_len


def test_analytical_attention_hbm_scaling_and_oom_prevention():
    rep_32k = analytical_attention_hbm_report(
        seq_len=32768, head_dim=128, num_heads=32, sram_bytes_per_block=128 * 1024, element_bytes=2, causal=True
    )
    # Naive materialises >137 GB of transient S/P matrices (exceeding 80 GiB H100!)
    assert rep_32k.naive_peak_intermediate_bytes > 130e9
    assert rep_32k.hbm_reduction_factor > 3.9
    assert rep_32k.flash_arithmetic_intensity > 3.9 * rep_32k.naive_arithmetic_intensity


def test_flash_attention_invalid_shapes_rejected():
    with pytest.raises(ValueError):
        flash_attention_tiled(np.zeros((16, 8)), np.zeros((16, 16)), np.zeros((16, 8)))
    with pytest.raises(ValueError):
        flash_attention_tiled(np.zeros((16, 8)), np.zeros((16, 8)), np.zeros((16, 8)), block_q=0)


# --- 5. Interconnects & CUDA Graphs ---

def test_pcie_pinned_faster_than_pageable_and_gen5_faster_than_gen4():
    one_gib = float(1024 ** 3)
    g4_page = pcie_transfer_time_us(one_gib, gen=4, pinned=False)
    g4_pin = pcie_transfer_time_us(one_gib, gen=4, pinned=True)
    g5_pin = pcie_transfer_time_us(one_gib, gen=5, pinned=True)
    assert g4_pin.transfer_time_us < g4_page.transfer_time_us
    assert g5_pin.transfer_time_us < g4_pin.transfer_time_us
    assert math.isclose(g4_pin.effective_bw_gbs / g5_pin.effective_bw_gbs, 0.5, rel_tol=1e-2)


def test_ring_allreduce_scaling_and_single_gpu_noop():
    noop = ring_allreduce_time_us(1024 * 1024, num_gpus=1, unidir_link_bw_gbs=450.0)
    assert noop.transfer_time_us == 0.0
    tp8_nvlink = ring_allreduce_time_us(16 * 1024 * 1024, num_gpus=8, unidir_link_bw_gbs=450.0)
    tp8_pcie = ring_allreduce_time_us(16 * 1024 * 1024, num_gpus=8, unidir_link_bw_gbs=52.0, fixed_latency_us=35.0)
    assert tp8_pcie.transfer_time_us > 7.0 * tp8_nvlink.transfer_time_us


def test_cuda_graph_eliminates_small_batch_host_wall():
    res = decode_step_launch_overhead(num_kernels=320, mean_kernel_gpu_us=8.0, eager_host_launch_us=16.0)
    assert res.eager_gpu_utilisation_pct < 55.0
    assert res.graph_gpu_utilisation_pct > 90.0
    assert res.speedup > 1.8


# --- 6. Profiler bottleneck classifier ---

def test_profiler_classifier_all_five_synthetic_cases():
    expected = {
        "aldermoor_eager_decode": "host_launch_bound",
        "aldermoor_pcie_nccl_misconfig": "communication_bound",
        "aldermoor_tuned_tp4_decode": "memory_bandwidth_bound",
        "saffron_h100_prefill_contract": "compute_bound",
        "custom_kernel_bank_conflict": "shared_memory_bank_conflict_bound",
    }
    for key, want in expected.items():
        verdict = classify_profile(SYNTHETIC_CASE_PROFILES[key])
        assert verdict.primary_bottleneck == want
        assert verdict.evidence
        assert verdict.recommended_actions


def test_profiler_classifier_h2d_and_latency_bound_and_validation():
    h2d_snap = ProfileSnapshot("h2d", 15.0, 20.0, 40.0, 80.0, 5.0, 0.0, 28.0, 1.0, 50.0)
    assert classify_profile(h2d_snap).primary_bottleneck == "host_device_transfer_bound"

    lat_snap = ProfileSnapshot("lat", 22.0, 30.0, 18.0, 88.0, 5.0, 5.0, 1.0, 1.0, 40.0)
    v = classify_profile(lat_snap)
    assert v.primary_bottleneck == "latency_or_occupancy_bound"
    assert "low_sm_occupancy" in v.secondary_flags

    with pytest.raises(ValueError):
        classify_profile(ProfileSnapshot("bad", 120.0, 20.0, 40.0, 80.0, 5.0, 0.0, 0.0, 1.0, 10.0))


# --- 7. End-to-end lab CLI & deterministic summary.json verification ---

def test_lab_runner_cli_and_summary_schema():
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote deterministic Chapter 21 lab summary" in proc.stdout
    assert SUMMARY_PATH.exists()
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["chapter"] == 21
    for key in (
        "section_a_accelerators",
        "section_b_gemm_roofline",
        "section_c_execution_hierarchy",
        "section_d_flash_attention",
        "section_e_interconnect_and_graphs",
        "section_f_running_cases",
    ):
        assert key in data
    assert data["section_f_running_cases"]["saffron_h100_vs_h200"]["h100_max_concurrent_contracts"] == 15
    assert data["section_f_running_cases"]["saffron_h100_vs_h200"]["h200_max_concurrent_contracts"] == 38
    for run in data["section_d_flash_attention"]["verified_cpu_runs"]:
        assert run["status"] == "EXECUTED — PASS (Tier T0 CPU)"
        assert run["max_abs_error"] < 1e-12
