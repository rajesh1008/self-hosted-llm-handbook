"""Rigorous pytest suite for Unit 19 (shlh.localbench and labs/ch19/run_ch19.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.localbench import (
    DEC_GB,
    GIB,
    HardwareProfile,
    LocalRunProfile,
    ProvenanceRecord,
    TelemetrySnapshot,
    compute_working_set_gib,
    detect_drift,
    diagnose_telemetry,
    effective_bandwidth_gbs,
    paired_bootstrap_ci,
    required_paired_samples,
    simulate_benchmark_series,
    simulate_thermal_trajectory,
    summarise_series,
    task_normalised_throughput,
)


def _sample_provenance(**overrides: object) -> ProvenanceRecord:
    base = dict(
        host_id="saffron-pune-01",
        host_os="macOS",
        os_version="26.2",
        chip_or_gpu="Apple M5 Max 128 GiB",
        total_memory_gib=128.0,
        usable_gpu_gib=96.0,
        runtime_name="mlx",
        runtime_version="mlx-0.32.5-macos26",
        backend="metal",
        power_source="mains",
        power_mode="high_power",
        model_id="Qwen3.6-35B-A3B",
        quant_format="MLX-4bit-g64",
        quant_group_size=64,
        weights_sha256="a94f3c88d102b7e45f12c98d",
        tokenizer_sha256="71be09fa44c28e1102a7b309",
        template_sha256="3c81d4e90211ab56f09e1234",
        generation_profile_fingerprint="efd01329ce67d24d",
        ctx_window=32768,
        num_parallel=1,
        kv_cache_dtype="fp16",
        warmup_runs=2,
        measured_runs=16,
        offline_enforced=True,
    )
    base.update(overrides)
    return ProvenanceRecord(**base)


def _sample_hw(**overrides: object) -> HardwareProfile:
    base = dict(
        name="Test RTX 4090",
        os_family="Linux",
        unified_memory=False,
        total_memory_gib=64.0,
        usable_gpu_gib=24.0,
        os_and_apps_gib=10.0,
        peak_mem_bw_gbs=1008.0,
        pcie_or_cpu_bw_gbs=24.0,
        prefill_tflops_eff=92.0,
        ssd_read_gbs=6.0,
    )
    base.update(overrides)
    return HardwareProfile(**base)


def _healthy_snapshot(**overrides: object) -> TelemetrySnapshot:
    base = dict(
        host_os="macOS",
        runtime_name="mlx",
        prompt_tokens_client=8192,
        prompt_tokens_engine=8192,
        cached_tokens=7400,
        ctx_window=32768,
        turn_index=3,
        completion_tokens=420,
        max_tokens=1024,
        finish_reason="stop",
        decode_tps_early=210.0,
        decode_tps_late=208.0,
        gpu_offload_pct=100.0,
        memory_pressure_pct=32.0,
        swap_used_gib=0.0,
        compressed_mem_gib=0.5,
        die_temp_c=76.0,
        power_source="mains",
        power_mode="high_power",
        oom_killed=False,
        exit_code=0,
        special_token_leak=False,
        raw_stop_strings_found=(),
        json_valid_rate=0.99,
        repetition_ngram_rate=0.01,
        kld_vs_fp16=0.03,
        sliding_window_size=0,
    )
    base.update(overrides)
    return TelemetrySnapshot(**base)


# ---------------------------------------------------------------------------
# 1. Unit conversions & working-set memory math
# ---------------------------------------------------------------------------
def test_decimal_gb_vs_binary_gib_constants() -> None:
    assert DEC_GB == 1_000_000_000
    assert GIB == 2**30
    assert math.isclose(GIB / DEC_GB, 1.073741824, rel_tol=1e-9)


def test_working_set_gib_exact_arithmetic() -> None:
    # 131,072 B/tok (128 KiB/tok) * 8,192 tokens * 1 slot = 1,073,741,824 B = 1.0 GiB exact
    total_gib, kv_gib = compute_working_set_gib(
        weights_gib=18.30,
        kv_bytes_per_token=131_072,
        ctx_window=8192,
        num_parallel=1,
        runtime_overhead_gib=1.10,
    )
    assert math.isclose(kv_gib, 1.0, rel_tol=1e-9)
    assert math.isclose(total_gib, 20.40, rel_tol=1e-9)

    # Doubling num_parallel doubles KV cache exactly
    total_2, kv_2 = compute_working_set_gib(18.30, 131_072, 8192, 2, 1.10)
    assert math.isclose(kv_2, 2.0, rel_tol=1e-9)
    assert math.isclose(total_2, 21.40, rel_tol=1e-9)


def test_working_set_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_working_set_gib(-1.0, 1024, 4096, 1, 0.5)
    with pytest.raises(ValueError):
        compute_working_set_gib(10.0, 1024, 0, 1, 0.5)
    with pytest.raises(ValueError):
        compute_working_set_gib(10.0, 1024, 4096, 0, 0.5)


# ---------------------------------------------------------------------------
# 2. Effective bandwidth, PCIe spill cliff & unified-memory swap
# ---------------------------------------------------------------------------
def test_discrete_gpu_pcie_spill_harmonic_cliff() -> None:
    hw = _sample_hw(usable_gpu_gib=24.0, peak_mem_bw_gbs=1008.0, pcie_or_cpu_bw_gbs=24.0)
    bw_fit, off_fit, swap_fit, oom_fit = effective_bandwidth_gbs(hw, 23.4, 0.78)
    assert off_fit == 100.0
    assert swap_fit == 0.0
    assert not oom_fit
    assert math.isclose(bw_fit, 1008.0 * 0.78, rel_tol=1e-6)

    # Spill 3.4 GiB (working_set=27.4 GiB -> offload = 24/27.4 = 87.59%)
    bw_spill, off_spill, swap_spill, _ = effective_bandwidth_gbs(hw, 27.4, 0.78)
    f = 24.0 / 27.4
    expected_bw = 1.0 / (f / (1008.0 * 0.78) + (1.0 - f) / 24.0)
    assert math.isclose(bw_spill, expected_bw, rel_tol=1e-6)
    assert off_spill < 90.0
    assert swap_spill == 0.0
    # Harmonic collapse > 4x even with only 12.4% spilled
    assert bw_fit / bw_spill > 4.5


def test_unified_memory_swap_and_power_penalties() -> None:
    hw_mac = _sample_hw(
        os_family="macOS",
        unified_memory=True,
        total_memory_gib=24.0,
        usable_gpu_gib=18.0,
        os_and_apps_gib=10.0,
        peak_mem_bw_gbs=307.0,
        pcie_or_cpu_bw_gbs=48.0,
    )
    bw_clean, off_clean, swap_clean, oom_clean = effective_bandwidth_gbs(hw_mac, 12.0, 0.80)
    assert off_clean == 100.0 and swap_clean == 0.0 and not oom_clean

    bw_batt, _, _, _ = effective_bandwidth_gbs(
        hw_mac, 12.0, 0.80, power_source="battery", power_mode="automatic"
    )
    assert bw_batt < bw_clean * 0.90

    # Working set 21.0 GiB + 10 GiB OS/apps = 31 GiB > 24 GiB -> 7 GiB swap + OOM risk
    bw_swap, off_swap, swap_gib, oom_swap = effective_bandwidth_gbs(hw_mac, 21.0, 0.80)
    assert off_swap < 100.0
    assert math.isclose(swap_gib, 7.0, rel_tol=1e-6)
    assert oom_swap is True
    assert bw_swap < bw_clean * 0.35


# ---------------------------------------------------------------------------
# 3. Thermal RC trajectory & fertility normalisation
# ---------------------------------------------------------------------------
def test_thermal_trajectory_monotonic_and_bounded() -> None:
    hw_thin = _sample_hw(
        ambient_temp_c=25.0,
        steady_temp_c=102.0,
        throttle_onset_c=92.0,
        thermal_tau_s=100.0,
        max_throttle_drop=0.28,
    )
    t0, f0 = simulate_thermal_trajectory(hw_thin, 0.0)
    t100, f100 = simulate_thermal_trajectory(hw_thin, 100.0)
    t600, f600 = simulate_thermal_trajectory(hw_thin, 600.0)
    assert t0 == 25.0 and f0 == 1.0
    assert t0 < t100 < t600 <= 102.0
    assert f600 <= f100 <= f0
    assert f600 >= 1.0 - 0.28 - 1e-9


def test_task_normalised_throughput_fertility_reversal() -> None:
    # Model A has 108 tok/s at k=1.7093 relative to Model B (78.5 tok/s at k=1.0)
    k = 2.94 / 1.72
    norm_a = task_normalised_throughput(108.0, k)
    norm_b = task_normalised_throughput(78.5, 1.0)
    assert norm_a < norm_b
    with pytest.raises(ValueError):
        task_normalised_throughput(100.0, 0.0)
    with pytest.raises(ValueError):
        task_normalised_throughput(-5.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Warm-up vs steady-state simulation invariants
# ---------------------------------------------------------------------------
def test_simulation_warmup_cold_penalty_and_determinism() -> None:
    hw = _sample_hw(unified_memory=True, total_memory_gib=128.0, usable_gpu_gib=96.0, peak_mem_bw_gbs=546.0)
    prof = LocalRunProfile(
        label="test_run",
        runtime_name="mlx",
        model_id="Qwen3.6-35B-A3B",
        quant_format="MLX-4bit-g64",
        active_params_b=3.0,
        weights_gib=19.69,
        kv_bytes_per_token=65_536,
        runtime_overhead_gib=0.85,
        runtime_bw_efficiency=0.86,
        runtime_prefill_efficiency=0.87,
        prompt_tokens=8192,
        output_tokens=512,
        ctx_window=32768,
    )
    r1 = simulate_benchmark_series(hw, prof, warmup_runs=2, measured_runs=10, seed=42)
    r2 = simulate_benchmark_series(hw, prof, warmup_runs=2, measured_runs=10, seed=42)
    assert r1.steady_decode_tps == r2.steady_decode_tps
    assert len(r1.samples) == 12
    assert len(r1.steady_decode_tps) == 10
    # Cold first iteration includes SSD read + shader compile, so it must exceed steady mean total_s
    assert r1.samples[0].cold_load_s > 3.0
    assert r1.samples[1].cold_load_s == 0.0
    assert r1.cold_first_iter_s > r1.mean_task_time_s + 2.5


# ---------------------------------------------------------------------------
# 5. Provenance fingerprinting & hygiene violations
# ---------------------------------------------------------------------------
def test_provenance_fingerprint_and_hygiene() -> None:
    clean = _sample_provenance()
    assert clean.hygiene_violations(require_offline=True) == []
    assert len(clean.fingerprint()) == 16

    # Changing a single field changes the fingerprint
    other = _sample_provenance(quant_group_size=32)
    assert other.fingerprint() != clean.fingerprint()

    dirty = _sample_provenance(
        power_source="battery",
        power_mode="automatic",
        warmup_runs=1,
        measured_runs=3,
        num_parallel=2,
        weights_sha256="latest",
        offline_enforced=False,
    )
    violations = dirty.hygiene_violations(require_offline=True)
    assert len(violations) == 7


# ---------------------------------------------------------------------------
# 6. Paired bootstrap CI & sample sizing
# ---------------------------------------------------------------------------
def test_paired_bootstrap_detects_gain_regression_and_inconclusive() -> None:
    base = [100.0, 102.0, 99.5, 101.2, 98.8, 100.4, 101.0, 99.1, 100.8, 100.2]
    fast = [x * 1.24 for x in base]
    slow = [x * 0.88 for x in base]
    noisy = [x + (1.0 if i % 2 == 0 else -1.0) for i, x in enumerate(base)]

    res_gain = paired_bootstrap_ci(base, fast, min_practical_pct=20.0, seed=7)
    assert res_gain.verdict == "MEETS_THRESHOLD"
    assert res_gain.rel_ci_low_pct >= 20.0
    assert res_gain.p_value_two_sided < 0.01

    res_reg = paired_bootstrap_ci(base, slow, seed=7)
    assert res_reg.verdict == "SIGNIFICANT_REGRESSION"
    assert res_reg.rel_ci_high_pct < 0.0

    res_inc = paired_bootstrap_ci(base, noisy, seed=7)
    assert res_inc.verdict == "INCONCLUSIVE"
    assert res_inc.ci_low <= 0.0 <= res_inc.ci_high


def test_paired_bootstrap_lower_is_better_latency() -> None:
    base_s = [4.2, 4.1, 4.3, 4.0, 4.25, 4.15, 4.22, 4.18]
    faster_s = [x * 0.75 for x in base_s]  # 25% lower latency is a gain
    res = paired_bootstrap_ci(base_s, faster_s, higher_is_better=False, min_practical_pct=20.0, seed=9)
    assert res.verdict == "MEETS_THRESHOLD"
    assert res.rel_change_pct < -20.0


def test_paired_bootstrap_validation_errors() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.0, 0.0], [1.0, 2.0])


def test_summarise_series_and_required_samples() -> None:
    stable = summarise_series([100.0, 101.0, 99.5, 100.2, 100.8])
    assert not stable.noisy_run_flag
    assert stable.cv_pct < 2.0

    noisy = summarise_series([100.0, 120.0, 82.0, 115.0, 78.0])
    assert noisy.noisy_run_flag
    assert noisy.cv_pct > 10.0

    n_clean = required_paired_samples(2.2, 5.0, alpha=0.05, power=0.80)
    n_noisy = required_paired_samples(7.5, 5.0, alpha=0.05, power=0.80)
    assert n_noisy > n_clean
    assert n_noisy == 18


# ---------------------------------------------------------------------------
# 7. Diagnostic decision tree (every canonical local failure mode)
# ---------------------------------------------------------------------------
def test_diagnose_healthy_baseline() -> None:
    findings = diagnose_telemetry(_healthy_snapshot())
    assert len(findings) == 1
    assert findings[0].code == "HEALTHY_BASELINE"
    assert findings[0].severity == "LOW"


def test_diagnose_silent_truncation() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(prompt_tokens_client=6850, prompt_tokens_engine=4096, ctx_window=4096)
    )
    codes = [f.code for f in findings]
    assert "SILENT_CONTEXT_TRUNCATION" in codes
    assert findings[0].severity == "CRITICAL"


def test_diagnose_sliding_window_drop() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(
            prompt_tokens_client=10000,
            prompt_tokens_engine=10000,
            cached_tokens=9000,
            ctx_window=32768,
            sliding_window_size=4096,
        )
    )
    assert any(f.code == "SLIDING_WINDOW_DROP" for f in findings)


def test_diagnose_linux_oom_killer_and_swap() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(
            host_os="Linux",
            oom_killed=True,
            exit_code=137,
            gpu_offload_pct=60.0,
            swap_used_gib=6.5,
            memory_pressure_pct=98.0,
        )
    )
    codes = [f.code for f in findings]
    assert codes[0] == "LINUX_OOM_KILLER"
    assert "CPU_GPU_SPLIT_AND_SWAP" in codes


def test_diagnose_thermal_throttling() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(decode_tps_early=67.0, decode_tps_late=51.5, die_temp_c=99.4)
    )
    assert any(f.code == "THERMAL_THROTTLING" for f in findings)


def test_diagnose_template_stop_leak() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(
            finish_reason="length",
            completion_tokens=1024,
            max_tokens=1024,
            special_token_leak=True,
            raw_stop_strings_found=("<|im_end|>",),
        )
    )
    assert findings[0].code == "TEMPLATE_OR_STOP_MISMATCH"
    assert findings[0].severity == "CRITICAL"


def test_diagnose_quantisation_and_prefix_cache_thrash() -> None:
    findings = diagnose_telemetry(
        _healthy_snapshot(
            turn_index=5,
            cached_tokens=800,
            prompt_tokens_engine=8192,
            json_valid_rate=0.81,
            repetition_ngram_rate=0.22,
            kld_vs_fp16=0.18,
        )
    )
    codes = {f.code for f in findings}
    assert "QUANTISATION_DEGRADATION" in codes
    assert "PREFIX_CACHE_THRASH" in codes


# ---------------------------------------------------------------------------
# 8. Drift detector (Saffron hub drift & Aldermoor strict air-gap gate)
# ---------------------------------------------------------------------------
def test_drift_detector_saffron_and_aldermoor_gates() -> None:
    pinned = _sample_provenance()
    # Different host/chip only -> passes both relaxed and strict air-gap gates
    twin = _sample_provenance(host_id="aldermoor-airgap-01", chip_or_gpu="NVIDIA H100 80 GiB")
    rep_ok = detect_drift(pinned, twin, strict_airgap=True)
    assert rep_ok.gate_pass is True
    assert rep_ok.items == []

    # Silent weights digest + group size change -> fails
    hub_drift = _sample_provenance(weights_sha256="deadbeef0011223344556677", quant_group_size=32)
    rep_bad = detect_drift(pinned, hub_drift, strict_airgap=False)
    assert rep_bad.gate_pass is False
    assert rep_bad.critical_count == 1
    assert rep_bad.high_count == 1

    # OS mismatch alone passes relaxed pilot gate (warned) but fails Aldermoor strict air-gap gate
    os_diff = _sample_provenance(os_version="26.3")
    assert detect_drift(pinned, os_diff, strict_airgap=False).gate_pass is True
    assert detect_drift(pinned, os_diff, strict_airgap=True).gate_pass is False


# ---------------------------------------------------------------------------
# 9. End-to-end lab CLI & summary.json schema verification
# ---------------------------------------------------------------------------
def test_lab_runner_end_to_end_and_summary_schema() -> None:
    code_root = Path(__file__).resolve().parents[1]
    lab_script = code_root / "labs" / "ch19" / "run_ch19.py"
    summary_path = code_root / "runs" / "ch19" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(code_root),
        env={**dict(**__import__("os").environ), "PYTHONPATH": str(code_root)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 19
    for key in (
        "section_a_runtime_comparison",
        "section_b_fertility_normalisation",
        "section_c_memory_pressure_sweep",
        "section_d_thermal_and_warmup",
        "section_e_diagnostics",
        "section_f_drift_gates",
        "section_g_sample_sizing_and_policy_eval",
    ):
        assert key in data

    # Verify key invariants reported in manuscript
    boot = data["section_a_runtime_comparison"]["paired_bootstrap"]["mlx_4bit_g64_vs_ollama_q4km"]
    assert boot["verdict"] == "MEETS_THRESHOLD"
    assert boot["rel_ci_low_pct"] >= 20.0
    assert data["section_f_drift_gates"]["aldermoor_airgap_pass"]["gate_pass"] is True
    assert data["section_f_drift_gates"]["aldermoor_airgap_fail"]["gate_pass"] is False
    assert data["section_f_drift_gates"]["saffron_hub_drift"]["gate_pass"] is False
