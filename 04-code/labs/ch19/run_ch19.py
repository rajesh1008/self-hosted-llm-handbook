"""Unit 19 (Chapter 5.5-5.6) Tier T0 CPU Lab Runner.

Executes the local model comparison harness, paired bootstrap statistics,
memory-pressure/thermal sweeps, symptom-to-root-cause diagnostics, and
Aldermoor/Saffron provenance drift gates deterministically on CPU.

Usage:
    cd /Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook/workspace/04-code
    PYTHONPATH=. python labs/ch19/run_ch19.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.localbench import (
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
    summarise_series,
    task_normalised_throughput,
)


def build_hardware_catalog() -> Dict[str, HardwareProfile]:
    """Synthetic Tier T0 planning hardware profiles (matching book case ledger)."""
    return {
        "m5_max_128": HardwareProfile(
            name="MacBook Pro M5 Max 128 GiB (Saffron Pilot)",
            os_family="macOS",
            unified_memory=True,
            total_memory_gib=128.0,
            usable_gpu_gib=96.0,
            os_and_apps_gib=12.0,
            peak_mem_bw_gbs=546.0,
            pcie_or_cpu_bw_gbs=65.0,
            prefill_tflops_eff=44.0,
            ssd_read_gbs=5.0,
            ambient_temp_c=24.0,
            steady_temp_c=86.0,
            throttle_onset_c=92.0,
            thermal_tau_s=240.0,
            max_throttle_drop=0.14,
        ),
        "m5_pro_48": HardwareProfile(
            name="MacBook Pro M5 Pro 48 GiB (Saffron Standard)",
            os_family="macOS",
            unified_memory=True,
            total_memory_gib=48.0,
            usable_gpu_gib=36.0,
            os_and_apps_gib=12.0,
            peak_mem_bw_gbs=307.0,
            pcie_or_cpu_bw_gbs=52.0,
            prefill_tflops_eff=21.8,
            ssd_read_gbs=5.0,
            ambient_temp_c=24.0,
            steady_temp_c=91.0,
            throttle_onset_c=92.0,
            thermal_tau_s=170.0,
            max_throttle_drop=0.20,
        ),
        "m5_pro_24": HardwareProfile(
            name="MacBook Pro M5 Pro 24 GiB (Nilgiri 14-inch)",
            os_family="macOS",
            unified_memory=True,
            total_memory_gib=24.0,
            usable_gpu_gib=18.0,
            os_and_apps_gib=10.0,
            peak_mem_bw_gbs=307.0,
            pcie_or_cpu_bw_gbs=48.0,
            prefill_tflops_eff=20.5,
            ssd_read_gbs=4.5,
            ambient_temp_c=25.0,
            steady_temp_c=101.0,
            throttle_onset_c=92.0,
            thermal_tau_s=115.0,
            max_throttle_drop=0.28,
        ),
        "linux_rtx4090_24": HardwareProfile(
            name="Linux/WSL2 Workstation RTX 4090 24 GiB + 64 GiB RAM",
            os_family="Linux",
            unified_memory=False,
            total_memory_gib=64.0,
            usable_gpu_gib=24.0,
            os_and_apps_gib=10.0,
            peak_mem_bw_gbs=1008.0,
            pcie_or_cpu_bw_gbs=24.0,
            prefill_tflops_eff=92.0,
            ssd_read_gbs=6.2,
            ambient_temp_c=24.0,
            steady_temp_c=79.0,
            throttle_onset_c=84.0,
            thermal_tau_s=210.0,
            max_throttle_drop=0.18,
        ),
    }


def run_lab() -> Dict[str, Any]:
    hw_map = build_hardware_catalog()
    m5_max = hw_map["m5_max_128"]
    m5_pro_48 = hw_map["m5_pro_48"]
    m5_pro_24 = hw_map["m5_pro_24"]
    rtx4090 = hw_map["linux_rtx4090_24"]

    # ------------------------------------------------------------------
    # Section A: Cross-runtime comparison on Saffron's M5 Max 128 GiB
    # Model: Qwen3.6-35B-A3B (3.0B active params, 32k ctx, 8,192 prompt, 512 out)
    # ------------------------------------------------------------------
    kv_bpt_qwen_moe = 65_536  # 64 KiB/token FP16 KV planning figure
    runtime_profiles = [
        LocalRunProfile(
            label="ollama_q4km",
            runtime_name="ollama",
            model_id="Qwen3.6-35B-A3B",
            quant_format="Q4_K_M",
            active_params_b=3.0,
            weights_gib=19.77,
            kv_bytes_per_token=kv_bpt_qwen_moe,
            runtime_overhead_gib=1.20,
            runtime_bw_efficiency=0.72,
            runtime_prefill_efficiency=0.78,
            prompt_tokens=8192,
            output_tokens=512,
            ctx_window=32768,
            shader_compile_s=0.75,
        ),
        LocalRunProfile(
            label="llamacpp_q4km",
            runtime_name="llama.cpp",
            model_id="Qwen3.6-35B-A3B",
            quant_format="Q4_K_M",
            active_params_b=3.0,
            weights_gib=19.77,
            kv_bytes_per_token=kv_bpt_qwen_moe,
            runtime_overhead_gib=0.95,
            runtime_bw_efficiency=0.77,
            runtime_prefill_efficiency=0.84,
            prompt_tokens=8192,
            output_tokens=512,
            ctx_window=32768,
            shader_compile_s=0.55,
        ),
        LocalRunProfile(
            label="lmstudio_q4km",
            runtime_name="lmstudio",
            model_id="Qwen3.6-35B-A3B",
            quant_format="Q4_K_M",
            active_params_b=3.0,
            weights_gib=19.77,
            kv_bytes_per_token=kv_bpt_qwen_moe,
            runtime_overhead_gib=1.65,
            runtime_bw_efficiency=0.71,
            runtime_prefill_efficiency=0.76,
            prompt_tokens=8192,
            output_tokens=512,
            ctx_window=32768,
            shader_compile_s=0.90,
        ),
        LocalRunProfile(
            label="mlx_4bit_g64",
            runtime_name="mlx",
            model_id="Qwen3.6-35B-A3B",
            quant_format="MLX-4bit-g64",
            active_params_b=3.0,
            weights_gib=19.69,
            kv_bytes_per_token=kv_bpt_qwen_moe,
            runtime_overhead_gib=0.85,
            runtime_bw_efficiency=0.86,
            runtime_prefill_efficiency=0.87,
            prompt_tokens=8192,
            output_tokens=512,
            ctx_window=32768,
            shader_compile_s=0.60,
        ),
        LocalRunProfile(
            label="mlx_4bit_g32",
            runtime_name="mlx",
            model_id="Qwen3.6-35B-A3B",
            quant_format="MLX-4bit-g32",
            active_params_b=3.0,
            weights_gib=21.88,
            kv_bytes_per_token=kv_bpt_qwen_moe,
            runtime_overhead_gib=0.85,
            runtime_bw_efficiency=0.85,
            runtime_prefill_efficiency=0.86,
            prompt_tokens=8192,
            output_tokens=512,
            ctx_window=32768,
            shader_compile_s=0.62,
        ),
    ]

    runtime_results: Dict[str, Any] = {}
    raw_summaries = {}
    for idx, prof in enumerate(runtime_profiles):
        res = simulate_benchmark_series(
            m5_max,
            prof,
            warmup_runs=2,
            measured_runs=16,
            inter_run_gap_s=2.0,
            jitter_cv=0.016,
            seed=20261203 + idx * 17,
        )
        raw_summaries[prof.label] = res
        stats = summarise_series(res.steady_decode_tps)
        runtime_results[prof.label] = {
            "runtime_name": res.runtime_name,
            "quant_format": res.quant_format,
            "working_set_gib": res.working_set_gib,
            "kv_cache_gib": res.kv_cache_gib,
            "gpu_offload_pct": res.gpu_offload_pct,
            "cold_first_iter_s": res.cold_first_iter_s,
            "mean_decode_tps": res.mean_decode_tps,
            "median_decode_tps": stats.median,
            "cv_pct": stats.cv_pct,
            "mean_prefill_tps": res.mean_prefill_tps,
            "mean_ttft_s": res.mean_ttft_s,
            "mean_task_time_s": res.mean_task_time_s,
            "end_die_temp_c": res.end_die_temp_c,
            "thermal_droop_pct": res.thermal_droop_pct,
            "steady_decode_tps": res.steady_decode_tps,
        }

    # Paired bootstrap comparisons (Meera's Ch13 gate: >= 20% decode gain)
    cmp_mlx64_vs_ollama = paired_bootstrap_ci(
        raw_summaries["ollama_q4km"].steady_decode_tps,
        raw_summaries["mlx_4bit_g64"].steady_decode_tps,
        n_resamples=2000,
        alpha=0.05,
        higher_is_better=True,
        min_practical_pct=20.0,
        seed=20261203,
    )
    cmp_llamacpp_vs_ollama = paired_bootstrap_ci(
        raw_summaries["ollama_q4km"].steady_decode_tps,
        raw_summaries["llamacpp_q4km"].steady_decode_tps,
        n_resamples=2000,
        alpha=0.05,
        higher_is_better=True,
        min_practical_pct=5.0,
        seed=20261204,
    )
    cmp_mlx32_vs_mlx64 = paired_bootstrap_ci(
        raw_summaries["mlx_4bit_g64"].steady_decode_tps,
        raw_summaries["mlx_4bit_g32"].steady_decode_tps,
        n_resamples=2000,
        alpha=0.05,
        higher_is_better=True,
        min_practical_pct=0.0,
        seed=20261205,
    )

    # ------------------------------------------------------------------
    # Section B: Tokeniser fertility ratio k & task-normalised throughput
    # ------------------------------------------------------------------
    # Scenario 1: Saffron 70% EN / 20% HI / 10% MR tax notices (Ch 7 ledger)
    # gpt-oss: 1.536 tok/word, Gemma: 1.470 tok/word => k = 1.536 / 1.470 = 1.0449
    # Scenario 2: Pure Hindi/Marathi notice where English-centric BPE has k=1.68 vs multilingual k=1.18
    fertility_cases = [
        {
            "case": "saffron_mixed_tax_notice",
            "model_a": "gpt-oss-20b",
            "raw_tps_a": 92.4,
            "fertility_a_tok_per_word": 1.536,
            "model_b": "Gemma-4-26B-A4B",
            "raw_tps_b": 89.2,
            "fertility_b_tok_per_word": 1.470,
            "k_ratio_a_over_b": round(1.536 / 1.470, 4),
            "normalised_tps_a": round(task_normalised_throughput(92.4, 1.536 / 1.470), 2),
            "normalised_tps_b": round(task_normalised_throughput(89.2, 1.0), 2),
            "words_to_generate": 200,
            "decode_time_a_s": round((200 * 1.536) / 92.4, 3),
            "decode_time_b_s": round((200 * 1.470) / 89.2, 3),
        },
        {
            "case": "hindi_marathi_heavy_notice",
            "model_a": "english_centric_8b",
            "raw_tps_a": 108.0,
            "fertility_a_tok_per_word": 2.94,
            "model_b": "multilingual_12b",
            "raw_tps_b": 78.5,
            "fertility_b_tok_per_word": 1.72,
            "k_ratio_a_over_b": round(2.94 / 1.72, 4),
            "normalised_tps_a": round(task_normalised_throughput(108.0, 2.94 / 1.72), 2),
            "normalised_tps_b": round(task_normalised_throughput(78.5, 1.0), 2),
            "words_to_generate": 200,
            "decode_time_a_s": round((200 * 2.94) / 108.0, 3),
            "decode_time_b_s": round((200 * 1.72) / 78.5, 3),
        },
    ]

    # ------------------------------------------------------------------
    # Section C: Memory pressure, swap/compressed memory & PCIe spill sweep
    # ------------------------------------------------------------------
    memory_sweep: List[Dict[str, Any]] = []
    # Sweep working set on M5 Pro 24 GiB, M5 Pro 48 GiB, and Linux RTX 4090 24 GiB
    # Using a dense 31B Q4_K_M model (~18.3 GiB weights, 131,072 B/tok KV) across contexts
    for hw_key, hw in [("m5_pro_24", m5_pro_24), ("m5_pro_48", m5_pro_48), ("linux_rtx4090_24", rtx4090)]:
        for ctx in [2048, 4096, 8192, 16384, 32768, 65536]:
            ws_gib, kv_gib = compute_working_set_gib(
                weights_gib=18.30,
                kv_bytes_per_token=131_072,
                ctx_window=ctx,
                num_parallel=1,
                runtime_overhead_gib=1.10,
            )
            eff_bw, offload_pct, swap_gib, oom_risk = effective_bandwidth_gbs(
                hw, ws_gib, runtime_bw_efficiency=0.78
            )
            est_decode_tps = eff_bw / (18.30 * 1.073741824 + kv_gib * 0.5 * 1.073741824)
            memory_sweep.append(
                {
                    "hardware": hw_key,
                    "ctx_window": ctx,
                    "working_set_gib": round(ws_gib, 3),
                    "kv_cache_gib": round(kv_gib, 3),
                    "usable_gpu_gib": hw.usable_gpu_gib,
                    "gpu_offload_pct": offload_pct,
                    "swap_gib": swap_gib,
                    "oom_risk": oom_risk,
                    "effective_bw_gbs": round(eff_bw, 2),
                    "est_decode_tps": round(est_decode_tps, 2),
                }
            )

    # Rohan Desai's Ch 11 incident vs fixed persona on M5 Pro 48 GiB
    rohan_bad_ws, rohan_bad_kv = compute_working_set_gib(18.30, 40_960, 262_144, 2, 1.12)
    rohan_bad_bw, rohan_bad_off, rohan_bad_swap, rohan_bad_oom = effective_bandwidth_gbs(
        m5_pro_48, rohan_bad_ws, 0.75
    )
    rohan_fix_ws, rohan_fix_kv = compute_working_set_gib(18.30, 40_960, 8_192, 1, 1.12)
    rohan_fix_bw, rohan_fix_off, rohan_fix_swap, rohan_fix_oom = effective_bandwidth_gbs(
        m5_pro_48, rohan_fix_ws, 0.75
    )

    # ------------------------------------------------------------------
    # Section D: Warm-up vs steady-state & thermal throttling trajectories
    # ------------------------------------------------------------------
    nilgiri_batch_prof = LocalRunProfile(
        label="nilgiri_m5pro24_sustained",
        runtime_name="ollama",
        model_id="Qwen3-8B-Diff",
        quant_format="Q4_K_M",
        active_params_b=8.0,
        weights_gib=4.92,
        kv_bytes_per_token=131_072,
        runtime_overhead_gib=0.75,
        runtime_bw_efficiency=0.76,
        runtime_prefill_efficiency=0.78,
        prompt_tokens=6144,
        output_tokens=640,
        ctx_window=16384,
        shader_compile_s=0.55,
    )
    nilgiri_thermal = simulate_benchmark_series(
        m5_pro_24,
        nilgiri_batch_prof,
        warmup_runs=2,
        measured_runs=18,
        inter_run_gap_s=4.0,
        jitter_cv=0.012,
        seed=20261209,
        sustained_load_factor=1.0,
    )

    kavya_battery_prof = LocalRunProfile(
        label="saffron_m5max_battery_auto",
        runtime_name="mlx",
        model_id="Qwen3.6-35B-A3B",
        quant_format="MLX-4bit-g32",
        active_params_b=3.0,
        weights_gib=21.88,
        kv_bytes_per_token=kv_bpt_qwen_moe,
        runtime_overhead_gib=0.85,
        runtime_bw_efficiency=0.85,
        runtime_prefill_efficiency=0.86,
        prompt_tokens=8192,
        output_tokens=512,
        ctx_window=32768,
        power_source="battery",
        power_mode="automatic",
        shader_compile_s=0.62,
    )
    kavya_battery = simulate_benchmark_series(
        m5_max,
        kavya_battery_prof,
        warmup_runs=2,
        measured_runs=18,
        inter_run_gap_s=2.0,
        jitter_cv=0.022,
        seed=20261211,
    )
    saffron_mains_traj = simulate_benchmark_series(
        m5_max,
        runtime_profiles[3],  # mlx_4bit_g64 on mains + high_power
        warmup_runs=2,
        measured_runs=18,
        inter_run_gap_s=2.0,
        jitter_cv=0.012,
        seed=20261212,
    )

    # ------------------------------------------------------------------
    # Section E: Diagnostic decision tree across canonical failure cases
    # ------------------------------------------------------------------
    incidents = {
        "saffron_kavya_battery_and_swap": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="mlx",
            prompt_tokens_client=8192,
            prompt_tokens_engine=8192,
            cached_tokens=7200,
            ctx_window=32768,
            turn_index=4,
            completion_tokens=410,
            max_tokens=1024,
            finish_reason="stop",
            decode_tps_early=74.2,
            decode_tps_late=69.5,
            gpu_offload_pct=89.0,
            memory_pressure_pct=81.0,
            swap_used_gib=2.40,
            compressed_mem_gib=9.60,
            die_temp_c=82.5,
            power_source="battery",
            power_mode="automatic",
        ),
        "saffron_rohan_template_leak": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="lmstudio",
            prompt_tokens_client=4120,
            prompt_tokens_engine=4120,
            cached_tokens=3600,
            ctx_window=32768,
            turn_index=3,
            completion_tokens=1024,
            max_tokens=1024,
            finish_reason="length",
            decode_tps_early=84.0,
            decode_tps_late=83.1,
            gpu_offload_pct=100.0,
            memory_pressure_pct=42.0,
            swap_used_gib=0.0,
            compressed_mem_gib=1.1,
            die_temp_c=74.0,
            special_token_leak=True,
            raw_stop_strings_found=("<|im_end|>", "<|im_start|>user"),
        ),
        "nilgiri_silent_truncation": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="ollama",
            prompt_tokens_client=6850,
            prompt_tokens_engine=4096,
            cached_tokens=1200,
            ctx_window=4096,
            turn_index=2,
            completion_tokens=210,
            max_tokens=512,
            finish_reason="stop",
            decode_tps_early=64.0,
            decode_tps_late=62.5,
            gpu_offload_pct=100.0,
            memory_pressure_pct=58.0,
            swap_used_gib=0.0,
            compressed_mem_gib=2.1,
            die_temp_c=79.0,
        ),
        "nilgiri_thermal_throttle": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="ollama",
            prompt_tokens_client=6144,
            prompt_tokens_engine=6144,
            cached_tokens=5200,
            ctx_window=16384,
            turn_index=5,
            completion_tokens=620,
            max_tokens=1024,
            finish_reason="stop",
            decode_tps_early=nilgiri_thermal.samples[2].decode_tps,
            decode_tps_late=nilgiri_thermal.samples[-1].decode_tps,
            gpu_offload_pct=100.0,
            memory_pressure_pct=62.0,
            swap_used_gib=0.0,
            compressed_mem_gib=2.8,
            die_temp_c=nilgiri_thermal.end_die_temp_c,
        ),
        "linux_wsl2_oom_kill": TelemetrySnapshot(
            host_os="Windows-WSL2",
            runtime_name="llama.cpp",
            prompt_tokens_client=12000,
            prompt_tokens_engine=0,
            cached_tokens=0,
            ctx_window=32768,
            turn_index=1,
            completion_tokens=0,
            max_tokens=1024,
            finish_reason="error",
            decode_tps_early=0.0,
            decode_tps_late=0.0,
            gpu_offload_pct=62.0,
            memory_pressure_pct=99.0,
            swap_used_gib=8.2,
            compressed_mem_gib=0.0,
            die_temp_c=71.0,
            oom_killed=True,
            exit_code=137,
        ),
        "quantisation_json_collapse": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="llama.cpp",
            prompt_tokens_client=3400,
            prompt_tokens_engine=3400,
            cached_tokens=2900,
            ctx_window=16384,
            turn_index=2,
            completion_tokens=384,
            max_tokens=384,
            finish_reason="stop",
            decode_tps_early=96.0,
            decode_tps_late=95.2,
            gpu_offload_pct=100.0,
            memory_pressure_pct=38.0,
            swap_used_gib=0.0,
            compressed_mem_gib=0.9,
            die_temp_c=70.0,
            json_valid_rate=0.825,
            repetition_ngram_rate=0.23,
            kld_vs_fp16=0.19,
        ),
        "healthy_m5_max_baseline": TelemetrySnapshot(
            host_os="macOS",
            runtime_name="mlx",
            prompt_tokens_client=8192,
            prompt_tokens_engine=8192,
            cached_tokens=7450,
            ctx_window=32768,
            turn_index=4,
            completion_tokens=480,
            max_tokens=1024,
            finish_reason="stop",
            decode_tps_early=130.5,
            decode_tps_late=129.8,
            gpu_offload_pct=100.0,
            memory_pressure_pct=31.0,
            swap_used_gib=0.0,
            compressed_mem_gib=0.8,
            die_temp_c=78.4,
            json_valid_rate=0.992,
            repetition_ngram_rate=0.015,
            kld_vs_fp16=0.028,
        ),
    }
    diagnostics_output = {
        name: [asdict(f) for f in diagnose_telemetry(snap)]
        for name, snap in incidents.items()
    }

    # ------------------------------------------------------------------
    # Section F: Drift detector (Saffron hub drift & Aldermoor air-gap gate)
    # ------------------------------------------------------------------
    meera_pinned = ProvenanceRecord(
        host_id="saffron-pune-meera-m5max",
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
    kavya_drifted = ProvenanceRecord(
        host_id="saffron-blr-kavya-m5max",
        host_os="macOS",
        os_version="15.7",
        chip_or_gpu="Apple M5 Max 128 GiB",
        total_memory_gib=128.0,
        usable_gpu_gib=96.0,
        runtime_name="mlx",
        runtime_version="mlx-0.32.5-macos15",
        backend="metal",
        power_source="battery",
        power_mode="automatic",
        model_id="Qwen3.6-35B-A3B",
        quant_format="MLX-4bit-g32",
        quant_group_size=32,
        weights_sha256="f1209ab4c881e77309d4a601",
        tokenizer_sha256="71be09fa44c28e1102a7b309",
        template_sha256="3c81d4e90211ab56f09e1234",
        generation_profile_fingerprint="efd01329ce67d24d",
        ctx_window=32768,
        num_parallel=1,
        kv_cache_dtype="fp16",
        warmup_runs=1,
        measured_runs=16,
        offline_enforced=True,
    )
    saffron_drift = detect_drift(meera_pinned, kavya_drifted, strict_airgap=False)

    aldermoor_outside = ProvenanceRecord(
        host_id="aldermoor-build-twin-01",
        host_os="Linux",
        os_version="Debian-12.9",
        chip_or_gpu="NVIDIA RTX 6000 Ada 48 GiB",
        total_memory_gib=128.0,
        usable_gpu_gib=48.0,
        runtime_name="llama.cpp",
        runtime_version="b4912-pinned",
        backend="cuda",
        power_source="mains",
        power_mode="high_power",
        model_id="Gemma-4-31B-OSI",
        quant_format="Q4_K_M",
        quant_group_size=32,
        weights_sha256="90d2e11744fa8c30b5129e04",
        tokenizer_sha256="44109cb2f881a73e0912d445",
        template_sha256="88e10a73c992b104f662a019",
        generation_profile_fingerprint="26faf84c2606dd24",
        ctx_window=16384,
        num_parallel=1,
        kv_cache_dtype="fp16",
        warmup_runs=3,
        measured_runs=20,
        offline_enforced=True,
    )
    aldermoor_inside_pass = ProvenanceRecord(
        host_id="aldermoor-airgap-eval-01",
        host_os="Linux",
        os_version="Debian-12.9",
        chip_or_gpu="NVIDIA H100 80 GiB",
        total_memory_gib=256.0,
        usable_gpu_gib=80.0,
        runtime_name="llama.cpp",
        runtime_version="b4912-pinned",
        backend="cuda",
        power_source="mains",
        power_mode="high_power",
        model_id="Gemma-4-31B-OSI",
        quant_format="Q4_K_M",
        quant_group_size=32,
        weights_sha256="90d2e11744fa8c30b5129e04",
        tokenizer_sha256="44109cb2f881a73e0912d445",
        template_sha256="88e10a73c992b104f662a019",
        generation_profile_fingerprint="26faf84c2606dd24",
        ctx_window=16384,
        num_parallel=1,
        kv_cache_dtype="fp16",
        warmup_runs=3,
        measured_runs=20,
        offline_enforced=True,
    )
    aldermoor_inside_fail = ProvenanceRecord(
        host_id="aldermoor-airgap-eval-01",
        host_os="Linux",
        os_version="Debian-12.9",
        chip_or_gpu="NVIDIA H100 80 GiB",
        total_memory_gib=256.0,
        usable_gpu_gib=80.0,
        runtime_name="llama.cpp",
        runtime_version="b4912-pinned",
        backend="cuda",
        power_source="mains",
        power_mode="high_power",
        model_id="Gemma-4-31B-OSI",
        quant_format="Q4_K_M",
        quant_group_size=32,
        weights_sha256="90d2e11744fa8c30b5129e04",
        tokenizer_sha256="44109cb2f881a73e0912d445",
        template_sha256="77f99c11d002a881c443b990",  # silent template edit!
        generation_profile_fingerprint="26faf84c2606dd24",
        ctx_window=16384,
        num_parallel=1,
        kv_cache_dtype="fp16",
        warmup_runs=3,
        measured_runs=20,
        offline_enforced=False,
    )
    aldermoor_pass_report = detect_drift(aldermoor_outside, aldermoor_inside_pass, strict_airgap=True)
    aldermoor_fail_report = detect_drift(aldermoor_outside, aldermoor_inside_fail, strict_airgap=True)

    # ------------------------------------------------------------------
    # Section G: Sample sizing & Saffron Policy-Eval Quantisation Check
    # ------------------------------------------------------------------
    sample_sizing = [
        {
            "scenario": "clean_laptop_5pct_shift",
            "std_diff_tps": 2.2,
            "min_detectable_diff_tps": 5.0,
            "required_pairs_80pct_power": required_paired_samples(2.2, 5.0, alpha=0.05, power=0.80),
        },
        {
            "scenario": "noisy_laptop_5pct_shift",
            "std_diff_tps": 7.5,
            "min_detectable_diff_tps": 5.0,
            "required_pairs_80pct_power": required_paired_samples(7.5, 5.0, alpha=0.05, power=0.80),
        },
        {
            "scenario": "meera_20pct_gate_18tps",
            "std_diff_tps": 4.0,
            "min_detectable_diff_tps": 18.0,
            "required_pairs_80pct_power": required_paired_samples(4.0, 18.0, alpha=0.05, power=0.80),
        },
    ]

    # Synthetic 40-question evaluation of saffron/policy:v1 (closing Ch 15 open item)
    # 1.0 = exact clause citation + valid JSON; 0.0 = wrong/missing clause or invalid JSON
    fp16_scores = [1.0] * 38 + [0.0, 0.0]  # 38/40 = 95.0%
    q4km_scores = [1.0] * 37 + [0.0, 0.0, 0.0]  # 37/40 = 92.5%
    iq4xs_bad_scores = [1.0] * 31 + [0.0] * 9  # 31/40 = 77.5% (README-calibrated collapse)

    policy_q4km_vs_fp16 = paired_bootstrap_ci(
        fp16_scores, q4km_scores, n_resamples=2000, alpha=0.05, higher_is_better=True, seed=20261215
    )
    policy_iq4xs_vs_fp16 = paired_bootstrap_ci(
        fp16_scores, iq4xs_bad_scores, n_resamples=2000, alpha=0.05, higher_is_better=True, seed=20261216
    )

    summary: Dict[str, Any] = {
        "unit": 19,
        "title": "Comparing models locally and fixing what breaks",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All hardware speeds, thermal trajectories and organisational figures are "
            "Tier T0 SIMULATED / synthetic case assumptions; all Python statistical, "
            "diagnostic and drift-gate algorithms executed deterministically on CPU."
        ),
        "section_a_runtime_comparison": {
            "hardware": m5_max.name,
            "model": "Qwen3.6-35B-A3B",
            "prompt_tokens": 8192,
            "output_tokens": 512,
            "ctx_window": 32768,
            "runs": runtime_results,
            "paired_bootstrap": {
                "mlx_4bit_g64_vs_ollama_q4km": asdict(cmp_mlx64_vs_ollama),
                "llamacpp_q4km_vs_ollama_q4km": asdict(cmp_llamacpp_vs_ollama),
                "mlx_4bit_g32_vs_mlx_4bit_g64": asdict(cmp_mlx32_vs_mlx64),
            },
        },
        "section_b_fertility_normalisation": fertility_cases,
        "section_c_memory_pressure_sweep": {
            "sweep": memory_sweep,
            "rohan_m5pro48_incident": {
                "bad_num_ctx": 262144,
                "bad_num_parallel": 2,
                "bad_working_set_gib": round(rohan_bad_ws, 3),
                "bad_kv_gib": round(rohan_bad_kv, 3),
                "bad_gpu_offload_pct": rohan_bad_off,
                "bad_swap_gib": rohan_bad_swap,
                "bad_effective_bw_gbs": round(rohan_bad_bw, 2),
                "bad_oom_risk": rohan_bad_oom,
                "fix_num_ctx": 8192,
                "fix_num_parallel": 1,
                "fix_working_set_gib": round(rohan_fix_ws, 3),
                "fix_kv_gib": round(rohan_fix_kv, 3),
                "fix_gpu_offload_pct": rohan_fix_off,
                "fix_swap_gib": rohan_fix_swap,
                "fix_effective_bw_gbs": round(rohan_fix_bw, 2),
                "fix_oom_risk": rohan_fix_oom,
            },
        },
        "section_d_thermal_and_warmup": {
            "saffron_m5max_mains": {
                "cold_first_iter_s": saffron_mains_traj.cold_first_iter_s,
                "mean_decode_tps": saffron_mains_traj.mean_decode_tps,
                "end_die_temp_c": saffron_mains_traj.end_die_temp_c,
                "thermal_droop_pct": saffron_mains_traj.thermal_droop_pct,
                "samples": [asdict(s) for s in saffron_mains_traj.samples],
            },
            "saffron_m5max_battery": {
                "cold_first_iter_s": kavya_battery.cold_first_iter_s,
                "mean_decode_tps": kavya_battery.mean_decode_tps,
                "end_die_temp_c": kavya_battery.end_die_temp_c,
                "thermal_droop_pct": kavya_battery.thermal_droop_pct,
                "samples": [asdict(s) for s in kavya_battery.samples],
            },
            "nilgiri_m5pro24_sustained": {
                "cold_first_iter_s": nilgiri_thermal.cold_first_iter_s,
                "mean_decode_tps": nilgiri_thermal.mean_decode_tps,
                "end_die_temp_c": nilgiri_thermal.end_die_temp_c,
                "thermal_droop_pct": nilgiri_thermal.thermal_droop_pct,
                "samples": [asdict(s) for s in nilgiri_thermal.samples],
            },
        },
        "section_e_diagnostics": diagnostics_output,
        "section_f_drift_gates": {
            "meera_hygiene_violations": meera_pinned.hygiene_violations(require_offline=True),
            "kavya_hygiene_violations": kavya_drifted.hygiene_violations(require_offline=True),
            "saffron_hub_drift": asdict(saffron_drift),
            "aldermoor_airgap_pass": asdict(aldermoor_pass_report),
            "aldermoor_airgap_fail": asdict(aldermoor_fail_report),
        },
        "section_g_sample_sizing_and_policy_eval": {
            "sample_sizing": sample_sizing,
            "saffron_policy_v1_40q_eval": {
                "fp16_pass_rate": 0.95,
                "q4km_pass_rate": 0.925,
                "iq4xs_readme_pass_rate": 0.775,
                "q4km_vs_fp16": asdict(policy_q4km_vs_fp16),
                "iq4xs_vs_fp16": asdict(policy_iq4xs_vs_fp16),
            },
        },
    }
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]  # 04-code
    out_dir = root / "runs" / "ch19"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "summary.json"

    summary = run_lab()
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Concise console summary
    sec_a = summary["section_a_runtime_comparison"]
    print(f"[Unit 19 Lab] {summary['execution_tier']}")
    print(f"Output written to: {out_file}")
    for k, v in sec_a["runs"].items():
        print(
            f"  {k:16s}: decode={v['mean_decode_tps']:6.2f} tok/s "
            f"(CV {v['cv_pct']:4.2f}%), prefill={v['mean_prefill_tps']:7.1f} tok/s, "
            f"cold_iter1={v['cold_first_iter_s']:5.2f} s, ws={v['working_set_gib']:5.2f} GiB"
        )
    b = sec_a["paired_bootstrap"]["mlx_4bit_g64_vs_ollama_q4km"]
    print(
        f"  Bootstrap MLX-g64 vs Ollama-Q4_K_M: {b['rel_change_pct']:+.2f}% "
        f"(95% CI [{b['rel_ci_low_pct']:+.2f}%, {b['rel_ci_high_pct']:+.2f}%], "
        f"p={b['p_value_two_sided']:.4f}, verdict={b['verdict']})"
    )
    n_th = summary["section_d_thermal_and_warmup"]["nilgiri_m5pro24_sustained"]
    print(
        f"  Nilgiri M5 Pro 24 GiB sustained thermal: end={n_th['end_die_temp_c']:.1f} C, "
        f"droop={n_th['thermal_droop_pct']:.2f}%"
    )
    print(
        f"  Aldermoor gate: pass_case={summary['section_f_drift_gates']['aldermoor_airgap_pass']['gate_pass']}, "
        f"fail_case={summary['section_f_drift_gates']['aldermoor_airgap_fail']['gate_pass']}"
    )


if __name__ == "__main__":
    main()
