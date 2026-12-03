#!/usr/bin/env python3
"""Lab 41.1 — Single-Node LLM Benchmarking Reference Runner (Tier T0 CPU).

Executes all six sections of Unit 41 deterministically on CPU with zero GPU or
network dependencies, writing machine-readable output to runs/ch41/summary.json.

Evidence labelling:
- Sections A, B (sweep), C, D, E: SIMULATED (Tier T0) analytical discrete-event models
- Section B (binomial CI ranks), Section F (provenance SHA-256 & gate logic): EXECUTED — PASS (Tier T0 CPU)
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure workspace/04-code is importable regardless of cwd
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.nodebench import (
    BenchmarkReport,
    EnergySummary,
    GoodputSummary,
    HardwareSpec,
    PauseEvent,
    SLOSpec,
    SoftwareStackSpec,
    WorkloadDistribution,
    WorkloadSpec,
    binomial_quantile_ci_ranks,
    bootstrap_percentile_ci,
    build_guidellm_sweep_spec,
    build_vllm_bench_command,
    correct_coordinated_omission,
    detect_warmup_steady_state,
    evaluate_goodput_sweep,
    nilgiri_deskside_profile,
    saffron_h100_profile,
    saffron_interactive_workload,
    simulate_closed_loop,
    simulate_open_loop,
    synthetic_100_100_workload,
    validate_report_for_gate,
    verify_reproducibility,
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_section_a_coordinated_omission(slo: SLOSpec) -> Dict[str, Any]:
    """Section A: Quantify coordinated omission with stalls and the C=128 saturation trap."""
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload(prefix_cache_hit_ratio=0.45)

    # Part A1: Matched throughput (~22 req/s) WITH two 1.2 s stalls (GC/KV-preemption)
    pauses = [PauseEvent(start_s=12.0, duration_s=1.2), PauseEvent(start_s=28.0, duration_s=1.2)]
    open_stall = simulate_open_loop(prof, wl, arrival_rate_rps=22.0, n_requests=1000, seed=41101, slo=slo, pauses=pauses)
    closed_stall = simulate_closed_loop(prof, wl, concurrency=52, n_requests=1000, seed=41101, slo=slo, pauses=pauses)

    m_open = open_stall.summary_metrics(slo, exclude_first=100, exclude_last=60)
    m_closed = closed_stall.summary_metrics(slo, exclude_first=100, exclude_last=60)

    # Apply HdrHistogram-style coordinated-omission correction to closed-loop TTFT series
    closed_ttfts = [t.ttft_ms for t in closed_stall.steady_traces(100, 60)]
    expected_ia_ms = 1000.0 / max(m_closed["achieved_rps"], 1e-6)
    corrected_ttfts = correct_coordinated_omission(closed_ttfts, expected_interval_ms=expected_ia_ms)

    # Part A2: Closed-loop concurrency sweep C=16..128 (without stalls) showing C=128 trap
    closed_sweep = []
    for c in [16, 32, 64, 96, 128]:
        r = simulate_closed_loop(prof, wl, concurrency=c, n_requests=1200, seed=41001, slo=slo)
        m = r.summary_metrics(slo, exclude_first=120, exclude_last=80)
        closed_sweep.append(
            {
                "concurrency": c,
                "achieved_rps": m["achieved_rps"],
                "p50_ttft_ms": m["p50_ttft_ms"],
                "p95_ttft_ms": m["p95_ttft_ms"],
                "p99_ttft_ms": m["p99_ttft_ms"],
                "p95_itl_ms": m["p95_itl_ms"],
                "ttft_slo_ratio": round(m["p95_ttft_ms"] / slo.ttft_p95_ms, 2),
                "raw_output_tok_s": m["raw_output_tok_s"],
                "raw_total_tok_s": m["raw_total_tok_s"],
                "goodput_pct": m["goodput_pct"],
                "joules_per_output_token": m["joules_per_output_token"],
            }
        )

    return {
        "status": "SIMULATED (Tier T0)",
        "stall_experiment": {
            "pauses_s": [{"start_s": p.start_s, "duration_s": p.duration_s} for p in pauses],
            "open_loop_22rps": {
                "achieved_rps": m_open["achieved_rps"],
                "p50_ttft_ms": m_open["p50_ttft_ms"],
                "p95_ttft_ms": m_open["p95_ttft_ms"],
                "p99_ttft_ms": m_open["p99_ttft_ms"],
                "goodput_pct": m_open["goodput_pct"],
            },
            "closed_loop_c52_naive": {
                "achieved_rps": m_closed["achieved_rps"],
                "p50_ttft_ms": m_closed["p50_ttft_ms"],
                "p95_ttft_ms": m_closed["p95_ttft_ms"],
                "p99_ttft_ms": m_closed["p99_ttft_ms"],
                "goodput_pct": m_closed["goodput_pct"],
            },
            "closed_loop_c52_co_corrected": {
                "augmented_samples": int(len(corrected_ttfts)),
                "original_samples": int(len(closed_ttfts)),
                "omitted_samples_added": int(len(corrected_ttfts) - len(closed_ttfts)),
                "p95_ttft_ms": round(float(np.percentile(corrected_ttfts, 95)), 2),
                "p99_ttft_ms": round(float(np.percentile(corrected_ttfts, 99)), 2),
            },
            "p99_underreporting_factor": round(
                m_open["p99_ttft_ms"] / max(m_closed["p99_ttft_ms"], 1e-6), 2
            ),
            "p95_underreporting_factor": round(
                m_open["p95_ttft_ms"] / max(m_closed["p95_ttft_ms"], 1e-6), 2
            ),
        },
        "closed_loop_saturation_sweep": closed_sweep,
    }


def run_section_b_goodput_envelope(slo: SLOSpec) -> Dict[str, Any]:
    """Section B: Open-loop Poisson Goodput sweep, bootstrap CIs, and binomial sample sizing."""
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload(prefix_cache_hit_ratio=0.45)

    rates = [6.0, 12.0, 18.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0]
    runs = [
        simulate_open_loop(prof, wl, arrival_rate_rps=lam, n_requests=1200, seed=41001, slo=slo)
        for lam in rates
    ]
    env = evaluate_goodput_sweep(
        runs, slo=slo, exclude_first=120, exclude_last=80, bootstrap_resamples=600, headroom_factor=0.80, seed=41500
    )

    # Exact binomial order-statistic CI analysis for p95 and p99
    sample_sizes = [100, 250, 500, 1000, 2500, 5000]
    p99_sizing = [binomial_quantile_ci_ranks(n=n, quantile=0.99, confidence=0.95) for n in sample_sizes]
    p95_sizing = [binomial_quantile_ci_ranks(n=n, quantile=0.95, confidence=0.95) for n in sample_sizes]

    # Also compute p99 bootstrap CI at lambda_max (28 req/s)
    run_28 = [r for r in runs if abs((r.offered_rate_rps or 0.0) - 28.0) < 1e-6][0]
    ttfts_28 = [t.ttft_ms for t in run_28.steady_traces(120, 80)]
    p50_ci_28 = bootstrap_percentile_ci(ttfts_28, 0.50, n_resamples=1000, seed=41801)
    p95_ci_28 = bootstrap_percentile_ci(ttfts_28, 0.95, n_resamples=1000, seed=41802)
    p99_ci_28 = bootstrap_percentile_ci(ttfts_28, 0.99, n_resamples=1000, seed=41803)

    return {
        "status_sweep": "SIMULATED (Tier T0)",
        "status_stats": "EXECUTED — PASS (Tier T0 CPU)",
        "slo": asdict(slo),
        "envelope": {
            "max_passing_offered_rps": env.max_passing_offered_rps,
            "max_passing_achieved_rps": env.max_passing_achieved_rps,
            "interpolated_lambda_max_rps": env.interpolated_lambda_max_rps,
            "recommended_prod_admission_rps": env.recommended_prod_admission_rps,
            "knee_point_rps": env.knee_point_rps,
            "goodput_pct_at_max": env.goodput_pct_at_max,
            "goodput_output_tok_s_at_max": env.goodput_output_tok_s_at_max,
            "p95_ttft_ms_at_max": env.p95_ttft_ms_at_max,
            "p95_itl_ms_at_max": env.p95_itl_ms_at_max,
            "min_joules_per_output_token": env.min_joules_per_output_token,
            "optimal_energy_rps": env.optimal_energy_rps,
        },
        "bootstrap_at_28rps": {
            "p50_ttft": asdict(p50_ci_28),
            "p95_ttft": asdict(p95_ci_28),
            "p99_ttft": asdict(p99_ci_28),
        },
        "sweep_points": [asdict(p) for p in env.points],
        "binomial_p99_sample_sizing": p99_sizing,
        "binomial_p95_sample_sizing": p95_sizing,
    }


def run_section_c_warmup_detection(slo: SLOSpec) -> Dict[str, Any]:
    """Section C: Cold-start exclusion and MSER-5 steady-state warm-up detection."""
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload(prefix_cache_hit_ratio=0.45)

    # Simulate a fresh engine boot with pronounced CUDA-graph + JIT + KV warm-up ramp (20 steps)
    run = simulate_open_loop(
        prof, wl, arrival_rate_rps=22.0, n_requests=700, seed=41201, slo=slo, cold_start_steps=20
    )
    ttft_seq = [t.ttft_ms for t in run.traces]
    wu = detect_warmup_steady_state(ttft_seq, batch_size=5, window_size=40, rel_drift_tol=0.08)

    # Also build decimated trace bins (every 10 requests) for plotting
    bins = []
    for start in range(0, len(ttft_seq), 10):
        chunk = ttft_seq[start : start + 10]
        bins.append(
            {
                "req_mid": start + len(chunk) / 2.0,
                "mean_ttft_ms": round(float(np.mean(chunk)), 2),
                "p95_ttft_ms": round(float(np.percentile(chunk, 95)), 2),
            }
        )

    return {
        "status": "SIMULATED (Tier T0) + EXECUTED — PASS (Tier T0 CPU) MSER-5",
        "warmup_result": asdict(wu),
        "binned_ttft_trace": bins,
    }


def run_section_d_workload_and_prefix_cache(slo: SLOSpec) -> Dict[str, Any]:
    """Section D: Fixed 100/100 distortion and cold vs realistic vs contaminated prefix cache."""
    prof = saffron_h100_profile()
    regimes = [
        ("cold_prefix_h00", saffron_interactive_workload(prefix_cache_hit_ratio=0.00), [14.0, 18.0, 20.0, 22.0, 24.0, 26.0]),
        ("prod_prefix_h45", saffron_interactive_workload(prefix_cache_hit_ratio=0.45), [22.0, 24.0, 26.0, 28.0, 30.0, 32.0]),
        ("contaminated_prefix_h90", saffron_interactive_workload(prefix_cache_hit_ratio=0.90), [30.0, 34.0, 38.0, 42.0, 44.0, 46.0]),
        ("synthetic_fixed_100_100", synthetic_100_100_workload(prefix_cache_hit_ratio=0.00), [34.0, 38.0, 42.0, 46.0, 50.0, 54.0]),
    ]

    results: Dict[str, Any] = {}
    for label, wl, rates in regimes:
        runs = [
            simulate_open_loop(prof, wl, arrival_rate_rps=lam, n_requests=1200, seed=41001, slo=slo)
            for lam in rates
        ]
        env = evaluate_goodput_sweep(
            runs, slo=slo, exclude_first=120, exclude_last=80, bootstrap_resamples=300, seed=41600
        )
        # Also evaluate all regimes at a fixed reference load of 28 req/s (Common Random Numbers)
        r_ref = simulate_open_loop(prof, wl, arrival_rate_rps=28.0, n_requests=1200, seed=41001, slo=slo)
        m_ref = r_ref.summary_metrics(slo, exclude_first=120, exclude_last=80)
        results[label] = {
            "prefix_cache_hit_ratio": wl.prefix_cache_hit_ratio,
            "mode": wl.mode,
            "lambda_max_rps": env.max_passing_offered_rps,
            "interpolated_lambda_max_rps": env.interpolated_lambda_max_rps,
            "goodput_output_tok_s_at_max": env.goodput_output_tok_s_at_max,
            "at_28rps_p95_ttft_ms": m_ref["p95_ttft_ms"],
            "at_28rps_goodput_pct": m_ref["goodput_pct"],
            "at_28rps_slo_pass": bool(m_ref["slo_pass"] >= 0.5),
        }

    base_lam = max(results["prod_prefix_h45"]["interpolated_lambda_max_rps"], 1e-6)
    cold_lam = max(results["cold_prefix_h00"]["interpolated_lambda_max_rps"], 1e-6)
    results["inflation_ratios"] = {
        "contaminated_vs_prod": round(
            results["contaminated_prefix_h90"]["interpolated_lambda_max_rps"] / base_lam, 2
        ),
        "contaminated_vs_cold": round(
            results["contaminated_prefix_h90"]["interpolated_lambda_max_rps"] / cold_lam, 2
        ),
        "fixed_100_100_vs_prod": round(
            results["synthetic_fixed_100_100"]["interpolated_lambda_max_rps"] / base_lam, 2
        ),
        "prod_vs_cold": round(base_lam / cold_lam, 2),
    }
    results["status"] = "SIMULATED (Tier T0)"
    return results


def run_section_e_energy_and_nilgiri(slo: SLOSpec) -> Dict[str, Any]:
    """Section E: GPU power-cap (700 W vs 500 W) energy sweep and Nilgiri 128 GB desk-side box."""
    wl = saffron_interactive_workload(prefix_cache_hit_ratio=0.45)
    rates_h100 = [6.0, 12.0, 18.0, 24.0, 26.0, 28.0, 30.0, 32.0]

    prof_700 = saffron_h100_profile(power_cap_w=700.0)
    prof_500 = saffron_h100_profile(power_cap_w=500.0)

    env_700 = evaluate_goodput_sweep(
        [simulate_open_loop(prof_700, wl, r, n_requests=1200, seed=41001, slo=slo) for r in rates_h100],
        slo=slo, exclude_first=120, exclude_last=80, bootstrap_resamples=250, seed=41700,
    )
    env_500 = evaluate_goodput_sweep(
        [simulate_open_loop(prof_500, wl, r, n_requests=1200, seed=41001, slo=slo) for r in rates_h100],
        slo=slo, exclude_first=120, exclude_last=80, bootstrap_resamples=250, seed=41750,
    )

    # Nilgiri Labs 128 GB desk-side box (interactive coding SLO: p95 TTFT <= 1500 ms, p95 ITL <= 60 ms)
    nilgiri_prof = nilgiri_deskside_profile(power_cap_w=160.0)
    nilgiri_wl = WorkloadDistribution(
        name="nilgiri_coding_diffs",
        mode="lognormal_joint",
        prompt_median=900.0,
        prompt_sigma=0.45,
        output_median=120.0,
        output_sigma=0.35,
        prompt_output_corr=0.25,
        prompt_min=128,
        prompt_max=4096,
        output_min=32,
        output_max=512,
        prefix_cache_hit_ratio=0.40,
    )
    nilgiri_slo = SLOSpec(
        ttft_p95_ms=1500.0,
        itl_p95_ms=65.0,
        max_error_rate=0.01,
        per_req_ttft_limit_ms=1500.0,
        per_req_itl_limit_ms=65.0,
    )
    nilgiri_rates = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2]
    nilgiri_env = evaluate_goodput_sweep(
        [simulate_open_loop(nilgiri_prof, nilgiri_wl, r, n_requests=360, seed=41450, slo=nilgiri_slo) for r in nilgiri_rates],
        slo=nilgiri_slo, exclude_first=40, exclude_last=20, bootstrap_resamples=250, seed=41790,
    )

    return {
        "status": "SIMULATED (Tier T0)",
        "h100_700w": {
            "lambda_max_rps": env_700.max_passing_offered_rps,
            "interpolated_lambda_max_rps": env_700.interpolated_lambda_max_rps,
            "min_j_per_out_tok": env_700.min_joules_per_output_token,
            "points": [
                {
                    "offered_rps": p.offered_rps,
                    "mean_power_w": p.mean_power_w,
                    "j_per_out_tok": p.joules_per_output_token,
                    "j_per_good_out_tok": p.joules_per_good_output_token,
                    "p95_ttft_ms": p.p95_ttft_ms,
                    "slo_pass": p.slo_pass,
                }
                for p in env_700.points
            ],
        },
        "h100_500w_cap": {
            "lambda_max_rps": env_500.max_passing_offered_rps,
            "interpolated_lambda_max_rps": env_500.interpolated_lambda_max_rps,
            "min_j_per_out_tok": env_500.min_joules_per_output_token,
            "points": [
                {
                    "offered_rps": p.offered_rps,
                    "mean_power_w": p.mean_power_w,
                    "j_per_out_tok": p.joules_per_output_token,
                    "j_per_good_out_tok": p.joules_per_good_output_token,
                    "p95_ttft_ms": p.p95_ttft_ms,
                    "slo_pass": p.slo_pass,
                }
                for p in env_500.points
            ],
        },
        "nilgiri_128gb_deskside": {
            "slo_ttft_p95_ms": nilgiri_slo.ttft_p95_ms,
            "slo_itl_p95_ms": nilgiri_slo.itl_p95_ms,
            "lambda_max_rps": nilgiri_env.max_passing_offered_rps,
            "interpolated_lambda_max_rps": nilgiri_env.interpolated_lambda_max_rps,
            "recommended_prod_admission_rps": nilgiri_env.recommended_prod_admission_rps,
            "min_j_per_out_tok": nilgiri_env.min_joules_per_output_token,
            "points": [asdict(p) for p in nilgiri_env.points],
        },
    }


def run_section_f_provenance_and_aldermoor(sec_b: Dict[str, Any]) -> Dict[str, Any]:
    """Section F: Immutable benchmark provenance reports, governance gates, and Aldermoor air-gap check."""
    env = sec_b["envelope"]
    ci_ttft = sec_b["bootstrap_at_28rps"]["p95_ttft"]
    pt28 = [p for p in sec_b["sweep_points"] if abs(p["offered_rps"] - 28.0) < 1e-6][0]

    saffron_hw = HardwareSpec(
        gpu_sku="NVIDIA H100 SXM5 80GB HBM3",
        gpu_count=1,
        gpu_memory_gib=74.5,
        graphics_clock_mhz=1980,
        memory_clock_mhz=2619,
        clocks_locked=True,
        persistence_mode=True,
        power_cap_watts=700.0,
        driver_version="570.124.06",
        cuda_version="12.8",
        os_kernel="6.8.0-51-generic",
    )
    saffron_sw = SoftwareStackSpec(
        engine_name="vllm",
        engine_version="0.8.4",
        engine_commit_sha="a8c31e9f4b21d0c6e5a7f8b1234567890abcdef1",
        engine_flags={
            "enable_chunked_prefill": True,
            "enable_prefix_caching": True,
            "gpu_memory_utilization": 0.90,
            "kv_cache_dtype": "auto",
            "max_model_len": 8192,
            "max_num_batched_tokens": 320,
            "max_num_seqs": 76,
            "quantization": "fp8",
        },
        model_id="saffron-mirror/gemma-4-31b-fp8",
        model_revision_sha="c91f4d2a8e70b3c1d2e3f4a5b6c7d8e9f0123456",
        model_weights_sha256=_sha256_str("saffron-gemma-4-31b-fp8-safetensors-v1"),
        tokenizer_sha256=_sha256_str("saffron-gemma-4-31b-tokenizer-json-v1"),
        quantisation_recipe="fp8_e4m3_per_tensor_static_weights_dynamic_act",
        kv_cache_dtype="bf16",
        offline_airgap_mode=False,
    )
    saffron_wl = WorkloadSpec(
        workload_mode="open_loop_poisson",
        dataset_name="saffron_interactive_mix_v1_synthetic",
        dataset_digest_sha256=_sha256_str("saffron_interactive_mix_v1_seed_41001"),
        prompt_tokens_p50=585.0,
        prompt_tokens_p95=1167.0,
        output_tokens_p50=115.0,
        output_tokens_p95=215.0,
        prefix_cache_mode="production_mixed",
        prefix_cache_hit_ratio=0.45,
        seed=41001,
        warmup_requests_excluded=120,
        measured_requests=1000,
    )
    saffron_gp = GoodputSummary(
        slo_ttft_p95_ms=500.0,
        slo_itl_p95_ms=25.0,
        slo_max_error_rate=0.005,
        lambda_max_rps=env["max_passing_offered_rps"],
        recommended_admission_rps=env["recommended_prod_admission_rps"],
        goodput_pct_at_lambda_max=env["goodput_pct_at_max"],
        p95_ttft_ms_at_lambda_max=env["p95_ttft_ms_at_max"],
        p95_ttft_ci95_ms=(ci_ttft["ci_low"], ci_ttft["ci_high"]),
        p95_itl_ms_at_lambda_max=env["p95_itl_ms_at_max"],
        p95_itl_ci95_ms=(pt28["p95_itl_ci_low"], pt28["p95_itl_ci_high"]),
        raw_output_tok_s_at_lambda_max=pt28["raw_output_tok_s"],
        goodput_output_tok_s_at_lambda_max=pt28["goodput_output_tok_s"],
    )
    saffron_en = EnergySummary(
        measurement_method="simulated_tier_t0",
        mean_power_w_at_lambda_max=pt28["mean_power_w"],
        joules_per_output_token_at_lambda_max=pt28["joules_per_output_token"],
        joules_per_good_output_token_at_lambda_max=pt28["joules_per_good_output_token"],
        joules_per_output_token_with_host=round(
            pt28["joules_per_output_token"] * ((pt28["mean_power_w"] + 120.0) / pt28["mean_power_w"]), 4
        ),
    )

    saffron_report = BenchmarkReport(
        schema_version="shlh.nodebench.report.v1",
        report_id="SLS-H100-NODE01-20270118",
        created_utc="2027-01-18T09:30:00Z",
        organisation="Saffron Ledger Services (synthetic)",
        evidence_tier="SIMULATED (Tier T0)",
        hardware=saffron_hw,
        software=saffron_sw,
        workload=saffron_wl,
        goodput=saffron_gp,
        energy=saffron_en,
    ).seal()
    saffron_gate = validate_report_for_gate(saffron_report)

    # Aldermoor offline air-gapped deterministic two-run harness verification
    aldermoor_sw = SoftwareStackSpec(
        engine_name="vllm",
        engine_version="0.8.4",
        engine_commit_sha="a8c31e9f4b21d0c6e5a7f8b1234567890abcdef1",
        engine_flags={
            "disable_log_stats": False,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": True,
            "hf_hub_offline": 1,
            "max_num_batched_tokens": 320,
            "max_num_seqs": 76,
            "tensor_parallel_size": 4,
        },
        model_id="airgap-mirror://aldermoor/gpt-oss-120b-mxfp4",
        model_revision_sha="f4e3d2c1b0a987654321fedcba9876543210abcd",
        model_weights_sha256=_sha256_str("aldermoor-gpt-oss-120b-mxfp4-signed-manifest-v1"),
        tokenizer_sha256=_sha256_str("aldermoor-gpt-oss-120b-tokenizer-signed-v1"),
        quantisation_recipe="mxfp4_block32_airgap_verified",
        kv_cache_dtype="bf16",
        offline_airgap_mode=True,
    )
    aldermoor_hw = HardwareSpec(
        gpu_sku="NVIDIA H100 SXM5 80GB HBM3 (4-GPU replica on 8-GPU air-gapped node)",
        gpu_count=4,
        gpu_memory_gib=298.0,
        graphics_clock_mhz=1980,
        memory_clock_mhz=2619,
        clocks_locked=True,
        persistence_mode=True,
        power_cap_watts=650.0,
        driver_version="570.124.06",
        cuda_version="12.8",
        os_kernel="6.8.0-51-generic",
    )
    aldermoor_wl = WorkloadSpec(
        workload_mode="open_loop_trace",
        dataset_name="aldermoor_records_replay_offline_v1_synthetic",
        dataset_digest_sha256=_sha256_str("aldermoor_records_replay_offline_v1_seed_9901"),
        prompt_tokens_p50=8192.0,
        prompt_tokens_p95=24576.0,
        output_tokens_p50=380.0,
        output_tokens_p95=720.0,
        prefix_cache_mode="cold_isolated",
        prefix_cache_hit_ratio=0.0,
        seed=9901,
        warmup_requests_excluded=100,
        measured_requests=1000,
    )
    aldermoor_gp_a = GoodputSummary(
        slo_ttft_p95_ms=1200.0,
        slo_itl_p95_ms=30.0,
        slo_max_error_rate=0.001,
        lambda_max_rps=14.5,
        recommended_admission_rps=11.6,
        goodput_pct_at_lambda_max=99.8,
        p95_ttft_ms_at_lambda_max=1042.0,
        p95_ttft_ci95_ms=(998.0, 1088.0),
        p95_itl_ms_at_lambda_max=22.4,
        p95_itl_ci95_ms=(21.8, 23.1),
        raw_output_tok_s_at_lambda_max=5510.0,
        goodput_output_tok_s_at_lambda_max=5498.0,
    )
    aldermoor_gp_b = GoodputSummary(
        slo_ttft_p95_ms=1200.0,
        slo_itl_p95_ms=30.0,
        slo_max_error_rate=0.001,
        lambda_max_rps=14.4,
        recommended_admission_rps=11.52,
        goodput_pct_at_lambda_max=99.8,
        p95_ttft_ms_at_lambda_max=1058.0,
        p95_ttft_ci95_ms=(1012.0, 1105.0),
        p95_itl_ms_at_lambda_max=22.5,
        p95_itl_ci95_ms=(21.9, 23.2),
        raw_output_tok_s_at_lambda_max=5472.0,
        goodput_output_tok_s_at_lambda_max=5461.0,
    )
    aldermoor_en = EnergySummary(
        measurement_method="simulated_tier_t0",
        mean_power_w_at_lambda_max=2180.0,
        joules_per_output_token_at_lambda_max=0.3956,
        joules_per_good_output_token_at_lambda_max=0.3965,
        joules_per_output_token_with_host=0.4319,
    )

    aldermoor_run_a = BenchmarkReport(
        schema_version="shlh.nodebench.report.v1",
        report_id="ALM-AIRGAP-REP01-RUNA",
        created_utc="2027-01-20T14:00:00Z",
        organisation="Aldermoor Health Data GmbH (synthetic)",
        evidence_tier="SIMULATED (Tier T0)",
        hardware=aldermoor_hw,
        software=aldermoor_sw,
        workload=aldermoor_wl,
        goodput=aldermoor_gp_a,
        energy=aldermoor_en,
    ).seal()
    aldermoor_run_b = BenchmarkReport(
        schema_version="shlh.nodebench.report.v1",
        report_id="ALM-AIRGAP-REP01-RUNB",
        created_utc="2027-01-20T16:00:00Z",
        organisation="Aldermoor Health Data GmbH (synthetic)",
        evidence_tier="SIMULATED (Tier T0)",
        hardware=aldermoor_hw,
        software=aldermoor_sw,
        workload=aldermoor_wl,
        goodput=aldermoor_gp_b,
        energy=aldermoor_en,
    ).seal()

    aldermoor_gate = validate_report_for_gate(aldermoor_run_a, require_airgap_pinning=True)
    repro_ok, repro_issues = verify_reproducibility(aldermoor_run_a, aldermoor_run_b)

    # Defective report checks (demonstrating gate enforcement)
    closed_only_report = BenchmarkReport(
        schema_version="shlh.nodebench.report.v1",
        report_id="DEFECT-CLOSED-LOOP",
        created_utc="2027-01-18T10:00:00Z",
        organisation="Saffron Ledger Services (synthetic)",
        evidence_tier="SIMULATED (Tier T0)",
        hardware=saffron_hw,
        software=saffron_sw,
        workload=WorkloadSpec(
            workload_mode="closed_loop",
            dataset_name="synthetic_100_100",
            dataset_digest_sha256=_sha256_str("synthetic_100_100"),
            prompt_tokens_p50=100.0,
            prompt_tokens_p95=100.0,
            output_tokens_p50=100.0,
            output_tokens_p95=100.0,
            prefix_cache_mode="unseparated",
            prefix_cache_hit_ratio=0.90,
            seed=1,
            warmup_requests_excluded=0,
            measured_requests=100,
        ),
        goodput=saffron_gp,
        energy=saffron_en,
    ).seal()
    defect_gate = validate_report_for_gate(closed_only_report)

    vllm_cmd = build_vllm_bench_command(
        base_url="http://127.0.0.1:8000",
        model_id="saffron-mirror/gemma-4-31b-fp8",
        dataset_path="/opt/shlh/traces/saffron_interactive_mix_v1.jsonl",
        request_rate_rps=28.0,
        num_prompts=1200,
        seed=41001,
        result_filename="sls_h100_rate28_seed41001.json",
    )
    guidellm_spec = build_guidellm_sweep_spec(
        target_url="http://127.0.0.1:8000/v1",
        model_id="saffron-mirror/gemma-4-31b-fp8",
        dataset_path="/opt/shlh/traces/saffron_interactive_mix_v1.jsonl",
        rates_rps=[6, 12, 18, 22, 24, 26, 28, 30, 32],
        max_requests_per_rate=1200,
        slo_ttft_p95_ms=500.0,
        slo_itl_p95_ms=25.0,
        seed=41001,
    )

    return {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "saffron_report_sha256": saffron_report.report_sha256,
        "saffron_gate": asdict(saffron_gate),
        "aldermoor_run_a_sha256": aldermoor_run_a.report_sha256,
        "aldermoor_run_b_sha256": aldermoor_run_b.report_sha256,
        "aldermoor_gate": asdict(aldermoor_gate),
        "aldermoor_reproducibility_pass": repro_ok,
        "aldermoor_reproducibility_issues": repro_issues,
        "defective_report_gate": asdict(defect_gate),
        "vllm_bench_command": " ".join(vllm_cmd),
        "guidellm_sweep_spec": guidellm_spec,
    }


def main() -> None:
    slo = SLOSpec(
        ttft_p95_ms=500.0,
        itl_p95_ms=25.0,
        max_error_rate=0.005,
        request_timeout_ms=15_000.0,
        per_req_ttft_limit_ms=500.0,
        per_req_itl_limit_ms=25.0,
    )

    sec_a = run_section_a_coordinated_omission(slo)
    sec_b = run_section_b_goodput_envelope(slo)
    sec_c = run_section_c_warmup_detection(slo)
    sec_d = run_section_d_workload_and_prefix_cache(slo)
    sec_e = run_section_e_energy_and_nilgiri(slo)
    sec_f = run_section_f_provenance_and_aldermoor(sec_b)

    summary = {
        "unit": 41,
        "title": "Benchmarking a single node",
        "consolidated_chapter": "22.4",
        "tier": "Tier T0 CPU",
        "disclaimer": (
            "All Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH case figures "
            "and hardware latency/energy curves are synthetic and simulated (SIMULATED Tier T0). "
            "Statistical order-statistic bounds, MSER-5 truncation, bootstrap resampling, and "
            "SHA-256 provenance gate logic executed directly on CPU (EXECUTED — PASS Tier T0 CPU)."
        ),
        "section_a_coordinated_omission": sec_a,
        "section_b_goodput_envelope": sec_b,
        "section_c_warmup_detection": sec_c,
        "section_d_workload_prefix_cache": sec_d,
        "section_e_energy_and_nilgiri": sec_e,
        "section_f_provenance_and_aldermoor": sec_f,
    }

    out_path = CODE_ROOT / "runs" / "ch41" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Compact console summary
    c128 = [row for row in sec_a["closed_loop_saturation_sweep"] if row["concurrency"] == 128][0]
    env = sec_b["envelope"]
    print(f"[Lab 41.1] Wrote {out_path}")
    print(
        f"  Section A (Stall CO): open p99={sec_a['stall_experiment']['open_loop_22rps']['p99_ttft_ms']} ms vs "
        f"closed naive p99={sec_a['stall_experiment']['closed_loop_c52_naive']['p99_ttft_ms']} ms "
        f"({sec_a['stall_experiment']['p99_underreporting_factor']}x underreported)"
    )
    print(
        f"  Section A (C=128 trap): raw_out={c128['raw_output_tok_s']} tok/s, p95_ttft={c128['p95_ttft_ms']} ms "
        f"({c128['ttft_slo_ratio']}x 500ms SLO), goodput={c128['goodput_pct']}%"
    )
    print(
        f"  Section B (Open Goodput): lambda_max={env['max_passing_offered_rps']} req/s "
        f"(interp={env['interpolated_lambda_max_rps']}, admit={env['recommended_prod_admission_rps']}), "
        f"goodput={env['goodput_pct_at_max']}%, p95_ttft={env['p95_ttft_ms_at_max']} ms, p95_itl={env['p95_itl_ms_at_max']} ms"
    )
    print(
        f"  Section C (Warm-up MSER-5): exclude={sec_c['warmup_result']['recommended_exclude']} reqs, "
        f"untrimmed p95={sec_c['warmup_result']['full_untrimmed_p95_ms']} ms -> steady p95={sec_c['warmup_result']['steady_p95_ms']} ms "
        f"(bias +{sec_c['warmup_result']['bias_pct_if_untrimmed']}%)"
    )
    print(
        f"  Section D (Prefix/100-100): cold={sec_d['cold_prefix_h00']['interpolated_lambda_max_rps']} req/s, "
        f"prod={sec_d['prod_prefix_h45']['interpolated_lambda_max_rps']} req/s, "
        f"contaminated={sec_d['contaminated_prefix_h90']['interpolated_lambda_max_rps']} req/s, "
        f"fixed_100_100={sec_d['synthetic_fixed_100_100']['interpolated_lambda_max_rps']} req/s"
    )
    print(
        f"  Section E (Energy): 700W min={sec_e['h100_700w']['min_j_per_out_tok']} J/tok vs "
        f"500W cap min={sec_e['h100_500w_cap']['min_j_per_out_tok']} J/tok; "
        f"Nilgiri lambda_max={sec_e['nilgiri_128gb_deskside']['lambda_max_rps']} req/s"
    )
    print(
        f"  Section F (Provenance): saffron_gate={sec_f['saffron_gate']['passed']}, "
        f"aldermoor_gate={sec_f['aldermoor_gate']['passed']}, repro={sec_f['aldermoor_reproducibility_pass']}, "
        f"defective_rejected={not sec_f['defective_report_gate']['passed']} ({len(sec_f['defective_report_gate']['violations'])} violations)"
    )


if __name__ == "__main__":
    main()
