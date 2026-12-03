"""Pytest verification suite for Unit 41 (Benchmarking a single node).

Covers physical simulator math, open-loop vs closed-loop coordinated omission,
HdrHistogram omission correction, MSER-5 warm-up detection, bootstrap and exact
binomial quantile CIs, Goodput knee-point finding, prefix-cache inflation, energy
power-cap physics, immutable SHA-256 provenance reports, governance gates, CLI
builders, and Lab 41.1 summary.json invariants.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from shlh.nodebench import (
    BenchmarkReport,
    EnergySummary,
    GoodputSummary,
    HardwareSpec,
    NodeHardwareProfile,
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


CODE_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = CODE_ROOT / "runs" / "ch41" / "summary.json"


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_valid_report(
    report_id: str = "TEST-RPT-001",
    workload_mode: str = "open_loop_poisson",
    prefix_mode: str = "production_mixed",
    clocks_locked: bool = True,
    warmup: int = 100,
    measured: int = 1000,
    airgap: bool = False,
    lambda_max: float = 28.0,
    p95_ttft: float = 370.8,
) -> BenchmarkReport:
    hw = HardwareSpec(
        gpu_sku="NVIDIA H100 SXM5 80GB HBM3",
        gpu_count=1,
        gpu_memory_gib=74.5,
        graphics_clock_mhz=1980,
        memory_clock_mhz=2619,
        clocks_locked=clocks_locked,
        persistence_mode=True,
        power_cap_watts=700.0,
        driver_version="570.124.06",
        cuda_version="12.8",
        os_kernel="6.8.0-51-generic",
    )
    sw = SoftwareStackSpec(
        engine_name="vllm",
        engine_version="0.8.4",
        engine_commit_sha="a8c31e9f4b21d0c6e5a7f8b1234567890abcdef1",
        engine_flags={"enable_chunked_prefill": True, "max_num_seqs": 76},
        model_id="saffron-mirror/gemma-4-31b-fp8",
        model_revision_sha="c91f4d2a8e70b3c1d2e3f4a5b6c7d8e9f0123456",
        model_weights_sha256=_sha256("weights-v1"),
        tokenizer_sha256=_sha256("tokenizer-v1"),
        quantisation_recipe="fp8_e4m3",
        kv_cache_dtype="bf16",
        offline_airgap_mode=airgap,
    )
    wl = WorkloadSpec(
        workload_mode=workload_mode,
        dataset_name="saffron_mix_v1",
        dataset_digest_sha256=_sha256("dataset-v1"),
        prompt_tokens_p50=585.0,
        prompt_tokens_p95=1167.0,
        output_tokens_p50=115.0,
        output_tokens_p95=215.0,
        prefix_cache_mode=prefix_mode,
        prefix_cache_hit_ratio=0.45,
        seed=41001,
        warmup_requests_excluded=warmup,
        measured_requests=measured,
    )
    gp = GoodputSummary(
        slo_ttft_p95_ms=500.0,
        slo_itl_p95_ms=25.0,
        slo_max_error_rate=0.005,
        lambda_max_rps=lambda_max,
        recommended_admission_rps=round(lambda_max * 0.8, 2),
        goodput_pct_at_lambda_max=99.6,
        p95_ttft_ms_at_lambda_max=p95_ttft,
        p95_ttft_ci95_ms=(p95_ttft - 25.0, p95_ttft + 25.0),
        p95_itl_ms_at_lambda_max=21.9,
        p95_itl_ci95_ms=(21.5, 22.3),
        raw_output_tok_s_at_lambda_max=3307.4,
        goodput_output_tok_s_at_lambda_max=3294.6,
    )
    en = EnergySummary(
        measurement_method="simulated_tier_t0",
        mean_power_w_at_lambda_max=562.0,
        joules_per_output_token_at_lambda_max=0.1699,
        joules_per_good_output_token_at_lambda_max=0.1706,
        joules_per_output_token_with_host=0.2062,
    )
    return BenchmarkReport(
        schema_version="shlh.nodebench.report.v1",
        report_id=report_id,
        created_utc="2027-01-18T09:30:00Z",
        organisation="Saffron Ledger Services (synthetic)",
        evidence_tier="SIMULATED (Tier T0)",
        hardware=hw,
        software=sw,
        workload=wl,
        goodput=gp,
        energy=en,
    ).seal()


# --- 1. Physical Hardware & Roofline Math Tests ---


def test_hardware_kv_capacity_and_power_cap_scaling():
    p700 = saffron_h100_profile(power_cap_w=700.0)
    p500 = saffron_h100_profile(power_cap_w=500.0)
    # 41.3 decimal GB / 40,960 B/tok = 1,008,300 KV tokens
    assert p700.max_kv_tokens == int((41.3 * 1e9) // 40_960.0)
    assert p700.power_cap_compute_scale == pytest.approx(1.0)
    assert 0.80 < p500.power_cap_compute_scale < 0.95
    assert p500.instantaneous_power_w(1.0) == pytest.approx(500.0)
    assert p700.instantaneous_power_w(0.0) == pytest.approx(95.0)
    assert p700.instantaneous_power_w(0.0, include_host=True) == pytest.approx(215.0)


def test_step_duration_monotonic_in_tokens_and_kv():
    prof = saffron_h100_profile()
    dt_small, u_small = prof.step_duration_ms(prefill_tokens=0, decode_tokens=1, active_kv_tokens=1000)
    dt_med, u_med = prof.step_duration_ms(prefill_tokens=128, decode_tokens=32, active_kv_tokens=40_000)
    dt_big, u_big = prof.step_duration_ms(prefill_tokens=320, decode_tokens=64, active_kv_tokens=100_000)
    assert dt_small < dt_med < dt_big
    assert 0.0 < u_small <= u_med <= u_big <= 1.0


def test_workload_distribution_sampling_bounds_and_modes():
    rng = np.random.default_rng(7)
    wl_fix = synthetic_100_100_workload(prefix_cache_hit_ratio=0.0)
    p, u, o = wl_fix.sample(200, rng)
    assert np.all(p == 100) and np.all(u == 100) and np.all(o == 100)

    wl_real = saffron_interactive_workload(prefix_cache_hit_ratio=0.45)
    p2, u2, o2 = wl_real.sample(1000, rng)
    assert p2.min() >= wl_real.prompt_min and p2.max() <= wl_real.prompt_max
    assert o2.min() >= wl_real.output_min and o2.max() <= wl_real.output_max
    # Uncached tokens must stay below total prompt tokens on average (~55% of prompt)
    ratio = float(u2.mean() / p2.mean())
    assert 0.50 < ratio < 0.60


# --- 2. Open-Loop vs Closed-Loop & Coordinated Omission Tests ---


def test_open_loop_determinism_and_trace_replay():
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload()
    r1 = simulate_open_loop(prof, wl, arrival_rate_rps=16.0, n_requests=250, seed=123)
    r2 = simulate_open_loop(prof, wl, arrival_rate_rps=16.0, n_requests=250, seed=123)
    assert [t.ttft_ms for t in r1.traces] == [t.ttft_ms for t in r2.traces]

    # Trace replay mode with explicit timestamps
    ts = np.linspace(0.0, 15.0, 200)
    r_trace = simulate_open_loop(prof, wl, arrival_rate_rps=13.3, n_requests=200, seed=123, custom_arrivals_s=ts)
    assert r_trace.mode == "open_loop_trace"
    assert len(r_trace.traces) == 200


def test_coordinated_omission_open_loop_exposes_stall_tail():
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload()
    slo = SLOSpec()
    pauses = [PauseEvent(start_s=10.0, duration_s=1.2), PauseEvent(start_s=22.0, duration_s=1.2)]

    r_open = simulate_open_loop(prof, wl, arrival_rate_rps=22.0, n_requests=600, seed=41, pauses=pauses)
    r_closed = simulate_closed_loop(prof, wl, concurrency=52, n_requests=600, seed=41, pauses=pauses)
    m_open = r_open.summary_metrics(slo, exclude_first=80, exclude_last=40)
    m_closed = r_closed.summary_metrics(slo, exclude_first=80, exclude_last=40)

    # Open-loop p99 TTFT must expose the >= 1.2s stall backlog that closed-loop hides
    assert m_open["p99_ttft_ms"] > 3.0 * m_closed["p99_ttft_ms"]
    assert m_open["p99_ttft_ms"] >= 1000.0


def test_hdr_coordinated_omission_correction_math():
    # One 1,000 ms stalled sample with 100 ms expected interval -> adds 900, 800, ..., 200 ms (8 omitted)
    raw = [50.0, 55.0, 1000.0, 48.0]
    corr = correct_coordinated_omission(raw, expected_interval_ms=100.0)
    assert len(corr) == len(raw) + 8
    assert float(np.percentile(corr, 90)) > float(np.percentile(raw, 90)) or len(corr) > len(raw)
    assert 900.0 in corr and 200.0 in corr and 100.0 not in corr

    with pytest.raises(ValueError):
        correct_coordinated_omission(raw, expected_interval_ms=0.0)


def test_simulator_invalid_inputs_raise():
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload()
    with pytest.raises(ValueError):
        simulate_open_loop(prof, wl, arrival_rate_rps=0.0, n_requests=10)
    with pytest.raises(ValueError):
        simulate_open_loop(prof, wl, arrival_rate_rps=10.0, n_requests=0)
    with pytest.raises(ValueError):
        simulate_closed_loop(prof, wl, concurrency=0, n_requests=10)
    with pytest.raises(ValueError):
        simulate_open_loop(prof, wl, arrival_rate_rps=10.0, n_requests=10, custom_arrivals_s=[0.0, 1.0])


# --- 3. Statistical Analysis: Warm-Up, Bootstrap CI, Binomial Sizing, Goodput ---


def test_warmup_mser5_detects_cold_start_spike():
    rng = np.random.default_rng(42)
    # 40 cold-start requests decaying from 900 ms to 150 ms, followed by 460 steady-state ~100 ms
    cold = np.linspace(900.0, 150.0, 40) + rng.normal(0.0, 10.0, size=40)
    steady = rng.normal(100.0, 12.0, size=460)
    series = np.concatenate([cold, steady])
    res = detect_warmup_steady_state(series, batch_size=5, window_size=35)
    assert res.converged is True
    assert 20 <= res.recommended_exclude <= 100
    assert res.cold_mean_ms > 2.5 * res.steady_mean_ms
    assert res.full_untrimmed_p95_ms > res.steady_p95_ms
    assert res.bias_pct_if_untrimmed > 10.0


def test_warmup_detection_rejects_short_series():
    with pytest.raises(ValueError):
        detect_warmup_steady_state([100.0] * 10)


def test_bootstrap_percentile_ci_brackets_point_and_narrows_with_n():
    rng = np.random.default_rng(99)
    small = rng.lognormal(mean=4.5, sigma=0.5, size=100)
    large = rng.lognormal(mean=4.5, sigma=0.5, size=2000)

    ci_s = bootstrap_percentile_ci(small, quantile=0.95, n_resamples=800, seed=7)
    ci_l = bootstrap_percentile_ci(large, quantile=0.95, n_resamples=800, seed=7)

    assert ci_s.ci_low <= ci_s.point_estimate <= ci_s.ci_high
    assert ci_l.ci_low <= ci_l.point_estimate <= ci_l.ci_high
    assert ci_l.half_width_pct < ci_s.half_width_pct


def test_bootstrap_invalid_arguments_raise():
    with pytest.raises(ValueError):
        bootstrap_percentile_ci([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        bootstrap_percentile_ci([1.0] * 20, quantile=1.2)


def test_binomial_p99_order_statistic_ci_proves_n100_insufficient():
    r100 = binomial_quantile_ci_ranks(n=100, quantile=0.99, confidence=0.95)
    r1000 = binomial_quantile_ci_ranks(n=1000, quantile=0.99, confidence=0.95)
    # At N=100, upper rank hits sample max (100) and coverage fails to reach 95%!
    assert r100["high_rank"] == 100.0
    assert r100["exact_coverage"] < 0.70
    # At N=1000, bounds stay strictly interior and achieve >= 95% coverage
    assert r1000["high_rank"] < 1000.0
    assert r1000["exact_coverage"] >= 0.95
    assert r1000["low_equiv_q"] >= 0.980


def test_evaluate_goodput_sweep_finds_monotonic_knee_and_admission():
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload()
    slo = SLOSpec(ttft_p95_ms=500.0, itl_p95_ms=25.0)
    runs = [
        simulate_open_loop(prof, wl, arrival_rate_rps=lam, n_requests=500, seed=41001, slo=slo)
        for lam in [10.0, 20.0, 26.0, 32.0, 36.0]
    ]
    env = evaluate_goodput_sweep(runs, slo=slo, exclude_first=60, exclude_last=40, bootstrap_resamples=200)
    assert env.max_passing_offered_rps == 26.0
    assert 26.0 <= env.interpolated_lambda_max_rps <= 32.0
    assert env.recommended_prod_admission_rps == pytest.approx(env.interpolated_lambda_max_rps * 0.80, abs=0.05)
    assert env.points[0].p95_ttft_ms < env.points[-1].p95_ttft_ms


def test_prefix_cache_contamination_inflates_apparent_capacity():
    prof = saffron_h100_profile()
    slo = SLOSpec()
    r_cold = simulate_open_loop(prof, saffron_interactive_workload(0.0), 24.0, n_requests=400, seed=55, slo=slo)
    r_contam = simulate_open_loop(prof, saffron_interactive_workload(0.9), 24.0, n_requests=400, seed=55, slo=slo)
    m_cold = r_cold.summary_metrics(slo, exclude_first=50, exclude_last=30)
    m_contam = r_contam.summary_metrics(slo, exclude_first=50, exclude_last=30)
    # At 24 req/s, cold prefix saturates hard while 90% contaminated cache looks effortless
    assert m_cold["p95_ttft_ms"] > 10.0 * m_contam["p95_ttft_ms"]
    assert m_contam["slo_pass"] == 1.0 and m_cold["slo_pass"] == 0.0


def test_energy_j_per_good_token_u_shaped_and_power_cap_saves_energy():
    prof_700 = saffron_h100_profile(power_cap_w=700.0)
    prof_500 = saffron_h100_profile(power_cap_w=500.0)
    wl = saffron_interactive_workload()
    slo = SLOSpec()

    m_low = simulate_open_loop(prof_700, wl, 6.0, n_requests=400, seed=77, slo=slo).summary_metrics(slo, 50, 30)
    m_mid = simulate_open_loop(prof_700, wl, 24.0, n_requests=600, seed=77, slo=slo).summary_metrics(slo, 80, 40)
    m_over = simulate_open_loop(prof_700, wl, 36.0, n_requests=800, seed=77, slo=slo).summary_metrics(slo, 100, 60)
    m_cap = simulate_open_loop(prof_500, wl, 24.0, n_requests=600, seed=77, slo=slo).summary_metrics(slo, 80, 40)

    # Classic U-shape on J per good output token: high at idle, lowest near knee, explodes past saturation
    assert m_low["joules_per_good_output_token"] > m_mid["joules_per_good_output_token"]
    assert m_over["joules_per_good_output_token"] > 2.0 * m_mid["joules_per_good_output_token"]
    # 500 W cap cuts J/tok at 24 req/s compared to 700 W
    assert m_cap["joules_per_output_token"] < m_mid["joules_per_output_token"]


def test_evaluate_goodput_sweep_handles_all_failing_slo():
    prof = saffron_h100_profile()
    wl = saffron_interactive_workload()
    impossible_slo = SLOSpec(ttft_p95_ms=5.0, itl_p95_ms=5.0, per_req_ttft_limit_ms=5.0, per_req_itl_limit_ms=5.0)
    runs = [simulate_open_loop(prof, wl, lam, n_requests=120, seed=11, slo=impossible_slo) for lam in [10.0, 20.0]]
    env = evaluate_goodput_sweep(runs, slo=impossible_slo, exclude_first=20, exclude_last=10, bootstrap_resamples=100)
    assert env.max_passing_offered_rps == 0.0
    assert env.goodput_pct_at_max == 0.0


def test_nilgiri_deskside_profile_serves_interactive_team():
    prof = nilgiri_deskside_profile()
    wl = WorkloadDistribution(
        name="nilgiri_test",
        prompt_median=900.0,
        output_median=120.0,
        prefix_cache_hit_ratio=0.40,
    )
    slo = SLOSpec(ttft_p95_ms=1500.0, itl_p95_ms=65.0, per_req_ttft_limit_ms=1500.0, per_req_itl_limit_ms=65.0)
    r = simulate_open_loop(prof, wl, arrival_rate_rps=1.0, n_requests=200, seed=41, slo=slo)
    m = r.summary_metrics(slo, exclude_first=30, exclude_last=15)
    assert m["slo_pass"] == 1.0
    assert m["mean_power_w"] <= 160.0


# --- 4. Provenance Schema, Integrity, Governance Gates & CLI Builders ---


def test_provenance_report_sealing_and_tamper_detection():
    rep = _make_valid_report()
    assert rep.verify_integrity() is True
    assert len(rep.report_sha256) == 64

    # Tampering with a single field after sealing must invalidate SHA-256 integrity
    tampered = dataclasses.replace(rep, organisation="Tampered Org")
    assert tampered.verify_integrity() is False
    gate = validate_report_for_gate(tampered)
    assert gate.passed is False
    assert any("integrity" in v.lower() for v in gate.violations)


def test_gate_rejects_closed_loop_unseparated_cache_and_unlocked_clocks():
    bad = _make_valid_report(
        workload_mode="closed_loop",
        prefix_mode="unseparated",
        clocks_locked=False,
        warmup=0,
        measured=120,
    )
    res = validate_report_for_gate(bad)
    assert res.passed is False
    assert len(res.violations) >= 5


def test_airgap_gate_requires_offline_flag_and_reproducibility_passes():
    rep_online = _make_valid_report(airgap=False)
    res_online = validate_report_for_gate(rep_online, require_airgap_pinning=True)
    assert res_online.passed is False

    rep_a = _make_valid_report(report_id="ALM-A", airgap=True, lambda_max=14.5, p95_ttft=1042.0)
    rep_b = _make_valid_report(report_id="ALM-B", airgap=True, lambda_max=14.4, p95_ttft=1058.0)
    assert validate_report_for_gate(rep_a, require_airgap_pinning=True).passed is True
    ok, issues = verify_reproducibility(rep_a, rep_b)
    assert ok is True and issues == []


def test_reproducibility_fails_when_drift_exceeds_tolerance():
    rep_a = _make_valid_report(report_id="ALM-A", airgap=True, lambda_max=14.5, p95_ttft=1042.0)
    rep_drifted = _make_valid_report(report_id="ALM-C", airgap=True, lambda_max=12.0, p95_ttft=1320.0)
    ok, issues = verify_reproducibility(rep_a, rep_drifted)
    assert ok is False
    assert len(issues) == 2


def test_cli_builders_vllm_and_guidellm():
    cmd = build_vllm_bench_command(
        base_url="http://127.0.0.1:8000",
        model_id="gemma-4-31b-fp8",
        dataset_path="/tmp/trace.jsonl",
        request_rate_rps=28.0,
        num_prompts=1200,
        seed=41001,
        result_filename="out.json",
    )
    assert cmd[:3] == ["vllm", "bench", "serve"]
    assert "--request-rate" in cmd and "28.00" in cmd
    assert "--seed" in cmd and "41001" in cmd

    with pytest.raises(ValueError):
        build_vllm_bench_command("http://127.0.0.1:8000", "m", "d", 0.0, 100, 1, "o.json")

    spec = build_guidellm_sweep_spec(
        target_url="http://127.0.0.1:8000/v1",
        model_id="gemma-4-31b-fp8",
        dataset_path="/tmp/trace.jsonl",
        rates_rps=[28, 12, 6],
        max_requests_per_rate=1200,
        slo_ttft_p95_ms=500.0,
        slo_itl_p95_ms=25.0,
        seed=41001,
    )
    assert spec["rates_rps"] == [6.0, 12.0, 28.0]
    assert spec["rate_type"] == "poisson"
    assert spec["separate_cold_warm_prefix"] is True


# --- 5. End-to-End Lab 41.1 Output Verification Tests ---


def test_lab_summary_json_exists_and_matches_saffron_case_invariants():
    assert SUMMARY_PATH.exists(), "Run labs/ch41/run_ch41.py before running tests."
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 41
    assert data["consolidated_chapter"] == "22.4"

    # Saffron C=128 fails 500 ms TTFT SLO by ~4.2x while 28 req/s sustains 99.6% goodput
    c128 = [r for r in data["section_a_coordinated_omission"]["closed_loop_saturation_sweep"] if r["concurrency"] == 128][0]
    assert 4.0 <= c128["ttft_slo_ratio"] <= 4.5
    assert c128["goodput_pct"] == 0.0

    env = data["section_b_goodput_envelope"]["envelope"]
    assert env["max_passing_offered_rps"] == 28.0
    assert env["goodput_pct_at_max"] >= 99.5
    assert env["p95_ttft_ms_at_max"] <= 500.0
    assert env["p95_itl_ms_at_max"] <= 25.0


def test_lab_summary_co_warmup_prefix_and_aldermoor_invariants():
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    # Coordinated omission underreports p99 by > 5x
    assert data["section_a_coordinated_omission"]["stall_experiment"]["p99_underreporting_factor"] > 5.0

    # MSER-5 removes cold-start bias
    wu = data["section_c_warmup_detection"]["warmup_result"]
    assert wu["recommended_exclude"] > 0
    assert wu["full_untrimmed_p95_ms"] > wu["steady_p95_ms"]

    # Prefix contamination and 100/100 inflate capacity significantly
    inf = data["section_d_workload_prefix_cache"]["inflation_ratios"]
    assert inf["contaminated_vs_cold"] > 2.0
    assert inf["fixed_100_100_vs_prod"] > 1.5

    # Provenance gates
    sec_f = data["section_f_provenance_and_aldermoor"]
    assert sec_f["saffron_gate"]["passed"] is True
    assert sec_f["aldermoor_gate"]["passed"] is True
    assert sec_f["aldermoor_reproducibility_pass"] is True
    assert sec_f["defective_report_gate"]["passed"] is False
