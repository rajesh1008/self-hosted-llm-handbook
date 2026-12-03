"""Comprehensive test suite for Chapter 24: Characterising your workload.

Covers mathematical correctness, boundary and failure conditions, JSON schema
and PII-hygiene invariants, synthetic trace fidelity and determinism, running-
case reconciliation (Saffron Ledger, Nilgiri Labs, Aldermoor), and end-to-end
CPU lab execution.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.workload import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    WORKLOAD_PROFILE_SCHEMA_VERSION,
    DistributionSummary,
    SyntheticWorkloadGenerator,
    coding_session_tokens,
    compute_burstiness,
    hill_tail_index,
    json_schema,
    kingman_wait_s,
    kv_memory_pressure,
    load_profile,
    multiturn_resend_tokens,
    profile_aldermoor_batch,
    profile_fingerprint,
    profile_from_dict,
    profile_nilgiri_diffs,
    profile_saffron_ledger,
    profile_to_dict,
    retry_amplification,
    retry_storm_equilibrium,
    save_profile,
    simulate_micro_arrivals,
    spearman_rank_correlation,
    summarize_distribution,
    validate_fidelity,
    validate_profile_dict,
    weighted_quantile,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def test_weighted_quantile_uniform_and_skewed_weights() -> None:
    vals = np.array([10.0, 20.0, 30.0, 40.0])
    q_unif = weighted_quantile(vals, [0.5])
    assert abs(q_unif[0] - 25.0) < 1e-9

    # Heavily weighting 40.0 shifts the median toward 40.0
    q_skew = weighted_quantile(vals, [0.5], weights=[1.0, 1.0, 1.0, 97.0])
    assert q_skew[0] > 39.0


def test_weighted_quantile_error_boundaries() -> None:
    with pytest.raises(ValueError):
        weighted_quantile([], [0.5])
    with pytest.raises(ValueError):
        weighted_quantile([1.0, 2.0], [1.2])
    with pytest.raises(ValueError):
        weighted_quantile([1.0, 2.0], [0.5], weights=[1.0])
    with pytest.raises(ValueError):
        weighted_quantile([1.0, 2.0], [0.5], weights=[0.0, 0.0])


def test_lognormal_and_pareto_tail_diagnostics() -> None:
    rng = np.random.default_rng(12345)
    # Log-normal with mu=7.5, sigma=0.6 -> E[X] = exp(7.5 + 0.18) ≈ 2164.6
    ln_samples = np.exp(7.5 + 0.6 * rng.standard_normal(20_000))
    summary = summarize_distribution(ln_samples, family="lognormal")
    assert abs(summary.params["lognormal_mu"] - 7.5) < 0.03
    assert abs(summary.params["lognormal_sigma"] - 0.6) < 0.03
    assert summary.p50 < summary.mean < summary.p90 < summary.p95 < summary.p99

    # Heavier Pareto tail (alpha=2.2) must yield smaller Hill alpha than lighter Pareto (alpha=5.0)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=20_000)
    heavy = 100.0 / np.power(1.0 - u, 1.0 / 2.2)
    light = 100.0 / np.power(1.0 - u, 1.0 / 5.0)
    alpha_heavy = hill_tail_index(heavy, tail_fraction=0.10)
    alpha_light = hill_tail_index(light, tail_fraction=0.10)
    assert 1.9 < alpha_heavy < 2.6
    assert 4.4 < alpha_light < 5.7
    assert alpha_heavy < alpha_light


def test_burstiness_poisson_vs_bursty_vs_paced() -> None:
    rng = np.random.default_rng(4242)
    ts_poisson = simulate_micro_arrivals(mean_rps=5.0, duration_s=3600.0, target_fano=1.0, rng=rng)
    ts_bursty = simulate_micro_arrivals(mean_rps=5.0, duration_s=3600.0, target_fano=5.0, rng=rng)
    ts_paced = simulate_micro_arrivals(mean_rps=5.0, duration_s=3600.0, target_fano=0.2, rng=rng)

    b_p = compute_burstiness(ts_poisson, windows_s=(1.0, 10.0), horizon_s=3600.0)
    b_b = compute_burstiness(ts_bursty, windows_s=(1.0, 10.0), horizon_s=3600.0)
    b_d = compute_burstiness(ts_paced, windows_s=(1.0, 10.0), horizon_s=3600.0)

    assert 0.85 <= b_p["fano_1s"] <= 1.15
    assert 0.85 <= b_p["interarrival_cv2"] <= 1.15
    assert b_b["fano_1s"] > 3.5
    assert b_b["interarrival_cv2"] > 1.8
    assert b_d["fano_1s"] < 0.4
    assert b_d["interarrival_cv2"] < 0.2


def test_kingman_vut_closed_form_and_monotonicity() -> None:
    # Exact check: rho=0.75 -> rho/(1-rho)=3; (1+1)/2=1; E[S]=0.8 -> W_q = 2.4 s
    w = kingman_wait_s(rho=0.75, mean_service_s=0.80, ca2=1.0, cs2=1.0)
    assert abs(w - 2.4) < 1e-12

    # Higher burstiness strictly increases queueing wait
    w_burst = kingman_wait_s(rho=0.75, mean_service_s=0.80, ca2=3.0, cs2=1.0)
    assert abs(w_burst - 4.8) < 1e-12

    # Higher utilisation explodes wait time
    w_high_rho = kingman_wait_s(rho=0.90, mean_service_s=0.80, ca2=1.0, cs2=1.0)
    assert w_high_rho > 2.5 * w

    # Invalid utilisation raises ValueError
    with pytest.raises(ValueError):
        kingman_wait_s(rho=1.0, mean_service_s=0.80, ca2=1.0, cs2=1.0)
    with pytest.raises(ValueError):
        kingman_wait_s(rho=-0.1, mean_service_s=0.80, ca2=1.0, cs2=1.0)


def test_multiturn_resend_matches_chapter15_formula() -> None:
    # Chapter 15 exact check: S=6000, u=60, a=220, n=20 -> 174,400 total, 11,600 distinct
    res = multiturn_resend_tokens(system_tokens=6_000, user_tokens=60, assistant_tokens=220, turns=20)
    assert res["total_prompt_tokens"] == 174_400.0
    assert res["distinct_tokens"] == 11_600.0
    assert res["final_turn_prompt_tokens"] == 11_380.0
    assert abs(res["resend_amplification"] - 15.034) < 1e-3


def test_coding_session_tokens_exact_arithmetic() -> None:
    # Saffron coding_assistant: base=12000, per_step=1000, 18 steps, 80% history cache hit
    # Step s input = 12000 + s*1000. Sum_{s=1..18} = 18*12000 + 1000*18*19/2 = 216000 + 171000 = 387000
    # Prefix sum = 18*12000 + 1000*17*18/2 = 216000 + 153000 = 369000; cached = 0.8 * 369000 = 295200
    res = coding_session_tokens(base_tokens=12_000, per_step_tokens=1_000, steps=18, cache_hit_ratio=0.80)
    assert res["total_input_tokens"] == 387_000.0
    assert res["total_cached_tokens"] == 295_200.0
    assert res["total_uncached_tokens"] == 91_800.0
    assert res["final_step_input_tokens"] == 30_000.0
    assert abs(res["effective_prefix_hit_ratio"] - (295_200.0 / 387_000.0)) < 1e-4


def test_retry_amplification_and_storm_cascade() -> None:
    assert abs(retry_amplification(0.0, max_retries=3) - 1.0) < 1e-12
    assert abs(retry_amplification(1.0, max_retries=3) - 4.0) < 1e-12
    # p=0.5, max_retries=3 -> 1 + 0.5 + 0.25 + 0.125 = 1.875
    assert abs(retry_amplification(0.5, max_retries=3) - 1.875) < 1e-12

    storm = retry_storm_equilibrium(base_rps=11.5, capacity_rps=10.0, max_retries=3, baseline_fail_prob=0.06)
    assert storm["amplification_factor"] > 2.0
    assert storm["equilibrium_offered_rps"] > 25.0
    assert storm["goodput_rps"] <= 10.0


def test_kv_memory_pressure_binary_gib_vs_decimal_gb() -> None:
    # 1,000,000 tokens * 1 seq * 1,073.741824 B/tok = exact 1 GiB = 1.073741824 GB
    res = kv_memory_pressure(context_tokens=1_048_576, concurrency=1, bytes_per_token_kv=1_024)
    assert res["total_bytes"] == float(BYTES_PER_GIB)
    assert abs(res["total_gib"] - 1.0) < 1e-9
    assert abs(res["total_gb"] - (BYTES_PER_GIB / BYTES_PER_GB)) < 1e-4
    assert res["total_gb"] > res["total_gib"]


def test_spearman_rank_correlation_signs_and_bounds() -> None:
    x = np.arange(1, 101, dtype=float)
    assert abs(spearman_rank_correlation(x, x ** 2) - 0.99) < 1e-6  # clamped to 0.99
    assert abs(spearman_rank_correlation(x, -x) + 0.99) < 1e-6
    assert spearman_rank_correlation(x, np.ones_like(x)) == 0.0


def test_saffron_ledger_all_seven_workloads_reconcile_case_ledger() -> None:
    res = profile_saffron_ledger(seed=20261031)
    expected = {
        "invoice_extraction",
        "tax_notice_triage",
        "knowledge_assistant",
        "contract_review",
        "email_drafting",
        "meeting_summaries",
        "coding_assistant",
    }
    assert set(res["profiles"].keys()) == expected
    # Exact reconciliation with case-ledger.md & runs/ch01/summary.json (USD 68,376.50 / INR 61.54 lakh)
    assert abs(res["totals"]["grand_total_usd"] - 68_376.5) < 1.0
    assert abs(res["totals"]["audio_usd"] - 2_160.0) < 1e-6
    assert abs(res["totals"]["grand_total_inr_lakh"] - 61.54) < 0.05

    # Tax notice triage must exhibit ~2.2x month-end spike from day 25
    tnt = res["profiles"]["tax_notice_triage"]
    assert tnt.temporal.month_end_multiplier >= 2.0
    assert tnt.reasoning_tokens.mean > 600.0
    assert tnt.output_tokens.mean < 40.0

    # Contract review heavy tail: p99 > 2.5x mean
    cr = res["profiles"]["contract_review"]
    assert cr.input_tokens.p99_to_mean > 2.5
    assert cr.total_tokens.p99 > 100_000.0

    # Coding assistant high prefix reuse (~76% of total input tokens)
    ca = res["profiles"]["coding_assistant"]
    assert ca.session.is_multi_turn is True
    assert 0.70 <= ca.session.prefix_hit_ratio <= 0.82


def test_contrasting_cases_nilgiri_and_aldermoor() -> None:
    nilgiri = profile_nilgiri_diffs(seed=20261128)
    # Matches case-ledger.md Ch11: ~32.4% of requests exceed 4,096 tokens
    frac_over_4096 = nilgiri.provenance["fraction_total_over_4096_tokens"]
    assert 0.30 <= frac_over_4096 <= 0.35
    assert nilgiri.temporal.fano_1s > 2.0  # bursty developer pushes

    aldermoor = profile_aldermoor_batch(seed=20261129)
    assert aldermoor.input_tokens.family == "bimodal"
    assert aldermoor.temporal.fano_1s < 0.5  # smooth paced overnight batch queue
    assert abs(aldermoor.multipliers.eval_replay_ratio - 0.02) < 1e-9  # Ch14 2% nightly replay


def test_schema_roundtrip_save_load_and_fingerprint(tmp_path: Path) -> None:
    nilgiri = profile_nilgiri_diffs(seed=20261128)
    fp1 = profile_fingerprint(nilgiri)
    assert len(fp1) == 16

    out = tmp_path / "nilgiri_profile.json"
    fp_saved = save_profile(nilgiri, out)
    assert fp_saved == fp1

    reloaded = load_profile(out)
    assert profile_fingerprint(reloaded) == fp1
    assert reloaded.workload_id == nilgiri.workload_id
    assert reloaded.temporal.diurnal_24h == nilgiri.temporal.diurnal_24h

    # Ensure Draft 2020-12 JSON schema structure is intact
    schema_doc = json_schema()
    assert schema_doc["version"] == WORKLOAD_PROFILE_SCHEMA_VERSION
    assert "input_tokens" in schema_doc["properties"]


def test_schema_rejects_pii_and_corrupted_profiles() -> None:
    nilgiri = profile_nilgiri_diffs(seed=20261128)
    base = profile_to_dict(nilgiri)
    assert validate_profile_dict(base) == []

    # 1. Reject raw text flag
    bad_raw = json.loads(json.dumps(base))
    bad_raw["contains_raw_text"] = True
    assert any("contains_raw_text" in e for e in validate_profile_dict(bad_raw))

    # 2. Reject forbidden prompt_text key
    bad_key = json.loads(json.dumps(base))
    bad_key["prompt_text"] = "Confidential client PAN ABCDE1234F"
    assert any("forbidden" in e for e in validate_profile_dict(bad_key))

    # 3. Reject out-of-order quantiles (p95 > p99)
    bad_q = json.loads(json.dumps(base))
    bad_q["input_tokens"]["p95"] = bad_q["input_tokens"]["p99"] + 500.0
    assert any("quantiles out of order" in e for e in validate_profile_dict(bad_q))

    # 4. Reject invalid diurnal array length
    bad_diurnal = json.loads(json.dumps(base))
    bad_diurnal["temporal"]["diurnal_24h"] = [1.0] * 12
    assert any("24 hourly weights" in e for e in validate_profile_dict(bad_diurnal))

    # 5. profile_from_dict raises ValueError on invalid dict
    with pytest.raises(ValueError):
        profile_from_dict(bad_q)


def test_synthetic_generator_determinism_and_seed_sensitivity() -> None:
    saffron = profile_saffron_ledger(seed=20261031)
    prof = saffron["profiles"]["invoice_extraction"]

    t1 = SyntheticWorkloadGenerator(prof, seed=999).generate_trace(n_primary=500)
    t2 = SyntheticWorkloadGenerator(prof, seed=999).generate_trace(n_primary=500)
    t3 = SyntheticWorkloadGenerator(prof, seed=1000).generate_trace(n_primary=500)

    assert t1 == t2
    assert t1 != t3
    # Sorted non-decreasing arrival timestamps
    arrs = [r.arrival_s for r in t1]
    assert arrs == sorted(arrs)


def test_synthetic_generator_preserves_joint_distribution_and_extras() -> None:
    saffron = profile_saffron_ledger(seed=20261031)
    prof = saffron["profiles"]["knowledge_assistant"]
    trace = SyntheticWorkloadGenerator(prof, seed=2424).generate_trace(
        n_primary=3_000, include_extra_traffic=True
    )
    fid = validate_fidelity(prof, trace)
    assert fid["all_passed"] is True
    assert fid["checks"]["pii_clean"] is True
    # Guardrail + 12% eval replay => multiplier near 2.12
    assert 2.04 <= fid["empirical_call_multiplier"] <= 2.20
    purposes = {r.purpose for r in trace}
    assert {"primary", "guardrail", "evaluation"}.issubset(purposes)


def test_synthetic_generator_pareto_and_bimodal_families() -> None:
    aldermoor = profile_aldermoor_batch(seed=20261129)
    trace_bi = SyntheticWorkloadGenerator(aldermoor, seed=77).generate_trace(n_primary=3_000)
    fid_bi = validate_fidelity(aldermoor, trace_bi)
    assert fid_bi["all_passed"] is True

    # Build a synthetic Pareto profile from Aldermoor template and verify generator handles it cleanly
    d = profile_to_dict(aldermoor)
    d["workload_id"] = "pareto_long_tail_test"
    d["input_tokens"]["family"] = "pareto"
    d["input_tokens"]["params"]["hill_alpha"] = 2.4
    pareto_prof = profile_from_dict(d)
    trace_p = SyntheticWorkloadGenerator(pareto_prof, seed=88).generate_trace(n_primary=2_000)
    in_vals = np.array([r.input_tokens for r in trace_p if r.purpose == "primary"], dtype=float)
    assert np.quantile(in_vals, 0.99) > 3.0 * np.quantile(in_vals, 0.50)


def test_synthetic_generator_rejects_unscrubbed_profile() -> None:
    nilgiri = profile_nilgiri_diffs(seed=20261128)
    # Force an unscrubbed instance via object.__setattr__ on frozen dataclass to test runtime guard
    d = profile_to_dict(nilgiri)
    prof = profile_from_dict(d)
    object.__setattr__(prof, "contains_raw_text", True)
    with pytest.raises(ValueError, match="PII-scrubbed"):
        SyntheticWorkloadGenerator(prof, seed=1)


def test_lab_runner_cli_and_summary_json_invariants() -> None:
    runner = CODE_ROOT / "labs" / "ch24" / "run_ch24.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab runner failed:\n{proc.stderr}\n{proc.stdout}"

    summary_path = CODE_ROOT / "runs" / "ch24" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 24
    assert data["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert len(data["profiles"]) == 9
    assert all(v["valid"] for v in data["schema_validation"].values())
    assert all(v["all_passed"] and v["deterministic_reproducible"] for v in data["synthetic_fidelity"].values())
    # Verify Worked Problem 24.1 Gemma 4 31B H100 fallback concurrency drop: 15 (mean) -> 8 (p95) -> 6 (p99)
    gemma = data["worked_problems"]["problem_24_1_kv_sizing"]["gemma31b_h100_eu_fallback"]
    assert gemma["at_mean"]["max_conc_in_41_3_gb"] == 15
    assert gemma["at_p95"]["max_conc_in_41_3_gb"] == 8
    assert gemma["at_p99"]["max_conc_in_41_3_gb"] == 6
