"""Rigorous test suite for Unit 96 (shlh.slosre and Lab P)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

from shlh.slosre import (
    BurnRateRule,
    DEFAULT_MWMBR_RULES,
    DEFAULT_PROMPT_BUCKETS,
    IncidentSignals,
    MinutePoint,
    RUNBOOK_CATALOGUE,
    RequestTelemetry,
    SLOPolicy,
    SYMPTOM_VS_CAUSE_AUDIT,
    budget_fraction_consumed,
    classify_prompt_bucket,
    compute_error_budget,
    compute_sli_snapshot,
    evaluate_mwmb_rules,
    generate_synthetic_traffic,
    is_available_event,
    is_eligible_for_availability,
    percentile,
    rolling_burn_rates,
    route_incident,
    simulate_alert_fatigue_precision_recall,
    small_sample_false_page_probability,
    theoretical_detection_minutes,
    theoretical_reset_minutes,
)

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_percentile_exact_and_bounds() -> None:
    assert percentile([], 95.0) == 0.0
    assert percentile([42.0], 99.0) == 42.0
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 0.0) == 10.0
    assert percentile(vals, 50.0) == 30.0
    assert percentile(vals, 100.0) == 50.0
    assert math.isclose(percentile(vals, 95.0), 48.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        percentile(vals, -1.0)
    with pytest.raises(ValueError):
        percentile(vals, 101.0)


def test_request_telemetry_validation_errors() -> None:
    with pytest.raises(ValueError):
        RequestTelemetry("r1", "w", -1, 0, 10, 200, True, "stop", 50.0, 20.0, 40.0)
    with pytest.raises(ValueError):
        RequestTelemetry("r2", "w", 100, 150, 10, 200, True, "stop", 50.0, 20.0, 40.0)
    with pytest.raises(ValueError):
        RequestTelemetry("r3", "w", 100, 50, 10, 200, True, "stop", -5.0, 20.0, 40.0)


def test_availability_stream_completion_and_status_rules() -> None:
    good_stop = RequestTelemetry("1", "triage", 500, 200, 30, 200, True, "stop", 90.0, 20.0, 50.0)
    good_len = RequestTelemetry("2", "triage", 500, 200, 30, 200, True, "length", 90.0, 20.0, 50.0)
    bad_trunc_200 = RequestTelemetry("3", "triage", 500, 200, 12, 200, False, "timeout", 90.0, 20.0, 3500.0)
    bad_err_200 = RequestTelemetry("4", "triage", 500, 200, 12, 200, True, "error", 90.0, 20.0, 50.0)
    bad_429 = RequestTelemetry("5", "triage", 500, 0, 0, 429, False, "error", 10.0, 0.0, 0.0)
    bad_503 = RequestTelemetry("6", "triage", 500, 0, 0, 503, False, "error", 10.0, 0.0, 0.0)
    client_400 = RequestTelemetry("7", "triage", 500, 0, 0, 400, False, "error", 5.0, 0.0, 0.0)
    cancelled = RequestTelemetry("8", "triage", 500, 200, 5, 200, False, "cancelled", 80.0, 20.0, 50.0)

    assert is_available_event(good_stop) is True
    assert is_available_event(good_len) is True
    assert is_available_event(bad_trunc_200) is False
    assert is_available_event(bad_err_200) is False
    assert is_available_event(bad_429) is False
    assert is_available_event(bad_503) is False

    assert is_eligible_for_availability(bad_429, exclude_client_4xx=True) is True
    assert is_eligible_for_availability(client_400, exclude_client_4xx=True) is False
    assert is_eligible_for_availability(cancelled, exclude_client_4xx=True) is False

    snap = compute_sli_snapshot(
        [good_stop, good_len, bad_trunc_200, bad_err_200, bad_429, bad_503, client_400, cancelled]
    )
    assert snap.eligible_availability_count == 6
    assert snap.available_count == 2
    assert snap.client_4xx_excluded_count == 2
    assert snap.incomplete_stream_200_count == 2
    assert math.isclose(snap.availability_sli, 2.0 / 6.0, rel_tol=1e-9)
    # Naive HTTP 200 check mistakenly counts bad_trunc_200 and bad_err_200 as good (4/6)
    assert math.isclose(snap.http_200_naive_sli, 4.0 / 6.0, rel_tol=1e-9)


def test_prompt_bucket_classification_boundaries() -> None:
    assert classify_prompt_bucket(0).name == "S_le_1k"
    assert classify_prompt_bucket(1024).name == "S_le_1k"
    assert classify_prompt_bucket(1025).name == "M_1k_4k"
    assert classify_prompt_bucket(4096).name == "M_1k_4k"
    assert classify_prompt_bucket(4097).name == "L_4k_16k"
    assert classify_prompt_bucket(16384).name == "L_4k_16k"
    assert classify_prompt_bucket(16385).name == "XL_16k_64k"
    assert classify_prompt_bucket(65536).name == "XL_16k_64k"
    # Prompts > 65,536 tokens fall into largest defined bucket rather than raising
    assert classify_prompt_bucket(128000).name == "XL_16k_64k"


def test_unstratified_ttft_simpsons_paradox_mix_shift() -> None:
    policy = SLOPolicy()
    base = generate_synthetic_traffic(
        n_requests=4000,
        seed=101,
        stratum_weights={"S_le_1k": 0.45, "M_1k_4k": 0.37, "L_4k_16k": 0.15, "XL_16k_64k": 0.03},
    )
    shifted = generate_synthetic_traffic(
        n_requests=4000,
        seed=102,
        stratum_weights={"S_le_1k": 0.35, "M_1k_4k": 0.32, "L_4k_16k": 0.15, "XL_16k_64k": 0.18},
    )
    snap_base = compute_sli_snapshot(base, policy)
    snap_shift = compute_sli_snapshot(shifted, policy)

    assert snap_base.unstratified_ttft_passes_p95 is True
    assert snap_base.stratified_ttft_all_buckets_pass_p95 is True
    # Mix shift breaks unstratified TTFT even though every stratum stays healthy!
    assert snap_shift.unstratified_ttft_passes_p95 is False
    assert snap_shift.stratified_ttft_all_buckets_pass_p95 is True


def test_unstratified_ttft_masks_short_prompt_regression() -> None:
    policy = SLOPolicy()
    reg = generate_synthetic_traffic(
        n_requests=4000,
        seed=202,
        stratum_weights={"S_le_1k": 0.54, "M_1k_4k": 0.38, "L_4k_16k": 0.075, "XL_16k_64k": 0.005},
        prefix_hit_rate_override=0.05,
        short_prompt_degradation_ms=360.0,
    )
    snap = compute_sli_snapshot(reg, policy)
    assert snap.unstratified_ttft_passes_p95 is True
    assert snap.stratified_ttft_all_buckets_pass_p95 is False
    s_bucket = next(b for b in snap.buckets if b.bucket_name == "S_le_1k")
    assert s_bucket.passes_p95 is False


def test_stall_gap_and_schema_validity_slis() -> None:
    reqs = [
        RequestTelemetry("1", "inv", 1500, 800, 100, 200, True, "stop", 150.0, 25.0, 150.0, True),
        RequestTelemetry("2", "inv", 1500, 800, 100, 200, True, "stop", 160.0, 26.0, 2400.0, True),
        RequestTelemetry("3", "inv", 1500, 800, 100, 200, True, "stop", 170.0, 24.0, 180.0, False),
        RequestTelemetry("4", "chat", 1500, 800, 100, 200, True, "stop", 180.0, 25.0, 200.0, None),
    ]
    snap = compute_sli_snapshot(reqs)
    assert snap.stall_count == 1
    assert math.isclose(snap.stall_free_sli, 0.75, rel_tol=1e-9)
    assert snap.stall_passes is False
    assert snap.schema_eligible_count == 3
    assert snap.schema_valid_count == 2
    assert math.isclose(snap.schema_validity_sli or 0.0, 2.0 / 3.0, rel_tol=1e-9)
    assert snap.schema_passes is False
    # Requests 1 and 4 pass all criteria (req 2 stalled, req 3 failed schema)
    assert snap.composite_good_count == 2


def test_error_budget_arithmetic_and_policy_thresholds() -> None:
    st_norm = compute_error_budget(bad_events=380, total_events=1_900_000, slo_target=0.999, window_days=30.0)
    assert math.isclose(st_norm.budget_minutes, 43.2, rel_tol=1e-9)
    assert math.isclose(st_norm.budget_events, 1900.0, rel_tol=1e-9)
    assert math.isclose(st_norm.consumed_fraction, 0.20, rel_tol=1e-9)
    assert st_norm.release_policy == "normal"

    st_caution = compute_error_budget(bad_events=1000, total_events=1_900_000, slo_target=0.999, window_days=30.0)
    assert st_caution.release_policy == "caution"

    st_freeze = compute_error_budget(bad_events=1520, total_events=1_900_000, slo_target=0.999, window_days=30.0)
    assert math.isclose(st_freeze.consumed_fraction, 0.80, rel_tol=1e-9)
    assert math.isclose(st_freeze.time_to_exhaustion_hours or 0.0, 900.0, rel_tol=1e-9)
    assert st_freeze.release_policy == "release_freeze"

    st_exh = compute_error_budget(bad_events=2100, total_events=1_900_000, slo_target=0.999, window_days=30.0)
    assert st_exh.release_policy == "exhausted"
    assert st_exh.remaining_events < 0


def test_error_budget_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_error_budget(10, 100, slo_target=1.0)
    with pytest.raises(ValueError):
        compute_error_budget(101, 100, slo_target=0.999)
    with pytest.raises(ValueError):
        compute_error_budget(10, 100, slo_target=0.999, window_days=0.0)


def test_small_sample_false_page_math() -> None:
    res = small_sample_false_page_probability(
        requests_in_window=20,
        baseline_error_rate=0.0005,
        slo_target=0.999,
        burn_rate_threshold=14.4,
    )
    assert res["min_bad_events_to_trigger"] == 1.0
    assert math.isclose(res["single_error_apparent_burn_rate"], 50.0, rel_tol=1e-9)
    expected_p = 1.0 - (1.0 - 0.0005) ** 20
    assert math.isclose(res["false_trigger_probability"], expected_p, rel_tol=1e-9)


def test_mwmb_budget_consumption_identities() -> None:
    # Standard Google SRE Workbook Ch. 5 rules over 30 days (43,200 minutes)
    r_fast, r_med, r_slow = DEFAULT_MWMBR_RULES
    assert math.isclose(budget_fraction_consumed(r_fast.burn_rate_threshold, r_fast.long_window_minutes, 30.0), 0.02, rel_tol=1e-9)
    assert math.isclose(budget_fraction_consumed(r_med.burn_rate_threshold, r_med.long_window_minutes, 30.0), 0.05, rel_tol=1e-9)
    assert math.isclose(budget_fraction_consumed(r_slow.burn_rate_threshold, r_slow.long_window_minutes, 30.0), 0.10, rel_tol=1e-9)


def test_theoretical_detection_and_reset_closed_forms() -> None:
    r_fast = DEFAULT_MWMBR_RULES[0]  # 14.4x, 5m/60m
    # 100% outage at 99.9% SLO -> detect = 60 * 0.0144 / 1.0 = 0.864 min
    assert math.isclose(theoretical_detection_minutes(r_fast, 0.999, 1.0) or 0.0, 0.864, rel_tol=1e-9)
    # 10% outage -> detect = 8.64 min
    assert math.isclose(theoretical_detection_minutes(r_fast, 0.999, 0.10) or 0.0, 8.64, rel_tol=1e-9)
    # 0.8% outage (< 1.44% threshold) -> never fires fast rule
    assert theoretical_detection_minutes(r_fast, 0.999, 0.008) is None
    # Reset ratio between single long window (60m) and multi-window short (5m) is exact 12x
    rst_short = theoretical_reset_minutes(r_fast, 0.999, 1.0, use_short_window=True) or 0.0
    rst_long = theoretical_reset_minutes(r_fast, 0.999, 1.0, use_short_window=False) or 0.0
    assert math.isclose(rst_short, 5.0 * (1.0 - 0.0144), rel_tol=1e-9)
    assert math.isclose(rst_long / rst_short, 12.0, rel_tol=1e-9)


def test_rolling_burn_rates_exact_prefix_sum() -> None:
    bad = [0, 0, 5, 5, 0, 0]
    tot = [100, 100, 100, 100, 100, 100]
    # 2-min window at 99.9% SLO (allowed err = 0.001):
    # idx 2: (0+5)/200 / 0.001 = 25.0
    # idx 3: (5+5)/200 / 0.001 = 50.0
    # idx 4: (5+0)/200 / 0.001 = 25.0
    # idx 5: (0+0)/200 / 0.001 = 0.0
    rates = rolling_burn_rates(bad, tot, window_minutes=2, slo_target=0.999)
    assert math.isclose(rates[2], 25.0, rel_tol=1e-9)
    assert math.isclose(rates[3], 50.0, rel_tol=1e-9)
    assert math.isclose(rates[4], 25.0, rel_tol=1e-9)
    assert math.isclose(rates[5], 0.0, rel_tol=1e-9)


def test_mwmb_ignores_transient_blip_and_clears_fast() -> None:
    # 180 minutes of 50 req/min: 2-min 6% blip at t=30..31, 20-min 20% outage at t=80..99
    pts = []
    for m in range(180):
        if 30 <= m <= 31:
            pts.append(MinutePoint(m, 50, 3))
        elif 80 <= m <= 99:
            pts.append(MinutePoint(m, 50, 10))
        else:
            pts.append(MinutePoint(m, 50, 0))
    fast_only = (DEFAULT_MWMBR_RULES[0],)
    res = evaluate_mwmb_rules(pts, slo_target=0.999, rules=fast_only, min_short_events=20)
    eps = res["page_episodes"]
    assert len(eps) == 1
    ep = eps[0]
    # Blip at t=30..31 must NOT fire; outage at t=80..99 fires within 5 min and resets within 5 min
    assert 80 <= ep.start_minute <= 86
    assert 100 <= ep.end_minute <= 105


def test_30d_simulation_mwmb_dominates_naive_strategies() -> None:
    sim = simulate_alert_fatigue_precision_recall(days=30, slo_target=0.999, seed=20261203)
    by_name = {s["strategy_name"]: s for s in sim["strategies"]}
    static = by_name["static_cause_based"]
    sw1h = by_name["single_window_1h_14.4x"]
    mwmb = by_name["mwmb_multi_window"]

    assert mwmb["page_precision"] == 1.0
    assert mwmb["page_recall"] == 1.0
    assert mwmb["false_positive_pages"] == 0
    assert static["false_positive_pages"] > 20
    assert mwmb["page_precision"] > static["page_precision"]
    assert mwmb["page_recall"] > sw1h["page_recall"]
    assert sim["fast_rule_only_metrics"]["mean_reset_minutes"] < 6.0
    assert sw1h["mean_reset_minutes"] > 45.0


def test_runbook_catalogue_completeness() -> None:
    expected_ids = {"RB-01", "RB-02", "RB-03", "RB-04", "RB-05", "RB-06"}
    assert set(RUNBOOK_CATALOGUE.keys()) == expected_ids
    for rb in RUNBOOK_CATALOGUE.values():
        assert len(rb.immediate_mitigation_steps) >= 3
        assert len(rb.diagnostic_commands) >= 2
        assert len(rb.verification_checks) >= 2
        assert rb.target_mttr_minutes > 0


@pytest.mark.parametrize(
    "signals,expected_rb",
    [
        (IncidentSignals("tpot_stall_burn", kv_cache_util_pct=95.0, preemptions_per_min=15.0, waiting_queue_depth=40), "RB-01"),
        (IncidentSignals("availability_5xx_burn", xid_errors=(48,), ecc_uncorrected_volatile=1), "RB-02"),
        (IncidentSignals("ttft_burn", prefix_cache_hit_rate=0.05, prefix_cache_baseline_hit_rate=0.65), "RB-03"),
        (IncidentSignals("availability_5xx_burn", pod_startup_seconds=310.0, weight_pull_mb_per_s=75.0), "RB-04"),
        (IncidentSignals("gateway_429_burn", http_429_rate=0.12, retry_amplification_ratio=3.2), "RB-05"),
        (IncidentSignals("pod_crash_loop", oom_killed_count_15m=3, cuda_graph_capture_failed=True), "RB-06"),
    ],
)
def test_deterministic_router_six_canonical_runbooks(signals: IncidentSignals, expected_rb: str) -> None:
    d1 = route_incident(signals)
    d2 = route_incident(signals)
    assert d1 == d2  # strict determinism
    assert d1.matched_runbook_id == expected_rb
    assert d1.confidence >= 0.85


def test_router_hardware_priority_on_compound_failure() -> None:
    # Xid 79 fault causing surviving nodes to experience KV preemption storm -> RB-02 MUST win primary
    sig = IncidentSignals(
        symptom="availability_5xx_burn",
        xid_errors=(79,),
        ecc_uncorrected_volatile=3,
        kv_cache_util_pct=96.0,
        preemptions_per_min=14.0,
        waiting_queue_depth=45,
    )
    dec = route_incident(sig)
    assert dec.matched_runbook_id == "RB-02"
    sec_ids = [rb for rb, _ in dec.secondary_candidates]
    assert "RB-01" in sec_ids


def test_symptom_vs_cause_audit_invariants() -> None:
    classes = {row["classification"] for row in SYMPTOM_VS_CAUSE_AUDIT}
    assert classes == {"symptom", "cause"}
    # No pure infrastructure utilisation cause should recommend direct paging
    for row in SYMPTOM_VS_CAUSE_AUDIT:
        if "utilisation" in row["signal"].lower():
            assert row["classification"] == "cause"
            assert "never page" in row["action"].lower()


def test_burn_rate_rule_validation() -> None:
    with pytest.raises(ValueError):
        BurnRateRule("bad", "urgent", 14.4, 60, 5, 2.0)
    with pytest.raises(ValueError):
        BurnRateRule("bad", "page", 14.4, 5, 60, 2.0)


def test_lab_p_cli_execution_and_summary_schema() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = CODE_ROOT
    proc = subprocess.run(
        [sys.executable, os.path.join(CODE_ROOT, "labs", "ch96", "run_ch96.py")],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    summary_path = os.path.join(CODE_ROOT, "runs", "ch96", "summary.json")
    assert os.path.exists(summary_path)
    with open(summary_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["unit"] == 96
    assert data["tier"] == "T0"
    assert "PASS" in data["status"]
    assert data["section_a_stratified_slo"]["quarter_end_xl_mix_shift"]["unstratified_ttft_passes_p95"] is False
    assert data["section_a_stratified_slo"]["quarter_end_xl_mix_shift"]["stratified_ttft_all_buckets_pass_p95"] is True
    assert data["section_a_stratified_slo"]["masked_short_prompt_regression"]["unstratified_ttft_passes_p95"] is True
    assert data["section_a_stratified_slo"]["masked_short_prompt_regression"]["stratified_ttft_all_buckets_pass_p95"] is False
    assert data["section_d_runbook_routing"]["routing_accuracy"] == 1.0
