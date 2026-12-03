"""Pytest suite for Unit 68: Fallback, degradation and multi-provider failover.

Covers:
- Failure taxonomy classification (7 failure classes, precedence rules)
- Sliding-window circuit breaker state transitions, silent semantic trips,
  exponential cooldown backoff, Half-Open probe gating, and binomial false-trip math
- Exact analytical retry-storm amplification, nested multi-layer retries,
  GPU thrashing metastability, backoff schedules, and sliding-window retry budgets
- Priority load shedding, quality-tier step-down, hard egress/sovereignty enforcement,
  emergency spend circuit caps, degradation economics, and all 3 running cases
- End-to-end Lab M/P execution and runs/ch68/summary.json schema verification
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from labs.ch68.run_ch68 import RUN_DIR, run_lab_ch68
from shlh.failover.breaker import (
    BreakerConfig,
    BreakerState,
    FailureClass,
    OutcomeEvent,
    SlidingWindowCircuitBreaker,
    binomial_false_trip_probability,
    classify_inference_failure,
)
from shlh.failover.degradation import (
    EgressPolicy,
    EmergencySpendGuard,
    EndpointSpec,
    FailoverController,
    PriorityLoadShedder,
    PriorityTier,
    QualityTier,
    SpendCapConfig,
    WorkloadDemand,
    compute_degradation_economics,
    run_aldermoor_airgap_scenario,
    run_nilgiri_reboot_scenario,
    run_saffron_surge_failover_scenario,
)
from shlh.failover.retry import (
    BackoffStrategy,
    RetryBudget,
    RetryBudgetConfig,
    compute_backoff_ms,
    fixed_point_retry_amplification,
    nested_retry_effective_attempts,
    simulate_retry_storm,
)


# ---------------------------------------------------------------------------
# 1. Failure taxonomy & circuit breaker tests (Tests 1-9)
# ---------------------------------------------------------------------------

def test_failure_taxonomy_precedence_and_silent_semantic() -> None:
    """Verify distinct classification of all 7 canonical inference failure classes."""
    assert classify_inference_failure(OutcomeEvent(0.0, 0, 100.0, network_error=True)) == FailureClass.REGIONAL_NETWORK_PARTITION
    assert classify_inference_failure(OutcomeEvent(0.0, 507, 50.0, oom_flag=True)) == FailureClass.GPU_OOM_STORM
    assert classify_inference_failure(OutcomeEvent(0.0, 200, 12_000.0, max_tbt_ms=4_500.0)) == FailureClass.ENGINE_HANG
    assert classify_inference_failure(OutcomeEvent(0.0, 503, 20.0, queue_depth=80)) == FailureClass.QUEUE_SATURATION
    assert classify_inference_failure(OutcomeEvent(0.0, 502, 30.0, queue_depth=2)) == FailureClass.HTTP_5XX_SPIKE
    assert classify_inference_failure(OutcomeEvent(0.0, 200, 700.0, schema_valid=False)) == FailureClass.SILENT_SEMANTIC_DEGRADATION
    assert classify_inference_failure(OutcomeEvent(0.0, 200, 700.0, schema_valid=True)) == FailureClass.HEALTHY


def test_breaker_config_validation() -> None:
    """Invalid circuit breaker thresholds must raise ValueError."""
    with pytest.raises(ValueError):
        BreakerConfig(window_s=0.0)
    with pytest.raises(ValueError):
        BreakerConfig(error_rate_threshold=1.5)
    with pytest.raises(ValueError):
        BreakerConfig(half_open_max_probes=3, half_open_success_required=4)


def test_breaker_trips_on_silent_semantic_degradation_despite_http_200() -> None:
    """HTTP 200 OK responses with >= 8% schema failure must trip the breaker."""
    brk = SlidingWindowCircuitBreaker(
        "semantic_test",
        BreakerConfig(min_samples=20, schema_fail_rate_threshold=0.08),
    )
    for i in range(20):
        brk.record(OutcomeEvent(float(i), 200, 800.0, schema_valid=(i not in (5, 15))))
    # 2/20 = 10% >= 8%
    assert brk.state == BreakerState.OPEN
    assert brk.snapshot(20.0).last_trip_reason is not None
    assert "schema_fail_rate" in brk.snapshot(20.0).last_trip_reason


def test_breaker_fast_trips_on_consecutive_hangs_below_min_samples() -> None:
    """3 consecutive engine hangs trip OPEN immediately without waiting for min_samples=20."""
    brk = SlidingWindowCircuitBreaker("hang_test", BreakerConfig(min_samples=20, consecutive_hang_threshold=3))
    for i in range(3):
        brk.record(OutcomeEvent(float(i), 200, 11_000.0, ttft_ms=11_000.0))
    assert brk.state == BreakerState.OPEN
    assert not brk.allow_request(5.0)


def test_breaker_trips_on_p95_latency_breach() -> None:
    """Elevated p95 latency trips the breaker even with 0% HTTP errors and valid schema."""
    brk = SlidingWindowCircuitBreaker(
        "lat_test",
        BreakerConfig(min_samples=20, p95_latency_threshold_ms=3_500.0),
    )
    for i in range(20):
        lat = 4_200.0 if i >= 18 else 600.0
        brk.record(OutcomeEvent(float(i), 200, lat, schema_valid=True))
    assert brk.state == BreakerState.OPEN
    assert "p95_latency_ms" in (brk.snapshot(20.0).last_trip_reason or "")


def test_breaker_exponential_cooldown_and_half_open_probe_gating() -> None:
    """Verify OPEN -> HALF_OPEN -> OPEN doubles cooldown, and HALF_OPEN caps concurrent probes."""
    brk = SlidingWindowCircuitBreaker(
        "lifecycle",
        BreakerConfig(
            min_samples=5,
            error_rate_threshold=0.40,
            cooldown_base_s=30.0,
            cooldown_max_s=120.0,
            half_open_max_probes=3,
            half_open_success_required=3,
        ),
    )
    for i in range(5):
        brk.record(OutcomeEvent(float(i), 503 if i >= 3 else 200, 100.0))
    assert brk.state == BreakerState.OPEN
    assert brk.current_cooldown_s == 30.0
    assert not brk.allow_request(33.9)
    assert brk.allow_request(34.0)  # probe 1
    assert brk.state == BreakerState.HALF_OPEN
    assert brk.allow_request(34.1)  # probe 2
    assert brk.allow_request(34.2)  # probe 3
    assert not brk.allow_request(34.3)  # 4th probe rejected by half_open_max_probes=3

    # One probe fails with OOM -> re-opens with doubled cooldown 60s
    brk.record(OutcomeEvent(34.5, 507, 200.0, oom_flag=True))
    assert brk.state == BreakerState.OPEN
    assert brk.current_cooldown_s == 60.0
    assert not brk.allow_request(94.0)
    assert brk.allow_request(94.6)  # enters HALF_OPEN after 60s
    for k in range(3):
        if k > 0:
            assert brk.allow_request(95.0 + k)
        brk.record(OutcomeEvent(95.0 + k + 0.1, 200, 500.0, schema_valid=True))
    assert brk.state == BreakerState.CLOSED


def test_breaker_sliding_window_eviction() -> None:
    """Old errors outside window_s must be evicted and not trigger a trip."""
    brk = SlidingWindowCircuitBreaker("evict", BreakerConfig(window_s=10.0, min_samples=10, error_rate_threshold=0.20))
    for i in range(5):
        brk.record(OutcomeEvent(float(i), 500, 100.0))
    # Jump past window_s=10
    for i in range(10):
        brk.record(OutcomeEvent(20.0 + i * 0.5, 200, 500.0))
    assert brk.state == BreakerState.CLOSED
    assert brk.snapshot(25.0).error_rate == 0.0


def test_binomial_false_trip_probability_exact_and_monotone() -> None:
    """Verify exact binomial math and monotonicity as min_samples increases."""
    # For n=10, p0=0.01, theta=0.20 -> k_min=2: 1 - (0.99^10 + 10*0.01*0.99^9)
    expected = 1.0 - (0.99**10 + 10 * 0.01 * (0.99**9))
    got = binomial_false_trip_probability(10, 0.01, 0.20)
    assert math.isclose(got, expected, rel_tol=1e-9)
    p20 = binomial_false_trip_probability(20, 0.01, 0.20)
    p50 = binomial_false_trip_probability(50, 0.01, 0.20)
    assert got > p20 > p50
    assert p20 < 1e-4  # 20 samples keeps 1% baseline false trip well below 0.01%


# ---------------------------------------------------------------------------
# 2. Retry amplification, backoff & retry budget tests (Tests 9-16)
# ---------------------------------------------------------------------------

def test_exact_closed_form_retry_amplification_theorem() -> None:
    """Verify closed-form p* = (1 - 1/rho_0)^(1/(R+1)) and 20% overload -> >5x load at R=8."""
    res = fixed_point_retry_amplification(1.20, max_retries=8, thrash_penalty_alpha=0.0)
    p_expected = (1.0 - 1.0 / 1.20) ** (1.0 / 9.0)
    rho_expected = 1.0 / (1.0 - p_expected)
    assert math.isclose(res["attempt_failure_prob"], p_expected, rel_tol=1e-9)
    assert math.isclose(res["rho_eff"], rho_expected, rel_tol=1e-9)
    assert res["rho_eff"] > 5.5  # 20% overload with R_eff=8 drives >5.5x capacity load!


def test_nested_retry_layer_multiplication() -> None:
    """Two layers of 2 retries each yield 9 total attempts (8 effective retries)."""
    assert nested_retry_effective_attempts([2, 2]) == (9, 8)
    assert nested_retry_effective_attempts([3, 2]) == (12, 11)
    assert nested_retry_effective_attempts([0, 0]) == (1, 0)


def test_gpu_thrashing_amplifies_20pct_overload_into_5x_storm() -> None:
    """With GPU thrashing (alpha=0.25), R=4 drives 4.87x load and R=5 crosses 5.8x load."""
    pure = fixed_point_retry_amplification(1.20, max_retries=4, thrash_penalty_alpha=0.0)
    thrash_r4 = fixed_point_retry_amplification(1.20, max_retries=4, thrash_penalty_alpha=0.25)
    thrash_r5 = fixed_point_retry_amplification(1.20, max_retries=5, thrash_penalty_alpha=0.25)
    assert thrash_r4["rho_eff"] > pure["rho_eff"]
    assert thrash_r4["rho_eff"] > 4.8
    assert thrash_r5["rho_eff"] > 5.5
    assert thrash_r4["goodput_ratio_of_capacity"] < 0.55  # severe goodput collapse


def test_retry_budget_strictly_bounds_amplification() -> None:
    """A 10% retry budget caps effective load at <= 1.10 * rho_0 regardless of R."""
    bounded = fixed_point_retry_amplification(
        1.20, max_retries=8, thrash_penalty_alpha=0.25, retry_budget_fraction=0.10
    )
    assert bounded["amplification_factor"] <= 1.10 + 1e-6
    assert bounded["rho_eff"] <= 1.32 + 1e-6
    assert bounded["goodput_ratio_of_capacity"] > 0.90


def test_backoff_strategies_bounds_and_determinism() -> None:
    """Verify backoff delay bounds across all 5 strategies."""
    assert compute_backoff_ms(BackoffStrategy.IMMEDIATE, 3) == 0.0
    assert compute_backoff_ms(BackoffStrategy.FIXED, 3, base_ms=250.0) == 250.0
    assert compute_backoff_ms(BackoffStrategy.EXPONENTIAL_NO_JITTER, 4, base_ms=200.0, cap_ms=10_000.0) == 1_600.0
    rng = random.Random(42)
    fj = compute_backoff_ms(BackoffStrategy.FULL_JITTER, 3, base_ms=200.0, cap_ms=10_000.0, rng=rng)
    assert 0.0 <= fj <= 800.0
    dj = compute_backoff_ms(BackoffStrategy.DECORRELATED_JITTER, 2, base_ms=200.0, cap_ms=5_000.0, prev_sleep_ms=400.0, rng=rng)
    assert 200.0 <= dj <= 1_200.0


def test_sliding_window_retry_budget_enforcement() -> None:
    """RetryBudget enforces 10% ratio and evicts expired timestamps."""
    rb = RetryBudget(RetryBudgetConfig(window_s=10.0, max_retry_ratio=0.10, min_retries_per_window=2))
    for i in range(50):
        rb.record_primary(float(i) * 0.1)  # 50 primaries in [0, 5s] -> allowance = 5
    granted = sum(1 for _ in range(10) if rb.try_consume_retry(5.0))
    assert granted == 5
    assert rb.utilisation(5.0)["retry_ratio"] == pytest.approx(0.10)
    # After window expires (t=20), new primaries reset budget
    for i in range(20):
        rb.record_primary(20.0)
    assert rb.try_consume_retry(20.1)


def test_retry_storm_simulation_contrasts_naive_vs_budgeted() -> None:
    """Decorrelated jitter + 10% budget achieves higher shock goodput and faster recovery than naive retries."""
    naive = simulate_retry_storm(
        label="naive",
        strategy=BackoffStrategy.IMMEDIATE,
        max_retries=8,
        retry_budget_ratio=None,
        seed=20261203,
    )
    budgeted = simulate_retry_storm(
        label="budgeted",
        strategy=BackoffStrategy.DECORRELATED_JITTER,
        max_retries=3,
        retry_budget_ratio=0.10,
        seed=20261203,
    )
    assert naive.peak_amplification_vs_primary > 4.0
    assert budgeted.peak_amplification_vs_primary <= 1.50
    shock_mean_amp = sum(budgeted.offered_rps[30:75]) / sum(budgeted.primary_rps[30:75])
    assert shock_mean_amp <= 1.12
    assert budgeted.shock_mean_goodput_rps > naive.shock_mean_goodput_rps
    assert not budgeted.metastable_collapse
    assert budgeted.recovery_time_s <= 5.0


# ---------------------------------------------------------------------------
# 3. Egress policy, spend cap, shedding & running cases (Tests 16-24)
# ---------------------------------------------------------------------------

def test_egress_policy_blocks_airgap_and_us_compulsion() -> None:
    """EgressPolicy must fail closed on external air-gap calls and US compulsion."""
    airgap = EgressPolicy("airgap", allow_external_failover=False, allowed_regions=frozenset({"AIRGAP_LEIPZIG"}))
    eu_only = EgressPolicy(
        "eu_only",
        allow_external_failover=True,
        allowed_regions=frozenset({"EU"}),
        forbidden_compulsion_jurisdictions=frozenset({"US"}),
    )
    us_ep = EndpointSpec("us_ep", "p", "m", QualityTier.LARGE, True, "EU", frozenset({"EU", "US"}), True, True, 10.0, 1.0, 2.0, 0.96, 1000.0)
    eu_ep = EndpointSpec("eu_ep", "p", "m", QualityTier.LARGE, True, "EU", frozenset({"EU"}), True, True, 10.0, 1.0, 2.0, 0.96, 1000.0)

    assert not airgap.evaluate(eu_ep)[0]
    assert not eu_only.evaluate(us_ep)[0]
    assert eu_only.evaluate(eu_ep)[0]


def test_emergency_spend_guard_soft_alert_and_hard_cap() -> None:
    """SpendGuard reserves remaining budget for T0 above 70% soft alert and blocks all at 100%."""
    guard = EmergencySpendGuard(SpendCapConfig(max_hourly_usd=100.0, max_incident_usd=200.0, soft_alert_fraction=0.70))
    guard.commit_spend(0.0, 72.0)  # 72% of hourly cap -> in soft alert band
    ok_t1, r_t1 = guard.can_spend(10.0, 1.0, PriorityTier.T1_NEAR_REALTIME)
    ok_t0, _ = guard.can_spend(10.0, 1.0, PriorityTier.T0_INTERACTIVE)
    assert not ok_t1 and "soft_cap" in r_t1
    assert ok_t0
    # Push over hourly cap
    ok_over, r_over = guard.can_spend(10.0, 30.0, PriorityTier.T0_INTERACTIVE)
    assert not ok_over and "hourly_spend_cap_exceeded" in r_over
    assert guard.hard_cap_tripped


def test_failover_controller_respects_egress_breaker_and_spend() -> None:
    """FailoverController skips OPEN local breaker and non-compliant endpoints to pick valid fallback."""
    policy = EgressPolicy("eu", allow_external_failover=True, allowed_regions=frozenset({"EU"}), forbidden_compulsion_jurisdictions=frozenset({"US"}))
    local_ep = EndpointSpec("local", "priv", "m1", QualityTier.LARGE, False, "EU", frozenset({"EU"}), True, True, 10.0, 0.0, 0.0, 0.96, 800.0)
    us_ep = EndpointSpec("us_cloud", "us", "m2", QualityTier.LARGE, True, "EU", frozenset({"EU", "US"}), True, True, 50.0, 0.2, 0.6, 0.96, 1000.0)
    eu_ep = EndpointSpec("eu_cloud", "eu", "m3", QualityTier.MEDIUM, True, "EU", frozenset({"EU"}), True, True, 20.0, 0.8, 2.4, 0.95, 1400.0)

    b_local = SlidingWindowCircuitBreaker("local", BreakerConfig(consecutive_hang_threshold=1))
    b_local.record(OutcomeEvent(0.0, 0, 500.0, network_error=True))  # trips OPEN immediately

    ctrl = FailoverController(
        [local_ep, us_ep, eu_ep],
        {"local": b_local},
        policy,
        EmergencySpendGuard(SpendCapConfig(max_hourly_usd=50.0, max_incident_usd=100.0)),
    )
    selected, audit = ctrl.select_endpoint(now_s=1.0, tier=PriorityTier.T0_INTERACTIVE, input_tokens=1000, output_tokens=500)
    assert selected is not None and selected.endpoint_id == "eu_cloud"
    assert any("us_cloud:blocked_egress" in a for a in audit)


def test_degradation_economics_ranks_serverless_over_low_accuracy_small_for_triage() -> None:
    """Error cost (USD 3/notice) can outweigh token savings if a Small model loses 4 accuracy pts."""
    saff = run_saffron_surge_failover_scenario()
    econ = {row["endpoint_id"]: row for row in saff["triage_degradation_economics_10k_overflow"]}
    # Small loses 4 pts * USD 3 = USD 0.12/req -> USD 1,200 error cost on 10k notices!
    assert econ["local_small_gpt_oss_20b"]["total_incident_extra_error_usd"] == pytest.approx(1_200.0, abs=0.5)
    # Serverless gpt-oss-120b costs tiny tokens + 0.3 pts * USD 3 = USD 90 error -> far cheaper total!
    assert (
        econ["serverless_gpt_oss_120b_zr"]["total_incident_incremental_usd"]
        < econ["local_small_gpt_oss_20b"]["total_incident_incremental_usd"]
    )


def test_saffron_ledger_surge_preserves_t0_and_zero_eu_violations() -> None:
    """Saffron survives 2.2x surge + 1-node failure with 100% T0 survival and 0 EU egress violations."""
    res = run_saffron_surge_failover_scenario()
    plan = res["plan"]
    assert plan.t0_survival_fraction == 1.0
    assert plan.egress_violations == 0
    dec_by_name = {d.workload: d for d in plan.decisions}
    assert dec_by_name["staging_eval_replay"].shed_rps == pytest.approx(4.5)
    assert dec_by_name["meeting_summaries_batch"].deferred_queue_rps == pytest.approx(5.0)
    assert dec_by_name["eu_contract_review"].failover_external_rps == 0.0
    # Even under complete local outage, EU contracts never route to US-compulsion serverless endpoint
    eu_outage = res["eu_total_outage_plan"]
    assert eu_outage.decisions[0].failover_endpoint == "eu_sovereign_standby_gemma4_31b"
    assert eu_outage.egress_violations == 0


def test_aldermoor_airgap_zero_external_failover_and_queue_drain() -> None:
    """Aldermoor must send 0 external requests, protect 100% of T0 admissions, and compute exact drain."""
    res = run_aldermoor_airgap_scenario()
    plan = res["plan"]
    assert res["external_requests_sent"] == 0
    assert plan.total_external_failover_rps == 0.0
    assert plan.t0_survival_fraction == 1.0
    assert plan.egress_violations == 0
    assert res["t1_backlog_records"] > 0
    assert res["t1_drain_hours_with_t2_paused"] < res["full_drain_hours_normal_load"]


def test_nilgiri_deskside_reboot_seamless_serverless_failover_and_reclose() -> None:
    """Nilgiri fails over within 10s, stays far below USD 15 cap, and re-closes breaker after reboot."""
    res = run_nilgiri_reboot_scenario()
    assert res["user_visible_errors"] == 0
    assert res["detection_latency_s"] is not None and res["detection_latency_s"] <= 10.0
    assert res["serverless_served"] > 100
    assert res["breaker_reclosed_at_s"] is not None
    assert res["total_failover_spend_usd"] < 1.0  # pennies for 6-minute reboot!
    assert res["total_failover_spend_usd"] < res["spend_cap_usd"]


def test_lab_ch68_end_to_end_and_summary_json_schema() -> None:
    """Lab runner executes deterministically and writes valid runs/ch68/summary.json."""
    payload = run_lab_ch68()
    summary_path = Path(RUN_DIR) / "summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["unit"] == 68
    assert loaded["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_circuit_breaker",
        "section_b_retry_math",
        "section_c_retry_storm_sim",
        "section_d_saffron_ledger",
        "section_e_aldermoor_airgap",
        "section_f_nilgiri_reboot",
    ):
        assert key in loaded
        assert key in payload


def test_retry_validation_and_underload_identity() -> None:
    """Underload (rho_0 < 1, p0 = 0) produces zero retry amplification; invalid params raise."""
    under = fixed_point_retry_amplification(0.75, max_retries=4, intrinsic_error_rate=0.0)
    assert under["amplification_factor"] == pytest.approx(1.0, abs=1e-6)
    assert under["attempt_failure_prob"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        fixed_point_retry_amplification(0.0, max_retries=3)
    with pytest.raises(ValueError):
        compute_backoff_ms(BackoffStrategy.FULL_JITTER, attempt=0)


def test_priority_shedder_preserves_all_tiers_when_fleet_healthy() -> None:
    """When fleet utilisation < 0.80, no tier is shed, deferred, or spilled externally."""
    pol = EgressPolicy("ok", allow_external_failover=True, allowed_regions=frozenset({"IN"}))
    demands = [
        WorkloadDemand("t0", PriorityTier.T0_INTERACTIVE, 10.0, 1000, 200, 3.0, pol),
        WorkloadDemand("t1", PriorityTier.T1_NEAR_REALTIME, 10.0, 1000, 200, 0.5, pol),
        WorkloadDemand("t2", PriorityTier.T2_ASYNC_BATCH, 5.0, 2000, 300, 0.2, pol),
        WorkloadDemand("t3", PriorityTier.T3_STAGING_EVAL, 3.0, 2000, 300, 0.0, pol),
    ]
    plan = PriorityLoadShedder().allocate(
        scenario_name="healthy",
        demands=demands,
        nominal_local_capacity_rps=40.0,
        available_local_capacity_rps=40.0,
    )
    assert plan.utilization_before_shedding == pytest.approx(0.70)
    assert plan.total_shed_rps == 0.0
    assert plan.total_deferred_rps == 0.0
    assert plan.total_external_failover_rps == 0.0
    assert plan.total_admitted_local_rps == pytest.approx(28.0)


def test_spend_guard_zero_cap_and_negative_validation() -> None:
    """Zero spend cap always fail-closes external failover; negative inputs raise."""
    zguard = EmergencySpendGuard(SpendCapConfig(max_hourly_usd=0.0, max_incident_usd=0.0))
    ok, reason = zguard.can_spend(0.0, 0.01, PriorityTier.T0_INTERACTIVE)
    assert not ok and reason == "zero_spend_cap_configured"
    with pytest.raises(ValueError):
        SpendCapConfig(max_hourly_usd=-1.0, max_incident_usd=10.0)
    with pytest.raises(ValueError):
        zguard.commit_spend(0.0, -0.5)

