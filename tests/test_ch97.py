"""Rigorous test suite for Unit 97 (Safe rollouts and rollbacks — Decision Framework 12)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.rollouts.bluegreen import (
    GB_BYTES,
    GIB_BYTES,
    ModelPoolSpec,
    compare_cutover_strategies,
    compute_cold_start_breakdown,
    compute_drain_window,
)
from shlh.rollouts.gates import (
    Gate1Evidence,
    Gate2Evidence,
    Gate3StageEvidence,
    Gate4Evidence,
    GatePolicy,
    ReleaseArtifact,
    RolloutState,
    RolloutStateMachine,
    assess_change_surface,
)
from shlh.rollouts.msprt import (
    CanaryControllerConfig,
    CanaryObservation,
    CanaryRollbackController,
    SessionStickyRouter,
    beta_binomial_evalue,
    gaussian_msprt_evalue,
    one_sided_gaussian_msprt_evalue,
    simulate_canary_stream,
    simulate_peeking_inflation,
)
from shlh.rollouts.shadow import (
    evaluate_shadow_run,
    generate_synthetic_shadow_observations,
    has_stop_token_leak,
    jensen_shannon_divergence_bits,
    percentile,
    simulate_shadow_teeing,
    token_jaccard,
)


def _sample_artifacts():
    incumbent = ReleaseArtifact(
        release_id="rel-v1",
        model_alias="saffron/triage:prod",
        base_weights_sha256="w_sha_1",
        quantisation_spec="bf16",
        adapter_sha256="lora_1",
        chat_template_sha256="tmpl_1",
        generation_profile_id="prof_1",
        engine_version="vllm-0.11.0",
        cuda_runtime_version="cuda-12.8",
        cache_epoch=4,
        kv_bytes_per_token=131_072,
        weights_gib=64.0,
    )
    candidate = ReleaseArtifact(
        release_id="rel-v2",
        model_alias="saffron/triage:prod",
        base_weights_sha256="w_sha_1",
        quantisation_spec="fp8",
        adapter_sha256="lora_2",
        chat_template_sha256="tmpl_1",
        generation_profile_id="prof_1",
        engine_version="vllm-0.12.0",
        cuda_runtime_version="cuda-12.9",
        cache_epoch=4,
        kv_bytes_per_token=65_536,
        weights_gib=34.5,
    )
    return incumbent, candidate


def test_change_surface_assessment_detects_silent_risks():
    inc, cand = _sample_artifacts()
    a = assess_change_surface(inc, cand)
    assert set(a.changed_surfaces) == {"quantisation", "lora_adapter", "engine_version", "cuda_runtime"}
    assert a.semantic_drift_risk is True
    assert a.structural_schema_risk is True
    assert a.prefix_cache_invalidated is True
    assert a.kv_footprint_delta_pct == pytest.approx(-50.0)
    assert a.weights_delta_gib == pytest.approx(-29.5)
    assert a.recommended_cache_epoch == 5


def test_identical_artifacts_do_not_invalidate_prefix_cache():
    inc, _ = _sample_artifacts()
    a = assess_change_surface(inc, inc)
    assert a.changed_surfaces == ()
    assert a.prefix_cache_invalidated is False
    assert a.recommended_cache_epoch == inc.cache_epoch
    assert a.requires_full_gate1_to_4 is False


def test_gaussian_msprt_closed_form_and_worked_problem_97_1():
    # Exact hand check for n=80, mean_diff=-0.035, sigma=0.08, tau=0.03
    sigma2 = 0.08 ** 2
    tau2 = 0.03 ** 2
    n = 80
    delta = -0.035
    denom = sigma2 + n * tau2
    expected = math.sqrt(sigma2 / denom) * math.exp((n * n * tau2 * delta * delta) / (2.0 * sigma2 * denom))
    got = gaussian_msprt_evalue(delta, n, sigma2, tau2)
    assert got == pytest.approx(expected, rel=1e-9)
    assert got == pytest.approx(323.270, rel=1e-3)

    one_sided_harm = one_sided_gaussian_msprt_evalue(delta, n, sigma2, tau2, harm_direction="lower")
    one_sided_wrong_dir = one_sided_gaussian_msprt_evalue(delta, n, sigma2, tau2, harm_direction="higher")
    assert one_sided_harm > got * 1.99
    assert one_sided_harm == pytest.approx(646.482, rel=1e-3)
    assert one_sided_wrong_dir < 1.0


def test_gaussian_msprt_boundary_and_validation():
    assert gaussian_msprt_evalue(0.5, 0, 1.0, 0.25) == 1.0
    assert gaussian_msprt_evalue(0.0, 100, 1.0, 0.25) < 1.0
    with pytest.raises(ValueError):
        gaussian_msprt_evalue(0.1, 10, 0.0, 0.1)
    with pytest.raises(ValueError):
        one_sided_gaussian_msprt_evalue(0.1, 10, 1.0, 0.1, harm_direction="sideways")


def test_beta_binomial_evalue_exactness_and_validation():
    # k=9, n=300, p0=0.005, Beta(1.5, 30.0)
    ev = beta_binomial_evalue(9, 300, 0.005, prior_alpha=1.5, prior_beta=30.0)
    assert ev == pytest.approx(1929.769, rel=1e-3)
    # No failures at all yields e-value near or below 1
    ev_zero = beta_binomial_evalue(0, 300, 0.005, prior_alpha=1.5, prior_beta=30.0)
    assert ev_zero < 2.0
    # Monotonic increase when failures jump
    assert beta_binomial_evalue(12, 300, 0.005) > beta_binomial_evalue(9, 300, 0.005)
    with pytest.raises(ValueError):
        beta_binomial_evalue(5, 10, 0.0)
    with pytest.raises(ValueError):
        beta_binomial_evalue(11, 10, 0.05)


def test_peeking_inflation_demonstration_holds_msprt_under_alpha():
    res = simulate_peeking_inflation(
        trials=400,
        horizon_n=1_000,
        peek_interval=10,
        nominal_alpha=0.05,
        sigma=1.0,
        tau=0.3,
        seed=42,
    )
    assert res.naive_z_fpr > 0.25
    assert res.msprt_fpr <= res.nominal_alpha


def test_session_sticky_router_is_strictly_monotonic():
    router = SessionStickyRouter("rollout-test-epoch1")
    sessions = [f"user-sess-{i}" for i in range(5_000)]
    monotonic, shares = router.verify_monotonicity(sessions)
    assert monotonic is True
    assert 0.005 <= shares["1%"] <= 0.015
    assert 0.04 <= shares["5%"] <= 0.06
    assert 0.23 <= shares["25%"] <= 0.27
    assert 0.48 <= shares["50%"] <= 0.52
    assert shares["100%"] == 1.0
    with pytest.raises(ValueError):
        router.route("user-sess-1", 105.0)


@pytest.mark.parametrize(
    ("fault_mode", "expected_reason"),
    [
        ("error_5xx", "error_5xx_circuit_breaker"),
        ("ttft_burn", "ttft_latency"),
        ("schema_spike", "schema_violation"),
        ("judge_drop", "judge_drop"),
        ("refusal_jump", "refusal_jump"),
    ],
)
def test_canary_controller_detects_all_five_fault_classes(fault_mode, expected_reason):
    out = simulate_canary_stream(n_requests=1_200, fault_mode=fault_mode, seed=20261203)
    assert out["rolled_back"] is True
    assert out["rollback_reason"] == expected_reason
    assert out["rollback_at_n"] is not None
    assert out["rollback_at_n"] <= 400


def test_canary_controller_does_not_false_rollback_healthy_stream():
    out = simulate_canary_stream(n_requests=1_200, fault_mode="healthy", seed=20261203)
    assert out["rolled_back"] is False
    assert out["rollback_reason"] is None
    assert out["requests_evaluated"] == 1_200


def test_shadow_teeing_isolates_primary_latency_even_under_overload():
    sized = simulate_shadow_teeing(shadow_workers=12, queue_capacity=32, seed=20261203)
    overloaded = simulate_shadow_teeing(shadow_workers=8, queue_capacity=32, seed=20261203)
    assert sized.async_primary_overhead_p99_ms < 2.0
    assert sized.coupled_primary_overhead_p99_ms > 1_000.0
    assert sized.async_shadow_drop_rate == 0.0
    assert overloaded.async_primary_overhead_p99_ms < 2.0
    assert overloaded.async_shadow_drop_rate > 0.15


def test_shadow_diff_scorer_catches_stop_leak_and_schema_drift():
    healthy = evaluate_shadow_run(generate_synthetic_shadow_observations(500, "healthy", seed=1))
    leak = evaluate_shadow_run(generate_synthetic_shadow_observations(500, "stop_token_leak", seed=2))
    drift = evaluate_shadow_run(generate_synthetic_shadow_observations(500, "silent_schema_drift", seed=3))

    assert healthy.stop_token_leak_rate == 0.0
    assert healthy.schema_violation_delta < 0.01
    assert leak.stop_token_leak_rate > 0.05
    assert leak.mean_length_ratio > 1.15
    assert leak.length_jsd_bits > 0.01
    assert drift.schema_violation_delta > 0.015
    assert drift.decision_field_agreement_rate < 0.96


def test_shadow_helper_functions_math_and_bounds():
    assert has_stop_token_leak("answer text <|im_end|>") is True
    assert has_stop_token_leak("clean json response") is False
    assert token_jaccard("GST notice 42", "gst notice 42") == 1.0
    assert token_jaccard("alpha beta", "gamma delta") == 0.0
    assert jensen_shannon_divergence_bits([10, 20, 30], [10, 20, 30]) == pytest.approx(0.0, abs=1e-12)
    assert jensen_shannon_divergence_bits([1, 0], [0, 1]) == pytest.approx(1.0, rel=1e-9)
    assert percentile([10, 20, 30, 40], 50.0) == pytest.approx(25.0)
    with pytest.raises(ValueError):
        percentile([], 50.0)


def test_state_machine_full_promotion_bumps_alias_and_cache_epoch():
    inc, cand = _sample_artifacts()
    sm = RolloutStateMachine(inc, cand, GatePolicy())
    sm.start()
    sm.evaluate_gate1(Gate1Evidence(2_000, 0.96, 0.003, 0.0, 0.998, 220.0, 19.0, 25.0, 0.992))
    sm.evaluate_gate2(Gate2Evidence(2_000, 0.5, 0.001, 0.002, 0.001, 0.0, 1.01, 0.0))
    for pct in (1, 5, 25, 50):
        sm.evaluate_gate3_stage(Gate3StageEvidence(pct, 500, False, None, 0.001, 0.8, 0.8, 0.004, 0.001, 0.001, 1.0))
    sm.evaluate_gate4_cutover(Gate4Evidence(True, True, True, 1.0, 1.0, 35.0, 120.0))

    assert sm.state == RolloutState.PROMOTED
    assert sm.registry.active_release_id == cand.release_id
    assert sm.registry.active_digest == cand.composite_digest()
    assert sm.registry.cache_epoch == inc.cache_epoch + 1

    # Emergency post-promotion rollback must restore incumbent digest & bump epoch again
    sm.emergency_rollback("post_cutover_latency_anomaly")
    assert sm.state == RolloutState.ROLLED_BACK
    assert sm.registry.active_release_id == inc.release_id
    assert sm.registry.active_digest == inc.composite_digest()
    assert sm.registry.cache_epoch == inc.cache_epoch + 2


def test_state_machine_blocks_gate1_on_memory_or_redteam_failure():
    inc, cand = _sample_artifacts()
    sm = RolloutStateMachine(inc, cand, GatePolicy(max_kv_gib=30.0))
    sm.start()
    rec = sm.evaluate_gate1(Gate1Evidence(2_000, 0.97, 0.01, 0.02, 0.999, 200.0, 18.0, 42.5, 0.995))
    assert sm.state == RolloutState.BLOCKED
    assert any("redteam_asr_delta" in r for r in rec.reasons)
    assert any("peak_kv_gib" in r for r in rec.reasons)
    assert sm.registry.active_release_id == inc.release_id


def test_state_machine_gate4_rejects_unwarmed_cuda_graphs_or_prefixes():
    inc, cand = _sample_artifacts()
    sm = RolloutStateMachine(inc, cand, GatePolicy())
    sm.start()
    sm.evaluate_gate1(Gate1Evidence(2_000, 0.96, 0.003, 0.0, 0.998, 220.0, 19.0, 25.0, 0.992))
    sm.evaluate_gate2(Gate2Evidence(2_000, 0.5, 0.001, 0.002, 0.001, 0.0, 1.01, 0.0))
    for pct in (1, 5, 25, 50):
        sm.evaluate_gate3_stage(Gate3StageEvidence(pct, 500, False, None, 0.001, 0.8, 0.8, 0.004, 0.001, 0.001, 1.0))
    rec = sm.evaluate_gate4_cutover(Gate4Evidence(False, True, False, 1.0, 1.0, 35.0, 120.0))
    assert sm.state == RolloutState.ROLLED_BACK
    assert "cuda_graphs_not_warmed" in rec.reasons
    assert "top_prefixes_not_prewarmed_for_cache_invalidating_release" in rec.reasons
    assert sm.registry.active_release_id == inc.release_id


def test_state_machine_rejects_out_of_order_stage_transitions():
    inc, cand = _sample_artifacts()
    sm = RolloutStateMachine(inc, cand)
    with pytest.raises(ValueError):
        sm.evaluate_gate2(Gate2Evidence(2_000, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    sm.start()
    sm.evaluate_gate1(Gate1Evidence(2_000, 0.96, 0.0, 0.0, 0.998, 200.0, 18.0, 20.0, 0.995))
    sm.evaluate_gate2(Gate2Evidence(2_000, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    with pytest.raises(ValueError):
        # Cannot jump directly from Gate 2 to 25% canary skipping 1%
        sm.evaluate_gate3_stage(Gate3StageEvidence(25, 500, False, None, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0))


def test_cold_start_distinguishes_binary_gib_from_decimal_gb():
    spec = ModelPoolSpec(
        name="unit_check",
        gpus_per_replica=2,
        replicas=4,
        gpu_hourly_usd=3.40,
        weights_gib=58.0,
        nvme_read_gb_per_s=5.0,
        nccl_init_s=6.5,
        kv_pool_alloc_s=4.0,
        cuda_graph_capture_s=28.0,
        prefix_prewarm_prompts=24,
        avg_system_prefix_tokens=2_400,
        prefill_tok_per_s_per_replica=18_000.0,
        steady_rps=32.0,
        prefix_hit_rate=0.70,
        mean_stream_duration_s=3.8,
        p99_stream_duration_s=22.0,
    )
    cold = compute_cold_start_breakdown(spec)
    assert cold.weights_bytes == 58 * GIB_BYTES
    assert cold.weights_decimal_gb == pytest.approx((58 * GIB_BYTES) / GB_BYTES, rel=1e-4)
    # Binary 58 GiB is 62.277 decimal GB -> 62.277 / 5.0 = 12.46 s (NOT 58/5 = 11.60 s)
    assert cold.weight_load_s == pytest.approx(12.46, abs=0.01)
    assert cold.prefix_prewarm_s == pytest.approx(3.2, abs=0.01)
    assert cold.total_cold_ready_s == pytest.approx(54.16, abs=0.02)


def test_blue_green_strategy_ordering_and_drain_window():
    spec = ModelPoolSpec(
        name="saffron_check",
        gpus_per_replica=2,
        replicas=4,
        gpu_hourly_usd=3.40,
        weights_gib=58.0,
        nvme_read_gb_per_s=5.0,
        nccl_init_s=6.5,
        kv_pool_alloc_s=4.0,
        cuda_graph_capture_s=28.0,
        prefix_prewarm_prompts=24,
        avg_system_prefix_tokens=2_400,
        prefill_tok_per_s_per_replica=18_000.0,
        steady_rps=32.0,
        prefix_hit_rate=0.70,
        mean_stream_duration_s=3.8,
        p99_stream_duration_s=22.0,
    )
    strats = {s.strategy: s for s in compare_cutover_strategies(spec)}
    rolling = strats["rolling_in_place"]
    cold_bg = strats["blue_green_cold_standby"]
    warm_bg = strats["blue_green_warm_standby"]

    assert rolling.extra_rollout_cost_usd == 0.0
    assert cold_bg.extra_rollout_cost_usd < warm_bg.extra_rollout_cost_usd
    assert warm_bg.rollback_time_s < cold_bg.rollback_time_s < rolling.rollback_time_s
    assert warm_bg.post_cutover_ttft_spike_ms < cold_bg.post_cutover_ttft_spike_ms

    drain = compute_drain_window(32.0, 3.8, 22.0, safety_factor=1.5)
    assert drain["inflight_streams_mean"] == pytest.approx(121.6)
    assert drain["recommended_drain_timeout_s"] == pytest.approx(33.0)


def test_lab_p_runner_executes_cleanly_and_produces_valid_summary():
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch97" / "run_ch97.py"
    summary_path = code_root / "runs" / "ch97" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 97
    assert data["section_a_state_machines"]["promote_flow"]["final_state"] == "PROMOTED"
    assert data["section_a_state_machines"]["gate2_block_flow"]["final_state"] == "BLOCKED"
    assert data["section_a_state_machines"]["canary_rollback_flow"]["final_state"] == "ROLLED_BACK"
    assert data["section_c_msprt_and_canary"]["session_stickiness"]["monotonic"] is True
    assert data["section_c_msprt_and_canary"]["peeking_simulation"]["msprt_fpr"] <= 0.01
    assert data["section_c_msprt_and_canary"]["peeking_simulation"]["naive_z_fpr"] > 0.05
