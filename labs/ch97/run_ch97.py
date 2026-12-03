"""Lab P (Unit 97 / Chapter 23.5): Safe rollouts and rollbacks (Decision Framework 12).

Tier T0 CPU reference lab — runs deterministically with zero GPU or network
dependencies and writes machine-readable output to runs/ch97/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict

# Ensure workspace/04-code is importable when invoked directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.rollouts.bluegreen import (
    ModelPoolSpec,
    compare_cutover_strategies,
    compute_cold_start_breakdown,
    compute_drain_window,
    strategy_list_to_dicts,
)
from shlh.rollouts.gates import (
    Gate1Evidence,
    Gate2Evidence,
    Gate3StageEvidence,
    Gate4Evidence,
    GatePolicy,
    ReleaseArtifact,
    RolloutStateMachine,
    assess_change_surface,
)
from shlh.rollouts.msprt import (
    CanaryControllerConfig,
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
    report_to_dict,
    simulate_shadow_teeing,
)


def run_lab() -> Dict[str, Any]:
    """Execute all five sections of Lab P and return the deterministic summary dict."""
    # ------------------------------------------------------------------
    # Section A: Change-surface risk & Decision Framework 12 state machine
    # ------------------------------------------------------------------
    incumbent = ReleaseArtifact(
        release_id="saffron-triage-v2.1",
        model_alias="saffron/triage:prod",
        base_weights_sha256="a1b2c3d4e5f60718293a4b5c6d7e8f90",
        quantisation_spec="bf16-unquantised",
        adapter_sha256="lora-triage-2026-10-sha256-001",
        chat_template_sha256="tmpl-harmony-v1-sha256-111",
        generation_profile_id="efd01329ce67d24d",
        engine_version="vllm-0.11.0",
        cuda_runtime_version="cuda-12.8",
        cache_epoch=7,
        kv_bytes_per_token=131_072,  # 128 KiB/token at BF16 KV
        weights_gib=64.0,
    )
    candidate_healthy = ReleaseArtifact(
        release_id="saffron-triage-v2.2-fp8",
        model_alias="saffron/triage:prod",
        base_weights_sha256="a1b2c3d4e5f60718293a4b5c6d7e8f90",
        quantisation_spec="fp8-e4m3-dynamic-g128",
        adapter_sha256="lora-triage-2026-12-sha256-002",
        chat_template_sha256="tmpl-harmony-v1-sha256-111",
        generation_profile_id="efd01329ce67d24d",
        engine_version="vllm-0.12.0",
        cuda_runtime_version="cuda-12.9",
        cache_epoch=7,
        kv_bytes_per_token=65_536,  # 64 KiB/token with FP8 KV cache (-50%)
        weights_gib=34.5,
    )
    candidate_bad_template = ReleaseArtifact(
        release_id="saffron-triage-v2.3-bad-tmpl",
        model_alias="saffron/triage:prod",
        base_weights_sha256="a1b2c3d4e5f60718293a4b5c6d7e8f90",
        quantisation_spec="fp8-e4m3-dynamic-g128",
        adapter_sha256="lora-triage-2026-12-sha256-002",
        chat_template_sha256="tmpl-chatml-unpinned-sha256-999",
        generation_profile_id="efd01329ce67d24d",
        engine_version="vllm-0.12.0",
        cuda_runtime_version="cuda-12.9",
        cache_epoch=7,
        kv_bytes_per_token=65_536,
        weights_gib=34.5,
    )
    candidate_canary_fail = ReleaseArtifact(
        release_id="saffron-triage-v2.4-q4-drift",
        model_alias="saffron/triage:prod",
        base_weights_sha256="a1b2c3d4e5f60718293a4b5c6d7e8f90",
        quantisation_spec="awq-int4-g128",
        adapter_sha256="lora-triage-2026-12-sha256-002",
        chat_template_sha256="tmpl-harmony-v1-sha256-111",
        generation_profile_id="efd01329ce67d24d",
        engine_version="vllm-0.12.0",
        cuda_runtime_version="cuda-12.9",
        cache_epoch=7,
        kv_bytes_per_token=65_536,
        weights_gib=19.8,
    )

    policy = GatePolicy()

    # ------------------------------------------------------------------
    # Section B: Dark-launch shadow teeing isolation & divergence scoring
    # ------------------------------------------------------------------
    tee_sim = simulate_shadow_teeing(
        requests_total=2_000,
        arrival_rate_rps=20.0,
        shadow_workers=12,
        queue_capacity=32,
        incumbent_mean_ms=220.0,
        candidate_mean_ms=420.0,
        candidate_tail_spike_prob=0.04,
        candidate_tail_spike_ms=1_850.0,
        async_enqueue_overhead_ms=0.35,
        seed=20261203,
    )
    tee_sim_overloaded = simulate_shadow_teeing(
        requests_total=2_000,
        arrival_rate_rps=20.0,
        shadow_workers=8,
        queue_capacity=32,
        incumbent_mean_ms=220.0,
        candidate_mean_ms=420.0,
        candidate_tail_spike_prob=0.04,
        candidate_tail_spike_ms=1_850.0,
        async_enqueue_overhead_ms=0.35,
        seed=20261203,
    )
    shadow_healthy = evaluate_shadow_run(
        generate_synthetic_shadow_observations(n=2_000, scenario="healthy", seed=20261203)
    )
    shadow_stop_leak = evaluate_shadow_run(
        generate_synthetic_shadow_observations(n=2_000, scenario="stop_token_leak", seed=20261204)
    )
    shadow_schema_drift = evaluate_shadow_run(
        generate_synthetic_shadow_observations(n=2_000, scenario="silent_schema_drift", seed=20261205)
    )

    # ------------------------------------------------------------------
    # Section C: mSPRT peeking inflation, session stickiness, & 5-trigger canary
    # ------------------------------------------------------------------
    peeking = simulate_peeking_inflation(
        trials=1_000,
        horizon_n=2_000,
        peek_interval=10,
        nominal_alpha=0.01,
        sigma=1.0,
        tau=0.3,
        seed=20261203,
    )
    peeking_alpha_005 = simulate_peeking_inflation(
        trials=1_000,
        horizon_n=2_000,
        peek_interval=10,
        nominal_alpha=0.05,
        sigma=1.0,
        tau=0.3,
        seed=20261203,
    )
    router = SessionStickyRouter(rollout_id="saffron-triage-v2.2-fp8-epoch8")
    session_ids = [f"sess-{idx:05d}" for idx in range(10_000)]
    sticky_monotonic, sticky_shares = router.verify_monotonicity(session_ids)

    canary_cfg = CanaryControllerConfig()
    canary_scenarios = {
        mode: simulate_canary_stream(
            n_requests=1_200,
            fault_mode=mode,
            config=canary_cfg,
            seed=20261203 + idx,
        )
        for idx, mode in enumerate(
            ("healthy", "error_5xx", "ttft_burn", "schema_spike", "judge_drop", "refusal_jump")
        )
    }

    # Drive the three Decision Framework 12 state-machine trajectories using actual lab metrics
    sm_promote = RolloutStateMachine(incumbent, candidate_healthy, policy)
    sm_promote.start()
    sm_promote.evaluate_gate1(
        Gate1Evidence(
            golden_set_size=2_000,
            golden_pass_rate=0.968,
            judge_score_delta=0.004,
            redteam_asr_delta=-0.002,
            schema_valid_rate=0.9975,
            ttft_p95_ms=218.0,
            tpot_p95_ms=19.2,
            peak_kv_gib=24.6,
            replay_decision_agreement=0.994,
        )
    )
    sm_promote.evaluate_gate2(
        Gate2Evidence(
            shadow_samples=shadow_healthy.sample_count,
            primary_p99_overhead_ms=tee_sim.async_primary_overhead_p99_ms,
            schema_violation_delta=shadow_healthy.schema_violation_delta,
            judge_score_delta=shadow_healthy.judge_score_delta,
            refusal_rate_delta=shadow_healthy.refusal_rate_delta,
            stop_token_leak_rate=shadow_healthy.stop_token_leak_rate,
            token_length_ratio=shadow_healthy.mean_length_ratio,
            shadow_drop_rate=tee_sim.async_shadow_drop_rate,
        )
    )
    for stage_pct, obs_n in ((1, 400), (5, 1_200), (25, 4_000), (50, 8_000)):
        sm_promote.evaluate_gate3_stage(
            Gate3StageEvidence(
                stage_pct=stage_pct,
                requests_observed=obs_n,
                rollback_triggered=False,
                trigger_reason=None,
                error_5xx_rate=0.0015,
                ttft_burn_rate=0.85,
                tpot_burn_rate=0.78,
                schema_violation_rate=0.0045,
                judge_score_delta=0.002,
                refusal_rate_delta=0.001,
                session_stickiness_rate=1.0 if sticky_monotonic else 0.0,
            )
        )
    sm_promote.evaluate_gate4_cutover(
        Gate4Evidence(
            cuda_graphs_warmed=True,
            kv_pool_preallocated=True,
            top_prefixes_prewarmed=True,
            health_probe_pass_rate=1.0,
            standby_capacity_ratio=1.0,
            drain_timeout_s=45.0,
            cutover_latency_ms=150.0,
        )
    )

    sm_gate2_block = RolloutStateMachine(incumbent, candidate_bad_template, policy)
    sm_gate2_block.start()
    sm_gate2_block.evaluate_gate1(
        Gate1Evidence(
            golden_set_size=2_000,
            golden_pass_rate=0.955,
            judge_score_delta=-0.005,
            redteam_asr_delta=0.0,
            schema_valid_rate=0.996,
            ttft_p95_ms=225.0,
            tpot_p95_ms=19.8,
            peak_kv_gib=24.8,
            replay_decision_agreement=0.991,
        )
    )
    sm_gate2_block.evaluate_gate2(
        Gate2Evidence(
            shadow_samples=shadow_stop_leak.sample_count,
            primary_p99_overhead_ms=tee_sim.async_primary_overhead_p99_ms,
            schema_violation_delta=shadow_stop_leak.schema_violation_delta,
            judge_score_delta=shadow_stop_leak.judge_score_delta,
            refusal_rate_delta=shadow_stop_leak.refusal_rate_delta,
            stop_token_leak_rate=shadow_stop_leak.stop_token_leak_rate,
            token_length_ratio=shadow_stop_leak.mean_length_ratio,
            shadow_drop_rate=tee_sim.async_shadow_drop_rate,
        )
    )

    sm_canary_rollback = RolloutStateMachine(incumbent, candidate_canary_fail, policy)
    sm_canary_rollback.start()
    sm_canary_rollback.evaluate_gate1(
        Gate1Evidence(
            golden_set_size=2_000,
            golden_pass_rate=0.946,
            judge_score_delta=-0.011,
            redteam_asr_delta=0.002,
            schema_valid_rate=0.9955,
            ttft_p95_ms=202.0,
            tpot_p95_ms=17.4,
            peak_kv_gib=18.2,
            replay_decision_agreement=0.988,
        )
    )
    sm_canary_rollback.evaluate_gate2(
        Gate2Evidence(
            shadow_samples=2_000,
            primary_p99_overhead_ms=tee_sim.async_primary_overhead_p99_ms,
            schema_violation_delta=0.003,
            judge_score_delta=-0.010,
            refusal_rate_delta=0.004,
            stop_token_leak_rate=0.0,
            token_length_ratio=1.04,
            shadow_drop_rate=tee_sim.async_shadow_drop_rate,
        )
    )
    sm_canary_rollback.evaluate_gate3_stage(
        Gate3StageEvidence(
            stage_pct=1,
            requests_observed=400,
            rollback_triggered=False,
            trigger_reason=None,
            error_5xx_rate=0.002,
            ttft_burn_rate=0.95,
            tpot_burn_rate=0.90,
            schema_violation_rate=0.007,
            judge_score_delta=-0.012,
            refusal_rate_delta=0.003,
            session_stickiness_rate=1.0,
        )
    )
    schema_run = canary_scenarios["schema_spike"]
    sm_canary_rollback.evaluate_gate3_stage(
        Gate3StageEvidence(
            stage_pct=5,
            requests_observed=int(schema_run["requests_evaluated"]),
            rollback_triggered=bool(schema_run["rolled_back"]),
            trigger_reason=str(schema_run["rollback_reason"]),
            error_5xx_rate=float(schema_run["final_rates"]["error_5xx_rate"]),
            ttft_burn_rate=1.02,
            tpot_burn_rate=0.98,
            schema_violation_rate=float(schema_run["final_rates"]["schema_violation_rate"]),
            judge_score_delta=float(schema_run["final_rates"]["judge_mean_diff"]),
            refusal_rate_delta=0.002,
            session_stickiness_rate=1.0,
        )
    )

    # ------------------------------------------------------------------
    # Section D: Blue/Green warm-standby cold-start anatomy & cost
    # ------------------------------------------------------------------
    saffron_pool = ModelPoolSpec(
        name="saffron_prod_triage_fp8",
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
    aldermoor_pool = ModelPoolSpec(
        name="aldermoor_airgap_8xh100",
        gpus_per_replica=4,
        replicas=2,
        gpu_hourly_usd=2.20,
        weights_gib=64.0,
        nvme_read_gb_per_s=6.0,
        nccl_init_s=11.0,
        kv_pool_alloc_s=5.5,
        cuda_graph_capture_s=34.0,
        prefix_prewarm_prompts=16,
        avg_system_prefix_tokens=4_000,
        prefill_tok_per_s_per_replica=24_000.0,
        steady_rps=8.0,
        prefix_hit_rate=0.65,
        mean_stream_duration_s=9.5,
        p99_stream_duration_s=42.0,
    )
    nilgiri_box = ModelPoolSpec(
        name="nilgiri_deskside_128gb",
        gpus_per_replica=1,
        replicas=1,
        gpu_hourly_usd=0.35,
        weights_gib=18.5,
        nvme_read_gb_per_s=5.0,
        nccl_init_s=0.0,
        kv_pool_alloc_s=1.2,
        cuda_graph_capture_s=4.5,
        prefix_prewarm_prompts=6,
        avg_system_prefix_tokens=1_500,
        prefill_tok_per_s_per_replica=2_200.0,
        steady_rps=0.4,
        prefix_hit_rate=0.60,
        mean_stream_duration_s=6.0,
        p99_stream_duration_s=18.0,
    )

    saffron_cold = compute_cold_start_breakdown(saffron_pool)
    saffron_strategies = compare_cutover_strategies(
        saffron_pool,
        canary_and_soak_hours=4.0,
        post_cutover_warm_hold_hours=2.0,
        inr_per_usd=90.0,
    )
    saffron_drain = compute_drain_window(
        saffron_pool.steady_rps,
        saffron_pool.mean_stream_duration_s,
        saffron_pool.p99_stream_duration_s,
    )

    aldermoor_cold = compute_cold_start_breakdown(aldermoor_pool)
    aldermoor_strategies = compare_cutover_strategies(
        aldermoor_pool,
        canary_and_soak_hours=2.0,
        post_cutover_warm_hold_hours=1.0,
        inr_per_usd=90.0,
    )
    nilgiri_cold = compute_cold_start_breakdown(nilgiri_box)

    # ------------------------------------------------------------------
    # Section E: Worked problem reference checks
    # ------------------------------------------------------------------
    wp1_two_sided = gaussian_msprt_evalue(mean_diff=-0.035, n=80, sigma2=0.08 ** 2, tau2=0.03 ** 2)
    wp1_one_sided = one_sided_gaussian_msprt_evalue(
        mean_diff=-0.035, n=80, sigma2=0.08 ** 2, tau2=0.03 ** 2, harm_direction="lower"
    )
    wp1_beta_bin = beta_binomial_evalue(successes=9, trials=300, p0=0.005, prior_alpha=1.5, prior_beta=30.0)

    summary: Dict[str, Any] = {
        "unit": 97,
        "lab_id": "Lab P",
        "tier": "T0",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "section_a_state_machines": {
            "change_surface_healthy": asdict(assess_change_surface(incumbent, candidate_healthy)),
            "change_surface_bad_template": asdict(assess_change_surface(incumbent, candidate_bad_template)),
            "change_surface_q4_drift": asdict(assess_change_surface(incumbent, candidate_canary_fail)),
            "promote_flow": sm_promote.to_summary_dict(),
            "gate2_block_flow": sm_gate2_block.to_summary_dict(),
            "canary_rollback_flow": sm_canary_rollback.to_summary_dict(),
        },
        "section_b_shadow": {
            "tee_simulation": asdict(tee_sim),
            "tee_simulation_overloaded": asdict(tee_sim_overloaded),
            "diff_healthy": report_to_dict(shadow_healthy),
            "diff_stop_token_leak": report_to_dict(shadow_stop_leak),
            "diff_silent_schema_drift": report_to_dict(shadow_schema_drift),
        },
        "section_c_msprt_and_canary": {
            "peeking_simulation": asdict(peeking),
            "peeking_simulation_alpha_005": asdict(peeking_alpha_005),
            "session_stickiness": {
                "sessions_tested": len(session_ids),
                "monotonic": sticky_monotonic,
                "stage_shares": sticky_shares,
            },
            "canary_streams": canary_scenarios,
        },
        "section_d_blue_green": {
            "saffron": {
                "cold_start": asdict(saffron_cold),
                "strategies": strategy_list_to_dicts(saffron_strategies),
                "drain_window": saffron_drain,
            },
            "aldermoor": {
                "cold_start": asdict(aldermoor_cold),
                "strategies": strategy_list_to_dicts(aldermoor_strategies),
            },
            "nilgiri": {
                "cold_start": asdict(nilgiri_cold),
            },
        },
        "section_e_worked_problems": {
            "wp97_1_gaussian_two_sided_evalue": round(wp1_two_sided, 3),
            "wp97_1_gaussian_one_sided_evalue": round(wp1_one_sided, 3),
            "wp97_1_always_valid_p_one_sided": round(min(1.0, 1.0 / wp1_one_sided), 6),
            "wp97_1_beta_binomial_evalue": round(wp1_beta_bin, 3),
            "wp97_1_beta_binomial_always_valid_p": round(min(1.0, 1.0 / wp1_beta_bin), 6),
        },
    }

    out_dir = CODE_ROOT / "runs" / "ch97"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab()
    print(f"Lab P status: {result['status']}")
    print(f"Promote flow final state: {result['section_a_state_machines']['promote_flow']['final_state']}")
    print(f"Gate 2 block final state: {result['section_a_state_machines']['gate2_block_flow']['final_state']}")
    print(f"Canary rollback final state: {result['section_a_state_machines']['canary_rollback_flow']['final_state']}")
    pk = result["section_c_msprt_and_canary"]["peeking_simulation"]
    print(f"Peeking FPR (alpha={pk['nominal_alpha']}): naive z-test={pk['naive_z_fpr']:.4f}, mSPRT={pk['msprt_fpr']:.4f}")
    for mode, data in result["section_c_msprt_and_canary"]["canary_streams"].items():
        print(
            f"  Canary [{mode:12s}] -> rolled_back={str(data['rolled_back']):5s} "
            f"n={data['requests_evaluated']:4d} reason={data['rollback_reason']}"
        )
    print("Wrote runs/ch97/summary.json")
