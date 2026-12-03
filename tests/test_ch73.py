"""Rigorous test suite for Unit 73 (shlh.k8svllm & Lab N).

Covers binary-vs-decimal unit math, cold-start latency breakdowns, probe
inequalities, Guaranteed QoS + tmpfs cgroup accounting, 14-rule static manifest
validation, Helm/Kustomize/NetworkPolicy rendering, CrashLoopBackOff simulation,
rolling-upgrade SSE drain invariants, and deterministic Lab N JSON output.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from labs.ch73.run_ch73 import run_lab
from shlh.k8svllm import (
    ColdStartInput,
    RolloutSimConfig,
    aldermoor_airgap_spec,
    analyse_rollout_feasibility,
    compute_cold_start,
    gb_to_gib,
    gib_to_gb,
    parse_k8s_memory_gib,
    render_deployment,
    render_helm_values,
    render_kustomize_overlay,
    render_network_policy,
    render_pdb,
    render_service,
    saffron_prod_spec,
    saffron_staging_broken_spec,
    simulate_probe_lifecycle,
    simulate_rolling_upgrade,
    size_graceful_drain,
    size_guaranteed_resources,
    size_probes,
    to_yaml,
    validate_k8s_bundle,
)


# ---------------------------------------------------------------------------
# 1. Binary vs decimal memory math & cold-start physics
# ---------------------------------------------------------------------------

def test_gb_gib_roundtrip_and_7_37_pct_difference() -> None:
    assert abs(gb_to_gib(1.0) - (1e9 / (1024**3))) < 1e-12
    assert abs(gib_to_gb(gb_to_gib(30.7)) - 30.7) < 1e-9
    # 1 GiB is ~7.374% larger than 1 GB
    assert abs((gib_to_gb(1.0) - 1.0) - 0.073741824) < 1e-9


def test_negative_memory_conversions_raise() -> None:
    with pytest.raises(ValueError):
        gb_to_gib(-1.0)
    with pytest.raises(ValueError):
        gib_to_gb(-0.5)


def test_saffron_warm_and_cold_image_cold_start_exact() -> None:
    warm = compute_cold_start(
        ColdStartInput(
            weights_gb=30.7,
            storage_read_mb_s=500.0,
            tp_size=1,
            image_size_gib=14.0,
            image_pull_mbps=2000.0,
            image_prewarmed=True,
            cuda_graph_s=22.0,
            engine_overhead_s=11.6,
            safety_factor=1.40,
        )
    )
    assert abs(warm.t_weights_load_s - 61.4) < 1e-9
    assert warm.t_image_pull_s == 0.0
    assert warm.t_nccl_init_s == 0.0
    assert abs(warm.t_expected_s - 95.0) < 1e-9
    assert abs(warm.t_worst_case_s - 133.0) < 1e-9

    cold = compute_cold_start(
        ColdStartInput(
            weights_gb=30.7,
            storage_read_mb_s=500.0,
            tp_size=1,
            image_size_gib=14.0,
            image_pull_mbps=2000.0,
            image_prewarmed=False,
            cuda_graph_s=22.0,
            engine_overhead_s=11.6,
            safety_factor=1.40,
        )
    )
    # 14 GiB = 14 * 1073741824 bytes; 2000 Mbps = 250,000,000 B/s -> 60.129542144 s
    expected_pull = (14.0 * 1024**3) / 250_000_000.0
    assert abs(cold.t_image_pull_s - expected_pull) < 1e-6
    assert abs(cold.t_expected_s - (95.0 + expected_pull)) < 1e-6


def test_aldermoor_tp4_cold_start_includes_nccl() -> None:
    cs = compute_cold_start(
        ColdStartInput(
            weights_gb=69.6,
            storage_read_mb_s=800.0,
            tp_size=4,
            image_prewarmed=True,
            cuda_graph_s=28.0,
            engine_overhead_s=16.0,
            nccl_base_s=6.0,
            nccl_per_gpu_s=2.0,
            safety_factor=1.40,
        )
    )
    assert abs(cs.t_weights_load_s - 87.0) < 1e-9
    assert abs(cs.t_nccl_init_s - 14.0) < 1e-9
    assert abs(cs.t_expected_s - 145.0) < 1e-9
    assert abs(cs.t_worst_case_s - 203.0) < 1e-9


def test_cold_start_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_cold_start(ColdStartInput(weights_gb=0, storage_read_mb_s=500))
    with pytest.raises(ValueError):
        compute_cold_start(ColdStartInput(weights_gb=30, storage_read_mb_s=500, safety_factor=0.9))
    with pytest.raises(ValueError):
        compute_cold_start(
            ColdStartInput(weights_gb=30, storage_read_mb_s=500, image_prewarmed=False, image_pull_mbps=0)
        )


# ---------------------------------------------------------------------------
# 2. Probe sizing, Guaranteed QoS, /dev/shm & drain sizing
# ---------------------------------------------------------------------------

def test_size_probes_strict_inequality_even_on_exact_multiple() -> None:
    # Exact multiple: 130.0s with initialDelay=10, period=10 -> remaining=120 -> must get ft=13 -> budget=140 > 130
    plan = size_probes(cold_start_worst_s=130.0, startup_initial_delay_s=10, startup_period_s=10)
    assert plan.startup_budget_s > 130.0
    assert plan.startup_failure_threshold == 13
    assert plan.liveness_stall_tolerance_s >= 60
    assert plan.liveness_timeout_s >= 5


def test_size_probes_liveness_scales_with_prefill_stall() -> None:
    plan = size_probes(cold_start_worst_s=100.0, p999_prefill_or_gc_stall_s=35.0, liveness_period_s=20)
    # 3.0 * 35.0 = 105s -> ceil(105/20) = 6 -> 120s
    assert plan.liveness_failure_threshold == 6
    assert plan.liveness_stall_tolerance_s == 120


def test_guaranteed_resources_includes_shm_in_cgroup_limit() -> None:
    saffron = size_guaranteed_resources(weights_gb=30.7, tp_size=1, shm_override_gib=8)
    assert saffron.memory_limit_gib >= saffron.process_rss_gib + saffron.shm_gib + saffron.kv_swap_gib
    assert saffron.memory_limit_gib == 48
    assert saffron.cpu_cores == 8

    alder = size_guaranteed_resources(
        weights_gb=69.6, tp_size=4, host_stage_fraction=0.80, worker_rss_gib=11.0, kv_swap_gib=8.0, shm_override_gib=32
    )
    assert alder.memory_limit_gib == 168
    assert alder.shm_gib == 32
    assert alder.memory_limit_gib >= alder.process_rss_gib + alder.shm_gib + alder.kv_swap_gib


def test_graceful_drain_budget_math() -> None:
    b = size_graceful_drain(
        p99_output_tokens=4000,
        min_decode_tok_s=35.0,
        t_queue_p99_s=4.0,
        t_prefill_p99_s=6.0,
        t_endpoint_prop_s=12.0,
        prestop_margin_s=3.0,
        t_flush_margin_s=15.0,
    )
    assert b.prestop_sleep_s == 15
    assert abs(b.t_decode_p99_s - (4000 / 35.0)) < 1e-6
    assert abs(b.t_stream_p99_s - (10.0 + 4000 / 35.0)) < 1e-6
    assert b.min_termination_grace_s == 155
    assert b.recommended_termination_grace_s == 180


def test_rollout_feasibility_deadlock_detection() -> None:
    # Surge with 0 spare GPUs -> deadlock!
    f1 = analyse_rollout_feasibility(replicas=2, gpus_per_pod=1, spare_gpus=0, max_surge=1, max_unavailable=0, pdb_min_available=1)
    assert f1.surge_deadlock is True
    assert f1.verdict == "DEADLOCK_INSUFFICIENT_GPU"

    # PDB minAvailable == replicas -> eviction deadlock!
    f2 = analyse_rollout_feasibility(replicas=2, gpus_per_pod=1, spare_gpus=1, max_surge=1, max_unavailable=0, pdb_min_available=2)
    assert f2.pdb_eviction_deadlock is True
    assert f2.verdict == "DEADLOCK_PDB_BLOCKS_EVICTION"

    # Zero-spare Aldermoor 2x4 GPUs with maxSurge=0, maxUnavailable=1, PDB=1 -> safe degraded capacity
    f3 = analyse_rollout_feasibility(replicas=2, gpus_per_pod=4, spare_gpus=0, max_surge=0, max_unavailable=1, pdb_min_available=1)
    assert f3.surge_deadlock is False
    assert f3.pdb_eviction_deadlock is False
    assert f3.min_capacity_fraction == 0.5
    assert f3.verdict == "DEGRADED_CAPACITY_ZERO_OUTAGE"

    # Surge with 1 spare GPU -> 100% capacity zero downtime
    f4 = analyse_rollout_feasibility(replicas=2, gpus_per_pod=1, spare_gpus=1, max_surge=1, max_unavailable=0, pdb_min_available=1)
    assert f4.zero_downtime_capacity is True
    assert f4.min_capacity_fraction == 1.0
    assert f4.verdict == "ZERO_DOWNTIME_FULL_CAPACITY"


# ---------------------------------------------------------------------------
# 3. Manifest generation, YAML serialisation & 14-rule static validator
# ---------------------------------------------------------------------------

def test_parse_k8s_memory_gib_units() -> None:
    assert parse_k8s_memory_gib("64Gi") == 64.0
    assert parse_k8s_memory_gib("512Mi") == 0.5
    with pytest.raises(ValueError):
        parse_k8s_memory_gib("64GB")


def test_rendered_manifests_roundtrip_cleanly_through_yaml() -> None:
    spec = saffron_prod_spec(spare_gpu_available=True)
    dep = render_deployment(spec)
    svc = render_service(spec)
    pdb = render_pdb(spec)
    netpol = render_network_policy(spec)
    helm = render_helm_values(spec)
    kust = render_kustomize_overlay("prod-eu", "saffron-prod-eu", 2, "repo", "sha256:abc", 1, 0)

    for doc in (dep, svc, pdb, netpol, helm, kust):
        assert doc is not None
        parsed = yaml.safe_load(to_yaml(doc))
        assert parsed == doc


def test_saffron_staging_broken_fails_13_of_14_rules() -> None:
    spec = saffron_staging_broken_spec()
    report = validate_k8s_bundle(
        render_deployment(spec),
        render_pdb(spec),
        cold_start_worst_s=217.2,
        p99_stream_s=124.3,
        expected_process_rss_gib=27.44,
        spare_gpus=0,
    )
    assert report.passed is False
    failed_ids = {f.rule_id for f in report.findings if not f.passed}
    expected_failed = {
        "K8S-001", "K8S-002", "K8S-003", "K8S-005", "K8S-006", "K8S-007",
        "K8S-008", "K8S-009", "K8S-010", "K8S-011", "K8S-012", "K8S-013", "K8S-014",
    }
    assert failed_ids == expected_failed


def test_saffron_prod_surge_and_zerospare_pass_all_14_rules() -> None:
    for spare_flag, spare_cnt in ((True, 1), (False, 0)):
        spec = saffron_prod_spec(spare_gpu_available=spare_flag)
        report = validate_k8s_bundle(
            render_deployment(spec),
            render_pdb(spec),
            cold_start_worst_s=217.2,
            p99_stream_s=124.3,
            expected_process_rss_gib=27.44,
            spare_gpus=spare_cnt,
        )
        assert report.passed is True, [f for f in report.findings if not f.passed]
        assert report.critical_failures == 0
        assert report.high_failures == 0


def test_aldermoor_airgap_passes_all_14_rules_including_strict_airgap() -> None:
    spec = aldermoor_airgap_spec()
    dep = render_deployment(spec)
    pdb = render_pdb(spec)
    netpol = render_network_policy(spec)
    assert netpol["spec"]["egress"] == []  # Zero outbound egress

    report = validate_k8s_bundle(
        dep,
        pdb,
        cold_start_worst_s=203.0,
        p99_stream_s=163.0,
        expected_process_rss_gib=95.86,
        spare_gpus=0,
        require_airgap=True,
        multi_node_cluster=False,
    )
    assert report.passed is True, [f for f in report.findings if not f.passed]


def test_validator_catches_tmpfs_cgroup_oom_trap() -> None:
    spec = saffron_prod_spec(spare_gpu_available=True)
    dep = copy.deepcopy(render_deployment(spec))
    # Set memory limit to 64Gi and /dev/shm to 16Gi while RSS is 54Gi -> 54+16=70 > 64 -> K8S-004 MUST FAIL
    c = dep["spec"]["template"]["spec"]["containers"][0]
    c["resources"]["requests"]["memory"] = "64Gi"
    c["resources"]["limits"]["memory"] = "64Gi"
    for v in dep["spec"]["template"]["spec"]["volumes"]:
        if v["name"] == "dshm":
            v["emptyDir"]["sizeLimit"] = "16Gi"

    report = validate_k8s_bundle(
        dep,
        render_pdb(spec),
        cold_start_worst_s=133.0,
        p99_stream_s=124.3,
        expected_process_rss_gib=54.0,
        spare_gpus=1,
    )
    f4 = next(f for f in report.findings if f.rule_id == "K8S-004")
    assert f4.passed is False
    assert f4.severity == "CRITICAL"


def test_validator_catches_airgap_public_registry_leak() -> None:
    spec = aldermoor_airgap_spec()
    dep = copy.deepcopy(render_deployment(spec))
    dep["spec"]["template"]["spec"]["containers"][0]["image"] = (
        "vllm/vllm-openai@sha256:" + "a" * 64
    )
    report = validate_k8s_bundle(
        dep,
        render_pdb(spec),
        cold_start_worst_s=203.0,
        p99_stream_s=163.0,
        expected_process_rss_gib=95.86,
        spare_gpus=0,
        require_airgap=True,
        multi_node_cluster=False,
    )
    f13 = next(f for f in report.findings if f.rule_id == "K8S-013")
    assert f13.passed is False


def test_validator_catches_pdb_deadlock_min_available_equals_replicas() -> None:
    spec = saffron_prod_spec(spare_gpu_available=True)
    pdb = copy.deepcopy(render_pdb(spec))
    assert pdb is not None
    pdb["spec"]["minAvailable"] = 2
    report = validate_k8s_bundle(
        render_deployment(spec),
        pdb,
        cold_start_worst_s=133.0,
        p99_stream_s=124.3,
        expected_process_rss_gib=27.44,
        spare_gpus=1,
    )
    f12 = next(f for f in report.findings if f.rule_id == "K8S-012")
    assert f12.passed is False


# ---------------------------------------------------------------------------
# 4. Probe CrashLoopBackOff & Rolling-Upgrade SSE Drain Simulators
# ---------------------------------------------------------------------------

def test_staging_crashloop_never_becomes_ready_and_hits_300s_backoff() -> None:
    res = simulate_probe_lifecycle(
        cold_start_s=95.0,
        startup_initial_delay_s=None,
        startup_period_s=None,
        startup_failure_threshold=None,
        liveness_initial_delay_s=15,
        liveness_period_s=5,
        liveness_failure_threshold=3,
        horizon_s=900.0,
    )
    assert res.became_ready is False
    assert res.ready_at_s is None
    assert res.restarts == 7
    assert res.attempts[0].kill_s == 30.0
    assert res.attempts[0].backoff_after_s == 10.0
    assert res.attempts[5].backoff_after_s == 300.0


def test_fixed_startup_probe_reaches_ready_with_zero_restarts() -> None:
    res = simulate_probe_lifecycle(
        cold_start_s=95.0,
        startup_initial_delay_s=10,
        startup_period_s=10,
        startup_failure_threshold=24,
        liveness_initial_delay_s=0,
        liveness_period_s=20,
        liveness_failure_threshold=4,
        horizon_s=900.0,
    )
    assert res.became_ready is True
    assert res.restarts == 0
    assert res.ready_at_s == 100.0


def test_rollout_sim_naive_suffers_both_502_and_sigkill_severances() -> None:
    res = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="naive",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=0,
            max_surge=0,
            max_unavailable=1,
            cold_start_s=95.0,
            prestop_sleep_s=0.0,
            termination_grace_s=30.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )
    assert res.deadlocked is False
    assert res.endpoint_race_502 > 0
    assert res.severed_sse_sigkill > 0
    assert res.completed_cleanly + res.endpoint_race_502 + res.severed_sse_sigkill == res.total_requests


def test_rollout_sim_surge_zero_downtime_has_zero_errors_and_100pct_capacity() -> None:
    res = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="surge",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=1,
            max_surge=1,
            max_unavailable=0,
            cold_start_s=95.0,
            prestop_sleep_s=15.0,
            termination_grace_s=180.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )
    assert res.deadlocked is False
    assert res.endpoint_race_502 == 0
    assert res.severed_sse_sigkill == 0
    assert res.error_rate_pct == 0.0
    assert res.min_capacity_pct == 100.0
    assert res.time_below_full_capacity_s == 0.0


def test_rollout_sim_monotonic_reduction_in_severed_streams_with_grace() -> None:
    prev_severed = 10**9
    for grace_s in (30.0, 60.0, 90.0, 120.0, 180.0):
        res = simulate_rolling_upgrade(
            RolloutSimConfig(
                scenario_name=f"g{grace_s}",
                replicas=2,
                gpus_per_pod=1,
                spare_gpus=1,
                max_surge=1,
                max_unavailable=0,
                cold_start_s=95.0,
                prestop_sleep_s=15.0,
                termination_grace_s=grace_s,
                endpoint_prop_s=12.0,
                arrival_rate_rps=2.0,
            )
        )
        assert res.severed_sse_sigkill <= prev_severed
        prev_severed = res.severed_sse_sigkill
    assert prev_severed == 0


def test_rollout_sim_deadlock_when_surge_has_zero_spare_gpus() -> None:
    res = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="deadlock",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=0,
            max_surge=1,
            max_unavailable=0,
            cold_start_s=95.0,
            prestop_sleep_s=15.0,
            termination_grace_s=180.0,
        )
    )
    assert res.deadlocked is True
    assert res.rollout_duration_s is None


# ---------------------------------------------------------------------------
# 5. Lab N runner determinism & schema invariants
# ---------------------------------------------------------------------------

def test_lab_n_runner_is_deterministic_and_matches_summary_json() -> None:
    s1 = run_lab()
    s2 = run_lab()
    assert s1 == s2

    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch73" / "summary.json"
    assert summary_path.exists()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk == s1
    assert on_disk["unit"] == 73
    assert on_disk["section_c"]["audit_saffron_prod_surge"]["passed"] is True
    assert on_disk["section_c"]["audit_aldermoor_airgap"]["passed"] is True
    assert on_disk["section_c"]["audit_saffron_staging_broken"]["passed"] is False
