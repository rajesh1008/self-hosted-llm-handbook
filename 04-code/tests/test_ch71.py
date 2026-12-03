"""Rigorous unit and integration tests for Unit 71 (shlh.k8score & Lab ch71)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.k8score import (
    ClusterNode,
    InferenceWorkloadSpec,
    PodSpecSim,
    QoSClass,
    apply_kustomize_overlay,
    build_airgap_aldermoor_overlay,
    build_gateway_bundle,
    build_inference_bundle,
    build_kind_dev_overlay,
    build_saffron_prod_overlay,
    classify_qos,
    compute_cold_start_timeline,
    compute_k8s_adoption_breakeven,
    compute_oom_score_adj,
    diff_manifest_bundles,
    dump_yaml_bundle,
    lint_manifests,
    lint_yaml,
    load_yaml_bundle,
    parse_cpu_millicores,
    parse_memory_bytes,
    simulate_gitops_reconciliation,
    simulate_probe_crashloop,
    simulate_scheduling,
)


def test_parse_cpu_and_memory_binary_vs_decimal() -> None:
    assert parse_cpu_millicores("500m") == 500
    assert parse_cpu_millicores("4") == 4000
    assert parse_cpu_millicores("1.5") == 1500
    assert parse_cpu_millicores(None) == 0

    # Binary IEC GiB vs Decimal SI GB must differ by ~7.37%
    gib = parse_memory_bytes("1Gi")
    gb = parse_memory_bytes("1G")
    assert gib == 1073741824
    assert gb == 1000000000
    assert gib > gb
    assert parse_memory_bytes("512Mi") == 512 * 1024 * 1024
    assert parse_memory_bytes("500M") == 500 * 1000 * 1000


def test_parse_quantities_invalid_units_raise() -> None:
    with pytest.raises(ValueError):
        parse_cpu_millicores("4cores")
    with pytest.raises(ValueError):
        parse_memory_bytes("64GB")  # Kubernetes uses G or Gi, not GB


def test_classify_qos_guaranteed_burstable_besteffort() -> None:
    guaranteed = {
        "containers": [
            {
                "name": "engine",
                "resources": {
                    "requests": {"cpu": "8", "memory": "64Gi"},
                    "limits": {"cpu": "8000m", "memory": "65536Mi"},
                },
            }
        ]
    }
    assert classify_qos(guaranteed) == QoSClass.GUARANTEED

    burstable = {
        "containers": [
            {
                "name": "engine",
                "resources": {
                    "requests": {"cpu": "2", "memory": "16Gi"},
                    "limits": {"cpu": "8", "memory": "64Gi"},
                },
            }
        ]
    }
    assert classify_qos(burstable) == QoSClass.BURSTABLE

    best_effort = {"containers": [{"name": "engine"}]}
    assert classify_qos(best_effort) == QoSClass.BEST_EFFORT


def test_classify_qos_init_container_downgrades_to_burstable() -> None:
    pod = {
        "containers": [
            {
                "name": "engine",
                "resources": {
                    "requests": {"cpu": "8", "memory": "64Gi"},
                    "limits": {"cpu": "8", "memory": "64Gi"},
                },
            }
        ],
        "initContainers": [
            {
                "name": "init-fetch",
                "resources": {
                    "requests": {"cpu": "500m", "memory": "512Mi"},
                    "limits": {"cpu": "2", "memory": "2Gi"},
                },
            }
        ],
    }
    assert classify_qos(pod) == QoSClass.BURSTABLE


def test_oom_score_adj_exact_kubelet_formula() -> None:
    node_512 = 512 * (2**30)
    assert compute_oom_score_adj(QoSClass.GUARANTEED, 64 * (2**30), node_512) == -997
    assert compute_oom_score_adj(QoSClass.BEST_EFFORT, 0, node_512) == 1000
    # 16 GiB / 512 GiB = 1/32 -> floor(1000/32) = 31 -> 1000 - 31 = 969
    assert compute_oom_score_adj(QoSClass.BURSTABLE, 16 * (2**30), node_512) == 969
    # 256 GiB / 512 GiB = 0.5 -> 500
    assert compute_oom_score_adj(QoSClass.BURSTABLE, 256 * (2**30), node_512) == 500
    # Clamping bounds [2, 999]
    assert compute_oom_score_adj(QoSClass.BURSTABLE, 512 * (2**30), node_512) == 2
    assert compute_oom_score_adj(QoSClass.BURSTABLE, 1, node_512) == 999
    with pytest.raises(ValueError):
        compute_oom_score_adj(QoSClass.GUARANTEED, 1024, 0)


def test_manifest_bundle_yaml_roundtrip_and_lint_pass() -> None:
    spec = InferenceWorkloadSpec(name="gemma-prod", replicas=2, gpus_per_pod=2)
    bundle = build_inference_bundle(spec, canary_service="gemma-canary", canary_weight=15)
    raw = dump_yaml_bundle(bundle)
    reloaded = load_yaml_bundle(raw)
    assert len(reloaded) == len(bundle)

    report = lint_yaml(raw, expected_cold_load_s=150)
    assert report.passed is True
    assert report.score == 100
    assert report.error_count == 0
    assert report.warning_count == 0


def test_gateway_bundle_canary_weights_and_timeouts() -> None:
    docs = build_gateway_bundle(
        name="triage",
        namespace="inference",
        hostname="triage.saffron.internal",
        primary_service="triage-v1",
        canary_service="triage-v2",
        canary_weight=10,
        request_timeout="240s",
        backend_timeout="230s",
    )
    kinds = [d["kind"] for d in docs]
    assert kinds == ["GatewayClass", "Gateway", "HTTPRoute"]
    rule = docs[2]["spec"]["rules"][0]
    weights = {b["name"]: b["weight"] for b in rule["backendRefs"]}
    assert weights == {"triage-v1": 90, "triage-v2": 10}
    assert rule["timeouts"]["request"] == "240s"


def test_statefulset_and_lws_bundles_structure() -> None:
    sts_spec = InferenceWorkloadSpec(name="sts-srv", kind="StatefulSet", replicas=2, gpus_per_pod=2)
    sts_bundle = build_inference_bundle(sts_spec)
    sts_kinds = [d["kind"] for d in sts_bundle]
    assert "StatefulSet" in sts_kinds
    assert "PersistentVolumeClaim" not in sts_kinds  # Uses volumeClaimTemplates instead
    headless = [d for d in sts_bundle if d["kind"] == "Service" and d["spec"].get("clusterIP") == "None"]
    assert len(headless) == 1
    assert lint_manifests(sts_bundle).passed is True

    lws_spec = InferenceWorkloadSpec(
        name="lws-405b", kind="LeaderWorkerSet", replicas=2, lws_group_size=2, gpus_per_pod=4
    )
    lws_bundle = build_inference_bundle(lws_spec)
    lws_doc = next(d for d in lws_bundle if d["kind"] == "LeaderWorkerSet")
    assert lws_doc["apiVersion"] == "leaderworkerset.x-k8s.io/v1"
    assert lws_doc["spec"]["leaderWorkerTemplate"]["size"] == 2
    assert lws_doc["spec"]["leaderWorkerTemplate"]["restartPolicy"] == "RecreateGroupOnPodRestart"
    assert lint_manifests(lws_bundle).passed is True


def test_kustomize_overlays_and_diff_engine() -> None:
    spec = InferenceWorkloadSpec(name="saffron-gemma31b", replicas=2, gpus_per_pod=1)
    base = build_inference_bundle(spec)
    kind_docs = build_kind_dev_overlay(base, spec.name)
    prod_docs = build_saffron_prod_overlay(base, spec.name, replicas=4)
    airgap_docs = build_airgap_aldermoor_overlay(base, spec.name)

    diff_kind = diff_manifest_bundles(base, kind_docs, "dev-kind")
    diff_prod = diff_manifest_bundles(base, prod_docs, "prod-saffron")
    diff_airgap = diff_manifest_bundles(base, airgap_docs, "airgap")

    assert diff_kind.changed_fields
    assert any(c["path"] == "spec.replicas" and c["overlay"] == 4 for c in diff_prod.changed_fields)
    assert "NetworkPolicy/saffron-gemma31b-zero-egress" in diff_airgap.added_objects

    # Air-gap overlay enforces imagePullPolicy=Never and internal Harbor mirror
    dep_air = next(d for d in airgap_docs if d["kind"] == "Deployment")
    for c in dep_air["spec"]["template"]["spec"]["containers"]:
        assert c["imagePullPolicy"] == "Never"
        assert c["image"].startswith("harbor.airgap.aldermoor.local/")


def test_linter_catches_pdb_deadlock_and_gpu_mismatch() -> None:
    bad_docs = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "deadlock-srv", "namespace": "inference"},
            "spec": {
                "replicas": 2,
                "template": {
                    "metadata": {"labels": {"app": "deadlock-srv"}},
                    "spec": {
                        "containers": [
                            {
                                "name": "srv",
                                "image": "repo/srv@sha256:abc",
                                "resources": {
                                    "requests": {"cpu": "4", "memory": "32Gi", "nvidia.com/gpu": "1"},
                                    "limits": {"cpu": "4", "memory": "32Gi", "nvidia.com/gpu": "2"},
                                },
                                "securityContext": {
                                    "runAsNonRoot": True,
                                    "allowPrivilegeEscalation": False,
                                    "capabilities": {"drop": ["ALL"]},
                                },
                                "startupProbe": {"httpGet": {"path": "/h", "port": 8000}, "periodSeconds": 10, "failureThreshold": 20},
                                "readinessProbe": {"httpGet": {"path": "/h", "port": 8000}},
                                "livenessProbe": {"httpGet": {"path": "/h", "port": 8000}},
                            }
                        ]
                    },
                },
            },
        },
        {
            "apiVersion": "policy/v1",
            "kind": "PodDisruptionBudget",
            "metadata": {"name": "deadlock-pdb", "namespace": "inference"},
            "spec": {
                "minAvailable": 2,  # == replicas -> deadlocks voluntary drain!
                "selector": {"matchLabels": {"app": "deadlock-srv"}},
            },
        },
    ]
    report = lint_manifests(bad_docs, expected_cold_load_s=100)
    rule_ids = {f.rule_id for f in report.findings}
    assert "K8S-GPU-001" in rule_ids
    assert "K8S-PDB-002" in rule_ids
    assert report.passed is False


def test_linter_catches_short_startup_probe_and_missing_shm() -> None:
    spec = InferenceWorkloadSpec(
        name="tp2-short-probe",
        replicas=1,
        gpus_per_pod=2,
        startup_period_s=5,
        startup_failure_threshold=6,  # 10 + 30 = 40s < 150s cold load
    )
    bundle = build_inference_bundle(spec)
    # Strip /dev/shm volume to trigger K8S-SHM-001
    dep = next(d for d in bundle if d["kind"] == "Deployment")
    dep["spec"]["template"]["spec"]["volumes"] = [
        v for v in dep["spec"]["template"]["spec"]["volumes"] if v["name"] != "dshm"
    ]
    report = lint_manifests(bundle, expected_cold_load_s=150)
    rule_ids = {f.rule_id for f in report.findings}
    assert "K8S-PROBE-001" in rule_ids
    assert "K8S-SHM-001" in rule_ids


def test_linter_flags_legacy_ingress_and_httproute_without_timeouts() -> None:
    docs = [
        {"apiVersion": "networking.k8s.io/v1", "kind": "Ingress", "metadata": {"name": "old"}},
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "HTTPRoute",
            "metadata": {"name": "no-timeout"},
            "spec": {"rules": [{"backendRefs": [{"name": "svc", "port": 8000}]}]},
        },
    ]
    report = lint_manifests(docs)
    rule_ids = {f.rule_id for f in report.findings}
    assert "K8S-NET-001" in rule_ids
    assert "K8S-NET-002" in rule_ids


def test_cluster_node_allocatable_arithmetic() -> None:
    node = ClusterNode(
        name="gpu-0",
        zone="z1",
        cpu_capacity_m=128_000,
        mem_capacity_gib=1024.0,
        gpu_capacity=8,
        kube_reserved_cpu_m=2000,
        system_reserved_cpu_m=2000,
        kube_reserved_mem_gib=16.0,
        system_reserved_mem_gib=16.0,
        eviction_hard_mem_gib=4.0,
    )
    assert node.allocatable_cpu_m == 124_000
    assert node.allocatable_mem_gib == 988.0


def test_scheduler_binpack_vs_spread_gpu_fragmentation() -> None:
    nodes = [
        ClusterNode(
            name=f"gpu-{i}",
            zone="az-a" if i < 2 else "az-b",
            cpu_capacity_m=128_000,
            mem_capacity_gib=1024.0,
            gpu_capacity=8,
        )
        for i in range(4)
    ]
    pods = [
        PodSpecSim(name=f"p1-{i}", workload="s1", cpu_req_m=8000, mem_req_gib=64.0, gpu_req=1)
        for i in range(20)
    ] + [
        PodSpecSim(name=f"p4-{j}", workload="tp4", cpu_req_m=32000, mem_req_gib=256.0, gpu_req=4)
        for j in range(3)
    ]

    rep_least = simulate_scheduling(nodes, pods, strategy="LeastAllocated")
    rep_most = simulate_scheduling(nodes, pods, strategy="MostAllocated")

    assert rep_least.scheduled_count == 20
    assert rep_least.pending_count == 3
    assert rep_least.stranded_for_tp4 == 12
    assert rep_least.largest_contiguous_gpu_block == 3

    assert rep_most.scheduled_count == 23
    assert rep_most.pending_count == 0
    assert rep_most.stranded_for_tp4 == 0
    assert rep_most.allocated_gpus == 32


def test_scheduler_taints_unschedulable_and_topology_spread() -> None:
    nodes = [
        ClusterNode(
            name="gpu-tainted",
            zone="az-a",
            cpu_capacity_m=32000,
            mem_capacity_gib=256.0,
            gpu_capacity=4,
            taints=[{"key": "nvidia.com/gpu", "value": "true", "effect": "NoSchedule"}],
        ),
        ClusterNode(
            name="cpu-cordoned",
            zone="az-a",
            cpu_capacity_m=32000,
            mem_capacity_gib=128.0,
            gpu_capacity=0,
            unschedulable=True,
        ),
        ClusterNode(
            name="cpu-a",
            zone="az-a",
            cpu_capacity_m=32000,
            mem_capacity_gib=128.0,
            gpu_capacity=0,
        ),
        ClusterNode(
            name="cpu-b",
            zone="az-b",
            cpu_capacity_m=32000,
            mem_capacity_gib=128.0,
            gpu_capacity=0,
        ),
    ]
    pods = [
        PodSpecSim(name="gw-0", workload="gw", cpu_req_m=4000, mem_req_gib=8.0, gpu_req=0, spread_max_skew=1),
        PodSpecSim(name="gw-1", workload="gw", cpu_req_m=4000, mem_req_gib=8.0, gpu_req=0, spread_max_skew=1),
        PodSpecSim(name="bad-gpu", workload="bad", cpu_req_m=4000, mem_req_gib=32.0, gpu_req=1, tolerations=[]),
    ]
    rep = simulate_scheduling(nodes, pods, strategy="MostAllocated")
    assert rep.scheduled_count == 2
    assert rep.pending_count == 1
    assert rep.zone_distribution == {"az-a": 1, "az-b": 1}
    assert rep.decisions[2].scheduled is False
    assert "untolerated-taint" in rep.decisions[2].reason


def test_scheduler_invalid_strategy_raises() -> None:
    with pytest.raises(ValueError):
        simulate_scheduling([], [], strategy="RandomPlacement")


def test_cold_start_binary_vs_decimal_bandwidth_math() -> None:
    # 18 GiB = 18 * 2^30 bytes = 19,327,352,832 bytes
    # 1000 Mbps = 125,000,000 bytes/s -> 154.618822656 s
    # 30.7 GB / 5.0 GB/s = 6.14 s
    res = compute_cold_start_timeline(
        scenario="check",
        uncached_image_gib=18.0,
        registry_bandwidth_mbps=1000.0,
        weights_gb=30.7,
        storage_read_gb_per_s=5.0,
        engine_warmup_s=18.0,
        schedule_s=1.5,
        probe_ready_s=10.0,
    )
    assert res.image_pull_s == pytest.approx(154.618822656, rel=1e-6)
    assert res.weight_load_s == pytest.approx(6.14, rel=1e-6)
    assert res.total_ready_s == pytest.approx(190.258822656, rel=1e-6)

    with pytest.raises(ValueError):
        compute_cold_start_timeline("bad", 10.0, 0.0, 10.0, 1.0)


def test_probe_crashloop_simulation_and_startup_guard() -> None:
    crash = simulate_probe_crashloop(
        cold_load_s=140.8,
        liveness_initial_delay_s=30,
        liveness_period_s=10,
        liveness_failure_threshold=3,
        cycles=5,
    )
    assert crash["enters_crashloop"] is True
    assert crash["boot_budget_s"] == 60
    assert crash["backoff_schedule_s"] == [10, 20, 40, 80, 160]
    assert crash["wasted_s"] == 610

    safe = simulate_probe_crashloop(
        cold_load_s=140.8,
        liveness_initial_delay_s=30,
        liveness_period_s=10,
        liveness_failure_threshold=3,
        startup_period_s=10,
        startup_failure_threshold=36,
    )
    assert safe["enters_crashloop"] is False
    assert safe["restarts"] == 0
    assert safe["ready_at_s"] == pytest.approx(140.8, rel=1e-6)


def test_gitops_reconciliation_modes() -> None:
    argo = simulate_gitops_reconciliation("argo-selfheal-watch", 35.64)
    flux = simulate_gitops_reconciliation("flux-poll-reconcile", 35.64, poll_interval_s=180.0)
    manual = simulate_gitops_reconciliation("manual-bare-vm", 35.64)

    assert argo.self_healed is True
    assert argo.total_heal_s < flux.total_heal_s
    assert flux.drift_detected_s == pytest.approx(90.0)
    assert manual.self_healed is False
    assert manual.total_heal_s == float("inf")

    with pytest.raises(ValueError):
        simulate_gitops_reconciliation("unknown-mode", 10.0)


def test_k8s_adoption_breakeven_cases() -> None:
    nilgiri = compute_k8s_adoption_breakeven("Nilgiri Labs", engineers=6, service_env_units=3)
    saffron = compute_k8s_adoption_breakeven("Saffron Ledger", engineers=45, service_env_units=16)
    aldermoor = compute_k8s_adoption_breakeven(
        "Aldermoor", engineers=14, service_env_units=4, airgap_audit_mandate=True
    )

    assert saffron.breakeven_units == pytest.approx(0.70 / 0.075, rel=1e-6)
    assert nilgiri.oncall_feasible is False
    assert nilgiri.recommendation.startswith("REJECT_K8S")
    assert nilgiri.k8s_monthly_usd > nilgiri.vm_monthly_usd

    assert saffron.oncall_feasible is True
    assert saffron.recommendation.startswith("ADOPT_K8S")
    assert saffron.k8s_monthly_usd < saffron.vm_monthly_usd
    assert (saffron.vm_monthly_usd - saffron.k8s_monthly_usd) == pytest.approx(1414.50, abs=0.05)

    assert aldermoor.recommendation.startswith("ADOPT_AIRGAP_K8S")


def test_k8s_adoption_invalid_slope_raises() -> None:
    with pytest.raises(ValueError):
        compute_k8s_adoption_breakeven("Bad", engineers=20, service_env_units=10, vm_per_unit_fte=0.03, k8s_per_unit_fte=0.05)


def test_apply_kustomize_overlay_namespace_skips_cluster_scoped_gatewayclass() -> None:
    spec = InferenceWorkloadSpec(name="ns-check", replicas=2, gpus_per_pod=1)
    base = build_inference_bundle(spec)
    over = apply_kustomize_overlay(base, {}, namespace_override="custom-ns")
    gw_class = next(d for d in over if d["kind"] == "GatewayClass")
    assert "namespace" not in gw_class["metadata"]
    dep = next(d for d in over if d["kind"] == "Deployment")
    assert dep["metadata"]["namespace"] == "custom-ns"


def test_unsupported_workload_kind_raises() -> None:
    bad_spec = InferenceWorkloadSpec(name="bad", kind="CronJob")
    with pytest.raises(ValueError):
        build_inference_bundle(bad_spec)


def test_lab_runner_end_to_end_and_summary_schema() -> None:
    code_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(code_root / "labs" / "ch71" / "run_ch71.py")],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = code_root / "runs" / "ch71" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 71
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_b_linter_qos"]["naive_lift_and_shift"]["passed"] is False
    assert data["section_b_linter_qos"]["prod_saffron"]["passed"] is True
    assert data["section_b_linter_qos"]["prod_aldermoor_airgap"]["passed"] is True
    assert data["section_c_scheduler"]["least_allocated_default"]["stranded_for_tp4"] == 12
    assert data["section_c_scheduler"]["most_allocated_binpack"]["stranded_for_tp4"] == 0
    assert data["section_d_cold_start_and_gitops"]["probe_crashloop_without_startup"]["enters_crashloop"] is True
    assert data["section_d_cold_start_and_gitops"]["probe_with_startup_guard"]["enters_crashloop"] is False
    assert data["section_e_adoption_breakeven"]["cases"]["nilgiri_labs"]["recommendation"].startswith("REJECT_K8S")
    assert data["section_e_adoption_breakeven"]["cases"]["saffron_ledger"]["recommendation"].startswith("ADOPT_K8S")
    assert data["section_e_adoption_breakeven"]["cases"]["aldermoor_airgap"]["recommendation"].startswith("ADOPT_AIRGAP_K8S")
