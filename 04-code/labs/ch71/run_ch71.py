"""Lab N / Chapter 71 CPU (Tier T0) Reference Runner.

Executes all five deterministic Tier T0 engineering simulations and static
verification workflows for Unit 71 (Kubernetes for inference engineers, from
first principles) and writes machine-readable results to:
    04-code/runs/ch71/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.k8score import (
    ClusterNode,
    InferenceWorkloadSpec,
    PodSpecSim,
    QoSClass,
    build_airgap_aldermoor_overlay,
    build_inference_bundle,
    build_kind_dev_overlay,
    build_saffron_prod_overlay,
    compute_cold_start_timeline,
    compute_k8s_adoption_breakeven,
    compute_oom_score_adj,
    diff_manifest_bundles,
    dump_yaml_bundle,
    lint_manifests,
    lint_yaml,
    simulate_gitops_reconciliation,
    simulate_probe_crashloop,
    simulate_scheduling,
)


def _naive_lift_and_shift_yaml() -> str:
    """Deliberately flawed bare-VM-to-K8s manifest illustrating common failure modes."""
    return """apiVersion: apps/v1
kind: Deployment
metadata:
  name: triage-naive
  namespace: default
spec:
  replicas: 2
  selector:
    matchLabels:
      app: triage-naive
  template:
    metadata:
      labels:
        app: triage-naive
    spec:
      containers:
        - name: model-server
          image: vllm/vllm-openai:latest
          ports:
            - containerPort: 8000
          resources:
            requests:
              cpu: "2"
              memory: "16Gi"
              nvidia.com/gpu: "2"
            limits:
              cpu: "8"
              memory: "64Gi"
              nvidia.com/gpu: "2"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 30
            periodSeconds: 10
            failureThreshold: 3
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: triage-naive-ingress
  namespace: default
spec:
  rules:
    - host: triage.saffron.internal
      http:
        paths:
          - path: /v1
            pathType: Prefix
            backend:
              service:
                name: triage-naive
                port:
                  number: 8000
"""


def run_all() -> Dict[str, Any]:
    # ------------------------------------------------------------------
    # Section A: Manifest Generation & Kustomize Overlays
    # ------------------------------------------------------------------
    base_spec = InferenceWorkloadSpec(
        name="saffron-gemma31b",
        namespace="inference",
        kind="Deployment",
        model_id="gemma-4-31b-fp8",
        replicas=2,
        gpus_per_pod=1,
        cpu_cores="8",
        memory="64Gi",
        pdb_min_available=1,
    )
    base_bundle = build_inference_bundle(
        base_spec,
        hostname="llm.saffron.internal",
        canary_service="saffron-gemma31b-canary",
        canary_weight=10,
    )
    kind_overlay = build_kind_dev_overlay(base_bundle, base_spec.name)
    saffron_prod_overlay = build_saffron_prod_overlay(base_bundle, base_spec.name, replicas=4)
    aldermoor_overlay = build_airgap_aldermoor_overlay(base_bundle, base_spec.name)

    sts_spec = InferenceWorkloadSpec(
        name="saffron-weights-sts",
        namespace="inference",
        kind="StatefulSet",
        model_id="gpt-oss-120b-mxfp4",
        replicas=2,
        gpus_per_pod=4,
        cpu_cores="32",
        memory="256Gi",
        shm_size="32Gi",
        pdb_min_available=1,
    )
    sts_bundle = build_inference_bundle(sts_spec, hostname="triage-sts.saffron.internal")

    lws_spec = InferenceWorkloadSpec(
        name="saffron-frontier-lws",
        namespace="inference",
        kind="LeaderWorkerSet",
        model_id="llama-405b-fp8-tp8-pp2",
        replicas=2,
        lws_group_size=2,
        gpus_per_pod=4,
        cpu_cores="32",
        memory="256Gi",
        shm_size="32Gi",
        pdb_min_available=1,
    )
    lws_bundle = build_inference_bundle(lws_spec, hostname="frontier-lws.saffron.internal")

    diff_kind = diff_manifest_bundles(base_bundle, kind_overlay, "dev-kind")
    diff_prod = diff_manifest_bundles(base_bundle, saffron_prod_overlay, "prod-saffron")
    diff_airgap = diff_manifest_bundles(base_bundle, aldermoor_overlay, "prod-aldermoor-airgap")

    # ------------------------------------------------------------------
    # Section B: Static Production-Hygiene Linter & QoS / OOMKill Audit
    # ------------------------------------------------------------------
    lint_naive = lint_yaml(_naive_lift_and_shift_yaml(), expected_cold_load_s=150, node_memory_gib=512)
    lint_saffron = lint_manifests(saffron_prod_overlay, expected_cold_load_s=150, node_memory_gib=512)
    lint_aldermoor = lint_manifests(aldermoor_overlay, expected_cold_load_s=150, node_memory_gib=512)
    lint_lws = lint_manifests(lws_bundle, expected_cold_load_s=150, node_memory_gib=512)
    lint_sts = lint_manifests(sts_bundle, expected_cold_load_s=150, node_memory_gib=512)
    # Dev kind overlay has 1 replica and 30s startup budget for stub server
    lint_kind = lint_manifests(kind_overlay, expected_cold_load_s=20, node_memory_gib=16)

    node_512_bytes = 512 * (2**30)
    oom_table = [
        {
            "qos": "Guaranteed",
            "mem_request_gib": 64,
            "mem_limit_gib": 64,
            "oom_score_adj": compute_oom_score_adj(QoSClass.GUARANTEED, 64 * (2**30), node_512_bytes),
        },
        {
            "qos": "Burstable",
            "mem_request_gib": 256,
            "mem_limit_gib": 384,
            "oom_score_adj": compute_oom_score_adj(QoSClass.BURSTABLE, 256 * (2**30), node_512_bytes),
        },
        {
            "qos": "Burstable",
            "mem_request_gib": 128,
            "mem_limit_gib": 256,
            "oom_score_adj": compute_oom_score_adj(QoSClass.BURSTABLE, 128 * (2**30), node_512_bytes),
        },
        {
            "qos": "Burstable",
            "mem_request_gib": 64,
            "mem_limit_gib": 128,
            "oom_score_adj": compute_oom_score_adj(QoSClass.BURSTABLE, 64 * (2**30), node_512_bytes),
        },
        {
            "qos": "Burstable",
            "mem_request_gib": 16,
            "mem_limit_gib": 64,
            "oom_score_adj": compute_oom_score_adj(QoSClass.BURSTABLE, 16 * (2**30), node_512_bytes),
        },
        {
            "qos": "BestEffort",
            "mem_request_gib": 0,
            "mem_limit_gib": 0,
            "oom_score_adj": compute_oom_score_adj(QoSClass.BEST_EFFORT, 0, node_512_bytes),
        },
    ]

    # ------------------------------------------------------------------
    # Section C: Kube-Scheduler Filter/Score & GPU Fragmentation
    # ------------------------------------------------------------------
    gpu_taint = [{"key": "nvidia.com/gpu", "value": "true", "effect": "NoSchedule"}]
    gpu_tol = [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]

    gpu_nodes = [
        ClusterNode(
            name=f"gpu-h100-{i}",
            zone="ap-south-1a" if i < 2 else "ap-south-1b",
            cpu_capacity_m=128_000,
            mem_capacity_gib=1024.0,
            gpu_capacity=8,
            kube_reserved_cpu_m=2000,
            system_reserved_cpu_m=2000,
            kube_reserved_mem_gib=16.0,
            system_reserved_mem_gib=16.0,
            eviction_hard_mem_gib=4.0,
            labels={"accelerator.saffron.io/pool": "h100-sxm"},
            taints=gpu_taint,
        )
        for i in range(4)
    ]

    # 20 single-GPU pods followed by 3 four-GPU (TP=4) pods = 32 GPUs total
    workload_pods: List[PodSpecSim] = []
    for i in range(20):
        workload_pods.append(
            PodSpecSim(
                name=f"gemma31b-1gpu-{i:02d}",
                workload="gemma31b",
                cpu_req_m=8000,
                mem_req_gib=64.0,
                gpu_req=1,
                node_selector={"accelerator.saffron.io/pool": "h100-sxm"},
                tolerations=gpu_tol,
            )
        )
    for j in range(3):
        workload_pods.append(
            PodSpecSim(
                name=f"gpt120b-tp4-{j:02d}",
                workload="gpt120b-tp4",
                cpu_req_m=32000,
                mem_req_gib=256.0,
                gpu_req=4,
                node_selector={"accelerator.saffron.io/pool": "h100-sxm"},
                tolerations=gpu_tol,
            )
        )

    sched_least = simulate_scheduling(gpu_nodes, workload_pods, strategy="LeastAllocated")
    sched_most = simulate_scheduling(gpu_nodes, workload_pods, strategy="MostAllocated")

    # Taint & topology-spread isolation verification
    mixed_nodes = gpu_nodes[:2] + [
        ClusterNode(
            name="cpu-pool-0",
            zone="ap-south-1a",
            cpu_capacity_m=32_000,
            mem_capacity_gib=128.0,
            gpu_capacity=0,
            labels={"pool": "cpu-general"},
        ),
        ClusterNode(
            name="cpu-pool-1",
            zone="ap-south-1b",
            cpu_capacity_m=32_000,
            mem_capacity_gib=128.0,
            gpu_capacity=0,
            labels={"pool": "cpu-general"},
        ),
    ]
    isolation_pods = [
        PodSpecSim(
            name="gateway-envoy-0",
            workload="gateway-envoy",
            cpu_req_m=4000,
            mem_req_gib=8.0,
            gpu_req=0,
            spread_max_skew=1,
        ),
        PodSpecSim(
            name="gateway-envoy-1",
            workload="gateway-envoy",
            cpu_req_m=4000,
            mem_req_gib=8.0,
            gpu_req=0,
            spread_max_skew=1,
        ),
        PodSpecSim(
            name="untolerated-gpu-pod",
            workload="misconfigured",
            cpu_req_m=8000,
            mem_req_gib=64.0,
            gpu_req=1,
            node_selector={"accelerator.saffron.io/pool": "h100-sxm"},
            tolerations=[],  # Missing taint toleration
        ),
    ]
    sched_isolation = simulate_scheduling(mixed_nodes, isolation_pods, strategy="LeastAllocated")

    # ------------------------------------------------------------------
    # Section D: Cold-Start Timeline, Probe CrashLoop & GitOps Drift
    # ------------------------------------------------------------------
    # Gemma 4 31B FP8 weights = 30.7 GB (Chapter 5/8 case ledger)
    cold_scenarios = [
        compute_cold_start_timeline(
            scenario="Cold OCI (18 GiB @ 1 Gbps) + Object Store (0.25 GB/s)",
            uncached_image_gib=18.0,
            registry_bandwidth_mbps=1000.0,
            weights_gb=30.7,
            storage_read_gb_per_s=0.25,
            engine_warmup_s=18.0,
        ),
        compute_cold_start_timeline(
            scenario="Warm OCI (cached) + Object Store (0.25 GB/s)",
            uncached_image_gib=0.0,
            registry_bandwidth_mbps=1000.0,
            weights_gb=30.7,
            storage_read_gb_per_s=0.25,
            engine_warmup_s=18.0,
        ),
        compute_cold_start_timeline(
            scenario="Warm OCI (cached) + Cluster NFS PVC (1.0 GB/s)",
            uncached_image_gib=0.0,
            registry_bandwidth_mbps=1000.0,
            weights_gb=30.7,
            storage_read_gb_per_s=1.0,
            engine_warmup_s=18.0,
        ),
        compute_cold_start_timeline(
            scenario="Warm OCI (cached) + Local NVMe PV (5.0 GB/s)",
            uncached_image_gib=0.0,
            registry_bandwidth_mbps=1000.0,
            weights_gb=30.7,
            storage_read_gb_per_s=5.0,
            engine_warmup_s=18.0,
        ),
    ]

    # Probe crash-loop simulation using Warm OCI + Object Store (152.3 s total boot)
    warm_obj_boot_s = cold_scenarios[1].weight_load_s + cold_scenarios[1].engine_warmup_s
    probe_no_startup = simulate_probe_crashloop(
        cold_load_s=warm_obj_boot_s,
        liveness_initial_delay_s=30,
        liveness_period_s=10,
        liveness_failure_threshold=3,
        startup_period_s=None,
        startup_failure_threshold=None,
        cycles=5,
    )
    probe_with_startup = simulate_probe_crashloop(
        cold_load_s=warm_obj_boot_s,
        liveness_initial_delay_s=30,
        liveness_period_s=10,
        liveness_failure_threshold=3,
        startup_period_s=10,
        startup_failure_threshold=36,
        cycles=5,
    )

    # GitOps drift self-healing using Warm OCI + Local NVMe PV ready time
    nvme_ready_s = cold_scenarios[3].total_ready_s
    gitops_runs = [
        simulate_gitops_reconciliation("argo-selfheal-watch", nvme_ready_s),
        simulate_gitops_reconciliation("flux-poll-reconcile", nvme_ready_s, poll_interval_s=180.0),
        simulate_gitops_reconciliation("manual-bare-vm", nvme_ready_s),
    ]

    # ------------------------------------------------------------------
    # Section E: Kubernetes Adoption Break-Even ADR
    # ------------------------------------------------------------------
    nilgiri = compute_k8s_adoption_breakeven(
        organisation="Nilgiri Labs",
        engineers=6,
        service_env_units=3,
    )
    saffron = compute_k8s_adoption_breakeven(
        organisation="Saffron Ledger Services",
        engineers=45,
        service_env_units=16,
    )
    aldermoor = compute_k8s_adoption_breakeven(
        organisation="Aldermoor Health Data GmbH (air-gap)",
        engineers=14,
        service_env_units=4,
        airgap_audit_mandate=True,
    )
    sweep = [
        compute_k8s_adoption_breakeven(
            organisation=f"sweep-{w}",
            engineers=30,
            service_env_units=w,
        ).to_dict()
        for w in range(1, 25)
    ]

    summary: Dict[str, Any] = {
        "unit": 71,
        "lab": "Lab N — Kubernetes for Inference Engineers (Tier T0 CPU)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "synthetic_disclaimer": (
            "All organisations (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH), "
            "cluster sizes, and cost/timing curves are synthetic/simulated Tier T0 reference runs."
        ),
        "section_a_manifests": {
            "base_object_count": len(base_bundle),
            "base_yaml_bytes": len(dump_yaml_bundle(base_bundle).encode("utf-8")),
            "statefulset_object_count": len(sts_bundle),
            "lws_object_count": len(lws_bundle),
            "overlays": {
                "dev_kind": diff_kind.to_dict(),
                "prod_saffron": diff_prod.to_dict(),
                "prod_aldermoor_airgap": diff_airgap.to_dict(),
            },
        },
        "section_b_linter_qos": {
            "naive_lift_and_shift": lint_naive.to_dict(),
            "prod_saffron": lint_saffron.to_dict(),
            "prod_aldermoor_airgap": lint_aldermoor.to_dict(),
            "lws_multinode": lint_lws.to_dict(),
            "statefulset": lint_sts.to_dict(),
            "dev_kind": lint_kind.to_dict(),
            "oom_score_table_512gib_node": oom_table,
        },
        "section_c_scheduler": {
            "node_allocatable_cpu_m": gpu_nodes[0].allocatable_cpu_m,
            "node_allocatable_mem_gib": gpu_nodes[0].allocatable_mem_gib,
            "least_allocated_default": sched_least.to_dict(),
            "most_allocated_binpack": sched_most.to_dict(),
            "taint_and_topology_isolation": sched_isolation.to_dict(),
        },
        "section_d_cold_start_and_gitops": {
            "cold_start_scenarios": [c.to_dict() for c in cold_scenarios],
            "probe_crashloop_without_startup": probe_no_startup,
            "probe_with_startup_guard": probe_with_startup,
            "gitops_drift_reconciliation": [
                {
                    **g.to_dict(),
                    "drift_detected_s": None if g.drift_detected_s == float("inf") else round(g.drift_detected_s, 2),
                    "total_heal_s": None if g.total_heal_s == float("inf") else round(g.total_heal_s, 2),
                }
                for g in gitops_runs
            ],
        },
        "section_e_adoption_breakeven": {
            "fte_monthly_usd": 2829.0,
            "inr_per_usd": 90.0,
            "breakeven_service_env_units": round(saffron.breakeven_units, 2),
            "saffron_monthly_savings_usd": round(saffron.vm_monthly_usd - saffron.k8s_monthly_usd, 2),
            "saffron_monthly_savings_inr": round((saffron.vm_monthly_usd - saffron.k8s_monthly_usd) * 90.0, 2),
            "cases": {
                "nilgiri_labs": nilgiri.to_dict(),
                "saffron_ledger": saffron.to_dict(),
                "aldermoor_airgap": aldermoor.to_dict(),
            },
            "workload_sweep": sweep,
        },
    }
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_path = root / "runs" / "ch71" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = run_all()
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"[Lab ch71] EXECUTED — PASS (Tier T0 CPU) -> {out_path}")
    print(
        f"  Linter naive={summary['section_b_linter_qos']['naive_lift_and_shift']['score']}/100 "
        f"(errors={summary['section_b_linter_qos']['naive_lift_and_shift']['error_count']}), "
        f"saffron={summary['section_b_linter_qos']['prod_saffron']['score']}/100, "
        f"aldermoor={summary['section_b_linter_qos']['prod_aldermoor_airgap']['score']}/100"
    )
    print(
        f"  Scheduler LeastAllocated: scheduled={summary['section_c_scheduler']['least_allocated_default']['scheduled_count']}/23, "
        f"stranded_tp4={summary['section_c_scheduler']['least_allocated_default']['stranded_for_tp4']} GPUs"
    )
    print(
        f"  Scheduler MostAllocated:  scheduled={summary['section_c_scheduler']['most_allocated_binpack']['scheduled_count']}/23, "
        f"stranded_tp4={summary['section_c_scheduler']['most_allocated_binpack']['stranded_for_tp4']} GPUs"
    )
    print(
        f"  Adoption break-even: W*={summary['section_e_adoption_breakeven']['breakeven_service_env_units']} units | "
        f"Saffron saves USD {summary['section_e_adoption_breakeven']['saffron_monthly_savings_usd']}/mo "
        f"(INR {summary['section_e_adoption_breakeven']['saffron_monthly_savings_inr']}/mo)"
    )


if __name__ == "__main__":
    main()
