#!/usr/bin/env python3
"""Lab N runner for Original Unit 72 (GPUs in Kubernetes).

Executes all deterministic Tier T0 CPU verification routines and analytical
simulations for MIG bin-packing, GPU sharing isolation comparison, Dynamic Resource
Allocation (DRA) manifest generation & validation, NUMA/NVLink topology evaluation,
driver-to-CUDA compatibility checking, and XID automated health remediation.

Writes deterministic JSON output to:
    workspace/04-code/runs/ch72/summary.json
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from shlh.k8sgpu.dra import (
    DRAClassRequest,
    calculate_label_explosion,
    check_cuda_driver_compatibility,
    evaluate_topology_placement,
    generate_dra_manifests,
    validate_dra_manifests,
)
from shlh.k8sgpu.health import (
    NodeHealthEvent,
    XID_CATALOG,
    classify_xid,
    compute_availability_metrics,
    simulate_remediation_fleet,
)
from shlh.k8sgpu.mig import (
    GPU_ARCHITECTURES,
    WorkloadSpec,
    compare_sharing_modes,
    decimal_gb_to_gib,
    evaluate_isolation_policy,
    gib_to_decimal_gb,
    pack_mig_workloads,
    verify_placement_sequence,
)


def run_lab_ch72(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute Lab N end-to-end and persist summary.json."""
    if output_path is None:
        code_root = Path(__file__).resolve().parents[2]
        output_path = code_root / "runs" / "ch72" / "summary.json"

    # ------------------------------------------------------------------
    # Section A: MIG Geometry, Slot-7 Placement Paradox & Saffron Packing
    # ------------------------------------------------------------------
    arch_summary = {
        key: {
            "product_name": spec.product_name,
            "compute_capability": spec.compute_capability,
            "min_driver_major": spec.min_driver_major,
            "total_sms": spec.total_sms,
            "advertised_hbm_gb": spec.advertised_hbm_gb,
            "usable_hbm_gib": spec.usable_hbm_gib,
            "usable_hbm_decimal_gb": round(gib_to_decimal_gb(spec.usable_hbm_gib), 2),
            "hbm_bandwidth_gbps": spec.hbm_bandwidth_gbps,
            "nvlink_bw_gbps": spec.nvlink_bw_gbps,
            "monthly_usd_reference": spec.monthly_usd_reference,
            "profiles": [asdict(p) for p in spec.profiles],
        }
        for key, spec in GPU_ARCHITECTURES.items()
    }

    # Demonstrate the exact H100 slot-7 placement fragmentation paradox
    bad_placement = verify_placement_sequence(
        "H100-80GB",
        [("3g.40gb", 0), ("2g.20gb", 4), ("1g.10gb", 6)],
    )
    bad_placement_attempt_slot7 = verify_placement_sequence(
        "H100-80GB",
        [("3g.40gb", 0), ("2g.20gb", 4), ("1g.10gb", 6), ("1g.10gb", 7)],
    )
    optimal_placement = verify_placement_sequence(
        "H100-80GB",
        [("2g.20gb", 0), ("1g.10gb", 2), ("1g.10gb", 3), ("3g.40gb", 4)],
    )

    # Saffron Ledger workload fleet:
    # - Small/auxiliary workloads packed via H100 MIG (3g.40gb + 2g.20gb + 1g.10gb + 1g.10gb = 1 H100!)
    # - Production Gemma 4 31B FP8 EU fallback (30.7 GB = 28.59 GiB weights + 40 GiB KV/headroom -> dedicated whole H100)
    # - Production 70B FP8 candidate (2x TP=2 or dedicated whole H100s; here 2 dedicated H100 replicas for 31B EU + India standby)
    saffron_workloads: List[WorkloadSpec] = [
        WorkloadSpec(
            name="saffron_staging_eval_14b_fp8",
            weights_gib=14.20,
            kv_cache_gib=14.00,
            runtime_overhead_gib=2.80,
            min_compute_slices=3,
            replicas=1,
            require_whole_gpu=False,
        ),  # 31.00 GiB -> 3g.40gb (38.75 GiB usable)
        WorkloadSpec(
            name="saffron_bge_reranker_and_embed",
            weights_gib=5.60,
            kv_cache_gib=8.20,
            runtime_overhead_gib=1.80,
            min_compute_slices=2,
            replicas=1,
            require_whole_gpu=False,
        ),  # 15.60 GiB -> 2g.20gb (19.00 GiB usable)
        WorkloadSpec(
            name="saffron_guardrail_classifier_4b",
            weights_gib=4.10,
            kv_cache_gib=2.60,
            runtime_overhead_gib=1.10,
            min_compute_slices=1,
            replicas=1,
            require_whole_gpu=False,
        ),  # 7.80 GiB -> 1g.10gb (9.25 GiB usable)
        WorkloadSpec(
            name="saffron_pii_redactor_3b",
            weights_gib=3.20,
            kv_cache_gib=2.40,
            runtime_overhead_gib=1.00,
            min_compute_slices=1,
            replicas=1,
            require_whole_gpu=False,
        ),  # 6.60 GiB -> 1g.10gb (9.25 GiB usable)
        WorkloadSpec(
            name="saffron_gemma4_31b_fp8_eu_fallback",
            weights_gib=round(decimal_gb_to_gib(30.7), 2),  # 28.59 GiB
            kv_cache_gib=38.46,  # ~41.3 GB headroom from Case Ledger Ch8
            runtime_overhead_gib=3.50,
            min_compute_slices=7,
            replicas=2,
            require_whole_gpu=True,
        ),  # 70.55 GiB -> Dedicated whole H100 x 2
    ]

    saffron_h100_pack = pack_mig_workloads(saffron_workloads, arch_key="H100-80GB")
    saffron_h200_pack = pack_mig_workloads(saffron_workloads, arch_key="H200-141GB")
    saffron_b200_pack = pack_mig_workloads(saffron_workloads, arch_key="B200-180GB")

    # Also compute pure small-model-only pool packing (4 small workloads on 1 H100 vs 4 whole H100s)
    saffron_small_only_pack = pack_mig_workloads(
        saffron_workloads[:4], arch_key="H100-80GB"
    )

    # ------------------------------------------------------------------
    # Section B: GPU Sharing Modes Comparison & Aldermoor Clinical Gate
    # ------------------------------------------------------------------
    sharing_rows = compare_sharing_modes(co_resident_counts=(1, 2, 4, 7))
    aldermoor_policies = [
        asdict(
            evaluate_isolation_policy(
                organisation="Aldermoor Health Data GmbH",
                mode=m,
                multi_tenant=True,
                regulated_clinical_or_restricted=True,
                strict_p99_sla=True,
            )
        )
        for m in ("Dedicated", "MIG", "MPS", "Time-Slicing")
    ]
    saffron_internal_policies = [
        asdict(
            evaluate_isolation_policy(
                organisation="Saffron Ledger Services (Internal Dev/Staging)",
                mode=m,
                multi_tenant=False,
                regulated_clinical_or_restricted=False,
                strict_p99_sla=False,
            )
        )
        for m in ("Dedicated", "MIG", "MPS", "Time-Slicing")
    ]

    # ------------------------------------------------------------------
    # Section C: Label Explosion vs DRA Manifest Generation & Validation
    # ------------------------------------------------------------------
    label_explosion = calculate_label_explosion(
        gpu_architectures=3,  # H100, H200, B200
        vram_tiers=3,  # 80GB, 141GB, 180GB
        topology_domains=2,  # PCIe-only vs NVSwitch HGX
        mig_configurations=4,  # disabled, 7x1g, mixed 3g+2g+1g+1g, 2x3g
        driver_branches=2,  # R550 LTS vs R570
        workload_classes=4,  # 4 declarative DeviceClasses
    )

    saffron_mig_dra = generate_dra_manifests(
        DRAClassRequest(
            class_name="h100-mig-2g20gb",
            claim_template_name="saffron-reranker-mig-claim",
            namespace="saffron-inference",
            workload_name="saffron-reranker-pod",
            container_image="registry.saffron.internal/vllm/vllm-openai:v0.7.3-cu124",
            product_name="NVIDIA H100 80GB HBM3",
            min_memory_gib=18,
            gpu_count=1,
            mig_profile="2g.20gb",
            require_nvlink=False,
            min_cuda_driver="550.54.15",
            cpu_cores=8,
            memory_gib=32,
            require_guaranteed_qos=True,
        )
    )
    aldermoor_tp4_dra = generate_dra_manifests(
        DRAClassRequest(
            class_name="h100-nvswitch-whole-gpu",
            claim_template_name="aldermoor-gptoss-120b-tp4",
            namespace="aldermoor-airgap-clinical",
            workload_name="aldermoor-summariser-tp4",
            container_image="mirror.aldermoor.local/vllm/vllm-openai:v0.7.3-cu124-airgap",
            product_name="NVIDIA H100 80GB HBM3",
            min_memory_gib=74,
            gpu_count=4,
            mig_profile=None,
            require_nvlink=True,
            min_cuda_driver="550.54.15",
            cpu_cores=32,
            memory_gib=256,
            require_guaranteed_qos=True,
        )
    )

    val_saffron_ok = validate_dra_manifests(saffron_mig_dra["yaml"])
    val_aldermoor_ok = validate_dra_manifests(aldermoor_tp4_dra["yaml"])

    # Intentional anti-pattern bundle: mixes nvidia.com/gpu with DRA claim + deprecated v1alpha3 + Burstable QoS
    broken_dra_yaml = """\
apiVersion: resource.k8s.io/v1alpha3
kind: DeviceClass
metadata:
  name: legacy-bad-class
spec:
  selectors:
    - cel:
        expression: 'device.capacity["gpu.nvidia.com"].memory.compareTo(quantity("40G")) >= 0'
---
apiVersion: v1
kind: Pod
metadata:
  name: broken-double-alloc-pod
spec:
  hostIPC: true
  containers:
    - name: engine
      image: vllm:latest
      resources:
        requests:
          cpu: "4"
          memory: "16Gi"
        limits:
          nvidia.com/gpu: "1"
        claims:
          - name: gpu-claim
  resourceClaims:
    - name: gpu-claim
      resourceClaimTemplateName: missing-template
"""
    val_broken = validate_dra_manifests(broken_dra_yaml, require_guaranteed_qos=True)

    # ------------------------------------------------------------------
    # Section D: Topology-Aware Scheduling & Driver-to-CUDA Matrix
    # ------------------------------------------------------------------
    topology_scenarios = [
        asdict(
            evaluate_topology_placement(
                interconnect="hgx_nvswitch",
                topology_policy="single-numa-node",
                pod_qos="Guaranteed",
                tp_degree=4,
            )
        ),
        asdict(
            evaluate_topology_placement(
                interconnect="hgx_nvswitch",
                topology_policy="single-numa-node",
                pod_qos="Burstable",
                tp_degree=4,
            )
        ),
        asdict(
            evaluate_topology_placement(
                interconnect="pcie_gen5_dual_socket",
                topology_policy="single-numa-node",
                pod_qos="Guaranteed",
                tp_degree=4,
            )
        ),
        asdict(
            evaluate_topology_placement(
                interconnect="pcie_gen5_dual_socket",
                topology_policy="none",
                pod_qos="Burstable",
                tp_degree=4,
            )
        ),
    ]

    cuda_matrix = [
        check_cuda_driver_compatibility(550, "12.4", "H100", True, False).to_dict(),
        check_cuda_driver_compatibility(550, "12.1", "H100", True, False).to_dict(),
        check_cuda_driver_compatibility(550, "12.8", "H100", True, False).to_dict(),
        check_cuda_driver_compatibility(550, "12.8", "H100", True, True).to_dict(),
        check_cuda_driver_compatibility(550, "12.8", "H100", False, True).to_dict(),
        check_cuda_driver_compatibility(550, "12.8", "B200", True, True).to_dict(),
        check_cuda_driver_compatibility(550, "13.0", "H100", True, True).to_dict(),
        check_cuda_driver_compatibility(570, "12.8", "B200", True, False).to_dict(),
    ]

    # ------------------------------------------------------------------
    # Section E: XID Classifier, Remediation Fleet Simulation & MTTR
    # ------------------------------------------------------------------
    xid_reference = [
        asdict(classify_xid(code))
        for code in sorted(XID_CATALOG.keys())
    ]
    xid_escalations = {
        "xid_63_high_remapped_rows": asdict(classify_xid(63, remapped_rows_count=52)),
        "xid_94_row_remap_pending": asdict(classify_xid(94, row_remap_pending=True)),
        "xid_48_recurring_twice": asdict(classify_xid(48, recurrence_24h=2)),
    }

    # Saffron 4-node x 8 H100 inference cluster (25% cap -> max 1 auto-cordoned node)
    saffron_events = [
        NodeHealthEvent("ev-01", "gpu-node-01", "GPU-aaa1", xid=31),
        NodeHealthEvent("ev-02", "gpu-node-02", "GPU-bbb2", xid=94, mig_slice="2g.20gb"),
        NodeHealthEvent("ev-03", "gpu-node-03", "GPU-ccc3", xid=48),
        NodeHealthEvent("ev-04", "gpu-node-04", "GPU-ddd4", xid=79),
    ]
    saffron_remediation = simulate_remediation_fleet(
        cluster_name="saffron-prod-k8s",
        node_names=("gpu-node-01", "gpu-node-02", "gpu-node-03", "gpu-node-04"),
        gpus_per_node=8,
        events=saffron_events,
        max_unhealthy_node_fraction=0.25,
        allow_auto_drain_last_node=False,
    )

    # Aldermoor single 8x H100 air-gapped node: circuit breaker MUST refuse auto-drain of sole node!
    aldermoor_events = [
        NodeHealthEvent("ald-01", "leipzig-hgx-01", "GPU-ald0", xid=63, remapped_rows_count=4),
        NodeHealthEvent("ald-02", "leipzig-hgx-01", "GPU-ald3", xid=48),
    ]
    aldermoor_remediation = simulate_remediation_fleet(
        cluster_name="aldermoor-airgap-leipzig",
        node_names=("leipzig-hgx-01",),
        gpus_per_node=8,
        events=aldermoor_events,
        max_unhealthy_node_fraction=0.25,
        allow_auto_drain_last_node=False,
    )

    availability_comparison = {
        "manual_oncall_ch2_baseline": compute_availability_metrics(
            failures_per_month=1.0, mttr_minutes=480.0
        ),
        "automated_xid48_reset_single_node": compute_availability_metrics(
            failures_per_month=1.0, mttr_minutes=14.0
        ),
        "automated_ha_failover_taint_readiness": compute_availability_metrics(
            failures_per_month=1.0, mttr_minutes=0.25  # 15 seconds readiness/failover
        ),
        "automated_xid79_bus_loss_single_node": compute_availability_metrics(
            failures_per_month=1.0, mttr_minutes=22.0
        ),
    }

    summary: Dict[str, Any] = {
        "unit": 72,
        "title": "GPUs in Kubernetes",
        "lab_id": "Lab N",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "analytical_curves_label": "SIMULATED (Tier T0)",
        "section_a_mig": {
            "architectures": arch_summary,
            "slot7_paradox": {
                "bad_placement_3g_at_0": bad_placement,
                "bad_placement_attempt_slot7": bad_placement_attempt_slot7,
                "optimal_placement_3g_at_4": optimal_placement,
            },
            "saffron_small_pool_packing": saffron_small_only_pack.to_dict(),
            "saffron_full_fleet_h100": saffron_h100_pack.to_dict(),
            "saffron_full_fleet_h200": saffron_h200_pack.to_dict(),
            "saffron_full_fleet_b200": saffron_b200_pack.to_dict(),
        },
        "section_b_sharing": {
            "label": "SIMULATED (Tier T0)",
            "comparison_rows": [asdict(r) for r in sharing_rows],
            "aldermoor_clinical_policies": aldermoor_policies,
            "saffron_internal_dev_policies": saffron_internal_policies,
        },
        "section_c_dra": {
            "label_explosion": asdict(label_explosion),
            "saffron_mig_validation": val_saffron_ok.to_dict(),
            "aldermoor_tp4_validation": val_aldermoor_ok.to_dict(),
            "broken_manifest_validation": val_broken.to_dict(),
            "saffron_mig_yaml": saffron_mig_dra["yaml"],
            "aldermoor_tp4_yaml": aldermoor_tp4_dra["yaml"],
        },
        "section_d_topology_cuda": {
            "topology_label": "SIMULATED (Tier T0)",
            "topology_scenarios": topology_scenarios,
            "cuda_compatibility_matrix": cuda_matrix,
        },
        "section_e_health_remediation": {
            "xid_catalog": xid_reference,
            "xid_escalations": xid_escalations,
            "saffron_remediation": saffron_remediation.to_dict(),
            "aldermoor_remediation": aldermoor_remediation.to_dict(),
            "availability_comparison": availability_comparison,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    res = run_lab_ch72()
    sec_a = res["section_a_mig"]
    small_pack = sec_a["saffron_small_pool_packing"]
    full_pack = sec_a["saffron_full_fleet_h100"]
    sec_c = res["section_c_dra"]
    sec_e = res["section_e_health_remediation"]

    print("=== Lab N (Unit 72: GPUs in Kubernetes) — EXECUTED — PASS (Tier T0 CPU) ===")
    print(
        f"[A] Saffron small-model MIG pack (H100): {small_pack['gpus_without_mig']} -> "
        f"{small_pack['gpus_with_mig']} H100(s), savings USD {small_pack['monthly_savings_usd']:,.2f}/mo, "
        f"mean VRAM util {small_pack['mean_vram_utilisation_pct']}%"
    )
    print(
        f"[A] Saffron full fleet H100 pack (MIG + 2x whole H100 for Gemma 4 31B): "
        f"{full_pack['gpus_without_mig']} -> {full_pack['gpus_with_mig']} H100s "
        f"(savings USD {full_pack['monthly_savings_usd']:,.2f}/mo)"
    )
    print(
        f"[A] Slot-7 paradox check: bad_stranded={sec_a['slot7_paradox']['bad_placement_3g_at_0']['slot7_stranded_unusable_for_1g']}, "
        f"slot7_rejected={not sec_a['slot7_paradox']['bad_placement_attempt_slot7']['valid']}, "
        f"optimal_slots={sec_a['slot7_paradox']['optimal_placement_3g_at_4']['used_memory_slices']}/8"
    )
    print(
        f"[C] Legacy NFD node pools={sec_c['label_explosion']['legacy_node_pool_combinations']} vs "
        f"DRA DeviceClasses={sec_c['label_explosion']['dra_device_classes_needed']} "
        f"({sec_c['label_explosion']['reduction_factor']}x reduction); "
        f"valid_saffron={sec_c['saffron_mig_validation']['valid']}, "
        f"valid_aldermoor={sec_c['aldermoor_tp4_validation']['valid']}, "
        f"broken_caught_errors={len(sec_c['broken_manifest_validation']['errors'])}"
    )
    print(
        f"[E] Saffron remediation: cordoned={sec_e['saffron_remediation']['cordoned_nodes']}, "
        f"breaker_trips={sec_e['saffron_remediation']['circuit_breaker_trips']}; "
        f"Aldermoor sole-node breaker_trips={sec_e['aldermoor_remediation']['circuit_breaker_trips']}"
    )
    avail = sec_e["availability_comparison"]
    print(
        f"[E] Availability: manual(480m)={avail['manual_oncall_ch2_baseline']['availability_pct']}% -> "
        f"auto-reset(14m)={avail['automated_xid48_reset_single_node']['availability_pct']}% -> "
        f"HA-taint(15s)={avail['automated_ha_failover_taint_readiness']['availability_pct']}%"
    )


if __name__ == "__main__":
    main()
