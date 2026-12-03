"""Rigorous pytest suite for Original Unit 72 (GPUs in Kubernetes).

Covers MIG binary/decimal math, H100/H200/B200 crossbar placement rules, Saffron Ledger
bin-packing, four-way GPU sharing comparator, Aldermoor clinical isolation gate, DRA
label-explosion combinatorics, YAML generation & linting, TopologyManager NUMA/NVSwitch
penalties, Driver-to-CUDA compatibility matrix, XID fault classification, circuit-breaker
remediation, and end-to-end Lab N execution & summary.json verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.k8sgpu import (
    DRAClassRequest,
    GPU_ARCHITECTURES,
    NodeHealthEvent,
    WorkloadSpec,
    calculate_label_explosion,
    check_cuda_driver_compatibility,
    classify_xid,
    compare_sharing_modes,
    compute_availability_metrics,
    decimal_gb_to_gib,
    evaluate_isolation_policy,
    evaluate_topology_placement,
    generate_dra_manifests,
    gib_to_decimal_gb,
    pack_mig_workloads,
    select_smallest_mig_profile,
    simulate_remediation_fleet,
    validate_dra_manifests,
    verify_placement_sequence,
)


# ---------------------------------------------------------------------------
# 1. Binary GiB vs Decimal GB & MIG Hardware Geometry Tests
# ---------------------------------------------------------------------------


def test_decimal_gb_and_binary_gib_roundtrip() -> None:
    gib = decimal_gb_to_gib(80.0)
    assert pytest.approx(gib, rel=1e-4) == 74.5058
    assert pytest.approx(gib_to_decimal_gb(gib), rel=1e-6) == 80.0


def test_all_three_gpu_architectures_have_six_mig_profiles() -> None:
    assert set(GPU_ARCHITECTURES.keys()) == {"H100-80GB", "H200-141GB", "B200-180GB"}
    for arch in GPU_ARCHITECTURES.values():
        assert len(arch.profiles) == 6
        assert arch.profiles[-1].memory_slices == 8
        assert arch.profiles[-1].compute_slices == 7


def test_h100_slot7_placement_fragmentation_paradox() -> None:
    # Placing 3g.40gb at 0 leaves slots 4..7; 2g.20gb(4) + 1g.10gb(6) strands slot 7!
    bad = verify_placement_sequence("H100-80GB", [("3g.40gb", 0), ("2g.20gb", 4), ("1g.10gb", 6)])
    assert bad["valid"] is True
    assert bad["slot7_stranded_unusable_for_1g"] is True
    assert bad["free_slots"] == [7]

    # Attempting to place 1g.10gb at slot 7 MUST fail because slot 7 has no compute GPC
    illegal = verify_placement_sequence(
        "H100-80GB", [("3g.40gb", 0), ("2g.20gb", 4), ("1g.10gb", 6), ("1g.10gb", 7)]
    )
    assert illegal["valid"] is False
    assert any("Illegal start slot 7" in e for e in illegal["errors"])

    # Placing 3g.40gb at slot 4 absorbs slot 7 -> 100% compute (7/7) and memory (8/8) utilisation!
    optimal = verify_placement_sequence(
        "H100-80GB", [("2g.20gb", 0), ("1g.10gb", 2), ("1g.10gb", 3), ("3g.40gb", 4)]
    )
    assert optimal["valid"] is True
    assert optimal["used_memory_slices"] == 8
    assert optimal["used_compute_slices"] == 7
    assert optimal["free_slots"] == []


def test_4g40gb_cannot_start_at_slot_4() -> None:
    res = verify_placement_sequence("H100-80GB", [("4g.40gb", 4)])
    assert res["valid"] is False
    assert "Illegal start slot 4" in res["errors"][0]


def test_select_smallest_mig_profile_respects_vram_and_compute() -> None:
    wl = WorkloadSpec("tiny-guardrail", weights_gib=4.0, kv_cache_gib=3.0, runtime_overhead_gib=1.0)
    prof = select_smallest_mig_profile(wl, "H100-80GB")
    assert prof.name == "1g.10gb"

    # Raising min_compute_slices to 2 forces 2g.20gb even though VRAM fits in 1g.10gb
    wl_compute = WorkloadSpec(
        "compute-bound-reranker",
        weights_gib=4.0,
        kv_cache_gib=3.0,
        runtime_overhead_gib=1.0,
        min_compute_slices=2,
    )
    prof2 = select_smallest_mig_profile(wl_compute, "H100-80GB")
    assert prof2.name == "2g.20gb"


def test_workload_exceeding_single_gpu_raises_value_error() -> None:
    huge = WorkloadSpec("70b-bf16", weights_gib=140.0, kv_cache_gib=16.0, runtime_overhead_gib=4.0)
    with pytest.raises(ValueError, match="multi-GPU tensor parallelism"):
        select_smallest_mig_profile(huge, "H100-80GB")


def test_saffron_mig_bin_packing_packs_four_small_workloads_on_one_h100() -> None:
    workloads = [
        WorkloadSpec("staging_14b", 14.2, 14.0, 2.8, min_compute_slices=3),
        WorkloadSpec("reranker", 5.6, 8.2, 1.8, min_compute_slices=2),
        WorkloadSpec("guardrail", 4.1, 2.6, 1.1, min_compute_slices=1),
        WorkloadSpec("redactor", 3.2, 2.4, 1.0, min_compute_slices=1),
    ]
    res = pack_mig_workloads(workloads, arch_key="H100-80GB")
    assert res.gpus_without_mig == 4
    assert res.gpus_with_mig == 1
    assert res.gpu_reduction_count == 3
    assert res.monthly_savings_usd == pytest.approx(3 * 4008.0, abs=0.01)
    assert res.packed_gpus[0].used_memory_slices == 8
    assert res.packed_gpus[0].used_compute_slices == 7


def test_saffron_mixed_fleet_keeps_whole_gpus_for_gemma31b() -> None:
    workloads = [
        WorkloadSpec("staging_14b", 14.2, 14.0, 2.8, min_compute_slices=3),
        WorkloadSpec("reranker", 5.6, 8.2, 1.8, min_compute_slices=2),
        WorkloadSpec("guardrail", 4.1, 2.6, 1.1, min_compute_slices=1),
        WorkloadSpec("gemma4_31b_fp8", 28.59, 38.46, 3.50, min_compute_slices=7, replicas=2, require_whole_gpu=True),
    ]
    res = pack_mig_workloads(workloads, arch_key="H100-80GB")
    assert res.mig_partitioned_gpus == 1
    assert res.dedicated_whole_gpus == 2
    assert res.gpus_with_mig == 3
    assert res.gpus_without_mig == 5


# ---------------------------------------------------------------------------
# 2. Sharing Mode Comparison & Aldermoor Clinical Isolation Gate Tests
# ---------------------------------------------------------------------------


def test_sharing_mode_isolation_and_monotonic_tail_latency() -> None:
    rows = compare_sharing_modes((1, 2, 4, 7))
    mig_rows = [r for r in rows if r.mode == "MIG"]
    mps_rows = [r for r in rows if r.mode == "MPS"]
    ts_rows = [r for r in rows if r.mode == "Time-Slicing"]

    # MIG maintains flat 1.00x tail latency and strict hardware isolation at all k
    assert all(r.p99_latency_multiplier == 1.0 for r in mig_rows)
    assert all(r.memory_isolation and r.bandwidth_isolation and r.fault_isolation for r in mig_rows)
    assert all(r.oom_blast_radius_pods == 1 for r in mig_rows)

    # Time-Slicing has zero memory/fault isolation and strictly worse p99 than MPS for k > 1
    for mps, ts in zip(mps_rows, ts_rows):
        if ts.co_resident_workloads > 1:
            assert ts.memory_isolation is False
            assert ts.fault_isolation is False
            assert ts.oom_blast_radius_pods == ts.co_resident_workloads
            assert ts.p99_latency_multiplier > mps.p99_latency_multiplier > 1.0


def test_aldermoor_clinical_policy_rejects_timeslicing_and_mps() -> None:
    ts = evaluate_isolation_policy("Aldermoor", "Time-Slicing", True, True, True)
    mps = evaluate_isolation_policy("Aldermoor", "MPS", True, True, True)
    mig = evaluate_isolation_policy("Aldermoor", "MIG", True, True, True)
    ded = evaluate_isolation_policy("Aldermoor", "Dedicated", True, True, True)

    assert ts.admitted is False
    assert mps.admitted is False
    assert mig.admitted is True
    assert ded.admitted is True


def test_sharing_mode_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compare_sharing_modes((0,))
    with pytest.raises(ValueError):
        evaluate_isolation_policy("Org", "VirtualGPU", True, True, True)


# ---------------------------------------------------------------------------
# 3. DRA Label Explosion, YAML Generation & Validation Tests
# ---------------------------------------------------------------------------


def test_label_explosion_combinatorics() -> None:
    m = calculate_label_explosion(3, 3, 2, 4, 2, workload_classes=4)
    assert m.legacy_node_pool_combinations == 144
    assert m.reduction_factor == 36.0


def test_dra_manifest_generation_and_roundtrip_validation_mig() -> None:
    bundle = generate_dra_manifests(
        DRAClassRequest(
            class_name="h100-mig-2g20gb",
            claim_template_name="reranker-claim",
            namespace="saffron-inference",
            workload_name="reranker",
            container_image="vllm:cu124",
            product_name="NVIDIA H100 80GB HBM3",
            min_memory_gib=18,
            gpu_count=1,
            mig_profile="2g.20gb",
        )
    )
    val = validate_dra_manifests(bundle["yaml"], require_guaranteed_qos=True)
    assert val.valid is True
    assert val.errors == ()
    assert val.document_kinds == ("DeviceClass", "ResourceClaimTemplate", "Pod")
    assert 'migProfile == "2g.20gb"' in bundle["yaml"]


def test_dra_nvlink_constraint_emitted_for_multi_gpu_tp() -> None:
    bundle = generate_dra_manifests(
        DRAClassRequest(
            class_name="h100-nvswitch",
            claim_template_name="tp4-claim",
            namespace="aldermoor-airgap",
            workload_name="summariser-tp4",
            container_image="mirror/vllm:cu124",
            product_name="NVIDIA H100 80GB HBM3",
            min_memory_gib=74,
            gpu_count=4,
            require_nvlink=True,
        )
    )
    constraints = bundle["resource_claim_template"]["spec"]["spec"]["devices"]["constraints"]
    assert constraints[0]["matchAttribute"] == "gpu.nvidia.com/nvlinkDomain"
    val = validate_dra_manifests(bundle["yaml"])
    assert val.valid is True


def test_dra_validator_catches_double_allocation_deprecated_api_and_non_guaranteed_qos() -> None:
    bad_yaml = """\
apiVersion: resource.k8s.io/v1alpha3
kind: DeviceClass
metadata:
  name: bad-dc
spec:
  selectors:
    - cel:
        expression: 'device.capacity["gpu.nvidia.com"].memory.compareTo(quantity("20G")) >= 0'
---
apiVersion: v1
kind: Pod
metadata:
  name: bad-pod
spec:
  hostIPC: true
  containers:
    - name: app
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
      resourceClaimTemplateName: nonexistent-tmpl
"""
    val = validate_dra_manifests(bad_yaml, require_guaranteed_qos=True)
    assert val.valid is False
    assert any("v1alpha3" in e for e in val.errors)
    assert any("double-allocation" in e for e in val.errors)
    assert any("Guaranteed QoS" in e for e in val.errors)
    assert any("hostIPC=true" in w for w in val.warnings)
    assert any("decimal 'G'" in w for w in val.warnings)


# ---------------------------------------------------------------------------
# 4. TopologyManager & Driver-to-CUDA Compatibility Tests
# ---------------------------------------------------------------------------


def test_topology_manager_requires_guaranteed_qos_for_numa_alignment() -> None:
    aligned = evaluate_topology_placement("pcie_gen5_dual_socket", "single-numa-node", "Guaranteed", tp_degree=4)
    bypassed = evaluate_topology_placement("pcie_gen5_dual_socket", "single-numa-node", "Burstable", tp_degree=4)

    assert aligned.numa_aligned is True
    assert bypassed.numa_aligned is False
    assert aligned.effective_allreduce_busbw_gbps > bypassed.effective_allreduce_busbw_gbps
    assert bypassed.allreduce_step_ms > aligned.allreduce_step_ms
    assert bypassed.relative_decode_slowdown > aligned.relative_decode_slowdown


def test_hgx_nvswitch_beats_pcie_gen5_on_allreduce_latency() -> None:
    hgx = evaluate_topology_placement("hgx_nvswitch", "single-numa-node", "Guaranteed", tp_degree=4)
    pcie = evaluate_topology_placement("pcie_gen5_dual_socket", "single-numa-node", "Guaranteed", tp_degree=4)
    assert hgx.effective_allreduce_busbw_gbps > 8.0 * pcie.effective_allreduce_busbw_gbps
    assert hgx.allreduce_step_ms < pcie.allreduce_step_ms


def test_cuda_driver_backward_forward_and_arch_floor_rules() -> None:
    # Native backward compat: R550 (CUDA 12.4) runs CUDA 12.1 natively
    native = check_cuda_driver_compatibility(550, "12.1", "H100", datacenter_driver=True, cuda_compat_installed=False)
    assert native.status == "NATIVE_COMPATIBLE" and native.admitted is True

    # Forward compat missing package: R550 running CUDA 12.8 without cuda-compat -> rejected
    need_fc = check_cuda_driver_compatibility(550, "12.8", "H100", datacenter_driver=True, cuda_compat_installed=False)
    assert need_fc.status == "FORWARD_COMPAT_REQUIRED" and need_fc.admitted is False

    # Forward compat with package on Data Center driver -> admitted
    ok_fc = check_cuda_driver_compatibility(550, "12.8", "H100", datacenter_driver=True, cuda_compat_installed=True)
    assert ok_fc.status == "FORWARD_COMPAT_OK" and ok_fc.admitted is True

    # Consumer GeForce driver cannot use forward compat
    geforce = check_cuda_driver_compatibility(550, "12.8", "H100", datacenter_driver=False, cuda_compat_installed=True)
    assert geforce.status == "INCOMPATIBLE_DRIVER" and geforce.admitted is False

    # Blackwell B200 requires >= R570; R550 fails arch floor even with cuda-compat
    b200_old = check_cuda_driver_compatibility(550, "12.8", "B200", datacenter_driver=True, cuda_compat_installed=True)
    assert b200_old.status == "INCOMPATIBLE_ARCH" and b200_old.admitted is False

    # Major mismatch CUDA 13.0 on R550 (12.4) -> incompatible
    major = check_cuda_driver_compatibility(550, "13.0", "H100", datacenter_driver=True, cuda_compat_installed=True)
    assert major.status == "INCOMPATIBLE_DRIVER" and major.admitted is False


# ---------------------------------------------------------------------------
# 5. NVIDIA XID Fault Classifier & Automated Remediation Tests
# ---------------------------------------------------------------------------


def test_xid_classifier_distinguishes_software_contained_and_fatal_faults() -> None:
    x31 = classify_xid(31)
    assert x31.cordon_node is False and x31.category == "SOFTWARE_FAULT"

    x94 = classify_xid(94)
    assert x94.cordon_node is False and x94.severity == "CONTAINED_FAULT"

    x48 = classify_xid(48)
    assert x48.cordon_node is True and x48.requires_gpu_reset is True

    x63 = classify_xid(63)
    assert x63.cordon_node is False and x63.severity == "WARNING_DEGRADED"

    x64 = classify_xid(64)
    assert x64.cordon_node is True and x64.requires_rma_on_first_hit is True

    x79 = classify_xid(79)
    assert x79.cordon_node is True and x79.force_terminate_stuck_pods is True

    x95 = classify_xid(95)
    assert x95.cordon_node is True and x95.severity == "FATAL_UNCONTAINED"


def test_xid_stateful_escalations() -> None:
    # XID 63 with >= 48 remapped rows escalates to immediate RMA
    esc63 = classify_xid(63, remapped_rows_count=52)
    assert esc63.cordon_node is True and esc63.requires_rma_on_first_hit is True

    # XID 94 with ROW_REMAP_PENDING escalates to node cordon + reset
    esc94 = classify_xid(94, row_remap_pending=True)
    assert esc94.cordon_node is True and esc94.requires_gpu_reset is True

    # Recurring XID 48 escalates to RMA
    esc48 = classify_xid(48, recurrence_24h=2)
    assert esc48.requires_rma_on_first_hit is True


def test_remediation_circuit_breaker_caps_blast_radius_on_saffron_cluster() -> None:
    events = [
        NodeHealthEvent("e1", "n1", "g1", xid=31),
        NodeHealthEvent("e2", "n2", "g2", xid=94),
        NodeHealthEvent("e3", "n3", "g3", xid=48),
        NodeHealthEvent("e4", "n4", "g4", xid=79),
    ]
    sim = simulate_remediation_fleet(
        "saffron",
        ("n1", "n2", "n3", "n4"),
        gpus_per_node=8,
        events=events,
        max_unhealthy_node_fraction=0.25,
    )
    # n1 (XID 31) and n2 (XID 94) do not cordon; n3 (XID 48) cordons (1/4 = 25%);
    # n4 (XID 79) trips the 25% circuit breaker and pages SRE!
    assert sim.cordoned_nodes == ("n3",)
    assert sim.healthy_nodes_remaining == 3
    assert sim.circuit_breaker_trips == 1
    assert sim.decisions[3].circuit_breaker_tripped is True
    assert sim.decisions[3].human_page_required is True


def test_remediation_circuit_breaker_protects_aldermoor_sole_airgapped_node() -> None:
    events = [NodeHealthEvent("a1", "leipzig-hgx-01", "g0", xid=48)]
    sim = simulate_remediation_fleet(
        "aldermoor",
        ("leipzig-hgx-01",),
        gpus_per_node=8,
        events=events,
        allow_auto_drain_last_node=False,
    )
    assert sim.cordoned_nodes == ()
    assert sim.healthy_nodes_remaining == 1
    assert sim.circuit_breaker_trips == 1
    assert sim.decisions[0].action_taken == "CIRCUIT_BREAKER_HOLD_AND_PAGE_HUMAN"


def test_availability_metrics_manual_vs_automated() -> None:
    manual = compute_availability_metrics(1.0, 480.0)
    auto_reset = compute_availability_metrics(1.0, 14.0)
    ha_failover = compute_availability_metrics(1.0, 0.25)
    assert manual["availability_pct"] == pytest.approx(98.8889, abs=1e-3)
    assert auto_reset["availability_pct"] > 99.96
    assert ha_failover["availability_pct"] > 99.999


# ---------------------------------------------------------------------------
# 6. End-to-End Lab Runner & Summary JSON Schema Verification
# ---------------------------------------------------------------------------


def test_lab_runner_executes_cleanly_and_writes_valid_summary_json() -> None:
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch72" / "run_ch72.py"
    summary_file = code_root / "runs" / "ch72" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_file.exists()

    data = json.loads(summary_file.read_text(encoding="utf-8"))
    assert data["unit"] == 72
    assert data["lab_id"] == "Lab N"
    assert data["section_a_mig"]["saffron_small_pool_packing"]["gpus_with_mig"] == 1
    assert data["section_a_mig"]["saffron_full_fleet_h100"]["gpus_with_mig"] == 3
    assert data["section_c_dra"]["saffron_mig_validation"]["valid"] is True
    assert data["section_c_dra"]["aldermoor_tp4_validation"]["valid"] is True
    assert data["section_c_dra"]["broken_manifest_validation"]["valid"] is False
    assert data["section_e_health_remediation"]["aldermoor_remediation"]["circuit_breaker_trips"] == 1
