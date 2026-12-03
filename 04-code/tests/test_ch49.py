"""Rigorous pytest suite for Unit 49: Multi-GPU and multi-node serving (shlh.multinode + Lab I)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.multinode import (
    INTERCONNECT_CATALOG,
    MODEL_PROFILES,
    STORAGE_TIERS,
    ClusterLayout,
    FailureModelParams,
    aldermoor_degraded_topo_text,
    aldermoor_h100_topo_text,
    allreduce_busbw_factor,
    audit_nccl_config,
    compare_watchdog_configs,
    compound_stall_probability,
    evaluate_cluster_reliability,
    gb_to_gib,
    gbps_to_gb_per_s,
    gib_to_gb,
    model_allreduce,
    model_cold_start,
    model_decode_step_comm,
    model_hierarchical_allreduce,
    model_pp_stage_transfer,
    parse_nvidia_smi_topo,
    saffron_misaligned_topo_text,
    saffron_rail_aligned_topo_text,
    validate_topology,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Unit conversions & physical interconnect catalogue
# ---------------------------------------------------------------------------


def test_decimal_gb_binary_gib_and_gbps_conversions() -> None:
    assert math.isclose(gb_to_gib(80.0), 74.505805969, rel_tol=1e-6)
    assert math.isclose(gib_to_gb(gb_to_gib(246.0)), 246.0, rel_tol=1e-9)
    assert math.isclose(gbps_to_gb_per_s(400.0), 50.0, rel_tol=1e-9)
    assert math.isclose(gbps_to_gb_per_s(800.0), 100.0, rel_tol=1e-9)
    assert math.isclose(gbps_to_gb_per_s(200.0), 25.0, rel_tol=1e-9)


def test_interconnect_catalog_physical_invariants() -> None:
    nv5 = INTERCONNECT_CATALOG["nvlink5_b200"]
    nv4 = INTERCONNECT_CATALOG["nvlink4_h100"]
    ndr = INTERCONNECT_CATALOG["ib_ndr_400g"]
    xdr = INTERCONNECT_CATALOG["ib_xdr_800g"]
    hdr = INTERCONNECT_CATALOG["ib_hdr_200g"]
    tcp = INTERCONNECT_CATALOG["tcp_socket_100g"]

    assert nv5.raw_bidir_gb_s == 1800.0
    assert nv4.raw_bidir_gb_s == 900.0
    assert xdr.raw_unidir_gb_s == 2.0 * ndr.raw_unidir_gb_s == 4.0 * hdr.raw_unidir_gb_s
    for spec in INTERCONNECT_CATALOG.values():
        assert 0.0 < spec.effective_unidir_gb_s <= spec.raw_unidir_gb_s
        assert spec.raw_bidir_gb_s == pytest.approx(2.0 * spec.raw_unidir_gb_s, rel=1e-3)
        assert spec.tail_p99_multiplier >= 1.0
    # Silent fallback cliff: NDR -> TCP must be at least 5x slowdown
    assert ndr.effective_unidir_gb_s / tcp.effective_unidir_gb_s >= 5.0


# ---------------------------------------------------------------------------
# 2. nvidia-smi topo -m parser & NCCL affinity / fallback auditor
# ---------------------------------------------------------------------------


def test_parse_aldermoor_healthy_8xh100_topology() -> None:
    topo = parse_nvidia_smi_topo(aldermoor_h100_topo_text())
    assert len(topo.gpus) == 8
    assert topo.nics == []
    assert topo.link_between("GPU0", "GPU7") == "NV18"
    assert topo.link_between("GPU3", "GPU3") == "X"
    assert topo.gpu_numa["GPU0"] == 0
    assert topo.gpu_numa["GPU7"] == 1


def test_parse_saffron_rail_aligned_topology_and_best_nic() -> None:
    topo = parse_nvidia_smi_topo(saffron_rail_aligned_topo_text())
    assert len(topo.gpus) == 4
    assert topo.nics == ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"]
    assert topo.best_nic_for_gpu("GPU0") == ("mlx5_0", "PIX")
    assert topo.best_nic_for_gpu("GPU3") == ("mlx5_3", "PIX")


def test_parse_malformed_topology_raises_value_error() -> None:
    with pytest.raises(ValueError, match="GPU header"):
        parse_nvidia_smi_topo("No GPU table here\nJust noise")

    bad_row = "GPU0 GPU1\nGPU0 X\nGPU1 NV18 X\n"
    with pytest.raises(ValueError, match="Malformed topology row"):
        parse_nvidia_smi_topo(bad_row)

    unknown_code = "GPU0 GPU1\nGPU0 X BOGUS\nGPU1 BOGUS X\n"
    with pytest.raises(ValueError, match="Unrecognised"):
        parse_nvidia_smi_topo(unknown_code)


def test_validate_topology_catches_nvlink_degradation_and_cross_numa_nic() -> None:
    deg_topo = parse_nvidia_smi_topo(aldermoor_degraded_topo_text())
    findings = validate_topology(deg_topo, expected_nvlink=True, require_rail_pix=False)
    codes = {f.code for f in findings}
    assert "NVLINK_DEGRADED" in codes

    mis_topo = parse_nvidia_smi_topo(saffron_misaligned_topo_text())
    findings_mis = validate_topology(mis_topo, expected_nvlink=False, require_rail_pix=True)
    codes_mis = {f.code for f in findings_mis}
    assert "CROSS_NUMA_GPU_GROUP" in codes_mis
    assert "NIC_RAIL_MISALIGNED" in codes_mis


def test_audit_nccl_healthy_vs_p2p_disabled_on_aldermoor() -> None:
    topo = parse_nvidia_smi_topo(aldermoor_h100_topo_text())
    ok = audit_nccl_config(topo, {"NCCL_P2P_DISABLE": "0"}, "nvlink4_h100", multi_node=False)
    assert ok.passed is True
    assert ok.intra_degradation_factor == pytest.approx(1.0)

    bad = audit_nccl_config(topo, {"NCCL_P2P_DISABLE": "1"}, "nvlink4_h100", multi_node=False)
    assert bad.passed is False
    assert any(f.code == "NCCL_P2P_DISABLED" for f in bad.findings)
    assert bad.intra_degradation_factor >= 10.0  # 396 -> 18 GB/s = 22x collapse


def test_audit_nccl_catches_silent_socket_fallback_and_missing_hca() -> None:
    topo = parse_nvidia_smi_topo(saffron_rail_aligned_topo_text())
    # Healthy config passes cleanly
    clean = audit_nccl_config(
        topo,
        {"NCCL_IB_DISABLE": "0", "NCCL_NET_GDR_LEVEL": "PIX", "NCCL_IB_HCA": "mlx5_0,mlx5_1,mlx5_2,mlx5_3"},
        "nvlink4_h100",
        "ib_ndr_400g",
        multi_node=True,
    )
    assert clean.passed is True
    assert clean.rail_aligned is True
    assert clean.inter_degradation_factor == pytest.approx(1.0)

    # Misspelled HCA triggers silent TCP fallback
    typo = audit_nccl_config(
        topo,
        {"NCCL_IB_HCA": "mlx5_99"},
        "nvlink4_h100",
        "ib_ndr_400g",
        multi_node=True,
    )
    assert typo.passed is False
    assert any(f.code == "NCCL_IB_HCA_NOT_FOUND" for f in typo.findings)
    assert typo.inter_degradation_factor >= 6.0

    # Single HCA pinned across 4 GPUs breaks rail alignment
    single_hca = audit_nccl_config(
        topo,
        {"NCCL_IB_HCA": "mlx5_0", "NCCL_NET_GDR_LEVEL": "LOC"},
        "nvlink4_h100",
        "ib_ndr_400g",
        multi_node=True,
    )
    assert single_hca.passed is False
    assert single_hca.rail_aligned is False
    codes = {f.code for f in single_hca.findings}
    assert "SINGLE_HCA_BOTTLENECK" in codes
    assert "GPUDIRECT_RDMA_DISABLED" in codes


# ---------------------------------------------------------------------------
# 3. Collective communication, busbw factor & tail-latency amplification
# ---------------------------------------------------------------------------


def test_allreduce_busbw_factor_boundaries() -> None:
    assert allreduce_busbw_factor(1) == 0.0
    assert allreduce_busbw_factor(2) == pytest.approx(1.0)
    assert allreduce_busbw_factor(4) == pytest.approx(1.5)
    assert allreduce_busbw_factor(8) == pytest.approx(1.75)
    assert allreduce_busbw_factor(16) == pytest.approx(1.875)
    with pytest.raises(ValueError):
        allreduce_busbw_factor(0)


def test_ring_allreduce_exact_hockney_formula() -> None:
    msg = 16 * 1024 * 1024  # 16 MiB = 16,777,216 bytes
    res = model_allreduce(msg, ranks=8, fabric_key="nvlink4_h100", algorithm="ring")
    spec = INTERCONNECT_CATALOG["nvlink4_h100"]
    expected_s = 2 * 7 * (spec.base_latency_us * 1e-6) + 1.75 * msg / (spec.effective_unidir_gb_s * 1e9)
    assert res.latency_p50_us == pytest.approx(expected_s * 1e6, rel=1e-6)
    assert res.busbw_gb_s == pytest.approx(1.75 * res.algbw_gb_s, rel=1e-6)
    assert res.busbw_gb_s < spec.effective_unidir_gb_s  # latency prevents 100% asymptotic saturation


def test_tree_beats_ring_for_small_messages_on_pcie_and_nvls_rejected_on_pcie() -> None:
    small_ring = model_allreduce(64 * 1024, ranks=8, fabric_key="pcie5_x16_pix", algorithm="ring")
    small_tree = model_allreduce(64 * 1024, ranks=8, fabric_key="pcie5_x16_pix", algorithm="tree")
    small_auto = model_allreduce(64 * 1024, ranks=8, fabric_key="pcie5_x16_pix", algorithm="auto")
    assert small_tree.latency_p50_us < small_ring.latency_p50_us
    assert small_auto.algorithm == "tree"

    with pytest.raises(ValueError, match="NVLS"):
        model_allreduce(64 * 1024, ranks=8, fabric_key="pcie5_x16_pix", algorithm="nvls")


def test_allreduce_single_rank_and_invalid_inputs() -> None:
    r1 = model_allreduce(1024, ranks=1, fabric_key="nvlink4_h100")
    assert r1.latency_p50_us == 0.0
    assert r1.algorithm == "none"

    with pytest.raises(ValueError):
        model_allreduce(0, ranks=4, fabric_key="nvlink4_h100")
    with pytest.raises(ValueError):
        model_allreduce(1024, ranks=4, fabric_key="nonexistent_fabric")


def test_hierarchical_allreduce_degrades_sharply_on_tcp_fallback() -> None:
    msg = 256 * 1024
    ndr = model_hierarchical_allreduce(msg, nodes=2, gpus_per_node=4, intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g", rails_per_node=4)
    tcp = model_hierarchical_allreduce(msg, nodes=2, gpus_per_node=4, intra_fabric_key="pcie5_x16_pix", inter_fabric_key="tcp_socket_100g", rails_per_node=1)
    assert tcp.latency_p50_us / ndr.latency_p50_us > 50.0
    assert ndr.busbw_gb_s > tcp.busbw_gb_s * 50.0


def test_compound_tail_stall_probability_formula() -> None:
    assert compound_stall_probability(0.0, 160) == 0.0
    assert compound_stall_probability(0.005, 0) == 0.0
    assert compound_stall_probability(1.0, 1) == 1.0
    # 1 - (1 - 0.005)^160 = 0.551576...
    assert compound_stall_probability(0.005, 160) == pytest.approx(1.0 - (0.995 ** 160), rel=1e-9)
    assert compound_stall_probability(0.005, 160) > 0.55
    with pytest.raises(ValueError):
        compound_stall_probability(1.2, 160)


def test_decode_step_comm_ordering_across_fabrics() -> None:
    intra_tp8 = model_decode_step_comm("llama_70b_fp8", 8, 1, 8, 16, "nvlink4_h100", "ib_ndr_400g", "intra")
    cross_ndr = model_decode_step_comm("llama_70b_fp8", 8, 1, 4, 16, "nvlink4_h100", "ib_ndr_400g", "ndr", rails_per_node=4)
    cross_roce_cong = model_decode_step_comm("llama_70b_fp8", 8, 1, 4, 16, "nvlink4_h100", "rocev2_400g_congested", "roce", rails_per_node=4)
    cross_tcp = model_decode_step_comm("llama_70b_fp8", 8, 1, 4, 16, "pcie5_x16_pix", "tcp_socket_100g", "tcp", rails_per_node=1)

    assert intra_tp8.collectives_per_token == 160
    assert intra_tp8.total_p50_ms < cross_ndr.total_p50_ms < cross_roce_cong.total_p50_ms < cross_tcp.total_p50_ms
    assert cross_roce_cong.total_p99_ms > cross_roce_cong.total_p50_ms * 1.3
    assert cross_tcp.comm_fraction_p50 > 0.90


def test_pp_stage_transfer_scales_with_hops() -> None:
    p1 = model_pp_stage_transfer(256 * 1024, pp_stages=1, inter_fabric_key="ib_ndr_400g")
    p2 = model_pp_stage_transfer(256 * 1024, pp_stages=2, inter_fabric_key="ib_ndr_400g")
    p4 = model_pp_stage_transfer(256 * 1024, pp_stages=4, inter_fabric_key="ib_ndr_400g")
    assert p1["p50_us"] == 0.0
    assert p4["p50_us"] == pytest.approx(3.0 * p2["p50_us"], rel=1e-3)


# ---------------------------------------------------------------------------
# 4. Distributed weight-loading cold-start budgets
# ---------------------------------------------------------------------------


def test_cold_start_storage_hierarchy_and_presharding_benefit() -> None:
    nvme_pre = model_cold_start(72.8, "local_nvme_raid0", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True)
    lustre_pre = model_cold_start(72.8, "lustre_wekafs", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True)
    s3_pre = model_cold_start(72.8, "object_s3_streamer", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True)
    nfs10_unsh = model_cold_start(72.8, "shared_nfs_10g", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=False)

    assert nvme_pre.total_cold_start_s < lustre_pre.total_cold_start_s < s3_pre.total_cold_start_s < nfs10_unsh.total_cold_start_s
    assert nvme_pre.meets_60s_slo is True
    assert nfs10_unsh.meets_180s_failover_slo is False

    # Ray adds orchestration overhead relative to native LWS
    ray_pre = model_cold_start(72.8, "local_nvme_raid0", nodes=2, gpus_per_node=4, orchestrator="ray", pre_sharded=True)
    assert ray_pre.total_cold_start_s > nvme_pre.total_cold_start_s


def test_cold_start_shared_nfs_contends_with_more_nodes_while_nvme_does_not() -> None:
    nvme_1 = model_cold_start(72.8, "local_nvme_raid0", nodes=1, gpus_per_node=4, pre_sharded=False)
    nvme_4 = model_cold_start(72.8, "local_nvme_raid0", nodes=4, gpus_per_node=4, pre_sharded=False)
    assert nvme_1.effective_read_bw_per_node_gb_s == nvme_4.effective_read_bw_per_node_gb_s

    nfs_1 = model_cold_start(72.8, "shared_nfs_10g", nodes=1, gpus_per_node=4, pre_sharded=False)
    nfs_4 = model_cold_start(72.8, "shared_nfs_10g", nodes=4, gpus_per_node=4, pre_sharded=False)
    assert nfs_4.effective_read_bw_per_node_gb_s == pytest.approx(nfs_1.effective_read_bw_per_node_gb_s / 4.0)
    assert nfs_4.weight_io_s > nfs_1.weight_io_s * 3.5


# ---------------------------------------------------------------------------
# 5. Failure blast radius, availability & watchdog timeouts
# ---------------------------------------------------------------------------


def test_cluster_layout_validation_rejects_mismatched_gpu_count() -> None:
    with pytest.raises(ValueError, match="must equal"):
        ClusterLayout("bad", nodes=2, gpus_per_node=4, dp=1, tp=4, pp=1)


def test_aldermoor_dp2_tp4_halves_gpu_blast_radius_but_not_node_blast_radius() -> None:
    tp8 = ClusterLayout("Aldermoor DP=1 TP=8", nodes=1, gpus_per_node=8, dp=1, tp=8, pp=1)
    dp2 = ClusterLayout("Aldermoor DP=2 TP=4", nodes=1, gpus_per_node=8, dp=2, tp=4, pp=1)
    r_tp8 = evaluate_cluster_reliability(tp8)
    r_dp2 = evaluate_cluster_reliability(dp2)

    assert r_tp8.single_gpu_blast_radius == pytest.approx(1.0)
    assert r_dp2.single_gpu_blast_radius == pytest.approx(0.5)
    # Single node: both replicas still share 1 host chassis
    assert r_dp2.single_node_blast_radius == pytest.approx(1.0)
    assert r_dp2.survives_single_gpu_fault is True
    assert r_dp2.survives_single_node_fault is False
    assert r_dp2.expected_annual_full_outage_minutes < r_tp8.expected_annual_full_outage_minutes


def test_saffron_2node_dp2_tp4_survives_node_and_eliminates_nic_blast_radius() -> None:
    dp2 = ClusterLayout("Saffron DP=2 TP=4 PP=1", nodes=2, gpus_per_node=4, dp=2, tp=4, pp=1)
    pp2 = ClusterLayout("Saffron DP=1 TP=4 PP=2", nodes=2, gpus_per_node=4, dp=1, tp=4, pp=2)
    r_dp2 = evaluate_cluster_reliability(dp2)
    r_pp2 = evaluate_cluster_reliability(pp2)

    assert r_dp2.single_gpu_blast_radius == pytest.approx(0.5)
    assert r_dp2.single_node_blast_radius == pytest.approx(0.5)
    assert r_dp2.single_nic_blast_radius == pytest.approx(0.0)
    assert r_dp2.survives_single_node_fault is True

    assert r_pp2.single_gpu_blast_radius == pytest.approx(1.0)
    assert r_pp2.single_nic_blast_radius == pytest.approx(1.0)
    assert r_pp2.expected_annual_full_outage_minutes > r_dp2.expected_annual_full_outage_minutes * 100.0


def test_watchdog_timeout_reduction_cuts_mttr_over_10x() -> None:
    ly = ClusterLayout("Saffron DP=1 TP=4 PP=2", nodes=2, gpus_per_node=4, dp=1, tp=4, pp=2)
    cmp = compare_watchdog_configs(ly, cold_start_s=52.0, default_watchdog_s=1800.0, tuned_watchdog_s=90.0)
    assert cmp.mttr_reduction_factor > 10.0
    assert cmp.tuned_annual_outage_min < cmp.default_annual_outage_min


# ---------------------------------------------------------------------------
# 6. End-to-end Lab I CLI execution & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_ch49_cli_executes_and_writes_valid_summary_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch49" / "run_ch49.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch49" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 49
    assert data["lab_id"] == "Lab I"
    assert data["live_multinode_hardware_status"] == "NOT EXECUTED"
    for key in (
        "section_a_interconnects",
        "section_b_topology_audits",
        "section_c_collectives_and_decode",
        "section_d_cold_start_budgets",
        "section_e_reliability_and_watchdogs",
        "section_f_worked_checks",
    ):
        assert key in data

    # Verify key audit verdicts
    audits = data["section_b_topology_audits"]
    assert audits["aldermoor_healthy_8xh100"]["passed"] is True
    assert audits["aldermoor_fabric_manager_fault"]["passed"] is False
    assert audits["saffron_2node_rail_aligned_ndr"]["passed"] is True
    assert audits["saffron_2node_silent_socket_fallback"]["passed"] is False


def test_summary_json_is_deterministic_across_runs() -> None:
    summary_path = CODE_ROOT / "runs" / "ch49" / "summary.json"
    first = summary_path.read_text(encoding="utf-8")
    subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch49" / "run_ch49.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    second = summary_path.read_text(encoding="utf-8")
    assert first == second
