"""Rigorous pytest suite for Unit 76 (shlh.llmd) and Lab N output invariants."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.llmd import (
    ClusterFabric,
    FlowControlConfig,
    ModelArchitecture,
    PDSimConfig,
    RoutingPolicyConfig,
    TenantSpec,
    WIDE_EP_DEFAULT_MODELS,
    WorkloadProfile,
    build_reference_manifests,
    compute_kv_bytes_per_token,
    compute_kv_payload,
    compute_nixl_handoff_ms,
    compute_wide_ep_metrics,
    evaluate_all_paths,
    recommend_well_lit_path,
    simulate_flow_control,
    simulate_pd_vs_colocated,
    simulate_prefix_routing,
    validate_llmd_manifests,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# --- 1. Mathematical & Unit Conversion Correctness ---


def test_kv_bytes_per_token_exact_formula():
    # 2 * 64 layers * 8 kv_heads * 128 head_dim * 2 bytes (BF16) = 262,144 B/tok (256 KiB)
    assert compute_kv_bytes_per_token(64, 8, 128, 2) == 262144
    # FP8 halves the footprint to 131,072 B/tok (128 KiB)
    assert compute_kv_bytes_per_token(64, 8, 128, 1) == 131072


def test_kv_bytes_per_token_rejects_non_positive():
    with pytest.raises(ValueError):
        compute_kv_bytes_per_token(0, 8, 128, 2)
    with pytest.raises(ValueError):
        compute_kv_bytes_per_token(64, 8, 128, 0)


def test_kv_payload_binary_gib_vs_decimal_gb_distinction():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_bf16kv"]
    p = compute_kv_payload(m, prompt_tokens=16384, cached_prefix_tokens=0)
    # 16,384 * 262,144 = 4,294,967,296 bytes = exactly 4.000 GiB and 4.294967296 decimal GB
    assert p["total_bytes"] == 4294967296.0
    assert p["gib"] == pytest.approx(4.0, rel=1e-9)
    assert p["gb_dec"] == pytest.approx(4.294967296, rel=1e-9)
    assert p["gb_dec"] > p["gib"]


def test_kv_payload_prefix_hit_clamped_to_zero():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    p = compute_kv_payload(m, prompt_tokens=4096, cached_prefix_tokens=5000)
    assert p["tx_tokens"] == 0.0
    assert p["total_bytes"] == 0.0


def test_nixl_handoff_200g_rdma_vs_25g_tcp():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_bf16kv"]
    f_rdma = ClusterFabric("200G RDMA", total_gpus=12, gpus_per_node=4, interconnect_gbps=200.0, rdma_enabled=True, fabric_efficiency=0.85)
    f_tcp = ClusterFabric("25G TCP", total_gpus=12, gpus_per_node=4, interconnect_gbps=25.0, rdma_enabled=False, fabric_efficiency=0.70)

    h_rdma = compute_nixl_handoff_ms(m, f_rdma, prompt_tokens=16384)
    h_tcp = compute_nixl_handoff_ms(m, f_tcp, prompt_tokens=16384)

    # Effective 200G RDMA = 25 * 0.85 = 21.25 GB/s -> wire_ms = 4.294967296 / 21.25 * 1000 = 202.116 ms
    assert h_rdma["effective_gb_s"] == pytest.approx(21.25, rel=1e-9)
    assert h_rdma["wire_ms"] == pytest.approx(202.1161, rel=1e-4)
    assert h_rdma["protocol_overhead_ms"] == 0.0
    assert h_rdma["total_handoff_ms"] == pytest.approx(202.1161 + 3.7, rel=1e-4)

    # 25G TCP = 3.125 * 0.70 = 2.1875 GB/s -> wire_ms ~ 1963.4 ms + TCP overhead
    assert h_tcp["wire_ms"] == pytest.approx(1963.4136, rel=1e-4)
    assert h_tcp["total_handoff_ms"] > 2000.0
    assert h_tcp["total_handoff_ms"] > 9.0 * h_rdma["total_handoff_ms"]


def test_nixl_handoff_rejects_invalid_fabric():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    bad_fab = ClusterFabric("Bad", total_gpus=8, gpus_per_node=8, interconnect_gbps=0.0)
    with pytest.raises(ValueError):
        compute_nixl_handoff_ms(m, bad_fab, 4096)


def test_wide_ep_metrics_eplb_reduces_skew_and_gang_availability_decays():
    m_moe = WIDE_EP_DEFAULT_MODELS["frontier_moe_671b_fp8"]
    fab = ClusterFabric("IB400", total_gpus=64, gpus_per_node=8, interconnect_gbps=400.0, rdma_enabled=True, fabric_efficiency=0.88, node_availability=0.995)

    ep16_off = compute_wide_ep_metrics(m_moe, fab, ep_gpus=16, eplb_enabled=False)
    ep16_on = compute_wide_ep_metrics(m_moe, fab, ep_gpus=16, eplb_enabled=True)
    ep64_on = compute_wide_ep_metrics(m_moe, fab, ep_gpus=64, eplb_enabled=True)

    assert ep16_on["effective_skew_alpha"] < ep16_off["effective_skew_alpha"]
    assert ep16_on["exposed_comm_ms_per_step"] < ep16_off["exposed_comm_ms_per_step"]
    assert ep16_on["nodes_in_gang"] == 2.0
    assert ep16_on["gang_availability"] == pytest.approx(0.995 ** 2, rel=1e-9)
    assert ep64_on["nodes_in_gang"] == 8.0
    assert ep64_on["gang_availability"] == pytest.approx(0.995 ** 8, rel=1e-9)
    assert ep64_on["gang_availability"] < ep16_on["gang_availability"]


def test_wide_ep_rejects_dense_model():
    m_dense = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    fab = ClusterFabric("IB400", total_gpus=16, gpus_per_node=8, interconnect_gbps=400.0, rdma_enabled=True)
    with pytest.raises(ValueError):
        compute_wide_ep_metrics(m_dense, fab, ep_gpus=16)


# --- 2. Simulator Behavioral & Determinism Invariants ---


def test_epp_composite_outperforms_round_robin_and_sticky_under_skew():
    rr = simulate_prefix_routing(RoutingPolicyConfig("round_robin"), seed=20261203)
    sticky = simulate_prefix_routing(RoutingPolicyConfig("sticky_prefix_only"), seed=20261203)
    epp = simulate_prefix_routing(RoutingPolicyConfig("llmd_epp_composite"), seed=20261203)

    # Sticky hits cache well, but severely hot-spots one pod (high skew & p99 TTFT)
    assert sticky.load_skew_max_over_mean > 2.0
    assert sticky.ttft_p99_ms > epp.ttft_p99_ms
    # EPP composite keeps high prefix reuse while balancing load -> highest goodput & lowest p99 TTFT
    assert epp.goodput_pct >= rr.goodput_pct
    assert epp.goodput_pct > sticky.goodput_pct
    assert epp.ttft_p95_ms < rr.ttft_p95_ms


def test_prefix_routing_is_deterministic_for_fixed_seed():
    r1 = simulate_prefix_routing(RoutingPolicyConfig("llmd_epp_composite"), seed=42)
    r2 = simulate_prefix_routing(RoutingPolicyConfig("llmd_epp_composite"), seed=42)
    assert r1 == r2


def test_pd_disaggregation_eliminates_itl_stalls_on_rdma_but_fails_ttft_on_tcp():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    fab_rdma = ClusterFabric("200G RDMA", total_gpus=12, gpus_per_node=4, interconnect_gbps=200.0, rdma_enabled=True, fabric_efficiency=0.85)
    fab_tcp = ClusterFabric("25G TCP", total_gpus=12, gpus_per_node=4, interconnect_gbps=25.0, rdma_enabled=False, fabric_efficiency=0.70)

    coloc = simulate_pd_vs_colocated(PDSimConfig(mode="colocated", total_gpus=12, seed=20261204), m, fab_rdma)
    pd_rdma = simulate_pd_vs_colocated(PDSimConfig(mode="pd_disaggregated", total_gpus=12, prefill_gpus=4, decode_gpus=8, seed=20261204), m, fab_rdma)
    pd_tcp = simulate_pd_vs_colocated(PDSimConfig(mode="pd_disaggregated", total_gpus=12, prefill_gpus=4, decode_gpus=8, seed=20261204), m, fab_tcp)

    # Dedicated decode pool slashes p99 ITL compared to co-located chunked prefill
    assert pd_rdma.itl_p99_ms < coloc.itl_p99_ms * 0.5
    assert pd_rdma.joint_goodput_pct > coloc.joint_goodput_pct
    # On 25 Gbps TCP, NIXL handoff blows up p99 TTFT and wrecks joint goodput
    assert pd_tcp.nixl_handoff_p99_ms > 500.0
    assert pd_tcp.ttft_p99_ms > pd_rdma.ttft_p99_ms + 500.0
    assert pd_rdma.joint_goodput_pct - pd_tcp.joint_goodput_pct > 20.0


def test_evaluate_all_paths_rejects_zero_gpus():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    fab = ClusterFabric("Empty", total_gpus=0, gpus_per_node=8)
    wl = WorkloadProfile("Test", 2000, 4000, 200, 0.5)
    with pytest.raises(ValueError):
        evaluate_all_paths(m, fab, wl)


def test_flow_control_protects_critical_tenant_during_burst():
    tenants = [
        TenantSpec("coding", priority=10, weight=2.0, arrival_rps=3.0, service_ms=190.0, ttft_slo_ms=800.0),
        TenantSpec("rag", priority=5, weight=1.0, arrival_rps=3.5, service_ms=210.0, ttft_slo_ms=1000.0),
        TenantSpec("email", priority=5, weight=1.0, arrival_rps=2.5, service_ms=160.0, ttft_slo_ms=1000.0),
        TenantSpec("batch_spike", priority=1, weight=0.5, arrival_rps=18.0, service_ms=175.0, ttft_slo_ms=2500.0),
    ]
    fifo = simulate_flow_control(tenants, FlowControlConfig(mode="unprotected_fifo", seed=20261205))
    epp_fc = simulate_flow_control(tenants, FlowControlConfig(mode="epp_flow_control", seed=20261205))

    assert fifo.total_shed_429 == 0
    assert epp_fc.total_shed_429 > 0
    # EPP flow control dramatically slashes critical p99 TTFT and rescues critical SLO pass rate
    assert epp_fc.critical_ttft_p99_ms < fifo.critical_ttft_p99_ms * 0.25
    assert epp_fc.critical_slo_pass_pct > 95.0
    assert epp_fc.critical_slo_pass_pct > fifo.critical_slo_pass_pct
    assert epp_fc.standard_jain_fairness >= 0.95


def test_simulator_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        simulate_prefix_routing(RoutingPolicyConfig("unknown_policy"))
    with pytest.raises(ValueError):
        simulate_flow_control([], FlowControlConfig("epp_flow_control"))
    with pytest.raises(ValueError):
        simulate_pd_vs_colocated(PDSimConfig(mode="bad_mode"), WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"], ClusterFabric("F", 8, 8))


# --- 3. Adoption Gate Recommender Invariants ---


def test_adoption_gate_saffron_q2_selects_path1():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    fab = ClusterFabric("Saffron Q2", total_gpus=4, gpus_per_node=4, interconnect_gbps=25.0, rdma_enabled=False, platform_fte_available=0.75)
    wl = WorkloadProfile("Q2", 2800, 6500, 280, 0.62, num_active_loras=3, num_tenants=4, ttft_slo_ms=900.0, itl_slo_ms=50.0)
    dec = recommend_well_lit_path(m, fab, wl)
    assert dec.recommended_path == "PATH_1_INTELLIGENT_SCHEDULING"
    assert not dec.evaluations["PATH_2_PD_DISAGGREGATION"].feasible


def test_adoption_gate_saffron_q4_tcp_blocks_pd_but_rdma_adopts_pd():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    wl = WorkloadProfile("Q4 RAG+Code", 8500, 16384, 360, 0.55, num_active_loras=4, num_tenants=5, ttft_slo_ms=1100.0, itl_slo_ms=45.0)
    fab_tcp = ClusterFabric("12G TCP", total_gpus=12, gpus_per_node=4, interconnect_gbps=25.0, rdma_enabled=False, fabric_efficiency=0.70, platform_fte_available=1.5)
    fab_rdma = ClusterFabric("12G RDMA", total_gpus=12, gpus_per_node=4, interconnect_gbps=200.0, rdma_enabled=True, fabric_efficiency=0.85, platform_fte_available=1.5)

    dec_tcp = recommend_well_lit_path(m, fab_tcp, wl)
    dec_rdma = recommend_well_lit_path(m, fab_rdma, wl)
    assert dec_tcp.recommended_path == "PATH_1_INTELLIGENT_SCHEDULING"
    assert dec_rdma.recommended_path == "PATH_2_PD_DISAGGREGATION"


def test_adoption_gate_aldermoor_airgap_rejects_pd_and_wide_ep():
    m = WIDE_EP_DEFAULT_MODELS["gpt_oss_120b_mxfp4"]
    fab = ClusterFabric("Aldermoor 1x8", total_gpus=8, gpus_per_node=8, interconnect_gbps=25.0, rdma_enabled=False, platform_fte_available=0.80, air_gapped=True, osi_only=True)
    wl = WorkloadProfile("Records", 18000, 32768, 650, 0.35, num_tenants=2, ttft_slo_ms=4000.0, itl_slo_ms=120.0, interactive_strict_itl=False, requires_ha_redundancy=True)
    dec = recommend_well_lit_path(m, fab, wl)
    assert dec.recommended_path == "PATH_1_INTELLIGENT_SCHEDULING"
    assert not dec.evaluations["PATH_2_PD_DISAGGREGATION"].feasible
    assert not dec.evaluations["PATH_3_WIDE_EP_MOE"].feasible


def test_adoption_gate_nilgiri_stays_single_vllm():
    m = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    fab = ClusterFabric("Nilgiri", total_gpus=1, gpus_per_node=1, interconnect_gbps=10.0, rdma_enabled=False, platform_fte_available=0.10)
    wl = WorkloadProfile("Nilgiri", 2600, 8192, 180, 0.40, num_tenants=1, interactive_strict_itl=False, requires_ha_redundancy=False)
    dec = recommend_well_lit_path(m, fab, wl)
    assert dec.recommended_path == "SINGLE_VLLM"


def test_adoption_gate_frontier_moe_selects_wide_ep():
    m = WIDE_EP_DEFAULT_MODELS["frontier_moe_671b_fp8"]
    fab = ClusterFabric("IB400 32GPU", total_gpus=32, gpus_per_node=8, interconnect_gbps=400.0, rdma_enabled=True, fabric_efficiency=0.88, platform_fte_available=3.0)
    wl = WorkloadProfile("Frontier", 6000, 16384, 500, 0.50, num_tenants=6, ttft_slo_ms=1500.0, itl_slo_ms=45.0)
    dec = recommend_well_lit_path(m, fab, wl)
    assert dec.recommended_path == "PATH_3_WIDE_EP_MOE"


# --- 4. Kubernetes Manifest Validator Invariants ---


def test_validator_passes_all_clean_reference_profiles():
    assert validate_llmd_manifests(build_reference_manifests("saffron_path1")).passed
    assert validate_llmd_manifests(build_reference_manifests("saffron_path2_pd"), require_pd_consistency=True).passed
    assert validate_llmd_manifests(build_reference_manifests("wide_ep_lws"), require_wide_ep_lws=True).passed
    assert validate_llmd_manifests(
        build_reference_manifests("aldermoor_airgap_valid"),
        air_gap=True,
        allowed_registries=("registry.aldermoor.internal/",),
    ).passed


def test_validator_catches_all_five_airgap_violations():
    rep = validate_llmd_manifests(
        build_reference_manifests("aldermoor_airgap_broken"),
        air_gap=True,
        allowed_registries=("registry.aldermoor.internal/",),
    )
    assert not rep.passed
    rule_ids = {f.rule_id for f in rep.findings}
    assert {
        "LLMD-AIRGAP-001",
        "LLMD-AIRGAP-002",
        "LLMD-AIRGAP-003",
        "LLMD-AIRGAP-004",
        "LLMD-AIRGAP-005",
    }.issubset(rule_ids)
    assert rep.error_count == 5


def test_validator_catches_pd_model_mismatch_and_missing_sidecar():
    docs = build_reference_manifests("saffron_path2_pd")
    # Mutate Decode deployment: break MODEL_ID and strip routing sidecar
    decode_dep = [d for d in docs if d["metadata"]["name"] == "saffron-decode"][0]
    decode_dep["spec"]["template"]["spec"]["initContainers"] = []
    decode_dep["spec"]["template"]["spec"]["containers"][0]["env"][0]["value"] = "saffron/wrong-model-v1"

    rep = validate_llmd_manifests(docs, require_pd_consistency=True)
    assert not rep.passed
    rule_ids = {f.rule_id for f in rep.findings}
    assert "LLMD-PD-003" in rule_ids
    assert "LLMD-PD-004" in rule_ids


def test_validator_catches_lws_restart_policy_and_missing_rdma():
    docs = build_reference_manifests("wide_ep_lws")
    lws = [d for d in docs if d["kind"] == "LeaderWorkerSet"][0]
    lws["spec"]["leaderWorkerTemplate"]["restartPolicy"] = "None"
    lws["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]["resources"]["limits"] = {
        "nvidia.com/gpu": 8
    }
    rep = validate_llmd_manifests(docs, require_wide_ep_lws=True)
    assert not rep.passed
    rule_ids = {f.rule_id for f in rep.findings}
    assert "LLMD-LWS-003" in rule_ids
    assert "LLMD-LWS-004" in rule_ids


# --- 5. End-to-End Lab Runner & Summary Schema Invariant ---


def test_lab_runner_executes_and_writes_valid_summary():
    res = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch76" / "run_ch76.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in res.stdout
    summary_path = CODE_ROOT / "runs" / "ch76" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 76
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert "NOT EXECUTED" in data["live_gpu_cluster_status"]
    for key in (
        "section_a_kv_payloads",
        "section_a_nixl_handoff_ms",
        "section_b_epp_routing",
        "section_c_pd_vs_colocated",
        "section_d_flow_control",
        "section_e_wide_ep",
        "section_f_adoption_decisions",
        "section_g_manifest_validation",
    ):
        assert key in data
    assert data["section_f_adoption_decisions"]["saffron_q2_4gpu"]["recommended_path"] == "PATH_1_INTELLIGENT_SCHEDULING"
    assert data["section_f_adoption_decisions"]["saffron_q4_12gpu_rdma"]["recommended_path"] == "PATH_2_PD_DISAGGREGATION"
    assert data["section_f_adoption_decisions"]["saffron_q4_12gpu_tcp"]["recommended_path"] == "PATH_1_INTELLIGENT_SCHEDULING"
    assert data["section_f_adoption_decisions"]["aldermoor_airgap_8gpu"]["recommended_path"] == "PATH_1_INTELLIGENT_SCHEDULING"
    assert data["section_f_adoption_decisions"]["frontier_moe_32gpu"]["recommended_path"] == "PATH_3_WIDE_EP_MOE"
