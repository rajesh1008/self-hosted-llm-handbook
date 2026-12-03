"""Rigorous test suite for Unit 79: shlh.multicluster and Lab 79.1."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.multicluster import (
    ArtifactBundle,
    BurstEconomicsInput,
    ClientOrigin,
    ClusterEndpoint,
    DataClassification,
    EstateNode,
    RegionLoadProfile,
    WorkloadRequest,
    analyse_burst_economics,
    audit_estate_drift,
    check_storage_transfer_budget,
    cold_cache_prefill_multiplier,
    compute_bundle_manifest_digest,
    compute_latency_budget,
    estimate_queue_delay_ms,
    fibre_rtt_lower_bound_ms,
    plan_promotion_waves,
    route_request,
    simulate_failover_event,
    size_n_plus_1_regions,
    symmetric_n_plus_1_overhead_ratio,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Global latency-budget arithmetic & fibre physics
# ---------------------------------------------------------------------------


def test_fibre_rtt_lower_bound_physics_exact() -> None:
    # 1,000 km geodesic * 1.40 inflation = 1,400 km fibre -> 2 * 1,400 / 200 = 14.0 ms + 2.0 hop = 16.0 ms
    rtt = fibre_rtt_lower_bound_ms(1_000.0, routing_inflation=1.40, speed_km_per_ms=200.0, hop_overhead_ms=2.0)
    assert math.isclose(rtt, 16.0, rel_tol=1e-9)


def test_fibre_rtt_validation_errors() -> None:
    with pytest.raises(ValueError):
        fibre_rtt_lower_bound_ms(-10.0)
    with pytest.raises(ValueError):
        fibre_rtt_lower_bound_ms(100.0, routing_inflation=0.9)
    with pytest.raises(ValueError):
        fibre_rtt_lower_bound_ms(100.0, speed_km_per_ms=0.0)


def test_queue_delay_monotonic_and_clamped() -> None:
    q0 = estimate_queue_delay_ms(0.0, 50.0)
    q50 = estimate_queue_delay_ms(0.50, 50.0, cv_sq=1.0)
    q80 = estimate_queue_delay_ms(0.80, 50.0, cv_sq=1.0)
    q_sat = estimate_queue_delay_ms(1.50, 50.0, cv_sq=1.0, max_util_clamp=0.96)
    assert q0 == 0.0
    assert math.isclose(q50, 50.0, rel_tol=1e-9)  # M/M/1 at rho=0.5 -> W_q = E[S]
    assert math.isclose(q80, 200.0, rel_tol=1e-9)  # M/M/1 at rho=0.8 -> 4 * E[S]
    assert q_sat > q80 and math.isfinite(q_sat)


def test_latency_budget_warm_vs_cold_tls_and_dns() -> None:
    warm = compute_latency_budget(
        wan_rtt_ms=100.0,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=101,
        prefill_tps=10_000.0,
        tpot_ms=20.0,
        gateway_ms=10.0,
        utilisation=0.50,
        cv_sq=1.0,
        warm_connection=True,
        dns_cached=True,
        stream_tail_ms=0.0,
    )
    cold = compute_latency_budget(
        wan_rtt_ms=100.0,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=101,
        prefill_tps=10_000.0,
        tpot_ms=20.0,
        gateway_ms=10.0,
        utilisation=0.50,
        cv_sq=1.0,
        warm_connection=False,
        dns_cached=False,
        dns_lookup_ms=25.0,
        stream_tail_ms=0.0,
    )
    # 600 uncached / 10,000 = 60 ms prefill; M/M/1 at rho=0.5 -> 60 ms queue; RTT 100 + GW 10 = 230 ms TTFT
    assert math.isclose(warm.ttft_ms, 230.0, rel_tol=1e-6)
    assert math.isclose(warm.decode_ms, 2_000.0, rel_tol=1e-6)
    assert math.isclose(warm.e2e_ms, 2_230.0, rel_tol=1e-6)
    # Cold adds 25 ms DNS + 2 * 100 ms TCP/TLS 1.3 = 225 ms
    assert math.isclose(cold.ttft_ms - warm.ttft_ms, 225.0, rel_tol=1e-6)


def test_latency_budget_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_latency_budget(-1.0, 100, 0, 10, 1000.0, 10.0)
    with pytest.raises(ValueError):
        compute_latency_budget(10.0, 100, 150, 10, 1000.0, 10.0)
    with pytest.raises(ValueError):
        compute_latency_budget(10.0, 100, 0, 0, 1000.0, 10.0)


# ---------------------------------------------------------------------------
# 2. Residency-constrained multi-region routing invariants
# ---------------------------------------------------------------------------


def _sample_clusters() -> list[ClusterEndpoint]:
    return [
        ClusterEndpoint(
            cluster_id="in-mumbai",
            region="ap-south-1",
            jurisdiction="IN",
            tier="regional_k8s",
            allowed_classifications=(DataClassification.INDIA_CLIENT_ZERO_RETENTION, DataClassification.INTERNAL_NON_PII),
            compulsion_set=("IN",),
            capacity_tps=10_000.0,
            current_load_tps=5_000.0,
            prefill_tps=14_000.0,
            tpot_ms=16.0,
        ),
        ClusterEndpoint(
            cluster_id="us-cheap-burst",
            region="us-east-1",
            jurisdiction="US",
            tier="neocloud_burst",
            allowed_classifications=(DataClassification.PUBLIC, DataClassification.INTERNAL_NON_PII),
            compulsion_set=("US",),
            capacity_tps=20_000.0,
            current_load_tps=1_000.0,
            prefill_tps=20_000.0,
            tpot_ms=12.0,
            cost_per_mtok_usd=0.15,
        ),
        ClusterEndpoint(
            cluster_id="eu-frankfurt",
            region="eu-central-1",
            jurisdiction="EU",
            tier="regional_k8s",
            allowed_classifications=(DataClassification.EU_CONTRACT_RESTRICTED,),
            compulsion_set=("EU",),
            capacity_tps=5_000.0,
            current_load_tps=2_000.0,
            prefill_tps=13_000.0,
            tpot_ms=17.0,
        ),
        ClusterEndpoint(
            cluster_id="eu-us-hyperscaler",
            region="eu-central-1",
            jurisdiction="EU",
            tier="regional_k8s",
            allowed_classifications=(DataClassification.EU_CONTRACT_RESTRICTED,),
            compulsion_set=("EU", "US"),  # US CLOUD Act reach
            capacity_tps=10_000.0,
            current_load_tps=1_000.0,
            prefill_tps=18_000.0,
            tpot_ms=14.0,
        ),
    ]


def test_router_blocks_forbidden_compulsion_set_even_in_same_region() -> None:
    origin = ClientOrigin("eu", "Frankfurt", "EU", {"eu-frankfurt": 4.0, "eu-us-hyperscaler": 2.0, "in-mumbai": 130.0})
    req = WorkloadRequest(
        request_id="r-eu-1",
        workload="eu_contract_review",
        classification=DataClassification.EU_CONTRACT_RESTRICTED,
        required_jurisdictions=("EU",),
        forbidden_compulsions=("US",),
        prompt_tokens=10_000,
        cached_prefix_tokens=1_000,
        output_tokens=500,
        ttft_slo_ms=3_000.0,
        e2e_slo_ms=30_000.0,
        allow_burst=True,
    )
    decision = route_request(req, origin, _sample_clusters())
    assert decision.selected_cluster == "eu-frankfurt"
    assert decision.residency_verified is True
    assert "forbidden_compulsion:US" in decision.rejected_reasons["eu-us-hyperscaler"]


def test_router_fails_closed_when_residency_region_down() -> None:
    clusters = _sample_clusters()
    # Mark sovereign eu-frankfurt unhealthy
    clusters[2] = ClusterEndpoint(**{**clusters[2].__dict__, "is_healthy": False})
    origin = ClientOrigin("eu", "Frankfurt", "EU", {"eu-frankfurt": 4.0, "eu-us-hyperscaler": 2.0, "in-mumbai": 130.0, "us-cheap-burst": 90.0})
    req = WorkloadRequest(
        request_id="r-eu-fail",
        workload="eu_contract_review",
        classification=DataClassification.EU_CONTRACT_RESTRICTED,
        required_jurisdictions=("EU",),
        forbidden_compulsions=("US",),
        prompt_tokens=10_000,
        cached_prefix_tokens=1_000,
        output_tokens=500,
        ttft_slo_ms=3_000.0,
        e2e_slo_ms=30_000.0,
        allow_burst=True,
    )
    decision = route_request(req, origin, clusters)
    assert decision.selected_cluster is None
    assert decision.residency_verified is True
    assert "cluster_unhealthy" in decision.rejected_reasons["eu-frankfurt"]


def test_router_prefers_owned_cluster_before_paid_burst() -> None:
    in_burst = ClusterEndpoint(
        cluster_id="in-neo-burst",
        region="ap-south-1",
        jurisdiction="IN",
        tier="neocloud_burst",
        allowed_classifications=(DataClassification.INDIA_CLIENT_ZERO_RETENTION,),
        compulsion_set=("IN",),
        capacity_tps=10_000.0,
        current_load_tps=500.0,  # almost idle, faster queue
        prefill_tps=18_000.0,
        tpot_ms=14.0,
        cost_per_mtok_usd=0.80,
    )
    clusters = [_sample_clusters()[0], in_burst]
    origin = ClientOrigin("in", "Mumbai", "IN", {"in-mumbai": 3.0, "in-neo-burst": 3.0})
    req = WorkloadRequest(
        request_id="r-in-1",
        workload="tax_notice_triage",
        classification=DataClassification.INDIA_CLIENT_ZERO_RETENTION,
        required_jurisdictions=("IN",),
        forbidden_compulsions=(),
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=200,
        ttft_slo_ms=500.0,
        e2e_slo_ms=10_000.0,
        allow_burst=True,
    )
    dec_normal = route_request(req, origin, clusters)
    assert dec_normal.selected_cluster == "in-mumbai"
    assert dec_normal.is_burst is False

    # Now saturate owned Mumbai to 92% -> should spill to in-neo-burst
    saturated_mumbai = ClusterEndpoint(**{**clusters[0].__dict__, "current_load_tps": 9_200.0})
    dec_burst = route_request(req, origin, [saturated_mumbai, in_burst])
    assert dec_burst.selected_cluster == "in-neo-burst"
    assert dec_burst.is_burst is True


def test_airgap_enclave_isolation() -> None:
    airgap = ClusterEndpoint(
        cluster_id="eu-leipzig-airgap",
        region="eu-central-leipzig",
        jurisdiction="EU",
        tier="airgap_node",
        allowed_classifications=(DataClassification.AIRGAP_HEALTH_PHI,),
        compulsion_set=("EU",),
        capacity_tps=10_000.0,
        current_load_tps=2_000.0,
        prefill_tps=24_000.0,
        tpot_ms=11.0,
        is_airgapped=True,
    )
    ext_origin = ClientOrigin("eu_client", "Frankfurt", "EU", {"eu-leipzig-airgap": 9.0, "eu-frankfurt": 3.0})
    req = WorkloadRequest(
        request_id="r-air",
        workload="airgap_records_summary",
        classification=DataClassification.AIRGAP_HEALTH_PHI,
        required_jurisdictions=("EU",),
        forbidden_compulsions=("US",),
        prompt_tokens=16_000,
        cached_prefix_tokens=0,
        output_tokens=400,
        ttft_slo_ms=2_500.0,
        e2e_slo_ms=15_000.0,
        require_airgap=True,
    )
    # Request requiring airgap cannot route to non-airgapped eu-frankfurt
    dec_non_airgap = route_request(req, ext_origin, [_sample_clusters()[2]])
    assert dec_non_airgap.selected_cluster is None
    assert "airgap_required" in dec_non_airgap.rejected_reasons["eu-frankfurt"]

    # Inside Leipzig enclave, routes cleanly to airgap node
    enclave_origin = ClientOrigin("leipzig_airgap_enclave", "Leipzig", "EU", {"eu-leipzig-airgap": 0.6})
    dec_ok = route_request(req, enclave_origin, [airgap])
    assert dec_ok.selected_cluster == "eu-leipzig-airgap"


# ---------------------------------------------------------------------------
# 3. N+1 regional failover capacity sizing & cold-cache surge
# ---------------------------------------------------------------------------


def test_symmetric_n_plus_1_overhead_formula() -> None:
    # R=2, u_norm=0.65, u_fail=0.85 -> 2*(0.65/0.85) - 1 = 0.529411...
    assert math.isclose(symmetric_n_plus_1_overhead_ratio(2, 0.65, 0.85), (2.0 * 0.65 / 0.85) - 1.0, rel_tol=1e-9)
    # R=5 -> (5/4)*(0.65/0.85) = 0.9559 < 1 -> 0.0 overhead
    assert symmetric_n_plus_1_overhead_ratio(5, 0.65, 0.85) == 0.0
    with pytest.raises(ValueError):
        symmetric_n_plus_1_overhead_ratio(1)


def test_cold_cache_prefill_multiplier_exact() -> None:
    # h=0.60, f_p=0.35 -> 0.65 + 0.35 / 0.40 = 0.65 + 0.875 = 1.525
    assert math.isclose(cold_cache_prefill_multiplier(0.60, 0.35), 1.525, rel_tol=1e-9)
    assert math.isclose(cold_cache_prefill_multiplier(0.0, 0.35), 1.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        cold_cache_prefill_multiplier(1.0, 0.35)


def test_n_plus_1_sizing_rejects_mixed_jurisdictions() -> None:
    with pytest.raises(ValueError):
        size_n_plus_1_regions([
            RegionLoadProfile("in-mumbai", "IN", 10_000.0, 7_000.0, 2_500.0),
            RegionLoadProfile("eu-frankfurt", "EU", 5_000.0, 3_000.0, 2_500.0),
        ])


def test_n_plus_1_sizing_satisfies_every_single_region_outage() -> None:
    regions = [
        RegionLoadProfile("r1", "IN", 14_000.0, 9_500.0, 2_500.0, 0.65, 0.85, 0.60),
        RegionLoadProfile("r2", "IN", 7_000.0, 4_500.0, 2_500.0, 0.65, 0.85, 0.60),
    ]
    res = size_n_plus_1_regions(regions)
    total_peak = 21_000.0
    for outage in regions:
        surviving_cap = sum(
            res.per_region_gpus[r.region_id] * r.gpu_unit_tps * r.failover_util_cap
            for r in regions
            if r.region_id != outage.region_id
        )
        assert surviving_cap >= total_peak - 1e-9
    assert res.per_region_gpus == {"r1": 10, "r2": 10}
    assert res.total_gpus == 20
    assert res.baseline_no_failover_gpus == 14
    assert res.cold_cache_safe is False  # cold_cache_peak_util = 1.134 > 0.95


def test_failover_timeline_recovers_after_cache_warmup() -> None:
    pts = simulate_failover_event(
        displaced_tps=14_000.0,
        native_tps=7_000.0,
        surviving_capacity_tps=25_000.0,
        steady_prefix_hit_rate=0.60,
        ttft_slo_ms=500.0,
        total_minutes=25,
    )
    assert len(pts) == 25
    assert pts[0].phase == "steady_state"
    assert pts[0].slo_breached is False
    # Peak spike breaches SLO during cold-cache surge, then recovers cleanly by minute 24
    assert any(p.slo_breached for p in pts)
    assert pts[-1].slo_breached is False
    assert pts[-1].effective_prefix_hit_rate > 0.58


# ---------------------------------------------------------------------------
# 4. Burst-to-neocloud TCO & break-even economics
# ---------------------------------------------------------------------------


def test_burst_economics_crossover_direction() -> None:
    short_burst = analyse_burst_economics(
        BurstEconomicsInput(
            monthly_dedicated_gpu_usd=1_900.0,
            burst_hourly_gpu_usd=4.50,
            peak_duration_hours=144.0,
            burst_gpus_needed=4,
            egress_gb_per_month=120.0,
            egress_usd_per_gb=0.09,
            cold_start_minutes_per_event=8.0,
            burst_events_per_month=12,
        )
    )
    long_load = analyse_burst_economics(
        BurstEconomicsInput(
            monthly_dedicated_gpu_usd=1_900.0,
            burst_hourly_gpu_usd=4.50,
            peak_duration_hours=511.0,
            burst_gpus_needed=4,
            egress_gb_per_month=425.0,
            egress_usd_per_gb=0.09,
            cold_start_minutes_per_event=8.0,
            burst_events_per_month=30,
        )
    )
    assert short_burst.recommendation == "burst_to_neocloud"
    assert short_burst.monthly_savings_usd > 4_900.0
    assert math.isclose(short_burst.monthly_savings_inr, short_burst.monthly_savings_usd * 90.0, rel_tol=1e-6)
    assert long_load.recommendation == "provision_dedicated_gpus"
    assert long_load.monthly_savings_usd < 0.0
    assert 0.50 < short_burst.breakeven_utilisation < 0.65


# ---------------------------------------------------------------------------
# 5. Cross-cluster drift auditing & storage transfer arithmetic
# ---------------------------------------------------------------------------


def _canonical_bundle() -> ArtifactBundle:
    return ArtifactBundle(
        bundle_id="b-1",
        model_name="Gemma-4-31B",
        weight_oci_digest="sha256:aaa",
        quant_format="FP8",
        quant_group_size=64,
        tokenizer_sha256="sha256:bbb",
        chat_template_sha256="sha256:ccc",
        generation_profile_fp="fp-1",
        lora_adapter_digest="sha256:ddd",
        engine_image_digest="sha256:eee",
        licence_spdx="Apache-2.0",
        osi_approved=True,
    )


def test_drift_auditor_catches_all_critical_and_high_classes() -> None:
    canon = _canonical_bundle()
    non_osi = ArtifactBundle(**{**canon.__dict__, "osi_approved": False, "licence_spdx": "Custom"})
    g32 = ArtifactBundle(**{**canon.__dict__, "quant_group_size": 32})
    nodes = [
        EstateNode("n1", "Mumbai", "regional_k8s", "IN", 2, True, canon, 100, unpinned_tag_detected=True),
        EstateNode("n2", "Leipzig", "airgap_node", "EU", 4, False, non_osi, 0, cloud_egress_disabled=False),
        EstateNode("n3", "Bengaluru", "laptop", "IN", 0, True, g32, 1200, cloud_egress_disabled=False),
    ]
    report = audit_estate_drift(canon, nodes, max_telemetry_lag_s=900)
    assert report.promotion_gate_pass is False
    assert report.airgap_compliant is False
    assert report.drifted_nodes == 3
    fields = {f.field for f in report.findings}
    assert {"unpinned_tag", "airgap_osi_licence", "airgap_egress_lock", "quant_group_size", "laptop_cloud_egress", "telemetry_lag_s"} <= fields


def test_drift_auditor_passes_clean_fleet_and_waves_ordered() -> None:
    canon = _canonical_bundle()
    nodes = [
        EstateNode("n-eu", "Frankfurt", "regional_k8s", "EU", 3, True, canon, 100),
        EstateNode("n-dev", "Bengaluru", "laptop", "IN", 0, True, canon, 200),
        EstateNode("n-in", "Mumbai", "regional_k8s", "IN", 2, True, canon, 120),
    ]
    report = audit_estate_drift(canon, nodes)
    assert report.promotion_gate_pass is True
    assert report.compliant_nodes == 3
    assert len(compute_bundle_manifest_digest(canon)) == 64

    waves = plan_promotion_waves(nodes)
    assert [w.wave_index for w in waves] == [0, 2, 3]


def test_storage_transfer_decimal_gb_vs_binary_gib_and_mirror_speedup() -> None:
    # 30.7 GiB = 32,963,870,720 bytes = 32.964 decimal GB
    tb = check_storage_transfer_budget(
        weight_bytes=32_963_870_720,
        wan_link_gbps=2.0,
        nodes_per_region=8,
        regions_count=3,
        protocol_efficiency=0.85,
        lan_p2p_gbps=10.0,
    )
    assert math.isclose(tb.size_binary_gib, 30.7, abs_tol=0.01)
    assert math.isclose(tb.size_decimal_gb, 32.964, abs_tol=0.01)
    assert tb.size_decimal_gb > tb.size_binary_gib
    assert tb.regional_mirror_p2p_seconds < tb.naive_hub_pull_seconds
    assert tb.speedup_factor > 5.0


# ---------------------------------------------------------------------------
# 6. End-to-end Lab 79.1 CLI runner & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_runner_cli_and_summary_schema() -> None:
    runner = CODE_ROOT / "labs" / "ch79" / "run_ch79.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    summary_path = CODE_ROOT / "runs" / "ch79" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 79
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_latency_budgets",
        "section_b_routing_simulation",
        "section_c_failover_sizing",
        "section_d_burst_economics",
        "section_e_drift_and_transfer",
    ):
        assert key in data

    # Verify zero residency leakage across all three routing scenarios
    sec_b = data["section_b_routing_simulation"]
    assert sec_b["steady_state"]["residency_violations"] == 0
    assert sec_b["steady_state"]["burst_share"] == 0.0
    assert sec_b["month_end_india_burst"]["residency_violations"] == 0
    assert sec_b["month_end_india_burst"]["burst_share"] > 0.30
    assert sec_b["eu_frankfurt_outage_fail_closed"]["residency_violations"] == 0
    assert sec_b["eu_frankfurt_outage_fail_closed"]["blocked_requests"] == 40

    # Verify clean vs drifted audit gates
    sec_e = data["section_e_drift_and_transfer"]
    assert sec_e["drifted_audit"]["promotion_gate_pass"] is False
    assert sec_e["clean_audit"]["promotion_gate_pass"] is True
