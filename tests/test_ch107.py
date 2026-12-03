"""Rigorous pytest suite for Original Unit 107 (Capstone 4: Company AI Endpoint on K8s).

Covers binary GiB vs decimal GB arithmetic, MIG geometry boundaries, Ref Arch 15
RDMA & weight-logistics physics, Framework 10 readiness gates, Ref Arch 14 GAIE/EPP
prefix-aware routing & tenant salting, Ref Arch 16 hybrid residency enforcement,
Framework 12 canary launch/rollback invariants, manifest validity, and Lab R CLI output.
"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import pytest

from shlh.cap4_k8s import (
    REF15_FABRICS,
    WEIGHT_TIERS,
    CanaryGateThresholds,
    CanaryStageMetrics,
    EppWeights,
    PodRuntimeState,
    analyse_weight_cold_start,
    check_residency_policy,
    compute_pd_kv_transfer,
    compute_rdma_allreduce_overhead,
    evaluate_canary_stage,
    evaluate_cluster_readiness,
    gb_to_gib,
    generate_multitenant_trace,
    generate_production_launch_bundle,
    gib_to_gb,
    run_canary_rollout,
    salted_prefix_key,
    score_epp_pod,
    simulate_gaie_routing,
    simulate_ref16_hybrid_burst,
    validate_h100_mig_plan,
)


# ---------------------------------------------------------------------------
# 1. Unit conversions & MIG hardware geometry
# ---------------------------------------------------------------------------

def test_gb_gib_conversion_precision_and_negative_guard() -> None:
    assert round(gb_to_gib(80.0), 3) == 74.506
    assert round(gib_to_gb(gb_to_gib(64.0)), 6) == 64.0
    with pytest.raises(ValueError):
        gb_to_gib(-1.0)
    with pytest.raises(ValueError):
        gib_to_gb(-0.5)


def test_h100_mig_valid_and_boundary_plans() -> None:
    plan_mixed = validate_h100_mig_plan(("3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb"))
    assert plan_mixed.valid is True
    assert plan_mixed.used_compute_slices == 7
    assert plan_mixed.used_memory_slices == 8
    assert plan_mixed.allocated_gb_decimal == 80.0
    assert plan_mixed.unallocated_gb_decimal == 0.0

    plan_7x1g = validate_h100_mig_plan(("1g.10gb",) * 7)
    assert plan_7x1g.valid is True
    assert plan_7x1g.used_compute_slices == 7
    assert plan_7x1g.used_memory_slices == 7
    assert plan_7x1g.unallocated_gb_decimal == 10.0


def test_h100_mig_rejects_excess_slices_and_unknown_profiles() -> None:
    over_compute = validate_h100_mig_plan(("4g.40gb", "4g.40gb"))
    assert over_compute.valid is False
    assert "compute slices 8 > 7" in over_compute.reason

    over_mem = validate_h100_mig_plan(("1g.20gb",) * 5)
    assert over_mem.valid is False
    assert "memory slices 10 > 8" in over_mem.reason

    with pytest.raises(ValueError):
        validate_h100_mig_plan(())
    with pytest.raises(ValueError):
        validate_h100_mig_plan(("9g.90gb",))


# ---------------------------------------------------------------------------
# 2. Ref Arch 15: RDMA collectives, PD KV transfer & weight cold-start physics
# ---------------------------------------------------------------------------

def test_rdma_allreduce_ib_beats_roce_and_tcp_breaks_budget() -> None:
    ib = compute_rdma_allreduce_overhead(REF15_FABRICS["ib_ndr_400g"], 262_144, 4, 160, 8.0, "ib_ndr_400g")
    roce = compute_rdma_allreduce_overhead(REF15_FABRICS["rocev2_100g"], 262_144, 4, 160, 8.0, "rocev2_100g")
    tcp = compute_rdma_allreduce_overhead(REF15_FABRICS["tcp_25g"], 262_144, 4, 160, 8.0, "tcp_25g")

    assert ib.meets_itl_comm_budget is True
    assert ib.total_comm_per_token_ms < roce.total_comm_per_token_ms < tcp.total_comm_per_token_ms
    assert tcp.meets_itl_comm_budget is False
    assert tcp.total_comm_per_token_ms > 50.0  # TCP destroys multi-node TP decode


def test_rdma_allreduce_input_validation() -> None:
    with pytest.raises(ValueError):
        compute_rdma_allreduce_overhead(REF15_FABRICS["ib_ndr_400g"], 262_144, 1, 160)
    with pytest.raises(ValueError):
        compute_rdma_allreduce_overhead(REF15_FABRICS["ib_ndr_400g"], 0, 4, 160)


def test_pd_kv_transfer_ib_within_budget_tcp_exceeds() -> None:
    ib = compute_pd_kv_transfer(REF15_FABRICS["ib_ndr_400g"], 9_000, 131_072, 0.8, 40.0, "ib_ndr_400g")
    tcp = compute_pd_kv_transfer(REF15_FABRICS["tcp_25g"], 9_000, 131_072, 0.8, 40.0, "tcp_25g")

    assert round(ib.total_kv_mib, 2) == 1125.00
    assert ib.within_handoff_budget is True
    assert tcp.within_handoff_budget is False
    assert tcp.total_pd_handoff_ms > 500.0


def test_weight_cold_start_ordering_and_autoscale_slo() -> None:
    results = {
        t.tier_id: analyse_weight_cold_start(t, weights_gb_decimal=64.0, peak_arrival_rps=1.4, autoscale_cold_start_slo_s=45.0)
        for t in WEIGHT_TIERS
    }
    assert results["s3_cold_10g"].meets_autoscale_slo is False
    assert results["s3_cold_10g"].total_cold_start_s > 120.0
    assert results["s3_streamer_100g"].meets_autoscale_slo is True
    assert results["nvme_local_cache"].meets_autoscale_slo is True
    assert results["gds_ram_tier"].meets_autoscale_slo is True
    assert (
        results["gds_ram_tier"].total_cold_start_s
        < results["nvme_local_cache"].total_cold_start_s
        < results["s3_streamer_100g"].total_cold_start_s
        < results["s3_cold_10g"].total_cold_start_s
    )


# ---------------------------------------------------------------------------
# 3. Framework 10: Empty-Cluster-to-First-Tenant Readiness Gate
# ---------------------------------------------------------------------------

def test_framework10_readiness_verdicts_across_all_three_cases() -> None:
    all_pass = {
        f"D{i:02d}_{name}": (True, "ok")
        for i, name in [
            (1, "IAC_GITOPS"),
            (2, "GPU_DRA_MIG"),
            (3, "WEIGHT_LOGISTICS"),
            (4, "AI_GATEWAY"),
            (5, "GAIE_EPP"),
            (6, "TENANT_ISOLATION"),
            (7, "OBSERVABILITY"),
            (8, "RDMA_NETWORK"),
            (9, "RESIDENCY_POLICY"),
            (10, "CANARY_ONCALL"),
        ]
    }
    partial = dict(all_pass)
    partial["D06_TENANT_ISOLATION"] = (False, "missing PSS Restricted")

    r_go = evaluate_cluster_readiness("Saffron Ready", "hybrid", all_pass, 57_754.0, 2.0)
    r_hold = evaluate_cluster_readiness("Saffron Partial", "hybrid", partial, 57_754.0, 2.0)
    r_nilgiri = evaluate_cluster_readiness("Nilgiri", "k8s", all_pass, 1_900.0, 0.25)
    r_aldermoor = evaluate_cluster_readiness(
        "Aldermoor", "airgap", all_pass, 12_000.0, 1.75, sovereignty_mandate=True
    )

    assert r_go.verdict == "GO_FIRST_TENANT"
    assert r_go.readiness_score_pct == 100.0
    assert r_hold.verdict == "HOLD_REMEDIATE"
    assert "D06_TENANT_ISOLATION" in r_hold.mandatory_failed
    assert r_nilgiri.verdict == "NO_GO_PLATFORM_FIT"
    assert r_aldermoor.verdict == "GO_FIRST_TENANT"


# ---------------------------------------------------------------------------
# 4. Ref Arch 14: GAIE/llm-d Prefix-Aware Routing & Tenant Isolation
# ---------------------------------------------------------------------------

def test_salted_prefix_key_isolates_identical_prompts_across_tenants() -> None:
    k_advisory = salted_prefix_key("bu-advisory", "pool-rag-32b", "policy-pack-1")
    k_eval = salted_prefix_key("bu-eval-replay", "pool-rag-32b", "policy-pack-1")
    k_advisory_repeat = salted_prefix_key("bu-advisory", "pool-rag-32b", "policy-pack-1")
    assert k_advisory == k_advisory_repeat
    assert k_advisory != k_eval


def test_epp_scoring_prefers_warm_prefix_unless_severely_congested() -> None:
    reqs = generate_multitenant_trace(num_requests=20, seed=42)
    req = reqs[0]
    key = salted_prefix_key(req.tenant_id, "m", req.prefix_group)
    w = EppWeights()

    warm_pod = PodRuntimeState("p0", 100_000, 15_000.0, 58.0, kv_used_tokens=20_000, queue_depth=1, loaded_lora=req.lora_adapter)
    warm_pod.record_prefix(key, 1.0)
    cold_pod = PodRuntimeState("p1", 100_000, 15_000.0, 58.0, kv_used_tokens=20_000, queue_depth=1, loaded_lora="")
    assert score_epp_pod(req, warm_pod, key, w) > score_epp_pod(req, cold_pod, key, w)

    # Severely congested warm pod should lose to an idle cold pod
    overloaded_warm = PodRuntimeState("p2", 100_000, 15_000.0, 58.0, kv_used_tokens=96_000, queue_depth=18, loaded_lora=req.lora_adapter)
    overloaded_warm.record_prefix(key, 1.0)
    idle_cold = PodRuntimeState("p3", 100_000, 15_000.0, 58.0, kv_used_tokens=5_000, queue_depth=0, loaded_lora="")
    assert score_epp_pod(req, idle_cold, key, w) > score_epp_pod(req, overloaded_warm, key, w)


def test_gaie_epp_outperforms_round_robin_and_eliminates_cross_tenant_leaks() -> None:
    trace = generate_multitenant_trace(num_requests=1200, seed=20270201)
    rr = simulate_gaie_routing(trace, strategy="round_robin", num_pods=6, salted_cache=True)
    lq = simulate_gaie_routing(trace, strategy="least_queue", num_pods=6, salted_cache=True)
    epp = simulate_gaie_routing(trace, strategy="gaie_epp_prefix_aware", num_pods=6, salted_cache=True)
    unsalted = simulate_gaie_routing(trace, strategy="gaie_epp_prefix_aware", num_pods=6, salted_cache=False)

    assert epp.prefix_cache_hit_rate_pct > rr.prefix_cache_hit_rate_pct + 20.0
    assert epp.prefix_cache_hit_rate_pct > lq.prefix_cache_hit_rate_pct + 15.0
    assert epp.p95_ttft_ms < rr.p95_ttft_ms
    assert epp.critical_p95_ttft_ms < rr.critical_p95_ttft_ms
    assert epp.cross_tenant_cache_leaks == 0
    assert unsalted.cross_tenant_cache_leaks > 0  # proves why tenant salting is mandatory!


def test_gaie_invalid_strategy_raises() -> None:
    trace = generate_multitenant_trace(num_requests=10, seed=1)
    with pytest.raises(ValueError):
        simulate_gaie_routing(trace, strategy="random_invalid")


def test_oversticky_epp_hotspot_degrades_tail_ttft_vs_balanced_epp() -> None:
    trace = generate_multitenant_trace(num_requests=1200, seed=20270201)
    balanced = simulate_gaie_routing(trace, strategy="gaie_epp_prefix_aware", num_pods=6, salted_cache=True)
    hotspot = simulate_gaie_routing(
        trace,
        strategy="gaie_epp_prefix_aware",
        num_pods=6,
        salted_cache=True,
        weights=EppWeights(w_prefix=5.0, w_lora=1.0, w_kv=0.10, w_queue=0.05),
    )
    assert hotspot.p95_ttft_ms > balanced.p95_ttft_ms


def test_canary_empty_sequence_raises() -> None:
    with pytest.raises(ValueError):
        run_canary_rollout("rel-empty", "bu-tax-ops", ())


# ---------------------------------------------------------------------------
# 5. Ref Arch 16: Hybrid Cloud + On-Premises Residency-Bounded Bursting
# ---------------------------------------------------------------------------

def test_residency_policy_matrix_enforces_hard_boundaries() -> None:
    assert check_residency_policy("IN-CONFIDENTIAL", "onprem-pune-dc").allowed is True
    assert check_residency_policy("IN-CONFIDENTIAL", "cloud-in-mumbai-sovereign").allowed is True
    assert check_residency_policy("IN-CONFIDENTIAL", "cloud-us-east-public").http_status == 451
    assert check_residency_policy("EU-RESTRICTED", "cloud-eu-frankfurt-sovereign").allowed is True
    assert check_residency_policy("EU-RESTRICTED", "onprem-pune-dc").allowed is False
    assert check_residency_policy("AIRGAP-PHI", "cloud-eu-frankfurt-sovereign").http_status == 451
    assert check_residency_policy("AIRGAP-PHI", "onprem-leipzig-airgap").allowed is True


def test_ref16_hybrid_beats_api_and_peak_onprem_with_zero_violations() -> None:
    res = simulate_ref16_hybrid_burst(onprem_gpus=6)
    assert res.hours_simulated == 720
    assert res.residency_violations == 0
    assert res.blocked_misconfig_attempts == 4
    assert res.hybrid_total_monthly_usd < res.onprem_peak_sized_monthly_usd
    assert res.hybrid_total_monthly_usd < res.commercial_api_monthly_usd
    assert res.onprem_avg_utilisation_pct > res.onprem_peak_sized_utilisation_pct
    assert res.cloud_in_burst_gpu_hours > 0.0
    assert res.cloud_eu_sovereign_gpu_hours > 0.0
    # Chargeback sums exactly to hybrid total within rounding tolerance
    assert abs(sum(res.bu_chargeback_usd.values()) - res.hybrid_total_monthly_usd) <= 0.05


# ---------------------------------------------------------------------------
# 6. Framework 12: Canary Launch Gate & Production Manifest Bundle
# ---------------------------------------------------------------------------

def test_framework12_canary_clean_promotion_and_fault_rollback() -> None:
    t = CanaryGateThresholds()
    clean = (
        CanaryStageMetrics("shadow-0%", 0, 24.0, 620.0, 23.0, 0.05, -0.05, 0, True),
        CanaryStageMetrics("canary-5%", 5, 12.0, 700.0, 25.0, 0.10, -0.10, 0, True),
        CanaryStageMetrics("prod-100%", 100, 48.0, 920.0, 30.0, 0.18, -0.15, 0, True),
    )
    ok_rep = run_canary_rollout("r1", "bu-tax-ops", clean, t)
    assert ok_rep.final_status == "LAUNCHED_100PCT"
    assert ok_rep.stages[-1].action == "COMPLETE_LAUNCH"

    faulty = (
        CanaryStageMetrics("shadow-0%", 0, 24.0, 620.0, 23.0, 0.05, -0.05, 0, True),
        CanaryStageMetrics("canary-25%", 25, 4.0, 1_550.0, 49.0, 0.85, -0.60, 1, False),
        CanaryStageMetrics("prod-100%", 100, 48.0, 900.0, 29.0, 0.15, -0.10, 0, True),
    )
    rb_rep = run_canary_rollout("r2", "bu-eng-legal", faulty, t)
    assert rb_rep.final_status == "ROLLED_BACK"
    assert rb_rep.halted_at_stage == "canary-25%"
    assert len(rb_rep.stages) == 2  # halted immediately; never promoted to prod-100%
    assert len(rb_rep.stages[-1].failed_invariants) == 6  # all 6 invariants caught


def test_evaluate_single_canary_stage_residency_zero_tolerance() -> None:
    m = CanaryStageMetrics("canary-5%", 5, 12.0, 650.0, 22.0, 0.05, 0.0, 1, True)
    dec = evaluate_canary_stage(m)
    assert dec.passed is False
    assert dec.action == "ROLLBACK_IMMEDIATE"
    assert any("residency_violations" in f for f in dec.failed_invariants)


def test_generated_manifests_contain_critical_security_and_gaie_fields() -> None:
    bundle = generate_production_launch_bundle()
    assert len(bundle) == 5
    assert 'effect = "NoSchedule"' in bundle["opentofu_gpu_pool.tf"]
    assert "kind: DeviceClass" in bundle["dra_mig_guardrail.yaml"]
    assert "kind: ResourceClaimTemplate" in bundle["dra_mig_guardrail.yaml"]
    assert "kind: InferencePool" in bundle["gaie_inference_pool.yaml"]
    assert "failureMode: FailClose" in bundle["gaie_inference_pool.yaml"]
    assert "pod-security.kubernetes.io/enforce: restricted" in bundle["tenant_pss_isolation.yaml"]
    assert "kind: NetworkPolicy" in bundle["tenant_pss_isolation.yaml"]
    assert "DCGM_FI_DEV_XID_ERRORS" in bundle["observability_alerts.yaml"]
    assert "gen_ai_server_time_to_first_token_bucket" in bundle["observability_alerts.yaml"]


# ---------------------------------------------------------------------------
# 7. End-to-End Lab R CLI Runner & Deterministic Summary Schema Verification
# ---------------------------------------------------------------------------

def test_lab_r_cli_execution_and_summary_json_schema() -> None:
    code_root = Path(__file__).resolve().parents[1]
    runner = code_root / "labs" / "ch107" / "run_ch107.py"
    summary_path = code_root / "runs" / "ch107" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 107
    assert data["consolidated_chapter"] == "25.4"
    assert data["section_a_readiness_gates"]["saffron_day0_empty"]["verdict"] == "HOLD_REMEDIATE"
    assert data["section_a_readiness_gates"]["saffron_day21_ready"]["verdict"] == "GO_FIRST_TENANT"
    assert data["section_a_readiness_gates"]["nilgiri_startup_contrast"]["verdict"] == "NO_GO_PLATFORM_FIT"
    assert data["section_a_readiness_gates"]["aldermoor_airgap_contrast"]["verdict"] == "GO_FIRST_TENANT"
    assert data["section_d_ref16_hybrid_burst"]["residency_violations"] == 0
    assert data["section_e_framework12_canary_and_manifests"]["fault_injection_rollback_drill"]["final_status"] == "ROLLED_BACK"
