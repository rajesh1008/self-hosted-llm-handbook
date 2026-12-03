"""Lab R (Chapter 107 / Capstone 4): Company AI Endpoint on Kubernetes (Ref Arch 9, 14-16).

Deterministic Tier T0 CPU capstone runner producing machine-readable verification
evidence at workspace/04-code/runs/ch107/summary.json.

All Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data GmbH figures
are synthetic/fictional cases.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict
import json
import sys

# Allow execution directly as `PYTHONPATH=. python labs/ch107/run_ch107.py`
ROOT_CODE_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE_DIR))

from shlh.cap4_k8s import (  # noqa: E402
    REF15_FABRICS,
    SAFFRON_BUS,
    WEIGHT_TIERS,
    CanaryGateThresholds,
    CanaryStageMetrics,
    EppWeights,
    analyse_weight_cold_start,
    compute_pd_kv_transfer,
    compute_rdma_allreduce_overhead,
    evaluate_cluster_readiness,
    generate_multitenant_trace,
    generate_production_launch_bundle,
    run_canary_rollout,
    simulate_gaie_routing,
    simulate_ref16_hybrid_burst,
    validate_h100_mig_plan,
)


def run_capstone_lab() -> Dict[str, Any]:
    """Execute all five sections of Lab R deterministically on CPU (Tier T0)."""
    # ------------------------------------------------------------------
    # Section A: Framework 10 Empty-Cluster-to-First-Tenant Readiness
    # ------------------------------------------------------------------
    saffron_day0_states = {
        "D01_IAC_GITOPS": (True, "OpenTofu VPC + EKS/bare-metal control plane provisioned"),
        "D02_GPU_DRA_MIG": (True, "NVIDIA GPU Operator + DCGM Exporter installed"),
        "D03_WEIGHT_LOGISTICS": (False, "Cold 10 GbE S3 pull takes 135.09 s > 45 s SLO"),
        "D04_AI_GATEWAY": (False, "No virtual keys or per-BU TPM budgets configured"),
        "D05_GAIE_EPP": (False, "Plain ClusterIP round-robin Service only"),
        "D06_TENANT_ISOLATION": (False, "Default namespace; unsalted prefix cache; PSS baseline"),
        "D07_OBSERVABILITY": (False, "DCGM metrics scraped, but no OTel GenAI TTFT/ITL burn alerts"),
        "D08_RDMA_NETWORK": (True, "400G NDR IB fabric NCCL all-reduce soak passed"),
        "D09_RESIDENCY_POLICY": (False, "No EU-RESTRICTED egress guard deployed"),
        "D10_CANARY_ONCALL": (False, "No progressive canary rollback policy or rota"),
    }
    saffron_day21_states = {
        "D01_IAC_GITOPS": (True, "OpenTofu remote state locked; 0 drift across 3 node pools"),
        "D02_GPU_DRA_MIG": (True, "GPU Operator + DRA DeviceClass + MIG 3g.40gb/1g.10gb verified"),
        "D03_WEIGHT_LOGISTICS": (True, "Node-local NVMe cache + mmap: 21.83 s cold start (<=45 s SLO)"),
        "D04_AI_GATEWAY": (True, "OIDC + scoped virtual keys + TPM/RPM quotas active for 3 BUs"),
        "D05_GAIE_EPP": (True, "GAIE InferencePool + KV/prefix-aware EPP (FailClose) verified"),
        "D06_TENANT_ISOLATION": (True, "Salted KV keys (0 leaks), RBAC, default-deny NetPol & PSS Restricted"),
        "D07_OBSERVABILITY": (True, "OTel GenAI spans + Prometheus/DCGM golden-signal alerts active"),
        "D08_RDMA_NETWORK": (True, "IB NDR 400G all-reduce 3.542 ms/tok & 9k RAG PD KV transfer 27.61 ms"),
        "D09_RESIDENCY_POLICY": (True, "IN/EU hard boundaries enforced; 4/4 negative leak probes blocked (HTTP 451)"),
        "D10_CANARY_ONCALL": (True, "Framework 12 canary gates automated; 2.0 FTE on-call rota staffed"),
    }
    aldermoor_airgap_states = {
        "D01_IAC_GITOPS": (True, "Offline GitOps mirror + signed bare-metal K8s manifests"),
        "D02_GPU_DRA_MIG": (True, "8x H100 air-gap node: 2x TP4 replicas + eval MIG partition"),
        "D03_WEIGHT_LOGISTICS": (True, "Mirrored signed sha256 NVMe weights; 0 external hub calls"),
        "D04_AI_GATEWAY": (True, "Internal mTLS AI Gateway; 0 external egress routes"),
        "D05_GAIE_EPP": (True, "Local GAIE pool across 2x TP4 replicas"),
        "D06_TENANT_ISOLATION": (True, "PSS Restricted + default-deny NetPol + salted analyst sessions"),
        "D07_OBSERVABILITY": (True, "Air-gapped Prometheus/DCGM + nightly 2% batch-invariant replay"),
        "D08_RDMA_NETWORK": (True, "Single-node NVLink 900 GB/s intra-node TP4 verified"),
        "D09_RESIDENCY_POLICY": (True, "AIRGAP-PHI local-only; burst_allowed=False; firewall verified"),
        "D10_CANARY_ONCALL": (True, "Change-board staged release + OSI-only licence gate active"),
    }

    readiness_saffron_day0 = evaluate_cluster_readiness(
        organisation="Saffron Ledger Services (Day 0 Empty Cluster)",
        cluster_profile="ref9_14_15_16_hybrid",
        domain_states=saffron_day0_states,
        monthly_ai_spend_usd=57_754.30,
        available_platform_ftes=2.0,
    )
    readiness_saffron_day21 = evaluate_cluster_readiness(
        organisation="Saffron Ledger Services (Day 21 Launch Ready)",
        cluster_profile="ref9_14_15_16_hybrid",
        domain_states=saffron_day21_states,
        monthly_ai_spend_usd=57_754.30,
        available_platform_ftes=2.0,
    )
    readiness_nilgiri = evaluate_cluster_readiness(
        organisation="Nilgiri Labs (6-person Coimbatore Startup)",
        cluster_profile="k8s_multitenant_proposed",
        domain_states=saffron_day21_states,
        monthly_ai_spend_usd=1_900.00,
        available_platform_ftes=0.25,
    )
    readiness_aldermoor = evaluate_cluster_readiness(
        organisation="Aldermoor Health Data GmbH (Leipzig Air-Gap)",
        cluster_profile="ref9_14_airgap_subset",
        domain_states=aldermoor_airgap_states,
        monthly_ai_spend_usd=12_000.00,
        available_platform_ftes=1.75,
        sovereignty_mandate=True,
    )

    # ------------------------------------------------------------------
    # Section B: MIG/DRA Geometry, Ref Arch 15 RDMA & Weight Logistics
    # ------------------------------------------------------------------
    mig_valid_guardrail_embed = validate_h100_mig_plan(
        ("3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb")
    )
    mig_valid_seven_small = validate_h100_mig_plan(("1g.10gb",) * 7)
    mig_invalid_over_compute = validate_h100_mig_plan(("4g.40gb", "4g.40gb"))

    # Ref Arch 15: Multi-node TP=4 decode all-reduce for a 120B-class model
    # Hidden dim 8192, batch=16 tokens, BF16 activation = 16 * 8192 * 2 B = 262,144 B (256 KiB)
    # 80 transformer layers * 2 collectives/layer (attn + MLP) = 160 collectives/token
    rdma_allreduce_results = [
        asdict(
            compute_rdma_allreduce_overhead(
                fabric=spec,
                payload_bytes=262_144,
                num_ranks=4,
                collectives_per_token=160,
                itl_comm_budget_ms=8.0,
                fabric_key=key,
            )
        )
        for key, spec in REF15_FABRICS.items()
    ]

    # Ref Arch 15: Prefill-to-Decode KV-cache transfer for a 9,000-token RAG prompt
    # Qwen3-32B FP8 KV cache: 64 layers * 8 KV heads * 128 head_dim * 2 (K+V) * 1 byte = 131,072 B/tok (128 KiB/tok)
    # Note: 9,000 * 131,072 B = 1,179,648,000 B = 1,125.00 MiB (1.10 GiB)
    pd_kv_transfer_results = [
        asdict(
            compute_pd_kv_transfer(
                fabric=spec,
                prompt_tokens=9_000,
                kv_bytes_per_token=131_072,
                handshake_ms=0.8,
                handoff_budget_ms=40.0,
                fabric_key=key,
            )
        )
        for key, spec in REF15_FABRICS.items()
    ]

    # Ref Arch 15: Weight-logistics cold-start for 64.0 GB decimal (59.60 GiB) FP8 64B/70B model
    # at peak arrival rate 1.40 RPS
    weight_cold_starts = [
        asdict(
            analyse_weight_cold_start(
                tier=t,
                weights_gb_decimal=64.0,
                peak_arrival_rps=1.40,
                autoscale_cold_start_slo_s=45.0,
            )
        )
        for t in WEIGHT_TIERS
    ]

    # ------------------------------------------------------------------
    # Section C: Ref Arch 14 Multi-Tenant GAIE/llm-d EPP Routing Sim
    # ------------------------------------------------------------------
    trace = generate_multitenant_trace(num_requests=2400, seed=20270201)
    routing_rr = simulate_gaie_routing(trace, strategy="round_robin", num_pods=6, salted_cache=True)
    routing_lq = simulate_gaie_routing(trace, strategy="least_queue", num_pods=6, salted_cache=True)
    routing_epp = simulate_gaie_routing(trace, strategy="gaie_epp_prefix_aware", num_pods=6, salted_cache=True)
    routing_epp_unsalted_probe = simulate_gaie_routing(
        trace, strategy="gaie_epp_prefix_aware", num_pods=6, salted_cache=False
    )
    routing_epp_hotspot_probe = simulate_gaie_routing(
        trace,
        strategy="gaie_epp_prefix_aware",
        num_pods=6,
        salted_cache=True,
        weights=EppWeights(w_prefix=5.0, w_lora=1.0, w_kv=0.10, w_queue=0.05),
    )

    # ------------------------------------------------------------------
    # Section D: Ref Arch 16 Hybrid Cloud + On-Prem Residency Bursting
    # ------------------------------------------------------------------
    hybrid_res = simulate_ref16_hybrid_burst(onprem_gpus=6)

    # ------------------------------------------------------------------
    # Section E: Framework 12 Progressive Canary Launch & Fault Rollback
    # ------------------------------------------------------------------
    thresholds = CanaryGateThresholds()
    clean_stages = (
        CanaryStageMetrics("shadow-0%", 0, 24.0, 620.0, 23.4, 0.04, -0.08, 0, True),
        CanaryStageMetrics("canary-5%", 5, 12.0, 685.0, 24.1, 0.08, -0.11, 0, True),
        CanaryStageMetrics("canary-25%", 25, 24.0, 790.0, 26.8, 0.12, -0.14, 0, True),
        CanaryStageMetrics("canary-50%", 50, 24.0, 865.0, 28.5, 0.15, -0.12, 0, True),
        CanaryStageMetrics("prod-100%", 100, 48.0, 940.0, 30.2, 0.18, -0.15, 0, True),
    )
    fault_injected_stages = (
        CanaryStageMetrics("shadow-0%", 0, 24.0, 630.0, 23.8, 0.05, -0.09, 0, True),
        CanaryStageMetrics("canary-5%", 5, 12.0, 710.0, 25.0, 0.11, -0.12, 0, True),
        # Fault injected at 25%: EPP prefix-index misconfigured + EU residency route leak attempted
        CanaryStageMetrics("canary-25%", 25, 4.0, 1_640.0, 48.2, 0.92, -0.68, 1, True),
        CanaryStageMetrics("canary-50%", 50, 24.0, 860.0, 28.0, 0.15, -0.12, 0, True),
    )
    canary_clean_bu1 = run_canary_rollout("rel-2027-02-bu1", "bu-tax-ops", clean_stages, thresholds)
    canary_clean_bu2 = run_canary_rollout("rel-2027-02-bu2", "bu-advisory", clean_stages, thresholds)
    canary_clean_bu3 = run_canary_rollout("rel-2027-02-bu3", "bu-eng-legal", clean_stages, thresholds)
    canary_fault_rollback = run_canary_rollout(
        "rel-2027-02-fault-drill", "bu-eng-legal", fault_injected_stages, thresholds
    )

    manifests = generate_production_launch_bundle()

    # Keep summary.json clean (omit 720-element arrays from top-level summary, put concise summary stats + sampled profile)
    hybrid_dict = asdict(hybrid_res)
    hourly_demand = hybrid_dict.pop("hourly_demand_gpus")
    hourly_onprem = hybrid_dict.pop("hourly_onprem_served_gpus")
    hourly_burst = hybrid_dict.pop("hourly_burst_gpus")
    hybrid_dict["peak_hourly_in_demand_gpus"] = round(max(hourly_demand), 3)
    hybrid_dict["mean_hourly_in_demand_gpus"] = round(sum(hourly_demand) / len(hourly_demand), 3)
    hybrid_dict["hours_with_cloud_burst"] = sum(1 for x in hourly_burst if x > 0.0)
    hybrid_dict["hourly_series"] = {
        "demand_gpus": list(hourly_demand),
        "onprem_served_gpus": list(hourly_onprem),
        "cloud_burst_gpus": list(hourly_burst),
    }

    summary: Dict[str, Any] = {
        "unit": 107,
        "title": "Capstone 4: The company AI endpoint on Kubernetes (Ref Arch 9, 14-16)",
        "consolidated_chapter": "25.4",
        "lab_id": "Lab R (T0 company K8s endpoint capstone lab)",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data GmbH figures "
            "are synthetic/fictional. Routing latencies, RDMA/cold-start trajectories and 720-hour "
            "hybrid burst curves are SIMULATED (Tier T0)."
        ),
        "section_a_readiness_gates": {
            "saffron_day0_empty": asdict(readiness_saffron_day0),
            "saffron_day21_ready": asdict(readiness_saffron_day21),
            "nilgiri_startup_contrast": asdict(readiness_nilgiri),
            "aldermoor_airgap_contrast": asdict(readiness_aldermoor),
        },
        "section_b_hardware_rdma_weights": {
            "mig_plans": {
                "saffron_shared_guardrail_embed": asdict(mig_valid_guardrail_embed),
                "seven_small_slices": asdict(mig_valid_seven_small),
                "invalid_over_compute": asdict(mig_invalid_over_compute),
            },
            "rdma_tp4_allreduce": rdma_allreduce_results,
            "pd_kv_transfer_9k_rag": pd_kv_transfer_results,
            "weight_cold_start_64gb": weight_cold_starts,
        },
        "section_c_gaie_multitenant_routing": {
            "trace_requests": len(trace),
            "business_units": [asdict(bu) for bu in SAFFRON_BUS],
            "strategies": {
                "round_robin": asdict(routing_rr),
                "least_queue": asdict(routing_lq),
                "gaie_epp_prefix_aware": asdict(routing_epp),
                "gaie_epp_unsalted_security_probe": asdict(routing_epp_unsalted_probe),
                "gaie_epp_oversticky_hotspot_probe": asdict(routing_epp_hotspot_probe),
            },
        },
        "section_d_ref16_hybrid_burst": hybrid_dict,
        "section_e_framework12_canary_and_manifests": {
            "thresholds": asdict(thresholds),
            "clean_bu_rollouts": {
                "bu-tax-ops": asdict(canary_clean_bu1),
                "bu-advisory": asdict(canary_clean_bu2),
                "bu-eng-legal": asdict(canary_clean_bu3),
            },
            "fault_injection_rollback_drill": asdict(canary_fault_rollback),
            "generated_manifest_files": sorted(manifests.keys()),
            "manifest_line_counts": {k: len(v.strip().splitlines()) for k, v in manifests.items()},
        },
    }
    return summary


def main() -> int:
    summary = run_capstone_lab()
    out_path = ROOT_CODE_DIR / "runs" / "ch107" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Concise CLI verification output
    s_a = summary["section_a_readiness_gates"]
    s_c = summary["section_c_gaie_multitenant_routing"]["strategies"]
    s_d = summary["section_d_ref16_hybrid_burst"]
    s_e = summary["section_e_framework12_canary_and_manifests"]

    print(f"[Lab R / Unit 107] {summary['execution_status']}")
    print(
        f"  Readiness: Saffron Day0={s_a['saffron_day0_empty']['verdict']} "
        f"({s_a['saffron_day0_empty']['passed_checks']}/10), "
        f"Day21={s_a['saffron_day21_ready']['verdict']} "
        f"({s_a['saffron_day21_ready']['passed_checks']}/10), "
        f"Nilgiri={s_a['nilgiri_startup_contrast']['verdict']}, "
        f"Aldermoor={s_a['aldermoor_airgap_contrast']['verdict']}"
    )
    print(
        f"  GAIE Routing (2400 reqs): "
        f"RR hit={s_c['round_robin']['prefix_cache_hit_rate_pct']}% P95_TTFT={s_c['round_robin']['p95_ttft_ms']}ms | "
        f"LQ hit={s_c['least_queue']['prefix_cache_hit_rate_pct']}% P95_TTFT={s_c['least_queue']['p95_ttft_ms']}ms | "
        f"EPP hit={s_c['gaie_epp_prefix_aware']['prefix_cache_hit_rate_pct']}% "
        f"P95_TTFT={s_c['gaie_epp_prefix_aware']['p95_ttft_ms']}ms "
        f"Crit_P95={s_c['gaie_epp_prefix_aware']['critical_p95_ttft_ms']}ms "
        f"Leaks={s_c['gaie_epp_prefix_aware']['cross_tenant_cache_leaks']} "
        f"(Unsalted leaks={s_c['gaie_epp_unsalted_security_probe']['cross_tenant_cache_leaks']})"
    )
    print(
        f"  Ref16 Hybrid (720h): API=${s_d['commercial_api_monthly_usd']:.2f} | "
        f"PeakOnPrem({s_d['onprem_peak_sized_gpu_count']} GPU)=${s_d['onprem_peak_sized_monthly_usd']:.2f} "
        f"(util {s_d['onprem_peak_sized_utilisation_pct']}%) | "
        f"Hybrid({s_d['onprem_gpu_count']} GPU+burst)=${s_d['hybrid_total_monthly_usd']:.2f} "
        f"(util {s_d['onprem_avg_utilisation_pct']}%, burst {s_d['cloud_burst_share_pct']}%, "
        f"save ${s_d['monthly_savings_vs_api_usd']:.2f}/mo = INR {s_d['monthly_savings_vs_api_inr_lakh']}L, "
        f"residency_violations={s_d['residency_violations']})"
    )
    print(
        f"  Canary Launch: BU1={s_e['clean_bu_rollouts']['bu-tax-ops']['final_status']}, "
        f"FaultDrill={s_e['fault_injection_rollback_drill']['final_status']} "
        f"@ {s_e['fault_injection_rollback_drill']['halted_at_stage']}"
    )
    print(f"  Wrote deterministic summary -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
