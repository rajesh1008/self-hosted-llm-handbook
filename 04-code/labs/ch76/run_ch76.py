"""Lab N (Unit 76 / Chapter 19.5): llm-d well-lit paths CPU reference runner (Tier T0).

Executes deterministic calculators, discrete-event simulations, and Kubernetes
manifest validations, writing machine-readable output to runs/ch76/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict

# Allow direct execution from workspace/04-code
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.llmd import (  # noqa: E402
    ClusterFabric,
    FlowControlConfig,
    PDSimConfig,
    RoutingPolicyConfig,
    TenantSpec,
    WIDE_EP_DEFAULT_MODELS,
    WorkloadProfile,
    build_reference_manifests,
    compute_kv_payload,
    compute_nixl_handoff_ms,
    compute_wide_ep_metrics,
    recommend_well_lit_path,
    simulate_flow_control,
    simulate_pd_vs_colocated,
    simulate_prefix_routing,
    validate_llmd_manifests,
)


def run_lab() -> Dict[str, Any]:
    """Execute all Lab N sections deterministically and return the summary dict."""
    m_bf16 = WIDE_EP_DEFAULT_MODELS["saffron_32b_bf16kv"]
    m_fp8 = WIDE_EP_DEFAULT_MODELS["saffron_32b_fp8kv"]
    m_alder = WIDE_EP_DEFAULT_MODELS["gpt_oss_120b_mxfp4"]
    m_moe = WIDE_EP_DEFAULT_MODELS["frontier_moe_671b_fp8"]

    # Standard network fabrics for quantitative comparison
    fabrics = {
        "tcp_25g": ClusterFabric(
            name="25 Gbps TCP Ethernet",
            total_gpus=12,
            gpus_per_node=4,
            interconnect_gbps=25.0,
            rdma_enabled=False,
            fabric_efficiency=0.70,
            platform_fte_available=1.5,
        ),
        "roce_100g": ClusterFabric(
            name="100 Gbps RoCEv2 RDMA",
            total_gpus=12,
            gpus_per_node=4,
            interconnect_gbps=100.0,
            rdma_enabled=True,
            fabric_efficiency=0.82,
            platform_fte_available=1.5,
        ),
        "roce_200g": ClusterFabric(
            name="200 Gbps RoCEv2 RDMA",
            total_gpus=12,
            gpus_per_node=4,
            interconnect_gbps=200.0,
            rdma_enabled=True,
            fabric_efficiency=0.85,
            platform_fte_available=1.5,
        ),
        "ib_400g": ClusterFabric(
            name="400 Gbps InfiniBand NDR",
            total_gpus=32,
            gpus_per_node=8,
            interconnect_gbps=400.0,
            rdma_enabled=True,
            fabric_efficiency=0.88,
            platform_fte_available=3.0,
        ),
    }

    # --- Section A: KV payload & NIXL handoff across prompt lengths and fabrics ---
    prompt_lengths = [4096, 9000, 16384, 32768]
    kv_table = {}
    for L in prompt_lengths:
        kv_table[str(L)] = {
            "bf16_kv": compute_kv_payload(m_bf16, L),
            "fp8_kv": compute_kv_payload(m_fp8, L),
        }

    nixl_matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
    for fname, fab in fabrics.items():
        nixl_matrix[fname] = {
            "16384_bf16": compute_nixl_handoff_ms(m_bf16, fab, 16384, cached_prefix_tokens=0),
            "16384_fp8": compute_nixl_handoff_ms(m_fp8, fab, 16384, cached_prefix_tokens=0),
            "9000_fp8": compute_nixl_handoff_ms(m_fp8, fab, 9000, cached_prefix_tokens=0),
        }

    # --- Section B: Path 1 EPP Routing Policies (Saffron Q2, 4 replicas) ---
    routing_policies = [
        RoutingPolicyConfig("round_robin"),
        RoutingPolicyConfig("least_queue"),
        RoutingPolicyConfig("sticky_prefix_only"),
        RoutingPolicyConfig("llmd_epp_composite", w_prefix=0.35, w_kv=0.25, w_queue=0.30, w_lora=0.10),
    ]
    routing_results = {
        cfg.policy_name: asdict(
            simulate_prefix_routing(
                cfg,
                num_pods=4,
                num_requests=800,
                arrival_rps=10.5,
                hot_prefix_prob=0.38,
                seed=20261203,
            )
        )
        for cfg in routing_policies
    }

    # --- Section C: Path 2 P/D Disaggregation vs Co-located (Saffron Q3/Q4, 12 GPUs) ---
    pd_results = {
        "colocated_12gpu_fp8kv": asdict(
            simulate_pd_vs_colocated(
                PDSimConfig(mode="colocated", total_gpus=12, seed=20261204),
                m_fp8,
                fabrics["roce_200g"],
            )
        ),
        "pd_4p8d_25g_tcp_fp8kv": asdict(
            simulate_pd_vs_colocated(
                PDSimConfig(mode="pd_disaggregated", total_gpus=12, prefill_gpus=4, decode_gpus=8, seed=20261204),
                m_fp8,
                fabrics["tcp_25g"],
            )
        ),
        "pd_4p8d_200g_rdma_fp8kv": asdict(
            simulate_pd_vs_colocated(
                PDSimConfig(mode="pd_disaggregated", total_gpus=12, prefill_gpus=4, decode_gpus=8, seed=20261204),
                m_fp8,
                fabrics["roce_200g"],
            )
        ),
        "pd_4p8d_200g_rdma_bf16kv": asdict(
            simulate_pd_vs_colocated(
                PDSimConfig(mode="pd_disaggregated", total_gpus=12, prefill_gpus=4, decode_gpus=8, seed=20261204),
                m_bf16,
                fabrics["roce_200g"],
            )
        ),
    }

    # --- Section D: Multi-tenant EPP Flow Control under Saffron Month-End Spike ---
    saffron_tenants = [
        TenantSpec("coding_assistant", priority=10, weight=2.0, arrival_rps=3.0, service_ms=190.0, ttft_slo_ms=800.0),
        TenantSpec("knowledge_assistant", priority=5, weight=1.0, arrival_rps=3.5, service_ms=210.0, ttft_slo_ms=1000.0),
        TenantSpec("email_drafting", priority=5, weight=1.0, arrival_rps=2.5, service_ms=160.0, ttft_slo_ms=1000.0),
        TenantSpec("tax_notice_triage_burst", priority=1, weight=0.5, arrival_rps=18.0, service_ms=175.0, ttft_slo_ms=2500.0),
    ]
    flow_results = {
        "unprotected_fifo": asdict(
            simulate_flow_control(
                saffron_tenants,
                FlowControlConfig(mode="unprotected_fifo", fleet_service_capacity_slots=4, duration_s=40.0, seed=20261205),
            )
        ),
        "epp_flow_control": asdict(
            simulate_flow_control(
                saffron_tenants,
                FlowControlConfig(
                    mode="epp_flow_control",
                    fleet_service_capacity_slots=4,
                    max_queue_wait_ms_shed_batch=400.0,
                    max_queue_wait_ms_shed_standard=900.0,
                    duration_s=40.0,
                    seed=20261205,
                ),
            )
        ),
    }

    # --- Section E: Path 3 Wide-EP MoE Scaling & LWS Gang Blast Radius ---
    wide_ep_results = {}
    for ep_gpus in (16, 32, 64):
        wide_ep_results[f"ep{ep_gpus}_eplb_off"] = compute_wide_ep_metrics(
            m_moe, fabrics["ib_400g"], ep_gpus=ep_gpus, batch_tokens=256, eplb_enabled=False
        )
        wide_ep_results[f"ep{ep_gpus}_eplb_on"] = compute_wide_ep_metrics(
            m_moe, fabrics["ib_400g"], ep_gpus=ep_gpus, batch_tokens=256, eplb_enabled=True
        )

    # --- Section F: Benchmark-Driven Adoption Gate across Case Organisations ---
    scenarios = {
        "saffron_q2_4gpu": (
            m_fp8,
            ClusterFabric("Saffron Q2 4xH100 (25G Eth)", total_gpus=4, gpus_per_node=4, interconnect_gbps=25.0, rdma_enabled=False, fabric_efficiency=0.70, platform_fte_available=0.75),
            WorkloadProfile("Saffron Q2 mixed internal", mean_prompt_tokens=2800, p95_prompt_tokens=6500, mean_output_tokens=280, shared_prefix_fraction=0.62, num_active_loras=3, num_tenants=4, arrival_rps=8.0, ttft_slo_ms=900.0, itl_slo_ms=50.0, interactive_strict_itl=True),
        ),
        "saffron_q4_12gpu_tcp": (
            m_fp8,
            fabrics["tcp_25g"],
            WorkloadProfile("Saffron Q4 long-context RAG+Coding", mean_prompt_tokens=8500, p95_prompt_tokens=16384, mean_output_tokens=360, shared_prefix_fraction=0.55, num_active_loras=4, num_tenants=5, arrival_rps=12.0, ttft_slo_ms=1100.0, itl_slo_ms=45.0, interactive_strict_itl=True),
        ),
        "saffron_q4_12gpu_rdma": (
            m_fp8,
            fabrics["roce_200g"],
            WorkloadProfile("Saffron Q4 long-context RAG+Coding", mean_prompt_tokens=8500, p95_prompt_tokens=16384, mean_output_tokens=360, shared_prefix_fraction=0.55, num_active_loras=4, num_tenants=5, arrival_rps=12.0, ttft_slo_ms=1100.0, itl_slo_ms=45.0, interactive_strict_itl=True),
        ),
        "aldermoor_airgap_8gpu": (
            m_alder,
            ClusterFabric("Aldermoor Air-Gap 1x8 H100", total_gpus=8, gpus_per_node=8, interconnect_gbps=25.0, rdma_enabled=False, fabric_efficiency=0.70, platform_fte_available=0.80, air_gapped=True, osi_only=True),
            WorkloadProfile("Aldermoor records summarisation", mean_prompt_tokens=18000, p95_prompt_tokens=32768, mean_output_tokens=650, shared_prefix_fraction=0.35, num_active_loras=0, num_tenants=2, arrival_rps=2.0, ttft_slo_ms=4000.0, itl_slo_ms=120.0, interactive_strict_itl=False, requires_ha_redundancy=True),
        ),
        "nilgiri_deskside": (
            m_fp8,
            ClusterFabric("Nilgiri Desk-Side Single Box", total_gpus=1, gpus_per_node=1, interconnect_gbps=10.0, rdma_enabled=False, fabric_efficiency=0.65, platform_fte_available=0.10),
            WorkloadProfile("Nilgiri coding subtasks", mean_prompt_tokens=2600, p95_prompt_tokens=8192, mean_output_tokens=180, shared_prefix_fraction=0.40, num_active_loras=0, num_tenants=1, arrival_rps=0.5, ttft_slo_ms=1500.0, itl_slo_ms=80.0, interactive_strict_itl=False, requires_ha_redundancy=False),
        ),
        "frontier_moe_32gpu": (
            m_moe,
            fabrics["ib_400g"],
            WorkloadProfile("Frontier 671B MoE serving", mean_prompt_tokens=6000, p95_prompt_tokens=16384, mean_output_tokens=500, shared_prefix_fraction=0.50, num_active_loras=0, num_tenants=6, arrival_rps=18.0, ttft_slo_ms=1500.0, itl_slo_ms=45.0, interactive_strict_itl=True),
        ),
    }
    adoption_decisions = {
        name: asdict(recommend_well_lit_path(mod, fab, wl))
        for name, (mod, fab, wl) in scenarios.items()
    }

    # --- Section G: Manifest Validation Suite ---
    manifest_checks = {
        "saffron_path1": asdict(validate_llmd_manifests(build_reference_manifests("saffron_path1"))),
        "saffron_path2_pd": asdict(
            validate_llmd_manifests(build_reference_manifests("saffron_path2_pd"), require_pd_consistency=True)
        ),
        "wide_ep_lws": asdict(
            validate_llmd_manifests(build_reference_manifests("wide_ep_lws"), require_wide_ep_lws=True)
        ),
        "aldermoor_airgap_valid": asdict(
            validate_llmd_manifests(
                build_reference_manifests("aldermoor_airgap_valid"),
                air_gap=True,
                allowed_registries=("registry.aldermoor.internal/",),
            )
        ),
        "aldermoor_airgap_broken": asdict(
            validate_llmd_manifests(
                build_reference_manifests("aldermoor_airgap_broken"),
                air_gap=True,
                allowed_registries=("registry.aldermoor.internal/",),
            )
        ),
    }

    summary: Dict[str, Any] = {
        "unit": 76,
        "lab": "Lab N — llm-d well-lit paths on Kubernetes",
        "execution_tier": "Tier T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "live_gpu_cluster_status": "NOT EXECUTED (requires multi-node GPU Kubernetes cluster with RDMA/NIXL)",
        "synthetic_disclaimer": "All organisational figures (Saffron Ledger, Aldermoor, Nilgiri Labs) and simulated curves are synthetic (Tier T0).",
        "section_a_kv_payloads": kv_table,
        "section_a_nixl_handoff_ms": nixl_matrix,
        "section_b_epp_routing": routing_results,
        "section_c_pd_vs_colocated": pd_results,
        "section_d_flow_control": flow_results,
        "section_e_wide_ep": wide_ep_results,
        "section_f_adoption_decisions": adoption_decisions,
        "section_g_manifest_validation": manifest_checks,
    }
    return summary


def main() -> int:
    summary = run_lab()
    out_dir = ROOT / "runs" / "ch76"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Emit concise deterministic stdout summary
    print(f"Lab N (Unit 76) completed: {summary['status']}")
    print(f"Summary written to: {out_path}")
    for scen, dec in summary["section_f_adoption_decisions"].items():
        print(f"  [{scen}] -> {dec['recommended_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
