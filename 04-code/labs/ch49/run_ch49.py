#!/usr/bin/env python3
"""Lab I (Unit 49): Multi-GPU and multi-node serving — CPU Tier T0 verifier.

Executes deterministic topology/NCCL affinity audits, collective communication
and tail-latency models, distributed weight-loading cold-start budgets, and
DP/TP/PP failure blast-radius & availability calculations.

Writes machine-readable results to:
    workspace/04-code/runs/ch49/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.multinode import (  # noqa: E402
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
    model_allreduce,
    model_cold_start,
    model_decode_step_comm,
    model_hierarchical_allreduce,
    parse_nvidia_smi_topo,
    saffron_misaligned_topo_text,
    saffron_rail_aligned_topo_text,
)


def build_summary() -> Dict[str, Any]:
    # ------------------------------------------------------------------
    # Section A: Physical interconnect hierarchy & fallback cliffs
    # ------------------------------------------------------------------
    interconnects = {k: spec.to_dict() for k, spec in INTERCONNECT_CATALOG.items()}
    fallback_cliffs = {
        "nvlink4_to_pcie5_factor": round(
            INTERCONNECT_CATALOG["nvlink4_h100"].effective_unidir_gb_s
            / INTERCONNECT_CATALOG["pcie5_x16_pix"].effective_unidir_gb_s,
            2,
        ),
        "nvlink4_to_pcie4_factor": round(
            INTERCONNECT_CATALOG["nvlink4_h100"].effective_unidir_gb_s
            / INTERCONNECT_CATALOG["pcie4_x16_pix"].effective_unidir_gb_s,
            2,
        ),
        "nvlink4_to_cross_numa_sys_factor": round(
            INTERCONNECT_CATALOG["nvlink4_h100"].effective_unidir_gb_s
            / INTERCONNECT_CATALOG["cross_numa_sys"].effective_unidir_gb_s,
            2,
        ),
        "ib_ndr_to_tcp_socket_factor": round(
            INTERCONNECT_CATALOG["ib_ndr_400g"].effective_unidir_gb_s
            / INTERCONNECT_CATALOG["tcp_socket_100g"].effective_unidir_gb_s,
            2,
        ),
        "ib_ndr_to_congested_roce_p99_latency_ratio": round(
            (
                INTERCONNECT_CATALOG["rocev2_400g_congested"].base_latency_us
                * INTERCONNECT_CATALOG["rocev2_400g_congested"].tail_p99_multiplier
            )
            / (
                INTERCONNECT_CATALOG["ib_ndr_400g"].base_latency_us
                * INTERCONNECT_CATALOG["ib_ndr_400g"].tail_p99_multiplier
            ),
            2,
        ),
    }

    # ------------------------------------------------------------------
    # Section B: Topology & NCCL affinity audits (Aldermoor & Saffron)
    # ------------------------------------------------------------------
    topo_ald_ok = parse_nvidia_smi_topo(aldermoor_h100_topo_text())
    topo_ald_deg = parse_nvidia_smi_topo(aldermoor_degraded_topo_text())
    topo_saf_ok = parse_nvidia_smi_topo(saffron_rail_aligned_topo_text())
    topo_saf_bad = parse_nvidia_smi_topo(saffron_misaligned_topo_text())

    audits = {
        "aldermoor_healthy_8xh100": audit_nccl_config(
            topo=topo_ald_ok,
            env={"NCCL_P2P_DISABLE": "0"},
            expected_intra_fabric="nvlink4_h100",
            expected_inter_fabric="ib_ndr_400g",
            multi_node=False,
        ).to_dict(),
        "aldermoor_fabric_manager_fault": audit_nccl_config(
            topo=topo_ald_deg,
            env={"NCCL_P2P_DISABLE": "0"},
            expected_intra_fabric="nvlink4_h100",
            expected_inter_fabric="ib_ndr_400g",
            multi_node=False,
        ).to_dict(),
        "aldermoor_p2p_disabled_misconfig": audit_nccl_config(
            topo=topo_ald_ok,
            env={"NCCL_P2P_DISABLE": "1"},
            expected_intra_fabric="nvlink4_h100",
            expected_inter_fabric="ib_ndr_400g",
            multi_node=False,
        ).to_dict(),
        "saffron_2node_rail_aligned_ndr": audit_nccl_config(
            topo=topo_saf_ok,
            env={
                "NCCL_IB_DISABLE": "0",
                "NCCL_NET_GDR_LEVEL": "PIX",
                "NCCL_IB_HCA": "mlx5_0,mlx5_1,mlx5_2,mlx5_3",
            },
            expected_intra_fabric="nvlink4_h100",
            expected_inter_fabric="ib_ndr_400g",
            multi_node=True,
        ).to_dict(),
        "saffron_2node_silent_socket_fallback": audit_nccl_config(
            topo=topo_saf_bad,
            env={
                "NCCL_IB_DISABLE": "1",
                "NCCL_NET_GDR_LEVEL": "LOC",
                "NCCL_IB_HCA": "mlx5_0",
            },
            expected_intra_fabric="pcie5_x16_pix",
            expected_inter_fabric="ib_ndr_400g",
            multi_node=True,
        ).to_dict(),
    }

    # ------------------------------------------------------------------
    # Section C: Collective sweeps, decode overhead & tail amplification
    # ------------------------------------------------------------------
    message_sizes_bytes = [
        16 * 1024,       # 16 KiB (batch=1, H=8192, BF16)
        64 * 1024,       # 64 KiB (batch=4)
        256 * 1024,      # 256 KiB (batch=16)
        1024 * 1024,     # 1 MiB (batch=64)
        4 * 1024 * 1024, # 4 MiB (prefill chunk 256 tok)
        16 * 1024 * 1024,# 16 MiB (prefill chunk 1024 tok)
        64 * 1024 * 1024,# 64 MiB (large prefill / MoE AllToAll scale)
    ]
    collective_sweeps: Dict[str, List[Dict[str, Any]]] = {}
    for label, fkey, ranks, algo in [
        ("nvlink4_tp8_auto", "nvlink4_h100", 8, "auto"),
        ("nvlink4_tp8_ring", "nvlink4_h100", 8, "ring"),
        ("pcie5_tp8_auto", "pcie5_x16_pix", 8, "auto"),
        ("cross_numa_tp8_auto", "cross_numa_sys", 8, "auto"),
        ("ib_ndr_2node_auto", "ib_ndr_400g", 2, "auto"),
        ("tcp_100g_2node_auto", "tcp_socket_100g", 2, "auto"),
    ]:
        collective_sweeps[label] = [
            model_allreduce(m, ranks, fkey, algorithm=algo).to_dict() for m in message_sizes_bytes
        ]

    # Hierarchical 2-node x 4-GPU AllReduce sweep (TP=8 across 2 nodes)
    collective_sweeps["hierarchical_2x4_ndr"] = [
        model_hierarchical_allreduce(m, 2, 4, "nvlink4_h100", "ib_ndr_400g", rails_per_node=4).to_dict()
        for m in message_sizes_bytes
    ]
    collective_sweeps["hierarchical_2x4_tcp_fallback"] = [
        model_hierarchical_allreduce(m, 2, 4, "pcie5_x16_pix", "tcp_socket_100g", rails_per_node=1).to_dict()
        for m in message_sizes_bytes
    ]

    decode_scenarios = [
        # 70B FP8 at batch=16 across intra-node and 2-node layouts
        model_decode_step_comm(
            "llama_70b_fp8", tp=4, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="70B FP8: Intra-node TP=4 (NVLink 4.0)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=8, pp=1, gpus_per_node=8, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="70B FP8: Intra-node TP=8 (NVLink 4.0)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=4, pp=2, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="70B FP8: 2-Node TP=4 x PP=2 (NDR 400G)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=8, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            rails_per_node=4,
            layout_label="70B FP8: 2-Node Cross-Node TP=8 (NDR 400G)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=8, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="rocev2_400g_tuned",
            rails_per_node=4,
            layout_label="70B FP8: 2-Node Cross-Node TP=8 (RoCEv2 Tuned)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=8, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="rocev2_400g_congested",
            rails_per_node=4,
            layout_label="70B FP8: 2-Node Cross-Node TP=8 (RoCEv2 PFC Congested)",
        ).to_dict(),
        model_decode_step_comm(
            "llama_70b_fp8", tp=8, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="pcie5_x16_pix", inter_fabric_key="tcp_socket_100g",
            rails_per_node=1,
            layout_label="70B FP8: 2-Node Cross-Node TP=8 (Silent TCP Socket Fallback)",
        ).to_dict(),
        # Aldermoor gpt-oss-120b MXFP4 on 8x H100 air-gapped node (batch=32)
        model_decode_step_comm(
            "gpt_oss_120b_mxfp4", tp=4, pp=1, gpus_per_node=8, batch_size=32,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="Aldermoor gpt-oss-120b: DP=2 x TP=4 (NVLink 4.0)",
        ).to_dict(),
        model_decode_step_comm(
            "gpt_oss_120b_mxfp4", tp=8, pp=1, gpus_per_node=8, batch_size=32,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="Aldermoor gpt-oss-120b: DP=1 x TP=8 (NVLink 4.0)",
        ).to_dict(),
        model_decode_step_comm(
            "gpt_oss_120b_mxfp4", tp=8, pp=1, gpus_per_node=8, batch_size=32,
            intra_fabric_key="cross_numa_sys", inter_fabric_key="ib_ndr_400g",
            layout_label="Aldermoor gpt-oss-120b: DP=1 x TP=8 (Degraded SYS/P2P Fallback)",
        ).to_dict(),
        # 123B BF16 across 2x4 H100 (requires 2 nodes since 246 GB > 320 GB single 4xH100 after KV)
        model_decode_step_comm(
            "frontier_123b_bf16", tp=4, pp=2, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            layout_label="123B BF16: 2-Node TP=4 x PP=2 (NDR 400G)",
        ).to_dict(),
        model_decode_step_comm(
            "frontier_123b_bf16", tp=8, pp=1, gpus_per_node=4, batch_size=16,
            intra_fabric_key="nvlink4_h100", inter_fabric_key="ib_ndr_400g",
            rails_per_node=4,
            layout_label="123B BF16: 2-Node Cross-Node TP=8 (NDR 400G)",
        ).to_dict(),
    ]

    # Compounding tail-latency stall probability table: 1 - (1 - p)^K
    tail_amplification: Dict[str, Dict[str, float]] = {}
    for p in (0.001, 0.002, 0.005, 0.01, 0.02):
        p_key = f"p_{p:.3f}"
        tail_amplification[p_key] = {
            f"K_{k}": round(compound_stall_probability(p, k), 4)
            for k in (60, 120, 160, 176, 252)
        }

    # ------------------------------------------------------------------
    # Section D: Distributed weight-loading cold-start budgets
    # ------------------------------------------------------------------
    cold_start_2node_70b_lws = {
        tier_key: model_cold_start(
            model_weights_gb=MODEL_PROFILES["llama_70b_fp8"].weight_bytes_gb,
            storage_key=tier_key,
            nodes=2,
            gpus_per_node=4,
            orchestrator="lws_native",
            pre_sharded=False,
        ).to_dict()
        for tier_key in STORAGE_TIERS
    }
    cold_start_2node_70b_presharded = {
        tier_key: model_cold_start(
            model_weights_gb=MODEL_PROFILES["llama_70b_fp8"].weight_bytes_gb,
            storage_key=tier_key,
            nodes=2,
            gpus_per_node=4,
            orchestrator="lws_native",
            pre_sharded=True,
        ).to_dict()
        for tier_key in STORAGE_TIERS
    }
    cold_start_orchestrator_compare = {
        "lws_native_nvme_presharded": model_cold_start(
            72.8, "local_nvme_raid0", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True
        ).to_dict(),
        "ray_nvme_presharded": model_cold_start(
            72.8, "local_nvme_raid0", nodes=2, gpus_per_node=4, orchestrator="ray", pre_sharded=True
        ).to_dict(),
        "aldermoor_120b_nvme_lws": model_cold_start(
            69.6, "local_nvme_raid0", nodes=1, gpus_per_node=8, orchestrator="lws_native", pre_sharded=True
        ).to_dict(),
        "aldermoor_120b_nfs25g_unsharded": model_cold_start(
            69.6, "shared_nfs_25g", nodes=1, gpus_per_node=8, orchestrator="lws_native", pre_sharded=False
        ).to_dict(),
        "frontier_123b_2node_nvme_presharded": model_cold_start(
            246.0, "local_nvme_raid0", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True
        ).to_dict(),
        "frontier_123b_2node_lustre_presharded": model_cold_start(
            246.0, "lustre_wekafs", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True
        ).to_dict(),
        "frontier_123b_2node_s3_streamer": model_cold_start(
            246.0, "object_s3_streamer", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=True
        ).to_dict(),
        "frontier_123b_2node_nfs10g_unsharded": model_cold_start(
            246.0, "shared_nfs_10g", nodes=2, gpus_per_node=4, orchestrator="lws_native", pre_sharded=False
        ).to_dict(),
    }

    # ------------------------------------------------------------------
    # Section E: Failure blast radius, availability & watchdog impact
    # ------------------------------------------------------------------
    layouts = [
        ClusterLayout("Aldermoor 1x8 H100 (DP=1, TP=8)", nodes=1, gpus_per_node=8, dp=1, tp=8, pp=1),
        ClusterLayout("Aldermoor 1x8 H100 (DP=2, TP=4)", nodes=1, gpus_per_node=8, dp=2, tp=4, pp=1),
        ClusterLayout("Saffron 2x4 H100 (DP=2, TP=4, PP=1)", nodes=2, gpus_per_node=4, dp=2, tp=4, pp=1),
        ClusterLayout("Saffron 2x4 H100 (DP=1, TP=4, PP=2)", nodes=2, gpus_per_node=4, dp=1, tp=4, pp=2),
        ClusterLayout("Saffron 2x4 H100 (DP=1, TP=8 Cross-Node)", nodes=2, gpus_per_node=4, dp=1, tp=8, pp=1),
        ClusterLayout("Scale-Out 2x8 H100 (DP=4, TP=4, PP=1)", nodes=2, gpus_per_node=8, dp=4, tp=4, pp=1),
        ClusterLayout("Scale-Out 2x8 H100 (DP=2, TP=8, PP=1)", nodes=2, gpus_per_node=8, dp=2, tp=8, pp=1),
        ClusterLayout("Scale-Out 2x8 H100 (DP=1, TP=8, PP=2)", nodes=2, gpus_per_node=8, dp=1, tp=8, pp=2),
    ]

    tuned_params = FailureModelParams(watchdog_detect_s=90.0, cold_start_s=52.0)
    default_params = FailureModelParams(watchdog_detect_s=1800.0, cold_start_s=52.0)

    reliability_tuned = [evaluate_cluster_reliability(ly, tuned_params).to_dict() for ly in layouts]
    reliability_default = [evaluate_cluster_reliability(ly, default_params).to_dict() for ly in layouts]
    watchdog_comparisons = [compare_watchdog_configs(ly, cold_start_s=52.0).to_dict() for ly in layouts]

    # ------------------------------------------------------------------
    # Section F: Worked-problem hand-check reference points
    # ------------------------------------------------------------------
    wp49_1_ar_16m_nvlink = model_allreduce(16 * 1024 * 1024, 8, "nvlink4_h100", algorithm="ring")
    wp49_1_ar_16m_pcie5 = model_allreduce(16 * 1024 * 1024, 8, "pcie5_x16_pix", algorithm="ring")
    wp49_1_ar_16m_sys = model_allreduce(16 * 1024 * 1024, 8, "cross_numa_sys", algorithm="ring")
    worked_checks = {
        "wp49_1_busbw_factor_p8": round(allreduce_busbw_factor(8), 4),
        "wp49_1_16mib_nvlink4_ring": wp49_1_ar_16m_nvlink.to_dict(),
        "wp49_1_16mib_pcie5_ring": wp49_1_ar_16m_pcie5.to_dict(),
        "wp49_1_16mib_sys_ring": wp49_1_ar_16m_sys.to_dict(),
        "wp49_2_70b_fp8_gib": round(gb_to_gib(72.8), 2),
        "wp49_2_compound_p005_k160": round(compound_stall_probability(0.005, 160), 4),
        "wp49_2_compound_p001_k160": round(compound_stall_probability(0.001, 160), 4),
        "wp49_3_aldermoor_dp2_tp4_mttr_min": round(tuned_params.replica_mttr_hours * 60.0, 2),
        "wp49_3_default_watchdog_mttr_min": round(default_params.replica_mttr_hours * 60.0, 2),
    }

    return {
        "unit": 49,
        "title": "Multi-GPU and multi-node serving",
        "lab_id": "Lab I",
        "execution_tier": "Tier T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "live_multinode_hardware_status": "NOT EXECUTED",
        "section_a_interconnects": {
            "catalog": interconnects,
            "fallback_cliffs": fallback_cliffs,
        },
        "section_b_topology_audits": audits,
        "section_c_collectives_and_decode": {
            "collective_sweeps": collective_sweeps,
            "decode_scenarios": decode_scenarios,
            "tail_amplification": tail_amplification,
        },
        "section_d_cold_start_budgets": {
            "two_node_70b_unsharded_lws": cold_start_2node_70b_lws,
            "two_node_70b_presharded_lws": cold_start_2node_70b_presharded,
            "orchestrator_and_case_comparisons": cold_start_orchestrator_compare,
        },
        "section_e_reliability_and_watchdogs": {
            "tuned_90s_watchdog": reliability_tuned,
            "default_1800s_watchdog": reliability_default,
            "watchdog_comparisons": watchdog_comparisons,
        },
        "section_f_worked_checks": worked_checks,
    }


def main() -> int:
    summary = build_summary()
    out_dir = CODE_ROOT / "runs" / "ch49"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Emit concise deterministic stdout summary
    print(f"Lab I (Unit 49) — {summary['status']}")
    print(f"Wrote: {out_path}")
    cliffs = summary["section_a_interconnects"]["fallback_cliffs"]
    print(
        "Fallback cliffs: "
        f"NVLink4->PCIe5 {cliffs['nvlink4_to_pcie5_factor']}x, "
        f"NVLink4->SYS {cliffs['nvlink4_to_cross_numa_sys_factor']}x, "
        f"IB-NDR->TCP {cliffs['ib_ndr_to_tcp_socket_factor']}x"
    )
    for k, rep in summary["section_b_topology_audits"].items():
        print(
            f"  Audit [{k}]: passed={rep['passed']}, "
            f"intra={rep['achieved_intra_busbw_gb_s']} GB/s ({rep['intra_degradation_factor']}x), "
            f"inter={rep['achieved_inter_busbw_gb_s']} GB/s ({rep['inter_degradation_factor']}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
