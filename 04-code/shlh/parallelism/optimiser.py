"""TP scaling crossover solver and running-case distributed layout optimisers.

Implements:
- Intra-node NVLink vs inter-node IB/RoCE/Ethernet TP decode latency sweeps.
- Closed-form break-even alpha_max solver for cross-node Tensor Parallelism.
- Aldermoor Health Data GmbH 8x H100 air-gapped node layout reconciliation (Ch 8 -> Unit 48).
- Saffron Ledger Services 70B-class TP vs DP vs PP Pareto frontier optimiser.
"""

from __future__ import annotations

import math
from typing import Any

from shlh.parallelism.collectives import FABRIC_PRESETS, LinkSpec, all_reduce_cost
from shlh.parallelism.layouts import (
    GPU_PRESETS,
    MODEL_PRESETS,
    GpuSpec,
    ModelSpec,
    ParallelLayout,
    evaluate_layout,
)


def solve_tp_breakeven_alpha_us(
    model: ModelSpec,
    gpu: GpuSpec,
    tp_from: int,
    tp_to: int,
    inter_link: LinkSpec,
    batch_size: int = 1,
    context_len: int = 4096,
    gpus_per_node: int = 8,
    tp_algorithm: str = "rabenseifner",
) -> dict[str, Any]:
    """Solve for the exact maximum inter-node latency alpha_max (us) where expanding
    TP from tp_from (intra-node) to tp_to (cross-node) breaks even on decode latency.

    If actual inter_link.alpha_us > alpha_max_us, adding GPUs across nodes WORSENS decode latency!
    """
    if tp_to <= tp_from:
        raise ValueError(f"tp_to ({tp_to}) must exceed tp_from ({tp_from})")

    intra = FABRIC_PRESETS["nvlink4_sxm"]
    ev_from = evaluate_layout(
        model, gpu, ParallelLayout(tp=tp_from, tp_algorithm=tp_algorithm),
        batch_per_replica=batch_size, seq_len=1, context_len=context_len,
        phase="decode", intra_link=intra, inter_link=inter_link, gpus_per_node=gpus_per_node,
    )
    ev_to = evaluate_layout(
        model, gpu, ParallelLayout(tp=tp_to, tp_algorithm=tp_algorithm),
        batch_per_replica=batch_size, seq_len=1, context_len=context_len,
        phase="decode", intra_link=intra, inter_link=inter_link, gpus_per_node=gpus_per_node,
    )

    saved_local_us = ev_from.local_exec_us - ev_to.local_exec_us
    # Evaluate ev_to with alpha_inter = 0 to isolate non-latency communication delta
    zero_alpha_inter = LinkSpec(
        name=inter_link.name + "_zero_alpha",
        label=inter_link.label,
        alpha_us=0.0,
        raw_unidir_gbps=inter_link.raw_unidir_gbps,
        eff_unidir_gbps=inter_link.eff_unidir_gbps,
        is_intra_node=False,
        wire_rate_gbit_s=inter_link.wire_rate_gbit_s,
    )
    ev_to_zero = evaluate_layout(
        model, gpu, ParallelLayout(tp=tp_to, tp_algorithm=tp_algorithm),
        batch_per_replica=batch_size, seq_len=1, context_len=context_len,
        phase="decode", intra_link=intra, inter_link=zero_alpha_inter, gpus_per_node=gpus_per_node,
    )

    non_alpha_comm_delta_us = ev_to_zero.tp_comm_us - ev_from.tp_comm_us
    net_latency_budget_us = saved_local_us - non_alpha_comm_delta_us

    # Count total inter-node alpha hops across 2*L all-reduces
    p_inter = math.ceil(tp_to / gpus_per_node) if tp_to > gpus_per_node else 1
    if p_inter > 1:
        inter_steps_per_ar = (
            2 * (p_inter - 1) if tp_algorithm == "ring" else 2 * math.ceil(math.log2(p_inter))
        )
        total_inter_alpha_hops = 2 * model.num_layers * inter_steps_per_ar
    else:
        total_inter_alpha_hops = 0

    alpha_max_us = (
        net_latency_budget_us / total_inter_alpha_hops
        if total_inter_alpha_hops > 0
        else float("inf")
    )

    return {
        "model": model.name,
        "tp_from": tp_from,
        "tp_to": tp_to,
        "inter_link": inter_link.name,
        "actual_alpha_us": inter_link.alpha_us,
        "breakeven_alpha_max_us": alpha_max_us,
        "saved_local_ms": saved_local_us / 1000.0,
        "added_comm_ms": (ev_to.tp_comm_us - ev_from.tp_comm_us) / 1000.0,
        "latency_from_ms": ev_from.step_latency_ms,
        "latency_to_ms": ev_to.step_latency_ms,
        "speedup_factor": ev_from.step_latency_ms / ev_to.step_latency_ms,
        "improves_latency": ev_to.step_latency_ms < ev_from.step_latency_ms,
        "total_inter_alpha_hops": total_inter_alpha_hops,
        "total_all_reduces_per_token": 2 * model.num_layers,
    }


def tp_scaling_curve(
    model: ModelSpec,
    gpu: GpuSpec,
    tp_degrees: list[int],
    intra_link: LinkSpec,
    inter_link: LinkSpec,
    batch_size: int = 1,
    context_len: int = 4096,
    gpus_per_node: int = 8,
    tp_algorithm: str = "rabenseifner",
    force_inter_node_tp: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate decode ITL and throughput across a sweep of TP degrees."""
    rows: list[dict[str, Any]] = []
    for tp in tp_degrees:
        ev = evaluate_layout(
            model=model,
            gpu=gpu,
            layout=ParallelLayout(tp=tp, tp_algorithm=tp_algorithm),
            batch_per_replica=batch_size,
            seq_len=1,
            context_len=context_len,
            phase="decode",
            intra_link=intra_link,
            inter_link=inter_link,
            gpus_per_node=gpus_per_node,
            force_inter_node_tp=force_inter_node_tp,
        )
        rows.append(
            {
                "tp": tp,
                "fits_memory": ev.fits_memory,
                "crosses_node": ev.tp_crosses_node,
                "weight_gb_per_gpu": round(ev.weight_gb_per_gpu, 3),
                "local_exec_ms": round(ev.local_exec_us / 1000.0, 4),
                "tp_comm_ms": round(ev.tp_comm_us / 1000.0, 4),
                "step_latency_ms": round(ev.step_latency_ms, 4),
                "tok_s": round(ev.per_request_tok_s, 2),
                "comm_share_pct": round(ev.comm_share_pct, 2),
                "warnings": ev.warnings,
            }
        )
    return rows


def cross_node_tp_latency_sweep(
    model: ModelSpec | None = None,
    gpu: GpuSpec | None = None,
    batch_size: int = 1,
    context_len: int = 4096,
) -> dict[str, Any]:
    """Resolve the Unit 48 thought experiment: 80-layer 70B decode across NVLink, PCIe5,
    IB NDR 400G, RoCEv2 400G, 100GbE TCP and 25GbE TCP.
    """
    m = model or MODEL_PRESETS["dense_70b_bf16"]
    g = gpu or GPU_PRESETS["h100_80gb_sxm"]
    nvlink = FABRIC_PRESETS["nvlink4_sxm"]

    # 1. Scaling from TP=2 to TP=16 (intra-node up to 8, cross-node at 16) per inter-node fabric
    inter_fabrics = ["ib_ndr_400", "roce_400g", "eth_100g_tcp", "eth_25g_tcp"]
    hierarchical_curves: dict[str, list[dict[str, Any]]] = {}
    breakevens: dict[str, dict[str, Any]] = {}
    for fname in inter_fabrics:
        flink = FABRIC_PRESETS[fname]
        hierarchical_curves[fname] = tp_scaling_curve(
            m, g, [2, 4, 8, 16], nvlink, flink,
            batch_size=batch_size, context_len=context_len, gpus_per_node=8,
            tp_algorithm="rabenseifner",
        )
        breakevens[fname] = solve_tp_breakeven_alpha_us(
            m, g, tp_from=8, tp_to=16, inter_link=flink,
            batch_size=batch_size, context_len=context_len, gpus_per_node=8,
            tp_algorithm="rabenseifner",
        )

    # 2. Direct single-GPU-per-node TP=4 and TP=8 over each fabric (illustrating raw 160 barriers)
    direct_tp4_by_fabric: list[dict[str, Any]] = []
    msg_bytes = batch_size * 1 * m.d_model * m.act_bytes_per_elem
    for fname in ["nvlink4_sxm", "pcie5_x16", "ib_ndr_400", "roce_400g", "eth_100g_tcp", "eth_25g_tcp"]:
        flink = FABRIC_PRESETS[fname]
        ar_ring = all_reduce_cost(4, msg_bytes, flink, algorithm="ring")
        ar_tree = all_reduce_cost(4, msg_bytes, flink, algorithm="rabenseifner")
        ev_tree = evaluate_layout(
            m, g, ParallelLayout(tp=4, tp_algorithm="rabenseifner"),
            batch_per_replica=batch_size, seq_len=1, context_len=context_len,
            phase="decode", intra_link=flink, inter_link=flink, gpus_per_node=4,
            force_inter_node_tp=not flink.is_intra_node,
        )
        ev_ring = evaluate_layout(
            m, g, ParallelLayout(tp=4, tp_algorithm="ring"),
            batch_per_replica=batch_size, seq_len=1, context_len=context_len,
            phase="decode", intra_link=flink, inter_link=flink, gpus_per_node=4,
            force_inter_node_tp=not flink.is_intra_node,
        )
        direct_tp4_by_fabric.append(
            {
                "fabric": fname,
                "label": flink.label,
                "alpha_us": flink.alpha_us,
                "eff_bw_gbps": flink.eff_unidir_gbps,
                "msg_bytes": int(msg_bytes),
                "single_ar_ring_us": round(ar_ring.total_us, 3),
                "single_ar_tree_us": round(ar_tree.total_us, 3),
                "ar_latency_share_pct": round(ar_tree.latency_term_us / ar_tree.total_us * 100.0, 2),
                "comm_160_ar_ring_ms": round(2 * m.num_layers * ar_ring.total_us / 1000.0, 3),
                "comm_160_ar_tree_ms": round(2 * m.num_layers * ar_tree.total_us / 1000.0, 3),
                "total_itl_tree_ms": round(ev_tree.step_latency_ms, 3),
                "total_itl_ring_ms": round(ev_ring.step_latency_ms, 3),
                "decode_tok_s_tree": round(ev_tree.per_request_tok_s, 2),
                "decode_tok_s_ring": round(ev_ring.per_request_tok_s, 2),
                "comm_overhead_tree_pct": round(ev_tree.comm_share_pct, 2),
            }
        )

    return {
        "model": m.name,
        "num_layers": m.num_layers,
        "all_reduces_per_token": 2 * m.num_layers,
        "decode_msg_bytes": int(msg_bytes),
        "hierarchical_curves": hierarchical_curves,
        "tp8_to_tp16_breakevens": breakevens,
        "direct_tp4_by_fabric": direct_tp4_by_fabric,
    }


def aldermoor_node_comparison() -> dict[str, Any]:
    """Reconcile Aldermoor Health Data GmbH's 8x H100 air-gapped node (Chapter 8 -> Unit 48).

    Model: gpt-oss-120b MXFP4 (69.6 GB planning envelope, 1.213 GB KV per 32,768-token record).
    Compares 8x1 (DP=8), 4x2 (DP=4, TP=2), 2x4 (DP=2, TP=4), 1x8 (DP=1, TP=8), and 2xPP=4.
    """
    model = MODEL_PRESETS["gpt_oss_120b_mxfp4"]
    gpu = GPU_PRESETS["h100_80gb_sxm"]
    nvlink = FABRIC_PRESETS["nvlink4_sxm"]
    context_len = 32768

    candidates = [
        ("8x single-GPU (DP=8, TP=1)", ParallelLayout(dp=8, tp=1)),
        ("4x TP=2 (DP=4, TP=2)", ParallelLayout(dp=4, tp=2)),
        ("2x TP=4 (DP=2, TP=4) [Ch8 Selected]", ParallelLayout(dp=2, tp=4)),
        ("1x TP=8 (DP=1, TP=8)", ParallelLayout(dp=1, tp=8)),
        ("2x PP=4 (DP=2, PP=4, M=16)", ParallelLayout(dp=2, pp=4, microbatches=16, pp_schedule="1f1b")),
    ]

    rows: list[dict[str, Any]] = []
    for label, layout in candidates:
        # Low-concurrency interactive latency (batch=1 per replica)
        ev_b1 = evaluate_layout(
            model, gpu, layout, batch_per_replica=1, seq_len=1,
            context_len=context_len, phase="decode", intra_link=nvlink, gpus_per_node=8,
        )
        # Batched decode at target 64 concurrent records across node (capped by replica memory)
        target_b_rep = max(1, min(ev_b1.max_concurrent_seqs_per_replica, 64 // layout.dp))
        ev_batched = evaluate_layout(
            model, gpu, layout, batch_per_replica=target_b_rep, seq_len=1,
            context_len=context_len, phase="decode", intra_link=nvlink, gpus_per_node=8,
        )
        # Prefill for one 32,768-token clinical record
        ev_prefill = evaluate_layout(
            model, gpu, layout, batch_per_replica=1, seq_len=context_len,
            context_len=context_len, phase="prefill", intra_link=nvlink, gpus_per_node=8,
        )
        rows.append(
            {
                "label": label,
                "dp": layout.dp,
                "tp": layout.tp,
                "pp": layout.pp,
                "fault_domains": layout.dp,
                "weight_gb_per_gpu": round(ev_b1.weight_gb_per_gpu, 3),
                "free_kv_gb_per_gpu": round(ev_b1.free_kv_gb_per_gpu, 3),
                "kv_gb_per_replica": round(ev_b1.free_kv_gb_per_gpu * layout.gpus_per_replica, 3),
                "kv_gb_per_record": round(ev_b1.kv_gb_per_seq_replica, 4),
                "max_records_per_replica": ev_b1.max_concurrent_seqs_per_replica,
                "max_records_node": ev_b1.max_concurrent_seqs_cluster,
                "b1_decode_itl_ms": round(ev_b1.step_latency_ms, 3),
                "b1_decode_tok_s": round(ev_b1.per_request_tok_s, 1),
                "b1_comm_ms": round(ev_b1.total_comm_us / 1000.0, 3),
                "batched_eval_concurrency_node": target_b_rep * layout.dp,
                "batched_node_decode_tok_s": round(ev_batched.cluster_throughput_tok_s, 1),
                "prefill_32k_ttft_ms": round(ev_prefill.step_latency_ms, 1),
            }
        )

    return {
        "case": "Aldermoor Health Data GmbH (8x H100 80 GB SXM5, air-gapped Leipzig)",
        "model": model.label,
        "context_tokens": context_len,
        "kv_gb_per_32k_record": round(model.kv_gb_per_seq(context_len), 4),
        "layouts": rows,
    }


def saffron_70b_layout_comparison() -> dict[str, Any]:
    """Saffron Ledger Services 4x H100 layout comparison for 70B-class models (FP8 vs MXFP4).

    Compares TP=1 (DP=4), TP=2 (DP=2), TP=4 (DP=1), and PP=2 (DP=2) at 8,192-token context
    and batch sizes B=1 (interactive latency) and B=16 node-wide (production throughput).
    """
    gpu = GPU_PRESETS["h100_80gb_sxm"]
    nvlink = FABRIC_PRESETS["nvlink4_sxm"]
    context_len = 8192

    results: dict[str, list[dict[str, Any]]] = {}
    for mkey in ["dense_70b_fp8", "dense_70b_mxfp4"]:
        model = MODEL_PRESETS[mkey]
        candidates = [
            ("DP=4, TP=1", ParallelLayout(dp=4, tp=1)),
            ("DP=2, TP=2", ParallelLayout(dp=2, tp=2)),
            ("DP=1, TP=4", ParallelLayout(dp=1, tp=4)),
            ("DP=2, PP=2 (M=8)", ParallelLayout(dp=2, pp=2, microbatches=8, pp_schedule="1f1b")),
        ]
        m_rows: list[dict[str, Any]] = []
        for label, layout in candidates:
            ev_b1 = evaluate_layout(
                model, gpu, layout, batch_per_replica=1, seq_len=1,
                context_len=context_len, phase="decode", intra_link=nvlink, gpus_per_node=4,
            )
            b_rep_16 = max(1, 16 // layout.dp)
            ev_b16 = evaluate_layout(
                model, gpu, layout, batch_per_replica=b_rep_16, seq_len=1,
                context_len=context_len, phase="decode", intra_link=nvlink, gpus_per_node=4,
            )
            # Compute-saturated high-concurrency regime (256 concurrent 2k-context requests node-wide)
            b_rep_256 = max(1, 256 // layout.dp)
            ev_b256_2k = evaluate_layout(
                model, gpu, layout, batch_per_replica=b_rep_256, seq_len=1,
                context_len=2048, phase="decode", intra_link=nvlink, gpus_per_node=4,
            )
            m_rows.append(
                {
                    "label": label,
                    "dp": layout.dp,
                    "tp": layout.tp,
                    "pp": layout.pp,
                    "fits_memory": ev_b1.fits_memory,
                    "weight_gb_per_gpu": round(ev_b1.weight_gb_per_gpu, 3),
                    "free_kv_gb_per_gpu": round(ev_b1.free_kv_gb_per_gpu, 3),
                    "max_8k_seqs_node": ev_b1.max_concurrent_seqs_cluster,
                    "b1_decode_itl_ms": round(ev_b1.step_latency_ms, 3) if ev_b1.fits_memory else None,
                    "b1_decode_tok_s": round(ev_b1.per_request_tok_s, 2) if ev_b1.fits_memory else None,
                    "b1_comm_share_pct": round(ev_b1.comm_share_pct, 2) if ev_b1.fits_memory else None,
                    "node_b16_itl_ms": round(ev_b16.step_latency_ms, 3) if ev_b1.fits_memory else None,
                    "node_b16_throughput_tok_s": round(ev_b16.cluster_throughput_tok_s, 1) if ev_b1.fits_memory else None,
                    "node_b256_2k_fits": ev_b256_2k.fits_memory and (b_rep_256 <= ev_b256_2k.max_concurrent_seqs_per_replica),
                    "node_b256_2k_throughput_tok_s": (
                        round(ev_b256_2k.cluster_throughput_tok_s, 1)
                        if (ev_b256_2k.fits_memory and b_rep_256 <= ev_b256_2k.max_concurrent_seqs_per_replica)
                        else None
                    ),
                }
            )
        results[mkey] = m_rows

    # Explicit DP vs TP throughput crossover sweep across node-wide concurrency (70B MXFP4, 512-tok triage context)
    m_mxfp4 = MODEL_PRESETS["dense_70b_mxfp4"]
    crossover_sweep: list[dict[str, Any]] = []
    for b_node in [4, 16, 32, 64, 128, 256, 384, 512]:
        entry: dict[str, Any] = {"b_node": b_node}
        for key, lay in [
            ("dp4_tp1", ParallelLayout(dp=4, tp=1)),
            ("dp2_tp2", ParallelLayout(dp=2, tp=2)),
            ("dp1_tp4", ParallelLayout(dp=1, tp=4)),
        ]:
            ev = evaluate_layout(
                m_mxfp4, gpu, lay, batch_per_replica=b_node // lay.dp, seq_len=1,
                context_len=512, phase="decode", intra_link=nvlink, gpus_per_node=4,
            )
            entry[key] = {
                "cluster_tok_s": round(ev.cluster_throughput_tok_s, 1),
                "itl_ms": round(ev.step_latency_ms, 3),
                "comm_share_pct": round(ev.comm_share_pct, 2),
                "fits": (b_node // lay.dp) <= ev.max_concurrent_seqs_per_replica,
            }
        crossover_sweep.append(entry)

    return {
        "case": "Saffron Ledger Services (4x H100 80 GB SXM5 pool, 70.55B dense compliance/review)",
        "context_tokens": context_len,
        "kv_gb_per_8k_seq": round(MODEL_PRESETS["dense_70b_fp8"].kv_gb_per_seq(context_len), 4),
        "models": results,
        "dp_vs_tp_crossover_mxfp4_512ctx": crossover_sweep,
    }
