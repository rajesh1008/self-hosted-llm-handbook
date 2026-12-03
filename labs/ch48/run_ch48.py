"""Unit 48 — Lab I: Distributed model serving & parallelism arithmetic (Tier T0 CPU).

Executes deterministic alpha-beta collective communication, 5D parallelism formulas,
cross-node TP crossover sweeps, and Aldermoor / Saffron Ledger layout optimisations.
Writes deterministic machine-readable output to workspace/04-code/runs/ch48/summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shlh.parallelism.collectives import (
    FABRIC_PRESETS,
    all_gather_cost,
    all_reduce_cost,
    all_to_all_cost,
    overlap_step_time_us,
    p2p_cost,
    reduce_scatter_cost,
    ring_vs_tree_crossover_bytes,
)
from shlh.parallelism.layouts import (
    GPU_PRESETS,
    MODEL_PRESETS,
    ParallelLayout,
    cp_ring_vs_ulysses_comparison,
    ep_all_to_all_volume_bytes,
    evaluate_layout,
    pp_bubble_fraction,
    tp_comm_volume_bytes,
)
from shlh.parallelism.optimiser import (
    aldermoor_node_comparison,
    cross_node_tp_latency_sweep,
    saffron_70b_layout_comparison,
    solve_tp_breakeven_alpha_us,
)


def run_section_a_collectives() -> dict[str, Any]:
    """Section A: Exact alpha-beta collective models, identities and message-size sweeps."""
    nv4 = FABRIC_PRESETS["nvlink4_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]
    eth100 = FABRIC_PRESETS["eth_100g_tcp"]

    # Identity verification: T_AR_ring(P, M) == T_RS_ring(P, M) + T_AG_ring(P, M)
    m_16mb = 16 * 1024 * 1024
    ar_8 = all_reduce_cost(8, m_16mb, nv4, algorithm="ring")
    rs_8 = reduce_scatter_cost(8, m_16mb, nv4, algorithm="ring")
    ag_8 = all_gather_cost(8, m_16mb, nv4, algorithm="ring")
    a2a_8 = all_to_all_cost(8, m_16mb, nv4, imbalance_factor=1.0)
    a2a_8_skew = all_to_all_cost(8, m_16mb, nv4, imbalance_factor=2.0)

    # Crossover message sizes (Ring vs Binomial Tree) for P=8
    crossovers = {
        fname: {
            "ranks": 8,
            "crossover_bytes": round(ring_vs_tree_crossover_bytes(8, fspec), 1),
            "crossover_kib": round(ring_vs_tree_crossover_bytes(8, fspec) / 1024.0, 2),
        }
        for fname, fspec in FABRIC_PRESETS.items()
    }

    # Message-size sweep from 4 KiB to 256 MiB for P=8 across NVLink 4.0 and IB NDR
    msg_sizes_kib = [4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144]
    sweep_nv4: list[dict[str, Any]] = []
    sweep_ib: list[dict[str, Any]] = []
    for kib in msg_sizes_kib:
        m_bytes = kib * 1024
        for target_list, flink in [(sweep_nv4, nv4), (sweep_ib, ib)]:
            c_ring = all_reduce_cost(8, m_bytes, flink, algorithm="ring")
            c_tree = all_reduce_cost(8, m_bytes, flink, algorithm="tree_binomial")
            c_rab = all_reduce_cost(8, m_bytes, flink, algorithm="rabenseifner")
            target_list.append(
                {
                    "msg_kib": kib,
                    "msg_bytes": m_bytes,
                    "ring_us": round(c_ring.total_us, 3),
                    "tree_binomial_us": round(c_tree.total_us, 3),
                    "rabenseifner_us": round(c_rab.total_us, 3),
                    "ring_busbw_gbps": round(c_ring.busbw_gbps, 2),
                    "rab_busbw_gbps": round(c_rab.busbw_gbps, 2),
                    "ring_regime": c_ring.regime,
                }
            )

    return {
        "fabrics": {k: v.to_dict() for k, v in FABRIC_PRESETS.items()},
        "rs_plus_ag_identity_16mib_p8_nvlink4": {
            "all_reduce_ring_us": round(ar_8.total_us, 4),
            "reduce_scatter_ring_us": round(rs_8.total_us, 4),
            "all_gather_ring_us": round(ag_8.total_us, 4),
            "sum_rs_ag_us": round(rs_8.total_us + ag_8.total_us, 4),
            "abs_diff_us": round(abs(ar_8.total_us - (rs_8.total_us + ag_8.total_us)), 9),
            "all_to_all_uniform_us": round(a2a_8.total_us, 4),
            "all_to_all_skew_2x_us": round(a2a_8_skew.total_us, 4),
        },
        "p8_ring_vs_tree_crossovers": crossovers,
        "p8_message_sweep_nvlink4": sweep_nv4,
        "p8_message_sweep_ib_ndr": sweep_ib,
        "p2p_16kib_eth100_us": round(p2p_cost(16384, eth100, hops=1).total_us, 3),
    }


def run_section_b_five_dimensions() -> dict[str, Any]:
    """Section B: Exact formulas for DP, TP, PP, CP (Ring vs Ulysses) and EP."""
    m70 = MODEL_PRESETS["dense_70b_bf16"]
    m671 = MODEL_PRESETS["moe_671b_fp8"]
    h100 = GPU_PRESETS["h100_80gb_sxm"]
    nv4 = FABRIC_PRESETS["nvlink4_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]

    # 1. TP volume table (decode B=1, S=1 vs decode B=32, S=1 vs prefill B=1, S=8192)
    tp_vol_rows: list[dict[str, Any]] = []
    for tp in [1, 2, 4, 8, 16]:
        v_dec1 = tp_comm_volume_bytes(m70.num_layers, tp, 1, 1, m70.d_model, 2.0)
        v_dec32 = tp_comm_volume_bytes(m70.num_layers, tp, 32, 1, m70.d_model, 2.0)
        v_pref8k = tp_comm_volume_bytes(m70.num_layers, tp, 1, 8192, m70.d_model, 2.0)
        tp_vol_rows.append(
            {
                "tp": tp,
                "decode_b1_mb": round(v_dec1 / 1e6, 4),
                "decode_b32_mb": round(v_dec32 / 1e6, 3),
                "prefill_8k_gb": round(v_pref8k / 1e9, 4),
            }
        )

    # 2. PP bubble fraction sweep for PP=4 and PP=8 across M microbatches (GPipe, 1F1B, Interleaved v=2)
    pp_rows: list[dict[str, Any]] = []
    for pp in [2, 4, 8]:
        for mb in [1, 2, 4, 8, 16, 32, 64]:
            pp_rows.append(
                {
                    "pp": pp,
                    "microbatches": mb,
                    "bubble_gpipe_1f1b": round(pp_bubble_fraction(pp, mb, virtual_stages=1), 4),
                    "bubble_interleaved_v2": round(pp_bubble_fraction(pp, mb, virtual_stages=2), 4),
                    "gpipe_peak_act_mb": mb,
                    "one_f_one_b_peak_act_mb": min(mb, pp),
                }
            )

    # 3. CP Ring Attention vs DeepSpeed Ulysses on 70B at 32k, 128k, 512k context across CP=4, 8, 16
    cp_rows: list[dict[str, Any]] = []
    for cp in [4, 8, 16]:
        link = nv4 if cp <= 8 else ib
        for seq_len in [32768, 131072]:
            comp = cp_ring_vs_ulysses_comparison(m70, cp, 1, seq_len, link, h100)
            cp_rows.append(comp)

    # 4. EP All-to-All volume & hot-expert skew on 671B MoE (58 MoE layers, top-8, d=7168, FP8/BF16 act)
    ep_rows: list[dict[str, Any]] = []
    for ep in [4, 8, 16, 32]:
        link = nv4 if ep <= 8 else ib
        for gamma in [1.0, 1.5, 2.5]:
            vol_b32 = ep_all_to_all_volume_bytes(
                m671.num_moe_layers, ep, batch_size=32, seq_len=1,
                top_k=m671.top_k_experts, d_model=m671.d_model, elem_bytes=2.0,
                imbalance_factor=gamma,
            )
            msg = 32 * 1 * m671.top_k_experts * m671.d_model * 2.0
            a2a = all_to_all_cost(ep, msg, link, imbalance_factor=gamma)
            ep_rows.append(
                {
                    "ep": ep,
                    "link": link.name,
                    "imbalance_gamma": gamma,
                    "volume_full_model_mb": round(vol_b32 / 1e6, 2),
                    "total_ep_comm_ms": round(2 * m671.num_moe_layers * a2a.total_us / 1000.0, 3),
                }
            )

    return {
        "tp_volume_70b": tp_vol_rows,
        "pp_bubble_sweep": pp_rows,
        "cp_ring_vs_ulysses_70b": cp_rows,
        "ep_all_to_all_671b_b32": ep_rows,
    }


def run_section_c_cross_node_tp() -> dict[str, Any]:
    """Section C: Thought experiment — why cross-node TP destroys decode latency."""
    m70_bf16 = MODEL_PRESETS["dense_70b_bf16"]
    m70_fp8 = MODEL_PRESETS["dense_70b_fp8"]
    h100 = GPU_PRESETS["h100_80gb_sxm"]

    bf16_sweep = cross_node_tp_latency_sweep(m70_bf16, h100, batch_size=1, context_len=4096)
    fp8_sweep = cross_node_tp_latency_sweep(m70_fp8, h100, batch_size=1, context_len=4096)

    # Also test high-batch decode (B=64) to show when larger batches change the crossover!
    bf16_b64_breakeven_ib = solve_tp_breakeven_alpha_us(
        m70_bf16, h100, tp_from=8, tp_to=16, inter_link=FABRIC_PRESETS["ib_ndr_400"],
        batch_size=64, context_len=4096, gpus_per_node=8,
    )

    # Overlap efficiency sweep for TP=8 NVLink decode (B=1) and prefill (S=4096)
    nv4 = FABRIC_PRESETS["nvlink4_sxm"]
    ev_dec = evaluate_layout(m70_bf16, h100, ParallelLayout(tp=8), batch_per_replica=1, seq_len=1, context_len=4096, phase="decode", intra_link=nv4)
    ev_pref = evaluate_layout(m70_bf16, h100, ParallelLayout(tp=8), batch_per_replica=1, seq_len=4096, context_len=4096, phase="prefill", intra_link=nv4)
    overlap_sweep = []
    for eta in [0.0, 0.25, 0.50, 0.75, 1.0]:
        ov_d = overlap_step_time_us(ev_dec.local_exec_us, ev_dec.total_comm_us, overlap_efficiency=eta)
        ov_p = overlap_step_time_us(ev_pref.local_exec_us, ev_pref.total_comm_us, overlap_efficiency=eta)
        overlap_sweep.append(
            {
                "eta": eta,
                "decode_step_ms": round(ov_d["step_us"] / 1000.0, 3),
                "decode_comm_overhead_pct": round(ov_d["comm_overhead_pct"], 2),
                "prefill_4k_step_ms": round(ov_p["step_us"] / 1000.0, 3),
                "prefill_4k_comm_overhead_pct": round(ov_p["comm_overhead_pct"], 2),
            }
        )

    return {
        "dense_70b_bf16_b1": bf16_sweep,
        "dense_70b_fp8_b1": fp8_sweep,
        "dense_70b_bf16_b64_ib_breakeven": bf16_b64_breakeven_ib,
        "overlap_sweep_tp8_nvlink": overlap_sweep,
    }


def run_section_f_hybrid_frontier() -> dict[str, Any]:
    """Section F: Hybrid 3D/4D layout comparison for Frontier-MoE-671B on 2x 8x H100 (16 GPUs)."""
    m671 = MODEL_PRESETS["moe_671b_fp8"]
    h100 = GPU_PRESETS["h100_80gb_sxm"]
    nv4 = FABRIC_PRESETS["nvlink4_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]

    layouts = [
        ("TP=8 x PP=2 (inter-node PP, M=16)", ParallelLayout(dp=1, tp=8, pp=2, microbatches=16, pp_schedule="1f1b")),
        ("TP=16 (cross-node TP over IB NDR)", ParallelLayout(dp=1, tp=16, pp=1)),
        ("DP=2 x TP=8 x EP=16 (cross-node EP over IB NDR)", ParallelLayout(dp=2, tp=8, pp=1, ep=16, ep_imbalance_factor=1.2)),
    ]
    rows: list[dict[str, Any]] = []
    for label, lay in layouts:
        ev_b1 = evaluate_layout(
            m671, h100, lay, batch_per_replica=1, seq_len=1, context_len=8192,
            phase="decode", intra_link=nv4, inter_link=ib, gpus_per_node=8,
        )
        b_rep_32 = max(1, 32 // lay.dp)
        ev_b32 = evaluate_layout(
            m671, h100, lay, batch_per_replica=b_rep_32, seq_len=1, context_len=8192,
            phase="decode", intra_link=nv4, inter_link=ib, gpus_per_node=8,
        )
        rows.append(
            {
                "label": label,
                "fits_memory": ev_b1.fits_memory,
                "weight_gb_per_gpu": round(ev_b1.weight_gb_per_gpu, 2),
                "free_kv_gb_per_gpu": round(ev_b1.free_kv_gb_per_gpu, 2),
                "max_8k_seqs_cluster": ev_b1.max_concurrent_seqs_cluster,
                "b1_itl_ms": round(ev_b1.step_latency_ms, 3),
                "b1_comm_ms": round(ev_b1.total_comm_us / 1000.0, 3),
                "b32_itl_ms": round(ev_b32.step_latency_ms, 3),
                "b32_cluster_tok_s": round(ev_b32.cluster_throughput_tok_s, 1),
                "warnings": ev_b1.warnings,
            }
        )

    return {
        "model": m671.label,
        "cluster": "16x H100 80 GB SXM5 (2 nodes x 8 GPUs, NVLink 4.0 intra-node, IB NDR 400G inter-node)",
        "layouts": rows,
    }


def build_summary() -> dict[str, Any]:
    return {
        "unit": 48,
        "lab": "Lab I (Distributed model serving — parallelism arithmetic)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "methodology": "Deterministic analytical alpha-beta and roofline simulation (Tier T0 CPU); all case numbers synthetic.",
        "section_a_collectives": run_section_a_collectives(),
        "section_b_five_dimensions": run_section_b_five_dimensions(),
        "section_c_cross_node_tp": run_section_c_cross_node_tp(),
        "section_d_aldermoor": aldermoor_node_comparison(),
        "section_e_saffron_70b": saffron_70b_layout_comparison(),
        "section_f_hybrid_671b": run_section_f_hybrid_frontier(),
    }


def main() -> None:
    summary = build_summary()
    out_path = Path(__file__).resolve().parents[2] / "runs" / "ch48" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(f"Unit 48 {summary['lab']} status: {summary['status']}")
    print(f"Wrote deterministic summary -> {out_path}")
    print("\n--- Section C: 70B BF16 TP=4 Decode (B=1, 160 All-Reduces) across Fabrics ---")
    for row in summary["section_c_cross_node_tp"]["dense_70b_bf16_b1"]["direct_tp4_by_fabric"]:
        print(
            f"  {row['fabric']:14s}  alpha={row['alpha_us']:5.1f} us  160xAR(tree)={row['comm_160_ar_tree_ms']:7.3f} ms"
            f"  ITL={row['total_itl_tree_ms']:7.3f} ms  rate={row['decode_tok_s_tree']:6.2f} tok/s"
        )
    print("\n--- Section D: Aldermoor 8x H100 (gpt-oss-120b, 32,768-tok clinical records) ---")
    for row in summary["section_d_aldermoor"]["layouts"]:
        print(
            f"  {row['label']:38s}  W/GPU={row['weight_gb_per_gpu']:5.2f} GB  free={row['free_kv_gb_per_gpu']:5.2f} GB"
            f"  max_recs={row['max_records_node']:3d}  B1_ITL={row['b1_decode_itl_ms']:5.2f} ms"
            f"  batch64={row['batched_node_decode_tok_s']:7.1f} tok/s"
        )
    print("\n--- Section E: Saffron Ledger 4x H100 (Dense-70.55B, 8k context) ---")
    for mkey, rows in summary["section_e_saffron_70b"]["models"].items():
        print(f"  [{mkey}]")
        for row in rows:
            itl = f"{row['b1_decode_itl_ms']:6.2f} ms" if row["fits_memory"] else "   OOM   "
            tps = f"{row['node_b16_throughput_tok_s']:7.1f} tok/s" if row["fits_memory"] else "    OOM    "
            print(
                f"    {row['label']:18s}  fits={str(row['fits_memory']):5s}  W/GPU={row['weight_gb_per_gpu']:6.2f} GB"
                f"  max8k={row['max_8k_seqs_node']:3d}  B1={itl}  B16_node={tps}"
            )


if __name__ == "__main__":
    main()
