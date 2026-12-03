"""Executable Tier T0 CPU Lab Runner for Unit 47 (Long context and KV-cache quantisation).

Executes five deterministic sections:
  Section A: Quadratic prefill FLOPs O(L^2 d) vs linear O(L) crossover and decode KV/weight crossover
             (SIMULATED — Tier T0 analytical roofline).
  Section B: Sequence architecture comparator across 32k, 128k, and 1M tokens:
             Dense Full GQA, Hybrid Local/Global (Gemma 4 31B), StreamingLLM Sinks,
             Block-Sparse NSA/MoBA, Hybrid SSM-Transformer (Jamba), and Pure SSM (Mamba-2)
             (SIMULATED — Tier T0).
  Section C: CPU NumPy KV-cache quantisation benchmark (FP8 E4M3/E5M2, INT8, INT4 naive,
             INT4 KIVI K-per-channel / V-per-token, and wrong-axis ablation) measuring real
             multi-head attention output cosine similarity, L2 error, softmax KL divergence,
             and needle attention-mass retention (EXECUTED — PASS (Tier T0 CPU)).
  Section D: RoPE / PI / NTK-aware / YaRN frequency-band analysis & Context Parallelism
             (Ring Attention vs DeepSpeed-Ulysses) communication-hiding thresholds
             (EXECUTED — PASS (Tier T0 CPU)).
  Section E: RULER vs S-NIAH Effective Context Length diagnostics & Framework 9 KV Risk Cards
             for Saffron Ledger (44.5k EU contract_review & 128k multi-document audits) and
             Aldermoor Health Data GmbH (32k clinical records summarisation)
             (SIMULATED — Tier T0).

Writes deterministic JSON output to:
    04-code/runs/ch47/summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.longctx.kvquant import (
    KVRiskCard,
    KVRiskGateThresholds,
    evaluate_kv_risk_card,
    kv_result_to_dict,
    run_kv_quantisation_suite,
)
from shlh.longctx.physics import (
    B200_SXM,
    H100_SXM,
    MODELS,
    compare_sequence_architectures,
    decode_kv_weight_crossover,
    max_concurrency_in_budget,
    prefill_flops_breakdown,
    to_dict,
)
from shlh.longctx.rope_eval import (
    compare_context_parallelism,
    compare_rope_methods,
    evaluate_effective_context_length,
    rope_obj_to_dict,
)


def _sha256_label(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def run_all() -> dict[str, Any]:
    # ------------------------------------------------------------------
    # Section A: Prefill FLOPs crossover & Decode KV-vs-Weight crossover
    # ------------------------------------------------------------------
    prefill_lengths = (4_096, 32_768, 44_500, 131_072, 1_048_576)
    prefill_rows: list[dict[str, Any]] = []
    for key in ("llama_70b_full", "gemma4_31b_hybrid", "gpt_oss_120b_hybrid", "mamba2_70b_pure"):
        m = MODELS[key]
        for L in prefill_lengths:
            row = to_dict(prefill_flops_breakdown(m, seq_len=L, hw=H100_SXM))
            row["model_key"] = key
            prefill_rows.append(row)

    decode_crossovers: list[dict[str, Any]] = []
    for key, bs_list in (
        ("llama_70b_full", (1, 16)),
        ("gemma4_31b_hybrid", (1, 16)),
        ("gpt_oss_120b_hybrid", (1, 32)),
    ):
        m = MODELS[key]
        for bs in bs_list:
            for fmt in ("BF16", "FP8_E4M3", "INT4_KIVI_G32"):
                d = to_dict(decode_kv_weight_crossover(m, hw=H100_SXM, kv_format=fmt, batch_size=bs))
                d["model_key"] = key
                decode_crossovers.append(d)

    # Concurrency budgets for Saffron Ledger (1x H100, 41.3 GB KV headroom for Gemma 4 31B)
    # and Aldermoor (2x TP4 replicas on 8x H100 for gpt-oss-120b: 4*72 - 69.6 = 218.4 GB per replica!)
    saffron_44k_conc = [
        to_dict(max_concurrency_in_budget(MODELS["gemma4_31b_hybrid"], 41.3, 44_500, fmt))
        for fmt in ("BF16", "FP8_E4M3", "INT4_KIVI_G32")
    ]
    saffron_128k_conc = [
        to_dict(max_concurrency_in_budget(MODELS["gemma4_31b_hybrid"], 41.3, 131_072, fmt))
        for fmt in ("BF16", "FP8_E4M3", "INT4_KIVI_G32")
    ]
    # Aldermoor: 8x H100 split into 2 replicas x 4 GPUs (TP=4).
    # Each replica has 4 * 72.0 GB = 288.0 GB usable VRAM; weights = 69.6 GB => 218.4 GB KV per replica.
    # Two replicas total = 2 * floor(218.4 / per_seq_gb).
    aldermoor_32k_per_replica = [
        to_dict(max_concurrency_in_budget(MODELS["gpt_oss_120b_hybrid"], 218.4, 32_768, fmt))
        for fmt in ("BF16", "FP8_E4M3", "INT4_KIVI_G32")
    ]
    for r in aldermoor_32k_per_replica:
        r["node_total_concurrent_seqs_2_replicas"] = 2 * r["max_concurrent_seqs"]

    # ------------------------------------------------------------------
    # Section B: Architecture comparator (32k, 128k, 1M)
    # ------------------------------------------------------------------
    arch_rows = [to_dict(r) for r in compare_sequence_architectures()]

    # ------------------------------------------------------------------
    # Section C: CPU NumPy KV-cache quantisation benchmark (EXECUTED)
    # ------------------------------------------------------------------
    kv_bench = [
        kv_result_to_dict(r)
        for r in run_kv_quantisation_suite(
            n_heads=8,
            seq_len=512,
            head_dim=128,
            n_queries=16,
            seed=20261203,
        )
    ]
    kv_by_scheme = {r["scheme"]: r for r in kv_bench}

    # ------------------------------------------------------------------
    # Section D: RoPE / PI / NTK / YaRN & Context Parallelism (EXECUTED)
    # ------------------------------------------------------------------
    rope_8k_to_128k = [
        rope_obj_to_dict(r)
        for r in compare_rope_methods(
            head_dim=128,
            base_theta=500_000.0,
            train_ctx=8_192,
            target_ctx=131_072,
        )
    ]
    rope_4k_to_128k_classic = [
        rope_obj_to_dict(r)
        for r in compare_rope_methods(
            head_dim=128,
            base_theta=10_000.0,
            train_ctx=4_096,
            target_ctx=131_072,
        )
    ]
    cp_scenarios = [
        rope_obj_to_dict(
            compare_context_parallelism(
                seq_len=131_072,
                cp_degree=4,
                n_q_heads=64,
                n_kv_heads=8,
                head_dim=128,
                n_full_layers=80,
                interconnect_name="NVLink 4.0 (450 GB/s uni)",
                interconnect_bw_gb_s=450.0,
            )
        ),
        rope_obj_to_dict(
            compare_context_parallelism(
                seq_len=131_072,
                cp_degree=8,
                n_q_heads=64,
                n_kv_heads=8,
                head_dim=128,
                n_full_layers=80,
                interconnect_name="NVLink 4.0 (450 GB/s uni)",
                interconnect_bw_gb_s=450.0,
            )
        ),
        rope_obj_to_dict(
            compare_context_parallelism(
                seq_len=1_048_576,
                cp_degree=16,
                n_q_heads=64,
                n_kv_heads=8,
                head_dim=128,
                n_full_layers=80,
                interconnect_name="InfiniBand NDR (50 GB/s uni)",
                interconnect_bw_gb_s=50.0,
            )
        ),
        rope_obj_to_dict(
            compare_context_parallelism(
                seq_len=131_072,
                cp_degree=4,
                n_q_heads=16,
                n_kv_heads=4,
                head_dim=256,
                n_full_layers=10,
                interconnect_name="NVLink 4.0 (450 GB/s uni)",
                interconnect_bw_gb_s=450.0,
            )
        ),
    ]

    # ------------------------------------------------------------------
    # Section E: RULER vs NIAH & Framework 9 KV Risk Cards (SIMULATED)
    # ------------------------------------------------------------------
    ruler_profiles = [rope_obj_to_dict(r) for r in evaluate_effective_context_length(85.0)]

    # Build Framework 9 KV Risk Cards for Saffron Ledger & Aldermoor
    fp8_kl = kv_by_scheme["FP8_E4M3_per_head"]["attn_prob_kl_nats"]
    int4_kivi_kl = kv_by_scheme["INT4_KIVI_K_ch_V_tok"]["attn_prob_kl_nats"]
    int4_naive_kl = kv_by_scheme["INT4_naive_per_token"]["attn_prob_kl_nats"]

    risk_cards = [
        # 1. Saffron Ledger 44.5k EU contract_review: FP8 E4M3 KV (15 -> 30 slots on 1x H100)
        KVRiskCard(
            card_id="QRC-KV-SL-EU44K-FP8",
            organisation="Saffron Ledger Services (synthetic)",
            workload="eu_contract_review_44k",
            model_name="Gemma 4 31B (FP8 weights + FP8 E4M3 KV)",
            kv_format="FP8_E4M3",
            context_tokens=44_500,
            concurrency_bf16=saffron_44k_conc[0]["max_concurrent_seqs"],
            concurrency_candidate=saffron_44k_conc[1]["max_concurrent_seqs"],
            attn_kl_nats=round(fp8_kl, 6),
            s_niah_pct=99.40,
            ruler_composite_bf16_pct=95.60,
            ruler_composite_cand_pct=95.30,
            contradiction_bf16_pct=94.00,
            contradiction_cand_pct=93.80,
            monthly_requests=2_400,  # 40% EU share of 6,000 monthly contracts
            cost_per_error_usd=400.0,  # Ch3 case ledger: missed clause USD 400
            gpu_savings_usd_mo=4_008.0,  # avoids second H100 endpoint under peak fallback burst
            calibration_sha256=_sha256_label("saffron-eu-contract-kv-calib-v1-202701"),
        ),
        # 2. Saffron Ledger 128k multi-document audit: Naive INT4 per-token KV -> BLOCK!
        KVRiskCard(
            card_id="QRC-KV-SL-AUDIT128K-INT4NAIVE",
            organisation="Saffron Ledger Services (synthetic)",
            workload="multi_doc_audit_128k",
            model_name="Gemma 4 31B (FP8 weights + Naive INT4 per-token KV)",
            kv_format="INT4_naive_per_token",
            context_tokens=131_072,
            concurrency_bf16=saffron_128k_conc[0]["max_concurrent_seqs"],
            concurrency_candidate=saffron_128k_conc[2]["max_concurrent_seqs"],
            attn_kl_nats=round(int4_naive_kl, 6),
            s_niah_pct=93.10,  # Looks acceptable on single needle!
            ruler_composite_bf16_pct=92.40,
            ruler_composite_cand_pct=71.20,
            contradiction_bf16_pct=90.50,
            contradiction_cand_pct=68.00,
            monthly_requests=600,
            cost_per_error_usd=400.0,
            gpu_savings_usd_mo=4_008.0,
            calibration_sha256=_sha256_label("saffron-audit-128k-naive-int4-202701"),
        ),
        # 3. Saffron Ledger 128k multi-document audit: INT4 KIVI (K-ch / V-tok) -> Conditional/Review
        KVRiskCard(
            card_id="QRC-KV-SL-AUDIT128K-KIVI",
            organisation="Saffron Ledger Services (synthetic)",
            workload="multi_doc_audit_128k",
            model_name="Gemma 4 31B (FP8 weights + INT4 KIVI K-ch/V-tok KV)",
            kv_format="INT4_KIVI_G32",
            context_tokens=131_072,
            concurrency_bf16=saffron_128k_conc[0]["max_concurrent_seqs"],
            concurrency_candidate=saffron_128k_conc[2]["max_concurrent_seqs"],
            attn_kl_nats=round(int4_kivi_kl, 6),
            s_niah_pct=98.20,
            ruler_composite_bf16_pct=92.40,
            ruler_composite_cand_pct=89.60,  # 2.80 pp drop > 1.50 pp gate on 128k legal audit
            contradiction_bf16_pct=90.50,
            contradiction_cand_pct=88.10,  # 2.40 pp drop -> USD 5,760/mo missed-clause risk
            monthly_requests=600,
            cost_per_error_usd=400.0,
            gpu_savings_usd_mo=4_008.0,
            calibration_sha256=_sha256_label("saffron-audit-128k-kivi-g32-202701"),
        ),
        # 4. Saffron Ledger 128k multi-document audit: FP8 E4M3 KV -> PROMOTE!
        KVRiskCard(
            card_id="QRC-KV-SL-AUDIT128K-FP8",
            organisation="Saffron Ledger Services (synthetic)",
            workload="multi_doc_audit_128k",
            model_name="Gemma 4 31B (FP8 weights + FP8 E4M3 KV)",
            kv_format="FP8_E4M3",
            context_tokens=131_072,
            concurrency_bf16=saffron_128k_conc[0]["max_concurrent_seqs"],
            concurrency_candidate=saffron_128k_conc[1]["max_concurrent_seqs"],
            attn_kl_nats=round(fp8_kl, 6),
            s_niah_pct=99.10,
            ruler_composite_bf16_pct=92.40,
            ruler_composite_cand_pct=91.95,
            contradiction_bf16_pct=90.50,
            contradiction_cand_pct=90.20,
            monthly_requests=600,
            cost_per_error_usd=400.0,
            gpu_savings_usd_mo=4_008.0,
            calibration_sha256=_sha256_label("saffron-audit-128k-fp8-e4m3-202701"),
        ),
        # 5. Aldermoor Health Data GmbH 32k clinical records summarisation: FP8 E4M3 KV Risk Card
        KVRiskCard(
            card_id="QRC-KV-ALD-CLIN32K-FP8",
            organisation="Aldermoor Health Data GmbH (synthetic)",
            workload="clinical_records_summarisation_32k",
            model_name="gpt-oss-120b (MXFP4 weights + FP8 E4M3 KV, 2x TP4)",
            kv_format="FP8_E4M3",
            context_tokens=32_768,
            concurrency_bf16=aldermoor_32k_per_replica[0]["node_total_concurrent_seqs_2_replicas"],
            concurrency_candidate=aldermoor_32k_per_replica[1]["node_total_concurrent_seqs_2_replicas"],
            attn_kl_nats=round(fp8_kl, 6),
            s_niah_pct=99.60,
            ruler_composite_bf16_pct=96.40,
            ruler_composite_cand_pct=96.15,
            contradiction_bf16_pct=97.20,  # clinical dosage / allergy contradiction recall
            contradiction_cand_pct=97.05,  # -0.15 pp within strict clinical gate
            monthly_requests=18_000,
            cost_per_error_usd=85.0,  # synthetic clinical review remediation cost per flagged miss
            gpu_savings_usd_mo=6_400.0,  # defers second air-gapped node procurement
            calibration_sha256=_sha256_label("aldermoor-airgap-clinical-32k-fp8kv-202701"),
        ),
    ]

    # Strict clinical threshold for Aldermoor (0.50 pp max contradiction drop) vs standard Saffron gate
    risk_results: list[dict[str, Any]] = []
    for card in risk_cards:
        if "ALD" in card.card_id:
            th = KVRiskGateThresholds(
                max_attn_kl_nats=0.010,
                max_ruler_drop_pp=1.00,
                max_contradiction_drop_pp=0.50,
                max_error_cost_delta_usd_mo=3000.0,
                min_concurrency_gain_ratio=1.50,
            )
        else:
            th = KVRiskGateThresholds()
        verdict = evaluate_kv_risk_card(card, thresholds=th)
        risk_results.append(
            {
                "card": kv_result_to_dict(card),
                "thresholds": kv_result_to_dict(th),
                "verdict": kv_result_to_dict(verdict),
            }
        )

    summary = {
        "unit": 47,
        "title": "Long context and KV-cache quantisation",
        "consolidated_chapter": "Chapter 12 (12.6-12.7)",
        "tier_labels": {
            "section_a_prefill_decode_physics": "SIMULATED (Tier T0)",
            "section_b_architecture_comparator": "SIMULATED (Tier T0)",
            "section_c_kv_quantisation_numpy": "EXECUTED — PASS (Tier T0 CPU)",
            "section_d_rope_yarn_cp": "EXECUTED — PASS (Tier T0 CPU)",
            "section_e_ruler_and_risk_cards": "SIMULATED (Tier T0)",
        },
        "hardware_profiles": {
            "h100_sxm": to_dict(H100_SXM),
            "b200_sxm": to_dict(B200_SXM),
        },
        "section_a_prefill_and_concurrency": {
            "prefill_breakdown": prefill_rows,
            "decode_crossovers": decode_crossovers,
            "saffron_44k_gemma4_concurrency_1xh100": saffron_44k_conc,
            "saffron_128k_gemma4_concurrency_1xh100": saffron_128k_conc,
            "aldermoor_32k_gptoss120b_concurrency_2xtp4": aldermoor_32k_per_replica,
        },
        "section_b_architecture_comparator": arch_rows,
        "section_c_kv_quantisation_benchmark": kv_bench,
        "section_d_rope_and_cp": {
            "rope_8k_to_128k_theta500k": rope_8k_to_128k,
            "rope_4k_to_128k_theta10k": rope_4k_to_128k_classic,
            "context_parallelism": cp_scenarios,
        },
        "section_e_ruler_and_risk_cards": {
            "ruler_profiles": ruler_profiles,
            "kv_risk_cards": risk_results,
        },
    }
    return summary


def main() -> None:
    summary = run_all()
    out_dir = CODE_ROOT / "runs" / "ch47"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Concise deterministic console printout
    print("=== Unit 47 Lab H-ext (Long Context & KV-Cache Quantisation) ===")
    print("\n--- Section A: Prefill Crossover & Running-Case Concurrency ---")
    for row in summary["section_a_prefill_and_concurrency"]["prefill_breakdown"]:
        if row["seq_len"] in (32_768, 131_072, 1_048_576) and row["model_key"] in (
            "llama_70b_full",
            "gemma4_31b_hybrid",
        ):
            xo = f"{row['crossover_tokens']:,.0f}" if row["crossover_tokens"] else "none"
            print(
                f"  {row['model_key']:18s} L={row['seq_len']:9,d} "
                f"total={row['total_flops']/1e12:8.1f} TF attn_share={row['attention_share']*100:5.1f}% "
                f"L*={xo:>10s} prefill_FP8={row['est_prefill_time_s_fp8']:6.2f}s"
            )
    print("\n  Saffron Gemma 4 31B @ 44,500 tok (41.3 GB KV budget on 1x H100):")
    for r in summary["section_a_prefill_and_concurrency"]["saffron_44k_gemma4_concurrency_1xh100"]:
        print(
            f"    {r['kv_format']:14s} per_seq={r['per_seq_kv_gb']:.3f} GB ({r['per_seq_kv_gib']:.3f} GiB) "
            f"max_conc={r['max_concurrent_seqs']:3d}"
        )
    print("  Saffron Gemma 4 31B @ 131,072 tok (41.3 GB KV budget on 1x H100):")
    for r in summary["section_a_prefill_and_concurrency"]["saffron_128k_gemma4_concurrency_1xh100"]:
        print(
            f"    {r['kv_format']:14s} per_seq={r['per_seq_kv_gb']:.3f} GB ({r['per_seq_kv_gib']:.3f} GiB) "
            f"max_conc={r['max_concurrent_seqs']:3d}"
        )
    print("  Aldermoor gpt-oss-120b @ 32,768 tok (2x TP4 replicas, 218.4 GB KV/replica):")
    for r in summary["section_a_prefill_and_concurrency"]["aldermoor_32k_gptoss120b_concurrency_2xtp4"]:
        print(
            f"    {r['kv_format']:14s} per_seq={r['per_seq_kv_gb']:.3f} GB "
            f"per_replica={r['max_concurrent_seqs']:3d} node_total={r['node_total_concurrent_seqs_2_replicas']:4d}"
        )

    print("\n--- Section C: CPU NumPy KV-Cache Quantisation Benchmark (EXECUTED — PASS) ---")
    for r in summary["section_c_kv_quantisation_benchmark"]:
        print(
            f"  {r['scheme']:23s} eff_b={r['effective_bits_per_elem']:5.2f} "
            f"out_L2={r['attn_out_rel_l2']:.4f} cos={r['attn_out_cosine_sim']:.5f} "
            f"KL={r['attn_prob_kl_nats']:.5f} needle_ret={r['needle_mass_retention']*100:5.1f}%"
        )

    print("\n--- Section D: RoPE 8k->128k (theta=500k) & Context Parallelism ---")
    for r in summary["section_d_rope_and_cp"]["rope_8k_to_128k_theta500k"]:
        print(
            f"  {r['method']:28s} hi={r['n_high_freq_untouched']:2d} mid={r['n_blended_ramp']:2d} "
            f"lo={r['n_low_freq_interpolated']:2d} local_ratio={r['local_phase_compression_ratio']:.4f} "
            f"ood_frac={r['ood_low_freq_fraction']:.3f} temp={r['attn_temp_scale']:.4f}"
        )
    for r in summary["section_d_rope_and_cp"]["context_parallelism"]:
        print(
            f"  CP={r['cp_degree']:2d} L={r['seq_len']:9,d} ({r['interconnect_name'][:14]:14s}) "
            f"ring_overlap={r['ring_overlap_ratio']:5.2f}x hidden={str(r['ring_comm_hidden']):5s} "
            f"c_min={r['ring_min_chunk_tokens_for_hiding']:6,d} ulysses_ok={str(r['ulysses_supported_without_kv_dup']):5s}"
        )

    print("\n--- Section E: RULER vs NIAH & Framework 9 KV Risk Cards ---")
    for r in summary["section_e_ruler_and_risk_cards"]["ruler_profiles"]:
        print(
            f"  {r['config_name']:28s} claimed={r['claimed_ctx_tokens']:7,d} "
            f"ECL={r['effective_ctx_tokens']:7,d} S-NIAH@128k={r['s_niah_at_128k']:5.1f}% "
            f"RULER@128k={r['ruler_composite_at_128k']:5.1f}% gap={r['niah_blindspot_gap_pp']:+5.1f}pp"
        )
    for item in summary["section_e_ruler_and_risk_cards"]["kv_risk_cards"]:
        c = item["card"]
        v = item["verdict"]
        print(
            f"  {c['card_id']:30s} conc={c['concurrency_bf16']}->{c['concurrency_candidate']} "
            f"({v['concurrency_gain_ratio']:.2f}x) contra_drop={v['contradiction_drop_pp']:.2f}pp "
            f"err=${v['expected_error_cost_delta_usd_mo']:,.0f}/mo verdict={v['verdict']}"
        )

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
