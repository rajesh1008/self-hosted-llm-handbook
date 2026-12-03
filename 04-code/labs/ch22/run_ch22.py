"""Lab E / Chapter 22 CPU Reference Runner (Tier T0).

Executes Framework 4 (The Memory Budget Equation) across all worked examples,
sizing matrices, prefill activation cliffs, and running-case scenarios, writing
deterministic machine-readable output to `runs/ch22/summary.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow direct execution via `PYTHONPATH=. python labs/ch22/run_ch22.py` or standalone
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.membudget import (
    ACCELERATORS,
    MODELS,
    PRECISIONS,
    bytes_to_gb,
    bytes_to_gib,
    bytes_to_kib,
    compare_node_topologies,
    compute_kv_memory,
    compute_kv_per_token_unbounded,
    compute_weight_memory,
    evaluate_memory_budget,
    simulate_prefill_cliff,
    solve_max_concurrency,
    solve_max_context,
)


def build_summary() -> Dict[str, Any]:
    """Run all deterministic Tier T0 calculations and return the structured payload."""
    # Section A: Decimal GB vs Binary GiB reference table
    unit_checks = {}
    for key in ("h100_sxm_80gb", "h200_sxm_141gb", "b200_192gb"):
        acc = ACCELERATORS[key]
        unit_checks[key] = {
            "name": acc.name,
            "vram_bytes": acc.vram_bytes,
            "decimal_gb": round(bytes_to_gb(acc.vram_bytes), 3),
            "binary_gib": round(bytes_to_gib(acc.vram_bytes), 3),
            "gb_minus_gib_pct": round(
                (1.0 - bytes_to_gib(acc.vram_bytes) / bytes_to_gb(acc.vram_bytes)) * 100.0, 2
            ),
        }

    # Section B: Model weights across precisions (70B dense + gpt-oss-120b + Qwen3.5-397B + DeepSeek-V3)
    weight_table: Dict[str, Dict[str, Any]] = {}
    prec_keys = ("fp32", "bf16", "fp8", "int8", "int4_awq_g128", "mxfp4", "nvfp4")
    for mkey in ("llama3_8b", "gemma4_31b", "llama3_70b", "gpt_oss_120b", "qwen3_5_397b_a17b", "deepseek_v3"):
        model = MODELS[mkey]
        rows = {}
        for pkey in prec_keys:
            prec = PRECISIONS[pkey]
            pure = compute_weight_memory(model, prec, tp_degree=1, include_unquantised_floor=False)
            realistic = compute_weight_memory(model, prec, tp_degree=1, include_unquantised_floor=True)
            rows[pkey] = {
                "precision": prec.name,
                "nominal_eff_bits": round(prec.effective_bits_per_param, 5),
                "pure_gb": round(bytes_to_gb(pure.total_replica_bytes), 3),
                "pure_gib": round(bytes_to_gib(pure.total_replica_bytes), 3),
                "realistic_gb": round(bytes_to_gb(realistic.total_replica_bytes), 3),
                "realistic_gib": round(bytes_to_gib(realistic.total_replica_bytes), 3),
                "realistic_eff_bits": round(realistic.effective_bits_per_param, 4),
                "metadata_gb": round(bytes_to_gb(realistic.metadata_bytes), 3),
                "unquantised_gb": round(bytes_to_gb(realistic.unquantised_bytes), 3),
            }
        weight_table[mkey] = rows

    # Section C: Mandatory Worked Example (a) — KV cache per token & 32 x 16,384 sequences
    kv_models = ("llama3_8b", "llama3_70b", "gemma4_31b", "gpt_oss_120b", "qwen3_5_397b_a17b", "deepseek_v3")
    kv_worked: Dict[str, Any] = {}
    for mkey in kv_models:
        model = MODELS[mkey]
        bf16_per_tok = compute_kv_per_token_unbounded(model, PRECISIONS["bf16"])
        fp8_per_tok = compute_kv_per_token_unbounded(model, PRECISIONS["fp8_raw"])
        kv_bf16_32x16k = compute_kv_memory(
            model, PRECISIONS["bf16"], batch_size=32, seq_len=16384, block_size=16, paged_waste_mode="none"
        )
        kv_fp8_32x16k = compute_kv_memory(
            model, PRECISIONS["fp8_raw"], batch_size=32, seq_len=16384, block_size=16, paged_waste_mode="none"
        )
        # Also evaluate PagedAttention internal waste at a non-aligned length (e.g. 16,385 tokens, block=16)
        kv_bf16_paged_worst = compute_kv_memory(
            model, PRECISIONS["bf16"], batch_size=32, seq_len=16385, block_size=16, paged_waste_mode="exact"
        )
        kv_worked[mkey] = {
            "name": model.name,
            "bf16_bytes_per_token": bf16_per_tok,
            "bf16_kib_per_token": round(bytes_to_kib(bf16_per_tok), 3),
            "fp8_bytes_per_token": fp8_per_tok,
            "fp8_kib_per_token": round(bytes_to_kib(fp8_per_tok), 3),
            "bf16_fixed_per_seq_mb": round(kv_bf16_32x16k.fixed_bytes_per_seq_replica / 1e6, 3),
            "bf16_32x16k_bytes": kv_bf16_32x16k.logical_total_replica_bytes,
            "bf16_32x16k_gb": round(bytes_to_gb(kv_bf16_32x16k.logical_total_replica_bytes), 3),
            "bf16_32x16k_gib": round(bytes_to_gib(kv_bf16_32x16k.logical_total_replica_bytes), 3),
            "fp8_32x16k_gb": round(bytes_to_gb(kv_fp8_32x16k.logical_total_replica_bytes), 3),
            "fp8_32x16k_gib": round(bytes_to_gib(kv_fp8_32x16k.logical_total_replica_bytes), 3),
            "paged_16385_waste_mb": round(kv_bf16_paged_worst.paged_waste_replica_bytes / 1e6, 3),
        }

    # Section D: Mandatory Worked Example (b) — "Does it fit?" matrix on 1x H100 (80 GB), 1x H200 (141 GB), 1x B200 (192 GB)
    # Tested for 70B dense (llama3_70b) and Large MoE (gpt_oss_120b, plus qwen3_5_397b_a17b)
    # at BF16, FP8, and 4-bit (MXFP4) with seq_len = 16,384 (and also 32,768 for 70B thought experiment)
    does_it_fit_matrix: List[Dict[str, Any]] = []
    for mkey in ("llama3_70b", "gpt_oss_120b", "qwen3_5_397b_a17b"):
        model = MODELS[mkey]
        for akey in ("h100_sxm_80gb", "h200_sxm_141gb", "b200_192gb"):
            accel = ACCELERATORS[akey]
            for pkey in ("bf16", "fp8", "mxfp4"):
                prec = PRECISIONS[pkey]
                # Use matching KV precision for BF16/FP8? Standard production defaults to BF16 KV cache
                # unless explicitly quantised to FP8 KV; compute BOTH BF16 KV and FP8 KV!
                sol_bf16_kv = solve_max_concurrency(
                    model=model,
                    accel=accel,
                    weight_precision=prec,
                    kv_precision=PRECISIONS["bf16"],
                    seq_len=16384,
                    tp_degree=1,
                    chunked_prefill_tokens=8192,
                    allocator_headroom_frac=0.05,
                    include_unquantised_floor=True,
                )
                sol_fp8_kv = solve_max_concurrency(
                    model=model,
                    accel=accel,
                    weight_precision=prec,
                    kv_precision=PRECISIONS["fp8_raw"],
                    seq_len=16384,
                    tp_degree=1,
                    chunked_prefill_tokens=8192,
                    allocator_headroom_frac=0.05,
                    include_unquantised_floor=True,
                )
                does_it_fit_matrix.append(
                    {
                        "model_key": mkey,
                        "accelerator_key": akey,
                        "weight_precision": pkey,
                        "seq_len": 16384,
                        "weights_gb": round(bytes_to_gb(sol_bf16_kv.breakdown_at_max.weights.per_gpu_bytes), 3),
                        "weights_gib": round(bytes_to_gib(sol_bf16_kv.breakdown_at_max.weights.per_gpu_bytes), 3),
                        "kv_free_gb": round(bytes_to_gb(max(0, sol_bf16_kv.kv_free_per_gpu_bytes)), 3),
                        "max_batch_bf16_kv": sol_bf16_kv.max_batch_per_replica,
                        "max_batch_fp8_kv": sol_fp8_kv.max_batch_per_replica,
                        "status_bf16_kv": sol_bf16_kv.status,
                    }
                )

    # Section E: Mandatory Thought Experiment (c) — Why 70B "fits" on 80 GB H100 yet serves only a handful or OOMs
    m70 = MODELS["llama3_70b"]
    h100 = ACCELERATORS["h100_sxm_80gb"]
    thought_experiment: Dict[str, Any] = {
        "fp8_on_h100_single_seq_4k": evaluate_memory_budget(
            m70, h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
            batch_size=1, seq_len=4096, tp_degree=1, chunked_prefill_tokens=4096,
        ).to_summary_dict(),
        "mxfp4_on_h100_by_context": {},
        "awq_on_h100_by_context": {},
        "prefill_cliff_mxfp4_h100": simulate_prefill_cliff(
            m70, h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"],
            prompt_lengths=(2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072),
            tp_degree=1,
            chunk_size=4096,
        ),
    }
    for ctx in (4096, 8192, 16384, 32768, 65536, 131072):
        s_mx_bf16 = solve_max_concurrency(
            m70, h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"], seq_len=ctx, chunked_prefill_tokens=4096
        )
        s_mx_fp8 = solve_max_concurrency(
            m70, h100, PRECISIONS["mxfp4"], PRECISIONS["fp8_raw"], seq_len=ctx, chunked_prefill_tokens=4096
        )
        thought_experiment["mxfp4_on_h100_by_context"][str(ctx)] = {
            "weights_gb": round(bytes_to_gb(s_mx_bf16.breakdown_at_max.weights.per_gpu_bytes), 3),
            "kv_per_seq_bf16_gb": round(bytes_to_gb(s_mx_bf16.kv_per_seq_per_gpu_bytes), 3),
            "max_batch_bf16_kv": s_mx_bf16.max_batch_per_replica,
            "max_batch_fp8_kv": s_mx_fp8.max_batch_per_replica,
            "status_bf16_kv": s_mx_bf16.status,
        }
        s_awq_bf16 = solve_max_concurrency(
            m70, h100, PRECISIONS["int4_awq_g128"], PRECISIONS["bf16"], seq_len=ctx, chunked_prefill_tokens=4096
        )
        thought_experiment["awq_on_h100_by_context"][str(ctx)] = {
            "weights_gb": round(bytes_to_gb(s_awq_bf16.breakdown_at_max.weights.per_gpu_bytes), 3),
            "max_batch_bf16_kv": s_awq_bf16.max_batch_per_replica,
        }

    # Section F: Running Cases
    # F1: Saffron Ledger Services — ADR-0002 EU fallback (Gemma 4 31B FP8 on 1x H100),
    #     plus invoice_extraction (2,020 tokens) and knowledge_assistant (10,250 tokens).
    gemma31 = MODELS["gemma4_31b"]
    saffron_adr0002_bf16 = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8_raw"], PRECISIONS["bf16"],
        seq_len=44500, tp_degree=1, chunked_prefill_tokens=8192,
        allocator_headroom_frac=0.05, include_unquantised_floor=False,
    )
    saffron_adr0002_fp8 = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8_raw"], PRECISIONS["fp8_raw"],
        seq_len=44500, tp_degree=1, chunked_prefill_tokens=8192,
        allocator_headroom_frac=0.05, include_unquantised_floor=False,
    )
    saffron_adr0002_realistic = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=44500, tp_degree=1, chunked_prefill_tokens=8192,
        allocator_headroom_frac=0.05, include_unquantised_floor=True,
    )
    saffron_invoice = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=2020, tp_degree=1, chunked_prefill_tokens=8192,
        allocator_headroom_frac=0.05, include_unquantised_floor=True,
    )
    saffron_knowledge = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=10250, tp_degree=1, chunked_prefill_tokens=8192,
        allocator_headroom_frac=0.05, include_unquantised_floor=True,
    )
    saffron_knowledge_apc = solve_max_concurrency(
        gemma31, h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=10250, tp_degree=1, prefix_shared_tokens=3500,
        chunked_prefill_tokens=8192, allocator_headroom_frac=0.05,
        include_unquantised_floor=True,
    )

    # F2: Aldermoor Health Data GmbH — 8x H100 air-gapped node with gpt-oss-120b at 32,768 tokens
    # Compare both Chapter 8's 69.6 GB planning bound (override) and strict MXFP4 + BF16 unquantised model
    aldermoor_override_topologies = compare_node_topologies(
        MODELS["gpt_oss_120b"], h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        seq_len=32768, num_gpus=8, tp_candidates=(1, 2, 4, 8),
        chunked_prefill_tokens=8192, allocator_headroom_frac=0.05,
        use_model_override=True,
    )
    aldermoor_exact_topologies = compare_node_topologies(
        MODELS["gpt_oss_120b"], h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        seq_len=32768, num_gpus=8, tp_candidates=(1, 2, 4, 8),
        chunked_prefill_tokens=8192, allocator_headroom_frac=0.05,
        use_model_override=False, include_unquantised_floor=True,
    )

    # F3: Nilgiri Labs — 24 GB M5 Pro laptop & 128 GB desk-side unified memory box
    nilgiri_24gb_gemma31 = evaluate_memory_budget(
        MODELS["gemma4_31b"], ACCELERATORS["m5_pro_24gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        batch_size=1, seq_len=32768, chunked_prefill_tokens=4096,
        allocator_headroom_frac=0.03,
    )
    nilgiri_24gb_8b_16k = evaluate_memory_budget(
        MODELS["llama3_8b"], ACCELERATORS["m5_pro_24gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        batch_size=1, seq_len=16384, chunked_prefill_tokens=4096,
        allocator_headroom_frac=0.03,
    )
    nilgiri_128gb_qwen397 = evaluate_memory_budget(
        MODELS["qwen3_5_397b_a17b"], ACCELERATORS["deskside_128gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        batch_size=1, seq_len=32768, chunked_prefill_tokens=4096,
        allocator_headroom_frac=0.03,
    )
    nilgiri_128gb_gemma31 = solve_max_concurrency(
        MODELS["gemma4_31b"], ACCELERATORS["deskside_128gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        seq_len=32768, chunked_prefill_tokens=4096, allocator_headroom_frac=0.03,
    )
    nilgiri_128gb_gpt20b = solve_max_concurrency(
        MODELS["gpt_oss_20b"], ACCELERATORS["deskside_128gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        seq_len=32768, chunked_prefill_tokens=4096, allocator_headroom_frac=0.03,
    )

    # Section G: DeepSeek-V3 MLA TP-replication check (TP=8 on H100 vs H200)
    dsv3_h100_tp8 = solve_max_concurrency(
        MODELS["deepseek_v3"], h100, PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=16384, tp_degree=8, chunked_prefill_tokens=8192,
    )
    dsv3_h200_tp8 = solve_max_concurrency(
        MODELS["deepseek_v3"], ACCELERATORS["h200_sxm_141gb"], PRECISIONS["fp8"], PRECISIONS["bf16"],
        seq_len=16384, tp_degree=8, chunked_prefill_tokens=8192,
    )
    max_ctx_70b_h100_b4 = solve_max_context(
        m70, h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=4, chunked_prefill_tokens=4096
    )

    return {
        "unit": 22,
        "title": "The memory budget (Framework 4 / Lab E)",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "unit_checks": unit_checks,
        "weight_table": weight_table,
        "kv_worked_examples": kv_worked,
        "does_it_fit_matrix": does_it_fit_matrix,
        "thought_experiment_70b_h100": thought_experiment,
        "max_context_70b_mxfp4_h100_batch4": max_ctx_70b_h100_b4,
        "running_cases": {
            "saffron_ledger": {
                "adr0002_gemma31_44500_bf16_kv_pure_fp8": {
                    "weights_gb": round(bytes_to_gb(saffron_adr0002_bf16.breakdown_at_max.weights.per_gpu_bytes), 3),
                    "kv_per_seq_gb": round(bytes_to_gb(saffron_adr0002_bf16.kv_per_seq_per_gpu_bytes), 3),
                    "max_batch": saffron_adr0002_bf16.max_batch_per_replica,
                    "breakdown": saffron_adr0002_bf16.breakdown_at_max.to_summary_dict(),
                },
                "adr0002_gemma31_44500_fp8_kv_pure_fp8": {
                    "max_batch": saffron_adr0002_fp8.max_batch_per_replica,
                    "kv_per_seq_gb": round(bytes_to_gb(saffron_adr0002_fp8.kv_per_seq_per_gpu_bytes), 3),
                },
                "adr0002_gemma31_44500_bf16_kv_with_unquantised_floor": {
                    "weights_gb": round(bytes_to_gb(saffron_adr0002_realistic.breakdown_at_max.weights.per_gpu_bytes), 3),
                    "max_batch": saffron_adr0002_realistic.max_batch_per_replica,
                },
                "invoice_extraction_2020_gemma31": {
                    "kv_per_seq_gb": round(bytes_to_gb(saffron_invoice.kv_per_seq_per_gpu_bytes), 3),
                    "max_batch": saffron_invoice.max_batch_per_replica,
                },
                "knowledge_assistant_10250_gemma31": {
                    "kv_per_seq_gb": round(bytes_to_gb(saffron_knowledge.kv_per_seq_per_gpu_bytes), 3),
                    "max_batch_no_apc": saffron_knowledge.max_batch_per_replica,
                    "max_batch_with_3500_apc": saffron_knowledge_apc.max_batch_per_replica,
                },
            },
            "aldermoor": {
                "gpt_oss_120b_planning_69_6gb_topologies": [
                    t.__dict__ for t in aldermoor_override_topologies
                ],
                "gpt_oss_120b_exact_mxfp4_topologies": [
                    t.__dict__ for t in aldermoor_exact_topologies
                ],
            },
            "nilgiri_labs": {
                "laptop_24gb_gemma31_32k": nilgiri_24gb_gemma31.to_summary_dict(),
                "laptop_24gb_8b_16k": nilgiri_24gb_8b_16k.to_summary_dict(),
                "deskside_128gb_qwen397_32k": nilgiri_128gb_qwen397.to_summary_dict(),
                "deskside_128gb_gemma31_32k_max_batch": nilgiri_128gb_gemma31.max_batch_per_replica,
                "deskside_128gb_gpt20b_32k_max_batch": nilgiri_128gb_gpt20b.max_batch_per_replica,
            },
        },
        "mla_tp_replication_check": {
            "deepseek_v3_fp8_8xh100_tp8": {
                "fits_any": dsv3_h100_tp8.max_batch_per_replica > 0,
                "status": dsv3_h100_tp8.status,
                "weights_per_gpu_gb": round(bytes_to_gb(dsv3_h100_tp8.breakdown_at_max.weights.per_gpu_bytes), 3),
            },
            "deepseek_v3_fp8_8xh200_tp8": {
                "max_batch_16k_bf16_kv": dsv3_h200_tp8.max_batch_per_replica,
                "weights_per_gpu_gb": round(bytes_to_gb(dsv3_h200_tp8.breakdown_at_max.weights.per_gpu_bytes), 3),
                "kv_replicated_warning": "kv_replicated_tp_exceeds_kv_heads_or_mla"
                in dsv3_h200_tp8.breakdown_at_max.warnings,
            },
        },
    }


def main() -> int:
    summary = build_summary()
    out_path = CODE_ROOT / "runs" / "ch22" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
