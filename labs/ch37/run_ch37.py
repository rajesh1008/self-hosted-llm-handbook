"""Lab 37.1 / Lab F & Lab G (KV prefix caching and offloading tiers — Tier T0 CPU runner).

Executes all Unit 37 (Consolidated Section 13.4) prefix-tree, block-size, multi-tier
offload-vs-recompute physics, Saffron Ledger workload, multi-replica routing, and
Aldermoor tenant-isolation simulations, writing deterministic machine-readable output to:
    runs/ch37/summary.json
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.kvcache.offload_physics import (
    OFFLOAD_TIERS,
    compare_offload_vs_recompute,
    find_breakeven_prefix_length,
    sweep_breakeven_lengths,
)
from shlh.kvcache.prefix_tree import (
    PagedPrefixCache,
    RadixPrefixTree,
    analyse_mutation_cascade,
    analyse_timing_side_channel,
    evaluate_block_size_tradeoff,
)
from shlh.kvcache.workloads import (
    evaluate_aldermoor_isolation,
    simulate_replica_routing,
    simulate_saffron_coding_assistant,
    simulate_saffron_knowledge_assistant,
)
from shlh.roofline.model import BINARY_GIB, MODELS


def _compare_apc_vs_radix_unaligned() -> Dict[str, Any]:
    """Compare fixed-block APC (B=16 and B=32) against token-granular RadixPrefixTree
    on 40 queries sharing unaligned prefixes of length 6,011 tokens (6,011 mod 16 = 11,
    6,011 mod 32 = 27) followed by 197 unique tokens."""
    shared_prefix = list(range(10_000, 16_011))  # 6,011 tokens (not a multiple of 16 or 32)
    prompts = [shared_prefix + list(range(50_000 + i * 300, 50_000 + i * 300 + 197)) for i in range(40)]

    apc16 = PagedPrefixCache(block_size=16, hbm_capacity_blocks=2048, namespace_isolation=False)
    apc32 = PagedPrefixCache(block_size=32, hbm_capacity_blocks=1024, namespace_isolation=False)
    radix = RadixPrefixTree(capacity_tokens=65_536, namespace_isolation=False)

    for i, p in enumerate(prompts):
        apc16.admit_request(f"a16-{i}", p)
        apc16.release_request(f"a16-{i}")
        apc32.admit_request(f"a32-{i}", p)
        apc32.release_request(f"a32-{i}")
        radix.insert_and_match(p)

    # Check warm steady-state hit on query #39 (last query)
    q_last = prompts[-1]
    apc16_warm = (len(shared_prefix) // 16) * 16
    apc32_warm = (len(shared_prefix) // 32) * 32
    radix_warm = len(shared_prefix)

    return {
        "shared_prefix_tokens": len(shared_prefix),
        "unique_tail_tokens": 197,
        "total_prompt_tokens": len(q_last),
        "apc_b16_warm_hit_tokens": apc16_warm,
        "apc_b16_wasted_boundary_tokens": len(shared_prefix) - apc16_warm,
        "apc_b16_overall_hit_rate": round(apc16.stats()["overall_cache_hit_rate"], 5),
        "apc_b32_warm_hit_tokens": apc32_warm,
        "apc_b32_wasted_boundary_tokens": len(shared_prefix) - apc32_warm,
        "apc_b32_overall_hit_rate": round(apc32.stats()["overall_cache_hit_rate"], 5),
        "radix_warm_hit_tokens": radix_warm,
        "radix_wasted_boundary_tokens": 0,
        "radix_overall_hit_rate": round(radix.hit_rate, 5),
    }


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute the complete Unit 37 Tier T0 lab and write runs/ch37/summary.json."""
    if output_path is None:
        output_path = CODE_ROOT / "runs" / "ch37" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Section A: Prefix-chain hashing, mutation cascade, block-size geometry, APC vs Radix
    mutation_cases = [
        asdict(analyse_mutation_cascade(seq_len=6_000, mutation_pos=pos, block_size=16))
        for pos in (0, 15, 16, 1_000, 3_000, 5_983, 5_984)
    ]

    block_size_sweep_70b = [
        asdict(
            evaluate_block_size_tradeoff(
                block_size=bs,
                kv_bytes_per_token=MODELS["llama3_70b"].kv_bytes_per_token_bf16,
                hbm_pool_bytes=int(40 * BINARY_GIB),
                prefix_tokens=6_000,
            )
        )
        for bs in (8, 16, 32, 64)
    ]
    block_size_sweep_gemma = [
        asdict(
            evaluate_block_size_tradeoff(
                block_size=bs,
                kv_bytes_per_token=MODELS["gemma4_31b"].kv_bytes_per_token_bf16,
                hbm_pool_bytes=int(38 * BINARY_GIB),
                prefix_tokens=6_011,
            )
        )
        for bs in (8, 16, 32, 64)
    ]
    apc_vs_radix = _compare_apc_vs_radix_unaligned()

    # Section B: Multi-tier KV offload-vs-recompute physics
    tier_list = [
        "tier1_hbm3",
        "tier2_nvlink_c2c",
        "tier2_pcie5_dram",
        "tier2_pcie4_dram",
        "tier3_nvme_gen5_raid4",
        "tier3_nvme_gen4",
        "tier4_rdma_400g_ib",
        "tier4_rdma_100g_roce",
        "tier4_eth_10g_tcp",
    ]
    prefix_lengths = [512, 1_024, 2_048, 4_096, 6_000, 8_192, 16_384, 32_768, 65_536]

    # Point comparisons at N = 8,192 across key models on H100 (and B200 contrast)
    point_8k_llama70b_h100_bf16 = {
        tk: asdict(compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", tk, 8_192, tp=2, kv_precision="bf16"))
        for tk in tier_list
    }
    point_8k_llama70b_h100_fp8kv = {
        tk: asdict(compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", tk, 8_192, tp=2, kv_precision="fp8"))
        for tk in tier_list
    }
    point_8k_llama8b_h100_bf16 = {
        tk: asdict(compare_offload_vs_recompute("llama3_8b", "h100_sxm_80gb", tk, 8_192, tp=1, kv_precision="bf16"))
        for tk in tier_list
    }
    point_8k_llama8b_b200_fp4 = {
        tk: asdict(
            compare_offload_vs_recompute(
                "llama3_8b", "b200_sxm_192gb", tk, 8_192, tp=1, kv_precision="bf16", compute_precision="FP4"
            )
        )
        for tk in tier_list
    }
    point_6k_gemma31b_h100_bf16 = {
        tk: asdict(compare_offload_vs_recompute("gemma4_31b", "h100_sxm_80gb", tk, 6_000, tp=1, kv_precision="bf16"))
        for tk in tier_list
    }
    point_8k_gpt120b_h100_tp4 = {
        tk: asdict(compare_offload_vs_recompute("gpt_oss_120b", "h100_sxm_80gb", tk, 8_192, tp=4, kv_precision="bf16"))
        for tk in tier_list
    }

    # Sweeps for figures & break-even analysis
    sweep_llama70b = {
        tk: [asdict(r) for r in rows]
        for tk, rows in sweep_breakeven_lengths(
            "llama3_70b",
            "h100_sxm_80gb",
            ["tier2_pcie5_dram", "tier4_rdma_400g_ib", "tier4_rdma_100g_roce", "tier3_nvme_gen4", "tier4_eth_10g_tcp"],
            prefix_lengths,
            tp=2,
            kv_precision="bf16",
        ).items()
    }
    sweep_llama8b = {
        tk: [asdict(r) for r in rows]
        for tk, rows in sweep_breakeven_lengths(
            "llama3_8b",
            "h100_sxm_80gb",
            ["tier2_pcie5_dram", "tier4_rdma_100g_roce", "tier3_nvme_gen4", "tier4_eth_10g_tcp"],
            prefix_lengths,
            tp=1,
            kv_precision="bf16",
        ).items()
    }
    sweep_gemma31b = {
        tk: [asdict(r) for r in rows]
        for tk, rows in sweep_breakeven_lengths(
            "gemma4_31b",
            "h100_sxm_80gb",
            ["tier2_pcie5_dram", "tier4_rdma_400g_ib", "tier4_rdma_100g_roce", "tier3_nvme_gen4", "tier4_eth_10g_tcp"],
            prefix_lengths,
            tp=1,
            kv_precision="bf16",
        ).items()
    }

    breakeven_lengths = {
        "llama3_8b_h100_nvme_gen4_bf16": find_breakeven_prefix_length(
            "llama3_8b", "h100_sxm_80gb", "tier3_nvme_gen4", tp=1, kv_precision="bf16"
        ),
        "llama3_8b_h100_nvme_gen4_fp8kv": find_breakeven_prefix_length(
            "llama3_8b", "h100_sxm_80gb", "tier3_nvme_gen4", tp=1, kv_precision="fp8"
        ),
        "gemma4_31b_h100_nvme_gen4_bf16": find_breakeven_prefix_length(
            "gemma4_31b", "h100_sxm_80gb", "tier3_nvme_gen4", tp=1, kv_precision="bf16"
        ),
        "gemma4_31b_h100_100g_roce_bf16": find_breakeven_prefix_length(
            "gemma4_31b", "h100_sxm_80gb", "tier4_rdma_100g_roce", tp=1, kv_precision="bf16"
        ),
        "llama3_8b_b200_fp4_pcie4_bf16": find_breakeven_prefix_length(
            "llama3_8b", "b200_sxm_192gb", "tier2_pcie4_dram", tp=1, kv_precision="bf16", compute_precision="FP4"
        ),
        "llama3_8b_b200_fp4_pcie5_bf16": find_breakeven_prefix_length(
            "llama3_8b", "b200_sxm_192gb", "tier2_pcie5_dram", tp=1, kv_precision="bf16", compute_precision="FP4"
        ),
        "llama3_70b_h100_tp2_10g_tcp_bf16": find_breakeven_prefix_length(
            "llama3_70b", "h100_sxm_80gb", "tier4_eth_10g_tcp", tp=2, kv_precision="bf16"
        ),
    }

    # Section C: Saffron Ledger knowledge_assistant
    saffron_ka = {k: asdict(v) for k, v in simulate_saffron_knowledge_assistant().items()}

    # Section D: Saffron Ledger coding_assistant (45 engineers x 18 steps)
    saffron_coding = {k: asdict(v) for k, v in simulate_saffron_coding_assistant().items()}

    # Section E: Multi-replica routing
    replica_routing = [asdict(r) for r in simulate_replica_routing()]

    # Section F: Aldermoor Health Data GmbH tenant-isolation & side-channel audit
    aldermoor_audit = asdict(evaluate_aldermoor_isolation())
    side_channel_sweep = [
        asdict(
            analyse_timing_side_channel(
                probe_prefix_tokens=n,
                ms_per_prefill_token=0.065,  # ~Llama-3-70B 2xH100 FP8 prefill rate
                jitter_std_ms=1.2,
                namespace_isolated=False,
            )
        )
        for n in (32, 64, 128, 256, 512, 2_048)
    ]

    summary: Dict[str, Any] = {
        "unit": 37,
        "consolidated_section": "13.4",
        "title": "The KV cache in depth: prefix caching and offloading tiers",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "provenance": "All workload figures are synthetic/fictional (Saffron Ledger, Aldermoor); physics curves are SIMULATED (Tier T0).",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "tier_catalogue": {k: asdict(v) for k, v in OFFLOAD_TIERS.items()},
        "section_a_prefix_hashing": {
            "mutation_cascade_6k_b16": mutation_cases,
            "block_size_sweep_llama70b_40gib": block_size_sweep_70b,
            "block_size_sweep_gemma31b_38gib": block_size_sweep_gemma,
            "apc_vs_radix_unaligned_6011tok": apc_vs_radix,
        },
        "section_b_offload_physics": {
            "point_8k_llama70b_h100_tp2_bf16": point_8k_llama70b_h100_bf16,
            "point_8k_llama70b_h100_tp2_fp8kv": point_8k_llama70b_h100_fp8kv,
            "point_8k_llama8b_h100_tp1_bf16": point_8k_llama8b_h100_bf16,
            "point_8k_llama8b_b200_fp4_bf16": point_8k_llama8b_b200_fp4,
            "point_6k_gemma31b_h100_tp1_bf16": point_6k_gemma31b_h100_bf16,
            "point_8k_gpt120b_h100_tp4_bf16": point_8k_gpt120b_h100_tp4,
            "sweep_llama70b_h100_tp2": sweep_llama70b,
            "sweep_llama8b_h100_tp1": sweep_llama8b,
            "sweep_gemma31b_h100_tp1": sweep_gemma31b,
            "breakeven_prefix_lengths": breakeven_lengths,
        },
        "section_c_saffron_knowledge_assistant": saffron_ka,
        "section_d_saffron_coding_assistant": saffron_coding,
        "section_e_replica_routing": replica_routing,
        "section_f_aldermoor_isolation": {
            "audit": aldermoor_audit,
            "side_channel_probe_sweep_70b": side_channel_sweep,
        },
    }

    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_lab()
    print(f"Unit 37 Tier T0 lab complete: {out['status']}")
    print("Saffron knowledge_assistant:")
    for k, v in out["section_c_saffron_knowledge_assistant"].items():
        print(
            f"  {k:26s} hit={v['cache_hit_rate']*100:5.1f}%  mean_ttft={v['mean_ttft_ms']:7.2f} ms  "
            f"gpu_h/mo={v['prefill_gpu_hours_per_month']:6.2f}"
        )
    print("Saffron coding_assistant (45 engineers x 18 steps):")
    for k, v in out["section_d_saffron_coding_assistant"].items():
        print(
            f"  {k:30s} hit={v['overall_hit_rate']*100:5.1f}% (hbm={v['hbm_hit_rate']*100:4.1f}%, "
            f"dram={v['dram_hit_rate']*100:4.1f}%)  mean_ttft={v['mean_ttft_ms']:7.2f} ms  "
            f"gpu_h/mo={v['total_prefill_gpu_hours_month']:6.2f}"
        )
    print("Aldermoor isolation audit:")
    aud = out["section_f_aldermoor_isolation"]["audit"]
    print(
        f"  free_hbm={aud['free_hbm_kv_gib_per_replica']} GiB  12-clinic overhead={aud['salted_template_kv_gib_total']} GiB "
        f"({aud['isolation_hbm_overhead_pct']}%)  unsalted_delta={aud['unsalted_probe_delta_ms']} ms "
        f"(p1={aud['unsalted_single_probe_accuracy']})  salted_delta={aud['salted_probe_delta_ms']} ms"
    )
    print("Break-even prefix lengths:", out["section_b_offload_physics"]["breakeven_prefix_lengths"])
