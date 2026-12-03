#!/usr/bin/env python3
"""Lab R (Unit 108 / Consolidated Chapter 25.5): Specialised Fleet & AI Factory Capstone Lab.

Tier T0 CPU reference runner (deterministic, stdlib-only, no GPU or network required).
Executes Reference Architectures 17-19 uniting Frameworks 6-10 across Saffron Ledger
Services (all 7 workloads, 2,104,120 primary calls/month), Nilgiri Labs, and
Aldermoor Health Data GmbH, writing deterministic machine-readable output to
workspace/04-code/runs/ch108/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.cap5_fleet import (
    TIER3_MODELS,
    analyse_nixl_transfer,
    analyse_wide_ep,
    evaluate_all_case_scenarios,
)


def build_summary() -> dict[str, Any]:
    """Run all deterministic Tier T0 calculations for Unit 108."""
    scenarios = evaluate_all_case_scenarios()

    # NIXL KV-cache payload & transfer comparison: MLA vs GQA at 16,000 and 38,000 prompt tokens
    nixl_comparisons = {
        "moe_128b_mla_16k_400gbps": asdict(
            analyse_nixl_transfer(TIER3_MODELS["MoE-128B-A14B-MLA-FP8"], 16_000, link_gbps=400.0)
        ),
        "moe_128b_mla_38k_400gbps": asdict(
            analyse_nixl_transfer(TIER3_MODELS["MoE-128B-A14B-MLA-FP8"], 38_000, link_gbps=400.0)
        ),
        "dense_70b_gqa_16k_400gbps": asdict(
            analyse_nixl_transfer(TIER3_MODELS["Dense-70B-GQA-FP8"], 16_000, link_gbps=400.0)
        ),
        "dense_70b_gqa_38k_400gbps": asdict(
            analyse_nixl_transfer(TIER3_MODELS["Dense-70B-GQA-FP8"], 38_000, link_gbps=400.0)
        ),
        "moe_235b_gqa_18k_400gbps": asdict(
            analyse_nixl_transfer(TIER3_MODELS["MoE-235B-A22B-GQA-FP8"], 18_000, link_gbps=400.0)
        ),
    }

    # Wide-EP scaling & EPLB ablation on MoE-128B-A14B-MLA-FP8 (H200) & MoE-235B-A22B-GQA-FP8 (H100)
    wide_ep_sweep = {
        "moe128b_h200_ep2_eplb_on": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-128B-A14B-MLA-FP8"], "H200-141GB", ep_degree=2, tp_attention_degree=2, batch_tokens=32, eplb_enabled=True)
        ),
        "moe128b_h200_ep4_eplb_on": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-128B-A14B-MLA-FP8"], "H200-141GB", ep_degree=4, tp_attention_degree=2, batch_tokens=64, eplb_enabled=True)
        ),
        "moe128b_h200_ep4_eplb_off": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-128B-A14B-MLA-FP8"], "H200-141GB", ep_degree=4, tp_attention_degree=2, batch_tokens=64, eplb_enabled=False)
        ),
        "moe235b_h100_ep8_eplb_on": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-235B-A22B-GQA-FP8"], "H100-80GB", ep_degree=8, tp_attention_degree=2, batch_tokens=96, eplb_enabled=True)
        ),
        "moe235b_h100_ep16_eplb_on": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-235B-A22B-GQA-FP8"], "H100-80GB", ep_degree=16, tp_attention_degree=2, batch_tokens=128, eplb_enabled=True)
        ),
        "moe235b_h100_ep16_eplb_off": asdict(
            analyse_wide_ep(TIER3_MODELS["MoE-235B-A22B-GQA-FP8"], "H100-80GB", ep_degree=16, tp_attention_degree=2, batch_tokens=128, eplb_enabled=False)
        ),
    }

    return {
        "meta": {
            "unit": 108,
            "consolidated_chapter": "25.5",
            "title": "Capstone 5: the specialised fleet (Reference Architectures 17-19)",
            "frameworks": ["Framework 6", "Framework 7", "Framework 8", "Framework 9", "Framework 10"],
            "reference_architectures": ["Ref Arch 17", "Ref Arch 18", "Ref Arch 19"],
            "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
            "simulation_label": "SIMULATED (Tier T0)",
            "seed": 20261203,
            "synthetic_case_notice": (
                "All Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data "
                "metrics, prices, latencies and accuracy figures are synthetic/fictional."
            ),
        },
        "nixl_comparisons": nixl_comparisons,
        "wide_ep_sweep": wide_ep_sweep,
        **scenarios,
    }


def main() -> int:
    summary = build_summary()
    out_path = CODE_ROOT / "runs" / "ch108" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    econ = summary["economics_comparison"]["architectures"]
    oct_a = econ["oct2026_api_mix"]
    mono_a = econ["monolithic_70b_selfhosted"]
    flt_a = econ["specialised_fleet_refarch_17_19"]
    casc = summary["cascade_production"]
    pd_best = summary["disagg_pd_saffron_6x_h200"]["best_config"]
    pd_lift = summary["disagg_pd_saffron_6x_h200"]["goodput_lift_vs_colocated_x"]

    print("Lab R (Unit 108) EXECUTED — PASS (Tier T0 CPU)")
    print(f"Output: workspace/04-code/runs/ch108/summary.json")
    print(
        f"Traffic split ({casc['total_monthly_calls']:,} calls/mo): "
        f"T1={casc['tier1_share_pct']}% | T2={casc['tier2_share_pct']}% | "
        f"T3={casc['tier3_share_pct']}% | T4-Frontier={casc['tier4_frontier_share_pct']}% | "
        f"Egress-Blocked->HITL={casc['egress_blocked_share_pct']}%"
    )
    print(
        f"Portfolio Cost: Oct2026 API ${oct_a['total_monthly_cost_usd']:,.2f}/mo -> "
        f"Mono70B ${mono_a['total_monthly_cost_usd']:,.2f}/mo -> "
        f"Specialised Fleet ${flt_a['total_monthly_cost_usd']:,.2f}/mo "
        f"(saves ${flt_a['savings_vs_oct2026_usd']:,.2f}/mo, {flt_a['savings_vs_oct2026_pct']:.1f}%, "
        f"USD {flt_a['annual_savings_usd']:,.0f}/yr)"
    )
    print(
        f"Effective CPCA (/1k correct): Oct2026 ${oct_a['cpca_effective_per_1k_correct_usd']:.2f} | "
        f"Mono70B ${mono_a['cpca_effective_per_1k_correct_usd']:.2f} | "
        f"Specialised Fleet ${flt_a['cpca_effective_per_1k_correct_usd']:.2f}"
    )
    print(
        f"Tier 3 Disagg P/D (6x H200): Best={pd_best['p_to_d_label']} | "
        f"Goodput={pd_best['cluster_goodput_rps']} RPS ({pd_lift:.2f}x vs colocated) | "
        f"p95 TTFT={pd_best['p95_ttft_ms']} ms | p95 TPOT={pd_best['p95_tpot_ms']} ms/tok"
    )
    for sid, rep in summary["readiness_reports"].items():
        print(
            f"  {sid:<42} | {rep['verdict']:<40} | "
            f"Gates {rep['gates_passed']}/{rep['gates_total']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
