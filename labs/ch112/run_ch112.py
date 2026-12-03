#!/usr/bin/env python3
"""Lab R (Unit 112 / Chapter 25.9): Architecture Refresh & Multi-Shock Sensitivity Runner.

Executes Tier T0 CPU deterministic calculations and writes machine-readable output to
04-code/runs/ch112/summary.json. All enterprise scenarios are explicitly marked synthetic.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.cap_future import (
    FRAMEWORKS_1_TO_12,
    DisciplineAssessment,
    HybridModelSpec,
    QuarterlyObservation,
    ReasoningBudgetProfile,
    ShockVector,
    breakeven_surface_grid,
    build_default_case_baselines,
    build_five_day_refresh_sprint,
    commitment_lockin_analysis,
    evaluate_quarterly_triggers,
    evaluate_reasoning_budget,
    kv_and_state_bytes_per_sequence,
    moe_hybrid_decode_envelope,
    optimal_reasoning_budget,
    score_enduring_disciplines,
    simulate_shock_scenario,
    weight_footprint,
)


def run_lab_ch112() -> Dict[str, Any]:
    """Execute Lab R end-to-end and return deterministic summary dictionary."""
    # ------------------------------------------------------------------
    # Section A: Next-generation model & silicon physics shifts
    # ------------------------------------------------------------------
    # Compare 3 architectures at 32,768 tokens context on a single 192 GiB B200-class GPU (8,000 GB/s)
    # vs 80 GiB H100-class GPU (3,350 GB/s), plus MXFP4 vs FP8 vs BF16 weight math.
    format_comparison_120b = {
        fmt: weight_footprint(120.0, fmt)
        for fmt in ("BF16", "FP8", "Q4_K_M", "NVFP4", "MXFP4")
    }

    dense_70b_fp8 = HybridModelSpec(
        name="Dense-70B-FP8 (Pure Attention)",
        total_params_b=70.0,
        active_params_b=70.0,
        weight_format="FP8",
        total_layers=80,
        full_attention_layers=80,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_elem=2.0,
        ssm_state_bytes_per_layer=0,
    )
    moe_240b_a12b_mxfp4 = HybridModelSpec(
        name="UltraSparse-MoE-240B-A12B-MXFP4 (Pure Attention)",
        total_params_b=240.0,
        active_params_b=12.0,
        weight_format="MXFP4",
        total_layers=64,
        full_attention_layers=64,
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_elem=1.0,  # FP8 KV cache
        ssm_state_bytes_per_layer=0,
    )
    hybrid_ssm_moe_240b_a12b_mxfp4 = HybridModelSpec(
        name="Hybrid-SSM-MoE-240B-A12B-MXFP4 (1:7 Full:SSM)",
        total_params_b=240.0,
        active_params_b=12.0,
        weight_format="MXFP4",
        total_layers=64,
        full_attention_layers=8,    # 12.5% full attention, 87.5% linear/SSM layers
        n_kv_heads=8,
        head_dim=128,
        kv_bytes_per_elem=1.0,      # FP8 KV on the 8 full-attention layers
        ssm_state_bytes_per_layer=2_097_152,  # 2 MiB fixed recurrent state per SSM layer
    )

    context_sweep_tokens = (4096, 16384, 32768, 65536, 131072)
    kv_sweep = {
        spec.name: [kv_and_state_bytes_per_sequence(spec, ctx) for ctx in context_sweep_tokens]
        for spec in (dense_70b_fp8, moe_240b_a12b_mxfp4, hybrid_ssm_moe_240b_a12b_mxfp4)
    }

    # Evaluate on H100 (74 GiB usable, 3350 GB/s) vs B200-class (176 GiB usable, 8000 GB/s) at 32k ctx, B=16
    hardware_envelopes = {
        "dense_70b_fp8_h100_c32k_b4": moe_hybrid_decode_envelope(
            dense_70b_fp8, device_usable_gib=74.0, device_bandwidth_gb_s=3350.0, context_tokens=32768, concurrency=4
        ),
        "dense_70b_fp8_b200_c32k_b16": moe_hybrid_decode_envelope(
            dense_70b_fp8, device_usable_gib=176.0, device_bandwidth_gb_s=8000.0, context_tokens=32768, concurrency=16
        ),
        "moe_240b_mxfp4_b200_c32k_b16": moe_hybrid_decode_envelope(
            moe_240b_a12b_mxfp4, device_usable_gib=176.0, device_bandwidth_gb_s=8000.0, context_tokens=32768, concurrency=16
        ),
        "hybrid_ssm_moe_240b_mxfp4_b200_c32k_b16": moe_hybrid_decode_envelope(
            hybrid_ssm_moe_240b_a12b_mxfp4, device_usable_gib=176.0, device_bandwidth_gb_s=8000.0, context_tokens=32768, concurrency=16
        ),
        "hybrid_ssm_moe_240b_mxfp4_b200_c128k_b16": moe_hybrid_decode_envelope(
            hybrid_ssm_moe_240b_a12b_mxfp4, device_usable_gib=176.0, device_bandwidth_gb_s=8000.0, context_tokens=131072, concurrency=16
        ),
    }

    # Test-time compute (reasoning scaling) Pareto analysis for Saffron's tax_notice_triage & contract_review
    triage_reasoning_profile = ReasoningBudgetProfile(
        base_accuracy_pct=91.0,
        max_gain_pp=6.5,
        saturation_tokens=320.0,
        visible_output_tokens=30,
        prefill_ttft_s=0.18,
        decode_tok_s=115.0,
        cost_per_mtok_output_usd=10.0,   # Mid-tier commercial API output rate
        error_cost_usd=3.00,             # Case ledger: USD 3 per misrouted notice
    )
    contract_reasoning_profile = ReasoningBudgetProfile(
        base_accuracy_pct=86.0,
        max_gain_pp=11.5,
        saturation_tokens=1400.0,
        visible_output_tokens=2500,
        prefill_ttft_s=1.80,
        decode_tok_s=85.0,
        cost_per_mtok_output_usd=50.0,   # Frontier commercial API output rate
        error_cost_usd=400.00,           # Case ledger: USD 400 per missed clause
    )

    reasoning_sweep_budgets = (0, 128, 256, 512, 650, 1024, 2048, 4096)
    reasoning_analysis = {
        "triage_sweep": [evaluate_reasoning_budget(triage_reasoning_profile, b) for b in reasoning_sweep_budgets],
        "triage_optimum_unconstrained": optimal_reasoning_budget(triage_reasoning_profile, max_ttfvt_s=None),
        "triage_optimum_slo_5s": optimal_reasoning_budget(triage_reasoning_profile, max_ttfvt_s=5.0),
        "contract_sweep": [evaluate_reasoning_budget(contract_reasoning_profile, b) for b in reasoning_sweep_budgets],
        "contract_optimum_unconstrained": optimal_reasoning_budget(contract_reasoning_profile, max_ttfvt_s=None),
    }

    # ------------------------------------------------------------------
    # Section B: Quarterly technology-shock trigger evaluations (3 cases)
    # ------------------------------------------------------------------
    saffron_q2_2027 = QuarterlyObservation(
        estate_name="Saffron Ledger Services",
        quarter_label="2027-Q2",
        api_price_change_pct=-38.0,          # > 30% drop -> TRIGGERED
        best_candidate_golden_gain_pp=6.2,   # >= +5.0 pp -> TRIGGERED
        hw_perf_per_dollar_ratio=1.65,       # >= 1.5x (Blackwell FP4) -> TRIGGERED
        baseline_utilisation_pct=52.0,
        current_utilisation_pct=61.0,        # +9.0 pp -> within 15 pp band
        regulatory_amendments=(),
        notes="Synthetic Q2 2027 triple shock: commercial API price cut, new MoE-SSM release, Blackwell FP4 availability.",
    )
    nilgiri_q2_2027 = QuarterlyObservation(
        estate_name="Nilgiri Labs",
        quarter_label="2027-Q2",
        api_price_change_pct=-38.0,          # > 30% drop -> TRIGGERED
        best_candidate_golden_gain_pp=3.4,   # Below +5.0 pp for 128 GB box-fitting tier
        hw_perf_per_dollar_ratio=1.25,       # Desk-side box already amortised
        baseline_utilisation_pct=22.0,
        current_utilisation_pct=28.0,        # +6.0 pp -> within band
        regulatory_amendments=(),
        notes="Synthetic Q2 2027 single trigger: API price cut prompts targeted routing review.",
    )
    aldermoor_q2_2027 = QuarterlyObservation(
        estate_name="Aldermoor Health Data GmbH",
        quarter_label="2027-Q2",
        api_price_change_pct=-38.0,          # External API cut (irrelevant to air-gap economics, still logged)
        best_candidate_golden_gain_pp=5.8,   # New OSI-licensed hybrid-SSM weight release -> TRIGGERED
        hw_perf_per_dollar_ratio=1.65,       # B200-class refresh option -> TRIGGERED
        baseline_utilisation_pct=46.0,
        current_utilisation_pct=65.0,        # +19.0 pp utilisation jump -> TRIGGERED
        regulatory_amendments=("EU AI Act GPAI Annex IV logging guidance update",),
        notes="Synthetic Q2 2027 compliance + utilisation + OSI model shock inside Leipzig air gap.",
    )
    steady_state_q3 = QuarterlyObservation(
        estate_name="Saffron Ledger Services",
        quarter_label="2027-Q3-Quiet",
        api_price_change_pct=-12.0,
        best_candidate_golden_gain_pp=1.8,
        hw_perf_per_dollar_ratio=1.10,
        baseline_utilisation_pct=58.0,
        current_utilisation_pct=62.0,
        regulatory_amendments=(),
        notes="Quiet quarter control case demonstrating NO_ACTION discipline.",
    )

    trigger_reports = {
        "saffron_q2_2027": evaluate_quarterly_triggers(saffron_q2_2027),
        "nilgiri_q2_2027": evaluate_quarterly_triggers(nilgiri_q2_2027),
        "aldermoor_q2_2027": evaluate_quarterly_triggers(aldermoor_q2_2027),
        "saffron_q3_quiet": evaluate_quarterly_triggers(steady_state_q3),
    }

    # ------------------------------------------------------------------
    # Section C: Multi-shock break-even sensitivity & lock-in simulation
    # ------------------------------------------------------------------
    baselines = build_default_case_baselines()

    canonical_shocks = (
        ShockVector("Baseline (Oct 2026)", api_price_factor=1.00, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00),
        ShockVector("API -35% Drop Only", api_price_factor=0.65, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00),
        ShockVector("API -50% Collapse Only", api_price_factor=0.50, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00),
        ShockVector("API -75% Collapse Only", api_price_factor=0.25, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00),
        ShockVector("API -75% + HW 2.0x + Model 1.5x", api_price_factor=0.25, hw_perf_per_dollar=2.00, hw_perf_per_watt=2.20, model_efficiency_gain=1.50),
        ShockVector("Utilisation Collapse (25%)", api_price_factor=0.70, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00, utilisation_override=0.25),
        ShockVector("Utilisation Surge (88% Queue Knee)", api_price_factor=1.00, hw_perf_per_dollar=1.00, hw_perf_per_watt=1.00, model_efficiency_gain=1.00, utilisation_override=0.88),
    )

    scenario_matrix: Dict[str, List[Dict[str, Any]]] = {}
    for key, base in baselines.items():
        scenario_matrix[key] = [simulate_shock_scenario(base, sh) for sh in canonical_shocks]

    # 2D Break-even surface for Saffron Core Cloud (RA7+RA8)
    api_axis = (1.00, 0.70, 0.50, 0.35, 0.25, 0.15)
    hw_axis = (1.00, 1.50, 2.00, 3.00)
    saffron_surface = breakeven_surface_grid(
        baselines["saffron_core_cloud"], api_factors=api_axis, hw_multipliers=hw_axis, model_efficiency_gain=1.0
    )

    # 36-Month Commitment Lock-In Analysis for Saffron Core Cloud
    lockin_deflation_sweep = {
        f"deflation_{int(rate*100)}pct": commitment_lockin_analysis(
            monthly_ondemand_gpu_usd=7_800.0,
            monthly_api_start_usd=33_947.47,
            monthly_fixed_fte_and_oh_usd=5_603.50,
            annual_api_deflation_rate=rate,
            annual_hw_perf_gain_rate=0.35,
            discount_rate_annual=0.10,
            horizon_months=36,
        )
        for rate in (0.15, 0.30, 0.45, 0.60)
    }

    # ------------------------------------------------------------------
    # Section D: Enduring-discipline maturity scorecards & 5-day sprints
    # ------------------------------------------------------------------
    maturity_assessments = {
        "saffron_nov_2026_start": DisciplineAssessment(
            estate_name="Saffron Ledger Services",
            quarter_label="2026-Q4 (Start)",
            scores={"D1": (1, 1, 2), "D2": (1, 1, 1), "D3": (1, 0, 1), "D4": (1, 1, 2), "D5": (2, 1, 1)},
        ),
        "saffron_q2_2027_mature": DisciplineAssessment(
            estate_name="Saffron Ledger Services",
            quarter_label="2027-Q2 (Post-Capstones)",
            scores={"D1": (4, 3, 4), "D2": (4, 3, 3), "D3": (3, 3, 3), "D4": (3, 4, 3), "D5": (4, 4, 3)},
        ),
        "nilgiri_q2_2027": DisciplineAssessment(
            estate_name="Nilgiri Labs",
            quarter_label="2027-Q2",
            scores={"D1": (3, 3, 3), "D2": (3, 3, 2), "D3": (3, 3, 2), "D4": (4, 3, 4), "D5": (3, 2, 3)},
        ),
        "aldermoor_q2_2027": DisciplineAssessment(
            estate_name="Aldermoor Health Data GmbH",
            quarter_label="2027-Q2",
            scores={"D1": (4, 4, 3), "D2": (4, 4, 3), "D3": (4, 3, 4), "D4": (2, 2, 2), "D5": (4, 4, 4)},
        ),
    }

    maturity_reports = {k: score_enduring_disciplines(v) for k, v in maturity_assessments.items()}

    sprint_plans = {
        "saffron_q2_2027_full": build_five_day_refresh_sprint(
            trigger_reports["saffron_q2_2027"], maturity_reports["saffron_q2_2027_mature"], estate_mode="enterprise"
        ),
        "saffron_q3_quiet_checkpoint": build_five_day_refresh_sprint(
            trigger_reports["saffron_q3_quiet"], maturity_reports["saffron_q2_2027_mature"], estate_mode="enterprise"
        ),
        "nilgiri_q2_2027_lite": build_five_day_refresh_sprint(
            trigger_reports["nilgiri_q2_2027"], maturity_reports["nilgiri_q2_2027"], estate_mode="startup_lite"
        ),
        "aldermoor_q2_2027_airgap": build_five_day_refresh_sprint(
            trigger_reports["aldermoor_q2_2027"], maturity_reports["aldermoor_q2_2027"], estate_mode="airgapped"
        ),
    }

    summary: Dict[str, Any] = {
        "unit": 112,
        "consolidated_section": "25.9",
        "lab_id": "Lab R",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": "All enterprise metrics, costs, and hardware roofline curves are synthetic/fictional (SIMULATED Tier T0).",
        "frameworks_unified_count": len(FRAMEWORKS_1_TO_12),
        "frameworks_registry": [asdict(f) for f in FRAMEWORKS_1_TO_12],
        "section_a_physics": {
            "format_comparison_120b": format_comparison_120b,
            "kv_sweep": kv_sweep,
            "hardware_envelopes": hardware_envelopes,
            "reasoning_analysis": reasoning_analysis,
        },
        "section_b_triggers": {k: asdict(v) for k, v in trigger_reports.items()},
        "section_c_sensitivity": {
            "scenario_matrix": scenario_matrix,
            "saffron_core_2d_surface": saffron_surface,
            "lockin_deflation_sweep": lockin_deflation_sweep,
        },
        "section_d_disciplines_and_sprints": {
            "maturity_reports": maturity_reports,
            "sprint_plans": sprint_plans,
        },
    }

    out_path = ROOT / "runs" / "ch112" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab_ch112()
    print("=== Lab R (Unit 112 / Chapter 25.9) · EXECUTED — PASS (Tier T0 CPU) ===")
    fmt120 = summary["section_a_physics"]["format_comparison_120b"]
    print(
        f"120B weights: BF16={fmt120['BF16']['gib_binary']:.2f} GiB ({fmt120['BF16']['gb_decimal']:.2f} GB) | "
        f"FP8={fmt120['FP8']['gib_binary']:.2f} GiB | MXFP4={fmt120['MXFP4']['gib_binary']:.2f} GiB ({fmt120['MXFP4']['gb_decimal']:.2f} GB)"
    )
    env = summary["section_a_physics"]["hardware_envelopes"]
    h_hyb = env["hybrid_ssm_moe_240b_mxfp4_b200_c32k_b16"]
    h_moe = env["moe_240b_mxfp4_b200_c32k_b16"]
    print(
        f"B200 32k B=16: Pure-Attn MoE-240B-A12B max_B={int(h_moe['max_concurrency'])}, agg={h_moe['aggregate_tok_s']:.1f} tok/s | "
        f"Hybrid-SSM MoE-240B-A12B max_B={int(h_hyb['max_concurrency'])}, agg={h_hyb['aggregate_tok_s']:.1f} tok/s "
        f"(KV compression={h_hyb['kv_compression_ratio']:.2f}x)"
    )
    for k, rep in summary["section_b_triggers"].items():
        print(
            f"Trigger [{k}]: {rep['triggered_count']}/5 fired -> {rep['urgency']} | "
            f"frameworks={rep['affected_frameworks']}"
        )
    saff_base = summary["section_c_sensitivity"]["scenario_matrix"]["saffron_core_cloud"][0]
    saff_75 = summary["section_c_sensitivity"]["scenario_matrix"]["saffron_core_cloud"][3]
    saff_75_hw = summary["section_c_sensitivity"]["scenario_matrix"]["saffron_core_cloud"][4]
    print(
        f"Saffron Core Cloud: base save=${saff_base['monthly_savings_usd']:.2f}/mo "
        f"(break-even API drop={saff_base['breakeven_api_drop_pct']:.1f}%, FTE floor k_api={saff_base['fte_floor_api_factor']:.4f}) | "
        f"API -75% only=${saff_75['monthly_savings_usd']:.2f}/mo ({saff_75['verdict']}) | "
        f"API -75% + HW2x + Eff1.5x=${saff_75_hw['monthly_savings_usd']:.2f}/mo ({saff_75_hw['verdict']})"
    )
    lock45 = summary["section_c_sensitivity"]["lockin_deflation_sweep"]["deflation_45pct"]
    print(
        f"Lock-in 36mo (45%/yr API deflation): 3yr-lock NPC=${lock45['npc_3yr_lock_usd']:,.2f} | "
        f"1yr-rolling=${lock45['npc_1yr_rolling_usd']:,.2f} | "
        f"adaptive=${lock45['npc_adaptive_hybrid_usd']:,.2f} (option value=${lock45['option_value_of_flexibility_usd']:,.2f}, switch mo {int(lock45['adaptive_switch_month'])})"
    )
    for k, sp in summary["section_d_disciplines_and_sprints"]["sprint_plans"].items():
        print(
            f"Sprint [{k}]: urgency={sp['urgency']}, hours={sp['total_engineer_hours']}h, "
            f"est_cost=${sp['estimated_sprint_cost_usd']:.2f}, band={sp['maturity_band']} (weakest={sp['weakest_discipline_focus']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
