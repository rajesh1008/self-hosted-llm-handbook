#!/usr/bin/env python3
"""Lab 53.1 (Tier T0 CPU) — Framework 8 Specialisation Ladder end-to-end runner.

Executes deterministic CPU diagnostics, ROI / re-training-tax economics,
prompt-compression break-even sweeps, analytical catastrophic-forgetting
bounds, and Framework 8 hard-gate evaluations for:
  1. Saffron Ledger Proposal A: knowledge_assistant (REJECTED -> Rung 3 RAG)
  2. Saffron Ledger Proposal B: invoice_extraction (APPROVED -> Rung 4 LoRA)
  3. Nilgiri Labs: diff_summary_and_commit prompt-compression threshold
  4. Aldermoor Health Data GmbH: air-gapped change-board gate (v1 REJECTED, v2 APPROVED)

Writes deterministic machine-readable output to:
    workspace/04-code/runs/ch53/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.specladder.diagnostics import (
    ErrorCategory,
    decompose_errors,
    estimate_catastrophic_forgetting,
    lora_parameter_budget,
)
from shlh.specladder.economics import (
    FRONTIER_TIER,
    MID_TIER,
    SMALL_TIER,
    LoRAInvestment,
    WorkloadTraffic,
    compute_prompt_compression_breakeven,
    evaluate_lora_roi,
    monthly_api_cost,
    rotation_tax_sensitivity,
)
from shlh.specladder.ladder import (
    CapabilityProfile,
    Rung,
    evaluate_escalation,
)


def run_all() -> Dict[str, Any]:
    """Run all Unit 53 Tier T0 CPU analyses and return structured results."""
    # ------------------------------------------------------------------
    # 1. Saffron Ledger Proposal A: knowledge_assistant (REJECTED)
    # ------------------------------------------------------------------
    ka_traffic = WorkloadTraffic(
        name="knowledge_assistant",
        monthly_primary_calls=180_000,
        mean_input_tokens=9_000,
        cached_prefix_tokens=3_500,
        cache_hit_rate=0.50,
        mean_output_tokens=450,
        mean_reasoning_tokens=800,
        retry_rate=0.0,
        staging_replay_rate=0.12,
        # 201,600 guardrail calls on small tier (1,000 in, 50 out): $25.20/mo
        guardrail_cost_monthly_usd=25.20,
    )
    ka_baseline_cost = monthly_api_cost(ka_traffic, FRONTIER_TIER)
    ka_decomp = decompose_errors(
        {
            ErrorCategory.RETRIEVAL_MISS: 195,  # 78.0%
            ErrorCategory.CONTEXT_ASSEMBLY: 22,  # 8.8%
            ErrorCategory.REASONING_SHORTCUT: 15,  # 6.0%
            ErrorCategory.FORMAT_SCHEMA: 10,  # 4.0%
            ErrorCategory.STYLE_POLICY: 5,  # 2.0%
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 3,  # 1.2%
            ErrorCategory.PARAMETRIC_KNOWLEDGE: 0,  # 0.0%
        },
        total_eval_cases=1_000,
        confidence=0.95,
    )
    ka_profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=30.0,
        requires_per_user_acl=True,
        requires_verifiable_citations=True,
        golden_set_size=1_000,
        lower_rungs_exhausted=False,
        data_rights_cleared=False,
        training_data_pii_clean=False,
        osi_licence_required=False,
        base_model_is_osi=True,
    )
    ka_decision = evaluate_escalation(
        workload="saffron_knowledge_assistant",
        report=ka_decomp,
        profile=ka_profile,
    )

    # ------------------------------------------------------------------
    # 2. Saffron Ledger Proposal B: invoice_extraction (APPROVED)
    # ------------------------------------------------------------------
    inv_traffic = WorkloadTraffic(
        name="invoice_extraction",
        monthly_primary_calls=1_200_000,
        mean_input_tokens=1_800,
        cached_prefix_tokens=600,
        cache_hit_rate=0.70,
        mean_output_tokens=220,
        mean_reasoning_tokens=0,
        retry_rate=0.06,
        staging_replay_rate=0.0,
    )
    inv_baseline_cost = monthly_api_cost(inv_traffic, MID_TIER)
    inv_decomp = decompose_errors(
        {
            ErrorCategory.FORMAT_SCHEMA: 168,  # 56.0%
            ErrorCategory.STYLE_POLICY: 69,  # 23.0%
            ErrorCategory.REASONING_SHORTCUT: 45,  # 15.0%
            ErrorCategory.CONTEXT_ASSEMBLY: 12,  # 4.0%
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 6,  # 2.0%
            ErrorCategory.RETRIEVAL_MISS: 0,  # 0.0%
            ErrorCategory.PARAMETRIC_KNOWLEDGE: 0,  # 0.0%
        },
        total_eval_cases=2_000,
        confidence=0.95,
    )
    # 8B dense model (32 layers, d=4096, d_ff=14336, GQA kv_ratio=0.25), LoRA r=16
    inv_lora_budget = lora_parameter_budget(
        base_params_billions=8.03,
        num_layers=32,
        d_model=4096,
        rank=16,
        d_ff=14336,
        kv_ratio=0.25,
    )
    inv_forgetting = estimate_catastrophic_forgetting(
        budget=inv_lora_budget,
        epochs=3.0,
        learning_rate=1.0e-4,
        replay_ratio=0.15,
        anchor_baseline_acc=0.86,
        max_allowed_drop_pp=1.5,
    )
    # Quality error avoidance: 0.6 pp fewer wrong fields on 1.2M invoices * $0.37 = $2,664/mo
    inv_investment = LoRAInvestment(
        data_curation_usd=4_200.0,
        engineering_usd=5_658.0,  # 2.0 FTE-months @ $2,829
        gpu_training_usd=480.0,
        eval_and_governance_usd=1_415.0,  # 0.5 FTE-month
        retrain_cycle_cost_usd=3_200.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=283.0,  # 0.10 FTE-month
        specialised_monthly_inference_usd=1_650.0,
        quality_error_avoidance_monthly_usd=2_664.0,
    )
    inv_roi = evaluate_lora_roi(
        baseline_traffic=inv_traffic,
        baseline_pricing=MID_TIER,
        investment=inv_investment,
        horizon_months=18,
        annual_discount_rate=0.10,
        fx_inr_per_usd=90.0,
    )
    inv_rotation_sweep = rotation_tax_sensitivity(
        baseline_traffic=inv_traffic,
        baseline_pricing=MID_TIER,
        investment=inv_investment,
        rotation_months_grid=(3.0, 6.0, 9.0, 12.0, 18.0),
    )
    inv_profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=2_000,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
        training_data_pii_clean=True,
        osi_licence_required=True,
        base_model_is_osi=True,
    )
    inv_decision = evaluate_escalation(
        workload="saffron_invoice_extraction",
        report=inv_decomp,
        profile=inv_profile,
        roi=inv_roi,
        forgetting=inv_forgetting,
        max_payback_months=6.0,
    )

    # ------------------------------------------------------------------
    # 3. Nilgiri Labs: Prompt Compression vs LoRA Threshold
    # ------------------------------------------------------------------
    nilgiri_cached = compute_prompt_compression_breakeven(
        saved_prompt_tokens=2_400,
        pricing=MID_TIER,
        upfront_cost_usd=5_400.0,
        payback_horizon_months=3.0,
        retrain_cycle_cost_usd=1_800.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=150.0,
        current_monthly_calls=45_000,
        cache_hit_rate=0.65,
        retry_rate=0.04,
    )
    nilgiri_uncached = compute_prompt_compression_breakeven(
        saved_prompt_tokens=2_400,
        pricing=MID_TIER,
        upfront_cost_usd=5_400.0,
        payback_horizon_months=3.0,
        retrain_cycle_cost_usd=1_800.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=150.0,
        current_monthly_calls=45_000,
        cache_hit_rate=0.0,
        retry_rate=0.04,
    )
    # 6,000-token system prompt compression on frontier tier (e.g. policy rubric)
    frontier_6k_sweep: List[Dict[str, Any]] = []
    for hit in (0.0, 0.50, 0.80, 0.90):
        res = compute_prompt_compression_breakeven(
            saved_prompt_tokens=6_000,
            pricing=FRONTIER_TIER,
            upfront_cost_usd=11_753.0,
            payback_horizon_months=6.0,
            retrain_cycle_cost_usd=3_200.0,
            base_rotation_months=6.0,
            monthly_adapter_ops_usd=283.0,
            current_monthly_calls=180_000,
            cache_hit_rate=hit,
            retry_rate=0.0,
        )
        frontier_6k_sweep.append(res.to_dict())

    # ------------------------------------------------------------------
    # 4. Aldermoor Health Data GmbH: Strict Change-Board Gate
    # ------------------------------------------------------------------
    aldermoor_decomp = decompose_errors(
        {
            ErrorCategory.FORMAT_SCHEMA: 136,
            ErrorCategory.STYLE_POLICY: 44,
            ErrorCategory.REASONING_SHORTCUT: 24,
            ErrorCategory.CONTEXT_ASSEMBLY: 18,
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 8,
            ErrorCategory.RETRIEVAL_MISS: 0,
            ErrorCategory.PARAMETRIC_KNOWLEDGE: 0,
        },
        total_eval_cases=1_000,
        confidence=0.95,
    )
    aldermoor_budget = lora_parameter_budget(
        base_params_billions=32.0,
        num_layers=64,
        d_model=5120,
        rank=16,
        d_ff=27648,
        kv_ratio=0.25,
    )
    aldermoor_forgetting = estimate_catastrophic_forgetting(
        budget=aldermoor_budget,
        epochs=2.5,
        learning_rate=8.0e-5,
        replay_ratio=0.20,
        anchor_baseline_acc=0.91,
        max_allowed_drop_pp=1.0,
    )
    aldermoor_traffic = WorkloadTraffic(
        name="clinical_coding_hints",
        monthly_primary_calls=150_000,
        mean_input_tokens=4_500,
        cached_prefix_tokens=1_500,
        cache_hit_rate=0.50,
        mean_output_tokens=320,
        retry_rate=0.08,
    )
    aldermoor_investment = LoRAInvestment(
        data_curation_usd=8_500.0,
        engineering_usd=9_000.0,
        gpu_training_usd=0.0,  # sunk cost on owned air-gapped 8x H100 node
        eval_and_governance_usd=4_500.0,
        retrain_cycle_cost_usd=6_000.0,
        base_rotation_months=12.0,
        monthly_adapter_ops_usd=450.0,
        specialised_monthly_inference_usd=620.0,  # internal power/amortised slice
    )
    # Compare against sovereign cloud partition frontier-equivalent coding spend
    aldermoor_roi = evaluate_lora_roi(
        baseline_traffic=aldermoor_traffic,
        baseline_pricing=FRONTIER_TIER,
        investment=aldermoor_investment,
        horizon_months=18,
    )
    aldermoor_v1_profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=1_000,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
        training_data_pii_clean=True,
        osi_licence_required=True,
        base_model_is_osi=False,  # Fails OSI-only rule!
        air_gapped_change_board=True,
        deterministic_manifest_ready=False,  # Fails manifest gate!
    )
    aldermoor_v1_decision = evaluate_escalation(
        workload="aldermoor_clinical_coding_v1",
        report=aldermoor_decomp,
        profile=aldermoor_v1_profile,
        roi=aldermoor_roi,
        forgetting=aldermoor_forgetting,
        max_payback_months=6.0,
    )
    aldermoor_v2_profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=1_000,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
        training_data_pii_clean=True,
        osi_licence_required=True,
        base_model_is_osi=True,
        air_gapped_change_board=True,
        deterministic_manifest_ready=True,
    )
    aldermoor_v2_decision = evaluate_escalation(
        workload="aldermoor_clinical_coding_v2",
        report=aldermoor_decomp,
        profile=aldermoor_v2_profile,
        roi=aldermoor_roi,
        forgetting=aldermoor_forgetting,
        max_payback_months=6.0,
    )

    # ------------------------------------------------------------------
    # 5. Forgetting curve sweep (LoRA ranks 8, 16, 32, 64 vs Full FT)
    # ------------------------------------------------------------------
    forgetting_sweep: List[Dict[str, Any]] = []
    for rank in (8, 16, 32, 64):
        b = lora_parameter_budget(
            base_params_billions=8.03,
            num_layers=32,
            d_model=4096,
            rank=rank,
            d_ff=14336,
            kv_ratio=0.25,
        )
        for replay in (0.0, 0.15, 0.30):
            f_est = estimate_catastrophic_forgetting(
                budget=b,
                epochs=3.0,
                learning_rate=1.0e-4,
                replay_ratio=replay,
                anchor_baseline_acc=0.86,
                max_allowed_drop_pp=1.5,
            )
            forgetting_sweep.append(
                {
                    "rank": rank,
                    "replay_ratio": replay,
                    "trainable_params": b.trainable_params,
                    "trainable_pct": round(b.trainable_fraction * 100.0, 4),
                    "adapter_bf16_mib": round(b.bf16_mib, 2),
                    "predicted_anchor_drop_pp": round(
                        f_est.predicted_anchor_drop_pp, 3
                    ),
                    "passes_gate": f_est.passes_regression_gate,
                }
            )

    return {
        "unit": 53,
        "title": "The specialisation ladder",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "forgetting_model_status": "SIMULATED (Tier T0)",
        "saffron_knowledge_assistant": {
            "baseline_cost": ka_baseline_cost.to_dict(),
            "error_decomposition": ka_decomp.to_dict(),
            "decision": ka_decision.to_dict(),
        },
        "saffron_invoice_extraction": {
            "baseline_cost": inv_baseline_cost.to_dict(),
            "error_decomposition": inv_decomp.to_dict(),
            "lora_budget": {
                "base_params": inv_lora_budget.base_params,
                "trainable_params": inv_lora_budget.trainable_params,
                "trainable_pct": inv_lora_budget.trainable_fraction * 100.0,
                "bf16_bytes": inv_lora_budget.bf16_bytes,
                "bf16_mib": inv_lora_budget.bf16_mib,
                "bf16_mb": inv_lora_budget.bf16_mb,
                "adamw_fp32_state_mib": inv_lora_budget.adamw_fp32_state_mib,
            },
            "forgetting_estimate": inv_forgetting.to_dict(),
            "roi": inv_roi.to_dict(),
            "rotation_sensitivity": inv_rotation_sweep,
            "decision": inv_decision.to_dict(),
        },
        "nilgiri_prompt_compression": {
            "mid_tier_cached_65pct": nilgiri_cached.to_dict(),
            "mid_tier_uncached_0pct": nilgiri_uncached.to_dict(),
            "frontier_6k_prompt_sweep": frontier_6k_sweep,
        },
        "aldermoor_change_board": {
            "error_decomposition": aldermoor_decomp.to_dict(),
            "lora_budget": {
                "base_params": aldermoor_budget.base_params,
                "trainable_params": aldermoor_budget.trainable_params,
                "trainable_pct": aldermoor_budget.trainable_fraction * 100.0,
                "bf16_mib": aldermoor_budget.bf16_mib,
                "bf16_mb": aldermoor_budget.bf16_mb,
            },
            "forgetting_estimate": aldermoor_forgetting.to_dict(),
            "roi": aldermoor_roi.to_dict(),
            "submission_v1": aldermoor_v1_decision.to_dict(),
            "submission_v2": aldermoor_v2_decision.to_dict(),
        },
        "forgetting_sweep": forgetting_sweep,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "runs" / "ch53"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    summary = run_all()
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ka = summary["saffron_knowledge_assistant"]
    inv = summary["saffron_invoice_extraction"]
    nil = summary["nilgiri_prompt_compression"]
    ald = summary["aldermoor_change_board"]

    print("=== Lab 53.1 (Tier T0 CPU) — Framework 8 Specialisation Ladder ===")
    print(
        f"Saffron knowledge_assistant: API=${ka['baseline_cost']['total_monthly_usd']:,.2f}/mo | "
        f"retrieval_miss={ka['error_decomposition']['shares']['retrieval_miss']['share']*100:.1f}% | "
        f"verdict={ka['decision']['verdict']}"
    )
    print(
        f"Saffron invoice_extraction : API=${inv['baseline_cost']['total_monthly_usd']:,.2f}/mo | "
        f"SFT_share={inv['error_decomposition']['sft_dpo_share']*100:.1f}% | "
        f"LoRA={inv['lora_budget']['trainable_params']:,} params ({inv['lora_budget']['bf16_mib']:.2f} MiB / {inv['lora_budget']['bf16_mb']:.2f} MB) | "
        f"payback={inv['roi']['payback_months_inference_only']:.2f} mo (inf) / {inv['roi']['payback_months_with_quality']:.2f} mo (qual) | "
        f"verdict={inv['decision']['verdict']}"
    )
    print(
        f"Nilgiri prompt compression : Q*_cached65={nil['mid_tier_cached_65pct']['breakeven_monthly_calls']:,.0f} calls/mo | "
        f"Q*_uncached={nil['mid_tier_uncached_0pct']['breakeven_monthly_calls']:,.0f} calls/mo | "
        f"current=45,000 calls/mo -> exceeds={nil['mid_tier_cached_65pct']['exceeds_breakeven']}"
    )
    print(
        f"Aldermoor change board     : v1={ald['submission_v1']['verdict']} | "
        f"v2={ald['submission_v2']['verdict']}"
    )
    print(f"Wrote deterministic summary to {out_path}")


if __name__ == "__main__":
    main()
