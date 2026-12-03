"""Rigorous unit and integration tests for Unit 53 (shlh.specladder & Lab 53.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.specladder.diagnostics import (
    ErrorCategory,
    decompose_errors,
    estimate_catastrophic_forgetting,
    lora_parameter_budget,
    wilson_interval,
)
from shlh.specladder.economics import (
    FRONTIER_TIER,
    MID_TIER,
    SMALL_TIER,
    LoRAInvestment,
    TokenPricing,
    WorkloadTraffic,
    compute_prompt_compression_breakeven,
    evaluate_lora_roi,
    monthly_api_cost,
    prompt_compression_saving_per_call,
    rotation_tax_sensitivity,
)
from shlh.specladder.ladder import (
    RUNG_SPECS,
    CapabilityProfile,
    Rung,
    evaluate_escalation,
)


# ---------------------------------------------------------------------------
# 1. Diagnostics: Wilson CI, error decomposition, LoRA budget & forgetting
# ---------------------------------------------------------------------------


def test_wilson_interval_bounds_and_symmetry():
    lo, hi = wilson_interval(50, 100, confidence=0.95)
    assert 0.0 < lo < 0.5 < hi < 1.0
    assert math.isclose(0.5 - lo, hi - 0.5, rel_tol=1e-9)

    lo0, hi0 = wilson_interval(0, 100, confidence=0.95)
    assert lo0 == 0.0 and hi0 > 0.0

    lo1, hi1 = wilson_interval(100, 100, confidence=0.95)
    assert lo1 < 1.0 and hi1 == 1.0


def test_wilson_interval_invalid_inputs():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(5, 10, confidence=0.85)


def test_decompose_errors_saffron_knowledge_assistant():
    report = decompose_errors(
        {
            ErrorCategory.RETRIEVAL_MISS: 195,
            ErrorCategory.CONTEXT_ASSEMBLY: 22,
            ErrorCategory.REASONING_SHORTCUT: 15,
            ErrorCategory.FORMAT_SCHEMA: 10,
            ErrorCategory.STYLE_POLICY: 5,
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 3,
        },
        total_eval_cases=1_000,
    )
    assert report.total_failures == 250
    assert math.isclose(report.overall_error_rate, 0.25)
    assert report.dominant_category == "retrieval_miss"
    assert math.isclose(report.dominant_share, 0.78)
    assert math.isclose(report.rag_context_share, 217 / 250)
    assert math.isclose(report.sft_dpo_share, 30 / 250)
    assert "Rungs 2–3" in report.recommended_diagnostic_focus


def test_decompose_errors_saffron_invoice_extraction():
    report = decompose_errors(
        {
            "format_schema": 168,
            "style_policy": 69,
            "reasoning_shortcut": 45,
            "context_assembly": 12,
            "irreducible_ambiguity": 6,
        },
        total_eval_cases=2_000,
    )
    assert report.total_failures == 300
    assert report.dominant_category == "format_schema"
    assert math.isclose(report.sft_dpo_share, 0.94)
    assert math.isclose(report.rag_context_share, 0.04)
    assert "Rung 4" in report.recommended_diagnostic_focus


def test_decompose_errors_rejects_invalid_counts():
    with pytest.raises(ValueError):
        decompose_errors({}, total_eval_cases=100)
    with pytest.raises(ValueError):
        decompose_errors({ErrorCategory.FORMAT_SCHEMA: -1}, total_eval_cases=100)
    with pytest.raises(ValueError):
        decompose_errors({ErrorCategory.FORMAT_SCHEMA: 120}, total_eval_cases=100)
    with pytest.raises(ValueError):
        decompose_errors({"unknown_bucket": 5}, total_eval_cases=100)


def test_lora_parameter_budget_exact_math_mib_vs_mb():
    budget = lora_parameter_budget(
        base_params_billions=8.03,
        num_layers=32,
        d_model=4096,
        rank=16,
        d_ff=14336,
        kv_ratio=0.25,
    )
    # Per layer: 16 * (2*(4096+4096) + 2*(4096+1024) + 3*(4096+14336)) = 1,310,720
    assert budget.trainable_params == 41_943_040
    assert budget.bf16_bytes == 83_886_080
    # 83,886,080 / 2^20 = exactly 80.0 MiB; decimal = 83.88608 MB
    assert math.isclose(budget.bf16_mib, 80.0, rel_tol=1e-12)
    assert math.isclose(budget.bf16_mb, 83.88608, rel_tol=1e-12)
    assert budget.bf16_mb > budget.bf16_mib
    # AdamW FP32 states = 16 B/param = 8x BF16 size = 640.0 MiB
    assert math.isclose(budget.adamw_fp32_state_mib, 640.0, rel_tol=1e-12)


def test_forgetting_monotonicity_rank_and_replay():
    b_r8 = lora_parameter_budget(8.03, 32, 4096, rank=8, d_ff=14336)
    b_r64 = lora_parameter_budget(8.03, 32, 4096, rank=64, d_ff=14336)

    f_r8 = estimate_catastrophic_forgetting(b_r8, epochs=3.0, learning_rate=1e-4, replay_ratio=0.0)
    f_r64 = estimate_catastrophic_forgetting(b_r64, epochs=3.0, learning_rate=1e-4, replay_ratio=0.0)
    f_r64_replay = estimate_catastrophic_forgetting(b_r64, epochs=3.0, learning_rate=1e-4, replay_ratio=0.25)

    assert f_r64.predicted_anchor_drop_pp > f_r8.predicted_anchor_drop_pp
    assert f_r64_replay.predicted_anchor_drop_pp < f_r64.predicted_anchor_drop_pp
    assert "SIMULATED" in f_r8.status


def test_forgetting_invalid_parameters():
    b = lora_parameter_budget(8.03, 32, 4096, rank=16)
    with pytest.raises(ValueError):
        estimate_catastrophic_forgetting(b, epochs=0, learning_rate=1e-4)
    with pytest.raises(ValueError):
        estimate_catastrophic_forgetting(b, epochs=2, learning_rate=1e-4, replay_ratio=0.8)


# ---------------------------------------------------------------------------
# 2. Economics: API cost, prompt compression break-even, LoRA ROI & tax
# ---------------------------------------------------------------------------


def test_monthly_api_cost_invoice_extraction_exact():
    traffic = WorkloadTraffic(
        name="invoice_extraction",
        monthly_primary_calls=1_200_000,
        mean_input_tokens=1_800,
        cached_prefix_tokens=600,
        cache_hit_rate=0.70,
        mean_output_tokens=220,
        retry_rate=0.06,
    )
    cost = monthly_api_cost(traffic, MID_TIER, fx_inr_per_usd=90.0)
    # eff_calls = 1,272,000; cached = 420; uncached = 1,380; output = 220
    assert math.isclose(cost.uncached_input_usd, 3510.72, rel_tol=1e-9)
    assert math.isclose(cost.cached_input_usd, 53.424, rel_tol=1e-9)
    assert math.isclose(cost.output_and_reasoning_usd, 2798.40, rel_tol=1e-9)
    assert math.isclose(cost.total_monthly_usd, 6362.544, rel_tol=1e-9)
    assert math.isclose(cost.total_monthly_inr, 6362.544 * 90.0, rel_tol=1e-9)
    assert math.isclose(cost.retry_waste_monthly_usd, 6362.544 * (0.06 / 1.06), rel_tol=1e-9)


def test_monthly_api_cost_knowledge_assistant_exact():
    traffic = WorkloadTraffic(
        name="knowledge_assistant",
        monthly_primary_calls=180_000,
        mean_input_tokens=9_000,
        cached_prefix_tokens=3_500,
        cache_hit_rate=0.50,
        mean_output_tokens=450,
        mean_reasoning_tokens=800,
        staging_replay_rate=0.12,
        guardrail_cost_monthly_usd=25.20,
    )
    cost = monthly_api_cost(traffic, FRONTIER_TIER)
    # eff_calls = 201,600; cached=1,750; uncached=7,250; out+reason=1,250
    assert math.isclose(cost.uncached_input_usd, 14616.0, rel_tol=1e-9)
    assert math.isclose(cost.cached_input_usd, 352.8, rel_tol=1e-9)
    assert math.isclose(cost.output_and_reasoning_usd, 12600.0, rel_tol=1e-9)
    assert math.isclose(cost.total_monthly_usd, 27594.0, rel_tol=1e-9)


def test_prompt_compression_breakeven_cache_effect():
    s_uncached = prompt_compression_saving_per_call(2_400, MID_TIER, cache_hit_rate=0.0)
    s_cached = prompt_compression_saving_per_call(2_400, MID_TIER, cache_hit_rate=0.65)
    assert s_uncached > s_cached

    be_uncached = compute_prompt_compression_breakeven(
        saved_prompt_tokens=2_400,
        pricing=MID_TIER,
        upfront_cost_usd=5_400.0,
        payback_horizon_months=3.0,
        retrain_cycle_cost_usd=1_800.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=150.0,
        current_monthly_calls=45_000,
        cache_hit_rate=0.0,
    )
    be_cached = compute_prompt_compression_breakeven(
        saved_prompt_tokens=2_400,
        pricing=MID_TIER,
        upfront_cost_usd=5_400.0,
        payback_horizon_months=3.0,
        retrain_cycle_cost_usd=1_800.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=150.0,
        current_monthly_calls=45_000,
        cache_hit_rate=0.65,
    )
    # Higher cache hit rate dramatically raises the volume needed for LoRA to beat caching!
    assert be_cached.breakeven_monthly_calls > 2.5 * be_uncached.breakeven_monthly_calls
    assert not be_cached.exceeds_breakeven
    assert not be_uncached.exceeds_breakeven


def test_prompt_compression_zero_saved_tokens_infinite_breakeven():
    be = compute_prompt_compression_breakeven(
        saved_prompt_tokens=0,
        pricing=MID_TIER,
        upfront_cost_usd=5_000.0,
        payback_horizon_months=6.0,
        retrain_cycle_cost_usd=2_000.0,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=100.0,
        current_monthly_calls=100_000,
    )
    assert math.isinf(be.breakeven_monthly_calls)
    assert not be.exceeds_breakeven


def test_lora_roi_positive_and_negative_net_saving():
    traffic = WorkloadTraffic("small_task", 50_000, 1_000, 200, 0.5, 100)
    # Baseline on SMALL_TIER is tiny (~$7.0/mo), so LoRA has negative net saving
    inv = LoRAInvestment(
        data_curation_usd=3_000,
        engineering_usd=3_000,
        gpu_training_usd=200,
        eval_and_governance_usd=800,
        retrain_cycle_cost_usd=1_500,
        base_rotation_months=6.0,
        monthly_adapter_ops_usd=200,
        specialised_monthly_inference_usd=400,
    )
    roi = evaluate_lora_roi(traffic, SMALL_TIER, inv)
    assert roi.net_monthly_inference_saving_usd < 0
    assert math.isinf(roi.payback_months_inference_only)
    assert roi.npv_inference_only_usd < 0


def test_rotation_tax_sensitivity_monotonic():
    traffic = WorkloadTraffic("invoice_extraction", 1_200_000, 1_800, 600, 0.7, 220, retry_rate=0.06)
    inv = LoRAInvestment(4_200, 5_658, 480, 1_415, 3_200, 6.0, 283, 1_650)
    rows = rotation_tax_sensitivity(traffic, MID_TIER, inv, rotation_months_grid=(3.0, 6.0, 12.0))
    assert len(rows) == 3
    assert rows[0]["monthly_retrain_tax_usd"] > rows[1]["monthly_retrain_tax_usd"] > rows[2]["monthly_retrain_tax_usd"]
    assert rows[0]["npv_inference_only_usd"] < rows[1]["npv_inference_only_usd"] < rows[2]["npv_inference_only_usd"]


def test_workload_traffic_validation():
    with pytest.raises(ValueError):
        WorkloadTraffic("bad", 0, 1000, 0, 0.0, 100)
    with pytest.raises(ValueError):
        WorkloadTraffic("bad", 1000, 500, 600, 0.5, 100)
    with pytest.raises(ValueError):
        TokenPricing("bad", -1.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Framework 8 Decision Engine & Hard Gates
# ---------------------------------------------------------------------------


def test_rung_specs_complete_and_ordered():
    assert len(RUNG_SPECS) == 7
    assert [int(r) for r in Rung] == [1, 2, 3, 4, 5, 6, 7]
    for r in (Rung.PROMPTING, Rung.CONTEXT_ENGINEERING, Rung.RAG):
        assert not RUNG_SPECS[r].mutates_weights
        assert not RUNG_SPECS[r].retraining_tax_coupled
    for r in (Rung.SFT_LORA, Rung.PREFERENCE_RL, Rung.DISTILLATION, Rung.CONTINUED_PRETRAINING):
        assert RUNG_SPECS[r].mutates_weights
        assert RUNG_SPECS[r].retraining_tax_coupled
        assert not RUNG_SPECS[r].enforces_per_user_acl
        assert not RUNG_SPECS[r].handles_volatile_facts


def test_ladder_rejects_knowledge_assistant_fine_tune():
    report = decompose_errors(
        {
            ErrorCategory.RETRIEVAL_MISS: 195,
            ErrorCategory.CONTEXT_ASSEMBLY: 22,
            ErrorCategory.REASONING_SHORTCUT: 15,
            ErrorCategory.FORMAT_SCHEMA: 10,
            ErrorCategory.STYLE_POLICY: 5,
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 3,
        },
        total_eval_cases=1_000,
    )
    profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=30.0,
        requires_per_user_acl=True,
        requires_verifiable_citations=True,
        golden_set_size=1_000,
        lower_rungs_exhausted=False,
        data_rights_cleared=False,
    )
    decision = evaluate_escalation("knowledge_assistant", report, profile)
    assert not decision.proposal_approved
    assert decision.recommended_rung == int(Rung.RAG)
    failed_ids = {g.gate_id for g in decision.gates if not g.passed}
    assert {"G1", "G2", "G3", "G4"}.issubset(failed_ids)


def test_ladder_approves_invoice_extraction_lora():
    report = decompose_errors(
        {
            ErrorCategory.FORMAT_SCHEMA: 168,
            ErrorCategory.STYLE_POLICY: 69,
            ErrorCategory.REASONING_SHORTCUT: 45,
            ErrorCategory.CONTEXT_ASSEMBLY: 12,
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 6,
        },
        total_eval_cases=2_000,
    )
    traffic = WorkloadTraffic("invoice_extraction", 1_200_000, 1_800, 600, 0.7, 220, retry_rate=0.06)
    inv = LoRAInvestment(4_200, 5_658, 480, 1_415, 3_200, 6.0, 283, 1_650, 2_664)
    roi = evaluate_lora_roi(traffic, MID_TIER, inv)
    budget = lora_parameter_budget(8.03, 32, 4096, rank=16, d_ff=14336)
    forgetting = estimate_catastrophic_forgetting(budget, 3.0, 1e-4, replay_ratio=0.15)
    profile = CapabilityProfile(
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
    decision = evaluate_escalation(
        "invoice_extraction", report, profile, roi=roi, forgetting=forgetting
    )
    assert decision.proposal_approved
    assert decision.recommended_rung == int(Rung.SFT_LORA)
    assert len(decision.blocking_reasons) == 0
    assert all(g.passed for g in decision.gates)


def test_ladder_blocks_aldermoor_non_osi_then_approves_osi():
    report = decompose_errors(
        {
            ErrorCategory.FORMAT_SCHEMA: 136,
            ErrorCategory.STYLE_POLICY: 44,
            ErrorCategory.REASONING_SHORTCUT: 24,
            ErrorCategory.CONTEXT_ASSEMBLY: 18,
            ErrorCategory.IRREDUCIBLE_AMBIGUITY: 8,
        },
        total_eval_cases=1_000,
    )
    p_fail = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=1_000,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
        osi_licence_required=True,
        base_model_is_osi=False,
        air_gapped_change_board=True,
        deterministic_manifest_ready=False,
    )
    d_fail = evaluate_escalation("aldermoor_v1", report, p_fail)
    assert not d_fail.proposal_approved
    assert any(g.gate_id == "G4" and not g.passed for g in d_fail.gates)

    p_pass = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=1_000,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
        osi_licence_required=True,
        base_model_is_osi=True,
        air_gapped_change_board=True,
        deterministic_manifest_ready=True,
    )
    d_pass = evaluate_escalation("aldermoor_v2", report, p_pass)
    assert d_pass.proposal_approved
    assert d_pass.recommended_rung == int(Rung.SFT_LORA)


def test_ladder_blocks_when_forgetting_exceeds_ceiling():
    report = decompose_errors({ErrorCategory.FORMAT_SCHEMA: 90, ErrorCategory.STYLE_POLICY: 10}, 500)
    # Huge rank + high LR + 0 replay triggers forgetting breach
    b = lora_parameter_budget(8.03, 32, 4096, rank=128, d_ff=14336)
    f = estimate_catastrophic_forgetting(b, epochs=8.0, learning_rate=5e-4, replay_ratio=0.0, max_allowed_drop_pp=1.5)
    assert not f.passes_regression_gate

    profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=500,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
    )
    d = evaluate_escalation("overfit_task", report, profile, forgetting=f)
    assert not d.proposal_approved
    assert any(g.gate_id == "G6" and not g.passed for g in d.gates)


def test_ladder_blocks_small_golden_set():
    report = decompose_errors({ErrorCategory.FORMAT_SCHEMA: 40}, 80)
    profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=80,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
    )
    d = evaluate_escalation("tiny_eval", report, profile, min_golden_set_for_weights=200)
    assert not d.proposal_approved
    assert any(g.gate_id == "G1" and not g.passed for g in d.gates)


def test_ladder_blocks_slow_payback_on_roi_gate():
    report = decompose_errors({ErrorCategory.FORMAT_SCHEMA: 120}, 500)
    traffic = WorkloadTraffic("low_vol", 25_000, 1_500, 500, 0.5, 150)
    inv = LoRAInvestment(4_000, 4_000, 300, 1_000, 2_000, 6.0, 200, 50)
    roi = evaluate_lora_roi(traffic, MID_TIER, inv)
    profile = CapabilityProfile(
        proposed_rung=Rung.SFT_LORA,
        fact_half_life_days=365.0,
        requires_per_user_acl=False,
        requires_verifiable_citations=False,
        golden_set_size=500,
        lower_rungs_exhausted=True,
        data_rights_cleared=True,
    )
    d = evaluate_escalation("low_vol", report, profile, roi=roi, max_payback_months=6.0)
    assert not d.proposal_approved
    assert any(g.gate_id == "G5" and not g.passed for g in d.gates)


# ---------------------------------------------------------------------------
# 4. End-to-End Lab 53.1 CLI & Artifact Verification
# ---------------------------------------------------------------------------


def test_lab_ch53_runner_end_to_end_and_summary_schema():
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch53" / "run_ch53.py"
    summary_path = code_root / "runs" / "ch53" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab failed: {proc.stderr}"
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 53
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["saffron_knowledge_assistant"]["decision"]["proposal_approved"] is False
    assert data["saffron_knowledge_assistant"]["decision"]["recommended_rung"] == 3
    assert data["saffron_invoice_extraction"]["decision"]["proposal_approved"] is True
    assert data["saffron_invoice_extraction"]["decision"]["recommended_rung"] == 4
    assert data["nilgiri_prompt_compression"]["mid_tier_cached_65pct"]["exceeds_breakeven"] is False
    assert data["aldermoor_change_board"]["submission_v1"]["proposal_approved"] is False
    assert data["aldermoor_change_board"]["submission_v2"]["proposal_approved"] is True
    assert len(data["forgetting_sweep"]) == 12


def test_ladder_approves_lower_rung_without_mutating_weights():
    report = decompose_errors(
        {
            ErrorCategory.RETRIEVAL_MISS: 60,
            ErrorCategory.CONTEXT_ASSEMBLY: 40,
        },
        total_eval_cases=400,
    )
    profile = CapabilityProfile(
        proposed_rung=Rung.RAG,
        fact_half_life_days=7.0,
        requires_per_user_acl=True,
        requires_verifiable_citations=True,
        golden_set_size=100,
        lower_rungs_exhausted=False,
        data_rights_cleared=False,
    )
    decision = evaluate_escalation("policy_qa_rag", report, profile)
    assert decision.proposal_approved
    assert decision.recommended_rung == int(Rung.RAG)
    assert all(g.passed for g in decision.gates)
