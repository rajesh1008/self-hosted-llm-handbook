"""Rigorous pytest suite for Unit 33 (Small language models and the size ladder).

Covers mathematical identities, break-even theorems, retry and cascade conservation,
decimal GB vs binary GiB hardware-fit boundaries, Framework 7 hard-gate enforcement,
encoder-vs-decoder FLOPs physics, statistical promotion/demotion governance, and
end-to-end Lab L CLI + summary.json + figure verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.sizeladder import (
    GB_BYTES,
    GIB_BYTES,
    CandidateTierOption,
    EncoderVsDecoderOption,
    LadderTier,
    TokenPriceCard,
    TransitionPolicy,
    WorkloadSpec,
    breakeven_accuracy_for_cheap_tier,
    breakeven_error_cost,
    check_hardware_fit,
    classify_workload_tier,
    compare_encoder_vs_decoder,
    compute_cascade_economics,
    compute_cost_per_correct,
    compute_retry_chain,
    default_hardware_catalog,
    default_model_catalog,
    diagnose_slm_collapse_risk,
    error_cost_sweep,
    evaluate_demotion,
    evaluate_promotion,
    required_non_inferiority_samples,
    run_aldermoor_encoder_vs_slm,
    run_nilgiri_desktop_ladder,
    run_saffron_size_ladder,
    wilson_interval,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Core Cost-per-Correct-Answer Maths & Break-Even Theorems
# ---------------------------------------------------------------------------

def test_cost_per_correct_identity_and_decomposition() -> None:
    res = compute_cost_per_correct(c_call_usd=0.00055, p_pass=0.94, c_error_usd=0.37)
    expected_compute = 0.00055 / 0.94
    expected_error = 0.37 * 0.06 / 0.94
    assert math.isclose(res.compute_component_usd, expected_compute, rel_tol=1e-12)
    assert math.isclose(res.error_component_usd, expected_error, rel_tol=1e-12)
    assert math.isclose(res.c_correct_usd, expected_compute + expected_error, rel_tol=1e-12)
    assert math.isclose(res.expected_cost_per_attempt_usd / 0.94, res.c_correct_usd, rel_tol=1e-12)
    assert 0.97 < res.error_cost_share < 0.98  # error risk dominates SLM invoice cost


def test_cost_per_correct_boundaries_and_validation() -> None:
    perfect = compute_cost_per_correct(0.02, 1.0, 400.0)
    assert math.isclose(perfect.c_correct_usd, 0.02, rel_tol=1e-12)
    assert perfect.error_component_usd == 0.0
    assert perfect.error_cost_share == 0.0

    with pytest.raises(ValueError):
        compute_cost_per_correct(-0.01, 0.95, 1.0)
    with pytest.raises(ValueError):
        compute_cost_per_correct(0.01, 0.0, 1.0)
    with pytest.raises(ValueError):
        compute_cost_per_correct(0.01, 1.05, 1.0)
    with pytest.raises(ValueError):
        compute_cost_per_correct(0.01, 0.95, -5.0)


def test_breakeven_error_cost_exact_tie() -> None:
    c_a, p_a = 0.00055, 0.94
    c_b, p_b = 0.02522, 0.98
    c_star = breakeven_error_cost(c_a, p_a, c_b, p_b)
    res_a = compute_cost_per_correct(c_a, p_a, c_star)
    res_b = compute_cost_per_correct(c_b, p_b, c_star)
    assert math.isclose(res_a.c_correct_usd, res_b.c_correct_usd, rel_tol=1e-12)
    # Below C_error*, cheaper tier strictly wins; above C_error*, stronger tier strictly wins
    assert compute_cost_per_correct(c_a, p_a, c_star * 0.8).c_correct_usd < compute_cost_per_correct(c_b, p_b, c_star * 0.8).c_correct_usd
    assert compute_cost_per_correct(c_a, p_a, c_star * 1.2).c_correct_usd > compute_cost_per_correct(c_b, p_b, c_star * 1.2).c_correct_usd


def test_breakeven_accuracy_roundtrip() -> None:
    p_star = breakeven_accuracy_for_cheap_tier(0.001, 0.05, 0.98, 2.50)
    cc_cheap = compute_cost_per_correct(0.001, p_star, 2.50).c_correct_usd
    cc_strong = compute_cost_per_correct(0.05, 0.98, 2.50).c_correct_usd
    assert math.isclose(cc_cheap, cc_strong, rel_tol=1e-12)


def test_invoice_vs_contract_review_paradox() -> None:
    # Invoice ($0.37/err): 94% SLM beats 98% Frontier
    slm_inv = compute_cost_per_correct(0.00055, 0.94, 0.37)
    front_inv = compute_cost_per_correct(0.02522, 0.98, 0.37)
    assert slm_inv.c_correct_usd < front_inv.c_correct_usd
    assert (front_inv.c_correct_usd - slm_inv.c_correct_usd) / front_inv.c_correct_usd > 0.25

    # Contract review ($400/err): even an optimistic 94% SLM loses catastrophically (>2.8x)
    slm_cr_94 = compute_cost_per_correct(0.0070, 0.94, 400.0)
    slm_cr_78 = compute_cost_per_correct(0.0070, 0.78, 400.0)
    front_cr = compute_cost_per_correct(0.6996, 0.98, 400.0)
    assert slm_cr_94.c_correct_usd > 2.8 * front_cr.c_correct_usd
    assert slm_cr_78.c_correct_usd > 12.0 * front_cr.c_correct_usd


def test_token_price_card_prefix_capping_and_reasoning_billing() -> None:
    card = TokenPriceCard("Frontier", 10.0, 1.0, 50.0)
    # Contract review: 38k input (2k prefix at 30% hit = 600 cached, 37.4k uncached), 2.5k out + 4k reasoning
    cost = card.call_cost_usd(38_000, 2_000, 0.30, 2_500, 4_000)
    expected = (37_400 * 10.0 + 600 * 1.0 + 6_500 * 50.0) / 1_000_000.0
    assert math.isclose(cost, expected, rel_tol=1e-12)
    assert math.isclose(cost, 0.6996, rel_tol=1e-12)
    # Cached prefix larger than input must cap at mean_input_tokens
    capped = card.call_cost_usd(500, 1_000, 1.0, 0, 0)
    assert math.isclose(capped, 500 * 1.0 / 1_000_000.0, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Retry Chains & Two-Tier Cascade Conservation
# ---------------------------------------------------------------------------

def test_retry_chain_probability_conservation_and_monotonicity() -> None:
    r1 = compute_retry_chain(0.00055, 0.94, 0.37, max_attempts=1, verifier_recall=0.88, p_retry=0.60)
    r2 = compute_retry_chain(0.00055, 0.94, 0.37, max_attempts=2, verifier_recall=0.88, p_retry=0.60)
    r3 = compute_retry_chain(0.00055, 0.94, 0.37, max_attempts=3, verifier_recall=0.88, p_retry=0.60)

    # K=1 matches single-tier exactly
    single = compute_cost_per_correct(0.00055, 0.94, 0.37)
    assert math.isclose(r1.c_correct_usd, single.c_correct_usd, rel_tol=1e-12)

    for r in (r1, r2, r3):
        assert math.isclose(r.p_pass_total + r.p_silent_error + r.p_exhausted_error, 1.0, abs_tol=1e-12)
        # Silent error cannot be eliminated by retrying the same verifier
        assert math.isclose(r.p_silent_error, 0.06 * 0.12, abs_tol=1e-12)

    assert r3.p_pass_total > r2.p_pass_total > r1.p_pass_total
    assert r3.c_correct_usd < r2.c_correct_usd < r1.c_correct_usd
    assert r2.expected_attempts > 1.05


def test_cascade_conservation_and_p95_latency_step() -> None:
    # Escalation >= 5% causes p95 latency to jump to L1 + L_gate + L2
    c_high_esc = compute_cascade_economics(
        "SLM", 0.00055, 0.94, 340.0,
        "Med", 0.00110, 0.915, 890.0,
        c_error_usd=0.37,
        gate_recall_on_fail=0.88,
        gate_false_escalation=0.02,
        c_gate_usd=0.00001,
        gate_latency_ms=4.0,
    )
    assert math.isclose(c_high_esc.escalation_rate, 0.06 * 0.88 + 0.94 * 0.02, abs_tol=1e-12)
    assert math.isclose(
        c_high_esc.p_pass_cascade + c_high_esc.p_silent_error + c_high_esc.p_tier2_residual_error,
        1.0,
        abs_tol=1e-12,
    )
    assert math.isclose(c_high_esc.p95_latency_ms, 340.0 + 4.0 + 890.0, abs_tol=1e-9)

    # Escalation < 5% keeps p95 latency on Tier 1
    c_low_esc = compute_cascade_economics(
        "SLM", 0.00055, 0.97, 340.0,
        "Med", 0.00110, 0.915, 890.0,
        c_error_usd=0.37,
        gate_recall_on_fail=0.80,
        gate_false_escalation=0.01,
        gate_latency_ms=4.0,
    )
    assert c_low_esc.escalation_rate < 0.05
    assert math.isclose(c_low_esc.p95_latency_ms, 344.0, abs_tol=1e-9)


def test_cascade_reduces_to_tier1_when_gate_never_escalates() -> None:
    casc = compute_cascade_economics(
        "SLM", 0.001, 0.92, 200.0,
        "Large", 0.02, 0.95, 1000.0,
        c_error_usd=2.0,
        gate_recall_on_fail=0.0,
        gate_false_escalation=0.0,
        c_gate_usd=0.0,
        gate_latency_ms=0.0,
    )
    single = compute_cost_per_correct(0.001, 0.92, 2.0)
    assert math.isclose(casc.c_correct_usd, single.c_correct_usd, rel_tol=1e-12)
    assert casc.escalation_rate == 0.0


# ---------------------------------------------------------------------------
# 3. Hardware-Fit Mapping (Decimal GB vs Binary GiB) & Framework 7 Gates
# ---------------------------------------------------------------------------

def test_decimal_gb_vs_binary_gib_precision() -> None:
    hw = default_hardware_catalog()["h100_80gb"]
    expected_gib = 80.0 * GB_BYTES / GIB_BYTES
    assert math.isclose(hw.total_memory_gib, expected_gib, rel_tol=1e-12)
    assert 74.50 < hw.total_memory_gib < 74.52  # 80 GB decimal == 74.51 GiB binary


def test_nilgiri_and_aldermoor_hardware_fit_invariants() -> None:
    hw = default_hardware_catalog()
    models = default_model_catalog()

    # Nilgiri 24 GB MacBook (12 GB rule): SLM-8B at 16k fits; Gemma 4 26B-A4B OOMs
    rep_slm = check_hardware_fit(models["slm_8b_q4"], hw["m5_pro_24gb"], 16_384, 256, concurrency=1)
    rep_26b_mac = check_hardware_fit(models["gemma4_26b_a4b"], hw["m5_pro_24gb"], 16_384, 256, concurrency=1)
    rep_26b_box = check_hardware_fit(models["gemma4_26b_a4b"], hw["deskside_128gb"], 32_768, 512, concurrency=4)
    assert rep_slm.fits is True
    assert rep_26b_mac.fits is False
    assert rep_26b_mac.headroom_gb < 0.0
    assert rep_26b_box.fits is True
    assert rep_26b_box.max_concurrent_sequences >= 30

    # Saffron ADR-0002 EU fallback: Gemma 4 31B FP8 fits 15 concurrent 44.5k contracts on 1x H100
    rep_eu = check_hardware_fit(models["gemma4_31b_fp8"], hw["h100_80gb"], 44_500, 0, concurrency=15)
    assert rep_eu.fits is True
    assert rep_eu.max_concurrent_sequences == 15

    # Aldermoor air-gapped 4x H100 replica: gpt-oss-120b fits 180 concurrent 32k records (360 on 8-GPU node)
    rep_airgap = check_hardware_fit(models["gpt_oss_120b_mxfp4"], hw["h100_4gpu_replica"], 31_744, 1_024, concurrency=180)
    assert rep_airgap.fits is True
    assert rep_airgap.max_concurrent_sequences == 180


def test_slm_collapse_diagnostic_separates_sweet_spot_from_collapse() -> None:
    w_sweet = WorkloadSpec("narrow_ner", 500_000, 0.50, 500.0, 0.94, reasoning_hops=1, output_ambiguity_score=0.1, context_synthesis_tokens=1_200, agentic_steps=1)
    w_collapse = WorkloadSpec("legal_agent", 5_000, 400.0, 20_000.0, 0.97, reasoning_hops=5, output_ambiguity_score=0.9, context_synthesis_tokens=38_000, agentic_steps=12)

    d_sweet = diagnose_slm_collapse_risk(w_sweet)
    d_collapse = diagnose_slm_collapse_risk(w_collapse)
    assert d_sweet.risk_band == "LOW"
    assert d_sweet.slm_standalone_allowed is True
    assert d_collapse.risk_band == "COLLAPSE"
    assert d_collapse.slm_standalone_allowed is False


def test_classify_workload_tier_enforces_hard_gates() -> None:
    w = WorkloadSpec("airgap_coding", 100_000, 5.0, 100.0, 0.94, require_osi_only=True, require_sovereignty=True)
    cands = [
        CandidateTierOption(LadderTier.TIER_0_ENCODER, "Proprietary-Enc", "H100", 0.0001, 0.98, 20.0, osi_licensed=False),
        CandidateTierOption(LadderTier.TIER_1_SLM, "Slow-SLM", "H100", 0.0002, 0.97, 250.0, osi_licensed=True),
        CandidateTierOption(LadderTier.TIER_0_ENCODER, "OSI-Bio-Encoder", "H100", 0.00015, 0.955, 18.0, osi_licensed=True),
    ]
    dec = classify_workload_tier(w, cands)
    assert dec.selected_model == "OSI-Bio-Encoder"
    assert len(dec.rejected_candidates) == 2

    # When every candidate fails hard gates, classify_workload_tier raises ValueError
    with pytest.raises(ValueError):
        classify_workload_tier(w, cands[:2])


# ---------------------------------------------------------------------------
# 4. Encoder vs Decoder Physics
# ---------------------------------------------------------------------------

def test_encoder_vs_decoder_flops_and_aldermoor_advantage() -> None:
    opts = [
        EncoderVsDecoderOption("Enc-0.56B", "encoder", 0.56, 16.0, 900, 0, 0.946, 0.018, 16.0, 210.0, 2.85, 8.5, 1.8, False, False),
        EncoderVsDecoderOption("Dec-70B", "decoder", 70.0, 8.0, 900, 160, 0.966, 0.048, 1580.0, 3.2, 5.70, 8.5, 78.0, True, True),
    ]
    res = compare_encoder_vs_decoder(opts, utilisation_ceiling=0.78)
    enc, dec = res[0], res[1]
    assert math.isclose(enc.flops_per_doc_gflops, 2.0 * 0.56 * 900, rel_tol=1e-9)
    assert math.isclose(dec.flops_per_doc_gflops, 2.0 * 70.0 * 1060, rel_tol=1e-9)
    assert dec.flops_per_doc_gflops / enc.flops_per_doc_gflops > 140.0
    assert enc.speedup_vs_70b_decoder > 60.0


# ---------------------------------------------------------------------------
# 5. Statistical Governance: Promotion & Demotion Policy Engine
# ---------------------------------------------------------------------------

def test_wilson_interval_and_non_inferiority_power_scaling() -> None:
    lo, hi = wilson_interval(190, 200)
    assert 0.90 < lo < 0.95 < hi < 0.98
    lo_big, hi_big = wilson_interval(1900, 2000)
    assert (hi_big - lo_big) < (hi - lo)

    n_1pp = required_non_inferiority_samples(0.95, 0.01)
    n_2pp = required_non_inferiority_samples(0.95, 0.02)
    # Halving margin quadruples required sample size
    assert math.isclose(n_1pp / n_2pp, 4.0, rel_tol=0.01)


def test_demotion_policy_approves_invoice_and_blocks_contract_review() -> None:
    saffron = run_saffron_size_ladder()
    gov = saffron["governance_examples"]
    inv_d = gov["invoice_extraction_demotion_attempt"]
    cr_d = gov["contract_review_demotion_attempt"]

    assert inv_d["approved"] is True
    assert inv_d["direction"] == "DEMOTE"
    assert inv_d["observed_golden_samples"] >= inv_d["required_golden_samples"]
    assert inv_d["c_correct_savings_ratio"] >= 0.80

    assert cr_d["approved"] is False
    assert cr_d["direction"] == "HOLD"
    assert cr_d["observed_golden_samples"] < cr_d["required_golden_samples"]
    assert cr_d["c_correct_savings_ratio"] < 0.0


def test_demotion_blocks_cooldown_and_sovereignty_failures() -> None:
    dec = evaluate_demotion(
        workload_name="test_w",
        from_tier="Tier 4",
        to_tier="Tier 1",
        incumbent_c_call=0.03,
        incumbent_p_pass=0.98,
        candidate_c_call=0.001,
        candidate_passes=1970,
        golden_set_size=2000,
        c_error_usd=0.35,
        candidate_p95_latency_ms=300.0,
        latency_slo_ms=1000.0,
        days_since_last_change=3,  # violates 14-day cooldown
        licence_and_sovereignty_ok=False,
    )
    assert dec.approved is False
    joined = " ".join(dec.reasons)
    assert "cooldown" in joined
    assert "sovereignty" in joined


def test_promotion_policy_catches_nilgiri_iq4_regression_and_escalation_surge() -> None:
    nilgiri = run_nilgiri_desktop_ladder()
    iq4 = nilgiri["iq4_xs_regression_promotion"]
    assert iq4["approved"] is True
    assert iq4["direction"] == "PROMOTE"
    assert iq4["c_correct_savings_ratio"] > 0.70

    # Escalation surge > 25% for 3 consecutive windows forces promotion
    esc_prom = evaluate_promotion(
        workload_name="triage_drift",
        from_tier="Tier 0 Encoder",
        to_tier="Tier 2 Medium",
        current_c_call=0.0001,
        rolling_passes=950,
        rolling_total=1000,
        higher_c_call=0.001,
        higher_p_pass=0.98,
        c_error_usd=0.10,
        consecutive_breach_windows=3,
        cascade_escalation_rate=0.31,
    )
    assert esc_prom.approved is True
    assert esc_prom.direction == "PROMOTE"


def test_promotion_holds_steady_healthy_tier() -> None:
    hold = evaluate_promotion(
        workload_name="healthy_slm",
        from_tier="Tier 1 SLM",
        to_tier="Tier 4 Frontier",
        current_c_call=0.0005,
        rolling_passes=950,
        rolling_total=1000,
        higher_c_call=0.03,
        higher_p_pass=0.98,
        c_error_usd=0.30,
        consecutive_breach_windows=0,
        cascade_escalation_rate=0.06,
    )
    assert hold.approved is False
    assert hold.direction == "HOLD"


# ---------------------------------------------------------------------------
# 6. Running Cases & End-to-End Lab L Runner / Schema / Figure Verification
# ---------------------------------------------------------------------------

def test_saffron_all_seven_workloads_and_baseline_reconciliation() -> None:
    saffron = run_saffron_size_ladder()
    names = {w["workload_name"] for w in saffron["workloads"]}
    expected = {
        "invoice_extraction",
        "tax_notice_triage",
        "email_drafting",
        "meeting_summaries",
        "knowledge_assistant",
        "coding_assistant",
        "contract_review",
    }
    assert names == expected

    ps = saffron["portfolio_summary"]
    assert math.isclose(ps["oct_2026_baseline_total_usd"], 68_376.0, abs_tol=0.01)
    assert ps["monthly_direct_saving_pct"] > 60.0
    assert ps["ladder_total_usd"] < ps["oct_2026_baseline_total_usd"]

    # Contract review MUST remain on Tier 4 Frontier
    cr = next(w for w in saffron["workloads"] if w["workload_name"] == "contract_review")
    assert "Frontier" in cr["selected_tier"]


def test_aldermoor_clinical_cascade_beats_all_standalone_models() -> None:
    ald = run_aldermoor_encoder_vs_slm()
    table = ald["encoder_vs_decoder_table"]
    casc = ald["recommended_clinical_cascade"]
    min_standalone_cc = min(r["c_correct_usd"] for r in table)
    assert casc["c_correct_usd"] < min_standalone_cc * 0.35
    assert casc["p_pass_cascade"] > 0.99
    assert ald["airgap_records_summary_fit"]["fits"] is True


def test_error_cost_sweep_transitions_winner() -> None:
    rows = error_cost_sweep(
        [("SLM", 0.00055, 0.94), ("Frontier", 0.02522, 0.98)],
        [0.10, 0.37, 1.00, 400.0],
    )
    assert rows[0]["winner"] == "SLM"
    assert rows[1]["winner"] == "SLM"
    assert rows[2]["winner"] == "Frontier"
    assert rows[3]["winner"] == "Frontier"


def test_lab_runner_cli_produces_valid_summary_and_figures() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch33" / "run_ch33.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch33" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 33
    assert data["execution_tier"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert len(data["saffron_ledger"]["workloads"]) == 7

    fig_dir = CODE_ROOT.parent / "03-figures" / "ch33"
    for idx in (1, 2, 3):
        for ext in ("svg", "png"):
            fp = fig_dir / f"fig33-{idx}.{ext}"
            assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or tiny figure {fp}"
