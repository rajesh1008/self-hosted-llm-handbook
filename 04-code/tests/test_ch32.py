"""Rigorous pytest suite for Unit 32: Judges, humans and acceptance tests (Lab R)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.judges.calibration import (
    compute_calibration_metrics,
    detect_position_bias,
    detect_rubric_drift,
    detect_self_preference,
    detect_verbosity_bias,
    rogan_gladen_bootstrap_ci,
    rogan_gladen_estimate,
)
from shlh.judges.stats_gate import (
    StratumSpec,
    clopper_pearson_upper_bound,
    evaluate_framework6_gate,
    mcnemar_test,
    neyman_allocation,
    non_inferiority_test,
    paired_bootstrap_ci,
    required_paired_sample_size,
    required_unpaired_sample_size_per_arm,
    zero_error_sample_size,
)
from shlh.judges.verifiers import (
    ArithmeticConsistencyVerifier,
    DiffPatchVerifier,
    SchemaVerifier,
    run_hybrid_gate_accounting,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Calibration & Rogan-Gladen estimator tests
# ---------------------------------------------------------------------------


def test_calibration_metrics_exact_confusion_matrix() -> None:
    human = [1] * 150 + [0] * 50
    judge = [1] * 141 + [0] * 9 + [1] * 28 + [0] * 22
    m = compute_calibration_metrics(human, judge)
    assert (m.tp, m.fn, m.fp, m.tn) == (141, 9, 28, 22)
    assert math.isclose(m.sensitivity_q1, 0.94, rel_tol=1e-9)
    assert math.isclose(m.specificity_q0, 0.44, rel_tol=1e-9)
    assert math.isclose(m.youden_j, 0.38, rel_tol=1e-9)
    assert math.isclose(m.variance_inflation_factor, 1.0 / (0.38 ** 2), rel_tol=1e-9)
    assert math.isclose(m.raw_agreement, 163 / 200, rel_tol=1e-9)
    assert 0.40 < m.cohen_kappa < 0.48


def test_calibration_metrics_rejects_single_class_or_invalid() -> None:
    with pytest.raises(ValueError):
        compute_calibration_metrics([1, 1, 1], [1, 0, 1])  # no human negatives
    with pytest.raises(ValueError):
        compute_calibration_metrics([], [])
    with pytest.raises(ValueError):
        compute_calibration_metrics([1, 0], [1, 2])  # invalid label


def test_rogan_gladen_exact_inversion_and_clipping() -> None:
    # True theta = 0.72, q1 = 0.94, q0 = 0.44 -> p = 0.72*0.94 + 0.28*0.56 = 0.8336
    p_exact = 0.72 * 0.94 + 0.28 * (1.0 - 0.44)
    est = rogan_gladen_estimate(
        raw_pass_rate=p_exact,
        n_test=1000,
        sensitivity_q1=0.94,
        specificity_q0=0.44,
        m1_positives=150,
        m0_negatives=50,
    )
    assert math.isclose(est.theta_hat, 0.72, abs_tol=1e-9)
    assert math.isclose(est.bias_raw_minus_true, p_exact - 0.72, abs_tol=1e-9)
    assert est.ci_lower < est.theta_hat < est.ci_upper

    # Extreme raw_pass_rate below (1 - q0) clips theta_hat cleanly to 0.0
    est_low = rogan_gladen_estimate(0.05, 500, 0.90, 0.80, 100, 100)
    assert est_low.theta_unclipped < 0.0
    assert est_low.theta_hat == 0.0


def test_rogan_gladen_degenerate_judge_raises() -> None:
    with pytest.raises(ValueError, match="Degenerate judge"):
        rogan_gladen_estimate(0.75, 1000, sensitivity_q1=0.60, specificity_q0=0.40, m1_positives=50, m0_negatives=50)
    with pytest.raises(ValueError, match="Degenerate judge"):
        rogan_gladen_estimate(0.75, 1000, sensitivity_q1=0.30, specificity_q0=0.40, m1_positives=50, m0_negatives=50)


def test_rogan_gladen_calibration_floor_dominates_at_large_n() -> None:
    # As n_test grows 100x (500 -> 50,000), se_total plateaus at se_calibration_component
    e_small = rogan_gladen_estimate(0.842, 500, 0.94, 0.44, 150, 50)
    e_huge = rogan_gladen_estimate(0.842, 50000, 0.94, 0.44, 150, 50)
    assert e_small.se_calibration_component == pytest.approx(e_huge.se_calibration_component, rel=1e-12)
    assert e_huge.calibration_variance_share > 0.99
    assert e_huge.se_total > e_huge.se_calibration_component
    assert e_huge.se_total < e_huge.se_calibration_component * 1.01


def test_rogan_gladen_bootstrap_tracks_analytic_ci() -> None:
    human = [1] * 210 + [0] * 90
    judge = [1] * 200 + [0] * 10 + [1] * 8 + [0] * 82
    test_j = [1] * 823 + [0] * 177
    analytic = rogan_gladen_estimate(0.823, 1000, 200 / 210, 82 / 90, 210, 90)
    boot = rogan_gladen_bootstrap_ci(test_j, human, judge, n_resamples=2000, seed=99)
    assert math.isclose(boot["theta_hat"], analytic.theta_hat, abs_tol=1e-9)
    assert abs(boot["bootstrap_se"] - analytic.se_total) < 0.004
    assert boot["ci_lower"] < analytic.theta_hat < boot["ci_upper"]


# ---------------------------------------------------------------------------
# 2. Bias diagnostics tests (position, verbosity, self-preference, drift)
# ---------------------------------------------------------------------------


def test_position_bias_consistent_vs_primacy_biased() -> None:
    # Perfectly consistent judge: A wins 30, B wins 20, tie 10
    fwd_ok = ["first"] * 30 + ["second"] * 20 + ["tie"] * 10
    swp_ok = ["second"] * 30 + ["first"] * 20 + ["tie"] * 10
    rep_ok = detect_position_bias(fwd_ok, swp_ok)
    assert rep_ok.consistency_rate == 1.0
    assert rep_ok.flip_rate == 0.0
    assert rep_ok.position_bias_index == 0.0
    assert rep_ok.exact_binomial_p == 1.0
    assert rep_ok.biased_flag is False

    # Strong primacy bias: 40 ('first', 'first') flips vs 2 ('second', 'second') flips
    fwd_bad = ["first"] * 30 + ["first"] * 40 + ["second"] * 2 + ["second"] * 28
    swp_bad = ["second"] * 30 + ["first"] * 40 + ["second"] * 2 + ["first"] * 28
    rep_bad = detect_position_bias(fwd_bad, swp_bad)
    assert rep_bad.flip_count == 42
    assert rep_bad.slot1_preference_rate > 0.65
    assert rep_bad.exact_binomial_p < 1e-6
    assert rep_bad.biased_flag is True


def test_position_bias_rejects_invalid_verdict() -> None:
    with pytest.raises(ValueError):
        detect_position_bias(["A"], ["B"])


def test_verbosity_bias_detector_separates_biased_and_clean() -> None:
    # Biased: all FPs are 500 tokens, all TNs are 200 tokens
    toks_bad = [300] * 40 + [500] * 20 + [200] * 20
    hum_bad = [1] * 40 + [0] * 20 + [0] * 20
    jud_bad = [1] * 40 + [1] * 20 + [0] * 20
    rep_bad = detect_verbosity_bias(toks_bad, hum_bad, jud_bad, [1] * 18 + [0] * 2)
    assert rep_bad.residual_slope_per_100_tokens > 0.25
    assert rep_bad.mean_tokens_false_positives == 500.0
    assert rep_bad.mean_tokens_true_negatives == 200.0
    assert rep_bad.verbose_override_rate == 0.90
    assert rep_bad.biased_flag is True

    # Clean: uniform lengths across all outcomes
    toks_ok = [250, 350] * 20
    hum_ok = [1, 1, 0, 0] * 10
    jud_ok = [1, 1, 0, 0] * 10
    rep_ok = detect_verbosity_bias(toks_ok, hum_ok, jud_ok, [0] * 20)
    assert abs(rep_ok.residual_slope_per_100_tokens) < 1e-9
    assert rep_ok.biased_flag is False


def test_self_preference_and_rubric_drift() -> None:
    fams = ["gemma"] * 50 + ["qwen"] * 50
    hum = [1] * 35 + [0] * 15 + [1] * 35 + [0] * 15
    jud = [1] * 35 + [1] * 6 + [0] * 9 + [1] * 35 + [1] * 1 + [0] * 14
    sp = detect_self_preference("gemma", fams, hum, jud, lift_threshold=0.04)
    assert math.isclose(sp.own_family_lift, 0.10, abs_tol=1e-9)
    assert sp.flagged is True

    # Rubric drift canary
    ch = [1] * 60 + [0] * 40
    jb = [1] * 57 + [0] * 3 + [1] * 4 + [0] * 36  # q1=0.95, q0=0.90
    jc = [1] * 57 + [0] * 3 + [1] * 8 + [0] * 32  # q1=0.95, q0=0.80 (-0.10 shift)
    dr = detect_rubric_drift(ch, jb, jc, max_operating_shift=0.03)
    assert math.isclose(dr.delta_q0, -0.10, abs_tol=1e-9)
    assert dr.drift_detected is True


# ---------------------------------------------------------------------------
# 3. Deterministic programmatic verifiers & hybrid pipeline tests
# ---------------------------------------------------------------------------


def test_schema_verifier_guards_bool_as_int_and_regex() -> None:
    sv = SchemaVerifier(
        required_fields={"code": str, "confidence_pct": int, "amount": float},
        numeric_bounds={"confidence_pct": (0, 100)},
        regex_patterns={"code": r"^INV-[0-9]{4}$"},
    )
    ok = sv.verify(json.dumps({"code": "INV-1234", "confidence_pct": 85, "amount": 100}))
    assert ok.passed is True

    # Python isinstance(True, int) is True; SchemaVerifier must reject booleans for int
    bool_trap = sv.verify(json.dumps({"code": "INV-1234", "confidence_pct": True, "amount": 100.0}))
    assert bool_trap.passed is False
    assert any("bool_not_int" in f for f in bool_trap.failures)

    # Malformed JSON
    bad_json = sv.verify("{not valid json")
    assert bad_json.passed is False
    assert any("invalid_json" in f for f in bad_json.failures)


def test_arithmetic_consistency_verifier_catches_digit_corruption() -> None:
    av = ArithmeticConsistencyVerifier()
    src = {
        "invoice_id": "SL-2027-00991",
        "due_date": "2027-04-15",
        "subtotal": 50000.0,
        "tax_rate": 0.18,
        "line_items": [30000.0, 20000.0],
        "forbidden_phrases": ("fee waived",),
    }
    good = "Invoice SL-2027-00991 total INR 59,000.00 is due by 2027-04-15."
    assert av.verify_invoice_email(good, src).passed is True

    corrupted = "Invoice SL-2027-00992 total INR 58,000.00 is due by 2027-04-15. Fee waived."
    res = av.verify_invoice_email(corrupted, src)
    assert res.passed is False
    assert len(res.failures) == 3


def test_nilgiri_diff_patch_verifier_parses_and_enforces() -> None:
    diff = """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1,2 +1,4 @@
-def old_token():
+def verify_token():
+    return True
"""
    dpv = DiffPatchVerifier()
    facts = dpv.parse_unified_diff(diff)
    assert facts.files == ("app/auth.py",)
    assert facts.added_lines == 2
    assert facts.removed_lines == 1
    assert "verify_token" in facts.defined_symbols

    good = dpv.verify_summary(
        diff,
        {
            "files_changed": ["app/auth.py"],
            "added_lines": 2,
            "removed_lines": 1,
            "symbols_touched": ["verify_token"],
            "claims_tests_pass": True,
        },
        test_exit_code=0,
    )
    assert good.passed is True

    bad = dpv.verify_summary(
        diff,
        {
            "files_changed": ["app/auth.py", "app/ghost.py"],
            "added_lines": 9,
            "removed_lines": 1,
            "symbols_touched": ["ghost_fn"],
            "claims_tests_pass": True,
        },
        test_exit_code=1,
    )
    assert bad.passed is False
    assert any("hallucinated_file" in f for f in bad.failures)
    assert any("added_lines_mismatch" in f for f in bad.failures)
    assert any("hallucinated_symbol" in f for f in bad.failures)
    assert any("false_test_pass_claim" in f for f in bad.failures)


def test_hybrid_gate_accounting_escalation_and_cost() -> None:
    # 4 items: item 0 fails T1; item 1 T2 consistent pass; item 2 T2 disagrees -> human fail; item 3 forced human pass
    res = run_hybrid_gate_accounting(
        tier1_pass=[0, 1, 1, 1],
        tier2_forward_pass=[0, 1, 1, 0],
        tier2_swapped_pass=[0, 1, 0, 0],
        human_adjudication_pass=[None, None, 0, 1],
        cost_tier1_usd=0.0,
        cost_tier2_pair_usd=0.01,
        cost_tier3_human_usd=10.0,
    )
    assert res.tier1_fail_count == 1
    assert res.tier2_evaluated_count == 3
    assert res.tier3_escalated_count == 2
    assert res.final_pass_count == 2  # items 1 and 3
    assert math.isclose(res.total_cost_usd, 3 * 0.01 + 2 * 10.0, abs_tol=1e-9)

    # Missing human label on a T2 disagreement must raise
    with pytest.raises(ValueError, match="no human label"):
        run_hybrid_gate_accounting([1], [1], [0], [None])


# ---------------------------------------------------------------------------
# 4. Statistical gates: McNemar, bootstrap, non-inferiority, Clopper-Pearson, Neyman
# ---------------------------------------------------------------------------


def test_mcnemar_exact_pvalue_and_symmetry() -> None:
    # n10=12, n01=2 -> exact binomial p = 2 * (C(14,0)+C(14,1)+C(14,2)) / 2^14
    base = [1] * 80 + [1] * 12 + [0] * 2 + [0] * 6
    cand = [1] * 80 + [0] * 12 + [1] * 2 + [0] * 6
    mc = mcnemar_test(base, cand)
    expected_p = 2.0 * (math.comb(14, 0) + math.comb(14, 1) + math.comb(14, 2)) / (2 ** 14)
    assert mc.discordant_total == 14
    assert math.isclose(mc.exact_two_sided_p, expected_p, abs_tol=1e-12)
    assert math.isclose(mc.chi2_edwards, ((abs(12 - 2) - 1) ** 2) / 14.0, abs_tol=1e-12)
    assert math.isclose(mc.paired_diff, -0.10, abs_tol=1e-12)


def test_paired_bootstrap_deterministic_and_interval_ordering() -> None:
    base = [1] * 85 + [0] * 15
    cand = [1] * 82 + [0] * 3 + [1] * 2 + [0] * 13
    r1 = paired_bootstrap_ci(base, cand, n_resamples=2000, alpha=0.05, seed=7)
    r2 = paired_bootstrap_ci(base, cand, n_resamples=2000, alpha=0.05, seed=7)
    assert r1 == r2
    assert r1.ci_two_sided_lower <= r1.one_sided_lower_bound <= r1.observed_diff <= r1.ci_two_sided_upper


def test_non_inferiority_catches_underpowered_equivalence_trap() -> None:
    # Small n=100, diff=-0.01 (n10=5, n01=4): McNemar p=1.0, yet lower bound << -0.02!
    base = [1] * 80 + [1] * 5 + [0] * 4 + [0] * 11
    cand = [1] * 80 + [0] * 5 + [1] * 4 + [0] * 11
    ni = non_inferiority_test(base, cand, margin_delta=0.02, alpha_one_sided=0.05, n_resamples=2000, seed=11)
    assert ni.mcnemar_two_sided_p == pytest.approx(1.0)
    assert ni.decision == "HOLD_UNDERPOWERED"
    assert ni.underpowered_equivalence_trap is True


def test_non_inferiority_passes_adequately_powered_and_rejects_inferior() -> None:
    base = [1] * 818 + [1] * 36 + [0] * 32 + [0] * 114
    cand = [1] * 818 + [0] * 36 + [1] * 32 + [0] * 114
    ni_pass = non_inferiority_test(base, cand, margin_delta=0.02, alpha_one_sided=0.05, n_resamples=3000, seed=13)
    assert ni_pass.decision == "NON_INFERIOR_PASS"
    assert ni_pass.underpowered_equivalence_trap is False

    cand_bad = [1] * 750 + [0] * 104 + [1] * 10 + [0] * 136
    ni_fail = non_inferiority_test(base, cand_bad, margin_delta=0.02, alpha_one_sided=0.05, n_resamples=2000, seed=13)
    assert ni_fail.decision == "REJECT_INFERIOR"


def test_paired_sample_size_much_smaller_than_unpaired() -> None:
    n_paired = required_paired_sample_size(margin_delta=0.02, discordant_rate=0.068, expected_diff=0.0)
    n_unpaired_arm = required_unpaired_sample_size_per_arm(margin_delta=0.02, baseline_rate=0.854, expected_diff=0.0)
    assert n_paired < n_unpaired_arm
    assert (2 * n_unpaired_arm) / n_paired > 5.0


def test_clopper_pearson_exact_zero_error_and_nonzero_monotonicity() -> None:
    # Exact analytical identity for k=0: 1 - alpha^(1/n)
    ub0_300 = clopper_pearson_upper_bound(0, 300, alpha=0.05)
    assert math.isclose(ub0_300, 1.0 - (0.05 ** (1.0 / 300)), abs_tol=1e-12)
    assert ub0_300 < 0.01

    # k=1 must be strictly larger than k=0
    ub1_300 = clopper_pearson_upper_bound(1, 300, alpha=0.05)
    assert ub1_300 > 0.015

    # Verify zero_error_sample_size satisfies bound <= target
    n_req = zero_error_sample_size(0.01, alpha=0.05)
    assert n_req == 299
    assert clopper_pearson_upper_bound(0, n_req, 0.05) <= 0.01
    assert clopper_pearson_upper_bound(0, n_req - 1, 0.05) > 0.01


def test_neyman_allocation_beats_srs_and_proportional_and_respects_mandatory() -> None:
    strata = [
        StratumSpec("low_var", 500, 0.98, 2.0),
        StratumSpec("med_var", 300, 0.85, 4.0),
        StratumSpec("high_var", 200, 0.55, 8.0),
    ]
    plan = neyman_allocation(strata, total_sample_budget=200, min_per_stratum=10, cost_weighted=False)
    assert plan.total_samples == 200
    assert plan.neyman_variance < plan.proportional_variance < plan.srs_variance
    assert plan.variance_reduction_vs_srs_pct > 25.0

    # Mandatory full review on high_var
    strata_m = [
        StratumSpec("low_var", 500, 0.98, 2.0, False),
        StratumSpec("med_var", 300, 0.85, 4.0, False),
        StratumSpec("high_var", 100, 0.55, 8.0, True),
    ]
    plan_m = neyman_allocation(strata_m, total_sample_budget=200, min_per_stratum=10)
    assert plan_m.allocations["high_var"] == 100
    assert plan_m.total_samples == 200


def test_framework6_gate_priority_rules() -> None:
    base = [1] * 818 + [1] * 36 + [0] * 32 + [0] * 114
    cand = [1] * 818 + [0] * 36 + [1] * 32 + [0] * 114
    ni_ok = non_inferiority_test(base, cand, margin_delta=0.02, n_resamples=2000, seed=5)

    # Low Youden J blocks promotion even if NI passed
    g_cal = evaluate_framework6_gate(
        "email_drafting", "c1", "b1", judge_youden_j=0.45, debiased_candidate_rate=0.85,
        ni_result=ni_ok, slice_diffs={"s1": 0.0}, min_youden_j=0.70,
    )
    assert g_cal.decision == "REJECT_CALIBRATION_INVALID"

    # Worst-slice regression blocks promotion even if aggregate NI passed
    g_slice = evaluate_framework6_gate(
        "email_drafting", "c1", "b1", judge_youden_j=0.88, debiased_candidate_rate=0.85,
        ni_result=ni_ok, slice_diffs={"s1": 0.01, "s2": -0.05}, max_slice_regression=0.03,
    )
    assert g_slice.decision == "REJECT_SLICE_REGRESSION"

    # Clinical safety violation blocks promotion
    g_safe = evaluate_framework6_gate(
        "clinical", "c1", "b1", judge_youden_j=1.0, debiased_candidate_rate=0.95,
        ni_result=ni_ok, slice_diffs={"s1": 0.0},
        critical_errors_observed=1, critical_items_reviewed=300, max_critical_error_upper=0.01,
    )
    assert g_safe.decision == "REJECT_SAFETY_GATE"


# ---------------------------------------------------------------------------
# 5. End-to-end Lab R runner & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_r_runner_cli_and_summary_json_invariants() -> None:
    runner = CODE_ROOT / "labs" / "ch32" / "run_ch32.py"
    summary_path = CODE_ROOT / "runs" / "ch32" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        env={"PYTHONPATH": str(CODE_ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab runner failed:\n{proc.stderr}"
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 32
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_calibration",
        "section_b_bias_diagnostics",
        "section_c_hybrid_verifiers",
        "section_d_non_inferiority",
        "section_e_neyman_stratification",
        "section_f_aldermoor_clinical",
        "section_g_nilgiri_diff_verifier",
    ):
        assert key in data

    # Verify headline invariants match across sections
    assert data["section_a_calibration"]["judge_v0_rogan_gladen"]["bias_raw_minus_true"] > 0.09
    assert data["section_b_bias_diagnostics"]["position_bias_v0"]["biased_flag"] is True
    assert data["section_b_bias_diagnostics"]["position_bias_v1"]["biased_flag"] is False
    assert data["section_b_bias_diagnostics"]["verbosity_bias_v0"]["biased_flag"] is True
    assert data["section_b_bias_diagnostics"]["verbosity_bias_v1"]["biased_flag"] is False
    assert data["section_d_non_inferiority"]["pilot_150_non_inferiority"]["underpowered_equivalence_trap"] is True
    assert data["section_d_non_inferiority"]["gate_v21_promote"]["decision"] == "PROMOTE"
    assert data["section_d_non_inferiority"]["gate_slice_regression"]["decision"] == "REJECT_SLICE_REGRESSION"
    assert data["section_f_aldermoor_clinical"]["aldermoor_gate_0_errors"]["decision"] == "PROMOTE"
    assert data["section_f_aldermoor_clinical"]["aldermoor_gate_1_error_rejected"]["decision"] == "REJECT_SAFETY_GATE"
    assert data["section_g_nilgiri_diff_verifier"]["defect_capture_rate"] == 1.0
    assert data["section_g_nilgiri_diff_verifier"]["false_reject_rate"] == 0.0
