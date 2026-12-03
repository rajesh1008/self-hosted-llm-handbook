"""Lab R (Unit 32): Evaluation, judge calibration, and acceptance gates (Tier T0 CPU).

Executes all synthetic running-case simulations and deterministic verifier checks
for Saffron Ledger Services, Aldermoor Health Data GmbH, and Nilgiri Labs, and
writes deterministic machine-readable results to runs/ch32/summary.json.

Usage:
    PYTHONPATH=. python labs/ch32/run_ch32.py
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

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

SEED = 32001


def _build_binary_calibration_arrays(
    tp: int, fn: int, fp: int, tn: int
) -> tuple[List[int], List[int]]:
    human = [1] * (tp + fn) + [0] * (fp + tn)
    judge = [1] * tp + [0] * fn + [1] * fp + [0] * tn
    return human, judge


def section_a_judge_calibration() -> Dict[str, Any]:
    """Saffron Ledger: uncalibrated judge_v0 vs calibrated judge_v1 (Rogan-Gladen)."""
    # Uncalibrated judge_v0 on m = 200 human calibration labels (m1=150, m0=50):
    # q1 = 141/150 = 0.940, q0 = 22/50 = 0.440, Youden J = 0.380, VIF = 6.925
    h_v0, j_v0 = _build_binary_calibration_arrays(tp=141, fn=9, fp=28, tn=22)
    cal_v0 = compute_calibration_metrics(h_v0, j_v0)

    # Test set n = 1,000 for defective candidate drafter:v2.0 (true theta ~= 0.742)
    # Raw judge_v0 pass rate p_hat = 842/1000 = 0.842 (+10.0 pp upward mirage!)
    test_j_v0 = [1] * 842 + [0] * 158
    rg_v0 = rogan_gladen_estimate(
        raw_pass_rate=0.842,
        n_test=1000,
        sensitivity_q1=cal_v0.sensitivity_q1,
        specificity_q0=cal_v0.specificity_q0,
        m1_positives=cal_v0.m1_positives,
        m0_negatives=cal_v0.m0_negatives,
        alpha=0.05,
    )
    rg_v0_boot = rogan_gladen_bootstrap_ci(
        test_j_v0, h_v0, j_v0, n_resamples=3000, alpha=0.05, seed=SEED
    )

    # Calibrated hybrid CoT judge_v1 on m = 300 stratified human labels (m1=210, m0=90):
    # q1 = 200/210 = 0.9524, q0 = 82/90 = 0.9111, Youden J = 0.8635, VIF = 1.341
    h_v1, j_v1 = _build_binary_calibration_arrays(tp=200, fn=10, fp=8, tn=82)
    cal_v1 = compute_calibration_metrics(h_v1, j_v1)

    # Test set n = 1,000 for improved drafter:v2.1 (raw pass = 823/1000 = 0.823)
    # True theta ~= (0.823 + 0.9111 - 1) / 0.8635 = 0.8502 (85.0%)
    test_j_v1 = [1] * 823 + [0] * 177
    rg_v1 = rogan_gladen_estimate(
        raw_pass_rate=0.823,
        n_test=1000,
        sensitivity_q1=cal_v1.sensitivity_q1,
        specificity_q0=cal_v1.specificity_q0,
        m1_positives=cal_v1.m1_positives,
        m0_negatives=cal_v1.m0_negatives,
        alpha=0.05,
    )
    rg_v1_boot = rogan_gladen_bootstrap_ci(
        test_j_v1, h_v1, j_v1, n_resamples=3000, alpha=0.05, seed=SEED + 1
    )

    # Calibration-floor curve: how total SE behaves as n_test grows from 200 to 20,000
    n_sweep = [200, 500, 1000, 2500, 5000, 10000, 20000]
    floor_v0 = []
    floor_v1 = []
    for n_t in n_sweep:
        e0 = rogan_gladen_estimate(
            0.842, n_t, cal_v0.sensitivity_q1, cal_v0.specificity_q0, 150, 50
        )
        e1 = rogan_gladen_estimate(
            0.823, n_t, cal_v1.sensitivity_q1, cal_v1.specificity_q0, 210, 90
        )
        floor_v0.append(
            {
                "n_test": n_t,
                "se_total": round(e0.se_total, 5),
                "se_test": round(e0.se_test_component, 5),
                "se_cal": round(e0.se_calibration_component, 5),
                "cal_var_share": round(e0.calibration_variance_share, 4),
                "ci_half_width": round(1.959964 * e0.se_total, 5),
            }
        )
        floor_v1.append(
            {
                "n_test": n_t,
                "se_total": round(e1.se_total, 5),
                "se_test": round(e1.se_test_component, 5),
                "se_cal": round(e1.se_calibration_component, 5),
                "cal_var_share": round(e1.calibration_variance_share, 4),
                "ci_half_width": round(1.959964 * e1.se_total, 5),
            }
        )

    return {
        "judge_v0_calibration": cal_v0.to_dict(),
        "judge_v0_rogan_gladen": rg_v0.to_dict(),
        "judge_v0_bootstrap": rg_v0_boot,
        "judge_v1_calibration": cal_v1.to_dict(),
        "judge_v1_rogan_gladen": rg_v1.to_dict(),
        "judge_v1_bootstrap": rg_v1_boot,
        "calibration_floor_sweep_v0": floor_v0,
        "calibration_floor_sweep_v1": floor_v1,
    }


def section_b_bias_diagnostics() -> Dict[str, Any]:
    """Position bias (A/B swap), verbosity bias, self-preference, and rubric drift."""
    # 400 pairwise comparisons in forward (A, B) and swapped (B, A) order:
    # judge_v0: 148 consistent A ('first','second'), 116 consistent B ('second','first'),
    # 18 consistent ties ('tie','tie'), 94 primacy flips ('first','first'),
    # 14 recency flips ('second','second'), 10 tie-mismatch ('first','tie')
    fwd_v0 = (
        ["first"] * 148
        + ["second"] * 116
        + ["tie"] * 18
        + ["first"] * 94
        + ["second"] * 14
        + ["first"] * 10
    )
    swp_v0 = (
        ["second"] * 148
        + ["first"] * 116
        + ["tie"] * 18
        + ["first"] * 94
        + ["second"] * 14
        + ["tie"] * 10
    )
    pos_v0 = detect_position_bias(fwd_v0, swp_v0)

    # judge_v1 (CoT rubric decomposition + neutral slot framing):
    # 184 consistent A, 168 consistent B, 34 consistent tie, 6 ('first','first'),
    # 5 ('second','second'), 3 ('first','tie') -> 14/400 = 3.5% flip rate
    fwd_v1 = (
        ["first"] * 184
        + ["second"] * 168
        + ["tie"] * 34
        + ["first"] * 6
        + ["second"] * 5
        + ["first"] * 3
    )
    swp_v1 = (
        ["second"] * 184
        + ["first"] * 168
        + ["tie"] * 34
        + ["first"] * 6
        + ["second"] * 5
        + ["tie"] * 3
    )
    pos_v1 = detect_position_bias(fwd_v1, swp_v1)

    # Verbosity bias dataset (200 calibration emails with synthetic token lengths)
    rng = random.Random(SEED + 10)
    # For judge_v0: false positives are systematically longer (~470 tokens) than true negatives (~260 tokens)
    tok_v0: List[int] = []
    hum_v0: List[int] = []
    jud_v0: List[int] = []
    # 141 TP (~345 tok), 9 FN (~210 tok), 28 FP (~485 tok), 22 TN (~255 tok)
    for count, h, j, mu, sd in [
        (141, 1, 1, 345, 55),
        (9, 1, 0, 210, 35),
        (28, 0, 1, 485, 65),
        (22, 0, 0, 255, 45),
    ]:
        for _ in range(count):
            tok_v0.append(max(90, int(round(rng.gauss(mu, sd)))))
            hum_v0.append(h)
            jud_v0.append(j)
    # 120 controlled length-perturbation pairs (concise correct vs padded +140 tok wrong)
    override_v0 = [1] * 86 + [0] * 34  # 71.7% override
    verb_v0 = detect_verbosity_bias(tok_v0, hum_v0, jud_v0, override_v0)

    # For judge_v1 (300 calibration emails): length is orthogonal to judge errors
    tok_v1: List[int] = []
    hum_v1: List[int] = []
    jud_v1: List[int] = []
    for count, h, j, mu, sd in [
        (200, 1, 1, 330, 50),
        (10, 1, 0, 330, 50),
        (8, 0, 1, 330, 50),
        (82, 0, 0, 330, 50),
    ]:
        for _ in range(count):
            tok_v1.append(max(90, int(round(rng.gauss(mu, sd)))))
            hum_v1.append(h)
            jud_v1.append(j)
    override_v1 = [1] * 7 + [0] * 113  # 5.8% override
    verb_v1 = detect_verbosity_bias(tok_v1, hum_v1, jud_v1, override_v1)

    # Self-preference check: Gemma judge grading Gemma vs gpt-oss/frontier outputs
    # Own family (100 items): 72 true pass, 28 true fail; judge passes 70 TP + 11 FP -> mean error = +0.09
    # Other family (100 items): 72 true pass, 28 true fail; judge passes 68 TP + 3 FP -> mean error = -0.01
    sp_fams = ["gemma"] * 100 + ["other"] * 100
    sp_hum = [1] * 72 + [0] * 28 + [1] * 72 + [0] * 28
    sp_jud = [1] * 70 + [0] * 2 + [1] * 11 + [0] * 17 + [1] * 68 + [0] * 4 + [1] * 3 + [0] * 25
    self_pref = detect_self_preference("gemma", sp_fams, sp_hum, sp_jud)

    # Rubric drift check on 100-item canary set after minor judge prompt edit
    canary_h, canary_base = _build_binary_calibration_arrays(tp=67, fn=3, fp=3, tn=27)
    # Prompt tweak drops specificity from 27/30 (0.90) to 23/30 (0.767) -> drift detected
    _, canary_curr = _build_binary_calibration_arrays(tp=68, fn=2, fp=7, tn=23)
    drift = detect_rubric_drift(canary_h, canary_base, canary_curr, max_operating_shift=0.03)

    return {
        "position_bias_v0": pos_v0.to_dict(),
        "position_bias_v1": pos_v1.to_dict(),
        "verbosity_bias_v0": verb_v0.to_dict(),
        "verbosity_bias_v1": verb_v1.to_dict(),
        "self_preference_audit": self_pref.to_dict(),
        "rubric_drift_canary": drift.to_dict(),
    }


def section_c_hybrid_verifiers() -> Dict[str, Any]:
    """Tier-1 deterministic verifiers + 3-tier hybrid evaluation pipeline accounting."""
    schema_v = SchemaVerifier(
        required_fields={
            "invoice_id": str,
            "due_date": str,
            "tax_category": str,
            "confidence_pct": int,
            "total_amount": float,
        },
        numeric_bounds={"confidence_pct": (0, 100), "total_amount": (0.01, 1e9)},
        regex_patterns={
            "invoice_id": r"^SL-202[67]-[0-9]{5}$",
            "due_date": r"^202[67]-[0-9]{2}-[0-9]{2}$",
        },
        enum_values={"tax_category": ("gst", "income_tax", "tds", "audit")},
    )
    arith_v = ArithmeticConsistencyVerifier()

    # Demonstrate real pass & real catches
    valid_json = json.dumps(
        {
            "invoice_id": "SL-2027-04182",
            "due_date": "2027-03-31",
            "tax_category": "gst",
            "confidence_pct": 94,
            "total_amount": 118000.0,
        }
    )
    bad_json = json.dumps(
        {
            "invoice_id": "SL-2027-0418X",
            "due_date": "31-03-2027",
            "tax_category": "vat",
            "confidence_pct": 105,
            "total_amount": -5.0,
        }
    )
    src_rec = {
        "invoice_id": "SL-2027-04182",
        "due_date": "2027-03-31",
        "subtotal": 100000.0,
        "tax_rate": 0.18,
        "line_items": [62500.0, 37500.0],
        "forbidden_phrases": ("penalty waived", "guaranteed refund"),
    }
    good_email = (
        "Dear Client, please settle invoice SL-2027-04182 for INR 118,000.00 "
        "(subtotal INR 100,000.00 plus 18% GST) on or before 2027-03-31."
    )
    bad_email = (
        "Dear Client, please settle invoice SL-2027-04189 for INR 115,000.00 "
        "on or before 2027-03-31. We confirm your penalty waived."
    )

    # 3-tier pipeline accounting on 1,000 Saffron email drafts:
    # 58 fail Tier-1 deterministic verifier immediately (0 judge cost, 0 human cost)
    # 942 reach Tier-2 dual-order calibrated judge_v1:
    #   - 33 have forward/swapped order disagreement -> escalated to Tier-3 human (21 pass, 12 fail)
    #   - 85 are high-risk Stratum 4 (compliance escalation) with mandatory human review (71 pass, 14 fail)
    #   - 824 resolved cleanly by Tier-2 judge (758 pass, 66 fail)
    # Total final pass = 21 + 71 + 758 = 850 / 1000 = 85.0%
    t1 = [0] * 58 + [1] * 942
    t2_fwd: List[int] = [0] * 58
    t2_swp: List[int] = [0] * 58
    t3_hum: List[Optional[int]] = [None] * 58

    # 33 disagreements (21 human pass, 12 human fail)
    for idx in range(33):
        t2_fwd.append(1 if idx % 2 == 0 else 0)
        t2_swp.append(0 if idx % 2 == 0 else 1)
        t3_hum.append(1 if idx < 21 else 0)
    # 85 mandatory high-risk reviews (71 human pass, 14 human fail)
    for idx in range(85):
        t2_fwd.append(1 if idx < 73 else 0)
        t2_swp.append(1 if idx < 73 else 0)
        t3_hum.append(1 if idx < 71 else 0)
    # 824 clean Tier-2 resolutions (758 pass, 66 fail)
    for idx in range(824):
        v = 1 if idx < 758 else 0
        t2_fwd.append(v)
        t2_swp.append(v)
        t3_hum.append(None)

    pipeline = run_hybrid_gate_accounting(
        t1,
        t2_fwd,
        t2_swp,
        t3_hum,
        cost_tier1_usd=0.00001,
        cost_tier2_pair_usd=0.004,
        cost_tier3_human_usd=5.00,
    )

    return {
        "schema_valid_example": schema_v.verify(valid_json).to_dict(),
        "schema_invalid_example": schema_v.verify(bad_json).to_dict(),
        "arithmetic_valid_example": arith_v.verify_invoice_email(good_email, src_rec).to_dict(),
        "arithmetic_invalid_example": arith_v.verify_invoice_email(bad_email, src_rec).to_dict(),
        "hybrid_pipeline_1000_emails": pipeline.to_dict(),
    }


def section_d_non_inferiority_and_power() -> Dict[str, Any]:
    """Paired McNemar, bootstrap, non-inferiority gate, and sample-size comparison."""
    # D1: Underpowered 150-email pilot (n11=121, n10=7, n01=6, n00=16)
    # Base=128/150 (85.33%), Cand=127/150 (84.67%), diff=-0.67 pp, McNemar p=1.00
    base_150 = [1] * 121 + [1] * 7 + [0] * 6 + [0] * 16
    cand_150 = [1] * 121 + [0] * 7 + [1] * 6 + [0] * 16
    mc_150 = mcnemar_test(base_150, cand_150)
    ni_150 = non_inferiority_test(
        base_150, cand_150, margin_delta=0.020, alpha_one_sided=0.05, n_resamples=6000, seed=SEED
    )

    # D2: Full 1,000-email paired golden set for drafter:v2.1 vs incumbent mid-tier API
    # n11=818, n10=36, n01=32, n00=114 -> Base=85.4%, Cand=85.0%, diff=-0.40 pp, disc=68 (6.8%)
    base_1000 = [1] * 818 + [1] * 36 + [0] * 32 + [0] * 114
    cand_1000 = [1] * 818 + [0] * 36 + [1] * 32 + [0] * 114
    mc_1000 = mcnemar_test(base_1000, cand_1000)
    ni_1000 = non_inferiority_test(
        base_1000, cand_1000, margin_delta=0.020, alpha_one_sided=0.05, n_resamples=6000, seed=SEED + 2
    )

    # D3: Defective drafter:v2.0 (n11=724, n10=130, n01=18, n00=128 -> Base=85.4%, Cand=74.2%, diff=-11.2 pp)
    base_bad = [1] * 724 + [1] * 130 + [0] * 18 + [0] * 128
    cand_bad = [1] * 724 + [0] * 130 + [1] * 18 + [0] * 128
    mc_bad = mcnemar_test(base_bad, cand_bad)
    ni_bad = non_inferiority_test(
        base_bad, cand_bad, margin_delta=0.020, alpha_one_sided=0.05, n_resamples=6000, seed=SEED + 3
    )

    # D4: Framework 6 combined acceptance gate verdicts
    # Per-slice diffs for drafter:v2.1 (all within max_slice_regression=0.03)
    slice_diffs_v21 = {
        "routine_scheduling": +0.002,
        "tax_deadlines": -0.004,
        "billing_disputes": -0.009,
        "compliance_escalation": -0.017,
    }
    gate_v21 = evaluate_framework6_gate(
        workload="email_drafting",
        candidate_id="saffron/drafter:v2.1",
        baseline_id="mid-tier-api",
        judge_youden_j=0.8635,
        debiased_candidate_rate=0.8502,
        ni_result=ni_1000,
        slice_diffs=slice_diffs_v21,
        max_slice_regression=0.03,
        min_youden_j=0.70,
    )
    # Gate when judge_v0 (J=0.38) is submitted
    gate_bad_judge = evaluate_framework6_gate(
        workload="email_drafting",
        candidate_id="saffron/drafter:v2.0",
        baseline_id="mid-tier-api",
        judge_youden_j=0.380,
        debiased_candidate_rate=0.7421,
        ni_result=ni_bad,
        slice_diffs={
            "routine_scheduling": -0.050,
            "tax_deadlines": -0.110,
            "billing_disputes": -0.160,
            "compliance_escalation": -0.220,
        },
        max_slice_regression=0.03,
        min_youden_j=0.70,
    )
    # Gate when aggregate passes but compliance_escalation slice regresses by -4.5 pp
    gate_slice_fail = evaluate_framework6_gate(
        workload="email_drafting",
        candidate_id="saffron/drafter:v2.1-unpatched-slice",
        baseline_id="mid-tier-api",
        judge_youden_j=0.8635,
        debiased_candidate_rate=0.8502,
        ni_result=ni_1000,
        slice_diffs={
            "routine_scheduling": +0.009,
            "tax_deadlines": -0.004,
            "billing_disputes": -0.011,
            "compliance_escalation": -0.045,
        },
        max_slice_regression=0.03,
        min_youden_j=0.70,
    )

    # D5: Power / sample-size curve comparing paired (p_disc=0.068) vs unpaired (p_base=0.854)
    margins = [0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050]
    power_curve = []
    for d in margins:
        n_paired_zero = required_paired_sample_size(
            margin_delta=d, discordant_rate=0.068, expected_diff=0.0, alpha_one_sided=0.05, power=0.80
        )
        n_unpaired_arm = required_unpaired_sample_size_per_arm(
            margin_delta=d, baseline_rate=0.854, expected_diff=0.0, alpha_one_sided=0.05, power=0.80
        )
        power_curve.append(
            {
                "margin_delta": d,
                "paired_n_80pct_power": n_paired_zero,
                "unpaired_per_arm_80pct_power": n_unpaired_arm,
                "unpaired_total_evals": 2 * n_unpaired_arm,
                "paired_savings_factor": round((2 * n_unpaired_arm) / n_paired_zero, 2),
            }
        )

    return {
        "pilot_150_mcnemar": mc_150.to_dict(),
        "pilot_150_non_inferiority": ni_150.to_dict(),
        "full_1000_mcnemar": mc_1000.to_dict(),
        "full_1000_non_inferiority": ni_1000.to_dict(),
        "defective_v20_mcnemar": mc_bad.to_dict(),
        "defective_v20_non_inferiority": ni_bad.to_dict(),
        "gate_v21_promote": gate_v21.to_dict(),
        "gate_v20_bad_judge": gate_bad_judge.to_dict(),
        "gate_slice_regression": gate_slice_fail.to_dict(),
        "sample_size_power_curve": power_curve,
    }


def section_e_neyman_stratification() -> Dict[str, Any]:
    """Saffron Ledger: Neyman vs cost-weighted vs SRS human-review allocation (N=1,000, B=200)."""
    strata = [
        StratumSpec("routine_scheduling", population_size=420, expected_pass_rate=0.97, review_cost_usd=2.50),
        StratumSpec("tax_deadlines", population_size=280, expected_pass_rate=0.86, review_cost_usd=5.00),
        StratumSpec("billing_disputes", population_size=180, expected_pass_rate=0.72, review_cost_usd=8.00),
        StratumSpec("compliance_escalation", population_size=120, expected_pass_rate=0.65, review_cost_usd=15.00),
    ]
    neyman_eq = neyman_allocation(strata, total_sample_budget=200, min_per_stratum=10, cost_weighted=False)
    neyman_cost = neyman_allocation(strata, total_sample_budget=200, min_per_stratum=10, cost_weighted=True)

    # Also test budget=200 with mandatory 100% review of Stratum 4 (compliance_escalation)
    strata_mand = [
        StratumSpec("routine_scheduling", 420, 0.97, 2.50, False),
        StratumSpec("tax_deadlines", 280, 0.86, 5.00, False),
        StratumSpec("billing_disputes", 180, 0.72, 8.00, False),
        StratumSpec("compliance_escalation", 120, 0.65, 15.00, True),
    ]
    neyman_mand = neyman_allocation(strata_mand, total_sample_budget=250, min_per_stratum=10, cost_weighted=False)

    return {
        "neyman_equal_cost_B200": neyman_eq.to_dict(),
        "neyman_cost_weighted_B200": neyman_cost.to_dict(),
        "neyman_mandatory_high_risk_B250": neyman_mand.to_dict(),
    }


def section_f_aldermoor_clinical() -> Dict[str, Any]:
    """Aldermoor Health Data GmbH: mandatory clinician adjudication & Clopper-Pearson bounds."""
    n_grid = [50, 100, 200, 300, 500, 600]
    zero_error_bounds = [
        {
            "n_reviewed": n,
            "clopper_pearson_95_upper": round(clopper_pearson_upper_bound(0, n, alpha=0.05), 5),
            "rule_of_three_approx": round(3.0 / n, 5),
            "clinician_cost_eur": round(n * 12.0, 2),
        }
        for n in n_grid
    ]
    n_for_1pct = zero_error_sample_size(0.01, alpha=0.05)   # 299
    n_for_05pct = zero_error_sample_size(0.005, alpha=0.05)  # 598

    # Aldermoor clinical review of 300 discharge summaries (100% of 60 high-risk oncology/anticoag + 240 standard)
    # Suppose candidate gpt-oss-120b achieves 0 critical errors in 300 reviews -> 95% upper bound = 0.994% <= 1.0%
    cp_0_300 = clopper_pearson_upper_bound(0, 300, alpha=0.05)
    # Contrast: if 1 critical allergy omission occurs in 300 reviews -> 95% upper bound = 1.573% > 1.0% -> REJECT!
    cp_1_300 = clopper_pearson_upper_bound(1, 300, alpha=0.05)

    # Paired clinician acceptance on 300 summaries (baseline 285/300=95.0%, candidate 284/300=94.67%, n10=5, n01=4)
    base_clin = [1] * 280 + [1] * 5 + [0] * 4 + [0] * 11
    cand_clin = [1] * 280 + [0] * 5 + [1] * 4 + [0] * 11
    ni_clin = non_inferiority_test(
        base_clin, cand_clin, margin_delta=0.025, alpha_one_sided=0.05, n_resamples=4000, seed=SEED + 20
    )
    gate_pass = evaluate_framework6_gate(
        workload="airgapped_records_summarisation",
        candidate_id="gpt-oss-120b-mxfp4-v1",
        baseline_id="clinician-baseline-protocol",
        judge_youden_j=1.0,  # Direct human clinician adjudication (no uncalibrated LLM sign-off)
        debiased_candidate_rate=284 / 300,
        ni_result=ni_clin,
        slice_diffs={"oncology_anticoag": 0.0, "general_ward": -0.0042},
        max_slice_regression=0.02,
        min_youden_j=0.70,
        critical_errors_observed=0,
        critical_items_reviewed=300,
        max_critical_error_upper=0.010,
    )
    gate_fail_1err = evaluate_framework6_gate(
        workload="airgapped_records_summarisation",
        candidate_id="gpt-oss-120b-mxfp4-bad-prompt",
        baseline_id="clinician-baseline-protocol",
        judge_youden_j=1.0,
        debiased_candidate_rate=284 / 300,
        ni_result=ni_clin,
        slice_diffs={"oncology_anticoag": -0.0167, "general_ward": 0.0},
        max_slice_regression=0.02,
        min_youden_j=0.70,
        critical_errors_observed=1,
        critical_items_reviewed=300,
        max_critical_error_upper=0.010,
    )

    return {
        "zero_error_bounds_table": zero_error_bounds,
        "required_n_for_1pct_upper_95ci": n_for_1pct,
        "required_n_for_05pct_upper_95ci": n_for_05pct,
        "clopper_pearson_0_of_300": round(cp_0_300, 5),
        "clopper_pearson_1_of_300": round(cp_1_300, 5),
        "aldermoor_gate_0_errors": gate_pass.to_dict(),
        "aldermoor_gate_1_error_rejected": gate_fail_1err.to_dict(),
    }


def section_g_nilgiri_diff_verifier() -> Dict[str, Any]:
    """Nilgiri Labs: deterministic diff-test verifier over 20 synthetic PR summaries."""
    verifier = DiffPatchVerifier()
    sample_diff = """diff --git a/src/stream_parser.py b/src/stream_parser.py
--- a/src/stream_parser.py
+++ b/src/stream_parser.py
@@ -12,6 +12,9 @@ class StreamDecoder:
-    def decode_chunk(self, raw):
-        return raw.decode("utf-8")
+    def decode_chunk(self, raw):
+        return self._inc.decode(raw, final=False)
+
+    def flush(self):
+        return self._inc.decode(b"", final=True)
diff --git a/tests/test_stream.py b/tests/test_stream.py
--- a/tests/test_stream.py
+++ b/tests/test_stream.py
@@ -1,2 +1,4 @@
+def test_tamil_split_bytes():
+    assert True
"""
    t0 = time.perf_counter()
    # Build 20 test cases: 12 clean, 8 defective across 5 deterministic failure classes
    cases = [
        # 12 clean summaries
        *[
            (
                {
                    "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                    "added_lines": 7,
                    "removed_lines": 2,
                    "symbols_touched": ["decode_chunk", "flush", "test_tamil_split_bytes"],
                    "claims_tests_pass": True,
                },
                0,
                "clean",
            )
            for _ in range(12)
        ],
        # 2 hallucinated file
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py", "src/vpn_client.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["decode_chunk"],
                "claims_tests_pass": True,
            },
            0,
            "hallucinated_file",
        ),
        (
            {
                "files_changed": ["src/stream_parser.py", "src/utf8_helper.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["flush"],
                "claims_tests_pass": True,
            },
            0,
            "hallucinated_and_omitted_file",
        ),
        # 2 line-count mismatch
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 12,
                "removed_lines": 2,
                "symbols_touched": ["decode_chunk"],
                "claims_tests_pass": True,
            },
            0,
            "added_lines_mismatch",
        ),
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 7,
                "removed_lines": 0,
                "symbols_touched": ["decode_chunk"],
                "claims_tests_pass": True,
            },
            0,
            "removed_lines_mismatch",
        ),
        # 2 hallucinated symbols
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["decode_chunk", "reset_buffer"],
                "claims_tests_pass": True,
            },
            0,
            "hallucinated_symbol",
        ),
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["parse_sse_frame"],
                "claims_tests_pass": True,
            },
            0,
            "hallucinated_symbol_2",
        ),
        # 2 false "tests pass" claims when pytest exited non-zero
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["decode_chunk", "flush"],
                "claims_tests_pass": True,
            },
            1,
            "false_test_pass_exit_1",
        ),
        (
            {
                "files_changed": ["src/stream_parser.py", "tests/test_stream.py"],
                "added_lines": 7,
                "removed_lines": 2,
                "symbols_touched": ["decode_chunk"],
                "claims_tests_pass": True,
            },
            2,
            "false_test_pass_exit_2",
        ),
    ]

    passed_count = 0
    caught_defects = 0
    defect_details: List[Dict[str, Any]] = []
    for summary_payload, exit_code, label in cases:
        res = verifier.verify_summary(sample_diff, summary_payload, test_exit_code=exit_code)
        if res.passed:
            passed_count += 1
        else:
            caught_defects += 1
            defect_details.append({"case": label, "failures": list(res.failures)})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "n_pr_cases": len(cases),
        "clean_passed": passed_count,
        "defective_caught": caught_defects,
        "defect_capture_rate": caught_defects / 8.0,
        "false_reject_rate": (12 - passed_count) / 12.0,
        "total_runtime_ms": round(elapsed_ms, 3),
        "marginal_llm_judge_cost_usd": 0.0,
        "defect_breakdown": defect_details,
    }


def run_all() -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "unit": 32,
        "lab_id": "Lab R (Unit 32: Judges, humans and acceptance tests)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "seed": SEED,
        "synthetic_disclaimer": (
            "All company names, people, workloads, and counts are synthetic/fictional "
            "case models generated deterministically on CPU."
        ),
        "section_a_calibration": section_a_judge_calibration(),
        "section_b_bias_diagnostics": section_b_bias_diagnostics(),
        "section_c_hybrid_verifiers": section_c_hybrid_verifiers(),
        "section_d_non_inferiority": section_d_non_inferiority_and_power(),
        "section_e_neyman_stratification": section_e_neyman_stratification(),
        "section_f_aldermoor_clinical": section_f_aldermoor_clinical(),
        "section_g_nilgiri_diff_verifier": section_g_nilgiri_diff_verifier(),
    }
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "runs" / "ch32"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    summary = run_all()
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    # Print concise key metrics for stdout verification
    a = summary["section_a_calibration"]
    d = summary["section_d_non_inferiority"]
    e = summary["section_e_neyman_stratification"]
    f = summary["section_f_aldermoor_clinical"]
    g = summary["section_g_nilgiri_diff_verifier"]
    print(
        f"judge_v0: q1={a['judge_v0_calibration']['sensitivity_q1']:.3f}, "
        f"q0={a['judge_v0_calibration']['specificity_q0']:.3f}, "
        f"J={a['judge_v0_calibration']['youden_j']:.3f}, "
        f"raw={a['judge_v0_rogan_gladen']['raw_pass_rate']:.3f} -> "
        f"RG={a['judge_v0_rogan_gladen']['theta_hat']:.4f} "
        f"(CI [{a['judge_v0_rogan_gladen']['ci_lower']:.4f}, {a['judge_v0_rogan_gladen']['ci_upper']:.4f}])"
    )
    print(
        f"judge_v1: q1={a['judge_v1_calibration']['sensitivity_q1']:.4f}, "
        f"q0={a['judge_v1_calibration']['specificity_q0']:.4f}, "
        f"J={a['judge_v1_calibration']['youden_j']:.4f}, "
        f"raw={a['judge_v1_rogan_gladen']['raw_pass_rate']:.3f} -> "
        f"RG={a['judge_v1_rogan_gladen']['theta_hat']:.4f} "
        f"(CI [{a['judge_v1_rogan_gladen']['ci_lower']:.4f}, {a['judge_v1_rogan_gladen']['ci_upper']:.4f}])"
    )
    print(
        f"NI pilot 150: diff={d['pilot_150_non_inferiority']['observed_diff']:+.4f}, "
        f"McNemar p={d['pilot_150_mcnemar']['exact_two_sided_p']:.4f}, "
        f"lower={d['pilot_150_non_inferiority']['analytic_one_sided_lower']:+.4f}, "
        f"decision={d['pilot_150_non_inferiority']['decision']}, "
        f"trap={d['pilot_150_non_inferiority']['underpowered_equivalence_trap']}"
    )
    print(
        f"NI full 1000: diff={d['full_1000_non_inferiority']['observed_diff']:+.4f}, "
        f"McNemar p={d['full_1000_mcnemar']['exact_two_sided_p']:.4f}, "
        f"lower_a={d['full_1000_non_inferiority']['analytic_one_sided_lower']:+.4f}, "
        f"lower_b={d['full_1000_non_inferiority']['bootstrap_one_sided_lower']:+.4f}, "
        f"decision={d['full_1000_non_inferiority']['decision']}"
    )
    print(
        f"Neyman B=200: alloc={e['neyman_equal_cost_B200']['allocations']}, "
        f"VR vs SRS={e['neyman_equal_cost_B200']['variance_reduction_vs_srs_pct']:.2f}%"
    )
    print(
        f"Aldermoor 0/300 CP95={f['clopper_pearson_0_of_300']:.5f}, "
        f"1/300 CP95={f['clopper_pearson_1_of_300']:.5f}, "
        f"n(1%)={f['required_n_for_1pct_upper_95ci']}"
    )
    print(
        f"Nilgiri diff verifier: {g['defective_caught']}/8 defects caught, "
        f"{g['clean_passed']}/12 clean passed"
    )


if __name__ == "__main__":
    main()
