"""Unit 69 (Consolidated §18.8 — Measuring the Split) pytest verification suite.

Covers:
  1. Telemetry accounting invariants (terminal shares sum to 1, invocation shares >= terminal
     shares, sunk cascade cost tracking, weighted quantiles, transition matrix row-stochasticity).
  2. CDCA closed-form math and edge cases (zero accuracy -> inf, error-inclusive CDCA).
  3. Paired bootstrap confidence intervals (zero variance on identical policies, variance
     reduction vs unpaired, non-inferiority PASS/FAIL boundary, fixed overhead deduction).
  4. Counterfactual Off-Policy Evaluation (DM, IPS, SNIPS, DR, Clipped-DR, Kish N_eff,
     positivity violation counting, EXACT double-robustness verification under both biased DM
     and misspecified propensities, minimum exploration rate formula).
  5. 'The Escalation That Hurt' mathematical identities and regression detector verdicts
     (template mismatch, critical timeout threshold lambda_to*, timeout drop, negative ROI,
     healthy cascade, ECE calibration metric).
  6. Blueprint §14 #9 closed-form worked example, Saffron Ledger 7-workload fleet split,
     Nilgiri Labs scorecard, Aldermoor strict w_F = 0 invariant, and summary.json verification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from shlh.splitmeas import (
    TIERS,
    TERMINAL_STATES,
    RequestTrace,
    LoggedExplorationEvent,
    EscalationCounterfactualRecord,
    weighted_quantile,
    compute_cdca,
    compute_transition_matrix,
    compute_split_metrics,
    paired_bootstrap_split_comparison,
    kish_effective_sample_size,
    evaluate_policy_ope,
    generate_epsilon_greedy_cascade_log,
    sweep_routing_thresholds,
    minimum_exploration_rate_for_ci_width,
    critical_timeout_rate,
    analytic_escalation_accuracy_delta,
    expected_calibration_error,
    diagnose_escalation_regression,
    simulate_saffron_escalation_that_hurt,
    blueprint_worked_example_9,
    evaluate_saffron_fleet_split,
    evaluate_nilgiri_monthly_scorecard,
    evaluate_aldermoor_airgap_scorecard,
)


REPO_CODE_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON_PATH = REPO_CODE_ROOT / "runs" / "ch69" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Telemetry, Transition Matrix & CDCA Mathematical Tests
# ---------------------------------------------------------------------------

def test_request_trace_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown entry_tier"):
        RequestTrace(1, "w", "T9", "T1", ("T1",), 1.0, 0.01, 0.0, 100.0, False, 100, 50, 1.0)
    with pytest.raises(ValueError, match="Unknown terminal_tier"):
        RequestTrace(1, "w", "T1", "BAD", ("T1",), 1.0, 0.01, 0.0, 100.0, False, 100, 50, 1.0)
    with pytest.raises(ValueError, match="hops must be non-empty"):
        RequestTrace(1, "w", "T1", "T1", (), 1.0, 0.01, 0.0, 100.0, False, 100, 50, 1.0)
    with pytest.raises(ValueError, match="correct must lie"):
        RequestTrace(1, "w", "T1", "T1", ("T1",), 1.5, 0.01, 0.0, 100.0, False, 100, 50, 1.0)
    with pytest.raises(ValueError, match="Costs must be non-negative"):
        RequestTrace(1, "w", "T1", "T1", ("T1",), 1.0, -0.01, 0.0, 100.0, False, 100, 50, 1.0)


def test_compute_cdca_exact_and_zero_accuracy_boundary() -> None:
    cdca_s, cdca_f = compute_cdca(mean_serve_cost_usd=0.01, blended_accuracy=0.95, mean_error_cost_usd=0.15)
    assert math.isclose(cdca_s, 0.01 / 0.95, rel_tol=1e-9)
    assert math.isclose(cdca_f, (0.01 + 0.15) / 0.95, rel_tol=1e-9)

    inf_s, inf_f = compute_cdca(mean_serve_cost_usd=0.01, blended_accuracy=0.0, mean_error_cost_usd=0.50)
    assert math.isinf(inf_s) and math.isinf(inf_f)


def test_terminal_vs_invocation_shares_and_sunk_cost_accounting() -> None:
    traces = [
        # 60% T1 direct
        RequestTrace(1, "triage", "T1", "T1", ("T1",), 1.0, 0.001, 0.000, 200.0, False, 1000, 200, 3.0, weight=60.0),
        # 30% T1 -> T2 cascade (T1 cost 0.001 is sunk!)
        RequestTrace(2, "triage", "T1", "T2", ("T1", "T2"), 1.0, 0.005, 0.001, 700.0, False, 1000, 200, 3.0, weight=30.0),
        # 10% T1 -> T2 -> TF 3-hop cascade (T1+T2 cost 0.005 is sunk!)
        RequestTrace(3, "triage", "T1", "TF", ("T1", "T2", "TF"), 0.0, 0.055, 0.005, 2200.0, False, 1000, 200, 3.0, weight=10.0),
    ]
    m = compute_split_metrics(traces, name="cascade_check")

    # Terminal shares sum strictly to 1.0
    assert math.isclose(sum(m.terminal_shares.values()), 1.0, abs_tol=1e-12)
    assert math.isclose(m.terminal_shares["T1"], 0.60, abs_tol=1e-9)
    assert math.isclose(m.terminal_shares["T2"], 0.30, abs_tol=1e-9)
    assert math.isclose(m.terminal_shares["TF"], 0.10, abs_tol=1e-9)

    # Invocation shares >= terminal shares and sum to 1.50 (1.0 T1 + 0.4 T2 + 0.1 TF)
    assert math.isclose(m.invocation_shares["T1"], 1.00, abs_tol=1e-9)
    assert math.isclose(m.invocation_shares["T2"], 0.40, abs_tol=1e-9)
    assert math.isclose(m.invocation_shares["TF"], 0.10, abs_tol=1e-9)
    assert math.isclose(sum(m.invocation_shares.values()), 1.50, abs_tol=1e-9)

    # Blended accuracy = 0.90; mean serve = 0.6*0.001 + 0.3*0.005 + 0.1*0.055 = 0.0076
    assert math.isclose(m.blended_accuracy, 0.90, abs_tol=1e-9)
    assert math.isclose(m.mean_serve_cost_usd, 0.0076, abs_tol=1e-9)
    # Mean sunk = 0.3*0.001 + 0.1*0.005 = 0.0008
    assert math.isclose(m.mean_sunk_cascade_cost_usd, 0.0008, abs_tol=1e-9)
    assert math.isclose(m.cdca_serve_usd, 0.0076 / 0.90, rel_tol=1e-9)
    assert math.isclose(m.transition_matrix.overall_escalation_rate, 0.40, abs_tol=1e-9)


def test_transition_matrix_rows_are_stochastic() -> None:
    traces = [
        RequestTrace(1, "w", "T1", "T1", ("T1",), 1.0, 0.001, 0.0, 200.0, False, 500, 100, 1.0, weight=70.0),
        RequestTrace(2, "w", "T1", "T2", ("T1", "T2"), 1.0, 0.004, 0.001, 600.0, False, 500, 100, 1.0, weight=20.0),
        RequestTrace(3, "w", "T1", "TIMEOUT", ("T1", "T2"), 0.0, 0.004, 0.004, 2500.0, True, 500, 100, 1.0, weight=10.0),
        RequestTrace(4, "w", "TF", "TF", ("TF",), 1.0, 0.080, 0.0, 1500.0, False, 500, 100, 1.0, weight=25.0),
    ]
    tm = compute_transition_matrix(traces)
    # Row 0 (T1) sums to 1.0; Row 3 (TF) sums to 1.0; unused rows sum to 0.0
    assert math.isclose(sum(tm.probabilities[0]), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(tm.probabilities[3]), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(tm.probabilities[1]), 0.0, abs_tol=1e-12)
    assert math.isclose(tm.timeout_rate, 10.0 / 125.0, abs_tol=1e-9)


def test_weighted_quantile_exactness() -> None:
    vals = np.array([100.0, 500.0, 2000.0])
    w = np.array([0.80, 0.15, 0.05])
    assert weighted_quantile(vals, w, 0.50) == 100.0
    assert weighted_quantile(vals, w, 0.90) == 500.0
    assert weighted_quantile(vals, w, 0.99) == 2000.0
    with pytest.raises(ValueError):
        weighted_quantile(vals, w, 1.5)


# ---------------------------------------------------------------------------
# 2. Paired Bootstrap Confidence Interval Tests
# ---------------------------------------------------------------------------

def test_paired_bootstrap_identical_policies_give_zero_delta() -> None:
    traces = [
        RequestTrace(i, "w", "T1", "T1", ("T1",), 1.0 if i % 10 != 0 else 0.0, 0.002, 0.0, 300.0 + i, False, 500, 100, 2.0, weight=10.0)
        for i in range(100)
    ]
    comp = paired_bootstrap_split_comparison(traces, traces, n_resamples=200, seed=42)
    assert comp.delta_accuracy.estimate == 0.0
    assert comp.delta_accuracy.ci_low == 0.0 and comp.delta_accuracy.ci_high == 0.0
    assert comp.monthly_serve_savings_usd.estimate == 0.0
    assert comp.non_inferiority_pass is True


def test_paired_bootstrap_detects_non_inferiority_failure_and_fixed_overhead() -> None:
    rng = np.random.default_rng(7)
    cand, base = [], []
    for i in range(400):
        # Candidate is cheaper ($0.01 vs $0.10) but drops accuracy by ~5 pp (90% vs 95%)
        u = rng.random()
        y_b = 1.0 if u < 0.95 else 0.0
        y_c = 1.0 if u < 0.90 else 0.0
        cand.append(RequestTrace(i, "w", "T1", "T1", ("T1",), y_c, 0.01, 0.0, 300.0, False, 1000, 200, 1.0, weight=100.0))
        base.append(RequestTrace(i, "w", "TF", "TF", ("TF",), y_b, 0.10, 0.0, 1200.0, False, 1000, 200, 1.0, weight=100.0))

    comp = paired_bootstrap_split_comparison(
        cand,
        base,
        n_resamples=300,
        non_inferiority_margin=0.005,
        seed=99,
        fixed_overhead_delta_monthly_usd=1000.0,
    )
    assert comp.non_inferiority_pass is False
    assert comp.delta_accuracy.estimate < -0.02
    # Variable savings = 40,000 * ($0.10 - $0.01) = $3,600; minus $1,000 fixed overhead = $2,600
    assert math.isclose(comp.monthly_serve_savings_usd.estimate, 2600.0, abs_tol=1e-6)


def test_paired_bootstrap_rejects_mismatched_lengths_or_weights() -> None:
    t1 = [RequestTrace(0, "w", "T1", "T1", ("T1",), 1.0, 0.01, 0.0, 100.0, False, 100, 50, 1.0, weight=1.0)]
    t2 = [RequestTrace(0, "w", "T1", "T1", ("T1",), 1.0, 0.01, 0.0, 100.0, False, 100, 50, 1.0, weight=2.0)]
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_split_comparison(t1, t1 + t1, n_resamples=100)
    with pytest.raises(ValueError, match="identical per-request weights"):
        paired_bootstrap_split_comparison(t1, t2, n_resamples=100)


# ---------------------------------------------------------------------------
# 3. Counterfactual Off-Policy Evaluation (OPE) Tests
# ---------------------------------------------------------------------------

def test_kish_effective_sample_size_properties() -> None:
    # Equal weights -> N_eff == N
    assert math.isclose(kish_effective_sample_size(np.ones(500)), 500.0, rel_tol=1e-9)
    # Single dominant weight -> N_eff approaches 1.0
    w = np.zeros(500)
    w[0] = 50.0
    assert math.isclose(kish_effective_sample_size(w), 1.0, rel_tol=1e-9)


def test_ope_double_robustness_unbiased_under_severely_biased_dm() -> None:
    """When logging propensities are exact, DR and IPS remain unbiased even if DM is biased +20 pp."""
    events = generate_epsilon_greedy_cascade_log(
        n_requests=20000,
        logging_threshold_tau=0.75,
        epsilon=0.10,
        dm_bias=0.20,  # Huge DM bias
        seed=12345,
    )
    target_fn = lambda ev: (0.0, 1.0) if ev.confidence_score < 0.60 else (1.0, 0.0)
    est = evaluate_policy_ope(events, target_fn, metric="accuracy", clip_max_weight=25.0)
    assert est.oracle is not None
    # DM is strongly biased (> 5 pp error)
    assert abs(est.dm - est.oracle) > 0.05
    # DR corrects DM bias to within < 1.2 pp of Oracle!
    assert abs(est.dr - est.oracle) < 0.012
    assert est.positivity_violations == 0


def test_ope_double_robustness_exact_when_dm_exact_even_if_propensities_wrong() -> None:
    """Second half of double robustness: if mu_hat == true reward, DR is exact even with wrong pi_b."""
    rng = np.random.default_rng(77)
    events = []
    for i in range(1000):
        r0 = float(rng.uniform(0.6, 0.9))
        r1 = float(rng.uniform(0.85, 0.99))
        a = int(rng.integers(0, 2))
        # Deliberately corrupted logging propensities (0.90, 0.10) when true was (0.50, 0.50)!
        events.append(
            LoggedExplorationEvent(
                request_id=i,
                difficulty=0.5,
                confidence_score=0.5,
                logged_action=a,
                logging_propensities=(0.90, 0.10),  # MISSPECIFIED!
                observed_accuracy=r0 if a == 0 else r1,
                observed_cost_usd=0.01,
                observed_latency_ms=100.0,
                dm_accuracy_preds=(r0, r1),  # EXACT outcome model!
                dm_cost_preds=(0.01, 0.01),
                dm_latency_preds=(100.0, 100.0),
                oracle_accuracies=(r0, r1),
                oracle_costs_usd=(0.01, 0.01),
                oracle_latencies_ms=(100.0, 100.0),
            )
        )
    # Target policy picks action 1 deterministically
    est = evaluate_policy_ope(events, lambda _ev: (0.0, 1.0), metric="accuracy")
    assert est.oracle is not None
    # IPS is wildly wrong due to corrupted propensities (off by ~5x!)
    assert abs(est.ips - est.oracle) > 1.0
    # DR is EXACT to floating-point precision because residual (r_obs - mu_hat[a]) == 0!
    assert math.isclose(est.dr, est.oracle, abs_tol=1e-12)


def test_ope_detects_positivity_violations() -> None:
    ev = LoggedExplorationEvent(
        request_id=0,
        difficulty=0.5,
        confidence_score=0.5,
        logged_action=0,
        logging_propensities=(1.0, 0.0),  # Zero exploration on action 1!
        observed_accuracy=0.8,
        observed_cost_usd=0.01,
        observed_latency_ms=200.0,
        dm_accuracy_preds=(0.8, 0.95),
        dm_cost_preds=(0.01, 0.10),
        dm_latency_preds=(200.0, 1000.0),
    )
    est = evaluate_policy_ope([ev], lambda _e: (0.0, 1.0), metric="accuracy")
    assert est.positivity_violations == 1


def test_ope_variance_reduction_dr_beats_ips() -> None:
    events = generate_epsilon_greedy_cascade_log(n_requests=10000, epsilon=0.02, dm_bias=0.02, seed=555)
    est = evaluate_policy_ope(
        events,
        lambda ev: (0.0, 1.0) if ev.confidence_score < 0.86 else (1.0, 0.0),
        metric="accuracy",
    )
    assert est.variance_reduction_ratio > 5.0
    assert est.dr_std_err < est.ips_std_err


def test_minimum_exploration_rate_monotonicity() -> None:
    e_wide = minimum_exploration_rate_for_ci_width(target_half_width=0.02, n_logged=10000)
    e_tight = minimum_exploration_rate_for_ci_width(target_half_width=0.01, n_logged=10000)
    # Halving target CI half-width requires 4x exploration propensity
    assert math.isclose(e_tight / e_wide, 4.0, rel_tol=1e-6)
    e_large_n = minimum_exploration_rate_for_ci_width(target_half_width=0.01, n_logged=40000)
    assert math.isclose(e_tight / e_large_n, 4.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. 'The Escalation That Hurt' Regression Detector Tests
# ---------------------------------------------------------------------------

def test_critical_timeout_rate_and_analytic_delta_identity() -> None:
    # p_base = 0.86, p_up = 0.95 -> lambda_to* = 1 - 0.86/0.95 = 0.09473684...
    crit = critical_timeout_rate(0.86, 0.95)
    assert math.isclose(crit, 1.0 - 0.86 / 0.95, rel_tol=1e-9)
    # Exactly at lambda_to*, net accuracy delta is identically 0.0
    assert math.isclose(analytic_escalation_accuracy_delta(0.30, 0.86, 0.95, crit), 0.0, abs_tol=1e-12)
    # Above lambda_to*, net accuracy delta is strictly negative
    assert analytic_escalation_accuracy_delta(0.30, 0.86, 0.95, crit + 0.05) < 0.0
    # When upstream is worse than base, critical timeout is 0.0
    assert critical_timeout_rate(0.94, 0.84) == 0.0


def test_expected_calibration_error_perfect_vs_miscalibrated() -> None:
    # Perfectly calibrated: conf=0.8 with 80% accuracy -> ECE = 0
    confs = [0.8] * 100
    outs = [1.0] * 80 + [0.0] * 20
    assert math.isclose(expected_calibration_error(confs, outs), 0.0, abs_tol=1e-12)
    # Severely overconfident: conf=0.95 with 50% accuracy -> ECE = 0.45
    assert math.isclose(expected_calibration_error([0.95] * 100, [1.0] * 50 + [0.0] * 50), 0.45, abs_tol=1e-9)


def test_regression_detector_flags_template_mismatch_and_timeout_drop() -> None:
    reports = simulate_saffron_escalation_that_hurt(n_requests=4000, sla_deadline_ms=2500.0, seed=20266902)

    broken = reports["broken_gate_incident"]
    assert broken.net_accuracy_delta < -0.015
    assert broken.cost_increase_pct > 150.0
    assert broken.cascaded_cdca_full_usd > broken.base_only_cdca_full_usd
    assert broken.overall_verdict == "ESCALATION_HURT_TEMPLATE_MISMATCH"
    slice_map = {s.slice_tag: s for s in broken.slice_audits}
    assert slice_map["hindi_statutory"].verdict == "ESCALATION_HURT_TEMPLATE_MISMATCH"
    assert slice_map["marathi_statutory"].verdict == "ESCALATION_HURT_TEMPLATE_MISMATCH"

    timeout_only = reports["timeout_only_degradation"]
    assert timeout_only.net_accuracy_delta < -0.03
    assert timeout_only.overall_timeout_rate_on_escalated > timeout_only.critical_timeout_threshold
    assert timeout_only.overall_verdict == "ESCALATION_HURT_TIMEOUT_DROP"
    for s in timeout_only.slice_audits:
        assert s.template_mismatch_accuracy_loss == 0.0

    rem = reports["remediated_calibrated_cascade"]
    assert rem.net_accuracy_delta > 0.02
    assert rem.overall_timeout_rate_on_escalated == 0.0
    assert rem.cascaded_cdca_full_usd < rem.base_only_cdca_full_usd
    assert rem.overall_verdict == "ESCALATION_HEALTHY"


def test_regression_detector_flags_negative_roi_waste() -> None:
    # Upstream improves accuracy slightly (+1 pp) on $0.10 error cost (+$0.001 benefit),
    # but costs $0.05 extra to escalate -> positive accuracy, NEGATIVE economic ROI!
    recs = []
    for i in range(200):
        base_ok = 1.0 if i < 190 else 0.0  # 95%
        up_ok = 1.0 if i < 192 else 0.0    # 96%
        recs.append(
            EscalationCounterfactualRecord(
                request_id=i,
                slice_tag="low_value_faq",
                confidence_score=0.5,
                escalated=True,
                base_correct=base_ok,
                upstream_intrinsic_correct=up_ok,
                upstream_timed_out=False,
                delivered_correct=up_ok,
                base_cost_usd=0.001,
                escalated_total_cost_usd=0.051,
                base_latency_ms=200.0,
                delivered_latency_ms=1100.0,
                error_cost_usd=0.10,
            )
        )
    rep = diagnose_escalation_regression(recs, scenario_name="low_roi_waste")
    assert rep.net_accuracy_delta > 0.0
    assert rep.overall_verdict == "ESCALATION_WASTE_NEGATIVE_ROI"
    assert rep.slice_audits[0].verdict == "ESCALATION_WASTE_NEGATIVE_ROI"


# ---------------------------------------------------------------------------
# 5. Running Cases, Blueprint §14 #9 & Lab Output Verification
# ---------------------------------------------------------------------------

def test_blueprint_worked_example_9_exact_identities() -> None:
    ex = blueprint_worked_example_9()
    assert math.isclose(sum(ex["terminal_shares"].values()), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(ex["invocation_shares"].values()), 1.30, abs_tol=1e-12)
    assert math.isclose(ex["blended_accuracy"], 0.957, abs_tol=1e-9)
    assert math.isclose(ex["mean_serve_cost_usd"], 0.00695, abs_tol=1e-9)
    assert math.isclose(ex["monthly_routed_serve_usd"], 6950.0, abs_tol=1e-6)
    assert math.isclose(ex["monthly_serve_savings_usd"], 73050.0, abs_tol=1e-6)
    assert ex["escalation_hurt_burst_net_delta_on_slice"] < 0.0


def test_aldermoor_airgap_enforces_zero_frontier_egress() -> None:
    ald = evaluate_aldermoor_airgap_scorecard(n_bootstrap=200, seed=20266920)
    assert ald["frontier_egress_share_wF"] == 0.0
    assert ald["airgap_egress_invariant_passed"] is True
    assert ald["routed_internal"]["invocation_shares"]["TF"] == 0.0
    assert ald["vs_monolithic_120b"]["monthly_serve_savings_usd"]["estimate"] > 0.0


def test_nilgiri_monthly_scorecard_savings_and_non_inferiority() -> None:
    nil = evaluate_nilgiri_monthly_scorecard(n_bootstrap=300, seed=20266910)
    assert math.isclose(nil["oct2026_baseline_spend_usd"], 1900.0, abs_tol=5.0)
    assert nil["loaded_monthly_spend_usd"] < 700.0
    assert nil["vs_oct2026_loaded"]["monthly_serve_savings_usd"]["ci_low"] > 1000.0
    assert nil["vs_oct2026_loaded"]["non_inferiority_pass"] is True


def test_saffron_fleet_contract_review_stays_100pct_frontier() -> None:
    saffron = evaluate_saffron_fleet_split(samples_per_workload=400, n_bootstrap=200, seed=20266900)
    cr = saffron["per_workload"]["contract_review"]["routed"]
    assert cr["terminal_shares"]["TF"] == 1.0
    assert cr["terminal_shares"]["T1"] == 0.0
    assert saffron["fleet_vs_all_frontier_loaded"]["serve_savings_pct"]["estimate"] > 70.0
    # Verify full 2,000-sample fleet run in summary.json passes strict 0.5 pp non-inferiority
    data = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert data["saffron_fleet_split"]["fleet_vs_all_frontier_loaded"]["non_inferiority_pass"] is True


def test_summary_json_exists_and_matches_schema() -> None:
    assert SUMMARY_JSON_PATH.exists(), f"Missing {SUMMARY_JSON_PATH}; run labs/ch69/run_ch69.py"
    data = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 69
    assert data["consolidated_section"] == "18.8"
    assert "EXECUTED — PASS" in data["execution_tier"]
    for key in (
        "blueprint_worked_example_9",
        "saffron_fleet_split",
        "counterfactual_ope",
        "escalation_that_hurt",
        "nilgiri_scorecard",
        "aldermoor_scorecard",
    ):
        assert key in data, f"Missing top-level section {key}"

    # Verify terminal shares sum to 1.0 in persisted Saffron fleet summary
    shares = data["saffron_fleet_split"]["fleet_routed_variable"]["terminal_shares"]
    assert math.isclose(sum(shares.values()), 1.0, abs_tol=1e-4)
    # Verify OPE sweep covers 11 thresholds and has zero positivity violations
    sweep = data["counterfactual_ope"]["sweep"]
    assert len(sweep) == 11
    assert all(pt["accuracy_ope"]["positivity_violations"] == 0 for pt in sweep)
    # Verify Aldermoor zero-egress invariant in persisted output
    assert data["aldermoor_scorecard"]["airgap_egress_invariant_passed"] is True


def test_sweep_routing_thresholds_monotonic_escalation_rate() -> None:
    events = generate_epsilon_greedy_cascade_log(n_requests=2000, epsilon=0.05, seed=31415)
    pts = sweep_routing_thresholds(events, thresholds=[0.30, 0.50, 0.70, 0.90])
    esc_rates = [p.escalation_rate for p in pts]
    assert esc_rates == sorted(esc_rates)
    assert esc_rates[0] < esc_rates[-1]
