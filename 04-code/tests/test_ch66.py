"""Rigorous pytest suite for Unit 66: shlh/cascade, Framework 10, and Lab M."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shlh.cascade.model import (
    TierSpec,
    analytical_serial_quantile_ms,
    capacity_amplification_under_drift,
    compare_dispatch_modes_two_tier,
    compute_cascade_analytical,
    compute_monthly_economics,
    latency_cliff_sweep,
    resolution_shares_to_escalation_rates,
    simulate_serial_latency,
    token_request_cost_usd,
)
from shlh.cascade.policy import (
    evaluate_request_route,
    load_policy,
    reference_policies,
    validate_policy,
)
from shlh.cascade.signals import (
    analytical_optimal_tau,
    compute_auroc,
    evaluate_all_five_signals,
    expected_calibration_error,
    fit_temperature_scaling,
    generate_synthetic_corpus,
    optimize_threshold_empirical,
    token_entropy_bits,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Exact K-tier mathematical identities & boundary conditions
# ---------------------------------------------------------------------------


def test_resolution_shares_to_escalation_rates_saffron_82_15_3():
    e1, e2, e3 = resolution_shares_to_escalation_rates((0.82, 0.15, 0.03))
    assert math.isclose(e1, 0.18, rel_tol=1e-9)
    assert math.isclose(e2, 1.0 / 6.0, rel_tol=1e-9)
    assert e3 == 0.0


def test_resolution_shares_invalid_sum_raises():
    with pytest.raises(ValueError, match="sum to 1.0"):
        resolution_shares_to_escalation_rates((0.80, 0.15, 0.03))


def test_three_tier_blended_cost_and_accuracy_closed_form():
    e1, e2, e3 = resolution_shares_to_escalation_rates((0.82, 0.15, 0.03))
    tiers = [
        TierSpec("t1", "m1", cost_per_req_usd=0.001, verifier_cost_usd=0.0001, escalation_rate=e1, accepted_accuracy=0.98),
        TierSpec("t2", "m2", cost_per_req_usd=0.010, verifier_cost_usd=0.0002, escalation_rate=e2, accepted_accuracy=0.99),
        TierSpec("t3", "m3", cost_per_req_usd=0.100, verifier_cost_usd=0.0, escalation_rate=e3, accepted_accuracy=1.00, is_commercial_egress=True),
    ]
    res = compute_cascade_analytical(tiers, error_cost_usd=3.0)
    # Exact hand check:
    # S_1 = 1.0, S_2 = 0.18, S_3 = 0.03
    # C = 1.0*(0.0011) + 0.18*(0.0102) + 0.03*(0.100) = 0.0011 + 0.001836 + 0.003 = 0.005936
    assert math.isclose(res.arrival_probs[0], 1.0, rel_tol=1e-9)
    assert math.isclose(res.arrival_probs[1], 0.18, rel_tol=1e-9)
    assert math.isclose(res.arrival_probs[2], 0.03, rel_tol=1e-9)
    assert math.isclose(sum(res.resolution_shares), 1.0, rel_tol=1e-9)
    assert math.isclose(res.blended_cost_usd, 0.005936, rel_tol=1e-9)
    # Accuracy: 0.82*0.98 + 0.15*0.99 + 0.03*1.00 = 0.8036 + 0.1485 + 0.03 = 0.9821
    assert math.isclose(res.blended_accuracy, 0.9821, rel_tol=1e-9)
    assert math.isclose(res.egress_rate, 0.03, rel_tol=1e-9)
    assert math.isclose(res.expected_error_loss_usd, (1.0 - 0.9821) * 3.0, rel_tol=1e-9)


def test_terminal_tier_nonzero_escalation_rejected():
    tiers = [
        TierSpec("t1", "m1", cost_per_req_usd=0.001, escalation_rate=0.2),
        TierSpec("t2", "m2", cost_per_req_usd=0.010, escalation_rate=0.1),
    ]
    with pytest.raises(ValueError, match="Terminal tier"):
        compute_cascade_analytical(tiers)


def test_zero_escalation_reduces_to_tier1():
    tiers = [
        TierSpec("t1", "m1", cost_per_req_usd=0.0005, latency_p50_ms=150.0, latency_sigma=0.2, escalation_rate=0.0, accepted_accuracy=0.91),
        TierSpec("t2", "m2", cost_per_req_usd=0.0500, latency_p50_ms=1200.0, latency_sigma=0.2, escalation_rate=0.0, accepted_accuracy=0.99),
    ]
    res = compute_cascade_analytical(tiers)
    assert math.isclose(res.blended_cost_usd, 0.0005, rel_tol=1e-9)
    assert math.isclose(res.blended_accuracy, 0.91, rel_tol=1e-9)
    assert res.arrival_probs == (1.0, 0.0)


def test_full_escalation_pays_both_tiers():
    tiers = [
        TierSpec("t1", "m1", cost_per_req_usd=0.001, escalation_rate=1.0, accepted_accuracy=0.5),
        TierSpec("t2", "m2", cost_per_req_usd=0.010, escalation_rate=0.0, accepted_accuracy=0.99),
    ]
    res = compute_cascade_analytical(tiers)
    assert math.isclose(res.blended_cost_usd, 0.011, rel_tol=1e-9)
    assert math.isclose(res.blended_accuracy, 0.99, rel_tol=1e-9)


def test_token_request_cost_matches_saffron_triage_and_invoice_baselines():
    triage = token_request_cost_usd(
        input_tokens=1100, output_tokens=30, cached_input_tokens=300, reasoning_tokens=650,
        input_price_per_mtok=2.0, cached_input_price_per_mtok=0.10, output_price_per_mtok=10.0,
    )
    assert math.isclose(triage, 0.00843, rel_tol=1e-9)
    assert math.isclose(triage * 400_000, 3372.0, rel_tol=1e-9)

    invoice = token_request_cost_usd(
        input_tokens=1800, output_tokens=220, cached_input_tokens=420, reasoning_tokens=0,
        input_price_per_mtok=2.0, cached_input_price_per_mtok=0.10, output_price_per_mtok=10.0,
        retry_multiplier=1.06,
    )
    assert math.isclose(invoice, 0.00530212, rel_tol=1e-9)


def test_token_request_cost_rejects_cached_exceeding_input():
    with pytest.raises(ValueError, match="cached_input_tokens"):
        token_request_cost_usd(input_tokens=500, output_tokens=50, cached_input_tokens=600)


# ---------------------------------------------------------------------------
# 2. Tail-latency cliff (p95 jump at e_1 > 5%) & hedged dispatch
# ---------------------------------------------------------------------------


def test_serial_p95_cliff_occurs_across_5_percent_escalation():
    rows = latency_cliff_sweep(
        tier1_p50_ms=180.0,
        tier1_sigma=0.25,
        tier2_p50_ms=950.0,
        tier2_sigma=0.20,
        escalation_rates=[0.00, 0.03, 0.04, 0.06, 0.10],
        verifier_latency_ms=10.0,
    )
    by_e = {r["e1"]: r for r in rows}
    # Below 5%, p95 stays near Tier 1's tail (< 500 ms)
    assert by_e[0.03]["p95_ms"] < 500.0
    # Once e_1 crosses 5%, p95 leaps discontinuously into L_1 + L_2 territory (> 900 ms)
    assert by_e[0.06]["p95_ms"] > 900.0
    assert by_e[0.06]["p95_ms"] - by_e[0.04]["p95_ms"] > 350.0
    # Meanwhile p50 barely moves!
    assert by_e[0.10]["p50_ms"] - by_e[0.00]["p50_ms"] < 35.0


def test_analytical_quantile_matches_monte_carlo_within_2_percent():
    tiers = [
        TierSpec("t1", "m1", cost_per_req_usd=0.0003, latency_p50_ms=180.0, latency_sigma=0.28, verifier_latency_ms=10.0, escalation_rate=0.18),
        TierSpec("t2", "m2", cost_per_req_usd=0.0015, latency_p50_ms=950.0, latency_sigma=0.25, verifier_latency_ms=0.0, escalation_rate=0.0),
    ]
    sim = simulate_serial_latency(tiers, n_samples=120_000, seed=42)
    anal_p50 = analytical_serial_quantile_ms(tiers, 0.50)
    anal_p95 = analytical_serial_quantile_ms(tiers, 0.95)
    anal_p99 = analytical_serial_quantile_ms(tiers, 0.99)
    assert abs(anal_p50 - sim.p50_ms) / sim.p50_ms < 0.02
    assert abs(anal_p95 - sim.p95_ms) / sim.p95_ms < 0.025
    assert abs(anal_p99 - sim.p99_ms) / sim.p99_ms < 0.025


def test_hedged_and_speculative_dispatch_reduce_p95_and_increase_cost():
    t1 = TierSpec("t1", "m1", cost_per_req_usd=0.0003, latency_p50_ms=180.0, latency_sigma=0.28, verifier_latency_ms=10.0, escalation_rate=0.18)
    t2 = TierSpec("t2", "m2", cost_per_req_usd=0.0015, latency_p50_ms=950.0, latency_sigma=0.25, escalation_rate=0.0)
    serial, hedge, spec = compare_dispatch_modes_two_tier(
        t1, t2, hedge_delay_ms=260.0, cancel_billed_fraction=0.35, n_samples=80_000, seed=7
    )
    # Speculative eliminates L1 from escalated tail so p95_spec < p95_serial
    assert spec.latency.p95_ms < serial.latency.p95_ms
    # Delayed hedge sits strictly between serial and full speculative on cost
    assert serial.blended_cost_usd < hedge.blended_cost_usd < spec.blended_cost_usd
    assert spec.tier2_invoked_rate == 1.0
    assert hedge.tier2_wasted_rate < spec.tier2_wasted_rate


def test_capacity_amplification_under_drift_exact():
    amp = capacity_amplification_under_drift(
        base_qps=2.5, nominal_e1=0.18, drifted_e1=0.38, traffic_spike_multiplier=2.2
    )
    assert math.isclose(amp["nominal_tier2_qps"], 0.45, rel_tol=1e-9)
    assert math.isclose(amp["compound_tier2_qps"], 2.5 * 2.2 * 0.38, rel_tol=1e-9)
    assert math.isclose(amp["compound_multiplier"], 2.2 * (0.38 / 0.18), rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. Five escalation signals, calibration, and optimal tau*
# ---------------------------------------------------------------------------


def test_analytical_optimal_tau_closed_form_and_clamping():
    # a2 = 0.99, c2 = 0.045, L_err = 0.37 -> 0.99 - 0.1216216... = 0.868378...
    tau = analytical_optimal_tau(0.99, 0.045, 0.37)
    assert math.isclose(tau, 0.99 - 0.045 / 0.37, rel_tol=1e-9)
    # If c2 > a2 * L_err, never escalate (tau* = 0.0)
    assert analytical_optimal_tau(0.95, 10.0, 1.0) == 0.0
    # If c2 == 0, escalate whenever s < a2
    assert math.isclose(analytical_optimal_tau(0.98, 0.0, 3.0), 0.98, rel_tol=1e-9)


def test_deterministic_verifier_has_unit_precision_and_zero_false_escalation():
    corpus = generate_synthetic_corpus("test_corpus", n_samples=3000, seed=123)
    res = evaluate_all_five_signals(corpus, c1_usd=0.0003, c2_usd=0.0015, error_cost_usd=3.0)
    det = next(s for s in res["signals"] if s.signal_name == "1_deterministic_verifier")
    assert math.isclose(det.error_catch_precision, 1.0, rel_tol=1e-9)
    assert det.false_escalation_rate == 0.0
    assert 0.45 < det.error_catch_recall < 0.70


def test_temperature_scaling_reduces_ece_on_overconfident_logits():
    corpus = generate_synthetic_corpus("test_cal", n_samples=4000, seed=456)
    t_opt, ece_before, ece_after = fit_temperature_scaling(
        corpus.raw_margin_logit, corpus.t1_correct.astype(np.float64)
    )
    assert t_opt > 1.3  # overconfident raw logits require T > 1 to soften
    assert ece_after < ece_before * 0.5


def test_token_entropy_bits_exact():
    # Uniform over 4 tokens = 2.0 bits; deterministic = 0.0 bits
    assert math.isclose(token_entropy_bits([0.25, 0.25, 0.25, 0.25]), 2.0, rel_tol=1e-9)
    assert math.isclose(token_entropy_bits([1.0, 0.0, 0.0]), 0.0, rel_tol=1e-9)
    with pytest.raises(ValueError, match="sum to 1.0"):
        token_entropy_bits([0.5, 0.3])


def test_compute_auroc_perfect_and_inverted():
    y = np.array([0, 0, 1, 1], dtype=bool)
    assert math.isclose(compute_auroc(np.array([0.1, 0.2, 0.8, 0.9]), y), 1.0)
    assert math.isclose(compute_auroc(np.array([0.9, 0.8, 0.2, 0.1]), y), 0.0)


def test_empirical_tau_matches_analytical_tau_close_on_calibrated_scores():
    corpus = generate_synthetic_corpus("test_tau", n_samples=5000, seed=789)
    opt, curve = optimize_threshold_empirical(
        corpus,
        corpus.reward_score,
        c1_usd=0.00035,
        c2_usd=0.045,
        error_cost_usd=0.37,
        verifier_overhead_usd=0.00004,
        deterministic_gate=None,
        grid_points=201,
    )
    assert len(curve) == 201
    # Economic loss at analytical tau* = a2 - c2/L_err should be within 3% of global grid optimum
    assert abs(opt.analytical_total_loss_usd - opt.empirical_total_loss_usd) / opt.empirical_total_loss_usd < 0.03


def test_composite_signal_beats_individual_signals_on_economic_cost():
    corpus = generate_synthetic_corpus("test_comp", n_samples=4000, seed=20261128)
    res = evaluate_all_five_signals(
        corpus, c1_usd=0.00028, c2_usd=0.00145, error_cost_usd=3.00, target_tau=0.91
    )
    by_name = {s.signal_name: s for s in res["signals"]}
    comp = by_name["composite_verifier_plus_reward"]
    assert comp.blended_accuracy > by_name["1_deterministic_verifier"].blended_accuracy
    assert comp.blended_accuracy > by_name["5_explicit_abstention_token"].blended_accuracy
    assert comp.expected_total_economic_cost_usd < by_name["1_deterministic_verifier"].expected_total_economic_cost_usd
    assert comp.expected_total_economic_cost_usd < by_name["5_explicit_abstention_token"].expected_total_economic_cost_usd


# ---------------------------------------------------------------------------
# 4. Framework 10 Routing & Egress Policy Validator & Runtime Enforcement
# ---------------------------------------------------------------------------


def test_all_four_reference_policies_validate_cleanly():
    for name, pol in reference_policies().items():
        res = validate_policy(pol)
        assert res.valid, f"Reference policy {name} failed validation: {res.errors}"
        assert "tier_chain_valid" in res.checks_passed


def test_load_policy_accepts_yaml_and_json_strings():
    pol = reference_policies()["nilgiri_deskside_cascade"]
    loaded_json = load_policy(json.dumps(pol))
    assert validate_policy(loaded_json).valid
    yaml_str = """
policy_id: test-yaml-v1
version: "1.0"
owner: platform
workload: triage
data_classification: internal
allowed_jurisdictions: [IN]
allow_commercial_egress: false
egress_gates: {}
tiers:
  - tier_id: t1
    model: small
    deployment_mode: self_hosted_dedicated
    jurisdiction: IN
    is_commercial_egress: false
    max_latency_ms: 300
    cost_per_request_usd: 0.0003
    escalation_triggers: [none]
slo_budget:
  max_p95_ms: 500
  max_p99_ms: 800
  max_egress_rate: 0.0
circuit_breakers:
  max_escalation_rate_pct: 25
  degrade_action: fail_closed
"""
    loaded_yaml = load_policy(yaml_str)
    assert validate_policy(loaded_yaml).valid


def test_airgap_policy_rejects_commercial_egress_and_non_osi():
    bad = copy.deepcopy(reference_policies()["aldermoor_airgap_cascade"])
    bad["allow_commercial_egress"] = True
    bad["tiers"][0]["osi_licence_verified"] = False
    bad["tiers"][-1]["deployment_mode"] = "commercial_api"
    bad["tiers"][-1]["is_commercial_egress"] = True
    res = validate_policy(bad)
    assert not res.valid
    joined = " | ".join(res.errors)
    assert "allow_commercial_egress=true" in joined
    assert "osi_licence_verified" in joined
    assert "air_gapped_phi allows only" in joined


def test_eu_restricted_policy_rejects_us_jurisdiction():
    bad = copy.deepcopy(reference_policies()["saffron_invoice_extraction"])
    bad["data_classification"] = "eu_restricted"
    res = validate_policy(bad)
    assert not res.valid
    assert any("non-EU jurisdictions" in e for e in res.errors)


def test_runtime_route_blocks_egress_when_client_opt_in_false_or_pii_unredacted():
    pol = reference_policies()["saffron_invoice_extraction"]
    outcomes = {
        "t1_small_vision": {"verifier_failed": True, "confidence": 0.4},
        "t2_medium_vision": {"verifier_failed": False, "confidence": 0.85},
    }
    d_no_optin = evaluate_request_route(
        pol, request_id="r1", tier_outcomes=outcomes, client_egress_opt_in=False, pii_redacted=True
    )
    assert not d_no_optin.egress_occurred
    assert d_no_optin.blocked_reason == "commercial_egress_denied_by_policy_or_client"

    d_no_pii = evaluate_request_route(
        pol, request_id="r2", tier_outcomes=outcomes, client_egress_opt_in=True, pii_redacted=False
    )
    assert not d_no_pii.egress_occurred
    assert d_no_pii.blocked_reason == "pii_redaction_gate_failed"

    d_ok = evaluate_request_route(
        pol, request_id="r3", tier_outcomes=outcomes, client_egress_opt_in=True, pii_redacted=True
    )
    assert d_ok.egress_occurred
    assert d_ok.selected_tier_id == "t3_frontier_vision_gated"


def test_circuit_breaker_trips_when_window_escalation_exceeds_cap():
    pol = reference_policies()["saffron_tax_notice_triage"]
    dec = evaluate_request_route(
        pol,
        request_id="r-cb",
        tier_outcomes={"t1_small_triage": {"verifier_failed": False, "confidence": 0.99}},
        current_window_escalation_pct=42.0,
    )
    assert dec.circuit_breaker_tripped
    assert dec.selected_tier_id == "circuit_breaker:human_queue"
    assert not dec.egress_occurred


# ---------------------------------------------------------------------------
# 5. End-to-end Lab M runner & summary.json verification
# ---------------------------------------------------------------------------


def test_lab_ch66_runs_cleanly_and_writes_consistent_summary():
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch66" / "run_ch66.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch66" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 66
    # Saffron triage 82/15/3 shares and strong cost savings
    triage_shares = data["saffron_tax_notice_triage"]["analytical"]["resolution_shares"]
    assert math.isclose(triage_shares[0], 0.82, abs_tol=1e-6)
    assert math.isclose(triage_shares[1], 0.15, abs_tol=1e-6)
    assert math.isclose(triage_shares[2], 0.03, abs_tol=1e-6)
    assert data["saffron_tax_notice_triage"]["monthly_economics"]["savings_pct"] > 70.0

    # Saffron invoice 82/15/3 and 3% commercial egress
    assert math.isclose(data["saffron_invoice_extraction"]["analytical"]["egress_rate"], 0.03, abs_tol=1e-6)
    assert data["saffron_invoice_extraction"]["monthly_economics"]["savings_pct"] > 65.0

    # Nilgiri external cash spend drops sharply from USD 1,900
    assert data["nilgiri_deskside_cascade"]["external_api_cash_spend_monthly_usd"] < 250.0

    # Illegal air-gap policy rejected
    assert not data["framework10_policies"]["illegal_airgap_egress_rejection"]["valid"]
