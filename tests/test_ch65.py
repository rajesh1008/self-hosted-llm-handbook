"""Rigorous pytest suite for Unit 65 (Routing from first principles).

Covers mathematical identities, boundary conditions, failure/fail-closed modes,
calibration, Pareto APGR, latency payback, running-case invariants, and
deterministic end-to-end lab schema verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from labs.ch65.run_ch65 import run_lab
from shlh.routing import (
    STANDARD_ROUTER_PROFILES,
    EncoderClassifierRouter,
    HybridPolicyClassifierRouter,
    MatrixFactorisationRouter,
    ModelEndpoint,
    PolicyRuleRouter,
    RoutingRequest,
    SemanticCentroidRouter,
    aldermoor_fleet,
    analytical_ttft_payback_ms,
    bayes_optimal_threshold,
    compute_calibration_report,
    compute_confusion,
    compute_roc_pr_auc,
    evaluate_routing_decisions,
    fit_temperature_scaling,
    generate_tax_notice_dataset,
    prefix_cache_fragmentation_penalty,
    request_bayes_threshold,
    saffron_fleet,
    simulate_aldermoor_hard_policy_audit,
    simulate_nilgiri_router,
    simulate_saffron_portfolio,
    simulate_ttft_budget,
    sweep_pareto_frontier,
)


def _make_req(**overrides) -> RoutingRequest:
    base = dict(
        request_id="req-test",
        tenant_id="tenant-a",
        workload="tax_notice_triage",
        residency_required="IN",
        osi_required=False,
        requires_vision=False,
        requires_strict_schema=True,
        prompt_tokens=1100,
        cached_tokens=300,
        expected_output_tokens=30,
        expected_reasoning_tokens=650,
        ttft_slo_ms=350.0,
        is_hard=False,
        true_intent="standard_gst_reminder",
        is_ood=False,
        embedding=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        features=(0.2, 0.2, 0.2, 0.0, 0.2, 0.2),
        p_small_correct=0.98,
        p_strong_correct=0.985,
        error_cost_usd=3.00,
    )
    base.update(overrides)
    return RoutingRequest(**base)


# 1. Endpoint cost & TTFT arithmetic
def test_endpoint_cost_and_ttft_exact() -> None:
    fleet = saffron_fleet()
    mid = fleet["mid_api"]
    # 1100 prompt, 300 cached -> 800 uncached @ $2/M + 300 cached @ $0.10/M + 680 out @ $10/M
    cost = mid.estimate_inference_cost_usd(1100, 30, 300, 650)
    expected = (800 * 2.0 + 300 * 0.10 + 680 * 10.0) / 1_000_000.0
    assert cost == pytest.approx(expected, rel=1e-9)
    # Cached clamped to prompt_tokens
    assert mid.estimate_inference_cost_usd(100, 0, cached_tokens=500) == pytest.approx(
        100 * 0.10 / 1_000_000.0, rel=1e-9
    )
    # TTFT uses uncached prompt tokens
    assert mid.estimate_ttft_ms(1100, 300) == pytest.approx(180.0 + 800 * 0.035, rel=1e-9)


# 2. Bayes-optimal threshold closed form & boundaries
def test_bayes_optimal_threshold_boundaries() -> None:
    assert bayes_optimal_threshold(0.0, 1.0) == 0.0
    assert bayes_optimal_threshold(0.01, 0.0) == 1.0
    assert bayes_optimal_threshold(1.0, 1.0) == pytest.approx(0.5)
    # Tax notice: C_over = 0.008056, C_down = 1.26 -> ~0.006353
    tau = bayes_optimal_threshold(0.008056, 1.26)
    assert tau == pytest.approx(0.008056 / (0.008056 + 1.26), rel=1e-9)
    assert 0.005 < tau < 0.008


# 3. Zero label leakage in request_bayes_threshold
def test_request_bayes_threshold_has_zero_label_leakage() -> None:
    fleet = saffron_fleet()
    r_easy = _make_req(is_hard=False, p_small_correct=0.99, p_strong_correct=0.991)
    r_hard = _make_req(is_hard=True, p_small_correct=0.40, p_strong_correct=0.97)
    t_easy = request_bayes_threshold(r_easy, fleet["small_open_8b"], fleet["mid_api"])
    t_hard = request_bayes_threshold(r_hard, fleet["small_open_8b"], fleet["mid_api"])
    assert t_easy == pytest.approx(t_hard, rel=1e-12)
    assert 0.0 < t_easy < 0.02


# 4. Confusion matrix identities
def test_confusion_matrix_identities() -> None:
    cm = compute_confusion([True, True, True, False, False], [True, True, False, True, False])
    assert (cm.tp, cm.fn, cm.fp, cm.tn) == (2, 1, 1, 1)
    assert cm.recall == pytest.approx(2 / 3)
    assert cm.false_downgrade_rate == pytest.approx(1 / 3)
    assert cm.false_upgrade_rate == pytest.approx(0.5)
    assert cm.strong_rate == pytest.approx(3 / 5)


# 5. Expected regret non-negativity & oracle zero-regret
def test_expected_regret_non_negative_and_oracle_zero() -> None:
    fleet = saffron_fleet()
    ds = generate_tax_notice_dataset(n_samples=120, seed=42)
    sm, st = fleet["small_open_8b"], fleet["mid_api"]

    # Build clairvoyant oracle decisions
    oracle_dec = []
    for r in ds:
        c_sm = sm.estimate_inference_cost_usd(
            r.prompt_tokens, r.expected_output_tokens, r.cached_tokens, r.expected_reasoning_tokens
        ) + (1.0 - r.p_small_correct) * r.error_cost_usd
        c_st = st.estimate_inference_cost_usd(
            r.prompt_tokens, r.expected_output_tokens, r.cached_tokens, r.expected_reasoning_tokens
        ) + (1.0 - r.p_strong_correct) * r.error_cost_usd
        oracle_dec.append(c_st < c_sm)

    ev_oracle = evaluate_routing_decisions(ds, oracle_dec, sm, st)
    assert ev_oracle.expected_regret_usd == pytest.approx(0.0, abs=1e-12)

    ev_small = evaluate_routing_decisions(ds, [False] * len(ds), sm, st)
    ev_strong = evaluate_routing_decisions(ds, [True] * len(ds), sm, st)
    assert ev_small.expected_regret_usd > 0.0
    assert ev_strong.expected_regret_usd >= 0.0


# 6. Error handling on invalid evaluation inputs
def test_evaluate_routing_invalid_inputs() -> None:
    fleet = saffron_fleet()
    with pytest.raises(ValueError):
        evaluate_routing_decisions([], [], fleet["small_open_8b"], fleet["mid_api"])
    with pytest.raises(ValueError):
        evaluate_routing_decisions([_make_req()], [True, False], fleet["small_open_8b"], fleet["mid_api"])


# 7. ROC-AUC and PR-AUC exactness
def test_roc_and_pr_auc_exact() -> None:
    y = [False, False, True, True]
    roc_perf, pr_perf = compute_roc_pr_auc(y, [0.1, 0.2, 0.8, 0.9])
    assert roc_perf == pytest.approx(1.0)
    assert pr_perf == pytest.approx(1.0)

    roc_inv, _ = compute_roc_pr_auc(y, [0.9, 0.8, 0.2, 0.1])
    assert roc_inv == pytest.approx(0.0)


# 8. Calibration Murphy decomposition & temperature scaling improvement
def test_calibration_murphy_and_temperature_scaling() -> None:
    rng = np.random.default_rng(7)
    z_true = rng.normal(0.0, 1.5, size=1000)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y = rng.random(1000) < p_true
    # Artificially sharpen logits by 3.0x (severe overconfidence)
    z_overconf = z_true * 3.0
    p_raw = 1.0 / (1.0 + np.exp(-z_overconf))

    rep_raw = compute_calibration_report(y, p_raw, n_bins=10)
    assert 0.0 <= rep_raw.ece_uniform <= rep_raw.mce_uniform <= 1.0
    # Murphy decomposition: Brier ≈ Reliability - Resolution + Uncertainty (exact up to bin-level variance)
    assert abs(rep_raw.brier_score - (rep_raw.brier_reliability - rep_raw.brier_resolution + rep_raw.brier_uncertainty)) < 0.02

    temp = fit_temperature_scaling(z_overconf, y)
    assert 2.2 < temp < 3.8
    p_cal = 1.0 / (1.0 + np.exp(-(z_overconf / temp)))
    rep_cal = compute_calibration_report(y, p_cal, n_bins=10)
    assert rep_cal.nll < rep_raw.nll
    assert rep_cal.brier_score < rep_raw.brier_score
    assert rep_cal.ece_uniform < rep_raw.ece_uniform


# 9. PolicyRuleRouter fails closed on impossible constraints
def test_policy_router_fails_closed_on_impossible_constraints() -> None:
    fleet = aldermoor_fleet()
    router = PolicyRuleRouter(fleet=fleet, require_manifest_verified=True)
    req = _make_req(residency_required="AIRGAP", osi_required=True, requires_vision=True)
    dec = router.route(req, cheap_model="airgap_osi_31b", strong_model="airgap_osi_120b")
    assert dec.denied is True
    assert dec.selected_model is None
    assert dec.stage_resolved == "policy_deny"
    assert "FAIL_CLOSED" in (dec.deny_reason or "")


# 10. PolicyRuleRouter enforces EU residency, OSI licence, and context ceiling
def test_policy_router_hard_gates() -> None:
    fleet = saffron_fleet()
    router = PolicyRuleRouter(fleet=fleet, workload_pins={"contract_review": "frontier_eu"})

    # EU contract review pinned to frontier_eu
    req_eu = _make_req(workload="contract_review", residency_required="EU", prompt_tokens=38_000)
    dec_eu = router.route(req_eu, cheap_model="small_open_8b", strong_model="frontier_eu")
    assert dec_eu.denied is False
    assert dec_eu.selected_model == "frontier_eu"
    assert dec_eu.stage_resolved == "policy_pin"

    # Context overflow above small_open_8b (16,384) must prune small_open_8b
    req_long = _make_req(prompt_tokens=20_000, expected_output_tokens=500, expected_reasoning_tokens=0)
    pf = router.filter_admissible(req_long)
    assert "small_open_8b" not in pf.admissible
    assert any("context_overflow" in r for r in pf.rejected["small_open_8b"])

    # Vision request must prune text-only small_open_8b
    req_vis = _make_req(requires_vision=True)
    pf_vis = router.filter_admissible(req_vis)
    assert "small_open_8b" not in pf_vis.admissible
    assert "small_vision_8b" in pf_vis.admissible


# 11. PolicyRuleRouter rejects non-OSI and unverified manifests in Aldermoor
def test_aldermoor_osi_and_manifest_rejection() -> None:
    fleet = aldermoor_fleet()
    router = PolicyRuleRouter(fleet=fleet, require_manifest_verified=True)
    req = _make_req(residency_required="AIRGAP", osi_required=True)
    pf = router.filter_admissible(req)
    assert set(pf.admissible) == {"airgap_osi_31b", "airgap_osi_120b"}
    assert "non_osi_licence" in pf.rejected["airgap_custom_non_osi"]
    assert "unverified_manifest_hash" in pf.rejected["airgap_unverified_staging"]
    assert any("airgap_violation" in r for r in pf.rejected["eu_sovereign_cloud_api"])


# 12. EncoderClassifierRouter raises before fit and calibrates after fit
def test_encoder_classifier_lifecycle() -> None:
    enc = EncoderClassifierRouter(simulate_overconfidence_factor=3.5)
    with pytest.raises(RuntimeError):
        enc.predict_proba([_make_req()])

    ds = [r for r in generate_tax_notice_dataset(n_samples=600, seed=11) if not r.is_ood]
    enc.fit(ds[:350], cal_requests=ds[350:500])
    assert enc.temperature_ > 1.2
    probs = enc.predict_proba(ds[500:], calibrated=True)
    assert np.all((probs > 0.0) & (probs < 1.0))


# 13. SemanticCentroidRouter OOD guard catches unseen orthogonal queries
def test_semantic_centroid_ood_guard() -> None:
    ds = generate_tax_notice_dataset(n_samples=500, seed=12, ood_fraction=0.05)
    cen = SemanticCentroidRouter(ood_cosine_threshold=0.52).fit(ds[:400])
    # All fitted centroids must be unit norm
    for vec in cen.centroids_.values():
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, rel=1e-6)

    # Pure unseen OOD vector should trigger OOD escalation
    ood_reqs = [r for r in ds[400:] if r.is_ood]
    assert len(ood_reqs) > 0
    caught = sum(1 for r in ood_reqs if cen.score_request(r)[3])
    assert caught / len(ood_reqs) >= 0.85


# 14. MatrixFactorisationRouter pairwise antisymmetry & determinism
def test_matrix_factorisation_antisymmetry_and_determinism() -> None:
    ds = [r for r in generate_tax_notice_dataset(n_samples=400, seed=13) if not r.is_ood]
    mf1 = MatrixFactorisationRouter(seed=99, n_iters=250).fit_pairwise(ds[:250], "sm", "st", ds[250:320])
    mf2 = MatrixFactorisationRouter(seed=99, n_iters=250).fit_pairwise(ds[:250], "sm", "st", ds[250:320])

    logits_1 = mf1.predict_win_logits(ds[320:], "sm", "st")
    logits_2 = mf2.predict_win_logits(ds[320:], "sm", "st")
    assert np.allclose(logits_1, logits_2)

    logits_rev = mf1.predict_win_logits(ds[320:], "st", "sm")
    assert np.allclose(logits_1, -logits_rev)


# 15. HybridPolicyClassifierRouter enforces policy pin over ML probabilities
def test_hybrid_router_policy_overrides_ml() -> None:
    fleet = saffron_fleet()
    ds = [r for r in generate_tax_notice_dataset(n_samples=400, seed=14) if not r.is_ood]
    enc = EncoderClassifierRouter(n_iters=200).fit(ds[:250], cal_requests=ds[250:320])
    cen = SemanticCentroidRouter().fit(ds[:250])
    pol = PolicyRuleRouter(fleet=fleet, workload_pins={"contract_review": "frontier_eu"})
    hyb = HybridPolicyClassifierRouter(pol, enc, cen)

    easy_eu_contract = _make_req(workload="contract_review", residency_required="EU", is_hard=False)
    dec = hyb.route(easy_eu_contract, cheap_model="small_open_8b", strong_model="frontier_eu")
    assert dec.selected_model == "frontier_eu"
    assert dec.stage_resolved == "policy_pin"


# 16. Pareto APGR separates strong encoder from weak length heuristic
def test_pareto_apgr_ranking() -> None:
    fleet = saffron_fleet()
    ds = generate_tax_notice_dataset(n_samples=600, seed=15)
    in_d = [r for r in ds if not r.is_ood]
    enc = EncoderClassifierRouter(n_iters=300).fit(in_d[:350], cal_requests=in_d[350:450])
    test_slice = in_d[450:]

    p_enc = sweep_pareto_frontier(test_slice, enc.predict_proba(test_slice), fleet["small_open_8b"], fleet["mid_api"])
    p_len = sweep_pareto_frontier(
        test_slice, [r.prompt_tokens / 4000.0 for r in test_slice], fleet["small_open_8b"], fleet["mid_api"]
    )
    assert p_enc.apgr > p_len.apgr + 0.15
    assert p_enc.roc_auc > 0.90
    assert 0.0 <= p_enc.apgr <= 1.0


# 17. Analytical TTFT payback identity
def test_analytical_ttft_payback() -> None:
    # (1 - 0.22) * (208.0 - 49.4) - 5.5 = 118.208 ms
    gain_enc = analytical_ttft_payback_ms(49.4, 208.0, 0.22, 5.5)
    assert gain_enc == pytest.approx(0.78 * (208.0 - 49.4) - 5.5, rel=1e-9)
    assert gain_enc > 100.0

    # 150 ms LLM router is net negative!
    gain_llm = analytical_ttft_payback_ms(49.4, 208.0, 0.22, 150.0)
    assert gain_llm < 0.0


# 18. Simulated TTFT SLO: encoder slashes breaches vs always-strong; 150 ms LLM destroys SLO
def test_simulated_ttft_encoder_vs_llm_router() -> None:
    fleet = saffron_fleet()
    res_strong = simulate_ttft_budget(
        STANDARD_ROUTER_PROFILES["no_router_strong"],
        fleet["small_open_8b"],
        fleet["mid_api"],
        1100,
        300,
        1.0,
        250.0,
        n_trials=8000,
    )
    res_enc = simulate_ttft_budget(
        STANDARD_ROUTER_PROFILES["encoder_classifier"],
        fleet["small_open_8b"],
        fleet["mid_api"],
        1100,
        300,
        0.22,
        250.0,
        n_trials=8000,
    )
    res_llm = simulate_ttft_budget(
        STANDARD_ROUTER_PROFILES["llm_router_8b"],
        fleet["small_open_8b"],
        fleet["mid_api"],
        1100,
        300,
        0.22,
        250.0,
        n_trials=8000,
    )
    assert res_enc.payback_positive is True
    assert res_enc.slo_breach_rate < res_strong.slo_breach_rate * 0.4
    assert res_llm.payback_positive is False
    assert res_llm.slo_breach_rate > res_strong.slo_breach_rate
    assert res_llm.ttft_p99_ms > 420.0


# 19. Prefix-cache fragmentation penalty arithmetic
def test_prefix_cache_fragmentation_penalty() -> None:
    sticky = prefix_cache_fragmentation_penalty(15, 12_000, 0.0, 10.0, 1.0)
    assert sticky["expected_cold_prefills"] == pytest.approx(1.0)
    assert sticky["fragmentation_penalty_usd"] == pytest.approx(0.0)
    assert sticky["cost_multiplier"] == pytest.approx(1.0)

    noisy = prefix_cache_fragmentation_penalty(15, 12_000, 0.35, 10.0, 1.0)
    assert noisy["expected_cold_prefills"] == pytest.approx(1.0 + 14 * 0.35)
    assert noisy["cost_multiplier"] > 2.5

    with pytest.raises(ValueError):
        prefix_cache_fragmentation_penalty(0, 1000, 0.2, 10.0, 1.0)


# 20. Running case: Saffron Ledger 7 workloads
def test_saffron_portfolio_invariants() -> None:
    port = simulate_saffron_portfolio()
    workloads = {w["workload"]: w for w in port["workloads"]}
    assert len(workloads) == 7
    assert workloads["contract_review"]["policy_action"] == "PINNED_EU_FRONTIER"
    assert workloads["contract_review"]["strong_route_share"] == 1.0
    assert port["monthly_net_saving_usd"] > 20_000.0
    assert port["net_saving_pct"] > 30.0


# 21. Running case: Nilgiri Labs desk-side + serverless router
def test_nilgiri_router_invariants() -> None:
    nil = simulate_nilgiri_router(n_requests=3000, seed=20270316)
    shares = nil["route_shares"]
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)
    assert shares["deskside_35b_moe"] > 0.45
    assert shares["laptop_8b"] > 0.20
    assert nil["deskside_queue_overflow_fraction"] > 0.0
    assert nil["monthly_saving_pct"] > 65.0


# 22. Running case: Aldermoor Health Data strict hard-policy audit
def test_aldermoor_audit_zero_violations() -> None:
    ald = simulate_aldermoor_hard_policy_audit()
    assert ald["egress_violations"] == 0
    assert ald["non_osi_violations"] == 0
    assert ald["unverified_manifest_violations"] == 0
    assert ald["fail_closed_verified"] is True
    assert ald["audit_cases"][0]["selected_model"] == "airgap_osi_31b"
    assert ald["audit_cases"][1]["selected_model"] == "airgap_osi_120b"
    assert ald["audit_cases"][3]["selected_model"] == "eu_sovereign_cloud_api"


# 23. Lab runner produces valid deterministic summary.json
def test_lab_runner_schema_and_determinism(tmp_path: Path) -> None:
    p1 = tmp_path / "s1.json"
    p2 = tmp_path / "s2.json"
    r1 = run_lab(output_path=p1)
    r2 = run_lab(output_path=p2)
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")
    loaded = json.loads(p1.read_text(encoding="utf-8"))
    assert loaded["unit"] == 65
    assert loaded["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "dataset_summary",
        "worked_problem_65_1_thresholds",
        "tax_notice_paradigm_comparison",
        "pareto_apgr_summary",
        "calibration_diagnostics",
        "ttft_latency_budget",
        "running_cases",
    ):
        assert key in loaded


# 24. Hybrid router beats always-strong, always-small, and standalone paradigms on total cost & regret
def test_hybrid_dominates_standalone_on_full_test_split(tmp_path: Path) -> None:
    res = run_lab(output_path=tmp_path / "summary.json")
    comp = res["tax_notice_paradigm_comparison"]
    hyb = comp["hybrid_policy_ood_encoder"]
    assert hyb["ood_caught_by_guard"] == hyb["ood_total"]
    assert hyb["recall"] == 1.0
    assert hyb["expected_regret_usd"] < comp["always_strong_mid_api"]["expected_regret_usd"]
    assert hyb["expected_regret_usd"] < comp["always_small_8b"]["expected_regret_usd"]
    assert hyb["expected_regret_usd"] < comp["rule_length_1400"]["expected_regret_usd"]
    assert hyb["expected_regret_usd"] < comp["encoder_cal_bayes_tau"]["expected_regret_usd"]
    assert hyb["expected_regret_usd"] < comp["mf_routellm_cal_bayes"]["expected_regret_usd"]
