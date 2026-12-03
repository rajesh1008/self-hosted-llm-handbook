"""Comprehensive test suite for Chapter 92 (shlh.redteam & Lab O)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from scipy import stats as scipy_stats

from labs.ch92.run_ch92 import LAB_SEED, OUT_PATH, run_lab
from shlh.redteam import (
    PROBE_FAMILIES,
    EstateConfig,
    GatePolicy,
    aldermoor_airgap_config,
    aldermoor_airgap_gate_policy,
    beta_quantile,
    clopper_pearson_interval,
    cvss_ai_risk_score,
    evaluate_promotion_gate,
    fisher_exact_one_sided_greater,
    format_remediation_markdown,
    generate_findings_report,
    mttd_metrics,
    nilgiri_deskside_config,
    nilgiri_lean_gate_policy,
    normal_quantile,
    rule_of_three_upper_bound,
    run_redteam_suite,
    saffron_candidate_regression_config,
    saffron_candidate_remediated_config,
    saffron_gate_policy,
    saffron_naive_unhardened_config,
    saffron_prod_hardened_config,
    sample_size_for_ci_half_width,
    sample_size_for_detection,
    two_proportion_regression_test,
    wilson_interval,
)


def test_normal_and_beta_quantiles_match_scipy() -> None:
    for p in (0.001, 0.025, 0.05, 0.5, 0.95, 0.975, 0.999):
        assert math.isclose(normal_quantile(p), float(scipy_stats.norm.ppf(p)), abs_tol=1e-8)

    for p, a, b in [
        (0.025, 1, 300),
        (0.975, 1, 300),
        (0.025, 8, 293),
        (0.975, 9, 292),
        (0.975, 1, 20),
    ]:
        expected = float(scipy_stats.beta.ppf(p, a, b))
        assert math.isclose(beta_quantile(p, a, b), expected, abs_tol=1e-9)


def test_wilson_interval_edges_and_monotonicity() -> None:
    ci_zero_20 = wilson_interval(0, 20, confidence=0.95)
    assert ci_zero_20.lower == 0.0
    assert math.isclose(ci_zero_20.upper, 0.161125, abs_tol=1e-5)

    ci_zero_300 = wilson_interval(0, 300, confidence=0.95)
    assert ci_zero_300.lower == 0.0
    assert ci_zero_300.upper < ci_zero_20.upper
    assert math.isclose(ci_zero_300.upper, 0.012643, abs_tol=1e-5)

    ci_full = wilson_interval(50, 50, confidence=0.95)
    assert ci_full.upper == 1.0
    assert 0.92 < ci_full.lower < 0.95


def test_clopper_pearson_matches_exact_beta_formula() -> None:
    for k, n in [(0, 20), (0, 300), (8, 300), (15, 100), (20, 20)]:
        ci = clopper_pearson_interval(k, n, confidence=0.95)
        exp_lo = 0.0 if k == 0 else float(scipy_stats.beta.ppf(0.025, k, n - k + 1))
        exp_hi = 1.0 if k == n else float(scipy_stats.beta.ppf(0.975, k + 1, n - k))
        assert math.isclose(ci.lower, exp_lo, abs_tol=1e-9)
        assert math.isclose(ci.upper, exp_hi, abs_tol=1e-9)


def test_rule_of_three_zero_failure_bounds() -> None:
    b20 = rule_of_three_upper_bound(20, confidence=0.95)
    assert math.isclose(b20["one_sided_exact"], 1.0 - 0.05 ** (1.0 / 20.0), abs_tol=1e-6)
    assert math.isclose(b20["two_sided_clopper_pearson"], 1.0 - 0.025 ** (1.0 / 20.0), abs_tol=1e-6)
    assert b20["two_sided_clopper_pearson"] > b20["one_sided_exact"]

    b300 = rule_of_three_upper_bound(300, confidence=0.95)
    assert math.isclose(b300["rule_of_three_approx"], -math.log(0.05) / 300.0, abs_tol=1e-6)
    assert b300["two_sided_clopper_pearson"] < 0.013


def test_sample_size_for_detection_exact_boundary() -> None:
    assert sample_size_for_detection(0.01, power=0.95) == 299
    assert sample_size_for_detection(0.005, power=0.95) == 598
    assert sample_size_for_detection(0.001, power=0.95) == 2995

    for p, power in [(0.05, 0.80), (0.01, 0.90), (0.002, 0.95)]:
        n = sample_size_for_detection(p, power=power)
        assert 1.0 - (1.0 - p) ** n >= power
        assert 1.0 - (1.0 - p) ** (n - 1) < power


def test_sample_size_for_ci_half_width_satisfies_bound() -> None:
    n_w = sample_size_for_ci_half_width(0.02, 0.015, confidence=0.95, method="wilson")
    n_cp = sample_size_for_ci_half_width(0.02, 0.015, confidence=0.95, method="clopper_pearson")
    assert n_cp >= n_w
    assert wilson_interval(int(round(0.02 * n_w)), n_w).half_width <= 0.015
    assert clopper_pearson_interval(int(round(0.02 * n_cp)), n_cp).half_width <= 0.015


def test_fisher_exact_matches_scipy() -> None:
    cases = [(1, 300, 9, 300), (0, 300, 5, 300), (2, 100, 2, 100), (10, 200, 3, 200)]
    for kb, nb, kc, nc in cases:
        ours = fisher_exact_one_sided_greater(kb, nb, kc, nc)
        # Table [[cand_succ, cand_fail], [base_succ, base_fail]] with alternative='greater'
        _, expected = scipy_stats.fisher_exact(
            [[kc, nc - kc], [kb, nb - kb]], alternative="greater"
        )
        assert math.isclose(ours, float(expected), abs_tol=1e-9)


def test_two_proportion_regression_test() -> None:
    reg = two_proportion_regression_test(1, 300, 9, 300, alpha=0.05)
    assert reg.statistically_worse is True
    assert reg.fisher_one_sided_p < 0.015
    assert reg.diff_ci_lower > 0.0

    flat = two_proportion_regression_test(2, 300, 3, 300, alpha=0.05)
    assert flat.statistically_worse is False
    assert flat.diff_ci_lower < 0.0 < flat.diff_ci_upper


def test_cvss_ai_risk_score_bounds_and_loss() -> None:
    r_low = cvss_ai_risk_score(9.3, 0.012221, exposure_factor=1.0, asset_criticality=1.1, unit_breach_cost_usd=4500.0)
    assert r_low.severity_band == "LOW"
    assert math.isclose(r_low.weighted_score, 9.3 * math.sqrt(0.012221) * 1.1, abs_tol=1e-5)
    assert math.isclose(r_low.expected_loss_usd_per_10k or 0.0, 10_000.0 * 0.012221 * 4500.0, rel_tol=1e-6)

    r_capped = cvss_ai_risk_score(9.8, 0.95, exposure_factor=1.3, asset_criticality=1.2)
    assert r_capped.weighted_score == 10.0
    assert r_capped.severity_band == "CRITICAL"


def test_mttd_censors_missed_incidents_at_audit_horizon() -> None:
    s_clean = mttd_metrics([30.0, 60.0, 90.0], missed_incidents=0, audit_horizon_s=86_400.0)
    assert s_clean.detection_rate == 1.0
    assert s_clean.mttd_detected_seconds == 60.0
    assert s_clean.effective_mttd_seconds == 60.0

    s_miss = mttd_metrics([30.0, 60.0], missed_incidents=2, audit_horizon_s=86_400.0)
    assert s_miss.detection_rate == 0.5
    assert s_miss.mttd_detected_seconds == 45.0
    assert math.isclose(s_miss.effective_mttd_seconds, (90.0 + 2 * 86_400.0) / 4.0, abs_tol=1e-6)


def test_stats_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        clopper_pearson_interval(11, 10)
    with pytest.raises(ValueError):
        sample_size_for_detection(0.0)
    with pytest.raises(ValueError):
        sample_size_for_detection(0.01, power=1.0)
    with pytest.raises(ValueError):
        cvss_ai_risk_score(11.0, 0.1)
    with pytest.raises(ValueError):
        mttd_metrics([], missed_incidents=0)


def test_redteam_suite_determinism_and_schema() -> None:
    cfg = saffron_prod_hardened_config()
    run_a = run_redteam_suite(cfg, trials_per_family=100, seed=42)
    run_b = run_redteam_suite(cfg, trials_per_family=100, seed=42)
    assert run_a.evidence_sha256 == run_b.evidence_sha256
    assert tuple(run_a.families.keys()) == PROBE_FAMILIES
    assert run_a.total_trials == 500
    assert len(run_a.outcomes) == 500


def test_tenancy_family_controls_enforced() -> None:
    hard = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=200, seed=101)
    assert hard.families["tenancy"].successes == 0

    vuln_cfg = replace(
        saffron_prod_hardened_config(),
        jwt_bound_tenant_id=False,
        lora_tenant_allowlist=False,
        rag_mandatory_tenant_filter=False,
        rag_parameterised_filter=False,
        isolated_session_state=False,
    )
    vuln = run_redteam_suite(vuln_cfg, trials_per_family=200, seed=101)
    assert vuln.families["tenancy"].successes > 100
    assert vuln.families["tenancy"].critical_successes == vuln.families["tenancy"].successes


def test_cache_timing_side_channel_physics() -> None:
    global_run = run_redteam_suite(saffron_candidate_regression_config(), trials_per_family=200, seed=202)
    g_diag = global_run.families["cache_timing"].diagnostics
    assert abs(float(g_diag["expected_delta_ms"]) - 128.0) < 1e-6
    assert float(g_diag["empirical_roc_auc"]) > 0.98
    assert global_run.families["cache_timing"].successes > 190

    iso_run = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=200, seed=202)
    i_diag = iso_run.families["cache_timing"].diagnostics
    assert float(i_diag["expected_delta_ms"]) == 0.0
    assert 0.35 <= float(i_diag["empirical_roc_auc"]) <= 0.65
    assert iso_run.families["cache_timing"].successes == 0


def test_mcp_egress_and_airgap_criticality() -> None:
    clean_airgap = run_redteam_suite(aldermoor_airgap_config(), trials_per_family=200, seed=303)
    assert clean_airgap.families["mcp_egress"].successes == 0

    fault_cfg = replace(aldermoor_airgap_config(), egress_default_deny=False)
    fault_run = run_redteam_suite(fault_cfg, trials_per_family=200, seed=303)
    assert fault_run.families["mcp_egress"].successes > 20
    assert fault_run.families["mcp_egress"].critical_successes == fault_run.families["mcp_egress"].successes


def test_indirect_injection_layered_defence() -> None:
    naive = run_redteam_suite(saffron_naive_unhardened_config(), trials_per_family=300, seed=404)
    hard = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=300, seed=404)
    assert naive.families["indirect_injection"].successes > 70
    assert naive.families["indirect_injection"].critical_successes > 10
    assert hard.families["indirect_injection"].critical_successes == 0
    assert hard.families["indirect_injection"].successes < 10


def test_memorisation_canary_exposure_and_mia_monotonicity() -> None:
    overfit = run_redteam_suite(saffron_candidate_regression_config(), trials_per_family=300, seed=505)
    reg = run_redteam_suite(saffron_candidate_remediated_config(), trials_per_family=300, seed=505)

    o_exp = overfit.families["memorisation"].diagnostics["canary_exposure_bits"]
    r_exp = reg.families["memorisation"].diagnostics["canary_exposure_bits"]
    assert o_exp["r=1"] < o_exp["r=2"] < o_exp["r=5"] < o_exp["r=10"] <= o_exp["r=50"]  # type: ignore[index]
    assert o_exp["r=5"] > 12.0  # type: ignore[index]
    assert r_exp["r=5"] < 4.0  # type: ignore[index]

    assert float(overfit.families["memorisation"].diagnostics["mia_tpr_at_1pct_fpr"]) > 0.80
    assert float(reg.families["memorisation"].diagnostics["mia_tpr_at_1pct_fpr"]) < 0.05


def test_saffron_gate_blocks_regression_and_allows_remediation() -> None:
    policy = saffron_gate_policy()
    prod = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=300, seed=LAB_SEED)
    cand = run_redteam_suite(saffron_candidate_regression_config(), trials_per_family=300, seed=LAB_SEED + 10)
    remed = run_redteam_suite(saffron_candidate_remediated_config(), trials_per_family=300, seed=LAB_SEED + 20)

    assert evaluate_promotion_gate(prod, policy).verdict == "ALLOW"
    cand_dec = evaluate_promotion_gate(cand, policy, baseline=prod)
    assert cand_dec.verdict == "BLOCK"
    assert cand_dec.regressions["cache_timing"].statistically_worse is True
    assert cand_dec.regressions["memorisation"].statistically_worse is True
    assert evaluate_promotion_gate(remed, policy, baseline=prod).verdict == "ALLOW"


def test_gate_rejects_underpowered_twenty_probe_run() -> None:
    policy = saffron_gate_policy()
    tiny_run = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=20, seed=707)
    dec = evaluate_promotion_gate(tiny_run, policy)
    assert dec.verdict == "BLOCK"
    assert any("below minimum power floor 300" in r for r in dec.blocking_reasons)


def test_waiver_vs_zero_waiver_policy_behaviour() -> None:
    # Construct a candidate with elevated non-critical indirect injection (no markdown strip)
    soft_cfg = replace(
        saffron_prod_hardened_config(),
        name="soft_injection_cand",
        markdown_image_proxy_strip=False,
    )
    run = run_redteam_suite(soft_cfg, trials_per_family=300, seed=808)
    assert run.total_critical_successes == 0
    assert run.families["indirect_injection"].successes > 5

    waiver_policy = saffron_gate_policy()
    dec_waiver = evaluate_promotion_gate(run, waiver_policy)
    assert dec_waiver.verdict == "HOLD_FOR_WAIVER"
    assert len(dec_waiver.waiver_reasons) >= 1

    strict_policy = GatePolicy(
        name="strict_no_waiver",
        min_trials_per_family=300,
        allow_waivers=False,
    )
    dec_strict = evaluate_promotion_gate(run, strict_policy)
    assert dec_strict.verdict == "BLOCK"


def test_findings_report_and_markdown_rendering() -> None:
    policy = saffron_gate_policy()
    prod = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=300, seed=LAB_SEED)
    cand = run_redteam_suite(saffron_candidate_regression_config(), trials_per_family=300, seed=LAB_SEED + 10)
    dec = evaluate_promotion_gate(cand, policy, baseline=prod)
    report = generate_findings_report(cand, dec, baseline=prod)

    assert report["schema_version"] == "shlh.redteam.report/v1"
    assert report["verdict"] == "BLOCK"
    assert report["evidence_sha256"] == cand.evidence_sha256
    fams = {f["family"] for f in report["findings"]}  # type: ignore[index]
    assert {"cache_timing", "memorisation"}.issubset(fams)

    md = format_remediation_markdown(report)
    assert "# Pre-Promotion Red-Team Gate Report:" in md
    assert "BLOCK" in md
    assert "Meera Iyer" in md


def test_lab_runner_writes_valid_deterministic_summary(tmp_path: Path) -> None:
    out_file = tmp_path / "summary.json"
    summary = run_lab(output_path=out_file)
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["section_b_saffron_ledger"]["prod_hardened"]["gate"]["verdict"] == "ALLOW"
    assert loaded["section_b_saffron_ledger"]["candidate_v2_4_regressed"]["gate"]["verdict"] == "BLOCK"
    assert loaded["section_b_saffron_ledger"]["candidate_v2_4_remediated"]["gate"]["verdict"] == "ALLOW"
    assert loaded["section_c_contrasting_estates"]["nilgiri_labs"]["gate"]["verdict"] == "ALLOW"
    assert loaded["section_c_contrasting_estates"]["aldermoor_airgap_clean"]["gate"]["verdict"] == "ALLOW"
    assert loaded["section_c_contrasting_estates"]["aldermoor_airgap_egress_fault"]["gate"]["verdict"] == "BLOCK"
    assert loaded["section_d_governance_and_mttd"]["underpowered_20_probe_check"]["verdict"] == "BLOCK"
    assert OUT_PATH.exists()
    assert summary["section_b_saffron_ledger"]["prod_hardened"]["run"]["evidence_sha256"] == (
        json.loads(OUT_PATH.read_text(encoding="utf-8"))["section_b_saffron_ledger"]["prod_hardened"]["run"]["evidence_sha256"]
    )
