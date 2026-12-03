"""Comprehensive unit & integration test suite for Unit 30 (shlh.benchcritique & lab)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.benchcritique import (
    AUDIT_WEIGHTS,
    ELO_SCALE,
    ModelCardRecord,
    PairwiseMatch,
    audit_model_card,
    bootstrap_bradley_terry,
    compare_leaderboard_vs_task,
    default_model_card_samples,
    default_saffron_candidates,
    expected_win_prob,
    fit_bradley_terry,
    fit_style_controlled_bt,
    generate_synthetic_arena_matches,
    kendall_tau_b,
    mde_two_proportion,
    min_k_percent_score,
    ngram_overlap_audit,
    perplexity_ratio_probe,
    prompt_sensitivity_analysis,
    saturation_headroom_report,
    simulate_goodhart_drift,
    spearman_rho,
    temporal_leakage_audit,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# 1. Bradley-Terry / Elo solver & mathematical invariants
# ---------------------------------------------------------------------------

def test_expected_win_prob_known_elo_anchors() -> None:
    assert math.isclose(expected_win_prob(1200.0, 1200.0), 0.5, abs_tol=1e-12)
    assert math.isclose(expected_win_prob(1600.0, 1200.0), 10.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(expected_win_prob(1200.0, 1600.0), 1.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(
        expected_win_prob(1300.0, 1200.0) + expected_win_prob(1200.0, 1300.0),
        1.0,
        abs_tol=1e-12,
    )


def test_bradley_terry_exact_two_model_closed_form() -> None:
    # 75 wins for A vs 25 wins for B => p = 0.75, theta_A - theta_B = ln(3)
    matches = [PairwiseMatch("A", "B", 1.0)] * 75 + [PairwiseMatch("A", "B", 0.0)] * 25
    thetas, elos, ll = fit_bradley_terry(matches, base_elo=1200.0, l2_reg=1e-9)
    expected_diff_theta = math.log(3.0)
    assert math.isclose(thetas["A"] - thetas["B"], expected_diff_theta, rel_tol=1e-5)
    assert math.isclose(thetas["A"] + thetas["B"], 0.0, abs_tol=1e-10)
    assert math.isclose(elos["A"] - elos["B"], ELO_SCALE * expected_diff_theta, rel_tol=1e-5)
    expected_ll = 75 * math.log(0.75) + 25 * math.log(0.25)
    assert math.isclose(ll, expected_ll, rel_tol=1e-6)


def test_bradley_terry_handles_ties_and_symmetry() -> None:
    matches = [
        PairwiseMatch("M1", "M2", 0.5),
        PairwiseMatch("M2", "M3", 0.5),
        PairwiseMatch("M3", "M1", 0.5),
    ]
    thetas, elos, _ = fit_bradley_terry(matches, base_elo=1250.0)
    for m in ("M1", "M2", "M3"):
        assert math.isclose(thetas[m], 0.0, abs_tol=1e-10)
        assert math.isclose(elos[m], 1250.0, abs_tol=1e-8)


def test_bradley_terry_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fit_bradley_terry([])
    with pytest.raises(ValueError, match="Self-play"):
        fit_bradley_terry([PairwiseMatch("A", "A", 1.0)], models=["A", "B"])
    with pytest.raises(ValueError, match="outcome"):
        fit_bradley_terry([PairwiseMatch("A", "B", 1.5)])


def test_bootstrap_bradley_terry_determinism_and_ci_ordering() -> None:
    true_elos = {"M1": 1380.0, "M2": 1300.0, "M3": 1295.0, "M4": 1180.0}
    styles = {m: {"log_len": 0.0} for m in true_elos}
    matches = generate_synthetic_arena_matches(
        true_elos, styles, {"log_len": 0.0}, matches_per_pair=60, seed=42
    )
    res1, diag1 = bootstrap_bradley_terry(matches, n_bootstrap=100, seed=99)
    res2, diag2 = bootstrap_bradley_terry(matches, n_bootstrap=100, seed=99)
    assert res1 == res2
    assert diag1 == diag2
    for r in res1:
        assert r.ci_low <= r.elo <= r.ci_high
        assert 1 <= r.rank_low <= r.point_rank <= r.rank_high <= len(true_elos)
    assert diag1["resolved_tiers"] >= 2
    assert diag1["overlapping_pairs_count"] >= 1


def test_style_controlled_bt_recovers_verbosity_bias() -> None:
    true_elos = {"QuietStrong": 1320.0, "VerboseWeak": 1260.0, "Baseline": 1290.0}
    styles = {
        "QuietStrong": {"log_len": -0.5, "md": -0.5},
        "VerboseWeak": {"log_len": 1.3, "md": 1.3},
        "Baseline": {"log_len": 0.0, "md": 0.0},
    }
    betas = {"log_len": 0.70, "md": 0.50}
    matches = generate_synthetic_arena_matches(
        true_elos, styles, betas, matches_per_pair=250, tie_band=0.0, seed=7
    )
    fit = fit_style_controlled_bt(matches, style_features=("log_len", "md"), base_elo=1290.0)
    # VerboseWeak gets inflated in raw Elo and drops substantially under style control
    assert fit.raw_elo["VerboseWeak"] > fit.controlled_elo["VerboseWeak"] + 50.0
    assert fit.controlled_elo["QuietStrong"] > fit.controlled_elo["VerboseWeak"]
    assert fit.style_betas["log_len"] > 0.4
    assert fit.style_betas["md"] > 0.25
    assert fit.controlled_log_likelihood > fit.raw_log_likelihood


def test_goodhart_drift_produces_inverted_u_utility() -> None:
    pts = simulate_goodhart_drift()
    proxies = [p.proxy_leaderboard_score for p in pts]
    utilities = [p.true_task_utility for p in pts]
    # Proxy climbs monotonically while true utility peaks strictly in the interior and falls
    assert all(proxies[i] <= proxies[i + 1] + 1e-12 for i in range(len(proxies) - 1))
    peak_idx = max(range(len(utilities)), key=lambda i: utilities[i])
    assert 0 < peak_idx < len(utilities) - 1
    assert utilities[-1] < utilities[peak_idx]
    assert pts[-1].divergence_gap > pts[0].divergence_gap


# ---------------------------------------------------------------------------
# 2. Contamination, Min-K%, temporal leakage, saturation & prompt sensitivity
# ---------------------------------------------------------------------------

def test_ngram_overlap_audit_exact_detection() -> None:
    eval_items = [
        ("the quick brown fox jumps over the lazy dog", True),
        ("another completely unseen tax compliance question for pune office", False),
        ("yet another fresh unseen invoice validation test item here", True),
    ]
    corpus = ["web snippet containing the quick brown fox jumps over the lazy dog verbatim"]
    rep = ngram_overlap_audit(eval_items, corpus, n=6)
    assert rep.contaminated_items == 1
    assert rep.clean_items == 2
    assert math.isclose(rep.contamination_rate, 1.0 / 3.0)
    assert math.isclose(rep.contaminated_accuracy, 1.0)
    assert math.isclose(rep.clean_accuracy, 0.5)
    assert math.isclose(rep.raw_accuracy, 2.0 / 3.0)
    assert math.isclose(rep.contamination_lift_pp, (2.0 / 3.0 - 0.5) * 100.0)


def test_min_k_percent_and_perplexity_ratio_probe() -> None:
    lp_orig = [-0.1, -0.2, -0.3, -0.4, -0.5]
    # Bottom 20% of 5 tokens is 1 token: -0.5
    assert math.isclose(min_k_percent_score(lp_orig, 20.0), -0.5)
    # Bottom 40% of 5 tokens is 2 tokens: mean(-0.5, -0.4) = -0.45
    assert math.isclose(min_k_percent_score(lp_orig, 40.0), -0.45)

    lp_para = [-1.0, -1.2, -1.5, -2.0, -2.5]
    probe = perplexity_ratio_probe(lp_orig, lp_para)
    assert probe["ppl_paraphrase"] > probe["ppl_original"]
    assert probe["ppl_ratio"] > 3.0
    assert probe["min_20pct_gap"] > 1.5


def test_min_k_percent_validation() -> None:
    with pytest.raises(ValueError):
        min_k_percent_score([], 20.0)
    with pytest.raises(ValueError):
        min_k_percent_score([-0.5, 0.2], 20.0)
    with pytest.raises(ValueError):
        min_k_percent_score([-0.5], 0.0)


def test_wilson_ci_and_temporal_leakage_audit() -> None:
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    lo0, hi0 = wilson_ci(0, 50)
    assert lo0 == 0.0 and hi0 > 0.0

    items = [("2025-06-01", True)] * 90 + [("2025-06-02", False)] * 10
    items += [("2026-04-01", True)] * 60 + [("2026-04-02", False)] * 40
    rep = temporal_leakage_audit(items, cutoff_date="2025-12-31")
    assert rep.pre_count == 100 and rep.post_count == 100
    assert math.isclose(rep.leakage_drop_pp, 30.0, abs_tol=1e-9)
    assert rep.z_stat > 4.5
    assert rep.p_value_two_sided < 1e-5


def test_mde_and_saturation_headroom_report() -> None:
    mde_unp = mde_two_proportion(0.90, 164, paired_corr=0.0)
    mde_pair = mde_two_proportion(0.90, 164, paired_corr=0.5)
    assert math.isclose(mde_pair / mde_unp, math.sqrt(0.5), rel_tol=1e-9)

    sat = saturation_headroom_report(
        "MMLU-Noisy", n_items=1000, top_score=0.94, runner_up_score=0.93, noise_floor_error=0.065
    )
    assert sat.above_clean_ceiling is True
    assert sat.effective_headroom_pp < 0.0
    assert sat.statistically_separable_unpaired is False


def test_prompt_sensitivity_detects_swings_and_rank_flips() -> None:
    scores = {
        "Alpha": {"tmpl_a": 88.0, "tmpl_b": 80.0},
        "Beta": {"tmpl_a": 85.0, "tmpl_b": 86.0},
    }
    summary = prompt_sensitivity_analysis(scores)
    assert math.isclose(summary.per_model_swing_pp["Alpha"], 8.0)
    assert math.isclose(summary.per_model_swing_pp["Beta"], 1.0)
    assert summary.total_rank_flips == 1
    assert summary.template_pair_rank_flips["tmpl_a vs tmpl_b"] == 1


# ---------------------------------------------------------------------------
# 3. Rank correlation, selection regret & model-card governance audits
# ---------------------------------------------------------------------------

def test_spearman_and_kendall_exact_values() -> None:
    # Perfect positive and perfect negative rank orders
    x = [10.0, 20.0, 30.0, 40.0, 50.0]
    y_pos = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_neg = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert math.isclose(spearman_rho(x, y_pos), 1.0, abs_tol=1e-12)
    assert math.isclose(spearman_rho(x, y_neg), -1.0, abs_tol=1e-12)
    assert math.isclose(kendall_tau_b(x, y_pos), 1.0, abs_tol=1e-12)
    assert math.isclose(kendall_tau_b(x, y_neg), -1.0, abs_tol=1e-12)

    # Tie handling stays bounded in [-1, 1]
    assert -1.0 <= spearman_rho([1, 1, 2, 3], [1, 2, 2, 4]) <= 1.0
    assert -1.0 <= kendall_tau_b([1, 1, 2, 3], [1, 2, 2, 4]) <= 1.0


def test_saffron_candidates_show_negative_rank_correlation_and_high_regret() -> None:
    cands = default_saffron_candidates()
    inv = compare_leaderboard_vs_task(
        cands,
        "saffron_invoice",
        public_metric="public_composite_score",
        task_metric="invoice_utility_score",
        monthly_volume=1_200_000,
        error_unit_cost_usd=0.37,
    )
    assert inv.spearman_rho < -0.5
    assert inv.kendall_tau_b < -0.4
    assert inv.public_top1_model == "ChatterMax-72B-Arena"
    assert inv.task_top1_model == "Gemma-4-31B"
    assert inv.top1_regret_pp > 20.0
    assert inv.monthly_error_cost_regret_usd > 90_000.0


def test_nilgiri_candidates_box_fit_and_json_diff_regret() -> None:
    cands = default_saffron_candidates()
    nil = compare_leaderboard_vs_task(
        cands,
        "nilgiri_diff",
        public_metric="arena_elo_raw",
        task_metric="nilgiri_json_diff_pass_pct",
    )
    assert nil.public_top1_model == "ChatterMax-72B-Arena"
    assert nil.task_top1_model == "Qwen3.6-35B-A3B"
    assert nil.spearman_rho < -0.5
    best = next(c for c in cands if c.model == nil.task_top1_model)
    assert best.fits_nilgiri_box is True
    assert best.weights_gb_4bit < 96.0


def test_audit_weights_sum_to_100_and_verdict_thresholds() -> None:
    assert math.isclose(sum(w for _, w in AUDIT_WEIGHTS.values()), 100.0, abs_tol=1e-12)
    samples = default_model_card_samples()
    res = [audit_model_card(s) for s in samples]
    # ChatterMax blog card fails both Saffron and Aldermoor
    assert res[0].score_0_to_100 < 20.0
    assert res[0].verdict_saffron == "REJECT_UNVERIFIED_CLAIM"
    assert res[0].verdict_aldermoor == "REJECT_CHANGE_BOARD_BAN"
    # Standard hub card: conditional for Saffron, banned by Aldermoor (missing contamination audit)
    assert res[1].verdict_saffron == "CONDITIONAL_REQUIRES_RETEST"
    assert res[1].verdict_aldermoor == "REJECT_CHANGE_BOARD_BAN"
    assert "contamination_audit_reported" in res[1].blocking_defects
    # Complete Aldermoor dossier passes both
    assert math.isclose(res[2].score_0_to_100, 100.0)
    assert res[2].verdict_saffron == "ADMIT_TO_GOLDEN_SET"
    assert res[2].verdict_aldermoor == "ADMIT_TO_AIRGAP_DOSSIER"


def test_model_card_single_missing_mandatory_blocks_aldermoor() -> None:
    almost_perfect = ModelCardRecord(
        model_name="Almost-Clean",
        vendor="TestLab",
        harness_version_pinned=True,
        prompt_template_disclosed=True,
        decoding_params_disclosed=True,
        quantisation_precision_disclosed=True,
        hardware_engine_disclosed=True,
        context_kv_dtype_disclosed=True,
        contamination_audit_reported=True,
        uncertainty_or_seeds_reported=True,
        noise_floor_acknowledged=True,
        matched_baseline_harness=True,
        failure_slices_reported=True,
        licence_and_sha256_pinned=False,  # Single missing Aldermoor mandatory gate
    )
    audit = audit_model_card(almost_perfect)
    assert math.isclose(audit.score_0_to_100, 92.0)
    assert audit.verdict_aldermoor == "REJECT_CHANGE_BOARD_BAN"
    assert audit.blocking_defects == ("licence_and_sha256_pinned",)


# ---------------------------------------------------------------------------
# 4. End-to-end Lab CLI & summary.json schema verification
# ---------------------------------------------------------------------------

def test_lab_runner_cli_executes_and_writes_valid_summary(tmp_path: Path) -> None:
    code_root = Path(__file__).resolve().parents[1]
    lab_script = code_root / "labs" / "ch30" / "run_ch30.py"
    out_file = tmp_path / "summary.json"
    env = {"PYTHONPATH": str(code_root), "SHLH_CH30_SUMMARY": str(out_file)}

    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(code_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert out_file.exists()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["unit"] == 30
    assert data["consolidated_section"] == "22.2"
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    for key in (
        "section_a_arena",
        "section_b_goodhart",
        "section_c_contamination",
        "section_d_saturation",
        "section_e_prompt_sensitivity",
        "section_f_rank_correlation",
        "section_g_model_card_audits",
    ):
        assert key in data

    # Verify Arena style-control shift is strongly negative for ChatterMax
    shift = data["section_a_arena"]["style_controlled"]["elo_shift"]["ChatterMax-72B-Arena"]
    assert shift < -50.0
    # Verify contamination lift is positive
    assert data["section_c_contamination"]["ngram_audit"]["contamination_lift_pp"] > 3.0
    # Verify temporal leakage drop is statistically significant
    assert data["section_c_contamination"]["temporal_leakage"]["p_value_two_sided"] < 0.01
    # Verify prompt sensitivity swing exceeds 8 pp
    assert data["section_e_prompt_sensitivity"]["summary"]["max_swing_pp"] >= 8.0


def test_temporal_leakage_rejects_missing_stratum() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        temporal_leakage_audit([("2025-05-01", True), ("2025-08-01", False)], cutoff_date="2025-12-31")


def test_prompt_sensitivity_rejects_mismatched_templates() -> None:
    bad = {"M1": {"t1": 80.0, "t2": 82.0}, "M2": {"t1": 79.0, "t3": 81.0}}
    with pytest.raises(ValueError, match="mismatched"):
        prompt_sensitivity_analysis(bad)


def test_saturation_rejects_invalid_noise_and_ordering() -> None:
    with pytest.raises(ValueError):
        saturation_headroom_report("Bad", 100, 0.80, 0.85, 0.05)
    with pytest.raises(ValueError):
        saturation_headroom_report("Bad", 100, 0.90, 0.85, 0.60)

