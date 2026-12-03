"""Rigorous unit and integration test suite for Unit 29 (shlh.goldenset & Lab R)."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

from shlh.goldenset import (
    AcceptanceContract,
    GoldenItem,
    ItemOutcome,
    OperationalCeilings,
    SevereFailureGate,
    SignOffRecord,
    SliceFloor,
    SliceTarget,
    TAX_RUBRIC_TEXT,
    binomial_cdf,
    build_adjudication_queue,
    build_aldermoor_clinician_ratings,
    build_manifest,
    build_nilgiri_diff_fixture,
    build_saffron_contract_fixture,
    build_saffron_invoice_fixture,
    build_saffron_triage_fixture,
    clopper_pearson_upper,
    cohen_kappa,
    compute_items_merkle_digest,
    detect_cross_split_contamination,
    evaluate_candidate,
    exact_zero_error_n,
    fleiss_kappa,
    handbook_power_reconciliation,
    krippendorff_alpha,
    paired_accuracy_stats,
    paired_mcnemar_sample_size,
    paired_mde,
    paired_power_at_delta,
    rule_of_three_n,
    scan_dataset_pii,
    scan_item_pii,
    unpaired_mde,
    unpaired_sample_size,
    validate_slice_coverage,
    verify_manifest,
    weighted_cohen_kappa,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = CODE_ROOT.parent / "03-figures" / "ch29"
SUMMARY_PATH = CODE_ROOT / "runs" / "ch29" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Schema, SHA-256 versioning, PII scanning & contamination tests
# ---------------------------------------------------------------------------

def test_manifest_merkle_digest_is_order_invariant_and_tamper_evident():
    items = [
        GoldenItem("ID-002", "triage", "held_out", "hi", "standard", "Text B [REDACTED_1]", "gst_urgent"),
        GoldenItem("ID-001", "triage", "dev", "en", "simple", "Text A [REDACTED_2]", "routine_info"),
    ]
    m1 = build_manifest("test_ds", "1.0", "1.0", "Rubric v1", items)
    m2 = build_manifest("test_ds", "1.0", "1.0", "Rubric v1", list(reversed(items)))
    assert m1.items_merkle_sha256 == m2.items_merkle_sha256
    assert m1.manifest_sha256 == m2.manifest_sha256

    ok, errs = verify_manifest(m1, "Rubric v1", items)
    assert ok and errs == []

    # Single-character tamper in item text
    tampered = [items[0], replace(items[1], input_text="Text A [REDACTED_2]!")]
    ok_t, errs_t = verify_manifest(m1, "Rubric v1", tampered)
    assert not ok_t
    assert any("items_merkle_sha256" in e for e in errs_t)

    # Single-character tamper in rubric text
    ok_r, errs_r = verify_manifest(m1, "Rubric v2", items)
    assert not ok_r
    assert any("rubric_sha256" in e for e in errs_r)


def test_duplicate_id_and_invalid_split_rejected():
    dup = [
        GoldenItem("ID-1", "w", "dev", "en", "simple", "abc", "x"),
        GoldenItem("ID-1", "w", "held_out", "en", "simple", "def", "y"),
    ]
    with pytest.raises(ValueError, match="Duplicate item_id"):
        compute_items_merkle_digest(dup)

    bad_split = [GoldenItem("ID-1", "w", "train", "en", "simple", "abc", "x")]
    with pytest.raises(ValueError, match="Invalid split"):
        compute_items_merkle_digest(bad_split)


def test_pii_scanner_detects_all_sensitive_patterns_and_accepts_redacted():
    dirty = GoldenItem(
        item_id="PII-1",
        workload="triage",
        split="dev",
        language="en",
        complexity="simple",
        input_text=(
            "PAN ABCDE1234F GSTIN 27ABCDE1234F1Z5 Aadhaar 2345 6789 0123 "
            "Email cfo@saffronclient.in IBAN DE89370400440532013000 Phone +919820123456"
        ),
        reference_label="gst_urgent",
    )
    hits = scan_item_pii(dirty)
    hit_names = {h.pattern_name for h in hits}
    assert {"indian_pan", "indian_gstin", "indian_aadhaar", "email", "iban", "phone_intl"}.issubset(hit_names)

    clean = GoldenItem(
        item_id="PII-0",
        workload="triage",
        split="dev",
        language="en",
        complexity="simple",
        input_text="PAN [REDACTED_PAN_001] GSTIN [REDACTED_GSTIN_002] Email [REDACTED_EMAIL_003]",
        reference_label="gst_urgent",
    )
    assert scan_item_pii(clean) == []


def test_cross_split_contamination_detects_exact_and_near_duplicates():
    base_text = "Statutory notice under Section 73(1) for input tax credit reconciliation due in seven days."
    near_text = "Statutory notice under Section 73(1) for input tax credit reconciliation due in 7 days."
    distinct_text = "Quarterly address update confirmation with zero tax liability attached to ledger."
    items = [
        GoldenItem("H-1", "triage", "held_out", "en", "standard", base_text, "gst_urgent"),
        GoldenItem("D-1", "triage", "dev", "en", "standard", base_text, "gst_urgent"),
        GoldenItem("D-2", "triage", "dev", "en", "standard", near_text, "gst_urgent"),
        GoldenItem("D-3", "triage", "dev", "en", "standard", distinct_text, "routine_info"),
    ]
    findings = detect_cross_split_contamination(items, jaccard_threshold=0.65)
    match_types = {f.match_type for f in findings}
    assert "exact_text" in match_types
    assert "near_duplicate_shingle" in match_types
    assert all(f.item_b != "D-3" and f.item_a != "D-3" for f in findings)


def test_slice_coverage_validation_passes_saffron_and_rejects_skew():
    fx = build_saffron_triage_fixture()
    cov = validate_slice_coverage(fx.items, fx.slice_targets)
    assert cov["all_passed"] is True
    assert cov["total_items"] == 2000

    # Skewed target requiring 50% Marathi must fail
    bad_target = (SliceTarget("language", "mr", 0.50, 0.02, 500),)
    cov_bad = validate_slice_coverage(fx.items, bad_target)
    assert cov_bad["all_passed"] is False


# ---------------------------------------------------------------------------
# 2. Inter-annotator agreement mathematics
# ---------------------------------------------------------------------------

def test_cohen_kappa_exact_hand_calculation_and_paradox():
    # Classic 2x2 table: [[45, 5], [10, 40]] => n=100, p_o=0.85, p_e=0.50*0.55 + 0.50*0.45 = 0.50
    # kappa = (0.85 - 0.50) / (1 - 0.50) = 0.70 exactly!
    ra = ["A"] * 50 + ["B"] * 50
    rb = ["A"] * 45 + ["B"] * 5 + ["A"] * 10 + ["B"] * 40
    res = cohen_kappa(ra, rb, categories=("A", "B"))
    assert math.isclose(res.observed_agreement, 0.85, abs_tol=1e-12)
    assert math.isclose(res.expected_agreement, 0.50, abs_tol=1e-12)
    assert math.isclose(res.kappa, 0.70, abs_tol=1e-12)
    assert math.isclose(res.pabak, 0.70, abs_tol=1e-12)
    assert res.ci_95_low < res.kappa < res.ci_95_high

    # Rare-event kappa paradox: n=1000, p_o=0.980, prevalence=1.5%
    pa = [1] * 15 + [0] * 985
    pb = [1] * 5 + [0] * 10 + [1] * 10 + [0] * 975
    paradox = cohen_kappa(pa, pb, categories=(0, 1))
    assert math.isclose(paradox.observed_agreement, 0.980, abs_tol=1e-12)
    assert paradox.kappa < 0.35  # collapses despite 98% raw agreement
    assert math.isclose(paradox.pabak, 0.960, abs_tol=1e-12)


def test_weighted_cohen_kappa_ordinal_properties():
    # Off-by-one disagreements penalised less under quadratic than linear only? Actually for d in {0, 1/3}, d^2 = 1/9 < d = 1/3
    ra = [0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3]
    rb = [0, 1, 1, 2, 2, 1, 3, 2, 0, 1, 2, 3]
    kl = weighted_cohen_kappa(ra, rb, weights="linear", min_level=0, max_level=3)
    kq = weighted_cohen_kappa(ra, rb, weights="quadratic", min_level=0, max_level=3)
    assert kq > kl > 0.5
    assert math.isclose(weighted_cohen_kappa(ra, ra, weights="quadratic"), 1.0, abs_tol=1e-12)


def test_fleiss_kappa_perfect_agreement_and_uneven_raters_error():
    perfect = [["a", "a", "a"], ["b", "b", "b"], ["c", "c", "c"], ["a", "a", "a"]]
    res = fleiss_kappa(perfect)
    assert math.isclose(res.kappa, 1.0, abs_tol=1e-12)
    assert res.n_raters == 3

    uneven = [["a", "a", "a"], ["b", "b"]]
    with pytest.raises(ValueError, match="constant 3 raters"):
        fleiss_kappa(uneven)


def test_krippendorff_alpha_handles_missing_data_and_matches_known_example():
    # Krippendorff (2011) canonical reliability matrix with missing values (* = None)
    # 4 coders x 12 units, nominal metric (exact textbook value alpha = 0.7434...)
    # Values coded as integers 1..5
    matrix = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    res_nom = krippendorff_alpha(matrix, metric="nominal", bootstrap_iters=100, seed=42)
    # Textbook exact nominal alpha for this canonical Krippendorff (2011) table is 0.7434
    assert math.isclose(res_nom.alpha, 0.743421, abs_tol=1e-4)
    assert res_nom.n_items_used == 11  # item 12 has only 1 rating -> excluded
    assert res_nom.ci_95_low is not None and res_nom.ci_95_high is not None

    # Interval metric on same canonical table is 0.8489...
    res_int = krippendorff_alpha(matrix, metric="interval")
    assert math.isclose(res_int.alpha, 0.8489, abs_tol=1e-3)


def test_adjudication_queue_identifies_exact_disagreements():
    ids = ["I1", "I2", "I3", "I4"]
    mat = [
        ["a", "b", "c", "a"],
        ["a", "c", None, "a"],
        [None, "b", "c", "b"],
    ]
    q = build_adjudication_queue(ids, mat)
    assert [row["item_id"] for row in q] == ["I2", "I4"]


# ---------------------------------------------------------------------------
# 3. Statistical power, exact binomial bounds & Ch3 reconciliation
# ---------------------------------------------------------------------------

def test_exact_zero_error_and_clopper_pearson_bounds():
    # For k=0, n=300, alpha=0.05: 1 - 0.05^(1/300) = 0.009936 (Rule of Three = 3/300 = 0.010)
    ub_300 = clopper_pearson_upper(0, 300, alpha=0.05)
    assert math.isclose(ub_300, 1.0 - 0.05 ** (1.0 / 300.0), abs_tol=1e-10)
    assert ub_300 < 0.010

    # Verify exact binomial CDF at returned upper bound equals alpha for k > 0
    ub_2_1400 = clopper_pearson_upper(2, 1400, alpha=0.05)
    assert math.isclose(binomial_cdf(2, 1400, ub_2_1400), 0.05, abs_tol=1e-6)
    assert ub_2_1400 > clopper_pearson_upper(0, 1400, alpha=0.05)

    # Exact zero-error n for g* = 0.00117508 (Ch3 displays 2,553 as float; integer ceiling is 2,554)
    assert rule_of_three_n(0.00117508) == 2554
    assert exact_zero_error_n(0.00117508, alpha=0.05) == 2548

    # Boundary conditions
    assert clopper_pearson_upper(10, 10, alpha=0.05) == 1.0
    with pytest.raises(ValueError):
        clopper_pearson_upper(-1, 10, alpha=0.05)
    with pytest.raises(ValueError):
        rule_of_three_n(0.0)


def test_paired_mcnemar_reduces_sample_size_vs_unpaired():
    # At baseline 95% (2*p*(1-p) = 0.095) vs paired discordant rate p_d = 0.030:
    # Pairing cuts required sample size by ~3x!
    n_unpaired = unpaired_sample_size(0.95, 0.015, alpha=0.05, power=0.80, two_sided=True)
    n_paired = paired_mcnemar_sample_size(0.015, 0.030, alpha=0.05, power=0.80, two_sided=True)
    assert n_paired < n_unpaired / 2.5


def test_mde_and_power_round_trip_consistency():
    n = 1400
    p_d = 0.035
    mde = paired_mde(n, p_d, alpha=0.05, power=0.80, two_sided=False)
    pwr = paired_power_at_delta(n, mde, p_d, alpha=0.05, two_sided=False)
    assert math.isclose(pwr, 0.80, abs_tol=1e-3)

    u_mde = unpaired_mde(300, 0.96, alpha=0.05, power=0.80, two_sided=True)
    assert u_mde > 0.04


def test_handbook_power_reconciliation_matches_chapter3_and_adr0002():
    rows = {r.workload: r for r in handbook_power_reconciliation()}

    # Contract review cost arbitrage (g*=0.118 pts) is UNVERIFIABLE on 300 contracts!
    ctr_arb = rows["contract_review_cost_arb"]
    assert ctr_arb.feasible_n == 300
    assert ctr_arb.rule_of_three_n >= 2550
    assert ctr_arb.verifiable_by_rule_of_three is False
    assert ctr_arb.verifiable_at_80pct_power is False
    assert ctr_arb.power_at_gstar_paired_one_sided < 0.10

    # Contract review ADR-0002 EU fallback vs USD 25 manual (g*=6.25 pts) IS verifiable on 300!
    ctr_fb = rows["contract_review_adr0002_fallback"]
    assert ctr_fb.verifiable_by_rule_of_three is True
    assert ctr_fb.verifiable_at_80pct_power is True

    # Invoice extraction (g*=1.236 pts) is verifiable on 2,000 invoices at full 80% power!
    inv = rows["invoice_extraction"]
    assert inv.rule_of_three_n == 243
    assert inv.verifiable_by_rule_of_three is True
    assert inv.verifiable_at_80pct_power is True

    # Tax notice triage (g*=0.263 pts) clears Rule of Three (1,143 <= 2,000)
    tri = rows["tax_notice_triage"]
    assert tri.rule_of_three_n == 1143
    assert tri.verifiable_by_rule_of_three is True


# ---------------------------------------------------------------------------
# 4. Framework 6 Acceptance Contract evaluation & failure-mode tests
# ---------------------------------------------------------------------------

def test_saffron_triage_candidate_a_passes_and_candidate_b_fails_non_compensatory():
    fx = build_saffron_triage_fixture()
    va = evaluate_candidate(
        fx.contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-120b", fx.candidate_pass_outcomes,
    )
    assert va.verdict == "PASS"
    assert va.failed_gates == ()
    assert va.n_evaluated == 1400
    assert va.cost_per_1k_calls_usd < 2.0

    vb = evaluate_candidate(
        fx.contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-20b", fx.candidate_fail_slice_outcomes,
    )
    assert vb.verdict == "FAIL"
    assert "severe_failure:hallucinated_statutory_deadline" in vb.failed_gates
    assert "slice:language=mr" in vb.failed_gates
    # Even though Candidate B is cheaper and has strong EN accuracy, it cannot pass!
    assert vb.cost_per_1k_calls_usd < va.cost_per_1k_calls_usd


def test_governance_blocks_unsigned_or_mismatched_manifest():
    fx = build_saffron_triage_fixture()
    unsigned_contract = replace(fx.contract, sign_off=None)
    v_unsigned = evaluate_candidate(
        unsigned_contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-120b", fx.candidate_pass_outcomes,
    )
    assert v_unsigned.verdict == "BLOCKED_GOVERNANCE"
    assert "governance:owner_sign_off" in v_unsigned.failed_gates

    bad_pin_so = replace(fx.contract.sign_off, dataset_manifest_sha256="0" * 64)  # type: ignore[arg-type]
    bad_pin_contract = replace(fx.contract, sign_off=bad_pin_so)
    v_badpin = evaluate_candidate(
        bad_pin_contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-120b", fx.candidate_pass_outcomes,
    )
    assert v_badpin.verdict == "BLOCKED_GOVERNANCE"
    assert "governance:owner_sign_off" in v_badpin.failed_gates


def test_operational_ceilings_independently_fail_contract():
    fx = build_saffron_triage_fixture()
    # Inflate tokenizer fertility ratio to 1.60x (exceeds 1.25x ceiling)
    bloated_toks = tuple(replace(o, input_tokens=int(o.input_tokens * 1.5)) for o in fx.candidate_pass_outcomes)
    v_fert = evaluate_candidate(
        fx.contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "bloated_tokenizer_model", bloated_toks,
    )
    assert v_fert.verdict == "FAIL"
    assert "operational:token_fertility_ratio" in v_fert.failed_gates

    # Inflate p95 latency above 850 ms
    slow_out = tuple(replace(o, latency_ms=1100.0) for o in fx.candidate_pass_outcomes)
    v_slow = evaluate_candidate(
        fx.contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "slow_model", slow_out,
    )
    assert v_slow.verdict == "FAIL"
    assert "operational:p95_latency_ms" in v_slow.failed_gates


def test_incomplete_paired_outcomes_raises_error():
    fx = build_saffron_triage_fixture()
    with pytest.raises(ValueError, match="Incomplete paired outcomes"):
        evaluate_candidate(
            fx.contract, fx.manifest, fx.items,
            "mid_api", fx.incumbent_outcomes[:-5],
            "gpt-oss-120b", fx.candidate_pass_outcomes,
        )


def test_paired_accuracy_stats_exact_mcnemar():
    inc = [True] * 90 + [False] * 10
    cand = [True] * 85 + [False] * 5 + [True] * 9 + [False] * 1
    # n10 = 5 (inc wins), n01 = 9 (cand wins), delta = +0.04
    st = paired_accuracy_stats(inc, cand)
    assert st["n10_incumbent_wins"] == 5.0
    assert st["n01_candidate_wins"] == 9.0
    assert math.isclose(st["delta"], 0.04, abs_tol=1e-12)
    assert 0.0 <= st["mcnemar_p_two_sided"] <= 1.0


# ---------------------------------------------------------------------------
# 5. Synthetic fixtures & Lab R artifact integrity
# ---------------------------------------------------------------------------

def test_all_five_synthetic_fixtures_are_pii_and_contamination_clean():
    triage = build_saffron_triage_fixture()
    inv_items, inv_m = build_saffron_invoice_fixture()
    ctr_items, ctr_m = build_saffron_contract_fixture()
    nil_items, nil_m = build_nilgiri_diff_fixture()
    ald = build_aldermoor_clinician_ratings()

    for m in (triage.manifest, inv_m, ctr_m, nil_m):
        assert m.pii_clean is True
        assert m.contamination_clean is True

    assert len(inv_items) == 2000
    assert len(ctr_items) == 300
    assert len(nil_items) == 150
    assert len(ald["item_ids"]) == 400
    ka_ord = krippendorff_alpha(ald["rater_matrix"], metric="ordinal")
    assert ka_ord.alpha >= 0.78


def test_lab_r_summary_json_and_figures_exist_and_valid():
    assert SUMMARY_PATH.exists(), "Run labs/ch29/run_ch29.py before running pytest."
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 29
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["integrity_checks"]["triage_manifest_verified"] is True
    assert data["integrity_checks"]["negative_pii_probe_hits"] >= 3
    assert data["integrity_checks"]["negative_contamination_probe_hits"] >= 1
    assert data["acceptance_evaluation"]["verdict_candidate_a"]["verdict"] == "PASS"
    assert data["acceptance_evaluation"]["verdict_candidate_b"]["verdict"] == "FAIL"

    for n in (1, 2, 3):
        for ext in ("svg", "png"):
            p = FIG_DIR / f"fig29-{n}.{ext}"
            assert p.exists() and p.stat().st_size > 2000, f"Missing or tiny figure {p}"


def test_fleiss_kappa_hand_verified_three_rater_example():
    # 4 items x 3 raters across 2 categories {0, 1}:
    # Item 1: (1,1,1) -> P1 = 1.0
    # Item 2: (1,1,0) -> P2 = (4+1-3)/6 = 1/3
    # Item 3: (0,0,0) -> P3 = 1.0
    # Item 4: (0,0,1) -> P4 = 1/3
    # P_bar = (1 + 1/3 + 1 + 1/3)/4 = 2/3; p_1 = 6/12 = 0.5, p_0 = 6/12 = 0.5 => P_e = 0.5
    # kappa = (2/3 - 0.5) / (1 - 0.5) = (1/6) / (1/2) = 1/3 exactly!
    mat = [[1, 1, 1], [1, 1, 0], [0, 0, 0], [0, 0, 1]]
    res = fleiss_kappa(mat, categories=(0, 1))
    assert math.isclose(res.mean_observed_agreement, 2.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(res.expected_agreement, 0.5, abs_tol=1e-12)
    assert math.isclose(res.kappa, 1.0 / 3.0, abs_tol=1e-12)


def test_governance_blocks_pii_dirty_manifest_and_undersized_split():
    fx = build_saffron_triage_fixture()
    dirty_manifest = replace(fx.manifest, pii_clean=False)
    v_pii = evaluate_candidate(
        fx.contract, dirty_manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-120b", fx.candidate_pass_outcomes,
    )
    assert v_pii.verdict == "BLOCKED_GOVERNANCE"
    assert "governance:pii_clean" in v_pii.failed_gates

    high_min_contract = replace(fx.contract, min_held_out_n=5000)
    v_small = evaluate_candidate(
        high_min_contract, fx.manifest, fx.items,
        "mid_api", fx.incumbent_outcomes,
        "gpt-oss-120b", fx.candidate_pass_outcomes,
    )
    assert v_small.verdict == "BLOCKED_GOVERNANCE"
    assert "governance:min_held_out_n" in v_small.failed_gates


def test_krippendorff_alpha_ordinal_penalises_distant_errors_more_than_adjacent():
    # Two matrices with identical nominal disagreement (1 pair disagrees out of 6 items)
    # Adjacent disagreement (0 vs 1) vs extreme disagreement (0 vs 3)
    base_r1 = [0, 0, 1, 2, 3, 3]
    adj_r2 = [0, 1, 1, 2, 3, 3]
    ext_r2 = [0, 3, 1, 2, 3, 3]
    a_adj = krippendorff_alpha([base_r1, adj_r2], metric="ordinal")
    a_ext = krippendorff_alpha([base_r1, ext_r2], metric="ordinal")
    assert a_adj.alpha > a_ext.alpha

