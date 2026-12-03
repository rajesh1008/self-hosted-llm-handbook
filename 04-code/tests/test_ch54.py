"""Comprehensive pytest suite for Unit 54: Data for specialisation (shlh.traindata)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.traindata import (  # noqa: E402
    ConsentGate,
    ConsentPolicy,
    ContaminationAuditor,
    DatasetCard,
    FilterConfig,
    MinHashLSH,
    PIIRedactor,
    QualityFilter,
    SourceRecord,
    SplitManifest,
    build_dataset_card,
    compute_gstin_check_digit,
    compute_iban_check_digits,
    compute_merkle_root,
    compute_verhoeff_check_digit,
    contamination_score_inflation,
    digest_jsonl_records,
    evaluate_dpdp_checklist,
    evaluate_gdpr_checklist,
    exact_deduplicate,
    exact_jaccard,
    lsh_match_probability,
    lsh_signature_memory_bytes,
    lsh_threshold,
    required_audit_sample_size,
    residual_pii_upper_bound,
    shannon_char_entropy,
    simulate_model_collapse,
    synthetic_rejection_sampling_economics,
    validate_dataset_card,
    verify_dataset_card_signature,
    verify_gstin,
    verify_iban,
    verify_verhoeff,
    word_shingles,
)


# ---------------------------------------------------------------------------
# 1. Consent & Purpose-Limitation Gate Tests
# ---------------------------------------------------------------------------

def test_consent_gate_blocks_2026_client_for_training_but_allows_eval() -> None:
    rec = SourceRecord(
        record_id="r1",
        document_id="d1",
        source_type="client_production",
        jurisdiction="IN",
        text="Invoice text",
        engagement_letter_version="2026-standard",
        client_training_consent=False,
    )
    train_gate = ConsentGate(ConsentPolicy(target_purpose="training"))
    eval_gate = ConsentGate(ConsentPolicy(target_purpose="evaluation", require_explicit_training_consent=False))

    d_train = train_gate.evaluate(rec)
    d_eval = eval_gate.evaluate(rec)
    assert not d_train.admitted
    assert d_train.reason_code == "BLOCK_ENGAGEMENT_LETTER_SILENT"
    assert d_eval.admitted
    assert d_eval.reason_code == "ADMIT_CLIENT_EVALUATION"


def test_consent_gate_blocks_withdrawn_consent_even_with_2027_letter() -> None:
    rec = SourceRecord(
        record_id="r2",
        document_id="d2",
        source_type="client_production",
        jurisdiction="IN",
        text="Invoice text",
        engagement_letter_version="2027-renewal-v1",
        client_training_consent=True,
        consent_withdrawn=True,
    )
    gate = ConsentGate(ConsentPolicy(target_purpose="training"))
    dec = gate.evaluate(rec)
    assert not dec.admitted
    assert dec.reason_code == "BLOCK_CONSENT_WITHDRAWN"


def test_consent_gate_aldermoor_health_and_nilgiri_licence_rules() -> None:
    ehr_unpseudo = SourceRecord(
        "e1", "ed1", "clinical_ehr", "EU", "EHR text",
        special_category_health=True, pseudonymised_upstream=False,
        dpia_approved=True, client_training_consent=True,
    )
    ehr_good = SourceRecord(
        "e2", "ed2", "clinical_ehr", "EU", "EHR text",
        special_category_health=True, pseudonymised_upstream=True,
        dpia_approved=True, client_training_consent=True,
    )
    ald_gate = ConsentGate(ConsentPolicy(target_purpose="training", allowed_jurisdictions=("EU",)))
    assert ald_gate.evaluate(ehr_unpseudo).reason_code == "BLOCK_UNPSEUDONYMISED_HEALTH"
    assert ald_gate.evaluate(ehr_good).admitted

    gpl_diff = SourceRecord("n1", "nd1", "public_diff", "IN", "diff", licence_id="GPL-3.0")
    mit_diff = SourceRecord("n2", "nd2", "public_diff", "IN", "diff", licence_id="MIT")
    nil_gate = ConsentGate(ConsentPolicy(target_purpose="training"))
    assert not nil_gate.evaluate(gpl_diff).admitted
    assert nil_gate.evaluate(mit_diff).admitted


def test_consent_gate_invalid_purpose_raises() -> None:
    with pytest.raises(ValueError):
        ConsentGate(ConsentPolicy(target_purpose="marketing"))


# ---------------------------------------------------------------------------
# 2. Mathematical Checksums & Deterministic PII Redaction Tests
# ---------------------------------------------------------------------------

def test_verhoeff_aadhaar_checksum_exactness() -> None:
    base11 = "34829104726"
    chk = compute_verhoeff_check_digit(base11)
    valid = base11 + chk
    assert verify_verhoeff(valid)
    assert verify_verhoeff(f"{valid[:4]} {valid[4:8]} {valid[8:]}")
    # Single-digit corruption MUST fail Verhoeff
    corrupted = valid[:5] + str((int(valid[5]) + 1) % 10) + valid[6:]
    assert not verify_verhoeff(corrupted)
    # Adjacent transposition MUST fail Verhoeff
    transposed = valid[:4] + valid[5] + valid[4] + valid[6:]
    if transposed != valid:
        assert not verify_verhoeff(transposed)
    # Leading 0 or 1 is never a valid Aadhaar
    assert not verify_verhoeff("1" + base11[1:] + compute_verhoeff_check_digit("1" + base11[1:]))


def test_gstin_mod36_and_iban_mod97_checksums() -> None:
    prefix14 = "27AABCS1429B1Z"
    gstin = prefix14 + compute_gstin_check_digit(prefix14)
    assert verify_gstin(gstin)
    assert not verify_gstin("98" + gstin[2:])  # invalid Indian state code 98
    assert not verify_gstin(prefix14 + ("0" if gstin[-1] != "0" else "1"))

    bban = "370400440532013000"
    chk = compute_iban_check_digits("DE", bban)
    iban = f"DE{chk}{bban}"
    assert iban == "DE89370400440532013000"  # Official ISO 13616 / Bundesbank reference IBAN!
    assert verify_iban(iban)
    assert not verify_iban("DE00370400440532013000")


def test_pii_redactor_gstin_precedence_and_format_preserving_coreference() -> None:
    prefix14 = "27AABCS1429B1Z"
    gstin = prefix14 + compute_gstin_check_digit(prefix14)
    aadhaar_base = "45918273645"
    aadhaar = aadhaar_base + compute_verhoeff_check_digit(aadhaar_base)
    text = (
        f"Header GSTIN {gstin} matches footer GSTIN {gstin}; "
        f"director Aadhaar {aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]} "
        f"and IBAN DE89370400440532013000, SSN 123-45-6789, email test@saffron.in."
    )
    redactor = PIIRedactor(secret_salt=b"unit-test-salt-1", verify_checksums=True)
    res = redactor.redact(text, mode="pseudonymise")

    # GSTIN must NOT be split into an embedded IN_PAN match
    assert res.counts_by_type["IN_GSTIN"] == 2
    assert "IN_PAN" not in res.counts_by_type
    assert res.counts_by_type["IN_AADHAAR"] == 1
    assert res.counts_by_type["EU_IBAN"] == 1
    assert res.counts_by_type["US_SSN"] == 1
    assert res.counts_by_type["EMAIL"] == 1

    # Coreference + checksum validity + state preservation
    gstin_reps = [m.replacement for m in res.matches if m.entity_type == "IN_GSTIN"]
    assert gstin_reps[0] == gstin_reps[1]
    assert gstin_reps[0] != gstin
    assert gstin_reps[0][:2] == "27"
    assert verify_gstin(gstin_reps[0])

    aadhaar_rep = [m.replacement for m in res.matches if m.entity_type == "IN_AADHAAR"][0]
    assert verify_verhoeff(aadhaar_rep)
    assert aadhaar_rep != f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"

    iban_rep = [m.replacement for m in res.matches if m.entity_type == "EU_IBAN"][0]
    assert verify_iban(iban_rep)
    assert iban_rep.startswith("DE")


def test_pii_redactor_rejects_bad_mode_and_filters_decoy_numbers() -> None:
    redactor = PIIRedactor(verify_checksums=True)
    with pytest.raises(ValueError):
        redactor.redact("hello", mode="encrypt")
    # Invalid 12-digit number must NOT match as Aadhaar
    valid = "56781234901" + compute_verhoeff_check_digit("56781234901")
    bad_num = valid[:11] + str((int(valid[-1]) + 3) % 10)
    res = redactor.redact(f"Order ref {bad_num} dispatched", mode="mask")
    assert len(res.matches) == 0


def test_residual_pii_clopper_pearson_and_sample_size() -> None:
    # Exact 95% bound for 0 leaks in 598 records <= 0.005
    n_req = required_audit_sample_size(0.005, 0.95)
    assert n_req == 598
    assert residual_pii_upper_bound(n_req, 0, 0.95) <= 0.005
    assert residual_pii_upper_bound(n_req - 1, 0, 0.95) > 0.005
    # Exact formula check for N=299
    assert math.isclose(residual_pii_upper_bound(299, 0, 0.95), 1.0 - 0.05 ** (1.0 / 299.0), rel_tol=1e-9)
    # 1 leak bound must strictly exceed 0 leak bound
    assert residual_pii_upper_bound(600, 1, 0.95) > residual_pii_upper_bound(600, 0, 0.95)


# ---------------------------------------------------------------------------
# 3. Exact Dedup, MinHash / LSH Banding Math & Memory Tests
# ---------------------------------------------------------------------------

def test_lsh_banding_probability_and_threshold_exact_math() -> None:
    # P(match | s=0) == 0, P(match | s=1) == 1
    assert lsh_match_probability(0.0, 16, 8) == 0.0
    assert lsh_match_probability(1.0, 16, 8) == 1.0
    # Inflection threshold t* = (1/16)^(1/8) = 2^(-4/8) = 1/sqrt(2) ≈ 0.70710678
    assert math.isclose(lsh_threshold(16, 8), 1.0 / math.sqrt(2.0), rel_tol=1e-9)
    # Closed-form check at s=0.80, b=16, r=8
    expected = 1.0 - (1.0 - 0.80 ** 8) ** 16
    assert math.isclose(lsh_match_probability(0.80, 16, 8), expected, rel_tol=1e-12)
    # Monotonicity in s
    assert lsh_match_probability(0.5, 16, 8) < lsh_match_probability(0.7, 16, 8) < lsh_match_probability(0.9, 16, 8)


def test_lsh_signature_memory_decimal_vs_binary_units() -> None:
    mem = lsh_signature_memory_bytes(1_000_000, 16, 8, bytes_per_hash=8)
    assert mem["raw_bytes"] == 1_024_000_000.0
    assert math.isclose(mem["decimal_mb"], 1024.0, rel_tol=1e-9)
    assert math.isclose(mem["binary_mib"], 1_024_000_000.0 / (1024.0 ** 2), rel_tol=1e-9)
    assert mem["decimal_gb"] > mem["binary_gib"]  # 1.024 GB vs 0.9537 GiB


def test_exact_dedup_and_minhash_lsh_near_dedup() -> None:
    base = "tax invoice issued by deccan precision components pune for industrial hydraulic manifold unit net payable"
    records = [
        ("a", base),
        ("b", "  TAX   INVOICE issued by Deccan Precision Components Pune for industrial hydraulic manifold unit net payable "),
        ("c", base + " verified"),
        ("d", "completely unrelated clinical coding discharge summary for respiratory observation ward leipzig hospital"),
    ]
    ex = exact_deduplicate(records)
    assert ex.kept_ids == ("a", "c", "d")
    assert ex.dropped_ids == ("b",)

    lsh = MinHashLSH(bands=16, rows_per_band=8, shingle_k=4, jaccard_threshold=0.75, seed=42)
    near = lsh.deduplicate([(r_id, txt) for r_id, txt in records if r_id in ex.kept_ids])
    assert exact_jaccard(word_shingles(base, 4), word_shingles(base + " verified", 4)) >= 0.75
    assert "a" in near.kept_ids and "d" in near.kept_ids
    assert "c" in near.dropped_ids


# ---------------------------------------------------------------------------
# 4. Quality Filter, Decontamination & Score-Inflation Tests
# ---------------------------------------------------------------------------

def test_quality_filter_catches_repetition_short_and_schema_defects() -> None:
    qf = QualityFilter(FilterConfig(required_json_keys=("invoice_number", "total_amount")))
    good_text = (
        "Tax Invoice INV-2027-0101 raised by Sahyadri Hydraulics Pune for precision valve assembly "
        "under HSN 8481 taxable value INR 45200.00 plus eighteen percent GST."
    )
    assert qf.check("ok", good_text, {"invoice_number": "INV-2027-0101", "total_amount": 53336.0}).passed
    assert not qf.check("short", "inv ok", {"invoice_number": "1", "total_amount": 10}).passed
    rep_dec = qf.check("rep", "INVOICE TOTAL " * 40, {"invoice_number": "1", "total_amount": 10})
    assert not rep_dec.passed
    assert "REPETITIVE_COMPRESSION" in rep_dec.reasons
    bad_schema = qf.check("neg", good_text, {"invoice_number": "INV-1", "total_amount": -5.0})
    assert not bad_schema.passed
    assert "SCHEMA_INVALID_AMOUNT" in bad_schema.reasons
    assert shannon_char_entropy("aaaaaaa") == 0.0


def test_contamination_auditor_catches_all_four_channels() -> None:
    golden = [
        {"record_id": "g0", "document_id": "doc-g0", "entity_id": "ent-g0", "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"},
        {"record_id": "g1", "document_id": "doc-g1", "entity_id": "ent-g1", "text": "one two three four five six seven eight nine ten eleven twelve"},
    ]
    train = [
        {"record_id": "t_clean", "document_id": "doc-t0", "entity_id": "ent-t0", "text": "completely fresh synthetic invoice record for pune precision supplier"},
        {"record_id": "t_doc", "document_id": "doc-g0", "entity_id": "ent-t1", "text": "different text but shared document identifier"},
        {"record_id": "t_ent", "document_id": "doc-t2", "entity_id": "ent-g1", "text": "different text but shared client vendor entity identifier"},
        {"record_id": "t_exact", "document_id": "doc-t3", "entity_id": "ent-t3", "text": golden[0]["text"]},
        {"record_id": "t_ngram", "document_id": "doc-t4", "entity_id": "ent-t4", "text": "prefix text one two three four five six seven eight nine suffix text"},
    ]
    auditor = ContaminationAuditor(ngram_k=8, min_ngram_hits=1)
    rep = auditor.audit(train, golden)
    assert rep.clean_train_ids == ("t_clean",)
    channels = {h.channel for h in rep.hits}
    assert {"DOCUMENT_ID", "ENTITY_ID", "EXACT_SHA256", "NGRAM_OVERLAP"}.issubset(channels)


def test_contamination_score_inflation_formula() -> None:
    res = contamination_score_inflation(clean_accuracy=0.890, memorised_accuracy=0.995, contamination_rate=0.10)
    assert math.isclose(res["observed_accuracy"], 0.9005, rel_tol=1e-9)
    assert math.isclose(res["illusory_lift_pp"], 1.05, rel_tol=1e-9)
    with pytest.raises(ValueError):
        contamination_score_inflation(1.2, 0.99, 0.1)


# ---------------------------------------------------------------------------
# 5. Synthetic Rejection Sampling & Model-Collapse Tests
# ---------------------------------------------------------------------------

def test_synthetic_rejection_sampling_economics() -> None:
    econ = synthetic_rejection_sampling_economics(
        target_kept_examples=10_000,
        schema_pass_rate=0.92,
        verifier_pass_rate=0.60,
        duplicate_rate=0.12,
        prompt_tokens_per_call=1_800,
        output_tokens_per_call=420,
        input_usd_per_mtok=2.0,
        output_usd_per_mtok=10.0,
        inr_per_usd=90.0,
    )
    expected_yield = 0.92 * 0.60 * 0.88
    assert math.isclose(econ["effective_yield"], expected_yield, rel_tol=1e-9)
    assert econ["raw_teacher_calls"] == math.ceil(10_000 / expected_yield)
    assert math.isclose(econ["total_inr"], econ["total_usd"] * 90.0, rel_tol=1e-9)


def test_model_collapse_pure_synthetic_erodes_tail_vs_real_anchor() -> None:
    pure = simulate_model_collapse(generations=10, sample_size=500, real_anchor_fraction=0.0, seed=20261203)
    anchored = simulate_model_collapse(generations=10, sample_size=500, real_anchor_fraction=0.50, seed=20261203)
    assert pure[0]["surviving_tail_classes"] == 10.0
    assert pure[-1]["surviving_tail_classes"] == 0.0
    assert anchored[-1]["surviving_tail_classes"] >= 8.0
    assert anchored[-1]["entropy_retention"] > pure[-1]["entropy_retention"]
    # Verify exact analytical Gaussian variance decay at g=10 for M=500
    assert math.isclose(pure[10]["analytical_gaussian_variance_ratio"], (1.0 - 1.0 / 500.0) ** 10, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 6. Cryptographic Dataset Card, Merkle Root & DPDP/GDPR Tests
# ---------------------------------------------------------------------------

def test_merkle_root_and_jsonl_digest_determinism() -> None:
    d1 = digest_jsonl_records([{"b": 2, "a": 1}])
    d2 = digest_jsonl_records([{"a": 1, "b": 2}])
    assert d1 == d2  # canonical key-order invariance
    root_a = compute_merkle_root([d1, d2])
    root_b = compute_merkle_root([d1, d2])
    assert root_a == root_b
    assert len(root_a) == 64


def test_dataset_card_sealing_tamper_detection_and_governance_blocks() -> None:
    key = b"test-secret-key"
    splits = (
        SplitManifest("train", 100, "a" * 64),
        SplitManifest("validation", 20, "b" * 64),
        SplitManifest("golden_eval", 50, "c" * 64),
    )
    dpdp = evaluate_dpdp_checklist(
        itemised_notice_and_consent=True,
        purpose_limited_to_training=True,
        withdrawal_and_erasure_lineage_ready=True,
        excludes_childrens_data=True,
        pii_redacted_or_synthetic_only=True,
    )
    gdpr = evaluate_gdpr_checklist(
        documented_controller_instruction=True,
        lawful_basis_art6_recorded=True,
        art9_health_data_absent_or_cleared=True,
        pseudonymised_or_anonymised_recital26=True,
        dpia_art35_completed=True,
        eu_residency_and_transfer_cleared=True,
    )
    card = build_dataset_card(
        dataset_id="ds-1",
        version="1.0.0",
        created_utc="2027-01-15T00:00:00Z",
        organisation="Saffron Ledger Services (fictional)",
        purpose="supervised_finetuning",
        intended_base_model="Gemma-4-31B",
        source_manifest_sha256="1" * 64,
        pipeline_code_sha256="2" * 64,
        pii_redaction_mode="pseudonymise",
        pii_residual_upper_bound_95=0.005,
        dedup_bands=16,
        dedup_rows=8,
        dedup_jaccard_threshold=0.80,
        decontamination_hits=0,
        synthetic_fraction=0.70,
        teacher_model_licence="Apache-2.0",
        splits=splits,
        dpdp_review=dpdp,
        gdpr_review=gdpr,
        signing_key=key,
    )
    ok, errs = validate_dataset_card(card, key, require_dpdp_pass=True, require_gdpr_pass=True)
    assert ok and errs == []
    assert verify_dataset_card_signature(card, key)
    assert not verify_dataset_card_signature(card, b"wrong-key")

    # Mutate one field -> signature MUST fail
    bad_dict = asdict(card)
    bad_dict["decontamination_hits"] = 1
    tampered = DatasetCard(
        **{**bad_dict, "splits": card.splits, "dpdp_review": card.dpdp_review, "gdpr_review": card.gdpr_review}
    )
    assert not verify_dataset_card_signature(tampered, key)
    ok2, errs2 = validate_dataset_card(tampered, key)
    assert not ok2
    assert "INVALID_CRYPTOGRAPHIC_SIGNATURE" in errs2


def test_dpdp_and_gdpr_checklists_contain_educational_disclaimer_and_block_on_missing_basis() -> None:
    dpdp = evaluate_dpdp_checklist(
        itemised_notice_and_consent=False,
        purpose_limited_to_training=False,
        withdrawal_and_erasure_lineage_ready=True,
        excludes_childrens_data=True,
        pii_redacted_or_synthetic_only=False,
    )
    gdpr = evaluate_gdpr_checklist(
        documented_controller_instruction=False,
        lawful_basis_art6_recorded=True,
        art9_health_data_absent_or_cleared=False,
        pseudonymised_or_anonymised_recital26=True,
        dpia_art35_completed=True,
        eu_residency_and_transfer_cleared=True,
    )
    assert dpdp.verdict == "BLOCK"
    assert gdpr.verdict == "BLOCK"
    assert "not legal advice" in dpdp.disclaimer.lower()
    assert "not legal advice" in gdpr.disclaimer.lower()


def test_dataset_card_blocks_restricted_teacher_licence_and_missing_splits() -> None:
    key = b"k"
    only_train = (SplitManifest("train", 10, "a" * 64),)
    dpdp = evaluate_dpdp_checklist(
        itemised_notice_and_consent=True,
        purpose_limited_to_training=True,
        withdrawal_and_erasure_lineage_ready=True,
        excludes_childrens_data=True,
        pii_redacted_or_synthetic_only=True,
    )
    gdpr = evaluate_gdpr_checklist(
        documented_controller_instruction=True,
        lawful_basis_art6_recorded=True,
        art9_health_data_absent_or_cleared=True,
        pseudonymised_or_anonymised_recital26=True,
        dpia_art35_completed=True,
        eu_residency_and_transfer_cleared=True,
    )
    card = build_dataset_card(
        dataset_id="bad-ds",
        version="0.1",
        created_utc="2027-01-01T00:00:00Z",
        organisation="Test",
        purpose="supervised_finetuning",
        intended_base_model="ModelX",
        source_manifest_sha256="1" * 64,
        pipeline_code_sha256="2" * 64,
        pii_redaction_mode="mask",
        pii_residual_upper_bound_95=0.005,
        dedup_bands=16,
        dedup_rows=8,
        dedup_jaccard_threshold=0.80,
        decontamination_hits=0,
        synthetic_fraction=0.5,
        teacher_model_licence="PROPRIETARY_NO_DISTILL",
        splits=only_train,
        dpdp_review=dpdp,
        gdpr_review=gdpr,
        signing_key=key,
    )
    ok, errs = validate_dataset_card(card, key)
    assert not ok
    assert "MISSING_REQUIRED_SPLITS" in errs
    assert any(e.startswith("RESTRICTED_TEACHER_LICENCE") for e in errs)


# ---------------------------------------------------------------------------
# 7. End-to-End Lab Runner & Summary JSON Invariants
# ---------------------------------------------------------------------------

def test_lab_runner_cli_executes_and_writes_deterministic_summary() -> None:
    lab_script = CODE_ROOT / "labs" / "ch54" / "run_ch54.py"
    summary_path = CODE_ROOT / "runs" / "ch54" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 54
    assert data["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_a_consent_gates"]["saffron_training"]["blocked"] == 220
    assert data["section_a_consent_gates"]["saffron_training"]["c26_client_records_admitted_for_eval"] == 180
    assert data["section_b_pii_redaction"]["checksum_false_positive_benchmark"]["checksum_verified_false_positives"] == 0
    assert data["section_e_decontamination"]["after_decontamination"]["zero_leak_verified"] is True
    assert data["section_g_dataset_card_governance"]["saffron_compliant_card"]["validation_passed"] is True
    assert data["section_g_dataset_card_governance"]["tamper_check"]["tampered_signature_valid"] is False
    assert data["section_g_dataset_card_governance"]["non_compliant_2026_card"]["validation_passed"] is False


def test_aldermoor_and_nilgiri_summary_invariants() -> None:
    summary_path = CODE_ROOT / "runs" / "ch54" / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    ald = data["section_a_consent_gates"]["aldermoor_clinical"]
    assert ald["total_candidates"] == 200
    assert ald["admitted"] == 100
    assert ald["reason_counts"]["BLOCK_UNPSEUDONYMISED_HEALTH"] == 60
    assert ald["reason_counts"]["BLOCK_MISSING_DPIA"] == 25
    assert ald["reason_counts"]["BLOCK_NO_ART9_BASIS"] == 15

    nil = data["section_a_consent_gates"]["nilgiri_public_diffs"]
    assert nil["total_candidates"] == 240
    assert nil["admitted"] == 192
    assert nil["blocked"] == 48


def test_boundary_validation_errors_across_hygiene_and_pii() -> None:
    with pytest.raises(ValueError):
        lsh_match_probability(1.5, 16, 8)
    with pytest.raises(ValueError):
        lsh_threshold(0, 8)
    with pytest.raises(ValueError):
        residual_pii_upper_bound(0, 0, 0.95)
    with pytest.raises(ValueError):
        required_audit_sample_size(1.0, 0.95)
    with pytest.raises(ValueError):
        simulate_model_collapse(generations=5, sample_size=100, real_anchor_fraction=1.5)


def test_minhash_signature_estimator_tracks_exact_jaccard() -> None:
    lsh = MinHashLSH(bands=32, rows_per_band=8, shingle_k=3, jaccard_threshold=0.5, seed=99)
    a = "saffron ledger pune accounts payable gst invoice extraction pipeline verified output"
    b = "saffron ledger pune accounts payable gst invoice extraction pipeline verified draft"
    sh_a = word_shingles(a, 3)
    sh_b = word_shingles(b, 3)
    exact_j = exact_jaccard(sh_a, sh_b)
    est_j = lsh.estimate_jaccard(lsh.signature(sh_a), lsh.signature(sh_b))
    assert abs(est_j - exact_j) < 0.08

