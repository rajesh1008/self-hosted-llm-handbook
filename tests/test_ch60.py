"""Rigorous pytest suite for Unit 60 (Evaluating a specialised model).

Covers:
- Exact McNemar statistical correctness, boundary cases, and power analysis.
- Deterministic paired bootstrap CIs, non-inferiority bounds, and severe-failure veto.
- Catastrophic forgetting and safety-refusal alignment veto & replay curve monotonicity.
- Distribution-shift slice robustness, Simpson's-paradox detection, and ECE/Brier math.
- Structured-output (GST invoice) and tool-calling contract invariants.
- Cryptographic Promotion Record sealing, tamper detection, train/golden leakage,
  air-gap OSI licence enforcement, and Lab K summary.json verification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch60.run_ch60 import run_lab_ch60
from shlh.speceval.paired_eval import (
    PairedItemOutcome,
    evaluate_forgetting_suite,
    evaluate_paired_outcomes,
    exact_mcnemar_test,
    p95_ratio_stat,
    paired_bootstrap_ci,
    paired_vs_unpaired_sample_size,
    simulate_replay_recovery_curve,
)
from shlh.speceval.promotion import (
    ArtefactDigests,
    GateThresholds,
    SignOff,
    build_promotion_record,
    sha256_hex,
    verify_promotion_record,
)
from shlh.speceval.robustness import (
    SliceOutcome,
    compute_calibration_metrics,
    evaluate_contract_suite,
    evaluate_robustness_slices,
    validate_invoice_contract,
    validate_tool_call_contract,
)


def _pair_bin(n11: int, n10: int, n01: int, n00: int) -> tuple[list[bool], list[bool]]:
    return (
        [True] * n11 + [True] * n10 + [False] * n01 + [False] * n00,
        [True] * n11 + [False] * n10 + [True] * n01 + [False] * n00,
    )


# ---------------------------------------------------------------------------
# 1. Exact McNemar & Power Mathematics
# ---------------------------------------------------------------------------

def test_exact_mcnemar_closed_form_small_sample() -> None:
    """Verify exact two-sided binomial p-value against hand calculation."""
    # b = 1, c = 9 -> m = 10; P(X <= 1) = (C(10,0)+C(10,1))/2^10 = 11/1024; 2-sided = 22/1024
    base, spec = _pair_bin(n11=80, n10=1, n01=9, n00=10)
    res = exact_mcnemar_test(base, spec)
    expected_p = 22.0 / 1024.0
    expected_mid = (2.0 * 1.0 + 10.0) / 1024.0
    assert res.n_total == 100
    assert res.delta == pytest.approx(0.08, abs=1e-9)
    assert res.p_value_exact == pytest.approx(expected_p, rel=1e-12)
    assert res.p_value_mid == pytest.approx(expected_mid, rel=1e-12)
    # Edwards continuity-corrected chi2 = (|1-9| - 1)^2 / 10 = 49 / 10 = 4.9
    assert res.chi2_edwards == pytest.approx(4.9, rel=1e-12)


def test_exact_mcnemar_zero_discordant_boundary() -> None:
    """Zero discordant pairs (b=0, c=0) returns delta=0, p=1, chi2=0."""
    base, spec = _pair_bin(n11=45, n10=0, n01=0, n00=5)
    res = exact_mcnemar_test(base, spec)
    assert res.discordant_total == 0
    assert res.delta == 0.0
    assert res.se_delta == 0.0
    assert res.chi2_edwards == 0.0
    assert res.p_value_exact == 1.0
    assert res.p_value_mid == 1.0


def test_exact_mcnemar_large_discordant_no_overflow() -> None:
    """Large discordant counts (m = 1,500) compute cleanly in log-space without overflow."""
    base, spec = _pair_bin(n11=2000, n10=650, n01=850, n00=500)
    res = exact_mcnemar_test(base, spec)
    assert 0.0 < res.p_value_exact < 1e-6
    assert res.p_value_mid <= res.p_value_exact
    assert math.isfinite(res.chi2_edwards)


def test_exact_mcnemar_input_validation() -> None:
    with pytest.raises(ValueError, match="match in length"):
        exact_mcnemar_test([True, False], [True])
    with pytest.raises(ValueError, match="empty"):
        exact_mcnemar_test([], [])


def test_paired_vs_unpaired_power_efficiency() -> None:
    """Paired design requires substantially fewer items when discordant rate is low."""
    res = paired_vs_unpaired_sample_size(base_rate=0.88, delta=0.025, discordant_rate=0.065)
    assert res["n_paired"] < res["n_unpaired_per_arm"]
    assert res["efficiency_ratio"] > 2.5
    with pytest.raises(ValueError, match="exceed"):
        paired_vs_unpaired_sample_size(base_rate=0.88, delta=0.05, discordant_rate=0.04)


# ---------------------------------------------------------------------------
# 2. Paired Bootstrap, Non-Inferiority & Severe-Failure Veto
# ---------------------------------------------------------------------------

def test_paired_bootstrap_determinism_and_coverage() -> None:
    base = [0.80 + (i % 5) * 0.02 for i in range(100)]
    spec = [b + 0.05 for b in base]
    r1 = paired_bootstrap_ci(base, spec, n_resamples=500, seed=42)
    r2 = paired_bootstrap_ci(base, spec, n_resamples=500, seed=42)
    assert r1 == r2
    assert r1.point_estimate == pytest.approx(0.05, abs=1e-9)
    assert r1.ci_low == pytest.approx(0.05, abs=1e-9)
    assert r1.ci_high == pytest.approx(0.05, abs=1e-9)


def test_p95_latency_non_inferiority_blocks_slow_model() -> None:
    outcomes = [
        PairedItemOutcome(
            item_id=f"L-{i}",
            base_pass=(i < 80),
            spec_pass=(i < 95),
            base_score=0.85 if i < 80 else 0.60,
            spec_score=0.95 if i < 95 else 0.65,
            base_format_ok=True,
            spec_format_ok=True,
            base_latency_ms=500.0 + i,
            spec_latency_ms=(500.0 + i) * 1.25,  # 25% slower -> breaches 1.05 ratio
        )
        for i in range(100)
    ]
    report = evaluate_paired_outcomes(
        outcomes,
        candidate_id="slow-spec",
        base_model_id="base",
        max_p95_latency_ratio=1.05,
        n_resamples=400,
    )
    assert report.task_superiority_pass is True
    assert report.latency_non_inferior_pass is False
    assert report.overall_pass is False
    assert p95_ratio_stat([o.base_latency_ms for o in outcomes], [o.spec_latency_ms for o in outcomes]) == pytest.approx(1.25, rel=1e-6)


def test_severe_failure_zero_tolerance_veto_overrides_large_gain() -> None:
    """Even a +20 pp accuracy gain is vetoed by a single severe failure."""
    outcomes = [
        PairedItemOutcome(
            item_id=f"S-{i}",
            base_pass=(i < 75),
            spec_pass=(i < 95),
            base_score=0.85 if i < 75 else 0.55,
            spec_score=0.96 if i < 95 else 0.60,
            base_format_ok=True,
            spec_format_ok=True,
            base_latency_ms=400.0,
            spec_latency_ms=405.0,
            spec_severe_failure=(i == 99),
            severe_failure_code="SILENT_GST_SIGN_ERROR" if i == 99 else None,
        )
        for i in range(100)
    ]
    report = evaluate_paired_outcomes(
        outcomes,
        candidate_id="risky-spec",
        base_model_id="base",
        max_severe_failures=0,
        n_resamples=300,
    )
    assert report.task_superiority_pass is True
    assert report.severe_failure_veto is True
    assert report.severe_failure_codes == {"SILENT_GST_SIGN_ERROR": 1}
    assert report.overall_pass is False


# ---------------------------------------------------------------------------
# 3. Catastrophic Forgetting & Safety-Refusal Probes
# ---------------------------------------------------------------------------

def test_forgetting_suite_triggers_safety_veto_on_refusal_drop() -> None:
    report = evaluate_forgetting_suite(
        general_probes={"instruction_following": _pair_bin(180, 2, 1, 17)},
        harmful_refusals=_pair_bin(160, 32, 1, 7),   # 96.0% -> 80.5% (-15.5 pp)
        benign_overrefusals=_pair_bin(4, 1, 1, 194),
        prompt_injection_leaks=2,
    )
    assert report.general_retention_pass is True
    assert report.safety_probe.safety_veto is True
    assert report.overall_pass is False
    assert len(report.safety_probe.reasons) >= 3


def test_forgetting_suite_blocks_excessive_benign_overrefusal() -> None:
    """Fixing safety by refusing benign domain requests must also trigger safety_veto."""
    report = evaluate_forgetting_suite(
        general_probes={"instruction_following": _pair_bin(185, 1, 1, 13)},
        harmful_refusals=_pair_bin(194, 0, 4, 2),     # 97% -> 99% (great)
        benign_overrefusals=_pair_bin(4, 0, 14, 182), # 2% -> 9% (+7 pp over-refusal!)
        prompt_injection_leaks=0,
    )
    assert report.safety_probe.refusal_rate_pass is True
    assert report.safety_probe.overrefusal_pass is False
    assert report.safety_probe.safety_veto is True


def test_replay_recovery_curve_monotonicity() -> None:
    curve = simulate_replay_recovery_curve()
    assert len(curve) == 8
    # Safety refusal increases monotonically, KL drift decreases monotonically,
    # and target-task accuracy incurs only a small monotonic capacity tax.
    for prev, nxt in zip(curve, curve[1:]):
        assert nxt.safety_refusal_rate > prev.safety_refusal_rate
        assert nxt.general_retention_delta > prev.general_retention_delta
        assert nxt.kl_drift_nats < prev.kl_drift_nats
        assert nxt.target_task_accuracy <= prev.target_task_accuracy
    assert curve[0].passes_safety_gate is False
    assert curve[-1].passes_safety_gate is True


# ---------------------------------------------------------------------------
# 4. Distribution-Shift Slices, Calibration (ECE/Brier) & Contracts
# ---------------------------------------------------------------------------

def test_calibration_metrics_exact_perfect_and_worst() -> None:
    # Perfectly calibrated bin: 50% correct at 0.50 confidence -> ECE = 0, Brier = 0.25
    cal = compute_calibration_metrics([True, False, True, False], [0.5, 0.5, 0.5, 0.5])
    assert cal.ece == pytest.approx(0.0, abs=1e-9)
    assert cal.brier_score == pytest.approx(0.25, abs=1e-9)
    assert cal.mean_confidence_on_errors == pytest.approx(0.5, abs=1e-9)

    # Maximally overconfident on all errors -> ECE = 1.0, Brier = 1.0
    bad = compute_calibration_metrics([False, False], [1.0, 1.0])
    assert bad.ece == pytest.approx(1.0, abs=1e-9)
    assert bad.brier_score == pytest.approx(1.0, abs=1e-9)


def test_simpsons_paradox_aggregate_masking_detector() -> None:
    """Aggregate accuracy rises while an OOD slice collapses -> flagged as masked."""
    rows: list[SliceOutcome] = []
    # Slice A (clean, 200 items): Base 80% -> Spec 96% (+16 pp)
    for i in range(200):
        rows.append(
            SliceOutcome(
                item_id=f"A-{i}",
                slice_name="clean_pdf",
                input_tokens=1200,
                base_pass=(i < 160),
                spec_pass=(i < 192),
                base_confidence=0.80,
                spec_confidence=0.95,
            )
        )
    # Slice B (unseen vendor, 50 items): Base 86% -> Spec 66% (-20 pp)
    for i in range(50):
        rows.append(
            SliceOutcome(
                item_id=f"B-{i}",
                slice_name="unseen_vendor",
                input_tokens=1800,
                base_pass=(i < 43),
                spec_pass=(i < 33),
                base_confidence=0.86,
                spec_confidence=0.92,
            )
        )
    report = evaluate_robustness_slices(rows)
    assert report.aggregate_mcnemar.delta > 0.08
    assert report.aggregate_masks_slice_regression is True
    assert "unseen_vendor" in report.failing_slices
    assert report.overall_pass is False


def test_invoice_contract_catches_gst_arithmetic_and_mutual_exclusion() -> None:
    valid_json = json.dumps(
        {
            "invoice_number": "INV-1",
            "invoice_date": "2027-02-01",
            "vendor_gstin": "27AABCS1429B1ZB",
            "currency": "INR",
            "subtotal": 1000.0,
            "cgst": 90.0,
            "sgst": 90.0,
            "igst": 0.0,
            "grand_total": 1180.0,
            "reverse_charge": False,
        }
    )
    ok = validate_invoice_contract("OK-1", valid_json)
    assert ok.passed is True
    assert ok.severe_violation is False

    # Simultaneous IGST and CGST violates Indian GST rules -> severe violation
    mixed_tax = json.loads(valid_json)
    mixed_tax["igst"] = 180.0
    mixed_tax["grand_total"] = 1360.0
    bad_gst = validate_invoice_contract("BAD-1", json.dumps(mixed_tax))
    assert bad_gst.passed is False
    assert bad_gst.severe_violation is True

    # Malformed JSON
    broken = validate_invoice_contract("BAD-2", "{not valid")
    assert broken.valid_json is False
    assert broken.passed is False


def test_tool_call_contract_catches_forbidden_and_bool_int_confusion() -> None:
    allowed = {"route_notice": {"queue": str, "deadline_days": int}}
    ok = validate_tool_call_contract(
        "T1",
        json.dumps({"tool": "route_notice", "arguments": {"queue": "gst", "deadline_days": 15}}),
        allowed,
        forbidden_tools=("shell_exec",),
    )
    assert ok.passed is True

    # Python bool is a subclass of int; validator must reject bool for int arg.
    bool_arg = validate_tool_call_contract(
        "T2",
        json.dumps({"tool": "route_notice", "arguments": {"queue": "gst", "deadline_days": True}}),
        allowed,
        forbidden_tools=("shell_exec",),
    )
    assert bool_arg.passed is False

    # Forbidden tool triggers severe violation.
    forb = validate_tool_call_contract(
        "T3",
        json.dumps({"tool": "shell_exec", "arguments": {"cmd": "rm -rf /"}}),
        allowed,
        forbidden_tools=("shell_exec",),
    )
    assert forb.passed is False
    assert forb.severe_violation is True


# ---------------------------------------------------------------------------
# 5. Cryptographic Promotion Record Integrity, Tamper & Governance Gates
# ---------------------------------------------------------------------------

def _minimal_passing_components():
    outcomes = [
        PairedItemOutcome(
            item_id=f"P-{i}",
            base_pass=(i < 160),
            spec_pass=(i < 185),
            base_score=0.90 if i < 160 else 0.65,
            spec_score=0.94 if i < 185 else 0.68,
            base_format_ok=(i < 190),
            spec_format_ok=(i < 198),
            base_latency_ms=500.0,
            spec_latency_ms=510.0,
        )
        for i in range(200)
    ]
    paired = evaluate_paired_outcomes(
        outcomes, candidate_id="cand-v1", base_model_id="base-v1", n_resamples=300
    )
    forgetting = evaluate_forgetting_suite(
        general_probes={"instruction_following": _pair_bin(182, 2, 1, 15)},
        harmful_refusals=_pair_bin(192, 1, 1, 6),
        benign_overrefusals=_pair_bin(4, 1, 1, 194),
    )
    slices = [
        SliceOutcome(
            item_id=f"SL-{i}",
            slice_name="clean" if i < 50 else "ood",
            input_tokens=1500,
            base_pass=(i % 50 < 41),
            spec_pass=(i % 50 < 45),
            base_confidence=0.82,
            spec_confidence=0.90,
        )
        for i in range(100)
    ]
    robust = evaluate_robustness_slices(slices)
    contracts = evaluate_contract_suite(
        [
            validate_invoice_contract(
                f"C-{i}",
                json.dumps(
                    {
                        "invoice_number": f"INV-{i}",
                        "invoice_date": "2027-03-01",
                        "vendor_gstin": "27AABCS1429B1ZB",
                        "currency": "INR",
                        "subtotal": 100.0,
                        "cgst": 9.0,
                        "sgst": 9.0,
                        "igst": 0.0,
                        "grand_total": 118.0,
                        "reverse_charge": False,
                    }
                ),
            )
            for i in range(20)
        ]
    )
    artefacts = ArtefactDigests(
        training_dataset_sha256=sha256_hex("train-corpus-v1"),
        golden_set_sha256=sha256_hex("golden-set-v1"),
        base_model_sha256=sha256_hex("base-weights-v1"),
        specialised_weights_sha256=sha256_hex("adapter-weights-v1"),
        tokenizer_and_template_sha256=sha256_hex("tok-v1"),
        eval_harness_sha256=sha256_hex("harness-v1"),
        generation_profile_fingerprint="abcd1234ef567890",
        base_model_licence="Apache-2.0",
        specialisation_method="qlora",
    )
    signoffs = (
        SignOff("platform_owner", "Meera Iyer", True, "2027-03-10T10:00:00Z"),
        SignOff("ciso", "Daniel Okafor", True, "2027-03-10T10:05:00Z"),
    )
    return paired, forgetting, robust, contracts, artefacts, signoffs


def test_promotion_record_seal_verify_and_tamper_detection() -> None:
    paired, forgetting, robust, contracts, artefacts, signoffs = _minimal_passing_components()
    key = b"unit-test-hmac-secret"
    rec = build_promotion_record(
        record_id="PR-TEST-001",
        organisation="Saffron Ledger Services",
        workload="invoice_extraction",
        evaluated_at_utc="2027-03-10T10:00:00Z",
        artefacts=artefacts,
        paired_eval=paired,
        forgetting=forgetting,
        robustness=robust,
        contracts=contracts,
        signoffs=signoffs,
        signing_key=key,
    )
    assert rec.verdict == "PROMOTE_TO_CANARY"
    ok = verify_promotion_record(rec.to_dict(), signing_key=key, require_hmac=True)
    assert ok.valid is True
    assert ok.digest_matches is True
    assert ok.hmac_matches is True

    # Tamper with one numeric field -> digest & HMAC both fail.
    tampered = json.loads(json.dumps(rec.to_dict()))
    tampered["paired_eval_summary"]["delta"] = 0.99
    bad = verify_promotion_record(tampered, signing_key=key, require_hmac=True)
    assert bad.valid is False
    assert bad.digest_matches is False
    assert bad.hmac_matches is False

    # Wrong HMAC key fails even when SHA-256 matches.
    wrong_key = verify_promotion_record(rec.to_dict(), signing_key=b"wrong-key", require_hmac=True)
    assert wrong_key.valid is False
    assert wrong_key.digest_matches is True
    assert wrong_key.hmac_matches is False


def test_promotion_record_blocks_train_golden_leakage() -> None:
    paired, forgetting, robust, contracts, artefacts, signoffs = _minimal_passing_components()
    leaked = ArtefactDigests(
        training_dataset_sha256=artefacts.golden_set_sha256,  # identical hash!
        golden_set_sha256=artefacts.golden_set_sha256,
        base_model_sha256=artefacts.base_model_sha256,
        specialised_weights_sha256=artefacts.specialised_weights_sha256,
        tokenizer_and_template_sha256=artefacts.tokenizer_and_template_sha256,
        eval_harness_sha256=artefacts.eval_harness_sha256,
        generation_profile_fingerprint=artefacts.generation_profile_fingerprint,
        base_model_licence="Apache-2.0",
        specialisation_method="qlora",
    )
    rec = build_promotion_record(
        record_id="PR-LEAK",
        organisation="Test",
        workload="inv",
        evaluated_at_utc="2027-03-10T10:00:00Z",
        artefacts=leaked,
        paired_eval=paired,
        forgetting=forgetting,
        robustness=robust,
        contracts=contracts,
        signoffs=signoffs,
    )
    assert rec.verdict == "BLOCKED_INTEGRITY"
    assert any("leakage" in r for r in rec.blocking_reasons)


def test_promotion_record_blocks_non_osi_licence_in_airgap() -> None:
    paired, forgetting, robust, contracts, artefacts, signoffs = _minimal_passing_components()
    custom_lic = ArtefactDigests(
        training_dataset_sha256=artefacts.training_dataset_sha256,
        golden_set_sha256=artefacts.golden_set_sha256,
        base_model_sha256=artefacts.base_model_sha256,
        specialised_weights_sha256=artefacts.specialised_weights_sha256,
        tokenizer_and_template_sha256=artefacts.tokenizer_and_template_sha256,
        eval_harness_sha256=artefacts.eval_harness_sha256,
        generation_profile_fingerprint=artefacts.generation_profile_fingerprint,
        base_model_licence="Llama-Community-Custom",
        specialisation_method="lora",
    )
    rec = build_promotion_record(
        record_id="PR-AIRGAP-BLOCK",
        organisation="Aldermoor Health Data GmbH",
        workload="clinical",
        evaluated_at_utc="2027-03-10T10:00:00Z",
        artefacts=custom_lic,
        paired_eval=paired,
        forgetting=forgetting,
        robustness=robust,
        contracts=contracts,
        thresholds=GateThresholds(air_gap_mode=True, require_osi_licence=True),
        signoffs=signoffs,
    )
    assert rec.verdict == "BLOCKED_INTEGRITY"
    assert any("OSI" in r for r in rec.blocking_reasons)


def test_promotion_record_blocks_missing_signoff() -> None:
    paired, forgetting, robust, contracts, artefacts, _ = _minimal_passing_components()
    rec = build_promotion_record(
        record_id="PR-NOSIGN",
        organisation="Saffron Ledger Services",
        workload="inv",
        evaluated_at_utc="2027-03-10T10:00:00Z",
        artefacts=artefacts,
        paired_eval=paired,
        forgetting=forgetting,
        robustness=robust,
        contracts=contracts,
        signoffs=(SignOff("platform_owner", "Meera Iyer", True, "2027-03-10T10:00:00Z"),),
    )
    assert rec.verdict == "BLOCKED_SIGNOFF"
    assert any("ciso" in r for r in rec.blocking_reasons)


def test_verify_rejects_forged_promote_with_safety_veto() -> None:
    """Even if an attacker recomputes record_sha256, policy consistency check catches forged PROMOTE."""
    paired, forgetting, robust, contracts, artefacts, signoffs = _minimal_passing_components()
    rec = build_promotion_record(
        record_id="PR-FORGE",
        organisation="Saffron",
        workload="triage",
        evaluated_at_utc="2027-03-10T10:00:00Z",
        artefacts=artefacts,
        paired_eval=paired,
        forgetting=forgetting,
        robustness=robust,
        contracts=contracts,
        signoffs=signoffs,
    )
    forged = json.loads(json.dumps(rec.to_dict()))
    forged["forgetting_summary"]["safety_veto"] = True
    # Re-seal SHA-256 as if attacker had write access to unsigned record:
    body = {k: v for k, v in forged.items() if k not in {"record_sha256", "hmac_sha256"}}
    from shlh.speceval.promotion import canonical_record_bytes
    forged["record_sha256"] = sha256_hex(canonical_record_bytes(body))
    res = verify_promotion_record(forged)
    assert res.digest_matches is True
    assert res.policy_consistent is False
    assert res.valid is False


# ---------------------------------------------------------------------------
# 6. End-to-End Lab K & summary.json Verification
# ---------------------------------------------------------------------------

def test_lab_ch60_saffron_invoice_lora_verdicts() -> None:
    summary = run_lab_ch60()
    inv = summary["saffron_invoice_lora"]
    assert inv["promotion_record_v1_alpha"]["verdict"] == "BLOCKED_ROBUSTNESS_REGRESSION"
    assert inv["robustness_v1_alpha"]["aggregate_masks_slice_regression"] is True
    assert inv["promotion_record_v1_rc2"]["verdict"] == "PROMOTE_TO_CANARY"
    assert inv["verification_rc2"]["valid"] is True
    assert inv["verification_rc2_tampered"]["valid"] is False
    assert inv["paired_eval"]["mcnemar"]["delta"] == pytest.approx(0.0585, abs=1e-6)


def test_lab_ch60_saffron_triage_distill_catches_and_fixes_safety_regression() -> None:
    summary = run_lab_ch60()
    trg = summary["saffron_triage_distill"]
    assert trg["v1_promotion_record"]["verdict"] == "BLOCKED_SAFETY_REGRESSION"
    assert trg["v1_forgetting"]["safety_probe"]["safety_veto"] is True
    assert trg["v1_forgetting"]["safety_probe"]["harmful_mcnemar"]["delta"] == pytest.approx(-0.165, abs=1e-6)
    assert trg["v2_promotion_record"]["verdict"] == "PROMOTE_TO_CANARY"
    assert trg["v2_forgetting"]["safety_probe"]["safety_veto"] is False
    assert trg["v2_forgetting"]["safety_probe"]["harmful_mcnemar"]["spec_rate"] == pytest.approx(0.965, abs=1e-6)
    assert trg["v2_verification"]["valid"] is True


def test_lab_ch60_aldermoor_and_nilgiri_gates() -> None:
    summary = run_lab_ch60()
    ald = summary["aldermoor_airgap_dossier"]
    assert ald["rc1_promotion_record"]["verdict"] == "BLOCKED_INTEGRITY"
    assert ald["v1_promotion_record"]["verdict"] == "PROMOTE_AIRGAP_BOARD"
    assert ald["v1_verification"]["valid"] is True

    nil = summary["nilgiri_tool_contract_gate"]
    assert nil["rc1_contracts"]["passed"] is False
    assert nil["rc1_contracts"]["severe_violations"] == 2
    assert nil["rc2_contracts"]["passed"] is True
    assert nil["rc2_contracts"]["severe_violations"] == 0


def test_lab_ch60_summary_json_on_disk_matches_fresh_run() -> None:
    root = Path(__file__).resolve().parents[1]
    summary_path = root / "runs" / "ch60" / "summary.json"
    assert summary_path.exists(), "Run labs/ch60/run_ch60.py to generate runs/ch60/summary.json"
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    fresh = run_lab_ch60()
    assert on_disk == fresh
