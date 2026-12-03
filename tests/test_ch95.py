"""Unit 95 (Consolidated Chapter 22.5) pytest verification suite.

Covers:
- Replayable request record invariants, fingerprinting, PII guards, storage budgets
- Envelope escrow sealing, unsealing, tamper detection, and crypto-shredding
- Offline replay classification (exact match, decision-equivalent, divergent, unrecoverable)
- Statistical drift math (PSI, KS two-sample, JS divergence) & edge cases
- Sequential change-point detectors (Page-Hinkley, two-sided CUSUM)
- Implicit signals, Wilson intervals, Levenshtein edit distance
- Stratified Rogan-Gladen calibrated judge, Neyman allocation, judge drift detection
- 2x2 counterfactual Shapley decomposition, component ablation, and lab summary schema
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.proddrift import (
    BYTES_PER_GB_DEC,
    BYTES_PER_GIB_BIN,
    CounterfactualMatrix,
    EscrowIntegrityError,
    EscrowKeyRevokedError,
    ImplicitSignalObservation,
    LatencyBreakdown,
    OfflineReplayEngine,
    PageHinkleyDetector,
    PayloadEscrowStore,
    ReplayableRequestRecord,
    SamplingParams,
    StratumJudgeStats,
    TwoSidedCUSUM,
    ablate_stack_layers,
    bin_continuous_by_reference,
    check_judge_calibration_drift,
    compute_js_divergence,
    compute_ks_two_sample,
    compute_psi,
    compute_storage_budget,
    estimate_calibrated_judge_quality,
    neyman_stratum_allocation,
    normalised_token_edit_distance,
    rogan_gladen_correction,
    separate_drift_from_regression,
    sha256_hex,
    summarise_implicit_signals,
    wilson_interval,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_record(
    escrow: PayloadEscrowStore,
    record_id: str = "req-test-001",
    kek_id: str = "kek-in-1",
    jurisdiction: str = "IN",
    payload: dict | None = None,
) -> ReplayableRequestRecord:
    body = payload or {"prompt": "GST notice check", "response_json": {"queue": "gst"}}
    ptr = escrow.seal(
        record_id=record_id,
        payload=body,
        kek_id=kek_id,
        jurisdiction=jurisdiction,
        retention_days=30,
        preview_text="redacted-preview",
    )
    return ReplayableRequestRecord(
        record_id=record_id,
        timestamp_utc="2027-02-01T12:00:00Z",
        workload="tax_notice_triage",
        tenant_id="tenant-in-1",
        jurisdiction=jurisdiction,
        model_id="gpt-oss-120b",
        model_sha256=sha256_hex("model-v1"),
        lora_adapter_id="lora-v1",
        lora_sha256=sha256_hex("lora-v1"),
        engine_name="vllm",
        engine_version="0.8.4",
        quantisation_recipe="FP8_E4M3_g64",
        system_prompt_sha256=sha256_hex("sys-v1"),
        chat_template_version="harmony-v2.1",
        tokenizer_sha256=sha256_hex("tok-v1"),
        sampling=SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            repeat_penalty=1.0,
            max_tokens=576,
            seed=7,
            reasoning_budget=512,
        ),
        rag_chunk_ids=("chunk-01", "chunk-02"),
        rag_index_sha256=sha256_hex("rag-idx-v1"),
        tool_schema_sha256=None,
        latency=LatencyBreakdown(
            queue_ms=10.0,
            ttft_ms=65.0,
            prefill_ms=50.0,
            decode_ms=400.0,
            total_ms=465.0,
            prompt_tokens=1000,
            cached_prompt_tokens=400,
            completion_tokens=40,
            reasoning_tokens=360,
        ),
        escrow=ptr,
        output_sha256=sha256_hex(json.dumps(body["response_json"], sort_keys=True)),
        finish_reason="stop",
        schema_valid=True,
        refusal_triggered=False,
        decision_label="gst",
    )


def test_01_record_validation_passes_and_fingerprint_excludes_volatile_fields() -> None:
    escrow = PayloadEscrowStore()
    escrow.register_kek("kek-in-1", "secret")
    rec1 = _make_sample_record(escrow, record_id="req-a")
    rec2 = _make_sample_record(escrow, record_id="req-b")
    assert rec1.validate() == []
    assert rec1.canonical_replay_fingerprint() == rec2.canonical_replay_fingerprint()
    assert rec1.latency.uncached_prompt_tokens == 600
    assert math.isclose(rec1.latency.prefill_tok_s, 12000.0, rel_tol=1e-6)
    assert math.isclose(rec1.latency.decode_tok_s, 1000.0, rel_tol=1e-6)


def test_02_record_validation_rejects_bad_digests_pii_and_latency_violations() -> None:
    escrow = PayloadEscrowStore()
    escrow.register_kek("kek-in-1", "secret")
    base = _make_sample_record(escrow, record_id="alice@saffron.example")
    bad = ReplayableRequestRecord(
        **{
            **base.__dict__,
            "model_sha256": "not-a-sha",
            "lora_sha256": None,
            "jurisdiction": "EU",  # mismatches escrow jurisdiction IN
            "latency": LatencyBreakdown(
                queue_ms=50.0,
                ttft_ms=20.0,  # < queue + prefill
                prefill_ms=50.0,
                decode_ms=100.0,
                total_ms=150.0,  # < 200
                prompt_tokens=100,
                cached_prompt_tokens=150,  # > prompt_tokens
                completion_tokens=10,
            ),
        }
    )
    errs = bad.validate()
    assert any("PII" in e for e in errs)
    assert any("model_sha256" in e for e in errs)
    assert any("lora_sha256" in e for e in errs)
    assert any("jurisdiction mismatch" in e for e in errs)
    assert any("cached_prompt_tokens" in e for e in errs)
    assert any("total_ms" in e for e in errs)


def test_03_escrow_roundtrip_tamper_detection_and_crypto_shredding() -> None:
    escrow = PayloadEscrowStore()
    escrow.register_kek("kek-eu-1", "eu-secret")
    payload = {"prompt": "EU contract clause 14", "response_json": {"ok": True}}
    ptr = escrow.seal("req-eu-1", payload, "kek-eu-1", "EU", retention_days=30)
    assert escrow.unseal(ptr, "req-eu-1") == payload

    # Tampering triggers EscrowIntegrityError
    escrow.tamper_ciphertext(ptr.escrow_uri)
    with pytest.raises(EscrowIntegrityError):
        escrow.unseal(ptr, "req-eu-1")

    # Fresh seal then crypto-shred triggers EscrowKeyRevokedError
    ptr2 = escrow.seal("req-eu-2", payload, "kek-eu-1", "EU", retention_days=30)
    assert escrow.shred_kek("kek-eu-1") is True
    with pytest.raises(EscrowKeyRevokedError):
        escrow.unseal(ptr2, "req-eu-2")


def test_04_storage_budget_distinguishes_decimal_gb_and_binary_gib() -> None:
    b = compute_storage_budget(
        monthly_requests=1_900_000,
        record_meta_bytes=1_536,
        avg_payload_bytes=14_000,
        retention_days=30,
        compression_ratio=0.35,
        escrow_sample_rate=1.0,
    )
    expected_meta = 1_900_000 * 1_536
    expected_escrow = 1_900_000 * (round(14_000 * 0.35) + 64)
    assert b.metadata_bytes == expected_meta
    assert b.escrow_payload_bytes == expected_escrow
    assert math.isclose(b.total_gb, b.total_bytes / BYTES_PER_GB_DEC, rel_tol=1e-9)
    assert math.isclose(b.total_gib, b.total_bytes / BYTES_PER_GIB_BIN, rel_tol=1e-9)
    assert b.total_gb > b.total_gib  # decimal GB is numerically larger than binary GiB


def test_05_storage_budget_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_storage_budget(-1, 1000, 1000)
    with pytest.raises(ValueError):
        compute_storage_budget(1000, 1000, 1000, compression_ratio=0.0)
    with pytest.raises(ValueError):
        compute_storage_budget(1000, 1000, 1000, escrow_sample_rate=1.5)


def test_06_offline_replay_engine_classifies_all_four_outcomes() -> None:
    escrow = PayloadEscrowStore()
    escrow.register_kek("kek-a", "sec-a")
    escrow.register_kek("kek-b", "sec-b")
    r_exact = _make_sample_record(escrow, "r1", "kek-a")
    r_equiv = _make_sample_record(escrow, "r2", "kek-a")
    r_div = _make_sample_record(escrow, "r3", "kek-a")
    r_shred = _make_sample_record(escrow, "r4", "kek-b")
    escrow.shred_kek("kek-b")

    def runner(rec: ReplayableRequestRecord, payload: dict) -> dict:
        if rec.record_id == "r1":
            return {"output_text": json.dumps(payload["response_json"], sort_keys=True), "decision_label": "gst", "schema_valid": True}
        if rec.record_id == "r2":
            return {"output_text": '{"queue":"gst","note":"wobble"}', "decision_label": "gst", "schema_valid": True}
        return {"output_text": '{"queue":"tds"}', "decision_label": "tds", "schema_valid": False}

    summary = OfflineReplayEngine(escrow).replay_batch([r_exact, r_equiv, r_div, r_shred], runner)
    assert summary.total_records == 4
    assert summary.replayed_records == 3
    assert summary.unrecoverable_records == 1
    assert summary.exact_match_count == 1
    assert summary.decision_equivalent_count == 1
    assert summary.divergent_count == 1
    assert summary.schema_violation_count == 1
    assert math.isclose(summary.decision_equivalence_rate, 2.0 / 3.0, rel_tol=1e-9)


def test_07_psi_identical_zero_and_known_analytic_value() -> None:
    identical = compute_psi([100, 200, 300], [50, 100, 150])
    assert math.isclose(identical.psi, 0.0, abs_tol=1e-12)
    assert identical.severity == "STABLE"

    # Two-bin analytic check: p = (0.8, 0.2), q = (0.5, 0.5)
    # PSI = (0.5 - 0.8) * ln(0.5/0.8) + (0.5 - 0.2) * ln(0.5/0.2) = 0.3 * ln(4)
    res = compute_psi([80, 20], [50, 50])
    assert math.isclose(res.psi, 0.3 * math.log(4.0), rel_tol=1e-5)
    assert res.severity == "SIGNIFICANT"


def test_08_psi_rejects_empty_or_mismatched_bins() -> None:
    with pytest.raises(ValueError):
        compute_psi([], [])
    with pytest.raises(ValueError):
        compute_psi([10, 20], [10])
    with pytest.raises(ValueError):
        compute_psi([10, -1], [10, 10])


def test_09_ks_two_sample_exact_disjoint_and_identical() -> None:
    same = compute_ks_two_sample([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert same.statistic == 0.0
    assert same.p_value == 1.0
    assert same.significant_at_05 is False

    disjoint = compute_ks_two_sample([1, 2, 3, 4, 5, 6, 7, 8], [100, 101, 102, 103, 104, 105, 106, 107])
    assert math.isclose(disjoint.statistic, 1.0, abs_tol=1e-12)
    assert disjoint.p_value < 0.01
    assert disjoint.significant_at_05 is True


def test_10_js_divergence_symmetry_and_bounds() -> None:
    # Identical -> 0
    zero = compute_js_divergence([10, 20, 30], [20, 40, 60], base=2.0)
    assert math.isclose(zero.divergence, 0.0, abs_tol=1e-12)
    assert zero.units == "bits"

    # Disjoint support -> 1.0 bit, ln(2) nats
    max_bits = compute_js_divergence([1, 0], [0, 1], base=2.0)
    assert math.isclose(max_bits.divergence, 1.0, rel_tol=1e-9)
    assert math.isclose(max_bits.distance, 1.0, rel_tol=1e-9)

    max_nats = compute_js_divergence([1, 0], [0, 1], base=math.e)
    assert math.isclose(max_nats.divergence, math.log(2.0), rel_tol=1e-9)
    assert max_nats.units == "nats"

    # Symmetry check
    a = compute_js_divergence([10, 40, 50], [35, 35, 30], base=2.0)
    b = compute_js_divergence([35, 35, 30], [10, 40, 50], base=2.0)
    assert math.isclose(a.divergence, b.divergence, rel_tol=1e-12)


def test_11_bin_continuous_by_reference_preserves_counts() -> None:
    ref = [float(i) for i in range(100)]
    cur = [float(i + 50) for i in range(100)]
    rb, cb, edges = bin_continuous_by_reference(ref, cur, n_bins=5)
    assert sum(rb) == 100
    assert sum(cb) == 100
    assert len(edges) == 4
    assert cb[-1] > rb[-1]


def test_12_page_hinkley_detects_upward_and_downward_step() -> None:
    up_series = [0.01] * 30 + [0.06] * 30
    tr_up = PageHinkleyDetector(delta=0.005, threshold=0.10, min_instances=10, direction="upward").run(up_series)
    assert tr_up.first_alarm_index is not None
    assert 30 <= tr_up.first_alarm_index <= 36

    down_series = [0.95] * 30 + [0.80] * 30
    tr_dn = PageHinkleyDetector(delta=0.01, threshold=0.25, min_instances=10, direction="downward").run(down_series)
    assert tr_dn.first_alarm_index is not None
    assert 30 <= tr_dn.first_alarm_index <= 36


def test_13_cusum_detects_shift_and_backtracks_exact_onset() -> None:
    series = [0.0] * 25 + [2.0] * 15
    tr = TwoSidedCUSUM(mu0=0.0, sigma0=1.0, k_sigma=0.5, h_sigma=4.0).run(series)
    assert tr.first_alarm_direction == "upward"
    # Increment per step post-onset is 2.0 - 0.5 = 1.5; crosses 4.0 on 3rd step (index 27)
    assert tr.first_alarm_index == 27
    assert tr.estimated_onset_index == 25


def test_14_cusum_detects_downward_shift() -> None:
    series = [10.0] * 20 + [7.5] * 15
    tr = TwoSidedCUSUM(mu0=10.0, sigma0=1.0, k_sigma=0.5, h_sigma=4.0).run(series)
    assert tr.first_alarm_direction == "downward"
    assert tr.first_alarm_index == 22
    assert tr.estimated_onset_index == 20


def test_15_wilson_interval_and_normalised_edit_distance() -> None:
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
    lo2, hi2 = wilson_interval(50, 100)
    assert math.isclose(lo2 + hi2, 1.0, abs_tol=1e-9)

    assert normalised_token_edit_distance([], []) == 0.0
    assert normalised_token_edit_distance(["a", "b"], ["a", "b"]) == 0.0
    assert math.isclose(
        normalised_token_edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]),
        2.0 / 4.0,
        rel_tol=1e-9,
    )


def test_16_summarise_implicit_signals_exact_rates() -> None:
    obs = [
        ImplicitSignalObservation(True, 0.2, False, False, True, False),
        ImplicitSignalObservation(False, 0.4, True, False, False, False),
        ImplicitSignalObservation(False, 0.0, False, True, False, True),
        ImplicitSignalObservation(True, 0.2, False, False, False, False),
    ]
    snap = summarise_implicit_signals("test_w", obs)
    assert snap.total_requests == 4
    assert math.isclose(snap.regeneration_rate, 0.5)
    assert math.isclose(snap.mean_edit_distance, 0.2)
    assert math.isclose(snap.schema_violation_rate, 0.25)
    assert math.isclose(snap.refusal_rate, 0.25)


def test_17_rogan_gladen_exact_recovery_and_uninformative_judge_rejection() -> None:
    # True theta = 0.80, q1 = 0.90, q0 = 0.70 -> p_raw = 0.8*0.9 + 0.2*0.3 = 0.78
    theta_hat = rogan_gladen_correction(raw_rate=0.78, tpr=0.90, tnr=0.70)
    assert math.isclose(theta_hat, 0.80, abs_tol=1e-12)

    # Judge at random chance (q1 + q0 = 1.0) must raise ValueError
    with pytest.raises(ValueError):
        rogan_gladen_correction(raw_rate=0.5, tpr=0.6, tnr=0.4)


def test_18_stratified_calibrated_judge_and_neyman_allocation() -> None:
    strata = (
        StratumJudgeStats("en", 0.70, 500, 450, 0.95, 0.90, 200, 100),
        StratumJudgeStats("mr", 0.30, 200, 150, 0.90, 0.60, 100, 50),
    )
    est = estimate_calibrated_judge_quality(strata)
    assert est.ci_95[0] < est.corrected_pass_rate < est.ci_95[1]
    assert est.standard_error > 0.0

    alloc = neyman_stratum_allocation(
        total_budget=500,
        stratum_weights={"en": 0.70, "mr": 0.30},
        stratum_stds={"en": 0.20, "mr": 0.45},
        min_per_stratum=25,
    )
    assert sum(alloc.values()) == 500
    assert alloc["en"] >= 25 and alloc["mr"] >= 25


def test_19_judge_calibration_drift_detects_specificity_collapse() -> None:
    ok = check_judge_calibration_drift(0.94, 0.85, 141, 150, 85, 100)
    assert ok.drift_detected is False
    assert ok.diagnosis == "JUDGE_CALIBRATED"

    bad = check_judge_calibration_drift(0.94, 0.85, 142, 150, 62, 100)
    assert bad.drift_detected is True
    assert bad.diagnosis == "JUDGE_SPECIFICITY_COLLAPSE"
    assert bad.tnr_z_score < -2.576


def test_20_counterfactual_shapley_identity_and_verdicts() -> None:
    # Pure system regression
    m_sys = CounterfactualMatrix(0.94, 0.84, 0.93, 0.83, 400, 400)
    r_sys = separate_drift_from_regression(m_sys)
    assert math.isclose(
        r_sys.system_regression_effect + r_sys.data_drift_effect,
        r_sys.total_delta,
        abs_tol=1e-12,
    )
    assert r_sys.verdict == "SYSTEM_REGRESSION"

    # Pure data drift
    m_data = CounterfactualMatrix(0.94, 0.935, 0.82, 0.815, 400, 400)
    r_data = separate_drift_from_regression(m_data)
    assert math.isclose(
        r_data.system_regression_effect + r_data.data_drift_effect,
        r_data.total_delta,
        abs_tol=1e-12,
    )
    assert r_data.verdict == "DATA_DRIFT"

    # Strong interaction
    m_int = CounterfactualMatrix(0.96, 0.95, 0.94, 0.82, 300, 300)
    r_int = separate_drift_from_regression(m_int)
    assert math.isclose(r_int.interaction_effect, -0.11, abs_tol=1e-9)
    assert r_int.verdict == "MIXED_WITH_INTERACTION"


def test_21_stack_layer_ablation_isolates_single_culprit() -> None:
    res = ablate_stack_layers(
        baseline_quality=0.935,
        layer_toggles=(
            ("weights_sha256", "h0", "h0", 0.935),
            ("quantisation_recipe", "FP8", "INT4_uncal", 0.855),
            ("engine_version", "0.8.4", "0.8.5", 0.931),
        ),
    )
    culprits = [r.layer_name for r in res if r.is_primary_culprit]
    assert culprits == ["quantisation_recipe"]


def test_22_lab_runner_cli_and_summary_json_invariants() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch95" / "run_ch95.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    summary_path = CODE_ROOT / "runs" / "ch95" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 95
    assert data["section_a_replay_and_storage"]["validation_errors"] == 0
    assert data["section_a_replay_and_storage"]["replay_after_eu_crypto_shred"]["unrecoverable_records"] == 12
    assert data["section_b_statistical_drift"]["prompt_length_month_end_drift"]["psi_severity"] == "SIGNIFICANT"
    assert data["section_c_changepoint"]["schema_violation_stream"]["cusum_first_alarm_day"] == 47
    assert data["section_d_online_monitoring"]["judge_drift_incident"]["drift_detected"] is True
    assert data["section_e_counterfactual_attribution"]["incident_1_saffron_quant_regression"]["attribution"]["verdict"] == "SYSTEM_REGRESSION"
    assert data["section_e_counterfactual_attribution"]["incident_2_saffron_traffic_drift"]["attribution"]["verdict"] == "DATA_DRIFT"
    assert data["section_e_counterfactual_attribution"]["incident_3_aldermoor_interaction"]["attribution"]["verdict"] == "MIXED_WITH_INTERACTION"
