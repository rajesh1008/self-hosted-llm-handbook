"""Rigorous pytest suite for Unit 62: Packaging, merging and the model registry."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.registry import (
    ALDERMOOR_AIRGAP_POLICY,
    GIB,
    NILGIRI_LEAN_POLICY,
    SAFFRON_31B_SPEC,
    SAFFRON_OCI_POLICY,
    AtomicModelBundle,
    BundleSigner,
    HardwareEnvelope,
    LineageGraph,
    LineageNode,
    ModelCardContract,
    SignerKeyRecord,
    SyntheticMergeBenchmark,
    build_oci_manifest,
    compare_oci_fleet_distribution,
    dare_merge,
    estimate_format_footprint,
    evaluate_admission_gate,
    linear_merge,
    lora_parameter_count,
    pairwise_task_vector_diagnostics,
    registry_dedup_accounting,
    sha256_text,
    simulate_merge_quantisation_order,
    slerp_merge,
    task_arithmetic_merge,
    ties_merge,
    validate_model_card,
)


def _make_keyring() -> BundleSigner:
    return BundleSigner(
        [
            SignerKeyRecord("eng@org.test", "engineering", "k-eng", b"secret-eng-01"),
            SignerKeyRecord("cb@org.test", "change_board", "k-cb", b"secret-cb-01"),
            SignerKeyRecord("rev@org.test", "engineering", "k-rev", b"secret-rev", revoked=True),
        ]
    )


def _make_sample_bundle(osi: bool = True, offline: bool = True) -> AtomicModelBundle:
    return AtomicModelBundle(
        bundle_name="saffron/tax-triage",
        semantic_version="v2.1.0",
        created_at_utc="2027-03-18T10:00:00Z",
        artifact_format="safetensors_fp8",
        base_model_id="gemma-4-31b",
        base_weights_digests={"shard0.safetensors": sha256_text("shard0-bytes")},
        adaptation_kind="lora_adapter",
        adaptation_payload={
            "lora_rank": 32,
            "adapter_weights_digest": sha256_text("adapter-bytes"),
        },
        tokenizer_json_digest=sha256_text("tok-json"),
        tokenizer_config_digest=sha256_text("tok-cfg"),
        chat_template_digest=sha256_text("chat-tpl"),
        stop_tokens=["<eos>", "<end_of_turn>"],
        generation_config_digest=sha256_text("gen-cfg"),
        generation_profile_fingerprint="efd01329ce67d24d",
        licence_spdx="Apache-2.0" if osi else "Custom-NonOSI",
        osi_approved=osi,
        licence_file_digest=sha256_text("license-text"),
        dataset_manifest_digest=sha256_text("dataset-v1"),
        eval_golden_set_digest=sha256_text("golden-v1"),
        eval_metrics={"golden_accuracy": 0.88, "strict_json_contract_rate": 0.99},
        offline_only=offline,
    )


def _make_sample_card(bundle: AtomicModelBundle, client_facing: bool = False) -> ModelCardContract:
    return ModelCardContract(
        model_id=bundle.bundle_name,
        semantic_version=bundle.semantic_version,
        bundle_digest=bundle.compute_digest(),
        intended_use="Tax notice routing",
        prohibited_uses=("Unreviewed filing",),
        client_facing=client_facing,
        licence_spdx=bundle.licence_spdx,
        osi_approved=bundle.osi_approved,
        parent_bundle_digests=(sha256_text("base-root"),),
        adaptation_or_merge_summary="LoRA r=32",
        tokenizer_chat_template_digest=bundle.chat_template_digest,
        hardware_envelope=HardwareEnvelope("1x H100 80 GiB", 16384, 15, 72.0),
        golden_set_id="golden-2000",
        evaluation_metrics=dict(bundle.eval_metrics),
        known_limitations=("Requires grammar constraints",),
        owner_email="ml@saffronledger.in",
        review_cadence_days=90,
    )


# --- 1. Model Merging Mathematics & Boundary Tests ---


def test_linear_merge_normalisation_and_shape_guard() -> None:
    a = np.array([2.0, 4.0])
    b = np.array([6.0, 8.0])
    merged = linear_merge([a, b], weights=[1.0, 3.0], normalise=True)
    np.testing.assert_allclose(merged, np.array([5.0, 7.0]))
    with pytest.raises(ValueError, match="Shape mismatch"):
        linear_merge([a, np.array([1.0, 2.0, 3.0])])
    with pytest.raises(ValueError, match="non-zero"):
        linear_merge([a, b], weights=[1.0, -1.0], normalise=True)


def test_slerp_preserves_norm_on_60_degree_geodesic() -> None:
    theta_a = np.array([10.0, 0.0, 0.0])
    theta_b = np.array([5.0, 5.0 * np.sqrt(3.0), 0.0])
    lerp_mid = linear_merge([theta_a, theta_b], [0.5, 0.5])
    slerp_mid, info = slerp_merge(theta_a, theta_b, t=0.5)
    assert np.isclose(info["omega_deg"], 60.0, atol=1e-6)
    assert info["used_lerp_fallback"] == 0.0
    # LERP shrinks norm by 1 - cos(30 deg) = 13.397%
    assert np.isclose(np.linalg.norm(lerp_mid), 10.0 * np.cos(np.radians(30.0)), atol=1e-6)
    # SLERP preserves exact norm 10.0 at midpoint (30 deg)
    assert np.isclose(np.linalg.norm(slerp_mid), 10.0, atol=1e-6)
    np.testing.assert_allclose(
        slerp_mid, np.array([10.0 * np.cos(np.radians(30.0)), 5.0, 0.0]), atol=1e-6
    )


def test_slerp_collinear_fallback_and_bounds() -> None:
    a = np.array([3.0, 4.0])
    b = np.array([6.0, 8.0])  # exact same direction, 2x norm
    mid, info = slerp_merge(a, b, t=0.5)
    assert info["used_lerp_fallback"] == 1.0
    assert np.isclose(np.linalg.norm(mid), 7.5, atol=1e-6)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        slerp_merge(a, b, t=1.2)


def test_task_arithmetic_exact_formula_and_conflict_detection() -> None:
    base = np.array([1.0, 2.0, 3.0])
    m1 = np.array([2.0, 1.0, 3.0])  # tau1 = [+1, -1, 0]
    m2 = np.array([0.0, 3.0, 5.0])  # tau2 = [-1, +1, +2]
    merged, diag = task_arithmetic_merge(base, [m1, m2], lambdas=[0.5, 0.5])
    # delta = [0, 0, +1] -> merged = [1, 2, 4]
    np.testing.assert_allclose(merged, np.array([1.0, 2.0, 4.0]))
    # 2 of 3 active coordinates have opposing signs
    assert np.isclose(diag.sign_conflict_rate, 2.0 / 3.0, atol=1e-6)


def test_ties_merge_trim_elect_disjoint_exact_hand_example() -> None:
    base = np.zeros(4, dtype=np.float64)
    # density=0.50 keeps top 2 magnitudes per model:
    # m1 keeps idx 0 (+0.8), idx 2 (+0.6)
    # m2 keeps idx 1 (+0.9), idx 0 (-0.3)
    # m3 keeps idx 0 (+0.4), idx 3 (+0.7)
    m1 = np.array([+0.8, -0.05, +0.6, -0.02])
    m2 = np.array([-0.3, +0.9, +0.05, -0.01])
    m3 = np.array([+0.4, -0.04, -0.02, +0.7])
    merged, diag = ties_merge(base, [m1, m2, m3], density=0.50, merge_scale=1.0)
    # idx 0: total mass +0.8 - 0.3 + 0.4 = +0.9 -> elected + -> disjoint mean of (+0.8, +0.4) = +0.6
    # idx 1: only +0.9 -> +0.9
    # idx 2: only +0.6 -> +0.6
    # idx 3: only +0.7 -> +0.7
    np.testing.assert_allclose(merged, np.array([0.6, 0.9, 0.6, 0.7]), atol=1e-9)
    assert np.isclose(diag.retained_fraction, 0.50, atol=1e-6)
    assert np.isclose(diag.sign_conflict_rate, 0.25, atol=1e-6)


def test_ties_invalid_density_rejected() -> None:
    base = np.zeros(4)
    with pytest.raises(ValueError, match="density"):
        ties_merge(base, [base + 1.0], density=0.0)
    with pytest.raises(ValueError, match="density"):
        ties_merge(base, [base + 1.0], density=1.5)


def test_dare_unbiased_expectation_and_variance_scaling() -> None:
    base = np.zeros(100_000, dtype=np.float64)
    tau = np.full(100_000, 0.40, dtype=np.float64)
    p = 0.75
    merged, diag = dare_merge(base, [base + tau], drop_rate=p, use_ties=False, merge_scale=1.0, seed=7)
    # Unbiased in expectation: mean(merged) ~ 0.40
    assert abs(float(np.mean(merged)) - 0.40) < 0.01
    # Theoretical variance = tau^2 * p / (1 - p) = 0.16 * 3 = 0.48
    assert abs(float(np.var(merged)) - 0.48) < 0.02
    assert np.isclose(diag.extra["theoretical_variance_factor"], 3.0, atol=1e-6)
    with pytest.raises(ValueError, match="drop_rate"):
        dare_merge(base, [base + tau], drop_rate=1.0)


def test_pairwise_task_vector_diagnostics_geometry() -> None:
    base = np.zeros(4)
    m_same = np.array([1.0, 2.0, 0.0, 0.0])
    m_opp = np.array([-1.0, -2.0, 0.0, 0.0])
    stats = pairwise_task_vector_diagnostics(base, [m_same, m_opp], ["a", "b"])
    assert len(stats) == 1
    assert np.isclose(stats[0].cosine_similarity, -1.0, atol=1e-6)
    assert np.isclose(stats[0].sign_conflict_rate, 1.0, atol=1e-6)
    assert np.isclose(stats[0].overlap_active_fraction, 0.5, atol=1e-6)


def test_synthetic_benchmark_ties_beats_ta_and_prose_breaks_json() -> None:
    bench = SyntheticMergeBenchmark(dim=256, n_eval=400, seed=20270315)
    m2_ta, _ = task_arithmetic_merge(
        bench.theta_base, [bench.theta_tax, bench.theta_inv], lambdas=[0.5, 0.5]
    )
    m2_ties, _ = ties_merge(
        bench.theta_base, [bench.theta_tax, bench.theta_inv], density=0.30, merge_scale=1.0
    )
    m3_ties, _ = ties_merge(
        bench.theta_base,
        [bench.theta_tax, bench.theta_inv, bench.theta_pol],
        density=0.30,
        merge_scale=1.0,
    )
    s2_ta = bench.evaluate(m2_ta, "2ta")
    s2_ties = bench.evaluate(m2_ties, "2ties")
    s3_ties = bench.evaluate(m3_ties, "3ties")
    # TIES preserves strong accuracy & high strict JSON on compatible pair
    assert s2_ties.compatible_pair_mean_acc >= s2_ta.compatible_pair_mean_acc
    assert s2_ties.strict_json_contract_rate >= 0.95
    # Adding conversational policy_qa severely degrades strict JSON contract
    assert s3_ties.strict_json_contract_rate < s2_ties.strict_json_contract_rate - 0.15


def test_dare_ties_retains_accuracy_at_p70_and_degrades_at_p95() -> None:
    bench = SyntheticMergeBenchmark(dim=256, n_eval=400, seed=20270315)
    m_p70, diag_p70 = dare_merge(
        bench.theta_base, [bench.theta_tax, bench.theta_inv], drop_rate=0.70, use_ties=True, seed=20270315
    )
    m_p95, diag_p95 = dare_merge(
        bench.theta_base, [bench.theta_tax, bench.theta_inv], drop_rate=0.95, use_ties=True, seed=20270315
    )
    s70 = bench.evaluate(m_p70, "p70")
    s95 = bench.evaluate(m_p95, "p95")
    assert s70.compatible_pair_mean_acc > 0.90
    assert s95.compatible_pair_mean_acc < s70.compatible_pair_mean_acc - 0.10
    assert np.isclose(diag_p70.extra["theoretical_pair_overlap"], 0.09, atol=1e-6)
    assert np.isclose(diag_p95.extra["theoretical_variance_factor"], 19.0, atol=1e-6)


def test_aldermoor_rejects_unpinned_component_and_missing_stop_tokens() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle(osi=True, offline=True)
    b.chat_template_digest = "unpinned"
    b.stop_tokens = []
    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    signer.sign(b, "k-cb", "2027-03-18T10:02:00Z")
    c = _make_sample_card(b)
    verdict = evaluate_admission_gate(ALDERMOOR_AIRGAP_POLICY, signer, b, c)
    assert not verdict.admitted
    assert "UNPINNED_COMPONENT:chat_template_digest" in verdict.reasons
    assert "MISSING_STOP_TOKENS" in verdict.reasons


# --- 2. Packaging Sizing, OCI Dedup & Double-Quantisation Tests ---


def test_lora_parameter_count_exact_31b() -> None:
    p_r32 = lora_parameter_count(SAFFRON_31B_SPEC, rank=32)
    p_r16 = lora_parameter_count(SAFFRON_31B_SPEC, rank=16)
    assert p_r32 == 2 * p_r16
    # Verify hand calculation for 1 layer at r=32:
    # q(5376+5376)=10752, k(5376+1344)=6720, v(6720), o(10752),
    # gate/up/down each (5376+21504)=26880 x 3 = 80640 -> sum=115,584 -> x32 x62 = 229,318,656
    assert p_r32 == 62 * 32 * (10752 + 6720 + 6720 + 10752 + 3 * 26880)
    with pytest.raises(ValueError):
        lora_parameter_count(SAFFRON_31B_SPEC, rank=0)


def test_format_footprint_gib_vs_gb_distinction() -> None:
    fp_fp8 = estimate_format_footprint(SAFFRON_31B_SPEC.total_params, "safetensors_fp8")
    assert fp_fp8.total_gb > fp_fp8.total_gib  # decimal GB > binary GiB always
    assert np.isclose(fp_fp8.total_gb / fp_fp8.total_gib, GIB / 1e9, atol=1e-4)
    fp_q4 = estimate_format_footprint(SAFFRON_31B_SPEC.total_params, "gguf_q4_k_m")
    assert fp_q4.total_gib < fp_fp8.total_gib


def test_oci_fleet_dedup_savings_monotonic() -> None:
    rows = compare_oci_fleet_distribution(SAFFRON_31B_SPEC, [1, 3, 6, 12])
    # At N=1 adapter adds small overhead; for N>=2 dedup saves substantial storage
    assert rows[1].storage_saved_pct > 60.0
    assert rows[3].storage_saved_pct > 88.0
    assert rows[1].incremental_workload_pull_sec_10gbps < 1.0


def test_merge_quantisation_order_double_quant_penalty() -> None:
    res = simulate_merge_quantisation_order(ranks=(8, 16, 32, 64), seed=20270316)
    assert len(res) == 4
    for row in res:
        # 2-pass double quantisation must produce strictly higher MSE than 1-pass canonical merge
        assert row.two_pass_mse > row.one_pass_mse
        assert row.mse_inflation_ratio > 1.25


# --- 3. Atomic Bundle Signing, Tamper Detection & Registry Policies ---


def test_atomic_bundle_digest_determinism_and_sensitivity() -> None:
    b1 = _make_sample_bundle()
    b2 = copy.deepcopy(b1)
    assert b1.compute_digest() == b2.compute_digest()
    b2.stop_tokens.append("<|im_end|>")
    assert b1.compute_digest() != b2.compute_digest()


def test_signer_verifies_valid_dual_quorum() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle()
    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    signer.sign(b, "k-cb", "2027-03-18T10:02:00Z")
    ok, errs = signer.verify_bundle(
        b, required_roles=("engineering", "change_board"), min_valid_signatures=2
    )
    assert ok and errs == []


def test_duplicate_single_signer_cannot_spoof_dual_quorum() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle()
    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    signer.sign(b, "k-eng", "2027-03-18T10:02:00Z")
    ok, errs = signer.verify_bundle(
        b, required_roles=("engineering", "change_board"), min_valid_signatures=2
    )
    assert not ok
    assert any("INSUFFICIENT_QUORUM" in e for e in errs)
    assert any("MISSING_REQUIRED_ROLE:change_board" in e for e in errs)


def test_revoked_key_cannot_sign_and_tampered_component_detected() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle()
    with pytest.raises(ValueError, match="revoked"):
        signer.sign(b, "k-rev", "2027-03-18T10:01:00Z")

    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    ok, errs = signer.verify_bundle(
        b,
        required_roles=("engineering",),
        observed_component_bytes={"chat_template": b"chat-tpl "},  # 1 extra space!
    )
    assert not ok
    assert any("DIGEST_MISMATCH:chat_template" in e for e in errs)


def test_post_signing_mutation_detected() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle()
    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    b.generation_profile_fingerprint = "0000000000000000"
    ok, errs = signer.verify_bundle(b, min_valid_signatures=1)
    assert not ok
    assert any("BUNDLE_TAMPERED_AFTER_SIGNING" in e for e in errs)


def test_oci_manifest_forbids_latest_and_deduplicates_shared_base() -> None:
    b1 = _make_sample_bundle()
    b2 = _make_sample_bundle()
    b2.bundle_name = "saffron/invoice-extract"
    b2.adaptation_payload = {
        "lora_rank": 32,
        "adapter_weights_digest": sha256_text("adapter-2-bytes"),
    }
    c1 = _make_sample_card(b1)
    c2 = _make_sample_card(b2)
    sizes = {"shard0.safetensors": 30_000_000_000, "adapter_model.safetensors": 300_000_000}

    with pytest.raises(ValueError, match=":latest"):
        build_oci_manifest("reg/llm/tax", "latest", b1, sizes, c1.digest())

    m1 = build_oci_manifest("reg/llm/tax", "v2.1.0", b1, sizes, c1.digest())
    m2 = build_oci_manifest("reg/llm/inv", "v2.1.0", b2, sizes, c2.digest())
    dedup = registry_dedup_accounting([m1, m2])
    assert dedup["storage_saved_pct"] > 48.0
    assert dedup["unique_bytes"] < 31_000_000_000


def test_model_card_validation_catches_digest_and_hardware_errors() -> None:
    b = _make_sample_bundle()
    c = _make_sample_card(b)
    ok, errs = validate_model_card(c, b)
    assert ok and errs == []

    bad_card = ModelCardContract(
        **{**c.__dict__, "bundle_digest": sha256_text("wrong"), "hardware_envelope": HardwareEnvelope("x", 0, 1, 80.0)}
    )
    ok2, errs2 = validate_model_card(bad_card, b)
    assert not ok2
    assert "CARD_BUNDLE_DIGEST_MISMATCH" in errs2
    assert "CARD_INVALID_HARDWARE_ENVELOPE" in errs2


def test_aldermoor_airgap_rejects_single_signed_non_osi_and_online() -> None:
    signer = _make_keyring()
    # Single-signed
    b_single = _make_sample_bundle(osi=True, offline=True)
    signer.sign(b_single, "k-eng", "2027-03-18T10:01:00Z")
    c_single = _make_sample_card(b_single)
    v_saffron = evaluate_admission_gate(SAFFRON_OCI_POLICY, signer, b_single, c_single)
    v_aldermoor = evaluate_admission_gate(ALDERMOOR_AIRGAP_POLICY, signer, b_single, c_single)
    assert v_saffron.admitted
    assert not v_aldermoor.admitted
    assert any("MISSING_REQUIRED_ROLE:change_board" in r for r in v_aldermoor.reasons)

    # Dual-signed non-OSI + online
    b_bad = _make_sample_bundle(osi=False, offline=False)
    signer.sign(b_bad, "k-eng", "2027-03-18T10:01:00Z")
    signer.sign(b_bad, "k-cb", "2027-03-18T10:02:00Z")
    c_bad = _make_sample_card(b_bad, client_facing=False)
    v_bad = evaluate_admission_gate(ALDERMOOR_AIRGAP_POLICY, signer, b_bad, c_bad)
    assert not v_bad.admitted
    assert any("NON_OSI_LICENCE_REJECTED" in r for r in v_bad.reasons)
    assert "EXTERNAL_HUB_RESOLUTION_FORBIDDEN" in v_bad.reasons


def test_nilgiri_lean_policy_allows_missing_model_card_but_blocks_client_non_osi() -> None:
    signer = _make_keyring()
    b = _make_sample_bundle(osi=False, offline=False)
    signer.sign(b, "k-eng", "2027-03-18T10:01:00Z")
    v_internal = evaluate_admission_gate(NILGIRI_LEAN_POLICY, signer, b, card=None, client_facing=False)
    v_client = evaluate_admission_gate(NILGIRI_LEAN_POLICY, signer, b, card=None, client_facing=True)
    assert v_internal.admitted
    assert not v_client.admitted
    assert any("CLIENT_FACING_NON_OSI_REJECTED" in r for r in v_client.reasons)


def test_lineage_graph_blast_radius_and_cycle_guard() -> None:
    g = LineageGraph()
    d0 = sha256_text("base")
    d1 = sha256_text("sft1")
    d2 = sha256_text("sft2")
    dm = sha256_text("merged")
    dq = sha256_text("gguf")
    g.register(LineageNode(d0, "base", "base", (), sha256_text("pre")))
    g.register(LineageNode(d1, "sft1", "sft", (d0,), sha256_text("ds1")))
    g.register(LineageNode(d2, "sft2", "sft", (d0,), sha256_text("ds2")))
    g.register(LineageNode(dm, "merged", "merged", (d1, d2), sha256_text("m")))
    g.register(LineageNode(dq, "gguf", "quantised", (dm,), sha256_text("q")))

    assert set(g.blast_radius(d0)) == {d1, d2, dm, dq}
    assert set(g.blast_radius(d1)) == {dm, dq}
    assert g.root_bases(dq) == [d0]
    with pytest.raises(ValueError, match="Unknown parent"):
        g.register(LineageNode(sha256_text("orphan"), "o", "sft", (sha256_text("missing"),), sha256_text("x")))


# --- 4. End-to-End Lab Runner & Summary Schema Verification ---


def test_lab_runner_cli_and_summary_schema() -> None:
    code_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(code_root / "labs" / "ch62" / "run_ch62.py")],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Lab K / Lab O | Unit 62]" in proc.stdout
    summary_path = code_root / "runs" / "ch62" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 62
    assert data["section_a_worked_math"]["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_b_merge_benchmark"]["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_c_packaging_economics"]["status"] == "SIMULATED (Tier T0)"
    assert data["section_d_registry_security"]["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    # Verify Aldermoor rejects 1-byte template drift and single-signed bundles
    mat = data["section_d_registry_security"]["admission_matrix"]
    assert mat["valid_dual_signed_osi"]["aldermoor_airgap"]["admitted"] is True
    assert mat["single_signed_eng_only"]["aldermoor_airgap"]["admitted"] is False
    assert mat["chat_template_1byte_drift"]["aldermoor_airgap"]["admitted"] is False
    assert mat["chat_template_1byte_drift"]["saffron_oci"]["admitted"] is False
