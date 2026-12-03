"""Unit and integration tests for Unit 109 (Capstone 6: Aldermoor Sovereign & Air-Gap)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.cap6_sovereign import (
    REQUIRED_OFFLINE_ENV_LOCKS,
    HostNetworkPlaneTelemetry,
    PerimeterTapPlaneTelemetry,
    RuntimePlaneTelemetry,
    StagedArtifact,
    assemble_auditor_inspection_pack,
    binary_gib_to_decimal_gb,
    build_canonical_aldermoor_bundle,
    build_hash_chained_audit_log,
    build_valid_safetensors_bytes,
    clopper_pearson_zero_event_upper_bound,
    compare_ref_arch_10_to_13,
    compute_audit_storage_gib,
    compute_manifest_merkle_root,
    decimal_gb_to_binary_gib,
    default_aldermoor_candidates,
    default_aldermoor_regulatory_controls,
    evaluate_confidential_computing_postures,
    evaluate_model_admission,
    run_transfer_quarantine_pipeline,
    scan_artifact_for_pickle_risk,
    sign_manifest_custodian,
    size_aldermoor_replica_layout,
    size_internal_mirror_topology,
    validate_safetensors_blob,
    verify_aldermoor_estate,
    verify_hash_chained_audit_log,
    verify_three_plane_zero_egress,
)


def test_decimal_gb_binary_gib_roundtrip_and_guard() -> None:
    gib_80 = decimal_gb_to_binary_gib(80.0)
    assert gib_80 == pytest.approx(74.505805969, rel=1e-6)
    assert binary_gib_to_decimal_gb(gib_80) == pytest.approx(80.0, rel=1e-9)
    with pytest.raises(ValueError):
        decimal_gb_to_binary_gib(-1.0)
    with pytest.raises(ValueError):
        binary_gib_to_decimal_gb(-0.5)


def test_aldermoor_chapter8_tp1_vs_tp4_concurrency_reconciliation() -> None:
    gpt_oss = default_aldermoor_candidates()[0]
    tp1 = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=1, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
    )
    tp4 = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=4, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
    )
    tp4_cons = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=4, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=3.0
    )
    assert tp1.replicas_on_node == 8
    assert tp1.max_concurrent_per_replica == 1
    assert tp1.max_concurrent_node == 8
    assert tp1.kv_pool_per_replica_gib == pytest.approx(2.235, abs=0.01)

    assert tp4.replicas_on_node == 2
    assert tp4.max_concurrent_per_replica == 180
    assert tp4.max_concurrent_node == 360
    assert tp4_cons.max_concurrent_node == 338
    assert tp4.nightly_replay_node_time_pct == pytest.approx(3.20, abs=0.05)


def test_sizing_rejects_invalid_tp_or_memory_util() -> None:
    gpt_oss = default_aldermoor_candidates()[0]
    with pytest.raises(ValueError):
        size_aldermoor_replica_layout(gpt_oss, tp_degree=3)
    with pytest.raises(ValueError):
        size_aldermoor_replica_layout(gpt_oss, tp_degree=4, gpu_memory_utilization=0.99)
    with pytest.raises(ValueError):
        size_aldermoor_replica_layout(gpt_oss, tp_degree=4, context_tokens=0)


def test_strict_osi_only_admission_gate() -> None:
    estate = verify_aldermoor_estate()
    assert estate["node_spec"]["node_tpp"] == 126_650
    assert estate["node_spec"]["tpp_pct_of_threshold"] == pytest.approx(1.06, abs=0.01)
    assert estate["admitted_models"] == [
        "gpt-oss-120b-mxfp4",
        "qwen3-32b-clinical-fp8",
        "gemma4-31b-clinical-fp8",
    ]
    verdicts = {row["model_id"]: row for row in estate["osi_admission_gate"]}
    assert verdicts["mistral-large-4-mxfp4"]["verdict"] == "REJECTED_HARD_POLICY"
    assert verdicts["llama-3.3-70b-fp8"]["verdict"] == "REJECTED_HARD_POLICY"
    assert verdicts["legacy-clin-70b-pickle-bin"]["verdict"] == "REJECTED_HARD_POLICY"
    assert verdicts["deepseek-v4-flash-mxfp4"]["verdict"] == "PENDING_MANIFEST_OR_SIZING"


def test_confidential_computing_postures_hopper_vs_blackwell() -> None:
    postures = {p.posture_id: p for p in evaluate_confidential_computing_postures()}
    assert postures["airgap_physical_no_tee"].throughput_retention_pct == 100.0
    assert postures["h100_cc_on_single_gpu_cloud"].protects_against_cloud_host_admin is True
    assert postures["h100_cc_on_single_gpu_cloud"].dma_bounce_overhead_pct == pytest.approx(8.4)
    assert postures["h100_cc_on_tp4_bounce"].effective_allreduce_gb_s == pytest.approx(28.0)
    assert postures["h100_cc_on_tp4_bounce"].verdict == "NOT_RECOMMENDED_HOPPER_TP4"
    assert postures["blackwell_b200_nvlink_tee"].throughput_retention_pct > 95.0


def test_ref_arch_10_to_13_comparator_invariants() -> None:
    blueprints = compare_ref_arch_10_to_13()
    assert [b.ref_arch_id for b in blueprints] == ["RefArch-10", "RefArch-11", "RefArch-12", "RefArch-13"]
    for b in blueprints:
        assert b.verified_exit_working_days <= b.exit_limit_working_days
        assert b.audit_storage_7yr_or_policy_gib > 0
        assert b.annual_sovereign_tco_eur < b.annual_shadow_api_eur
    by_id = {b.ref_arch_id: b for b in blueprints}
    assert by_id["RefArch-10"].breach_notification_hours == 4
    assert by_id["RefArch-12"].audit_retention_years == 10
    assert by_id["RefArch-13"].compulsion_set == ("DE", "EU")


def test_audit_storage_sizing_decimal_vs_binary_exactness() -> None:
    # 120,000 records/mo * 120 months = 14,400,000 records * 26,000 B = 374.400 GB raw
    res = compute_audit_storage_gib(120_000, 26.0, retention_years=10, replication_factor=3, worm_index_overhead_pct=0.15)
    assert res["total_records"] == 14_400_000.0
    assert res["raw_decimal_gb"] == pytest.approx(374.4, abs=1e-3)
    assert res["raw_binary_gib"] == pytest.approx(374.4e9 / (2**30), abs=1e-2)
    assert res["replicated_decimal_gb"] == pytest.approx(374.4 * 1.15 * 3.0, abs=1e-2)
    with pytest.raises(ValueError):
        compute_audit_storage_gib(0, 26.0, 10)


def test_five_plane_mirror_topology_bits_to_bytes_and_storage() -> None:
    sizing = size_internal_mirror_topology(shuttle_link_gbps=10.0, media_efficiency=0.72)
    assert len(sizing.planes) == 5
    assert sizing.total_seed_decimal_gb == pytest.approx(437.0, abs=0.01)
    assert sizing.total_seed_binary_gib == pytest.approx(437.0e9 / (2**30), abs=0.05)
    # 10 Gbps / 8 = 1,250 MB/s * 0.72 = 900.0 MB/s
    assert sizing.effective_transfer_mb_s == pytest.approx(900.0, abs=0.1)
    assert sizing.monthly_delta_decimal_gb == pytest.approx(49.0, abs=0.01)
    # 2 passes * 49,000 MB / 900 MB/s / 60 = 1.8148 min + 18 min = 19.81 min
    assert sizing.monthly_delta_transfer_minutes == pytest.approx(1.81, abs=0.02)
    assert sizing.total_change_window_minutes == pytest.approx(19.81, abs=0.02)


def test_safetensors_validator_accepts_valid_and_rejects_malformed() -> None:
    valid = build_valid_safetensors_bytes({"w": ("BF16", [4, 4], 32), "b": ("F32", [4], 16)})
    ok, findings = validate_safetensors_blob(valid)
    assert ok is True
    assert findings == []

    # Truncated payload must fail
    ok_trunc, f_trunc = validate_safetensors_blob(valid[:-4])
    assert ok_trunc is False
    assert any("out of bounds" in msg or "Truncated" in msg for msg in f_trunc)

    # Trailing unindexed bytes must fail
    ok_trail, f_trail = validate_safetensors_blob(valid + b"\x00\x00")
    assert ok_trail is False
    assert any("Trailing" in msg for msg in f_trail)


def test_pickle_quarantine_catches_extensions_raw_pickle_and_disguised_zip() -> None:
    chk_bin = scan_artifact_for_pickle_risk(StagedArtifact("pytorch_model.bin", b"\x80\x04payload"))
    assert chk_bin.passed is False
    assert chk_bin.file_kind == "forbidden_pickle_weight"

    chk_zip = scan_artifact_for_pickle_risk(
        StagedArtifact("fake.safetensors", b"PK\x03\x04\x14\x00archive/data.pkl")
    )
    assert chk_zip.passed is False
    assert any("ZIP magic" in m for m in chk_zip.findings)

    chk_raw_pkl = scan_artifact_for_pickle_risk(
        StagedArtifact("sneaky.safetensors", b"\x80\x04\x95\x00\x00\x00\x00")
    )
    assert chk_raw_pkl.passed is False
    assert any("pickle protocol magic" in m for m in chk_raw_pkl.findings)


def test_dual_custodian_transfer_passes_canonical_bundle() -> None:
    artifacts, keys, ticket = build_canonical_aldermoor_bundle()
    hashes = {a.rel_path: hashlib.sha256(a.raw_bytes).hexdigest() for a in artifacts}
    root = compute_manifest_merkle_root(hashes, "B-01", ticket)
    nonce = "N-01"
    sigs = [
        sign_manifest_custodian(root, "custodian_a_release_eng", keys["custodian_a_release_eng"], nonce),
        sign_manifest_custodian(root, "custodian_b_dpo_sec", keys["custodian_b_dpo_sec"], nonce),
    ]
    rep = run_transfer_quarantine_pipeline("B-01", ticket, artifacts, sigs, keys, nonce)
    assert rep.verdict == "RELEASE_TO_AIRGAP_MIRROR"
    assert rep.custodian_signatures_valid == 2
    assert rep.osi_licence_verified is True
    assert rep.pickle_quarantine_clean is True


def test_dual_custodian_rejects_self_approval_and_tampering_and_stale_nonce() -> None:
    artifacts, keys, ticket = build_canonical_aldermoor_bundle()
    hashes = {a.rel_path: hashlib.sha256(a.raw_bytes).hexdigest() for a in artifacts}
    root = compute_manifest_merkle_root(hashes, "B-02", ticket)
    nonce = "N-02"
    sig_a = sign_manifest_custodian(root, "custodian_a_release_eng", keys["custodian_a_release_eng"], nonce)
    sig_b = sign_manifest_custodian(root, "custodian_b_dpo_sec", keys["custodian_b_dpo_sec"], nonce)

    # 1. Self-approval (Custodian A twice)
    rep_self = run_transfer_quarantine_pipeline("B-02", ticket, artifacts, [sig_a, sig_a], keys, nonce)
    assert rep_self.verdict == "QUARANTINE_REJECTED"
    assert rep_self.distinct_custodians_ok is False

    # 2. Tampered byte in config.json after signing
    tampered = [
        StagedArtifact(a.rel_path, a.raw_bytes + b" ") if a.rel_path == "config.json" else a
        for a in artifacts
    ]
    rep_tamper = run_transfer_quarantine_pipeline("B-02", ticket, tampered, [sig_a, sig_b], keys, nonce)
    assert rep_tamper.verdict == "QUARANTINE_REJECTED"
    assert any("Invalid cryptographic signature" in e for e in rep_tamper.blocking_errors)

    # 3. Stale nonce replay
    rep_stale = run_transfer_quarantine_pipeline("B-02", ticket, artifacts, [sig_a, sig_b], keys, "N-NEW-99")
    assert rep_stale.verdict == "QUARANTINE_REJECTED"
    assert any("Replay/stale nonce" in e for e in rep_stale.blocking_errors)


def test_dual_custodian_rejects_missing_metadata_and_non_osi_licence() -> None:
    artifacts, keys, ticket = build_canonical_aldermoor_bundle()
    # Drop chat_template.jinja
    incomplete = [a for a in artifacts if a.rel_path != "chat_template.jinja"]
    hashes = {a.rel_path: hashlib.sha256(a.raw_bytes).hexdigest() for a in incomplete}
    root = compute_manifest_merkle_root(hashes, "B-03", ticket)
    nonce = "N-03"
    sigs = [
        sign_manifest_custodian(root, "custodian_a_release_eng", keys["custodian_a_release_eng"], nonce),
        sign_manifest_custodian(root, "custodian_b_dpo_sec", keys["custodian_b_dpo_sec"], nonce),
    ]
    rep = run_transfer_quarantine_pipeline("B-03", ticket, incomplete, sigs, keys, nonce)
    assert rep.verdict == "QUARANTINE_REJECTED"
    assert rep.pinned_metadata_complete is False

    # Non-OSI licence
    bad_lic = [
        StagedArtifact("LICENSE", b"Custom Proprietary", spdx_licence="Custom-Non-OSI")
        if a.rel_path == "LICENSE"
        else a
        for a in artifacts
    ]
    rep_lic = run_transfer_quarantine_pipeline("B-04", ticket, bad_lic, sigs, keys, nonce)
    assert rep_lic.verdict == "QUARANTINE_REJECTED"
    assert rep_lic.osi_licence_verified is False


def test_clopper_pearson_zero_event_bound_math() -> None:
    p_100k = clopper_pearson_zero_event_upper_bound(100_000, alpha=0.05)
    p_120k = clopper_pearson_zero_event_upper_bound(120_000, alpha=0.05)
    assert p_100k * 1e6 == pytest.approx(29.9569, abs=0.01)
    assert p_120k * 1e6 == pytest.approx(24.9641, abs=0.01)
    assert p_120k < p_100k
    with pytest.raises(ValueError):
        clopper_pearson_zero_event_upper_bound(0)
    with pytest.raises(ValueError):
        clopper_pearson_zero_event_upper_bound(100, alpha=1.0)


def test_three_plane_zero_egress_pass_and_failures() -> None:
    tap_sha = "a" * 64
    p1_ok = RuntimePlaneTelemetry(
        env_vars=dict(REQUIRED_OFFLINE_ENV_LOCKS),
        bind_address="127.0.0.1",
        cold_start_hub_probes_attempted=3,
        cold_start_hub_probes_blocked=3,
        telemetry_beacons_sent=0,
        multi_user_session_isolation_verified=True,
    )
    p2_ok = HostNetworkPlaneTelemetry(
        default_deny_egress_active=True,
        allowed_internal_cidrs=("10.42.0.0/16",),
        external_sockets_permitted=0,
        external_syn_packets_blocked=5,
        internal_mirror_requests_ok=100,
        non_rfc1918_dns_queries_permitted=0,
    )
    p3_ok = PerimeterTapPlaneTelemetry(
        soak_hours=72.0,
        inspected_requests=120_000,
        inspected_packets=1_000_000,
        external_bytes_transmitted=0,
        external_dns_queries_observed=0,
        unexpected_tls_sni_handshakes=0,
        tap_capture_sha256=tap_sha,
    )
    rep_ok = verify_three_plane_zero_egress(p1_ok, p2_ok, p3_ok)
    assert rep_ok.verdict == "ZERO_EGRESS_PROVEN"
    assert rep_ok.all_three_planes_pass is True

    # Failure 1: unverified two-browser isolation (Ch 15 rule)
    p1_bad = replace(p1_ok, multi_user_session_isolation_verified=False)
    rep_iso = verify_three_plane_zero_egress(p1_bad, p2_ok, p3_ok)
    assert rep_iso.verdict == "ZERO_EGRESS_FAILED"
    assert rep_iso.plane1_runtime_pass is False

    # Failure 2: single leaked external byte on Perimeter TAP
    p3_leak = replace(p3_ok, external_bytes_transmitted=64)
    rep_leak = verify_three_plane_zero_egress(p1_ok, p2_ok, p3_leak)
    assert rep_leak.verdict == "ZERO_EGRESS_FAILED"
    assert rep_leak.plane3_perimeter_pass is False

    # Failure 3: soak shorter than 72 hours
    p3_short = replace(p3_ok, soak_hours=24.0)
    assert verify_three_plane_zero_egress(p1_ok, p2_ok, p3_short).verdict == "ZERO_EGRESS_FAILED"


def test_worm_hash_chain_detects_tampering_and_deletion() -> None:
    recs = [
        {
            "timestamp_utc": f"2026-12-03T09:0{i}:00Z",
            "clinician_pseudonym": f"DR-{i}",
            "model_manifest_sha256": "b" * 64,
            "generation_profile_fingerprint": "f001",
            "prompt_sha256": "c" * 64,
            "summary_sha256": "d" * 64,
            "replay_batch_invariant_flag": False,
        }
        for i in range(5)
    ]
    chain = build_hash_chained_audit_log(recs)
    ok, errs = verify_hash_chained_audit_log(chain)
    assert ok is True
    assert errs == []

    # Tamper payload of entry 3
    tampered_chain = list(chain)
    tampered_chain[2] = replace(tampered_chain[2], clinician_pseudonym="DR-FORGED")
    ok_t, errs_t = verify_hash_chained_audit_log(tampered_chain)
    assert ok_t is False
    assert any("Tampered entry payload" in e for e in errs_t)

    # Delete entry 2
    deleted_chain = [chain[0], chain[2], chain[3], chain[4]]
    ok_d, errs_d = verify_hash_chained_audit_log(deleted_chain)
    assert ok_d is False
    assert any("Sequence gap" in e or "Broken hash link" in e for e in errs_d)


def test_auditor_inspection_pack_ready_stale_and_missing_digest() -> None:
    controls = default_aldermoor_regulatory_controls("1" * 64, "2" * 64, "3" * 64)
    assert len(controls) == 18

    pack_ready = assemble_auditor_inspection_pack(controls, inspection_date=date(2026, 12, 3))
    assert pack_ready["verdict"] == "AUDIT_READY"
    assert pack_ready["passed_controls"] == 18
    assert pack_ready["coverage_pct"] == 100.0
    assert set(pack_ready["regime_summary"].keys()) == {"EU_AI_ACT", "GDPR", "ISO_42001"}

    # 120 days later, <=90-day controls decay
    pack_stale = assemble_auditor_inspection_pack(controls, inspection_date=date(2027, 4, 2))
    assert pack_stale["verdict"] == "BLOCKED_STALE_EVIDENCE"
    assert "GDPR-06" in pack_stale["stale_controls"]
    assert "EUAI-04" in pack_stale["stale_controls"]

    # Missing/truncated SHA-256 digest blocks immediately
    bad_controls = list(controls)
    bad_controls[0] = replace(bad_controls[0], artefact_sha256="short")
    pack_missing = assemble_auditor_inspection_pack(bad_controls, inspection_date=date(2026, 12, 3))
    assert pack_missing["verdict"] == "BLOCKED_MISSING_EVIDENCE"

    # Future collected date raises ValueError
    with pytest.raises(ValueError):
        assemble_auditor_inspection_pack(controls, inspection_date=date(2026, 1, 1))


def test_model_admission_rejects_low_concurrency_even_when_osi() -> None:
    gpt_oss = default_aldermoor_candidates()[0]
    tp1 = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=1, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
    )
    verdict = evaluate_model_admission(gpt_oss, tp1, min_node_concurrency=32)
    assert verdict.admitted is False
    assert verdict.osi_pass is True
    assert verdict.memory_concurrency_pass is False


def test_lab_r_runner_cli_and_summary_json_deterministic() -> None:
    code_root = Path(__file__).resolve().parents[1]
    runner = code_root / "labs" / "ch109" / "run_ch109.py"
    summary_path = code_root / "runs" / "ch109" / "summary.json"

    proc1 = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc1.stdout
    data1 = summary_path.read_text(encoding="utf-8")
    parsed = json.loads(data1)

    assert parsed["unit"] == 109
    assert parsed["consolidated_section"] == "25.6"
    assert parsed["section_a_b_estate_and_ref_arch"]["chapter8_tp_comparison"]["tp4_2_replicas_change_board"]["max_concurrent_node"] == 360
    assert parsed["section_c_mirror_and_quarantine"]["canonical_transfer_pass"]["verdict"] == "RELEASE_TO_AIRGAP_MIRROR"
    assert parsed["section_d_zero_egress"]["production_soak_proof"]["verdict"] == "ZERO_EGRESS_PROVEN"
    assert parsed["section_e_audit_and_regulatory"]["auditor_inspection_pack"]["verdict"] == "AUDIT_READY"

    # Deterministic re-run produces byte-identical summary.json
    subprocess.run([sys.executable, str(runner)], cwd=str(code_root), check=True, capture_output=True)
    data2 = summary_path.read_text(encoding="utf-8")
    assert data1 == data2


def test_safetensors_rejects_overlapping_offsets_and_zero_tensors() -> None:
    import struct

    # Overlapping offsets [0, 16] and [8, 24]
    hdr_overlap = json.dumps(
        {
            "a": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]},
            "b": {"dtype": "BF16", "shape": [8], "data_offsets": [8, 24]},
        }
    ).encode("utf-8")
    blob_overlap = struct.pack("<Q", len(hdr_overlap)) + hdr_overlap + (b"\x00" * 24)
    ok_ov, f_ov = validate_safetensors_blob(blob_overlap)
    assert ok_ov is False
    assert any("Overlapping" in m for m in f_ov)

    # Zero tensors metadata-only header
    hdr_empty = json.dumps({"__metadata__": {"note": "empty"}}).encode("utf-8")
    blob_empty = struct.pack("<Q", len(hdr_empty)) + hdr_empty
    ok_em, f_em = validate_safetensors_blob(blob_empty)
    assert ok_em is False
    assert any("zero tensors" in m for m in f_em)


def test_mirror_topology_guards_invalid_link_and_efficiency() -> None:
    with pytest.raises(ValueError):
        size_internal_mirror_topology(shuttle_link_gbps=0.0)
    with pytest.raises(ValueError):
        size_internal_mirror_topology(shuttle_link_gbps=10.0, media_efficiency=1.2)


def test_empty_audit_chain_rejected() -> None:
    ok, errs = verify_hash_chained_audit_log([])
    assert ok is False
    assert any("empty" in e for e in errs)

