"""Pytest verification suite for Unit 90 / E5.14 (shlh.confidential and Lab O)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from shlh.confidential import (
    BINARY_GIB,
    DECIMAL_GB,
    TEE_LIMITS_REGISTER,
    EnvelopeKeyManager,
    IntegrityAuditError,
    KeyDestroyedError,
    WorkloadScenario,
    build_aldermoor_e514_adr,
    build_organisation_posture_matrix,
    build_synthetic_pki_and_enclave,
    compute_composite_report_data,
    enclave_unwrap_released_dek,
    estimate_streaming_decryption,
    is_zeroised,
    run_crypto_shred_audit,
    simulate_cc_overhead,
    sweep_multi_gpu_scaling,
    zeroise_key,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------
# 1. Envelope Encryption & Crypto-Shredding Tests
# ----------------------------------------------------------------------


def test_envelope_seal_unseal_roundtrip_and_aad_binding() -> None:
    km = EnvelopeKeyManager("test-kek-01", master_secret=b"\x11" * 32)
    payload = b"MODEL_WEIGHT_SHARD_HEADER_" + b"\xAB" * 4096
    enclave_hash = "a1b2c3d4" * 4
    bundle, dek = km.seal_artefact(
        artefact_id="shard-001.safetensors",
        artefact_class="base_weights",
        tenant_id="aldermoor",
        plaintext=payload,
        sensitivity="proprietary",
        enclave_binding_hash=enclave_hash,
        deterministic_seed=b"seed-1",
    )
    assert len(dek) == 32
    assert bundle.descriptor.size_bytes == len(payload)
    assert km.unseal_artefact(bundle, enclave_hash) == payload

    # Wrong enclave binding hash must raise IntegrityAuditError
    with pytest.raises(IntegrityAuditError):
        km.unseal_artefact(bundle, "ffffffff" * 4)


def test_envelope_detects_ciphertext_tampering() -> None:
    km = EnvelopeKeyManager("test-kek-02", master_secret=b"\x22" * 32)
    enclave_hash = "12345678" * 4
    bundle, _ = km.seal_artefact(
        artefact_id="adapter.safetensors",
        artefact_class="lora_adapter",
        tenant_id="saffron",
        plaintext=b"sensitive-lora-matrix-values-0001",
        sensitivity="proprietary",
        enclave_binding_hash=enclave_hash,
    )
    tampered_ct = bytearray(bundle.ciphertext)
    tampered_ct[0] ^= 0xFF
    bundle.ciphertext = bytes(tampered_ct)
    with pytest.raises(InvalidTag):
        km.unseal_artefact(bundle, enclave_hash)


def test_kek_revocation_destroys_unwrap_capability() -> None:
    km = EnvelopeKeyManager("test-kek-revoke", master_secret=b"\x33" * 32)
    enclave_hash = "9999aaaa" * 4
    bundle, _ = km.seal_artefact(
        artefact_id="train-chunk-01.parquet",
        artefact_class="training_dataset",
        tenant_id="aldermoor",
        plaintext=b"phi-synthetic-clinical-note-001",
        sensitivity="phi_special_category",
        enclave_binding_hash=enclave_hash,
    )
    km.revoke_kek()
    with pytest.raises(KeyDestroyedError):
        km.unseal_artefact(bundle, enclave_hash)


def test_zeroise_key_and_crypto_shred_storage_modes() -> None:
    buf = bytearray(b"\x55" * 32)
    assert not is_zeroised(buf)
    zeroise_key(buf)
    assert is_zeroised(buf)

    # Unencrypted hostPath & standard VM LUKS2 must FAIL PHI audit; CVM modes must PASS
    r_host = run_crypto_shred_audit("a1", b"SENSITIVE_ADAPTER_BYTES_123456", "unencrypted_nvme_hostpath")
    r_std = run_crypto_shred_audit("a1", b"SENSITIVE_ADAPTER_BYTES_123456", "luks2_ephemeral_nvme_standard_vm")
    r_cvm_nvme = run_crypto_shred_audit("a1", b"SENSITIVE_ADAPTER_BYTES_123456", "luks2_ephemeral_nvme_cvm")
    r_cvm_tmpfs = run_crypto_shred_audit("a1", b"SENSITIVE_ADAPTER_BYTES_123456", "tmpfs_inside_cvm_encrypted_dram")

    assert r_host.audit_verdict == "FAIL"
    assert not r_host.nand_ghost_risk_eliminated
    assert r_std.audit_verdict == "FAIL"
    assert not r_std.host_root_blocked
    assert r_cvm_nvme.audit_verdict == "PASS"
    assert r_cvm_tmpfs.audit_verdict == "PASS"
    assert r_cvm_tmpfs.post_shred_decrypt_blocked is True
    assert r_cvm_tmpfs.teardown_shred_ms < r_cvm_nvme.teardown_shred_ms


def test_streaming_decryption_unit_discipline_and_bounds() -> None:
    est = estimate_streaming_decryption(
        "Gemma 4 31B FP8",
        size_gb_decimal=30.7,
        storage_read_gb_s=6.5,
        aes_gcm_per_core_gb_s=4.2,
        decrypt_threads=4,
        pipeline_overlap=0.85,
    )
    # 30.7 decimal GB = 30.7e9 / 2^30 GiB = 28.5916... GiB
    expected_gib = (30.7 * DECIMAL_GB) / BINARY_GIB
    assert est.size_gib_binary == pytest.approx(expected_gib, abs=0.002)
    assert est.effective_decrypt_gb_s == pytest.approx(16.8, abs=1e-6)
    assert est.bottleneck == "storage_io"
    assert est.storage_read_s == pytest.approx(30.7 / 6.5, abs=0.001)
    assert est.pipelined_total_s > est.storage_read_s
    assert est.pipelined_total_s < est.storage_read_s + est.decrypt_compute_s

    with pytest.raises(ValueError):
        estimate_streaming_decryption("bad", size_gb_decimal=-1.0)
    with pytest.raises(ValueError):
        estimate_streaming_decryption("bad", size_gb_decimal=10.0, pipeline_overlap=1.5)


# ----------------------------------------------------------------------
# 2. CPU + GPU Remote Attestation & Zero-Trust KMS Tests
# ----------------------------------------------------------------------


def test_attestation_happy_path_tdx_b200_and_enclave_unwrap() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400
    nonce = kms.issue_challenge_nonce(now)
    evidence, eph_priv = tb.build_evidence(nonce, now, tee_type="INTEL_TDX", gpu_arch="B200_SXM6", num_gpus=4)
    dek = b"\x77" * 32
    decision = kms.verify_and_release_dek(evidence, dek, now)

    assert decision.approved is True
    assert decision.failed_checks == []
    unwrapped = enclave_unwrap_released_dek(eph_priv, decision, nonce)
    assert unwrapped == dek


def test_attestation_happy_path_amd_sev_snp_single_h100() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400
    nonce = kms.issue_challenge_nonce(now)
    evidence, eph_priv = tb.build_evidence(
        nonce, now, tee_type="AMD_SEV_SNP", gpu_arch="H100_SXM5", num_gpus=1, ppcie_mode="OFF"
    )
    dek = b"\x88" * 32
    decision = kms.verify_and_release_dek(evidence, dek, now)
    assert decision.approved is True
    assert enclave_unwrap_released_dek(eph_priv, decision, nonce) == dek


def test_attestation_rejects_debug_enabled_and_smt_enabled() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400

    n1 = kms.issue_challenge_nonce(now)
    ev1, _ = tb.build_evidence(n1, now, debug_enabled=True, num_gpus=1)
    d1 = kms.verify_and_release_dek(ev1, b"\x01" * 32, now)
    assert d1.approved is False
    assert "cpu_debug_disabled" in [c.check_name for c in d1.failed_checks]

    n2 = kms.issue_challenge_nonce(now)
    ev2, _ = tb.build_evidence(n2, now, smt_enabled=True, num_gpus=1)
    d2 = kms.verify_and_release_dek(ev2, b"\x01" * 32, now)
    assert d2.approved is False
    assert "cpu_smt_disabled" in [c.check_name for c in d2.failed_checks]


def test_attestation_rejects_divorced_cpu_gpu_relay_attack() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400
    nonce = kms.issue_challenge_nonce(now)
    ev, _ = tb.build_evidence(nonce, now, break_cross_binding=True, num_gpus=2)
    decision = kms.verify_and_release_dek(ev, b"\x02" * 32, now)
    assert decision.approved is False
    assert "cpu_gpu_pubkey_cross_binding" in [c.check_name for c in decision.failed_checks]


def test_attestation_rejects_gpu_devtools_and_revoked_ocsp() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400

    n1 = kms.issue_challenge_nonce(now)
    ev1, _ = tb.build_evidence(n1, now, cc_mode="DEVTOOLS", num_gpus=1)
    d1 = kms.verify_and_release_dek(ev1, b"\x03" * 32, now)
    assert d1.approved is False
    assert "gpu[0]_cc_mode_strict_on" in [c.check_name for c in d1.failed_checks]

    n2 = kms.issue_challenge_nonce(now)
    ev2, _ = tb.build_evidence(n2, now, ocsp_status="REVOKED", num_gpus=1)
    d2 = kms.verify_and_release_dek(ev2, b"\x03" * 32, now)
    assert d2.approved is False
    assert "gpu[0]_ocsp_revocation" in [c.check_name for c in d2.failed_checks]


def test_attestation_rejects_replay_and_expired_quote() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400
    nonce = kms.issue_challenge_nonce(now)
    ev, _ = tb.build_evidence(nonce, now, num_gpus=1)

    d_ok = kms.verify_and_release_dek(ev, b"\x04" * 32, now)
    assert d_ok.approved is True

    # Replay must fail even 1 second later
    d_replay = kms.verify_and_release_dek(ev, b"\x04" * 32, now + 1)
    assert d_replay.approved is False
    assert "nonce_replay_guard" in [c.check_name for c in d_replay.failed_checks]

    # Expired quote (>120s) must fail
    n2 = kms.issue_challenge_nonce(now)
    ev_old, _ = tb.build_evidence(n2, now, quote_age_offset_s=300, num_gpus=1)
    d_old = kms.verify_and_release_dek(ev_old, b"\x04" * 32, now)
    assert d_old.approved is False
    assert "cpu_quote_freshness" in [c.check_name for c in d_old.failed_checks]


def test_attestation_rejects_multi_gpu_without_ppcie_and_stale_svn() -> None:
    tb = build_synthetic_pki_and_enclave()
    kms = tb.make_kms()
    now = 1_796_294_400

    n1 = kms.issue_challenge_nonce(now)
    ev1, _ = tb.build_evidence(n1, now, gpu_arch="H100_SXM5", num_gpus=4, ppcie_mode="OFF")
    d1 = kms.verify_and_release_dek(ev1, b"\x05" * 32, now)
    assert d1.approved is False
    assert "gpu[0]_multi_gpu_ppcie_nvlink" in [c.check_name for c in d1.failed_checks]

    n2 = kms.issue_challenge_nonce(now)
    ev2, _ = tb.build_evidence(n2, now, cpu_tcb_svn=(3, 0, 0), gpu_fw_svn=(2, 9), num_gpus=1)
    d2 = kms.verify_and_release_dek(ev2, b"\x05" * 32, now)
    assert d2.approved is False
    failed = {c.check_name for c in d2.failed_checks}
    assert "cpu_tcb_svn" in failed
    assert "gpu[0]_fw_svn" in failed


def test_attestation_rejects_untrusted_root_certificate_chain() -> None:
    tb1 = build_synthetic_pki_and_enclave()
    tb2 = build_synthetic_pki_and_enclave()  # different root CAs
    kms_tb1 = tb1.make_kms()
    now = 1_796_294_400
    nonce = kms_tb1.issue_challenge_nonce(now)
    ev_from_tb2, _ = tb2.build_evidence(nonce, now, num_gpus=1)
    decision = kms_tb1.verify_and_release_dek(ev_from_tb2, b"\x06" * 32, now)
    assert decision.approved is False
    failed = {c.check_name for c in decision.failed_checks}
    assert "cpu_cert_chain" in failed
    assert "gpu[0]_cert_chain" in failed


def test_composite_report_data_is_deterministic_and_sensitive() -> None:
    h1 = compute_composite_report_data("aa" * 32, b"pk1", "bb" * 48)
    h2 = compute_composite_report_data("aa" * 32, b"pk1", "bb" * 48)
    h3 = compute_composite_report_data("aa" * 32, b"pk2", "bb" * 48)
    assert h1 == h2
    assert len(h1) == 96  # SHA-384 hex
    assert h1 != h3


# ----------------------------------------------------------------------
# 3. Quantitative CC Overhead Simulator Tests
# ----------------------------------------------------------------------


def test_decode_heavy_has_lower_cc_overhead_than_pcie_heavy_kv_offload() -> None:
    wl_decode = WorkloadScenario("decode", prompt_tokens=1_100, output_tokens=680, batch_size=8, extra_pcie_h2d_mb=0.0)
    wl_offload = WorkloadScenario(
        "offload",
        prompt_tokens=16_384,
        output_tokens=120,
        batch_size=8,
        extra_pcie_h2d_mb=168.0,
        kv_offload_fraction=0.90,
        transfers_per_prefill=24,
    )
    r_decode = simulate_cc_overhead("H100_SXM5_PPCIE", "gemma4_31b_fp8", wl_decode, tp_degree=1)
    r_offload = simulate_cc_overhead("H100_SXM5_PPCIE", "gemma4_31b_fp8", wl_offload, tp_degree=1)

    assert r_decode.e2e_overhead_pct < 6.0
    assert r_offload.ttft_overhead_pct > 20.0
    assert r_offload.e2e_overhead_pct > r_decode.e2e_overhead_pct * 2.5
    assert r_offload.pcie_bounce_share_of_overhead_pct > 65.0


def test_b200_nvlink_cc_beats_h100_ppcie_and_no_ppcie_at_tp4_and_tp8() -> None:
    wl = WorkloadScenario("aldermoor_32k", prompt_tokens=32_768, output_tokens=700, batch_size=4, extra_pcie_h2d_mb=4.0)
    sweep = sweep_multi_gpu_scaling("gpt_oss_120b_mxfp4", wl, tp_degrees=(1, 2, 4, 8))

    for tp_idx, tp in enumerate((1, 2, 4, 8)):
        no_pp = sweep["H100_SXM5_NO_PPCIE"][tp_idx]
        pp = sweep["H100_SXM5_PPCIE"][tp_idx]
        b200 = sweep["B200_SXM6_NVLINK_CC"][tp_idx]
        assert no_pp.tp_degree == tp
        if tp >= 4:
            # Without PPCIe, PCIe fallback causes severe collective penalty
            assert no_pp.e2e_overhead_pct > pp.e2e_overhead_pct > b200.e2e_overhead_pct
            assert b200.e2e_overhead_pct < 12.0


def test_overhead_simulator_rejects_invalid_inputs() -> None:
    wl = WorkloadScenario("ok", prompt_tokens=512, output_tokens=128, batch_size=1, extra_pcie_h2d_mb=0.0)
    with pytest.raises(ValueError):
        simulate_cc_overhead("UNKNOWN_GPU", "gemma4_31b_fp8", wl, tp_degree=1)
    with pytest.raises(ValueError):
        simulate_cc_overhead("H100_SXM5_PPCIE", "gemma4_31b_fp8", wl, tp_degree=3)
    bad_wl = WorkloadScenario("bad", prompt_tokens=512, output_tokens=128, batch_size=1, extra_pcie_h2d_mb=0.0, kv_offload_fraction=1.2)
    with pytest.raises(ValueError):
        simulate_cc_overhead("H100_SXM5_PPCIE", "gemma4_31b_fp8", bad_wl, tp_degree=1)


# ----------------------------------------------------------------------
# 4. ADR & Lab O End-to-End Integration Tests
# ----------------------------------------------------------------------


def test_aldermoor_adr_and_tee_limits_register() -> None:
    adr_ok = build_aldermoor_e514_adr(projected_e2e_overhead_pct=4.5, projected_tco_uplift_pct=15.4)
    adr_over = build_aldermoor_e514_adr(projected_e2e_overhead_pct=28.0, projected_tco_uplift_pct=41.0)
    assert adr_ok.status == "ACCEPTED"
    assert adr_over.status == "CONDITIONAL_REVIEW"
    assert len(TEE_LIMITS_REGISTER) >= 4
    matrix = build_organisation_posture_matrix()
    orgs = {row["organisation"] for row in matrix}
    assert "Aldermoor Health Data GmbH" in orgs
    assert "Saffron Ledger Services" in orgs
    assert "Nilgiri Labs" in orgs


def test_lab_o_cli_executes_and_writes_valid_summary_json() -> None:
    runner = CODE_ROOT / "labs" / "ch90" / "run_ch90.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Lab O complete" in proc.stdout
    summary_path = CODE_ROOT / "runs" / "ch90" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 90
    assert data["section_a"]["valid_enclave_unseal_match"] is True
    assert data["section_a"]["wrong_enclave_aad_blocked"] is True
    assert data["section_b"]["happy_paths_approved"] == 2
    assert data["section_b"]["attacks_blocked"] == 8
    assert data["section_d"]["aldermoor_adr"]["status"] == "ACCEPTED"
