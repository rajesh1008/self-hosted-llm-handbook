"""Unit 93 pytest suite: hardening linter, secrets lifecycle, audit chain/Merkle/escrow, drift detector, and Lab O."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.secconfig import (
    AuditChain,
    AuditEvent,
    ChainedAuditRecord,
    GpuNodeSpec,
    PodSecuritySpec,
    SecretRecord,
    VolumeMountSpec,
    aldermoor_airgap_pod,
    build_merkle_proof,
    bundle_digest,
    commit_prompt_hmac,
    compute_audit_storage_footprint,
    compute_drift_mttd,
    compute_exposure_window,
    compute_merkle_root,
    compute_tmpfs_budget,
    detect_cluster_drift,
    evaluate_rotation_compliance,
    lint_gpu_node,
    lint_inference_pod,
    manifest_digest,
    model_kms_envelope,
    open_dual_key_escrow,
    saffron_hardened_pod,
    saffron_unhardened_pod,
    scan_artifact_for_secrets,
    seal_dual_key_escrow,
    shannon_entropy,
    verify_audit_chain,
    verify_merkle_proof,
)


# ---------------------------------------------------------------------------
# 1. Hardening linter & tmpfs budget tests
# ---------------------------------------------------------------------------


def test_hardened_pods_pass_all_frameworks() -> None:
    rep_saffron = lint_inference_pod(saffron_hardened_pod())
    rep_aldermoor = lint_inference_pod(aldermoor_airgap_pod())

    assert rep_saffron.compliance_pct == pytest.approx(100.0)
    assert rep_saffron.risk_score == 100
    assert rep_saffron.pss_restricted_pass is True
    assert rep_saffron.cis_pass is True
    assert rep_saffron.nsa_cisa_pass is True
    assert rep_saffron.failed_count == 0

    assert rep_aldermoor.compliance_pct == pytest.approx(100.0)
    assert rep_aldermoor.pss_restricted_pass is True
    assert rep_aldermoor.failed_count == 0


def test_unhardened_baseline_fails_critical_controls() -> None:
    rep = lint_inference_pod(saffron_unhardened_pod())
    assert rep.pss_restricted_pass is False
    assert rep.nsa_cisa_pass is False
    assert rep.critical_failures >= 6
    assert rep.risk_score == 0
    assert rep.compliance_pct < 20.0


def test_nvidia_cdi_overbroad_capabilities_caught() -> None:
    hardened = saffron_hardened_pod()
    bad_gpu = PodSecuritySpec(
        **{
            **hardened.__dict__,
            "nvidia_driver_capabilities": ("compute", "utility", "graphics"),
        }
    )
    rep = lint_inference_pod(bad_gpu)
    failed_ids = {f.rule_id for f in rep.findings if not f.passed}
    assert "POD-011" in failed_ids
    assert rep.nsa_cisa_pass is False


def test_unbounded_tmpfs_volume_flagged() -> None:
    hardened = saffron_hardened_pod()
    bad_vols = (
        VolumeMountSpec(name="dshm", mount_path="/dev/shm", volume_type="tmpfs", read_only=False, size_limit_mib=None),
    )
    bad_pod = PodSecuritySpec(**{**hardened.__dict__, "volumes": bad_vols})
    rep = lint_inference_pod(bad_pod)
    failed_ids = {f.rule_id for f in rep.findings if not f.passed}
    assert "POD-009" in failed_ids


def test_gpu_node_linter_imds_and_core_dumps() -> None:
    clean_node = GpuNodeSpec(node_name="h100-clean", imds_hop_limit=1)
    assert lint_gpu_node(clean_node).compliance_pct == pytest.approx(100.0)

    bad_node = GpuNodeSpec(
        node_name="h100-leaky",
        imds_hop_limit=2,
        kernel_core_pattern_disabled=False,
        etcd_encryption_kms_v2=False,
    )
    rep = lint_gpu_node(bad_node)
    failed = {f.rule_id for f in rep.findings if not f.passed}
    assert {"NODE-004", "NODE-006", "NODE-007"} == failed
    assert rep.critical_failures == 2


def test_tmpfs_budget_binary_gib_vs_decimal_gb() -> None:
    b = compute_tmpfs_budget(gpu_count=4, host_ram_gib=1024.0, shm_per_gpu_mib=1024, jit_cache_mib=2048, tmp_scratch_mib=512)
    assert b.shm_mib == 4096
    assert b.total_mib == 6656
    assert b.total_gib == pytest.approx(6.5, rel=1e-9)
    # 6656 * 1024^2 = 6,979,321,856 bytes = 6.979321856 decimal GB
    assert b.total_gb == pytest.approx(6.979321856, rel=1e-9)
    assert b.total_gb > b.total_gib
    with pytest.raises(ValueError):
        compute_tmpfs_budget(gpu_count=0, host_ram_gib=256.0)


# ---------------------------------------------------------------------------
# 2. Secrets lifecycle, exposure scanner & KMS envelope tests
# ---------------------------------------------------------------------------


def test_exposure_window_exact_expectation() -> None:
    # Case 1: T_resp (13h) < T_rot (2160h) => E[min(U, 13)] = 13 - 169 / 4320
    w_static = compute_exposure_window("static_90d", rotation_interval_hours=2160.0, detect_hours=12.0, revoke_hours=1.0)
    assert w_static.expected_residual_hours == pytest.approx(1080.0)
    assert w_static.expected_detected_hours == pytest.approx(13.0 - (169.0 / 4320.0), rel=1e-9)

    # Case 2: T_resp (13h) >= T_rot (1h) => expires naturally before detection => E[W] = 0.5h
    w_svid = compute_exposure_window("spiffe_1h", rotation_interval_hours=1.0, detect_hours=12.0, revoke_hours=1.0)
    assert w_svid.expected_detected_hours == pytest.approx(0.5)
    assert w_static.max_undetected_hours / w_svid.max_undetected_hours == pytest.approx(2160.0)


def test_kms_envelope_nonce_safety_and_cost() -> None:
    m = model_kms_envelope(events_per_day=70_137, dek_rotation_hours=24.0, active_writers=8)
    assert m.kms_calls_per_day == pytest.approx(16.0)
    assert m.kms_calls_per_month == pytest.approx(480.0)
    assert m.monthly_kms_cost_usd == pytest.approx(0.00144, rel=1e-9)
    assert m.nonce_safe is True

    # Extreme single-writer workload exceeding 1% of 2^32 (~42.95M) per DEK
    unsafe = model_kms_envelope(events_per_day=50_000_000, dek_rotation_hours=24.0, active_writers=1)
    assert unsafe.nonce_safe is False


def test_shannon_entropy_and_secret_leak_scanner() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaaaaa") == pytest.approx(0.0)
    assert shannon_entropy("01") == pytest.approx(1.0)
    assert shannon_entropy("aB9$xK2!mN8@pQ5#vR1^zT4&") > 4.0

    dockerfile = "ARG HF_TOKEN=hf_SyntheticLabExampleToken9876543210ABC\nENV SAFE_VAR=hello\n"
    leaks = scan_artifact_for_secrets("Dockerfile", "BUILD_LAYER", dockerfile)
    rule_ids = {f.rule_id for f in leaks}
    assert "HF_TOKEN" in rule_ids
    assert "DOCKER_ARG_ENV_SECRET" in rule_ids
    # Ensure full secret is never echoed back in redacted_preview
    assert all("9876543210" not in f.redacted_preview for f in leaks)


def test_rotation_overlap_and_env_violations() -> None:
    records = [
        SecretRecord("ok-svid", "meera", "spiffe-svid", 0.5, 1.0, 10.0, 2.0, 5.0, mounted_as_env=False),
        SecretRecord("bad-overlap", "rohan", "eso-kms", 10.0, 100.0, 4.0, 3.0, 5.0, mounted_as_env=False),
        SecretRecord("bad-env", "rohan", "static-k8s-secret", 2500.0, 2160.0, 60.0, 5.0, 5.0, mounted_as_env=True),
    ]
    res = evaluate_rotation_compliance(records)
    assert res.total_secrets == 3
    assert res.compliant_count == 1
    assert res.non_compliant_count == 2
    by_id = {e.secret_id: e for e in res.evaluations}
    assert by_id["ok-svid"].compliant is True
    assert by_id["bad-overlap"].overlap_safe is False
    assert by_id["bad-env"].stale is True
    assert by_id["bad-env"].env_exposure_violation is True


# ---------------------------------------------------------------------------
# 3. Audit chain, Merkle tree, and Dual-key legal-hold escrow tests
# ---------------------------------------------------------------------------


def _sample_chain(n: int = 16) -> AuditChain:
    chain = AuditChain("test-stream-93")
    key = b"tenant-hmac-key-test"
    for i in range(n):
        chain.append(
            AuditEvent(
                seq=i,
                timestamp_utc=f"2026-12-03T00:00:{i:02d}Z",
                principal_id="spiffe://test/sa/worker",
                tenant_id="tenant-a",
                model_digest="sha256:" + "a" * 64,
                profile_fingerprint="efd01329ce67d24d",
                policy_decision="ALLOW",
                prompt_tokens=100 + i,
                completion_tokens=50,
                reasoning_tokens=0,
                latency_ms=120.5,
                prompt_commitment_hmac=commit_prompt_hmac(f"prompt-{i}", key),
            )
        )
    return chain


def test_audit_chain_clean_verification_and_seq_enforcement() -> None:
    chain = _sample_chain(10)
    res = verify_audit_chain("test-stream-93", chain.records)
    assert res.valid is True
    assert res.checked_count == 10
    assert res.first_bad_seq is None

    # Wrong sequence rejected on append
    with pytest.raises(ValueError):
        chain.append(
            AuditEvent(
                seq=99,
                timestamp_utc="2026-12-03T00:01:00Z",
                principal_id="p",
                tenant_id="t",
                model_digest="d",
                profile_fingerprint="f",
                policy_decision="ALLOW",
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
                latency_ms=1.0,
                prompt_commitment_hmac="0" * 64,
            )
        )


def test_audit_chain_detects_payload_tampering_and_deletion() -> None:
    chain = _sample_chain(12)
    recs = list(chain.records)
    # Tamper payload at index 5 without changing hash
    ev5 = recs[5].event
    forged = AuditEvent(**{**ev5.__dict__, "policy_decision": "DENY"})
    recs[5] = ChainedAuditRecord(event=forged, prev_hash=recs[5].prev_hash, record_hash=recs[5].record_hash)
    res = verify_audit_chain("test-stream-93", recs)
    assert res.valid is False
    assert res.first_bad_seq == 5
    assert "TAMPERED_PAYLOAD" in res.reason

    # Deletion of middle record breaks sequence/prev_hash
    deleted = list(chain.records[:4]) + list(chain.records[5:])
    res_del = verify_audit_chain("test-stream-93", deleted)
    assert res_del.valid is False
    assert res_del.first_bad_seq == 4


def test_merkle_tree_proofs_for_power_of_two_and_odd_sizes() -> None:
    for size in (1, 2, 3, 7, 16, 33):
        chain = _sample_chain(size)
        hashes = [r.record_hash for r in chain.records]
        root = compute_merkle_root(hashes)
        expected_steps = 0 if size == 1 else math.ceil(math.log2(size))
        for idx in (0, size // 2, size - 1):
            proof = build_merkle_proof(hashes, idx)
            assert len(proof.steps) == expected_steps
            assert verify_merkle_proof(proof, root) is True
            # Tampered root fails verification
            bad_root = ("0" if root[0] != "0" else "1") + root[1:]
            assert verify_merkle_proof(proof, bad_root) is False


def test_dual_key_escrow_enforces_split_custody_and_integrity() -> None:
    dpo = b"dpo-key-material-32-bytes-000001"
    ciso = b"ciso-key-material-32-bytes-00002"
    plaintext = "Confidential Leipzig patient discharge summary (synthetic)."

    env = seal_dual_key_escrow(
        escrow_id="esc-1",
        tenant_id="aldermoor-leipzig",
        audit_seq=42,
        plaintext=plaintext,
        dpo_kek=dpo,
        ciso_kek=ciso,
        deterministic_seed=b"test-seed-esc-1",
    )

    # Single custodian must fail
    with pytest.raises(PermissionError):
        open_dual_key_escrow(env, dpo_kek=dpo, ciso_kek=None)
    with pytest.raises(PermissionError):
        open_dual_key_escrow(env, dpo_kek=None, ciso_kek=ciso)

    # Wrong custodian key must fail authentication
    with pytest.raises(ValueError):
        open_dual_key_escrow(env, dpo_kek=b"wrong-key-material-32-bytes-0000", ciso_kek=ciso)

    # Both correct keys decrypt cleanly
    assert open_dual_key_escrow(env, dpo_kek=dpo, ciso_kek=ciso) == plaintext


def test_audit_storage_footprint_units() -> None:
    fp = compute_audit_storage_footprint(monthly_calls=2_104_120, bytes_per_record=512, checkpoint_batch_size=65_536)
    assert fp.monthly_bytes == 2_104_120 * 512
    assert fp.monthly_mib == pytest.approx(fp.monthly_bytes / (1024**2))
    assert fp.monthly_mb == pytest.approx(fp.monthly_bytes / (1000**2))
    assert fp.yearly_gb > fp.yearly_gib
    assert fp.merkle_tree_height == 16
    assert fp.merkle_proof_bytes == 512


# ---------------------------------------------------------------------------
# 4. GitOps drift detection & MTTD tests
# ---------------------------------------------------------------------------


def test_drift_detector_ignores_volatile_metadata_and_status() -> None:
    desired = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "vllm", "namespace": "inf"},
            "spec": {"replicas": 2},
        }
    ]
    live = copy.deepcopy(desired)
    live[0]["metadata"]["resourceVersion"] = "123456"
    live[0]["metadata"]["uid"] = "abc-123"
    live[0]["status"] = {"availableReplicas": 2}

    assert manifest_digest(desired[0]) == manifest_digest(live[0])
    assert bundle_digest(desired) == bundle_digest(live)
    rep = detect_cluster_drift(desired, live)
    assert rep.drifted_count == 0
    assert rep.compliance_score == 100
    assert rep.drift_free_pct == pytest.approx(100.0)


def test_drift_detector_classifies_security_regression_and_unmanaged() -> None:
    desired = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "vllm", "namespace": "inf"},
            "spec": {
                "containers": [
                    {
                        "name": "vllm",
                        "image": "reg/vllm@sha256:" + "1" * 64,
                        "securityContext": {"privileged": False},
                    }
                ]
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "deny-all", "namespace": "inf"},
            "spec": {"policyTypes": ["Egress"]},
        },
    ]
    live = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "vllm", "namespace": "inf"},
            "spec": {
                "containers": [
                    {
                        "name": "vllm",
                        "image": "reg/vllm:latest",
                        "securityContext": {"privileged": True},
                    }
                ]
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "rogue-shell", "namespace": "inf"},
            "spec": {"containers": [{"name": "sh", "image": "alpine"}]},
        },
    ]
    rep = detect_cluster_drift(desired, live)
    assert rep.drifted_count == 3
    by_res = {i.resource_id: i for i in rep.items}
    assert by_res["Deployment/inf/vllm"].drift_type == "SECURITY_REGRESSION"
    assert by_res["Deployment/inf/vllm"].severity == "CRITICAL"
    assert by_res["NetworkPolicy/inf/deny-all"].drift_type == "DELETED_REQUIRED"
    assert by_res["NetworkPolicy/inf/deny-all"].severity == "CRITICAL"
    assert by_res["Pod/inf/rogue-shell"].drift_type == "ADDED_UNMANAGED"
    assert rep.critical_drifts == 2


def test_drift_mttd_modes_and_validation() -> None:
    poll = compute_drift_mttd("gitops-poll", poll_interval_seconds=600.0, requests_per_second=10.0)
    assert poll.expected_mttd_seconds == pytest.approx(300.0)
    assert poll.expected_exposed_requests == pytest.approx(3000.0)

    watch = compute_drift_mttd("watch-reconcile", poll_interval_seconds=0.0, requests_per_second=10.0, watch_dispatch_seconds=2.5)
    assert watch.expected_mttd_seconds == pytest.approx(2.5)
    assert watch.expected_exposed_requests == pytest.approx(25.0)

    adm = compute_drift_mttd("admission-block", poll_interval_seconds=0.0, requests_per_second=10.0)
    assert adm.expected_mttd_seconds == 0.0
    assert adm.expected_exposed_requests == 0.0

    with pytest.raises(ValueError):
        compute_drift_mttd("unknown-mode", poll_interval_seconds=60.0, requests_per_second=1.0)


# ---------------------------------------------------------------------------
# 5. Lab O end-to-end CLI & summary.json schema test
# ---------------------------------------------------------------------------


def test_lab_ch93_runner_end_to_end() -> None:
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch93" / "run_ch93.py"
    summary_path = code_root / "runs" / "ch93" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        env={"PYTHONPATH": str(code_root), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 93
    assert data["tier"] == "T0"
    assert data["section_a_hardening"]["pods"]["saffron_hardened"]["pss_restricted_pass"] is True
    assert data["section_b_secrets"]["secret_leaks_detected"]["total_leaks"] >= 4
    assert data["section_c_audit_escrow"]["clean_chain_valid"] is True
    assert data["section_c_audit_escrow"]["tamper_detected"] is True
    assert data["section_c_audit_escrow"]["tamper_first_bad_seq"] == 17
    assert data["section_c_audit_escrow"]["dual_key_escrow"]["single_key_blocked"] is True
    assert data["section_c_audit_escrow"]["dual_key_escrow"]["commitment_verified"] is True
    assert data["section_d_drift"]["clean_cluster"]["drifted_count"] == 0
    assert data["section_d_drift"]["drifted_incident"]["critical_drifts"] == 2
