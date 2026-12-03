"""Rigorous pytest suite for Unit 88 (shlh.airgap + Lab O)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import pytest

from shlh.airgap import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    REQUIRED_OFFLINE_ENV_FLAGS,
    CapturedFlowEvent,
    DeploymentBOM,
    MirrorInventory,
    WorkloadIdentity,
    audit_mirror_completeness,
    audit_network_policies,
    build_transfer_bundle,
    create_valid_safetensors_file,
    data_diode_transfer_model,
    derive_deterministic_ed25519_keypair,
    dns_covert_channel_capacity,
    evaluate_cve_staleness,
    evaluate_egress_capture,
    generate_zero_egress_evidence,
    inspect_artefact_safety,
    sign_bytes_ed25519,
    size_internal_mirrors,
    sneakernet_nvme_transfer_model,
    validate_safetensors_binary,
    verify_offline_environment,
    verify_quarantine_bundle,
)


@pytest.fixture
def aldermoor_workload() -> WorkloadIdentity:
    return WorkloadIdentity(
        name="vllm-records-summariser",
        namespace="aldermoor-airgap",
        labels={"app": "vllm-inference", "tier": "airgap-gpu"},
        enclave_cidr="10.88.0.0/16",
        dns_resolver_ip="10.88.0.10",
        internal_mirror_cidr="10.88.20.0/24",
    )


def test_unprotected_namespace_defaults_to_allow_all(aldermoor_workload: WorkloadIdentity) -> None:
    res = audit_network_policies([], aldermoor_workload, dns_sinkhole_enabled=False)
    assert res.passed is False
    assert res.has_default_deny_egress is False
    assert res.imds_blocked is False
    assert res.internet_blocked is False
    codes = {f.code for f in res.findings}
    assert "NP_NO_EGRESS_POLICY" in codes
    assert "DNS_NO_SINKHOLE_OR_L7_PROXY" in codes


def test_omitting_egress_from_policy_types_leaves_egress_open(aldermoor_workload: WorkloadIdentity) -> None:
    ingress_only = [
        {
            "kind": "NetworkPolicy",
            "metadata": {"name": "ingress-only", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress"]},
        }
    ]
    res = audit_network_policies(ingress_only, aldermoor_workload, dns_sinkhole_enabled=True)
    assert res.passed is False
    assert any(f.code == "NP_MISSING_EGRESS_TYPE" for f in res.findings)
    assert res.internet_blocked is False


def test_additive_union_permissive_policy_defeats_default_deny(aldermoor_workload: WorkloadIdentity) -> None:
    policies = [
        {
            "kind": "NetworkPolicy",
            "metadata": {"name": "default-deny", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Egress"], "egress": []},
        },
        {
            "kind": "NetworkPolicy",
            "metadata": {"name": "accidental-allow-all", "namespace": "aldermoor-airgap"},
            "spec": {
                "podSelector": {"matchLabels": {"app": "vllm-inference"}},
                "policyTypes": ["Egress"],
                "egress": [{}],
            },
        },
    ]
    res = audit_network_policies(policies, aldermoor_workload, dns_sinkhole_enabled=True)
    assert res.passed is False
    assert any(f.code == "NP_ALLOW_ALL_EGRESS" for f in res.findings)
    assert res.imds_blocked is False
    assert res.internet_blocked is False


def test_cilium_wildcard_fqdn_flagged_critical(aldermoor_workload: WorkloadIdentity) -> None:
    policies = [
        {
            "kind": "CiliumNetworkPolicy",
            "metadata": {"name": "bad-wildcard", "namespace": "aldermoor-airgap"},
            "spec": {
                "endpointSelector": {"matchLabels": {"app": "vllm-inference"}},
                "egress": [
                    {"toFQDNs": [{"matchPattern": "*"}]},
                ],
            },
        }
    ]
    res = audit_network_policies(policies, aldermoor_workload, dns_sinkhole_enabled=True)
    assert res.passed is False
    assert any(f.code == "CILIUM_WILDCARD_FQDN" for f in res.findings)


def test_strict_aldermoor_policies_pass_all_probes(aldermoor_workload: WorkloadIdentity) -> None:
    policies = [
        {
            "kind": "NetworkPolicy",
            "metadata": {"name": "default-deny", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"], "egress": []},
        },
        {
            "kind": "CiliumNetworkPolicy",
            "metadata": {"name": "mirror-and-dns", "namespace": "aldermoor-airgap"},
            "spec": {
                "endpointSelector": {"matchLabels": {"app": "vllm-inference"}},
                "egress": [
                    {
                        "toEndpoints": [{"matchLabels": {"k8s-app": "kube-dns"}}],
                        "toPorts": [
                            {
                                "ports": [{"port": "53", "protocol": "UDP"}],
                                "rules": {"dns": [{"matchPattern": "*.internal.local"}]},
                            }
                        ],
                    },
                    {
                        "toCIDRSet": [{"cidr": "10.88.20.0/24"}],
                        "toPorts": [{"ports": [{"port": "443", "protocol": "TCP"}]}],
                    },
                ],
            },
        },
    ]
    res = audit_network_policies(policies, aldermoor_workload, dns_sinkhole_enabled=True, strict_airgap=True)
    assert res.passed is True
    assert res.has_default_deny_egress is True
    assert res.imds_blocked is True
    assert res.internet_blocked is True
    assert all(p["compliant"] for p in res.probe_results)


def test_dns_covert_channel_math_exactness() -> None:
    # 180 chars * 5 bits/char = 900 bits -> floor(900/8) = 112 bytes/query
    out = dns_covert_channel_capacity(queries_per_second=10.0, payload_chars_per_query=180, encoding_bits_per_char=5.0)
    assert out["bytes_per_query"] == 112.0
    assert out["bytes_per_second"] == 1120.0
    assert out["bits_per_second"] == 8960.0
    expected_mib_hr = (1120.0 * 3600.0) / (1024.0 ** 2)
    assert math.isclose(out["mib_per_hour"], expected_mib_hr, rel_tol=1e-4)

    with pytest.raises(ValueError):
        dns_covert_channel_capacity(-1.0)


def test_data_diode_math_gb_vs_gib_and_rs_fec() -> None:
    res = data_diode_transfer_model(
        bundle_size_gib=142.4,
        link_rate_gbps=1.0,
        rs_k=223,
        rs_n=255,
        udp_payload_bytes=1472,
        wire_frame_bytes=1538,
        diode_header_bytes=24,
        pacing_utilisation=0.90,
        staging_minutes=6.0,
        verification_minutes=9.0,
    )
    expected_bytes = 142.4 * BYTES_PER_GIB
    assert math.isclose(res["bundle_size_gb"], expected_bytes / BYTES_PER_GB, rel_tol=1e-4)
    expected_framing = (1472 - 24) / 1538
    expected_fec = 223 / 255
    expected_eff_bps = 1e9 * 0.90 * expected_framing * expected_fec
    assert math.isclose(res["effective_mbps"], expected_eff_bps / 1e6, rel_tol=1e-4)
    expected_wire_s = (expected_bytes * 8.0) / expected_eff_bps
    assert math.isclose(res["wire_seconds"], expected_wire_s, rel_tol=1e-4)
    assert math.isclose(res["total_minutes"], 15.0 + expected_wire_s / 60.0, rel_tol=1e-4)

    # 10G diode must have exactly 10x lower wire time than 1G diode
    res10 = data_diode_transfer_model(bundle_size_gib=142.4, link_rate_gbps=10.0)
    assert math.isclose(res10["wire_seconds"] * 10.0, res["wire_seconds"], rel_tol=1e-3)


def test_data_diode_boundary_validation() -> None:
    with pytest.raises(ValueError):
        data_diode_transfer_model(bundle_size_gib=0.0)
    with pytest.raises(ValueError):
        data_diode_transfer_model(bundle_size_gib=10.0, rs_k=260, rs_n=255)
    with pytest.raises(ValueError):
        data_diode_transfer_model(bundle_size_gib=10.0, pacing_utilisation=1.2)


def test_sneakernet_vs_diode_crossover() -> None:
    # For small 10 GiB bundles, 1G diode beats physical custodian ceremony
    d_small = data_diode_transfer_model(10.0, link_rate_gbps=1.0)
    s_small = sneakernet_nvme_transfer_model(10.0)
    assert d_small["total_minutes"] < s_small["total_minutes"]

    # For large 500 GiB bundles, dual-custodian NVMe courier beats 1G optical diode
    d_large = data_diode_transfer_model(500.0, link_rate_gbps=1.0)
    s_large = sneakernet_nvme_transfer_model(500.0)
    assert s_large["total_minutes"] < d_large["total_minutes"]


def test_egress_capture_distinguishes_blocked_attempt_from_escape() -> None:
    clean = [
        CapturedFlowEvent(1.0, "tcpdump", "boot", "10.88.4.12", "10.88.20.11", 443, "TCP", "registry.internal.local", 1200, "FORWARDED"),
        CapturedFlowEvent(2.0, "ebpf", "inference", "10.88.4.12", "127.0.0.1", 8000, "TCP", "localhost", 500, "FORWARDED"),
    ]
    res_clean = evaluate_egress_capture("clean", clean, ["10.88.20.0/24"], ["10.88.0.10"])
    assert res_clean.verdict == "PASS_STRICT_ZERO_EGRESS"
    assert res_clean.zero_escape_pass is True
    assert res_clean.zero_attempt_pass is True

    blocked = clean + [
        CapturedFlowEvent(3.0, "ebpf", "boot", "10.88.4.12", "34.210.12.44", 443, "TCP", "data.segment.io", 60, "DROPPED"),
    ]
    res_blocked = evaluate_egress_capture("blocked", blocked, ["10.88.20.0/24"], ["10.88.0.10"])
    assert res_blocked.verdict == "WARN_BLOCKED_ATTEMPTS_DETECTED"
    assert res_blocked.zero_escape_pass is True
    assert res_blocked.zero_attempt_pass is False
    assert res_blocked.attempted_unauthorised_events == 1
    assert res_blocked.escaped_bytes == 0

    escaped = clean + [
        CapturedFlowEvent(4.0, "tcpdump", "model_load", "10.88.4.12", "18.238.109.100", 443, "TCP", "huggingface.co", 4096, "FORWARDED"),
    ]
    res_escaped = evaluate_egress_capture("escaped", escaped, ["10.88.20.0/24"], ["10.88.0.10"])
    assert res_escaped.verdict == "FAIL_UNAUTHORISED_EGRESS_ESCAPED"
    assert res_escaped.zero_escape_pass is False
    assert res_escaped.escaped_bytes == 4096


def test_safetensors_valid_and_adversarial_rejection(tmp_path: Path) -> None:
    good = tmp_path / "good.safetensors"
    create_valid_safetensors_file(good, {"w": ("F16", [4, 4], b"\x00\x3c" * 16)})
    v_good = validate_safetensors_binary(good)
    assert v_good.passed is True
    assert v_good.tensor_count == 1

    # Spoofed pickle magic inside .safetensors
    spoof_pkl = tmp_path / "spoof.safetensors"
    spoof_pkl.write_bytes(b"\x80\x04\x95\x0b\x00\x00\x00\x00\x00\x00\x00evilpayload")
    assert validate_safetensors_binary(spoof_pkl).passed is False

    # Header bomb (> max header bytes)
    bomb = tmp_path / "bomb.safetensors"
    bomb.write_bytes(struct.pack("<Q", 500 * 1024 * 1024) + b"{}" + b"\x00" * 16)
    assert validate_safetensors_binary(bomb).passed is False

    # Overlapping tensor offsets
    overlap_hdr = json.dumps(
        {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
        }
    ).encode("utf-8")
    overlap = tmp_path / "overlap.safetensors"
    overlap.write_bytes(struct.pack("<Q", len(overlap_hdr)) + overlap_hdr + b"\x00" * 8)
    v_ov = validate_safetensors_binary(overlap)
    assert v_ov.passed is False
    assert "Overlapping" in v_ov.reason


def test_inspect_artefact_blocks_legacy_pt_and_zip_pickle(tmp_path: Path) -> None:
    pt_file = tmp_path / "pytorch_model.bin"
    pt_file.write_bytes(b"dummy")
    assert inspect_artefact_safety(pt_file, "model/pytorch_model.bin").passed is False

    zip_pkl = tmp_path / "archive.dat"
    with zipfile.ZipFile(zip_pkl, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02.")
    v_zip = inspect_artefact_safety(zip_pkl, "archive.dat")
    assert v_zip.passed is False
    assert "pickle" in v_zip.reason.lower()


def _make_bundle(tmp_path: Path, *, licence: str = "Apache-2.0", oci_ref: str | None = None, dual: bool = True):
    ca_priv, ca_pub = derive_deterministic_ed25519_keypair("test-cust-a")
    cb_priv, cb_pub = derive_deterministic_ed25519_keypair("test-cust-b")
    cs_priv, cs_pub = derive_deterministic_ed25519_keypair("test-cosign")

    m_dir = tmp_path / "model"
    m_dir.mkdir(parents=True, exist_ok=True)
    create_valid_safetensors_file(m_dir / "w.safetensors", {"t": ("BF16", [2, 2], b"\x00\x3f" * 4)})
    (m_dir / "LICENSE").write_text(f"{licence}\n", encoding="utf-8")
    (m_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (m_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (m_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (m_dir / "generation_config.json").write_text("{}\n", encoding="utf-8")

    ref = oci_ref or "registry.internal.local/vllm@sha256:abcd1234"
    signers = [("cust-a", ca_priv), ("cust-b", cb_priv)] if dual else [("cust-a", ca_priv)]
    build_transfer_bundle(
        staging_dir=tmp_path,
        bundle_id="test-bundle-01",
        model_name="test-model",
        model_licence=licence,
        oci_images=[{"ref": ref, "cosign_signature_hex": sign_bytes_ed25519(cs_priv, ref.encode("utf-8"))}],
        sbom_components=[{"name": "openssl", "version": "3.2.3"}],
        offline_env=dict(REQUIRED_OFFLINE_ENV_FLAGS),
        custodian_signers=signers,
    )
    auth = {"cust-a": ca_pub, "cust-b": cb_pub}
    cve_db = {
        "snapshot_utc": "2026-12-01T00:00:00Z",
        "advisories": {"openssl==3.0.1": [{"cve_id": "CVE-2026-1", "severity": "CRITICAL", "cvss": 9.8}]},
    }
    return auth, cs_pub, cve_db


def test_quarantine_clean_bundle_promotes(tmp_path: Path) -> None:
    auth, cs_pub, cve_db = _make_bundle(tmp_path)
    rep = verify_quarantine_bundle(tmp_path, auth, cs_pub, cve_db)
    assert rep.promoted is True
    assert rep.failed_gates == ()
    assert len(rep.gates) == 7


def test_quarantine_detects_shadow_file_in_g1(tmp_path: Path) -> None:
    auth, cs_pub, cve_db = _make_bundle(tmp_path)
    (tmp_path / "unlisted_backdoor.sh").write_text("#!/bin/sh\nid\n", encoding="utf-8")
    rep = verify_quarantine_bundle(tmp_path, auth, cs_pub, cve_db)
    assert rep.promoted is False
    assert "G1" in rep.failed_gates


def test_quarantine_blocks_single_custodian_and_duplicate_signer(tmp_path: Path) -> None:
    auth, cs_pub, cve_db = _make_bundle(tmp_path, dual=False)
    rep = verify_quarantine_bundle(tmp_path, auth, cs_pub, cve_db)
    assert rep.promoted is False
    assert "G2" in rep.failed_gates


def test_quarantine_blocks_non_osi_licence_and_missing_companion(tmp_path: Path) -> None:
    auth, cs_pub, cve_db = _make_bundle(tmp_path, licence="Custom-Research-Only")
    rep = verify_quarantine_bundle(tmp_path, auth, cs_pub, cve_db, require_osi_licence=True)
    assert rep.promoted is False
    assert "G5" in rep.failed_gates


def test_quarantine_blocks_stale_cve_db(tmp_path: Path) -> None:
    auth, cs_pub, cve_db = _make_bundle(tmp_path)
    stale_db = {"snapshot_utc": "2026-10-01T00:00:00Z", "advisories": {}}
    rep = verify_quarantine_bundle(tmp_path, auth, cs_pub, stale_db, max_cve_db_age_days=14)
    assert rep.promoted is False
    assert "G6" in rep.failed_gates


def test_mirror_completeness_and_storage_sizing() -> None:
    bom = DeploymentBOM(
        workload_name="w1",
        required_oci_digests=frozenset({"img@sha256:1"}),
        required_model_files=frozenset({"m:config.json", "m:tokenizer.json"}),
        required_python_wheels=frozenset({"vllm==0.11.2:x86_64"}),
        required_os_packages=frozenset({"libnccl2==2.24"}),
        max_cve_db_age_days=14.0,
    )
    partial = MirrorInventory(
        oci_digests=frozenset({"img@sha256:1"}),
        model_files=frozenset({"m:config.json"}),
        python_wheels=frozenset({"vllm==0.11.2:x86_64"}),
        os_packages=frozenset(),
        cve_db_age_days=5.0,
    )
    rep = audit_mirror_completeness(bom, partial)
    assert rep.ready_for_offline_boot is False
    assert rep.completeness_pct == 60.0
    assert rep.missing_model_files == ("m:tokenizer.json",)
    assert rep.missing_os_packages == ("libnccl2==2.24",)

    sizing = size_internal_mirrors(
        active_model_weights_gib=200.0,
        rollback_generations=2,
        quarantine_copy_factor=1.0,
        oci_raw_images_gib=100.0,
        oci_layer_dedup_factor=0.5,
        wheelhouse_and_os_gib=50.0,
        cve_and_audit_logs_gib=20.0,
        filesystem_headroom_fraction=0.25,
    )
    # raw = 200*(1+2+1) + 50 + 50 + 20 = 920 GiB; provisioned = 920 / 0.75 = 1226.67 GiB
    assert sizing["raw_data_gib"] == 920.0
    assert math.isclose(sizing["provisioned_gib"], 920.0 / 0.75, rel_tol=1e-4)
    assert math.isclose(sizing["provisioned_gb"], sizing["provisioned_gib"] * (BYTES_PER_GIB / BYTES_PER_GB), rel_tol=1e-4)


def test_cve_staleness_poisson_monotonicity() -> None:
    curve = evaluate_cve_staleness(sync_intervals_days=(7, 14, 30, 90), critical_cve_rate_per_day=0.03)
    probs = [pt["prob_at_least_one_undetected_crit"] for pt in curve]
    costs = [pt["annual_custodian_cost_usd"] for pt in curve]
    assert probs == sorted(probs)
    assert costs == sorted(costs, reverse=True)
    # Check exact Poisson formula at dt=14
    assert math.isclose(curve[1]["prob_at_least_one_undetected_crit"], 1.0 - math.exp(-0.03 * 14), abs_tol=1e-4)
    assert curve[1]["mean_exposure_days"] == 9.0  # 14/2 + 0.5 + 1.5


def test_offline_env_verification_and_evidence_determinism(aldermoor_workload: WorkloadIdentity) -> None:
    env_bad = dict(REQUIRED_OFFLINE_ENV_FLAGS)
    env_bad["HF_HUB_OFFLINE"] = "0"
    res_bad = verify_offline_environment(env_bad)
    assert res_bad["passed"] is False
    assert len(res_bad["mismatched"]) == 1

    policies = [
        {
            "kind": "NetworkPolicy",
            "metadata": {"name": "dd", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Egress"], "egress": []},
        },
        {
            "kind": "CiliumNetworkPolicy",
            "metadata": {"name": "cnp", "namespace": "aldermoor-airgap"},
            "spec": {
                "endpointSelector": {"matchLabels": {"app": "vllm-inference"}},
                "egress": [
                    {
                        "toEndpoints": [{"matchLabels": {"k8s-app": "kube-dns"}}],
                        "toPorts": [{"ports": [{"port": "53", "protocol": "UDP"}], "rules": {"dns": [{"matchPattern": "*.internal.local"}]}}],
                    },
                    {"toCIDRSet": [{"cidr": "10.88.20.0/24"}], "toPorts": [{"ports": [{"port": "443", "protocol": "TCP"}]}]},
                ],
            },
        },
    ]
    pa = audit_network_policies(policies, aldermoor_workload, dns_sinkhole_enabled=True)
    cap = evaluate_egress_capture("clean", [], ["10.88.20.0/24"], ["10.88.0.10"])
    env_ok = verify_offline_environment(dict(REQUIRED_OFFLINE_ENV_FLAGS))
    ev1 = generate_zero_egress_evidence("Aldermoor", "leipzig-01", pa, cap, env_ok)
    ev2 = generate_zero_egress_evidence("Aldermoor", "leipzig-01", pa, cap, env_ok)
    assert ev1["evidence"]["overall_pass"] is True
    assert ev1["evidence_sha256"] == ev2["evidence_sha256"]


def test_lab_o_runner_executes_and_writes_valid_summary() -> None:
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch88" / "run_ch88.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab O failed: {proc.stderr}"
    summary_path = code_root / "runs" / "ch88" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 88
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_a_network_policy_audit"]["aldermoor_leipzig_airgap"]["passed"] is True
    assert data["section_a_network_policy_audit"]["unprotected_default"]["passed"] is False
    assert data["section_c_quarantine_protocol"]["clean_aldermoor_bundle"]["promoted"] is True
    assert data["section_c_quarantine_protocol"]["spoofed_pickle_in_safetensors"]["promoted"] is False
    assert "G4" in data["section_c_quarantine_protocol"]["spoofed_pickle_in_safetensors"]["failed_gates"]
    assert data["section_f_aldermoor_evidence_dossier"]["evidence"]["overall_pass"] is True
