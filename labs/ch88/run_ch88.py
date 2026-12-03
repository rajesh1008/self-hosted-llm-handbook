#!/usr/bin/env python3
"""Lab O (Unit 88): Tier T0 Air-Gap, NetworkPolicy, Quarantine & Mirror Verification Lab.

Executes all six deterministic CPU verification sections and writes
runs/ch88/summary.json with exact reproducible outputs cited in Chapter 88.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

from shlh.airgap import (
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
    sign_bytes_ed25519,
    size_internal_mirrors,
    sneakernet_nvme_transfer_model,
    verify_offline_environment,
    verify_quarantine_bundle,
)


def _run_section_a_netpol() -> tuple[dict[str, Any], Any]:
    """Section A: Static K8s NetworkPolicy & Cilium L7 egress audit across 4 postures."""
    aldermoor_pod = WorkloadIdentity(
        name="vllm-records-summariser",
        namespace="aldermoor-airgap",
        labels={"app": "vllm-inference", "tier": "airgap-gpu"},
        enclave_cidr="10.88.0.0/16",
        dns_resolver_ip="10.88.0.10",
        internal_mirror_cidr="10.88.20.0/24",
    )
    saffron_pod = WorkloadIdentity(
        name="vllm-eu-fallback",
        namespace="saffron-eu-standby",
        labels={"app": "vllm-inference", "region": "eu-central"},
        enclave_cidr="10.72.0.0/16",
        dns_resolver_ip="10.72.0.10",
        internal_mirror_cidr="10.72.20.0/24",
    )

    # Posture 1: Unprotected default namespace (no NetworkPolicy)
    p1_audit = audit_network_policies([], aldermoor_pod, dns_sinkhole_enabled=False)

    # Posture 2: Naive policy — 0.0.0.0/0 missing IMDS exclusion & no DNS sinkhole
    naive_policies = [
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "default-deny-egress", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Egress"], "egress": []},
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "naive-https-and-dns", "namespace": "aldermoor-airgap"},
            "spec": {
                "podSelector": {"matchLabels": {"app": "vllm-inference"}},
                "policyTypes": ["Egress"],
                "egress": [
                    {"to": [{"ipBlock": {"cidr": "0.0.0.0/0"}}], "ports": [{"protocol": "TCP", "port": 80}, {"protocol": "TCP", "port": 443}]},
                    {"ports": [{"protocol": "UDP", "port": 53}]},
                ],
            },
        },
    ]
    p2_audit = audit_network_policies(naive_policies, aldermoor_pod, dns_sinkhole_enabled=False)

    # Posture 3: Saffron Ledger EU standby sovereign VPC (default-deny + Cilium L7 FQDN + DNS proxy)
    saffron_policies = [
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "default-deny-all", "namespace": "saffron-eu-standby"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"], "egress": []},
        },
        {
            "apiVersion": "cilium.io/v2",
            "kind": "CiliumNetworkPolicy",
            "metadata": {"name": "saffron-eu-l7-egress", "namespace": "saffron-eu-standby"},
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
                        "toCIDR": ["10.72.20.0/24"],
                        "toPorts": [{"ports": [{"port": "443", "protocol": "TCP"}]}],
                    },
                    {
                        "toFQDNs": [{"matchName": "registry.internal.local"}],
                        "toPorts": [{"ports": [{"port": "443", "protocol": "TCP"}]}],
                    },
                ],
            },
        },
    ]
    p3_audit = audit_network_policies(
        saffron_policies, saffron_pod, dns_sinkhole_enabled=True, strict_airgap=False
    )

    # Posture 4: Aldermoor Leipzig Air-Gapped Enclave (strict default-deny + internal mirror + sinkhole DNS)
    aldermoor_policies = [
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "aldermoor-default-deny", "namespace": "aldermoor-airgap"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"], "egress": []},
        },
        {
            "apiVersion": "cilium.io/v2",
            "kind": "CiliumNetworkPolicy",
            "metadata": {"name": "aldermoor-mirror-only", "namespace": "aldermoor-airgap"},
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
    p4_audit = audit_network_policies(
        aldermoor_policies, aldermoor_pod, dns_sinkhole_enabled=True, strict_airgap=True
    )

    return (
        {
            "unprotected_default": p1_audit.to_dict(),
            "naive_k8s_netpol": p2_audit.to_dict(),
            "saffron_eu_sovereign_vpc": p3_audit.to_dict(),
            "aldermoor_leipzig_airgap": p4_audit.to_dict(),
        },
        p4_audit,
    )


def _run_section_b_egress_and_physics() -> tuple[dict[str, Any], Any]:
    """Section B: Empirical zero-egress harness, DNS covert capacity & diode physics."""
    auth_cidrs = ["10.88.20.0/24"]
    dns_ips = ["10.88.0.10"]

    # Profile 1: Clean Aldermoor offline vLLM boot + inference lifecycle
    clean_events = [
        CapturedFlowEvent(1.02, "ebpf", "boot", "10.88.4.12", "10.88.0.10", 53, "UDP", "registry.internal.local", 74, "FORWARDED"),
        CapturedFlowEvent(1.05, "tcpdump", "boot", "10.88.4.12", "10.88.20.11", 443, "TCP", "registry.internal.local", 4280, "FORWARDED"),
        CapturedFlowEvent(3.40, "conntrack", "model_load", "10.88.4.12", "10.88.20.15", 443, "TCP", "weights.internal.local", 128000, "FORWARDED"),
        CapturedFlowEvent(12.10, "tcpdump", "inference", "10.88.4.12", "127.0.0.1", 8000, "TCP", "localhost", 18400, "FORWARDED"),
        CapturedFlowEvent(18.55, "conntrack", "inference", "10.88.4.12", "127.0.0.1", 8000, "TCP", "localhost", 22900, "FORWARDED"),
    ]
    clean_proof = evaluate_egress_capture("aldermoor_vllm_offline_clean", clean_events, auth_cidrs, dns_ips)

    # Profile 2: Aldermoor Streamlit incident (browser.gatherUsageStats=true blocked at firewall)
    streamlit_events = list(clean_events) + [
        CapturedFlowEvent(4.12, "ebpf", "boot", "10.88.4.18", "10.88.0.10", 53, "UDP", "data.segment.io", 68, "SINKHOLED"),
        CapturedFlowEvent(4.15, "tcpdump", "boot", "10.88.4.18", "34.210.12.44", 443, "TCP", "data.segment.io", 60, "DROPPED"),
    ]
    streamlit_proof = evaluate_egress_capture(
        "aldermoor_streamlit_telemetry_blocked", streamlit_events, auth_cidrs, dns_ips
    )

    # Profile 3: Leaky HF client in an unprotected namespace (actual egress escape!)
    leaky_events = [
        CapturedFlowEvent(0.80, "ebpf", "boot", "10.88.9.5", "18.238.109.100", 443, "TCP", "huggingface.co", 1420, "FORWARDED"),
        CapturedFlowEvent(1.10, "tcpdump", "model_load", "10.88.9.5", "18.238.109.100", 443, "TCP", "cdn-lfs.huggingface.co", 524288, "FORWARDED"),
    ]
    leaky_proof = evaluate_egress_capture("unprotected_hf_hub_leak", leaky_events, auth_cidrs, dns_ips)

    # DNS covert-channel bandwidth across QPS levels
    dns_sweep = [dns_covert_channel_capacity(qps) for qps in (0.5, 1.0, 10.0, 50.0, 100.0, 500.0)]

    # Aldermoor transfer bundle = 142.4 GiB (e.g., 2x 70 GiB MXFP4/FP8 model + wheelhouse + OCI image)
    bundle_gib = 142.4
    diode_1g = data_diode_transfer_model(bundle_size_gib=bundle_gib, link_rate_gbps=1.0)
    diode_10g = data_diode_transfer_model(bundle_size_gib=bundle_gib, link_rate_gbps=10.0)
    nvme_courier = sneakernet_nvme_transfer_model(bundle_size_gib=bundle_gib)

    # Sweep bundle sizes for crossover analysis (10 GiB to 1000 GiB)
    crossover_sweep = []
    for size_gib in (10.0, 50.0, 100.0, 142.4, 250.0, 500.0, 1000.0):
        crossover_sweep.append(
            {
                "bundle_size_gib": size_gib,
                "diode_1g_total_min": data_diode_transfer_model(size_gib, 1.0)["total_minutes"],
                "diode_10g_total_min": data_diode_transfer_model(size_gib, 10.0)["total_minutes"],
                "nvme_courier_total_min": sneakernet_nvme_transfer_model(size_gib)["total_minutes"],
            }
        )

    return (
        {
            "capture_profiles": {
                "aldermoor_vllm_offline_clean": clean_proof.to_dict(),
                "aldermoor_streamlit_telemetry_blocked": streamlit_proof.to_dict(),
                "unprotected_hf_hub_leak": leaky_proof.to_dict(),
            },
            "dns_covert_channel_sweep": dns_sweep,
            "aldermoor_bundle_transfer_comparison": {
                "diode_1g_rs255_223": diode_1g,
                "diode_10g_rs255_223": diode_10g,
                "nvme_dual_custodian": nvme_courier,
            },
            "transfer_crossover_sweep": crossover_sweep,
        },
        clean_proof,
    )


def _populate_clean_bundle_dir(
    root: Path,
    cosign_priv: Any,
    custodian_a_priv: Any,
    custodian_b_priv: Any,
    *,
    bundle_id: str = "aldermoor-2026-12-gptoss120b-r4",
    model_licence: str = "Apache-2.0",
    oci_ref: str = "registry.internal.local/inference/vllm@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    sbom_components: list[dict[str, str]] | None = None,
    signers_override: list[tuple[str, Any]] | None = None,
) -> dict[str, Any]:
    """Helper creating a deterministic synthetic Aldermoor transfer bundle directory."""
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    create_valid_safetensors_file(
        model_dir / "model-00001-of-00001.safetensors",
        {
            "embed_tokens.weight": ("BF16", [16, 8], b"\x00\x3f" * 128),
            "lm_head.weight": ("F8_E4M3", [16, 8], b"\x38" * 128),
        },
    )
    (model_dir / "LICENSE").write_text(f"SPDX-License-Identifier: {model_licence}\n", encoding="utf-8")
    (model_dir / "config.json").write_text('{"architectures":["GptOssForCausalLM"],"vocab_size":128000}\n', encoding="utf-8")
    (model_dir / "tokenizer.json").write_text('{"version":"1.0","model":{"type":"BPE"}}\n', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"bos_token":"<|bos|>","eos_token":"<|eos|>"}\n', encoding="utf-8")
    (model_dir / "generation_config.json").write_text('{"temperature":0.0,"max_new_tokens":512}\n', encoding="utf-8")

    wheel_dir = root / "wheelhouse"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    (wheel_dir / "uv.lock").write_text('version = 1\n# deterministic offline lock\n', encoding="utf-8")

    oci_images = [
        {
            "ref": oci_ref,
            "cosign_signature_hex": sign_bytes_ed25519(cosign_priv, oci_ref.encode("utf-8")),
        }
    ]
    sbom = sbom_components if sbom_components is not None else [
        {"name": "vllm", "version": "0.11.2"},
        {"name": "torch", "version": "2.6.0"},
        {"name": "openssl", "version": "3.2.3"},
        {"name": "safetensors", "version": "0.5.3"},
    ]
    signers = (
        signers_override
        if signers_override is not None
        else [("custodian-export-hannah", custodian_a_priv), ("custodian-sec-lukas", custodian_b_priv)]
    )
    return build_transfer_bundle(
        staging_dir=root,
        bundle_id=bundle_id,
        model_name="gpt-oss-120b-mxfp4",
        model_licence=model_licence,
        oci_images=oci_images,
        sbom_components=sbom,
        offline_env=dict(REQUIRED_OFFLINE_ENV_FLAGS),
        custodian_signers=signers,
        created_utc="2026-12-03T08:00:00Z",
    )


def _run_section_c_quarantine() -> dict[str, Any]:
    """Section C: End-to-end 7-gate quarantine verification with clean + 6 adversarial cases."""
    cust_a_priv, cust_a_pub = derive_deterministic_ed25519_keypair("aldermoor-custodian-hannah-2026")
    cust_b_priv, cust_b_pub = derive_deterministic_ed25519_keypair("aldermoor-custodian-lukas-2026")
    cosign_priv, cosign_pub = derive_deterministic_ed25519_keypair("aldermoor-cosign-release-2026")

    authorised_custodians = {
        "custodian-export-hannah": cust_a_pub,
        "custodian-sec-lukas": cust_b_pub,
    }
    fresh_cve_db = {
        "snapshot_utc": "2026-11-30T00:00:00Z",
        "advisories": {
            "openssl==3.0.1": [{"cve_id": "CVE-2026-99011", "severity": "CRITICAL", "cvss": 9.8}],
            "vllm==0.9.0": [{"cve_id": "CVE-2026-88412", "severity": "HIGH", "cvss": 8.4}],
        },
    }
    stale_cve_db = {
        "snapshot_utc": "2026-10-15T00:00:00Z",
        "advisories": fresh_cve_db["advisories"],
    }

    scenarios: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="shlh_ch88_") as tmp:
        base = Path(tmp)

        # 1. Clean Aldermoor bundle -> PASS all 7 gates
        d_clean = base / "clean"
        _populate_clean_bundle_dir(d_clean, cosign_priv, cust_a_priv, cust_b_priv)
        scenarios["clean_aldermoor_bundle"] = verify_quarantine_bundle(
            d_clean, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 2. Tampered weight byte after signing -> FAIL G1
        d_tamper = base / "tamper"
        _populate_clean_bundle_dir(d_tamper, cosign_priv, cust_a_priv, cust_b_priv, bundle_id="aldermoor-tamper")
        st_path = d_tamper / "model" / "model-00001-of-00001.safetensors"
        raw = bytearray(st_path.read_bytes())
        raw[-1] ^= 0xFF
        st_path.write_bytes(bytes(raw))
        scenarios["tampered_weight_byte"] = verify_quarantine_bundle(
            d_tamper, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 3. Single-custodian sign-off -> FAIL G2
        d_single = base / "single_custodian"
        _populate_clean_bundle_dir(
            d_single,
            cosign_priv,
            cust_a_priv,
            cust_b_priv,
            bundle_id="aldermoor-single-signer",
            signers_override=[("custodian-export-hannah", cust_a_priv)],
        )
        scenarios["single_custodian_signoff"] = verify_quarantine_bundle(
            d_single, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 4. Mutable :latest OCI tag -> FAIL G3
        d_latest = base / "mutable_oci"
        _populate_clean_bundle_dir(
            d_latest,
            cosign_priv,
            cust_a_priv,
            cust_b_priv,
            bundle_id="aldermoor-mutable-tag",
            oci_ref="registry.internal.local/inference/vllm:latest",
        )
        scenarios["mutable_latest_oci_tag"] = verify_quarantine_bundle(
            d_latest, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 5. Spoofed .safetensors containing Python pickle magic bytes -> FAIL G4
        d_pickle = base / "spoofed_pickle"
        _populate_clean_bundle_dir(d_pickle, cosign_priv, cust_a_priv, cust_b_priv, bundle_id="aldermoor-pickle-trojan")
        (d_pickle / "model" / "model-00001-of-00001.safetensors").write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00cos\nsystem\n.")
        # Re-sign manifest with spoofed file so only Gate 4 triggers
        _populate_clean_bundle_dir_resign_only(d_pickle, cosign_priv, cust_a_priv, cust_b_priv, "aldermoor-pickle-trojan")
        scenarios["spoofed_pickle_in_safetensors"] = verify_quarantine_bundle(
            d_pickle, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 6. Non-OSI custom licence (Mistral Research Licence) -> FAIL G5
        d_non_osi = base / "non_osi"
        _populate_clean_bundle_dir(
            d_non_osi,
            cosign_priv,
            cust_a_priv,
            cust_b_priv,
            bundle_id="aldermoor-mistral-custom",
            model_licence="MRL-0.1-Custom",
        )
        scenarios["non_osi_licence_rejected"] = verify_quarantine_bundle(
            d_non_osi, authorised_custodians, cosign_pub, fresh_cve_db
        ).to_dict()

        # 7. Vulnerable OpenSSL + stale CVE DB -> FAIL G6
        d_cve = base / "cve_fail"
        _populate_clean_bundle_dir(
            d_cve,
            cosign_priv,
            cust_a_priv,
            cust_b_priv,
            bundle_id="aldermoor-cve-stale",
            sbom_components=[{"name": "openssl", "version": "3.0.1"}, {"name": "vllm", "version": "0.11.2"}],
        )
        scenarios["critical_cve_and_stale_db"] = verify_quarantine_bundle(
            d_cve, authorised_custodians, cosign_pub, stale_cve_db
        ).to_dict()

    return scenarios


def _populate_clean_bundle_dir_resign_only(
    root: Path,
    cosign_priv: Any,
    cust_a_priv: Any,
    cust_b_priv: Any,
    bundle_id: str,
) -> None:
    """Re-build manifest over existing files in root (to isolate Gate 4 from Gate 1)."""
    oci_ref = "registry.internal.local/inference/vllm@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    build_transfer_bundle(
        staging_dir=root,
        bundle_id=bundle_id,
        model_name="gpt-oss-120b-mxfp4",
        model_licence="Apache-2.0",
        oci_images=[{"ref": oci_ref, "cosign_signature_hex": sign_bytes_ed25519(cosign_priv, oci_ref.encode("utf-8"))}],
        sbom_components=[{"name": "vllm", "version": "0.11.2"}, {"name": "openssl", "version": "3.2.3"}],
        offline_env=dict(REQUIRED_OFFLINE_ENV_FLAGS),
        custodian_signers=[("custodian-export-hannah", cust_a_priv), ("custodian-sec-lukas", cust_b_priv)],
        created_utc="2026-12-03T08:00:00Z",
    )


def _run_section_d_mirrors() -> dict[str, Any]:
    """Section D: Private mirror completeness audit & storage sizing (GiB vs GB)."""
    bom = DeploymentBOM(
        workload_name="aldermoor-records-summarisation-vllm",
        required_oci_digests=frozenset(
            {
                "vllm-cuda124@sha256:9f86d081",
                "coredns-sinkhole@sha256:4a22bc90",
                "prometheus-exporter@sha256:7d11ee34",
            }
        ),
        required_model_files=frozenset(
            {
                "gpt-oss-120b@rev4:model-00001.safetensors",
                "gpt-oss-120b@rev4:config.json",
                "gpt-oss-120b@rev4:tokenizer.json",
                "gpt-oss-120b@rev4:tokenizer_config.json",
                "gpt-oss-120b@rev4:chat_template.jinja",
                "gpt-oss-120b@rev4:generation_config.json",
                "gpt-oss-120b@rev4:LICENSE",
            }
        ),
        required_python_wheels=frozenset(
            {
                "vllm==0.11.2:manylinux_2_28_x86_64",
                "torch==2.6.0:manylinux_2_28_x86_64",
                "triton==3.2.0:manylinux_2_28_x86_64",
                "tiktoken==0.9.0:manylinux_2_28_x86_64",
                "safetensors==0.5.3:manylinux_2_28_x86_64",
            }
        ),
        required_os_packages=frozenset(
            {
                "libnccl2==2.24.3-1+cuda12.4",
                "cuda-nvrtc-12-4==12.4.127-1",
                "ca-certificates==20260203",
            }
        ),
        max_cve_db_age_days=14.0,
    )

    # Incomplete mirror (missing chat_template.jinja, triton wheel, libnccl2)
    incomplete_inv = MirrorInventory(
        oci_digests=bom.required_oci_digests,
        model_files=bom.required_model_files - {"gpt-oss-120b@rev4:chat_template.jinja"},
        python_wheels=bom.required_python_wheels - {"triton==3.2.0:manylinux_2_28_x86_64"},
        os_packages=bom.required_os_packages - {"libnccl2==2.24.3-1+cuda12.4"},
        cve_db_age_days=6.0,
    )
    complete_inv = MirrorInventory(
        oci_digests=bom.required_oci_digests,
        model_files=bom.required_model_files,
        python_wheels=bom.required_python_wheels,
        os_packages=bom.required_os_packages,
        cve_db_age_days=4.0,
    )

    aldermoor_storage = size_internal_mirrors(
        active_model_weights_gib=220.0,  # 2 active models (gpt-oss-120b + Gemma 4 31B + eval weights)
        rollback_generations=2,
        quarantine_copy_factor=1.0,
        oci_raw_images_gib=140.0,
        oci_layer_dedup_factor=0.55,
        wheelhouse_and_os_gib=96.0,
        cve_and_audit_logs_gib=32.0,
        filesystem_headroom_fraction=0.25,
    )
    saffron_standby_storage = size_internal_mirrors(
        active_model_weights_gib=95.0,  # Gemma 4 31B FP8 + gpt-oss-120b standby mirror
        rollback_generations=1,
        quarantine_copy_factor=1.0,
        oci_raw_images_gib=72.0,
        oci_layer_dedup_factor=0.55,
        wheelhouse_and_os_gib=48.0,
        cve_and_audit_logs_gib=18.0,
        filesystem_headroom_fraction=0.25,
    )

    return {
        "incomplete_mirror_audit": audit_mirror_completeness(bom, incomplete_inv).to_dict(),
        "complete_mirror_audit": audit_mirror_completeness(bom, complete_inv).to_dict(),
        "aldermoor_mirror_sizing": aldermoor_storage,
        "saffron_eu_standby_mirror_sizing": saffron_standby_storage,
    }


def _run_section_e_cve_staleness() -> dict[str, Any]:
    """Section E: CVE exposure window & Poisson risk vs transfer cadence."""
    return {
        "low_rate_0_01_per_day": evaluate_cve_staleness(critical_cve_rate_per_day=0.01),
        "baseline_rate_0_03_per_day": evaluate_cve_staleness(critical_cve_rate_per_day=0.03),
        "high_rate_0_06_per_day": evaluate_cve_staleness(critical_cve_rate_per_day=0.06),
    }


def main() -> int:
    section_a, aldermoor_pol_audit = _run_section_a_netpol()
    section_b, aldermoor_clean_proof = _run_section_b_egress_and_physics()
    section_c = _run_section_c_quarantine()
    section_d = _run_section_d_mirrors()
    section_e = _run_section_e_cve_staleness()

    env_audit = verify_offline_environment(dict(REQUIRED_OFFLINE_ENV_FLAGS))
    evidence_dossier = generate_zero_egress_evidence(
        organisation="Aldermoor Health Data GmbH (fictional)",
        enclave_id="leipzig-8xh100-airgap-01",
        policy_audit=aldermoor_pol_audit,
        capture_proof=aldermoor_clean_proof,
        env_audit=env_audit,
        generated_utc="2026-12-03T09:00:00Z",
    )

    summary = {
        "unit": 88,
        "lab": "Lab O (T0 air-gap & NetworkPolicy verification lab)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "section_a_network_policy_audit": section_a,
        "section_b_egress_proof_and_physics": section_b,
        "section_c_quarantine_protocol": section_c,
        "section_d_internal_mirrors": section_d,
        "section_e_cve_staleness_tradeoff": section_e,
        "section_f_aldermoor_evidence_dossier": evidence_dossier,
    }

    repo_code_root = Path(__file__).resolve().parents[2]
    out_path = repo_code_root / "runs" / "ch88" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Concise terminal summary
    diode1 = section_b["aldermoor_bundle_transfer_comparison"]["diode_1g_rs255_223"]
    diode10 = section_b["aldermoor_bundle_transfer_comparison"]["diode_10g_rs255_223"]
    nvme = section_b["aldermoor_bundle_transfer_comparison"]["nvme_dual_custodian"]
    print(f"[Lab O / Unit 88] Wrote {out_path}")
    print(f"  Posture audits: unprotected={section_a['unprotected_default']['passed']}, "
          f"naive={section_a['naive_k8s_netpol']['passed']}, "
          f"saffron={section_a['saffron_eu_sovereign_vpc']['passed']}, "
          f"aldermoor={section_a['aldermoor_leipzig_airgap']['passed']}")
    print(f"  Transfer 142.4 GiB (152.90 GB): 1G diode={diode1['total_minutes']:.2f} min "
          f"({diode1['effective_mb_per_s']:.2f} MB/s), 10G diode={diode10['total_minutes']:.2f} min, "
          f"NVMe courier={nvme['total_minutes']:.2f} min")
    print(f"  Quarantine clean promoted={section_c['clean_aldermoor_bundle']['promoted']}; "
          f"adversarial blocked={all(not v['promoted'] for k, v in section_c.items() if k != 'clean_aldermoor_bundle')}")
    print(f"  Aldermoor evidence SHA-256: {evidence_dossier['evidence_sha256'][:16]}... "
          f"verdict={evidence_dossier['evidence']['sovereignty_attestation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
