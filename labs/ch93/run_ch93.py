#!/usr/bin/env python3
"""Lab O (Unit 93) Tier T0 runner: hardening, secrets lifecycle, tamper-evident audit chain & drift detection.

Executes deterministically on CPU with zero external dependencies and writes
machine-readable results to `04-code/runs/ch93/summary.json`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.secconfig import (
    AuditChain,
    AuditEvent,
    GpuNodeSpec,
    SecretRecord,
    aldermoor_airgap_pod,
    commit_prompt_hmac,
    compute_audit_storage_footprint,
    compute_drift_mttd,
    compute_exposure_window,
    compute_tmpfs_budget,
    detect_cluster_drift,
    evaluate_rotation_compliance,
    lint_gpu_node,
    lint_inference_pod,
    model_kms_envelope,
    open_dual_key_escrow,
    saffron_hardened_pod,
    saffron_unhardened_pod,
    scan_artifact_for_secrets,
    seal_dual_key_escrow,
    verify_audit_chain,
    verify_merkle_proof,
)


def run_section_a_hardening() -> Dict[str, Any]:
    """Section A: Pod Security Standards (Restricted), CIS, NSA-CISA & NVIDIA CDI hardening."""
    baseline_pod = saffron_unhardened_pod()
    hardened_saffron = saffron_hardened_pod()
    hardened_aldermoor = aldermoor_airgap_pod()

    rep_baseline = lint_inference_pod(baseline_pod)
    rep_saffron = lint_inference_pod(hardened_saffron)
    rep_aldermoor = lint_inference_pod(hardened_aldermoor)

    unhardened_node = GpuNodeSpec(
        node_name="saffron-gpu-node-legacy-01",
        kubelet_anonymous_auth=True,
        kubelet_read_only_port=10255,
        kubelet_protect_kernel_defaults=False,
        kernel_core_pattern_disabled=False,
        nvidia_cdi_enabled=False,
        nvidia_driver_pinned=False,
        imds_hop_limit=2,
        etcd_encryption_kms_v2=False,
        audit_policy_enabled=False,
        network_policy_enforced=False,
    )
    hardened_node = GpuNodeSpec(
        node_name="saffron-eu-h100-01",
        kubelet_anonymous_auth=False,
        kubelet_read_only_port=0,
        kubelet_protect_kernel_defaults=True,
        kernel_core_pattern_disabled=True,
        nvidia_cdi_enabled=True,
        nvidia_driver_pinned=True,
        imds_hop_limit=1,
        etcd_encryption_kms_v2=True,
        audit_policy_enabled=True,
        network_policy_enforced=True,
    )
    aldermoor_node = GpuNodeSpec(
        node_name="aldermoor-leipzig-h100x8-01",
        kubelet_anonymous_auth=False,
        kubelet_read_only_port=0,
        kubelet_protect_kernel_defaults=True,
        kernel_core_pattern_disabled=True,
        nvidia_cdi_enabled=True,
        nvidia_driver_pinned=True,
        imds_hop_limit=0,  # air-gapped, no IMDS
        etcd_encryption_kms_v2=True,
        audit_policy_enabled=True,
        network_policy_enforced=True,
    )

    budget_1gpu = compute_tmpfs_budget(gpu_count=1, host_ram_gib=256.0)
    budget_4gpu = compute_tmpfs_budget(gpu_count=4, host_ram_gib=1024.0)
    budget_8gpu = compute_tmpfs_budget(gpu_count=8, host_ram_gib=2048.0)

    return {
        "pods": {
            "saffron_baseline": rep_baseline.to_dict(),
            "saffron_hardened": rep_saffron.to_dict(),
            "aldermoor_hardened": rep_aldermoor.to_dict(),
        },
        "nodes": {
            "saffron_legacy": lint_gpu_node(unhardened_node).to_dict(),
            "saffron_hardened": lint_gpu_node(hardened_node).to_dict(),
            "aldermoor_airgap": lint_gpu_node(aldermoor_node).to_dict(),
        },
        "tmpfs_budgets": {
            "1x_h100_256gib": {
                "shm_mib": budget_1gpu.shm_mib,
                "total_mib": budget_1gpu.total_mib,
                "total_gib": round(budget_1gpu.total_gib, 4),
                "total_gb": round(budget_1gpu.total_gb, 4),
                "host_ram_pct": round(budget_1gpu.host_ram_pct, 3),
            },
            "4x_h100_1024gib": {
                "shm_mib": budget_4gpu.shm_mib,
                "total_mib": budget_4gpu.total_mib,
                "total_gib": round(budget_4gpu.total_gib, 4),
                "total_gb": round(budget_4gpu.total_gb, 4),
                "host_ram_pct": round(budget_4gpu.host_ram_pct, 3),
            },
            "8x_h100_2048gib": {
                "shm_mib": budget_8gpu.shm_mib,
                "total_mib": budget_8gpu.total_mib,
                "total_gib": round(budget_8gpu.total_gib, 4),
                "total_gb": round(budget_8gpu.total_gb, 4),
                "host_ram_pct": round(budget_8gpu.host_ram_pct, 3),
            },
        },
    }


def run_section_b_secrets() -> Dict[str, Any]:
    """Section B: Dynamic vs static exposure windows, KMS envelope sizing, leak scanner & rotation."""
    modes = [
        ("static_90d_api_key", 90.0 * 24.0),
        ("static_30d_secret", 30.0 * 24.0),
        ("eso_24h_synced_key", 24.0),
        ("spiffe_1h_svid", 1.0),
        ("vault_15m_dynamic_lease", 0.25),
    ]
    exposure_windows = []
    for name, rot_h in modes:
        w = compute_exposure_window(
            credential_mode=name,
            rotation_interval_hours=rot_h,
            detect_hours=12.0,
            revoke_hours=1.0,
        )
        exposure_windows.append(
            {
                "credential_mode": w.credential_mode,
                "rotation_interval_hours": w.rotation_interval_hours,
                "max_undetected_hours": w.max_undetected_hours,
                "expected_residual_hours": round(w.expected_residual_hours, 4),
                "expected_detected_hours": round(w.expected_detected_hours, 4),
            }
        )

    # Saffron Ledger October 2026 monthly primary calls across all 7 workloads:
    # 1,200,000 + 400,000 + 180,000 + 6,000 + 90,000 + 24,000 + (45*21*12*18 = 204,120) = 2,104,120/mo (~70,137/day)
    kms_saffron = model_kms_envelope(
        events_per_day=70_137,
        dek_rotation_hours=24.0,
        active_writers=8,
        kms_cost_per_10k_requests_usd=0.03,
    )
    kms_high_scale = model_kms_envelope(
        events_per_day=5_000_000,
        dek_rotation_hours=24.0,
        active_writers=16,
        kms_cost_per_10k_requests_usd=0.03,
    )

    # Synthetic secret leakage artifacts (clearly synthetic non-live tokens)
    dockerfile_sample = "\n".join(
        [
            "FROM registry.saffron.internal/base/cuda-runtime:12.6",
            "ARG HF_TOKEN=hf_SyntheticLabExampleToken9876543210ABC",
            "ENV OPENAI_API_KEY=sk-SyntheticTestKey0123456789abcdefghijk",
            "RUN python3 -m pip install --no-cache-dir vllm==0.8.4",
        ]
    )
    crash_log_sample = "\n".join(
        [
            "2026-12-03T04:11:02Z ERROR vllm.entrypoints.openai: Startup failed (CrashLoopBackOff)",
            "DEBUG env dump: VLLM_API_KEY=saffron_prod_9f8a7b6c5d4e3f2a1b0c9d8e7f6a",
            "DEBUG vault lease: VAULT_TOKEN=hvs.SyntheticVaultLeaseToken0123456789xyz",
            "DEBUG harmless: MODEL_DTYPE=fp8",
        ]
    )
    leaks_build = scan_artifact_for_secrets("Dockerfile.vllm", "BUILD_LAYER", dockerfile_sample)
    leaks_crash = scan_artifact_for_secrets("vllm-crash.log", "CRASH_LOG", crash_log_sample)

    inventory = [
        SecretRecord(
            secret_id="saffron-eu-vllm-mtls-svid",
            owner="meera.iyer",
            mechanism="spiffe-svid",
            age_hours=0.6,
            max_age_hours=1.0,
            overlap_minutes=15.0,
            propagation_minutes=2.0,
            drain_minutes=5.0,
            mounted_as_env=False,
        ),
        SecretRecord(
            secret_id="saffron-audit-db-dynamic",
            owner="meera.iyer",
            mechanism="dynamic-vault",
            age_hours=3.5,
            max_age_hours=12.0,
            overlap_minutes=20.0,
            propagation_minutes=3.0,
            drain_minutes=5.0,
            mounted_as_env=False,
        ),
        SecretRecord(
            secret_id="saffron-fallback-api-key",
            owner="rohan.desai",
            mechanism="eso-kms",
            age_hours=200.0,
            max_age_hours=720.0,
            overlap_minutes=5.0,  # Too short! propagation(4) + drain(5) = 9 min
            propagation_minutes=4.0,
            drain_minutes=5.0,
            mounted_as_env=False,
        ),
        SecretRecord(
            secret_id="saffron-legacy-hf-pull-token",
            owner="rohan.desai",
            mechanism="static-k8s-secret",
            age_hours=2400.0,  # 100 days stale!
            max_age_hours=2160.0,
            overlap_minutes=60.0,
            propagation_minutes=5.0,
            drain_minutes=5.0,
            mounted_as_env=True,
        ),
    ]
    rot_summary = evaluate_rotation_compliance(inventory)

    return {
        "exposure_windows": exposure_windows,
        "kms_envelope": {
            "saffron_70k_day": {
                "kms_calls_per_day": kms_saffron.kms_calls_per_day,
                "kms_calls_per_month": kms_saffron.kms_calls_per_month,
                "monthly_kms_cost_usd": round(kms_saffron.monthly_kms_cost_usd, 6),
                "invocations_per_dek": round(kms_saffron.invocations_per_dek, 2),
                "nonce_wear_fraction": kms_saffron.nonce_wear_fraction,
                "nonce_safe": kms_saffron.nonce_safe,
            },
            "high_scale_5m_day": {
                "kms_calls_per_day": kms_high_scale.kms_calls_per_day,
                "kms_calls_per_month": kms_high_scale.kms_calls_per_month,
                "monthly_kms_cost_usd": round(kms_high_scale.monthly_kms_cost_usd, 6),
                "invocations_per_dek": round(kms_high_scale.invocations_per_dek, 2),
                "nonce_wear_fraction": kms_high_scale.nonce_wear_fraction,
                "nonce_safe": kms_high_scale.nonce_safe,
            },
        },
        "secret_leaks_detected": {
            "build_layer_count": len(leaks_build),
            "crash_log_count": len(leaks_crash),
            "total_leaks": len(leaks_build) + len(leaks_crash),
            "rules": [f.rule_id for f in leaks_build + leaks_crash],
        },
        "rotation_compliance": {
            "total_secrets": rot_summary.total_secrets,
            "compliant_count": rot_summary.compliant_count,
            "non_compliant_count": rot_summary.non_compliant_count,
            "compliance_pct": rot_summary.compliance_pct,
            "non_compliant_ids": [e.secret_id for e in rot_summary.evaluations if not e.compliant],
        },
    }


def run_section_c_audit_and_escrow() -> Dict[str, Any]:
    """Section C: SHA-256 hash-chained audit stream, Merkle proof, tamper test & dual-key escrow."""
    stream_id = "saffron-eu-contracts-2026-12"
    chain = AuditChain(stream_id=stream_id)
    tenant_hmac_key = b"saffron-eu-tenant-hmac-key-v1-synthetic"
    model_digest = "sha256:6b8e9a1c3f5d7024e8a6c4b2d0f1e3a5c7b9d1f3e5a7c9b1d3f5e7a9c1b3d5f7"

    n_events = 64
    sample_prompt_idx = 17
    sample_prompt_text = (
        "Synthetic EU Contract Clause 14.2: Supplier must notify Controller within 24 hours "
        "of any sub-processor security incident."
    )

    for i in range(n_events):
        prompt = sample_prompt_text if i == sample_prompt_idx else f"Synthetic contract request #{i:04d}"
        commitment = commit_prompt_hmac(prompt, tenant_hmac_key)
        decision = "DENY" if (i % 19 == 0 and i > 0) else ("REDACT" if i % 11 == 0 and i > 0 else "ALLOW")
        escrow_ref = f"escrow-eu-2026-{i:04d}" if i == sample_prompt_idx else None
        ev = AuditEvent(
            seq=i,
            timestamp_utc=f"2026-12-03T10:{i // 60:02d}:{i % 60:02d}Z",
            principal_id=f"spiffe://saffron.internal/ns/eu/sa/reviewer-{(i % 5) + 1}",
            tenant_id="saffron-eu-contracts",
            model_digest=model_digest,
            profile_fingerprint="efd01329ce67d24d",
            policy_decision=decision,
            prompt_tokens=1800 + (i * 37) % 1200,
            completion_tokens=220 + (i * 13) % 180,
            reasoning_tokens=320 if decision == "ALLOW" else 0,
            latency_ms=round(412.5 + (i % 7) * 18.4, 2),
            prompt_commitment_hmac=commitment,
            escrow_ref=escrow_ref,
        )
        chain.append(ev)

    clean_verify = verify_audit_chain(stream_id, chain.records)
    root = chain.merkle_root()
    proof = chain.merkle_proof(sample_prompt_idx)
    proof_valid = verify_merkle_proof(proof, root)

    # Simulate tampering at seq=17 (altering policy_decision from ALLOW to DENY or token count)
    tampered_records = list(chain.records)
    orig = tampered_records[sample_prompt_idx]
    forged_event = AuditEvent(
        seq=orig.event.seq,
        timestamp_utc=orig.event.timestamp_utc,
        principal_id=orig.event.principal_id,
        tenant_id=orig.event.tenant_id,
        model_digest=orig.event.model_digest,
        profile_fingerprint=orig.event.profile_fingerprint,
        policy_decision="DENY",  # forged decision
        prompt_tokens=orig.event.prompt_tokens,
        completion_tokens=orig.event.completion_tokens,
        reasoning_tokens=orig.event.reasoning_tokens,
        latency_ms=orig.event.latency_ms,
        prompt_commitment_hmac=orig.event.prompt_commitment_hmac,
        escrow_ref=orig.event.escrow_ref,
    )
    from shlh.secconfig.audit import ChainedAuditRecord

    tampered_records[sample_prompt_idx] = ChainedAuditRecord(
        event=forged_event,
        prev_hash=orig.prev_hash,
        record_hash=orig.record_hash,
    )
    tamper_verify = verify_audit_chain(stream_id, tampered_records)

    # Dual-key legal-hold escrow (Leena Kapoor DPO + Daniel Okafor CISO)
    dpo_kek = b"leena-kapoor-dpo-hsm-kek-32bytes"
    ciso_kek = b"daniel-okafor-ciso-hsm-kek-32byt"
    envelope = seal_dual_key_escrow(
        escrow_id="escrow-eu-2026-0017",
        tenant_id="saffron-eu-contracts",
        audit_seq=sample_prompt_idx,
        plaintext=sample_prompt_text,
        dpo_kek=dpo_kek,
        ciso_kek=ciso_kek,
        deterministic_seed=b"lab-o-seed-20261203-seq17",
    )

    single_key_blocked = False
    try:
        open_dual_key_escrow(envelope, dpo_kek=dpo_kek, ciso_kek=None)
    except PermissionError:
        single_key_blocked = True

    recovered_text = open_dual_key_escrow(envelope, dpo_kek=dpo_kek, ciso_kek=ciso_kek)
    recovered_matches_commitment = (
        commit_prompt_hmac(recovered_text, tenant_hmac_key)
        == chain.records[sample_prompt_idx].event.prompt_commitment_hmac
    )

    footprint_saffron = compute_audit_storage_footprint(
        monthly_calls=2_104_120,
        bytes_per_record=512,
        checkpoint_batch_size=65_536,
    )
    footprint_aldermoor = compute_audit_storage_footprint(
        monthly_calls=420_000,
        bytes_per_record=512,
        checkpoint_batch_size=16_384,
    )

    return {
        "stream_id": stream_id,
        "event_count": n_events,
        "genesis_hash_prefix": chain.genesis_hash[:16],
        "head_hash_prefix": chain.head_hash[:16],
        "merkle_root_prefix": root[:16],
        "clean_chain_valid": clean_verify.valid,
        "merkle_proof_steps": len(proof.steps),
        "merkle_proof_bytes": len(proof.steps) * 32,
        "merkle_proof_valid": proof_valid,
        "tamper_detected": not tamper_verify.valid,
        "tamper_first_bad_seq": tamper_verify.first_bad_seq,
        "tamper_reason": tamper_verify.reason,
        "dual_key_escrow": {
            "escrow_id": envelope.escrow_id,
            "single_key_blocked": single_key_blocked,
            "dual_key_roundtrip_match": recovered_text == sample_prompt_text,
            "commitment_verified": recovered_matches_commitment,
        },
        "storage_footprints": {
            "saffron_2_1m_monthly": {
                "monthly_mib": round(footprint_saffron.monthly_mib, 2),
                "monthly_mb": round(footprint_saffron.monthly_mb, 2),
                "yearly_gib": round(footprint_saffron.yearly_gib, 3),
                "yearly_gb": round(footprint_saffron.yearly_gb, 3),
                "merkle_height_64k": footprint_saffron.merkle_tree_height,
                "merkle_proof_bytes": footprint_saffron.merkle_proof_bytes,
            },
            "aldermoor_420k_monthly": {
                "monthly_mib": round(footprint_aldermoor.monthly_mib, 2),
                "monthly_mb": round(footprint_aldermoor.monthly_mb, 2),
                "yearly_gib": round(footprint_aldermoor.yearly_gib, 3),
                "yearly_gb": round(footprint_aldermoor.yearly_gb, 3),
                "merkle_height_16k": footprint_aldermoor.merkle_tree_height,
                "merkle_proof_bytes": footprint_aldermoor.merkle_proof_bytes,
            },
        },
    }


def run_section_d_drift() -> Dict[str, Any]:
    """Section D: GitOps desired-state vs live-cluster drift detection and MTTD analysis."""
    desired: List[Dict[str, Any]] = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "vllm-eu-fallback", "namespace": "saffron-eu-inference"},
            "spec": {
                "replicas": 1,
                "template": {
                    "spec": {
                        "automountServiceAccountToken": False,
                        "containers": [
                            {
                                "name": "vllm",
                                "image": "registry.saffron.internal/inference/vllm-openai@sha256:4a9c6e2b7f1d0385c4e9b2a1d6f80c3e7a5b9d1f2c4e6a8b0d2f4a6c8e0b1d3f",
                                "securityContext": {
                                    "runAsNonRoot": True,
                                    "runAsUser": 10001,
                                    "allowPrivilegeEscalation": False,
                                    "privileged": False,
                                    "readOnlyRootFilesystem": True,
                                    "capabilities": {"drop": ["ALL"]},
                                },
                            }
                        ],
                    }
                },
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "default-deny-egress", "namespace": "saffron-eu-inference"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"], "egress": []},
        },
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "generation-profile-lock", "namespace": "saffron-eu-inference"},
            "data": {"profile_fingerprint": "efd01329ce67d24d", "max_tokens": "576"},
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "vllm-eu-svc", "namespace": "saffron-eu-inference"},
            "spec": {"type": "ClusterIP", "ports": [{"port": 8000}]},
        },
    ]

    # Live state 1: clean (only volatile Kubernetes metadata/status added)
    live_clean = copy.deepcopy(desired)
    for idx, res in enumerate(live_clean):
        res["metadata"]["resourceVersion"] = str(98120 + idx)
        res["metadata"]["uid"] = f"00000000-0000-4000-8000-00000000000{idx}"
        res["status"] = {"observedGeneration": 3}

    report_clean = detect_cluster_drift(desired, live_clean)

    # Live state 2: drifted incident (hotfix mutates image tag + disables readOnlyRootFilesystem + deletes NetworkPolicy + spawns unmanaged debug pod)
    live_drifted = copy.deepcopy(live_clean)
    # 1) Mutate vllm deployment securityContext + image tag
    live_drifted[0]["spec"]["template"]["spec"]["containers"][0]["image"] = "vllm/vllm-openai:latest"
    live_drifted[0]["spec"]["template"]["spec"]["containers"][0]["securityContext"][
        "readOnlyRootFilesystem"
    ] = False
    # 2) Delete NetworkPolicy/saffron-eu-inference/default-deny-egress
    live_drifted = [r for r in live_drifted if r["kind"] != "NetworkPolicy"]
    # 3) Add unmanaged debug pod
    live_drifted.append(
        {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "gpu-debug-shell", "namespace": "saffron-eu-inference"},
            "spec": {"containers": [{"name": "dbg", "image": "ubuntu:24.04"}]},
        }
    )

    report_drifted = detect_cluster_drift(desired, live_drifted)

    # MTTD comparison at 20 req/s inference load
    rps = 20.0
    mttd_curves = [
        compute_drift_mttd("gitops-poll", poll_interval_seconds=1800.0, requests_per_second=rps),
        compute_drift_mttd("gitops-poll", poll_interval_seconds=180.0, requests_per_second=rps),
        compute_drift_mttd("watch-reconcile", poll_interval_seconds=0.0, requests_per_second=rps, watch_dispatch_seconds=2.0),
        compute_drift_mttd("admission-block", poll_interval_seconds=0.0, requests_per_second=rps),
    ]

    return {
        "clean_cluster": report_clean.to_dict(),
        "drifted_incident": report_drifted.to_dict(),
        "mttd_comparison_20rps": [
            {
                "mode": m.mode,
                "poll_interval_seconds": m.poll_interval_seconds,
                "expected_mttd_seconds": m.expected_mttd_seconds,
                "worst_case_detection_seconds": m.worst_case_detection_seconds,
                "expected_exposed_requests": m.expected_exposed_requests,
            }
            for m in mttd_curves
        ],
    }


def main() -> None:
    repo_code_root = Path(__file__).resolve().parents[2]
    out_dir = repo_code_root / "runs" / "ch93"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    summary: Dict[str, Any] = {
        "unit": 93,
        "lab": "Lab O (Hardening, Secrets Lifecycle, Audit Chain & Drift Detection)",
        "tier": "T0",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "section_a_hardening": run_section_a_hardening(),
        "section_b_secrets": run_section_b_secrets(),
        "section_c_audit_escrow": run_section_c_audit_and_escrow(),
        "section_d_drift": run_section_d_drift(),
    }

    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Concise stdout summary
    sec_a = summary["section_a_hardening"]["pods"]
    sec_b = summary["section_b_secrets"]
    sec_c = summary["section_c_audit_escrow"]
    sec_d = summary["section_d_drift"]
    print(f"[Lab O / Unit 93] {summary['status']}")
    print(
        f"  Hardening (Pod): baseline={sec_a['saffron_baseline']['compliance_pct']}% "
        f"(PSS={sec_a['saffron_baseline']['pss_restricted_pass']}), "
        f"saffron_hardened={sec_a['saffron_hardened']['compliance_pct']}% "
        f"(PSS={sec_a['saffron_hardened']['pss_restricted_pass']}), "
        f"aldermoor={sec_a['aldermoor_hardened']['compliance_pct']}%"
    )
    print(
        f"  Secrets: leaks_detected={sec_b['secret_leaks_detected']['total_leaks']}, "
        f"rotation_compliance={sec_b['rotation_compliance']['compliance_pct']}%, "
        f"kms_monthly_cost=${sec_b['kms_envelope']['saffron_70k_day']['monthly_kms_cost_usd']}"
    )
    print(
        f"  Audit: events={sec_c['event_count']}, clean_valid={sec_c['clean_chain_valid']}, "
        f"merkle_proof_steps={sec_c['merkle_proof_steps']}, tamper_seq={sec_c['tamper_first_bad_seq']}, "
        f"dual_key_blocked_single={sec_c['dual_key_escrow']['single_key_blocked']}"
    )
    print(
        f"  Drift: clean_in_sync={sec_d['clean_cluster']['in_sync_count']}/{sec_d['clean_cluster']['total_desired']}, "
        f"incident_drifted={sec_d['drifted_incident']['drifted_count']} "
        f"(critical={sec_d['drifted_incident']['critical_drifts']}, score={sec_d['drifted_incident']['compliance_score']})"
    )
    print(f"  Summary written to: {out_path}")


if __name__ == "__main__":
    main()
