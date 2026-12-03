"""Offline model-manifest, supply-chain, licence, and zero-egress firewall validator.

Implements Frameworks 1–5 governance gates for private developer workstations:
- Cryptographic SHA-256 pinning of weights, tokeniser, chat template, generation config, and LICENSE
- Organisational licence policy (Saffron internal vs client-facing, Aldermoor air-gap OSI-only)
- Offline runtime environment enforcement (HF_HUB_OFFLINE=1, OLLAMA_NO_CLOUD=1, telemetry off)
- Loopback-only socket verification (127.0.0.1 / ::1) and default-deny egress audit
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Dict, Iterable, List, Optional, Tuple

from shlh.cap1_workstation.hardware import HardwareProfile, ResidencyReport

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
REQUIRED_ARTIFACT_ROLES = frozenset(
    {
        "weights",
        "tokenizer_json",
        "tokenizer_config",
        "chat_template",
        "generation_config",
        "license_file",
    }
)


def compute_sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-character SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ManifestArtifact:
    """A single file pinned inside a workstation model manifest."""

    role: str  # weights, tokenizer_json, tokenizer_config, chat_template, generation_config, license_file, imatrix
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelManifest:
    """Cryptographically pinned local model artifact bundle."""

    model_id: str
    tag_or_revision: str  # immutable commit hash or internal build tag; never ':latest'
    format_family: str  # "MLX" or "GGUF"
    q_mode: str  # e.g., "affine", "k-quant", "mxfp4"
    q_bits: int
    q_group_size: Optional[int]
    quantiser_version: str
    licence_id: str
    osi_approved: bool
    artifacts: Tuple[ManifestArtifact, ...]
    env_flags: Dict[str, str] = field(default_factory=dict)
    runtime_settings: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GovernancePolicy:
    """Organisational policy governing model supply chain and offline workstation posture."""

    org_name: str
    require_osi_only: bool = False
    allow_custom_internal: bool = True
    require_pinned_license_file: bool = True
    require_imatrix_for_iq_quants: bool = True
    max_parallel_slots_laptop: int = 1
    forbid_cloud_flags: bool = True


@dataclass(frozen=True)
class SocketSnapshot:
    """Observed listening socket on the workstation (equivalent to lsof / ss output)."""

    process_name: str
    bind_address: str
    port: int
    protocol: str = "TCP"


@dataclass(frozen=True)
class FirewallRule:
    """Host firewall rule entry (pf / nftables / Windows Defender Firewall)."""

    direction: str  # "outbound" or "inbound"
    action: str  # "allow" or "block"
    interface_or_cidr: str
    description: str


@dataclass(frozen=True)
class EgressProbeEvent:
    """Packet or DNS attempt observed during an offline egress verification run."""

    timestamp_s: float
    process_name: str
    dest_ip: str
    dest_port: int
    protocol: str  # "TCP", "UDP", "DNS"
    blocked_by_firewall: bool


@dataclass(frozen=True)
class GovernanceVerdict:
    """Pass/fail result with exact machine-readable findings."""

    passed: bool
    checks_passed: Tuple[str, ...]
    findings: Tuple[str, ...]
    manifest_digest: Optional[str] = None


@dataclass(frozen=True)
class FrameworkGateReport:
    """Unified Frameworks 1–5 decision summary for a workstation deployment."""

    arch_id: str
    model_id: str
    framework_1_triage: str
    framework_2_mode: str
    framework_3_sovereignty: str
    framework_4_supply_chain: str
    framework_5_sizing: str
    overall_decision: str  # "APPROVE", "CONDITIONAL", "BLOCK"
    blockers: Tuple[str, ...]


def compute_manifest_digest(manifest: ModelManifest) -> str:
    """Deterministic SHA-256 fingerprint over all pinned manifest fields and artifacts."""
    canonical = {
        "model_id": manifest.model_id,
        "tag_or_revision": manifest.tag_or_revision,
        "format_family": manifest.format_family,
        "q_mode": manifest.q_mode,
        "q_bits": manifest.q_bits,
        "q_group_size": manifest.q_group_size,
        "quantiser_version": manifest.quantiser_version,
        "licence_id": manifest.licence_id,
        "osi_approved": manifest.osi_approved,
        "artifacts": sorted(
            [
                {
                    "role": a.role,
                    "relative_path": a.relative_path,
                    "size_bytes": a.size_bytes,
                    "sha256": a.sha256,
                }
                for a in manifest.artifacts
            ],
            key=lambda x: (x["role"], x["relative_path"]),
        ),
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return compute_sha256_bytes(payload)


def validate_manifest(
    manifest: ModelManifest,
    policy: GovernancePolicy,
    is_laptop: bool = True,
) -> GovernanceVerdict:
    """Validate cryptographic pinning, licence compliance, and offline runtime flags."""
    passed: List[str] = []
    findings: List[str] = []

    # 1. Revision pinning (reject mutable tags like ':latest' or 'main')
    lower_tag = manifest.tag_or_revision.strip().lower()
    if not lower_tag or lower_tag.endswith(":latest") or lower_tag in ("latest", "main", "master"):
        findings.append(
            f"Mutable revision '{manifest.tag_or_revision}' forbidden; pin an immutable commit or build tag."
        )
    else:
        passed.append("immutable_revision_pinned")

    # 2. Required artifact roles and valid SHA-256 digests
    roles_present = {a.role for a in manifest.artifacts}
    required_roles = set(REQUIRED_ARTIFACT_ROLES)
    if not policy.require_pinned_license_file:
        required_roles.discard("license_file")
    missing_roles = sorted(required_roles - roles_present)
    if missing_roles:
        findings.append(f"Missing required pinned artifacts: {', '.join(missing_roles)}.")
    else:
        passed.append("required_artifacts_present")

    bad_hashes = [
        f"{a.role}({a.relative_path})"
        for a in manifest.artifacts
        if not HEX64_RE.match(a.sha256) or a.size_bytes <= 0
    ]
    if bad_hashes:
        findings.append(f"Invalid SHA-256 digest or non-positive size on: {', '.join(bad_hashes)}.")
    else:
        passed.append("all_artifact_sha256_valid")

    # 3. Quantisation recipe completeness (prevent silent g32 vs g64 drift)
    if manifest.format_family == "MLX" and manifest.q_group_size is None:
        findings.append("MLX quantised manifest must explicitly pin q_group_size (e.g. 64 or 32).")
    else:
        passed.append("quantisation_recipe_pinned")

    if policy.require_imatrix_for_iq_quants and "iq" in manifest.q_mode.lower():
        if "imatrix" not in roles_present:
            findings.append("Importance-matrix quantisation (IQ*) requires pinned 'imatrix' artifact hash.")
        else:
            passed.append("imatrix_pinned")

    # 4. Licence gate
    if policy.require_osi_only and not manifest.osi_approved:
        findings.append(
            f"Policy '{policy.org_name}' requires OSI-approved licences only; "
            f"'{manifest.licence_id}' is non-OSI."
        )
    elif not manifest.osi_approved and not policy.allow_custom_internal:
        findings.append(f"Custom licence '{manifest.licence_id}' blocked by policy '{policy.org_name}'.")
    else:
        passed.append("licence_gate_cleared")

    # 5. Offline environment flags and telemetry suppression
    if policy.forbid_cloud_flags:
        required_env = {
            "HF_HUB_OFFLINE": "1",
            "OLLAMA_NO_CLOUD": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        missing_env = [
            f"{k}={v}"
            for k, v in required_env.items()
            if manifest.env_flags.get(k) != v
        ]
        if missing_env:
            findings.append(f"Missing mandatory offline env flags: {', '.join(missing_env)}.")
        else:
            passed.append("offline_env_flags_set")

        if manifest.runtime_settings.get("streamlit_gather_usage_stats", "false").lower() != "false":
            findings.append("streamlit_gather_usage_stats must be explicitly 'false'.")
        else:
            passed.append("telemetry_disabled")

        if manifest.runtime_settings.get("upload_repo", "").strip():
            findings.append("Non-empty upload_repo forbidden on offline workstation.")

    # 6. Laptop parallel slot guard (prevents Rohan Desai's OLLAMA_NUM_PARALLEL=2 swap incident)
    if is_laptop:
        try:
            slots = int(manifest.runtime_settings.get("num_parallel", "1"))
        except ValueError:
            slots = 99
        if slots > policy.max_parallel_slots_laptop:
            findings.append(
                f"num_parallel={slots} exceeds laptop policy cap ({policy.max_parallel_slots_laptop}); "
                "parallel slots multiply KV cache and trigger swap-thrash."
            )
        else:
            passed.append("laptop_parallel_slot_cap_ok")

    digest = compute_manifest_digest(manifest)
    return GovernanceVerdict(
        passed=len(findings) == 0,
        checks_passed=tuple(passed),
        findings=tuple(findings),
        manifest_digest=digest,
    )


def verify_zero_egress(
    sockets: Iterable[SocketSnapshot],
    firewall_rules: Iterable[FirewallRule],
    probe_events: Iterable[EgressProbeEvent],
) -> GovernanceVerdict:
    """Verify loopback-only binding, default-deny outbound firewall, and zero egress attempts."""
    passed: List[str] = []
    findings: List[str] = []

    socket_list = list(sockets)
    if not socket_list:
        findings.append("No listening local runtime sockets recorded; cannot verify bind posture.")
    else:
        non_loopback = [
            f"{s.process_name}@{s.bind_address}:{s.port}"
            for s in socket_list
            if s.bind_address not in LOOPBACK_HOSTS
        ]
        if non_loopback:
            findings.append(
                "Non-loopback listener detected (violates zero-sharing laptop rule): "
                + ", ".join(non_loopback)
            )
        else:
            passed.append("all_listeners_loopback_only")

    rules = list(firewall_rules)
    has_default_deny_outbound = any(
        r.direction == "outbound"
        and r.action == "block"
        and r.interface_or_cidr in ("any", "0.0.0.0/0", "::/0")
        for r in rules
    )
    has_loopback_allow = any(
        r.direction == "outbound"
        and r.action == "allow"
        and r.interface_or_cidr in ("lo0", "lo", "127.0.0.0/8", "::1/128")
        for r in rules
    )
    if not has_default_deny_outbound:
        findings.append("Host firewall lacks a default-deny outbound rule (0.0.0.0/0 or any).")
    else:
        passed.append("firewall_default_deny_outbound")

    if not has_loopback_allow:
        findings.append("Host firewall lacks an explicit loopback allow rule for local IPC.")
    else:
        passed.append("firewall_loopback_allowed")

    # Under Chapter 4's egress proof (and Aldermoor's strict rule), ANY non-loopback attempt
    # — even if blocked by the firewall — is a finding because it indicates unconfigured telemetry
    # or an unpinned hub lookup.
    outbound_attempts = [
        e for e in probe_events if e.dest_ip not in LOOPBACK_HOSTS
    ]
    if outbound_attempts:
        for evt in outbound_attempts:
            state = "blocked" if evt.blocked_by_firewall else "ESCAPED"
            findings.append(
                f"Outbound {evt.protocol} attempt by '{evt.process_name}' to "
                f"{evt.dest_ip}:{evt.dest_port} ({state})."
            )
    else:
        passed.append("zero_outbound_egress_attempts")

    return GovernanceVerdict(
        passed=len(findings) == 0,
        checks_passed=tuple(passed),
        findings=tuple(findings),
    )


def evaluate_frameworks_1_to_5(
    hw: HardwareProfile,
    residency: ResidencyReport,
    manifest_verdict: GovernanceVerdict,
    egress_verdict: GovernanceVerdict,
    requires_offline_privacy: bool = True,
) -> FrameworkGateReport:
    """Synthesise Frameworks 1–5 into a single go/no-go workstation gate verdict."""
    blockers: List[str] = []

    fw1 = "PASS (high-sensitivity interactive developer workload suited to local Mode 1)"
    fw2 = (
        f"PASS (Mode 1 Private Workstation — Ref Arch {hw.ref_arch_number})"
        if requires_offline_privacy
        else "CONDITIONAL (check serverless Mode 2 economics if data is non-sensitive)"
    )

    if egress_verdict.passed:
        fw3 = "PASS (loopback-only, default-deny outbound, 0 egress attempts)"
    else:
        fw3 = f"BLOCK ({len(egress_verdict.findings)} egress/bind finding(s))"
        blockers.extend(egress_verdict.findings)

    if manifest_verdict.passed:
        fw4 = f"PASS (pinned digest {manifest_verdict.manifest_digest[:12]})"
    else:
        fw4 = f"BLOCK ({len(manifest_verdict.findings)} manifest/licence finding(s))"
        blockers.extend(manifest_verdict.findings)

    if residency.status == "SAFE":
        fw5 = f"PASS ({residency.total_ai_gib:.2f}/{residency.usable_ai_memory_gib:.2f} GiB, SAFE)"
    elif residency.status == "TIGHT":
        fw5 = f"CONDITIONAL ({residency.total_ai_gib:.2f}/{residency.usable_ai_memory_gib:.2f} GiB, TIGHT)"
    else:
        fw5 = f"BLOCK ({residency.status}: {residency.total_ai_gib:.2f}/{residency.usable_ai_memory_gib:.2f} GiB)"
        blockers.append(residency.recommendation)

    if blockers:
        overall = "BLOCK"
    elif "CONDITIONAL" in fw2 or "CONDITIONAL" in fw5:
        overall = "CONDITIONAL"
    else:
        overall = "APPROVE"

    return FrameworkGateReport(
        arch_id=hw.arch_id,
        model_id=manifest_verdict.manifest_digest[:12] if manifest_verdict.manifest_digest else "unknown",
        framework_1_triage=fw1,
        framework_2_mode=fw2,
        framework_3_sovereignty=fw3,
        framework_4_supply_chain=fw4,
        framework_5_sizing=fw5,
        overall_decision=overall,
        blockers=tuple(blockers),
    )


def _synth_hash(label: str) -> str:
    return compute_sha256_bytes(f"shlh-ch104-synthetic-pin::{label}".encode("utf-8"))


def build_reference_manifests() -> Dict[str, ModelManifest]:
    """Build synthetic pinned manifests for the capstone workstation reference portfolio."""
    common_env = {
        "HF_HUB_OFFLINE": "1",
        "OLLAMA_NO_CLOUD": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    common_rt = {
        "streamlit_gather_usage_stats": "false",
        "num_parallel": "1",
        "bind_address": "127.0.0.1",
    }

    def _make_artifacts(prefix: str, weight_bytes: int, include_imatrix: bool = False) -> Tuple[ManifestArtifact, ...]:
        items = [
            ManifestArtifact("weights", f"{prefix}/model.safetensors", weight_bytes, _synth_hash(f"{prefix}:w")),
            ManifestArtifact("tokenizer_json", f"{prefix}/tokenizer.json", 11_420_000, _synth_hash(f"{prefix}:tok")),
            ManifestArtifact("tokenizer_config", f"{prefix}/tokenizer_config.json", 4_812, _synth_hash(f"{prefix}:tcfg")),
            ManifestArtifact("chat_template", f"{prefix}/chat_template.jinja", 2_390, _synth_hash(f"{prefix}:tmpl")),
            ManifestArtifact("generation_config", f"{prefix}/generation_config.json", 512, _synth_hash(f"{prefix}:gcfg")),
            ManifestArtifact("license_file", f"{prefix}/LICENSE", 11_357, _synth_hash(f"{prefix}:lic")),
        ]
        if include_imatrix:
            items.append(
                ManifestArtifact("imatrix", f"{prefix}/imatrix.dat", 14_200_000, _synth_hash(f"{prefix}:imat"))
            )
        return tuple(items)

    return {
        "qwen3_6_35b_a3b_q4_g64": ModelManifest(
            model_id="qwen3_6_35b_a3b_q4_g64",
            tag_or_revision="saffron-build-2026-12-15-c9a41b",
            format_family="MLX",
            q_mode="affine",
            q_bits=4,
            q_group_size=64,
            quantiser_version="mlx-lm==0.24.2",
            licence_id="Apache-2.0",
            osi_approved=True,
            artifacts=_make_artifacts("qwen3_6_35b_a3b_mlx_4bit_g64", 19_690_000_000),
            env_flags=dict(common_env),
            runtime_settings=dict(common_rt),
        ),
        "gemma4_26b_a4b_q4_g64": ModelManifest(
            model_id="gemma4_26b_a4b_q4_g64",
            tag_or_revision="saffron-build-2026-11-28-4f82e0",
            format_family="MLX",
            q_mode="affine",
            q_bits=4,
            q_group_size=64,
            quantiser_version="mlx-lm==0.24.2",
            licence_id="Gemma-Terms",
            osi_approved=False,
            artifacts=_make_artifacts("gemma4_26b_a4b_mlx_4bit_g64", 15_200_000_000),
            env_flags=dict(common_env),
            runtime_settings=dict(common_rt),
        ),
        "qwen3_8b_q4": ModelManifest(
            model_id="qwen3_8b_q4",
            tag_or_revision="nilgiri-build-2026-12-10-81de3a",
            format_family="GGUF",
            q_mode="k-quant",
            q_bits=4,
            q_group_size=32,
            quantiser_version="llama.cpp-b4812",
            licence_id="Apache-2.0",
            osi_approved=True,
            artifacts=_make_artifacts("qwen3_8b_q4_k_m", 4_950_000_000),
            env_flags=dict(common_env),
            runtime_settings=dict(common_rt),
        ),
    }
