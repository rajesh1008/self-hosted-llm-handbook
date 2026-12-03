"""Air-gapped mirror transfer bundle builder, Merkle/SHA-256 verifier, and pre-mount gate.

Implements Aldermoor Health Data GmbH's verified provenance workflow:
  1. Build an immutable one-way transfer manifest covering every weight shard,
     tokenizer/chat-template config, generation_config.json, and LICENSE file.
  2. Compute per-file SHA-256 digests and a deterministic binary SHA-256 Merkle root.
  3. Sign and verify the manifest envelope (Tier T0 HMAC-SHA256 stand-in for Cosign/HSM Ed25519).
  4. Enforce strict air-gap admission before kubelet mount:
       - Cryptographic Merkle + per-file SHA-256 match (zero tampered/missing/shadow files)
       - Strict OSI-approved licence enforcement (Aldermoor change-board rule)
       - Mandatory offline runtime environment variables (HF_HUB_OFFLINE=1, etc.)
       - Zero outbound public hub hostnames or remote repo resolution
  5. Compute physical transfer shuttle / optical data-diode logistics time.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from shlh.weightlog.coldstart import gbps_to_gbps_bytes


OSI_APPROVED_LICENCES: frozenset[str] = frozenset({
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "MPL-2.0",
})

REQUIRED_OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "OLLAMA_NO_CLOUD": "1",
}

FORBIDDEN_HUB_HOSTS: tuple[str, ...] = (
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "hf.co",
    "registry.ollama.ai",
    "ollama.com",
    "pypi.org",
    "files.pythonhosted.org",
    "ghcr.io",
    "docker.io",
)

REQUIRED_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "LICENSE",
)


@dataclass(frozen=True)
class ArtefactEntry:
    """One pinned file inside an air-gapped model transfer bundle."""

    relative_path: str
    size_bytes: int
    sha256: str
    role: str  # 'weight_shard', 'config', 'tokenizer', 'licence', 'chat_template', 'other'


@dataclass(frozen=True)
class MirrorManifest:
    """Signed air-gapped transfer bundle manifest."""

    schema_version: str
    bundle_id: str
    model_name: str
    licence_spdx: str
    source_commit_sha: str
    created_utc: str
    key_id: str
    total_size_bytes: int
    file_count: int
    merkle_root: str
    entries: tuple[ArtefactEntry, ...]
    signature_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "model_name": self.model_name,
            "licence_spdx": self.licence_spdx,
            "source_commit_sha": self.source_commit_sha,
            "created_utc": self.created_utc,
            "key_id": self.key_id,
            "total_size_bytes": self.total_size_bytes,
            "file_count": self.file_count,
            "merkle_root": self.merkle_root,
            "entries": [asdict(e) for e in self.entries],
            "signature_hex": self.signature_hex,
        }


@dataclass(frozen=True)
class MountClearanceReport:
    """Result of pre-kubelet-mount air-gap provenance and offline-policy verification."""

    bundle_id: str
    verdict: str                    # 'ALLOW_MOUNT' or 'DENY_MOUNT'
    signature_valid: bool
    merkle_root_valid: bool
    all_files_verified: bool
    no_shadow_files: bool
    required_metadata_present: bool
    osi_licence_valid: bool
    offline_env_valid: bool
    zero_outbound_hub_valid: bool
    verified_files: int
    total_bytes_verified: int
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    """Stream-hash a file on disk using SHA-256 and return (hex_digest, size_bytes)."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def classify_artefact_role(rel_path: str) -> str:
    """Assign a governance role to each file in a model mirror directory."""
    name = Path(rel_path).name
    if name.endswith(".safetensors") or name.endswith(".gguf") or name.endswith(".bin"):
        return "weight_shard"
    if name == "LICENSE" or name.startswith("LICENSE."):
        return "licence"
    if "tokenizer" in name:
        return "tokenizer"
    if "template" in name or name.endswith(".jinja"):
        return "chat_template"
    if name.endswith(".json"):
        return "config"
    return "other"


def compute_merkle_root(entries: list[ArtefactEntry] | tuple[ArtefactEntry, ...]) -> str:
    """Compute a deterministic domain-separated binary SHA-256 Merkle root over sorted entries."""
    if not entries:
        raise ValueError("Cannot compute Merkle root over empty artefact list")

    sorted_entries = sorted(entries, key=lambda e: e.relative_path)
    level: list[bytes] = []
    for e in sorted_entries:
        leaf_payload = f"leaf:v1:{e.relative_path}:{e.size_bytes}:{e.sha256}".encode("utf-8")
        level.append(hashlib.sha256(leaf_payload).digest())

    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            node_payload = b"node:v1:" + left + right
            next_level.append(hashlib.sha256(node_payload).digest())
        level = next_level

    return level[0].hex()


def _canonical_signing_payload(
    schema_version: str,
    bundle_id: str,
    model_name: str,
    licence_spdx: str,
    source_commit_sha: str,
    created_utc: str,
    key_id: str,
    total_size_bytes: int,
    file_count: int,
    merkle_root: str,
) -> bytes:
    payload = {
        "schema_version": schema_version,
        "bundle_id": bundle_id,
        "model_name": model_name,
        "licence_spdx": licence_spdx,
        "source_commit_sha": source_commit_sha,
        "created_utc": created_utc,
        "key_id": key_id,
        "total_size_bytes": total_size_bytes,
        "file_count": file_count,
        "merkle_root": merkle_root,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_manifest_payload(payload: bytes, signing_secret: bytes) -> str:
    """Produce detached HMAC-SHA256 signature hex (Tier T0 stand-in for Cosign/HSM Ed25519)."""
    return hmac.new(signing_secret, payload, hashlib.sha256).hexdigest()


def build_signed_mirror_manifest(
    bundle_dir: Path,
    bundle_id: str,
    model_name: str,
    licence_spdx: str,
    source_commit_sha: str,
    signing_secret: bytes,
    key_id: str = "aldermoor-airgap-root-2026",
    created_utc: str = "2026-12-01T08:00:00Z",
) -> MirrorManifest:
    """Scan a staged mirror directory, hash every file, build its Merkle root, and sign it."""
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory does not exist: {bundle_dir}")

    entries: list[ArtefactEntry] = []
    for file_path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(bundle_dir).as_posix()
        if rel == "mirror_manifest.json":
            continue
        digest, size_b = sha256_file(file_path)
        entries.append(
            ArtefactEntry(
                relative_path=rel,
                size_bytes=size_b,
                sha256=digest,
                role=classify_artefact_role(rel),
            )
        )

    if not entries:
        raise ValueError(f"No artefacts found in {bundle_dir}")

    total_bytes = sum(e.size_bytes for e in entries)
    merkle_root = compute_merkle_root(entries)
    schema_version = "shlh.airgap.manifest.v1"
    signing_payload = _canonical_signing_payload(
        schema_version=schema_version,
        bundle_id=bundle_id,
        model_name=model_name,
        licence_spdx=licence_spdx,
        source_commit_sha=source_commit_sha,
        created_utc=created_utc,
        key_id=key_id,
        total_size_bytes=total_bytes,
        file_count=len(entries),
        merkle_root=merkle_root,
    )
    sig_hex = sign_manifest_payload(signing_payload, signing_secret)

    return MirrorManifest(
        schema_version=schema_version,
        bundle_id=bundle_id,
        model_name=model_name,
        licence_spdx=licence_spdx,
        source_commit_sha=source_commit_sha,
        created_utc=created_utc,
        key_id=key_id,
        total_size_bytes=total_bytes,
        file_count=len(entries),
        merkle_root=merkle_root,
        entries=tuple(entries),
        signature_hex=sig_hex,
    )


def verify_bundle_before_mount(
    bundle_dir: Path,
    manifest: MirrorManifest,
    trusted_signing_secret: bytes,
    runtime_env: dict[str, str],
    model_mount_arg: str,
    egress_allowed_hosts: list[str] | tuple[str, ...] = (),
    require_osi_licence: bool = True,
) -> MountClearanceReport:
    """Fail-closed pre-mount verification gate executed before kubelet exposes weights to a serving pod."""
    violations: list[str] = []

    # 1. Verify detached manifest signature
    expected_payload = _canonical_signing_payload(
        schema_version=manifest.schema_version,
        bundle_id=manifest.bundle_id,
        model_name=manifest.model_name,
        licence_spdx=manifest.licence_spdx,
        source_commit_sha=manifest.source_commit_sha,
        created_utc=manifest.created_utc,
        key_id=manifest.key_id,
        total_size_bytes=manifest.total_size_bytes,
        file_count=manifest.file_count,
        merkle_root=manifest.merkle_root,
    )
    expected_sig = sign_manifest_payload(expected_payload, trusted_signing_secret)
    signature_valid = hmac.compare_digest(expected_sig, manifest.signature_hex)
    if not signature_valid:
        violations.append("SIGNATURE_INVALID: detached manifest signature mismatch")

    # 2. Recompute Merkle root from manifest entries and check on-disk files
    disk_files = {
        p.relative_to(bundle_dir).as_posix(): p
        for p in sorted(bundle_dir.rglob("*"))
        if p.is_file() and p.relative_to(bundle_dir).as_posix() != "mirror_manifest.json"
    }
    manifest_paths = {e.relative_path for e in manifest.entries}
    shadow_files = sorted(set(disk_files.keys()) - manifest_paths)
    no_shadow_files = len(shadow_files) == 0
    if not no_shadow_files:
        violations.append(f"SHADOW_FILES_DETECTED: unmanifested files present: {shadow_files}")

    recomputed_entries: list[ArtefactEntry] = []
    verified_files = 0
    total_bytes_verified = 0
    all_files_verified = True

    for entry in manifest.entries:
        fpath = disk_files.get(entry.relative_path)
        if fpath is None:
            all_files_verified = False
            violations.append(f"MISSING_FILE: {entry.relative_path}")
            continue
        actual_sha, actual_size = sha256_file(fpath)
        recomputed_entries.append(
            ArtefactEntry(
                relative_path=entry.relative_path,
                size_bytes=actual_size,
                sha256=actual_sha,
                role=entry.role,
            )
        )
        if actual_size != entry.size_bytes or actual_sha != entry.sha256:
            all_files_verified = False
            violations.append(
                f"HASH_MISMATCH: {entry.relative_path} expected {entry.sha256[:12]}.. ({entry.size_bytes} B), "
                f"got {actual_sha[:12]}.. ({actual_size} B)"
            )
        else:
            verified_files += 1
            total_bytes_verified += actual_size

    merkle_root_valid = False
    if recomputed_entries and len(recomputed_entries) == len(manifest.entries):
        actual_root = compute_merkle_root(recomputed_entries)
        merkle_root_valid = hmac.compare_digest(actual_root, manifest.merkle_root)
    if not merkle_root_valid:
        violations.append("MERKLE_ROOT_MISMATCH: on-disk tree does not match signed Merkle root")

    # 3. Required metadata & licence file presence
    present_names = {Path(e.relative_path).name for e in manifest.entries}
    missing_meta = [f for f in REQUIRED_METADATA_FILES if f not in present_names]
    required_metadata_present = len(missing_meta) == 0
    if not required_metadata_present:
        violations.append(f"REQUIRED_METADATA_MISSING: {missing_meta}")

    # 4. OSI-only licence enforcement (Aldermoor strict air-gap rule)
    osi_licence_valid = (not require_osi_licence) or (manifest.licence_spdx in OSI_APPROVED_LICENCES)
    if not osi_licence_valid:
        violations.append(
            f"NON_OSI_LICENCE_REJECTED: '{manifest.licence_spdx}' is not in OSI allowlist {sorted(OSI_APPROVED_LICENCES)}"
        )

    # 5. Mandatory offline runtime environment variables
    offline_env_valid = True
    for var, req_val in REQUIRED_OFFLINE_ENV.items():
        if runtime_env.get(var) != req_val:
            offline_env_valid = False
            violations.append(f"OFFLINE_ENV_MISSING_OR_WRONG: {var} must be '{req_val}'")

    # 6. Zero outbound hub resolution & local absolute mount check
    zero_outbound_hub_valid = True
    if not model_mount_arg.startswith("/"):
        zero_outbound_hub_valid = False
        violations.append(
            f"NON_LOCAL_MODEL_REF: '{model_mount_arg}' must be an absolute local mount path, not a Hub repo ID"
        )
    for host in egress_allowed_hosts:
        h_low = host.lower().strip()
        if any(bad in h_low for bad in FORBIDDEN_HUB_HOSTS):
            zero_outbound_hub_valid = False
            violations.append(f"FORBIDDEN_EGRESS_HOST: '{host}' violates air-gap zero-hub policy")

    verdict = "ALLOW_MOUNT" if len(violations) == 0 else "DENY_MOUNT"
    return MountClearanceReport(
        bundle_id=manifest.bundle_id,
        verdict=verdict,
        signature_valid=signature_valid,
        merkle_root_valid=merkle_root_valid,
        all_files_verified=all_files_verified,
        no_shadow_files=no_shadow_files,
        required_metadata_present=required_metadata_present,
        osi_licence_valid=osi_licence_valid,
        offline_env_valid=offline_env_valid,
        zero_outbound_hub_valid=zero_outbound_hub_valid,
        verified_files=verified_files,
        total_bytes_verified=total_bytes_verified,
        violations=tuple(violations),
    )


def estimate_airgap_transfer_window(
    weight_gb: float,
    engine_image_tar_gb: float = 12.0,
    wheelhouse_gb: float = 0.25,
    transfer_medium: str = "optical_diode_10g",
    sha256_hash_rate_gb_s: float = 1.8,
) -> dict[str, Any]:
    """Compute end-to-end one-way air-gap bundle transfer and verification time.

    Includes: staging export + SHA-256/Merkle signing + physical/diode transfer +
    inside-zone SHA-256 verification + MinIO/OCI mirror ingest.
    """
    total_gb = weight_gb + engine_image_tar_gb + wheelhouse_gb
    if transfer_medium == "optical_diode_10g":
        # 10 Gbps UDP optical diode with 85% forward-error-correction payload efficiency
        eff_gb_s = gbps_to_gbps_bytes(10.0) * 0.85
        handling_overhead_s = 120.0
    elif transfer_medium == "nvme_shuttle_sled":
        # Encrypted NVMe-over-USB4/Thunderbolt shuttle: write outside + physical walk + read inside
        # Write at 2.5 GB/s, physical carry 300 s, read inside at 2.5 GB/s -> effective 1.25 GB/s
        eff_gb_s = 1.25
        handling_overhead_s = 300.0
    else:
        raise ValueError(f"Unknown transfer_medium: {transfer_medium}")

    t_sign_outside_s = total_gb / sha256_hash_rate_gb_s
    t_transfer_s = total_gb / eff_gb_s + handling_overhead_s
    t_verify_inside_s = total_gb / sha256_hash_rate_gb_s
    t_mirror_ingest_s = total_gb / 3.0  # Local MinIO/OCI mirror write at 3.0 GB/s
    total_s = t_sign_outside_s + t_transfer_s + t_verify_inside_s + t_mirror_ingest_s

    return {
        "transfer_medium": transfer_medium,
        "total_bundle_gb": round(total_gb, 3),
        "effective_transfer_gb_s": round(eff_gb_s, 4),
        "t_sign_outside_s": round(t_sign_outside_s, 2),
        "t_transfer_s": round(t_transfer_s, 2),
        "t_verify_inside_s": round(t_verify_inside_s, 2),
        "t_mirror_ingest_s": round(t_mirror_ingest_s, 2),
        "total_window_s": round(total_s, 2),
        "total_window_min": round(total_s / 60.0, 2),
    }
