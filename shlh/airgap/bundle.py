"""Air-Gapped Model & Code Transfer Protocol and Quarantine Cryptographic Verifier.

Implements the 7-gate transfer protocol designed for Aldermoor Health Data GmbH's
Leipzig 8x H100 air-gapped segment:
  Gate 1: Canonical SHA-256 manifest integrity & no unlisted shadow artefacts
  Gate 2: Dual-custodian Ed25519 sign-off (two distinct authorised custodians)
  Gate 3: Cosign-style OCI image digest pinning (@sha256:...) and signature check
  Gate 4: Safetensors-only enforcement & binary anti-pickle/deserialisation gate
  Gate 5: OSI-approved licence gate + pinned LICENSE + pinned tokeniser/config suite
  Gate 6: Offline SBOM & CVE vulnerability gate (including CVE DB staleness limit)
  Gate 7: Runtime offline/telemetry lock compliance check
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Sequence
import zipfile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from shlh.airgap.netpol import verify_offline_environment


# Strict OSI-approved licence identifiers accepted by Aldermoor's change board
OSI_APPROVED_LICENCES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "MPL-2.0",
        "ISC",
    }
)

# Mandatory model companion files required by Aldermoor change-board rules (Ch 6 & Ch 7)
REQUIRED_MODEL_COMPANION_FILES: frozenset[str] = frozenset(
    {
        "LICENSE",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    }
)

ALLOWED_SAFETENSORS_DTYPES: frozenset[str] = frozenset(
    {
        "BOOL",
        "U8",
        "I8",
        "F8_E5M2",
        "F8_E4M3",
        "I16",
        "U16",
        "F16",
        "BF16",
        "I32",
        "U32",
        "F32",
        "F64",
        "I64",
        "U64",
    }
)

DTYPE_BYTE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# Forbidden legacy/pickle weight file extensions
FORBIDDEN_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".joblib"}
)

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB anti-DoS ceiling


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 64 KiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON serialisation for hashing and Ed25519 signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def derive_deterministic_ed25519_keypair(seed_label: str) -> tuple[Ed25519PrivateKey, str]:
    """Derive a reproducible Ed25519 keypair from a deterministic seed label (T0 lab use)."""
    seed_bytes = hashlib.sha256(seed_label.encode("utf-8")).digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed_bytes)
    pub_hex = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    return priv, pub_hex


def sign_bytes_ed25519(private_key: Ed25519PrivateKey, data: bytes) -> str:
    """Sign raw bytes with Ed25519 and return hex signature."""
    return private_key.sign(data).hex()


def verify_signature_ed25519(public_key_hex: str, signature_hex: str, data: bytes) -> bool:
    """Verify an Ed25519 hex signature against a raw hex public key."""
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        pub.verify(bytes.fromhex(signature_hex), data)
        return True
    except (ValueError, InvalidSignature):
        return False


def create_valid_safetensors_file(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a spec-compliant binary .safetensors file (used in tests and T0 lab)."""
    header_obj: dict[str, Any] = {"__metadata__": {"format": "pt", "producer": "shlh.airgap"}}
    payload_parts: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        if dtype not in DTYPE_BYTE_SIZES:
            raise ValueError(f"Unsupported dtype {dtype}")
        expected_len = DTYPE_BYTE_SIZES[dtype]
        for dim in shape:
            expected_len *= dim
        if len(raw) != expected_len:
            raise ValueError(f"Tensor {name} byte length {len(raw)} != expected {expected_len}")
        header_obj[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload_parts.append(raw)

    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for part in payload_parts:
            fh.write(part)


@dataclass(frozen=True)
class BinarySafetyVerdict:
    """Outcome of inspecting a file for pickle/deserialisation risk or safetensors validity."""

    rel_path: str
    passed: bool
    reason: str
    tensor_count: int = 0


def validate_safetensors_binary(path: Path, max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES) -> BinarySafetyVerdict:
    """Strictly validate a .safetensors file binary structure without loading weights.

    Checks:
    1. Rejects pickle protocol headers (\x80\x02..\x80\x05) or ZIP containers (PK\x03\x04).
    2. Reads 8-byte little-endian header length N; enforces 2 <= N <= max_header_bytes and 8 + N <= file_size.
    3. Parses header as strict UTF-8 JSON object.
    4. Verifies every tensor's dtype, shape, exact byte-size consistency, non-overlapping bounds,
       and total data span fitting inside (file_size - 8 - N).
    """
    file_size = path.stat().st_size
    if file_size < 10:
        return BinarySafetyVerdict(path.name, False, "File too small to be valid safetensors.")

    with path.open("rb") as fh:
        prefix = fh.read(8)
        if prefix[:2] in (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
            return BinarySafetyVerdict(
                path.name, False, "Spoofed safetensors file starts with Python pickle magic bytes."
            )
        if prefix[:4] == b"PK\x03\x04":
            return BinarySafetyVerdict(
                path.name, False, "Spoofed safetensors file is a ZIP archive (likely legacy PyTorch pickle)."
            )

        (header_len,) = struct.unpack("<Q", prefix)
        if header_len < 2 or header_len > max_header_bytes:
            return BinarySafetyVerdict(
                path.name,
                False,
                f"Invalid safetensors header length {header_len} (ceiling {max_header_bytes}).",
            )
        if 8 + header_len > file_size:
            return BinarySafetyVerdict(
                path.name,
                False,
                f"Truncated safetensors file: header end {8 + header_len} exceeds size {file_size}.",
            )

        raw_header = fh.read(header_len)

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return BinarySafetyVerdict(path.name, False, f"Malformed safetensors JSON header: {exc}")

    if not isinstance(header, dict):
        return BinarySafetyVerdict(path.name, False, "Safetensors header must be a JSON object.")

    data_region_len = file_size - 8 - header_len
    intervals: list[tuple[int, int, str]] = []
    tensor_count = 0

    for key, meta in header.items():
        if key == "__metadata__":
            if not isinstance(meta, dict):
                return BinarySafetyVerdict(path.name, False, "__metadata__ must be a JSON object.")
            continue
        if not isinstance(meta, dict):
            return BinarySafetyVerdict(path.name, False, f"Tensor entry '{key}' is not a dict.")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in ALLOWED_SAFETENSORS_DTYPES:
            return BinarySafetyVerdict(path.name, False, f"Unsupported dtype '{dtype}' in '{key}'.")
        if not isinstance(shape, list) or any((not isinstance(d, int) or d < 0) for d in shape):
            return BinarySafetyVerdict(path.name, False, f"Invalid shape {shape} in '{key}'.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) for x in offsets)
        ):
            return BinarySafetyVerdict(path.name, False, f"Invalid data_offsets in '{key}'.")
        start, end = offsets
        if start < 0 or end < start or end > data_region_len:
            return BinarySafetyVerdict(
                path.name,
                False,
                f"Out-of-bounds data_offsets [{start}, {end}] vs data region {data_region_len}.",
            )
        expected_bytes = DTYPE_BYTE_SIZES[dtype]
        for d in shape:
            expected_bytes *= d
        if (end - start) != expected_bytes:
            return BinarySafetyVerdict(
                path.name,
                False,
                f"Tensor '{key}' span {end - start} != dtype*shape {expected_bytes}.",
            )
        intervals.append((start, end, key))
        tensor_count += 1

    intervals.sort(key=lambda item: item[0])
    for idx in range(1, len(intervals)):
        prev_end = intervals[idx - 1][1]
        curr_start = intervals[idx][0]
        if curr_start < prev_end:
            return BinarySafetyVerdict(
                path.name,
                False,
                f"Overlapping tensor offsets between '{intervals[idx - 1][2]}' and '{intervals[idx][2]}'.",
            )

    return BinarySafetyVerdict(path.name, True, "Valid safetensors header and bounds.", tensor_count)


def inspect_artefact_safety(path: Path, rel_path: str) -> BinarySafetyVerdict:
    """Inspect any staged file to block pickle deserialisation and validate safetensors."""
    suffix = path.suffix.lower()
    if suffix in FORBIDDEN_WEIGHT_EXTENSIONS:
        return BinarySafetyVerdict(
            rel_path,
            False,
            f"Forbidden deserialisation-prone extension '{suffix}' blocked by safetensors-only gate.",
        )

    if suffix == ".safetensors":
        res = validate_safetensors_binary(path)
        return BinarySafetyVerdict(rel_path, res.passed, res.reason, res.tensor_count)

    # Even for non-weight files, block raw pickle magic or ZIP archives containing .pkl
    with path.open("rb") as fh:
        head = fh.read(8)
    if head[:2] in (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
        return BinarySafetyVerdict(
            rel_path, False, "Raw Python pickle protocol magic bytes detected in staged file."
        )
    if head[:4] == b"PK\x03\x04" and suffix not in (".whl",):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for member in zf.namelist():
                    if member.endswith(".pkl") or member.endswith(".pickle"):
                        return BinarySafetyVerdict(
                            rel_path,
                            False,
                            f"ZIP archive contains pickle payload '{member}'.",
                        )
        except zipfile.BadZipFile:
            return BinarySafetyVerdict(rel_path, False, "Corrupt ZIP archive detected.")

    return BinarySafetyVerdict(rel_path, True, "Static binary safety check passed.")


@dataclass(frozen=True)
class GateOutcome:
    """Result of one quarantine verification gate."""

    gate_id: str
    gate_name: str
    passed: bool
    details: str


@dataclass(frozen=True)
class QuarantineVerificationReport:
    """Aggregate report across all 7 Aldermoor quarantine gates."""

    bundle_id: str
    bundle_digest: str
    promoted: bool
    gates: tuple[GateOutcome, ...]
    failed_gates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "bundle_digest": self.bundle_digest,
            "promoted": self.promoted,
            "gates": [asdict(g) for g in self.gates],
            "failed_gates": list(self.failed_gates),
        }


def build_transfer_bundle(
    staging_dir: Path,
    bundle_id: str,
    model_name: str,
    model_licence: str,
    oci_images: Sequence[dict[str, str]],
    sbom_components: Sequence[dict[str, str]],
    offline_env: dict[str, str],
    custodian_signers: Sequence[tuple[str, Ed25519PrivateKey]],
    created_utc: str = "2026-12-03T08:00:00Z",
) -> dict[str, Any]:
    """Assemble a deterministic air-gapped transfer manifest with dual-custodian signatures."""
    artefacts: list[dict[str, Any]] = []
    for p in sorted(staging_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(staging_dir).as_posix()
        if rel == "manifest.json":
            continue
        artefacts.append(
            {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest_body = {
        "schema_version": "shlh.airgap_bundle.v1",
        "bundle_id": bundle_id,
        "created_utc": created_utc,
        "model_name": model_name,
        "model_licence": model_licence,
        "oci_images": list(oci_images),
        "sbom_components": list(sbom_components),
        "offline_env": dict(offline_env),
        "artefacts": artefacts,
    }
    body_bytes = canonical_json_bytes(manifest_body)
    bundle_digest = hashlib.sha256(body_bytes).hexdigest()

    signatures: list[dict[str, str]] = []
    for custodian_id, priv_key in custodian_signers:
        signatures.append(
            {
                "custodian_id": custodian_id,
                "algorithm": "Ed25519",
                "signature_hex": sign_bytes_ed25519(priv_key, body_bytes),
            }
        )

    envelope = {
        "manifest": manifest_body,
        "bundle_digest": bundle_digest,
        "custodian_signatures": signatures,
    }
    (staging_dir / "manifest.json").write_text(
        json.dumps(envelope, indent=2, sort_keys=True), encoding="utf-8"
    )
    return envelope


def verify_quarantine_bundle(
    staging_dir: Path,
    authorised_custodians: dict[str, str],
    cosign_public_key_hex: str,
    offline_cve_db: dict[str, Any],
    evaluation_utc: str = "2026-12-03T09:00:00Z",
    max_cve_db_age_days: int = 14,
    require_osi_licence: bool = True,
) -> QuarantineVerificationReport:
    """Execute all 7 sequential quarantine gates before enclave promotion."""
    manifest_path = staging_dir / "manifest.json"
    if not manifest_path.exists():
        gate = GateOutcome("G1", "Manifest Integrity", False, "manifest.json missing in staging dir.")
        return QuarantineVerificationReport("unknown", "", False, (gate,), ("G1",))

    envelope = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = envelope["manifest"]
    bundle_id = manifest.get("bundle_id", "unknown")
    body_bytes = canonical_json_bytes(manifest)
    recomputed_bundle_digest = hashlib.sha256(body_bytes).hexdigest()

    gates: list[GateOutcome] = []

    # --- Gate 1: Manifest SHA-256 integrity & no shadow files ---
    g1_errors: list[str] = []
    if recomputed_bundle_digest != envelope.get("bundle_digest"):
        g1_errors.append("bundle_digest does not match canonical manifest hash.")
    expected_paths: set[str] = set()
    for art in manifest.get("artefacts", []):
        rel = art["path"]
        expected_paths.add(rel)
        full = staging_dir / rel
        if not full.exists():
            g1_errors.append(f"Missing artefact '{rel}'.")
            continue
        actual_sha = sha256_file(full)
        if actual_sha != art["sha256"]:
            g1_errors.append(f"SHA-256 mismatch for '{rel}'.")
        if full.stat().st_size != art["size_bytes"]:
            g1_errors.append(f"Byte-size mismatch for '{rel}'.")

    actual_paths = {
        p.relative_to(staging_dir).as_posix()
        for p in staging_dir.rglob("*")
        if p.is_file() and p.relative_to(staging_dir).as_posix() != "manifest.json"
    }
    shadow_files = sorted(actual_paths - expected_paths)
    if shadow_files:
        g1_errors.append(f"Unlisted shadow files present in staging: {shadow_files}.")

    gates.append(
        GateOutcome(
            "G1",
            "Manifest Integrity & Shadow-File Check",
            len(g1_errors) == 0,
            "All artefact SHA-256 digests match with zero shadow files."
            if not g1_errors
            else " ".join(g1_errors),
        )
    )

    # --- Gate 2: Dual-custodian Ed25519 cryptographic sign-off ---
    valid_custodians: set[str] = set()
    g2_errors: list[str] = []
    for sig in envelope.get("custodian_signatures", []):
        cid = sig.get("custodian_id", "")
        sig_hex = sig.get("signature_hex", "")
        pub_hex = authorised_custodians.get(cid)
        if not pub_hex:
            g2_errors.append(f"Unauthorised custodian '{cid}'.")
            continue
        if verify_signature_ed25519(pub_hex, sig_hex, body_bytes):
            valid_custodians.add(cid)
        else:
            g2_errors.append(f"Invalid Ed25519 signature for custodian '{cid}'.")

    if len(valid_custodians) < 2:
        g2_errors.append(
            f"Dual-custodian rule requires >= 2 distinct valid signatures; found {len(valid_custodians)}."
        )
    gates.append(
        GateOutcome(
            "G2",
            "Dual-Custodian Ed25519 Sign-Off",
            len(valid_custodians) >= 2 and not g2_errors,
            f"Verified {len(valid_custodians)} distinct authorised custodians: {sorted(valid_custodians)}."
            if (len(valid_custodians) >= 2 and not g2_errors)
            else " ".join(g2_errors),
        )
    )

    # --- Gate 3: Cosign OCI digest pinning & signature check ---
    g3_errors: list[str] = []
    oci_images = manifest.get("oci_images", [])
    if not oci_images:
        g3_errors.append("No OCI runtime images declared in manifest.")
    for img in oci_images:
        ref = img.get("ref", "")
        sig_hex = img.get("cosign_signature_hex", "")
        if "@sha256:" not in ref or ref.endswith(":latest"):
            g3_errors.append(f"Image '{ref}' is not digest-pinned (@sha256:...).")
            continue
        if not verify_signature_ed25519(cosign_public_key_hex, sig_hex, ref.encode("utf-8")):
            g3_errors.append(f"Cosign signature verification failed for '{ref}'.")
    gates.append(
        GateOutcome(
            "G3",
            "Cosign OCI Image Digest & Signature",
            len(g3_errors) == 0,
            f"Verified {len(oci_images)} digest-pinned OCI image(s) against Cosign key."
            if not g3_errors
            else " ".join(g3_errors),
        )
    )

    # --- Gate 4: Safetensors-only & anti-pickle binary gate ---
    g4_errors: list[str] = []
    safetensors_count = 0
    for rel in sorted(actual_paths):
        verdict = inspect_artefact_safety(staging_dir / rel, rel)
        if not verdict.passed:
            g4_errors.append(f"{rel}: {verdict.reason}")
        elif rel.endswith(".safetensors"):
            safetensors_count += 1
    if safetensors_count == 0:
        g4_errors.append("Bundle contains zero verified .safetensors weight files.")
    gates.append(
        GateOutcome(
            "G4",
            "Safetensors-Only & Anti-Pickle Binary Gate",
            len(g4_errors) == 0,
            f"Validated {safetensors_count} safetensors shard(s); zero pickle/legacy formats."
            if not g4_errors
            else " ".join(g4_errors),
        )
    )

    # --- Gate 5: OSI-only licence & mandatory pinned companion files ---
    g5_errors: list[str] = []
    model_licence = manifest.get("model_licence", "")
    if require_osi_licence and model_licence not in OSI_APPROVED_LICENCES:
        g5_errors.append(
            f"Licence '{model_licence}' rejected by strict OSI-only rule "
            f"(permitted: {sorted(OSI_APPROVED_LICENCES)})."
        )
    basenames = {Path(rel).name for rel in actual_paths}
    missing_companions = sorted(REQUIRED_MODEL_COMPANION_FILES - basenames)
    if missing_companions:
        g5_errors.append(f"Missing pinned companion file(s): {missing_companions}.")
    gates.append(
        GateOutcome(
            "G5",
            "OSI Licence & Pinned Companion Suite",
            len(g5_errors) == 0,
            f"OSI licence '{model_licence}' and all {len(REQUIRED_MODEL_COMPANION_FILES)} companion files pinned."
            if not g5_errors
            else " ".join(g5_errors),
        )
    )

    # --- Gate 6: Offline SBOM & CVE vulnerability gate ---
    g6_errors: list[str] = []
    eval_dt = datetime.fromisoformat(evaluation_utc.replace("Z", "+00:00"))
    db_dt = datetime.fromisoformat(offline_cve_db["snapshot_utc"].replace("Z", "+00:00"))
    db_age_days = (eval_dt - db_dt).total_seconds() / 86400.0
    if db_age_days > max_cve_db_age_days:
        g6_errors.append(
            f"Offline CVE database is stale ({db_age_days:.1f} days > {max_cve_db_age_days}-day ceiling)."
        )

    advisories = offline_cve_db.get("advisories", {})
    for comp in manifest.get("sbom_components", []):
        key = f"{comp['name']}=={comp['version']}"
        for adv in advisories.get(key, []):
            sev = adv.get("severity", "LOW")
            if sev in ("CRITICAL", "HIGH"):
                g6_errors.append(
                    f"Blocked component {key}: {adv['cve_id']} ({sev}, CVSS {adv.get('cvss', 'n/a')})."
                )
    gates.append(
        GateOutcome(
            "G6",
            "Offline SBOM & CVE Gate",
            len(g6_errors) == 0,
            f"Offline CVE DB age {db_age_days:.1f}d <= {max_cve_db_age_days}d; 0 Critical/High CVEs."
            if not g6_errors
            else " ".join(g6_errors),
        )
    )

    # --- Gate 7: Runtime offline/telemetry lock ---
    env_res = verify_offline_environment(manifest.get("offline_env", {}))
    gates.append(
        GateOutcome(
            "G7",
            "Runtime Offline & Telemetry Lock",
            bool(env_res["passed"]),
            f"All {env_res['checked_count']} offline/no-telemetry environment flags locked."
            if env_res["passed"]
            else f"Missing={env_res['missing']}, Mismatched={env_res['mismatched']}.",
        )
    )

    failed = tuple(g.gate_id for g in gates if not g.passed)
    return QuarantineVerificationReport(
        bundle_id=bundle_id,
        bundle_digest=recomputed_bundle_digest,
        promoted=(len(failed) == 0),
        gates=tuple(gates),
        failed_gates=failed,
    )
