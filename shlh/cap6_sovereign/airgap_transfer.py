"""Internal five-registry mirror topology, dual-custodian transfer & pickle-blocking quarantine.

Implements Aldermoor Health Data GmbH's air-gap ingestion pipeline (Frameworks 3 & 10):
1. Five-plane internal mirror sizing (OCI, HF safetensors, PyPI wheelhouse, OS/CUDA repo,
   offline CVE/SBOM DB) with explicit decimal GB vs binary GiB and bits vs bytes arithmetic.
2. Dual-custodian M-of-N cryptographic manifest signing & verification (HMAC-SHA256
   modelling hardware-security-module keys held by Custodian A and Custodian B).
3. Binary pickle-blocking & genuine .safetensors header structure validator (catching
   disguised PyTorch ZIP pickles, raw pickle opcodes, invalid tensor offsets, missing
   OSI LICENSE pins, and unpinned tokeniser/chat-template files).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import struct
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from shlh.cap6_sovereign.estate import (
    BITS_PER_BYTE,
    BYTES_PER_BINARY_GIB,
    BYTES_PER_DECIMAL_GB,
    OSI_APPROVED_LICENCES,
    decimal_gb_to_binary_gib,
)

# Forbidden weight / serialisation suffixes that permit arbitrary Python code execution
FORBIDDEN_PICKLE_EXTENSIONS: frozenset[str] = frozenset(
    {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".dill", ".npz"}
)

ALLOWED_SAFETENSORS_DTYPES: frozenset[str] = frozenset(
    {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "I64", "I32", "I16", "I8", "U8", "BOOL"}
)

# Required model provenance files pinned by Aldermoor Change Board (Ch 6 & Ch 7 rules)
REQUIRED_MODEL_MANIFEST_FILES: Tuple[str, ...] = (
    "LICENSE",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)

# Pickle protocol magic headers (\x80\x02 .. \x80\x05) and ZIP local-file magic (PK\x03\x04)
PICKLE_PROTO_MAGICS: Tuple[bytes, ...] = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
ZIP_MAGIC: bytes = b"PK\x03\x04"

# Maximum allowed safetensors JSON header size (100 MiB prevents memory exhaustion DoS)
MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024


@dataclass(frozen=True)
class MirrorPlaneSpec:
    """Storage and refresh specification for one of the five internal mirror registries."""

    plane_id: str
    display_name: str
    internal_endpoint: str
    initial_seed_decimal_gb: float
    monthly_delta_decimal_gb: float
    retention_versions: int
    refresh_cadence_days: int
    verification_mechanism: str


@dataclass(frozen=True)
class MirrorTopologySizing:
    """Aggregated storage and physical one-way shuttle transfer sizing for all 5 planes."""

    planes: Tuple[Dict[str, Any], ...]
    total_seed_decimal_gb: float
    total_seed_binary_gib: float
    total_with_retention_decimal_gb: float
    total_with_retention_binary_gib: float
    recommended_array_usable_gib: float
    monthly_delta_decimal_gb: float
    monthly_delta_binary_gib: float
    shuttle_link_gbps: float
    effective_transfer_mb_s: float
    initial_seed_transfer_minutes: float
    monthly_delta_transfer_minutes: float
    total_change_window_minutes: float


@dataclass(frozen=True)
class StagedArtifact:
    """In-memory representation of a file staged for air-gap quarantine inspection."""

    rel_path: str
    raw_bytes: bytes
    spdx_licence: str = ""  # Set on LICENSE file


@dataclass(frozen=True)
class FileQuarantineCheck:
    """Per-file quarantine verification verdict."""

    rel_path: str
    size_bytes: int
    sha256: str
    file_kind: str
    passed: bool
    findings: Tuple[str, ...]


@dataclass(frozen=True)
class TransferQuarantineReport:
    """End-to-end dual-custodian cryptographic transfer & quarantine audit report."""

    bundle_id: str
    change_ticket: str
    merkle_root_sha256: str
    custodian_signatures_valid: int
    custodian_signatures_required: int
    distinct_custodians_ok: bool
    osi_licence_verified: bool
    pinned_metadata_complete: bool
    pickle_quarantine_clean: bool
    file_checks: Tuple[Dict[str, Any], ...]
    blocking_errors: Tuple[str, ...]
    verdict: str


def default_aldermoor_mirror_planes() -> List[MirrorPlaneSpec]:
    """Return Aldermoor's canonical five-plane internal mirror architecture (Leipzig air gap)."""
    return [
        MirrorPlaneSpec(
            plane_id="oci_registry",
            display_name="Internal OCI Container Registry (Harbor / Zot, digest-pinned)",
            internal_endpoint="oci.airgap.aldermoor.internal:5000",
            initial_seed_decimal_gb=48.5,
            monthly_delta_decimal_gb=6.8,
            retention_versions=3,
            refresh_cadence_days=30,
            verification_mechanism="Cosign offline bundle + internal root CA + image SHA-256 digest lock",
        ),
        MirrorPlaneSpec(
            plane_id="hf_safetensors",
            display_name="HF Safetensors, Tokenisers & In-House GGUF/MLX Mirror",
            internal_endpoint="models.airgap.aldermoor.internal:8443",
            initial_seed_decimal_gb=312.0,  # gpt-oss-120b (69.6) + Qwen3-32B (65.6 BF16+FP8) + Gemma4-31B + eval twins
            monthly_delta_decimal_gb=34.0,
            retention_versions=2,
            refresh_cadence_days=30,
            verification_mechanism="Safetensors header check + pickle block + SHA-256 manifest + OSI LICENSE pin",
        ),
        MirrorPlaneSpec(
            plane_id="pypi_wheelhouse",
            display_name="Offline PyPI Wheelhouse (uv sync --locked --offline)",
            internal_endpoint="pypi.airgap.aldermoor.internal:8443/simple",
            initial_seed_decimal_gb=8.4,    # 239.3 MiB core client + CUDA/torch/vLLM manylinux wheels
            monthly_delta_decimal_gb=1.6,
            retention_versions=3,
            refresh_cadence_days=30,
            verification_mechanism="uv.lock SHA-256 wheel hashes + outside/inside env-record diff check",
        ),
        MirrorPlaneSpec(
            plane_id="os_driver_repo",
            display_name="Pinned OS LTS, Kernel, NVIDIA Datacentre Driver & CUDA Repo",
            internal_endpoint="apt.airgap.aldermoor.internal:8443",
            initial_seed_decimal_gb=64.0,
            monthly_delta_decimal_gb=5.4,
            retention_versions=2,
            refresh_cadence_days=30,
            verification_mechanism="Offline GPG Release.gpg verification + signed NVIDIA kernel module hashes",
        ),
        MirrorPlaneSpec(
            plane_id="offline_cve_db",
            display_name="Offline CVE, OSV, SBOM & Internal PKI CRL Intelligence Mirror",
            internal_endpoint="sec.airgap.aldermoor.internal:8443",
            initial_seed_decimal_gb=4.1,
            monthly_delta_decimal_gb=1.2,
            retention_versions=4,
            refresh_cadence_days=14,
            verification_mechanism="Signed Trivy/Grype DB tarball + dual-custodian timestamp freshness check",
        ),
    ]


def size_internal_mirror_topology(
    planes: Sequence[MirrorPlaneSpec] | None = None,
    shuttle_link_gbps: float = 10.0,
    media_efficiency: float = 0.72,
    headroom_multiplier: float = 1.35,
    hash_and_quarantine_overhead_minutes: float = 18.0,
) -> MirrorTopologySizing:
    """Compute decimal GB / binary GiB storage and physical shuttle transfer windows.

    Carefully distinguishes link signalling rate in decimal gigabits per second (Gbps)
    from payload throughput in decimal megabytes per second (MB/s = Gbps * 1000 / 8 * eff).
    """
    if shuttle_link_gbps <= 0 or not (0.1 <= media_efficiency <= 1.0):
        raise ValueError("shuttle_link_gbps must be positive and media_efficiency in [0.1, 1.0]")

    specs = list(planes) if planes is not None else default_aldermoor_mirror_planes()
    plane_rows: List[Dict[str, Any]] = []
    total_seed_gb = 0.0
    total_retained_gb = 0.0
    total_delta_gb = 0.0

    for p in specs:
        retained_gb = p.initial_seed_decimal_gb + (p.retention_versions - 1) * p.monthly_delta_decimal_gb * 2.0
        total_seed_gb += p.initial_seed_decimal_gb
        total_retained_gb += retained_gb
        total_delta_gb += p.monthly_delta_decimal_gb
        plane_rows.append(
            {
                "plane_id": p.plane_id,
                "display_name": p.display_name,
                "internal_endpoint": p.internal_endpoint,
                "initial_seed_decimal_gb": round(p.initial_seed_decimal_gb, 2),
                "initial_seed_binary_gib": round(decimal_gb_to_binary_gib(p.initial_seed_decimal_gb), 2),
                "retained_decimal_gb": round(retained_gb, 2),
                "retained_binary_gib": round(decimal_gb_to_binary_gib(retained_gb), 2),
                "monthly_delta_decimal_gb": round(p.monthly_delta_decimal_gb, 2),
                "refresh_cadence_days": p.refresh_cadence_days,
                "verification_mechanism": p.verification_mechanism,
            }
        )

    # Convert Gbps (10^9 bits/s) to effective decimal MB/s (10^6 bytes/s)
    effective_mb_s = (shuttle_link_gbps * 1_000.0 / BITS_PER_BYTE) * media_efficiency
    # Transfer duration (minutes) = (GB * 1000 MB/GB) / effective_mb_s / 60
    # Count write outside + read inside (2 passes across optical/WORM shuttle)
    seed_transfer_min = 2.0 * (total_seed_gb * 1_000.0) / effective_mb_s / 60.0
    delta_transfer_min = 2.0 * (total_delta_gb * 1_000.0) / effective_mb_s / 60.0
    total_window_min = delta_transfer_min + hash_and_quarantine_overhead_minutes

    total_seed_gib = decimal_gb_to_binary_gib(total_seed_gb)
    total_retained_gib = decimal_gb_to_binary_gib(total_retained_gb)
    recommended_array_gib = total_retained_gib * headroom_multiplier

    return MirrorTopologySizing(
        planes=tuple(plane_rows),
        total_seed_decimal_gb=round(total_seed_gb, 2),
        total_seed_binary_gib=round(total_seed_gib, 2),
        total_with_retention_decimal_gb=round(total_retained_gb, 2),
        total_with_retention_binary_gib=round(total_retained_gib, 2),
        recommended_array_usable_gib=round(recommended_array_gib, 2),
        monthly_delta_decimal_gb=round(total_delta_gb, 2),
        monthly_delta_binary_gib=round(decimal_gb_to_binary_gib(total_delta_gb), 2),
        shuttle_link_gbps=shuttle_link_gbps,
        effective_transfer_mb_s=round(effective_mb_s, 1),
        initial_seed_transfer_minutes=round(seed_transfer_min, 2),
        monthly_delta_transfer_minutes=round(delta_transfer_min, 2),
        total_change_window_minutes=round(total_window_min, 2),
    )


def build_valid_safetensors_bytes(
    tensor_specs: Mapping[str, Tuple[str, Sequence[int], int]],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Construct a syntactically and structurally valid .safetensors binary blob.

    tensor_specs maps tensor name -> (dtype, shape, byte_length).
    """
    header_obj: Dict[str, Any] = {}
    if metadata:
        header_obj["__metadata__"] = dict(metadata)

    offset = 0
    payload_chunks: List[bytes] = []
    for name, (dtype, shape, byte_len) in tensor_specs.items():
        if dtype not in ALLOWED_SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported dtype {dtype}")
        if byte_len < 0:
            raise ValueError("byte_len must be non-negative")
        header_obj[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + byte_len],
        }
        # Deterministic synthetic tensor payload
        payload_chunks.append(bytes((i % 251 for i in range(byte_len))))
        offset += byte_len

    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)


def validate_safetensors_blob(raw_bytes: bytes) -> Tuple[bool, List[str]]:
    """Strictly validate a .safetensors binary header, offsets, and absence of pickle/ZIP magic."""
    findings: List[str] = []
    # Catch disguised ZIP-wrapped PyTorch archive or raw Python pickle immediately
    if raw_bytes.startswith(ZIP_MAGIC):
        return False, ["ZIP magic (PK\\x03\\x04) detected inside .safetensors — disguised PyTorch pickle archive"]
    if any(raw_bytes.startswith(m) for m in PICKLE_PROTO_MAGICS):
        return False, ["Python pickle protocol magic detected inside .safetensors"]
    if len(raw_bytes) < 8:
        return False, ["File shorter than 8-byte safetensors header length prefix"]

    header_len = struct.unpack("<Q", raw_bytes[:8])[0]
    if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
        return False, [f"Invalid safetensors header length: {header_len} bytes"]
    if 8 + header_len > len(raw_bytes):
        return False, [
            f"Truncated safetensors file: header requires {8 + header_len} bytes, file has {len(raw_bytes)}"
        ]

    try:
        header_json = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, [f"Malformed UTF-8 JSON safetensors header: {exc}"]

    if not isinstance(header_json, dict):
        return False, ["Safetensors header root must be a JSON object"]

    data_region_len = len(raw_bytes) - (8 + header_len)
    intervals: List[Tuple[int, int, str]] = []
    tensor_count = 0
    for key, val in header_json.items():
        if key == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(val, dict):
            findings.append(f"Tensor '{key}' descriptor is not an object")
            continue
        dtype = val.get("dtype")
        offsets = val.get("data_offsets")
        if dtype not in ALLOWED_SAFETENSORS_DTYPES:
            findings.append(f"Tensor '{key}' uses disallowed dtype '{dtype}'")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) for x in offsets)
        ):
            findings.append(f"Tensor '{key}' has invalid data_offsets")
            continue
        start, end = offsets
        if start < 0 or end < start or end > data_region_len:
            findings.append(
                f"Tensor '{key}' offsets [{start}, {end}] out of bounds for {data_region_len}-byte payload"
            )
            continue
        intervals.append((start, end, key))

    if tensor_count == 0:
        findings.append("Safetensors header defines zero tensors")

    # Verify non-overlapping intervals and exact coverage of data region
    intervals.sort(key=lambda t: (t[0], t[1]))
    prev_end = 0
    for start, end, key in intervals:
        if start < prev_end:
            findings.append(f"Overlapping tensor data_offsets at '{key}' ({start} < {prev_end})")
        prev_end = max(prev_end, end)
    if intervals and prev_end != data_region_len:
        findings.append(
            f"Trailing unindexed bytes in safetensors payload ({prev_end} != {data_region_len})"
        )

    return len(findings) == 0, findings


def scan_artifact_for_pickle_risk(artifact: StagedArtifact) -> FileQuarantineCheck:
    """Inspect a staged file for pickle opcodes, forbidden extensions, or malformed safetensors."""
    sha = hashlib.sha256(artifact.raw_bytes).hexdigest()
    lower = artifact.rel_path.lower()
    findings: List[str] = []

    if any(lower.endswith(ext) for ext in FORBIDDEN_PICKLE_EXTENSIONS):
        findings.append(f"Forbidden pickle/binary weight extension on '{artifact.rel_path}'")
        return FileQuarantineCheck(
            rel_path=artifact.rel_path,
            size_bytes=len(artifact.raw_bytes),
            sha256=sha,
            file_kind="forbidden_pickle_weight",
            passed=False,
            findings=tuple(findings),
        )

    if lower.endswith(".safetensors"):
        ok, st_findings = validate_safetensors_blob(artifact.raw_bytes)
        return FileQuarantineCheck(
            rel_path=artifact.rel_path,
            size_bytes=len(artifact.raw_bytes),
            sha256=sha,
            file_kind="safetensors_weights",
            passed=ok,
            findings=tuple(st_findings),
        )

    # For JSON / text / jinja / LICENSE files: reject raw pickle or ZIP payloads
    if any(artifact.raw_bytes.startswith(m) for m in PICKLE_PROTO_MAGICS):
        findings.append("Python pickle protocol magic bytes found in non-weight file")
    if artifact.raw_bytes.startswith(ZIP_MAGIC):
        findings.append("Unexpected ZIP archive magic found in metadata/text file")
    if lower.endswith(".json"):
        try:
            json.loads(artifact.raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            findings.append(f"Invalid JSON syntax: {exc}")

    return FileQuarantineCheck(
        rel_path=artifact.rel_path,
        size_bytes=len(artifact.raw_bytes),
        sha256=sha,
        file_kind="metadata_or_licence",
        passed=len(findings) == 0,
        findings=tuple(findings),
    )


def compute_manifest_merkle_root(file_hashes: Mapping[str, str], bundle_id: str, change_ticket: str) -> str:
    """Compute a deterministic canonical SHA-256 Merkle/manifest root over sorted file digests."""
    canonical_entries = [f"{path}:{digest}" for path, digest in sorted(file_hashes.items())]
    payload = f"bundle={bundle_id}\nticket={change_ticket}\n" + "\n".join(canonical_entries)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sign_manifest_custodian(
    merkle_root_sha256: str,
    custodian_id: str,
    custodian_secret: bytes,
    nonce: str,
) -> Dict[str, str]:
    """Generate a deterministic HMAC-SHA256 custodian signature over the manifest Merkle root."""
    msg = f"{custodian_id}|{nonce}|{merkle_root_sha256}".encode("utf-8")
    sig_hex = hmac.new(custodian_secret, msg, hashlib.sha256).hexdigest()
    return {
        "custodian_id": custodian_id,
        "nonce": nonce,
        "signature_hmac_sha256": sig_hex,
    }


def run_transfer_quarantine_pipeline(
    bundle_id: str,
    change_ticket: str,
    artifacts: Sequence[StagedArtifact],
    custodian_signatures: Sequence[Mapping[str, str]],
    trusted_custodian_keys: Mapping[str, bytes],
    expected_nonce: str,
    required_custodians: int = 2,
) -> TransferQuarantineReport:
    """Execute Aldermoor's dual-custodian cryptographic transfer & pickle-blocking quarantine."""
    file_checks: List[FileQuarantineCheck] = []
    file_hashes: Dict[str, str] = {}
    blocking_errors: List[str] = []

    present_paths: set[str] = set()
    osi_licence_ok = False
    safetensors_count = 0

    for art in artifacts:
        check = scan_artifact_for_pickle_risk(art)
        file_checks.append(check)
        file_hashes[art.rel_path] = check.sha256
        present_paths.add(art.rel_path)
        if check.file_kind == "safetensors_weights" and check.passed:
            safetensors_count += 1
        if not check.passed:
            blocking_errors.append(f"Quarantine blocked '{art.rel_path}': {'; '.join(check.findings)}")
        if art.rel_path == "LICENSE":
            if art.spdx_licence in OSI_APPROVED_LICENCES:
                osi_licence_ok = True
            else:
                blocking_errors.append(
                    f"LICENSE SPDX '{art.spdx_licence}' is not in Change Board OSI allowlist"
                )

    if safetensors_count == 0:
        blocking_errors.append("Bundle contains zero valid .safetensors weight shards")

    # Verify required metadata & LICENSE pins (Ch 6 & Ch 7 Change Board rules)
    missing_pinned = [p for p in REQUIRED_MODEL_MANIFEST_FILES if p not in present_paths]
    pinned_complete = len(missing_pinned) == 0
    if not pinned_complete:
        blocking_errors.append(f"Missing required pinned files: {', '.join(missing_pinned)}")

    if "LICENSE" not in present_paths:
        osi_licence_ok = False

    merkle_root = compute_manifest_merkle_root(file_hashes, bundle_id, change_ticket)

    # Verify M-of-N distinct custodian signatures
    valid_custodians: set[str] = set()
    for sig in custodian_signatures:
        cid = sig.get("custodian_id", "")
        nonce = sig.get("nonce", "")
        provided_sig = sig.get("signature_hmac_sha256", "")
        if cid not in trusted_custodian_keys:
            blocking_errors.append(f"Untrusted custodian_id '{cid}'")
            continue
        if nonce != expected_nonce:
            blocking_errors.append(f"Replay/stale nonce from custodian '{cid}'")
            continue
        expected = sign_manifest_custodian(
            merkle_root, cid, trusted_custodian_keys[cid], expected_nonce
        )["signature_hmac_sha256"]
        if hmac.compare_digest(expected, provided_sig):
            valid_custodians.add(cid)
        else:
            blocking_errors.append(
                f"Invalid cryptographic signature from custodian '{cid}' (tampered bytes or wrong key)"
            )

    distinct_ok = len(valid_custodians) >= required_custodians
    if not distinct_ok:
        blocking_errors.append(
            f"Dual-custodian quorum failed: {len(valid_custodians)} valid distinct signatures < {required_custodians} required"
        )

    pickle_clean = all(c.passed for c in file_checks) and safetensors_count > 0
    passed_all = (
        len(blocking_errors) == 0
        and distinct_ok
        and osi_licence_ok
        and pinned_complete
        and pickle_clean
    )

    return TransferQuarantineReport(
        bundle_id=bundle_id,
        change_ticket=change_ticket,
        merkle_root_sha256=merkle_root,
        custodian_signatures_valid=len(valid_custodians),
        custodian_signatures_required=required_custodians,
        distinct_custodians_ok=distinct_ok,
        osi_licence_verified=osi_licence_ok,
        pinned_metadata_complete=pinned_complete,
        pickle_quarantine_clean=pickle_clean,
        file_checks=tuple(asdict(c) for c in file_checks),
        blocking_errors=tuple(blocking_errors),
        verdict="RELEASE_TO_AIRGAP_MIRROR" if passed_all else "QUARANTINE_REJECTED",
    )


def build_canonical_aldermoor_bundle() -> Tuple[List[StagedArtifact], Dict[str, bytes], str]:
    """Build Aldermoor's canonical passing gpt-oss-120b transfer bundle and HSM custodian keys."""
    st_bytes = build_valid_safetensors_bytes(
        {
            "model.embed_tokens.weight": ("BF16", [128, 64], 16_384),
            "model.layers.0.mlp.experts.weight": ("U8", [64, 128], 8_192),
            "lm_head.weight": ("F8_E4M3", [128, 64], 8_192),
        },
        metadata={"format": "pt", "quantisation": "MXFP4", "origin": "gpt-oss-120b"},
    )
    artifacts = [
        StagedArtifact("model-00001-of-00001.safetensors", st_bytes),
        StagedArtifact(
            "LICENSE",
            b"Apache License, Version 2.0 (January 2004)\nSPDX-License-Identifier: Apache-2.0\n",
            spdx_licence="Apache-2.0",
        ),
        StagedArtifact(
            "config.json",
            json.dumps(
                {
                    "model_type": "gpt_oss_moe",
                    "num_hidden_layers": 36,
                    "hidden_size": 5120,
                    "max_position_embeddings": 131072,
                    "quantization_config": {"quant_method": "mxfp4"},
                },
                sort_keys=True,
            ).encode("utf-8"),
        ),
        StagedArtifact(
            "tokenizer.json",
            json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab_size": 200019}}).encode(
                "utf-8"
            ),
        ),
        StagedArtifact(
            "tokenizer_config.json",
            json.dumps({"eos_token": "<|return|>", "bos_token": "<|startoftext|>"}).encode("utf-8"),
        ),
        StagedArtifact(
            "chat_template.jinja",
            b"{% for msg in messages %}<|im_start|>{{ msg.role }}\n{{ msg.content }}<|im_end|>\n{% endfor %}",
        ),
        StagedArtifact(
            "generation_config.json",
            json.dumps({"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 1024}).encode("utf-8"),
        ),
    ]
    custodian_keys = {
        "custodian_a_release_eng": b"aldermoor-hsm-slot01-release-eng-2026-12",
        "custodian_b_dpo_sec": b"aldermoor-hsm-slot02-dpo-security-2026-12",
    }
    return artifacts, custodian_keys, "CHG-2026-1203-LEIPZIG-01"
