"""Model packaging calculators, double-quantisation error analysis, and atomic
bundle cryptographic signing & tamper verification.

Covers Unit 62 packaging mechanics:
- Exact LoRA parameter counts and byte/GiB/GB storage accounting across
  safetensors (BF16/FP8), GGUF (Q4_K_M/Q8_0), and MLX (4-bit g64/g32).
- OCI artefact layer deduplication for Kubernetes clusters (shared base layer
  + tiny adapter layers vs N duplicated merged checkpoints).
- Quantisation-after-merge vs double-quantisation MSE simulation on CPU.
- Content-addressed atomic bundle manifest (pinning weights, adapter/merge
  recipe, tokenizer, chat_template, generation_config, LICENSE, and lineage)
  with Cosign/Sigstore-style single and M-of-N dual-signature verification.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GIB = 1024 ** 3  # 1,073,741,824 bytes (binary GiB)
GB = 1000 ** 3   # 1,000,000,000 bytes (decimal GB)
MIB = 1024 ** 2  # 1,048,576 bytes (binary MiB)


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    """Return content-addressed digest in 'sha256:<64 hex>' format."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def sha256_text(text: str) -> str:
    """Return content-addressed digest of UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


@dataclass(frozen=True)
class ModelArchSpec:
    """Minimal dense Transformer geometry for exact LoRA and weight sizing."""

    name: str
    total_params: int
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int


# Representative 31B-class dense Transformer matching Saffron's Gemma-4-31B slot
SAFFRON_31B_SPEC = ModelArchSpec(
    name="gemma-4-31b-class",
    total_params=30_700_000_000,
    num_layers=62,
    hidden_size=5376,
    intermediate_size=21504,
    num_attention_heads=32,
    num_kv_heads=8,
    head_dim=168,
)


def lora_parameter_count(
    spec: ModelArchSpec,
    rank: int,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
) -> int:
    """Exact trainable parameter count for LoRA adapters across all layers.

    Each adapted linear projection W in R^{d_out x d_in} adds rank * (d_in + d_out)
    trainable parameters (A in R^{r x d_in}, B in R^{d_out x r}).
    """
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    q_dim = spec.num_attention_heads * spec.head_dim
    kv_dim = spec.num_kv_heads * spec.head_dim
    dims = {
        "q_proj": (spec.hidden_size, q_dim),
        "k_proj": (spec.hidden_size, kv_dim),
        "v_proj": (spec.hidden_size, kv_dim),
        "o_proj": (q_dim, spec.hidden_size),
        "gate_proj": (spec.hidden_size, spec.intermediate_size),
        "up_proj": (spec.hidden_size, spec.intermediate_size),
        "down_proj": (spec.intermediate_size, spec.hidden_size),
    }
    per_layer = 0
    for mod in target_modules:
        if mod not in dims:
            raise ValueError(f"Unknown target module: {mod}")
        d_in, d_out = dims[mod]
        per_layer += rank * (d_in + d_out)
    return spec.num_layers * per_layer


@dataclass(frozen=True)
class FormatFootprint:
    """Exact storage footprint in bytes, binary GiB, and decimal GB."""

    format_name: str
    effective_bits_per_param: float
    weight_bytes: int
    metadata_overhead_bytes: int
    total_bytes: int
    total_gib: float
    total_gb: float


# Effective bits/param including scales/zero-points and unquantised norms/embeddings
FORMAT_EFFECTIVE_BPP: Dict[str, Tuple[float, int]] = {
    "safetensors_bf16": (16.00, 12 * MIB),
    "safetensors_fp8": (8.05, 12 * MIB),
    "gguf_q8_0": (8.50, 28 * MIB),
    "gguf_q4_k_m": (4.85, 28 * MIB),
    "mlx_4bit_g64": (4.50, 16 * MIB),
    "mlx_4bit_g32": (5.00, 16 * MIB),
}


def estimate_format_footprint(
    total_params: int, format_name: str
) -> FormatFootprint:
    """Compute exact byte, binary GiB, and decimal GB storage footprint."""
    if total_params <= 0:
        raise ValueError("total_params must be positive")
    if format_name not in FORMAT_EFFECTIVE_BPP:
        raise ValueError(
            f"Unsupported format {format_name!r}; expected one of {sorted(FORMAT_EFFECTIVE_BPP)}"
        )
    bpp, overhead = FORMAT_EFFECTIVE_BPP[format_name]
    weight_bytes = int(round(total_params * bpp / 8.0))
    total_bytes = weight_bytes + overhead
    return FormatFootprint(
        format_name=format_name,
        effective_bits_per_param=bpp,
        weight_bytes=weight_bytes,
        metadata_overhead_bytes=overhead,
        total_bytes=total_bytes,
        total_gib=total_bytes / GIB,
        total_gb=total_bytes / GB,
    )


@dataclass(frozen=True)
class FleetDistributionRow:
    """Storage & network pull comparison for N specialised workloads."""

    n_workloads: int
    merged_total_gib: float
    dedup_adapter_total_gib: float
    storage_saved_gib: float
    storage_saved_pct: float
    merged_pull_sec_10gbps: float
    dedup_pull_sec_10gbps: float
    incremental_workload_pull_sec_10gbps: float


def compare_oci_fleet_distribution(
    spec: ModelArchSpec,
    n_workloads_list: Sequence[int],
    base_format: str = "safetensors_fp8",
    lora_rank: int = 32,
    adapter_dtype_bytes: int = 2,
    link_gbps: float = 10.0,
    link_efficiency: float = 0.85,
) -> List[FleetDistributionRow]:
    """Compare N full merged checkpoints vs 1 shared OCI base layer + N LoRA layers.

    Uses decimal Gbps (10 Gbps = 10e9 bits/s = 1.25e9 bytes/s) multiplied by
    TCP/TLS/registry efficiency (default 0.85 -> 1.0625e9 bytes/s effective).
    """
    if link_gbps <= 0 or not (0.0 < link_efficiency <= 1.0):
        raise ValueError("link_gbps must be > 0 and link_efficiency in (0, 1]")
    base_fp = estimate_format_footprint(spec.total_params, base_format)
    adapter_params = lora_parameter_count(spec, rank=lora_rank)
    adapter_bytes = adapter_params * adapter_dtype_bytes + 2 * MIB  # config + tokenizer pin
    eff_bytes_per_sec = (link_gbps * 1e9 / 8.0) * link_efficiency

    rows: List[FleetDistributionRow] = []
    for n in n_workloads_list:
        if n <= 0:
            raise ValueError("n_workloads must be positive")
        merged_bytes = n * base_fp.total_bytes
        dedup_bytes = base_fp.total_bytes + n * adapter_bytes
        saved_bytes = merged_bytes - dedup_bytes
        rows.append(
            FleetDistributionRow(
                n_workloads=n,
                merged_total_gib=merged_bytes / GIB,
                dedup_adapter_total_gib=dedup_bytes / GIB,
                storage_saved_gib=saved_bytes / GIB,
                storage_saved_pct=100.0 * saved_bytes / merged_bytes,
                merged_pull_sec_10gbps=merged_bytes / eff_bytes_per_sec,
                dedup_pull_sec_10gbps=dedup_bytes / eff_bytes_per_sec,
                incremental_workload_pull_sec_10gbps=adapter_bytes / eff_bytes_per_sec,
            )
        )
    return rows


def _groupwise_int4_quant_dequant(mat: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Symmetric group-wise 4-bit (signed -7..+7) round-to-nearest quant/dequant."""
    flat = np.asarray(mat, dtype=np.float64).ravel()
    pad = (-flat.size) % group_size
    if pad:
        flat_padded = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    else:
        flat_padded = flat
    groups = flat_padded.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
    scale = np.where(max_abs > 1e-12, max_abs / 7.0, 1.0)
    q = np.clip(np.round(groups / scale), -7.0, 7.0)
    deq = (q * scale).ravel()[: flat.size]
    return deq.reshape(mat.shape)


@dataclass(frozen=True)
class MergeQuantComparison:
    """Error comparison: canonical 1-pass merge-then-quantise vs 2-pass double quant."""

    lora_rank: int
    group_size: int
    one_pass_mse: float
    two_pass_mse: float
    mse_inflation_ratio: float
    one_pass_rel_l2: float
    two_pass_rel_l2: float


def simulate_merge_quantisation_order(
    ranks: Sequence[int] = (8, 16, 32, 64),
    matrix_shape: Tuple[int, int] = (256, 256),
    group_size: int = 64,
    seed: int = 20270316,
) -> List[MergeQuantComparison]:
    """Demonstrate why merging into canonical 16-bit weights before quantising beats
    dequantising a 4-bit file, adding LoRA, and re-quantising (double quantisation).

    Reference target: W_exact = W_fp16 + (alpha / r) * (B @ A)
    1-pass canonical: Q4(W_fp16 + Delta)
    2-pass double-Q:  Q4(Q4(W_fp16) + Delta)
    """
    rng = np.random.default_rng(seed)
    d_out, d_in = matrix_shape
    w_base = rng.normal(0.0, 0.04, size=(d_out, d_in))
    w_base_q4 = _groupwise_int4_quant_dequant(w_base, group_size=group_size)

    results: List[MergeQuantComparison] = []
    for r in ranks:
        if r <= 0:
            raise ValueError("rank must be positive")
        # LoRA delta scaled to realistic ~8-15% relative Frobenius update
        a = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(r, d_in))
        b = rng.normal(0.0, 0.06 / np.sqrt(r), size=(d_out, r))
        delta = b @ a
        w_exact = w_base + delta
        exact_norm = float(np.linalg.norm(w_exact))

        w_one_pass = _groupwise_int4_quant_dequant(w_exact, group_size=group_size)
        w_two_pass = _groupwise_int4_quant_dequant(w_base_q4 + delta, group_size=group_size)

        mse_1 = float(np.mean((w_one_pass - w_exact) ** 2))
        mse_2 = float(np.mean((w_two_pass - w_exact) ** 2))
        rel_1 = float(np.linalg.norm(w_one_pass - w_exact) / exact_norm)
        rel_2 = float(np.linalg.norm(w_two_pass - w_exact) / exact_norm)
        results.append(
            MergeQuantComparison(
                lora_rank=r,
                group_size=group_size,
                one_pass_mse=mse_1,
                two_pass_mse=mse_2,
                mse_inflation_ratio=mse_2 / mse_1 if mse_1 > 0 else 1.0,
                one_pass_rel_l2=rel_1,
                two_pass_rel_l2=rel_2,
            )
        )
    return results


@dataclass(frozen=True)
class BundleSignature:
    """Cosign/Sigstore-style cryptographic signature envelope over a bundle digest."""

    signer_id: str
    role: str
    key_id: str
    signed_at_utc: str
    bundle_digest: str
    signature_hex: str


@dataclass
class AtomicModelBundle:
    """Immutable content-addressed model bundle pinning every inference-affecting artefact.

    Eliminates silent drift across base weights, adapters/merge recipes,
    tokenizer.json, chat_template, generation_config.json, LICENSE, and lineage.
    """

    bundle_name: str
    semantic_version: str
    created_at_utc: str
    artifact_format: str
    base_model_id: str
    base_weights_digests: Dict[str, str]
    adaptation_kind: str  # "base" | "lora_adapter" | "merged_weights"
    adaptation_payload: Dict[str, Any]
    tokenizer_json_digest: str
    tokenizer_config_digest: str
    chat_template_digest: str
    stop_tokens: List[str]
    generation_config_digest: str
    generation_profile_fingerprint: str
    licence_spdx: str
    osi_approved: bool
    licence_file_digest: str
    dataset_manifest_digest: str
    eval_golden_set_digest: str
    eval_metrics: Dict[str, float]
    offline_only: bool = True
    signatures: List[BundleSignature] = field(default_factory=list)

    def core_payload(self) -> Dict[str, Any]:
        """Return the exact signable payload (excluding detached signatures)."""
        return {
            "schema_version": "shlh.atomic_bundle.v1",
            "bundle_name": self.bundle_name,
            "semantic_version": self.semantic_version,
            "created_at_utc": self.created_at_utc,
            "artifact_format": self.artifact_format,
            "base_model_id": self.base_model_id,
            "base_weights_digests": dict(sorted(self.base_weights_digests.items())),
            "adaptation_kind": self.adaptation_kind,
            "adaptation_payload": self.adaptation_payload,
            "tokenizer_json_digest": self.tokenizer_json_digest,
            "tokenizer_config_digest": self.tokenizer_config_digest,
            "chat_template_digest": self.chat_template_digest,
            "stop_tokens": list(self.stop_tokens),
            "generation_config_digest": self.generation_config_digest,
            "generation_profile_fingerprint": self.generation_profile_fingerprint,
            "licence_spdx": self.licence_spdx,
            "osi_approved": bool(self.osi_approved),
            "licence_file_digest": self.licence_file_digest,
            "dataset_manifest_digest": self.dataset_manifest_digest,
            "eval_golden_set_digest": self.eval_golden_set_digest,
            "eval_metrics": dict(sorted(self.eval_metrics.items())),
            "offline_only": bool(self.offline_only),
        }

    def compute_digest(self) -> str:
        """Compute canonical SHA-256 digest of the entire atomic bundle manifest."""
        return sha256_bytes(canonical_json_bytes(self.core_payload()))


@dataclass(frozen=True)
class SignerKeyRecord:
    """Trusted signer key metadata held in an organisation's registry keyring."""

    signer_id: str
    role: str  # e.g. "engineering", "change_board", "security"
    key_id: str
    secret_key: bytes
    revoked: bool = False


class BundleSigner:
    """Deterministic HMAC-SHA256 signer/verifier modelling Cosign/Sigstore quorum checks."""

    def __init__(self, keyring: Sequence[SignerKeyRecord]) -> None:
        self._keys: Dict[str, SignerKeyRecord] = {k.key_id: k for k in keyring}

    def sign(
        self, bundle: AtomicModelBundle, key_id: str, signed_at_utc: str
    ) -> BundleSignature:
        if key_id not in self._keys:
            raise KeyError(f"Unknown key_id: {key_id}")
        rec = self._keys[key_id]
        if rec.revoked:
            raise ValueError(f"Cannot sign with revoked key_id: {key_id}")
        digest = bundle.compute_digest()
        msg = canonical_json_bytes(
            {
                "bundle_digest": digest,
                "signer_id": rec.signer_id,
                "role": rec.role,
                "key_id": rec.key_id,
                "signed_at_utc": signed_at_utc,
            }
        )
        sig_hex = hmac.new(rec.secret_key, msg, hashlib.sha256).hexdigest()
        sig = BundleSignature(
            signer_id=rec.signer_id,
            role=rec.role,
            key_id=rec.key_id,
            signed_at_utc=signed_at_utc,
            bundle_digest=digest,
            signature_hex=sig_hex,
        )
        bundle.signatures.append(sig)
        return sig

    def verify_bundle(
        self,
        bundle: AtomicModelBundle,
        required_roles: Sequence[str] = (),
        min_valid_signatures: int = 1,
        observed_component_bytes: Optional[Dict[str, bytes]] = None,
    ) -> Tuple[bool, List[str]]:
        """Verify component digests, cryptographic signatures, and M-of-N role quorum.

        `observed_component_bytes` optionally maps component names
        ('tokenizer_json', 'tokenizer_config', 'chat_template',
        'generation_config', 'licence_file', or any shard filename in
        `base_weights_digests`) to live bytes on disk to detect silent on-disk drift.
        """
        errors: List[str] = []
        current_digest = bundle.compute_digest()

        # 1. Check required non-empty sha256 pins on every component
        pin_fields = {
            "tokenizer_json_digest": bundle.tokenizer_json_digest,
            "tokenizer_config_digest": bundle.tokenizer_config_digest,
            "chat_template_digest": bundle.chat_template_digest,
            "generation_config_digest": bundle.generation_config_digest,
            "licence_file_digest": bundle.licence_file_digest,
            "dataset_manifest_digest": bundle.dataset_manifest_digest,
            "eval_golden_set_digest": bundle.eval_golden_set_digest,
        }
        for fname, val in pin_fields.items():
            if not isinstance(val, str) or not val.startswith("sha256:") or len(val) != 71:
                errors.append(f"UNPINNED_COMPONENT:{fname}")
        if not bundle.base_weights_digests:
            errors.append("UNPINNED_COMPONENT:base_weights_digests")
        if not bundle.stop_tokens:
            errors.append("MISSING_STOP_TOKENS")

        # 2. Verify live bytes against manifest pins if supplied
        if observed_component_bytes:
            field_map = {
                "tokenizer_json": bundle.tokenizer_json_digest,
                "tokenizer_config": bundle.tokenizer_config_digest,
                "chat_template": bundle.chat_template_digest,
                "generation_config": bundle.generation_config_digest,
                "licence_file": bundle.licence_file_digest,
            }
            for comp_name, raw in observed_component_bytes.items():
                actual = sha256_bytes(raw)
                if comp_name in field_map:
                    expected = field_map[comp_name]
                elif comp_name in bundle.base_weights_digests:
                    expected = bundle.base_weights_digests[comp_name]
                else:
                    errors.append(f"UNDECLARED_COMPONENT:{comp_name}")
                    continue
                if actual != expected:
                    errors.append(
                        f"DIGEST_MISMATCH:{comp_name}:expected={expected[:19]}..:actual={actual[:19]}.."
                    )

        # 3. Verify detached signatures (distinct signers + distinct roles)
        valid_signers: set[str] = set()
        valid_roles: set[str] = set()
        for sig in bundle.signatures:
            rec = self._keys.get(sig.key_id)
            if rec is None:
                errors.append(f"UNKNOWN_KEY:{sig.key_id}")
                continue
            if rec.revoked:
                errors.append(f"REVOKED_KEY:{sig.key_id}")
                continue
            if sig.signer_id != rec.signer_id or sig.role != rec.role:
                errors.append(f"SIGNER_METADATA_TAMPER:{sig.key_id}")
                continue
            if sig.bundle_digest != current_digest:
                errors.append(f"BUNDLE_TAMPERED_AFTER_SIGNING:{sig.key_id}")
                continue
            expected_msg = canonical_json_bytes(
                {
                    "bundle_digest": current_digest,
                    "signer_id": rec.signer_id,
                    "role": rec.role,
                    "key_id": rec.key_id,
                    "signed_at_utc": sig.signed_at_utc,
                }
            )
            expected_sig = hmac.new(rec.secret_key, expected_msg, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected_sig, sig.signature_hex):
                errors.append(f"INVALID_SIGNATURE:{sig.key_id}")
                continue
            valid_signers.add(rec.signer_id)
            valid_roles.add(rec.role)

        if len(valid_signers) < min_valid_signatures:
            errors.append(
                f"INSUFFICIENT_QUORUM:valid={len(valid_signers)}:required={min_valid_signatures}"
            )
        for req_role in required_roles:
            if req_role not in valid_roles:
                errors.append(f"MISSING_REQUIRED_ROLE:{req_role}")

        return (len(errors) == 0), errors
