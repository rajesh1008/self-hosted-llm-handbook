"""Three-state cryptographic protection, envelope encryption, and crypto-shredding auditor.

Implements authentic AES-256-GCM envelope encryption, HKDF-SHA256 subkey derivation,
AAD binding to enclave identity and artefact SHA-384 digests, and deterministic
ephemeral-storage crypto-shredding verification for model weights, LoRA adapters,
and training datasets.

All unit conversions explicitly distinguish decimal gigabytes (1 GB = 10^9 bytes)
from binary gibibytes (1 GiB = 2^30 bytes) and bits from bytes.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

DECIMAL_GB = 1_000_000_000
BINARY_GIB = 1_073_741_824
BINARY_MIB = 1_048_576


class KeyDestroyedError(RuntimeError):
    """Raised when attempting to use a data encryption key that has been crypto-shredded."""


class IntegrityAuditError(ValueError):
    """Raised when an artefact digest or AAD binding fails verification."""


@dataclass(frozen=True)
class ArtefactDescriptor:
    """Metadata describing an AI artefact subject to three-state protection."""

    artefact_id: str
    artefact_class: str  # "base_weights" | "lora_adapter" | "training_dataset"
    tenant_id: str
    size_bytes: int
    sensitivity: str  # "public_osi" | "proprietary" | "pii_regulated" | "phi_special_category"
    sha384_hex: str
    policy_version: str = "2026.12"

    @property
    def size_gb_decimal(self) -> float:
        return self.size_bytes / DECIMAL_GB

    @property
    def size_gib_binary(self) -> float:
        return self.size_bytes / BINARY_GIB


@dataclass
class EncryptedArtefactBundle:
    """Envelope-encrypted artefact with AAD-bound wrapped DEK and chunked ciphertext."""

    descriptor: ArtefactDescriptor
    kek_id: str
    enclave_binding_hash: str
    dek_wrap_nonce: bytes
    wrapped_dek: bytes
    payload_nonce: bytes
    ciphertext: bytes
    aad_bytes: bytes

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "artefact_id": self.descriptor.artefact_id,
            "artefact_class": self.descriptor.artefact_class,
            "tenant_id": self.descriptor.tenant_id,
            "size_bytes": self.descriptor.size_bytes,
            "kek_id": self.kek_id,
            "enclave_binding_hash": self.enclave_binding_hash,
            "wrapped_dek_bytes": len(self.wrapped_dek),
            "ciphertext_bytes": len(self.ciphertext),
            "sha384_hex": self.descriptor.sha384_hex,
        }


def compute_sha384_hex(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-384 digest of bytes."""
    return hashlib.sha384(data).hexdigest()


def build_envelope_aad(
    descriptor: ArtefactDescriptor,
    enclave_binding_hash: str,
) -> bytes:
    """Build deterministic Additional Authenticated Data binding artefact, tenant, and enclave."""
    canonical = (
        f"shlh.envelope.v1|id={descriptor.artefact_id}|class={descriptor.artefact_class}|"
        f"tenant={descriptor.tenant_id}|sha384={descriptor.sha384_hex}|"
        f"policy={descriptor.policy_version}|enclave={enclave_binding_hash}"
    )
    return canonical.encode("utf-8")


class EnvelopeKeyManager:
    """Simulated HSM/KMS envelope key hierarchy with real AES-256-GCM wrapping.

    Never exports raw KEK material; derives purpose-bound wrapping keys via HKDF-SHA256
    and binds every wrapped DEK to canonical AAD covering tenant, artefact digest,
    policy version, and attested enclave measurement digest.
    """

    def __init__(self, kek_id: str, master_secret: Optional[bytes] = None) -> None:
        self.kek_id = kek_id
        self._master_secret = bytearray(master_secret if master_secret is not None else secrets.token_bytes(32))
        self._revoked_keks: set[str] = set()

    def _derive_kek(self, tenant_id: str, artefact_class: str) -> bytes:
        if self.kek_id in self._revoked_keks:
            raise KeyDestroyedError(f"KEK {self.kek_id} has been revoked or destroyed")
        info = f"shlh-kek-v1|{self.kek_id}|{tenant_id}|{artefact_class}".encode("utf-8")
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"shlh-kms-envelope-salt-2026",
            info=info,
        )
        return hkdf.derive(bytes(self._master_secret))

    def revoke_kek(self) -> None:
        """Irreversibly zeroise master secret and mark KEK revoked."""
        for i in range(len(self._master_secret)):
            self._master_secret[i] = 0
        self._revoked_keks.add(self.kek_id)

    def seal_artefact(
        self,
        artefact_id: str,
        artefact_class: str,
        tenant_id: str,
        plaintext: bytes,
        sensitivity: str,
        enclave_binding_hash: str,
        policy_version: str = "2026.12",
        deterministic_seed: Optional[bytes] = None,
    ) -> Tuple[EncryptedArtefactBundle, bytearray]:
        """Encrypt artefact plaintext under a fresh 256-bit DEK wrapped by the KMS KEK.

        Returns both the EncryptedArtefactBundle and the mutable bytearray DEK so callers
        can model in-enclave volatile residency and explicit zeroisation.
        """
        digest = compute_sha384_hex(plaintext)
        descriptor = ArtefactDescriptor(
            artefact_id=artefact_id,
            artefact_class=artefact_class,
            tenant_id=tenant_id,
            size_bytes=len(plaintext),
            sensitivity=sensitivity,
            sha384_hex=digest,
            policy_version=policy_version,
        )
        aad = build_envelope_aad(descriptor, enclave_binding_hash)

        if deterministic_seed is not None:
            dek_bytes = hashlib.sha256(deterministic_seed + b"|dek").digest()
            wrap_nonce = hashlib.sha256(deterministic_seed + b"|wnonce").digest()[:12]
            payload_nonce = hashlib.sha256(deterministic_seed + b"|pnonce").digest()[:12]
        else:
            dek_bytes = secrets.token_bytes(32)
            wrap_nonce = secrets.token_bytes(12)
            payload_nonce = secrets.token_bytes(12)

        dek = bytearray(dek_bytes)
        kek = self._derive_kek(tenant_id, artefact_class)
        wrapped_dek = AESGCM(kek).encrypt(wrap_nonce, bytes(dek), aad)
        ciphertext = AESGCM(bytes(dek)).encrypt(payload_nonce, plaintext, aad)

        bundle = EncryptedArtefactBundle(
            descriptor=descriptor,
            kek_id=self.kek_id,
            enclave_binding_hash=enclave_binding_hash,
            dek_wrap_nonce=wrap_nonce,
            wrapped_dek=wrapped_dek,
            payload_nonce=payload_nonce,
            ciphertext=ciphertext,
            aad_bytes=aad,
        )
        return bundle, dek

    def unwrap_dek(
        self,
        bundle: EncryptedArtefactBundle,
        presented_enclave_binding_hash: str,
    ) -> bytearray:
        """Unwrap the bundle's DEK only if the presented enclave binding matches AAD."""
        expected_aad = build_envelope_aad(bundle.descriptor, presented_enclave_binding_hash)
        if not hmac.compare_digest(expected_aad, bundle.aad_bytes):
            raise IntegrityAuditError(
                f"Enclave binding mismatch for {bundle.descriptor.artefact_id}: "
                "refusing DEK unwrap"
            )
        kek = self._derive_kek(bundle.descriptor.tenant_id, bundle.descriptor.artefact_class)
        raw_dek = AESGCM(kek).decrypt(bundle.dek_wrap_nonce, bundle.wrapped_dek, expected_aad)
        return bytearray(raw_dek)

    def unseal_artefact(
        self,
        bundle: EncryptedArtefactBundle,
        presented_enclave_binding_hash: str,
    ) -> bytes:
        """Unwrap DEK, decrypt payload, and verify SHA-384 integrity digest."""
        dek = self.unwrap_dek(bundle, presented_enclave_binding_hash)
        try:
            plaintext = AESGCM(bytes(dek)).decrypt(
                bundle.payload_nonce, bundle.ciphertext, bundle.aad_bytes
            )
        finally:
            zeroise_key(dek)
        actual_sha384 = compute_sha384_hex(plaintext)
        if not hmac.compare_digest(actual_sha384, bundle.descriptor.sha384_hex):
            raise IntegrityAuditError(
                f"SHA-384 mismatch after decryption for {bundle.descriptor.artefact_id}"
            )
        return plaintext


def zeroise_key(key_buf: bytearray) -> None:
    """Overwrite mutable key buffer in-place with zeros (crypto-shred primitive)."""
    for idx in range(len(key_buf)):
        key_buf[idx] = 0


def is_zeroised(key_buf: bytearray) -> bool:
    """Return True iff every byte in key_buf is zero."""
    return len(key_buf) > 0 and all(b == 0 for b in key_buf)


@dataclass(frozen=True)
class StorageModeProfile:
    """Physical and cryptographic properties of ephemeral pod storage modes."""

    mode_name: str
    backing_medium: str
    volatile_key_in_tee_ram: bool
    encrypted_in_dram: bool
    survives_power_loss: bool
    host_root_readable: bool
    ssd_wear_levelling_ghost_risk: bool
    teardown_shred_ms: float
    recommended_for_phi: bool


STORAGE_MODES: Dict[str, StorageModeProfile] = {
    "unencrypted_nvme_hostpath": StorageModeProfile(
        mode_name="unencrypted_nvme_hostpath",
        backing_medium="Local NVMe ext4/xfs hostPath",
        volatile_key_in_tee_ram=False,
        encrypted_in_dram=False,
        survives_power_loss=True,
        host_root_readable=True,
        ssd_wear_levelling_ghost_risk=True,
        teardown_shred_ms=145_000.0,  # full overwrite still misses remapped NAND blocks
        recommended_for_phi=False,
    ),
    "luks2_ephemeral_nvme_standard_vm": StorageModeProfile(
        mode_name="luks2_ephemeral_nvme_standard_vm",
        backing_medium="Local NVMe dm-crypt/LUKS2 (AES-XTS-512 volatile key)",
        volatile_key_in_tee_ram=False,
        encrypted_in_dram=False,
        survives_power_loss=False,
        host_root_readable=True,  # host hypervisor can dump guest RAM containing dm-crypt key
        ssd_wear_levelling_ghost_risk=False,  # ciphertext only on NAND; key destroyed on teardown
        teardown_shred_ms=12.0,  # cryptsetup close + keyslot zeroise
        recommended_for_phi=False,
    ),
    "luks2_ephemeral_nvme_cvm": StorageModeProfile(
        mode_name="luks2_ephemeral_nvme_cvm",
        backing_medium="NVMe dm-crypt/LUKS2 with volatile key inside TDX/SEV-SNP DRAM",
        volatile_key_in_tee_ram=True,
        encrypted_in_dram=True,
        survives_power_loss=False,
        host_root_readable=False,
        ssd_wear_levelling_ghost_risk=False,
        teardown_shred_ms=8.5,
        recommended_for_phi=True,
    ),
    "tmpfs_inside_cvm_encrypted_dram": StorageModeProfile(
        mode_name="tmpfs_inside_cvm_encrypted_dram",
        backing_medium="RAM-backed tmpfs inside TDX/SEV-SNP hardware-encrypted memory",
        volatile_key_in_tee_ram=True,
        encrypted_in_dram=True,
        survives_power_loss=False,
        host_root_readable=False,
        ssd_wear_levelling_ghost_risk=False,
        teardown_shred_ms=1.2,  # CVM memory key invalidated on guest teardown
        recommended_for_phi=True,
    ),
}


@dataclass(frozen=True)
class CryptoShredAuditResult:
    """Result of executing an in-memory crypto-shredding verification cycle."""

    artefact_id: str
    storage_mode: str
    pre_shred_decrypt_ok: bool
    key_zeroised: bool
    post_shred_decrypt_blocked: bool
    ciphertext_entropy_preserved: bool
    host_root_blocked: bool
    nand_ghost_risk_eliminated: bool
    teardown_shred_ms: float
    audit_verdict: str  # "PASS" | "FAIL"
    findings: List[str] = field(default_factory=list)


def run_crypto_shred_audit(
    artefact_id: str,
    plaintext: bytes,
    storage_mode_key: str,
    deterministic_seed: Optional[bytes] = None,
) -> CryptoShredAuditResult:
    """Execute a live T0 CPU crypto-shred cycle and evaluate storage posture."""
    if storage_mode_key not in STORAGE_MODES:
        raise ValueError(f"Unknown storage mode: {storage_mode_key}")
    profile = STORAGE_MODES[storage_mode_key]

    if deterministic_seed is not None:
        ephemeral_key = bytearray(hashlib.sha256(deterministic_seed + b"|ephem").digest())
        nonce = hashlib.sha256(deterministic_seed + b"|enonce").digest()[:12]
    else:
        ephemeral_key = bytearray(secrets.token_bytes(32))
        nonce = secrets.token_bytes(12)

    aad = f"ephemeral|{artefact_id}|{storage_mode_key}".encode("utf-8")
    ciphertext = AESGCM(bytes(ephemeral_key)).encrypt(nonce, plaintext, aad)

    # Verify active-pod readability before teardown
    recovered = AESGCM(bytes(ephemeral_key)).decrypt(nonce, ciphertext, aad)
    pre_shred_ok = hmac.compare_digest(recovered, plaintext)

    # Execute pod teardown crypto-shred (zeroise volatile key in place)
    zeroise_key(ephemeral_key)
    key_zero = is_zeroised(ephemeral_key)

    # Verify ciphertext is now cryptographically irrecoverable with the zeroised key
    post_blocked = False
    try:
        AESGCM(bytes(ephemeral_key)).decrypt(nonce, ciphertext, aad)
    except InvalidTag:
        post_blocked = True

    # Ciphertext must not contain plaintext bytes (for non-trivial payloads >= 16 B)
    entropy_ok = len(plaintext) < 16 or (plaintext not in ciphertext)

    findings: List[str] = []
    if profile.host_root_readable:
        findings.append("Host root or hypervisor can read plaintext or volatile volume key from DRAM.")
    if profile.ssd_wear_levelling_ghost_risk:
        findings.append("Unencrypted writes leave residual plaintext in remapped NAND wear-levelling blocks.")
    if profile.survives_power_loss:
        findings.append("Artefact survives node power-off or ungraceful pod eviction.")
    if not profile.volatile_key_in_tee_ram:
        findings.append("Volume key is not isolated inside hardware-encrypted TEE DRAM.")

    verdict = (
        "PASS"
        if (
            pre_shred_ok
            and key_zero
            and post_blocked
            and entropy_ok
            and not profile.host_root_readable
            and not profile.ssd_wear_levelling_ghost_risk
        )
        else "FAIL"
    )
    return CryptoShredAuditResult(
        artefact_id=artefact_id,
        storage_mode=storage_mode_key,
        pre_shred_decrypt_ok=pre_shred_ok,
        key_zeroised=key_zero,
        post_shred_decrypt_blocked=post_blocked,
        ciphertext_entropy_preserved=entropy_ok,
        host_root_blocked=not profile.host_root_readable,
        nand_ghost_risk_eliminated=not profile.ssd_wear_levelling_ghost_risk,
        teardown_shred_ms=profile.teardown_shred_ms,
        audit_verdict=verdict,
        findings=findings,
    )


@dataclass(frozen=True)
class StreamingDecryptEstimate:
    """Analytical cold-start weight/adapter streaming decryption timing."""

    artefact_name: str
    size_gb_decimal: float
    size_gib_binary: float
    storage_read_gb_s: float
    aes_gcm_core_gb_s: float
    decrypt_threads: int
    effective_decrypt_gb_s: float
    storage_read_s: float
    decrypt_compute_s: float
    pipelined_total_s: float
    bottleneck: str


def estimate_streaming_decryption(
    artefact_name: str,
    size_gb_decimal: float,
    storage_read_gb_s: float = 6.5,
    aes_gcm_per_core_gb_s: float = 4.2,
    decrypt_threads: int = 4,
    pipeline_overlap: float = 0.85,
) -> StreamingDecryptEstimate:
    """Compute pipelined streaming decryption time for encrypted weight or adapter shards.

    Parameters
    ----------
    artefact_name: Human-readable artefact label.
    size_gb_decimal: Size in decimal GB (10^9 bytes).
    storage_read_gb_s: Sustained NVMe or object-store read rate (decimal GB/s).
    aes_gcm_per_core_gb_s: AES-NI/VAES AES-256-GCM decrypt throughput per CPU core (decimal GB/s).
    decrypt_threads: Parallel chunk decryption worker threads inside CVM.
    pipeline_overlap: Fraction of shorter stage overlapped with longer stage (0..1).
    """
    if size_gb_decimal <= 0 or storage_read_gb_s <= 0 or aes_gcm_per_core_gb_s <= 0 or decrypt_threads <= 0:
        raise ValueError("All size, throughput, and thread parameters must be strictly positive.")
    if not 0.0 <= pipeline_overlap <= 1.0:
        raise ValueError("pipeline_overlap must lie in [0, 1].")

    size_bytes = size_gb_decimal * DECIMAL_GB
    size_gib = size_bytes / BINARY_GIB
    effective_decrypt = aes_gcm_per_core_gb_s * decrypt_threads
    t_read = size_gb_decimal / storage_read_gb_s
    t_dec = size_gb_decimal / effective_decrypt

    # Pipelined wall time: max stage + (1 - overlap) * min stage
    t_max = max(t_read, t_dec)
    t_min = min(t_read, t_dec)
    t_total = t_max + (1.0 - pipeline_overlap) * t_min
    bottleneck = "storage_io" if t_read >= t_dec else "aes_gcm_cpu"

    return StreamingDecryptEstimate(
        artefact_name=artefact_name,
        size_gb_decimal=round(size_gb_decimal, 3),
        size_gib_binary=round(size_gib, 3),
        storage_read_gb_s=storage_read_gb_s,
        aes_gcm_core_gb_s=aes_gcm_per_core_gb_s,
        decrypt_threads=decrypt_threads,
        effective_decrypt_gb_s=round(effective_decrypt, 3),
        storage_read_s=round(t_read, 4),
        decrypt_compute_s=round(t_dec, 4),
        pipelined_total_s=round(t_total, 4),
        bottleneck=bottleneck,
    )
