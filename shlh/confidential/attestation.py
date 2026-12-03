"""CPU + GPU Remote Attestation Verifier and Zero-Trust KMS Key-Release Policy Engine.

Implements an end-to-end cryptographic remote attestation workflow modelling:
  - Confidential VM CPU TEE quotes (Intel TDX v4/v5 MRTD/RTMR or AMD SEV-SNP launch digest)
  - NVIDIA Hopper H100 / Blackwell B200 GPU Confidential Computing SPDM 1.1 / CMA quotes
  - Reference Integrity Manifest (RIM) digest verification and TCB SVN freshness checks
  - Cryptographic cross-binding of KMS challenge nonce, enclave ephemeral public key,
    and GPU evidence digest inside CPU quote report_data (defeating divorced-GPU relay attacks)
  - Zero-trust KMS key release wrapping the weight/adapter DEK to the attested enclave's
    ephemeral ECDH P-384 public key via HKDF-SHA256 + AES-256-GCM.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def _canonical_json_bytes(payload: Dict[str, object]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha384_hex(data: bytes) -> str:
    return hashlib.sha384(data).hexdigest()


def _sign_p384(private_key: ec.EllipticCurvePrivateKey, payload: bytes) -> bytes:
    return private_key.sign(payload, ec.ECDSA(hashes.SHA384()))


def _verify_p384(public_key: ec.EllipticCurvePublicKey, signature: bytes, payload: bytes) -> bool:
    try:
        public_key.verify(signature, payload, ec.ECDSA(hashes.SHA384()))
        return True
    except InvalidSignature:
        return False


def compute_composite_report_data(
    kms_nonce_hex: str,
    enclave_pubkey_der: bytes,
    gpu_quote_digest_hex: str,
) -> str:
    """Compute SHA-384 binding KMS challenge nonce, enclave ephemeral pubkey, and GPU quote hash.

    In Intel TDX (64-byte REPORTDATA) and AMD SEV-SNP (64-byte REPORT_DATA), placing this
    cryptographic commitment into hardware-signed report_data binds the CPU enclave identity,
    the GPU SPDM quote, the freshness challenge, and the key-wrapping target key together.
    """
    h = hashlib.sha384()
    h.update(b"shlh.attest.bind.v1|")
    h.update(kms_nonce_hex.encode("ascii"))
    h.update(b"|")
    h.update(enclave_pubkey_der)
    h.update(b"|")
    h.update(gpu_quote_digest_hex.encode("ascii"))
    return h.hexdigest()


@dataclass(frozen=True)
class CertificateRecord:
    """Minimal signed endorsement certificate in a hardware trust chain (Root -> Intermediate -> Leaf)."""

    subject: str
    issuer: str
    public_key_der: bytes
    signature: bytes  # Signed by issuer's private key over subject|issuer|public_key_der

    def signing_payload(self) -> bytes:
        return self.subject.encode("utf-8") + b"|" + self.issuer.encode("utf-8") + b"|" + self.public_key_der

    def load_public_key(self) -> ec.EllipticCurvePublicKey:
        key = serialization.load_der_public_key(self.public_key_der)
        if not isinstance(key, ec.EllipticCurvePublicKey):
            raise TypeError("Expected EC P-384 public key")
        return key


def verify_cert_chain(
    root_pubkey: ec.EllipticCurvePublicKey,
    chain: Sequence[CertificateRecord],
) -> Tuple[bool, Optional[ec.EllipticCurvePublicKey], str]:
    """Verify Root -> ... -> Leaf endorsement chain using ECDSA P-384."""
    if not chain:
        return False, None, "Empty certificate chain"
    current_issuer_key = root_pubkey
    for idx, cert in enumerate(chain):
        if not _verify_p384(current_issuer_key, cert.signature, cert.signing_payload()):
            return False, None, f"Invalid signature at chain depth {idx} ({cert.subject})"
        current_issuer_key = cert.load_public_key()
    return True, current_issuer_key, f"Verified {len(chain)}-link chain ending at {chain[-1].subject}"


@dataclass(frozen=True)
class CPUTEEQuote:
    """Intel TDX or AMD SEV-SNP hardware-signed attestation quote."""

    tee_type: str  # "INTEL_TDX" | "AMD_SEV_SNP"
    mrtd_or_launch_digest: str  # SHA-384 hex of initial firmware/TD image
    rtmr0_firmware: str
    rtmr1_kernel_initrd: str
    rtmr2_runtime_config: str
    rtmr3_workload_manifest: str
    report_data_hex: str  # SHA-384 commitment (nonce || enclave_pubkey || gpu_quote_hash)
    tcb_svn: Tuple[int, int, int]
    debug_enabled: bool
    smt_enabled: bool
    issued_at_epoch: int
    cert_chain: Tuple[CertificateRecord, ...]
    signature: bytes

    def body_dict(self) -> Dict[str, object]:
        return {
            "tee_type": self.tee_type,
            "mrtd_or_launch_digest": self.mrtd_or_launch_digest,
            "rtmr0_firmware": self.rtmr0_firmware,
            "rtmr1_kernel_initrd": self.rtmr1_kernel_initrd,
            "rtmr2_runtime_config": self.rtmr2_runtime_config,
            "rtmr3_workload_manifest": self.rtmr3_workload_manifest,
            "report_data_hex": self.report_data_hex,
            "tcb_svn": list(self.tcb_svn),
            "debug_enabled": self.debug_enabled,
            "smt_enabled": self.smt_enabled,
            "issued_at_epoch": self.issued_at_epoch,
        }

    def body_bytes(self) -> bytes:
        return _canonical_json_bytes(self.body_dict())


@dataclass(frozen=True)
class GPUCCQuote:
    """NVIDIA H100 / B200 GPU Confidential Computing SPDM 1.1 / CMA attestation report."""

    gpu_arch: str  # "H100_SXM5" | "H100_PCIe" | "B200_SXM6" | "GB200"
    gpu_uuid: str
    cc_mode: str  # "ON" | "DEVTOOLS" | "OFF"
    ppcie_mode: str  # "ON" | "OFF"
    driver_rim_hash: str
    vbios_rim_hash: str
    spdm_nonce_hex: str
    fw_svn: Tuple[int, int]
    ocsp_status: str  # "GOOD" | "REVOKED" | "STALE"
    ocsp_age_hours: float
    issued_at_epoch: int
    cert_chain: Tuple[CertificateRecord, ...]
    signature: bytes

    def body_dict(self) -> Dict[str, object]:
        return {
            "gpu_arch": self.gpu_arch,
            "gpu_uuid": self.gpu_uuid,
            "cc_mode": self.cc_mode,
            "ppcie_mode": self.ppcie_mode,
            "driver_rim_hash": self.driver_rim_hash,
            "vbios_rim_hash": self.vbios_rim_hash,
            "spdm_nonce_hex": self.spdm_nonce_hex,
            "fw_svn": list(self.fw_svn),
            "ocsp_status": self.ocsp_status,
            "ocsp_age_hours": self.ocsp_age_hours,
            "issued_at_epoch": self.issued_at_epoch,
        }

    def body_bytes(self) -> bytes:
        return _canonical_json_bytes(self.body_dict())

    def digest_hex(self) -> str:
        return _sha384_hex(self.body_bytes() + self.signature)


@dataclass(frozen=True)
class AttestationEvidenceBundle:
    """Composite CPU + GPU evidence submitted to the Zero-Trust KMS."""

    challenge_nonce_hex: str
    enclave_ephemeral_pubkey_der: bytes
    cpu_quote: CPUTEEQuote
    gpu_quotes: Tuple[GPUCCQuote, ...]


@dataclass(frozen=True)
class ReferenceIntegrityManifest:
    """Golden measurements and minimum TCB security versions approved by change control."""

    manifest_id: str
    allowed_tee_types: Tuple[str, ...]
    approved_mrtd_digests: Tuple[str, ...]
    approved_rtmr1_kernels: Tuple[str, ...]
    approved_rtmr2_configs: Tuple[str, ...]
    approved_rtmr3_workloads: Tuple[str, ...]
    min_cpu_tcb_svn: Tuple[int, int, int]
    allowed_gpu_archs: Tuple[str, ...]
    approved_driver_rims: Tuple[str, ...]
    approved_vbios_rims: Tuple[str, ...]
    min_gpu_fw_svn: Tuple[int, int]
    require_ppcie_multi_gpu: bool = True
    require_smt_disabled: bool = False
    max_quote_age_s: int = 120
    max_ocsp_age_hours: float = 24.0


@dataclass(frozen=True)
class VerificationCheck:
    """Individual cryptographic or policy verification result."""

    check_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class KeyReleaseDecision:
    """Structured KMS zero-trust key-release decision and wrapped DEK (if approved)."""

    approved: bool
    reason_summary: str
    enclave_binding_hash: str
    checks: Tuple[VerificationCheck, ...]
    kms_ephemeral_pubkey_der: Optional[bytes] = None
    wrap_nonce: Optional[bytes] = None
    wrapped_dek_for_enclave: Optional[bytes] = None

    @property
    def failed_checks(self) -> List[VerificationCheck]:
        return [c for c in self.checks if not c.passed]

    def to_audit_dict(self) -> Dict[str, object]:
        return {
            "approved": self.approved,
            "reason_summary": self.reason_summary,
            "enclave_binding_hash": self.enclave_binding_hash,
            "checks_passed": sum(1 for c in self.checks if c.passed),
            "checks_total": len(self.checks),
            "failed_check_names": [c.check_name for c in self.failed_checks],
            "checks": [
                {"name": c.check_name, "passed": c.passed, "detail": c.detail}
                for c in self.checks
            ],
        }


class ZeroTrustKMS:
    """Attestation-gated KMS that releases DEKs strictly to verified CPU+GPU TEEs."""

    def __init__(
        self,
        rim: ReferenceIntegrityManifest,
        cpu_root_pubkey: ec.EllipticCurvePublicKey,
        gpu_root_pubkey: ec.EllipticCurvePublicKey,
        kms_id: str = "aldermoor-hsm-kms-01",
    ) -> None:
        self.rim = rim
        self.cpu_root_pubkey = cpu_root_pubkey
        self.gpu_root_pubkey = gpu_root_pubkey
        self.kms_id = kms_id
        self._active_nonces: Dict[str, int] = {}
        self._consumed_nonces: set[str] = set()

    def issue_challenge_nonce(self, now_epoch: int, deterministic_nonce_hex: Optional[str] = None) -> str:
        """Issue a fresh single-use 256-bit challenge nonce for remote attestation."""
        nonce_hex = deterministic_nonce_hex if deterministic_nonce_hex is not None else secrets.token_hex(32)
        if nonce_hex in self._consumed_nonces:
            raise ValueError("Nonce has already been consumed")
        self._active_nonces[nonce_hex] = now_epoch
        return nonce_hex

    def verify_and_release_dek(
        self,
        evidence: AttestationEvidenceBundle,
        target_dek: bytes,
        now_epoch: int,
    ) -> KeyReleaseDecision:
        """Verify CPU quote, all GPU quotes, RIMs, TCB freshness, cross-binding, and wrap DEK."""
        checks: List[VerificationCheck] = []
        nonce = evidence.challenge_nonce_hex

        # 1. Single-use challenge nonce freshness & replay resistance
        if nonce in self._consumed_nonces:
            checks.append(VerificationCheck("nonce_replay_guard", False, "Challenge nonce already consumed (replay detected)"))
        elif nonce not in self._active_nonces:
            checks.append(VerificationCheck("nonce_replay_guard", False, "Unknown challenge nonce not issued by this KMS"))
        else:
            nonce_age = now_epoch - self._active_nonces[nonce]
            fresh = 0 <= nonce_age <= self.rim.max_quote_age_s
            checks.append(
                VerificationCheck(
                    "nonce_replay_guard",
                    fresh,
                    f"Issued nonce age {nonce_age}s (limit {self.rim.max_quote_age_s}s)",
                )
            )
            # Consume nonce immediately upon presentation so replays fail even after failed attempts
            del self._active_nonces[nonce]
            self._consumed_nonces.add(nonce)

        # 2. CPU hardware certificate chain + ECDSA P-384 quote signature
        cpu_q = evidence.cpu_quote
        chain_ok, cpu_leaf_key, chain_msg = verify_cert_chain(self.cpu_root_pubkey, cpu_q.cert_chain)
        checks.append(VerificationCheck("cpu_cert_chain", chain_ok, chain_msg))

        sig_ok = (
            chain_ok
            and cpu_leaf_key is not None
            and _verify_p384(cpu_leaf_key, cpu_q.signature, cpu_q.body_bytes())
        )
        checks.append(
            VerificationCheck(
                "cpu_quote_signature",
                sig_ok,
                "CPU TEE ECDSA P-384 quote signature valid" if sig_ok else "CPU TEE quote signature verification failed",
            )
        )

        # 3. CPU TEE type, debug bit, SMT policy, quote freshness, TCB SVN
        checks.append(
            VerificationCheck(
                "cpu_tee_type",
                cpu_q.tee_type in self.rim.allowed_tee_types,
                f"TEE type {cpu_q.tee_type}",
            )
        )
        checks.append(
            VerificationCheck(
                "cpu_debug_disabled",
                not cpu_q.debug_enabled,
                "TD/SEV debug attribute is OFF" if not cpu_q.debug_enabled else "FATAL: TEE debug mode is ENABLED",
            )
        )
        if self.rim.require_smt_disabled:
            checks.append(
                VerificationCheck(
                    "cpu_smt_disabled",
                    not cpu_q.smt_enabled,
                    "SMT disabled per side-channel policy" if not cpu_q.smt_enabled else "SMT enabled violates policy",
                )
            )
        cpu_age = now_epoch - cpu_q.issued_at_epoch
        checks.append(
            VerificationCheck(
                "cpu_quote_freshness",
                0 <= cpu_age <= self.rim.max_quote_age_s,
                f"CPU quote age {cpu_age}s (limit {self.rim.max_quote_age_s}s)",
            )
        )
        checks.append(
            VerificationCheck(
                "cpu_tcb_svn",
                cpu_q.tcb_svn >= self.rim.min_cpu_tcb_svn,
                f"CPU TCB SVN {cpu_q.tcb_svn} >= min {self.rim.min_cpu_tcb_svn}",
            )
        )

        # 4. CPU measurements (MRTD + RTMR1..3) against RIM
        mrtd_ok = cpu_q.mrtd_or_launch_digest in self.rim.approved_mrtd_digests
        rtmr1_ok = cpu_q.rtmr1_kernel_initrd in self.rim.approved_rtmr1_kernels
        rtmr2_ok = cpu_q.rtmr2_runtime_config in self.rim.approved_rtmr2_configs
        rtmr3_ok = cpu_q.rtmr3_workload_manifest in self.rim.approved_rtmr3_workloads
        checks.append(
            VerificationCheck(
                "cpu_rim_measurements",
                mrtd_ok and rtmr1_ok and rtmr2_ok and rtmr3_ok,
                f"MRTD={mrtd_ok}, RTMR1={rtmr1_ok}, RTMR2={rtmr2_ok}, RTMR3={rtmr3_ok}",
            )
        )

        # 5. GPU presence and per-GPU SPDM/CMA verification
        if not evidence.gpu_quotes:
            checks.append(VerificationCheck("gpu_quotes_present", False, "No GPU CC quotes supplied"))
            gpu_aggregate_digest = _sha384_hex(b"NO_GPU")
        else:
            checks.append(
                VerificationCheck(
                    "gpu_quotes_present",
                    True,
                    f"{len(evidence.gpu_quotes)} GPU CC quote(s) supplied",
                )
            )
            agg_hasher = hashlib.sha384()
            multi_gpu = len(evidence.gpu_quotes) > 1
            for idx, gq in enumerate(evidence.gpu_quotes):
                prefix = f"gpu[{idx}]"
                agg_hasher.update(gq.digest_hex().encode("ascii"))

                g_chain_ok, g_leaf_key, g_chain_msg = verify_cert_chain(self.gpu_root_pubkey, gq.cert_chain)
                checks.append(VerificationCheck(f"{prefix}_cert_chain", g_chain_ok, g_chain_msg))

                g_sig_ok = (
                    g_chain_ok
                    and g_leaf_key is not None
                    and _verify_p384(g_leaf_key, gq.signature, gq.body_bytes())
                )
                checks.append(
                    VerificationCheck(
                        f"{prefix}_spdm_signature",
                        g_sig_ok,
                        "GPU SPDM ECDSA P-384 quote valid" if g_sig_ok else "GPU SPDM quote signature invalid",
                    )
                )
                checks.append(
                    VerificationCheck(
                        f"{prefix}_cc_mode_strict_on",
                        gq.cc_mode == "ON",
                        f"GPU CC mode={gq.cc_mode} (must be ON; DEVTOOLS/OFF forbidden)",
                    )
                )
                checks.append(
                    VerificationCheck(
                        f"{prefix}_arch_allowed",
                        gq.gpu_arch in self.rim.allowed_gpu_archs,
                        f"GPU arch={gq.gpu_arch}",
                    )
                )
                if multi_gpu and self.rim.require_ppcie_multi_gpu:
                    checks.append(
                        VerificationCheck(
                            f"{prefix}_multi_gpu_ppcie_nvlink",
                            gq.ppcie_mode == "ON",
                            f"Multi-GPU Protected PCIe / NVLink CC={gq.ppcie_mode}",
                        )
                    )
                rim_ok = (
                    gq.driver_rim_hash in self.rim.approved_driver_rims
                    and gq.vbios_rim_hash in self.rim.approved_vbios_rims
                )
                checks.append(
                    VerificationCheck(
                        f"{prefix}_rim_match",
                        rim_ok,
                        f"driver_rim={gq.driver_rim_hash[:12]}.. vbios_rim={gq.vbios_rim_hash[:12]}..",
                    )
                )
                checks.append(
                    VerificationCheck(
                        f"{prefix}_fw_svn",
                        gq.fw_svn >= self.rim.min_gpu_fw_svn,
                        f"GPU FW SVN {gq.fw_svn} >= min {self.rim.min_gpu_fw_svn}",
                    )
                )
                ocsp_ok = gq.ocsp_status == "GOOD" and 0.0 <= gq.ocsp_age_hours <= self.rim.max_ocsp_age_hours
                checks.append(
                    VerificationCheck(
                        f"{prefix}_ocsp_revocation",
                        ocsp_ok,
                        f"OCSP status={gq.ocsp_status}, age={gq.ocsp_age_hours}h",
                    )
                )
                spdm_nonce_ok = hmac.compare_digest(gq.spdm_nonce_hex, nonce)
                checks.append(
                    VerificationCheck(
                        f"{prefix}_spdm_nonce_match",
                        spdm_nonce_ok,
                        "GPU SPDM nonce matches KMS challenge" if spdm_nonce_ok else "GPU SPDM nonce mismatch",
                    )
                )
            gpu_aggregate_digest = agg_hasher.hexdigest()

        # 6. Cryptographic cross-binding inside CPU report_data (defeats divorced CPU/GPU relay)
        expected_report_data = compute_composite_report_data(
            kms_nonce_hex=nonce,
            enclave_pubkey_der=evidence.enclave_ephemeral_pubkey_der,
            gpu_quote_digest_hex=gpu_aggregate_digest,
        )
        cross_bind_ok = hmac.compare_digest(cpu_q.report_data_hex, expected_report_data)
        checks.append(
            VerificationCheck(
                "cpu_gpu_pubkey_cross_binding",
                cross_bind_ok,
                "CPU report_data cryptographically commits to nonce, enclave pubkey, and GPU quote digest"
                if cross_bind_ok
                else "FATAL: CPU report_data mismatch (possible relay or key-substitution attack)",
            )
        )

        # Deterministic composite enclave binding hash for envelope AAD
        enclave_binding_hash = _sha384_hex(
            (cpu_q.mrtd_or_launch_digest + "|" + cpu_q.rtmr3_workload_manifest + "|" + gpu_aggregate_digest).encode("ascii")
        )[:32]

        all_passed = all(c.passed for c in checks)
        if not all_passed:
            failed_names = ", ".join(c.check_name for c in checks if not c.passed)
            return KeyReleaseDecision(
                approved=False,
                reason_summary=f"DENIED: failed {failed_names}",
                enclave_binding_hash=enclave_binding_hash,
                checks=tuple(checks),
            )

        # 7. Wrap DEK to enclave's attested ephemeral ECDH P-384 public key
        enclave_pub = serialization.load_der_public_key(evidence.enclave_ephemeral_pubkey_der)
        if not isinstance(enclave_pub, ec.EllipticCurvePublicKey):
            raise TypeError("Enclave ephemeral key must be EC P-384")
        kms_eph_priv = ec.generate_private_key(ec.SECP384R1())
        kms_eph_pub_der = kms_eph_priv.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        shared_secret = kms_eph_priv.exchange(ec.ECDH(), enclave_pub)
        wrap_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=bytes.fromhex(nonce),
            info=f"shlh-kms-release|{self.kms_id}|{enclave_binding_hash}".encode("utf-8"),
        ).derive(shared_secret)
        wrap_nonce = secrets.token_bytes(12)
        wrapped_dek = AESGCM(wrap_key).encrypt(
            wrap_nonce,
            target_dek,
            enclave_binding_hash.encode("ascii"),
        )

        return KeyReleaseDecision(
            approved=True,
            reason_summary="APPROVED: CPU+GPU hardware quotes, RIMs, TCB SVNs, OCSP, and cross-binding verified",
            enclave_binding_hash=enclave_binding_hash,
            checks=tuple(checks),
            kms_ephemeral_pubkey_der=kms_eph_pub_der,
            wrap_nonce=wrap_nonce,
            wrapped_dek_for_enclave=wrapped_dek,
        )


def enclave_unwrap_released_dek(
    enclave_eph_priv: ec.EllipticCurvePrivateKey,
    decision: KeyReleaseDecision,
    challenge_nonce_hex: str,
    kms_id: str = "aldermoor-hsm-kms-01",
) -> bytes:
    """Inside the CVM enclave, derive the ECDH transport key and unwrap the KMS-released DEK."""
    if not decision.approved or decision.kms_ephemeral_pubkey_der is None or decision.wrap_nonce is None or decision.wrapped_dek_for_enclave is None:
        raise PermissionError(f"Key release not approved: {decision.reason_summary}")
    kms_pub = serialization.load_der_public_key(decision.kms_ephemeral_pubkey_der)
    if not isinstance(kms_pub, ec.EllipticCurvePublicKey):
        raise TypeError("Expected EC P-384 KMS ephemeral public key")
    shared_secret = enclave_eph_priv.exchange(ec.ECDH(), kms_pub)
    wrap_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=bytes.fromhex(challenge_nonce_hex),
        info=f"shlh-kms-release|{kms_id}|{decision.enclave_binding_hash}".encode("utf-8"),
    ).derive(shared_secret)
    return AESGCM(wrap_key).decrypt(
        decision.wrap_nonce,
        decision.wrapped_dek_for_enclave,
        decision.enclave_binding_hash.encode("ascii"),
    )


@dataclass
class SyntheticAttestationTestbed:
    """Self-contained synthetic hardware PKI (CPU Root + GPU Root) and golden RIM for T0 labs."""

    cpu_root_priv: ec.EllipticCurvePrivateKey
    cpu_leaf_priv: ec.EllipticCurvePrivateKey
    cpu_cert_chain: Tuple[CertificateRecord, ...]
    gpu_root_priv: ec.EllipticCurvePrivateKey
    gpu_leaf_priv: ec.EllipticCurvePrivateKey
    gpu_cert_chain: Tuple[CertificateRecord, ...]
    rim: ReferenceIntegrityManifest
    golden_mrtd: str
    golden_rtmr0: str
    golden_rtmr1: str
    golden_rtmr2: str
    golden_rtmr3: str
    golden_driver_rim: str
    golden_vbios_rim: str

    def make_kms(self, kms_id: str = "aldermoor-hsm-kms-01") -> ZeroTrustKMS:
        return ZeroTrustKMS(
            rim=self.rim,
            cpu_root_pubkey=self.cpu_root_priv.public_key(),
            gpu_root_pubkey=self.gpu_root_priv.public_key(),
            kms_id=kms_id,
        )

    def build_evidence(
        self,
        challenge_nonce_hex: str,
        now_epoch: int,
        tee_type: str = "INTEL_TDX",
        gpu_arch: str = "B200_SXM6",
        num_gpus: int = 4,
        cc_mode: str = "ON",
        ppcie_mode: str = "ON",
        debug_enabled: bool = False,
        smt_enabled: bool = False,
        cpu_tcb_svn: Tuple[int, int, int] = (4, 2, 1),
        gpu_fw_svn: Tuple[int, int] = (3, 5),
        ocsp_status: str = "GOOD",
        ocsp_age_hours: float = 2.5,
        override_driver_rim: Optional[str] = None,
        override_gpu_nonce: Optional[str] = None,
        break_cross_binding: bool = False,
        quote_age_offset_s: int = 5,
    ) -> Tuple[AttestationEvidenceBundle, ec.EllipticCurvePrivateKey]:
        """Construct genuine ECDSA P-384 signed CPU+GPU quotes with optional fault injection."""
        enclave_eph_priv = ec.generate_private_key(ec.SECP384R1())
        enclave_pub_der = enclave_eph_priv.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        gpu_quotes: List[GPUCCQuote] = []
        agg_hasher = hashlib.sha384()
        for idx in range(num_gpus):
            gq_draft = GPUCCQuote(
                gpu_arch=gpu_arch,
                gpu_uuid=f"GPU-SYNTH-{gpu_arch}-{idx:02d}",
                cc_mode=cc_mode,
                ppcie_mode=ppcie_mode,
                driver_rim_hash=override_driver_rim or self.golden_driver_rim,
                vbios_rim_hash=self.golden_vbios_rim,
                spdm_nonce_hex=override_gpu_nonce or challenge_nonce_hex,
                fw_svn=gpu_fw_svn,
                ocsp_status=ocsp_status,
                ocsp_age_hours=ocsp_age_hours,
                issued_at_epoch=now_epoch - quote_age_offset_s,
                cert_chain=self.gpu_cert_chain,
                signature=b"",
            )
            sig = _sign_p384(self.gpu_leaf_priv, gq_draft.body_bytes())
            gq = GPUCCQuote(
                gpu_arch=gq_draft.gpu_arch,
                gpu_uuid=gq_draft.gpu_uuid,
                cc_mode=gq_draft.cc_mode,
                ppcie_mode=gq_draft.ppcie_mode,
                driver_rim_hash=gq_draft.driver_rim_hash,
                vbios_rim_hash=gq_draft.vbios_rim_hash,
                spdm_nonce_hex=gq_draft.spdm_nonce_hex,
                fw_svn=gq_draft.fw_svn,
                ocsp_status=gq_draft.ocsp_status,
                ocsp_age_hours=gq_draft.ocsp_age_hours,
                issued_at_epoch=gq_draft.issued_at_epoch,
                cert_chain=gq_draft.cert_chain,
                signature=sig,
            )
            gpu_quotes.append(gq)
            agg_hasher.update(gq.digest_hex().encode("ascii"))

        gpu_agg_digest = agg_hasher.hexdigest()
        if break_cross_binding:
            # Simulates divorced CPU/GPU relay: CPU report_data commits to a different GPU quote
            fake_gpu_digest = _sha384_hex(b"OTHER_HOST_UNTRUSTED_GPU")
            report_data = compute_composite_report_data(challenge_nonce_hex, enclave_pub_der, fake_gpu_digest)
        else:
            report_data = compute_composite_report_data(challenge_nonce_hex, enclave_pub_der, gpu_agg_digest)

        cpu_draft = CPUTEEQuote(
            tee_type=tee_type,
            mrtd_or_launch_digest=self.golden_mrtd,
            rtmr0_firmware=self.golden_rtmr0,
            rtmr1_kernel_initrd=self.golden_rtmr1,
            rtmr2_runtime_config=self.golden_rtmr2,
            rtmr3_workload_manifest=self.golden_rtmr3,
            report_data_hex=report_data,
            tcb_svn=cpu_tcb_svn,
            debug_enabled=debug_enabled,
            smt_enabled=smt_enabled,
            issued_at_epoch=now_epoch - quote_age_offset_s,
            cert_chain=self.cpu_cert_chain,
            signature=b"",
        )
        cpu_sig = _sign_p384(self.cpu_leaf_priv, cpu_draft.body_bytes())
        cpu_quote = CPUTEEQuote(
            tee_type=cpu_draft.tee_type,
            mrtd_or_launch_digest=cpu_draft.mrtd_or_launch_digest,
            rtmr0_firmware=cpu_draft.rtmr0_firmware,
            rtmr1_kernel_initrd=cpu_draft.rtmr1_kernel_initrd,
            rtmr2_runtime_config=cpu_draft.rtmr2_runtime_config,
            rtmr3_workload_manifest=cpu_draft.rtmr3_workload_manifest,
            report_data_hex=cpu_draft.report_data_hex,
            tcb_svn=cpu_draft.tcb_svn,
            debug_enabled=cpu_draft.debug_enabled,
            smt_enabled=cpu_draft.smt_enabled,
            issued_at_epoch=cpu_draft.issued_at_epoch,
            cert_chain=cpu_draft.cert_chain,
            signature=cpu_sig,
        )

        bundle = AttestationEvidenceBundle(
            challenge_nonce_hex=challenge_nonce_hex,
            enclave_ephemeral_pubkey_der=enclave_pub_der,
            cpu_quote=cpu_quote,
            gpu_quotes=tuple(gpu_quotes),
        )
        return bundle, enclave_eph_priv


def _make_cert(
    subject: str,
    issuer: str,
    subject_pub: ec.EllipticCurvePublicKey,
    issuer_priv: ec.EllipticCurvePrivateKey,
) -> CertificateRecord:
    pub_der = subject_pub.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    payload = subject.encode("utf-8") + b"|" + issuer.encode("utf-8") + b"|" + pub_der
    sig = _sign_p384(issuer_priv, payload)
    return CertificateRecord(subject=subject, issuer=issuer, public_key_der=pub_der, signature=sig)


def build_synthetic_pki_and_enclave() -> SyntheticAttestationTestbed:
    """Create a complete synthetic P-384 hardware PKI and golden RIM for CPU+GPU CC labs."""
    cpu_root = ec.generate_private_key(ec.SECP384R1())
    cpu_inter = ec.generate_private_key(ec.SECP384R1())
    cpu_leaf = ec.generate_private_key(ec.SECP384R1())
    cpu_chain = (
        _make_cert("Synthetic-TDX-PCK-Intermediate-CA", "Synthetic-CPU-Hardware-Root-CA", cpu_inter.public_key(), cpu_root),
        _make_cert("Synthetic-TDX-Platform-PCK-Leaf", "Synthetic-TDX-PCK-Intermediate-CA", cpu_leaf.public_key(), cpu_inter),
    )

    gpu_root = ec.generate_private_key(ec.SECP384R1())
    gpu_inter = ec.generate_private_key(ec.SECP384R1())
    gpu_leaf = ec.generate_private_key(ec.SECP384R1())
    gpu_chain = (
        _make_cert("Synthetic-GPU-FW-Attestation-CA", "Synthetic-GPU-Hardware-Root-CA", gpu_inter.public_key(), gpu_root),
        _make_cert("Synthetic-GPU-Device-AK-Leaf", "Synthetic-GPU-FW-Attestation-CA", gpu_leaf.public_key(), gpu_inter),
    )

    golden_mrtd = _sha384_hex(b"aldermoor-tdx-ovmf-2026.11-signed")
    golden_rtmr0 = _sha384_hex(b"aldermoor-acpi-efi-config-v2")
    golden_rtmr1 = _sha384_hex(b"linux-6.12-cvm-hardened-initrd-v4")
    golden_rtmr2 = _sha384_hex(b"vllm-0.12-cc-policy-egress-deny-all")
    golden_rtmr3 = _sha384_hex(b"manifest-gemma4-31b-fp8-sha384-locked")
    golden_driver_rim = _sha384_hex(b"nvidia-cc-driver-570.124-rim-v1")
    golden_vbios_rim = _sha384_hex(b"nvidia-b200-h100-vbios-96.00.89-rim-v1")

    rim = ReferenceIntegrityManifest(
        manifest_id="RIM-ALDERMOOR-2026-12",
        allowed_tee_types=("INTEL_TDX", "AMD_SEV_SNP"),
        approved_mrtd_digests=(golden_mrtd,),
        approved_rtmr1_kernels=(golden_rtmr1,),
        approved_rtmr2_configs=(golden_rtmr2,),
        approved_rtmr3_workloads=(golden_rtmr3,),
        min_cpu_tcb_svn=(4, 1, 0),
        allowed_gpu_archs=("H100_SXM5", "B200_SXM6"),
        approved_driver_rims=(golden_driver_rim,),
        approved_vbios_rims=(golden_vbios_rim,),
        min_gpu_fw_svn=(3, 4),
        require_ppcie_multi_gpu=True,
        require_smt_disabled=True,
        max_quote_age_s=120,
        max_ocsp_age_hours=24.0,
    )

    return SyntheticAttestationTestbed(
        cpu_root_priv=cpu_root,
        cpu_leaf_priv=cpu_leaf,
        cpu_cert_chain=cpu_chain,
        gpu_root_priv=gpu_root,
        gpu_leaf_priv=gpu_leaf,
        gpu_cert_chain=gpu_chain,
        rim=rim,
        golden_mrtd=golden_mrtd,
        golden_rtmr0=golden_rtmr0,
        golden_rtmr1=golden_rtmr1,
        golden_rtmr2=golden_rtmr2,
        golden_rtmr3=golden_rtmr3,
        golden_driver_rim=golden_driver_rim,
        golden_vbios_rim=golden_vbios_rim,
    )
