"""Privacy-preserving, tamper-evident cryptographic audit log and dual-key legal-hold escrow.

Implements:
- Canonical JSON serialisation for cross-platform deterministic hashing.
- SHA-256 hash-chained append-only inference audit records (zero plaintext prompts by default,
  carrying keyed HMAC-SHA256 prompt commitments instead).
- Domain-separated binary Merkle tree (RFC 6962 style: 0x00 leaf prefix, 0x01 node prefix)
  with O(log2 N) inclusion-proof generation and verification.
- Dual-key (2-of-2 split-custody) legal-hold escrow so neither DPO nor CISO alone can read
  escrowed regulated prompts, using stdlib SHA-256-CTR + HMAC-SHA256 (pedagogical T0 model;
  production deployments substitute FIPS 140-3 AES-256-GCM inside KMS/HSM).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import hmac
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple


GENESIS_DOMAIN = b"SHLH-AUDIT-GENESIS-v1|"
CHAIN_DOMAIN = b"SHLH-AUDIT-CHAIN-v1|"
MERKLE_LEAF_PREFIX = b"\x00"
MERKLE_NODE_PREFIX = b"\x01"


def canonical_json_bytes(obj: Dict[str, object]) -> bytes:
    """Serialise a dictionary deterministically (UTF-8, sorted keys, no extra whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def commit_prompt_hmac(prompt_text: str, tenant_hmac_key: bytes) -> str:
    """Compute a keyed HMAC-SHA256 commitment to a prompt without storing plaintext.

    Using a tenant-scoped HMAC key prevents offline dictionary/rainbow attacks against
    short or stereotyped prompts (such as 'Approve invoice #1042').
    """
    return hmac.new(tenant_hmac_key, prompt_text.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class AuditEvent:
    """Privacy-preserving inference audit event (no plaintext prompt or completion)."""

    seq: int
    timestamp_utc: str
    principal_id: str
    tenant_id: str
    model_digest: str
    profile_fingerprint: str
    policy_decision: str  # "ALLOW", "DENY", "REDACT", "ESCALATE"
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_ms: float
    prompt_commitment_hmac: str
    escrow_ref: Optional[str] = None

    def payload_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ChainedAuditRecord:
    """An AuditEvent bound into an append-only SHA-256 hash chain."""

    event: AuditEvent
    prev_hash: str
    record_hash: str


@dataclass(frozen=True)
class ChainVerificationResult:
    """Verification outcome for an append-only audit chain."""

    valid: bool
    checked_count: int
    first_bad_seq: Optional[int]
    reason: str
    head_hash: str


class AuditChain:
    """Append-only SHA-256 hash-chained audit stream with Merkle checkpointing."""

    def __init__(self, stream_id: str) -> None:
        if not stream_id:
            raise ValueError("stream_id must be non-empty")
        self.stream_id = stream_id
        self.genesis_hash = hashlib.sha256(GENESIS_DOMAIN + stream_id.encode("utf-8")).hexdigest()
        self._records: List[ChainedAuditRecord] = []

    @property
    def records(self) -> Tuple[ChainedAuditRecord, ...]:
        return tuple(self._records)

    @property
    def head_hash(self) -> str:
        return self._records[-1].record_hash if self._records else self.genesis_hash

    def append(self, event: AuditEvent) -> ChainedAuditRecord:
        expected_seq = len(self._records)
        if event.seq != expected_seq:
            raise ValueError(f"Expected seq={expected_seq}, got seq={event.seq}")
        prev = self.head_hash
        rec_hash = compute_chain_hash(prev, event)
        rec = ChainedAuditRecord(event=event, prev_hash=prev, record_hash=rec_hash)
        self._records.append(rec)
        return rec

    def merkle_root(self) -> str:
        if not self._records:
            return self.genesis_hash
        return compute_merkle_root([r.record_hash for r in self._records])

    def merkle_proof(self, index: int) -> "MerkleProof":
        return build_merkle_proof([r.record_hash for r in self._records], index)


def compute_chain_hash(prev_hash: str, event: AuditEvent) -> str:
    """Compute h_i = SHA-256(CHAIN_DOMAIN || prev_hash || canonical_json(event))."""
    h = hashlib.sha256()
    h.update(CHAIN_DOMAIN)
    h.update(prev_hash.encode("ascii"))
    h.update(b"|")
    h.update(canonical_json_bytes(event.payload_dict()))
    return h.hexdigest()


def verify_audit_chain(
    stream_id: str,
    records: Sequence[ChainedAuditRecord],
) -> ChainVerificationResult:
    """Verify sequence monotonicity, genesis linkage, and every SHA-256 record hash."""
    expected_prev = hashlib.sha256(GENESIS_DOMAIN + stream_id.encode("utf-8")).hexdigest()
    for idx, rec in enumerate(records):
        if rec.event.seq != idx:
            return ChainVerificationResult(
                valid=False,
                checked_count=idx,
                first_bad_seq=idx,
                reason=f"SEQUENCE_GAP: expected seq {idx}, found {rec.event.seq}",
                head_hash=expected_prev,
            )
        if rec.prev_hash != expected_prev:
            return ChainVerificationResult(
                valid=False,
                checked_count=idx,
                first_bad_seq=idx,
                reason=f"BROKEN_PREV_HASH at seq {idx}",
                head_hash=expected_prev,
            )
        recomputed = compute_chain_hash(rec.prev_hash, rec.event)
        if not hmac.compare_digest(recomputed, rec.record_hash):
            return ChainVerificationResult(
                valid=False,
                checked_count=idx,
                first_bad_seq=idx,
                reason=f"TAMPERED_PAYLOAD at seq {idx}",
                head_hash=expected_prev,
            )
        expected_prev = rec.record_hash

    return ChainVerificationResult(
        valid=True,
        checked_count=len(records),
        first_bad_seq=None,
        reason="OK",
        head_hash=expected_prev,
    )


def _merkle_leaf_hash(record_hash_hex: str) -> bytes:
    return hashlib.sha256(MERKLE_LEAF_PREFIX + bytes.fromhex(record_hash_hex)).digest()


def _merkle_parent_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(MERKLE_NODE_PREFIX + left + right).digest()


@dataclass(frozen=True)
class MerkleProofStep:
    """One sibling hash step in a binary Merkle inclusion proof."""

    sibling_hex: str
    is_left_sibling: bool


@dataclass(frozen=True)
class MerkleProof:
    """Logarithmic inclusion proof for a single audit record in a Merkle checkpoint."""

    leaf_index: int
    tree_size: int
    leaf_record_hash: str
    root_hex: str
    steps: Tuple[MerkleProofStep, ...]


def compute_merkle_root(record_hashes: Sequence[str]) -> str:
    """Compute a domain-separated binary Merkle root over record hashes."""
    if not record_hashes:
        raise ValueError("Cannot compute Merkle root over empty sequence")
    level = [_merkle_leaf_hash(h) for h in record_hashes]
    while len(level) > 1:
        next_level: List[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            next_level.append(_merkle_parent_hash(left, right))
        level = next_level
    return level[0].hex()


def build_merkle_proof(record_hashes: Sequence[str], index: int) -> MerkleProof:
    """Generate an O(log2 N) Merkle inclusion proof for `record_hashes[index]`."""
    n = len(record_hashes)
    if n == 0:
        raise ValueError("Cannot build Merkle proof for empty sequence")
    if index < 0 or index >= n:
        raise IndexError(f"index {index} out of range for tree size {n}")

    level = [_merkle_leaf_hash(h) for h in record_hashes]
    steps: List[MerkleProofStep] = []
    cur = index
    while len(level) > 1:
        if cur % 2 == 0:
            sibling_idx = cur + 1 if cur + 1 < len(level) else cur
            steps.append(MerkleProofStep(sibling_hex=level[sibling_idx].hex(), is_left_sibling=False))
        else:
            sibling_idx = cur - 1
            steps.append(MerkleProofStep(sibling_hex=level[sibling_idx].hex(), is_left_sibling=True))

        next_level: List[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            next_level.append(_merkle_parent_hash(left, right))
        level = next_level
        cur //= 2

    return MerkleProof(
        leaf_index=index,
        tree_size=n,
        leaf_record_hash=record_hashes[index],
        root_hex=level[0].hex(),
        steps=tuple(steps),
    )


def verify_merkle_proof(proof: MerkleProof, expected_root_hex: str) -> bool:
    """Verify a Merkle inclusion proof against an externally anchored Merkle root."""
    cur = _merkle_leaf_hash(proof.leaf_record_hash)
    for step in proof.steps:
        sibling = bytes.fromhex(step.sibling_hex)
        if step.is_left_sibling:
            cur = _merkle_parent_hash(sibling, cur)
        else:
            cur = _merkle_parent_hash(cur, sibling)
    return hmac.compare_digest(cur.hex(), expected_root_hex)


@dataclass(frozen=True)
class AuditStorageFootprint:
    """Storage and Merkle proof sizing for an inference audit stream."""

    monthly_calls: int
    bytes_per_record: int
    monthly_bytes: int
    monthly_mib: float  # binary MiB (1024^2)
    monthly_mb: float  # decimal MB (1000^2)
    yearly_gib: float  # binary GiB (1024^3)
    yearly_gb: float  # decimal GB (1000^3)
    merkle_tree_height: int
    merkle_proof_bytes: int


def compute_audit_storage_footprint(
    monthly_calls: int,
    bytes_per_record: int = 512,
    checkpoint_batch_size: int = 65_536,
) -> AuditStorageFootprint:
    """Compute exact audit log storage (binary vs decimal units) and Merkle proof size."""
    if monthly_calls < 0 or bytes_per_record <= 0 or checkpoint_batch_size < 1:
        raise ValueError("Invalid audit footprint inputs")

    monthly_bytes = monthly_calls * bytes_per_record
    yearly_bytes = monthly_bytes * 12
    height = 0 if checkpoint_batch_size <= 1 else math.ceil(math.log2(checkpoint_batch_size))
    proof_bytes = height * 32  # 32 bytes per SHA-256 sibling hash

    return AuditStorageFootprint(
        monthly_calls=monthly_calls,
        bytes_per_record=bytes_per_record,
        monthly_bytes=monthly_bytes,
        monthly_mib=monthly_bytes / (1024**2),
        monthly_mb=monthly_bytes / (1000**2),
        yearly_gib=yearly_bytes / (1024**3),
        yearly_gb=yearly_bytes / (1000**3),
        merkle_tree_height=height,
        merkle_proof_bytes=proof_bytes,
    )


# ---------------------------------------------------------------------------
# Dual-Key (2-of-2 Split Custody) Encrypted Legal-Hold Escrow (Tier T0 model)
# ---------------------------------------------------------------------------


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    if len(a) != len(b):
        raise ValueError("Byte strings must have equal length for XOR")
    return bytes(x ^ y for x, y in zip(a, b))


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    """Deterministic SHA-256 counter-mode keystream (stdlib pedagogical T0 cipher)."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _derive_subkeys(content_key: bytes) -> Tuple[bytes, bytes]:
    enc_key = hashlib.sha256(b"SHLH-ESCROW-ENC-v1|" + content_key).digest()
    mac_key = hashlib.sha256(b"SHLH-ESCROW-MAC-v1|" + content_key).digest()
    return enc_key, mac_key


def _wrap_share(share: bytes, custodian_kek: bytes, nonce: bytes, aad: bytes) -> Tuple[bytes, str]:
    ks = _keystream(hashlib.sha256(b"WRAP|" + custodian_kek).digest(), nonce, len(share))
    ct = _xor_bytes(share, ks)
    tag = hmac.new(custodian_kek, nonce + aad + ct, hashlib.sha256).hexdigest()
    return ct, tag


def _unwrap_share(ct: bytes, tag: str, custodian_kek: bytes, nonce: bytes, aad: bytes) -> bytes:
    expected_tag = hmac.new(custodian_kek, nonce + aad + ct, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_tag, tag):
        raise ValueError("Custodian KEK authentication failed; share cannot be unwrapped")
    ks = _keystream(hashlib.sha256(b"WRAP|" + custodian_kek).digest(), nonce, len(ct))
    return _xor_bytes(ct, ks)


@dataclass(frozen=True)
class EscrowEnvelope:
    """Dual-key split-custody legal-hold envelope (requires BOTH DPO and CISO keys to decrypt)."""

    escrow_id: str
    tenant_id: str
    audit_seq: int
    nonce_hex: str
    ciphertext_hex: str
    mac_tag_hex: str
    dpo_wrapped_share_hex: str
    dpo_wrap_tag_hex: str
    ciso_wrapped_share_hex: str
    ciso_wrap_tag_hex: str


def seal_dual_key_escrow(
    escrow_id: str,
    tenant_id: str,
    audit_seq: int,
    plaintext: str,
    dpo_kek: bytes,
    ciso_kek: bytes,
    deterministic_seed: bytes,
) -> EscrowEnvelope:
    """Encrypt a regulated payload under an ephemeral 256-bit key split 2-of-2 across DPO and CISO.

    NOTE: Uses deterministic derivation from `deterministic_seed` for reproducible Tier T0 tests;
    production systems MUST source ephemeral keys and nonces from a CSPRNG / HSM (os.urandom).
    """
    content_key = hashlib.sha256(b"CONTENT-KEY|" + deterministic_seed).digest()
    share_dpo = hashlib.sha256(b"SHARE-DPO|" + deterministic_seed).digest()
    share_ciso = _xor_bytes(content_key, share_dpo)
    nonce = hashlib.sha256(b"NONCE|" + deterministic_seed).digest()[:16]
    aad = f"{escrow_id}|{tenant_id}|{audit_seq}".encode("utf-8")

    enc_key, mac_key = _derive_subkeys(content_key)
    pt_bytes = plaintext.encode("utf-8")
    ct = _xor_bytes(pt_bytes, _keystream(enc_key, nonce, len(pt_bytes)))
    mac_tag = hmac.new(mac_key, nonce + aad + ct, hashlib.sha256).hexdigest()

    dpo_ct, dpo_tag = _wrap_share(share_dpo, dpo_kek, nonce, aad + b"|DPO")
    ciso_ct, ciso_tag = _wrap_share(share_ciso, ciso_kek, nonce, aad + b"|CISO")

    return EscrowEnvelope(
        escrow_id=escrow_id,
        tenant_id=tenant_id,
        audit_seq=audit_seq,
        nonce_hex=nonce.hex(),
        ciphertext_hex=ct.hex(),
        mac_tag_hex=mac_tag,
        dpo_wrapped_share_hex=dpo_ct.hex(),
        dpo_wrap_tag_hex=dpo_tag,
        ciso_wrapped_share_hex=ciso_ct.hex(),
        ciso_wrap_tag_hex=ciso_tag,
    )


def open_dual_key_escrow(
    envelope: EscrowEnvelope,
    dpo_kek: Optional[bytes],
    ciso_kek: Optional[bytes],
) -> str:
    """Decrypt a dual-key escrow envelope only when BOTH DPO and CISO KEKs are presented."""
    if dpo_kek is None or ciso_kek is None:
        raise PermissionError("Dual-custody violation: both DPO and CISO keys are required to open legal-hold escrow.")

    nonce = bytes.fromhex(envelope.nonce_hex)
    aad = f"{envelope.escrow_id}|{envelope.tenant_id}|{envelope.audit_seq}".encode("utf-8")

    share_dpo = _unwrap_share(
        bytes.fromhex(envelope.dpo_wrapped_share_hex),
        envelope.dpo_wrap_tag_hex,
        dpo_kek,
        nonce,
        aad + b"|DPO",
    )
    share_ciso = _unwrap_share(
        bytes.fromhex(envelope.ciso_wrapped_share_hex),
        envelope.ciso_wrap_tag_hex,
        ciso_kek,
        nonce,
        aad + b"|CISO",
    )

    content_key = _xor_bytes(share_dpo, share_ciso)
    enc_key, mac_key = _derive_subkeys(content_key)
    ct = bytes.fromhex(envelope.ciphertext_hex)

    expected_mac = hmac.new(mac_key, nonce + aad + ct, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_mac, envelope.mac_tag_hex):
        raise ValueError("Escrow ciphertext authentication failed (tampered payload or mismatched keys).")

    pt = _xor_bytes(ct, _keystream(enc_key, nonce, len(ct)))
    return pt.decode("utf-8")
