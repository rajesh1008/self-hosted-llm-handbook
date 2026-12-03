"""Privacy-compliant replayable request records, payload escrow, and offline replay.

Implements the canonical replayable request-record schema, envelope-encrypted
payload escrow with crypto-shredding, storage-budget calculators (distinguishing
decimal GB from binary GiB), and deterministic offline replay evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import json
import re
from typing import Any, Callable, Sequence

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_EMAIL_OR_PAN_RE = re.compile(
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z]{5}[0-9]{4}[A-Z])"
)

BYTES_PER_KB_DEC = 1_000
BYTES_PER_MB_DEC = 1_000_000
BYTES_PER_GB_DEC = 1_000_000_000
BYTES_PER_KIB_BIN = 1_024
BYTES_PER_MIB_BIN = 1_048_576
BYTES_PER_GIB_BIN = 1_073_741_824


def sha256_hex(data: bytes | str) -> str:
    """Return lowercase 64-character SHA-256 hex digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialise an object deterministically for hashing and auditing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class SamplingParams:
    """Explicit decoding and sampling configuration pinned per request."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repeat_penalty: float
    max_tokens: int
    seed: int | None
    stop_sequences: tuple[str, ...] = ()
    reasoning_budget: int = 0
    json_schema_sha256: str | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.temperature < 0.0:
            errors.append("temperature must be >= 0.0")
        if not (0.0 < self.top_p <= 1.0):
            errors.append("top_p must lie in (0.0, 1.0]")
        if self.top_k < 0:
            errors.append("top_k must be >= 0 (0 disables top-k)")
        if not (0.0 <= self.min_p <= 1.0):
            errors.append("min_p must lie in [0.0, 1.0]")
        if self.repeat_penalty < 1.0:
            errors.append("repeat_penalty must be >= 1.0")
        if self.max_tokens <= 0:
            errors.append("max_tokens must be > 0")
        if self.reasoning_budget < 0:
            errors.append("reasoning_budget must be >= 0")
        if self.json_schema_sha256 is not None and not _HEX64_RE.match(
            self.json_schema_sha256
        ):
            errors.append("json_schema_sha256 must be a 64-character lowercase hex digest")
        return errors


@dataclass(frozen=True)
class LatencyBreakdown:
    """Per-request latency stages (milliseconds) and token accounting."""

    queue_ms: float
    ttft_ms: float
    prefill_ms: float
    decode_ms: float
    total_ms: float
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_prompt_tokens)

    @property
    def total_generated_tokens(self) -> int:
        return self.completion_tokens + self.reasoning_tokens

    @property
    def prefill_tok_s(self) -> float:
        if self.prefill_ms <= 0.0 or self.uncached_prompt_tokens == 0:
            return 0.0
        return self.uncached_prompt_tokens / (self.prefill_ms / 1000.0)

    @property
    def decode_tok_s(self) -> float:
        if self.decode_ms <= 0.0 or self.total_generated_tokens == 0:
            return 0.0
        return self.total_generated_tokens / (self.decode_ms / 1000.0)

    def validate(self) -> list[str]:
        errors: list[str] = []
        for name in ("queue_ms", "ttft_ms", "prefill_ms", "decode_ms", "total_ms"):
            if getattr(self, name) < 0.0:
                errors.append(f"{name} must be >= 0.0")
        if self.prompt_tokens < 0 or self.cached_prompt_tokens < 0:
            errors.append("prompt_tokens and cached_prompt_tokens must be >= 0")
        if self.cached_prompt_tokens > self.prompt_tokens:
            errors.append("cached_prompt_tokens cannot exceed prompt_tokens")
        if self.completion_tokens < 0 or self.reasoning_tokens < 0:
            errors.append("completion_tokens and reasoning_tokens must be >= 0")
        min_expected_total = self.queue_ms + self.prefill_ms + self.decode_ms
        if self.total_ms + 1e-6 < min_expected_total:
            errors.append(
                f"total_ms ({self.total_ms:.2f}) < queue_ms + prefill_ms + decode_ms ({min_expected_total:.2f})"
            )
        if self.ttft_ms + 1e-6 < self.queue_ms + self.prefill_ms:
            errors.append("ttft_ms cannot be smaller than queue_ms + prefill_ms")
        return errors


@dataclass(frozen=True)
class EscrowPointer:
    """Reference to an envelope-encrypted request/response payload in regional escrow."""

    escrow_uri: str
    kek_id: str
    dek_wrap_sha256: str
    ciphertext_sha256: str
    retention_days: int
    jurisdiction: str
    pii_redacted_preview_hash: str

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.escrow_uri or "://" not in self.escrow_uri:
            errors.append("escrow_uri must be a non-empty scheme URI")
        if _EMAIL_OR_PAN_RE.search(self.escrow_uri):
            errors.append("escrow_uri appears to contain raw PII")
        if not self.kek_id:
            errors.append("kek_id must be non-empty")
        for field_name in ("dek_wrap_sha256", "ciphertext_sha256", "pii_redacted_preview_hash"):
            val = getattr(self, field_name)
            if not _HEX64_RE.match(val):
                errors.append(f"{field_name} must be a 64-character lowercase hex digest")
        if self.retention_days <= 0:
            errors.append("retention_days must be > 0")
        if self.jurisdiction not in {"IN", "EU", "US", "AIRGAP"}:
            errors.append("jurisdiction must be one of IN, EU, US, AIRGAP")
        return errors


@dataclass(frozen=True)
class ReplayableRequestRecord:
    """Privacy-compliant, replayable production inference telemetry record."""

    record_id: str
    timestamp_utc: str
    workload: str
    tenant_id: str
    jurisdiction: str
    model_id: str
    model_sha256: str
    lora_adapter_id: str | None
    lora_sha256: str | None
    engine_name: str
    engine_version: str
    quantisation_recipe: str
    system_prompt_sha256: str
    chat_template_version: str
    tokenizer_sha256: str
    sampling: SamplingParams
    rag_chunk_ids: tuple[str, ...]
    rag_index_sha256: str | None
    tool_schema_sha256: str | None
    latency: LatencyBreakdown
    escrow: EscrowPointer
    output_sha256: str
    finish_reason: str
    schema_valid: bool
    refusal_triggered: bool
    decision_label: str = ""
    slice_tags: tuple[str, ...] = ()

    def canonical_replay_fingerprint(self) -> str:
        """Hash of the exact execution stack and retrieval bindings required for replay."""
        payload = {
            "model_sha256": self.model_sha256,
            "lora_sha256": self.lora_sha256,
            "engine_name": self.engine_name,
            "engine_version": self.engine_version,
            "quantisation_recipe": self.quantisation_recipe,
            "system_prompt_sha256": self.system_prompt_sha256,
            "chat_template_version": self.chat_template_version,
            "tokenizer_sha256": self.tokenizer_sha256,
            "sampling": asdict(self.sampling),
            "rag_chunk_ids": list(self.rag_chunk_ids),
            "rag_index_sha256": self.rag_index_sha256,
            "tool_schema_sha256": self.tool_schema_sha256,
        }
        return sha256_hex(canonical_json(payload))

    def stack_fingerprint(self) -> str:
        """Hash of the serving stack alone (excluding per-request RAG chunks)."""
        payload = {
            "model_sha256": self.model_sha256,
            "lora_sha256": self.lora_sha256,
            "engine_name": self.engine_name,
            "engine_version": self.engine_version,
            "quantisation_recipe": self.quantisation_recipe,
            "system_prompt_sha256": self.system_prompt_sha256,
            "chat_template_version": self.chat_template_version,
            "tokenizer_sha256": self.tokenizer_sha256,
            "sampling": asdict(self.sampling),
            "rag_index_sha256": self.rag_index_sha256,
            "tool_schema_sha256": self.tool_schema_sha256,
        }
        return sha256_hex(canonical_json(payload))

    def to_json_bytes(self) -> bytes:
        return canonical_json(asdict(self)).encode("utf-8")

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.record_id:
            errors.append("record_id must be non-empty")
        if _EMAIL_OR_PAN_RE.search(self.record_id):
            errors.append("record_id must not contain raw PII")
        for field_name in (
            "model_sha256",
            "system_prompt_sha256",
            "tokenizer_sha256",
            "output_sha256",
        ):
            val = getattr(self, field_name)
            if not _HEX64_RE.match(val):
                errors.append(f"{field_name} must be a 64-character lowercase hex digest")
        if self.lora_adapter_id is not None and self.lora_sha256 is None:
            errors.append("lora_sha256 is required whenever lora_adapter_id is set")
        if self.lora_sha256 is not None and not _HEX64_RE.match(self.lora_sha256):
            errors.append("lora_sha256 must be a 64-character lowercase hex digest")
        if self.rag_chunk_ids and self.rag_index_sha256 is None:
            errors.append("rag_index_sha256 is required whenever rag_chunk_ids are recorded")
        if self.rag_index_sha256 is not None and not _HEX64_RE.match(self.rag_index_sha256):
            errors.append("rag_index_sha256 must be a 64-character lowercase hex digest")
        if self.tool_schema_sha256 is not None and not _HEX64_RE.match(self.tool_schema_sha256):
            errors.append("tool_schema_sha256 must be a 64-character lowercase hex digest")
        if self.jurisdiction != self.escrow.jurisdiction:
            errors.append(
                f"jurisdiction mismatch: record={self.jurisdiction} vs escrow={self.escrow.jurisdiction}"
            )
        if self.finish_reason not in {"stop", "length", "tool_calls", "content_filter", "error"}:
            errors.append(f"unexpected finish_reason: {self.finish_reason}")
        errors.extend(self.sampling.validate())
        errors.extend(self.latency.validate())
        errors.extend(self.escrow.validate())
        return errors


class EscrowKeyRevokedError(RuntimeError):
    """Raised when attempting to decrypt an escrowed payload whose KEK was shredded."""


class EscrowIntegrityError(RuntimeError):
    """Raised when ciphertext digest or MAC verification fails on retrieval."""


@dataclass
class _EscrowBlob:
    kek_id: str
    dek_wrap_sha256: str
    ciphertext: bytes
    mac_hex: str
    ciphertext_sha256: str


class PayloadEscrowStore:
    """Deterministic Tier-T0 envelope-encryption escrow simulator.

    Models per-tenant/per-day Key Encryption Keys (KEKs) wrapping per-record
    Data Encryption Keys (DEKs), SHA-256 ciphertext pinning, HMAC integrity
    checks, and cryptographic erasure (crypto-shredding) by KEK deletion.
    Production deployments must use audited KMS/HSM AEAD primitives (AES-256-GCM
    or XChaCha20-Poly1305); this class provides a dependency-free T0 reference.
    """

    def __init__(self) -> None:
        self._keks: dict[str, bytes] = {}
        self._blobs: dict[str, _EscrowBlob] = {}

    def register_kek(self, kek_id: str, master_secret: str) -> None:
        self._keks[kek_id] = hashlib.sha256(
            f"kek::{kek_id}::{master_secret}".encode("utf-8")
        ).digest()

    def shred_kek(self, kek_id: str) -> bool:
        """Irreversibly delete a KEK, rendering all records under it unrecoverable."""
        return self._keks.pop(kek_id, None) is not None

    def has_kek(self, kek_id: str) -> bool:
        return kek_id in self._keks

    @staticmethod
    def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < length:
            block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
            out.extend(block)
            counter += 1
        return bytes(out[:length])

    def seal(
        self,
        record_id: str,
        payload: dict[str, Any],
        kek_id: str,
        jurisdiction: str,
        retention_days: int,
        preview_text: str = "",
    ) -> EscrowPointer:
        if kek_id not in self._keks:
            raise EscrowKeyRevokedError(f"KEK {kek_id!r} is not active")
        kek = self._keks[kek_id]
        plaintext = canonical_json(payload).encode("utf-8")
        nonce = hashlib.sha256(f"nonce::{record_id}".encode("utf-8")).digest()[:16]
        dek = hmac.new(kek, f"dek::{record_id}".encode("utf-8"), hashlib.sha256).digest()
        dek_wrap_sha256 = sha256_hex(hmac.new(kek, dek, hashlib.sha256).digest())
        stream = self._keystream(dek, nonce, len(plaintext))
        ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
        mac_hex = hmac.new(dek, nonce + ciphertext, hashlib.sha256).hexdigest()
        ct_sha256 = sha256_hex(ciphertext)
        uri = f"vault://{jurisdiction.lower()}/escrow/{record_id}"
        self._blobs[uri] = _EscrowBlob(
            kek_id=kek_id,
            dek_wrap_sha256=dek_wrap_sha256,
            ciphertext=ciphertext,
            mac_hex=mac_hex,
            ciphertext_sha256=ct_sha256,
        )
        return EscrowPointer(
            escrow_uri=uri,
            kek_id=kek_id,
            dek_wrap_sha256=dek_wrap_sha256,
            ciphertext_sha256=ct_sha256,
            retention_days=retention_days,
            jurisdiction=jurisdiction,
            pii_redacted_preview_hash=sha256_hex(preview_text),
        )

    def unseal(self, pointer: EscrowPointer, record_id: str) -> dict[str, Any]:
        blob = self._blobs.get(pointer.escrow_uri)
        if blob is None:
            raise KeyError(f"Escrow URI not found: {pointer.escrow_uri}")
        if pointer.kek_id not in self._keks:
            raise EscrowKeyRevokedError(
                f"KEK {pointer.kek_id!r} was crypto-shredded; payload unrecoverable"
            )
        actual_ct_sha = sha256_hex(blob.ciphertext)
        if actual_ct_sha != pointer.ciphertext_sha256:
            raise EscrowIntegrityError(
                f"Ciphertext SHA-256 mismatch for {pointer.escrow_uri}"
            )
        kek = self._keks[pointer.kek_id]
        nonce = hashlib.sha256(f"nonce::{record_id}".encode("utf-8")).digest()[:16]
        dek = hmac.new(kek, f"dek::{record_id}".encode("utf-8"), hashlib.sha256).digest()
        expected_mac = hmac.new(dek, nonce + blob.ciphertext, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_mac, blob.mac_hex):
            raise EscrowIntegrityError(f"MAC verification failed for {pointer.escrow_uri}")
        stream = self._keystream(dek, nonce, len(blob.ciphertext))
        plaintext = bytes(a ^ b for a, b in zip(blob.ciphertext, stream))
        return json.loads(plaintext.decode("utf-8"))

    def tamper_ciphertext(self, escrow_uri: str) -> None:
        """Flip one bit in stored ciphertext to verify integrity detection in tests."""
        blob = self._blobs[escrow_uri]
        ba = bytearray(blob.ciphertext)
        ba[0] ^= 0x01
        blob.ciphertext = bytes(ba)


@dataclass(frozen=True)
class StorageBudgetResult:
    """Explicit decimal (GB) and binary (GiB) telemetry + escrow storage budget."""

    monthly_requests: int
    retention_days: int
    retained_requests: int
    escrowed_requests: int
    metadata_bytes: int
    escrow_payload_bytes: int
    total_bytes: int
    metadata_gb: float
    metadata_gib: float
    escrow_gb: float
    escrow_gib: float
    total_gb: float
    total_gib: float
    estimated_monthly_storage_usd: float


def compute_storage_budget(
    monthly_requests: int,
    record_meta_bytes: int,
    avg_payload_bytes: int,
    retention_days: int = 30,
    compression_ratio: float = 0.35,
    escrow_sample_rate: float = 1.0,
    storage_usd_per_gb_month: float = 0.023,
) -> StorageBudgetResult:
    """Calculate retained request-record metadata and encrypted payload footprint.

    All capacities are reported in both decimal gigabytes (1 GB = 10^9 bytes)
    and binary gibibytes (1 GiB = 2^30 bytes).
    """
    if monthly_requests < 0 or record_meta_bytes <= 0 or avg_payload_bytes < 0:
        raise ValueError("counts and byte sizes must be non-negative (metadata > 0)")
    if retention_days <= 0:
        raise ValueError("retention_days must be > 0")
    if not (0.0 < compression_ratio <= 1.0):
        raise ValueError("compression_ratio must lie in (0.0, 1.0]")
    if not (0.0 <= escrow_sample_rate <= 1.0):
        raise ValueError("escrow_sample_rate must lie in [0.0, 1.0]")

    retained_requests = round(monthly_requests * (retention_days / 30.0))
    escrowed_requests = round(retained_requests * escrow_sample_rate)
    metadata_bytes = retained_requests * record_meta_bytes
    compressed_payload_bytes = round(avg_payload_bytes * compression_ratio)
    # Add 64 bytes per escrowed payload for AEAD nonce + tag + envelope header
    escrow_payload_bytes = escrowed_requests * (compressed_payload_bytes + 64)
    total_bytes = metadata_bytes + escrow_payload_bytes

    metadata_gb = metadata_bytes / BYTES_PER_GB_DEC
    metadata_gib = metadata_bytes / BYTES_PER_GIB_BIN
    escrow_gb = escrow_payload_bytes / BYTES_PER_GB_DEC
    escrow_gib = escrow_payload_bytes / BYTES_PER_GIB_BIN
    total_gb = total_bytes / BYTES_PER_GB_DEC
    total_gib = total_bytes / BYTES_PER_GIB_BIN
    monthly_usd = total_gb * storage_usd_per_gb_month

    return StorageBudgetResult(
        monthly_requests=monthly_requests,
        retention_days=retention_days,
        retained_requests=retained_requests,
        escrowed_requests=escrowed_requests,
        metadata_bytes=metadata_bytes,
        escrow_payload_bytes=escrow_payload_bytes,
        total_bytes=total_bytes,
        metadata_gb=metadata_gb,
        metadata_gib=metadata_gib,
        escrow_gb=escrow_gb,
        escrow_gib=escrow_gib,
        total_gb=total_gb,
        total_gib=total_gib,
        estimated_monthly_storage_usd=monthly_usd,
    )


@dataclass(frozen=True)
class ReplayOutcome:
    """Result of replaying a single request record on a target stack."""

    record_id: str
    classification: str  # EXACT_MATCH | DECISION_EQUIVALENT | DIVERGENT | UNRECOVERABLE
    original_output_sha256: str
    replayed_output_sha256: str | None
    original_decision: str
    replayed_decision: str | None
    schema_valid: bool
    refusal_triggered: bool
    stack_diff_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReplayBatchSummary:
    """Aggregate audit summary for an offline replay job."""

    total_records: int
    replayed_records: int
    unrecoverable_records: int
    exact_match_count: int
    decision_equivalent_count: int
    divergent_count: int
    schema_violation_count: int
    refusal_count: int
    exact_match_rate: float
    decision_equivalence_rate: float
    divergence_rate: float
    schema_violation_rate: float
    outcomes: tuple[ReplayOutcome, ...] = field(default_factory=tuple)


class OfflineReplayEngine:
    """Deterministic Tier-T0 offline replay runner for request-record batches.

    Retrieves escrowed payloads via PayloadEscrowStore, passes each payload and
    pinned context through a deterministic candidate runner callable, and
    classifies outcomes into exact match, decision-equivalent, or divergent.
    """

    def __init__(self, escrow_store: PayloadEscrowStore) -> None:
        self._escrow = escrow_store

    def replay_batch(
        self,
        records: Sequence[ReplayableRequestRecord],
        runner: Callable[[ReplayableRequestRecord, dict[str, Any]], dict[str, Any]],
    ) -> ReplayBatchSummary:
        outcomes: list[ReplayOutcome] = []
        exact = 0
        equiv = 0
        divergent = 0
        unrecoverable = 0
        schema_bad = 0
        refusals = 0

        for rec in records:
            try:
                payload = self._escrow.unseal(rec.escrow, rec.record_id)
            except (EscrowKeyRevokedError, KeyError):
                unrecoverable += 1
                outcomes.append(
                    ReplayOutcome(
                        record_id=rec.record_id,
                        classification="UNRECOVERABLE",
                        original_output_sha256=rec.output_sha256,
                        replayed_output_sha256=None,
                        original_decision=rec.decision_label,
                        replayed_decision=None,
                        schema_valid=False,
                        refusal_triggered=False,
                    )
                )
                continue

            result = runner(rec, payload)
            replayed_text = str(result["output_text"])
            replayed_sha = sha256_hex(replayed_text)
            replayed_decision = str(result.get("decision_label", ""))
            schema_valid = bool(result.get("schema_valid", True))
            refusal_triggered = bool(result.get("refusal_triggered", False))
            diff_fields = tuple(result.get("stack_diff_fields", ()))

            if not schema_valid:
                schema_bad += 1
            if refusal_triggered:
                refusals += 1

            if replayed_sha == rec.output_sha256 and schema_valid:
                cls = "EXACT_MATCH"
                exact += 1
            elif (
                replayed_decision == rec.decision_label
                and schema_valid
                and not refusal_triggered
            ):
                cls = "DECISION_EQUIVALENT"
                equiv += 1
            else:
                cls = "DIVERGENT"
                divergent += 1

            outcomes.append(
                ReplayOutcome(
                    record_id=rec.record_id,
                    classification=cls,
                    original_output_sha256=rec.output_sha256,
                    replayed_output_sha256=replayed_sha,
                    original_decision=rec.decision_label,
                    replayed_decision=replayed_decision,
                    schema_valid=schema_valid,
                    refusal_triggered=refusal_triggered,
                    stack_diff_fields=diff_fields,
                )
            )

        total = len(records)
        replayed = total - unrecoverable
        denom = max(1, replayed)
        return ReplayBatchSummary(
            total_records=total,
            replayed_records=replayed,
            unrecoverable_records=unrecoverable,
            exact_match_count=exact,
            decision_equivalent_count=equiv,
            divergent_count=divergent,
            schema_violation_count=schema_bad,
            refusal_count=refusals,
            exact_match_rate=exact / denom,
            decision_equivalence_rate=(exact + equiv) / denom,
            divergence_rate=divergent / denom,
            schema_violation_rate=schema_bad / denom,
            outcomes=tuple(outcomes),
        )
