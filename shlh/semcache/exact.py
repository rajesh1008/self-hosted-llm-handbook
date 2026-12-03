"""Layer 1: Tenant-and-epoch-keyed exact response cache and atomic invalidation.

Implements fail-closed canonical request hashing binding:
  (tenant_id, user_role_acl_hash, model_digest, adapter_digest,
   generation_profile_fingerprint, doc_corpus_epoch, canonical_messages)

plus atomic logical epoch invalidation, document tombstone guards, stale
write-back compare-and-swap protection, and byte-exact LRU memory accounting.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence


DOMAIN_PREFIX = "shlh:exact:v1"
_CODE_FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def hash_acl_principals(principals: Iterable[str]) -> str:
    """Return a canonical SHA-256 digest of a user's sorted RBAC/ABAC principals.

    Sorting and deduplicating prevents spurious cache misses when identity
    providers emit role claims in non-deterministic order, while ensuring two
    users in the same tenant with different entitlements never share a bucket.
    """
    cleaned = sorted({unicodedata.normalize("NFKC", p.strip()) for p in principals if p and p.strip()})
    if not cleaned:
        raise ValueError("ACL principal set must not be empty; refuse to hash into a shared unauthenticated bucket.")
    payload = json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b"shlh:acl:v1:" + payload).hexdigest()


def canonicalise_text(text: str, collapse_whitespace: bool = False) -> str:
    """Normalise text deterministically without corrupting fenced code blocks.

    Always applies Unicode NFKC normalisation and converts CRLF/CR to LF.
    When ``collapse_whitespace`` is True, runs of spaces/tabs outside fenced
    code blocks are collapsed to a single space and leading/trailing spaces per
    line are trimmed.
    """
    normalised = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    if not collapse_whitespace:
        return normalised
    parts = _CODE_FENCE_SPLIT_RE.split(normalised)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside fenced code block: preserve indentation verbatim.
            out.append(part)
        else:
            lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in part.split("\n")]
            out.append("\n".join(lines).strip())
    return "\n".join(p for p in out if p != "")


def canonicalise_messages(
    messages: Sequence[Mapping[str, Any]],
    collapse_whitespace: bool = False,
) -> tuple[dict[str, str], ...]:
    """Produce an immutable canonical tuple of chat messages for exact hashing."""
    if not messages:
        raise ValueError("messages must contain at least one message")
    canonical: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        if not role:
            raise ValueError("Every message must include a non-empty 'role'")
        content = canonicalise_text(str(msg.get("content", "")), collapse_whitespace=collapse_whitespace)
        entry: dict[str, str] = {"role": role, "content": content}
        if "name" in msg and msg["name"] is not None:
            entry["name"] = unicodedata.normalize("NFKC", str(msg["name"]).strip())
        canonical.append(entry)
    return tuple(canonical)


@dataclass(frozen=True)
class CacheKeyComponents:
    """All seven mandatory isolation and provenance fields for Layer 1 exact caching."""

    tenant_id: str
    user_role_acl_hash: str
    model_digest: str
    adapter_digest: str
    generation_profile_fingerprint: str
    doc_corpus_epoch: str
    canonical_messages: tuple[dict[str, str], ...]
    tool_schema_digest: str = "none"

    def validate(self) -> None:
        required = {
            "tenant_id": self.tenant_id,
            "user_role_acl_hash": self.user_role_acl_hash,
            "model_digest": self.model_digest,
            "adapter_digest": self.adapter_digest,
            "generation_profile_fingerprint": self.generation_profile_fingerprint,
            "doc_corpus_epoch": self.doc_corpus_epoch,
        }
        for name, val in required.items():
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Fail-closed cache key violation: '{name}' must be a non-empty string")
        if not self.canonical_messages:
            raise ValueError("Fail-closed cache key violation: 'canonical_messages' must not be empty")

    def partition_key(self) -> str:
        """Return the isolation partition digest shared by exact and semantic layers."""
        self.validate()
        partition_obj = {
            "tenant_id": self.tenant_id,
            "user_role_acl_hash": self.user_role_acl_hash,
            "model_digest": self.model_digest,
            "adapter_digest": self.adapter_digest,
            "generation_profile_fingerprint": self.generation_profile_fingerprint,
            "doc_corpus_epoch": self.doc_corpus_epoch,
            "tool_schema_digest": self.tool_schema_digest,
        }
        raw = json.dumps(partition_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(b"shlh:part:v1:" + raw).hexdigest()

    def exact_key(self) -> str:
        """Return the domain-separated SHA-256 exact response cache key."""
        self.validate()
        key_obj = {
            "tenant_id": self.tenant_id,
            "user_role_acl_hash": self.user_role_acl_hash,
            "model_digest": self.model_digest,
            "adapter_digest": self.adapter_digest,
            "generation_profile_fingerprint": self.generation_profile_fingerprint,
            "doc_corpus_epoch": self.doc_corpus_epoch,
            "tool_schema_digest": self.tool_schema_digest,
            "canonical_messages": list(self.canonical_messages),
        }
        raw = json.dumps(key_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(f"{DOMAIN_PREFIX}:".encode("ascii") + raw).hexdigest()


@dataclass(frozen=True)
class EpochState:
    """Atomic composite epoch binding corpus, policy, tombstone and model revisions."""

    tenant_id: str
    corpus_rev: int = 1
    policy_rev: int = 1
    tombstone_rev: int = 0
    model_rev: int = 1
    tombstoned_doc_ids: frozenset[str] = field(default_factory=frozenset)

    @property
    def token(self) -> str:
        return f"c{self.corpus_rev}:p{self.policy_rev}:t{self.tombstone_rev}:m{self.model_rev}"


class EpochRegistry:
    """Atomic logical epoch coordinator enabling O(1) cache invalidation.

    Every corpus update, document deletion (tombstone), policy revision or
    model/adapter promotion atomically advances the composite epoch token so
    stale cache keys become immediately unreachable without O(N) cache scans.
    """

    def __init__(self) -> None:
        self._states: dict[str, EpochState] = {}
        self._audit_log: list[dict[str, Any]] = []

    def current(self, tenant_id: str) -> EpochState:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        if tenant_id not in self._states:
            self._states[tenant_id] = EpochState(tenant_id=tenant_id)
        return self._states[tenant_id]

    def bump_corpus(self, tenant_id: str, reason: str = "corpus_update") -> EpochState:
        st = self.current(tenant_id)
        nxt = EpochState(
            tenant_id=tenant_id,
            corpus_rev=st.corpus_rev + 1,
            policy_rev=st.policy_rev,
            tombstone_rev=st.tombstone_rev,
            model_rev=st.model_rev,
            tombstoned_doc_ids=st.tombstoned_doc_ids,
        )
        self._states[tenant_id] = nxt
        self._audit_log.append({"event": "bump_corpus", "tenant_id": tenant_id, "epoch": nxt.token, "reason": reason})
        return nxt

    def bump_policy(self, tenant_id: str, reason: str = "policy_revision") -> EpochState:
        st = self.current(tenant_id)
        nxt = EpochState(
            tenant_id=tenant_id,
            corpus_rev=st.corpus_rev,
            policy_rev=st.policy_rev + 1,
            tombstone_rev=st.tombstone_rev,
            model_rev=st.model_rev,
            tombstoned_doc_ids=st.tombstoned_doc_ids,
        )
        self._states[tenant_id] = nxt
        self._audit_log.append({"event": "bump_policy", "tenant_id": tenant_id, "epoch": nxt.token, "reason": reason})
        return nxt

    def promote_model(self, tenant_id: str, reason: str = "model_promotion") -> EpochState:
        st = self.current(tenant_id)
        nxt = EpochState(
            tenant_id=tenant_id,
            corpus_rev=st.corpus_rev,
            policy_rev=st.policy_rev,
            tombstone_rev=st.tombstone_rev,
            model_rev=st.model_rev + 1,
            tombstoned_doc_ids=st.tombstoned_doc_ids,
        )
        self._states[tenant_id] = nxt
        self._audit_log.append({"event": "promote_model", "tenant_id": tenant_id, "epoch": nxt.token, "reason": reason})
        return nxt

    def tombstone_documents(self, tenant_id: str, doc_ids: Iterable[str], reason: str = "gdpr_dpdp_erasure") -> EpochState:
        cleaned = {d.strip() for d in doc_ids if d and d.strip()}
        if not cleaned:
            raise ValueError("doc_ids must contain at least one non-empty document identifier")
        st = self.current(tenant_id)
        nxt = EpochState(
            tenant_id=tenant_id,
            corpus_rev=st.corpus_rev,
            policy_rev=st.policy_rev,
            tombstone_rev=st.tombstone_rev + 1,
            model_rev=st.model_rev,
            tombstoned_doc_ids=st.tombstoned_doc_ids | cleaned,
        )
        self._states[tenant_id] = nxt
        self._audit_log.append(
            {
                "event": "tombstone_documents",
                "tenant_id": tenant_id,
                "epoch": nxt.token,
                "doc_ids": sorted(cleaned),
                "reason": reason,
            }
        )
        return nxt

    def is_epoch_current(self, tenant_id: str, epoch_token: str) -> bool:
        return self.current(tenant_id).token == epoch_token

    def has_tombstoned_citation(self, tenant_id: str, cited_doc_ids: Iterable[str]) -> bool:
        tombstones = self.current(tenant_id).tombstoned_doc_ids
        return any(doc_id in tombstones for doc_id in cited_doc_ids)

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        return list(self._audit_log)


@dataclass
class ExactCacheEntry:
    """Stored exact response with full provenance and deterministic byte accounting."""

    key: str
    tenant_id: str
    epoch_token: str
    response_text: str
    cited_doc_ids: tuple[str, ...]
    created_at_s: float
    ttl_s: float
    prompt_tokens: int
    completion_tokens: int
    size_bytes: int

    def is_expired(self, now_s: float) -> bool:
        return (now_s - self.created_at_s) >= self.ttl_s


@dataclass
class ExactCacheStats:
    hits: int = 0
    misses: int = 0
    ttl_expirations: int = 0
    epoch_mismatches: int = 0
    tombstone_blocks: int = 0
    stale_write_rejections: int = 0
    evictions: int = 0
    writes: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total_lookups if self.total_lookups else 0.0


def estimate_entry_bytes(key: str, response_text: str, cited_doc_ids: Sequence[str]) -> int:
    """Estimate deterministic in-memory footprint in bytes (binary-exact).

    Accounts for SHA-256 hex key (64 B), fixed index/LRU metadata header (192 B),
    UTF-8 encoded response bytes, and citation identifier strings.
    """
    fixed_overhead = 64 + 192
    resp_bytes = len(response_text.encode("utf-8"))
    cite_bytes = sum(len(doc_id.encode("utf-8")) + 16 for doc_id in cited_doc_ids)
    return fixed_overhead + resp_bytes + cite_bytes


class ExactResponseCache:
    """Layer 1 exact response cache with LRU capacity, TTL, and CAS epoch guards."""

    def __init__(
        self,
        epoch_registry: EpochRegistry,
        max_bytes: int = 64 * 1024 * 1024,  # 64 MiB
        default_ttl_s: float = 86_400.0,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be positive")
        self.epoch_registry = epoch_registry
        self.max_bytes = max_bytes
        self.default_ttl_s = default_ttl_s
        self._entries: OrderedDict[str, ExactCacheEntry] = OrderedDict()
        self._bytes_used: int = 0
        self.stats = ExactCacheStats()

    @property
    def bytes_used(self) -> int:
        return self._bytes_used

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def get(self, components: CacheKeyComponents, now_s: float) -> ExactCacheEntry | None:
        """Look up an exact cached response under fail-closed epoch and tombstone checks."""
        key = components.exact_key()
        entry = self._entries.get(key)
        if entry is None:
            self.stats.misses += 1
            return None
        if entry.is_expired(now_s):
            self._delete_key(key)
            self.stats.ttl_expirations += 1
            self.stats.misses += 1
            return None
        if not self.epoch_registry.is_epoch_current(entry.tenant_id, entry.epoch_token):
            self._delete_key(key)
            self.stats.epoch_mismatches += 1
            self.stats.misses += 1
            return None
        if self.epoch_registry.has_tombstoned_citation(entry.tenant_id, entry.cited_doc_ids):
            self._delete_key(key)
            self.stats.tombstone_blocks += 1
            self.stats.misses += 1
            return None
        self._entries.move_to_end(key)
        self.stats.hits += 1
        return entry

    def put(
        self,
        components: CacheKeyComponents,
        response_text: str,
        now_s: float,
        cited_doc_ids: Sequence[str] = (),
        ttl_s: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        allow_stochastic: bool = True,
    ) -> bool:
        """Insert a response if and only if its epoch is still current and uncited by tombstones.

        Compare-and-swap epoch check blocks the classic in-flight race where a
        request read corpus epoch c1, a tombstone or policy update advanced the
        registry to c2 while the LLM was decoding, and the slow completion tries
        to poison the cache after the update.
        """
        if not allow_stochastic:
            return False
        key = components.exact_key()
        if not self.epoch_registry.is_epoch_current(components.tenant_id, components.doc_corpus_epoch):
            self.stats.stale_write_rejections += 1
            return False
        if self.epoch_registry.has_tombstoned_citation(components.tenant_id, cited_doc_ids):
            self.stats.tombstone_blocks += 1
            return False

        entry_ttl = self.default_ttl_s if ttl_s is None else ttl_s
        if entry_ttl <= 0:
            raise ValueError("ttl_s must be positive")
        cites = tuple(cited_doc_ids)
        size_b = estimate_entry_bytes(key, response_text, cites)
        if size_b > self.max_bytes:
            return False

        if key in self._entries:
            self._delete_key(key)

        self._evict_until_fits(size_b)

        entry = ExactCacheEntry(
            key=key,
            tenant_id=components.tenant_id,
            epoch_token=components.doc_corpus_epoch,
            response_text=response_text,
            cited_doc_ids=cites,
            created_at_s=now_s,
            ttl_s=entry_ttl,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            size_bytes=size_b,
        )
        self._entries[key] = entry
        self._bytes_used += size_b
        self.stats.writes += 1
        return True

    def _evict_until_fits(self, incoming_bytes: int) -> None:
        while self._entries and (self._bytes_used + incoming_bytes > self.max_bytes):
            _, oldest = self._entries.popitem(last=False)
            self._bytes_used -= oldest.size_bytes
            self.stats.evictions += 1

    def _delete_key(self, key: str) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes_used -= old.size_bytes


def size_cache_memory_budget(
    active_entries: int,
    mean_response_bytes: int = 1800,
    mean_citations: int = 3,
    mean_citation_id_bytes: int = 24,
    redis_allocator_overhead_factor: float = 1.35,
) -> dict[str, float]:
    """Compute exact memory footprint in both binary (MiB/GiB) and decimal (MB/GB) units."""
    if active_entries < 0 or mean_response_bytes < 0:
        raise ValueError("active_entries and mean_response_bytes must be non-negative")
    per_entry_raw_bytes = 64 + 192 + mean_response_bytes + mean_citations * (mean_citation_id_bytes + 16)
    raw_total_bytes = active_entries * per_entry_raw_bytes
    allocated_bytes = int(round(raw_total_bytes * redis_allocator_overhead_factor))
    return {
        "per_entry_raw_bytes": float(per_entry_raw_bytes),
        "raw_total_bytes": float(raw_total_bytes),
        "allocated_bytes": float(allocated_bytes),
        "allocated_mib": allocated_bytes / (1024 ** 2),
        "allocated_gib": allocated_bytes / (1024 ** 3),
        "allocated_mb": allocated_bytes / (1000 ** 2),
        "allocated_gb": allocated_bytes / (1000 ** 3),
    }
