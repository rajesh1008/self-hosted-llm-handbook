"""Block-chained Automatic Prefix Caching (APC), RadixAttention prefix trees,
block-size geometry, LRU reference-counted eviction, and multi-tenant timing
side-channel simulation (Unit 37 / Consolidated Section 13.4).

Implements:
- Cryptographic (BLAKE2b-128) and non-cryptographic (64-bit FNV/xxHash-style)
  chained block hashing: h_i = H(h_{i-1} || tokens_i || adapter_id || namespace).
- Block-size fragmentation & metadata-overhead calculator (B in {1, 8, 16, 32, 64, 128}).
- Reference-counted multi-tier PagedPrefixCache simulator (HBM -> DRAM -> NVMe)
  with strict LRU eviction among unpinned (ref_count == 0) blocks and optional
  tenant namespace salting.
- Token-granular RadixPrefixTree simulator (SGLang RadixAttention style) for
  direct comparison against fixed-block APC.
- Multi-tenant timing side-channel distinguishability & bit-leakage simulator.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


GENESIS_HASH = "0" * 32


def hash_prefix_block(
    parent_hash: str,
    tokens: Sequence[int],
    adapter_id: str = "",
    namespace: str = "",
    extra_salt: str = "",
    use_cryptographic: bool = True,
) -> str:
    """Compute chained block hash h_i = H(h_{i-1} || tokens_i || adapter_id || namespace || salt).

    Parameters
    ----------
    parent_hash:
        Hex digest of block i-1 (or GENESIS_HASH for block 0).
    tokens:
        Exact token IDs belonging to this block (length == block_size for full blocks).
    adapter_id:
        Active LoRA / adapter identifier (prevents cross-adapter KV corruption).
    namespace:
        Tenant isolation namespace / secret salt (empty string models shared unsalted APC).
    extra_salt:
        Optional model-revision / KV-quantisation-format salt (e.g. cache_dtype + engine rev).
    use_cryptographic:
        True uses keyed BLAKE2b (16-byte / 128-bit digest) resistant to collision/preimage
        forging; False models a fast 64-bit non-cryptographic hash for single-tenant APC.
    """
    if not isinstance(parent_hash, str) or not parent_hash:
        raise ValueError("parent_hash must be a non-empty string")
    if len(tokens) == 0:
        raise ValueError("tokens must be non-empty")

    payload = bytearray()
    payload.extend(parent_hash.encode("utf-8"))
    payload.append(0x1F)
    payload.extend(adapter_id.encode("utf-8"))
    payload.append(0x1F)
    payload.extend(namespace.encode("utf-8"))
    payload.append(0x1F)
    payload.extend(extra_salt.encode("utf-8"))
    payload.append(0x1F)
    for tok in tokens:
        if not isinstance(tok, int) or tok < 0:
            raise ValueError(f"token IDs must be non-negative integers, got {tok!r}")
    payload.extend(struct.pack(f"<{len(tokens)}I", *(t & 0xFFFFFFFF for t in tokens)))

    if use_cryptographic:
        return hashlib.blake2b(bytes(payload), digest_size=16).hexdigest()

    # Fast deterministic 64-bit FNV-1a mixer (models non-cryptographic xxHash64-class speed/width)
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    for b in payload:
        h ^= b
        h = (h * prime) & mask
    return f"{h:016x}"


def compute_block_chain(
    tokens: Sequence[int],
    block_size: int = 16,
    adapter_id: str = "",
    namespace: str = "",
    extra_salt: str = "",
    use_cryptographic: bool = True,
) -> Tuple[List[str], int]:
    """Partition token sequence into full blocks of size `block_size` and return
    (list_of_block_hashes, uncacheable_tail_tokens).

    Only full blocks are hashed and eligible for prefix-cache indexing in vLLM-style APC;
    trailing partial blocks (< block_size tokens) cannot be shared until filled.
    """
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    n = len(tokens)
    full_blocks = n // block_size
    tail = n % block_size
    hashes: List[str] = []
    prev = GENESIS_HASH
    for i in range(full_blocks):
        chunk = tokens[i * block_size : (i + 1) * block_size]
        prev = hash_prefix_block(
            parent_hash=prev,
            tokens=chunk,
            adapter_id=adapter_id,
            namespace=namespace,
            extra_salt=extra_salt,
            use_cryptographic=use_cryptographic,
        )
        hashes.append(prev)
    return hashes, tail


@dataclass(frozen=True)
class MutationImpact:
    """Impact of mutating a single token at `mutation_pos` in a sequence of `seq_len` tokens."""

    seq_len: int
    block_size: int
    mutation_pos: int
    mutated_block_index: int
    total_full_blocks: int
    preserved_blocks: int
    invalidated_blocks: int
    preserved_tokens: int
    invalidated_tokens: int
    invalidated_fraction: float


def analyse_mutation_cascade(
    seq_len: int,
    mutation_pos: int,
    block_size: int = 16,
) -> MutationImpact:
    """Compute exact block invalidation cascade from a single mutated token."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if not (0 <= mutation_pos < seq_len):
        raise ValueError(f"mutation_pos {mutation_pos} out of range [0, {seq_len})")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    base_tokens = list(range(100, 100 + seq_len))
    mutated_tokens = list(base_tokens)
    mutated_tokens[mutation_pos] += 999_999

    h_base, tail = compute_block_chain(base_tokens, block_size=block_size)
    h_mut, _ = compute_block_chain(mutated_tokens, block_size=block_size)

    preserved = 0
    for a, b in zip(h_base, h_mut):
        if a == b:
            preserved += 1
        else:
            break

    total_full = len(h_base)
    invalidated_blocks = total_full - preserved
    preserved_tokens = preserved * block_size
    invalidated_tokens = seq_len - preserved_tokens
    return MutationImpact(
        seq_len=seq_len,
        block_size=block_size,
        mutation_pos=mutation_pos,
        mutated_block_index=mutation_pos // block_size,
        total_full_blocks=total_full,
        preserved_blocks=preserved,
        invalidated_blocks=invalidated_blocks,
        preserved_tokens=preserved_tokens,
        invalidated_tokens=invalidated_tokens,
        invalidated_fraction=invalidated_tokens / seq_len,
    )


@dataclass(frozen=True)
class BlockSizeTradeoff:
    """Memory fragmentation, page-table metadata, and partial-block miss waste for a block size."""

    block_size: int
    kv_bytes_per_token: int
    block_kv_bytes: int
    hbm_pool_bytes: int
    total_blocks_in_pool: int
    metadata_bytes_per_block: int
    total_metadata_bytes: int
    metadata_overhead_pct: float
    mean_tail_waste_tokens: float
    mean_internal_frag_bytes_per_seq: float
    partial_boundary_miss_tokens_expected: float
    effective_hit_rate_on_prefix: float
    prefix_tokens: int


def evaluate_block_size_tradeoff(
    block_size: int,
    kv_bytes_per_token: int,
    hbm_pool_bytes: int,
    prefix_tokens: int,
    metadata_bytes_per_block: int = 128,
) -> BlockSizeTradeoff:
    """Quantify block-size trade-offs (16 vs 32 vs 64 etc.):
    - Page-table & hash-index metadata overhead (~128 B per physical block: hash digest,
      LRU pointers, ref_count, block_id, tier pointers).
    - Expected partial-block waste at the end of a shared prefix:
        * Exact for a specific `prefix_tokens`: `prefix_tokens % block_size` uncacheable tokens.
        * Analytical expectation for uniformly distributed prefix lengths: (B - 1) / 2 tokens.
    - Internal fragmentation for an active sequence ending mid-block: (B - 1) / 2 tokens of
      allocated but unfilled KV slots.
    """
    if block_size <= 0 or kv_bytes_per_token <= 0 or hbm_pool_bytes <= 0 or prefix_tokens <= 0:
        raise ValueError("All sizing parameters must be positive integers")

    block_kv = block_size * kv_bytes_per_token
    total_blocks = hbm_pool_bytes // block_kv
    total_meta = total_blocks * metadata_bytes_per_block
    meta_pct = (total_meta / hbm_pool_bytes) * 100.0
    expected_tail = (block_size - 1) / 2.0
    exact_tail = prefix_tokens % block_size
    cacheable_prefix = prefix_tokens - exact_tail
    eff_hit = cacheable_prefix / prefix_tokens

    return BlockSizeTradeoff(
        block_size=block_size,
        kv_bytes_per_token=kv_bytes_per_token,
        block_kv_bytes=block_kv,
        hbm_pool_bytes=hbm_pool_bytes,
        total_blocks_in_pool=total_blocks,
        metadata_bytes_per_block=metadata_bytes_per_block,
        total_metadata_bytes=total_meta,
        metadata_overhead_pct=meta_pct,
        mean_tail_waste_tokens=expected_tail,
        mean_internal_frag_bytes_per_seq=expected_tail * kv_bytes_per_token,
        partial_boundary_miss_tokens_expected=expected_tail,
        effective_hit_rate_on_prefix=eff_hit,
        prefix_tokens=prefix_tokens,
    )


@dataclass
class _CacheBlockEntry:
    block_hash: str
    ref_count: int = 0
    last_access: int = 0
    namespace: str = ""
    adapter_id: str = ""


@dataclass(frozen=True)
class RequestCacheResult:
    """Outcome of processing a single request against PagedPrefixCache."""

    request_id: str
    total_tokens: int
    full_blocks: int
    tail_tokens: int
    hbm_hit_blocks: int
    dram_hit_blocks: int
    nvme_hit_blocks: int
    miss_blocks: int
    hbm_hit_tokens: int
    dram_hit_tokens: int
    nvme_hit_tokens: int
    uncached_tokens: int
    evictions_hbm_to_dram: int
    evictions_hbm_dropped: int
    evictions_dram_to_nvme: int
    evictions_dram_dropped: int
    preemption_required: bool
    block_hashes: Tuple[str, ...]


class PagedPrefixCache:
    """Reference-counted multi-tier block-aligned prefix cache (vLLM APC + Tier-2/3 offload).

    Semantics:
    - Active sequences increment `ref_count` on every HBM block they reference until
      `release_request(request_id)` is called.
    - Eviction ONLY selects blocks with `ref_count == 0`, ordered strictly by LRU
      (`OrderedDict` order). If all HBM blocks have `ref_count > 0`, allocation signals
      `preemption_required=True` rather than corrupting live decode KV state.
    - When a block is evicted from Tier 1 (HBM), if `dram_capacity_blocks > 0`, it is
      demoted into Tier 2 (pinned host DRAM). Similarly DRAM -> Tier 3 (NVMe).
    - On a Tier-2 or Tier-3 hit, the block is promoted back into Tier 1 (HBM) and counted
      as an offload hit (requiring transfer, not recomputation).
    - `namespace_isolation=True` salts every block hash with `tenant_id`; `False` ignores
      `tenant_id` (shared global pool — models cross-tenant sharing & timing side-channel).
    """

    def __init__(
        self,
        block_size: int = 16,
        hbm_capacity_blocks: int = 512,
        dram_capacity_blocks: int = 0,
        nvme_capacity_blocks: int = 0,
        namespace_isolation: bool = True,
        use_cryptographic: bool = True,
    ) -> None:
        if block_size <= 0 or hbm_capacity_blocks <= 0:
            raise ValueError("block_size and hbm_capacity_blocks must be positive")
        if dram_capacity_blocks < 0 or nvme_capacity_blocks < 0:
            raise ValueError("dram_capacity_blocks and nvme_capacity_blocks must be non-negative")

        self.block_size = block_size
        self.hbm_capacity_blocks = hbm_capacity_blocks
        self.dram_capacity_blocks = dram_capacity_blocks
        self.nvme_capacity_blocks = nvme_capacity_blocks
        self.namespace_isolation = namespace_isolation
        self.use_cryptographic = use_cryptographic

        self._hbm: "OrderedDict[str, _CacheBlockEntry]" = OrderedDict()
        self._dram: "OrderedDict[str, _CacheBlockEntry]" = OrderedDict()
        self._nvme: "OrderedDict[str, _CacheBlockEntry]" = OrderedDict()
        self._active_requests: Dict[str, List[str]] = {}
        self._clock: int = 0

        # Cumulative telemetry
        self.total_requests: int = 0
        self.total_tokens_seen: int = 0
        self.total_hbm_hit_tokens: int = 0
        self.total_dram_hit_tokens: int = 0
        self.total_nvme_hit_tokens: int = 0
        self.total_uncached_tokens: int = 0
        self.total_preemptions: int = 0

    def _evict_one_from_dram(self) -> Tuple[int, int]:
        """Evict LRU block from DRAM -> NVMe (if enabled) or drop."""
        if not self._dram:
            return 0, 0
        bh, entry = self._dram.popitem(last=False)
        if self.nvme_capacity_blocks > 0:
            if bh in self._nvme:
                self._nvme.move_to_end(bh)
            else:
                while len(self._nvme) >= self.nvme_capacity_blocks:
                    self._nvme.popitem(last=False)
                self._nvme[bh] = entry
            return 1, 0
        return 0, 1

    def _demote_to_dram(self, entry: _CacheBlockEntry) -> Tuple[int, int, int, int]:
        """Demote an evicted HBM block into DRAM if DRAM tier is configured."""
        if self.dram_capacity_blocks <= 0:
            return 0, 1, 0, 0
        d2n, d_drop = 0, 0
        bh = entry.block_hash
        if bh in self._dram:
            self._dram.move_to_end(bh)
        else:
            while len(self._dram) >= self.dram_capacity_blocks:
                a, b = self._evict_one_from_dram()
                d2n += a
                d_drop += b
            self._dram[bh] = entry
        return 1, 0, d2n, d_drop

    def _evict_one_from_hbm(self) -> Tuple[bool, int, int, int, int]:
        """Evict the least-recently-used unpinned (ref_count == 0) block from HBM."""
        victim_key: Optional[str] = None
        for bh, entry in self._hbm.items():
            if entry.ref_count == 0:
                victim_key = bh
                break
        if victim_key is None:
            return False, 0, 0, 0, 0
        victim = self._hbm.pop(victim_key)
        h2d, h_drop, d2n, d_drop = self._demote_to_dram(victim)
        return True, h2d, h_drop, d2n, d_drop

    def admit_request(
        self,
        request_id: str,
        tokens: Sequence[int],
        tenant_id: str = "default",
        adapter_id: str = "",
        extra_salt: str = "",
        pin_active: bool = True,
    ) -> RequestCacheResult:
        """Process a prompt, matching longest contiguous cached prefix across HBM/DRAM/NVMe
        and inserting any missed blocks into HBM.

        Note: Prefix matching stops at the first missing block because attention KV tensors
        for block i depend causally on blocks 0..i-1. However, in a block-chained hash table,
        h_i already commits to all preceding tokens 0..i-1, so checking sequentially from
        block 0 enforces longest-prefix semantics cleanly.
        """
        if request_id in self._active_requests:
            raise ValueError(f"request_id {request_id!r} is already active")
        self._clock += 1
        ns = tenant_id if self.namespace_isolation else ""
        hashes, tail = compute_block_chain(
            tokens,
            block_size=self.block_size,
            adapter_id=adapter_id,
            namespace=ns,
            extra_salt=extra_salt,
            use_cryptographic=self.use_cryptographic,
        )

        hbm_hits = 0
        dram_hits = 0
        nvme_hits = 0
        misses = 0
        h2d = h_drop = d2n = d_drop = 0
        preempted = False
        pinned_hashes: List[str] = []

        # Phase 1: check contiguous prefix hits from block 0
        prefix_open = True
        blocks_to_insert: List[str] = []

        for bh in hashes:
            if prefix_open and bh in self._hbm:
                entry = self._hbm[bh]
                entry.last_access = self._clock
                if pin_active:
                    entry.ref_count += 1
                    pinned_hashes.append(bh)
                self._hbm.move_to_end(bh)
                hbm_hits += 1
            elif prefix_open and bh in self._dram:
                entry = self._dram.pop(bh)
                entry.last_access = self._clock
                if len(self._hbm) >= self.hbm_capacity_blocks:
                    ok, a, b, c, d = self._evict_one_from_hbm()
                    h2d += a
                    h_drop += b
                    d2n += c
                    d_drop += d
                    if not ok:
                        preempted = True
                        prefix_open = False
                        misses += 1
                        continue
                if pin_active:
                    entry.ref_count = 1
                    pinned_hashes.append(bh)
                else:
                    entry.ref_count = 0
                self._hbm[bh] = entry
                dram_hits += 1
            elif prefix_open and bh in self._nvme:
                entry = self._nvme.pop(bh)
                entry.last_access = self._clock
                if len(self._hbm) >= self.hbm_capacity_blocks:
                    ok, a, b, c, d = self._evict_one_from_hbm()
                    h2d += a
                    h_drop += b
                    d2n += c
                    d_drop += d
                    if not ok:
                        preempted = True
                        prefix_open = False
                        misses += 1
                        continue
                if pin_active:
                    entry.ref_count = 1
                    pinned_hashes.append(bh)
                else:
                    entry.ref_count = 0
                self._hbm[bh] = entry
                nvme_hits += 1
            else:
                prefix_open = False
                misses += 1
                blocks_to_insert.append(bh)

        # Phase 2: insert newly computed miss blocks into HBM
        for bh in blocks_to_insert:
            if bh in self._hbm:
                entry = self._hbm[bh]
                entry.last_access = self._clock
                if pin_active:
                    entry.ref_count += 1
                    pinned_hashes.append(bh)
                self._hbm.move_to_end(bh)
                continue
            if len(self._hbm) >= self.hbm_capacity_blocks:
                ok, a, b, c, d = self._evict_one_from_hbm()
                h2d += a
                h_drop += b
                d2n += c
                d_drop += d
                if not ok:
                    preempted = True
                    break
            entry = _CacheBlockEntry(
                block_hash=bh,
                ref_count=1 if pin_active else 0,
                last_access=self._clock,
                namespace=ns,
                adapter_id=adapter_id,
            )
            self._hbm[bh] = entry
            if pin_active:
                pinned_hashes.append(bh)

        if pin_active:
            self._active_requests[request_id] = pinned_hashes

        hbm_hit_tok = hbm_hits * self.block_size
        dram_hit_tok = dram_hits * self.block_size
        nvme_hit_tok = nvme_hits * self.block_size
        uncached_tok = misses * self.block_size + tail

        self.total_requests += 1
        self.total_tokens_seen += len(tokens)
        self.total_hbm_hit_tokens += hbm_hit_tok
        self.total_dram_hit_tokens += dram_hit_tok
        self.total_nvme_hit_tokens += nvme_hit_tok
        self.total_uncached_tokens += uncached_tok
        if preempted:
            self.total_preemptions += 1

        return RequestCacheResult(
            request_id=request_id,
            total_tokens=len(tokens),
            full_blocks=len(hashes),
            tail_tokens=tail,
            hbm_hit_blocks=hbm_hits,
            dram_hit_blocks=dram_hits,
            nvme_hit_blocks=nvme_hits,
            miss_blocks=misses,
            hbm_hit_tokens=hbm_hit_tok,
            dram_hit_tokens=dram_hit_tok,
            nvme_hit_tokens=nvme_hit_tok,
            uncached_tokens=uncached_tok,
            evictions_hbm_to_dram=h2d,
            evictions_hbm_dropped=h_drop,
            evictions_dram_to_nvme=d2n,
            evictions_dram_dropped=d_drop,
            preemption_required=preempted,
            block_hashes=tuple(hashes),
        )

    def release_request(self, request_id: str) -> None:
        """Unpin all blocks held by a completed request so they become LRU-evictable."""
        hashes = self._active_requests.pop(request_id, [])
        for bh in hashes:
            entry = self._hbm.get(bh)
            if entry is not None and entry.ref_count > 0:
                entry.ref_count -= 1

    def stats(self) -> Dict[str, float]:
        """Return summary statistics across all processed requests."""
        denom = max(1, self.total_tokens_seen)
        pinned = sum(1 for e in self._hbm.values() if e.ref_count > 0)
        return {
            "total_requests": self.total_requests,
            "total_tokens_seen": self.total_tokens_seen,
            "hbm_blocks_used": len(self._hbm),
            "hbm_blocks_pinned": pinned,
            "dram_blocks_used": len(self._dram),
            "nvme_blocks_used": len(self._nvme),
            "hbm_hit_rate": self.total_hbm_hit_tokens / denom,
            "dram_hit_rate": self.total_dram_hit_tokens / denom,
            "nvme_hit_rate": self.total_nvme_hit_tokens / denom,
            "overall_cache_hit_rate": (
                self.total_hbm_hit_tokens
                + self.total_dram_hit_tokens
                + self.total_nvme_hit_tokens
            )
            / denom,
            "preemptions": self.total_preemptions,
        }


# ---- RadixAttention-style token-granular prefix tree -------------------------

class _RadixNode:
    __slots__ = ("edge_tokens", "children", "parent", "last_access", "ref_count", "namespace")

    def __init__(
        self,
        edge_tokens: Tuple[int, ...] = (),
        parent: Optional["_RadixNode"] = None,
        last_access: int = 0,
        namespace: str = "",
    ) -> None:
        self.edge_tokens = edge_tokens
        self.children: Dict[Tuple[str, int], _RadixNode] = {}
        self.parent = parent
        self.last_access = last_access
        self.ref_count = 0
        self.namespace = namespace


class RadixPrefixTree:
    """Compressed radix tree (SGLang RadixAttention style) with token-granular matching
    and leaf-first LRU eviction.

    Unlike fixed-block APC, a radix tree splits edges on arbitrary token boundaries,
    eliminating partial-block miss waste (0-token rounding loss) at the cost of
    per-token KV slot indexing and dynamic tree splits.
    """

    def __init__(
        self,
        capacity_tokens: int,
        namespace_isolation: bool = True,
    ) -> None:
        if capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be positive")
        self.capacity_tokens = capacity_tokens
        self.namespace_isolation = namespace_isolation
        self._root = _RadixNode()
        self._used_tokens = 0
        self._clock = 0
        self.total_tokens_seen = 0
        self.total_hit_tokens = 0

    def _evict_tokens(self, needed: int) -> int:
        """Evict least-recently-used unpinned leaves until at least `needed` tokens are freed."""
        freed = 0
        while self._used_tokens + needed > self.capacity_tokens:
            # Collect evictable leaves (no children, ref_count == 0, not root)
            leaves: List[_RadixNode] = []
            stack = list(self._root.children.values())
            while stack:
                node = stack.pop()
                if not node.children:
                    if node.ref_count == 0:
                        leaves.append(node)
                else:
                    stack.extend(node.children.values())
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access)
            parent = victim.parent
            assert parent is not None
            key = (victim.namespace, victim.edge_tokens[0])
            del parent.children[key]
            freed += len(victim.edge_tokens)
            self._used_tokens -= len(victim.edge_tokens)
        return freed

    def insert_and_match(
        self,
        tokens: Sequence[int],
        tenant_id: str = "default",
    ) -> Tuple[int, int]:
        """Match longest prefix in the radix tree and insert the unmatched suffix.

        Returns (hit_tokens, miss_tokens).
        """
        self._clock += 1
        ns = tenant_id if self.namespace_isolation else ""
        toks = tuple(tokens)
        n = len(toks)
        self.total_tokens_seen += n

        node = self._root
        idx = 0
        while idx < n:
            key = (ns, toks[idx])
            child = node.children.get(key)
            if child is None:
                break
            edge = child.edge_tokens
            common = 0
            limit = min(len(edge), n - idx)
            while common < limit and edge[common] == toks[idx + common]:
                common += 1
            if common == len(edge):
                child.last_access = self._clock
                node = child
                idx += common
            else:
                # Split `child` at `common`
                split_node = _RadixNode(
                    edge_tokens=edge[:common],
                    parent=node,
                    last_access=self._clock,
                    namespace=ns,
                )
                child.edge_tokens = edge[common:]
                child.parent = split_node
                split_node.children[(ns, child.edge_tokens[0])] = child
                node.children[key] = split_node
                node = split_node
                idx += common
                break

        hit_tokens = idx
        miss_tokens = n - idx
        self.total_hit_tokens += hit_tokens

        if miss_tokens > 0:
            if miss_tokens <= self.capacity_tokens:
                self._evict_tokens(miss_tokens)
                if self._used_tokens + miss_tokens <= self.capacity_tokens:
                    new_leaf = _RadixNode(
                        edge_tokens=toks[idx:],
                        parent=node,
                        last_access=self._clock,
                        namespace=ns,
                    )
                    node.children[(ns, toks[idx])] = new_leaf
                    self._used_tokens += miss_tokens

        return hit_tokens, miss_tokens

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    @property
    def hit_rate(self) -> float:
        return self.total_hit_tokens / max(1, self.total_tokens_seen)


# ---- Multi-tenant timing side-channel model ----------------------------------

@dataclass(frozen=True)
class SideChannelAnalysis:
    """Quantitative timing side-channel distinguishability across shared vs isolated caches."""

    namespace_isolated: bool
    probe_prefix_tokens: int
    miss_prefill_ms: float
    hit_prefill_ms: float
    observable_delta_ms: float
    jitter_std_ms: float
    snr: float
    single_probe_detection_prob: float
    probes_for_99pct_confidence: int
    verdict: str


def analyse_timing_side_channel(
    probe_prefix_tokens: int,
    ms_per_prefill_token: float,
    jitter_std_ms: float = 1.2,
    namespace_isolated: bool = False,
    hit_lookup_ms: float = 0.25,
) -> SideChannelAnalysis:
    """Compute statistical distinguishability of a cache-hit timing oracle.

    Under a Gaussian timing-jitter model with standard deviation `jitter_std_ms`,
    an attacker comparing a probe against a known-miss baseline sees separation
    delta = T_miss - T_hit with single-probe SNR = delta / (sqrt(2) * sigma).
    By the normal CDF Phi(SNR / 2) for an equal-prior optimal threshold detector:
        P(correct | 1 probe) = 0.5 * (1 + erf(delta / (2 * sqrt(2) * sigma)))
    and K repeated probes reduce noise by sqrt(K), requiring
        K >= ceil((2 * z_0.99 * sigma / delta)^2)
    probes to distinguish hit vs miss at >= 99% accuracy (z_0.99 = 2.3263).
    """
    if probe_prefix_tokens <= 0 or ms_per_prefill_token <= 0 or jitter_std_ms <= 0:
        raise ValueError("probe_prefix_tokens, ms_per_prefill_token, and jitter_std_ms must be positive")

    miss_ms = probe_prefix_tokens * ms_per_prefill_token + hit_lookup_ms
    if namespace_isolated:
        # Cross-tenant probe ALWAYS misses its own namespace regardless of victim activity
        hit_ms = miss_ms
        delta = 0.0
        snr = 0.0
        p_detect = 0.5
        probes_99 = 0
        verdict = "ISOLATED (zero timing oracle leakage; cross-tenant probes always miss)"
    else:
        hit_ms = hit_lookup_ms
        delta = max(0.0, miss_ms - hit_ms)
        snr = delta / jitter_std_ms
        # Optimal threshold detector separating N(hit_ms, sigma^2) and N(miss_ms, sigma^2)
        p_detect = 0.5 * (1.0 + math.erf(delta / (2.0 * math.sqrt(2.0) * jitter_std_ms)))
        z_99 = 2.326347874
        probes_99 = max(1, math.ceil(((2.0 * z_99 * jitter_std_ms) / max(delta, 1e-9)) ** 2))
        if p_detect >= 0.99:
            verdict = "CRITICAL_LEAK (distinguishable on a single probe at >=99% accuracy)"
        elif probes_99 <= 10:
            verdict = f"HIGH_LEAK (distinguishable in {probes_99} probes at 99% confidence)"
        else:
            verdict = f"MODERATE_LEAK (distinguishable in {probes_99} probes via averaging)"

    return SideChannelAnalysis(
        namespace_isolated=namespace_isolated,
        probe_prefix_tokens=probe_prefix_tokens,
        miss_prefill_ms=round(miss_ms, 4),
        hit_prefill_ms=round(hit_ms, 4),
        observable_delta_ms=round(delta, 4),
        jitter_std_ms=jitter_std_ms,
        snr=round(snr, 3),
        single_probe_detection_prob=round(p_detect, 6),
        probes_for_99pct_confidence=probes_99,
        verdict=verdict,
    )
