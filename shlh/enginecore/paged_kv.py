"""PagedAttention physical/logical KV block-table manager and fragmentation analytics.

Implements a deterministic CPU reference model of PagedAttention KV-cache
memory management (Kwon et al., SOSP 2023; vLLM V1 unified block pool):
- Logical-to-physical block tables with configurable block size B (tokens/block)
- Reference-counted physical blocks supporting Copy-on-Write (CoW) for parallel
  sampling, beam search, and shared prompt prefixes
- Quantitative comparison against contiguous static pre-allocation (measuring
  reserved waste, external fragmentation, and internal slack <= (B - 1) tokens)
- Memory-pool sizing helpers bridging Framework 4 (bytes per token, decimal GB
  vs binary GiB) to exact physical KV block counts.

All hardware/case profiles are synthetic Tier T0 models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1_073_741_824
BYTES_PER_MIB = 1_048_576
BYTES_PER_KIB = 1_024


class KVExhaustedError(RuntimeError):
    """Raised when the physical KV block pool cannot satisfy an allocation."""


@dataclass
class PhysicalBlock:
    """One fixed-size physical KV cache block in GPU HBM."""

    block_id: int
    ref_count: int = 0
    tokens_filled: int = 0
    content_version: int = 0  # increments on write to verify CoW isolation


@dataclass
class SequenceKVState:
    """Logical view of one active sequence's KV cache."""

    seq_id: str
    block_table: List[int] = field(default_factory=list)
    num_tokens: int = 0


@dataclass(frozen=True)
class KVGeometry:
    """Model KV-cache geometry with explicit byte-level accounting."""

    name: str
    num_full_attn_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: float  # 2.0 for BF16/FP16, 1.0 for FP8
    fixed_sliding_window_bytes: int = 0  # hybrid models (e.g. Gemma 4 31B)

    @property
    def bytes_per_token(self) -> int:
        """Exact bytes stored per token across all full-attention layers (K + V)."""
        raw = 2.0 * self.num_full_attn_layers * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes
        return int(round(raw))

    def bytes_per_block(self, block_size: int) -> int:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        return self.bytes_per_token * block_size

    def sequence_kv_bytes(self, num_tokens: int) -> int:
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        return self.fixed_sliding_window_bytes + self.bytes_per_token * num_tokens


@dataclass(frozen=True)
class KVPoolSizing:
    """Bridge from GPU VRAM budget (Framework 4) to PagedAttention block count."""

    model_name: str
    num_gpus_tp: int
    gpu_vram_gb: float
    gpu_memory_utilization: float
    weights_gb: float
    activation_and_graph_reserve_gb: float
    usable_kv_gb: float
    usable_kv_gib: float
    block_size: int
    bytes_per_token: int
    bytes_per_block: int
    num_physical_blocks: int
    max_total_kv_tokens: int


@dataclass(frozen=True)
class FragmentationReport:
    """Fragmentation and memory-utilisation metrics for a KV pool snapshot."""

    allocator_type: str
    block_size: int
    total_capacity_tokens: int
    live_logical_tokens: int
    unique_physical_tokens_allocated: int
    internal_waste_tokens: int
    reserved_waste_tokens: int
    external_fragmentation_tokens: int
    effective_utilisation_pct: float
    internal_waste_pct: float
    max_internal_waste_per_seq: int
    cow_shared_logical_blocks: int
    cow_physical_blocks_saved: int
    cow_copy_events: int


def size_kv_pool(
    geometry: KVGeometry,
    *,
    num_gpus_tp: int,
    gpu_vram_gb: float,
    gpu_memory_utilization: float,
    weights_gb: float,
    activation_and_graph_reserve_gb: float = 0.0,
    block_size: int = 16,
) -> KVPoolSizing:
    """Compute exact PagedAttention physical KV block capacity on a TP replica.

    Uses decimal GB (10^9 bytes) for inputs matching Chapter 8's case ledger
    and reports both decimal GB and binary GiB (2^30 bytes) for KV headroom.
    """
    if num_gpus_tp <= 0:
        raise ValueError("num_gpus_tp must be positive")
    if not (0.0 < gpu_memory_utilization <= 1.0):
        raise ValueError("gpu_memory_utilization must lie in (0, 1]")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    total_usable_gb = num_gpus_tp * gpu_vram_gb * gpu_memory_utilization
    usable_kv_gb = max(0.0, total_usable_gb - weights_gb - activation_and_graph_reserve_gb)
    usable_kv_bytes = int(usable_kv_gb * BYTES_PER_GB)
    usable_kv_gib = usable_kv_bytes / BYTES_PER_GIB
    bpb = geometry.bytes_per_block(block_size)
    num_blocks = usable_kv_bytes // bpb if bpb > 0 else 0

    return KVPoolSizing(
        model_name=geometry.name,
        num_gpus_tp=num_gpus_tp,
        gpu_vram_gb=gpu_vram_gb,
        gpu_memory_utilization=gpu_memory_utilization,
        weights_gb=weights_gb,
        activation_and_graph_reserve_gb=activation_and_graph_reserve_gb,
        usable_kv_gb=round(usable_kv_gb, 4),
        usable_kv_gib=round(usable_kv_gib, 4),
        block_size=block_size,
        bytes_per_token=geometry.bytes_per_token,
        bytes_per_block=bpb,
        num_physical_blocks=num_blocks,
        max_total_kv_tokens=num_blocks * block_size,
    )


class PagedKVManager:
    """CPU reference implementation of PagedAttention block-table management.

    Supports allocation, incremental token append, zero-copy Copy-on-Write
    (CoW) sequence forking, CoW materialisation on write, freeing, and
    exact fragmentation auditing.
    """

    def __init__(self, num_physical_blocks: int, block_size: int = 16) -> None:
        if num_physical_blocks <= 0:
            raise ValueError("num_physical_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size
        self.blocks: List[PhysicalBlock] = [
            PhysicalBlock(block_id=i) for i in range(num_physical_blocks)
        ]
        # Stack/FIFO free list (pop from front for deterministic low-ID allocation)
        self._free_ids: List[int] = list(range(num_physical_blocks))
        self.sequences: Dict[str, SequenceKVState] = {}
        self.cow_copy_events: int = 0
        self.peak_allocated_blocks: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_ids)

    @property
    def num_used_blocks(self) -> int:
        return self.num_physical_blocks - len(self._free_ids)

    def _alloc_physical_block(self, tokens_filled: int = 0) -> int:
        if not self._free_ids:
            raise KVExhaustedError(
                f"KV pool exhausted: 0 of {self.num_physical_blocks} blocks free"
            )
        bid = self._free_ids.pop(0)
        blk = self.blocks[bid]
        blk.ref_count = 1
        blk.tokens_filled = tokens_filled
        blk.content_version += 1
        if self.num_used_blocks > self.peak_allocated_blocks:
            self.peak_allocated_blocks = self.num_used_blocks
        return bid

    def _decref_physical_block(self, block_id: int) -> None:
        blk = self.blocks[block_id]
        if blk.ref_count <= 0:
            raise RuntimeError(f"Double free detected on physical block {block_id}")
        blk.ref_count -= 1
        if blk.ref_count == 0:
            blk.tokens_filled = 0
            self._free_ids.append(block_id)

    def blocks_needed_for(self, num_tokens: int) -> int:
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        return math.ceil(num_tokens / self.block_size) if num_tokens > 0 else 0

    def can_allocate(self, num_tokens: int) -> bool:
        return self.blocks_needed_for(num_tokens) <= self.num_free_blocks

    def can_append(self, seq_id: str, extra_tokens: int = 1) -> bool:
        if seq_id not in self.sequences:
            raise KeyError(f"Unknown sequence: {seq_id}")
        if extra_tokens < 0:
            raise ValueError("extra_tokens must be non-negative")
        if extra_tokens == 0:
            return True
        seq = self.sequences[seq_id]
        current_blocks = len(seq.block_table)
        target_blocks = self.blocks_needed_for(seq.num_tokens + extra_tokens)
        new_blocks = target_blocks - current_blocks
        # If the trailing block is shared (ref_count > 1) and partially filled,
        # writing into it requires 1 CoW replacement block!
        cow_extra = 0
        if current_blocks > 0 and (seq.num_tokens % self.block_size) != 0:
            tail_bid = seq.block_table[-1]
            if self.blocks[tail_bid].ref_count > 1:
                cow_extra = 1
        return (new_blocks + cow_extra) <= self.num_free_blocks

    def allocate_sequence(self, seq_id: str, num_tokens: int) -> List[int]:
        """Allocate physical blocks for a new sequence of length num_tokens."""
        if seq_id in self.sequences:
            raise ValueError(f"Sequence {seq_id} already exists")
        needed = self.blocks_needed_for(num_tokens)
        if needed > self.num_free_blocks:
            raise KVExhaustedError(
                f"Cannot allocate {needed} blocks for {seq_id}; only {self.num_free_blocks} free"
            )
        table: List[int] = []
        remaining = num_tokens
        for _ in range(needed):
            fill = min(self.block_size, remaining)
            bid = self._alloc_physical_block(tokens_filled=fill)
            table.append(bid)
            remaining -= fill
        self.sequences[seq_id] = SequenceKVState(
            seq_id=seq_id, block_table=table, num_tokens=num_tokens
        )
        return list(table)

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> List[int]:
        """Zero-copy Copy-on-Write fork of src_seq_id into dst_seq_id."""
        if src_seq_id not in self.sequences:
            raise KeyError(f"Unknown source sequence: {src_seq_id}")
        if dst_seq_id in self.sequences:
            raise ValueError(f"Destination sequence {dst_seq_id} already exists")
        src = self.sequences[src_seq_id]
        for bid in src.block_table:
            self.blocks[bid].ref_count += 1
        self.sequences[dst_seq_id] = SequenceKVState(
            seq_id=dst_seq_id,
            block_table=list(src.block_table),
            num_tokens=src.num_tokens,
        )
        return list(src.block_table)

    def append_tokens(self, seq_id: str, extra_tokens: int = 1) -> Tuple[List[int], int]:
        """Append tokens to seq_id, performing CoW if mutating a shared partial tail block.

        Returns (updated_block_table, cow_copies_triggered_in_this_call).
        """
        if seq_id not in self.sequences:
            raise KeyError(f"Unknown sequence: {seq_id}")
        if extra_tokens < 0:
            raise ValueError("extra_tokens must be non-negative")
        if extra_tokens == 0:
            return list(self.sequences[seq_id].block_table), 0
        if not self.can_append(seq_id, extra_tokens):
            raise KVExhaustedError(
                f"Insufficient free blocks to append {extra_tokens} tokens to {seq_id}"
            )

        seq = self.sequences[seq_id]
        remaining = extra_tokens
        cow_triggered = 0

        # Step 1: Fill any slack in the existing tail block (with CoW if shared)
        if seq.block_table and (seq.num_tokens % self.block_size) != 0:
            tail_bid = seq.block_table[-1]
            slack = self.block_size - (seq.num_tokens % self.block_size)
            add_here = min(slack, remaining)
            if self.blocks[tail_bid].ref_count > 1:
                # Copy-on-Write materialisation of the shared tail block
                old_fill = seq.num_tokens % self.block_size
                new_bid = self._alloc_physical_block(tokens_filled=old_fill + add_here)
                self._decref_physical_block(tail_bid)
                seq.block_table[-1] = new_bid
                self.cow_copy_events += 1
                cow_triggered += 1
            else:
                self.blocks[tail_bid].tokens_filled += add_here
                self.blocks[tail_bid].content_version += 1
            seq.num_tokens += add_here
            remaining -= add_here

        # Step 2: Allocate fresh physical blocks for any remaining tokens
        while remaining > 0:
            fill = min(self.block_size, remaining)
            bid = self._alloc_physical_block(tokens_filled=fill)
            seq.block_table.append(bid)
            seq.num_tokens += fill
            remaining -= fill

        return list(seq.block_table), cow_triggered

    def free_sequence(self, seq_id: str) -> int:
        """Release all logical block references for seq_id; returns physical blocks freed."""
        if seq_id not in self.sequences:
            raise KeyError(f"Unknown sequence: {seq_id}")
        seq = self.sequences.pop(seq_id)
        before_free = self.num_free_blocks
        for bid in seq.block_table:
            self._decref_physical_block(bid)
        return self.num_free_blocks - before_free

    def fragmentation_report(self) -> FragmentationReport:
        """Compute exact internal waste, CoW savings, and utilisation metrics."""
        live_logical_tokens = sum(s.num_tokens for s in self.sequences.values())
        logical_block_refs = sum(len(s.block_table) for s in self.sequences.values())
        unique_phys_blocks = self.num_used_blocks
        unique_phys_tokens = unique_phys_blocks * self.block_size

        # Internal waste per sequence: slack in trailing partial block (<= B - 1)
        # Note: if multiple sequences share a partial tail block via CoW, count
        # unique physical slack once on physical blocks and also compute max per seq.
        max_waste_seq = 0
        for s in self.sequences.values():
            rem = s.num_tokens % self.block_size
            slack = (self.block_size - rem) if rem != 0 else 0
            if slack > max_waste_seq:
                max_waste_seq = slack

        internal_waste_phys = sum(
            self.block_size - blk.tokens_filled
            for blk in self.blocks
            if blk.ref_count > 0
        )

        # Shared logical blocks (blocks with ref_count > 1)
        cow_shared_logical = sum(
            blk.ref_count for blk in self.blocks if blk.ref_count > 1
        )
        cow_blocks_saved = logical_block_refs - unique_phys_blocks

        eff_util = (
            100.0 * live_logical_tokens / unique_phys_tokens
            if unique_phys_tokens > 0
            else 0.0
        )
        internal_waste_pct = (
            100.0 * internal_waste_phys / unique_phys_tokens
            if unique_phys_tokens > 0
            else 0.0
        )

        return FragmentationReport(
            allocator_type="paged_attention",
            block_size=self.block_size,
            total_capacity_tokens=self.num_physical_blocks * self.block_size,
            live_logical_tokens=live_logical_tokens,
            unique_physical_tokens_allocated=unique_phys_tokens,
            internal_waste_tokens=internal_waste_phys,
            reserved_waste_tokens=0,
            external_fragmentation_tokens=0,
            effective_utilisation_pct=round(eff_util, 3),
            internal_waste_pct=round(internal_waste_pct, 3),
            max_internal_waste_per_seq=max_waste_seq,
            cow_shared_logical_blocks=cow_shared_logical,
            cow_physical_blocks_saved=cow_blocks_saved,
            cow_copy_events=self.cow_copy_events,
        )


def evaluate_contiguous_vs_paged(
    sequence_specs: Sequence[Tuple[int, int]],
    max_model_len: int,
    block_size: int = 16,
    total_kv_capacity_tokens: Optional[int] = None,
) -> Dict[str, object]:
    """Compare classical contiguous pre-allocation against PagedAttention.

    Each element in sequence_specs is (actual_tokens_used, max_tokens_reserved_if_dynamic).
    Evaluates:
      1. Static max_model_len contiguous reservation (e.g. Orca / naive FasterTransformer)
      2. Request-level contiguous reservation (prompt + max_tokens budget)
      3. PagedAttention (on-demand block allocation, B tokens per block)
    """
    if not sequence_specs:
        raise ValueError("sequence_specs must be non-empty")
    if max_model_len <= 0 or block_size <= 0:
        raise ValueError("max_model_len and block_size must be positive")

    actual_total = sum(a for a, _ in sequence_specs)
    req_reserved_total = sum(max(a, r) for a, r in sequence_specs)
    static_reserved_total = len(sequence_specs) * max_model_len

    # PagedAttention simulation
    blocks_needed_total = sum(math.ceil(a / block_size) for a, _ in sequence_specs)
    pool_blocks = (
        math.ceil(total_kv_capacity_tokens / block_size)
        if total_kv_capacity_tokens is not None
        else max(blocks_needed_total + 16, 1)
    )
    mgr = PagedKVManager(num_physical_blocks=pool_blocks, block_size=block_size)
    for idx, (actual, _) in enumerate(sequence_specs):
        mgr.allocate_sequence(f"seq-{idx}", actual)
    paged_report = mgr.fragmentation_report()

    static_waste_pct = 100.0 * (static_reserved_total - actual_total) / static_reserved_total
    req_reserved_waste_pct = 100.0 * (req_reserved_total - actual_total) / req_reserved_total

    # Concurrency multiplier in a fixed KV budget
    if total_kv_capacity_tokens is None:
        total_kv_capacity_tokens = static_reserved_total
    avg_actual = actual_total / len(sequence_specs)
    avg_paged_alloc = paged_report.unique_physical_tokens_allocated / len(sequence_specs)
    avg_req_res = req_reserved_total / len(sequence_specs)

    concurrency_static = total_kv_capacity_tokens // max_model_len
    concurrency_req_reserved = int(total_kv_capacity_tokens // avg_req_res)
    concurrency_paged = int(total_kv_capacity_tokens // avg_paged_alloc)

    return {
        "num_sequences": len(sequence_specs),
        "block_size": block_size,
        "max_model_len": max_model_len,
        "actual_tokens_total": actual_total,
        "mean_actual_tokens": round(avg_actual, 2),
        "static_contiguous": {
            "allocated_tokens": static_reserved_total,
            "waste_tokens": static_reserved_total - actual_total,
            "waste_pct": round(static_waste_pct, 2),
            "utilisation_pct": round(100.0 - static_waste_pct, 2),
            "max_concurrency_in_budget": concurrency_static,
        },
        "request_reserved_contiguous": {
            "allocated_tokens": req_reserved_total,
            "waste_tokens": req_reserved_total - actual_total,
            "waste_pct": round(req_reserved_waste_pct, 2),
            "utilisation_pct": round(100.0 - req_reserved_waste_pct, 2),
            "max_concurrency_in_budget": concurrency_req_reserved,
        },
        "paged_attention": {
            "allocated_tokens": paged_report.unique_physical_tokens_allocated,
            "internal_waste_tokens": paged_report.internal_waste_tokens,
            "internal_waste_pct": paged_report.internal_waste_pct,
            "utilisation_pct": paged_report.effective_utilisation_pct,
            "max_internal_waste_per_seq": paged_report.max_internal_waste_per_seq,
            "theoretical_upper_bound_per_seq": block_size - 1,
            "max_concurrency_in_budget": concurrency_paged,
            "concurrency_gain_vs_static_x": round(
                concurrency_paged / max(concurrency_static, 1), 2
            ),
            "concurrency_gain_vs_req_reserved_x": round(
                concurrency_paged / max(concurrency_req_reserved, 1), 2
            ),
        },
    }


def simulate_cow_parallel_sampling(
    prompt_tokens: int,
    decode_tokens: int,
    num_candidates: int,
    block_size: int = 16,
) -> Dict[str, object]:
    """Simulate Copy-on-Write parallel sampling (n = num_candidates) on PagedKVManager.

    Returns exact physical blocks with CoW vs independent duplication, CoW copy
    events triggered when prompt_tokens % block_size != 0, and memory saved (%).
    """
    if prompt_tokens <= 0 or decode_tokens < 0 or num_candidates <= 0:
        raise ValueError("prompt_tokens and num_candidates must be positive; decode_tokens >= 0")

    max_needed_independent = num_candidates * math.ceil((prompt_tokens + decode_tokens) / block_size)
    mgr = PagedKVManager(num_physical_blocks=max_needed_independent + 64, block_size=block_size)

    mgr.allocate_sequence("cand-0", prompt_tokens)
    for i in range(1, num_candidates):
        mgr.fork_sequence("cand-0", f"cand-{i}")

    for _ in range(decode_tokens):
        for i in range(num_candidates):
            mgr.append_tokens(f"cand-{i}", 1)

    report = mgr.fragmentation_report()
    blocks_with_cow = mgr.num_used_blocks
    blocks_without_cow = max_needed_independent
    saved_blocks = blocks_without_cow - blocks_with_cow
    saved_pct = 100.0 * saved_blocks / blocks_without_cow if blocks_without_cow > 0 else 0.0

    # Verify analytical closed-form:
    # Full shared prompt blocks = floor(prompt_tokens / B) when decode_tokens > 0
    # (the partial tail block triggers CoW on write for num_candidates - 1 copies,
    # leaving 1 owner of the original tail block, so each candidate gets its own tail).
    full_prompt_blocks = prompt_tokens // block_size
    expected_saved = (
        (num_candidates - 1) * full_prompt_blocks
        if decode_tokens > 0
        else (num_candidates - 1) * math.ceil(prompt_tokens / block_size)
    )

    return {
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "num_candidates": num_candidates,
        "block_size": block_size,
        "physical_blocks_without_cow": blocks_without_cow,
        "physical_blocks_with_cow": blocks_with_cow,
        "physical_blocks_saved": saved_blocks,
        "analytical_blocks_saved": expected_saved,
        "memory_saved_pct": round(saved_pct, 2),
        "cow_copy_events": report.cow_copy_events,
    }


def block_size_sweep(
    sequence_lengths: Sequence[int],
    block_sizes: Sequence[int] = (8, 16, 32, 64, 128),
) -> List[Dict[str, object]]:
    """Sweep PagedAttention block size B to quantify internal waste vs block-table size."""
    if not sequence_lengths:
        raise ValueError("sequence_lengths must be non-empty")
    total_tokens = sum(sequence_lengths)
    results: List[Dict[str, object]] = []
    for b in block_sizes:
        total_blocks = sum(math.ceil(L / b) for L in sequence_lengths)
        alloc_tokens = total_blocks * b
        waste_tokens = alloc_tokens - total_tokens
        waste_pct = 100.0 * waste_tokens / alloc_tokens
        mean_waste_per_seq = waste_tokens / len(sequence_lengths)
        # Block-table metadata: 4 bytes (int32 physical block ID) per logical block
        table_bytes = total_blocks * 4
        results.append(
            {
                "block_size": b,
                "total_blocks": total_blocks,
                "allocated_tokens": alloc_tokens,
                "internal_waste_tokens": waste_tokens,
                "internal_waste_pct": round(waste_pct, 3),
                "mean_waste_tokens_per_seq": round(mean_waste_per_seq, 2),
                "expected_uniform_waste_per_seq": round((b - 1) / 2.0, 2),
                "block_table_bytes": table_bytes,
            }
        )
    return results
