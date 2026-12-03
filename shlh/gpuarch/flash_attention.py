"""CPU NumPy reference FlashAttention (online softmax tiling) and HBM IO analysis (Chapter 21).

Implements both standard materialised O(N^2) scaled dot-product attention and tiled
FlashAttention-2 (outer loop over Q blocks, inner loop over K/V blocks with running
max m_i and normaliser l_i), verifying numerical equivalence on CPU (Tier T0) while
tracking exact simulated HBM element traffic and deriving analytical HBM savings.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class AttentionIOStats:
    """Simulated HBM element reads and writes for one single-head attention pass."""
    algorithm: str
    seq_len: int
    head_dim: int
    causal: bool
    hbm_elements_read: int
    hbm_elements_written: int
    peak_hbm_intermediate_elements: int

    @property
    def total_hbm_elements(self) -> int:
        return self.hbm_elements_read + self.hbm_elements_written

    def total_hbm_bytes(self, element_bytes: int = 2) -> int:
        return self.total_hbm_elements * element_bytes


def naive_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
) -> Tuple[np.ndarray, AttentionIOStats]:
    """Standard O(N^2) attention materialising S and P in HBM (CPU reference).

    Args:
        q, k, v: 2-D float arrays of shape (N, d).
        causal: If True, mask keys with index j > i.
    Returns:
        (output of shape (N, d), AttentionIOStats recording exact HBM element traffic).
    """
    _validate_qkv(q, k, v)
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)

    # Pass 1: Read Q (Nd) and K (Nd), compute S = Q K^T / sqrt(d), write S (N^2)
    scores = (q @ k.T) * scale
    if causal:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)

    # Pass 2: Read S (N^2), compute row-wise softmax P, write P (N^2)
    row_max = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores - row_max)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

    # Pass 3: Read P (N^2) and V (Nd), compute O = P V, write O (Nd)
    out = probs @ v

    reads = 3 * n * d + 2 * n * n       # Q, K, V + S (softmax read) + P (PV read)
    writes = n * d + 2 * n * n          # O + S (write) + P (write)
    stats = AttentionIOStats(
        algorithm="naive_materialised",
        seq_len=n,
        head_dim=d,
        causal=causal,
        hbm_elements_read=reads,
        hbm_elements_written=writes,
        peak_hbm_intermediate_elements=2 * n * n,  # S and P resident during softmax
    )
    return out, stats


def flash_attention_tiled(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block_q: int = 32,
    block_kv: int = 32,
    causal: bool = False,
) -> Tuple[np.ndarray, AttentionIOStats]:
    """Exact FlashAttention-2 online softmax tiling in NumPy (Tier T0 CPU reference).

    Outer loop over Q blocks (size B_r = block_q), inner loop over K/V blocks (size B_c = block_kv).
    Never writes the N x N score matrix S or probability matrix P to HBM.

    Recurrence for query block Q_i against key/value block (K_j, V_j):
        S_ij  = Q_i K_j^T / sqrt(d)
        m_new = max(m_i, rowmax(S_ij))
        alpha = exp(m_i - m_new)
        P_ij  = exp(S_ij - m_new)
        l_i   <- alpha * l_i + rowsum(P_ij)
        O_i   <- alpha * O_i + P_ij @ V_j
        m_i   <- m_new
    Final normalisation once per Q block:
        O_i   <- O_i / l_i
    """
    _validate_qkv(q, k, v)
    if block_q <= 0 or block_kv <= 0:
        raise ValueError("block_q and block_kv must be positive integers")

    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = np.zeros((n, d), dtype=np.float64)

    hbm_reads = 0
    hbm_writes = 0

    for q_start in range(0, n, block_q):
        q_end = min(q_start + block_q, n)
        br = q_end - q_start
        q_tile = q[q_start:q_end].astype(np.float64, copy=False)
        hbm_reads += br * d  # load Q_i once into on-chip SRAM

        m_i = np.full((br, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((br, 1), dtype=np.float64)
        o_i = np.zeros((br, d), dtype=np.float64)

        kv_limit = q_end if causal else n
        for kv_start in range(0, kv_limit, block_kv):
            kv_end = min(kv_start + block_kv, n)
            bc = kv_end - kv_start
            k_tile = k[kv_start:kv_end].astype(np.float64, copy=False)
            v_tile = v[kv_start:kv_end].astype(np.float64, copy=False)
            hbm_reads += 2 * bc * d  # stream K_j and V_j from HBM into SRAM

            s_ij = (q_tile @ k_tile.T) * scale
            if causal and kv_end > q_start:
                q_idx = np.arange(q_start, q_end)[:, None]
                k_idx = np.arange(kv_start, kv_end)[None, :]
                s_ij = np.where(k_idx > q_idx, -np.inf, s_ij)

            block_max = np.max(s_ij, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, block_max)
            # Guard against -inf - (-inf) when an entire row is masked (impossible for causal lower triangle)
            alpha = np.where(np.isneginf(m_i), 0.0, np.exp(m_i - m_new))
            p_ij = np.where(np.isneginf(s_ij), 0.0, np.exp(s_ij - m_new))

            l_i = alpha * l_i + np.sum(p_ij, axis=-1, keepdims=True)
            o_i = alpha * o_i + (p_ij @ v_tile)
            m_i = m_new

        out[q_start:q_end] = o_i / l_i
        hbm_writes += br * d  # write final O_i once to HBM

    stats = AttentionIOStats(
        algorithm="flash_attention_tiled",
        seq_len=n,
        head_dim=d,
        causal=causal,
        hbm_elements_read=hbm_reads,
        hbm_elements_written=hbm_writes,
        peak_hbm_intermediate_elements=0,
    )
    return out.astype(q.dtype, copy=False), stats


def _validate_qkv(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> None:
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
        raise ValueError("Q, K, V must be 2-D arrays of shape (N, d)")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"Q, K, V shapes must match; got {q.shape}, {k.shape}, {v.shape}")
    if q.shape[0] == 0 or q.shape[1] == 0:
        raise ValueError("Sequence length N and head dimension d must be non-zero")


@dataclass(frozen=True)
class AttentionIOReport:
    """Analytical HBM traffic comparison between naive O(N^2) and tiled FlashAttention."""
    seq_len: int
    head_dim: int
    num_heads: int
    sram_bytes_per_block: int
    block_q: int
    block_kv: int
    element_bytes: int
    causal: bool
    naive_hbm_bytes: float
    flash_hbm_bytes: float
    naive_peak_intermediate_bytes: float
    hbm_reduction_factor: float
    attention_flops: float
    naive_arithmetic_intensity: float
    flash_arithmetic_intensity: float


def analytical_attention_hbm_report(
    seq_len: int,
    head_dim: int,
    num_heads: int,
    sram_bytes_per_block: int = 128 * 1024,
    element_bytes: int = 2,
    causal: bool = True,
    block_q_override: int | None = None,
) -> AttentionIOReport:
    """Derive exact HBM traffic and arithmetic intensity for standard vs FlashAttention-2.

    Standard attention (per head):
        HBM elements = 4 N d + 4 N^2  (read Q,K,V; write O; write+read S; write+read P)
        (With causal masking, naive implementations still allocate and traverse N^2 or N^2/2;
        standard materialised PyTorch SDPA fallback writes full N^2 tensors.)

    FlashAttention-2 (per head, outer loop over T_r = ceil(N / B_r) query tiles):
        Each Q_i is read once and O_i written once -> 2 N d elements.
        Non-causal: each of T_r query tiles streams all K, V -> 2 T_r N d elements.
        Causal: query tile i in 0..T_r-1 streams on average (T_r + 1) / 2 fraction of K, V
                -> T_r * (T_r + 1) / (2 * T_r) * (2 N d) ≈ (T_r + 1) N d elements.
        Since B_r <= M / (4 d b), total HBM bytes scale as O(N^2 d^2 b^2 / M) = O(N^2 d / B_r).
    """
    if seq_len <= 0 or head_dim <= 0 or num_heads <= 0 or sram_bytes_per_block <= 0 or element_bytes <= 0:
        raise ValueError("All attention parameters must be strictly positive")

    # Tile size fitting Q_i, O_i, K_j, V_j (4 tiles of B * d * b) inside SRAM
    max_b = max(16, sram_bytes_per_block // (4 * head_dim * element_bytes))
    # Cap block_q at 128 (typical FlashAttention-2 tile height on Hopper) unless overridden
    b_r = block_q_override if block_q_override is not None else min(128, max_b)
    b_c = min(128, max_b)
    t_r = math.ceil(seq_len / b_r)

    naive_elem_per_head = 4.0 * seq_len * head_dim + 4.0 * seq_len * seq_len
    if causal:
        # Exact upper-triangular block skip: tile i (0-indexed) reads min(N, (i+1)*B_r) keys/values
        kv_elem_per_head = 0.0
        for i in range(t_r):
            kv_len = min(seq_len, (i + 1) * b_r)
            kv_elem_per_head += 2.0 * kv_len * head_dim
    else:
        kv_elem_per_head = 2.0 * t_r * seq_len * head_dim
    flash_elem_per_head = 2.0 * seq_len * head_dim + kv_elem_per_head

    naive_bytes = naive_elem_per_head * element_bytes * num_heads
    flash_bytes = flash_elem_per_head * element_bytes * num_heads
    naive_peak_interm = 2.0 * seq_len * seq_len * element_bytes * num_heads

    # Exact attention GEMM FLOPs: Q K^T (2 N^2 d) + P V (2 N^2 d) = 4 N^2 d per head (halved if causal)
    flops_per_head = 4.0 * seq_len * seq_len * head_dim * (0.5 if causal else 1.0)
    total_flops = flops_per_head * num_heads

    return AttentionIOReport(
        seq_len=seq_len,
        head_dim=head_dim,
        num_heads=num_heads,
        sram_bytes_per_block=sram_bytes_per_block,
        block_q=b_r,
        block_kv=b_c,
        element_bytes=element_bytes,
        causal=causal,
        naive_hbm_bytes=naive_bytes,
        flash_hbm_bytes=flash_bytes,
        naive_peak_intermediate_bytes=naive_peak_interm,
        hbm_reduction_factor=naive_bytes / flash_bytes,
        attention_flops=total_flops,
        naive_arithmetic_intensity=total_flops / naive_bytes,
        flash_arithmetic_intensity=total_flops / flash_bytes,
    )
