"""Compression beyond quantisation (Expansion E5.7): sparsity, pruning, and SVD.

Implements CPU NumPy reference analysers for:
  - Unstructured magnitude pruning (50% sparsity)
  - 2:4 semi-structured N:M pruning (pure magnitude vs Wanda activation-aware)
  - Structured output-channel / width pruning
  - Raw truncated SVD vs Activation-Weighted SVD (ASVD) low-rank decomposition
  - Hardware storage overhead and Sparse Tensor Core speedup bounds
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PruningResult:
    """Accuracy and hardware-efficiency analysis for a pruning scheme."""

    method: str
    nominal_sparsity: float
    actual_sparsity: float
    effective_storage_ratio: float  # bytes_compressed / bytes_dense (including index metadata)
    tensor_core_supported: bool
    expected_gemm_speedup_range: tuple[float, float]
    rel_output_l2_error: float
    output_mse: float
    weight_rel_l2_error: float


@dataclass(frozen=True)
class SVDResult:
    """Low-rank decomposition error and parameter-budget analysis."""

    method: str
    rank: int
    full_rank: int
    breakeven_rank: int
    param_ratio: float  # r * (m + n) / (m * n)
    spectral_energy_retained: float
    rel_output_l2_error: float
    output_mse: float
    net_memory_saving_pct: float


def prune_unstructured_magnitude(
    w: np.ndarray,
    x_eval: np.ndarray,
    sparsity: float = 0.5,
) -> PruningResult:
    """Global unstructured magnitude pruning at target `sparsity` (0..1)."""
    if not (0.0 <= sparsity < 1.0):
        raise ValueError("sparsity must be in [0.0, 1.0)")
    flat = np.abs(w).ravel()
    k = int(round(sparsity * flat.size))
    if k == 0:
        mask = np.ones_like(w, dtype=bool)
    else:
        thresh = np.partition(flat, k - 1)[k - 1]
        mask = np.abs(w) > thresh
        # Adjust ties deterministically if needed
        if mask.sum() > flat.size - k:
            eq_idx = np.flatnonzero(np.abs(w).ravel() == thresh)
            drop = int(mask.sum() - (flat.size - k))
            mask_flat = mask.ravel()
            mask_flat[eq_idx[:drop]] = False
            mask = mask_flat.reshape(w.shape)

    w_p = w * mask
    actual_sp = 1.0 - float(np.mean(mask))
    # CSR/COO storage at 50% sparsity needs 16-bit/32-bit index per nonzero -> ~1.0x or worse storage!
    # At FP16 (2 B/val) + 2 B column index per nonzero = 4 B * (1 - s) vs 2 B dense
    storage_ratio = 2.0 * (1.0 - actual_sp)

    y_ref = x_eval @ w.T
    y_p = x_eval @ w_p.T
    diff = y_ref - y_p
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w - w_p) / (np.linalg.norm(w) + 1e-12))

    return PruningResult(
        method="unstructured_magnitude",
        nominal_sparsity=sparsity,
        actual_sparsity=round(actual_sp, 4),
        effective_storage_ratio=round(storage_ratio, 4),
        tensor_core_supported=False,
        expected_gemm_speedup_range=(0.75, 1.0),  # slower than dense cuBLAS on GPUs at 50% sparsity
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
    )


def prune_semi_structured_2_4(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    use_wanda: bool = True,
    weight_bits: int = 16,
) -> PruningResult:
    """2:4 semi-structured N:M pruning along the input (reduction) dimension.

    In every contiguous block of 4 weights, retains the 2 elements with largest
    importance score: |W_{ij}| (magnitude) or |W_{ij}| * ||X_{:, j}||_2 (Wanda).
    """
    out_f, in_f = w.shape
    if in_f % 4 != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by 4 for 2:4 sparsity")

    if use_wanda:
        col_norm = np.linalg.norm(x_calib, axis=0)
        score = np.abs(w) * col_norm[None, :]
    else:
        score = np.abs(w)

    score_blocks = score.reshape(out_f, in_f // 4, 4)
    w_blocks = w.reshape(out_f, in_f // 4, 4)

    # Indices of top-2 elements in each 4-element block
    top2_idx = np.argpartition(score_blocks, -2, axis=-1)[..., -2:]
    mask_blocks = np.zeros_like(w_blocks, dtype=bool)
    rows = np.arange(out_f)[:, None, None]
    blocks = np.arange(in_f // 4)[None, :, None]
    mask_blocks[rows, blocks, top2_idx] = True

    w_p = (w_blocks * mask_blocks).reshape(out_f, in_f)
    actual_sp = 1.0 - float(np.mean(mask_blocks))

    # NVIDIA 2:4 metadata: 2 nonzeros * weight_bits + 4 bits of 2-bit-per-nonzero indices per 4 weights
    # Total bits per 4 weights = 2 * weight_bits + 4; dense = 4 * weight_bits
    storage_ratio = (2.0 * weight_bits + 4.0) / (4.0 * weight_bits)

    y_ref = x_eval @ w.T
    y_p = x_eval @ w_p.T
    diff = y_ref - y_p
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w - w_p) / (np.linalg.norm(w) + 1e-12))

    return PruningResult(
        method="semi_structured_2_4_wanda" if use_wanda else "semi_structured_2_4_magnitude",
        nominal_sparsity=0.5,
        actual_sparsity=round(actual_sp, 4),
        effective_storage_ratio=round(storage_ratio, 4),
        tensor_core_supported=True,
        expected_gemm_speedup_range=(1.30, 1.65),  # realistic compute-bound Sparse Tensor Core gain
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
    )


def prune_structured_width(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    drop_fraction: float = 0.25,
) -> PruningResult:
    """Structured output-channel pruning (removing whole rows ranked by output energy).

    Requires post-pruning healing/distillation in practice; yields immediate dense speedup
    without sparse kernels because matrix dimensions shrink cleanly.
    """
    if not (0.0 <= drop_fraction < 1.0):
        raise ValueError("drop_fraction must be in [0.0, 1.0)")
    out_f = w.shape[0]
    y_calib = x_calib @ w.T
    row_energy = np.mean(y_calib * y_calib, axis=0)
    n_drop = int(round(out_f * drop_fraction))
    keep_mask = np.ones(out_f, dtype=bool)
    if n_drop > 0:
        drop_idx = np.argsort(row_energy)[:n_drop]
        keep_mask[drop_idx] = False

    w_p = w * keep_mask[:, None]
    actual_sp = 1.0 - float(np.mean(keep_mask))
    storage_ratio = 1.0 - actual_sp

    y_ref = x_eval @ w.T
    y_p = x_eval @ w_p.T
    diff = y_ref - y_p
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w - w_p) / (np.linalg.norm(w) + 1e-12))

    # Structured width pruning directly shrinks FLOPs and weight reads by (1 - drop_fraction)
    ideal_speedup = 1.0 / max(1.0 - actual_sp, 1e-6)
    return PruningResult(
        method="structured_width_pruning",
        nominal_sparsity=drop_fraction,
        actual_sparsity=round(actual_sp, 4),
        effective_storage_ratio=round(storage_ratio, 4),
        tensor_core_supported=True,
        expected_gemm_speedup_range=(round(0.85 * ideal_speedup, 2), round(0.98 * ideal_speedup, 2)),
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
    )


def analyse_svd_decomposition(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    rank: int,
    activation_weighted: bool = False,
) -> SVDResult:
    """Truncated SVD vs Activation-Weighted SVD (ASVD) low-rank approximation.

    Raw SVD decomposes W = U Sigma V^T directly.
    ASVD scales input columns by activation RMS s_j = rms(X_calib[:, j]),
    decomposes W_s = W * diag(s), truncates to rank r, and unscales V_r^T * diag(s)^{-1}.
    """
    m, n = w.shape
    full_rank = min(m, n)
    if rank < 1 or rank > full_rank:
        raise ValueError(f"rank must be in [1, {full_rank}], got {rank}")

    breakeven = (m * n) // (m + n)
    param_ratio = float(rank * (m + n)) / float(m * n)

    if activation_weighted:
        s = np.maximum(np.sqrt(np.mean(x_calib * x_calib, axis=0)), 1e-8)
        w_target = w * s[None, :]
        u, sigma, vt = np.linalg.svd(w_target, full_matrices=False)
        w_approx = (u[:, :rank] * sigma[:rank][None, :]) @ vt[:rank, :]
        w_approx = w_approx / s[None, :]
        method = "activation_weighted_svd"
    else:
        u, sigma, vt = np.linalg.svd(w, full_matrices=False)
        w_approx = (u[:, :rank] * sigma[:rank][None, :]) @ vt[:rank, :]
        method = "raw_svd"

    total_energy = float(np.sum(sigma * sigma))
    retained_energy = float(np.sum(sigma[:rank] * sigma[:rank]) / max(total_energy, 1e-18))

    y_ref = x_eval @ w.T
    y_a = x_eval @ w_approx.T
    diff = y_ref - y_a
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    net_saving_pct = (1.0 - param_ratio) * 100.0

    return SVDResult(
        method=method,
        rank=rank,
        full_rank=full_rank,
        breakeven_rank=breakeven,
        param_ratio=round(param_ratio, 4),
        spectral_energy_retained=round(retained_energy, 4),
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        net_memory_saving_pct=round(net_saving_pct, 2),
    )


def generate_spectrally_structured_layer(
    m: int = 128,
    n: int = 128,
    effective_rank: int = 24,
    seed: int = 202646,
) -> np.ndarray:
    """Create a weight matrix with realistic decaying singular spectrum (e.g. V/O projection)."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(m, m)))
    v, _ = np.linalg.qr(rng.normal(size=(n, n)))
    k = min(m, n)
    idx = np.arange(k, dtype=np.float64)
    # Rapid decay past effective_rank plus dense tail floor
    sigma = np.exp(-idx / float(effective_rank)) + 0.04
    w = (u[:, :k] * sigma[None, :]) @ v[:k, :]
    # Normalise variance to match standard Xavier scale
    w = w * (1.0 / np.sqrt(n)) / np.std(w)
    return w
