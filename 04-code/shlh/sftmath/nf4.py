"""4-bit NormalFloat (NF4) quantile codebook and Double Quantisation codec.

Derives the exact 16-level asymmetric NormalFloat codebook from the standard
normal distribution N(0, 1) following Dettmers et al. (2023) QLoRA, implements
blockwise single and double quantisation, and benchmarks reconstruction error
against uniform INT4 and FP4 (E2M1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def build_nf4_codebook() -> np.ndarray:
    """Derive the exact 16-level NF4 codebook from N(0, 1).

    Because 2^4 = 16 is even, allocating equal positive and negative bins cannot
    represent exact zero. Following Dettmers et al. (2023), NF4 allocates:
      - 7 strictly negative quantiles (2^3 - 1 = 7, plus 0 -> 8 negative levels)
      - 8 strictly positive quantiles (2^3 = 8, plus 0 -> 9 positive levels)
    using the tail probability offset delta = 0.5 * (1/32 + 1/30) = 0.0322916667
    (so upper probability bound is 1 - delta = 0.9677083333), then normalises by
    the extreme magnitude so the codebook spans [-1.0, +1.0] with exact 0.0 at
    index 7.
    """
    offset = 0.5 * (1.0 / 32.0 + 1.0 / 30.0)  # 0.03229166666666667
    # 7 strictly negative values (8 points from offset to 0.5, dropping 0.5)
    p_neg = np.linspace(offset, 0.5, 8)[:-1]
    # 0.0 plus 8 strictly positive values (9 points from 0.5 to 1 - offset)
    p_pos = np.linspace(0.5, 1.0 - offset, 9)

    q_neg = norm.ppf(p_neg)
    q_pos = norm.ppf(p_pos)
    raw = np.concatenate([q_neg, q_pos])
    normalised = raw / np.max(np.abs(raw))
    # Enforce exact boundary and zero representation
    normalised[0] = -1.0
    normalised[7] = 0.0
    normalised[-1] = 1.0
    return normalised.astype(np.float64)


def build_fp4_e2m1_codebook() -> np.ndarray:
    """Standard 16-level FP4 E2M1 codebook normalised to [-1.0, +1.0].

    Raw magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, signed and divided by 6.
    Note that E2M1 has two zeros (+0, -0), so only 15 distinct values exist.
    """
    pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64) / 6.0
    neg = -pos[::-1]
    # Standard 16 codes: [-1, -4/6, -3/6, -2/6, -1.5/6, -1/6, -0.5/6, -0.0, +0.0, ...]
    return np.concatenate([neg, pos])


def build_int4_symmetric_codebook() -> np.ndarray:
    """15-level symmetric INT4 codebook {-7..+7}/7 (plus -8/7 = -1.0 asymmetric slot)."""
    return np.linspace(-8.0, 7.0, 16, dtype=np.float64) / 8.0


@dataclass(frozen=True)
class NF4DoubleQuantStats:
    """Bit-overhead accounting for single vs double quantisation."""

    blocksize: int
    double_blocksize: int
    single_quant_bits_per_param: float
    double_quant_bits_per_param: float
    bits_saved_per_param: float
    gb_saved_per_65b_params: float
    gb_saved_per_70b_params: float


def nf4_bits_per_param(
    blocksize: int = 64,
    double_blocksize: int = 256,
    scale_bits_single: int = 32,
    scale_bits_double: int = 8,
) -> NF4DoubleQuantStats:
    """Compute exact effective bits per parameter for single vs double quantisation.

    Single quantisation (blocksize B1 = 64, FP32 scale):
      4 + 32 / 64 = 4.500000 bits/param.
    Double quantisation (B1 = 64, 8-bit first-level scale, B2 = 256, FP32 second-level scale):
      4 + 8 / 64 + 32 / (64 * 256) = 4.126953125 bits/param.
    Saving:
      0.373046875 bits/param (~0.373 bits/param).
    """
    if blocksize <= 0 or double_blocksize <= 0:
        raise ValueError("blocksize and double_blocksize must be positive")
    single = 4.0 + (scale_bits_single / blocksize)
    double = 4.0 + (scale_bits_double / blocksize) + (32.0 / (blocksize * double_blocksize))
    saved = single - double
    # Decimal GB saved = params * bits_saved / 8 / 1e9
    gb_65b = 65e9 * saved / 8.0 / 1e9
    gb_70b = 70e9 * saved / 8.0 / 1e9
    return NF4DoubleQuantStats(
        blocksize=blocksize,
        double_blocksize=double_blocksize,
        single_quant_bits_per_param=single,
        double_quant_bits_per_param=double,
        bits_saved_per_param=saved,
        gb_saved_per_65b_params=gb_65b,
        gb_saved_per_70b_params=gb_70b,
    )


@dataclass(frozen=True)
class NF4CodecResult:
    """Quantised representation (single or double quantised) and reconstruction metrics."""

    indices: np.ndarray  # uint8 values in [0, 15], shape (n_blocks, blocksize)
    original_shape: tuple[int, ...]
    original_size: int
    blocksize: int
    double_quant: bool
    # Single quantisation stores FP32 absmax per block
    absmax_fp32: np.ndarray | None
    # Double quantisation stores 8-bit quantised absmax + FP32 second-level scales & offset
    q_absmax_uint8: np.ndarray | None
    second_level_scales: np.ndarray | None
    absmax_offset: float
    double_blocksize: int


def _pad_to_blocks(weights: np.ndarray, blocksize: int) -> tuple[np.ndarray, int]:
    flat = np.asarray(weights, dtype=np.float64).ravel()
    n = flat.size
    rem = n % blocksize
    if rem != 0:
        pad = blocksize - rem
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    return flat.reshape(-1, blocksize), n


def _quantise_to_codebook(blocks: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    absmax = np.max(np.abs(blocks), axis=1)
    safe_absmax = np.where(absmax == 0.0, 1.0, absmax)
    normalised = blocks / safe_absmax[:, None]
    # Nearest-neighbour lookup in 16-entry codebook
    diffs = np.abs(normalised[:, :, None] - codebook[None, None, :])
    indices = np.argmin(diffs, axis=2).astype(np.uint8)
    return indices, absmax.astype(np.float32)


def quantise_nf4_single(
    weights: np.ndarray,
    blocksize: int = 64,
    codebook: np.ndarray | None = None,
) -> NF4CodecResult:
    """Blockwise NF4 quantisation with FP32 absmax scales."""
    if blocksize <= 0:
        raise ValueError("blocksize must be positive")
    cb = build_nf4_codebook() if codebook is None else np.asarray(codebook, dtype=np.float64)
    blocks, orig_size = _pad_to_blocks(weights, blocksize)
    indices, absmax = _quantise_to_codebook(blocks, cb)
    return NF4CodecResult(
        indices=indices,
        original_shape=tuple(weights.shape),
        original_size=orig_size,
        blocksize=blocksize,
        double_quant=False,
        absmax_fp32=absmax,
        q_absmax_uint8=None,
        second_level_scales=None,
        absmax_offset=0.0,
        double_blocksize=0,
    )


def dequantise_nf4_single(
    encoded: NF4CodecResult,
    codebook: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantise single-quantised NF4 representation back to float64."""
    if encoded.double_quant or encoded.absmax_fp32 is None:
        raise ValueError("Expected a single-quantised NF4CodecResult")
    cb = build_nf4_codebook() if codebook is None else np.asarray(codebook, dtype=np.float64)
    recon = cb[encoded.indices] * encoded.absmax_fp32.astype(np.float64)[:, None]
    return recon.ravel()[: encoded.original_size].reshape(encoded.original_shape)


def quantise_nf4_double(
    weights: np.ndarray,
    blocksize: int = 64,
    double_blocksize: int = 256,
    codebook: np.ndarray | None = None,
) -> NF4CodecResult:
    """Blockwise NF4 quantisation with QLoRA Double Quantisation of absmax scales.

    First-level FP32 absmax constants are centred by subtracting their mean offset
    (as in Dettmers et al., 2023) and quantised symmetrically to 8-bit integers in
    groups of double_blocksize (256), each group storing one FP32 second-level scale.
    """
    if blocksize <= 0 or double_blocksize <= 0:
        raise ValueError("blocksize and double_blocksize must be positive")
    cb = build_nf4_codebook() if codebook is None else np.asarray(codebook, dtype=np.float64)
    blocks, orig_size = _pad_to_blocks(weights, blocksize)
    indices, absmax_fp32 = _quantise_to_codebook(blocks, cb)

    # Second-level quantisation of absmax constants (centred around mean -> [-127, 127])
    absmax_f64 = absmax_fp32.astype(np.float64)
    offset = float(np.mean(absmax_f64))
    centred = absmax_f64 - offset

    n_scales = centred.size
    rem = n_scales % double_blocksize
    if rem != 0:
        centred_padded = np.concatenate([centred, np.zeros(double_blocksize - rem, dtype=np.float64)])
    else:
        centred_padded = centred
    scale_groups = centred_padded.reshape(-1, double_blocksize)
    second_scales = np.max(np.abs(scale_groups), axis=1).astype(np.float32)
    safe_s2 = np.where(second_scales == 0.0, 1.0, second_scales.astype(np.float64))
    # Map [-1, 1] to signed int8 [-127, 127] stored shifted as uint8 [0, 254]
    q_int = np.clip(np.round((scale_groups / safe_s2[:, None]) * 127.0), -127, 127)
    q_uint8 = (q_int + 127).astype(np.uint8)

    return NF4CodecResult(
        indices=indices,
        original_shape=tuple(weights.shape),
        original_size=orig_size,
        blocksize=blocksize,
        double_quant=True,
        absmax_fp32=None,
        q_absmax_uint8=q_uint8,
        second_level_scales=second_scales,
        absmax_offset=offset,
        double_blocksize=double_blocksize,
    )


def dequantise_nf4_double(
    encoded: NF4CodecResult,
    codebook: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantise double-quantised NF4 representation back to float64."""
    if not encoded.double_quant or encoded.q_absmax_uint8 is None or encoded.second_level_scales is None:
        raise ValueError("Expected a double-quantised NF4CodecResult")
    cb = build_nf4_codebook() if codebook is None else np.asarray(codebook, dtype=np.float64)
    n_blocks = encoded.indices.shape[0]
    q_signed = encoded.q_absmax_uint8.astype(np.float64) - 127.0
    recon_centred = (q_signed / 127.0) * encoded.second_level_scales.astype(np.float64)[:, None]
    recon_absmax = (recon_centred.ravel()[:n_blocks] + encoded.absmax_offset).clip(min=0.0)
    recon = cb[encoded.indices] * recon_absmax[:, None]
    return recon.ravel()[: encoded.original_size].reshape(encoded.original_shape)


def compare_4bit_formats(
    num_elements: int = 65536,
    blocksize: int = 64,
    double_blocksize: int = 256,
    seed: int = 5501,
) -> dict[str, dict[str, float]]:
    """Benchmark NF4 (single & double), FP4-E2M1, and uniform INT4 on Gaussian weights.

    Also evaluates a heavy-tailed distribution (Student-t with df=4) to illustrate
    how outlier channels raise block absmax and degrade 4-bit precision.
    """
    rng = np.random.default_rng(seed)
    w_gauss = rng.standard_normal(num_elements)
    w_heavy = rng.standard_t(df=4, size=num_elements)
    w_heavy = w_heavy / np.std(w_heavy)  # unit variance for apples-to-apples RMSE

    codebooks = {
        "nf4_single": (build_nf4_codebook(), False),
        "nf4_double": (build_nf4_codebook(), True),
        "fp4_e2m1": (build_fp4_e2m1_codebook(), False),
        "int4_uniform": (build_int4_symmetric_codebook(), False),
    }

    results: dict[str, dict[str, float]] = {}
    for dist_name, w in (("gaussian_n01", w_gauss), ("heavy_tail_t4", w_heavy)):
        dist_res: dict[str, float] = {}
        sig_power = float(np.mean(w**2))
        for fmt_name, (cb, use_dq) in codebooks.items():
            if use_dq:
                enc = quantise_nf4_double(w, blocksize=blocksize, double_blocksize=double_blocksize, codebook=cb)
                rec = dequantise_nf4_double(enc, codebook=cb)
            else:
                enc = quantise_nf4_single(w, blocksize=blocksize, codebook=cb)
                rec = dequantise_nf4_single(enc, codebook=cb)
            mse = float(np.mean((w - rec) ** 2))
            rmse = math.sqrt(mse)
            snr_db = 10.0 * math.log10(sig_power / max(mse, 1e-18))
            dist_res[f"{fmt_name}_rmse"] = round(rmse, 6)
            dist_res[f"{fmt_name}_snr_db"] = round(snr_db, 3)
        results[dist_name] = dist_res
    return results
