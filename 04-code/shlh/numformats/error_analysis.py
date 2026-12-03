"""Quantisation error mathematics, SQNR, outlier clipping vs rounding trade-offs.

Implements:
  - Exact error metrics (MSE, RMSE, MAE, max abs error, SQNR in dB, cosine similarity, relative L2)
  - Analytical uniform noise variance (Delta^2 / 12) and SQNR formulae
  - Clipping vs rounding MSE decomposition sweep under Gaussian and heavy-tailed outlier tensors
  - Full cross-format benchmark harness across FP16, BF16, FP8, INT8, INT4, MXFP4, NVFP4
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from shlh.numformats.formats import (
    quantise_bf16,
    quantise_fp8_e4m3,
    quantise_fp8_e5m2,
    quantise_fp16,
    quantise_int_asymmetric,
    quantise_int_symmetric,
    quantise_mxfp4,
    quantise_nvfp4,
)


@dataclass(frozen=True)
class QuantisationMetrics:
    """Comprehensive numerical error summary between reference tensor x and dequantised x_hat."""

    mse: float
    rmse: float
    mae: float
    max_abs_error: float
    signal_power: float
    sqnr_db: float
    cosine_similarity: float
    relative_l2_error: float
    kurtosis: float
    crest_factor: float


@dataclass(frozen=True)
class ClippingSweepPoint:
    """Decomposed quantisation MSE at a given clipping fraction of max|x|."""

    clip_ratio: float
    clip_threshold: float
    step_delta: float
    mse_total: float
    mse_rounding: float
    mse_clipping: float
    sqnr_db: float
    clipped_fraction: float


@dataclass(frozen=True)
class FormatBenchmarkRow:
    """Single row in a cross-format numerical accuracy comparison."""

    format_name: str
    effective_bits: float
    mse: float
    rmse: float
    max_abs_error: float
    sqnr_db: float
    cosine_similarity: float
    relative_l2_error: float


def compute_kurtosis(x: np.ndarray) -> float:
    """Compute Pearson fourth-moment kurtosis E[(x-mu)^4] / sigma^4 (3.0 for Gaussian)."""
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return 0.0
    mu = float(np.mean(flat))
    centered = flat - mu
    var = float(np.mean(centered**2))
    if var == 0.0:
        return 0.0
    m4 = float(np.mean(centered**4))
    return m4 / (var * var)


def quantisation_metrics(x: np.ndarray, x_hat: np.ndarray) -> QuantisationMetrics:
    """Compute exact numerical distortion metrics between reference x and x_hat."""
    ref = np.asarray(x, dtype=np.float64).reshape(-1)
    hat = np.asarray(x_hat, dtype=np.float64).reshape(-1)
    if ref.shape != hat.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {hat.shape}")

    err = ref - hat
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(err)))
    max_abs_error = float(np.max(np.abs(err))) if ref.size else 0.0
    signal_power = float(np.mean(ref * ref))

    if mse == 0.0:
        sqnr_db = math.inf
    elif signal_power == 0.0:
        sqnr_db = -math.inf
    else:
        sqnr_db = 10.0 * math.log10(signal_power / mse)

    norm_ref = float(np.linalg.norm(ref))
    norm_hat = float(np.linalg.norm(hat))
    if norm_ref > 0.0 and norm_hat > 0.0:
        cosine_sim = float(np.dot(ref, hat) / (norm_ref * norm_hat))
    else:
        cosine_sim = 1.0 if (norm_ref == 0.0 and norm_hat == 0.0) else 0.0

    rel_l2 = float(np.linalg.norm(err) / norm_ref) if norm_ref > 0.0 else 0.0
    rms = math.sqrt(signal_power)
    crest = float(np.max(np.abs(ref)) / rms) if rms > 0.0 else 0.0

    return QuantisationMetrics(
        mse=mse,
        rmse=rmse,
        mae=mae,
        max_abs_error=max_abs_error,
        signal_power=signal_power,
        sqnr_db=sqnr_db,
        cosine_similarity=cosine_sim,
        relative_l2_error=rel_l2,
        kurtosis=compute_kurtosis(ref),
        crest_factor=crest,
    )


def uniform_quantisation_theory(
    bits: int,
    full_scale_amplitude: float = 1.0,
    signal_model: str = "uniform",
    symmetric_odd_grid: bool = True,
) -> dict[str, float]:
    """Closed-form uniform quantisation noise variance Delta^2/12 and SQNR (dB).

    Parameters:
      bits: integer bit-width b >= 2.
      full_scale_amplitude: A such that quantiser covers [-A, +A].
      signal_model:
        - "uniform": x ~ Uniform(-A, A), signal power = A^2 / 3.
        - "sinusoid": x = A * sin(theta), signal power = A^2 / 2 (classic 6.02b + 1.76 dB).
        - "gaussian_3sigma": x ~ N(0, (A/3)^2), signal power = A^2 / 9 (crest factor 3).
        - "gaussian_4sigma": x ~ N(0, (A/4)^2), signal power = A^2 / 16 (crest factor 4).
      symmetric_odd_grid:
        - True: 2^b - 1 levels on [-(2^(b-1)-1), +(2^(b-1)-1)], step Delta = A / (2^(b-1) - 1).
        - False: 2^b intervals across 2A, step Delta = 2A / 2^b.
    """
    if bits < 2:
        raise ValueError("bits must be >= 2")
    if full_scale_amplitude <= 0.0:
        raise ValueError("full_scale_amplitude must be positive")

    if symmetric_odd_grid:
        qmax = float((1 << (bits - 1)) - 1)
        delta = full_scale_amplitude / qmax
    else:
        delta = (2.0 * full_scale_amplitude) / float(1 << bits)

    noise_var = (delta * delta) / 12.0

    if signal_model == "uniform":
        sig_power = (full_scale_amplitude**2) / 3.0
    elif signal_model == "sinusoid":
        sig_power = (full_scale_amplitude**2) / 2.0
    elif signal_model == "gaussian_3sigma":
        sig_power = (full_scale_amplitude / 3.0) ** 2
    elif signal_model == "gaussian_4sigma":
        sig_power = (full_scale_amplitude / 4.0) ** 2
    else:
        raise ValueError(f"Unknown signal_model: {signal_model}")

    sqnr_db = 10.0 * math.log10(sig_power / noise_var)
    return {
        "bits": float(bits),
        "full_scale_amplitude": float(full_scale_amplitude),
        "step_delta": delta,
        "noise_variance_delta2_over_12": noise_var,
        "signal_power": sig_power,
        "sqnr_db": sqnr_db,
    }


def generate_synthetic_tensor(
    n: int,
    distribution: str = "gaussian",
    sigma: float = 0.02,
    seed: int = 20261203,
) -> np.ndarray:
    """Generate deterministic synthetic LLM-like weight or activation tensors.

    Supported distributions:
      - "gaussian": N(0, sigma^2), kurtosis ~ 3.0, crest factor ~ 4.0.
      - "student_t_df3": Heavy-tailed Student-t (df=3) rescaled to RMS ~ sigma.
      - "outlier_channels": 99.5% N(0, sigma^2) + 0.5% emergent outlier spikes at 20*sigma
        (models LLM transformer activation / projection weight outliers).
      - "asymmetric_shifted": N(0.03, sigma^2) modelling shifted post-activation distributions.
    """
    rng = np.random.default_rng(seed)
    if distribution == "gaussian":
        return rng.normal(0.0, sigma, size=n).astype(np.float64)
    if distribution == "student_t_df3":
        raw = rng.standard_t(df=3.0, size=n)
        # Normalise to empirical std = sigma
        return (raw / np.std(raw) * sigma).astype(np.float64)
    if distribution == "outlier_channels":
        base = rng.normal(0.0, sigma, size=n)
        n_outliers = max(1, int(round(0.005 * n)))
        idx = rng.choice(n, size=n_outliers, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_outliers)
        mags = rng.uniform(15.0 * sigma, 25.0 * sigma, size=n_outliers)
        base[idx] = signs * mags
        return base.astype(np.float64)
    if distribution == "asymmetric_shifted":
        return rng.normal(1.5 * sigma, sigma, size=n).astype(np.float64)
    raise ValueError(f"Unknown distribution: {distribution}")


def clipping_vs_rounding_sweep(
    x: np.ndarray,
    bits: int = 4,
    clip_ratios: Sequence[float] | None = None,
) -> list[ClippingSweepPoint]:
    """Sweep symmetric clipping fraction c/max|x| and decompose total MSE into rounding + clipping."""
    ref = np.asarray(x, dtype=np.float64).reshape(-1)
    amax = float(np.max(np.abs(ref)))
    sig_power = float(np.mean(ref * ref))
    qmax = float((1 << (bits - 1)) - 1)

    if clip_ratios is None:
        clip_ratios = [round(0.05 * i, 2) for i in range(2, 21)]

    points: list[ClippingSweepPoint] = []
    for r in clip_ratios:
        thresh = amax * float(r)
        delta = thresh / qmax if thresh > 0.0 else 1.0
        _, _, deq = quantise_int_symmetric(ref, bits=bits, group_size=None, clip_ratio=float(r))
        err_sq = (ref - deq) ** 2
        clipped_mask = np.abs(ref) > thresh
        mse_round = float(np.sum(err_sq[~clipped_mask]) / ref.size)
        mse_clip = float(np.sum(err_sq[clipped_mask]) / ref.size)
        mse_tot = mse_round + mse_clip
        sqnr = 10.0 * math.log10(sig_power / mse_tot) if mse_tot > 0.0 else math.inf
        points.append(
            ClippingSweepPoint(
                clip_ratio=float(r),
                clip_threshold=thresh,
                step_delta=delta,
                mse_total=mse_tot,
                mse_rounding=mse_round,
                mse_clipping=mse_clip,
                sqnr_db=sqnr,
                clipped_fraction=float(np.mean(clipped_mask)),
            )
        )
    return points


def evaluate_all_formats(x: np.ndarray) -> list[FormatBenchmarkRow]:
    """Quantise tensor x across all standard LLM number formats and return exact error rows."""
    ref = np.asarray(x, dtype=np.float64)
    rows: list[FormatBenchmarkRow] = []

    def _add(name: str, eff_bits: float, hat: np.ndarray) -> None:
        m = quantisation_metrics(ref, hat)
        rows.append(
            FormatBenchmarkRow(
                format_name=name,
                effective_bits=eff_bits,
                mse=m.mse,
                rmse=m.rmse,
                max_abs_error=m.max_abs_error,
                sqnr_db=m.sqnr_db,
                cosine_similarity=m.cosine_similarity,
                relative_l2_error=m.relative_l2_error,
            )
        )

    _add("FP16", 16.0, quantise_fp16(ref, saturate=True))
    _add("BF16", 16.0, quantise_bf16(ref))
    _add("FP8_E4M3 (per-tensor)", 8.0, quantise_fp8_e4m3(ref, per_tensor_scale=True)[2])
    _add("FP8_E5M2 (per-tensor)", 8.0, quantise_fp8_e5m2(ref, per_tensor_scale=True)[2])
    _add("INT8 sym (per-tensor)", 8.0, quantise_int_symmetric(ref, bits=8, group_size=None)[2])
    _add("INT8 sym (g128)", 8.0 + 16.0 / 128.0, quantise_int_symmetric(ref, bits=8, group_size=128)[2])
    _add("INT4 sym (per-tensor)", 4.0, quantise_int_symmetric(ref, bits=4, group_size=None)[2])
    _add("INT4 sym (g128)", 4.0 + 16.0 / 128.0, quantise_int_symmetric(ref, bits=4, group_size=128)[2])
    _add("INT4 asym (g128)", 4.0 + 20.0 / 128.0, quantise_int_asymmetric(ref, bits=4, group_size=128)[3])
    _add("INT4 asym (g32)", 4.0 + 32.0 / 32.0, quantise_int_asymmetric(ref, bits=4, group_size=32)[3])

    mx_floor = quantise_mxfp4(ref, block_size=32, scale_mode="ocp_floor")
    _add("MXFP4 (g32, E8M0 OCP)", mx_floor["effective_bits_per_param"], mx_floor["dequantised"])

    mx_ceil = quantise_mxfp4(ref, block_size=32, scale_mode="ceil_noclip")
    _add("MXFP4 (g32, E8M0 ceil)", mx_ceil["effective_bits_per_param"], mx_ceil["dequantised"])

    nv = quantise_nvfp4(ref, block_size=16)
    _add("NVFP4 (g16, E4M3+FP32)", nv["asymptotic_bits_per_param"], nv["dequantised"])

    return rows
