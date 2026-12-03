"""CPU NumPy reference implementations of core Post-Training Quantisation algorithms.

Implements:
  - Uniform symmetric and asymmetric group-wise Round-to-Nearest (RTN)
  - GPTQ: second-order Hessian-inverse column error compensation
  - AWQ: activation-aware salient-channel scaling search
  - SmoothQuant: per-channel activation-to-weight outlier migration (W8A8)
  - QuaRot / SpinQuant: orthogonal Walsh-Hadamard rotation for W4A4 outlier suppression
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LayerQuantResult:
    """Output metrics for a single linear-layer PTQ experiment."""

    method: str
    weight_bits: int
    activation_bits: int
    group_size: int | None
    rel_output_l2_error: float
    output_mse: float
    weight_rel_l2_error: float
    activation_kurtosis_before: float
    activation_kurtosis_after: float
    activation_crest_before: float
    activation_crest_after: float
    extra: dict[str, Any]


def generate_outlier_layer(
    in_features: int = 128,
    out_features: int = 128,
    n_calib: int = 1024,
    n_eval: int = 512,
    outlier_fraction: float = 0.03125,  # 4 channels out of 128 (~3.1%)
    outlier_scale: float = 32.0,
    domain_shift_outliers: bool = False,
    seed: int = 202646,
) -> dict[str, Any]:
    """Generate a synthetic Transformer linear layer with emergent activation outlier channels.

    Activations include realistic inter-channel covariance (rank-32 shared latent subspace
    plus per-channel variance) so second-order Hessian compensation (GPTQ) has true
    cross-channel structure to exploit, alongside 1-3% systematic outlier channels.
    When `domain_shift_outliers=True`, the evaluation set activates a disjoint set of
    salient channels (modelling WikiText calibration vs JSON/code-diff deployment).
    """
    rng = np.random.default_rng(seed)
    # Xavier-like weight matrix
    w = rng.normal(0.0, 1.0 / np.sqrt(in_features), size=(out_features, in_features))

    n_outliers = max(1, int(round(in_features * outlier_fraction)))
    calib_outlier_idx = np.sort(rng.choice(in_features, size=n_outliers, replace=False))

    # Shared correlated activation subspace (common in Transformer residual streams)
    latent_dim = max(8, in_features // 4)
    basis_calib = rng.normal(0.0, 1.0 / np.sqrt(latent_dim), size=(latent_dim, in_features))
    if domain_shift_outliers:
        basis_eval = rng.normal(0.0, 1.0 / np.sqrt(latent_dim), size=(latent_dim, in_features))
    else:
        basis_eval = basis_calib

    def _make_activations(n_samples: int, out_idx: np.ndarray, basis: np.ndarray) -> np.ndarray:
        z = rng.normal(0.0, 1.0, size=(n_samples, latent_dim))
        # Correlated Transformer residual-stream activations + small isotropic noise
        x = 0.96 * (z @ basis) + 0.28 * rng.normal(0.0, 1.0, size=(n_samples, in_features))
        for j in out_idx:
            # Emergent outlier channels amplify the correlated hidden state (preserving cross-channel covariance)
            x[:, j] = outlier_scale * (x[:, j] + 0.25)
        return x

    x_calib = _make_activations(n_calib, calib_outlier_idx, basis_calib)
    if domain_shift_outliers:
        non_calib = np.setdiff1d(np.arange(in_features), calib_outlier_idx)
        eval_outlier_idx = np.sort(rng.choice(non_calib, size=n_outliers, replace=False))
    else:
        eval_outlier_idx = calib_outlier_idx.copy()

    x_eval = _make_activations(n_eval, eval_outlier_idx, basis_eval)

    return {
        "W": w,
        "X_calib": x_calib,
        "X_eval": x_eval,
        "calib_outlier_idx": calib_outlier_idx.tolist(),
        "eval_outlier_idx": eval_outlier_idx.tolist(),
    }


def _kurtosis(arr: np.ndarray) -> float:
    flat = arr.ravel()
    mean = float(np.mean(flat))
    var = float(np.mean((flat - mean) ** 2))
    if var < 1e-18:
        return 0.0
    m4 = float(np.mean((flat - mean) ** 4))
    return m4 / (var * var)


def _crest_factor(arr: np.ndarray) -> float:
    flat = arr.ravel()
    rms = float(np.sqrt(np.mean(flat * flat)))
    if rms < 1e-18:
        return 0.0
    return float(np.max(np.abs(flat)) / rms)


def quantise_symmetric_uniform(
    arr: np.ndarray,
    bits: int,
    group_size: int | None = None,
) -> np.ndarray:
    """Symmetric uniform quantisation along the last axis (per-row or per-group)."""
    if bits < 2 or bits > 16:
        raise ValueError("bits must be in [2, 16]")
    qmax = (1 << (bits - 1)) - 1
    orig_shape = arr.shape

    if group_size is None:
        flat = arr.reshape(-1, orig_shape[-1])
        max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
        scale = np.where(max_abs > 1e-12, max_abs / qmax, 1.0)
        q = np.clip(np.round(flat / scale), -qmax, qmax)
        return (q * scale).reshape(orig_shape)

    last_dim = orig_shape[-1]
    if last_dim % group_size != 0:
        raise ValueError(f"Last dimension {last_dim} must be divisible by group_size {group_size}")
    grouped = arr.reshape(-1, last_dim // group_size, group_size)
    max_abs = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scale = np.where(max_abs > 1e-12, max_abs / qmax, 1.0)
    q = np.clip(np.round(grouped / scale), -qmax, qmax)
    return (q * scale).reshape(orig_shape)


def quantise_asymmetric_uniform(
    arr: np.ndarray,
    bits: int,
    group_size: int | None = None,
) -> np.ndarray:
    """Asymmetric uniform quantisation along the last axis."""
    if bits < 2 or bits > 16:
        raise ValueError("bits must be in [2, 16]")
    qmax = (1 << bits) - 1
    orig_shape = arr.shape

    if group_size is None:
        flat = arr.reshape(-1, orig_shape[-1])
        mn = np.min(flat, axis=1, keepdims=True)
        mx = np.max(flat, axis=1, keepdims=True)
        span = mx - mn
        scale = np.where(span > 1e-12, span / qmax, 1.0)
        zp = np.round(-mn / scale)
        q = np.clip(np.round(flat / scale) + zp, 0, qmax)
        return ((q - zp) * scale).reshape(orig_shape)

    last_dim = orig_shape[-1]
    if last_dim % group_size != 0:
        raise ValueError(f"Last dimension {last_dim} must be divisible by group_size {group_size}")
    grouped = arr.reshape(-1, last_dim // group_size, group_size)
    mn = np.min(grouped, axis=-1, keepdims=True)
    mx = np.max(grouped, axis=-1, keepdims=True)
    span = mx - mn
    scale = np.where(span > 1e-12, span / qmax, 1.0)
    zp = np.round(-mn / scale)
    q = np.clip(np.round(grouped / scale) + zp, 0, qmax)
    return ((q - zp) * scale).reshape(orig_shape)


def _evaluate_linear_error(
    w_ref: np.ndarray,
    w_q: np.ndarray,
    x_eval: np.ndarray,
    x_eval_transformed: np.ndarray | None = None,
    x_eval_quantised: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    y_ref = x_eval @ w_ref.T
    x_used = x_eval_quantised if x_eval_quantised is not None else x_eval
    y_q = x_used @ w_q.T
    diff = y_ref - y_q
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w_ref - w_q) / (np.linalg.norm(w_ref) + 1e-12))

    x_after = x_eval_transformed if x_eval_transformed is not None else x_eval
    return (
        rel_l2,
        mse,
        w_rel,
        _kurtosis(x_eval),
        _kurtosis(x_after),
        _crest_factor(x_eval),
        _crest_factor(x_after),
    )


def run_rtn(
    w: np.ndarray,
    x_eval: np.ndarray,
    weight_bits: int = 4,
    activation_bits: int = 16,
    group_size: int | None = 64,
    asymmetric: bool = False,
) -> LayerQuantResult:
    """Round-to-Nearest baseline for weight-only (W4A16) or weight-and-activation (W8A8/W4A4)."""
    q_fn = quantise_asymmetric_uniform if asymmetric else quantise_symmetric_uniform
    w_q = q_fn(w, bits=weight_bits, group_size=group_size)
    if activation_bits < 16:
        # Per-token dynamic activation quantisation (along hidden dim)
        x_q = quantise_symmetric_uniform(x_eval, bits=activation_bits, group_size=None)
    else:
        x_q = x_eval

    rel_l2, mse, w_rel, k_b, k_a, c_b, c_a = _evaluate_linear_error(w, w_q, x_eval, x_eval, x_q)
    return LayerQuantResult(
        method=f"RTN_W{weight_bits}A{activation_bits}",
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        group_size=group_size,
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
        activation_kurtosis_before=round(k_b, 3),
        activation_kurtosis_after=round(k_a, 3),
        activation_crest_before=round(c_b, 3),
        activation_crest_after=round(c_a, 3),
        extra={"asymmetric": asymmetric},
    )


def run_gptq(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    weight_bits: int = 4,
    group_size: int | None = 64,
    damp_percent: float = 0.01,
    actorder: bool = True,
) -> LayerQuantResult:
    """Exact second-order GPTQ reference implementation on CPU NumPy.

    Computes the damped Hessian H = 2 * (X_calib^T X_calib) / N + lambda * I,
    optionally permutes columns by descending diagonal Hessian (act-order / desc_act),
    inverts via Cholesky, and propagates each column's quantisation residual to all
    remaining unquantised columns via:
        W[:, q+1:] -= ((w_q - quant(w_q)) / H^{-1}_{qq}) * H^{-1}_{q, q+1:}
    """
    out_features, in_features = w.shape
    n_calib = x_calib.shape[0]
    h = (2.0 / n_calib) * (x_calib.T @ x_calib)

    dead = np.diag(h) == 0
    h[dead, dead] = 1.0
    w_work = w.copy()
    w_work[:, dead] = 0.0

    if actorder:
        perm = np.argsort(np.diag(h))[::-1]
        inv_perm = np.argsort(perm)
        w_work = w_work[:, perm]
        h = h[np.ix_(perm, perm)]
    else:
        perm = np.arange(in_features)
        inv_perm = perm

    damp = damp_percent * float(np.median(np.diag(h)))
    h_damped = h + damp * np.eye(in_features)
    cond_number = float(np.linalg.cond(h_damped))

    # Cholesky-based inverse of H_damped -> H_inv, then upper-triangular Cholesky of H_inv
    # Following Frantar et al. (2022) Algorithm 1 exact Cholesky formulation
    chol = np.linalg.cholesky(h_damped)
    chol_inv = np.linalg.inv(chol)
    h_inv = chol_inv.T @ chol_inv
    h_inv_chol = np.linalg.cholesky(h_inv).T  # upper-triangular U such that U^T U = H^{-1}

    qmax = (1 << (weight_bits - 1)) - 1
    w_q = np.zeros_like(w_work)

    # Compute fixed initial group scales before error propagation (prevents outlier drift in group max)
    if group_size is None:
        row_scale = np.maximum(np.max(np.abs(w_work), axis=1), 1e-12) / qmax
        group_scales = None
    else:
        n_groups = (in_features + group_size - 1) // group_size
        group_scales = []
        for g in range(n_groups):
            g_start = g * group_size
            g_end = min(g_start + group_size, in_features)
            g_max = np.max(np.abs(w_work[:, g_start:g_end]), axis=1)
            group_scales.append(np.where(g_max > 1e-12, g_max / qmax, 1.0))
        row_scale = group_scales[0]

    for j in range(in_features):
        if group_scales is not None and (j % group_size == 0):
            row_scale = group_scales[j // group_size]

        col = w_work[:, j]
        q_col = np.clip(np.round(col / row_scale), -qmax, qmax) * row_scale
        w_q[:, j] = q_col

        diag_u = h_inv_chol[j, j]
        if j + 1 < in_features and abs(diag_u) > 1e-15:
            err = (col - q_col) / diag_u
            w_work[:, j + 1 :] -= np.outer(err, h_inv_chol[j, j + 1 :])

    w_q = w_q[:, inv_perm]
    rel_l2, mse, w_rel, k_b, k_a, c_b, c_a = _evaluate_linear_error(w, w_q, x_eval)
    return LayerQuantResult(
        method="GPTQ",
        weight_bits=weight_bits,
        activation_bits=16,
        group_size=group_size,
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
        activation_kurtosis_before=round(k_b, 3),
        activation_kurtosis_after=round(k_a, 3),
        activation_crest_before=round(c_b, 3),
        activation_crest_after=round(c_a, 3),
        extra={
            "damp_percent": damp_percent,
            "actorder": actorder,
            "hessian_cond": round(cond_number, 2),
        },
    )


def run_awq(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    weight_bits: int = 4,
    group_size: int | None = 64,
    n_grid: int = 20,
) -> LayerQuantResult:
    """Activation-Aware Weight Quantisation (AWQ) channel-scaling reference.

    Searches alpha in [0, 1] to minimise calibration output reconstruction error:
        s_j = (mean(|X_calib[:, j]|) ^ alpha) / geomean(...)
        W_hat = quant(W * diag(s)) * diag(s)^{-1}
    """
    s_x = np.mean(np.abs(x_calib), axis=0)
    s_x = np.maximum(s_x, 1e-8)
    y_calib_ref = x_calib @ w.T

    best_alpha = 0.0
    best_loss = float("inf")
    best_scales = np.ones_like(s_x)

    for k in range(n_grid + 1):
        alpha = k / n_grid
        scales = s_x ** alpha
        # Normalise by sqrt(max * min) as in Lin et al. (2023) to centre dynamic range
        scales = scales / np.sqrt(np.max(scales) * np.min(scales))
        w_scaled = w * scales[None, :]
        w_scaled_q = quantise_symmetric_uniform(w_scaled, bits=weight_bits, group_size=group_size)
        w_eff = w_scaled_q / scales[None, :]
        loss = float(np.mean((y_calib_ref - x_calib @ w_eff.T) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_alpha = alpha
            best_scales = scales

    w_scaled = w * best_scales[None, :]
    w_scaled_q = quantise_symmetric_uniform(w_scaled, bits=weight_bits, group_size=group_size)
    w_q_eff = w_scaled_q / best_scales[None, :]

    rel_l2, mse, w_rel, k_b, k_a, c_b, c_a = _evaluate_linear_error(w, w_q_eff, x_eval)
    return LayerQuantResult(
        method="AWQ",
        weight_bits=weight_bits,
        activation_bits=16,
        group_size=group_size,
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
        activation_kurtosis_before=round(k_b, 3),
        activation_kurtosis_after=round(k_a, 3),
        activation_crest_before=round(c_b, 3),
        activation_crest_after=round(c_a, 3),
        extra={
            "best_alpha": round(best_alpha, 3),
            "max_channel_scale": round(float(np.max(best_scales)), 3),
            "min_channel_scale": round(float(np.min(best_scales)), 3),
            "calib_mse": round(best_loss, 6),
        },
    )


def run_smoothquant(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    alpha: float = 0.5,
    bits: int = 8,
) -> LayerQuantResult:
    """SmoothQuant (W8A8) per-channel outlier migration reference.

    Computes s_j = max(|X_calib[:, j]|)^alpha / max(|W[:, j]|)^(1 - alpha),
    transforms X_tilde = X * diag(s)^{-1}, W_tilde = W * diag(s), and quantises
    both activations (per-token) and weights (per-channel) to `bits` bits.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0.0, 1.0]")

    act_max = np.maximum(np.max(np.abs(x_calib), axis=0), 1e-8)
    w_max = np.maximum(np.max(np.abs(w), axis=0), 1e-8)
    s = (act_max ** alpha) / (w_max ** (1.0 - alpha))

    x_smooth = x_eval / s[None, :]
    w_smooth = w * s[None, :]

    x_q = quantise_symmetric_uniform(x_smooth, bits=bits, group_size=None)
    w_q = quantise_symmetric_uniform(w_smooth, bits=bits, group_size=None)

    y_ref = x_eval @ w.T
    y_q = x_q @ w_q.T
    diff = y_ref - y_q
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w_smooth - w_q) / (np.linalg.norm(w_smooth) + 1e-12))

    return LayerQuantResult(
        method="SmoothQuant",
        weight_bits=bits,
        activation_bits=bits,
        group_size=None,
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
        activation_kurtosis_before=round(_kurtosis(x_eval), 3),
        activation_kurtosis_after=round(_kurtosis(x_smooth), 3),
        activation_crest_before=round(_crest_factor(x_eval), 3),
        activation_crest_after=round(_crest_factor(x_smooth), 3),
        extra={
            "alpha": round(alpha, 3),
            "act_dynamic_range_before": round(float(np.max(np.abs(x_eval))), 3),
            "act_dynamic_range_after": round(float(np.max(np.abs(x_smooth))), 3),
            "weight_dynamic_range_before": round(float(np.max(np.abs(w))), 4),
            "weight_dynamic_range_after": round(float(np.max(np.abs(w_smooth))), 4),
        },
    )


def walsh_hadamard_matrix(n: int) -> np.ndarray:
    """Construct exact normalised orthogonal Walsh-Hadamard matrix Q (Q^T Q = I_n)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a positive power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def run_hadamard_rotation(
    w: np.ndarray,
    x_eval: np.ndarray,
    weight_bits: int = 4,
    activation_bits: int = 4,
    group_size: int | None = 64,
    randomise_signs: bool = True,
    seed: int = 202646,
) -> LayerQuantResult:
    """QuaRot / SpinQuant orthogonal Hadamard rotation for low-bit (W4A4 / W8A8) PTQ.

    Exploits computational invariance X W^T = (X Q)(W Q)^T where Q = D H_n / sqrt(n)
    is an orthogonal sign-randomised Hadamard transform (Q^T Q = I).
    """
    in_features = w.shape[1]
    q = walsh_hadamard_matrix(in_features)
    if randomise_signs:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=in_features)
        q = signs[:, None] * q

    orth_err = float(np.max(np.abs(q.T @ q - np.eye(in_features))))

    x_rot = x_eval @ q
    w_rot = w @ q

    x_rot_q = quantise_symmetric_uniform(x_rot, bits=activation_bits, group_size=None)
    w_rot_q = quantise_symmetric_uniform(w_rot, bits=weight_bits, group_size=group_size)

    y_ref = x_eval @ w.T
    y_q = x_rot_q @ w_rot_q.T
    diff = y_ref - y_q
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-12))
    mse = float(np.mean(diff * diff))
    w_rel = float(np.linalg.norm(w_rot - w_rot_q) / (np.linalg.norm(w_rot) + 1e-12))

    return LayerQuantResult(
        method=f"QuaRot_Hadamard_W{weight_bits}A{activation_bits}",
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        group_size=group_size,
        rel_output_l2_error=round(rel_l2, 6),
        output_mse=round(mse, 6),
        weight_rel_l2_error=round(w_rel, 6),
        activation_kurtosis_before=round(_kurtosis(x_eval), 3),
        activation_kurtosis_after=round(_kurtosis(x_rot), 3),
        activation_crest_before=round(_crest_factor(x_eval), 3),
        activation_crest_after=round(_crest_factor(x_rot), 3),
        extra={
            "orthogonality_max_err": orth_err,
            "randomise_signs": randomise_signs,
        },
    )


def smoothquant_alpha_sweep(
    w: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    alphas: list[float] | None = None,
    bits: int = 8,
) -> list[dict[str, Any]]:
    """Sweep migration exponent alpha to show activation vs weight error trade-off."""
    if alphas is None:
        alphas = [round(i * 0.1, 1) for i in range(11)]
    out: list[dict[str, Any]] = []
    for a in alphas:
        res = run_smoothquant(w, x_calib, x_eval, alpha=a, bits=bits)
        out.append(
            {
                "alpha": a,
                "rel_output_l2_error": res.rel_output_l2_error,
                "output_mse": res.output_mse,
                "weight_rel_l2_error": res.weight_rel_l2_error,
                "act_crest_after": res.activation_crest_after,
                "act_dynamic_range_after": res.extra["act_dynamic_range_after"],
                "weight_dynamic_range_after": res.extra["weight_dynamic_range_after"],
            }
        )
    return out
