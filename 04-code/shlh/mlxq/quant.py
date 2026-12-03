"""MLX's quantisation formats re-implemented in NumPy (Chapter 13).

Affine (MLX's default mode, documented for mx.quantize, S-0125): each group of g consecutive weights along the
input dimension stores b-bit integers q, a scale s and a bias beta in the input dtype (16 bits each here):
    beta = min(w),  s = (max(w) - min(w)) / (2^b - 1),  q = round((w - beta) / s),  w_hat = s*q + beta
Bits per weight = b + 32/g (b + 0.5 at the default g = 64).

mxfp4 (OCP Microscaling, group 32): elements in E2M1 (values 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives), one
shared power-of-two scale in E8M0 per group: X = 2^(floor(log2(amax)) - 2). 4 + 8/32 = 4.25 bits per weight.
nvfp4 (group 16): E2M1 elements, one E4M3 scale per group (amax / 6 rounded to E4M3); MLX also supports a
per-tensor global scale (mlx 0.32.3 notes), used in this educational approximation. 4 + 8/16 = 4.5 bits per weight.

These are this book's re-implementations of the documented formulas, for measuring error on synthetic layers.
They are not MLX's kernels and are not bit-exact with MLX's files.

Mixed recipes (mlx_lm.convert --quant-predicate, read 28 Nov 2026, S-0184): low bits everywhere, high bits for
lm_head always and for v_proj and down_proj in layers where use_more_bits(i, n) holds (the same rule as
llama.cpp's presets, Chapter 12); group size as given.
"""
from __future__ import annotations
import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _f16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _grouped(w, group):
    _positive_int(group, "group")
    a = np.asarray(w, dtype=np.float64)
    if a.ndim != 2 or not a.size or a.shape[1] % group or not np.isfinite(a).all():
        raise ValueError("expected a finite nonempty 2-D matrix with divisible input width")
    return a


def affine(w, bits=4, group=64):
    """Quantise and dequantise a 2-D matrix (rows x input) group-wise along the input dimension."""
    w = _grouped(w, group)
    if type(bits) is not int or bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError("unsupported educational affine bit width")
    r, c = w.shape
    g = w.reshape(r, c // group, group)
    lo = g.min(axis=2, keepdims=True); hi = g.max(axis=2, keepdims=True)
    levels = 2 ** bits - 1
    with np.errstate(over="ignore", invalid="ignore"):
        s = _f16((hi - lo) / levels)
        beta = _f16(lo)
    if not np.isfinite(s).all() or not np.isfinite(beta).all():
        raise ValueError("scale or bias exceeds float16 range")
    # Constant or underflowed scales need an explicit representation. Zero
    # scale and q=0 reconstruct the stored bias; no unrepresentable epsilon.
    safe = np.where(s == 0, 1.0, s)
    q = np.where(s == 0, 0, np.clip(np.round((g - beta) / safe), 0, levels))
    return (q * s + beta).reshape(r, c)


def affine_group(w, bits):
    """One group by hand: returns (scale, bias, q, w_hat) without 16-bit rounding, for the worked example."""
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or type(bits) is not int or bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError("invalid affine group")
    beta, levels = w.min(), 2 ** bits - 1
    s = (w.max() - beta) / levels
    if not np.isfinite(s):
        raise ValueError("unrepresentable scale")
    if s == 0:
        return s, beta, np.zeros(w.shape, dtype=int), np.full_like(w, beta)
    q = np.clip(np.round((w - beta) / s), 0, levels)
    return s, beta, q.astype(int), q * s + beta


def _e2m1_round(x):
    a = np.abs(x)
    idx = np.abs(a[..., None] - E2M1).argmin(-1)
    return np.sign(x) * E2M1[idx]


def mxfp4(w, group=32):
    if group != 32: raise ValueError("MXFP4 reference group is 32")
    w = _grouped(w, group); r, c = w.shape
    g = w.reshape(r, c // group, group)
    amax = np.abs(g).max(axis=2, keepdims=True); amax[amax == 0] = 1e-30
    X = 2.0 ** (np.floor(np.log2(amax)) - 2)
    return (_e2m1_round(np.clip(g / X, -6, 6)) * X).reshape(r, c)


def _e4m3(x):
    """Round positive values to FP8 E4M3 (3 mantissa bits; normal range only, max 448)."""
    x = np.clip(x, 2 ** -6, 448.0)
    e = np.floor(np.log2(x))
    return np.round(x / 2 ** e * 8) / 8 * 2 ** e


def nvfp4(w, group=16):
    if group != 16: raise ValueError("NVFP4 reference group is 16")
    w = _grouped(w, group); r, c = w.shape
    gmax = np.abs(w).max()
    if gmax == 0: return np.zeros_like(w)
    gs = gmax / (448 * 6)                      # per-tensor global scale so block scales fit E4M3's range
    g = w.reshape(r, c // group, group) / gs
    amax = np.abs(g).max(axis=2, keepdims=True); amax[amax == 0] = 1e-30
    S = _e4m3(amax / 6)
    return (_e2m1_round(np.clip(g / S, -6, 6)) * S * gs).reshape(r, c)


BPW = {"mxfp4": 4.25, "nvfp4": 4.5, "mxfp8": 8.25}


def affine_bpw(bits, group, scale_bits=16):
    for v, n in ((bits, "bits"), (group, "group"), (scale_bits, "scale_bits")):
        _positive_int(v, n)
    return bits + 2 * scale_bits / group


def use_more_bits(i, n):
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


RECIPES = {"mixed_2_6": (2, 6), "mixed_3_4": (3, 4), "mixed_3_6": (3, 6), "mixed_4_6": (4, 6)}


def mlx_kind(kind):
    """Map Chapter 12's GGUF tensor kinds to MLX/Hugging Face module names used by the predicate."""
    return {"attn_v": "v_proj", "ffn_down": "down_proj", "output": "lm_head", "token_embd": "embed_tokens"}.get(kind, kind)


def recipe_bits(recipe, kind, layer, n_layers):
    if kind == "norm":
        return None
    low, high = RECIPES[recipe]
    k = mlx_kind(kind)
    if k == "lm_head":
        return high
    if k in ("v_proj", "down_proj") and use_more_bits(layer, n_layers):
        return high
    return low


def plan_bpw(shape, recipe=None, bits=4, group=64, norm_bits=16):
    """Bits per weight over a whole dense model (Chapter 12's DenseShape) for a uniform setting or a recipe."""
    tot_bits = 0.0; n = 0
    for name, kind, layer, row, nrows in shape.tensors():
        cnt = row * nrows; n += cnt
        if kind == "norm":
            tot_bits += cnt * norm_bits; continue
        b = recipe_bits(recipe, kind, layer, shape.layers) if recipe else bits
        tot_bits += cnt * affine_bpw(b, group)
    return tot_bits / n, n
