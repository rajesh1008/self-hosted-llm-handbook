"""First-principles binary representations and bit-level codecs for LLM number formats.

Covers:
  - IEEE 754 binary32 (FP32) and binary16 (FP16)
  - Google Brain Floating Point (BF16)
  - OCP FP8 E4M3FN (no Inf, S.1111.111 NaN, max 448.0) and E5M2 (Inf+NaN, max 57344.0)
  - AMD CDNA3 FP8 E4M3FNUZ (bias 8, 0x80 NaN, max 240.0) for cross-vendor audit comparison
  - OCP FP4 E2M1 (16 finite codes: {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6})
  - OCP E8M0 unsigned power-of-two shared exponent scale
  - Uniform affine integer quantisation: INT8 & INT4 (symmetric and asymmetric, per-tensor & groupwise)
  - Block-scaled microscaling formats: OCP MXFP4 (g=32, E8M0) and NVIDIA NVFP4 (g=16, E4M3 + FP32)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FloatFormatSpec:
    """Exact bit-field specification of a binary floating-point format."""

    name: str
    total_bits: int
    sign_bits: int
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    has_nan: bool
    fnuz: bool  # True for E4M3FNUZ where 0x80 is NaN and there is no -0
    max_normal: float
    min_positive_normal: float
    min_positive_subnormal: float
    machine_epsilon: float
    finite_encodings: int
    notes: str


FP32_SPEC = FloatFormatSpec(
    name="FP32",
    total_bits=32,
    sign_bits=1,
    exp_bits=8,
    mant_bits=23,
    bias=127,
    has_inf=True,
    has_nan=True,
    fnuz=False,
    max_normal=(2.0 - 2.0**-23) * (2.0**127),
    min_positive_normal=2.0**-126,
    min_positive_subnormal=2.0**-149,
    machine_epsilon=2.0**-23,
    finite_encodings=(2**32) - (2 * (2**23)),
    notes="IEEE 754 binary32; master weights, accumulation, norms, and per-tensor scales.",
)

BF16_SPEC = FloatFormatSpec(
    name="BF16",
    total_bits=16,
    sign_bits=1,
    exp_bits=8,
    mant_bits=7,
    bias=127,
    has_inf=True,
    has_nan=True,
    fnuz=False,
    max_normal=(2.0 - 2.0**-7) * (2.0**127),
    min_positive_normal=2.0**-126,
    min_positive_subnormal=2.0**-133,
    machine_epsilon=2.0**-7,
    finite_encodings=65536 - 256,
    notes="Truncated FP32 exponent range (8 bits) with 7 mantissa bits; immune to FP16 overflow.",
)

FP16_SPEC = FloatFormatSpec(
    name="FP16",
    total_bits=16,
    sign_bits=1,
    exp_bits=5,
    mant_bits=10,
    bias=15,
    has_inf=True,
    has_nan=True,
    fnuz=False,
    max_normal=65504.0,
    min_positive_normal=2.0**-14,
    min_positive_subnormal=2.0**-24,
    machine_epsilon=2.0**-10,
    finite_encodings=65536 - 2048,
    notes="IEEE 754 binary16; 8x finer relative precision than BF16, but overflows above 65,504.",
)

FP8_E4M3_SPEC = FloatFormatSpec(
    name="FP8_E4M3",
    total_bits=8,
    sign_bits=1,
    exp_bits=4,
    mant_bits=3,
    bias=7,
    has_inf=False,
    has_nan=True,
    fnuz=False,
    max_normal=448.0,
    min_positive_normal=2.0**-6,
    min_positive_subnormal=2.0**-9,
    machine_epsilon=2.0**-3,
    finite_encodings=254,
    notes="OCP FP8 E4M3FN: no Inf; only 0x7F and 0xFF are NaN; max finite is 1.75 * 2^8 = 448.",
)

FP8_E4M3FNUZ_SPEC = FloatFormatSpec(
    name="FP8_E4M3FNUZ",
    total_bits=8,
    sign_bits=1,
    exp_bits=4,
    mant_bits=3,
    bias=8,
    has_inf=False,
    has_nan=True,
    fnuz=True,
    max_normal=240.0,
    min_positive_normal=2.0**-7,
    min_positive_subnormal=2.0**-10,
    machine_epsilon=2.0**-3,
    finite_encodings=255,
    notes="AMD CDNA3 FP8 E4M3FNUZ: bias 8, no Inf, no -0 (0x80 is NaN); max finite is 1.875 * 2^7 = 240.",
)

FP8_E5M2_SPEC = FloatFormatSpec(
    name="FP8_E5M2",
    total_bits=8,
    sign_bits=1,
    exp_bits=5,
    mant_bits=2,
    bias=15,
    has_inf=True,
    has_nan=True,
    fnuz=False,
    max_normal=57344.0,
    min_positive_normal=2.0**-14,
    min_positive_subnormal=2.0**-16,
    machine_epsilon=2.0**-2,
    finite_encodings=248,
    notes="OCP/IEEE-style FP8 E5M2: matches FP16 exponent range; Inf at e=31, m=0; NaN at e=31, m!=0.",
)

FP4_E2M1_SPEC = FloatFormatSpec(
    name="FP4_E2M1",
    total_bits=4,
    sign_bits=1,
    exp_bits=2,
    mant_bits=1,
    bias=1,
    has_inf=False,
    has_nan=False,
    fnuz=False,
    max_normal=6.0,
    min_positive_normal=1.0,
    min_positive_subnormal=0.5,
    machine_epsilon=0.5,
    finite_encodings=16,
    notes="OCP FP4 E2M1 element format: all 16 codes finite {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}.",
)

E8M0_SPEC = FloatFormatSpec(
    name="E8M0",
    total_bits=8,
    sign_bits=0,
    exp_bits=8,
    mant_bits=0,
    bias=127,
    has_inf=False,
    has_nan=True,
    fnuz=False,
    max_normal=2.0**127,
    min_positive_normal=2.0**-127,
    min_positive_subnormal=2.0**-127,
    machine_epsilon=1.0,
    finite_encodings=255,
    notes="OCP MX unsigned pure power-of-two scale: 2^(e-127) for e in [0, 254]; e=255 is NaN.",
)

FORMAT_SPECS: dict[str, FloatFormatSpec] = {
    "FP32": FP32_SPEC,
    "BF16": BF16_SPEC,
    "FP16": FP16_SPEC,
    "FP8_E4M3": FP8_E4M3_SPEC,
    "FP8_E4M3FNUZ": FP8_E4M3FNUZ_SPEC,
    "FP8_E5M2": FP8_E5M2_SPEC,
    "FP4_E2M1": FP4_E2M1_SPEC,
    "E8M0": E8M0_SPEC,
}

# Exact ordered positive magnitudes of FP4 E2M1 (codes 0..7)
FP4_E2M1_POSITIVE_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def fp32_to_bits(x: float) -> int:
    """Return the exact 32-bit unsigned integer bit pattern of an IEEE 754 FP32 float."""
    return struct.unpack(">I", struct.pack(">f", float(x)))[0]


def bits_to_fp32(bits: int) -> float:
    """Decode a 32-bit unsigned integer into its exact IEEE 754 FP32 value."""
    return struct.unpack(">f", struct.pack(">I", int(bits) & 0xFFFFFFFF))[0]


def decode_fp32_fields(x: float) -> dict[str, Any]:
    """Dissect an FP32 value into sign, biased/unbiased exponent, mantissa, and classification."""
    bits = fp32_to_bits(x)
    sign = (bits >> 31) & 0x1
    exp_raw = (bits >> 23) & 0xFF
    mant_raw = bits & 0x7FFFFF
    if exp_raw == 0xFF:
        kind = "inf" if mant_raw == 0 else "nan"
        unbiased = None
    elif exp_raw == 0:
        kind = "zero" if mant_raw == 0 else "subnormal"
        unbiased = -126
    else:
        kind = "normal"
        unbiased = exp_raw - 127
    return {
        "value": bits_to_fp32(bits),
        "hex": f"0x{bits:08X}",
        "binary": f"{sign:01b}_{exp_raw:08b}_{mant_raw:023b}",
        "sign": sign,
        "exp_raw": exp_raw,
        "unbiased_exp": unbiased,
        "mant_raw": mant_raw,
        "kind": kind,
    }


def decode_float_bits(bits: int, spec: FloatFormatSpec) -> float:
    """Decode an unsigned integer bit pattern under any FloatFormatSpec (up to 32 bits)."""
    if spec.name == "FP32":
        return bits_to_fp32(bits)
    if spec.name == "E8M0":
        e = int(bits) & 0xFF
        if e == 0xFF:
            return math.nan
        return float(2.0 ** (e - spec.bias))

    mask = (1 << spec.total_bits) - 1
    u = int(bits) & mask
    if spec.fnuz and u == (1 << (spec.total_bits - 1)):
        return math.nan

    mant_mask = (1 << spec.mant_bits) - 1
    exp_mask = (1 << spec.exp_bits) - 1
    sign_bit = (u >> (spec.exp_bits + spec.mant_bits)) & 0x1
    exp_raw = (u >> spec.mant_bits) & exp_mask
    mant_raw = u & mant_mask
    sign = -1.0 if sign_bit else 1.0

    max_exp_field = exp_mask
    if exp_raw == max_exp_field:
        if spec.has_inf:
            if mant_raw == 0:
                return math.copysign(math.inf, sign)
            return math.nan
        if spec.has_nan and not spec.fnuz:
            # OCP E4M3FN: only all-ones mantissa is NaN; all other mantissas are normal!
            if mant_raw == mant_mask:
                return math.nan

    if exp_raw == 0:
        if mant_raw == 0:
            return 0.0 if spec.fnuz else math.copysign(0.0, sign)
        # Subnormal: (-1)^s * 2^(1 - bias) * (mant / 2^M)
        return sign * (2.0 ** (1 - spec.bias)) * (mant_raw / float(1 << spec.mant_bits))

    # Normal: (-1)^s * 2^(e - bias) * (1 + mant / 2^M)
    return sign * (2.0 ** (exp_raw - spec.bias)) * (1.0 + mant_raw / float(1 << spec.mant_bits))


def enumerate_small_format(spec: FloatFormatSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return all bit codes and decoded float64 values for formats with <= 16 bits."""
    if spec.total_bits > 16:
        raise ValueError(f"Refusing to enumerate {spec.total_bits}-bit format {spec.name}")
    n = 1 << spec.total_bits
    codes = np.arange(n, dtype=np.uint32)
    vals = np.array([decode_float_bits(int(c), spec) for c in codes], dtype=np.float64)
    return codes, vals


def _build_positive_lut(spec: FloatFormatSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted positive finite values and their bit codes (sign bit 0) for RNE encoding."""
    codes, vals = enumerate_small_format(spec)
    sign_shift = spec.exp_bits + spec.mant_bits
    pos_mask = ((codes >> sign_shift) == 0) & np.isfinite(vals)
    pos_codes = codes[pos_mask]
    pos_vals = vals[pos_mask]
    order = np.argsort(pos_vals)
    return pos_codes[order], pos_vals[order]


_LUT_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _get_positive_lut(spec: FloatFormatSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.name not in _LUT_CACHE:
        _LUT_CACHE[spec.name] = _build_positive_lut(spec)
    return _LUT_CACHE[spec.name]


def _rne_encode_to_small_float(
    arr: np.ndarray, spec: FloatFormatSpec, saturate: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Exact IEEE-754 Round-to-Nearest Ties-to-Even encoder for small float formats (<= 8 bits).

    Returns (encoded_uint8_codes, dequantised_float64_values).
    """
    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)

    pos_codes, pos_vals = _get_positive_lut(spec)
    sign_shift = spec.exp_bits + spec.mant_bits
    sign_mask = 1 << sign_shift

    neg = np.signbit(flat)
    mag = np.abs(flat)
    out_codes = np.zeros(flat.shape, dtype=np.uint8)
    out_vals = np.zeros(flat.shape, dtype=np.float64)

    # Identify NaN and Inf first
    nan_mask = np.isnan(flat)
    inf_mask = np.isinf(flat)
    fin_mask = ~(nan_mask | inf_mask)

    if np.any(nan_mask):
        if spec.fnuz:
            nan_code = sign_mask
        elif spec.has_nan:
            nan_code = (1 << spec.total_bits) - 1
        else:
            nan_code = int(pos_codes[-1])
        out_codes[nan_mask] = nan_code
        out_vals[nan_mask] = np.nan if spec.has_nan else pos_vals[-1]

    if np.any(inf_mask):
        if spec.has_inf and not saturate:
            exp_all_ones = ((1 << spec.exp_bits) - 1) << spec.mant_bits
            out_codes[inf_mask] = exp_all_ones | (neg[inf_mask].astype(np.uint8) * sign_mask)
            out_vals[inf_mask] = np.where(neg[inf_mask], -np.inf, np.inf)
        else:
            max_code = int(pos_codes[-1])
            out_codes[inf_mask] = max_code | (neg[inf_mask].astype(np.uint8) * sign_mask)
            out_vals[inf_mask] = np.where(neg[inf_mask], -pos_vals[-1], pos_vals[-1])

    if np.any(fin_mask):
        m = mag[fin_mask]
        n_neg = neg[fin_mask]

        # Clamp overflow if saturating; otherwise overflow past midpoint to Inf if format has Inf
        max_val = pos_vals[-1]
        if spec.has_inf and not saturate:
            # Overflow threshold is max_normal + 0.5 * ULP(max_normal)
            last_step = pos_vals[-1] - pos_vals[-2]
            ovf_thresh = max_val + 0.5 * last_step
            ovf_local = m >= ovf_thresh
        else:
            ovf_local = np.zeros_like(m, dtype=bool)
            m = np.minimum(m, max_val)

        # Binary search onto sorted positive representable grid
        idx_hi = np.searchsorted(pos_vals, m, side="left")
        idx_hi = np.clip(idx_hi, 0, len(pos_vals) - 1)
        idx_lo = np.maximum(idx_hi - 1, 0)

        v_lo = pos_vals[idx_lo]
        v_hi = pos_vals[idx_hi]
        d_lo = m - v_lo
        d_hi = v_hi - m

        # Round to nearest; ties to even LSB of bit code
        code_lo = pos_codes[idx_lo]
        code_hi = pos_codes[idx_hi]
        tie = (d_lo == d_hi) & (idx_lo != idx_hi)
        pick_hi = (d_hi < d_lo) | (tie & ((code_hi & 1) == 0))

        chosen_code = np.where(pick_hi, code_hi, code_lo).astype(np.uint8)
        chosen_val = np.where(pick_hi, v_hi, v_lo)

        if spec.fnuz:
            # No -0 in FNUZ: zero always carries sign bit 0
            apply_sign = n_neg & (chosen_code != 0)
            signed_code = np.where(apply_sign, chosen_code | sign_mask, chosen_code)
            signed_val = np.where(apply_sign, -chosen_val, chosen_val)
        else:
            signed_code = np.where(n_neg, chosen_code | sign_mask, chosen_code)
            signed_val = np.where(n_neg, -chosen_val, chosen_val)

        if np.any(ovf_local):
            exp_all_ones = ((1 << spec.exp_bits) - 1) << spec.mant_bits
            signed_code = np.where(
                ovf_local, exp_all_ones | (n_neg.astype(np.uint8) * sign_mask), signed_code
            )
            signed_val = np.where(ovf_local, np.where(n_neg, -np.inf, np.inf), signed_val)

        out_codes[fin_mask] = signed_code
        out_vals[fin_mask] = signed_val

    return out_codes.reshape(orig_shape), out_vals.reshape(orig_shape)


def encode_float_bits(x: float, spec: FloatFormatSpec, saturate: bool = True) -> int:
    """Encode a single scalar into its exact bit representation under spec."""
    if spec.name == "FP32":
        return fp32_to_bits(x)
    if spec.name == "BF16":
        u32 = fp32_to_bits(x)
        if math.isnan(x):
            return 0x7FC0
        # Exact IEEE-754 RNE rounding from FP32 to BF16
        lsb = (u32 >> 16) & 1
        rounding_bias = 0x7FFF + lsb
        return ((u32 + rounding_bias) >> 16) & 0xFFFF
    if spec.name == "FP16":
        with np.errstate(over="ignore"):
            arr = np.array([x], dtype=np.float16)
        return int(arr.view(np.uint16)[0])
    if spec.name == "E8M0":
        if math.isnan(x) or x <= 0.0:
            return 0xFF
        e = int(math.floor(math.log2(x))) + spec.bias
        return max(0, min(254, e))
    codes, _ = _rne_encode_to_small_float(np.array([x], dtype=np.float64), spec, saturate=saturate)
    return int(codes[0])


def quantise_bf16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 Round-to-Nearest Ties-to-Even conversion to BF16 (returned as float64)."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).astype(np.uint64)
    is_nan = np.isnan(f32)
    lsb = (u32 >> 16) & 1
    rounded = (u32 + 0x7FFF + lsb) & 0xFFFF0000
    rounded = np.where(is_nan, np.uint64(0x7FC00000), rounded).astype(np.uint32)
    return rounded.view(np.float32).astype(np.float64)


def quantise_fp16(arr: np.ndarray, saturate: bool = False) -> np.ndarray:
    """Convert to IEEE 754 FP16 (optionally saturating at ±65504 instead of ±Inf)."""
    x = np.asarray(arr, dtype=np.float64)
    if saturate:
        x = np.clip(x, -FP16_SPEC.max_normal, FP16_SPEC.max_normal)
    return x.astype(np.float16).astype(np.float64)


def quantise_fp8_e4m3(
    arr: np.ndarray,
    per_tensor_scale: bool = True,
    fnuz: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Quantise to OCP FP8 E4M3FN (or AMD CDNA3 E4M3FNUZ) with optional per-tensor scaling.

    Returns (uint8_codes, tensor_scale, dequantised_float64).
    """
    spec = FP8_E4M3FNUZ_SPEC if fnuz else FP8_E4M3_SPEC
    x = np.asarray(arr, dtype=np.float64)
    if per_tensor_scale:
        amax = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        scale = amax / spec.max_normal if amax > 0.0 else 1.0
    else:
        scale = 1.0
    codes, q_scaled = _rne_encode_to_small_float(x / scale, spec, saturate=True)
    return codes, scale, q_scaled * scale


def quantise_fp8_e5m2(
    arr: np.ndarray,
    per_tensor_scale: bool = True,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Quantise to OCP FP8 E5M2 with optional per-tensor scaling.

    Returns (uint8_codes, tensor_scale, dequantised_float64).
    """
    spec = FP8_E5M2_SPEC
    x = np.asarray(arr, dtype=np.float64)
    if per_tensor_scale:
        amax = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        scale = amax / spec.max_normal if amax > 0.0 else 1.0
    else:
        scale = 1.0
    codes, q_scaled = _rne_encode_to_small_float(x / scale, spec, saturate=True)
    return codes, scale, q_scaled * scale


def _pad_to_group(flat: np.ndarray, group_size: int) -> tuple[np.ndarray, int]:
    n = flat.size
    rem = n % group_size
    if rem == 0:
        return flat.reshape(-1, group_size), 0
    pad = group_size - rem
    padded = np.concatenate([flat, np.zeros(pad, dtype=flat.dtype)])
    return padded.reshape(-1, group_size), pad


def quantise_int_symmetric(
    arr: np.ndarray,
    bits: int = 8,
    group_size: int | None = None,
    clip_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric uniform integer quantisation onto [-(2^(b-1)-1), +(2^(b-1)-1)].

    Returns (int_codes, scales, dequantised_float64).
    """
    if bits < 2 or bits > 16:
        raise ValueError(f"Unsupported integer bit-width: {bits}")
    if clip_ratio <= 0.0 or clip_ratio > 1.0:
        raise ValueError(f"clip_ratio must be in (0, 1], got {clip_ratio}")

    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)
    qmax = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4

    if group_size is None:
        amax = float(np.max(np.abs(flat))) * clip_ratio if flat.size else 0.0
        scale = amax / float(qmax) if amax > 0.0 else 1.0
        q = np.clip(np.rint(flat / scale), -qmax, qmax).astype(np.int32)
        deq = q.astype(np.float64) * scale
        return q.reshape(orig_shape), np.array([scale], dtype=np.float64), deq.reshape(orig_shape)

    blocks, pad = _pad_to_group(flat, group_size)
    amax = np.max(np.abs(blocks), axis=1) * clip_ratio
    scales = np.where(amax > 0.0, amax / float(qmax), 1.0)
    q_blocks = np.clip(np.rint(blocks / scales[:, None]), -qmax, qmax).astype(np.int32)
    deq_blocks = q_blocks.astype(np.float64) * scales[:, None]
    flat_q = q_blocks.reshape(-1)[: flat.size]
    flat_deq = deq_blocks.reshape(-1)[: flat.size]
    return flat_q.reshape(orig_shape), scales, flat_deq.reshape(orig_shape)


def quantise_int_asymmetric(
    arr: np.ndarray,
    bits: int = 4,
    group_size: int | None = 128,
    clip_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric affine unsigned integer quantisation onto [0, 2^b - 1].

    Uses s = (x_max - x_min) / (2^b - 1), z = clamp(round(-x_min / s), 0, 2^b - 1),
    x_hat = s * (q - z).
    Returns (uint_codes, scales, zero_points, dequantised_float64).
    """
    if bits < 2 or bits > 16:
        raise ValueError(f"Unsupported integer bit-width: {bits}")
    if clip_ratio <= 0.0 or clip_ratio > 1.0:
        raise ValueError(f"clip_ratio must be in (0, 1], got {clip_ratio}")

    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)
    qmax = (1 << bits) - 1  # 15 for UINT4, 255 for UINT8

    if group_size is None:
        xmin = float(np.min(flat)) * clip_ratio if flat.size else 0.0
        xmax = float(np.max(flat)) * clip_ratio if flat.size else 0.0
        span = xmax - xmin
        scale = span / float(qmax) if span > 0.0 else 1.0
        zp = int(np.clip(np.rint(-xmin / scale), 0, qmax)) if span > 0.0 else 0
        q = np.clip(np.rint(flat / scale) + zp, 0, qmax).astype(np.int32)
        deq = (q.astype(np.float64) - float(zp)) * scale
        return (
            q.reshape(orig_shape),
            np.array([scale], dtype=np.float64),
            np.array([zp], dtype=np.int32),
            deq.reshape(orig_shape),
        )

    blocks, pad = _pad_to_group(flat, group_size)
    xmin = np.min(blocks, axis=1) * clip_ratio
    xmax = np.max(blocks, axis=1) * clip_ratio
    span = xmax - xmin
    scales = np.where(span > 0.0, span / float(qmax), 1.0)
    zps = np.where(span > 0.0, np.clip(np.rint(-xmin / scales), 0, qmax), 0).astype(np.int32)
    q_blocks = np.clip(np.rint(blocks / scales[:, None]) + zps[:, None], 0, qmax).astype(np.int32)
    deq_blocks = (q_blocks.astype(np.float64) - zps[:, None].astype(np.float64)) * scales[:, None]
    flat_q = q_blocks.reshape(-1)[: flat.size]
    flat_deq = deq_blocks.reshape(-1)[: flat.size]
    return flat_q.reshape(orig_shape), scales, zps, flat_deq.reshape(orig_shape)


def quantise_mxfp4(
    arr: np.ndarray,
    block_size: int = 32,
    scale_mode: str = "ocp_floor",
) -> dict[str, Any]:
    """OCP Microscaling FP4 (MXFP4) quantiser/dequantiser.

    Block of `block_size` (default 32) FP4 E2M1 elements sharing one 8-bit E8M0
    pure power-of-two scale X = 2^(e - 127).

    scale_mode:
      - "ocp_floor": OCP MX v1.0 Section 6.3 rule: shared_exp = floor(log2(max|block|)) - 2
        (where 2 is emax of E2M1). Note: magnitudes in (6 * X, 8 * X) saturate to 6 * X!
      - "ceil_noclip": shared_exp = ceil(log2(max|block| / 6.0)), guaranteeing zero
        saturation at the cost of coarser rounding when max|block| is just above 6 * 2^k.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if scale_mode not in ("ocp_floor", "ceil_noclip"):
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)
    blocks, _ = _pad_to_group(flat, block_size)

    amax = np.max(np.abs(blocks), axis=1)
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    if scale_mode == "ocp_floor":
        # OCP MX v1.0 Section 6.3: emax(E2M1) = 2 (max normal 6.0 = 1.5 * 2^2)
        shared_exp = np.where(amax > 0.0, np.floor(np.log2(safe_amax)) - 2.0, -127.0)
    else:
        shared_exp = np.where(amax > 0.0, np.ceil(np.log2(safe_amax / 6.0)), -127.0)

    e8m0_codes = np.clip(shared_exp + 127.0, 0.0, 254.0).astype(np.uint8)
    scales = np.where(amax > 0.0, np.power(2.0, e8m0_codes.astype(np.float64) - 127.0), 1.0)

    scaled_blocks = blocks / scales[:, None]
    elem_codes, elem_vals = _rne_encode_to_small_float(scaled_blocks, FP4_E2M1_SPEC, saturate=True)
    deq_blocks = elem_vals * scales[:, None]

    n = flat.size
    return {
        "format": "MXFP4",
        "block_size": block_size,
        "scale_mode": scale_mode,
        "effective_bits_per_param": 4.0 + 8.0 / float(block_size),
        "elem_codes": elem_codes.reshape(-1)[:n].reshape(orig_shape),
        "e8m0_scales": e8m0_codes,
        "scales_float": scales,
        "dequantised": deq_blocks.reshape(-1)[:n].reshape(orig_shape),
        "clipped_elements": int(np.sum(np.abs(scaled_blocks.reshape(-1)[:n]) > 6.0)),
    }


def quantise_nvfp4(
    arr: np.ndarray,
    block_size: int = 16,
) -> dict[str, Any]:
    """NVIDIA NVFP4 quantiser/dequantiser (Blackwell native two-level microscaling).

    Each block of `block_size` (default 16) FP4 E2M1 elements shares one 8-bit FP8 E4M3FN
    scale factor, and the entire tensor shares one FP32 global scale factor so that the
    largest block scale lands at E4M3FN's maximum representable finite value (448.0).

    Exact effective bit-width = 4 + 8/16 = 4.50 bits/param (+ 32/N_tensor negligible).
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)
    blocks, _ = _pad_to_group(flat, block_size)

    tensor_amax = float(np.max(np.abs(flat))) if flat.size > 0 else 0.0
    if tensor_amax == 0.0:
        global_scale = 1.0
    else:
        # Map tensor_amax / 6.0 -> 448.0 in E4M3FN
        global_scale = float(np.float32(tensor_amax / (6.0 * FP8_E4M3_SPEC.max_normal)))
        if global_scale == 0.0:
            global_scale = 1e-30

    block_amax = np.max(np.abs(blocks), axis=1)
    ideal_block_scale = block_amax / (6.0 * global_scale)

    # Quantise each block scale to positive FP8 E4M3FN
    e4m3_scale_codes, e4m3_scale_vals = _rne_encode_to_small_float(
        ideal_block_scale, FP8_E4M3_SPEC, saturate=True
    )
    # Guard against underflowed zero scale on tiny non-zero blocks: snap to min positive subnormal
    underflowed = (block_amax > 0.0) & (e4m3_scale_vals == 0.0)
    if np.any(underflowed):
        e4m3_scale_codes = np.where(underflowed, np.uint8(1), e4m3_scale_codes)
        e4m3_scale_vals = np.where(
            underflowed, FP8_E4M3_SPEC.min_positive_subnormal, e4m3_scale_vals
        )

    eff_scales = np.where(block_amax > 0.0, e4m3_scale_vals * global_scale, 1.0)
    scaled_blocks = blocks / eff_scales[:, None]
    elem_codes, elem_vals = _rne_encode_to_small_float(scaled_blocks, FP4_E2M1_SPEC, saturate=True)
    deq_blocks = elem_vals * eff_scales[:, None]

    n = flat.size
    return {
        "format": "NVFP4",
        "block_size": block_size,
        "effective_bits_per_param": 4.0 + 8.0 / float(block_size) + (32.0 / float(max(n, 1))),
        "asymptotic_bits_per_param": 4.0 + 8.0 / float(block_size),
        "global_scale_fp32": global_scale,
        "elem_codes": elem_codes.reshape(-1)[:n].reshape(orig_shape),
        "e4m3_scales": e4m3_scale_codes,
        "scales_float": eff_scales,
        "dequantised": deq_blocks.reshape(-1)[:n].reshape(orig_shape),
        "clipped_elements": int(np.sum(np.abs(scaled_blocks.reshape(-1)[:n]) > 6.0)),
    }
