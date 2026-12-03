"""CPU NumPy KV-cache quantisation simulator and Framework 9 KV Risk Card evaluator.

Demonstrates empirically on realistic synthetic Q/K/V tensors why:
1. Keys exhibit persistent channel-wise outliers (requiring per-channel quantisation
   along the sequence axis, as in KIVI / KVQuant), whereas
2. Values exhibit token-wise magnitude spikes without persistent channel outliers
   (requiring per-token quantisation along the head-dimension axis).
3. FP8 E4M3 (per-head scaled) preserves more mantissa precision than FP8 E5M2 while
   remaining well within representable dynamic range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KVQuantBenchmarkResult:
    """Measured attention-output fidelity for a single KV-cache quantisation scheme."""

    scheme: str
    k_axis: str  # "none", "per_tensor", "per_head", "per_token", "per_channel"
    v_axis: str
    bits_per_elem: float
    effective_bits_per_elem: float
    compression_vs_bf16: float
    k_rel_l2: float
    v_rel_l2: float
    attn_out_rel_l2: float
    attn_out_cosine_sim: float
    attn_prob_kl_nats: float
    needle_mass_ref: float
    needle_mass_quant: float
    needle_mass_retention: float


@dataclass(frozen=True)
class KVRiskGateThresholds:
    """Promotion gate thresholds extending Framework 9 to KV-cache quantisation."""

    max_attn_kl_nats: float = 0.015
    max_ruler_drop_pp: float = 1.50
    max_contradiction_drop_pp: float = 1.00
    max_error_cost_delta_usd_mo: float = 3500.0
    min_concurrency_gain_ratio: float = 1.0


@dataclass(frozen=True)
class KVRiskCard:
    """Framework 9 extended Risk Card for KV-cache precision promotion."""

    card_id: str
    organisation: str
    workload: str
    model_name: str
    kv_format: str
    context_tokens: int
    concurrency_bf16: int
    concurrency_candidate: int
    attn_kl_nats: float
    s_niah_pct: float  # single needle (often misleadingly high!)
    ruler_composite_bf16_pct: float
    ruler_composite_cand_pct: float
    contradiction_bf16_pct: float
    contradiction_cand_pct: float
    monthly_requests: int
    cost_per_error_usd: float
    gpu_savings_usd_mo: float
    calibration_sha256: str


@dataclass(frozen=True)
class KVRiskVerdict:
    """Automated pass/block verdict for a KV-cache Quantisation Risk Card."""

    card_id: str
    verdict: str  # "PROMOTE" or "BLOCK"
    concurrency_gain_ratio: float
    ruler_drop_pp: float
    contradiction_drop_pp: float
    expected_error_cost_delta_usd_mo: float
    net_monthly_value_usd: float
    failed_gates: tuple[str, ...]


def generate_synthetic_kv_tensors(
    n_heads: int = 8,
    seq_len: int = 512,
    head_dim: int = 128,
    n_queries: int = 16,
    seed: int = 20261203,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate deterministic Q, K, V tensors matching Transformer KV-cache outlier geometry.

    - Keys (K): 4 persistent outlier channels per head with 12x-16x magnitude across all tokens
      (reflecting pre/post-RoPE persistent channel structure in Llama/Gemma/Qwen).
    - Values (V): uniform channel variance, but 5% of salient tokens (sinks, entities, clauses)
      carry 6x-9x higher token-wise norm across all channels.
    - Embedded needle: token `needle_pos` aligns strongly with query 0 so needle attention mass
      can be measured directly under every quantisation scheme.
    """
    rng = np.random.default_rng(seed)

    # Base Gaussian K and V
    K = rng.standard_normal((n_heads, seq_len, head_dim)).astype(np.float64) * 0.65
    V = rng.standard_normal((n_heads, seq_len, head_dim)).astype(np.float64) * 0.55

    # Persistent channel-wise outliers in Keys (4 channels per head, 12x-16x scale)
    for h in range(n_heads):
        outlier_channels = rng.choice(head_dim, size=4, replace=False)
        scales = rng.uniform(12.0, 16.0, size=4)
        bias = rng.uniform(-3.0, 3.0, size=4)
        K[h, :, outlier_channels] = K[h, :, outlier_channels] * scales[:, None] + bias[:, None]

    # Token-wise magnitude spikes in Values (attention sinks + salient entity tokens)
    salient_tokens = np.concatenate([np.arange(4), rng.choice(np.arange(4, seq_len), size=max(4, seq_len // 20), replace=False)])
    tok_scales = rng.uniform(6.0, 9.0, size=len(salient_tokens))
    V[:, salient_tokens, :] *= tok_scales[None, :, None]

    # Queries
    Q = rng.standard_normal((n_heads, n_queries, head_dim)).astype(np.float64) * 0.55

    # Plant a sharp needle at position `needle_pos` in the middle of the context
    # Use normal (non-outlier) channels for the semantic needle signal so per-token K
    # quantisation genuinely harms semantic retrieval when outliers dominate the token scale!
    needle_pos = seq_len // 2 + 17
    needle_dir = rng.standard_normal((n_heads, head_dim))
    # Zero out top-magnitude channels in needle_dir so the needle lives in normal channels
    for h in range(n_heads):
        ch_norms = np.mean(np.abs(K[h]), axis=0)
        top_ch = np.argsort(ch_norms)[-8:]
        needle_dir[h, top_ch] = 0.0
        needle_dir[h] /= np.linalg.norm(needle_dir[h]) + 1e-12

    K[:, needle_pos, :] += 9.5 * needle_dir
    Q[:, 0, :] = 8.5 * needle_dir + 0.15 * Q[:, 0, :]

    return Q, K, V, needle_pos


def _round_bf16(x: np.ndarray) -> np.ndarray:
    """Emulate BF16 rounding (7 mantissa bits) in float64."""
    x32 = x.astype(np.float32)
    u32 = x32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32).astype(np.float64)


def quantise_fp8(
    x: np.ndarray,
    exp_bits: int = 4,
    mant_bits: int = 3,
    axis: str = "per_head",
) -> np.ndarray:
    """True OCP FP8 (E4M3 or E5M2) simulated quantise-dequantise with explicit scaling.

    - E4M3: bias=7, max normal = 448.0, 3 mantissa bits (higher precision).
    - E5M2: bias=15, max normal = 57344.0, 2 mantissa bits (wider dynamic range).
    """
    if exp_bits == 4 and mant_bits == 3:
        bias = 7
        max_val = 448.0
        min_normal_exp = 1 - bias  # -6
    elif exp_bits == 5 and mant_bits == 2:
        bias = 15
        max_val = 57344.0
        min_normal_exp = 1 - bias  # -14
    else:
        raise ValueError("Only FP8 E4M3 (4,3) and E5M2 (5,2) are supported")

    if axis == "per_tensor":
        amax = np.max(np.abs(x))
        scale = np.maximum(amax / max_val, 1e-12)
    elif axis == "per_head":
        amax = np.max(np.abs(x), axis=(1, 2), keepdims=True)
        scale = np.maximum(amax / max_val, 1e-12)
    elif axis == "per_token":
        amax = np.max(np.abs(x), axis=2, keepdims=True)
        scale = np.maximum(amax / max_val, 1e-12)
    else:
        raise ValueError(f"Unsupported FP8 axis: {axis!r}")

    scaled = np.clip(x / scale, -max_val, max_val)
    sign = np.sign(scaled)
    mag = np.abs(scaled)

    # Normal numbers: exponent e >= min_normal_exp, step = 2^(e - mant_bits)
    # Subnormals: step = 2^(min_normal_exp - mant_bits)
    sub_step = 2.0 ** (min_normal_exp - mant_bits)
    with np.errstate(divide="ignore"):
        raw_exp = np.floor(np.log2(np.where(mag > 0, mag, 1.0)))
    eff_exp = np.maximum(raw_exp, float(min_normal_exp))
    step = np.where(mag < 2.0**min_normal_exp, sub_step, 2.0 ** (eff_exp - mant_bits))
    q_mag = np.round(mag / step) * step
    q_mag = np.minimum(q_mag, max_val)
    return sign * q_mag * scale


def quantise_int_asymmetric_grouped(
    x: np.ndarray,
    bits: int,
    axis: str,
    group_size: int = 32,
    residual_tokens: int = 0,
) -> np.ndarray:
    """Asymmetric uniform integer quantisation along either token axis or channel axis.

    Parameters
    ----------
    x : np.ndarray of shape (n_heads, seq_len, head_dim)
    bits : int (e.g. 8 or 4)
    axis : "per_token" (group across head_dim for each token) or
           "per_channel" (group across seq_len for each channel, as in KIVI)
    group_size : number of elements sharing one (scale, zero_point) pair
    residual_tokens : trailing tokens kept in BF16 (streaming KIVI buffer R)
    """
    if bits < 2 or bits > 8:
        raise ValueError("bits must be between 2 and 8")
    n_heads, seq_len, head_dim = x.shape
    qmax = float((1 << bits) - 1)
    out = x.copy()

    quant_len = max(0, seq_len - residual_tokens) if residual_tokens > 0 else seq_len
    if residual_tokens > 0 and quant_len < seq_len:
        out[:, quant_len:, :] = _round_bf16(x[:, quant_len:, :])
    if quant_len == 0:
        return out

    sub = x[:, :quant_len, :]

    if axis == "per_token":
        if head_dim % group_size != 0:
            raise ValueError(f"head_dim {head_dim} must be divisible by group_size {group_size}")
        n_groups = head_dim // group_size
        reshaped = sub.reshape(n_heads, quant_len, n_groups, group_size)
        vmin = np.min(reshaped, axis=-1, keepdims=True)
        vmax = np.max(reshaped, axis=-1, keepdims=True)
        scale = np.maximum((vmax - vmin) / qmax, 1e-12)
        q = np.clip(np.round((reshaped - vmin) / scale), 0.0, qmax)
        deq = q * scale + vmin
        out[:, :quant_len, :] = deq.reshape(n_heads, quant_len, head_dim)
    elif axis == "per_channel":
        # Group along sequence axis per channel (KIVI key quantisation)
        pad = (group_size - (quant_len % group_size)) % group_size
        if pad > 0:
            padded = np.pad(sub, ((0, 0), (0, pad), (0, 0)), mode="edge")
        else:
            padded = sub
        n_groups = padded.shape[1] // group_size
        reshaped = padded.reshape(n_heads, n_groups, group_size, head_dim)
        vmin = np.min(reshaped, axis=2, keepdims=True)
        vmax = np.max(reshaped, axis=2, keepdims=True)
        scale = np.maximum((vmax - vmin) / qmax, 1e-12)
        q = np.clip(np.round((reshaped - vmin) / scale), 0.0, qmax)
        deq = q * scale + vmin
        out[:, :quant_len, :] = deq.reshape(n_heads, n_groups * group_size, head_dim)[:, :quant_len, :]
    else:
        raise ValueError(f"Unsupported integer KV axis: {axis!r}")

    return out


def _scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact multi-head scaled dot-product attention output and probabilities."""
    d_h = Q.shape[-1]
    logits = np.matmul(Q, np.swapaxes(K, -1, -2)) / math.sqrt(float(d_h))
    logits_stable = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits_stable)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    out = np.matmul(probs, V)
    return out, probs


def _kl_divergence_mean(p_ref: np.ndarray, p_q: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p_ref, eps, 1.0)
    q = np.clip(p_q, eps, 1.0)
    kl = np.sum(p * np.log(p / q), axis=-1)
    return float(np.mean(kl))


def _cosine_similarity_mean(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.sum(a * b, axis=-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return float(np.mean(dot / np.maximum(na * nb, 1e-12)))


def _rel_l2(ref: np.ndarray, est: np.ndarray) -> float:
    return float(np.linalg.norm(est - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def run_kv_quantisation_suite(
    n_heads: int = 8,
    seq_len: int = 512,
    head_dim: int = 128,
    n_queries: int = 16,
    seed: int = 20261203,
) -> list[KVQuantBenchmarkResult]:
    """Run all KV-cache quantisation schemes on the same synthetic Q/K/V benchmark."""
    Q, K, V, needle_pos = generate_synthetic_kv_tensors(
        n_heads=n_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        n_queries=n_queries,
        seed=seed,
    )
    out_ref, probs_ref = _scaled_dot_product_attention(Q, K, V)
    needle_mass_ref = float(np.mean(probs_ref[:, 0, needle_pos]))

    schemes: list[tuple[str, str, str, float, float, np.ndarray, np.ndarray]] = [
        (
            "BF16_ref",
            "none",
            "none",
            16.0,
            16.0,
            _round_bf16(K),
            _round_bf16(V),
        ),
        (
            "FP8_E4M3_per_head",
            "per_head",
            "per_head",
            8.0,
            8.0 + 32.0 / head_dim,
            quantise_fp8(K, 4, 3, "per_head"),
            quantise_fp8(V, 4, 3, "per_head"),
        ),
        (
            "FP8_E5M2_per_head",
            "per_head",
            "per_head",
            8.0,
            8.0 + 32.0 / head_dim,
            quantise_fp8(K, 5, 2, "per_head"),
            quantise_fp8(V, 5, 2, "per_head"),
        ),
        (
            "INT8_per_token_KV",
            "per_token",
            "per_token",
            8.0,
            8.0 + 32.0 / 128.0,
            quantise_int_asymmetric_grouped(K, 8, "per_token", group_size=128),
            quantise_int_asymmetric_grouped(V, 8, "per_token", group_size=128),
        ),
        (
            "INT8_K_ch_V_tok",
            "per_channel",
            "per_token",
            8.0,
            8.0 + 32.0 / 128.0,
            quantise_int_asymmetric_grouped(K, 8, "per_channel", group_size=128),
            quantise_int_asymmetric_grouped(V, 8, "per_token", group_size=128),
        ),
        (
            "INT4_naive_per_token",
            "per_token",
            "per_token",
            4.0,
            4.0 + 32.0 / 32.0,
            quantise_int_asymmetric_grouped(K, 4, "per_token", group_size=32),
            quantise_int_asymmetric_grouped(V, 4, "per_token", group_size=32),
        ),
        (
            "INT4_KIVI_K_ch_V_tok",
            "per_channel",
            "per_token",
            4.0,
            4.0 + 32.0 / 32.0,  # steady-state asymptotic bits/elem (g=32, FP16 scale+zp)
            quantise_int_asymmetric_grouped(K, 4, "per_channel", group_size=32, residual_tokens=64),
            quantise_int_asymmetric_grouped(V, 4, "per_token", group_size=32, residual_tokens=64),
        ),
        (
            "INT4_wrong_K_tok_V_ch",
            "per_token",
            "per_channel",
            4.0,
            4.0 + 32.0 / 32.0,
            quantise_int_asymmetric_grouped(K, 4, "per_token", group_size=32),
            quantise_int_asymmetric_grouped(V, 4, "per_channel", group_size=32),
        ),
    ]

    results: list[KVQuantBenchmarkResult] = []
    for name, k_ax, v_ax, nom_bits, eff_bits, Kq, Vq in schemes:
        out_q, probs_q = _scaled_dot_product_attention(Q, Kq, Vq)
        n_mass_q = float(np.mean(probs_q[:, 0, needle_pos]))
        results.append(
            KVQuantBenchmarkResult(
                scheme=name,
                k_axis=k_ax,
                v_axis=v_ax,
                bits_per_elem=nom_bits,
                effective_bits_per_elem=eff_bits,
                compression_vs_bf16=16.0 / eff_bits,
                k_rel_l2=_rel_l2(K, Kq),
                v_rel_l2=_rel_l2(V, Vq),
                attn_out_rel_l2=_rel_l2(out_ref, out_q),
                attn_out_cosine_sim=_cosine_similarity_mean(out_ref, out_q),
                attn_prob_kl_nats=_kl_divergence_mean(probs_ref, probs_q),
                needle_mass_ref=needle_mass_ref,
                needle_mass_quant=n_mass_q,
                needle_mass_retention=n_mass_q / max(needle_mass_ref, 1e-12),
            )
        )
    return results


def evaluate_kv_risk_card(
    card: KVRiskCard,
    thresholds: KVRiskGateThresholds = KVRiskGateThresholds(),
) -> KVRiskVerdict:
    """Evaluate a KV-cache Quantisation Risk Card against production promotion gates."""
    if not card.calibration_sha256 or len(card.calibration_sha256) < 16:
        raise ValueError("calibration_sha256 must be a valid hash digest (at least 16 hex chars)")

    ruler_drop = max(0.0, card.ruler_composite_bf16_pct - card.ruler_composite_cand_pct)
    contra_drop = max(0.0, card.contradiction_bf16_pct - card.contradiction_cand_pct)
    conc_gain = card.concurrency_candidate / max(1, card.concurrency_bf16)

    # Expected monthly error cost delta from additional missed contradictions/clauses
    err_delta_usd = (contra_drop / 100.0) * float(card.monthly_requests) * card.cost_per_error_usd
    net_val = card.gpu_savings_usd_mo - err_delta_usd

    failed: list[str] = []
    if card.attn_kl_nats > thresholds.max_attn_kl_nats:
        failed.append(
            f"attn_kl_nats ({card.attn_kl_nats:.4f} > {thresholds.max_attn_kl_nats:.4f})"
        )
    if ruler_drop > thresholds.max_ruler_drop_pp:
        failed.append(
            f"ruler_drop_pp ({ruler_drop:.2f} > {thresholds.max_ruler_drop_pp:.2f})"
        )
    if contra_drop > thresholds.max_contradiction_drop_pp:
        failed.append(
            f"contradiction_drop_pp ({contra_drop:.2f} > {thresholds.max_contradiction_drop_pp:.2f})"
        )
    if err_delta_usd > thresholds.max_error_cost_delta_usd_mo:
        failed.append(
            f"error_cost_delta (${err_delta_usd:.0f}/mo > ${thresholds.max_error_cost_delta_usd_mo:.0f}/mo)"
        )
    if conc_gain < thresholds.min_concurrency_gain_ratio:
        failed.append(
            f"concurrency_gain ({conc_gain:.2f}x < {thresholds.min_concurrency_gain_ratio:.2f}x)"
        )

    verdict = "PROMOTE" if not failed else "BLOCK"
    return KVRiskVerdict(
        card_id=card.card_id,
        verdict=verdict,
        concurrency_gain_ratio=conc_gain,
        ruler_drop_pp=ruler_drop,
        contradiction_drop_pp=contra_drop,
        expected_error_cost_delta_usd_mo=err_delta_usd,
        net_monthly_value_usd=net_val,
        failed_gates=tuple(failed),
    )


def kv_result_to_dict(obj: Any) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in obj.__dict__.items()}
