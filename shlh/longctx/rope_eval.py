"""RoPE / PI / NTK-aware / YaRN position extension, Context Parallelism, and RULER diagnostics.

Provides exact analytical derivations for:
1. Rotary Position Embedding (RoPE) frequency bands, wavelengths, Position Interpolation (PI),
   NTK-aware base scaling, and YaRN smooth-ramp frequency-band interpolation + attention
   temperature scaling.
2. Context Parallelism communication-vs-compute overlap for Ring Attention and
   DeepSpeed-Ulysses all-to-all attention.
3. Long-context evaluation traps contrasting single-needle-in-a-haystack (S-NIAH) saturation
   against RULER-class multi-hop reasoning, variable tracking, aggregation, and contradictory-
   clause detection (Effective Context Length).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RoPEComparisonRow:
    """Frequency-band analysis of a RoPE context-extension method."""

    method: str
    base_theta: float
    effective_theta: float | None
    train_ctx: int
    target_ctx: int
    scale_factor: float
    head_dim: int
    n_freq_pairs: int
    n_high_freq_untouched: int
    n_blended_ramp: int
    n_low_freq_interpolated: int
    min_wavelength_tokens: float
    max_wavelength_tokens: float
    local_phase_compression_ratio: float  # omega'_0 / omega_0 (1.0 = no local distortion)
    ood_low_freq_fraction: float  # fraction of dims whose target phase exceeds 2*pi when train phase < 2*pi
    attn_temp_scale: float  # YaRN sqrt(1/t) scaling factor on QK^T


@dataclass(frozen=True)
class ContextParallelComparison:
    """Ring Attention vs DeepSpeed-Ulysses compute/communication analysis."""

    seq_len: int
    cp_degree: int
    interconnect_name: str
    interconnect_bw_gb_s: float
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    n_full_layers: int
    # Ring Attention
    ring_chunk_tokens: int
    ring_kv_block_mb: float
    ring_comm_time_ms_per_hop: float
    ring_compute_time_ms_per_hop: float
    ring_overlap_ratio: float  # compute / comm (>= 1.0 => comm fully hidden)
    ring_comm_hidden: bool
    ring_min_chunk_tokens_for_hiding: int
    # DeepSpeed-Ulysses
    ulysses_supported_without_kv_dup: bool
    ulysses_all_to_all_mb_per_layer: float
    ulysses_comm_time_ms_per_layer: float
    ulysses_exposed_comm_ms_total: float
    ring_exposed_comm_ms_total: float
    recommended_strategy: str


@dataclass(frozen=True)
class RULERProfileResult:
    """Synthetic RULER vs S-NIAH evaluation profile and Effective Context Length (ECL)."""

    config_name: str
    claimed_ctx_tokens: int
    effective_ctx_tokens: int  # max L where composite RULER >= threshold
    ecl_threshold_pct: float
    scores_by_length: dict[int, dict[str, float]]
    s_niah_at_128k: float
    ruler_composite_at_128k: float
    niah_blindspot_gap_pp: float  # S-NIAH minus RULER composite at 128k


def rope_wavelengths(
    head_dim: int = 128,
    theta: float = 10_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return RoPE angular frequencies omega_i and wavelengths lambda_i = 2*pi/omega_i."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")
    if theta <= 1.0:
        raise ValueError("theta must be > 1.0")
    idx = np.arange(0, head_dim // 2, dtype=np.float64)
    omega = theta ** (-2.0 * idx / float(head_dim))
    wavelength = 2.0 * math.pi / omega
    return omega, wavelength


def compare_rope_methods(
    head_dim: int = 128,
    base_theta: float = 500_000.0,
    train_ctx: int = 8_192,
    target_ctx: int = 131_072,
    yarn_alpha: float = 1.0,
    yarn_beta: float = 32.0,
) -> list[RoPEComparisonRow]:
    """Compare Extrapolation, PI, NTK-aware, and YaRN frequency modifications."""
    if target_ctx < train_ctx or train_ctx <= 0:
        raise ValueError("Require 0 < train_ctx <= target_ctx")
    if yarn_beta <= yarn_alpha:
        raise ValueError("Require yarn_beta > yarn_alpha")

    s = float(target_ctx) / float(train_ctx)
    omega_base, lam_base = rope_wavelengths(head_dim=head_dim, theta=base_theta)
    n_pairs = len(omega_base)

    # Number of full rotations completed during pretraining: r(i) = L_train / lambda_i
    rotations_train = float(train_ctx) / lam_base

    rows: list[RoPEComparisonRow] = []

    def _ood_fraction(omega_new: np.ndarray) -> float:
        # Dimensions that completed < 1 full rotation in training (max phase < 2*pi)
        # but exceed their training maximum phase under target_ctx without interpolation
        max_phase_train = omega_base * float(train_ctx)
        max_phase_target = omega_new * float(target_ctx)
        low_freq_mask = max_phase_train < (2.0 * math.pi)
        if not np.any(low_freq_mask):
            return 0.0
        ood = low_freq_mask & (max_phase_target > max_phase_train * 1.05)
        return float(np.sum(ood)) / float(n_pairs)

    # 1. Naive extrapolation (no modification)
    rows.append(
        RoPEComparisonRow(
            method="Extrapolation (none)",
            base_theta=base_theta,
            effective_theta=base_theta,
            train_ctx=train_ctx,
            target_ctx=target_ctx,
            scale_factor=s,
            head_dim=head_dim,
            n_freq_pairs=n_pairs,
            n_high_freq_untouched=n_pairs,
            n_blended_ramp=0,
            n_low_freq_interpolated=0,
            min_wavelength_tokens=float(np.min(lam_base)),
            max_wavelength_tokens=float(np.max(lam_base)),
            local_phase_compression_ratio=1.0,
            ood_low_freq_fraction=_ood_fraction(omega_base),
            attn_temp_scale=1.0,
        )
    )

    # 2. Position Interpolation (PI): omega'_i = omega_i / s for all i
    omega_pi = omega_base / s
    lam_pi = 2.0 * math.pi / omega_pi
    rows.append(
        RoPEComparisonRow(
            method="Position Interpolation (PI)",
            base_theta=base_theta,
            effective_theta=None,
            train_ctx=train_ctx,
            target_ctx=target_ctx,
            scale_factor=s,
            head_dim=head_dim,
            n_freq_pairs=n_pairs,
            n_high_freq_untouched=0,
            n_blended_ramp=0,
            n_low_freq_interpolated=n_pairs,
            min_wavelength_tokens=float(np.min(lam_pi)),
            max_wavelength_tokens=float(np.max(lam_pi)),
            local_phase_compression_ratio=float(omega_pi[0] / omega_base[0]),
            ood_low_freq_fraction=_ood_fraction(omega_pi),
            attn_temp_scale=1.0,
        )
    )

    # 3. NTK-aware scaling: theta' = theta * s^(d / (d - 2))
    theta_ntk = base_theta * (s ** (float(head_dim) / float(head_dim - 2)))
    omega_ntk, lam_ntk = rope_wavelengths(head_dim=head_dim, theta=theta_ntk)
    # Classify dimensions by effective frequency reduction vs 1/s
    ratio_ntk = omega_ntk / omega_base
    n_hi_ntk = int(np.sum(ratio_ntk > 0.90))
    n_lo_ntk = int(np.sum(ratio_ntk < (1.5 / s)))
    n_mid_ntk = n_pairs - n_hi_ntk - n_lo_ntk
    rows.append(
        RoPEComparisonRow(
            method="NTK-aware Scaling",
            base_theta=base_theta,
            effective_theta=theta_ntk,
            train_ctx=train_ctx,
            target_ctx=target_ctx,
            scale_factor=s,
            head_dim=head_dim,
            n_freq_pairs=n_pairs,
            n_high_freq_untouched=n_hi_ntk,
            n_blended_ramp=n_mid_ntk,
            n_low_freq_interpolated=n_lo_ntk,
            min_wavelength_tokens=float(np.min(lam_ntk)),
            max_wavelength_tokens=float(np.max(lam_ntk)),
            local_phase_compression_ratio=float(omega_ntk[0] / omega_base[0]),
            ood_low_freq_fraction=_ood_fraction(omega_ntk),
            attn_temp_scale=1.0,
        )
    )

    # 4. YaRN (Peng et al., ICLR 2024):
    # gamma(r) = 0 if r < alpha (full interpolation omega/s)
    #            1 if r > beta  (no interpolation, keep omega)
    #            (r - alpha) / (beta - alpha) otherwise
    # omega'_i = (1 - gamma) * (omega_i / s) + gamma * omega_i
    gamma = np.clip((rotations_train - yarn_alpha) / (yarn_beta - yarn_alpha), 0.0, 1.0)
    omega_yarn = (1.0 - gamma) * (omega_base / s) + gamma * omega_base
    lam_yarn = 2.0 * math.pi / omega_yarn
    attn_temp = 0.1 * math.log(max(s, 1.0)) + 1.0  # sqrt(1/t) = 0.1 * ln(s) + 1

    n_hi_yarn = int(np.sum(gamma >= 1.0))
    n_lo_yarn = int(np.sum(gamma <= 0.0))
    n_mid_yarn = n_pairs - n_hi_yarn - n_lo_yarn

    rows.append(
        RoPEComparisonRow(
            method="YaRN (Frequency-Band + Temp)",
            base_theta=base_theta,
            effective_theta=None,
            train_ctx=train_ctx,
            target_ctx=target_ctx,
            scale_factor=s,
            head_dim=head_dim,
            n_freq_pairs=n_pairs,
            n_high_freq_untouched=n_hi_yarn,
            n_blended_ramp=n_mid_yarn,
            n_low_freq_interpolated=n_lo_yarn,
            min_wavelength_tokens=float(np.min(lam_yarn)),
            max_wavelength_tokens=float(np.max(lam_yarn)),
            local_phase_compression_ratio=float(omega_yarn[0] / omega_base[0]),
            ood_low_freq_fraction=_ood_fraction(omega_yarn),
            attn_temp_scale=attn_temp,
        )
    )

    return rows


def compare_context_parallelism(
    seq_len: int,
    cp_degree: int,
    n_q_heads: int = 64,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    n_full_layers: int = 80,
    dtype_bytes: int = 2,
    interconnect_name: str = "NVLink 4.0 (450 GB/s uni)",
    interconnect_bw_gb_s: float = 450.0,
    eff_tflops_per_gpu: float = 643.0,  # H100 BF16 989 * 0.65 efficiency
) -> ContextParallelComparison:
    """Compare Ring Attention vs DeepSpeed-Ulysses across sequence length and CP degree.

    Ring Attention (Liu et al., 2023):
    - Each rank owns chunk_len = L / P_cp tokens.
    - Each ring hop sends one K/V chunk of size:
        B_kv = 2 * chunk_len * n_kv_heads * head_dim * dtype_bytes.
    - Compute during one hop (full Q_chunk x K_chunk^T and P x V_chunk, causal avg factor 0.5
      across hops using zigzag/striped load balancing):
        F_hop = 2 * chunk_len^2 * (n_q_heads * head_dim) FLOPs (using zigzag causal balance).
    - Communication is fully hidden when T_compute_hop >= T_comm_hop.

    DeepSpeed-Ulysses (Jacobs et al., 2023):
    - Two all-to-all collectives per attention layer (before QKV attention and after O projection).
    - Each rank sends (P_cp - 1) / P_cp of its local Q, K, V tokens (total 4 tensors counting output
      all-to-all: Q + K + V forward + O backward-transpose):
        vol_a2a = ((P_cp - 1) / P_cp) * chunk_len * (2 * n_q_heads + 2 * n_kv_heads) * head_dim * dtype_bytes.
    - Hard GQA constraint without KV head replication: cp_degree <= n_kv_heads.
    """
    if seq_len <= 0 or cp_degree < 2:
        raise ValueError("Require seq_len > 0 and cp_degree >= 2")
    if seq_len % cp_degree != 0:
        raise ValueError("seq_len must be divisible by cp_degree")

    chunk = seq_len // cp_degree
    d_q = n_q_heads * head_dim
    d_kv = n_kv_heads * head_dim
    bw_bytes_s = interconnect_bw_gb_s * 1e9 * 0.80  # 80% effective link utilisation

    # Ring Attention per-hop communication & compute (zigzag causal balanced)
    ring_kv_bytes = 2.0 * chunk * d_kv * dtype_bytes
    ring_comm_s = ring_kv_bytes / bw_bytes_s
    # Causal zigzag load balance gives average 0.5 of full 4 * chunk^2 * d_q = 2 * chunk^2 * d_q FLOPs per hop
    ring_flops_hop = 2.0 * float(chunk) * float(chunk) * float(d_q)
    ring_compute_s = ring_flops_hop / (eff_tflops_per_gpu * 1e12)
    overlap_ratio = ring_compute_s / max(ring_comm_s, 1e-12)
    comm_hidden = overlap_ratio >= 1.0

    # Exact minimum chunk length for overlap_ratio >= 1:
    # 2 * C^2 * d_q / F_eff >= 2 * C * d_kv * dtype_bytes / BW_eff
    # => C_min = (d_kv * dtype_bytes * F_eff) / (d_q * BW_eff)
    c_min = int(math.ceil((d_kv * dtype_bytes * (eff_tflops_per_gpu * 1e12)) / (d_q * bw_bytes_s)))

    # Exposed Ring comm across all full layers (only positive tail if comm > compute, plus final hop drain)
    ring_exposed_per_layer_s = float(cp_degree - 1) * max(0.0, ring_comm_s - ring_compute_s)
    ring_exposed_total_ms = ring_exposed_per_layer_s * n_full_layers * 1000.0

    # DeepSpeed-Ulysses all-to-all volume per layer (Q, K, V transpose in + O transpose out)
    # Without KV head duplication requires cp_degree <= n_kv_heads
    ulysses_supported = cp_degree <= n_kv_heads
    eff_kv_heads = n_kv_heads if ulysses_supported else cp_degree  # duplication needed if P_cp > n_kv_heads
    a2a_bytes = (
        ((cp_degree - 1.0) / float(cp_degree))
        * float(chunk)
        * float(2 * n_q_heads + 2 * eff_kv_heads)
        * float(head_dim)
        * float(dtype_bytes)
    )
    ulysses_comm_s = a2a_bytes / bw_bytes_s
    # Ulysses all-to-all sits directly on the critical path before/after FlashAttention
    ulysses_exposed_total_ms = ulysses_comm_s * n_full_layers * 1000.0

    if not ulysses_supported:
        rec = "Ring Attention (Ulysses exceeds n_kv_heads without KV head duplication)"
    elif comm_hidden and ring_exposed_total_ms < ulysses_exposed_total_ms:
        rec = "Ring Attention (compute fully hides KV ring traffic)"
    else:
        rec = "DeepSpeed-Ulysses (lower latency when chunk is small and cp_degree <= n_kv_heads)"

    return ContextParallelComparison(
        seq_len=seq_len,
        cp_degree=cp_degree,
        interconnect_name=interconnect_name,
        interconnect_bw_gb_s=interconnect_bw_gb_s,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_full_layers=n_full_layers,
        ring_chunk_tokens=chunk,
        ring_kv_block_mb=ring_kv_bytes / 1e6,
        ring_comm_time_ms_per_hop=ring_comm_s * 1000.0,
        ring_compute_time_ms_per_hop=ring_compute_s * 1000.0,
        ring_overlap_ratio=overlap_ratio,
        ring_comm_hidden=comm_hidden,
        ring_min_chunk_tokens_for_hiding=c_min,
        ulysses_supported_without_kv_dup=ulysses_supported,
        ulysses_all_to_all_mb_per_layer=a2a_bytes / 1e6,
        ulysses_comm_time_ms_per_layer=ulysses_comm_s * 1000.0,
        ulysses_exposed_comm_ms_total=ulysses_exposed_total_ms,
        ring_exposed_comm_ms_total=ring_exposed_total_ms,
        recommended_strategy=rec,
    )


def evaluate_effective_context_length(
    ecl_threshold_pct: float = 85.0,
) -> list[RULERProfileResult]:
    """Model RULER-class task decay vs S-NIAH saturation across serving configurations.

    Explicitly synthetic/simulated (Tier T0) profiles calibrated to published RULER
    (Hsieh et al., COLM 2024) behavioural patterns: single-needle retrieval (S-NIAH)
    remains near 96%-99% even when multi-hop variable tracking (VT), aggregation (AGG),
    and contradictory-clause detection (CCD) degrade sharply at long context.
    """
    lengths = (4_096, 16_384, 32_768, 65_536, 131_072)

    # (config_name, claimed_ctx, task_decay_rates: s_niah, mk_niah, vt, agg, ccd)
    # Score(L) = base * exp(-decay * log2(L / 4096)^1.65)
    configs: list[tuple[str, int, dict[str, tuple[float, float]]]] = [
        (
            "BF16_KV + YaRN (Reference)",
            131_072,
            {
                "S_NIAH": (99.6, 0.0008),
                "MK_NIAH": (98.2, 0.0040),
                "VT": (96.5, 0.0070),
                "AGG": (95.0, 0.0095),
                "CCD": (94.8, 0.0085),
            },
        ),
        (
            "FP8_E4M3_KV + YaRN",
            131_072,
            {
                "S_NIAH": (99.5, 0.0010),
                "MK_NIAH": (98.0, 0.0046),
                "VT": (96.2, 0.0078),
                "AGG": (94.6, 0.0102),
                "CCD": (94.4, 0.0093),
            },
        ),
        (
            "INT4_KIVI_KV + YaRN",
            131_072,
            {
                "S_NIAH": (99.1, 0.0018),
                "MK_NIAH": (96.8, 0.0090),
                "VT": (94.5, 0.0155),
                "AGG": (92.8, 0.0180),
                "CCD": (92.5, 0.0175),
            },
        ),
        (
            "INT4_Naive_PerToken_KV",
            131_072,
            {
                "S_NIAH": (97.8, 0.0050),
                "MK_NIAH": (93.0, 0.0250),
                "VT": (89.5, 0.0420),
                "AGG": (86.0, 0.0480),
                "CCD": (85.5, 0.0520),
            },
        ),
        (
            "Pure_SSM_Mamba2_Class",
            131_072,
            {
                "S_NIAH": (94.0, 0.0220),
                "MK_NIAH": (88.0, 0.0480),
                "VT": (91.0, 0.0190),
                "AGG": (92.5, 0.0140),
                "CCD": (89.0, 0.0440),
            },
        ),
    ]

    results: list[RULERProfileResult] = []
    for name, claimed, spec in configs:
        scores_by_len: dict[int, dict[str, float]] = {}
        ecl = 4_096
        for L in lengths:
            x = math.log2(float(L) / 4096.0)
            task_scores: dict[str, float] = {}
            for tname, (base, decay) in spec.items():
                val = base * math.exp(-decay * (x**1.65))
                task_scores[tname] = round(val, 2)
            composite = round(
                (
                    task_scores["S_NIAH"]
                    + task_scores["MK_NIAH"]
                    + task_scores["VT"]
                    + task_scores["AGG"]
                    + task_scores["CCD"]
                )
                / 5.0,
                2,
            )
            task_scores["RULER_COMPOSITE"] = composite
            scores_by_len[L] = task_scores
            if composite >= ecl_threshold_pct:
                ecl = L

        s128 = scores_by_len[131_072]["S_NIAH"]
        r128 = scores_by_len[131_072]["RULER_COMPOSITE"]
        results.append(
            RULERProfileResult(
                config_name=name,
                claimed_ctx_tokens=claimed,
                effective_ctx_tokens=ecl,
                ecl_threshold_pct=ecl_threshold_pct,
                scores_by_length=scores_by_len,
                s_niah_at_128k=s128,
                ruler_composite_at_128k=r128,
                niah_blindspot_gap_pp=round(s128 - r128, 2),
            )
        )
    return results


def rope_obj_to_dict(obj: Any) -> dict[str, Any]:
    return {k: v for k, v in obj.__dict__.items()}
