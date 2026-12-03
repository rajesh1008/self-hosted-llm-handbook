"""Sparse MoE expert activation, weight-amplification collapse, and decode roofline solver.

Derives exact expected distinct activated experts as a function of batch size B
under both uniform and Zipfian-skewed routing, computes the critical collapse
batch size B_collapse(tau), and solves the MoE decode arithmetic-intensity roofline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

from .models import GB_DECIMAL, HardwareSpec, ModelSpec, QuantProfile


def expected_active_experts_uniform(num_experts: int, top_k: int, batch_size: int) -> float:
    """Exact expected number of distinct routed experts activated in a batch of B tokens.

    Each token selects top_k distinct experts out of num_experts uniformly at random.
    The probability that any given expert is NOT chosen by one token is (1 - k/E).
    Across B independent tokens, the expected number of distinct activated experts is:
        E_active(B) = E * (1 - (1 - k / E)^B)
    """
    if num_experts <= 0 or top_k <= 0 or batch_size <= 0:
        return 0.0
    if top_k >= num_experts:
        return float(num_experts)
    p_miss = 1.0 - (top_k / num_experts)
    return num_experts * (1.0 - (p_miss**batch_size))


def zipf_inclusion_probabilities(
    num_experts: int, top_k: int, alpha: float
) -> List[float]:
    """Compute per-expert single-token inclusion probabilities p_e in [0, 1] with sum(p_e) = top_k.

    Uses rank-weighted Zipf distribution q_e ~ e^(-alpha) scaled to sum to top_k,
    iteratively capping any expert probability at 1.0 and redistributing excess mass
    so that sum_e p_e = top_k exactly holds (required for top-k without replacement).
    """
    if num_experts <= 0 or top_k <= 0:
        return []
    if alpha < 0.0:
        raise ValueError("Zipf exponent alpha must be non-negative.")
    if top_k >= num_experts:
        return [1.0] * num_experts

    raw = [1.0 / ((i + 1) ** alpha) for i in range(num_experts)]
    probs = [0.0] * num_experts
    remaining_indices = list(range(num_experts))
    remaining_mass = float(top_k)

    while remaining_indices and remaining_mass > 1e-12:
        raw_sum = sum(raw[i] for i in remaining_indices)
        next_remaining: List[int] = []
        capped_any = False
        for i in remaining_indices:
            val = remaining_mass * (raw[i] / raw_sum)
            if val >= 1.0:
                probs[i] = 1.0
                remaining_mass -= 1.0
                capped_any = True
            else:
                probs[i] = val
                next_remaining.append(i)
        if not capped_any:
            break
        remaining_indices = next_remaining
    return probs


def expected_active_experts_skewed(
    inclusion_probs: Sequence[float], batch_size: int
) -> float:
    """Exact expected distinct activated experts under non-uniform marginal inclusion probs p_e.

    E_active_skew(B) = sum_e (1 - (1 - p_e)^B).
    By concavity of f(p) = 1 - (1 - p)^B and Jensen's inequality, E_active_skew(B) <= E_active_uniform(B).
    """
    if batch_size <= 0:
        return 0.0
    total = 0.0
    for p in inclusion_probs:
        p_clamped = min(1.0, max(0.0, p))
        total += 1.0 - ((1.0 - p_clamped) ** batch_size)
    return total


def collapse_batch_size(num_experts: int, top_k: int, target_fraction: float) -> float:
    """Exact continuous batch size B at which E_active(B) / E reaches target_fraction tau in (0, 1)."""
    if not (0.0 < target_fraction < 1.0):
        raise ValueError("target_fraction must lie strictly between 0 and 1.")
    if num_experts <= 0 or top_k <= 0 or top_k >= num_experts:
        return 1.0
    return math.log(1.0 - target_fraction) / math.log(1.0 - (top_k / num_experts))


@dataclass(frozen=True)
class BatchDecodePoint:
    """Analytical roofline point for one decode step at batch size B."""

    batch_size: int
    expected_active_experts: float
    active_expert_fraction: float
    effective_params_read_b: float
    weight_bytes_read_gb: float
    kv_bytes_read_gb: float
    total_bytes_read_gb: float
    decode_flops_gflop: float
    arithmetic_intensity_flops_per_byte: float
    t_memory_ms: float
    t_compute_ms: float
    step_time_ms: float
    bottleneck: str  # "memory" or "compute"
    per_user_tok_s: float
    aggregate_tok_s: float


def solve_decode_roofline_point(
    model: ModelSpec,
    quant: QuantProfile,
    hw: HardwareSpec,
    batch_size: int,
    context_tokens: int = 4096,
    num_gpus: int = 1,
    zipf_alpha: float = 0.0,
) -> BatchDecodePoint:
    """Compute the single-step decode roofline point for batch_size active sequences.

    Models total memory traffic across `num_gpus` (assuming ideal sharding of weights
    and KV cache across the replica's GPUs, before adding EP/TP communication overhead
    which is handled explicitly in `wide_ep.py`).
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_gpus <= 0:
        raise ValueError("num_gpus must be positive.")
    if context_tokens < 0:
        raise ValueError("context_tokens must be non-negative.")

    if model.is_moe and model.num_routed_experts > 0:
        if zipf_alpha == 0.0:
            e_act = expected_active_experts_uniform(
                model.num_routed_experts, model.top_k, batch_size
            )
        else:
            probs = zipf_inclusion_probabilities(
                model.num_routed_experts, model.top_k, zipf_alpha
            )
            e_act = expected_active_experts_skewed(probs, batch_size)
        frac = e_act / model.num_routed_experts
        eff_params_b = model.dense_and_shared_params_b + e_act * model.per_expert_params_b
        weight_bytes = (
            model.dense_and_shared_bytes(quant) + e_act * model.per_expert_bytes(quant)
        )
    else:
        e_act = 0.0
        frac = 1.0
        eff_params_b = model.total_params_b
        weight_bytes = model.weight_bytes(quant)

    kv_bytes = batch_size * context_tokens * model.kv_bytes_per_token_bf16
    total_bytes = weight_bytes + kv_bytes

    # Linear + attention FLOPs (2 * B * P_active dominates decode; attention KV dot-products are tiny)
    decode_flops = 2.0 * batch_size * (model.active_params_b * 1e9)
    ai = decode_flops / total_bytes if total_bytes > 0 else 0.0

    # Aggregate memory bandwidth and compute across num_gpus
    agg_bw_bytes_s = hw.effective_hbm_bw_gb_s * GB_DECIMAL * num_gpus
    agg_flops_s = hw.effective_tflops(quant, is_prefill=False) * 1e12 * num_gpus

    t_mem_ms = (total_bytes / agg_bw_bytes_s) * 1000.0
    t_comp_ms = (decode_flops / agg_flops_s) * 1000.0
    step_ms = max(t_mem_ms, t_comp_ms)
    bottleneck = "compute" if t_comp_ms >= t_mem_ms else "memory"

    per_user_tps = 1000.0 / step_ms if step_ms > 0 else 0.0
    agg_tps = per_user_tps * batch_size

    return BatchDecodePoint(
        batch_size=batch_size,
        expected_active_experts=e_act,
        active_expert_fraction=frac,
        effective_params_read_b=eff_params_b,
        weight_bytes_read_gb=weight_bytes / GB_DECIMAL,
        kv_bytes_read_gb=kv_bytes / GB_DECIMAL,
        total_bytes_read_gb=total_bytes / GB_DECIMAL,
        decode_flops_gflop=decode_flops / 1e9,
        arithmetic_intensity_flops_per_byte=ai,
        t_memory_ms=t_mem_ms,
        t_compute_ms=t_comp_ms,
        step_time_ms=step_ms,
        bottleneck=bottleneck,
        per_user_tok_s=per_user_tps,
        aggregate_tok_s=agg_tps,
    )


def sweep_batch_activation(
    model: ModelSpec,
    quant: QuantProfile,
    hw: HardwareSpec,
    batch_sizes: Sequence[int],
    context_tokens: int = 4096,
    num_gpus: int = 1,
    zipf_alpha: float = 0.0,
) -> List[BatchDecodePoint]:
    """Evaluate decode roofline across a list of batch sizes."""
    return [
        solve_decode_roofline_point(
            model=model,
            quant=quant,
            hw=hw,
            batch_size=b,
            context_tokens=context_tokens,
            num_gpus=num_gpus,
            zipf_alpha=zipf_alpha,
        )
        for b in batch_sizes
    ]


def ridge_batch_size_approx(
    model: ModelSpec, quant: QuantProfile, hw: HardwareSpec
) -> float:
    """Approximate batch size at which decode transitions from weight-bandwidth-bound
    to compute-bound (ignoring KV cache, assuming all experts are active at high B).

    At high B, weight bytes -> W_total while FLOPs = 2 * B * P_active.
    Setting 2 * B * P_active / W_total = Compute_eff / BW_eff yields:
        B_ridge = (Compute_eff / BW_eff) * (W_total / (2 * P_active))
    Notice how B_ridge scales linearly with the sparsity ratio (P_total / P_active)!
    """
    hw_ridge = (hw.effective_tflops(quant, is_prefill=False) * 1e12) / (
        hw.effective_hbm_bw_gb_s * GB_DECIMAL
    )
    w_total = model.weight_bytes(quant)
    return hw_ridge * w_total / (2.0 * model.active_params_b * 1e9)
