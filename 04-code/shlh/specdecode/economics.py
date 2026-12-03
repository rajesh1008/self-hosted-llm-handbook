"""Analytical speculative decoding speedup calculators and roofline crossover simulator.

Implements:
- Expected accepted tokens per verification step E[tau] = (1 - alpha^(K+1)) / (1 - alpha)
- Tree-attention verification expected yield for EAGLE-2/3 style draft trees
- Wall-clock speedup S(K, alpha, c) = E[tau] / (K*c + 1) and optimal lookahead K*
- Hardware roofline batch-size crossover model showing why speculation accelerates
  memory-bandwidth-bound low-batch decode yet degrades saturated high-batch throughput
  once B*(K+1) crosses the hardware ridge point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """Exact expected tokens emitted per verification step (including bonus/correction).

    Under i.i.d. per-token acceptance probability alpha in [0, 1] and draft lookahead
    K >= 0:
        E[tau] = (1 - alpha^(K + 1)) / (1 - alpha)    for alpha < 1
        E[tau] = K + 1                                 for alpha = 1
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if k < 0:
        raise ValueError(f"lookahead k must be >= 0, got {k}")
    if k == 0:
        return 1.0
    if np.isclose(alpha, 1.0, atol=1e-12):
        return float(k + 1)
    return float((1.0 - alpha ** (k + 1)) / (1.0 - alpha))


def wall_clock_speedup(k: int, alpha: float, c: float) -> float:
    """Wall-clock decode speedup S(K, alpha, c) = E[tau] / (K*c + 1).

    Parameters
    ----------
    k:
        Number of drafted lookahead tokens per verification step.
    alpha:
        Mean per-token acceptance probability in [0, 1].
    c:
        Ratio T_draft / T_target >= 0 (time for one draft forward step relative to
        one target verification step). Assumes verification of K+1 tokens takes
        1.0 * T_target in the strictly memory-bandwidth-bound low-batch regime.
    """
    if c < 0.0:
        raise ValueError(f"cost ratio c must be >= 0, got {c}")
    e_tau = expected_accepted_tokens(alpha, k)
    return float(e_tau / (k * c + 1.0))


def optimal_lookahead(alpha: float, c: float, k_max: int = 32) -> tuple[int, float]:
    """Find integer lookahead K* in [0, k_max] maximising S(K, alpha, c).

    Returns (k_star, best_speedup). When no K >= 1 beats K=0 (S=1.0), returns (0, 1.0),
    indicating speculation should be disabled.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if c < 0.0:
        raise ValueError(f"cost ratio c must be >= 0, got {c}")
    if k_max < 0:
        raise ValueError(f"k_max must be >= 0, got {k_max}")

    best_k = 0
    best_s = 1.0
    for k in range(1, k_max + 1):
        s = wall_clock_speedup(k, alpha, c)
        if s > best_s + 1e-12:
            best_s = s
            best_k = k
    return best_k, best_s


def breakeven_acceptance_rate(k: int, c: float) -> float:
    """Minimum acceptance rate alpha_min in [0, 1] such that S(K, alpha, c) >= 1.0.

    Returns 1.01 if even alpha = 1.0 cannot reach S >= 1.0 (i.e. K*c + 1 > K + 1,
    meaning c > 1.0).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1 for breakeven calculation, got {k}")
    if c < 0.0:
        raise ValueError(f"c must be >= 0, got {c}")
    if c == 0.0:
        return 0.0
    target_tau = k * c + 1.0
    if target_tau > k + 1.0 + 1e-12:
        return 1.01
    if np.isclose(target_tau, k + 1.0, atol=1e-12):
        return 1.0

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expected_accepted_tokens(mid, k) < target_tau:
            lo = mid
        else:
            hi = mid
    return float(hi)


def tree_expected_accepted_tokens(
    depth: int,
    branch_top1_alpha: float,
    branch_factor: int = 2,
    secondary_branch_gain: float = 0.35,
) -> float:
    """Analytical approximation of expected tokens accepted on an EAGLE-2/3 draft tree.

    At each tree level, branching to `branch_factor` top candidates lifts the per-depth
    effective acceptance probability from alpha_1 towards:
        alpha_eff = 1 - (1 - alpha_1) * (1 - secondary_branch_gain)^(branch_factor - 1)
    capped at 0.995. The verified path length follows geometric progression across depth.
    """
    if depth < 1:
        raise ValueError(f"tree depth must be >= 1, got {depth}")
    if not (0.0 <= branch_top1_alpha <= 1.0):
        raise ValueError(f"branch_top1_alpha must be in [0, 1], got {branch_top1_alpha}")
    if branch_factor < 1:
        raise ValueError(f"branch_factor must be >= 1, got {branch_factor}")
    if not (0.0 <= secondary_branch_gain <= 1.0):
        raise ValueError(f"secondary_branch_gain must be in [0, 1], got {secondary_branch_gain}")

    miss_prob = (1.0 - branch_top1_alpha) * ((1.0 - secondary_branch_gain) ** (branch_factor - 1))
    alpha_eff = min(0.995, 1.0 - miss_prob)
    return expected_accepted_tokens(alpha_eff, depth)


@dataclass(frozen=True)
class DraftFamilySpec:
    """Characterisation of a contemporary speculative drafting family."""

    name: str
    cost_ratio_c: float
    typical_lookahead_k: int
    tree_nodes: int
    extra_vram_gb: float
    vocab_coupling: str
    notes: str


def draft_family_catalogue() -> dict[str, DraftFamilySpec]:
    """Reference drafting families for Unit 40 comparative analysis (synthetic planning specs)."""
    return {
        "small_draft_model": DraftFamilySpec(
            name="Independent small draft model (e.g., 1.5B-3B for 31B-70B target)",
            cost_ratio_c=0.12,
            typical_lookahead_k=4,
            tree_nodes=4,
            extra_vram_gb=3.2,
            vocab_coupling="Exact identical tokeniser and vocabulary required",
            notes="Separate KV cache and weights; high maintenance across model upgrades.",
        ),
        "eagle3_tree": DraftFamilySpec(
            name="EAGLE-3 feature-level draft head + tree verification",
            cost_ratio_c=0.045,
            typical_lookahead_k=5,
            tree_nodes=16,
            extra_vram_gb=0.9,
            vocab_coupling="Trained directly on target hidden states; shares LM head",
            notes="Single lightweight transformer layer operating on target penultimate features.",
        ),
        "native_mtp": DraftFamilySpec(
            name="Native Multi-Token Prediction (MTP) heads (DeepSeek-V3/R1 class)",
            cost_ratio_c=0.030,
            typical_lookahead_k=3,
            tree_nodes=3,
            extra_vram_gb=0.6,
            vocab_coupling="Co-trained inside base checkpoint; zero tokeniser drift",
            notes="Native checkpoint modules; modest depth K=1..3 with very low overhead.",
        ),
        "suffix_ngram": DraftFamilySpec(
            name="Zero-parameter n-gram / prompt-lookup / suffix automaton",
            cost_ratio_c=0.004,
            typical_lookahead_k=5,
            tree_nodes=5,
            extra_vram_gb=0.0,
            vocab_coupling="Tokeniser-agnostic (operates on target token IDs directly)",
            notes="Zero VRAM, CPU-side O(1) lookup; excels on code edits, JSON, RAG citations.",
        ),
    }


@dataclass(frozen=True)
class HardwareSpec:
    """First-principles roofline hardware parameters (decimal SI units: GB/s, TFLOP/s)."""

    name: str
    peak_tflops: float
    memory_bw_gb_s: float
    compute_efficiency: float
    bw_efficiency: float
    fixed_launch_overhead_ms: float

    @property
    def effective_tflops(self) -> float:
        return self.peak_tflops * self.compute_efficiency

    @property
    def effective_bw_gb_s(self) -> float:
        return self.memory_bw_gb_s * self.bw_efficiency

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Hardware operational intensity ridge point I* = effective FLOP/s / effective B/s."""
        return (self.effective_tflops * 1e12) / (self.effective_bw_gb_s * 1e9)


def hardware_catalogue() -> dict[str, HardwareSpec]:
    """Synthetic planning hardware envelopes consistent with Chapters 8-9.

    Note: All figures are first-principles planning envelopes (Tier T0 SIMULATED),
    not live benchmark telemetry.
    """
    return {
        "h100_sxm_fp8": HardwareSpec(
            name="1x H100 SXM 80 GB (FP8 tensor core planning envelope)",
            peak_tflops=1979.0,
            memory_bw_gb_s=3350.0,
            compute_efficiency=0.50,
            bw_efficiency=0.72,
            fixed_launch_overhead_ms=0.25,
        ),
        "h100_sxm_bf16": HardwareSpec(
            name="1x H100 SXM 80 GB (BF16 tensor core planning envelope)",
            peak_tflops=989.0,
            memory_bw_gb_s=3350.0,
            compute_efficiency=0.50,
            bw_efficiency=0.72,
            fixed_launch_overhead_ms=0.25,
        ),
        "deskside_128gb_fp4": HardwareSpec(
            name="Nilgiri Labs 128 GB unified-memory desk-side box (4-bit planning envelope)",
            peak_tflops=65.0,
            memory_bw_gb_s=546.0,
            compute_efficiency=0.45,
            bw_efficiency=0.75,
            fixed_launch_overhead_ms=0.40,
        ),
    }


@dataclass(frozen=True)
class ModelWorkloadSpec:
    """Target model footprint and workload context parameters for roofline simulation."""

    name: str
    active_params_b: float
    weight_bytes_per_param: float
    kv_bytes_per_token: float
    context_tokens: int
    draft_flops_fraction: float
    draft_bytes_fraction: float

    @property
    def weight_bytes(self) -> float:
        return self.active_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def flops_per_token(self) -> float:
        """Approximate GEMM FLOPs per token = 2 * active_params (linear projections)."""
        return 2.0 * self.active_params_b * 1e9


@dataclass(frozen=True)
class RooflinePoint:
    """Simulated baseline vs speculative performance at a single batch size B."""

    batch_size: int
    effective_verify_tokens: int
    verify_operational_intensity: float
    ridge_point: float
    verify_regime: str
    baseline_step_ms: float
    baseline_itl_ms: float
    baseline_throughput_tps: float
    spec_draft_ms: float
    spec_verify_ms: float
    spec_step_ms: float
    spec_itl_ms: float
    spec_throughput_tps: float
    expected_tokens_per_step: float
    latency_speedup: float
    throughput_speedup: float


@dataclass(frozen=True)
class CrossoverAnalysis:
    """Full batch-sweep roofline analysis including exact crossover batch size B*."""

    hardware_name: str
    model_name: str
    lookahead_k: int
    alpha: float
    ridge_point_flops_per_byte: float
    crossover_batch_size: int | None
    peak_latency_speedup: float
    peak_latency_speedup_batch: int
    points: tuple[RooflinePoint, ...]


def _step_time_ms(
    tokens_processed: int,
    batch_size: int,
    weight_bytes: float,
    kv_bytes_per_token: float,
    context_tokens: int,
    flops_per_token: float,
    hw: HardwareSpec,
) -> tuple[float, float, str]:
    """Compute roofline step latency (ms), operational intensity, and active regime.

    Models weight read (once per step), KV-cache read (batch_size * context_tokens),
    and GEMM compute (tokens_processed * flops_per_token), plus kernel launch overhead.
    Uses smooth roofline composition max(t_mem, t_compute) + launch_overhead.
    """
    kv_bytes = float(batch_size) * float(context_tokens) * float(kv_bytes_per_token)
    total_bytes = float(weight_bytes) + kv_bytes
    total_flops = float(tokens_processed) * float(flops_per_token)

    intensity = total_flops / total_bytes if total_bytes > 0 else 0.0
    t_mem_ms = (total_bytes / (hw.effective_bw_gb_s * 1e9)) * 1e3
    t_compute_ms = (total_flops / (hw.effective_tflops * 1e12)) * 1e3

    regime = "compute-bound" if t_compute_ms >= t_mem_ms else "memory-bound"
    step_ms = max(t_mem_ms, t_compute_ms) + hw.fixed_launch_overhead_ms
    return step_ms, intensity, regime


def simulate_batch_crossover(
    hw: HardwareSpec,
    model: ModelWorkloadSpec,
    lookahead_k: int,
    alpha: float,
    batch_sizes: Sequence[int],
    verify_tokens_per_req: int | None = None,
    expected_tokens_override: float | None = None,
) -> CrossoverAnalysis:
    """Simulate decode latency and aggregate throughput across batch sizes B.

    In standard autoregressive decode, each step processes B tokens (1 per request).
    In speculative verification, each target forward pass processes B * M tokens,
    where M = K + 1 for linear drafting (or tree_nodes + 1 for tree verification).
    As B grows, B * M pushes the verification step past the hardware ridge point I*,
    causing T_verify(B * M) to scale linearly with M while wasted rejected tokens
    consume real tensor-core FLOPs.
    """
    if lookahead_k < 1:
        raise ValueError(f"lookahead_k must be >= 1, got {lookahead_k}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")

    m_verify = (lookahead_k + 1) if verify_tokens_per_req is None else int(verify_tokens_per_req)
    if m_verify < 2:
        raise ValueError(f"verify_tokens_per_req must be >= 2, got {m_verify}")

    e_tau = (
        expected_accepted_tokens(alpha, lookahead_k)
        if expected_tokens_override is None
        else float(expected_tokens_override)
    )

    points: list[RooflinePoint] = []
    for b in batch_sizes:
        if b < 1:
            raise ValueError(f"batch_size must be >= 1, got {b}")

        # Baseline autoregressive decode: 1 token per request per step
        base_step_ms, _, _ = _step_time_ms(
            tokens_processed=b,
            batch_size=b,
            weight_bytes=model.weight_bytes,
            kv_bytes_per_token=model.kv_bytes_per_token,
            context_tokens=model.context_tokens,
            flops_per_token=model.flops_per_token,
            hw=hw,
        )
        base_itl_ms = base_step_ms
        base_tps = (b * 1000.0) / base_step_ms

        # Speculative drafting: K sequential draft steps of batch size B
        if model.draft_bytes_fraction == 0.0 and model.draft_flops_fraction == 0.0:
            # Zero-parameter CPU n-gram/suffix lookup overhead (~0.05 ms per draft step)
            single_draft_ms = 0.05 + 0.002 * b
        else:
            single_draft_ms, _, _ = _step_time_ms(
                tokens_processed=b,
                batch_size=b,
                weight_bytes=model.weight_bytes * model.draft_bytes_fraction,
                kv_bytes_per_token=model.kv_bytes_per_token * model.draft_bytes_fraction,
                context_tokens=model.context_tokens,
                flops_per_token=model.flops_per_token * model.draft_flops_fraction,
                hw=hw,
            )
        total_draft_ms = lookahead_k * single_draft_ms

        # Speculative target verification: B * m_verify tokens in one forward pass
        verify_tokens = b * m_verify
        verify_ms, verify_intensity, verify_regime = _step_time_ms(
            tokens_processed=verify_tokens,
            batch_size=b,
            weight_bytes=model.weight_bytes,
            kv_bytes_per_token=model.kv_bytes_per_token,
            context_tokens=model.context_tokens,
            flops_per_token=model.flops_per_token,
            hw=hw,
        )

        # Total cycle time and amortised per-token ITL / cluster throughput
        spec_step_ms = total_draft_ms + verify_ms
        spec_itl_ms = spec_step_ms / e_tau
        spec_tps = (b * e_tau * 1000.0) / spec_step_ms

        lat_speedup = base_itl_ms / spec_itl_ms
        tps_speedup = spec_tps / base_tps

        points.append(
            RooflinePoint(
                batch_size=b,
                effective_verify_tokens=verify_tokens,
                verify_operational_intensity=verify_intensity,
                ridge_point=hw.ridge_point_flops_per_byte,
                verify_regime=verify_regime,
                baseline_step_ms=base_step_ms,
                baseline_itl_ms=base_itl_ms,
                baseline_throughput_tps=base_tps,
                spec_draft_ms=total_draft_ms,
                spec_verify_ms=verify_ms,
                spec_step_ms=spec_step_ms,
                spec_itl_ms=spec_itl_ms,
                spec_throughput_tps=spec_tps,
                expected_tokens_per_step=e_tau,
                latency_speedup=lat_speedup,
                throughput_speedup=tps_speedup,
            )
        )

    crossover_b = find_crossover_batch_size(points)
    best_pt = max(points, key=lambda pt: pt.latency_speedup)
    return CrossoverAnalysis(
        hardware_name=hw.name,
        model_name=model.name,
        lookahead_k=lookahead_k,
        alpha=alpha,
        ridge_point_flops_per_byte=hw.ridge_point_flops_per_byte,
        crossover_batch_size=crossover_b,
        peak_latency_speedup=best_pt.latency_speedup,
        peak_latency_speedup_batch=best_pt.batch_size,
        points=tuple(points),
    )


def find_crossover_batch_size(points: Sequence[RooflinePoint]) -> int | None:
    """Return the first batch size B where speculative speedup drops below 1.0."""
    for pt in points:
        if pt.latency_speedup < 1.0:
            return pt.batch_size
    return None
