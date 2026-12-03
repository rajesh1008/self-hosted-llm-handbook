"""Long-context prefill FLOPs, KV-cache memory crossover, and sequence architecture physics.

Distinguishes decimal gigabytes (1 GB = 10^9 B) from binary gibibytes (1 GiB = 2^30 B),
bits from bytes, quadratic causal attention prefill O(L^2 d) from linear projections O(L),
and full-attention O(L) KV caches from hybrid sliding/global, StreamingLLM attention sinks,
block-sparse (NSA/MoBA), hybrid SSM-Transformer (Jamba), and pure SSM (Mamba-2) architectures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

BYTES_PER_GB: float = 1_000_000_000.0
BYTES_PER_GIB: float = float(1 << 30)


@dataclass(frozen=True)
class LongCtxHardware:
    """Accelerator datasheet/planning profile for long-context roofline analysis."""

    name: str
    vram_gb: float
    usable_vram_gb: float  # after CUDA context, framework allocator, activation workspace
    hbm_bw_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    bw_efficiency: float = 0.80
    compute_efficiency: float = 0.65


H100_SXM = LongCtxHardware(
    name="NVIDIA H100 SXM 80 GB",
    vram_gb=80.0,
    usable_vram_gb=72.0,  # consistent with Ch5/Ch8 case ledger (30.7 GB + 41.3 GB = 72.0 GB)
    hbm_bw_gb_s=3350.0,
    bf16_tflops=989.0,
    fp8_tflops=1979.0,
)

B200_SXM = LongCtxHardware(
    name="NVIDIA B200 SXM 192 GB",
    vram_gb=192.0,
    usable_vram_gb=178.0,
    hbm_bw_gb_s=8000.0,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
)


@dataclass(frozen=True)
class KVFormatSpec:
    """Exact storage specification for a KV-cache quantisation format."""

    name: str
    element_bits: float
    group_size: int | None  # None = per-head / per-token tensor scale
    scale_bits: float
    zero_point_bits: float
    residual_tokens_bf16: int = 0  # KIVI-style streaming BF16 residual window R
    scale_per_elements: int = 128  # denominator when group_size is None (e.g. head_dim=128)

    @property
    def effective_bits_per_element(self) -> float:
        denom = float(self.group_size if self.group_size is not None else self.scale_per_elements)
        return self.element_bits + (self.scale_bits + self.zero_point_bits) / denom

    @property
    def effective_bytes_per_element(self) -> float:
        return self.effective_bits_per_element / 8.0


KV_FORMATS: dict[str, KVFormatSpec] = {
    "BF16": KVFormatSpec(
        name="BF16",
        element_bits=16.0,
        group_size=None,
        scale_bits=0.0,
        zero_point_bits=0.0,
        residual_tokens_bf16=0,
    ),
    "FP8_E4M3": KVFormatSpec(
        name="FP8_E4M3",
        element_bits=8.0,
        group_size=None,
        scale_bits=32.0,  # one FP32 scale per head per token/block
        zero_point_bits=0.0,
        scale_per_elements=128,
    ),
    "INT8_ASYM": KVFormatSpec(
        name="INT8_ASYM",
        element_bits=8.0,
        group_size=128,
        scale_bits=16.0,
        zero_point_bits=16.0,
    ),
    "INT4_KIVI_G32": KVFormatSpec(
        name="INT4_KIVI_G32",
        element_bits=4.0,
        group_size=32,
        scale_bits=16.0,
        zero_point_bits=16.0,
        residual_tokens_bf16=128,
    ),
    "INT4_KIVI_G64": KVFormatSpec(
        name="INT4_KIVI_G64",
        element_bits=4.0,
        group_size=64,
        scale_bits=16.0,
        zero_point_bits=16.0,
        residual_tokens_bf16=128,
    ),
}


@dataclass(frozen=True)
class ModelContextSpec:
    """Architecture parameters for long-context compute and memory modelling."""

    name: str
    family: str  # "full_gqa", "hybrid_sliding", "streaming_sink", "sparse_nsa", "hybrid_ssm", "pure_ssm"
    total_params_b: float
    active_params_b: float
    weights_gb_fp8: float  # planning weight footprint at deployment precision
    n_full_layers: int
    n_sliding_layers: int
    sliding_window: int  # 0 if no sliding layers
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    n_ssm_layers: int = 0
    ssm_d_inner: int = 0
    ssm_d_state: int = 0
    ssm_conv_width: int = 4
    ssm_state_dtype_bytes: int = 4  # FP32 recurrent state for numerical stability
    sink_tokens: int = 0  # StreamingLLM attention sinks
    sparse_active_tokens: int | None = None  # NSA/MoBA selected KV tokens per query
    exact_recall_class: str = "exact"  # "exact", "hybrid_exact", "windowed", "sparse_approx", "compressed_state"

    @property
    def d_q(self) -> int:
        return self.n_q_heads * self.head_dim

    @property
    def kv_elements_per_token_per_layer(self) -> int:
        # Factor 2 for Keys + Values
        return 2 * self.n_kv_heads * self.head_dim


MODELS: dict[str, ModelContextSpec] = {
    "llama_70b_full": ModelContextSpec(
        name="Llama-3.3-70B-class (Dense Full GQA)",
        family="full_gqa",
        total_params_b=70.6,
        active_params_b=70.6,
        weights_gb_fp8=72.8,
        n_full_layers=80,
        n_sliding_layers=0,
        sliding_window=0,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        exact_recall_class="exact",
    ),
    # Matches Ch8 case ledger exactly:
    # 10 global layers * 2 * 4 * 256 * 2 B = 40,960 B/token
    # 50 sliding layers * 4,096 W * 4,096 B/tok/layer = 838,860,800 B = 0.83886 GB
    # At 44,500 tokens: 0.83886 + 1.82272 = 2.66158 GB (~2.662 GB)
    "gemma4_31b_hybrid": ModelContextSpec(
        name="Gemma 4 31B (Hybrid 5:1 Local/Global)",
        family="hybrid_sliding",
        total_params_b=30.7,
        active_params_b=30.7,
        weights_gb_fp8=30.7,
        n_full_layers=10,
        n_sliding_layers=50,
        sliding_window=4096,
        n_q_heads=16,
        n_kv_heads=4,
        head_dim=256,
        exact_recall_class="hybrid_exact",
    ),
    # Matches Ch8 case ledger for Aldermoor exactly:
    # 18 full layers * 2 * 8 * 64 * 2 B = 36,864 B/token
    # 18 sliding layers * 128 W * 2,048 B/tok/layer = 4,718,592 B
    # At 32,768 tokens: 1,207,959,552 + 4,718,592 = 1,212,678,144 B = 1.2127 GB (~1.213 GB)
    "gpt_oss_120b_hybrid": ModelContextSpec(
        name="gpt-oss-120b (MoE 1:1 Sliding/Full)",
        family="hybrid_sliding",
        total_params_b=116.8,
        active_params_b=5.1,
        weights_gb_fp8=69.6,  # MXFP4 weight footprint from Ch8 case ledger
        n_full_layers=18,
        n_sliding_layers=18,
        sliding_window=128,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=64,
        exact_recall_class="hybrid_exact",
    ),
    "streaming_70b_sink": ModelContextSpec(
        name="StreamingLLM-70B (4 Sinks + 4k Window)",
        family="streaming_sink",
        total_params_b=70.6,
        active_params_b=70.6,
        weights_gb_fp8=72.8,
        n_full_layers=0,
        n_sliding_layers=80,
        sliding_window=4096,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        sink_tokens=4,
        exact_recall_class="windowed",
    ),
    "sparse_nsa_70b": ModelContextSpec(
        name="Block-Sparse NSA/MoBA-70B (Top-k 2,048)",
        family="sparse_nsa",
        total_params_b=70.6,
        active_params_b=70.6,
        weights_gb_fp8=72.8,
        n_full_layers=80,
        n_sliding_layers=0,
        sliding_window=0,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        sparse_active_tokens=2048,
        exact_recall_class="sparse_approx",
    ),
    "jamba_hybrid_ssm": ModelContextSpec(
        name="Jamba-class 70B (1:7 Attention/Mamba-2 Hybrid)",
        family="hybrid_ssm",
        total_params_b=70.6,
        active_params_b=24.0,
        weights_gb_fp8=72.8,
        n_full_layers=9,
        n_sliding_layers=0,
        sliding_window=0,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        n_ssm_layers=63,
        ssm_d_inner=8192,
        ssm_d_state=128,
        ssm_conv_width=4,
        ssm_state_dtype_bytes=4,
        exact_recall_class="hybrid_exact",
    ),
    "mamba2_70b_pure": ModelContextSpec(
        name="Mamba-2-70B-class (Pure SSM, O(1) State)",
        family="pure_ssm",
        total_params_b=70.6,
        active_params_b=70.6,
        weights_gb_fp8=72.8,
        n_full_layers=0,
        n_sliding_layers=0,
        sliding_window=0,
        n_q_heads=0,
        n_kv_heads=0,
        head_dim=0,
        n_ssm_layers=80,
        ssm_d_inner=8192,
        ssm_d_state=128,
        ssm_conv_width=4,
        ssm_state_dtype_bytes=4,
        exact_recall_class="compressed_state",
    ),
}


@dataclass(frozen=True)
class PrefillBreakdown:
    """Prefill FLOP decomposition between linear projections O(L) and attention O(L^2)."""

    model_name: str
    seq_len: int
    linear_flops: float
    full_attn_flops: float
    sliding_attn_flops: float
    total_attn_flops: float
    total_flops: float
    attention_share: float
    crossover_tokens: float | None  # L* where attention FLOPs == linear FLOPs
    est_prefill_time_s_fp8: float
    est_prefill_time_s_bf16: float


@dataclass(frozen=True)
class DecodeCrossoverResult:
    """Sequence length where KV-cache read traffic overtakes model weight read traffic."""

    model_name: str
    kv_format: str
    batch_size: int
    weights_gb: float
    crossover_tokens: float | None
    kv_bytes_at_32k_gb: float
    kv_bytes_at_128k_gb: float
    decode_tok_s_at_4k: float
    decode_tok_s_at_32k: float
    decode_tok_s_at_128k: float


@dataclass(frozen=True)
class ConcurrencyResult:
    """Maximum concurrent sequences fitting inside a fixed KV-cache memory budget."""

    model_name: str
    kv_format: str
    seq_len: int
    kv_budget_gb: float
    per_seq_kv_gb: float
    per_seq_kv_gib: float
    max_concurrent_seqs: int
    utilisation_pct: float


@dataclass(frozen=True)
class ArchitectureComparisonRow:
    """Memory, compute, and recall comparison row across sequence architectures."""

    model_key: str
    model_name: str
    family: str
    seq_len: int
    kv_and_state_gb_bf16: float
    kv_and_state_gib_bf16: float
    prefill_tflops: float
    attention_share: float
    exact_recall_class: str


def ssm_state_bytes(model: ModelContextSpec, batch_size: int = 1) -> float:
    """Constant recurrent + convolutional state bytes for SSM layers (independent of L)."""
    if model.n_ssm_layers <= 0 or batch_size <= 0:
        return 0.0
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    # Recurrent state: d_inner * d_state; short conv state: d_inner * (conv_width - 1)
    per_layer_elems = model.ssm_d_inner * (model.ssm_d_state + max(0, model.ssm_conv_width - 1))
    return float(batch_size * model.n_ssm_layers * per_layer_elems * model.ssm_state_dtype_bytes)


def _layer_kv_bytes(
    tokens_retained: int,
    kv_elems_per_tok: int,
    fmt: KVFormatSpec,
) -> float:
    """Exact bytes for one attention layer holding `tokens_retained` tokens under `fmt`."""
    if tokens_retained <= 0 or kv_elems_per_tok <= 0:
        return 0.0
    if fmt.residual_tokens_bf16 > 0:
        res_toks = min(tokens_retained, fmt.residual_tokens_bf16)
        quant_toks = tokens_retained - res_toks
        return (
            res_toks * kv_elems_per_tok * 2.0
            + quant_toks * kv_elems_per_tok * fmt.effective_bytes_per_element
        )
    return float(tokens_retained * kv_elems_per_tok * fmt.effective_bytes_per_element)


def kv_memory_bytes(
    model: ModelContextSpec,
    seq_len: int,
    kv_format: str = "BF16",
    batch_size: int = 1,
) -> float:
    """Exact total KV-cache + SSM recurrent state memory in bytes.

    Notes:
    - Full-attention layers store all `seq_len` tokens (including block-sparse NSA/MoBA
      unless an explicit eviction scheme is layered on top).
    - Sliding-window layers cap stored tokens at `min(seq_len, sliding_window + sink_tokens)`.
    - SSM layers store a constant-size recurrent state independent of `seq_len`.
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if kv_format not in KV_FORMATS:
        raise KeyError(f"Unknown KV format: {kv_format!r}")
    if batch_size == 0:
        return 0.0

    fmt = KV_FORMATS[kv_format]
    elems_per_tok = model.kv_elements_per_token_per_layer

    full_bytes = model.n_full_layers * _layer_kv_bytes(seq_len, elems_per_tok, fmt)
    sliding_retained = min(seq_len, model.sliding_window + model.sink_tokens)
    sliding_bytes = model.n_sliding_layers * _layer_kv_bytes(sliding_retained, elems_per_tok, fmt)
    state_bytes = ssm_state_bytes(model, batch_size=1)

    return float(batch_size) * (full_bytes + sliding_bytes + state_bytes)


def prefill_flops_breakdown(
    model: ModelContextSpec,
    seq_len: int,
    hw: LongCtxHardware = H100_SXM,
) -> PrefillBreakdown:
    """Compute exact prefill FLOPs separating O(L) linear projections from O(L^2) causal attention.

    Derivation:
    - Linear projections (Q/K/V/O + MLP + SSM linear scans): ~2 * N_active * L FLOPs.
    - Causal attention per full layer:
        QK^T over lower triangle = 2 * (L^2 / 2) * d_q = L^2 * d_q FLOPs.
        P * V over lower triangle = 2 * (L^2 / 2) * d_q = L^2 * d_q FLOPs.
        Total per full layer = 2 * L^2 * d_q FLOPs.
    - For sparse attention with `sparse_active_tokens = k`, each query attends to
      `min(L, k)` keys, so per-layer FLOPs become `4 * L * min(L, k) * d_q` (or causal
      capped at `2 * L^2 * d_q` when `L <= k`).
    - For sliding window `W` (+ `s` sinks), each query attends to at most `W_eff = W + s`
      preceding tokens: exact causal trapezoid count is
      `L * W_eff - W_eff^2 / 2` for `L >= W_eff`, else `L^2 / 2`, multiplied by `4 * d_q`.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    L = float(seq_len)
    linear_flops = 2.0 * (model.active_params_b * 1e9) * L
    d_q = float(model.d_q)

    # Full (or block-sparse) attention layers
    if model.n_full_layers > 0 and d_q > 0:
        if model.sparse_active_tokens is not None and seq_len > model.sparse_active_tokens:
            k = float(model.sparse_active_tokens)
            # First k tokens use causal triangle (k^2 / 2), remaining (L - k) tokens attend to k keys
            attn_pairs = 0.5 * k * k + (L - k) * k
            full_attn_flops = float(model.n_full_layers) * 4.0 * attn_pairs * d_q
        else:
            full_attn_flops = float(model.n_full_layers) * 2.0 * (L * L) * d_q
    else:
        full_attn_flops = 0.0

    # Sliding-window layers
    if model.n_sliding_layers > 0 and d_q > 0:
        w_eff = float(model.sliding_window + model.sink_tokens)
        if L <= w_eff:
            pairs = 0.5 * L * L
        else:
            pairs = L * w_eff - 0.5 * w_eff * w_eff
        sliding_attn_flops = float(model.n_sliding_layers) * 4.0 * pairs * d_q
    else:
        sliding_attn_flops = 0.0

    total_attn_flops = full_attn_flops + sliding_attn_flops
    total_flops = linear_flops + total_attn_flops
    attn_share = total_attn_flops / total_flops if total_flops > 0 else 0.0

    # Exact crossover L* where full + sliding attention FLOPs == linear FLOPs
    # For dense full attention: 2 * n_full * L^2 * d_q = 2 * N_active * L => L* = N_active / (n_full * d_q)
    crossover: float | None = None
    if model.n_full_layers > 0 and d_q > 0 and model.sparse_active_tokens is None:
        # Include asymptotic sliding-window linear contribution: 4 * n_slide * W_eff * d_q * L
        # 2 * n_full * d_q * L^2 + (4 * n_slide * W_eff * d_q - 2 * N_active) * L - 2 * n_slide * W_eff^2 * d_q = 0
        # Simplified asymptotic crossover for L >> W_eff:
        w_eff = float(model.sliding_window + model.sink_tokens)
        a_coeff = 2.0 * model.n_full_layers * d_q
        b_coeff = 4.0 * model.n_sliding_layers * w_eff * d_q - 2.0 * (model.active_params_b * 1e9)
        c_coeff = -2.0 * model.n_sliding_layers * (w_eff * w_eff) * d_q
        disc = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff
        if disc >= 0:
            root = (-b_coeff + math.sqrt(disc)) / (2.0 * a_coeff)
            if root > 0:
                crossover = root

    eff_fp8_flops_s = hw.fp8_tflops * 1e12 * hw.compute_efficiency
    eff_bf16_flops_s = hw.bf16_tflops * 1e12 * hw.compute_efficiency

    return PrefillBreakdown(
        model_name=model.name,
        seq_len=seq_len,
        linear_flops=linear_flops,
        full_attn_flops=full_attn_flops,
        sliding_attn_flops=sliding_attn_flops,
        total_attn_flops=total_attn_flops,
        total_flops=total_flops,
        attention_share=attn_share,
        crossover_tokens=crossover,
        est_prefill_time_s_fp8=total_flops / eff_fp8_flops_s,
        est_prefill_time_s_bf16=total_flops / eff_bf16_flops_s,
    )


def _decode_tok_s(
    model: ModelContextSpec,
    hw: LongCtxHardware,
    kv_format: str,
    batch_size: int,
    seq_len: int,
) -> float:
    """Memory-bandwidth-bounded decode throughput ceiling (tokens/sec total across batch)."""
    weights_bytes = model.weights_gb_fp8 * BYTES_PER_GB
    kv_bytes = kv_memory_bytes(model, seq_len=seq_len, kv_format=kv_format, batch_size=batch_size)
    total_bytes_per_step = weights_bytes + kv_bytes
    eff_bw_bytes_s = hw.hbm_bw_gb_s * BYTES_PER_GB * hw.bw_efficiency
    step_time_bw_s = total_bytes_per_step / eff_bw_bytes_s
    # Compute floor for decode step (2 * N_active * B)
    step_flops = 2.0 * (model.active_params_b * 1e9) * batch_size
    step_time_compute_s = step_flops / (hw.fp8_tflops * 1e12 * hw.compute_efficiency)
    step_time_s = max(step_time_bw_s, step_time_compute_s)
    return float(batch_size) / step_time_s


def decode_kv_weight_crossover(
    model: ModelContextSpec,
    hw: LongCtxHardware = H100_SXM,
    kv_format: str = "BF16",
    batch_size: int = 1,
) -> DecodeCrossoverResult:
    """Find sequence length L_mem* where batch KV-cache read traffic equals weight read traffic."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if kv_format not in KV_FORMATS:
        raise KeyError(f"Unknown KV format: {kv_format!r}")

    fmt = KV_FORMATS[kv_format]
    weights_bytes = model.weights_gb_fp8 * BYTES_PER_GB
    elems_per_tok = model.kv_elements_per_token_per_layer
    full_bytes_per_tok_batch = (
        float(batch_size) * model.n_full_layers * elems_per_tok * fmt.effective_bytes_per_element
    )
    fixed_sliding_and_state_batch = float(batch_size) * (
        model.n_sliding_layers
        * _layer_kv_bytes(model.sliding_window + model.sink_tokens, elems_per_tok, fmt)
        + ssm_state_bytes(model, batch_size=1)
    )

    crossover: float | None = None
    if full_bytes_per_tok_batch > 0:
        remaining = weights_bytes - fixed_sliding_and_state_batch
        if remaining <= 0:
            crossover = float(model.sliding_window + model.sink_tokens)
        else:
            # Adjust for KIVI residual buffer if present
            res_extra = 0.0
            if fmt.residual_tokens_bf16 > 0:
                res_extra = (
                    float(batch_size)
                    * model.n_full_layers
                    * fmt.residual_tokens_bf16
                    * elems_per_tok
                    * (2.0 - fmt.effective_bytes_per_element)
                )
            crossover = max(1.0, (remaining - res_extra) / full_bytes_per_tok_batch)

    kv_32k = kv_memory_bytes(model, 32_768, kv_format, batch_size) / BYTES_PER_GB
    kv_128k = kv_memory_bytes(model, 131_072, kv_format, batch_size) / BYTES_PER_GB

    return DecodeCrossoverResult(
        model_name=model.name,
        kv_format=kv_format,
        batch_size=batch_size,
        weights_gb=model.weights_gb_fp8,
        crossover_tokens=crossover,
        kv_bytes_at_32k_gb=kv_32k,
        kv_bytes_at_128k_gb=kv_128k,
        decode_tok_s_at_4k=_decode_tok_s(model, hw, kv_format, batch_size, 4_096),
        decode_tok_s_at_32k=_decode_tok_s(model, hw, kv_format, batch_size, 32_768),
        decode_tok_s_at_128k=_decode_tok_s(model, hw, kv_format, batch_size, 131_072),
    )


def max_concurrency_in_budget(
    model: ModelContextSpec,
    kv_budget_gb: float,
    seq_len: int,
    kv_format: str = "BF16",
) -> ConcurrencyResult:
    """Compute maximum concurrent sequences fitting strictly within `kv_budget_gb` (decimal GB)."""
    if kv_budget_gb <= 0:
        raise ValueError("kv_budget_gb must be positive")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    per_seq_bytes = kv_memory_bytes(model, seq_len=seq_len, kv_format=kv_format, batch_size=1)
    per_seq_gb = per_seq_bytes / BYTES_PER_GB
    per_seq_gib = per_seq_bytes / BYTES_PER_GIB
    max_seqs = int(kv_budget_gb // per_seq_gb) if per_seq_gb > 0 else 0
    util_pct = (max_seqs * per_seq_gb / kv_budget_gb) * 100.0 if kv_budget_gb > 0 else 0.0

    return ConcurrencyResult(
        model_name=model.name,
        kv_format=kv_format,
        seq_len=seq_len,
        kv_budget_gb=kv_budget_gb,
        per_seq_kv_gb=per_seq_gb,
        per_seq_kv_gib=per_seq_gib,
        max_concurrent_seqs=max_seqs,
        utilisation_pct=util_pct,
    )


def compare_sequence_architectures(
    seq_lengths: tuple[int, ...] = (32_768, 131_072, 1_048_576),
    model_keys: tuple[str, ...] = (
        "llama_70b_full",
        "gemma4_31b_hybrid",
        "streaming_70b_sink",
        "sparse_nsa_70b",
        "jamba_hybrid_ssm",
        "mamba2_70b_pure",
    ),
) -> list[ArchitectureComparisonRow]:
    """Compare memory and prefill FLOPs across attention, sparse, and SSM architectures."""
    rows: list[ArchitectureComparisonRow] = []
    for key in model_keys:
        m = MODELS[key]
        for L in seq_lengths:
            mem_b = kv_memory_bytes(m, seq_len=L, kv_format="BF16", batch_size=1)
            pf = prefill_flops_breakdown(m, seq_len=L)
            rows.append(
                ArchitectureComparisonRow(
                    model_key=key,
                    model_name=m.name,
                    family=m.family,
                    seq_len=L,
                    kv_and_state_gb_bf16=mem_b / BYTES_PER_GB,
                    kv_and_state_gib_bf16=mem_b / BYTES_PER_GIB,
                    prefill_tflops=pf.total_flops / 1e12,
                    attention_share=pf.attention_share,
                    exact_recall_class=m.exact_recall_class,
                )
            )
    return rows


def to_dict(obj: Any) -> dict[str, Any]:
    """Serialise frozen dataclasses cleanly to plain JSON-ready dicts."""
    return {k: v for k, v in obj.__dict__.items()}
