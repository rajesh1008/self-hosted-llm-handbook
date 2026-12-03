"""Exact training memory calculator for Full Fine-Tuning, LoRA, QLoRA, and DoRA.

Distinguishes decimal gigabytes (GB = 10^9 bytes) from binary gibibytes
(GiB = 2^30 = 1,073,741,824 bytes) and models static weight/gradient/optimiser
state separately from dynamic activation and logit buffers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal

BYTES_PER_GB: int = 1_000_000_000
BYTES_PER_GIB: int = 1_073_741_824  # 2**30

AdaptationMethod = Literal["full_ft", "lora", "qlora", "dora", "qdora"]
CheckpointMode = Literal["none", "sqrt", "full"]
OptimiserMode = Literal["adamw_fp32", "adamw_8bit", "adamw_paged_8bit"]

ALL_LINEAR_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ATTN_QV_MODULES: tuple[str, ...] = ("q_proj", "v_proj")
ATTN_ALL_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_ONLY_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class TransformerConfig:
    """Dense decoder-only Transformer architectural dimensions (GQA + SwiGLU)."""

    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    vocab_size: int
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.num_attention_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("head counts must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_kv_heads")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def linear_shapes_per_layer(self) -> dict[str, tuple[int, int]]:
        """Return (in_features, out_features) for each linear projection per layer."""
        d = self.hidden_size
        dkv = self.kv_dim
        dff = self.intermediate_size
        return {
            "q_proj": (d, d),
            "k_proj": (d, dkv),
            "v_proj": (d, dkv),
            "o_proj": (d, d),
            "gate_proj": (d, dff),
            "up_proj": (d, dff),
            "down_proj": (dff, d),
        }

    @property
    def embedding_params(self) -> int:
        """Input embeddings plus LM head (unless tied)."""
        if self.tie_word_embeddings:
            return self.vocab_size * self.hidden_size
        return 2 * self.vocab_size * self.hidden_size

    @property
    def norm_params(self) -> int:
        """Two RMSNorms per layer plus final RMSNorm."""
        return (2 * self.num_layers + 1) * self.hidden_size

    @property
    def linear_params_per_layer(self) -> int:
        return sum(in_f * out_f for in_f, out_f in self.linear_shapes_per_layer().values())

    @property
    def total_linear_params(self) -> int:
        return self.num_layers * self.linear_params_per_layer

    @property
    def total_params(self) -> int:
        return self.embedding_params + self.norm_params + self.total_linear_params


MODEL_PRESETS: dict[str, TransformerConfig] = {
    "llama3_8b": TransformerConfig(
        name="8B-class dense (Llama-3-8B geometry)",
        num_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_kv_heads=8,
        vocab_size=128256,
        tie_word_embeddings=False,
    ),
    "gemma4_31b_class": TransformerConfig(
        name="31B-class dense (Saffron/Aldermoor 31B geometry)",
        num_layers=64,
        hidden_size=5120,
        intermediate_size=26112,
        num_attention_heads=40,
        num_kv_heads=8,
        vocab_size=262144,
        tie_word_embeddings=True,
    ),
    "llama3_70b": TransformerConfig(
        name="70B-class dense (Llama-3-70B geometry)",
        num_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        num_attention_heads=64,
        num_kv_heads=8,
        vocab_size=128256,
        tie_word_embeddings=False,
    ),
}


def count_lora_params(
    cfg: TransformerConfig,
    rank: int,
    target_modules: Iterable[str] = ALL_LINEAR_MODULES,
    include_dora_magnitude: bool = False,
) -> dict[str, int]:
    """Count exact trainable parameters for LoRA or DoRA adapters.

    For each targeted linear layer with weight shape (d_out, d_in):
      - Matrix A has shape (r, d_in) -> r * d_in parameters
      - Matrix B has shape (d_out, r) -> d_out * r parameters
      - DoRA magnitude vector m has shape (d_out,) -> d_out parameters
    """
    if rank <= 0:
        raise ValueError("LoRA rank must be a positive integer")
    shapes = cfg.linear_shapes_per_layer()
    modules = tuple(target_modules)
    if not modules:
        raise ValueError("target_modules must be non-empty")
    unknown = set(modules) - set(shapes.keys())
    if unknown:
        raise ValueError(f"Unknown target modules: {sorted(unknown)}")

    lora_per_layer = 0
    dora_mag_per_layer = 0
    for mod in modules:
        d_in, d_out = shapes[mod]
        lora_per_layer += rank * (d_in + d_out)
        if include_dora_magnitude:
            dora_mag_per_layer += d_out

    lora_total = cfg.num_layers * lora_per_layer
    dora_mag_total = cfg.num_layers * dora_mag_per_layer
    return {
        "lora_ab_params": lora_total,
        "dora_magnitude_params": dora_mag_total,
        "trainable_params": lora_total + dora_mag_total,
        "trainable_fraction_pct": 0,  # placeholder integer-free ratio computed by callers
    }


def activation_memory_bytes(
    cfg: TransformerConfig,
    micro_batch_size: int,
    seq_len: int,
    checkpoint_mode: CheckpointMode = "none",
    use_flash_attention: bool = True,
    chunked_cross_entropy: bool = False,
    lora_rank: int = 0,
    num_lora_modules_per_layer: int = 0,
    dtype_bytes: int = 2,
) -> dict[str, int]:
    """Exact tensor-by-tensor activation memory estimate in bytes.

    Tracks per-layer saved activations for a GQA + SwiGLU decoder block:
      - Pre-attention RMSNorm input:           B * S * d
      - Q projection output:                   B * S * d
      - K, V projection outputs:               2 * B * S * d_kv
      - FlashAttention output (o_proj input):  B * S * d
      - FlashAttention logsumexp (FP32):       B * n_h * S * 4 B
        (or naive attention scores + probs:    2 * B * n_h * S^2 * dtype_bytes)
      - Pre-MLP RMSNorm input:                 B * S * d
      - SwiGLU gate pre-act, up, SiLU*up:      3 * B * S * d_ff
      - Optional LoRA intermediate (A x):      num_mods * B * S * r

    Gradient checkpointing modes:
      - "none": O(L) — all L layers retain full activations simultaneously.
      - "sqrt": O(sqrt(L)) — store block inputs every k = ceil(sqrt(L)) layers,
        keeping ceil(L/k) checkpoints + k active layers' full activations.
      - "full": O(L) small checkpoints (1 residual stream tensor per layer) +
        1 layer's full activations during recomputation.
    """
    if micro_batch_size <= 0 or seq_len <= 0:
        raise ValueError("micro_batch_size and seq_len must be positive")
    B = micro_batch_size
    S = seq_len
    d = cfg.hidden_size
    dkv = cfg.kv_dim
    dff = cfg.intermediate_size
    nh = cfg.num_attention_heads
    L = cfg.num_layers

    norm_and_proj_elems = (4 * d) + (2 * dkv) + (3 * dff)
    lora_elems = num_lora_modules_per_layer * lora_rank if lora_rank > 0 else 0
    layer_linear_bytes = B * S * (norm_and_proj_elems + lora_elems) * dtype_bytes

    if use_flash_attention:
        # FlashAttention stores only FP32 logsumexp statistics (B, n_h, S)
        attn_state_bytes = B * nh * S * 4
    else:
        # Naive attention stores pre-softmax scores and post-softmax probs (2 * B * n_h * S^2)
        attn_state_bytes = 2 * B * nh * S * S * dtype_bytes

    single_layer_bytes = layer_linear_bytes + attn_state_bytes
    residual_checkpoint_bytes = B * S * d * dtype_bytes

    if checkpoint_mode == "none":
        layers_bytes = L * single_layer_bytes
        checkpoint_Overhead_bytes = 0
        active_layers_stored = L
    elif checkpoint_mode == "sqrt":
        segment_len = math.ceil(math.sqrt(L))
        num_checkpoints = math.ceil(L / segment_len)
        checkpoint_Overhead_bytes = num_checkpoints * residual_checkpoint_bytes
        layers_bytes = segment_len * single_layer_bytes
        active_layers_stored = segment_len
    elif checkpoint_mode == "full":
        checkpoint_Overhead_bytes = L * residual_checkpoint_bytes
        layers_bytes = single_layer_bytes
        active_layers_stored = 1
    else:
        raise ValueError(f"Unsupported checkpoint_mode: {checkpoint_mode}")

    # Output logits for FP32 cross-entropy loss: (B, S, V) * 4 bytes
    # Chunked/fused cross-entropy (e.g., Liger Kernel) processes in 1024-token tiles
    if chunked_cross_entropy:
        logit_tokens = min(B * S, 1024)
        logits_bytes = logit_tokens * cfg.vocab_size * 4
    else:
        logits_bytes = B * S * cfg.vocab_size * 4

    total_bytes = layers_bytes + checkpoint_Overhead_bytes + logits_bytes
    return {
        "single_layer_bytes": single_layer_bytes,
        "layers_activation_bytes": layers_bytes,
        "checkpoint_boundary_bytes": checkpoint_Overhead_bytes,
        "logits_bytes": logits_bytes,
        "total_activation_bytes": total_bytes,
        "active_layers_stored": active_layers_stored,
    }


@dataclass(frozen=True)
class MemoryBreakdown:
    """Complete training memory breakdown in bytes, decimal GB, and binary GiB."""

    model_name: str
    method: AdaptationMethod
    optimiser: OptimiserMode
    checkpoint_mode: CheckpointMode
    total_params: int
    trainable_params: int
    trainable_pct: float
    base_weight_bytes: int
    trainable_weight_bytes: int
    gradient_bytes: int
    optimiser_state_bytes: int
    activation_bytes: int
    logits_bytes: int
    runtime_overhead_bytes: int
    paged_offload_bytes: int

    @property
    def static_vram_bytes(self) -> int:
        return (
            self.base_weight_bytes
            + self.trainable_weight_bytes
            + self.gradient_bytes
            + self.optimiser_state_bytes
            - self.paged_offload_bytes
        )

    @property
    def total_vram_bytes(self) -> int:
        return self.static_vram_bytes + self.activation_bytes + self.runtime_overhead_bytes

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / BYTES_PER_GB

    @property
    def total_vram_gib(self) -> float:
        return self.total_vram_bytes / BYTES_PER_GIB

    @property
    def base_weight_gib(self) -> float:
        return self.base_weight_bytes / BYTES_PER_GIB

    @property
    def trainable_and_optim_gib(self) -> float:
        return (
            self.trainable_weight_bytes
            + self.gradient_bytes
            + self.optimiser_state_bytes
            - self.paged_offload_bytes
        ) / BYTES_PER_GIB

    @property
    def activation_gib(self) -> float:
        return self.activation_bytes / BYTES_PER_GIB

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "method": self.method,
            "optimiser": self.optimiser,
            "checkpoint_mode": self.checkpoint_mode,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "trainable_pct": round(self.trainable_pct, 4),
            "base_weight_gb": round(self.base_weight_bytes / BYTES_PER_GB, 3),
            "base_weight_gib": round(self.base_weight_gib, 3),
            "trainable_weight_gib": round(self.trainable_weight_bytes / BYTES_PER_GIB, 4),
            "gradient_gib": round(self.gradient_bytes / BYTES_PER_GIB, 4),
            "optimiser_state_gib": round(self.optimiser_state_bytes / BYTES_PER_GIB, 4),
            "activation_gb": round(self.activation_bytes / BYTES_PER_GB, 3),
            "activation_gib": round(self.activation_gib, 3),
            "logits_gib": round(self.logits_bytes / BYTES_PER_GIB, 3),
            "runtime_overhead_gib": round(self.runtime_overhead_bytes / BYTES_PER_GIB, 3),
            "total_vram_gb": round(self.total_vram_gb, 3),
            "total_vram_gib": round(self.total_vram_gib, 3),
        }


def estimate_training_memory(
    cfg: TransformerConfig,
    method: AdaptationMethod,
    micro_batch_size: int = 1,
    seq_len: int = 4096,
    rank: int = 16,
    target_modules: Iterable[str] = ALL_LINEAR_MODULES,
    checkpoint_mode: CheckpointMode = "full",
    optimiser: OptimiserMode = "adamw_fp32",
    use_flash_attention: bool = True,
    chunked_cross_entropy: bool = False,
    nf4_blocksize: int = 64,
    nf4_double_quant: bool = True,
    nf4_double_blocksize: int = 256,
    runtime_overhead_gib: float = 1.5,
) -> MemoryBreakdown:
    """Compute exact training VRAM budget for Full FT, LoRA, QLoRA, DoRA, or QDoRA.

    Mixed-precision AdamW accounting (16 bytes per trainable parameter):
      - Full FT (BF16 active + FP32 AdamW):
          * Active BF16 weights:        2 bytes / param (recorded as base_weight_bytes)
          * BF16 gradients:             2 bytes / param
          * FP32 master weights:        4 bytes / param
          * FP32 AdamW m_t and v_t:     8 bytes / param (4 + 4)
          Total static state = 16 bytes / trainable param.
      - LoRA / QLoRA / DoRA / QDoRA (frozen base + trainable adapters):
          * Frozen base weights stored in BF16 (2 B/param) or NF4 (~4.127 bits/param
            for linear layers + 2 B/param for embeddings/norms).
          * Trainable adapters in BF16+FP32 master (2 + 2 + 4 + 8 = 16 B/param) or
            equivalently pure FP32 adapters (4 + 4 + 8 = 16 B/param).
          * With 8-bit AdamW, m_t and v_t drop from 8 B/param to 2 B/param
            (plus 2/256 B quantisation scales ≈ 2.008 B/param), reducing
            optimiser+master from 12 B to 6.008 B (total 10.008 B/trainable param).
          * With paged 8-bit AdamW, optimiser moments can page to host RAM on peaks.
    """
    modules = tuple(target_modules)
    is_quantised = method in ("qlora", "qdora")
    is_dora = method in ("dora", "qdora")

    if method == "full_ft":
        trainable_params = cfg.total_params
        # Base weights ARE the trainable weights (BF16 = 2 B/param)
        base_weight_bytes = 2 * cfg.total_params
        trainable_weight_bytes = 0
        lora_rank_for_act = 0
        num_mods_for_act = 0
    else:
        counts = count_lora_params(
            cfg,
            rank=rank,
            target_modules=modules,
            include_dora_magnitude=is_dora,
        )
        trainable_params = counts["trainable_params"]
        if is_quantised:
            # Linear weights quantised to NF4; embeddings and RMSNorms remain BF16
            if nf4_double_quant:
                bits_per_linear = 4.0 + (8.0 / nf4_blocksize) + (32.0 / (nf4_blocksize * nf4_double_blocksize))
            else:
                bits_per_linear = 4.0 + (32.0 / nf4_blocksize)
            quant_linear_bytes = int(math.ceil(cfg.total_linear_params * bits_per_linear / 8.0))
            unquant_bytes = 2 * (cfg.embedding_params + cfg.norm_params)
            base_weight_bytes = quant_linear_bytes + unquant_bytes
        else:
            base_weight_bytes = 2 * cfg.total_params
        # Adapter weights held in BF16 (2 B/param), with FP32 master copy in optimiser_state_bytes
        trainable_weight_bytes = 2 * trainable_params
        lora_rank_for_act = rank
        num_mods_for_act = len(modules)

    gradient_bytes = 2 * trainable_params

    if optimiser == "adamw_fp32":
        # FP32 master copy (4 B) + first moment m_t (4 B) + second moment v_t (4 B) = 12 B
        optimiser_state_bytes = 12 * trainable_params
        paged_offload_bytes = 0
    elif optimiser == "adamw_8bit":
        # FP32 master copy (4 B) + 8-bit m_t & v_t (2 B) + block-256 FP32 scales (8/256 B)
        optimiser_state_bytes = int(math.ceil(trainable_params * (4.0 + 2.0 + 8.0 / 256.0)))
        paged_offload_bytes = 0
    elif optimiser == "adamw_paged_8bit":
        # Same total state, but 8-bit moments can page to host memory during activation peaks
        optimiser_state_bytes = int(math.ceil(trainable_params * (4.0 + 2.0 + 8.0 / 256.0)))
        paged_offload_bytes = int(math.ceil(trainable_params * (2.0 + 8.0 / 256.0)))
    else:
        raise ValueError(f"Unsupported optimiser: {optimiser}")

    act = activation_memory_bytes(
        cfg=cfg,
        micro_batch_size=micro_batch_size,
        seq_len=seq_len,
        checkpoint_mode=checkpoint_mode,
        use_flash_attention=use_flash_attention,
        chunked_cross_entropy=chunked_cross_entropy,
        lora_rank=lora_rank_for_act,
        num_lora_modules_per_layer=num_mods_for_act,
    )

    overhead_bytes = int(round(runtime_overhead_gib * BYTES_PER_GIB))
    trainable_pct = 100.0 * trainable_params / cfg.total_params

    return MemoryBreakdown(
        model_name=cfg.name,
        method=method,
        optimiser=optimiser,
        checkpoint_mode=checkpoint_mode,
        total_params=cfg.total_params,
        trainable_params=trainable_params,
        trainable_pct=trainable_pct,
        base_weight_bytes=base_weight_bytes,
        trainable_weight_bytes=trainable_weight_bytes,
        gradient_bytes=gradient_bytes,
        optimiser_state_bytes=optimiser_state_bytes,
        activation_bytes=act["total_activation_bytes"],
        logits_bytes=act["logits_bytes"],
        runtime_overhead_bytes=overhead_bytes,
        paged_offload_bytes=paged_offload_bytes,
    )


def fit_summary_table(
    cfg: TransformerConfig,
    seq_len: int = 4096,
    micro_batch_size: int = 1,
    rank: int = 16,
) -> list[dict[str, object]]:
    """Build comparison rows across Full FT, LoRA, DoRA, and QLoRA configurations."""
    specs: list[tuple[str, AdaptationMethod, CheckpointMode, OptimiserMode, bool]] = [
        ("Full FT (no ckpt, AdamW)", "full_ft", "none", "adamw_fp32", False),
        ("Full FT (full ckpt, AdamW)", "full_ft", "full", "adamw_fp32", True),
        ("LoRA r=16 all-linear (no ckpt)", "lora", "none", "adamw_fp32", False),
        ("LoRA r=16 all-linear (full ckpt)", "lora", "full", "adamw_fp32", True),
        ("DoRA r=16 all-linear (full ckpt)", "dora", "full", "adamw_fp32", True),
        ("QLoRA NF4+DQ r=16 (full ckpt, 8b paged)", "qlora", "full", "adamw_paged_8bit", True),
    ]
    rows: list[dict[str, object]] = []
    for label, method, ckpt, opt, chunk_ce in specs:
        mb = estimate_training_memory(
            cfg=cfg,
            method=method,
            micro_batch_size=micro_batch_size,
            seq_len=seq_len,
            rank=rank,
            target_modules=ALL_LINEAR_MODULES,
            checkpoint_mode=ckpt,
            optimiser=opt,
            use_flash_attention=True,
            chunked_cross_entropy=chunk_ce,
        )
        d = mb.to_dict()
        d["label"] = label
        d["fits_24gib"] = mb.total_vram_gib <= 24.0
        d["fits_48gib"] = mb.total_vram_gib <= 48.0
        d["fits_80gib_h100"] = mb.total_vram_gib <= 79.65
        rows.append(d)
    return rows
