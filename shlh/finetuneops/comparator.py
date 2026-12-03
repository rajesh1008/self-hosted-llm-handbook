"""First-principles memory, throughput, thermal, spot-preemption, and cost comparator
for fine-tuning on Apple Silicon (Path A: mlx_lm.lora) vs one rented cloud GPU (Path B).

All physical memory capacities and footprints report both decimal GB (10^9 bytes)
and binary GiB (2^30 bytes) explicitly. Hardware throughput and thermal curves are
analytical / simulated planning bounds (Tier T0 SIMULATED); no live GPU or Apple
Silicon training run is fabricated here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1_073_741_824  # 2**30
INR_PER_USD_DEFAULT = 90.0


def bytes_to_gb(num_bytes: float) -> float:
    """Convert bytes to decimal gigabytes (10^9 B)."""
    return num_bytes / BYTES_PER_GB


def bytes_to_gib(num_bytes: float) -> float:
    """Convert bytes to binary gibibytes (2^30 B)."""
    return num_bytes / BYTES_PER_GIB


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for a dense decoder-only transformer."""

    name: str
    params_billions: float
    num_layers: int
    d_model: int
    d_ff: int
    num_q_heads: int
    num_kv_heads: int
    vocab_size: int
    head_dim: Optional[int] = None

    @property
    def resolved_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.d_model // self.num_q_heads

    @property
    def d_kv(self) -> int:
        return self.num_kv_heads * self.resolved_head_dim

    @property
    def total_params(self) -> int:
        return int(round(self.params_billions * 1e9))


# Representative model architectures for Saffron Ledger, Nilgiri Labs, and Aldermoor
SAFFRON_14B = ModelSpec(
    name="Qwen3-14B-class (14.8B dense)",
    params_billions=14.8,
    num_layers=40,
    d_model=5120,
    d_ff=17408,
    num_q_heads=40,
    num_kv_heads=8,
    vocab_size=152064,
    head_dim=128,
)

GEMMA4_31B = ModelSpec(
    name="Gemma 4 31B (30.7B dense)",
    params_billions=30.7,
    num_layers=60,
    d_model=5376,
    d_ff=21504,
    num_q_heads=32,
    num_kv_heads=16,
    vocab_size=262144,
    head_dim=256,
)

NILGIRI_8B = ModelSpec(
    name="Llama-3.1/Qwen-8B-class (8.0B dense)",
    params_billions=8.03,
    num_layers=32,
    d_model=4096,
    d_ff=14336,
    num_q_heads=32,
    num_kv_heads=8,
    vocab_size=128256,
    head_dim=128,
)


@dataclass(frozen=True)
class HardwareSpec:
    """Hardware profile for Apple Silicon unified memory or single cloud GPU."""

    name: str
    family: str  # "apple_silicon" or "nvidia_gpu"
    memory_gb_decimal: float  # Manufacturer marketing GB (Mac) or binary GiB converted
    memory_gib: float
    safe_memory_fraction: float  # ~0.75 wired limit on Mac (minus OS reserve), ~0.90 on GPU
    os_app_reserve_gib: float  # macOS + apps reserve on developer laptop; 0 for dedicated GPU
    peak_bf16_tflops: float  # Dense BF16/FP16 tensor TFLOPs (without sparsity)
    mem_bandwidth_gb_s: float  # Sustained memory bandwidth (decimal GB/s)
    power_watts_wall: float  # Sustained wall power under training load
    hourly_rental_usd: float  # 0.0 for owned Apple Silicon
    spot_hourly_usd: Optional[float] = None
    thermal_steady_state: float = 1.0  # Steady-state throughput multiplier (<= 1.0)
    thermal_tau_min: float = 15.0  # Thermal time constant in minutes
    supports_flash_attn_2: bool = True
    supports_fused_triton_ce: bool = True

    @property
    def usable_training_gib(self) -> float:
        """Safe working ceiling for training allocations in GiB."""
        if self.family == "apple_silicon":
            wired_cap = self.memory_gib * self.safe_memory_fraction
            return max(0.0, min(wired_cap, self.memory_gib - self.os_app_reserve_gib))
        return max(0.0, self.memory_gib * self.safe_memory_fraction)


# Hardware catalogue aligned with case-ledger.md
M5_PRO_24GB = HardwareSpec(
    name="MacBook Pro M5 Pro 24 GB",
    family="apple_silicon",
    memory_gb_decimal=25.77,
    memory_gib=24.0,
    safe_memory_fraction=0.75,
    os_app_reserve_gib=12.0,  # Nilgiri Labs 12 GiB rule on developer laptop
    peak_bf16_tflops=28.0,
    mem_bandwidth_gb_s=307.0,
    power_watts_wall=55.0,
    hourly_rental_usd=0.0,
    thermal_steady_state=0.78,
    thermal_tau_min=12.0,
    supports_flash_attn_2=False,
    supports_fused_triton_ce=False,
)

M5_PRO_48GB = HardwareSpec(
    name="MacBook Pro M5 Pro 48 GB",
    family="apple_silicon",
    memory_gb_decimal=51.54,
    memory_gib=48.0,
    safe_memory_fraction=0.75,
    os_app_reserve_gib=13.0,  # Saffron Ledger: 6 OS + 6 apps + 1 overhead
    peak_bf16_tflops=32.0,
    mem_bandwidth_gb_s=307.0,
    power_watts_wall=65.0,
    hourly_rental_usd=0.0,
    thermal_steady_state=0.80,
    thermal_tau_min=14.0,
    supports_flash_attn_2=False,
    supports_fused_triton_ce=False,
)

M5_MAX_128GB = HardwareSpec(
    name="MacBook Pro M5 Max 128 GB (High Power)",
    family="apple_silicon",
    memory_gb_decimal=137.44,
    memory_gib=128.0,
    safe_memory_fraction=0.75,  # 96 GiB default wired limit
    os_app_reserve_gib=13.0,
    peak_bf16_tflops=64.0,
    mem_bandwidth_gb_s=614.0,
    power_watts_wall=95.0,
    hourly_rental_usd=0.0,
    thermal_steady_state=0.85,  # 16-inch chassis sustained in High Power mode
    thermal_tau_min=16.0,
    supports_flash_attn_2=False,
    supports_fused_triton_ce=False,
)

DESKSIDE_128GB = HardwareSpec(
    name="Desk-side 128 GB Unified-Memory Box (Nilgiri)",
    family="apple_silicon",
    memory_gb_decimal=137.44,
    memory_gib=128.0,
    safe_memory_fraction=0.75,  # 96 GiB usable per case-ledger.md
    os_app_reserve_gib=8.0,  # Headless / desk-side server, lighter desktop apps
    peak_bf16_tflops=64.0,
    mem_bandwidth_gb_s=614.0,
    power_watts_wall=125.0,
    hourly_rental_usd=0.0,
    thermal_steady_state=0.98,  # Desktop cooling envelope: near-zero throttling
    thermal_tau_min=25.0,
    supports_flash_attn_2=False,
    supports_fused_triton_ce=False,
)

NVIDIA_L40S_48GB = HardwareSpec(
    name="1x NVIDIA L40S 48 GiB (PCIe)",
    family="nvidia_gpu",
    memory_gb_decimal=51.54,
    memory_gib=48.0,
    safe_memory_fraction=0.92,
    os_app_reserve_gib=0.0,
    peak_bf16_tflops=362.0,  # Dense BF16 tensor core peak (non-sparse)
    mem_bandwidth_gb_s=864.0,
    power_watts_wall=350.0,
    hourly_rental_usd=1.14,  # Illustrative Nov 2026 on-demand cloud band
    spot_hourly_usd=0.58,
    thermal_steady_state=1.0,
    thermal_tau_min=60.0,
    supports_flash_attn_2=True,
    supports_fused_triton_ce=True,
)

NVIDIA_H100_80GB = HardwareSpec(
    name="1x NVIDIA H100 80 GiB (SXM5)",
    family="nvidia_gpu",
    memory_gb_decimal=85.90,
    memory_gib=80.0,
    safe_memory_fraction=0.92,
    os_app_reserve_gib=0.0,
    peak_bf16_tflops=989.0,  # Dense BF16 tensor core peak (non-sparse)
    mem_bandwidth_gb_s=3350.0,
    power_watts_wall=700.0,
    hourly_rental_usd=2.89,  # Illustrative Nov 2026 on-demand cloud band
    spot_hourly_usd=1.45,
    thermal_steady_state=1.0,
    thermal_tau_min=60.0,
    supports_flash_attn_2=True,
    supports_fused_triton_ce=True,
)


@dataclass(frozen=True)
class TrainingJobSpec:
    """Complete fine-tuning workload and hyperparameter specification."""

    model: ModelSpec
    num_examples: int = 12_000
    mean_seq_len: int = 1_536
    max_seq_len: int = 2_048
    epochs: int = 3
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    lora_rank: int = 16
    lora_alpha: int = 32
    adapted_layers: Optional[int] = None  # None -> all layers; MLX supports partial --num-layers
    target_scope: str = "all_linear"  # "attn_only" or "all_linear" (7 projections)
    base_quant_bits: int = 4  # 4 for QLoRA / MLX 4-bit, 16 for BF16 LoRA
    quant_group_size: int = 64
    double_quant: bool = True  # bitsandbytes NF4 double quantisation
    optimizer: str = "adamw_8bit"  # "adamw_8bit", "adamw_fp32", "mlx_adamw"
    grad_checkpointing: bool = True
    use_flash_attn_2: bool = True
    use_fused_ce: bool = True  # Unsloth / Liger fused chunked cross-entropy
    ce_chunk_tokens: int = 128  # Chunk size for fused CE
    packing: bool = True

    @property
    def effective_adapted_layers(self) -> int:
        if self.adapted_layers is None:
            return self.model.num_layers
        return min(self.adapted_layers, self.model.num_layers)

    @property
    def total_training_tokens(self) -> int:
        return self.num_examples * self.mean_seq_len * self.epochs

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    @property
    def optimizer_steps(self) -> int:
        tokens_per_step = self.effective_batch_size * self.mean_seq_len
        return max(1, math.ceil(self.total_training_tokens / tokens_per_step))


@dataclass(frozen=True)
class MemoryBreakdown:
    """Exact byte-level training memory breakdown."""

    base_weights_bytes: int
    lora_params_count: int
    lora_weights_and_grads_bytes: int
    optimizer_state_bytes: int
    activations_bytes: int
    logit_tensor_bytes: int
    framework_overhead_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.base_weights_bytes
            + self.lora_weights_and_grads_bytes
            + self.optimizer_state_bytes
            + self.activations_bytes
            + self.logit_tensor_bytes
            + self.framework_overhead_bytes
        )

    @property
    def total_gib(self) -> float:
        return bytes_to_gib(self.total_bytes)

    @property
    def total_gb(self) -> float:
        return bytes_to_gb(self.total_bytes)

    def to_dict(self) -> Dict[str, float]:
        return {
            "base_weights_gib": round(bytes_to_gib(self.base_weights_bytes), 3),
            "lora_params_count": self.lora_params_count,
            "lora_weights_and_grads_gib": round(bytes_to_gib(self.lora_weights_and_grads_bytes), 4),
            "optimizer_state_gib": round(bytes_to_gib(self.optimizer_state_bytes), 4),
            "activations_gib": round(bytes_to_gib(self.activations_bytes), 3),
            "logit_tensor_gib": round(bytes_to_gib(self.logit_tensor_bytes), 3),
            "framework_overhead_gib": round(bytes_to_gib(self.framework_overhead_bytes), 3),
            "total_gib": round(self.total_gib, 3),
            "total_gb": round(self.total_gb, 3),
        }


def compute_lora_params(
    model: ModelSpec,
    rank: int,
    adapted_layers: int,
    target_scope: str = "all_linear",
) -> int:
    """Exact trainable LoRA parameter count across adapted transformer layers.

    For each adapted layer:
      - Attention (q, k, v, o):
          W_q (d_model x d_model) -> 2 * r * d_model
          W_o (d_model x d_model) -> 2 * r * d_model
          W_k (d_kv    x d_model) -> r * (d_model + d_kv)
          W_v (d_kv    x d_model) -> r * (d_model + d_kv)
          Subtotal_attn = r * (6 * d_model + 2 * d_kv)
      - SwiGLU MLP (gate, up, down):
          Each of the 3 matrices connects d_model and d_ff -> r * (d_model + d_ff)
          Subtotal_mlp = 3 * r * (d_model + d_ff)
    """
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    if adapted_layers < 1 or adapted_layers > model.num_layers:
        raise ValueError(f"adapted_layers must be in [1, {model.num_layers}]")
    attn_per_layer = rank * (6 * model.d_model + 2 * model.d_kv)
    if target_scope == "attn_only":
        per_layer = attn_per_layer
    elif target_scope == "all_linear":
        mlp_per_layer = 3 * rank * (model.d_model + model.d_ff)
        per_layer = attn_per_layer + mlp_per_layer
    else:
        raise ValueError(f"Unknown target_scope: {target_scope}")
    return per_layer * adapted_layers


def effective_bits_per_base_param(
    base_quant_bits: int,
    quant_group_size: int,
    family: str,
    double_quant: bool = True,
) -> float:
    """Compute effective storage bits per base parameter including quantisation scales.

    - BF16 / FP16: 16.0 bits/param.
    - MLX 4-bit affine quantisation (group size g): 4 bits weight + (16-bit scale + 16-bit bias)/g
      = 4 + 32/g bits/param (4.50 bits at g=64; 5.00 bits at g=32).
    - bitsandbytes NF4 (block size 64):
        without double quant: 4 + 32/64 = 4.50 bits/param (FP32 absmax per 64 weights)
        with double quant:    4 + 8/64 + 32/(64*256) = 4.127 bits/param.
    """
    if base_quant_bits == 16:
        return 16.0
    if base_quant_bits == 8:
        return 8.0 + 16.0 / quant_group_size
    if base_quant_bits == 4:
        if family == "apple_silicon":
            return 4.0 + 32.0 / quant_group_size
        if double_quant:
            return 4.0 + 8.0 / quant_group_size + 32.0 / (quant_group_size * 256.0)
        return 4.0 + 32.0 / quant_group_size
    raise ValueError(f"Unsupported base_quant_bits: {base_quant_bits}")


def estimate_training_memory(job: TrainingJobSpec, hw: HardwareSpec) -> MemoryBreakdown:
    """Compute first-principles peak training memory breakdown in exact bytes."""
    m = job.model
    eff_bits = effective_bits_per_base_param(
        job.base_quant_bits, job.quant_group_size, hw.family, job.double_quant
    )
    # Embeddings and lm_head typically stay in BF16 (2 bytes/param) even under 4-bit QLoRA
    embed_and_head_params = 2 * m.vocab_size * m.d_model
    non_embed_params = max(0, m.total_params - embed_and_head_params)
    base_weights_bytes = int(
        round(non_embed_params * (eff_bits / 8.0) + embed_and_head_params * 2.0)
    )

    lora_params = compute_lora_params(
        m, job.lora_rank, job.effective_adapted_layers, job.target_scope
    )
    # Trainable LoRA weights (BF16/FP16 = 2 B) + gradients (2 B) + FP32 master copy (4 B if fp32 opt)
    if job.optimizer == "adamw_8bit":
        lora_wg_bytes = lora_params * 4  # 2 B weights + 2 B grads
        opt_bytes = lora_params * 2  # 8-bit m + 8-bit v
    elif job.optimizer == "mlx_adamw":
        # MLX stores adapter params in FP32 or BF16 (4 B) + grads (4 B) + AdamW m,v (8 B)
        lora_wg_bytes = lora_params * 6  # 2 B BF16/FP16 + 4 B grad buffer
        opt_bytes = lora_params * 8  # FP32 m and v
    elif job.optimizer == "adamw_fp32":
        lora_wg_bytes = lora_params * 8  # 4 B FP32 master + 2 B BF16 + 2 B grad
        opt_bytes = lora_params * 8  # FP32 m and v
    else:
        raise ValueError(f"Unsupported optimizer: {job.optimizer}")

    # Activation memory across micro-batch B and sequence length S (worst-case max_seq_len)
    b = job.micro_batch_size
    s = job.max_seq_len
    l_total = m.num_layers
    l_adapt = job.effective_adapted_layers

    # Per-layer saved activations (bytes, BF16 = 2 B):
    # - With gradient checkpointing: store 1 residual input tensor per checkpointed layer
    #   (B * S * d_model * 2 B) plus one active recomputed layer's full intermediate activations
    #   (attention projections + MLP gate/up/silu ~ 10 * B * S * d_model + 3 * B * S * d_ff) * 2 B.
    # - Without gradient checkpointing: store all adapted/propagated layers' intermediates.
    one_layer_full_act = 2 * b * s * (10 * m.d_model + 3 * m.d_ff)
    if not (job.use_flash_attn_2 and hw.supports_flash_attn_2):
        # Standard SDPA materialises attention score + prob matrices (B * H_q * S * S * 2 B * 2)
        # Note: MLX uses Metal fused scaled_dot_product_attention so it avoids O(S^2) materialisation
        if hw.family == "nvidia_gpu":
            one_layer_full_act += 4 * b * m.num_q_heads * s * s

    if job.grad_checkpointing:
        checkpoint_inputs = l_total * (2 * b * s * m.d_model)
        activations_bytes = checkpoint_inputs + one_layer_full_act
    else:
        # In MLX --num-layers K, only the top K layers need backward activation storage
        # (frozen bottom layers do not backpropagate gradients when only top K layers are adapted).
        propagated_layers = l_adapt if hw.family == "apple_silicon" else l_total
        activations_bytes = propagated_layers * one_layer_full_act

    # Cross-entropy logit tensor spike:
    # Naive PyTorch/TRL materialises FP32 logits (B * S * V * 4 B) + gradient (B * S * V * 4 B).
    # Fused Triton / Unsloth / Liger chunked CE processes chunk_tokens at a time.
    # MLX cross-entropy fuses softmax/logsumexp per token in Metal without full duplicate grad buffer.
    if hw.family == "nvidia_gpu":
        if job.use_fused_ce and hw.supports_fused_triton_ce:
            # Chunked logit buffer + output hidden states
            logit_tensor_bytes = 2 * job.ce_chunk_tokens * m.vocab_size * 4
        else:
            logit_tensor_bytes = 2 * b * s * m.vocab_size * 4
        framework_overhead_bytes = int(1.8 * BYTES_PER_GIB)  # CUDA context + cuBLAS/Triton pool
    else:
        # MLX evaluates chunked / single-pass Metal CE (1x FP32 logits buffer)
        logit_tensor_bytes = b * s * m.vocab_size * 4
        framework_overhead_bytes = int(1.2 * BYTES_PER_GIB)  # Metal command buffers + MLX cache

    return MemoryBreakdown(
        base_weights_bytes=base_weights_bytes,
        lora_params_count=lora_params,
        lora_weights_and_grads_bytes=lora_wg_bytes,
        optimizer_state_bytes=opt_bytes,
        activations_bytes=activations_bytes,
        logit_tensor_bytes=logit_tensor_bytes,
        framework_overhead_bytes=framework_overhead_bytes,
    )


def thermal_efficiency_at(minutes: float, eta_inf: float, tau_min: float) -> float:
    """Instantaneous thermal throughput multiplier eta(t) = eta_inf + (1 - eta_inf) * exp(-t / tau)."""
    if minutes < 0:
        raise ValueError("minutes must be non-negative")
    return eta_inf + (1.0 - eta_inf) * math.exp(-minutes / tau_min)


def average_thermal_efficiency(duration_min: float, eta_inf: float, tau_min: float) -> float:
    """Closed-form time-averaged thermal efficiency over [0, T]:
    eta_avg(T) = (1/T) * integral_0^T eta(t) dt
               = eta_inf + (1 - eta_inf) * (tau / T) * (1 - exp(-T / tau))
    """
    if duration_min <= 0:
        return 1.0
    return eta_inf + (1.0 - eta_inf) * (tau_min / duration_min) * (
        1.0 - math.exp(-duration_min / tau_min)
    )


def estimate_sustained_tokens_per_sec(job: TrainingJobSpec, hw: HardwareSpec) -> Dict[str, float]:
    """Analytical training throughput (tokens/s) from FLOPs per token and hardware MFU.

    Dense forward + backward FLOPs per token:
      - Standard full training: ~6 * N_params FLOPs/token (2N fwd + 4N bwd).
      - LoRA freezes base W, eliminating most dW matmuls (~2N), keeping 2N fwd + ~2N dX bwd = ~4N;
        with gradient checkpointing adding one recomputed forward pass (+2N) -> ~6N FLOPs/token
        (without grad checkpointing: ~4.3N FLOPs/token).
      - In MLX --num-layers K < L, backward only traverses top K layers:
        2N fwd + (K/L) * (2N bwd + 2N recompute if ckpt) FLOPs/token!
    """
    n_params = job.model.total_params
    layer_frac = job.effective_adapted_layers / job.model.num_layers
    if hw.family == "apple_silicon":
        recompute_mult = 2.0 if job.grad_checkpointing else 0.0
        flops_per_token = n_params * (2.0 + layer_frac * (2.2 + recompute_mult))
    else:
        flops_per_token = n_params * (6.2 if job.grad_checkpointing else 4.3)

    # Effective Model FLOPs Utilisation (MFU) planning bounds (Tier T0 SIMULATED)
    if hw.family == "nvidia_gpu":
        base_mfu = 0.24  # Baseline PyTorch eager + bitsandbytes NF4 dequant overhead
        if job.use_flash_attn_2 and hw.supports_flash_attn_2:
            base_mfu *= 1.32
        if job.use_fused_ce and hw.supports_fused_triton_ce:
            base_mfu *= 1.28  # Unsloth / fused Triton cross-entropy + RoPE/RMSNorm fusion
        if job.base_quant_bits == 16:
            base_mfu *= 1.18  # No on-the-fly NF4 dequantisation tax
        if job.packing:
            base_mfu *= 1.15  # Eliminates padding FLOPs waste
        eff_mfu = min(0.52, base_mfu)
    else:
        # Apple Silicon Metal MLX-LoRA: memory-bandwidth & matrix unit balance
        eff_mfu = 0.28 if job.base_quant_bits == 4 else 0.34
        if job.packing:
            eff_mfu *= 1.10

    peak_flops_s = hw.peak_bf16_tflops * 1e12
    initial_tok_s = (peak_flops_s * eff_mfu) / flops_per_token

    # Solve wall-clock time accounting for Apple Silicon thermal decay iteratively (exact to 1e-6)
    total_tokens = job.total_training_tokens
    naive_hours = total_tokens / (initial_tok_s * 3600.0)
    if hw.thermal_steady_state >= 0.9999:
        wall_hours = naive_hours
        avg_eta = 1.0
    else:
        # Fixed-point solve: T_min * average_thermal_efficiency(T_min) = naive_min
        naive_min = naive_hours * 60.0
        t_min = naive_min / hw.thermal_steady_state
        for _ in range(30):
            avg_eta = average_thermal_efficiency(t_min, hw.thermal_steady_state, hw.thermal_tau_min)
            t_min = naive_min / avg_eta
        wall_hours = t_min / 60.0
        avg_eta = average_thermal_efficiency(t_min, hw.thermal_steady_state, hw.thermal_tau_min)

    sustained_tok_s = total_tokens / (wall_hours * 3600.0)
    return {
        "flops_per_token_g": round(flops_per_token / 1e9, 2),
        "effective_mfu": round(eff_mfu, 4),
        "initial_tok_s": round(initial_tok_s, 1),
        "sustained_tok_s": round(sustained_tok_s, 1),
        "avg_thermal_efficiency": round(avg_eta, 4),
        "wall_hours_no_preemption": round(wall_hours, 3),
    }


@dataclass(frozen=True)
class SpotPreemptionResult:
    """Expected wall-clock and billable cost under Poisson spot preemptions."""

    useful_compute_hours: float
    checkpoint_interval_min: float
    checkpoint_save_min: float
    restart_overhead_min: float
    preemptions_per_hour: float
    expected_preemptions: float
    expected_lost_work_hours: float
    expected_checkpoint_io_hours: float
    expected_restart_hours: float
    expected_billable_hours: float
    expected_cost_usd: float
    expected_cost_inr: float


def simulate_spot_preemption_cost(
    useful_compute_hours: float,
    spot_hourly_usd: float,
    preemptions_per_hour: float = 0.15,
    checkpoint_interval_min: float = 15.0,
    checkpoint_save_min: float = 0.75,
    restart_overhead_min: float = 4.0,
    inr_per_usd: float = INR_PER_USD_DEFAULT,
) -> SpotPreemptionResult:
    """Exact renewal-reward expectation for spot GPU training with periodic checkpointing.

    Between two checkpoints separated by Delta_ckpt hours, saving takes t_save hours.
    Under Poisson preemptions at rate lambda (per hour):
      - Expected lost compute per preemption ~= Delta_ckpt / 2 (first-order, exact for
        small lambda * Delta_ckpt; more precisely: (1/lambda) - Delta_ckpt / (exp(lambda*Delta_ckpt)-1)).
      - Expected checkpoint I/O overhead = (useful_compute_hours / Delta_ckpt) * t_save.
      - Each preemption requires reloading the instance + weights + checkpoint (t_restart)
        plus re-running the lost partial interval.
    """
    if useful_compute_hours <= 0:
        raise ValueError("useful_compute_hours must be positive")
    if checkpoint_interval_min <= 0:
        raise ValueError("checkpoint_interval_min must be positive")

    delta_h = checkpoint_interval_min / 60.0
    save_h = checkpoint_save_min / 60.0
    restart_h = restart_overhead_min / 60.0
    lam = max(0.0, preemptions_per_hour)

    # Exact expected wasted time per preemption within a checkpoint interval of length delta_h
    if lam == 0.0:
        lost_per_preemption_h = 0.0
        exp_preemptions = 0.0
    else:
        x = lam * delta_h
        if x < 1e-6:
            lost_per_preemption_h = 0.5 * delta_h
        else:
            # E[T | T < delta_h] for Exponential(lam)
            lost_per_preemption_h = (1.0 / lam) - delta_h / (math.exp(x) - 1.0)
        # Active execution hours per useful hour = 1 + save_h / delta_h; solve expected preemptions
        # Each preemption occurs during useful+save execution and adds lost_per_preemption_h of re-work
        # Effective probability a checkpoint interval completes cleanly: p_ok = exp(-lam * (delta_h + save_h))
        # Expected total time per clean interval of delta_h useful work:
        #   E[T_cycle] = (1/lam) * (exp(lam * (delta_h + save_h)) - 1) + (1 - p_ok) * restart_h
        # Wait: standard Daly (2006) exact renewal formula for Poisson failures!
        cycle_len = delta_h + save_h
        p_clean = math.exp(-lam * cycle_len)
        expected_failures_per_cycle = (1.0 - p_clean) / p_clean
        num_cycles = useful_compute_hours / delta_h
        exp_preemptions = num_cycles * expected_failures_per_cycle

    ckpt_io_hours = (useful_compute_hours / delta_h) * save_h
    lost_work_hours = exp_preemptions * lost_per_preemption_h
    restart_hours = exp_preemptions * restart_h
    # Cloud spot bills up to preemption (useful + ckpt I/O + lost work) plus instance boot/reload
    billable_hours = useful_compute_hours + ckpt_io_hours + lost_work_hours + restart_hours
    cost_usd = billable_hours * spot_hourly_usd

    return SpotPreemptionResult(
        useful_compute_hours=round(useful_compute_hours, 4),
        checkpoint_interval_min=checkpoint_interval_min,
        checkpoint_save_min=checkpoint_save_min,
        restart_overhead_min=restart_overhead_min,
        preemptions_per_hour=preemptions_per_hour,
        expected_preemptions=round(exp_preemptions, 3),
        expected_lost_work_hours=round(lost_work_hours, 4),
        expected_checkpoint_io_hours=round(ckpt_io_hours, 4),
        expected_restart_hours=round(restart_hours, 4),
        expected_billable_hours=round(billable_hours, 4),
        expected_cost_usd=round(cost_usd, 2),
        expected_cost_inr=round(cost_usd * inr_per_usd, 1),
    )


def optimal_daly_checkpoint_interval_min(
    checkpoint_save_min: float,
    preemptions_per_hour: float,
) -> float:
    """First-order Daly/Young optimal checkpoint interval: Delta* = sqrt(2 * t_save / lambda)."""
    if preemptions_per_hour <= 0:
        return 60.0
    save_h = checkpoint_save_min / 60.0
    delta_h = math.sqrt(2.0 * save_h / preemptions_per_hour)
    return round(delta_h * 60.0, 2)


def compare_paths(
    job: TrainingJobSpec,
    hardware_list: List[HardwareSpec],
    electricity_usd_per_kwh: float = 0.1222,  # Pune commercial ~Rs 11/kWh at Rs 90/USD
    spot_preemptions_per_hour: float = 0.15,
    checkpoint_interval_min: float = 15.0,
    inr_per_usd: float = INR_PER_USD_DEFAULT,
    data_sovereignty_strict_local: bool = False,
) -> List[Dict[str, object]]:
    """Head-to-head comparison of Path A (Apple Silicon) vs Path B (single rented GPU)."""
    results: List[Dict[str, object]] = []
    for hw in hardware_list:
        mem = estimate_training_memory(job, hw)
        usable = hw.usable_training_gib
        fits = mem.total_gib <= usable
        headroom_gib = round(usable - mem.total_gib, 3)
        perf = estimate_sustained_tokens_per_sec(job, hw)
        wall_h = perf["wall_hours_no_preemption"]

        if hw.family == "apple_silicon":
            kwh = (hw.power_watts_wall / 1000.0) * wall_h
            cash_usd = round(kwh * electricity_usd_per_kwh, 3)
            spot_usd = None
            spot_wall_h = None
            sovereignty_verdict = "PASS (data never leaves local device)"
        else:
            cash_usd = round(wall_h * hw.hourly_rental_usd, 2)
            if hw.spot_hourly_usd is not None:
                spot_res = simulate_spot_preemption_cost(
                    useful_compute_hours=wall_h,
                    spot_hourly_usd=hw.spot_hourly_usd,
                    preemptions_per_hour=spot_preemptions_per_hour,
                    checkpoint_interval_min=checkpoint_interval_min,
                    inr_per_usd=inr_per_usd,
                )
                spot_usd = spot_res.expected_cost_usd
                spot_wall_h = spot_res.expected_billable_hours
            else:
                spot_usd = None
                spot_wall_h = None
            sovereignty_verdict = (
                "BLOCKED (air-gap / strict local policy)"
                if data_sovereignty_strict_local
                else "CONDITIONAL (requires DPO-approved region + zero-retention DPA)"
            )

        results.append(
            {
                "hardware": hw.name,
                "family": hw.family,
                "fits": fits,
                "peak_memory_gib": round(mem.total_gib, 3),
                "peak_memory_gb": round(mem.total_gb, 3),
                "usable_memory_gib": round(usable, 3),
                "headroom_gib": headroom_gib,
                "lora_params": mem.lora_params_count,
                "logit_tensor_gib": round(bytes_to_gib(mem.logit_tensor_bytes), 3),
                "initial_tok_s": perf["initial_tok_s"],
                "sustained_tok_s": perf["sustained_tok_s"],
                "avg_thermal_efficiency": perf["avg_thermal_efficiency"],
                "wall_hours_ondemand": wall_h,
                "cost_ondemand_usd": cash_usd,
                "cost_ondemand_inr": round(cash_usd * inr_per_usd, 1),
                "wall_hours_spot": spot_wall_h,
                "cost_spot_usd": spot_usd,
                "cost_spot_inr": round(spot_usd * inr_per_usd, 1) if spot_usd is not None else None,
                "sovereignty": sovereignty_verdict,
                "evidence_tier": "SIMULATED (Tier T0)",
            }
        )
    return results
