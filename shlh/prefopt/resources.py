"""VRAM (GiB), compute FLOPs, and hardware-fit comparator for preference optimisation.

Strict dimensional hygiene:
- All device memory figures are binary GiB (1 GiB = 2^30 = 1,073,741,824 bytes).
- Decimal GB equivalents (1 GB = 10^9 bytes) are reported separately where helpful.
- Precision widths are stated in bits (BF16 = 16 bits = 2 bytes; FP32 = 32 bits = 4 bytes;
  NF4/4-bit base = 4.5 effective bits/param including block-64 FP16 scales).
- Compute counts use standard transformer FLOPs: 2*P FLOPs per forward token and
  4*P FLOPs per backward token (6*P for policy forward+backward, 2*P for frozen ref forward).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

BYTES_PER_GIB = float(1024 ** 3)
BYTES_PER_GB = 1e9


@dataclass(frozen=True)
class ModelSpec:
    """Architecture specification for preference-optimisation VRAM and FLOPs sizing."""

    name: str
    params_b: float         # total parameters in billions (10^9)
    num_layers: int
    hidden_dim: int
    lora_rank: int = 32
    lora_target_modules: int = 7  # q,k,v,o,gate,up,down projections

    @property
    def total_params(self) -> float:
        return self.params_b * 1e9

    def lora_trainable_params(self) -> float:
        """Estimate trainable LoRA adapter parameter count across all transformer layers."""
        # Approximate average matrix dimension ~ hidden_dim for attention & ~2.5*hidden_dim for MLP.
        # 4 attention projections (q,k,v,o): ~ 4 * (2 * hidden_dim * r)
        # 3 MLP projections (gate,up,down) with intermediate ~ 2.75 * hidden_dim:
        #   3 * (hidden_dim + 2.75 * hidden_dim) * r = 11.25 * hidden_dim * r
        # Total per layer ~ 19.25 * hidden_dim * r (scaled linearly if lora_target_modules != 7).
        per_layer = (19.25 * (self.lora_target_modules / 7.0)) * self.hidden_dim * self.lora_rank
        return float(self.num_layers * per_layer)


CATALOG_MODELS: Dict[str, ModelSpec] = {
    "llama3_8b": ModelSpec(name="Llama-3.1 8B", params_b=8.03, num_layers=32, hidden_dim=4096),
    "gemma4_31b": ModelSpec(name="Gemma 4 31B", params_b=31.0, num_layers=62, hidden_dim=5376),
    "llama3_70b": ModelSpec(name="Llama-3.3 70B", params_b=70.6, num_layers=80, hidden_dim=8192),
}


@dataclass(frozen=True)
class MethodMemoryReport:
    """Exact analytical memory breakdown (GiB) and relative step compute for a pref-opt method."""

    model_name: str
    method: str
    regime: str  # 'full_bf16', 'lora_bf16', 'qlora_nf4'
    policy_weights_gib: float
    reference_weights_gib: float
    aux_models_gib: float          # reward model + critic model (PPO only)
    trainable_grads_gib: float
    optimiser_states_gib: float    # FP32 AdamW (12 bytes/param: m, v, master copy) or 8-bit
    activations_gib: float
    cuda_overhead_gib: float
    total_vram_gib: float
    total_vram_decimal_gb: float
    flops_per_pair_tflops: float   # TFLOPs per preference pair (or 2 unpaired KTO items)
    relative_compute_vs_dpo: float
    requires_ref_model_in_vram: bool
    min_h100_80gib_gpus: int


def _activation_gib(
    model: ModelSpec,
    micro_batch_pairs: int,
    seq_len: int,
    seqs_per_item: int,
    gradient_checkpointing: bool = True,
) -> float:
    """Estimate peak activation memory in GiB with or without gradient checkpointing."""
    effective_batch = micro_batch_pairs * seqs_per_item
    # With gradient checkpointing: store layer input checkpoints (L * B * S * H * 2 bytes)
    # plus 1 full layer recomputation workspace (~ 12 * B * S * H * 2 bytes)
    # plus logit buffer for cross-entropy/log-prob (B * S * vocab ~ 128k * 2 bytes, chunked -> ~0.35 GiB/seq).
    if gradient_checkpointing:
        ckpt_bytes = model.num_layers * effective_batch * seq_len * model.hidden_dim * 2.0
        layer_ws_bytes = 12.0 * effective_batch * seq_len * model.hidden_dim * 2.0
        # Chunked log-prob head avoids full (B, S, V) materialisation; retain 128-token chunk
        head_bytes = effective_batch * min(seq_len, 256) * 131072 * 4.0
        total_bytes = ckpt_bytes + layer_ws_bytes + head_bytes
    else:
        # Full activation retention ~ 34 * L * B * S * H bytes (Korthikanti et al. rule)
        total_bytes = 34.0 * model.num_layers * effective_batch * seq_len * model.hidden_dim
    return float(total_bytes / BYTES_PER_GIB)


def estimate_method_resources(
    model: ModelSpec,
    method: str,
    regime: str = "lora_bf16",
    micro_batch_pairs: int = 2,
    seq_len: int = 2048,
    gradient_checkpointing: bool = True,
    use_8bit_adam: bool = False,
) -> MethodMemoryReport:
    """Compute exact VRAM breakdown (GiB) and step FLOPs for a preference-optimisation method.

    Supported methods:
      - 'ppo_rlhf': 4 models (policy, ref, reward, critic); policy & critic trainable
      - 'dpo_separate_ref': Policy + separate frozen Reference copy in VRAM
      - 'dpo_adapter_toggle': LoRA/QLoRA policy sharing frozen base weights with Reference
        (zero extra ref VRAM; +1 forward pass with adapter disabled; requires LoRA/QLoRA)
      - 'dpo_cached_ref': Reference log-probs precomputed offline before training (zero ref VRAM,
        zero online ref FLOPs, single offline precompute pass amortised across epochs)
      - 'ipo_separate_ref': Same memory/compute topology as dpo_separate_ref
      - 'kto_separate_ref': Policy + separate Ref, 1 sequence per prompt (50% activation footprint)
      - 'orpo': Reference-free monolithic SFT + odds ratio (1 model, 0 ref VRAM, 0 ref FLOPs)
      - 'simpo': Reference-free length-normalised margin (1 model, 0 ref VRAM, 0 ref FLOPs)

    Supported regimes:
      - 'full_bf16': Full-parameter BF16 training with FP32 AdamW master/m/v (12 B/param)
      - 'lora_bf16': Frozen BF16 base + BF16 LoRA adapters + FP32 AdamW on adapters only
      - 'qlora_nf4': Frozen 4-bit NF4 base (4.5 effective bits/param w/ scales) + BF16 LoRA
    """
    valid_methods = {
        "ppo_rlhf",
        "dpo_separate_ref",
        "dpo_adapter_toggle",
        "dpo_cached_ref",
        "ipo_separate_ref",
        "kto_separate_ref",
        "orpo",
        "simpo",
    }
    valid_regimes = {"full_bf16", "lora_bf16", "qlora_nf4"}
    if method not in valid_methods:
        raise ValueError(f"Unknown method '{method}'.")
    if regime not in valid_regimes:
        raise ValueError(f"Unknown regime '{regime}'.")
    if method == "dpo_adapter_toggle" and regime == "full_bf16":
        raise ValueError("dpo_adapter_toggle requires a PEFT regime ('lora_bf16' or 'qlora_nf4').")

    p = model.total_params
    lora_p = model.lora_trainable_params()

    # Base policy weight bytes per parameter
    if regime == "full_bf16":
        base_bytes_per_param = 2.0
        trainable_params = p
    elif regime == "lora_bf16":
        base_bytes_per_param = 2.0
        trainable_params = lora_p
    else:  # qlora_nf4: 4-bit payload + FP16 block-64 scale + double-quant overhead ~ 4.5 bits/param
        base_bytes_per_param = 4.5 / 8.0
        trainable_params = lora_p

    policy_weights_bytes = p * base_bytes_per_param + (lora_p * 2.0 if regime != "full_bf16" else 0.0)

    # Reference model VRAM
    if method in {"ppo_rlhf", "dpo_separate_ref", "ipo_separate_ref", "kto_separate_ref"}:
        ref_weights_bytes = p * base_bytes_per_param
        req_ref = True
    else:
        # dpo_adapter_toggle, dpo_cached_ref, orpo, simpo require zero separate ref weights
        ref_weights_bytes = 0.0
        req_ref = False

    # Auxiliary models (PPO requires frozen Reward Model + trainable Critic/Value Model)
    if method == "ppo_rlhf":
        aux_models_bytes = 2.0 * (p * base_bytes_per_param)
        # Critic also has trainable parameters (same count as policy trainable params)
        total_trainable = 2.0 * trainable_params
    else:
        aux_models_bytes = 0.0
        total_trainable = trainable_params

    # Gradients (BF16 = 2 bytes/trainable param) & Optimiser states
    # Standard mixed-precision AdamW: FP32 master copy (4 B) + m (4 B) + v (4 B) = 12 B/param
    # 8-bit paged AdamW: FP32 master (4 B) + 8-bit m/v (2 B) = 6 B/param
    grad_bytes = total_trainable * 2.0
    opt_bytes_per_param = 6.0 if use_8bit_adam else 12.0
    optim_bytes = total_trainable * opt_bytes_per_param

    # Activations: paired methods process (y_w, y_l) = 2 seqs per item; KTO & PPO process 1 seq
    seqs_per_item = 1 if method in {"kto_separate_ref", "ppo_rlhf"} else 2
    act_gib = _activation_gib(
        model,
        micro_batch_pairs=micro_batch_pairs,
        seq_len=seq_len,
        seqs_per_item=seqs_per_item,
        gradient_checkpointing=gradient_checkpointing,
    )

    cuda_overhead_gib = 1.80  # CUDA context + NCCL/allocator fragmentation reserve

    policy_gib = policy_weights_bytes / BYTES_PER_GIB
    ref_gib = ref_weights_bytes / BYTES_PER_GIB
    aux_gib = aux_models_bytes / BYTES_PER_GIB
    grad_gib = grad_bytes / BYTES_PER_GIB
    optim_gib = optim_bytes / BYTES_PER_GIB

    total_gib = policy_gib + ref_gib + aux_gib + grad_gib + optim_gib + act_gib + cuda_overhead_gib
    total_decimal_gb = total_gib * (BYTES_PER_GIB / BYTES_PER_GB)

    # Step compute FLOPs per preference pair (2 sequences of length seq_len; or 2 KTO items)
    # Policy forward+backward on 2 sequences = 6 * P * (2 * seq_len) = 12 * P * seq_len
    # Reference forward on 2 sequences = 2 * P * (2 * seq_len) = 4 * P * seq_len
    dpo_baseline_flops = 16.0 * p * seq_len  # 12P (policy) + 4P (ref)
    if method == "ppo_rlhf":
        # Rollout generation (~2P * seq_len) + ref fwd (2P) + RM fwd (2P) + critic fwd/bwd (6P)
        # + K_ppo=2 policy fwd/bwd (12P) per single trajectory => ~24P * seq_len (for 2 trajectories: 48P)
        step_flops = 36.0 * p * seq_len
    elif method in {"dpo_separate_ref", "dpo_adapter_toggle", "ipo_separate_ref", "kto_separate_ref"}:
        # Note: KTO over 2 unpaired items uses identical token count (2 * seq_len) as 1 pair
        step_flops = 16.0 * p * seq_len
    else:
        # dpo_cached_ref, orpo, simpo: ZERO online reference forward pass!
        step_flops = 12.0 * p * seq_len

    # Minimum 80 GiB H100 GPUs assuming 73.5 GiB usable per GPU (after ~8% allocator reserve)
    usable_per_h100_gib = 73.5
    min_gpus = max(1, int(math.ceil(total_gib / usable_per_h100_gib)))
    # Round multi-GPU sharding up to standard ZeRO/FSDP counts (1, 2, 4, 8, 16)
    if min_gpus > 1:
        min_gpus = int(2 ** math.ceil(math.log2(min_gpus)))

    return MethodMemoryReport(
        model_name=model.name,
        method=method,
        regime=regime,
        policy_weights_gib=round(policy_gib, 2),
        reference_weights_gib=round(ref_gib, 2),
        aux_models_gib=round(aux_gib, 2),
        trainable_grads_gib=round(grad_gib, 2),
        optimiser_states_gib=round(optim_gib, 2),
        activations_gib=round(act_gib, 2),
        cuda_overhead_gib=cuda_overhead_gib,
        total_vram_gib=round(total_gib, 2),
        total_vram_decimal_gb=round(total_decimal_gb, 2),
        flops_per_pair_tflops=round(step_flops / 1e12, 2),
        relative_compute_vs_dpo=round(step_flops / dpo_baseline_flops, 3),
        requires_ref_model_in_vram=req_ref,
        min_h100_80gib_gpus=min_gpus,
    )


def compare_preference_methods(
    model_key: str,
    regime: str = "lora_bf16",
    micro_batch_pairs: int = 2,
    seq_len: int = 2048,
) -> List[MethodMemoryReport]:
    """Compare all core preference-optimisation methods for a catalogue model."""
    if model_key not in CATALOG_MODELS:
        raise ValueError(f"Unknown model_key '{model_key}'.")
    model = CATALOG_MODELS[model_key]
    methods = [
        "ppo_rlhf",
        "dpo_separate_ref",
        "ipo_separate_ref",
        "kto_separate_ref",
        "dpo_cached_ref",
        "orpo",
        "simpo",
    ]
    if regime != "full_bf16":
        methods.insert(2, "dpo_adapter_toggle")
    return [
        estimate_method_resources(
            model,
            method=m,
            regime=regime,
            micro_batch_pairs=micro_batch_pairs,
            seq_len=seq_len,
        )
        for m in methods
    ]


@dataclass(frozen=True)
class HardwareFitResult:
    """Verdict on whether a preference-optimisation run fits a target node."""

    node_name: str
    total_node_vram_gib: float
    usable_node_vram_gib: float
    required_vram_gib: float
    headroom_gib: float
    fits: bool


def evaluate_hardware_fit(
    report: MethodMemoryReport,
    node_name: str,
    num_gpus: int,
    vram_per_gpu_gib: float,
    usable_fraction: float = 0.92,
) -> HardwareFitResult:
    """Check whether a MethodMemoryReport fits inside a target hardware node."""
    total_node = float(num_gpus * vram_per_gpu_gib)
    usable = total_node * usable_fraction
    headroom = usable - report.total_vram_gib
    return HardwareFitResult(
        node_name=node_name,
        total_node_vram_gib=round(total_node, 2),
        usable_node_vram_gib=round(usable, 2),
        required_vram_gib=report.total_vram_gib,
        headroom_gib=round(headroom, 2),
        fits=headroom >= 0.0,
    )


def estimate_saffron_email_prefopt_roi(
    monthly_primary_calls: int = 90_000,
    mean_input_tokens: int = 2_500,
    cached_prefix_tokens: int = 800,
    cache_hit_rate: float = 0.50,
    mean_output_tokens: int = 350,
    baseline_regen_rate: float = 0.15,
    post_prefopt_regen_rate: float = 0.045,
    post_prefopt_output_tokens: int = 285,
    reviewer_minutes_saved_per_regen: float = 1.5,
    reviewer_hourly_usd: float = 18.0,
    api_input_usd_per_mtok: float = 2.0,
    api_cached_usd_per_mtok: float = 0.10,
    api_output_usd_per_mtok: float = 10.0,
    one_time_training_and_eval_usd: float = 1_450.0,
    inr_per_usd: float = 90.0,
) -> Dict[str, float]:
    """Synthetic ROI model for Saffron Ledger `email_drafting` preference optimisation.

    Matches Chapter 1 case ledger parameters for `email_drafting`:
    90,000 primary calls/month, 2,500 mean input (800 cached @ 50% hit), 350 output,
    15% regeneration rate (mid tier: USD 2 / 0.10 / 10 per Mtok; INR 90/USD).
    Preference optimisation cuts unnecessary regenerations from 15.0% to 4.5% AND trims
    verbose filler output from 350 to 285 tokens, saving both inference tokens and
    staff review minutes.
    """
    cached_toks = cached_prefix_tokens * cache_hit_rate
    uncached_toks = mean_input_tokens - cached_toks

    def _monthly_token_cost(regen_rate: float, out_toks: int) -> float:
        total_calls = monthly_primary_calls * (1.0 + regen_rate)
        in_cost = total_calls * (uncached_toks * api_input_usd_per_mtok + cached_toks * api_cached_usd_per_mtok) / 1e6
        out_cost = total_calls * (out_toks * api_output_usd_per_mtok) / 1e6
        return in_cost + out_cost

    base_token_usd = _monthly_token_cost(baseline_regen_rate, mean_output_tokens)
    post_token_usd = _monthly_token_cost(post_prefopt_regen_rate, post_prefopt_output_tokens)
    monthly_token_savings_usd = base_token_usd - post_token_usd

    avoided_regens = monthly_primary_calls * (baseline_regen_rate - post_prefopt_regen_rate)
    saved_reviewer_hours = (avoided_regens * reviewer_minutes_saved_per_regen) / 60.0
    monthly_labour_savings_usd = saved_reviewer_hours * reviewer_hourly_usd

    total_monthly_savings_usd = monthly_token_savings_usd + monthly_labour_savings_usd
    payback_days = (one_time_training_and_eval_usd / total_monthly_savings_usd) * 30.0

    return {
        "baseline_monthly_token_usd": round(base_token_usd, 2),
        "post_prefopt_monthly_token_usd": round(post_token_usd, 2),
        "monthly_token_savings_usd": round(monthly_token_savings_usd, 2),
        "avoided_regenerations_per_month": round(avoided_regens, 1),
        "saved_reviewer_hours_per_month": round(saved_reviewer_hours, 1),
        "monthly_labour_savings_usd": round(monthly_labour_savings_usd, 2),
        "total_monthly_savings_usd": round(total_monthly_savings_usd, 2),
        "total_monthly_savings_inr": round(total_monthly_savings_usd * inr_per_usd, 0),
        "one_time_investment_usd": round(one_time_training_and_eval_usd, 2),
        "payback_days": round(payback_days, 1),
    }
