"""RLVR memory budgets, distributed step timing and training economics models.

Dimensional conventions (consistent across the entire handbook):
  - All device memory figures are in binary GiB (1 GiB = 2^30 = 1,073,741,824 B).
  - All memory/interconnect bandwidths are in decimal GB/s (1 GB/s = 10^9 B/s).
  - Currency figures are synthetic planning assumptions in USD (and INR at
    Saffron Ledger's case rate of INR 90/USD).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

GIB = float(1024**3)
GB = 1e9


@dataclass(frozen=True)
class VRAMBreakdown:
    """Per-GPU memory breakdown in binary GiB for PPO, GRPO or LoRA-GRPO."""

    method: str
    params_b: float
    fsdp_shards: int
    actor_weights_gib: float
    actor_grads_and_optim_gib: float
    ref_weights_gib: float
    critic_total_gib: float
    reward_model_gib: float
    activations_and_kv_gib: float
    total_per_gpu_gib: float
    total_cluster_gib: float
    min_80gib_gpus: int


@dataclass(frozen=True)
class ClusterTopologySpec:
    """Distributed RLVR cluster configuration for step-time modelling."""

    name: str
    architecture: Literal["disaggregated", "colocated"]
    model_params_b: float
    group_size: int
    prompts_per_step: int
    prompt_len: int
    rollout_len: int
    rollout_gpus: int
    trainer_gpus: int
    decode_tok_s_per_gpu: float
    train_tok_s_per_gpu: float
    interconnect_gb_s: float = 450.0
    sync_efficiency: float = 0.65
    weight_bytes_per_param: float = 2.0
    lora_sync_mb: float | None = None
    tail_straggler_factor: float = 1.35
    verifier_seconds_per_step: float = 0.08
    sleep_wake_overhead_s: float = 0.0


@dataclass(frozen=True)
class StepTimingBreakdown:
    """Analytical wall-clock and GPU-hour breakdown for one RLVR training step."""

    name: str
    architecture: str
    total_gpus: int
    rollout_tokens_per_step: int
    rollout_s: float
    verifier_s: float
    trainer_s: float
    weight_sync_s: float
    step_wall_s: float
    rollout_time_share: float
    sync_time_share: float
    gpu_hours_per_step: float
    gpu_hours_per_1000_steps: float
    weight_payload_gib: float


@dataclass(frozen=True)
class PaybackScenario:
    """Inputs for honest SFT vs DPO vs RLVR training economics."""

    organisation: str
    workload: str
    monthly_requests: int
    cost_per_error_usd: float
    baseline_error_rate: float
    sft_error_rate: float
    dpo_error_rate: float
    rlvr_error_rate: float
    gpu_hour_rate_usd: float
    sft_gpu_hours: float
    dpo_gpu_hours: float
    rlvr_gpu_hours: float
    verifier_eng_hours: float
    eng_hour_rate_usd: float
    monthly_serving_delta_usd: float = 0.0


@dataclass(frozen=True)
class PaybackVerdict:
    """Monthly savings, upfront cost and payback months per adaptation rung."""

    organisation: str
    workload: str
    sft_upfront_usd: float
    sft_monthly_benefit_usd: float
    sft_payback_months: float
    dpo_incremental_upfront_usd: float
    dpo_incremental_monthly_benefit_usd: float
    dpo_incremental_payback_months: float
    rlvr_incremental_upfront_usd: float
    rlvr_incremental_monthly_benefit_usd: float
    rlvr_incremental_payback_months: float
    recommended_rung: str


def estimate_rl_vram_gib(
    params_b: float,
    method: Literal["ppo_full", "grpo_full", "grpo_lora"] = "grpo_full",
    fsdp_shards: int = 8,
    lora_trainable_fraction: float = 0.02,
    activations_per_gpu_gib: float = 8.5,
    include_neural_reward_model: bool = True,
    usable_gpu_gib: float = 72.0,
) -> VRAMBreakdown:
    """Compute exact static + activation VRAM in binary GiB for RL training.

    Full-parameter mixed-precision (BF16 weights + BF16 grads + FP32 AdamW
    master copy, first moment m, second moment v) consumes:
        2 + 2 + 4 + 4 + 4 = 16 bytes per trainable parameter.
    Frozen reference or neural reward models in BF16 consume 2 bytes/param.
    """
    if params_b <= 0:
        raise ValueError("params_b must be positive")
    if fsdp_shards < 1:
        raise ValueError("fsdp_shards must be >= 1")

    p_total = params_b * 1e9

    if method == "ppo_full":
        actor_w_bytes = 2.0 * p_total
        actor_opt_grad_bytes = 14.0 * p_total  # 2B grads + 12B FP32 AdamW
        ref_w_bytes = 2.0 * p_total
        # PPO critic is a full separate trainable value network (+grads+AdamW)
        critic_bytes = 16.0 * p_total
        rm_bytes = (2.0 * p_total) if include_neural_reward_model else 0.0
    elif method == "grpo_full":
        actor_w_bytes = 2.0 * p_total
        actor_opt_grad_bytes = 14.0 * p_total
        ref_w_bytes = 2.0 * p_total
        critic_bytes = 0.0
        rm_bytes = 0.0  # Programmatic verifier runs on CPU / sandbox
    elif method == "grpo_lora":
        # Base weights frozen in BF16 (also serve as reference when adapter
        # is disabled, eliminating the separate ref copy!).
        actor_w_bytes = 2.0 * p_total
        p_train = p_total * lora_trainable_fraction
        actor_opt_grad_bytes = 16.0 * p_train  # adapter weights + grads + AdamW
        ref_w_bytes = 0.0
        critic_bytes = 0.0
        rm_bytes = 0.0
    else:
        raise ValueError(f"Unsupported RL method: {method}")

    actor_w_gib = (actor_w_bytes / fsdp_shards) / GIB
    actor_og_gib = (actor_opt_grad_bytes / fsdp_shards) / GIB
    ref_w_gib = (ref_w_bytes / fsdp_shards) / GIB
    critic_gib = (critic_bytes / fsdp_shards) / GIB
    rm_gib = (rm_bytes / fsdp_shards) / GIB

    per_gpu = actor_w_gib + actor_og_gib + ref_w_gib + critic_gib + rm_gib + activations_per_gpu_gib
    cluster_static_gib = (
        actor_w_bytes + actor_opt_grad_bytes + ref_w_bytes + critic_bytes + rm_bytes
    ) / GIB
    min_gpus = max(1, math.ceil(cluster_static_gib / max(usable_gpu_gib - activations_per_gpu_gib, 1.0)))

    return VRAMBreakdown(
        method=method,
        params_b=params_b,
        fsdp_shards=fsdp_shards,
        actor_weights_gib=round(actor_w_gib, 3),
        actor_grads_and_optim_gib=round(actor_og_gib, 3),
        ref_weights_gib=round(ref_w_gib, 3),
        critic_total_gib=round(critic_gib, 3),
        reward_model_gib=round(rm_gib, 3),
        activations_and_kv_gib=round(activations_per_gpu_gib, 3),
        total_per_gpu_gib=round(per_gpu, 3),
        total_cluster_gib=round(cluster_static_gib + fsdp_shards * activations_per_gpu_gib, 3),
        min_80gib_gpus=min_gpus,
    )


def model_distributed_rlvr_step(spec: ClusterTopologySpec) -> StepTimingBreakdown:
    """Analytical step-time & GPU-hour model for disaggregated vs colocated RLVR.

    Disaggregated: separate vLLM/SGLang rollout pool and FSDP trainer pool;
    no sleep/wake pause, weights synced over NVLink/InfiniBand NCCL broadcast.
    Colocated: all GPUs alternate between rollout (vLLM sleep level 1/2) and
    FSDP training, paying sleep/wake KV-offload overhead each step.
    """
    if spec.group_size < 2 or spec.prompts_per_step < 1:
        raise ValueError("group_size must be >= 2 and prompts_per_step >= 1")
    if spec.rollout_gpus < 1 or spec.trainer_gpus < 1:
        raise ValueError("rollout_gpus and trainer_gpus must be >= 1")

    total_seqs = spec.prompts_per_step * spec.group_size
    rollout_tokens = total_seqs * spec.rollout_len
    total_seq_tokens = total_seqs * (spec.prompt_len + spec.rollout_len)

    # Rollout time includes synchronous tail-straggler factor (longest CoT in batch)
    agg_decode_tok_s = spec.rollout_gpus * spec.decode_tok_s_per_gpu
    rollout_s = (rollout_tokens / agg_decode_tok_s) * spec.tail_straggler_factor

    # Trainer processes forward (actor + ref) + backward over prompt + rollout tokens
    agg_train_tok_s = spec.trainer_gpus * spec.train_tok_s_per_gpu
    trainer_s = total_seq_tokens / agg_train_tok_s

    # Weight sync payload: full BF16 weights or LoRA adapter delta
    if spec.lora_sync_mb is not None:
        payload_bytes = spec.lora_sync_mb * 1e6
    else:
        payload_bytes = spec.model_params_b * 1e9 * spec.weight_bytes_per_param

    eff_bw_bytes_s = spec.interconnect_gb_s * GB * spec.sync_efficiency
    # NCCL broadcast tree latency + sleep/wake transition overhead
    sync_s = (payload_bytes / eff_bw_bytes_s) + 0.15 + spec.sleep_wake_overhead_s

    if spec.architecture == "colocated":
        # Same GPU pool executes rollout -> verify -> train -> sync sequentially
        total_gpus = max(spec.rollout_gpus, spec.trainer_gpus)
        step_wall_s = rollout_s + spec.verifier_seconds_per_step + trainer_s + sync_s
    else:
        # Synchronous on-policy disaggregated GRPO still serialises rollout ->
        # verify -> train -> weight sync unless running 1-step stale async.
        total_gpus = spec.rollout_gpus + spec.trainer_gpus
        step_wall_s = rollout_s + spec.verifier_seconds_per_step + trainer_s + sync_s

    gpu_hours_step = (total_gpus * step_wall_s) / 3600.0
    return StepTimingBreakdown(
        name=spec.name,
        architecture=spec.architecture,
        total_gpus=total_gpus,
        rollout_tokens_per_step=rollout_tokens,
        rollout_s=round(rollout_s, 3),
        verifier_s=round(spec.verifier_seconds_per_step, 3),
        trainer_s=round(trainer_s, 3),
        weight_sync_s=round(sync_s, 3),
        step_wall_s=round(step_wall_s, 3),
        rollout_time_share=round(rollout_s / step_wall_s, 4),
        sync_time_share=round(sync_s / step_wall_s, 4),
        gpu_hours_per_step=round(gpu_hours_step, 5),
        gpu_hours_per_1000_steps=round(gpu_hours_step * 1000.0, 2),
        weight_payload_gib=round(payload_bytes / GIB, 3),
    )


def compare_rlvr_economics(scenario: PaybackScenario) -> PaybackVerdict:
    """Compare upfront training cost, monthly error savings and payback across rungs."""
    sft_upfront = scenario.sft_gpu_hours * scenario.gpu_hour_rate_usd
    sft_err_saved = max(0.0, scenario.baseline_error_rate - scenario.sft_error_rate)
    sft_monthly = (
        scenario.monthly_requests * sft_err_saved * scenario.cost_per_error_usd
    )
    sft_payback = sft_upfront / sft_monthly if sft_monthly > 0 else float("inf")

    dpo_inc_upfront = scenario.dpo_gpu_hours * scenario.gpu_hour_rate_usd
    dpo_err_saved = max(0.0, scenario.sft_error_rate - scenario.dpo_error_rate)
    dpo_inc_monthly = (
        scenario.monthly_requests * dpo_err_saved * scenario.cost_per_error_usd
    )
    dpo_payback = (
        dpo_inc_upfront / dpo_inc_monthly if dpo_inc_monthly > 0 else float("inf")
    )

    rlvr_inc_upfront = (
        scenario.rlvr_gpu_hours * scenario.gpu_hour_rate_usd
        + scenario.verifier_eng_hours * scenario.eng_hour_rate_usd
    )
    rlvr_err_saved = max(0.0, scenario.dpo_error_rate - scenario.rlvr_error_rate)
    rlvr_inc_monthly = (
        scenario.monthly_requests * rlvr_err_saved * scenario.cost_per_error_usd
        + scenario.monthly_serving_delta_usd
    )
    rlvr_payback = (
        rlvr_inc_upfront / rlvr_inc_monthly if rlvr_inc_monthly > 0 else float("inf")
    )

    if rlvr_payback <= 6.0 and rlvr_inc_monthly > 0:
        rec = "RUNG_5B_RLVR_GRPO"
    elif dpo_payback <= 6.0 and dpo_inc_monthly > 0:
        rec = "RUNG_5A_SFT_PLUS_DPO"
    elif sft_payback <= 6.0 and sft_monthly > 0:
        rec = "RUNG_4_SFT_ONLY"
    else:
        rec = "HOLD_PROMPT_AND_TOOLING"

    return PaybackVerdict(
        organisation=scenario.organisation,
        workload=scenario.workload,
        sft_upfront_usd=round(sft_upfront, 2),
        sft_monthly_benefit_usd=round(sft_monthly, 2),
        sft_payback_months=round(sft_payback, 2) if math.isfinite(sft_payback) else 999.0,
        dpo_incremental_upfront_usd=round(dpo_inc_upfront, 2),
        dpo_incremental_monthly_benefit_usd=round(dpo_inc_monthly, 2),
        dpo_incremental_payback_months=(
            round(dpo_payback, 2) if math.isfinite(dpo_payback) else 999.0
        ),
        rlvr_incremental_upfront_usd=round(rlvr_inc_upfront, 2),
        rlvr_incremental_monthly_benefit_usd=round(rlvr_inc_monthly, 2),
        rlvr_incremental_payback_months=(
            round(rlvr_payback, 2) if math.isfinite(rlvr_payback) else 999.0
        ),
        recommended_rung=rec,
    )
