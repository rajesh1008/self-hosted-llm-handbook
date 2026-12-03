"""Reproducible fine-tuning config/YAML generators and pre-launch validators
for MLX-LoRA (Path A) and Hugging Face TRL/PEFT, Unsloth, Axolotl, and LLaMA-Factory (Path B).

Catches costly configuration defects (EOS==PAD masking bugs, packing cross-document
attention leakage, FP16 QLoRA underflow, unified-memory/VRAM overflow, spot-preemption
checkpoint gaps, and air-gap egress violations) deterministically before launch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import yaml

from shlh.finetuneops.comparator import (
    HardwareSpec,
    ModelSpec,
    TrainingJobSpec,
    estimate_training_memory,
)


@dataclass(frozen=True)
class ValidationFinding:
    """Single pre-launch static check finding."""

    code: str
    severity: str  # "ERROR", "WARN", "INFO"
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class TrainingLaunchConfig:
    """Framework-agnostic launch contract validated before generating recipes."""

    framework: str  # "mlx_lora", "trl_peft", "unsloth", "axolotl", "llama_factory"
    base_model_id: str
    dataset_path: str
    output_dir: str
    job: TrainingJobSpec
    hardware: HardwareSpec
    learning_rate: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    precision: str = "bf16"  # "bf16", "fp16", "fp32"
    eos_token: str = "<|im_end|>"
    pad_token: str = "<|endoftext|>"
    chat_template_name: str = "chatml"
    dataset_format: str = "messages"  # "messages", "prompt_completion", "text"
    completion_only_loss: bool = True
    seed: int = 20270115
    save_steps: int = 100
    eval_steps: int = 100
    checkpoint_sync_uri: Optional[str] = None  # e.g. s3://saffron-ft-eu/runs/...
    is_spot_instance: bool = False
    air_gapped: bool = False
    hf_hub_offline: bool = False
    wandb_mode: str = "offline"  # "offline", "disabled", "online"
    mlflow_tracking_uri: Optional[str] = "file:./mlruns"
    resume_from_checkpoint: Optional[str] = "auto"


def validate_jsonl_dataset(
    records: List[Dict[str, Any]],
    max_seq_len: int = 2048,
    approx_chars_per_token: float = 3.5,
) -> Dict[str, Any]:
    """Deterministically validate a chat/instruction JSONL dataset and compute its SHA-256."""
    errors: List[str] = []
    warnings: List[str] = []
    truncated_count = 0
    empty_assistant_count = 0
    canonical_lines: List[str] = []
    token_estimates: List[int] = []

    if not records:
        errors.append("Dataset contains zero records.")

    for idx, rec in enumerate(records):
        if "messages" in rec:
            msgs = rec["messages"]
            if not isinstance(msgs, list) or len(msgs) < 2:
                errors.append(f"Row {idx}: 'messages' must be a list of at least 2 turns.")
                continue
            roles = [m.get("role") for m in msgs if isinstance(m, dict)]
            if "assistant" not in roles:
                errors.append(f"Row {idx}: missing 'assistant' turn in messages.")
            last_asst = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
            if last_asst and not str(last_asst[-1].get("content", "")).strip():
                empty_assistant_count += 1
                errors.append(f"Row {idx}: final assistant content is empty.")
            total_chars = sum(len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict))
        elif "prompt" in rec and "completion" in rec:
            if not str(rec["completion"]).strip():
                empty_assistant_count += 1
                errors.append(f"Row {idx}: 'completion' is empty.")
            total_chars = len(str(rec["prompt"])) + len(str(rec["completion"]))
        else:
            errors.append(f"Row {idx}: unsupported schema (expected 'messages' or 'prompt'+'completion').")
            continue

        est_toks = int(round(total_chars / approx_chars_per_token)) + 24
        token_estimates.append(est_toks)
        if est_toks > max_seq_len:
            truncated_count += 1

        canonical_lines.append(json.dumps(rec, sort_keys=True, ensure_ascii=False))

    if truncated_count > 0:
        pct = 100.0 * truncated_count / max(1, len(records))
        warnings.append(
            f"{truncated_count}/{len(records)} rows ({pct:.1f}%) exceed max_seq_len={max_seq_len} "
            "estimated tokens and risk truncating the assistant JSON closing brace and EOS token."
        )

    digest = hashlib.sha256("\n".join(canonical_lines).encode("utf-8")).hexdigest()
    return {
        "valid": len(errors) == 0,
        "num_records": len(records),
        "dataset_sha256": digest,
        "truncated_risk_count": truncated_count,
        "empty_assistant_count": empty_assistant_count,
        "max_estimated_tokens": max(token_estimates) if token_estimates else 0,
        "mean_estimated_tokens": round(sum(token_estimates) / len(token_estimates), 1)
        if token_estimates
        else 0.0,
        "errors": errors,
        "warnings": warnings,
    }


def validate_training_config(cfg: TrainingLaunchConfig) -> List[ValidationFinding]:
    """Run static pre-launch audit catching memory, template, EOS, packing, spot, and egress bugs."""
    findings: List[ValidationFinding] = []
    job = cfg.job
    hw = cfg.hardware

    # 1. Memory overflow check against hardware ceiling
    mem = estimate_training_memory(job, hw)
    usable = hw.usable_training_gib
    if mem.total_gib > usable:
        findings.append(
            ValidationFinding(
                code="MEM_OVERFLOW",
                severity="ERROR",
                message=(
                    f"Estimated peak memory {mem.total_gib:.2f} GiB ({mem.total_gb:.2f} GB) exceeds "
                    f"{hw.name} safe ceiling {usable:.2f} GiB by {mem.total_gib - usable:.2f} GiB."
                ),
                remediation=(
                    "Enable --grad-checkpoint, cut micro_batch_size to 1, reduce --num-layers (MLX), "
                    "switch to 4-bit QLoRA, or enable fused Triton cross-entropy."
                ),
            )
        )
    elif mem.total_gib > usable * 0.90:
        findings.append(
            ValidationFinding(
                code="MEM_TIGHT_HEADROOM",
                severity="WARN",
                message=(
                    f"Estimated peak memory {mem.total_gib:.2f} GiB uses "
                    f"{100.0 * mem.total_gib / usable:.1f}% of {usable:.2f} GiB ceiling; allocator "
                    "fragmentation or long outlier rows may trigger OOM or macOS swap."
                ),
                remediation="Keep at least 10% headroom or set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
            )
        )

    # 2. EOS == PAD token trap (silently masks EOS loss -> infinite generation!)
    if cfg.eos_token == cfg.pad_token:
        findings.append(
            ValidationFinding(
                code="EOS_EQUALS_PAD",
                severity="ERROR",
                message=(
                    f"pad_token ({cfg.pad_token!r}) equals eos_token ({cfg.eos_token!r}). "
                    "Standard collators mask pad_token_id to -100 in labels, which also masks the "
                    "stop token and teaches the fine-tuned model never to emit EOS."
                ),
                remediation=(
                    "Assign a distinct pad_token (e.g. <|endoftext|> or <|finetune_right_pad_id|>) "
                    "separate from the chat turn-end eos_token."
                ),
            )
        )

    # 3. Sample packing without FlashAttention-2 (cross-document attention contamination)
    if job.packing and hw.family == "nvidia_gpu" and not job.use_flash_attn_2:
        findings.append(
            ValidationFinding(
                code="PACKING_NO_FLASH_ATTN",
                severity="ERROR",
                message=(
                    "Sample packing is enabled on GPU without FlashAttention-2 varlen boundaries. "
                    "Tokens from adjacent packed invoices will attend across document boundaries."
                ),
                remediation="Set attn_implementation='flash_attention_2' (or disable packing).",
            )
        )

    # 4. FP16 with 4-bit QLoRA on modern GPU (underflow / NaN gradients)
    if cfg.precision == "fp16" and job.base_quant_bits == 4 and hw.family == "nvidia_gpu":
        findings.append(
            ValidationFinding(
                code="FP16_QLORA_INSTABILITY",
                severity="ERROR",
                message=(
                    "FP16 compute dtype with 4-bit QLoRA suffers dynamic-range underflow and NaN "
                    "gradient spikes on Ada/Hopper GPUs."
                ),
                remediation="Set bnb_4bit_compute_dtype='bfloat16' and bf16=True.",
            )
        )

    # 5. Learning-rate sanity for LoRA / QLoRA
    if cfg.learning_rate > 5e-4:
        findings.append(
            ValidationFinding(
                code="LR_TOO_HIGH",
                severity="ERROR",
                message=(
                    f"Learning rate {cfg.learning_rate:.1e} exceeds safe LoRA ceiling (5e-4); "
                    "risks catastrophic forgetting and schema-format collapse."
                ),
                remediation="Use 1e-4 to 2e-4 with cosine decay and 5% warmup for 4-bit QLoRA.",
            )
        )
    elif cfg.learning_rate < 2e-5:
        findings.append(
            ValidationFinding(
                code="LR_VERY_LOW_LORA",
                severity="WARN",
                message=(
                    f"Learning rate {cfg.learning_rate:.1e} is typical of full-weight fine-tuning, "
                    "not LoRA adapters; convergence over 3 epochs may underfit."
                ),
                remediation="Raise LoRA learning rate to ~1e-4–2e-4 (5x–10x higher than full FT).",
            )
        )

    # 6. LoRA alpha/rank scaling sanity
    ratio = job.lora_alpha / job.lora_rank
    if ratio < 0.5 or ratio > 4.0:
        findings.append(
            ValidationFinding(
                code="LORA_ALPHA_RATIO",
                severity="WARN",
                message=(
                    f"LoRA scaling ratio alpha/r = {job.lora_alpha}/{job.lora_rank} = {ratio:.2f} "
                    "is outside the conventional [1.0, 2.0] band."
                ),
                remediation="Set lora_alpha = 2 * lora_rank (or enable rsLoRA scaling).",
            )
        )

    # 7. Spot preemption checkpoint safety
    if cfg.is_spot_instance:
        if not cfg.checkpoint_sync_uri:
            findings.append(
                ValidationFinding(
                    code="SPOT_NO_REMOTE_SYNC",
                    severity="ERROR",
                    message=(
                        "Spot instance run has no remote checkpoint_sync_uri; local NVMe checkpoints "
                        "are destroyed on preemption."
                    ),
                    remediation="Sync checkpoints asynchronously to S3/GCS/R2 or a persistent volume.",
                )
            )
        if cfg.save_steps > max(1, job.optimizer_steps // 4):
            findings.append(
                ValidationFinding(
                    code="SPOT_SPARSE_CHECKPOINTS",
                    severity="WARN",
                    message=(
                        f"save_steps={cfg.save_steps} saves fewer than 4 checkpoints over "
                        f"{job.optimizer_steps} total steps; preemption risks losing >25% of work."
                    ),
                    remediation="Set save_steps so checkpoints land every 10–15 minutes (~25–50 steps).",
                )
            )

    # 8. Air-gap / sovereignty egress checks
    if cfg.air_gapped:
        if cfg.wandb_mode == "online":
            findings.append(
                ValidationFinding(
                    code="AIRGAP_WANDB_ONLINE",
                    severity="ERROR",
                    message="wandb_mode='online' violates air-gap / zero-egress policy.",
                    remediation="Set WANDB_MODE=offline or disabled and log to local MLflow file store.",
                )
            )
        if not cfg.hf_hub_offline:
            findings.append(
                ValidationFinding(
                    code="AIRGAP_HF_ONLINE",
                    severity="ERROR",
                    message="HF_HUB_OFFLINE is not enabled for an air-gapped run.",
                    remediation="Export HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 and pin local paths.",
                )
            )

    # 9. Framework/hardware mismatch
    if cfg.framework == "mlx_lora" and hw.family != "apple_silicon":
        findings.append(
            ValidationFinding(
                code="FRAMEWORK_HW_MISMATCH",
                severity="ERROR",
                message="mlx_lora requires Apple Silicon unified memory, not an NVIDIA GPU.",
                remediation="Use trl_peft, unsloth, axolotl, or llama_factory on CUDA GPUs.",
            )
        )
    if cfg.framework in {"trl_peft", "unsloth", "axolotl", "llama_factory"} and hw.family != "nvidia_gpu":
        findings.append(
            ValidationFinding(
                code="FRAMEWORK_HW_MISMATCH",
                severity="ERROR",
                message=f"{cfg.framework} CUDA recipe selected for non-NVIDIA hardware ({hw.name}).",
                remediation="Use mlx_lora for Apple Silicon or select an NVIDIA GPU.",
            )
        )

    return findings


def generate_mlx_lora_yaml(cfg: TrainingLaunchConfig) -> Tuple[str, str]:
    """Generate reproducible mlx_lm.lora YAML config and exact CLI command."""
    job = cfg.job
    iters = job.optimizer_steps
    payload = {
        "model": cfg.base_model_id,
        "train": True,
        "fine_tune_type": "lora",
        "data": cfg.dataset_path,
        "seed": cfg.seed,
        "num_layers": job.effective_adapted_layers,
        "batch_size": job.micro_batch_size,
        "grad_accumulation_steps": job.grad_accum_steps,
        "iters": iters,
        "val_batches": 25,
        "learning_rate": cfg.learning_rate,
        "steps_per_report": 10,
        "steps_per_eval": cfg.eval_steps,
        "save_every": cfg.save_steps,
        "adapter_path": cfg.output_dir,
        "max_seq_length": job.max_seq_len,
        "grad_checkpoint": job.grad_checkpointing,
        "mask_prompt": cfg.completion_only_loss,
        "lora_parameters": {
            "rank": job.lora_rank,
            # MLX applies `scale` directly without dividing by rank; PEFT uses alpha / r.
            "scale": round(job.lora_alpha / job.lora_rank, 4),
            "dropout": 0.05,
        },
        "lr_schedule": {
            "name": "cosine_decay",
            "warmup": max(1, int(round(iters * cfg.warmup_ratio))),
            "warmup_init": 1e-7,
            "arguments": [cfg.learning_rate, iters, 1e-6],
        },
    }
    yaml_text = yaml.safe_dump(payload, sort_keys=False)
    cli_cmd = (
        f"mlx_lm.lora --config {cfg.output_dir}/lora_config.yaml"
        + ("  # HF_HUB_OFFLINE=1" if cfg.hf_hub_offline else "")
    )
    return yaml_text, cli_cmd


def generate_trl_peft_recipe(cfg: TrainingLaunchConfig) -> Dict[str, Any]:
    """Generate reproducible TRL SFTTrainer + PEFT (+ optional Unsloth) configuration dict."""
    job = cfg.job
    target_modules = (
        ["q_proj", "k_proj", "v_proj", "o_proj"]
        if job.target_scope == "attn_only"
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    return {
        "framework": cfg.framework,
        "base_model_id": cfg.base_model_id,
        "env": {
            "HF_HUB_OFFLINE": "1" if cfg.hf_hub_offline else "0",
            "WANDB_MODE": cfg.wandb_mode,
            "MLFLOW_TRACKING_URI": cfg.mlflow_tracking_uri or "",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "quantization_config": {
            "load_in_4bit": job.base_quant_bits == 4,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": job.double_quant,
            "bnb_4bit_compute_dtype": "bfloat16" if cfg.precision == "bf16" else cfg.precision,
        },
        "lora_config": {
            "r": job.lora_rank,
            "lora_alpha": job.lora_alpha,
            "lora_dropout": 0.0 if cfg.framework == "unsloth" else 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": target_modules,
        },
        "sft_config": {
            "output_dir": cfg.output_dir,
            "num_train_epochs": job.epochs,
            "per_device_train_batch_size": job.micro_batch_size,
            "gradient_accumulation_steps": job.grad_accum_steps,
            "learning_rate": cfg.learning_rate,
            "lr_scheduler_type": cfg.lr_scheduler,
            "warmup_ratio": cfg.warmup_ratio,
            "max_length": job.max_seq_len,
            "packing": job.packing,
            "assistant_only_loss": cfg.completion_only_loss,
            "bf16": cfg.precision == "bf16",
            "fp16": cfg.precision == "fp16",
            "gradient_checkpointing": job.grad_checkpointing,
            "optim": "paged_adamw_8bit" if job.optimizer == "adamw_8bit" else "adamw_torch_fused",
            "attn_implementation": "flash_attention_2" if job.use_flash_attn_2 else "sdpa",
            "use_liger_kernel": job.use_fused_ce and cfg.framework != "unsloth",
            "save_strategy": "steps",
            "save_steps": cfg.save_steps,
            "save_total_limit": 3,
            "eval_strategy": "steps",
            "eval_steps": cfg.eval_steps,
            "seed": cfg.seed,
            "resume_from_checkpoint": cfg.resume_from_checkpoint,
            "report_to": ["mlflow"] if cfg.air_gapped else ["wandb", "mlflow"],
        },
        "tokenizer_tokens": {
            "eos_token": cfg.eos_token,
            "pad_token": cfg.pad_token,
            "chat_template": cfg.chat_template_name,
        },
    }


def generate_axolotl_yaml(cfg: TrainingLaunchConfig) -> str:
    """Generate reproducible Axolotl YAML recipe for single-GPU QLoRA/LoRA."""
    job = cfg.job
    payload = {
        "base_model": cfg.base_model_id,
        "load_in_4bit": job.base_quant_bits == 4,
        "adapter": "qlora" if job.base_quant_bits == 4 else "lora",
        "lora_r": job.lora_rank,
        "lora_alpha": job.lora_alpha,
        "lora_dropout": 0.05,
        "lora_target_linear": job.target_scope == "all_linear",
        "sequence_len": job.max_seq_len,
        "sample_packing": job.packing,
        "pad_to_sequence_len": not job.packing,
        "flash_attention": job.use_flash_attn_2,
        "plugins": ["axolotl.integrations.liger.LigerPlugin"] if job.use_fused_ce else [],
        "liger_fused_linear_cross_entropy": job.use_fused_ce,
        "gradient_checkpointing": job.grad_checkpointing,
        "micro_batch_size": job.micro_batch_size,
        "gradient_accumulation_steps": job.grad_accum_steps,
        "num_epochs": job.epochs,
        "optimizer": "paged_adamw_8bit" if job.optimizer == "adamw_8bit" else "adamw_torch_fused",
        "lr_scheduler": cfg.lr_scheduler,
        "learning_rate": cfg.learning_rate,
        "warmup_ratio": cfg.warmup_ratio,
        "bf16": "auto" if cfg.precision == "bf16" else False,
        "fp16": cfg.precision == "fp16",
        "save_steps": cfg.save_steps,
        "eval_steps": cfg.eval_steps,
        "auto_resume_from_checkpoints": True,
        "output_dir": cfg.output_dir,
        "datasets": [{"path": cfg.dataset_path, "type": "chat_template"}],
        "special_tokens": {"pad_token": cfg.pad_token, "eos_token": cfg.eos_token},
        "seed": cfg.seed,
    }
    return yaml.safe_dump(payload, sort_keys=False)


def generate_llama_factory_yaml(cfg: TrainingLaunchConfig) -> str:
    """Generate reproducible LLaMA-Factory YAML recipe for single-GPU SFT."""
    job = cfg.job
    payload = {
        "model_name_or_path": cfg.base_model_id,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "lora_rank": job.lora_rank,
        "lora_alpha": job.lora_alpha,
        "lora_target": "all" if job.target_scope == "all_linear" else "q_proj,k_proj,v_proj,o_proj",
        "quantization_bit": 4 if job.base_quant_bits == 4 else None,
        "quantization_method": "bitsandbytes" if job.base_quant_bits == 4 else None,
        "dataset": cfg.dataset_path,
        "template": cfg.chat_template_name,
        "cutoff_len": job.max_seq_len,
        "packing": job.packing,
        "flash_attn": "fa2" if job.use_flash_attn_2 else "auto",
        "enable_liger_kernel": job.use_fused_ce,
        "per_device_train_batch_size": job.micro_batch_size,
        "gradient_accumulation_steps": job.grad_accum_steps,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": float(job.epochs),
        "lr_scheduler_type": cfg.lr_scheduler,
        "warmup_ratio": cfg.warmup_ratio,
        "bf16": cfg.precision == "bf16",
        "save_steps": cfg.save_steps,
        "eval_steps": cfg.eval_steps,
        "output_dir": cfg.output_dir,
        "report_to": "none" if cfg.air_gapped else "mlflow",
        "seed": cfg.seed,
    }
    cleaned = {k: v for k, v in payload.items() if v is not None}
    return yaml.safe_dump(cleaned, sort_keys=False)


def config_fingerprint(payload: Any) -> str:
    """Deterministic 16-hex-char SHA-256 fingerprint for any serialisable config."""
    text = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
