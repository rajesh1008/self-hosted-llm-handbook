"""Hyperparameter discipline: batch budgeting, Cosine & WSD LR schedules, and overfitting.

Provides exact effective-batch-size calculations, Cosine and Warmup-Stable-Decay
(WSD) learning-rate schedules, and deterministic synthetic generalisation-gap
modelling for epoch budgeting and early stopping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BatchBudget:
    """Effective batch size and optimiser-step accounting."""

    micro_batch_size: int
    grad_accum_steps: int
    data_parallel_replicas: int
    seq_len: int
    packing_efficiency: float
    dataset_examples: int
    avg_tokens_per_example: int
    epochs: float
    effective_batch_sequences: int
    effective_batch_tokens: int
    steps_per_epoch: int
    total_optimiser_steps: int
    total_training_tokens: int


def compute_batch_budget(
    micro_batch_size: int,
    grad_accum_steps: int,
    data_parallel_replicas: int,
    seq_len: int,
    dataset_examples: int,
    avg_tokens_per_example: int,
    epochs: float = 3.0,
    packing_efficiency: float = 0.95,
) -> BatchBudget:
    """Compute effective batch size in sequences and tokens, plus exact step counts.

    B_eff_seq = micro_batch_size * grad_accum_steps * data_parallel_replicas
    B_eff_tok = round(B_eff_seq * seq_len * packing_efficiency)
    """
    if micro_batch_size <= 0 or grad_accum_steps <= 0 or data_parallel_replicas <= 0:
        raise ValueError("Batch dimensions must be positive integers")
    if seq_len <= 0 or dataset_examples <= 0 or avg_tokens_per_example <= 0:
        raise ValueError("Sequence length and dataset counts must be positive")
    if not (0.0 < packing_efficiency <= 1.0):
        raise ValueError("packing_efficiency must lie in (0, 1]")
    if epochs <= 0.0:
        raise ValueError("epochs must be positive")

    b_eff_seq = micro_batch_size * grad_accum_steps * data_parallel_replicas
    b_eff_tok = int(round(b_eff_seq * seq_len * packing_efficiency))
    epoch_tokens = dataset_examples * avg_tokens_per_example
    steps_per_epoch = max(1, math.ceil(epoch_tokens / b_eff_tok))
    total_steps = max(1, int(round(steps_per_epoch * epochs)))
    total_tokens = int(round(epoch_tokens * epochs))

    return BatchBudget(
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        data_parallel_replicas=data_parallel_replicas,
        seq_len=seq_len,
        packing_efficiency=packing_efficiency,
        dataset_examples=dataset_examples,
        avg_tokens_per_example=avg_tokens_per_example,
        epochs=epochs,
        effective_batch_sequences=b_eff_seq,
        effective_batch_tokens=b_eff_tok,
        steps_per_epoch=steps_per_epoch,
        total_optimiser_steps=total_steps,
        total_training_tokens=total_tokens,
    )


@dataclass(frozen=True)
class LRPoint:
    step: int
    lr: float
    phase: str


def cosine_lr_schedule(
    total_steps: int,
    peak_lr: float = 2e-4,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> list[LRPoint]:
    """Linear warmup followed by cosine decay to min_lr_ratio * peak_lr."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if peak_lr <= 0.0:
        raise ValueError("peak_lr must be positive")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError("warmup_ratio must lie in [0, 1)")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must lie in [0, 1]")

    warmup_steps = int(round(total_steps * warmup_ratio))
    min_lr = peak_lr * min_lr_ratio
    decay_steps = max(1, total_steps - warmup_steps)
    points: list[LRPoint] = []

    for step in range(total_steps):
        if warmup_steps > 0 and step < warmup_steps:
            lr = peak_lr * (step + 1) / warmup_steps
            phase = "warmup"
        else:
            progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - 1))
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = min_lr + (peak_lr - min_lr) * cos_factor
            phase = "cosine_decay"
        points.append(LRPoint(step=step, lr=lr, phase=phase))
    return points


def wsd_lr_schedule(
    total_steps: int,
    peak_lr: float = 2e-4,
    warmup_ratio: float = 0.05,
    decay_ratio: float = 0.20,
    min_lr_ratio: float = 0.0,
    decay_shape: Literal["1_minus_sqrt", "cosine", "linear"] = "1_minus_sqrt",
) -> list[LRPoint]:
    """Warmup-Stable-Decay (WSD) learning-rate schedule.

    Three phases:
      1. Warmup: linear ramp from 0 to peak_lr over W steps.
      2. Stable: constant peak_lr over S steps (allows resuming/extending runs
         from any stable checkpoint without re-warming).
      3. Decay: rapid anneal over the final D steps using 1 - sqrt(p), cosine,
         or linear decay down to min_lr_ratio * peak_lr.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if peak_lr <= 0.0:
        raise ValueError("peak_lr must be positive")
    if warmup_ratio < 0.0 or decay_ratio < 0.0 or (warmup_ratio + decay_ratio) >= 1.0:
        raise ValueError("warmup_ratio and decay_ratio must be >= 0 and sum to < 1")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must lie in [0, 1]")

    warmup_steps = int(round(total_steps * warmup_ratio))
    decay_steps = max(1, int(round(total_steps * decay_ratio))) if decay_ratio > 0 else 0
    stable_end = total_steps - decay_steps
    min_lr = peak_lr * min_lr_ratio

    points: list[LRPoint] = []
    for step in range(total_steps):
        if warmup_steps > 0 and step < warmup_steps:
            lr = peak_lr * (step + 1) / warmup_steps
            phase = "warmup"
        elif step < stable_end:
            lr = peak_lr
            phase = "stable"
        else:
            p = min(1.0, (step - stable_end + 1) / max(1, decay_steps))
            if decay_shape == "1_minus_sqrt":
                factor = 1.0 - math.sqrt(p)
            elif decay_shape == "cosine":
                factor = 0.5 * (1.0 + math.cos(math.pi * p))
            elif decay_shape == "linear":
                factor = 1.0 - p
            else:
                raise ValueError(f"Unknown decay_shape: {decay_shape}")
            lr = min_lr + (peak_lr - min_lr) * factor
            phase = "decay"
        points.append(LRPoint(step=step, lr=lr, phase=phase))
    return points


@dataclass(frozen=True)
class EarlyStoppingReport:
    """Synthetic epoch-budgeting and early-stopping diagnostics."""

    dataset_size: int
    epochs: list[float]
    train_losses: list[float]
    val_losses: list[float]
    generalisation_gaps: list[float]
    best_epoch: float
    best_val_loss: float
    overfit_onset_epoch: float


def simulate_overfitting_curve(
    dataset_size: int,
    max_epochs: int = 8,
    evals_per_epoch: int = 2,
    patience: int = 2,
) -> EarlyStoppingReport:
    """Analytical synthetic SFT train/val loss trajectory for epoch budgeting.

    Models a domain-adaptation SFT curve where memorisation accelerates once
    examples are repeated beyond ~2-3 epochs on small corpora (e.g., 2,000
    examples) and stays better regularised on larger corpora (e.g., 20,000).
    Explicitly labelled SIMULATED (Tier T0) in chapter prose.
    """
    if dataset_size <= 0 or max_epochs <= 0 or evals_per_epoch <= 0:
        raise ValueError("dataset_size, max_epochs, and evals_per_epoch must be positive")

    # Capacity-to-data ratio governs memorisation pressure
    size_scale = math.sqrt(2000.0 / float(dataset_size))
    epochs: list[float] = []
    train_losses: list[float] = []
    val_losses: list[float] = []
    gaps: list[float] = []

    best_val = float("inf")
    best_ep = 0.0
    bad_evals = 0
    overfit_onset = float(max_epochs)
    onset_found = False

    n_points = max_epochs * evals_per_epoch
    for i in range(1, n_points + 1):
        ep = i / evals_per_epoch
        # Training loss decreases monotonically as model fits/memorises corpus
        t_loss = 0.42 + 1.48 * math.exp(-0.72 * ep) - 0.025 * min(ep, 6.0) * size_scale
        # Generalisation signal improves then saturates; memorisation penalty grows after epoch ~1.5-2.5
        signal = 0.58 + 1.32 * math.exp(-0.85 * ep)
        mem_penalty = 0.048 * size_scale * (max(0.0, ep - 1.5) ** 1.45)
        v_loss = signal + mem_penalty

        epochs.append(round(ep, 2))
        train_losses.append(round(t_loss, 4))
        val_losses.append(round(v_loss, 4))
        gaps.append(round(v_loss - t_loss, 4))

        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_ep = round(ep, 2)
            bad_evals = 0
        else:
            bad_evals += 1
            if not onset_found and bad_evals >= patience:
                overfit_onset = round(ep, 2)
                onset_found = True

    return EarlyStoppingReport(
        dataset_size=dataset_size,
        epochs=epochs,
        train_losses=train_losses,
        val_losses=val_losses,
        generalisation_gaps=gaps,
        best_epoch=best_ep,
        best_val_loss=round(best_val, 4),
        overfit_onset_epoch=overfit_onset,
    )
