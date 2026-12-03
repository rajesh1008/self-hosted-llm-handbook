"""Error-decomposition diagnostics and analytical LoRA forgetting bounds.

Separates golden-set failures into mutually exclusive root-cause buckets so
engineering teams climb Framework 8 (The Specialisation Ladder) on evidence
rather than intuition. Also provides exact LoRA trainable-parameter arithmetic
(distinguishing decimal MB/GB from binary MiB/GiB and bits from bytes) and a
transparent analytical model of catastrophic forgetting risk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Dict, Mapping, Sequence, Tuple


class ErrorCategory(str, Enum):
    """Mutually exclusive root-cause taxonomy for golden-set failures."""

    RETRIEVAL_MISS = "retrieval_miss"
    CONTEXT_ASSEMBLY = "context_assembly"
    FORMAT_SCHEMA = "format_schema"
    STYLE_POLICY = "style_policy"
    REASONING_SHORTCUT = "reasoning_shortcut"
    PARAMETRIC_KNOWLEDGE = "parametric_knowledge"
    IRREDUCIBLE_AMBIGUITY = "irreducible_ambiguity"


# Maps each failure mode to the lowest specialisation rung designed to fix it.
CATEGORY_PRIMARY_RUNG: Dict[ErrorCategory, int] = {
    ErrorCategory.CONTEXT_ASSEMBLY: 2,
    ErrorCategory.RETRIEVAL_MISS: 3,
    ErrorCategory.FORMAT_SCHEMA: 4,
    ErrorCategory.STYLE_POLICY: 4,
    ErrorCategory.REASONING_SHORTCUT: 5,
    ErrorCategory.PARAMETRIC_KNOWLEDGE: 7,
    ErrorCategory.IRREDUCIBLE_AMBIGUITY: 0,
}

# Normal z-quantiles for common two-sided confidence levels (standard library only).
_Z_TABLE: Dict[float, float] = {
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


def wilson_interval(
    successes: int, total: int, confidence: float = 0.95
) -> Tuple[float, float]:
    """Return the two-sided Wilson score confidence interval (low, high) in [0, 1]."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must lie in [0, {total}]")
    if confidence not in _Z_TABLE:
        raise ValueError(
            f"Unsupported confidence {confidence}; choose from {sorted(_Z_TABLE)}"
        )

    z = _Z_TABLE[confidence]
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - margin)
    hi = 1.0 if successes == total else min(1.0, centre + margin)
    return (lo, hi)


@dataclass(frozen=True)
class CategoryShare:
    """Single root-cause bucket proportion and Wilson interval."""

    category: str
    count: int
    share: float
    ci_low: float
    ci_high: float
    primary_rung: int


@dataclass(frozen=True)
class ErrorDecompositionReport:
    """Structured diagnostic summary over a sample of golden-set failures."""

    total_failures: int
    total_eval_cases: int
    overall_error_rate: float
    confidence: float
    shares: Dict[str, CategoryShare]
    dominant_category: str
    dominant_share: float
    rag_context_share: float
    sft_dpo_share: float
    cpt_share: float
    irreducible_share: float
    recommended_diagnostic_focus: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def decompose_errors(
    counts: Mapping[ErrorCategory | str, int],
    total_eval_cases: int,
    confidence: float = 0.95,
) -> ErrorDecompositionReport:
    """Decompose mutually exclusive failure counts into rung-aligned shares.

    Parameters
    ----------
    counts:
        Mapping from ``ErrorCategory`` (or its string value) to non-negative integer counts.
    total_eval_cases:
        Total number of golden-set examples evaluated to yield these failures.
    confidence:
        Two-sided Wilson confidence level (0.90, 0.95, or 0.99).
    """
    if total_eval_cases <= 0:
        raise ValueError("total_eval_cases must be positive")

    normalised: Dict[ErrorCategory, int] = {cat: 0 for cat in ErrorCategory}
    for raw_key, value in counts.items():
        if value < 0:
            raise ValueError(f"Negative error count for {raw_key}: {value}")
        cat = (
            raw_key
            if isinstance(raw_key, ErrorCategory)
            else ErrorCategory(str(raw_key))
        )
        normalised[cat] += int(value)

    total_failures = sum(normalised.values())
    if total_failures <= 0:
        raise ValueError("counts must contain at least one failure")
    if total_failures > total_eval_cases:
        raise ValueError(
            f"total_failures ({total_failures}) cannot exceed total_eval_cases ({total_eval_cases})"
        )

    shares: Dict[str, CategoryShare] = {}
    for cat in ErrorCategory:
        cnt = normalised[cat]
        lo, hi = wilson_interval(cnt, total_failures, confidence=confidence)
        shares[cat.value] = CategoryShare(
            category=cat.value,
            count=cnt,
            share=cnt / total_failures,
            ci_low=lo,
            ci_high=hi,
            primary_rung=CATEGORY_PRIMARY_RUNG[cat],
        )

    dominant_cat = max(ErrorCategory, key=lambda c: normalised[c])
    dominant_share = normalised[dominant_cat] / total_failures

    rag_context_share = (
        normalised[ErrorCategory.RETRIEVAL_MISS]
        + normalised[ErrorCategory.CONTEXT_ASSEMBLY]
    ) / total_failures
    sft_dpo_share = (
        normalised[ErrorCategory.FORMAT_SCHEMA]
        + normalised[ErrorCategory.STYLE_POLICY]
        + normalised[ErrorCategory.REASONING_SHORTCUT]
    ) / total_failures
    cpt_share = normalised[ErrorCategory.PARAMETRIC_KNOWLEDGE] / total_failures
    irreducible_share = (
        normalised[ErrorCategory.IRREDUCIBLE_AMBIGUITY] / total_failures
    )

    if rag_context_share >= 0.40:
        focus = (
            "Retrieval and context assembly dominate (>= 40% of failures): "
            "repair chunking, hybrid retrieval, reranking, and prompt assembly "
            "(Rungs 2–3) before considering weight updates."
        )
    elif cpt_share >= 0.35:
        focus = (
            "Out-of-distribution domain vocabulary/syntax dominates (>= 35%): "
            "evaluate Rung 7 continued pretraining only if RAG glossary injection fails."
        )
    elif sft_dpo_share >= 0.50:
        focus = (
            "Formatting, style/policy, and reasoning shortcuts dominate (>= 50%): "
            "workload is an architectural candidate for Rung 4 (LoRA SFT) or "
            "Rung 5 (DPO/GRPO), subject to capability, governance, and ROI gates."
        )
    elif irreducible_share >= 0.40:
        focus = (
            "Irreducible source ambiguity or label noise dominates (>= 40%): "
            "fix upstream data quality and labelling rubric before model work."
        )
    else:
        focus = (
            "Mixed failure profile with no single dominant mode: iterate at "
            "Rungs 1–3 on the largest slice and re-measure on the golden set."
        )

    return ErrorDecompositionReport(
        total_failures=total_failures,
        total_eval_cases=total_eval_cases,
        overall_error_rate=total_failures / total_eval_cases,
        confidence=confidence,
        shares=shares,
        dominant_category=dominant_cat.value,
        dominant_share=dominant_share,
        rag_context_share=rag_context_share,
        sft_dpo_share=sft_dpo_share,
        cpt_share=cpt_share,
        irreducible_share=irreducible_share,
        recommended_diagnostic_focus=focus,
    )


@dataclass(frozen=True)
class LoRAParameterBudget:
    """Exact trainable-parameter and storage arithmetic for a LoRA adapter."""

    base_params: int
    trainable_params: int
    trainable_fraction: float
    rank: int
    num_layers: int
    target_projections: int
    bf16_bytes: int
    bf16_mib: float
    bf16_mb: float
    adamw_fp32_state_mib: float


def lora_parameter_budget(
    base_params_billions: float,
    num_layers: int,
    d_model: int,
    rank: int,
    target_modules: Sequence[Tuple[int, int]] | None = None,
    d_ff: int | None = None,
    kv_ratio: float = 0.25,
) -> LoRAParameterBudget:
    """Compute exact LoRA trainable parameter count and adapter storage size.

    Each adapted linear projection W in R^{d_out x d_in} adds
    A in R^{r x d_in} and B in R^{d_out x r}, totalling r * (d_in + d_out)
    trainable parameters per layer.

    If ``target_modules`` is omitted, defaults to all 7 standard transformer
    projections per layer (Q, K, V, O in GQA attention + Gate, Up, Down in SwiGLU MLP).
    Distinguishes binary MiB (2^20 bytes) from decimal MB (10^6 bytes).
    """
    if base_params_billions <= 0 or num_layers <= 0 or d_model <= 0 or rank <= 0:
        raise ValueError("Model dimensions, layers, and LoRA rank must be positive")
    if not (0.0 < kv_ratio <= 1.0):
        raise ValueError("kv_ratio must lie in (0, 1]")

    if target_modules is None:
        d_kv = int(round(d_model * kv_ratio))
        ff = int(d_ff) if d_ff is not None else int(round(d_model * 3.5))
        # (d_in, d_out) for Q, K, V, O, Gate, Up, Down
        projections: Tuple[Tuple[int, int], ...] = (
            (d_model, d_model),  # Q
            (d_model, d_kv),  # K
            (d_model, d_kv),  # V
            (d_model, d_model),  # O
            (d_model, ff),  # Gate
            (d_model, ff),  # Up
            (ff, d_model),  # Down
        )
    else:
        projections = tuple(target_modules)
        if not projections:
            raise ValueError("target_modules cannot be empty")

    params_per_layer = sum(rank * (d_in + d_out) for d_in, d_out in projections)
    trainable_params = params_per_layer * num_layers
    base_params = int(round(base_params_billions * 1_000_000_000))
    trainable_fraction = trainable_params / base_params

    # BF16 storage = 2 bytes per parameter (16 bits / 8 bits per byte).
    bf16_bytes = trainable_params * 2
    bf16_mib = bf16_bytes / (1024.0 * 1024.0)
    bf16_mb = bf16_bytes / 1_000_000.0

    # AdamW FP32 master weights (4 B) + first moment m (4 B) + second moment v (4 B) + grad (4 B) = 16 B/param.
    adamw_fp32_state_mib = (trainable_params * 16) / (1024.0 * 1024.0)

    return LoRAParameterBudget(
        base_params=base_params,
        trainable_params=trainable_params,
        trainable_fraction=trainable_fraction,
        rank=rank,
        num_layers=num_layers,
        target_projections=len(projections),
        bf16_bytes=bf16_bytes,
        bf16_mib=bf16_mib,
        bf16_mb=bf16_mb,
        adamw_fp32_state_mib=adamw_fp32_state_mib,
    )


@dataclass(frozen=True)
class ForgettingEstimate:
    """Analytical/simulated catastrophic-forgetting planning bound (Tier T0)."""

    trainable_fraction: float
    adapter_bf16_mib: float
    effective_update_pressure: float
    predicted_anchor_drop_pp: float
    predicted_anchor_accuracy: float
    passes_regression_gate: bool
    risk_band: str
    status: str = "SIMULATED (Tier T0 analytical planning model)"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_catastrophic_forgetting(
    budget: LoRAParameterBudget,
    epochs: float,
    learning_rate: float,
    replay_ratio: float = 0.0,
    anchor_baseline_acc: float = 0.86,
    max_allowed_drop_pp: float = 1.5,
) -> ForgettingEstimate:
    """Compute a monotonic analytical planning bound for general-anchor forgetting.

    This is a transparent Tier T0 planning model (not a live GPU measurement)
    capturing three empirical regularities from Biderman et al. (2024, 'LoRA
    Learns Less and Forgets Less'):
      1. Forgetting increases with trainable parameter fraction rho (via sqrt(rho))
         and cumulative gradient-step pressure (epochs * learning_rate / 1e-4).
      2. Mixing general-domain replay examples (replay_ratio in [0, 0.5]) dampens
         drift on the anchor benchmark exponentially.
      3. Full fine-tuning (rho = 1.0) incurs markedly steeper anchor drift than
         low-rank adaptation (rho ~ 0.002 to 0.015) at the same learning schedule.
    """
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    if not (0.0 <= replay_ratio <= 0.5):
        raise ValueError("replay_ratio must lie in [0.0, 0.5]")
    if not (0.0 < anchor_baseline_acc <= 1.0):
        raise ValueError("anchor_baseline_acc must lie in (0, 1]")

    rho = max(budget.trainable_fraction, 1e-6)
    lr_scale = learning_rate / 1.0e-4
    # Dimensionless update pressure scaled around a typical LoRA SFT run (rho~0.005, 3 epochs, lr=1e-4).
    raw_pressure = math.sqrt(rho / 0.005) * (epochs / 3.0) * math.pow(lr_scale, 0.75)
    replay_damping = math.exp(-3.5 * replay_ratio)
    effective_pressure = raw_pressure * replay_damping

    # Saturating analytical drop curve in percentage points (max 25 pp drop).
    drop_pp = 25.0 * (1.0 - math.exp(-0.045 * effective_pressure))
    predicted_acc = max(0.0, anchor_baseline_acc - (drop_pp / 100.0))
    passes = drop_pp <= max_allowed_drop_pp

    if drop_pp <= 1.0:
        band = "low"
    elif drop_pp <= 2.5:
        band = "moderate"
    else:
        band = "high"

    return ForgettingEstimate(
        trainable_fraction=budget.trainable_fraction,
        adapter_bf16_mib=budget.bf16_mib,
        effective_update_pressure=effective_pressure,
        predicted_anchor_drop_pp=drop_pp,
        predicted_anchor_accuracy=predicted_acc,
        passes_regression_gate=passes,
        risk_band=band,
    )
