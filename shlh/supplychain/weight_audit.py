"""Model-weight layer fingerprinting, backdoor-edit anomaly screening, and LoRA provenance checks."""

from __future__ import annotations

import hashlib
import math
import random
import struct
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LayerFingerprint:
    """Deterministic statistical fingerprint of a single weight tensor."""

    layer_name: str
    element_count: int
    sha256: str
    l2_norm: float
    mean_abs: float
    max_abs: float
    outlier_ratio: float  # max_abs / (rms + eps)


@dataclass(frozen=True)
class WeightDriftReport:
    """Comparison of candidate model layers against trusted upstream reference fingerprints."""

    layers_compared: int
    mean_relative_l2_drift: float
    max_relative_l2_drift: float
    drift_concentration_ratio: float  # max_drift / (median_drift + eps)
    flagged_layers: tuple[str, ...]
    classification: str  # IDENTICAL, UNIFORM_QUANTISATION_DRIFT, CONCENTRATED_LAYER_ANOMALY


@dataclass(frozen=True)
class LoRAAuditResult:
    """Structural and magnitude audit of a LoRA adapter before merging or deployment."""

    adapter_id: str
    passed: bool
    rank: int
    scaling_factor: float
    adapter_param_fraction_pct: float
    relative_delta_norm: float
    unapproved_modules: tuple[str, ...]
    reasons: tuple[str, ...]


def compute_layer_fingerprint(layer_name: str, weights: list[float]) -> LayerFingerprint:
    """Compute SHA-256 and numerical norms for a flat list of float weights."""
    if not weights:
        raise ValueError(f"Layer {layer_name!r} has empty weight tensor")
    raw = struct.pack(f"<{len(weights)}f", *weights)
    digest = hashlib.sha256(raw).hexdigest()
    sq_sum = sum(w * w for w in weights)
    l2 = math.sqrt(sq_sum)
    rms = math.sqrt(sq_sum / len(weights))
    mean_abs = sum(abs(w) for w in weights) / len(weights)
    max_abs = max(abs(w) for w in weights)
    outlier_ratio = max_abs / (rms + 1e-12)
    return LayerFingerprint(
        layer_name=layer_name,
        element_count=len(weights),
        sha256=digest,
        l2_norm=round(l2, 6),
        mean_abs=round(mean_abs, 6),
        max_abs=round(max_abs, 6),
        outlier_ratio=round(outlier_ratio, 4),
    )


def compare_weight_fingerprints(
    base_layers: dict[str, list[float]],
    candidate_layers: dict[str, list[float]],
    concentration_threshold: float = 4.0,
    absolute_drift_threshold: float = 0.05,
) -> WeightDriftReport:
    """Distinguish bit-identical weights, uniform quantisation noise, and surgical layer edits.

    Uniform post-training quantisation (e.g., BF16 -> FP8/INT4) perturbs every layer by
    a similar relative L2 ratio (low concentration ratio ~1.0-1.8). Surgical weight-space
    backdoor edits (e.g., rank-1 MLP down-projection editing) concentrate a large relative
    L2 delta into 1-2 target layers, producing a sharp concentration ratio spike.
    """
    shared = sorted(set(base_layers.keys()) & set(candidate_layers.keys()))
    if not shared:
        raise ValueError("No overlapping layer names between base and candidate")

    drifts: dict[str, float] = {}
    for name in shared:
        b = base_layers[name]
        c = candidate_layers[name]
        if len(b) != len(c):
            raise ValueError(f"Shape mismatch on layer {name!r}: {len(b)} vs {len(c)}")
        base_l2 = math.sqrt(sum(x * x for x in b))
        diff_l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(b, c)))
        drifts[name] = diff_l2 / (base_l2 + 1e-12)

    vals = sorted(drifts.values())
    mean_drift = sum(vals) / len(vals)
    max_drift = vals[-1]
    mid = len(vals) // 2
    median_drift = vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
    conc_ratio = max_drift / (median_drift + 1e-9) if max_drift > 1e-9 else 1.0

    flagged = tuple(
        name
        for name in shared
        if drifts[name] >= absolute_drift_threshold
        and (drifts[name] / (median_drift + 1e-9)) >= concentration_threshold
    )

    if max_drift < 1e-9:
        classification = "IDENTICAL"
    elif flagged:
        classification = "CONCENTRATED_LAYER_ANOMALY"
    else:
        classification = "UNIFORM_QUANTISATION_DRIFT"

    return WeightDriftReport(
        layers_compared=len(shared),
        mean_relative_l2_drift=round(mean_drift, 6),
        max_relative_l2_drift=round(max_drift, 6),
        drift_concentration_ratio=round(conc_ratio, 3),
        flagged_layers=flagged,
        classification=classification,
    )


def simulate_weight_poisoning_detection(seed: int = 20261201) -> dict[str, Any]:
    """Run deterministic T0 simulation comparing clean quantisation vs surgical layer backdoor edit."""
    rng = random.Random(seed)
    n_layers = 16
    n_weights = 256
    base: dict[str, list[float]] = {}
    quantised: dict[str, list[float]] = {}
    tampered: dict[str, list[float]] = {}

    for i in range(n_layers):
        name = f"model.layers.{i:02d}.mlp.down_proj.weight"
        w = [rng.gauss(0.0, 0.04) for _ in range(n_weights)]
        base[name] = w
        # Uniform ~1.2% relative L2 quantisation perturbation (FP8-like rounding noise)
        quantised[name] = [x + rng.gauss(0.0, 0.00048) for x in w]
        # Tampered model has same uniform noise PLUS a surgical rank-1 backdoor edit on layer 11
        if i == 11:
            tampered[name] = [
                x + rng.gauss(0.0, 0.00048) + (0.011 if j % 4 == 0 else -0.004)
                for j, x in enumerate(w)
            ]
        else:
            tampered[name] = list(quantised[name])

    rep_ident = compare_weight_fingerprints(base, base)
    rep_quant = compare_weight_fingerprints(base, quantised)
    rep_tamper = compare_weight_fingerprints(base, tampered)

    return {
        "identical_check": {
            "classification": rep_ident.classification,
            "mean_relative_l2_drift": rep_ident.mean_relative_l2_drift,
            "max_relative_l2_drift": rep_ident.max_relative_l2_drift,
            "drift_concentration_ratio": rep_ident.drift_concentration_ratio,
            "flagged_layers": list(rep_ident.flagged_layers),
        },
        "uniform_quantisation_check": {
            "classification": rep_quant.classification,
            "mean_relative_l2_drift": rep_quant.mean_relative_l2_drift,
            "max_relative_l2_drift": rep_quant.max_relative_l2_drift,
            "drift_concentration_ratio": rep_quant.drift_concentration_ratio,
            "flagged_layers": list(rep_quant.flagged_layers),
        },
        "surgical_backdoor_check": {
            "classification": rep_tamper.classification,
            "mean_relative_l2_drift": rep_tamper.mean_relative_l2_drift,
            "max_relative_l2_drift": rep_tamper.max_relative_l2_drift,
            "drift_concentration_ratio": rep_tamper.drift_concentration_ratio,
            "flagged_layers": list(rep_tamper.flagged_layers),
        },
    }


def audit_lora_adapter(
    adapter_id: str,
    rank: int,
    alpha: float,
    d_model: int,
    n_layers: int,
    target_modules: tuple[str, ...],
    base_model_params: int,
    relative_delta_norm: float,
    approved_modules: frozenset[str] = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}),
    max_rank: int = 64,
    max_relative_delta_norm: float = 0.12,
) -> LoRAAuditResult:
    """Audit a LoRA adapter's parameter budget, target modules, and Frobenius delta ratio."""
    if rank <= 0 or d_model <= 0 or n_layers <= 0 or base_model_params <= 0:
        raise ValueError("rank, d_model, n_layers, and base_model_params must be positive")
    scaling = round(alpha / rank, 4)
    # Approximate parameter count for square projections (2 * d_model * r per targeted module per layer)
    adapter_params = len(target_modules) * n_layers * (2 * d_model * rank)
    frac_pct = round(100.0 * adapter_params / base_model_params, 4)
    unapproved = tuple(sorted(m for m in target_modules if m not in approved_modules))

    reasons: list[str] = []
    if rank > max_rank:
        reasons.append(f"Adapter rank {rank} exceeds policy ceiling {max_rank}")
    if unapproved:
        reasons.append(f"Unapproved target modules detected: {', '.join(unapproved)}")
    if relative_delta_norm > max_relative_delta_norm:
        reasons.append(
            f"Relative weight delta norm {relative_delta_norm:.4f} exceeds cap {max_relative_delta_norm:.4f} (possible unreviewed full-drift or backdoor merge)"
        )

    return LoRAAuditResult(
        adapter_id=adapter_id,
        passed=len(reasons) == 0,
        rank=rank,
        scaling_factor=scaling,
        adapter_param_fraction_pct=frac_pct,
        relative_delta_norm=round(relative_delta_norm, 4),
        unapproved_modules=unapproved,
        reasons=tuple(reasons),
    )
