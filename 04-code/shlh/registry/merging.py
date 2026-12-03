"""Model-merging algorithms, interference diagnostics, and CPU benchmark suite.

Implements Linear interpolation, Spherical Linear Interpolation (SLERP),
Task Arithmetic, TIES-Merging (Trim, Elect Sign, Disjoint Mean), and DARE
(Drop And REscale, both DARE-Linear and DARE-TIES) in pure NumPy, plus a
deterministic synthetic multi-task & structured-contract evaluation harness
used in Unit 62 (Lab K / Lab O, Tier T0 CPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class MergeDiagnostics:
    """Quantitative diagnostics emitted by a model-merging operation."""

    method: str
    merged_norm: float
    base_norm: float
    delta_norm: float
    relative_delta_norm: float
    sign_conflict_rate: float
    retained_fraction: float
    disjoint_active_fraction: float
    extra: Dict[str, float]


@dataclass(frozen=True)
class TaskVectorPairStats:
    """Pairwise geometry between two task vectors tau_i and tau_j."""

    name_a: str
    name_b: str
    cosine_similarity: float
    sign_agreement_rate: float
    sign_conflict_rate: float
    norm_a: float
    norm_b: float
    overlap_active_fraction: float


def _validate_same_shape(arrays: Sequence[np.ndarray], label: str = "models") -> Tuple[int, ...]:
    if not arrays:
        raise ValueError(f"{label} must be non-empty")
    shape = arrays[0].shape
    for idx, arr in enumerate(arrays[1:], start=1):
        if arr.shape != shape:
            raise ValueError(
                f"Shape mismatch in {label}[{idx}]: expected {shape}, got {arr.shape}"
            )
    return shape


def linear_merge(
    models: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
    normalise: bool = True,
) -> np.ndarray:
    """Compute a weighted linear combination sum_i w_i * theta_i."""
    _validate_same_shape(models, "models")
    n = len(models)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        if len(weights) != n:
            raise ValueError(f"Expected {n} weights, got {len(weights)}")
        w = np.asarray(weights, dtype=np.float64)
        if normalise:
            total = float(np.sum(w))
            if abs(total) < 1e-12:
                raise ValueError("Sum of weights must be non-zero when normalise=True")
            w = w / total
    out = np.zeros_like(models[0], dtype=np.float64)
    for weight, model in zip(w, models):
        out += weight * np.asarray(model, dtype=np.float64)
    return out


def slerp_merge(
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    t: float,
    dot_threshold: float = 0.9995,
    preserve_interpolated_norm: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Spherical Linear Interpolation (SLERP) between two parameter vectors/tensors.

    For unit vectors u_a, u_b separated by angle Omega = arccos(u_a . u_b):
        slerp_unit(t) = [sin((1 - t) * Omega) / sin(Omega)] * u_a
                      + [sin(t * Omega) / sin(Omega)] * u_b

    When |cos(Omega)| > dot_threshold, falls back smoothly to linear interpolation
    to avoid 0/0 division. Optionally rescales by the linearly interpolated norm
    (1 - t) * ||theta_a|| + t * ||theta_b|| (standard in weight-space SLERP so
    radial weight magnitude is preserved across slightly different norms).
    """
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"Interpolation parameter t must lie in [0, 1], got {t}")
    _validate_same_shape([theta_a, theta_b], "slerp inputs")

    a = np.asarray(theta_a, dtype=np.float64).ravel()
    b = np.asarray(theta_b, dtype=np.float64).ravel()
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))

    if norm_a < 1e-12 or norm_b < 1e-12:
        merged_flat = (1.0 - t) * a + t * b
        return merged_flat.reshape(theta_a.shape), {
            "omega_rad": 0.0,
            "omega_deg": 0.0,
            "cos_omega": 1.0,
            "used_lerp_fallback": 1.0,
            "norm_a": norm_a,
            "norm_b": norm_b,
            "merged_norm": float(np.linalg.norm(merged_flat)),
        }

    u_a = a / norm_a
    u_b = b / norm_b
    cos_omega = float(np.clip(np.dot(u_a, u_b), -1.0, 1.0))

    if abs(cos_omega) > dot_threshold:
        unit_interp = (1.0 - t) * u_a + t * u_b
        unit_norm = float(np.linalg.norm(unit_interp))
        if unit_norm > 1e-12:
            unit_interp = unit_interp / unit_norm
        omega = float(np.arccos(abs(cos_omega)))
        used_fallback = 1.0
    else:
        omega = float(np.arccos(cos_omega))
        sin_omega = float(np.sin(omega))
        coeff_a = float(np.sin((1.0 - t) * omega) / sin_omega)
        coeff_b = float(np.sin(t * omega) / sin_omega)
        unit_interp = coeff_a * u_a + coeff_b * u_b
        used_fallback = 0.0

    if preserve_interpolated_norm:
        target_norm = (1.0 - t) * norm_a + t * norm_b
        merged_flat = unit_interp * target_norm
    else:
        # Raw un-normalised Shoemake formula scaled by original vectors
        if used_fallback:
            merged_flat = (1.0 - t) * a + t * b
        else:
            sin_omega = float(np.sin(omega))
            merged_flat = (
                (np.sin((1.0 - t) * omega) / sin_omega) * a
                + (np.sin(t * omega) / sin_omega) * b
            )

    return merged_flat.reshape(theta_a.shape), {
        "omega_rad": omega,
        "omega_deg": float(np.degrees(omega)),
        "cos_omega": cos_omega,
        "used_lerp_fallback": used_fallback,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "merged_norm": float(np.linalg.norm(merged_flat)),
    }


def compute_task_vectors(
    base: np.ndarray, models: Sequence[np.ndarray]
) -> List[np.ndarray]:
    """Compute task vectors tau_i = theta_i - theta_0."""
    _validate_same_shape([base, *models], "base + models")
    base_f = np.asarray(base, dtype=np.float64)
    return [np.asarray(m, dtype=np.float64) - base_f for m in models]


def pairwise_task_vector_diagnostics(
    base: np.ndarray,
    models: Sequence[np.ndarray],
    names: Sequence[str],
    active_eps: float = 1e-6,
) -> List[TaskVectorPairStats]:
    """Measure cosine similarity, sign agreement, and sign conflict across task pairs."""
    if len(models) != len(names):
        raise ValueError("models and names must have equal length")
    taus = compute_task_vectors(base, models)
    results: List[TaskVectorPairStats] = []
    for i in range(len(taus)):
        ti = taus[i].ravel()
        ni = float(np.linalg.norm(ti))
        active_i = np.abs(ti) > active_eps
        for j in range(i + 1, len(taus)):
            tj = taus[j].ravel()
            nj = float(np.linalg.norm(tj))
            active_j = np.abs(tj) > active_eps
            both_active = active_i & active_j
            n_both = int(np.sum(both_active))
            overlap_frac = float(n_both / ti.size)
            if ni < 1e-12 or nj < 1e-12:
                cos_sim = 0.0
            else:
                cos_sim = float(np.dot(ti, tj) / (ni * nj))
            if n_both == 0:
                agree = 0.0
                conflict = 0.0
            else:
                prod = ti[both_active] * tj[both_active]
                agree = float(np.mean(prod > 0.0))
                conflict = float(np.mean(prod < 0.0))
            results.append(
                TaskVectorPairStats(
                    name_a=names[i],
                    name_b=names[j],
                    cosine_similarity=cos_sim,
                    sign_agreement_rate=agree,
                    sign_conflict_rate=conflict,
                    norm_a=ni,
                    norm_b=nj,
                    overlap_active_fraction=overlap_frac,
                )
            )
    return results


def task_arithmetic_merge(
    base: np.ndarray,
    models: Sequence[np.ndarray],
    lambdas: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, MergeDiagnostics]:
    """Task Arithmetic: theta_merged = theta_0 + sum_i lambda_i * (theta_i - theta_0)."""
    taus = compute_task_vectors(base, models)
    n = len(taus)
    if lambdas is None:
        scales = [1.0 / n] * n
    else:
        if len(lambdas) != n:
            raise ValueError(f"Expected {n} lambdas, got {len(lambdas)}")
        scales = [float(x) for x in lambdas]

    base_f = np.asarray(base, dtype=np.float64)
    delta = np.zeros_like(base_f, dtype=np.float64)
    stacked = np.stack([s * t for s, t in zip(scales, taus)], axis=0)
    delta = np.sum(stacked, axis=0)
    merged = base_f + delta

    pos_any = np.any(stacked > 1e-9, axis=0)
    neg_any = np.any(stacked < -1e-9, axis=0)
    active_any = pos_any | neg_any
    conflict_mask = pos_any & neg_any
    sign_conflict_rate = (
        float(np.sum(conflict_mask) / np.sum(active_any))
        if np.any(active_any)
        else 0.0
    )

    base_norm = float(np.linalg.norm(base_f))
    delta_norm = float(np.linalg.norm(delta))
    diag = MergeDiagnostics(
        method="task_arithmetic",
        merged_norm=float(np.linalg.norm(merged)),
        base_norm=base_norm,
        delta_norm=delta_norm,
        relative_delta_norm=delta_norm / base_norm if base_norm > 1e-12 else 0.0,
        sign_conflict_rate=sign_conflict_rate,
        retained_fraction=1.0,
        disjoint_active_fraction=float(np.mean(active_any)),
        extra={"n_models": float(n), "lambda_sum": float(sum(scales))},
    )
    return merged, diag


def _trim_top_k(tau: np.ndarray, density: float) -> np.ndarray:
    """Keep only the top `density` fraction of coordinates by |tau|."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must lie in (0, 1], got {density}")
    if density >= 1.0:
        return tau.copy()
    flat = tau.ravel()
    k = max(1, int(round(density * flat.size)))
    if k >= flat.size:
        return tau.copy()
    abs_flat = np.abs(flat)
    # Partition threshold so exactly the top-k magnitudes survive
    nth_idx = flat.size - k
    thresh = np.partition(abs_flat, nth_idx)[nth_idx]
    mask = abs_flat >= thresh
    # Resolve exact ties deterministically so count <= k if needed
    if int(np.sum(mask)) > k:
        strict = abs_flat > thresh
        ties = np.flatnonzero(abs_flat == thresh)
        need = k - int(np.sum(strict))
        mask = strict.copy()
        if need > 0:
            mask[ties[:need]] = True
    out = np.zeros_like(flat)
    out[mask] = flat[mask]
    return out.reshape(tau.shape)


def ties_merge(
    base: np.ndarray,
    models: Sequence[np.ndarray],
    density: float = 0.20,
    lambdas: Optional[Sequence[float]] = None,
    merge_scale: float = 1.0,
) -> Tuple[np.ndarray, MergeDiagnostics]:
    """TIES-Merging (Yadav et al., NeurIPS 2023): Trim -> Elect Sign -> Disjoint Mean.

    1. Trim: keep top `density` fraction by magnitude per task vector tau_i.
    2. Elect Sign: gamma_p = sign(sum_i w_i * tau_hat_{i,p}) (total-mass sign election).
    3. Disjoint Merge: at each coordinate p, average only non-zero trimmed entries
       whose sign matches gamma_p, then scale by `merge_scale`.
    """
    taus = compute_task_vectors(base, models)
    n = len(taus)
    if lambdas is None:
        weights = [1.0] * n
    else:
        if len(lambdas) != n:
            raise ValueError(f"Expected {n} lambdas, got {len(lambdas)}")
        weights = [float(x) for x in lambdas]

    trimmed = np.stack([w * _trim_top_k(t, density) for w, t in zip(weights, taus)], axis=0)
    nonzero_mask = np.abs(trimmed) > 1e-12
    retained_fraction = float(np.mean(nonzero_mask))

    # Measure sign conflicts among surviving trimmed entries before election
    pos_any = np.any(trimmed > 1e-12, axis=0)
    neg_any = np.any(trimmed < -1e-12, axis=0)
    active_any = pos_any | neg_any
    conflict_mask = pos_any & neg_any
    sign_conflict_rate = (
        float(np.sum(conflict_mask) / np.sum(active_any))
        if np.any(active_any)
        else 0.0
    )

    # Step 2: Elect majority sign by total mass
    elected_sign = np.sign(np.sum(trimmed, axis=0))

    # Step 3: Disjoint mean over entries agreeing with elected sign
    agree_mask = nonzero_mask & (np.sign(trimmed) == elected_sign[np.newaxis, ...])
    agree_count = np.sum(agree_mask, axis=0)
    agree_sum = np.sum(np.where(agree_mask, trimmed, 0.0), axis=0)

    disjoint_delta = np.zeros_like(base, dtype=np.float64)
    has_voters = agree_count > 0
    disjoint_delta[has_voters] = agree_sum[has_voters] / agree_count[has_voters]

    base_f = np.asarray(base, dtype=np.float64)
    final_delta = float(merge_scale) * disjoint_delta
    merged = base_f + final_delta

    base_norm = float(np.linalg.norm(base_f))
    delta_norm = float(np.linalg.norm(final_delta))
    diag = MergeDiagnostics(
        method="ties",
        merged_norm=float(np.linalg.norm(merged)),
        base_norm=base_norm,
        delta_norm=delta_norm,
        relative_delta_norm=delta_norm / base_norm if base_norm > 1e-12 else 0.0,
        sign_conflict_rate=sign_conflict_rate,
        retained_fraction=retained_fraction,
        disjoint_active_fraction=float(np.mean(has_voters)),
        extra={
            "density": float(density),
            "merge_scale": float(merge_scale),
            "mean_voters_when_active": float(np.mean(agree_count[has_voters]))
            if np.any(has_voters)
            else 0.0,
        },
    )
    return merged, diag


def dare_merge(
    base: np.ndarray,
    models: Sequence[np.ndarray],
    drop_rate: float = 0.70,
    lambdas: Optional[Sequence[float]] = None,
    use_ties: bool = True,
    merge_scale: float = 1.0,
    seed: int = 20261203,
) -> Tuple[np.ndarray, MergeDiagnostics]:
    """DARE (Drop And REscale, Yu et al., ICML 2024): sparse unbiased task vectors.

    Each task vector tau_i is masked independently with m_i ~ Bernoulli(1 - p)
    and rescaled by 1 / (1 - p), yielding tau_tilde_i = (m_i * tau_i) / (1 - p).
    In expectation E[tau_tilde_i] = tau_i, while coordinate variance increases
    by Var(m_i / (1 - p)) = p / (1 - p).
    """
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate p must lie in [0, 1), got {drop_rate}")
    taus = compute_task_vectors(base, models)
    n = len(taus)
    keep_prob = 1.0 - float(drop_rate)
    rng = np.random.default_rng(seed)

    rescaled_models: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    base_f = np.asarray(base, dtype=np.float64)
    for tau in taus:
        mask = rng.random(tau.shape) < keep_prob
        masks.append(mask)
        tau_tilde = np.where(mask, tau / keep_prob, 0.0)
        rescaled_models.append(base_f + tau_tilde)

    empirical_keep = float(np.mean([np.mean(m) for m in masks]))
    empirical_drop = 1.0 - empirical_keep
    if n >= 2:
        empirical_overlap = float(np.mean(masks[0] & masks[1]))
    else:
        empirical_overlap = empirical_keep
    theoretical_overlap = keep_prob ** 2 if n >= 2 else keep_prob
    variance_factor = float(drop_rate / keep_prob)

    if use_ties:
        merged, base_diag = ties_merge(
            base=base_f,
            models=rescaled_models,
            density=1.0,
            lambdas=lambdas,
            merge_scale=merge_scale,
        )
        method_name = "dare_ties"
    else:
        scales = lambdas if lambdas is not None else [merge_scale / n] * n
        merged, base_diag = task_arithmetic_merge(
            base=base_f,
            models=rescaled_models,
            lambdas=scales,
        )
        method_name = "dare_linear"

    extra = dict(base_diag.extra)
    extra.update(
        {
            "drop_rate": float(drop_rate),
            "empirical_drop_rate": empirical_drop,
            "theoretical_variance_factor": variance_factor,
            "theoretical_pair_overlap": theoretical_overlap,
            "empirical_pair_overlap": empirical_overlap,
        }
    )
    diag = MergeDiagnostics(
        method=method_name,
        merged_norm=base_diag.merged_norm,
        base_norm=base_diag.base_norm,
        delta_norm=base_diag.delta_norm,
        relative_delta_norm=base_diag.relative_delta_norm,
        sign_conflict_rate=base_diag.sign_conflict_rate,
        retained_fraction=empirical_keep,
        disjoint_active_fraction=base_diag.disjoint_active_fraction,
        extra=extra,
    )
    return merged, diag


@dataclass(frozen=True)
class BenchmarkScore:
    """Evaluation scores for one model across Saffron's three synthetic tasks."""

    label: str
    tax_triage_acc: float
    invoice_extract_acc: float
    policy_qa_acc: float
    strict_json_contract_rate: float
    compatible_pair_mean_acc: float
    all_three_mean_acc: float


class SyntheticMergeBenchmark:
    """Deterministic Tier T0 CPU benchmark modelling multi-task weight merging.

    Models a redundant, high-dimensional weight tensor W (shape 256 x 256 =
    65,536 parameters) matching the class-aligned redundant geometry of real
    Transformer representations:
    - Subspace 0 (rows 0..79): tax_triage (4 statutory queues x 20 redundant rows)
    - Subspace 1 (rows 80..159): invoice_extract (4 schema classes x 20 rows)
    - Subspace 2 (rows 160..223): policy_qa (4 policy domains x 16 rows)
    - Shared output-contract subspace (rows 224..255): controls strict JSON-only
      emission versus conversational Markdown prose.

    Because each class readout aggregates across redundant neurons and d=256
    input coordinates, DARE's signal-to-noise ratio scales as
    sqrt(d_eff * (1 - p) / p): DARE-TIES retains strong accuracy across the
    operating band p in [0.40, 0.75] while cutting pairwise overlap to (1 - p)^2,
    then degrades sharply as p -> 0.95+ where variance p / (1 - p) explodes.
    Meanwhile, merging conversational `policy_qa` into strict-JSON specialists
    causes severe JSON contract collapse even under TIES and DARE-TIES.
    """

    def __init__(self, dim: int = 256, n_eval: int = 400, seed: int = 20270315) -> None:
        self.dim = dim
        self.n_eval = n_eval
        self.seed = seed
        rng = np.random.default_rng(seed)

        # Base pretrained weight matrix theta_0 (realistic norm >> delta norm)
        self.theta_base = rng.normal(0.0, 0.08, size=(dim, dim))

        self.n_classes = 4
        r_tax = int(dim * 80 / 256)
        r_inv = int(dim * 160 / 256)
        r_pol = int(dim * 224 / 256)
        self._sl_tax = slice(0, r_tax)
        self._sl_inv = slice(r_tax, r_inv)
        self._sl_pol = slice(r_inv, r_pol)
        self._sl_json = slice(r_pol, dim)

        n_tax = r_tax
        n_inv = r_inv - r_tax
        n_pol = r_pol - r_inv
        n_json = dim - r_pol

        # Block-structured class readout projections (each class averages a bank of redundant rows)
        self._proj_tax = self._make_block_proj(n_tax)
        self._proj_inv = self._make_block_proj(n_inv)
        self._proj_pol = self._make_block_proj(n_pol)

        # Orthonormal-ish class prototypes in R^dim for each task
        self._proto_tax = self._make_prototypes(rng)
        self._proto_inv = self._make_prototypes(rng)
        self._proto_pol = self._make_prototypes(rng)

        # Shared JSON-contract direction in the contract subspace
        json_vec = rng.normal(0.0, 1.0, size=(n_json, dim))
        self._json_dir = json_vec / np.linalg.norm(json_vec)

        # Ideal redundant task deltas aligning each class bank with its prototype
        self._ideal_tax = self._make_ideal_delta(self._proj_tax, self._proto_tax, scale=0.45)
        self._ideal_inv = self._make_ideal_delta(self._proj_inv, self._proto_inv, scale=0.45)
        self._ideal_pol = self._make_ideal_delta(self._proj_pol, self._proto_pol, scale=0.48)

        # Construct fine-tuned specialist checkpoints with realistic cross-task sign interference
        self.theta_tax = self._build_specialist(
            rng,
            signal_slice=self._sl_tax,
            signal_delta=self._ideal_tax,
            json_strength=+2.2,
            interference_slice=self._sl_inv,
            interference_base=-0.42 * self._ideal_inv,
        )
        self.theta_inv = self._build_specialist(
            rng,
            signal_slice=self._sl_inv,
            signal_delta=self._ideal_inv,
            json_strength=+2.1,
            interference_slice=self._sl_tax,
            interference_base=-0.42 * self._ideal_tax,
        )
        self.theta_pol = self._build_specialist(
            rng,
            signal_slice=self._sl_pol,
            signal_delta=self._ideal_pol,
            json_strength=-4.5,  # Conversational prose directly opposes strict JSON!
            interference_slice=self._sl_tax,
            interference_base=-0.45 * self._ideal_tax,
        )

        # Pre-generate deterministic evaluation datasets per task
        self._eval_tax = self._make_eval_set(rng, self._proto_tax)
        self._eval_inv = self._make_eval_set(rng, self._proto_inv)
        self._eval_pol = self._make_eval_set(rng, self._proto_pol)
        self._eval_json_noise = rng.normal(0.0, 0.55, size=n_eval)

    def _make_block_proj(self, n_rows: int) -> np.ndarray:
        proj = np.zeros((n_rows, self.n_classes), dtype=np.float64)
        per_cls = n_rows // self.n_classes
        for c in range(self.n_classes):
            proj[c * per_cls : (c + 1) * per_cls, c] = 1.0 / per_cls
        return proj

    def _make_prototypes(self, rng: np.random.Generator) -> np.ndarray:
        raw = rng.normal(0.0, 1.0, size=(self.n_classes, self.dim))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / norms

    def _make_ideal_delta(
        self, proj: np.ndarray, protos: np.ndarray, scale: float
    ) -> np.ndarray:
        # Each row belonging to class c aligns with prototype[c]
        # proj has entries 1/per_cls, so (proj > 0) maps each row to its class prototype
        assign = (proj > 0).astype(np.float64)
        return scale * (assign @ protos)

    def _build_specialist(
        self,
        rng: np.random.Generator,
        signal_slice: slice,
        signal_delta: np.ndarray,
        json_strength: float,
        interference_slice: slice,
        interference_base: np.ndarray,
    ) -> np.ndarray:
        # Small dense SGD drift across all coordinates + strong sparse task signal
        delta = rng.normal(0.0, 0.008, size=(self.dim, self.dim))
        delta[signal_slice, :] = signal_delta + rng.normal(0.0, 0.005, size=signal_delta.shape)
        delta[interference_slice, :] += interference_base
        n_json = self._json_dir.shape[0]
        delta[self._sl_json, :] = json_strength * self._json_dir + rng.normal(
            0.0, 0.005, size=(n_json, self.dim)
        )
        return self.theta_base + delta

    def _make_eval_set(
        self,
        rng: np.random.Generator,
        protos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        labels = rng.integers(0, self.n_classes, size=self.n_eval)
        # Class prototype embedding + realistic isotropic feature noise
        x = 1.0 * protos[labels] + rng.normal(0.0, 0.22, size=(self.n_eval, self.dim))
        return x, labels

    def _score_task(
        self,
        theta: np.ndarray,
        row_slice: slice,
        proj: np.ndarray,
        eval_tuple: Tuple[np.ndarray, np.ndarray],
    ) -> float:
        x, labels = eval_tuple
        # Evaluate merged model directly (base prior + task delta)
        w_sub = theta[row_slice, :]
        # Compare weight-space alignment + realistic base background interference
        logits = (x @ w_sub.T) @ proj
        preds = np.argmax(logits, axis=1)
        return float(np.mean(preds == labels))

    def evaluate(self, theta: np.ndarray, label: str) -> BenchmarkScore:
        tax_acc = self._score_task(theta, self._sl_tax, self._proj_tax, self._eval_tax)
        inv_acc = self._score_task(theta, self._sl_inv, self._proj_inv, self._eval_inv)
        pol_acc = self._score_task(theta, self._sl_pol, self._proj_pol, self._eval_pol)

        contract_delta = (theta - self.theta_base)[self._sl_json, :]
        alignment = float(np.sum(contract_delta * self._json_dir))
        margin = 0.25 + alignment + self._eval_json_noise
        json_rate = float(np.mean(margin > 0.0))

        return BenchmarkScore(
            label=label,
            tax_triage_acc=tax_acc,
            invoice_extract_acc=inv_acc,
            policy_qa_acc=pol_acc,
            strict_json_contract_rate=json_rate,
            compatible_pair_mean_acc=0.5 * (tax_acc + inv_acc),
            all_three_mean_acc=(tax_acc + inv_acc + pol_acc) / 3.0,
        )
