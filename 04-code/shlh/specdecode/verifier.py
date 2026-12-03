"""Exact CPU NumPy lossless speculative decoding rejection-sampling verifier.

Implements the Leviathan et al. (2023) / Chen et al. (2023) speculative sampling
algorithm, exact residual resampling, multi-token sequence verification with the
(K+1)-th bonus token, and Monte Carlo convergence diagnostics proving that the
output marginal distribution equals the target distribution p(x) identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _validate_probability_vector(probs: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {arr.shape}")
    if np.any(arr < -1e-12) or np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} contains negative or non-finite values")
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name} must sum to 1.0 (got {total:.8f})")
    return arr / total


def compute_acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Exact single-token acceptance probability beta(p, q) = sum_x min(p(x), q(x)).

    Note: 1 - beta(p, q) equals the total variation distance TVD(p, q).
    """
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes differ: {p_arr.shape} vs {q_arr.shape}")
    return float(np.sum(np.minimum(p_arr, q_arr)))


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance TVD(p, q) = 0.5 * sum_x |p(x) - q(x)|."""
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes differ: {p_arr.shape} vs {q_arr.shape}")
    return float(0.5 * np.sum(np.abs(p_arr - q_arr)))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    """Forward KL divergence D_KL(p || q) in nats, clipping zeros safely."""
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes differ: {p_arr.shape} vs {q_arr.shape}")
    mask = p_arr > 0.0
    q_safe = np.clip(q_arr[mask], eps, 1.0)
    return float(np.sum(p_arr[mask] * np.log(p_arr[mask] / q_safe)))


def compute_residual_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact normalised residual distribution p'(x) = norm(max(0, p(x) - q(x))).

    When p == q everywhere (acceptance rate 1.0), rejection never occurs; we return
    p itself as a well-defined fallback distribution.
    """
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes differ: {p_arr.shape} vs {q_arr.shape}")
    diff = np.maximum(0.0, p_arr - q_arr)
    z = float(diff.sum())
    if z <= 1e-15:
        return p_arr.copy()
    return diff / z


def exact_marginal_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Analytically compute P_spec(x) = P(accept, x) + P(reject) * p'(x).

    Algebraically identical to p(x) up to floating-point precision:
      P(accept, x) = q(x) * min(1, p(x)/q(x)) = min(p(x), q(x))
      P(reject)    = 1 - sum_y min(p(y), q(y)) = sum_y max(0, p(y) - q(y))
      P(reject) * p'(x) = max(0, p(x) - q(x))
      Sum = min(p(x), q(x)) + max(0, p(x) - q(x)) = p(x).
    """
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes differ: {p_arr.shape} vs {q_arr.shape}")
    p_accept_x = np.minimum(p_arr, q_arr)
    p_reject = 1.0 - float(np.sum(p_accept_x))
    if p_reject <= 1e-15:
        return p_accept_x / float(np.sum(p_accept_x))
    residual = compute_residual_distribution(p_arr, q_arr)
    return p_accept_x + p_reject * residual


@dataclass(frozen=True)
class SpeculativeStepResult:
    """Outcome of a single speculative rejection-sampling step."""

    drafted_token: int
    emitted_token: int
    accepted: bool
    acceptance_prob: float


def speculative_sample_single(
    p: np.ndarray,
    q: np.ndarray,
    rng: np.random.Generator,
) -> SpeculativeStepResult:
    """Draw one token from q and accept/resample losslessly against p."""
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    vocab = p_arr.size

    x_draft = int(rng.choice(vocab, p=q_arr))
    q_x = float(q_arr[x_draft])
    p_x = float(p_arr[x_draft])
    a_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)

    if float(rng.random()) < a_prob:
        return SpeculativeStepResult(
            drafted_token=x_draft,
            emitted_token=x_draft,
            accepted=True,
            acceptance_prob=a_prob,
        )

    residual = compute_residual_distribution(p_arr, q_arr)
    x_resampled = int(rng.choice(vocab, p=residual))
    return SpeculativeStepResult(
        drafted_token=x_draft,
        emitted_token=x_resampled,
        accepted=False,
        acceptance_prob=a_prob,
    )


def broken_threshold_sample(
    p: np.ndarray,
    q: np.ndarray,
    rng: np.random.Generator,
    mode: str = "resample_from_p",
) -> SpeculativeStepResult:
    """Deliberately flawed speculative verifier for diagnostic contrast.

    Two classic implementation bugs observed in custom serving engines:
    - 'resample_from_p': rejects correctly with min(1, p/q) but resamples from
      raw p(x) instead of the residual norm(max(0, p - q)). This over-weights
      tokens where q(x) >= p(x) and biases the marginal away from p(x).
    - 'greedy_ratio': accepts whenever p(x) / q(x) >= 0.5 deterministically,
      severely distorting tail probabilities and breaking losslessness.
    """
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    vocab = p_arr.size
    x_draft = int(rng.choice(vocab, p=q_arr))
    q_x = float(q_arr[x_draft])
    p_x = float(p_arr[x_draft])

    if mode == "resample_from_p":
        a_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
        if float(rng.random()) < a_prob:
            return SpeculativeStepResult(x_draft, x_draft, True, a_prob)
        x_bad = int(rng.choice(vocab, p=p_arr))
        return SpeculativeStepResult(x_draft, x_bad, False, a_prob)

    if mode == "greedy_ratio":
        ratio = float("inf") if q_x <= 0.0 else p_x / q_x
        if ratio >= 0.5:
            return SpeculativeStepResult(x_draft, x_draft, True, 1.0)
        x_bad = int(rng.choice(vocab, p=p_arr))
        return SpeculativeStepResult(x_draft, x_bad, False, 0.0)

    raise ValueError(f"Unknown broken mode: {mode}")


@dataclass(frozen=True)
class SequenceVerificationResult:
    """Result of verifying a block of K drafted tokens in one target forward pass."""

    accepted_count: int
    emitted_tokens: tuple[int, ...]
    first_rejection_index: int | None
    used_bonus_token: bool


def verify_draft_sequence(
    draft_tokens: Sequence[int],
    q_dists: Sequence[np.ndarray],
    p_dists: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> SequenceVerificationResult:
    """Verify K drafted tokens against K+1 target distributions in one pass.

    Parameters
    ----------
    draft_tokens:
        Length K sequence of drafted token ids x_1, ..., x_K.
    q_dists:
        Length K sequence of draft distributions q_1, ..., q_K.
    p_dists:
        Length K+1 sequence of target distributions p_1, ..., p_{K+1} produced
        simultaneously by one parallel target forward pass over the K+1 positions.
    rng:
        NumPy random generator.

    Returns
    -------
    SequenceVerificationResult
        Always emits between 1 and K+1 tokens:
        - If rejection occurs at step j (0-indexed), emits x_0..x_{j-1} plus one
          token resampled from residual norm(max(0, p_j - q_j)) (total j+1 tokens).
        - If all K drafted tokens are accepted, emits x_0..x_{K-1} plus a bonus
          token sampled from p_{K} (total K+1 tokens).
    """
    k = len(draft_tokens)
    if len(q_dists) != k:
        raise ValueError(f"Expected {k} draft distributions, got {len(q_dists)}")
    if len(p_dists) != k + 1:
        raise ValueError(f"Expected {k + 1} target distributions, got {len(p_dists)}")

    emitted: list[int] = []
    for idx in range(k):
        p_arr = _validate_probability_vector(p_dists[idx], f"p_dists[{idx}]")
        q_arr = _validate_probability_vector(q_dists[idx], f"q_dists[{idx}]")
        tok = int(draft_tokens[idx])
        if tok < 0 or tok >= p_arr.size:
            raise ValueError(f"Draft token {tok} out of range [0, {p_arr.size})")

        q_x = float(q_arr[tok])
        p_x = float(p_arr[tok])
        a_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)

        if float(rng.random()) < a_prob:
            emitted.append(tok)
        else:
            residual = compute_residual_distribution(p_arr, q_arr)
            resampled = int(rng.choice(p_arr.size, p=residual))
            emitted.append(resampled)
            return SequenceVerificationResult(
                accepted_count=idx,
                emitted_tokens=tuple(emitted),
                first_rejection_index=idx,
                used_bonus_token=False,
            )

    p_bonus = _validate_probability_vector(p_dists[k], f"p_dists[{k}]")
    bonus_tok = int(rng.choice(p_bonus.size, p=p_bonus))
    emitted.append(bonus_tok)
    return SequenceVerificationResult(
        accepted_count=k,
        emitted_tokens=tuple(emitted),
        first_rejection_index=None,
        used_bonus_token=True,
    )


@dataclass(frozen=True)
class DistributionMetrics:
    """Empirical convergence measurements at a given sample size N."""

    n_samples: int
    tvd_lossless: float
    l1_lossless: float
    empirical_acceptance_rate: float
    tvd_broken_resample_p: float
    tvd_broken_greedy_ratio: float


def run_tvd_convergence_experiment(
    p: np.ndarray,
    q: np.ndarray,
    sample_sizes: Sequence[int],
    seed: int = 20261203,
) -> list[DistributionMetrics]:
    """Run vectorised Monte Carlo verification across increasing sample sizes.

    Demonstrates that the lossless verifier's empirical TVD shrinks at O(N^-1/2)
    towards zero, whereas both broken verifiers saturate at non-zero bias floors.
    """
    p_arr = _validate_probability_vector(p, "p")
    q_arr = _validate_probability_vector(q, "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have identical shapes")

    vocab = p_arr.size
    residual = compute_residual_distribution(p_arr, q_arr)
    max_n = int(max(sample_sizes))
    if max_n <= 0:
        raise ValueError("sample_sizes must contain positive integers")

    rng = np.random.default_rng(seed)

    # Vectorised sampling for exact lossless verifier
    draft_draws = rng.choice(vocab, size=max_n, p=q_arr)
    u_draws = rng.random(size=max_n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(q_arr[draft_draws] > 0.0, p_arr[draft_draws] / q_arr[draft_draws], 1.0)
    a_probs = np.minimum(1.0, ratios)
    accepted = u_draws < a_probs
    resamples_exact = rng.choice(vocab, size=max_n, p=residual)
    emitted_exact = np.where(accepted, draft_draws, resamples_exact)

    # Broken verifier 1: resamples from p instead of residual on rejection
    resamples_p = rng.choice(vocab, size=max_n, p=p_arr)
    emitted_broken_p = np.where(accepted, draft_draws, resamples_p)

    # Broken verifier 2: deterministic ratio >= 0.5 acceptance, fallback p
    accepted_greedy = ratios >= 0.5
    emitted_broken_greedy = np.where(accepted_greedy, draft_draws, resamples_p)

    results: list[DistributionMetrics] = []
    for n in sorted(int(s) for s in sample_sizes):
        counts_exact = np.bincount(emitted_exact[:n], minlength=vocab) / float(n)
        counts_bp = np.bincount(emitted_broken_p[:n], minlength=vocab) / float(n)
        counts_bg = np.bincount(emitted_broken_greedy[:n], minlength=vocab) / float(n)

        tvd_exact = float(0.5 * np.sum(np.abs(counts_exact - p_arr)))
        l1_exact = float(np.sum(np.abs(counts_exact - p_arr)))
        acc_rate = float(np.mean(accepted[:n]))
        tvd_bp = float(0.5 * np.sum(np.abs(counts_bp - p_arr)))
        tvd_bg = float(0.5 * np.sum(np.abs(counts_bg - p_arr)))

        results.append(
            DistributionMetrics(
                n_samples=n,
                tvd_lossless=tvd_exact,
                l1_lossless=l1_exact,
                empirical_acceptance_rate=acc_rate,
                tvd_broken_resample_p=tvd_bp,
                tvd_broken_greedy_ratio=tvd_bg,
            )
        )
    return results
