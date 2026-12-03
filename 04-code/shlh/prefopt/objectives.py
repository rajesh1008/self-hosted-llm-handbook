"""Exact CPU NumPy implementations of preference-optimisation objectives and simulators.

Implements:
- Bradley-Terry reward model loss & gradient
- DPO (Rafailov et al., 2023) with optional NLL anchor & cDPO label smoothing
- SimPO (Meng et al., 2024): reference-free length-normalised margin
- IPO (Azar et al., 2024): squared margin objective preventing deterministic overfitting
- ORPO (Hong et al., 2024): monolithic SFT + odds-ratio penalty (reference-free)
- KTO (Ethayarajh et al., 2024): Kahneman-Tversky prospect-theory loss over unpaired feedback
- Controlled softmax policy simulator verifying implicit reward margin separation,
  likelihood displacement under high chosen/rejected representational overlap,
  verbosity bias under unnormalised log-probabilities, and KTO class-imbalance calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where(
        arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -500.0, 500.0))),
        np.exp(np.clip(arr, -500.0, 500.0)) / (1.0 + np.exp(np.clip(arr, -500.0, 500.0))),
    )


def log_sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x)) = -softplus(-x)."""
    arr = np.asarray(x, dtype=np.float64)
    return -np.logaddexp(0.0, -arr)


@dataclass(frozen=True)
class PreferencePairBatch:
    """Sequence-level log-probabilities and token lengths for paired preference examples.

    All log-probabilities are summed across completion tokens (nats):
    log_pi_w[i] = sum_{t=1}^{len_w[i]} log pi_theta(y_{w,i,t} | x_i, y_{w,i,<t}).
    """

    log_pi_w: np.ndarray
    log_pi_l: np.ndarray
    log_ref_w: np.ndarray
    log_ref_l: np.ndarray
    len_w: np.ndarray
    len_l: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.log_pi_w)
        if n == 0:
            raise ValueError("PreferencePairBatch must contain at least one pair.")
        for name, arr in (
            ("log_pi_l", self.log_pi_l),
            ("log_ref_w", self.log_ref_w),
            ("log_ref_l", self.log_ref_l),
            ("len_w", self.len_w),
            ("len_l", self.len_l),
        ):
            if len(arr) != n:
                raise ValueError(f"Mismatched batch length for {name}: {len(arr)} != {n}")
        if np.any(self.len_w <= 0) or np.any(self.len_l <= 0):
            raise ValueError("Completion token lengths must be strictly positive.")
        if np.any(self.log_pi_w > 1e-9) or np.any(self.log_pi_l > 1e-9):
            raise ValueError("Log-probabilities must be <= 0.")


@dataclass(frozen=True)
class UnpairedFeedbackBatch:
    """Sequence-level log-probabilities and binary desirability labels for KTO."""

    log_pi: np.ndarray
    log_ref: np.ndarray
    desirable: np.ndarray  # boolean array: True = thumbs-up (y+), False = thumbs-down (y-)
    lengths: np.ndarray
    kl_reference: float  # estimated z_0 = E[KL(pi_theta || pi_ref)] >= 0

    def __post_init__(self) -> None:
        n = len(self.log_pi)
        if n == 0:
            raise ValueError("UnpairedFeedbackBatch must contain at least one sample.")
        if len(self.log_ref) != n or len(self.desirable) != n or len(self.lengths) != n:
            raise ValueError("All arrays in UnpairedFeedbackBatch must share the same length.")
        if np.any(self.lengths <= 0):
            raise ValueError("Lengths must be strictly positive.")
        if self.kl_reference < 0.0:
            raise ValueError("Estimated KL divergence z_0 must be non-negative.")


@dataclass(frozen=True)
class LossAndGrad:
    """Scalar batch loss, per-example gradients w.r.t. sequence log-probs, and diagnostics."""

    loss: float
    grad_log_pi_w: np.ndarray
    grad_log_pi_l: np.ndarray
    implicit_margin: np.ndarray
    reward_accuracy: float
    mean_weight: float
    extra: Dict[str, float]


def bradley_terry_loss_and_grad(
    r_w: np.ndarray,
    r_l: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact Bradley-Terry pairwise preference loss and gradients w.r.t. rewards.

    L_BT = -mean(log sigma(r_w - r_l))
    dL/dr_w = -(1/N) * sigma(r_l - r_w)
    dL/dr_l = +(1/N) * sigma(r_l - r_w)
    """
    rw = np.asarray(r_w, dtype=np.float64)
    rl = np.asarray(r_l, dtype=np.float64)
    if rw.shape != rl.shape or rw.size == 0:
        raise ValueError("r_w and r_l must be non-empty arrays of identical shape.")
    margin = rw - rl
    loss = float(-np.mean(log_sigmoid(margin)))
    err_weight = sigmoid(-margin)
    n = float(rw.size)
    grad_w = -err_weight / n
    grad_l = err_weight / n
    acc = float(np.mean(margin > 0.0))
    return loss, grad_w, grad_l, acc


def dpo_loss_and_grad(
    batch: PreferencePairBatch,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    sft_anchor_alpha: float = 0.0,
    normalize_sft_anchor: bool = True,
) -> LossAndGrad:
    """Exact DPO (and cDPO / DPO+NLL) loss and analytic gradients w.r.t. log_pi_w, log_pi_l.

    Implicit reward: r_hat(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x)).
    Margin: h = r_hat(x, y_w) - r_hat(x, y_l).
    Standard DPO (epsilon = 0):
        L = -E[log sigma(h)]
        dL/d(log pi_w) = -(beta / N) * sigma(-h)
        dL/d(log pi_l) = +(beta / N) * sigma(-h)
    Conservative DPO (cDPO, 0 < epsilon < 0.5):
        L = -E[(1 - epsilon) log sigma(h) + epsilon log sigma(-h)]
    Optional SFT NLL anchor suppresses likelihood displacement:
      - normalize_sft_anchor=True:  + alpha * mean(-log pi_w / len_w)
      - normalize_sft_anchor=False: + alpha * mean(-log pi_w)  (matched to summed DPO scale)
    """
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive.")
    if not (0.0 <= label_smoothing < 0.5):
        raise ValueError("label_smoothing (epsilon) must be in [0, 0.5).")
    if sft_anchor_alpha < 0.0:
        raise ValueError("sft_anchor_alpha must be non-negative.")

    log_ratio_w = batch.log_pi_w - batch.log_ref_w
    log_ratio_l = batch.log_pi_l - batch.log_ref_l
    r_w = beta * log_ratio_w
    r_l = beta * log_ratio_l
    h = r_w - r_l

    eps = label_smoothing
    per_ex_dpo = -(1.0 - eps) * log_sigmoid(h) - eps * log_sigmoid(-h)
    # d/dh [-(1-eps) log sigma(h) - eps log sigma(-h)] = -(1-eps)*sigma(-h) + eps*sigma(h)
    # = -(sigma(-h) - eps)
    dloss_dh = -(sigmoid(-h) - eps)

    n = float(len(h))
    grad_w = (beta / n) * dloss_dh
    grad_l = -(beta / n) * dloss_dh

    sft_loss = 0.0
    if sft_anchor_alpha > 0.0:
        if normalize_sft_anchor:
            per_ex_sft = -batch.log_pi_w / batch.len_w
            sft_loss = float(np.mean(per_ex_sft))
            grad_w = grad_w - (sft_anchor_alpha / n) / batch.len_w
        else:
            per_ex_sft = -batch.log_pi_w
            sft_loss = float(np.mean(per_ex_sft))
            grad_w = grad_w - (sft_anchor_alpha / n)

    total_loss = float(np.mean(per_ex_dpo)) + sft_anchor_alpha * sft_loss
    return LossAndGrad(
        loss=total_loss,
        grad_log_pi_w=grad_w,
        grad_log_pi_l=grad_l,
        implicit_margin=h,
        reward_accuracy=float(np.mean(h > 0.0)),
        mean_weight=float(np.mean(sigmoid(-h))),
        extra={
            "mean_r_w": float(np.mean(r_w)),
            "mean_r_l": float(np.mean(r_l)),
            "mean_log_ratio_w": float(np.mean(log_ratio_w)),
            "mean_log_ratio_l": float(np.mean(log_ratio_l)),
            "sft_anchor_loss": sft_loss,
        },
    )


def simpo_loss_and_grad(
    batch: PreferencePairBatch,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> LossAndGrad:
    """Exact SimPO (Meng et al., 2024) reference-free length-normalised margin loss & gradients.

    r_SimPO(x, y) = (beta / |y|) * log pi_theta(y|x)
    Margin: m = r_SimPO(x, y_w) - r_SimPO(x, y_l) - gamma
    L_SimPO = -mean(log sigma(m))
    dL/d(log pi_w) = -(1/N) * (beta / |y_w|) * sigma(-m)
    dL/d(log pi_l) = +(1/N) * (beta / |y_l|) * sigma(-m)
    Notice log_ref_w and log_ref_l are never accessed.
    """
    if beta <= 0.0:
        raise ValueError("SimPO beta must be strictly positive.")
    if gamma < 0.0:
        raise ValueError("SimPO target margin gamma must be non-negative.")

    r_w = (beta / batch.len_w) * batch.log_pi_w
    r_l = (beta / batch.len_l) * batch.log_pi_l
    raw_margin = r_w - r_l
    shifted_margin = raw_margin - gamma

    loss = float(-np.mean(log_sigmoid(shifted_margin)))
    w = sigmoid(-shifted_margin)
    n = float(len(shifted_margin))
    grad_w = -(w / n) * (beta / batch.len_w)
    grad_l = +(w / n) * (beta / batch.len_l)

    return LossAndGrad(
        loss=loss,
        grad_log_pi_w=grad_w,
        grad_log_pi_l=grad_l,
        implicit_margin=raw_margin,
        reward_accuracy=float(np.mean(raw_margin > 0.0)),
        mean_weight=float(np.mean(w)),
        extra={
            "mean_r_w": float(np.mean(r_w)),
            "mean_r_l": float(np.mean(r_l)),
            "margin_pass_rate": float(np.mean(shifted_margin > 0.0)),
            "target_gamma": float(gamma),
        },
    )


def ipo_loss_and_grad(
    batch: PreferencePairBatch,
    tau: float = 0.1,
) -> LossAndGrad:
    """Exact IPO (Azar et al., 2024) squared-margin loss and analytic gradients.

    Let delta = (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                - (log pi_theta(y_l|x) - log pi_ref(y_l|x)).
    Target log-ratio gap: target = 1 / (2 * tau).
    L_IPO = mean((delta - target)^2).
    dL/d(log pi_w) = +(2/N) * (delta - target)
    dL/d(log pi_l) = -(2/N) * (delta - target)
    Once delta reaches 1/(2*tau), the gradient vanishes (and reverses if delta overshoots),
    preventing unbounded divergence on deterministic preference pairs.
    """
    if tau <= 0.0:
        raise ValueError("IPO regularisation parameter tau must be strictly positive.")

    log_ratio_w = batch.log_pi_w - batch.log_ref_w
    log_ratio_l = batch.log_pi_l - batch.log_ref_l
    delta = log_ratio_w - log_ratio_l
    target = 1.0 / (2.0 * tau)
    residual = delta - target

    loss = float(np.mean(residual ** 2))
    n = float(len(delta))
    grad_w = (2.0 / n) * residual
    grad_l = -(2.0 / n) * residual

    return LossAndGrad(
        loss=loss,
        grad_log_pi_w=grad_w,
        grad_log_pi_l=grad_l,
        implicit_margin=delta,
        reward_accuracy=float(np.mean(delta > 0.0)),
        mean_weight=float(np.mean(np.abs(residual))),
        extra={
            "target_margin": float(target),
            "mean_delta": float(np.mean(delta)),
            "mean_abs_residual": float(np.mean(np.abs(residual))),
        },
    )


def orpo_loss_and_grad(
    batch: PreferencePairBatch,
    lam: float = 0.1,
    eps: float = 1e-12,
) -> LossAndGrad:
    """Exact ORPO (Hong et al., 2024) monolithic SFT + odds-ratio loss and gradients.

    Per-token mean log-prob: ell_bar(y) = log pi_theta(y|x) / |y| <= 0.
    Geometric-mean token probability: P(y) = exp(ell_bar(y)) in (0, 1).
    Log-odds: log_odds(y) = ell_bar(y) - log(1 - P(y)).
    Log odds ratio: log_OR = log_odds(y_w) - log_odds(y_l).
    L_ORPO = mean( -ell_bar(y_w) - lam * log sigma(log_OR) ).

    Exact derivative of log_odds(y) w.r.t. ell_bar(y):
        d/d(ell_bar) [ell_bar - log(1 - exp(ell_bar))] = 1 + exp(ell_bar)/(1 - exp(ell_bar))
                                                        = 1 / (1 - P(y)).
    Chain rule gives exact gradient w.r.t. sequence log-probs log_pi_w and log_pi_l.
    """
    if lam < 0.0:
        raise ValueError("ORPO lambda must be non-negative.")

    ell_w = batch.log_pi_w / batch.len_w
    ell_l = batch.log_pi_l / batch.len_l

    # Clamp exp(ell) strictly below 1 - eps for numerical stability
    p_w = np.clip(np.exp(ell_w), eps, 1.0 - eps)
    p_l = np.clip(np.exp(ell_l), eps, 1.0 - eps)

    # log(1 - P) computed stably via log1p(-P)
    log_odds_w = ell_w - np.log1p(-p_w)
    log_odds_l = ell_l - np.log1p(-p_l)
    log_or = log_odds_w - log_odds_l

    sft_term = -ell_w
    or_term = -log_sigmoid(log_or)
    loss = float(np.mean(sft_term + lam * or_term))

    n = float(len(log_or))
    w = sigmoid(-log_or)  # d(-log sigma(log_or))/d(log_or) = -sigma(-log_or)

    # d(log_odds)/d(ell_bar) = 1 / (1 - P)
    dlogodds_dell_w = 1.0 / (1.0 - p_w)
    dlogodds_dell_l = 1.0 / (1.0 - p_l)

    grad_ell_w = (-1.0 - lam * w * dlogodds_dell_w) / n
    grad_ell_l = (+lam * w * dlogodds_dell_l) / n

    grad_w = grad_ell_w / batch.len_w
    grad_l = grad_ell_l / batch.len_l

    return LossAndGrad(
        loss=loss,
        grad_log_pi_w=grad_w,
        grad_log_pi_l=grad_l,
        implicit_margin=log_or,
        reward_accuracy=float(np.mean(log_or > 0.0)),
        mean_weight=float(np.mean(w)),
        extra={
            "mean_sft_loss": float(np.mean(sft_term)),
            "mean_or_loss": float(np.mean(or_term)),
            "mean_log_odds_ratio": float(np.mean(log_or)),
        },
    )


def kto_loss_and_grad(
    batch: UnpairedFeedbackBatch,
    beta: float = 0.1,
    lambda_d: float = 1.0,
    lambda_u: float = 1.0,
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Exact KTO (Ethayarajh et al., 2024) Kahneman-Tversky loss & gradients over unpaired feedback.

    r_theta(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x))
    Reference point: beta * z_0 (where z_0 = KL(pi_theta || pi_ref) >= 0, detached/stop-grad).
    For desirable y+:
        v(x, y+) = lambda_d * sigma(r_theta(x, y+) - beta * z_0)
        L_i = lambda_d - v(x, y+) = lambda_d * (1 - sigma(u_i))
        dL_i/d(log pi_i) = -lambda_d * beta * sigma(u_i) * (1 - sigma(u_i))
    For undesirable y-:
        v(x, y-) = lambda_u * sigma(beta * z_0 - r_theta(x, y-))
        L_i = lambda_u - v(x, y-) = lambda_u * (1 - sigma(-u_i))
        dL_i/d(log pi_i) = +lambda_u * beta * sigma(-u_i) * (1 - sigma(-u_i))

    Prospect-theory guidance (Ethayarajh et al., 2024): choose lambda_d, lambda_u such that
    (lambda_d * n_D) / (lambda_u * n_U) in [1.0, 1.33] to balance class imbalance while
    preserving slight loss-aversion stability.
    """
    if beta <= 0.0:
        raise ValueError("KTO beta must be strictly positive.")
    if lambda_d <= 0.0 or lambda_u <= 0.0:
        raise ValueError("KTO weights lambda_d and lambda_u must be strictly positive.")

    r_theta = beta * (batch.log_pi - batch.log_ref)
    z_term = beta * batch.kl_reference
    u = r_theta - z_term  # positive if above KL reference point

    des = batch.desirable.astype(bool)
    n = float(len(u))

    s_pos = sigmoid(u)
    s_neg = sigmoid(-u)

    per_ex_loss = np.where(des, lambda_d * (1.0 - s_pos), lambda_u * (1.0 - s_neg))
    # Derivative w.r.t. u:
    # desirable: -lambda_d * s_pos * (1 - s_pos)
    # undesirable: +lambda_u * s_neg * (1 - s_neg)
    dloss_du = np.where(
        des,
        -lambda_d * s_pos * (1.0 - s_pos),
        +lambda_u * s_neg * (1.0 - s_neg),
    )
    grad_log_pi = (beta / n) * dloss_du

    mean_r_des = float(np.mean(r_theta[des])) if np.any(des) else 0.0
    mean_r_undes = float(np.mean(r_theta[~des])) if np.any(~des) else 0.0
    n_d = int(np.sum(des))
    n_u = int(np.sum(~des))
    effective_ratio = (
        (lambda_d * n_d) / (lambda_u * n_u) if n_u > 0 else float("inf")
    )

    return float(np.mean(per_ex_loss)), grad_log_pi, {
        "mean_r_desirable": mean_r_des,
        "mean_r_undesirable": mean_r_undes,
        "implicit_reward_gap": mean_r_des - mean_r_undes,
        "z_ref_term": float(z_term),
        "n_desirable": float(n_d),
        "n_undesirable": float(n_u),
        "effective_weight_ratio": float(effective_ratio),
    }


@dataclass
class SoftmaxPreferenceEnv:
    """Controlled linear-feature softmax completion environment for exact CPU training verification.

    For each prompt i in {0, ..., M-1}, there are K candidate completions (index 0 = chosen y_w,
    index 1 = rejected y_l, indices 2..K-1 = alternative completions y_other representing
    the rest of the output space).
    Each candidate completion (i, k) has:
      - feature vector phi[i, k] in R^D
      - token length lengths[i, k] >= 1
      - reference logit base_logits[i, k]
    Policy logit: z[i, k] = base_logits[i, k] + theta @ phi[i, k]
    Sequence log-prob: log pi_theta(y_{i,k} | x_i) = log_softmax(z[i, :])[k] + length_offset[i, k]
    where length_offset[i, k] is a fixed per-sequence token-entropy baseline so that
    per-token log-probabilities are realistic (e.g. ~ -0.45 nats/token) while keeping the
    softmax distribution over the K completions exact and differentiable w.r.t. theta.
    """

    features: np.ndarray        # shape (M, K, D)
    base_logits: np.ndarray     # shape (M, K)
    lengths: np.ndarray         # shape (M, K)
    per_token_base_nll: float = 0.45  # baseline NLL per token outside candidate-choice entropy

    def __post_init__(self) -> None:
        if self.features.ndim != 3:
            raise ValueError("features must have shape (M, K, D).")
        m, k, _ = self.features.shape
        if self.base_logits.shape != (m, k) or self.lengths.shape != (m, k):
            raise ValueError("base_logits and lengths must match (M, K).")
        if k < 2:
            raise ValueError("Need at least 2 candidate completions per prompt.")

    @property
    def num_prompts(self) -> int:
        return int(self.features.shape[0])

    @property
    def num_candidates(self) -> int:
        return int(self.features.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[2])

    def log_probs_and_probs(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact log pi_theta(y_{i,k} | x_i) and choice probabilities p_{i,k}."""
        logits = self.base_logits + np.einsum("mkd,d->mk", self.features, theta)
        max_l = np.max(logits, axis=1, keepdims=True)
        shifted = logits - max_l
        log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        choice_logp = shifted - log_z
        probs = np.exp(choice_logp)
        # Add fixed length-proportional baseline log-prob (constant w.r.t. theta)
        # so sequence log-prob scales realistically with completion length |y|.
        seq_logp = choice_logp - self.per_token_base_nll * (self.lengths - 1.0)
        return seq_logp, probs

    def make_pair_batch(self, theta: np.ndarray) -> PreferencePairBatch:
        """Build PreferencePairBatch for current theta against theta_ref = 0."""
        log_pi, _ = self.log_probs_and_probs(theta)
        log_ref, _ = self.log_probs_and_probs(np.zeros(self.feature_dim, dtype=np.float64))
        return PreferencePairBatch(
            log_pi_w=log_pi[:, 0],
            log_pi_l=log_pi[:, 1],
            log_ref_w=log_ref[:, 0],
            log_ref_l=log_ref[:, 1],
            len_w=self.lengths[:, 0].astype(np.float64),
            len_l=self.lengths[:, 1].astype(np.float64),
        )

    def backprop_pair_grads(
        self,
        theta: np.ndarray,
        grad_log_pi_w: np.ndarray,
        grad_log_pi_l: np.ndarray,
    ) -> np.ndarray:
        """Exact chain-rule gradient dL/dtheta from dL/d(log pi_w) and dL/d(log pi_l).

        Since d(choice_logp[i, c]) / d(theta) = phi[i, c] - sum_k p[i, k] * phi[i, k]:
            dL/dtheta = sum_i [ g_w[i] * (phi[i, 0] - E_p[phi[i]])
                              + g_l[i] * (phi[i, 1] - E_p[phi[i]]) ]
        """
        _, probs = self.log_probs_and_probs(theta)
        expected_phi = np.einsum("mk,mkd->md", probs, self.features)
        dlogw_dtheta = self.features[:, 0, :] - expected_phi
        dlogl_dtheta = self.features[:, 1, :] - expected_phi
        grad_theta = (
            np.einsum("m,md->d", grad_log_pi_w, dlogw_dtheta)
            + np.einsum("m,md->d", grad_log_pi_l, dlogl_dtheta)
        )
        return grad_theta


@dataclass(frozen=True)
class TrainingTrace:
    """Step-by-step telemetry recorded during CPU preference-optimisation simulation."""

    method: str
    steps: List[int]
    loss: List[float]
    mean_log_pi_w: List[float]
    mean_log_pi_l: List[float]
    delta_log_pi_w: List[float]   # mean(log pi_theta(y_w) - log pi_ref(y_w))
    delta_log_pi_l: List[float]   # mean(log pi_theta(y_l) - log pi_ref(y_l))
    mean_margin: List[float]
    reward_accuracy: List[float]
    kl_from_ref: List[float]
    other_mass: List[float]       # probability mass leaked to out-of-pair completions y_other
    likelihood_displacement: bool
    final_theta_norm: float


def build_displacement_benchmark_env(
    num_prompts: int = 48,
    overlap_cosine: float = 0.88,
    seed: int = 20261157,
) -> SoftmaxPreferenceEnv:
    """Construct a controlled environment where y_w and y_l share strong feature overlap.

    Models reviewer-edited emails (Saffron Ledger's `email_drafting`): the human edits
    only 10-15% of tokens, so y_w and y_l share a dominant style/topic direction e_shared
    while differing along a smaller editorial axis e_diff. Meanwhile an alternative
    out-of-pair completion y_other occupies an orthogonal/opposing region that inherits
    displaced probability mass when unregularised DPO pushes strongly against y_l.
    """
    rng = np.random.default_rng(seed)
    k = 4  # 0: y_w (edited), 1: y_l (original draft), 2-3: y_other (off-style/hedged)
    d = 6
    features = np.zeros((num_prompts, k, d), dtype=np.float64)
    base_logits = np.zeros((num_prompts, k), dtype=np.float64)
    lengths = np.zeros((num_prompts, k), dtype=np.float64)

    # Construct unit-norm chosen and rejected directions with exact overlap_cosine
    # phi_w = a * e0 + b * e1, phi_l = a * e0 - b * e1 => cos = a^2 - b^2
    # Wait: better, let phi_l = e0, phi_w = c*e0 + s*e1 (exact cosine c),
    # and make ||phi_l|| slightly larger than ||phi_w|| (representing verbose/dominant rejected
    # features that align strongly with y_w along e0).
    c = float(np.clip(overlap_cosine, 0.0, 0.99))
    s = float(np.sqrt(max(1.0 - c * c, 1e-6)))

    for i in range(num_prompts):
        noise = rng.normal(0.0, 0.06, size=(k, d))
        # Chosen y_w and rejected y_l share heavy overlap along dim 0, differ along dim 1
        # Rejected draft has stronger norm along shared dim 0 (mimicking high-probability SFT mode
        # where gradient of log pi(y_l) pulls dim 0 down harder than log pi(y_w) pulls it up).
        features[i, 0, 0] = c * 1.0
        features[i, 0, 1] = s * 1.0
        features[i, 1, 0] = 1.45  # stronger shared-template alignment in SFT draft
        features[i, 1, 1] = -0.15 * s
        # Out-of-pair completions y_other_1, y_other_2 sit along orthogonal/opposing dims
        features[i, 2, 0] = -0.55
        features[i, 2, 2] = 0.95
        features[i, 3, 0] = -0.35
        features[i, 3, 3] = 0.85
        features[i] += noise

        # Under SFT reference policy (theta=0), the rejected draft y_l initially has higher
        # probability than the human-edited y_w (which is why preference tuning is needed!).
        base_logits[i, 0] = -0.25 + rng.normal(0.0, 0.08)
        base_logits[i, 1] = 0.65 + rng.normal(0.0, 0.08)
        base_logits[i, 2] = -0.60 + rng.normal(0.0, 0.08)
        base_logits[i, 3] = -0.75 + rng.normal(0.0, 0.08)

        # Saffron email_drafting: human edits tighten verbose 380-token drafts down to ~260 tokens
        lengths[i, 0] = float(rng.integers(230, 295))
        lengths[i, 1] = float(rng.integers(340, 430))
        lengths[i, 2] = float(rng.integers(250, 330))
        lengths[i, 3] = float(rng.integers(240, 320))

    return SoftmaxPreferenceEnv(
        features=features,
        base_logits=base_logits,
        lengths=lengths,
        per_token_base_nll=0.42,
    )


def build_saffron_email_env(
    num_prompts: int = 80,
    noise_rate: float = 0.0,
    seed: int = 20261257,
) -> SoftmaxPreferenceEnv:
    """Construct Saffron Ledger `email_drafting` preference environment (moderate overlap)."""
    rng = np.random.default_rng(seed)
    k = 4
    d = 8
    features = np.zeros((num_prompts, k, d), dtype=np.float64)
    base_logits = np.zeros((num_prompts, k), dtype=np.float64)
    lengths = np.zeros((num_prompts, k), dtype=np.float64)

    for i in range(num_prompts):
        # Moderate shared structure + crisp editorial axis
        features[i, 0, 0] = 0.70
        features[i, 0, 1] = 0.85
        features[i, 0, 2] = 0.45
        features[i, 1, 0] = 0.85
        features[i, 1, 1] = -0.60
        features[i, 1, 3] = 0.55
        features[i, 2, 4] = 0.90
        features[i, 3, 5] = 0.90
        features[i] += rng.normal(0.0, 0.12, size=(k, d))

        base_logits[i, 0] = -0.15 + rng.normal(0.0, 0.15)
        base_logits[i, 1] = 0.55 + rng.normal(0.0, 0.15)
        base_logits[i, 2] = -0.70 + rng.normal(0.0, 0.15)
        base_logits[i, 3] = -0.80 + rng.normal(0.0, 0.15)

        lengths[i, 0] = float(rng.integers(220, 310))
        lengths[i, 1] = float(rng.integers(320, 440))
        lengths[i, 2] = float(rng.integers(260, 350))
        lengths[i, 3] = float(rng.integers(250, 340))

        # Optionally flip chosen/rejected labels to model noisy human feedback
        if noise_rate > 0.0 and rng.random() < noise_rate:
            features[i, [0, 1]] = features[i, [1, 0]]
            base_logits[i, [0, 1]] = base_logits[i, [1, 0]]
            lengths[i, [0, 1]] = lengths[i, [1, 0]]

    return SoftmaxPreferenceEnv(
        features=features,
        base_logits=base_logits,
        lengths=lengths,
        per_token_base_nll=0.45,
    )


def simulate_preference_training(
    env: SoftmaxPreferenceEnv,
    method: str,
    steps: int = 120,
    lr: float = 0.25,
    beta: float = 0.5,
    gamma: float = 0.5,
    tau: float = 0.2,
    lam: float = 0.25,
    sft_anchor_alpha: float = 0.0,
    normalize_sft_anchor: bool = False,
    label_smoothing: float = 0.0,
) -> TrainingTrace:
    """Run exact deterministic gradient descent on SoftmaxPreferenceEnv for a chosen objective.

    Supported methods: 'sft', 'dpo', 'dpo_nll', 'simpo', 'ipo', 'orpo'.
    """
    valid_methods = {"sft", "dpo", "dpo_nll", "simpo", "ipo", "orpo"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported method '{method}'. Expected one of {sorted(valid_methods)}.")

    theta = np.zeros(env.feature_dim, dtype=np.float64)
    log_ref_all, p_ref_all = env.log_probs_and_probs(theta)

    step_list: List[int] = []
    loss_list: List[float] = []
    mean_log_w_list: List[float] = []
    mean_log_l_list: List[float] = []
    delta_w_list: List[float] = []
    delta_l_list: List[float] = []
    margin_list: List[float] = []
    acc_list: List[float] = []
    kl_list: List[float] = []
    other_mass_list: List[float] = []

    for step in range(steps + 1):
        batch = env.make_pair_batch(theta)
        log_pi_all, p_pi_all = env.log_probs_and_probs(theta)

        if method == "sft":
            # Positive-only SFT on chosen completions (length-normalised NLL)
            loss_val = float(np.mean(-batch.log_pi_w / batch.len_w))
            grad_w = (-1.0 / len(batch.log_pi_w)) / batch.len_w
            grad_l = np.zeros_like(grad_w)
            margin_arr = (batch.log_pi_w - batch.log_ref_w) - (batch.log_pi_l - batch.log_ref_l)
            acc_val = float(np.mean((batch.log_pi_w / batch.len_w) > (batch.log_pi_l / batch.len_l)))
        elif method == "dpo":
            res = dpo_loss_and_grad(batch, beta=beta, label_smoothing=label_smoothing, sft_anchor_alpha=0.0)
            loss_val, grad_w, grad_l, margin_arr, acc_val = (
                res.loss, res.grad_log_pi_w, res.grad_log_pi_l, res.implicit_margin, res.reward_accuracy
            )
        elif method == "dpo_nll":
            alpha = sft_anchor_alpha if sft_anchor_alpha > 0.0 else 0.35
            res = dpo_loss_and_grad(
                batch,
                beta=beta,
                label_smoothing=label_smoothing,
                sft_anchor_alpha=alpha,
                normalize_sft_anchor=normalize_sft_anchor,
            )
            loss_val, grad_w, grad_l, margin_arr, acc_val = (
                res.loss, res.grad_log_pi_w, res.grad_log_pi_l, res.implicit_margin, res.reward_accuracy
            )
        elif method == "simpo":
            res = simpo_loss_and_grad(batch, beta=beta, gamma=gamma)
            loss_val, grad_w, grad_l, margin_arr, acc_val = (
                res.loss, res.grad_log_pi_w, res.grad_log_pi_l, res.implicit_margin, res.reward_accuracy
            )
        elif method == "ipo":
            res = ipo_loss_and_grad(batch, tau=tau)
            loss_val, grad_w, grad_l, margin_arr, acc_val = (
                res.loss, res.grad_log_pi_w, res.grad_log_pi_l, res.implicit_margin, res.reward_accuracy
            )
        else:  # orpo
            res = orpo_loss_and_grad(batch, lam=lam)
            loss_val, grad_w, grad_l, margin_arr, acc_val = (
                res.loss, res.grad_log_pi_w, res.grad_log_pi_l, res.implicit_margin, res.reward_accuracy
            )

        # KL(pi_theta || pi_ref) over the candidate choice distribution
        kl_val = float(
            np.mean(np.sum(p_pi_all * (np.log(np.clip(p_pi_all, 1e-15, 1.0)) - np.log(np.clip(p_ref_all, 1e-15, 1.0))), axis=1))
        )
        other_mass = float(np.mean(np.sum(p_pi_all[:, 2:], axis=1)))
        d_w = float(np.mean(batch.log_pi_w - batch.log_ref_w))
        d_l = float(np.mean(batch.log_pi_l - batch.log_ref_l))

        step_list.append(step)
        loss_list.append(loss_val)
        mean_log_w_list.append(float(np.mean(batch.log_pi_w)))
        mean_log_l_list.append(float(np.mean(batch.log_pi_l)))
        delta_w_list.append(d_w)
        delta_l_list.append(d_l)
        margin_list.append(float(np.mean(margin_arr)))
        acc_list.append(acc_val)
        kl_list.append(kl_val)
        other_mass_list.append(other_mass)

        if step < steps:
            grad_theta = env.backprop_pair_grads(theta, grad_w, grad_l)
            theta = theta - lr * grad_theta

    # Likelihood displacement occurs when margin rises (>0) yet chosen log-prob drops below ref
    displacement = (delta_w_list[-1] < -0.05) and (delta_w_list[-1] > delta_l_list[-1])

    return TrainingTrace(
        method=method,
        steps=step_list,
        loss=loss_list,
        mean_log_pi_w=mean_log_w_list,
        mean_log_pi_l=mean_log_l_list,
        delta_log_pi_w=delta_w_list,
        delta_log_pi_l=delta_l_list,
        mean_margin=margin_list,
        reward_accuracy=acc_list,
        kl_from_ref=kl_list,
        other_mass=other_mass_list,
        likelihood_displacement=bool(displacement),
        final_theta_norm=float(np.linalg.norm(theta)),
    )


def simulate_kto_unpaired_training(
    env: SoftmaxPreferenceEnv,
    desirable_fraction: float = 0.85,
    steps: int = 120,
    lr: float = 0.35,
    beta: float = 0.5,
    auto_balance: bool = True,
    seed: int = 20261357,
) -> Dict[str, object]:
    """Simulate KTO on unpaired thumbs-up/down telemetry derived from env.

    Unlike paired DPO/SimPO, each prompt contributes ONLY ONE observed completion:
    either a desirable completion (candidate 0) with probability `desirable_fraction`,
    or an undesirable completion (candidate 1) with probability `1 - desirable_fraction`.
    Verifies both balanced KTO (adjusting lambda_d, lambda_u for class imbalance) and
    naive uncalibrated weights.
    """
    rng = np.random.default_rng(seed)
    m = env.num_prompts
    desirable_mask = rng.random(m) < desirable_fraction
    # Ensure at least 1 of each class
    desirable_mask[0] = True
    desirable_mask[-1] = False

    chosen_idx = np.where(desirable_mask, 0, 1)
    n_d = int(np.sum(desirable_mask))
    n_u = int(m - n_d)

    if auto_balance:
        # Ethayarajh et al. rule: (lambda_d * n_d) / (lambda_u * n_u) = 1.0 (or up to 1.33)
        lambda_d = 1.0
        lambda_u = float(n_d) / float(n_u)
    else:
        lambda_d = 1.0
        lambda_u = 1.0

    theta = np.zeros(env.feature_dim, dtype=np.float64)
    log_ref_all, p_ref_all = env.log_probs_and_probs(theta)
    row_idx = np.arange(m)

    losses: List[float] = []
    reward_gaps: List[float] = []
    pair_eval_acc: List[float] = []
    kl_vals: List[float] = []
    delta_w_list: List[float] = []
    delta_l_list: List[float] = []

    for step in range(steps + 1):
        log_pi_all, p_pi_all = env.log_probs_and_probs(theta)
        kl_val = float(
            np.mean(np.sum(p_pi_all * (np.log(np.clip(p_pi_all, 1e-15, 1.0)) - np.log(np.clip(p_ref_all, 1e-15, 1.0))), axis=1))
        )
        unpaired_batch = UnpairedFeedbackBatch(
            log_pi=log_pi_all[row_idx, chosen_idx],
            log_ref=log_ref_all[row_idx, chosen_idx],
            desirable=desirable_mask,
            lengths=env.lengths[row_idx, chosen_idx],
            kl_reference=max(kl_val, 0.0),
        )
        loss_val, grad_log_pi, info = kto_loss_and_grad(
            unpaired_batch, beta=beta, lambda_d=lambda_d, lambda_u=lambda_u
        )

        # Evaluate latent pairwise accuracy across all prompts (even though KTO only saw 1 label per prompt!)
        latent_margin = (log_pi_all[:, 0] - log_ref_all[:, 0]) - (log_pi_all[:, 1] - log_ref_all[:, 1])
        losses.append(loss_val)
        reward_gaps.append(info["implicit_reward_gap"])
        pair_eval_acc.append(float(np.mean(latent_margin > 0.0)))
        kl_vals.append(kl_val)
        delta_w_list.append(float(np.mean(log_pi_all[:, 0] - log_ref_all[:, 0])))
        delta_l_list.append(float(np.mean(log_pi_all[:, 1] - log_ref_all[:, 1])))

        if step < steps:
            expected_phi = np.einsum("mk,mkd->md", p_pi_all, env.features)
            obs_phi = env.features[row_idx, chosen_idx, :]
            grad_theta = np.einsum("m,md->d", grad_log_pi, obs_phi - expected_phi)
            theta = theta - lr * grad_theta

    return {
        "n_prompts": m,
        "n_desirable": n_d,
        "n_undesirable": n_u,
        "lambda_d": lambda_d,
        "lambda_u": lambda_u,
        "auto_balance": auto_balance,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "initial_latent_pair_acc": pair_eval_acc[0],
        "final_latent_pair_acc": pair_eval_acc[-1],
        "final_reward_gap": reward_gaps[-1],
        "final_kl": kl_vals[-1],
        "final_delta_log_pi_w": delta_w_list[-1],
        "final_delta_log_pi_l": delta_l_list[-1],
        "losses": losses,
        "pair_eval_acc": pair_eval_acc,
        "delta_w_trace": delta_w_list,
        "delta_l_trace": delta_l_list,
    }
