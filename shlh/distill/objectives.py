"""Mathematical objectives, mode-covering vs mode-seeking KL trainers, on-policy
GKD exposure-bias simulator, and capacity/reasoning-trace distillation models.

All routines run deterministically on CPU (Tier T0) with pure NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax along the last axis."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def cross_entropy(target_probs: np.ndarray, pred_probs: np.ndarray) -> float:
    """Mean cross-entropy H(target, pred) in nats."""
    p = np.asarray(target_probs, dtype=np.float64)
    q = np.clip(np.asarray(pred_probs, dtype=np.float64), EPS, 1.0)
    return float(-np.mean(np.sum(p * np.log(q), axis=-1)))


def forward_kl(teacher_probs: np.ndarray, student_probs: np.ndarray) -> float:
    """Forward KL divergence D_KL(p_T || q_S) in nats (mean-seeking / mode-covering)."""
    p = np.clip(np.asarray(teacher_probs, dtype=np.float64), EPS, 1.0)
    q = np.clip(np.asarray(student_probs, dtype=np.float64), EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = q / np.sum(q, axis=-1, keepdims=True)
    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=-1)))


def reverse_kl(teacher_probs: np.ndarray, student_probs: np.ndarray) -> float:
    """Reverse KL divergence D_KL(q_S || p_T) in nats (mode-seeking)."""
    p = np.clip(np.asarray(teacher_probs, dtype=np.float64), EPS, 1.0)
    q = np.clip(np.asarray(student_probs, dtype=np.float64), EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = q / np.sum(q, axis=-1, keepdims=True)
    return float(np.mean(np.sum(q * (np.log(q) - np.log(p)), axis=-1)))


def generalised_jsd(
    teacher_probs: np.ndarray,
    student_probs: np.ndarray,
    beta: float = 0.5,
) -> float:
    """Generalised Jensen-Shannon divergence JSD_beta(p_T || q_S) in nats.

    D_JSD^beta(p || q) = beta * D_KL(p || m) + (1 - beta) * D_KL(q || m),
    where m = beta * p + (1 - beta) * q.
    As beta -> 1, behaviour approaches reverse KL; as beta -> 0, forward KL
    (up to scaling; note GKD uses beta=0.5 for balanced interpolation).
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be strictly in (0, 1), got {beta}")
    p = np.clip(np.asarray(teacher_probs, dtype=np.float64), EPS, 1.0)
    q = np.clip(np.asarray(student_probs, dtype=np.float64), EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = q / np.sum(q, axis=-1, keepdims=True)
    m = beta * p + (1.0 - beta) * q
    return float(beta * forward_kl(p, m) + (1.0 - beta) * forward_kl(q, m))


def entropy(probs: np.ndarray) -> float:
    """Mean Shannon entropy H(p) in nats."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    return float(-np.mean(np.sum(p * np.log(p), axis=-1)))


def kd_loss_and_grad(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    hard_target_index: int,
    temperature: float = 2.0,
    alpha: float = 0.7,
    divergence: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl",
    jsd_beta: float = 0.5,
) -> Tuple[float, np.ndarray]:
    """Compute temperature-scaled KD loss and exact gradient w.r.t. student logits.

    L_KD = alpha * T^2 * D(sigma(z_T / T) || sigma(z_S / T))
           + (1 - alpha) * L_CE(y, sigma(z_S))

    Supports forward KL, reverse KL, and generalised JSD (GKD).
    Returns (loss_nats, grad_z_S).
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")

    z_t = np.asarray(teacher_logits, dtype=np.float64)
    z_s = np.asarray(student_logits, dtype=np.float64)
    if z_t.ndim != 1 or z_s.ndim != 1 or z_t.shape != z_s.shape:
        raise ValueError("teacher_logits and student_logits must be 1D arrays of equal length")
    vocab_size = z_s.shape[0]
    if not (0 <= hard_target_index < vocab_size):
        raise ValueError(f"hard_target_index {hard_target_index} out of range [0, {vocab_size})")

    p_t = softmax(z_t, temperature=temperature)
    q_t = softmax(z_s, temperature=temperature)
    q_1 = softmax(z_s, temperature=1.0)

    one_hot = np.zeros(vocab_size, dtype=np.float64)
    one_hot[hard_target_index] = 1.0
    ce_loss = float(-np.log(max(q_1[hard_target_index], EPS)))
    grad_ce = q_1 - one_hot

    if divergence == "forward_kl":
        div_loss = forward_kl(p_t, q_t)
        # d/dz_S [T^2 * D_KL(p_T || q_T)] = T * (q_T - p_T)
        grad_div_scaled = temperature * (q_t - p_t)
    elif divergence == "reverse_kl":
        div_loss = reverse_kl(p_t, q_t)
        # Let r_i = log(q_i / p_i).
        # d D_KL(q||p) / d z_S = (1/T) * q_i * (r_i - sum_j q_j r_j)
        log_ratio = np.log(np.clip(q_t, EPS, 1.0)) - np.log(np.clip(p_t, EPS, 1.0))
        expected_log_ratio = float(np.sum(q_t * log_ratio))
        grad_div_scaled = temperature * q_t * (log_ratio - expected_log_ratio)
    elif divergence == "jsd":
        div_loss = generalised_jsd(p_t, q_t, beta=jsd_beta)
        m = jsd_beta * p_t + (1.0 - jsd_beta) * q_t
        # d JSD_beta / d q_k = (1 - beta) * log(q_k / m_k)
        # (the m_k derivatives cancel identically because beta*p/m + (1-beta)*q/m = 1)
        djsd_dq = (1.0 - jsd_beta) * (
            np.log(np.clip(q_t, EPS, 1.0)) - np.log(np.clip(m, EPS, 1.0))
        )
        expected = float(np.sum(q_t * djsd_dq))
        grad_div_scaled = temperature * q_t * (djsd_dq - expected)
    else:
        raise ValueError(f"Unsupported divergence: {divergence}")

    total_loss = alpha * (temperature ** 2) * div_loss + (1.0 - alpha) * ce_loss
    total_grad = alpha * grad_div_scaled + (1.0 - alpha) * grad_ce
    return float(total_loss), total_grad


def numeric_grad_kd_loss(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    hard_target_index: int,
    temperature: float = 2.0,
    alpha: float = 0.7,
    divergence: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl",
    jsd_beta: float = 0.5,
    delta: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference gradient check for kd_loss_and_grad."""
    z_s = np.asarray(student_logits, dtype=np.float64)
    grad = np.zeros_like(z_s)
    for i in range(z_s.shape[0]):
        z_plus = z_s.copy()
        z_minus = z_s.copy()
        z_plus[i] += delta
        z_minus[i] -= delta
        l_plus, _ = kd_loss_and_grad(
            teacher_logits, z_plus, hard_target_index, temperature, alpha, divergence, jsd_beta
        )
        l_minus, _ = kd_loss_and_grad(
            teacher_logits, z_minus, hard_target_index, temperature, alpha, divergence, jsd_beta
        )
        grad[i] = (l_plus - l_minus) / (2.0 * delta)
    return grad


@dataclass(frozen=True)
class KLTrainResult:
    """Diagnostic summary of a capacity-constrained student trained under KL/JSD."""

    objective: str
    temperature: float
    steps: int
    student_mu: float
    student_log_sigma: float
    student_sigma: float
    forward_kl_nats: float
    reverse_kl_nats: float
    jsd_half_nats: float
    valley_mass: float
    dominant_mode_mass: float
    secondary_mode_mass: float
    student_entropy_nats: float
    teacher_entropy_nats: float
    student_probs: List[float]
    teacher_probs: List[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def build_bimodal_teacher(
    grid_size: int = 41,
    mode1_pos: float = -2.2,
    mode2_pos: float = 2.2,
    mode1_weight: float = 0.62,
    mode_sigma: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a synthetic bimodal teacher over a 1D discrete token lattice.

    Represents a teacher capable of two valid structured-output or reasoning
    paths separated by an invalid valley (malformed tokens around x = 0).
    Returns (grid_x, teacher_logits, teacher_probs).
    """
    x = np.linspace(-5.0, 5.0, grid_size, dtype=np.float64)
    w1 = float(mode1_weight)
    w2 = 1.0 - w1
    g1 = np.exp(-0.5 * ((x - mode1_pos) / mode_sigma) ** 2)
    g2 = np.exp(-0.5 * ((x - mode2_pos) / mode_sigma) ** 2)
    density = w1 * g1 + w2 * g2 + 1e-7
    probs = density / np.sum(density)
    logits = np.log(probs)
    logits = logits - np.mean(logits)
    return x, logits, softmax(logits, temperature=1.0)


def _objective_value(
    objective: Literal["forward_kl", "reverse_kl", "jsd_0.5", "hybrid_0.35"],
    p_t: np.ndarray,
    q_t: np.ndarray,
    temperature: float,
) -> float:
    scale = temperature ** 2
    if objective == "forward_kl":
        return scale * forward_kl(p_t, q_t)
    if objective == "reverse_kl":
        return scale * reverse_kl(p_t, q_t)
    if objective == "jsd_0.5":
        return scale * generalised_jsd(p_t, q_t, beta=0.5)
    if objective == "hybrid_0.35":
        return scale * (0.35 * forward_kl(p_t, q_t) + 0.65 * reverse_kl(p_t, q_t))
    raise ValueError(f"Unknown objective: {objective}")


def train_kl_student(
    objective: Literal["forward_kl", "reverse_kl", "jsd_0.5", "hybrid_0.35"],
    temperature: float = 1.0,
    steps: int = 800,
    lr: float = 0.08,
    grid_size: int = 41,
    mode1_pos: float = -2.2,
    mode2_pos: float = 2.2,
    mode1_weight: float = 0.62,
    mode_sigma: float = 0.55,
    init_mu: float | None = None,
    init_log_sigma: float | None = None,
) -> KLTrainResult:
    """Train a capacity-constrained unimodal student to match a bimodal teacher.

    Why a unimodal parametric student? A compact student (e.g. 7B-8B) has
    strictly fewer degrees of freedom than a 120B teacher and therefore cannot
    simultaneously represent every reasoning/output mode of the teacher.
    Representing student logits as z_S(x) = -0.5 * ((x - mu) / sigma)^2 creates
    an exact, analytical, zero-noise laboratory demonstrating why:
      - Forward KL D_KL(p_T || q_S) is mode-covering (inflates sigma, placing
        substantial probability mass in the invalid valley between modes).
      - Reverse KL D_KL(q_S || p_T) is mode-seeking (locks onto the dominant
        mode, achieving near-zero valley mass while sacrificing the minor mode).
      - JSD / hybrid interpolates smoothly between the two failure extremes.

    Because reverse KL and JSD are non-convex in (mu, log_sigma), omitting
    init_mu / init_log_sigma runs a deterministic multi-start sweep across both
    modes and the centre and selects the lowest-loss optimum.
    """
    x, teacher_logits, teacher_probs_1 = build_bimodal_teacher(
        grid_size=grid_size,
        mode1_pos=mode1_pos,
        mode2_pos=mode2_pos,
        mode1_weight=mode1_weight,
        mode_sigma=mode_sigma,
    )
    p_t = softmax(teacher_logits, temperature=temperature)

    if init_mu is not None and init_log_sigma is not None:
        starts = [(float(init_mu), float(init_log_sigma))]
    else:
        starts = [
            (mode1_pos * 0.85, -0.45),
            (0.0, 0.45),
            (mode2_pos * 0.85, -0.45),
        ]

    best_loss = float("inf")
    best_mu = 0.0
    best_log_sigma = 0.0

    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    for start_mu, start_ls in starts:
        mu = start_mu
        log_sigma = start_ls
        m_mu = m_ls = 0.0
        v_mu = v_ls = 0.0

        for step in range(1, steps + 1):
            sigma = float(np.exp(np.clip(log_sigma, -2.5, 2.5)))
            z_s = -0.5 * ((x - mu) / sigma) ** 2
            q_t = softmax(z_s, temperature=temperature)

            # Gradient of objective w.r.t. student logits z_s (with T^2 scaling)
            if objective == "forward_kl":
                d_loss_dz = temperature * (q_t - p_t)
            elif objective == "reverse_kl":
                log_ratio = np.log(np.clip(q_t, EPS, 1.0)) - np.log(np.clip(p_t, EPS, 1.0))
                d_loss_dz = temperature * q_t * (log_ratio - float(np.sum(q_t * log_ratio)))
            elif objective == "jsd_0.5":
                beta = 0.5
                m_dist = beta * p_t + (1.0 - beta) * q_t
                djsd_dq = (1.0 - beta) * (
                    np.log(np.clip(q_t, EPS, 1.0)) - np.log(np.clip(m_dist, EPS, 1.0))
                )
                d_loss_dz = temperature * q_t * (djsd_dq - float(np.sum(q_t * djsd_dq)))
            elif objective == "hybrid_0.35":
                g_fwd = temperature * (q_t - p_t)
                log_ratio = np.log(np.clip(q_t, EPS, 1.0)) - np.log(np.clip(p_t, EPS, 1.0))
                g_rev = temperature * q_t * (log_ratio - float(np.sum(q_t * log_ratio)))
                d_loss_dz = 0.35 * g_fwd + 0.65 * g_rev
            else:
                raise ValueError(f"Unknown objective: {objective}")

            dz_dmu = (x - mu) / (sigma ** 2)
            dz_dlog_sigma = ((x - mu) ** 2) / (sigma ** 2)
            g_mu = float(np.sum(d_loss_dz * dz_dmu))
            g_ls = float(np.sum(d_loss_dz * dz_dlog_sigma))

            m_mu = beta1 * m_mu + (1.0 - beta1) * g_mu
            v_mu = beta2 * v_mu + (1.0 - beta2) * (g_mu ** 2)
            m_ls = beta1 * m_ls + (1.0 - beta1) * g_ls
            v_ls = beta2 * v_ls + (1.0 - beta2) * (g_ls ** 2)

            m_mu_hat = m_mu / (1.0 - beta1 ** step)
            v_mu_hat = v_mu / (1.0 - beta2 ** step)
            m_ls_hat = m_ls / (1.0 - beta1 ** step)
            v_ls_hat = v_ls / (1.0 - beta2 ** step)

            mu -= lr * m_mu_hat / (np.sqrt(v_mu_hat) + adam_eps)
            log_sigma -= lr * m_ls_hat / (np.sqrt(v_ls_hat) + adam_eps)
            log_sigma = float(np.clip(log_sigma, -2.5, 2.5))

        sigma_end = float(np.exp(log_sigma))
        z_end = -0.5 * ((x - mu) / sigma_end) ** 2
        q_end = softmax(z_end, temperature=temperature)
        loss_val = _objective_value(objective, p_t, q_end, temperature)
        if loss_val < best_loss:
            best_loss = loss_val
            best_mu = mu
            best_log_sigma = log_sigma

    mu = best_mu
    log_sigma = best_log_sigma
    sigma = float(np.exp(log_sigma))
    z_s_final = -0.5 * ((x - mu) / sigma) ** 2
    q_final = softmax(z_s_final, temperature=1.0)

    valley_mask = np.abs(x) <= 1.0
    dom_mask = x < -1.0
    sec_mask = x > 1.0

    return KLTrainResult(
        objective=objective,
        temperature=float(temperature),
        steps=int(steps),
        student_mu=round(mu, 4),
        student_log_sigma=round(log_sigma, 4),
        student_sigma=round(sigma, 4),
        forward_kl_nats=round(forward_kl(teacher_probs_1, q_final), 4),
        reverse_kl_nats=round(reverse_kl(teacher_probs_1, q_final), 4),
        jsd_half_nats=round(generalised_jsd(teacher_probs_1, q_final, beta=0.5), 4),
        valley_mass=round(float(np.sum(q_final[valley_mask])), 4),
        dominant_mode_mass=round(float(np.sum(q_final[dom_mask])), 4),
        secondary_mode_mass=round(float(np.sum(q_final[sec_mask])), 4),
        student_entropy_nats=round(entropy(q_final), 4),
        teacher_entropy_nats=round(entropy(teacher_probs_1), 4),
        student_probs=[round(float(v), 6) for v in q_final],
        teacher_probs=[round(float(v), 6) for v in teacher_probs_1],
    )


@dataclass(frozen=True)
class ExposureBiasResult:
    """Simulated multi-step rollout comparison for exposure bias and GKD."""

    method: str
    on_policy_fraction: float
    seq_len: int
    n_rollouts: int
    in_dist_step_error: float
    ood_step_error: float
    recovery_prob: float
    exact_sequence_accuracy: float
    mean_error_tokens_per_seq: float
    ood_step_fraction: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def simulate_exposure_bias(
    seq_len: int = 24,
    n_rollouts: int = 5000,
    seed: int = 59001,
) -> List[ExposureBiasResult]:
    """Simulate autoregressive exposure bias across four distillation regimes.

    Models a student generating a structured sequence of length L (e.g., JSON
    fields + short reasoning steps). At each step t, the prefix is either
    in-distribution (ID) or drifted out-of-distribution (OOD):
      - When ID, the student makes a token error with probability eps_id,
        which pushes the prefix into OOD.
      - When OOD, off-policy students rarely saw self-generated mistakes during
        training, so their step error jumps to eps_ood and their probability of
        self-correcting back to ID is low.
      - On-policy GKD (Agarwal et al. 2024) trains on student rollouts with
        fraction lambda_on_policy, supplying teacher logit corrections on
        student-generated prefixes: this dramatically lowers eps_ood and raises
        recovery probability.
    """
    rng = np.random.default_rng(seed)

    regimes = [
        # (name, on_policy_lambda, eps_id, eps_ood, p_recover)
        ("Direct SFT (human labels only)", 0.0, 0.022, 0.42, 0.06),
        ("Off-policy SeqKD (teacher completions)", 0.0, 0.015, 0.34, 0.10),
        ("Off-policy Logit KD (forward KL, T=2)", 0.0, 0.011, 0.28, 0.14),
        ("On-policy GKD (lambda=0.5, JSD_0.5)", 0.5, 0.0085, 0.11, 0.46),
        ("On-policy GKD (lambda=1.0, reverse KL)", 1.0, 0.0075, 0.08, 0.58),
    ]

    results: List[ExposureBiasResult] = []
    for name, lam, eps_id, eps_ood, p_rec in regimes:
        is_ood = np.zeros(n_rollouts, dtype=bool)
        error_counts = np.zeros(n_rollouts, dtype=np.int32)
        ood_steps = 0

        for _ in range(seq_len):
            ood_steps += int(np.sum(is_ood))
            u_err = rng.random(n_rollouts)
            err_id = (~is_ood) & (u_err < eps_id)
            err_ood = is_ood & (u_err < eps_ood)
            step_err = err_id | err_ood
            error_counts += step_err.astype(np.int32)

            # Transitions: ID + err -> OOD; OOD + no_err -> recover with p_rec
            u_rec = rng.random(n_rollouts)
            recovered = is_ood & (~err_ood) & (u_rec < p_rec)
            is_ood = (is_ood & (~recovered)) | err_id

        exact_acc = float(np.mean(error_counts == 0))
        mean_errs = float(np.mean(error_counts))
        ood_frac = float(ood_steps) / float(n_rollouts * seq_len)

        results.append(
            ExposureBiasResult(
                method=name,
                on_policy_fraction=lam,
                seq_len=seq_len,
                n_rollouts=n_rollouts,
                in_dist_step_error=eps_id,
                ood_step_error=eps_ood,
                recovery_prob=p_rec,
                exact_sequence_accuracy=round(exact_acc, 4),
                mean_error_tokens_per_seq=round(mean_errs, 4),
                ood_step_fraction=round(ood_frac, 4),
            )
        )
    return results


@dataclass(frozen=True)
class CapacityGapPoint:
    """Simulated teacher-student capacity gap curve (Mirzadeh et al. effect)."""

    teacher_params_b: float
    student_params_b: float
    compression_ratio: float
    direct_logit_kd_acc: float
    ta_staged_kd_acc: float
    verified_reasoning_kd_acc: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyse_capacity_ceiling(
    student_params_b: float = 8.0,
    teacher_sizes_b: Tuple[float, ...] = (14.0, 32.0, 70.0, 120.0, 235.0, 405.0),
) -> List[CapacityGapPoint]:
    """Model the student capacity ceiling across increasing teacher sizes.

    Demonstrates the empirical Mirzadeh et al. (2020) capacity-gap phenomenon:
    for a fixed compact student (8B), raw logit KD peaks at a moderate
    teacher-to-student ratio (~4x-9x) and then degrades as the gap widens
    beyond ~15x because the student's representational capacity cannot match
    high-entropy teacher logits. Intermediate teacher-assistant (TA) staging
    or verifier-filtered reasoning-trace distillation shifts the ceiling upward.
    """
    if student_params_b <= 0.0:
        raise ValueError("student_params_b must be positive")

    points: List[CapacityGapPoint] = []
    for t_b in teacher_sizes_b:
        ratio = t_b / student_params_b
        log_r = float(np.log2(max(ratio, 1.0)))
        # Base teacher quality improves logarithmically with scale (saturated near 0.97)
        teacher_gain = 0.072 * (1.0 - np.exp(-0.55 * log_r))
        # Direct logit KD penalty grows when log2(ratio) > 3 (ratio > 8x)
        gap_penalty = 0.0085 * max(0.0, log_r - 2.8) ** 1.85
        direct_acc = min(0.96, 0.855 + teacher_gain - gap_penalty)

        # Teacher-assistant staging halves effective log-ratio penalty
        ta_penalty = 0.0030 * max(0.0, log_r - 3.6) ** 1.5
        ta_acc = min(0.965, 0.858 + teacher_gain - ta_penalty)

        # Verifier-filtered reasoning distillation + on-policy GKD mitigates
        # logit mismatch by decomposing hard steps into short explicit chains
        reas_penalty = 0.0012 * max(0.0, log_r - 4.2) ** 1.4
        reas_acc = min(0.97, 0.872 + 1.12 * teacher_gain - reas_penalty)

        points.append(
            CapacityGapPoint(
                teacher_params_b=float(t_b),
                student_params_b=float(student_params_b),
                compression_ratio=round(ratio, 2),
                direct_logit_kd_acc=round(float(direct_acc), 4),
                ta_staged_kd_acc=round(float(ta_acc), 4),
                verified_reasoning_kd_acc=round(float(reas_acc), 4),
            )
        )
    return points


@dataclass(frozen=True)
class ReasoningDistillScenario:
    """Synthetic reasoning-trace distillation profile for tax_notice_triage."""

    regime: str
    mean_think_tokens: int
    visible_output_tokens: int
    total_output_tokens: int
    triage_accuracy: float
    schema_valid_rate: float
    hindi_marathi_accuracy: float
    spurious_trace_rate: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyse_reasoning_distillation() -> List[ReasoningDistillScenario]:
    """Compare answer-only SFT vs raw vs verifier-filtered <think> distillation.

    Modelled on Saffron Ledger's tax_notice_triage (70% English, 20% Hindi,
    10% Marathi; synthetic planning model). Highlights three critical findings:
      1. Direct SFT on 2,000 human labels underperforms on multilingual edge cases.
      2. Unfiltered <think> distillation inherits long teacher verbosity (650 tok)
         and spurious chains (~14.5%), inflating latency without full accuracy gain.
      3. Rejection-sampled + length-budgeted <think> + on-policy GKD achieves
         95.8% accuracy in 160 thinking tokens (4.06x fewer reasoning tokens than
         the teacher's default 650-token trace).
    """
    return [
        ReasoningDistillScenario(
            regime="8B Student — Direct SFT (2k human labels, no <think>)",
            mean_think_tokens=0,
            visible_output_tokens=30,
            total_output_tokens=30,
            triage_accuracy=0.878,
            schema_valid_rate=0.962,
            hindi_marathi_accuracy=0.805,
            spurious_trace_rate=0.0,
        ),
        ReasoningDistillScenario(
            regime="8B Student — Unfiltered SeqKD (<think> copied verbatim)",
            mean_think_tokens=620,
            visible_output_tokens=30,
            total_output_tokens=650,
            triage_accuracy=0.924,
            schema_valid_rate=0.979,
            hindi_marathi_accuracy=0.882,
            spurious_trace_rate=0.145,
        ),
        ReasoningDistillScenario(
            regime="8B Student — Rejection-Sampled <think> (K=4, verifier-filtered)",
            mean_think_tokens=240,
            visible_output_tokens=30,
            total_output_tokens=270,
            triage_accuracy=0.946,
            schema_valid_rate=0.994,
            hindi_marathi_accuracy=0.918,
            spurious_trace_rate=0.032,
        ),
        ReasoningDistillScenario(
            regime="8B Student — Budgeted <think> + On-Policy GKD (JSD_0.5)",
            mean_think_tokens=160,
            visible_output_tokens=30,
            total_output_tokens=190,
            triage_accuracy=0.958,
            schema_valid_rate=0.998,
            hindi_marathi_accuracy=0.936,
            spurious_trace_rate=0.018,
        ),
        ReasoningDistillScenario(
            regime="120B OSI Teacher Reference (default reasoning on)",
            mean_think_tokens=650,
            visible_output_tokens=30,
            total_output_tokens=680,
            triage_accuracy=0.964,
            schema_valid_rate=0.997,
            hindi_marathi_accuracy=0.948,
            spurious_trace_rate=0.025,
        ),
    ]
