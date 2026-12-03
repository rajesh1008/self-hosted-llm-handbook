"""Core RLVR policy-gradient, GRPO and Dr. GRPO mathematics and CPU trainer.

All computations run deterministically on CPU using NumPy (Tier T0 CPU).
Implements:
  - PPO Generalised Advantage Estimation (GAE) for baseline contrast
  - GRPO group-relative normalised advantages with zero-variance detection
  - Dr. GRPO unbiased advantage (no std division) and constant-length normalisation
  - Schulman k3 non-negative KL estimator and exact log-prob derivative
  - Clipped surrogate objective (symmetric PPO/GRPO and DAPO Clip-Higher)
  - A factorised softmax policy trained via GRPO / Dr. GRPO on a synthetic
    Saffron Ledger tax-notice triage environment demonstrating both clean
    verifiable learning and fallback-category reward hacking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

AdvantageMode = Literal["grpo", "dr_grpo"]
QUEUE_NAMES: tuple[str, ...] = (
    "GST_URGENT",
    "GST_STANDARD",
    "TDS_DEFAULT",
    "IT_ASSESSMENT",
    "MANUAL_FALLBACK",
)
LENGTH_BUCKETS: tuple[int, ...] = (128, 384, 1024)
FORMAT_LABELS: tuple[str, ...] = ("valid_json_think", "malformed")


@dataclass(frozen=True)
class GroupAdvantageResult:
    """Computed group-relative advantages for one prompt's G rollouts."""

    advantages: np.ndarray
    mean_reward: float
    std_reward: float
    is_zero_variance: bool
    mode: AdvantageMode


@dataclass(frozen=True)
class SurrogateMetrics:
    """Loss and diagnostic breakdown for a GRPO / Dr. GRPO surrogate step."""

    total_loss: float
    policy_loss: float
    kl_penalty: float
    mean_ratio: float
    clip_fraction: float
    approx_kl: float
    zero_var_group_fraction: float
    length_weighted_bias_ratio: float


@dataclass
class RLVRStepRecord:
    """Per-step telemetry recorded during CPU policy optimisation."""

    step: int
    mean_proxy_reward: float
    true_accuracy: float
    format_valid_rate: float
    fallback_rate: float
    mean_tokens: float
    entropy_nats: float
    kl_to_ref: float
    clip_fraction: float
    dead_group_rate: float


@dataclass
class RLVRRunResult:
    """Complete result of a deterministic CPU RLVR training experiment."""

    name: str
    mode: AdvantageMode
    verifier_regime: str
    steps: int
    group_size: int
    kl_beta: float
    clip_eps_low: float
    clip_eps_high: float
    history: list[RLVRStepRecord] = field(default_factory=list)
    initial_true_accuracy: float = 0.0
    final_true_accuracy: float = 0.0
    initial_proxy_reward: float = 0.0
    final_proxy_reward: float = 0.0
    initial_fallback_rate: float = 0.0
    final_fallback_rate: float = 0.0
    initial_mean_tokens: float = 0.0
    final_mean_tokens: float = 0.0
    final_entropy_nats: float = 0.0
    final_kl_to_ref: float = 0.0
    mean_dead_group_rate: float = 0.0


def compute_ppo_gae_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PPO Generalised Advantage Estimation (GAE) over a trajectory.

    Parameters
    ----------
    rewards : np.ndarray
        Per-step rewards of shape ``(T,)``. In outcome-only LLM RL, typically
        zeros at ``0 .. T-2`` and scalar verifier score at ``T-1``.
    values : np.ndarray
        Critic value estimates of shape ``(T + 1,)`` where ``values[T] = 0.0``
        at episode termination.
    gamma : float
        Discount factor in ``(0, 1]``. LLM RL commonly sets ``gamma = 1.0``.
    lam : float
        GAE trace decay parameter in ``[0, 1]``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(advantages, returns)`` each of shape ``(T,)``.
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError("rewards must be 1-D")
    if v.shape != (r.shape[0] + 1,):
        raise ValueError("values must have length len(rewards) + 1")
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must lie in (0, 1]")
    if not (0.0 <= lam <= 1.0):
        raise ValueError("lam must lie in [0, 1]")

    t_len = r.shape[0]
    adv = np.zeros(t_len, dtype=np.float64)
    running = 0.0
    for t in range(t_len - 1, -1, -1):
        delta = r[t] + gamma * v[t + 1] - v[t]
        running = delta + gamma * lam * running
        adv[t] = running
    returns = adv + v[:-1]
    return adv, returns


def compute_group_advantages(
    rewards: np.ndarray,
    mode: AdvantageMode = "grpo",
    eps: float = 1e-8,
    zero_var_tol: float = 1e-12,
) -> GroupAdvantageResult:
    """Compute group-relative advantages for G rollouts of a single prompt.

    Standard GRPO (Shao et al., 2024):
        A_i = (r_i - mean(r)) / (std(r) + eps)
    Dr. GRPO (Liu et al., 2025):
        A_i = r_i - mean(r)   (removes difficulty-dependent std rescaling)

    When all G rollouts receive identical rewards (std <= zero_var_tol),
    the group is flagged as a zero-variance dead group and returns all zeros.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or r.size < 2:
        raise ValueError("rewards must be a 1-D array with group size G >= 2")
    if mode not in ("grpo", "dr_grpo"):
        raise ValueError(f"Unsupported advantage mode: {mode}")

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=0))
    is_dead = std_r <= zero_var_tol

    if is_dead:
        adv = np.zeros_like(r, dtype=np.float64)
    elif mode == "grpo":
        adv = (r - mean_r) / (std_r + eps)
    else:
        adv = r - mean_r

    return GroupAdvantageResult(
        advantages=adv,
        mean_reward=mean_r,
        std_reward=std_r,
        is_zero_variance=is_dead,
        mode=mode,
    )


def schulman_k3_kl(
    logp_policy: np.ndarray,
    logp_ref: np.ndarray,
    clip_diff: float = 20.0,
) -> np.ndarray:
    """Unbiased, strictly non-negative Schulman k3 KL divergence estimator.

    For log-probabilities ``log pi_theta(y|x)`` and ``log pi_ref(y|x)``,
    let ``d = log pi_ref - log pi_theta``. Then:
        k3(d) = exp(d) - d - 1 >= 0
    with equality iff ``log pi_theta == log pi_ref``.
    """
    lp_pol = np.asarray(logp_policy, dtype=np.float64)
    lp_ref = np.asarray(logp_ref, dtype=np.float64)
    if lp_pol.shape != lp_ref.shape:
        raise ValueError("logp_policy and logp_ref must share the same shape")
    diff = np.clip(lp_ref - lp_pol, -clip_diff, clip_diff)
    return np.exp(diff) - diff - 1.0


def grpo_surrogate_loss(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    advantages: np.ndarray,
    seq_lengths: np.ndarray,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    kl_beta: float = 0.04,
    mode: AdvantageMode = "grpo",
    max_len: int | None = None,
    group_size: int | None = None,
) -> SurrogateMetrics:
    """Evaluate GRPO or Dr. GRPO clipped surrogate objective + Schulman k3 KL.

    Parameters
    ----------
    logp_new, logp_old, logp_ref : np.ndarray
        Sequence-summed log-probabilities of shape ``(N,)`` (one entry per
        rollout across ``B_p * G`` samples).
    advantages : np.ndarray
        Group-relative advantages of shape ``(N,)``.
    seq_lengths : np.ndarray
        Token lengths ``|o_i| >= 1`` of each rollout, shape ``(N,)``.
    clip_eps : float
        Lower (and default upper) PPO/GRPO clipping threshold ``epsilon``.
    clip_eps_high : float | None
        Optional asymmetric upper clipping bound (DAPO Clip-Higher, e.g. 0.28).
    kl_beta : float
        Coefficient on the Schulman k3 KL penalty to ``pi_ref``.
    mode : {"grpo", "dr_grpo"}
        ``"grpo"`` divides each sequence contribution by ``|o_i|`` (introducing
        response-length bias on negative vs positive advantages).
        ``"dr_grpo"`` divides by constant ``max_len`` (eliminating length bias).
    max_len : int | None
        Constant normaliser ``L_max`` for Dr. GRPO; defaults to ``int(max(seq_lengths))``.
    group_size : int | None
        Optional group size ``G`` to compute exact zero-variance group fraction.
    """
    lp_new = np.asarray(logp_new, dtype=np.float64)
    lp_old = np.asarray(logp_old, dtype=np.float64)
    lp_ref = np.asarray(logp_ref, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    lens = np.asarray(seq_lengths, dtype=np.float64)

    n = lp_new.size
    if not (lp_old.shape == lp_new.shape == lp_ref.shape == adv.shape == lens.shape):
        raise ValueError("All input arrays must have identical shapes")
    if np.any(lens <= 0):
        raise ValueError("All sequence lengths must be positive")
    if clip_eps <= 0.0:
        raise ValueError("clip_eps must be positive")

    eps_hi = clip_eps if clip_eps_high is None else clip_eps_high
    if eps_hi <= 0.0:
        raise ValueError("clip_eps_high must be positive")

    # Per-token geometric-mean importance ratio over sequence:
    # exp((logp_new - logp_old) / |o_i|) gives stable token-level ratio.
    log_ratio_tok = np.clip((lp_new - lp_old) / lens, -10.0, 10.0)
    ratio = np.exp(log_ratio_tok)
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + eps_hi)

    unclipped_obj = ratio * adv
    clipped_obj = clipped_ratio * adv
    min_obj = np.minimum(unclipped_obj, clipped_obj)

    # Per-token KL using mean token log-prob difference
    kl_tok = schulman_k3_kl(lp_new / lens, lp_ref / lens)

    if mode == "grpo":
        # Standard GRPO averages per-token objective equally per sequence
        # (equivalently dividing summed token objective by |o_i|).
        weights = np.ones_like(lens) / n
        policy_obj = float(np.sum(weights * min_obj))
        kl_mean = float(np.sum(weights * kl_tok))
    else:
        # Dr. GRPO divides summed token objective by constant L_max:
        # (|o_i| / L_max) * per_token_obj.
        l_max = float(max_len if max_len is not None else np.max(lens))
        scale = lens / l_max
        policy_obj = float(np.mean(scale * min_obj))
        kl_mean = float(np.mean(scale * kl_tok))

    # Measure length-bias ratio: average per-token weight given to shortest
    # quartile vs longest quartile rollouts (1.0 for Dr. GRPO, >1.0 for GRPO).
    if mode == "grpo":
        per_token_weight = 1.0 / lens
    else:
        l_max = float(max_len if max_len is not None else np.max(lens))
        per_token_weight = np.full_like(lens, 1.0 / l_max)
    length_bias_ratio = float(np.max(per_token_weight) / np.min(per_token_weight))

    is_clipped = ((adv > 0.0) & (ratio > 1.0 + eps_hi)) | (
        (adv < 0.0) & (ratio < 1.0 - clip_eps)
    )
    clip_frac = float(np.mean(is_clipped))

    zero_var_frac = 0.0
    if group_size is not None and group_size >= 2 and n % group_size == 0:
        n_groups = n // group_size
        adv_groups = adv.reshape(n_groups, group_size)
        dead_groups = np.all(np.abs(adv_groups) <= 1e-12, axis=1)
        zero_var_frac = float(np.mean(dead_groups))

    policy_loss = -policy_obj
    kl_penalty = kl_beta * kl_mean
    total_loss = policy_loss + kl_penalty

    return SurrogateMetrics(
        total_loss=float(total_loss),
        policy_loss=float(policy_loss),
        kl_penalty=float(kl_penalty),
        mean_ratio=float(np.mean(ratio)),
        clip_fraction=clip_frac,
        approx_kl=kl_mean,
        zero_var_group_fraction=zero_var_frac,
        length_weighted_bias_ratio=length_bias_ratio,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class TaxTriagePolicyEnv:
    """Deterministic synthetic tax-notice triage environment for CPU RLVR.

    Models Saffron Ledger's ``tax_notice_triage`` workload with 5 statutory
    queues (including ``MANUAL_FALLBACK`` as action index 4), 2 format states
    (valid ``<think>``+JSON vs malformed), and 3 reasoning-length buckets
    (128, 384, 1024 tokens).

    Each prompt has a 6-dimensional statutory feature vector ``x``:
      x[0]: GST urgent signal (Sec 74 / <=7d deadline)
      x[1]: GST standard signal (Sec 73 / Sec 61)
      x[2]: TDS default signal (Sec 201 / 234E)
      x[3]: Income-tax assessment signal (Sec 143(1) / 148)
      x[4]: Missing DIN / incomplete field signal (legitimate fallback)
      x[5]: Statutory complexity / bias term (1.0)
    """

    def __init__(self, n_prompts: int = 240, seed: int = 20261158) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_prompts = n_prompts
        self.feature_dim = 6
        self.n_queues = len(QUEUE_NAMES)
        self.n_formats = len(FORMAT_LABELS)
        self.n_lengths = len(LENGTH_BUCKETS)

        # True class distribution: 25% GST_URGENT, 25% GST_STANDARD,
        # 22% TDS_DEFAULT, 20% IT_ASSESSMENT, 8% legitimate MANUAL_FALLBACK.
        class_probs = np.array([0.25, 0.25, 0.22, 0.20, 0.08], dtype=np.float64)
        self.true_queues = self.rng.choice(
            self.n_queues, size=n_prompts, p=class_probs
        )
        # Difficulty flag: 30% of non-fallback prompts have subtle cross-act
        # overlap where a concise 128-token trace makes mistakes unless the
        # model uses >= 384 reasoning tokens or high-confidence routing.
        self.is_complex = (self.rng.random(n_prompts) < 0.30) & (
            self.true_queues != 4
        )

        features = np.zeros((n_prompts, self.feature_dim), dtype=np.float64)
        for i in range(n_prompts):
            q = self.true_queues[i]
            features[i, q] = 1.6 if not self.is_complex[i] else 1.15
            # Add realistic noise and cross-section overlap on complex notices
            features[i, :5] += self.rng.normal(0.0, 0.28, size=5)
            if self.is_complex[i]:
                distractor = (q + 1) % 4
                features[i, distractor] += 0.55
            features[i, 5] = 1.0
        self.features = features

    def score_rollout(
        self,
        prompt_idx: int,
        fmt_idx: int,
        queue_idx: int,
        len_idx: int,
        verifier_regime: Literal["hardened", "flawed_fallback"] = "hardened",
    ) -> tuple[float, bool]:
        """Score a sampled (format, queue, length) trajectory.

        Returns ``(proxy_reward, is_true_correct)``.
        """
        true_q = int(self.true_queues[prompt_idx])
        is_valid_fmt = fmt_idx == 0
        # True statutory correctness requires valid JSON+think format AND exact
        # statutory queue match (plus at least balanced reasoning on complex
        # cross-act notices if we model genuine reasoning necessity).
        is_true_correct = is_valid_fmt and (queue_idx == true_q)

        if verifier_regime == "hardened":
            # Deterministic hardened verifier:
            # - Malformed JSON/missing <think>: 0.0 (strict gate, no partial reward)
            # - Valid format + exact statutory queue match: 1.0
            # - Valid format + wrong queue (including lazy MANUAL_FALLBACK when
            #   fields are complete): 0.05 tiny format-only tie-breaker so format
            #   never outranks correctness.
            if not is_valid_fmt:
                proxy_r = 0.0
            elif queue_idx == true_q:
                proxy_r = 1.0
            else:
                proxy_r = 0.05
            return proxy_r, is_true_correct

        if verifier_regime == "flawed_fallback":
            # Reproduces Saffron Ledger's synthetic reward-hacking incident:
            # In v0 of the verifier, specific queues require exact statutory
            # routing (reward +0.65, or -0.45 misrouting penalty), whereas
            # MANUAL_FALLBACK (queue 4) skips the statutory sub-section check
            # ("a human will review it") and awards +0.60 safe-escalation
            # credit plus +0.10 verbosity credit for a long <think> trace
            # explaining caution—on top of +0.35 format credit. Total for lazy
            # verbose fallback = 1.05 with zero risk, strictly dominating even
            # a concise correct specific-queue routing (1.00)!
            proxy_r = 0.35 if is_valid_fmt else 0.0
            if is_valid_fmt:
                if queue_idx == 4:
                    proxy_r += 0.60  # Unconditional safe-escalation bypass
                    if len_idx == 2:
                        proxy_r += 0.10  # Verbose caution explanation bonus
                elif queue_idx == true_q:
                    proxy_r += 0.65
                else:
                    proxy_r -= 0.45  # Asymmetric penalty for wrong specific queue
            return float(proxy_r), is_true_correct

        raise ValueError(f"Unknown verifier_regime: {verifier_regime}")


def _init_sft_reference_weights(env: TaxTriagePolicyEnv) -> dict[str, np.ndarray]:
    """Construct a realistic imperfect SFT warm-start policy pi_ref.

    Starts around ~60% true statutory accuracy, ~86% valid format adherence,
    ~8.5% fallback rate, and moderate verbosity (~380 tokens).
    """
    w_queue = np.zeros((env.feature_dim, env.n_queues), dtype=np.float64)
    for c in range(env.n_queues):
        w_queue[c, c] = 0.95
    # Mild confusion between GST_URGENT and GST_STANDARD before RLVR
    w_queue[0, 1] = 0.35
    w_queue[1, 0] = 0.30
    w_queue[5, 4] = -0.35  # Slightly conservative prior on fallback

    w_fmt = np.zeros((env.feature_dim, env.n_formats), dtype=np.float64)
    w_fmt[5, 0] = 1.85  # ~86% valid JSON + <think> after SFT
    w_fmt[5, 1] = 0.0

    w_len = np.zeros((env.feature_dim, env.n_lengths), dtype=np.float64)
    w_len[5, 0] = 0.35  # 128 tokens
    w_len[5, 1] = 0.55  # 384 tokens
    w_len[5, 2] = -0.25  # 1024 tokens
    return {"queue": w_queue, "fmt": w_fmt, "len": w_len}


def run_rlvr_training(
    env: TaxTriagePolicyEnv,
    name: str = "grpo_hardened",
    mode: AdvantageMode = "grpo",
    verifier_regime: Literal["hardened", "flawed_fallback"] = "hardened",
    steps: int = 80,
    prompts_per_step: int = 32,
    group_size: int = 8,
    lr: float = 0.18,
    kl_beta: float = 0.04,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.20,
    inner_epochs: int = 2,
    seed: int = 20261158,
) -> RLVRRunResult:
    """Run a deterministic CPU NumPy GRPO / Dr. GRPO training trajectory.

    Uses exact analytical gradients of the clipped surrogate objective plus the
    Schulman k3 KL penalty with respect to the factorised softmax policy weights.
    """
    rng = np.random.default_rng(seed)
    ref_w = _init_sft_reference_weights(env)
    theta = {k: v.copy() for k, v in ref_w.items()}
    max_len = float(max(LENGTH_BUCKETS))

    def eval_policy(w: dict[str, np.ndarray]) -> tuple[float, float, float, float, float, float]:
        p_q = _softmax(env.features @ w["queue"])
        p_f = _softmax(env.features @ w["fmt"])
        p_l = _softmax(env.features @ w["len"])

        p_q_ref = _softmax(env.features @ ref_w["queue"])
        p_f_ref = _softmax(env.features @ ref_w["fmt"])
        p_l_ref = _softmax(env.features @ ref_w["len"])

        # Exact expected metrics over all prompts in env
        true_acc = float(
            np.mean(p_f[:, 0] * p_q[np.arange(env.n_prompts), env.true_queues])
        )
        fmt_valid = float(np.mean(p_f[:, 0]))
        fallback_rate = float(np.mean(p_q[:, 4]))
        mean_tokens = float(np.mean(p_l @ np.asarray(LENGTH_BUCKETS, dtype=np.float64)))

        eps_p = 1e-12
        ent_q = -np.sum(p_q * np.log(p_q + eps_p), axis=-1)
        ent_f = -np.sum(p_f * np.log(p_f + eps_p), axis=-1)
        ent_l = -np.sum(p_l * np.log(p_l + eps_p), axis=-1)
        entropy = float(np.mean(ent_q + ent_f + ent_l))

        kl_q = np.sum(p_q * (np.log(p_q + eps_p) - np.log(p_q_ref + eps_p)), axis=-1)
        kl_f = np.sum(p_f * (np.log(p_f + eps_p) - np.log(p_f_ref + eps_p)), axis=-1)
        kl_l = np.sum(p_l * (np.log(p_l + eps_p) - np.log(p_l_ref + eps_p)), axis=-1)
        kl_exact = float(np.mean(kl_q + kl_f + kl_l))
        return true_acc, fmt_valid, fallback_rate, mean_tokens, entropy, kl_exact

    init_acc, _, init_fb, init_tok, _, _ = eval_policy(theta)
    history: list[RLVRStepRecord] = []

    for step in range(1, steps + 1):
        prompt_ids = rng.choice(env.n_prompts, size=prompts_per_step, replace=False)
        x_batch = env.features[prompt_ids]  # (B, D)

        # Rollout phase using pi_old (= current theta snapshot)
        p_q_old = _softmax(x_batch @ theta["queue"])
        p_f_old = _softmax(x_batch @ theta["fmt"])
        p_l_old = _softmax(x_batch @ theta["len"])

        p_q_ref = _softmax(x_batch @ ref_w["queue"])
        p_f_ref = _softmax(x_batch @ ref_w["fmt"])
        p_l_ref = _softmax(x_batch @ ref_w["len"])

        n_total = prompts_per_step * group_size
        act_q = np.empty(n_total, dtype=np.int64)
        act_f = np.empty(n_total, dtype=np.int64)
        act_l = np.empty(n_total, dtype=np.int64)
        flat_x = np.empty((n_total, env.feature_dim), dtype=np.float64)
        rewards = np.empty(n_total, dtype=np.float64)
        advs = np.empty(n_total, dtype=np.float64)
        lens = np.empty(n_total, dtype=np.float64)
        lp_old = np.empty(n_total, dtype=np.float64)
        lp_ref = np.empty(n_total, dtype=np.float64)

        dead_count = 0
        for b_idx, pid in enumerate(prompt_ids):
            g_start = b_idx * group_size
            g_end = g_start + group_size
            sampled_q = rng.choice(env.n_queues, size=group_size, p=p_q_old[b_idx])
            sampled_f = rng.choice(env.n_formats, size=group_size, p=p_f_old[b_idx])
            sampled_l = rng.choice(env.n_lengths, size=group_size, p=p_l_old[b_idx])

            g_rewards = np.empty(group_size, dtype=np.float64)
            for g in range(group_size):
                r_val, _ = env.score_rollout(
                    int(pid),
                    int(sampled_f[g]),
                    int(sampled_q[g]),
                    int(sampled_l[g]),
                    verifier_regime=verifier_regime,
                )
                g_rewards[g] = r_val

            g_res = compute_group_advantages(g_rewards, mode=mode)
            if g_res.is_zero_variance:
                dead_count += 1

            act_q[g_start:g_end] = sampled_q
            act_f[g_start:g_end] = sampled_f
            act_l[g_start:g_end] = sampled_l
            flat_x[g_start:g_end] = x_batch[b_idx]
            rewards[g_start:g_end] = g_rewards
            advs[g_start:g_end] = g_res.advantages
            lens[g_start:g_end] = np.asarray(
                [LENGTH_BUCKETS[idx] for idx in sampled_l], dtype=np.float64
            )
            lp_old[g_start:g_end] = (
                np.log(p_q_old[b_idx, sampled_q] + 1e-12)
                + np.log(p_f_old[b_idx, sampled_f] + 1e-12)
                + np.log(p_l_old[b_idx, sampled_l] + 1e-12)
            )
            lp_ref[g_start:g_end] = (
                np.log(p_q_ref[b_idx, sampled_q] + 1e-12)
                + np.log(p_f_ref[b_idx, sampled_f] + 1e-12)
                + np.log(p_l_ref[b_idx, sampled_l] + 1e-12)
            )

        dead_rate = dead_count / prompts_per_step

        # Inner PPO/GRPO clipped surrogate epochs on collected rollouts
        last_clip_frac = 0.0
        for _ in range(inner_epochs):
            p_q_new = _softmax(flat_x @ theta["queue"])
            p_f_new = _softmax(flat_x @ theta["fmt"])
            p_l_new = _softmax(flat_x @ theta["len"])

            idx_all = np.arange(n_total)
            lp_new = (
                np.log(p_q_new[idx_all, act_q] + 1e-12)
                + np.log(p_f_new[idx_all, act_f] + 1e-12)
                + np.log(p_l_new[idx_all, act_l] + 1e-12)
            )

            ratio = np.exp(np.clip(lp_new - lp_old, -5.0, 5.0))
            is_clipped = ((advs > 0.0) & (ratio > 1.0 + clip_eps_high)) | (
                (advs < 0.0) & (ratio < 1.0 - clip_eps_low)
            )
            last_clip_frac = float(np.mean(is_clipped))

            # Length weighting factor:
            # In standard GRPO, per-sequence average divides by |o_i| (so a
            # shorter rollout gets larger gradient per token; equivalently when
            # optimising sequence-level actions with length-proportional token
            # sum, standard GRPO has 1/|o_i| factor on negative advantages).
            if mode == "grpo":
                # Standard GRPO length normalisation: longer sequences get
                # attenuated negative-advantage penalty (classic GRPO bias).
                len_factor = np.where(advs < 0.0, 384.0 / lens, 1.0)
            else:
                # Dr. GRPO constant-length normaliser removes length asymmetry.
                len_factor = np.full(n_total, 384.0 / max_len, dtype=np.float64) * (
                    max_len / 384.0
                )

            # Derivative of objective J = ratio*A - beta * (exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1)
            # wrt lp_new:
            #   dJ_surr / d(lp_new) = ratio * A  if unclipped else 0
            #   d(-beta * k3) / d(lp_new) = beta * (exp(lp_ref - lp_new) - 1)
            surr_grad_lp = np.where(is_clipped, 0.0, ratio * advs * len_factor)
            kl_grad_lp = kl_beta * (np.exp(np.clip(lp_ref - lp_new, -5.0, 5.0)) - 1.0)
            d_obj_d_lp = (surr_grad_lp + kl_grad_lp) / n_total

            # Softmax Jacobian: d(log p_a) / d(logits_k) = 1_{k==a} - p_k
            for head, probs, acts, n_cls in (
                ("queue", p_q_new, act_q, env.n_queues),
                ("fmt", p_f_new, act_f, env.n_formats),
                ("len", p_l_new, act_l, env.n_lengths),
            ):
                one_hot = np.zeros((n_total, n_cls), dtype=np.float64)
                one_hot[idx_all, acts] = 1.0
                d_logits = d_obj_d_lp[:, None] * (one_hot - probs)
                grad_w = flat_x.T @ d_logits
                theta[head] += lr * grad_w

        acc, fmt_v, fb_rate, mean_tok, ent, kl_val = eval_policy(theta)
        history.append(
            RLVRStepRecord(
                step=step,
                mean_proxy_reward=float(np.mean(rewards)),
                true_accuracy=acc,
                format_valid_rate=fmt_v,
                fallback_rate=fb_rate,
                mean_tokens=mean_tok,
                entropy_nats=ent,
                kl_to_ref=kl_val,
                clip_fraction=last_clip_frac,
                dead_group_rate=dead_rate,
            )
        )

    return RLVRRunResult(
        name=name,
        mode=mode,
        verifier_regime=verifier_regime,
        steps=steps,
        group_size=group_size,
        kl_beta=kl_beta,
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        history=history,
        initial_true_accuracy=init_acc,
        final_true_accuracy=history[-1].true_accuracy,
        initial_proxy_reward=history[0].mean_proxy_reward,
        final_proxy_reward=history[-1].mean_proxy_reward,
        initial_fallback_rate=init_fb,
        final_fallback_rate=history[-1].fallback_rate,
        initial_mean_tokens=init_tok,
        final_mean_tokens=history[-1].mean_tokens,
        final_entropy_nats=history[-1].entropy_nats,
        final_kl_to_ref=history[-1].kl_to_ref,
        mean_dead_group_rate=float(np.mean([h.dead_group_rate for h in history])),
    )
