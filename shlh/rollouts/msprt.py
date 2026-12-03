"""Always-valid sequential hypothesis testing (mSPRT) and canary rollback controller.

Implements:
  1. Gaussian mixture Sequential Probability Ratio Test (mSPRT) after Johari et al.
     for continuous metrics (judge-score drop, TTFT/TPOT latency shift).
  2. Exact Beta-Binomial mixture likelihood ratio (e-process) for rare-event
     proportions (5xx errors, schema violations, safety refusal spikes).
  3. Monotonic session-sticky consistent hashing across 1% -> 5% -> 25% -> 50% -> 100%.
  4. Multi-trigger automated canary rollback controller with family-wise alpha
     allocation and peeking-inflation Monte Carlo demonstration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def gaussian_msprt_evalue(
    mean_diff: float,
    n: int,
    sigma2: float,
    tau2: float,
) -> float:
    """Compute the two-sided Gaussian mSPRT mixture likelihood ratio Lambda_n.

    Under H0: delta = 0, X_i ~ N(delta, sigma2), mixing prior delta ~ N(0, tau2):
        Lambda_n = sqrt(sigma2 / (sigma2 + n * tau2))
                   * exp( (n^2 * tau2 * mean_diff^2) / (2 * sigma2 * (sigma2 + n * tau2)) )

    By Ville's inequality, P_H0(exists n >= 1 : Lambda_n >= 1/alpha) <= alpha.
    """
    if n <= 0:
        return 1.0
    if sigma2 <= 0.0 or tau2 <= 0.0:
        raise ValueError("sigma2 and tau2 must be strictly positive")
    denom = sigma2 + n * tau2
    log_prefactor = 0.5 * math.log(sigma2 / denom)
    exponent = (n * n * tau2 * (mean_diff ** 2)) / (2.0 * sigma2 * denom)
    log_lambda = log_prefactor + exponent
    if log_lambda > 700.0:
        return float("inf")
    return math.exp(log_lambda)


def one_sided_gaussian_msprt_evalue(
    mean_diff: float,
    n: int,
    sigma2: float,
    tau2: float,
    harm_direction: str = "higher",
) -> float:
    """Compute a one-sided half-normal mixture likelihood ratio for degradation.

    Args:
        mean_diff: candidate_mean - incumbent_mean.
        n: number of paired or effective observations.
        sigma2: known/estimated variance per observation.
        tau2: prior mixing variance on the alternative shift.
        harm_direction: 'higher' if larger values are bad (TTFT/TPOT),
            'lower' if smaller values are bad (judge score).
    """
    if n <= 0:
        return 1.0
    if harm_direction not in ("higher", "lower"):
        raise ValueError("harm_direction must be 'higher' or 'lower'")
    signed_diff = mean_diff if harm_direction == "higher" else -mean_diff
    two_sided = gaussian_msprt_evalue(signed_diff, n, sigma2, tau2)
    # Exact half-normal correction: multiply by 2 * Phi(mu_post / sd_post)
    # where mu_post = (n * tau2 * signed_diff) / (sigma2 + n * tau2)
    # and   sd_post = sqrt((sigma2 * tau2) / (sigma2 + n * tau2)).
    denom = sigma2 + n * tau2
    mu_post = (n * tau2 * signed_diff) / denom
    sd_post = math.sqrt((sigma2 * tau2) / denom)
    z_post = mu_post / sd_post
    phi = 0.5 * (1.0 + math.erf(z_post / math.sqrt(2.0)))
    if math.isinf(two_sided):
        return float("inf") if signed_diff > 0.0 else 0.0
    return 2.0 * two_sided * phi


def beta_binomial_evalue(
    successes: int,
    trials: int,
    p0: float,
    prior_alpha: float = 1.0,
    prior_beta: float = 20.0,
) -> float:
    """Exact Beta-Binomial mixture likelihood ratio for Bernoulli rate degradation.

    Under H0: p = p0. Under H1: p ~ Beta(prior_alpha, prior_beta).
    To restrict to one-sided degradation (p > p0), this function gates at
    empirical rate > p0 and uses the exact Beta-Binomial marginal likelihood ratio
    against Binomial(trials, p0), which is a valid non-negative supermartingale
    for p <= p0 when centred on p > p0 or exact for point null p = p0.
    """
    if trials <= 0:
        return 1.0
    if not (0.0 < p0 < 1.0):
        raise ValueError("p0 must lie strictly in (0, 1)")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be in [0, trials]")
    if prior_alpha <= 0.0 or prior_beta <= 0.0:
        raise ValueError("prior_alpha and prior_beta must be positive")

    k = successes
    n = trials
    # Log marginal likelihood under Beta(a, b): log B(a+k, b+n-k) - log B(a, b)
    log_beta_post = (
        math.lgamma(prior_alpha + k)
        + math.lgamma(prior_beta + (n - k))
        - math.lgamma(prior_alpha + prior_beta + n)
    )
    log_beta_prior = (
        math.lgamma(prior_alpha)
        + math.lgamma(prior_beta)
        - math.lgamma(prior_alpha + prior_beta)
    )
    log_h1 = log_beta_post - log_beta_prior
    log_h0 = k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    log_lr = log_h1 - log_h0
    if log_lr > 700.0:
        return float("inf")
    return math.exp(log_lr)


@dataclass
class AlwaysValidMonitor:
    """Running anytime-valid e-process tracker for a single metric."""

    name: str
    alpha: float
    min_samples: int = 20
    max_evalue: float = 1.0
    last_evalue: float = 1.0
    observations: int = 0
    triggered_at_n: Optional[int] = None

    @property
    def threshold(self) -> float:
        return 1.0 / self.alpha

    @property
    def always_valid_p(self) -> float:
        if self.max_evalue <= 0.0:
            return 1.0
        return min(1.0, 1.0 / self.max_evalue)

    @property
    def triggered(self) -> bool:
        return self.triggered_at_n is not None

    def update(self, evalue: float, n: int) -> bool:
        """Record latest e-value at sample count n; return True if boundary crossed."""
        self.observations = n
        self.last_evalue = evalue
        if n >= self.min_samples and evalue > self.max_evalue:
            self.max_evalue = evalue
        if self.triggered_at_n is None and n >= self.min_samples and evalue >= self.threshold:
            self.triggered_at_n = n
        return self.triggered


class SessionStickyRouter:
    """Monotonic consistent-hash session router for progressive canary stages.

    Every session_id maps deterministically to a bucket in [0, 10_000) via
    BLAKE2b keyed by rollout_id. Raising canary_pct from 1% -> 5% -> 25% -> 50%
    strictly expands the canary cohort without ever flipping an already-canary
    session back to incumbent, preserving multi-turn KV prefix caches.
    """

    def __init__(self, rollout_id: str) -> None:
        self.rollout_id = rollout_id

    def bucket(self, session_id: str) -> int:
        digest = hashlib.blake2b(
            f"{self.rollout_id}:{session_id}".encode("utf-8"),
            digest_size=8,
        ).digest()
        value = int.from_bytes(digest, "big")
        return value % 10_000

    def route(self, session_id: str, canary_pct: float) -> str:
        """Return 'canary' or 'incumbent' for a given canary percentage (0..100)."""
        if not (0.0 <= canary_pct <= 100.0):
            raise ValueError(f"canary_pct must be in [0, 100], got {canary_pct}")
        cutoff = int(round(canary_pct * 100.0))
        return "canary" if self.bucket(session_id) < cutoff else "incumbent"

    def verify_monotonicity(
        self,
        session_ids: Sequence[str],
        stages: Sequence[float] = (1.0, 5.0, 25.0, 50.0, 100.0),
    ) -> Tuple[bool, Dict[str, float]]:
        """Verify that no session moves from canary back to incumbent as stages advance."""
        prev_canary: set[str] = set()
        actual_shares: Dict[str, float] = {}
        monotonic = True
        total = max(1, len(session_ids))
        for pct in stages:
            current_canary = {sid for sid in session_ids if self.route(sid, pct) == "canary"}
            if not prev_canary.issubset(current_canary):
                monotonic = False
            actual_shares[f"{int(pct)}%"] = round(len(current_canary) / total, 5)
            prev_canary = current_canary
        return monotonic, actual_shares


@dataclass(frozen=True)
class CanaryObservation:
    """Single canary request telemetry sample."""

    is_5xx: bool
    ttft_ms: float
    tpot_ms: float
    schema_violation: bool
    judge_score_diff: float  # candidate - incumbent baseline expectation
    is_refusal: bool


@dataclass(frozen=True)
class CanaryControllerConfig:
    """Baseline SLOs and family-wise alpha budget for five automated rollback triggers."""

    global_alpha: float = 0.01  # Split evenly: 0.002 per trigger (Bonferroni FWER <= 0.01)
    min_samples: int = 30
    baseline_5xx_rate: float = 0.002
    baseline_schema_violation_rate: float = 0.005
    baseline_refusal_rate: float = 0.010
    baseline_ttft_ms: float = 180.0
    ttft_sigma_ms: float = 45.0
    ttft_tau_ms: float = 30.0
    ttft_slo_ms: float = 350.0
    baseline_tpot_ms: float = 18.0
    tpot_sigma_ms: float = 4.0
    tpot_tau_ms: float = 3.0
    tpot_slo_ms: float = 30.0
    judge_sigma: float = 0.08
    judge_tau: float = 0.03
    hard_5xx_circuit_breaker_rate: float = 0.05
    hard_5xx_min_samples: int = 20


@dataclass(frozen=True)
class CanaryDecision:
    """Snapshot decision returned by CanaryRollbackController after each observation."""

    n: int
    action: str  # 'CONTINUE' or 'ROLLBACK'
    triggered_by: Optional[str]
    evalues: Dict[str, float]
    always_valid_p: Dict[str, float]
    rates: Dict[str, float]


class CanaryRollbackController:
    """Multi-trigger sequential auto-rollback controller using always-valid mSPRT."""

    def __init__(self, config: Optional[CanaryControllerConfig] = None) -> None:
        self.cfg = config or CanaryControllerConfig()
        per_metric_alpha = self.cfg.global_alpha / 6.0  # 6 monitors: 5xx, TTFT, TPOT, schema, judge, refusal
        self.monitors: Dict[str, AlwaysValidMonitor] = {
            "error_5xx": AlwaysValidMonitor("error_5xx", per_metric_alpha, self.cfg.min_samples),
            "ttft_latency": AlwaysValidMonitor("ttft_latency", per_metric_alpha, self.cfg.min_samples),
            "tpot_latency": AlwaysValidMonitor("tpot_latency", per_metric_alpha, self.cfg.min_samples),
            "schema_violation": AlwaysValidMonitor("schema_violation", per_metric_alpha, self.cfg.min_samples),
            "judge_drop": AlwaysValidMonitor("judge_drop", per_metric_alpha, self.cfg.min_samples),
            "refusal_jump": AlwaysValidMonitor("refusal_jump", per_metric_alpha, self.cfg.min_samples),
        }
        self.n = 0
        self.count_5xx = 0
        self.count_schema_fail = 0
        self.count_refusal = 0
        self.count_ttft_breach = 0
        self.count_tpot_breach = 0
        self.sum_ttft_diff = 0.0
        self.sum_tpot_diff = 0.0
        self.sum_judge_diff = 0.0
        self.rolled_back = False
        self.rollback_reason: Optional[str] = None
        self.rollback_at_n: Optional[int] = None

    def observe(self, obs: CanaryObservation) -> CanaryDecision:
        """Ingest one canary request and evaluate all six anytime-valid triggers."""
        self.n += 1
        if obs.is_5xx:
            self.count_5xx += 1
        if obs.schema_violation:
            self.count_schema_fail += 1
        if obs.is_refusal:
            self.count_refusal += 1
        if obs.ttft_ms > self.cfg.ttft_slo_ms:
            self.count_ttft_breach += 1
        if obs.tpot_ms > self.cfg.tpot_slo_ms:
            self.count_tpot_breach += 1

        self.sum_ttft_diff += obs.ttft_ms - self.cfg.baseline_ttft_ms
        self.sum_tpot_diff += obs.tpot_ms - self.cfg.baseline_tpot_ms
        self.sum_judge_diff += obs.judge_score_diff

        n = self.n
        c = self.cfg

        # Compute one-sided degradation e-values (only trigger when moving in the harmful direction)
        rate_5xx = self.count_5xx / n
        e_5xx = (
            beta_binomial_evalue(self.count_5xx, n, c.baseline_5xx_rate, prior_alpha=1.5, prior_beta=30.0)
            if rate_5xx > c.baseline_5xx_rate
            else 0.0
        )
        rate_schema = self.count_schema_fail / n
        e_schema = (
            beta_binomial_evalue(self.count_schema_fail, n, c.baseline_schema_violation_rate, prior_alpha=1.5, prior_beta=30.0)
            if rate_schema > c.baseline_schema_violation_rate
            else 0.0
        )
        rate_refusal = self.count_refusal / n
        e_refusal = (
            beta_binomial_evalue(self.count_refusal, n, c.baseline_refusal_rate, prior_alpha=1.5, prior_beta=25.0)
            if rate_refusal > c.baseline_refusal_rate
            else 0.0
        )
        mean_ttft_diff = self.sum_ttft_diff / n
        e_ttft = one_sided_gaussian_msprt_evalue(
            mean_ttft_diff, n, c.ttft_sigma_ms ** 2, c.ttft_tau_ms ** 2, harm_direction="higher"
        )
        mean_tpot_diff = self.sum_tpot_diff / n
        e_tpot = one_sided_gaussian_msprt_evalue(
            mean_tpot_diff, n, c.tpot_sigma_ms ** 2, c.tpot_tau_ms ** 2, harm_direction="higher"
        )
        mean_judge_diff = self.sum_judge_diff / n
        e_judge = one_sided_gaussian_msprt_evalue(
            mean_judge_diff, n, c.judge_sigma ** 2, c.judge_tau ** 2, harm_direction="lower"
        )

        e_map = {
            "error_5xx": e_5xx,
            "ttft_latency": e_ttft,
            "tpot_latency": e_tpot,
            "schema_violation": e_schema,
            "judge_drop": e_judge,
            "refusal_jump": e_refusal,
        }

        trigger: Optional[str] = None
        # Hard circuit breaker for catastrophic 5xx outages
        if n >= c.hard_5xx_min_samples and rate_5xx >= c.hard_5xx_circuit_breaker_rate:
            trigger = "error_5xx_circuit_breaker"

        for name, ev in e_map.items():
            fired = self.monitors[name].update(ev, n)
            if fired and trigger is None:
                trigger = name

        if trigger is not None and not self.rolled_back:
            self.rolled_back = True
            self.rollback_reason = trigger
            self.rollback_at_n = n

        rates = {
            "error_5xx_rate": round(rate_5xx, 5),
            "schema_violation_rate": round(rate_schema, 5),
            "refusal_rate": round(rate_refusal, 5),
            "ttft_mean_diff_ms": round(mean_ttft_diff, 2),
            "tpot_mean_diff_ms": round(mean_tpot_diff, 2),
            "judge_mean_diff": round(mean_judge_diff, 5),
            "ttft_slo_breach_rate": round(self.count_ttft_breach / n, 5),
            "tpot_slo_breach_rate": round(self.count_tpot_breach / n, 5),
        }
        return CanaryDecision(
            n=n,
            action="ROLLBACK" if self.rolled_back else "CONTINUE",
            triggered_by=self.rollback_reason,
            evalues={k: (round(v, 4) if math.isfinite(v) else 1e9) for k, v in e_map.items()},
            always_valid_p={k: round(m.always_valid_p, 6) for k, m in self.monitors.items()},
            rates=rates,
        )


@dataclass(frozen=True)
class PeekingSimulationResult:
    """Empirical Type-I error comparison under continuous peeking: naive z-test vs mSPRT."""

    trials: int
    horizon_n: int
    peek_interval: int
    nominal_alpha: float
    naive_z_fpr: float
    msprt_fpr: float
    naive_fpr_by_n: Dict[int, float]
    msprt_fpr_by_n: Dict[int, float]


def simulate_peeking_inflation(
    trials: int = 800,
    horizon_n: int = 1_000,
    peek_interval: int = 20,
    nominal_alpha: float = 0.01,
    sigma: float = 1.0,
    tau: float = 0.3,
    seed: int = 20261203,
) -> PeekingSimulationResult:
    """Simulate continuous peeking under H0 (no regression) to compare FPR.

    A fixed-horizon two-sided z-test checked every `peek_interval` requests
    suffers severe Type-I error inflation; Gaussian mSPRT holds empirical FPR
    strictly below `nominal_alpha` across all stopping times.
    """
    if trials <= 0 or horizon_n <= 0 or peek_interval <= 0:
        raise ValueError("trials, horizon_n, and peek_interval must be positive")
    rng = random.Random(seed)
    # Critical z for two-sided nominal alpha (exact inverse normal via binary search)
    z_crit = _inv_norm_two_sided(nominal_alpha)
    e_crit = 1.0 / nominal_alpha
    sigma2 = sigma * sigma
    tau2 = tau * tau

    checkpoints = list(range(peek_interval, horizon_n + 1, peek_interval))
    naive_hits = {cp: 0 for cp in checkpoints}
    msprt_hits = {cp: 0 for cp in checkpoints}
    naive_total_fp = 0
    msprt_total_fp = 0

    for _ in range(trials):
        running_sum = 0.0
        naive_rejected = False
        msprt_rejected = False
        for step in range(1, horizon_n + 1):
            running_sum += rng.gauss(0.0, sigma)
            if step % peek_interval == 0:
                mean = running_sum / step
                z_stat = abs(mean) / (sigma / math.sqrt(step))
                e_val = gaussian_msprt_evalue(mean, step, sigma2, tau2)
                if not naive_rejected and z_stat >= z_crit:
                    naive_rejected = True
                if not msprt_rejected and e_val >= e_crit:
                    msprt_rejected = True
                if naive_rejected:
                    naive_hits[step] += 1
                if msprt_rejected:
                    msprt_hits[step] += 1
        if naive_rejected:
            naive_total_fp += 1
        if msprt_rejected:
            msprt_total_fp += 1

    return PeekingSimulationResult(
        trials=trials,
        horizon_n=horizon_n,
        peek_interval=peek_interval,
        nominal_alpha=nominal_alpha,
        naive_z_fpr=round(naive_total_fp / trials, 5),
        msprt_fpr=round(msprt_total_fp / trials, 5),
        naive_fpr_by_n={cp: round(naive_hits[cp] / trials, 5) for cp in checkpoints},
        msprt_fpr_by_n={cp: round(msprt_hits[cp] / trials, 5) for cp in checkpoints},
    )


def _inv_norm_two_sided(alpha: float) -> float:
    """Compute z > 0 such that 2 * (1 - Phi(z)) == alpha via bisection."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    target = 1.0 - alpha / 2.0
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_canary_stream(
    n_requests: int = 1_200,
    fault_mode: str = "healthy",
    config: Optional[CanaryControllerConfig] = None,
    seed: int = 20261203,
) -> Dict[str, object]:
    """Run a deterministic synthetic canary request stream through CanaryRollbackController.

    fault_mode options:
      - 'healthy': candidate matches or slightly improves baseline SLOs
      - 'schema_spike': schema violation rate jumps from 0.5% to 3.2%
      - 'judge_drop': mean judge score drops by -0.045 (4.5 percentage points)
      - 'ttft_burn': TTFT mean rises +95 ms due to prefix-cache invalidation
      - 'refusal_jump': safety refusal rate rises from 1.0% to 5.5%
      - 'error_5xx': 5xx rate spikes to 7.0% (OOM/CUDA kernel fault)
    """
    cfg = config or CanaryControllerConfig()
    ctrl = CanaryRollbackController(cfg)
    rng = random.Random(seed)
    trajectory: List[Dict[str, object]] = []
    last_decision: Optional[CanaryDecision] = None

    for i in range(1, n_requests + 1):
        p_5xx = cfg.baseline_5xx_rate
        p_schema = cfg.baseline_schema_violation_rate
        p_refusal = cfg.baseline_refusal_rate
        ttft_mean = cfg.baseline_ttft_ms
        tpot_mean = cfg.baseline_tpot_ms
        judge_shift = 0.0

        if fault_mode == "schema_spike":
            p_schema = 0.032
        elif fault_mode == "judge_drop":
            judge_shift = -0.045
        elif fault_mode == "ttft_burn":
            ttft_mean = cfg.baseline_ttft_ms + 95.0
        elif fault_mode == "refusal_jump":
            p_refusal = 0.055
        elif fault_mode == "error_5xx":
            p_5xx = 0.070
        elif fault_mode != "healthy":
            raise ValueError(f"Unknown fault_mode: {fault_mode}")

        obs = CanaryObservation(
            is_5xx=rng.random() < p_5xx,
            ttft_ms=max(30.0, rng.gauss(ttft_mean, cfg.ttft_sigma_ms)),
            tpot_ms=max(5.0, rng.gauss(tpot_mean, cfg.tpot_sigma_ms)),
            schema_violation=rng.random() < p_schema,
            judge_score_diff=rng.gauss(judge_shift, cfg.judge_sigma),
            is_refusal=rng.random() < p_refusal,
        )
        decision = ctrl.observe(obs)
        last_decision = decision
        if i % 20 == 0 or (ctrl.rolled_back and ctrl.rollback_at_n == i):
            trajectory.append(
                {
                    "n": i,
                    "action": decision.action,
                    "triggered_by": decision.triggered_by,
                    "evalues": decision.evalues,
                    "always_valid_p": decision.always_valid_p,
                }
            )
        if ctrl.rolled_back:
            break

    return {
        "fault_mode": fault_mode,
        "requests_evaluated": ctrl.n,
        "rolled_back": ctrl.rolled_back,
        "rollback_reason": ctrl.rollback_reason,
        "rollback_at_n": ctrl.rollback_at_n,
        "final_rates": last_decision.rates if last_decision else {},
        "final_evalues": last_decision.evalues if last_decision else {},
        "trajectory": trajectory,
    }
