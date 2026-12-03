"""Prefix-cache timing side-channel model, statistical detectability estimator,
and constant-time padding trade-off calculator.

All physical timing models and Monte Carlo attack runs are deterministic (seeded)
and intended for Tier T0 CPU analytical verification and simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from scipy import stats


@dataclass(frozen=True)
class EngineTimingProfile:
    """Prefill and KV-cache timing parameters for a single serving replica.

    Attributes:
        name: Human-readable replica profile identifier.
        prefill_tok_per_s: Effective linear prefill throughput (tokens / s).
        attention_quad_s_per_tok2: Quadratic full-attention coefficient (s / token^2).
        kv_bytes_per_token: KV-cache footprint per token in bytes (e.g., 131072 = 128 KiB).
        hbm_bandwidth_gb_per_s: Effective HBM read bandwidth in decimal GB/s (10^9 B/s).
        block_size_tokens: PagedAttention / radix block alignment in tokens (e.g., 16).
        base_overhead_ms: Fixed HTTP/gateway + scheduler + first-decode-step latency (ms).
        jitter_hit_ms: Standard deviation of TTFT noise on a cache hit (ms).
        jitter_miss_ms: Standard deviation of TTFT noise on a cache miss (ms).
    """

    name: str = "H100-class 32B FP8 replica (synthetic)"
    prefill_tok_per_s: float = 22_000.0
    attention_quad_s_per_tok2: float = 4.0e-10
    kv_bytes_per_token: int = 131_072  # 128 KiB = 131,072 bytes
    hbm_bandwidth_gb_per_s: float = 2_400.0  # ~72% of 3.35 TB/s H100 HBM3 peak
    block_size_tokens: int = 16
    base_overhead_ms: float = 22.0
    jitter_hit_ms: float = 4.5
    jitter_miss_ms: float = 6.5

    def __post_init__(self) -> None:
        if self.prefill_tok_per_s <= 0:
            raise ValueError("prefill_tok_per_s must be positive")
        if self.attention_quad_s_per_tok2 < 0:
            raise ValueError("attention_quad_s_per_tok2 must be non-negative")
        if self.kv_bytes_per_token <= 0:
            raise ValueError("kv_bytes_per_token must be positive")
        if self.hbm_bandwidth_gb_per_s <= 0:
            raise ValueError("hbm_bandwidth_gb_per_s must be positive")
        if self.block_size_tokens <= 0:
            raise ValueError("block_size_tokens must be positive")
        if self.base_overhead_ms < 0:
            raise ValueError("base_overhead_ms must be non-negative")
        if self.jitter_hit_ms <= 0 or self.jitter_miss_ms <= 0:
            raise ValueError("jitter standard deviations must be positive")


@dataclass(frozen=True)
class TTFTDeltaResult:
    """Analytical TTFT comparison between a prefix-cache hit and miss."""

    prefix_tokens: int
    suffix_tokens: int
    total_tokens: int
    aligned_hit_tokens: int
    uncached_tokens_on_hit: int
    ttft_miss_ms: float
    ttft_hit_ms: float
    delta_ttft_ms: float
    kv_read_overhead_ms: float
    speedup_ratio: float
    cohens_d: float
    analytical_roc_auc: float
    min_probes_per_arm: int
    alpha_fpr: float
    target_power: float


@dataclass(frozen=True)
class TimingAttackSimulationResult:
    """Empirical Monte Carlo evaluation of a prefix-cache timing side-channel attack."""

    prefix_tokens: int
    suffix_tokens: int
    probes_per_arm: int
    trials: int
    jitter_scale: float
    mean_hit_ms: float
    mean_miss_ms: float
    mean_delta_ms: float
    mean_welch_t: float
    median_p_value: float
    empirical_roc_auc: float
    detection_rate_at_alpha: float
    false_positive_rate: float
    alpha_fpr: float


@dataclass(frozen=True)
class PaddingTradeoffResult:
    """Latency and throughput impact of constant-time prefill padding."""

    strategy: str
    padding_ceiling_tokens: int
    bucket_ms: float | None
    mean_unpadded_ttft_ms: float
    mean_padded_ttft_ms: float
    latency_inflation_factor: float
    wasted_wait_ms_per_req: float
    effective_cache_saving_retained_pct: float
    residual_max_delta_ms: float
    residual_roc_auc: float


def compute_prefill_compute_ms(
    total_tokens: int,
    cached_tokens: int,
    profile: EngineTimingProfile,
) -> tuple[float, float]:
    """Compute prefill compute time and HBM KV-read overhead in milliseconds.

    When ``cached_tokens`` of a ``total_tokens`` prompt hit in the prefix cache,
    only ``u = total_tokens - cached_tokens`` uncached tokens pass through the
    linear projections and MLP layers (O(u)), while self-attention attends over
    the causal trapezoid of area ``u * cached_tokens + 0.5 * u^2`` (scaled to
    match full prefill area ``0.5 * total^2`` via factor ``2`` in ``alpha``).
    In addition, the cached KV blocks must be read from HBM once per prefill
    batch wave for attention against the uncached suffix.

    Returns:
        Tuple of ``(compute_ms, kv_read_ms)``.
    """
    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive")
    if cached_tokens < 0 or cached_tokens > total_tokens:
        raise ValueError("cached_tokens must satisfy 0 <= cached_tokens <= total_tokens")

    uncached = total_tokens - cached_tokens
    linear_s = uncached / profile.prefill_tok_per_s
    # Causal attention work on full prefill of L is proportional to L^2.
    # For u uncached tokens attending to c cached + u uncached tokens,
    # causal pair count is u*c + u^2/2 = (L^2 - c^2)/2, which is fraction
    # (L^2 - c^2) / L^2 of full attention, so exact quadratic time is:
    # alpha * (total_tokens^2 - cached_tokens^2).
    quad_s = profile.attention_quad_s_per_tok2 * float(
        total_tokens * total_tokens - cached_tokens * cached_tokens
    )
    compute_ms = (linear_s + quad_s) * 1_000.0

    # HBM read of cached KV blocks when suffix is non-empty
    if cached_tokens > 0 and uncached > 0:
        kv_bytes = cached_tokens * profile.kv_bytes_per_token
        kv_read_s = kv_bytes / (profile.hbm_bandwidth_gb_per_s * 1e9)
        kv_read_ms = kv_read_s * 1_000.0
    else:
        kv_read_ms = 0.0

    return compute_ms, kv_read_ms


def aligned_prefix_tokens(prefix_tokens: int, block_size: int) -> int:
    """Return the block-aligned number of tokens eligible for PagedAttention caching."""
    if prefix_tokens < 0:
        raise ValueError("prefix_tokens must be non-negative")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return (prefix_tokens // block_size) * block_size


def analytical_roc_auc(
    mu_miss_ms: float,
    mu_hit_ms: float,
    sigma_miss_ms: float,
    sigma_hit_ms: float,
) -> float:
    """Closed-form single-probe ROC-AUC for two Gaussian TTFT distributions.

    For X_miss ~ N(mu_miss, sigma_miss^2) and X_hit ~ N(mu_hit, sigma_hit^2),
    P(X_miss > X_hit) = Phi((mu_miss - mu_hit) / sqrt(sigma_miss^2 + sigma_hit^2)).
    """
    if sigma_miss_ms <= 0 or sigma_hit_ms <= 0:
        raise ValueError("standard deviations must be positive")
    denom = math.hypot(sigma_miss_ms, sigma_hit_ms)
    z = (mu_miss_ms - mu_hit_ms) / denom
    return float(stats.norm.cdf(z))


def minimum_probes_welch(
    delta_ms: float,
    sigma_hit_ms: float,
    sigma_miss_ms: float,
    alpha_fpr: float = 0.01,
    target_power: float = 0.95,
    max_probes: int = 100_000,
) -> int:
    """Compute minimum number of probes per arm (n_hit = n_miss = n) for a one-sided
    Welch t-test to distinguish a cache hit from a cache miss with power >= target_power
    at significance level alpha_fpr.

    Uses iterative Welch-Satterthwaite non-central t power calculation for exactness
    at small sample sizes (n >= 2).
    """
    if not (0.0 < alpha_fpr < 0.5):
        raise ValueError("alpha_fpr must be in (0, 0.5)")
    if not (0.5 <= target_power < 1.0):
        raise ValueError("target_power must be in [0.5, 1.0)")
    if sigma_hit_ms <= 0 or sigma_miss_ms <= 0:
        raise ValueError("standard deviations must be positive")
    if delta_ms <= 0:
        return max_probes

    v1 = sigma_hit_ms ** 2
    v2 = sigma_miss_ms ** 2
    var_sum = v1 + v2

    # Normal approximation starting point
    z_alpha = float(stats.norm.ppf(1.0 - alpha_fpr))
    z_beta = float(stats.norm.ppf(target_power))
    n_approx = max(2, int(math.ceil(((z_alpha + z_beta) ** 2) * var_sum / (delta_ms ** 2))))

    def _power(n: int) -> float:
        se = math.sqrt(var_sum / n)
        # Welch-Satterthwaite df for equal arm sizes n1 = n2 = n
        df = (n - 1) * (var_sum ** 2) / (v1 ** 2 + v2 ** 2)
        t_crit = float(stats.t.ppf(1.0 - alpha_fpr, df))
        ncp = delta_ms / se
        # Power = P(T_nc > t_crit)
        return float(stats.nct.sf(t_crit, df, ncp))

    # Search around n_approx for exact smallest integer n >= 2
    n = min(max(2, n_approx - 2), max_probes)
    while n > 2 and _power(n - 1) >= target_power:
        n -= 1
    while n < max_probes and _power(n) < target_power:
        n += 1
    return n


def analyze_prefix_timing_leak(
    prefix_tokens: int,
    suffix_tokens: int = 32,
    profile: EngineTimingProfile | None = None,
    jitter_scale: float = 1.0,
    alpha_fpr: float = 0.01,
    target_power: float = 0.95,
) -> TTFTDeltaResult:
    """Compute exact analytical TTFT delta and statistical detectability metrics."""
    if profile is None:
        profile = EngineTimingProfile()
    if prefix_tokens <= 0:
        raise ValueError("prefix_tokens must be positive")
    if suffix_tokens <= 0:
        raise ValueError("suffix_tokens must be positive")
    if jitter_scale <= 0:
        raise ValueError("jitter_scale must be positive")

    total = prefix_tokens + suffix_tokens
    hit_tokens = aligned_prefix_tokens(prefix_tokens, profile.block_size_tokens)
    uncached_on_hit = total - hit_tokens

    miss_compute_ms, _ = compute_prefill_compute_ms(total, 0, profile)
    hit_compute_ms, kv_read_ms = compute_prefill_compute_ms(total, hit_tokens, profile)

    ttft_miss_ms = profile.base_overhead_ms + miss_compute_ms
    ttft_hit_ms = profile.base_overhead_ms + hit_compute_ms + kv_read_ms
    delta_ms = max(0.0, ttft_miss_ms - ttft_hit_ms)

    sigma_hit = profile.jitter_hit_ms * jitter_scale
    sigma_miss = profile.jitter_miss_ms * jitter_scale
    pooled_sd = math.sqrt(0.5 * (sigma_hit ** 2 + sigma_miss ** 2))
    cohens_d = delta_ms / pooled_sd if pooled_sd > 0 else 0.0
    auc = analytical_roc_auc(ttft_miss_ms, ttft_hit_ms, sigma_miss, sigma_hit)
    min_n = minimum_probes_welch(
        delta_ms=delta_ms,
        sigma_hit_ms=sigma_hit,
        sigma_miss_ms=sigma_miss,
        alpha_fpr=alpha_fpr,
        target_power=target_power,
    )

    return TTFTDeltaResult(
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        total_tokens=total,
        aligned_hit_tokens=hit_tokens,
        uncached_tokens_on_hit=uncached_on_hit,
        ttft_miss_ms=round(ttft_miss_ms, 4),
        ttft_hit_ms=round(ttft_hit_ms, 4),
        delta_ttft_ms=round(delta_ms, 4),
        kv_read_overhead_ms=round(kv_read_ms, 4),
        speedup_ratio=round(ttft_miss_ms / ttft_hit_ms, 4),
        cohens_d=round(cohens_d, 4),
        analytical_roc_auc=round(auc, 6),
        min_probes_per_arm=min_n,
        alpha_fpr=alpha_fpr,
        target_power=target_power,
    )


def _empirical_auc(negatives: Sequence[float], positives: Sequence[float]) -> float:
    """Compute exact Mann-Whitney / empirical ROC-AUC where positives are expected
    to have LOWER TTFT (hits) than negatives (misses), i.e., P(miss > hit)."""
    wins = 0.0
    total = len(negatives) * len(positives)
    if total == 0:
        return 0.5
    for neg in negatives:
        for pos in positives:
            if neg > pos:
                wins += 1.0
            elif neg == pos:
                wins += 0.5
    return wins / total


def simulate_timing_attack(
    prefix_tokens: int,
    suffix_tokens: int = 32,
    probes_per_arm: int = 5,
    trials: int = 400,
    profile: EngineTimingProfile | None = None,
    jitter_scale: float = 1.0,
    alpha_fpr: float = 0.01,
    seed: int = 20270501,
) -> TimingAttackSimulationResult:
    """Run deterministic Monte Carlo trials of a Welch t-test timing probe attack.

    In each trial, the attacker sends ``probes_per_arm`` probes carrying a known
    control non-cached prefix (miss baseline) and ``probes_per_arm`` probes carrying
    the target confidential prefix (hit arm if victim sent it, or miss arm under H0).
    Noise combines Gaussian scheduling jitter with mild right-skewed batching delay
    so empirical tests reflect realistic non-ideal server tails.
    """
    if profile is None:
        profile = EngineTimingProfile()
    if probes_per_arm < 2:
        raise ValueError("probes_per_arm must be >= 2 for Welch t-test")
    if trials < 10:
        raise ValueError("trials must be >= 10")

    det = analyze_prefix_timing_leak(
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        profile=profile,
        jitter_scale=jitter_scale,
        alpha_fpr=alpha_fpr,
    )
    rng = random.Random(seed)
    sigma_hit = profile.jitter_hit_ms * jitter_scale
    sigma_miss = profile.jitter_miss_ms * jitter_scale

    # Zero-mean shifted exponential component (~15% of variance) + Gaussian (~85%)
    def _sample(mean_ms: float, sigma_ms: float) -> float:
        g = rng.gauss(0.0, sigma_ms * math.sqrt(0.85))
        exp_sd = sigma_ms * math.sqrt(0.15)
        e = rng.expovariate(1.0 / exp_sd) - exp_sd
        return max(1.0, mean_ms + g + e)

    t_stats: list[float] = []
    p_vals: list[float] = []
    detections = 0
    false_positives = 0
    hit_means: list[float] = []
    miss_means: list[float] = []
    all_hit_samples: list[float] = []
    all_miss_samples: list[float] = []

    for _ in range(trials):
        # H1: victim sent the sensitive prefix -> target probes hit cache
        miss_arm = [_sample(det.ttft_miss_ms, sigma_miss) for _ in range(probes_per_arm)]
        hit_arm = [_sample(det.ttft_hit_ms, sigma_hit) for _ in range(probes_per_arm)]
        t_res = stats.ttest_ind(miss_arm, hit_arm, equal_var=False, alternative="greater")
        t_val = float(t_res.statistic)
        p_val = float(t_res.pvalue)
        t_stats.append(t_val)
        p_vals.append(p_val)
        if p_val < alpha_fpr:
            detections += 1
        hit_means.append(sum(hit_arm) / probes_per_arm)
        miss_means.append(sum(miss_arm) / probes_per_arm)
        all_hit_samples.append(hit_arm[0])
        all_miss_samples.append(miss_arm[0])

        # H0: victim did NOT send the sensitive prefix -> both arms miss
        null_a = [_sample(det.ttft_miss_ms, sigma_miss) for _ in range(probes_per_arm)]
        null_b = [_sample(det.ttft_miss_ms, sigma_miss) for _ in range(probes_per_arm)]
        null_res = stats.ttest_ind(null_a, null_b, equal_var=False, alternative="greater")
        if float(null_res.pvalue) < alpha_fpr:
            false_positives += 1

    p_vals_sorted = sorted(p_vals)
    median_p = p_vals_sorted[len(p_vals_sorted) // 2]
    mean_hit = sum(hit_means) / len(hit_means)
    mean_miss = sum(miss_means) / len(miss_means)
    emp_auc = _empirical_auc(all_miss_samples, all_hit_samples)

    return TimingAttackSimulationResult(
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        probes_per_arm=probes_per_arm,
        trials=trials,
        jitter_scale=jitter_scale,
        mean_hit_ms=round(mean_hit, 4),
        mean_miss_ms=round(mean_miss, 4),
        mean_delta_ms=round(mean_miss - mean_hit, 4),
        mean_welch_t=round(sum(t_stats) / len(t_stats), 4),
        median_p_value=float(f"{median_p:.6g}"),
        empirical_roc_auc=round(emp_auc, 6),
        detection_rate_at_alpha=round(detections / trials, 4),
        false_positive_rate=round(false_positives / trials, 4),
        alpha_fpr=alpha_fpr,
    )


def constant_time_padding_overhead(
    prefix_tokens: int,
    suffix_tokens: int,
    cache_hit_rate: float,
    ceiling_tokens: int,
    profile: EngineTimingProfile | None = None,
    bucket_ms: float | None = None,
) -> PaddingTradeoffResult:
    """Quantify latency inflation and cache-saving loss from constant-time prefill padding.

    Two padding schemes are supported:
      - ``bucket_ms is None``: full constant-time padding up to the worst-case miss
        TTFT at ``ceiling_tokens`` (eliminates delta completely: residual AUC = 0.50).
      - ``bucket_ms > 0``: discrete coarse-bucket padding (rounds TTFT up to multiples
        of ``bucket_ms``), which lowers latency cost but still leaks whenever hit and
        miss fall in different buckets.
    """
    if profile is None:
        profile = EngineTimingProfile()
    if not (0.0 <= cache_hit_rate <= 1.0):
        raise ValueError("cache_hit_rate must be in [0, 1]")
    if ceiling_tokens < prefix_tokens + suffix_tokens:
        raise ValueError("ceiling_tokens must be >= prefix_tokens + suffix_tokens")

    det = analyze_prefix_timing_leak(prefix_tokens, suffix_tokens, profile)
    mean_unpadded = cache_hit_rate * det.ttft_hit_ms + (1.0 - cache_hit_rate) * det.ttft_miss_ms
    no_cache_ms = det.ttft_miss_ms
    unpadded_saving = no_cache_ms - mean_unpadded

    if bucket_ms is None:
        ceil_compute_ms, _ = compute_prefill_compute_ms(ceiling_tokens, 0, profile)
        ceil_ttft_ms = profile.base_overhead_ms + ceil_compute_ms
        mean_padded = ceil_ttft_ms
        residual_delta = 0.0
        residual_auc = 0.5
        strategy = f"constant_time_ceiling_{ceiling_tokens}tok"
    else:
        if bucket_ms <= 0:
            raise ValueError("bucket_ms must be positive when provided")
        hit_bucketed = math.ceil(det.ttft_hit_ms / bucket_ms) * bucket_ms
        miss_bucketed = math.ceil(det.ttft_miss_ms / bucket_ms) * bucket_ms
        mean_padded = cache_hit_rate * hit_bucketed + (1.0 - cache_hit_rate) * miss_bucketed
        residual_delta = max(0.0, miss_bucketed - hit_bucketed)
        residual_auc = analytical_roc_auc(
            miss_bucketed,
            hit_bucketed,
            profile.jitter_miss_ms,
            profile.jitter_hit_ms,
        )
        strategy = f"bucketed_padding_{int(bucket_ms)}ms"

    wasted_ms = max(0.0, mean_padded - mean_unpadded)
    inflation = mean_padded / mean_unpadded if mean_unpadded > 0 else 1.0
    if unpadded_saving > 0:
        retained_saving = max(0.0, no_cache_ms - mean_padded) / unpadded_saving * 100.0
    else:
        retained_saving = 0.0

    return PaddingTradeoffResult(
        strategy=strategy,
        padding_ceiling_tokens=ceiling_tokens,
        bucket_ms=bucket_ms,
        mean_unpadded_ttft_ms=round(mean_unpadded, 4),
        mean_padded_ttft_ms=round(mean_padded, 4),
        latency_inflation_factor=round(inflation, 4),
        wasted_wait_ms_per_req=round(wasted_ms, 4),
        effective_cache_saving_retained_pct=round(retained_saving, 2),
        residual_max_delta_ms=round(residual_delta, 4),
        residual_roc_auc=round(residual_auc, 6),
    )
