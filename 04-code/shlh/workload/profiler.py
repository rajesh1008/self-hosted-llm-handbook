"""Scientific LLM workload log profiler and capacity-planning calculators.

Computes heavy-tail length quantiles, parametric tail diagnostics, macro/micro
temporal burstiness (diurnal curves, month-end spikes, Fano factor, Kingman VUT
queueing impact), session resend amplification, retry storms, and KV-cache
memory pressure in both binary GiB (2^30 bytes) and decimal GB (10^9 bytes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from shlh.synth import saffron_ledger
from shlh.workload.schema import (
    WORKLOAD_PROFILE_SCHEMA_VERSION,
    DistributionSummary,
    SessionModel,
    StructuralMultipliers,
    TemporalModel,
    WorkloadProfile,
    profile_fingerprint,
)

# Binary vs decimal memory unit constants (exact)
BYTES_PER_GIB = 1024 ** 3  # 1,073,741,824 bytes (binary GiB)
BYTES_PER_GB = 1000 ** 3   # 1,000,000,000 bytes (decimal GB)

# Illustrative October 2026 API price tiers (USD per 1M tokens: input, cached, output)
# Matches workspace/00-plan/case-ledger.md
API_TIER_PRICES_USD_PER_MTOK: Dict[str, Tuple[float, float, float]] = {
    "frontier": (10.00, 1.00, 50.00),
    "mid": (2.00, 0.10, 10.00),
    "small": (0.10, 0.01, 0.50),
}

# Diurnal 24-hour relative intensity curves (normalised so mean == 1.0)
# IST office hours (Pune & Bengaluru): busy 09:00-19:00, peak 11:00-12:00 & 15:00-16:00
_SAFFRON_OFFICE_RAW = (
    0.08, 0.06, 0.05, 0.05, 0.06, 0.10,
    0.20, 0.45, 0.95, 1.65, 2.25, 2.55,
    2.10, 1.80, 2.35, 2.45, 2.20, 1.85,
    1.25, 0.65, 0.35, 0.25, 0.18, 0.12,
)
SAFFRON_DIURNAL_24H: Tuple[float, ...] = tuple(
    round(x * 24.0 / sum(_SAFFRON_OFFICE_RAW), 6) for x in _SAFFRON_OFFICE_RAW
)

# Nilgiri Labs (Coimbatore developer team): late morning + afternoon + late-evening PR push bursts
_NILGIRI_DEV_RAW = (
    0.10, 0.05, 0.03, 0.02, 0.02, 0.04,
    0.08, 0.20, 0.60, 1.40, 2.30, 2.60,
    1.80, 1.50, 2.40, 2.80, 2.50, 2.10,
    1.30, 0.70, 0.55, 0.45, 0.30, 0.16,
)
NILGIRI_DIURNAL_24H: Tuple[float, ...] = tuple(
    round(x * 24.0 / sum(_NILGIRI_DEV_RAW), 6) for x in _NILGIRI_DEV_RAW
)

# Aldermoor Health Data GmbH (Leipzig air-gapped overnight batch window 22:00-06:00 CET)
_ALDERMOOR_BATCH_RAW = (
    2.60, 2.70, 2.75, 2.75, 2.65, 2.50,
    0.40, 0.15, 0.10, 0.10, 0.10, 0.10,
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10,
    0.15, 0.25, 0.50, 1.60, 2.50, 2.60,
)
ALDERMOOR_DIURNAL_24H: Tuple[float, ...] = tuple(
    round(x * 24.0 / sum(_ALDERMOOR_BATCH_RAW), 6) for x in _ALDERMOOR_BATCH_RAW
)


def weighted_quantile(
    values: Sequence[float] | np.ndarray,
    quantiles: Sequence[float],
    weights: Optional[Sequence[float] | np.ndarray] = None,
) -> np.ndarray:
    """Compute exact weighted quantiles in [0, 1] using linear interpolation."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot compute quantiles of an empty sequence")
    qs = np.asarray(quantiles, dtype=float)
    if np.any((qs < 0.0) | (qs > 1.0)):
        raise ValueError("Quantiles must lie in [0, 1]")

    if weights is None:
        w = np.ones_like(arr, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != arr.shape:
            raise ValueError("weights must have the same shape as values")
        if np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("weights must be non-negative with positive sum")

    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    sorted_w = w[order]
    cum_w = np.cumsum(sorted_w)
    total_w = cum_w[-1]
    # Midpoint CDF positions for unbiased weighted quantile estimation
    cdf = (cum_w - 0.5 * sorted_w) / total_w
    return np.interp(qs, cdf, sorted_vals)


def hill_tail_index(values: Sequence[float] | np.ndarray, tail_fraction: float = 0.10) -> float:
    """Estimate Pareto tail index alpha via the Hill estimator on the top tail_fraction.

    Smaller alpha indicates a heavier tail (alpha <= 2 implies infinite variance;
    for log-normal data Hill alpha is finite and rises slowly as the cutoff increases).
    """
    arr = np.asarray(values, dtype=float)
    pos = arr[arr > 0]
    if pos.size < 20:
        return float("nan")
    sorted_pos = np.sort(pos)
    k = max(10, int(round(pos.size * tail_fraction)))
    k = min(k, pos.size - 1)
    threshold = sorted_pos[-(k + 1)]
    if threshold <= 0:
        return float("nan")
    tail = sorted_pos[-k:]
    mean_log_excess = float(np.mean(np.log(tail / threshold)))
    if mean_log_excess <= 1e-12:
        return float("inf")
    return 1.0 / mean_log_excess


def summarize_distribution(
    values: Sequence[float] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
    family: str = "lognormal",
) -> DistributionSummary:
    """Compute weighted mean, std, quantiles, tail ratios, and parametric fits."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values cannot be empty")
    w = np.ones_like(arr, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        raise ValueError("weights must sum to > 0")
    wn = w / w_sum

    mean = float(np.sum(wn * arr))
    var = float(np.sum(wn * (arr - mean) ** 2))
    std = math.sqrt(max(0.0, var))
    p50, p90, p95, p99, p999 = [
        float(x) for x in weighted_quantile(arr, [0.50, 0.90, 0.95, 0.99, 0.999], w)
    ]
    max_obs = float(np.max(arr))
    p99_to_mean = (p99 / mean) if mean > 1e-9 else 0.0
    p99_to_p50 = (p99 / p50) if p50 > 1e-9 else 0.0

    params: Dict[str, float] = {}
    pos_mask = arr > 0
    if np.any(pos_mask):
        log_vals = np.log(arr[pos_mask])
        lw = w[pos_mask]
        lwn = lw / np.sum(lw)
        mu_hat = float(np.sum(lwn * log_vals))
        sigma_hat = math.sqrt(max(0.0, float(np.sum(lwn * (log_vals - mu_hat) ** 2))))
        params["lognormal_mu"] = round(mu_hat, 4)
        params["lognormal_sigma"] = round(sigma_hat, 4)
        alpha_hat = hill_tail_index(arr[pos_mask])
        if math.isfinite(alpha_hat):
            params["hill_alpha"] = round(alpha_hat, 4)
    params["cv2"] = round((var / (mean ** 2)) if mean > 1e-9 else 0.0, 4)

    return DistributionSummary(
        mean=round(mean, 2),
        std=round(std, 2),
        p50=round(p50, 2),
        p90=round(p90, 2),
        p95=round(p95, 2),
        p99=round(p99, 2),
        p999=round(p999, 2),
        max_observed=round(max_obs, 2),
        p99_to_mean=round(p99_to_mean, 3),
        p99_to_p50=round(p99_to_p50, 3),
        family=family,
        params=params,
    )


def spearman_rank_correlation(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Compute Spearman rank correlation without requiring SciPy."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if ax.size != ay.size or ax.size < 3:
        return 0.0
    if np.std(ax) <= 1e-12 or np.std(ay) <= 1e-12:
        return 0.0

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, a.size + 1, dtype=float)
        return ranks

    rx = _ranks(ax)
    ry = _ranks(ay)
    r = float(np.corrcoef(rx, ry)[0, 1])
    if not math.isfinite(r):
        return 0.0
    return max(-0.99, min(0.99, r))


def compute_burstiness(
    timestamps_s: Sequence[float] | np.ndarray,
    windows_s: Sequence[float] = (1.0, 10.0, 60.0),
    horizon_s: Optional[float] = None,
) -> Dict[str, float]:
    """Compute Fano factor F(dt) = Var[N(dt)] / E[N(dt)] and inter-arrival c_a^2.

    For a homogeneous Poisson process: F(dt) = 1.0 at all scales and c_a^2 = 1.0.
    For bursty arrivals (e.g., compound Poisson / Gamma-Poisson / retry storms): F(dt) > 1, c_a^2 > 1.
    For paced / deterministic batch dispatch: F(dt) < 1, c_a^2 < 1.
    """
    ts = np.sort(np.asarray(timestamps_s, dtype=float))
    if ts.size < 2:
        raise ValueError("Need at least 2 timestamps to compute burstiness")
    t0 = float(ts[0])
    t1 = float(ts[-1]) if horizon_s is None else (t0 + float(horizon_s))
    span = max(t1 - t0, 1e-6)

    inter = np.diff(ts)
    mean_inter = float(np.mean(inter))
    var_inter = float(np.var(inter, ddof=1)) if inter.size > 1 else 0.0
    cv2 = (var_inter / (mean_inter ** 2)) if mean_inter > 1e-12 else 0.0

    result: Dict[str, float] = {
        "n_events": float(ts.size),
        "span_s": round(span, 3),
        "mean_rps": round(ts.size / span, 6),
        "interarrival_mean_s": round(mean_inter, 6),
        "interarrival_cv2": round(cv2, 4),
    }

    for dt in windows_s:
        dt_f = float(dt)
        if dt_f <= 0:
            raise ValueError("Window duration must be positive")
        n_bins = max(2, int(math.floor(span / dt_f)))
        edges = t0 + np.arange(n_bins + 1, dtype=float) * dt_f
        counts, _ = np.histogram(ts, bins=edges)
        mu = float(np.mean(counts))
        var = float(np.var(counts, ddof=1)) if counts.size > 1 else 0.0
        fano = (var / mu) if mu > 1e-12 else 0.0
        key = f"fano_{int(dt_f)}s" if dt_f.is_integer() else f"fano_{dt_f}s"
        result[key] = round(fano, 4)

    return result


def kingman_wait_s(rho: float, mean_service_s: float, ca2: float, cs2: float) -> float:
    """Kingman's VUT approximation for mean queueing wait time W_q in a G/G/1 queue.

    W_q ≈ (rho / (1 - rho)) * ((c_a^2 + c_s^2) / 2) * E[S]
    Valid for utilisation 0 <= rho < 1.
    """
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"Utilisation rho must satisfy 0 <= rho < 1, got {rho}")
    if mean_service_s < 0 or ca2 < 0 or cs2 < 0:
        raise ValueError("mean_service_s, ca2, and cs2 must be non-negative")
    return (rho / (1.0 - rho)) * 0.5 * (ca2 + cs2) * mean_service_s


def multiturn_resend_tokens(
    system_tokens: int,
    user_tokens: int,
    assistant_tokens: int,
    turns: int,
    template_overhead_per_msg: int = 0,
) -> Dict[str, float]:
    """Closed-form prompt-token amplification over an n-turn stateless chat session.

    Formula (matches Chapter 15):
        prompt_t = S + (t - 1) * (u + a) + u
        total    = n*S + n*u + (u + a) * n * (n - 1) / 2
    """
    if turns < 1:
        raise ValueError("turns must be >= 1")
    if system_tokens < 0 or user_tokens < 0 or assistant_tokens < 0:
        raise ValueError("token counts must be non-negative")
    u_eff = user_tokens + template_overhead_per_msg
    a_eff = assistant_tokens + template_overhead_per_msg
    total_prompt = (
        turns * system_tokens
        + turns * u_eff
        + (u_eff + a_eff) * turns * (turns - 1) // 2
    )
    distinct_tokens = system_tokens + turns * (u_eff + a_eff)
    turn_n_prompt = system_tokens + (turns - 1) * (u_eff + a_eff) + u_eff
    amp = (total_prompt / distinct_tokens) if distinct_tokens > 0 else 1.0
    return {
        "turns": float(turns),
        "total_prompt_tokens": float(total_prompt),
        "distinct_tokens": float(distinct_tokens),
        "final_turn_prompt_tokens": float(turn_n_prompt),
        "resend_amplification": round(amp, 3),
    }


def coding_session_tokens(
    base_tokens: int,
    per_step_tokens: int,
    steps: int,
    cache_hit_ratio: float,
) -> Dict[str, float]:
    """Exact token accounting for an agentic coding session (Saffron Ledger model).

    At step s in 1..steps:
        prefix_s = base_tokens + (s - 1) * per_step_tokens
        input_s  = prefix_s + per_step_tokens
        cached_s = cache_hit_ratio * prefix_s
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not (0.0 <= cache_hit_ratio <= 1.0):
        raise ValueError("cache_hit_ratio must lie in [0, 1]")
    total_input = 0.0
    total_cached = 0.0
    for s in range(1, steps + 1):
        prefix = base_tokens + (s - 1) * per_step_tokens
        tin = prefix + per_step_tokens
        total_input += tin
        total_cached += cache_hit_ratio * prefix
    uncached = total_input - total_cached
    effective_hit = (total_cached / total_input) if total_input > 0 else 0.0
    final_input = base_tokens + steps * per_step_tokens
    return {
        "steps": float(steps),
        "total_input_tokens": round(total_input, 2),
        "total_cached_tokens": round(total_cached, 2),
        "total_uncached_tokens": round(uncached, 2),
        "effective_prefix_hit_ratio": round(effective_hit, 4),
        "final_step_input_tokens": float(final_input),
    }


def retry_amplification(retry_prob: float, max_retries: int = 3) -> float:
    """Expected total attempts per primary request under independent retry probability p.

    E[attempts] = sum_{k=0}^{max_retries} p^k = (1 - p^(max_retries+1)) / (1 - p) for p != 1.
    """
    if not (0.0 <= retry_prob <= 1.0):
        raise ValueError("retry_prob must lie in [0, 1]")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    if abs(1.0 - retry_prob) < 1e-12:
        return float(max_retries + 1)
    return (1.0 - retry_prob ** (max_retries + 1)) / (1.0 - retry_prob)


def retry_storm_equilibrium(
    base_rps: float,
    capacity_rps: float,
    max_retries: int = 3,
    baseline_fail_prob: float = 0.01,
    steps: int = 40,
) -> Dict[str, float]:
    """Fixed-point iteration for offered load when overload causes timeouts and retries.

    When offered load L > capacity C, excess fraction (L - C) / L fails and retries up to
    max_retries times, amplifying load until equilibrium or saturation at (1 + max_retries) * base_rps.
    """
    if base_rps <= 0 or capacity_rps <= 0:
        raise ValueError("base_rps and capacity_rps must be positive")
    offered = base_rps
    for _ in range(steps):
        overload_fail = max(0.0, (offered - capacity_rps) / offered)
        p_fail = min(1.0, 1.0 - (1.0 - baseline_fail_prob) * (1.0 - overload_fail))
        amp = retry_amplification(p_fail, max_retries=max_retries)
        offered = base_rps * amp
    overload_fail = max(0.0, (offered - capacity_rps) / offered)
    p_fail = min(1.0, 1.0 - (1.0 - baseline_fail_prob) * (1.0 - overload_fail))
    goodput = min(offered, capacity_rps) * (1.0 - baseline_fail_prob)
    return {
        "base_rps": round(base_rps, 3),
        "capacity_rps": round(capacity_rps, 3),
        "equilibrium_offered_rps": round(offered, 3),
        "amplification_factor": round(offered / base_rps, 3),
        "effective_fail_prob": round(p_fail, 4),
        "goodput_rps": round(goodput, 3),
    }


def kv_memory_pressure(
    context_tokens: float,
    concurrency: int,
    bytes_per_token_kv: float,
) -> Dict[str, float]:
    """Compute total KV-cache memory in exact bytes, binary GiB (2^30), and decimal GB (10^9).

    Example: Gemma 4 31B global layers (~40,960 B/token at BF16) or Llama-3-70B GQA
    (80 layers * 2 K/V * 8 KV heads * 128 head_dim * 2 bytes = 327,680 B/token at BF16).
    """
    if context_tokens < 0 or concurrency < 1 or bytes_per_token_kv <= 0:
        raise ValueError("Invalid arguments for KV memory calculation")
    total_bytes = float(context_tokens) * int(concurrency) * float(bytes_per_token_kv)
    return {
        "context_tokens": float(context_tokens),
        "concurrency": float(concurrency),
        "bytes_per_token_kv": float(bytes_per_token_kv),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / BYTES_PER_GIB, 4),
        "total_gb": round(total_bytes / BYTES_PER_GB, 4),
    }


def simulate_micro_arrivals(
    mean_rps: float,
    duration_s: float,
    target_fano: float,
    rng: np.random.Generator,
    bin_s: float = 1.0,
) -> np.ndarray:
    """Generate a timestamp sequence over [0, duration_s) with controllable Fano factor.

    Uses a Gamma-Poisson (Negative Binomial) count mixture per bin when target_fano > 1,
    exact Poisson when target_fano == 1, and jittered regular pacing when target_fano < 1.
    """
    if mean_rps <= 0 or duration_s <= 0:
        raise ValueError("mean_rps and duration_s must be positive")
    n_bins = max(10, int(round(duration_s / bin_s)))
    mu = mean_rps * bin_s

    if target_fano > 1.001:
        # Var[N] = mu + mu^2 / r = target_fano * mu  =>  r = mu / (target_fano - 1)
        shape_r = mu / (target_fano - 1.0)
        rates = rng.gamma(shape=shape_r, scale=(target_fano - 1.0), size=n_bins)
        counts = rng.poisson(rates)
    elif target_fano >= 0.999:
        counts = rng.poisson(mu, size=n_bins)
    else:
        # Smooth paced dispatch (e.g., batch worker queue)
        n_total = max(2, int(round(mean_rps * duration_s)))
        step = duration_s / n_total
        jitter_std = step * math.sqrt(max(0.0, target_fano)) * 0.35
        base = (np.arange(n_total) + 0.5) * step
        ts = np.clip(base + rng.normal(0.0, jitter_std, size=n_total), 0.0, duration_s - 1e-6)
        return np.sort(ts)

    ts_list: List[np.ndarray] = []
    for b, c in enumerate(counts):
        if c > 0:
            ts_list.append(b * bin_s + rng.uniform(0.0, bin_s, size=int(c)))
    if not ts_list:
        return np.array([0.0, duration_s * 0.5], dtype=float)
    return np.sort(np.concatenate(ts_list))


def _daily_temporal_stats(daily_counts: Sequence[int], month_end_start_day: int = 25) -> Dict[str, float]:
    """Compute weekday/weekend ratio, month-end multiplier, and peak-day ratio for Oct 2026."""
    arr = np.asarray(daily_counts, dtype=float)
    days = np.arange(1, arr.size + 1)
    # 1 October 2026 is a Thursday: weekday index 0=Mon..4=Fri, 5=Sat, 6=Sun
    wd = (days + 2) % 7
    weekday_mask = wd < 5
    weekend_mask = ~weekday_mask

    early_wd = arr[weekday_mask & (days < month_end_start_day)]
    late_wd = arr[weekday_mask & (days >= month_end_start_day)]
    all_wd = arr[weekday_mask]
    all_we = arr[weekend_mask]

    mean_day = float(np.mean(arr))
    peak_day = float(np.max(arr))
    wd_mean = float(np.mean(all_wd)) if all_wd.size else mean_day
    we_mean = float(np.mean(all_we)) if all_we.size else 0.0
    wd_we_ratio = (wd_mean / we_mean) if we_mean > 1e-9 else 0.0
    month_end_mult = (
        float(np.mean(late_wd)) / float(np.mean(early_wd))
        if (late_wd.size and early_wd.size and np.mean(early_wd) > 1e-9)
        else 1.0
    )
    return {
        "mean_day": round(mean_day, 2),
        "peak_day": round(peak_day, 2),
        "peak_day_to_mean_day": round(peak_day / mean_day if mean_day > 0 else 1.0, 3),
        "weekday_to_weekend_ratio": round(wd_we_ratio, 3),
        "month_end_multiplier": round(max(1.0, month_end_mult), 3),
    }


def _api_cost_usd(recs: Sequence[Mapping[str, Any]]) -> float:
    total = 0.0
    for r in recs:
        p_in, p_cached, p_out = API_TIER_PRICES_USD_PER_MTOK[r["tier"]]
        w = float(r["weight"])
        tin = float(r["input_tokens"])
        tc = float(r["cached_input_tokens"])
        uncached = max(0.0, tin - tc)
        tout = float(r["output_tokens"]) + float(r["reasoning_tokens"])
        total += w * (uncached * p_in + tc * p_cached + tout * p_out) / 1_000_000.0
    return total


def profile_saffron_ledger(seed: int = saffron_ledger.SEED) -> Dict[str, Any]:
    """Profile all 7 Saffron Ledger Services October 2026 workloads from exact case-ledger records."""
    recs, daily, audio_usd = saffron_ledger.generate(seed=seed)
    rng = np.random.default_rng(seed + 2401)
    seconds_in_oct = saffron_ledger.DAYS * 86_400.0

    # Workload-specific synthetic micro-burstiness targets (Fano factor at 1s peak hour)
    # and realistic input-output rank correlation assumptions (explicitly marked synthetic).
    burst_targets = {
        "invoice_extraction": (3.8, 0.35),   # batch ERP drops create clustered arrivals
        "tax_notice_triage": (2.6, 0.15),    # portal uploads spike during month-end filing
        "knowledge_assistant": (1.4, 0.30),  # human interactive Q&A, slightly clustered
        "contract_review": (1.15, 0.55),     # sparse human uploads; longer contracts -> longer reviews
        "email_drafting": (1.35, 0.25),      # interactive staff drafting
        "meeting_summaries": (5.2, 0.60),    # top-of-the-hour meeting endings trigger micro-bursts!
        "coding_assistant": (4.4, 0.40),     # multi-step agent loops fire clustered back-to-back calls
    }

    descriptions = {
        "invoice_extraction": "Vision-based line-item JSON extraction from client invoices with 6% schema retries",
        "tax_notice_triage": "Tax-notice classification with default hidden reasoning and 2.2x month-end spike from day 25",
        "knowledge_assistant": "RAG policy/tax assistant with 3,500-token prefix, guardrail side-calls, and 12% staging eval replay",
        "contract_review": "Long-context legal clause analysis (38k mean input, 6.5k mean output+reasoning) with 4% retries",
        "email_drafting": "Client email drafting with guardrail side-calls and 15% user regenerations",
        "meeting_summaries": "Transcript summarisation (14k mean input, no prefix reuse) plus 6,000 audio hours transcription",
        "coding_assistant": "Multi-step agentic coding sessions (45 engineers x 21 days x 12 sessions, Poisson 18 steps, 80% history cache)",
    }

    profiles: Dict[str, WorkloadProfile] = {}
    token_mix: Dict[str, Dict[str, Any]] = {}
    all_workloads = list(saffron_ledger.WORKLOADS.keys()) + ["coding_assistant"]

    peak_hour_mult = max(SAFFRON_DIURNAL_24H)

    for name in all_workloads:
        w_recs = [r for r in recs if r["workload"] == name]
        primary_recs = [r for r in w_recs if r["purpose"] == "primary"]
        guard_recs = [r for r in w_recs if r["purpose"] == "guardrail"]
        retry_recs = [r for r in w_recs if r["purpose"] == "retry"]
        eval_recs = [r for r in w_recs if r["purpose"] == "evaluation"]

        weights = np.array([float(r["weight"]) for r in primary_recs], dtype=float)
        tin = np.array([float(r["input_tokens"]) for r in primary_recs], dtype=float)
        tcached = np.array([float(r["cached_input_tokens"]) for r in primary_recs], dtype=float)
        tout = np.array([float(r["output_tokens"]) for r in primary_recs], dtype=float)
        trea = np.array([float(r["reasoning_tokens"]) for r in primary_recs], dtype=float)
        ttot = tin + tout + trea

        family = "session_resend" if name == "coding_assistant" else "lognormal"
        d_in = summarize_distribution(tin, weights, family=family)
        d_out = summarize_distribution(tout, weights, family="lognormal" if name != "coding_assistant" else "empirical")
        d_rea = summarize_distribution(trea, weights, family="lognormal" if np.any(trea > 0) else "empirical")
        d_tot = summarize_distribution(ttot, weights, family=family)

        primary_calls = int(round(float(np.sum(weights))))
        total_calls = float(sum(float(r["weight"]) for r in w_recs))
        effective_call_mult = total_calls / max(1.0, float(primary_calls))

        total_in_tok = float(np.sum(weights * tin))
        total_cached_tok = float(np.sum(weights * tcached))
        total_out_tok = float(np.sum(weights * tout))
        total_rea_tok = float(np.sum(weights * trea))
        prefix_hit_ratio = (total_cached_tok / total_in_tok) if total_in_tok > 0 else 0.0

        tstats = _daily_temporal_stats(daily[name], month_end_start_day=25)
        mean_rps = primary_calls / seconds_in_oct
        peak_rps = mean_rps * tstats["peak_day_to_mean_day"] * peak_hour_mult

        target_fano, corr_assume = burst_targets[name]
        # Simulate a 3,600-second peak-hour arrival slice at >= 2.0 rps (or actual peak_rps if higher)
        sim_rps = max(peak_rps, 2.0)
        sim_ts = simulate_micro_arrivals(sim_rps, duration_s=3600.0, target_fano=target_fano, rng=rng, bin_s=1.0)
        burst = compute_burstiness(sim_ts, windows_s=(1.0, 10.0, 60.0), horizon_s=3600.0)

        if name == "coding_assistant":
            c = saffron_ledger.CODING
            tier = c["tier"]
            sess = SessionModel(
                is_multi_turn=True,
                mean_steps_per_session=float(c["mean_steps"]),
                base_prefix_tokens=float(c["base"]),
                per_step_growth_tokens=float(c["per_step"]),
                prefix_hit_ratio=round(prefix_hit_ratio, 4),
                cacheable_prefix_tokens=float(c["base"]),
                agent_fanout_factor=float(c["mean_steps"]),
            )
            mult = StructuralMultipliers(
                retry_rate=0.0,
                regeneration_rate=0.0,
                guardrail_calls_per_primary=0.0,
                guardrail_input_tokens=0.0,
                guardrail_output_tokens=0.0,
                eval_replay_ratio=0.0,
                effective_call_multiplier=round(effective_call_mult, 4),
            )
        else:
            wl = saffron_ledger.WORKLOADS[name]
            tier = wl[0]
            pre_tok = float(wl[4])
            retry_or_regen = float(wl[8])
            is_regen = name == "email_drafting"
            guard_flag = bool(wl[9])
            eval_share = float(wl[10])
            sess = SessionModel(
                is_multi_turn=False,
                mean_steps_per_session=1.0,
                base_prefix_tokens=pre_tok,
                per_step_growth_tokens=0.0,
                prefix_hit_ratio=round(prefix_hit_ratio, 4),
                cacheable_prefix_tokens=pre_tok,
                agent_fanout_factor=1.0,
            )
            mult = StructuralMultipliers(
                retry_rate=0.0 if is_regen else retry_or_regen,
                regeneration_rate=retry_or_regen if is_regen else 0.0,
                guardrail_calls_per_primary=1.0 if guard_flag else 0.0,
                guardrail_input_tokens=600.0 if guard_flag else 0.0,
                guardrail_output_tokens=5.0 if guard_flag else 0.0,
                eval_replay_ratio=eval_share,
                effective_call_multiplier=round(effective_call_mult, 4),
            )

        prof = WorkloadProfile(
            schema_version=WORKLOAD_PROFILE_SCHEMA_VERSION,
            workload_id=name,
            organisation="Saffron Ledger Services (fictional)",
            tier=tier,
            description=descriptions[name],
            input_tokens=d_in,
            output_tokens=d_out,
            reasoning_tokens=d_rea,
            total_tokens=d_tot,
            input_output_rank_corr=corr_assume,
            temporal=TemporalModel(
                monthly_primary_calls=primary_calls,
                mean_rps=round(mean_rps, 5),
                peak_day_to_mean_day=tstats["peak_day_to_mean_day"],
                weekday_to_weekend_ratio=tstats["weekday_to_weekend_ratio"],
                month_end_multiplier=tstats["month_end_multiplier"],
                month_end_start_day=25,
                diurnal_24h=SAFFRON_DIURNAL_24H,
                peak_hour_to_mean_hour=round(peak_hour_mult, 4),
                peak_rps=round(peak_rps, 5),
                fano_1s=burst["fano_1s"],
                fano_10s=burst["fano_10s"],
                fano_60s=burst["fano_60s"],
                interarrival_cv2=burst["interarrival_cv2"],
            ),
            session=sess,
            multipliers=mult,
            pii_scrubbed=True,
            contains_raw_text=False,
            provenance={
                "source": "shlh.synth.saffron_ledger",
                "seed": seed,
                "status": "SIMULATED (Tier T0 synthetic case)",
            },
        )
        profiles[name] = prof

        api_usd_all = _api_cost_usd(w_recs)
        api_usd_primary = _api_cost_usd(primary_recs)
        token_mix[name] = {
            "fingerprint": profile_fingerprint(prof),
            "tier": tier,
            "primary_calls": primary_calls,
            "total_calls_with_extra": int(round(total_calls)),
            "effective_call_multiplier": round(effective_call_mult, 4),
            "total_input_mtok": round(total_in_tok / 1e6, 3),
            "cached_input_mtok": round(total_cached_tok / 1e6, 3),
            "uncached_input_mtok": round((total_in_tok - total_cached_tok) / 1e6, 3),
            "visible_output_mtok": round(total_out_tok / 1e6, 3),
            "reasoning_mtok": round(total_rea_tok / 1e6, 3),
            "prefix_hit_ratio": round(prefix_hit_ratio, 4),
            "output_to_input_ratio": round((total_out_tok + total_rea_tok) / max(1.0, total_in_tok), 4),
            "reasoning_share_of_output": round(
                total_rea_tok / max(1.0, total_out_tok + total_rea_tok), 4
            ),
            "primary_api_usd": round(api_usd_primary, 2),
            "total_api_usd": round(api_usd_all, 2),
            "extra_traffic_usd": round(api_usd_all - api_usd_primary, 2),
            "guardrail_calls": int(round(sum(float(r["weight"]) for r in guard_recs))),
            "retry_or_regen_calls": int(round(sum(float(r["weight"]) for r in retry_recs))),
            "eval_calls": int(round(sum(float(r["weight"]) for r in eval_recs))),
            "peak_day_calls": int(round(tstats["peak_day"])),
            "mean_day_calls": int(round(tstats["mean_day"])),
        }

    total_token_usd = sum(v["total_api_usd"] for v in token_mix.values())
    return {
        "profiles": profiles,
        "token_mix": token_mix,
        "daily": daily,
        "totals": {
            "token_usd": round(total_token_usd, 2),
            "audio_usd": round(audio_usd, 2),
            "grand_total_usd": round(total_token_usd + audio_usd, 2),
            "grand_total_inr_lakh": round((total_token_usd + audio_usd) * 90.0 / 100_000.0, 2),
        },
    }


def profile_nilgiri_diffs(seed: int = 20261128) -> WorkloadProfile:
    """Profile Nilgiri Labs' bursty coding-diff summarisation workload (fictional).

    Matches workspace/00-plan/case-ledger.md Chapter 11:
    log-normal diff prompt length with median 2,600 tokens, sigma 0.70 (~32.4% > 4,096 tokens).
    Six engineers in Coimbatore; clustered git-push/PR diff bursts (Fano ~ 4.8).
    """
    rng = np.random.default_rng(seed)
    n_samples = 8_000
    mu = math.log(2600.0)
    sigma = 0.70
    # Correlated bivariate normal for (log_diff, log_out) with rho = 0.55
    # System prompt overhead = 450 tokens; diff ~ LogNormal(ln(2600), 0.70) matching case-ledger Ch11
    z1 = rng.standard_normal(n_samples)
    z2 = 0.55 * z1 + math.sqrt(1.0 - 0.55 ** 2) * rng.standard_normal(n_samples)
    diff_toks = np.maximum(80, np.round(np.exp(mu + sigma * z1))).astype(float)
    tin = 450.0 + diff_toks
    tout = np.maximum(20, np.round(np.exp(math.log(95.0) + 0.45 * z2))).astype(float)
    trea = np.zeros(n_samples, dtype=float)
    ttot = tin + tout

    d_in = summarize_distribution(tin, family="lognormal")
    d_out = summarize_distribution(tout, family="lognormal")
    d_rea = summarize_distribution(trea, family="empirical")
    d_tot = summarize_distribution(ttot, family="lognormal")
    corr = spearman_rank_correlation(tin, tout)

    # 6 developers x ~22 workdays x ~45 diff/commit calls/day ≈ 5,940 primary calls/month
    monthly_calls = 5_940
    mean_rps = monthly_calls / (31.0 * 86_400.0)
    peak_hour_mult = max(NILGIRI_DIURNAL_24H)
    peak_day_mult = 1.65  # Friday release / sprint end surge
    peak_rps = mean_rps * peak_day_mult * peak_hour_mult

    # Bursty micro-arrivals during PR review / CI burst window
    ts = simulate_micro_arrivals(mean_rps=2.5, duration_s=3600.0, target_fano=4.8, rng=rng, bin_s=1.0)
    burst = compute_burstiness(ts, windows_s=(1.0, 10.0, 60.0), horizon_s=3600.0)

    frac_over_4096 = float(np.mean(ttot > 4096.0))
    frac_diff_over_4096 = float(np.mean(diff_toks > 4096.0))
    return WorkloadProfile(
        schema_version=WORKLOAD_PROFILE_SCHEMA_VERSION,
        workload_id="nilgiri_coding_diffs",
        organisation="Nilgiri Labs (fictional)",
        tier="local",
        description="Bursty git-diff and commit-message summarisation across 6 developers (Coimbatore)",
        input_tokens=d_in,
        output_tokens=d_out,
        reasoning_tokens=d_rea,
        total_tokens=d_tot,
        input_output_rank_corr=round(corr, 4),
        temporal=TemporalModel(
            monthly_primary_calls=monthly_calls,
            mean_rps=round(mean_rps, 5),
            peak_day_to_mean_day=peak_day_mult,
            weekday_to_weekend_ratio=8.5,
            month_end_multiplier=1.15,
            month_end_start_day=25,
            diurnal_24h=NILGIRI_DIURNAL_24H,
            peak_hour_to_mean_hour=round(peak_hour_mult, 4),
            peak_rps=round(peak_rps, 5),
            fano_1s=burst["fano_1s"],
            fano_10s=burst["fano_10s"],
            fano_60s=burst["fano_60s"],
            interarrival_cv2=burst["interarrival_cv2"],
        ),
        session=SessionModel(
            is_multi_turn=False,
            mean_steps_per_session=1.0,
            base_prefix_tokens=450.0,
            per_step_growth_tokens=0.0,
            prefix_hit_ratio=0.12,
            cacheable_prefix_tokens=450.0,
            agent_fanout_factor=1.0,
        ),
        multipliers=StructuralMultipliers(
            retry_rate=0.03,
            regeneration_rate=0.10,
            guardrail_calls_per_primary=0.0,
            guardrail_input_tokens=0.0,
            guardrail_output_tokens=0.0,
            eval_replay_ratio=0.0,
            effective_call_multiplier=1.13,
        ),
        pii_scrubbed=True,
        contains_raw_text=False,
        provenance={
            "source": "case-ledger.md Chapter 11 (diff median 2600, sigma 0.70, +450 system prompt)",
            "seed": seed,
            "fraction_total_over_4096_tokens": round(frac_over_4096, 4),
            "fraction_diff_only_over_4096_tokens": round(frac_diff_over_4096, 4),
            "status": "SIMULATED (Tier T0 synthetic case)",
        },
    )


def profile_aldermoor_batch(seed: int = 20261129) -> WorkloadProfile:
    """Profile Aldermoor Health Data GmbH's air-gapped batch records summarisation (fictional).

    Matches workspace/00-plan/case-ledger.md Chapter 8:
    Clinical records centred near 32,768 tokens (bimodal: routine visits ~12k vs complex inpatient
    dossiers ~36k with long tail up to ~95k), dispatched smoothly in an overnight batch queue
    (Fano < 1) across 2 replicas x 4 H100 GPUs.
    """
    rng = np.random.default_rng(seed)
    n_samples = 8_000
    # Bimodal clinical record mixture: 30% outpatient (mean ~12k), 70% inpatient dossier (mean ~36k)
    is_complex = rng.random(n_samples) < 0.70
    z_base = rng.standard_normal(n_samples)
    z_out = 0.62 * z_base + math.sqrt(1.0 - 0.62 ** 2) * rng.standard_normal(n_samples)

    mu_in = np.where(is_complex, math.log(35_000.0) - 0.30 ** 2 / 2, math.log(12_000.0) - 0.35 ** 2 / 2)
    sig_in = np.where(is_complex, 0.30, 0.35)
    tin = np.clip(np.round(np.exp(mu_in + sig_in * z_base)), 1_500, 120_000).astype(float)

    mu_out = np.where(is_complex, math.log(1_150.0) - 0.32 ** 2 / 2, math.log(480.0) - 0.30 ** 2 / 2)
    tout = np.clip(np.round(np.exp(mu_out + 0.30 * z_out)), 120, 6_000).astype(float)
    trea = np.zeros(n_samples, dtype=float)
    ttot = tin + tout

    d_in = summarize_distribution(tin, family="bimodal")
    d_out = summarize_distribution(tout, family="bimodal")
    d_rea = summarize_distribution(trea, family="empirical")
    d_tot = summarize_distribution(ttot, family="bimodal")
    corr = spearman_rank_correlation(tin, tout)

    # 180,000 clinical records per month processed in 8-hour overnight batch windows
    monthly_calls = 180_000
    mean_rps = monthly_calls / (31.0 * 86_400.0)
    peak_hour_mult = max(ALDERMOOR_DIURNAL_24H)
    peak_day_mult = 1.18  # steady clinical intake with modest Monday catch-up
    peak_rps = mean_rps * peak_day_mult * peak_hour_mult

    # Smooth paced batch dispatcher (under-dispersed Fano < 1)
    ts = simulate_micro_arrivals(mean_rps=max(peak_rps, 2.0), duration_s=3600.0, target_fano=0.25, rng=rng, bin_s=1.0)
    burst = compute_burstiness(ts, windows_s=(1.0, 10.0, 60.0), horizon_s=3600.0)

    return WorkloadProfile(
        schema_version=WORKLOAD_PROFILE_SCHEMA_VERSION,
        workload_id="aldermoor_records_batch",
        organisation="Aldermoor Health Data GmbH (fictional)",
        tier="self_hosted",
        description="Air-gapped overnight clinical records summarisation on 8x H100-class node (Leipzig)",
        input_tokens=d_in,
        output_tokens=d_out,
        reasoning_tokens=d_rea,
        total_tokens=d_tot,
        input_output_rank_corr=round(corr, 4),
        temporal=TemporalModel(
            monthly_primary_calls=monthly_calls,
            mean_rps=round(mean_rps, 5),
            peak_day_to_mean_day=peak_day_mult,
            weekday_to_weekend_ratio=1.35,
            month_end_multiplier=1.05,
            month_end_start_day=25,
            diurnal_24h=ALDERMOOR_DIURNAL_24H,
            peak_hour_to_mean_hour=round(peak_hour_mult, 4),
            peak_rps=round(peak_rps, 5),
            fano_1s=burst["fano_1s"],
            fano_10s=burst["fano_10s"],
            fano_60s=burst["fano_60s"],
            interarrival_cv2=burst["interarrival_cv2"],
        ),
        session=SessionModel(
            is_multi_turn=False,
            mean_steps_per_session=1.0,
            base_prefix_tokens=1_200.0,
            per_step_growth_tokens=0.0,
            prefix_hit_ratio=0.042,
            cacheable_prefix_tokens=1_200.0,
            agent_fanout_factor=1.0,
        ),
        multipliers=StructuralMultipliers(
            retry_rate=0.01,
            regeneration_rate=0.0,
            guardrail_calls_per_primary=0.0,
            guardrail_input_tokens=0.0,
            guardrail_output_tokens=0.0,
            eval_replay_ratio=0.02,  # nightly 2% batch-invariant replay set (Chapter 14)
            effective_call_multiplier=1.03,
        ),
        pii_scrubbed=True,
        contains_raw_text=False,
        provenance={
            "source": "case-ledger.md Chapters 8 & 14 (32k records, 2% nightly replay)",
            "seed": seed,
            "bimodal_complex_share": 0.70,
            "status": "SIMULATED (Tier T0 synthetic case)",
        },
    )
