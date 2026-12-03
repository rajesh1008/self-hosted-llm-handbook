"""Prompt-stratified SLI/SLO calculator and error-budget tracker for self-hosted LLMs.

Implements Unit 96 (Consolidated Chapter 23.3-23.4) reference arithmetic:
- Availability SLI requiring both non-5xx/non-429 status and complete stream termination
- Prompt-length-stratified TTFT p50/p95/p99 and good-event ratio (eliminating Simpson's paradox)
- TPOT / inter-token latency p50/p95/p99 plus stall-gap (> 2,000 ms) detection
- Structured output schema-validity SLI
- Error-budget arithmetic, release-gate policy state, and small-sample Poisson false-page bounds
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RequestTelemetry:
    """Single LLM inference request telemetry record."""

    request_id: str
    workload: str
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int
    http_status: int
    stream_complete: bool
    finish_reason: str  # "stop", "length", "error", "timeout", "cancelled"
    ttft_ms: float
    tpot_ms: float
    max_inter_token_gap_ms: float
    schema_valid: Optional[bool] = None
    timestamp_s: float = 0.0

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0:
            raise ValueError("prompt_tokens must be >= 0")
        if self.cached_prompt_tokens < 0 or self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError("cached_prompt_tokens must satisfy 0 <= cached <= prompt_tokens")
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be >= 0")
        if self.ttft_ms < 0 or self.tpot_ms < 0 or self.max_inter_token_gap_ms < 0:
            raise ValueError("latency metrics must be >= 0")


@dataclass(frozen=True)
class PromptBucket:
    """Prompt-length stratum for TTFT SLI evaluation.

    Bounds are inclusive of min_tokens and inclusive of max_tokens (or unbounded if max_tokens is None).
    """

    name: str
    min_tokens: int
    max_tokens: Optional[int]
    ttft_p95_target_ms: float
    ttft_p99_target_ms: float
    ttft_good_threshold_ms: float

    def contains(self, prompt_tokens: int) -> bool:
        if prompt_tokens < self.min_tokens:
            return False
        if self.max_tokens is not None and prompt_tokens > self.max_tokens:
            return False
        return True


DEFAULT_PROMPT_BUCKETS: Tuple[PromptBucket, ...] = (
    PromptBucket(
        name="S_le_1k",
        min_tokens=0,
        max_tokens=1024,
        ttft_p95_target_ms=450.0,
        ttft_p99_target_ms=700.0,
        ttft_good_threshold_ms=500.0,
    ),
    PromptBucket(
        name="M_1k_4k",
        min_tokens=1025,
        max_tokens=4096,
        ttft_p95_target_ms=900.0,
        ttft_p99_target_ms=1400.0,
        ttft_good_threshold_ms=1000.0,
    ),
    PromptBucket(
        name="L_4k_16k",
        min_tokens=4097,
        max_tokens=16384,
        ttft_p95_target_ms=2200.0,
        ttft_p99_target_ms=3400.0,
        ttft_good_threshold_ms=2500.0,
    ),
    PromptBucket(
        name="XL_16k_64k",
        min_tokens=16385,
        max_tokens=65536,
        ttft_p95_target_ms=6500.0,
        ttft_p99_target_ms=9500.0,
        ttft_good_threshold_ms=7000.0,
    ),
)


@dataclass(frozen=True)
class SLOPolicy:
    """Complete self-hosted LLM service-level objective specification."""

    name: str = "saffron-shared-inference"
    window_days: float = 30.0
    availability_target: float = 0.999
    ttft_good_fraction_target: float = 0.99
    unstratified_ttft_p95_target_ms: float = 1500.0
    tpot_p95_target_ms: float = 45.0
    tpot_p99_target_ms: float = 75.0
    stall_gap_threshold_ms: float = 2000.0
    stall_free_target: float = 0.995
    schema_validity_target: float = 0.995
    exclude_client_4xx: bool = True
    buckets: Tuple[PromptBucket, ...] = DEFAULT_PROMPT_BUCKETS

    def __post_init__(self) -> None:
        for field_name in (
            "availability_target",
            "ttft_good_fraction_target",
            "stall_free_target",
            "schema_validity_target",
        ):
            val = getattr(self, field_name)
            if not (0.0 < val < 1.0):
                raise ValueError(f"{field_name} must be strictly between 0 and 1, got {val}")
        if self.window_days <= 0:
            raise ValueError("window_days must be > 0")
        if self.stall_gap_threshold_ms <= 0:
            raise ValueError("stall_gap_threshold_ms must be > 0")


@dataclass(frozen=True)
class BucketSLIResult:
    """Stratified TTFT SLI summary for a single prompt-length bucket."""

    bucket_name: str
    min_tokens: int
    max_tokens: Optional[int]
    eligible_count: int
    good_count: int
    good_fraction: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p95_target_ms: float
    p99_target_ms: float
    good_threshold_ms: float
    passes_p95: bool
    passes_p99: bool
    passes_good_fraction: bool


@dataclass(frozen=True)
class SLISnapshot:
    """Full SLI evaluation across availability, stratified TTFT, TPOT/stalls, and schema validity."""

    policy_name: str
    raw_request_count: int
    eligible_availability_count: int
    available_count: int
    availability_sli: float
    http_200_naive_sli: float
    incomplete_stream_200_count: int
    gateway_429_count: int
    server_5xx_count: int
    client_4xx_excluded_count: int
    unstratified_ttft_p50_ms: float
    unstratified_ttft_p95_ms: float
    unstratified_ttft_p99_ms: float
    unstratified_ttft_passes_p95: bool
    stratified_ttft_good_fraction: float
    stratified_ttft_all_buckets_pass_p95: bool
    buckets: Tuple[BucketSLIResult, ...]
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    tpot_passes_p95: bool
    stall_count: int
    stall_free_sli: float
    stall_passes: bool
    schema_eligible_count: int
    schema_valid_count: int
    schema_validity_sli: Optional[float]
    schema_passes: Optional[bool]
    composite_good_count: int
    composite_sli: float

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["buckets"] = [asdict(b) for b in self.buckets]
        return d


@dataclass(frozen=True)
class ErrorBudgetState:
    """Error-budget accounting over a compliance window."""

    slo_target: float
    window_days: float
    allowed_error_rate: float
    budget_minutes: float
    total_events: int
    bad_events: int
    observed_error_rate: float
    budget_events: float
    consumed_events: int
    remaining_events: float
    consumed_fraction: float
    remaining_fraction: float
    burn_rate: float
    time_to_exhaustion_hours: Optional[float]
    release_policy: str  # "normal", "caution", "release_freeze", "exhausted"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100].

    Matches NumPy's default linear interpolation method.
    """
    if not values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}")
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def classify_prompt_bucket(
    prompt_tokens: int,
    buckets: Sequence[PromptBucket] = DEFAULT_PROMPT_BUCKETS,
) -> PromptBucket:
    """Return the PromptBucket containing prompt_tokens, or the final bucket if above all upper bounds."""
    if not buckets:
        raise ValueError("buckets must be non-empty")
    for b in buckets:
        if b.contains(prompt_tokens):
            return b
    # If prompt exceeds largest defined max_tokens, assign to the largest stratum.
    return max(buckets, key=lambda b: b.min_tokens)


def is_eligible_for_availability(req: RequestTelemetry, exclude_client_4xx: bool = True) -> bool:
    """Determine whether a request belongs in the availability SLI denominator.

    Client-side malformed requests (400/401/403/404/422) and explicit client cancellations
    are excluded when exclude_client_4xx is True. HTTP 429 (gateway/engine capacity shedding)
    and all 5xx responses remain in the denominator and count as bad events.
    """
    if req.finish_reason == "cancelled":
        return False
    if exclude_client_4xx and 400 <= req.http_status < 500 and req.http_status != 429:
        return False
    return True


def is_available_event(req: RequestTelemetry) -> bool:
    """A request is available iff status < 500, not 429, stream completed, and terminal finish_reason is normal.

    Crucially, an HTTP 200 SSE response that drops mid-stream (stream_complete=False)
    or ends with finish_reason='error'/'timeout' is NOT an available event.
    """
    if req.http_status >= 500 or req.http_status == 429:
        return False
    if not req.stream_complete:
        return False
    if req.finish_reason not in ("stop", "length"):
        return False
    return True


def is_tpot_and_stall_good(req: RequestTelemetry, policy: SLOPolicy) -> bool:
    """Check whether decode speed and maximum inter-token gap satisfy the policy."""
    return (
        req.tpot_ms <= policy.tpot_p95_target_ms
        and req.max_inter_token_gap_ms <= policy.stall_gap_threshold_ms
    )


def compute_sli_snapshot(
    requests: Sequence[RequestTelemetry],
    policy: SLOPolicy = SLOPolicy(),
) -> SLISnapshot:
    """Compute availability, unstratified vs prompt-stratified TTFT, TPOT/stalls, and schema validity."""
    raw_count = len(requests)
    eligible_avail: List[RequestTelemetry] = []
    client_4xx_excluded = 0
    gateway_429 = 0
    server_5xx = 0
    incomplete_200 = 0
    http_200_naive_good = 0
    available_reqs: List[RequestTelemetry] = []

    for r in requests:
        if not is_eligible_for_availability(r, policy.exclude_client_4xx):
            client_4xx_excluded += 1
            continue
        eligible_avail.append(r)
        if r.http_status < 500 and r.http_status != 429:
            http_200_naive_good += 1
            if not r.stream_complete or r.finish_reason not in ("stop", "length"):
                incomplete_200 += 1
        elif r.http_status == 429:
            gateway_429 += 1
        elif r.http_status >= 500:
            server_5xx += 1

        if is_available_event(r):
            available_reqs.append(r)

    n_elig = len(eligible_avail)
    n_avail = len(available_reqs)
    avail_sli = (n_avail / n_elig) if n_elig > 0 else 1.0
    naive_200_sli = (http_200_naive_good / n_elig) if n_elig > 0 else 1.0

    # Latency SLIs are evaluated over completed available requests so failed fast-500s do not skew p95 down.
    all_ttft = [r.ttft_ms for r in available_reqs]
    unstrat_p50 = percentile(all_ttft, 50.0)
    unstrat_p95 = percentile(all_ttft, 95.0)
    unstrat_p99 = percentile(all_ttft, 99.0)
    unstrat_passes = unstrat_p95 <= policy.unstratified_ttft_p95_target_ms

    bucket_map: Dict[str, List[RequestTelemetry]] = {b.name: [] for b in policy.buckets}
    for r in available_reqs:
        b = classify_prompt_bucket(r.prompt_tokens, policy.buckets)
        bucket_map[b.name].append(r)

    bucket_results: List[BucketSLIResult] = []
    total_ttft_good = 0
    all_buckets_pass_p95 = True

    for b in policy.buckets:
        b_reqs = bucket_map[b.name]
        b_ttft = [r.ttft_ms for r in b_reqs]
        b_elig = len(b_reqs)
        b_good = sum(1 for v in b_ttft if v <= b.ttft_good_threshold_ms)
        total_ttft_good += b_good
        b_frac = (b_good / b_elig) if b_elig > 0 else 1.0
        bp50 = percentile(b_ttft, 50.0)
        bp95 = percentile(b_ttft, 95.0)
        bp99 = percentile(b_ttft, 99.0)
        p95_ok = (bp95 <= b.ttft_p95_target_ms) if b_elig > 0 else True
        p99_ok = (bp99 <= b.ttft_p99_target_ms) if b_elig > 0 else True
        frac_ok = (b_frac >= policy.ttft_good_fraction_target) if b_elig > 0 else True
        if not p95_ok:
            all_buckets_pass_p95 = False
        bucket_results.append(
            BucketSLIResult(
                bucket_name=b.name,
                min_tokens=b.min_tokens,
                max_tokens=b.max_tokens,
                eligible_count=b_elig,
                good_count=b_good,
                good_fraction=b_frac,
                p50_ms=bp50,
                p95_ms=bp95,
                p99_ms=bp99,
                p95_target_ms=b.ttft_p95_target_ms,
                p99_target_ms=b.ttft_p99_target_ms,
                good_threshold_ms=b.ttft_good_threshold_ms,
                passes_p95=p95_ok,
                passes_p99=p99_ok,
                passes_good_fraction=frac_ok,
            )
        )

    strat_ttft_good_frac = (total_ttft_good / n_avail) if n_avail > 0 else 1.0

    # TPOT and stall-gap SLIs (evaluated on requests that generated >= 2 output tokens)
    decode_reqs = [r for r in available_reqs if r.output_tokens >= 2]
    all_tpot = [r.tpot_ms for r in decode_reqs]
    tpot_p50 = percentile(all_tpot, 50.0)
    tpot_p95 = percentile(all_tpot, 95.0)
    tpot_p99 = percentile(all_tpot, 99.0)
    tpot_passes = tpot_p95 <= policy.tpot_p95_target_ms

    stall_count = sum(1 for r in available_reqs if r.max_inter_token_gap_ms > policy.stall_gap_threshold_ms)
    stall_free_sli = ((n_avail - stall_count) / n_avail) if n_avail > 0 else 1.0
    stall_passes = stall_free_sli >= policy.stall_free_target

    # Structured output schema-validity SLI (only on requests with a schema contract)
    schema_reqs = [r for r in available_reqs if r.schema_valid is not None]
    schema_elig = len(schema_reqs)
    schema_valid = sum(1 for r in schema_reqs if r.schema_valid is True)
    schema_sli: Optional[float] = (schema_valid / schema_elig) if schema_elig > 0 else None
    schema_passes: Optional[bool] = (
        (schema_sli >= policy.schema_validity_target) if schema_sli is not None else None
    )

    # Composite good-event count: available AND stratified TTFT good AND stall-free AND schema-valid (if applicable)
    composite_good = 0
    for r in available_reqs:
        b = classify_prompt_bucket(r.prompt_tokens, policy.buckets)
        ttft_ok = r.ttft_ms <= b.ttft_good_threshold_ms
        stall_ok = r.max_inter_token_gap_ms <= policy.stall_gap_threshold_ms
        schema_ok = True if r.schema_valid is None else bool(r.schema_valid)
        if ttft_ok and stall_ok and schema_ok:
            composite_good += 1

    composite_sli = (composite_good / n_elig) if n_elig > 0 else 1.0

    return SLISnapshot(
        policy_name=policy.name,
        raw_request_count=raw_count,
        eligible_availability_count=n_elig,
        available_count=n_avail,
        availability_sli=avail_sli,
        http_200_naive_sli=naive_200_sli,
        incomplete_stream_200_count=incomplete_200,
        gateway_429_count=gateway_429,
        server_5xx_count=server_5xx,
        client_4xx_excluded_count=client_4xx_excluded,
        unstratified_ttft_p50_ms=unstrat_p50,
        unstratified_ttft_p95_ms=unstrat_p95,
        unstratified_ttft_p99_ms=unstrat_p99,
        unstratified_ttft_passes_p95=unstrat_passes,
        stratified_ttft_good_fraction=strat_ttft_good_frac,
        stratified_ttft_all_buckets_pass_p95=all_buckets_pass_p95,
        buckets=tuple(bucket_results),
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=tpot_p95,
        tpot_p99_ms=tpot_p99,
        tpot_passes_p95=tpot_passes,
        stall_count=stall_count,
        stall_free_sli=stall_free_sli,
        stall_passes=stall_passes,
        schema_eligible_count=schema_elig,
        schema_valid_count=schema_valid,
        schema_validity_sli=schema_sli,
        schema_passes=schema_passes,
        composite_good_count=composite_good,
        composite_sli=composite_sli,
    )


def compute_error_budget(
    bad_events: int,
    total_events: int,
    slo_target: float,
    window_days: float = 30.0,
) -> ErrorBudgetState:
    """Compute exact error-budget state, burn rate, time to exhaustion, and release-gate policy."""
    if not (0.0 < slo_target < 1.0):
        raise ValueError(f"slo_target must be strictly between 0 and 1, got {slo_target}")
    if total_events < 0 or bad_events < 0 or bad_events > total_events:
        raise ValueError("Require 0 <= bad_events <= total_events")
    if window_days <= 0:
        raise ValueError("window_days must be > 0")

    allowed_err = 1.0 - slo_target
    budget_minutes = window_days * 1440.0 * allowed_err
    budget_events = total_events * allowed_err
    observed_err = (bad_events / total_events) if total_events > 0 else 0.0
    burn_rate = observed_err / allowed_err
    consumed_frac = (bad_events / budget_events) if budget_events > 0 else 0.0
    remaining_events = budget_events - bad_events
    remaining_frac = 1.0 - consumed_frac

    window_hours = window_days * 24.0
    tte_hours: Optional[float] = (window_hours / burn_rate) if burn_rate > 0 else None

    if consumed_frac >= 1.0:
        release_policy = "exhausted"
    elif consumed_frac >= 0.75:
        release_policy = "release_freeze"
    elif consumed_frac >= 0.50:
        release_policy = "caution"
    else:
        release_policy = "normal"

    return ErrorBudgetState(
        slo_target=slo_target,
        window_days=window_days,
        allowed_error_rate=allowed_err,
        budget_minutes=budget_minutes,
        total_events=total_events,
        bad_events=bad_events,
        observed_error_rate=observed_err,
        budget_events=budget_events,
        consumed_events=bad_events,
        remaining_events=remaining_events,
        consumed_fraction=consumed_frac,
        remaining_fraction=remaining_frac,
        burn_rate=burn_rate,
        time_to_exhaustion_hours=tte_hours,
        release_policy=release_policy,
    )


def small_sample_false_page_probability(
    requests_in_window: int,
    baseline_error_rate: float,
    slo_target: float,
    burn_rate_threshold: float,
) -> Dict[str, float]:
    """Compute exact Binomial probability that random baseline errors trip a burn-rate threshold.

    Explains why low-traffic LLM endpoints (e.g. contract review at 0.14 req/min or air-gapped nodes)
    suffer false pages if a 5-minute short window lacks a minimum-event guard.
    """
    if requests_in_window <= 0:
        raise ValueError("requests_in_window must be > 0")
    if not (0.0 <= baseline_error_rate <= 1.0):
        raise ValueError("baseline_error_rate must be in [0, 1]")
    if not (0.0 < slo_target < 1.0):
        raise ValueError("slo_target must be in (0, 1)")

    err_threshold = (1.0 - slo_target) * burn_rate_threshold
    # Minimum integer k bad events such that k / n >= err_threshold
    k_min = max(1, math.ceil(requests_in_window * err_threshold - 1e-12))
    if k_min > requests_in_window:
        prob = 0.0
    else:
        p = baseline_error_rate
        prob = 0.0
        for k in range(k_min, requests_in_window + 1):
            prob += math.comb(requests_in_window, k) * (p**k) * ((1.0 - p) ** (requests_in_window - k))

    single_error_burn = (1.0 / requests_in_window) / (1.0 - slo_target)
    return {
        "requests_in_window": float(requests_in_window),
        "error_rate_threshold": err_threshold,
        "min_bad_events_to_trigger": float(k_min),
        "single_error_apparent_burn_rate": single_error_burn,
        "false_trigger_probability": min(1.0, max(0.0, prob)),
    }


def generate_synthetic_traffic(
    n_requests: int = 10000,
    seed: int = 20261203,
    stratum_weights: Optional[Dict[str, float]] = None,
    prefix_hit_rate_override: Optional[float] = None,
    short_prompt_degradation_ms: float = 0.0,
    incomplete_stream_rate: float = 0.0005,
    gateway_429_rate: float = 0.0002,
    server_5xx_rate: float = 0.0001,
    stall_rate: float = 0.002,
    schema_error_rate: float = 0.003,
) -> List[RequestTelemetry]:
    """Generate deterministic synthetic LLM telemetry modelling Saffron Ledger's shared fleet.

    Physics-grounded synthetic latency model (Tier T0):
      TTFT(ms) = queue_ms + alpha * uncached_tokens + beta * (uncached_tokens / 1000)^2
    where alpha = 0.085 ms/token (~11,765 tok/s effective prefill) and beta = 0.55 ms/(ktok)^2
    capture linear projection plus quadratic full-attention prefill scaling.
    """
    rng = random.Random(seed)
    weights = stratum_weights or {
        "S_le_1k": 0.45,
        "M_1k_4k": 0.37,
        "L_4k_16k": 0.15,
        "XL_16k_64k": 0.03,
    }
    names = list(weights.keys())
    probs = [weights[k] for k in names]
    total_w = sum(probs)
    probs = [p / total_w for p in probs]

    stratum_specs = {
        "S_le_1k": ("tax_notice_triage", 350, 980, 0.55, 60, True),
        "M_1k_4k": ("invoice_extraction", 1200, 3600, 0.65, 220, True),
        "L_4k_16k": ("knowledge_assistant", 5000, 14500, 0.50, 450, False),
        "XL_16k_64k": ("contract_review", 24000, 56000, 0.28, 1200, False),
    }

    records: List[RequestTelemetry] = []
    for i in range(n_requests):
        u = rng.random()
        cum = 0.0
        chosen = names[-1]
        for nm, pr in zip(names, probs):
            cum += pr
            if u <= cum:
                chosen = nm
                break

        workload, lo_tok, hi_tok, base_hit, mean_out, has_schema = stratum_specs[chosen]
        prompt_tokens = rng.randint(lo_tok, hi_tok)
        hit_ratio = prefix_hit_rate_override if prefix_hit_rate_override is not None else base_hit
        hit_ratio = max(0.0, min(0.95, hit_ratio + rng.gauss(0.0, 0.06)))
        cached_tokens = int(round(prompt_tokens * hit_ratio))
        uncached_tokens = prompt_tokens - cached_tokens
        output_tokens = max(12, int(round(rng.gauss(mean_out, mean_out * 0.2))))

        # Determine transport and stream fate
        fate_u = rng.random()
        if fate_u < server_5xx_rate:
            http_status = 503
            stream_complete = False
            finish_reason = "error"
        elif fate_u < server_5xx_rate + gateway_429_rate:
            http_status = 429
            stream_complete = False
            finish_reason = "error"
        elif fate_u < server_5xx_rate + gateway_429_rate + incomplete_stream_rate:
            http_status = 200
            stream_complete = False
            finish_reason = "timeout"
        else:
            http_status = 200
            stream_complete = True
            finish_reason = "stop"

        # Prefill TTFT model
        queue_ms = max(8.0, rng.lognormvariate(math.log(42.0), 0.42))
        prefill_ms = 0.085 * uncached_tokens + 0.55 * ((uncached_tokens / 1000.0) ** 2)
        extra_deg = short_prompt_degradation_ms if chosen in ("S_le_1k", "M_1k_4k") else 0.0
        ttft_ms = max(25.0, queue_ms + prefill_ms * rng.uniform(0.90, 1.12) + extra_deg)

        # Decode TPOT model (mild context dependence)
        tpot_base = 22.0 + 0.00022 * prompt_tokens
        tpot_ms = max(8.0, rng.lognormvariate(math.log(tpot_base), 0.18))

        # Inter-token stall gap
        if rng.random() < stall_rate:
            max_gap_ms = rng.uniform(2150.0, 5800.0)
        else:
            max_gap_ms = max(tpot_ms * 1.4, rng.lognormvariate(math.log(tpot_ms * 2.8), 0.35))
            if max_gap_ms > 1950.0:
                max_gap_ms = 1950.0

        schema_valid: Optional[bool] = None
        if has_schema and stream_complete:
            schema_valid = rng.random() >= schema_error_rate

        records.append(
            RequestTelemetry(
                request_id=f"req-{seed}-{i:06d}",
                workload=workload,
                prompt_tokens=prompt_tokens,
                cached_prompt_tokens=cached_tokens,
                output_tokens=output_tokens,
                http_status=http_status,
                stream_complete=stream_complete,
                finish_reason=finish_reason,
                ttft_ms=round(ttft_ms, 2),
                tpot_ms=round(tpot_ms, 2),
                max_inter_token_gap_ms=round(max_gap_ms, 2),
                schema_valid=schema_valid,
                timestamp_s=float(i * 2.5),
            )
        )
    return records
