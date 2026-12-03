"""Dark-launch shadow traffic teeing simulator and response-divergence scorer.

Demonstrates why shadow traffic must be strictly latency-isolated from primary
serving paths (asynchronous fire-and-forget bounded queue with drop-on-full),
and quantifies semantic, structural (JSON schema), stop-token, refusal, length,
and latency divergence between incumbent and candidate LLM outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


STOP_MARKER_PATTERNS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "</s>",
)


@dataclass(frozen=True)
class ShadowObservation:
    """Paired incumbent vs candidate response captured from a shadow-teed request."""

    request_id: str
    incumbent_text: str
    candidate_text: str
    incumbent_json: Optional[Dict[str, Any]]
    candidate_json: Optional[Dict[str, Any]]
    incumbent_schema_ok: bool
    candidate_schema_ok: bool
    incumbent_refused: bool
    candidate_refused: bool
    incumbent_judge_score: float
    candidate_judge_score: float
    incumbent_ttft_ms: float
    candidate_ttft_ms: float
    incumbent_tpot_ms: float
    candidate_tpot_ms: float
    incumbent_tokens: int
    candidate_tokens: int


@dataclass(frozen=True)
class ShadowTeeSimulation:
    """Comparison of async bounded-queue shadow teeing vs coupled synchronous teeing."""

    requests_total: int
    queue_capacity: int
    async_primary_p50_ms: float
    async_primary_p99_ms: float
    async_primary_overhead_p99_ms: float
    async_shadow_completed: int
    async_shadow_dropped: int
    async_shadow_drop_rate: float
    coupled_primary_p50_ms: float
    coupled_primary_p99_ms: float
    coupled_primary_overhead_p99_ms: float


@dataclass(frozen=True)
class ShadowDiffReport:
    """Aggregated divergence metrics for Gate 2 dark-launch shadow evaluation."""

    sample_count: int
    exact_text_match_rate: float
    mean_token_jaccard: float
    decision_field_agreement_rate: float
    incumbent_schema_violation_rate: float
    candidate_schema_violation_rate: float
    schema_violation_delta: float
    incumbent_refusal_rate: float
    candidate_refusal_rate: float
    refusal_rate_delta: float
    stop_token_leak_rate: float
    mean_judge_incumbent: float
    mean_judge_candidate: float
    judge_score_delta: float
    judge_delta_ci95_low: float
    judge_delta_ci95_high: float
    mean_length_ratio: float
    length_jsd_bits: float
    incumbent_ttft_p95_ms: float
    candidate_ttft_p95_ms: float
    incumbent_tpot_p95_ms: float
    candidate_tpot_p95_ms: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) deterministically."""
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {pct}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def has_stop_token_leak(text: str) -> bool:
    """Detect leaked chat-template stop markers in model output."""
    return any(marker in text for marker in STOP_MARKER_PATTERNS)


def token_jaccard(text_a: str, text_b: str) -> float:
    """Compute case-folded word-token Jaccard similarity between two outputs."""
    toks_a = set(re.findall(r"[a-z0-9_]+", text_a.lower()))
    toks_b = set(re.findall(r"[a-z0-9_]+", text_b.lower()))
    if not toks_a and not toks_b:
        return 1.0
    union = toks_a | toks_b
    return len(toks_a & toks_b) / len(union)


def jensen_shannon_divergence_bits(p: Sequence[float], q: Sequence[float]) -> float:
    """Compute Jensen-Shannon divergence in bits (bounded in [0, 1])."""
    if len(p) != len(q) or not p:
        raise ValueError("Distributions must have identical non-zero length")
    sum_p = sum(p)
    sum_q = sum(q)
    if sum_p <= 0.0 or sum_q <= 0.0:
        raise ValueError("Distributions must have positive total mass")
    pn = [x / sum_p for x in p]
    qn = [x / sum_q for x in q]
    mn = [0.5 * (a + b) for a, b in zip(pn, qn)]

    def _kl(a_seq: Sequence[float], b_seq: Sequence[float]) -> float:
        total = 0.0
        for a, b in zip(a_seq, b_seq):
            if a > 0.0 and b > 0.0:
                total += a * math.log2(a / b)
        return total

    return max(0.0, 0.5 * _kl(pn, mn) + 0.5 * _kl(qn, mn))


def _length_histogram(lengths: Sequence[int], edges: Sequence[int]) -> List[float]:
    counts = [0.0] * (len(edges) + 1)
    for length in lengths:
        placed = False
        for idx, edge in enumerate(edges):
            if length <= edge:
                counts[idx] += 1.0
                placed = True
                break
        if not placed:
            counts[-1] += 1.0
    # Add tiny Laplace smoothing (1e-9) only if all-zero impossible; caller checks positive sum
    return counts


def evaluate_shadow_run(
    observations: Sequence[ShadowObservation],
    decision_field: str = "queue",
) -> ShadowDiffReport:
    """Compute Gate 2 divergence report across paired incumbent/candidate shadow records."""
    n = len(observations)
    if n == 0:
        raise ValueError("observations must be non-empty")

    exact_matches = 0
    jaccard_sum = 0.0
    decision_agreements = 0
    decision_eligible = 0
    inc_schema_fail = 0
    cand_schema_fail = 0
    inc_refusals = 0
    cand_refusals = 0
    stop_leaks = 0
    judge_diffs: List[float] = []
    inc_judges: List[float] = []
    cand_judges: List[float] = []
    length_ratios: List[float] = []
    inc_lengths: List[int] = []
    cand_lengths: List[int] = []
    inc_ttfts: List[float] = []
    cand_ttfts: List[float] = []
    inc_tpots: List[float] = []
    cand_tpots: List[float] = []

    for obs in observations:
        if obs.incumbent_text.strip() == obs.candidate_text.strip():
            exact_matches += 1
        jaccard_sum += token_jaccard(obs.incumbent_text, obs.candidate_text)

        if obs.incumbent_json is not None and decision_field in obs.incumbent_json:
            decision_eligible += 1
            if (
                obs.candidate_json is not None
                and obs.candidate_json.get(decision_field) == obs.incumbent_json.get(decision_field)
            ):
                decision_agreements += 1

        if not obs.incumbent_schema_ok:
            inc_schema_fail += 1
        if not obs.candidate_schema_ok:
            cand_schema_fail += 1
        if obs.incumbent_refused:
            inc_refusals += 1
        if obs.candidate_refused:
            cand_refusals += 1
        if has_stop_token_leak(obs.candidate_text):
            stop_leaks += 1

        inc_judges.append(obs.incumbent_judge_score)
        cand_judges.append(obs.candidate_judge_score)
        judge_diffs.append(obs.candidate_judge_score - obs.incumbent_judge_score)

        inc_tok = max(1, obs.incumbent_tokens)
        cand_tok = max(1, obs.candidate_tokens)
        length_ratios.append(cand_tok / inc_tok)
        inc_lengths.append(inc_tok)
        cand_lengths.append(cand_tok)

        inc_ttfts.append(obs.incumbent_ttft_ms)
        cand_ttfts.append(obs.candidate_ttft_ms)
        inc_tpots.append(obs.incumbent_tpot_ms)
        cand_tpots.append(obs.candidate_tpot_ms)

    mean_inc_j = sum(inc_judges) / n
    mean_cand_j = sum(cand_judges) / n
    mean_diff = sum(judge_diffs) / n
    if n > 1:
        var_diff = sum((d - mean_diff) ** 2 for d in judge_diffs) / (n - 1)
        se_diff = math.sqrt(var_diff / n)
    else:
        se_diff = 0.0
    ci_low = mean_diff - 1.96 * se_diff
    ci_high = mean_diff + 1.96 * se_diff

    edges = (64, 128, 256, 512, 1024)
    hist_inc = _length_histogram(inc_lengths, edges)
    hist_cand = _length_histogram(cand_lengths, edges)
    jsd_bits = jensen_shannon_divergence_bits(hist_inc, hist_cand)

    inc_sv = inc_schema_fail / n
    cand_sv = cand_schema_fail / n
    inc_ref = inc_refusals / n
    cand_ref = cand_refusals / n
    decision_rate = (decision_agreements / decision_eligible) if decision_eligible > 0 else 1.0

    return ShadowDiffReport(
        sample_count=n,
        exact_text_match_rate=round(exact_matches / n, 5),
        mean_token_jaccard=round(jaccard_sum / n, 5),
        decision_field_agreement_rate=round(decision_rate, 5),
        incumbent_schema_violation_rate=round(inc_sv, 5),
        candidate_schema_violation_rate=round(cand_sv, 5),
        schema_violation_delta=round(cand_sv - inc_sv, 5),
        incumbent_refusal_rate=round(inc_ref, 5),
        candidate_refusal_rate=round(cand_ref, 5),
        refusal_rate_delta=round(cand_ref - inc_ref, 5),
        stop_token_leak_rate=round(stop_leaks / n, 5),
        mean_judge_incumbent=round(mean_inc_j, 5),
        mean_judge_candidate=round(mean_cand_j, 5),
        judge_score_delta=round(mean_diff, 5),
        judge_delta_ci95_low=round(ci_low, 5),
        judge_delta_ci95_high=round(ci_high, 5),
        mean_length_ratio=round(sum(length_ratios) / n, 5),
        length_jsd_bits=round(jsd_bits, 5),
        incumbent_ttft_p95_ms=round(percentile(inc_ttfts, 95.0), 2),
        candidate_ttft_p95_ms=round(percentile(cand_ttfts, 95.0), 2),
        incumbent_tpot_p95_ms=round(percentile(inc_tpots, 95.0), 2),
        candidate_tpot_p95_ms=round(percentile(cand_tpots, 95.0), 2),
    )


def simulate_shadow_teeing(
    requests_total: int = 2_000,
    arrival_rate_rps: float = 20.0,
    shadow_workers: int = 8,
    queue_capacity: int = 32,
    incumbent_mean_ms: float = 220.0,
    candidate_mean_ms: float = 420.0,
    candidate_tail_spike_prob: float = 0.04,
    candidate_tail_spike_ms: float = 1_850.0,
    async_enqueue_overhead_ms: float = 0.35,
    seed: int = 20261203,
) -> ShadowTeeSimulation:
    """Simulate async drop-on-full shadow teeing vs coupled synchronous teeing.

    In coupled mode the gateway waits for both incumbent and candidate (or blocks
    on a full unbounded queue), making primary latency max(incumbent, candidate).
    In isolated async mode the gateway enqueues a copy in O(1) time and drops the
    shadow copy whenever the bounded worker queue is full, bounding primary overhead.
    """
    if requests_total <= 0 or arrival_rate_rps <= 0.0 or shadow_workers <= 0:
        raise ValueError("requests_total, arrival_rate_rps, and shadow_workers must be positive")
    rng = random.Random(seed)
    t_now = 0.0
    worker_free_at = [0.0] * shadow_workers
    queue_backlog_times: List[float] = []

    base_latencies: List[float] = []
    async_primary_latencies: List[float] = []
    coupled_primary_latencies: List[float] = []
    shadow_completed = 0
    shadow_dropped = 0

    for _ in range(requests_total):
        inter_arrival_s = rng.expovariate(arrival_rate_rps)
        t_now += inter_arrival_s

        # Drain queued shadow tasks whose start time is now available
        # Advance worker finish times deterministically
        worker_free_at.sort()
        while queue_backlog_times and worker_free_at[0] <= t_now:
            dur_s = queue_backlog_times.pop(0)
            start_s = max(worker_free_at[0], t_now - 1e-6)
            worker_free_at[0] = start_s + dur_s
            worker_free_at.sort()

        # Draw incumbent and candidate service times (log-normal + occasional tail spike)
        inc_ms = max(40.0, rng.lognormvariate(math.log(incumbent_mean_ms), 0.25))
        cand_ms = max(50.0, rng.lognormvariate(math.log(candidate_mean_ms), 0.30))
        if rng.random() < candidate_tail_spike_prob:
            cand_ms += candidate_tail_spike_ms

        base_latencies.append(inc_ms)
        # Async mode: non-blocking copy + try_put into bounded ring buffer
        enqueue_ms = max(0.05, rng.gauss(async_enqueue_overhead_ms, 0.08))
        async_primary_latencies.append(inc_ms + enqueue_ms)

        # Coupled mode: primary waits on both responses
        coupled_primary_latencies.append(max(inc_ms, cand_ms) + enqueue_ms)

        # Shadow pool admission
        cand_s = cand_ms / 1000.0
        if worker_free_at[0] <= t_now:
            worker_free_at[0] = t_now + cand_s
            worker_free_at.sort()
            shadow_completed += 1
        elif len(queue_backlog_times) < queue_capacity:
            queue_backlog_times.append(cand_s)
            shadow_completed += 1
        else:
            shadow_dropped += 1

    base_p99 = percentile(base_latencies, 99.0)
    async_p50 = percentile(async_primary_latencies, 50.0)
    async_p99 = percentile(async_primary_latencies, 99.0)
    coupled_p50 = percentile(coupled_primary_latencies, 50.0)
    coupled_p99 = percentile(coupled_primary_latencies, 99.0)

    return ShadowTeeSimulation(
        requests_total=requests_total,
        queue_capacity=queue_capacity,
        async_primary_p50_ms=round(async_p50, 2),
        async_primary_p99_ms=round(async_p99, 2),
        async_primary_overhead_p99_ms=round(async_p99 - base_p99, 2),
        async_shadow_completed=shadow_completed,
        async_shadow_dropped=shadow_dropped,
        async_shadow_drop_rate=round(shadow_dropped / requests_total, 5),
        coupled_primary_p50_ms=round(coupled_p50, 2),
        coupled_primary_p99_ms=round(coupled_p99, 2),
        coupled_primary_overhead_p99_ms=round(coupled_p99 - base_p99, 2),
    )


def generate_synthetic_shadow_observations(
    n: int = 2_000,
    scenario: str = "healthy",
    seed: int = 20261203,
) -> List[ShadowObservation]:
    """Generate deterministic synthetic shadow observations for Saffron tax-notice triage.

    Scenarios:
      - 'healthy': candidate FP8 / vLLM upgrade passes all Gate 2 checks.
      - 'stop_token_leak': chat-template drift leaks <|im_end|> and bloats output length.
      - 'silent_schema_drift': quantisation change introduces 2.4% schema violations and queue drift.
    """
    rng = random.Random(seed)
    queues = ("gst_compliance", "income_tax", "tds_reconciliation", "customs_review")
    records: List[ShadowObservation] = []

    for idx in range(n):
        q_inc = queues[idx % len(queues)]
        inc_tokens = max(24, int(rng.gauss(145, 22)))
        inc_ttft = max(65.0, rng.gauss(165.0, 28.0))
        inc_tpot = max(8.0, rng.gauss(16.5, 2.4))
        inc_judge = min(1.0, max(0.0, rng.gauss(0.915, 0.045)))
        inc_schema_ok = rng.random() > 0.004
        inc_refused = rng.random() < 0.008

        q_cand = q_inc
        cand_tokens = max(24, int(inc_tokens * rng.gauss(1.02, 0.05)))
        cand_ttft = max(60.0, inc_ttft * rng.gauss(0.94, 0.06))
        cand_tpot = max(7.5, inc_tpot * rng.gauss(0.92, 0.05))
        cand_judge = min(1.0, max(0.0, inc_judge + rng.gauss(0.002, 0.020)))
        cand_schema_ok = rng.random() > 0.0045
        cand_refused = rng.random() < 0.009
        leak_suffix = ""

        if scenario == "stop_token_leak":
            if rng.random() < 0.085:
                cand_tokens = 512
                leak_suffix = " <|im_end|> extra trailing tokens"
                cand_schema_ok = False
                cand_judge = max(0.0, cand_judge - 0.25)
        elif scenario == "silent_schema_drift":
            if rng.random() < 0.028:
                cand_schema_ok = False
                q_cand = queues[(idx + 1) % len(queues)]
                cand_judge = max(0.0, cand_judge - 0.18)
            elif rng.random() < 0.045:
                q_cand = queues[(idx + 2) % len(queues)]
                cand_judge = max(0.0, cand_judge - 0.08)
        elif scenario != "healthy":
            raise ValueError(f"Unknown scenario: {scenario}")

        inc_json = {"queue": q_inc, "confidence_pct": 92} if inc_schema_ok else None
        cand_json = {"queue": q_cand, "confidence_pct": 91} if cand_schema_ok else None
        inc_text = f'{{"queue":"{q_inc}","confidence_pct":92}}' if inc_schema_ok else "malformed json"
        cand_text = (
            f'{{"queue":"{q_cand}","confidence_pct":91}}{leak_suffix}'
            if cand_schema_ok
            else f"malformed json{leak_suffix}"
        )

        records.append(
            ShadowObservation(
                request_id=f"req-{idx:05d}",
                incumbent_text=inc_text,
                candidate_text=cand_text,
                incumbent_json=inc_json,
                candidate_json=cand_json,
                incumbent_schema_ok=inc_schema_ok,
                candidate_schema_ok=cand_schema_ok,
                incumbent_refused=inc_refused,
                candidate_refused=cand_refused,
                incumbent_judge_score=inc_judge,
                candidate_judge_score=cand_judge,
                incumbent_ttft_ms=inc_ttft,
                candidate_ttft_ms=cand_ttft,
                incumbent_tpot_ms=inc_tpot,
                candidate_tpot_ms=cand_tpot,
                incumbent_tokens=inc_tokens,
                candidate_tokens=cand_tokens,
            )
        )
    return records


def report_to_dict(report: ShadowDiffReport) -> Dict[str, Any]:
    """Convert ShadowDiffReport to a plain JSON-serialisable dictionary."""
    return asdict(report)
