"""Prometheus histogram quantile-error engine and TSDB series-cardinality budget calculator.

Proves and quantifies why Prometheus default linear/coarse buckets distort LLM TTFT and TPOT
tail quantiles (p95/p99), compares classic logarithmic histograms against Prometheus Native
Histograms (exponential schema), and calculates TSDB active series, head-block RAM (GiB vs GB),
ingestion rate and cardinality-explosion failures.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

# Standard Prometheus client_python / client_golang default HTTP buckets (seconds)
DEFAULT_PROMETHEUS_BUCKETS_S: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

# Coarse linear buckets commonly misapplied to LLM TTFT (0.5 s step up to 10 s)
COARSE_LINEAR_TTFT_BUCKETS_S: tuple[float, ...] = tuple(
    round(0.5 * k, 3) for k in range(1, 21)
)

# Coarse linear buckets commonly misapplied to LLM TPOT (20 ms step up to 200 ms)
COARSE_LINEAR_TPOT_BUCKETS_S: tuple[float, ...] = tuple(
    round(0.02 * k, 4) for k in range(1, 11)
)

# Labels that MUST NEVER appear on Prometheus time series due to unbounded cardinality
FORBIDDEN_PROMETHEUS_LABELS: frozenset[str] = frozenset(
    {
        "user_id",
        "request_id",
        "session_id",
        "prompt_hash",
        "trace_id",
        "span_id",
        "client_ip",
        "document_id",
        "invoice_id",
        "email",
    }
)


@dataclass(frozen=True)
class HistogramSpec:
    """Definition of a classic or native Prometheus histogram."""

    name: str
    kind: str  # "classic" | "native"
    finite_bounds_s: tuple[float, ...] = ()
    native_schema: int = 3  # bucket growth factor b = 2^(2^-schema)

    @property
    def series_per_label_tuple(self) -> int:
        """Number of TSDB series per unique label combination.

        Classic histogram: B finite buckets + 1 (+Inf) + 1 (_sum) + 1 (_count) = B + 3.
        Native histogram: 1 single TSDB series storing sparse exponential buckets natively.
        """
        if self.kind == "native":
            return 1
        return len(self.finite_bounds_s) + 3


@dataclass(frozen=True)
class QuantileComparisonRow:
    """Comparison of true empirical quantiles against Prometheus histogram estimates."""

    scheme: str
    kind: str
    bucket_count: int
    series_per_label_tuple: int
    true_p50_ms: float
    est_p50_ms: float
    err_p50_pct: float
    true_p95_ms: float
    est_p95_ms: float
    err_p95_pct: float
    true_p99_ms: float
    est_p99_ms: float
    err_p99_pct: float


@dataclass(frozen=True)
class MetricFamilySpec:
    """Cardinality specification for a Prometheus metric family."""

    name: str
    kind: str  # "counter" | "gauge" | "classic_histogram" | "native_histogram"
    labels: Mapping[str, int]  # label_name -> cardinality
    finite_buckets: int = 0  # used only when kind == "classic_histogram"

    def series_count(self) -> int:
        combos = 1
        for card in self.labels.values():
            if card <= 0:
                raise ValueError(f"Label cardinality must be positive in metric {self.name!r}")
            combos *= card
        if self.kind == "classic_histogram":
            return combos * (self.finite_buckets + 3)
        return combos


@dataclass(frozen=True)
class CardinalityBudgetReport:
    """Prometheus TSDB memory, ingestion and disk budget report."""

    total_active_series: int
    per_metric_series: dict[str, int]
    samples_per_second: float
    head_ram_gib: float
    head_ram_gb: float
    retention_disk_gib: float
    retention_disk_gb: float
    forbidden_labels_found: list[str]
    within_series_budget: bool
    series_budget_limit: int


def design_logarithmic_buckets(
    min_s: float,
    max_s: float,
    ratio: float = 1.25,
) -> tuple[float, ...]:
    """Generate geometric (logarithmic) classic Prometheus histogram bucket upper bounds.

    Each bucket boundary satisfies u_k = min_s * ratio^k up to max_s, bounding the
    within-bucket relative width to (ratio - 1) across the entire dynamic range.
    """
    if min_s <= 0 or max_s <= min_s:
        raise ValueError("Require 0 < min_s < max_s")
    if ratio <= 1.01:
        raise ValueError("Require ratio > 1.01")

    bounds: list[float] = []
    cur = min_s
    while cur < max_s * (1.0 - 1e-12):
        bounds.append(round(cur, 6))
        cur *= ratio
    bounds.append(round(max_s, 6))
    return tuple(bounds)


def native_histogram_max_relative_error(schema: int) -> tuple[float, float]:
    """Return (growth_factor, max_worst_case_rel_error_pct) for Prometheus Native Histograms.

    In Prometheus Native Histograms, bucket boundaries follow b^k where b = 2^(2^-schema).
    With linear interpolation across a bucket [b^(k-1), b^k], worst-case relative error for
    a point mass near the lower edge vs upper edge is bounded by (b - 1), and relative to
    the geometric midpoint is bounded by (sqrt(b) - 1).
    """
    if not (-4 <= schema <= 8):
        raise ValueError("Prometheus native histogram schema must be in [-4, 8]")
    growth_factor = 2.0 ** (2.0 ** (-schema))
    worst_rel_err_pct = (growth_factor - 1.0) * 100.0
    return round(growth_factor, 6), round(worst_rel_err_pct, 4)


def histogram_quantile_classic(
    samples_s: Sequence[float] | np.ndarray,
    finite_bounds_s: Sequence[float],
    quantile: float,
) -> float:
    """Exact Prometheus classic ``histogram_quantile(phi, buckets)`` implementation.

    Follows Prometheus PromQL linear-interpolation semantics:
    - Computes cumulative counts C_k for each finite upper bound u_k and C_{+Inf} = N.
    - Target rank r = phi * N.
    - Finds first bucket k where C_k >= r.
    - If k falls in the +Inf bucket, returns the highest finite upper bound u_B
      (Prometheus's well-known upper-bound clamping artefact!).
    - Otherwise linearly interpolates between u_{k-1} (0.0 for k=0) and u_k:
      q_hat = u_{k-1} + (u_k - u_{k-1}) * (r - C_{k-1}) / (C_k - C_{k-1}).
    """
    if not (0.0 <= quantile <= 1.0):
        raise ValueError("quantile must be in [0.0, 1.0]")
    arr = np.asarray(samples_s, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    bounds = sorted(float(b) for b in finite_bounds_s)
    if not bounds:
        raise ValueError("finite_bounds_s must be non-empty")

    total = float(arr.size)
    rank = quantile * total

    prev_bound = 0.0
    prev_cum = 0.0
    for bound in bounds:
        cum = float(np.count_nonzero(arr <= bound))
        if cum >= rank:
            if cum == prev_cum:
                return bound
            fraction = (rank - prev_cum) / (cum - prev_cum)
            return prev_bound + (bound - prev_bound) * fraction
        prev_bound = bound
        prev_cum = cum

    # Prometheus clamps quantiles falling in +Inf to the highest finite bucket boundary
    return bounds[-1]


def histogram_quantile_native(
    samples_s: Sequence[float] | np.ndarray,
    schema: int,
    quantile: float,
    zero_threshold: float = 1e-9,
) -> float:
    """Prometheus Native Histogram exponential-bucket quantile estimator.

    Maps positive observations x > zero_threshold to integer bucket index
    i = ceil(log_b(x)) where b = 2^(2^-schema), representing interval (b^(i-1), b^i],
    and performs exponential interpolation (Prometheus native histogram standard for
    schema >= 0): q_hat = b^(i-1) * b^((rank - prev_cum) / count_i).
    """
    if not (0.0 <= quantile <= 1.0):
        raise ValueError("quantile must be in [0.0, 1.0]")
    if not (-4 <= schema <= 8):
        raise ValueError("schema must be in [-4, 8]")
    arr = np.asarray(samples_s, dtype=np.float64)
    if arr.size == 0:
        return float("nan")

    growth = 2.0 ** (2.0 ** (-schema))
    log_growth = math.log(growth)

    zero_count = int(np.count_nonzero(arr <= zero_threshold))
    pos = arr[arr > zero_threshold]

    bucket_counts: dict[int, int] = {}
    if pos.size > 0:
        indices = np.ceil(np.log(pos) / log_growth).astype(np.int64)
        uniq, cnts = np.unique(indices, return_counts=True)
        for idx, cnt in zip(uniq.tolist(), cnts.tolist()):
            bucket_counts[int(idx)] = int(cnt)

    total = float(arr.size)
    rank = quantile * total
    if rank <= zero_count:
        return 0.0

    cum = float(zero_count)
    for idx in sorted(bucket_counts):
        cnt = float(bucket_counts[idx])
        next_cum = cum + cnt
        if next_cum >= rank:
            frac = (rank - cum) / cnt
            lower = growth ** (idx - 1)
            return lower * (growth**frac)
        cum = next_cum

    max_idx = max(bucket_counts)
    return growth**max_idx


def simulate_llm_latency_samples(
    seed: int = 20261203,
    n_samples: int = 20_000,
) -> dict[str, np.ndarray]:
    """Generate deterministic synthetic LLM TTFT and TPOT latency distributions (seconds).

    Models Saffron Ledger's mixed production workload (Tier T0 simulation):
    - TTFT is bimodal/heavy-tailed:
        68% warm prefix-cache hits (log-normal centred ~140 ms),
        27% cold medium prefills (log-normal centred ~820 ms),
        5% long-context / queue-burst tail (log-normal centred ~3,400 ms).
    - TPOT (inter-token latency) is tight with a batch-congestion tail:
        90% nominal decode (log-normal centred ~19 ms),
        10% batch/KV-contention tail (log-normal centred ~48 ms).
    """
    rng = np.random.default_rng(seed)

    # Bimodal + heavy-tail TTFT (seconds)
    u_ttft = rng.random(n_samples)
    ttft = np.empty(n_samples, dtype=np.float64)
    m_hit = u_ttft < 0.68
    m_cold = (u_ttft >= 0.68) & (u_ttft < 0.95)
    m_tail = u_ttft >= 0.95

    ttft[m_hit] = rng.lognormal(mean=math.log(0.14), sigma=0.30, size=int(np.sum(m_hit)))
    ttft[m_cold] = rng.lognormal(mean=math.log(0.82), sigma=0.38, size=int(np.sum(m_cold)))
    ttft[m_tail] = rng.lognormal(mean=math.log(3.40), sigma=0.45, size=int(np.sum(m_tail)))

    # Decode TPOT / ITL (seconds)
    u_tpot = rng.random(n_samples)
    tpot = np.empty(n_samples, dtype=np.float64)
    m_nom = u_tpot < 0.90
    m_congest = ~m_nom

    tpot[m_nom] = rng.lognormal(mean=math.log(0.019), sigma=0.18, size=int(np.sum(m_nom)))
    tpot[m_congest] = rng.lognormal(mean=math.log(0.048), sigma=0.32, size=int(np.sum(m_congest)))

    return {"ttft_s": ttft, "tpot_s": tpot}


def evaluate_histogram_quantiles(
    samples_s: np.ndarray,
    specs: Sequence[HistogramSpec],
) -> list[QuantileComparisonRow]:
    """Evaluate p50, p95 and p99 quantile estimation errors across histogram designs."""
    true_p50 = float(np.quantile(samples_s, 0.50)) * 1000.0
    true_p95 = float(np.quantile(samples_s, 0.95)) * 1000.0
    true_p99 = float(np.quantile(samples_s, 0.99)) * 1000.0

    rows: list[QuantileComparisonRow] = []
    for spec in specs:
        if spec.kind == "classic":
            est_p50 = histogram_quantile_classic(samples_s, spec.finite_bounds_s, 0.50) * 1000.0
            est_p95 = histogram_quantile_classic(samples_s, spec.finite_bounds_s, 0.95) * 1000.0
            est_p99 = histogram_quantile_classic(samples_s, spec.finite_bounds_s, 0.99) * 1000.0
            b_count = len(spec.finite_bounds_s)
        elif spec.kind == "native":
            est_p50 = histogram_quantile_native(samples_s, spec.native_schema, 0.50) * 1000.0
            est_p95 = histogram_quantile_native(samples_s, spec.native_schema, 0.95) * 1000.0
            est_p99 = histogram_quantile_native(samples_s, spec.native_schema, 0.99) * 1000.0
            # Count populated exponential buckets for reporting
            growth = 2.0 ** (2.0 ** (-spec.native_schema))
            pos = samples_s[samples_s > 1e-9]
            b_count = int(len(np.unique(np.ceil(np.log(pos) / math.log(growth)))))
        else:
            raise ValueError(f"Unknown histogram kind: {spec.kind!r}")

        err_p50 = ((est_p50 - true_p50) / true_p50) * 100.0
        err_p95 = ((est_p95 - true_p95) / true_p95) * 100.0
        err_p99 = ((est_p99 - true_p99) / true_p99) * 100.0

        rows.append(
            QuantileComparisonRow(
                scheme=spec.name,
                kind=spec.kind,
                bucket_count=b_count,
                series_per_label_tuple=spec.series_per_label_tuple,
                true_p50_ms=round(true_p50, 2),
                est_p50_ms=round(est_p50, 2),
                err_p50_pct=round(err_p50, 2),
                true_p95_ms=round(true_p95, 2),
                est_p95_ms=round(est_p95, 2),
                err_p95_pct=round(err_p95, 2),
                true_p99_ms=round(true_p99, 2),
                est_p99_ms=round(est_p99, 2),
                err_p99_pct=round(err_p99, 2),
            )
        )
    return rows


def compute_cardinality_budget(
    metrics: Sequence[MetricFamilySpec],
    scrape_interval_s: float = 15.0,
    retention_days: int = 30,
    bytes_per_active_series_ram: int = 4096,
    bytes_per_sample_disk: float = 1.8,
    series_budget_limit: int = 150_000,
) -> CardinalityBudgetReport:
    """Compute Prometheus TSDB series cardinality, head-block RAM and disk retention footprint.

    Defaults reflect empirical Prometheus TSDB planning figures:
    - ~4,096 B (4 KiB) of head-block RAM per active series (posting lists + chunks + labels)
    - ~1.8 B per compressed Gorilla/XOR sample on disk
    Separates binary GiB (2^30 B) from decimal GB (10^9 B).
    """
    if scrape_interval_s <= 0:
        raise ValueError("scrape_interval_s must be positive")
    if retention_days <= 0:
        raise ValueError("retention_days must be positive")

    per_metric: dict[str, int] = {}
    forbidden_found: set[str] = set()

    for m in metrics:
        per_metric[m.name] = m.series_count()
        for lbl in m.labels:
            if lbl in FORBIDDEN_PROMETHEUS_LABELS:
                forbidden_found.add(f"{m.name}:{lbl}")

    total_series = sum(per_metric.values())
    samples_per_sec = total_series / scrape_interval_s

    head_ram_bytes = total_series * bytes_per_active_series_ram
    total_samples = samples_per_sec * 86_400.0 * retention_days
    disk_bytes = total_samples * bytes_per_sample_disk

    gib = 1024.0**3
    gb = 1_000_000_000.0

    return CardinalityBudgetReport(
        total_active_series=total_series,
        per_metric_series=per_metric,
        samples_per_second=round(samples_per_sec, 2),
        head_ram_gib=round(head_ram_bytes / gib, 4),
        head_ram_gb=round(head_ram_bytes / gb, 4),
        retention_disk_gib=round(disk_bytes / gib, 3),
        retention_disk_gb=round(disk_bytes / gb, 3),
        forbidden_labels_found=sorted(forbidden_found),
        within_series_budget=(total_series <= series_budget_limit and len(forbidden_found) == 0),
        series_budget_limit=series_budget_limit,
    )
