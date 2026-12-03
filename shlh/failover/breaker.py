"""Failure taxonomy, inference health classification, and sliding-window circuit breaker.

Models the distinct failure modes of self-hosted LLM inference fleets—including
silent semantic/schema degradation and stuck decode streams where HTTP 200 or open
TCP sockets mask real failures—and implements a deterministic time-windowed
Closed -> Open -> Half-Open circuit breaker with exponential cooldown backoff and
exact binomial false-trip sizing.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple


class FailureClass(str, Enum):
    """Canonical failure taxonomy for self-hosted and hybrid LLM inference."""

    HEALTHY = "healthy"
    GPU_OOM_STORM = "gpu_oom_storm"
    ENGINE_HANG = "engine_hang"
    QUEUE_SATURATION = "queue_saturation"
    HTTP_5XX_SPIKE = "http_5xx_spike"
    SILENT_SEMANTIC_DEGRADATION = "silent_semantic_degradation"
    REGIONAL_NETWORK_PARTITION = "regional_network_partition"


class BreakerState(str, Enum):
    """Three-state circuit breaker finite-state machine."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class OutcomeEvent:
    """Single observed inference outcome fed into the circuit breaker."""

    timestamp_s: float
    http_status: int
    latency_ms: float
    ttft_ms: float = 0.0
    max_tbt_ms: float = 0.0
    schema_valid: bool = True
    oom_flag: bool = False
    network_error: bool = False
    queue_depth: int = 0

    def is_transport_or_server_error(self) -> bool:
        """True for HTTP 5xx, 408/429 overload, OOM, or network errors."""
        return (
            self.network_error
            or self.oom_flag
            or self.http_status == 0
            or self.http_status in (408, 429)
            or self.http_status >= 500
        )


def classify_inference_failure(
    event: OutcomeEvent,
    *,
    tbt_stall_threshold_ms: float = 4_000.0,
    ttft_hang_threshold_ms: float = 10_000.0,
    queue_saturation_depth: int = 64,
) -> FailureClass:
    """Classify a single inference observation into the Unit 68 failure taxonomy.

    Order of precedence reflects root-cause diagnostic specificity:
    1. Network partition (transport unreachable / DNS / TLS / TCP reset).
    2. GPU OOM storm (explicit OOM or HTTP 507/503 with OOM marker).
    3. Engine hang / stuck decode (socket open, stalled TBT or TTFT > hang ceiling).
    4. Queue saturation (HTTP 429/503 with elevated admission queue depth).
    5. Generic HTTP 5xx server failure.
    6. Silent semantic degradation (HTTP 200 OK, yet schema/grammar/stop check failed).
    7. Healthy.
    """
    if event.network_error or event.http_status == 0:
        return FailureClass.REGIONAL_NETWORK_PARTITION
    if event.oom_flag or event.http_status == 507:
        return FailureClass.GPU_OOM_STORM
    if (
        event.max_tbt_ms >= tbt_stall_threshold_ms
        or event.ttft_ms >= ttft_hang_threshold_ms
        or event.http_status in (408, 504)
    ):
        return FailureClass.ENGINE_HANG
    if event.http_status in (429, 503) and event.queue_depth >= queue_saturation_depth:
        return FailureClass.QUEUE_SATURATION
    if event.http_status >= 500 or event.http_status == 429:
        return FailureClass.HTTP_5XX_SPIKE
    if 200 <= event.http_status < 300 and not event.schema_valid:
        return FailureClass.SILENT_SEMANTIC_DEGRADATION
    return FailureClass.HEALTHY


@dataclass(frozen=True)
class BreakerConfig:
    """Configuration for a multi-signal sliding-window circuit breaker."""

    window_s: float = 60.0
    min_samples: int = 20
    error_rate_threshold: float = 0.20
    schema_fail_rate_threshold: float = 0.08
    p95_latency_threshold_ms: float = 3_500.0
    consecutive_hang_threshold: int = 3
    cooldown_base_s: float = 30.0
    cooldown_max_s: float = 240.0
    half_open_max_probes: int = 5
    half_open_success_required: int = 4
    tbt_stall_threshold_ms: float = 4_000.0
    ttft_hang_threshold_ms: float = 10_000.0

    def __post_init__(self) -> None:
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if not (0.0 < self.error_rate_threshold <= 1.0):
            raise ValueError("error_rate_threshold must lie in (0, 1]")
        if not (0.0 < self.schema_fail_rate_threshold <= 1.0):
            raise ValueError("schema_fail_rate_threshold must lie in (0, 1]")
        if self.half_open_success_required > self.half_open_max_probes:
            raise ValueError("half_open_success_required cannot exceed half_open_max_probes")
        if self.cooldown_base_s <= 0 or self.cooldown_max_s < self.cooldown_base_s:
            raise ValueError("invalid cooldown bounds")


@dataclass(frozen=True)
class BreakerSnapshot:
    """Point-in-time telemetry snapshot of the circuit breaker."""

    state: BreakerState
    window_samples: int
    error_rate: float
    schema_fail_rate: float
    p95_latency_ms: float
    consecutive_hangs: int
    trip_count: int
    current_cooldown_s: float
    last_trip_reason: Optional[str]


def _percentile(values: List[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 1] without external deps."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def binomial_false_trip_probability(
    n_samples: int,
    baseline_error_rate: float,
    error_rate_threshold: float,
) -> float:
    """Exact probability that a healthy node trips the error-rate breaker by chance.

    Computes P(X >= ceil(theta * n)) for X ~ Binomial(n, p0), where p0 is the
    intrinsic healthy error rate (e.g. 1% transient noise) and theta is the trip
    threshold. Uses exact integer combinatorics (`math.comb`).
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not (0.0 <= baseline_error_rate <= 1.0):
        raise ValueError("baseline_error_rate must lie in [0, 1]")
    if not (0.0 < error_rate_threshold <= 1.0):
        raise ValueError("error_rate_threshold must lie in (0, 1]")

    k_min = math.ceil(error_rate_threshold * n_samples - 1e-12)
    if k_min <= 0:
        return 1.0
    if k_min > n_samples:
        return 0.0
    if baseline_error_rate == 0.0:
        return 0.0
    if baseline_error_rate == 1.0:
        return 1.0

    prob = 0.0
    for k in range(k_min, n_samples + 1):
        prob += (
            math.comb(n_samples, k)
            * (baseline_error_rate ** k)
            * ((1.0 - baseline_error_rate) ** (n_samples - k))
        )
    return min(1.0, max(0.0, prob))


class SlidingWindowCircuitBreaker:
    """Multi-signal sliding-window circuit breaker for LLM inference endpoints.

    Supports four independent trip triggers in CLOSED state:
    - Transport/5xx/OOM error rate >= error_rate_threshold (once window >= min_samples)
    - Silent semantic/schema failure rate on 2xx >= schema_fail_rate_threshold
    - Sliding-window p95 latency >= p95_latency_threshold_ms
    - Consecutive engine-hang / network-unreachable events >= consecutive_hang_threshold
      (fast-trip without waiting for min_samples, crucial for dead or rebooting boxes)
    """

    def __init__(self, name: str, config: Optional[BreakerConfig] = None) -> None:
        self.name = name
        self.config = config or BreakerConfig()
        self._state: BreakerState = BreakerState.CLOSED
        self._events: Deque[OutcomeEvent] = deque()
        self._opened_at_s: Optional[float] = None
        self._consecutive_hangs: int = 0
        self._trip_count: int = 0
        self._last_trip_reason: Optional[str] = None
        self._half_open_in_flight: int = 0
        self._half_open_successes: int = 0
        self._half_open_failures: int = 0
        self.transitions: List[Tuple[float, BreakerState, BreakerState, str]] = []

    @property
    def state(self) -> BreakerState:
        return self._state

    @property
    def current_cooldown_s(self) -> float:
        if self._trip_count <= 1:
            return self.config.cooldown_base_s
        backoff = self.config.cooldown_base_s * (2 ** (self._trip_count - 1))
        return min(self.config.cooldown_max_s, backoff)

    def _evict_expired(self, now_s: float) -> None:
        cutoff = now_s - self.config.window_s
        while self._events and self._events[0].timestamp_s < cutoff:
            self._events.popleft()

    def _transition(self, now_s: float, new_state: BreakerState, reason: str) -> None:
        if new_state == self._state:
            return
        old = self._state
        self._state = new_state
        self.transitions.append((now_s, old, new_state, reason))
        if new_state == BreakerState.OPEN:
            self._opened_at_s = now_s
            self._trip_count += 1
            self._last_trip_reason = reason
            self._half_open_in_flight = 0
            self._half_open_successes = 0
            self._half_open_failures = 0
        elif new_state == BreakerState.HALF_OPEN:
            self._half_open_in_flight = 0
            self._half_open_successes = 0
            self._half_open_failures = 0
        elif new_state == BreakerState.CLOSED:
            self._opened_at_s = None
            self._consecutive_hangs = 0
            self._trip_count = 0
            self._events.clear()

    def allow_request(self, now_s: float) -> bool:
        """Check whether a new request may proceed to the protected endpoint."""
        self._evict_expired(now_s)
        if self._state == BreakerState.CLOSED:
            return True

        if self._state == BreakerState.OPEN:
            assert self._opened_at_s is not None
            if (now_s - self._opened_at_s) >= self.current_cooldown_s:
                self._transition(now_s, BreakerState.HALF_OPEN, "cooldown_elapsed")
            else:
                return False

        # HALF_OPEN: admit bounded probes only
        total_probes_started = (
            self._half_open_in_flight
            + self._half_open_successes
            + self._half_open_failures
        )
        if total_probes_started < self.config.half_open_max_probes:
            self._half_open_in_flight += 1
            return True
        return False

    def record(self, event: OutcomeEvent) -> FailureClass:
        """Record an inference outcome and update circuit breaker state."""
        now_s = event.timestamp_s
        self._evict_expired(now_s)
        fclass = classify_inference_failure(
            event,
            tbt_stall_threshold_ms=self.config.tbt_stall_threshold_ms,
            ttft_hang_threshold_ms=self.config.ttft_hang_threshold_ms,
        )

        if self._state == BreakerState.HALF_OPEN:
            if self._half_open_in_flight > 0:
                self._half_open_in_flight -= 1
            probe_ok = (
                fclass == FailureClass.HEALTHY
                and event.latency_ms < self.config.p95_latency_threshold_ms
            )
            if probe_ok:
                self._half_open_successes += 1
                if self._half_open_successes >= self.config.half_open_success_required:
                    self._transition(now_s, BreakerState.CLOSED, "half_open_probes_passed")
            else:
                self._half_open_failures += 1
                max_allowed_failures = (
                    self.config.half_open_max_probes
                    - self.config.half_open_success_required
                )
                if (
                    fclass in (FailureClass.GPU_OOM_STORM, FailureClass.ENGINE_HANG, FailureClass.REGIONAL_NETWORK_PARTITION)
                    or self._half_open_failures > max_allowed_failures
                ):
                    self._transition(
                        now_s,
                        BreakerState.OPEN,
                        f"half_open_probe_failed:{fclass.value}",
                    )
            return fclass

        if self._state == BreakerState.OPEN:
            return fclass

        # CLOSED state evaluation
        self._events.append(event)
        if fclass in (
            FailureClass.ENGINE_HANG,
            FailureClass.REGIONAL_NETWORK_PARTITION,
            FailureClass.GPU_OOM_STORM,
        ):
            self._consecutive_hangs += 1
        else:
            self._consecutive_hangs = 0

        if self._consecutive_hangs >= self.config.consecutive_hang_threshold:
            self._transition(
                now_s,
                BreakerState.OPEN,
                f"consecutive_fatal_failures:{fclass.value}:{self._consecutive_hangs}",
            )
            return fclass

        snap = self.snapshot(now_s)
        if snap.window_samples >= self.config.min_samples:
            if snap.error_rate >= self.config.error_rate_threshold:
                self._transition(
                    now_s,
                    BreakerState.OPEN,
                    f"error_rate:{snap.error_rate:.3f}>={self.config.error_rate_threshold:.3f}",
                )
            elif snap.schema_fail_rate >= self.config.schema_fail_rate_threshold:
                self._transition(
                    now_s,
                    BreakerState.OPEN,
                    f"schema_fail_rate:{snap.schema_fail_rate:.3f}>={self.config.schema_fail_rate_threshold:.3f}",
                )
            elif snap.p95_latency_ms >= self.config.p95_latency_threshold_ms:
                self._transition(
                    now_s,
                    BreakerState.OPEN,
                    f"p95_latency_ms:{snap.p95_latency_ms:.1f}>={self.config.p95_latency_threshold_ms:.1f}",
                )
        return fclass

    def snapshot(self, now_s: float) -> BreakerSnapshot:
        """Compute current sliding-window metrics without mutating state."""
        self._evict_expired(now_s)
        n = len(self._events)
        if n == 0:
            return BreakerSnapshot(
                state=self._state,
                window_samples=0,
                error_rate=0.0,
                schema_fail_rate=0.0,
                p95_latency_ms=0.0,
                consecutive_hangs=self._consecutive_hangs,
                trip_count=self._trip_count,
                current_cooldown_s=self.current_cooldown_s,
                last_trip_reason=self._last_trip_reason,
            )

        err_count = sum(1 for e in self._events if e.is_transport_or_server_error())
        ok_events = [e for e in self._events if 200 <= e.http_status < 300 and not e.network_error and not e.oom_flag]
        schema_fails = sum(1 for e in ok_events if not e.schema_valid)
        latencies = [e.latency_ms for e in self._events]

        return BreakerSnapshot(
            state=self._state,
            window_samples=n,
            error_rate=err_count / n,
            schema_fail_rate=(schema_fails / len(ok_events)) if ok_events else 0.0,
            p95_latency_ms=_percentile(latencies, 0.95),
            consecutive_hangs=self._consecutive_hangs,
            trip_count=self._trip_count,
            current_cooldown_s=self.current_cooldown_s,
            last_trip_reason=self._last_trip_reason,
        )
