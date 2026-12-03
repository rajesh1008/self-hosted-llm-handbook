"""Multi-dimensional rate limiting (RPM, TPM with reconciliation, concurrency) and hard budgets.

Implements exact deterministic token-bucket admission control with two-phase
pre-flight TPM reservation and post-hoc actual-token reconciliation, plus a
per-tenant hard USD budget ledger with pre-flight cost reservation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass
class TokenBucket:
    """Continuous-refill token bucket allowing bounded post-hoc reconciliation debt."""

    capacity: float
    refill_per_sec: float
    tokens: float
    last_refill_ts: float
    debt_floor: float = 0.0  # <= 0.0; allows bounded negative balance after actual > reserved

    def refill(self, now: float) -> None:
        if now < self.last_refill_ts:
            return
        elapsed = now - self.last_refill_ts
        if elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
            self.last_refill_ts = now

    def can_consume(self, amount: float, now: float) -> bool:
        self.refill(now)
        return self.tokens >= amount

    def consume(self, amount: float, now: float) -> bool:
        self.refill(now)
        if self.tokens < amount:
            return False
        self.tokens -= amount
        return True

    def reconcile(self, reserved: float, actual: float, now: float) -> float:
        """Adjust bucket after actual token usage is known.

        Returns ``delta = actual - reserved``.
        - If ``delta < 0`` (over-reserved): refund ``-delta`` capped at ``capacity``.
        - If ``delta > 0`` (under-estimated): debit ``delta`` down to ``debt_floor``.
        """
        self.refill(now)
        delta = actual - reserved
        if delta < 0:
            self.tokens = min(self.capacity, self.tokens + (-delta))
        elif delta > 0:
            self.tokens = max(self.debt_floor, self.tokens - delta)
        return delta

    def seconds_until_available(self, required: float, now: float) -> float:
        self.refill(now)
        if self.tokens >= required:
            return 0.0
        if self.refill_per_sec <= 0:
            return math.inf
        return (required - self.tokens) / self.refill_per_sec


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a multi-dimensional admission check."""

    allowed: bool
    reason: str | None
    reserved_tokens: int
    retry_after_s: float
    headers: dict[str, str]
    lease_id: str | None = None


@dataclass
class _KeyLimiterState:
    rpm_bucket: TokenBucket
    tpm_bucket: TokenBucket
    active_streams: int = 0
    max_concurrent_streams: int = 1
    total_reserved_tokens: int = 0
    total_actual_tokens: int = 0
    total_refunded_tokens: int = 0
    total_debt_tokens: int = 0


class MultiDimRateLimiter:
    """Enforces RPM, two-phase TPM, and concurrent-stream caps per virtual key."""

    def __init__(
        self,
        *,
        output_reserve_alpha: float = 1.0,
        burst_multiplier: float = 1.0,
        debt_floor_fraction: float = 0.25,
    ) -> None:
        if not (0.0 < output_reserve_alpha <= 1.0):
            raise ValueError("output_reserve_alpha must be in (0, 1].")
        if burst_multiplier < 1.0:
            raise ValueError("burst_multiplier must be >= 1.0.")
        if debt_floor_fraction < 0.0:
            raise ValueError("debt_floor_fraction must be >= 0.0.")
        self.output_reserve_alpha = output_reserve_alpha
        self.burst_multiplier = burst_multiplier
        self.debt_floor_fraction = debt_floor_fraction
        self._states: dict[str, _KeyLimiterState] = {}
        self._leases: dict[str, tuple[str, int, bool]] = {}  # lease_id -> (key_id, reserved_tokens, released)
        self._lease_seq = 0

    def register_key(
        self,
        key_id: str,
        *,
        rpm_limit: int,
        tpm_limit: int,
        max_concurrent_streams: int,
        now: float = 0.0,
    ) -> None:
        rpm_cap = float(rpm_limit) * self.burst_multiplier
        tpm_cap = float(tpm_limit) * self.burst_multiplier
        self._states[key_id] = _KeyLimiterState(
            rpm_bucket=TokenBucket(
                capacity=rpm_cap,
                refill_per_sec=rpm_limit / 60.0,
                tokens=rpm_cap,
                last_refill_ts=now,
                debt_floor=0.0,
            ),
            tpm_bucket=TokenBucket(
                capacity=tpm_cap,
                refill_per_sec=tpm_limit / 60.0,
                tokens=tpm_cap,
                last_refill_ts=now,
                debt_floor=-tpm_cap * self.debt_floor_fraction,
            ),
            active_streams=0,
            max_concurrent_streams=max_concurrent_streams,
        )

    def estimate_reservation(self, prompt_tokens_est: int, max_tokens: int) -> int:
        """Compute pre-flight TPM reservation: T_res = T_prompt_est + ceil(alpha * M_max)."""
        if prompt_tokens_est < 0 or max_tokens < 0:
            raise ValueError("Token estimates must be non-negative.")
        return prompt_tokens_est + int(math.ceil(self.output_reserve_alpha * max_tokens))

    def _build_headers(self, state: _KeyLimiterState, now: float, retry_after_s: float = 0.0) -> dict[str, str]:
        state.rpm_bucket.refill(now)
        state.tpm_bucket.refill(now)
        headers = {
            "x-ratelimit-limit-requests": str(int(round(state.rpm_bucket.refill_per_sec * 60.0))),
            "x-ratelimit-remaining-requests": str(max(0, int(math.floor(state.rpm_bucket.tokens)))),
            "x-ratelimit-limit-tokens": str(int(round(state.tpm_bucket.refill_per_sec * 60.0))),
            "x-ratelimit-remaining-tokens": str(max(0, int(math.floor(state.tpm_bucket.tokens)))),
            "x-ratelimit-active-streams": str(state.active_streams),
            "x-ratelimit-limit-streams": str(state.max_concurrent_streams),
        }
        if retry_after_s > 0:
            headers["retry-after"] = f"{retry_after_s:.2f}"
        return headers

    def acquire(
        self,
        key_id: str,
        *,
        prompt_tokens_est: int,
        max_tokens: int,
        now: float,
    ) -> RateLimitDecision:
        """Atomically check and acquire concurrency, RPM, and TPM reservation."""
        state = self._states[key_id]
        reserved = self.estimate_reservation(prompt_tokens_est, max_tokens)

        if state.active_streams >= state.max_concurrent_streams:
            headers = self._build_headers(state, now, retry_after_s=1.0)
            return RateLimitDecision(
                allowed=False,
                reason="concurrent_stream_limit_exceeded",
                reserved_tokens=0,
                retry_after_s=1.0,
                headers=headers,
            )

        if not state.rpm_bucket.can_consume(1.0, now):
            wait = state.rpm_bucket.seconds_until_available(1.0, now)
            headers = self._build_headers(state, now, retry_after_s=wait)
            return RateLimitDecision(
                allowed=False,
                reason="rpm_limit_exceeded",
                reserved_tokens=0,
                retry_after_s=wait,
                headers=headers,
            )

        if reserved > state.tpm_bucket.capacity:
            headers = self._build_headers(state, now, retry_after_s=0.0)
            return RateLimitDecision(
                allowed=False,
                reason="request_exceeds_tpm_capacity",
                reserved_tokens=0,
                retry_after_s=0.0,
                headers=headers,
            )

        if not state.tpm_bucket.can_consume(float(reserved), now):
            wait = state.tpm_bucket.seconds_until_available(float(reserved), now)
            headers = self._build_headers(state, now, retry_after_s=wait)
            return RateLimitDecision(
                allowed=False,
                reason="tpm_limit_exceeded",
                reserved_tokens=0,
                retry_after_s=wait,
                headers=headers,
            )

        # Commit all three dimensions atomically.
        state.rpm_bucket.consume(1.0, now)
        state.tpm_bucket.consume(float(reserved), now)
        state.active_streams += 1
        state.total_reserved_tokens += reserved
        self._lease_seq += 1
        lease_id = f"lease-{self._lease_seq:06d}"
        self._leases[lease_id] = (key_id, reserved, False)
        headers = self._build_headers(state, now)
        return RateLimitDecision(
            allowed=True,
            reason=None,
            reserved_tokens=reserved,
            retry_after_s=0.0,
            headers=headers,
            lease_id=lease_id,
        )

    def reconcile_and_release(
        self,
        lease_id: str,
        *,
        actual_total_tokens: int,
        now: float,
    ) -> float:
        """Reconcile actual tokens against reserved tokens and release stream slot.

        Idempotent: calling twice on the same lease is a no-op returning 0.0.
        """
        key_id, reserved, released = self._leases[lease_id]
        if released:
            return 0.0
        state = self._states[key_id]
        delta = state.tpm_bucket.reconcile(float(reserved), float(actual_total_tokens), now)
        state.active_streams = max(0, state.active_streams - 1)
        state.total_actual_tokens += actual_total_tokens
        if delta < 0:
            state.total_refunded_tokens += int(round(-delta))
        elif delta > 0:
            state.total_debt_tokens += int(round(delta))
        self._leases[lease_id] = (key_id, reserved, True)
        return delta

    def stats(self, key_id: str, now: float) -> dict[str, Any]:
        state = self._states[key_id]
        state.rpm_bucket.refill(now)
        state.tpm_bucket.refill(now)
        return {
            "rpm_remaining": round(state.rpm_bucket.tokens, 3),
            "tpm_remaining": round(state.tpm_bucket.tokens, 3),
            "active_streams": state.active_streams,
            "total_reserved_tokens": state.total_reserved_tokens,
            "total_actual_tokens": state.total_actual_tokens,
            "total_refunded_tokens": state.total_refunded_tokens,
            "total_debt_tokens": state.total_debt_tokens,
        }


def tpm_effective_throughput_model(
    tpm_limit: int,
    mean_prompt_tokens: int,
    max_tokens: int,
    mean_actual_output_tokens: int,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Analytical comparison of naive pre-flight reservation vs post-hoc reconciliation.

    Without reconciliation, each request permanently consumes
    ``T_res = mean_prompt_tokens + alpha * max_tokens`` from the TPM bucket,
    throttling achievable requests/min to ``tpm_limit / T_res``.
    With exact post-hoc reconciliation, steady-state consumption equals
    ``T_act = mean_prompt_tokens + mean_actual_output_tokens``, restoring
    throughput to ``tpm_limit / T_act`` (a speedup factor of ``rho = T_res / T_act``).
    """
    t_res = mean_prompt_tokens + alpha * max_tokens
    t_act = mean_prompt_tokens + mean_actual_output_tokens
    if t_res <= 0 or t_act <= 0:
        raise ValueError("Token totals must be positive.")
    rpm_no_reconcile = tpm_limit / t_res
    rpm_with_reconcile = tpm_limit / t_act
    over_reservation_ratio = t_res / t_act
    wasted_tpm_fraction = max(0.0, (t_res - t_act) / t_res)
    return {
        "reserved_tokens_per_req": round(t_res, 2),
        "actual_tokens_per_req": round(t_act, 2),
        "over_reservation_ratio": round(over_reservation_ratio, 4),
        "rpm_without_reconciliation": round(rpm_no_reconcile, 2),
        "rpm_with_reconciliation": round(rpm_with_reconcile, 2),
        "wasted_tpm_fraction": round(wasted_tpm_fraction, 4),
    }


@dataclass
class TenantBudgetState:
    """Per-tenant hard monthly budget state with pre-flight reservation support."""

    tenant_id: str
    hard_limit_usd: float
    soft_alert_fraction: float = 0.80
    settled_usd: float = 0.0
    reserved_usd: float = 0.0
    soft_alert_triggered: bool = False
    denied_requests: int = 0
    reservations: dict[str, float] = field(default_factory=dict)

    @property
    def committed_usd(self) -> float:
        return self.settled_usd + self.reserved_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.hard_limit_usd - self.committed_usd)


class BudgetLedger:
    """Enforces hard per-tenant USD ceilings with atomic reserve/settle."""

    def __init__(self, *, use_preflight_reservation: bool = True) -> None:
        self.use_preflight_reservation = use_preflight_reservation
        self._tenants: dict[str, TenantBudgetState] = {}
        self._seq = 0

    def register_tenant(
        self,
        tenant_id: str,
        hard_limit_usd: float,
        *,
        soft_alert_fraction: float = 0.80,
        initial_settled_usd: float = 0.0,
    ) -> None:
        if hard_limit_usd < 0:
            raise ValueError("hard_limit_usd must be >= 0.")
        self._tenants[tenant_id] = TenantBudgetState(
            tenant_id=tenant_id,
            hard_limit_usd=hard_limit_usd,
            soft_alert_fraction=soft_alert_fraction,
            settled_usd=initial_settled_usd,
        )

    def reserve(self, tenant_id: str, worst_case_cost_usd: float) -> tuple[bool, str | None]:
        """Check budget and optionally reserve worst-case request cost."""
        state = self._tenants[tenant_id]
        if worst_case_cost_usd < 0:
            raise ValueError("Cost must be non-negative.")

        if self.use_preflight_reservation:
            if state.committed_usd + worst_case_cost_usd > state.hard_limit_usd + 1e-12:
                state.denied_requests += 1
                return False, None
            self._seq += 1
            res_id = f"bud-{self._seq:06d}"
            state.reserved_usd += worst_case_cost_usd
            state.reservations[res_id] = worst_case_cost_usd
            return True, res_id

        # Non-reserving mode: only checks already-settled spend (vulnerable to concurrent overshoot!).
        if state.settled_usd >= state.hard_limit_usd - 1e-12:
            state.denied_requests += 1
            return False, None
        self._seq += 1
        res_id = f"bud-{self._seq:06d}"
        state.reservations[res_id] = 0.0
        return True, res_id

    def settle(self, tenant_id: str, reservation_id: str, actual_cost_usd: float) -> bool:
        """Settle actual cost, release reservation, and return whether soft alert fired."""
        state = self._tenants[tenant_id]
        reserved = state.reservations.pop(reservation_id, 0.0)
        state.reserved_usd = max(0.0, state.reserved_usd - reserved)
        state.settled_usd += max(0.0, actual_cost_usd)
        if (
            state.hard_limit_usd > 0
            and state.settled_usd >= state.hard_limit_usd * state.soft_alert_fraction
            and not state.soft_alert_triggered
        ):
            state.soft_alert_triggered = True
            return True
        return False

    def snapshot(self, tenant_id: str) -> dict[str, Any]:
        s = self._tenants[tenant_id]
        overshoot = max(0.0, s.settled_usd - s.hard_limit_usd)
        return {
            "tenant_id": s.tenant_id,
            "hard_limit_usd": round(s.hard_limit_usd, 6),
            "settled_usd": round(s.settled_usd, 6),
            "reserved_usd": round(s.reserved_usd, 6),
            "remaining_usd": round(s.remaining_usd, 6),
            "overshoot_usd": round(overshoot, 6),
            "soft_alert_triggered": s.soft_alert_triggered,
            "denied_requests": s.denied_requests,
        }


def budget_overshoot_bound(max_concurrent_streams: int, max_cost_per_request_usd: float) -> float:
    """Worst-case concurrent USD overshoot when pre-flight reservation is omitted."""
    if max_concurrent_streams < 0 or max_cost_per_request_usd < 0:
        raise ValueError("Inputs must be non-negative.")
    return max_concurrent_streams * max_cost_per_request_usd
