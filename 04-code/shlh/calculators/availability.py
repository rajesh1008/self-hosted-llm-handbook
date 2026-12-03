"""Availability arithmetic for what you inherit when you own the runtime (Chapter 2).

Steady-state unavailability of one replica is failures per hour x hours to restore.
Two replicas fail together either because of a common cause (the same driver update,
the same bad model push) or because independent failures overlap. The common-cause
share dominates long before the independent overlap matters.
"""
from __future__ import annotations

HOURS_PER_MONTH = 730


def unavailability_single(failures_per_month: float, hours_to_restore: float) -> float:
    return failures_per_month * hours_to_restore / HOURS_PER_MONTH


def unavailability_replicated(failures_per_month: float, hours_to_restore: float,
                              replicas: int = 2, common_cause_share: float = 0.0) -> float:
    """Approximate unavailability of N replicas when a share of failures hits all at once.

    common-cause part: c x u1 (every replica down together)
    independent part:  ((1 - c) x u1) ** N (all replicas down by coincidence)
    Valid while u1 is small (well under 0.1).
    """
    u1 = unavailability_single(failures_per_month, hours_to_restore)
    c = common_cause_share
    return c * u1 + ((1 - c) * u1) ** replicas


def downtime_minutes_per_month(unavailability: float) -> float:
    return unavailability * HOURS_PER_MONTH * 60


def allowed_failures_per_month(target_availability: float, hours_to_restore: float) -> float:
    """Largest single-replica failure rate that still meets the target."""
    return (1 - target_availability) * HOURS_PER_MONTH / hours_to_restore


def gpu_days_per_interruption(gpus: int, days: float, interruptions: int) -> float:
    return gpus * days / interruptions


def oncall_people(weeks_on_in_every: int = 4, tiers: int = 1) -> int:
    """People needed so nobody is on call more than one week in `weeks_on_in_every`, per tier."""
    return weeks_on_in_every * tiers
