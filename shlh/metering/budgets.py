"""Soft/hard token & cost budgets, burn-rate anomaly alerts, and CFO reports.

Implements multi-window calendar-aware burn-rate anomaly detection (analogous
to SRE multi-window error-budget alerting) and builds CFO-ready monthly
chargeback ledgers linked to Saffron Ledger Services business units.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from shlh.metering.allocation import AllocationAnalysis, INR_PER_USD
from shlh.metering.records import ReconciliationSummary


@dataclass(frozen=True)
class BudgetPolicy:
    """Monthly governance policy for one tenant / cost centre."""

    tenant_id: str
    business_unit: str
    cost_centre: str
    mode: str  # "showback" or "chargeback"
    monthly_budget_usd: float
    soft_threshold_pct: float = 80.0
    hard_threshold_pct: float = 100.0
    grace_burst_pct: float = 10.0  # Allowed temporary burst before hard reject
    soft_action: str = "alert_and_downgrade_priority"
    hard_action: str = "hard_reject_429"
    fast_burn_1h_multiplier: float = 6.0
    fast_burn_6h_multiplier: float = 3.0
    slow_burn_24h_multiplier: float = 1.8
    slow_burn_72h_multiplier: float = 1.35

    def __post_init__(self) -> None:
        if self.mode not in ("showback", "chargeback"):
            raise ValueError(f"Invalid budget mode: {self.mode!r}")
        if self.monthly_budget_usd <= 0:
            raise ValueError("monthly_budget_usd must be positive.")
        if not (0 < self.soft_threshold_pct <= self.hard_threshold_pct):
            raise ValueError("Require 0 < soft_threshold_pct <= hard_threshold_pct.")
        if self.grace_burst_pct < 0:
            raise ValueError("grace_burst_pct must be non-negative.")

    @property
    def soft_limit_usd(self) -> float:
        return self.monthly_budget_usd * (self.soft_threshold_pct / 100.0)

    @property
    def hard_limit_usd(self) -> float:
        return self.monthly_budget_usd * (self.hard_threshold_pct / 100.0)

    @property
    def absolute_cutoff_usd(self) -> float:
        return self.monthly_budget_usd * ((self.hard_threshold_pct + self.grace_burst_pct) / 100.0)


@dataclass(frozen=True)
class BurnAlert:
    """Alert emitted by the calendar-aware multi-window burn-rate detector."""

    hour_index: int  # 0-based hour of the month
    day_of_month: int  # 1-based day
    tenant_id: str
    severity: str  # "critical_fast_burn", "warning_slow_burn", "soft_budget_crossed", "hard_budget_crossed"
    burn_ratio_short: float
    burn_ratio_long: float
    cumulative_spend_usd: float
    projected_month_end_usd: float
    recommended_action: str
    reason: str


@dataclass(frozen=True)
class BurnEvaluationResult:
    """Full trajectory diagnostics for one tenant over an hourly billing period."""

    tenant_id: str
    monthly_budget_usd: float
    cumulative_spend_usd: float
    budget_utilisation_pct: float
    final_enforcement_state: str  # "normal", "soft_throttled", "grace_burst", "hard_rejected", "showback_only"
    alerts: tuple[BurnAlert, ...]
    max_1h_burn_ratio: float
    max_24h_burn_ratio: float
    first_alert_hour: int | None


def build_calendar_hourly_weights(
    days: int = 31,
    *,
    month_end_start_day: int | None = None,
    month_end_multiplier: float = 1.0,
    weekend_weight: float = 0.15,
    first_day_weekday: int = 3,  # 1 Oct 2026 = Thursday (Mon=0..Sun=6)
) -> list[float]:
    """Build deterministic expected hourly spend weights summing to 1.0.

    Encodes weekday/weekend business-hour cadence (IST 09:00-20:00 peak) and
    optional known month-end spikes (e.g., Tax Advisory days 25-31 at 2.2x)
    so calendar-aware burn detection does not page on scheduled filing surges.
    """
    if days <= 0:
        raise ValueError("days must be positive.")
    if month_end_multiplier < 1.0:
        raise ValueError("month_end_multiplier must be >= 1.0.")

    weights: list[float] = []
    for d in range(1, days + 1):
        wd = (first_day_weekday + d - 1) % 7
        day_factor = 1.0 if wd < 5 else weekend_weight
        if month_end_start_day is not None and d >= month_end_start_day:
            day_factor *= month_end_multiplier
        for h in range(24):
            # Business-hour intraday shape (09:00-19:59 peak = 1.8, off-hours = 0.35)
            hour_factor = 1.8 if 9 <= h <= 19 else 0.35
            weights.append(day_factor * hour_factor)

    total = sum(weights)
    return [w / total for w in weights]


def evaluate_hourly_burn(
    policy: BudgetPolicy,
    hourly_actual_usd: Sequence[float],
    hourly_expected_weights: Sequence[float],
) -> BurnEvaluationResult:
    """Evaluate soft/hard thresholds and multi-window burn-rate alerts over a month.

    Compares actual spend over rolling (1h, 6h) and (24h, 72h) windows against
    the calendar-adjusted expected spend for those exact same hours.
    """
    if len(hourly_actual_usd) != len(hourly_expected_weights):
        raise ValueError("Actual and expected series must have identical length.")
    if not hourly_actual_usd:
        raise ValueError("Hourly series cannot be empty.")

    n = len(hourly_actual_usd)
    expected_usd = [policy.monthly_budget_usd * w for w in hourly_expected_weights]

    alerts: list[BurnAlert] = []
    cum_actual = 0.0
    cum_expected = 0.0
    soft_fired = False
    hard_fired = False
    last_fast_alert_hour = -24
    last_slow_alert_hour = -48
    max_1h = 0.0
    max_24h = 0.0

    for i in range(n):
        act = hourly_actual_usd[i]
        if act < 0:
            raise ValueError("Hourly spend must be non-negative.")
        cum_actual += act
        cum_expected += expected_usd[i]
        day = (i // 24) + 1

        # Project month-end spend by scaling remaining expected budget by recent pace
        remaining_expected = max(0.0, policy.monthly_budget_usd - cum_expected)
        pace = (cum_actual / cum_expected) if cum_expected > 0 else 1.0
        projected = cum_actual + remaining_expected * pace

        # Rolling window burn ratios (calendar-adjusted)
        def _win_ratio(win: int) -> float:
            start = max(0, i - win + 1)
            a_sum = sum(hourly_actual_usd[start : i + 1])
            e_sum = sum(expected_usd[start : i + 1])
            return (a_sum / e_sum) if e_sum > 1e-9 else 0.0

        r1 = _win_ratio(1)
        r6 = _win_ratio(6)
        r24 = _win_ratio(24)
        r72 = _win_ratio(72)
        max_1h = max(max_1h, r1)
        max_24h = max(max_24h, r24)

        # Fast-burn critical alert (requires both 1h AND 6h confirmation to suppress 1-hour blips)
        if (
            i >= 5
            and r1 >= policy.fast_burn_1h_multiplier
            and r6 >= policy.fast_burn_6h_multiplier
            and (i - last_fast_alert_hour) >= 12
        ):
            last_fast_alert_hour = i
            alerts.append(
                BurnAlert(
                    hour_index=i,
                    day_of_month=day,
                    tenant_id=policy.tenant_id,
                    severity="critical_fast_burn",
                    burn_ratio_short=r1,
                    burn_ratio_long=r6,
                    cumulative_spend_usd=cum_actual,
                    projected_month_end_usd=projected,
                    recommended_action="page_oncall_and_inspect_gateway_loops",
                    reason=(
                        f"1h burn {r1:.2f}x (>= {policy.fast_burn_1h_multiplier:.1f}x) and "
                        f"6h burn {r6:.2f}x (>= {policy.fast_burn_6h_multiplier:.1f}x) vs calendar baseline."
                    ),
                )
            )

        # Slow-burn warning alert (24h AND 72h confirmation)
        if (
            i >= 71
            and r24 >= policy.slow_burn_24h_multiplier
            and r72 >= policy.slow_burn_72h_multiplier
            and (i - last_slow_alert_hour) >= 24
        ):
            last_slow_alert_hour = i
            alerts.append(
                BurnAlert(
                    hour_index=i,
                    day_of_month=day,
                    tenant_id=policy.tenant_id,
                    severity="warning_slow_burn",
                    burn_ratio_short=r24,
                    burn_ratio_long=r72,
                    cumulative_spend_usd=cum_actual,
                    projected_month_end_usd=projected,
                    recommended_action="notify_bu_owner_and_audit_cache_or_reasoning",
                    reason=(
                        f"24h burn {r24:.2f}x (>= {policy.slow_burn_24h_multiplier:.1f}x) and "
                        f"72h burn {r72:.2f}x (>= {policy.slow_burn_72h_multiplier:.2f}x) vs calendar baseline."
                    ),
                )
            )

        # Cumulative soft / hard threshold crossings
        if not soft_fired and cum_actual >= policy.soft_limit_usd:
            soft_fired = True
            alerts.append(
                BurnAlert(
                    hour_index=i,
                    day_of_month=day,
                    tenant_id=policy.tenant_id,
                    severity="soft_budget_crossed",
                    burn_ratio_short=r24,
                    burn_ratio_long=pace,
                    cumulative_spend_usd=cum_actual,
                    projected_month_end_usd=projected,
                    recommended_action=policy.soft_action if policy.mode == "chargeback" else "showback_notice_only",
                    reason=f"Crossed {policy.soft_threshold_pct:.0f}% soft budget (${policy.soft_limit_usd:,.2f}).",
                )
            )

        if not hard_fired and cum_actual >= policy.hard_limit_usd:
            hard_fired = True
            alerts.append(
                BurnAlert(
                    hour_index=i,
                    day_of_month=day,
                    tenant_id=policy.tenant_id,
                    severity="hard_budget_crossed",
                    burn_ratio_short=r24,
                    burn_ratio_long=pace,
                    cumulative_spend_usd=cum_actual,
                    projected_month_end_usd=projected,
                    recommended_action=policy.hard_action if policy.mode == "chargeback" else "showback_escalation_only",
                    reason=f"Crossed {policy.hard_threshold_pct:.0f}% hard budget (${policy.hard_limit_usd:,.2f}).",
                )
            )

    util_pct = 100.0 * cum_actual / policy.monthly_budget_usd
    if policy.mode == "showback":
        state = "showback_only"
    elif cum_actual >= policy.absolute_cutoff_usd:
        state = "hard_rejected"
    elif cum_actual >= policy.hard_limit_usd:
        state = "grace_burst"
    elif cum_actual >= policy.soft_limit_usd:
        state = "soft_throttled"
    else:
        state = "normal"

    first_hr = alerts[0].hour_index if alerts else None

    return BurnEvaluationResult(
        tenant_id=policy.tenant_id,
        monthly_budget_usd=policy.monthly_budget_usd,
        cumulative_spend_usd=cum_actual,
        budget_utilisation_pct=util_pct,
        final_enforcement_state=state,
        alerts=tuple(alerts),
        max_1h_burn_ratio=max_1h,
        max_24h_burn_ratio=max_24h,
        first_alert_hour=first_hr,
    )


def build_cfo_chargeback_report(
    billing_month: str,
    organisation: str,
    allocation: AllocationAnalysis,
    reconciliation: ReconciliationSummary,
    burn_results: Mapping[str, BurnEvaluationResult],
    *,
    adopted_method: str = "reserved_plus_burst",
    inr_per_usd: float = INR_PER_USD,
) -> dict:
    """Build a CFO-ready executive chargeback ledger (dict + formatted summary).

    Produces deterministic structured records suitable for ERP journal posting
    and executive FinOps review (e.g. Farah Siddiqui at Saffron Ledger).
    """
    if adopted_method not in ("pure_token", "kv_weighted", "reserved_plus_burst"):
        raise ValueError(f"Unsupported adopted_method: {adopted_method!r}")

    line_items = []
    for comp in allocation.comparisons:
        if adopted_method == "pure_token":
            billed_usd = comp.token_method_usd
        elif adopted_method == "kv_weighted":
            billed_usd = comp.kv_weighted_method_usd
        else:
            billed_usd = comp.reserved_burst_method_usd

        burn = burn_results.get(comp.tenant_id)
        budget_usd = burn.monthly_budget_usd if burn else billed_usd
        variance_usd = billed_usd - budget_usd
        variance_pct = (100.0 * variance_usd / budget_usd) if budget_usd > 0 else 0.0
        alert_count = len(burn.alerts) if burn else 0
        enforcement_state = burn.final_enforcement_state if burn else "not_monitored"

        line_items.append({
            "tenant_id": comp.tenant_id,
            "business_unit": comp.business_unit,
            "cost_centre": comp.cost_centre,
            "workload": comp.workload,
            "adopted_charge_usd": round(billed_usd, 2),
            "adopted_charge_inr": round(billed_usd * inr_per_usd, 0),
            "reserved_usd": round(comp.reserved_component_usd, 2),
            "burst_usd": round(comp.burst_component_usd, 2),
            "pure_token_shadow_usd": round(comp.token_method_usd, 2),
            "kv_weighted_shadow_usd": round(comp.kv_weighted_method_usd, 2),
            "cross_subsidy_avoided_usd": round(comp.token_vs_kv_delta_usd, 2),
            "budget_usd": round(budget_usd, 2),
            "budget_variance_usd": round(variance_usd, 2),
            "budget_variance_pct": round(variance_pct, 2),
            "effective_usd_per_mtok": round(comp.effective_usd_per_mtok_m3, 2),
            "unit_outcome_kpi": comp.business_unit_outcome_label,
            "cost_per_outcome_usd": round(comp.cost_per_business_outcome_usd_m3, 4),
            "cost_per_outcome_inr": round(comp.cost_per_business_outcome_inr_m3, 2),
            "alert_count": alert_count,
            "enforcement_state": enforcement_state,
            "passes_standalone_cost_test": comp.passes_standalone_test_m3,
        })

    total_billed_usd = sum(item["adopted_charge_usd"] for item in line_items)

    return {
        "billing_month": billing_month,
        "organisation": organisation,
        "synthetic_disclaimer": "Synthetic/fictional case-ledger figures for educational verification.",
        "cluster_name": allocation.cluster.name,
        "adopted_policy": adopted_method,
        "exchange_rate_inr_per_usd": inr_per_usd,
        "cluster_cost_pool": {
            "compute_hardware_usd": allocation.cluster.monthly_compute_hardware_usd,
            "colo_power_network_usd": allocation.cluster.monthly_colo_power_net_usd,
            "platform_observability_usd": allocation.cluster.monthly_platform_obs_usd,
            "ops_fte_usd": allocation.cluster.monthly_ops_fte_usd,
            "total_cluster_cost_usd": allocation.cluster.monthly_total_cost_usd,
            "total_cluster_cost_inr": round(allocation.cluster.monthly_total_cost_usd * inr_per_usd, 0),
            "reserved_pool_usd": allocation.cluster.reserved_pool_cost_usd,
            "burst_pool_usd": allocation.cluster.burst_pool_cost_usd,
            "total_billed_reconciled_usd": round(total_billed_usd, 2),
            "unallocated_rounding_delta_usd": round(allocation.cluster.monthly_total_cost_usd - total_billed_usd, 2),
        },
        "reconciliation_audit": {
            "sample_requests_audited": reconciliation.total_requests,
            "exact_match_rate_pct": round(100.0 * reconciliation.exact_match_rate, 2),
            "abs_token_variance_pct": round(reconciliation.abs_token_variance_pct, 2),
            "aborted_stream_leak_tokens": reconciliation.aborted_stream_leak_tokens,
            "untracked_reasoning_tokens": reconciliation.untracked_reasoning_tokens,
            "speculative_draft_tokens_excluded": reconciliation.speculative_draft_tokens_total,
            "orphan_gateway_records": reconciliation.orphan_gateway_count,
            "orphan_engine_records": reconciliation.orphan_engine_count,
        },
        "fairness_diagnostics": {
            "total_cross_subsidy_avoided_m1_vs_m2_usd": round(allocation.total_cross_subsidy_m1_vs_m2_usd, 2),
            "max_distortion_ratio_m1_vs_m2": round(allocation.max_distortion_ratio_m1_vs_m2, 2),
            "mean_cluster_utilisation_pct": round(allocation.mean_cluster_utilisation_pct, 2),
        },
        "business_unit_ledger": line_items,
    }
