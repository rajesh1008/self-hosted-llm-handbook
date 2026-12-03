"""Priority load shedding, quality-tier degradation, egress/spend caps, and running cases.

Implements the resilient hybrid-fleet routing controller for Unit 68:
- Four-tier priority load shedding (T0 interactive -> T3 staging/eval).
- Quality-tiered degradation ladder (Large -> Medium -> Small -> Deferred Queue).
- Hard-enforced sovereignty/egress policy guard (fail-closed for air-gapped or EU segments).
- Emergency spend circuit cap (hourly and per-incident USD/INR ceilings).
- Running-case scenario evaluators for Saffron Ledger, Aldermoor Health Data, and Nilgiri Labs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple

from shlh.failover.breaker import BreakerState, SlidingWindowCircuitBreaker


FX_INR_PER_USD = 90.0  # Saffron Ledger planning exchange rate (case-ledger.md)


class PriorityTier(int, Enum):
    """Traffic priority classes (0 = highest survival priority)."""

    T0_INTERACTIVE = 0
    T1_NEAR_REALTIME = 1
    T2_ASYNC_BATCH = 2
    T3_STAGING_EVAL = 3


class QualityTier(str, Enum):
    """Model capability / degradation tiers."""

    LARGE = "large"
    MEDIUM = "medium"
    SMALL = "small"
    DEFERRED_QUEUE = "deferred_queue"


@dataclass(frozen=True)
class EndpointSpec:
    """Describes a local or external inference endpoint in a failover chain."""

    endpoint_id: str
    provider: str
    model_name: str
    quality_tier: QualityTier
    is_external: bool
    region: str
    compulsion_jurisdictions: FrozenSet[str]
    zero_retention_verified: bool
    osi_licence_verified: bool
    capacity_rps: float
    cost_usd_per_mtok_in: float
    cost_usd_per_mtok_out: float
    baseline_accuracy: float
    p95_latency_ms: float

    def cost_per_request_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Marginal variable token cost in USD for one request."""
        return (
            (input_tokens * self.cost_usd_per_mtok_in)
            + (output_tokens * self.cost_usd_per_mtok_out)
        ) / 1_000_000.0


@dataclass(frozen=True)
class EgressPolicy:
    """Data-residency, sovereignty, and air-gap policy enforced before failover."""

    policy_name: str
    allow_external_failover: bool
    allowed_regions: FrozenSet[str]
    forbidden_compulsion_jurisdictions: FrozenSet[str] = frozenset()
    require_zero_retention: bool = True
    require_osi_licence: bool = False

    def evaluate(self, endpoint: EndpointSpec) -> Tuple[bool, str]:
        """Return (allowed, reason). Fail-closed on any policy breach."""
        if endpoint.is_external and not self.allow_external_failover:
            return (False, f"external_failover_forbidden_by:{self.policy_name}")
        if endpoint.region not in self.allowed_regions:
            return (False, f"region_not_allowed:{endpoint.region}")
        overlap = endpoint.compulsion_jurisdictions & self.forbidden_compulsion_jurisdictions
        if overlap:
            return (False, f"forbidden_jurisdiction:{','.join(sorted(overlap))}")
        if endpoint.is_external and self.require_zero_retention and not endpoint.zero_retention_verified:
            return (False, "zero_retention_unverified")
        if self.require_osi_licence and not endpoint.osi_licence_verified:
            return (False, "osi_licence_required")
        return (True, "compliant")


@dataclass(frozen=True)
class SpendCapConfig:
    """Emergency spend circuit-breaker configuration for paid external failover."""

    max_hourly_usd: float
    max_incident_usd: float
    soft_alert_fraction: float = 0.70

    def __post_init__(self) -> None:
        if self.max_hourly_usd < 0 or self.max_incident_usd < 0:
            raise ValueError("spend caps must be non-negative")
        if not (0.0 < self.soft_alert_fraction <= 1.0):
            raise ValueError("soft_alert_fraction must lie in (0, 1]")


class EmergencySpendGuard:
    """Tracks rolling hourly and cumulative incident spend on paid failover paths."""

    def __init__(self, config: SpendCapConfig) -> None:
        self.config = config
        self._events: List[Tuple[float, float]] = []  # (timestamp_s, usd)
        self.total_incident_usd: float = 0.0
        self.soft_alert_triggered: bool = False
        self.hard_cap_tripped: bool = False

    def hourly_spend_usd(self, now_s: float) -> float:
        cutoff = now_s - 3_600.0
        return sum(cost for ts, cost in self._events if ts >= cutoff)

    def can_spend(self, now_s: float, estimated_usd: float, tier: PriorityTier) -> Tuple[bool, str]:
        """Determine whether an external failover call is permitted under spend caps."""
        if estimated_usd < 0:
            raise ValueError("estimated_usd must be non-negative")
        if self.config.max_incident_usd == 0.0 or self.config.max_hourly_usd == 0.0:
            self.hard_cap_tripped = True
            return (False, "zero_spend_cap_configured")

        cur_hourly = self.hourly_spend_usd(now_s)
        if (cur_hourly + estimated_usd) > self.config.max_hourly_usd:
            self.hard_cap_tripped = True
            return (False, "hourly_spend_cap_exceeded")
        if (self.total_incident_usd + estimated_usd) > self.config.max_incident_usd:
            self.hard_cap_tripped = True
            return (False, "incident_spend_cap_exceeded")

        # Soft alert band: conserve remaining budget strictly for Tier-0 interactive traffic
        hourly_ratio = (cur_hourly + estimated_usd) / self.config.max_hourly_usd
        incident_ratio = (self.total_incident_usd + estimated_usd) / self.config.max_incident_usd
        if max(hourly_ratio, incident_ratio) >= self.config.soft_alert_fraction:
            self.soft_alert_triggered = True
            if tier != PriorityTier.T0_INTERACTIVE:
                return (False, "soft_cap_reserving_budget_for_T0")
        return (True, "within_budget")

    def commit_spend(self, now_s: float, actual_usd: float) -> None:
        if actual_usd < 0:
            raise ValueError("actual_usd must be non-negative")
        self._events.append((now_s, actual_usd))
        self.total_incident_usd += actual_usd


@dataclass(frozen=True)
class WorkloadDemand:
    """Offered demand slice for a single workload and priority tier."""

    workload: str
    tier: PriorityTier
    offered_rps: float
    input_tokens: int
    output_tokens: int
    error_cost_usd: float
    egress_policy: EgressPolicy


@dataclass(frozen=True)
class DegradationDecision:
    """Routing and shedding decision for a workload under a given fleet state."""

    workload: str
    tier: str
    offered_rps: float
    admitted_local_rps: float
    local_quality_tier: str
    failover_external_rps: float
    failover_endpoint: Optional[str]
    deferred_queue_rps: float
    shed_rps: float
    egress_violations: int
    marginal_failover_usd_per_hour: float
    notes: str


@dataclass(frozen=True)
class DegradationPlan:
    """Fleet-wide summary of priority shedding, degradation, and failover allocation."""

    scenario_name: str
    nominal_local_capacity_rps: float
    available_local_capacity_rps: float
    total_offered_rps: float
    utilization_before_shedding: float
    t0_survival_fraction: float
    total_admitted_local_rps: float
    total_external_failover_rps: float
    total_deferred_rps: float
    total_shed_rps: float
    egress_violations: int
    estimated_failover_usd_per_hour: float
    decisions: List[DegradationDecision]


class PriorityLoadShedder:
    """Determines per-tier admission, deferral, quality step-down, and shedding."""

    def __init__(
        self,
        *,
        shed_t3_util: float = 0.80,
        defer_t2_util: float = 0.85,
        stepdown_t1_util: float = 0.90,
        stepdown_t0_util: float = 0.98,
    ) -> None:
        self.shed_t3_util = shed_t3_util
        self.defer_t2_util = defer_t2_util
        self.stepdown_t1_util = stepdown_t1_util
        self.stepdown_t0_util = stepdown_t0_util

    def allocate(
        self,
        *,
        scenario_name: str,
        demands: List[WorkloadDemand],
        nominal_local_capacity_rps: float,
        available_local_capacity_rps: float,
        local_medium_speedup: float = 1.60,
        local_small_speedup: float = 2.50,
        external_candidates: Optional[List[EndpointSpec]] = None,
        external_breakers: Optional[Dict[str, SlidingWindowCircuitBreaker]] = None,
        spend_guard: Optional[EmergencySpendGuard] = None,
        now_s: float = 0.0,
    ) -> DegradationPlan:
        """Allocate local capacity strictly in priority order T0 -> T1 -> T2 -> T3.

        Key invariants:
        - T3 staging/eval is shed immediately when offered/available utilisation >= shed_t3_util.
        - T2 async batch is deferred to durable queue when utilisation >= defer_t2_util.
        - T1 near-realtime steps down to Medium/Small local tier (gaining `speedup`
          in req/s per unit of GPU capacity) before spilling or deferring.
        - T0 interactive gets first claim on local Large capacity; any excess spills
          to a compliant, circuit-closed, budget-approved external endpoint or steps
          down locally; if external failover is forbidden (air gap), T0 degrades to
          bounded priority queue rather than violating egress policy.
        """
        externals = external_candidates or []
        breakers = external_breakers or {}
        total_offered = sum(d.offered_rps for d in demands)
        util_raw = (
            total_offered / available_local_capacity_rps
            if available_local_capacity_rps > 0
            else float("inf")
        )

        # Sort strictly by priority tier (T0 first, then T1, T2, T3)
        ordered = sorted(demands, key=lambda d: int(d.tier))

        # Remaining local capacity measured in baseline Large-equivalent RPS units
        rem_local = max(0.0, available_local_capacity_rps)
        rem_ext: Dict[str, float] = {e.endpoint_id: e.capacity_rps for e in externals}

        decisions: List[DegradationDecision] = []
        total_egress_violations = 0
        total_failover_usd_hr = 0.0

        for d in ordered:
            # T3: shed immediately under pressure
            if d.tier == PriorityTier.T3_STAGING_EVAL and util_raw >= self.shed_t3_util:
                decisions.append(
                    DegradationDecision(
                        workload=d.workload,
                        tier=d.tier.name,
                        offered_rps=d.offered_rps,
                        admitted_local_rps=0.0,
                        local_quality_tier="shed",
                        failover_external_rps=0.0,
                        failover_endpoint=None,
                        deferred_queue_rps=0.0,
                        shed_rps=d.offered_rps,
                        egress_violations=0,
                        marginal_failover_usd_per_hour=0.0,
                        notes=f"shed_immediately_at_util_{util_raw:.2f}",
                    )
                )
                continue

            # T2: defer to durable queue under pressure
            if d.tier == PriorityTier.T2_ASYNC_BATCH and util_raw >= self.defer_t2_util:
                decisions.append(
                    DegradationDecision(
                        workload=d.workload,
                        tier=d.tier.name,
                        offered_rps=d.offered_rps,
                        admitted_local_rps=0.0,
                        local_quality_tier=QualityTier.DEFERRED_QUEUE.value,
                        failover_external_rps=0.0,
                        failover_endpoint=None,
                        deferred_queue_rps=d.offered_rps,
                        shed_rps=0.0,
                        egress_violations=0,
                        marginal_failover_usd_per_hour=0.0,
                        notes=f"deferred_to_durable_queue_at_util_{util_raw:.2f}",
                    )
                )
                continue

            # Choose quality tier for local serving
            if d.tier == PriorityTier.T1_NEAR_REALTIME and util_raw >= self.stepdown_t1_util:
                q_tier = QualityTier.MEDIUM
                cost_unit = 1.0 / local_medium_speedup
            elif d.tier == PriorityTier.T0_INTERACTIVE and util_raw >= self.stepdown_t0_util and not d.egress_policy.allow_external_failover:
                # Air-gapped / no-external-failover: step down T0 locally if helpful or serve Large until full
                q_tier = QualityTier.LARGE
                cost_unit = 1.0
            else:
                q_tier = QualityTier.LARGE
                cost_unit = 1.0

            max_local_rps = rem_local / cost_unit if cost_unit > 0 else 0.0
            admitted_local = min(d.offered_rps, max_local_rps)
            rem_local = max(0.0, rem_local - admitted_local * cost_unit)
            overflow = max(0.0, d.offered_rps - admitted_local)

            failover_rps = 0.0
            failover_ep_id: Optional[str] = None
            failover_usd_hr = 0.0
            deferred_rps = 0.0
            shed_rps = 0.0
            note_parts: List[str] = [f"local_{q_tier.value}:{admitted_local:.2f}rps"]

            if overflow > 1e-9:
                # Try compliant external failover candidates in order
                if d.egress_policy.allow_external_failover:
                    for ep in externals:
                        allowed, reason = d.egress_policy.evaluate(ep)
                        if not allowed:
                            note_parts.append(f"skip_{ep.endpoint_id}:{reason}")
                            continue
                        brk = breakers.get(ep.endpoint_id)
                        if brk is not None and brk.state == BreakerState.OPEN:
                            note_parts.append(f"skip_{ep.endpoint_id}:breaker_open")
                            continue
                        avail_ep = rem_ext.get(ep.endpoint_id, 0.0)
                        if avail_ep <= 1e-9:
                            continue
                        take = min(overflow, avail_ep)
                        usd_per_req = ep.cost_per_request_usd(d.input_tokens, d.output_tokens)
                        est_hr_usd = take * 3_600.0 * usd_per_req

                        if spend_guard is not None:
                            # Cap take to remaining hourly budget if needed
                            ok_budget, b_reason = spend_guard.can_spend(now_s, est_hr_usd, d.tier)
                            if not ok_budget:
                                note_parts.append(f"spend_cap_{ep.endpoint_id}:{b_reason}")
                                continue
                        failover_rps += take
                        failover_ep_id = ep.endpoint_id
                        failover_usd_hr += est_hr_usd
                        rem_ext[ep.endpoint_id] = max(0.0, avail_ep - take)
                        overflow = max(0.0, overflow - take)
                        note_parts.append(f"failover_{ep.endpoint_id}:{take:.2f}rps")
                        if overflow <= 1e-9:
                            break
                else:
                    note_parts.append("external_failover_disallowed_fail_closed")

            # Any remaining overflow after local + compliant failover
            if overflow > 1e-9:
                if d.tier in (PriorityTier.T1_NEAR_REALTIME, PriorityTier.T2_ASYNC_BATCH) or not d.egress_policy.allow_external_failover:
                    # Degrade-to-queue for async/near-realtime or strict air-gap interactive queue
                    deferred_rps = overflow
                    note_parts.append(f"degrade_to_queue:{deferred_rps:.2f}rps")
                else:
                    shed_rps = overflow
                    note_parts.append(f"shed_excess:{shed_rps:.2f}rps")

            total_failover_usd_hr += failover_usd_hr
            decisions.append(
                DegradationDecision(
                    workload=d.workload,
                    tier=d.tier.name,
                    offered_rps=round(d.offered_rps, 3),
                    admitted_local_rps=round(admitted_local, 3),
                    local_quality_tier=q_tier.value if admitted_local > 0 else QualityTier.DEFERRED_QUEUE.value,
                    failover_external_rps=round(failover_rps, 3),
                    failover_endpoint=failover_ep_id,
                    deferred_queue_rps=round(deferred_rps, 3),
                    shed_rps=round(shed_rps, 3),
                    egress_violations=0,
                    marginal_failover_usd_per_hour=round(failover_usd_hr, 4),
                    notes="; ".join(note_parts),
                )
            )

        t0_offered = sum(d.offered_rps for d in demands if d.tier == PriorityTier.T0_INTERACTIVE)
        t0_served = sum(
            dec.admitted_local_rps + dec.failover_external_rps
            for dec in decisions
            if dec.tier == PriorityTier.T0_INTERACTIVE.name
        )
        t0_survival = (t0_served / t0_offered) if t0_offered > 0 else 1.0

        return DegradationPlan(
            scenario_name=scenario_name,
            nominal_local_capacity_rps=round(nominal_local_capacity_rps, 3),
            available_local_capacity_rps=round(available_local_capacity_rps, 3),
            total_offered_rps=round(total_offered, 3),
            utilization_before_shedding=round(util_raw, 4) if math.isfinite(util_raw) else 999.0,
            t0_survival_fraction=round(t0_survival, 4),
            total_admitted_local_rps=round(sum(x.admitted_local_rps for x in decisions), 3),
            total_external_failover_rps=round(sum(x.failover_external_rps for x in decisions), 3),
            total_deferred_rps=round(sum(x.deferred_queue_rps for x in decisions), 3),
            total_shed_rps=round(sum(x.shed_rps for x in decisions), 3),
            egress_violations=total_egress_violations,
            estimated_failover_usd_per_hour=round(total_failover_usd_hr, 4),
            decisions=decisions,
        )


class FailoverController:
    """Single-request router enforcing circuit breakers, egress policy, and spend caps."""

    def __init__(
        self,
        endpoints: List[EndpointSpec],
        breakers: Dict[str, SlidingWindowCircuitBreaker],
        egress_policy: EgressPolicy,
        spend_guard: Optional[EmergencySpendGuard] = None,
    ) -> None:
        self.endpoints = endpoints
        self.breakers = breakers
        self.egress_policy = egress_policy
        self.spend_guard = spend_guard

    def select_endpoint(
        self,
        *,
        now_s: float,
        tier: PriorityTier,
        input_tokens: int,
        output_tokens: int,
        exclude_endpoints: FrozenSet[str] = frozenset(),
    ) -> Tuple[Optional[EndpointSpec], List[str]]:
        """Select the highest-ranked healthy, policy-compliant, budget-approved endpoint."""
        audit_trail: List[str] = []
        for ep in self.endpoints:
            if ep.endpoint_id in exclude_endpoints:
                audit_trail.append(f"{ep.endpoint_id}:excluded_by_caller")
                continue
            allowed, e_reason = self.egress_policy.evaluate(ep)
            if not allowed:
                audit_trail.append(f"{ep.endpoint_id}:blocked_egress({e_reason})")
                continue

            brk = self.breakers.get(ep.endpoint_id)
            if brk is not None and not brk.allow_request(now_s):
                audit_trail.append(f"{ep.endpoint_id}:blocked_breaker({brk.state.value})")
                continue

            if ep.is_external and self.spend_guard is not None:
                est_usd = ep.cost_per_request_usd(input_tokens, output_tokens)
                ok_spend, s_reason = self.spend_guard.can_spend(now_s, est_usd, tier)
                if not ok_spend:
                    audit_trail.append(f"{ep.endpoint_id}:blocked_spend({s_reason})")
                    continue
                self.spend_guard.commit_spend(now_s, est_usd)

            audit_trail.append(f"{ep.endpoint_id}:selected")
            return (ep, audit_trail)

        audit_trail.append("fallback:degrade_to_queue_or_reject")
        return (None, audit_trail)


def compute_degradation_economics(
    *,
    requests_during_incident: int,
    input_tokens: int,
    output_tokens: int,
    baseline_accuracy: float,
    error_cost_usd: float,
    options: List[EndpointSpec],
    manual_fallback_usd_per_request: Optional[float] = None,
) -> List[Dict[str, object]]:
    """Compare total incident economic cost (compute/API + quality-drop error cost).

    Total economic cost per request = variable_token_cost + (1 - accuracy) * error_cost_usd.
    Delta vs baseline = variable_token_cost + max(0, baseline_acc - ep_acc) * error_cost_usd.
    """
    rows: List[Dict[str, object]] = []
    for ep in options:
        token_usd_req = ep.cost_per_request_usd(input_tokens, output_tokens)
        acc_drop = max(0.0, baseline_accuracy - ep.baseline_accuracy)
        extra_err_usd_req = acc_drop * error_cost_usd
        total_err_usd_req = (1.0 - ep.baseline_accuracy) * error_cost_usd
        total_req_usd = token_usd_req + total_err_usd_req
        incident_token_usd = token_usd_req * requests_during_incident
        incident_extra_err_usd = extra_err_usd_req * requests_during_incident
        rows.append(
            {
                "endpoint_id": ep.endpoint_id,
                "model_name": ep.model_name,
                "quality_tier": ep.quality_tier.value,
                "is_external": ep.is_external,
                "token_usd_per_req": round(token_usd_req, 6),
                "accuracy_drop_pts": round(acc_drop * 100.0, 2),
                "extra_error_usd_per_req": round(extra_err_usd_req, 5),
                "total_incident_token_usd": round(incident_token_usd, 2),
                "total_incident_extra_error_usd": round(incident_extra_err_usd, 2),
                "total_incident_incremental_usd": round(incident_token_usd + incident_extra_err_usd, 2),
                "total_incident_incremental_inr": round((incident_token_usd + incident_extra_err_usd) * FX_INR_PER_USD, 2),
                "total_all_in_usd_per_req": round(total_req_usd, 5),
            }
        )
    if manual_fallback_usd_per_request is not None:
        total_man = manual_fallback_usd_per_request * requests_during_incident
        rows.append(
            {
                "endpoint_id": "manual_human_fallback",
                "model_name": "qualified_staff_manual",
                "quality_tier": "manual",
                "is_external": False,
                "token_usd_per_req": manual_fallback_usd_per_request,
                "accuracy_drop_pts": 0.0,
                "extra_error_usd_per_req": 0.0,
                "total_incident_token_usd": round(total_man, 2),
                "total_incident_extra_error_usd": 0.0,
                "total_incident_incremental_usd": round(total_man, 2),
                "total_incident_incremental_inr": round(total_man * FX_INR_PER_USD, 2),
                "total_all_in_usd_per_req": manual_fallback_usd_per_request,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Running-case scenario builders (all numbers explicitly synthetic / fictional)
# ---------------------------------------------------------------------------

def run_saffron_surge_failover_scenario() -> Dict[str, object]:
    """Saffron Ledger Services: Month-end 2.2x tax-triage surge + 1-of-4 node failure.

    Synthetic scenario aligned with case-ledger.md:
    - Private inference fleet: 4 GPU nodes, nominal 40.0 Large-equivalent RPS (10 RPS/node).
    - Node 4 suffers a GPU OOM / Xid crash during month-end day 28 -> available capacity drops
      25% to 30.0 RPS.
    - Offered peak demand during day-28 surge:
      * T0 EU contract review (interactive): 2.0 RPS (EU-only egress policy, NO US compulsion!)
      * T0 Tax-notice triage (interactive, 2.2x surge): 22.0 RPS (India/DPO-approved zero-retention)
      * T1 Invoice extraction (near-realtime): 16.0 RPS (India/DPO-approved; can step down to Medium)
      * T2 Meeting summaries & batch re-index: 5.0 RPS (deferrable to overnight queue)
      * T3 Staging evaluation replay (12% shadow/eval): 4.5 RPS (shed immediately)
      Total offered = 49.5 RPS vs 30.0 RPS available (1.65x raw overload!).
    """
    eu_policy = EgressPolicy(
        policy_name="saffron_eu_sovereign",
        allow_external_failover=True,
        allowed_regions=frozenset({"EU", "SAFFRON_EU_PRIVATE"}),
        forbidden_compulsion_jurisdictions=frozenset({"US"}),
        require_zero_retention=True,
        require_osi_licence=False,
    )
    india_dpo_policy = EgressPolicy(
        policy_name="saffron_india_zero_retention",
        allow_external_failover=True,
        allowed_regions=frozenset({"IN", "EU", "US_ZERO_RETENTION", "SAFFRON_IN_PRIVATE"}),
        forbidden_compulsion_jurisdictions=frozenset(),
        require_zero_retention=True,
        require_osi_licence=False,
    )

    demands = [
        WorkloadDemand(
            workload="eu_contract_review",
            tier=PriorityTier.T0_INTERACTIVE,
            offered_rps=0.20,  # peak burst ~720 EU contracts/hr (case baseline: 114.29/day)
            input_tokens=38_000,
            output_tokens=2_500,
            error_cost_usd=400.0,
            egress_policy=eu_policy,
        ),
        WorkloadDemand(
            workload="tax_notice_triage_surge_2.2x",
            tier=PriorityTier.T0_INTERACTIVE,
            offered_rps=23.8,
            input_tokens=1_100,
            output_tokens=286,  # reasoning capped to 256 + 30 output during degradation
            error_cost_usd=3.0,
            egress_policy=india_dpo_policy,
        ),
        WorkloadDemand(
            workload="invoice_extraction",
            tier=PriorityTier.T1_NEAR_REALTIME,
            offered_rps=16.0,
            input_tokens=1_800,
            output_tokens=220,
            error_cost_usd=0.37,
            egress_policy=india_dpo_policy,
        ),
        WorkloadDemand(
            workload="meeting_summaries_batch",
            tier=PriorityTier.T2_ASYNC_BATCH,
            offered_rps=5.0,
            input_tokens=14_000,
            output_tokens=700,
            error_cost_usd=0.50,
            egress_policy=india_dpo_policy,
        ),
        WorkloadDemand(
            workload="staging_eval_replay",
            tier=PriorityTier.T3_STAGING_EVAL,
            offered_rps=4.5,
            input_tokens=9_000,
            output_tokens=450,
            error_cost_usd=0.0,
            egress_policy=india_dpo_policy,
        ),
    ]

    # Pre-qualified external failover endpoints
    # 1. Serverless open-weight gpt-oss-120b (zero retention, US/IN DPO approved, USD 0.15/0.60 per Mtok)
    # 2. Pre-qualified EU-sovereign vendor standby (no US compulsion, USD 2.00/10.00 per Mtok)
    externals = [
        EndpointSpec(
            endpoint_id="serverless_gpt_oss_120b_zr",
            provider="managed_serverless_open_weight",
            model_name="gpt-oss-120b",
            quality_tier=QualityTier.LARGE,
            is_external=True,
            region="US_ZERO_RETENTION",
            compulsion_jurisdictions=frozenset({"US"}),
            zero_retention_verified=True,
            osi_licence_verified=True,
            capacity_rps=30.0,
            cost_usd_per_mtok_in=0.15,
            cost_usd_per_mtok_out=0.60,
            baseline_accuracy=0.962,
            p95_latency_ms=1_450.0,
        ),
        EndpointSpec(
            endpoint_id="eu_sovereign_standby_gemma4_31b",
            provider="eu_sovereign_cloud",
            model_name="Gemma-4-31B-FP8",
            quality_tier=QualityTier.MEDIUM,
            is_external=True,
            region="EU",
            compulsion_jurisdictions=frozenset({"EU"}),
            zero_retention_verified=True,
            osi_licence_verified=True,
            capacity_rps=10.0,
            cost_usd_per_mtok_in=0.80,
            cost_usd_per_mtok_out=2.40,
            baseline_accuracy=0.945,
            p95_latency_ms=1_900.0,
        ),
    ]

    spend_guard = EmergencySpendGuard(
        SpendCapConfig(max_hourly_usd=150.0, max_incident_usd=500.0, soft_alert_fraction=0.70)
    )
    shedder = PriorityLoadShedder()
    plan = shedder.allocate(
        scenario_name="saffron_month_end_2.2x_surge_plus_node_failure",
        demands=demands,
        nominal_local_capacity_rps=40.0,
        available_local_capacity_rps=30.0,
        local_medium_speedup=1.60,
        external_candidates=externals,
        spend_guard=spend_guard,
    )

    # Also test EU egress block explicitly if local fleet were completely down (0 RPS)
    eu_zero_local_plan = shedder.allocate(
        scenario_name="saffron_eu_complete_local_outage_egress_test",
        demands=[demands[0]],  # EU contract review only
        nominal_local_capacity_rps=40.0,
        available_local_capacity_rps=0.0,
        external_candidates=externals,
        spend_guard=EmergencySpendGuard(SpendCapConfig(max_hourly_usd=150.0, max_incident_usd=500.0)),
    )

    # Degradation economics for an 8-hour surge incident on tax_notice_triage (10,000 overflow notices)
    triage_options = [
        EndpointSpec(
            endpoint_id="local_small_gpt_oss_20b",
            provider="saffron_private",
            model_name="gpt-oss-20b",
            quality_tier=QualityTier.SMALL,
            is_external=False,
            region="SAFFRON_IN_PRIVATE",
            compulsion_jurisdictions=frozenset({"IN"}),
            zero_retention_verified=True,
            osi_licence_verified=True,
            capacity_rps=60.0,
            cost_usd_per_mtok_in=0.04,
            cost_usd_per_mtok_out=0.12,
            baseline_accuracy=0.925,  # 4.0 pts below Large baseline 0.965
            p95_latency_ms=650.0,
        ),
        externals[0],  # serverless gpt-oss-120b (0.962 accuracy, 0.3 pts drop)
        EndpointSpec(
            endpoint_id="commercial_mid_api",
            provider="commercial_api_mid",
            model_name="commercial-mid-tier",
            quality_tier=QualityTier.LARGE,
            is_external=True,
            region="US_ZERO_RETENTION",
            compulsion_jurisdictions=frozenset({"US"}),
            zero_retention_verified=True,
            osi_licence_verified=False,
            capacity_rps=100.0,
            cost_usd_per_mtok_in=2.00,
            cost_usd_per_mtok_out=10.00,
            baseline_accuracy=0.965,
            p95_latency_ms=1_200.0,
        ),
    ]
    triage_econ = compute_degradation_economics(
        requests_during_incident=10_000,
        input_tokens=1_100,
        output_tokens=286,
        baseline_accuracy=0.965,
        error_cost_usd=3.0,
        options=triage_options,
    )

    return {
        "plan": plan,
        "eu_total_outage_plan": eu_zero_local_plan,
        "triage_degradation_economics_10k_overflow": triage_econ,
        "incident_8h_failover_usd": round(plan.estimated_failover_usd_per_hour * 8.0, 2),
        "incident_8h_failover_inr": round(plan.estimated_failover_usd_per_hour * 8.0 * FX_INR_PER_USD, 2),
    }


def run_aldermoor_airgap_scenario() -> Dict[str, object]:
    """Aldermoor Health Data GmbH: Leipzig air-gapped 8x H100 node (2x4-GPU replicas).

    One 4-GPU replica suffers an NVLink/Xid hang -> capacity drops 50% (from 12.0 to 6.0
    32k-token records/min, i.e., 0.20 RPS -> 0.10 RPS, or 720 -> 360 records/hour).
    Strict air-gap policy: allow_external_failover=False, OSI-only.
    Degrades to bounded priority queue (zero external failover).
    """
    airgap_policy = EgressPolicy(
        policy_name="aldermoor_leipzig_airgap_strict",
        allow_external_failover=False,
        allowed_regions=frozenset({"AIRGAP_LEIPZIG"}),
        forbidden_compulsion_jurisdictions=frozenset({"US", "CN", "IN"}),
        require_zero_retention=True,
        require_osi_licence=True,
    )

    # Units in records/second (equivalent to RPS for 32,768-token clinical records)
    # Healthy 2x4-GPU node: 0.20 rec/s (720 rec/hr); 1 replica down: 0.10 rec/s (360 rec/hr)
    demands = [
        WorkloadDemand(
            workload="urgent_admission_summaries",
            tier=PriorityTier.T0_INTERACTIVE,
            offered_rps=0.075,  # 270 records/hr
            input_tokens=32_768,
            output_tokens=800,
            error_cost_usd=120.0,
            egress_policy=airgap_policy,
        ),
        WorkloadDemand(
            workload="routine_discharge_summaries",
            tier=PriorityTier.T1_NEAR_REALTIME,
            offered_rps=0.065,  # 234 records/hr
            input_tokens=32_768,
            output_tokens=800,
            error_cost_usd=40.0,
            egress_policy=airgap_policy,
        ),
        WorkloadDemand(
            workload="historical_archive_backfill",
            tier=PriorityTier.T2_ASYNC_BATCH,
            offered_rps=0.030,  # 108 records/hr
            input_tokens=32_768,
            output_tokens=800,
            error_cost_usd=10.0,
            egress_policy=airgap_policy,
        ),
        WorkloadDemand(
            workload="nightly_batch_invariant_replay",
            tier=PriorityTier.T3_STAGING_EVAL,
            offered_rps=0.010,  # 36 records/hr
            input_tokens=32_768,
            output_tokens=800,
            error_cost_usd=0.0,
            egress_policy=airgap_policy,
        ),
    ]

    # Even if an external sovereign cloud endpoint is present in config, air-gap policy blocks it
    external_trap = [
        EndpointSpec(
            endpoint_id="external_sovereign_eu_cloud",
            provider="eu_sovereign_cloud",
            model_name="gpt-oss-120b",
            quality_tier=QualityTier.LARGE,
            is_external=True,
            region="EU",
            compulsion_jurisdictions=frozenset({"EU"}),
            zero_retention_verified=True,
            osi_licence_verified=True,
            capacity_rps=1.0,
            cost_usd_per_mtok_in=0.50,
            cost_usd_per_mtok_out=1.50,
            baseline_accuracy=0.97,
            p95_latency_ms=2_500.0,
        )
    ]

    shedder = PriorityLoadShedder()
    # local_medium_speedup=1.0 because Aldermoor's change board forbids unapproved smaller models
    plan = shedder.allocate(
        scenario_name="aldermoor_airgap_1_of_2_replicas_down",
        demands=demands,
        nominal_local_capacity_rps=0.20,
        available_local_capacity_rps=0.10,
        local_medium_speedup=1.0,
        external_candidates=external_trap,
    )

    # Queue accumulation & drain math for an 8-hour single-replica outage:
    # Deferred rate (routine discharges + archive backfill) accumulates during 8h outage.
    # Once 2nd replica returns (capacity 0.20 rec/s), spare capacity above steady T0+T1+T2 (0.17 rec/s)
    # is 0.03 rec/s (108 rec/hr), or 0.06 rec/s (216 rec/hr) if T2 archive stays paused during drain.
    outage_hours = 8.0
    t1_deferred_rec_hr = next(d.deferred_queue_rps for d in plan.decisions if d.workload == "routine_discharge_summaries") * 3_600.0
    t2_deferred_rec_hr = next(d.deferred_queue_rps for d in plan.decisions if d.workload == "historical_archive_backfill") * 3_600.0
    backlog_t1_records = t1_deferred_rec_hr * outage_hours
    backlog_total_records = (t1_deferred_rec_hr + t2_deferred_rec_hr) * outage_hours
    spare_rec_hr_t2_paused = (0.20 - (0.075 + 0.065)) * 3_600.0  # 216 rec/hr
    spare_rec_hr_all_running = (0.20 - (0.075 + 0.065 + 0.030)) * 3_600.0  # 108 rec/hr
    t1_drain_hours = backlog_t1_records / spare_rec_hr_t2_paused
    full_drain_hours = backlog_total_records / spare_rec_hr_all_running

    return {
        "plan": plan,
        "outage_hours": outage_hours,
        "t1_backlog_records": round(backlog_t1_records, 1),
        "total_backlog_records": round(backlog_total_records, 1),
        "t1_drain_hours_with_t2_paused": round(t1_drain_hours, 2),
        "full_drain_hours_normal_load": round(full_drain_hours, 2),
        "external_requests_sent": 0,
    }


def run_nilgiri_reboot_scenario() -> Dict[str, object]:
    """Nilgiri Labs: 6-person startup desk-side 128 GB box reboot -> serverless failover.

    Coimbatore team's desk-side 128 GB unified-memory box reboots for 6 minutes (360 s)
    during an afternoon coding sprint (0.35 RPS = 21 req/min across 6 engineers;
    mean 2,600 input tokens, 250 output tokens).
    - Local breaker fast-trips after 3 consecutive connect errors (~5 s).
    - FailoverController routes to pre-qualified serverless open-weight endpoint
      (USD 0.15/0.60 per Mtok, zero retention) under a strict USD 15.00/incident cap.
    - After 360 s reboot + 12 s model cold reload, Half-Open probes pass (3/3) and
      traffic returns to the desk-side box.
    """
    nilgiri_policy = EgressPolicy(
        policy_name="nilgiri_startup_zero_retention",
        allow_external_failover=True,
        allowed_regions=frozenset({"LOCAL_DESKSIDE", "IN", "US_ZERO_RETENTION"}),
        forbidden_compulsion_jurisdictions=frozenset(),
        require_zero_retention=True,
        require_osi_licence=True,
    )
    local_box = EndpointSpec(
        endpoint_id="nilgiri_deskside_128gb",
        provider="local_unified_memory",
        model_name="Gemma-4-26B-A4B",
        quality_tier=QualityTier.MEDIUM,
        is_external=False,
        region="LOCAL_DESKSIDE",
        compulsion_jurisdictions=frozenset({"IN"}),
        zero_retention_verified=True,
        osi_licence_verified=True,
        capacity_rps=1.5,
        cost_usd_per_mtok_in=0.0,
        cost_usd_per_mtok_out=0.0,
        baseline_accuracy=0.94,
        p95_latency_ms=1_600.0,
    )
    serverless_ep = EndpointSpec(
        endpoint_id="nilgiri_serverless_open_weight",
        provider="managed_serverless_open_weight",
        model_name="gpt-oss-120b",
        quality_tier=QualityTier.LARGE,
        is_external=True,
        region="US_ZERO_RETENTION",
        compulsion_jurisdictions=frozenset({"US"}),
        zero_retention_verified=True,
        osi_licence_verified=True,
        capacity_rps=10.0,
        cost_usd_per_mtok_in=0.15,
        cost_usd_per_mtok_out=0.60,
        baseline_accuracy=0.96,
        p95_latency_ms=1_400.0,
    )

    from shlh.failover.breaker import BreakerConfig, OutcomeEvent

    local_breaker = SlidingWindowCircuitBreaker(
        "nilgiri_deskside_128gb",
        BreakerConfig(
            window_s=60.0,
            min_samples=10,
            consecutive_hang_threshold=3,
            cooldown_base_s=30.0,
            cooldown_max_s=120.0,
            half_open_max_probes=3,
            half_open_success_required=3,
        ),
    )
    serverless_breaker = SlidingWindowCircuitBreaker("nilgiri_serverless_open_weight")
    spend_guard = EmergencySpendGuard(
        SpendCapConfig(max_hourly_usd=10.0, max_incident_usd=15.0, soft_alert_fraction=0.70)
    )
    controller = FailoverController(
        endpoints=[local_box, serverless_ep],
        breakers={
            local_box.endpoint_id: local_breaker,
            serverless_ep.endpoint_id: serverless_breaker,
        },
        egress_policy=nilgiri_policy,
        spend_guard=spend_guard,
    )

    # Simulate 600 seconds at 1 request every 3 seconds (~0.333 RPS = 200 requests total):
    # - [0, 60): healthy local box
    # - [60, 432): 360 s reboot + 12 s cold weight reload -> local connect errors
    # - [432, 600): local box healthy again
    local_ok = 0
    local_failed = 0
    serverless_ok = 0
    rejected = 0
    breaker_opened_at: Optional[float] = None
    breaker_closed_at: Optional[float] = None

    for i in range(200):
        t = float(i * 3)
        box_down = 60.0 <= t < 432.0
        ep, _ = controller.select_endpoint(
            now_s=t,
            tier=PriorityTier.T0_INTERACTIVE,
            input_tokens=2_600,
            output_tokens=250,
        )
        if ep is None:
            rejected += 1
            continue
        if ep.endpoint_id == local_box.endpoint_id:
            if box_down:
                local_failed += 1
                local_breaker.record(
                    OutcomeEvent(timestamp_s=t, http_status=0, latency_ms=500.0, network_error=True)
                )
                if local_breaker.state == BreakerState.OPEN and breaker_opened_at is None:
                    breaker_opened_at = t
                # Retry once immediately on serverless endpoint, excluding the failed local box
                fb_ep, _ = controller.select_endpoint(
                    now_s=t + 0.5,
                    tier=PriorityTier.T0_INTERACTIVE,
                    input_tokens=2_600,
                    output_tokens=250,
                    exclude_endpoints=frozenset({local_box.endpoint_id}),
                )
                if fb_ep is not None and fb_ep.endpoint_id == serverless_ep.endpoint_id:
                    serverless_ok += 1
                    serverless_breaker.record(
                        OutcomeEvent(timestamp_s=t + 1.5, http_status=200, latency_ms=1_200.0, schema_valid=True)
                    )
            else:
                was_half_open = local_breaker.state == BreakerState.HALF_OPEN
                local_ok += 1
                local_breaker.record(
                    OutcomeEvent(timestamp_s=t, http_status=200, latency_ms=1_450.0, schema_valid=True)
                )
                if was_half_open and local_breaker.state == BreakerState.CLOSED and breaker_closed_at is None:
                    breaker_closed_at = t
        else:
            serverless_ok += 1
            serverless_breaker.record(
                OutcomeEvent(timestamp_s=t, http_status=200, latency_ms=1_250.0, schema_valid=True)
            )

    return {
        "total_requests": 200,
        "local_served": local_ok,
        "local_failed_probes_and_initial": local_failed,
        "serverless_served": serverless_ok,
        "user_visible_errors": rejected,
        "breaker_opened_at_s": breaker_opened_at,
        "breaker_reclosed_at_s": breaker_closed_at,
        "detection_latency_s": (breaker_opened_at - 60.0) if breaker_opened_at is not None else None,
        "total_failover_spend_usd": round(spend_guard.total_incident_usd, 4),
        "total_failover_spend_inr": round(spend_guard.total_incident_usd * FX_INR_PER_USD, 2),
        "spend_cap_usd": 15.0,
        "spend_cap_utilisation_pct": round((spend_guard.total_incident_usd / 15.0) * 100.0, 3),
        "breaker_transitions": [
            {"t_s": ts, "from": old.value, "to": new.value, "reason": rsn}
            for ts, old, new, rsn in local_breaker.transitions
        ],
    }
