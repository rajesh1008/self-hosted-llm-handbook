"""Framework 10: The Routing and Egress Policy validator & runtime evaluator (Unit 66).

Validates YAML/JSON cascade routing policies against sovereignty, data-residency,
egress, SLO, licence, and circuit-breaker invariants before deployment, and
simulates deterministic request-level routing decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import yaml

VALID_DATA_CLASSIFICATIONS = frozenset(
    {"public", "internal", "client_restricted", "eu_restricted", "air_gapped_phi"}
)
VALID_DEPLOYMENT_MODES = frozenset(
    {
        "local_deskside",
        "self_hosted_dedicated",
        "air_gapped_dedicated",
        "serverless_open_weight",
        "commercial_api",
        "human_review_queue",
    }
)
VALID_DEGRADE_ACTIONS = frozenset({"human_queue", "fail_closed", "shed_load", "fallback_tier"})
VALID_TRIGGERS = frozenset(
    {
        "deterministic_verifier_fail",
        "calibrated_margin_below_tau",
        "posthoc_reward_below_tau",
        "self_consistency_disagree",
        "explicit_abstention_token",
        "tier_timeout",
        "none",
    }
)


@dataclass(frozen=True)
class PolicyValidationResult:
    """Structured result of Framework 10 routing & egress policy validation."""

    policy_id: str
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    checks_passed: tuple[str, ...]


@dataclass(frozen=True)
class RouteDecision:
    """Outcome of evaluating a single request against a Framework 10 policy."""

    request_id: str
    selected_tier_id: str
    escalated_tiers: tuple[str, ...]
    egress_occurred: bool
    blocked_reason: str | None
    circuit_breaker_tripped: bool
    audit_record: dict[str, Any] = field(default_factory=dict)


def load_policy(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load a Framework 10 policy from a dict, YAML/JSON string, or file path."""
    if isinstance(source, dict):
        return source
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    else:
        stripped_in = source.lstrip()
        if "\n" not in source and not stripped_in.startswith("{") and len(source) < 512:
            maybe_path = Path(source)
            try:
                is_file = maybe_path.exists() and maybe_path.is_file()
            except OSError:
                is_file = False
            text = maybe_path.read_text(encoding="utf-8") if is_file else source
        else:
            text = source

    stripped = text.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
    else:
        data = yaml.safe_load(stripped)
    if not isinstance(data, dict):
        raise ValueError("Policy document must parse to a mapping/dict.")
    return data


def validate_policy(policy: dict[str, Any]) -> PolicyValidationResult:
    """Validate a Framework 10 Routing and Egress Policy against all structural invariants."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: list[str] = []

    policy_id = str(policy.get("policy_id", "<missing>"))

    # 1. Required top-level keys
    required_top = (
        "policy_id",
        "version",
        "owner",
        "workload",
        "data_classification",
        "allowed_jurisdictions",
        "allow_commercial_egress",
        "egress_gates",
        "tiers",
        "slo_budget",
        "circuit_breakers",
    )
    missing_top = [k for k in required_top if k not in policy]
    if missing_top:
        errors.append(f"Missing required top-level fields: {', '.join(missing_top)}")
    else:
        checks.append("schema_top_level_complete")

    data_cls = str(policy.get("data_classification", ""))
    if data_cls not in VALID_DATA_CLASSIFICATIONS:
        errors.append(
            f"Invalid data_classification {data_cls!r}; expected one of {sorted(VALID_DATA_CLASSIFICATIONS)}"
        )
    else:
        checks.append("data_classification_valid")

    allow_egress = bool(policy.get("allow_commercial_egress", False))
    allowed_jurisdictions = set(policy.get("allowed_jurisdictions", []))
    egress_gates = policy.get("egress_gates", {}) or {}

    # 2. Hard sovereignty / air-gap egress invariants
    if data_cls == "air_gapped_phi" and allow_egress:
        errors.append("Air-gapped PHI workload cannot set allow_commercial_egress=true.")
    elif data_cls == "air_gapped_phi":
        checks.append("air_gap_no_commercial_egress")

    if data_cls == "eu_restricted":
        non_eu = allowed_jurisdictions - {"EU", "EEA", "DE", "FR", "NL", "IE", "LOCAL"}
        if non_eu:
            errors.append(
                f"eu_restricted workload allows non-EU jurisdictions: {sorted(non_eu)}"
            )
        else:
            checks.append("eu_residency_enforced")

    # 3. Tier chain validation
    tiers = policy.get("tiers", [])
    if not isinstance(tiers, list) or len(tiers) < 1:
        errors.append("tiers must be a non-empty ordered list.")
        tiers = []
    else:
        checks.append("tiers_non_empty")

    seen_ids: set[str] = set()
    prev_cost = -1.0
    for idx, tier in enumerate(tiers):
        if not isinstance(tier, dict):
            errors.append(f"Tier at index {idx} must be a mapping.")
            continue

        tid = str(tier.get("tier_id", f"idx_{idx}"))
        if tid in seen_ids:
            errors.append(f"Duplicate tier_id {tid!r}.")
        seen_ids.add(tid)

        mode = str(tier.get("deployment_mode", ""))
        if mode not in VALID_DEPLOYMENT_MODES:
            errors.append(f"Tier {tid!r}: invalid deployment_mode {mode!r}.")

        juris = str(tier.get("jurisdiction", ""))
        if allowed_jurisdictions and juris not in allowed_jurisdictions:
            errors.append(
                f"Tier {tid!r}: jurisdiction {juris!r} not in allowed_jurisdictions {sorted(allowed_jurisdictions)}."
            )

        is_egress = bool(tier.get("is_commercial_egress", mode == "commercial_api"))
        if is_egress and not allow_egress:
            errors.append(
                f"Tier {tid!r}: commercial egress tier forbidden when allow_commercial_egress=false."
            )
        if is_egress and allow_egress:
            if not egress_gates.get("zero_retention_contract_ref"):
                errors.append(
                    f"Tier {tid!r}: commercial egress requires egress_gates.zero_retention_contract_ref."
                )
            if data_cls in {"client_restricted", "eu_restricted"} and not egress_gates.get("pii_redaction_required"):
                warnings.append(
                    f"Tier {tid!r}: commercial egress on {data_cls} without pii_redaction_required."
                )

        if data_cls == "air_gapped_phi":
            if mode not in {"air_gapped_dedicated", "human_review_queue"}:
                errors.append(
                    f"Tier {tid!r}: air_gapped_phi allows only air_gapped_dedicated or human_review_queue (got {mode!r})."
                )
            if mode != "human_review_queue" and not tier.get("osi_licence_verified", False):
                errors.append(
                    f"Tier {tid!r}: air_gapped_phi requires osi_licence_verified=true."
                )

        cost = float(tier.get("cost_per_request_usd", 0.0))
        if cost < 0:
            errors.append(f"Tier {tid!r}: cost_per_request_usd must be >= 0.")
        if idx > 0 and mode != "human_review_queue" and cost < prev_cost:
            warnings.append(
                f"Tier {tid!r}: cost ({cost}) is lower than preceding tier ({prev_cost}); verify tier ordering."
            )
        prev_cost = cost

        triggers = tier.get("escalation_triggers", [])
        is_last = idx == len(tiers) - 1
        if is_last:
            if triggers and triggers != ["none"]:
                errors.append(
                    f"Terminal tier {tid!r} must have empty escalation_triggers or ['none'] (got {triggers})."
                )
        else:
            if not triggers or triggers == ["none"]:
                errors.append(
                    f"Non-terminal tier {tid!r} must declare at least one escalation trigger."
                )
            for trig in triggers:
                if trig not in VALID_TRIGGERS:
                    errors.append(f"Tier {tid!r}: unknown escalation trigger {trig!r}.")

        tau = tier.get("confidence_threshold")
        if tau is not None and not (0.0 <= float(tau) <= 1.0):
            errors.append(f"Tier {tid!r}: confidence_threshold must be in [0, 1] (got {tau}).")

    if tiers and not any("Tier " in e for e in errors):
        checks.append("tier_chain_valid")

    # 4. SLO budget & circuit-breaker checks
    slo = policy.get("slo_budget", {}) or {}
    if slo.get("max_p95_ms", 0) <= 0 or slo.get("max_p99_ms", 0) <= 0:
        errors.append("slo_budget must set positive max_p95_ms and max_p99_ms.")
    elif slo.get("max_p99_ms", 0) < slo.get("max_p95_ms", 0):
        errors.append("slo_budget.max_p99_ms cannot be smaller than max_p95_ms.")
    else:
        checks.append("slo_latency_budget_consistent")

    if slo.get("max_egress_rate") is not None:
        mer = float(slo["max_egress_rate"])
        if not (0.0 <= mer <= 1.0):
            errors.append("slo_budget.max_egress_rate must be in [0, 1].")
        if not allow_egress and mer > 0.0:
            errors.append("slo_budget.max_egress_rate must be 0.0 when allow_commercial_egress=false.")

    cb = policy.get("circuit_breakers", {}) or {}
    max_esc_pct = cb.get("max_escalation_rate_pct")
    if max_esc_pct is None or not (1.0 <= float(max_esc_pct) <= 100.0):
        errors.append("circuit_breakers.max_escalation_rate_pct must be in [1, 100].")
    degrade = cb.get("degrade_action")
    if degrade not in VALID_DEGRADE_ACTIONS:
        errors.append(
            f"circuit_breakers.degrade_action must be one of {sorted(VALID_DEGRADE_ACTIONS)} (got {degrade!r})."
        )
    if not errors:
        checks.append("circuit_breakers_valid")

    # 5. Latency cliff warning: if non-terminal tier allows escalation > 5% and serial p95 sum > budget
    if len(tiers) >= 2 and slo.get("max_p95_ms", 0) > 0:
        t1_lat = float(tiers[0].get("max_latency_ms", 0))
        t2_lat = float(tiers[1].get("max_latency_ms", 0))
        if t1_lat + t2_lat > float(slo["max_p95_ms"]) and not policy.get("hedging_enabled", False):
            warnings.append(
                f"Serial sum of Tier 1 + Tier 2 max_latency_ms ({t1_lat + t2_lat:.0f} ms) exceeds "
                f"slo_budget.max_p95_ms ({slo['max_p95_ms']} ms); p95 will breach if e_1 > 5% unless hedged."
            )

    return PolicyValidationResult(
        policy_id=policy_id,
        valid=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
        checks_passed=tuple(checks),
    )


def evaluate_request_route(
    policy: dict[str, Any],
    *,
    request_id: str,
    tier_outcomes: dict[str, dict[str, Any]],
    current_window_escalation_pct: float = 0.0,
    client_egress_opt_in: bool = True,
    pii_redacted: bool = True,
) -> RouteDecision:
    """Simulate live Framework 10 request routing and egress gate enforcement.

    ``tier_outcomes`` maps each ``tier_id`` to a dict with optional keys:
        - ``verifier_failed`` (bool)
        - ``confidence`` (float in [0, 1])
        - ``abstained`` (bool)
        - ``timed_out`` (bool)
    """
    validation = validate_policy(policy)
    if not validation.valid:
        raise ValueError(f"Cannot route with invalid policy: {validation.errors}")

    tiers = policy["tiers"]
    cb = policy["circuit_breakers"]
    egress_gates = policy.get("egress_gates", {}) or {}
    degrade_action = cb["degrade_action"]

    # Circuit breaker check
    if current_window_escalation_pct > float(cb["max_escalation_rate_pct"]):
        return RouteDecision(
            request_id=request_id,
            selected_tier_id=f"circuit_breaker:{degrade_action}",
            escalated_tiers=(),
            egress_occurred=False,
            blocked_reason=f"escalation_rate {current_window_escalation_pct:.1f}% > cap {cb['max_escalation_rate_pct']}%",
            circuit_breaker_tripped=True,
            audit_record={
                "policy_id": policy["policy_id"],
                "policy_version": policy["version"],
                "action": degrade_action,
            },
        )

    visited: list[str] = []
    for idx, tier in enumerate(tiers):
        tid = tier["tier_id"]
        is_egress = bool(tier.get("is_commercial_egress", tier["deployment_mode"] == "commercial_api"))

        # Runtime egress gates before invoking a commercial egress tier
        if is_egress:
            if not policy["allow_commercial_egress"] or not client_egress_opt_in:
                return RouteDecision(
                    request_id=request_id,
                    selected_tier_id=f"blocked:{degrade_action}",
                    escalated_tiers=tuple(visited),
                    egress_occurred=False,
                    blocked_reason="commercial_egress_denied_by_policy_or_client",
                    circuit_breaker_tripped=False,
                    audit_record={"policy_id": policy["policy_id"], "denied_tier": tid},
                )
            if egress_gates.get("pii_redaction_required") and not pii_redacted:
                return RouteDecision(
                    request_id=request_id,
                    selected_tier_id=f"blocked:{degrade_action}",
                    escalated_tiers=tuple(visited),
                    egress_occurred=False,
                    blocked_reason="pii_redaction_gate_failed",
                    circuit_breaker_tripped=False,
                    audit_record={"policy_id": policy["policy_id"], "denied_tier": tid},
                )

        visited.append(tid)
        outcome = tier_outcomes.get(tid, {})
        is_last = idx == len(tiers) - 1
        if is_last:
            return RouteDecision(
                request_id=request_id,
                selected_tier_id=tid,
                escalated_tiers=tuple(visited[:-1]),
                egress_occurred=is_egress,
                blocked_reason=None,
                circuit_breaker_tripped=False,
                audit_record={
                    "policy_id": policy["policy_id"],
                    "policy_version": policy["version"],
                    "tier_chain": visited,
                    "egress": is_egress,
                },
            )

        triggers = set(tier.get("escalation_triggers", []))
        tau = tier.get("confidence_threshold")
        should_escalate = False
        if "deterministic_verifier_fail" in triggers and outcome.get("verifier_failed", False):
            should_escalate = True
        if "tier_timeout" in triggers and outcome.get("timed_out", False):
            should_escalate = True
        if "explicit_abstention_token" in triggers and outcome.get("abstained", False):
            should_escalate = True
        if (
            ("calibrated_margin_below_tau" in triggers or "posthoc_reward_below_tau" in triggers)
            and tau is not None
            and float(outcome.get("confidence", 1.0)) < float(tau)
        ):
            should_escalate = True

        if not should_escalate:
            return RouteDecision(
                request_id=request_id,
                selected_tier_id=tid,
                escalated_tiers=tuple(visited[:-1]),
                egress_occurred=is_egress,
                blocked_reason=None,
                circuit_breaker_tripped=False,
                audit_record={
                    "policy_id": policy["policy_id"],
                    "policy_version": policy["version"],
                    "tier_chain": visited,
                    "egress": is_egress,
                },
            )

    raise RuntimeError("Unreachable: tier loop exited without terminal selection.")


def reference_policies() -> dict[str, dict[str, Any]]:
    """Return canonical Framework 10 policies for Saffron, Nilgiri, and Aldermoor."""
    return {
        "saffron_tax_notice_triage": {
            "policy_id": "fw10-saffron-tax-triage-v1",
            "version": "1.0.0",
            "owner": "Meera Iyer (Platform) / Leena Kapoor (DPO)",
            "workload": "tax_notice_triage",
            "data_classification": "client_restricted",
            "allowed_jurisdictions": ["IN", "EU", "US_ZERO_RETENTION"],
            "allow_commercial_egress": False,
            "hedging_enabled": False,
            "egress_gates": {
                "zero_retention_contract_ref": "DPO-2026-ZR-014",
                "pii_redaction_required": True,
                "audit_log_required": True,
            },
            "tiers": [
                {
                    "tier_id": "t1_small_triage",
                    "model": "gpt-oss-20b",
                    "deployment_mode": "self_hosted_dedicated",
                    "jurisdiction": "IN",
                    "is_commercial_egress": False,
                    "max_latency_ms": 340,
                    "cost_per_request_usd": 0.00028,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "posthoc_reward_below_tau",
                        "explicit_abstention_token",
                        "tier_timeout",
                    ],
                    "confidence_threshold": 0.91,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t2_medium_triage",
                    "model": "gpt-oss-120b",
                    "deployment_mode": "serverless_open_weight",
                    "jurisdiction": "US_ZERO_RETENTION",
                    "is_commercial_egress": False,
                    "max_latency_ms": 1450,
                    "cost_per_request_usd": 0.00145,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "posthoc_reward_below_tau",
                        "tier_timeout",
                    ],
                    "confidence_threshold": 0.96,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t3_human_tax_specialist",
                    "model": "human-tax-queue",
                    "deployment_mode": "human_review_queue",
                    "jurisdiction": "IN",
                    "is_commercial_egress": False,
                    "max_latency_ms": 14400000,
                    "cost_per_request_usd": 0.045,
                    "escalation_triggers": ["none"],
                    "confidence_threshold": None,
                    "fallback_action": "terminal",
                },
            ],
            "slo_budget": {
                "max_p95_ms": 2200,
                "max_p99_ms": 3200,
                "max_monthly_cost_usd": 1200.0,
                "min_blended_accuracy": 0.985,
                "max_egress_rate": 0.0,
            },
            "circuit_breakers": {
                "max_escalation_rate_pct": 35.0,
                "tier_timeout_ms": 2500,
                "degrade_action": "human_queue",
            },
        },
        "saffron_invoice_extraction": {
            "policy_id": "fw10-saffron-invoice-v1",
            "version": "1.0.0",
            "owner": "Meera Iyer (Platform) / Leena Kapoor (DPO)",
            "workload": "invoice_extraction",
            "data_classification": "client_restricted",
            "allowed_jurisdictions": ["IN", "EU", "US_ZERO_RETENTION"],
            "allow_commercial_egress": True,
            "hedging_enabled": False,
            "egress_gates": {
                "zero_retention_contract_ref": "DPO-2026-ZR-019",
                "pii_redaction_required": True,
                "client_opt_in_required": True,
            },
            "tiers": [
                {
                    "tier_id": "t1_small_vision",
                    "model": "gemma-4-26b-a4b",
                    "deployment_mode": "self_hosted_dedicated",
                    "jurisdiction": "IN",
                    "is_commercial_egress": False,
                    "max_latency_ms": 480,
                    "cost_per_request_usd": 0.00035,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "calibrated_margin_below_tau",
                        "tier_timeout",
                    ],
                    "confidence_threshold": 0.90,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t2_medium_vision",
                    "model": "gemma-4-31b",
                    "deployment_mode": "self_hosted_dedicated",
                    "jurisdiction": "IN",
                    "is_commercial_egress": False,
                    "max_latency_ms": 1350,
                    "cost_per_request_usd": 0.00180,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "calibrated_margin_below_tau",
                        "tier_timeout",
                    ],
                    "confidence_threshold": 0.96,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t3_frontier_vision_gated",
                    "model": "commercial-frontier-vision",
                    "deployment_mode": "commercial_api",
                    "jurisdiction": "US_ZERO_RETENTION",
                    "is_commercial_egress": True,
                    "max_latency_ms": 3800,
                    "cost_per_request_usd": 0.0250,
                    "escalation_triggers": ["none"],
                    "confidence_threshold": None,
                    "fallback_action": "terminal",
                },
            ],
            "slo_budget": {
                "max_p95_ms": 2500,
                "max_p99_ms": 4500,
                "max_monthly_cost_usd": 2000.0,
                "min_blended_accuracy": 0.988,
                "max_egress_rate": 0.05,
            },
            "circuit_breakers": {
                "max_escalation_rate_pct": 30.0,
                "tier_timeout_ms": 4000,
                "degrade_action": "human_queue",
            },
        },
        "nilgiri_deskside_cascade": {
            "policy_id": "fw10-nilgiri-coding-v1",
            "version": "1.0.0",
            "owner": "Nilgiri Labs Engineering",
            "workload": "coding_agent_subtasks",
            "data_classification": "internal",
            "allowed_jurisdictions": ["LOCAL", "IN", "US_ZERO_RETENTION"],
            "allow_commercial_egress": True,
            "hedging_enabled": False,
            "egress_gates": {
                "zero_retention_contract_ref": "NILGIRI-API-TOS-2026",
                "pii_redaction_required": False,
                "monthly_spend_cap_usd": 350.0,
            },
            "tiers": [
                {
                    "tier_id": "t1_deskside_128gb",
                    "model": "qwen3.6-35b-a3b-q4",
                    "deployment_mode": "local_deskside",
                    "jurisdiction": "LOCAL",
                    "is_commercial_egress": False,
                    "max_latency_ms": 650,
                    "cost_per_request_usd": 0.00025,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "calibrated_margin_below_tau",
                        "tier_timeout",
                    ],
                    "confidence_threshold": 0.88,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t2_serverless_open",
                    "model": "gpt-oss-120b",
                    "deployment_mode": "serverless_open_weight",
                    "jurisdiction": "US_ZERO_RETENTION",
                    "is_commercial_egress": False,
                    "max_latency_ms": 1900,
                    "cost_per_request_usd": 0.00420,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "explicit_abstention_token",
                    ],
                    "confidence_threshold": 0.94,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t3_commercial_frontier",
                    "model": "commercial-frontier-coder",
                    "deployment_mode": "commercial_api",
                    "jurisdiction": "US_ZERO_RETENTION",
                    "is_commercial_egress": True,
                    "max_latency_ms": 5500,
                    "cost_per_request_usd": 0.0550,
                    "escalation_triggers": ["none"],
                    "confidence_threshold": None,
                    "fallback_action": "terminal",
                },
            ],
            "slo_budget": {
                "max_p95_ms": 3000,
                "max_p99_ms": 6500,
                "max_monthly_cost_usd": 350.0,
                "min_blended_accuracy": 0.96,
                "max_egress_rate": 0.05,
            },
            "circuit_breakers": {
                "max_escalation_rate_pct": 35.0,
                "tier_timeout_ms": 6000,
                "degrade_action": "fail_closed",
            },
        },
        "aldermoor_airgap_cascade": {
            "policy_id": "fw10-aldermoor-clinical-v1",
            "version": "1.0.0",
            "owner": "Aldermoor Change Board (Leipzig)",
            "workload": "records_summarisation",
            "data_classification": "air_gapped_phi",
            "allowed_jurisdictions": ["DE"],
            "allow_commercial_egress": False,
            "hedging_enabled": False,
            "egress_gates": {
                "air_gap_enforced": True,
                "firewall_egress_drop": True,
            },
            "tiers": [
                {
                    "tier_id": "t1_airgap_fast_osi",
                    "model": "gpt-oss-20b-osi",
                    "deployment_mode": "air_gapped_dedicated",
                    "jurisdiction": "DE",
                    "is_commercial_egress": False,
                    "osi_licence_verified": True,
                    "max_latency_ms": 420,
                    "cost_per_request_usd": 0.00060,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "posthoc_reward_below_tau",
                    ],
                    "confidence_threshold": 0.93,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t2_airgap_large_osi",
                    "model": "gpt-oss-120b-osi",
                    "deployment_mode": "air_gapped_dedicated",
                    "jurisdiction": "DE",
                    "is_commercial_egress": False,
                    "osi_licence_verified": True,
                    "max_latency_ms": 1800,
                    "cost_per_request_usd": 0.00310,
                    "escalation_triggers": [
                        "deterministic_verifier_fail",
                        "posthoc_reward_below_tau",
                    ],
                    "confidence_threshold": 0.98,
                    "fallback_action": "escalate_next",
                },
                {
                    "tier_id": "t3_clinical_coder_review",
                    "model": "human-clinical-queue",
                    "deployment_mode": "human_review_queue",
                    "jurisdiction": "DE",
                    "is_commercial_egress": False,
                    "max_latency_ms": 86400000,
                    "cost_per_request_usd": 2.50,
                    "escalation_triggers": ["none"],
                    "confidence_threshold": None,
                    "fallback_action": "terminal",
                },
            ],
            "slo_budget": {
                "max_p95_ms": 2500,
                "max_p99_ms": 4000,
                "max_monthly_cost_usd": 12000.0,
                "min_blended_accuracy": 0.995,
                "max_egress_rate": 0.0,
            },
            "circuit_breakers": {
                "max_escalation_rate_pct": 25.0,
                "tier_timeout_ms": 3000,
                "degrade_action": "human_queue",
            },
        },
    }
