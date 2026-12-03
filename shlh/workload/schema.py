"""Validated, PII-free Workload Profile JSON schema for Chapter 24.

A WorkloadProfile captures the statistical, temporal, and structural fingerprint
of an LLM workload—length distributions (mean + quantiles + tail metrics),
arrival intensity (diurnal, weekday/weekend, month-end, micro-burstiness),
prefix-sharing ratios, multi-turn resend behaviour, and auxiliary traffic
multipliers—without storing any raw prompt or completion text.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORKLOAD_PROFILE_SCHEMA_VERSION = "1.0.0"

VALID_FAMILIES = ("lognormal", "pareto", "bimodal", "empirical", "session_resend")
VALID_TIERS = ("frontier", "mid", "small", "self_hosted", "local")


@dataclass(frozen=True)
class DistributionSummary:
    """Summary statistics for a non-negative token-length distribution."""

    mean: float
    std: float
    p50: float
    p90: float
    p95: float
    p99: float
    p999: float
    max_observed: float
    p99_to_mean: float
    p99_to_p50: float
    family: str = "lognormal"
    params: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TemporalModel:
    """Macro- and micro-temporal arrival characteristics."""

    monthly_primary_calls: int
    mean_rps: float
    peak_day_to_mean_day: float
    weekday_to_weekend_ratio: float
    month_end_multiplier: float
    month_end_start_day: int
    diurnal_24h: Tuple[float, ...]  # 24 hourly relative weights, mean = 1.0
    peak_hour_to_mean_hour: float
    peak_rps: float
    fano_1s: float
    fano_10s: float
    fano_60s: float
    interarrival_cv2: float  # squared coefficient of variation c_a^2 (1.0 for Poisson)


@dataclass(frozen=True)
class SessionModel:
    """Multi-turn, prefix-sharing, and agentic structural characteristics."""

    is_multi_turn: bool
    mean_steps_per_session: float
    base_prefix_tokens: float
    per_step_growth_tokens: float
    prefix_hit_ratio: float  # fraction of total input tokens served from KV prefix cache
    cacheable_prefix_tokens: float
    agent_fanout_factor: float = 1.0


@dataclass(frozen=True)
class StructuralMultipliers:
    """Non-primary traffic multipliers that inflate effective token and request demand."""

    retry_rate: float  # e.g. 0.06 for 6% schema-validation retries
    regeneration_rate: float  # e.g. 0.15 for user-triggered regenerations
    guardrail_calls_per_primary: float  # e.g. 1.0 when every request triggers a guardrail check
    guardrail_input_tokens: float
    guardrail_output_tokens: float
    eval_replay_ratio: float  # e.g. 0.12 for 12% staging replay
    effective_call_multiplier: float  # total calls (incl. retries/regens/evals/guardrails) / primary


@dataclass(frozen=True)
class WorkloadProfile:
    """Complete, serialisable, PII-free workload specification."""

    schema_version: str
    workload_id: str
    organisation: str
    tier: str
    description: str
    input_tokens: DistributionSummary
    output_tokens: DistributionSummary
    reasoning_tokens: DistributionSummary
    total_tokens: DistributionSummary
    input_output_rank_corr: float  # Spearman/Gaussian copula correlation in [-0.99, 0.99]
    temporal: TemporalModel
    session: SessionModel
    multipliers: StructuralMultipliers
    pii_scrubbed: bool = True
    contains_raw_text: bool = False
    units: Dict[str, str] = field(
        default_factory=lambda: {
            "lengths": "tokens",
            "rates": "requests_per_second",
            "window_granularity": "seconds",
            "memory": "binary_GiB_and_decimal_GB",
        }
    )
    provenance: Dict[str, Any] = field(default_factory=dict)


def json_schema() -> Dict[str, Any]:
    """Return a JSON Schema (Draft 2020-12) document for WorkloadProfile."""
    dist_schema = {
        "type": "object",
        "required": [
            "mean",
            "std",
            "p50",
            "p90",
            "p95",
            "p99",
            "p999",
            "max_observed",
            "p99_to_mean",
            "p99_to_p50",
            "family",
            "params",
        ],
        "properties": {
            "mean": {"type": "number", "minimum": 0},
            "std": {"type": "number", "minimum": 0},
            "p50": {"type": "number", "minimum": 0},
            "p90": {"type": "number", "minimum": 0},
            "p95": {"type": "number", "minimum": 0},
            "p99": {"type": "number", "minimum": 0},
            "p999": {"type": "number", "minimum": 0},
            "max_observed": {"type": "number", "minimum": 0},
            "p99_to_mean": {"type": "number", "minimum": 0},
            "p99_to_p50": {"type": "number", "minimum": 0},
            "family": {"type": "string", "enum": list(VALID_FAMILIES)},
            "params": {"type": "object"},
        },
        "additionalProperties": False,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SHLH Workload Profile",
        "version": WORKLOAD_PROFILE_SCHEMA_VERSION,
        "type": "object",
        "required": [
            "schema_version",
            "workload_id",
            "organisation",
            "tier",
            "description",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "total_tokens",
            "input_output_rank_corr",
            "temporal",
            "session",
            "multipliers",
            "pii_scrubbed",
            "contains_raw_text",
            "units",
            "provenance",
        ],
        "properties": {
            "schema_version": {"type": "string", "const": WORKLOAD_PROFILE_SCHEMA_VERSION},
            "workload_id": {"type": "string", "minLength": 1},
            "organisation": {"type": "string", "minLength": 1},
            "tier": {"type": "string", "enum": list(VALID_TIERS)},
            "description": {"type": "string"},
            "input_tokens": dist_schema,
            "output_tokens": dist_schema,
            "reasoning_tokens": dist_schema,
            "total_tokens": dist_schema,
            "input_output_rank_corr": {"type": "number", "minimum": -0.99, "maximum": 0.99},
            "temporal": {
                "type": "object",
                "required": [
                    "monthly_primary_calls",
                    "mean_rps",
                    "peak_day_to_mean_day",
                    "weekday_to_weekend_ratio",
                    "month_end_multiplier",
                    "month_end_start_day",
                    "diurnal_24h",
                    "peak_hour_to_mean_hour",
                    "peak_rps",
                    "fano_1s",
                    "fano_10s",
                    "fano_60s",
                    "interarrival_cv2",
                ],
                "properties": {
                    "monthly_primary_calls": {"type": "integer", "minimum": 1},
                    "mean_rps": {"type": "number", "exclusiveMinimum": 0},
                    "peak_day_to_mean_day": {"type": "number", "minimum": 1.0},
                    "weekday_to_weekend_ratio": {"type": "number", "minimum": 0},
                    "month_end_multiplier": {"type": "number", "minimum": 1.0},
                    "month_end_start_day": {"type": "integer", "minimum": 1, "maximum": 31},
                    "diurnal_24h": {
                        "type": "array",
                        "minItems": 24,
                        "maxItems": 24,
                        "items": {"type": "number", "minimum": 0},
                    },
                    "peak_hour_to_mean_hour": {"type": "number", "minimum": 1.0},
                    "peak_rps": {"type": "number", "exclusiveMinimum": 0},
                    "fano_1s": {"type": "number", "minimum": 0},
                    "fano_10s": {"type": "number", "minimum": 0},
                    "fano_60s": {"type": "number", "minimum": 0},
                    "interarrival_cv2": {"type": "number", "minimum": 0},
                },
            },
            "session": {
                "type": "object",
                "required": [
                    "is_multi_turn",
                    "mean_steps_per_session",
                    "base_prefix_tokens",
                    "per_step_growth_tokens",
                    "prefix_hit_ratio",
                    "cacheable_prefix_tokens",
                    "agent_fanout_factor",
                ],
                "properties": {
                    "is_multi_turn": {"type": "boolean"},
                    "mean_steps_per_session": {"type": "number", "minimum": 1.0},
                    "base_prefix_tokens": {"type": "number", "minimum": 0},
                    "per_step_growth_tokens": {"type": "number", "minimum": 0},
                    "prefix_hit_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "cacheable_prefix_tokens": {"type": "number", "minimum": 0},
                    "agent_fanout_factor": {"type": "number", "minimum": 1.0},
                },
            },
            "multipliers": {
                "type": "object",
                "required": [
                    "retry_rate",
                    "regeneration_rate",
                    "guardrail_calls_per_primary",
                    "guardrail_input_tokens",
                    "guardrail_output_tokens",
                    "eval_replay_ratio",
                    "effective_call_multiplier",
                ],
            },
            "pii_scrubbed": {"type": "boolean", "const": True},
            "contains_raw_text": {"type": "boolean", "const": False},
            "units": {"type": "object"},
            "provenance": {"type": "object"},
        },
        "additionalProperties": False,
    }


def _validate_dist(name: str, d: Dict[str, Any], errors: List[str]) -> None:
    if not isinstance(d, dict):
        errors.append(f"{name} must be an object")
        return
    req = ("mean", "std", "p50", "p90", "p95", "p99", "p999", "max_observed", "family")
    for k in req:
        if k not in d:
            errors.append(f"{name}.{k} is missing")
    if errors:
        return
    if d["family"] not in VALID_FAMILIES:
        errors.append(f"{name}.family '{d['family']}' not in {VALID_FAMILIES}")
    for k in ("mean", "std", "p50", "p90", "p95", "p99", "p999", "max_observed"):
        if float(d[k]) < 0:
            errors.append(f"{name}.{k} must be non-negative")
    qs = [float(d[k]) for k in ("p50", "p90", "p95", "p99", "p999", "max_observed")]
    for a, b, la, lb in zip(
        qs, qs[1:], ("p50", "p90", "p95", "p99", "p999"), ("p90", "p95", "p99", "p999", "max_observed")
    ):
        if a > b + 1e-9:
            errors.append(f"{name} quantiles out of order: {la}={a} > {lb}={b}")


def validate_profile_dict(data: Dict[str, Any]) -> List[str]:
    """Validate a raw dictionary against the WorkloadProfile contract.

    Returns a list of human-readable error strings (empty list means valid).
    """
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["profile root must be a JSON object"]

    if data.get("schema_version") != WORKLOAD_PROFILE_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be '{WORKLOAD_PROFILE_SCHEMA_VERSION}', got {data.get('schema_version')!r}"
        )
    if not str(data.get("workload_id", "")).strip():
        errors.append("workload_id must be a non-empty string")
    if not str(data.get("organisation", "")).strip():
        errors.append("organisation must be a non-empty string")
    if data.get("tier") not in VALID_TIERS:
        errors.append(f"tier '{data.get('tier')}' not in {VALID_TIERS}")
    if data.get("pii_scrubbed") is not True:
        errors.append("pii_scrubbed must be True for shareable workload profiles")
    if data.get("contains_raw_text") is not False:
        errors.append("contains_raw_text must be False; raw client prompts/completions are forbidden")

    corr = data.get("input_output_rank_corr")
    if corr is None or not (-0.99 <= float(corr) <= 0.99):
        errors.append("input_output_rank_corr must be within [-0.99, 0.99]")

    for field_name in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        _validate_dist(field_name, data.get(field_name), errors)

    temp = data.get("temporal")
    if not isinstance(temp, dict):
        errors.append("temporal section must be an object")
    else:
        if int(temp.get("monthly_primary_calls", 0)) < 1:
            errors.append("temporal.monthly_primary_calls must be >= 1")
        if float(temp.get("mean_rps", 0)) <= 0:
            errors.append("temporal.mean_rps must be > 0")
        if float(temp.get("peak_rps", 0)) < float(temp.get("mean_rps", 0)) - 1e-12:
            errors.append("temporal.peak_rps must be >= temporal.mean_rps")
        if float(temp.get("month_end_multiplier", 0)) < 1.0:
            errors.append("temporal.month_end_multiplier must be >= 1.0")
        if not (1 <= int(temp.get("month_end_start_day", 0)) <= 31):
            errors.append("temporal.month_end_start_day must be in 1..31")
        diurnal = temp.get("diurnal_24h")
        if not isinstance(diurnal, (list, tuple)) or len(diurnal) != 24:
            errors.append("temporal.diurnal_24h must have exactly 24 hourly weights")
        else:
            if any(float(x) < 0 for x in diurnal):
                errors.append("temporal.diurnal_24h weights must be non-negative")
            if sum(float(x) for x in diurnal) <= 0:
                errors.append("temporal.diurnal_24h must have positive sum")
        for fk in ("fano_1s", "fano_10s", "fano_60s", "interarrival_cv2"):
            if float(temp.get(fk, -1)) < 0:
                errors.append(f"temporal.{fk} must be non-negative")

    sess = data.get("session")
    if not isinstance(sess, dict):
        errors.append("session section must be an object")
    else:
        if float(sess.get("mean_steps_per_session", 0)) < 1.0:
            errors.append("session.mean_steps_per_session must be >= 1.0")
        hit = float(sess.get("prefix_hit_ratio", -1))
        if not (0.0 <= hit <= 1.0):
            errors.append("session.prefix_hit_ratio must lie in [0, 1]")
        if float(sess.get("agent_fanout_factor", 0)) < 1.0:
            errors.append("session.agent_fanout_factor must be >= 1.0")

    mult = data.get("multipliers")
    if not isinstance(mult, dict):
        errors.append("multipliers section must be an object")
    else:
        for mk in (
            "retry_rate",
            "regeneration_rate",
            "guardrail_calls_per_primary",
            "guardrail_input_tokens",
            "guardrail_output_tokens",
            "eval_replay_ratio",
        ):
            if float(mult.get(mk, -1)) < 0:
                errors.append(f"multipliers.{mk} must be non-negative")
        if float(mult.get("effective_call_multiplier", 0)) < 1.0:
            errors.append("multipliers.effective_call_multiplier must be >= 1.0")

    # Guard against forbidden raw-text keys anywhere in top-level or provenance
    forbidden = {"prompt", "prompt_text", "completion", "completion_text", "messages", "raw_text"}
    present = forbidden.intersection(set(data.keys()))
    if present:
        errors.append(f"forbidden raw-text keys present in profile: {sorted(present)}")

    return errors


def profile_to_dict(profile: WorkloadProfile) -> Dict[str, Any]:
    """Serialise a WorkloadProfile to a JSON-compatible dictionary."""
    d = asdict(profile)
    d["temporal"]["diurnal_24h"] = [round(float(x), 6) for x in profile.temporal.diurnal_24h]
    return d


def profile_from_dict(data: Dict[str, Any]) -> WorkloadProfile:
    """Validate and construct a WorkloadProfile from a dictionary."""
    errs = validate_profile_dict(data)
    if errs:
        raise ValueError("Invalid WorkloadProfile:\n- " + "\n- ".join(errs))

    def _dist(raw: Dict[str, Any]) -> DistributionSummary:
        return DistributionSummary(
            mean=float(raw["mean"]),
            std=float(raw["std"]),
            p50=float(raw["p50"]),
            p90=float(raw["p90"]),
            p95=float(raw["p95"]),
            p99=float(raw["p99"]),
            p999=float(raw["p999"]),
            max_observed=float(raw["max_observed"]),
            p99_to_mean=float(raw["p99_to_mean"]),
            p99_to_p50=float(raw["p99_to_p50"]),
            family=str(raw["family"]),
            params={str(k): float(v) for k, v in raw.get("params", {}).items()},
        )

    t = data["temporal"]
    s = data["session"]
    m = data["multipliers"]
    return WorkloadProfile(
        schema_version=str(data["schema_version"]),
        workload_id=str(data["workload_id"]),
        organisation=str(data["organisation"]),
        tier=str(data["tier"]),
        description=str(data["description"]),
        input_tokens=_dist(data["input_tokens"]),
        output_tokens=_dist(data["output_tokens"]),
        reasoning_tokens=_dist(data["reasoning_tokens"]),
        total_tokens=_dist(data["total_tokens"]),
        input_output_rank_corr=float(data["input_output_rank_corr"]),
        temporal=TemporalModel(
            monthly_primary_calls=int(t["monthly_primary_calls"]),
            mean_rps=float(t["mean_rps"]),
            peak_day_to_mean_day=float(t["peak_day_to_mean_day"]),
            weekday_to_weekend_ratio=float(t["weekday_to_weekend_ratio"]),
            month_end_multiplier=float(t["month_end_multiplier"]),
            month_end_start_day=int(t["month_end_start_day"]),
            diurnal_24h=tuple(float(x) for x in t["diurnal_24h"]),
            peak_hour_to_mean_hour=float(t["peak_hour_to_mean_hour"]),
            peak_rps=float(t["peak_rps"]),
            fano_1s=float(t["fano_1s"]),
            fano_10s=float(t["fano_10s"]),
            fano_60s=float(t["fano_60s"]),
            interarrival_cv2=float(t["interarrival_cv2"]),
        ),
        session=SessionModel(
            is_multi_turn=bool(s["is_multi_turn"]),
            mean_steps_per_session=float(s["mean_steps_per_session"]),
            base_prefix_tokens=float(s["base_prefix_tokens"]),
            per_step_growth_tokens=float(s["per_step_growth_tokens"]),
            prefix_hit_ratio=float(s["prefix_hit_ratio"]),
            cacheable_prefix_tokens=float(s["cacheable_prefix_tokens"]),
            agent_fanout_factor=float(s["agent_fanout_factor"]),
        ),
        multipliers=StructuralMultipliers(
            retry_rate=float(m["retry_rate"]),
            regeneration_rate=float(m["regeneration_rate"]),
            guardrail_calls_per_primary=float(m["guardrail_calls_per_primary"]),
            guardrail_input_tokens=float(m["guardrail_input_tokens"]),
            guardrail_output_tokens=float(m["guardrail_output_tokens"]),
            eval_replay_ratio=float(m["eval_replay_ratio"]),
            effective_call_multiplier=float(m["effective_call_multiplier"]),
        ),
        pii_scrubbed=bool(data["pii_scrubbed"]),
        contains_raw_text=bool(data["contains_raw_text"]),
        units=dict(data.get("units", {})),
        provenance=dict(data.get("provenance", {})),
    )


def profile_fingerprint(profile: WorkloadProfile) -> str:
    """Return a deterministic 16-hex-character SHA-256 fingerprint of a profile."""
    payload = json.dumps(profile_to_dict(profile), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def save_profile(profile: WorkloadProfile, path: Path | str) -> str:
    """Validate and save a WorkloadProfile to JSON; returns its fingerprint."""
    d = profile_to_dict(profile)
    errs = validate_profile_dict(d)
    if errs:
        raise ValueError("Refusing to write invalid WorkloadProfile: " + "; ".join(errs))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return profile_fingerprint(profile)


def load_profile(path: Path | str) -> WorkloadProfile:
    """Load and validate a WorkloadProfile JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return profile_from_dict(raw)
