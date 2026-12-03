"""Reasoning-token parser separation, truncation-risk calculator, and semantic auditor.

Models:
1. Server-side reasoning stream separation (``<think>...</think>`` and harmony
   channels), exposing how silent truncation occurs when ``R + D + J > M``.
2. Analytical log-normal truncation probability and safe budget solver for
   ``max_tokens`` and hard server-side reasoning caps (``reasoning_budget``).
3. Saffron Ledger's ``invoice_extraction`` retry-collapse economics (1.2M
   monthly calls collapsing from 6.0% API syntax retries to <0.5% semantic-only
   retries once reasoning truncation is fixed).
4. Deterministic post-decode semantic validation (GSTIN format, arithmetic
   totals ``subtotal + tax == total``, and Indian GST slab rates) proving that
   syntactically valid JSON is necessary but not sufficient.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ReasoningParseResult:
    """Separated reasoning and visible payload from a server-side parser."""

    reasoning_content: str
    content: str
    closed_reasoning: bool
    truncated_before_json: bool
    valid_json_payload: bool
    parsed_payload: Optional[Dict[str, Any]]
    finish_reason: str


def parse_reasoning_stream(
    raw_output: str,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
    hit_max_tokens: bool = False,
) -> ReasoningParseResult:
    """Separate reasoning trace from final structured content as a server parser does.

    When ``hit_max_tokens`` is True and ``close_tag`` never appeared, the server
    parser leaves ``content`` empty (or incomplete) and sets ``finish_reason="length"``,
    causing downstream JSON clients to fail silently unless checked.
    """
    finish_reason = "length" if hit_max_tokens else "stop"
    if open_tag in raw_output:
        start_idx = raw_output.index(open_tag) + len(open_tag)
        if close_tag in raw_output[start_idx:]:
            end_idx = raw_output.index(close_tag, start_idx)
            reasoning = raw_output[start_idx:end_idx].strip()
            visible = raw_output[end_idx + len(close_tag) :].strip()
            closed = True
        else:
            reasoning = raw_output[start_idx:].strip()
            visible = ""
            closed = False
    else:
        reasoning = ""
        visible = raw_output.strip()
        closed = True

    parsed: Optional[Dict[str, Any]] = None
    valid_json = False
    if visible:
        try:
            obj = json.loads(visible)
            if isinstance(obj, dict):
                parsed = obj
                valid_json = True
        except (json.JSONDecodeError, ValueError):
            valid_json = False

    truncated_before_json = (not closed) or (hit_max_tokens and not valid_json)
    return ReasoningParseResult(
        reasoning_content=reasoning,
        content=visible,
        closed_reasoning=closed,
        truncated_before_json=truncated_before_json,
        valid_json_payload=valid_json,
        parsed_payload=parsed,
        finish_reason=finish_reason,
    )


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _normal_inv_cdf(p: float) -> float:
    """Inverse standard normal CDF via bisection (exact to <1e-9, stdlib-only)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly inside (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def truncation_probability_lognormal(
    max_tokens: int,
    json_payload_tokens: int,
    delimiter_tokens: int,
    reasoning_median_tokens: float,
    reasoning_sigma: float,
    reasoning_cap_tokens: Optional[int] = None,
) -> float:
    """Compute ``P(R + D + J > M)`` for log-normal reasoning tokens ``R``.

    If a hard server-side reasoning cap ``R_cap`` is enforced (forcing ``</think>``
    at ``R_cap`` tokens before handing control to the JSON grammar), then the
    effective reasoning tokens are ``min(R, R_cap)``. Whenever
    ``R_cap + D + J <= M``, structural truncation probability drops strictly to
    ``0.0`` (assuming ``J`` is bounded by the schema's maximum JSON token count).
    """
    if max_tokens <= 0 or json_payload_tokens <= 0 or delimiter_tokens < 0:
        raise ValueError("Token parameters must be positive (delimiter >= 0)")
    if reasoning_median_tokens <= 0 or reasoning_sigma <= 0:
        raise ValueError("Log-normal median and sigma must be positive")

    available_for_reasoning = max_tokens - json_payload_tokens - delimiter_tokens
    if available_for_reasoning <= 0:
        return 1.0

    if reasoning_cap_tokens is not None:
        if reasoning_cap_tokens <= available_for_reasoning:
            return 0.0

    mu = math.log(reasoning_median_tokens)
    z = (math.log(available_for_reasoning) - mu) / reasoning_sigma
    return max(0.0, min(1.0, 1.0 - _normal_cdf(z)))


@dataclass(frozen=True)
class ReasoningBudgetPlan:
    """Complete reasoning-budget and truncation-risk calculation."""

    max_tokens_configured: int
    json_payload_tokens: int
    delimiter_tokens: int
    reasoning_median_tokens: float
    reasoning_sigma: float
    reasoning_p95_tokens: int
    reasoning_p99_tokens: int
    reasoning_p999_tokens: int
    uncapped_truncation_prob: float
    uncapped_truncation_pct: float
    recommended_reasoning_cap: int
    recommended_max_tokens: int
    capped_truncation_prob: float
    capped_hit_rate_pct: float


def plan_reasoning_budget(
    max_tokens_configured: int,
    json_payload_tokens: int,
    delimiter_tokens: int,
    reasoning_median_tokens: float,
    reasoning_sigma: float,
    target_tail_sla: float = 0.001,
    json_headroom_factor: float = 1.25,
) -> ReasoningBudgetPlan:
    """Diagnose an existing ``max_tokens`` setting and compute a safe capped budget.

    Parameters
    ----------
    max_tokens_configured:
        Current server ``max_tokens`` setting (e.g., 512).
    json_payload_tokens:
        Mean or P99 structured JSON payload tokens (e.g., 220).
    delimiter_tokens:
        Overhead tokens for ``<think>``, ``</think>``, and template transition
        (typically 4–8 tokens).
    reasoning_median_tokens:
        Median of log-normal reasoning trace ``R`` (tokens).
    reasoning_sigma:
        Log-space standard deviation ``sigma`` of ``R``.
    target_tail_sla:
        Maximum acceptable fraction of requests hitting the hard reasoning cap
        (default 0.001 = 0.1%, i.e. P99.9).
    json_headroom_factor:
        Safety multiplier on ``json_payload_tokens`` to cover P99.9 JSON length
        (default 1.25x, e.g. 220 * 1.25 = 275 tokens).
    """
    mu = math.log(reasoning_median_tokens)
    p95 = math.ceil(math.exp(mu + _normal_inv_cdf(0.95) * reasoning_sigma))
    p99 = math.ceil(math.exp(mu + _normal_inv_cdf(0.99) * reasoning_sigma))
    p999 = math.ceil(math.exp(mu + _normal_inv_cdf(1.0 - target_tail_sla) * reasoning_sigma))

    uncapped_p = truncation_probability_lognormal(
        max_tokens=max_tokens_configured,
        json_payload_tokens=json_payload_tokens,
        delimiter_tokens=delimiter_tokens,
        reasoning_median_tokens=reasoning_median_tokens,
        reasoning_sigma=reasoning_sigma,
        reasoning_cap_tokens=None,
    )

    # Choose recommended hard reasoning cap at P99 (so 99% finish naturally and
    # the top 1% are cleanly closed with </think> rather than truncating JSON)
    rec_cap = int(math.ceil(p99 / 32.0) * 32)
    json_reserved = math.ceil(json_payload_tokens * json_headroom_factor)
    rec_max_tokens = int(math.ceil((rec_cap + delimiter_tokens + json_reserved) / 64.0) * 64)

    capped_p = truncation_probability_lognormal(
        max_tokens=rec_max_tokens,
        json_payload_tokens=json_reserved,
        delimiter_tokens=delimiter_tokens,
        reasoning_median_tokens=reasoning_median_tokens,
        reasoning_sigma=reasoning_sigma,
        reasoning_cap_tokens=rec_cap,
    )
    cap_hit_rate = 1.0 - _normal_cdf((math.log(rec_cap) - mu) / reasoning_sigma)

    return ReasoningBudgetPlan(
        max_tokens_configured=max_tokens_configured,
        json_payload_tokens=json_payload_tokens,
        delimiter_tokens=delimiter_tokens,
        reasoning_median_tokens=reasoning_median_tokens,
        reasoning_sigma=reasoning_sigma,
        reasoning_p95_tokens=p95,
        reasoning_p99_tokens=p99,
        reasoning_p999_tokens=p999,
        uncapped_truncation_prob=round(uncapped_p, 6),
        uncapped_truncation_pct=round(uncapped_p * 100.0, 2),
        recommended_reasoning_cap=rec_cap,
        recommended_max_tokens=rec_max_tokens,
        capped_truncation_prob=round(capped_p, 6),
        capped_hit_rate_pct=round(cap_hit_rate * 100.0, 2),
    )


@dataclass(frozen=True)
class RetryCollapseReport:
    """Monthly retry and cost comparison for Saffron Ledger's invoice_extraction."""

    monthly_primary_calls: int
    baseline_retry_rate_pct: float
    buggy_truncation_retry_rate_pct: float
    fixed_semantic_retry_rate_pct: float
    baseline_retries: int
    buggy_retries: int
    fixed_retries: int
    retries_avoided_vs_api: int
    api_baseline_retry_cost_usd: float
    fixed_selfhosted_retry_cost_usd: float
    monthly_retry_cost_saved_usd: float
    monthly_retry_cost_saved_inr: float


def compute_retry_collapse(
    monthly_primary_calls: int = 1_200_000,
    mean_input_tokens: int = 1_800,
    cached_prefix_tokens: int = 600,
    cached_hit_rate: float = 0.70,
    mean_output_tokens: int = 220,
    baseline_api_retry_rate: float = 0.060,
    buggy_truncation_rate: float = 0.058,
    fixed_semantic_retry_rate: float = 0.0035,
    api_input_usd_per_mtok: float = 2.00,
    api_cached_usd_per_mtok: float = 0.10,
    api_output_usd_per_mtok: float = 10.00,
    selfhosted_equiv_input_usd_per_mtok: float = 0.15,
    selfhosted_equiv_output_usd_per_mtok: float = 0.60,
    inr_per_usd: float = 90.0,
) -> RetryCollapseReport:
    """Quantify Saffron Ledger's retry collapse from 6.0% API retries to 0.35%."""
    baseline_retries = round(monthly_primary_calls * baseline_api_retry_rate)
    buggy_retries = round(monthly_primary_calls * (buggy_truncation_rate + fixed_semantic_retry_rate))
    fixed_retries = round(monthly_primary_calls * fixed_semantic_retry_rate)

    cached_toks = cached_prefix_tokens * cached_hit_rate
    uncached_toks = mean_input_tokens - cached_toks

    api_cost_per_call = (
        (uncached_toks * api_input_usd_per_mtok)
        + (cached_toks * api_cached_usd_per_mtok)
        + (mean_output_tokens * api_output_usd_per_mtok)
    ) / 1_000_000.0

    sh_cost_per_call = (
        (mean_input_tokens * selfhosted_equiv_input_usd_per_mtok)
        + (mean_output_tokens * selfhosted_equiv_output_usd_per_mtok)
    ) / 1_000_000.0

    api_retry_usd = baseline_retries * api_cost_per_call
    fixed_retry_usd = fixed_retries * sh_cost_per_call
    saved_usd = api_retry_usd - fixed_retry_usd

    return RetryCollapseReport(
        monthly_primary_calls=monthly_primary_calls,
        baseline_retry_rate_pct=round(baseline_api_retry_rate * 100.0, 2),
        buggy_truncation_retry_rate_pct=round((buggy_truncation_rate + fixed_semantic_retry_rate) * 100.0, 2),
        fixed_semantic_retry_rate_pct=round(fixed_semantic_retry_rate * 100.0, 2),
        baseline_retries=baseline_retries,
        buggy_retries=buggy_retries,
        fixed_retries=fixed_retries,
        retries_avoided_vs_api=baseline_retries - fixed_retries,
        api_baseline_retry_cost_usd=round(api_retry_usd, 2),
        fixed_selfhosted_retry_cost_usd=round(fixed_retry_usd, 2),
        monthly_retry_cost_saved_usd=round(saved_usd, 2),
        monthly_retry_cost_saved_inr=round(saved_usd * inr_per_usd, 2),
    )


GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
VALID_GST_RATES_PCT = (0, 5, 12, 18, 28)


@dataclass(frozen=True)
class SemanticAuditResult:
    """Post-decode semantic check on a syntactically valid invoice JSON object."""

    syntactically_valid: bool
    semantically_valid: bool
    violations: Tuple[str, ...]


def audit_invoice_semantics(payload: Mapping[str, Any]) -> SemanticAuditResult:
    """Verify domain invariants that context-free JSON grammars cannot express.

    Checks:
    1. Required fields present and typed correctly.
    2. ``subtotal_inr + tax_inr == total_inr`` (exact integer arithmetic).
    3. Implied GST rate ``tax_inr / subtotal_inr`` matches an Indian GST slab
       ({0%, 5%, 12%, 18%, 28%}) within +-0.5 percentage points (rounding tolerance).
    4. GSTIN state code lies in ``01..38`` and conforms to structure.
    """
    violations: List[str] = []
    required = ("invoice_id", "gstin", "subtotal_inr", "tax_inr", "total_inr", "currency")
    for key in required:
        if key not in payload:
            violations.append(f"missing_field:{key}")
    if violations:
        return SemanticAuditResult(
            syntactically_valid=True,
            semantically_valid=False,
            violations=tuple(violations),
        )

    gstin = str(payload["gstin"])
    if not GSTIN_REGEX.match(gstin):
        violations.append("invalid_gstin_pattern")
    else:
        state_code = int(gstin[:2])
        if not (1 <= state_code <= 38):
            violations.append(f"invalid_gstin_state_code:{state_code:02d}")

    try:
        subtotal = int(payload["subtotal_inr"])
        tax = int(payload["tax_inr"])
        total = int(payload["total_inr"])
    except (TypeError, ValueError):
        violations.append("non_integer_monetary_field")
        return SemanticAuditResult(
            syntactically_valid=True,
            semantically_valid=False,
            violations=tuple(violations),
        )

    if subtotal <= 0 or tax < 0 or total <= 0:
        violations.append("non_positive_amount")
    if subtotal + tax != total:
        violations.append(
            f"arithmetic_mismatch:subtotal({subtotal})+tax({tax})!=total({total})"
        )
    if subtotal > 0:
        implied_pct = 100.0 * tax / subtotal
        if not any(abs(implied_pct - slab) <= 0.5 for slab in VALID_GST_RATES_PCT):
            violations.append(f"invalid_gst_slab:{implied_pct:.2f}pct")

    if payload["currency"] not in ("INR", "USD", "EUR"):
        violations.append(f"unsupported_currency:{payload['currency']}")

    return SemanticAuditResult(
        syntactically_valid=True,
        semantically_valid=(len(violations) == 0),
        violations=tuple(violations),
    )
