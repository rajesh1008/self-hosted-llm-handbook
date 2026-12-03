"""OpenTelemetry GenAI Semantic Conventions validator, trace-chain checker and PII redactor.

Implements validation for OpenTelemetry GenAI semantic conventions across multi-hop
inference pipelines (gateway -> router -> engine -> rag -> mcp), opt-in redacted content
capture policies, PII scrubbing for Indian/EU/enterprise identifiers, and telemetry
bandwidth/storage sizing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Mapping, Sequence

# Core OpenTelemetry GenAI Semantic Conventions (v1.29+ / 2026 GenAI SIG conventions)
MANDATORY_GENAI_ATTRIBUTES: tuple[str, ...] = (
    "gen_ai.system",
    "gen_ai.operation.name",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
)

RECOMMENDED_ENGINE_TIMING_ATTRIBUTES: tuple[str, ...] = (
    "gen_ai.server.time_to_first_token",
    "gen_ai.server.time_per_output_token",
    "gen_ai.response.finish_reasons",
)

# Content attributes that must NEVER be exported raw when content_policy == "off"
CONTENT_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
    }
)

# Attributes that violate zero-PII telemetry hygiene if populated with raw identifiers
PROHIBITED_UNREDACTED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "enduser.email",
        "user.raw_email",
        "client.pan",
        "client.aadhaar",
        "patient.id",
        "auth.authorization_header",
        "http.request.header.authorization",
    }
)

VALID_CONTENT_POLICIES: frozenset[str] = frozenset({"off", "redacted", "debug_ephemeral"})
VALID_PIPELINE_STAGES: tuple[str, ...] = ("gateway", "router", "engine", "rag", "mcp")

# Compiled PII detectors (ordered most-specific first to avoid partial overlap)
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API_SECRET", re.compile(r"\b(?:sk|pk|tok|key)-[A-Za-z0-9_\-]{16,}\b")),
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EU_IBAN", re.compile(r"\b(?:DE|FR|NL|IE|ES|IT|AT|BE)\d{2}(?:[\s-]?[A-Z0-9]){11,30}\b")),
    ("DE_KVNR", re.compile(r"\b[A-Z]\d{9}\b")),
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?:\+\d{1,3}[\s-]?)?\b\d{5}[\s-]?\d{5}\b")),
)


@dataclass(frozen=True)
class GenAISpan:
    """Single OpenTelemetry span in an LLM inference trace."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    stage: str  # gateway | router | engine | rag | mcp
    start_ns: int
    end_ns: int
    attributes: Mapping[str, Any] = field(default_factory=dict)
    status_code: str = "OK"  # OK | ERROR | UNSET

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000_000.0


@dataclass(frozen=True)
class RedactionResult:
    """Output of PII redaction on a text payload."""

    redacted_text: str
    redaction_counts: dict[str, int]
    total_redactions: int
    sha256_prefix: str


@dataclass(frozen=True)
class SpanValidationReport:
    """Validation result for a single GenAI OpenTelemetry span."""

    span_id: str
    stage: str
    valid: bool
    errors: list[str]
    warnings: list[str]
    pii_findings: dict[str, int]


@dataclass(frozen=True)
class TraceChainReport:
    """End-to-end validation result across a distributed inference trace."""

    trace_id: str
    valid: bool
    stages_present: list[str]
    span_count: int
    total_duration_ms: float
    stage_durations_ms: dict[str, float]
    errors: list[str]
    warnings: list[str]
    span_reports: list[SpanValidationReport]


@dataclass(frozen=True)
class TelemetryBandwidthBudget:
    """Analytical bandwidth and storage estimate for OTel trace + structured log export."""

    requests_per_second: float
    spans_per_request: int
    sampling_ratio: float
    content_policy: str
    bytes_per_span: int
    bytes_per_sampled_trace: int
    export_mib_per_second: float
    export_mb_per_second: float
    daily_storage_gib: float
    daily_storage_gb: float
    monthly_30d_storage_gib: float


def redact_pii(text: str, salt: str = "saffron-otel-v1") -> RedactionResult:
    """Scrub structured PII and secrets from text while preserving an irreversible hash prefix.

    Returns redacted text, per-category counts, total redactions, and a 16-hex-char
    salted SHA-256 prefix suitable for correlation without revealing raw content.
    """
    counts: dict[str, int] = {}
    cleaned = text
    for label, pattern in _PII_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            counts[label] = counts.get(label, 0) + len(matches)
            cleaned = pattern.sub(f"[REDACTED:{label}]", cleaned)
    digest = hashlib.sha256(f"{salt}:{text}".encode("utf-8")).hexdigest()[:16]
    return RedactionResult(
        redacted_text=cleaned,
        redaction_counts=counts,
        total_redactions=sum(counts.values()),
        sha256_prefix=digest,
    )


def _scan_text_for_pii(text: str) -> dict[str, int]:
    findings: dict[str, int] = {}
    for label, pattern in _PII_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            findings[label] = findings.get(label, 0) + len(matches)
    return findings


def sanitize_span(
    span: GenAISpan,
    content_policy: str = "off",
    salt: str = "saffron-otel-v1",
) -> tuple[GenAISpan, dict[str, int]]:
    """Apply an opt-in content and PII hygiene policy to a span before OTLP export.

    Policies:
    - ``off`` (default for regulated estates): drop all prompt/completion/tool body attributes,
      keep only SHA-256 length/digest metadata, and drop prohibited raw identifier attributes.
    - ``redacted``: retain content attributes only after regex PII scrubbing and attach
      ``gen_ai.content.redactions_total`` and ``gen_ai.content.sha256_prefix``.
    - ``debug_ephemeral``: same PII scrubbing as ``redacted`` plus marks
      ``telemetry.retention_class = "ephemeral_24h"`` (never exports raw PII).
    """
    if content_policy not in VALID_CONTENT_POLICIES:
        raise ValueError(f"Unsupported content_policy: {content_policy!r}")

    new_attrs: dict[str, Any] = {}
    total_redactions: dict[str, int] = {}

    for key, value in span.attributes.items():
        if key in PROHIBITED_UNREDACTED_ATTRIBUTES:
            total_redactions["PROHIBITED_ATTR_DROPPED"] = (
                total_redactions.get("PROHIBITED_ATTR_DROPPED", 0) + 1
            )
            continue

        if key in CONTENT_ATTRIBUTES:
            text_val = str(value)
            res = redact_pii(text_val, salt=salt)
            for k, cnt in res.redaction_counts.items():
                total_redactions[k] = total_redactions.get(k, 0) + cnt
            if content_policy == "off":
                new_attrs[f"{key}.char_len"] = len(text_val)
                new_attrs[f"{key}.sha256_prefix"] = res.sha256_prefix
            else:
                new_attrs[key] = res.redacted_text
                new_attrs[f"{key}.sha256_prefix"] = res.sha256_prefix
        elif isinstance(value, str):
            res = redact_pii(value, salt=salt)
            if res.total_redactions > 0:
                for k, cnt in res.redaction_counts.items():
                    total_redactions[k] = total_redactions.get(k, 0) + cnt
                new_attrs[key] = res.redacted_text
            else:
                new_attrs[key] = value
        else:
            new_attrs[key] = value

    new_attrs["gen_ai.content.policy"] = content_policy
    if content_policy == "debug_ephemeral":
        new_attrs["telemetry.retention_class"] = "ephemeral_24h"
    if total_redactions:
        new_attrs["gen_ai.content.redactions_total"] = sum(total_redactions.values())

    sanitized = GenAISpan(
        trace_id=span.trace_id,
        span_id=span.span_id,
        parent_span_id=span.parent_span_id,
        name=span.name,
        stage=span.stage,
        start_ns=span.start_ns,
        end_ns=span.end_ns,
        attributes=new_attrs,
        status_code=span.status_code,
    )
    return sanitized, total_redactions


def _is_valid_hex(value: str, expected_len: int) -> bool:
    if len(value) != expected_len:
        return False
    if set(value) == {"0"}:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in value)


def validate_genai_span(
    span: GenAISpan,
    content_policy: str = "off",
) -> SpanValidationReport:
    """Validate a single span against OTel GenAI Semantic Conventions and PII guardrails."""
    if content_policy not in VALID_CONTENT_POLICIES:
        raise ValueError(f"Unsupported content_policy: {content_policy!r}")

    errors: list[str] = []
    warnings: list[str] = []
    pii_findings: dict[str, int] = {}

    # W3C Trace Context identifier hygiene (16-byte trace_id -> 32 hex; 8-byte span_id -> 16 hex)
    if not _is_valid_hex(span.trace_id, 32):
        errors.append(f"Invalid W3C trace_id {span.trace_id!r} (expected 32 non-zero hex chars)")
    if not _is_valid_hex(span.span_id, 16):
        errors.append(f"Invalid W3C span_id {span.span_id!r} (expected 16 non-zero hex chars)")
    if span.parent_span_id is not None and not _is_valid_hex(span.parent_span_id, 16):
        errors.append(f"Invalid W3C parent_span_id {span.parent_span_id!r}")

    if span.end_ns < span.start_ns:
        errors.append(f"Negative span duration: end_ns ({span.end_ns}) < start_ns ({span.start_ns})")

    if span.stage not in VALID_PIPELINE_STAGES:
        warnings.append(f"Non-standard pipeline stage {span.stage!r}")

    attrs = span.attributes

    # Engine spans MUST carry full GenAI Semantic Convention attributes
    if span.stage == "engine":
        for req_attr in MANDATORY_GENAI_ATTRIBUTES:
            if req_attr not in attrs or attrs[req_attr] is None or attrs[req_attr] == "":
                errors.append(f"Missing mandatory GenAI attribute {req_attr!r} on engine span")

        # Validate non-negative integer token counts
        for tok_attr in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"):
            val = attrs.get(tok_attr)
            if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
                errors.append(f"Attribute {tok_attr!r} must be a non-negative integer, got {val!r}")

        # Validate timing consistency (TTFT and TPOT in seconds per OTel GenAI semconv)
        ttft_s = attrs.get("gen_ai.server.time_to_first_token")
        tpot_s = attrs.get("gen_ai.server.time_per_output_token")
        out_tok = attrs.get("gen_ai.usage.output_tokens")

        if ttft_s is None:
            warnings.append("Missing recommended attribute 'gen_ai.server.time_to_first_token'")
        elif not isinstance(ttft_s, (int, float)) or ttft_s < 0:
            errors.append(f"Invalid gen_ai.server.time_to_first_token: {ttft_s!r}")
        elif ttft_s * 1000.0 > span.duration_ms + 1.0:
            errors.append(
                f"TTFT ({ttft_s * 1000.0:.1f} ms) exceeds engine span duration ({span.duration_ms:.1f} ms)"
            )

        if tpot_s is None and isinstance(out_tok, int) and out_tok > 1:
            warnings.append("Missing recommended attribute 'gen_ai.server.time_per_output_token'")
        elif tpot_s is not None and (not isinstance(tpot_s, (int, float)) or tpot_s < 0):
            errors.append(f"Invalid gen_ai.server.time_per_output_token: {tpot_s!r}")

        if (
            isinstance(ttft_s, (int, float))
            and isinstance(tpot_s, (int, float))
            and isinstance(out_tok, int)
            and out_tok > 1
        ):
            reconstructed_ms = (ttft_s + (out_tok - 1) * tpot_s) * 1000.0
            if abs(reconstructed_ms - span.duration_ms) > max(25.0, 0.15 * span.duration_ms):
                warnings.append(
                    f"TTFT + (N-1)*TPOT ({reconstructed_ms:.1f} ms) diverges from span duration "
                    f"({span.duration_ms:.1f} ms); check queue-wait or final-chunk flushing"
                )

    # Content-policy and PII checks on ALL stages
    for key, value in attrs.items():
        if key in PROHIBITED_UNREDACTED_ATTRIBUTES:
            errors.append(f"Prohibited raw-identifier attribute {key!r} present on span")
        if key in CONTENT_ATTRIBUTES and content_policy == "off":
            errors.append(
                f"Content attribute {key!r} exported while content_policy='off'"
            )
        if isinstance(value, str):
            found = _scan_text_for_pii(value)
            for pii_type, cnt in found.items():
                pii_findings[pii_type] = pii_findings.get(pii_type, 0) + cnt

    if pii_findings:
        errors.append(f"Unredacted PII detected in span attributes: {pii_findings}")

    return SpanValidationReport(
        span_id=span.span_id,
        stage=span.stage,
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        pii_findings=pii_findings,
    )


def validate_trace_chain(
    spans: Sequence[GenAISpan],
    content_policy: str = "off",
    required_stages: Sequence[str] = ("gateway", "router", "engine"),
    clock_skew_tolerance_ms: float = 5.0,
) -> TraceChainReport:
    """Validate a complete distributed trace spanning gateway -> router -> engine -> rag -> mcp."""
    if not spans:
        raise ValueError("Trace must contain at least one span")

    trace_ids = {s.trace_id for s in spans}
    errors: list[str] = []
    warnings: list[str] = []

    if len(trace_ids) > 1:
        errors.append(f"Broken trace propagation: multiple trace_ids found ({sorted(trace_ids)})")

    trace_id = spans[0].trace_id
    by_id: dict[str, GenAISpan] = {}
    for s in spans:
        if s.span_id in by_id:
            errors.append(f"Duplicate span_id {s.span_id!r} in trace")
        by_id[s.span_id] = s

    span_reports = [validate_genai_span(s, content_policy=content_policy) for s in spans]
    for r in span_reports:
        for e in r.errors:
            errors.append(f"[{r.stage}:{r.span_id}] {e}")
        for w in r.warnings:
            warnings.append(f"[{r.stage}:{r.span_id}] {w}")

    # Verify single root and valid parent-child linkage + temporal containment
    roots = [s for s in spans if s.parent_span_id is None]
    if len(roots) == 0:
        errors.append("No root span (parent_span_id=None) found; trace is orphaned")
    elif len(roots) > 1:
        errors.append(f"Multiple root spans found ({len(roots)}); W3C traceparent likely dropped")

    skew_ns = int(clock_skew_tolerance_ms * 1_000_000)
    for s in spans:
        if s.parent_span_id is not None:
            parent = by_id.get(s.parent_span_id)
            if parent is None:
                errors.append(
                    f"Orphan span {s.span_id!r} ({s.stage}) references missing parent {s.parent_span_id!r}"
                )
            else:
                if s.start_ns < parent.start_ns - skew_ns:
                    errors.append(
                        f"Child span {s.stage} starts before parent {parent.stage} beyond clock-skew tolerance"
                    )
                if s.end_ns > parent.end_ns + skew_ns:
                    warnings.append(
                        f"Child span {s.stage} ends after parent {parent.stage} (async fire-and-forget or skew)"
                    )

    stages_present = [s.stage for s in spans]
    for req_stage in required_stages:
        if req_stage not in stages_present:
            errors.append(f"Missing required pipeline stage {req_stage!r} in trace chain")

    min_start = min(s.start_ns for s in spans)
    max_end = max(s.end_ns for s in spans)
    total_duration_ms = (max_end - min_start) / 1_000_000.0

    stage_durations: dict[str, float] = {}
    for s in spans:
        stage_durations[s.stage] = round(stage_durations.get(s.stage, 0.0) + s.duration_ms, 3)

    return TraceChainReport(
        trace_id=trace_id,
        valid=len(errors) == 0,
        stages_present=stages_present,
        span_count=len(spans),
        total_duration_ms=round(total_duration_ms, 3),
        stage_durations_ms=stage_durations,
        errors=errors,
        warnings=warnings,
        span_reports=span_reports,
    )


def estimate_telemetry_bandwidth(
    requests_per_second: float,
    spans_per_request: int = 5,
    sampling_ratio: float = 0.10,
    content_policy: str = "off",
    avg_prompt_chars: int = 7200,
    avg_completion_chars: int = 1200,
    base_span_bytes: int = 1150,
    compression_ratio: float = 1.0,
) -> TelemetryBandwidthBudget:
    """Compute OTLP telemetry export bandwidth (MiB/s and MB/s) and storage (GiB/day and GB/day).

    Clearly separates binary units (MiB = 2^20 B, GiB = 2^30 B) from decimal units
    (MB = 10^6 B, GB = 10^9 B).
    """
    if requests_per_second < 0:
        raise ValueError("requests_per_second must be non-negative")
    if spans_per_request <= 0:
        raise ValueError("spans_per_request must be positive")
    if not (0.0 <= sampling_ratio <= 1.0):
        raise ValueError("sampling_ratio must lie in [0, 1]")
    if content_policy not in VALID_CONTENT_POLICIES:
        raise ValueError(f"Unsupported content_policy: {content_policy!r}")
    if compression_ratio <= 0:
        raise ValueError("compression_ratio must be positive")

    # Content payload sits only on the engine span (plus partial RAG/MCP metadata)
    content_extra_bytes = 0 if content_policy == "off" else (avg_prompt_chars + avg_completion_chars)
    raw_trace_bytes = spans_per_request * base_span_bytes + content_extra_bytes
    effective_trace_bytes = int(round(raw_trace_bytes / compression_ratio))
    avg_span_bytes = int(round(effective_trace_bytes / spans_per_request))

    bytes_per_sec = requests_per_second * sampling_ratio * effective_trace_bytes
    bytes_per_day = bytes_per_sec * 86_400.0

    mib = 1024.0**2
    gib = 1024.0**3
    mb = 1_000_000.0
    gb = 1_000_000_000.0

    return TelemetryBandwidthBudget(
        requests_per_second=requests_per_second,
        spans_per_request=spans_per_request,
        sampling_ratio=sampling_ratio,
        content_policy=content_policy,
        bytes_per_span=avg_span_bytes,
        bytes_per_sampled_trace=effective_trace_bytes,
        export_mib_per_second=round(bytes_per_sec / mib, 6),
        export_mb_per_second=round(bytes_per_sec / mb, 6),
        daily_storage_gib=round(bytes_per_day / gib, 4),
        daily_storage_gb=round(bytes_per_day / gb, 4),
        monthly_30d_storage_gib=round((bytes_per_day * 30.0) / gib, 3),
    )
