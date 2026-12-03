"""Tool-call parser drift diagnostics, schema-version pinning, and Framework 6 harness.

Implements:
1. Reference wire parsers for five open-weight model-family tool-call dialects:
   ``llama_python_tag``, ``qwen_hermes``, ``deepseek_r1``, ``gemma_func``,
   and ``harmony_gpt_oss``.
2. Cross-family parser-drift matrix proving how Nilgiri Labs' parser mismatch
   leaks raw ``<tool_call>`` markup into ``message.content`` with zero parsed
   ``tool_calls``.
3. Deterministic schema-version pinning and manifest verification for Aldermoor
   Health Data GmbH's air-gapped Leipzig 8x H100 change board.
4. Framework 6 end-to-end server-side contract compliance evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from shlh.structured.reasoning_budget import audit_invoice_semantics, parse_reasoning_stream


@dataclass(frozen=True)
class ToolCallParseOutcome:
    """Result of running a configured server tool-call parser on raw model output."""

    parser_name: str
    emitted_dialect: str
    tool_calls: Tuple[Dict[str, Any], ...]
    visible_content: str
    leaked_markup_in_content: bool
    parse_error: Optional[str] = None


_PATTERNS: Dict[str, re.Pattern[str]] = {
    "qwen_hermes": re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL),
    "llama_python_tag": re.compile(r"<\|python_tag\|>\s*(\{.*?\})(?:\s*<\|eom_id\|>|\s*$)", re.DOTALL),
    "deepseek_r1": re.compile(
        r"<\|tool_call_begin\|>\s*function<\|tool_sep\|>([A-Za-z0-9_]+)\s*```json\s*(\{.*?\})\s*```\s*<\|tool_call_end\|>",
        re.DOTALL,
    ),
    "gemma_func": re.compile(r"<start_function_call>call:([A-Za-z0-9_]+)\((\{.*?\})\)<end_function_call>", re.DOTALL),
    "harmony_gpt_oss": re.compile(
        r"<\|channel\|>commentary\s+to=functions\.([A-Za-z0-9_]+)\s*<\|constrain\|>json<\|message\|>(\{.*?\})(?:<\|call\|>|\s*$)",
        re.DOTALL,
    ),
}

_MARKUP_MARKERS: Tuple[str, ...] = (
    "<tool_call>",
    "<|python_tag|>",
    "<|tool_call_begin|>",
    "<start_function_call>",
    "<|channel|>commentary",
)


def parse_tool_calls(
    raw_output: str,
    parser_name: str,
    emitted_dialect: str = "unknown",
) -> ToolCallParseOutcome:
    """Extract OpenAI-compatible ``tool_calls`` using the selected server parser.

    If ``parser_name`` does not match the model's actual chat-template emission
    dialect, the parser extracts zero calls and passes the raw tool-call tags
    straight through into ``visible_content`` — the exact silent failure mode
    observed in Nilgiri Labs' coding agent.
    """
    if parser_name not in _PATTERNS:
        raise ValueError(f"Unsupported tool-call parser: {parser_name!r}")

    # Strip <think>...</think> before tool parsing, matching vLLM/SGLang ordering
    reason_parsed = parse_reasoning_stream(raw_output)
    body = reason_parsed.content if reason_parsed.closed_reasoning else raw_output

    pat = _PATTERNS[parser_name]
    calls: List[Dict[str, Any]] = []
    parse_error: Optional[str] = None

    for match in pat.finditer(body):
        try:
            if parser_name in ("qwen_hermes", "llama_python_tag"):
                obj = json.loads(match.group(1))
                name = obj.get("name")
                args = obj.get("arguments", obj.get("parameters"))
                if not isinstance(name, str) or not isinstance(args, dict):
                    parse_error = "missing_name_or_arguments_dict"
                    continue
                calls.append({"name": name, "arguments": args})
            else:
                name = match.group(1)
                args = json.loads(match.group(2))
                if not isinstance(args, dict):
                    parse_error = "arguments_not_object"
                    continue
                calls.append({"name": name, "arguments": args})
        except (json.JSONDecodeError, ValueError) as exc:
            parse_error = f"json_decode_error:{exc.msg}"

    visible = pat.sub("", body).strip()
    leaked = any(marker in visible for marker in _MARKUP_MARKERS)
    return ToolCallParseOutcome(
        parser_name=parser_name,
        emitted_dialect=emitted_dialect,
        tool_calls=tuple(calls),
        visible_content=visible,
        leaked_markup_in_content=leaked,
        parse_error=parse_error,
    )


def sample_dialect_payloads() -> Dict[str, str]:
    """Canonical synthetic tool-call outputs for five open-weight model families."""
    return {
        "qwen_hermes": (
            '<think>Locate the diff hunk in parser.py.</think>\n'
            '<tool_call>\n{"name": "read_diff", "arguments": {"path": "src/parser.py", "max_lines": 80}}\n</tool_call>'
        ),
        "llama_python_tag": (
            '<|python_tag|>{"name": "read_diff", "parameters": {"path": "src/parser.py", "max_lines": 80}}<|eom_id|>'
        ),
        "deepseek_r1": (
            '<think>Inspect src/parser.py.</think>'
            '<|tool_call_begin|>function<|tool_sep|>read_diff\n```json\n'
            '{"path": "src/parser.py", "max_lines": 80}\n```<|tool_call_end|>'
        ),
        "gemma_func": (
            '<start_function_call>call:read_diff({"path": "src/parser.py", "max_lines": 80})<end_function_call>'
        ),
        "harmony_gpt_oss": (
            '<|channel|>commentary to=functions.read_diff<|constrain|>json<|message|>'
            '{"path": "src/parser.py", "max_lines": 80}<|call|>'
        ),
    }


def run_parser_drift_matrix() -> Dict[str, Any]:
    """Evaluate all 5x5 (model dialect x server parser) pairs.

    Returns exact counts of matched parses, silent-leak mismatches (zero tool
    calls extracted + raw control markup leaked into visible text), and the
    detailed Nilgiri Labs incident reproduction (``qwen_hermes`` model served
    behind ``llama_python_tag`` parser).
    """
    payloads = sample_dialect_payloads()
    parsers = list(payloads.keys())
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    matched_ok = 0
    mismatched_leaks = 0
    total_pairs = 0

    for dialect, raw in payloads.items():
        matrix[dialect] = {}
        for parser in parsers:
            outcome = parse_tool_calls(raw, parser_name=parser, emitted_dialect=dialect)
            total_pairs += 1
            if dialect == parser and len(outcome.tool_calls) == 1 and not outcome.leaked_markup_in_content:
                matched_ok += 1
            if dialect != parser and len(outcome.tool_calls) == 0 and outcome.leaked_markup_in_content:
                mismatched_leaks += 1
            matrix[dialect][parser] = {
                "extracted_count": len(outcome.tool_calls),
                "leaked_markup": outcome.leaked_markup_in_content,
                "parse_error": outcome.parse_error,
            }

    nilgiri_broken = parse_tool_calls(
        payloads["qwen_hermes"],
        parser_name="llama_python_tag",
        emitted_dialect="qwen_hermes",
    )
    nilgiri_fixed = parse_tool_calls(
        payloads["qwen_hermes"],
        parser_name="qwen_hermes",
        emitted_dialect="qwen_hermes",
    )
    return {
        "total_pairs": total_pairs,
        "diagonal_matched_ok": matched_ok,
        "off_diagonal_silent_leaks": mismatched_leaks,
        "nilgiri_incident_broken": {
            "parser": nilgiri_broken.parser_name,
            "emitted_dialect": nilgiri_broken.emitted_dialect,
            "extracted_calls": len(nilgiri_broken.tool_calls),
            "leaked_markup": nilgiri_broken.leaked_markup_in_content,
        },
        "nilgiri_incident_fixed": {
            "parser": nilgiri_fixed.parser_name,
            "emitted_dialect": nilgiri_fixed.emitted_dialect,
            "extracted_calls": len(nilgiri_fixed.tool_calls),
            "leaked_markup": nilgiri_fixed.leaked_markup_in_content,
            "first_call_name": nilgiri_fixed.tool_calls[0]["name"],
        },
        "matrix": matrix,
    }


def _sha256_canonical(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PinnedSchemaManifest:
    """Aldermoor-style deterministic contract pin bundling schema, compiler, and tokeniser."""

    schema_id: str
    schema_version: str
    grammar_backend: str
    grammar_backend_version: str
    tokenizer_sha256: str
    chat_template_sha256: str
    schema_sha256: str
    manifest_sha256: str


def build_pinned_schema_manifest(
    schema_obj: Mapping[str, Any],
    schema_id: str,
    schema_version: str,
    grammar_backend: str,
    grammar_backend_version: str,
    tokenizer_sha256: str,
    chat_template_sha256: str,
) -> PinnedSchemaManifest:
    """Create a canonical cryptographic pin for server-side structured output contracts."""
    schema_digest = _sha256_canonical(schema_obj)
    envelope = {
        "schema_id": schema_id,
        "schema_version": schema_version,
        "grammar_backend": grammar_backend,
        "grammar_backend_version": grammar_backend_version,
        "tokenizer_sha256": tokenizer_sha256,
        "chat_template_sha256": chat_template_sha256,
        "schema_sha256": schema_digest,
    }
    manifest_digest = _sha256_canonical(envelope)
    return PinnedSchemaManifest(
        schema_id=schema_id,
        schema_version=schema_version,
        grammar_backend=grammar_backend,
        grammar_backend_version=grammar_backend_version,
        tokenizer_sha256=tokenizer_sha256,
        chat_template_sha256=chat_template_sha256,
        schema_sha256=schema_digest,
        manifest_sha256=manifest_digest,
    )


def verify_pinned_schema_manifest(
    expected: PinnedSchemaManifest,
    live_schema_obj: Mapping[str, Any],
    live_grammar_backend: str,
    live_grammar_backend_version: str,
    live_tokenizer_sha256: str,
    live_chat_template_sha256: str,
) -> Tuple[bool, Tuple[str, ...]]:
    """Verify a live server runtime against Aldermoor's approved manifest pin."""
    drifts: List[str] = []
    live_schema_sha = _sha256_canonical(live_schema_obj)
    if live_schema_sha != expected.schema_sha256:
        drifts.append("schema_digest_mismatch")
    if live_grammar_backend != expected.grammar_backend:
        drifts.append(f"backend_mismatch:{live_grammar_backend}!={expected.grammar_backend}")
    if live_grammar_backend_version != expected.grammar_backend_version:
        drifts.append(
            f"backend_version_mismatch:{live_grammar_backend_version}!={expected.grammar_backend_version}"
        )
    if live_tokenizer_sha256 != expected.tokenizer_sha256:
        drifts.append("tokenizer_digest_mismatch")
    if live_chat_template_sha256 != expected.chat_template_sha256:
        drifts.append("chat_template_digest_mismatch")
    return (len(drifts) == 0), tuple(drifts)


@dataclass(frozen=True)
class ContractComplianceReport:
    """Framework 6 server-side contract compliance result for a single response."""

    reasoning_closed: bool
    syntax_valid_json: bool
    semantic_valid: bool
    manifest_verified: bool
    admitted: bool
    rejection_reasons: Tuple[str, ...]


def evaluate_framework6_contract(
    raw_output: str,
    hit_max_tokens: bool,
    expected_manifest: PinnedSchemaManifest,
    live_schema_obj: Mapping[str, Any],
    live_grammar_backend: str,
    live_grammar_backend_version: str,
    live_tokenizer_sha256: str,
    live_chat_template_sha256: str,
) -> ContractComplianceReport:
    """Enforce all four Framework 6 server-to-client admission gates.

    A structured extraction response is admitted into downstream accounting or
    clinical systems only if:
    1. The pinned schema/compiler/tokeniser manifest matches identically.
    2. Reasoning closed cleanly (no silent ``max_tokens`` truncation).
    3. The visible payload parses as a valid JSON object.
    4. Domain semantic invariants pass (GSTIN, arithmetic, tax slab).
    """
    reasons: List[str] = []
    pin_ok, pin_drifts = verify_pinned_schema_manifest(
        expected=expected_manifest,
        live_schema_obj=live_schema_obj,
        live_grammar_backend=live_grammar_backend,
        live_grammar_backend_version=live_grammar_backend_version,
        live_tokenizer_sha256=live_tokenizer_sha256,
        live_chat_template_sha256=live_chat_template_sha256,
    )
    if not pin_ok:
        reasons.extend(pin_drifts)

    parsed = parse_reasoning_stream(raw_output, hit_max_tokens=hit_max_tokens)
    if parsed.truncated_before_json:
        reasons.append("truncated_before_json")
    if not parsed.valid_json_payload or parsed.parsed_payload is None:
        reasons.append("invalid_json_syntax")
        return ContractComplianceReport(
            reasoning_closed=parsed.closed_reasoning,
            syntax_valid_json=False,
            semantic_valid=False,
            manifest_verified=pin_ok,
            admitted=False,
            rejection_reasons=tuple(reasons),
        )

    sem = audit_invoice_semantics(parsed.parsed_payload)
    if not sem.semantically_valid:
        reasons.extend(sem.violations)

    admitted = len(reasons) == 0
    return ContractComplianceReport(
        reasoning_closed=parsed.closed_reasoning,
        syntax_valid_json=True,
        semantic_valid=sem.semantically_valid,
        manifest_verified=pin_ok,
        admitted=admitted,
        rejection_reasons=tuple(reasons),
    )
