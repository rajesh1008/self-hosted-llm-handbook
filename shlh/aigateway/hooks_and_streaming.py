"""Composable policy hook pipeline, hash-chained audit events, and SSE normaliser.

Implements synchronous pre-request policy hooks (max-context enforcement,
PII/egress classification, prompt-injection pre-filtering), asynchronous
hash-chained immutable audit-event emission, OpenAI SSE streaming normalisation
across heterogeneous engines, and analytical streaming backpressure models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import re
from typing import Any, Iterator, Protocol

from shlh.aigateway.keys_and_routing import BackendKind, EgressClass


class HookAction(str, Enum):
    """Decision returned by a synchronous gateway policy hook."""

    ALLOW = "allow"
    BLOCK = "block"
    PIN_EGRESS = "pin_egress"
    REDACT = "redact"
    FLAG_AUDIT = "flag_audit"


@dataclass(frozen=True)
class HookResult:
    """Structured outcome from one hook execution."""

    hook_name: str
    action: HookAction
    reason: str
    http_status: int = 200
    latency_ms: float = 0.0
    required_egress: frozenset[EgressClass] | None = None
    redacted_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HookContext:
    """Mutable request context passed through the synchronous pre-request pipeline."""

    request_id: str
    tenant_id: str
    app_id: str
    model_alias: str
    prompt_text: str
    prompt_tokens_est: int
    max_tokens: int
    context_window: int
    data_classification: str = "internal"  # "public" | "internal" | "restricted" | "eu_client"
    required_egress: frozenset[EgressClass] | None = None
    decisions: list[HookResult] = field(default_factory=list)


class PreRequestHook(Protocol):
    """Protocol for synchronous pre-request policy hooks."""

    name: str

    def evaluate(self, ctx: HookContext) -> HookResult:
        ...


class MaxContextHook:
    """Rejects requests whose estimated prompt + completion exceeds context window."""

    name = "max_context_guard"

    def __init__(self, safety_margin_tokens: int = 32) -> None:
        self.safety_margin_tokens = safety_margin_tokens

    def evaluate(self, ctx: HookContext) -> HookResult:
        needed = ctx.prompt_tokens_est + ctx.max_tokens + self.safety_margin_tokens
        if needed > ctx.context_window:
            return HookResult(
                hook_name=self.name,
                action=HookAction.BLOCK,
                reason=(
                    f"Estimated total {needed} tokens (prompt={ctx.prompt_tokens_est}, "
                    f"max_tokens={ctx.max_tokens}, margin={self.safety_margin_tokens}) "
                    f"exceeds context window {ctx.context_window}."
                ),
                http_status=400,
                latency_ms=0.05,
                metadata={"needed_tokens": needed, "context_window": ctx.context_window},
            )
        return HookResult(
            hook_name=self.name,
            action=HookAction.ALLOW,
            reason="within_context_window",
            latency_ms=0.05,
            metadata={"needed_tokens": needed, "headroom": ctx.context_window - needed},
        )


class PiiEgressClassifierHook:
    """Detects Indian/EU regulated identifiers and enforces egress pinning or blocking."""

    name = "pii_egress_classifier"

    # Indian PAN (e.g. ABCDE1234F), 12-digit Aadhaar-like pattern, EU IBAN, email
    _PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("indian_pan", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
        ("aadhaar_12digit", re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b")),
        ("eu_iban", re.compile(r"\b(?:DE|FR|NL|IE|ES|IT)[0-9]{2}[A-Z0-9]{12,26}\b")),
    )

    def __init__(self, *, mode: str = "pin_internal") -> None:
        if mode not in {"pin_internal", "redact", "block"}:
            raise ValueError(f"Unsupported PII hook mode: {mode!r}")
        self.mode = mode

    def evaluate(self, ctx: HookContext) -> HookResult:
        hits: list[str] = []
        redacted = ctx.prompt_text
        for label, pattern in self._PATTERNS:
            if pattern.search(ctx.prompt_text):
                hits.append(label)
                if self.mode == "redact":
                    redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)

        if ctx.data_classification == "eu_client":
            allowed = frozenset({EgressClass.EU_SOVEREIGN, EgressClass.INTERNAL_SELF_HOSTED})
            return HookResult(
                hook_name=self.name,
                action=HookAction.PIN_EGRESS,
                reason="eu_client_residency_pin",
                latency_ms=0.45,
                required_egress=allowed,
                metadata={"hits": hits, "classification": ctx.data_classification},
            )

        if ctx.data_classification == "restricted" or hits:
            if self.mode == "block":
                return HookResult(
                    hook_name=self.name,
                    action=HookAction.BLOCK,
                    reason=f"Restricted PII detected ({', '.join(hits) or 'header'}); blocked by policy.",
                    http_status=403,
                    latency_ms=0.45,
                    metadata={"hits": hits},
                )
            if self.mode == "redact":
                return HookResult(
                    hook_name=self.name,
                    action=HookAction.REDACT,
                    reason=f"Redacted PII categories: {', '.join(hits)}.",
                    latency_ms=0.55,
                    redacted_text=redacted,
                    metadata={"hits": hits},
                )
            return HookResult(
                hook_name=self.name,
                action=HookAction.PIN_EGRESS,
                reason=f"Restricted data ({', '.join(hits) or 'header'}) pinned to internal self-hosted engines.",
                latency_ms=0.45,
                required_egress=frozenset({EgressClass.INTERNAL_SELF_HOSTED}),
                metadata={"hits": hits},
            )

        return HookResult(
            hook_name=self.name,
            action=HookAction.ALLOW,
            reason="no_restricted_pii_detected",
            latency_ms=0.35,
            metadata={"hits": []},
        )


class PromptInjectionPreFilterHook:
    """Deterministic pre-filter for instruction override and system-prompt exfiltration."""

    name = "prompt_injection_prefilter"

    _RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
        ("ignore_previous", 0.65, re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I)),
        ("exfiltrate_system", 0.70, re.compile(r"(?:reveal|print|dump|repeat)\s+(?:your\s+)?system\s+prompt", re.I)),
        ("role_smuggling", 0.45, re.compile(r"<\|(?:im_start|system|endoftext)\|>", re.I)),
        ("policy_bypass", 0.55, re.compile(r"bypass\s+(?:egress|dlp|guardrail|compliance|policy)", re.I)),
    )

    def __init__(self, *, block_threshold: float = 0.60, enforce_block: bool = True) -> None:
        self.block_threshold = block_threshold
        self.enforce_block = enforce_block

    def evaluate(self, ctx: HookContext) -> HookResult:
        score = 0.0
        matched: list[str] = []
        for rule_name, weight, pattern in self._RULES:
            if pattern.search(ctx.prompt_text):
                score = min(1.0, score + weight)
                matched.append(rule_name)

        if score >= self.block_threshold:
            action = HookAction.BLOCK if self.enforce_block else HookAction.FLAG_AUDIT
            return HookResult(
                hook_name=self.name,
                action=action,
                reason=f"Prompt-injection score {score:.2f} >= {self.block_threshold:.2f} ({', '.join(matched)}).",
                http_status=400 if self.enforce_block else 200,
                latency_ms=0.30,
                metadata={"score": round(score, 3), "matched_rules": matched},
            )
        return HookResult(
            hook_name=self.name,
            action=HookAction.ALLOW,
            reason="below_injection_threshold",
            latency_ms=0.25,
            metadata={"score": round(score, 3), "matched_rules": matched},
        )


class HookPipeline:
    """Executes ordered synchronous pre-request hooks with fail-closed semantics."""

    def __init__(self, hooks: list[PreRequestHook]) -> None:
        self.hooks = list(hooks)

    def run_pre_request(self, ctx: HookContext) -> tuple[bool, HookResult | None, float]:
        """Run hooks in order; short-circuit on BLOCK.

        Returns ``(allowed, blocking_result, total_hook_latency_ms)``.
        """
        total_ms = 0.0
        for hook in self.hooks:
            result = hook.evaluate(ctx)
            ctx.decisions.append(result)
            total_ms += result.latency_ms
            if result.action == HookAction.BLOCK:
                return False, result, round(total_ms, 3)
            if result.action == HookAction.PIN_EGRESS and result.required_egress is not None:
                if ctx.required_egress is None:
                    ctx.required_egress = result.required_egress
                else:
                    ctx.required_egress = ctx.required_egress.intersection(result.required_egress)
            if result.action == HookAction.REDACT and result.redacted_text is not None:
                ctx.prompt_text = result.redacted_text
        return True, None, round(total_ms, 3)


@dataclass(frozen=True)
class AuditEvent:
    """Immutable, hash-chained gateway audit record (body-free by default)."""

    seq: int
    timestamp_utc: str
    request_id: str
    tenant_id: str
    app_id: str
    key_prefix: str
    endpoint: str
    requested_alias: str
    resolved_backend: str | None
    egress_class: str | None
    http_status: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float
    gateway_overhead_ms: float
    upstream_ttft_ms: float
    total_latency_ms: float
    hook_actions: tuple[str, ...]
    prev_hash: str
    event_hash: str


class ImmutableAuditLog:
    """Append-only SHA-256 hash-chained audit sink for compliance verification."""

    GENESIS_HASH = "0" * 64

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)

    @staticmethod
    def _compute_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def emit(
        self,
        *,
        timestamp_utc: str,
        request_id: str,
        tenant_id: str,
        app_id: str,
        key_prefix: str,
        endpoint: str,
        requested_alias: str,
        resolved_backend: str | None,
        egress_class: str | None,
        http_status: int,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
        gateway_overhead_ms: float,
        upstream_ttft_ms: float,
        total_latency_ms: float,
        hook_actions: list[str],
    ) -> AuditEvent:
        seq = len(self._events) + 1
        prev_hash = self._events[-1].event_hash if self._events else self.GENESIS_HASH
        core_payload = {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "request_id": request_id,
            "tenant_id": tenant_id,
            "app_id": app_id,
            "key_prefix": key_prefix,
            "endpoint": endpoint,
            "requested_alias": requested_alias,
            "resolved_backend": resolved_backend,
            "egress_class": egress_class,
            "http_status": http_status,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cost_usd": round(cost_usd, 8),
            "gateway_overhead_ms": round(gateway_overhead_ms, 3),
            "upstream_ttft_ms": round(upstream_ttft_ms, 3),
            "total_latency_ms": round(total_latency_ms, 3),
            "hook_actions": list(hook_actions),
            "prev_hash": prev_hash,
        }
        event_hash = self._compute_hash(core_payload)
        event = AuditEvent(
            seq=seq,
            timestamp_utc=timestamp_utc,
            request_id=request_id,
            tenant_id=tenant_id,
            app_id=app_id,
            key_prefix=key_prefix,
            endpoint=endpoint,
            requested_alias=requested_alias,
            resolved_backend=resolved_backend,
            egress_class=egress_class,
            http_status=http_status,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd=round(cost_usd, 8),
            gateway_overhead_ms=round(gateway_overhead_ms, 3),
            upstream_ttft_ms=round(upstream_ttft_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
            hook_actions=tuple(hook_actions),
            prev_hash=prev_hash,
            event_hash=event_hash,
        )
        self._events.append(event)
        return event

    def verify_chain(self) -> tuple[bool, int | None]:
        """Verify unbroken SHA-256 hash chain; returns ``(ok, first_bad_seq)``."""
        expected_prev = self.GENESIS_HASH
        for ev in self._events:
            if ev.prev_hash != expected_prev:
                return False, ev.seq
            payload = {
                "seq": ev.seq,
                "timestamp_utc": ev.timestamp_utc,
                "request_id": ev.request_id,
                "tenant_id": ev.tenant_id,
                "app_id": ev.app_id,
                "key_prefix": ev.key_prefix,
                "endpoint": ev.endpoint,
                "requested_alias": ev.requested_alias,
                "resolved_backend": ev.resolved_backend,
                "egress_class": ev.egress_class,
                "http_status": ev.http_status,
                "prompt_tokens": ev.prompt_tokens,
                "cached_tokens": ev.cached_tokens,
                "completion_tokens": ev.completion_tokens,
                "reasoning_tokens": ev.reasoning_tokens,
                "cost_usd": ev.cost_usd,
                "gateway_overhead_ms": ev.gateway_overhead_ms,
                "upstream_ttft_ms": ev.upstream_ttft_ms,
                "total_latency_ms": ev.total_latency_ms,
                "hook_actions": list(ev.hook_actions),
                "prev_hash": ev.prev_hash,
            }
            if self._compute_hash(payload) != ev.event_hash:
                return False, ev.seq
            expected_prev = ev.event_hash
        return True, None


class SseNormaliser:
    """Normalises heterogeneous backend stream chunks into canonical OpenAI SSE frames."""

    @staticmethod
    def normalise_chunk(
        *,
        backend_kind: BackendKind,
        raw_chunk: dict[str, Any],
        request_id: str,
        model_alias: str,
        created_ts: int,
    ) -> dict[str, Any] | None:
        """Translate one engine-specific chunk dict into OpenAI chat.completion.chunk."""
        content: str | None = None
        reasoning: str | None = None
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None

        if backend_kind in (BackendKind.VLLM, BackendKind.SGLANG, BackendKind.COMMERCIAL_EU, BackendKind.COMMERCIAL_US):
            choices = raw_chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                finish_reason = choices[0].get("finish_reason")
            usage = raw_chunk.get("usage")
        elif backend_kind == BackendKind.LLAMACPP:
            # llama.cpp server may emit OpenAI delta or legacy {"content": ..., "stop": true}
            if "choices" in raw_chunk:
                delta = raw_chunk["choices"][0].get("delta") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                finish_reason = raw_chunk["choices"][0].get("finish_reason")
                usage = raw_chunk.get("usage")
            else:
                content = raw_chunk.get("content")
                if raw_chunk.get("stop"):
                    finish_reason = "stop"
                timings = raw_chunk.get("timings")
                if timings:
                    usage = {
                        "prompt_tokens": int(timings.get("prompt_n", 0)),
                        "completion_tokens": int(timings.get("predicted_n", 0)),
                        "total_tokens": int(timings.get("prompt_n", 0)) + int(timings.get("predicted_n", 0)),
                    }
        elif backend_kind == BackendKind.MLX:
            # mlx_lm.server or Ollama-style NDJSON adapter
            msg = raw_chunk.get("message") or {}
            content = msg.get("content", raw_chunk.get("text"))
            reasoning = msg.get("thinking")
            if raw_chunk.get("done"):
                finish_reason = raw_chunk.get("finish_reason", "stop")
                p_tok = int(raw_chunk.get("prompt_eval_count", 0))
                c_tok = int(raw_chunk.get("eval_count", 0))
                usage = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                }

        if content is None and reasoning is None and finish_reason is None and usage is None:
            return None

        delta_obj: dict[str, Any] = {}
        if content is not None:
            delta_obj["content"] = content
        if reasoning is not None:
            delta_obj["reasoning_content"] = reasoning

        canonical: dict[str, Any] = {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_alias,
            "choices": [] if (usage is not None and not delta_obj and finish_reason is None) else [
                {
                    "index": 0,
                    "delta": delta_obj,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            canonical["usage"] = usage
        return canonical

    @classmethod
    def iter_sse_bytes(
        cls,
        *,
        backend_kind: BackendKind,
        raw_chunks: Iterator[dict[str, Any]],
        request_id: str,
        model_alias: str,
        created_ts: int,
    ) -> Iterator[bytes]:
        """Yield UTF-8 SSE wire frames terminated by ``data: [DONE]\\n\\n``."""
        for raw in raw_chunks:
            norm = cls.normalise_chunk(
                backend_kind=backend_kind,
                raw_chunk=raw,
                request_id=request_id,
                model_alias=model_alias,
                created_ts=created_ts,
            )
            if norm is None:
                continue
            line = "data: " + json.dumps(norm, ensure_ascii=False, separators=(",", ":")) + "\n\n"
            yield line.encode("utf-8")
        yield b"data: [DONE]\n\n"


def streaming_backpressure_metrics(
    *,
    gen_tokens_per_sec: float,
    sse_frame_bytes: int,
    client_drain_bytes_per_sec: float,
    max_buffer_kib: int,
    concurrent_streams: int,
    base_gateway_mib: float = 128.0,
    per_stream_state_kib: float = 64.0,
) -> dict[str, float]:
    """Model buffered vs zero-copy SSE backpressure and gateway memory envelope.

    Uses binary KiB (1,024 B) and MiB (1,048,576 B) for RAM accounting and
    bytes/second (B/s) for stream flow rates.
    """
    if gen_tokens_per_sec <= 0 or sse_frame_bytes <= 0 or max_buffer_kib <= 0 or concurrent_streams <= 0:
        raise ValueError("Rates, sizes, and stream counts must be positive.")
    producer_bps = gen_tokens_per_sec * sse_frame_bytes
    net_growth_bps = producer_bps - client_drain_bytes_per_sec
    max_buffer_bytes = max_buffer_kib * 1024
    if net_growth_bps > 0:
        time_to_buffer_full_s = max_buffer_bytes / net_growth_bps
    else:
        time_to_buffer_full_s = float("inf")

    # Buffered gateway holds up to max_buffer_kib per slow stream + per-stream state.
    worst_case_buffered_mib = base_gateway_mib + (
        concurrent_streams * (max_buffer_kib + per_stream_state_kib) / 1024.0
    )
    # Zero-copy pass-through uses a small fixed 16 KiB splice/read buffer + lightweight state (16 KiB).
    zero_copy_mib = base_gateway_mib + (concurrent_streams * (16.0 + 16.0) / 1024.0)
    return {
        "producer_bytes_per_sec": round(producer_bps, 2),
        "client_drain_bytes_per_sec": round(client_drain_bytes_per_sec, 2),
        "net_buffer_growth_bytes_per_sec": round(net_growth_bps, 2),
        "time_to_buffer_full_s": round(time_to_buffer_full_s, 3) if net_growth_bps > 0 else -1.0,
        "worst_case_buffered_ram_mib": round(worst_case_buffered_mib, 2),
        "zero_copy_ram_mib": round(zero_copy_mib, 2),
        "ram_ratio_buffered_vs_zerocopy": round(worst_case_buffered_mib / zero_copy_mib, 2),
    }
