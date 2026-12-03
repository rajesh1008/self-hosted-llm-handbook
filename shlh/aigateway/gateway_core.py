"""Runnable in-memory & ASGI-compatible AI gateway core + Saffron Ledger topology.

Combines virtual keys, alias/weighted routing, dual RPM+TPM rate limiting with
post-hoc reconciliation, hard per-tenant budgets, synchronous policy hooks,
hash-chained audit logging, OpenAI-compatible endpoints (/v1/models,
/v1/chat/completions, /v1/embeddings, /v1/responses), gateway comparison models,
and the Saffron Ledger / Nilgiri Labs / Aldermoor reference deployments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Awaitable, Callable, Iterator

from shlh.aigateway.hooks_and_streaming import (
    HookContext,
    HookPipeline,
    ImmutableAuditLog,
    MaxContextHook,
    PiiEgressClassifierHook,
    PromptInjectionPreFilterHook,
    SseNormaliser,
)
from shlh.aigateway.keys_and_routing import (
    AliasRouter,
    BackendKind,
    EgressClass,
    KeyStore,
    ModelAliasRoute,
    PricingModel,
    RouteTarget,
    RoutingError,
    ShadowTarget,
    VirtualKey,
    normalise_upstream_error,
)
from shlh.aigateway.ratelimit_and_budget import BudgetLedger, MultiDimRateLimiter


@dataclass
class SimulatedBackendOutcome:
    """Deterministic response returned by an in-memory simulated engine."""

    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    text_pieces: tuple[str, ...]
    reasoning_pieces: tuple[str, ...] = ()
    upstream_ttft_ms: float = 42.0
    decode_ms: float = 180.0
    error_status: int | None = None
    error_message: str | None = None
    embedding_dim: int = 1024


class SimulatedEngineRegistry:
    """In-memory backend simulator supporting vLLM, SGLang, llama.cpp, MLX, and commercial APIs."""

    def __init__(self) -> None:
        self.injected_errors: dict[str, tuple[int, str]] = {}
        self.call_log: list[dict[str, Any]] = []
        self.shadow_log: list[dict[str, Any]] = []

    def inject_error(self, backend_id: str, status: int, message: str) -> None:
        self.injected_errors[backend_id] = (status, message)

    def clear_error(self, backend_id: str) -> None:
        self.injected_errors.pop(backend_id, None)

    def invoke(
        self,
        target: RouteTarget,
        *,
        prompt_text: str,
        max_tokens: int,
        is_shadow: bool = False,
        is_embedding: bool = False,
    ) -> SimulatedBackendOutcome:
        entry = {
            "backend_id": target.backend_id,
            "backend_kind": target.backend_kind.value,
            "upstream_model": target.upstream_model,
            "egress_class": target.egress_class.value,
            "is_shadow": is_shadow,
            "is_embedding": is_embedding,
        }
        if is_shadow:
            self.shadow_log.append(entry)
        else:
            self.call_log.append(entry)

        if target.backend_id in self.injected_errors:
            status, msg = self.injected_errors[target.backend_id]
            return SimulatedBackendOutcome(
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                text_pieces=(),
                error_status=status,
                error_message=msg,
            )

        # Deterministic token counts derived from text length (~4 chars/token)
        prompt_tokens = max(12, math.ceil(len(prompt_text) / 4.0))
        cached_tokens = int(prompt_tokens * 0.5) if prompt_tokens >= 64 else 0
        if is_embedding:
            return SimulatedBackendOutcome(
                prompt_tokens=prompt_tokens,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                text_pieces=(),
                upstream_ttft_ms=11.0,
                decode_ms=4.0,
                embedding_dim=1024,
            )

        actual_completion = min(max_tokens, max(24, min(180, max_tokens // 3)))
        reasoning_tokens = 32 if target.backend_kind in (BackendKind.SGLANG, BackendKind.VLLM) and max_tokens >= 256 else 0
        pieces = (
            f"[{target.backend_id}] ",
            "Processed request ",
            f"via {target.upstream_model}.",
        )
        reasoning_pieces = ("Checking policy constraints. ",) if reasoning_tokens > 0 else ()
        ttft_map = {
            BackendKind.VLLM: 38.0,
            BackendKind.SGLANG: 34.0,
            BackendKind.LLAMACPP: 55.0,
            BackendKind.MLX: 48.0,
            BackendKind.COMMERCIAL_EU: 165.0,
            BackendKind.COMMERCIAL_US: 195.0,
        }
        return SimulatedBackendOutcome(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=actual_completion,
            reasoning_tokens=reasoning_tokens,
            text_pieces=pieces,
            reasoning_pieces=reasoning_pieces,
            upstream_ttft_ms=ttft_map[target.backend_kind],
            decode_ms=round(actual_completion * 4.5, 2),
        )

    @staticmethod
    def to_raw_stream_chunks(target: RouteTarget, outcome: SimulatedBackendOutcome) -> Iterator[dict[str, Any]]:
        """Emit engine-native streaming chunks to exercise SseNormaliser."""
        if target.backend_kind in (
            BackendKind.VLLM,
            BackendKind.SGLANG,
            BackendKind.COMMERCIAL_EU,
            BackendKind.COMMERCIAL_US,
        ):
            for r in outcome.reasoning_pieces:
                yield {"choices": [{"delta": {"reasoning_content": r}, "finish_reason": None}]}
            for p in outcome.text_pieces:
                yield {"choices": [{"delta": {"content": p}, "finish_reason": None}]}
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            yield {
                "choices": [],
                "usage": {
                    "prompt_tokens": outcome.prompt_tokens,
                    "completion_tokens": outcome.completion_tokens + outcome.reasoning_tokens,
                    "total_tokens": outcome.prompt_tokens + outcome.completion_tokens + outcome.reasoning_tokens,
                    "prompt_tokens_details": {"cached_tokens": outcome.cached_tokens},
                },
            }
        elif target.backend_kind == BackendKind.LLAMACPP:
            for p in outcome.text_pieces:
                yield {"content": p, "stop": False}
            yield {
                "content": "",
                "stop": True,
                "timings": {
                    "prompt_n": outcome.prompt_tokens,
                    "predicted_n": outcome.completion_tokens,
                },
            }
        else:  # MLX / Ollama NDJSON style
            for p in outcome.text_pieces:
                yield {"message": {"content": p}, "done": False}
            yield {
                "message": {"content": ""},
                "done": True,
                "finish_reason": "stop",
                "prompt_eval_count": outcome.prompt_tokens,
                "eval_count": outcome.completion_tokens,
            }


@dataclass
class GatewayResponse:
    """Unified HTTP response produced by AIGateway."""

    status_code: int
    headers: dict[str, str]
    body: dict[str, Any] | None = None
    sse_frames: tuple[bytes, ...] = ()


class AIGateway:
    """Complete in-memory and ASGI-compatible OpenAI façade AI gateway."""

    def __init__(
        self,
        *,
        key_store: KeyStore,
        router: AliasRouter,
        rate_limiter: MultiDimRateLimiter,
        budget_ledger: BudgetLedger,
        hook_pipeline: HookPipeline,
        audit_log: ImmutableAuditLog,
        backends: SimulatedEngineRegistry,
        base_proxy_overhead_ms: float = 1.8,
    ) -> None:
        self.key_store = key_store
        self.router = router
        self.rate_limiter = rate_limiter
        self.budget_ledger = budget_ledger
        self.hook_pipeline = hook_pipeline
        self.audit_log = audit_log
        self.backends = backends
        self.base_proxy_overhead_ms = base_proxy_overhead_ms
        self._req_seq = 0
        self.unhealthy_backends: set[str] = set()

    def _next_request_id(self) -> str:
        self._req_seq += 1
        return f"gwreq-{self._req_seq:06d}"

    @staticmethod
    def _error_response(
        status: int,
        err_type: str,
        code: str,
        message: str,
        request_id: str,
        extra_headers: dict[str, str] | None = None,
    ) -> GatewayResponse:
        headers = {"Content-Type": "application/json", "X-Gateway-Request-Id": request_id}
        if extra_headers:
            headers.update(extra_headers)
        return GatewayResponse(
            status_code=status,
            headers=headers,
            body={
                "error": {
                    "message": message,
                    "type": err_type,
                    "param": None,
                    "code": code,
                    "gateway_request_id": request_id,
                }
            },
        )

    @staticmethod
    def _extract_prompt_text(endpoint: str, payload: dict[str, Any]) -> str:
        if endpoint == "/v1/chat/completions":
            messages = payload.get("messages") or []
            return "\n".join(str(m.get("content", "")) for m in messages)
        if endpoint == "/v1/embeddings":
            inp = payload.get("input", "")
            if isinstance(inp, list):
                return "\n".join(str(x) for x in inp)
            return str(inp)
        if endpoint == "/v1/responses":
            parts: list[str] = []
            if payload.get("instructions"):
                parts.append(str(payload["instructions"]))
            inp = payload.get("input", "")
            if isinstance(inp, list):
                for item in inp:
                    if isinstance(item, dict):
                        parts.append(str(item.get("content", "")))
                    else:
                        parts.append(str(item))
            else:
                parts.append(str(inp))
            return "\n".join(parts)
        return ""

    def handle_request(
        self,
        *,
        method: str,
        path: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None = None,
        now: float = 1764720000.0,
        timestamp_utc: str = "2026-12-03T10:00:00Z",
    ) -> GatewayResponse:
        """Process one API request through auth, hooks, routing, rate limits, budget, and audit."""
        req_id = self._next_request_id()
        lower_headers = {k.lower(): v for k, v in headers.items()}
        key, auth_err = self.key_store.authenticate(lower_headers.get("authorization"), now=now)
        if key is None:
            return self._error_response(
                401,
                "authentication_error",
                auth_err or "invalid_api_key",
                f"Authentication failed ({auth_err}).",
                req_id,
            )

        if method.upper() == "GET" and path == "/v1/models":
            return GatewayResponse(
                status_code=200,
                headers={"Content-Type": "application/json", "X-Gateway-Request-Id": req_id},
                body={"object": "list", "data": self.router.list_aliases_for_key(key)},
            )

        if method.upper() != "POST" or path not in {"/v1/chat/completions", "/v1/embeddings", "/v1/responses"}:
            return self._error_response(404, "invalid_request_error", "not_found", f"Unknown route {method} {path}.", req_id)

        body = payload or {}
        requested_alias = str(body.get("model", "")).strip()
        if not requested_alias:
            return self._error_response(400, "invalid_request_error", "missing_model", "Field 'model' is required.", req_id)

        is_embedding = path == "/v1/embeddings"
        is_stream = bool(body.get("stream", False)) and not is_embedding
        max_tokens = 0 if is_embedding else int(
            body.get("max_completion_tokens") or body.get("max_output_tokens") or body.get("max_tokens") or 256
        )
        prompt_text = self._extract_prompt_text(path, body)
        prompt_tokens_est = max(12, math.ceil(len(prompt_text) / 4.0))
        data_classification = lower_headers.get("x-data-classification", "internal").lower()
        routing_seed = lower_headers.get("x-routing-key", f"{key.tenant_id}:{req_id}")

        # Initial route probe (for context window) before hooks, then re-resolve if hooks pin egress.
        try:
            probe_decision = self.router.resolve(
                requested_alias,
                key,
                routing_seed,
                require_embeddings=is_embedding,
                unhealthy_backends=self.unhealthy_backends,
            )
        except RoutingError as exc:
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=None,
                egress_class=None,
                http_status=exc.http_status,
                prompt_tokens=prompt_tokens_est,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=self.base_proxy_overhead_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=self.base_proxy_overhead_ms,
                hook_actions=[f"route_error:{exc.code}"],
            )
            return self._error_response(exc.http_status, "policy_error", exc.code, exc.message, req_id)

        # Synchronous pre-request hooks
        hook_ctx = HookContext(
            request_id=req_id,
            tenant_id=key.tenant_id,
            app_id=key.app_id,
            model_alias=probe_decision.effective_alias,
            prompt_text=prompt_text,
            prompt_tokens_est=prompt_tokens_est,
            max_tokens=max_tokens,
            context_window=probe_decision.primary.context_window,
            data_classification=data_classification,
        )
        allowed, block_res, hook_ms = self.hook_pipeline.run_pre_request(hook_ctx)
        hook_actions = [f"{d.hook_name}:{d.action.value}" for d in hook_ctx.decisions]
        if not allowed and block_res is not None:
            gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=None,
                egress_class=None,
                http_status=block_res.http_status,
                prompt_tokens=prompt_tokens_est,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=gw_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=gw_ms,
                hook_actions=hook_actions,
            )
            return self._error_response(
                block_res.http_status,
                "policy_violation",
                block_res.hook_name,
                block_res.reason,
                req_id,
            )

        # Re-resolve route if a hook tightened required egress
        try:
            decision = self.router.resolve(
                requested_alias,
                key,
                routing_seed,
                required_egress=hook_ctx.required_egress,
                require_embeddings=is_embedding,
                unhealthy_backends=self.unhealthy_backends,
            )
        except RoutingError as exc:
            gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=None,
                egress_class=None,
                http_status=exc.http_status,
                prompt_tokens=prompt_tokens_est,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=gw_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=gw_ms,
                hook_actions=hook_actions + [f"route_error:{exc.code}"],
            )
            return self._error_response(exc.http_status, "policy_error", exc.code, exc.message, req_id)

        # Multi-dimensional rate limit admission
        rl = self.rate_limiter.acquire(
            key.key_id,
            prompt_tokens_est=prompt_tokens_est,
            max_tokens=max_tokens,
            now=now,
        )
        if not rl.allowed or rl.lease_id is None:
            gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=decision.primary.backend_id,
                egress_class=decision.primary.egress_class.value,
                http_status=429,
                prompt_tokens=prompt_tokens_est,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=gw_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=gw_ms,
                hook_actions=hook_actions + [f"rate_limit:{rl.reason}"],
            )
            return self._error_response(
                429,
                "rate_limit_error",
                rl.reason or "rate_limit_exceeded",
                f"Rate limit exceeded ({rl.reason}).",
                req_id,
                extra_headers=rl.headers,
            )

        # Hard per-tenant budget check & reservation
        worst_cost = decision.primary.pricing.compute_cost_usd(
            prompt_tokens=prompt_tokens_est,
            completion_tokens=max_tokens,
        )
        budget_ok, budget_res_id = self.budget_ledger.reserve(key.tenant_id, worst_cost)
        if not budget_ok or budget_res_id is None:
            self.rate_limiter.reconcile_and_release(rl.lease_id, actual_total_tokens=0, now=now)
            gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=decision.primary.backend_id,
                egress_class=decision.primary.egress_class.value,
                http_status=402,
                prompt_tokens=prompt_tokens_est,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=gw_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=gw_ms,
                hook_actions=hook_actions + ["budget:exceeded"],
            )
            return self._error_response(
                402,
                "budget_exceeded",
                "tenant_budget_exhausted",
                f"Tenant '{key.tenant_id}' hard monthly budget ceiling reached.",
                req_id,
                extra_headers=rl.headers,
            )

        # Dispatch to primary with policy-compliant failover on retryable errors
        candidates = (decision.primary,) + decision.fallbacks
        chosen_target = decision.primary
        outcome: SimulatedBackendOutcome | None = None
        last_err_resp: GatewayResponse | None = None

        for target in candidates:
            chosen_target = target
            outcome = self.backends.invoke(
                target,
                prompt_text=hook_ctx.prompt_text,
                max_tokens=max_tokens,
                is_shadow=False,
                is_embedding=is_embedding,
            )
            if outcome.error_status is None:
                break
            err_status, err_body, err_headers = normalise_upstream_error(
                backend_kind=target.backend_kind,
                upstream_status=outcome.error_status,
                upstream_message=outcome.error_message or "upstream failure",
                request_id=req_id,
                backend_id=target.backend_id,
            )
            err_headers.update(rl.headers)
            last_err_resp = GatewayResponse(status_code=err_status, headers=err_headers, body=err_body)
            if not err_body["error"]["retryable"]:
                break

        # Fire asynchronous shadows (never block or fail primary)
        for shadow_target in decision.shadows:
            self.backends.invoke(
                shadow_target,
                prompt_text=hook_ctx.prompt_text,
                max_tokens=max_tokens,
                is_shadow=True,
                is_embedding=is_embedding,
            )

        if outcome is None or outcome.error_status is not None:
            self.rate_limiter.reconcile_and_release(rl.lease_id, actual_total_tokens=0, now=now)
            self.budget_ledger.settle(key.tenant_id, budget_res_id, 0.0)
            gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
            status_code = last_err_resp.status_code if last_err_resp else 502
            self.audit_log.emit(
                timestamp_utc=timestamp_utc,
                request_id=req_id,
                tenant_id=key.tenant_id,
                app_id=key.app_id,
                key_prefix=key.key_prefix,
                endpoint=path,
                requested_alias=requested_alias,
                resolved_backend=chosen_target.backend_id,
                egress_class=chosen_target.egress_class.value,
                http_status=status_code,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                cost_usd=0.0,
                gateway_overhead_ms=gw_ms,
                upstream_ttft_ms=0.0,
                total_latency_ms=gw_ms,
                hook_actions=hook_actions + ["upstream:error"],
            )
            return last_err_resp or self._error_response(502, "server_error", "upstream_error", "Upstream failed.", req_id)

        # Reconcile actual tokens & settle actual USD cost
        actual_total_tokens = outcome.prompt_tokens + outcome.completion_tokens + outcome.reasoning_tokens
        reconcile_delta = self.rate_limiter.reconcile_and_release(
            rl.lease_id,
            actual_total_tokens=actual_total_tokens,
            now=now + (outcome.upstream_ttft_ms + outcome.decode_ms) / 1000.0,
        )
        actual_cost = chosen_target.pricing.compute_cost_usd(
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            cached_tokens=outcome.cached_tokens,
            reasoning_tokens=outcome.reasoning_tokens,
        )
        self.budget_ledger.settle(key.tenant_id, budget_res_id, actual_cost)

        gw_ms = round(self.base_proxy_overhead_ms + hook_ms, 3)
        total_ms = round(gw_ms + outcome.upstream_ttft_ms + outcome.decode_ms, 3)

        self.audit_log.emit(
            timestamp_utc=timestamp_utc,
            request_id=req_id,
            tenant_id=key.tenant_id,
            app_id=key.app_id,
            key_prefix=key.key_prefix,
            endpoint=path,
            requested_alias=requested_alias,
            resolved_backend=chosen_target.backend_id,
            egress_class=chosen_target.egress_class.value,
            http_status=200,
            prompt_tokens=outcome.prompt_tokens,
            cached_tokens=outcome.cached_tokens,
            completion_tokens=outcome.completion_tokens,
            reasoning_tokens=outcome.reasoning_tokens,
            cost_usd=actual_cost,
            gateway_overhead_ms=gw_ms,
            upstream_ttft_ms=outcome.upstream_ttft_ms,
            total_latency_ms=total_ms,
            hook_actions=hook_actions,
        )

        resp_headers = {
            "X-Gateway-Request-Id": req_id,
            "X-Gateway-Backend": chosen_target.backend_id,
            "X-Gateway-Egress-Class": chosen_target.egress_class.value,
            "X-Gateway-Reconcile-Delta": str(int(round(reconcile_delta))),
        }
        resp_headers.update(rl.headers)
        resp_headers.update(decision.deprecation_headers)

        if is_stream:
            resp_headers["Content-Type"] = "text/event-stream; charset=utf-8"
            resp_headers["Cache-Control"] = "no-cache"
            resp_headers["X-Accel-Buffering"] = "no"
            raw_iter = self.backends.to_raw_stream_chunks(chosen_target, outcome)
            frames = tuple(
                SseNormaliser.iter_sse_bytes(
                    backend_kind=chosen_target.backend_kind,
                    raw_chunks=raw_iter,
                    request_id=req_id,
                    model_alias=decision.effective_alias,
                    created_ts=int(now),
                )
            )
            return GatewayResponse(status_code=200, headers=resp_headers, body=None, sse_frames=frames)

        resp_headers["Content-Type"] = "application/json"
        usage_obj = {
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens + outcome.reasoning_tokens,
            "total_tokens": actual_total_tokens,
            "prompt_tokens_details": {"cached_tokens": outcome.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": outcome.reasoning_tokens},
        }

        if path == "/v1/embeddings":
            vec = [round(((i + outcome.prompt_tokens) % 17) / 17.0, 4) for i in range(8)]
            return GatewayResponse(
                status_code=200,
                headers=resp_headers,
                body={
                    "object": "list",
                    "model": decision.effective_alias,
                    "data": [{"object": "embedding", "index": 0, "embedding": vec}],
                    "usage": {"prompt_tokens": outcome.prompt_tokens, "total_tokens": outcome.prompt_tokens},
                },
            )

        full_text = "".join(outcome.text_pieces)
        if path == "/v1/responses":
            return GatewayResponse(
                status_code=200,
                headers=resp_headers,
                body={
                    "id": f"resp_{req_id}",
                    "object": "response",
                    "created_at": int(now),
                    "status": "completed",
                    "model": decision.effective_alias,
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": full_text}],
                        }
                    ],
                    "usage": {
                        "input_tokens": outcome.prompt_tokens,
                        "output_tokens": outcome.completion_tokens + outcome.reasoning_tokens,
                        "total_tokens": actual_total_tokens,
                    },
                },
            )

        return GatewayResponse(
            status_code=200,
            headers=resp_headers,
            body={
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion",
                "created": int(now),
                "model": decision.effective_alias,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_obj,
            },
        )

    def asgi_app(self) -> Callable[[dict[str, Any], Callable[[], Awaitable[dict[str, Any]]], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]]:
        """Return a zero-dependency ASGI 3.0 callable wrapping this gateway."""

        async def app(
            scope: dict[str, Any],
            receive: Callable[[], Awaitable[dict[str, Any]]],
            send: Callable[[dict[str, Any]], Awaitable[None]],
        ) -> None:
            if scope.get("type") != "http":
                return
            body_chunks: list[bytes] = []
            while True:
                msg = await receive()
                body_chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            raw_body = b"".join(body_chunks)
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else None
            headers = {
                k.decode("latin-1"): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            resp = self.handle_request(
                method=scope.get("method", "GET"),
                path=scope.get("path", "/"),
                headers=headers,
                payload=payload,
            )
            raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in resp.headers.items()]
            await send({"type": "http.response.start", "status": resp.status_code, "headers": raw_headers})
            if resp.sse_frames:
                for idx, frame in enumerate(resp.sse_frames):
                    await send(
                        {
                            "type": "http.response.body",
                            "body": frame,
                            "more_body": idx < len(resp.sse_frames) - 1,
                        }
                    )
            else:
                encoded = json.dumps(resp.body or {}, ensure_ascii=False).encode("utf-8")
                await send({"type": "http.response.body", "body": encoded, "more_body": False})

        return app


@dataclass(frozen=True)
class GatewayProfile:
    """Comparative architectural profile for open-source and commercial AI gateways."""

    name: str
    data_plane_lang: str
    p50_overhead_ms: float
    p99_overhead_ms: float
    per_chunk_cpu_us: float
    streaming_memory_model: str
    k8s_gateway_api_native: bool
    built_in_tpm_reconciliation: bool
    base_ram_mib: float
    operational_footprint: str


GATEWAY_COMPARISON_PROFILES: tuple[GatewayProfile, ...] = (
    GatewayProfile(
        name="Envoy AI Gateway",
        data_plane_lang="C++ (Envoy) + Go (ext_proc)",
        p50_overhead_ms=1.4,
        p99_overhead_ms=4.8,
        per_chunk_cpu_us=22.0,
        streaming_memory_model="Zero-copy / bounded ext_proc filter",
        k8s_gateway_api_native=True,
        built_in_tpm_reconciliation=True,
        base_ram_mib=180.0,
        operational_footprint="Medium-high (Kubernetes Gateway API + Envoy Fleet)",
    ),
    GatewayProfile(
        name="Bifrost (Go)",
        data_plane_lang="Go",
        p50_overhead_ms=0.8,
        p99_overhead_ms=2.6,
        per_chunk_cpu_us=14.0,
        streaming_memory_model="Low-copy streaming goroutine pipe",
        k8s_gateway_api_native=False,
        built_in_tpm_reconciliation=True,
        base_ram_mib=95.0,
        operational_footprint="Low (single Go binary + optional Redis)",
    ),
    GatewayProfile(
        name="Custom Rust (Axum/Pingora)",
        data_plane_lang="Rust",
        p50_overhead_ms=0.5,
        p99_overhead_ms=1.7,
        per_chunk_cpu_us=9.0,
        streaming_memory_model="Zero-copy async byte-slice splice",
        k8s_gateway_api_native=False,
        built_in_tpm_reconciliation=True,
        base_ram_mib=48.0,
        operational_footprint="High engineering ownership, minimal runtime cost",
    ),
    GatewayProfile(
        name="Kong AI Gateway",
        data_plane_lang="C (OpenResty) + LuaJIT",
        p50_overhead_ms=2.1,
        p99_overhead_ms=7.5,
        per_chunk_cpu_us=35.0,
        streaming_memory_model="Chunked Lua filter (buffered if body inspection on)",
        k8s_gateway_api_native=True,
        built_in_tpm_reconciliation=True,
        base_ram_mib=260.0,
        operational_footprint="Medium-high (Kong Control/Data plane, enterprise plugins)",
    ),
    GatewayProfile(
        name="LiteLLM Proxy",
        data_plane_lang="Python (FastAPI / Uvicorn)",
        p50_overhead_ms=5.8,
        p99_overhead_ms=24.5,
        per_chunk_cpu_us=115.0,
        streaming_memory_model="Per-chunk Python dict parse & re-serialise",
        k8s_gateway_api_native=False,
        built_in_tpm_reconciliation=True,
        base_ram_mib=340.0,
        operational_footprint="Low initial setup (Python + Postgres + Redis); higher CPU at scale",
    ),
    GatewayProfile(
        name="Portkey Gateway",
        data_plane_lang="TypeScript / Rust edge worker",
        p50_overhead_ms=2.5,
        p99_overhead_ms=9.2,
        per_chunk_cpu_us=30.0,
        streaming_memory_model="Edge-stream transform (hosted or self-hosted Enterprise)",
        k8s_gateway_api_native=False,
        built_in_tpm_reconciliation=True,
        base_ram_mib=160.0,
        operational_footprint="Low (managed SaaS) or Medium (self-hosted Enterprise)",
    ),
    GatewayProfile(
        name="Custom FastAPI Gateway",
        data_plane_lang="Python (FastAPI / httpx)",
        p50_overhead_ms=4.2,
        p99_overhead_ms=18.0,
        per_chunk_cpu_us=95.0,
        streaming_memory_model="Async generator; risk of accidental buffering if middleware reads body",
        k8s_gateway_api_native=False,
        built_in_tpm_reconciliation=False,
        base_ram_mib=190.0,
        operational_footprint="Low for < 100 RPS; requires custom engineering for HA/limits",
    ),
)


def max_streams_per_vcpu(per_chunk_cpu_us: float, tokens_per_sec_per_stream: float = 45.0, cpu_budget: float = 0.70) -> float:
    """Compute max concurrent SSE streams per gateway vCPU core under CPU utilisation cap.

    ``C_max = (cpu_budget * 1e6 us/s) / (tokens_per_sec_per_stream * per_chunk_cpu_us)``
    """
    if per_chunk_cpu_us <= 0 or tokens_per_sec_per_stream <= 0 or not (0 < cpu_budget <= 1.0):
        raise ValueError("Invalid CPU model parameters.")
    return (cpu_budget * 1_000_000.0) / (tokens_per_sec_per_stream * per_chunk_cpu_us)


def availability_spof_analysis(
    *,
    gateway_node_availability: float = 0.999,
    backend_pool_availability: float = 0.9995,
    replicas: int = 2,
    shared_state_availability: float = 0.9999,
    local_degraded_fallback: bool = True,
) -> dict[str, float]:
    """Compare single-instance SPOF gateway vs active-active HA gateway availability.

    - Single gateway (series SPOF): ``A_sys_single = A_gw * A_backend``
    - Active-active ``k`` replicas without local fallback:
      ``A_gw_ha = (1 - (1 - A_gw)^k) * A_state``
    - Active-active ``k`` replicas with degraded local token-bucket fallback when
      Redis/state store is briefly unreachable:
      ``A_gw_ha = 1 - (1 - A_gw)^k``
    """
    minutes_per_year = 525_600.0
    a_single_sys = gateway_node_availability * backend_pool_availability
    a_gw_ha_nodes = 1.0 - ((1.0 - gateway_node_availability) ** replicas)
    a_gw_ha = a_gw_ha_nodes if local_degraded_fallback else a_gw_ha_nodes * shared_state_availability
    a_ha_sys = a_gw_ha * backend_pool_availability
    return {
        "single_gateway_system_availability": round(a_single_sys, 7),
        "single_gateway_downtime_min_per_year": round(minutes_per_year * (1.0 - a_single_sys), 2),
        "ha_gateway_availability": round(a_gw_ha, 8),
        "ha_system_availability": round(a_ha_sys, 7),
        "ha_downtime_min_per_year": round(minutes_per_year * (1.0 - a_ha_sys), 2),
        "downtime_saved_min_per_year": round(
            minutes_per_year * ((1.0 - a_single_sys) - (1.0 - a_ha_sys)), 2
        ),
    }


def build_saffron_ledger_gateway(
    *,
    use_preflight_budget_reservation: bool = True,
    output_reserve_alpha: float = 1.0,
) -> tuple[AIGateway, dict[str, str]]:
    """Construct the Saffron Ledger Services company AI gateway (Lab N / Lab O).

    Returns ``(gateway, raw_keys_by_app)``. All prices, budgets, and traffic splits
    are synthetic case-ledger figures for Saffron Ledger Services.
    """
    key_store = KeyStore()
    router = AliasRouter()
    limiter = MultiDimRateLimiter(output_reserve_alpha=output_reserve_alpha, burst_multiplier=1.0)
    budget = BudgetLedger(use_preflight_reservation=use_preflight_budget_reservation)
    audit = ImmutableAuditLog()
    backends = SimulatedEngineRegistry()

    # Pricing tiers from Saffron Ledger case ledger (synthetic USD / Mtok)
    p_self_vllm = PricingModel(input_usd_per_mtok=0.12, cached_input_usd_per_mtok=0.02, output_usd_per_mtok=0.35)
    p_self_sglang = PricingModel(input_usd_per_mtok=0.11, cached_input_usd_per_mtok=0.02, output_usd_per_mtok=0.32)
    p_self_local = PricingModel(input_usd_per_mtok=0.04, cached_input_usd_per_mtok=0.01, output_usd_per_mtok=0.10)
    p_serverless_mid = PricingModel(input_usd_per_mtok=0.15, cached_input_usd_per_mtok=0.03, output_usd_per_mtok=0.60)
    p_commercial_mid = PricingModel(input_usd_per_mtok=2.00, cached_input_usd_per_mtok=0.10, output_usd_per_mtok=10.00)
    p_commercial_frontier = PricingModel(input_usd_per_mtok=10.00, cached_input_usd_per_mtok=1.00, output_usd_per_mtok=50.00)
    p_embed_self = PricingModel(input_usd_per_mtok=0.02, cached_input_usd_per_mtok=0.02, output_usd_per_mtok=0.0)

    # Targets
    t_vllm_triage = RouteTarget(
        backend_id="vllm-pune-triage-a",
        backend_kind=BackendKind.VLLM,
        upstream_model="gpt-oss-120b-fp8",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=32768,
        weight=90,
        pricing=p_self_vllm,
        version_tag="v2.0",
    )
    t_sglang_triage_canary = RouteTarget(
        backend_id="sglang-pune-triage-b",
        backend_kind=BackendKind.SGLANG,
        upstream_model="gpt-oss-120b-fp8",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=32768,
        weight=10,
        pricing=p_self_sglang,
        version_tag="v2.1-canary",
    )
    t_triage_shadow_20b = RouteTarget(
        backend_id="llamacpp-pune-triage-20b",
        backend_kind=BackendKind.LLAMACPP,
        upstream_model="gpt-oss-20b-q4km",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=16384,
        weight=0,
        pricing=p_self_local,
        version_tag="shadow-20b",
    )
    t_triage_fallback_mid = RouteTarget(
        backend_id="commercial-us-mid-zr",
        backend_kind=BackendKind.COMMERCIAL_US,
        upstream_model="vendor-mid-2026-10",
        egress_class=EgressClass.US_APPROVED_ZERO_RETENTION,
        context_window=128000,
        weight=0,
        pricing=p_commercial_mid,
        version_tag="fallback",
    )

    t_vllm_invoices = RouteTarget(
        backend_id="vllm-pune-gemma4-31b",
        backend_kind=BackendKind.VLLM,
        upstream_model="gemma-4-31b-fp8",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=32768,
        weight=85,
        pricing=p_self_vllm,
        version_tag="v1.2",
    )
    t_sglang_invoices_canary = RouteTarget(
        backend_id="sglang-pune-gemma4-26b-a4b",
        backend_kind=BackendKind.SGLANG,
        upstream_model="gemma-4-26b-a4b-fp8",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=32768,
        weight=15,
        pricing=p_self_sglang,
        version_tag="v1.3-canary",
    )

    t_eu_contracts_primary = RouteTarget(
        backend_id="commercial-eu-frontier",
        backend_kind=BackendKind.COMMERCIAL_EU,
        upstream_model="frontier-eu-2026",
        egress_class=EgressClass.EU_SOVEREIGN,
        context_window=128000,
        weight=100,
        pricing=p_commercial_frontier,
        version_tag="eu-primary",
    )
    t_eu_contracts_standby = RouteTarget(
        backend_id="vllm-eu-frankfurt-gemma4-31b",
        backend_kind=BackendKind.VLLM,
        upstream_model="gemma-4-31b-fp8",
        egress_class=EgressClass.EU_SOVEREIGN,
        context_window=65536,
        weight=0,
        pricing=p_serverless_mid,
        version_tag="adr0002-standby",
    )

    t_policy_internal = RouteTarget(
        backend_id="llamacpp-pune-policy-20b",
        backend_kind=BackendKind.LLAMACPP,
        upstream_model="gpt-oss-20b-q4km",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=16384,
        weight=100,
        pricing=p_self_local,
        version_tag="policy-v1",
    )

    t_coder_mlx = RouteTarget(
        backend_id="mlx-bengaluru-coder-35b",
        backend_kind=BackendKind.MLX,
        upstream_model="qwen3.6-35b-a3b-mlx-4bit-g64",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=32768,
        weight=100,
        pricing=p_self_local,
        version_tag="coder-v1",
    )

    t_embed_internal = RouteTarget(
        backend_id="vllm-pune-embed-bge",
        backend_kind=BackendKind.VLLM,
        upstream_model="bge-m3-fp16",
        egress_class=EgressClass.INTERNAL_SELF_HOSTED,
        context_window=8192,
        weight=100,
        pricing=p_embed_self,
        supports_embeddings=True,
        supports_responses_api=False,
        version_tag="embed-v1",
    )

    # Register alias routes
    router.register_route(
        ModelAliasRoute(
            alias="saffron/triage:v2",
            targets=(t_vllm_triage, t_sglang_triage_canary),
            fallback_targets=(t_triage_fallback_mid,),
            shadow_targets=(ShadowTarget(target=t_triage_shadow_20b, sample_rate=0.20),),
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/triage:v1",
            targets=(),
            deprecated_to="saffron/triage:v2",
            sunset_date="2027-03-31",
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/invoices:v1",
            targets=(t_vllm_invoices, t_sglang_invoices_canary),
            fallback_targets=(t_triage_fallback_mid,),
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/contracts-eu:v1",
            targets=(t_eu_contracts_primary,),
            fallback_targets=(t_eu_contracts_standby,),
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/policy:v1",
            targets=(t_policy_internal,),
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/coder:v1",
            targets=(t_coder_mlx,),
        )
    )
    router.register_route(
        ModelAliasRoute(
            alias="saffron/embed:v1",
            targets=(t_embed_internal,),
        )
    )

    # Virtual keys & tenant budgets (synthetic)
    key_specs = [
        (
            "triage",
            "sk-sl-triage-prod-9f2a11c0e4",
            "tenant-tax-ops",
            "tax_notice_triage",
            "prod",
            {"saffron/triage:v2", "saffron/triage:v1", "saffron/embed:v1"},
            {EgressClass.INTERNAL_SELF_HOSTED, EgressClass.US_APPROVED_ZERO_RETENTION},
            600,
            900_000,
            24,
            1_800.0,
        ),
        (
            "invoices",
            "sk-sl-inv-prod-7b88d310aa",
            "tenant-accounts",
            "invoice_extraction",
            "prod",
            {"saffron/invoices:v1"},
            {EgressClass.INTERNAL_SELF_HOSTED, EgressClass.US_APPROVED_ZERO_RETENTION},
            1200,
            2_500_000,
            40,
            4_500.0,
        ),
        (
            "contracts_eu",
            "sk-sl-eucon-prod-4c19a7e2bb",
            "tenant-eu-legal",
            "contract_review",
            "prod",
            {"saffron/contracts-eu:v1"},
            {EgressClass.EU_SOVEREIGN},  # Strict EU-only egress!
            120,
            450_000,
            8,
            6_000.0,
        ),
        (
            "ask_policy",
            "sk-sl-policy-prod-1e55f092cc",
            "tenant-compliance",
            "ask_policy",
            "prod",
            {"saffron/policy:v1", "saffron/embed:v1"},
            {EgressClass.INTERNAL_SELF_HOSTED},  # Internal-only, zero external egress
            180,
            300_000,
            12,
            400.0,
        ),
        (
            "coder",
            "sk-sl-coder-pilot-8a31b401dd",
            "tenant-eng",
            "coding_assistant",
            "prod",
            {"saffron/coder:v1"},
            {EgressClass.INTERNAL_SELF_HOSTED},
            240,
            600_000,
            16,
            1_200.0,
        ),
        (
            "eval_lowbudget",
            "sk-sl-eval-stage-0d77c219ee",
            "tenant-eval-sandbox",
            "staging_eval",
            "eval",
            {"saffron/triage:v2", "saffron/contracts-eu:v1"},
            {EgressClass.INTERNAL_SELF_HOSTED, EgressClass.EU_SOVEREIGN},
            60,
            40_000,
            3,
            0.05,  # Tight ceiling to test hard budget stop deterministically
        ),
    ]

    raw_keys: dict[str, str] = {}
    for app_label, raw, tenant, app_id, env, aliases, egress, rpm, tpm, conc, monthly_usd in key_specs:
        vk = VirtualKey.create(
            raw,
            key_id=f"vk-{app_label}",
            tenant_id=tenant,
            app_id=app_id,
            environment=env,
            allowed_aliases=aliases,
            allowed_egress=egress,
            rpm_limit=rpm,
            tpm_limit=tpm,
            max_concurrent_streams=conc,
            monthly_budget_usd=monthly_usd,
        )
        key_store.register(vk)
        limiter.register_key(vk.key_id, rpm_limit=rpm, tpm_limit=tpm, max_concurrent_streams=conc, now=1764720000.0)
        budget.register_tenant(tenant, hard_limit_usd=monthly_usd)
        raw_keys[app_label] = raw

    pipeline = HookPipeline(
        [
            MaxContextHook(safety_margin_tokens=32),
            PiiEgressClassifierHook(mode="pin_internal"),
            PromptInjectionPreFilterHook(block_threshold=0.60, enforce_block=True),
        ]
    )

    gw = AIGateway(
        key_store=key_store,
        router=router,
        rate_limiter=limiter,
        budget_ledger=budget,
        hook_pipeline=pipeline,
        audit_log=audit,
        backends=backends,
    )
    return gw, raw_keys
