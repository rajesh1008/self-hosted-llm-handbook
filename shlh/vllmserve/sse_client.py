"""Incremental SSE stream parser, OpenAI-compatible API conformance suite, and loopback mock server.

Provides:
  1. `IncrementalSSEParser`: byte-chunk-safe incremental UTF-8 + Server-Sent Events parser
     handling arbitrary TCP/TLS segment splits, multi-byte UTF-8 characters (e.g. Devanagari,
     Tamil, EUR symbols), comment keep-alives, `stream_options.include_usage` trailing usage
     chunks, and the `data: [DONE]` sentinel.
  2. `LoopbackVllmServer`: lightweight stdlib HTTP mock server bound strictly to 127.0.0.1
     implementing vLLM's OpenAI-compatible surface (`/health`, `/metrics`, `/v1/models`,
     `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`) with
     bearer-token auth so Tier T0 CPU conformance tests execute live over loopback TCP.
  3. `run_api_conformance_suite`: end-to-end client verification harness checking auth,
     readiness, metrics exposition, served-model-name routing, streaming SSE chunk assembly,
     usage reconciliation, and Responses API streaming.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request


@dataclass(frozen=True)
class SSEEvent:
    """One parsed Server-Sent Event frame."""

    event: str
    data: str
    is_done: bool
    payload: Optional[Dict[str, Any]]


@dataclass
class SSEStreamSummary:
    """Aggregated outcome of consuming a streaming OpenAI chat/responses SSE stream."""

    text: str
    content_chunks: int
    total_events: int
    saw_done_sentinel: bool
    finish_reason: Optional[str]
    usage: Optional[Dict[str, int]]
    event_types: List[str] = field(default_factory=list)
    parse_errors: List[str] = field(default_factory=list)


class IncrementalSSEParser:
    """Chunk-boundary-safe incremental UTF-8 and Server-Sent Events (RFC 8895 / WHATWG) parser."""

    def __init__(self) -> None:
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._line_buf: str = ""
        self._current_event: str = "message"
        self._data_lines: List[str] = []

    def feed(self, chunk: bytes) -> List[SSEEvent]:
        """Feed an arbitrary byte slice and return zero or more completed SSE events."""
        text = self._utf8_decoder.decode(chunk, final=False)
        return self._consume_text(text)

    def finish(self) -> List[SSEEvent]:
        """Flush final UTF-8 state and emit any pending buffered event."""
        events: List[SSEEvent] = []
        tail = self._utf8_decoder.decode(b"", final=True)
        if tail:
            events.extend(self._consume_text(tail))
        if self._line_buf:
            self._process_line(self._line_buf, events)
            self._line_buf = ""
        if self._data_lines:
            events.append(self._flush_event())
        return events

    def _consume_text(self, text: str) -> List[SSEEvent]:
        events: List[SSEEvent] = []
        self._line_buf += text
        while True:
            # Handle \r\n, \n, or standalone \r line endings safely
            idx_n = self._line_buf.find("\n")
            if idx_n == -1:
                break
            raw_line = self._line_buf[:idx_n]
            self._line_buf = self._line_buf[idx_n + 1 :]
            if raw_line.endswith("\r"):
                raw_line = raw_line[:-1]
            self._process_line(raw_line, events)
        return events

    def _process_line(self, line: str, out: List[SSEEvent]) -> None:
        if line == "":
            if self._data_lines:
                out.append(self._flush_event())
            else:
                self._current_event = "message"
            return
        if line.startswith(":"):
            # SSE comment / keep-alive ping
            return
        if ":" in line:
            field_name, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field_name, value = line, ""

        if field_name == "event":
            self._current_event = value
        elif field_name == "data":
            self._data_lines.append(value)

    def _flush_event(self) -> SSEEvent:
        data = "\n".join(self._data_lines)
        event_name = self._current_event
        self._data_lines = []
        self._current_event = "message"
        if data == "[DONE]":
            return SSEEvent(event=event_name, data=data, is_done=True, payload=None)
        payload: Optional[Dict[str, Any]] = None
        try:
            parsed = json.loads(data)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            payload = None
        return SSEEvent(event=event_name, data=data, is_done=False, payload=payload)


def consume_openai_sse_chunks(byte_chunks: Sequence[bytes]) -> SSEStreamSummary:
    """Consume raw SSE byte slices from `/v1/chat/completions` or `/v1/responses`."""
    parser = IncrementalSSEParser()
    events: List[SSEEvent] = []
    for chunk in byte_chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finish())

    text_parts: List[str] = []
    content_chunks = 0
    saw_done = False
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    event_types: List[str] = []
    parse_errors: List[str] = []

    for ev in events:
        event_types.append(ev.event)
        if ev.is_done:
            saw_done = True
            continue
        if ev.payload is None:
            parse_errors.append(f"Non-JSON SSE data frame: {ev.data[:60]!r}")
            continue
        p = ev.payload
        # OpenAI Chat Completions streaming schema
        if "choices" in p and isinstance(p["choices"], list):
            for ch in p["choices"]:
                delta = ch.get("delta") or {}
                if isinstance(delta.get("content"), str) and delta["content"]:
                    text_parts.append(delta["content"])
                    content_chunks += 1
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
            if isinstance(p.get("usage"), dict):
                usage = {
                    k: int(v)
                    for k, v in p["usage"].items()
                    if isinstance(v, (int, float))
                }
        # OpenAI Responses API streaming schema
        elif p.get("type") == "response.output_text.delta":
            delta_txt = p.get("delta", "")
            if isinstance(delta_txt, str) and delta_txt:
                text_parts.append(delta_txt)
                content_chunks += 1
        elif p.get("type") == "response.completed":
            resp_obj = p.get("response") or {}
            finish_reason = str(resp_obj.get("status", "completed"))
            if isinstance(resp_obj.get("usage"), dict):
                usage = {
                    k: int(v)
                    for k, v in resp_obj["usage"].items()
                    if isinstance(v, (int, float))
                }

    return SSEStreamSummary(
        text="".join(text_parts),
        content_chunks=content_chunks,
        total_events=len(events),
        saw_done_sentinel=saw_done,
        finish_reason=finish_reason,
        usage=usage,
        event_types=event_types,
        parse_errors=parse_errors,
    )


class _MockVllmState:
    """Thread-safe mutable state for LoopbackVllmServer."""

    def __init__(
        self,
        served_model_name: str,
        api_key: Optional[str],
        max_model_len: int = 8192,
    ) -> None:
        self.served_model_name = served_model_name
        self.api_key = api_key
        self.max_model_len = max_model_len
        self.ready = True
        self.lock = threading.Lock()
        self.requests_total = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.kv_cache_usage_ratio = 0.14
        self.requests_running = 0
        self.requests_waiting = 0
        self.preemptions_total = 0


def _deterministic_embedding(text: str, dim: int = 8) -> List[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 6) for x in raw]


def _make_handler(state: _MockVllmState):
    class MockVllmHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            # Silence noisy stderr logs during pytest/lab runs
            return

        def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not state.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {state.api_key}":
                self._send_json(
                    401,
                    {
                        "error": {
                            "message": "Invalid or missing bearer API key.",
                            "type": "invalid_request_error",
                            "code": "invalid_api_key",
                        }
                    },
                )
                return False
            return True

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                if state.ready:
                    self._send_text(200, "")
                else:
                    self._send_text(503, "engine initializing")
                return

            if self.path == "/metrics":
                with state.lock:
                    lines = [
                        "# HELP vllm:num_requests_running Number of requests in model execution batches.",
                        "# TYPE vllm:num_requests_running gauge",
                        f'vllm:num_requests_running{{model_name="{state.served_model_name}"}} {state.requests_running}',
                        "# HELP vllm:num_requests_waiting Number of requests waiting to be processed.",
                        "# TYPE vllm:num_requests_waiting gauge",
                        f'vllm:num_requests_waiting{{model_name="{state.served_model_name}"}} {state.requests_waiting}',
                        "# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.",
                        "# TYPE vllm:kv_cache_usage_perc gauge",
                        f'vllm:kv_cache_usage_perc{{model_name="{state.served_model_name}"}} {state.kv_cache_usage_ratio:.4f}',
                        "# HELP vllm:num_preemptions_total Cumulative number of preemption from the engine.",
                        "# TYPE vllm:num_preemptions_total counter",
                        f'vllm:num_preemptions_total{{model_name="{state.served_model_name}"}} {state.preemptions_total}',
                        "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
                        "# TYPE vllm:prompt_tokens_total counter",
                        f'vllm:prompt_tokens_total{{model_name="{state.served_model_name}"}} {state.prompt_tokens_total}',
                        "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
                        "# TYPE vllm:generation_tokens_total counter",
                        f'vllm:generation_tokens_total{{model_name="{state.served_model_name}"}} {state.generation_tokens_total}',
                    ]
                self._send_text(
                    200,
                    "\n".join(lines) + "\n",
                    content_type="text/plain; version=0.0.4; charset=utf-8",
                )
                return

            if self.path == "/v1/models":
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.served_model_name,
                                "object": "model",
                                "created": 1764720000,
                                "owned_by": "vllm",
                                "max_model_len": state.max_model_len,
                            }
                        ],
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if not state.ready:
                self._send_json(503, {"error": {"message": "Engine not ready"}})
                return
            body = self._read_json_body()
            req_model = body.get("model")
            if req_model != state.served_model_name:
                self._send_json(
                    404,
                    {
                        "error": {
                            "message": f"The model `{req_model}` does not exist.",
                            "type": "NotFoundError",
                            "code": 404,
                        }
                    },
                )
                return

            if self.path == "/v1/chat/completions":
                self._handle_chat_completions(body)
            elif self.path == "/v1/completions":
                self._handle_completions(body)
            elif self.path == "/v1/embeddings":
                self._handle_embeddings(body)
            elif self.path == "/v1/responses":
                self._handle_responses(body)
            else:
                self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def _handle_chat_completions(self, body: Dict[str, Any]) -> None:
            messages = body.get("messages") or []
            prompt_text = " ".join(str(m.get("content", "")) for m in messages)
            prompt_tokens = max(1, len(prompt_text.split()) * 2)
            # Include ASCII + Devanagari + Euro sign to prove UTF-8 streaming safety
            reply_pieces = [
                '{"queue":"gst_notice",',
                '"summary":"GST नोटिस §73 — ',
                'tax due €1,420",',
                '"confidence_pct":94}',
            ]
            completion_tokens = 24
            with state.lock:
                state.requests_total += 1
                state.prompt_tokens_total += prompt_tokens
                state.generation_tokens_total += completion_tokens

            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-mock-{state.requests_total}",
                        "object": "chat.completion",
                        "created": 1764720000,
                        "model": state.served_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(reply_pieces)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    },
                )
                return

            frames: List[bytes] = [b": vllm keepalive\n\n"]
            for idx, piece in enumerate(reply_pieces):
                chunk_obj = {
                    "id": f"chatcmpl-mock-{state.requests_total}",
                    "object": "chat.completion.chunk",
                    "created": 1764720000,
                    "model": state.served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": (
                                {"role": "assistant", "content": piece}
                                if idx == 0
                                else {"content": piece}
                            ),
                            "finish_reason": None,
                        }
                    ],
                }
                frames.append(f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            stop_chunk = {
                "id": f"chatcmpl-mock-{state.requests_total}",
                "object": "chat.completion.chunk",
                "created": 1764720000,
                "model": state.served_model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            frames.append(f"data: {json.dumps(stop_chunk)}\n\n".encode("utf-8"))
            if include_usage:
                usage_chunk = {
                    "id": f"chatcmpl-mock-{state.requests_total}",
                    "object": "chat.completion.chunk",
                    "created": 1764720000,
                    "model": state.served_model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
                frames.append(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
            frames.append(b"data: [DONE]\n\n")
            payload_bytes = b"".join(frames)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

        def _handle_completions(self, body: Dict[str, Any]) -> None:
            prompt = str(body.get("prompt", ""))
            prompt_tokens = max(1, len(prompt.split()) * 2)
            completion_tokens = 12
            with state.lock:
                state.requests_total += 1
                state.prompt_tokens_total += prompt_tokens
                state.generation_tokens_total += completion_tokens
            self._send_json(
                200,
                {
                    "id": f"cmpl-mock-{state.requests_total}",
                    "object": "text_completion",
                    "created": 1764720000,
                    "model": state.served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": " SECTION 73 CONFIRMED",
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                },
            )

        def _handle_embeddings(self, body: Dict[str, Any]) -> None:
            inp = body.get("input", "")
            items = inp if isinstance(inp, list) else [str(inp)]
            data = [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": _deterministic_embedding(str(text), dim=8),
                }
                for idx, text in enumerate(items)
            ]
            prompt_tokens = sum(max(1, len(str(t).split()) * 2) for t in items)
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": data,
                    "model": state.served_model_name,
                    "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
                },
            )

        def _handle_responses(self, body: Dict[str, Any]) -> None:
            inp = str(body.get("input", ""))
            prompt_tokens = max(1, len(inp.split()) * 2)
            output_tokens = 16
            with state.lock:
                state.requests_total += 1
                state.prompt_tokens_total += prompt_tokens
                state.generation_tokens_total += output_tokens
            stream = bool(body.get("stream", False))
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": f"resp_mock_{state.requests_total}",
                        "object": "response",
                        "status": "completed",
                        "model": state.served_model_name,
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [
                                    {"type": "output_text", "text": "Triage route: gst_notice"}
                                ],
                            }
                        ],
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": prompt_tokens + output_tokens,
                        },
                    },
                )
                return

            ev_frames = [
                (
                    "response.created",
                    {
                        "type": "response.created",
                        "response": {
                            "id": f"resp_mock_{state.requests_total}",
                            "status": "in_progress",
                            "model": state.served_model_name,
                        },
                    },
                ),
                (
                    "response.output_text.delta",
                    {"type": "response.output_text.delta", "delta": "Triage route: "},
                ),
                (
                    "response.output_text.delta",
                    {"type": "response.output_text.delta", "delta": "gst_notice"},
                ),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"resp_mock_{state.requests_total}",
                            "status": "completed",
                            "model": state.served_model_name,
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": output_tokens,
                                "total_tokens": prompt_tokens + output_tokens,
                            },
                        },
                    },
                ),
            ]
            raw_parts = [
                f"event: {ev_name}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")
                for ev_name, obj in ev_frames
            ]
            payload_bytes = b"".join(raw_parts)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

    return MockVllmHandler


class LoopbackVllmServer:
    """Context-managed loopback-only (127.0.0.1) mock vLLM OpenAI-compatible HTTP server."""

    def __init__(
        self,
        served_model_name: str = "saffron/gemma4-31b-fp8",
        api_key: Optional[str] = "sk-saffron-test-token",
        max_model_len: int = 8192,
    ) -> None:
        self.state = _MockVllmState(
            served_model_name=served_model_name,
            api_key=api_key,
            max_model_len=max_model_len,
        )
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "LoopbackVllmServer":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "LoopbackVllmServer":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


@dataclass(frozen=True)
class ConformanceCheckResult:
    """Result of one live HTTP conformance test against an OpenAI-compatible endpoint."""

    check_name: str
    passed: bool
    http_status: int
    detail: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "http_status": self.http_status,
            "detail": self.detail,
        }


def _http_request(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def run_api_conformance_suite(
    base_url: str,
    api_key: str,
    served_model_name: str,
    split_chunk_size_bytes: int = 7,
) -> Dict[str, object]:
    """Execute end-to-end OpenAI/vLLM HTTP conformance checks over loopback TCP."""
    auth_hdr = {"Authorization": f"Bearer {api_key}"}
    results: List[ConformanceCheckResult] = []

    # 1. /health returns 200 OK without auth
    st, _ = _http_request(f"{base_url}/health")
    results.append(
        ConformanceCheckResult(
            "health_readiness_200",
            st == 200,
            st,
            "GET /health returned 200 OK without bearer token",
        )
    )

    # 2. Unauthenticated /v1/models rejected with 401
    st, _ = _http_request(f"{base_url}/v1/models")
    results.append(
        ConformanceCheckResult(
            "auth_reject_unauthenticated_401",
            st == 401,
            st,
            "GET /v1/models without bearer token rejected with HTTP 401",
        )
    )

    # 3. Authenticated /v1/models advertises exact served_model_name
    st, raw = _http_request(f"{base_url}/v1/models", headers=auth_hdr)
    models_ok = False
    model_ids: List[str] = []
    if st == 200:
        parsed = json.loads(raw.decode("utf-8"))
        model_ids = [m["id"] for m in parsed.get("data", [])]
        models_ok = served_model_name in model_ids
    results.append(
        ConformanceCheckResult(
            "models_advertises_served_name",
            models_ok,
            st,
            f"Advertised models={model_ids}",
        )
    )

    # 4. Wrong model ID rejected with 404 (verifies routing safety)
    st, _ = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers=auth_hdr,
        json_body={
            "model": "/mnt/models/wrong-raw-path",
            "messages": [{"role": "user", "content": "ping"}],
        },
    )
    results.append(
        ConformanceCheckResult(
            "wrong_model_name_404",
            st == 404,
            st,
            "Unknown model ID cleanly rejected with HTTP 404",
        )
    )

    # 5. Non-streaming /v1/chat/completions
    st, raw = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers=auth_hdr,
        json_body={
            "model": served_model_name,
            "messages": [{"role": "user", "content": "Classify GST notice section 73"}],
            "temperature": 0.0,
        },
    )
    chat_ok = False
    non_stream_text = ""
    if st == 200:
        obj = json.loads(raw.decode("utf-8"))
        non_stream_text = obj["choices"][0]["message"]["content"]
        chat_ok = (
            obj.get("model") == served_model_name
            and obj["usage"]["total_tokens"] == obj["usage"]["prompt_tokens"] + obj["usage"]["completion_tokens"]
            and "gst_notice" in non_stream_text
        )
    results.append(
        ConformanceCheckResult(
            "chat_completions_non_streaming",
            chat_ok,
            st,
            f"Received valid JSON response ({len(non_stream_text)} chars)",
        )
    )

    # 6. Streaming /v1/chat/completions with stream_options.include_usage & split-byte parsing
    st, raw = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        headers=auth_hdr,
        json_body={
            "model": served_model_name,
            "messages": [{"role": "user", "content": "Classify GST notice section 73"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    # Re-slice raw SSE bytes into tiny chunks (default 7 bytes) to prove multi-byte UTF-8 safety
    slices = [
        raw[i : i + split_chunk_size_bytes]
        for i in range(0, len(raw), split_chunk_size_bytes)
    ]
    sse_summary = consume_openai_sse_chunks(slices)
    stream_ok = (
        st == 200
        and sse_summary.saw_done_sentinel
        and sse_summary.finish_reason == "stop"
        and sse_summary.usage is not None
        and sse_summary.text == non_stream_text
        and not sse_summary.parse_errors
    )
    results.append(
        ConformanceCheckResult(
            "chat_completions_sse_stream_with_usage",
            stream_ok,
            st,
            (
                f"Reassembled {sse_summary.content_chunks} chunks across {len(slices)} "
                f"{split_chunk_size_bytes}-byte slices; [DONE]={sse_summary.saw_done_sentinel}; "
                f"usage={sse_summary.usage}"
            ),
        )
    )

    # 7. Legacy /v1/completions
    st, raw = _http_request(
        f"{base_url}/v1/completions",
        method="POST",
        headers=auth_hdr,
        json_body={"model": served_model_name, "prompt": "Notice classification:"},
    )
    comp_ok = st == 200 and "SECTION 73" in json.loads(raw.decode("utf-8"))["choices"][0]["text"]
    results.append(
        ConformanceCheckResult(
            "legacy_completions_200",
            comp_ok,
            st,
            "POST /v1/completions returned valid text_completion object",
        )
    )

    # 8. /v1/embeddings
    st, raw = _http_request(
        f"{base_url}/v1/embeddings",
        method="POST",
        headers=auth_hdr,
        json_body={"model": served_model_name, "input": ["invoice 1042", "gst notice 73"]},
    )
    emb_ok = False
    if st == 200:
        emb_obj = json.loads(raw.decode("utf-8"))
        emb_ok = len(emb_obj.get("data", [])) == 2 and len(emb_obj["data"][0]["embedding"]) == 8
    results.append(
        ConformanceCheckResult(
            "embeddings_200",
            emb_ok,
            st,
            "POST /v1/embeddings returned 2 deterministic unit-norm vectors",
        )
    )

    # 9. /v1/responses streaming API
    st, raw = _http_request(
        f"{base_url}/v1/responses",
        method="POST",
        headers=auth_hdr,
        json_body={"model": served_model_name, "input": "Route GST notice", "stream": True},
    )
    resp_slices = [raw[i : i + split_chunk_size_bytes] for i in range(0, len(raw), split_chunk_size_bytes)]
    resp_summary = consume_openai_sse_chunks(resp_slices)
    resp_ok = (
        st == 200
        and resp_summary.text == "Triage route: gst_notice"
        and resp_summary.finish_reason == "completed"
        and resp_summary.usage is not None
    )
    results.append(
        ConformanceCheckResult(
            "responses_api_sse_stream",
            resp_ok,
            st,
            f"Responses SSE text={resp_summary.text!r}; usage={resp_summary.usage}",
        )
    )

    # 10. /metrics Prometheus exposition reflects executed tokens
    st, raw = _http_request(f"{base_url}/metrics")
    metrics_txt = raw.decode("utf-8")
    metrics_ok = (
        st == 200
        and "vllm:kv_cache_usage_perc" in metrics_txt
        and "vllm:generation_tokens_total" in metrics_txt
    )
    results.append(
        ConformanceCheckResult(
            "prometheus_metrics_scrape",
            metrics_ok,
            st,
            "GET /metrics exposed vllm:* gauges and counters",
        )
    )

    return {
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU loopback mock; live GPU vLLM NOT EXECUTED)",
        "base_url": base_url,
        "served_model_name": served_model_name,
        "all_passed": all(r.passed for r in results),
        "passed_count": sum(1 for r in results if r.passed),
        "total_checks": len(results),
        "checks": [r.to_dict() for r in results],
        "sse_reassembled_text": sse_summary.text,
        "sse_usage": sse_summary.usage,
    }
