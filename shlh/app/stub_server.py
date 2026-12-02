"""A stand-in OpenAI-compatible chat server for testing the application's plumbing without a model.

It is a stub, not a language model: it returns answers from a small fixed table, counts "tokens" as
whitespace-separated words plus template overhead, keeps a one-slot prefix cache the way llama-server and
Ollama slots do, and sleeps for prefill and decode at configurable rates so that time to first token and
streaming behave like a real engine's. Everything it reports is synthetic.

Endpoints: POST /v1/chat/completions (stream true or false, stream_options.include_usage),
POST /api/chat (Ollama-style NDJSON), GET /health.
"""
import json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TEMPLATE_PER_MESSAGE = 5
GEN_PROMPT = 4


def words(text):
    return text.split()


def render_tokens(messages):
    toks = []
    for m in messages:
        toks += [f"<{m['role']}>"] * 4 + words(m.get("content") or "") + ["<end>"]
    return toks + ["<assistant>"] * GEN_PROMPT


class StubState:
    def __init__(self, answers, prefill_tok_s=2000.0, decode_tok_s=50.0, time_scale=1.0, reasoning_words=0):
        self.answers = answers              # list of (keyword, answer text)
        self.prefill, self.decode = prefill_tok_s, decode_tok_s
        self.scale = time_scale             # 0.02 runs fifty times faster than the stated rates
        self.reasoning_words = reasoning_words
        self.cache = []                     # tokens held by the single slot
        self.lock = threading.Lock()
        self.log = []                       # one dict per request

    def answer_for(self, question):
        q = question.lower()
        for key, text in self.answers:
            if key in q:
                return text
        return self.answers[-1][1]


def make_handler(state: StubState):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            msgs = req["messages"]
            with state.lock:                 # one slot: requests are served one at a time
                prompt = render_tokens(msgs)
                reused = 0
                for a, b in zip(prompt, state.cache):
                    if a != b:
                        break
                    reused += 1
                uncached = len(prompt) - reused
                answer = state.answer_for(msgs[-1].get("content") or "")
                out_words = answer.split(" ")
                rwords = ["consider"] * state.reasoning_words
                limit = req.get("max_tokens") or req.get("options", {}).get("num_predict") or 10 ** 6
                time.sleep(uncached / state.prefill * state.scale)
                entry = {"prompt_tokens": len(prompt), "cached_tokens": reused, "uncached": uncached,
                         "generated": 0, "disconnected": False, "path": self.path}
                state.log.append(entry)
                ollama = self.path.startswith("/api/")
                stream = req.get("stream", True)
                if not stream:
                    text = " ".join(out_words[:limit])
                    entry["generated"] = min(limit, len(out_words))
                    body = json.dumps({"id": "chatcmpl-stub", "object": "chat.completion", "model": req.get("model"),
                                       "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                    "finish_reason": "stop"}],
                                       "usage": {"prompt_tokens": len(prompt), "completion_tokens": entry["generated"],
                                                 "prompt_tokens_details": {"cached_tokens": reused}}}).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                    state.cache = prompt + rwords + out_words + ["<end>"]
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson" if ollama else "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                generated = []
                try:
                    for k, w in enumerate(rwords + out_words):
                        if len(generated) >= limit:
                            break
                        time.sleep(1 / state.decode * state.scale)
                        is_r = k < len(rwords)
                        piece = (w if k in (0, len(rwords)) else " " + w)
                        if ollama:
                            obj = {"model": req.get("model"), "message": {"role": "assistant",
                                   ("thinking" if is_r else "content"): piece}, "done": False}
                            self._chunk((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                        else:
                            obj = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "model": req.get("model"),
                                   "choices": [{"index": 0, "delta": {("reasoning_content" if is_r else "content"): piece},
                                                "finish_reason": None}]}
                            self._chunk(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
                        generated.append(w)
                        entry["generated"] = len(generated)
                    finish = "length" if len(generated) >= limit and len(generated) < len(rwords) + len(out_words) else "stop"
                    if ollama:
                        obj = {"model": req.get("model"), "message": {"role": "assistant", "content": ""}, "done": True,
                               "done_reason": finish, "prompt_eval_count": len(prompt), "prompt_eval_cached_count": reused,
                               "eval_count": len(generated)}
                        self._chunk((json.dumps(obj) + "\n").encode())
                    else:
                        fin = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "model": req.get("model"),
                               "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
                        self._chunk(("data: " + json.dumps(fin) + "\n\n").encode())
                        if (req.get("stream_options") or {}).get("include_usage"):
                            u = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "model": req.get("model"), "choices": [],
                                 "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(generated),
                                           "prompt_tokens_details": {"cached_tokens": reused},
                                           "completion_tokens_details": {"reasoning_tokens": min(len(generated), len(rwords))}}}
                            self._chunk(("data: " + json.dumps(u) + "\n\n").encode())
                        self._chunk(b"data: [DONE]\n\n")
                    self._chunk(b"")
                except (BrokenPipeError, ConnectionResetError):
                    entry["disconnected"] = True
                state.cache = prompt + rwords[:len(generated)] + out_words[:max(0, len(generated) - len(rwords))] + ["<end>"]

        def _chunk(self, data: bytes):
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    return H


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return                      # a client that hung up mid-stream; counted in the request log
        super().handle_error(request, client_address)


def serve(state, host="127.0.0.1", port=0):
    srv = _Server((host, port), make_handler(state))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]
