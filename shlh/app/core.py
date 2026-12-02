"""The application core: one chat session against a local OpenAI-compatible or Ollama server, independent of
the user interface. Streamlit, FastAPI and the command line all call ChatSession.ask(), which yields text as
it arrives and, when the reply is complete, stores it with its request record.

Standard library only (http.client), so the core runs and is tested anywhere; front ends add a UI.
"""
import http.client, json, time, uuid
from urllib.parse import urlparse
from .stream import SSEParser, NDJSONParser, OpenAIAccumulator, OllamaAccumulator
from .store import RequestRecord
from ..gen.budget import history_budget


def estimate_tokens(text, chars_per_token=4.0):
    return int(len(text) / chars_per_token + 0.999)


class Estimator:
    """Characters per token, corrected from what the server reports. Starts at 4 and moves to the observed
    ratio of characters sent to prompt tokens counted, weighting each observation by alpha."""

    def __init__(self, chars_per_token=4.0, alpha=0.5):
        self.cpt, self.alpha = chars_per_token, alpha

    def count(self, messages, per_message=5):
        return sum(estimate_tokens(m["content"], self.cpt) + per_message for m in messages) + 4

    def observe(self, messages, reported_prompt_tokens, per_message=5):
        chars = sum(len(m["content"]) for m in messages)
        content_tokens = reported_prompt_tokens - per_message * len(messages) - 4
        if content_tokens > 0:
            self.cpt = (1 - self.alpha) * self.cpt + self.alpha * chars / content_tokens


def trim_history(system, history, new, budget_tokens, estimator, pin_first_pair=True):
    """Choose what to send: the system message, optionally the first user/assistant pair, as many recent
    pairs as fit, and the new message. Returns (messages, note). Pairs are kept whole."""
    pinned = history[:2] if pin_first_pair and len(history) >= 2 else []
    rest = history[len(pinned):]
    fixed = estimator.count([system] + pinned + [new])
    pairs = [rest[i:i + 2] for i in range(0, len(rest), 2)]
    kept, used = [], fixed
    for p in reversed(pairs):
        size = estimator.count(p) - 4
        if used + size > budget_tokens:
            break
        kept = p + kept
        used += size
    if fixed > budget_tokens:
        raise ValueError(f"system prompt, pinned turn and question need about {fixed} tokens, more than the "
                         f"{budget_tokens} available; shorten the question or the policy text")
    note = f"sent {len(kept)//2} of {len(pairs)} recent pairs" + (" + first pair" if pinned else "")
    return [system] + pinned + kept + [new], note, used


class ChatSession:
    def __init__(self, base_url, profile, store=None, api="openai", read_size=65536, estimator=None, session_id=None,
                 title="Untitled"):
        self.url = urlparse(base_url)
        if (self.url.scheme != "http" or self.url.hostname not in ("127.0.0.1", "::1", "localhost")
                or self.url.username is not None or self.url.password is not None
                or self.url.path not in ("", "/") or self.url.query or self.url.fragment):
            raise ValueError("private reference client requires an HTTP loopback origin")
        if api not in ("ollama", "openai") or type(read_size) is not int or not 1 <= read_size <= 65536:
            raise ValueError("invalid protocol or read size")
        self.profile = profile
        self.api = api
        self.read_size = read_size
        self.store = store
        self.est = estimator or Estimator()
        self.sid = session_id or uuid.uuid4().hex[:12]
        self.history = []     # user and assistant messages only, without reasoning
        if store is not None and store.session(self.sid) is None:
            store.new_session(self.sid, title, profile.persona)
        self.budget = history_budget(profile.num_ctx, 0, profile.max_tokens)
        self.last = None

    def _request(self, messages):
        p = self.profile
        if self.api == "ollama":
            path = "/api/chat"
            body = {"model": p.persona, "messages": messages, "stream": True,
                    "options": {**{k: v for k, v in p.sampler.items()}, "num_ctx": p.num_ctx, "num_predict": p.max_tokens}}
            if p.reasoning.get("effort"):
                body["think"] = p.reasoning["effort"]
        else:
            path = "/v1/chat/completions"
            s = p.sampler
            body = {"model": p.persona, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                    "max_tokens": p.max_tokens, "temperature": s.get("temperature"), "top_p": s.get("top_p"),
                    "seed": s.get("seed"), "presence_penalty": s.get("presence_penalty"),
                    "frequency_penalty": s.get("frequency_penalty")}
            if p.stop:
                body["stop"] = p.stop
        return path, json.dumps(body).encode()

    def ask(self, text, cancel_after_pieces=None):
        """Generator: yields content pieces; stores the exchange when the stream ends."""
        self.last = None
        if cancel_after_pieces is not None and (type(cancel_after_pieces) is not int or cancel_after_pieces < 1):
            raise ValueError("cancel limit must be a positive integer")
        system = {"role": "system", "content": self.profile.system_prompt}
        new = {"role": "user", "content": text}
        messages, note, est = trim_history(system, self.history, new, self.budget, self.est)
        path, body = self._request(messages)
        conn = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=120)
        t0 = time.perf_counter()
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"server returned {resp.status}: {resp.read(200)!r}")
            if self.api == "ollama":
                parser, acc = NDJSONParser(), OllamaAccumulator(t0=t0)
            else:
                parser, acc = SSEParser(), OpenAIAccumulator(t0=t0)
            pieces = 0
            wire_bytes = 0
            visible = []
            cancelled = False
            while True:
                chunk = resp.read1(self.read_size)
                if not chunk:
                    break
                wire_bytes += len(chunk)
                if wire_bytes > 8 * 1024 * 1024:
                    raise RuntimeError("stream exceeds teaching-client byte budget")
                if self.api == "ollama":
                    outs = [p for obj in parser.feed(chunk) for p in acc.add_obj(obj)]
                else:
                    outs = [p for ev in parser.feed(chunk) for p in acc.add(ev)]
                for piece in outs:
                    pieces += 1
                    visible.append(piece)
                    yield piece
                    if cancel_after_pieces is not None and pieces >= cancel_after_pieces:
                        cancelled = True
                        break
                if cancelled or acc.r.done:
                    break
        finally:
            conn.close()
        r = acc.r
        if cancelled:
            # A read may already contain later chunks; persist only the displayed prefix.
            r.text = "".join(visible)
            r.done = False
        complete = r.done and r.finish_reason == "stop" and not cancelled
        u = r.usage
        if self.api == "ollama":
            prompt_t, cached_t, out_t = u.get("prompt_eval_count", 0), u.get("prompt_eval_cached_count", 0), u.get("eval_count", 0)
            reasoning_t = 0
        else:
            prompt_t = u.get("prompt_tokens", 0)
            cached_t = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            out_t = u.get("completion_tokens", 0)
            reasoning_t = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        rec = RequestRecord(self.profile.fingerprint(), self.profile.model_digest, self.profile.template_digest,
                            self.profile.engine, self.profile.engine_version, prompt_t, cached_t, out_t, reasoning_t,
                            "cancelled" if cancelled else (r.finish_reason or "missing_finish") if r.done else "incomplete", round(r.t_first or 0, 4),
                            round(time.perf_counter() - t0, 4), note, len(messages), est)
        self.last = (r, rec)
        if prompt_t:
            self.est.observe(messages, prompt_t)
        if complete:
            if self.store is not None:
                self.store.add_turn(self.sid, text, r.text, r.reasoning, rec)
            self.history += [new, {"role": "assistant", "content": r.text}]
