"""Streaming parsers for the two wire formats local engines use, written so that network chunk boundaries
can fall anywhere: inside a line, inside a JSON string, or inside a multi-byte UTF-8 character.

- OpenAI-compatible servers (llama-server, mlx_lm.server, vLLM, Ollama's /v1) send server-sent events:
  lines of "data: <json>" separated by blank lines, comment lines starting with ":" (keep-alive pings),
  and a final "data: [DONE]". With stream_options.include_usage the last JSON chunk has empty choices and a
  usage object.
- Ollama's native /api/chat sends newline-delimited JSON: one object per line, the last with "done": true
  and the timing and count fields.
"""
import codecs, json, time
from dataclasses import dataclass, field


class SSEParser:
    """Incremental server-sent-events parser over bytes. feed() returns complete events as dicts
    {"event": str or None, "data": str}; comments are counted, not returned."""

    def __init__(self):
        self._dec = codecs.getincrementaldecoder("utf-8")()
        self._buf = ""
        self._data, self._event = [], None
        self.comments = 0

    def feed(self, chunk: bytes):
        self._buf += self._dec.decode(chunk)
        events = []
        while True:
            i = self._buf.find("\n")
            if i < 0:
                break
            line, self._buf = self._buf[:i], self._buf[i + 1:]
            if line.endswith("\r"):
                line = line[:-1]
            if line == "":
                if self._data:
                    events.append({"event": self._event, "data": "\n".join(self._data)})
                self._data, self._event = [], None
            elif line.startswith(":"):
                self.comments += 1
            else:
                name, _, value = line.partition(":")
                if value.startswith(" "):
                    value = value[1:]
                if name == "data":
                    self._data.append(value)
                elif name == "event":
                    self._event = value
        return events


class NDJSONParser:
    def __init__(self):
        self._dec = codecs.getincrementaldecoder("utf-8")()
        self._buf = ""

    def feed(self, chunk: bytes):
        self._buf += self._dec.decode(chunk)
        objs = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                objs.append(json.loads(line))
        return objs


def naive_sse_text(chunks):
    """The common first attempt: decode each network read on its own and look for 'data:' lines in it.
    Fails when a read ends inside a line or inside a UTF-8 character."""
    text, lost = "", 0
    for c in chunks:
        s = c.decode("utf-8", errors="replace")
        for line in s.split("\n"):
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                try:
                    obj = json.loads(line[6:])
                except json.JSONDecodeError:
                    lost += 1
                    continue
                for ch in obj.get("choices", []):
                    text += (ch.get("delta") or {}).get("content") or ""
    return text, lost


@dataclass
class StreamResult:
    text: str = ""
    reasoning: str = ""
    finish_reason: str = None
    usage: dict = field(default_factory=dict)
    chunks: int = 0
    done: bool = False
    t_first: float = None      # seconds from request to first content or reasoning piece
    t_end: float = None
    pieces: list = field(default_factory=list)   # (t, kind, text)


class OpenAIAccumulator:
    """Turn SSE events into text, reasoning, finish reason and usage. Reasoning arrives as
    delta.reasoning_content (llama-server, vLLM) or delta.reasoning (some servers); both are collected."""

    def __init__(self, t0=None, clock=time.perf_counter):
        self.r = StreamResult()
        self.t0 = clock() if t0 is None else t0
        self.clock = clock

    def add(self, ev):
        if self.r.done:
            raise ValueError("data after terminal marker")
        if ev["data"].strip() == "[DONE]":
            self.r.done = True
            self.r.t_end = self.clock() - self.t0
            return []
        obj = json.loads(ev["data"])
        choices = obj.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1 or any(type(c.get("index", 0)) is not int or c.get("index", 0) != 0 for c in choices):
            raise ValueError("single-choice teaching client received multiple/foreign choices")
        self.r.chunks += 1
        if obj.get("usage"):
            self.r.usage = obj["usage"]
        out = []
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            for kind, key in (("reasoning", "reasoning_content"), ("reasoning", "reasoning"), ("content", "content")):
                piece = d.get(key)
                if piece:
                    t = self.clock() - self.t0
                    if self.r.t_first is None:
                        self.r.t_first = t
                    self.r.pieces.append((t, kind, piece))
                    if kind == "content":
                        self.r.text += piece
                        out.append(piece)
                    else:
                        self.r.reasoning += piece
            if ch.get("finish_reason"):
                self.r.finish_reason = ch["finish_reason"]
        return out


class OllamaAccumulator(OpenAIAccumulator):
    def add_obj(self, obj):
        if self.r.done:
            raise ValueError("data after terminal marker")
        self.r.chunks += 1
        m = obj.get("message") or {}
        out = []
        for kind, key in (("reasoning", "thinking"), ("content", "content")):
            piece = m.get(key)
            if piece:
                t = self.clock() - self.t0
                if self.r.t_first is None:
                    self.r.t_first = t
                self.r.pieces.append((t, kind, piece))
                if kind == "content":
                    self.r.text += piece
                    out.append(piece)
                else:
                    self.r.reasoning += piece
        if obj.get("done"):
            self.r.done = True
            self.r.finish_reason = obj.get("done_reason")
            self.r.usage = {k: obj[k] for k in ("prompt_eval_count", "eval_count", "prompt_eval_duration",
                                                "eval_duration", "load_duration", "total_duration",
                                                "prompt_eval_cached_count") if k in obj}
            self.r.t_end = self.clock() - self.t0
        return out


def split_every(data: bytes, sizes):
    """Cut a byte string into consecutive pieces of the given sizes (cycled), the way network reads do."""
    out, i, k = [], 0, 0
    while i < len(data):
        n = sizes[k % len(sizes)]
        out.append(data[i:i + n]); i += n; k += 1
    return out


def sse_bytes(model, pieces, usage=None, reasoning_pieces=(), ping_every=0, finish="stop"):
    """Build a recorded OpenAI-style stream (synthetic) from text pieces."""
    lines = []
    def ev(obj):
        lines.append("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")
    base = {"id": "chatcmpl-synthetic", "object": "chat.completion.chunk", "created": 1767225600, "model": model}
    ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
    for k, p in enumerate(reasoning_pieces):
        ev({**base, "choices": [{"index": 0, "delta": {"reasoning_content": p}, "finish_reason": None}]})
    for k, p in enumerate(pieces):
        if ping_every and k and k % ping_every == 0:
            lines.append(": ping\n\n")
        ev({**base, "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]})
    ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    if usage:
        ev({**base, "choices": [], "usage": usage})
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")
