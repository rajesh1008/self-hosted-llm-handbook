"""Minimal FastAPI alternative for "ask the policy": one streaming endpoint as server-sent events, for a
browser or another program. NOT EXECUTED in the book's build environment (FastAPI is not installed there);
written against FastAPI's documented SSE support (fastapi.sse, added in 0.135.0).

Run on a Mac (Lab 15.2 part C):
    uv run fastapi run apps/ask_policy/fastapi_app.py --host 127.0.0.1 --port 8600

Sessions are kept in a dictionary keyed by an id the client sends; a real deployment needs an
authenticated user per session (Chapter 83). This app is for one person's machine.
"""
import os, sys, time
from typing import Iterable
from fastapi import FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from shlh.app.core import ChatSession
from shlh.app.store import Store, export_markdown
from persona import profile

BASE_URL = os.environ.get("ASK_POLICY_URL", "http://127.0.0.1:11434")
API = os.environ.get("ASK_POLICY_API", "ollama")
STORE = Store(os.path.expanduser("~/Library/Application Support/ask-policy/api.sqlite"), shared=True)
SESSIONS: dict[str, ChatSession] = {}
app = FastAPI(title="ask the policy")


class Question(BaseModel):
    session_id: str
    text: str


@app.post("/ask", response_class=EventSourceResponse)
def ask(q: Question) -> Iterable[ServerSentEvent]:
    chat = SESSIONS.setdefault(q.session_id, ChatSession(BASE_URL, profile(), STORE, api=API,
                                                         session_id=q.session_id, title="Policy questions"))
    for piece in chat.ask(q.text):                 # a sync generator; FastAPI runs it off the event loop
        yield ServerSentEvent(data={"text": piece}, event="delta")
    r, rec = chat.last
    yield ServerSentEvent(data={"prompt_tokens": rec.prompt_tokens, "cached_tokens": rec.cached_tokens,
                                "completion_tokens": rec.completion_tokens, "ttft_s": rec.ttft_s,
                                "profile": rec.profile_fingerprint}, event="usage")
    yield ServerSentEvent(raw_data="[DONE]", event="done")


@app.get("/sessions/{sid}/export.md")
def export(sid: str) -> str:
    if STORE.session(sid) is None:
        raise HTTPException(404)
    return export_markdown(STORE, sid)
