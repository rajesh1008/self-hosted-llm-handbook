"""Persistence for a private chat application: SQLite on the user's own disk, export to JSON and Markdown,
import with verification, and a retention purge.

Every assistant message carries its request record: the generation-profile fingerprint (Chapter 14), the
model and template digests from the model lock (Chapter 10), the engine and its version, token counts the
engine reported, and timings. A transcript without those fields cannot be explained later.
"""
import hashlib, json, sqlite3, time, threading
from dataclasses import dataclass, asdict, field

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, title TEXT, persona TEXT, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS messages (
  session_id TEXT, seq INTEGER, role TEXT, content TEXT, reasoning TEXT, created REAL, record TEXT,
  PRIMARY KEY (session_id, seq));
"""

RECORD_FIELDS = ("profile_fingerprint", "model_digest", "template_digest", "engine", "engine_version",
                 "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "finish_reason",
                 "ttft_s", "total_s", "history_policy", "messages_sent", "estimated_prompt_tokens")


@dataclass
class RequestRecord:
    profile_fingerprint: str
    model_digest: str
    template_digest: str
    engine: str
    engine_version: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str = ""
    ttft_s: float = 0.0
    total_s: float = 0.0
    history_policy: str = ""
    messages_sent: int = 0
    estimated_prompt_tokens: int = 0


class Store:
    def __init__(self, path=":memory:", shared=False):
        # shared=True lets one connection be used from the worker threads a UI framework runs scripts on;
        # writes are still serialised by SQLite, and each write is one transaction.
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=not shared)
        self.db.executescript(SCHEMA)

    def new_session(self, sid, title, persona, now=None):
        now = time.time() if now is None else now
        self.db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, title, persona, now, now))
        self.db.commit()

    def add(self, sid, role, content, reasoning="", record=None, now=None):
        now = time.time() if now is None else now
        seq = self.db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM messages WHERE session_id=?", (sid,)).fetchone()[0]
        rec = json.dumps(asdict(record), sort_keys=True) if isinstance(record, RequestRecord) else (json.dumps(record, sort_keys=True) if record else None)
        with self.db:
            self.db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)", (sid, seq, role, content, reasoning, now, rec))
            self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid))
        return seq

    def add_turn(self, sid, question, answer, reasoning, record):
        """Commit a complete pair atomically; roll back on either insertion failure.

        The lock serialises calls to this method on this Store instance, not arbitrary
        direct SQL or concurrent methods in other threads/processes.
        """
        now = time.time()
        rec = json.dumps(asdict(record), sort_keys=True)
        with self.lock, self.db:
            if self.db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone() is None:
                raise ValueError("unknown session")
            seq = self.db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM messages WHERE session_id=?", (sid,)).fetchone()[0]
            self.db.executemany("INSERT INTO messages VALUES (?,?,?,?,?,?,?)", [
                (sid, seq, "user", question, "", now, None),
                (sid, seq + 1, "assistant", answer, reasoning, now, rec)])
            self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid))

    def messages(self, sid):
        rows = self.db.execute("SELECT seq, role, content, reasoning, created, record FROM messages "
                               "WHERE session_id=? ORDER BY seq", (sid,)).fetchall()
        return [{"seq": s, "role": r, "content": c, "reasoning": rs, "created": t,
                 "record": json.loads(rec) if rec else None} for s, r, c, rs, t, rec in rows]

    def session(self, sid):
        r = self.db.execute("SELECT id, title, persona, created, updated FROM sessions WHERE id=?", (sid,)).fetchone()
        return dict(zip(("id", "title", "persona", "created", "updated"), r)) if r else None

    def purge_older_than(self, cutoff):
        """Delete sessions whose last update is before cutoff (seconds since the epoch). Returns the count."""
        ids = [r[0] for r in self.db.execute("SELECT id FROM sessions WHERE updated < ?", (cutoff,))]
        with self.db:
            for sid in ids:
                self.db.execute("DELETE FROM messages WHERE session_id=?", (sid,))
                self.db.execute("DELETE FROM sessions WHERE id=?", (sid,))
        return len(ids)


def export_json(store, sid, include_reasoning=False):
    s = store.session(sid)
    msgs = store.messages(sid)
    if not include_reasoning:
        for m in msgs:
            m["reasoning"] = ""
    body = {"format": "shlh-chat-export/1", "session": s, "messages": msgs}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    body["sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    return json.dumps(body, ensure_ascii=False, indent=1, sort_keys=True)


def import_json(store, text):
    body = json.loads(text)
    digest = body.pop("sha256")
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if hashlib.sha256(canon.encode()).hexdigest() != digest:
        raise ValueError("export digest does not match its content")
    s = body["session"]
    store.new_session(s["id"], s["title"], s["persona"], now=s["created"])
    for m in body["messages"]:
        store.add(s["id"], m["role"], m["content"], m["reasoning"], m["record"], now=m["created"])
    store.db.execute("UPDATE sessions SET updated=? WHERE id=?", (s["updated"], s["id"]))
    store.db.commit()
    return s["id"]


def export_markdown(store, sid):
    s = store.session(sid)
    lines = [f"# {s['title']}", "", f"Persona: {s['persona']}", ""]
    for m in store.messages(sid):
        who = {"user": "Question", "assistant": "Answer", "system": "System"}.get(m["role"], m["role"])
        lines += [f"## {who} {m['seq'] // 2 + 1}" if m["role"] == "user" else f"### {who}", "", m["content"], ""]
        if m["record"]:
            r = m["record"]
            lines += [f"<sub>profile {r.get('profile_fingerprint')} · model {str(r.get('model_digest'))[:12]} · "
                      f"{r.get('prompt_tokens')} prompt tokens ({r.get('cached_tokens')} cached) · "
                      f"{r.get('completion_tokens')} output · first token {r.get('ttft_s')} s</sub>", ""]
    return "\n".join(lines)
