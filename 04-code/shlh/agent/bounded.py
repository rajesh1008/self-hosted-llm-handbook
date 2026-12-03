"""Chapter 18 CPU reference: closed tool catalogue and a trusted approval boundary.

Only trusted host code may call the approval callback. The model supplies JSON proposals,
never authority. A fresh, private POSIX workspace is a precondition, not an OS sandbox.
"""
import hashlib
import json
import os
import re
import stat
import time
from dataclasses import dataclass

MAX_BYTES = 4096
MAX_MESSAGE = 16384
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\.txt\Z")
TOOLS = {
    "read_note": {"type": "object", "properties": {"name": {"type": "string", "pattern": NAME.pattern[:-2]+"$"}}, "required": ["name"], "additionalProperties": False},
    "create_draft": {"type": "object", "properties": {"name": {"type": "string", "pattern": NAME.pattern[:-2]+"$"}, "text": {"type": "string", "maxLength": MAX_BYTES}}, "required": ["name", "text"], "additionalProperties": False},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def parse(raw):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_MESSAGE:
        raise ValueError("invalid or oversized proposal")
    def bad_constant(_):
        raise ValueError("nonfinite JSON constant")
    v = json.loads(raw, object_pairs_hook=unique_object, parse_constant=bad_constant)
    if not isinstance(v, dict) or set(v) != {"tool", "arguments"}:
        raise ValueError("invalid proposal envelope")
    tool, args = v["tool"], v["arguments"]
    if not isinstance(tool, str) or tool not in TOOLS or not isinstance(args, dict) or set(args) != set(TOOLS[tool]["required"]):
        raise ValueError("unknown tool or invalid fields")
    if not isinstance(args["name"], str) or not NAME.fullmatch(args["name"]):
        raise ValueError("invalid leaf name")
    if tool == "create_draft" and (not isinstance(args["text"], str) or len(args["text"].encode("utf-8")) > MAX_BYTES):
        raise ValueError("invalid or oversized UTF-8 draft")
    return v


@dataclass(frozen=True)
class ApprovalRequest:
    run_id: str
    step: int
    workspace_device: int
    workspace_inode: int
    deadline_ns: int
    proposal_json: str
    catalogue_digest: str

    @property
    def fingerprint(self):
        return digest(vars(self))


class Workspace:
    def __init__(self, root):
        if os.name != "posix" or not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
            raise RuntimeError("POSIX descriptor-relative workspace required")
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        info = os.fstat(self.fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            os.close(self.fd)
            raise ValueError("workspace must be owned by this user and private")
        self.identity = (info.st_dev, info.st_ino)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        os.close(self.fd)

    def read(self, name):
        if not NAME.fullmatch(name):
            raise ValueError("invalid leaf name")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise ValueError("not a private, singly linked regular file")
            data = f.read(MAX_BYTES+1)
        if len(data) > MAX_BYTES:
            raise ValueError("oversized note")
        return data.decode("utf-8")

    def create(self, name, text):
        if not NAME.fullmatch(name) or len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError("invalid draft")
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        # An I/O failure after creation can leave a partial file. Never auto-retry or claim rollback.
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())


def run(workspace, proposals, *, run_id, max_steps=4, max_seconds=5.0, dry_run=True, approve=None, clock=time.monotonic_ns):
    """Execute a finite, already materialised proposal list (not an LLM loop).

    Approve is an out-of-band trusted callback returning this exact request fingerprint.
    No automatic retries. A cooperative deadline is not an interrupt for blocked I/O.
    """
    if type(proposals) not in (list, tuple) or type(max_steps) is not int or not 1 <= max_steps <= 32 or not 0 < max_seconds <= 60 or not isinstance(run_id, str) or not run_id:
        raise ValueError("invalid run limits")
    deadline = clock() + int(max_seconds * 1e9)
    events = []
    for idx, raw in enumerate(proposals):
        if idx >= max_steps or clock() >= deadline:
            events.append({"step": idx, "status": "budget_stop"})
            break
        event = {"step": idx}
        try:
            v = parse(raw)
        except (ValueError, TypeError, RecursionError, UnicodeError):
            events.append({**event, "status": "invalid_proposal"})
            continue
        tool, args = v["tool"], v["arguments"]
        event.update(tool=tool, proposal_digest=digest(v))
        if tool == "create_draft":
            request = ApprovalRequest(run_id, idx, *workspace.identity, deadline, canonical(v).decode(), digest(TOOLS))
            event["approval_digest"] = request.fingerprint
            if dry_run:
                events.append({**event, "status": "planned_no_write"})
                continue
            if approve is None or approve(request) != request.fingerprint:
                events.append({**event, "status": "denied"})
                continue
            if clock() >= deadline:
                events.append({**event, "status": "expired"})
                break
        try:
            if tool == "read_note":
                content = workspace.read(args["name"])
                events.append({**event, "status": "read", "untrusted_observation": content})
            else:
                workspace.create(args["name"], args["text"])
                events.append({**event, "status": "created"})
        except (OSError, ValueError):
            # Do not leak arbitrary paths or promise no write after an I/O failure.
            events.append({**event, "status": "io_failure_inspect_before_retry"})
            break
    return events
