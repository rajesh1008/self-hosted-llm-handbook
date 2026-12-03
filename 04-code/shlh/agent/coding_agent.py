"""Repository-scoped coding agent workflow: disposable git worktree, strict unified-diff
validation, effect-bound patch approval, and process-group supervised test execution.

Explicit security boundary:
  - Runs only on a disposable git worktree branched from a reviewed commit.
  - Validates unified diffs before any git apply: rejects path traversal, absolute paths,
    .git/ mutations, symlink targets, binary diffs, oversized patches, and out-of-scope paths.
  - Requires an out-of-band trusted human approval fingerprint bound to base commit, worktree
    inode, target files, and canonical patch SHA-256.
  - Executes only a reviewed static command vector with stripped environment, POSIX process
    group isolation (start_new_session=True + os.killpg teardown), POSIX rlimits (RLIMIT_CPU,
    RLIMIT_NOFILE), and byte-capped output capture.
  - Explicitly NOT an OS sandbox (macOS Seatbelt / Linux namespaces / container/microVM);
    target-OS sandbox enforcement remains a separate deployment control.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

MAX_PATCH_BYTES = 32768
MAX_PATCH_LINES = 400
MAX_WORKER_OUTPUT_BYTES = 16384
SAFE_REL_PATH = re.compile(r"^[A-Za-z0-9._/-]+\Z")


@dataclass(frozen=True)
class ValidatedPatch:
    target_files: tuple[str, ...]
    patch_sha256: str
    patch_bytes: int
    patch_lines: int
    raw_patch: str


@dataclass(frozen=True)
class PatchApprovalRequest:
    run_id: str
    base_commit: str
    worktree_device: int
    worktree_inode: int
    target_files: tuple[str, ...]
    patch_sha256: str
    deadline_ns: int

    @property
    def fingerprint(self) -> str:
        payload = {
            "run_id": self.run_id,
            "base_commit": self.base_commit,
            "worktree_device": self.worktree_device,
            "worktree_inode": self.worktree_inode,
            "target_files": list(self.target_files),
            "patch_sha256": self.patch_sha256,
            "deadline_ns": self.deadline_ns,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def _check_relative_repo_path(path_str: str, allowed_prefixes: tuple[str, ...], worktree: Path) -> str:
    if path_str.startswith(("a/", "b/")):
        path_str = path_str[2:]
    if not path_str or path_str.startswith("/") or "\\" in path_str:
        raise ValueError(f"absolute or backslash path rejected: {path_str!r}")
    if not SAFE_REL_PATH.fullmatch(path_str):
        raise ValueError(f"disallowed characters in patch path: {path_str!r}")
    parts = Path(path_str).parts
    if any(p in {"..", ".", ".git"} for p in parts):
        raise ValueError(f"traversal or .git path rejected: {path_str!r}")
    if not any(path_str == pref or path_str.startswith(pref.rstrip("/") + "/") for pref in allowed_prefixes):
        raise ValueError(f"path outside allowed repository scope: {path_str!r}")
    candidate = worktree / path_str
    # Reject symlink components anywhere along the path
    cur = worktree
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink component rejected: {path_str!r}")
    return path_str


def validate_unified_patch(
    raw_patch: str,
    *,
    worktree: Path,
    allowed_prefixes: tuple[str, ...] = ("src/", "tests/"),
) -> ValidatedPatch:
    """Strictly validate a unified diff before dry-run or human approval."""
    if not isinstance(raw_patch, str) or not raw_patch.strip():
        raise ValueError("empty patch")
    encoded = raw_patch.encode("utf-8")
    if len(encoded) > MAX_PATCH_BYTES:
        raise ValueError("patch exceeds maximum byte limit")
    lines = raw_patch.splitlines()
    if len(lines) > MAX_PATCH_LINES:
        raise ValueError("patch exceeds maximum line limit")

    targets: list[str] = []
    saw_hunk = False
    for line in lines:
        if line.startswith("GIT binary patch") or line.startswith("Binary files "):
            raise ValueError("binary patches are forbidden")
        if line.startswith("rename from ") or line.startswith("rename to ") or line.startswith("copy from "):
            raise ValueError("renames and copies require separate manual review")
        if line.startswith("--- ") or line.startswith("+++ "):
            spec = line[4:].split("\t", 1)[0].strip()
            if spec == "/dev/null":
                continue
            rel = _check_relative_repo_path(spec, allowed_prefixes, worktree)
            if rel not in targets:
                targets.append(rel)
        elif line.startswith("@@ "):
            saw_hunk = True

    if not targets or not saw_hunk:
        raise ValueError("patch must include at least one allowed target file and hunk")

    return ValidatedPatch(
        target_files=tuple(sorted(targets)),
        patch_sha256=hashlib.sha256(encoded).hexdigest(),
        patch_bytes=len(encoded),
        patch_lines=len(lines),
        raw_patch=raw_patch,
    )


class DisposableWorktree:
    """Manages an isolated git worktree checked out at a pinned commit."""

    def __init__(self, source_repo: Path, worktree_path: Path, *, commit: str = "HEAD") -> None:
        self.source_repo = Path(source_repo).resolve()
        self.worktree_path = Path(worktree_path).resolve()
        self.requested_commit = commit
        self.base_commit: str = ""
        self.identity: tuple[int, int] = (0, 0)

    def __enter__(self) -> "DisposableWorktree":
        self.base_commit = subprocess.check_output(
            ["git", "-C", str(self.source_repo), "rev-parse", "--verify", f"{self.requested_commit}^{{commit}}"],
            text=True,
        ).strip()
        subprocess.run(
            ["git", "-C", str(self.source_repo), "worktree", "add", "--detach", str(self.worktree_path), self.base_commit],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        st = os.stat(self.worktree_path)
        self.identity = (st.st_dev, st.st_ino)
        return self

    def __exit__(self, *_: Any) -> None:
        subprocess.run(
            ["git", "-C", str(self.source_repo), "worktree", "remove", "--force", str(self.worktree_path)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def apply_approved_patch(
        self,
        raw_patch: str,
        *,
        run_id: str,
        allowed_prefixes: tuple[str, ...] = ("src/", "tests/"),
        dry_run: bool = False,
        approve: Callable[[PatchApprovalRequest], str | None] | None = None,
        deadline_ns: int | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> dict[str, Any]:
        validated = validate_unified_patch(raw_patch, worktree=self.worktree_path, allowed_prefixes=allowed_prefixes)
        check = subprocess.run(
            ["git", "-C", str(self.worktree_path), "apply", "--check", "--unidiff-zero", "-"],
            input=validated.raw_patch.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if check.returncode != 0:
            return {
                "status": "patch_check_failed",
                "target_files": list(validated.target_files),
                "patch_sha256": validated.patch_sha256,
            }

        dl = deadline_ns if deadline_ns is not None else clock() + int(30e9)
        req = PatchApprovalRequest(
            run_id=run_id,
            base_commit=self.base_commit,
            worktree_device=self.identity[0],
            worktree_inode=self.identity[1],
            target_files=validated.target_files,
            patch_sha256=validated.patch_sha256,
            deadline_ns=dl,
        )
        if dry_run:
            return {
                "status": "planned_no_apply",
                "approval_digest": req.fingerprint,
                "target_files": list(validated.target_files),
                "patch_sha256": validated.patch_sha256,
            }
        if approve is None or approve(req) != req.fingerprint:
            return {
                "status": "denied",
                "approval_digest": req.fingerprint,
                "target_files": list(validated.target_files),
                "patch_sha256": validated.patch_sha256,
            }
        if clock() >= dl:
            return {"status": "expired_after_approval", "approval_digest": req.fingerprint}

        res = subprocess.run(
            ["git", "-C", str(self.worktree_path), "apply", "--unidiff-zero", "-"],
            input=validated.raw_patch.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if res.returncode != 0:
            return {
                "status": "apply_failed_inspect_worktree",
                "approval_digest": req.fingerprint,
                "patch_sha256": validated.patch_sha256,
            }
        return {
            "status": "applied",
            "approval_digest": req.fingerprint,
            "target_files": list(validated.target_files),
            "patch_sha256": validated.patch_sha256,
        }


def run_supervised_worker(
    argv: tuple[str, ...],
    *,
    cwd: Path,
    timeout_seconds: float = 5.0,
    cpu_seconds: int = 5,
    max_open_files: int = 128,
    max_output_bytes: int = MAX_WORKER_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Execute a static reviewed command vector inside a dedicated POSIX process group with rlimits.

    On timeout, sends SIGTERM then SIGKILL to the entire process group (os.killpg), preventing
    orphaned child processes spawned by untrusted test hooks. Explicitly strips ambient credentials.
    """
    if not isinstance(argv, tuple) or not argv or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("reviewed static argv tuple required")
    if not 0 < timeout_seconds <= 60:
        raise ValueError("invalid worker timeout")

    minimal_env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "LC_ALL": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
    }

    def _apply_rlimits() -> None:
        if resource is not None and os.name == "posix":
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            except (ValueError, OSError):
                pass
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                target = min(max_open_files, hard) if hard != resource.RLIM_INFINITY else max_open_files
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            except (ValueError, OSError):
                pass

    proc = subprocess.Popen(
        list(argv),
        cwd=str(cwd),
        env=minimal_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name == "posix"),
        preexec_fn=_apply_rlimits if os.name == "posix" else None,
    )
    timed_out = False
    try:
        out_b, err_b = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                out_b, err_b = proc.communicate(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out_b, err_b = proc.communicate(timeout=1.0)
        else:  # pragma: no cover
            proc.kill()
            out_b, err_b = proc.communicate()

    stdout_truncated = len(out_b) > max_output_bytes
    stderr_truncated = len(err_b) > max_output_bytes
    return {
        "status": "timeout_pgroup_killed" if timed_out else ("pass" if proc.returncode == 0 else "fail"),
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "stdout": out_b[:max_output_bytes].decode("utf-8", errors="replace"),
        "stderr": err_b[:max_output_bytes].decode("utf-8", errors="replace"),
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
        "isolation_boundary": "posix_pgroup_rlimit_minimal_env_not_os_sandbox",
    }
