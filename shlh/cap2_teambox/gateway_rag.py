"""LAN/WireGuard gateway verifier, project-ACL team RAG, governed agent, and usage ledger.

Implements Reference Architectures 5 and 6 for Nilgiri Labs:
- Reverse-proxy & WireGuard/TLS gateway hygiene audit (closing Ch 7, 15, 20 bugs).
- Hybrid lexical + vector + RRF RAG index with strict PRE-RETRIEVAL project ACLs
  (with a contrasting diagnostic mode exposing post-filter top-k starvation/leakage).
- 4-tier governed coding & workflow agent policy (read-only, bounded worktree edit,
  human-approval gate, hard deny, plus step/token/doom-loop budgets).
- Lightweight SQLite per-user token usage & frontier-budget ledger.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. LAN + WireGuard + TLS Reverse-Proxy AI Gateway Hygiene Auditor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GatewayConfig:
    """Declarative configuration for Nilgiri Labs' Caddy + WireGuard AI gateway."""

    engine_bind_hosts: Tuple[str, ...] = ("127.0.0.1",)
    proxy_bind_interfaces: Tuple[str, ...] = ("192.168.40.10", "10.88.0.1")
    public_wan_exposed: bool = False
    tls_min_version: str = "1.3"
    wireguard_enabled: bool = True
    auth_mode: str = "per_user_bearer_and_wg_peer"
    per_user_max_inflight: int = 2
    hard_max_tokens_cap: int = 4096
    sse_flush_interval_ms: int = -1       # -1 in Caddy disables response buffering
    stop_token_guard_enabled: bool = True # Prevents Ch 7 ChatML runaway
    egress_allowlist_only: bool = True
    audit_ledger_enabled: bool = True
    frontier_monthly_budget_usd: float = 800.0


@dataclass
class GatewayAuditResult:
    """Outcome of auditing Nilgiri's LAN/VPN reverse-proxy gateway."""

    passed: bool
    checks_passed: int
    checks_total: int
    findings: List[Dict[str, str]]


def audit_gateway_config(cfg: GatewayConfig) -> GatewayAuditResult:
    """Verify 10 non-negotiable security and reliability controls on the team gateway."""
    findings: List[Dict[str, str]] = []

    def check(cid: str, ok: bool, detail: str) -> None:
        findings.append({"id": cid, "status": "PASS" if ok else "FAIL", "detail": detail})

    loopback_ok = all(h in ("127.0.0.1", "::1", "localhost") for h in cfg.engine_bind_hosts) and len(cfg.engine_bind_hosts) > 0
    check("GW-01_engine_loopback", loopback_ok, f"Engine bind hosts={cfg.engine_bind_hosts}; must be loopback only.")

    no_wan_ok = (not cfg.public_wan_exposed) and ("0.0.0.0" not in cfg.proxy_bind_interfaces)
    check("GW-02_no_wan_wildcard", no_wan_ok, f"Proxy binds={cfg.proxy_bind_interfaces}, public_wan={cfg.public_wan_exposed}.")

    tls_ok = cfg.tls_min_version in ("1.2", "1.3")
    check("GW-03_tls_enforced", tls_ok, f"TLS min version={cfg.tls_min_version} (require >= 1.2; 1.3 recommended).")

    wg_ok = cfg.wireguard_enabled and any(ip.startswith("10.") or ip.startswith("100.") for ip in cfg.proxy_bind_interfaces)
    check("GW-04_wireguard_vpn", wg_ok, f"WireGuard enabled={cfg.wireguard_enabled}; remote engineers use encrypted VPN tunnel.")

    auth_ok = cfg.auth_mode in ("oidc", "mtls", "per_user_bearer", "per_user_bearer_and_wg_peer")
    check("GW-05_per_user_auth", auth_ok, f"Auth mode={cfg.auth_mode}; shared team API keys forbidden.")

    conc_ok = 1 <= cfg.per_user_max_inflight <= 2
    check("GW-06_user_concurrency_cap", conc_ok, f"Per-user max in-flight={cfg.per_user_max_inflight} (require 1-2).")

    tok_cap_ok = 256 <= cfg.hard_max_tokens_cap <= 8192
    check("GW-07_max_tokens_cap", tok_cap_ok, f"Hard max_tokens cap={cfg.hard_max_tokens_cap}.")

    sse_ok = cfg.sse_flush_interval_ms <= 0
    check("GW-08_sse_unbuffered", sse_ok, f"SSE flush_interval_ms={cfg.sse_flush_interval_ms} (<=0 prevents UTF-8 split stalls).")

    stop_ok = cfg.stop_token_guard_enabled and cfg.egress_allowlist_only
    check("GW-09_stop_and_egress_guard", stop_ok, f"Stop-token guard={cfg.stop_token_guard_enabled}, egress allowlist={cfg.egress_allowlist_only}.")

    ledger_ok = cfg.audit_ledger_enabled and 0.0 < cfg.frontier_monthly_budget_usd <= 2000.0
    check("GW-10_ledger_and_budget_cap", ledger_ok, f"Ledger={cfg.audit_ledger_enabled}, frontier cap=USD {cfg.frontier_monthly_budget_usd:.2f}/mo.")

    passed_n = sum(1 for f in findings if f["status"] == "PASS")
    return GatewayAuditResult(
        passed=(passed_n == len(findings)),
        checks_passed=passed_n,
        checks_total=len(findings),
        findings=findings,
    )


# ---------------------------------------------------------------------------
# 2. Shared Local Team RAG with Project-Level ACLs (Ref Arch 5)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _deterministic_embed(text: str, dims: int = 64) -> List[float]:
    """Deterministic lightweight hashed n-gram embedding for T0 CPU verification."""
    vec = [0.0] * dims
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
        # Add bigram-like sub-feature for semantic overlap
        idx2 = int.from_bytes(digest[3:5], "big") % dims
        vec[idx2] += 0.5 * sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class RagDocument:
    """Chunked team artefact indexed with project-level ACL and provenance."""

    doc_id: str
    project_id: str
    acl_groups: Tuple[str, ...]       # e.g. ("eng-all",) or ("proj-finops", "founders")
    repo: str
    file_path: str
    commit_sha: str
    line_start: int
    line_end: int
    title: str
    content: str

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]


@dataclass
class RagQueryResult:
    """Result of an ACL-enforced hybrid retrieval query."""

    query: str
    user_id: str
    user_groups: Tuple[str, ...]
    filter_mode: str                  # "pre_filter" (safe) or "post_filter" (buggy demo)
    requested_top_k: int
    returned_docs: List[Dict[str, object]]
    acl_violations: int
    starved: bool


class TeamRagIndex:
    """Hybrid BM25 + dense cosine + RRF local RAG index with project-level ACLs."""

    def __init__(self) -> None:
        self._docs: Dict[str, RagDocument] = {}
        self._tokens: Dict[str, Counter[str]] = {}
        self._vectors: Dict[str, List[float]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._avg_len: float = 1.0

    def upsert(self, docs: Iterable[RagDocument]) -> Dict[str, int]:
        """Incrementally index new/modified chunks by SHA-256 fingerprint."""
        added = 0
        updated = 0
        unchanged = 0
        for doc in docs:
            existing = self._docs.get(doc.doc_id)
            if existing is not None and existing.content_sha256 == doc.content_sha256 and existing.acl_groups == doc.acl_groups:
                unchanged += 1
                continue
            if existing is None:
                added += 1
            else:
                updated += 1
            self._docs[doc.doc_id] = doc
            toks = _tokenize(doc.title + " " + doc.content)
            self._tokens[doc.doc_id] = Counter(toks)
            self._vectors[doc.doc_id] = _deterministic_embed(doc.title + " " + doc.content)
        self._rebuild_stats()
        return {"added": added, "updated": updated, "unchanged": unchanged, "total": len(self._docs)}

    def delete(self, doc_id: str) -> bool:
        if doc_id in self._docs:
            del self._docs[doc_id]
            del self._tokens[doc_id]
            del self._vectors[doc_id]
            self._rebuild_stats()
            return True
        return False

    def _rebuild_stats(self) -> None:
        self._doc_freq = Counter()
        total_len = 0
        for c in self._tokens.values():
            total_len += sum(c.values())
            for term in c:
                self._doc_freq[term] += 1
        self._avg_len = total_len / max(1, len(self._tokens))

    def _bm25_score(self, q_tokens: List[str], doc_id: str, k1: float = 1.5, b: float = 0.75) -> float:
        tf_map = self._tokens[doc_id]
        doc_len = sum(tf_map.values())
        n_docs = len(self._docs)
        score = 0.0
        for term in q_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = self._doc_freq.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, self._avg_len)))
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    @staticmethod
    def _is_authorised(doc: RagDocument, user_groups: Set[str]) -> bool:
        return bool(user_groups.intersection(doc.acl_groups))

    def query(
        self,
        query_text: str,
        user_id: str,
        user_groups: Sequence[str],
        top_k: int = 3,
        project_filter: Optional[str] = None,
        filter_mode: str = "pre_filter",
        rrf_k: int = 60,
    ) -> RagQueryResult:
        """Run hybrid BM25 + dense RRF retrieval with strict pre-retrieval ACL filtering."""
        if filter_mode not in ("pre_filter", "post_filter"):
            raise ValueError(f"Unsupported filter_mode: {filter_mode}")
        ug_set = set(user_groups)
        q_tokens = _tokenize(query_text)
        q_vec = _deterministic_embed(query_text)

        if filter_mode == "pre_filter":
            candidate_ids = [
                did
                for did, doc in self._docs.items()
                if self._is_authorised(doc, ug_set)
                and (project_filter is None or doc.project_id == project_filter)
            ]
        else:
            # Deliberate anti-pattern: rank across ALL projects first, then drop after top_k!
            candidate_ids = [
                did
                for did, doc in self._docs.items()
                if (project_filter is None or doc.project_id == project_filter)
            ]

        bm25_ranked = sorted(candidate_ids, key=lambda d: (-self._bm25_score(q_tokens, d), d))
        vec_ranked = sorted(candidate_ids, key=lambda d: (-_cosine(q_vec, self._vectors[d]), d))

        bm25_pos = {d: rank + 1 for rank, d in enumerate(bm25_ranked)}
        vec_pos = {d: rank + 1 for rank, d in enumerate(vec_ranked)}

        rrf_scores = {
            d: (1.0 / (rrf_k + bm25_pos[d])) + (1.0 / (rrf_k + vec_pos[d]))
            for d in candidate_ids
        }
        fused = sorted(candidate_ids, key=lambda d: (-rrf_scores[d], d))[:top_k]

        results: List[Dict[str, object]] = []
        acl_violations = 0
        for did in fused:
            doc = self._docs[did]
            if not self._is_authorised(doc, ug_set):
                if filter_mode == "post_filter":
                    # Filtered out AFTER top_k truncation -> starves user results!
                    continue
                acl_violations += 1
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "project_id": doc.project_id,
                    "repo": doc.repo,
                    "file_path": doc.file_path,
                    "commit_sha": doc.commit_sha,
                    "lines": f"{doc.line_start}-{doc.line_end}",
                    "rrf_score": round(rrf_scores[did], 6),
                    "title": doc.title,
                    "acl_groups": list(doc.acl_groups),
                }
            )

        authorised_total = sum(
            1
            for doc in self._docs.values()
            if self._is_authorised(doc, ug_set)
            and (project_filter is None or doc.project_id == project_filter)
        )
        starved = len(results) < min(top_k, authorised_total)

        return RagQueryResult(
            query=query_text,
            user_id=user_id,
            user_groups=tuple(user_groups),
            filter_mode=filter_mode,
            requested_top_k=top_k,
            returned_docs=results,
            acl_violations=acl_violations,
            starved=starved,
        )


def build_nilgiri_corpus() -> List[RagDocument]:
    """Synthetic Nilgiri Labs docs, specs, ADRs, and code chunks across 4 projects."""
    return [
        RagDocument(
            doc_id="core-01",
            project_id="core-cli",
            acl_groups=("eng-all",),
            repo="nilgiri/cli",
            file_path="src/stream/sse_parser.py",
            commit_sha="a81f90c",
            line_start=14,
            line_end=68,
            title="Incremental UTF-8 SSE parser for Tamil and VPN split reads",
            content="Uses codecs.getincrementaldecoder utf-8 to hold incomplete 3-byte Tamil sequences across TCP segments over WireGuard VPN.",
        ),
        RagDocument(
            doc_id="core-02",
            project_id="core-cli",
            acl_groups=("eng-all",),
            repo="nilgiri/cli",
            file_path="docs/adr/ADR-004-stop-tokens.md",
            commit_sha="a81f90c",
            line_start=1,
            line_end=42,
            title="ADR-004 ChatML stop-token guard and commit message cap",
            content="Pin im_end stop tokens in gateway and assert zero special tokens in diff summaries to prevent 512-token runaway replies.",
        ),
        RagDocument(
            doc_id="core-03",
            project_id="core-cli",
            acl_groups=("eng-all",),
            repo="nilgiri/cli",
            file_path="docs/runbooks/diff-context-limit.md",
            commit_sha="b42d11e",
            line_start=1,
            line_end=55,
            title="16k context window for large PR diff summarisation",
            content="Large PR diffs exceeded 4096 tokens on 32.4 percent of requests; helper persona sets num_ctx 16384 with prompt_eval_count guard.",
        ),
        RagDocument(
            doc_id="finops-01",
            project_id="client-finops",
            acl_groups=("proj-finops", "founders"),
            repo="nilgiri/client-finops",
            file_path="specs/billing-reconciliation.md",
            commit_sha="c9012ef",
            line_start=10,
            line_end=88,
            title="Client-A FinOps billing reconciliation schema and NDA fee schedule",
            content="Confidential Client-A billing schema: hourly compute rebate 14 percent, webhook signing key rotation every 30 days via WireGuard bastion.",
        ),
        RagDocument(
            doc_id="finops-02",
            project_id="client-finops",
            acl_groups=("proj-finops", "founders"),
            repo="nilgiri/client-finops",
            file_path="src/webhook/verify.py",
            commit_sha="c9012ef",
            line_start=1,
            line_end=45,
            title="HMAC-SHA256 webhook signature verification for Client-A billing",
            content="Verifies billing webhook signatures with constant-time hmac.compare_digest and replay timestamp window of 300 seconds.",
        ),
        RagDocument(
            doc_id="finops-03",
            project_id="client-finops",
            acl_groups=("proj-finops", "founders"),
            repo="nilgiri/client-finops",
            file_path="specs/billing-wireguard-egress.md",
            commit_sha="c9012ef",
            line_start=1,
            line_end=30,
            title="Client-A billing data zero-egress requirement",
            content="All Client-A billing specs and webhook logs stay strictly on the Coimbatore Mac Studio; frontier API escalation is blocked for this project.",
        ),
        RagDocument(
            doc_id="hr-01",
            project_id="internal-hr",
            acl_groups=("founders",),
            repo="nilgiri/ops-private",
            file_path="finance/payroll-2026.md",
            commit_sha="f0012aa",
            line_start=1,
            line_end=25,
            title="Nilgiri Labs 2026 founder equity and salary bands",
            content="Founder-only payroll schedule, Coimbatore office lease renewal terms, and October 2026 USD 55000 monthly revenue statement.",
        ),
        RagDocument(
            doc_id="infra-01",
            project_id="team-infra",
            acl_groups=("eng-all",),
            repo="nilgiri/teambox-infra",
            file_path="caddy/Caddyfile",
            commit_sha="d3318b9",
            line_start=1,
            line_end=60,
            title="Caddy reverse proxy TLS and WireGuard billing/usage logging",
            content="Binds strictly to LAN 192.168.40.10 and WireGuard 10.88.0.1 with flush_interval -1 for SSE streaming and per-user token billing ledger.",
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Governed Team Coding & Workflow Agent (Ref Arch 6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentToolRequest:
    """One proposed tool call emitted by a team coding agent."""

    tool_name: str
    target_path: Optional[str] = None
    command: Optional[str] = None
    lines_changed: int = 0
    project_id: str = "core-cli"
    step_index: int = 1
    cumulative_tokens: int = 2000
    consecutive_same_errors: int = 0


@dataclass(frozen=True)
class AgentDecision:
    """Governance verdict for a proposed agent tool call."""

    tier: str       # TIER_0_AUTO_READ, TIER_1_AUTO_WORKTREE, TIER_2_HUMAN_APPROVAL, TIER_3_DENY
    action: str     # ALLOW, REQUIRE_APPROVAL, DENY, ABORT_BUDGET
    reason: str


class GovernedAgentPolicy:
    """4-tier governance policy for Nilgiri Labs' shared coding/workflow agent."""

    READ_ONLY_TOOLS = frozenset({"rag_search", "read_file", "git_diff", "git_status", "run_pytest_sandbox"})
    WORKTREE_EDIT_TOOLS = frozenset({"edit_file", "create_test_file", "format_code"})
    APPROVAL_REQUIRED_TOOLS = frozenset({"git_push", "create_pr", "install_dep", "run_migration", "escalate_frontier_api"})
    FORBIDDEN_PATH_FRAGMENTS = (".env", "id_rsa", "id_ed25519", ".aws", "secrets/", "/etc/", "..")
    FORBIDDEN_CMD_PATTERNS = ("rm -rf", "curl ", "wget ", "git push --force", "git push -f", "sudo ", "chmod 777")
    ZERO_EGRESS_PROJECTS = frozenset({"client-finops", "internal-hr"})

    def __init__(
        self,
        max_steps: int = 15,
        max_cumulative_tokens: int = 60_000,
        max_edit_lines: int = 250,
        max_consecutive_errors: int = 3,
    ) -> None:
        self.max_steps = max_steps
        self.max_cumulative_tokens = max_cumulative_tokens
        self.max_edit_lines = max_edit_lines
        self.max_consecutive_errors = max_consecutive_errors

    def evaluate(self, req: AgentToolRequest) -> AgentDecision:
        # 1. Step, token, and doom-loop circuit breakers
        if req.step_index > self.max_steps:
            return AgentDecision("TIER_3_DENY", "ABORT_BUDGET", f"Step {req.step_index} exceeds max_steps={self.max_steps}.")
        if req.cumulative_tokens > self.max_cumulative_tokens:
            return AgentDecision("TIER_3_DENY", "ABORT_BUDGET", f"Tokens {req.cumulative_tokens} exceed cap {self.max_cumulative_tokens}.")
        if req.consecutive_same_errors >= self.max_consecutive_errors:
            return AgentDecision("TIER_3_DENY", "ABORT_BUDGET", f"Doom-loop breaker tripped after {req.consecutive_same_errors} identical errors.")

        # 2. Hard-deny checks on paths and shell commands
        if req.target_path:
            low_path = req.target_path.lower()
            for frag in self.FORBIDDEN_PATH_FRAGMENTS:
                if frag in low_path:
                    return AgentDecision("TIER_3_DENY", "DENY", f"Path '{req.target_path}' matches forbidden fragment '{frag}'.")
        if req.command:
            low_cmd = req.command.lower()
            for pat in self.FORBIDDEN_CMD_PATTERNS:
                if pat in low_cmd:
                    return AgentDecision("TIER_3_DENY", "DENY", f"Command matches forbidden pattern '{pat.strip()}'.")

        # 3. Project zero-egress boundary on frontier escalation
        if req.tool_name == "escalate_frontier_api" and req.project_id in self.ZERO_EGRESS_PROJECTS:
            return AgentDecision("TIER_3_DENY", "DENY", f"Project '{req.project_id}' forbids outbound frontier API escalation.")

        # 4. Tier routing
        if req.tool_name in self.READ_ONLY_TOOLS:
            return AgentDecision("TIER_0_AUTO_READ", "ALLOW", "Read-only / sandboxed verification tool auto-allowed.")
        if req.tool_name in self.WORKTREE_EDIT_TOOLS:
            if req.lines_changed > self.max_edit_lines:
                return AgentDecision(
                    "TIER_2_HUMAN_APPROVAL",
                    "REQUIRE_APPROVAL",
                    f"Diff size {req.lines_changed} lines exceeds auto-edit cap ({self.max_edit_lines}); human review required.",
                )
            return AgentDecision("TIER_1_AUTO_WORKTREE", "ALLOW", "Bounded edit inside isolated feature worktree auto-allowed.")
        if req.tool_name in self.APPROVAL_REQUIRED_TOOLS:
            return AgentDecision("TIER_2_HUMAN_APPROVAL", "REQUIRE_APPROVAL", f"Tool '{req.tool_name}' requires explicit engineer approval.")

        return AgentDecision("TIER_3_DENY", "DENY", f"Unregistered tool '{req.tool_name}' denied by default-closed policy.")


# ---------------------------------------------------------------------------
# 4. Lightweight Per-User Token Usage Ledger (SQLite WAL)
# ---------------------------------------------------------------------------

class UsageLedger:
    """Append-only SQLite token, latency, and frontier-budget ledger."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS usage_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_utc INTEGER NOT NULL,
        user_id TEXT NOT NULL,
        route TEXT NOT NULL,
        model_id TEXT NOT NULL,
        project_id TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL,
        cached_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        ttft_ms REAL NOT NULL,
        total_ms REAL NOT NULL,
        status TEXT NOT NULL,
        actual_cost_usd REAL NOT NULL,
        shadow_frontier_usd REAL NOT NULL,
        profile_fingerprint TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_usage_user ON usage_events(user_id);
    CREATE INDEX IF NOT EXISTS idx_usage_route ON usage_events(route);
    """

    def __init__(self, db_path: str | Path = ":memory:", frontier_budget_usd: float = 800.0) -> None:
        self.db_path = str(db_path)
        self.frontier_budget_usd = frontier_budget_usd
        self._conn = sqlite3.connect(self.db_path)
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.executescript(self.SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def record(
        self,
        *,
        user_id: str,
        route: str,
        model_id: str,
        project_id: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        ttft_ms: float,
        total_ms: float,
        status: str = "ok",
        actual_cost_usd: float = 0.0,
        profile_fingerprint: str = "nilgiri-v1-a4f9",
        ts_utc: Optional[int] = None,
    ) -> int:
        """Insert one gateway request record; computes shadow frontier API equivalent."""
        if prompt_tokens < 0 or cached_tokens < 0 or completion_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        if cached_tokens > prompt_tokens:
            raise ValueError("cached_tokens cannot exceed prompt_tokens.")
        uncached = prompt_tokens - cached_tokens
        # Illustrative Ch 1 frontier tier: USD 10 uncached / 1 cached / 50 output per Mtok
        shadow_usd = (uncached * 10.0 + cached_tokens * 1.0 + completion_tokens * 50.0) / 1_000_000.0
        now_ts = int(time.time()) if ts_utc is None else int(ts_utc)
        cur = self._conn.execute(
            """
            INSERT INTO usage_events (
                ts_utc, user_id, route, model_id, project_id,
                prompt_tokens, cached_tokens, completion_tokens,
                ttft_ms, total_ms, status, actual_cost_usd,
                shadow_frontier_usd, profile_fingerprint
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_ts, user_id, route, model_id, project_id,
                prompt_tokens, cached_tokens, completion_tokens,
                ttft_ms, total_ms, status, actual_cost_usd,
                round(shadow_usd, 6), profile_fingerprint,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def summarize(self) -> Dict[str, object]:
        """Return per-user, per-route, and frontier-budget health summary."""
        per_user: Dict[str, Dict[str, object]] = {}
        rows = self._conn.execute(
            """
            SELECT user_id,
                   COUNT(*),
                   SUM(prompt_tokens),
                   SUM(cached_tokens),
                   SUM(completion_tokens),
                   SUM(actual_cost_usd),
                   SUM(shadow_frontier_usd),
                   AVG(ttft_ms)
            FROM usage_events
            GROUP BY user_id
            ORDER BY user_id
            """
        ).fetchall()
        for uid, cnt, pt, ct, out_t, act, shad, avg_ttft in rows:
            per_user[uid] = {
                "requests": cnt,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "completion_tokens": out_t,
                "actual_cost_usd": round(act, 4),
                "shadow_frontier_usd": round(shad, 4),
                "avg_ttft_ms": round(avg_ttft, 2),
            }

        route_rows = self._conn.execute(
            """
            SELECT route, COUNT(*), SUM(actual_cost_usd), SUM(shadow_frontier_usd)
            FROM usage_events
            GROUP BY route
            ORDER BY route
            """
        ).fetchall()
        per_route = {
            r: {"requests": c, "actual_cost_usd": round(a, 4), "shadow_frontier_usd": round(s, 4)}
            for r, c, a, s in route_rows
        }

        totals = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(actual_cost_usd), 0.0), COALESCE(SUM(shadow_frontier_usd), 0.0) FROM usage_events"
        ).fetchone()
        total_req, total_actual, total_shadow = totals
        frontier_spend = per_route.get("frontier_api", {}).get("actual_cost_usd", 0.0)
        budget_util_pct = round(100.0 * frontier_spend / max(1.0, self.frontier_budget_usd), 2)
        local_req = sum(v["requests"] for k, v in per_route.items() if k != "frontier_api")

        return {
            "total_requests": total_req,
            "local_request_share_pct": round(100.0 * local_req / max(1, total_req), 2),
            "total_actual_usd": round(total_actual, 4),
            "total_shadow_frontier_usd": round(total_shadow, 4),
            "estimated_api_avoided_usd": round(max(0.0, total_shadow - total_actual), 4),
            "frontier_spend_usd": round(frontier_spend, 4),
            "frontier_budget_usd": self.frontier_budget_usd,
            "frontier_budget_util_pct": budget_util_pct,
            "frontier_budget_alert": budget_util_pct >= 80.0,
            "per_user": per_user,
            "per_route": per_route,
        }

    def backup_to(self, dest_path: str | Path) -> str:
        """Online consistent SQLite backup (WAL-safe) returning SHA-256 hex digest."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dst_conn = sqlite3.connect(str(dest))
        try:
            self._conn.backup(dst_conn)
        finally:
            dst_conn.close()
        h = hashlib.sha256(dest.read_bytes()).hexdigest()
        return h
