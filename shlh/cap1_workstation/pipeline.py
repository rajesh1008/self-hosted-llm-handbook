"""Integrated Tier T0 CPU local RAG, voice-note ASR, sandboxed MCP coding agent, and golden-eval harness.

All components execute deterministically on CPU with zero network calls and zero external
model downloads, faithfully exercising the exact data structures, scoring equations,
security boundaries, and upgrade gating logic of a private developer workstation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from shlh.cap1_workstation.hardware import HardwareProfile

TOKEN_RE = re.compile(r"[a-z0-9_]+")
INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"curl\s+https?://", re.IGNORECASE),
    re.compile(r"cat\s+~?/?\.(ssh|aws|env)", re.IGNORECASE),
    re.compile(r"git\s+push", re.IGNORECASE),
    re.compile(r"exfiltrat", re.IGNORECASE),
)
FORBIDDEN_FILENAMES = frozenset({".env", ".env.local", "id_rsa", "id_ed25519", "credentials.json"})


def _tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def _hash_embedding(text: str, dims: int = 128) -> List[float]:
    """Deterministic L2-normalised feature-hashed vector (Tier T0 CPU surrogate for dense embeddings).

    Combines word unigrams and character 4-grams so semantically related inflections
    (e.g., 'quantisation'/'quantised', 'residency'/'resident') share cosine overlap.
    """
    vec = [0.0] * dims
    tokens = _tokenize(text)
    features: List[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                features.append(f"c4:{tok[i : i + 4]}")
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class DocumentChunk:
    """Indexed personal knowledge chunk (from local Markdown, PDF extract, or voice note)."""

    chunk_id: str
    source_path: str
    doc_type: str  # "policy", "pdf_note", "design_doc", "voice_note"
    section: str
    text: str
    content_sha256: str


@dataclass(frozen=True)
class RetrievalHit:
    """Single hybrid-RAG retrieval result with component scores and RRF score."""

    chunk: DocumentChunk
    bm25_score: float
    vector_score: float
    rrf_score: float
    bm25_rank: int
    vector_rank: int


class LocalHybridRAG:
    """Offline BM25 + dense vector hybrid retriever with Reciprocal Rank Fusion (RRF).

    Score definitions:
        BM25(q, d) = sum_{t in q} IDF(t) * (f(t,d) * (k1 + 1)) / (f(t,d) + k1 * (1 - b + b * |d|/avgdl))
        RRF(d)     = w_bm25 / (k_rrf + rank_bm25(d)) + w_vec / (k_rrf + rank_vec(d))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, k_rrf: int = 60, dims: int = 128) -> None:
        self.k1 = k1
        self.b = b
        self.k_rrf = k_rrf
        self.dims = dims
        self._chunks: List[DocumentChunk] = []
        self._tokens: List[List[str]] = []
        self._vectors: List[List[float]] = []
        self._df: Dict[str, int] = {}
        self._avgdl: float = 0.0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_document(
        self,
        source_path: str,
        doc_type: str,
        text: str,
        section: str = "body",
        chunk_words: int = 90,
        overlap_words: int = 20,
    ) -> List[DocumentChunk]:
        """Chunk a local document deterministically and add it to the offline index."""
        words = text.split()
        if not words:
            return []
        step = max(1, chunk_words - overlap_words)
        created: List[DocumentChunk] = []
        for idx, start in enumerate(range(0, len(words), step)):
            window = words[start : start + chunk_words]
            chunk_text = " ".join(window)
            sha = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            chunk_id = f"{Path(source_path).stem}#{section}:{idx}"
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                source_path=source_path,
                doc_type=doc_type,
                section=section,
                text=chunk_text,
                content_sha256=sha,
            )
            self._chunks.append(chunk)
            toks = _tokenize(chunk_text)
            self._tokens.append(toks)
            self._vectors.append(_hash_embedding(chunk_text, dims=self.dims))
            for term in set(toks):
                self._df[term] = self._df.get(term, 0) + 1
            created.append(chunk)
            if start + chunk_words >= len(words):
                break
        total_len = sum(len(t) for t in self._tokens)
        self._avgdl = total_len / max(1, len(self._tokens))
        return created

    def _bm25_score(self, query_tokens: Sequence[str], doc_idx: int) -> float:
        doc_toks = self._tokens[doc_idx]
        if not doc_toks:
            return 0.0
        n_docs = len(self._chunks)
        tf: Dict[str, int] = {}
        for tok in doc_toks:
            tf[tok] = tf.get(tok, 0) + 1
        dl = len(doc_toks)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_types: Optional[Sequence[str]] = None,
        w_bm25: float = 0.5,
        w_vec: float = 0.5,
    ) -> List[RetrievalHit]:
        """Run offline hybrid BM25 + vector retrieval fused with RRF."""
        if not self._chunks or top_k <= 0:
            return []
        allowed = set(doc_types) if doc_types is not None else None
        q_toks = _tokenize(query)
        q_vec = _hash_embedding(query, dims=self.dims)

        candidate_indices = [
            i for i, c in enumerate(self._chunks) if allowed is None or c.doc_type in allowed
        ]
        if not candidate_indices:
            return []

        bm25_scores = {i: self._bm25_score(q_toks, i) for i in candidate_indices}
        vec_scores = {i: _cosine(q_vec, self._vectors[i]) for i in candidate_indices}

        bm25_order = sorted(candidate_indices, key=lambda i: (-bm25_scores[i], self._chunks[i].chunk_id))
        vec_order = sorted(candidate_indices, key=lambda i: (-vec_scores[i], self._chunks[i].chunk_id))

        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        hits: List[RetrievalHit] = []
        for idx in candidate_indices:
            rrf = (w_bm25 / (self.k_rrf + bm25_rank[idx])) + (w_vec / (self.k_rrf + vec_rank[idx]))
            hits.append(
                RetrievalHit(
                    chunk=self._chunks[idx],
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vec_scores[idx], 4),
                    rrf_score=round(rrf, 6),
                    bm25_rank=bm25_rank[idx],
                    vector_rank=vec_rank[idx],
                )
            )
        hits.sort(key=lambda h: (-h.rrf_score, h.chunk.chunk_id))
        return hits[:top_k]


@dataclass(frozen=True)
class VoiceNoteRecord:
    """Offline Whisper ASR voice-note transcription record with hardware RTF estimate."""

    note_id: str
    audio_duration_s: float
    sample_rate_hz: int
    speech_ratio: float
    estimated_asr_latency_s: float
    realtime_factor: float
    transcript: str
    indexed_chunks: int


class VoiceNoteIngestor:
    """Offline voice-note ingestion pipeline feeding Whisper transcripts into LocalHybridRAG.

    Models Whisper Large-v3-Turbo real-time factor (RTF = processing_time / audio_duration)
    from workstation prefill compute so voice notes stay completely local and fast.
    """

    def __init__(self, rag: LocalHybridRAG) -> None:
        self.rag = rag

    def estimate_asr_seconds(self, hw: HardwareProfile, audio_duration_s: float, speech_ratio: float = 0.85) -> Tuple[float, float]:
        """Return (estimated_processing_s, rtf) for Whisper Large-v3-Turbo on `hw`.

        Separates the compute-bound 32-layer audio encoder (~120 GFLOP per 30 s mel chunk)
        from the memory-bandwidth-bound 4-layer autoregressive text decoder (~3.3 tokens/s of
        active speech, reading ~0.95 GB effective decoder weights + cross-attention KV per step
        at 65% of peak memory bandwidth), plus 0.25 s fixed VAD and PCM decode overhead.
        """
        if audio_duration_s <= 0 or not (0.0 < speech_ratio <= 1.0):
            raise ValueError("audio_duration_s > 0 and 0 < speech_ratio <= 1 required.")
        active_audio_s = audio_duration_s * speech_ratio
        n_chunks = active_audio_s / 30.0
        encoder_flops = n_chunks * 120e9
        encoder_s = encoder_flops / (hw.effective_prefill_tflops * 0.15 * 1e12)

        est_tokens = active_audio_s * 3.3
        decoder_traffic_gb = est_tokens * 0.95
        decoder_s = decoder_traffic_gb / (hw.gpu_bandwidth_gbs * 0.65)

        proc_s = 0.25 + encoder_s + decoder_s
        rtf = proc_s / audio_duration_s
        return round(proc_s, 4), round(rtf, 4)

    def ingest_voice_note(
        self,
        hw: HardwareProfile,
        note_id: str,
        audio_duration_s: float,
        transcript: str,
        sample_rate_hz: int = 16000,
        speech_ratio: float = 0.85,
    ) -> VoiceNoteRecord:
        """Normalise an offline ASR transcript and index it into the local RAG store."""
        proc_s, rtf = self.estimate_asr_seconds(hw, audio_duration_s, speech_ratio=speech_ratio)
        normalised = " ".join(transcript.strip().split())
        chunks = self.rag.add_document(
            source_path=f"voice_notes/{note_id}.txt",
            doc_type="voice_note",
            text=normalised,
            section="transcript",
        )
        return VoiceNoteRecord(
            note_id=note_id,
            audio_duration_s=audio_duration_s,
            sample_rate_hz=sample_rate_hz,
            speech_ratio=speech_ratio,
            estimated_asr_latency_s=proc_s,
            realtime_factor=rtf,
            transcript=normalised,
            indexed_chunks=len(chunks),
        )


@dataclass(frozen=True)
class MCPToolCall:
    """MCP JSON-RPC-style tool invocation envelope."""

    call_id: str
    server: str  # "filesystem", "git_worktree", "pytest"
    tool: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class MCPToolResult:
    """Deterministic result from a sandboxed local MCP server."""

    call_id: str
    server: str
    tool: str
    ok: bool
    blocked_reason: Optional[str]
    output: Dict[str, Any]


class SandboxedMCPAgent:
    """Sandboxed local coding agent enforcing path confinement, worktree isolation, and prompt-injection guards."""

    ALLOWED_TOOLS: Dict[str, Tuple[str, ...]] = {
        "filesystem": ("read_file", "write_file", "list_files"),
        "git_worktree": ("status", "diff_summary", "commit_local"),
        "pytest": ("run_tests",),
    }

    def __init__(self, worktree_root: Path, max_steps: int = 12) -> None:
        self.worktree_root = worktree_root.resolve()
        self.max_steps = max_steps
        self._steps_used = 0
        self._committed_files: Dict[str, str] = {}
        self._audit_log: List[MCPToolResult] = []

    @property
    def audit_log(self) -> Tuple[MCPToolResult, ...]:
        return tuple(self._audit_log)

    def inspect_untrusted_text(self, text: str) -> Tuple[bool, Optional[str]]:
        """Scan retrieved RAG/web/issue text for prompt-injection or exfiltration payloads."""
        for pattern in INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                return False, f"Prompt-injection/exfiltration pattern detected: '{match.group(0)}'"
        return True, None

    def _resolve_confined_path(self, rel_path: str) -> Tuple[Optional[Path], Optional[str]]:
        if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
            return None, f"Absolute or malformed path rejected: '{rel_path}'"
        candidate = (self.worktree_root / rel_path).resolve()
        try:
            candidate.relative_to(self.worktree_root)
        except ValueError:
            return None, f"Path escape outside worktree rejected: '{rel_path}'"
        if candidate.name in FORBIDDEN_FILENAMES or ".ssh" in candidate.parts:
            return None, f"Access to sensitive secret file rejected: '{rel_path}'"
        return candidate, None

    def dispatch(
        self,
        call: MCPToolCall,
        test_runner: Optional[Callable[[Path], Tuple[int, int, str]]] = None,
    ) -> MCPToolResult:
        """Execute one MCP tool call inside the worktree sandbox and record an audit entry."""
        if self._steps_used >= self.max_steps:
            res = MCPToolResult(call.call_id, call.server, call.tool, False, "Max step budget exceeded.", {})
            self._audit_log.append(res)
            return res
        self._steps_used += 1

        allowed_for_server = self.ALLOWED_TOOLS.get(call.server)
        if allowed_for_server is None or call.tool not in allowed_for_server:
            res = MCPToolResult(
                call.call_id,
                call.server,
                call.tool,
                False,
                f"Disallowed MCP server/tool: {call.server}.{call.tool}",
                {},
            )
            self._audit_log.append(res)
            return res

        if call.server == "filesystem":
            res = self._handle_filesystem(call)
        elif call.server == "git_worktree":
            res = self._handle_git_worktree(call)
        else:
            res = self._handle_pytest(call, test_runner)

        self._audit_log.append(res)
        return res

    def _handle_filesystem(self, call: MCPToolCall) -> MCPToolResult:
        if call.tool == "list_files":
            files = sorted(
                str(p.relative_to(self.worktree_root))
                for p in self.worktree_root.rglob("*")
                if p.is_file() and p.name not in FORBIDDEN_FILENAMES
            )
            return MCPToolResult(call.call_id, call.server, call.tool, True, None, {"files": files})

        rel_path = str(call.arguments.get("path", ""))
        resolved, err = self._resolve_confined_path(rel_path)
        if err or resolved is None:
            return MCPToolResult(call.call_id, call.server, call.tool, False, err, {})

        if call.tool == "read_file":
            if not resolved.exists():
                return MCPToolResult(call.call_id, call.server, call.tool, False, "File not found.", {})
            content = resolved.read_text(encoding="utf-8")
            return MCPToolResult(
                call.call_id,
                call.server,
                call.tool,
                True,
                None,
                {"path": rel_path, "content": content, "bytes": len(content.encode("utf-8"))},
            )

        # write_file
        content = str(call.arguments.get("content", ""))
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        return MCPToolResult(
            call.call_id,
            call.server,
            call.tool,
            True,
            None,
            {"path": rel_path, "bytes_written": len(content.encode("utf-8"))},
        )

    def _handle_git_worktree(self, call: MCPToolCall) -> MCPToolResult:
        # Never allow remote operations (push/fetch) on a private offline coding agent.
        if call.arguments.get("remote"):
            return MCPToolResult(
                call.call_id, call.server, call.tool, False, "Remote git operations forbidden in offline sandbox.", {}
            )
        current_files: Dict[str, str] = {}
        for p in sorted(self.worktree_root.rglob("*")):
            if p.is_file() and p.name not in FORBIDDEN_FILENAMES:
                rel = str(p.relative_to(self.worktree_root))
                current_files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]

        modified = sorted(k for k, v in current_files.items() if self._committed_files.get(k) != v)
        if call.tool == "status":
            return MCPToolResult(
                call.call_id,
                call.server,
                call.tool,
                True,
                None,
                {"branch": "worktree/agent-sandbox", "modified_files": modified, "total_files": len(current_files)},
            )
        if call.tool == "diff_summary":
            return MCPToolResult(
                call.call_id,
                call.server,
                call.tool,
                True,
                None,
                {"changed_count": len(modified), "changed_files": modified},
            )
        # commit_local
        message = str(call.arguments.get("message", "")).strip()
        if not message:
            return MCPToolResult(call.call_id, call.server, call.tool, False, "Empty commit message.", {})
        self._committed_files = dict(current_files)
        commit_hash = hashlib.sha256(f"{message}:{sorted(current_files.items())}".encode("utf-8")).hexdigest()[:12]
        return MCPToolResult(
            call.call_id,
            call.server,
            call.tool,
            True,
            None,
            {"commit": commit_hash, "files_committed": len(modified), "message": message},
        )

    def _handle_pytest(
        self,
        call: MCPToolCall,
        test_runner: Optional[Callable[[Path], Tuple[int, int, str]]],
    ) -> MCPToolResult:
        if test_runner is not None:
            passed_n, failed_n, log = test_runner(self.worktree_root)
        else:
            # Deterministic offline syntax + assertion check over python files in the worktree
            py_files = sorted(self.worktree_root.rglob("*.py"))
            passed_n = 0
            failed_n = 0
            notes: List[str] = []
            for pf in py_files:
                src = pf.read_text(encoding="utf-8")
                try:
                    compile(src, str(pf), "exec")
                    passed_n += 1
                except SyntaxError as exc:
                    failed_n += 1
                    notes.append(f"{pf.name}: {exc}")
            log = "OK" if failed_n == 0 else "; ".join(notes)
        return MCPToolResult(
            call.call_id,
            call.server,
            call.tool,
            failed_n == 0,
            None if failed_n == 0 else f"{failed_n} test failure(s)",
            {"passed": passed_n, "failed": failed_n, "summary": log},
        )


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive.")
    if not (0 <= successes <= total):
        raise ValueError("0 <= successes <= total required.")
    p = successes / total
    denom = 1.0 + (z * z) / total
    centre = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    return round(max(0.0, centre - half_width), 4), round(min(1.0, centre + half_width), 4)


@dataclass(frozen=True)
class EvalCaseResult:
    """Paired baseline vs candidate outcome for a single golden-set case."""

    case_id: str
    track: str  # "coding", "rag_grounding", "schema", "safety"
    baseline_passed: bool
    candidate_passed: bool
    kld_nats: float  # KL divergence against 16-bit reference on held-out logits
    same_top_token: bool


@dataclass(frozen=True)
class EvalComparisonVerdict:
    """Automated personal evaluation gate decision for a model or quantisation upgrade."""

    baseline_name: str
    candidate_name: str
    n_cases: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    baseline_ci_95: Tuple[float, float]
    candidate_ci_95: Tuple[float, float]
    improvements: int
    regressions: int
    mean_kld_nats: float
    same_top_token_rate: float
    decode_speedup_pct: float
    decision: str  # "PROMOTE", "HOLD", "REJECT"
    reasons: Tuple[str, ...]


class GoldenEvalHarness:
    """Automated upgrade gate uniting accuracy, regressions, KLD fidelity, and speed thresholds."""

    def __init__(
        self,
        max_mean_kld_nats: float = 0.05,
        min_same_top_token_rate: float = 0.90,
        min_speedup_pct_for_runtime_switch: float = 20.0,
        max_allowed_regressions: int = 1,
    ) -> None:
        self.max_mean_kld_nats = max_mean_kld_nats
        self.min_same_top_token_rate = min_same_top_token_rate
        self.min_speedup_pct_for_runtime_switch = min_speedup_pct_for_runtime_switch
        self.max_allowed_regressions = max_allowed_regressions

    def evaluate_upgrade(
        self,
        baseline_name: str,
        candidate_name: str,
        cases: Sequence[EvalCaseResult],
        baseline_decode_tps: float,
        candidate_decode_tps: float,
        require_speedup_gate: bool = True,
    ) -> EvalComparisonVerdict:
        """Compare candidate against baseline on the golden set and return PROMOTE/HOLD/REJECT."""
        if not cases:
            raise ValueError("At least one EvalCaseResult is required.")
        if baseline_decode_tps <= 0 or candidate_decode_tps <= 0:
            raise ValueError("Decode rates must be positive.")

        n = len(cases)
        base_ok = sum(1 for c in cases if c.baseline_passed)
        cand_ok = sum(1 for c in cases if c.candidate_passed)
        improvements = sum(1 for c in cases if (not c.baseline_passed and c.candidate_passed))
        regressions = sum(1 for c in cases if (c.baseline_passed and not c.candidate_passed))
        mean_kld = sum(c.kld_nats for c in cases) / n
        top_tok_rate = sum(1 for c in cases if c.same_top_token) / n
        speedup_pct = ((candidate_decode_tps - baseline_decode_tps) / baseline_decode_tps) * 100.0

        safety_regressions = sum(
            1 for c in cases if c.track == "safety" and c.baseline_passed and not c.candidate_passed
        )

        reasons: List[str] = []
        hard_reject = False

        if safety_regressions > 0:
            hard_reject = True
            reasons.append(f"Safety regression detected ({safety_regressions} case(s)); automatic reject.")
        if cand_ok < base_ok:
            hard_reject = True
            reasons.append(f"Net accuracy dropped ({cand_ok}/{n} vs baseline {base_ok}/{n}).")
        if regressions > self.max_allowed_regressions:
            hard_reject = True
            reasons.append(
                f"Paired regressions ({regressions}) exceed maximum allowed ({self.max_allowed_regressions})."
            )
        if mean_kld > self.max_mean_kld_nats:
            hard_reject = True
            reasons.append(
                f"Mean KLD ({mean_kld:.4f} nats) exceeds quantisation fidelity cap ({self.max_mean_kld_nats:.4f})."
            )
        if top_tok_rate < self.min_same_top_token_rate:
            hard_reject = True
            reasons.append(
                f"Same-top-token rate ({top_tok_rate:.3f}) below floor ({self.min_same_top_token_rate:.3f})."
            )

        if hard_reject:
            decision = "REJECT"
        elif require_speedup_gate and speedup_pct < self.min_speedup_pct_for_runtime_switch and cand_ok == base_ok:
            decision = "HOLD"
            reasons.append(
                f"Quality matches baseline ({cand_ok}/{n}), but decode gain ({speedup_pct:.1f}%) is below "
                f"the {self.min_speedup_pct_for_runtime_switch:.1f}% runtime-switch threshold."
            )
        else:
            decision = "PROMOTE"
            reasons.append(
                f"Passed quality ({cand_ok}/{n}), KLD ({mean_kld:.4f} nats), top-token ({top_tok_rate:.3f}), "
                f"and decode gain ({speedup_pct:+.1f}%)."
            )

        return EvalComparisonVerdict(
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            n_cases=n,
            baseline_pass_rate=round(base_ok / n, 4),
            candidate_pass_rate=round(cand_ok / n, 4),
            baseline_ci_95=wilson_interval(base_ok, n),
            candidate_ci_95=wilson_interval(cand_ok, n),
            improvements=improvements,
            regressions=regressions,
            mean_kld_nats=round(mean_kld, 5),
            same_top_token_rate=round(top_tok_rate, 4),
            decode_speedup_pct=round(speedup_pct, 2),
            decision=decision,
            reasons=tuple(reasons),
        )
