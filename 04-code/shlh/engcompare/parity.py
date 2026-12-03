"""OpenAI API-contract parity diff harness and shadow-traffic cutover gate.

Compares paired responses from a baseline serving engine (for example, legacy
Hugging Face TGI or vLLM) against a candidate engine (vLLM or SGLang) across
HTTP status codes, error envelopes, finish_reason vocabularies, JSON schema
conformance, semantic decision fields, token-count drift, streaming SSE
invariants, prefix-cache reuse, and p95 latency SLOs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

CutoverVerdict = Literal["PASS_CUTOVER", "HOLD_WARNINGS", "ABORT_ROLLBACK"]

OPENAI_VALID_FINISH_REASONS: frozenset[str] = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)
TGI_LEGACY_FINISH_REASONS: frozenset[str] = frozenset(
    {"eos_token", "stop_sequence", "length"}
)


@dataclass(frozen=True)
class PairedRequestSample:
    """One paired shadow-traffic observation (baseline vs candidate engine)."""

    request_id: str
    workload_tag: str
    is_error_probe: bool
    baseline_status: int
    candidate_status: int
    baseline_body: dict[str, Any]
    candidate_body: dict[str, Any]
    baseline_ttft_ms: float
    candidate_ttft_ms: float
    baseline_itl_ms: float
    candidate_itl_ms: float
    required_json_keys: tuple[str, ...] = ()
    decision_field: str | None = None
    stream_has_done_sentinel: bool = True
    stream_has_usage_chunk: bool = True


@dataclass(frozen=True)
class ContractDiffItem:
    """Single API contract discrepancy detected on one paired request."""

    request_id: str
    category: str
    severity: Literal["BLOCKER", "WARNING"]
    detail: str


@dataclass(frozen=True)
class ParityGateThresholds:
    """Configurable quantitative gates for shadow-traffic cutover approval."""

    min_schema_validity_rate: float = 0.995
    min_decision_agreement_rate: float = 0.980
    max_token_drift_pct: float = 2.0
    max_p95_ttft_regression_pct: float = 10.0
    max_p95_itl_regression_pct: float = 10.0
    max_error_rate_increase_pp: float = 0.5
    max_contract_blocker_count: int = 0


@dataclass(frozen=True)
class ShadowParityReport:
    """Complete machine-readable shadow-traffic parity report and cutover verdict."""

    migration_name: str
    baseline_engine: str
    candidate_engine: str
    total_requests: int
    ok_requests_compared: int
    error_probes_compared: int
    baseline_schema_valid_rate: float
    candidate_schema_valid_rate: float
    decision_agreement_rate: float
    prompt_token_drift_pct: float
    completion_token_drift_pct: float
    baseline_prefix_hit_rate: float
    candidate_prefix_hit_rate: float
    baseline_p50_ttft_ms: float
    candidate_p50_ttft_ms: float
    baseline_p95_ttft_ms: float
    candidate_p95_ttft_ms: float
    baseline_p50_itl_ms: float
    candidate_p50_itl_ms: float
    baseline_p95_itl_ms: float
    candidate_p95_itl_ms: float
    baseline_http_error_rate_pct: float
    candidate_http_error_rate_pct: float
    blocker_diffs: tuple[ContractDiffItem, ...]
    warning_diffs: tuple[ContractDiffItem, ...]
    failed_gates: tuple[str, ...]
    verdict: CutoverVerdict


def _extract_content(body: dict[str, Any]) -> str | None:
    """Extract assistant text from either OpenAI chat or TGI legacy response."""
    if "choices" in body and body["choices"]:
        choice = body["choices"][0]
        if isinstance(choice, dict):
            msg = choice.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            if isinstance(choice.get("text"), str):
                return choice["text"]
    if isinstance(body.get("generated_text"), str):
        return body["generated_text"]
    return None


def _extract_finish_reason(body: dict[str, Any]) -> str | None:
    if "choices" in body and body["choices"]:
        choice = body["choices"][0]
        if isinstance(choice, dict):
            return choice.get("finish_reason")
    details = body.get("details")
    if isinstance(details, dict):
        return details.get("finish_reason")
    return None


def _extract_usage(body: dict[str, Any]) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, cached_tokens)."""
    usage = body.get("usage")
    if isinstance(usage, dict):
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        details = usage.get("prompt_tokens_details")
        cached = int(details.get("cached_tokens", 0)) if isinstance(details, dict) else 0
        return pt, ct, cached
    # TGI legacy /generate details fallback
    details = body.get("details")
    if isinstance(details, dict):
        pt = int(details.get("prefill_tokens", 0))
        ct = int(details.get("generated_tokens", 0))
        return pt, ct, 0
    return 0, 0, 0


def diff_single_response(sample: PairedRequestSample) -> tuple[list[ContractDiffItem], dict[str, Any]]:
    """Inspect one paired shadow sample for API contract and semantic parity."""
    diffs: list[ContractDiffItem] = []
    meta: dict[str, Any] = {
        "base_schema_ok": True,
        "cand_schema_ok": True,
        "decision_checked": False,
        "decision_matched": True,
        "base_pt": 0,
        "cand_pt": 0,
        "base_ct": 0,
        "cand_ct": 0,
        "base_cached": 0,
        "cand_cached": 0,
    }

    # 1. Error probe / HTTP status contract comparison
    if sample.is_error_probe:
        # Classic TGI -> OpenAI shift: TGI returns 422 validation error, vLLM/SGLang return 400
        if sample.baseline_status == 422 and sample.candidate_status == 400:
            diffs.append(
                ContractDiffItem(
                    sample.request_id,
                    "http_status_contract_shift",
                    "WARNING",
                    "TGI 422 validation error shifted to OpenAI-standard 400 Bad Request; "
                    "verify client retry/error handlers treat 400 identically to 422.",
                )
            )
        elif sample.baseline_status != sample.candidate_status:
            diffs.append(
                ContractDiffItem(
                    sample.request_id,
                    "http_status_mismatch",
                    "BLOCKER",
                    f"Unexpected error probe status mismatch: baseline={sample.baseline_status}, "
                    f"candidate={sample.candidate_status}.",
                )
            )
        # Validate OpenAI error envelope structure on candidate
        err = sample.candidate_body.get("error")
        if not isinstance(err, dict) or "message" not in err or "type" not in err:
            diffs.append(
                ContractDiffItem(
                    sample.request_id,
                    "malformed_error_envelope",
                    "BLOCKER",
                    "Candidate error payload missing OpenAI-standard error.{message,type} fields.",
                )
            )
        return diffs, meta

    # 2. Normal request unexpected HTTP failure
    if sample.candidate_status != 200:
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "candidate_http_error",
                "BLOCKER",
                f"Candidate returned HTTP {sample.candidate_status} on baseline 200 request.",
            )
        )
        meta["cand_schema_ok"] = False
        meta["decision_matched"] = False
        return diffs, meta

    # 3. Finish reason contract check
    base_fr = _extract_finish_reason(sample.baseline_body)
    cand_fr = _extract_finish_reason(sample.candidate_body)
    if cand_fr not in OPENAI_VALID_FINISH_REASONS:
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "invalid_finish_reason",
                "BLOCKER",
                f"Candidate finish_reason {cand_fr!r} is not in OpenAI contract set.",
            )
        )
    elif base_fr in TGI_LEGACY_FINISH_REASONS and base_fr in ("eos_token", "stop_sequence") and cand_fr == "stop":
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "finish_reason_normalised",
                "WARNING",
                f"TGI legacy finish_reason {base_fr!r} normalised to OpenAI 'stop'.",
            )
        )
    elif base_fr in OPENAI_VALID_FINISH_REASONS and base_fr != cand_fr:
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "finish_reason_divergence",
                "WARNING",
                f"finish_reason diverged: baseline={base_fr!r}, candidate={cand_fr!r}.",
            )
        )

    # 4. Streaming SSE invariants
    if not sample.stream_has_done_sentinel:
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "missing_sse_done",
                "BLOCKER",
                "Candidate SSE stream omitted terminating 'data: [DONE]' frame.",
            )
        )
    if not sample.stream_has_usage_chunk:
        diffs.append(
            ContractDiffItem(
                sample.request_id,
                "missing_stream_usage",
                "WARNING",
                "Candidate SSE stream omitted final usage chunk (check stream_options.include_usage).",
            )
        )

    # 5. Token usage & prefix cache extraction
    b_pt, b_ct, b_cached = _extract_usage(sample.baseline_body)
    c_pt, c_ct, c_cached = _extract_usage(sample.candidate_body)
    meta.update(
        {
            "base_pt": b_pt,
            "cand_pt": c_pt,
            "base_ct": b_ct,
            "cand_ct": c_ct,
            "base_cached": b_cached,
            "cand_cached": c_cached,
        }
    )

    # 6. Structured JSON & semantic decision field parity
    if sample.required_json_keys:
        base_text = _extract_content(sample.baseline_body) or ""
        cand_text = _extract_content(sample.candidate_body) or ""

        base_obj: dict[str, Any] | None = None
        cand_obj: dict[str, Any] | None = None
        try:
            parsed = json.loads(base_text)
            if isinstance(parsed, dict) and all(k in parsed for k in sample.required_json_keys):
                base_obj = parsed
            else:
                meta["base_schema_ok"] = False
        except json.JSONDecodeError:
            meta["base_schema_ok"] = False

        try:
            parsed = json.loads(cand_text)
            if isinstance(parsed, dict) and all(k in parsed for k in sample.required_json_keys):
                cand_obj = parsed
            else:
                meta["cand_schema_ok"] = False
                diffs.append(
                    ContractDiffItem(
                        sample.request_id,
                        "schema_missing_keys",
                        "BLOCKER",
                        f"Candidate JSON missing required keys: {sample.required_json_keys}.",
                    )
                )
        except json.JSONDecodeError:
            meta["cand_schema_ok"] = False
            diffs.append(
                ContractDiffItem(
                    sample.request_id,
                    "invalid_json_output",
                    "BLOCKER",
                    "Candidate response failed JSON decoding under structured output contract.",
                )
            )

        if sample.decision_field and base_obj is not None:
            meta["decision_checked"] = True
            if cand_obj is None or cand_obj.get(sample.decision_field) != base_obj.get(sample.decision_field):
                meta["decision_matched"] = False
                diffs.append(
                    ContractDiffItem(
                        sample.request_id,
                        "decision_field_mismatch",
                        "WARNING",
                        f"Decision field {sample.decision_field!r} differed: "
                        f"baseline={base_obj.get(sample.decision_field)!r}, "
                        f"candidate={None if cand_obj is None else cand_obj.get(sample.decision_field)!r}.",
                    )
                )

    return diffs, meta


def evaluate_shadow_parity(
    migration_name: str,
    baseline_engine: str,
    candidate_engine: str,
    samples: list[PairedRequestSample],
    thresholds: ParityGateThresholds | None = None,
) -> ShadowParityReport:
    """Evaluate a paired shadow-traffic corpus and issue a cutover gate verdict."""
    if not samples:
        raise ValueError("samples must not be empty")
    cfg = thresholds if thresholds is not None else ParityGateThresholds()

    blockers: list[ContractDiffItem] = []
    warnings: list[ContractDiffItem] = []

    ok_samples: list[PairedRequestSample] = []
    error_probes = 0
    base_schema_ok = 0
    cand_schema_ok = 0
    schema_total = 0
    dec_checked = 0
    dec_matched = 0
    sum_b_pt = sum_c_pt = sum_b_ct = sum_c_ct = 0
    sum_b_cached = sum_c_cached = 0
    base_errors = 0
    cand_errors = 0

    for s in samples:
        diffs, meta = diff_single_response(s)
        for d in diffs:
            if d.severity == "BLOCKER":
                blockers.append(d)
            else:
                warnings.append(d)

        if s.is_error_probe:
            error_probes += 1
            continue

        ok_samples.append(s)
        if s.baseline_status >= 400:
            base_errors += 1
        if s.candidate_status >= 400:
            cand_errors += 1

        if s.required_json_keys:
            schema_total += 1
            if meta["base_schema_ok"]:
                base_schema_ok += 1
            if meta["cand_schema_ok"]:
                cand_schema_ok += 1
        if meta["decision_checked"]:
            dec_checked += 1
            if meta["decision_matched"]:
                dec_matched += 1

        sum_b_pt += meta["base_pt"]
        sum_c_pt += meta["cand_pt"]
        sum_b_ct += meta["base_ct"]
        sum_c_ct += meta["cand_ct"]
        sum_b_cached += meta["base_cached"]
        sum_c_cached += meta["cand_cached"]

    n_ok = len(ok_samples)
    if n_ok == 0:
        raise ValueError("At least one non-error-probe sample is required for latency/token metrics")

    base_schema_rate = base_schema_ok / schema_total if schema_total else 1.0
    cand_schema_rate = cand_schema_ok / schema_total if schema_total else 1.0
    dec_agree_rate = dec_matched / dec_checked if dec_checked else 1.0

    pt_drift_pct = ((sum_c_pt - sum_b_pt) / sum_b_pt * 100.0) if sum_b_pt > 0 else 0.0
    ct_drift_pct = ((sum_c_ct - sum_b_ct) / sum_b_ct * 100.0) if sum_b_ct > 0 else 0.0
    base_prefix_hit = (sum_b_cached / sum_b_pt) if sum_b_pt > 0 else 0.0
    cand_prefix_hit = (sum_c_cached / sum_c_pt) if sum_c_pt > 0 else 0.0

    b_ttft = np.array([s.baseline_ttft_ms for s in ok_samples], dtype=np.float64)
    c_ttft = np.array([s.candidate_ttft_ms for s in ok_samples], dtype=np.float64)
    b_itl = np.array([s.baseline_itl_ms for s in ok_samples], dtype=np.float64)
    c_itl = np.array([s.candidate_itl_ms for s in ok_samples], dtype=np.float64)

    b_p50_ttft, b_p95_ttft = float(np.percentile(b_ttft, 50)), float(np.percentile(b_ttft, 95))
    c_p50_ttft, c_p95_ttft = float(np.percentile(c_ttft, 50)), float(np.percentile(c_ttft, 95))
    b_p50_itl, b_p95_itl = float(np.percentile(b_itl, 50)), float(np.percentile(b_itl, 95))
    c_p50_itl, c_p95_itl = float(np.percentile(c_itl, 50)), float(np.percentile(c_itl, 95))

    base_err_pct = base_errors / n_ok * 100.0
    cand_err_pct = cand_errors / n_ok * 100.0

    failed_gates: list[str] = []
    if len(blockers) > cfg.max_contract_blocker_count:
        failed_gates.append(f"contract_blockers:{len(blockers)}>{cfg.max_contract_blocker_count}")
    if cand_schema_rate < cfg.min_schema_validity_rate:
        failed_gates.append(
            f"schema_validity:{cand_schema_rate:.4f}<{cfg.min_schema_validity_rate:.4f}"
        )
    if dec_agree_rate < cfg.min_decision_agreement_rate:
        failed_gates.append(
            f"decision_agreement:{dec_agree_rate:.4f}<{cfg.min_decision_agreement_rate:.4f}"
        )
    if abs(pt_drift_pct) > cfg.max_token_drift_pct:
        failed_gates.append(f"prompt_token_drift:{pt_drift_pct:+.2f}%>±{cfg.max_token_drift_pct:.2f}%")
    if abs(ct_drift_pct) > cfg.max_token_drift_pct:
        failed_gates.append(
            f"completion_token_drift:{ct_drift_pct:+.2f}%>±{cfg.max_token_drift_pct:.2f}%"
        )
    ttft_reg_pct = (c_p95_ttft - b_p95_ttft) / b_p95_ttft * 100.0 if b_p95_ttft > 0 else 0.0
    if ttft_reg_pct > cfg.max_p95_ttft_regression_pct:
        failed_gates.append(
            f"p95_ttft_regression:{ttft_reg_pct:+.2f}%>{cfg.max_p95_ttft_regression_pct:.2f}%"
        )
    itl_reg_pct = (c_p95_itl - b_p95_itl) / b_p95_itl * 100.0 if b_p95_itl > 0 else 0.0
    if itl_reg_pct > cfg.max_p95_itl_regression_pct:
        failed_gates.append(
            f"p95_itl_regression:{itl_reg_pct:+.2f}%>{cfg.max_p95_itl_regression_pct:.2f}%"
        )
    if (cand_err_pct - base_err_pct) > cfg.max_error_rate_increase_pp:
        failed_gates.append(
            f"error_rate_increase:{cand_err_pct - base_err_pct:+.2f}pp>{cfg.max_error_rate_increase_pp:.2f}pp"
        )

    if failed_gates:
        verdict: CutoverVerdict = "ABORT_ROLLBACK"
    elif warnings:
        verdict = "HOLD_WARNINGS"
    else:
        verdict = "PASS_CUTOVER"

    return ShadowParityReport(
        migration_name=migration_name,
        baseline_engine=baseline_engine,
        candidate_engine=candidate_engine,
        total_requests=len(samples),
        ok_requests_compared=n_ok,
        error_probes_compared=error_probes,
        baseline_schema_valid_rate=round(base_schema_rate, 5),
        candidate_schema_valid_rate=round(cand_schema_rate, 5),
        decision_agreement_rate=round(dec_agree_rate, 5),
        prompt_token_drift_pct=round(pt_drift_pct, 3),
        completion_token_drift_pct=round(ct_drift_pct, 3),
        baseline_prefix_hit_rate=round(base_prefix_hit, 4),
        candidate_prefix_hit_rate=round(cand_prefix_hit, 4),
        baseline_p50_ttft_ms=round(b_p50_ttft, 2),
        candidate_p50_ttft_ms=round(c_p50_ttft, 2),
        baseline_p95_ttft_ms=round(b_p95_ttft, 2),
        candidate_p95_ttft_ms=round(c_p95_ttft, 2),
        baseline_p50_itl_ms=round(b_p50_itl, 2),
        candidate_p50_itl_ms=round(c_p50_itl, 2),
        baseline_p95_itl_ms=round(b_p95_itl, 2),
        candidate_p95_itl_ms=round(c_p95_itl, 2),
        baseline_http_error_rate_pct=round(base_err_pct, 3),
        candidate_http_error_rate_pct=round(cand_err_pct, 3),
        blocker_diffs=tuple(blockers),
        warning_diffs=tuple(warnings),
        failed_gates=tuple(failed_gates),
        verdict=verdict,
    )


def build_synthetic_nilgiri_tgi_to_vllm_shadow(
    n_ok: int = 200,
    seed: int = 20261243,
) -> list[PairedRequestSample]:
    """Generate deterministic synthetic shadow-traffic corpus for Nilgiri Labs TGI -> vLLM."""
    rng = np.random.default_rng(seed)
    queues = ("bugfix", "refactor", "docs", "test")
    samples: list[PairedRequestSample] = []

    for i in range(n_ok):
        q = queues[i % len(queues)]
        # 199/200 = 99.5% exact decision agreement (1 near-tie boundary flip at greedy T=0)
        cand_q = queues[(i + 1) % len(queues)] if i == 137 else q
        pt = int(rng.integers(1400, 3400))
        ct = int(rng.integers(45, 110))
        # vLLM APC caches ~55% of repeated system/repo prefix vs TGI ~35%
        b_cached = int(pt * 0.35)
        c_cached = int(pt * 0.56)

        base_ttft = float(rng.normal(245.0, 28.0))
        cand_ttft = float(rng.normal(172.0, 20.0))
        base_itl = float(rng.normal(18.4, 1.8))
        cand_itl = float(rng.normal(14.1, 1.3))

        base_json = json.dumps({"category": q, "risk": "low", "summary": f"Diff {i} ok"})
        cand_json = json.dumps({"category": cand_q, "risk": "low", "summary": f"Diff {i} ok"})

        samples.append(
            PairedRequestSample(
                request_id=f"nilgiri-ok-{i:03d}",
                workload_tag="diff_summary",
                is_error_probe=False,
                baseline_status=200,
                candidate_status=200,
                baseline_body={
                    "choices": [{"message": {"content": base_json}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": b_cached},
                    },
                },
                candidate_body={
                    "choices": [{"message": {"content": cand_json}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": c_cached},
                    },
                },
                baseline_ttft_ms=max(40.0, base_ttft),
                candidate_ttft_ms=max(30.0, cand_ttft),
                baseline_itl_ms=max(5.0, base_itl),
                candidate_itl_ms=max(4.0, cand_itl),
                required_json_keys=("category", "risk", "summary"),
                decision_field="category",
            )
        )

    # 3 synthetic error probes verifying TGI 422 -> vLLM 400 contract shift
    for j in range(3):
        samples.append(
            PairedRequestSample(
                request_id=f"nilgiri-err-{j:02d}",
                workload_tag="oversized_prompt_probe",
                is_error_probe=True,
                baseline_status=422,
                candidate_status=400,
                baseline_body={"error": "Input validation error: inputs tokens > 16384", "error_type": "validation"},
                candidate_body={
                    "error": {
                        "message": "This model's maximum context length is 16384 tokens.",
                        "type": "BadRequestError",
                        "code": 400,
                    }
                },
                baseline_ttft_ms=4.0,
                candidate_ttft_ms=3.2,
                baseline_itl_ms=0.0,
                candidate_itl_ms=0.0,
            )
        )

    return samples


def build_synthetic_saffron_vllm_vs_sglang_shadow(
    n_ok: int = 200,
    inject_fp8_regression: bool = False,
    seed: int = 20261244,
) -> list[PairedRequestSample]:
    """Generate deterministic shadow corpus for Saffron Ledger vLLM vs SGLang RAG/JSON tier."""
    rng = np.random.default_rng(seed)
    queues = ("gst_credit", "tds_mismatch", "income_tax", "compliance_ok")
    samples: list[PairedRequestSample] = []

    for i in range(n_ok):
        q = queues[i % len(queues)]
        # If injecting a bad quantisation/grammar regression, corrupt 4% of schemas & 5% decisions
        bad_json = inject_fp8_regression and (i % 25 == 0)
        cand_q = queues[(i + 2) % len(queues)] if (inject_fp8_regression and i % 20 == 1) else q
        pt = int(rng.integers(5500, 11500))
        ct = int(rng.integers(180, 260))

        # SGLang RadixAttention + LPM raises shared RAG prefix hit rate from ~52% to ~79%
        b_cached = int(pt * 0.52)
        c_cached = int(pt * 0.79)

        # SGLang compressed FSM + higher prefix hits cut TTFT and structured decode ITL
        base_ttft = float(rng.normal(390.0, 48.0))
        cand_ttft = float(rng.normal(245.0, 32.0))
        base_itl = float(rng.normal(16.8, 1.9))
        cand_itl = float(rng.normal(13.2, 1.4))

        base_json = json.dumps({"queue": q, "confidence_pct": 92, "gstin_valid": True})
        cand_text = (
            '{"queue": "' + cand_q + '", "confidence_pct": '
            if bad_json
            else json.dumps({"queue": cand_q, "confidence_pct": 92, "gstin_valid": True})
        )

        samples.append(
            PairedRequestSample(
                request_id=f"saffron-rag-{i:03d}",
                workload_tag="knowledge_assistant_structured",
                is_error_probe=False,
                baseline_status=200,
                candidate_status=200,
                baseline_body={
                    "choices": [{"message": {"content": base_json}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": b_cached},
                    },
                },
                candidate_body={
                    "choices": [{"message": {"content": cand_text}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": c_cached},
                    },
                },
                baseline_ttft_ms=max(50.0, base_ttft),
                candidate_ttft_ms=max(40.0, cand_ttft),
                baseline_itl_ms=max(5.0, base_itl),
                candidate_itl_ms=max(4.0, cand_itl),
                required_json_keys=("queue", "confidence_pct", "gstin_valid"),
                decision_field="queue",
            )
        )

    return samples
