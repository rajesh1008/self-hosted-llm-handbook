"""Pytest suite for Unit 38 (Consolidated Chapter 13.5): Structured outputs, tool calling, and reasoning."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch38.run_ch38 import INVOICE_SCHEMA_V2, run_lab
from shlh.structured.fsm_engine import (
    NEG_INF,
    FSMConstrainedDecoder,
    analyze_token_boundary_hazards,
    build_invoice_fsm,
    build_invoice_vocabulary,
    compute_bitmask_footprint,
    estimate_overlap_latency,
    simulate_compilation_ttft,
)
from shlh.structured.reasoning_budget import (
    audit_invoice_semantics,
    compute_retry_collapse,
    parse_reasoning_stream,
    plan_reasoning_budget,
    truncation_probability_lognormal,
)
from shlh.structured.tool_compliance import (
    build_pinned_schema_manifest,
    evaluate_framework6_contract,
    parse_tool_calls,
    run_parser_drift_matrix,
    sample_dialect_payloads,
    verify_pinned_schema_manifest,
)


# ---------------------------------------------------------------------------
# 1. FSM Constrained Decoding & Jump-Forward Compression Tests
# ---------------------------------------------------------------------------


def test_fsm_constrained_decoding_achieves_100_percent_json_validity() -> None:
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    decoder = FSMConstrainedDecoder(dfa, vocab)

    for seed in range(100, 140):
        res = decoder.decode(seed=seed, constrained=True, jump_forward=False)
        assert res.valid_json is True
        assert res.accepted_by_fsm is True
        obj = json.loads(res.text)
        assert obj["invoice_id"].startswith("INV-")
        assert obj["currency"] in ("INR", "USD", "EUR")


def test_unconstrained_adversarial_decoding_fails_json_syntax() -> None:
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    decoder = FSMConstrainedDecoder(dfa, vocab)

    failures = 0
    for seed in range(200, 230):
        res = decoder.decode(seed=seed, constrained=False, jump_forward=False)
        if not res.valid_json:
            failures += 1
    assert failures == 30


def test_logit_mask_contains_only_zero_and_neg_inf_and_matches_bitmask() -> None:
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    decoder = FSMConstrainedDecoder(dfa, vocab)

    mask = decoder.logit_mask(dfa.start_state)
    bitmask_words = decoder.state_bitmasks[dfa.start_state]
    assert len(mask) == vocab.size
    for tid, val in enumerate(mask):
        assert val in (0.0, NEG_INF)
        bit_set = bool((bitmask_words[tid // 32] >> (tid % 32)) & 1)
        assert bit_set == (val == 0.0)


def test_jump_forward_reduces_decode_steps_without_breaking_validity() -> None:
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    decoder = FSMConstrainedDecoder(dfa, vocab)

    std = decoder.decode(seed=38_001, constrained=True, jump_forward=False)
    jf = decoder.decode(seed=38_001, constrained=True, jump_forward=True)

    assert std.valid_json and std.accepted_by_fsm
    assert jf.valid_json and jf.accepted_by_fsm
    assert jf.steps_executed < std.steps_executed
    assert jf.jump_stats.jump_forward_tokens >= 6
    assert jf.jump_stats.step_reduction_pct > 15.0


def test_token_boundary_hazards_identify_trailing_space_and_markdown_rejection() -> None:
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    hazards = {h.case_name: h for h in analyze_token_boundary_hazards(dfa, vocab)}

    assert hazards["boundary_straddling_delimiter"].strict_dfa_allows is True
    assert hazards["trailing_whitespace_after_close"].strict_dfa_allows is False
    assert hazards["unicode_escape_in_strict_ascii_field"].strict_dfa_allows is False
    assert hazards["markdown_fence_preamble"].strict_dfa_allows is False


# ---------------------------------------------------------------------------
# 2. Bitmask Memory, CPU-GPU Overlap & Compilation TTFT Math Tests
# ---------------------------------------------------------------------------


def test_bitmask_footprint_binary_vs_decimal_exact_math() -> None:
    # Llama 3 vocabulary: 128,256 tokens -> 4,008 uint32 words -> 16,032 B
    fp = compute_bitmask_footprint(vocab_size=128_256, batch_size=64, pcie_bandwidth_gbps=32.0)
    assert fp.uint32_words_per_seq == 4008
    assert fp.bytes_per_seq == 16_032
    assert math.isclose(fp.kib_per_seq, 16_032 / 1024.0, rel_tol=1e-4)
    assert math.isclose(fp.kb_per_seq, 16.032, rel_tol=1e-4)
    assert fp.batch_bytes == 16_032 * 64
    assert fp.batch_mib < fp.batch_mb  # MiB (1024^2) < MB (10^6)


def test_bitmask_footprint_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_bitmask_footprint(vocab_size=0, batch_size=16)
    with pytest.raises(ValueError):
        compute_bitmask_footprint(vocab_size=128_000, batch_size=-1)


def test_cpu_gpu_overlap_hides_fast_masking_latency() -> None:
    res = estimate_overlap_latency(
        gpu_step_ms=15.0,
        cpu_mask_per_seq_us=42.0,
        batch_size=64,
        vocab_size=262_144,
        cpu_worker_threads=4,
        pcie_bandwidth_gbps=32.0,
        mask_apply_kernel_us=18.0,
    )
    assert res.cpu_bound is False
    assert res.overlapped_step_ms < res.serial_step_ms
    assert res.overlapped_overhead_pct < 0.25


def test_cpu_gpu_overlap_detects_cpu_bound_regime_at_high_batch() -> None:
    res = estimate_overlap_latency(
        gpu_step_ms=15.0,
        cpu_mask_per_seq_us=350.0,
        batch_size=256,
        vocab_size=262_144,
        cpu_worker_threads=4,
    )
    assert res.cpu_bound is True
    assert res.overlapped_step_ms > res.gpu_step_ms + 5.0


def test_compilation_ttft_p99_spike_threshold_at_99_percent_hit_rate() -> None:
    below = simulate_compilation_ttft("outlines_full_dfa", 1200.0, 0.45, 85.0, 0.95)
    above = simulate_compilation_ttft("outlines_full_dfa", 1200.0, 0.45, 85.0, 0.995)

    assert below.p50_ttft_ms == pytest.approx(85.45)
    assert below.p99_ttft_ms == pytest.approx(1285.0)
    assert above.p99_ttft_ms == pytest.approx(85.45)
    assert above.mean_ttft_ms < below.mean_ttft_ms


def test_compilation_ttft_rejects_out_of_range_hit_rate() -> None:
    with pytest.raises(ValueError):
        simulate_compilation_ttft("xgrammar", 35.0, 0.08, 85.0, 1.05)


# ---------------------------------------------------------------------------
# 3. Reasoning Separation, Truncation Risk & Saffron Economics Tests
# ---------------------------------------------------------------------------


def test_reasoning_parser_separates_valid_think_and_json() -> None:
    raw = '<think>Check tax 18% on 10000.</think>{"invoice_id":"INV-1001","total_inr":11800}'
    res = parse_reasoning_stream(raw, hit_max_tokens=False)
    assert res.closed_reasoning is True
    assert res.truncated_before_json is False
    assert res.valid_json_payload is True
    assert res.parsed_payload is not None
    assert res.parsed_payload["total_inr"] == 11800
    assert res.finish_reason == "stop"


def test_reasoning_parser_flags_silent_truncation_inside_think_block() -> None:
    raw = "<think>Verifying HSN code 998314 and line item subtotals..."
    res = parse_reasoning_stream(raw, hit_max_tokens=True)
    assert res.closed_reasoning is False
    assert res.truncated_before_json is True
    assert res.valid_json_payload is False
    assert res.content == ""
    assert res.finish_reason == "length"


def test_truncation_probability_monotone_in_max_tokens_and_zero_under_safe_cap() -> None:
    p_low = truncation_probability_lognormal(448, 220, 6, 140.0, 0.45)
    p_mid = truncation_probability_lognormal(512, 220, 6, 140.0, 0.45)
    p_high = truncation_probability_lognormal(768, 220, 6, 140.0, 0.45)
    p_capped = truncation_probability_lognormal(768, 220, 6, 140.0, 0.45, reasoning_cap_tokens=416)

    assert p_low > p_mid > p_high > 0.0
    assert p_capped == 0.0


def test_truncation_probability_is_one_when_budget_smaller_than_json() -> None:
    assert truncation_probability_lognormal(200, 220, 6, 140.0, 0.45) == 1.0


def test_saffron_budget_plan_eliminates_structural_truncation() -> None:
    plan = plan_reasoning_budget(
        max_tokens_configured=512,
        json_payload_tokens=220,
        delimiter_tokens=6,
        reasoning_median_tokens=140.0,
        reasoning_sigma=0.45,
    )
    assert 4.0 < plan.uncapped_truncation_pct < 8.0
    assert plan.capped_truncation_prob == 0.0
    assert plan.recommended_max_tokens >= plan.recommended_reasoning_cap + 6 + math.ceil(220 * 1.25)


def test_retry_collapse_economics_quantifies_savings() -> None:
    rep = compute_retry_collapse()
    assert rep.baseline_retries == 72_000
    assert rep.fixed_retries == 4_200
    assert rep.retries_avoided_vs_api == 67_800
    assert rep.fixed_semantic_retry_rate_pct < 0.5
    assert rep.monthly_retry_cost_saved_usd > 350.0
    assert math.isclose(rep.monthly_retry_cost_saved_inr, rep.monthly_retry_cost_saved_usd * 90.0, abs_tol=1.0)


def test_semantic_auditor_catches_arithmetic_and_tax_slab_hallucinations() -> None:
    good = audit_invoice_semantics(
        {
            "invoice_id": "INV-1000",
            "gstin": "27AABCS1429B1Z5",
            "subtotal_inr": 5000,
            "tax_inr": 900,
            "total_inr": 5900,
            "currency": "INR",
        }
    )
    assert good.syntactically_valid and good.semantically_valid and not good.violations

    bad = audit_invoice_semantics(
        {
            "invoice_id": "INV-1001",
            "gstin": "99AABCS1429B1Z5",
            "subtotal_inr": 5000,
            "tax_inr": 750,
            "total_inr": 6000,
            "currency": "INR",
        }
    )
    assert bad.syntactically_valid is True
    assert bad.semantically_valid is False
    assert any(v.startswith("invalid_gstin_state_code") for v in bad.violations)
    assert any(v.startswith("arithmetic_mismatch") for v in bad.violations)
    assert any(v.startswith("invalid_gst_slab") for v in bad.violations)


# ---------------------------------------------------------------------------
# 4. Tool-Call Parser Drift & Aldermoor Deterministic Schema Pinning Tests
# ---------------------------------------------------------------------------


def test_parser_drift_matrix_has_5_diagonal_matches_and_20_off_diagonal_leaks() -> None:
    matrix_rep = run_parser_drift_matrix()
    assert matrix_rep["total_pairs"] == 25
    assert matrix_rep["diagonal_matched_ok"] == 5
    assert matrix_rep["off_diagonal_silent_leaks"] == 20
    assert matrix_rep["nilgiri_incident_broken"]["extracted_calls"] == 0
    assert matrix_rep["nilgiri_incident_broken"]["leaked_markup"] is True
    assert matrix_rep["nilgiri_incident_fixed"]["extracted_calls"] == 1
    assert matrix_rep["nilgiri_incident_fixed"]["leaked_markup"] is False


def test_parse_tool_calls_rejects_unknown_parser_name() -> None:
    with pytest.raises(ValueError):
        parse_tool_calls("<tool_call>{}</tool_call>", parser_name="nonexistent_parser")


def test_parse_tool_calls_handles_malformed_json_inside_tag() -> None:
    out = parse_tool_calls("<tool_call>{bad json}</tool_call>", parser_name="qwen_hermes")
    assert len(out.tool_calls) == 0
    assert out.parse_error is not None and out.parse_error.startswith("json_decode_error")


def test_aldermoor_manifest_pin_is_key_order_invariant_and_detects_all_drifts() -> None:
    reordered_schema = dict(reversed(list(INVOICE_SCHEMA_V2.items())))
    pin_a = build_pinned_schema_manifest(
        schema_obj=INVOICE_SCHEMA_V2,
        schema_id="aldermoor.v2",
        schema_version="2.1.0",
        grammar_backend="xgrammar",
        grammar_backend_version="0.1.19",
        tokenizer_sha256="tok_sha",
        chat_template_sha256="tpl_sha",
    )
    pin_b = build_pinned_schema_manifest(
        schema_obj=reordered_schema,
        schema_id="aldermoor.v2",
        schema_version="2.1.0",
        grammar_backend="xgrammar",
        grammar_backend_version="0.1.19",
        tokenizer_sha256="tok_sha",
        chat_template_sha256="tpl_sha",
    )
    assert pin_a.manifest_sha256 == pin_b.manifest_sha256

    ok, drifts = verify_pinned_schema_manifest(
        expected=pin_a,
        live_schema_obj={**INVOICE_SCHEMA_V2, "title": "MutatedTitle"},
        live_grammar_backend="llguidance",
        live_grammar_backend_version="0.7.1",
        live_tokenizer_sha256="tok_sha_new",
        live_chat_template_sha256="tpl_sha_new",
    )
    assert ok is False
    assert len(drifts) == 5


def test_framework6_contract_gate_blocks_semantic_and_pin_failures() -> None:
    pin = build_pinned_schema_manifest(
        schema_obj=INVOICE_SCHEMA_V2,
        schema_id="saffron.invoice.v2",
        schema_version="2.0.0",
        grammar_backend="xgrammar",
        grammar_backend_version="0.1.19",
        tokenizer_sha256="tok",
        chat_template_sha256="tpl",
    )
    good_raw = (
        '<think>18% GST on 2000 is 360.</think>'
        '{"invoice_id":"INV-9001","gstin":"27AABCS1429B1Z5","subtotal_inr":2000,"tax_inr":360,"total_inr":2360,"currency":"INR"}'
    )
    rep_ok = evaluate_framework6_contract(
        good_raw, False, pin, INVOICE_SCHEMA_V2, "xgrammar", "0.1.19", "tok", "tpl"
    )
    assert rep_ok.admitted is True
    assert rep_ok.rejection_reasons == ()

    bad_raw = (
        '<think>18% GST on 2000 is 360.</think>'
        '{"invoice_id":"INV-9001","gstin":"27AABCS1429B1Z5","subtotal_inr":2000,"tax_inr":360,"total_inr":2500,"currency":"INR"}'
    )
    rep_bad = evaluate_framework6_contract(
        bad_raw, False, pin, INVOICE_SCHEMA_V2, "xgrammar", "0.1.19", "tok", "tpl"
    )
    assert rep_bad.syntax_valid_json is True
    assert rep_bad.semantic_valid is False
    assert rep_bad.admitted is False


# ---------------------------------------------------------------------------
# 5. End-to-End Lab Runner & Summary Artifact Verification Test
# ---------------------------------------------------------------------------


def test_lab_runner_executes_cleanly_and_writes_deterministic_summary(tmp_path: Path) -> None:
    summary = run_lab(output_dir=tmp_path)
    out_file = tmp_path / "summary.json"
    assert out_file.exists()

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["unit"] == 38
    assert loaded["section_a_fsm_and_jump_forward"]["constrained_valid_pct"] == 100.0
    assert loaded["section_a_fsm_and_jump_forward"]["unconstrained_valid_pct"] == 0.0
    assert loaded["section_a_fsm_and_jump_forward"]["mean_step_reduction_pct"] > 20.0
    assert loaded["section_c_reasoning_and_saffron_retries"]["saffron_budget_plan"]["capped_truncation_prob"] == 0.0
    assert loaded["section_d_tool_drift_and_aldermoor_pinning"]["nilgiri_parser_drift_matrix"]["off_diagonal_silent_leaks"] == 20
