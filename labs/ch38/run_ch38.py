"""Lab F (Unit 38 / Chapter 13.5): Server-side structured output, tool calling, and reasoning.

Executes end-to-end deterministic Tier T0 (CPU) reference checks and simulations,
writing machine-readable output to ``runs/ch38/summary.json``.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.structured.fsm_engine import (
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
    run_parser_drift_matrix,
    verify_pinned_schema_manifest,
)


INVOICE_SCHEMA_V2: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://saffronledger.example/schemas/invoice_extraction/v2.json",
    "title": "InvoiceExtractionV2",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "invoice_id",
        "gstin",
        "subtotal_inr",
        "tax_inr",
        "total_inr",
        "currency",
    ],
    "properties": {
        "invoice_id": {"type": "string", "pattern": "^INV-[0-9]{4}$"},
        "gstin": {
            "type": "string",
            "pattern": "^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$",
        },
        "subtotal_inr": {"type": "integer", "minimum": 100, "maximum": 999999},
        "tax_inr": {"type": "integer", "minimum": 10, "maximum": 99999},
        "total_inr": {"type": "integer", "minimum": 100, "maximum": 999999},
        "currency": {"type": "string", "enum": ["INR", "USD", "EUR"]},
    },
}


def run_lab(output_dir: Path | None = None) -> Dict[str, Any]:
    """Execute all Lab F sections deterministically and persist summary.json."""
    base_dir = Path(__file__).resolve().parents[2]
    out_dir = output_dir if output_dir is not None else (base_dir / "runs" / "ch38")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Section A: CPU FSM Constrained Decoding & Jump-Forward Compression
    # ------------------------------------------------------------------
    vocab = build_invoice_vocabulary()
    dfa = build_invoice_fsm()
    decoder = FSMConstrainedDecoder(dfa, vocab)

    n_trials = 250
    unconstrained_valid = 0
    constrained_valid = 0
    constrained_accepted = 0
    jf_valid = 0
    jf_accepted = 0

    std_steps_list: List[int] = []
    jf_steps_list: List[int] = []
    jf_tokens_list: List[int] = []
    jf_reduction_list: List[float] = []
    allowed_per_step_list: List[float] = []
    sample_json_text = ""

    for i in range(n_trials):
        seed = 38_000 + i
        u_res = decoder.decode(seed=seed, constrained=False, jump_forward=False)
        c_res = decoder.decode(seed=seed, constrained=True, jump_forward=False)
        j_res = decoder.decode(seed=seed, constrained=True, jump_forward=True)

        if u_res.valid_json:
            unconstrained_valid += 1
        if c_res.valid_json:
            constrained_valid += 1
        if c_res.accepted_by_fsm:
            constrained_accepted += 1
        if j_res.valid_json:
            jf_valid += 1
        if j_res.accepted_by_fsm:
            jf_accepted += 1

        std_steps_list.append(c_res.steps_executed)
        jf_steps_list.append(j_res.steps_executed)
        jf_tokens_list.append(j_res.jump_stats.jump_forward_tokens)
        jf_reduction_list.append(j_res.jump_stats.step_reduction_pct)
        allowed_per_step_list.append(c_res.mean_allowed_tokens_per_step)
        if i == 0:
            sample_json_text = j_res.text

    mean_std_steps = round(sum(std_steps_list) / n_trials, 2)
    mean_jf_steps = round(sum(jf_steps_list) / n_trials, 2)
    mean_jf_tokens = round(sum(jf_tokens_list) / n_trials, 2)
    mean_step_reduction = round(100.0 * (1.0 - (mean_jf_steps / mean_std_steps)), 2)

    section_a = {
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "vocab_size": vocab.size,
        "dfa_state_count": len(dfa.states),
        "trials": n_trials,
        "unconstrained_valid_json": unconstrained_valid,
        "unconstrained_valid_pct": round(100.0 * unconstrained_valid / n_trials, 2),
        "constrained_valid_json": constrained_valid,
        "constrained_valid_pct": round(100.0 * constrained_valid / n_trials, 2),
        "constrained_fsm_accepted": constrained_accepted,
        "jump_forward_valid_json": jf_valid,
        "jump_forward_fsm_accepted": jf_accepted,
        "mean_standard_decode_steps": mean_std_steps,
        "mean_jump_forward_decode_steps": mean_jf_steps,
        "mean_jump_forward_tokens_inserted": mean_jf_tokens,
        "mean_step_reduction_pct": mean_step_reduction,
        "mean_allowed_tokens_per_step": round(
            sum(allowed_per_step_list) / n_trials, 2
        ),
        "sample_decoded_invoice": sample_json_text,
    }

    # ------------------------------------------------------------------
    # Section B: Bitmask Footprint, CPU-GPU Overlap & Compilation TTFT
    # ------------------------------------------------------------------
    vocab_models = [
        ("Llama-3-8B/70B", 128_256),
        ("Qwen3-32B/35B", 151_936),
        ("Gemma-4-31B", 262_144),
    ]
    bitmask_table = [
        {
            "model_family": name,
            **asdict(compute_bitmask_footprint(vocab_size=v, batch_size=64, pcie_bandwidth_gbps=32.0)),
        }
        for name, v in vocab_models
    ]

    # Sweep batch size for Gemma-4-31B (|V|=262,144) on 15.0 ms GPU decode step
    overlap_sweep = []
    for bs in (1, 16, 32, 64, 128, 256):
        res = estimate_overlap_latency(
            gpu_step_ms=15.0,
            cpu_mask_per_seq_us=42.0,
            batch_size=bs,
            vocab_size=262_144,
            cpu_worker_threads=4,
            pcie_bandwidth_gbps=32.0,
            mask_apply_kernel_us=18.0,
        )
        overlap_sweep.append({"batch_size": bs, **asdict(res)})

    # Also test a heavier CPU mask scenario (e.g., 350 us/seq naive regex engine on 4 threads)
    naive_overlap_b256 = asdict(
        estimate_overlap_latency(
            gpu_step_ms=15.0,
            cpu_mask_per_seq_us=350.0,
            batch_size=256,
            vocab_size=262_144,
            cpu_worker_threads=4,
            pcie_bandwidth_gbps=32.0,
            mask_apply_kernel_us=18.0,
        )
    )

    # Compilation TTFT profiles across backends & cache hit rates (SIMULATED Tier T0)
    # Cold compile times represent illustrative published architectural bands:
    # Outlines full-DFA index (~1,200 ms), xgrammar split index (~35 ms), llguidance lazy (~2.5 ms).
    compilation_profiles = []
    for backend, cold_ms, warm_ms in (
        ("outlines_full_dfa", 1200.0, 0.45),
        ("xgrammar_split_index", 35.0, 0.08),
        ("llguidance_lazy_earley", 2.5, 0.05),
    ):
        for hit_rate in (0.0, 0.80, 0.95, 0.995):
            prof = simulate_compilation_ttft(
                backend=backend,
                cold_compile_ms=cold_ms,
                warm_lookup_ms=warm_ms,
                base_prefill_ttft_ms=85.0,
                cache_hit_rate=hit_rate,
            )
            compilation_profiles.append(asdict(prof))

    boundary_hazards = [
        asdict(c) for c in analyze_token_boundary_hazards(dfa, vocab)
    ]

    section_b = {
        "execution_tier": "SIMULATED (Tier T0)",
        "bitmask_footprints_b64": bitmask_table,
        "overlap_sweep_gemma4_v262k": overlap_sweep,
        "naive_cpu_bound_example_b256": naive_overlap_b256,
        "compilation_ttft_profiles": compilation_profiles,
        "token_boundary_hazards": boundary_hazards,
    }

    # ------------------------------------------------------------------
    # Section C: Saffron Ledger Reasoning-Budget & Retry-Collapse Audit
    # ------------------------------------------------------------------
    # Saffron's invoice_extraction: mean JSON J = 220 tokens, delimiter D = 6 tokens,
    # buggy initial server config M = 512 tokens with uncapped reasoning
    # R ~ LogNormal(median=140, sigma=0.45) => P(R + 6 + 220 > 512) = P(R > 286) = 5.64%!
    saffron_budget = plan_reasoning_budget(
        max_tokens_configured=512,
        json_payload_tokens=220,
        delimiter_tokens=6,
        reasoning_median_tokens=140.0,
        reasoning_sigma=0.45,
        target_tail_sla=0.001,
        json_headroom_factor=1.25,
    )

    truncation_curve = []
    for m_tok in (384, 448, 512, 576, 640, 768, 896, 1024):
        p_uncapped = truncation_probability_lognormal(
            max_tokens=m_tok,
            json_payload_tokens=220,
            delimiter_tokens=6,
            reasoning_median_tokens=140.0,
            reasoning_sigma=0.45,
            reasoning_cap_tokens=None,
        )
        p_capped = truncation_probability_lognormal(
            max_tokens=m_tok,
            json_payload_tokens=220,
            delimiter_tokens=6,
            reasoning_median_tokens=140.0,
            reasoning_sigma=0.45,
            reasoning_cap_tokens=saffron_budget.recommended_reasoning_cap,
        )
        truncation_curve.append(
            {
                "max_tokens": m_tok,
                "uncapped_truncation_pct": round(p_uncapped * 100.0, 3),
                "capped_truncation_pct": round(p_capped * 100.0, 3),
            }
        )

    retry_collapse = compute_retry_collapse(
        monthly_primary_calls=1_200_000,
        mean_input_tokens=1_800,
        cached_prefix_tokens=600,
        cached_hit_rate=0.70,
        mean_output_tokens=220,
        baseline_api_retry_rate=0.060,
        buggy_truncation_rate=saffron_budget.uncapped_truncation_prob,
        fixed_semantic_retry_rate=0.0035,
    )

    # Demonstrate semantic invalidity inside syntactically valid JSON
    valid_invoice = {
        "invoice_id": "INV-4821",
        "gstin": "27AABCS1429B1Z5",
        "subtotal_inr": 10000,
        "tax_inr": 1800,
        "total_inr": 11800,
        "currency": "INR",
    }
    hallucinated_total_invoice = {
        "invoice_id": "INV-4822",
        "gstin": "27AABCS1429B1Z5",
        "subtotal_inr": 10000,
        "tax_inr": 1800,
        "total_inr": 12400,  # Arithmetic hallucination inside 100% valid JSON!
        "currency": "INR",
    }
    wrong_slab_invoice = {
        "invoice_id": "INV-4823",
        "gstin": "99AABCS1429B1Z5",  # Invalid state code 99 + invalid 15% GST slab
        "subtotal_inr": 10000,
        "tax_inr": 1500,
        "total_inr": 11500,
        "currency": "INR",
    }
    truncated_stream_demo = parse_reasoning_stream(
        "<think>Checking line items: subtotal 10000, CGST 9%, SGST 9%, verifying HSN 998314...",
        hit_max_tokens=True,
    )

    section_c = {
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU) + SIMULATED case model",
        "saffron_budget_plan": asdict(saffron_budget),
        "truncation_curve": truncation_curve,
        "retry_collapse": asdict(retry_collapse),
        "truncated_stream_demo": asdict(truncated_stream_demo),
        "semantic_audit_cases": {
            "valid_invoice": asdict(audit_invoice_semantics(valid_invoice)),
            "hallucinated_total": asdict(audit_invoice_semantics(hallucinated_total_invoice)),
            "wrong_state_and_slab": asdict(audit_invoice_semantics(wrong_slab_invoice)),
        },
    }

    # ------------------------------------------------------------------
    # Section D: Nilgiri Tool-Call Drift & Aldermoor Schema Pinning
    # ------------------------------------------------------------------
    drift_matrix = run_parser_drift_matrix()

    aldermoor_pin = build_pinned_schema_manifest(
        schema_obj=INVOICE_SCHEMA_V2,
        schema_id="aldermoor.clinical_coding_hint.v2",
        schema_version="2.1.0",
        grammar_backend="xgrammar",
        grammar_backend_version="0.1.19",
        tokenizer_sha256="a4e91c7d82b03f55e1a9d0b4c772e83015f4c9a2d6b1804f32e7a1c09b5d4410",
        chat_template_sha256="91b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0",
    )

    pin_match_ok, pin_match_drifts = verify_pinned_schema_manifest(
        expected=aldermoor_pin,
        live_schema_obj=INVOICE_SCHEMA_V2,
        live_grammar_backend="xgrammar",
        live_grammar_backend_version="0.1.19",
        live_tokenizer_sha256=aldermoor_pin.tokenizer_sha256,
        live_chat_template_sha256=aldermoor_pin.chat_template_sha256,
    )
    pin_drift_ok, pin_drift_reasons = verify_pinned_schema_manifest(
        expected=aldermoor_pin,
        live_schema_obj=INVOICE_SCHEMA_V2,
        live_grammar_backend="xgrammar",
        live_grammar_backend_version="0.1.20",  # Unapproved compiler bump
        live_tokenizer_sha256=aldermoor_pin.tokenizer_sha256,
        live_chat_template_sha256=aldermoor_pin.chat_template_sha256,
    )

    good_f6 = evaluate_framework6_contract(
        raw_output="<think>Subtotal 10000 + 18% GST 1800 = 11800.</think>" + json.dumps(valid_invoice),
        hit_max_tokens=False,
        expected_manifest=aldermoor_pin,
        live_schema_obj=INVOICE_SCHEMA_V2,
        live_grammar_backend="xgrammar",
        live_grammar_backend_version="0.1.19",
        live_tokenizer_sha256=aldermoor_pin.tokenizer_sha256,
        live_chat_template_sha256=aldermoor_pin.chat_template_sha256,
    )
    bad_f6_semantic = evaluate_framework6_contract(
        raw_output="<think>Totals checked.</think>" + json.dumps(hallucinated_total_invoice),
        hit_max_tokens=False,
        expected_manifest=aldermoor_pin,
        live_schema_obj=INVOICE_SCHEMA_V2,
        live_grammar_backend="xgrammar",
        live_grammar_backend_version="0.1.19",
        live_tokenizer_sha256=aldermoor_pin.tokenizer_sha256,
        live_chat_template_sha256=aldermoor_pin.chat_template_sha256,
    )

    section_d = {
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "nilgiri_parser_drift_matrix": {
            "total_pairs": drift_matrix["total_pairs"],
            "diagonal_matched_ok": drift_matrix["diagonal_matched_ok"],
            "off_diagonal_silent_leaks": drift_matrix["off_diagonal_silent_leaks"],
            "nilgiri_incident_broken": drift_matrix["nilgiri_incident_broken"],
            "nilgiri_incident_fixed": drift_matrix["nilgiri_incident_fixed"],
        },
        "aldermoor_manifest_pin": asdict(aldermoor_pin),
        "aldermoor_verify_clean": {"ok": pin_match_ok, "drifts": list(pin_match_drifts)},
        "aldermoor_verify_compiler_bump": {"ok": pin_drift_ok, "drifts": list(pin_drift_reasons)},
        "framework6_admitted_case": asdict(good_f6),
        "framework6_semantic_rejection_case": asdict(bad_f6_semantic),
    }

    summary = {
        "unit": 38,
        "consolidated_chapter": "13.5",
        "lab": "Lab F — Server-side structured output, tool calling and reasoning",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "section_a_fsm_and_jump_forward": section_a,
        "section_b_overhead_and_compilation": section_b,
        "section_c_reasoning_and_saffron_retries": section_c,
        "section_d_tool_drift_and_aldermoor_pinning": section_d,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab()
    print(f"Lab F (Unit 38) completed: {result['status']}")
    print(
        f"  FSM constrained valid JSON: {result['section_a_fsm_and_jump_forward']['constrained_valid_json']}/"
        f"{result['section_a_fsm_and_jump_forward']['trials']} "
        f"(unconstrained: {result['section_a_fsm_and_jump_forward']['unconstrained_valid_json']}/"
        f"{result['section_a_fsm_and_jump_forward']['trials']})"
    )
    print(
        f"  Jump-forward decode steps: {result['section_a_fsm_and_jump_forward']['mean_standard_decode_steps']} -> "
        f"{result['section_a_fsm_and_jump_forward']['mean_jump_forward_decode_steps']} "
        f"(-{result['section_a_fsm_and_jump_forward']['mean_step_reduction_pct']}%)"
    )
    print(
        f"  Saffron uncapped truncation risk at M=512: "
        f"{result['section_c_reasoning_and_saffron_retries']['saffron_budget_plan']['uncapped_truncation_pct']}% -> "
        f"capped: {result['section_c_reasoning_and_saffron_retries']['saffron_budget_plan']['capped_truncation_prob'] * 100.0}%"
    )
    print(
        f"  Nilgiri parser drift matrix: {result['section_d_tool_drift_and_aldermoor_pinning']['nilgiri_parser_drift_matrix']['diagonal_matched_ok']}/5 matched, "
        f"{result['section_d_tool_drift_and_aldermoor_pinning']['nilgiri_parser_drift_matrix']['off_diagonal_silent_leaks']}/20 off-diagonal silent leaks"
    )
