"""Rigorous pytest suite for Unit 31: The selection funnel (shlh.funnel).

Verifies:
  - Catalog size (32 models) and case-ledger fidelity
  - Decimal GB vs binary GiB memory budget arithmetic (Framework 4)
  - MoE vs dense prefill/decode latency & concurrency envelope (Framework 5)
  - Non-compensatory hard-gate invariants across all 5 stages
  - Exact Wilson 95% CI lower bound and boundary checks
  - CPCA formula, error-cost crossover closed-form solution, and monotonicity
  - Multi-objective Pareto frontier dominance & witness consistency
  - Sensitivity sweeps (fertility k, error cost C_err, utilisation u) never
    reviving hard-gate-eliminated candidates
  - Re-evaluation trigger engine policy rules
  - Deterministic SHA-256 Selection Record ADR sealing
  - End-to-end Tier T0 lab execution & summary.json schema invariants
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from labs.ch31.run_ch31 import run_lab
from shlh.funnel import (
    ReevaluationEvent,
    build_aldermoor_airgap_workload,
    build_candidate_catalog,
    build_nilgiri_deskside_workload,
    build_saffron_invoice_workload,
    build_saffron_knowledge_workload,
    build_selection_record_adr,
    compute_cpca,
    compute_memory_and_latency_envelope,
    compute_pareto_frontier,
    evaluate_reevaluation_triggers,
    find_error_cost_crossover,
    find_fertility_crossover,
    get_hardware_targets,
    run_selection_funnel,
    sweep_error_cost_and_utilisation,
    sweep_fertility_sensitivity,
    wilson_lower_bound,
)

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_has_at_least_30_unique_models_across_major_families():
    catalog = build_candidate_catalog()
    assert len(catalog) == 32
    ids = [m.model_id for m in catalog]
    assert len(set(ids)) == len(ids)
    families = {m.family for m in catalog}
    for required in ("llama", "qwen", "deepseek", "mistral", "gemma", "phi", "gpt-oss"):
        assert required in families, f"Missing model family: {required}"


def test_hardware_gb_vs_gib_conversion_exact():
    hw = get_hardware_targets()["saffron_h100_1x"]
    assert hw.total_memory_gb == pytest.approx(80.0, rel=1e-9)
    assert hw.total_memory_gib == pytest.approx(80e9 / (1024**3), rel=1e-9)
    assert hw.total_memory_gib == pytest.approx(74.505806, rel=1e-5)
    assert hw.usable_memory_gb == pytest.approx(72.0, rel=1e-9)
    nilgiri = get_hardware_targets()["nilgiri_box_128gb"]
    assert nilgiri.usable_memory_gb == pytest.approx(96.0, rel=1e-9)


def test_wilson_lower_bound_exact_and_boundaries():
    # Exact check for 1964 / 2000 (gemma-4-31b on invoice_extraction)
    lb = wilson_lower_bound(1964, 2000)
    assert 0.975 < lb < 0.982
    assert wilson_lower_bound(0, 100) == pytest.approx(0.0, abs=1e-12)
    assert wilson_lower_bound(100, 100) > 0.96
    assert wilson_lower_bound(0, 0) == 0.0
    with pytest.raises(ValueError):
        wilson_lower_bound(101, 100)
    with pytest.raises(ValueError):
        wilson_lower_bound(-1, 100)


def test_stage1_non_compensatory_osi_and_commercial_gates():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    res = run_selection_funnel(catalog, spec)
    traces = {t.model.model_id: t for t in res.traces}

    # Non-commercial licences must die at Stage 1
    assert traces["pixtral-large-124b"].eliminated_at_stage == 1
    assert traces["command-a-111b"].eliminated_at_stage == 1
    # Custom licences must die at Stage 1 under Saffron's ERP API OSI rule
    for custom_id in ("kimi-k3", "mistral-large-4", "nemotron-3-super", "llama-4-scout-109b-a17b", "gemma-3-27b-it"):
        assert traces[custom_id].eliminated_at_stage == 1
        assert any("non_osi_licence" in r for r in traces[custom_id].verdicts[0].reasons)


def test_aldermoor_stage1_enforces_osi_and_mirrored_license_manifest():
    catalog = build_candidate_catalog()
    spec = build_aldermoor_airgap_workload()
    res = run_selection_funnel(catalog, spec)
    traces = {t.model.model_id: t for t in res.traces}

    # Mistral Large 4 fails strict OSI rule in air gap (Ch5 case ledger)
    assert traces["mistral-large-4"].eliminated_at_stage == 1
    # Unmirrored OSI models stay blocked at Stage 1 (Ch6 case ledger)
    for unmirrored in ("qwen3.5-397b-a17b", "qwen3.6-35b-a3b", "qwen3.8-27b", "sarvam-105b", "deepseek-v4-flash"):
        assert traces[unmirrored].eliminated_at_stage == 1
        assert "airgap_license_not_mirrored" in traces[unmirrored].verdicts[0].reasons


def test_stage2_eliminates_text_only_for_invoices_and_short_context_for_assistant():
    catalog = build_candidate_catalog()
    inv_res = run_selection_funnel(catalog, build_saffron_invoice_workload())
    inv_traces = {t.model.model_id: t for t in inv_res.traces}
    assert inv_traces["gpt-oss-120b"].eliminated_at_stage == 2
    assert any("missing_modality:image" in r for r in inv_traces["gpt-oss-120b"].verdicts[1].reasons)

    kn_res = run_selection_funnel(catalog, build_saffron_knowledge_workload())
    kn_traces = {t.model.model_id: t for t in kn_res.traces}
    # phi-4-14b has 16,384 ctx < 32,768 and lacks tool calling
    assert kn_traces["phi-4-14b"].eliminated_at_stage == 2
    assert any("context_too_short" in r for r in kn_traces["phi-4-14b"].verdicts[1].reasons)
    # deepseek-r1-distill-qwen-32b lacks tool calling for knowledge_assistant
    assert kn_traces["deepseek-r1-distill-qwen-32b"].eliminated_at_stage == 2
    assert "no_tool_calling" in kn_traces["deepseek-r1-distill-qwen-32b"].verdicts[1].reasons


def test_stage3_memory_envelope_rejects_qwen397b_on_nilgiri_box():
    catalog = build_candidate_catalog()
    spec = build_nilgiri_deskside_workload()
    qwen397 = next(m for m in catalog if m.model_id == "qwen3.5-397b-a17b")
    env = compute_memory_and_latency_envelope(qwen397, spec)
    # 397B * 0.5625 B/param = 223.3125 GB > 96.0 GB usable
    assert env.weights_gb == pytest.approx(223.3125, rel=1e-4)
    assert not env.fits_memory
    assert env.max_concurrent_slots == 0


def test_stage3_gemma4_31b_fp8_memory_and_kv_on_h100():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    g31 = next(m for m in catalog if m.model_id == "gemma-4-31b")
    env = compute_memory_and_latency_envelope(g31, spec)
    # 30.7B at FP8 (1.0 B/param) = 30.7 GB, headroom = 72.0 - 30.7 = 41.3 GB (matches Ch5/Ch8!)
    assert env.weights_gb == pytest.approx(30.7, rel=1e-4)
    assert env.headroom_after_weights_gb == pytest.approx(41.3, rel=1e-4)
    assert env.fits_memory
    assert env.meets_concurrency
    assert env.meets_latency_slo


def test_stage4_severe_failure_veto_is_non_compensatory():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    res = run_selection_funnel(catalog, spec)
    traces = {t.model.model_id: t for t in res.traces}

    # Tiny vision models have ultra-low compute cost but must be vetoed on severe failures
    for tiny in ("phi-4-multimodal-5.6b", "qwen3.5-vl-7b", "gemma-4-e4b"):
        t = traces[tiny]
        assert t.eliminated_at_stage == 4
        assert any("severe_failure_veto" in r for r in t.verdicts[3].reasons)
        assert tiny not in res.pareto_frontier_ids
        assert tiny not in res.shortlist_ids


def test_stage5_unpinned_weights_or_high_shadow_divergence_blocked():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    # Mutate gemma-4-31b copy so weights hash is unpinned
    mutated = [
        dataclasses.replace(m, weights_sha256_pinned=False)
        if m.model_id == "gemma-4-31b"
        else m
        for m in catalog
    ]
    res = run_selection_funnel(mutated, spec)
    g31_trace = next(t for t in res.traces if t.model.model_id == "gemma-4-31b")
    assert g31_trace.eliminated_at_stage == 5
    assert "weights_hash_unpinned" in g31_trace.verdicts[4].reasons
    assert res.promoted_winner_id != "gemma-4-31b"


def test_cpca_formula_exact_and_utilisation_validation():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    g31 = next(m for m in catalog if m.model_id == "gemma-4-31b")
    obs = spec.evals["gemma-4-31b"]
    env = compute_memory_and_latency_envelope(g31, spec)
    econ = compute_cpca(g31, spec, obs, env)

    expected_q = 1964 / 2000
    expected_err = (1.0 - expected_q) * 0.37
    expected_cpca = (econ.compute_cost_per_call_usd + expected_err) / expected_q
    assert econ.quality_rate == pytest.approx(expected_q, rel=1e-6)
    assert econ.error_cost_per_call_usd == pytest.approx(expected_err, rel=1e-5)
    assert econ.cpca_usd == pytest.approx(expected_cpca, rel=1e-4)

    # Higher utilisation strictly lowers compute cost per call
    econ_hi = compute_cpca(g31, spec, obs, env, utilisation_override=0.80)
    econ_lo = compute_cpca(g31, spec, obs, env, utilisation_override=0.20)
    assert econ_hi.compute_cost_per_call_usd < econ_lo.compute_cost_per_call_usd
    assert econ_lo.compute_cost_per_call_usd == pytest.approx(
        4.0 * econ_hi.compute_cost_per_call_usd, rel=1e-2
    )

    with pytest.raises(ValueError):
        compute_cpca(g31, spec, obs, env, utilisation_override=0.0)
    with pytest.raises(ValueError):
        compute_cpca(g31, spec, obs, env, utilisation_override=1.2)


def test_error_cost_crossover_closed_form_matches_cpca_equality():
    c_a, q_a = 0.000204, 0.9710
    c_b, q_b = 0.000458, 0.9820
    c_star = find_error_cost_crossover(c_a, q_a, c_b, q_b)
    assert c_star is not None
    cpca_a = (c_a + (1.0 - q_a) * c_star) / q_a
    cpca_b = (c_b + (1.0 - q_b) * c_star) / q_b
    assert cpca_a == pytest.approx(cpca_b, rel=1e-5)

    # Identical quality yields None
    assert find_error_cost_crossover(0.001, 0.95, 0.002, 0.95) is None
    # Strictly cheaper AND higher quality yields None (no positive crossover)
    assert find_error_cost_crossover(0.001, 0.98, 0.002, 0.95) is None


def test_pareto_frontier_dominance_witnesses_are_exact():
    catalog = build_candidate_catalog()
    res = run_selection_funnel(catalog, build_saffron_invoice_workload())
    stage5 = [t for t in res.traces if t.eliminated_at_stage is None]
    frontier, dom_map = compute_pareto_frontier(stage5)

    assert set(frontier) == {"gemma-4-31b", "qwen3.5-vl-32b", "gemma-4-26b-a4b"}
    # mistral-small-3.2-24b is strictly dominated by gemma-4-26b-a4b
    assert "mistral-small-3.2-24b" not in frontier
    assert "gemma-4-26b-a4b" in dom_map["mistral-small-3.2-24b"]

    # Every dominance witness must truly be >= quality, <= CPCA, <= latency
    by_id = {t.model.model_id: t for t in stage5}
    for victim_id, dominators in dom_map.items():
        v = by_id[victim_id]
        for dom_id in dominators:
            d = by_id[dom_id]
            assert d.economics.quality_rate >= v.economics.quality_rate
            assert d.economics.cpca_usd <= v.economics.cpca_usd
            assert d.memory_envelope.e2e_ms_p95 <= v.memory_envelope.e2e_ms_p95


def test_saffron_invoice_funnel_promotes_gemma4_31b_and_beats_api_cpca():
    catalog = build_candidate_catalog()
    spec = build_saffron_invoice_workload()
    res = run_selection_funnel(catalog, spec)
    assert res.promoted_winner_id == "gemma-4-31b"
    assert res.shortlist_ids == ["gemma-4-31b", "qwen3.5-vl-32b", "gemma-4-26b-a4b"]
    winner = next(t for t in res.traces if t.model.model_id == "gemma-4-31b")
    api_cpca = (
        spec.baseline_api_cost_per_call_usd
        + (1.0 - spec.baseline_api_quality) * spec.error_cost_usd
    ) / spec.baseline_api_quality
    assert winner.economics is not None
    assert winner.economics.cpca_usd < api_cpca * 0.60  # >40% CPCA reduction


def test_saffron_knowledge_assistant_funnel_and_fertility_regime_flip():
    catalog = build_candidate_catalog()
    res = run_selection_funnel(catalog, build_saffron_knowledge_workload())
    assert res.promoted_winner_id == "gpt-oss-120b"
    assert set(res.pareto_frontier_ids) == {
        "gpt-oss-120b",
        "qwen3.6-35b-a3b",
        "gemma-4-26b-a4b",
    }

    k_cross = find_fertility_crossover(res, "gpt-oss-120b", "sarvam-105b")
    assert k_cross is not None
    assert 1.5 < k_cross < 2.5

    # Below crossover gpt-oss-120b wins; above crossover sarvam-105b wins
    pts = sweep_fertility_sensitivity(
        res,
        [1.0, 2.5],
        target_model_ids=("gpt-oss-120b", "sarvam-105b"),
    )
    assert pts[0].winner_model_id == "gpt-oss-120b"
    assert pts[1].winner_model_id == "sarvam-105b"


def test_sensitivity_phase_map_never_revives_eliminated_models():
    catalog = build_candidate_catalog()
    res = run_selection_funnel(catalog, build_saffron_invoice_workload())
    phase = sweep_error_cost_and_utilisation(
        res,
        error_cost_grid=[0.005, 0.02, 0.37],
        utilisation_grid=[0.10, 0.55, 0.80],
    )
    eliminated_ids = {t.model.model_id for t in res.traces if t.eliminated_at_stage is not None}
    for row in phase["winner_grid"]:
        for winner_id in row:
            assert winner_id not in eliminated_ids
    # At ultra-low error cost & low utilisation, fast MoE gemma-4-26b-a4b wins
    assert phase["winner_grid"][0][0] == "gemma-4-26b-a4b"
    # At Saffron's operating point (C_err=0.37, u=0.55), gemma-4-31b wins
    assert phase["winner_grid"][2][1] == "gemma-4-31b"


def test_nilgiri_and_aldermoor_contrasting_funnels():
    catalog = build_candidate_catalog()
    nil_res = run_selection_funnel(catalog, build_nilgiri_deskside_workload())
    assert nil_res.promoted_winner_id == "gpt-oss-120b"
    assert "qwen3.6-35b-a3b" in nil_res.shortlist_ids
    assert "qwen3.5-397b-a17b" not in nil_res.shortlist_ids

    ald_res = run_selection_funnel(catalog, build_aldermoor_airgap_workload())
    assert ald_res.promoted_winner_id == "gpt-oss-120b"
    assert "gemma-4-31b" in ald_res.shortlist_ids
    assert ald_res.stage_survivor_counts[1] == 15  # Only OSI + mirrored LICENSE models


def test_reevaluation_trigger_engine_rules():
    spec = build_saffron_invoice_workload()
    events = [
        ReevaluationEvent("T1", "quarterly_schedule", "Due", days_since_last_run=90),
        ReevaluationEvent("T2", "quarterly_schedule", "Too soon", days_since_last_run=45),
        ReevaluationEvent("T3", "new_release", "Hype", claimed_cpca_reduction_pct=5.0, claimed_quality_gain_pts=0.2),
        ReevaluationEvent("T4", "new_release", "Step-change", claimed_cpca_reduction_pct=25.0, claimed_quality_gain_pts=0.5),
        ReevaluationEvent("T5", "licence_change", "Licence edit", affects_promoted_licence=True),
        ReevaluationEvent("T6", "drift_alert", "Severe breach", observed_severe_failure_rate=0.008),
        ReevaluationEvent("T7", "hardware_refresh", "Price cut", hardware_cost_delta_pct=-30.0),
        ReevaluationEvent("T8", "engine_deprecation", "Engine EOL"),
    ]
    decisions = {d.event_id: d for d in evaluate_reevaluation_triggers(events, spec)}

    assert decisions["T1"].should_rerun and decisions["T1"].scope == "full_funnel"
    assert not decisions["T2"].should_rerun and decisions["T2"].scope == "none"
    assert not decisions["T3"].should_rerun
    assert decisions["T4"].should_rerun and decisions["T4"].scope == "full_funnel"
    assert decisions["T5"].should_rerun and decisions["T5"].scope == "stage1_audit"
    assert decisions["T6"].should_rerun and decisions["T6"].scope == "full_funnel"
    assert decisions["T7"].should_rerun and decisions["T7"].scope == "stage3_4_rescore"
    assert decisions["T8"].should_rerun and decisions["T8"].scope == "stage3_4_rescore"


def test_selection_record_adr_sha256_is_deterministic_and_tamper_evident():
    catalog = build_candidate_catalog()
    res = run_selection_funnel(catalog, build_saffron_invoice_workload())
    adr1 = build_selection_record_adr(res, adr_id="ADR-0021")
    adr2 = build_selection_record_adr(res, adr_id="ADR-0021")
    adr_other_date = build_selection_record_adr(
        res, adr_id="ADR-0021", recorded_date="2026-12-04"
    )
    assert len(adr1.content_sha256) == 64
    assert adr1.content_sha256 == adr2.content_sha256
    assert adr1.content_sha256 != adr_other_date.content_sha256
    assert "ADR-0021" in adr1.markdown
    assert "gemma-4-31b" in adr1.markdown
    assert adr1.content_sha256 in adr1.markdown


def test_stage_survivor_counts_monotonically_non_increasing():
    catalog = build_candidate_catalog()
    for fn in (
        build_saffron_invoice_workload,
        build_saffron_knowledge_workload,
        build_nilgiri_deskside_workload,
        build_aldermoor_airgap_workload,
    ):
        res = run_selection_funnel(catalog, fn())
        counts = [res.stage_survivor_counts[s] for s in range(6)]
        assert counts[0] == 32
        for prev, nxt in zip(counts, counts[1:]):
            assert nxt <= prev


def test_lab_runner_writes_valid_summary_json_and_matches_schema():
    summary = run_lab()
    out_path = ROOT / "runs" / "ch31" / "summary.json"
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == summary
    assert loaded["unit"] == 31
    assert loaded["catalog_size"] == 32
    assert loaded["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert set(loaded["workloads"].keys()) == {
        "saffron_invoice_extraction",
        "saffron_knowledge_assistant",
        "nilgiri_deskside_coding",
        "aldermoor_airgap_records",
    }
    assert len(loaded["reevaluation_triggers"]) == 6
    assert loaded["sensitivity"]["knowledge_assistant_fertility_crossover_gpt_vs_sarvam"] is not None
    assert loaded["sensitivity"]["invoice_error_cost_crossover_gemma31b_vs_gemma26b_usd"] is not None
