"""Rigorous test suite for Unit 70 (shlh.semcache & Lab M runner).

Covers:
  - Layer 1 exact cache fail-closed key validation, ACL invariance, tenant/role
    isolation, Unicode/whitespace canonicalisation, code-fence preservation,
    LRU eviction, TTL expiration, atomic epoch invalidation, tombstone blocking,
    CAS stale-writeback prevention, and binary vs decimal memory accounting.
  - Layer 2 partition-scoped semantic lookup, Stage-2 veto across numeric, date,
    statutory section, negation, modality, comparator, and entity/scope flips,
    exact net-economic-value formula S_net, break-even f*, and optimal theta*.
  - Layer 3 Poisson TTL warmth, write-surcharge break-even, prefix-busting proof,
    extractive compression citation integrity, and Lab M summary.json invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shlh.semcache import (
    CacheEconomicParams,
    CacheKeyComponents,
    CharNgramEmbedder,
    EpochRegistry,
    ExactResponseCache,
    ExtractivePromptCompressor,
    FRONTIER_EXPLICIT_WRITE_125X,
    FRONTIER_ZERO_WRITE_SURCHARGE,
    SemanticVetoEngine,
    VerifiedSemanticCache,
    breakeven_false_hit_rate,
    breakeven_warmth_for_write_surcharge,
    build_adversarial_benchmark,
    canonicalise_messages,
    canonicalise_text,
    compute_saffron_knowledge_assistant_call_cost,
    cosine_similarity,
    evaluate_cache_economics,
    evaluate_prefix_vs_compression,
    extract_invariance_slots,
    hash_acl_principals,
    poisson_prefix_warmth,
    size_cache_memory_budget,
    solve_optimal_theta_analytical,
    sweep_adversarial_thresholds,
)


def _sample_components(
    tenant: str = "saffron_in",
    acl: str | None = None,
    epoch: str = "c1:p1:t0:m1",
    text: str = "What is Clause 4.3?",
    model: str = "sha256:modelA",
    adapter: str = "none",
    profile: str = "26faf84c2606dd24",
) -> CacheKeyComponents:
    return CacheKeyComponents(
        tenant_id=tenant,
        user_role_acl_hash=acl or hash_acl_principals(["role:tax_analyst", "region:IN"]),
        model_digest=model,
        adapter_digest=adapter,
        generation_profile_fingerprint=profile,
        doc_corpus_epoch=epoch,
        canonical_messages=canonicalise_messages([{"role": "user", "content": text}]),
    )


# ---- Layer 1: Exact Cache & Atomic Invalidation ----

def test_acl_hash_is_order_and_duplicate_invariant_and_fails_closed():
    h1 = hash_acl_principals(["role:tax_analyst", "region:IN", "role:tax_analyst"])
    h2 = hash_acl_principals(["region:IN", "role:tax_analyst"])
    h3 = hash_acl_principals(["role:tax_partner", "region:IN"])
    assert h1 == h2
    assert h1 != h3
    with pytest.raises(ValueError):
        hash_acl_principals([])
    with pytest.raises(ValueError):
        hash_acl_principals(["   "])


def test_canonicalise_text_preserves_fenced_code_blocks():
    raw = "Check   indentation:\r\n```python\ndef f():\n    return   42\n```\r\nEnd   note."
    out = canonicalise_text(raw, collapse_whitespace=True)
    assert "```python\ndef f():\n    return   42\n```" in out
    assert "Check indentation:" in out
    assert "End note." in out
    assert "\r" not in out


def test_cache_key_fail_closed_on_missing_isolation_fields():
    base = _sample_components()
    assert len(base.exact_key()) == 64
    for bad_kwargs in (
        {"tenant_id": ""},
        {"user_role_acl_hash": "   "},
        {"model_digest": ""},
        {"adapter_digest": ""},
        {"generation_profile_fingerprint": ""},
        {"doc_corpus_epoch": ""},
    ):
        kw = {
            "tenant_id": base.tenant_id,
            "user_role_acl_hash": base.user_role_acl_hash,
            "model_digest": base.model_digest,
            "adapter_digest": base.adapter_digest,
            "generation_profile_fingerprint": base.generation_profile_fingerprint,
            "doc_corpus_epoch": base.doc_corpus_epoch,
            "canonical_messages": base.canonical_messages,
        }
        kw.update(bad_kwargs)
        bad = CacheKeyComponents(**kw)
        with pytest.raises(ValueError):
            bad.exact_key()


def test_exact_cache_tenant_role_model_adapter_profile_isolation():
    reg = EpochRegistry()
    cache = ExactResponseCache(reg, max_bytes=1024 * 1024, default_ttl_s=3600.0)
    ep_in = reg.current("saffron_in").token
    k0 = _sample_components(tenant="saffron_in", epoch=ep_in)
    assert cache.put(k0, "Answer A", now_s=100.0)

    # Same tenant, different role -> miss
    k_diff_role = _sample_components(
        tenant="saffron_in", acl=hash_acl_principals(["role:partner"]), epoch=ep_in
    )
    assert cache.get(k_diff_role, now_s=105.0) is None

    # Different tenant -> miss
    k_diff_tenant = _sample_components(tenant="saffron_eu", epoch=reg.current("saffron_eu").token)
    assert cache.get(k_diff_tenant, now_s=105.0) is None

    # Different model, adapter, or profile -> miss
    assert cache.get(_sample_components(tenant="saffron_in", epoch=ep_in, model="sha256:modelB"), now_s=105.0) is None
    assert cache.get(_sample_components(tenant="saffron_in", epoch=ep_in, adapter="sha256:lora1"), now_s=105.0) is None
    assert cache.get(_sample_components(tenant="saffron_in", epoch=ep_in, profile="deadbeef"), now_s=105.0) is None

    # Exact match -> hit
    hit = cache.get(k0, now_s=106.0)
    assert hit is not None and hit.response_text == "Answer A"


def test_exact_cache_atomic_epoch_bump_and_cas_stale_write_rejection():
    reg = EpochRegistry()
    cache = ExactResponseCache(reg)
    ep0 = reg.current("saffron_in").token
    k0 = _sample_components(tenant="saffron_in", epoch=ep0, text="Query 1")
    k_inflight = _sample_components(tenant="saffron_in", epoch=ep0, text="Query 2")
    assert cache.put(k0, "Old answer", now_s=10.0, cited_doc_ids=("DOC-1",))

    # Tombstone bumps epoch atomically
    ep1 = reg.tombstone_documents("saffron_in", ["DOC-1"], reason="DPDP erasure")
    assert ep1.token == "c1:p1:t1:m1"
    assert cache.get(k0, now_s=20.0) is None
    assert cache.stats.epoch_mismatches == 1

    # Stale in-flight write carrying ep0 must be rejected by CAS guard
    assert cache.put(k_inflight, "Stale completion", now_s=25.0) is False
    assert cache.stats.stale_write_rejections == 1

    # New epoch write citing tombstoned DOC-1 must ALSO be rejected
    k_new_tomb = _sample_components(tenant="saffron_in", epoch=ep1.token, text="Query 3")
    assert cache.put(k_new_tomb, "Leaked doc", now_s=30.0, cited_doc_ids=("DOC-1",)) is False
    assert cache.stats.tombstone_blocks == 1


def test_exact_cache_ttl_expiration_and_lru_eviction():
    reg = EpochRegistry()
    # Small capacity: enough for 1 entry (~280 B) but not 2
    cache = ExactResponseCache(reg, max_bytes=400, default_ttl_s=60.0)
    ep = reg.current("t1").token
    k1 = _sample_components(tenant="t1", epoch=ep, text="Q1")
    k2 = _sample_components(tenant="t1", epoch=ep, text="Q2")
    assert cache.put(k1, "A" * 50, now_s=100.0)
    assert cache.put(k2, "B" * 50, now_s=101.0)
    # k1 should have been evicted by LRU capacity cap
    assert cache.entry_count == 1
    assert cache.stats.evictions == 1
    assert cache.get(k1, now_s=102.0) is None
    assert cache.get(k2, now_s=102.0) is not None
    # After TTL expires (101 + 60 = 161), k2 expires
    assert cache.get(k2, now_s=162.0) is None
    assert cache.stats.ttl_expirations == 1


def test_exact_cache_stochastic_guard_blocks_write():
    reg = EpochRegistry()
    cache = ExactResponseCache(reg)
    k = _sample_components(tenant="t1", epoch=reg.current("t1").token)
    assert cache.put(k, "Creative draft", now_s=0.0, allow_stochastic=False) is False
    assert cache.entry_count == 0


def test_memory_sizing_distinguishes_binary_mib_from_decimal_mb():
    m = size_cache_memory_budget(
        active_entries=100_000,
        mean_response_bytes=1800,
        mean_citations=3,
        mean_citation_id_bytes=24,
        redis_allocator_overhead_factor=1.35,
    )
    assert m["per_entry_raw_bytes"] == 2176.0
    assert m["allocated_bytes"] == 293_760_000.0
    assert math.isclose(m["allocated_mb"], 293.76, rel_tol=1e-9)
    assert math.isclose(m["allocated_mib"], 293_760_000.0 / (1024 ** 2), rel_tol=1e-9)
    assert m["allocated_mb"] > m["allocated_mib"]  # 10^6 < 2^20


# ---- Layer 2: Semantic Cache, Structural Veto & Net-Economic-Value Solver ----

def test_veto_catches_numeric_fiscal_year_and_threshold_flips():
    ve = SemanticVetoEngine()
    d1 = ve.verify("What is the GST rate for FY 2025?", "What is the GST rate for FY 2026?")
    assert not d1.accepted and "numeric_or_date_mismatch" in d1.veto_reasons

    d2 = ve.verify(
        "Does Section 44AB apply above INR 50 lakh?",
        "Does Section 44AB apply above INR 75 lakh?",
    )
    assert not d2.accepted and "numeric_or_date_mismatch" in d2.veto_reasons

    d3 = ve.verify("Warfarin 5 mg daily discharge note", "Warfarin 50 mg daily discharge note")
    assert not d3.accepted and "numeric_or_date_mismatch" in d3.veto_reasons


def test_veto_catches_negation_and_modality_flips():
    ve = SemanticVetoEngine()
    d1 = ve.verify(
        "May we share client bank statements with an external auditor?",
        "May we NOT share client bank statements with an external auditor?",
    )
    assert not d1.accepted and "negation_polarity_flip" in d1.veto_reasons

    d2 = ve.verify(
        "Patient has history of penicillin allergy.",
        "Patient has no history of penicillin allergy.",
    )
    assert not d2.accepted and "negation_polarity_flip" in d2.veto_reasons

    d3 = ve.verify("Must staff encrypt laptops?", "May staff encrypt laptops?")
    assert not d3.accepted and "modality_strength_flip" in d3.veto_reasons


def test_veto_catches_entity_jurisdiction_section_and_comparator_flips():
    ve = SemanticVetoEngine()
    assert not ve.verify("Section 194C TDS for resident individual", "Section 194C TDS for resident company").accepted
    assert not ve.verify("Retention rules under Clause 4.3", "Retention rules under Clause 4.5").accepted
    assert not ve.verify("GST rules before 2026-04-01", "GST rules after 2026-04-01").accepted
    assert not ve.verify("India client contract residency", "EU client contract residency").accepted


def test_veto_accepts_true_semantic_paraphrase():
    ve = SemanticVetoEngine()
    d = ve.verify(
        "Under Clause 4.3, what is the retention period for internal AI tool transcripts?",
        "How long are transcripts from internal AI tools retained under Clause 4.3?",
    )
    assert d.accepted and d.veto_reasons == ()


def test_semantic_cache_enforces_hard_partition_isolation():
    reg = EpochRegistry()
    sc = VerifiedSemanticCache(reg, threshold=0.80, veto_engine=SemanticVetoEngine())
    ep_a = reg.current("tenant_a").token
    ep_b = reg.current("tenant_b").token
    ca = _sample_components(tenant="tenant_a", epoch=ep_a)
    cb = _sample_components(tenant="tenant_b", epoch=ep_b)
    q = "What is the retention rule under Clause 4.3?"
    assert sc.put(ca, q, "Tenant A answer", now_s=10.0)
    # Identical text on Tenant B MUST NOT hit Tenant A's vector bucket
    res_b = sc.get(cb, q, now_s=15.0)
    assert not res_b.hit and res_b.status == "miss_empty_partition"
    # Tenant A hits cleanly
    res_a = sc.get(ca, q, now_s=15.0)
    assert res_a.hit and res_a.response_text == "Tenant A answer"


def test_live_char_ngram_embedder_reproduces_high_cosine_trap_and_veto_blocks():
    reg = EpochRegistry()
    emb = CharNgramEmbedder(dim=384)
    q1 = "Does Section 44AB tax audit apply to turnover exceeding INR 50 lakh for professionals?"
    q2 = "Does Section 44AB tax audit apply to turnover exceeding INR 75 lakh for professionals?"
    sim = cosine_similarity(emb.embed(q1), emb.embed(q2))
    assert sim > 0.92  # Single-digit threshold flip still scores > 0.92 cosine!

    ep = reg.current("saffron_in").token
    comp = _sample_components(tenant="saffron_in", epoch=ep)
    unv = VerifiedSemanticCache(reg, threshold=0.90, veto_engine=None, embedder=emb)
    ver = VerifiedSemanticCache(reg, threshold=0.90, veto_engine=SemanticVetoEngine(), embedder=emb)
    unv.put(comp, q1, "50 lakh answer", now_s=0.0)
    ver.put(comp, q1, "50 lakh answer", now_s=0.0)
    assert unv.get(comp, q2, now_s=5.0).hit is True
    v_res = ver.get(comp, q2, now_s=5.0)
    assert v_res.hit is False and v_res.status == "vetoed"


def test_breakeven_false_hit_rate_exact_algebra():
    # Pure f* = c_saved / (c_saved + C_err)
    c_saved = 0.137675
    c_err = 45.0
    f_star = breakeven_false_hit_rate(c_saved, c_err)
    assert math.isclose(f_star, c_saved / (c_saved + c_err), rel_tol=1e-12)
    # Verify S_net == 0 at f = f* (when c_lookup = 0)
    params = CacheEconomicParams("test", 100_000, c_saved, c_err, c_lookup_usd=0.0, fixed_monthly_infra_usd=0.0)
    out = evaluate_cache_economics(params, hit_rate=0.25, false_hit_rate=f_star)
    assert abs(out.net_savings_per_req_usd) < 1e-12

    # Aldermoor clinical: 0.0085 / 2500.0085 ~ 3.4 ppm
    f_ald = breakeven_false_hit_rate(0.0085, 2500.0)
    assert 3.39e-6 < f_ald < 3.41e-6


def test_saffron_knowledge_assistant_call_cost_matches_case_ledger():
    cost = compute_saffron_knowledge_assistant_call_cost()
    # 3500*0.5 = 1750 cached @ $1/M = 0.00175; 7250 uncached @ $10/M = 0.0725 -> 0.07425
    # 1250 output @ $50/M = 0.0625; guardrail 9000*0.1/M + 50*0.5/M = 0.000925
    assert math.isclose(cost["primary_input_usd"], 0.07425, rel_tol=1e-12)
    assert math.isclose(cost["primary_output_usd"], 0.0625, rel_tol=1e-12)
    assert math.isclose(cost["guardrail_usd"], 0.000925, rel_tol=1e-12)
    assert math.isclose(cost["total_per_call_usd"], 0.137675, rel_tol=1e-12)


def test_net_economic_value_validation_errors():
    p = CacheEconomicParams("w", 1000, 0.1, 10.0)
    with pytest.raises(ValueError):
        evaluate_cache_economics(p, hit_rate=1.2, false_hit_rate=0.01)
    with pytest.raises(ValueError):
        evaluate_cache_economics(p, hit_rate=0.2, false_hit_rate=-0.01)
    with pytest.raises(ValueError):
        breakeven_false_hit_rate(-0.1, 10.0)


def test_adversarial_benchmark_veto_catches_all_20_traps():
    pairs = build_adversarial_benchmark()
    assert len(pairs) == 36
    sweep = sweep_adversarial_thresholds(pairs, [0.90, 0.95])
    by_key = {(r.mode, r.theta): r for r in sweep}
    # Cosine-only has severe false hits at both 0.90 and 0.95
    assert by_key[("cosine_only", 0.90)].false_hits == 20
    assert by_key[("cosine_only", 0.95)].false_hits == 19
    # Dual-stage verified has 0 false hits across all thresholds
    assert by_key[("verified_dual_stage", 0.90)].false_hits == 0
    assert by_key[("verified_dual_stage", 0.95)].false_hits == 0
    assert by_key[("verified_dual_stage", 0.90)].precision == 1.0


def test_analytical_theta_sweep_shows_unverified_always_negative_and_verified_positive():
    c_saved = compute_saffron_knowledge_assistant_call_cost()["total_per_call_usd"]
    params = CacheEconomicParams("saffron_ka", 154_800, c_saved, 45.0, 0.00035, 280.0)
    curves = solve_optimal_theta_analytical(params, [0.85, 0.89, 0.92, 0.95, 0.99])
    assert all(pt["monthly_net_usd"] < 0 for pt in curves["cosine_only"])
    best_v = max(curves["verified_dual_stage"], key=lambda x: x["monthly_net_usd"])
    assert best_v["monthly_net_usd"] > 1500.0


# ---- Layer 3: Commercial Prompt Caching & Extractive Compression ----

def test_poisson_prefix_warmth_and_write_surcharge_breakeven():
    assert poisson_prefix_warmth(0.0, 300.0) == 0.0
    assert math.isclose(poisson_prefix_warmth(1.0 / 300.0, 300.0), 1.0 - math.exp(-1.0), rel_tol=1e-12)
    p_star = breakeven_warmth_for_write_surcharge(FRONTIER_EXPLICIT_WRITE_125X)
    assert math.isclose(p_star, 2.5 / 11.5, rel_tol=1e-12)
    assert breakeven_warmth_for_write_surcharge(FRONTIER_ZERO_WRITE_SURCHARGE) == 0.0


def test_prefix_busting_anti_pattern_on_prefix_heavy_prompt():
    res = evaluate_prefix_vs_compression(
        stable_prefix_tokens=6000,
        dynamic_suffix_tokens=1000,
        output_tokens=400,
        arrival_rate_rps=0.05,
        pricing=FRONTIER_ZERO_WRITE_SURCHARGE,
        compression_ratio=0.50,
        compressor_cost_per_call_usd=0.0005,
        compression_preserves_prefix=False,
    )
    # Lossless prefix ($0.036) strictly beats naive 50% compression ($0.0555) because naive busts the 10x prefix discount!
    assert res["lossless_prefix_total_usd"] < res["naive_compression_total_usd"]
    # Hybrid ($0.0315) beats lossless prefix alone ($0.036)
    assert res["hybrid_total_usd"] < res["lossless_prefix_total_usd"]


def test_explicit_write_surcharge_hurts_sparse_traffic():
    res = evaluate_prefix_vs_compression(
        stable_prefix_tokens=3500,
        dynamic_suffix_tokens=5500,
        output_tokens=1250,
        arrival_rate_rps=0.0005,  # p_warm = 0.139 < 0.2174 break-even!
        pricing=FRONTIER_EXPLICIT_WRITE_125X,
    )
    assert res["lossless_prefix_input_usd"] > res["baseline_input_usd"]
    assert res["prefix_savings_pct_of_input"] < 0.0


def test_extractive_compression_citation_guard_vs_naive():
    passage = (
        "[DOC-POLICY-3.2] Under Clause 3.2 Restricted files must not be stored externally. "
        "[DOC-TAX-44AB] Under Section 44AB for FY2026 turnover exceeding INR 50 lakh requires audit."
    )
    comp = ExtractivePromptCompressor()
    naive = comp.compress(passage, keep_ratio=0.45, protect_citations=False)
    guarded = comp.compress(passage, keep_ratio=0.45, protect_citations=True)
    assert guarded.citation_integrity_rate == 1.0
    assert naive.citation_integrity_rate < guarded.citation_integrity_rate
    assert naive.compressed_token_count == guarded.compressed_token_count


def test_invariance_slots_extract_normalised_currencies_and_clauses():
    slots = extract_invariance_slots("Under Sec. 194C in FY 2026, Rs. 30,000 is not exempt.")
    assert "section 194c" in slots.sections_and_clauses
    assert "fy2026" in slots.numbers_and_dates
    assert "inr 30000" in slots.numbers_and_dates
    assert "not" in slots.negations
    assert "exempt" in slots.negations


# ---- End-to-End Lab M Runner & Schema Verification ----

def test_lab_runner_executes_cleanly_and_produces_valid_summary_json():
    code_root = Path(__file__).resolve().parents[1]
    runner = code_root / "labs" / "ch70" / "run_ch70.py"
    summary_path = code_root / "runs" / "ch70" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 70
    assert data["consolidated_section"] == "9.9"
    assert data["lab_id"] == "Lab M"
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_a_exact_cache"]["cross_tenant_leak"] is False
    assert data["section_a_exact_cache"]["cross_role_leak"] is False
    assert data["section_a_exact_cache"]["stale_inflight_write_accepted"] is False
    assert data["section_b_adversarial_harness"]["adversarial_traps_caught_by_veto"] == 20
    assert data["section_c_economics"]["saffron_combined_exact_plus_verified_monthly_net_usd"] > 5000.0
    aldermoor = next(
        w for w in data["section_c_economics"]["workload_verdicts"] if "Aldermoor" in w["workload"]
    )
    assert aldermoor["semantic_viable"] is False
    assert aldermoor["breakeven_f_star_ppm"] < 4.0


def test_boundary_invalid_inputs_raise_cleanly():
    reg = EpochRegistry()
    with pytest.raises(ValueError):
        ExactResponseCache(reg, max_bytes=0)
    with pytest.raises(ValueError):
        ExactResponseCache(reg, default_ttl_s=-1.0)
    with pytest.raises(ValueError):
        VerifiedSemanticCache(reg, threshold=1.5)
    with pytest.raises(ValueError):
        poisson_prefix_warmth(-0.1, 300.0)
    with pytest.raises(ValueError):
        ExtractivePromptCompressor().compress("hello world", keep_ratio=0.01)
