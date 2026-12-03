"""Comprehensive 22-test pytest suite for Unit 105 (Capstone 2: Nilgiri Labs Team Box)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from shlh.cap2_teambox import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    NILGIRI_BASELINE_API_USD,
    NILGIRI_MAC_STUDIO_M5_MAX,
    AgentToolRequest,
    BackupArtifactSpec,
    GatewayConfig,
    GovernedAgentPolicy,
    TeamRagIndex,
    UsageLedger,
    analytical_mg1_wait_s,
    audit_gateway_config,
    build_nilgiri_corpus,
    build_residency_plans,
    compute_payback,
    gb_to_gib,
    gib_to_gb,
    kv_cache_bytes_per_token,
    moe_active_weight_fraction,
    nilgiri_turnkey_bom,
    nilgiri_workload_portfolio,
    run_live_sqlite_backup_drill,
    run_tco_sensitivity,
    simulate_dr_scenarios,
    simulate_six_user_concurrency,
    simulate_ups_holdup,
    verify_backup_manifest,
)
from shlh.cap2_teambox.residency import (
    CODER_32B_DENSE,
    QWEN36_35B_A3B,
    REASONER_70B_DENSE,
    decode_tokens_per_sec,
)

ROOT = Path(__file__).resolve().parents[1]


# --- 1. Memory Residency & Unit Conversions (Tests 1-5) ---

def test_gb_gib_conversion_exactness():
    assert math.isclose(gb_to_gib(128.0), 128.0 * BYTES_PER_GB / BYTES_PER_GIB, rel_tol=1e-9)
    assert math.isclose(gb_to_gib(128.0), 119.2093, abs_tol=1e-3)
    assert math.isclose(gib_to_gb(gb_to_gib(96.0)), 96.0, rel_tol=1e-9)


def test_kv_cache_bytes_per_token_formula():
    # Qwen3.6-35B-A3B: 2 * 40 layers * 4 kv_heads * 128 head_dim * 1 byte (Q8_0) = 40,960 B/tok
    assert kv_cache_bytes_per_token(QWEN36_35B_A3B) == 40_960.0
    # Llama-3.3-70B: 2 * 80 * 8 * 128 * 1 = 163,840 B/tok
    assert kv_cache_bytes_per_token(REASONER_70B_DENSE) == 163_840.0


def test_residency_plans_fit_and_oom_boundary():
    plans = build_residency_plans(NILGIRI_MAC_STUDIO_M5_MAX)
    assert plans["plan_a_moe_35b_recommended"].fits_gpu_budget is True
    assert plans["plan_a_moe_35b_recommended"].headroom_gb > 50.0
    assert plans["plan_b_dense_32b_balanced"].fits_gpu_budget is True
    assert plans["plan_c_dense_70b_q8kv_batch"].fits_gpu_budget is True
    # Plan D (70B FP16 KV at 4x32k) MUST fail the 96.0 GB Metal wired budget
    assert plans["plan_d_dense_70b_fp16_32k_fail"].fits_gpu_budget is False
    assert plans["plan_d_dense_70b_fp16_32k_fail"].headroom_gb < 0.0


def test_moe_coupon_collector_monotonic_dilution():
    f1 = moe_active_weight_fraction(QWEN36_35B_A3B, 1)
    f4 = moe_active_weight_fraction(QWEN36_35B_A3B, 4)
    f8 = moe_active_weight_fraction(QWEN36_35B_A3B, 8)
    assert 0.05 < f1 < f4 < f8 <= 1.0
    # Dense models always read 100% of weights regardless of batch
    assert moe_active_weight_fraction(CODER_32B_DENSE, 1) == 1.0
    assert moe_active_weight_fraction(CODER_32B_DENSE, 8) == 1.0


def test_decode_speed_hierarchy_and_70b_sla_breach():
    moe_1, _ = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, QWEN36_35B_A3B, 1, 8192)
    d32_1, _ = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, CODER_32B_DENSE, 1, 8192)
    d70_1, _ = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, REASONER_70B_DENSE, 1, 8192)
    assert moe_1 > d32_1 > d70_1
    assert moe_1 > 80.0
    assert d70_1 < 15.0  # 70B dense breaches interactive 15 tok/s SLA even at batch 1


# --- 2. 6-User Concurrency & Queueing Mechanics (Tests 6-9) ---

def test_six_user_moe_passes_all_slas():
    res = simulate_six_user_concurrency(
        "test_moe_pass", QWEN36_35B_A3B, slots=4, radix_prefix_cache=True, chunked_prefill_tokens=512
    )
    assert res.overall_sla_pass is True
    assert res.ttft_p95_s <= 3.0
    assert res.mean_decode_tok_s >= 15.0
    assert res.itl_max_freeze_ms <= 1000.0


def test_radix_prefix_cache_beats_naive_slot_lru():
    radix = simulate_six_user_concurrency("radix", QWEN36_35B_A3B, slots=4, radix_prefix_cache=True)
    naive = simulate_six_user_concurrency("naive", QWEN36_35B_A3B, slots=4, radix_prefix_cache=False)
    assert radix.effective_prefix_hit_pct > naive.effective_prefix_hit_pct
    assert radix.ttft_p95_s < naive.ttft_p95_s


def test_chunked_prefill_bounds_inter_token_freeze_on_dense32():
    chunked = simulate_six_user_concurrency(
        "d32_chunked", CODER_32B_DENSE, slots=4, radix_prefix_cache=True, chunked_prefill_tokens=512
    )
    mono = simulate_six_user_concurrency(
        "d32_mono", CODER_32B_DENSE, slots=4, radix_prefix_cache=True, chunked_prefill_tokens=0
    )
    assert chunked.itl_max_freeze_ms < mono.itl_max_freeze_ms
    assert mono.itl_max_freeze_ms > 2000.0  # Multi-second freeze without chunking


def test_dense_70b_fails_interactive_sla_and_mg1_boundary():
    d70 = simulate_six_user_concurrency("d70", REASONER_70B_DENSE, slots=2, radix_prefix_cache=True)
    assert d70.overall_sla_pass is False
    assert d70.sla_decode_pass is False
    # Analytical M/G/1 must return inf when rho >= 1.0
    assert math.isinf(analytical_mg1_wait_s(0.05, 22.0))
    assert analytical_mg1_wait_s(0.048, 3.2) > 0.0


# --- 3. Gateway, Project-ACL RAG, Governed Agent & Ledger (Tests 10-16) ---

def test_gateway_audit_hardened_vs_misconfigured():
    good = audit_gateway_config(GatewayConfig())
    assert good.passed is True
    assert good.checks_passed == good.checks_total == 10

    bad = audit_gateway_config(
        GatewayConfig(engine_bind_hosts=("0.0.0.0",), public_wan_exposed=True, sse_flush_interval_ms=250)
    )
    assert bad.passed is False
    assert bad.checks_passed < bad.checks_total


def test_rag_pre_filter_prevents_acl_leakage_and_starvation():
    rag = TeamRagIndex()
    rag.upsert(build_nilgiri_corpus())

    # Unauthorised user querying terms heavily present in Client-A FinOps docs
    safe = rag.query("billing wireguard schema", "priya", ("eng-all",), top_k=3, filter_mode="pre_filter")
    assert safe.acl_violations == 0
    assert safe.starved is False
    assert len(safe.returned_docs) == 3
    assert all("eng-all" in d["acl_groups"] for d in safe.returned_docs)

    # Post-filter anti-pattern starves results when top-k slots are consumed by restricted docs
    buggy = rag.query("billing wireguard schema", "priya", ("eng-all",), top_k=3, filter_mode="post_filter")
    assert buggy.starved is True
    assert len(buggy.returned_docs) < 3


def test_rag_incremental_upsert_is_idempotent_and_tracks_updates():
    rag = TeamRagIndex()
    docs = build_nilgiri_corpus()
    r1 = rag.upsert(docs)
    assert r1["added"] == len(docs) and r1["unchanged"] == 0
    r2 = rag.upsert(docs)
    assert r2["added"] == 0 and r2["updated"] == 0 and r2["unchanged"] == len(docs)
    assert rag.delete("hr-01") is True
    assert rag.delete("nonexistent") is False


def test_governed_agent_four_tier_policy_and_breakers():
    pol = GovernedAgentPolicy()
    assert pol.evaluate(AgentToolRequest("git_diff")).action == "ALLOW"
    assert pol.evaluate(AgentToolRequest("edit_file", target_path="src/app.py", lines_changed=50)).action == "ALLOW"
    assert pol.evaluate(AgentToolRequest("edit_file", target_path="src/app.py", lines_changed=500)).action == "REQUIRE_APPROVAL"
    assert pol.evaluate(AgentToolRequest("git_push")).action == "REQUIRE_APPROVAL"
    assert pol.evaluate(AgentToolRequest("read_file", target_path=".env")).action == "DENY"
    assert pol.evaluate(AgentToolRequest("run_shell", command="rm -rf /")).action == "DENY"
    assert pol.evaluate(AgentToolRequest("escalate_frontier_api", project_id="client-finops")).action == "DENY"
    assert pol.evaluate(AgentToolRequest("escalate_frontier_api", project_id="core-cli")).action == "REQUIRE_APPROVAL"
    assert pol.evaluate(AgentToolRequest("read_file", step_index=16)).action == "ABORT_BUDGET"
    assert pol.evaluate(AgentToolRequest("run_pytest_sandbox", consecutive_same_errors=3)).action == "ABORT_BUDGET"


def test_usage_ledger_accounting_and_validation():
    ledger = UsageLedger(db_path=":memory:", frontier_budget_usd=10.0)
    ledger.record(
        user_id="ananya",
        route="local_primary",
        model_id="Qwen3.6-35B-A3B",
        project_id="core-cli",
        prompt_tokens=5000,
        cached_tokens=3000,
        completion_tokens=400,
        ttft_ms=500.0,
        total_ms=3000.0,
        actual_cost_usd=0.0,
    )
    ledger.record(
        user_id="karthik",
        route="frontier_api",
        model_id="frontier-v2",
        project_id="core-cli",
        prompt_tokens=10000,
        cached_tokens=2000,
        completion_tokens=1000,
        ttft_ms=1500.0,
        total_ms=12000.0,
        actual_cost_usd=8.5,
    )
    s = ledger.summarize()
    assert s["total_requests"] == 2
    assert s["local_request_share_pct"] == 50.0
    assert s["frontier_budget_alert"] is True  # 8.5 / 10.0 = 85% >= 80%
    with pytest.raises(ValueError):
        ledger.record(
            user_id="bad",
            route="local_primary",
            model_id="m",
            project_id="p",
            prompt_tokens=100,
            cached_tokens=200,  # invalid > prompt_tokens
            completion_tokens=10,
            ttft_ms=10.0,
            total_ms=20.0,
        )
    ledger.close()


# --- 4. Economics, BOM & Sensitivity (Tests 17-19) ---

def test_bom_reconciliation_and_workload_baseline_sum():
    bom = nilgiri_turnkey_bom()
    core = sum(i.subtotal_usd for i in bom if i.category == "core_ch20")
    total = sum(i.subtotal_usd for i in bom)
    assert core == 4900.0   # Exact Ch 20 core subtotal
    assert total == 5300.0  # Full Capstone 2 turnkey BOM
    wls = nilgiri_workload_portfolio()
    assert math.isclose(sum(w.baseline_api_usd_month for w in wls), NILGIRI_BASELINE_API_USD, abs_tol=1e-6)
    # Honest retention: hard workloads MUST stay largely/fully on frontier API
    sec = next(w for w in wls if w.workload_id == "security_novel_review")
    assert sec.local_offload_fraction == 0.0


def test_payback_dual_metrics_and_sensitivity():
    pay = compute_payback()
    assert pay.payback_months_cash_only < pay.payback_months_loaded < 6.0
    assert pay.retained_frontier_usd_month > 550.0
    assert pay.three_year_net_saving_loaded_usd > 30_000.0

    sens = run_tco_sensitivity()
    assert len(sens) == 7
    assert sens[0].economically_viable is True
    # Higher ops FTE must strictly lengthen loaded payback
    assert sens[2].payback_months_loaded > sens[0].payback_months_loaded


# --- 5. Zero-SRE Runbook, UPS, Backup & Lab R End-to-End (Tests 20-22) ---

def test_backup_manifest_policy_and_unsafe_cp_rejection():
    ok_res = verify_backup_manifest()
    assert ok_res.policy_checks_passed is True
    assert ok_res.total_backed_up_mb < 2000.0
    assert ok_res.excluded_weights_gb > 25.0

    bad_res = verify_backup_manifest(
        [
            BackupArtifactSpec("sqlite_ledger", 50.0, True, False, "raw_file_cp", "bad"),
        ]
    )
    assert bad_res.policy_checks_passed is False


def test_ups_holdup_dr_matrix_and_live_sqlite_drill():
    ups = simulate_ups_holdup()
    assert ups["passes_coimbatore_brownout_gate"] is True
    assert ups["runtime_to_drain_min"] > 45.0

    drs = simulate_dr_scenarios()
    assert len(drs) == 6
    assert all(d.operable_without_sre for d in drs)

    drill = run_live_sqlite_backup_drill()
    assert drill["integrity_check"] == "ok"
    assert drill["sha256_match"] is True
    assert drill["restored_rows"] == 2


def test_whisper_gpu_contention_degrades_ttft_and_decode():
    clean = simulate_six_user_concurrency("clean", QWEN36_35B_A3B, whisper_contention=False)
    contended = simulate_six_user_concurrency("contended", QWEN36_35B_A3B, whisper_contention=True)
    assert contended.ttft_p95_s > clean.ttft_p95_s
    assert contended.mean_decode_tok_s < clean.mean_decode_tok_s
    assert contended.overall_sla_pass is True


def test_rag_rejects_invalid_filter_mode_and_authorises_finops_lead():
    rag = TeamRagIndex()
    rag.upsert(build_nilgiri_corpus())
    with pytest.raises(ValueError):
        rag.query("billing", "priya", ("eng-all",), filter_mode="invalid_mode")
    auth = rag.query("billing wireguard schema", "arvind", ("eng-all", "proj-finops"), top_k=3, filter_mode="pre_filter")
    assert auth.acl_violations == 0
    assert any(d["project_id"] == "client-finops" for d in auth.returned_docs)


def test_stretched_sysctl_fits_plan_d_with_slim_margin():
    from shlh.cap2_teambox import NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL

    stretched = build_residency_plans(NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL)
    plan_d = stretched["plan_d_dense_70b_fp16_32k_fail"]
    assert plan_d.fits_gpu_budget is True
    assert 0.0 < plan_d.headroom_gb < 5.0


def test_lab_r_runner_writes_valid_summary_json():
    from labs.ch105.run_ch105 import run_lab_r

    out_file = ROOT / "runs" / "ch105" / "summary.json"
    summary = run_lab_r(out_file)
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["unit"] == 105
    assert loaded["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["section_c_gateway_rag_agent_ledger"]["gateway_audit_hardened"]["passed"] is True
    assert loaded["section_e_runbook_dr"]["live_sqlite_backup_drill"]["integrity_check"] == "ok"
    assert len(summary["section_b_concurrency"]["scenarios"]) == 7
