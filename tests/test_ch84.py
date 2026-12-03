"""Rigorous unit and integration tests for Unit 84 (shlh.metering & Lab Q)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.metering import (
    BudgetPolicy,
    ClusterSpec,
    EngineAccountingEvent,
    GatewayObservation,
    INR_PER_USD,
    TenantProfile,
    UsageRecord,
    allocate_cluster_costs,
    build_calendar_hourly_weights,
    build_cfo_chargeback_report,
    compute_audio_tokens,
    compute_vision_tokens,
    default_saffron_cluster,
    default_saffron_tenants,
    derive_tenant_physics,
    evaluate_hourly_burn,
    reconcile_batch,
    reconcile_request,
    verify_hash_chain,
)


def _sample_record(**overrides) -> UsageRecord:
    base = dict(
        record_id="ur-001",
        request_id="req-001",
        idempotency_key="idem-001",
        timestamp_utc="2026-10-15T10:00:00Z",
        tenant_id="ap_invoice_ops",
        cost_centre="CC-2100",
        business_unit="Accounts Payable Operations",
        workload="invoice_extraction",
        environment="prod",
        model_id="saffron-70b-fp8-v1",
        deployment_mode="self_hosted_gpu",
        generation_profile_fp="efd01329ce67d24d",
        tokenizer_fp="sha256:9c4a12e8b07f",
        status="completed",
        prompt_tokens_total=1800,
        cached_prefix_tokens=600,
        vision_tile_tokens=1024,
        audio_equivalent_tokens=0,
        output_tokens_visible=220,
        reasoning_tokens=0,
        speculative_draft_tokens=300,
        speculative_accepted_tokens=220,
        prefill_ms=100.0,
        decode_ms=3000.0,
        queue_wait_ms=10.0,
        gpu_count=4,
        kv_cache_gib_avg=0.58,
        replica_kv_pool_gib=220.0,
        effective_batch_concurrency=64.0,
        prev_hash="",
    )
    base.update(overrides)
    return UsageRecord(**base)


def test_usage_record_derived_metrics_and_canonical_hash() -> None:
    rec = _sample_record()
    assert rec.uncached_prompt_tokens == 1200
    assert rec.total_output_tokens == 220
    assert rec.total_billable_tokens == 2020
    assert rec.speculative_rejected_tokens == 80
    assert pytest.approx(rec.speculative_acceptance_rate, rel=1e-6) == 220 / 300
    assert pytest.approx(rec.prefix_cache_hit_ratio, rel=1e-6) == 600 / 1800
    assert pytest.approx(rec.gpu_seconds_raw, rel=1e-6) == 4 * 3.1
    # Dominant decode share is max(0.58/220, 1/64) = 1/64
    expected_kv_gpu_s = 4 * 0.1 + 4 * 3.0 * (1.0 / 64.0)
    assert pytest.approx(rec.kv_weighted_gpu_seconds, rel=1e-6) == expected_kv_gpu_s
    assert len(rec.record_hash) == 64
    assert rec.record_hash == _sample_record().record_hash


def test_usage_record_validation_rejects_inconsistent_invariants() -> None:
    with pytest.raises(ValueError, match="cached_prefix_tokens"):
        _sample_record(prompt_tokens_total=500, cached_prefix_tokens=600)
    with pytest.raises(ValueError, match="vision_tile_tokens"):
        _sample_record(prompt_tokens_total=500, cached_prefix_tokens=0, vision_tile_tokens=600)
    with pytest.raises(ValueError, match="speculative_accepted_tokens"):
        _sample_record(speculative_draft_tokens=100, speculative_accepted_tokens=120)
    with pytest.raises(ValueError, match="Invalid status"):
        _sample_record(status="unknown_state")
    with pytest.raises(ValueError, match="non-negative"):
        _sample_record(reasoning_tokens=-5)


def test_hash_chain_verification_detects_tampering_and_duplicates() -> None:
    r1 = _sample_record(record_id="ur-1", request_id="rq-1", idempotency_key="ik-1", prev_hash="")
    r2 = _sample_record(record_id="ur-2", request_id="rq-2", idempotency_key="ik-2", prev_hash=r1.record_hash)
    r3 = _sample_record(record_id="ur-3", request_id="rq-3", idempotency_key="ik-3", prev_hash=r2.record_hash)

    ok, errs = verify_hash_chain([r1, r2, r3])
    assert ok and errs == []

    # Mutate middle record without updating r3.prev_hash
    r2_tampered = _sample_record(
        record_id="ur-2", request_id="rq-2", idempotency_key="ik-2",
        output_tokens_visible=999, prev_hash=r1.record_hash,
    )
    ok_t, errs_t = verify_hash_chain([r1, r2_tampered, r3])
    assert not ok_t
    assert any("prev_hash mismatch" in e for e in errs_t)

    # Duplicate idempotency key rejected
    r3_dup = _sample_record(record_id="ur-3", request_id="rq-3", idempotency_key="ik-1", prev_hash=r2.record_hash)
    ok_d, errs_d = verify_hash_chain([r1, r2, r3_dup])
    assert not ok_d
    assert any("duplicate idempotency_key" in e for e in errs_d)


def test_multimodal_vision_and_audio_token_calculators() -> None:
    # A4 150 DPI scan: 1240x1754 -> ceil(1240/448)=3 cols, ceil(1754/448)=4 rows -> 12 tiles
    # 256 base + 12 * 256 = 3328 tokens
    assert compute_vision_tokens(1240, 1754) == 3328
    # Huge 8K image capped at max_tiles=12 -> still 3328
    assert compute_vision_tokens(7680, 4320, max_tiles=12) == 3328
    # 45 min meeting at 25 tokens/s = 67,500 tokens
    assert compute_audio_tokens(45 * 60, tokens_per_second=25.0) == 67500
    assert compute_audio_tokens(0.0) == 0
    with pytest.raises(ValueError):
        compute_vision_tokens(0, 100)
    with pytest.raises(ValueError):
        compute_audio_tokens(-1.0)


def test_reconciler_client_aborted_sse_captures_unbilled_leakage() -> None:
    gw = GatewayObservation(
        request_id="req-abort",
        tenant_id="client_advisory",
        workload="knowledge_assistant",
        status="client_aborted",
        prompt_tokens_reported=0,
        cached_tokens_reported=0,
        visible_output_tokens_reported=40,
        reasoning_tokens_reported=0,
        streamed=True,
        reported_usage_chunk_received=False,
    )
    eng = EngineAccountingEvent(
        request_id="req-abort",
        status="client_aborted",
        prompt_tokens_actual=9000,
        cached_prefix_tokens_actual=3500,
        vision_tile_tokens_actual=0,
        audio_equivalent_tokens_actual=0,
        visible_output_tokens_actual=180,
        reasoning_tokens_actual=620,
        speculative_draft_tokens=0,
        speculative_accepted_tokens=0,
        prefill_ms=420.0,
        decode_ms=13500.0,
        gpu_count=4,
        kv_cache_gib_avg=2.9,
    )
    item = reconcile_request(gw, eng)
    assert "client_aborted_missing_usage" in item.discrepancy_codes
    assert "hidden_reasoning_omitted" in item.discrepancy_codes
    assert item.aborted_unbilled_output_tokens == (180 + 620) - 40
    assert item.authoritative_prompt_tokens == 9000
    assert item.authoritative_output_tokens == 800


def test_reconciler_speculative_draft_tokens_excluded_vs_overbilled() -> None:
    eng = EngineAccountingEvent(
        request_id="req-spec",
        status="completed",
        prompt_tokens_actual=1800,
        cached_prefix_tokens_actual=600,
        vision_tile_tokens_actual=0,
        audio_equivalent_tokens_actual=0,
        visible_output_tokens_actual=220,
        reasoning_tokens_actual=0,
        speculative_draft_tokens=320,
        speculative_accepted_tokens=220,
        prefill_ms=95.0,
        decode_ms=1800.0,
        gpu_count=4,
        kv_cache_gib_avg=0.58,
    )
    gw_ok = GatewayObservation(
        request_id="req-spec", tenant_id="ap_invoice_ops", workload="invoice_extraction",
        status="completed", prompt_tokens_reported=1800, cached_tokens_reported=600,
        visible_output_tokens_reported=220, reasoning_tokens_reported=0, streamed=False,
    )
    res_ok = reconcile_request(gw_ok, eng)
    assert "speculative_draft_excluded_ok" in res_ok.discrepancy_codes
    assert res_ok.speculative_rejected_tokens == 100
    assert res_ok.token_delta == 0

    gw_over = GatewayObservation(
        request_id="req-spec", tenant_id="ap_invoice_ops", workload="invoice_extraction",
        status="completed", prompt_tokens_reported=1800, cached_tokens_reported=600,
        visible_output_tokens_reported=320, reasoning_tokens_reported=0, streamed=False,
    )
    res_over = reconcile_request(gw_over, eng)
    assert "speculative_draft_overbilled" in res_over.discrepancy_codes


def test_reconciler_multimodal_drift_and_batch_orphans() -> None:
    gw = GatewayObservation(
        request_id="req-mm", tenant_id="ap_invoice_ops", workload="invoice_extraction",
        status="completed", prompt_tokens_reported=706, cached_tokens_reported=0,
        visible_output_tokens_reported=200, reasoning_tokens_reported=0, streamed=False,
        image_dimensions=((1240, 1754),),
    )
    eng = EngineAccountingEvent(
        request_id="req-mm", status="completed",
        prompt_tokens_actual=3778, cached_prefix_tokens_actual=0,
        vision_tile_tokens_actual=3328, audio_equivalent_tokens_actual=0,
        visible_output_tokens_actual=200, reasoning_tokens_actual=0,
        speculative_draft_tokens=0, speculative_accepted_tokens=0,
        prefill_ms=270.0, decode_ms=2800.0, gpu_count=4, kv_cache_gib_avg=1.15,
    )
    gw_orphan = GatewayObservation(
        request_id="gw-only", tenant_id="ap_invoice_ops", workload="invoice_extraction",
        status="timeout", prompt_tokens_reported=0, cached_tokens_reported=0,
        visible_output_tokens_reported=0, reasoning_tokens_reported=0, streamed=False,
    )
    eng_orphan = EngineAccountingEvent(
        request_id="eng-only", status="completed",
        prompt_tokens_actual=1000, cached_prefix_tokens_actual=0,
        vision_tile_tokens_actual=0, audio_equivalent_tokens_actual=0,
        visible_output_tokens_actual=100, reasoning_tokens_actual=0,
        speculative_draft_tokens=0, speculative_accepted_tokens=0,
        prefill_ms=80.0, decode_ms=1500.0, gpu_count=4, kv_cache_gib_avg=0.35,
    )
    summary = reconcile_batch([gw, gw_orphan], [eng, eng_orphan])
    assert summary.total_requests == 1
    assert summary.orphan_gateway_count == 1
    assert summary.orphan_engine_count == 1
    assert summary.discrepancy_breakdown["multimodal_token_expansion_drift"] == 1
    assert summary.net_token_delta == 3778 - 706


def test_cluster_spec_kv_pool_and_cost_invariants() -> None:
    cluster = default_saffron_cluster()
    assert cluster.replica_count == 2
    # 4 * 79.1 - 72.0 - 24.4 = 220.0 GiB per TP4 replica
    assert pytest.approx(cluster.replica_kv_pool_gib, rel=1e-6) == 220.0
    assert pytest.approx(cluster.cluster_kv_pool_gib, rel=1e-6) == 440.0
    assert pytest.approx(cluster.monthly_total_cost_usd, rel=1e-6) == 32000.0
    assert pytest.approx(cluster.reserved_pool_cost_usd, rel=1e-6) == 24000.0
    assert pytest.approx(cluster.burst_pool_cost_usd, rel=1e-6) == 8000.0


def test_cluster_spec_invalid_parameters_raise() -> None:
    base = asdict(default_saffron_cluster())
    with pytest.raises(ValueError, match="divisible"):
        ClusterSpec(**{**base, "gpus_per_replica": 3})
    with pytest.raises(ValueError, match="kv_weight_alpha"):
        ClusterSpec(**{**base, "kv_weight_alpha": 1.5})
    with pytest.raises(ValueError, match="reserved_pool_gpus"):
        ClusterSpec(**{**base, "reserved_pool_gpus": 9.0})


def test_tenant_physics_first_principles_kv_and_roofline() -> None:
    cluster = default_saffron_cluster()
    tenants = {t.tenant_id: t for t in default_saffron_tenants()}
    p_ap = derive_tenant_physics(cluster, tenants["ap_invoice_ops"])
    p_legal = derive_tenant_physics(cluster, tenants["legal_contracts"])

    # Legal mean active tokens = 38000 + 6500/2 = 41250 -> 41250 * 320 KiB = 12.5885 GiB
    assert pytest.approx(p_legal.mean_kv_gib_per_request, rel=1e-4) == (41250 * 327680) / (1024 ** 3)
    # Long-context decode must be substantially slower than short-prompt decode
    assert p_legal.decode_rate_tok_s_per_seq < p_ap.decode_rate_tok_s_per_seq
    # KV-GiB-seconds per million tokens is >50x higher for legal contracts than AP invoices
    assert (p_legal.kv_gib_seconds_per_million_tokens / p_ap.kv_gib_seconds_per_million_tokens) > 50.0
    # GPU-seconds per million tokens is >6x higher for legal contracts than AP invoices
    assert (p_legal.gpu_seconds_per_million_tokens / p_ap.gpu_seconds_per_million_tokens) > 6.0


def test_blueprint_14_11_conservation_of_cost_all_three_methods() -> None:
    cluster = default_saffron_cluster()
    tenants = default_saffron_tenants()
    analysis = allocate_cluster_costs(cluster, tenants)
    total = cluster.monthly_total_cost_usd

    assert pytest.approx(sum(c.token_method_usd for c in analysis.comparisons), abs=1e-6) == total
    assert pytest.approx(sum(c.kv_weighted_method_usd for c in analysis.comparisons), abs=1e-6) == total
    assert pytest.approx(sum(c.reserved_burst_method_usd for c in analysis.comparisons), abs=1e-6) == total
    assert pytest.approx(sum(c.token_share_pct for c in analysis.comparisons), abs=1e-6) == 100.0
    assert pytest.approx(sum(c.kv_weighted_share_pct for c in analysis.comparisons), abs=1e-6) == 100.0
    assert pytest.approx(sum(c.reserved_burst_share_pct for c in analysis.comparisons), abs=1e-6) == 100.0


def test_blueprint_14_11_proves_naive_token_cross_subsidy_and_standalone_failure() -> None:
    analysis = allocate_cluster_costs(default_saffron_cluster(), default_saffron_tenants())
    by_id = {c.tenant_id: c for c in analysis.comparisons}

    ap = by_id["ap_invoice_ops"]
    legal = by_id["legal_contracts"]

    # AP Ops (short-prompt high-throughput) is overcharged >$8,000/mo under pure token share
    assert ap.token_vs_kv_delta_usd > 8000.0
    assert ap.token_vs_kv_distortion_pct > 150.0
    # AP Ops FAILS stand-alone cost test under M1 ($14.18k > $8k) but PASSES under M2 and M3
    assert ap.passes_standalone_test_m1 is False
    assert ap.passes_standalone_test_m2 is True
    assert ap.passes_standalone_test_m3 is True

    # Legal Contracts (38k prompt, 6.5k decode) is subsidised by >$7,500/mo under pure token share
    assert legal.token_vs_kv_delta_usd < -7500.0
    assert legal.token_vs_kv_distortion_pct < -80.0

    # Zero-sum cross-subsidy invariant: sum of all deltas equals zero
    assert pytest.approx(sum(c.token_vs_kv_delta_usd for c in analysis.comparisons), abs=1e-6) == 0.0
    assert analysis.max_distortion_ratio_m1_vs_m2 > 15.0


def test_method3_captures_tax_advisory_month_end_burst_share() -> None:
    analysis = allocate_cluster_costs(default_saffron_cluster(), default_saffron_tenants())
    by_id = {c.tenant_id: c for c in analysis.comparisons}
    tax = by_id["tax_triage"]
    ap = by_id["ap_invoice_ops"]

    # Tax Advisory's 2.2x month-end surge gives it the largest burst pool charge
    assert tax.burst_component_usd > ap.burst_component_usd
    assert tax.burst_component_usd == max(c.burst_component_usd for c in analysis.comparisons)
    # Every tenant passes the cooperative game-theory stand-alone cost test under M3
    assert all(c.passes_standalone_test_m3 for c in analysis.comparisons)


def test_alpha_sweep_monotonically_shifts_legal_and_ap_shares() -> None:
    base = default_saffron_cluster()
    tenants = default_saffron_tenants()
    ap_charges = []
    legal_charges = []
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
        c_mod = ClusterSpec(**{**asdict(base), "kv_weight_alpha": alpha})
        res = allocate_cluster_costs(c_mod, tenants)
        m = {c.tenant_id: c.kv_weighted_method_usd for c in res.comparisons}
        ap_charges.append(m["ap_invoice_ops"])
        legal_charges.append(m["legal_contracts"])

    # Higher alpha puts more weight on compute GPU-s and less on KV-GiB-s
    assert ap_charges == sorted(ap_charges)
    assert legal_charges == sorted(legal_charges, reverse=True)


def test_allocation_rejects_overcommitted_reserved_gpus() -> None:
    cluster = default_saffron_cluster()
    tenants = list(default_saffron_tenants())
    tenants[0] = TenantProfile(**{**asdict(tenants[0]), "reserved_gpus": 5.0})
    with pytest.raises(ValueError, match="exceeds"):
        allocate_cluster_costs(cluster, tenants)


def test_calendar_hourly_weights_normalisation_and_month_end_ratio() -> None:
    weights = build_calendar_hourly_weights(
        days=31, month_end_start_day=25, month_end_multiplier=2.2,
    )
    assert len(weights) == 31 * 24
    assert pytest.approx(sum(weights), abs=1e-9) == 1.0
    # Compare weekday Day 15 (Thu) vs weekday Day 29 (Thu, inside month-end spike)
    day15 = sum(weights[14 * 24 : 15 * 24])
    day29 = sum(weights[28 * 24 : 29 * 24])
    assert pytest.approx(day29 / day15, rel=1e-6) == 2.2


def test_calendar_aware_burn_eliminates_false_positives_on_tax_surge() -> None:
    policy = BudgetPolicy(
        tenant_id="tax_triage", business_unit="Tax", cost_centre="CC-2200",
        mode="chargeback", monthly_budget_usd=6200.0,
    )
    cal_weights = build_calendar_hourly_weights(days=31, month_end_start_day=25, month_end_multiplier=2.2)
    flat_weights = [1.0 / (31 * 24)] * (31 * 24)
    clean_actual = [6200.0 * w * 0.98 for w in cal_weights]

    cal_eval = evaluate_hourly_burn(policy, clean_actual, cal_weights)
    flat_eval = evaluate_hourly_burn(policy, clean_actual, flat_weights)

    cal_anomalies = [a for a in cal_eval.alerts if a.severity in ("critical_fast_burn", "warning_slow_burn")]
    flat_anomalies = [a for a in flat_eval.alerts if a.severity in ("critical_fast_burn", "warning_slow_burn")]
    assert len(cal_anomalies) == 0
    assert len(flat_anomalies) >= 2


def test_fast_burn_and_slow_burn_detectors_catch_real_incidents() -> None:
    cal_weights = build_calendar_hourly_weights(days=31)
    policy = BudgetPolicy(
        tenant_id="client_advisory", business_unit="Advisory", cost_centre="CC-3200",
        mode="chargeback", monthly_budget_usd=10000.0,
    )
    # Inject 6-hour 7x retry storm on Day 10
    fast_series = [10000.0 * w for w in cal_weights]
    for h in range(9 * 24 + 10, 9 * 24 + 16):
        fast_series[h] *= 7.0
    res_fast = evaluate_hourly_burn(policy, fast_series, cal_weights)
    assert any(a.severity == "critical_fast_burn" for a in res_fast.alerts)

    # Inject 4-day 2.1x prefix-cache regression on Days 11-14
    slow_series = [10000.0 * w for w in cal_weights]
    for h in range(10 * 24, 14 * 24):
        slow_series[h] *= 2.1
    res_slow = evaluate_hourly_burn(policy, slow_series, cal_weights)
    assert any(a.severity == "warning_slow_burn" for a in res_slow.alerts)


def test_showback_vs_chargeback_enforcement_modes() -> None:
    weights = [1.0 / 240] * 240
    overspend = [1000.0 * w * 1.20 for w in weights]  # 120% of budget

    p_show = BudgetPolicy(
        tenant_id="t1", business_unit="BU", cost_centre="CC-1",
        mode="showback", monthly_budget_usd=1000.0,
    )
    p_charge = BudgetPolicy(
        tenant_id="t1", business_unit="BU", cost_centre="CC-1",
        mode="chargeback", monthly_budget_usd=1000.0, grace_burst_pct=10.0,
    )
    assert evaluate_hourly_burn(p_show, overspend, weights).final_enforcement_state == "showback_only"
    assert evaluate_hourly_burn(p_charge, overspend, weights).final_enforcement_state == "hard_rejected"


def test_cfo_chargeback_report_reconciles_to_cluster_pool() -> None:
    cluster = default_saffron_cluster()
    tenants = default_saffron_tenants()
    analysis = allocate_cluster_costs(cluster, tenants)
    recon = reconcile_batch([], [])
    report = build_cfo_chargeback_report(
        billing_month="2026-10",
        organisation="Saffron Ledger Services (Fictional)",
        allocation=analysis,
        reconciliation=recon,
        burn_results={},
        adopted_method="reserved_plus_burst",
        inr_per_usd=INR_PER_USD,
    )
    pool = report["cluster_cost_pool"]
    assert pool["total_cluster_cost_usd"] == 32000.0
    assert pool["total_cluster_cost_inr"] == 2880000.0
    assert abs(pool["unallocated_rounding_delta_usd"]) <= 0.02
    assert len(report["business_unit_ledger"]) == 4


def test_lab_q_runner_end_to_end_and_summary_json_schema() -> None:
    runner = CODE_ROOT / "labs" / "ch84" / "run_ch84.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Lab Q (Unit 84)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch84" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 84
    assert data["lab"] == "Lab Q"
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["part_a_immutable_ledger"]["hash_chain_valid"] is True
    assert data["part_a_immutable_ledger"]["tamper_detected"] is True
    assert data["part_b_reconciliation"]["total_requests"] == 2000
    assert data["part_c_shared_gpu_allocation"]["aggregate_metrics"]["total_cross_subsidy_m1_vs_m2_usd"] > 10000.0
    assert data["part_d_budgets_and_cfo_report"]["calendar_vs_flat_tax_surge_comparison"][
        "calendar_aware_false_anomaly_alerts_on_clean_month_end_surge"
    ] == 0
    assert data["part_d_budgets_and_cfo_report"]["cfo_chargeback_report"]["cluster_cost_pool"][
        "total_billed_reconciled_usd"
    ] == 32000.0
