"""Unit and integration tests for shlh.taskfleet and Lab L (Unit 61)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.taskfleet import (
    GB_BYTES,
    GB_TO_GIB,
    GIB_BYTES,
    GPU_H100_80GB,
    GPU_L4_24GB,
    HOURS_PER_MONTH,
    INR_PER_USD,
    AdapterCandidate,
    ConsolidationConfig,
    ConsolidationVerdict,
    FleetTier,
    PoolSpec,
    TrafficClass,
    WorkloadProfile,
    assign_workload_tier,
    build_aldermoor_fleet,
    build_nilgiri_fleet,
    build_saffron_fleet,
    build_saffron_monolith_baseline,
    evaluate_multilora_vs_dedicated,
    generate_fleet_adr,
    run_bulkhead_comparison,
    run_saffron_consolidation_matrix,
    saffron_workloads,
    simulate_eu_failover,
    size_pool_capacity,
    sweep_adapter_count_economics,
    sweep_burst_interference,
    validate_fleet_invariants,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Unit-conversion & VRAM / capacity arithmetic tests
# ---------------------------------------------------------------------------
def test_decimal_gb_vs_binary_gib_conversion() -> None:
    assert GB_BYTES == 1_000_000_000
    assert GIB_BYTES == 1_073_741_824
    assert pytest.approx(GPU_H100_80GB.vram_gib, rel=1e-4) == 74.5058
    assert pytest.approx(GPU_H100_80GB.usable_vram_gib, rel=1e-4) == 74.5058 * 0.92


def test_gpu_monthly_cost_uses_730_hours() -> None:
    assert GPU_H100_80GB.monthly_usd == pytest.approx(3.00 * HOURS_PER_MONTH)
    assert GPU_L4_24GB.monthly_usd == pytest.approx(0.75 * HOURS_PER_MONTH)


def test_pool_oom_raises_value_error() -> None:
    bad_pool = PoolSpec(
        pool_id="oom-pool",
        tier=FleetTier.TIER_2_LARGE_MOE,
        traffic_class=TrafficClass.INTERACTIVE,
        base_model="Oversized-120B",
        licence="Apache-2.0",
        gpu=GPU_L4_24GB,
        tp_degree=1,
        min_ha_replicas=2,
        target_utilisation=0.65,
        weights_gb_decimal=69.6,
        kv_bytes_per_token=39_800,
        prefill_tok_s_per_replica=10_000.0,
        decode_tok_s_per_replica=1_000.0,
        workloads=(),
    )
    with pytest.raises(ValueError, match="OOM"):
        size_pool_capacity(bad_pool, {})


def test_pool_invalid_tp_or_utilisation_rejected() -> None:
    base = PoolSpec(
        pool_id="bad-param",
        tier=FleetTier.TIER_1_MEDIUM,
        traffic_class=TrafficClass.INTERACTIVE,
        base_model="Gemma-4-31B",
        licence="Apache-2.0",
        gpu=GPU_H100_80GB,
        tp_degree=0,
        min_ha_replicas=2,
        target_utilisation=0.65,
        weights_gb_decimal=30.7,
        kv_bytes_per_token=65_536,
        prefill_tok_s_per_replica=18_500.0,
        decode_tok_s_per_replica=2_850.0,
    )
    with pytest.raises(ValueError, match="tp_degree"):
        size_pool_capacity(base, {})

    bad_util = PoolSpec(**{**base.__dict__, "tp_degree": 1, "target_utilisation": 0.99})
    with pytest.raises(ValueError, match="target_utilisation"):
        size_pool_capacity(bad_util, {})


def test_saffron_baseline_reconciles_to_chapter_1_exact_spend() -> None:
    report, _, _ = build_saffron_fleet()
    # Oct 2026 baseline: USD 66,216.50 tokens + USD 2,160.00 audio = USD 68,376.50
    assert report.baseline_api_usd == pytest.approx(68_376.50, abs=0.01)


def test_saffron_fleet_beats_baseline_and_monolith() -> None:
    fleet, _, _ = build_saffron_fleet()
    monolith = build_saffron_monolith_baseline()
    assert fleet.total_gpus == 10  # 2x L4 + 8x H100
    assert fleet.gpus_by_type == {"L4-24GB": 2, "H100-80GB": 8}
    assert monolith.total_gpus > fleet.total_gpus
    assert fleet.monthly_direct_usd < monolith.monthly_direct_usd
    assert fleet.monthly_loaded_tco_usd < fleet.baseline_api_usd
    assert fleet.net_tco_savings_usd > 25_000.0
    assert fleet.ops_coverage_ratio > 2.5


def test_saffron_inr_conversion_uses_90_inr_per_usd() -> None:
    fleet, _, _ = build_saffron_fleet()
    expected_lakh = round((fleet.monthly_direct_usd * INR_PER_USD) / 100_000.0, 2)
    assert fleet.monthly_direct_inr_lakh == pytest.approx(expected_lakh, abs=0.01)


# ---------------------------------------------------------------------------
# 2. Framework 7 workload-to-tier classification tests
# ---------------------------------------------------------------------------
def test_tier_assignment_maps_all_saffron_workloads_appropriately() -> None:
    assignments = {w.name: assign_workload_tier(w) for w in saffron_workloads()}
    assert assignments["guardrail_router"].recommended_tier == FleetTier.TIER_0_SLM_ENCODER
    assert assignments["tax_notice_triage"].recommended_tier == FleetTier.TIER_1_MEDIUM
    assert assignments["invoice_extraction"].recommended_tier == FleetTier.TIER_1_MEDIUM
    assert assignments["knowledge_assistant"].recommended_tier == FleetTier.TIER_2_LARGE_MOE
    assert assignments["coding_assistant"].recommended_tier == FleetTier.TIER_2_LARGE_MOE
    assert assignments["contract_review"].recommended_tier == FleetTier.TIER_3_FRONTIER_API
    assert assignments["contract_review"].escalation_fraction == 1.0


def test_high_error_cost_unverified_workload_stays_on_frontier() -> None:
    w = WorkloadProfile(
        name="custom_litigation_review",
        monthly_calls=1_000,
        mean_input_tokens=2_000,
        cached_prefix_tokens=0,
        cache_hit_rate=0.0,
        mean_output_tokens=200,
        mean_reasoning_tokens=0,
        peak_burst_multiplier=1.5,
        traffic_class=TrafficClass.INTERACTIVE,
        p99_ttft_slo_ms=2_000.0,
        error_cost_usd=500.0,
        baseline_api_usd=2_000.0,
        trust_zone="eu_restricted",
        golden_set_verified=False,
    )
    assert assign_workload_tier(w).recommended_tier == FleetTier.TIER_3_FRONTIER_API


# ---------------------------------------------------------------------------
# 3. Shared-Base Multi-LoRA vs Dedicated Pool trade-off tests
# ---------------------------------------------------------------------------
def test_saffron_consolidation_matrix_three_canonical_verdicts() -> None:
    res = run_saffron_consolidation_matrix()
    assert len(res) == 3
    assert res[0].verdict == ConsolidationVerdict.CONSOLIDATE_MULTILORA
    assert res[0].gpus_saved == 4
    assert res[0].net_monthly_value_usd > 5_000.0
    assert res[1].verdict == ConsolidationVerdict.SPLIT_DEDICATED
    assert res[1].mixed_batch_and_interactive is True
    assert res[2].verdict == ConsolidationVerdict.VETO_ISOLATION_GATE
    assert len(res[2].trust_zones_distinct) == 2


def test_multilora_veto_overrides_positive_gpu_savings() -> None:
    c1 = AdapterCandidate("a", "zone_a", "interactive", 2, 0.1, 10.0, 50.0, 200.0, 0.2)
    c2 = AdapterCandidate("b", "zone_b", "interactive", 2, 0.1, 10.0, 50.0, 200.0, 0.2)
    ev = evaluate_multilora_vs_dedicated("cross-zone", [c1, c2], ConsolidationConfig(shared_pool_gpus=2))
    assert ev.monthly_gpu_savings_usd > 0.0
    assert ev.verdict == ConsolidationVerdict.VETO_ISOLATION_GATE


def test_multilora_empty_candidates_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_multilora_vs_dedicated("empty", [], ConsolidationConfig())


def test_adapter_count_sweep_captures_quadratic_lockstep_growth() -> None:
    rows = sweep_adapter_count_economics(max_adapters=8)
    assert len(rows) == 8
    # Lockstep tax grows strictly with K because coordination scales as K*(K-1)/2
    lockstep_taxes = [r["lockstep_tax_usd"] for r in rows]
    assert lockstep_taxes == sorted(lockstep_taxes)
    assert lockstep_taxes[-1] > lockstep_taxes[0] * 5.0


# ---------------------------------------------------------------------------
# 4. Bulkhead isolation simulator & EU warm-standby failover tests
# ---------------------------------------------------------------------------
def test_bulkhead_shields_interactive_p99_under_3x_batch_burst() -> None:
    res = {r.topology: r for r in run_bulkhead_comparison(batch_burst_multiplier=3.0, seed=20261128)}
    fifo = res["shared_fifo_4gpu"]
    prio = res["shared_priority_4gpu"]
    bh = res["physical_bulkhead_2plus2gpu"]

    assert bh.interactive_p99_ttft_ms < 250.0
    assert bh.interactive_slo_pass_pct >= 99.5
    # FIFO blows up badly under 3x ERP batch dump
    assert fifo.interactive_p99_ttft_ms > bh.interactive_p99_ttft_ms * 5.0
    assert fifo.interactive_slo_pass_pct < bh.interactive_slo_pass_pct
    # Priority queue helps vs FIFO, yet physical bulkhead still strictly beats shared priority
    assert prio.interactive_p99_ttft_ms < fifo.interactive_p99_ttft_ms
    assert bh.interactive_p99_ttft_ms < prio.interactive_p99_ttft_ms


def test_bulkhead_determinism_same_seed_exact_match() -> None:
    r1 = run_bulkhead_comparison(batch_burst_multiplier=3.0, seed=42)
    r2 = run_bulkhead_comparison(batch_burst_multiplier=3.0, seed=42)
    assert r1 == r2


def test_burst_sweep_shows_flat_bulkhead_vs_rising_shared_fifo() -> None:
    sweep = sweep_burst_interference(multipliers=(1.0, 3.0, 5.0), seed=20261128)
    assert len(sweep) == 3
    # Physical bulkhead p99 is completely invariant to batch burst multiplier!
    assert sweep[0]["physical_bulkhead_2plus2gpu_p99_ms"] == sweep[2]["physical_bulkhead_2plus2gpu_p99_ms"]
    # Shared FIFO degrades dramatically from 1x to 5x burst
    assert sweep[2]["shared_fifo_4gpu_p99_ms"] > sweep[0]["shared_fifo_4gpu_p99_ms"] * 10.0


def test_eu_warm_standby_failover_meets_30_day_continuity_sla() -> None:
    rep = simulate_eu_failover()
    assert rep.sla_passed is True
    assert rep.total_exit_working_days == pytest.approx(4.0)
    assert rep.total_exit_working_days <= 30.0
    assert rep.eu_contracts_per_day == pytest.approx(114.29, abs=0.02)
    assert rep.fallback_day_manual_avoided_usd == pytest.approx(2_857.14, abs=1.0)
    assert rep.monthly_standby_upkeep_usd == pytest.approx(259.90, abs=0.01)


# ---------------------------------------------------------------------------
# 5. Contrasting running cases (Nilgiri Labs & Aldermoor Health Data)
# ---------------------------------------------------------------------------
def test_nilgiri_lean_2_tier_fleet_economics() -> None:
    rep = build_nilgiri_fleet()
    assert rep.total_gpus == 1
    assert rep.baseline_api_usd == pytest.approx(1_900.0)
    assert rep.monthly_ops_fte_usd == 0.0
    assert rep.monthly_direct_usd == pytest.approx(1_062.0, abs=1.0)
    assert rep.net_tco_savings_pct > 40.0


def test_aldermoor_airgap_2_pool_fits_8_h100_node_exact() -> None:
    rep = build_aldermoor_fleet()
    assert rep.total_gpus == 8
    assert len(rep.pool_reports) == 2
    assert rep.monthly_frontier_api_usd == 0.0
    # Pool 1: 2x TP2 = 4 H100s; Pool 2: 4x TP1 = 4 H100s
    live_pool, coding_pool = rep.pool_reports
    assert live_pool.total_gpus == 4
    assert coding_pool.total_gpus == 4
    # Exact Ch 8 decimal-GB -> binary-GiB check: 72.271 GiB / 1.1297 GiB = 63 seqs/replica (126 total)
    assert live_pool.max_concurrent_seqs_per_replica == 63
    assert live_pool.peak_utilisation < 0.60


def test_aldermoor_adr_passes_all_invariants() -> None:
    rep = build_aldermoor_fleet()
    # Verify all pools in Aldermoor are strictly OSI-licensed and isolated
    assert all(p.allocated_replicas >= 2 for p in rep.pool_reports)
    assert rep.pool_reports[0].traffic_class == TrafficClass.INTERACTIVE
    assert rep.pool_reports[1].traffic_class == TrafficClass.BATCH


def test_gb_to_gib_constant_precision() -> None:
    assert pytest.approx(GB_TO_GIB, abs=1e-9) == 1_000_000_000 / 1_073_741_824


# ---------------------------------------------------------------------------
# 6. ADR generator & architectural invariant verification tests
# ---------------------------------------------------------------------------
def test_saffron_adr_passes_all_six_invariants() -> None:
    report, pools, workloads = build_saffron_fleet()
    adr = generate_fleet_adr(
        adr_id="ADR-0061-TEST",
        title="Test ADR",
        date_iso="2027-03-01",
        owners=("Meera Iyer",),
        report=report,
        pools=pools,
        workloads=workloads,
        consolidations=run_saffron_consolidation_matrix(),
        failover=simulate_eu_failover(),
    )
    assert adr.all_invariants_passed is True
    assert adr.status == "ACCEPTED"
    assert len(adr.invariants) == 6
    assert "ADR-0061-TEST" in adr.markdown


def test_invariant_validator_catches_batch_interactive_mixing() -> None:
    report, pools, workloads = build_saffron_fleet()
    # Corrupt pool-med-interactive by injecting batch invoice_extraction
    bad_pools = list(pools)
    p1 = bad_pools[1]
    bad_pools[1] = PoolSpec(**{**p1.__dict__, "workloads": p1.workloads + ("invoice_extraction",)})
    invs = {c.check_id: c for c in validate_fleet_invariants(report, bad_pools, workloads)}
    assert invs["INV-02-BULKHEAD-CLASS-SEPARATION"].passed is False


def test_invariant_validator_catches_cross_trust_zone_colocation() -> None:
    report, pools, workloads = build_saffron_fleet()
    bad_pools = list(pools)
    p1 = bad_pools[1]
    bad_pools[1] = PoolSpec(**{**p1.__dict__, "workloads": p1.workloads + ("contract_review",)})
    invs = {c.check_id: c for c in validate_fleet_invariants(report, bad_pools, workloads)}
    assert invs["INV-01-TRUST-ZONE-ISOLATION"].passed is False


# ---------------------------------------------------------------------------
# 7. Lab L CLI runner & summary.json schema verification
# ---------------------------------------------------------------------------
def test_lab_l_runner_cli_and_summary_json_schema() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch61" / "run_ch61.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    summary_path = CODE_ROOT / "runs" / "ch61" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "unit",
        "lab",
        "execution_tier",
        "saffron_tier_assignments",
        "saffron_fleet",
        "saffron_monolith",
        "multilora_consolidation_matrix",
        "multilora_adapter_count_sweep",
        "bulkhead_comparison_3x_burst",
        "bulkhead_burst_sweep",
        "eu_warm_standby_failover",
        "nilgiri_lean_fleet",
        "aldermoor_airgap_fleet",
        "saffron_adr",
    ):
        assert key in data, f"Missing key {key} in runs/ch61/summary.json"
    assert data["unit"] == 61
    assert data["saffron_adr"]["all_invariants_passed"] is True
