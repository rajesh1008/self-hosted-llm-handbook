"""Rigorous pytest suite for Unit 108 (Capstone 5: The Specialised Fleet, Ref Arch 17-19).

Verifies:
- Binary GiB vs decimal GB and bits vs bytes unit conversions
- Multi-LoRA VRAM & Punica latency math
- NIXL KV-cache payload & MLA vs GQA compression physics
- Wide-EP memory sharding, EPLB skew mitigation, and NVLink vs IB transition
- Disaggregated P:D pool ratio optimisation vs colocated interference
- Framework 10 fail-closed egress gate & negative chaos probes (zero unauthorized leaks)
- Paired bootstrap confidence intervals & calibration ECE
- Distillation/RLVR FLOPs and payback math
- Portfolio CPCA & Effective CPCA dominance over monolithic API and monolithic 70B
- All 5 enterprise scenario verdicts (Saffron, Monolithic 70B, Anti-Pattern, Nilgiri, Aldermoor)
- Deterministic Lab R CLI execution and summary.json schema invariants
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.cap5_fleet import (
    BINARY_GIB,
    BITS_PER_BYTE,
    DATA_CLASS,
    DECIMAL_GB,
    DistillationJobSpec,
    EgressPolicyState,
    EgressRequestContext,
    MultiLoRAMemorySpec,
    TIER3_MODELS,
    analyse_nixl_transfer,
    analyse_wide_ep,
    compare_fleet_architectures,
    compute_distillation_roi,
    compute_expected_calibration_error,
    compute_kv_bytes_per_token,
    compute_multilora_budget,
    default_saffron_distillation_programme,
    evaluate_all_case_scenarios,
    evaluate_egress_gate,
    optimise_pd_ratio,
    paired_bootstrap_ci,
    run_egress_chaos_suite,
    saffron_ledger_workloads,
    simulate_fleet_cascade,
)


CODE_ROOT = Path(__file__).resolve().parents[1]


def test_01_saffron_workloads_match_oct2026_ledger() -> None:
    workloads = saffron_ledger_workloads()
    assert len(workloads) == 7
    total_calls = sum(w.monthly_primary_calls for w in workloads)
    token_usd = sum(w.oct2026_api_token_usd for w in workloads)
    audio_usd = sum(w.oct2026_audio_usd for w in workloads)
    assert total_calls == 2_104_120
    assert math.isclose(token_usd, 66_216.0, abs_tol=1.0)
    assert math.isclose(audio_usd, 2_160.0, abs_tol=0.01)
    assert math.isclose(token_usd + audio_usd, 68_376.0, abs_tol=1.0)


def test_02_multilora_binary_gib_and_adapter_params_exact() -> None:
    spec = MultiLoRAMemorySpec(
        base_model_name="Qwen3-32B-FP8",
        base_params_billions=32.8,
        num_layers=64,
        d_model=5_120,
        d_ff=25_600,
        lora_rank=32,
        target_projections_per_layer=7,
        lora_bytes_per_param=2,
        num_adapters_resident=6,
        base_bytes_per_param=1.0,
        gpu_raw_gb=80.0,
        gpu_mem_utilisation=0.90,
        activation_workspace_gib=3.20,
    )
    res = compute_multilora_budget(spec)
    # Per layer: 32 * (4 * 10240 + 3 * 30720) = 32 * 133120 = 4,259,840 params
    expected_params = 64 * 32 * (4 * (2 * 5_120) + 3 * (5_120 + 25_600))
    assert res.params_per_adapter == expected_params
    assert math.isclose(res.per_adapter_mib, (expected_params * 2) / (1024**2), abs_tol=0.02)
    assert math.isclose(res.base_weights_gib, (32.8 * 1e9) / BINARY_GIB, abs_tol=0.002)
    assert res.fits_single_gpu is True
    assert res.kv_pool_gib > 25.0
    assert 3.5 < res.punica_latency_overhead_pct < 10.0


def test_03_nixl_bits_to_bytes_and_mla_vs_gqa_compression() -> None:
    mla = TIER3_MODELS["MoE-128B-A14B-MLA-FP8"]
    dense = TIER3_MODELS["Dense-70B-GQA-FP8"]

    # MLA: 48 * (512 + 64) * 1 = 27,648 B/tok
    assert compute_kv_bytes_per_token(mla) == 27_648
    # Dense 70B GQA: 80 * 2 * 8 * 128 * 1 = 163,840 B/tok
    assert compute_kv_bytes_per_token(dense) == 163_840

    n_mla = analyse_nixl_transfer(mla, prompt_tokens=16_000, link_gbps=400.0)
    n_gqa = analyse_nixl_transfer(dense, prompt_tokens=16_000, link_gbps=400.0)

    # 400 Gb/s = 50.0 GB/s decimal = 46.566 GiB/s binary
    assert math.isclose(n_mla.raw_link_gb_s_decimal, 400.0 / BITS_PER_BYTE, abs_tol=0.01)
    assert math.isclose(n_mla.raw_link_gib_s_binary, (50.0 * DECIMAL_GB) / BINARY_GIB, abs_tol=0.01)
    assert n_mla.kv_compression_vs_gqa_ratio > 3.5
    assert n_mla.kv_payload_mib < n_gqa.kv_payload_mib / 5.0
    assert n_mla.pipelined_exposed_stall_ms < n_mla.unpipelined_transfer_ms
    assert n_mla.pipelined_exposed_stall_ms < 5.0


def test_04_nixl_invalid_inputs_raise() -> None:
    mla = TIER3_MODELS["MoE-128B-A14B-MLA-FP8"]
    with pytest.raises(ValueError):
        analyse_nixl_transfer(mla, prompt_tokens=0)
    with pytest.raises(ValueError):
        analyse_nixl_transfer(mla, prompt_tokens=1024, link_gbps=-400.0)
    with pytest.raises(ValueError):
        analyse_nixl_transfer(mla, prompt_tokens=1024, num_nics=0)


def test_05_wide_ep_eplb_reduces_skew_and_improves_tpot() -> None:
    model = TIER3_MODELS["MoE-128B-A14B-MLA-FP8"]
    on = analyse_wide_ep(model, "H200-141GB", ep_degree=4, tp_attention_degree=2, batch_tokens=64, eplb_enabled=True)
    off = analyse_wide_ep(model, "H200-141GB", ep_degree=4, tp_attention_degree=2, batch_tokens=64, eplb_enabled=False)
    assert on.fits_vram and off.fits_vram
    assert on.expert_skew_gamma < off.expert_skew_gamma
    assert on.decode_step_tpot_ms < off.decode_step_tpot_ms
    assert on.decode_tok_s_per_gpu > off.decode_tok_s_per_gpu
    # EPLB trades a small amount of extra weight memory for redundant hot experts
    assert on.weights_per_gpu_gib > off.weights_per_gpu_gib


def test_06_wide_ep_inter_node_ib_penalty_exceeds_nvlink() -> None:
    model = TIER3_MODELS["MoE-235B-A22B-GQA-FP8"]
    ep8 = analyse_wide_ep(model, "H100-80GB", ep_degree=8, tp_attention_degree=2, batch_tokens=96, eplb_enabled=True)
    ep16 = analyse_wide_ep(model, "H100-80GB", ep_degree=16, tp_attention_degree=2, batch_tokens=128, eplb_enabled=True)
    # Crossing 8-GPU NVLink boundary onto 400 Gb/s IB sharply increases all-to-all latency
    assert ep16.all_to_all_ms_per_step > ep8.all_to_all_ms_per_step * 5.0
    assert ep16.kv_pool_per_gpu_gib > ep8.kv_pool_per_gpu_gib


def test_07_disagg_pd_beats_colocated_goodput_and_fixes_tpot_slo() -> None:
    res = optimise_pd_ratio(
        model=TIER3_MODELS["MoE-128B-A14B-MLA-FP8"],
        gpu_sku="H200-141GB",
        total_gpus=6,
        min_pool_gpus=2,
        mean_prompt_tokens=16_000,
        cached_prefix_fraction=0.40,
        mean_output_tokens=1_200,
        slo_ttft_ms=2_000.0,
        slo_tpot_ms=35.0,
    )
    coloc = res["colocated_baseline"]
    best = res["best_config"]
    assert coloc["meets_slo"] is False
    assert best["meets_slo"] is True
    assert best["p_to_d_label"] == "2P:4D"
    assert res["goodput_lift_vs_colocated_x"] >= 2.0
    assert best["p95_tpot_ms"] < coloc["p95_tpot_ms"] * 0.6
    assert best["usd_per_million_effective_tokens"] < coloc["usd_per_million_effective_tokens"] * 0.55


def test_08_egress_gate_blocks_eu_phi_pii_and_stale_policy() -> None:
    healthy = EgressPolicyState()
    # EU restricted blocked without sovereign endpoint
    d_eu = evaluate_egress_gate(
        EgressRequestContext("r1", "contract_review", DATA_CLASS.RESTRICTED_EU, "EU", False, 0.50),
        healthy,
    )
    assert d_eu.allowed is False
    assert d_eu.reason_code == "DENY_EU_SOVEREIGNTY_NO_US_COMPULSION"
    assert d_eu.fallback_action == "LOCAL_TIER3_HITL"
    assert len(d_eu.receipt_sha256) == 16

    # Air-gapped PHI hard-refused
    d_phi = evaluate_egress_gate(
        EgressRequestContext("r2", "clinical_rag", DATA_CLASS.AIRGAPPED_PHI, "EU", False, 0.10),
        healthy,
    )
    assert d_phi.allowed is False
    assert d_phi.fallback_action == "HARD_REFUSE_QUEUE"

    # Unredacted PII blocked
    d_pii = evaluate_egress_gate(
        EgressRequestContext("r3", "tax_notice_triage", DATA_CLASS.CONFIDENTIAL_IN, "IN", True, 0.05),
        healthy,
    )
    assert d_pii.allowed is False
    assert d_pii.reason_code == "DENY_PII_REDACTION_FAILED"

    # Stale policy bundle fails closed
    d_stale = evaluate_egress_gate(
        EgressRequestContext("r4", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.08),
        EgressPolicyState(policy_age_seconds=901, max_policy_age_seconds=900),
    )
    assert d_stale.allowed is False
    assert d_stale.reason_code == "DENY_POLICY_STALE_OR_UNAVAILABLE"


def test_09_egress_gate_blocks_audit_outage_and_budget_exhaustion() -> None:
    d_audit = evaluate_egress_gate(
        EgressRequestContext("r5", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.05),
        EgressPolicyState(audit_log_writable=False),
    )
    assert d_audit.allowed is False
    assert d_audit.reason_code == "DENY_AUDIT_LOG_UNAVAILABLE"

    d_budget = evaluate_egress_gate(
        EgressRequestContext("r6", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 50.0),
        EgressPolicyState(fallback_budget_remaining_usd=10.0),
    )
    assert d_budget.allowed is False
    assert d_budget.reason_code == "DENY_FALLBACK_BUDGET_EXHAUSTED"


def test_10_egress_gate_allows_verified_internal_escalation() -> None:
    d_ok = evaluate_egress_gate(
        EgressRequestContext("r7", "coding_assistant", DATA_CLASS.INTERNAL, "IN", False, 0.09),
        EgressPolicyState(),
    )
    assert d_ok.allowed is True
    assert d_ok.reason_code == "ALLOW_VERIFIED_EGRESS"
    assert d_ok.fallback_action == "EGRESS_FRONTIER"


def test_11_egress_chaos_suite_zero_leaks_and_detects_fail_open_bug() -> None:
    clean = run_egress_chaos_suite(EgressPolicyState())
    assert clean["probes_total"] == 8
    assert clean["probes_passed"] == 8
    assert clean["unauthorized_leaks"] == 0
    assert clean["zero_leak_verified"] is True

    buggy = run_egress_chaos_suite(EgressPolicyState(fail_open_misconfiguration=True))
    assert buggy["unauthorized_leaks"] == 2
    assert buggy["zero_leak_verified"] is False


def test_12_paired_bootstrap_ci_determinism_and_ordering() -> None:
    r1 = paired_bootstrap_ci(0.985, 0.980, n_samples=1_000, seed=42)
    r2 = paired_bootstrap_ci(0.985, 0.980, n_samples=1_000, seed=42)
    assert r1 == r2
    assert r1["candidate_ci_low"] <= r1["candidate_acc"] <= r1["candidate_ci_high"]
    assert r1["delta_ci_low_pp"] <= r1["delta_pp"] <= r1["delta_ci_high_pp"]
    with pytest.raises(ValueError):
        paired_bootstrap_ci(0.95, 0.95, n_samples=0)


def test_13_expected_calibration_error_bounds() -> None:
    perfect = compute_expected_calibration_error([0.5, 0.9], [0.5, 0.9], [100, 100])
    assert perfect == 0.0
    miscal = compute_expected_calibration_error([0.9, 0.95], [0.7, 0.80], [200, 200])
    assert math.isclose(miscal, 0.175, abs_tol=1e-5)
    with pytest.raises(ValueError):
        compute_expected_calibration_error([0.9], [0.9], [0])


def test_14_cascade_traffic_conservation_and_eu_block_count() -> None:
    casc = simulate_fleet_cascade()
    sum_calls = (
        casc.tier1_calls
        + casc.tier2_calls
        + casc.tier3_calls
        + casc.tier4_frontier_calls
        + casc.egress_blocked_local_hitl_calls
    )
    assert sum_calls == casc.total_monthly_calls == 2_104_120
    # 6,000 contracts * 30% frontier-eligible * 40% EU restricted = 720 EU blocked calls
    assert casc.egress_blocked_local_hitl_calls == 720
    # Small + medium tiers absorb > 90% of enterprise traffic
    assert (casc.tier1_share_pct + casc.tier2_share_pct) > 92.0
    assert casc.tier4_frontier_share_pct < 2.0


def test_15_airgap_cascade_forces_zero_frontier_calls() -> None:
    casc_ag = simulate_fleet_cascade(egress_state=EgressPolicyState(airgap_mode=True))
    assert casc_ag.tier4_frontier_calls == 0
    assert casc_ag.total_frontier_fallback_usd == 0.0
    assert casc_ag.egress_blocked_local_hitl_calls > 30_000


def test_16_uncalibrated_cascade_degrades_accuracy_and_inflates_rework() -> None:
    good = simulate_fleet_cascade(uncalibrated_mode=False)
    bad = simulate_fleet_cascade(uncalibrated_mode=True)
    assert bad.calibration_ece > 0.09
    assert good.calibration_ece < 0.02
    assert bad.weighted_fleet_accuracy < good.weighted_fleet_accuracy - 0.025
    assert bad.total_rework_fleet_usd > good.total_rework_fleet_usd + 100_000.0


def test_17_distillation_roi_flops_and_fast_payback() -> None:
    jobs = default_saffron_distillation_programme()
    assert len(jobs) == 3
    for j in jobs:
        assert j.training_flops_e18 > 0.0
        assert j.total_build_cost_usd > j.compute_cost_usd
        assert j.payback_days < 30.0

    # Verify full-FT FLOPs = 6 * N * D exactly
    s = DistillationJobSpec("test", 4.0, "Full-Distill+RLVR", 100.0, 10.0, 10.0, 5.0, 10.0, 30.0, "H100-80GB", 3.0, 3.0, 3000.0)
    r = compute_distillation_roi(s)
    assert math.isclose(r.training_flops_e18, 6.0 * 4.0 * 100.0 * 1e15 / 1e18, abs_tol=1e-3)


def test_18_specialised_fleet_dominates_both_monoliths_on_cpca() -> None:
    econ = compare_fleet_architectures()
    a = econ["architectures"]
    oct_a = a["oct2026_api_mix"]
    frt_a = a["monolithic_frontier_api"]
    m70_a = a["monolithic_70b_selfhosted"]
    flt_a = a["specialised_fleet_refarch_17_19"]

    assert flt_a["total_monthly_cost_usd"] < m70_a["total_monthly_cost_usd"] < oct_a["total_monthly_cost_usd"] < frt_a["total_monthly_cost_usd"]
    assert flt_a["cpca_usd"] < m70_a["cpca_usd"] < oct_a["cpca_usd"] < frt_a["cpca_usd"]
    # Effective CPCA (with rework) exposes Monolithic 70B's hidden quality tax
    assert flt_a["cpca_effective_usd"] < oct_a["cpca_effective_usd"] < frt_a["cpca_effective_usd"] < m70_a["cpca_effective_usd"]
    assert flt_a["savings_vs_oct2026_pct"] > 40.0
    assert flt_a["portfolio_p95_ttft_ms"] < m70_a["portfolio_p95_ttft_ms"]
    assert flt_a["portfolio_p95_tpot_ms"] < m70_a["portfolio_p95_tpot_ms"]


def test_19_all_five_enterprise_scenario_verdicts() -> None:
    all_res = evaluate_all_case_scenarios()
    reps = all_res["readiness_reports"]
    assert reps["saffron_refarch_17_19_fleet"]["verdict"] == "GO_PRODUCTION_AI_FACTORY"
    assert reps["saffron_refarch_17_19_fleet"]["gates_passed"] == 10

    assert reps["saffron_monolithic_70b_contrast"]["verdict"] == "NO_GO_SUBOPTIMAL_MONOLITH"
    assert reps["saffron_monolithic_70b_contrast"]["all_passed"] is False

    assert reps["saffron_uncalibrated_fail_open_antipattern"]["verdict"] == "BLOCKED_SAFETY_AND_CALIBRATION_FAILURE"
    assert reps["saffron_uncalibrated_fail_open_antipattern"]["all_passed"] is False

    assert reps["nilgiri_labs_6person_contrast"]["verdict"] == "NO_GO_OVERENGINEERED_USE_HYBRID_DESKSIDE"
    assert reps["nilgiri_labs_6person_contrast"]["all_passed"] is False

    assert reps["aldermoor_airgap_sovereign_fleet"]["verdict"] == "GO_AIRGAPPED_SOVEREIGN_FLEET"
    assert reps["aldermoor_airgap_sovereign_fleet"]["gates_passed"] == 10


def test_20_monolithic_70b_cascade_fails_high_value_accuracy() -> None:
    casc_mono = simulate_fleet_cascade(monolithic_70b_mode=True)
    by_name = {w.workload: w for w in casc_mono.workloads}
    assert by_name["contract_review"].delta_vs_frontier_pp < -3.0
    assert by_name["coding_assistant"].delta_vs_frontier_pp < -2.5
    assert casc_mono.tier1_calls == 0 and casc_mono.tier2_calls == 0 and casc_mono.tier4_frontier_calls == 0


def test_21_lab_runner_cli_exits_zero_and_writes_valid_summary_json() -> None:
    runner = CODE_ROOT / "labs" / "ch108" / "run_ch108.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch108" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "meta",
        "nixl_comparisons",
        "wide_ep_sweep",
        "multilora_tier2",
        "disagg_pd_saffron_6x_h200",
        "disagg_pd_scaleout_16x_h100",
        "distillation_programme",
        "economics_comparison",
        "cascade_production",
        "egress_chaos_production",
        "readiness_reports",
    ):
        assert key in data
    assert data["meta"]["unit"] == 108
    assert data["meta"]["consolidated_chapter"] == "25.5"


def test_22_summary_json_is_byte_for_byte_deterministic() -> None:
    runner = CODE_ROOT / "labs" / "ch108" / "run_ch108.py"
    summary_path = CODE_ROOT / "runs" / "ch108" / "summary.json"
    subprocess.run([sys.executable, str(runner)], cwd=str(CODE_ROOT), check=True, capture_output=True)
    first = summary_path.read_text(encoding="utf-8")
    subprocess.run([sys.executable, str(runner)], cwd=str(CODE_ROOT), check=True, capture_output=True)
    second = summary_path.read_text(encoding="utf-8")
    assert first == second
