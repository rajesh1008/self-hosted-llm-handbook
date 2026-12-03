"""Rigorous pytest suite for Unit 110 (Capstone 7: a year in production).

Covers:
  - Decimal GB vs binary GiB conversions & H100 TP=4 KV-cache geometry
  - Event 1: 8:00 AM SEV-1 outage timeline, RTO/MTTR, MWMBR burn rates, error budgets & chaos drill
  - Event 2: Paired McNemar non-inferiority, tokeniser fertility shift, LoRA compatibility/sizing,
    shadow diff gates, mSPRT likelihood ratios/confidence sequences, peeking FPR inflation,
    blue/green cutover overlap cost, RFC 9745 & RFC 8594 header validation
  - Event 3: Hash-chained ledger integrity, Merkle inclusion proofs, tamper detection,
    audit-pack completeness/staleness/human-oversight failure cases, SLA assembly budget
  - Lab R runner end-to-end execution and deterministic summary.json verification
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.cap7_prodyear import (
    AIBOMComponent,
    AuditLedgerEntry,
    ClusterHardwareSpec,
    DRDrillReceipt,
    GoldenSetPairedInput,
    HashChainedAuditLedger,
    LoRARetrainSpec,
    OutageScenarioConfig,
    RedTeamReceipt,
    TokeniserFertilityShift,
    assemble_and_verify_audit_pack,
    benchmark_peeking_false_positive_rate,
    build_rfc_sunset_headers,
    build_saffron_year1_audit_ledger,
    compute_blue_green_cutover_cost,
    compute_burn_rate,
    evaluate_paired_golden_set,
    evaluate_shadow_diff,
    gb_to_gib,
    gib_to_gb,
    msprt_half_width,
    msprt_lambda,
    mwmbr_threshold,
    run_chaos_gameday_verification,
    sha256_hex,
    simulate_8am_outage,
    simulate_msprt_canary,
    verify_adapter_compatibility,
    verify_merkle_proof,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# Event 1: Outage Simulator, VRAM/GiB Math, Error Budgets & Chaos Drill
# =============================================================================


def test_gb_gib_conversion_roundtrip_and_h100_geometry() -> None:
    assert gb_to_gib(80.0) == pytest.approx(74.505806, rel=1e-5)
    assert gib_to_gb(gb_to_gib(72.4)) == pytest.approx(72.4, rel=1e-9)

    hw = ClusterHardwareSpec()
    # 4 * 74.5058 * 0.90 = 268.221 GiB usable; weights 67.428 GiB; overhead 12.8 GiB
    assert hw.usable_vram_per_replica_gib == pytest.approx(268.221, abs=1e-2)
    assert hw.kv_pool_per_replica_gib == pytest.approx(187.993, abs=1e-2)
    assert hw.kv_capacity_tokens_per_replica == 1_232_031
    assert hw.total_autoscale_lag_s == pytest.approx(570.33, abs=0.05)


def test_burn_rate_and_mwmbr_thresholds() -> None:
    # 2% of 30-day (720h) budget in 1h => burn rate 14.4x; 5% in 6h => 6.0x
    assert mwmbr_threshold(0.02, 1.0) == pytest.approx(14.4, rel=1e-6)
    assert mwmbr_threshold(0.05, 6.0) == pytest.approx(6.0, rel=1e-6)
    assert compute_burn_rate(0.0144, 0.999) == pytest.approx(14.4, rel=1e-6)
    with pytest.raises(ValueError):
        compute_burn_rate(0.01, 1.0)
    with pytest.raises(ValueError):
        mwmbr_threshold(0.0, 1.0)


def test_mitigated_outage_meets_rto_and_avoids_release_freeze() -> None:
    res = simulate_8am_outage(mitigated=True)
    assert res.mode == "mitigated"
    assert res.rto_met is True
    assert res.rto_minutes == 7.0
    assert res.mttr_minutes == 16.0
    assert res.peak_ttft_p99_s > 15.0
    assert res.lowest_prefix_hit_rate == pytest.approx(0.185, abs=1e-3)
    assert res.error_budget.breach_minutes == 6
    assert res.error_budget.release_freeze_triggered is False
    assert res.error_budget.budget_consumed_requests_pct < 100.0
    assert res.total_shed_tier3_requests > 0
    assert res.total_failover_requests > 0


def test_unmitigated_outage_breaches_rto_and_triggers_release_freeze() -> None:
    mit = simulate_8am_outage(mitigated=True)
    unmit = simulate_8am_outage(mitigated=False)
    assert unmit.rto_met is False
    assert unmit.rto_minutes is not None and unmit.rto_minutes > 15.0
    assert unmit.error_budget.release_freeze_triggered is True
    assert unmit.error_budget.bad_requests_total > mit.error_budget.bad_requests_total * 3
    assert unmit.total_shed_tier3_requests == 0
    assert unmit.total_failover_requests == 0


def test_outage_rejects_single_replica_cluster() -> None:
    hw = ClusterHardwareSpec(initial_replicas=1)
    with pytest.raises(ValueError, match="initial_replicas"):
        simulate_8am_outage(hw=hw)


def test_chaos_gameday_passes_mitigated_and_fails_unmitigated() -> None:
    mit_check = run_chaos_gameday_verification(simulate_8am_outage(mitigated=True))
    unmit_check = run_chaos_gameday_verification(simulate_8am_outage(mitigated=False))
    assert mit_check.passed is True
    assert mit_check.failover_rto_minutes <= mit_check.rto_target_minutes
    assert mit_check.data_corruption_events == 0
    assert unmit_check.passed is False


# =============================================================================
# Event 2: Framework 6 & 12 Base-Model Upgrade Pipeline
# =============================================================================


def test_paired_golden_set_superiority_and_zeroshot_failure() -> None:
    retrained = evaluate_paired_golden_set(
        GoldenSetPairedInput(
            workload="tax_notice_triage",
            candidate_label="retrained",
            n_total=2_000,
            n_both_pass=1_872,
            n_gen_n_only=12,
            n_gen_n1_only=41,
            n_both_fail=75,
            non_inferiority_margin=-0.005,
            error_cost_usd=3.0,
            monthly_calls=400_000,
        )
    )
    assert retrained.verdict == "PASS_SUPERIOR"
    assert retrained.delta_pp == pytest.approx(1.45, abs=1e-3)
    assert retrained.ci95_low_pp > 0.0
    assert retrained.mcnemar_p_value < 0.001
    assert retrained.expected_monthly_error_delta_usd == pytest.approx(-17_400.0, abs=1.0)

    zeroshot = evaluate_paired_golden_set(
        GoldenSetPairedInput(
            workload="tax_notice_triage",
            candidate_label="zeroshot",
            n_total=2_000,
            n_both_pass=1_814,
            n_gen_n_only=70,
            n_gen_n1_only=22,
            n_both_fail=94,
            non_inferiority_margin=-0.005,
            error_cost_usd=3.0,
            monthly_calls=400_000,
        )
    )
    assert zeroshot.verdict == "BLOCK_INSUFFICIENT_PARITY"
    assert zeroshot.non_inferiority_pass is False
    assert zeroshot.expected_monthly_error_delta_usd > 0.0


def test_paired_golden_set_blocks_underpowered_eu_contract_cutover() -> None:
    # Even with +0.667 pp point estimate, n=300 lower CI bound (-1.18 pp) crosses -0.50 pp margin
    res = evaluate_paired_golden_set(
        GoldenSetPairedInput(
            workload="contract_review_eu",
            candidate_label="retrained-eu",
            n_total=300,
            n_both_pass=285,
            n_gen_n_only=3,
            n_gen_n1_only=5,
            n_both_fail=7,
            non_inferiority_margin=-0.005,
            error_cost_usd=400.0,
            monthly_calls=2_400,
        )
    )
    assert res.delta_pp > 0.0
    assert res.ci95_low_pp < res.non_inferiority_margin_pp
    assert res.verdict == "BLOCK_INSUFFICIENT_PARITY"


def test_paired_golden_set_validation_errors() -> None:
    with pytest.raises(ValueError, match="sums to"):
        evaluate_paired_golden_set(
            GoldenSetPairedInput("w", "c", 100, 50, 10, 10, 10, -0.005, 1.0, 1000)
        )
    with pytest.raises(ValueError, match="non_inferiority_margin"):
        evaluate_paired_golden_set(
            GoldenSetPairedInput("w", "c", 100, 70, 10, 10, 10, 0.01, 1.0, 1000)
        )


def test_tokeniser_fertility_shift_and_adapter_incompatibility() -> None:
    shift = TokeniserFertilityShift(
        en_share=0.70,
        hi_share=0.20,
        mr_share=0.10,
        gen_n_fertility_en=1.31,
        gen_n_fertility_hi=2.12,
        gen_n_fertility_mr=2.34,
        gen_n1_fertility_en=1.28,
        gen_n1_fertility_hi=1.68,
        gen_n1_fertility_mr=1.82,
    ).compute()
    assert shift["weighted_fertility_gen_n"] == pytest.approx(1.575, abs=1e-4)
    assert shift["weighted_fertility_gen_n1"] == pytest.approx(1.414, abs=1e-4)
    assert shift["token_ratio_k"] == pytest.approx(0.8978, abs=1e-4)
    assert shift["prompt_token_reduction_pct"] == pytest.approx(10.22, abs=0.02)

    compat = verify_adapter_compatibility("gen-n-70b", 8192, 128256, "gen-n1-72b", 8192, 152064)
    assert compat["compatible"] is False
    assert len(compat["reasons"]) == 2


def test_lora_retrain_enforces_consent_clause_and_sizes_adapter() -> None:
    with pytest.raises(ValueError, match="consent clause"):
        LoRARetrainSpec(
            base_model_id="gen-n1-72b-fp8",
            hidden_size=8192,
            intermediate_size=29568,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            lora_rank=32,
            lora_alpha=64,
            target_modules=("q_proj", "v_proj"),
            train_examples=12000,
            epochs=3,
            mean_seq_len=1450,
            consent_clause_verified=False,
        ).estimate()

    est = LoRARetrainSpec(
        base_model_id="gen-n1-72b-fp8",
        hidden_size=8192,
        intermediate_size=29568,
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        lora_rank=32,
        lora_alpha=64,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        train_examples=12000,
        epochs=3,
        mean_seq_len=1450,
        consent_clause_verified=True,
    ).estimate()
    assert est["trainable_lora_params"] == 421_068_800
    assert est["adapter_size_mib"] == pytest.approx(803.12, abs=0.05)
    assert len(est["adapter_sha256"]) == 64


def test_msprt_math_invariants_and_peeking_fpr_control() -> None:
    # Under zero observed difference, Lambda_n < 1 and decreases with n
    lam_small = msprt_lambda(100, 0.0, 0.1, 0.0025)
    lam_large = msprt_lambda(1000, 0.0, 0.1, 0.0025)
    assert 0.0 < lam_large < lam_small < 1.0

    # Confidence sequence narrows as n increases
    w_500 = msprt_half_width(500, 0.1, 0.0025, alpha=0.05)
    w_5000 = msprt_half_width(5000, 0.1, 0.0025, alpha=0.05)
    assert w_5000 < w_500

    # Monte Carlo peeking test: naive z-peeking inflates FPR far above 0.05; mSPRT stays <= 0.05
    proof = benchmark_peeking_false_positive_rate(num_trials=600, num_peeks=20, seed=42)
    assert proof["naive_peeking_fpr"] > 0.15
    assert proof["msprt_fpr"] <= 0.05


def test_msprt_canary_promotes_healthy_and_halts_marathi_regression() -> None:
    healthy = simulate_msprt_canary(
        scenario="healthy",
        true_p_control=0.942,
        true_p_treatment=0.9565,
        seed=20270515,
    )
    assert healthy.final_decision == "PROMOTE"
    assert healthy.stopped_at_traffic_pct == 100

    degraded = simulate_msprt_canary(
        scenario="degraded",
        true_p_control=0.942,
        true_p_treatment=0.888,
        seed=20270515,
    )
    assert degraded.final_decision == "HALT_ROLLBACK"
    assert degraded.stopped_at_traffic_pct == 5
    assert degraded.stopped_at_n <= 1_200


def test_shadow_diff_blue_green_and_rfc_sunset_headers() -> None:
    shadow = evaluate_shadow_diff(
        workload="tax_notice_triage",
        mirrored_requests=4000,
        exact_agreements=3916,
        schema_valid_n=3984,
        schema_valid_n1=3996,
        ttft_p95_gen_n_s=0.64,
        ttft_p95_gen_n1_s=0.575,
        token_ratio_k_observed=0.8978,
        projected_monthly_gpu_savings_usd=1420.0,
    )
    assert shadow.passed is True

    shadow_fail = evaluate_shadow_diff(
        workload="tax_notice_triage",
        mirrored_requests=4000,
        exact_agreements=3600,  # 90% < 96% gate
        schema_valid_n=3984,
        schema_valid_n1=3996,
        ttft_p95_gen_n_s=0.64,
        ttft_p95_gen_n1_s=0.575,
        token_ratio_k_observed=0.8978,
        projected_monthly_gpu_savings_usd=1420.0,
    )
    assert shadow_fail.passed is False

    bg = compute_blue_green_cutover_cost(num_gpus_per_fleet=12, soak_hours=72.0, gpu_hourly_usd=2.85)
    assert bg["overlap_gpu_hours"] == 864.0
    assert bg["overlap_cost_usd"] == pytest.approx(2462.40, abs=0.01)
    assert bg["instant_rollback_ready"] is True

    rfc = build_rfc_sunset_headers(
        route="/v1/models/saffron-triage-gen-n",
        deprecation_utc=datetime(2027, 6, 1, 0, 0, 0, tzinfo=timezone.utc),
        sunset_utc=datetime(2027, 7, 31, 23, 59, 59, tzinfo=timezone.utc),
        migration_doc_url="https://api.saffronledger.in/docs/migrations/gen-n-to-n1",
        successor_route="/v1/models/saffron-triage-gen-n1",
    )
    assert rfc["rfc9745_compliant"] is True
    assert rfc["rfc8594_compliant"] is True
    assert rfc["notice_window_days"] == 60

    with pytest.raises(ValueError, match="strictly after"):
        build_rfc_sunset_headers(
            route="/v1/old",
            deprecation_utc=datetime(2027, 8, 1, tzinfo=timezone.utc),
            sunset_utc=datetime(2027, 7, 1, tzinfo=timezone.utc),
            migration_doc_url="https://example.com/docs",
            successor_route="/v1/new",
        )


# =============================================================================
# Event 3: Cryptographic Audit-Pack Assembler & Tamper Detection
# =============================================================================


def _valid_aibom() -> list[AIBOMComponent]:
    return [
        AIBOMComponent("C1", "base_weights", "gen-n1", "1.0", sha256_hex("w"), "Apache-2.0", True, "clean", "2027-05-01"),
        AIBOMComponent("C2", "lora_adapter", "triage", "1.0", sha256_hex("a"), "Apache-2.0", True, "consented", "2027-05-01"),
        AIBOMComponent("C3", "tokeniser", "tok", "1.0", sha256_hex("t"), "Apache-2.0", True, "pinned", "2027-05-01"),
        AIBOMComponent("C4", "serving_engine", "vllm", "0.9.4", sha256_hex("e"), "Apache-2.0", True, "none", "2027-05-01"),
    ]


def test_hash_chain_merkle_proof_and_single_byte_tamper_detection() -> None:
    ledger = build_saffron_year1_audit_ledger(num_entries=32)
    assert ledger.verify_chain()["valid"] is True
    root = ledger.merkle_root()
    target_rid = ledger.entries[10].request_id
    proof = ledger.merkle_proof(target_rid)
    assert verify_merkle_proof(proof, root) is True
    assert len(proof["siblings"]) == 5  # log2(32) = 5

    # Tamper with 1 field on entry index 10
    victim = asdict(ledger._entries[10])
    victim["decision_class"] = "altered_class"
    ledger._entries[10] = AuditLedgerEntry(**victim)

    chain_res = ledger.verify_chain()
    assert chain_res["valid"] is False
    assert chain_res["broken_at_seq"] == 11
    assert ledger.merkle_root() != root
    assert verify_merkle_proof(proof, ledger.merkle_root()) is False


def test_audit_pack_passes_valid_bundle_under_4h_sla() -> None:
    ledger = build_saffron_year1_audit_ledger(num_entries=64)
    sampled = [e.request_id for e in ledger.entries[:6]]
    rt = RedTeamReceipt("RT-1", "2027-07-22T00:00:00Z", 26, 0.008, 0.015, 0, 0, "PASS")
    dr = DRDrillReceipt("DR-1", "2027-07-29T00:00:00Z", 19, 7.0, 15.0, 0, True, "PASS")
    pack = assemble_and_verify_audit_pack(
        audit_id="AUD-OK",
        ledger=ledger,
        sampled_request_ids=sampled,
        aibom=_valid_aibom(),
        model_card_ids=["MC-1", "MC-2"],
        red_team=rt,
        dr_drill=dr,
        sla_minutes=240.0,
    )
    assert pack["verdict"] == "PASS"
    assert pack["findings"] == []
    assert pack["automated_assembly_minutes"] == 34.0
    assert pack["sla_headroom_minutes"] == 206.0
    assert all(pack["regulatory_crosswalk"].values())


def test_audit_pack_rejects_missing_eu_human_reviewer_and_stale_receipts() -> None:
    ledger = HashChainedAuditLedger()
    ledger.append(
        timestamp_utc="2027-08-16T09:00:00Z",
        request_id="REQ-EU-NO-HUMAN",
        tenant_id="EU-CLIENT-01",
        jurisdiction="EU",
        workload="contract_review",
        model_id="gemma4-31b",
        weights_sha256=sha256_hex("w"),
        adapter_sha256=sha256_hex("a"),
        profile_fingerprint="c8a291f04b77d31e",
        prompt_sha256=sha256_hex("p"),
        response_sha256=sha256_hex("r"),
        decision_class="clause_flag",
        human_reviewer_id=None,  # Missing mandatory human sign-off!
    )
    stale_rt = RedTeamReceipt("RT-OLD", "2027-01-01T00:00:00Z", 140, 0.008, 0.015, 0, 0, "PASS")
    bad_dr = DRDrillReceipt("DR-BAD", "2027-07-29T00:00:00Z", 19, 18.0, 15.0, 60, False, "FAIL")
    pack = assemble_and_verify_audit_pack(
        audit_id="AUD-FAIL",
        ledger=ledger,
        sampled_request_ids=["REQ-EU-NO-HUMAN"],
        aibom=_valid_aibom(),
        model_card_ids=["MC-1"],
        red_team=stale_rt,
        dr_drill=bad_dr,
    )
    assert pack["verdict"] == "FAIL"
    joined = " | ".join(pack["findings"])
    assert "human reviewer" in joined
    assert "Red-team receipt stale" in joined
    assert "RPO must be 0" in joined
    assert "EU residency" in joined


def test_audit_pack_rejects_non_osi_component_in_aibom() -> None:
    ledger = build_saffron_year1_audit_ledger(num_entries=8)
    aibom = _valid_aibom()
    aibom[0] = AIBOMComponent("C1", "base_weights", "proprietary", "1.0", sha256_hex("w"), "Custom-NC", False, "unknown", "2027-05-01")
    rt = RedTeamReceipt("RT-1", "2027-07-22T00:00:00Z", 26, 0.008, 0.015, 0, 0, "PASS")
    dr = DRDrillReceipt("DR-1", "2027-07-29T00:00:00Z", 19, 7.0, 15.0, 0, True, "PASS")
    pack = assemble_and_verify_audit_pack(
        audit_id="AUD-NON-OSI",
        ledger=ledger,
        sampled_request_ids=[ledger.entries[0].request_id],
        aibom=aibom,
        model_card_ids=["MC-1", "MC-2"],
        red_team=rt,
        dr_drill=dr,
    )
    assert pack["verdict"] == "FAIL"
    assert any("Non-OSI" in f for f in pack["findings"])


# =============================================================================
# End-to-End Lab R CLI Runner & Deterministic summary.json Verification
# =============================================================================


def test_lab_r_cli_runner_and_summary_schema() -> None:
    runner = CODE_ROOT / "labs" / "ch110" / "run_ch110.py"
    summary_path = CODE_ROOT / "runs" / "ch110" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 110
    assert data["consolidated_chapter"] == "25.7"
    assert data["event1_outage"]["mitigated"]["rto_met"] is True
    assert data["event1_outage"]["unmitigated"]["rto_met"] is False
    assert data["event1_outage"]["chaos_gameday"]["passed"] is True
    assert data["event2_upgrade"]["golden_set_triage_retrained"]["verdict"] == "PASS_SUPERIOR"
    assert data["event2_upgrade"]["golden_set_triage_zeroshot_fail"]["verdict"] == "BLOCK_INSUFFICIENT_PARITY"
    assert data["event2_upgrade"]["golden_set_contract_eu_blocked"]["verdict"] == "BLOCK_INSUFFICIENT_PARITY"
    assert data["event2_upgrade"]["canary_healthy"]["final_decision"] == "PROMOTE"
    assert data["event2_upgrade"]["canary_degraded_trap"]["final_decision"] == "HALT_ROLLBACK"
    assert data["event2_upgrade"]["rfc_sunset_headers"]["rfc9745_compliant"] is True
    assert data["event3_audit"]["audit_pack_pass"]["verdict"] == "PASS"
    assert data["event3_audit"]["tamper_detection_demo"]["detected"] is True
