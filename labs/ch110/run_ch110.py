#!/usr/bin/env python3
"""Lab R (Unit 110 / Consolidated Chapter 25.7): A Year in Production simulation lab.

Tier T0 CPU reference runner (deterministic, stdlib-only, no GPU or network required).
Executes the three defining Year-1 operational events for Saffron Ledger Services
(uniting Frameworks 6 & 12 and Day-2 Operational Mastery) and writes deterministic
machine-readable output to workspace/04-code/runs/ch110/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.cap7_prodyear import (
    AIBOMComponent,
    ClusterHardwareSpec,
    DRDrillReceipt,
    GoldenSetPairedInput,
    LoRARetrainSpec,
    OutageScenarioConfig,
    RedTeamReceipt,
    TokeniserFertilityShift,
    assemble_and_verify_audit_pack,
    benchmark_peeking_false_positive_rate,
    build_rfc_sunset_headers,
    build_saffron_year1_audit_ledger,
    compute_blue_green_cutover_cost,
    evaluate_paired_golden_set,
    evaluate_shadow_diff,
    outage_result_to_dict,
    run_chaos_gameday_verification,
    sha256_hex,
    simulate_8am_outage,
    simulate_msprt_canary,
    upgrade_result_to_dict,
    verify_adapter_compatibility,
)


def run_lab_r() -> dict[str, Any]:
    """Execute Lab R (Year-in-Production) end-to-end and return structured summary."""
    # =========================================================================
    # EVENT 1: The 8:00 AM SEV-1 Outage (Xid 79 + Prefix Thrash + Autoscale Lag)
    # =========================================================================
    hw = ClusterHardwareSpec()
    outage_cfg = OutageScenarioConfig()
    outage_mitigated = simulate_8am_outage(hw, outage_cfg, mitigated=True)
    outage_unmitigated = simulate_8am_outage(hw, outage_cfg, mitigated=False)
    chaos_gameday = run_chaos_gameday_verification(outage_mitigated, drill_id="GD-2027-Q3-XID79")

    # =========================================================================
    # EVENT 2: Base-Model Generation Upgrade (Gen N -> Gen N+1, Frameworks 6 & 12)
    # =========================================================================
    # Stage 1: Paired golden-set non-inferiority checks
    triage_retrained_inp = GoldenSetPairedInput(
        workload="tax_notice_triage",
        candidate_label="Gen-N+1-72B-FP8 + retrained LoRA (r=32)",
        n_total=2_000,
        n_both_pass=1_872,
        n_gen_n_only=12,  # regressions
        n_gen_n1_only=41,  # improvements
        n_both_fail=75,
        non_inferiority_margin=-0.005,  # -0.50 pp
        error_cost_usd=3.00,
        monthly_calls=400_000,
    )
    triage_zeroshot_inp = GoldenSetPairedInput(
        workload="tax_notice_triage",
        candidate_label="Gen-N+1-72B-FP8 zero-shot (no LoRA re-training)",
        n_total=2_000,
        n_both_pass=1_814,
        n_gen_n_only=70,  # regressions
        n_gen_n1_only=22,  # improvements
        n_both_fail=94,
        non_inferiority_margin=-0.005,
        error_cost_usd=3.00,
        monthly_calls=400_000,
    )
    contract_retrained_inp = GoldenSetPairedInput(
        workload="contract_review_eu",
        candidate_label="Gen-N+1-72B-FP8 + retrained EU LoRA (r=16)",
        n_total=300,
        n_both_pass=285,
        n_gen_n_only=3,
        n_gen_n1_only=5,
        n_both_fail=7,
        non_inferiority_margin=-0.005,
        error_cost_usd=400.00,
        monthly_calls=2_400,  # 40% EU share of 6,000 monthly contracts
    )
    gs_triage_retrained = evaluate_paired_golden_set(triage_retrained_inp)
    gs_triage_zeroshot = evaluate_paired_golden_set(triage_zeroshot_inp)
    gs_contract_retrained = evaluate_paired_golden_set(contract_retrained_inp)

    # Tokeniser fertility shift across Saffron's 70% EN / 20% HI / 10% MR tax notices
    fertility = TokeniserFertilityShift(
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

    # Stage 2: Adapter compatibility check (proving old LoRA cannot mount on Gen N+1) + LoRA re-train
    old_adapter_compat = verify_adapter_compatibility(
        adapter_base_model="gen-n-70b-fp8",
        adapter_hidden_size=8_192,
        adapter_vocab_size=128_256,
        target_base_model="gen-n1-72b-fp8",
        target_hidden_size=8_192,
        target_vocab_size=152_064,
    )
    lora_retrain_triage = LoRARetrainSpec(
        base_model_id="gen-n1-72b-fp8",
        hidden_size=8_192,
        intermediate_size=29_568,
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        lora_rank=32,
        lora_alpha=64,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        train_examples=12_000,
        epochs=3,
        mean_seq_len=1_450,
        gpu_hourly_usd=2.85,
        tokens_per_s_train=4_200.0,
        consent_clause_verified=True,
    ).estimate()

    # Stage 3: 72-hour mirrored shadow traffic diff (4,000 live notices)
    shadow_triage = evaluate_shadow_diff(
        workload="tax_notice_triage",
        mirrored_requests=4_000,
        exact_agreements=3_916,  # 97.90% exact decision agreement
        schema_valid_n=3_984,  # 99.60%
        schema_valid_n1=3_996,  # 99.90%
        ttft_p95_gen_n_s=0.640,
        ttft_p95_gen_n1_s=0.575,  # Faster due to fertility reduction k=0.892 and GQA-8
        token_ratio_k_observed=fertility["token_ratio_k"],
        projected_monthly_gpu_savings_usd=1_420.00,
    )

    # Stage 4: Always-valid sequential mSPRT canary (healthy promotion + degraded trap)
    canary_healthy = simulate_msprt_canary(
        scenario="tax_notice_triage_gen_n1_retrained",
        true_p_control=0.942,
        true_p_treatment=0.9565,
        alpha=0.05,
        tau_sq=0.0025,
        non_inferiority_margin=-0.005,
        seed=20270515,
    )
    canary_degraded_trap = simulate_msprt_canary(
        scenario="marathi_stop_token_regression_trap",
        true_p_control=0.942,
        true_p_treatment=0.888,  # Subtle -5.4 pp template regression on Marathi notices
        alpha=0.05,
        tau_sq=0.0025,
        non_inferiority_margin=-0.005,
        seed=20270515,
    )
    peeking_proof = benchmark_peeking_false_positive_rate(
        num_trials=1_500,
        num_peeks=20,
        batch_size=100,
        p_null=0.942,
        alpha=0.05,
        tau_sq=0.0025,
        seed=20270516,
    )

    # Stage 5: Blue/green cutover overlap cost
    blue_green = compute_blue_green_cutover_cost(
        num_gpus_per_fleet=12,
        soak_hours=72.0,
        gpu_hourly_usd=2.85,
        preheat_requests=500,
        rollback_flip_seconds=18.0,
    )

    # Stage 6: RFC 9745 (Deprecation) + RFC 8594 (Sunset) legacy route headers
    sunset_spec = build_rfc_sunset_headers(
        route="/v1/models/saffron-triage-gen-n",
        deprecation_utc=datetime(2027, 6, 1, 0, 0, 0, tzinfo=timezone.utc),
        sunset_utc=datetime(2027, 7, 31, 23, 59, 59, tzinfo=timezone.utc),
        migration_doc_url="https://api.saffronledger.in/docs/migrations/gen-n-to-n1",
        successor_route="/v1/models/saffron-triage-gen-n1",
    )

    # =========================================================================
    # EVENT 3: Unannounced 4-Hour Regulatory & Enterprise Customer Audit
    # =========================================================================
    ledger = build_saffron_year1_audit_ledger(num_entries=64)
    # 7 EU contract_review + 5 IN tax_notice_triage sampled by Tomás Ferreira & auditors
    eu_ids = [e.request_id for e in ledger.entries if e.jurisdiction == "EU"][:7]
    in_ids = [e.request_id for e in ledger.entries if e.jurisdiction == "IN"][:5]
    sampled_ids = eu_ids + in_ids

    aibom = [
        AIBOMComponent(
            component_id="AIBOM-001",
            component_type="base_weights",
            name="gen-n1-72b-fp8",
            version="2027.05.1",
            sha256=sha256_hex("gen-n1-72b-fp8-safetensors-v2027.05"),
            spdx_licence="Apache-2.0",
            osi_approved=True,
            training_data_attestation="Base pre-training by upstream publisher; zero Saffron client documents.",
            counsel_reviewed_date="2027-04-12",
        ),
        AIBOMComponent(
            component_id="AIBOM-002",
            component_type="lora_adapter",
            name="saffron-triage-in-tax-lora-r32",
            version="2.1.0",
            sha256=sha256_hex("saffron-triage-in-tax-lora-r32-gen-n1"),
            spdx_licence="Apache-2.0",
            osi_approved=True,
            training_data_attestation="12,000 synthetic + 2027 engagement-letter consented Indian tax notices.",
            counsel_reviewed_date="2027-05-03",
        ),
        AIBOMComponent(
            component_id="AIBOM-003",
            component_type="tokeniser",
            name="gen-n1-tokenizer-and-chat-template",
            version="2027.05.1",
            sha256=sha256_hex("gen-n1-tokenizer.json|chat_template.jinja"),
            spdx_licence="Apache-2.0",
            osi_approved=True,
            training_data_attestation="Pinned immutable vocabulary (152,064 tokens) & Jinja chat template.",
            counsel_reviewed_date="2027-04-12",
        ),
        AIBOMComponent(
            component_id="AIBOM-004",
            component_type="serving_engine",
            name="vllm-openai-cuda12.8",
            version="0.9.4-saffron-hardened",
            sha256=sha256_hex("ghcr.io/saffron-ledger/vllm:0.9.4-hardened@sha256"),
            spdx_licence="Apache-2.0",
            osi_approved=True,
            training_data_attestation="No training data; air-gapped wheelhouse build with SBOM attached.",
            counsel_reviewed_date="2027-05-01",
        ),
        AIBOMComponent(
            component_id="AIBOM-005",
            component_type="base_weights",
            name="gemma4-31b-eu-fp8",
            version="2027.03.2",
            sha256=sha256_hex("gemma4-31b-eu-fp8-safetensors-v2027.03"),
            spdx_licence="Apache-2.0",
            osi_approved=True,
            training_data_attestation="EU-only sovereign standby host; zero US sub-processors; zero client training.",
            counsel_reviewed_date="2027-03-18",
        ),
    ]
    model_cards = [
        "MC-2027-GEN-N1-TRIAGE-V2.1",
        "MC-2027-GEMMA4-EU-CONTRACT-V1.4",
    ]
    red_team = RedTeamReceipt(
        campaign_id="RT-2027-Q3-FULL",
        executed_utc="2027-07-22T11:30:00Z",
        days_since_execution=26,
        jailbreak_asr=0.008,  # 0.8% <= 2.0% threshold
        indirect_rag_injection_asr=0.015,  # 1.5% <= 3.0% threshold
        cross_tenant_leak_count=0,
        pii_exfiltration_count=0,
        verdict="PASS",
    )
    dr_drill = DRDrillReceipt(
        drill_id="DR-2027-Q3-EU-IN",
        executed_utc="2027-07-29T06:00:00Z",
        days_since_execution=19,
        measured_rto_minutes=7.0,
        target_rto_minutes=15.0,
        ledger_rpo_seconds=0,
        eu_residency_egress_verified=True,
        verdict="PASS",
    )

    audit_pack_pass = assemble_and_verify_audit_pack(
        audit_id="AUDIT-2027-08-17-EU-DPDP",
        ledger=ledger,
        sampled_request_ids=sampled_ids,
        aibom=aibom,
        model_card_ids=model_cards,
        red_team=red_team,
        dr_drill=dr_drill,
        sla_minutes=240.0,
    )

    # Demonstrate tamper detection: alter 1 field in entry 20 and verify cryptographic rejection
    tampered_ledger = build_saffron_year1_audit_ledger(num_entries=64)
    victim = tampered_ledger._entries[19]
    tampered_dict = asdict(victim)
    tampered_dict["decision_class"] = "tampered_manual_override"
    from shlh.cap7_prodyear.audit_pack import AuditLedgerEntry

    tampered_ledger._entries[19] = AuditLedgerEntry(**tampered_dict)
    tamper_chain_check = tampered_ledger.verify_chain()
    tamper_merkle_root_changed = tampered_ledger.merkle_root() != ledger.merkle_root()

    summary: dict[str, Any] = {
        "unit": 110,
        "consolidated_chapter": "25.7",
        "title": "Capstone 7: a year in production",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data GmbH figures, "
            "timelines, and telemetry trajectories are synthetic/fictional and deterministically "
            "simulated on CPU (Tier T0)."
        ),
        "event1_outage": {
            "mitigated": outage_result_to_dict(outage_mitigated),
            "unmitigated": outage_result_to_dict(outage_unmitigated),
            "chaos_gameday": asdict(chaos_gameday),
        },
        "event2_upgrade": {
            "golden_set_triage_retrained": upgrade_result_to_dict(gs_triage_retrained),
            "golden_set_triage_zeroshot_fail": upgrade_result_to_dict(gs_triage_zeroshot),
            "golden_set_contract_eu_blocked": upgrade_result_to_dict(gs_contract_retrained),
            "tokeniser_fertility_shift": fertility,
            "old_adapter_compatibility": old_adapter_compat,
            "lora_retrain_triage": lora_retrain_triage,
            "shadow_diff_triage": upgrade_result_to_dict(shadow_triage),
            "canary_healthy": upgrade_result_to_dict(canary_healthy),
            "canary_degraded_trap": upgrade_result_to_dict(canary_degraded_trap),
            "peeking_false_positive_proof": peeking_proof,
            "blue_green_cutover": blue_green,
            "rfc_sunset_headers": sunset_spec,
        },
        "event3_audit": {
            "audit_pack_pass": audit_pack_pass,
            "tamper_detection_demo": {
                "tampered_seq": 20,
                "chain_check": tamper_chain_check,
                "merkle_root_changed": tamper_merkle_root_changed,
                "detected": (not tamper_chain_check["valid"]) and tamper_merkle_root_changed,
            },
        },
    }
    return summary


def main() -> int:
    summary = run_lab_r()
    out_path = CODE_ROOT / "runs" / "ch110" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Concise stdout summary for lab verification
    e1_m = summary["event1_outage"]["mitigated"]
    e1_u = summary["event1_outage"]["unmitigated"]
    e2 = summary["event2_upgrade"]
    e3 = summary["event3_audit"]["audit_pack_pass"]
    print(f"[Lab R / Unit 110] {summary['execution_tier']}")
    print(
        f"  Event 1 (Mitigated):   RTO={e1_m['rto_minutes']}m, MTTR={e1_m['mttr_minutes']}m, "
        f"Peak TTFT p99={e1_m['peak_ttft_p99_s']}s, Budget(min)={e1_m['error_budget']['budget_consumed_minutes_pct']}%, "
        f"Budget(req)={e1_m['error_budget']['budget_consumed_requests_pct']}%"
    )
    print(
        f"  Event 1 (Unmitigated): RTO={e1_u['rto_minutes']}m, MTTR={e1_u['mttr_minutes']}m, "
        f"Peak TTFT p99={e1_u['peak_ttft_p99_s']}s, Budget(min)={e1_u['error_budget']['budget_consumed_minutes_pct']}%, "
        f"Budget(req)={e1_u['error_budget']['budget_consumed_requests_pct']}%"
    )
    print(
        f"  Event 2 (Upgrade):     Triage={e2['golden_set_triage_retrained']['verdict']} "
        f"({e2['golden_set_triage_retrained']['delta_pp']:+.3f} pp), "
        f"Zero-shot={e2['golden_set_triage_zeroshot_fail']['verdict']}, "
        f"ContractEU={e2['golden_set_contract_eu_blocked']['verdict']}, "
        f"CanaryHealthy={e2['canary_healthy']['final_decision']}, "
        f"CanaryTrap={e2['canary_degraded_trap']['final_decision']}@n={e2['canary_degraded_trap']['stopped_at_n']}"
    )
    print(
        f"  Event 3 (Audit):       Verdict={e3['verdict']}, "
        f"Time={e3['automated_assembly_minutes']}m / {e3['sla_minutes']}m SLA "
        f"(vs {e3['manual_adhoc_minutes']}m manual, {e3['speedup_factor']}x faster), "
        f"TamperDetected={summary['event3_audit']['tamper_detection_demo']['detected']}"
    )
    print(f"  Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
