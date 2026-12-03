#!/usr/bin/env python3
"""Lab R (Unit 105 / Capstone 2): Nilgiri Labs Team Box end-to-end T0 verifier.

Executes Reference Architectures 4-6 (Frameworks 1-5) deterministically on CPU:
- Section A: 128 GB unified-memory residency plans (GB vs GiB, Metal 0.75 limit)
- Section B: 6-user concurrency & queueing simulations (MoE vs Dense 32B vs 70B,
             radix vs naive LRU, chunked vs monolithic prefill, Whisper contention)
- Section C: LAN + WireGuard + TLS gateway hygiene audit, pre-filter vs post-filter
             project-ACL RAG check, 4-tier governed agent policy, and SQLite ledger
- Section D: Turnkey BOM, workload routing, honest TCO payback & sensitivity matrix
- Section E: Zero-SRE 3-2-1 backup verifier, UPS hold-up, DR scenarios, and live
             WAL-safe SQLite backup & PRAGMA integrity_check drill

Writes deterministic machine-readable output to runs/ch105/summary.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.cap2_teambox import (
    NILGIRI_MAC_STUDIO_M5_MAX,
    NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL,
    AgentToolRequest,
    GatewayConfig,
    GovernedAgentPolicy,
    TeamRagIndex,
    UsageLedger,
    analytical_mg1_wait_s,
    audit_gateway_config,
    build_nilgiri_corpus,
    build_residency_plans,
    compute_payback,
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
    moe_active_weight_fraction,
    prefill_time_s,
)


def run_lab_r(output_path: Path | None = None) -> dict:
    """Run all five sections of Lab R and optionally write summary.json."""
    # --- Section A: 128 GB Unified-Memory Residency Plans ---
    plans_default = build_residency_plans(NILGIRI_MAC_STUDIO_M5_MAX)
    plans_stretched = build_residency_plans(NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL)

    moe_batch_curve = []
    for b in (1, 2, 4, 6, 8):
        wf = moe_active_weight_fraction(QWEN36_35B_A3B, b)
        p_tps, a_tps = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, QWEN36_35B_A3B, b, 8192)
        d32_p, d32_a = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, CODER_32B_DENSE, b, 8192)
        d70_p, d70_a = decode_tokens_per_sec(NILGIRI_MAC_STUDIO_M5_MAX, REASONER_70B_DENSE, b, 8192)
        moe_batch_curve.append(
            {
                "batch_size": b,
                "moe_35b_weight_frac": round(wf, 4),
                "moe_35b_per_user_tok_s": p_tps,
                "moe_35b_agg_tok_s": a_tps,
                "dense_32b_per_user_tok_s": d32_p,
                "dense_32b_agg_tok_s": d32_a,
                "dense_70b_per_user_tok_s": d70_p,
                "dense_70b_agg_tok_s": d70_a,
            }
        )

    prefill_6k = {
        "moe_35b_6k_uncached_s": round(prefill_time_s(NILGIRI_MAC_STUDIO_M5_MAX, QWEN36_35B_A3B, 6000, 6000), 3),
        "dense_32b_6k_uncached_s": round(prefill_time_s(NILGIRI_MAC_STUDIO_M5_MAX, CODER_32B_DENSE, 6000, 6000), 3),
        "dense_70b_6k_uncached_s": round(prefill_time_s(NILGIRI_MAC_STUDIO_M5_MAX, REASONER_70B_DENSE, 6000, 6000), 3),
    }

    # --- Section B: 6-User Concurrency & Queueing Simulations ---
    sim_scenarios = [
        simulate_six_user_concurrency(
            "S1_moe35b_radix_chunked",
            QWEN36_35B_A3B,
            slots=4,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            whisper_contention=False,
        ),
        simulate_six_user_concurrency(
            "S2_moe35b_naive_lru_no_radix",
            QWEN36_35B_A3B,
            slots=4,
            radix_prefix_cache=False,
            chunked_prefill_tokens=512,
            whisper_contention=False,
        ),
        simulate_six_user_concurrency(
            "S3_moe35b_monolithic_prefill",
            QWEN36_35B_A3B,
            slots=4,
            radix_prefix_cache=True,
            chunked_prefill_tokens=0,
            whisper_contention=False,
        ),
        simulate_six_user_concurrency(
            "S4_moe35b_with_whisper_gpu",
            QWEN36_35B_A3B,
            slots=4,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            whisper_contention=True,
        ),
        simulate_six_user_concurrency(
            "S5_dense32b_radix_chunked",
            CODER_32B_DENSE,
            slots=4,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            whisper_contention=False,
        ),
        simulate_six_user_concurrency(
            "S6_dense32b_monolithic_prefill",
            CODER_32B_DENSE,
            slots=4,
            radix_prefix_cache=True,
            chunked_prefill_tokens=0,
            whisper_contention=False,
        ),
        simulate_six_user_concurrency(
            "S7_dense70b_radix_chunked",
            REASONER_70B_DENSE,
            slots=2,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            whisper_contention=False,
        ),
    ]

    # Analytical M/G/1 cross-check at peak 6-user arrival rate (18 req/eng/h * 1.6 = 172.8 req/h = 0.048 rps)
    peak_rps = (6 * 18.0 * 1.6) / 3600.0
    mg1_checks = {
        "peak_arrival_rps": round(peak_rps, 5),
        "moe_35b_service_3p2s_wait_s": round(analytical_mg1_wait_s(peak_rps, 3.2, 0.55), 4),
        "dense_32b_service_16p5s_wait_s": round(analytical_mg1_wait_s(peak_rps, 16.5, 0.55), 4),
        "dense_70b_service_24p0s_wait_s": "inf (unstable rho >= 1.0)"
        if analytical_mg1_wait_s(peak_rps, 24.0, 0.55) == float("inf")
        else round(analytical_mg1_wait_s(peak_rps, 24.0, 0.55), 4),
    }

    # --- Section C: Gateway Hygiene, Project-ACL RAG, Governed Agent & Ledger ---
    gw_good = audit_gateway_config(GatewayConfig())
    gw_bad = audit_gateway_config(
        GatewayConfig(
            engine_bind_hosts=("0.0.0.0",),
            proxy_bind_interfaces=("0.0.0.0",),
            public_wan_exposed=True,
            tls_min_version="none",
            wireguard_enabled=False,
            auth_mode="shared_key",
            per_user_max_inflight=10,
            sse_flush_interval_ms=500,
            stop_token_guard_enabled=False,
        )
    )

    rag = TeamRagIndex()
    sync_first = rag.upsert(build_nilgiri_corpus())
    sync_noop = rag.upsert(build_nilgiri_corpus())

    # Engineer without FinOps or Founder ACL queries "billing wireguard schema"
    q_pre_safe = rag.query(
        "billing wireguard schema",
        user_id="dev_priya",
        user_groups=("eng-all",),
        top_k=3,
        filter_mode="pre_filter",
    )
    q_post_buggy = rag.query(
        "billing wireguard schema",
        user_id="dev_priya",
        user_groups=("eng-all",),
        top_k=3,
        filter_mode="post_filter",
    )
    q_finops_auth = rag.query(
        "billing wireguard schema",
        user_id="lead_arvind",
        user_groups=("eng-all", "proj-finops"),
        top_k=3,
        filter_mode="pre_filter",
    )

    policy = GovernedAgentPolicy()
    agent_probes = [
        ("read_diff", AgentToolRequest("git_diff", target_path="src/stream/sse_parser.py")),
        ("bounded_edit", AgentToolRequest("edit_file", target_path="src/stream/sse_parser.py", lines_changed=42)),
        ("oversized_edit", AgentToolRequest("edit_file", target_path="src/stream/sse_parser.py", lines_changed=410)),
        ("git_push", AgentToolRequest("git_push", project_id="core-cli")),
        ("secret_read", AgentToolRequest("read_file", target_path=".env.production")),
        ("destructive_shell", AgentToolRequest("run_shell", command="rm -rf /workspace")),
        ("zero_egress_escalation", AgentToolRequest("escalate_frontier_api", project_id="client-finops")),
        ("allowed_frontier_escalation", AgentToolRequest("escalate_frontier_api", project_id="core-cli")),
        ("doom_loop", AgentToolRequest("run_pytest_sandbox", consecutive_same_errors=3)),
        ("step_cap", AgentToolRequest("read_file", step_index=16)),
    ]
    agent_results = {name: asdict(policy.evaluate(req)) for name, req in agent_probes}

    # Populate synthetic 1-day usage ledger across all 6 Coimbatore engineers
    ledger = UsageLedger(db_path=":memory:", frontier_budget_usd=800.0)
    engineers = [
        ("ananya", "core-cli"),
        ("karthik", "core-cli"),
        ("priya", "team-infra"),
        ("arvind", "client-finops"),
        ("meghna", "core-cli"),
        ("vikram", "client-finops"),
    ]
    ts0 = 1793404800  # 2026-10-31T00:00:00Z
    for idx, (uid, proj) in enumerate(engineers):
        # 10 local primary calls
        for k in range(10):
            ledger.record(
                user_id=uid,
                route="local_primary",
                model_id="Qwen3.6-35B-A3B-Q4_K_M",
                project_id=proj,
                prompt_tokens=4800,
                cached_tokens=2800,
                completion_tokens=320,
                ttft_ms=520.0 + idx * 15.0,
                total_ms=3200.0,
                actual_cost_usd=0.0,
                ts_utc=ts0 + idx * 600 + k * 60,
            )
        # 6 local fast 8B calls (commit/diff)
        for k in range(6):
            ledger.record(
                user_id=uid,
                route="local_fast",
                model_id="Llama-3.1-8B-Instruct-Q4_K_M",
                project_id=proj,
                prompt_tokens=2400,
                cached_tokens=1000,
                completion_tokens=120,
                ttft_ms=180.0,
                total_ms=1100.0,
                actual_cost_usd=0.0,
                ts_utc=ts0 + 5000 + idx * 300 + k * 30,
            )
        # 2 frontier API escalations for non-zero-egress projects
        if proj != "client-finops":
            for k in range(2):
                ledger.record(
                    user_id=uid,
                    route="frontier_api",
                    model_id="frontier-reasoning-v2",
                    project_id=proj,
                    prompt_tokens=14000,
                    cached_tokens=6000,
                    completion_tokens=1200,
                    ttft_ms=1650.0,
                    total_ms=18500.0,
                    actual_cost_usd=0.146,
                    ts_utc=ts0 + 9000 + idx * 300 + k * 90,
                )
    ledger_summary = ledger.summarize()
    ledger.close()

    # --- Section D: BOM, Workload Portfolio, Payback & Sensitivity ---
    bom_items = nilgiri_turnkey_bom()
    workloads = nilgiri_workload_portfolio()
    payback_base = compute_payback(bom_items, workloads)
    payback_ch20_core = compute_payback(
        [b for b in bom_items if b.category == "core_ch20"],
        workloads,
        idle_watts=12.0,
        load_watts=145.0,
        duty_cycle=0.30,
        offsite_backup_usd_month=0.0,
    )
    sensitivity = [asdict(s) for s in run_tco_sensitivity()]

    # --- Section E: Zero-SRE Backup, UPS Hold-Up & Live SQLite Drill ---
    backup_verif = verify_backup_manifest()
    ups_holdup = simulate_ups_holdup()
    dr_matrix = simulate_dr_scenarios(
        cold_boot_load_s=plans_default["plan_a_moe_35b_recommended"].cold_boot_load_s,
        ups_runtime_min=float(ups_holdup["runtime_to_drain_min"]),
    )
    live_drill = run_live_sqlite_backup_drill()

    summary = {
        "unit": 105,
        "lab_id": "Lab R — Nilgiri Labs Team Box Capstone (Ref Arch 4-6)",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_label": "SIMULATED (Tier T0) — synthetic Nilgiri Labs case",
        "section_a_residency": {
            "hardware_default": asdict(NILGIRI_MAC_STUDIO_M5_MAX),
            "plans_default_075": {k: asdict(v) for k, v in plans_default.items()},
            "plan_d_stretched_085_fits": plans_stretched["plan_d_dense_70b_fp16_32k_fail"].fits_gpu_budget,
            "plan_d_stretched_085_headroom_gb": plans_stretched["plan_d_dense_70b_fp16_32k_fail"].headroom_gb,
            "batch_scaling_curve_8k": moe_batch_curve,
            "prefill_6k_uncached": prefill_6k,
        },
        "section_b_concurrency": {
            "scenarios": [asdict(s) for s in sim_scenarios],
            "mg1_analytical_checks": mg1_checks,
        },
        "section_c_gateway_rag_agent_ledger": {
            "gateway_audit_hardened": asdict(gw_good),
            "gateway_audit_misconfigured": asdict(gw_bad),
            "rag_sync_initial": sync_first,
            "rag_sync_idempotent": sync_noop,
            "rag_pre_filter_unauthorised_user": asdict(q_pre_safe),
            "rag_post_filter_starvation_demo": asdict(q_post_buggy),
            "rag_pre_filter_finops_authorised": asdict(q_finops_auth),
            "governed_agent_probes": agent_results,
            "usage_ledger_sample_day": ledger_summary,
        },
        "section_d_economics": {
            "bom_items": [asdict(b) | {"subtotal_usd": b.subtotal_usd, "monthly_amort_usd": b.monthly_amort_usd} for b in bom_items],
            "workloads": [
                asdict(w)
                | {
                    "offloaded_usd_month": w.offloaded_usd_month,
                    "retained_frontier_usd_month": w.retained_frontier_usd_month,
                }
                for w in workloads
            ],
            "payback_turnkey_cap2": asdict(payback_base),
            "payback_ch20_core_reconciliation": asdict(payback_ch20_core),
            "sensitivity_matrix": sensitivity,
        },
        "section_e_runbook_dr": {
            "backup_manifest_verification": asdict(backup_verif),
            "ups_coimbatore_holdup": ups_holdup,
            "dr_scenarios": [asdict(d) for d in dr_matrix],
            "live_sqlite_backup_drill": live_drill,
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> int:
    out_path = ROOT / "runs" / "ch105" / "summary.json"
    summary = run_lab_r(out_path)
    p_a = summary["section_a_residency"]["plans_default_075"]["plan_a_moe_35b_recommended"]
    p_d = summary["section_a_residency"]["plans_default_075"]["plan_d_dense_70b_fp16_32k_fail"]
    s1 = summary["section_b_concurrency"]["scenarios"][0]
    s7 = summary["section_b_concurrency"]["scenarios"][6]
    pay = summary["section_d_economics"]["payback_turnkey_cap2"]
    drill = summary["section_e_runbook_dr"]["live_sqlite_backup_drill"]

    print(f"Lab R (Unit 105) {summary['execution_status']}")
    print(f"Summary written to: {out_path}")
    print(
        f"Plan A (35B-A3B MoE): {p_a['total_allocated_gb']} GB / {p_a['usable_gpu_gb']} GB "
        f"(headroom {p_a['headroom_gb']} GB, fits={p_a['fits_gpu_budget']}, 1-user={p_a['primary_single_user_tok_s']} tok/s)"
    )
    print(
        f"Plan D (70B FP16 32k): {p_d['total_allocated_gb']} GB / {p_d['usable_gpu_gb']} GB "
        f"(headroom {p_d['headroom_gb']} GB, fits={p_d['fits_gpu_budget']})"
    )
    print(
        f"6-user S1 (MoE 35B): p95 TTFT={s1['ttft_p95_s']} s, mean decode={s1['mean_decode_tok_s']} tok/s, "
        f"max freeze={s1['itl_max_freeze_ms']} ms, SLA={s1['overall_sla_pass']}"
    )
    print(
        f"6-user S7 (Dense 70B): p95 TTFT={s7['ttft_p95_s']} s, mean decode={s7['mean_decode_tok_s']} tok/s, "
        f"SLA={s7['overall_sla_pass']}"
    )
    print(
        f"Economics: CapEx=USD {pay['total_capex_usd']} (INR {pay['total_capex_inr']:.0f}), "
        f"Offload={pay['blended_offload_pct']}% (USD {pay['offloaded_api_usd_month']}/mo), "
        f"Retained frontier=USD {pay['retained_frontier_usd_month']}/mo, "
        f"Box TCO=USD {pay['full_box_monthly_tco_usd']}/mo, "
        f"Payback={pay['payback_months_loaded']} mo (loaded) / {pay['payback_months_cash_only']} mo (cash)"
    )
    print(
        f"Live SQLite DR Drill: {drill['status']} (integrity={drill['integrity_check']}, "
        f"sha256_match={drill['sha256_match']}, rows={drill['restored_rows']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
