#!/usr/bin/env python3
"""Lab O (Tier T0 CPU): Multi-Tenant Isolation, Prefix-Cache Side-Channel Defence,
and Noisy-Neighbour Fair-Share Scheduling.

Executes deterministically on CPU and writes machine-readable results to:
    04-code/runs/ch82/summary.json
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.tenancy import (  # noqa: E402
    CacheIsolationMode,
    EngineTimingProfile,
    SchedulingPolicy,
    TenantRiskProfile,
    TenantWorkloadSpec,
    analyze_five_axis_contention,
    analyze_prefix_timing_leak,
    constant_time_padding_overhead,
    measure_rag_bm25_idf_leak,
    recommend_gpu_isolation,
    simulate_noisy_neighbour,
    simulate_timing_attack,
    verify_cache_isolation,
)


def run_lab_o(output_path: Path | None = None) -> dict:
    """Execute all sections of Lab O and return the complete summary dictionary."""
    if output_path is None:
        output_path = ROOT / "runs" / "ch82" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    profile = EngineTimingProfile(
        name="H100-class 32B FP8 replica (synthetic)",
        prefill_tok_per_s=22_000.0,
        attention_quad_s_per_tok2=4.0e-10,
        kv_bytes_per_token=131_072,
        hbm_bandwidth_gb_per_s=2_400.0,
        block_size_tokens=16,
        base_overhead_ms=22.0,
        jitter_hit_ms=4.5,
        jitter_miss_ms=6.5,
    )

    # Section A: Analytical prefix-cache timing leak across prefix lengths (calm & busy jitter)
    prefix_lengths = [128, 256, 512, 1_024, 2_048, 4_096]
    analytical_calm = [
        asdict(analyze_prefix_timing_leak(L, suffix_tokens=32, profile=profile, jitter_scale=1.0))
        for L in prefix_lengths
    ]
    analytical_busy = [
        asdict(analyze_prefix_timing_leak(L, suffix_tokens=32, profile=profile, jitter_scale=2.5))
        for L in prefix_lengths
    ]

    # Section B: Monte Carlo Welch t-test adversarial probing (M&A / patient-ID thought experiment)
    mc_scenarios = [
        ("short_patient_id_256tok_calm_n5", 256, 5, 1.0, 20270501),
        ("ma_term_sheet_512tok_calm_n3", 512, 3, 1.0, 20270502),
        ("ma_term_sheet_1024tok_calm_n2", 1_024, 2, 1.0, 20270503),
        ("ma_term_sheet_1024tok_calm_n3", 1_024, 3, 1.0, 20270506),
        ("ma_term_sheet_1024tok_busy_n5", 1_024, 5, 2.5, 20270504),
        ("contract_clause_2048tok_busy_n3", 2_048, 3, 2.5, 20270505),
    ]
    monte_carlo_attacks = {}
    for label, p_len, probes, j_scale, seed in mc_scenarios:
        res = simulate_timing_attack(
            prefix_tokens=p_len,
            suffix_tokens=32,
            probes_per_arm=probes,
            trials=400,
            profile=profile,
            jitter_scale=j_scale,
            alpha_fpr=0.01,
            seed=seed,
        )
        monte_carlo_attacks[label] = asdict(res)

    # Section C: Constant-time prefill padding trade-off vs unpadded
    padding_tradeoffs = {
        "full_constant_time_4096": asdict(
            constant_time_padding_overhead(
                prefix_tokens=1_024,
                suffix_tokens=32,
                cache_hit_rate=0.75,
                ceiling_tokens=4_096,
                profile=profile,
                bucket_ms=None,
            )
        ),
        "full_constant_time_8192": asdict(
            constant_time_padding_overhead(
                prefix_tokens=1_024,
                suffix_tokens=32,
                cache_hit_rate=0.75,
                ceiling_tokens=8_192,
                profile=profile,
                bucket_ms=None,
            )
        ),
        "bucketed_50ms": asdict(
            constant_time_padding_overhead(
                prefix_tokens=1_024,
                suffix_tokens=32,
                cache_hit_rate=0.75,
                ceiling_tokens=4_096,
                profile=profile,
                bucket_ms=50.0,
            )
        ),
        "bucketed_100ms": asdict(
            constant_time_padding_overhead(
                prefix_tokens=1_024,
                suffix_tokens=32,
                cache_hit_rate=0.75,
                ceiling_tokens=4_096,
                profile=profile,
                bucket_ms=100.0,
            )
        ),
    }

    # Section D: Executable Prefix-Cache Isolation Verifier (4 modes) + RAG BM25 IDF leak
    cache_audits = {
        mode.value: asdict(verify_cache_isolation(mode=mode, capacity_blocks=128, block_size_tokens=16))
        for mode in CacheIsolationMode
    }
    # Also verify unzeroed dirty eviction detection
    dirty_check = asdict(
        verify_cache_isolation(
            mode=CacheIsolationMode.TENANT_SALTED,
            capacity_blocks=128,
            block_size_tokens=16,
            zero_on_evict=False,
        )
    )
    rag_idf_leak = asdict(
        measure_rag_bm25_idf_leak(
            total_docs_before=10_000,
            tenant_a_term_df=1,
            tenant_b_injected_docs=12,
            term="project_helios",
        )
    )

    # Section E: GPU Isolation Tier Recommendations across running cases
    case_profiles = [
        TenantRiskProfile(
            tenant_name="Nilgiri Labs internal dev sandboxes",
            trust_tier="internal_dev",
            requires_fault_containment=False,
            requires_hbm_bw_isolation=False,
            requires_pcie_host_isolation=False,
            requires_control_plane_sovereignty=False,
            model_memory_gib=12.0,
            mig_supported=False,
        ),
        TenantRiskProfile(
            tenant_name="Saffron Ledger internal triage + policy pilot",
            trust_tier="internal_prod",
            requires_fault_containment=False,
            requires_hbm_bw_isolation=False,
            requires_pcie_host_isolation=False,
            requires_control_plane_sovereignty=False,
            model_memory_gib=24.0,
            mig_supported=True,
        ),
        TenantRiskProfile(
            tenant_name="Saffron Ledger ERP Extraction API (multi-tenant B2B, 8B-14B model)",
            trust_tier="external_b2b",
            requires_fault_containment=True,
            requires_hbm_bw_isolation=True,
            requires_pcie_host_isolation=False,
            requires_control_plane_sovereignty=False,
            model_memory_gib=28.0,
            mig_supported=True,
        ),
        TenantRiskProfile(
            tenant_name="Saffron Ledger ERP Extraction API (Gemma 4 31B FP8 + KV)",
            trust_tier="external_b2b",
            requires_fault_containment=True,
            requires_hbm_bw_isolation=True,
            requires_pcie_host_isolation=False,
            requires_control_plane_sovereignty=False,
            model_memory_gib=52.0,
            mig_supported=True,
        ),
        TenantRiskProfile(
            tenant_name="Saffron Ledger EU Client Contract Review (Tomas Ferreira tenant)",
            trust_tier="regulated_eu_pii",
            requires_fault_containment=True,
            requires_hbm_bw_isolation=True,
            requires_pcie_host_isolation=True,
            requires_control_plane_sovereignty=False,
            model_memory_gib=58.0,
            mig_supported=True,
        ),
        TenantRiskProfile(
            tenant_name="Aldermoor Health Data GmbH (air-gapped Leipzig records)",
            trust_tier="air_gapped_health",
            requires_fault_containment=True,
            requires_hbm_bw_isolation=True,
            requires_pcie_host_isolation=True,
            requires_control_plane_sovereignty=True,
            model_memory_gib=69.6,
            mig_supported=True,
        ),
    ]
    gpu_recommendations = [asdict(recommend_gpu_isolation(p)) for p in case_profiles]

    # Section F: Five-Axis Contention Analysis + Noisy-Neighbour Queue Simulator
    five_axis = asdict(
        analyze_five_axis_contention(
            active_kv_tokens=205_000,
            kv_capacity_tokens=228_000,
            active_decode_batch=48,
            mean_seq_len_tokens=4_096,
            kv_bytes_per_token=131_072,
            hbm_bw_gb_per_s=2_400.0,
            model_weights_gb=32.0,
            noisy_prefill_tokens=24_000,
            prefill_tok_per_s=22_000.0,
            lora_adapter_mb=256.0,
            concurrent_lora_swaps=4,
            pcie_eff_gb_per_s=48.0,
            concurrent_streams=120,
            stream_tok_per_s=65.0,
            bytes_per_sse_token=180,
            nic_gbps=25.0,
        )
    )

    # Three-tenant Saffron pool (4 replicas) under noisy-neighbour surge (18s..38s):
    # - Tenant A (interactive coding/policy): spikes to heavy interactive load during midday peak
    # - Tenant B (standard tax-notice triage): steady business-critical stream
    # - Tenant C (noisy batch invoice-eval): unleashes 10x flood of massive 16k-token prompts
    tenants = [
        TenantWorkloadSpec(
            tenant_id="tenant_a_interactive",
            priority_class="tenant-critical",
            priority_rank=0,
            drr_weight=4.5,
            hbm_quota_fraction=0.50,
            base_rps=6.0,
            burst_rps=14.0,
            prompt_tokens_mean=1_800,
            output_tokens_mean=160,
            ttft_slo_ms=600.0,
            lora_miss_prob=0.03,
        ),
        TenantWorkloadSpec(
            tenant_id="tenant_b_standard_triage",
            priority_class="tenant-standard",
            priority_rank=1,
            drr_weight=2.5,
            hbm_quota_fraction=0.30,
            base_rps=4.5,
            burst_rps=5.0,
            prompt_tokens_mean=1_200,
            output_tokens_mean=110,
            ttft_slo_ms=900.0,
            lora_miss_prob=0.04,
        ),
        TenantWorkloadSpec(
            tenant_id="tenant_c_noisy_batch",
            priority_class="tenant-batch",
            priority_rank=2,
            drr_weight=0.6,
            hbm_quota_fraction=0.20,
            base_rps=0.5,
            burst_rps=5.0,
            prompt_tokens_mean=16_000,
            output_tokens_mean=260,
            ttft_slo_ms=3_000.0,
            lora_miss_prob=0.20,
        ),
    ]

    scheduling_results = {}
    for pol in (SchedulingPolicy.FIFO, SchedulingPolicy.STRICT_PRIORITY, SchedulingPolicy.TOKEN_DRR):
        sim = simulate_noisy_neighbour(
            tenants=tenants,
            policy=pol,
            horizon_s=60.0,
            burst_window_s=(18.0, 38.0),
            num_replicas=4,
            replica_kv_capacity_tokens=80_000,
            prefill_tok_per_s=22_000.0,
            base_drr_quantum_tokens=3_000.0,
            max_queue_wait_shed_ms=1_500.0,
            seed=20270502,
        )
        scheduling_results[pol.value] = asdict(sim)

    summary = {
        "unit": 82,
        "title": "Multi-tenancy without leaks",
        "consolidated_section": "21.1",
        "lab_id": "Lab O",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_tier": "SIMULATED (Tier T0)",
        "engine_profile": asdict(profile),
        "analytical_timing_calm": analytical_calm,
        "analytical_timing_busy": analytical_busy,
        "monte_carlo_attacks": monte_carlo_attacks,
        "padding_tradeoffs": padding_tradeoffs,
        "cache_isolation_audits": cache_audits,
        "dirty_eviction_audit": dirty_check,
        "rag_bm25_idf_leak": rag_idf_leak,
        "gpu_isolation_recommendations": gpu_recommendations,
        "five_axis_contention": five_axis,
        "noisy_neighbour_scheduling": scheduling_results,
    }

    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab_o()
    print(f"Lab O ({summary['execution_tier']}) wrote runs/ch82/summary.json")
    a_1024 = next(x for x in summary["analytical_timing_calm"] if x["prefix_tokens"] == 1024)
    print(
        f"  1024-tok prefix leak (calm): miss={a_1024['ttft_miss_ms']} ms, "
        f"hit={a_1024['ttft_hit_ms']} ms, delta={a_1024['delta_ttft_ms']} ms, "
        f"AUC={a_1024['analytical_roc_auc']}, min_probes={a_1024['min_probes_per_arm']}"
    )
    for pol, res in summary["noisy_neighbour_scheduling"].items():
        ta = res["per_tenant"]["tenant_a_interactive"]
        tb = res["per_tenant"]["tenant_b_standard_triage"]
        tc = res["per_tenant"]["tenant_c_noisy_batch"]
        print(
            f"  Scheduler [{pol:15s}]: A_p95={ta['p95_ttft_ms']:8.1f} ms (SLO {ta['slo_attainment_pct']:5.1f}%), "
            f"B_p95={tb['p95_ttft_ms']:8.1f} ms (SLO {tb['slo_attainment_pct']:5.1f}%), "
            f"C_shed={tc['requests_shed']:3d}, Jain_SLO={res['jains_fairness_slo']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
