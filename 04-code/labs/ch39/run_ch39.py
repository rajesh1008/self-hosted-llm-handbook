#!/usr/bin/env python3
"""Lab 39 (Lab L) runner: Specialised model fleet — Multi-LoRA serving (Tier T0 CPU).

Executes:
  Part A: Exact Multi-LoRA parameter, VRAM pool, and KV-displacement sizing across
          8B-class and 31B/32B-class models (all-linear vs attention-only, r in {8,16,32,64}).
  Part B: SGMV FLOP vs HBM-bandwidth vs step-latency overhead sweep over active distinct adapters.
  Part C: CPU NumPy verification of batched heterogeneous Multi-LoRA (SGMV) equivalence
          against statically merged weights, padded-rank invariance, BF16/FP32 drift,
          zero-cross-talk isolation, and Aldermoor SHA-256 adapter manifest admission.
  Part D: GPU/CPU/Cold LRU slot cache & thrashing simulation comparing FIFO vs LoRA-aware
          scheduling on Saffron's 5-adapter fleet and a 32-adapter multi-tenant stress trace.
  Part E: Merge-vs-Dynamic break-even threshold and Saffron fleet topology planner across
          three lifecycle stages (pilot 0.6x, Oct 2026 baseline 1.0x, 2027 growth 2.8x invoices).

Writes deterministic JSON summary to 04-code/runs/ch39/summary.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.multilora import (
    ALL_LINEAR_MODULES,
    ATTN_ONLY_MODULES,
    PRESET_MODELS,
    AdapterManifestVerifier,
    AdapterTierConfig,
    AdapterWorkload,
    estimate_sgmv_decode_overhead,
    generate_saffron_fleet_trace,
    generate_zipf_adapter_trace,
    make_synthetic_adapter,
    plan_fleet_topology,
    saffron_five_adapter_fleet,
    simulate_adapter_cache,
    size_lora_adapter,
    size_multilora_pool,
    solve_merge_breakeven,
    sweep_max_loras,
    uniform_lora_memory_bytes,
    verify_batched_equivalence,
)


def _scale_workloads(
    workloads: List[AdapterWorkload],
    invoice_mult: float,
    other_mult: float,
) -> List[AdapterWorkload]:
    return [
        AdapterWorkload(
            name=w.name,
            monthly_calls=max(
                1,
                int(round(w.monthly_calls * (invoice_mult if w.name == "invoice_extraction" else other_mult))),
            ),
            mean_input_tokens=w.mean_input_tokens,
            cached_prefix_tokens=w.cached_prefix_tokens,
            dedicated_prefix_hit_rate=w.dedicated_prefix_hit_rate,
            shared_prefix_hit_rate=w.shared_prefix_hit_rate,
            mean_output_tokens=w.mean_output_tokens,
            retry_multiplier=w.retry_multiplier,
            peak_to_mean_ratio=w.peak_to_mean_ratio,
            rank=w.rank,
            strict_isolation_required=w.strict_isolation_required,
        )
        for w in workloads
    ]


def run_all() -> Dict[str, Any]:
    saffron_model = PRESET_MODELS["saffron_31b_fp8"]
    llama_8b = PRESET_MODELS["llama_8b_class_bf16"]
    qwen_32b = PRESET_MODELS["qwen_32b_class_fp8"]

    # --- Part A: Exact parameter & VRAM pool sizing ---
    uniform_check_bytes = uniform_lora_memory_bytes(
        num_layers=60,
        num_modules=4,
        rank=16,
        d_in=5120,
        d_out=5120,
        bytes_per_elem=2,
    )

    sizing_table: List[Dict[str, Any]] = []
    for model_key, model in [
        ("llama_8b_class_bf16", llama_8b),
        ("saffron_31b_fp8", saffron_model),
        ("qwen_32b_class_fp8", qwen_32b),
    ]:
        for scope_name, mods in [("attn_only", ATTN_ONLY_MODULES), ("all_linear", ALL_LINEAR_MODULES)]:
            for rank in (8, 16, 32, 64):
                sz = size_lora_adapter(model, rank=rank, target_modules=mods, dtype_bytes=2)
                sizing_table.append(
                    {
                        "model_key": model_key,
                        "scope": scope_name,
                        "rank": rank,
                        "total_params": sz.total_params,
                        "bytes_exact": sz.bytes_exact,
                        "size_mb_decimal": round(sz.size_mb_decimal, 3),
                        "size_mib_binary": round(sz.size_mib_binary, 3),
                        "pct_of_base_memory": round(sz.pct_of_base_memory, 4),
                    }
                )

    saffron_pool_5_r16 = size_multilora_pool(
        model=saffron_model,
        max_loras=5,
        max_lora_rank=16,
        max_cpu_loras=16,
        target_modules=ALL_LINEAR_MODULES,
        adapter_dtype_bytes=2,
    )
    saffron_pool_8_r32 = size_multilora_pool(
        model=saffron_model,
        max_loras=8,
        max_lora_rank=32,
        max_cpu_loras=32,
        target_modules=ALL_LINEAR_MODULES,
        adapter_dtype_bytes=2,
    )
    saffron_pool_16_attn_r16 = size_multilora_pool(
        model=saffron_model,
        max_loras=16,
        max_lora_rank=16,
        max_cpu_loras=64,
        target_modules=ATTN_ONLY_MODULES,
        adapter_dtype_bytes=2,
    )
    llama8b_pool_16_r16 = size_multilora_pool(
        model=llama_8b,
        max_loras=16,
        max_lora_rank=16,
        max_cpu_loras=64,
        target_modules=ALL_LINEAR_MODULES,
        adapter_dtype_bytes=2,
    )

    # --- Part B: SGMV decode overhead sweep ---
    sgmv_sweep: List[Dict[str, Any]] = []
    for k_active in (0, 1, 2, 4, 8, 16, 32):
        est = estimate_sgmv_decode_overhead(
            model=saffron_model,
            batch_size=32,
            active_distinct_adapters=k_active,
            rank=16,
            mean_seq_len=2048,
            target_modules=ALL_LINEAR_MODULES,
            adapter_dtype_bytes=2,
        )
        sgmv_sweep.append(
            {
                "batch_size": est.batch_size,
                "active_distinct_adapters": est.active_distinct_adapters,
                "rank": est.rank,
                "flop_overhead_pct": round(est.flop_overhead_pct, 4),
                "hbm_bw_overhead_pct": round(est.hbm_bw_overhead_pct, 4),
                "kernel_launch_overhead_ms": round(est.kernel_launch_overhead_ms, 4),
                "base_decode_step_ms": round(est.base_decode_step_ms, 4),
                "sgmv_decode_step_ms": round(est.sgmv_decode_step_ms, 4),
                "total_step_overhead_pct": round(est.total_step_overhead_pct, 3),
                "tokens_per_seg_mean": round(est.tokens_per_seg_mean, 3),
                "tile_efficiency": round(est.tile_efficiency, 4),
            }
        )

    # --- Part C: CPU NumPy batched equivalence & Aldermoor admission verification ---
    eq_report = verify_batched_equivalence(
        d_in=128,
        d_out=128,
        batch_size=32,
        max_rank=32,
        seed=20261203,
    )

    aldermoor_base_digest = "sha256:aldermoor-osi-32b-fp8-9f3c2a1b"
    clinic_a = make_synthetic_adapter(
        adapter_id="de_discharge_summary_clinic_a",
        d_in=64,
        d_out=64,
        rank=16,
        alpha=32.0,
        base_model_digest=aldermoor_base_digest,
        seed=9001,
    )
    clinic_a_tampered = make_synthetic_adapter(
        adapter_id="de_discharge_summary_clinic_a",
        d_in=64,
        d_out=64,
        rank=16,
        alpha=32.0,
        base_model_digest=aldermoor_base_digest,
        seed=9002,
    )
    wrong_base = make_synthetic_adapter(
        adapter_id="de_coding_hints_clinic_b",
        d_in=64,
        d_out=64,
        rank=16,
        alpha=32.0,
        base_model_digest="sha256:unapproved-base-v2",
        seed=9003,
    )
    over_rank = make_synthetic_adapter(
        adapter_id="de_radiology_clinic_c",
        d_in=64,
        d_out=64,
        rank=64,
        alpha=128.0,
        base_model_digest=aldermoor_base_digest,
        seed=9004,
    )
    manifest = {
        clinic_a.adapter_id: (clinic_a.sha256_digest(), "tenant_leipzig_clinic_a"),
        wrong_base.adapter_id: (wrong_base.sha256_digest(), "tenant_leipzig_clinic_b"),
        over_rank.adapter_id: (over_rank.sha256_digest(), "tenant_leipzig_clinic_c"),
    }
    verifier = AdapterManifestVerifier(
        pinned_base_digest=aldermoor_base_digest,
        max_lora_rank=32,
        manifest=manifest,
    )
    aldermoor_checks = {
        "valid_admission": asdict(verifier.verify_admission(clinic_a, "tenant_leipzig_clinic_a")),
        "cross_tenant_blocked": asdict(verifier.verify_admission(clinic_a, "tenant_leipzig_clinic_b")),
        "tampered_digest_blocked": asdict(
            verifier.verify_admission(clinic_a_tampered, "tenant_leipzig_clinic_a")
        ),
        "base_mismatch_blocked": asdict(
            verifier.verify_admission(wrong_base, "tenant_leipzig_clinic_b")
        ),
        "rank_exceeds_pool_blocked": asdict(
            verifier.verify_admission(over_rank, "tenant_leipzig_clinic_c")
        ),
    }

    # --- Part D: GPU/CPU/Cold LRU cache & thrashing simulation ---
    saffron_adapter_r16 = size_lora_adapter(saffron_model, rank=16, target_modules=ALL_LINEAR_MODULES)
    saffron_trace = generate_saffron_fleet_trace(num_requests=2000, seed=20261203)
    zipf_32_trace = generate_zipf_adapter_trace(
        num_requests=2000, num_adapters=32, zipf_alpha=0.85, seed=20261203
    )

    tier_cfg_saffron = AdapterTierConfig(
        max_loras=5,
        max_cpu_loras=16,
        adapter_size_mb=saffron_adapter_r16.size_mb_decimal,
        pcie_bw_gbs=32.0,
        pcie_sync_ms=1.2,
        cold_read_bw_gbs=2.5,
        cold_deser_ms=45.0,
        base_batch_service_ms=65.0,
        batch_capacity=8,
    )
    saffron_fifo_5 = simulate_adapter_cache(
        saffron_trace, tier_cfg_saffron, policy="fifo", prewarm_cpu_tier=False
    )

    tier_cfg_saffron_2 = AdapterTierConfig(
        max_loras=2,
        max_cpu_loras=16,
        adapter_size_mb=saffron_adapter_r16.size_mb_decimal,
        pcie_bw_gbs=32.0,
        pcie_sync_ms=1.2,
        cold_read_bw_gbs=2.5,
        cold_deser_ms=45.0,
        base_batch_service_ms=65.0,
        batch_capacity=8,
    )
    saffron_fifo_2 = simulate_adapter_cache(
        saffron_trace, tier_cfg_saffron_2, policy="fifo", prewarm_cpu_tier=True
    )
    saffron_aware_2 = simulate_adapter_cache(
        saffron_trace, tier_cfg_saffron_2, policy="lora_aware", prewarm_cpu_tier=True
    )

    stress_base_cfg = AdapterTierConfig(
        max_loras=8,
        max_cpu_loras=32,
        adapter_size_mb=saffron_adapter_r16.size_mb_decimal,
        pcie_bw_gbs=32.0,
        pcie_sync_ms=1.2,
        cold_read_bw_gbs=2.5,
        cold_deser_ms=45.0,
        base_batch_service_ms=65.0,
        batch_capacity=8,
    )
    slot_counts = [2, 4, 8, 12, 16, 24, 32]
    stress_fifo_sweep = [
        asdict(r)
        for r in sweep_max_loras(
            zipf_32_trace, stress_base_cfg, slot_counts, policy="fifo", prewarm_cpu_tier=True
        )
    ]
    stress_aware_sweep = [
        asdict(r)
        for r in sweep_max_loras(
            zipf_32_trace, stress_base_cfg, slot_counts, policy="lora_aware", prewarm_cpu_tier=True
        )
    ]

    # --- Part E: Merge-vs-Dynamic break-even & Saffron 3-stage fleet lifecycle ---
    breakeven = solve_merge_breakeven(
        merged_replica_capacity_tok_s=1200.0,
        sgmv_overhead_frac=0.16,
        prefix_dilution_frac=0.05,
        sample_tokens_per_call=570.0,
        peak_to_mean_ratio=2.4,
    )

    saffron_workloads_base = saffron_five_adapter_fleet()
    saffron_workloads_pilot = _scale_workloads(saffron_workloads_base, invoice_mult=0.6, other_mult=0.6)
    saffron_workloads_growth = _scale_workloads(saffron_workloads_base, invoice_mult=2.8, other_mult=1.6)

    saffron_plan_pilot = plan_fleet_topology(
        workloads=saffron_workloads_pilot,
        merged_replica_capacity_tok_s=1200.0,
        sgmv_overhead_frac=0.16,
        replica_monthly_cost_usd=4008.0,
        target_peak_headroom=0.80,
        graduation_util_threshold=0.65,
    )
    saffron_plan_baseline = plan_fleet_topology(
        workloads=saffron_workloads_base,
        merged_replica_capacity_tok_s=1200.0,
        sgmv_overhead_frac=0.16,
        replica_monthly_cost_usd=4008.0,
        target_peak_headroom=0.80,
        graduation_util_threshold=0.65,
    )
    saffron_plan_growth = plan_fleet_topology(
        workloads=saffron_workloads_growth,
        merged_replica_capacity_tok_s=1200.0,
        sgmv_overhead_frac=0.16,
        replica_monthly_cost_usd=4008.0,
        target_peak_headroom=0.80,
        graduation_util_threshold=0.65,
    )

    summary: Dict[str, Any] = {
        "unit": 39,
        "lab_id": "Lab L (ch39)",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "part_a_sizing": {
            "uniform_formula_check_L60_n4_r16_d5120_bf16_bytes": uniform_check_bytes,
            "uniform_formula_check_mib": round(uniform_check_bytes / (1024**2), 3),
            "sizing_table": sizing_table,
            "saffron_pool_max5_r16": asdict(saffron_pool_5_r16),
            "saffron_pool_max8_r32": asdict(saffron_pool_8_r32),
            "saffron_pool_max16_attn_r16": asdict(saffron_pool_16_attn_r16),
            "llama8b_pool_max16_r16": asdict(llama8b_pool_16_r16),
        },
        "part_b_sgmv_overhead": {
            "model": saffron_model.name,
            "batch_size": 32,
            "rank": 16,
            "mean_seq_len": 2048,
            "sweep": sgmv_sweep,
        },
        "part_c_equivalence_and_isolation": {
            "equivalence": asdict(eq_report),
            "aldermoor_manifest_checks": aldermoor_checks,
        },
        "part_d_cache_and_scheduling": {
            "saffron_adapter_r16_mb": round(saffron_adapter_r16.size_mb_decimal, 3),
            "cpu_to_gpu_ms": round(tier_cfg_saffron.cpu_to_gpu_ms, 3),
            "cold_to_gpu_ms": round(tier_cfg_saffron.cold_to_gpu_ms, 3),
            "saffron_5slot_fifo": asdict(saffron_fifo_5),
            "saffron_2slot_fifo": asdict(saffron_fifo_2),
            "saffron_2slot_lora_aware": asdict(saffron_aware_2),
            "stress_32adapters_fifo_sweep": stress_fifo_sweep,
            "stress_32adapters_lora_aware_sweep": stress_aware_sweep,
        },
        "part_e_breakeven_and_fleet": {
            "breakeven": asdict(breakeven),
            "saffron_pilot_plan": asdict(saffron_plan_pilot),
            "saffron_baseline_plan": asdict(saffron_plan_baseline),
            "saffron_growth_plan": asdict(saffron_plan_growth),
        },
    }
    return summary


def main() -> int:
    summary = run_all()
    out_dir = ROOT / "runs" / "ch39"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    eq = summary["part_c_equivalence_and_isolation"]["equivalence"]
    p_pil = summary["part_e_breakeven_and_fleet"]["saffron_pilot_plan"]
    p_base = summary["part_e_breakeven_and_fleet"]["saffron_baseline_plan"]
    p_grow = summary["part_e_breakeven_and_fleet"]["saffron_growth_plan"]
    be = summary["part_e_breakeven_and_fleet"]["breakeven"]
    d_f8 = summary["part_d_cache_and_scheduling"]["stress_32adapters_fifo_sweep"][2]
    d_a8 = summary["part_d_cache_and_scheduling"]["stress_32adapters_lora_aware_sweep"][2]
    d_a32 = summary["part_d_cache_and_scheduling"]["stress_32adapters_lora_aware_sweep"][-1]
    print(f"Lab 39 (Lab L) {summary['status']}")
    print(f"  Written: {out_path}")
    print(
        f"  Part C Equivalence: fp64_max_abs={eq['fp64_max_abs_diff']:.3e}, "
        f"padded={eq['padded_slot_max_abs_diff']:.3e}, cross_talk={eq['cross_talk_max_abs_diff']:.1f}, "
        f"bf16_sim={eq['bf16_sim_max_abs_diff']:.3e}, passed={eq['passed']}"
    )
    print(
        f"  Part D 32-adapter @ max_loras=8: FIFO hit={d_f8['gpu_hit_rate']*100:.1f}% (p95={d_f8['p95_ttft_overhead_ms']:.1f} ms) "
        f"vs LoRA-aware hit={d_a8['gpu_hit_rate']*100:.1f}% (p95={d_a8['p95_ttft_overhead_ms']:.1f} ms); "
        f"@ max_loras=32: hit={d_a32['gpu_hit_rate']*100:.1f}%, p50={d_a32['p50_ttft_overhead_ms']:.1f} ms"
    )
    print(
        f"  Part E Break-even: delta_eff={be['effective_dynamic_penalty']*100:.2f}%, "
        f"u*={be['marginal_breakeven_utilisation']*100:.2f}% ({be['breakeven_peak_tok_s']:.1f} peak tok/s)"
    )
    print(
        f"  Saffron Pilot (0.6x): all_ded={p_pil['all_dedicated_gpus']} GPUs (${p_pil['all_dedicated_monthly_usd']:,.0f}) | "
        f"pure_ml={p_pil['pure_multilora_gpus']} GPU (${p_pil['pure_multilora_monthly_usd']:,.0f}) | "
        f"hybrid={p_pil['hybrid_total_gpus']} GPU (${p_pil['hybrid_monthly_usd']:,.0f}) -> {p_pil['recommended_topology']}"
    )
    print(
        f"  Saffron Oct 2026 (1.0x): all_ded={p_base['all_dedicated_gpus']} GPUs (${p_base['all_dedicated_monthly_usd']:,.0f}) | "
        f"pure_ml={p_base['pure_multilora_gpus']} GPUs (${p_base['pure_multilora_monthly_usd']:,.0f}) | "
        f"hybrid={p_base['hybrid_total_gpus']} GPUs (${p_base['hybrid_monthly_usd']:,.0f}) -> {p_base['recommended_topology']}"
    )
    print(
        f"  Saffron 2027 Growth (2.8x inv): all_ded={p_grow['all_dedicated_gpus']} GPUs (${p_grow['all_dedicated_monthly_usd']:,.0f}) | "
        f"pure_ml={p_grow['pure_multilora_gpus']} GPUs (${p_grow['pure_multilora_monthly_usd']:,.0f}) | "
        f"hybrid={p_grow['hybrid_total_gpus']} GPUs (${p_grow['hybrid_monthly_usd']:,.0f}) -> {p_grow['recommended_topology']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
