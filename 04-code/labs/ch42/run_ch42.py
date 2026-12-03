"""Tier T0 CPU lab runner for Unit 42 (Tuning against service-level objectives).

Executes deterministic experiments and analytical simulations:
  A. VRAM partition & coupled single-variable (OAT) flag ablations on H100 SXM FP8
  B. Tensor-parallelism crossover (TP=1 vs TP=2 vs TP=4 vs TP=8) for Saffron & Aldermoor
  C. Multi-profile Pareto search vs cargo-culted "blog default" across Saffron's 3 workloads
  D. Preemption-thrash & ITL-jitter telemetry diagnostics on four canonical failure modes
  E. Version-pinned YAML/CLI generation, Aldermoor single change-controlled profile,
     automated CI regression gate checks, and change-control diff classification

Writes deterministic machine-readable output to runs/ch42/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shlh.slotune import (
    ServerFlags,
    aldermoor_hardware_and_model,
    aldermoor_workload_and_slo,
    build_versioned_profile,
    check_regression_gate,
    compute_vram_partition,
    diagnose_telemetry,
    diff_profiles,
    evaluate_config,
    evaluate_tp_crossover,
    oat_sensitivity_sweep,
    render_profile_yaml,
    render_sglang_cli,
    render_vllm_cli,
    saffron_hardware_and_model,
    saffron_workloads_and_slos,
    search_pareto_profiles,
    snapshot_from_simulation,
)


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Run all Unit 42 Tier T0 experiments and optionally persist summary.json."""
    hw, model = saffron_hardware_and_model()
    workloads_slos = saffron_workloads_and_slos()
    ka_wl, ka_slo = workloads_slos["knowledge_assistant"]
    inv_wl, inv_slo = workloads_slos["invoice_extraction"]
    code_wl, code_slo = workloads_slos["coding_assistant"]

    # ------------------------------------------------------------------
    # Section A: VRAM partition & single-variable (OAT) coupled ablations
    # ------------------------------------------------------------------
    base_ka_flags = ServerFlags(
        gpu_memory_utilization=0.90,
        max_num_seqs=64,
        max_num_batched_tokens=512,
        enable_chunked_prefill=True,
        block_size=16,
        enable_prefix_caching=True,
        enforce_eager=False,
        cuda_graph_max_bs=64,
        kv_cache_dtype="bf16",
        speculative_enabled=False,
        tensor_parallel_size=1,
    )
    vram_bf16 = compute_vram_partition(hw, model, base_ka_flags)
    vram_fp8 = compute_vram_partition(
        hw, model, ServerFlags(**{**asdict(base_ka_flags), "kv_cache_dtype": "fp8"})
    )

    # A1: max_num_batched_tokens trade-off (TTFT vs ITL jitter) on knowledge_assistant
    batched_tokens_sweep = oat_sensitivity_sweep(
        hw, model, ka_wl, base_ka_flags, ka_slo,
        "max_num_batched_tokens", [512, 1024, 2048, 4096, 8192, 16384],
    )

    # A2: max_num_seqs preemption cliff on knowledge_assistant (high concurrency stress = 140)
    ka_stress_wl = type(ka_wl)(**{**asdict(ka_wl), "target_concurrency": 140})
    seqs_sweep_bf16 = oat_sensitivity_sweep(
        hw, model, ka_stress_wl,
        ServerFlags(**{**asdict(base_ka_flags), "kv_cache_dtype": "bf16", "cuda_graph_max_bs": 160}),
        ka_slo, "max_num_seqs", [32, 64, 80, 96, 112, 128, 140],
    )
    seqs_sweep_fp8 = oat_sensitivity_sweep(
        hw, model, ka_stress_wl,
        ServerFlags(**{**asdict(base_ka_flags), "kv_cache_dtype": "fp8", "cuda_graph_max_bs": 160}),
        ka_slo, "max_num_seqs", [32, 64, 80, 96, 112, 128, 140],
    )

    # A3: CUDA graph capture vs --enforce-eager on low-batch coding_assistant (B=8)
    code_low_wl = type(code_wl)(**{**asdict(code_wl), "target_concurrency": 8})
    base_code_flags = ServerFlags(
        gpu_memory_utilization=0.90,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        block_size=16,
        enable_prefix_caching=True,
        enforce_eager=False,
        cuda_graph_max_bs=32,
        kv_cache_dtype="fp8",
        speculative_enabled=False,
        tensor_parallel_size=1,
    )
    eager_ablation = oat_sensitivity_sweep(
        hw, model, code_low_wl, base_code_flags, code_slo, "enforce_eager", [False, True]
    )

    # A4: Block size fragmentation & alignment sweep on coding_assistant
    block_size_sweep = oat_sensitivity_sweep(
        hw, model, code_wl, base_code_flags, code_slo, "block_size", [8, 16, 32, 64]
    )

    # A5: Chunked prefill & prefix caching toggles on coding_assistant
    chunked_toggle = oat_sensitivity_sweep(
        hw, model, code_wl, base_code_flags, code_slo, "enable_chunked_prefill", [True, False]
    )
    apc_toggle = oat_sensitivity_sweep(
        hw, model, code_wl, base_code_flags, code_slo, "enable_prefix_caching", [True, False]
    )

    # ------------------------------------------------------------------
    # Section B: Tensor-parallelism crossover (8x H100 node)
    # ------------------------------------------------------------------
    # B1: Saffron 31B FP8 interactive knowledge_assistant across 8x H100 (total conc = 192)
    ka_cluster_wl = type(ka_wl)(**{**asdict(ka_wl), "target_concurrency": 192, "concurrent_sessions_retaining_prefix": 128})
    ka_cluster_slo = type(ka_slo)(**{**asdict(ka_slo), "min_goodput_tok_per_s": 8000.0})
    tp_saffron_ka = [
        asdict(r)
        for r in evaluate_tp_crossover(
            hw, model, ka_cluster_wl,
            ServerFlags(**{**asdict(base_ka_flags), "kv_cache_dtype": "fp8", "max_num_seqs": 96}),
            ka_cluster_slo, total_gpus=8, tp_candidates=(1, 2, 4, 8),
        )
    ]

    # B2: Saffron 31B FP8 saturated invoice_extraction batch across 8x H100 (total conc = 1536)
    inv_cluster_wl = type(inv_wl)(**{**asdict(inv_wl), "target_concurrency": 1536, "concurrent_sessions_retaining_prefix": 48})
    inv_cluster_slo = type(inv_slo)(**{**asdict(inv_slo), "min_goodput_tok_per_s": 14000.0})
    tp_saffron_inv = [
        asdict(r)
        for r in evaluate_tp_crossover(
            hw, model, inv_cluster_wl,
            ServerFlags(
                gpu_memory_utilization=0.92,
                max_num_seqs=192,
                max_num_batched_tokens=8192,
                enable_chunked_prefill=True,
                block_size=16,
                enable_prefix_caching=True,
                enforce_eager=False,
                cuda_graph_max_bs=192,
                kv_cache_dtype="fp8",
                speculative_enabled=False,
                tensor_parallel_size=1,
            ),
            inv_cluster_slo, total_gpus=8, tp_candidates=(1, 2, 4, 8),
        )
    ]

    # B2: Aldermoor 120B MXFP4 on air-gapped 8x H100 node (total conc = 96 records)
    ald_hw, ald_model = aldermoor_hardware_and_model()
    ald_wl_per_rep, ald_slo = aldermoor_workload_and_slo()
    ald_cluster_wl = type(ald_wl_per_rep)(
        **{**asdict(ald_wl_per_rep), "target_concurrency": 96, "concurrent_sessions_retaining_prefix": 48}
    )
    ald_cluster_slo = type(ald_slo)(**{**asdict(ald_slo), "min_goodput_tok_per_s": 2400.0})
    ald_base_flags = ServerFlags(
        gpu_memory_utilization=0.85,
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        block_size=16,
        enable_prefix_caching=True,
        enforce_eager=False,
        cuda_graph_max_bs=64,
        kv_cache_dtype="bf16",
        speculative_enabled=False,
        tensor_parallel_size=4,
    )
    tp_aldermoor = [
        asdict(r)
        for r in evaluate_tp_crossover(
            ald_hw, ald_model, ald_cluster_wl, ald_base_flags,
            ald_cluster_slo, total_gpus=8, tp_candidates=(1, 2, 4, 8),
        )
    ]

    # ------------------------------------------------------------------
    # Section C: Saffron 3-profile Pareto search vs cargo-cult "blog default"
    # ------------------------------------------------------------------
    # Cargo-culted single flag bundle copied from a generic blog post:
    # high gpu-memory-util=0.95 (violates 5 GB headroom), large max-num-batched-tokens=8192,
    # BF16 KV, chunked prefill off, prefix caching off, speculative off, max_num_seqs=128
    blog_default_flags = ServerFlags(
        gpu_memory_utilization=0.95,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=False,
        block_size=16,
        enable_prefix_caching=False,
        enforce_eager=False,
        cuda_graph_max_bs=64,
        kv_cache_dtype="bf16",
        speculative_enabled=False,
        tensor_parallel_size=1,
    )

    pareto_ka = search_pareto_profiles(
        hw, model, ka_wl, ka_slo,
        gpu_memory_utilizations=(0.88, 0.90, 0.92),
        max_num_seqs_grid=(32, 48, 64, 96),
        max_num_batched_tokens_grid=(512, 1024, 2048, 4096, 8192),
        kv_cache_dtypes=("bf16", "fp8"),
        speculative_options=(False, True),
        objective="max_goodput",
    )
    pareto_inv = search_pareto_profiles(
        hw, model, inv_wl, inv_slo,
        gpu_memory_utilizations=(0.90, 0.92, 0.94),
        max_num_seqs_grid=(64, 128, 192, 256),
        max_num_batched_tokens_grid=(1024, 2048, 4096, 8192, 16384),
        kv_cache_dtypes=("bf16", "fp8"),
        speculative_options=(False, True),
        objective="max_goodput",
    )
    pareto_code = search_pareto_profiles(
        hw, model, code_wl, code_slo,
        gpu_memory_utilizations=(0.88, 0.90, 0.92),
        max_num_seqs_grid=(16, 24, 32, 48),
        max_num_batched_tokens_grid=(512, 1024, 2048, 4096),
        kv_cache_dtypes=("bf16", "fp8"),
        speculative_options=(False, True),
        objective="max_goodput",
    )

    assert pareto_ka.recommended is not None
    assert pareto_inv.recommended is not None
    assert pareto_code.recommended is not None

    blog_ka = evaluate_config(hw, model, ka_wl, blog_default_flags, ka_slo)
    blog_inv = evaluate_config(hw, model, inv_wl, blog_default_flags, inv_slo)
    blog_code = evaluate_config(hw, model, code_wl, blog_default_flags, code_slo)

    def _uplift_summary(name: str, blog_res: Any, opt_res: Any, pareto: Any) -> dict[str, Any]:
        uplift_x = opt_res.goodput_output_tok_per_s / max(0.01, blog_res.goodput_output_tok_per_s)
        uplift_pct = (uplift_x - 1.0) * 100.0
        return {
            "workload": name,
            "grid_evaluated": pareto.total_evaluated,
            "feasible_count": pareto.feasible_count,
            "pareto_frontier_size": len(pareto.pareto_frontier),
            "blog_default": {
                "slo_pass": blog_res.slo_pass,
                "slo_violations": list(blog_res.slo_violations),
                "p95_ttft_ms": blog_res.p95_ttft_ms,
                "p95_itl_ms": blog_res.p95_itl_ms,
                "p99_itl_ms": blog_res.p99_itl_ms,
                "preemption_rate_per_1k": blog_res.preemption_rate_per_1k,
                "goodput_tok_per_s": blog_res.goodput_output_tok_per_s,
                "tok_per_s_per_usd_hr": blog_res.output_tok_per_s_per_usd_hr,
                "usd_per_million_out": blog_res.usd_per_million_output_tokens,
            },
            "tuned_profile": {
                "flags": opt_res.flags,
                "slo_pass": opt_res.slo_pass,
                "p95_ttft_ms": opt_res.p95_ttft_ms,
                "p50_itl_ms": opt_res.p50_itl_ms,
                "p95_itl_ms": opt_res.p95_itl_ms,
                "p99_itl_ms": opt_res.p99_itl_ms,
                "kv_utilisation": opt_res.kv_utilisation,
                "effective_prefix_hit_rate": opt_res.effective_prefix_hit_rate,
                "preemption_rate_per_1k": opt_res.preemption_rate_per_1k,
                "spec_effective_speedup": opt_res.spec_effective_speedup,
                "goodput_tok_per_s": opt_res.goodput_output_tok_per_s,
                "tok_per_s_per_usd_hr": opt_res.output_tok_per_s_per_usd_hr,
                "usd_per_million_out": opt_res.usd_per_million_output_tokens,
                "vram_headroom_gb": opt_res.vram["unreserved_headroom_gb"],
            },
            "goodput_uplift_x": round(uplift_x, 3),
            "goodput_uplift_pct": round(uplift_pct, 1),
            "pareto_points": [
                {
                    "p95_itl_ms": p.p95_itl_ms,
                    "p95_ttft_ms": p.p95_ttft_ms,
                    "goodput_tok_per_s": p.goodput_output_tok_per_s,
                    "tok_per_s_per_usd_hr": p.output_tok_per_s_per_usd_hr,
                    "max_num_seqs": p.flags["max_num_seqs"],
                    "max_num_batched_tokens": p.flags["max_num_batched_tokens"],
                    "kv_cache_dtype": p.flags["kv_cache_dtype"],
                    "speculative_enabled": p.flags["speculative_enabled"],
                }
                for p in pareto.pareto_frontier
            ],
        }

    saffron_profiles_summary = {
        "knowledge_assistant": _uplift_summary("knowledge_assistant", blog_ka, pareto_ka.recommended, pareto_ka),
        "invoice_extraction": _uplift_summary("invoice_extraction", blog_inv, pareto_inv.recommended, pareto_inv),
        "coding_assistant": _uplift_summary("coding_assistant", blog_code, pareto_code.recommended, pareto_code),
    }

    # ------------------------------------------------------------------
    # Section D: Telemetry Diagnostics on four canonical failure incidents
    # ------------------------------------------------------------------
    # Incident 1: Preemption thrash (BF16 KV at high concurrency 128 on knowledge_assistant)
    inc1_flags = ServerFlags(**{**asdict(base_ka_flags), "max_num_seqs": 128, "cuda_graph_max_bs": 128})
    inc1_sim = evaluate_config(hw, model, ka_stress_wl, inc1_flags, ka_slo)
    inc1_diag = diagnose_telemetry(
        snapshot_from_simulation("incident_preemption_thrash", inc1_sim, ka_stress_wl.prefix_hit_rate, ka_stress_wl.target_concurrency),
        ka_slo,
    )

    # Incident 2: Chunked-prefill ITL jitter spike (max_num_batched_tokens=8192 on knowledge_assistant)
    inc2_flags = ServerFlags(**{**asdict(base_ka_flags), "max_num_batched_tokens": 8192})
    inc2_sim = evaluate_config(hw, model, ka_wl, inc2_flags, ka_slo)
    inc2_diag = diagnose_telemetry(
        snapshot_from_simulation("incident_itl_jitter", inc2_sim, ka_wl.prefix_hit_rate, ka_wl.target_concurrency),
        ka_slo,
    )

    # Incident 3: Eager-mode CUDA graph bypass on coding_assistant
    inc3_flags = ServerFlags(**{**asdict(base_code_flags), "enforce_eager": True})
    inc3_sim = evaluate_config(hw, model, code_low_wl, inc3_flags, code_slo)
    inc3_diag = diagnose_telemetry(
        snapshot_from_simulation("incident_cuda_graph_bypass", inc3_sim, code_low_wl.prefix_hit_rate, code_low_wl.target_concurrency),
        code_slo,
    )

    # Incident 4: Speculative decoding left on during saturated invoice_extraction batch (B=192)
    inc4_flags = ServerFlags(
        gpu_memory_utilization=0.92,
        max_num_seqs=192,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        block_size=16,
        enable_prefix_caching=True,
        enforce_eager=False,
        cuda_graph_max_bs=192,
        kv_cache_dtype="fp8",
        speculative_enabled=True,
        speculative_k=5,
        tensor_parallel_size=1,
    )
    inc4_sim = evaluate_config(hw, model, inv_wl, inc4_flags, inv_slo)
    inc4_diag = diagnose_telemetry(
        snapshot_from_simulation("incident_spec_batch_overload", inc4_sim, inv_wl.prefix_hit_rate, inv_wl.target_concurrency),
        inv_slo,
    )

    diagnostics_summary = {
        "preemption_thrash": inc1_diag.to_dict(),
        "chunked_prefill_itl_jitter": inc2_diag.to_dict(),
        "cuda_graph_bypass": inc3_diag.to_dict(),
        "spec_batch_overload": inc4_diag.to_dict(),
    }

    # ------------------------------------------------------------------
    # Section E: Version-pinned profiles, Aldermoor single profile, CI gates & diffs
    # ------------------------------------------------------------------
    def _flags_from_dict(d: dict[str, Any]) -> ServerFlags:
        return ServerFlags(**d)

    prof_ka = build_versioned_profile(
        profile_id="saffron-knowledge-assistant",
        profile_version="1.0.0",
        engine="vllm",
        engine_version="0.8.5",
        model_id="saffron/gemma-4-31b-fp8",
        model_sha256="a4f8c9e21b7d034f56a12c8e90b34d56e78f9012a34b56c78d90e12f34a56b78",
        hw=hw,
        slo=ka_slo,
        flags=_flags_from_dict(pareto_ka.recommended.flags),
        sim=pareto_ka.recommended,
    )
    prof_inv = build_versioned_profile(
        profile_id="saffron-invoice-extraction",
        profile_version="1.0.0",
        engine="vllm",
        engine_version="0.8.5",
        model_id="saffron/gemma-4-31b-fp8",
        model_sha256="a4f8c9e21b7d034f56a12c8e90b34d56e78f9012a34b56c78d90e12f34a56b78",
        hw=hw,
        slo=inv_slo,
        flags=_flags_from_dict(pareto_inv.recommended.flags),
        sim=pareto_inv.recommended,
    )
    prof_code = build_versioned_profile(
        profile_id="saffron-coding-assistant",
        profile_version="1.0.0",
        engine="sglang",
        engine_version="0.4.6",
        model_id="saffron/gemma-4-31b-fp8",
        model_sha256="a4f8c9e21b7d034f56a12c8e90b34d56e78f9012a34b56c78d90e12f34a56b78",
        hw=hw,
        slo=code_slo,
        flags=_flags_from_dict(pareto_code.recommended.flags),
        sim=pareto_code.recommended,
    )

    # Aldermoor single change-controlled profile (2 replicas x TP=4, conservative headroom >= 10 GB)
    ald_sim = evaluate_config(ald_hw, ald_model, ald_wl_per_rep, ald_base_flags, ald_slo)
    prof_aldermoor = build_versioned_profile(
        profile_id="aldermoor-airgap-clinical-v1",
        profile_version="1.0.0",
        engine="vllm",
        engine_version="0.8.5-airgap-signed",
        model_id="/mnt/airgap-mirror/gpt-oss-120b-mxfp4",
        model_sha256="9b2e4c71d0f3a8e5c1b6d9f2a4e7c0b3d6f9a2e5c8b1d4f7a0e3c6b9d2f5a8e1",
        hw=ald_hw,
        slo=ald_slo,
        flags=ald_base_flags,
        sim=ald_sim,
        regression_tolerances={
            "max_p95_ttft_regression_pct": 5.0,
            "max_p95_itl_regression_pct": 5.0,
            "max_goodput_drop_pct": 3.0,
        },
    )

    # CI Regression Gate demonstration:
    # 1. Healthy canary (+2% latency drift, -1% goodput) -> PASS
    ka_base = prof_ka.expected_baseline
    healthy_canary_metrics = {
        "p95_ttft_ms": round(ka_base["p95_ttft_ms"] * 1.02, 2),
        "p95_itl_ms": round(ka_base["p95_itl_ms"] * 1.02, 3),
        "p99_itl_ms": round(ka_base["p99_itl_ms"] * 1.03, 3),
        "preemption_rate_per_1k": ka_base["preemption_rate_per_1k"],
        "goodput_output_tok_per_s": round(ka_base["goodput_output_tok_per_s"] * 0.99, 2),
    }
    gate_pass = check_regression_gate(prof_ka, healthy_canary_metrics)

    # 2. Regressed candidate (someone bumped max_num_batched_tokens to 8192 in PR) -> FAIL
    regressed_flags = ServerFlags(**{**prof_ka.flags, "max_num_batched_tokens": 8192})
    regressed_sim = evaluate_config(hw, model, ka_wl, regressed_flags, ka_slo)
    regressed_metrics = {
        "p95_ttft_ms": regressed_sim.p95_ttft_ms,
        "p95_itl_ms": regressed_sim.p95_itl_ms,
        "p99_itl_ms": regressed_sim.p99_itl_ms,
        "preemption_rate_per_1k": regressed_sim.preemption_rate_per_1k,
        "goodput_output_tok_per_s": regressed_sim.goodput_output_tok_per_s,
    }
    gate_fail = check_regression_gate(prof_ka, regressed_metrics)

    # Change-control profile diff: proposing FP8 KV + larger batch on Aldermoor
    ald_proposed_flags = ServerFlags(**{**asdict(ald_base_flags), "kv_cache_dtype": "fp8", "max_num_batched_tokens": 4096})
    ald_proposed_sim = evaluate_config(ald_hw, ald_model, ald_wl_per_rep, ald_proposed_flags, ald_slo)
    prof_aldermoor_v2 = build_versioned_profile(
        profile_id="aldermoor-airgap-clinical-v1",
        profile_version="1.1.0-rc1",
        engine="vllm",
        engine_version="0.8.5-airgap-signed",
        model_id="/mnt/airgap-mirror/gpt-oss-120b-mxfp4",
        model_sha256=prof_aldermoor.model_sha256,
        hw=ald_hw,
        slo=ald_slo,
        flags=ald_proposed_flags,
        sim=ald_proposed_sim,
    )
    aldermoor_diff = diff_profiles(prof_aldermoor, prof_aldermoor_v2)

    summary: dict[str, Any] = {
        "unit": 42,
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "hardware_model_basis": "SIMULATED (Tier T0)",
        "hardware_specs": {
            "saffron_h100": {
                **asdict(hw),
                "vram_gib": round(hw.vram_gib, 3),
                "effective_tflops": round(hw.effective_tflops, 2),
                "effective_bw_gbs": round(hw.effective_bw_gbs, 2),
                "ridge_point_flop_per_byte": round(hw.ridge_point_flop_per_byte, 2),
            },
            "saffron_model": {
                **asdict(model),
                "weights_gib": round(model.weights_gib, 3),
            },
            "aldermoor_model": {
                **asdict(ald_model),
                "weights_gib": round(ald_model.weights_gib, 3),
            },
        },
        "section_a_ablations": {
            "vram_partition_bf16": {**asdict(vram_bf16), "kv_pool_per_gpu_gib": round(vram_bf16.kv_pool_per_gpu_gib, 3)},
            "vram_partition_fp8": {**asdict(vram_fp8), "kv_pool_per_gpu_gib": round(vram_fp8.kv_pool_per_gpu_gib, 3)},
            "batched_tokens_sweep": batched_tokens_sweep,
            "seqs_sweep_bf16": seqs_sweep_bf16,
            "seqs_sweep_fp8": seqs_sweep_fp8,
            "eager_ablation": eager_ablation,
            "block_size_sweep": block_size_sweep,
            "chunked_prefill_toggle": chunked_toggle,
            "prefix_caching_toggle": apc_toggle,
        },
        "section_b_tp_crossover": {
            "saffron_31b_interactive_8gpu": tp_saffron_ka,
            "saffron_31b_batch_8gpu": tp_saffron_inv,
            "aldermoor_120b_8gpu": tp_aldermoor,
        },
        "section_c_saffron_pareto": saffron_profiles_summary,
        "section_d_diagnostics": diagnostics_summary,
        "section_e_profiles_and_gates": {
            "saffron_knowledge_assistant": {
                "fingerprint": prof_ka.fingerprint,
                "vllm_cli": render_vllm_cli(prof_ka),
                "sglang_cli": render_sglang_cli(prof_ka),
                "yaml_excerpt_lines": len(render_profile_yaml(prof_ka).splitlines()),
                "profile": asdict(prof_ka),
            },
            "saffron_invoice_extraction": {
                "fingerprint": prof_inv.fingerprint,
                "vllm_cli": render_vllm_cli(prof_inv),
                "sglang_cli": render_sglang_cli(prof_inv),
                "profile": asdict(prof_inv),
            },
            "saffron_coding_assistant": {
                "fingerprint": prof_code.fingerprint,
                "vllm_cli": render_vllm_cli(prof_code),
                "sglang_cli": render_sglang_cli(prof_code),
                "profile": asdict(prof_code),
            },
            "aldermoor_airgap_single": {
                "fingerprint": prof_aldermoor.fingerprint,
                "slo_pass": ald_sim.slo_pass,
                "vram": ald_sim.vram,
                "metrics": prof_aldermoor.expected_baseline,
                "vllm_cli": render_vllm_cli(prof_aldermoor),
                "profile": asdict(prof_aldermoor),
            },
            "regression_gate_pass_demo": gate_pass.to_dict(),
            "regression_gate_fail_demo": gate_fail.to_dict(),
            "aldermoor_change_control_diff": aldermoor_diff.to_dict(),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parents[2] / "runs" / "ch42" / "summary.json"
    res = run_all(output_path=default_out)
    print(f"[Lab 42.1] {res['status']} -> {default_out}")
    for wl_name, info in res["section_c_saffron_pareto"].items():
        b = info["blog_default"]
        t = info["tuned_profile"]
        print(
            f"  {wl_name:20s} | blog goodput={b['goodput_tok_per_s']:7.1f} (pass={b['slo_pass']}) "
            f"-> tuned={t['goodput_tok_per_s']:7.1f} (pass={t['slo_pass']}, "
            f"uplift={info['goodput_uplift_x']:.2f}x, p95_ttft={t['p95_ttft_ms']:.1f}ms, "
            f"p95_itl={t['p95_itl_ms']:.2f}ms)"
        )
    ald = res["section_e_profiles_and_gates"]["aldermoor_airgap_single"]
    print(
        f"  aldermoor_airgap     | TP=4 pass={ald['slo_pass']} "
        f"p95_ttft={ald['metrics']['p95_ttft_ms']:.1f}ms "
        f"p95_itl={ald['metrics']['p95_itl_ms']:.2f}ms "
        f"headroom={ald['metrics']['vram_headroom_gb']:.1f}GB "
        f"goodput={ald['metrics']['goodput_output_tok_per_s']:.1f} tok/s"
    )
