"""Pytest suite for Unit 39 (Serving many adapters / shlh.multilora & Lab 39)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.multilora import (
    ALL_LINEAR_MODULES,
    ATTN_ONLY_MODULES,
    PRESET_MODELS,
    AdapterManifestVerifier,
    AdapterTierConfig,
    AdapterWorkload,
    BaseModelSpec,
    LoRAAdapterWeights,
    build_sgmv_segments,
    estimate_sgmv_decode_overhead,
    forward_merged_per_adapter,
    forward_sgmv_batched,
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

CODE_ROOT = Path(__file__).resolve().parents[1]


# --- 1. Sizing & mathematical invariants ---


def test_uniform_lora_formula_exact_bytes() -> None:
    # L=60, n_mod=4, r=16, d_in=5120, d_out=5120, bf16 (2 bytes)
    expected = 60 * 4 * 16 * (5120 + 5120) * 2
    assert uniform_lora_memory_bytes(60, 4, 16, 5120, 5120, 2) == expected
    assert expected == 78_643_200
    assert expected / (1024**2) == pytest.approx(75.0)


def test_uniform_lora_formula_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        uniform_lora_memory_bytes(60, 4, 0, 5120, 5120, 2)
    with pytest.raises(ValueError):
        uniform_lora_memory_bytes(60, 4, 16, -1, 5120, 2)


def test_gqa_reduces_attn_lora_below_uniform_assumption() -> None:
    model = PRESET_MODELS["saffron_31b_fp8"]
    # Uniform assumes all 4 attn projections are 5120x5120 (75.0 MiB at r=16)
    uniform_bytes = uniform_lora_memory_bytes(60, 4, 16, 5120, 5120, 2)
    # Exact GQA has k_proj and v_proj of shape (5120, 1024) -> 60.0 MiB exact!
    exact = size_lora_adapter(model, rank=16, target_modules=ATTN_ONLY_MODULES, dtype_bytes=2)
    assert exact.bytes_exact < uniform_bytes
    assert exact.size_mib_binary == pytest.approx(60.0)
    assert exact.size_mb_decimal == pytest.approx(62.91456, rel=1e-5)


def test_all_linear_scales_linearly_with_rank_and_dtype() -> None:
    model = PRESET_MODELS["llama_8b_class_bf16"]
    r8 = size_lora_adapter(model, rank=8, target_modules=ALL_LINEAR_MODULES, dtype_bytes=2)
    r16 = size_lora_adapter(model, rank=16, target_modules=ALL_LINEAR_MODULES, dtype_bytes=2)
    r16_fp8 = size_lora_adapter(model, rank=16, target_modules=ALL_LINEAR_MODULES, dtype_bytes=1)
    assert r16.total_params == 2 * r8.total_params
    assert r16.bytes_exact == 2 * r8.bytes_exact
    assert r16_fp8.bytes_exact * 2 == r16.bytes_exact
    assert r16.size_mib_binary == pytest.approx(80.0)


def test_size_lora_adapter_validation_errors() -> None:
    model = PRESET_MODELS["saffron_31b_fp8"]
    with pytest.raises(ValueError, match="rank"):
        size_lora_adapter(model, rank=0)
    with pytest.raises(ValueError, match="dtype_bytes"):
        size_lora_adapter(model, rank=16, dtype_bytes=3)
    with pytest.raises(ValueError, match="Unknown target module"):
        size_lora_adapter(model, rank=16, target_modules=("not_a_layer",))


def test_multilora_pool_sizing_and_vram_overflow_guard() -> None:
    model = PRESET_MODELS["saffron_31b_fp8"]
    pool = size_multilora_pool(
        model=model,
        max_loras=5,
        max_lora_rank=16,
        max_cpu_loras=16,
        target_modules=ALL_LINEAR_MODULES,
    )
    # 5 adapters at 223.125 MiB = 1115.625 MiB = 1.089 GiB = 3.81% of 30.7 GB base!
    assert pool.gpu_pool_mib == pytest.approx(5 * 223.125)
    assert pool.gpu_pool_pct_of_base < 5.0
    assert pool.remaining_kv_gib > 35.0
    assert pool.kv_tokens_displaced_bf16 > 0

    with pytest.raises(ValueError, match="max_cpu_loras"):
        size_multilora_pool(model, max_loras=8, max_lora_rank=16, max_cpu_loras=4)

    with pytest.raises(ValueError, match="exceeds usable headroom"):
        size_multilora_pool(model, max_loras=200, max_lora_rank=64, max_cpu_loras=200)


# --- 2. SGMV roofline overhead model ---


def test_sgmv_overhead_zero_when_no_active_adapters_and_monotonic_in_k() -> None:
    model = PRESET_MODELS["saffron_31b_fp8"]
    base_only = estimate_sgmv_decode_overhead(model, batch_size=32, active_distinct_adapters=0, rank=16)
    assert base_only.total_step_overhead_pct == 0.0
    assert base_only.flop_overhead_pct == 0.0

    overheads = [
        estimate_sgmv_decode_overhead(model, batch_size=32, active_distinct_adapters=k, rank=16).total_step_overhead_pct
        for k in (1, 2, 4, 8, 16, 32)
    ]
    assert overheads == sorted(overheads)
    assert overheads[-1] > overheads[0] * 4.0
    # Crucial architectural invariant: total step overhead >> pure FLOP overhead
    k8 = estimate_sgmv_decode_overhead(model, batch_size=32, active_distinct_adapters=8, rank=16)
    assert k8.flop_overhead_pct < 1.0
    assert k8.total_step_overhead_pct > 10.0


def test_sgmv_overhead_rejects_invalid_batch_or_adapters() -> None:
    model = PRESET_MODELS["saffron_31b_fp8"]
    with pytest.raises(ValueError):
        estimate_sgmv_decode_overhead(model, batch_size=8, active_distinct_adapters=9, rank=16)
    with pytest.raises(ValueError):
        estimate_sgmv_decode_overhead(model, batch_size=0, active_distinct_adapters=0, rank=16)


# --- 3. Batched SGMV equivalence, padding invariance, cross-talk, and manifest security ---


def test_sgmv_matches_merged_weights_in_fp64_to_machine_precision() -> None:
    rep = verify_batched_equivalence(d_in=96, d_out=64, batch_size=24, max_rank=32, seed=42)
    assert rep.passed is True
    assert rep.fp64_max_abs_diff < 1e-12
    assert rep.padded_slot_max_abs_diff < 1e-12
    assert rep.cross_talk_max_abs_diff == 0.0
    assert rep.num_distinct_adapters == 5
    assert rep.num_base_only_requests > 0


def test_bf16_non_associativity_exceeds_fp64_drift() -> None:
    rep = verify_batched_equivalence(d_in=128, d_out=128, batch_size=32, max_rank=32, seed=20261203)
    assert rep.bf16_sim_max_abs_diff > rep.fp32_max_abs_diff > rep.fp64_max_abs_diff


def test_sgmv_base_only_batch_exact_match() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(10, 32))
    w0 = rng.normal(size=(16, 32))
    ids = [None] * 10
    y_m = forward_merged_per_adapter(x, w0, {}, ids)
    y_s = forward_sgmv_batched(x, w0, {}, ids)
    np.testing.assert_allclose(y_s, y_m, atol=1e-14, rtol=0.0)


def test_sgmv_rejects_over_rank_and_unknown_adapter() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(4, 16))
    w0 = rng.normal(size=(16, 16))
    ad = make_synthetic_adapter("a1", 16, 16, rank=16, alpha=32.0, base_model_digest="b", seed=1)
    with pytest.raises(ValueError, match="exceeds slot pool max_rank"):
        forward_sgmv_batched(x, w0, {"a1": ad}, ["a1", None, "a1", None], max_rank=8, use_padded_slots=True)
    with pytest.raises(KeyError, match="Unknown adapter_id"):
        forward_sgmv_batched(x, w0, {"a1": ad}, ["missing", None, None, None])


def test_build_sgmv_segments_preserves_all_indices_bijectively() -> None:
    ids = ["b", None, "a", "b", "c", None, "a"]
    perm, segs = build_sgmv_segments(ids)
    assert sorted(perm.tolist()) == list(range(len(ids)))
    assert segs[-1][0] is None
    for aid, start, end in segs:
        for idx in perm[start:end]:
            assert ids[idx] == aid


def test_aldermoor_manifest_verifier_enforces_all_five_controls() -> None:
    base = "sha256:base-ok"
    ad_ok = make_synthetic_adapter("clinic_a", 32, 32, 16, 32.0, base, seed=10)
    ad_tampered = LoRAAdapterWeights(
        adapter_id="clinic_a",
        base_model_digest=base,
        rank=16,
        alpha=32.0,
        a_matrix=ad_ok.a_matrix.copy(),
        b_matrix=ad_ok.b_matrix + 1e-6,
    )
    ad_wrong_base = make_synthetic_adapter("clinic_b", 32, 32, 16, 32.0, "sha256:other-base", seed=11)
    ad_over_rank = make_synthetic_adapter("clinic_c", 32, 32, 64, 128.0, base, seed=12)
    ad_unreg = make_synthetic_adapter("rogue", 32, 32, 8, 16.0, base, seed=13)

    verifier = AdapterManifestVerifier(
        pinned_base_digest=base,
        max_lora_rank=32,
        manifest={
            "clinic_a": (ad_ok.sha256_digest(), "tenant_a"),
            "clinic_b": (ad_wrong_base.sha256_digest(), "tenant_b"),
            "clinic_c": (ad_over_rank.sha256_digest(), "tenant_c"),
        },
    )

    assert verifier.verify_admission(ad_ok, "tenant_a").admitted is True
    assert verifier.verify_admission(ad_ok, "tenant_b").reason == "REJECTED_TENANT_SCOPE_VIOLATION"
    assert verifier.verify_admission(ad_tampered, "tenant_a").reason == "REJECTED_DIGEST_MISMATCH"
    assert verifier.verify_admission(ad_wrong_base, "tenant_b").reason == "REJECTED_BASE_MODEL_MISMATCH"
    assert verifier.verify_admission(ad_over_rank, "tenant_c").reason == "REJECTED_RANK_EXCEEDS_POOL"
    assert verifier.verify_admission(ad_unreg, "tenant_a").reason == "REJECTED_UNREGISTERED_ADAPTER"


# --- 4. GPU/CPU/Cold LRU cache & thrashing simulator ---


def test_cache_zero_evictions_when_max_loras_covers_fleet() -> None:
    trace = generate_saffron_fleet_trace(num_requests=1000, seed=123)
    cfg = AdapterTierConfig(max_loras=5, max_cpu_loras=16, adapter_size_mb=233.96)
    res = simulate_adapter_cache(trace, cfg, policy="fifo")
    assert res.gpu_evictions == 0
    assert res.cpu_hits == 0
    assert res.cold_misses == 5
    assert res.gpu_hit_rate == pytest.approx(0.995)
    assert res.thrashing_status == "HEALTHY"


def test_cache_thrashing_detected_and_lora_aware_improves_hit_rate() -> None:
    trace = generate_zipf_adapter_trace(num_requests=1600, num_adapters=32, zipf_alpha=0.85, seed=99)
    cfg = AdapterTierConfig(max_loras=8, max_cpu_loras=32, adapter_size_mb=233.96)
    fifo = simulate_adapter_cache(trace, cfg, policy="fifo", prewarm_cpu_tier=True)
    aware = simulate_adapter_cache(trace, cfg, policy="lora_aware", prewarm_cpu_tier=True)

    assert fifo.thrashing_status == "THRASHING"
    assert aware.gpu_hit_rate > fifo.gpu_hit_rate + 0.15
    assert aware.gpu_evictions < fifo.gpu_evictions
    assert aware.steady_state_swap_stall_ms < fifo.steady_state_swap_stall_ms


def test_cache_sweep_monotonic_hit_rate_with_max_loras() -> None:
    trace = generate_zipf_adapter_trace(num_requests=1000, num_adapters=16, zipf_alpha=0.9, seed=7)
    cfg = AdapterTierConfig(max_loras=2, max_cpu_loras=16, adapter_size_mb=150.0)
    res = sweep_max_loras(trace, cfg, [2, 4, 8, 16], policy="fifo", prewarm_cpu_tier=True)
    rates = [r.gpu_hit_rate for r in res]
    assert rates == sorted(rates)
    assert res[-1].gpu_evictions == 0


def test_cache_tier_latency_hierarchy_invariant() -> None:
    cfg = AdapterTierConfig(max_loras=4, max_cpu_loras=16, adapter_size_mb=200.0)
    assert 0.0 < cfg.cpu_to_gpu_ms < cfg.cold_to_gpu_ms


def test_cache_invalid_inputs_raise() -> None:
    cfg = AdapterTierConfig(max_loras=4, max_cpu_loras=8, adapter_size_mb=100.0)
    with pytest.raises(ValueError):
        simulate_adapter_cache([], cfg)
    with pytest.raises(ValueError):
        simulate_adapter_cache(["a"], cfg, policy="unknown")
    with pytest.raises(ValueError):
        AdapterTierConfig(max_loras=8, max_cpu_loras=4, adapter_size_mb=100.0)


# --- 5. Merge-vs-Dynamic break-even & fleet planner ---


def test_merge_breakeven_closed_form_exact() -> None:
    be = solve_merge_breakeven(
        merged_replica_capacity_tok_s=1000.0,
        sgmv_overhead_frac=0.15,
        prefix_dilution_frac=0.10,
    )
    expected_u_star = 0.85 * 0.90  # 0.765
    assert be.marginal_breakeven_utilisation == pytest.approx(expected_u_star)
    assert be.effective_dynamic_penalty == pytest.approx(1.0 - expected_u_star)
    assert be.breakeven_peak_tok_s == pytest.approx(765.0)


def test_saffron_fleet_planner_beats_all_dedicated_and_graduates_high_volume() -> None:
    workloads = saffron_five_adapter_fleet()
    plan = plan_fleet_topology(workloads)
    assert plan.all_dedicated_gpus == 5
    assert plan.pure_multilora_gpus == 2
    assert plan.hybrid_total_gpus == 2
    assert "invoice_extraction" in plan.hybrid_graduated_adapters
    assert len(plan.hybrid_shared_adapters) == 4
    assert plan.hybrid_monthly_usd < plan.all_dedicated_monthly_usd


def test_strict_isolation_forces_adapter_graduation_even_at_low_volume() -> None:
    low_vol_strict = AdapterWorkload(
        name="regulated_eu_clinic",
        monthly_calls=10_000,
        mean_input_tokens=1000,
        cached_prefix_tokens=200,
        dedicated_prefix_hit_rate=0.5,
        shared_prefix_hit_rate=0.3,
        mean_output_tokens=150,
        strict_isolation_required=True,
    )
    low_vol_normal = AdapterWorkload(
        name="internal_triage",
        monthly_calls=10_000,
        mean_input_tokens=1000,
        cached_prefix_tokens=200,
        dedicated_prefix_hit_rate=0.5,
        shared_prefix_hit_rate=0.3,
        mean_output_tokens=150,
        strict_isolation_required=False,
    )
    plan = plan_fleet_topology([low_vol_strict, low_vol_normal])
    assert plan.hybrid_graduated_adapters == ("regulated_eu_clinic",)
    assert plan.hybrid_shared_adapters == ("internal_triage",)


# --- 6. End-to-end Lab 39 CLI & summary.json schema verification ---


def test_lab_ch39_cli_executes_and_writes_valid_summary() -> None:
    runner = CODE_ROOT / "labs" / "ch39" / "run_ch39.py"
    summary_path = CODE_ROOT / "runs" / "ch39" / "summary.json"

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
    assert data["unit"] == 39
    assert data["tier"] == "T0_CPU"
    assert data["part_c_equivalence_and_isolation"]["equivalence"]["passed"] is True
    assert data["part_c_equivalence_and_isolation"]["aldermoor_manifest_checks"]["valid_admission"]["admitted"] is True
    assert data["part_c_equivalence_and_isolation"]["aldermoor_manifest_checks"]["cross_tenant_blocked"]["admitted"] is False
    assert data["part_c_equivalence_and_isolation"]["aldermoor_manifest_checks"]["tampered_digest_blocked"]["admitted"] is False
    assert data["part_e_breakeven_and_fleet"]["saffron_growth_plan"]["hybrid_total_gpus"] < (
        data["part_e_breakeven_and_fleet"]["saffron_growth_plan"]["pure_multilora_gpus"]
    )
