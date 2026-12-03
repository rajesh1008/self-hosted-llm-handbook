"""Comprehensive unit and integration test suite for Unit 42 (shlh.slotune)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from labs.ch42.run_ch42 import run_all
from shlh.slotune import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    HardwareSpec,
    ServerFlags,
    aldermoor_hardware_and_model,
    aldermoor_workload_and_slo,
    build_versioned_profile,
    check_regression_gate,
    compute_profile_fingerprint,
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


def test_decimal_gb_vs_binary_gib_conversion_exact() -> None:
    hw, model = saffron_hardware_and_model()
    assert hw.vram_gb == pytest.approx(80.0)
    assert hw.vram_gib == pytest.approx((80.0 * BYTES_PER_GB) / BYTES_PER_GIB, rel=1e-9)
    assert hw.vram_gib == pytest.approx(74.5058, abs=1e-3)
    assert model.weights_gib == pytest.approx(28.871, abs=1e-3)
    assert hw.ridge_point_flop_per_byte == pytest.approx(410.24, abs=0.05)


def test_server_flags_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        ServerFlags(gpu_memory_utilization=0.99).validate()
    with pytest.raises(ValueError, match="max_num_seqs"):
        ServerFlags(max_num_seqs=0).validate()
    with pytest.raises(ValueError, match="block_size"):
        ServerFlags(block_size=24).validate()
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        ServerFlags(kv_cache_dtype="int4").validate()
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        ServerFlags(tensor_parallel_size=3).validate()


def test_vram_partition_fp8_doubles_kv_capacity() -> None:
    hw, model = saffron_hardware_and_model()
    f_bf16 = ServerFlags(gpu_memory_utilization=0.90, kv_cache_dtype="bf16", block_size=16)
    f_fp8 = ServerFlags(gpu_memory_utilization=0.90, kv_cache_dtype="fp8", block_size=16)
    p_bf16 = compute_vram_partition(hw, model, f_bf16)
    p_fp8 = compute_vram_partition(hw, model, f_fp8)
    assert not p_bf16.oom_infeasible
    assert p_bf16.kv_pool_per_gpu_gb == pytest.approx(p_fp8.kv_pool_per_gpu_gb, rel=1e-9)
    assert p_fp8.total_kv_blocks == pytest.approx(2 * p_bf16.total_kv_blocks, abs=1)
    assert p_bf16.unreserved_headroom_gb == pytest.approx(8.0, abs=1e-4)


def test_vram_partition_detects_oom_infeasible_model() -> None:
    ald_hw, ald_model = aldermoor_hardware_and_model()
    # 69.6 GB model on 1 GPU at gpu_memory_utilization=0.85 (68 GB usable) must be OOM
    f_oom = ServerFlags(gpu_memory_utilization=0.85, tensor_parallel_size=1)
    part = compute_vram_partition(ald_hw, ald_model, f_oom)
    assert part.oom_infeasible is True
    assert part.total_kv_blocks == 0


def test_fp8_kv_rejected_on_unsupported_hardware() -> None:
    hw, model = saffron_hardware_and_model()
    legacy_hw = HardwareSpec(**{**asdict(hw), "name": "A100-80GB-Legacy", "supports_fp8_kv": False})
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    with pytest.raises(ValueError, match="does not support FP8 KV cache"):
        evaluate_config(legacy_hw, model, ka_wl, ServerFlags(kv_cache_dtype="fp8"), ka_slo)


def test_coupled_batched_tokens_tradeoff_ttft_vs_itl_jitter() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    base = ServerFlags(max_num_seqs=64, kv_cache_dtype="fp8", cuda_graph_max_bs=64)
    small = evaluate_config(hw, model, ka_wl, ServerFlags(**{**asdict(base), "max_num_batched_tokens": 1024}), ka_slo)
    large = evaluate_config(hw, model, ka_wl, ServerFlags(**{**asdict(base), "max_num_batched_tokens": 8192}), ka_slo)
    # Raising max_num_batched_tokens lowers p95 TTFT but inflates p95/p99 ITL jitter
    assert large.p95_ttft_ms < small.p95_ttft_ms
    assert large.p95_itl_ms > small.p95_itl_ms
    assert large.p99_itl_ms > small.p99_itl_ms


def test_max_num_seqs_preemption_cliff_on_bf16_relieved_by_fp8() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    stress_wl = type(ka_wl)(**{**asdict(ka_wl), "target_concurrency": 140})
    f_bf16 = ServerFlags(max_num_seqs=128, kv_cache_dtype="bf16", cuda_graph_max_bs=128)
    f_fp8 = ServerFlags(max_num_seqs=128, kv_cache_dtype="fp8", cuda_graph_max_bs=128)
    r_bf16 = evaluate_config(hw, model, stress_wl, f_bf16, ka_slo)
    r_fp8 = evaluate_config(hw, model, stress_wl, f_fp8, ka_slo)
    assert r_bf16.kv_utilisation > 0.90
    assert r_bf16.preemption_rate_per_1k > 200.0
    assert r_fp8.kv_utilisation < 0.60
    assert r_fp8.preemption_rate_per_1k == 0.0


def test_enforce_eager_hurts_small_batch_decode_itl() -> None:
    hw, model = saffron_hardware_and_model()
    code_wl, code_slo = saffron_workloads_and_slos()["coding_assistant"]
    low_wl = type(code_wl)(**{**asdict(code_wl), "target_concurrency": 8})
    f_graph = ServerFlags(max_num_seqs=32, enforce_eager=False, cuda_graph_max_bs=32, kv_cache_dtype="fp8")
    f_eager = ServerFlags(max_num_seqs=32, enforce_eager=True, cuda_graph_max_bs=32, kv_cache_dtype="fp8")
    r_graph = evaluate_config(hw, model, low_wl, f_graph, code_slo)
    r_eager = evaluate_config(hw, model, low_wl, f_eager, code_slo)
    # 60 layers * 0.085 ms = 5.10 ms pure launch penalty
    assert r_eager.pure_decode_step_ms - r_graph.pure_decode_step_ms == pytest.approx(5.10, abs=0.05)
    assert r_eager.p50_itl_ms > r_graph.p50_itl_ms
    assert r_eager.vram["cuda_graph_gb"] == 0.0
    assert r_graph.vram["cuda_graph_gb"] > 0.0


def test_disabling_chunked_prefill_causes_severe_p99_itl_stall() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    f_chunked = ServerFlags(enable_chunked_prefill=True, max_num_batched_tokens=2048, kv_cache_dtype="fp8")
    f_mono = ServerFlags(enable_chunked_prefill=False, max_num_batched_tokens=2048, kv_cache_dtype="fp8")
    r_chunked = evaluate_config(hw, model, ka_wl, f_chunked, ka_slo)
    r_mono = evaluate_config(hw, model, ka_wl, f_mono, ka_slo)
    assert r_mono.p99_itl_ms > r_chunked.p99_itl_ms * 2.0


def test_prefix_caching_reduces_uncached_prompt_and_ttft_on_coding() -> None:
    hw, model = saffron_hardware_and_model()
    code_wl, code_slo = saffron_workloads_and_slos()["coding_assistant"]
    f_on = ServerFlags(enable_prefix_caching=True, kv_cache_dtype="fp8", max_num_seqs=32)
    f_off = ServerFlags(enable_prefix_caching=False, kv_cache_dtype="fp8", max_num_seqs=32)
    r_on = evaluate_config(hw, model, code_wl, f_on, code_slo)
    r_off = evaluate_config(hw, model, code_wl, f_off, code_slo)
    assert r_on.effective_prefix_hit_rate > 0.60
    assert r_off.effective_prefix_hit_rate == 0.0
    assert r_on.p95_ttft_ms < r_off.p95_ttft_ms * 0.5


def test_speculative_decoding_helps_coding_but_hurts_saturated_invoice_batch() -> None:
    hw, model = saffron_hardware_and_model()
    workloads = saffron_workloads_and_slos()
    code_wl, code_slo = workloads["coding_assistant"]
    inv_wl, inv_slo = workloads["invoice_extraction"]

    f_code_no = ServerFlags(max_num_seqs=32, kv_cache_dtype="fp8", speculative_enabled=False, cuda_graph_max_bs=32)
    f_code_yes = ServerFlags(max_num_seqs=32, kv_cache_dtype="fp8", speculative_enabled=True, cuda_graph_max_bs=32)
    r_code_no = evaluate_config(hw, model, code_wl, f_code_no, code_slo)
    r_code_yes = evaluate_config(hw, model, code_wl, f_code_yes, code_slo)
    assert r_code_yes.spec_effective_speedup > 2.0
    assert r_code_yes.pure_decode_step_ms < r_code_no.pure_decode_step_ms

    f_inv_no = ServerFlags(max_num_seqs=192, max_num_batched_tokens=8192, kv_cache_dtype="fp8", speculative_enabled=False, cuda_graph_max_bs=192)
    f_inv_yes = ServerFlags(max_num_seqs=192, max_num_batched_tokens=8192, kv_cache_dtype="fp8", speculative_enabled=True, cuda_graph_max_bs=192)
    r_inv_no = evaluate_config(hw, model, inv_wl, f_inv_no, inv_slo)
    r_inv_yes = evaluate_config(hw, model, inv_wl, f_inv_yes, inv_slo)
    assert r_inv_yes.spec_effective_speedup < 1.0
    assert r_inv_yes.goodput_output_tok_per_s < r_inv_no.goodput_output_tok_per_s


def test_block_size_alignment_and_fragmentation() -> None:
    hw, model = saffron_hardware_and_model()
    code_wl, code_slo = saffron_workloads_and_slos()["coding_assistant"]
    # 15,500 is not divisible by 32 or 64, whereas 16 loses only 12 tokens vs 64 losing 12 tokens;
    # test an explicit odd shared prefix of 3,500 tokens where 3500 % 16 = 12, 3500 % 64 = 44
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    f16 = ServerFlags(block_size=16, kv_cache_dtype="fp8")
    f64 = ServerFlags(block_size=64, kv_cache_dtype="fp8")
    r16 = evaluate_config(hw, model, ka_wl, f16, ka_slo)
    r64 = evaluate_config(hw, model, ka_wl, f64, ka_slo)
    assert r16.effective_prefix_hit_rate > r64.effective_prefix_hit_rate


def test_tp_crossover_saffron_tp1_replicas_beat_tp4_on_saturated_batch_goodput() -> None:
    hw, model = saffron_hardware_and_model()
    inv_wl, inv_slo = saffron_workloads_and_slos()["invoice_extraction"]
    cluster_wl = type(inv_wl)(**{**asdict(inv_wl), "target_concurrency": 1536})
    cluster_slo = type(inv_slo)(**{**asdict(inv_slo), "min_goodput_tok_per_s": 14000.0})
    rows = evaluate_tp_crossover(
        hw, model, cluster_wl,
        ServerFlags(
            gpu_memory_utilization=0.92,
            max_num_seqs=192,
            max_num_batched_tokens=8192,
            kv_cache_dtype="fp8",
            cuda_graph_max_bs=192,
        ),
        cluster_slo, total_gpus=8, tp_candidates=(1, 2, 4, 8),
    )
    by_tp = {r.tp_size: r for r in rows}
    assert by_tp[1].all_reduce_overhead_ms_per_step == 0.0
    assert by_tp[4].all_reduce_overhead_ms_per_step > by_tp[2].all_reduce_overhead_ms_per_step > 0.0
    assert by_tp[1].cluster_tok_per_s_per_usd_hr > by_tp[4].cluster_tok_per_s_per_usd_hr
    assert by_tp[1].cluster_tok_per_s_per_usd_hr > by_tp[8].cluster_tok_per_s_per_usd_hr


def test_tp_crossover_aldermoor_120b_needs_tp2_or_tp4() -> None:
    ald_hw, ald_model = aldermoor_hardware_and_model()
    ald_wl, ald_slo = aldermoor_workload_and_slo()
    cluster_wl = type(ald_wl)(**{**asdict(ald_wl), "target_concurrency": 96})
    cluster_slo = type(ald_slo)(**{**asdict(ald_slo), "min_goodput_tok_per_s": 2400.0})
    rows = evaluate_tp_crossover(
        ald_hw, ald_model, cluster_wl,
        ServerFlags(gpu_memory_utilization=0.85, max_num_seqs=64, max_num_batched_tokens=2048, kv_cache_dtype="bf16", cuda_graph_max_bs=64),
        cluster_slo, total_gpus=8, tp_candidates=(1, 2, 4, 8),
    )
    by_tp = {r.tp_size: r for r in rows}
    assert by_tp[1].slo_pass is False
    assert by_tp[1].kv_pool_total_tokens_per_replica == 0
    assert by_tp[4].slo_pass is True


def test_diagnostics_detects_preemption_thrash() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    stress_wl = type(ka_wl)(**{**asdict(ka_wl), "target_concurrency": 140})
    sim = evaluate_config(hw, model, stress_wl, ServerFlags(max_num_seqs=128, kv_cache_dtype="bf16", cuda_graph_max_bs=128), ka_slo)
    snap = snapshot_from_simulation("thrash_test", sim, stress_wl.prefix_hit_rate, stress_wl.target_concurrency)
    report = diagnose_telemetry(snap, ka_slo)
    codes = {f.code for f in report.findings}
    assert report.healthy is False
    assert "KV_PREEMPTION_THRASH" in codes


def test_diagnostics_detects_chunked_prefill_jitter_and_eager_and_spec_overload() -> None:
    hw, model = saffron_hardware_and_model()
    workloads = saffron_workloads_and_slos()
    ka_wl, ka_slo = workloads["knowledge_assistant"]
    inv_wl, inv_slo = workloads["invoice_extraction"]

    sim_jitter = evaluate_config(hw, model, ka_wl, ServerFlags(max_num_batched_tokens=8192, kv_cache_dtype="fp8"), ka_slo)
    rep_jitter = diagnose_telemetry(snapshot_from_simulation("jitter", sim_jitter, ka_wl.prefix_hit_rate, ka_wl.target_concurrency), ka_slo)
    assert "CHUNKED_PREFILL_ITL_JITTER" in {f.code for f in rep_jitter.findings}

    sim_eager = evaluate_config(hw, model, ka_wl, ServerFlags(enforce_eager=True, kv_cache_dtype="fp8"), ka_slo)
    rep_eager = diagnose_telemetry(snapshot_from_simulation("eager", sim_eager, ka_wl.prefix_hit_rate, ka_wl.target_concurrency), ka_slo)
    assert "CUDA_GRAPH_BYPASS" in {f.code for f in rep_eager.findings}

    sim_spec = evaluate_config(
        hw, model, inv_wl,
        ServerFlags(max_num_seqs=192, max_num_batched_tokens=8192, kv_cache_dtype="fp8", speculative_enabled=True, cuda_graph_max_bs=192),
        inv_slo,
    )
    rep_spec = diagnose_telemetry(snapshot_from_simulation("spec", sim_spec, inv_wl.prefix_hit_rate, inv_wl.target_concurrency), inv_slo)
    assert "SPECULATIVE_ROOFLINE_OVERLOAD" in {f.code for f in rep_spec.findings}


def test_diagnostics_healthy_on_tuned_profile() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    pareto = search_pareto_profiles(hw, model, ka_wl, ka_slo)
    assert pareto.recommended is not None
    snap = snapshot_from_simulation("tuned_ka", pareto.recommended, ka_wl.prefix_hit_rate, ka_wl.target_concurrency)
    report = diagnose_telemetry(snap, ka_slo)
    assert report.healthy is True


def test_pareto_frontier_non_dominance_invariant() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    pareto = search_pareto_profiles(hw, model, ka_wl, ka_slo)
    assert pareto.feasible_count > 0
    assert len(pareto.pareto_frontier) >= 1
    # Verify strict Pareto monotonicity: as p95_itl increases, goodput strictly increases
    for a, b in zip(pareto.pareto_frontier, pareto.pareto_frontier[1:]):
        assert a.p95_itl_ms <= b.p95_itl_ms
        assert b.goodput_output_tok_per_s > a.goodput_output_tok_per_s
    # Every point on frontier must pass SLO
    assert all(p.slo_pass for p in pareto.pareto_frontier)


def test_saffron_three_profiles_all_beat_blog_default() -> None:
    hw, model = saffron_hardware_and_model()
    blog_flags = ServerFlags(
        gpu_memory_utilization=0.95,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        cuda_graph_max_bs=64,
        kv_cache_dtype="bf16",
    )
    for name, (wl, slo) in saffron_workloads_and_slos().items():
        blog_res = evaluate_config(hw, model, wl, blog_flags, slo)
        pareto = search_pareto_profiles(
            hw, model, wl, slo,
            gpu_memory_utilizations=(0.88, 0.90, 0.92, 0.94),
            max_num_seqs_grid=(24, 32, 48, 64, 128, 192, 256),
            max_num_batched_tokens_grid=(512, 1024, 2048, 4096, 8192, 16384),
        )
        assert pareto.recommended is not None, f"No feasible profile found for {name}"
        assert pareto.recommended.slo_pass is True
        assert blog_res.slo_pass is False
        assert pareto.recommended.goodput_output_tok_per_s > blog_res.goodput_output_tok_per_s


def test_oat_sensitivity_sweep_invalid_flag_raises() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    with pytest.raises(ValueError, match="Unknown ServerFlags"):
        oat_sensitivity_sweep(hw, model, ka_wl, ServerFlags(), ka_slo, "nonexistent_flag", [1, 2])


def test_yaml_and_cli_rendering_and_fingerprint_determinism() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    flags = ServerFlags(gpu_memory_utilization=0.90, max_num_seqs=64, max_num_batched_tokens=2048, kv_cache_dtype="fp8", cuda_graph_max_bs=64)
    sim = evaluate_config(hw, model, ka_wl, flags, ka_slo)
    p1 = build_versioned_profile(
        profile_id="test-ka", profile_version="1.0.0", engine="vllm", engine_version="0.8.5",
        model_id="saffron/gemma-4-31b-fp8", model_sha256="deadbeef" * 8, hw=hw, slo=ka_slo, flags=flags, sim=sim,
    )
    p2 = build_versioned_profile(
        profile_id="test-ka", profile_version="1.0.0", engine="vllm", engine_version="0.8.5",
        model_id="saffron/gemma-4-31b-fp8", model_sha256="deadbeef" * 8, hw=hw, slo=ka_slo, flags=flags, sim=sim,
    )
    assert p1.fingerprint == p2.fingerprint
    assert len(p1.fingerprint) == 16

    rendered_yaml = render_profile_yaml(p1)
    parsed = yaml.safe_load(rendered_yaml)
    assert parsed["fingerprint"] == p1.fingerprint
    assert parsed["flags"]["max_num_batched_tokens"] == 2048

    vllm_cmd = render_vllm_cli(p1)
    sglang_cmd = render_sglang_cli(p1)
    assert "--max-num-batched-tokens 2048" in vllm_cmd
    assert "--kv-cache-dtype fp8" in vllm_cmd
    assert "--enable-prefix-caching" in vllm_cmd
    assert "--chunked-prefill-size 2048" in sglang_cmd
    assert "--kv-cache-dtype fp8_e4m3" in sglang_cmd


def test_regression_gate_passes_healthy_and_blocks_jitter_regression() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    flags = ServerFlags(gpu_memory_utilization=0.90, max_num_seqs=64, max_num_batched_tokens=512, kv_cache_dtype="fp8", cuda_graph_max_bs=64)
    sim = evaluate_config(hw, model, ka_wl, flags, ka_slo)
    prof = build_versioned_profile(
        profile_id="test-ka", profile_version="1.0.0", engine="vllm", engine_version="0.8.5",
        model_id="saffron/gemma-4-31b-fp8", model_sha256="deadbeef" * 8, hw=hw, slo=ka_slo, flags=flags, sim=sim,
    )
    base = prof.expected_baseline
    ok = check_regression_gate(prof, base)
    assert ok.passed is True
    assert len(ok.failed_checks) == 0

    bad = check_regression_gate(
        prof,
        {**base, "p95_itl_ms": base["p95_itl_ms"] * 1.25, "goodput_output_tok_per_s": base["goodput_output_tok_per_s"] * 0.85},
    )
    assert bad.passed is False
    assert any("baseline_p95_itl_regression" in m for m in bad.failed_checks)
    assert any("baseline_goodput_regression" in m for m in bad.failed_checks)


def test_profile_diff_classifies_risk_and_golden_set_requirements() -> None:
    hw, model = saffron_hardware_and_model()
    ka_wl, ka_slo = saffron_workloads_and_slos()["knowledge_assistant"]
    f1 = ServerFlags(gpu_memory_utilization=0.90, max_num_seqs=64, max_num_batched_tokens=2048, kv_cache_dtype="bf16", cuda_graph_max_bs=64)
    f2 = ServerFlags(gpu_memory_utilization=0.90, max_num_seqs=64, max_num_batched_tokens=2048, kv_cache_dtype="fp8", cuda_graph_max_bs=64)
    p1 = build_versioned_profile(
        profile_id="p", profile_version="1.0", engine="vllm", engine_version="0.8.5",
        model_id="m", model_sha256="a" * 64, hw=hw, slo=ka_slo, flags=f1, sim=evaluate_config(hw, model, ka_wl, f1, ka_slo),
    )
    p2 = build_versioned_profile(
        profile_id="p", profile_version="1.1", engine="vllm", engine_version="0.8.5",
        model_id="m", model_sha256="a" * 64, hw=hw, slo=ka_slo, flags=f2, sim=evaluate_config(hw, model, ka_wl, f2, ka_slo),
    )
    d_same = diff_profiles(p1, p1)
    assert d_same.risk_level == "NONE"
    assert d_same.requires_golden_set_eval is False

    d_fp8 = diff_profiles(p1, p2)
    assert d_fp8.risk_level == "HIGH"
    assert d_fp8.requires_golden_set_eval is True
    assert "kv_cache_dtype" in d_fp8.changed_flags


def test_fingerprint_changes_on_single_flag_mutation() -> None:
    fp1 = compute_profile_fingerprint({"a": 1, "b": 2})
    fp2 = compute_profile_fingerprint({"a": 1, "b": 3})
    assert fp1 != fp2


def test_lab_runner_produces_valid_deterministic_summary_json(tmp_path: Path) -> None:
    out_file = tmp_path / "summary.json"
    s1 = run_all(output_path=out_file)
    s2 = run_all()
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == s1 == s2
    assert loaded["unit"] == 42
    assert loaded["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["section_e_profiles_and_gates"]["aldermoor_airgap_single"]["slo_pass"] is True
    assert loaded["section_e_profiles_and_gates"]["regression_gate_pass_demo"]["passed"] is True
    assert loaded["section_e_profiles_and_gates"]["regression_gate_fail_demo"]["passed"] is False
