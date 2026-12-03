"""Comprehensive pytest suite for Unit 43 (shlh.engcompare & Lab G)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch43.run_ch43 import run_all
from shlh.engcompare import (
    DIMENSIONS,
    PairedRequestSample,
    ParityGateThresholds,
    WorkloadProfile,
    build_synthetic_nilgiri_tgi_to_vllm_shadow,
    build_synthetic_saffron_vllm_vs_sglang_shadow,
    compute_aot_amortisation,
    compute_dual_engine_payback,
    diff_single_response,
    engine_catalogue,
    evaluate_engine,
    evaluate_shadow_parity,
    handbook_workloads,
    normalize_tgi_inputs,
    rank_engines_for_workload,
    translate_tgi_config,
    validate_weights,
    verify_vram_headroom,
)


# ---------------------------------------------------------------------------
# 1. Scorecard & hard-gate eligibility tests
# ---------------------------------------------------------------------------


def test_catalogue_contains_all_six_engines_and_bounded_scores() -> None:
    cat = engine_catalogue()
    assert set(cat.keys()) == {"vllm", "sglang", "trtllm", "llamacpp", "mlx", "triton_nim"}
    for eng in cat.values():
        assert set(eng.scores.keys()) == set(DIMENSIONS)
        for score in eng.scores.values():
            assert 0.0 <= score <= 10.0


def test_validate_weights_rejects_bad_vectors() -> None:
    good = {d: 1.0 / len(DIMENSIONS) for d in DIMENSIONS}
    validate_weights(good)

    missing = dict(good)
    missing.pop("multi_lora")
    with pytest.raises(ValueError, match="Missing"):
        validate_weights(missing)

    extra = dict(good)
    extra["unknown_dim"] = 0.0
    with pytest.raises(ValueError, match="Unknown"):
        validate_weights(extra)

    bad_sum = dict(good)
    bad_sum["multi_lora"] += 0.1
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_weights(bad_sum)

    neg = dict(good)
    neg["multi_lora"] = -0.05
    neg["structured_decoding"] += 0.05
    with pytest.raises(ValueError, match="Negative"):
        validate_weights(neg)


def test_saffron_primary_vs_high_prefix_winners_and_stability() -> None:
    wls = handbook_workloads()
    primary = rank_engines_for_workload(wls["saffron_primary_fleet"])
    high_prefix = rank_engines_for_workload(wls["saffron_high_prefix_structured"])

    assert primary.winner_id == "vllm"
    assert primary.runner_up_id == "sglang"
    assert primary.margin_over_runner_up > 0.30
    assert primary.perturbation_stable is True

    assert high_prefix.winner_id == "sglang"
    assert high_prefix.runner_up_id == "vllm"
    assert high_prefix.margin_over_runner_up > 0.45
    assert high_prefix.perturbation_stable is True


def test_aldermoor_osi_gate_disqualifies_non_osi_engines() -> None:
    wls = handbook_workloads()
    ranking = rank_engines_for_workload(wls["aldermoor_airgap_node"])
    evals = {e.engine_id: e for e in ranking.evaluations}

    assert ranking.winner_id == "vllm"
    assert evals["trtllm"].eligible is False
    assert any("non_osi_licence" in g for g in evals["trtllm"].failed_gates)
    assert evals["triton_nim"].eligible is False
    assert any("non_osi_licence" in g for g in evals["triton_nim"].failed_gates)
    assert evals["mlx"].eligible is False
    assert any("hardware_unsupported" in g for g in evals["mlx"].failed_gates)


def test_nilgiri_deskside_apple_hardware_and_fte_gates() -> None:
    wls = handbook_workloads()
    ranking = rank_engines_for_workload(wls["nilgiri_deskside_apple"])
    eligible_ids = {e.engine_id for e in ranking.evaluations if e.eligible}
    assert eligible_ids == {"llamacpp", "mlx"}
    assert ranking.winner_id in {"llamacpp", "mlx"}


def test_hyperscale_fixed_nvidia_selects_tensorrt_llm() -> None:
    wls = handbook_workloads()
    ranking = rank_engines_for_workload(wls["hyperscale_fixed_nvidia"])
    assert ranking.winner_id == "trtllm"
    assert ranking.margin_over_runner_up > 0.0


def test_impossible_workload_returns_no_winner() -> None:
    impossible = WorkloadProfile(
        workload_id="impossible",
        name="Apple Silicon + PD Disaggregation",
        target_hardware="apple_silicon",
        osi_only_required=True,
        max_ops_fte_budget=0.10,
        require_pd_disaggregation=True,
        require_multi_lora=True,
        weights={d: 1.0 / len(DIMENSIONS) for d in DIMENSIONS},
    )
    ranking = rank_engines_for_workload(impossible)
    assert ranking.winner_id is None
    assert all(not e.eligible for e in ranking.evaluations)


# ---------------------------------------------------------------------------
# 2. Fleet economics: dual-engine tax & AOT amortisation tests
# ---------------------------------------------------------------------------


def test_dual_engine_payback_exact_arithmetic() -> None:
    gpu_hr = 4008.0 / 730.0
    res = compute_dual_engine_payback(
        primary_gpus=4,
        effective_throughput_uplift=1.25,
        gpu_hour_usd=gpu_hr,
        monthly_hours=730.0,
        second_engine_fte_fraction=0.25,
        fte_monthly_usd=2829.0,
        migration_eng_hours=120.0,
        eng_hour_usd=17.68,
        shadow_gpu_hours=160.0,
        revalidation_cost_usd=500.0,
    )
    # 4 GPUs / 1.25 = 3.2 GPUs => 0.8 GPUs saved * USD 4,008 = USD 3,206.40 gross
    assert math.isclose(res.specialised_gpus_after, 3.2, rel_tol=1e-6)
    assert math.isclose(res.gross_monthly_gpu_saving_usd, 3206.40, abs_tol=0.05)
    assert math.isclose(res.second_engine_ops_tax_usd, 707.25, abs_tol=0.05)
    assert math.isclose(res.net_monthly_saving_usd, 2499.15, abs_tol=0.05)
    assert res.worth_splitting is True
    assert res.payback_months is not None and res.payback_months < 2.0


def test_dual_engine_small_fleet_loses_money_under_ops_tax() -> None:
    res = compute_dual_engine_payback(
        primary_gpus=1,
        effective_throughput_uplift=1.15,
        gpu_hour_usd=4008.0 / 730.0,
        second_engine_fte_fraction=0.25,
        fte_monthly_usd=2829.0,
    )
    # 1 GPU at 1.15x saves 0.1304 GPUs = USD 522.78 < USD 707.25 ops tax
    assert res.net_monthly_saving_usd < 0.0
    assert res.payback_months is None
    assert res.worth_splitting is False
    assert res.min_gpus_for_breakeven > 1.0


def test_aot_amortisation_monotonic_in_fleet_size_and_breakeven_identity() -> None:
    gpu_hr = 4008.0 / 730.0
    small = compute_aot_amortisation(n_gpus=1, efficiency_gain_pct=12.0, gpu_hour_usd=gpu_hr, n_model_variants=6, n_gpu_skus=2)
    large = compute_aot_amortisation(n_gpus=32, efficiency_gain_pct=12.0, gpu_hour_usd=gpu_hr, n_model_variants=6, n_gpu_skus=2)
    assert small.net_monthly_benefit_usd < 0.0
    assert large.net_monthly_benefit_usd > 0.0
    assert small.breakeven_gpus == large.breakeven_gpus
    # Check exact break-even: saving per GPU-mo = (0.12 / 1.12) * 4008 = 429.4286
    expected_be = small.monthly_aot_overhead_usd / ((0.12 / 1.12) * 4008.0)
    assert math.isclose(small.breakeven_gpus, expected_be, abs_tol=0.05)


def test_economics_validation_guards() -> None:
    with pytest.raises(ValueError):
        compute_dual_engine_payback(primary_gpus=0, effective_throughput_uplift=1.2, gpu_hour_usd=5.0)
    with pytest.raises(ValueError):
        compute_aot_amortisation(n_gpus=4, efficiency_gain_pct=0.0, gpu_hour_usd=5.0)


# ---------------------------------------------------------------------------
# 3. TGI -> vLLM / SGLang translator & VRAM check tests
# ---------------------------------------------------------------------------


def test_normalize_tgi_inputs_merges_env_and_cli() -> None:
    merged = normalize_tgi_inputs(
        env_map={"model_id": "org/m1", "max-total-tokens": "8192"},
        cli_args=["--max-batch-prefill-tokens", "4096", "--sharded=true", "--prefix-caching"],
    )
    assert merged["MODEL_ID"] == "org/m1"
    assert merged["MAX_TOTAL_TOKENS"] == "8192"
    assert merged["MAX_BATCH_PREFILL_TOKENS"] == "4096"
    assert merged["SHARDED"] == "true"
    assert merged["PREFIX_CACHING"] == "true"


def test_tgi_to_vllm_clean_translation_and_secret_hygiene() -> None:
    plan = translate_tgi_config(
        target_engine="vllm",
        env_map={
            "MODEL_ID": "google/gemma-4-31b-it-fp8",
            "MAX_TOTAL_TOKENS": "16384",
            "MAX_INPUT_TOKENS": "12288",
            "MAX_BATCH_PREFILL_TOKENS": "8192",
            "MAX_CONCURRENT_REQUESTS": "64",
            "CUDA_MEMORY_FRACTION": "0.90",
            "HF_TOKEN": "hf_super_secret_token",
            "PREFIX_CACHING": "true",
        },
        gpu_vram_gib=74.506,
        weights_gb_total=31.0,
    )
    assert plan.is_safe_to_deploy is True
    assert "vllm" in plan.command and "serve" in plan.command
    assert "--max-model-len" in plan.command and "16384" in plan.command
    assert "--max-num-batched-tokens" in plan.command and "8192" in plan.command
    assert "--gpu-memory-utilization" in plan.command and "0.90" in plan.command
    assert "--enable-prefix-caching" in plan.command
    # Secret hygiene: HF_TOKEN must NEVER leak onto CLI argv
    assert "hf_super_secret_token" not in " ".join(plan.command)
    assert plan.env_vars["HF_TOKEN"] == "hf_super_secret_token"
    # Gateway enforcement must include input cap and HTTP concurrency cap
    assert len(plan.gateway_enforcements) >= 2


def test_tgi_to_sglang_auto_derates_cuda_memory_fraction_trap() -> None:
    plan = translate_tgi_config(
        target_engine="sglang",
        env_map={
            "MODEL_ID": "google/gemma-4-31b-it-fp8",
            "MAX_TOTAL_TOKENS": "16384",
            "CUDA_MEMORY_FRACTION": "0.90",
            "PROMETHEUS_PORT": "9000",
        },
        gpu_vram_gib=74.506,
        weights_gb_total=31.0,
    )
    assert plan.is_safe_to_deploy is True
    idx = plan.command.index("--mem-fraction-static")
    assert plan.command[idx + 1] == "0.84"
    assert "--enable-metrics" in plan.command
    assert any("SEMANTIC TRAP" in w for w in plan.warnings)
    assert plan.memory_check is not None and plan.memory_check.feasible is True


def test_tgi_translator_catches_all_hard_blockers() -> None:
    plan = translate_tgi_config(
        target_engine="vllm",
        env_map={
            "MODEL_ID": "internal/legacy-70b",
            "QUANTIZE": "eetq",
            "SHARDED": "true",
            "MAX_INPUT_TOKENS": "16384",
            "MAX_TOTAL_TOKENS": "16384",
            "TRUST_REMOTE_CODE": "true",
            "MYSTERY_CUSTOM_FLAG": "42",
        },
        strict_osi_airgap=True,
    )
    assert plan.is_safe_to_deploy is False
    joined = "\n".join(plan.blockers)
    assert "eetq" in joined.lower()
    assert "NUM_SHARD" in joined
    assert "MAX_INPUT_TOKENS" in joined
    assert "TRUST_REMOTE_CODE" in joined
    assert "MYSTERY_CUSTOM_FLAG" in joined


def test_tgi_bitsandbytes_warns_on_vllm_and_blocks_on_sglang() -> None:
    env = {"MODEL_ID": "org/m-8b", "QUANTIZE": "bitsandbytes-nf4"}
    vllm_plan = translate_tgi_config("vllm", env_map=env)
    sglang_plan = translate_tgi_config("sglang", env_map=env)

    assert vllm_plan.is_safe_to_deploy is True
    assert any("bitsandbytes" in w.lower() for w in vllm_plan.warnings)
    assert sglang_plan.is_safe_to_deploy is False
    assert any("bitsandbytes" in b.lower() for b in sglang_plan.blockers)


def test_vram_headroom_gb_to_gib_and_sglang_oom_detection() -> None:
    # 31.0 decimal GB = 31e9 / 2^30 = 28.8710 GiB
    safe_vllm = verify_vram_headroom("vllm", 74.506, 31.0, 1, 0.90)
    assert math.isclose(safe_vllm.weights_gib_per_gpu, 28.871, abs_tol=0.005)
    assert safe_vllm.feasible is True

    oom_sglang = verify_vram_headroom("sglang", 74.506, 31.0, 1, 0.96)
    # 0.04 * 74.506 = 2.98 GiB < 4.0 GiB minimum activation headroom -> infeasible!
    assert math.isclose(oom_sglang.activation_headroom_gib_per_gpu, 2.980, abs_tol=0.01)
    assert oom_sglang.feasible is False
    assert any("OOM risk" in w for w in oom_sglang.warnings)


def test_vram_headroom_fails_when_weights_exceed_gpu_pool() -> None:
    # 70 GB weights on a single 74.5 GiB GPU leaves < 4 GiB KV pool
    res = verify_vram_headroom("vllm", 74.506, 70.0, 1, 0.90)
    assert res.feasible is False
    assert any("KV cache pool" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 4. Shadow-traffic & API-contract parity harness tests
# ---------------------------------------------------------------------------


def test_nilgiri_tgi_to_vllm_shadow_detects_422_to_400_shift_as_hold_warnings() -> None:
    samples = build_synthetic_nilgiri_tgi_to_vllm_shadow(n_ok=200, seed=20261243)
    report = evaluate_shadow_parity(
        "Nilgiri TGI -> vLLM", "tgi", "vllm", samples, ParityGateThresholds()
    )
    assert report.ok_requests_compared == 200
    assert report.error_probes_compared == 3
    assert report.candidate_schema_valid_rate == 1.0
    assert report.decision_agreement_rate == 0.995
    assert report.candidate_p95_ttft_ms < report.baseline_p95_ttft_ms
    assert len(report.blocker_diffs) == 0
    assert any(w.category == "http_status_contract_shift" for w in report.warning_diffs)
    assert report.verdict == "HOLD_WARNINGS"


def test_saffron_vllm_to_sglang_clean_passes_and_injected_regression_aborts() -> None:
    clean = evaluate_shadow_parity(
        "Saffron Clean",
        "vllm",
        "sglang",
        build_synthetic_saffron_vllm_vs_sglang_shadow(n_ok=200, inject_fp8_regression=False),
    )
    assert clean.verdict == "PASS_CUTOVER"
    assert clean.candidate_prefix_hit_rate > clean.baseline_prefix_hit_rate + 0.20
    assert clean.candidate_p95_ttft_ms < clean.baseline_p95_ttft_ms
    assert clean.candidate_p95_itl_ms < clean.baseline_p95_itl_ms

    broken = evaluate_shadow_parity(
        "Saffron Regression",
        "vllm",
        "sglang-bad",
        build_synthetic_saffron_vllm_vs_sglang_shadow(n_ok=200, inject_fp8_regression=True),
    )
    assert broken.verdict == "ABORT_ROLLBACK"
    assert any("schema_validity" in g for g in broken.failed_gates)
    assert any("decision_agreement" in g for g in broken.failed_gates)
    assert len(broken.blocker_diffs) > 0


def test_diff_single_response_flags_missing_sse_done_and_legacy_finish_reason() -> None:
    sample = PairedRequestSample(
        request_id="sse-1",
        workload_tag="stream_test",
        is_error_probe=False,
        baseline_status=200,
        candidate_status=200,
        baseline_body={
            "generated_text": '{"ok": true}',
            "details": {"finish_reason": "eos_token", "prefill_tokens": 100, "generated_tokens": 12},
        },
        candidate_body={
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
        },
        baseline_ttft_ms=80.0,
        candidate_ttft_ms=65.0,
        baseline_itl_ms=12.0,
        candidate_itl_ms=10.0,
        required_json_keys=("ok",),
        stream_has_done_sentinel=False,
        stream_has_usage_chunk=False,
    )
    diffs, _ = diff_single_response(sample)
    cats = {d.category: d.severity for d in diffs}
    assert cats["missing_sse_done"] == "BLOCKER"
    assert cats["missing_stream_usage"] == "WARNING"
    assert cats["finish_reason_normalised"] == "WARNING"


def test_parity_harness_catches_token_drift_and_latency_regression() -> None:
    bad_samples = [
        PairedRequestSample(
            request_id=f"drift-{i}",
            workload_tag="triage",
            is_error_probe=False,
            baseline_status=200,
            candidate_status=200,
            baseline_body={
                "choices": [{"message": {"content": '{"q": "a"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
            candidate_body={
                "choices": [{"message": {"content": '{"q": "a"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1080, "completion_tokens": 100},
            },
            baseline_ttft_ms=100.0,
            candidate_ttft_ms=140.0,
            baseline_itl_ms=10.0,
            candidate_itl_ms=10.0,
            required_json_keys=("q",),
            decision_field="q",
        )
        for i in range(10)
    ]
    report = evaluate_shadow_parity("DriftTest", "vllm", "sglang", bad_samples)
    assert report.verdict == "ABORT_ROLLBACK"
    assert any("prompt_token_drift" in g for g in report.failed_gates)
    assert any("p95_ttft_regression" in g for g in report.failed_gates)


# ---------------------------------------------------------------------------
# 5. End-to-end Lab G runner & deterministic summary.json verification
# ---------------------------------------------------------------------------


def test_lab_runner_produces_deterministic_summary_json(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    s1 = run_all(output_path=out1)
    s2 = run_all(output_path=out2)

    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    parsed = json.loads(out1.read_text(encoding="utf-8"))
    assert parsed["unit"] == 43
    assert parsed["section_e_case_verdicts"]["saffron_ledger_adr0043"]["primary_fleet_engine"] == "vllm"
    assert parsed["section_e_case_verdicts"]["saffron_ledger_adr0043"]["high_prefix_tier_engine"] == "sglang"
    assert parsed["section_e_case_verdicts"]["aldermoor_health_data"]["airgap_winner"] == "vllm"
    assert s1["section_d_shadow_parity"]["saffron_fp8_regression_drill"]["verdict"] == "ABORT_ROLLBACK"
