"""Pytest verification suite for Unit 27 (Cheap and free laboratories).

Covers:
- Provenance record construction, canonical SHA-256 tamper detection, pinning enforcement,
  thermal degradation flagging, data-classification residency gates, and secret scanning.
- Billing-quantum cost arithmetic, Poisson renewal preemption math, checkpointed expected
  runtime, budget guardrail TTL derivation, orphan leakage math, and teardown auditing.
- KV-cache binary GiB vs decimal GB arithmetic, GPU VRAM headroom checks, roofline ridge
  points, and small-model proxy transferability verdicts.
- End-to-end Lab 27 runner determinism and summary.json schema invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.freelabs import (
    BillingModel,
    GPU_PROFILES,
    ModelPin,
    ModelSpec,
    RuntimePin,
    TeardownConfig,
    ThermalClockState,
    TransferStatus,
    WorkloadPin,
    assess_proxy_experiment,
    build_experiment_record,
    compute_budget_guardrail,
    compute_checkpointed_expected_time,
    compute_gpu_headroom,
    compute_kv_memory,
    compute_orphan_leakage,
    compute_preemption_expected_cost,
    compute_ridge_point,
    compute_run_cost,
    hash_prompt_set,
    scan_text_for_secrets,
    sha256_hex,
    validate_experiment_record,
    validate_teardown_config,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def _make_valid_record(
    *,
    lab_tier: str = "spot_per_second",
    data_classification: str = "synthetic",
    container_image: str = "vllm/vllm-openai",
    container_digest: str | None = None,
    revision_sha: str | None = None,
    throttled: bool = False,
    temp_celsius: float = 65.0,
    vllm_flags: tuple[str, ...] = ("--dtype", "bfloat16", "--enable-prefix-caching"),
):
    digest_64 = sha256_hex(b"test-digest")
    prompt_hash = hash_prompt_set(["Prompt A", "Prompt B"])
    return build_experiment_record(
        experiment_id="exp-test-001",
        created_utc="2026-12-03T05:00:00Z",
        organisation="Test Org",
        owner="Engineer",
        lab_tier=lab_tier,
        execution_status="NOT_EXECUTED_REMOTE_GPU",
        runtime=RuntimePin(
            container_image=container_image,
            container_digest=container_digest or f"sha256:{digest_64}",
            engine_name="vllm",
            engine_version="0.11.2",
            python_version="3.12.13",
            torch_version="2.7.1+cu128",
            vllm_flags=vllm_flags,
        ),
        model=ModelPin(
            repo_id="Qwen/Qwen2.5-3B-Instruct",
            revision_sha=revision_sha or digest_64[:40],
            quantisation_format="fp16",
            weights_sha256=digest_64,
            tokenizer_sha256=digest_64,
            chat_template_sha256=digest_64,
        ),
        workload=WorkloadPin(
            dataset_name="synthetic_smoke",
            prompt_set_sha256=prompt_hash,
            prompt_count=2,
            seed=20261203,
            max_model_len=8192,
            max_tokens=512,
            data_classification=data_classification,
        ),
        hardware=ThermalClockState(
            gpu_name="NVIDIA L4",
            gpu_arch="Ada Lovelace (SM 8.9)",
            vram_gib=22.5,
            driver_version="570.124.06",
            cuda_version="12.8",
            power_limit_watts=72.0,
            temp_celsius=temp_celsius,
            sm_clock_mhz=2040,
            mem_clock_mhz=6251,
            throttled=throttled,
        ),
    )


# --- Provenance & Governance Tests (1-7) ---


def test_provenance_record_builds_and_validates_deterministically():
    rec1 = _make_valid_record()
    rec2 = _make_valid_record()
    assert rec1.provenance_sha256 == rec2.provenance_sha256
    assert len(rec1.provenance_sha256) == 64
    report = validate_experiment_record(rec1)
    assert report.valid is True
    assert report.thermal_validity == "NOMINAL"
    assert report.errors == ()
    assert report.warnings == ()


def test_provenance_detects_tampering():
    rec = _make_valid_record()
    tampered = type(rec)(**{**rec.__dict__, "owner": "Tampered Owner"})
    report = validate_experiment_record(tampered)
    assert report.valid is False
    assert any("PROVENANCE_DIGEST_MISMATCH" in e for e in report.errors)


def test_provenance_rejects_mutable_tags_and_branch_revisions():
    rec = _make_valid_record(
        container_image="vllm/vllm-openai:latest",
        container_digest="latest",
        revision_sha="main",
    )
    report = validate_experiment_record(rec)
    assert report.valid is False
    assert any("MUTABLE_CONTAINER_TAG" in e for e in report.errors)
    assert any("UNPINNED_CONTAINER_DIGEST" in e for e in report.errors)
    assert any("UNPINNED_MODEL_REVISION" in e for e in report.errors)


def test_data_residency_gate_blocks_client_restricted_on_free_and_spot():
    for tier in ("free_notebook", "spot_per_second", "on_demand_per_second"):
        rec = _make_valid_record(lab_tier=tier, data_classification="client_restricted")
        report = validate_experiment_record(rec)
        assert report.valid is False
        assert any("DATA_RESIDENCY_VIOLATION" in e for e in report.errors)

    # Allowed on air-gapped node
    air_rec = _make_valid_record(
        lab_tier="air_gapped_node", data_classification="client_restricted"
    )
    assert validate_experiment_record(air_rec).valid is True


def test_ephemeral_notebook_blocks_internal_non_client_data():
    rec = _make_valid_record(
        lab_tier="free_notebook", data_classification="internal_non_client"
    )
    report = validate_experiment_record(rec)
    assert report.valid is False
    assert any("EPHEMERAL_NOTEBOOK_EXPOSURE" in e for e in report.errors)


def test_thermal_throttling_marks_record_degraded():
    rec = _make_valid_record(throttled=True, temp_celsius=85.0)
    report = validate_experiment_record(rec)
    assert report.valid is True
    assert report.thermal_validity == "DEGRADED"
    assert any("THERMAL_OR_POWER_THROTTLE" in w for w in report.warnings)


def test_secret_scanner_detects_credentials_and_blocks_flag_leaks():
    sample = (
        "HF_TOKEN=hf_1234567890abcdefghijklmnop\n"
        "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz1234\n"
        "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload\n"
    )
    findings = scan_text_for_secrets(sample)
    rules = {f.rule_name for f in findings}
    assert {
        "huggingface_token",
        "openai_or_anthropic_key",
        "aws_access_key_id",
        "inline_bearer_secret",
    }.issubset(rules)

    # Secret passed inside vLLM flags must fail validation
    leaky_rec = _make_valid_record(
        vllm_flags=("--api-key", "sk-proj-abcdefghijklmnopqrstuvwxyz1234")
    )
    report = validate_experiment_record(leaky_rec)
    assert report.valid is False
    assert any("SECRET_IN_RUNTIME_FLAGS" in e for e in report.errors)


# --- Budget, Preemption, Orphan Leakage & Teardown Tests (8-15) ---


def test_billing_quantum_rounding_and_efficiency():
    per_sec = BillingModel("spot", hourly_rate_usd=1.95, billing_quantum_seconds=1, minimum_bill_seconds=60)
    hourly = BillingModel("hourly", hourly_rate_usd=3.85, billing_quantum_seconds=3600, minimum_bill_seconds=3600)

    r_sec = compute_run_cost(
        setup_seconds=120, model_load_seconds=120, experiment_seconds=420, teardown_seconds=60,
        billing=per_sec, fx_inr_per_usd=90.0,
    )
    r_hr = compute_run_cost(
        setup_seconds=120, model_load_seconds=120, experiment_seconds=420, teardown_seconds=60,
        billing=hourly, fx_inr_per_usd=90.0,
    )
    assert r_sec.billed_seconds == 720
    assert r_sec.compute_cost_usd == pytest.approx(0.39, abs=1e-6)
    assert r_sec.billing_efficiency == 1.0
    assert r_hr.billed_seconds == 3600
    assert r_hr.billing_waste_seconds == 2880
    assert r_hr.billing_efficiency == pytest.approx(0.2, abs=1e-6)
    assert r_hr.compute_cost_usd == pytest.approx(3.85, abs=1e-6)


def test_billing_minimum_floor_enforced_for_tiny_runs():
    bm = BillingModel("spot", hourly_rate_usd=1.80, billing_quantum_seconds=1, minimum_bill_seconds=60)
    rc = compute_run_cost(
        setup_seconds=10, model_load_seconds=5, experiment_seconds=10, teardown_seconds=5,
        billing=bm,
    )
    assert rc.actual_seconds == 30
    assert rc.billed_seconds == 60
    assert rc.billing_waste_seconds == 30
    assert rc.compute_cost_usd == pytest.approx(0.03, abs=1e-6)


def test_preemption_renewal_formula_matches_closed_form():
    # D = 2 h, lambda = 0.25 / h -> E[T] = (exp(0.5) - 1) / 0.25 hours
    rep = compute_preemption_expected_cost(
        attempt_seconds=7200.0,
        hazard_per_hour=0.25,
        hourly_rate_usd=2.00,
        fx_inr_per_usd=90.0,
    )
    expected_hours = (math.exp(0.5) - 1.0) / 0.25
    assert rep.survival_probability == pytest.approx(math.exp(-0.5), abs=1e-5)
    assert rep.expected_total_seconds == pytest.approx(expected_hours * 3600.0, abs=0.05)
    assert rep.expected_cost_usd == pytest.approx(expected_hours * 2.00, abs=1e-4)

    # Zero hazard reduces cleanly to deterministic attempt_seconds
    rep0 = compute_preemption_expected_cost(
        attempt_seconds=3600.0, hazard_per_hour=0.0, hourly_rate_usd=2.00
    )
    assert rep0.expected_total_seconds == 3600.0
    assert rep0.overhead_multiplier == 1.0


def test_checkpointing_substantially_reduces_expected_time_under_high_hazard():
    no_ckpt = compute_preemption_expected_cost(
        attempt_seconds=14400.0 + 180.0,
        hazard_per_hour=0.25,
        hourly_rate_usd=1.95,
    ).expected_total_seconds
    with_ckpt = compute_checkpointed_expected_time(
        total_work_seconds=14400.0,
        checkpoint_interval_seconds=1800.0,  # 30 min
        checkpoint_save_seconds=45.0,
        resume_boot_seconds=180.0,
        hazard_per_hour=0.25,
    )
    assert with_ckpt < no_ckpt * 0.70
    assert with_ckpt > 14400.0  # cannot be faster than pure work


def test_budget_guardrail_saffron_rs200_arithmetic():
    spot_l4 = BillingModel("l4", hourly_rate_usd=0.42)
    g = compute_budget_guardrail(
        budget_inr=200.0, billing=spot_l4, sweep_duration_seconds=900, fx_inr_per_usd=90.0
    )
    assert g.budget_usd == pytest.approx(200.0 / 90.0, abs=1e-4)
    # 2.22222 / 0.42 * 3600 = 19,047.6 s -> floor 19,047 s
    assert g.max_compute_seconds == 19047
    assert g.safe_ttl_seconds == int(math.floor(19047 * 0.90))
    assert g.soft_alarm_seconds < g.hard_drain_seconds < g.safe_ttl_seconds
    assert g.complete_sweeps_possible == 19


def test_orphan_leakage_arithmetic():
    rep = compute_orphan_leakage(
        orphan_gpu_hours=63.0,
        gpu_hourly_rate_usd=1.95,
        orphan_volume_gib=250.0,
        orphan_volume_days=3.0,
        volume_rate_usd_per_gib_month=0.10,
        fx_inr_per_usd=90.0,
        reference_budget_inr=200.0,
    )
    assert rep.orphan_gpu_cost_usd == pytest.approx(122.85, abs=1e-4)
    assert rep.orphan_volume_cost_usd == pytest.approx(2.50, abs=1e-4)
    assert rep.total_leakage_usd == pytest.approx(125.35, abs=1e-4)
    assert rep.total_leakage_inr == pytest.approx(11281.50, abs=1e-2)
    assert rep.multiple_of_budget == pytest.approx(56.41, abs=1e-2)


def test_teardown_validator_passes_safe_config_and_rejects_unsafe():
    spot_h100 = BillingModel("h100", hourly_rate_usd=1.95)
    good = TeardownConfig(
        auto_shutdown_seconds=3600,
        idle_watchdog_enabled=True,
        idle_gpu_util_threshold_pct=5.0,
        idle_grace_seconds=600,
        weights_on_ephemeral_disk=True,
        artifacts_on_persistent_store=True,
        delete_volume_on_termination=True,
        budget_alarm_usd=1.75,
        hard_budget_cap_usd=2.2222,
        teardown_trap_registered=True,
        uses_short_lived_token=True,
    )
    res_good = validate_teardown_config(good, spot_h100)
    assert res_good.passed is True
    assert res_good.worst_case_compute_usd == pytest.approx(1.95, abs=1e-4)

    # TTL exceeds budget cap
    too_long = TeardownConfig(**{**good.__dict__, "auto_shutdown_seconds": 7200})
    res_bad = validate_teardown_config(too_long, spot_h100)
    assert res_bad.passed is False
    assert any("TTL_EXCEEDS_BUDGET_CAP" in e for e in res_bad.errors)


def test_budget_invalid_inputs_raise_value_error():
    bm = BillingModel("spot", hourly_rate_usd=1.0)
    with pytest.raises(ValueError):
        compute_run_cost(
            setup_seconds=-1, model_load_seconds=0, experiment_seconds=10, teardown_seconds=0, billing=bm
        )
    with pytest.raises(ValueError):
        compute_preemption_expected_cost(attempt_seconds=0, hazard_per_hour=0.1, hourly_rate_usd=1.0)
    with pytest.raises(ValueError):
        compute_budget_guardrail(budget_inr=-50, billing=bm, sweep_duration_seconds=600)


# --- Proxy Scaling, KV Memory & GPU Headroom Tests (16-20) ---


def test_kv_memory_binary_gib_vs_decimal_gb_exact():
    # Llama-3.1-8B: L=32, n_kv=8, d_head=128, FP16 (2 B) -> 2*32*8*128*2 = 131,072 B/tok (128 KiB)
    # 8,192 tokens * 4 batch = 32,768 tokens -> 4,294,967,296 B = exact 4.0 GiB = 4.294967 GB
    res = compute_kv_memory(
        num_layers=32, num_kv_heads=8, head_dim=128, seq_len=8192, batch_size=4, kv_dtype_bytes=2.0
    )
    assert res.bytes_per_token == 131_072
    assert res.total_bytes == 4_294_967_296
    assert res.total_gib == pytest.approx(4.0, abs=1e-6)
    assert res.total_gb == pytest.approx(4.294967, abs=1e-5)
    assert res.vllm_blocks_needed == 2048


def test_gpu_headroom_8b_fp16_fails_on_t4_but_awq4_fits():
    m_fp16 = ModelSpec("8B-FP16", 8.03, False, 32, 8, 128, weights_dtype_bytes=2.0)
    m_awq4 = ModelSpec("8B-AWQ4", 8.03, False, 32, 8, 128, weights_dtype_bytes=0.55)

    h_t4_fp16 = compute_gpu_headroom(gpu=GPU_PROFILES["t4_16g"], model=m_fp16, context_length=8192)
    h_t4_awq4 = compute_gpu_headroom(gpu=GPU_PROFILES["t4_16g"], model=m_awq4, context_length=8192)
    h_l4_fp16 = compute_gpu_headroom(gpu=GPU_PROFILES["l4_24g"], model=m_fp16, context_length=8192)

    assert h_t4_fp16.fits is False
    assert h_t4_fp16.available_kv_gib < 0
    assert h_t4_awq4.fits is True
    assert h_t4_awq4.max_concurrent_seqs_at_ctx == 8
    assert h_l4_fp16.fits is True
    assert h_l4_fp16.max_concurrent_seqs_at_ctx >= 3


def test_ridge_points_reflect_hardware_architecture():
    t4_i = compute_ridge_point(GPU_PROFILES["t4_16g"])
    l4_i = compute_ridge_point(GPU_PROFILES["l4_24g"])
    h100_i = compute_ridge_point(GPU_PROFILES["h100_sxm_80g"])
    assert t4_i == pytest.approx(203.12, abs=0.05)
    assert l4_i == pytest.approx(403.33, abs=0.05)
    assert h100_i == pytest.approx(295.22, abs=0.05)


def test_proxy_assessment_distinguishes_transferable_vs_non_scaling_claims():
    proxy = ModelSpec("Qwen2.5-3B", 3.09, False, 36, 2, 128, 2.0)
    target = ModelSpec("gpt-oss-120b", 120.0, True, 36, 8, 64, 0.58)

    report = assess_proxy_experiment(
        proxy_gpu_key="t4_16g",
        target_gpu_key="h100_sxm_80g",
        proxy_model=proxy,
        target_model=target,
        target_tp=4,
        claims=[
            "paged_attention_block_allocation",
            "guided_json_decoding",
            "tensor_parallel_allreduce",
            "moe_expert_routing_imbalance",
            "emergent_reasoning_and_accuracy",
            "fp8_kernel_numerical_fidelity",
        ],
    )
    by_name = {v.phenomenon: v.status for v in report.verdicts}
    assert by_name["paged_attention_block_allocation"] == TransferStatus.VALID_DIRECT
    assert by_name["guided_json_decoding"] == TransferStatus.VALID_DIRECT
    assert by_name["tensor_parallel_allreduce"] == TransferStatus.INVALID_DOES_NOT_SCALE
    assert by_name["moe_expert_routing_imbalance"] == TransferStatus.INVALID_DOES_NOT_SCALE
    assert by_name["emergent_reasoning_and_accuracy"] == TransferStatus.INVALID_DOES_NOT_SCALE
    assert by_name["fp8_kernel_numerical_fidelity"] == TransferStatus.INVALID_DOES_NOT_SCALE
    assert report.all_claims_transferable is False
    assert any("BF16_UNSUPPORTED_ON_PROXY" in w for w in report.hardware_warnings)
    assert any("FLASH_ATTN_2_UNSUPPORTED_ON_PROXY" in w for w in report.hardware_warnings)
    assert any("DENSE_PROXY_FOR_MOE_TARGET" in w for w in report.hardware_warnings)
    assert any("SINGLE_GPU_PROXY_FOR_TP4" in w for w in report.hardware_warnings)


def test_proxy_assessment_passes_when_only_valid_serving_mechanics_claimed():
    proxy = ModelSpec("Llama-8B", 8.03, False, 32, 8, 128, 2.0)
    target = ModelSpec("Gemma-31B", 30.7, False, 60, 8, 256, 1.0)
    report = assess_proxy_experiment(
        proxy_gpu_key="l4_24g",
        target_gpu_key="h100_sxm_80g",
        proxy_model=proxy,
        target_model=target,
        target_tp=1,
        claims=[
            "paged_attention_block_allocation",
            "continuous_batching_scheduler",
            "guided_json_decoding",
            "prefix_caching_eviction",
            "kv_cache_capacity_concurrency",
        ],
    )
    assert report.all_claims_transferable is True
    assert report.hardware_warnings == ()


# --- End-to-End Lab 27 Runner & Output Schema Tests (21-22) ---


def test_lab_runner_cli_executes_and_writes_deterministic_summary():
    runner = CODE_ROOT / "labs" / "ch27" / "run_ch27.py"
    summary_path = CODE_ROOT / "runs" / "ch27" / "summary.json"

    proc1 = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc1.stdout
    first_bytes = summary_path.read_bytes()

    proc2 = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc2.returncode == 0
    second_bytes = summary_path.read_bytes()
    assert first_bytes == second_bytes


def test_lab_summary_json_invariants():
    summary_path = CODE_ROOT / "runs" / "ch27" / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 27
    assert data["execution_tier"] == "T0_CPU"
    assert "NOT EXECUTED" in data["remote_gpu_lab_27_1_status"]
    assert data["saffron_rs200_budget"]["combined_cost_inr"] < 200.0
    assert data["provenance_and_governance"]["saffron_validation"]["valid"] is True
    assert data["provenance_and_governance"]["nilgiri_validation"]["thermal_validity"] == "DEGRADED"
    assert data["provenance_and_governance"]["aldermoor_negative_test_validation"]["valid"] is False
    assert len(data["provenance_and_governance"]["leaky_notebook_secret_findings"]) == 3
    assert data["orphan_leakage_and_teardown"]["good_teardown_audit"]["passed"] is True
    assert data["orphan_leakage_and_teardown"]["bad_teardown_audit"]["passed"] is False
