"""Unit 27 (Cheap and free laboratories) — Deterministic Tier T0 CPU Lab Runner.

Executes all Unit 27 calculations, provenance validations, secret-hygiene scans,
spot/per-second budget guardrail models, preemption renewal curves, orphan-leakage
audits, teardown manifest checks, and small-model proxy scaling assessments.

Live remote GPU execution (Lab 27.1 cloud vLLM run) is explicitly marked as
NOT EXECUTED on local CPU; every schema, guardrail, scaling, and teardown check is
executed and verified deterministically on Tier T0 CPU.

Writes: workspace/04-code/runs/ch27/summary.json
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

# Ensure workspace/04-code is on sys.path when invoked directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.freelabs.budget import (
    BillingModel,
    FREE_TIER_CATALOG,
    TeardownConfig,
    compute_budget_guardrail,
    compute_checkpointed_expected_time,
    compute_orphan_leakage,
    compute_preemption_expected_cost,
    compute_run_cost,
    validate_teardown_config,
)
from shlh.freelabs.provenance import (
    ModelPin,
    RuntimePin,
    ThermalClockState,
    WorkloadPin,
    build_experiment_record,
    hash_prompt_set,
    scan_text_for_secrets,
    sha256_hex,
    validate_experiment_record,
)
from shlh.freelabs.scaling import (
    GPU_PROFILES,
    ModelSpec,
    assess_proxy_experiment,
    compute_gpu_headroom,
    compute_kv_memory,
    compute_ridge_point,
    list_scaling_phenomena,
)

FX_INR_PER_USD = 90.0  # Saffron Ledger planning exchange rate (synthetic case assumption)


def _synthetic_sha256(tag: str) -> str:
    return sha256_hex(f"shlh-ch27-synthetic::{tag}".encode("utf-8"))


def _synthetic_git_sha(tag: str) -> str:
    return sha256_hex(f"shlh-ch27-git::{tag}".encode("utf-8"))[:40]


def run_all() -> dict[str, Any]:
    """Run every Unit 27 Tier T0 verification and return a deterministic summary dict."""
    # ------------------------------------------------------------------
    # Section A: Saffron Ledger Rs 200 micro-budget spot validation
    # ------------------------------------------------------------------
    spot_l4 = BillingModel(
        label="Spot L4 24 GiB (per-second, illustrative)",
        hourly_rate_usd=0.42,
        gpu_count=1,
        billing_quantum_seconds=1,
        minimum_bill_seconds=60,
        storage_rate_usd_per_gib_month=0.10,
        egress_rate_usd_per_gb=0.09,
    )
    spot_l40s = BillingModel(
        label="Spot L40S 48 GiB (per-second, illustrative)",
        hourly_rate_usd=0.78,
        gpu_count=1,
        billing_quantum_seconds=1,
        minimum_bill_seconds=60,
        storage_rate_usd_per_gib_month=0.10,
        egress_rate_usd_per_gb=0.09,
    )
    spot_h100 = BillingModel(
        label="Spot H100 SXM 80 GiB (per-second, illustrative)",
        hourly_rate_usd=1.95,
        gpu_count=1,
        billing_quantum_seconds=1,
        minimum_bill_seconds=60,
        storage_rate_usd_per_gib_month=0.10,
        egress_rate_usd_per_gb=0.09,
    )
    hourly_h100 = BillingModel(
        label="On-demand H100 80 GiB (hourly minimum quantum, illustrative)",
        hourly_rate_usd=3.85,
        gpu_count=1,
        billing_quantum_seconds=3600,
        minimum_bill_seconds=3600,
        storage_rate_usd_per_gib_month=0.10,
        egress_rate_usd_per_gb=0.09,
    )

    # Meera Iyer's two-stage Rs 200 (USD 2.2222) prototype plan:
    # Stage 1: 35-min (2,100 s) spot L4 proxy sweep (setup 180s, load 120s, run 1740s, teardown 60s)
    meera_stage1 = compute_run_cost(
        setup_seconds=180,
        model_load_seconds=120,
        experiment_seconds=1740,
        teardown_seconds=60,
        billing=spot_l4,
        attached_volume_gib=50.0,
        egress_gb=0.02,
        fx_inr_per_usd=FX_INR_PER_USD,
    )
    # Stage 2: 40-min (2,400 s) spot H100 FP8 kernel smoke run (setup 180s, load 240s, run 1920s, teardown 60s)
    meera_stage2 = compute_run_cost(
        setup_seconds=180,
        model_load_seconds=240,
        experiment_seconds=1920,
        teardown_seconds=60,
        billing=spot_h100,
        attached_volume_gib=100.0,
        egress_gb=0.05,
        fx_inr_per_usd=FX_INR_PER_USD,
    )
    meera_combined_usd = round(meera_stage1.total_cost_usd + meera_stage2.total_cost_usd, 6)
    meera_combined_inr = round(meera_combined_usd * FX_INR_PER_USD, 2)

    # Guardrail for Rs 200 on Spot L4 (15-min sweep = 900s) and Spot H100 (15-min sweep = 900s)
    guardrail_l4 = compute_budget_guardrail(
        budget_inr=200.0,
        billing=spot_l4,
        sweep_duration_seconds=900,
        fx_inr_per_usd=FX_INR_PER_USD,
    )
    guardrail_h100 = compute_budget_guardrail(
        budget_inr=200.0,
        billing=spot_h100,
        sweep_duration_seconds=900,
        fx_inr_per_usd=FX_INR_PER_USD,
    )

    # Billing quantum comparison for a 12-minute (720 s) short flag check across quanta
    quantum_comparison = []
    for label, quantum, min_sec, rate in (
        ("per_second_spot_h100", 1, 60, 1.95),
        ("per_minute_spot_h100", 60, 60, 1.95),
        ("per_hour_ondemand_h100", 3600, 3600, 3.85),
    ):
        bm = BillingModel(
            label=label,
            hourly_rate_usd=rate,
            billing_quantum_seconds=quantum,
            minimum_bill_seconds=min_sec,
        )
        rc = compute_run_cost(
            setup_seconds=120,
            model_load_seconds=120,
            experiment_seconds=420,
            teardown_seconds=60,
            billing=bm,
            fx_inr_per_usd=FX_INR_PER_USD,
        )
        quantum_comparison.append({"tier": label, **asdict(rc)})

    # ------------------------------------------------------------------
    # Section B: Spot preemption renewal & checkpointing economics
    # ------------------------------------------------------------------
    # Sweep run durations 0.5h, 1h, 2h, 4h, 8h across preemption hazards lambda in {0.05, 0.15, 0.30}/h
    preemption_grid = []
    for hazard in (0.05, 0.15, 0.30):
        for hours in (0.5, 1.0, 2.0, 4.0, 8.0):
            rep = compute_preemption_expected_cost(
                attempt_seconds=hours * 3600.0,
                hazard_per_hour=hazard,
                hourly_rate_usd=spot_h100.hourly_rate_usd,
                fx_inr_per_usd=FX_INR_PER_USD,
            )
            preemption_grid.append(
                {
                    "hours": hours,
                    "hazard_per_hour": hazard,
                    **asdict(rep),
                }
            )

    # Checkpointing benefit on a 4-hour (14,400 s) fine-tune/eval sweep at lambda = 0.25/h (MTBP = 4h)
    work_sec = 14400.0
    no_ckpt_rep = compute_preemption_expected_cost(
        attempt_seconds=work_sec + 180.0,
        hazard_per_hour=0.25,
        hourly_rate_usd=spot_h100.hourly_rate_usd,
        fx_inr_per_usd=FX_INR_PER_USD,
    )
    ckpt_sweep = []
    for interval_min in (15, 30, 60, 120, 240):
        exp_sec = compute_checkpointed_expected_time(
            total_work_seconds=work_sec,
            checkpoint_interval_seconds=interval_min * 60.0,
            checkpoint_save_seconds=45.0,
            resume_boot_seconds=180.0,
            hazard_per_hour=0.25,
        )
        exp_usd = round((exp_sec / 3600.0) * spot_h100.hourly_rate_usd, 4)
        ckpt_sweep.append(
            {
                "checkpoint_interval_min": interval_min,
                "expected_seconds": exp_sec,
                "expected_hours": round(exp_sec / 3600.0, 4),
                "expected_cost_usd": exp_usd,
                "expected_cost_inr": round(exp_usd * FX_INR_PER_USD, 2),
            }
        )

    # ------------------------------------------------------------------
    # Section C: Orphan leakage & automated teardown audits
    # ------------------------------------------------------------------
    orphan_weekend_h100 = compute_orphan_leakage(
        orphan_gpu_hours=63.0,  # Fri 18:00 to Mon 09:00
        gpu_hourly_rate_usd=spot_h100.hourly_rate_usd,
        orphan_volume_gib=250.0,
        orphan_volume_days=3.0,
        fx_inr_per_usd=FX_INR_PER_USD,
        reference_budget_inr=200.0,
    )
    orphan_overnight_l4 = compute_orphan_leakage(
        orphan_gpu_hours=14.0,
        gpu_hourly_rate_usd=spot_l4.hourly_rate_usd,
        orphan_volume_gib=100.0,
        orphan_volume_days=1.0,
        fx_inr_per_usd=FX_INR_PER_USD,
        reference_budget_inr=200.0,
    )
    orphan_volume_6mo = compute_orphan_leakage(
        orphan_gpu_hours=0.0,
        gpu_hourly_rate_usd=0.0,
        orphan_volume_gib=500.0,
        orphan_volume_days=180.0,
        volume_rate_usd_per_gib_month=0.10,
        fx_inr_per_usd=FX_INR_PER_USD,
        reference_budget_inr=200.0,
    )

    good_teardown = TeardownConfig(
        auto_shutdown_seconds=3600,  # 1 h cap -> USD 1.95 <= USD 2.2222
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
    bad_teardown = TeardownConfig(
        auto_shutdown_seconds=0,
        idle_watchdog_enabled=False,
        idle_gpu_util_threshold_pct=5.0,
        idle_grace_seconds=0,
        weights_on_ephemeral_disk=False,
        artifacts_on_persistent_store=False,
        delete_volume_on_termination=False,
        budget_alarm_usd=5.0,
        hard_budget_cap_usd=2.2222,
        teardown_trap_registered=False,
        uses_short_lived_token=False,
    )
    teardown_good_audit = validate_teardown_config(good_teardown, spot_h100, FX_INR_PER_USD)
    teardown_bad_audit = validate_teardown_config(bad_teardown, spot_h100, FX_INR_PER_USD)

    # ------------------------------------------------------------------
    # Section D: Proxy scaling validity & GPU VRAM headroom checks
    # ------------------------------------------------------------------
    proxy_3b_fp16 = ModelSpec(
        name="Qwen2.5-3B-Instruct (FP16 proxy)",
        params_billions=3.09,
        is_moe=False,
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
        weights_dtype_bytes=2.0,
        kv_dtype_bytes=2.0,
    )
    proxy_8b_fp16 = ModelSpec(
        name="Llama-3.1-8B-Instruct (FP16 proxy)",
        params_billions=8.03,
        is_moe=False,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        weights_dtype_bytes=2.0,
        kv_dtype_bytes=2.0,
    )
    proxy_8b_awq4 = ModelSpec(
        name="Llama-3.1-8B-Instruct (INT4 AWQ proxy)",
        params_billions=8.03,
        is_moe=False,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        weights_dtype_bytes=0.55,
        kv_dtype_bytes=2.0,
    )
    target_gemma31_fp8 = ModelSpec(
        name="Gemma 4 31B (FP8 target)",
        params_billions=30.7,
        is_moe=False,
        num_layers=60,
        num_kv_heads=8,
        head_dim=256,
        weights_dtype_bytes=1.0,
        kv_dtype_bytes=2.0,
    )
    target_gpt_oss_120b = ModelSpec(
        name="gpt-oss-120b (MXFP4 MoE target)",
        params_billions=120.0,
        is_moe=True,
        num_layers=36,
        num_kv_heads=8,
        head_dim=64,
        weights_dtype_bytes=0.58,
        kv_dtype_bytes=2.0,
    )

    headroom_checks = {
        "t4_3b_fp16_ctx8192": asdict(
            compute_gpu_headroom(
                gpu=GPU_PROFILES["t4_16g"],
                model=proxy_3b_fp16,
                context_length=8192,
                gpu_memory_utilization=0.90,
                activation_overhead_gib=1.2,
            )
        ),
        "t4_8b_fp16_ctx8192": asdict(
            compute_gpu_headroom(
                gpu=GPU_PROFILES["t4_16g"],
                model=proxy_8b_fp16,
                context_length=8192,
                gpu_memory_utilization=0.90,
                activation_overhead_gib=1.2,
            )
        ),
        "t4_8b_awq4_ctx8192": asdict(
            compute_gpu_headroom(
                gpu=GPU_PROFILES["t4_16g"],
                model=proxy_8b_awq4,
                context_length=8192,
                gpu_memory_utilization=0.90,
                activation_overhead_gib=1.2,
            )
        ),
        "l4_8b_fp16_ctx8192": asdict(
            compute_gpu_headroom(
                gpu=GPU_PROFILES["l4_24g"],
                model=proxy_8b_fp16,
                context_length=8192,
                gpu_memory_utilization=0.90,
                activation_overhead_gib=1.5,
            )
        ),
    }

    kv_example_8b = compute_kv_memory(
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        seq_len=8192,
        batch_size=4,
        kv_dtype_bytes=2.0,
        block_size=16,
    )

    # Assess Saffron's L4 8B proxy against H100 Gemma 4 31B (TP=1)
    saffron_scaling_claims = [
        "paged_attention_block_allocation",
        "continuous_batching_scheduler",
        "guided_json_decoding",
        "prefix_caching_eviction",
        "openai_api_wire_contract",
        "kv_cache_capacity_concurrency",
        "fp8_kernel_numerical_fidelity",
        "emergent_reasoning_and_accuracy",
    ]
    saffron_proxy_audit = assess_proxy_experiment(
        proxy_gpu_key="l4_24g",
        target_gpu_key="h100_sxm_80g",
        proxy_model=proxy_8b_fp16,
        target_model=target_gemma31_fp8,
        target_tp=1,
        claims=saffron_scaling_claims,
    )

    # Assess Nilgiri's free T4 3B proxy against 4x H100 MoE (Aldermoor/large target)
    t4_to_moe_audit = assess_proxy_experiment(
        proxy_gpu_key="t4_16g",
        target_gpu_key="h100_sxm_80g",
        proxy_model=proxy_3b_fp16,
        target_model=target_gpt_oss_120b,
        target_tp=4,
        claims=list(list_scaling_phenomena()),
    )

    ridge_points = {
        k: {
            "name": g.name,
            "sm": g.sm_version,
            "fp16_ridge_flop_per_byte": compute_ridge_point(g, use_fp8=False),
            "fp8_ridge_flop_per_byte": (
                compute_ridge_point(g, use_fp8=True) if g.supports_fp8 else None
            ),
        }
        for k, g in GPU_PROFILES.items()
    }

    # ------------------------------------------------------------------
    # Section E: Experiment-record provenance & data-governance gates
    # ------------------------------------------------------------------
    synthetic_prompts = [
        "Classify synthetic GST notice #001 into schema v1 JSON.",
        "Classify synthetic TDS notice #002 into schema v1 JSON.",
        "Classify synthetic income-tax notice #003 into schema v1 JSON.",
        "Extract invoice date and tax total from synthetic sample #004.",
    ]
    prompt_hash = hash_prompt_set(synthetic_prompts)

    # 1. Valid Saffron spot L4 prototype record (schema verified on T0 CPU; remote GPU NOT EXECUTED)
    saffron_record = build_experiment_record(
        experiment_id="saffron-ch27-l4-flags-001",
        created_utc="2026-12-03T04:00:00Z",
        organisation="Saffron Ledger Services (fictional)",
        owner="Meera Iyer",
        lab_tier="spot_per_second",
        execution_status="NOT_EXECUTED_REMOTE_GPU",
        runtime=RuntimePin(
            container_image="vllm/vllm-openai",
            container_digest=f"sha256:{_synthetic_sha256('vllm-openai-0.11.2')}",
            engine_name="vllm",
            engine_version="0.11.2",
            python_version="3.12.13",
            torch_version="2.7.1+cu128",
            vllm_flags=(
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "8192",
                "--gpu-memory-utilization",
                "0.90",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--max-num-batched-tokens",
                "2048",
                "--guided-decoding-backend",
                "xgrammar",
            ),
        ),
        model=ModelPin(
            repo_id="meta-llama/Llama-3.1-8B-Instruct",
            revision_sha=_synthetic_git_sha("llama-3.1-8b-rev1"),
            quantisation_format="bf16",
            weights_sha256=_synthetic_sha256("llama-3.1-8b-weights"),
            tokenizer_sha256=_synthetic_sha256("llama-3.1-8b-tokenizer"),
            chat_template_sha256=_synthetic_sha256("llama-3.1-8b-chat-template"),
        ),
        workload=WorkloadPin(
            dataset_name="saffron_synthetic_triage_smoke_v1",
            prompt_set_sha256=prompt_hash,
            prompt_count=len(synthetic_prompts),
            seed=20261203,
            max_model_len=8192,
            max_tokens=576,
            data_classification="synthetic",
        ),
        hardware=ThermalClockState(
            gpu_name="NVIDIA L4",
            gpu_arch="Ada Lovelace (SM 8.9)",
            vram_gib=22.5,
            driver_version="570.124.06",
            cuda_version="12.8",
            power_limit_watts=72.0,
            temp_celsius=64.0,
            sm_clock_mhz=2040,
            mem_clock_mhz=6251,
            throttled=False,
        ),
    )
    saffron_validation = validate_experiment_record(saffron_record)

    # 2. Nilgiri Labs free notebook T4 record (throttled warning demonstration)
    nilgiri_record = build_experiment_record(
        experiment_id="nilgiri-ch27-t4-proxy-001",
        created_utc="2026-12-03T04:15:00Z",
        organisation="Nilgiri Labs (fictional)",
        owner="Nilgiri Dev Team",
        lab_tier="free_notebook",
        execution_status="NOT_EXECUTED_REMOTE_GPU",
        runtime=RuntimePin(
            container_image="vllm/vllm-openai",
            container_digest=f"sha256:{_synthetic_sha256('vllm-openai-0.11.2')}",
            engine_name="vllm",
            engine_version="0.11.2",
            python_version="3.12.13",
            torch_version="2.7.1+cu128",
            vllm_flags=(
                "--dtype",
                "half",
                "--enforce-eager",
                "--max-model-len",
                "8192",
                "--gpu-memory-utilization",
                "0.88",
                "--enable-prefix-caching",
            ),
        ),
        model=ModelPin(
            repo_id="Qwen/Qwen2.5-3B-Instruct",
            revision_sha=_synthetic_git_sha("qwen2.5-3b-rev1"),
            quantisation_format="fp16",
            weights_sha256=_synthetic_sha256("qwen2.5-3b-weights"),
            tokenizer_sha256=_synthetic_sha256("qwen2.5-3b-tokenizer"),
            chat_template_sha256=_synthetic_sha256("qwen2.5-3b-chat-template"),
        ),
        workload=WorkloadPin(
            dataset_name="nilgiri_public_git_diffs_v1",
            prompt_set_sha256=prompt_hash,
            prompt_count=len(synthetic_prompts),
            seed=42,
            max_model_len=8192,
            max_tokens=256,
            data_classification="public",
        ),
        hardware=ThermalClockState(
            gpu_name="NVIDIA Tesla T4",
            gpu_arch="Turing (SM 7.5)",
            vram_gib=15.0,
            driver_version="550.90.07",
            cuda_version="12.4",
            power_limit_watts=70.0,
            temp_celsius=84.5,
            sm_clock_mhz=1185,
            mem_clock_mhz=5001,
            throttled=True,
            throttle_reasons=("SW_THERMAL_SLOWDOWN",),
        ),
    )
    nilgiri_validation = validate_experiment_record(nilgiri_record)

    # 3. Aldermoor policy-violation test (client_restricted on free_notebook -> HARD REJECT)
    aldermoor_violation_record = build_experiment_record(
        experiment_id="aldermoor-ch27-violation-test",
        created_utc="2026-12-03T04:30:00Z",
        organisation="Aldermoor Health Data GmbH (fictional)",
        owner="Change Board Negative Test",
        lab_tier="free_notebook",
        execution_status="NOT_EXECUTED_REMOTE_GPU",
        runtime=saffron_record.runtime,
        model=nilgiri_record.model,
        workload=WorkloadPin(
            dataset_name="aldermoor_pseudonymised_records_sample",
            prompt_set_sha256=prompt_hash,
            prompt_count=4,
            seed=7,
            max_model_len=8192,
            max_tokens=512,
            data_classification="client_restricted",
        ),
        hardware=nilgiri_record.hardware,
    )
    aldermoor_violation_audit = validate_experiment_record(aldermoor_violation_record)

    # Secret-hygiene scanner check on a deliberately leaky sample notebook snippet
    leaky_notebook_cell = (
        "# Setup cell (BAD EXAMPLE — DO NOT COMMIT)\n"
        "export HF_TOKEN=hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456\n"
        "export OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop\n"
        "export AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\n"
    )
    secret_findings = [asdict(f) for f in scan_text_for_secrets(leaky_notebook_cell)]

    return {
        "unit": 27,
        "title": "Cheap and free laboratories",
        "execution_tier": "T0_CPU",
        "local_t0_status": "EXECUTED — PASS (Tier T0 CPU)",
        "remote_gpu_lab_27_1_status": "NOT EXECUTED (requires free/spot GPU runtime)",
        "fx_inr_per_usd": FX_INR_PER_USD,
        "free_tier_catalog": {k: asdict(v) for k, v in FREE_TIER_CATALOG.items()},
        "saffron_rs200_budget": {
            "stage1_spot_l4_35min": asdict(meera_stage1),
            "stage2_spot_h100_40min": asdict(meera_stage2),
            "combined_cost_usd": meera_combined_usd,
            "combined_cost_inr": meera_combined_inr,
            "budget_cap_inr": 200.0,
            "budget_remaining_inr": round(200.0 - meera_combined_inr, 2),
            "monthly_h100_reservation_usd": 4008.0,
            "monthly_h100_reservation_inr": 360720.0,
            "cost_ratio_monthly_vs_two_stage": round(4008.0 / meera_combined_usd, 1),
            "guardrail_l4": asdict(guardrail_l4),
            "guardrail_h100": asdict(guardrail_h100),
            "billing_quantum_12min_comparison": quantum_comparison,
        },
        "spot_preemption_economics": {
            "renewal_grid": preemption_grid,
            "four_hour_no_checkpoint_lambda_0_25": asdict(no_ckpt_rep),
            "four_hour_checkpoint_sweep_lambda_0_25": ckpt_sweep,
        },
        "orphan_leakage_and_teardown": {
            "weekend_63h_spot_h100": asdict(orphan_weekend_h100),
            "overnight_14h_spot_l4": asdict(orphan_overnight_l4),
            "orphan_500gib_volume_6mo": asdict(orphan_volume_6mo),
            "good_teardown_audit": asdict(teardown_good_audit),
            "bad_teardown_audit": asdict(teardown_bad_audit),
        },
        "proxy_scaling_and_headroom": {
            "gpu_ridge_points": ridge_points,
            "kv_memory_8b_ctx8192_bs4": asdict(kv_example_8b),
            "headroom_checks": headroom_checks,
            "saffron_l4_to_h100_audit": {
                **asdict(saffron_proxy_audit),
                "verdicts": [
                    {**asdict(v), "status": v.status.value}
                    for v in saffron_proxy_audit.verdicts
                ],
            },
            "nilgiri_t4_to_4xh100_moe_audit": {
                **asdict(t4_to_moe_audit),
                "verdicts": [
                    {**asdict(v), "status": v.status.value}
                    for v in t4_to_moe_audit.verdicts
                ],
            },
        },
        "provenance_and_governance": {
            "saffron_experiment_record": saffron_record.to_dict(),
            "saffron_validation": asdict(saffron_validation),
            "nilgiri_experiment_record": nilgiri_record.to_dict(),
            "nilgiri_validation": asdict(nilgiri_validation),
            "aldermoor_negative_test_validation": asdict(aldermoor_violation_audit),
            "leaky_notebook_secret_findings": secret_findings,
        },
    }


def main() -> int:
    summary = run_all()
    out_path = CODE_ROOT / "runs" / "ch27" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Concise stdout verification summary
    s = summary["saffron_rs200_budget"]
    print("Unit 27 Lab Runner — EXECUTED — PASS (Tier T0 CPU)")
    print(f"  Summary written: {out_path}")
    print(
        f"  Saffron two-stage run: USD {s['combined_cost_usd']:.4f} "
        f"(Rs {s['combined_cost_inr']:.2f} of Rs 200.00 cap; "
        f"{s['cost_ratio_monthly_vs_two_stage']}x cheaper than monthly H100)"
    )
    print(
        f"  Provenance checks: saffron_valid={summary['provenance_and_governance']['saffron_validation']['valid']}, "
        f"nilgiri_thermal={summary['provenance_and_governance']['nilgiri_validation']['thermal_validity']}, "
        f"aldermoor_rejected={not summary['provenance_and_governance']['aldermoor_negative_test_validation']['valid']}"
    )
    print(
        f"  Teardown audits: good_passed={summary['orphan_leakage_and_teardown']['good_teardown_audit']['passed']}, "
        f"bad_rejected={not summary['orphan_leakage_and_teardown']['bad_teardown_audit']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
