"""Rigorous pytest suite for Unit 56 (shlh.finetuneops and labs/ch56/run_ch56.py).

Covers:
  - Exact LoRA parameter math and boundary validation
  - Decimal GB vs binary GiB and effective bits/parameter storage formulas
  - Peak training memory breakdown (gradient checkpointing, FlashAttention-2, fused Triton CE)
  - Thermal throttling decay and closed-form integral invariants
  - Daly optimal checkpoint interval and Poisson spot-preemption renewal math
  - Path A (Apple Silicon) vs Path B (single rented GPU) comparative ordering and sovereignty gates
  - JSONL dataset validation, deterministic hashing, and truncation warnings
  - Pre-launch config bug detection (EOS==PAD, packing without FA2, FP16 QLoRA, OOM, spot, air-gap)
  - YAML/recipe generation for MLX-LoRA, TRL/PEFT, Axolotl, and LLaMA-Factory
  - Real NumPy LoRA merge identity and double-quantisation error inflation
  - SHA-256 export lineage DAG validation and tamper detection
  - Cross-runtime chat-template / BOS-EOS parity detection and Ollama Modelfile linting
  - End-to-end lab runner summary.json schema and evidence-gate verification
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from labs.ch56.run_ch56 import build_synthetic_invoice_probes, run_lab
from shlh.finetuneops import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    DESKSIDE_128GB,
    M5_MAX_128GB,
    M5_PRO_24GB,
    M5_PRO_48GB,
    NILGIRI_8B,
    NVIDIA_H100_80GB,
    NVIDIA_L40S_48GB,
    SAFFRON_14B,
    RuntimeTargetSpec,
    TrainingJobSpec,
    TrainingLaunchConfig,
    average_thermal_efficiency,
    build_export_lineage,
    bytes_to_gb,
    bytes_to_gib,
    compare_paths,
    compute_lora_params,
    config_fingerprint,
    dequantise_affine_4bit,
    effective_bits_per_base_param,
    estimate_sustained_tokens_per_sec,
    estimate_training_memory,
    generate_axolotl_yaml,
    generate_llama_factory_yaml,
    generate_mlx_lora_yaml,
    generate_ollama_modelfile,
    generate_trl_peft_recipe,
    generate_vllm_lora_command,
    lint_ollama_modelfile,
    optimal_daly_checkpoint_interval_min,
    quantise_affine_4bit,
    sha256_text,
    simulate_spot_preemption_cost,
    thermal_efficiency_at,
    validate_jsonl_dataset,
    validate_training_config,
    verify_export_parity,
    verify_lora_merge_precision,
)


def test_01_gb_vs_gib_conversion_exactness():
    assert bytes_to_gb(BYTES_PER_GB) == pytest.approx(1.0)
    assert bytes_to_gib(BYTES_PER_GIB) == pytest.approx(1.0)
    assert bytes_to_gb(BYTES_PER_GIB) == pytest.approx(1.073741824, rel=1e-9)
    assert bytes_to_gib(BYTES_PER_GB) == pytest.approx(0.9313225746, rel=1e-6)


def test_02_compute_lora_params_closed_form_saffron_14b():
    # Per layer: r * (9*d_model + 2*d_kv + 3*d_ff)
    # = 16 * (9*5120 + 2*1024 + 3*17408) = 16 * 100352 = 1,605,632
    per_layer = 16 * (9 * 5120 + 2 * 1024 + 3 * 17408)
    assert compute_lora_params(SAFFRON_14B, 16, 40, "all_linear") == per_layer * 40
    assert compute_lora_params(SAFFRON_14B, 16, 40, "all_linear") == 64_225_280
    assert compute_lora_params(SAFFRON_14B, 16, 40, "attn_only") == 20_971_520
    assert compute_lora_params(SAFFRON_14B, 16, 16, "all_linear") == per_layer * 16


def test_03_compute_lora_params_invalid_boundaries():
    with pytest.raises(ValueError, match="rank"):
        compute_lora_params(SAFFRON_14B, 0, 40, "all_linear")
    with pytest.raises(ValueError, match="adapted_layers"):
        compute_lora_params(SAFFRON_14B, 16, 41, "all_linear")
    with pytest.raises(ValueError, match="target_scope"):
        compute_lora_params(SAFFRON_14B, 16, 40, "embeddings_only")


def test_04_effective_bits_per_base_param_formats():
    assert effective_bits_per_base_param(16, 64, "nvidia_gpu") == 16.0
    # MLX 4-bit affine g64: 4 + 32/64 = 4.5 bits
    assert effective_bits_per_base_param(4, 64, "apple_silicon") == pytest.approx(4.5)
    # MLX 4-bit affine g32: 4 + 32/32 = 5.0 bits
    assert effective_bits_per_base_param(4, 32, "apple_silicon") == pytest.approx(5.0)
    # bitsandbytes NF4 + double quant: 4 + 8/64 + 32/(64*256) = 4.126953125 bits
    assert effective_bits_per_base_param(4, 64, "nvidia_gpu", double_quant=True) == pytest.approx(
        4.126953125, rel=1e-7
    )
    with pytest.raises(ValueError):
        effective_bits_per_base_param(3, 64, "nvidia_gpu")


def test_05_fused_triton_ce_collapses_logit_tensor_spike():
    base_kwargs = dict(
        model=SAFFRON_14B,
        micro_batch_size=2,
        max_seq_len=2048,
        lora_rank=16,
        base_quant_bits=4,
        grad_checkpointing=True,
        use_flash_attn_2=True,
    )
    mem_naive = estimate_training_memory(TrainingJobSpec(use_fused_ce=False, **base_kwargs), NVIDIA_L40S_48GB)
    mem_fused = estimate_training_memory(TrainingJobSpec(use_fused_ce=True, ce_chunk_tokens=128, **base_kwargs), NVIDIA_L40S_48GB)
    # Expected naive: 2 * 2 * 2048 * 152064 * 4 bytes = 4,982,833,152 bytes (~4.641 GiB)
    assert mem_naive.logit_tensor_bytes == 2 * 2 * 2048 * 152064 * 4
    # Expected fused (chunk=128): 2 * 128 * 152064 * 4 bytes (~0.145 GiB) -> 32x reduction
    assert mem_naive.logit_tensor_bytes / mem_fused.logit_tensor_bytes == pytest.approx(32.0)
    assert mem_fused.total_gib < mem_naive.total_gib - 4.0


def test_06_grad_checkpointing_reduces_activation_memory_dramatically():
    j_off = TrainingJobSpec(model=SAFFRON_14B, grad_checkpointing=False, use_flash_attn_2=True, use_fused_ce=True)
    j_on = TrainingJobSpec(model=SAFFRON_14B, grad_checkpointing=True, use_flash_attn_2=True, use_fused_ce=True)
    m_off = estimate_training_memory(j_off, NVIDIA_H100_80GB)
    m_on = estimate_training_memory(j_on, NVIDIA_H100_80GB)
    assert m_off.activations_bytes > m_on.activations_bytes * 10


def test_07_thermal_efficiency_decay_and_closed_form_integral():
    eta_inf, tau = 0.85, 16.0
    assert thermal_efficiency_at(0.0, eta_inf, tau) == pytest.approx(1.0)
    assert thermal_efficiency_at(1000.0, eta_inf, tau) == pytest.approx(eta_inf, abs=1e-6)
    # Compare closed-form average_thermal_efficiency against fine numerical trapezoid integral
    duration = 120.0
    grid = np.linspace(0.0, duration, 10001)
    vals = np.array([thermal_efficiency_at(float(t), eta_inf, tau) for t in grid])
    num_avg = float(np.trapezoid(vals, grid) / duration)
    assert average_thermal_efficiency(duration, eta_inf, tau) == pytest.approx(num_avg, rel=1e-6)
    with pytest.raises(ValueError):
        thermal_efficiency_at(-1.0, eta_inf, tau)


def test_08_spot_preemption_renewal_zero_hazard_and_daly_optimum():
    # Zero preemption hazard -> zero lost work, zero restarts, only checkpoint I/O
    res0 = simulate_spot_preemption_cost(
        useful_compute_hours=10.0,
        spot_hourly_usd=1.0,
        preemptions_per_hour=0.0,
        checkpoint_interval_min=30.0,
        checkpoint_save_min=0.6,
    )
    assert res0.expected_preemptions == 0.0
    assert res0.expected_lost_work_hours == 0.0
    assert res0.expected_checkpoint_io_hours == pytest.approx(0.2, abs=1e-4)
    assert res0.expected_billable_hours == pytest.approx(10.2, abs=1e-4)

    # Daly optimum sqrt(2 * t_save / lambda) minimises billable hours vs extremes
    opt_min = optimal_daly_checkpoint_interval_min(checkpoint_save_min=0.75, preemptions_per_hour=0.15)
    assert opt_min == pytest.approx(24.49, abs=0.02)
    c_opt = simulate_spot_preemption_cost(8.349, 0.58, 0.15, opt_min).expected_billable_hours
    c_too_freq = simulate_spot_preemption_cost(8.349, 0.58, 0.15, 3.0).expected_billable_hours
    c_too_rare = simulate_spot_preemption_cost(8.349, 0.58, 0.15, 120.0).expected_billable_hours
    assert c_opt < c_too_freq
    assert c_opt < c_too_rare


def test_09_h100_bf16_lora_faster_and_cheaper_than_h100_qlora():
    j_q4 = TrainingJobSpec(model=SAFFRON_14B, base_quant_bits=4, use_flash_attn_2=True, use_fused_ce=True)
    j_bf16 = TrainingJobSpec(model=SAFFRON_14B, base_quant_bits=16, use_flash_attn_2=True, use_fused_ce=True)
    r_q4 = compare_paths(j_q4, [NVIDIA_H100_80GB])[0]
    r_bf16 = compare_paths(j_bf16, [NVIDIA_H100_80GB])[0]
    assert r_bf16["fits"] is True
    assert r_bf16["wall_hours_ondemand"] < r_q4["wall_hours_ondemand"]
    assert r_bf16["cost_ondemand_usd"] < r_q4["cost_ondemand_usd"]


def test_10_compare_paths_sovereignty_and_fit_invariants():
    job = TrainingJobSpec(model=SAFFRON_14B, optimizer="mlx_adamw", base_quant_bits=4)
    rows = compare_paths(
        job,
        [M5_PRO_24GB, M5_MAX_128GB, DESKSIDE_128GB, NVIDIA_H100_80GB],
        data_sovereignty_strict_local=True,
    )
    by_hw = {r["hardware"]: r for r in rows}
    assert by_hw[M5_PRO_24GB.name]["fits"] is False
    assert by_hw[M5_MAX_128GB.name]["fits"] is True
    assert by_hw[DESKSIDE_128GB.name]["wall_hours_ondemand"] < by_hw[M5_MAX_128GB.name]["wall_hours_ondemand"]
    assert "PASS" in str(by_hw[M5_MAX_128GB.name]["sovereignty"])
    assert "BLOCKED" in str(by_hw[NVIDIA_H100_80GB.name]["sovereignty"])


def test_11_nilgiri_24gb_mac_bad_vs_fixed_memory_rule():
    bad = TrainingJobSpec(
        model=NILGIRI_8B, micro_batch_size=4, adapted_layers=32, optimizer="mlx_adamw", grad_checkpointing=False
    )
    fixed = TrainingJobSpec(
        model=NILGIRI_8B, micro_batch_size=1, grad_accum_steps=16, adapted_layers=16, optimizer="mlx_adamw", grad_checkpointing=True
    )
    m_bad = estimate_training_memory(bad, M5_PRO_24GB)
    m_fixed = estimate_training_memory(fixed, M5_PRO_24GB)
    assert m_bad.total_gib > M5_PRO_24GB.usable_training_gib
    assert m_fixed.total_gib < M5_PRO_24GB.usable_training_gib


def test_12_validate_jsonl_dataset_clean_and_defective():
    probes = build_synthetic_invoice_probes()
    ok = validate_jsonl_dataset(probes, max_seq_len=2048)
    assert ok["valid"] is True
    assert ok["num_records"] == 3
    assert len(ok["dataset_sha256"]) == 64
    # Re-running produces identical SHA-256
    assert validate_jsonl_dataset(probes, max_seq_len=2048)["dataset_sha256"] == ok["dataset_sha256"]

    # Truncation warning when max_seq_len is tiny
    tight = validate_jsonl_dataset(probes, max_seq_len=64)
    assert tight["truncated_risk_count"] == 3
    assert len(tight["warnings"]) == 1

    # Defective dataset with empty assistant and bad schema
    bad = validate_jsonl_dataset(
        [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  "}]}, {"foo": "bar"}]
    )
    assert bad["valid"] is False
    assert bad["empty_assistant_count"] == 1
    assert len(bad["errors"]) == 2


def test_13_prelaunch_validator_catches_eos_equals_pad():
    cfg = TrainingLaunchConfig(
        framework="trl_peft",
        base_model_id="/models/qwen3-14b",
        dataset_path="./train.jsonl",
        output_dir="./out",
        job=TrainingJobSpec(model=SAFFRON_14B),
        hardware=NVIDIA_H100_80GB,
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",
    )
    codes = {f.code for f in validate_training_config(cfg)}
    assert "EOS_EQUALS_PAD" in codes


def test_14_prelaunch_validator_catches_packing_without_flash_attn():
    cfg = TrainingLaunchConfig(
        framework="trl_peft",
        base_model_id="/models/qwen3-14b",
        dataset_path="./train.jsonl",
        output_dir="./out",
        job=TrainingJobSpec(model=SAFFRON_14B, packing=True, use_flash_attn_2=False),
        hardware=NVIDIA_H100_80GB,
    )
    codes = {f.code for f in validate_training_config(cfg)}
    assert "PACKING_NO_FLASH_ATTN" in codes


def test_15_prelaunch_validator_catches_fp16_qlora_and_spot_and_airgap():
    cfg = TrainingLaunchConfig(
        framework="axolotl",
        base_model_id="/models/qwen3-14b",
        dataset_path="./train.jsonl",
        output_dir="./out",
        job=TrainingJobSpec(model=SAFFRON_14B, base_quant_bits=4),
        hardware=NVIDIA_L40S_48GB,
        precision="fp16",
        is_spot_instance=True,
        checkpoint_sync_uri=None,
        air_gapped=True,
        hf_hub_offline=False,
        wandb_mode="online",
    )
    codes = {f.code for f in validate_training_config(cfg)}
    assert {"FP16_QLORA_INSTABILITY", "SPOT_NO_REMOTE_SYNC", "AIRGAP_WANDB_ONLINE", "AIRGAP_HF_ONLINE"}.issubset(codes)


def test_16_prelaunch_validator_catches_framework_hardware_mismatch():
    cfg = TrainingLaunchConfig(
        framework="mlx_lora",
        base_model_id="/models/mlx",
        dataset_path="./data",
        output_dir="./out",
        job=TrainingJobSpec(model=SAFFRON_14B, optimizer="mlx_adamw"),
        hardware=NVIDIA_H100_80GB,
    )
    codes = {f.code for f in validate_training_config(cfg)}
    assert "FRAMEWORK_HW_MISMATCH" in codes


def test_17_yaml_and_recipe_generators_parse_cleanly_and_preserve_scale():
    mlx_cfg = TrainingLaunchConfig(
        framework="mlx_lora",
        base_model_id="/models/mlx/qwen3-14b-4bit-g64",
        dataset_path="./data",
        output_dir="./runs/mlx",
        job=TrainingJobSpec(model=SAFFRON_14B, lora_rank=16, lora_alpha=32, adapted_layers=16, optimizer="mlx_adamw"),
        hardware=M5_MAX_128GB,
    )
    mlx_yaml, mlx_cli = generate_mlx_lora_yaml(mlx_cfg)
    parsed_mlx = yaml.safe_load(mlx_yaml)
    assert parsed_mlx["num_layers"] == 16
    assert parsed_mlx["lora_parameters"]["rank"] == 16
    assert parsed_mlx["lora_parameters"]["scale"] == pytest.approx(2.0)  # alpha / r = 32 / 16
    assert "mlx_lm.lora --config" in mlx_cli

    gpu_cfg = TrainingLaunchConfig(
        framework="trl_peft",
        base_model_id="/models/hf/qwen3-14b",
        dataset_path="./train.jsonl",
        output_dir="./runs/gpu",
        job=TrainingJobSpec(model=SAFFRON_14B),
        hardware=NVIDIA_H100_80GB,
    )
    trl = generate_trl_peft_recipe(gpu_cfg)
    assert trl["sft_config"]["attn_implementation"] == "flash_attention_2"
    assert trl["sft_config"]["assistant_only_loss"] is True
    ax_parsed = yaml.safe_load(generate_axolotl_yaml(gpu_cfg))
    assert ax_parsed["sample_packing"] is True
    assert ax_parsed["flash_attention"] is True
    lf_parsed = yaml.safe_load(generate_llama_factory_yaml(gpu_cfg))
    assert lf_parsed["enable_liger_kernel"] is True
    assert len(config_fingerprint(trl)) == 16


def test_18_lora_merge_linear_identity_and_double_quant_error_inflation():
    res = verify_lora_merge_precision(d_out=256, d_in=256, rank=16, alpha=32, group_size=64, seed=56)
    assert res["identity_max_abs_err"] < 1e-5
    # Dirty dequantise-fuse-requantise MUST incur strictly higher error than BF16 merge -> single Q4
    assert res["dirty_q4_fuse_requant_rel_frob_err"] > res["clean_merge_then_q4_rel_frob_err"]
    assert res["error_inflation_ratio"] > 1.20
    assert res["clean_output_cosine"] > res["dirty_output_cosine"]


def test_19_affine_4bit_quantise_dequantise_group_divisibility_error():
    mat = np.zeros((4, 30), dtype=np.float32)
    with pytest.raises(ValueError, match="divisible"):
        quantise_affine_4bit(mat, group_size=64)
    mat_ok = np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(2, 64)
    q, sc, bi = quantise_affine_4bit(mat_ok, group_size=64)
    rec = dequantise_affine_4bit(q, sc, bi, mat_ok.shape)
    assert rec.shape == mat_ok.shape
    assert np.max(np.abs(rec - mat_ok)) < 0.15


def test_20_export_lineage_dag_valid_and_rejects_malformed_digest():
    d = sha256_text("valid")
    ok = build_export_lineage(d, d, d, d, d, d, d, d, licence_digest=d)
    assert ok["valid"] is True
    assert ok["stage_count"] == 9
    assert len(ok["manifest_root_sha256"]) == 64

    bad = build_export_lineage("not-a-sha256", d, d, d, d, d, d, d)
    assert bad["valid"] is False
    assert any("invalid SHA-256" in e for e in bad["errors"])


def test_21_export_parity_detects_double_bos_missing_stop_and_whitespace_drift():
    probes = [p["messages"][:-1] for p in build_synthetic_invoice_probes()]
    ref = RuntimeTargetSpec("ref", True, False, ("<|im_end|>",), "<|im_end|>", True)
    targets = [
        RuntimeTargetSpec("clean", True, False, ("<|im_end|>", "<|endoftext|>"), "<|im_end|>", True),
        RuntimeTargetSpec("double_bos", True, True, ("<|im_end|>",), "<|im_end|>", True),
        RuntimeTargetSpec("no_stop", True, False, ("<|endoftext|>",), "<|im_end|>", True),
        RuntimeTargetSpec("ws_drift", True, False, ("<|im_end|>",), "<|im_end|>", False),
    ]
    rep = verify_export_parity(ref, targets, probes)
    assert rep["all_passed"] is False
    by_name = {t["target"]: t for t in rep["targets"]}
    assert by_name["clean"]["passed"] is True
    assert by_name["double_bos"]["double_bos_detected"] is True
    assert by_name["no_stop"]["missing_stop_detected"] is True
    assert by_name["ws_drift"]["whitespace_drift_detected"] is True


def test_22_ollama_modelfile_generator_and_linter_and_vllm_cmd():
    mf_ok = generate_ollama_modelfile("merged_gguf", "./saffron-14b-q4_k_m.gguf", num_ctx=8192)
    assert lint_ollama_modelfile(mf_ok) == []

    mf_adp = generate_ollama_modelfile("adapter", "./base.gguf", adapter_path="./adapter.safetensors")
    issues = lint_ollama_modelfile(mf_adp)
    assert len(issues) == 1 and "safetensors" in issues[0]

    assert any("num_ctx" in i for i in lint_ollama_modelfile("FROM ./x.gguf\n"))
    with pytest.raises(ValueError):
        generate_ollama_modelfile("adapter", "./base.gguf", adapter_path=None)

    cmd = generate_vllm_lora_command("/m/base", "inv-v2", "/m/adp", max_lora_rank=16)
    assert "--enable-lora" in cmd and "--lora-modules inv-v2=/m/adp" in cmd


def test_23_mlx_partial_layers_reduces_flops_and_wall_time():
    j_40 = TrainingJobSpec(model=SAFFRON_14B, adapted_layers=40, optimizer="mlx_adamw", grad_checkpointing=True)
    j_16 = TrainingJobSpec(model=SAFFRON_14B, adapted_layers=16, optimizer="mlx_adamw", grad_checkpointing=True)
    p_40 = estimate_sustained_tokens_per_sec(j_40, M5_MAX_128GB)
    p_16 = estimate_sustained_tokens_per_sec(j_16, M5_MAX_128GB)
    assert p_16["flops_per_token_g"] < p_40["flops_per_token_g"]
    assert p_16["wall_hours_no_preemption"] < p_40["wall_hours_no_preemption"]


def test_24_lab_runner_output_and_summary_json_invariants():
    summary = run_lab()
    assert summary["unit"] == 56
    assert "NOT EXECUTED" in summary["evidence_gates"]["lab_j_live_apple_silicon_training"]
    assert "NOT EXECUTED" in summary["evidence_gates"]["lab_k_live_single_gpu_training"]
    assert summary["config_and_validation_executed"]["bad_config_findings_count"] == 6
    assert summary["export_and_parity_executed"]["lineage_valid"] is True
    assert summary["export_and_parity_executed"]["parity_clean_all_passed"] is True
    assert summary["export_and_parity_executed"]["parity_buggy_all_passed"] is False

    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch56" / "summary.json"
    assert summary_path.exists()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["saffron_workload"]["total_training_tokens"] == 55_296_000
    assert on_disk["export_and_parity_executed"]["lineage_root_sha256"] == summary["export_and_parity_executed"]["lineage_root_sha256"]
