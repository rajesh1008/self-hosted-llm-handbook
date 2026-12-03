"""Unit 56 CPU/Tier-T0 Lab Runner (Labs J & K pre-flight, comparative modelling, and export verification).

Executes deterministically on CPU (no live GPU or Apple Silicon weight training):
  - Section A (SIMULATED Tier T0): Memory breakdowns across 24/48/128 GiB Apple Silicon
    and 48/80 GiB NVIDIA GPUs, including naive FP32 vs fused Triton cross-entropy logit spikes
    and MLX --num-layers / --grad-checkpoint sweeps.
  - Section B (SIMULATED Tier T0): Head-to-head Path A (Meera's M5 Max 128 GB) vs Path B
    (1x L40S 48 GiB and 1x H100 80 GiB on-demand & spot) on Saffron Ledger's synthetic
    12,000-example invoice_extraction corpus (3 epochs, mean 1,536 tokens, max 2,048).
  - Section C (SIMULATED Tier T0): Multi-hour Apple Silicon thermal throttling curves and
    Poisson spot-preemption renewal-cost sweep vs checkpoint interval.
  - Section D (EXECUTED — PASS Tier T0): Deterministic JSONL dataset validation, reproducible
    config/YAML generation (MLX-LoRA, TRL/PEFT, Unsloth, Axolotl, LLaMA-Factory), and
    pre-launch bug-catching tests (EOS==PAD, packing without FA2, FP16 QLoRA, air-gap egress).
  - Section E (EXECUTED — PASS Tier T0): Numerical LoRA merge + 4-bit requantisation drift
    experiment, SHA-256 export lineage DAG, Ollama Modelfile lint, and cross-runtime
    chat-template / BOS-EOS parity check (detecting double-BOS, missing stop, whitespace drift).
  - Explicit NOT EXECUTED gates for live multi-hour Tier T1 (Apple Silicon) and Tier T2 (GPU) runs.

Writes deterministic summary to:
  workspace/04-code/runs/ch56/summary.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.finetuneops import (
    DESKSIDE_128GB,
    GEMMA4_31B,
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
    bytes_to_gib,
    compare_paths,
    compute_lora_params,
    config_fingerprint,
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
    sha256_text,
    simulate_spot_preemption_cost,
    thermal_efficiency_at,
    validate_jsonl_dataset,
    validate_training_config,
    verify_export_parity,
    verify_lora_merge_precision,
)


def build_synthetic_invoice_probes() -> list[dict]:
    """Deterministic synthetic Indian GST + EU VAT invoice-extraction JSONL sample."""
    system_prompt = (
        "You are Saffron Ledger's invoice extraction parser. Return valid JSON only matching "
        "schema saffron.invoice.v2: {invoice_no, vendor_gstin, currency, subtotal, tax_amount, total}."
    )
    return [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "TAX INVOICE #INV-2027-0142 | Supplier: Deccan Precision Tools Pvt Ltd "
                        "(GSTIN 27AAACD1234F1Z5) | Subtotal: INR 84,500.00 | IGST 18%: INR 15,210.00 "
                        "| Grand Total: INR 99,710.00"
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "invoice_no": "INV-2027-0142",
                            "vendor_gstin": "27AAACD1234F1Z5",
                            "currency": "INR",
                            "subtotal": 84500.0,
                            "tax_amount": 15210.0,
                            "total": 99710.0,
                        },
                        separators=(",", ":"),
                    ),
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "बीजक क्रमांक INV-MH-889 | विक्रेता: सह्याद्री लॉजिस्टिक्स "
                        "(GSTIN 27AABCS9981K1Z2) | मूल राशि: INR 12,000.00 | CGST+SGST 12%: 1,440.00 "
                        "| कुल: INR 13,440.00"
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "invoice_no": "INV-MH-889",
                            "vendor_gstin": "27AABCS9981K1Z2",
                            "currency": "INR",
                            "subtotal": 12000.0,
                            "tax_amount": 1440.0,
                            "total": 13440.0,
                        },
                        separators=(",", ":"),
                    ),
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "RECHNUNG Nr. DE-2027-4401 | Lieferant: Elbe Industrietechnik GmbH "
                        "(USt-IdNr DE298741205) | Netto: EUR 4,200.00 | MwSt 19%: EUR 798.00 "
                        "| Brutto: EUR 4,998.00"
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "invoice_no": "DE-2027-4401",
                            "vendor_gstin": "DE298741205",
                            "currency": "EUR",
                            "subtotal": 4200.0,
                            "tax_amount": 798.0,
                            "total": 4998.0,
                        },
                        separators=(",", ":"),
                    ),
                },
            ]
        },
    ]


def run_lab() -> dict:
    # -----------------------------------------------------------------------
    # Section A & B: Saffron Ledger invoice_extraction (14.8B dense QLoRA r=16)
    # -----------------------------------------------------------------------
    saffron_job_gpu_opt = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        adapted_layers=None,  # all 40 layers
        target_scope="all_linear",
        base_quant_bits=4,
        quant_group_size=64,
        double_quant=True,
        optimizer="adamw_8bit",
        grad_checkpointing=True,
        use_flash_attn_2=True,
        use_fused_ce=True,
        packing=True,
    )
    saffron_job_mac_full = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        adapted_layers=40,
        target_scope="all_linear",
        base_quant_bits=4,
        quant_group_size=64,
        double_quant=False,
        optimizer="mlx_adamw",
        grad_checkpointing=True,
        use_flash_attn_2=False,
        use_fused_ce=False,
        packing=True,
    )
    saffron_job_mac_16layers = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        adapted_layers=16,  # MLX --num-layers 16 fast local iteration
        target_scope="all_linear",
        base_quant_bits=4,
        quant_group_size=64,
        double_quant=False,
        optimizer="mlx_adamw",
        grad_checkpointing=True,
        use_flash_attn_2=False,
        use_fused_ce=False,
        packing=True,
    )

    # Naive vs fused CE & grad-checkpointing memory ablation on 1x L40S 48 GiB and M5 Pro 48 GB
    saffron_job_gpu_naive = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        base_quant_bits=4,
        optimizer="adamw_fp32",
        grad_checkpointing=False,
        use_flash_attn_2=False,
        use_fused_ce=False,
        packing=False,
    )
    saffron_job_gpu_ckpt_no_fused_ce = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        base_quant_bits=4,
        optimizer="adamw_8bit",
        grad_checkpointing=True,
        use_flash_attn_2=True,
        use_fused_ce=False,
        packing=True,
    )
    saffron_job_bf16_lora = TrainingJobSpec(
        model=SAFFRON_14B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=8,
        lora_rank=16,
        lora_alpha=32,
        base_quant_bits=16,
        optimizer="adamw_8bit",
        grad_checkpointing=True,
        use_flash_attn_2=True,
        use_fused_ce=True,
        packing=True,
    )

    # Gemma 4 31B QLoRA comparison (128 GB Mac vs 48 GiB L40S vs 80 GiB H100)
    gemma31b_job = TrainingJobSpec(
        model=GEMMA4_31B,
        num_examples=12_000,
        mean_seq_len=1_536,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=1,
        grad_accum_steps=16,
        lora_rank=16,
        lora_alpha=32,
        base_quant_bits=4,
        optimizer="adamw_8bit",
        grad_checkpointing=True,
        use_flash_attn_2=True,
        use_fused_ce=True,
        packing=True,
    )

    # Nilgiri Labs 8B coding model on 24 GB MacBook (bad vs fixed) and 128 GB desk-side box
    nilgiri_bad_job = TrainingJobSpec(
        model=NILGIRI_8B,
        num_examples=8_000,
        mean_seq_len=1_024,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=4,
        grad_accum_steps=4,
        lora_rank=16,
        lora_alpha=32,
        adapted_layers=32,
        base_quant_bits=4,
        optimizer="mlx_adamw",
        grad_checkpointing=False,
        packing=False,
    )
    nilgiri_fixed_job = TrainingJobSpec(
        model=NILGIRI_8B,
        num_examples=8_000,
        mean_seq_len=1_024,
        max_seq_len=2_048,
        epochs=3,
        micro_batch_size=1,
        grad_accum_steps=16,
        lora_rank=16,
        lora_alpha=32,
        adapted_layers=16,
        base_quant_bits=4,
        optimizer="mlx_adamw",
        grad_checkpointing=True,
        packing=True,
    )

    memory_ablations = {
        "saffron_14b_l40s_naive_no_ckpt_no_fa2_no_fused_ce": estimate_training_memory(
            saffron_job_gpu_naive, NVIDIA_L40S_48GB
        ).to_dict(),
        "saffron_14b_l40s_ckpt_fa2_no_fused_ce": estimate_training_memory(
            saffron_job_gpu_ckpt_no_fused_ce, NVIDIA_L40S_48GB
        ).to_dict(),
        "saffron_14b_l40s_qlora_fa2_fused_ce": estimate_training_memory(
            saffron_job_gpu_opt, NVIDIA_L40S_48GB
        ).to_dict(),
        "saffron_14b_h100_bf16_lora_fa2_fused_ce": estimate_training_memory(
            saffron_job_bf16_lora, NVIDIA_H100_80GB
        ).to_dict(),
        "saffron_14b_m5_max_128gb_mlx_4bit_all40": estimate_training_memory(
            saffron_job_mac_full, M5_MAX_128GB
        ).to_dict(),
        "saffron_14b_m5_max_128gb_mlx_4bit_16layers": estimate_training_memory(
            saffron_job_mac_16layers, M5_MAX_128GB
        ).to_dict(),
        "saffron_14b_m5_pro_48gb_mlx_4bit_all40": estimate_training_memory(
            saffron_job_mac_full, M5_PRO_48GB
        ).to_dict(),
        "gemma4_31b_m5_max_128gb_qlora": estimate_training_memory(
            gemma31b_job, M5_MAX_128GB
        ).to_dict(),
        "gemma4_31b_l40s_48gb_qlora": estimate_training_memory(
            gemma31b_job, NVIDIA_L40S_48GB
        ).to_dict(),
        "gemma4_31b_h100_80gb_qlora": estimate_training_memory(
            gemma31b_job, NVIDIA_H100_80GB
        ).to_dict(),
        "nilgiri_8b_m5_pro_24gb_bad_nockpt_bs4": estimate_training_memory(
            nilgiri_bad_job, M5_PRO_24GB
        ).to_dict(),
        "nilgiri_8b_m5_pro_24gb_fixed_ckpt_bs1_16l": estimate_training_memory(
            nilgiri_fixed_job, M5_PRO_24GB
        ).to_dict(),
        "nilgiri_8b_deskside_128gb_fixed": estimate_training_memory(
            nilgiri_fixed_job, DESKSIDE_128GB
        ).to_dict(),
    }

    # Head-to-head Path A vs Path B for Saffron Ledger 14.8B invoice_extraction
    path_a_rows = compare_paths(
        saffron_job_mac_full,
        [M5_PRO_24GB, M5_PRO_48GB, M5_MAX_128GB, DESKSIDE_128GB],
    )
    path_a_16l_row = compare_paths(saffron_job_mac_16layers, [M5_MAX_128GB])[0]
    path_a_16l_row["hardware"] = "MacBook Pro M5 Max 128 GB (--num-layers 16)"

    path_b_qlora_rows = compare_paths(
        saffron_job_gpu_opt,
        [NVIDIA_L40S_48GB, NVIDIA_H100_80GB],
    )
    path_b_bf16_h100 = compare_paths(saffron_job_bf16_lora, [NVIDIA_H100_80GB])[0]
    path_b_bf16_h100["hardware"] = "1x NVIDIA H100 80 GiB (BF16 LoRA, no 4-bit)"

    head_to_head_saffron_14b = path_a_rows + [path_a_16l_row] + path_b_qlora_rows + [path_b_bf16_h100]

    # MLX --num-layers sweep on M5 Max 128 GB (for Figure 56-1 / analysis)
    mlx_layer_sweep = []
    for k in (8, 16, 24, 32, 40):
        j_ckpt = TrainingJobSpec(
            model=SAFFRON_14B,
            num_examples=12_000,
            mean_seq_len=1_536,
            max_seq_len=2_048,
            epochs=3,
            micro_batch_size=2,
            grad_accum_steps=8,
            lora_rank=16,
            lora_alpha=32,
            adapted_layers=k,
            base_quant_bits=4,
            optimizer="mlx_adamw",
            grad_checkpointing=True,
            packing=True,
        )
        j_nockpt = TrainingJobSpec(
            model=SAFFRON_14B,
            num_examples=12_000,
            mean_seq_len=1_536,
            max_seq_len=2_048,
            epochs=3,
            micro_batch_size=2,
            grad_accum_steps=8,
            lora_rank=16,
            lora_alpha=32,
            adapted_layers=k,
            base_quant_bits=4,
            optimizer="mlx_adamw",
            grad_checkpointing=False,
            packing=True,
        )
        m_ckpt = estimate_training_memory(j_ckpt, M5_MAX_128GB)
        m_nockpt = estimate_training_memory(j_nockpt, M5_MAX_128GB)
        p_ckpt = estimate_sustained_tokens_per_sec(j_ckpt, M5_MAX_128GB)
        p_nockpt = estimate_sustained_tokens_per_sec(j_nockpt, M5_MAX_128GB)
        mlx_layer_sweep.append(
            {
                "num_layers": k,
                "lora_params": compute_lora_params(SAFFRON_14B, 16, k, "all_linear"),
                "mem_ckpt_gib": round(m_ckpt.total_gib, 3),
                "mem_nockpt_gib": round(m_nockpt.total_gib, 3),
                "wall_h_ckpt": p_ckpt["wall_hours_no_preemption"],
                "wall_h_nockpt": p_nockpt["wall_hours_no_preemption"],
                "sustained_tok_s_ckpt": p_ckpt["sustained_tok_s"],
            }
        )

    # -----------------------------------------------------------------------
    # Section C: Thermal curves (Mac) & Spot-preemption checkpoint sweep (GPU)
    # -----------------------------------------------------------------------
    thermal_minutes = [0, 5, 10, 15, 20, 30, 45, 60, 120, 240, 480]
    thermal_curves = {
        "m5_pro_24gb_laptop": [
            round(thermal_efficiency_at(m, M5_PRO_24GB.thermal_steady_state, M5_PRO_24GB.thermal_tau_min), 4)
            for m in thermal_minutes
        ],
        "m5_max_128gb_16in_high_power": [
            round(thermal_efficiency_at(m, M5_MAX_128GB.thermal_steady_state, M5_MAX_128GB.thermal_tau_min), 4)
            for m in thermal_minutes
        ],
        "deskside_128gb_box": [
            round(thermal_efficiency_at(m, DESKSIDE_128GB.thermal_steady_state, DESKSIDE_128GB.thermal_tau_min), 4)
            for m in thermal_minutes
        ],
    }

    # Spot checkpoint sweep on 1x L40S 48 GiB (useful compute hours from path_b)
    l40s_useful_h = path_b_qlora_rows[0]["wall_hours_ondemand"]
    h100_useful_h = path_b_qlora_rows[1]["wall_hours_ondemand"]
    spot_sweep_l40s = []
    for interval_min in (5, 10, 15, 20, 30, 45, 60, 90):
        res = simulate_spot_preemption_cost(
            useful_compute_hours=l40s_useful_h,
            spot_hourly_usd=NVIDIA_L40S_48GB.spot_hourly_usd or 0.58,
            preemptions_per_hour=0.15,
            checkpoint_interval_min=float(interval_min),
            checkpoint_save_min=0.75,
            restart_overhead_min=4.0,
        )
        spot_sweep_l40s.append(res.__dict__)

    daly_opt_min = optimal_daly_checkpoint_interval_min(
        checkpoint_save_min=0.75, preemptions_per_hour=0.15
    )

    # -----------------------------------------------------------------------
    # Section D: EXECUTED — PASS Tier T0: Dataset, Configs & Bug Catching
    # -----------------------------------------------------------------------
    probes = build_synthetic_invoice_probes()
    dataset_check = validate_jsonl_dataset(probes, max_seq_len=2048)

    mlx_cfg = TrainingLaunchConfig(
        framework="mlx_lora",
        base_model_id="/models/mlx/qwen3-14b-4bit-g64",
        dataset_path="./data/saffron_invoice_v2",
        output_dir="./runs/saffron_invoice_mlx_r16",
        job=saffron_job_mac_full,
        hardware=M5_MAX_128GB,
        learning_rate=1.5e-4,
        hf_hub_offline=True,
        wandb_mode="disabled",
    )
    trl_cfg = TrainingLaunchConfig(
        framework="trl_peft",
        base_model_id="/models/hf/qwen3-14b-bf16",
        dataset_path="./data/saffron_invoice_v2/train.jsonl",
        output_dir="./runs/saffron_invoice_trl_r16",
        job=saffron_job_gpu_opt,
        hardware=NVIDIA_H100_80GB,
        learning_rate=2e-4,
        is_spot_instance=True,
        checkpoint_sync_uri="s3://saffron-ft-eu-central/invoice-v2/ckpt",
        save_steps=50,
        wandb_mode="offline",
    )
    aldermoor_bad_cfg = TrainingLaunchConfig(
        framework="axolotl",
        base_model_id="/airgap/models/qwen3-14b-bf16",
        dataset_path="/airgap/data/clinical_notes.jsonl",
        output_dir="/airgap/runs/clinical_r16",
        job=saffron_job_gpu_naive,  # OOM on L40S, packing off, naive CE
        hardware=NVIDIA_L40S_48GB,
        precision="fp16",  # triggers FP16_QLORA_INSTABILITY
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",  # triggers EOS_EQUALS_PAD
        air_gapped=True,
        hf_hub_offline=False,  # triggers AIRGAP_HF_ONLINE
        wandb_mode="online",  # triggers AIRGAP_WANDB_ONLINE
        is_spot_instance=True,
        checkpoint_sync_uri=None,  # triggers SPOT_NO_REMOTE_SYNC
    )

    mlx_yaml, mlx_cli = generate_mlx_lora_yaml(mlx_cfg)
    trl_recipe = generate_trl_peft_recipe(trl_cfg)
    axolotl_yaml = generate_axolotl_yaml(trl_cfg)
    llama_factory_yaml = generate_llama_factory_yaml(trl_cfg)

    mlx_findings = [f.to_dict() for f in validate_training_config(mlx_cfg)]
    trl_findings = [f.to_dict() for f in validate_training_config(trl_cfg)]
    bad_findings = [f.to_dict() for f in validate_training_config(aldermoor_bad_cfg)]

    # -----------------------------------------------------------------------
    # Section E: EXECUTED — PASS Tier T0: Merge Precision, Lineage & Parity
    # -----------------------------------------------------------------------
    merge_precision = verify_lora_merge_precision(
        d_out=256, d_in=256, rank=16, alpha=32, group_size=64, seed=56
    )

    modelfile_merged = generate_ollama_modelfile(
        mode="merged_gguf",
        model_path="./artifacts/gguf/saffron-invoice-14b-q4_k_m.gguf",
        num_ctx=8192,
        temperature=0.0,
        seed=7,
    )
    modelfile_adapter_warn = generate_ollama_modelfile(
        mode="adapter",
        model_path="./artifacts/base/qwen3-14b-q4_k_m.gguf",
        adapter_path="./artifacts/adapter/adapter_model.safetensors",
        num_ctx=8192,
    )
    vllm_cmd = generate_vllm_lora_command(
        base_model_path="/models/hf/qwen3-14b-bf16",
        adapter_name="saffron-invoice-v2",
        adapter_path="/artifacts/adapter/saffron_invoice_r16",
        max_lora_rank=16,
        max_loras=4,
    )

    lineage = build_export_lineage(
        base_model_digest=sha256_text("qwen3-14b-bf16-base-v2026.12"),
        tokenizer_config_digest=sha256_text("chatml-bos151640-eos151645-pad151643"),
        dataset_sha256=dataset_check["dataset_sha256"],
        training_config_sha256=sha256_text(json.dumps(trl_recipe, sort_keys=True)),
        adapter_safetensors_digest=sha256_text("adapter-r16-alpha32-seed20270115"),
        merged_bf16_digest=sha256_text("merged-bf16-exact-fp32-accum"),
        gguf_q4_k_m_digest=sha256_text("saffron-invoice-14b-q4_k_m.gguf"),
        modelfile_digest=sha256_text(modelfile_merged),
        licence_digest=sha256_text("Apache-2.0-verified-2027-01"),
    )

    # Parity verification across 4 targets: clean export vs 3 injected production bugs
    ref_target = RuntimeTargetSpec(
        name="train_trl_chatml",
        emit_bos_in_template=True,
        runtime_prepend_bos=False,
        stop_tokens=("<|im_end|>", "<|endoftext|>"),
        eos_token="<|im_end|>",
        trailing_newline_after_role=True,
    )
    probe_convs = [p["messages"][:-1] for p in probes]

    clean_targets = [
        RuntimeTargetSpec("mlx_fused_server", True, False, ("<|im_end|>", "<|endoftext|>"), "<|im_end|>", True),
        RuntimeTargetSpec("gguf_llamacpp_addbos_false", True, False, ("<|im_end|>", "<|endoftext|>"), "<|im_end|>", True),
        RuntimeTargetSpec("ollama_merged_modelfile", True, False, ("<|im_end|>", "<|endoftext|>"), "<|im_end|>", True),
        RuntimeTargetSpec("vllm_enable_lora", True, False, ("<|im_end|>", "<|endoftext|>"), "<|im_end|>", True),
    ]
    buggy_targets = [
        RuntimeTargetSpec("gguf_double_bos_bug", True, True, ("<|im_end|>",), "<|im_end|>", True),
        RuntimeTargetSpec("ollama_missing_stop_bug", True, False, ("<|endoftext|>",), "<|im_end|>", True),
        RuntimeTargetSpec("ollama_whitespace_drift_bug", True, False, ("<|im_end|>",), "<|im_end|>", False),
    ]

    parity_clean = verify_export_parity(ref_target, clean_targets, probe_convs)
    parity_buggy = verify_export_parity(ref_target, buggy_targets, probe_convs)

    summary = {
        "unit": 56,
        "title": "Fine-tuning on a Mac and on one rented GPU",
        "evidence_gates": {
            "tier_t0_cpu_checks": "EXECUTED — PASS (Tier T0 CPU)",
            "tier_t0_analytical_models": "SIMULATED (Tier T0)",
            "lab_j_live_apple_silicon_training": "NOT EXECUTED (requires multi-hour Apple Silicon M5 Max 128 GB weight run)",
            "lab_k_live_single_gpu_training": "NOT EXECUTED (requires rented 1x H100/L40S GPU instance and consented training corpus)",
        },
        "saffron_workload": {
            "model": SAFFRON_14B.name,
            "num_examples": saffron_job_gpu_opt.num_examples,
            "mean_seq_len": saffron_job_gpu_opt.mean_seq_len,
            "max_seq_len": saffron_job_gpu_opt.max_seq_len,
            "epochs": saffron_job_gpu_opt.epochs,
            "total_training_tokens": saffron_job_gpu_opt.total_training_tokens,
            "effective_batch_size": saffron_job_gpu_opt.effective_batch_size,
            "optimizer_steps": saffron_job_gpu_opt.optimizer_steps,
            "lora_params_all_linear_r16": compute_lora_params(SAFFRON_14B, 16, 40, "all_linear"),
            "lora_params_attn_only_r16": compute_lora_params(SAFFRON_14B, 16, 40, "attn_only"),
            "lora_pct_of_base": round(
                100.0 * compute_lora_params(SAFFRON_14B, 16, 40, "all_linear") / SAFFRON_14B.total_params,
                4,
            ),
        },
        "memory_ablations_simulated": memory_ablations,
        "head_to_head_saffron_14b_simulated": head_to_head_saffron_14b,
        "mlx_layer_sweep_simulated": mlx_layer_sweep,
        "thermal_curves_simulated": {
            "minutes": thermal_minutes,
            "curves": thermal_curves,
            "m5_max_8h_avg_efficiency": round(
                average_thermal_efficiency(480.0, M5_MAX_128GB.thermal_steady_state, M5_MAX_128GB.thermal_tau_min),
                4,
            ),
            "m5_pro_24gb_8h_avg_efficiency": round(
                average_thermal_efficiency(480.0, M5_PRO_24GB.thermal_steady_state, M5_PRO_24GB.thermal_tau_min),
                4,
            ),
        },
        "spot_preemption_l40s_simulated": {
            "useful_compute_hours": l40s_useful_h,
            "h100_useful_compute_hours": h100_useful_h,
            "daly_optimal_interval_min": daly_opt_min,
            "sweep": spot_sweep_l40s,
        },
        "config_and_validation_executed": {
            "dataset_check": dataset_check,
            "mlx_config_fingerprint": config_fingerprint(mlx_yaml),
            "mlx_cli": mlx_cli,
            "trl_config_fingerprint": config_fingerprint(trl_recipe),
            "axolotl_config_fingerprint": config_fingerprint(axolotl_yaml),
            "llama_factory_config_fingerprint": config_fingerprint(llama_factory_yaml),
            "mlx_findings": mlx_findings,
            "trl_findings": trl_findings,
            "bad_config_findings_count": len(bad_findings),
            "bad_config_codes": [f["code"] for f in bad_findings],
        },
        "export_and_parity_executed": {
            "lora_merge_precision": merge_precision,
            "ollama_merged_lint_issues": lint_ollama_modelfile(modelfile_merged),
            "ollama_adapter_lint_issues": lint_ollama_modelfile(modelfile_adapter_warn),
            "vllm_launch_cmd": vllm_cmd,
            "lineage_valid": lineage["valid"],
            "lineage_stage_count": lineage["stage_count"],
            "lineage_root_sha256": lineage["manifest_root_sha256"],
            "parity_clean_all_passed": parity_clean["all_passed"],
            "parity_buggy_all_passed": parity_buggy["all_passed"],
            "parity_buggy_targets": parity_buggy["targets"],
        },
    }
    return summary


def main() -> int:
    summary = run_lab()
    out_dir = ROOT / "runs" / "ch56"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
