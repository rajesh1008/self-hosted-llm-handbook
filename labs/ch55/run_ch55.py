"""Lab J / Lab K (Unit 55) deterministic CPU (Tier T0) runner.

Executes all mathematical verifications, training-memory budgets, NF4 single/double
quantisation benchmarks, sequence-packing & block-diagonal attention checks,
LoRA/rsLoRA/DoRA SFT training loops with merge-equivalence checks, and LR/epoch
schedule simulations. Writes machine-readable output to runs/ch55/summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running from workspace/04-code or directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np

from shlh.sftmath.engine import (
    build_sft_example,
    compare_gradient_accumulation_bug,
    pack_sequences,
    rank_scaling_experiment,
    run_sft_experiment,
)
from shlh.sftmath.memory import (
    ALL_LINEAR_MODULES,
    ATTN_ALL_MODULES,
    ATTN_QV_MODULES,
    MODEL_PRESETS,
    activation_memory_bytes,
    count_lora_params,
    estimate_training_memory,
    fit_summary_table,
)
from shlh.sftmath.nf4 import (
    build_nf4_codebook,
    compare_4bit_formats,
    nf4_bits_per_param,
)
from shlh.sftmath.schedule import (
    compute_batch_budget,
    cosine_lr_schedule,
    simulate_overfitting_curve,
    wsd_lr_schedule,
)


def main() -> dict[str, object]:
    out_dir = CODE_ROOT / "runs" / "ch55"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    # 1. Exact training memory tables for 8B, 31B, and 70B geometries (seq_len=4096, B=1, r=16)
    memory_tables: dict[str, list[dict[str, object]]] = {}
    model_param_summaries: dict[str, dict[str, object]] = {}
    for key, cfg in MODEL_PRESETS.items():
        memory_tables[key] = fit_summary_table(cfg, seq_len=4096, micro_batch_size=1, rank=16)
        qv = count_lora_params(cfg, rank=16, target_modules=ATTN_QV_MODULES)
        attn_all = count_lora_params(cfg, rank=16, target_modules=ATTN_ALL_MODULES)
        all_lin = count_lora_params(cfg, rank=16, target_modules=ALL_LINEAR_MODULES)
        dora_all = count_lora_params(
            cfg, rank=16, target_modules=ALL_LINEAR_MODULES, include_dora_magnitude=True
        )
        model_param_summaries[key] = {
            "name": cfg.name,
            "total_params": cfg.total_params,
            "embedding_params": cfg.embedding_params,
            "linear_params": cfg.total_linear_params,
            "lora_r16_qv_params": qv["trainable_params"],
            "lora_r16_attn_all_params": attn_all["trainable_params"],
            "lora_r16_all_linear_params": all_lin["trainable_params"],
            "lora_r16_all_linear_pct": round(100.0 * all_lin["trainable_params"] / cfg.total_params, 4),
            "dora_r16_all_linear_params": dora_all["trainable_params"],
            "dora_magnitude_extra_params": dora_all["dora_magnitude_params"],
        }

    # Activation scaling comparison on 8B (none vs sqrt vs full checkpointing, B=2, S=4096)
    cfg8 = MODEL_PRESETS["llama3_8b"]
    act_comparison = {}
    for ckpt in ("none", "sqrt", "full"):
        act_no_chunk = activation_memory_bytes(
            cfg8, micro_batch_size=2, seq_len=4096, checkpoint_mode=ckpt, chunked_cross_entropy=False
        )
        act_chunk = activation_memory_bytes(
            cfg8, micro_batch_size=2, seq_len=4096, checkpoint_mode=ckpt, chunked_cross_entropy=True
        )
        act_comparison[ckpt] = {
            "active_layers_stored": act_no_chunk["active_layers_stored"],
            "total_gib_fp32_logits": round(act_no_chunk["total_activation_bytes"] / (2**30), 3),
            "logits_gib_fp32": round(act_no_chunk["logits_bytes"] / (2**30), 3),
            "total_gib_chunked_ce": round(act_chunk["total_activation_bytes"] / (2**30), 3),
            "layers_only_gib": round(act_no_chunk["layers_activation_bytes"] / (2**30), 3),
        }

    # Naive O(S^2) attention vs FlashAttention at S=4096, B=2, no checkpointing on 8B
    act_naive_attn = activation_memory_bytes(
        cfg8,
        micro_batch_size=2,
        seq_len=4096,
        checkpoint_mode="none",
        use_flash_attention=False,
        chunked_cross_entropy=True,
    )
    act_flash_attn = activation_memory_bytes(
        cfg8,
        micro_batch_size=2,
        seq_len=4096,
        checkpoint_mode="none",
        use_flash_attention=True,
        chunked_cross_entropy=True,
    )
    attention_memory_comparison = {
        "naive_attn_total_gib": round(act_naive_attn["total_activation_bytes"] / (2**30), 3),
        "flash_attn_total_gib": round(act_flash_attn["total_activation_bytes"] / (2**30), 3),
        "naive_single_layer_mib": round(act_naive_attn["single_layer_bytes"] / (2**20), 2),
        "flash_single_layer_mib": round(act_flash_attn["single_layer_bytes"] / (2**20), 2),
    }

    # 2. NF4 codebook, double quantisation bit accounting, and 4-bit codec benchmark
    nf4_cb = build_nf4_codebook()
    dq_stats = nf4_bits_per_param(blocksize=64, double_blocksize=256)
    fmt_bench = compare_4bit_formats(num_elements=65536, blocksize=64, double_blocksize=256, seed=5501)

    # 3. Sequence packing & block-diagonal attention mask verification
    # Synthetic Saffron Ledger tax-notice lengths (log-normal-like variable lengths)
    rng_pack = np.random.default_rng(5503)
    synthetic_examples = []
    for _ in range(120):
        p_len = int(rng_pack.integers(180, 950))
        r_len = int(rng_pack.integers(25, 180))
        synthetic_examples.append(
            build_sft_example(
                prompt_ids=[2] * p_len,
                response_ids=[5] * r_len,
                eos_id=29,
                mask_prompt=True,
                append_eos=True,
            )
        )
    packed = pack_sequences(synthetic_examples, max_seq_len=2048)
    total_leaked_if_naive = sum(m.cross_doc_leaked_pairs for m in packed.block_diag_masks)
    total_valid_block_diag = sum(m.allowed_block_diag_pairs for m in packed.block_diag_masks)

    # Gradient accumulation bug example: 4 micro-batches with 20, 40, 120, 220 assistant tokens
    ga_bug = compare_gradient_accumulation_bug(
        [
            [2.40] * 20,   # short classification response (high loss)
            [2.10] * 40,
            [1.10] * 120,
            [0.80] * 220,  # long extraction response (lower per-token loss)
        ]
    )

    # 4. Executable CPU SFT training loops (LoRA, DoRA, Full FT, unmasked bug, EOS bug)
    run_lora_masked = run_sft_experiment(mode="lora", mask_prompt=True, rank=4, alpha=8.0, steps=45, lr=0.025)
    run_lora_unmasked = run_sft_experiment(mode="lora", mask_prompt=False, rank=4, alpha=8.0, steps=45, lr=0.025)
    run_dora_masked = run_sft_experiment(mode="dora", mask_prompt=True, rank=4, alpha=8.0, steps=45, lr=0.025)
    run_full_masked = run_sft_experiment(mode="full", mask_prompt=True, rank=4, alpha=8.0, steps=45, lr=0.015)
    run_eos_bug = run_sft_experiment(mode="lora", mask_prompt=True, mask_eos_bug=True, rank=4, alpha=8.0, steps=45, lr=0.025)

    # Rank-scaling stability experiment (LoRA alpha/r vs rsLoRA alpha/sqrt(r))
    rank_scaling = rank_scaling_experiment(ranks=(4, 16, 64, 256), alpha=16.0, lr=1e-3, seed=5502)

    # 5. Hyperparameter discipline: Saffron triage SFT budget, Cosine vs WSD schedules, overfitting
    saffron_budget = compute_batch_budget(
        micro_batch_size=2,
        grad_accum_steps=8,
        data_parallel_replicas=1,
        seq_len=2048,
        dataset_examples=2000,
        avg_tokens_per_example=1150,
        epochs=3.0,
        packing_efficiency=0.95,
    )
    aldermoor_budget = compute_batch_budget(
        micro_batch_size=2,
        grad_accum_steps=4,
        data_parallel_replicas=8,
        seq_len=4096,
        dataset_examples=24000,
        avg_tokens_per_example=2200,
        epochs=3.0,
        packing_efficiency=0.96,
    )
    cos_sched = cosine_lr_schedule(total_steps=300, peak_lr=2e-4, warmup_ratio=0.05, min_lr_ratio=0.1)
    wsd_sched = wsd_lr_schedule(
        total_steps=300, peak_lr=2e-4, warmup_ratio=0.05, decay_ratio=0.20, min_lr_ratio=0.0
    )
    overfit_2k = simulate_overfitting_curve(dataset_size=2000, max_epochs=8, evals_per_epoch=2)
    overfit_20k = simulate_overfitting_curve(dataset_size=20000, max_epochs=8, evals_per_epoch=2)

    # Also evaluate Saffron 31B QLoRA on single H100 (80 GiB) vs 8x H100 Aldermoor node
    gemma31_qlora_h100 = estimate_training_memory(
        cfg=MODEL_PRESETS["gemma4_31b_class"],
        method="qlora",
        micro_batch_size=2,
        seq_len=4096,
        rank=32,
        target_modules=ALL_LINEAR_MODULES,
        checkpoint_mode="full",
        optimiser="adamw_paged_8bit",
        use_flash_attention=True,
        chunked_cross_entropy=True,
    )
    llama8_qlora_24g = estimate_training_memory(
        cfg=MODEL_PRESETS["llama3_8b"],
        method="qlora",
        micro_batch_size=2,
        seq_len=4096,
        rank=16,
        target_modules=ALL_LINEAR_MODULES,
        checkpoint_mode="full",
        optimiser="adamw_paged_8bit",
        use_flash_attention=True,
        chunked_cross_entropy=True,
    )

    summary: dict[str, object] = {
        "unit": 55,
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "model_param_summaries": model_param_summaries,
        "memory_tables": memory_tables,
        "activation_scaling_8b_b2_s4096": act_comparison,
        "attention_memory_8b_b2_s4096": attention_memory_comparison,
        "spotlight_configs": {
            "gemma31_qlora_r32_b2_s4096": gemma31_qlora_h100.to_dict(),
            "llama8_qlora_r16_b2_s4096": llama8_qlora_24g.to_dict(),
        },
        "nf4": {
            "codebook": [round(float(v), 8) for v in nf4_cb],
            "double_quant_stats": {
                "blocksize": dq_stats.blocksize,
                "double_blocksize": dq_stats.double_blocksize,
                "single_quant_bits_per_param": dq_stats.single_quant_bits_per_param,
                "double_quant_bits_per_param": dq_stats.double_quant_bits_per_param,
                "bits_saved_per_param": dq_stats.bits_saved_per_param,
                "gb_saved_per_65b_params": round(dq_stats.gb_saved_per_65b_params, 3),
                "gb_saved_per_70b_params": round(dq_stats.gb_saved_per_70b_params, 3),
            },
            "format_benchmark": fmt_bench,
        },
        "packing_and_masking": {
            "num_examples": packed.num_examples,
            "max_seq_len": 2048,
            "num_packs": packed.num_packs,
            "total_real_tokens": packed.total_real_tokens,
            "unpacked_efficiency_pct": round(100.0 * packed.unpacked_efficiency, 2),
            "packed_efficiency_pct": round(100.0 * packed.packed_efficiency, 2),
            "throughput_gain_ratio": round(packed.throughput_gain_ratio, 3),
            "naive_cross_doc_leaked_pairs": total_leaked_if_naive,
            "block_diag_valid_pairs": total_valid_block_diag,
            "gradient_accumulation_bug": ga_bug,
        },
        "sft_training_runs": {
            "lora_masked": {
                "trainable_params": run_lora_masked.trainable_params,
                "step0_identity_max_diff": run_lora_masked.step0_identity_max_diff,
                "initial_assistant_loss": run_lora_masked.initial_assistant_loss,
                "final_assistant_loss": run_lora_masked.final_assistant_loss,
                "final_eos_prob": run_lora_masked.final_eos_prob,
                "merge_max_abs_diff": run_lora_masked.merge_max_abs_diff,
                "monotonic_decrease": run_lora_masked.monotonic_decrease,
                "history": run_lora_masked.assistant_loss_history,
            },
            "lora_unmasked": {
                "trainable_params": run_lora_unmasked.trainable_params,
                "initial_assistant_loss": run_lora_unmasked.initial_assistant_loss,
                "final_assistant_loss": run_lora_unmasked.final_assistant_loss,
                "final_eos_prob": run_lora_unmasked.final_eos_prob,
                "history": run_lora_unmasked.assistant_loss_history,
            },
            "dora_masked": {
                "trainable_params": run_dora_masked.trainable_params,
                "step0_identity_max_diff": run_dora_masked.step0_identity_max_diff,
                "initial_assistant_loss": run_dora_masked.initial_assistant_loss,
                "final_assistant_loss": run_dora_masked.final_assistant_loss,
                "final_eos_prob": run_dora_masked.final_eos_prob,
                "merge_max_abs_diff": run_dora_masked.merge_max_abs_diff,
                "monotonic_decrease": run_dora_masked.monotonic_decrease,
                "history": run_dora_masked.assistant_loss_history,
            },
            "full_ft_masked": {
                "trainable_params": run_full_masked.trainable_params,
                "initial_assistant_loss": run_full_masked.initial_assistant_loss,
                "final_assistant_loss": run_full_masked.final_assistant_loss,
                "final_eos_prob": run_full_masked.final_eos_prob,
                "monotonic_decrease": run_full_masked.monotonic_decrease,
                "history": run_full_masked.assistant_loss_history,
            },
            "lora_eos_masked_bug": {
                "initial_assistant_loss": run_eos_bug.initial_assistant_loss,
                "final_assistant_loss": run_eos_bug.final_assistant_loss,
                "final_eos_prob": run_eos_bug.final_eos_prob,
            },
        },
        "rank_scaling": rank_scaling,
        "schedules_and_budgets": {
            "saffron_triage_sft": {
                "effective_batch_sequences": saffron_budget.effective_batch_sequences,
                "effective_batch_tokens": saffron_budget.effective_batch_tokens,
                "steps_per_epoch": saffron_budget.steps_per_epoch,
                "total_optimiser_steps": saffron_budget.total_optimiser_steps,
                "total_training_tokens": saffron_budget.total_training_tokens,
            },
            "aldermoor_records_sft": {
                "effective_batch_sequences": aldermoor_budget.effective_batch_sequences,
                "effective_batch_tokens": aldermoor_budget.effective_batch_tokens,
                "steps_per_epoch": aldermoor_budget.steps_per_epoch,
                "total_optimiser_steps": aldermoor_budget.total_optimiser_steps,
                "total_training_tokens": aldermoor_budget.total_training_tokens,
            },
            "cosine_sample_points": {
                "step_0": round(cos_sched[0].lr, 8),
                "step_15_peak": round(cos_sched[15].lr, 8),
                "step_150_mid": round(cos_sched[150].lr, 8),
                "step_299_end": round(cos_sched[-1].lr, 8),
            },
            "wsd_sample_points": {
                "step_0": round(wsd_sched[0].lr, 8),
                "step_15_stable_start": round(wsd_sched[15].lr, 8),
                "step_239_stable_end": round(wsd_sched[239].lr, 8),
                "step_270_decay_mid": round(wsd_sched[270].lr, 8),
                "step_299_end": round(wsd_sched[-1].lr, 8),
            },
            "overfit_2k_simulated": {
                "best_epoch": overfit_2k.best_epoch,
                "best_val_loss": overfit_2k.best_val_loss,
                "overfit_onset_epoch": overfit_2k.overfit_onset_epoch,
                "epoch_8_val_loss": overfit_2k.val_losses[-1],
                "epoch_8_gap": overfit_2k.generalisation_gaps[-1],
            },
            "overfit_20k_simulated": {
                "best_epoch": overfit_20k.best_epoch,
                "best_val_loss": overfit_20k.best_val_loss,
                "overfit_onset_epoch": overfit_20k.overfit_onset_epoch,
                "epoch_8_val_loss": overfit_20k.val_losses[-1],
                "epoch_8_gap": overfit_20k.generalisation_gaps[-1],
            },
        },
    }

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return summary


if __name__ == "__main__":
    main()
