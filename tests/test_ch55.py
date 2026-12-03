"""Unit 55 (Supervised fine-tuning from first principles) pytest suite.

Covers exact math invariants, finite-difference gradient verification for LoRA,
rsLoRA, DoRA, and the causal SFT engine, NF4 codebook and double-quantisation
bit accounting, sequence packing and block-diagonal masking, learning-rate
schedules, training memory bounds, failure modes, and Lab 55 output schema.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from shlh.sftmath.engine import (
    IGNORE_INDEX,
    DoRALinear,
    LoRALinear,
    MiniCausalSFTModel,
    build_sft_example,
    compare_gradient_accumulation_bug,
    masked_cross_entropy,
    pack_sequences,
    rank_scaling_experiment,
    run_sft_experiment,
)
from shlh.sftmath.memory import (
    ALL_LINEAR_MODULES,
    ATTN_ALL_MODULES,
    ATTN_QV_MODULES,
    BYTES_PER_GB,
    BYTES_PER_GIB,
    MODEL_PRESETS,
    TransformerConfig,
    activation_memory_bytes,
    count_lora_params,
    estimate_training_memory,
    fit_summary_table,
)
from shlh.sftmath.nf4 import (
    build_nf4_codebook,
    compare_4bit_formats,
    dequantise_nf4_double,
    dequantise_nf4_single,
    nf4_bits_per_param,
    quantise_nf4_double,
    quantise_nf4_single,
)
from shlh.sftmath.schedule import (
    compute_batch_budget,
    cosine_lr_schedule,
    simulate_overfitting_curve,
    wsd_lr_schedule,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Training memory calculator & parameter accounting
# ---------------------------------------------------------------------------


def test_llama3_8b_parameter_count_is_exact() -> None:
    cfg = MODEL_PRESETS["llama3_8b"]
    # Exact analytical count: 2*128256*4096 + 65*4096 + 32*(4096*(4096+1024+1024+4096) + 3*4096*14336)
    expected = (
        2 * 128256 * 4096
        + (2 * 32 + 1) * 4096
        + 32 * (4096 * (4096 + 1024 + 1024 + 4096) + 3 * 4096 * 14336)
    )
    assert cfg.total_params == expected
    assert 8.0e9 < cfg.total_params < 8.1e9


def test_full_ft_static_memory_is_exact_16_bytes_per_param() -> None:
    cfg = MODEL_PRESETS["llama3_8b"]
    mb = estimate_training_memory(cfg, method="full_ft", optimiser="adamw_fp32")
    # 2B active BF16 + 2B BF16 grads + 4B FP32 master + 4B m + 4B v = 16 B/param
    assert mb.static_vram_bytes == 16 * cfg.total_params
    assert mb.total_vram_gb > mb.total_vram_gib  # decimal GB > binary GiB
    assert math.isclose(mb.total_vram_gb / mb.total_vram_gib, BYTES_PER_GIB / BYTES_PER_GB, rel_tol=1e-9)


def test_lora_and_dora_parameter_counts_scale_with_modules_and_rank() -> None:
    cfg = MODEL_PRESETS["llama3_8b"]
    qv = count_lora_params(cfg, rank=16, target_modules=ATTN_QV_MODULES)
    attn = count_lora_params(cfg, rank=16, target_modules=ATTN_ALL_MODULES)
    all_lin = count_lora_params(cfg, rank=16, target_modules=ALL_LINEAR_MODULES)
    dora = count_lora_params(cfg, rank=16, target_modules=ALL_LINEAR_MODULES, include_dora_magnitude=True)

    assert qv["trainable_params"] < attn["trainable_params"] < all_lin["trainable_params"]
    assert dora["trainable_params"] == all_lin["trainable_params"] + dora["dora_magnitude_params"]
    # Per layer DoRA adds d_out for each of 7 modules: 4096+1024+1024+4096+14336+14336+4096 = 43008
    assert dora["dora_magnitude_params"] == 32 * 43008


def test_memory_hierarchy_full_gt_lora_gt_qlora() -> None:
    cfg = MODEL_PRESETS["llama3_70b"]
    full = estimate_training_memory(cfg, method="full_ft", checkpoint_mode="full", chunked_cross_entropy=True)
    lora = estimate_training_memory(cfg, method="lora", checkpoint_mode="full", chunked_cross_entropy=True)
    qlora = estimate_training_memory(
        cfg, method="qlora", checkpoint_mode="full", optimiser="adamw_paged_8bit", chunked_cross_entropy=True
    )
    assert full.total_vram_gib > lora.total_vram_gib > qlora.total_vram_gib
    # 70B QLoRA fits inside a single 80 GiB H100 while BF16 LoRA (~136 GiB) and Full FT (>1,000 GiB) do not
    assert qlora.total_vram_gib < 60.0
    assert lora.total_vram_gib > 120.0
    assert full.total_vram_gib > 1000.0


def test_activation_checkpointing_reduces_memory_monotonically() -> None:
    cfg = MODEL_PRESETS["llama3_8b"]
    a_none = activation_memory_bytes(cfg, micro_batch_size=2, seq_len=4096, checkpoint_mode="none", chunked_cross_entropy=True)
    a_sqrt = activation_memory_bytes(cfg, micro_batch_size=2, seq_len=4096, checkpoint_mode="sqrt", chunked_cross_entropy=True)
    a_full = activation_memory_bytes(cfg, micro_batch_size=2, seq_len=4096, checkpoint_mode="full", chunked_cross_entropy=True)
    assert a_none["total_activation_bytes"] > a_sqrt["total_activation_bytes"] > a_full["total_activation_bytes"]
    assert a_sqrt["active_layers_stored"] == math.ceil(math.sqrt(cfg.num_layers))
    assert a_full["active_layers_stored"] == 1


def test_flash_attention_eliminates_quadratic_activation_explosion() -> None:
    cfg = MODEL_PRESETS["llama3_8b"]
    naive = activation_memory_bytes(cfg, 2, 4096, checkpoint_mode="none", use_flash_attention=False, chunked_cross_entropy=True)
    flash = activation_memory_bytes(cfg, 2, 4096, checkpoint_mode="none", use_flash_attention=True, chunked_cross_entropy=True)
    assert naive["total_activation_bytes"] > 3.0 * flash["total_activation_bytes"]


def test_transformer_config_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError):
        TransformerConfig("bad", 4, 100, 200, num_attention_heads=3, num_kv_heads=1, vocab_size=100)
    with pytest.raises(ValueError):
        count_lora_params(MODEL_PRESETS["llama3_8b"], rank=0)
    with pytest.raises(ValueError):
        count_lora_params(MODEL_PRESETS["llama3_8b"], rank=8, target_modules=("nonexistent_proj",))


# ---------------------------------------------------------------------------
# 2. NF4 quantile codebook & Double Quantisation
# ---------------------------------------------------------------------------


def test_nf4_codebook_exact_dettmers_properties() -> None:
    cb = build_nf4_codebook()
    assert cb.shape == (16,)
    assert np.all(np.diff(cb) > 0)  # strictly increasing
    assert cb[0] == -1.0
    assert cb[7] == 0.0  # exact zero representation
    assert cb[15] == 1.0
    # Match canonical Dettmers et al. (2023) / bitsandbytes NF4 entries to 1e-4
    assert math.isclose(cb[1], -0.6961928, abs_tol=1e-4)
    assert math.isclose(cb[6], -0.09105004, abs_tol=1e-4)
    assert math.isclose(cb[8], 0.0795803, abs_tol=1e-4)
    assert math.isclose(cb[14], 0.72295684, abs_tol=1e-4)


def test_nf4_double_quantisation_saves_0_373_bits_per_param() -> None:
    stats = nf4_bits_per_param(blocksize=64, double_blocksize=256)
    assert math.isclose(stats.single_quant_bits_per_param, 4.5, abs_tol=1e-12)
    assert math.isclose(stats.double_quant_bits_per_param, 4.126953125, abs_tol=1e-12)
    assert math.isclose(stats.bits_saved_per_param, 0.373046875, abs_tol=1e-12)
    # 65B * 0.373046875 / 8 / 1e9 ≈ 3.031 GB saved (matching QLoRA paper ~3 GB)
    assert 3.0 < stats.gb_saved_per_65b_params < 3.1


def test_nf4_codec_roundtrip_and_beats_int4_and_fp4_on_gaussian() -> None:
    rng = np.random.default_rng(123)
    w = rng.standard_normal((128, 128))
    enc_s = quantise_nf4_single(w, blocksize=64)
    rec_s = dequantise_nf4_single(enc_s)
    assert rec_s.shape == w.shape

    enc_d = quantise_nf4_double(w, blocksize=64, double_blocksize=256)
    rec_d = dequantise_nf4_double(enc_d)
    assert rec_d.shape == w.shape

    # Double quantisation introduces negligible extra RMSE (< 0.5% relative difference)
    rmse_s = float(np.sqrt(np.mean((w - rec_s) ** 2)))
    rmse_d = float(np.sqrt(np.mean((w - rec_d) ** 2)))
    assert abs(rmse_d - rmse_s) / rmse_s < 0.01

    bench = compare_4bit_formats(num_elements=32768, seed=5501)
    g = bench["gaussian_n01"]
    assert g["nf4_single_rmse"] < g["int4_uniform_rmse"]
    assert g["nf4_single_rmse"] < g["fp4_e2m1_rmse"]
    assert g["nf4_double_snr_db"] > g["int4_uniform_snr_db"]


def test_nf4_codec_handles_zero_blocks_and_non_multiple_lengths() -> None:
    w = np.zeros(75, dtype=np.float64)
    enc = quantise_nf4_double(w, blocksize=64, double_blocksize=256)
    rec = dequantise_nf4_double(enc)
    assert rec.shape == (75,)
    assert np.all(rec == 0.0)


# ---------------------------------------------------------------------------
# 3. Assistant masking, sequence packing, block-diagonal masks, GA bug
# ---------------------------------------------------------------------------


def test_assistant_only_masking_alignment_and_eos() -> None:
    ex = build_sft_example(prompt_ids=[1, 2, 3, 4], response_ids=[10, 11], eos_id=99, mask_prompt=True)
    # Full sequence: [1, 2, 3, 4, 10, 11, 99] (len 7) -> input len 6, labels len 6
    assert ex.input_ids.tolist() == [1, 2, 3, 4, 10, 11]
    # Positions 0, 1, 2 predict prompt tokens 2, 3, 4 -> masked to -100!
    # Position 3 (input=4, final prompt token) predicts response token 10 -> UNMASKED!
    assert ex.labels.tolist() == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 10, 11, 99]
    assert ex.has_eos and ex.eos_unmasked


def test_sequence_packing_resets_positions_and_blocks_cross_document_attention() -> None:
    ex1 = build_sft_example([1, 2, 3], [10, 11], eos_id=99)  # len 5
    ex2 = build_sft_example([4, 5], [12], eos_id=99)         # len 3
    packed = pack_sequences([ex1, ex2], max_seq_len=10, pad_id=0)

    assert packed.num_packs == 1
    assert packed.doc_ids[0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, -1, -1]
    assert packed.position_ids[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 0, 0]
    mask = packed.block_diag_masks[0]
    # Document 1 tokens (indices 5..7) must NEVER attend to document 0 tokens (indices 0..4)
    assert not np.any(mask.causal_mask_block_diag[5:8, 0:5])
    # Naive mask would have leaked 3 * 5 = 15 cross-doc pairs
    assert mask.cross_doc_leaked_pairs == 15
    # Padding slots attend to nothing
    assert not np.any(mask.causal_mask_block_diag[8:, :])


def test_packing_rejects_oversized_example() -> None:
    ex = build_sft_example([1] * 20, [2] * 5, eos_id=99)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        pack_sequences([ex], max_seq_len=16)


def test_masked_cross_entropy_matches_finite_differences_and_ignores_minus_100() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 1.0, size=(6, 10))
    labels = np.array([IGNORE_INDEX, IGNORE_INDEX, 3, 7, IGNORE_INDEX, 1])
    loss, d_logits, m = masked_cross_entropy(logits, labels)
    assert m == 3
    # Masked rows must have strictly zero gradient
    assert np.all(d_logits[0] == 0.0)
    assert np.all(d_logits[1] == 0.0)
    assert np.all(d_logits[4] == 0.0)

    # Central finite difference check
    eps = 1e-6
    for i in range(6):
        for j in range(10):
            lp = logits.copy()
            lm = logits.copy()
            lp[i, j] += eps
            lm[i, j] -= eps
            num_grad = (masked_cross_entropy(lp, labels)[0] - masked_cross_entropy(lm, labels)[0]) / (2 * eps)
            assert math.isclose(d_logits[i, j], num_grad, abs_tol=1e-7)


def test_gradient_accumulation_bug_quantifies_short_response_overweighting() -> None:
    res = compare_gradient_accumulation_bug([[2.0] * 10, [1.0] * 100])
    # Naive average = (2.0 + 1.0) / 2 = 1.5; exact token mean = (20 + 100) / 110 = 1.090909
    assert math.isclose(res["naive_microbatch_mean"], 1.5, abs_tol=1e-6)
    assert math.isclose(res["exact_token_weighted_mean"], 120.0 / 110.0, abs_tol=1e-5)
    assert math.isclose(res["short_to_long_token_weight_ratio"], 10.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. LoRA, rsLoRA, DoRA analytical gradients, identity, merge & training
# ---------------------------------------------------------------------------


def test_lora_step0_identity_and_finite_difference_gradients() -> None:
    rng = np.random.default_rng(42)
    W0 = rng.normal(0.0, 0.3, size=(5, 6))
    x = rng.normal(0.0, 1.0, size=(4, 6))
    layer = LoRALinear(W0, rank=3, alpha=6.0, use_rslora=False, rng=rng)

    # Step 0 exact identity because B = 0
    assert np.allclose(layer.forward(x), x @ W0.T, atol=1e-15)

    # Perturb B so grad_A is non-zero, then verify analytical grads vs central finite differences
    layer.B = rng.normal(0.0, 0.2, size=layer.B.shape)
    target = rng.normal(0.0, 1.0, size=(4, 5))

    def loss_fn() -> float:
        y = layer.forward(x)
        return 0.5 * float(np.sum((y - target) ** 2))

    y = layer.forward(x)
    layer.zero_grad()
    d_x = layer.backward(y - target)

    eps = 1e-6
    for param, grad in [(layer.A, layer.grad_A), (layer.B, layer.grad_B)]:
        for idx in np.ndindex(param.shape):
            orig = param[idx]
            param[idx] = orig + eps
            lp = loss_fn()
            param[idx] = orig - eps
            lm = loss_fn()
            param[idx] = orig
            assert math.isclose(grad[idx], (lp - lm) / (2 * eps), abs_tol=1e-6)

    # Exact merge equivalence
    assert np.max(np.abs(layer.forward(x) - layer.forward_merged(x))) < 1e-14
    assert d_x.shape == x.shape


def test_dora_step0_identity_exact_gradients_and_merge_equivalence() -> None:
    rng = np.random.default_rng(99)
    W0 = rng.normal(0.0, 0.4, size=(5, 6))
    x = rng.normal(0.0, 1.0, size=(3, 6))
    layer = DoRALinear(W0, rank=2, alpha=4.0, detach_norm=False, rng=rng)

    # Step 0 exact identity because B = 0 and m = ||W0||_c
    assert np.allclose(layer.forward(x), x @ W0.T, atol=1e-12)

    layer.B = rng.normal(0.0, 0.25, size=layer.B.shape)
    layer.m = layer.m * rng.uniform(0.8, 1.2, size=layer.m.shape)
    target = rng.normal(0.0, 1.0, size=(3, 5))

    def loss_fn() -> float:
        y = layer.forward(x)
        return 0.5 * float(np.sum((y - target) ** 2))

    y = layer.forward(x)
    layer.zero_grad()
    layer.backward(y - target)

    eps = 1e-6
    for param, grad in [(layer.A, layer.grad_A), (layer.B, layer.grad_B), (layer.m, layer.grad_m)]:
        for idx in np.ndindex(param.shape):
            orig = param[idx]
            param[idx] = orig + eps
            lp = loss_fn()
            param[idx] = orig - eps
            lm = loss_fn()
            param[idx] = orig
            assert math.isclose(grad[idx], (lp - lm) / (2 * eps), abs_tol=1e-6)

    assert np.max(np.abs(layer.forward(x) - layer.forward_merged(x))) < 1e-14


def test_rslora_stabilises_update_norm_across_ranks() -> None:
    rows = rank_scaling_experiment(ranks=(4, 16, 64, 256), alpha=16.0, lr=1e-3, seed=5502)
    lora_norms = [r["lora_delta_W_fro"] for r in rows]
    rs_norms = [r["rslora_delta_W_fro"] for r in rows]
    lora_grads = [r["lora_grad_B_norm"] for r in rows]
    rs_grads = [r["rslora_grad_B_norm"] for r in rows]
    # Standard LoRA collapses sharply across a 64x rank increase (~8x in grad_B, >6x in Delta W)
    assert lora_grads[0] / lora_grads[-1] > 7.5
    assert lora_norms[0] / lora_norms[-1] > 6.0
    # rsLoRA keeps both grad_B and AdamW Delta W tightly bounded across 64x rank increase
    assert max(rs_grads) / min(rs_grads) < 1.10
    assert max(rs_norms) / min(rs_norms) < 1.35


def test_lora_and_dora_sft_loops_converge_monotonically_with_exact_merge() -> None:
    res_lora = run_sft_experiment(mode="lora", mask_prompt=True, rank=4, alpha=8.0, steps=45, lr=0.025)
    res_dora = run_sft_experiment(mode="dora", mask_prompt=True, rank=4, alpha=8.0, steps=45, lr=0.025)

    for res in (res_lora, res_dora):
        assert res.step0_identity_max_diff < 1e-11
        assert res.monotonic_decrease
        assert res.final_assistant_loss < 0.2 * res.initial_assistant_loss
        assert res.final_eos_prob > 0.85
        assert res.merge_max_abs_diff < 1e-12


def test_assistant_masking_outperforms_unmasked_loss_and_eos_bug_breaks_stopping() -> None:
    masked = run_sft_experiment(mode="lora", mask_prompt=True, steps=45, lr=0.025)
    unmasked = run_sft_experiment(mode="lora", mask_prompt=False, steps=45, lr=0.025)
    eos_bug = run_sft_experiment(mode="lora", mask_prompt=True, mask_eos_bug=True, steps=45, lr=0.025)

    # Assistant-only masking achieves lower assistant-token loss than unmasked full-sequence SFT
    assert masked.final_assistant_loss < unmasked.final_assistant_loss
    # Masking EOS destroys stopping probability (stays near random 1/32 ~ 0.03)
    assert eos_bug.final_eos_prob < 0.15
    assert masked.final_eos_prob > 0.85


def test_mini_causal_model_block_diagonal_mask_prevents_cross_doc_gradient_leak() -> None:
    model = MiniCausalSFTModel(mode="lora", rank=2, alpha=4.0, seed=55)
    ex1 = build_sft_example([1, 2, 3], [19, 20], eos_id=29)
    ex2 = build_sft_example([4, 5, 6], [24, 25], eos_id=29)
    packed = pack_sequences([ex1, ex2], max_seq_len=12, pad_id=0)
    mask = packed.block_diag_masks[0].causal_mask_block_diag

    z_packed = model.forward(packed.input_ids[0], position_ids=packed.position_ids[0], attn_mask=mask)
    z_ex2_solo = model.forward(ex2.input_ids)
    # Document 2 sits at indices 5..9 in packed sequence; outputs must match solo forward pass exactly!
    assert np.allclose(z_packed[5:10], z_ex2_solo, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Hyperparameter discipline: batch budget, Cosine & WSD LR schedules
# ---------------------------------------------------------------------------


def test_batch_budget_effective_tokens_and_steps() -> None:
    b = compute_batch_budget(
        micro_batch_size=2,
        grad_accum_steps=8,
        data_parallel_replicas=1,
        seq_len=2048,
        dataset_examples=2000,
        avg_tokens_per_example=1150,
        epochs=3.0,
        packing_efficiency=0.95,
    )
    assert b.effective_batch_sequences == 16
    assert b.effective_batch_tokens == round(16 * 2048 * 0.95)
    assert b.steps_per_epoch == math.ceil((2000 * 1150) / b.effective_batch_tokens)
    assert b.total_optimiser_steps == b.steps_per_epoch * 3


def test_cosine_and_wsd_lr_schedules_boundary_conditions() -> None:
    cos = cosine_lr_schedule(total_steps=200, peak_lr=2e-4, warmup_ratio=0.05, min_lr_ratio=0.1)
    assert len(cos) == 200
    assert cos[0].phase == "warmup"
    assert math.isclose(cos[9].lr, 2e-4, rel_tol=1e-9)
    assert math.isclose(cos[-1].lr, 2e-5, rel_tol=1e-9)

    wsd = wsd_lr_schedule(total_steps=200, peak_lr=2e-4, warmup_ratio=0.05, decay_ratio=0.20, min_lr_ratio=0.0)
    assert len(wsd) == 200
    stable_pts = [p for p in wsd if p.phase == "stable"]
    assert len(stable_pts) == 150
    assert all(math.isclose(p.lr, 2e-4, rel_tol=1e-12) for p in stable_pts)
    assert math.isclose(wsd[-1].lr, 0.0, abs_tol=1e-12)


def test_overfitting_simulation_small_corpus_overfits_earlier() -> None:
    small = simulate_overfitting_curve(dataset_size=2000, max_epochs=8)
    large = simulate_overfitting_curve(dataset_size=20000, max_epochs=8)
    assert small.best_epoch < large.best_epoch
    assert small.generalisation_gaps[-1] > large.generalisation_gaps[-1]


# ---------------------------------------------------------------------------
# 6. Lab runner output schema & invariant verification
# ---------------------------------------------------------------------------


def test_lab_summary_json_exists_and_passes_all_invariants() -> None:
    summary_path = CODE_ROOT / "runs" / "ch55" / "summary.json"
    assert summary_path.exists(), "Run labs/ch55/run_ch55.py before pytest"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 55
    assert "PASS" in data["status"]
    assert set(data["memory_tables"].keys()) == {"llama3_8b", "gemma4_31b_class", "llama3_70b"}
    assert len(data["nf4"]["codebook"]) == 16
    assert data["sft_training_runs"]["lora_masked"]["monotonic_decrease"] is True
    assert data["sft_training_runs"]["dora_masked"]["monotonic_decrease"] is True
    assert data["sft_training_runs"]["lora_masked"]["merge_max_abs_diff"] < 1e-12
    assert data["sft_training_runs"]["dora_masked"]["merge_max_abs_diff"] < 1e-12
    assert data["packing_and_masking"]["packed_efficiency_pct"] > 90.0
