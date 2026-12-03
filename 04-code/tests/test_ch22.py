"""Unit and integration tests for Chapter 22 (Framework 4 — The memory budget)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.membudget import (
    ACCELERATORS,
    BINARY_GIB,
    DECIMAL_GB,
    MODELS,
    PRECISIONS,
    LayerGroupSpec,
    ModelSpec,
    PrecisionSpec,
    bytes_to_gb,
    bytes_to_gib,
    compare_node_topologies,
    compute_activation_memory,
    compute_kv_memory,
    compute_kv_per_token_unbounded,
    compute_runtime_overhead,
    compute_weight_memory,
    evaluate_memory_budget,
    gb_to_bytes,
    gb_to_gib,
    gib_to_bytes,
    gib_to_gb,
    simulate_prefill_cliff,
    solve_max_concurrency,
    solve_max_context,
)


def test_decimal_gb_vs_binary_gib_conversions() -> None:
    assert DECIMAL_GB == 1_000_000_000
    assert BINARY_GIB == 1_073_741_824
    assert math.isclose(gb_to_gib(80.0), 74.50580597, rel_tol=1e-6)
    assert math.isclose(gib_to_gb(80.0), 85.89934592, rel_tol=1e-6)
    assert gb_to_bytes(1.0) == 1_000_000_000
    assert gib_to_bytes(1.0) == 1_073_741_824
    assert math.isclose(bytes_to_gb(BINARY_GIB), 1.073741824, rel_tol=1e-9)
    assert math.isclose(bytes_to_gib(DECIMAL_GB), 0.9313225746, rel_tol=1e-9)


def test_precision_effective_bits_include_block_scales() -> None:
    assert PRECISIONS["fp32"].effective_bits_per_param == 32.0
    assert PRECISIONS["bf16"].effective_bits_per_param == 16.0
    assert PRECISIONS["mxfp4"].effective_bits_per_param == 4.25
    assert PRECISIONS["nvfp4"].effective_bits_per_param == 4.50
    assert math.isclose(PRECISIONS["int4_awq_g128"].effective_bits_per_param, 4.15625, rel_tol=1e-9)
    assert math.isclose(PRECISIONS["int4_g64"].effective_bits_per_param, 4.5, rel_tol=1e-9)


def test_weight_memory_unquantised_floor_and_moe_total_params() -> None:
    m70 = MODELS["llama3_70b"]
    pure_mxfp4 = compute_weight_memory(m70, PRECISIONS["mxfp4"], include_unquantised_floor=False)
    real_mxfp4 = compute_weight_memory(m70, PRECISIONS["mxfp4"], include_unquantised_floor=True)
    # Pure MXFP4: 70.5537B * 4.25 / 8 ~= 37.48 GB
    assert 37.4 < bytes_to_gb(pure_mxfp4.total_replica_bytes) < 37.6
    # Unquantised embeddings + lm_head (~2.1B params in BF16 = 4.2 GB) raises total by ~3.1 GB
    assert real_mxfp4.total_replica_bytes > pure_mxfp4.total_replica_bytes + 2_500_000_000
    assert real_mxfp4.unquantised_bytes > 4_000_000_000

    # MoE weights scale with TOTAL params (397B), NOT active params (17B)
    qwen = MODELS["qwen3_5_397b_a17b"]
    qwen_w = compute_weight_memory(qwen, PRECISIONS["mxfp4"], include_unquantised_floor=False)
    assert math.isclose(bytes_to_gb(qwen_w.total_replica_bytes), 210.90625, rel_tol=1e-4)


def test_kv_per_token_matches_chapter8_gqa_and_mla() -> None:
    # 8B GQA: 2 * 32 * 8 * 128 * 2 = 131,072 B/tok (128 KiB)
    assert compute_kv_per_token_unbounded(MODELS["llama3_8b"], PRECISIONS["bf16"]) == 131_072
    assert compute_kv_per_token_unbounded(MODELS["llama3_8b"], PRECISIONS["fp8_raw"]) == 65_536

    # 70B GQA: 2 * 80 * 8 * 128 * 2 = 327,680 B/tok (320 KiB)
    assert compute_kv_per_token_unbounded(MODELS["llama3_70b"], PRECISIONS["bf16"]) == 327_680
    assert compute_kv_per_token_unbounded(MODELS["llama3_70b"], PRECISIONS["fp8_raw"]) == 163_840

    # DeepSeek-V3 MLA: 61 * (512 + 64) * 2 = 70,272 B/tok
    assert compute_kv_per_token_unbounded(MODELS["deepseek_v3"], PRECISIONS["bf16"]) == 70_272
    assert compute_kv_per_token_unbounded(MODELS["deepseek_v3"], PRECISIONS["fp8_raw"]) == 35_136

    # Gemma 4 31B global K=V: 1 * 10 * 4 * 512 * 2 = 40,960 B/tok
    assert compute_kv_per_token_unbounded(MODELS["gemma4_31b"], PRECISIONS["bf16"]) == 40_960


def test_kv_32_sequences_at_16384_exact_bytes() -> None:
    # 70B GQA: 32 * 16384 * 327680 = 171,798,691,840 B = 171.799 GB = 160.000 GiB
    kv70 = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 32, 16384, paged_waste_mode="none")
    assert kv70.logical_total_replica_bytes == 171_798_691_840
    assert math.isclose(bytes_to_gib(kv70.logical_total_replica_bytes), 160.0, rel_tol=1e-9)

    # DeepSeek-V3 MLA: 32 * 16384 * 70272 = 36,842,766,336 B = 36.843 GB
    kv_mla = compute_kv_memory(MODELS["deepseek_v3"], PRECISIONS["bf16"], 32, 16384, paged_waste_mode="none")
    assert kv_mla.logical_total_replica_bytes == 36_842_766_336
    assert math.isclose(bytes_to_gb(kv_mla.logical_total_replica_bytes), 36.842766, rel_tol=1e-5)


def test_hybrid_sliding_window_caps_at_window_length() -> None:
    gemma = MODELS["gemma4_31b"]
    # At 44,500 tokens: sliding capped at 1,024 -> 838,860,800 B; global = 40,960 * 44,500 = 1,822,720,000 B
    kv = compute_kv_memory(gemma, PRECISIONS["bf16"], 1, 44500, paged_waste_mode="none")
    assert kv.fixed_bytes_per_seq_replica == 838_860_800
    assert kv.logical_bytes_per_seq_replica == 838_860_800 + 40_960 * 44_500
    assert math.isclose(bytes_to_gb(kv.logical_bytes_per_seq_replica), 2.6615808, rel_tol=1e-6)

    # Below the 1,024 window (at 512 tokens), sliding takes half of 838,860,800
    kv_short = compute_kv_memory(gemma, PRECISIONS["bf16"], 1, 512, paged_waste_mode="none")
    assert kv_short.fixed_bytes_per_seq_replica == 419_430_400


def test_mha_vs_mqa_vs_gqa_ratio() -> None:
    mha = ModelSpec(
        key="mha_t", name="MHA", total_params=8_000_000_000, active_params=8_000_000_000,
        num_layers=32, hidden_size=4096, ffn_intermediate_size=14336, vocab_size=32000,
        num_query_heads=32, head_dim=128,
        attention_groups=(LayerGroupSpec("mha", 32, n_kv_heads=32, head_dim=128),),
    )
    mqa = ModelSpec(
        key="mqa_t", name="MQA", total_params=8_000_000_000, active_params=8_000_000_000,
        num_layers=32, hidden_size=4096, ffn_intermediate_size=14336, vocab_size=32000,
        num_query_heads=32, head_dim=128,
        attention_groups=(LayerGroupSpec("mqa", 32, n_kv_heads=1, head_dim=128),),
    )
    mha_b = compute_kv_per_token_unbounded(mha, PRECISIONS["bf16"])
    gqa_b = compute_kv_per_token_unbounded(MODELS["llama3_8b"], PRECISIONS["bf16"])
    mqa_b = compute_kv_per_token_unbounded(mqa, PRECISIONS["bf16"])
    assert mha_b == 4 * gqa_b
    assert gqa_b == 8 * mqa_b
    assert mha_b == 32 * mqa_b


def test_paged_attention_internal_fragmentation() -> None:
    # Block size 16: at seq_len=16384 (exact multiple), exact waste is 0
    kv_aligned = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 10, 16384, block_size=16, paged_waste_mode="exact")
    assert kv_aligned.paged_waste_replica_bytes == 0

    # At seq_len=16385, each of 10 sequences wastes 15 token slots = 150 * 327,680 B
    kv_unaligned = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 10, 16385, block_size=16, paged_waste_mode="exact")
    assert kv_unaligned.paged_waste_replica_bytes == 10 * 15 * 327_680

    # Expected mode averages (block_size - 1) / 2 = 7.5 tokens wasted per sequence
    kv_exp = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 10, 16384, block_size=16, paged_waste_mode="expected")
    assert kv_exp.paged_waste_replica_bytes == int(10 * 7.5 * 327_680)


def test_prefix_caching_reduces_kv_cache() -> None:
    no_apc = compute_kv_memory(MODELS["gemma4_31b"], PRECISIONS["bf16"], 10, 10250, block_size=16, prefix_shared_tokens=0)
    with_apc = compute_kv_memory(MODELS["gemma4_31b"], PRECISIONS["bf16"], 10, 10250, block_size=16, prefix_shared_tokens=3500)
    # 9 sequences save ~3,500 tokens on the 40,960 B/tok global layer group (~1.29 GB)
    assert no_apc.logical_total_replica_bytes - with_apc.logical_total_replica_bytes == 9 * 3500 * 40_960


def test_tp_kv_sharding_and_mla_replication() -> None:
    # 70B has 8 KV heads: TP=4 shards KV cleanly by 4; TP=16 replicates beyond 8 KV heads
    kv_tp1 = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 4, 4096, tp_degree=1)
    kv_tp4 = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 4, 4096, tp_degree=4)
    kv_tp16 = compute_kv_memory(MODELS["llama3_70b"], PRECISIONS["bf16"], 4, 4096, tp_degree=16)
    assert kv_tp4.per_gpu_logical_bytes == kv_tp1.per_gpu_logical_bytes // 4
    assert not kv_tp4.replicated_due_to_tp
    assert kv_tp16.replicated_due_to_tp
    assert kv_tp16.per_gpu_logical_bytes == kv_tp1.per_gpu_logical_bytes // 8

    # DeepSeek-V3 MLA replicates latent vector across all TP ranks
    mla_tp1 = compute_kv_memory(MODELS["deepseek_v3"], PRECISIONS["bf16"], 4, 4096, tp_degree=1)
    mla_tp8 = compute_kv_memory(MODELS["deepseek_v3"], PRECISIONS["bf16"], 4, 4096, tp_degree=8)
    assert mla_tp8.replicated_due_to_tp
    assert mla_tp8.per_gpu_logical_bytes == mla_tp1.per_gpu_logical_bytes


def test_chunked_prefill_and_flash_attention_cap_activations() -> None:
    m70 = MODELS["llama3_70b"]
    fa_chunked = compute_activation_memory(m70, prefill_tokens=65536, chunked_prefill_tokens=4096, use_flash_attention=True)
    fa_unchunked = compute_activation_memory(m70, prefill_tokens=65536, chunked_prefill_tokens=None, use_flash_attention=True)
    fa_all_logits = compute_activation_memory(
        m70, prefill_tokens=65536, chunked_prefill_tokens=None, use_flash_attention=True, compute_all_prompt_logits=True
    )
    naive = compute_activation_memory(m70, prefill_tokens=16384, chunked_prefill_tokens=None, use_flash_attention=False)

    assert fa_chunked.effective_tokens == 4096
    assert fa_unchunked.effective_tokens == 65536
    assert fa_unchunked.per_gpu_bytes > 10 * fa_chunked.per_gpu_bytes
    # All-prompt logits at 65,536 * 128,256 * 4 B = 33.62 GB alone!
    assert bytes_to_gb(fa_all_logits.logits_buffer_bytes) > 33.0
    # Naive unfused attention at 16,384 tokens: 2 * 64 * 16384^2 * 2 B = 68.72 GB!
    assert bytes_to_gb(naive.attention_workspace_bytes) > 68.0


def test_framework4_sum_invariant_exact() -> None:
    bd = evaluate_memory_budget(
        MODELS["llama3_70b"],
        ACCELERATORS["h200_sxm_141gb"],
        PRECISIONS["fp8"],
        PRECISIONS["bf16"],
        batch_size=8,
        seq_len=16385,
        tp_degree=1,
        block_size=16,
    )
    recomputed = (
        bd.weights.per_gpu_bytes
        + bd.kv_cache.per_gpu_logical_bytes
        + bd.activations.per_gpu_bytes
        + bd.runtime.per_gpu_bytes
        + bd.total_fragmentation_and_headroom_bytes
    )
    assert bd.per_gpu_required_bytes == recomputed
    assert bd.total_fragmentation_and_headroom_bytes == (
        bd.kv_cache.per_gpu_paged_waste_bytes + bd.allocator_headroom_bytes
    )


def test_70b_thought_experiment_on_80gb_h100() -> None:
    m70 = MODELS["llama3_70b"]
    h100 = ACCELERATORS["h100_sxm_80gb"]
    # BF16 weights (~141 GB) cannot fit on 80 GB H100
    sol_bf16 = solve_max_concurrency(m70, h100, PRECISIONS["bf16"], PRECISIONS["bf16"], seq_len=16384)
    assert sol_bf16.status == "OOM_WEIGHTS"
    assert sol_bf16.max_batch_per_replica == 0

    # FP8 realistic weights (~73.1 GB) + runtime + headroom exceeds 80 GB -> 0 concurrency
    sol_fp8 = solve_max_concurrency(m70, h100, PRECISIONS["fp8"], PRECISIONS["bf16"], seq_len=16384)
    assert sol_fp8.max_batch_per_replica == 0

    # MXFP4 (~40.6 GB realistic) fits on H100, yet serves only 2 concurrent 32k users at BF16 KV!
    sol_mx_32k = solve_max_concurrency(m70, h100, PRECISIONS["mxfp4"], PRECISIONS["bf16"], seq_len=32768, chunked_prefill_tokens=4096)
    assert 1 <= sol_mx_32k.max_batch_per_replica <= 4
    assert sol_mx_32k.status == "KV_STARVED"


def test_h100_vs_h200_vs_b200_monotonic_concurrency() -> None:
    m70 = MODELS["llama3_70b"]
    b_h100 = solve_max_concurrency(m70, ACCELERATORS["h100_sxm_80gb"], PRECISIONS["mxfp4"], PRECISIONS["bf16"], 16384).max_batch_per_replica
    b_h200 = solve_max_concurrency(m70, ACCELERATORS["h200_sxm_141gb"], PRECISIONS["mxfp4"], PRECISIONS["bf16"], 16384).max_batch_per_replica
    b_b200 = solve_max_concurrency(m70, ACCELERATORS["b200_192gb"], PRECISIONS["mxfp4"], PRECISIONS["bf16"], 16384).max_batch_per_replica
    assert b_h100 < b_h200 < b_b200


def test_aldermoor_tp4_beats_tp1_dramatically() -> None:
    topos = compare_node_topologies(
        MODELS["gpt_oss_120b"],
        ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"],
        PRECISIONS["bf16"],
        seq_len=32768,
        num_gpus=8,
        tp_candidates=(1, 2, 4, 8),
        use_model_override=True,
    )
    by_tp = {t.tp_degree: t for t in topos}
    # At TP=1 with 69.6 GB weights + runtime + headroom, single-GPU replica is severely starved or OOM
    # At TP=4 (2 replicas x 4 GPUs), total node concurrency explodes to > 300!
    assert by_tp[4].total_node_concurrency > 300
    assert by_tp[4].total_node_concurrency > 20 * max(1, by_tp[1].total_node_concurrency)


def test_saffron_gemma4_31b_adr0002_concurrency() -> None:
    sol_bf16 = solve_max_concurrency(
        MODELS["gemma4_31b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["fp8_raw"], PRECISIONS["bf16"],
        seq_len=44500, chunked_prefill_tokens=8192, include_unquantised_floor=False,
    )
    sol_fp8 = solve_max_concurrency(
        MODELS["gemma4_31b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["fp8_raw"], PRECISIONS["fp8_raw"],
        seq_len=44500, chunked_prefill_tokens=8192, include_unquantised_floor=False,
    )
    # Tighter than Ch 8's coarse 90% bound (15 / 31) because activations + runtime + headroom are explicit
    assert 12 <= sol_bf16.max_batch_per_replica <= 15
    assert 25 <= sol_fp8.max_batch_per_replica <= 31
    assert sol_fp8.max_batch_per_replica >= 2 * sol_bf16.max_batch_per_replica - 1


def test_nilgiri_unified_memory_reserves_block_oversized_models() -> None:
    # Gemma 4 31B at 32k on 24 GB M5 Pro fails unified memory + 12 GiB OS/app reserve
    bd_laptop = evaluate_memory_budget(
        MODELS["gemma4_31b"], ACCELERATORS["m5_pro_24gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=1, seq_len=32768,
    )
    assert not bd_laptop.fits
    assert "unified_memory_swap_or_wired_limit_exceeded" in bd_laptop.warnings

    # 8B model at 16k on 24 GB M5 Pro fits cleanly under the 12 GiB reserve
    bd_8b = evaluate_memory_budget(
        MODELS["llama3_8b"], ACCELERATORS["m5_pro_24gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=1, seq_len=16384,
        allocator_headroom_frac=0.03,
    )
    assert bd_8b.fits

    # Qwen3.5-397B (~211 GB MXFP4) cannot fit on Nilgiri's 128 GB desk-side box
    bd_qwen = evaluate_memory_budget(
        MODELS["qwen3_5_397b_a17b"], ACCELERATORS["deskside_128gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=1, seq_len=32768,
    )
    assert not bd_qwen.fits
    assert "weights_alone_exceed_physical_hbm" in bd_qwen.warnings


def test_solve_max_context_consistent_with_evaluate() -> None:
    lmax = solve_max_context(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=4, chunked_prefill_tokens=4096,
    )
    assert lmax > 0
    assert evaluate_memory_budget(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=4, seq_len=lmax, chunked_prefill_tokens=4096,
    ).fits
    assert not evaluate_memory_budget(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=4, seq_len=lmax + 1, chunked_prefill_tokens=4096,
    ).fits


def test_prefill_cliff_shows_chunked_survives_longer_than_unchunked() -> None:
    rows = simulate_prefill_cliff(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"],
        prompt_lengths=(4096, 32768, 65536),
        chunk_size=4096,
    )
    by_len = {r["prompt_tokens"]: r for r in rows}
    # At 65,536 tokens, flash_chunked fits while all_logits and naive explode past 80 GB
    assert by_len[65536]["flash_chunked_fits"] is True
    assert by_len[65536]["flash_unchunked_all_logits_fits"] is False
    assert by_len[65536]["naive_unchunked_fits"] is False


def test_runtime_overhead_nccl_and_cuda_graph_flags() -> None:
    h100 = ACCELERATORS["h100_sxm_80gb"]
    rt_tp1_cg = compute_runtime_overhead(h100, tp_degree=1, cuda_graph_capture=True, cuda_graph_max_batch=64)
    rt_tp1_eager = compute_runtime_overhead(h100, tp_degree=1, cuda_graph_capture=False)
    rt_tp4_cg = compute_runtime_overhead(h100, tp_degree=4, cuda_graph_capture=True, cuda_graph_max_batch=64)

    assert rt_tp1_cg.nccl_collective_bytes == 0
    assert rt_tp4_cg.nccl_collective_bytes == h100.nccl_buffer_per_gpu_bytes
    assert rt_tp1_eager.cuda_graph_pool_bytes == 0
    assert rt_tp1_cg.per_gpu_bytes > rt_tp1_eager.per_gpu_bytes


def test_gpu_memory_utilization_ceiling_enforced() -> None:
    # With gpu_memory_utilization=0.90 on H100 (72 GB cap), batch_size=6 (~77.05 GB engine demand,
    # ~78.65 GB with 2% allocator reserve) fits under 80 GB physical HBM but fails the 72 GB cap.
    bd_no_cap = evaluate_memory_budget(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=6, seq_len=16384,
        chunked_prefill_tokens=4096, allocator_headroom_frac=0.02, gpu_memory_utilization=None,
    )
    bd_cap = evaluate_memory_budget(
        MODELS["llama3_70b"], ACCELERATORS["h100_sxm_80gb"],
        PRECISIONS["mxfp4"], PRECISIONS["bf16"], batch_size=6, seq_len=16384,
        chunked_prefill_tokens=4096, allocator_headroom_frac=0.02, gpu_memory_utilization=0.90,
    )
    assert bd_no_cap.fits is True
    assert bd_cap.fits is False


def test_input_validation_raises_value_error() -> None:
    with pytest.raises(ValueError):
        gb_to_bytes(-1.0)
    with pytest.raises(ValueError):
        PrecisionSpec("bad", payload_bits=0)
    with pytest.raises(ValueError):
        LayerGroupSpec("unknown", layers=1)
    with pytest.raises(ValueError):
        compute_kv_memory(MODELS["llama3_8b"], PRECISIONS["bf16"], batch_size=-1, seq_len=100)
    with pytest.raises(ValueError):
        compute_kv_memory(MODELS["llama3_8b"], PRECISIONS["bf16"], batch_size=1, seq_len=100, prefix_shared_tokens=200)
    with pytest.raises(ValueError):
        evaluate_memory_budget(
            MODELS["llama3_8b"], ACCELERATORS["h100_sxm_80gb"],
            PRECISIONS["bf16"], PRECISIONS["bf16"], 1, 1024, allocator_headroom_frac=0.6,
        )


def test_lab_runner_cli_produces_valid_summary_json() -> None:
    code_root = Path(__file__).resolve().parents[1]
    lab_script = code_root / "labs" / "ch22" / "run_ch22.py"
    summary_path = code_root / "runs" / "ch22" / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(code_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 22
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert len(data["does_it_fit_matrix"]) == 27  # 3 models x 3 GPUs x 3 precisions
    assert "llama3_70b" in data["kv_worked_examples"]
    assert "deepseek_v3" in data["kv_worked_examples"]
    assert "saffron_ledger" in data["running_cases"]
    assert "aldermoor" in data["running_cases"]
    assert "nilgiri_labs" in data["running_cases"]
