"""Rigorous pytest suite for Unit 37 (shlh.kvcache & Lab 37.1).

Covers:
  - Block-chained prefix hashing determinism, cryptographic vs non-cryptographic width,
    adapter_id & namespace isolation, and invalid-input guards.
  - Prefix-mutation cascade exact invariants (block 0 invalidates 100%, boundary edges).
  - Block-size trade-off math (metadata bytes, fragmentation, partial-block tail waste).
  - PagedPrefixCache reference counting (active pinned blocks never evicted; preemption
    signalled when pool full of pinned blocks), LRU ordering, and HBM -> DRAM -> NVMe
    tier demotion & promotion.
  - RadixPrefixTree edge splitting, 0-token boundary rounding vs APC, and leaf-first LRU.
  - Timing side-channel oracle math (SNR, detection probability, probes for 99% confidence,
    and zero-leakage invariant under namespace isolation).
  - Multi-tier offload-vs-recompute physics (exact FLOPs, hybrid sliding-window fixed KV,
    FP8 KV halving B_crit, B200 compute scaling raising B_crit, break-even solver).
  - Running cases: Saffron Ledger knowledge_assistant, Saffron coding_assistant (45
    engineers HBM thrashing vs DRAM recovery), multi-replica routing (Round-Robin vs
    Session-Affinity vs RDMA pool), and Aldermoor tenant-isolation audit.
  - End-to-end Lab 37.1 runner schema and deterministic JSON output verification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch37.run_ch37 import run_lab
from shlh.kvcache import (
    GENESIS_HASH,
    OFFLOAD_TIERS,
    PagedPrefixCache,
    RadixPrefixTree,
    analyse_mutation_cascade,
    analyse_timing_side_channel,
    compare_offload_vs_recompute,
    compute_block_chain,
    evaluate_aldermoor_isolation,
    evaluate_block_size_tradeoff,
    find_breakeven_prefix_length,
    hash_prefix_block,
    kv_bytes_for_prefix,
    prefill_flops_for_prefix,
    prefill_recompute_time_ms,
    simulate_replica_routing,
    simulate_saffron_coding_assistant,
    simulate_saffron_knowledge_assistant,
)
from shlh.roofline.model import BINARY_GIB, HARDWARE, MODELS


# ---- 1. Prefix-chain hashing & mutation cascade ------------------------------

def test_block_chain_determinism_and_salt_isolation() -> None:
    tokens = list(range(100, 148))  # 48 tokens = 3 full blocks of 16
    h1, tail1 = compute_block_chain(tokens, block_size=16, adapter_id="lora_a", namespace="tenant_1")
    h2, tail2 = compute_block_chain(tokens, block_size=16, adapter_id="lora_a", namespace="tenant_1")
    h_diff_ns, _ = compute_block_chain(tokens, block_size=16, adapter_id="lora_a", namespace="tenant_2")
    h_diff_adp, _ = compute_block_chain(tokens, block_size=16, adapter_id="lora_b", namespace="tenant_1")

    assert tail1 == 0 and tail2 == 0
    assert h1 == h2 and len(h1) == 3
    assert all(len(x) == 32 for x in h1)  # 128-bit BLAKE2b hex
    # Different namespace or adapter must produce completely disjoint chains from block 0
    assert all(a != b for a, b in zip(h1, h_diff_ns))
    assert all(a != b for a, b in zip(h1, h_diff_adp))


def test_non_cryptographic_hash_width_and_input_validation() -> None:
    h_fast = hash_prefix_block(GENESIS_HASH, [1, 2, 3, 4], use_cryptographic=False)
    assert len(h_fast) == 16  # 64-bit hex
    with pytest.raises(ValueError):
        hash_prefix_block("", [1, 2])
    with pytest.raises(ValueError):
        hash_prefix_block(GENESIS_HASH, [])
    with pytest.raises(ValueError):
        hash_prefix_block(GENESIS_HASH, [-1, 2])
    with pytest.raises(ValueError):
        compute_block_chain([1, 2, 3], block_size=0)


def test_mutation_cascade_block0_invalidates_everything() -> None:
    impact_0 = analyse_mutation_cascade(seq_len=6_000, mutation_pos=0, block_size=16)
    impact_15 = analyse_mutation_cascade(seq_len=6_000, mutation_pos=15, block_size=16)
    impact_16 = analyse_mutation_cascade(seq_len=6_000, mutation_pos=16, block_size=16)

    assert impact_0.preserved_blocks == 0
    assert impact_0.invalidated_blocks == 375
    assert impact_0.invalidated_fraction == pytest.approx(1.0)
    # Token 15 is still inside block 0 -> also invalidates 100% of blocks
    assert impact_15.preserved_blocks == 0
    # Token 16 is in block 1 -> block 0 (16 tokens) is preserved, blocks 1..374 invalidated
    assert impact_16.preserved_blocks == 1
    assert impact_16.preserved_tokens == 16
    assert impact_16.invalidated_blocks == 374


def test_mutation_cascade_invalid_bounds_raise() -> None:
    with pytest.raises(ValueError):
        analyse_mutation_cascade(seq_len=0, mutation_pos=0)
    with pytest.raises(ValueError):
        analyse_mutation_cascade(seq_len=64, mutation_pos=64)
    with pytest.raises(ValueError):
        analyse_mutation_cascade(seq_len=64, mutation_pos=-1)


def test_block_size_tradeoff_math() -> None:
    b16 = evaluate_block_size_tradeoff(
        block_size=16,
        kv_bytes_per_token=MODELS["llama3_70b"].kv_bytes_per_token_bf16,
        hbm_pool_bytes=int(40 * BINARY_GIB),
        prefix_tokens=6_011,
    )
    b32 = evaluate_block_size_tradeoff(
        block_size=32,
        kv_bytes_per_token=MODELS["llama3_70b"].kv_bytes_per_token_bf16,
        hbm_pool_bytes=int(40 * BINARY_GIB),
        prefix_tokens=6_011,
    )
    # Doubling block size halves total blocks & metadata, but more than doubles expected tail waste
    assert b16.total_blocks_in_pool == 2 * b32.total_blocks_in_pool
    assert b16.total_metadata_bytes == 2 * b32.total_metadata_bytes
    assert b16.mean_tail_waste_tokens == pytest.approx(7.5)
    assert b32.mean_tail_waste_tokens == pytest.approx(15.5)
    # For 6,011 tokens: 6011 % 16 = 11 wasted vs 6011 % 32 = 27 wasted
    assert b16.effective_hit_rate_on_prefix == pytest.approx(6_000 / 6_011)
    assert b32.effective_hit_rate_on_prefix == pytest.approx(5_984 / 6_011)
    assert b16.effective_hit_rate_on_prefix > b32.effective_hit_rate_on_prefix


# ---- 2. Reference-counted PagedPrefixCache & RadixPrefixTree -----------------

def test_paged_cache_refcount_protects_pinned_blocks_and_signals_preemption() -> None:
    cache = PagedPrefixCache(block_size=16, hbm_capacity_blocks=4, namespace_isolation=True)
    # Request 1 pins all 4 blocks (64 tokens)
    r1 = cache.admit_request("req-1", list(range(64)), tenant_id="t1", pin_active=True)
    assert r1.miss_blocks == 4 and not r1.preemption_required
    assert cache.stats()["hbm_blocks_pinned"] == 4

    # Request 2 needs 2 brand-new blocks while req-1 is still active -> must NOT evict pinned blocks
    r2 = cache.admit_request("req-2", list(range(1000, 1032)), tenant_id="t2", pin_active=True)
    assert r2.preemption_required is True
    assert cache.stats()["preemptions"] == 1

    # Once req-1 releases, blocks become unpinned and evictable
    cache.release_request("req-1")
    cache.release_request("req-2")
    r3 = cache.admit_request("req-3", list(range(2000, 2032)), tenant_id="t3", pin_active=True)
    assert r3.preemption_required is False
    assert r3.evictions_hbm_dropped == 2


def test_paged_cache_multi_tier_demotion_and_promotion() -> None:
    cache = PagedPrefixCache(
        block_size=16,
        hbm_capacity_blocks=4,
        dram_capacity_blocks=4,
        nvme_capacity_blocks=4,
        namespace_isolation=False,
    )
    seq_a = list(range(0, 64))      # 4 blocks
    seq_b = list(range(100, 164))   # 4 blocks
    seq_c = list(range(200, 264))   # 4 blocks

    # Admit A -> HBM holds A
    cache.admit_request("a1", seq_a)
    cache.release_request("a1")
    # Admit B -> A evicted HBM -> DRAM; HBM holds B
    rb = cache.admit_request("b1", seq_b)
    cache.release_request("b1")
    assert rb.evictions_hbm_to_dram == 4
    # Admit C -> B evicted HBM -> DRAM, A evicted DRAM -> NVMe; HBM holds C
    rc = cache.admit_request("c1", seq_c)
    cache.release_request("c1")
    assert rc.evictions_hbm_to_dram == 4
    assert rc.evictions_dram_to_nvme == 4

    # Re-admit B -> hits DRAM (4 blocks promoted back to HBM)
    rb2 = cache.admit_request("b2", seq_b)
    cache.release_request("b2")
    assert rb2.dram_hit_blocks == 4 and rb2.hbm_hit_blocks == 0

    # Re-admit A -> hits NVMe (4 blocks promoted back to HBM)
    ra2 = cache.admit_request("a2", seq_a)
    cache.release_request("a2")
    assert ra2.nvme_hit_blocks == 4 and ra2.miss_blocks == 0


def test_paged_cache_namespace_isolation_blocks_cross_tenant_hit() -> None:
    shared = PagedPrefixCache(block_size=16, hbm_capacity_blocks=16, namespace_isolation=False)
    isolated = PagedPrefixCache(block_size=16, hbm_capacity_blocks=16, namespace_isolation=True)
    prompt = list(range(128))

    shared.admit_request("s1", prompt, tenant_id="clinic_a")
    shared.release_request("s1")
    res_shared = shared.admit_request("s2", prompt, tenant_id="clinic_b")

    isolated.admit_request("i1", prompt, tenant_id="clinic_a")
    isolated.release_request("i1")
    res_isolated = isolated.admit_request("i2", prompt, tenant_id="clinic_b")

    assert res_shared.hbm_hit_blocks == 8
    assert res_isolated.hbm_hit_blocks == 0
    assert res_isolated.miss_blocks == 8


def test_radix_tree_splits_edges_with_zero_boundary_loss() -> None:
    tree = RadixPrefixTree(capacity_tokens=500, namespace_isolation=True)
    p1 = list(range(100)) + [901, 902, 903, 904, 905]
    p2 = list(range(100)) + [801, 802, 803]
    p3 = list(range(53)) + [701, 702]  # non-multiple of 16 split point at 53

    h1, m1 = tree.insert_and_match(p1, tenant_id="t1")
    h2, m2 = tree.insert_and_match(p2, tenant_id="t1")
    h3, m3 = tree.insert_and_match(p3, tenant_id="t1")
    h_cross, m_cross = tree.insert_and_match(p1, tenant_id="t2")

    assert (h1, m1) == (0, 105)
    assert (h2, m2) == (100, 3)   # exact 100-token hit (no mod-16 rounding!)
    assert (h3, m3) == (53, 2)    # splits edge cleanly at token 53
    assert (h_cross, m_cross) == (0, 105)  # tenant isolation preserved


def test_radix_tree_lru_eviction_respects_capacity() -> None:
    tree = RadixPrefixTree(capacity_tokens=100, namespace_isolation=False)
    tree.insert_and_match(list(range(0, 60)))
    tree.insert_and_match(list(range(1000, 1060)))  # must evict first 60-token leaf
    assert tree.used_tokens <= 100
    h, m = tree.insert_and_match(list(range(0, 60)))
    assert h == 0 and m == 60


# ---- 3. Timing side-channel oracle math --------------------------------------

def test_timing_side_channel_shared_vs_isolated() -> None:
    sc_shared = analyse_timing_side_channel(
        probe_prefix_tokens=256,
        ms_per_prefill_token=0.065,
        jitter_std_ms=1.2,
        namespace_isolated=False,
    )
    sc_iso = analyse_timing_side_channel(
        probe_prefix_tokens=256,
        ms_per_prefill_token=0.065,
        jitter_std_ms=1.2,
        namespace_isolated=True,
    )
    assert sc_shared.observable_delta_ms == pytest.approx(256 * 0.065, rel=1e-3)
    assert sc_shared.single_probe_detection_prob > 0.99
    assert sc_shared.probes_for_99pct_confidence == 1
    assert sc_iso.observable_delta_ms == 0.0
    assert sc_iso.single_probe_detection_prob == 0.5
    assert sc_iso.probes_for_99pct_confidence == 0


# ---- 4. Multi-tier KV offload-vs-recompute physics ---------------------------

def test_kv_bytes_for_prefix_dense_and_hybrid_and_fp8() -> None:
    b_bf16, m_bf16 = kv_bytes_for_prefix(MODELS["llama3_70b"], 8_192, kv_precision="bf16")
    b_fp8, m_fp8 = kv_bytes_for_prefix(MODELS["llama3_70b"], 8_192, kv_precision="fp8")
    assert b_bf16 == 8_192 * 327_680  # exact 2.5 GiB
    assert b_fp8 == b_bf16 // 2
    assert m_fp8 == m_bf16 / 2.0

    # Gemma 4 31B hybrid: 800 MiB fixed sliding window + 40 KiB/tok global
    g_6k, _ = kv_bytes_for_prefix(MODELS["gemma4_31b"], 6_000, kv_precision="bf16")
    assert g_6k == 6_000 * 40_960 + 838_860_800
    # Below sliding window (512 < 1024), sliding portion scales linearly by 512/1024 = 0.5
    g_512, _ = kv_bytes_for_prefix(MODELS["gemma4_31b"], 512, kv_precision="bf16")
    assert g_512 == 512 * 40_960 + 838_860_800 // 2


def test_prefill_flops_exact_linear_and_quadratic_attention() -> None:
    model = MODELS["llama3_8b"]
    total, linear, attn = prefill_flops_for_prefix(model, prefix_tokens=1_000, prior_tokens=0)
    expected_linear = 2.0 * model.active_params * 1_000
    expected_pairs = (1_000 * 1_001) // 2
    expected_attn = 4.0 * 32 * 32 * 128 * expected_pairs
    assert linear == pytest.approx(expected_linear)
    assert attn == pytest.approx(expected_attn)
    assert total == pytest.approx(expected_linear + expected_attn)

    # With prior_tokens=4000, attention pairs increase by 1000 * 4000
    _, _, attn_prior = prefill_flops_for_prefix(model, prefix_tokens=1_000, prior_tokens=4_000)
    assert attn_prior > attn


def test_offload_vs_recompute_pcie5_wins_and_10gbe_loses_on_70b() -> None:
    pcie5 = compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", "tier2_pcie5_dram", 8_192, tp=2)
    eth10 = compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", "tier4_eth_10g_tcp", 8_192, tp=2)
    assert pcie5.offload_wins is True
    assert pcie5.speedup_vs_recompute > 15.0
    assert eth10.offload_wins is False
    assert eth10.speedup_vs_recompute < 0.6


def test_fp8_kv_halves_critical_bandwidth() -> None:
    bf16 = compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", "tier2_pcie5_dram", 8_192, tp=2, kv_precision="bf16")
    fp8 = compare_offload_vs_recompute("llama3_70b", "h100_sxm_80gb", "tier2_pcie5_dram", 8_192, tp=2, kv_precision="fp8")
    assert fp8.critical_bandwidth_gbs == pytest.approx(bf16.critical_bandwidth_gbs / 2.0, rel=0.01)
    assert fp8.transfer_ms < bf16.transfer_ms


def test_faster_gpu_raises_critical_bandwidth_shrinking_offload_tiers() -> None:
    h100_pcie4 = compare_offload_vs_recompute(
        "llama3_8b", "h100_sxm_80gb", "tier2_pcie4_dram", 8_192, tp=1, compute_precision="FP8"
    )
    b200_pcie4 = compare_offload_vs_recompute(
        "llama3_8b", "b200_sxm_192gb", "tier2_pcie4_dram", 8_192, tp=1, compute_precision="FP4"
    )
    # On H100 FP8, PCIe Gen4 DRAM wins; on B200 FP4, compute is so fast PCIe Gen4 DRAM loses!
    assert h100_pcie4.offload_wins is True
    assert b200_pcie4.offload_wins is False
    assert b200_pcie4.critical_bandwidth_gbs > 4.0 * h100_pcie4.critical_bandwidth_gbs


def test_shared_vs_dedicated_link_tp_scaling() -> None:
    ded = compare_offload_vs_recompute(
        "llama3_70b", "h100_sxm_80gb", "tier2_pcie5_dram", 8_192, tp=4, dedicated_link_per_gpu=True
    )
    shared = compare_offload_vs_recompute(
        "llama3_70b", "h100_sxm_80gb", "tier2_pcie5_dram", 8_192, tp=4, dedicated_link_per_gpu=False
    )
    assert ded.tier_effective_bandwidth_gbs == pytest.approx(4.0 * shared.tier_effective_bandwidth_gbs)
    assert shared.transfer_ms > 3.5 * ded.transfer_ms


def test_breakeven_prefix_length_solver_identifies_crossings() -> None:
    n_8b_nvme = find_breakeven_prefix_length("llama3_8b", "h100_sxm_80gb", "tier3_nvme_gen4", tp=1, kv_precision="bf16")
    n_gemma_nvme = find_breakeven_prefix_length("gemma4_31b", "h100_sxm_80gb", "tier3_nvme_gen4", tp=1, kv_precision="bf16")
    n_70b_10g = find_breakeven_prefix_length("llama3_70b", "h100_sxm_80gb", "tier4_eth_10g_tcp", tp=2, kv_precision="bf16")

    assert n_8b_nvme is not None and 30_000 < n_8b_nvme < 45_000
    assert n_gemma_nvme is not None and 2_000 < n_gemma_nvme < 4_000
    assert n_70b_10g is None

    # Verify exact crossover property for Gemma 4 31B NVMe
    below = compare_offload_vs_recompute("gemma4_31b", "h100_sxm_80gb", "tier3_nvme_gen4", n_gemma_nvme - 1)
    at = compare_offload_vs_recompute("gemma4_31b", "h100_sxm_80gb", "tier3_nvme_gen4", n_gemma_nvme)
    assert not below.offload_wins
    assert at.offload_wins


def test_tier_catalogue_bits_vs_bytes_consistency() -> None:
    assert OFFLOAD_TIERS["tier4_rdma_400g_ib"].raw_bandwidth_gbs == pytest.approx(50.0)
    assert OFFLOAD_TIERS["tier4_rdma_400g_ib"].raw_bandwidth_gbps == pytest.approx(400.0)
    assert OFFLOAD_TIERS["tier4_rdma_100g_roce"].raw_bandwidth_gbs == pytest.approx(12.5)
    assert OFFLOAD_TIERS["tier4_eth_10g_tcp"].raw_bandwidth_gbs == pytest.approx(1.25)


# ---- 5. Running-case simulators ----------------------------------------------

def test_saffron_knowledge_assistant_broken_timestamp_matches_no_cache() -> None:
    ka = simulate_saffron_knowledge_assistant(num_eval_calls=60)
    assert ka["broken_timestamp_prefix"].cache_hit_rate == 0.0
    assert ka["broken_timestamp_prefix"].mean_ttft_ms == pytest.approx(ka["no_cache"].mean_ttft_ms)
    assert ka["hbm_apc_clean"].cache_hit_rate > 0.65
    assert ka["hbm_plus_dram_offload"].cache_hit_rate > ka["hbm_apc_clean"].cache_hit_rate
    assert ka["hbm_plus_dram_offload"].mean_ttft_ms < ka["hbm_apc_clean"].mean_ttft_ms


def test_saffron_coding_assistant_dram_recovers_hbm_thrashing() -> None:
    coding = simulate_saffron_coding_assistant()
    # 45 engineers x 18 steps = 369,000 prompt tokens per session
    assert coding["no_cache"].total_prompt_tokens_per_session == 369_000
    # 64 GiB HBM-only thrashes (<10% hit rate), while +384 GiB DRAM recovers >85% hit rate
    assert coding["hbm_only_64gib"].overall_hit_rate < 0.10
    assert coding["hbm_64gib_plus_dram_384gib"].overall_hit_rate > 0.85
    assert coding["hbm_64gib_plus_dram_384gib"].dram_hit_rate > 0.80
    assert coding["hbm_64gib_plus_dram_384gib"].mean_ttft_ms < 0.25 * coding["no_cache"].mean_ttft_ms


def test_replica_routing_affinity_and_rdma_beat_round_robin() -> None:
    rows = simulate_replica_routing(replica_counts=(4,), num_sessions=24, turns_per_session=6)
    by_policy = {r.policy: r for r in rows}
    assert by_policy["session_affinity"].overall_hit_rate > by_policy["round_robin"].overall_hit_rate + 0.40
    assert by_policy["round_robin_rdma_pool"].overall_hit_rate == pytest.approx(
        by_policy["session_affinity"].overall_hit_rate, abs=0.01
    )
    assert by_policy["round_robin_rdma_pool"].max_replica_load_ratio == pytest.approx(1.0)
    assert by_policy["session_affinity"].max_replica_load_ratio >= 1.0


def test_aldermoor_isolation_audit_zero_leak_and_tiny_memory_cost() -> None:
    aud = evaluate_aldermoor_isolation()
    assert aud.cross_tenant_hit_blocks_unsalted > 0
    assert aud.cross_tenant_hit_blocks_salted == 0
    assert aud.unsalted_probe_delta_ms > 10.0
    assert aud.unsalted_single_probe_accuracy > 0.99
    assert aud.salted_probe_delta_ms == 0.0
    assert aud.salted_single_probe_accuracy == 0.5
    assert aud.isolation_hbm_overhead_pct < 1.0


# ---- 6. End-to-end Lab 37.1 runner verification ------------------------------

def test_lab_runner_produces_valid_deterministic_summary(tmp_path: Path) -> None:
    out_file = tmp_path / "summary.json"
    res = run_lab(output_path=out_file)
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["unit"] == 37
    assert loaded["consolidated_section"] == "13.4"
    assert "EXECUTED" in loaded["status"]
    for key in (
        "tier_catalogue",
        "section_a_prefix_hashing",
        "section_b_offload_physics",
        "section_c_saffron_knowledge_assistant",
        "section_d_saffron_coding_assistant",
        "section_e_replica_routing",
        "section_f_aldermoor_isolation",
    ):
        assert key in loaded
    assert res["section_a_prefix_hashing"]["apc_vs_radix_unaligned_6011tok"]["radix_wasted_boundary_tokens"] == 0
