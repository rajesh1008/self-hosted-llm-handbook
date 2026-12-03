"""Comprehensive pytest suite for Unit 48 (shlh.parallelism and Lab I)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.parallelism import (
    FABRIC_PRESETS,
    GPU_PRESETS,
    MODEL_PRESETS,
    LinkSpec,
    ParallelLayout,
    aldermoor_node_comparison,
    all_gather_cost,
    all_reduce_cost,
    all_to_all_cost,
    cp_ring_vs_ulysses_comparison,
    cross_node_tp_latency_sweep,
    ep_all_to_all_volume_bytes,
    evaluate_layout,
    overlap_step_time_us,
    p2p_cost,
    pp_bubble_fraction,
    reduce_scatter_cost,
    ring_vs_tree_crossover_bytes,
    saffron_70b_layout_comparison,
    solve_tp_breakeven_alpha_us,
    tp_comm_volume_bytes,
)
from shlh.parallelism.collectives import BYTES_PER_GB, BYTES_PER_GIB

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch48" / "run_ch48.py"
SUMMARY_JSON = CODE_ROOT / "runs" / "ch48" / "summary.json"


# --- 1. Collective communication alpha-beta correctness ---


def test_ring_all_reduce_equals_reduce_scatter_plus_all_gather() -> None:
    """Exact algebraic identity: Ring AR == Ring RS + Ring AG across ranks and sizes."""
    link = FABRIC_PRESETS["nvlink4_sxm"]
    for ranks in [2, 4, 8, 16]:
        for msg_bytes in [4096, 65536, 16 * 1024 * 1024]:
            ar = all_reduce_cost(ranks, msg_bytes, link, algorithm="ring")
            rs = reduce_scatter_cost(ranks, msg_bytes, link, algorithm="ring")
            ag = all_gather_cost(ranks, msg_bytes, link, algorithm="ring")
            assert ar.total_us == pytest.approx(rs.total_us + ag.total_us, rel=1e-12)
            assert ar.per_rank_bytes_sent == pytest.approx(
                rs.per_rank_bytes_sent + ag.per_rank_bytes_sent, rel=1e-12
            )
            assert ar.steps == rs.steps + ag.steps


def test_all_reduce_exact_closed_form_values() -> None:
    """Verify ring, binomial tree and Rabenseifner formulas against manual arithmetic."""
    link = LinkSpec("test", "Test", alpha_us=10.0, raw_unidir_gbps=100.0, eff_unidir_gbps=100.0, is_intra_node=False, wire_rate_gbit_s=800.0)
    # P=8, M=1,000,000 bytes (1 MB): beta = 1e6 / 1e11 = 1e-5 us/byte => M*beta = 10.0 us
    ar_ring = all_reduce_cost(8, 1_000_000, link, algorithm="ring")
    assert ar_ring.steps == 14
    assert ar_ring.latency_term_us == pytest.approx(140.0)
    assert ar_ring.bandwidth_term_us == pytest.approx(2 * (7 / 8) * 10.0)
    assert ar_ring.total_us == pytest.approx(157.5)

    ar_tree = all_reduce_cost(8, 1_000_000, link, algorithm="tree_binomial")
    assert ar_tree.steps == 6
    assert ar_tree.latency_term_us == pytest.approx(60.0)
    assert ar_tree.bandwidth_term_us == pytest.approx(60.0)
    assert ar_tree.total_us == pytest.approx(120.0)

    ar_rab = all_reduce_cost(8, 1_000_000, link, algorithm="rabenseifner")
    assert ar_rab.steps == 6
    assert ar_rab.latency_term_us == pytest.approx(60.0)
    assert ar_rab.bandwidth_term_us == pytest.approx(17.5)
    assert ar_rab.total_us == pytest.approx(77.5)


def test_ring_vs_tree_crossover_exact() -> None:
    """At M*, Ring AR equals Binomial Tree AR; tree wins below M*, ring wins above M*."""
    for fname in ["nvlink4_sxm", "ib_ndr_400", "eth_100g_tcp"]:
        link = FABRIC_PRESETS[fname]
        m_star = ring_vs_tree_crossover_bytes(8, link)
        assert m_star > 0.0
        c_ring = all_reduce_cost(8, m_star, link, algorithm="ring")
        c_tree = all_reduce_cost(8, m_star, link, algorithm="tree_binomial")
        assert c_ring.total_us == pytest.approx(c_tree.total_us, rel=1e-9)

        # Below M*: tree strictly faster
        assert all_reduce_cost(8, m_star * 0.5, link, algorithm="tree_binomial").total_us < all_reduce_cost(8, m_star * 0.5, link, algorithm="ring").total_us
        # Above M*: ring strictly faster
        assert all_reduce_cost(8, m_star * 2.0, link, algorithm="ring").total_us < all_reduce_cost(8, m_star * 2.0, link, algorithm="tree_binomial").total_us
        # auto selector picks the minimum
        auto_small = all_reduce_cost(8, m_star * 0.5, link, algorithm="auto")
        assert auto_small.algorithm == "tree_binomial"
        auto_large = all_reduce_cost(8, m_star * 2.0, link, algorithm="auto")
        assert auto_large.algorithm == "ring"


def test_single_rank_and_zero_byte_collectives_are_zero() -> None:
    link = FABRIC_PRESETS["nvlink4_sxm"]
    for fn in (all_reduce_cost, reduce_scatter_cost, all_gather_cost, all_to_all_cost):
        assert fn(1, 1024 * 1024, link).total_us == 0.0
        assert fn(8, 0.0, link).total_us == 0.0
    assert p2p_cost(1024, link, hops=0).total_us == 0.0
    assert p2p_cost(0.0, link, hops=4).total_us == 0.0
    assert ring_vs_tree_crossover_bytes(2, link) == 0.0


def test_all_to_all_hot_expert_imbalance_scaling() -> None:
    link = FABRIC_PRESETS["ib_ndr_400"]
    c1 = all_to_all_cost(8, 8_000_000, link, imbalance_factor=1.0)
    c2 = all_to_all_cost(8, 8_000_000, link, imbalance_factor=2.5)
    assert c2.latency_term_us == pytest.approx(c1.latency_term_us)
    assert c2.bandwidth_term_us == pytest.approx(2.5 * c1.bandwidth_term_us)
    assert c2.per_rank_bytes_sent == pytest.approx(2.5 * c1.per_rank_bytes_sent)


def test_overlap_step_time_bounds_and_monotonicity() -> None:
    # Serial (eta=0)
    s0 = overlap_step_time_us(1000.0, 400.0, overlap_efficiency=0.0)
    assert s0["step_us"] == pytest.approx(1400.0)
    assert s0["exposed_comm_us"] == pytest.approx(400.0)
    # Ideal (eta=1) when comm < comp -> fully hidden
    s1 = overlap_step_time_us(1000.0, 400.0, overlap_efficiency=1.0)
    assert s1["step_us"] == pytest.approx(1000.0)
    assert s1["exposed_comm_us"] == pytest.approx(0.0)
    assert s1["fully_hidden"] == 1.0
    # Ideal (eta=1) when comm > comp -> max(comp, comm)
    s2 = overlap_step_time_us(400.0, 1000.0, overlap_efficiency=1.0)
    assert s2["step_us"] == pytest.approx(1000.0)
    # Partial overlap (eta=0.3) hides 300 us out of 400 us
    sp = overlap_step_time_us(1000.0, 400.0, overlap_efficiency=0.3)
    assert sp["step_us"] == pytest.approx(1100.0)


def test_link_spec_decimal_vs_binary_bandwidth() -> None:
    nv = FABRIC_PRESETS["nvlink4_sxm"]
    assert nv.eff_unidir_gbps / nv.eff_unidir_gibps == pytest.approx(BYTES_PER_GIB / BYTES_PER_GB, rel=1e-9)
    assert nv.raw_unidir_gbps == pytest.approx(nv.wire_rate_gbit_s / 8.0)


# --- 2. Five-dimension parallelism formulas ---


def test_tp_comm_volume_exact_formula() -> None:
    """Verify V_TP = 2 * 2 * L * ((P_TP - 1)/P_TP) * B * S * d_model * b_elem."""
    # 80 layers, TP=4, B=1, S=1, d_model=8192, BF16 (2 bytes)
    v = tp_comm_volume_bytes(80, 4, 1, 1, 8192, 2.0)
    expected = 2 * 2 * 80 * (3 / 4) * 1 * 1 * 8192 * 2.0
    assert v == pytest.approx(expected, rel=1e-12)
    assert v == pytest.approx(3_932_160.0)
    assert tp_comm_volume_bytes(80, 1, 32, 1024, 8192, 2.0) == 0.0


def test_pp_bubble_fraction_gpipe_1f1b_and_interleaved() -> None:
    assert pp_bubble_fraction(1, 8) == 0.0
    assert pp_bubble_fraction(4, 1) == pytest.approx(3 / 4)
    assert pp_bubble_fraction(4, 12) == pytest.approx(3 / 15)
    assert pp_bubble_fraction(8, 32) == pytest.approx(7 / 39)
    # Interleaved v=2 cuts bubble denominator cleanly
    assert pp_bubble_fraction(4, 12, virtual_stages=2) == pytest.approx(3 / 27)
    assert pp_bubble_fraction(4, 12, virtual_stages=2) < pp_bubble_fraction(4, 12, virtual_stages=1)


def test_gpipe_vs_1f1b_activation_memory_bound() -> None:
    m = MODEL_PRESETS["dense_70b_bf16"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    ev_gpipe = evaluate_layout(m, g, ParallelLayout(pp=4, microbatches=16, pp_schedule="gpipe"))
    ev_1f1b = evaluate_layout(m, g, ParallelLayout(pp=4, microbatches=16, pp_schedule="1f1b"))
    assert ev_gpipe.pp_bubble_fraction == pytest.approx(ev_1f1b.pp_bubble_fraction)
    assert ev_gpipe.pp_peak_activation_microbatches == 16
    assert ev_1f1b.pp_peak_activation_microbatches == 4


def test_cp_ring_attention_vs_ulysses_invariants() -> None:
    m = MODEL_PRESETS["dense_70b_bf16"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    nv = FABRIC_PRESETS["nvlink4_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]

    # At 128k context, CP=8 over NVLink: Ring hides comm completely, Ulysses exposes All-to-All
    c8 = cp_ring_vs_ulysses_comparison(m, 8, 1, 131072, nv, g)
    assert c8["ring_attention"]["comm_fully_hidden"] is True
    assert c8["ring_attention"]["exposed_comm_per_layer_us"] == 0.0
    assert c8["ulysses"]["exposed_comm_per_layer_us"] > 0.0
    assert c8["ulysses"]["kv_head_replicated"] is False

    # At CP=16 (> num_kv_heads=8): Ulysses triggers KV-head replication
    c16 = cp_ring_vs_ulysses_comparison(m, 16, 1, 131072, ib, g)
    assert c16["ulysses"]["kv_head_replicated"] is True
    # Critical chunk tokens rises sharply on slower IB link
    assert c16["ring_attention"]["critical_chunk_tokens"] > c8["ring_attention"]["critical_chunk_tokens"] * 5.0


def test_ep_all_to_all_volume_exact() -> None:
    v = ep_all_to_all_volume_bytes(58, 16, 32, 1, 8, 7168, 2.0, imbalance_factor=1.5)
    expected = 2 * 58 * 1.5 * (15 / 16) * 32 * 1 * 8 * 7168 * 2.0
    assert v == pytest.approx(expected, rel=1e-12)
    assert ep_all_to_all_volume_bytes(58, 1, 32, 1, 8, 7168, 2.0) == 0.0


def test_gqa_kv_head_replication_when_tp_exceeds_kv_heads() -> None:
    """When TP=16 on an 8-KV-head model, KV cache per GPU equals TP=8 (2x replication)."""
    m = MODEL_PRESETS["dense_70b_bf16"]  # num_kv_heads=8
    g = GPU_PRESETS["h100_80gb_sxm"]
    ev8 = evaluate_layout(m, g, ParallelLayout(tp=8), context_len=8192)
    ev16 = evaluate_layout(m, g, ParallelLayout(tp=16), context_len=8192)
    assert ev16.kv_gb_per_seq_per_gpu == pytest.approx(ev8.kv_gb_per_seq_per_gpu, rel=1e-12)
    assert any("KV heads replicated" in w for w in ev16.warnings)


def test_decimal_gb_vs_binary_gib_memory_reporting() -> None:
    m = MODEL_PRESETS["dense_70b_fp8"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    ev = evaluate_layout(m, g, ParallelLayout(tp=2))
    ratio = BYTES_PER_GIB / BYTES_PER_GB
    assert ev.weight_gb_per_gpu / ev.weight_gib_per_gpu == pytest.approx(ratio, rel=1e-9)
    assert ev.free_kv_gb_per_gpu / ev.free_kv_gib_per_gpu == pytest.approx(ratio, rel=1e-9)


# --- 3. Thought experiment & break-even crossover solver ---


def test_cross_node_tp_destroys_decode_latency_over_ethernet_and_ib() -> None:
    """80-layer 70B decode: 160 cross-node barriers make TP=16 slower than intra-node TP=8."""
    sweep = cross_node_tp_latency_sweep()
    assert sweep["all_reduces_per_token"] == 160
    assert sweep["decode_msg_bytes"] == 16384

    # TP=8 -> TP=16 over IB NDR, RoCEv2, 100GbE and 25GbE ALL worsen decode latency
    for fname, res in sweep["tp8_to_tp16_breakevens"].items():
        assert res["improves_latency"] is False, f"{fname} should worsen latency for 70B BF16 B=1"
        assert res["latency_to_ms"] > res["latency_from_ms"]
        assert res["actual_alpha_us"] > res["breakeven_alpha_max_us"]

    # Over 100GbE and 25GbE TCP, direct TP=4 communication dominates > 70% of step time
    by_fab = {r["fabric"]: r for r in sweep["direct_tp4_by_fabric"]}
    assert by_fab["eth_100g_tcp"]["comm_overhead_tree_pct"] > 70.0
    assert by_fab["eth_25g_tcp"]["comm_overhead_tree_pct"] > 75.0
    assert by_fab["nvlink4_sxm"]["comm_overhead_tree_pct"] < 10.0


def test_breakeven_alpha_solver_self_consistency() -> None:
    """Setting inter_link.alpha_us == breakeven_alpha_max_us yields exact latency equality."""
    m = MODEL_PRESETS["dense_70b_bf16"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]
    res = solve_tp_breakeven_alpha_us(m, g, tp_from=8, tp_to=16, inter_link=ib)
    alpha_star = res["breakeven_alpha_max_us"]
    assert 10.0 < alpha_star < 11.5

    # Construct link with alpha = alpha_star and verify exact tie
    exact_link = LinkSpec("star", "Star", alpha_us=alpha_star, raw_unidir_gbps=50.0, eff_unidir_gbps=44.0, is_intra_node=False, wire_rate_gbit_s=400.0)
    ev8 = evaluate_layout(m, g, ParallelLayout(tp=8), intra_link=FABRIC_PRESETS["nvlink4_sxm"], inter_link=exact_link)
    ev16 = evaluate_layout(m, g, ParallelLayout(tp=16), intra_link=FABRIC_PRESETS["nvlink4_sxm"], inter_link=exact_link)
    assert ev16.step_latency_ms == pytest.approx(ev8.step_latency_ms, abs=1e-6)


# --- 4. Running cases (Aldermoor & Saffron Ledger) ---


def test_aldermoor_reconciles_chapter8_case_ledger_exact() -> None:
    """Aldermoor 8x H100 gpt-oss-120b: 8x1 => 8 records; 2xTP=4 => exactly 360 records."""
    res = aldermoor_node_comparison()
    assert res["kv_gb_per_32k_record"] == pytest.approx(1.2127, abs=0.001)
    by_label = {r["label"]: r for r in res["layouts"]}

    r_8x1 = by_label["8x single-GPU (DP=8, TP=1)"]
    assert r_8x1["weight_gb_per_gpu"] == pytest.approx(69.60)
    assert r_8x1["free_kv_gb_per_gpu"] == pytest.approx(2.40)
    assert r_8x1["max_records_per_replica"] == 1
    assert r_8x1["max_records_node"] == 8

    r_2x4 = by_label["2x TP=4 (DP=2, TP=4) [Ch8 Selected]"]
    assert r_2x4["weight_gb_per_gpu"] == pytest.approx(17.40)
    assert r_2x4["free_kv_gb_per_gpu"] == pytest.approx(54.60)
    assert r_2x4["max_records_per_replica"] == 180
    assert r_2x4["max_records_node"] == 360

    # 2xTP=4 achieves lower B=1 ITL than both 8xTP=1 and 1xTP=8 on small-active MoE!
    r_1x8 = by_label["1x TP=8 (DP=1, TP=8)"]
    assert r_2x4["b1_decode_itl_ms"] < r_8x1["b1_decode_itl_ms"]
    assert r_2x4["b1_decode_itl_ms"] < r_1x8["b1_decode_itl_ms"]


def test_saffron_70b_fp8_oom_and_dp_vs_tp_crossover() -> None:
    """Saffron 4x H100: FP8 DP=4 OOMs; MXFP4 TP=4 wins low batch while DP=4 wins saturated batch."""
    res = saffron_70b_layout_comparison()
    fp8_rows = {r["label"]: r for r in res["models"]["dense_70b_fp8"]}
    assert fp8_rows["DP=4, TP=1"]["fits_memory"] is False
    assert fp8_rows["DP=2, TP=2"]["fits_memory"] is True
    assert fp8_rows["DP=1, TP=4"]["fits_memory"] is True
    assert fp8_rows["DP=1, TP=4"]["b1_decode_itl_ms"] < fp8_rows["DP=2, TP=2"]["b1_decode_itl_ms"]

    # Check DP vs TP throughput crossover across batch size
    sweep = {row["b_node"]: row for row in res["dp_vs_tp_crossover_mxfp4_512ctx"]}
    # Low batch (B=16): TP=4 > DP=2xTP=2 > DP=4
    assert sweep[16]["dp1_tp4"]["cluster_tok_s"] > sweep[16]["dp2_tp2"]["cluster_tok_s"] > sweep[16]["dp4_tp1"]["cluster_tok_s"]
    # Saturated batch (B=512): DP=4 > DP=2xTP=2 > TP=4
    assert sweep[512]["dp4_tp1"]["cluster_tok_s"] > sweep[512]["dp2_tp2"]["cluster_tok_s"] > sweep[512]["dp1_tp4"]["cluster_tok_s"]


# --- 5. Validation & failure-case invariants ---


def test_invalid_collective_arguments_raise() -> None:
    link = FABRIC_PRESETS["nvlink4_sxm"]
    with pytest.raises(ValueError):
        all_reduce_cost(0, 1024, link)
    with pytest.raises(ValueError):
        all_reduce_cost(4, -10, link)
    with pytest.raises(ValueError):
        all_reduce_cost(4, 1024, link, algorithm="bogus")
    with pytest.raises(ValueError):
        all_to_all_cost(4, 1024, link, imbalance_factor=0.5)
    with pytest.raises(ValueError):
        overlap_step_time_us(100.0, 50.0, overlap_efficiency=1.2)


def test_invalid_layout_arguments_raise() -> None:
    m_dense = MODEL_PRESETS["dense_70b_bf16"]
    m_moe = MODEL_PRESETS["gpt_oss_120b_mxfp4"]
    g = GPU_PRESETS["h100_80gb_sxm"]

    # TP not dividing num_q_heads (64)
    with pytest.raises(ValueError, match="num_q_heads"):
        ParallelLayout(tp=3).validate(m_dense)
    # EP on dense model
    with pytest.raises(ValueError, match="MoE"):
        ParallelLayout(dp=4, ep=4).validate(m_dense)
    # EP exceeding DP*TP pool
    with pytest.raises(ValueError, match="pool"):
        ParallelLayout(dp=2, tp=2, ep=8).validate(m_moe)
    # Invalid phase
    with pytest.raises(ValueError, match="phase"):
        evaluate_layout(m_dense, g, ParallelLayout(tp=2), phase="training")


def test_pp_throughput_degenerates_to_serial_at_single_microbatch() -> None:
    """With M=1 microbatch, PP=4 provides zero pipelined throughput multiplier over serial."""
    m = MODEL_PRESETS["dense_70b_bf16"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    ev = evaluate_layout(m, g, ParallelLayout(pp=4, microbatches=1), batch_per_replica=1)
    assert ev.pp_bubble_fraction == pytest.approx(0.75)
    assert ev.replica_throughput_tok_s == pytest.approx(ev.per_request_tok_s, rel=1e-9)


def test_dp_zero_communication_linear_throughput_zero_memory_reduction() -> None:
    """Data Parallelism adds 0 communication, scales throughput by DP, and keeps per-GPU weights constant."""
    m = MODEL_PRESETS["dense_70b_mxfp4"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    ev1 = evaluate_layout(m, g, ParallelLayout(dp=1, tp=1), batch_per_replica=4)
    ev4 = evaluate_layout(m, g, ParallelLayout(dp=4, tp=1), batch_per_replica=4)
    assert ev4.total_comm_us == 0.0
    assert ev4.weight_gb_per_gpu == pytest.approx(ev1.weight_gb_per_gpu)
    assert ev4.step_latency_ms == pytest.approx(ev1.step_latency_ms)
    assert ev4.cluster_throughput_tok_s == pytest.approx(4.0 * ev1.cluster_throughput_tok_s)


def test_prefill_vs_decode_tp_comm_regime_transition() -> None:
    """70B TP=8 NVLink: B=1 decode (16 KiB) is >95% latency-bound; 4k prefill (64 MiB) is >95% bandwidth-bound."""
    nv = FABRIC_PRESETS["nvlink4_sxm"]
    dec = all_reduce_cost(8, 1 * 1 * 8192 * 2, nv, algorithm="rabenseifner")
    pref = all_reduce_cost(8, 1 * 4096 * 8192 * 2, nv, algorithm="rabenseifner")
    assert dec.regime == "latency_bound"
    assert dec.latency_term_us / dec.total_us > 0.95
    assert pref.regime == "bandwidth_bound"
    assert pref.bandwidth_term_us / pref.total_us > 0.95


def test_hybrid_671b_tp8_pp2_beats_cross_node_tp16() -> None:
    """On 2x 8x H100 (IB NDR), intra-node TP=8 x inter-node PP=2 beats cross-node TP=16 on KV, latency and throughput."""
    m = MODEL_PRESETS["moe_671b_fp8"]
    g = GPU_PRESETS["h100_80gb_sxm"]
    nv = FABRIC_PRESETS["nvlink4_sxm"]
    ib = FABRIC_PRESETS["ib_ndr_400"]

    ev_hybrid_b1 = evaluate_layout(m, g, ParallelLayout(tp=8, pp=2, microbatches=16), batch_per_replica=1, context_len=8192, intra_link=nv, inter_link=ib)
    ev_tp16_b1 = evaluate_layout(m, g, ParallelLayout(tp=16), batch_per_replica=1, context_len=8192, intra_link=nv, inter_link=ib)
    assert ev_hybrid_b1.max_concurrent_seqs_cluster == 2 * ev_tp16_b1.max_concurrent_seqs_cluster
    assert ev_hybrid_b1.step_latency_ms < ev_tp16_b1.step_latency_ms

    ev_hybrid_b32 = evaluate_layout(m, g, ParallelLayout(tp=8, pp=2, microbatches=16), batch_per_replica=32, context_len=8192, intra_link=nv, inter_link=ib)
    ev_tp16_b32 = evaluate_layout(m, g, ParallelLayout(tp=16), batch_per_replica=32, context_len=8192, intra_link=nv, inter_link=ib)
    assert ev_hybrid_b32.cluster_throughput_tok_s > ev_tp16_b32.cluster_throughput_tok_s


# --- 6. Lab runner execution, schema & determinism ---


def test_lab_runner_cli_schema_and_determinism() -> None:
    """Run labs/ch48/run_ch48.py twice and verify schema invariants and byte-for-byte determinism."""
    env = {"PYTHONPATH": str(CODE_ROOT)}
    r1 = subprocess.run([sys.executable, str(LAB_SCRIPT)], cwd=CODE_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "EXECUTED — PASS (Tier T0 CPU)" in r1.stdout
    raw1 = SUMMARY_JSON.read_text(encoding="utf-8")
    data = json.loads(raw1)

    for key in [
        "unit",
        "lab",
        "status",
        "section_a_collectives",
        "section_b_five_dimensions",
        "section_c_cross_node_tp",
        "section_d_aldermoor",
        "section_e_saffron_70b",
        "section_f_hybrid_671b",
    ]:
        assert key in data, f"Missing top-level key {key} in summary.json"
    assert data["unit"] == 48
    assert data["section_a_collectives"]["rs_plus_ag_identity_16mib_p8_nvlink4"]["abs_diff_us"] == 0.0

    # Re-run and verify identical output bytes
    subprocess.run([sys.executable, str(LAB_SCRIPT)], cwd=CODE_ROOT, env=env, capture_output=True, text=True, check=True)
    raw2 = SUMMARY_JSON.read_text(encoding="utf-8")
    assert raw1 == raw2
