"""Rigorous pytest suite for Unit 51 (Disaggregated serving, shlh.disagg).

Covers:
  - Exact KV-cache storage arithmetic (GQA, hybrid sliding-window, MLA, GB vs GiB, bits vs bytes).
  - Interconnect blocking vs layer-wise pipelined KV transfer latency (NIXL/Mooncake/LMCache).
  - Prefill/decode roofline & integer P:D ratio solver (homogeneous, heterogeneous, E/P/D).
  - Honest architectural viability boundary (2-GPU pilot vs 8/16-GPU production).
  - Discrete-event serving simulator determinism & interference physics (FCFS vs Chunked vs P/D).
  - VTC fair scheduler (anti-hoarding lift, Jain fairness, starvation detection).
  - Cache-aware routing (balanced beats random thrashing and pure-affinity hot-replica pileup).
  - Overload surge shedding (prevents zombie-work goodput collapse under 3x-5x surges).
  - Error / boundary validation and end-to-end lab summary.json schema invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.disagg import (
    BITS_PER_BYTE,
    BYTES_PER_GB,
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    ModelArchitecture,
    TenantSpec,
    WorkloadProfile,
    aggregated_chunked_capacity_rps,
    decode_step_latency_ms,
    evaluate_framework5_disagg,
    evaluate_viability_boundary,
    generate_multitenant_trace,
    generate_request_trace,
    jains_fairness_index,
    kv_transfer_latency,
    percentile,
    prefill_compute_time_ms,
    replica_decode_capacity,
    replica_prefill_capacity,
    simulate_cache_aware_routing,
    simulate_fair_scheduler,
    simulate_overload_surge,
    simulate_serving_mode,
    solve_epd_multimodal,
    solve_pd_ratio,
    standard_gpus,
    standard_interconnects,
    standard_models,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch51" / "run_ch51.py"
SUMMARY_PATH = CODE_ROOT / "runs" / "ch51" / "summary.json"


# ---------------------------------------------------------------------------
# 1. Exact KV-cache physics & unit conversions (GB vs GiB, bits vs bytes)
# ---------------------------------------------------------------------------

def test_kv_bytes_exact_gqa_and_gb_vs_gib() -> None:
    """Llama-3.3-70B-class: 80 layers, 8 KV heads, 128 head_dim, BF16 = 327,680 B/tok."""
    llama70 = standard_models()["llama33_70b_fp8"]
    per_tok = llama70.kv_bytes_per_token(1)
    assert per_tok == 2 * 80 * 8 * 128 * 2 == 327_680
    # 16,384 tokens -> exact 5.000 GiB = 5,368,709,120 bytes = 5.3687 GB
    total_bytes = llama70.kv_total_bytes(16_384)
    assert total_bytes == 5 * BYTES_PER_GIB
    assert math.isclose(total_bytes / BYTES_PER_GIB, 5.0, rel_tol=1e-9)
    assert math.isclose(total_bytes / BYTES_PER_GB, 5.36870912, rel_tol=1e-6)


def test_kv_bytes_fp8_halves_bf16_and_prefix_cache_subtracts() -> None:
    """FP8 KV halves transfer bytes; cached prefixes reduce uncached KV transfer proportionally."""
    models = standard_models()
    bf16_b = models["llama33_70b_fp8"].kv_total_bytes(16_384)
    fp8_b = models["llama33_70b_fp8_kv"].kv_total_bytes(16_384)
    assert fp8_b * 2 == bf16_b

    # Half prefix cached -> half bytes transferred
    half_b = models["llama33_70b_fp8"].kv_total_bytes(16_384, cached_prefix_tokens=8_192)
    assert half_b * 2 == bf16_b
    assert models["llama33_70b_fp8"].kv_total_bytes(8_192, cached_prefix_tokens=8_192) == 0


def test_kv_bytes_hybrid_sliding_window_and_mla() -> None:
    """Hybrid sliding-window (Gemma 4 31B) caps local layers; DeepSeek MLA cuts KV ~4.7x vs 70B GQA."""
    models = standard_models()
    gemma = models["gemma4_31b_fp8"]
    # At 16,384 tokens: 10 global layers * 2 * 16 * 128 * 2 * 16,384 + 50 local * 2 * 16 * 128 * 2 * 4,096
    expected_gemma = (10 * 8192 * 16_384) + (50 * 8192 * 4_096)
    assert gemma.kv_total_bytes(16_384) == expected_gemma

    mla = models["deepseek_mla_fp8"]
    # 61 layers * 576 latent * 2 B = 70,272 B/tok
    assert mla.kv_bytes_per_token(1) == 61 * 576 * 2
    assert models["llama33_70b_fp8"].kv_total_bytes(16_384) / mla.kv_total_bytes(16_384) > 4.5


def test_interconnect_bits_to_bytes_and_pipelined_hiding() -> None:
    """InfiniBand NDR 400 Gb/s = 50 GB/s raw * 0.88 = 44.0 GB/s effective; pipelining hides KV xfer behind prefill."""
    ics = standard_interconnects()
    ib = ics["ib_ndr_400g"]
    assert math.isclose(ib.raw_bandwidth_gb_s, 400.0 / BITS_PER_BYTE, rel_tol=1e-9)
    assert math.isclose(ib.effective_bandwidth_gb_s, 44.0, rel_tol=1e-9)

    qwen32 = standard_models()["qwen_32b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    # 16,384 tokens of Qwen-32B BF16 KV = 4.29497 GB (4.000 GiB)
    bd_ib = kv_transfer_latency(qwen32, ib, 16_384, gpu_for_overlap=h100, tp_prefill=1)
    assert math.isclose(bd_ib.kv_gib_binary, 4.0, rel_tol=1e-9)
    assert bd_ib.pipelined_exposed_ms < bd_ib.blocking_total_ms
    assert bd_ib.bottleneck == "COMPUTE_HIDDEN"

    # Over slow 25 GbE (1.875 GB/s eff), 4.29 GB takes ~2,290 ms > prefill (~1,150 ms) -> NETWORK_BOUND!
    bd_25g = kv_transfer_latency(qwen32, ics["eth_25g_tcp"], 16_384, gpu_for_overlap=h100, tp_prefill=1)
    assert bd_25g.bottleneck == "NETWORK_BOUND"
    assert bd_25g.blocking_total_ms > 2_000.0
    assert bd_25g.pipelined_exposed_ms > 1_000.0


def test_invalid_inputs_raise_value_error() -> None:
    """Boundary/error guards reject negative lengths, zero compression, or undersized fleets."""
    m = standard_models()["qwen_32b_fp8"]
    g = standard_gpus()["h100_sxm_fp8"]
    ic = standard_interconnects()["nvlink4_intra"]
    wl = WorkloadProfile("test", 4096, 512)

    with pytest.raises(ValueError):
        m.kv_bytes_per_token(0)
    with pytest.raises(ValueError):
        m.kv_total_bytes(-10)
    with pytest.raises(ValueError):
        kv_transfer_latency(m, ic, 4096, kv_compression_ratio=0.0)
    with pytest.raises(ValueError):
        decode_step_latency_ms(m, g, 0, 4096)
    with pytest.raises(ValueError):
        solve_pd_ratio(1, g, g, m, wl, ic, tp_prefill=1, tp_decode=1)


# ---------------------------------------------------------------------------
# 2. Optimal P:D ratio solver, heterogeneous P/D, E/P/D & viability boundary
# ---------------------------------------------------------------------------

def test_pd_ratio_solver_conserves_gpus_and_respects_bottleneck() -> None:
    """P:D solver allocates N_P*TP_P + N_D*TP_D + unused == total_gpus and matches min(P, D, link)."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    nvlink = standard_interconnects()["nvlink4_intra"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)

    sol = solve_pd_ratio(8, h100, h100, m, wl, nvlink, tp_prefill=1, tp_decode=1)
    assert sol.prefill_gpus + sol.decode_gpus + sol.unused_gpus == 8
    assert sol.num_prefill_replicas >= 1 and sol.num_decode_replicas >= 1
    expected_gp = min(sol.prefill_pool_rps, sol.decode_pool_rps, sol.interconnect_cap_rps)
    assert math.isclose(sol.fleet_goodput_rps, expected_gp, rel_tol=1e-9)
    assert sol.limiting_stage in ("PREFILL", "DECODE", "INTERCONNECT")


def test_heterogeneous_h100_prefill_h200_decode_beats_homogeneous_cost_per_token() -> None:
    """Pairing H100 prefill with high-HBM-BW H200 decode raises goodput and cuts $/Mtok."""
    m = standard_models()["gemma4_31b_fp8"]
    gpus = standard_gpus()
    ib = standard_interconnects()["ib_ndr_400g"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)

    homog = solve_pd_ratio(16, gpus["h100_sxm_fp8"], gpus["h100_sxm_fp8"], m, wl, ib)
    hetero = solve_pd_ratio(16, gpus["h100_sxm_fp8"], gpus["h200_sxm_fp8"], m, wl, ib)
    assert hetero.fleet_goodput_rps > homog.fleet_goodput_rps * 1.30
    assert hetero.cost_per_million_output_tokens_usd < homog.cost_per_million_output_tokens_usd


def test_epd_multimodal_sizing_and_validation() -> None:
    """3-stage E/P/D splits GPUs across Encode, Prefill, Decode; heterogeneous L40S+H100+H200 wins."""
    m = standard_models()["gemma4_31b_fp8"]
    gpus = standard_gpus()
    ics = standard_interconnects()
    wl = WorkloadProfile(
        "vlm_inv", 2_400, 220, 0.7, 600, 900.0, 45.0,
        image_tiles_per_req=12, vit_flops_per_tile_gflop=38.0, vision_embed_mb_per_tile=0.52,
    )

    homog = solve_epd_multimodal(8, gpus["h100_sxm_fp8"], gpus["h100_sxm_fp8"], gpus["h100_sxm_fp8"], m, wl, ics["nvlink4_intra"])
    hetero = solve_epd_multimodal(8, gpus["l40s_48g_fp8"], gpus["h100_sxm_fp8"], gpus["h200_sxm_fp8"], m, wl, ics["roce_200g"])
    assert homog.encode_gpus + homog.prefill_gpus + homog.decode_gpus == 8
    assert hetero.fleet_goodput_rps > homog.fleet_goodput_rps * 1.35

    text_only_wl = WorkloadProfile("text_only", 4_000, 500, image_tiles_per_req=0)
    with pytest.raises(ValueError):
        solve_epd_multimodal(8, gpus["h100_sxm_fp8"], gpus["h100_sxm_fp8"], gpus["h100_sxm_fp8"], m, text_only_wl, ics["nvlink4_intra"])


def test_viability_boundary_2gpu_stays_aggregated_8gpu_disaggregates() -> None:
    """Honest architectural boundary: 2-GPU pilot stays aggregated; 8-GPU & 16-GPU win on P/D."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    nvlink = standard_interconnects()["nvlink4_intra"]
    ib = standard_interconnects()["ib_ndr_400g"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)

    v1 = evaluate_viability_boundary(1, h100, m, wl, nvlink)
    v2 = evaluate_viability_boundary(2, h100, m, wl, nvlink)
    v8 = evaluate_viability_boundary(8, h100, m, wl, nvlink)
    v16 = evaluate_viability_boundary(16, h100, m, wl, ib)

    assert v1.recommended_architecture == "AGGREGATED_CHUNKED_PREFILL"
    assert v2.recommended_architecture == "AGGREGATED_CHUNKED_PREFILL"
    assert v8.recommended_architecture == "DISAGGREGATED_PD"
    assert v8.goodput_gain_pct >= 20.0
    assert v16.recommended_architecture == "DISAGGREGATED_PD"


def test_model_oom_guard_on_undersized_gpu() -> None:
    """70B FP8 model (~75 GB weights) cannot fit on 1x L40S 48 GB at TP=1."""
    llama70 = standard_models()["llama33_70b_fp8"]
    l40s = standard_gpus()["l40s_48g_fp8"]
    wl = WorkloadProfile("test", 4096, 512)
    with pytest.raises(ValueError):
        replica_prefill_capacity(llama70, l40s, wl, tp_degree=1)
    with pytest.raises(ValueError):
        replica_decode_capacity(llama70, l40s, wl, tp_degree=1)


# ---------------------------------------------------------------------------
# 3. Discrete-event serving simulator (FCFS vs Chunked vs Disaggregated P/D)
# ---------------------------------------------------------------------------

def test_simulator_determinism_and_percentile_helper() -> None:
    """Same seed produces identical request traces and simulation telemetry."""
    assert percentile([], 50.0) == 0.0
    assert percentile([42.0], 99.0) == 42.0
    assert math.isclose(percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)

    wl = WorkloadProfile("det", 8_000, 500, 0.5, 2_000, 1_400.0, 45.0)
    t1 = generate_request_trace(wl, 2.0, num_requests=60, seed=12345)
    t2 = generate_request_trace(wl, 2.0, num_requests=60, seed=12345)
    assert t1 == t2


def test_simulator_8gpu_disagg_eliminates_fcfs_itl_stalls_and_beats_chunked() -> None:
    """On 8x H100 at 3.2 req/s, FCFS suffers severe ITL p99 stalls while Disagg P/D beats both on goodput."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    nvlink = standard_interconnects()["nvlink4_intra"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)
    trace = generate_request_trace(wl, offered_rps=3.2, num_requests=140, seed=20261235, burst_prob=0.14, burst_prompt_multiplier=1.8)

    r_fcfs = simulate_serving_mode("AGGREGATED_FCFS", trace, h100, m, 8, 3.2)
    r_chunk = simulate_serving_mode("AGGREGATED_CHUNKED", trace, h100, m, 8, 3.2, chunk_tokens=256)
    r_pd = simulate_serving_mode("DISAGGREGATED_PD", trace, h100, m, 8, 3.2, interconnect=nvlink, n_p=3, n_d=5)

    # FCFS suffers huge ITL stall spikes from co-located long prefills
    assert r_fcfs.itl_p99_ms > 200.0
    # Disaggregated P/D keeps ITL tightly bounded below SLO and beats both aggregated modes on SLO goodput
    assert r_pd.itl_p99_ms < 40.0
    assert r_pd.goodput_rps > r_chunk.goodput_rps * 1.25
    assert r_pd.goodput_rps > r_fcfs.goodput_rps * 1.50


def test_simulator_2gpu_pilot_chunked_beats_disagg() -> None:
    """On a 2-GPU pilot at 0.65 req/s, aggregated chunked prefill beats 1P:1D disaggregation."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    nvlink = standard_interconnects()["nvlink4_intra"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)
    trace = generate_request_trace(wl, offered_rps=0.65, num_requests=120, seed=20261251, burst_prob=0.12, burst_prompt_multiplier=1.6)

    r_chunk = simulate_serving_mode("AGGREGATED_CHUNKED", trace, h100, m, 2, 0.65, chunk_tokens=256)
    r_pd = simulate_serving_mode("DISAGGREGATED_PD", trace, h100, m, 2, 0.65, interconnect=nvlink, n_p=1, n_d=1)
    assert r_chunk.goodput_rps > r_pd.goodput_rps


def test_simulator_rejects_invalid_mode_or_missing_interconnect() -> None:
    """Simulator enforces required interconnect for P/D and rejects unknown modes."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    wl = WorkloadProfile("x", 4096, 256)
    trace = generate_request_trace(wl, 1.0, num_requests=10, seed=7)

    with pytest.raises(ValueError):
        simulate_serving_mode("DISAGGREGATED_PD", trace, h100, m, 4, 1.0, interconnect=None)
    with pytest.raises(ValueError):
        simulate_serving_mode("UNKNOWN_ENGINE", trace, h100, m, 4, 1.0)


# ---------------------------------------------------------------------------
# 4. Multi-tenant VTC fair scheduling, cache-aware routing & overload control
# ---------------------------------------------------------------------------

def test_jains_fairness_index_bounds() -> None:
    """Jain's index equals 1.0 for equal shares and 1/N when one tenant monopolises service."""
    assert math.isclose(jains_fairness_index([1.0, 1.0, 1.0]), 1.0, rel_tol=1e-9)
    assert math.isclose(jains_fairness_index([1.0, 0.0, 0.0]), 1.0 / 3.0, rel_tol=1e-9)
    assert jains_fairness_index([]) == 1.0


def test_vtc_fair_scheduler_protects_p0_over_fcfs_and_avoids_strict_starvation() -> None:
    """VTC rescues P0 from FCFS noisy-neighbour interference and prevents P2 starvation under strict priority."""
    tenants = [
        TenantSpec("clinical_triage", 0, 6.0, 2_048, 256, 450.0, 8.0),
        TenantSpec("records_summarisation", 1, 3.0, 10_000, 500, 1_500.0, 3.4),
        TenantSpec("audit_backfill", 2, 1.0, 24_000, 512, 2_200.0, 1.5),
    ]
    trace = generate_multitenant_trace(tenants, duration_s=25.0, service_tok_per_s=47_000.0, seed=20261251)

    res_fcfs = simulate_fair_scheduler(trace, tenants, policy="FCFS", num_workers=2)
    res_vtc = simulate_fair_scheduler(trace, tenants, policy="VTC_FAIR", num_workers=2)

    p0_fcfs = res_fcfs.tenant_metrics["clinical_triage"].slo_pass_rate
    p0_vtc = res_vtc.tenant_metrics["clinical_triage"].slo_pass_rate
    assert p0_vtc > p0_fcfs + 0.40
    assert res_vtc.jains_fairness_index > res_fcfs.jains_fairness_index
    assert res_vtc.starved_tenants == []

    # Under heavier P0+P1 load, strict priority starves P2
    heavy_tenants = [
        TenantSpec("clinical_triage", 0, 6.0, 2_048, 256, 450.0, 11.0),
        TenantSpec("records_summarisation", 1, 3.0, 10_000, 500, 1_500.0, 4.6),
        TenantSpec("audit_backfill", 2, 1.0, 24_000, 512, 2_200.0, 1.5),
    ]
    heavy_trace = generate_multitenant_trace(heavy_tenants, duration_s=20.0, service_tok_per_s=42_000.0, seed=99)
    res_strict_heavy = simulate_fair_scheduler(heavy_trace, heavy_tenants, policy="STRICT_PRIORITY", num_workers=2)
    assert "audit_backfill" in res_strict_heavy.starved_tenants


def test_cache_aware_balanced_routing_beats_random_and_pure_affinity() -> None:
    """Balanced cache-aware router beats random (cache thrashing) and pure affinity (hot-replica pileup)."""
    r_rand = simulate_cache_aware_routing(strategy="RANDOM", seed=20261251)
    r_aff = simulate_cache_aware_routing(strategy="PURE_AFFINITY", seed=20261251)
    r_bal = simulate_cache_aware_routing(strategy="CACHE_AWARE_BALANCED", seed=20261251)

    assert r_bal.prefix_cache_hit_rate > r_rand.prefix_cache_hit_rate + 0.20
    assert r_bal.load_imbalance_ratio < r_aff.load_imbalance_ratio * 0.70
    assert r_bal.ttft_p99_ms < r_rand.ttft_p99_ms * 0.30
    assert r_bal.ttft_p99_ms < r_aff.ttft_p99_ms * 0.20


def test_overload_shedding_prevents_zombie_collapse_under_3x_to_5x_surge() -> None:
    """Adaptive shedding preserves >10x higher SLO goodput and >95% P0 compliance at 3x-5x surge."""
    pts = simulate_overload_surge(base_capacity_rps=12.0, surge_multipliers=[1.0, 3.0, 5.0], duration_s=25.0, seed=20261251)
    u3 = next(p for p in pts if p.surge_multiplier == 3.0 and p.mode == "UNBOUNDED_QUEUE")
    s3 = next(p for p in pts if p.surge_multiplier == 3.0 and p.mode == "ADAPTIVE_SHEDDING")
    u5 = next(p for p in pts if p.surge_multiplier == 5.0 and p.mode == "UNBOUNDED_QUEUE")
    s5 = next(p for p in pts if p.surge_multiplier == 5.0 and p.mode == "ADAPTIVE_SHEDDING")

    assert u3.wasted_zombie_work_frac > 0.85
    assert s3.wasted_zombie_work_frac < 0.10
    assert s3.goodput_rps > u3.goodput_rps * 10.0
    assert s3.p0_slo_pass_rate >= 0.95
    assert s5.goodput_rps > u5.goodput_rps * 10.0
    assert s5.shed_429_count > 0


def test_framework5_extended_gate_blocking_and_promotion() -> None:
    """Extended Framework 5 blocks deployments without shedding or with excessive KV transfer tax."""
    blocked = evaluate_framework5_disagg(
        deployment_name="Bad 25GbE Disagg",
        fleet_gpus=8,
        recommended_topology="DISAGGREGATED_PD",
        pd_split_label="3P:5D",
        interconnect="25 GbE",
        estimated_goodput_rps=2.1,
        goodput_gain_pct=15.0,
        kv_transfer_pct_of_ttft=48.0,
        p0_surge_slo_rate=0.10,
        jains_fairness=0.70,
        has_adaptive_shedding=False,
    )
    assert blocked.overall_verdict == "BLOCK"
    assert not blocked.gates_passed["G2_goodput_gain_ge_20pct"]
    assert not blocked.gates_passed["G3_kv_xfer_under_20pct_ttft"]
    assert not blocked.gates_passed["G4_tenant_fairness_ge_085"]
    assert not blocked.gates_passed["G5_surge_p0_protection_ge_95pct"]

    promoted = evaluate_framework5_disagg(
        deployment_name="Good 8x H100 NVLink Disagg",
        fleet_gpus=8,
        recommended_topology="DISAGGREGATED_PD",
        pd_split_label="3P:5D",
        interconnect="NVLink 4.0",
        estimated_goodput_rps=3.92,
        goodput_gain_pct=29.4,
        kv_transfer_pct_of_ttft=0.5,
        p0_surge_slo_rate=0.99,
        jains_fairness=0.99,
        has_adaptive_shedding=True,
    )
    assert promoted.overall_verdict == "PROMOTE"
    assert all(promoted.gates_passed.values())


# ---------------------------------------------------------------------------
# 5. End-to-end Lab Runner CLI & summary.json Schema Verification
# ---------------------------------------------------------------------------

def test_lab_runner_cli_exits_zero_and_writes_valid_summary() -> None:
    """Running labs/ch51/run_ch51.py succeeds deterministically and satisfies summary.json schema."""
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab failed: {proc.stderr}"
    assert SUMMARY_PATH.exists()

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    required_keys = {
        "unit",
        "consolidated_chapter",
        "tier",
        "simulation_label",
        "kv_transfer_matrix",
        "saffron_fleet_sweep",
        "heterogeneous_16gpu_comparison",
        "epd_multimodal_saffron_invoice",
        "discrete_event_8gpu_load_sweep",
        "pilot_2gpu_simulation",
        "aldermoor_fair_scheduling",
        "cache_aware_routing",
        "overload_surge_sweep",
        "overload_3x_highlight",
        "viability_boundary_grid",
        "framework5_extended_scorecards",
    }
    assert required_keys.issubset(data.keys())
    assert data["unit"] == 51
    assert data["tier"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["framework5_extended_scorecards"]["saffron_2gpu_pilot"]["overall_verdict"] == "STAY_AGGREGATED"
    assert data["framework5_extended_scorecards"]["saffron_8gpu_production"]["overall_verdict"] == "PROMOTE"
    assert data["framework5_extended_scorecards"]["aldermoor_8gpu_airgap"]["overall_verdict"] == "PROMOTE"


def test_aggregated_chunked_capacity_auto_tunes_chunk_size() -> None:
    """Auto-tuning chunk size finds a feasible SLO-compliant goodput even when 2048-token chunks fail."""
    m = standard_models()["gemma4_31b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    wl = WorkloadProfile("saffron", 10_000, 600, 0.5, 4_000, 1_400.0, 45.0)
    fixed_huge = aggregated_chunked_capacity_rps(8, h100, m, wl, tp_degree=1, chunk_tokens=2048, auto_tune_chunk=False)
    auto_tuned = aggregated_chunked_capacity_rps(8, h100, m, wl, tp_degree=1, auto_tune_chunk=True)
    assert fixed_huge == 0.0
    assert auto_tuned > 2.5


def test_prefill_compute_scales_with_tp_and_context_length() -> None:
    """Prefill latency decreases with tensor parallelism and grows super-linearly with context length."""
    m = standard_models()["llama33_70b_fp8"]
    h100 = standard_gpus()["h100_sxm_fp8"]
    t_tp2 = prefill_compute_time_ms(m, h100, 8_192, 8_192, tp_degree=2)
    t_tp4 = prefill_compute_time_ms(m, h100, 8_192, 8_192, tp_degree=4)
    t_16k = prefill_compute_time_ms(m, h100, 16_384, 16_384, tp_degree=2)
    assert t_tp4 < t_tp2
    # Quadratic attention makes 16k take > 2.0x as long as 8k
    assert t_16k > 2.0 * t_tp2


def test_scheduler_rejects_unknown_policy_and_routing_strategy() -> None:
    """Scheduling and routing simulators validate enum policy strings."""
    tenants = [TenantSpec("t0", 0, 1.0, 1024, 128, 500.0, 1.0)]
    trace = generate_multitenant_trace(tenants, duration_s=5.0, seed=1)
    with pytest.raises(ValueError):
        simulate_fair_scheduler(trace, tenants, policy="INVALID_POLICY")
    with pytest.raises(ValueError):
        simulate_cache_aware_routing(strategy="INVALID_ROUTER")


def test_summary_json_kv_matrix_completeness() -> None:
    """KV matrix covers all 6 model/length profiles x 5 interconnects = 30 rows with exact units."""
    assert SUMMARY_PATH.exists()
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = data["kv_transfer_matrix"]
    assert len(rows) == 30
    for row in rows:
        assert row["kv_bytes"] > 0
        assert math.isclose(row["kv_mb_decimal"], row["kv_bytes"] / 1_000_000.0, rel_tol=1e-6)
        assert math.isclose(row["kv_mib_binary"], row["kv_bytes"] / BYTES_PER_MIB, rel_tol=1e-6)
        assert row["pipelined_exposed_ms"] <= row["blocking_total_ms"] + 1e-9
