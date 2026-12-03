"""Rigorous Tier T0 pytest suite for Original Unit 82 (Multi-tenancy without leaks).

Covers:
  - Prefill timing & KV-read physics, block alignment, and closed-form ROC-AUC
  - Welch t-test probe-count estimator monotonicity, boundary conditions, and error handling
  - Deterministic Monte Carlo timing-attack simulations (power & FPR calibration)
  - Constant-time & bucketed prefill padding trade-off invariants
  - Multi-mode prefix-cache isolation engine (content leak, Prime+Probe eviction leak, zeroing)
  - Shared vs isolated RAG BM25 IDF corpus-statistics leakage
  - Six-tier GPU isolation recommender across all running cases
  - Five-axis contention arithmetic and noisy-neighbour scheduling invariants (FIFO vs SP vs Token-DRR)
  - End-to-end Lab O CLI execution and runs/ch82/summary.json schema verification
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.tenancy import (
    GPU_TIER_CATALOG,
    CacheIsolationMode,
    EngineTimingProfile,
    GpuIsolationTier,
    PrefixCacheEngine,
    SchedulingPolicy,
    TenantRiskProfile,
    TenantWorkloadSpec,
    aligned_prefix_tokens,
    analytical_roc_auc,
    analyze_five_axis_contention,
    analyze_prefix_timing_leak,
    compute_prefill_compute_ms,
    constant_time_padding_overhead,
    jains_fairness_index,
    measure_rag_bm25_idf_leak,
    minimum_probes_welch,
    recommend_gpu_isolation,
    simulate_noisy_neighbour,
    simulate_timing_attack,
    verify_cache_isolation,
)


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Side-channel timing physics & closed-form statistics
# ---------------------------------------------------------------------------


def test_prefill_compute_hand_verified_formula() -> None:
    """Verify exact linear + quadratic + HBM KV-read timing arithmetic."""
    profile = EngineTimingProfile(
        prefill_tok_per_s=22_000.0,
        attention_quad_s_per_tok2=4.0e-10,
        kv_bytes_per_token=131_072,
        hbm_bandwidth_gb_per_s=2_400.0,
        block_size_tokens=16,
        base_overhead_ms=22.0,
    )
    # Full miss on 1056 tokens (1024 prefix + 32 suffix)
    miss_comp, miss_kv = compute_prefill_compute_ms(1056, 0, profile)
    expected_miss = (1056 / 22_000.0 + 4.0e-10 * (1056 ** 2)) * 1_000.0
    assert math.isclose(miss_comp, expected_miss, rel_tol=1e-9)
    assert miss_kv == 0.0

    # Hit on 1024 tokens, 32 uncached suffix tokens
    hit_comp, hit_kv = compute_prefill_compute_ms(1056, 1024, profile)
    expected_hit_comp = (32 / 22_000.0 + 4.0e-10 * (1056 ** 2 - 1024 ** 2)) * 1_000.0
    expected_hit_kv = (1024 * 131_072 / (2_400.0 * 1e9)) * 1_000.0
    assert math.isclose(hit_comp, expected_hit_comp, rel_tol=1e-9)
    assert math.isclose(hit_kv, expected_hit_kv, rel_tol=1e-9)


def test_block_alignment_truncates_partial_block() -> None:
    """PagedAttention caches only complete blocks of B tokens."""
    assert aligned_prefix_tokens(0, 16) == 0
    assert aligned_prefix_tokens(15, 16) == 0
    assert aligned_prefix_tokens(16, 16) == 16
    assert aligned_prefix_tokens(1039, 16) == 1024
    # A 15-token prefix yields zero aligned hit tokens and zero TTFT delta
    res = analyze_prefix_timing_leak(prefix_tokens=15, suffix_tokens=32)
    assert res.aligned_hit_tokens == 0
    assert res.delta_ttft_ms == 0.0
    assert math.isclose(res.analytical_roc_auc, 0.5, abs_tol=1e-6)


def test_timing_leak_monotonicity_across_prefix_length_and_jitter() -> None:
    """Longer prefixes raise delta_TTFT & AUC and lower required probe count; higher jitter raises probes."""
    lengths = [128, 256, 512, 1024, 2048, 4096]
    calm = [analyze_prefix_timing_leak(L, jitter_scale=1.0) for L in lengths]
    busy = [analyze_prefix_timing_leak(L, jitter_scale=2.5) for L in lengths]

    for i in range(len(lengths) - 1):
        assert calm[i + 1].delta_ttft_ms > calm[i].delta_ttft_ms
        assert calm[i + 1].cohens_d > calm[i].cohens_d
        assert calm[i + 1].analytical_roc_auc >= calm[i].analytical_roc_auc
        assert calm[i + 1].min_probes_per_arm <= calm[i].min_probes_per_arm

    for c, b in zip(calm, busy):
        assert math.isclose(c.delta_ttft_ms, b.delta_ttft_ms, rel_tol=1e-9)
        assert b.min_probes_per_arm >= c.min_probes_per_arm
        assert b.analytical_roc_auc <= c.analytical_roc_auc


def test_analytical_roc_auc_boundaries_and_validation() -> None:
    """Zero delta -> AUC 0.5; large separation -> AUC ~ 1.0; invalid sigma raises."""
    assert math.isclose(analytical_roc_auc(50.0, 50.0, 5.0, 5.0), 0.5, abs_tol=1e-9)
    assert analytical_roc_auc(120.0, 20.0, 5.0, 5.0) > 0.999999
    with pytest.raises(ValueError):
        analytical_roc_auc(50.0, 40.0, 0.0, 5.0)
    with pytest.raises(ValueError):
        EngineTimingProfile(prefill_tok_per_s=-100.0)


def test_minimum_probes_welch_bounds_and_validation() -> None:
    """Welch probe estimator returns >= 2, caps non-positive delta, rejects invalid alpha/power."""
    assert minimum_probes_welch(delta_ms=100.0, sigma_hit_ms=4.5, sigma_miss_ms=6.5) == 2
    assert minimum_probes_welch(delta_ms=0.0, sigma_hit_ms=4.5, sigma_miss_ms=6.5, max_probes=500) == 500
    with pytest.raises(ValueError):
        minimum_probes_welch(10.0, 4.0, 4.0, alpha_fpr=0.6)
    with pytest.raises(ValueError):
        minimum_probes_welch(10.0, 4.0, 4.0, target_power=0.4)


def test_monte_carlo_attack_reproducibility_and_power() -> None:
    """Deterministic seed reproduces exact results; 1024-tok calm n=3 achieves >95% detection at <=2% FPR."""
    r1 = simulate_timing_attack(prefix_tokens=1024, probes_per_arm=3, trials=300, seed=42)
    r2 = simulate_timing_attack(prefix_tokens=1024, probes_per_arm=3, trials=300, seed=42)
    assert r1 == r2
    assert r1.detection_rate_at_alpha >= 0.95
    assert r1.false_positive_rate <= 0.03
    assert r1.empirical_roc_auc > 0.995
    with pytest.raises(ValueError):
        simulate_timing_attack(prefix_tokens=512, probes_per_arm=1)


def test_constant_time_padding_destroys_cache_savings() -> None:
    """Full constant-time padding eliminates leak (AUC=0.5) but retains 0% cache latency saving;
    coarse 50ms bucketing retains some speed but still leaks whenever hit/miss straddle buckets.
    """
    full = constant_time_padding_overhead(
        prefix_tokens=1024,
        suffix_tokens=32,
        cache_hit_rate=0.75,
        ceiling_tokens=4096,
        bucket_ms=None,
    )
    assert full.residual_max_delta_ms == 0.0
    assert full.residual_roc_auc == 0.5
    assert full.effective_cache_saving_retained_pct == 0.0
    assert full.latency_inflation_factor > 5.0

    bucket50 = constant_time_padding_overhead(
        prefix_tokens=1024,
        suffix_tokens=32,
        cache_hit_rate=0.75,
        ceiling_tokens=4096,
        bucket_ms=50.0,
    )
    # hit (~23.5ms -> 50ms bucket) vs miss (~70.4ms -> 100ms bucket) still has 50ms delta!
    assert bucket50.residual_max_delta_ms == 50.0
    assert bucket50.residual_roc_auc > 0.99
    assert bucket50.latency_inflation_factor < full.latency_inflation_factor


# ---------------------------------------------------------------------------
# 2. Multi-boundary isolation verifiers (prefix cache, Prime+Probe, RAG BM25)
# ---------------------------------------------------------------------------


def test_prefix_cache_shared_leaks_while_salted_blocks_content_leak() -> None:
    """Shared unkeyed cache leaks all 64 blocks cross-tenant; tenant-salted blocks content leak
    while preserving 100% same-tenant reuse, but still exposes the Prime+Probe occupancy channel.
    """
    shared = verify_cache_isolation(CacheIsolationMode.SHARED_UNKEYED)
    salted = verify_cache_isolation(CacheIsolationMode.TENANT_SALTED)
    part = verify_cache_isolation(CacheIsolationMode.TENANT_PARTITIONED_QUOTA)
    ded = verify_cache_isolation(CacheIsolationMode.DEDICATED_POOL)

    assert shared.cross_tenant_content_leak_detected is True
    assert shared.cross_tenant_content_hits == 64
    assert shared.occupancy_sidechannel_detected is True

    assert salted.cross_tenant_content_leak_detected is False
    assert salted.cross_tenant_content_hits == 0
    assert salted.same_tenant_hit_rate == 1.0
    # Shared physical LRU still leaks occupancy via eviction!
    assert salted.occupancy_sidechannel_detected is True
    assert salted.eviction_sidechannel_blocks_displaced > 0

    for strong in (part, ded):
        assert strong.cross_tenant_content_leak_detected is False
        assert strong.occupancy_sidechannel_detected is False
        assert strong.eviction_sidechannel_blocks_displaced == 0
        assert strong.same_tenant_hit_rate == 1.0
        assert strong.physical_zeroing_verified is True


def test_prefix_cache_detects_missing_physical_zeroing() -> None:
    """Disabling zero-on-evict must flag physical_zeroing_verified as False."""
    dirty = verify_cache_isolation(CacheIsolationMode.TENANT_SALTED, zero_on_evict=False)
    assert dirty.physical_zeroing_verified is False


def test_prefix_cache_short_prompt_under_one_block() -> None:
    """Prompts shorter than block_size_tokens yield zero blocks without crashing."""
    eng = PrefixCacheEngine(capacity_blocks=16, block_size_tokens=16)
    out = eng.submit_prompt("tenant_a", [1, 2, 3, 4, 5])
    assert out.total_blocks == 0
    assert out.hit_blocks == 0
    assert out.hit_rate == 0.0


def test_rag_bm25_idf_shared_index_leaks_rare_term_existence() -> None:
    """Tenant B ingesting 12 documents with a rare M&A codename shifts Tenant A's BM25 IDF by >20%."""
    res = measure_rag_bm25_idf_leak(
        total_docs_before=10_000,
        tenant_a_term_df=1,
        tenant_b_injected_docs=12,
        term="project_helios",
    )
    assert res.leak_detected_in_shared is True
    assert res.shared_idf_after < res.shared_idf_before
    assert res.shared_idf_relative_shift_pct > 20.0
    assert res.isolated_idf_relative_shift_pct == 0.0
    with pytest.raises(ValueError):
        measure_rag_bm25_idf_leak(total_docs_before=5, tenant_a_term_df=10)


# ---------------------------------------------------------------------------
# 3. GPU isolation tier recommender
# ---------------------------------------------------------------------------


def test_gpu_isolation_catalog_has_all_six_tiers_ordered() -> None:
    """Verify monotonic rank and cost ordering across the 6-tier GPU spectrum."""
    ordered = sorted(GPU_TIER_CATALOG.values(), key=lambda s: s.rank)
    assert len(ordered) == 6
    assert [s.tier for s in ordered] == [
        GpuIsolationTier.TIME_SLICING,
        GpuIsolationTier.MPS,
        GpuIsolationTier.MIG,
        GpuIsolationTier.WHOLE_GPU,
        GpuIsolationTier.DEDICATED_NODE,
        GpuIsolationTier.DEDICATED_CLUSTER,
    ]
    for i in range(len(ordered) - 1):
        assert ordered[i + 1].relative_cost_multiplier > ordered[i].relative_cost_multiplier


def test_gpu_isolation_recommender_maps_running_cases_accurately() -> None:
    """Verify exact tier selection for Nilgiri, Saffron B2B (MIG vs Whole-GPU), Saffron EU, and Aldermoor."""
    nilgiri_dev = recommend_gpu_isolation(
        TenantRiskProfile("Nilgiri dev", "internal_dev", False, False, False, False, 12.0, mig_supported=False)
    )
    assert nilgiri_dev.recommended_tier == GpuIsolationTier.TIME_SLICING.value

    saffron_mig = recommend_gpu_isolation(
        TenantRiskProfile("Saffron B2B 14B", "external_b2b", True, True, False, False, 28.0, mig_supported=True)
    )
    assert saffron_mig.recommended_tier == GpuIsolationTier.MIG.value
    assert saffron_mig.mig_profile_hint == "3g.40gb"

    saffron_whole = recommend_gpu_isolation(
        TenantRiskProfile("Saffron B2B 31B", "external_b2b", True, True, False, False, 52.0, mig_supported=True)
    )
    assert saffron_whole.recommended_tier == GpuIsolationTier.WHOLE_GPU.value
    assert saffron_whole.mig_profile_hint is None

    saffron_eu = recommend_gpu_isolation(
        TenantRiskProfile("Saffron EU", "regulated_eu_pii", True, True, True, False, 58.0)
    )
    assert saffron_eu.recommended_tier == GpuIsolationTier.DEDICATED_NODE.value
    assert saffron_eu.required_prefix_cache_mode == CacheIsolationMode.DEDICATED_POOL.value

    aldermoor = recommend_gpu_isolation(
        TenantRiskProfile("Aldermoor", "air_gapped_health", True, True, True, True, 69.6)
    )
    assert aldermoor.recommended_tier == GpuIsolationTier.DEDICATED_CLUSTER.value
    assert aldermoor.required_rag_isolation == "dedicated_airgapped_index"


# ---------------------------------------------------------------------------
# 4. Five-axis contention & noisy-neighbour fair-share scheduling
# ---------------------------------------------------------------------------


def test_five_axis_contention_arithmetic() -> None:
    """Verify exact HBM capacity, HBM bandwidth slowdown, prefill HOL, PCIe stall, and NIC utilisation."""
    res = analyze_five_axis_contention(
        active_kv_tokens=205_000,
        kv_capacity_tokens=228_000,
        active_decode_batch=48,
        mean_seq_len_tokens=4_096,
        kv_bytes_per_token=131_072,
        hbm_bw_gb_per_s=2_400.0,
        model_weights_gb=32.0,
        noisy_prefill_tokens=24_000,
        prefill_tok_per_s=22_000.0,
        lora_adapter_mb=256.0,
        concurrent_lora_swaps=4,
        pcie_eff_gb_per_s=48.0,
        concurrent_streams=120,
        stream_tok_per_s=65.0,
        bytes_per_sse_token=180,
        nic_gbps=25.0,
    )
    assert math.isclose(res.hbm_capacity_utilisation_pct, 205_000 / 228_000 * 100.0, abs_tol=0.02)
    assert res.hbm_bw_decode_slowdown_factor > 1.7
    assert res.prefill_hol_block_ms > 1_300.0
    assert math.isclose(res.pcie_lora_swap_stall_ms, (4 * 0.256 / 48.0) * 1000.0, abs_tol=0.02)
    assert 0.0 < res.nic_egress_utilisation_pct < 1.0
    assert res.dominant_bottleneck == "gpu_compute_hol"


def test_jains_fairness_index_invariants() -> None:
    """Equal shares give J=1.0; single monopolist among n gives J=1/n."""
    assert math.isclose(jains_fairness_index([10.0, 10.0, 10.0]), 1.0, abs_tol=1e-9)
    assert math.isclose(jains_fairness_index([100.0, 0.0, 0.0, 0.0]), 0.25, abs_tol=1e-9)
    assert jains_fairness_index([]) == 1.0


def test_noisy_neighbour_token_drr_beats_fifo_and_strict_priority() -> None:
    """Under a massive Tenant C burst, Token-DRR slashes Tenant A & B p95 TTFT vs FIFO,
    prevents Strict Priority's degradation of Standard Tenant B, cuts KV preemptions,
    and raises Jain's SLO fairness above Strict Priority.
    """
    tenants = [
        TenantWorkloadSpec("A", "tenant-critical", 0, 4.5, 0.50, 6.0, 14.0, 1800, 160, 600.0, 0.03),
        TenantWorkloadSpec("B", "tenant-standard", 1, 2.5, 0.30, 4.5, 5.0, 1200, 110, 900.0, 0.04),
        TenantWorkloadSpec("C", "tenant-batch", 2, 0.6, 0.20, 0.5, 5.0, 16000, 260, 3000.0, 0.20),
    ]
    common = dict(
        num_replicas=4,
        replica_kv_capacity_tokens=80_000,
        base_drr_quantum_tokens=3_000.0,
        max_queue_wait_shed_ms=1_500.0,
    )
    fifo = simulate_noisy_neighbour(tenants, SchedulingPolicy.FIFO, **common)
    sp = simulate_noisy_neighbour(tenants, SchedulingPolicy.STRICT_PRIORITY, **common)
    drr = simulate_noisy_neighbour(tenants, SchedulingPolicy.TOKEN_DRR, **common)

    # Token-DRR dramatically reduces interactive & standard tail latency vs FIFO (>10x reduction)
    assert drr.per_tenant["A"].p95_ttft_ms < fifo.per_tenant["A"].p95_ttft_ms / 10.0
    assert drr.per_tenant["B"].p95_ttft_ms < fifo.per_tenant["B"].p95_ttft_ms / 10.0

    # Token-DRR beats Strict Priority on BOTH Tenant A and Tenant B SLO attainment & p95 TTFT
    assert drr.per_tenant["A"].p95_ttft_ms < sp.per_tenant["A"].p95_ttft_ms
    assert drr.per_tenant["A"].slo_attainment_pct > sp.per_tenant["A"].slo_attainment_pct
    assert drr.per_tenant["B"].p95_ttft_ms < sp.per_tenant["B"].p95_ttft_ms
    assert drr.per_tenant["B"].slo_attainment_pct > sp.per_tenant["B"].slo_attainment_pct
    assert drr.jains_fairness_slo > sp.jains_fairness_slo

    # Token-DRR sheds excess low-priority batch overload while shedding 0 critical/standard requests
    assert drr.per_tenant["A"].requests_shed == 0
    assert drr.per_tenant["B"].requests_shed == 0
    assert drr.per_tenant["C"].requests_shed > 0

    # Total KV preemptions cut sharply compared to both FIFO and Strict Priority
    total_preempt_fifo = sum(m.kv_preemptions for m in fifo.per_tenant.values())
    total_preempt_sp = sum(m.kv_preemptions for m in sp.per_tenant.values())
    total_preempt_drr = sum(m.kv_preemptions for m in drr.per_tenant.values())
    assert total_preempt_drr < total_preempt_sp < total_preempt_fifo


def test_prefix_cache_explicit_salt_isolation_and_validation() -> None:
    """Explicit distinct tenant salts prevent cross-tenant hits; invalid configs raise ValueError."""
    eng = PrefixCacheEngine(capacity_blocks=32, block_size_tokens=16, mode=CacheIsolationMode.TENANT_SALTED)
    eng.register_tenant("alpha", salt=b"secret-alpha-key-2027")
    eng.register_tenant("beta", salt=b"secret-beta-key-2027")
    tokens = list(range(100, 164))  # 4 blocks

    out_a1 = eng.submit_prompt("alpha", tokens)
    out_a2 = eng.submit_prompt("alpha", tokens)
    out_b1 = eng.submit_prompt("beta", tokens)

    assert out_a1.hit_blocks == 0
    assert out_a2.hit_blocks == 4 and out_a2.cross_tenant_hit_blocks == 0
    assert out_b1.hit_blocks == 0 and out_b1.cross_tenant_hit_blocks == 0

    with pytest.raises(ValueError):
        PrefixCacheEngine(capacity_blocks=0)
    with pytest.raises(ValueError):
        PrefixCacheEngine(capacity_blocks=16, block_size_tokens=0)
    with pytest.raises(ValueError):
        eng.register_tenant("")


def test_padding_tradeoff_validation_guards() -> None:
    """Invalid hit rates, ceilings, or non-positive bucket sizes raise ValueError."""
    with pytest.raises(ValueError):
        constant_time_padding_overhead(512, 32, cache_hit_rate=1.2, ceiling_tokens=1024)
    with pytest.raises(ValueError):
        constant_time_padding_overhead(512, 32, cache_hit_rate=0.5, ceiling_tokens=256)
    with pytest.raises(ValueError):
        constant_time_padding_overhead(512, 32, cache_hit_rate=0.5, ceiling_tokens=1024, bucket_ms=0.0)


def test_mig_profile_sizing_boundaries() -> None:
    """Verify 1g.10gb, 2g.20gb, 3g.40gb MIG profile hints and fallback to whole_gpu without MIG."""
    r1 = recommend_gpu_isolation(TenantRiskProfile("t1", "external_b2b", True, True, False, False, 7.5, mig_supported=True))
    r2 = recommend_gpu_isolation(TenantRiskProfile("t2", "external_b2b", True, True, False, False, 16.0, mig_supported=True))
    r3 = recommend_gpu_isolation(TenantRiskProfile("t3", "external_b2b", True, True, False, False, 28.0, mig_supported=True))
    r4 = recommend_gpu_isolation(TenantRiskProfile("t4", "external_b2b", True, True, False, False, 16.0, mig_supported=False))

    assert r1.recommended_tier == "mig" and r1.mig_profile_hint == "1g.10gb"
    assert r2.recommended_tier == "mig" and r2.mig_profile_hint == "2g.20gb"
    assert r3.recommended_tier == "mig" and r3.mig_profile_hint == "3g.40gb"
    assert r4.recommended_tier == "whole_gpu" and r4.mig_profile_hint is None


def test_contention_validation_guards() -> None:
    """Zero or negative capacities and replica counts must raise ValueError."""
    with pytest.raises(ValueError):
        analyze_five_axis_contention(active_kv_tokens=100, kv_capacity_tokens=0, active_decode_batch=1, mean_seq_len_tokens=128)
    with pytest.raises(ValueError):
        simulate_noisy_neighbour([], SchedulingPolicy.FIFO, num_replicas=0)


# ---------------------------------------------------------------------------
# 5. End-to-end Lab O CLI & summary.json schema verification
# ---------------------------------------------------------------------------


def test_lab_o_cli_executes_and_writes_valid_schema(tmp_path: Path) -> None:
    """Running labs/ch82/run_ch82.py exits 0 and writes complete deterministic summary.json."""
    script = ROOT / "labs" / "ch82" / "run_ch82.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"

    summary_path = ROOT / "runs" / "ch82" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    required_keys = {
        "unit",
        "title",
        "consolidated_section",
        "lab_id",
        "execution_tier",
        "simulation_tier",
        "engine_profile",
        "analytical_timing_calm",
        "analytical_timing_busy",
        "monte_carlo_attacks",
        "padding_tradeoffs",
        "cache_isolation_audits",
        "dirty_eviction_audit",
        "rag_bm25_idf_leak",
        "gpu_isolation_recommendations",
        "five_axis_contention",
        "noisy_neighbour_scheduling",
    }
    assert required_keys.issubset(data.keys())
    assert data["unit"] == 82
    assert data["consolidated_section"] == "21.1"
    assert len(data["analytical_timing_calm"]) == 6
    assert len(data["gpu_isolation_recommendations"]) == 6
    assert set(data["noisy_neighbour_scheduling"].keys()) == {"fifo", "strict_priority", "token_drr"}
