"""Pytest verification suite for Unit 47 (Long context and KV-cache quantisation).

Covers:
- Long-context prefill FLOPs O(L^2 d) vs O(L) crossover and decimal GB vs binary GiB arithmetic
- Case-ledger numerical continuity (Saffron Gemma 4 31B @ 44.5k and Aldermoor gpt-oss-120b @ 32k)
- Sequence architecture memory & compute scaling (Full GQA, Hybrid, Sink, Sparse, Jamba, Mamba-2)
- CPU NumPy KV-cache quantisation physics (FP8 E4M3 vs E5M2, K-per-channel vs V-per-token)
- RoPE / PI / NTK-aware / YaRN frequency-band invariants & Context Parallelism overlap math
- RULER vs S-NIAH Effective Context Length & Framework 9 KV Risk Card governance gates
- Boundary conditions, invalid-input error paths, and deterministic lab summary.json schema
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.longctx.kvquant import (
    KVRiskCard,
    KVRiskGateThresholds,
    evaluate_kv_risk_card,
    generate_synthetic_kv_tensors,
    quantise_fp8,
    quantise_int_asymmetric_grouped,
    run_kv_quantisation_suite,
)
from shlh.longctx.physics import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    H100_SXM,
    KV_FORMATS,
    MODELS,
    compare_sequence_architectures,
    decode_kv_weight_crossover,
    kv_memory_bytes,
    max_concurrency_in_budget,
    prefill_flops_breakdown,
    ssm_state_bytes,
)
from shlh.longctx.rope_eval import (
    compare_context_parallelism,
    compare_rope_methods,
    evaluate_effective_context_length,
    rope_wavelengths,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Storage arithmetic, GB vs GiB, and case-ledger continuity
# ---------------------------------------------------------------------------


def test_gb_vs_gib_constants() -> None:
    assert BYTES_PER_GB == 1_000_000_000.0
    assert BYTES_PER_GIB == 1_073_741_824.0
    assert math.isclose(BYTES_PER_GIB / BYTES_PER_GB, 1.073741824, rel_tol=1e-9)


def test_saffron_gemma4_44500_matches_ch8_ledger() -> None:
    """Ch8 ledger: Gemma 4 31B at 44,500 tokens = 2.662 GB BF16, 15 concurrent in 41.3 GB."""
    m = MODELS["gemma4_31b_hybrid"]
    bytes_bf16 = kv_memory_bytes(m, seq_len=44_500, kv_format="BF16", batch_size=1)
    assert math.isclose(bytes_bf16 / BYTES_PER_GB, 2.6615808, rel_tol=1e-5)
    conc_bf16 = max_concurrency_in_budget(m, kv_budget_gb=41.3, seq_len=44_500, kv_format="BF16")
    assert conc_bf16.max_concurrent_seqs == 15
    conc_fp8 = max_concurrency_in_budget(m, kv_budget_gb=41.3, seq_len=44_500, kv_format="FP8_E4M3")
    assert conc_fp8.max_concurrent_seqs == 30


def test_aldermoor_gpt_oss_32768_matches_ch8_ledger() -> None:
    """Ch8 ledger: gpt-oss-120b at 32,768 tokens = 1.213 GB BF16, 360 concurrent on 2x TP4."""
    m = MODELS["gpt_oss_120b_hybrid"]
    bytes_bf16 = kv_memory_bytes(m, seq_len=32_768, kv_format="BF16", batch_size=1)
    assert math.isclose(bytes_bf16 / BYTES_PER_GB, 1.212678144, rel_tol=1e-6)
    conc_rep = max_concurrency_in_budget(m, kv_budget_gb=218.4, seq_len=32_768, kv_format="BF16")
    assert conc_rep.max_concurrent_seqs == 180
    assert 2 * conc_rep.max_concurrent_seqs == 360


def test_kv_format_effective_bits_include_metadata() -> None:
    assert KV_FORMATS["BF16"].effective_bits_per_element == 16.0
    assert math.isclose(KV_FORMATS["FP8_E4M3"].effective_bits_per_element, 8.25)
    assert math.isclose(KV_FORMATS["INT4_KIVI_G32"].effective_bits_per_element, 5.0)
    assert math.isclose(KV_FORMATS["INT4_KIVI_G64"].effective_bits_per_element, 4.5)


# ---------------------------------------------------------------------------
# 2. Prefill FLOPs quadratic crossover & decode KV/weight crossover
# ---------------------------------------------------------------------------


def test_dense_full_attention_prefill_crossover_exact() -> None:
    m = MODELS["llama_70b_full"]
    pf_128k = prefill_flops_breakdown(m, seq_len=131_072, hw=H100_SXM)
    expected_l_star = (m.active_params_b * 1e9) / (m.n_full_layers * m.d_q)
    assert pf_128k.crossover_tokens is not None
    assert math.isclose(pf_128k.crossover_tokens, expected_l_star, rel_tol=1e-9)
    # At 128k > 107.7k, attention share must exceed 50%
    assert pf_128k.attention_share > 0.50
    # At 1M tokens, attention must dominate (> 90%)
    pf_1m = prefill_flops_breakdown(m, seq_len=1_048_576, hw=H100_SXM)
    assert pf_1m.attention_share > 0.90


def test_hybrid_local_global_delays_prefill_crossover() -> None:
    pf_full = prefill_flops_breakdown(MODELS["llama_70b_full"], seq_len=131_072)
    pf_hyb = prefill_flops_breakdown(MODELS["gemma4_31b_hybrid"], seq_len=131_072)
    assert pf_hyb.crossover_tokens is not None and pf_full.crossover_tokens is not None
    assert pf_hyb.crossover_tokens > 5.0 * pf_full.crossover_tokens
    assert pf_hyb.attention_share < 0.25


def test_decode_kv_weight_crossover_shifts_with_kv_quantisation() -> None:
    m = MODELS["llama_70b_full"]
    bf16 = decode_kv_weight_crossover(m, hw=H100_SXM, kv_format="BF16", batch_size=16)
    fp8 = decode_kv_weight_crossover(m, hw=H100_SXM, kv_format="FP8_E4M3", batch_size=16)
    int4 = decode_kv_weight_crossover(m, hw=H100_SXM, kv_format="INT4_KIVI_G32", batch_size=16)
    assert bf16.crossover_tokens is not None and fp8.crossover_tokens is not None and int4.crossover_tokens is not None
    assert bf16.crossover_tokens < fp8.crossover_tokens < int4.crossover_tokens
    assert bf16.decode_tok_s_at_128k < fp8.decode_tok_s_at_128k < int4.decode_tok_s_at_128k


def test_ssm_and_streaming_sink_constant_memory_invariance() -> None:
    mamba = MODELS["mamba2_70b_pure"]
    sink = MODELS["streaming_70b_sink"]
    assert ssm_state_bytes(mamba, batch_size=1) > 0
    # Memory identical at 32k, 128k, 1M for pure SSM and StreamingLLM
    assert kv_memory_bytes(mamba, 32_768) == kv_memory_bytes(mamba, 1_048_576)
    assert kv_memory_bytes(sink, 32_768) == kv_memory_bytes(sink, 1_048_576)
    # Full attention grows exactly 32x from 32k to 1M
    full = MODELS["llama_70b_full"]
    assert math.isclose(
        kv_memory_bytes(full, 1_048_576) / kv_memory_bytes(full, 32_768), 32.0, rel_tol=1e-9
    )


def test_architecture_comparator_covers_all_families() -> None:
    rows = compare_sequence_architectures()
    families = {r.family for r in rows}
    assert families == {
        "full_gqa",
        "hybrid_sliding",
        "streaming_sink",
        "sparse_nsa",
        "hybrid_ssm",
        "pure_ssm",
    }
    assert len(rows) == 18  # 6 architectures x 3 lengths


# ---------------------------------------------------------------------------
# 3. CPU NumPy KV-cache quantisation physics
# ---------------------------------------------------------------------------


def test_kv_quant_fp8_e4m3_beats_e5m2_under_per_head_scaling() -> None:
    results = {r.scheme: r for r in run_kv_quantisation_suite(seed=20261203)}
    e4m3 = results["FP8_E4M3_per_head"]
    e5m2 = results["FP8_E5M2_per_head"]
    assert e4m3.attn_out_rel_l2 < e5m2.attn_out_rel_l2 * 0.5
    assert e4m3.attn_prob_kl_nats < e5m2.attn_prob_kl_nats * 0.5
    assert e4m3.attn_out_cosine_sim > e5m2.attn_out_cosine_sim


def test_kv_quant_kivi_asymmetry_beats_naive_and_wrong_axis() -> None:
    results = {r.scheme: r for r in run_kv_quantisation_suite(seed=20261203)}
    kivi = results["INT4_KIVI_K_ch_V_tok"]
    naive = results["INT4_naive_per_token"]
    wrong = results["INT4_wrong_K_tok_V_ch"]

    # K per-channel beats K per-token strictly
    assert kivi.k_rel_l2 < naive.k_rel_l2 * 0.75
    # V per-token beats V per-channel strictly
    assert kivi.v_rel_l2 < wrong.v_rel_l2 * 0.75
    # Combined attention fidelity: KIVI beats both naive and wrong-axis
    assert kivi.attn_out_rel_l2 < naive.attn_out_rel_l2 < wrong.attn_out_rel_l2
    assert kivi.attn_out_cosine_sim > naive.attn_out_cosine_sim > wrong.attn_out_cosine_sim
    assert kivi.attn_prob_kl_nats < naive.attn_prob_kl_nats * 0.4


def test_kv_quant_int8_asymmetry_improves_key_fidelity() -> None:
    results = {r.scheme: r for r in run_kv_quantisation_suite(seed=20261203)}
    sym = results["INT8_per_token_KV"]
    asym = results["INT8_K_ch_V_tok"]
    assert asym.k_rel_l2 < sym.k_rel_l2 * 0.5
    assert asym.attn_prob_kl_nats < sym.attn_prob_kl_nats * 0.25


def test_synthetic_kv_tensors_deterministic_and_needle_sharp() -> None:
    Q1, K1, V1, pos1 = generate_synthetic_kv_tensors(seed=42)
    Q2, K2, V2, pos2 = generate_synthetic_kv_tensors(seed=42)
    assert pos1 == pos2
    assert np.array_equal(Q1, Q2) and np.array_equal(K1, K2) and np.array_equal(V1, V2)
    results = {r.scheme: r for r in run_kv_quantisation_suite(seed=20261203)}
    assert results["BF16_ref"].needle_mass_ref > 0.50


# ---------------------------------------------------------------------------
# 4. RoPE / PI / NTK-aware / YaRN and Context Parallelism
# ---------------------------------------------------------------------------


def test_rope_wavelengths_monotonically_increasing() -> None:
    omega, lam = rope_wavelengths(head_dim=128, theta=500_000.0)
    assert len(omega) == 64
    assert np.all(np.diff(omega) < 0)
    assert np.all(np.diff(lam) > 0)
    assert math.isclose(lam[0], 2.0 * math.pi, rel_tol=1e-9)


def test_rope_methods_invariants_8k_to_128k() -> None:
    rows = {r.method: r for r in compare_rope_methods(128, 500_000.0, 8_192, 131_072)}
    ext = rows["Extrapolation (none)"]
    pi = rows["Position Interpolation (PI)"]
    ntk = rows["NTK-aware Scaling"]
    yarn = rows["YaRN (Frequency-Band + Temp)"]

    # PI compresses local phase by exact 1/16 = 0.0625; YaRN keeps it 1.0
    assert math.isclose(pi.local_phase_compression_ratio, 1.0 / 16.0, rel_tol=1e-9)
    assert math.isclose(yarn.local_phase_compression_ratio, 1.0, rel_tol=1e-9)
    # Extrapolation has large OOD low-freq fraction; PI and YaRN eliminate it
    assert ext.ood_low_freq_fraction > 0.40
    assert pi.ood_low_freq_fraction == 0.0
    assert yarn.ood_low_freq_fraction == 0.0
    # YaRN partition sums cleanly to n_freq_pairs
    assert yarn.n_high_freq_untouched + yarn.n_blended_ramp + yarn.n_low_freq_interpolated == 64
    # YaRN temperature formula: 0.1 * ln(16) + 1
    assert math.isclose(yarn.attn_temp_scale, 0.1 * math.log(16.0) + 1.0, rel_tol=1e-9)
    # NTK effective theta > base_theta
    assert ntk.effective_theta is not None and ntk.effective_theta > 500_000.0


def test_context_parallelism_ring_vs_ulysses_limits() -> None:
    cp4 = compare_context_parallelism(seq_len=131_072, cp_degree=4, n_kv_heads=8)
    assert cp4.ulysses_supported_without_kv_dup is True
    assert cp4.ring_comm_hidden is True
    assert cp4.ring_overlap_ratio > 10.0

    cp16 = compare_context_parallelism(
        seq_len=1_048_576,
        cp_degree=16,
        n_kv_heads=8,
        interconnect_bw_gb_s=50.0,
    )
    assert cp16.ulysses_supported_without_kv_dup is False
    assert "Ring Attention" in cp16.recommended_strategy


# ---------------------------------------------------------------------------
# 5. RULER vs NIAH and Framework 9 KV Risk Cards
# ---------------------------------------------------------------------------


def test_ruler_exposes_niah_blindspot() -> None:
    profiles = {p.config_name: p for p in evaluate_effective_context_length(85.0)}
    fp8 = profiles["FP8_E4M3_KV + YaRN"]
    naive = profiles["INT4_Naive_PerToken_KV"]
    assert fp8.effective_ctx_tokens == 131_072
    assert naive.effective_ctx_tokens < 32_768
    # Naive INT4 still scores > 90% on S-NIAH while collapsing on RULER composite!
    assert naive.s_niah_at_128k > 90.0
    assert naive.ruler_composite_at_128k < 65.0
    assert naive.niah_blindspot_gap_pp > 25.0


def test_kv_risk_card_promotes_fp8_and_blocks_naive_int4() -> None:
    good = KVRiskCard(
        card_id="TEST-GOOD",
        organisation="TestCo",
        workload="audit",
        model_name="Gemma 4 31B",
        kv_format="FP8_E4M3",
        context_tokens=131_072,
        concurrency_bf16=6,
        concurrency_candidate=12,
        attn_kl_nats=0.0005,
        s_niah_pct=99.1,
        ruler_composite_bf16_pct=92.4,
        ruler_composite_cand_pct=92.0,
        contradiction_bf16_pct=90.5,
        contradiction_cand_pct=90.2,
        monthly_requests=600,
        cost_per_error_usd=400.0,
        gpu_savings_usd_mo=4008.0,
        calibration_sha256="abcdef0123456789abcdef",
    )
    v_good = evaluate_kv_risk_card(good)
    assert v_good.verdict == "PROMOTE"
    assert v_good.net_monthly_value_usd > 0

    bad = KVRiskCard(
        card_id="TEST-BAD",
        organisation="TestCo",
        workload="audit",
        model_name="Gemma 4 31B",
        kv_format="INT4_naive",
        context_tokens=131_072,
        concurrency_bf16=6,
        concurrency_candidate=21,
        attn_kl_nats=0.025,
        s_niah_pct=93.0,
        ruler_composite_bf16_pct=92.4,
        ruler_composite_cand_pct=71.2,
        contradiction_bf16_pct=90.5,
        contradiction_cand_pct=68.0,
        monthly_requests=600,
        cost_per_error_usd=400.0,
        gpu_savings_usd_mo=4008.0,
        calibration_sha256="abcdef0123456789abcdef",
    )
    v_bad = evaluate_kv_risk_card(bad)
    assert v_bad.verdict == "BLOCK"
    assert len(v_bad.failed_gates) >= 3
    assert v_bad.net_monthly_value_usd < 0


# ---------------------------------------------------------------------------
# 6. Boundary conditions & invalid input guards
# ---------------------------------------------------------------------------


def test_invalid_inputs_raise_clean_errors() -> None:
    with pytest.raises(ValueError):
        kv_memory_bytes(MODELS["llama_70b_full"], seq_len=-1)
    with pytest.raises(KeyError):
        kv_memory_bytes(MODELS["llama_70b_full"], seq_len=1024, kv_format="INT3_MYSTERY")
    with pytest.raises(ValueError):
        prefill_flops_breakdown(MODELS["llama_70b_full"], seq_len=0)
    with pytest.raises(ValueError):
        rope_wavelengths(head_dim=127)
    with pytest.raises(ValueError):
        compare_rope_methods(train_ctx=32_768, target_ctx=8_192)
    with pytest.raises(ValueError):
        compare_context_parallelism(seq_len=1000, cp_degree=3)
    with pytest.raises(ValueError):
        quantise_fp8(np.zeros((1, 4, 8)), exp_bits=3, mant_bits=4)
    with pytest.raises(ValueError):
        quantise_int_asymmetric_grouped(np.zeros((1, 8, 128)), bits=1, axis="per_token")


def test_missing_calibration_hash_blocked_by_risk_card() -> None:
    card = KVRiskCard(
        card_id="NO-HASH",
        organisation="TestCo",
        workload="audit",
        model_name="M",
        kv_format="FP8_E4M3",
        context_tokens=32_768,
        concurrency_bf16=10,
        concurrency_candidate=20,
        attn_kl_nats=0.001,
        s_niah_pct=99.0,
        ruler_composite_bf16_pct=95.0,
        ruler_composite_cand_pct=94.9,
        contradiction_bf16_pct=95.0,
        contradiction_cand_pct=94.9,
        monthly_requests=100,
        cost_per_error_usd=10.0,
        gpu_savings_usd_mo=1000.0,
        calibration_sha256="short",
    )
    with pytest.raises(ValueError):
        evaluate_kv_risk_card(card, KVRiskGateThresholds())


# ---------------------------------------------------------------------------
# 7. End-to-end Lab Runner CLI & deterministic summary.json verification
# ---------------------------------------------------------------------------


def test_lab_runner_cli_executes_and_writes_valid_schema() -> None:
    script = CODE_ROOT / "labs" / "ch47" / "run_ch47.py"
    res = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    summary_path = CODE_ROOT / "runs" / "ch47" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 47
    assert "section_a_prefill_and_concurrency" in data
    assert "section_b_architecture_comparator" in data
    assert "section_c_kv_quantisation_benchmark" in data
    assert "section_d_rope_and_cp" in data
    assert "section_e_ruler_and_risk_cards" in data


def test_summary_json_risk_card_verdicts_match_case_decisions() -> None:
    summary_path = CODE_ROOT / "runs" / "ch47" / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    verdicts = {
        item["card"]["card_id"]: item["verdict"]["verdict"]
        for item in data["section_e_ruler_and_risk_cards"]["kv_risk_cards"]
    }
    assert verdicts["QRC-KV-SL-EU44K-FP8"] == "PROMOTE"
    assert verdicts["QRC-KV-SL-AUDIT128K-FP8"] == "PROMOTE"
    assert verdicts["QRC-KV-SL-AUDIT128K-INT4NAIVE"] == "BLOCK"
    assert verdicts["QRC-KV-SL-AUDIT128K-KIVI"] == "BLOCK"
    assert verdicts["QRC-KV-ALD-CLIN32K-FP8"] == "PROMOTE"


def test_summary_json_is_deterministic_across_runs() -> None:
    script = CODE_ROOT / "labs" / "ch47" / "run_ch47.py"
    summary_path = CODE_ROOT / "runs" / "ch47" / "summary.json"
    first = summary_path.read_text(encoding="utf-8")
    subprocess.run([sys.executable, str(script)], cwd=str(CODE_ROOT), check=True, capture_output=True)
    second = summary_path.read_text(encoding="utf-8")
    assert first == second


def test_zero_batch_and_zero_seq_kv_bytes_return_zero() -> None:
    m = MODELS["gemma4_31b_hybrid"]
    assert kv_memory_bytes(m, seq_len=0, batch_size=4) == 0.0
    assert kv_memory_bytes(m, seq_len=32_768, batch_size=0) == 0.0
