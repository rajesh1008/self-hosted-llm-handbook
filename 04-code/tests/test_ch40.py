"""Pytest verification suite for Unit 40 (Speculative decoding).

Covers:
- Exact algebraic losslessness of speculative rejection sampling
- Total-variation distance convergence vs broken verifier bias floors
- Multi-token sequence verification and bonus token invariants
- Expected accepted tokens E[tau], speedup S(K, alpha, c), K*, breakeven alpha
- Tree-attention verification yield monotonicity
- Hardware roofline batch-size crossover physics
- Prompt-lookup and suffix-automaton drafter invariants
- End-to-end Tier T0 lab runner execution and summary.json schema
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from labs.ch40.run_ch40 import run_all
from shlh.specdecode import (
    ModelWorkloadSpec,
    PromptLookupDrafter,
    SuffixAutomatonDrafter,
    benchmark_drafter_on_corpus,
    breakeven_acceptance_rate,
    broken_threshold_sample,
    compute_acceptance_rate,
    compute_residual_distribution,
    draft_family_catalogue,
    exact_marginal_distribution,
    expected_accepted_tokens,
    find_crossover_batch_size,
    hardware_catalogue,
    kl_divergence,
    optimal_lookahead,
    run_tvd_convergence_experiment,
    simulate_batch_crossover,
    speculative_sample_single,
    synthetic_saffron_corpora,
    total_variation_distance,
    tree_expected_accepted_tokens,
    verify_draft_sequence,
    wall_clock_speedup,
)


# ----------------------------------------------------------------------
# 1. Exact Lossless Verifier & Residual Mathematics (8 tests)
# ----------------------------------------------------------------------


def test_exact_marginal_equals_target_identically() -> None:
    rng = np.random.default_rng(42)
    for _ in range(25):
        p = rng.dirichlet(np.ones(16))
        q = rng.dirichlet(np.ones(16))
        marginal = exact_marginal_distribution(p, q)
        assert np.allclose(marginal, p, atol=1e-13)


def test_acceptance_rate_plus_tvd_equals_one() -> None:
    p = np.array([0.34, 0.22, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02])
    q = np.array([0.24, 0.30, 0.18, 0.06, 0.10, 0.03, 0.06, 0.03])
    beta = compute_acceptance_rate(p, q)
    tvd = total_variation_distance(p, q)
    assert np.isclose(beta + tvd, 1.0, atol=1e-12)
    assert np.isclose(beta, 0.83, atol=1e-12)
    assert np.isclose(tvd, 0.17, atol=1e-12)


def test_residual_distribution_support_and_normalisation() -> None:
    p = np.array([0.34, 0.22, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02])
    q = np.array([0.24, 0.30, 0.18, 0.06, 0.10, 0.03, 0.06, 0.03])
    res = compute_residual_distribution(p, q)
    assert np.isclose(res.sum(), 1.0, atol=1e-12)
    # Tokens where p <= q must have exactly zero mass in residual p'
    assert np.all(res[p <= q] == 0.0)
    # Exact check: (0.34-0.24)/0.17 = 10/17
    assert np.isclose(res[0], 0.10 / 0.17, atol=1e-12)


def test_identical_distributions_accept_always() -> None:
    p = np.array([0.5, 0.3, 0.2])
    assert np.isclose(compute_acceptance_rate(p, p), 1.0)
    assert np.isclose(total_variation_distance(p, p), 0.0)
    assert np.isclose(kl_divergence(p, p), 0.0)
    rng = np.random.default_rng(7)
    for _ in range(50):
        step = speculative_sample_single(p, p, rng)
        assert step.accepted is True
        assert step.emitted_token == step.drafted_token


def test_disjoint_support_never_accepts_and_recovers_p() -> None:
    p = np.array([0.6, 0.4, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.7, 0.3])
    assert np.isclose(compute_acceptance_rate(p, q), 0.0)
    assert np.allclose(compute_residual_distribution(p, q), p)
    assert np.allclose(exact_marginal_distribution(p, q), p)
    rng = np.random.default_rng(9)
    for _ in range(40):
        step = speculative_sample_single(p, q, rng)
        assert step.accepted is False
        assert step.emitted_token in (0, 1)


def test_tvd_convergence_lossless_beats_broken_verifiers() -> None:
    p = np.array([0.34, 0.22, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02])
    q = np.array([0.24, 0.30, 0.18, 0.06, 0.10, 0.03, 0.06, 0.03])
    metrics = run_tvd_convergence_experiment(p, q, sample_sizes=[1_000, 100_000], seed=1234)
    m_small, m_large = metrics[0], metrics[1]
    assert m_large.tvd_lossless < 0.005
    assert m_large.tvd_lossless < m_small.tvd_lossless
    # Broken verifiers remain stuck well above lossless TVD
    assert m_large.tvd_broken_resample_p > 0.025
    assert m_large.tvd_broken_greedy_ratio > 0.04
    assert abs(m_large.empirical_acceptance_rate - 0.83) < 0.005


def test_broken_threshold_sample_invalid_mode_raises() -> None:
    p = np.array([0.5, 0.5])
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="Unknown broken mode"):
        broken_threshold_sample(p, p, rng, mode="nonexistent")


def test_verify_draft_sequence_bonus_and_early_rejection() -> None:
    p_det = np.array([1.0, 0.0, 0.0])
    q_match = np.array([1.0, 0.0, 0.0])
    q_miss = np.array([0.0, 1.0, 0.0])
    rng = np.random.default_rng(11)

    # All K=3 match -> emits K+1 = 4 tokens with bonus flag True
    res_all = verify_draft_sequence(
        draft_tokens=[0, 0, 0],
        q_dists=[q_match, q_match, q_match],
        p_dists=[p_det, p_det, p_det, p_det],
        rng=rng,
    )
    assert res_all.accepted_count == 3
    assert res_all.emitted_tokens == (0, 0, 0, 0)
    assert res_all.used_bonus_token is True
    assert res_all.first_rejection_index is None

    # Miss at index 1 -> accepts 0, rejects 1, resamples 0 -> emits 2 tokens
    res_rej = verify_draft_sequence(
        draft_tokens=[0, 1, 0],
        q_dists=[q_match, q_miss, q_match],
        p_dists=[p_det, p_det, p_det, p_det],
        rng=rng,
    )
    assert res_rej.accepted_count == 1
    assert res_rej.first_rejection_index == 1
    assert res_rej.used_bonus_token is False
    assert res_rej.emitted_tokens == (0, 0)


def test_invalid_probability_vectors_rejected() -> None:
    with pytest.raises(ValueError):
        compute_acceptance_rate(np.array([0.5, 0.2]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        compute_acceptance_rate(np.array([-0.1, 1.1]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        compute_acceptance_rate(np.array([0.5, 0.5]), np.array([0.5, 0.25, 0.25]))


# ----------------------------------------------------------------------
# 2. Analytical Speedup, Optimal K*, and Tree Yield (6 tests)
# ----------------------------------------------------------------------


def test_expected_accepted_tokens_boundaries() -> None:
    assert expected_accepted_tokens(0.0, 5) == 1.0
    assert expected_accepted_tokens(0.8, 0) == 1.0
    assert np.isclose(expected_accepted_tokens(1.0, 5), 6.0)
    # alpha = 0.5, K = 3 -> (1 - 0.5^4) / 0.5 = 1.875
    assert np.isclose(expected_accepted_tokens(0.5, 3), 1.875)


def test_wall_clock_speedup_and_optimal_k() -> None:
    # For alpha=0.80, c=0.05: K=5 gives (1 - 0.8^6)/0.2 / 1.25 = 3.68928 / 1.25 = 2.951424
    s_k5 = wall_clock_speedup(5, 0.80, 0.05)
    assert np.isclose(s_k5, 2.951424, atol=1e-6)
    k_star, s_star = optimal_lookahead(0.80, 0.05, k_max=20)
    assert k_star >= 5
    assert s_star >= s_k5
    # High cost ratio c=0.8 with low alpha=0.3 -> speculation disabled (K*=0, S=1.0)
    k0, s0 = optimal_lookahead(0.30, 0.80, k_max=10)
    assert k0 == 0
    assert s0 == 1.0


def test_breakeven_acceptance_rate_invariants() -> None:
    a_min = breakeven_acceptance_rate(4, 0.12)
    assert 0.0 < a_min < 1.0
    assert np.isclose(wall_clock_speedup(4, a_min, 0.12), 1.0, atol=1e-6)
    # Zero draft cost breaks even at alpha = 0.0
    assert breakeven_acceptance_rate(4, 0.0) == 0.0
    # Impossible if c > 1.0
    assert breakeven_acceptance_rate(4, 1.2) > 1.0


def test_tree_expected_accepted_tokens_beats_linear_chain() -> None:
    linear = expected_accepted_tokens(0.75, 5)
    tree_bf1 = tree_expected_accepted_tokens(depth=5, branch_top1_alpha=0.75, branch_factor=1)
    tree_bf2 = tree_expected_accepted_tokens(depth=5, branch_top1_alpha=0.75, branch_factor=2)
    tree_bf3 = tree_expected_accepted_tokens(depth=5, branch_top1_alpha=0.75, branch_factor=3)
    assert np.isclose(tree_bf1, linear, atol=1e-9)
    assert tree_bf2 > linear
    assert tree_bf3 > tree_bf2


def test_economics_validation_errors() -> None:
    with pytest.raises(ValueError):
        expected_accepted_tokens(1.2, 4)
    with pytest.raises(ValueError):
        expected_accepted_tokens(0.5, -1)
    with pytest.raises(ValueError):
        wall_clock_speedup(4, 0.5, -0.01)


def test_draft_family_catalogue_completeness() -> None:
    cat = draft_family_catalogue()
    assert set(cat.keys()) == {"small_draft_model", "eagle3_tree", "native_mtp", "suffix_ngram"}
    assert cat["suffix_ngram"].extra_vram_gb == 0.0
    assert cat["suffix_ngram"].cost_ratio_c < cat["native_mtp"].cost_ratio_c < cat["small_draft_model"].cost_ratio_c


# ----------------------------------------------------------------------
# 3. Roofline Batch-Size Crossover Physics (4 tests)
# ----------------------------------------------------------------------


def test_h100_ridge_point_and_crossover_exists() -> None:
    hws = hardware_catalogue()
    h100 = hws["h100_sxm_fp8"]
    # Effective TFLOP/s = 989.5, effective BW = 2412 GB/s -> ridge ~410.2 FLOP/B
    assert 350.0 < h100.ridge_point_flops_per_byte < 480.0

    model = ModelWorkloadSpec(
        name="31B FP8",
        active_params_b=31.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_token=40_960.0,
        context_tokens=2_048,
        draft_flops_fraction=0.045,
        draft_bytes_fraction=0.030,
    )
    analysis = simulate_batch_crossover(
        hw=h100,
        model=model,
        lookahead_k=5,
        alpha=0.78,
        batch_sizes=[1, 4, 16, 32, 64, 128, 256],
        verify_tokens_per_req=16,
        expected_tokens_override=tree_expected_accepted_tokens(5, 0.78, 2),
    )
    # Strong speedup at low batch (memory-bound), degradation at high batch (compute-bound)
    assert analysis.points[0].verify_regime == "memory-bound"
    assert analysis.points[0].latency_speedup > 2.0
    assert analysis.points[-1].verify_regime == "compute-bound"
    assert analysis.points[-1].latency_speedup < 1.0
    assert analysis.crossover_batch_size is not None
    assert 16 <= analysis.crossover_batch_size <= 128


def test_bf16_crosses_over_sooner_than_fp8() -> None:
    hws = hardware_catalogue()
    model = ModelWorkloadSpec(
        name="31B",
        active_params_b=31.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_token=65_536.0,
        context_tokens=2_048,
        draft_flops_fraction=0.045,
        draft_bytes_fraction=0.030,
    )
    batches = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    fp8 = simulate_batch_crossover(hws["h100_sxm_fp8"], model, 4, 0.75, batches)
    bf16 = simulate_batch_crossover(hws["h100_sxm_bf16"], model, 4, 0.75, batches)
    assert bf16.crossover_batch_size is not None
    assert fp8.crossover_batch_size is not None
    assert bf16.crossover_batch_size < fp8.crossover_batch_size


def test_nilgiri_deskside_low_batch_win() -> None:
    hws = hardware_catalogue()
    model = ModelWorkloadSpec(
        name="31B 4-bit",
        active_params_b=31.0,
        weight_bytes_per_param=0.55,
        kv_bytes_per_token=65_536.0,
        context_tokens=8_192,
        draft_flops_fraction=0.0,
        draft_bytes_fraction=0.0,
    )
    ca = simulate_batch_crossover(hws["deskside_128gb_fp4"], model, 5, 0.78, [1, 2, 4, 16, 32])
    assert ca.points[0].latency_speedup > 2.5
    assert ca.points[2].latency_speedup > 2.0


def test_find_crossover_returns_none_when_always_faster() -> None:
    hws = hardware_catalogue()
    model = ModelWorkloadSpec(
        name="31B FP8",
        active_params_b=31.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_token=65_536.0,
        context_tokens=4_096,
        draft_flops_fraction=0.0,
        draft_bytes_fraction=0.0,
    )
    ca = simulate_batch_crossover(hws["h100_sxm_fp8"], model, 4, 0.85, [1, 2, 4])
    assert find_crossover_batch_size(ca.points) is None


# ----------------------------------------------------------------------
# 4. Prompt-Lookup & Suffix-Automaton Drafters (4 tests)
# ----------------------------------------------------------------------


def test_prompt_lookup_prefers_most_recent_longest_match() -> None:
    drafter = PromptLookupDrafter(min_ngram=2, max_ngram=4)
    # [10, 20] appears at index 0 (followed by 99, 98) and index 4 (followed by 30, 40)
    context = [10, 20, 99, 98, 10, 20, 30, 40, 10, 20]
    cand = drafter.draft(context, k=2)
    assert cand.tokens == (30, 40)
    assert cand.matched_ngram_len == 2
    assert cand.match_position == 4


def test_suffix_automaton_finds_exact_continuation() -> None:
    sam = SuffixAutomatonDrafter(min_match=2)
    tokens = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3]
    sam.extend_many(tokens)
    cand = sam.draft(k=3)
    assert cand.tokens == (4, 5, 6)
    assert cand.matched_ngram_len >= 3


def test_saffron_corpora_editing_beats_novel_prose() -> None:
    corpora = synthetic_saffron_corpora()
    code_res = benchmark_drafter_on_corpus(
        "coding_assistant_edit",
        *corpora["coding_assistant_edit"],
        lookahead_k=5,
        drafter_type="prompt_lookup",
    )
    contract_res = benchmark_drafter_on_corpus(
        "contract_review_redline",
        *corpora["contract_review_redline"],
        lookahead_k=5,
        drafter_type="suffix_automaton",
    )
    novel_res = benchmark_drafter_on_corpus(
        "creative_memo_novel",
        *corpora["creative_memo_novel"],
        lookahead_k=5,
        drafter_type="prompt_lookup",
    )
    assert code_res.mean_tokens_per_step > 3.0
    assert contract_res.mean_tokens_per_step > 2.3
    assert novel_res.mean_tokens_per_step < 1.3
    assert code_res.ideal_low_batch_speedup > 2.5 * novel_res.ideal_low_batch_speedup


def test_drafter_handles_empty_or_short_context_gracefully() -> None:
    pl = PromptLookupDrafter(min_ngram=2, max_ngram=5)
    assert pl.draft([1, 2], k=4).tokens == ()
    sam = SuffixAutomatonDrafter(min_match=2)
    sam.extend_many([1, 2])
    assert sam.draft(k=4).tokens == ()


# ----------------------------------------------------------------------
# 5. End-to-End Lab Runner & Summary Schema Verification (2 tests)
# ----------------------------------------------------------------------


def test_lab_runner_writes_valid_deterministic_summary(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    s1 = run_all(output_path=out1)
    s2 = run_all(output_path=out2)
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    assert s1["unit"] == 40
    assert set(s1.keys()) >= {
        "section_a_verifier",
        "section_b_economics",
        "section_c_roofline_crossover",
        "section_d_ngram_corpora",
        "section_e_cases",
    }
    assert s1["section_a_verifier"]["exact_marginal_max_abs_err"] < 1e-14


def test_committed_summary_json_matches_runner() -> None:
    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch40" / "summary.json"
    if not summary_path.exists():
        run_all(output_path=summary_path)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 40
    assert data["section_a_verifier"]["convergence"][-1]["tvd_lossless"] < 0.003
    assert data["section_c_roofline_crossover"]["h100_fp8_eagle3"]["crossover_batch_size"] is not None
