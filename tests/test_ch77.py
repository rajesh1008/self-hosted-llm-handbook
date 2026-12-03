"""Rigorous pytest suite for Original Unit 77 (shlh/k8scontrol & Lab N)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch77.run_ch77 import run_lab
from shlh.k8scontrol import (
    COGNITIVE_LOAD_COEFFS,
    CRITERIA_KEYS,
    GIB_TO_GB,
    FleetEconomics,
    HardGates,
    build_case_profiles,
    build_control_plane_catalogue,
    check_hard_gates,
    compute_oat_thresholds,
    compute_weighted_score,
    estimate_exit_cost,
    estimate_three_year_tco,
    evaluate_control_planes,
    generate_adr,
    normalise_weights,
    run_portability_sensitivity_grid,
    run_weight_perturbation,
)


def test_catalogue_contains_all_six_control_planes_with_valid_scores() -> None:
    cat = build_control_plane_catalogue()
    expected = {
        "raw_k8s_lws",
        "llmd_gaie",
        "kserve",
        "ray_serve_llm",
        "nvidia_dynamo",
        "vendor_managed",
    }
    assert set(cat.keys()) == expected
    for spec in cat.values():
        assert set(spec.scores.keys()) == set(CRITERIA_KEYS)
        for v in spec.scores.values():
            assert 0.0 <= v <= 10.0


def test_binary_gib_to_decimal_gb_conversion_exact() -> None:
    cat = build_control_plane_catalogue()
    llmd = cat["llmd_gaie"]
    assert math.isclose(GIB_TO_GB, 1_073_741_824 / 1_000_000_000, rel_tol=1e-12)
    assert math.isclose(llmd.control_plane_ram_gb(), llmd.control_plane_ram_gib * GIB_TO_GB, rel_tol=1e-12)
    assert llmd.control_plane_ram_gb() > llmd.control_plane_ram_gib


def test_cognitive_load_formula_closed_form_and_monotonicity() -> None:
    cat = build_control_plane_catalogue()
    spec = cat["llmd_gaie"]
    c = COGNITIVE_LOAD_COEFFS
    expected_16 = (
        c["f_base"]
        + c["f_crd"] * spec.crd_count
        + c["f_comp"] * spec.control_plane_components
        + c["f_skew"] * spec.upgrade_skew_coupling
        + c["f_gpu"] * math.log2(16)
    )
    assert math.isclose(spec.cognitive_load_fte(16), expected_16, rel_tol=1e-12)
    # Monotonic in GPU count for K >= 2
    assert spec.cognitive_load_fte(128) > spec.cognitive_load_fte(16) > spec.cognitive_load_fte(4)
    # K=1 clamps log2(max(2, K)) to 1.0
    assert math.isclose(spec.cognitive_load_fte(1), spec.cognitive_load_fte(2), rel_tol=1e-12)


def test_cognitive_load_rejects_nonpositive_gpu_count() -> None:
    spec = build_control_plane_catalogue()["raw_k8s_lws"]
    with pytest.raises(ValueError, match="gpu_count"):
        spec.cognitive_load_fte(0)


def test_scale_to_zero_total_latency_components() -> None:
    cat = build_control_plane_catalogue()
    kserve = cat["kserve"]
    ray = cat["ray_serve_llm"]
    # 30.7 GB / 4.5 GB/s + 12.2 s = 19.0222... s + cp overhead
    expected_kserve = 2.2 + (30.7 / 4.5) + 12.2
    assert math.isclose(kserve.scale_to_zero_total_s(), expected_kserve, rel_tol=1e-12)
    assert kserve.scale_to_zero_total_s() < ray.scale_to_zero_total_s()
    with pytest.raises(ValueError):
        kserve.scale_to_zero_total_s(model_weights_gb_dec=0.0)


def test_normalise_weights_validation_and_simplex() -> None:
    raw = {k: 2.0 for k in CRITERIA_KEYS}
    norm = normalise_weights(raw)
    assert math.isclose(sum(norm.values()), 1.0, rel_tol=1e-12)
    assert all(math.isclose(v, 1.0 / len(CRITERIA_KEYS), rel_tol=1e-12) for v in norm.values())

    with pytest.raises(ValueError, match="Missing"):
        normalise_weights({"prefix_kv_routing": 1.0})
    with pytest.raises(ValueError, match="Unknown"):
        bad = dict(raw)
        bad["nonexistent"] = 1.0
        normalise_weights(bad)
    with pytest.raises(ValueError, match="non-negative"):
        neg = dict(raw)
        neg["scale_to_zero"] = -0.1
        normalise_weights(neg)
    with pytest.raises(ValueError, match="positive"):
        normalise_weights({k: 0.0 for k in CRITERIA_KEYS})


def test_hard_gates_disqualify_vendor_nim_for_osi_and_airgap() -> None:
    cat = build_control_plane_catalogue()
    gates = HardGates(require_osi_only=True, require_airgap_clean=True)
    passed_nim, reasons_nim = check_hard_gates(cat["vendor_managed"], gates, gpu_count=8)
    assert not passed_nim
    assert len(reasons_nim) == 2
    passed_raw, reasons_raw = check_hard_gates(cat["raw_k8s_lws"], gates, gpu_count=8)
    assert passed_raw
    assert reasons_raw == ()


def test_hard_gates_nilgiri_disqualifies_all_kubernetes_options() -> None:
    cat = build_control_plane_catalogue()
    nilgiri = build_case_profiles()["nilgiri"]
    bundle = generate_adr(nilgiri, cat)
    assert bundle.scoring.winner_key is None
    assert bundle.scoring.runner_up_key is None
    assert all(not ev.eligible for ev in bundle.scoring.evaluations)


def test_saffron_adr_selects_llmd_gaie_and_disqualifies_slow_exits() -> None:
    cat = build_control_plane_catalogue()
    saffron = build_case_profiles()["saffron"]
    bundle = generate_adr(saffron, cat)
    assert bundle.scoring.winner_key == "llmd_gaie"
    assert bundle.scoring.runner_up_key == "ray_serve_llm"
    eval_map = {e.key: e for e in bundle.scoring.evaluations}
    assert not eval_map["nvidia_dynamo"].eligible
    assert not eval_map["vendor_managed"].eligible
    assert any("exit" in r.lower() for r in eval_map["nvidia_dynamo"].failed_gates)
    assert bundle.tco_by_key["llmd_gaie"].exit_breakdown.passes_exit_clause is True
    assert bundle.tco_by_key["vendor_managed"].exit_breakdown.passes_exit_clause is False


def test_aldermoor_adr_selects_raw_k8s_lws_over_llmd() -> None:
    cat = build_control_plane_catalogue()
    aldermoor = build_case_profiles()["aldermoor"]
    bundle = generate_adr(aldermoor, cat)
    assert bundle.scoring.winner_key == "raw_k8s_lws"
    assert bundle.scoring.runner_up_key == "llmd_gaie"
    eval_map = {e.key: e for e in bundle.scoring.evaluations}
    assert not eval_map["vendor_managed"].eligible
    assert not eval_map["kserve"].eligible
    assert not eval_map["nvidia_dynamo"].eligible
    assert bundle.tco_by_key["raw_k8s_lws"].risk_adjusted_3yr_usd < bundle.tco_by_key["llmd_gaie"].risk_adjusted_3yr_usd


def test_nv_factory_adr_selects_nvidia_dynamo() -> None:
    cat = build_control_plane_catalogue()
    nv = build_case_profiles()["nv_factory"]
    bundle = generate_adr(nv, cat)
    assert bundle.scoring.winner_key == "nvidia_dynamo"
    assert bundle.scoring.runner_up_key == "llmd_gaie"
    assert bundle.scoring.margin_top2 is not None and bundle.scoring.margin_top2 > 0.15


def test_oat_critical_threshold_exact_tie_verification() -> None:
    """Verify mathematically that setting weight j to w_j* produces an exact tie."""
    cat = build_control_plane_catalogue()
    aldermoor = build_case_profiles()["aldermoor"]
    norm_w = normalise_weights(aldermoor.weights)
    eligible = [cat["raw_k8s_lws"], cat["llmd_gaie"], cat["ray_serve_llm"]]
    thresholds = compute_oat_thresholds(eligible, norm_w, winner_key="raw_k8s_lws")
    pref_th = next(t for t in thresholds if t.criterion == "prefix_kv_routing")
    assert pref_th.critical_weight is not None
    assert pref_th.overtaking_candidate == "llmd_gaie"

    # Reconstruct weight vector at w_j* and check winner == challenger score
    w_star = pref_th.critical_weight
    w_old = norm_w["prefix_kv_routing"]
    scale = (1.0 - w_star) / (1.0 - w_old)
    at_star = {
        k: (w_star if k == "prefix_kv_routing" else norm_w[k] * scale)
        for k in CRITERIA_KEYS
    }
    assert math.isclose(sum(at_star.values()), 1.0, rel_tol=1e-12)
    s_win, _ = compute_weighted_score(cat["raw_k8s_lws"], at_star)
    s_chal, _ = compute_weighted_score(cat["llmd_gaie"], at_star)
    assert math.isclose(s_win, s_chal, abs_tol=1e-9)

    # Just past w_j* (+0.005), challenger strictly wins
    w_over = min(1.0, w_star + 0.005)
    scale_over = (1.0 - w_over) / (1.0 - w_old)
    past_star = {
        k: (w_over if k == "prefix_kv_routing" else norm_w[k] * scale_over)
        for k in CRITERIA_KEYS
    }
    s_win2, _ = compute_weighted_score(cat["raw_k8s_lws"], past_star)
    s_chal2, _ = compute_weighted_score(cat["llmd_gaie"], past_star)
    assert s_chal2 > s_win2


def test_monte_carlo_perturbation_determinism_and_validation() -> None:
    cat = build_control_plane_catalogue()
    saffron = build_case_profiles()["saffron"]
    r1 = run_weight_perturbation(cat, saffron.weights, saffron.gates, 16, epsilon=0.25, trials=500, seed=42)
    r2 = run_weight_perturbation(cat, saffron.weights, saffron.gates, 16, epsilon=0.25, trials=500, seed=42)
    assert r1 == r2
    assert sum(r1.win_counts.values()) == 500
    assert 0.0 <= r1.winner_win_rate <= 1.0

    with pytest.raises(ValueError, match="epsilon"):
        run_weight_perturbation(cat, saffron.weights, saffron.gates, 16, epsilon=0.0)
    with pytest.raises(ValueError, match="trials"):
        run_weight_perturbation(cat, saffron.weights, saffron.gates, 16, trials=0)


def test_exit_cost_components_sum_exactly() -> None:
    cat = build_control_plane_catalogue()
    econ = build_case_profiles()["saffron"].economics
    for spec in cat.values():
        bd = estimate_exit_cost(spec, econ)
        parts = (
            bd.manifest_rewrite_usd
            + bd.adapter_plumbing_usd
            + bd.golden_qualification_usd
            + bd.dual_run_gpu_usd
            + bd.contract_friction_usd
        )
        assert math.isclose(bd.total_exit_cost_usd, parts, rel_tol=1e-12)
        assert bd.exit_duration_working_days > 0.0


def test_exit_cost_rejects_invalid_parallelism() -> None:
    spec = build_control_plane_catalogue()["llmd_gaie"]
    bad_econ = FleetEconomics(
        organisation="Test",
        gpu_count=8,
        gpu_monthly_cost_usd=2800.0,
        fte_monthly_cost_usd=3000.0,
        exit_parallelism_engineers=0.0,
    )
    with pytest.raises(ValueError, match="exit_parallelism_engineers"):
        estimate_exit_cost(spec, bad_econ)


def test_three_year_tco_accounting_identity_and_licence_cost() -> None:
    cat = build_control_plane_catalogue()
    econ = build_case_profiles()["saffron"].economics
    nim = cat["vendor_managed"]
    rep = estimate_three_year_tco(nim, econ, exit_probability=0.35, silicon_discount_yr2_3=0.15)
    # 16 GPUs * USD 4,500/yr * 3 yr = USD 216,000
    assert math.isclose(rep.licence_3yr_usd, 216_000.0, rel_tol=1e-12)
    assert math.isclose(
        rep.base_cp_tco_3yr_usd,
        rep.licence_3yr_usd + rep.cp_compute_3yr_usd + rep.ops_labour_3yr_usd + rep.k8s_upgrade_3yr_usd,
        rel_tol=1e-12,
    )
    assert math.isclose(
        rep.risk_adjusted_3yr_usd,
        rep.base_cp_tco_3yr_usd
        + rep.silicon_arbitrage_penalty_usd
        + 0.35 * rep.exit_breakdown.total_exit_cost_usd,
        rel_tol=1e-12,
    )
    # INR lakhs conversion at Rs 90/USD
    assert math.isclose(
        rep.risk_adjusted_3yr_inr_lakhs,
        (rep.risk_adjusted_3yr_usd * 90.0) / 100_000.0,
        rel_tol=1e-12,
    )


def test_three_year_tco_monotonic_in_exit_prob_and_silicon_discount() -> None:
    spec = build_control_plane_catalogue()["nvidia_dynamo"]
    econ = build_case_profiles()["saffron"].economics
    t0 = estimate_three_year_tco(spec, econ, exit_probability=0.0, silicon_discount_yr2_3=0.0)
    t1 = estimate_three_year_tco(spec, econ, exit_probability=0.5, silicon_discount_yr2_3=0.0)
    t2 = estimate_three_year_tco(spec, econ, exit_probability=0.5, silicon_discount_yr2_3=0.20)
    assert t2.risk_adjusted_3yr_usd > t1.risk_adjusted_3yr_usd > t0.risk_adjusted_3yr_usd
    assert math.isclose(t0.silicon_arbitrage_penalty_usd, 0.0, abs_tol=1e-12)


def test_three_year_tco_input_bounds() -> None:
    spec = build_control_plane_catalogue()["llmd_gaie"]
    econ = build_case_profiles()["saffron"].economics
    with pytest.raises(ValueError, match="exit_probability"):
        estimate_three_year_tco(spec, econ, exit_probability=1.2)
    with pytest.raises(ValueError, match="silicon_discount_yr2_3"):
        estimate_three_year_tco(spec, econ, silicon_discount_yr2_3=0.60)


def test_portability_sensitivity_grid_shape_and_cheapest_invariant() -> None:
    cat = build_control_plane_catalogue()
    econ = build_case_profiles()["saffron"].economics
    grid = run_portability_sensitivity_grid(cat, econ, [0.0, 0.5, 1.0], [0.0, 0.15])
    assert len(grid) == 6
    for row in grid:
        costs = row["costs_3yr_usd"]
        cheapest = row["cheapest_control_plane"]
        assert costs[cheapest] == min(costs.values())


def test_adr_markdown_contains_required_sections() -> None:
    saffron = build_case_profiles()["saffron"]
    bundle = generate_adr(saffron)
    for heading in (
        "# ADR-0077-SL:",
        "## 1. Context",
        "## 2. Candidate Evaluation & Hard-Gate Audit",
        "## 3. Sensitivity & Rank-Reversal Boundaries",
        "## 4. Re-Evaluation Triggers",
    ):
        assert heading in bundle.markdown


def test_evaluate_control_planes_ranks_match_descending_scores() -> None:
    cat = build_control_plane_catalogue()
    saffron = build_case_profiles()["saffron"]
    rep = evaluate_control_planes(
        "Test", cat, saffron.weights, HardGates(), gpu_count=16
    )
    elig = [e for e in rep.evaluations if e.eligible]
    assert [e.rank for e in elig] == list(range(1, len(cat) + 1))
    scores = [e.weighted_score for e in elig]
    assert scores == sorted(scores, reverse=True)


def test_lab_runner_produces_deterministic_schema(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    s1 = run_lab(output_path=out1)
    s2 = run_lab(output_path=out2)
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    parsed = json.loads(out1.read_text(encoding="utf-8"))
    assert parsed["unit"] == 77
    assert parsed["consolidated_chapter"] == "19.6"
    assert parsed["execution_status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert parsed["adrs"]["saffron"]["winner_key"] == "llmd_gaie"
    assert parsed["adrs"]["aldermoor"]["winner_key"] == "raw_k8s_lws"
    assert parsed["adrs"]["nilgiri"]["winner_key"] is None
    assert parsed["adrs"]["nv_factory"]["winner_key"] == "nvidia_dynamo"
    assert s1["worked_problem_checks"]["saffron_llmd_vs_nim_3yr_saving_usd"] > 300_000.0
