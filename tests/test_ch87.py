"""Rigorous pytest suite for Unit 87 (shlh.threatmodel & Lab O)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.threatmodel import (
    AttackNode,
    Control,
    ControlCoverageAuditor,
    MITRE_ATLAS_TECHNIQUES,
    OWASP_LLM_2025,
    STRIDE_CATEGORIES,
    beta_sensitivity_sweep,
    build_aldermoor_airgap_estate,
    build_laptop_estate,
    build_managed_api_estate,
    build_nilgiri_deskside_estate,
    build_saffron_k8s_estate,
    canonical_adversaries,
    canonical_asset_inventory,
    canonical_controls,
    canonical_threat_catalogue,
    compute_min_cut_sets,
    evaluate_architecture,
    evaluate_tree,
    exposure_summary,
)


# ---------------------------------------------------------------------------
# 1. Asset Inventory, Adversaries & DFD Topology Tests
# ---------------------------------------------------------------------------

def test_canonical_inventory_and_adversaries_complete() -> None:
    assets = canonical_asset_inventory()
    adversaries = canonical_adversaries()
    assert len(assets) == 9
    assert len({a.asset_id for a in assets}) == 9
    assert len(adversaries) == 5
    assert {adv.adversary_id for adv in adversaries} == {"A1", "A2", "A3", "A4", "A5"}


def test_dfd_referential_integrity_no_errors() -> None:
    estates = [
        build_managed_api_estate(),
        build_saffron_k8s_estate(hardened=False),
        build_saffron_k8s_estate(hardened=True),
        build_aldermoor_airgap_estate(),
        build_nilgiri_deskside_estate(),
        build_laptop_estate(),
    ]
    for est in estates:
        findings = est.validate()
        errors = [f for f in findings if f.startswith("ERROR:")]
        assert errors == [], f"Referential error in {est.estate_id}: {errors}"


def test_dfd_flags_unhardened_and_nilgiri_crossings() -> None:
    hard = build_saffron_k8s_estate(hardened=True)
    base = build_saffron_k8s_estate(hardened=False)
    nilgiri = build_nilgiri_deskside_estate()
    aldermoor = build_aldermoor_airgap_estate()

    assert [f for f in hard.validate() if f.startswith("FINDING:")] == []
    assert [f for f in aldermoor.validate() if f.startswith("FINDING:")] == []
    assert len([f for f in base.validate() if f.startswith("FINDING:")]) >= 4
    assert len([f for f in nilgiri.validate() if f.startswith("FINDING:")]) >= 2


def test_exposure_summary_schema() -> None:
    estates = [build_managed_api_estate(), build_saffron_k8s_estate(True)]
    summary = exposure_summary(estates)
    assert summary["managed_api"]["assets_in_scope"] < summary["cloud_k8s_hardened"]["assets_in_scope"]
    assert summary["managed_api"]["trust_boundaries"] < summary["cloud_k8s_hardened"]["trust_boundaries"]


# ---------------------------------------------------------------------------
# 2. STRIDE + OWASP LLM + MITRE ATLAS Cross-Mapper & Gap Auditor Tests
# ---------------------------------------------------------------------------

def test_threat_catalogue_covers_all_three_frameworks() -> None:
    cat = canonical_threat_catalogue()
    assert len(cat) == 16
    seen_stride = {s for th in cat for s in th.stride}
    seen_owasp = {o for th in cat for o in th.owasp_llm}
    seen_atlas = {m for th in cat for m in th.mitre_atlas}
    assert seen_stride == set(STRIDE_CATEGORIES)
    assert seen_owasp == set(OWASP_LLM_2025.keys())
    assert seen_atlas == set(MITRE_ATLAS_TECHNIQUES.keys())


def test_auditor_rejects_invalid_framework_id() -> None:
    bad_entry = canonical_threat_catalogue()[0]
    from dataclasses import replace

    with pytest.raises(ValueError, match="Unknown STRIDE"):
        ControlCoverageAuditor([replace(bad_entry, stride=("InvalidStride",))])
    with pytest.raises(ValueError, match="Unknown OWASP"):
        ControlCoverageAuditor([replace(bad_entry, owasp_llm=("LLM99:2025",))])
    with pytest.raises(ValueError, match="Unknown MITRE ATLAS"):
        ControlCoverageAuditor([replace(bad_entry, mitre_atlas=("AML.T9999",))])


def test_hardened_k8s_dominates_baseline_coverage() -> None:
    auditor = ControlCoverageAuditor()
    base_rep = auditor.audit_estate(build_saffron_k8s_estate(hardened=False))
    hard_rep = auditor.audit_estate(build_saffron_k8s_estate(hardened=True))

    assert hard_rep.mean_coverage_ratio > base_rep.mean_coverage_ratio
    assert hard_rep.unmitigated_threats == 0
    assert base_rep.unmitigated_threats >= 5


def test_risk_shifts_show_both_eliminated_and_introduced_threats() -> None:
    auditor = ControlCoverageAuditor()
    k8s_shift = auditor.risk_shift_summary("cloud_k8s")
    ag_shift = auditor.risk_shift_summary("airgapped_onprem")
    ds_shift = auditor.risk_shift_summary("deskside_box")

    assert len(k8s_shift["introduced"]) >= 6
    assert "TH-02" in ag_shift["eliminated"]
    assert "TH-02" in ds_shift["eliminated"]
    assert "TH-03" in ag_shift["introduced"]
    assert "TH-16" in ds_shift["introduced"]


# ---------------------------------------------------------------------------
# 3. Quantitative Attack-Tree Mathematics & Invariant Tests
# ---------------------------------------------------------------------------

def test_or_gate_exact_probability_and_min_cost() -> None:
    tree = AttackNode(
        node_id="R",
        name="Root OR",
        gate="OR",
        children=(
            AttackNode("L1", "Leaf 1", "LEAF", base_prob=0.2, base_cost_usd=10_000.0),
            AttackNode("L2", "Leaf 2", "LEAF", base_prob=0.5, base_cost_usd=4_000.0),
        ),
    )
    ev = evaluate_tree(tree, active_control_ids=())
    assert math.isclose(ev.inherent_prob, 1.0 - (0.8 * 0.5), rel_tol=1e-9)
    assert math.isclose(ev.inherent_cost_usd, 4_000.0, rel_tol=1e-9)
    assert ev.cheapest_path == ("L2",)
    assert ev.min_cut_sets == (("L1",), ("L2",))


def test_and_gate_independent_and_beta_coupling_exact() -> None:
    tree = AttackNode(
        node_id="R",
        name="Root AND",
        gate="AND",
        common_cause_beta=0.25,
        children=(
            AttackNode("L1", "Leaf 1", "LEAF", base_prob=0.2, base_cost_usd=10_000.0),
            AttackNode("L2", "Leaf 2", "LEAF", base_prob=0.4, base_cost_usd=5_000.0),
        ),
    )
    ev = evaluate_tree(tree, active_control_ids=())
    expected_naive = 0.2 * 0.4  # 0.08
    expected_beta = 0.75 * 0.08 + 0.25 * 0.2  # 0.06 + 0.05 = 0.11
    assert math.isclose(ev.naive_independent_prob, expected_naive, rel_tol=1e-9)
    assert math.isclose(ev.residual_prob, expected_beta, rel_tol=1e-9)
    assert math.isclose(ev.beta_illusion_gap, 0.03, rel_tol=1e-9)
    assert math.isclose(ev.residual_cost_usd, 15_000.0, rel_tol=1e-9)
    assert ev.min_cut_sets == (("L1", "L2"),)


def test_control_effectiveness_reduces_prob_and_raises_cost() -> None:
    ctrls = {
        "C1": Control("C1", "Ctrl 1", prob_reduction=0.5, cost_barrier_usd=20_000.0, annual_opex_usd=5_000.0, failure_domain="d1"),
        "C2": Control("C2", "Ctrl 2", prob_reduction=0.8, cost_barrier_usd=10_000.0, annual_opex_usd=5_000.0, failure_domain="d2"),
    }
    leaf = AttackNode("L", "Leaf", "LEAF", base_prob=0.5, base_cost_usd=5_000.0, control_ids=("C1", "C2"))
    ev = evaluate_tree(leaf, active_control_ids=("C1", "C2"), control_catalogue=ctrls)
    assert math.isclose(ev.residual_prob, 0.5 * 0.5 * 0.2, rel_tol=1e-9)
    assert math.isclose(ev.residual_cost_usd, 35_000.0, rel_tol=1e-9)


def test_minimal_cut_sets_nested_and_or() -> None:
    tree = AttackNode(
        node_id="TOP",
        name="Top",
        gate="AND",
        children=(
            AttackNode(
                "A",
                "Branch A",
                "OR",
                children=(
                    AttackNode("A1", "A1", "LEAF", 0.1, 100.0),
                    AttackNode("A2", "A2", "LEAF", 0.2, 200.0),
                ),
            ),
            AttackNode("B", "B", "LEAF", 0.3, 300.0),
        ),
    )
    mcs = compute_min_cut_sets(tree)
    assert mcs == (("A1", "B"), ("A2", "B"))


def test_boundary_conditions_zero_and_one_probabilities() -> None:
    zero_leaf = AttackNode("Z", "Zero", "LEAF", base_prob=0.0, base_cost_usd=0.0)
    one_leaf = AttackNode("O", "One", "LEAF", base_prob=1.0, base_cost_usd=0.0)
    or_node = AttackNode("ORZ", "OR", "OR", children=(zero_leaf, one_leaf))
    and_node = AttackNode("ANDZ", "AND", "AND", common_cause_beta=0.3, children=(zero_leaf, one_leaf))

    assert evaluate_tree(or_node, ()).residual_prob == 1.0
    assert evaluate_tree(and_node, ()).residual_prob == 0.0


def test_validation_rejects_bad_node_and_control_inputs() -> None:
    with pytest.raises(ValueError, match="prob_reduction"):
        Control("BAD", "Bad", prob_reduction=1.0, cost_barrier_usd=0.0, annual_opex_usd=0.0, failure_domain="x")
    with pytest.raises(ValueError, match="Invalid gate"):
        AttackNode("X", "X", gate="XOR")
    with pytest.raises(ValueError, match="must have >= 1 child"):
        AttackNode("X", "X", gate="OR", children=())
    with pytest.raises(ValueError, match="cannot have children"):
        AttackNode("X", "X", gate="LEAF", children=(AttackNode("Y", "Y", "LEAF", 0.1, 1.0),))
    with pytest.raises(ValueError, match="base_prob"):
        AttackNode("X", "X", gate="LEAF", base_prob=1.2, base_cost_usd=10.0)
    with pytest.raises(ValueError, match="Unsupported deployment mode"):
        evaluate_architecture("quantum_cloud", ())


def test_beta_monotonicity_in_sweep() -> None:
    hard = build_saffron_k8s_estate(hardened=True)
    rows = beta_sensitivity_sweep("cloud_k8s_hardened", hard.active_control_ids)
    ales = [r["total_residual_ale_usd"] for r in rows]
    # Residual ALE must be non-decreasing as common-cause coupling beta grows
    assert all(ales[i] <= ales[i + 1] for i in range(len(ales) - 1))
    assert ales[-1] > ales[0]


def test_hardening_reduces_saffron_ale_and_positive_rosi() -> None:
    base_est = build_saffron_k8s_estate(hardened=False)
    hard_est = build_saffron_k8s_estate(hardened=True)
    p_base = evaluate_architecture("cloud_k8s_baseline", base_est.active_control_ids)
    p_hard = evaluate_architecture("cloud_k8s_hardened", hard_est.active_control_ids)

    assert p_hard.total_residual_ale_usd < p_base.total_residual_ale_usd
    assert p_hard.min_attack_cost_usd > p_base.min_attack_cost_usd
    assert p_hard.rosi > 1.0


def test_self_hosting_honest_tradeoff_g1_vs_g2() -> None:
    """Verify honest risk trade-off: hardened K8s lowers G1 below API, while unhardened K8s raises G2."""
    api = evaluate_architecture("managed_api", build_managed_api_estate().active_control_ids)
    k8s_base = evaluate_architecture("cloud_k8s_baseline", build_saffron_k8s_estate(False).active_control_ids)
    k8s_hard = evaluate_architecture("cloud_k8s_hardened", build_saffron_k8s_estate(True).active_control_ids)

    api_goals = {g.goal_id: g for g in api.goals}
    base_goals = {g.goal_id: g for g in k8s_base.goals}
    hard_goals = {g.goal_id: g for g in k8s_hard.goals}

    # Unhardened self-hosting dramatically increases supply-chain (G2) & asset-theft (G4) risk over API
    assert base_goals["G2"].residual_prob > api_goals["G2"].residual_prob
    assert base_goals["G4"].residual_prob > api_goals["G4"].residual_prob
    # Hardened self-hosting lowers prompt exfiltration (G1) below commercial API
    assert hard_goals["G1"].residual_prob < api_goals["G1"].residual_prob


def test_aldermoor_airgap_has_lowest_mean_residual_prob() -> None:
    ag = evaluate_architecture("airgapped_onprem", build_aldermoor_airgap_estate().active_control_ids)
    api = evaluate_architecture("managed_api", build_managed_api_estate().active_control_ids)
    ds = evaluate_architecture("deskside_box", build_nilgiri_deskside_estate().active_control_ids)
    assert ag.mean_residual_prob < api.mean_residual_prob
    assert ag.mean_residual_prob < ds.mean_residual_prob


def test_control_catalogue_opex_and_bounds() -> None:
    ctrls = canonical_controls()
    assert len(ctrls) == 13
    for c in ctrls.values():
        assert 0.0 < c.prob_reduction < 1.0
        assert c.cost_barrier_usd > 0.0
        assert c.annual_opex_usd > 0.0


# ---------------------------------------------------------------------------
# 4. Lab O End-to-End CLI & Summary JSON Schema Invariants
# ---------------------------------------------------------------------------

def test_lab_o_cli_runs_and_writes_valid_summary(tmp_path: Path) -> None:
    code_root = Path(__file__).resolve().parents[1]
    script = code_root / "labs" / "ch87" / "run_ch87.py"
    res = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(code_root),
        env={"PYTHONPATH": str(code_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lab O failed: {res.stderr}"
    assert "EXECUTED — PASS (Tier T0 CPU)" in res.stdout

    summary_path = code_root / "runs" / "ch87" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 87
    assert data["inventory_count"] == 9
    assert data["adversary_count"] == 5
    assert data["threat_catalogue_count"] == 16
    assert set(data["architecture_profiles"].keys()) == {
        "managed_api",
        "cloud_k8s_baseline",
        "cloud_k8s_hardened",
        "airgapped_onprem",
        "deskside_box",
    }
    assert data["saffron_hardening_delta"]["incremental_rosi"] > 1.0
    assert len(data["beta_sensitivity_saffron_hardened"]) == 7


def test_lab_o_deterministic_across_repeated_runs(tmp_path: Path) -> None:
    from labs.ch87.run_ch87 import run_lab

    d1 = run_lab(tmp_path / "run1")
    d2 = run_lab(tmp_path / "run2")
    assert d1 == d2
