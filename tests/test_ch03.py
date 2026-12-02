"""Tests for the Chapter 3 decision ledger (Framework 2)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from shlh.decide.ledger import (Option, Workload, monthly_money, decide, tolerable_gap, examples_to_verify,
                                gpus_needed, naive_scorecard)

FTE = 2100.0  # a round number for hand checks


def _wl(**kw):
    w = Workload("w", "W", calls=100_000, input_mtok=100.0, cached_mtok=0.0, output_mtok=10.0, sizing_tps=500.0,
                 sizing_basis="test", cost_per_error_usd=2.0, cost_per_error_basis="test", golden_feasible=5000)
    p = dict(gates={"residency": ("pass", "")})
    api = Option("api", "API", "6", "per_token", dict(p["gates"], capability=("pass", "")), api_monthly_usd=1000.0, fte=0.05)
    sv = Option("serverless", "SV", "5a", "per_token", dict(p["gates"], capability=("unknown", "")), p_in=0.15, p_out=0.60, fte=0.1)
    gpu = Option("selfhost", "GPU", "3", "per_gpu_hour", dict(p["gates"], capability=("unknown", "")),
                 gpu_hour_usd=4.0, capacity_tps=10_000, fte=1.0)
    w.options = [api, sv, gpu]
    for k, v in kw.items():
        setattr(w, k, v)
    return w


def test_per_token_run_cost_by_hand():
    w = _wl()
    m = monthly_money(w, w.options[1], 1, FTE)
    assert m.run == pytest.approx(100 * 0.15 + 10 * 0.60)          # 21.0
    assert m.people == pytest.approx(0.1 * FTE)


def test_per_gpu_cost_is_flat_until_capacity_runs_out():
    w = _wl()
    o = w.options[2]
    assert monthly_money(w, o, 1, FTE).run == pytest.approx(4.0 * 730)
    assert monthly_money(w, o, 10, FTE).gpus == 1                 # 5,000 tok/s < 7,000 at 70%
    assert monthly_money(w, o, 15, FTE).gpus == 2                 # 7,500 tok/s needs a second GPU
    assert gpus_needed(7_000, 10_000, 0.7) == 1 and gpus_needed(7_001, 10_000, 0.7) == 2


def test_tolerable_gap_independent_of_volume_for_two_per_token_options():
    w = _wl()
    g1 = tolerable_gap(w, w.options[0], w.options[1], 1, FTE)
    g9 = tolerable_gap(w, w.options[0], w.options[1], 9, FTE)
    # people costs are fixed, so the equality is exact only without them
    w.options[0].fte = w.options[1].fte = 0
    assert tolerable_gap(w, w.options[0], w.options[1], 1, FTE) == pytest.approx(tolerable_gap(w, w.options[0], w.options[1], 9, FTE))
    assert g9 > g1  # with a fixed people term the gap still drifts towards the per-token limit


def test_tolerable_gap_rises_with_volume_for_fixed_cost_challenger():
    w = _wl()
    gs = [tolerable_gap(w, w.options[0], w.options[2], v, FTE) for v in (1, 5, 10)]
    assert gs[0] < gs[1] < gs[2]


def test_rule_of_three():
    assert examples_to_verify(0.01) == pytest.approx(300)
    assert examples_to_verify(0.0) == math.inf
    assert examples_to_verify(-0.1) == math.inf


def test_failed_gate_cannot_win_however_cheap():
    w = _wl()
    w.options[1].gates["residency"] = ("fail", "")
    r = decide(w, 1, FTE)
    assert r["winner"]["option"].key == "api"


def test_unverifiable_saving_is_not_banked():
    w = _wl(golden_feasible=10)       # a gap that needs hundreds of examples cannot be confirmed with ten
    r = decide(w, 1, FTE)
    assert r["winner"]["option"].key == "api"
    assert r["status"] == "decide"


def test_passing_option_beats_unknown_inside_tie_band():
    w = _wl()
    w.options[0].api_monthly_usd = 50.0   # API now within the USD 300 band of the serverless option
    r = decide(w, 1, FTE)
    assert r["winner"]["option"].key == "api"


def test_naive_scorecard_lets_a_failed_requirement_win():
    s = naive_scorecard(["a", "b"], {"cost": 0.5, "residency": 0.5},
                        {"a": {"cost": 5, "residency": 0}, "b": {"cost": 1, "residency": 3}})
    assert s["a"] > s["b"]


def test_lab_outputs_match_text_if_lab_has_run():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, "runs", "ch03", "summary.json")
    if not os.path.exists(p):
        pytest.skip("Lab 3.1 not yet run")
    import json
    s = json.load(open(p))
    d = s["decisions"]
    assert d["tax_notice_triage@x1"][0] == "serverless"
    assert d["contract_review@x1"][0] == "api" and d["contract_review@x50"][0] == "api"
    assert d["invoice_extraction@x50"][0] == "serverless"
    assert round(s["fte_month_usd"]) == 2829
