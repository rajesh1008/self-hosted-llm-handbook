"""Tests for Framework 3 (Chapter 4)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from shlh.sovereignty.control_map import (Party, Requirement, Deployment, compulsion_set, evaluate, weakest,
                                          breakeven_rate, expected_exit_cost, tpp, gpus_at_threshold, EVIDENCE)
from shlh.deploy.modes import LAYERS
from shlh.synth import sovereignty_cases as C


def _cells(level="contractual"):
    return {layer: ("c", "e", level) for layer in LAYERS}


def test_firm_jurisdiction_always_in_compulsion_set():
    firm = Party("firm", ("IN",), reads_plaintext=True, is_firm=True)
    assert compulsion_set([firm]) == {"IN": "direct"}


def test_parent_reach_direct_and_contested():
    a = Party("a", ("EU",), reads_plaintext=True, parent=("US",), parent_reach="direct")
    b = Party("b", ("EU",), reads_plaintext=True, parent=("US",), parent_reach="contested")
    assert compulsion_set([a])["US"] == "direct"
    assert compulsion_set([b])["US"] == "contested"
    assert compulsion_set([a, b])["US"] == "direct"   # direct wins over contested


def test_party_that_never_sees_data_adds_no_jurisdiction():
    hub = Party("hub", ("US",), can_change=("weights",))
    assert compulsion_set([hub]) == {}


def test_weakest_link():
    cells = _cells("verified"); cells["compute"] = ("c", "e", "claimed")
    dep = Deployment("x", "w", "rented_gpu", "x", ("EU",), (), [], cells)
    assert weakest(dep, "residency") == "claimed"
    assert weakest(dep, "operational") == "verified"


def test_evidence_below_minimum_gives_unknown_not_pass():
    cells = _cells("claimed")
    dep = Deployment("x", "w", "rented_gpu", "x", ("EU",), (), [Party("p", ("EU",), reads_plaintext=True)], cells)
    v = evaluate(dep, Requirement(residency={"EU"}, min_evidence="contractual"))
    assert v["residency"][0] == "unknown"


def test_residency_fail_when_outside_allowed():
    dep = Deployment("x", "w", "rented_gpu", "x", ("US",), (), [], _cells())
    assert evaluate(dep, Requirement(residency={"EU"}))["residency"][0] == "fail"


def test_breakeven_rate_by_hand():
    # 12 x 100 / (40 x 3000) = 0.01 forced exits a year
    assert breakeven_rate(100, 40, 3000) == pytest.approx(0.01)
    assert breakeven_rate(100, 0, 3000) == float("inf")
    assert expected_exit_cost(0.2, 45, 2857.14) == pytest.approx(25714.26, rel=1e-6)


def test_tpp_h100_and_threshold():
    assert tpp(989.4, 16) == pytest.approx(15830.4)
    assert gpus_at_threshold(12_000_000, tpp(1978.9, 8)) == pytest.approx(758.0, abs=0.5)
    assert gpus_at_threshold(12_000_000, tpp(5000, 8)) == pytest.approx(300.0)


def test_case_verdicts():
    deps = {d.key: d for d in C.saffron_contract_review() + [C.eu_vendor_api()] + C.aldermoor()}
    v = lambda k: evaluate(deps[k], C.REQ[deps[k].workload])
    assert v("cr_api_eu")["data_sovereignty"][0] == "fail"          # US parent operates the service
    assert v("cr_partition_serverless")["data_sovereignty"][0] == "unknown"   # contested reach not accepted
    assert all(x[0] == "pass" for x in v("cr_selfhost_eu").values())
    assert v("cr_eu_vendor_api")["operational"][0] == "fail"        # 45-day exit against a 30-day clause
    assert v("al_airgap_first_try")["operational"][0] == "fail"     # the hub can change the weights
    assert v("al_airgap_cluster")["operational"][0] == "unknown"    # egress proof not yet run


def test_evidence_ladder_order():
    assert EVIDENCE == ["missing", "claimed", "contractual", "attested", "verified"]


def test_unknown_inventory_not_vacuous_pass():
    d=Deployment('x','w','rented_gpu','x',(),(),[],_cells('verified'))
    v=evaluate(d,Requirement(residency={'EU'},compulsion_allowed={'EU'},max_exit_days=30))
    assert [v[k][0] for k in ('residency','data_sovereignty','operational')]==['unknown']*3


def test_firm_explicit_even_without_data_flags():
    assert compulsion_set([Party('firm',('IN',),is_firm=True)])=={'IN':'direct'}


def test_zero_exit_loss_no_finite_breakeven():
    assert breakeven_rate(100,40,0)==float('inf')
