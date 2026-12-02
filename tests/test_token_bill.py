import os, sys, json, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.calculators.token_bill import TIERS, PriceCard, decompose, agent_session_input, agent_session_cost


def test_request_cost_by_hand():
    # 1,200 uncached x $2 + 600 cached x $0.10 + 220 output x $10, per million
    assert TIERS["mid"].request_cost(1800, 600, 220) == pytest.approx(0.00466)


def test_reasoning_bills_as_output():
    c = PriceCard("x", 1, 0.1, 5)
    assert c.request_cost(0, 0, 10, 90) == pytest.approx(c.request_cost(0, 0, 100, 0))


def test_cached_cannot_exceed_input():
    with pytest.raises(ValueError):
        TIERS["small"].request_cost(10, 11, 1)


@pytest.mark.parametrize("s", [1, 2, 7, 18, 40])
def test_agent_formula_matches_brute_force(s):
    base, per = 12_000, 1_000
    assert agent_session_input(s, base, per) == sum(base + k * per for k in range(1, s + 1))


def test_agent_growth_is_superlinear():
    a, b = agent_session_input(18, 12_000, 1_000), agent_session_input(36, 12_000, 1_000)
    assert b / a > 2.5


def test_cache_lowers_agent_cost():
    f = TIERS["frontier"]
    assert agent_session_cost(18, 12_000, 1_000, 800, f, 0.8) < agent_session_cost(18, 12_000, 1_000, 800, f, 0.0)


def test_decompose_components_sum_to_total():
    recs = [dict(workload="a", purpose="primary", tier="mid", input_tokens=1000, cached_input_tokens=400,
                 output_tokens=50, reasoning_tokens=200, weight=3.0),
            dict(workload="b", purpose="retry", tier="frontier", input_tokens=500, cached_input_tokens=0,
                 output_tokens=10, reasoning_tokens=0, weight=1.0)]
    by_w, by_p, comp = decompose(recs)
    assert sum(comp.values()) == pytest.approx(sum(l.cost for l in by_w.values()))
    assert sum(l.cost for l in by_p.values()) == pytest.approx(sum(l.cost for l in by_w.values()))


def test_lab_outputs_are_consistent():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, "runs", "ch01", "summary.json")
    if not os.path.exists(p):
        pytest.skip("run labs/ch01/run_ch01.py first")
    s = json.load(open(p))
    assert s["total_usd"] == pytest.approx(s["token_total_usd"] + s["audio_usd"], abs=0.02)
    assert 0 < s["hidden_usd"] < s["token_total_usd"]
