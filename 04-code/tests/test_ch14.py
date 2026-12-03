"""Tests for Chapter 14: sampler chain, penalties, determinism toy, constrained decoding, profiles."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.gen import chain as CH, determinism as DT, constrain as CO, profile as PR, budget as BU
from shlh.token.sampling import softmax


def test_order_changes_min_p_set():
    z = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
    a = CH.distribution(z, {"temperature": 2.0, "min_p": 0.1}, CH.ORDERS["llama.cpp"])
    b = CH.distribution(z, {"temperature": 2.0, "min_p": 0.1}, CH.ORDERS["temperature-first"])
    assert (a > 0).sum() == 3 and (b > 0).sum() == 5
    assert abs(a.sum() - 1) < 1e-12 and abs(b.sum() - 1) < 1e-12


def test_top_k_invariant_to_temperature():
    z = np.array([2.0, 1.5, 0.1, -3.0])
    for t in (0.3, 1.0, 3.0):
        assert ((CH.distribution(z, {"temperature": t, "top_k": 2}, CH.ORDERS["temperature-first"]) > 0) == [True, True, False, False]).all()


def test_ctrl_penalty_not_shift_invariant_additive_is():
    z = np.array([2.0, 1.0, -0.5])
    a = softmax(CH.penalty_ctrl(z, [0], 1.3))[0]; b = softmax(CH.penalty_ctrl(z - 3, [0], 1.3))[0]
    assert abs(a - b) > 0.03
    c = softmax(CH.penalty_additive(z, {0: 2}, 0.5, 0.1))[0]; d = softmax(CH.penalty_additive(z - 3, {0: 2}, 0.5, 0.1))[0]
    assert abs(c - d) < 1e-12


def test_bias_false_bans_and_window():
    z = np.zeros(4)
    p = softmax(CH.logit_bias(z, {1: False}))
    assert p[1] == 0 and abs(p.sum() - 1) < 1e-12
    assert CH.window([1, 2, 3, 4], 2) == [3, 4] and CH.window([1, 2], 0) == [] and CH.window([1, 2], -1) == [1, 2]


def test_bf16_rounding():
    x = np.array([1.0, 1.00390625, 1.005859375, 3.14159], dtype=np.float32)
    assert DT.to_bf16(x).tolist() == [1.0, 1.0, 1.0078125, 3.140625]


def test_same_reduction_is_repeatable_and_fp32_split_tolerant():
    m = DT.ToyRNNLM()
    assert m.greedy([1, 2, 3], 200, 4) == m.greedy([1, 2, 3], 200, 4)
    m32 = DT.ToyRNNLM(precision="fp32")
    assert m32.greedy([1, 2, 3], 200, 1) == m32.greedy([1, 2, 3], 200, 4)


def test_survival_model():
    assert abs(DT.survival_model(0.01, 69) - 0.4998) < 1e-3


def test_distortion_two_step():
    ex, z = CO.exact_conditional(CO.TWO_STEP, CO.VALID_TWO_STEP)
    lm = CO.local_masking(CO.TWO_STEP, CO.VALID_TWO_STEP)
    assert abs(z - 0.42) < 1e-12 and abs(ex[("A", "a_ok")] - 1 / 7) < 1e-12 and abs(lm[("A", "a_ok")] - 0.6) < 1e-12


def test_grammar_turns_fraction_into_zero():
    g = CO.TriageGrammar()
    toks, lost = CO.greedy_constrained(CO.toy_model("fraction"), g)
    assert CO.parse(toks)["confidence_pct"] == 0 and max(lost) > 0.9
    cd = CO.confidence_distribution(CO.enumerate_outputs(CO.toy_model("fraction"), g))
    assert abs(sum(cd.values()) - 1) < 1e-9 and abs(cd[0] - 0.8) < 1e-9
    assert all(0 <= k <= 100 for k in cd)


def test_grammar_integer_range():
    g = CO.TriageGrammar()
    pre = ["x"] * 5
    assert g.allowed(pre + ["1", "0"]) == {"0", "}"} and g.allowed(pre + ["0"]) == {"}"}
    assert "1" not in g.allowed(pre + ["1", "0", "0"])


def test_profile_lint_and_fingerprint():
    schema = {"properties": {"queue": {"enum": ["a_q", "b_q"]}, "urgent": {}}, "required": ["queue"]}
    p = PR.GenerationProfile("x", "e", "1", "m", "t", "routing", sampler={k: 0 for k in PR.SAMPLER_KEYS},
                             max_tokens=100, num_ctx=1000, reasoning={"model_reasons": True, "effort": "low", "budget": 50},
                             schema=schema, system_prompt='fields "queue" (a_q or b_q) and "urgent"', expected_output_tokens=40,
                             expected_prompt_tokens=500)
    assert PR.lint(p) == []
    q = PR.GenerationProfile(**{**p.__dict__, "system_prompt": 'field "confidence"', "max_tokens": 60})
    rules = {r for r, _ in PR.lint(q)}
    assert "R7 prompt matches schema" in rules and "R5 output budget" in rules
    assert p.fingerprint() != q.fingerprint() and len(p.fingerprint()) == 16


def test_budgets():
    assert BU.retained_reasoning_tokens(10, 800) == 36000
    assert BU.turns_until_full(32768, 2000, 1200) == 25 and BU.turns_until_full(32768, 2000, 2000) == 15
