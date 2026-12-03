"""Tests for Chapter 7: pre-tokenisation, byte-level BPE, templates, sampling and vocabulary arithmetic."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.token.pretok import pretokenize
from shlh.token.bpe import BPETokenizer, train_from_counts, stream_decode
from shlh.token import sampling as S
from shlh.token import arith as A
from shlh.token import templates as TM
from shlh.token.tinylm import TinyLM
from shlh.synth import token_corpus as C


def test_pretokenize_digits_and_spaces():
    assert pretokenize("2026") == ["202", "6"]
    assert pretokenize("Rs 1,24,500.00") == ["Rs", " ", "1", ",", "24", ",", "500", ".", "00"]
    assert pretokenize("a  b") == ["a", " ", " b"]
    assert "".join(pretokenize(C.TEST_HI)) == C.TEST_HI


def test_hand_bpe_trace():
    merges, trace = train_from_counts({tuple(b"tax"): 6, tuple(b"taxes"): 3, tuple(b"taxed"): 2, tuple(b"fax"): 2}, 5)
    assert [c for _, c in trace] == [13, 11, 5, 3, 2]
    assert trace[0][0] == (ord("a"), ord("x")) and trace[4][0] == (ord("f"), 256)   # tie broken by smaller ids


def test_round_trip_and_no_unknown():
    tok = BPETokenizer.train(C.ENGLISH, 50)
    for s in (C.TEST_EN, C.TEST_HI, C.MARATHI_TEST, "emoji \U0001F600 and tabs\t\n"):
        assert tok.decode(tok.encode(s)) == s
    assert len(BPETokenizer([], ()).encode(C.TEST_HI)) == len(C.TEST_HI.encode("utf-8"))


def test_specials_atomic_and_optional():
    tok = BPETokenizer.train(C.ENGLISH, 20, specials=TM.HARMONY_SPECIALS)
    ids = tok.encode("x<|end|>y")
    assert tok.special["<|end|>"] in ids
    assert tok.special["<|end|>"] not in tok.encode("x<|end|>y", allow_special=False)


def test_stream_decode_buffers_partial_characters():
    tok = BPETokenizer([], ())
    naive, buf = stream_decode(tok, tok.encode("कर"))
    assert "".join(buf) == "कर" and "\ufffd" in "".join(naive)


def test_templates_render():
    t = TM.render(TM.HARMONY_LIKE, [{"role": "user", "content": "hi"}], True)
    assert t == "<|start|>user<|message|>hi<|end|><|start|>assistant<|channel|>final<|message|>"


def test_softmax_hand_example():
    z = np.array([2.0, 1.0, 0.1, -1.0])
    p = S.softmax(z)
    assert np.allclose(p.round(4), [0.6381, 0.2347, 0.0954, 0.0318])
    assert np.allclose(S.softmax(z + 100), p)
    assert S.inverse_cdf(p, 0.73) == 1
    assert np.count_nonzero(S.top_p(p, 0.9)) == 3 and np.count_nonzero(S.top_k(p, 2)) == 2
    assert np.count_nonzero(S.min_p(p, 0.1)) == 3
    assert S.softmax(z, 0)[0] == 1.0


def test_seeded_sampling_repeats():
    z = np.array([2.0, 1.0, 0.1, -1.0])
    a = [S.sample(z, np.random.default_rng(5))[0] for _ in range(1)]
    b = [S.sample(z, np.random.default_rng(5))[0] for _ in range(1)]
    assert a == b


def test_tinylm_learns_towards_bigram_floor():
    prev = np.array([0, 1, 2, 0, 1, 2]); nxt = np.array([1, 2, 0, 1, 2, 0])
    lm = TinyLM(3, d=4, hidden=8, seed=1)
    h = lm.train(prev, nxt, steps=300, lr=0.05)
    assert h[-1] < 0.05 < h[0]


def test_vocab_arithmetic():
    assert A.embedding_params(201088, 2880, False) == 2 * 201088 * 2880
    assert round(A.embedding_gb(262144, 5376, True), 2) == 2.82
    f = C.PUBLISHED_FERTILITY["GPT-OSS"]
    assert round(A.mix_fertility(f, C.NOTICE_LANGUAGE_MIX), 3) == 1.536
    assert C.HARMONY_IDS["<|return|>"] == 200002
