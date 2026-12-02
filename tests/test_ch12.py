import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from shlh.gguf import format as G, quants as Q, mix as X, grammar as GR


def test_gguf_roundtrip_alignment_and_digests():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.1, (8, 64))
    dq, q, d = Q.q4_0(w)
    t = G.TensorInfo("blk.0.ffn_up.weight", (64, 8), G.TYPE_ID["Q4_0"], data=Q.pack_q4_0(q, d))
    n = G.TensorInfo("output_norm.weight", (64,), G.TYPE_ID["F32"], data=np.ones(64, "<f4").tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.gguf")
        G.write(p, {"general.architecture": "t", "general.alignment": 32, "tokenizer.chat_template": "{{x}}"}, [n, t])
        raw = open(p, "rb").read()
        assert raw[:4] == b"GGUF" and int.from_bytes(raw[4:8], "little") == 3
        g = G.read(p)
        assert g.header_bytes % 32 == 0 and all(x.offset % 32 == 0 for x in g.tensors)
        back = Q.unpack_q4_0(g.tensors[1].data, 16).reshape(8, 64)
        assert np.allclose(back, dq)
        assert g.get("tokenizer.chat_template") == "{{x}}"
        h1 = G.metadata_digest(g)
        G.write(p, {"general.architecture": "t", "general.alignment": 32, "tokenizer.chat_template": "{{y}}"}, [n, t])
        assert G.metadata_digest(G.read(p)) != h1


def test_alignment_rule_and_row_size_check():
    assert G.align_offset(0, 32) == 0 and G.align_offset(1, 32) == 32 and G.align_offset(64, 32) == 64
    try:
        G.tensor_nbytes(G.TYPE_ID["Q4_K"], (100, 4)); assert False
    except ValueError:
        pass


def test_bits_per_weight_from_layouts():
    assert Q.bits_per_weight("Q4_0") == 4.5 and Q.bits_per_weight("Q8_0") == 8.5
    assert Q.bits_per_weight("Q4_K") == 4.5 and Q.bits_per_weight("Q6_K") == 6.5625
    assert Q.bits_per_weight("IQ4_XS") == 4.25 and Q.bits_per_weight("MXFP4") == 4.25
    for tid, (name, blk, bpb) in G.GGML_TYPES.items():
        if name in Q.LAYOUT and blk > 1:
            assert Q.LAYOUT[name] == (bpb, blk), name


def test_q4_0_reference_behaviour():
    x = np.zeros((1, 32)); x[0, 0] = -0.64; x[0, 1] = 0.12
    dq, q, d = Q.q4_0(x)
    assert q[0, 0] == 0 and abs(dq[0, 0] + 0.64) < 1e-3     # the extreme lands exactly on level 0
    assert q[0, 2] == 8 and dq[0, 2] == 0.0                  # zero maps to q = 8


def test_presets_match_published_bpw():
    s = X.DenseShape("8B", 128256, 4096, 32, 14336, 32, 8, 128)
    pub = {"Q4_K_M": 4.8944, "Q4_K_S": 4.6672, "Q5_K_M": 5.7036, "Q3_K_M": 3.9960, "IQ4_XS": 4.4597,
           "Q6_K": 6.5633, "Q8_0": 8.5008}
    for p, ref in pub.items():
        assert abs(X.summary(X.plan(s, p))["bpw"] - ref) < 5e-4, p
    assert sum(X.use_more_bits(i, 32) for i in range(32)) == 16


def test_row_fallback():
    s = X.DenseShape("odd", 1000, 320, 2, 960, 5, 5, 64)      # 320 is not a multiple of 256
    rows = X.plan(s, "Q4_K_M")
    assert {r[2] for r in rows if r[1] == "ffn_up"} == {"Q5_0"}


def test_imatrix_reduces_output_error_on_outlier_channels():
    rng = np.random.default_rng(5)
    W = rng.normal(0, 0.02, (64, 256))
    sc = np.ones(256); sc[:4] = 30
    Xc = rng.normal(0, 1, (512, 256)) * sc; Xt = rng.normal(0, 1, (512, 256)) * sc
    a = Q.output_error(W, Q.q4_k(W), Xt); b = Q.output_error(W, Q.q4_k(W, Q.importance(Xc)), Xt)
    assert b < a


def test_constrained_greedy_vs_label_scores():
    step = {(): {"a": 0.4, "b": 0.35, "X": 0.25}, ("a",): {"1": 0.3, "2": 0.3, "z": 0.4}, ("b",): {"1": 0.9, "z": 0.1}}
    sp = lambda pre: step.get(pre, {})
    labels = [("a", "1"), ("a", "2"), ("b", "1")]
    ch, _ = GR.greedy_constrained(sp, labels)
    sc = GR.label_scores(sp, labels)
    assert ch[0] == "a" and max(sc, key=sc.get) == ("b", "1")


def test_schema_lint():
    bad = {"type": "object", "properties": {"c": {"type": "number", "maximum": 1}, "e": {"type": "string", "format": "email"},
                                            "r": {"type": "string", "pattern": "[0-9]+"}}}
    rules = {r for _, r, _ in GR.lint_schema(bad)}
    assert rules == {"number-bounds", "format", "pattern-anchors"}
    good = {"type": "object", "properties": {"c": {"type": "integer", "minimum": 0, "maximum": 100}}}
    assert GR.lint_schema(good) == []
    assert GR.validate({"c": 101}, good) == ["c: 101 violates maximum 100"]
