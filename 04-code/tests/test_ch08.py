import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.attn.attention import causal_attention, TinyDecoder, greedy, decode_flops, Attention, KVCache
from shlh.attn import kv as K
from shlh.synth import attn_configs as C


def test_handworked_attention():
    X = np.array([[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]])
    out, W = causal_attention(X, X, X)
    assert np.allclose(W[1, :2], [1 / (1 + np.e), np.e / (1 + np.e)])
    assert np.allclose(out[2], [0.72593, 0.72593, 0.27407, 0.27407], atol=1e-4)
    assert np.allclose(W.sum(axis=1), 1) and W[0, 1] == 0 and W[1, 2] == 0


def test_cached_equals_uncached():
    m = TinyDecoder()
    a, za = greedy(m, [1, 2, 3, 4], 12, True)
    b, zb = greedy(m, [1, 2, 3, 4], 12, False)
    assert a == b
    assert max(float(np.abs(x - y).max()) for x, y in zip(za, zb)) < 1e-10


def test_gqa_mqa_shapes():
    rng = np.random.default_rng(0)
    for hkv in (8, 2, 1):
        att = Attention(32, 8, hkv, rng); c = KVCache()
        att(rng.normal(size=(5, 32)), c)
        assert c.K.shape == (hkv, 5, 4)
        assert c.nbytes(2) == 2 * hkv * 5 * 4 * 2


def test_decode_flops_growth():
    a = decode_flops(128, 4, 8, 2, 100, True)
    b = decode_flops(128, 4, 8, 2, 101, True)
    assert b - a == 4 * 4 * 8 * 16
    assert decode_flops(128, 4, 8, 2, 1000, False) > 100 * decode_flops(128, 4, 8, 2, 1000, True)


def test_kv_configs():
    assert C.DENSE_8B.bytes_per_token_unbounded(2) == 131072
    assert C.GPT_OSS_120B.bytes_per_token_unbounded(2) == 36864
    assert C.QWEN35_397B.bytes_per_token_unbounded(2) == 30 * 1024
    assert C.DEEPSEEK_V3.bytes_per_token_unbounded(2) == 70272
    # published checks
    assert abs(C.GEMMA4_31B.bytes_per_sequence(32768, 1) / 1e9 - C.GEMMA4_31B_REPORT_KV_32K_INT8_GB) < 0.02
    assert abs(C.DEEPSEEK_V32_STYLE.bytes_per_token_unbounded(2) * 2 ** 20 / 2 ** 30 - 83.9) < 0.05
    # sliding layers stop growing at the window
    g = C.GEMMA4_31B
    assert g.bytes_per_sequence(5000, 2) - g.bytes_per_sequence(4000, 2) == 1000 * 40960


def test_intensity():
    assert abs(K.ridge_point(989e12, 3.35e12) - 295.2) < 0.1
    assert K.decode_weight_intensity(32, 2) == 32
    assert K.gqa_decode_attention_intensity(64, 8, 2) == 8
    assert 240 < K.mla_decode_attention_intensity(128, 512, 64, 512, 2) < 243


def test_lab_outputs():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "ch08", "summary.json")
    if not os.path.exists(p):
        import pytest; pytest.skip("run labs/ch08/run_ch08.py first")
    s = json.load(open(p))
    assert s["same_tokens"] and s["cache_equivalence_max_diff"] < 1e-10
    assert abs(s["kv_32x16k_bf16_gb"]["8B-class dense, GQA (illustrative)"] - 68.72) < 0.01


def test_causal_window_pair_count_exact_at_large_context():
    assert K.causal_pairs(5) == 15
    assert K.causal_pairs(5,2) == 9
    assert K.causal_pairs(2,5) == 3
    assert K.causal_pairs(300000,1024) == 300000*1024-1024*1023//2
    assert K.causal_pairs(0,2) == 0


def test_invalid_causal_window():
    import pytest
    with pytest.raises(ValueError):K.causal_pairs(-1)
    with pytest.raises(ValueError):K.causal_pairs(100,0)
