"""Chapter 13: MLX formats, recipes, lazy toy, distributed arithmetic."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.mlxq import quant as MQ, lazy as LZ, dist as DS
from shlh.gguf import mix as X


def test_affine_endpoints_exact_and_error_bound():
    w = np.array([0.12, -0.31, 0.05, 0.47, -0.08, 0.22, -0.40, 0.18])
    s, beta, q, wh = MQ.affine_group(w, 4)
    assert abs(s - 0.058) < 1e-12 and q.min() == 0 and q.max() == 15
    assert np.abs(wh - w).max() <= s / 2 + 1e-12


def test_affine_bpw_and_more_bits_help():
    assert MQ.affine_bpw(4, 64) == 4.5 and MQ.affine_bpw(4, 32) == 5.0 and MQ.affine_bpw(8, 128) == 8.25
    r = np.random.default_rng(0); W = r.standard_normal((64, 256))
    e4 = np.abs(MQ.affine(W, 4, 64) - W).mean(); e5 = np.abs(MQ.affine(W, 5, 64) - W).mean()
    assert 1.7 < e4 / e5 < 2.4


def test_mxfp4_values_on_grid():
    r = np.random.default_rng(1); W = r.standard_normal((8, 64))
    wq = MQ.mxfp4(W)
    g = W.reshape(8, 2, 32); X_ = 2.0 ** (np.floor(np.log2(np.abs(g).max(2, keepdims=True))) - 2)
    vals = np.abs(wq.reshape(8, 2, 32) / X_)
    assert np.all(np.isin(np.round(vals, 6), MQ.E2M1))


def test_mixed_recipe_bits_8b():
    S8 = X.DenseShape("8B", 128256, 4096, 32, 14336, 32, 8, 128)
    b, n = MQ.plan_bpw(S8, "mixed_4_6")
    assert abs(b - 4.8819) < 1e-3
    assert MQ.recipe_bits("mixed_3_4", "output", -1, 32) == 4 and MQ.recipe_bits("mixed_2_6", "attn_q", 5, 32) == 2


def test_lazy_peak_is_about_half():
    pc = [r * n for _, _, _, r, n in X.DenseShape("8B", 128256, 4096, 32, 14336, 32, 8, 128).tensors()]
    ratio = LZ.init_then_load_peak(pc, lazy=True) / LZ.init_then_load_peak(pc, lazy=False)
    assert 0.45 < ratio < 0.5


def test_lazy_graph_defers_work():
    t = LZ.Tracker(); a = LZ.LazyArray.leaf(t, np.ones((4, 4))); b = (a @ a).tanh() + a
    assert t.ops_run == 0 and LZ.graph_size(b) == 4
    b.evaluate(); assert t.ops_run == 3


def test_tp_latency_dominates_small_messages():
    tp = DS.tp_comm_per_token(8192, 80, 2, 2, 80, 10)
    assert tp["allreduces"] == 160 and abs(tp["bytes"] - 160 * 16384) < 1e-6
    assert tp["t_latency_s"] > 10 * tp["t_bandwidth_s"]
