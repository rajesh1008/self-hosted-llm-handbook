import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.mac import capacity as M
from shlh.synth import mac_data as D
from shlh.synth import attn_configs as C

GB = 1e9
MODEL = {m.name: m for m in D.MODELS}


def test_formats_bits():
    assert M.MAC_FORMATS["MLX 4-bit (g64)"] == 4.5 and M.MAC_FORMATS["MXFP4 (g32)"] == 4.25
    assert M.MAC_FORMATS["MLX 8-bit (g64)"] == 8.5


def test_gpt_oss_weights_match_checkpoint():
    # S-0121 Table 1: checkpoints 60.8 GiB and 12.8 GiB
    for name, gib in D.GPT_OSS_CHECKPOINT_GIB.items():
        w = MODEL[name].weight_bytes("MXFP4 (g32)")
        assert abs(w - gib * 2 ** 30) / (gib * 2 ** 30) < 0.01


def test_dense_read_equals_weights_and_moe_batch_limit():
    m = MODEL["70B-class dense"]
    assert m.read_bytes("MLX 4-bit (g64)", 8) == m.weight_bytes("MLX 4-bit (g64)")
    g = MODEL["Gemma 4 26B-A4B"]
    b1, binf = g.read_bytes("MLX 4-bit (g64)", 1), g.read_bytes("MLX 4-bit (g64)", 10_000)
    assert abs(b1 - 3.8e9 * 4.5 / 8) / b1 < 1e-9
    assert abs(binf - g.weight_bytes("MLX 4-bit (g64)")) / binf < 1e-6


def test_fit_two_sided():
    g31 = MODEL["Gemma 4 31B"]
    assert M.fit(g31, "MLX 4-bit (g64)", 24, 32768).verdict == "does not fit"
    assert M.fit(g31, "MLX 4-bit (g64)", 24, 32768, limit_gb=22.528).verdict == "fits GPU limit, starves macOS"
    assert M.fit(g31, "MLX 4-bit (g64)", 48, 32768).verdict == "fits"


def test_70b_on_128():
    m = MODEL["70B-class dense"]
    assert M.max_sequences(m, "MLX 4-bit (g64)", 128, 32768) == 5
    per, agg, ms = M.decode_ceiling(m, "MLX 4-bit (g64)", 614, 0)
    assert abs(per - 614e9 / (70e9 * 4.5 / 8)) < 1e-9


def test_ceiling_and_achieved():
    size = 3.56 * 2 ** 30
    assert abs(614e9 / size - 160.6) < 0.1
    assert abs(M.achieved_bandwidth(119.92, size) / 614 - 0.747) < 0.001
    assert abs(M.achieved_compute(3219.99, 6.74e9) / 1e12 - 43.4) < 0.05


def test_lab_outputs_if_run():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "ch09", "summary.json")
    if not os.path.exists(p):
        import pytest; pytest.skip("lab not run")
    s = json.load(open(p))
    assert s["seq70b_32k_128gb"] == 5 and abs(s["planning_efficiency"] - 0.791) < 0.001


def test_growth_traffic_matches_explicit_sum():
    assert M.decode_traffic_growing(39_375_000_000,327680,32768,1024)==sum(39_375_000_000+327680*(32768+i) for i in range(1024))


def test_context_admission():
    import pytest
    assert M.reserve_context(32768,1024,65536)==33792
    with pytest.raises(ValueError):M.reserve_context(32768,1024,32768)
    with pytest.raises(ValueError):M.reserve_context(-1,10,100)
