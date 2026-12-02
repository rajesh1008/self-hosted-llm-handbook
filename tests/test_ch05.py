"""Tests for Chapter 5: the open-weight tracker arithmetic."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.field.tracker import (bits_per_weight, weight_bytes, gpus_for_weights, moe_split, moe_params_read,
                                decode_ceiling_tps, kv_bytes_per_token, origin_gates, implied_frontier_rate, Entry, OriginPolicy)
from shlh.synth import field_snapshot as F


def test_effective_bits():
    assert bits_per_weight("MXFP4") == 4.25
    assert bits_per_weight("NVFP4") == 4.5
    assert bits_per_weight("BF16") == 16


def test_weight_bytes_by_hand():
    assert weight_bytes(117e9, "MXFP4") == 117e9 * 4.25 / 8
    assert gpus_for_weights(1000e9, "MXFP4", 80) == 8     # 531.25 GB over 72 GB usable
    assert gpus_for_weights(30.7e9, "BF16", 80) == 1


def test_moe_split_recovers_total_and_active():
    s, r = moe_split(25.2, 3.8, 128, 8)
    assert math.isclose(s + r, 25.2)
    assert math.isclose(s + r * 8 / 128, 3.8)


def test_moe_reads_active_at_batch_one_and_tend_to_total():
    assert math.isclose(moe_params_read(2800, 104, 896, 16, 1), 104)
    assert moe_params_read(2800, 104, 896, 16, 4096) > 0.999 * 2800
    a = [moe_params_read(25.2, 3.8, 128, 8, b) for b in (1, 2, 4, 8, 16)]
    assert all(x < y for x, y in zip(a, a[1:]))


def test_decode_ceiling_hand_check():
    assert round(decode_ceiling_tps(3.8e9, "BF16", 3.35, 1)) == 441


def test_kv_70b():
    assert kv_bytes_per_token(80, 8, 128, 2) == 327_680


def test_origin_gates_separate_questions():
    e = Entry("x", "f", "DeepSeek", "CN", "not stated", "unknown", "moe", 284, 13)
    g = origin_gates(e, OriginPolicy("p", banned_publishers={"DeepSeek"}))
    assert g["origin"][0] == "fail" and g["licence"][0] == "unknown"
    assert g["runtime"][0] == "test" and g["behaviour"][0] == "test"
    g2 = origin_gates(e, OriginPolicy("q"))
    assert g2["origin"][0] == "pass"


def test_snapshot_fields_have_sources():
    for e in F.ENTRIES:
        assert e.sources, e.key
        if e.active_b is not None and e.total_b is not None:
            assert e.active_b <= e.total_b


def test_gap_rate():
    assert implied_frontier_rate(8, 4) == 2.0
