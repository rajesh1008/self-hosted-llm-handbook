import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from shlh.audio.streaming import Decimator48To16, EndpointDetector, Endpoint


def test_arbitrary_chunks_preserve_filter_and_phase():
    rng = np.random.default_rng(16)
    x = rng.normal(size=19731)
    whole = Decimator48To16().push(x)
    d = Decimator48To16()
    chunks = np.split(x, [1, 2, 9, 47, 160, 999, 1007, 7777])
    np.testing.assert_allclose(np.concatenate([d.push(c) for c in chunks]), whole, atol=1e-13)
    assert len(whole) == (len(x)+2)//3


def test_alias_suppression_and_passband():
    t = np.arange(48000)/48000
    low = Decimator48To16().push(np.sin(2*np.pi*1000*t))[100:]
    high = Decimator48To16().push(np.sin(2*np.pi*11000*t))[100:]
    assert 0.69 < np.sqrt(np.mean(low**2)) < 0.73
    assert np.sqrt(np.mean(high**2)) < .005


def test_reset_restarts_phase_and_state():
    x = np.arange(19, dtype=float)
    d = Decimator48To16(); expected = d.push(x)
    d.push(np.ones(8)); d.reset()
    np.testing.assert_array_equal(d.push(x), expected)
    with pytest.raises(ValueError): d.push([np.nan])


def test_endpoint_hold_noise_and_final_flush():
    d = EndpointDetector(3, 2, 20)
    events = [e for v in [True, False, True, True, True, False, True, False, False, True, True, True] if (e:=d.push(v))]
    assert events == [Endpoint(2,9,'silence')]
    assert d.flush() == Endpoint(9,12,'end_of_input')
    assert d.flush() is None


def test_endpoint_duration_cap():
    d = EndpointDetector(2, 3, 4)
    events = [e for _ in range(9) if (e:=d.push(True))]
    assert events == [Endpoint(0,4,'duration_limit'), Endpoint(4,8,'duration_limit')]
