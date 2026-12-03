import numpy as np
import pytest
from shlh.mlxq import quant as Q, dist as D

def test_constant_and_zero_groups():
    s,b,q,hat=Q.affine_group(np.full(8,.5),4)
    assert s==0 and b==.5 and not q.any() and np.all(hat==.5)
    assert np.all(Q.affine(np.full((2,64),.5))==.5)
    assert not Q.nvfp4(np.zeros((2,16))).any()
    assert not Q.mxfp4(np.zeros((2,32))).any()

def test_underflow_scale_uses_stored_bias():
    a=np.linspace(0,1e-9,64).reshape(1,64)
    assert np.array_equal(Q.affine(a),np.zeros_like(a))

@pytest.mark.parametrize('x,b,g',[(np.zeros((2,63)),4,64),(np.ones((1,64))*np.nan,4,64),(np.empty((0,64)),4,64),(np.ones((1,64)),0,64),(np.ones((1,64)),4,0),(np.ones((1,64))*1e8,4,64)])
def test_reject_bad_affine(x,b,g):
    with pytest.raises(ValueError): Q.affine(x,b,g)

def test_tp_one_device_no_collectives():
    assert D.tp_comm_per_token(8192,80,1)['allreduces']==0
    assert D.tp_comm_per_token(8192,80,1)['t_total_s']==0
    assert D.tp_break_even_latency_us(39.375e9,614,8192,80,1) is None

def test_tp_break_even_includes_bandwidth():
    w=39.375e9;b=614
    us=D.tp_break_even_latency_us(w,b,8192,80,2)
    assert 99<us<100
    c=D.tp_comm_per_token(8192,80,2,latency_us=us)
    assert D.decode_time(w,b,2,c['t_total_s'])==pytest.approx(D.decode_time(w,b))
    assert D.tp_break_even_latency_us(w,b,8192,80,2,link_gbps=.01) is None

@pytest.mark.parametrize('p,bandwidth,latency',[(0,80,10),(2,0,10),(2,80,-1),(2,float('nan'),10)])
def test_communication_invalid(p,bandwidth,latency):
    with pytest.raises(ValueError): D.tp_comm_per_token(8192,80,p,link_gbps=bandwidth,latency_us=latency)
