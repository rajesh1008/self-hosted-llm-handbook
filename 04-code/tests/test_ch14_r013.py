import numpy as np
import pytest
from shlh.gen import chain as C, constrain as G, profile as P

@pytest.mark.parametrize('z', [[], [float('-inf')], [float('nan'), 1], [float('inf'), 1], [[1,2]]])
def test_invalid_logits_reject_even_greedy(z):
    with pytest.raises(ValueError): C.distribution(z, {'temperature':0}, C.ORDERS['llama.cpp'])

def test_tiny_temperature_no_positive_overflow():
    assert C.distribution([100,99,-np.inf], {'temperature':1e-310}, C.ORDERS['temperature-first']).tolist()==[1,0,0]

@pytest.mark.parametrize('settings',[{'temperature':-1},{'temperature':float('nan')},{'top_k':1.5},{'top_p':0},{'min_p':1.01}])
def test_invalid_settings(settings):
    with pytest.raises(ValueError): C.distribution([2,1], settings, C.ORDERS['llama.cpp'])

def test_draw_never_falls_into_mask():
    assert C.draw([0,.9999999999999,0], np.nextafter(1.,0.))==1
    with pytest.raises(ValueError): C.draw([.5,.5],1)

def test_zero_legal_mass_and_incomplete_are_failures():
    with pytest.raises(ValueError): G.greedy_constrained(lambda _: {G.OPEN:0.}, G.TriageGrammar())
    with pytest.raises(ValueError): G.greedy_constrained(G.toy_model('percent'), G.TriageGrammar(),max_steps=1)
    with pytest.raises(ValueError): G.exact_conditional({():{'x':0.}}, {('x',)})

def test_replay_requires_fields():
    assert P.replay_compare({}, {}, ['queue']) == ('different',['queue'])
    assert P.replay_compare({'queue':None},{},['queue']) == ('different',['queue'])
    with pytest.raises(ValueError): P.replay_compare({}, {}, [])
