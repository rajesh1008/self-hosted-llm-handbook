import pytest
from shlh.rag.qualification import Gold,evaluate,paired_complete_counts,zero_event_upper
f=frozenset
G=[Gold('a','en',(f({'a1'}),f({'a2','a2alt'})),f({'a1','a2','a2alt','irrelevant'})),Gold('b','deny',(),f())]

def test_alternative_and_partial():
    a=evaluate(G,{'a':['a1','irrelevant'],'b':[]},2)
    b=evaluate(G,{'a':['a1','a2alt'],'b':[]},2)
    assert a['macro_facet_recall']==.5 and a['qualifier_complete_rate']==0
    assert b['macro_facet_recall']==1 and b['qualifier_complete_rate']==1
    assert paired_complete_counts(a,b)['delta']==1

def test_forbidden_beyond_cutoff():
    r=evaluate(G,{'a':['a1','a2','secret'],'b':[]},2)
    assert r['ineligible_query_rate']==.5 and r['qualifier_complete_rate']==0

def test_unanswerable_denominator():
    r=evaluate(G,{'a':[],'b':['secret']},2)
    assert r['unanswerable_nonempty_rate']==1 and r['ineligible_query_rate']==.5

@pytest.mark.parametrize('results',[{'a':[]},{'a':['a1','a1'],'b':[]},{'a':[],'b':[],'c':[]}])
def test_bad_cohort(results):
    with pytest.raises(ValueError):evaluate(G,results,2)

def test_bad_gold():
    with pytest.raises(ValueError):Gold('a','en',(f({'secret'}),),f({'a1'}))

def test_zero_event_bound():
    assert zero_event_upper(1)==pytest.approx(.95)
    assert zero_event_upper(299)<.01<zero_event_upper(298)
    with pytest.raises(ValueError):zero_event_upper(0)

def test_mismatched_cutoff():
    a=evaluate(G,{'a':[],'b':[]},1);b=evaluate(G,{'a':[],'b':[]},2)
    with pytest.raises(ValueError):paired_complete_counts(a,b)

def test_same_size_changed_gold_rejected():
    a=evaluate(G,{'a':[],'b':[]},2)
    other=[Gold('a','en',(f({'a1'}),f({'a2'})),G[0].eligible),G[1]]
    b=evaluate(other,{'a':[],'b':[]},2)
    with pytest.raises(ValueError):paired_complete_counts(a,b)
