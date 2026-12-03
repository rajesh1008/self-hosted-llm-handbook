import pytest
from shlh.rag.acceptance import Attempt
from shlh.rag.review import bind,digest,reconcile

def fixture():
    rows=[Attempt('one','en',True,True,'structural_candidate',2.0,{},1),Attempt('two','hi',True,True,'structural_candidate',3.0,{},1),Attempt('three','denied',False,False,'no_evidence',1.,{},0)]
    candidates={k:{'status':'needs_semantic_review','claims':[{'claim':k,'quote':k,'citation':'synthetic'}]} for k in ('one','two')}
    return rows,candidates

def record(rows,c,k,who,v):
    return {'case_id':k,'packet_digest':digest(c[k]),'run_digest':bind(rows,c),'reviewer':who,'verdict':v,'reason':'synthetic label'}

def run(rows,c,reviews):return reconcile(rows,c,reviews,scope='synthetic_fixture')

def test_pending_and_resolution():
    rows,c=fixture(); rs=[record(rows,c,'one','r1','fully_supported'),record(rows,c,'one','r2','fully_supported'),record(rows,c,'two','r1','incomplete'),record(rows,c,'two','r2','contradictory')]
    p=run(rows,c,rs);assert p['pending']=={'two':'unresolved_disagreement'} and p['metrics']['candidate_precision'] is None and p['exact_initial_agreement']==.5
    p=run(rows,c,rs+[record(rows,c,'two','r3','incomplete')]);assert p['metrics']['candidate_precision']==.5 and p['metrics']['correct_answer_coverage']==.5

def test_missing_and_duplicate_reviewer():
    rows,c=fixture();r=record(rows,c,'one','r1','fully_supported');assert run(rows,c,[r])['pending']['one']=='needs_two_reviews'
    with pytest.raises(ValueError,match='duplicate'):run(rows,c,[r,r])

def test_changed_candidate_invalidates_review():
    rows,c=fixture();r=record(rows,c,'one','r1','fully_supported');c['one']['claims'][0]['claim']='changed'
    with pytest.raises(ValueError,match='not bound'):run(rows,c,[r])

def test_candidate_missing_or_extra():
    rows,c=fixture();c.pop('two')
    with pytest.raises(ValueError,match='mismatch'):bind(rows,c)

def test_third_unrelated_verdict_stays_pending():
    rows,c=fixture();rs=[record(rows,c,'one','r1','fully_supported'),record(rows,c,'one','r2','unsupported'),record(rows,c,'one','r3','contradictory')];assert run(rows,c,rs)['pending']['one']=='unresolved_disagreement'
