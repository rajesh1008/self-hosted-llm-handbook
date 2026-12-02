from dataclasses import replace
import pytest
from shlh.rag.acceptance import Attempt,nearest_rank,summarise


def row(i,answerable=True,candidate=False,ms=10,reason='no_current_packet'):
    return Attempt(i,'fixture',answerable,candidate,reason,ms,{},int(candidate))


def test_nearest_rank_and_empty():
    assert nearest_rank([1,2,10,80],.95)==80
    assert nearest_rank([],.95) is None
    with pytest.raises(ValueError):nearest_rank([-1],.95)


def test_attempted_denominator_and_missing_adjudication():
    rs=[row('a',candidate=True),row('b',ms=100),row('c',False)]
    r=summarise(rs)
    assert r['attempts']==3 and r['p95_all_ms']==100 and r['p95_candidates_ms']==10
    assert r['correct_answer_coverage'] is None and r['adjudication_pending']==1
    assert summarise(rs,{'a':True})['correct_answer_coverage']==.5


def test_duplicate_and_forbidden_label():
    with pytest.raises(ValueError):summarise([row('a'),row('a')])
    with pytest.raises(ValueError):summarise([row('a',False,True)],{'a':True})
    with pytest.raises(ValueError):summarise([row('a')],{'a':False})


def test_no_candidates_not_perfect():
    r=summarise([row('a'),row('b',False)])
    assert r['candidate_precision'] is None and r['p95_candidates_ms'] is None and r['correct_answer_coverage']==0


def test_unknown_denominator():
    assert summarise([row('a')])['unsafe_candidate_rate'] is None


def test_real_cpu_control_paths():
    from pathlib import Path
    import importlib.util
    p=Path(__file__).resolve().parents[1]/'labs/ch17/run_acceptance.py'
    spec=importlib.util.spec_from_file_location('lab_acceptance',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    r=m.run(); rows={x['case_id']:x for x in r['rows']}
    assert rows['current']['candidate'] and rows['contradiction']['candidate']
    assert rows['late']['reason']=='deadline_exceeded' and not rows['late']['candidate']
    assert rows['revoked']['reason']=='packet_changed' and not rows['revoked']['candidate']
    assert rows['invalid-json']['reason']=='claim_contract_rejected'
    assert not rows['no-packet']['candidate'] and not rows['over-budget']['candidate']
    assert r['summary']['attempts']==8 and r['summary']['candidates']==2
