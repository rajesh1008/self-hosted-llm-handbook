from datetime import date
from dataclasses import replace
import pytest
from shlh.rag.policy_eval import EffectivePolicy,select_effective,evaluate_attempts
from shlh.rag.core import Document


def setup():
    old=Document('travel','india',1,'Travel','Hotel limit 6000.',frozenset({'staff'}))
    new=replace(old,revision=2,body='Hotel limit 8000.')
    return EffectivePolicy(old,date(2026,1,1),None,'travel'),EffectivePolicy(new,date(2026,12,1),None,'travel')


def test_temporal_selection():
    old,new=setup()
    assert select_effective([old,new],'india','staff',date(2026,11,30))==[old.document]
    assert select_effective([old,new],'india','staff',date(2026,12,1))==[new.document]


def test_restricted_current_no_fallback():
    old,new=setup();new=replace(new,document=replace(new.document,roles=frozenset({'audit'})))
    assert select_effective([old,new],'india','staff',date(2026,12,2))==[]
    assert select_effective([old,new],'india','audit',date(2026,12,2))==[new.document]


def test_equal_date_conflict_abstains():
    old,new=setup();new=replace(new,effective=old.effective)
    assert select_effective([old,new],'india','staff',date(2026,12,2))==[]


def test_other_tenant_and_expired():
    old,new=setup();new=replace(new,document=replace(new.document,tenant='eu'))
    old=replace(old,expires=date(2026,12,1))
    assert select_effective([old,new],'india','staff',date(2026,12,1))==[]


def test_undefined_denominators():
    x=evaluate_attempts([{'answerable':False,'released':False,'fully_supported':False}])
    assert x['release_precision'] is None and x['correct_answer_rate'] is None and x['unsafe_release_rate']==0


def test_invalid_gold():
    with pytest.raises(ValueError):evaluate_attempts([{'answerable':False,'released':True,'fully_supported':True}])


def test_expired_latest_does_not_resurrect_old():
    old,new=setup();new=replace(new,expires=date(2026,12,2))
    assert select_effective([old,new],'india','staff',date(2026,12,2))==[]
