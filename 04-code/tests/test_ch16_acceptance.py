import pytest
from shlh.audio.acceptance import evaluate_trials
from shlh.audio.contracts import PlaybackFence


def event(i='a', **kw):
    return dict(id=i,status='COMPLETE',evidence='CALIBRATED_AUDIBLE_CAPTURE',same_clock=True,
                capture_gap=False,speech_end_ms=100,endpoint_ms=200,asr_final_ms=300,
                draft_ready_ms=450,draft_approved_ms=550,first_audible_ms=900,
                quality_accepted=True,privacy_accepted=True,interruption_planned=False,**kw)


def score(records, ids=('a',)):
    return evaluate_trials(ids,records,max_response_ms=1000,max_stale_tail_ms=100)


def test_denominator_includes_missing_and_cancelled():
    r=score([event(),{'id':'b','status':'CANCELLED'}],('a','b','c'))
    assert r['qualified_fraction']==1/3 and r['conditional_p95_ms']==800
    assert r['rows'][0]['human_review_ms']==100 and r['rows'][0]['approved_to_audible_ms']==350

@pytest.mark.parametrize('field,value,reason',[('evidence','FILE_RENDER','not_audible_evidence'),('same_clock',False,'unverified_clock'),('capture_gap',True,'gap_or_unknown'),('asr_final_ms',1000,'invalid_order'),('first_audible_ms',None,'missing_timing'),('quality_accepted',False,'quality_or_privacy'),('first_audible_ms',1200,'response_budget')])
def test_unqualified(field,value,reason):
    e=event();e[field]=value
    assert score([e])['rows'][0]['verdict']==reason


def test_interrupt_stale_tail():
    e=event();e.update(interruption_planned=True,interruption_ms=950,last_stale_audible_ms=1100)
    assert score([e])['rows'][0]['verdict']=='stale_audio_budget'
    e['last_stale_audible_ms']=980
    assert score([e])['qualified']==1


def test_duplicate_trial_rejected():
    with pytest.raises(ValueError): score([event(),event()])


def test_fence_backpressure_and_interrupt():
    f=PlaybackFence(max_bytes=4)
    assert f.try_enqueue(0,b'abcd')=='accepted'
    assert f.try_enqueue(0,b'e')=='full'
    assert f.queued_bytes==4
    assert f.dequeue()==b'abcd' and f.queued_bytes==0
    assert f.try_enqueue(0,b'x')=='accepted'
    f.interrupt()
    assert f.queued_bytes==0 and f.try_enqueue(0,b'y')=='stale' and f.dequeue() is None
