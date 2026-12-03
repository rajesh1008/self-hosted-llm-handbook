import io, wave, hashlib
import pytest
from shlh.audio.alignment import review_digest
from shlh.audio.capture_evidence import capture_record
from shlh.audio.acceptance import evaluate_trials


def sample():
    buffer=io.BytesIO()
    with wave.open(buffer,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(bytes(32000))
    data=buffer.getvalue()
    software=dict(status='COMPLETE_SOFTWARE_ONLY',evidence='SOFTWARE_PLAYBACK_INVOCATION_ONLY',audio_sha256='fixture-audio',notes_sha256='fixture-notes')
    a=dict(id='t',capture_sha256=hashlib.sha256(data).hexdigest(),audio_sha256='fixture-audio',notes_sha256='fixture-notes',
        evidence_kind='SYNTHETIC_FIXTURE',calibration='invented indices; not device capture',calibration_accepted=True,
        capture_gap=False,quality_accepted=True,privacy_accepted=True,interruption_planned=False,interval_uncertainty_ms=2,
        samples=dict(speech_end=1600,endpoint=3200,asr_final=4800,draft_ready=6400,draft_approved=8000,first_audible=14400))
    return data,a,software


def test_synthetic_never_qualifies_as_audible():
    data,a,s=sample();r=capture_record(data,a,review_digest(a),s)
    assert r['first_audible_ms']==900 and r['evidence']=='SYNTHETIC_CAPTURE'
    assert evaluate_trials(['t'],[r],max_response_ms=1000,max_stale_tail_ms=100)['qualified']==0

@pytest.mark.parametrize('mutate',[lambda a:a.update(audio_sha256='different'),lambda a:a['samples'].update(first_audible=16000),lambda a:a.update(interval_uncertainty_ms=-1),lambda a:a.update(capture_sha256='wrong')])
def test_mismatched_identity_or_timing_rejected(mutate):
    data,a,s=sample();mutate(a)
    with pytest.raises(ValueError): capture_record(data,a,review_digest(a),s)


def test_approval_stale():
    data,a,s=sample();h=review_digest(a);a['calibration_accepted']=False
    with pytest.raises(PermissionError): capture_record(data,a,h,s)


def test_uncertainty_deadline_boundary():
    # Exercise scorer using fabricated records only, never evidence of a device.
    data,a,s=sample();r=capture_record(data,a,review_digest(a),s)
    r['evidence']='CALIBRATED_AUDIBLE_CAPTURE'
    assert evaluate_trials(['t'],[r],max_response_ms=801,max_stale_tail_ms=100)['rows'][0]['verdict']=='response_budget'
    assert evaluate_trials(['t'],[r],max_response_ms=802,max_stale_tail_ms=100)['qualified']==1
