"""Executed CPU contract: exact alignment -> local SSE stub -> synthetic audio -> ledger.
No actual speech, model, device playback or network-egress measurement.
"""
import io,json,sys,wave,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.audio.alignment import Word,align,review_digest
from shlh.audio.contracts import Turn
from shlh.audio.bridge import prepare_transcript,summarise_reviewed,observe_file_playback
from shlh.audio.meeting import MeetingNotes,profile,digest
from shlh.audio.capture_evidence import capture_record
from shlh.audio.acceptance import evaluate_trials
from shlh.app.stub_server import StubState,serve

def silent_wav(frames):
    b=io.BytesIO()
    with wave.open(b,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(bytes(frames*2))
    return b.getvalue()

def main():
    doc=align([Word(0,.2,'Reconcile'),Word(.2,.4,' ledger'),Word(.5,.7,' Friday')],
        [Turn(0,.4,'a'),Turn(.45,.8,'b'),Turn(.55,.8,'a')],1.)
    doc['audio_seconds']=1.
    bridge=prepare_transcript(doc,review_digest(doc))
    stub=StubState([('',json.dumps({'items':[{'note':'Reconcile ledger.','evidence':'Reconcile ledger'}]}))],time_scale=0.0,reasoning_words=0)
    srv,port=serve(stub)
    try:
        app=MeetingNotes(f'http://127.0.0.1:{port}',profile('fixture','stub','fixture','m','t'))
        notes=summarise_reviewed(app,bridge,bridge.text_sha256)
        audio=app.synthesise(digest(notes),lambda _:silent_wav(1600));h=hashlib.sha256(audio).hexdigest()
        calls=[]; clock=iter([10.,10.125]).__next__
        obs=observe_file_playback(app,digest(notes),audio,calls.append,authorised=True,approved_audio_sha256=h,clock=clock)
        assert calls==[audio] and len(stub.log)==1
        capture=silent_wav(16000)
        a=dict(id='fixture',capture_sha256=hashlib.sha256(capture).hexdigest(),audio_sha256=h,notes_sha256=digest(notes),
            evidence_kind='SYNTHETIC_FIXTURE',calibration='invented sample markers; no measurement',calibration_accepted=True,
            capture_gap=False,quality_accepted=True,privacy_accepted=True,interruption_planned=False,interval_uncertainty_ms=2,
            samples=dict(speech_end=1600,endpoint=3200,asr_final=4800,draft_ready=6400,draft_approved=8000,first_audible=14400))
        row=capture_record(capture,a,review_digest(a),obs)
        score=evaluate_trials(['fixture','unrun-native'],[row,dict(id='unrun-native',status='NOT_EXECUTED')],max_response_ms=1000,max_stale_tail_ms=100)
        assert score['qualified']==0 and score['conditional_p95_ms'] is None
        result=dict(evidence='EXECUTED_CPU_STUB_AND_INVENTED_CAPTURE_ONLY',source_sha256=bridge.source_sha256,
            projection_sha256=bridge.text_sha256,group_labels=[json.loads(line)['speaker'] for line in bridge.text.splitlines()],
            loopback_requests=len(stub.log),synthesis_fixture_bytes=len(audio),software_observation=obs,
            synthetic_annotation=a,ledger=score)
        app.clear()
    finally:
        srv.shutdown();srv.server_close()
    p=ROOT/'runs/ch16/bridge.json';p.write_text(json.dumps(result,indent=2)+'\n');print(p.read_text())
if __name__=='__main__':main()
