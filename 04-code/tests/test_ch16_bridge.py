import json,sys,hashlib
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from shlh.audio.alignment import align, Word, review_digest
from shlh.audio.contracts import Turn
from shlh.audio.bridge import prepare_transcript, summarise_reviewed, observe_file_playback
from shlh.audio.meeting import MeetingNotes, profile, digest
from shlh.app.stub_server import StubState, serve

def fixture():
    d=align([Word(0,.2,'Reconcile'),Word(.2,.4,' ledger'),Word(.5,.7,' Friday')],
            [Turn(0,.4,'alice'),Turn(.45,.8,'bob'),Turn(.55,.8,'alice')],1.)
    d['audio_seconds']=1.
    return d

def test_groups_reconstruct_exact_words_and_uncertainty():
    d=fixture(); b=prepare_transcript(d,review_digest(d)); rows=[json.loads(x) for x in b.text.splitlines()]
    assert ''.join(x['text'] for x in rows)==''.join(w['text'] for w in d['words'])
    assert rows[0]['speaker']=='S01' and rows[-1]['speaker']=='UNKNOWN' and rows[-1]['overlap'] is True
    assert b.source_sha256==review_digest(d) and b.text_sha256==digest(b.text)

@pytest.mark.parametrize('field,value',[('speaker','person'),('start',float('inf')),('end',1.1),('overlap','false'),('speaker','S99')])
def test_bad_alignment_rejected(field,value):
    d=fixture(); d['words'][-1][field]=value
    with pytest.raises(ValueError): prepare_transcript(d,review_digest(d))

def test_changed_alignment_denied():
    d=fixture(); h=review_digest(d); d['words'][0]['text']='different'
    with pytest.raises(PermissionError): prepare_transcript(d,h)

def test_loopback_bridge_and_playback_boundary():
    d=fixture(); b=prepare_transcript(d,review_digest(d))
    answer=json.dumps({'items':[{'note':'Reconcile ledger.','evidence':'Reconcile ledger'}]})
    state=StubState([('',answer)],time_scale=0.0,reasoning_words=0); srv,port=serve(state)
    try:
        app=MeetingNotes(f'http://127.0.0.1:{port}',profile('fixture','stub','fixture','m','t'))
        with pytest.raises(PermissionError): summarise_reviewed(app,b,'wrong')
        assert not state.log
        notes=summarise_reviewed(app,b,b.text_sha256); assert len(state.log)==1
        audio=app.synthesise(digest(notes),lambda _:b'fixture-not-speech')
        h=hashlib.sha256(audio).hexdigest(); calls=[]
        for flag,ah in [(False,h),(True,'wrong')]:
            with pytest.raises(PermissionError): observe_file_playback(app,digest(notes),audio,calls.append,authorised=flag,approved_audio_sha256=ah)
        assert not calls
        clock=iter([10.,10.125]).__next__
        r=observe_file_playback(app,digest(notes),audio,calls.append,authorised=True,approved_audio_sha256=h,clock=clock)
        assert calls==[audio] and r['call_duration_ms']==125 and r['first_audible_ms'] is None
        assert r['evidence']=='SOFTWARE_PLAYBACK_INVOCATION_ONLY'
    finally:
        srv.shutdown(); srv.server_close()


def test_evidence_is_decoded_spoken_text_not_json_metadata():
    from shlh.audio.meeting import validate_notes
    spans=('She said "yes".',)
    b=json.dumps({'text':spans[0],'speaker':'S01'})
    obj=json.dumps({'items':[{'note':'Confirmed','evidence':'"yes"'}]})
    assert validate_notes(obj,b,evidence_spans=spans)['items'][0]['evidence']=='"yes"'
    with pytest.raises(ValueError): validate_notes(json.dumps({'items':[{'note':'bad','evidence':'speaker'}]}),b,evidence_spans=spans)


def test_audio_digest_binds_synthesis_and_clearing():
    d=fixture(); b=prepare_transcript(d,review_digest(d)); state=StubState([('',json.dumps({'items':[]}))],time_scale=0.0,reasoning_words=0)
    srv,port=serve(state)
    try:
        app=MeetingNotes(f'http://127.0.0.1:{port}',profile('fixture','stub','fixture','m','t'))
        notes=summarise_reviewed(app,b,b.text_sha256); audio=app.synthesise(digest(notes),lambda _:b'audio-one')
        changed=b'audio-two'; calls=[]
        with pytest.raises(PermissionError): observe_file_playback(app,digest(notes),changed,calls.append,authorised=True,approved_audio_sha256=hashlib.sha256(changed).hexdigest())
        assert not calls
        app.clear(); assert app.audio_digest is None
    finally: srv.shutdown(); srv.server_close()
