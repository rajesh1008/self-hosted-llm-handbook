import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from shlh.audio.meeting import MeetingNotes, Review, digest, profile, validate_notes, local_endpoint
from shlh.app.stub_server import StubState, serve

TRANSCRIPT = 'S0: Reconcile the synthetic ledger by Friday. S1: I will check it.'
ANSWER = json.dumps({'items':[{'note':'Check the ledger by Friday.', 'evidence':'Reconcile the synthetic ledger by Friday.'}]})

@pytest.fixture
def meeting():
    state = StubState([('', ANSWER)], time_scale=0.0, reasoning_words=0)
    srv, port = serve(state)
    p = profile('fixture-model','stub','fixture','fixture-model-digest','fixture-template-digest')
    try:
        yield MeetingNotes(f'http://127.0.0.1:{port}', p), state
    finally:
        srv.shutdown(); srv.server_close()


def test_review_gate_before_network(meeting):
    m, s = meeting
    with pytest.raises(PermissionError): m.summarise(TRANSCRIPT, Review(digest(TRANSCRIPT), False))
    with pytest.raises(PermissionError): m.summarise(TRANSCRIPT+' changed', Review(digest(TRANSCRIPT), True))
    with pytest.raises(PermissionError): m.summarise(TRANSCRIPT, Review(digest(TRANSCRIPT), "true"))
    assert not s.log


def test_real_loopback_stub_and_second_approval(meeting):
    m, s = meeting
    draft = m.summarise(TRANSCRIPT, Review(digest(TRANSCRIPT), True))
    assert json.loads(draft) == json.loads(ANSWER) and len(s.log) == 1
    called = []
    def synth(x): called.append(x); return b'fixture bytes, not audio'
    with pytest.raises(PermissionError): m.synthesise('wrong', synth)
    assert not called
    assert m.synthesise(digest(draft), synth) == b'fixture bytes, not audio'
    assert called == [draft]
    assert m.metrics()['first_played_audio_ms'] is None
    assert TRANSCRIPT not in json.dumps(m.metrics())
    with pytest.raises(RuntimeError): m.summarise(TRANSCRIPT, Review(digest(TRANSCRIPT), True))
    m.clear()
    with pytest.raises(PermissionError): m.synthesise(digest(draft), synth)

@pytest.mark.parametrize('url', ['http://localhost:1234','https://127.0.0.1:1234','http://127.0.0.1:1234.evil.org','http://127.0.0.1:1234/a','http://u@127.0.0.1:1234'])
def test_endpoint_rejects_ambiguity(url):
    with pytest.raises(ValueError): local_endpoint(url)

@pytest.mark.parametrize('text', ['{"items":[],"items":[]}', '{"items":[{"note":"x","evidence":"not in source"}]}','{"items":[{"note":"x","evidence":""}]}','{"items":true}'])
def test_rejects_bad_note_evidence(text):
    with pytest.raises(ValueError): validate_notes(text, TRANSCRIPT)
