"""Run the synthetic loopback integration and DSP contracts; no real model."""
import json, sys, io, wave
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shlh.audio.meeting import MeetingNotes, Review, digest, profile
from shlh.audio.streaming import Decimator48To16, EndpointDetector
from shlh.app.stub_server import StubState, serve


def synthetic_audio(_):
    # Valid silent WAV container; this is deliberately NOT speech synthesis.
    target = io.BytesIO()
    with wave.open(target, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b'\0\0'*1600)
    return target.getvalue()


def main():
    transcript = 'S0: Reconcile the synthetic ledger by Friday. S1: I will check it.'
    answer = json.dumps({'items':[{'note':'Check the ledger by Friday.', 'evidence':'Reconcile the synthetic ledger by Friday.'}]})
    state = StubState([('',answer)], time_scale=0.0, reasoning_words=0)
    srv, port = serve(state)
    try:
        app = MeetingNotes(f'http://127.0.0.1:{port}', profile('fixture-model','stub','fixture','fixture-model-digest','fixture-template-digest'))
        try: app.summarise(transcript, Review(digest(transcript), False))
        except PermissionError: pass
        assert len(state.log)==0
        draft = app.summarise(transcript, Review(digest(transcript), True))
        audio = app.synthesise(digest(draft), synthetic_audio)
        with wave.open(io.BytesIO(audio), 'rb') as w: frames=w.getnframes(); hz=w.getframerate()
        report = app.metrics(); app.clear()
        assert app.notes is None and len(state.log)==1
    finally:
        srv.shutdown(); srv.server_close()
    t=np.arange(48000)/48000
    lo=Decimator48To16().push(np.sin(2*np.pi*1000*t))[100:]
    hi=Decimator48To16().push(np.sin(2*np.pi*11000*t))[100:]
    d=EndpointDetector(3,2,20)
    events=[e.__dict__ for v in [True,False,True,True,True,False,True,False,False] if (e:=d.push(v))]
    report.update(evidence='CPU_SYNTHETIC_LOOPBACK_AND_DSP_NOT_SPEECH_OR_MODEL_BENCHMARK', request_count=len(state.log),
        fixture_wav_frames=frames,fixture_wav_hz=hz, fixture_wav_bytes=len(audio),
        fir_delay_input_samples=Decimator48To16().delay_samples,
        fir_passband_1khz_rms=float(np.sqrt(np.mean(lo**2))),fir_stopband_11khz_rms=float(np.sqrt(np.mean(hi**2))),endpoint_events=events)
    (ROOT/'runs/ch16/meeting.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
