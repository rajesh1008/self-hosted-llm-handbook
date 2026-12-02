"""T1 staged Apple Silicon experiment, NOT EXECUTED in authoring environment.
Run only on authorised synthetic speech. Pre-stage dependencies and models; no downloads here.
"""
import argparse, importlib.metadata as md, json, os, pathlib, platform, sys, time, wave
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.audio.alignment import words_from_mlx, align, model_manifest, review_digest, export_reviewed
from shlh.audio.contracts import Turn

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('wav','asr_model','diar_model','lock','scratch'): p.add_argument(key,type=pathlib.Path)
    p.add_argument('--language',required=True);p.add_argument('--authorised-synthetic',action='store_true');a=p.parse_args()
    if (platform.system(),platform.machine())!=('Darwin','arm64') or not a.authorised_synthetic or not sys.stdin.isatty() or not sys.stdout.isatty(): p.error('native Mac, private terminal and authorised fixture required')
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYANNOTE_METRICS_ENABLED='0')
    lock=json.loads(a.lock.read_text()); versions={k:md.version(k) for k in ('mlx-whisper','pyannote.audio','torch','numpy')}
    if versions['mlx-whisper']!='0.4.3' or versions['pyannote.audio']!='4.1.0': p.error('candidate package pins differ; revise the target procedure and tests before changing them')
    if versions!=lock['versions'] or model_manifest(a.asr_model)!=lock['asr_files'] or model_manifest(a.diar_model)!=lock['diar_files']: p.error('staged identity differs from reviewed lock')
    import numpy as np, torch, mlx_whisper
    from pyannote.audio import Pipeline
    with wave.open(str(a.wav),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(16000,1,2,'NONE'): p.error('require mono 16 kHz PCM16')
        n=w.getnframes();raw=w.readframes(n)
    if n<=0 or len(raw)!=n*2: p.error('empty or truncated WAV')
    signal=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
    t0=time.monotonic();result=mlx_whisper.transcribe(signal,path_or_hf_repo=str(a.asr_model.resolve()),language=a.language,word_timestamps=True,verbose=None,temperature=0.0);t1=time.monotonic()
    pipe=Pipeline.from_pretrained(str(a.diar_model.resolve()));t2=time.monotonic()
    output=pipe({'waveform':torch.from_numpy(signal.copy()).unsqueeze(0),'sample_rate':16000});t3=time.monotonic()
    turns=[Turn(float(t.start),float(t.end),str(speaker)) for t,speaker in output.speaker_diarization]
    doc=align(words_from_mlx(result,n/16000),turns,n/16000)
    doc.update(source='authorised synthetic fixture',language=a.language,model_lock_sha256=review_digest(lock),audio_seconds=n/16000)
    t4=time.monotonic()
    # The private operator reviews this exact draft, not a later reconstruction.
    print(json.dumps(doc,ensure_ascii=False,indent=2));d=review_digest(doc)
    if input('Approve exact draft for private export? Type '+d+': ').strip()!=d: raise SystemExit('No export')
    t5=time.monotonic()
    export_reviewed(doc,d,a.scratch)
    t6=time.monotonic()
    print(json.dumps({'asr_s':t1-t0,'diar_load_s':t2-t1,'diar_s':t3-t2,'alignment_s':t4-t3,'review_s':t5-t4,'export_s':t6-t5,'export_digest':d,'first_playable_audio_ms':None}))
if __name__=='__main__': main()
