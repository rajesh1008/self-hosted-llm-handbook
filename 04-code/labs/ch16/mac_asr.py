"""T1 NOT EXECUTED in authoring environment. Local file ASR, no auto model download.
Outputs metrics only by default; no transcript, personal identifiers or audio saved.
"""
import argparse, hashlib, importlib.metadata, json, os, pathlib, platform, sys, time, wave
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shlh.audio.contracts import corpus_wer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('wav', type=pathlib.Path)
    p.add_argument('model_dir', type=pathlib.Path)
    p.add_argument('--language', required=True)
    p.add_argument('--reference', type=pathlib.Path)
    p.add_argument('--repeats', type=int, default=3)
    a=p.parse_args()
    if platform.system()!='Darwin' or platform.machine()!='arm64':
        p.error('this T1 path requires native Apple Silicon macOS Python')
    if not a.model_dir.is_dir() or a.repeats<1:
        p.error('provide a pre-staged local model directory and positive repeats')
    with wave.open(str(a.wav),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(16000,1,2):
            p.error('provide 16 kHz mono PCM16 WAV')
        duration=w.getnframes()/w.getframerate()
    if duration<=0: p.error('empty recording')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    import mlx_whisper
    model_manifest = {}
    for f in sorted(a.model_dir.rglob('*')):
        if f.is_file():
            with f.open('rb') as handle:
                model_manifest[str(f.relative_to(a.model_dir))] = hashlib.file_digest(handle,'sha256').hexdigest()
    if not model_manifest: p.error('empty model directory')
    runs=[]
    for i in range(a.repeats):
        start=time.perf_counter()
        result=mlx_whisper.transcribe(str(a.wav), path_or_hf_repo=str(a.model_dir.resolve()), language=a.language, word_timestamps=True, verbose=None, temperature=0.0)
        seconds=time.perf_counter()-start
        row={'trial':i+1,'phase':'first_call' if i==0 else 'subsequent_call','wall_seconds':seconds,'audio_seconds':duration,'rtf':seconds/duration,'segment_count':len(result['segments'])}
        if a.reference:
            errors,n,wer=corpus_wer([(a.reference.read_text(encoding='utf-8'),result['text'])])
            row.update(errors=errors,reference_words=n,wer=wer)
        runs.append(row)
    print(json.dumps({'status':'LOCAL_RUN','platform':platform.platform(),'machine':platform.machine(),'mlx_whisper_version':importlib.metadata.version('mlx-whisper'),'python':platform.python_version(),'model_file_hashes':model_manifest,'language':a.language,'runs':runs,'limitations':'File-level ASR wall time; not live endpoint latency, no egress proof.'},indent=2))

if __name__=='__main__': main()
