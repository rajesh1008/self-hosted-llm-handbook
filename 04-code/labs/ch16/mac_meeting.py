"""T1 staged meeting CLI, NOT EXECUTED on Mac in the authoring environment.
Run only with authorised, non-client, locally staged test data in a private terminal.
Requires a pre-reviewed UTF-8 transcript or --aligned-json export from the ASR/diarisation lab, a local
OpenAI-compatible server and a pre-installed macOS voice. No microphone capture. Optional separately approved file playback, not physical latency measurement.
"""
import argparse, json, pathlib, platform, subprocess, sys, tempfile, os
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from shlh.audio.meeting import MeetingNotes, Review, digest, profile
from shlh.audio.alignment import review_digest
from shlh.audio.bridge import prepare_transcript, summarise_reviewed, observe_file_playback
from hashlib import sha256


def say_file(notes, voice, scratch):
    # Content is never passed in argv. Temporary files still create residual risk.
    with tempfile.TemporaryDirectory(dir=scratch, prefix='shlh-voice-') as d:
        base=pathlib.Path(d); source=base/'draft.txt'; output=base/'draft.aiff'
        fd=os.open(source, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            f.write('\n'.join(item['note'] for item in json.loads(notes)['items']) or 'No verified items.')
        subprocess.run(['/usr/bin/say','-v',voice,'-f',str(source),'-o',str(output)],
                       check=True, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if output.stat().st_size>25_000_000: raise ValueError('synthesis output too large')
        audio=output.read_bytes()
        if len(audio)<12 or audio[:4]!=b'FORM' or audio[8:12] not in (b'AIFF',b'AIFC'):
            raise ValueError('unexpected AIFF container')
        return audio


def play_private(audio, scratch):
    # Software invocation/return only; not acoustic onset or interruption evidence.
    with tempfile.TemporaryDirectory(dir=scratch, prefix='shlh-play-') as d:
        path=pathlib.Path(d)/'approved.aiff'
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f: f.write(audio)
        subprocess.run(['/usr/bin/afplay',str(path)],check=True,timeout=120,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('transcript',type=pathlib.Path); p.add_argument('--endpoint',required=True)
    p.add_argument('--model',required=True); p.add_argument('--engine',required=True)
    p.add_argument('--engine-version',required=True); p.add_argument('--model-digest',required=True)
    p.add_argument('--template-digest',required=True); p.add_argument('--voice',required=True)
    p.add_argument('--scratch',required=True,type=pathlib.Path)
    p.add_argument('--allow-private-scratch',action='store_true')
    p.add_argument('--aligned-json',action='store_true',help='consume exact reviewed export from mac_align.py')
    p.add_argument('--allow-playback',action='store_true',help='optional separately approved local file playback')
    a=p.parse_args()
    if platform.system()!='Darwin' or platform.machine()!='arm64': p.error('Apple Silicon Mac lab only')
    if not a.allow_private_scratch or not a.scratch.is_dir() or a.scratch.is_symlink() or a.scratch.stat().st_uid!=os.getuid() or a.scratch.stat().st_mode & 0o077:
        p.error('explicitly approve a non-synced private scratch directory (0700)')
    if not sys.stdin.isatty() or not sys.stdout.isatty(): p.error('private interactive terminal required')
    if a.transcript.stat().st_size>64000: p.error('transcript too large for this teaching path')
    text=a.transcript.read_text(encoding='utf-8')
    bridge=None
    if a.aligned_json:
        def unique_pairs(pairs):
            out={}
            for k,v in pairs:
                if k in out: raise ValueError("duplicate alignment JSON key")
                out[k]=v
            return out
        doc=json.loads(text,object_pairs_hook=unique_pairs)
        print('Review source alignment in full:\n'+json.dumps(doc,ensure_ascii=False,indent=2))
        expected=review_digest(doc)
        if input('Approve exact source alignment? Type '+expected+': ').strip()!=expected: return
        bridge=prepare_transcript(doc,expected); text=bridge.text
    app=MeetingNotes(a.endpoint,profile(a.model,a.engine,a.engine_version,a.model_digest,a.template_digest))
    try:
        print('REVIEW FINAL TRANSCRIPT (terminal scrollback may retain content):\n'+text)
        if input('Authorised processing of exactly this transcript? Type APPROVE: ')!='APPROVE': return
        draft=(summarise_reviewed(app,bridge,digest(text)) if bridge else app.summarise(text,Review(digest(text),True)))
        print('DRAFT (review semantic correctness and speaker/action attribution):\n'+draft)
        if input('Approve exactly this draft for temporary local file synthesis? Type SYNTHESISE: ')!='SYNTHESISE': return
        audio=app.synthesise(digest(draft),lambda n:say_file(n,a.voice,a.scratch))
        print(json.dumps({**app.metrics(),'audio_bytes':len(audio),'platform':platform.platform(),
                          'voice':a.voice,'evidence':'MAC_FILE_SYNTHESIS_ONLY_NOT_PLAYBACK_OR_EGRESS_PROOF'},indent=2))
        if a.allow_playback:
            audio_hash=sha256(audio).hexdigest()
            if input('Approve local audible playback in this private room? Type '+audio_hash+': ').strip()==audio_hash:
                observation=observe_file_playback(app,digest(draft),audio,lambda b:play_private(b,a.scratch),
                    authorised=True,approved_audio_sha256=audio_hash)
                print(json.dumps(observation,indent=2))
        del audio
    finally:
        app.clear()

if __name__=='__main__': main()
