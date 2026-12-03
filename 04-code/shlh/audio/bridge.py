"""Review-bound alignment adapter and playback observation boundary.
No model inference or physical timing is performed here.
"""
from dataclasses import dataclass
from math import isfinite
import json, re, time
from .alignment import canonical_bytes, review_digest
from .meeting import Review, digest
from hashlib import sha256

@dataclass(frozen=True)
class TranscriptBridge:
    source_sha256: str
    text: str
    text_sha256: str


def prepare_transcript(document, approved_sha256):
    """Exact approved alignment -> deterministic labelled JSON lines.

    Preserve words verbatim, with anonymous speakers and uncertainty. No silent
    truncation, joining across speakers, or re-attribution. A second review
    authorises submission of the exact representation to the model.
    """
    # Freeze the content before checking the digest and consuming it.
    frozen=json.loads(canonical_bytes(document))
    if review_digest(frozen)!=approved_sha256:
        raise PermissionError('alignment review does not match payload')
    words=frozen.get('words'); duration=frozen.get('audio_seconds')
    if not isinstance(words,list) or not words or len(words)>16000:
        raise ValueError('require bounded nonempty word inventory')
    if not isinstance(duration,(int,float)) or isinstance(duration,bool) or not isfinite(duration) or duration<=0:
        raise ValueError('require finite positive recording duration')
    last=-1
    for i,w in enumerate(words):
        if not isinstance(w,dict) or set(w)!={'start','end','text','speaker','overlap'}:
            raise ValueError('invalid word record')
        a,b=w['start'],w['end']; s=w['speaker']; t=w['text']; overlap=w['overlap']
        if (not all(isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) for x in (a,b))
                or not 0<=a<b<=duration or a<last): raise ValueError('invalid word interval')
        if not isinstance(s,str) or not (s=='UNKNOWN' or re.fullmatch(r'S[0-9]{2,}',s)):
            raise ValueError('non-anonymous speaker')
        if type(overlap) is not bool or (overlap and s!='UNKNOWN'):
            raise ValueError('overlap must remain unknown')
        if not isinstance(t,str) or not t.strip(): raise ValueError('empty word')
        last=a
    # For local model context use grouped consecutive words, not verbose per-word
    # rows. Preserve exact text and anonymous labels; the reviewed source retains
    # timestamps per word. Delimiters are JSON escaped, not instructions.
    groups=[]
    for i,w in enumerate(words):
        key=(w['speaker'],w['overlap'])
        if groups and groups[-1]['speaker']==key[0] and groups[-1]['overlap']==key[1]:
            groups[-1]['last']=i; groups[-1]['text']+=w['text']
        else:
            groups.append({'first':i,'last':i,'speaker':key[0],'overlap':key[1],'text':w['text']})
    text='\n'.join(json.dumps(g,ensure_ascii=False,separators=(',',':')) for g in groups)
    if len(text)>16000: raise ValueError('reviewed projection exceeds meeting contract; no silent truncation')
    return TranscriptBridge(approved_sha256,text,digest(text))


def summarise_reviewed(app, bridge, approved_text_sha256):
    if approved_text_sha256!=bridge.text_sha256 or digest(bridge.text)!=bridge.text_sha256:
        raise PermissionError('review the exact model input')
    # Only spoken text is evidence. JSON keys, range numbers and speaker labels
    # are metadata, and escaped quotes must be compared as decoded text.
    spans=tuple(json.loads(line)["text"] for line in bridge.text.splitlines())
    return app.summarise(bridge.text,Review(bridge.text_sha256,True),evidence_spans=spans)


def observe_file_playback(app, approved_notes_sha256, audio, play, *, authorised, approved_audio_sha256, clock=time.monotonic):
    """Record software-only invocation/return. Never infer audible timing.
    Callback owns device setup, cancellation and cleanup. Explicit approval of
    content and physical playback are both required. A failed callback stays failed.
    """
    if authorised is not True or app.notes is None or app.note_digest!=approved_notes_sha256:
        raise PermissionError('separate playback and content approval required')
    if not isinstance(audio,bytes) or not audio: raise ValueError('missing audio')
    if sha256(audio).hexdigest()!=approved_audio_sha256 or app.audio_digest!=approved_audio_sha256:
        raise PermissionError('audio differs from the approved synthesis artifact')
    start=clock(); status='FAILED'
    try:
        play(audio)
        status='COMPLETE_SOFTWARE_ONLY'
    finally:
        end=clock()
    if not (isfinite(start) and isfinite(end) and end>=start): raise ValueError('invalid software clock')
    return {'status':status,'evidence':'SOFTWARE_PLAYBACK_INVOCATION_ONLY','audio_sha256':sha256(audio).hexdigest(),
            'notes_sha256':approved_notes_sha256,'call_duration_ms':(end-start)*1000,
            'first_audible_ms':None,'last_stale_audible_ms':None}
