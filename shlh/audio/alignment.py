"""Strict, local file ASR/diarisation boundary; no model calls or implicit export."""
from dataclasses import dataclass, asdict
from pathlib import Path
from hashlib import sha256
from math import isfinite
import json, os, stat
from .contracts import Turn, attribute_word

@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    def __post_init__(self):
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end and isinstance(self.text,str) and self.text.strip()):
            raise ValueError('invalid word')

def words_from_mlx(result, duration):
    """Reject incomplete timestamps rather than silently losing transcript words."""
    if not isfinite(duration) or duration <= 0:
        raise ValueError('invalid duration')
    out=[]
    for segment in result['segments']:
        rows=segment.get('words')
        if not rows and segment.get('text','').strip():
            raise ValueError('nonempty segment without word timestamps')
        for w in rows or []:
            word=Word(float(w['start']),float(w['end']),w['word'])
            if word.end > duration or (out and word.start < out[-1].start):
                raise ValueError('word outside recording or out of order')
            out.append(word)
        if rows and ''.join(w['word'] for w in rows).strip() != segment.get('text','').strip():
            raise ValueError('word text differs from segment; review manually')
    if ''.join(w.text for w in out).strip()!=result['text'].strip():
        raise ValueError('word text differs from full transcript')
    return out

def align(words, turns, duration):
    """Anonymous labels local to a recording; ambiguous simultaneous speech stays unknown."""
    if not isfinite(duration) or duration<=0: raise ValueError('invalid duration')
    turns=sorted(turns,key=lambda t:(t.start,t.end,t.speaker))
    if any(t.end>duration for t in turns): raise ValueError('turn outside recording')
    names={}
    for t in turns:
        if t.speaker not in names: names[t.speaker]=f'S{len(names)+1:02}'
    anonymous=[Turn(t.start,t.end,names[t.speaker]) for t in turns]
    rows=[]
    for w in words:
        if w.end>duration or (rows and w.start<rows[-1]['start']): raise ValueError('invalid word ordering or extent')
        # Multiple distinct active speakers at any portion of the word: flag even
        # when one dominates, so a human reviews the original overlapping turns.
        spans=[(max(w.start,t.start),min(w.end,t.end),t.speaker) for t in anonymous if max(w.start,t.start)<min(w.end,t.end)]
        simultaneous=any(a<d and c<b and s!=r for i,(a,b,s) in enumerate(spans) for c,d,r in spans[i+1:])
        rows.append({**asdict(w),'speaker':'UNKNOWN' if simultaneous else attribute_word(w.start,w.end,anonymous),'overlap':simultaneous})
    return {'words':rows,'turns':[asdict(t) for t in anonymous]}

def canonical_bytes(document):
    return (json.dumps(document,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')

def review_digest(document):
    return sha256(canonical_bytes(document)).hexdigest()

def export_reviewed(document, approval, directory, name='transcript.json'):
    """Exclusive private file creation; no overwrite or path traversal. POSIX only."""
    data=canonical_bytes(document)
    if sha256(data).hexdigest()!=approval: raise PermissionError('approval does not match exact payload')
    if not name or Path(name).name!=name or name in ('.','..'): raise ValueError('invalid filename')
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW
    fd=os.open(directory,flags)
    try:
        info=os.fstat(fd)
        if info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)&0o077:
            raise PermissionError('require owner-only directory')
        out=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=fd)
        try:
            with os.fdopen(out,'wb') as f:
                f.write(data);f.flush();os.fsync(f.fileno())
        except BaseException:
            os.unlink(name,dir_fd=fd);raise
    finally: os.close(fd)
    return approval

def model_manifest(directory):
    root=Path(directory)
    if not root.is_dir() or root.is_symlink(): raise ValueError('require staged directory')
    files={}
    for p in sorted(root.rglob('*')):
        if '.git' in p.relative_to(root).parts: continue
        if p.is_symlink(): raise ValueError('stage materialised files, not symlinks')
        if p.is_file():
            with p.open('rb') as f: files[str(p.relative_to(root))]=__import__('hashlib').file_digest(f,'sha256').hexdigest()
    if not files: raise ValueError('empty model')
    return files
