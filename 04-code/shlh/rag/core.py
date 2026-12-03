"""Reference retrieval core, a dependency-free and deliberately non-production RAG lab.

The lexical index, deterministic hashing vector and fusion are educational baselines.
Access filtering precedes every search leg; that invariant is more important than rank.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
import math
import unicodedata
from typing import Iterable


def term_spans(text: str) -> tuple[tuple[int,int], ...]:
    """Unicode word spans in the ORIGINAL string, preserving citation offsets."""
    spans=[]; start=None
    for i,char in enumerate(text):
        cat=unicodedata.category(char)
        accepted=cat[0] in ('L','N') or (cat[0]=='M' and start is not None)
        if accepted and start is None: start=i
        if not accepted and start is not None:
            spans.append((start,i));start=None
    if start is not None:spans.append((start,len(text)))
    return tuple(spans)


def words(text: str) -> tuple[str, ...]:
    """Unicode words with combining marks; original offsets live in term_spans."""
    return tuple(unicodedata.normalize('NFC',text[a:b]).casefold()
                 for a,b in term_spans(text))


def hashed_vector(text: str, width: int = 64) -> tuple[float, ...]:
    """Toy local vector, not a pretrained embedding or semantic encoder."""
    ts = words(text)
    grams = (' '.join(ts)[i:i+3] for i in range(max(0, len(' '.join(ts))-2)))
    acc = [0.0] * width
    for g in grams:
        b = sha256(g.encode('utf-8')).digest()
        slot = int.from_bytes(b[:4], 'little') % width
        acc[slot] += 1 if b[4] & 1 else -1
    norm = math.sqrt(sum(x*x for x in acc))
    return tuple(x/norm for x in acc) if norm else tuple(acc)


def cosine(a: tuple[float,...], b: tuple[float,...]) -> float:
    return sum(x*y for x,y in zip(a,b))


@dataclass(frozen=True)
class Document:
    doc_id: str
    tenant: str
    revision: int
    title: str
    body: str
    roles: frozenset[str]
    deleted: bool = False

    def __post_init__(self):
        if not self.doc_id or not self.tenant or not self.roles or self.revision < 1:
            raise ValueError('Document needs ID, tenant, roles and positive revision')
        if not self.deleted and not self.body.strip():
            raise ValueError('Nondeleted document must have content')

@dataclass(frozen=True)
class Chunk:
    source_id: str
    revision: int
    chunk_id: str
    title: str
    text: str
    tokens: tuple[str,...]
    vector: tuple[float,...]
    fingerprint: str

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    citation: str


class PolicyIndex:
    def __init__(self, *, chunk_words: int = 85, overlap: int = 15):
        if not 0 <= overlap < chunk_words: raise ValueError('bad overlap')
        self.chunk_words, self.overlap = chunk_words, overlap
        self._docs: dict[tuple[str,str],Document] = {}
        self._chunks: dict[tuple[str,str], tuple[Chunk,...]] = {}

    def put(self, d: Document) -> bool:
        key=(d.tenant,d.doc_id)
        prev=self._docs.get(key)
        if prev and d.revision < prev.revision: raise ValueError('stale revision')
        if prev and d.revision == prev.revision:
            if d == prev:return False
            raise ValueError('conflicting revision')
        chunks=[]
        spans=term_spans(d.body) if not d.deleted else ()
        step=self.chunk_words-self.overlap
        for ix,start in enumerate(range(0,len(spans),step)):
            segment=spans[start:start+self.chunk_words]
            if not segment:continue
            stop=(len(d.body) if start+self.chunk_words>=len(spans) else segment[-1][1])
            raw=d.body[segment[0][0]:stop]
            tokens=words(raw)
            fp=sha256(raw.encode()).hexdigest()
            c_id=f'{d.doc_id}:v{d.revision}:c{ix}'
            chunks.append(Chunk(d.doc_id,d.revision,c_id,d.title,raw,tokens,hashed_vector(raw),fp))
            if start+self.chunk_words>=len(spans):break
        self._docs[key]=d
        self._chunks[key]=tuple(chunks)
        return True

    def remove(self, tenant: str, doc_id: str, *, revision: int) -> bool:
        prev=self._docs.get((tenant,doc_id))
        if not prev:raise KeyError('unknown document')
        return self.put(Document(doc_id,tenant,revision,prev.title,'',prev.roles,deleted=True))

    def eligible(self, tenant: str, role: str) -> tuple[Chunk,...]:
        """Filtering first is a strict invariance for this in-memory experiment."""
        return tuple(c for key,d in self._docs.items() if d.tenant==tenant and not d.deleted
                     and role in d.roles for c in self._chunks[key])

    def search(self, query: str, tenant: str, role: str, *, k: int = 3) -> list[Hit]:
        if k < 1:raise ValueError('k must be positive')
        q=words(query); cs=self.eligible(tenant,role)
        if not q or not cs:return []
        query_terms=Counter(q)
        docs=[Counter(c.tokens) for c in cs]
        df=Counter(t for tf in docs for t in tf)
        n=len(cs);avglen=sum(len(c.tokens) for c in cs)/n
        lexical={}; vector={}
        vq=hashed_vector(query)
        for c,tf in zip(cs,docs):
            score=0.0
            for t, qtf in query_terms.items():
                freq=tf[t]
                if freq:
                    idf=math.log(1+(n-df[t]+0.5)/(df[t]+0.5))
                    score+=idf*freq*2.2/(freq+1.2*(0.25+0.75*len(c.tokens)/avglen))*qtf
            lexical[c.chunk_id]=score
            vector[c.chunk_id]=cosine(vq,c.vector)
        # Do not allow random hashing similarities to create evidence with zero term overlap.
        admitted=[c for c in cs if lexical[c.chunk_id]>0]
        if not admitted:return []
        lex_order=sorted(admitted,key=lambda c:(-lexical[c.chunk_id],c.chunk_id))
        vec_order=sorted(admitted,key=lambda c:(-vector[c.chunk_id],c.chunk_id))
        rl={c.chunk_id:i+1 for i,c in enumerate(lex_order)}
        rv={c.chunk_id:i+1 for i,c in enumerate(vec_order)}
        fused=sorted(admitted,key=lambda c:(-(1/(20+rl[c.chunk_id])+1/(20+rv[c.chunk_id])),c.chunk_id))[:k]
        return [Hit(c,1/(20+rl[c.chunk_id])+1/(20+rv[c.chunk_id]), f'{tenant}/{c.chunk_id}#{c.fingerprint[:12]}') for c in fused]

    def citation_is_current(self, hit: Hit, tenant: str, role: str) -> bool:
        c=hit.chunk
        d=self._docs.get((tenant,c.source_id))
        return bool(d and hit.citation==f'{tenant}/{c.chunk_id}#{c.fingerprint[:12]}' and not d.deleted and role in d.roles and c.revision==d.revision
                    and any(x==c
                            for x in self._chunks[(tenant,c.source_id)]))

    def extractive_response(self, query: str, tenant: str, role: str) -> dict:
        hits=self.search(query,tenant,role,k=2)
        safe=[h for h in hits if self.citation_is_current(h,tenant,role)]
        if not safe:return {'status':'abstain','text':'No authorised current source supports this answer.','citations':[]}
        # Deliberate visible *passage*, not a language-model generated claim.
        h=safe[0]
        return {'status':'extractive','text':h.chunk.text,'citations':[h.citation]}


def retrieval_metrics(results: Iterable[list[str]], gold: Iterable[str], k: int) -> dict[str,float]:
    predictions=list(results); labels=list(gold)
    if len(predictions)!=len(labels) or not labels or k<1:raise ValueError('bad evaluation set')
    r=sum(y in xs[:k] for xs,y in zip(predictions,labels))/len(labels)
    mrr=sum((1/(xs.index(y)+1) if y in xs[:k] else 0) for xs,y in zip(predictions,labels))/len(labels)
    return {'recall_at_k':r,'mrr_at_k':mrr,'n':len(labels)}
