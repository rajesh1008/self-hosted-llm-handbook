"""T1 candidate runner; real target NOT EXECUTED. Synthetic data only.
Use a pre-provisioned, authorised offline target. No automatic model downloads.
Private output; candidate labels must be supplied by independent adjudicators.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import argparse, hashlib, http.client, json, sys, tempfile
from dataclasses import asdict, replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from run_pretrained import installed
from run_persistent import GOLD
from shlh.rag.persistent import LocalSentenceEncoder,SqlitePolicy
from shlh.rag.fixture17 import DOCS
from shlh.rag.provenance import CLAIM_SYSTEM
from shlh.rag.acceptance import run_attempt,summarise
from shlh.app.core import ChatSession
from shlh.gen.profile import GenerationProfile
from shlh.ollama.store import parse_name
from local.ollama.pin_ollama import entry


def read(p):return json.loads(p.read_text())

def digest(s):return hashlib.sha256(s).hexdigest()

def snapshot(path, expected):
    if path.is_symlink() or not path.is_dir():raise ValueError('invalid snapshot root')
    files={}
    for p in path.rglob('*'):
        if p.is_symlink():raise ValueError('snapshot contains symlink')
        if p.is_file():
            with p.open('rb') as f:files[p.relative_to(path).as_posix()]=hashlib.file_digest(f,'sha256').hexdigest()
    if not files or files!=expected:raise ValueError('snapshot manifest mismatch')


def api(port,path,body=None):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=30)
    try:
        c.request('GET' if body is None else 'POST',path,body=None if body is None else json.dumps(body),headers={'Content-Type':'application/json'})
        r=c.getresponse();raw=r.read(2_000_001)
        if r.status!=200 or len(raw)>2_000_000:raise ValueError('metadata request rejected')
        return json.loads(raw)
    finally:c.close()


def normalise(s):return s.removeprefix('sha256:')


def verify_server(a,p,lock):
    name=str(parse_name(p.persona));pins=[m for m in lock['models'] if m['name']==name]
    if lock.get('schema')!='shlh.ollama.lock/1' or len(pins)!=1:raise ValueError('missing unique model pin')
    actual=entry(str(a.store),name)
    if actual!=pins[0] or normalise(actual['manifest_digest'])!=normalise(p.model_digest):raise ValueError('local model mismatch')
    if api(a.port,'/api/version').get('version')!=p.engine_version:raise ValueError('server version mismatch')
    tags=api(a.port,'/api/tags')['models'];matches=[t for t in tags if str(parse_name(t['name']))==name]
    if len(matches)!=1 or normalise(matches[0]['digest'])!=normalise(p.model_digest):raise ValueError('served tag mismatch')
    show=api(a.port,'/api/show',{'model':p.persona})
    if digest(show['template'].encode())!=normalise(p.template_digest):raise ValueError('server template mismatch')
    return actual


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('model-dir','manifest','runtime-lock','tokenizer-dir','tokenizer-manifest','profile','ollama-lock','store','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--port',type=int,default=11434);ap.add_argument('--deadline-ms',type=float,required=True)
    a=ap.parse_args()
    if a.out.exists():raise ValueError('output exists')
    runtime=installed()
    if runtime!=read(a.runtime_lock):raise ValueError('runtime lock mismatch')
    p=GenerationProfile(**read(a.profile));lock=read(a.ollama_lock)
    if p.engine!='ollama' or p.system_prompt!=CLAIM_SYSTEM or not p.num_ctx or not 0<p.max_tokens<p.num_ctx or p.stop:raise ValueError('incompatible profile')
    before=verify_server(a,p,lock)
    snapshot(a.tokenizer_dir,read(a.tokenizer_manifest))
    snapshot(a.model_dir,read(a.manifest))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(a.tokenizer_dir),local_files_only=True,trust_remote_code=False)
    def count(ms):return len(tok.apply_chat_template(ms,tokenize=True,add_generation_prompt=True,return_dict=False))
    encoder=LocalSentenceEncoder(a.model_dir,read(a.manifest));rows=[];candidates={};boundary={}
    cases=[(f'gold-{i}',lang,q,True,'staff') for i,(q,_,lang) in enumerate(GOLD)] + [('unknown','unanswerable','astronomy nebula',False,'staff'),('denied','no_role','Hotel secret exception',False,'no_access')]
    with tempfile.TemporaryDirectory() as tmp:
        st=SqlitePolicy(Path(tmp)/'p.db',encoder)
        try:
            for d in DOCS:st.put(d)
            old=st.search('hotel receipt','india','staff',k=20)
            travel=[h for h in old if h.chunk.source_id=='travel']
            boundary['no_cross_tenant_or_restricted_candidates']=all(h.citation.startswith('india/') and h.chunk.source_id!='secret' for h in old)
            boundary['no_role_returns_no_candidates']=not st.search('hotel secret exception','india','no_access')
            for cid,sl,q,answerable,role in cases:
                session=ChatSession(f'http://127.0.0.1:{a.port}',p,api='ollama')
                row,result=run_attempt(cid,sl,answerable,st,session,q,'india',role,count,deadline_ms=a.deadline_ms,strict_count=True)
                rows.append(row)
                if row.candidate:candidates[cid]=result
            st.put(replace(DOCS[1],revision=2,roles=frozenset({'audit'})))
            boundary['prior_travel_hit_present']=bool(travel)
            boundary['prior_travel_hit_revoked']=bool(travel) and all(not st.current(h,'india','staff') for h in travel)
            boundary['revoked_travel_absent']=all(h.chunk.source_id!='travel' for h in st.search('hotel receipt','india','staff',k=20))
        finally:st.close()
    # Cooperative before/after checks; cannot exclude transient changes.
    if before!=verify_server(a,p,lock):raise ValueError('target changed during run')
    snapshot(a.tokenizer_dir,read(a.tokenizer_manifest));snapshot(a.model_dir,read(a.manifest))
    if installed()!=runtime:raise ValueError('runtime changed')
    # Private directory with restrictive permissions. No labels generated here.
    a.out.mkdir(mode=0o700)
    for name,obj in [('attempts.json',{'scope':'synthetic target candidate run; no semantic or security certification','encoder':encoder.identity,'profile':asdict(p),'model_pin':before,'boundary_checks':boundary,'rows':[asdict(r) for r in rows],'summary':summarise(rows)}),('candidates_PRIVATE.json',candidates)]:
        fd=os.open(a.out/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
