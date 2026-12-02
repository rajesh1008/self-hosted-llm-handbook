"""Executed CPU control-path acceptance fixture, not real model quality.
Run from 04-code: python labs/ch17/run_acceptance.py
"""
import json,sys,tempfile,time
from pathlib import Path
from dataclasses import asdict,replace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.acceptance import run_attempt,summarise
from shlh.rag.provenance import CLAIM_SYSTEM
from shlh.rag.persistent import SqlitePolicy,LocalLSA
from shlh.rag.fixture17 import DOCS,TRAIN
from shlh.app.core import ChatSession
from shlh.app.stub_server import StubState,serve,render_tokens
from shlh.gen.profile import GenerationProfile


def run():
    rows=[];labels={}
    with tempfile.TemporaryDirectory() as t:
        st=SqlitePolicy(Path(t)/'policy.db',LocalLSA(TRAIN,5))
        try:
            for d in DOCS:st.put(d)
            h=st.search('hotel lodging','india','staff')[0]
            valid=json.dumps({'claims':[{'claim':'Supervisor approval is required.','quote':'supervisor approval','citation':h.citation}]})
            contradiction=valid.replace('approval is required','approval is not required')
            cases=[('current','known',True,valid,4096,2000,False),
                   ('contradiction','known',True,contradiction,4096,2000,False),
                   ('invalid-json','malformed',True,'not JSON',4096,2000,False),
                   ('bad-citation','fabrication',True,valid.replace(h.citation,'forged'),4096,2000,False),
                   ('no-packet','unanswerable',False,valid,4096,2000,False),
                   ('over-budget','budget',True,valid,10,2000,False),
                   ('late','deadline',True,valid,4096,.001,False),
                   ('revoked','revocation',True,valid,4096,2000,True)]
            for cid,sl,answerable,reply,ctx,deadline,revoke in cases:
                state=StubState([('',reply)],time_scale=0)
                srv,port=serve(state)
                class RevokingSession(ChatSession):
                    def ask(self,*a,**kw):
                        for piece in super().ask(*a,**kw):yield piece
                        # Test a committed source change during the response path.
                        st.put(replace(DOCS[1],revision=2,roles=frozenset({'audit'})))
                try:
                    profile=GenerationProfile('fixture','stub','1','stub','stub','extraction',sampler={'temperature':0},num_ctx=ctx,max_tokens=128 if ctx>128 else 2,system_prompt=CLAIM_SYSTEM)
                    cls=RevokingSession if revoke else ChatSession
                    session=cls(f'http://127.0.0.1:{port}',profile,api='ollama')
                    q='astronomy nebula' if cid=='no-packet' else 'hotel lodging'
                    a,_=run_attempt(cid,sl,answerable,st,session,q,'india','staff',lambda ms:len(render_tokens(ms)),deadline_ms=deadline,strict_count=True)
                    rows.append(a)
                    if a.candidate:labels[cid]=(cid=='current')
                finally:srv.shutdown();srv.server_close()
        finally:st.close()
    return {'scope':'actual CPU SQLite and HTTP loopback; stub-generated synthetic answers; no physical GPU, real LLM or security certification',
            'rows':[asdict(x) for x in rows],'manual_fixture_labels':labels,'summary':summarise(rows,labels)}

if __name__=='__main__':
    r=run();(ROOT/'runs/ch17/acceptance_r010.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
