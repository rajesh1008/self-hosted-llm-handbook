import json, sqlite3
from dataclasses import replace
from importlib.util import find_spec
import numpy as np
import pytest
from shlh.rag.core import Document, Hit
from shlh.rag.persistent import LocalLSA, SqlitePolicy, grounded_quote, rag_profile, sqlite_vec_rank
from shlh.app.core import ChatSession
from shlh.app.stub_server import StubState, serve
from shlh.gen.profile import GenerationProfile

from shlh.rag.fixture17 import TRAIN, DOCS

@pytest.fixture
def store(tmp_path):
    s=SqlitePolicy(tmp_path/'policy.db',LocalLSA(TRAIN,dim=5))
    for d in DOCS:s.put(d)
    yield s;s.close()

def test_learned_embedding_paraphrase():
    e=LocalLSA(TRAIN,5)
    assert np.dot(e.encode('accommodation reimbursement'),e.encode('hotel lodging'))>.8
    assert np.dot(e.encode('accommodation reimbursement'),e.encode('invoice archive'))<.2
    assert not np.any(e.encode('astronomy'))

def test_persistent_vector_paraphrase(store):
    assert store.search('accommodation reimbursement','india','staff',mode='vector')[0].chunk.source_id=='travel'
    assert not store.search('accommodation reimbursement','india','staff',mode='lexical')

def test_language_slice(store):
    assert store.search('यात्रा प्रतिपूर्ति','india','staff')[0].chunk.source_id=='hindi'

def test_pre_ranking_acl(store):
    for m in ['lexical','vector','hybrid']:
        assert all(h.chunk.source_id!='secret' and h.citation.startswith('india/') for h in store.search('hotel lodging accommodation reimbursement','india','staff',mode=m,k=20))
    assert store.search('accommodation reimbursement','india','audit')[0].chunk.source_id=='secret'

def test_persistence_and_encoder_identity(store,tmp_path):
    other=SqlitePolicy(tmp_path/'policy.db',LocalLSA(TRAIN,5))
    try:assert other.search('invoice archive','india','staff')[0].chunk.source_id=='retention'
    finally:other.close()
    with pytest.raises(ValueError,match='identity mismatch'):SqlitePolicy(tmp_path/'policy.db',LocalLSA(TRAIN,4))

def test_atomic_revocation_and_stale(store):
    h=store.search('hotel lodging','india','staff')[0]
    old=DOCS[1];store.put(replace(old,revision=2,roles=frozenset({'audit'})))
    assert not store.current(h,'india','staff')
    assert all(x.chunk.source_id!='travel' for x in store.search('hotel lodging','india','staff',k=20))
    with pytest.raises(ValueError):store.put(old)
    assert store.search('hotel lodging','india','audit')

def test_tombstone(store):
    d=DOCS[0];h=store.search('invoice archive','india','staff')[0]
    store.put(replace(d,revision=2,deleted=True,body=''))
    assert not store.current(h,'india','staff')
    assert not store.search('invoice archive','india','staff')

def test_wrong_citation_or_mutated_chunk(store):
    h=store.search('invoice archive','india','staff')[0]
    assert not store.current(replace(h,citation=h.citation+'x'),'india','staff')
    assert not store.current(replace(h,chunk=replace(h.chunk,text='fabricated')),'india','staff')

def test_rollback_failed_encoding(store,monkeypatch):
    h=store.search('invoice archive','india','staff')[0]
    def fail(*a,**k):raise RuntimeError('bad encoder')
    with monkeypatch.context() as m:
        m.setattr(store.encoder,'encode',fail)
        with pytest.raises(RuntimeError):store.put(replace(DOCS[0],revision=2,body='Invoice archive nine years.'))
    assert store.current(h,'india','staff')

def test_zero_evidence(store):assert not store.search('astronomy nebula','india','staff')

def profile():return rag_profile(GenerationProfile('test','stub','1','stub','stub','extraction',sampler={'temperature':0},num_ctx=4096,max_tokens=128))

def run_reply(store,answer,question='invoice archive'):
    st=StubState([('',json.dumps(answer,ensure_ascii=False))],time_scale=0)
    srv,port=serve(st)
    try:
        chat=ChatSession(f'http://127.0.0.1:{port}',profile(),read_size=5)
        result=grounded_quote(store,chat,question,'india','staff')
        assert not chat.history and chat.last is None
        return result,len(st.log)
    finally:srv.shutdown();srv.server_close()

def test_grounded_chat_loopback(store):
    h=store.search('invoice archive','india','staff')[0]
    r,n=run_reply(store,{'citation':h.citation,'quote':'seven years.'})
    assert r['status']=='quoted' and r['quote']=='seven years.' and n==1

def test_grounded_chat_rejects_fabrication(store):
    h=store.search('invoice archive','india','staff')[0]
    r,n=run_reply(store,{'citation':h.citation,'quote':'nine years.'})
    assert r['status']=='abstain' and n==1

def test_grounded_chat_unknown_citation(store):
    r,n=run_reply(store,{'citation':'eu/travel','quote':'EU approval.'})
    assert r['status']=='abstain' and n==1

def test_grounded_chat_no_call_when_no_evidence(store):
    r,n=run_reply(store,{},'astronomy nebula');assert r['status']=='abstain' and n==0

def test_grounded_chat_revalidate_after_generation(store,monkeypatch):
    h=store.search('invoice archive','india','staff')[0]
    orig=store.current
    def revoke(*a):
        store.put(replace(DOCS[0],revision=2,roles=frozenset({'audit'})))
        return orig(*a)
    monkeypatch.setattr(store,'current',revoke)
    r,n=run_reply(store,{'citation':h.citation,'quote':'seven years.'})
    assert r['status']=='abstain' and n==1

@pytest.mark.skipif(find_spec('sqlite_vec') is None,reason='pinned extension unavailable')
def test_sqlite_vec_exact_parity(store):
    assert store.search('accommodation reimbursement','india','staff',backend='sqlite-vec')==store.search('accommodation reimbursement','india','staff')


def test_rerank_keeps_authorised_candidates(store):
    hits=store.search('hotel lodging accommodation', 'india','staff',k=2,rerank=True)
    assert hits[0].chunk.source_id=='travel'
    assert all(store.current(h,'india','staff') for h in hits)


def test_legacy_citation_tamper():
    from shlh.rag.core import PolicyIndex
    i=PolicyIndex();i.put(DOCS[0]);h=i.search('invoice archive','india','staff')[0]
    assert not i.citation_is_current(replace(h,citation=h.citation+'bad'),'india','staff')
    assert not i.citation_is_current(replace(h,chunk=replace(h.chunk,text='fabrication')),'india','staff')
