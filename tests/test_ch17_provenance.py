from dataclasses import replace
import json
import pytest
from shlh.rag.provenance import source_span, verify_span, chunk_spans, bind_hit, evidence_packet, validate_claims, claim_metrics
from shlh.rag.fixture17 import TRAIN, DOCS
from shlh.rag.core import Document, PolicyIndex
from shlh.rag.persistent import LocalLSA, SqlitePolicy

@pytest.fixture
def store(tmp_path):
    x=SqlitePolicy(tmp_path/'p.db', LocalLSA(TRAIN,5))
    for d in DOCS:x.put(d)
    yield x;x.close()


def test_unicode_bytes():
    raw='é रसीद receipt'.encode(); span=source_span(raw,2,6)
    assert span.byte_start>span.char_start
    assert verify_span(raw,span,'रसीद')
    assert not verify_span(raw+b'!',span,'रसीद')
    assert not verify_span(raw,replace(span,byte_start=2),'रसीद')


def test_strict_utf8():
    with pytest.raises(UnicodeError):source_span(b'\xff',0,1)


def test_repeated_passage_distinguished():
    d=Document('d','t',1,'T','hotel receipt hotel receipt',frozenset({'r'}))
    ix=PolicyIndex(chunk_words=2,overlap=0);ix.put(d)
    hits=ix.search('hotel receipt','t','r',k=2)
    spans=[bind_hit(d.body.encode(),d,h,2,0) for h in hits]
    assert {s.char_start for s in spans}=={0,14}
    assert len({s.text_sha256 for s in spans})==1


def test_revision_and_source_binding(store):
    h=store.search('hotel lodging','india','staff')[0];d=DOCS[1]
    assert bind_hit(d.body.encode(),d,h,85,15).source_sha256
    with pytest.raises(ValueError):bind_hit(d.body.encode(),replace(d,revision=2),h,85,15)
    with pytest.raises(ValueError):bind_hit(b'changed',d,h,85,15)


def test_budget_counts_rendered_prompt(store):
    hs=store.search('hotel lodging','india','staff'); h=hs[0]
    # Character count is a deliberately injected toy counter, NOT a target tokenizer.
    render=lambda xs:'system and question:'+''.join(x.chunk.text for x in xs)
    n=len(render([h])); assert evidence_packet([h],render,len,n+4,4)==[h]
    assert evidence_packet([h],render,len,n+3,4)==[]
    with pytest.raises(ValueError):evidence_packet([h],render,len,5,1)


def payload(h,claim='Supervisor approval is mandatory.'):
    return json.dumps({'claims':[{'claim':claim,'citation':h.citation,'quote':h.chunk.text}]})


def test_quote_not_entailment(store):
    h=store.search('hotel lodging','india','staff')[0]
    check=lambda hs:store.current_many(hs,'india','staff')
    for text in ['Supervisor approval is mandatory.','Supervisor approval is NOT mandatory.']:
        assert validate_claims(payload(h,text),[h],check)['status']=='needs_semantic_review'


def test_stale_and_role(store):
    h=store.search('hotel lodging','india','staff')[0]
    assert not store.current_many([h],'eu','staff')
    store.put(replace(DOCS[1],revision=2,roles=frozenset({'audit'})))
    assert validate_claims(payload(h),[h],lambda hs:store.current_many(hs,'india','staff'))['status']=='abstain'


def test_all_claims_checked(store):
    h=store.search('hotel lodging','india','staff')[0]; h2=store.search('invoice archive','india','staff')[0]
    p=json.loads(payload(h));p['claims']+=json.loads(payload(h2))['claims']
    store.put(replace(DOCS[0],revision=2,body='Invoice archive ten years.'))
    assert validate_claims(json.dumps(p),[h,h2],lambda hs:store.current_many(hs,'india','staff'))['status']=='abstain'


@pytest.mark.parametrize('bad',['{"claims":[],"claims":[]}', '{"claims":[null]}', '[]', '{"claims":[]}', 'not json'])
def test_bad_json(bad):
    assert validate_claims(bad,[],lambda hs:True)['status']=='abstain'


def test_metric_denominators():
    assert claim_metrics(['supported','contradicted'],{'a','b'},{'a'})['claim_precision']==.5
    assert claim_metrics([],{'a'},set(),abstained=True)['claim_precision'] is None
    assert claim_metrics([],{'a'},set(),abstained=True)['completeness']==0
    with pytest.raises(ValueError):claim_metrics(['unsupported'],{'a'},{'a'})


def test_ch15_claim_loopback(store):
    from shlh.rag.provenance import CLAIM_SYSTEM, propose_claims
    from shlh.app.core import ChatSession
    from shlh.app.stub_server import StubState,serve
    from shlh.gen.profile import GenerationProfile
    h=store.search('hotel lodging','india','staff')[0]
    st=StubState([('',payload(h))],time_scale=0);srv,port=serve(st)
    try:
        p=GenerationProfile('fixture','stub','1','stub','stub','extraction',sampler={'temperature':0},num_ctx=4096,max_tokens=128,system_prompt=CLAIM_SYSTEM)
        chat=ChatSession(f'http://127.0.0.1:{port}',p)
        r=propose_claims(store,chat,'hotel lodging','india','staff',lambda ms:len(json.dumps(ms)))
        assert r['status']=='needs_semantic_review' and len(st.log)==1
        assert not chat.history and chat.last is None
    finally:srv.shutdown();srv.server_close()
