import pytest
from shlh.rag import Document, PolicyIndex, retrieval_metrics, words, hashed_vector

@pytest.fixture
def idx():
    index = PolicyIndex(chunk_words=40, overlap=8)
    index.put(Document('retention','india',1,'Records retention','Invoices must be retained for seven years after the financial year ends.',frozenset({'staff','auditor'})))
    index.put(Document('travel','india',1,'Travel policy','Domestic hotel expenses require a receipt and supervisor approval.',frozenset({'staff'})))
    index.put(Document('restricted','india',1,'Sensitive cases','Sensitive case documents must be handled only by compliance staff.',frozenset({'compliance'})))
    index.put(Document('retention','eu',1,'EU retention','EU invoices are retained for six years under this synthetic policy.',frozenset({'staff'})))
    return index

def test_unicode_indic_combining_marks():
    assert words('हिंदी में लेख') == ('हिंदी','में','लेख')

def test_stable_vector():
    assert hashed_vector('abc') == hashed_vector('abc')
    assert len(hashed_vector('abc')) == 64

def test_authorised_retrieval(idx):
    r=idx.search('invoice retained seven years','india','staff')
    assert r and r[0].chunk.source_id=='retention'

def test_tenant_isolation(idx):
    assert all('eu/' not in h.citation for h in idx.search('invoices retained years','india','staff'))
    assert all(h.chunk.text.find('seven') < 0 for h in idx.search('seven years','eu','staff'))

def test_role_isolation_even_if_terms_match(idx):
    assert idx.search('compliance sensitive case documents','india','staff')==[]
    assert idx.search('compliance sensitive case documents','india','compliance')

def test_abstain_on_no_evidence(idx):
    r=idx.extractive_response('astronomy black holes','india','staff')
    assert r['status']=='abstain' and not r['citations']

def test_citation_exact_and_current(idx):
    h=idx.search('seven years invoice','india','staff')[0]
    assert idx.citation_is_current(h,'india','staff')
    idx.put(Document('retention','india',2,'Records retention','Invoices must be retained for nine years after the financial year ends.',frozenset({'staff','auditor'})))
    assert not idx.citation_is_current(h,'india','staff')
    assert all('v1' not in x.citation for x in idx.search('invoices nine years','india','staff'))

def test_duplicate_revision_idempotent(idx):
    x=Document('travel','india',1,'Travel policy','Domestic hotel expenses require a receipt and supervisor approval.',frozenset({'staff'}))
    assert idx.put(x) is False

def test_conflicting_revision_rejected(idx):
    with pytest.raises(ValueError,match='conflicting'):
        idx.put(Document('travel','india',1,'Travel policy','Secret replacement.',frozenset({'staff'})))

def test_older_revision_rejected(idx):
    idx.put(Document('travel','india',2,'Travel policy','Receipts required.',frozenset({'staff'})))
    with pytest.raises(ValueError,match='stale'):
        idx.put(Document('travel','india',1,'Travel policy','Old receipts.',frozenset({'staff'})))

def test_delete_revokes_all_and_old_citations(idx):
    h=idx.search('hotel expenses approval','india','staff')[0]
    idx.remove('india','travel',revision=2)
    assert not idx.citation_is_current(h,'india','staff')
    assert idx.search('hotel expenses approval','india','staff') == []

def test_acl_change_requires_new_revision(idx):
    h=idx.search('hotel expenses approval','india','staff')[0]
    idx.put(Document('travel','india',2,'Travel policy','Domestic hotel expenses require a receipt and supervisor approval.',frozenset({'auditor'})))
    assert not idx.citation_is_current(h,'india','staff')
    assert idx.search('hotel expenses approval','india','staff') == []
    assert idx.search('hotel expenses approval','india','auditor')

def test_metrics():
    m=retrieval_metrics([['a','b'],['x','b'],[]],['a','b','c'],2)
    assert m['recall_at_k']==pytest.approx(2/3)
    assert m['mrr_at_k']==pytest.approx(.5)

def test_invalid_k(idx):
    with pytest.raises(ValueError):idx.search('policy','india','staff',k=0)

def test_chunking_overlap():
    i=PolicyIndex(chunk_words=5,overlap=2)
    i.put(Document('x','t',1,'X','one two three four five six seven eight',frozenset({'r'})))
    assert len(i.eligible('t','r'))==2
    assert i.eligible('t','r')[1].tokens[:2]==('four','five')

def test_source_quote_exact_original(idx):
    h=idx.search('hotel expenses approval','india','staff')[0]
    assert 'Domestic hotel expenses require a receipt and supervisor approval.' == h.chunk.text

def test_cross_tenant_hit_replay_rejected(idx):
    eu=idx.search('EU invoices retained','eu','staff')[0]
    assert not idx.citation_is_current(eu,'india','staff')
