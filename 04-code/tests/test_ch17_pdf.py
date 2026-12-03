from dataclasses import replace
import copy
import pytest
pytest.importorskip('pymupdf')
from shlh.rag.pdf_source import extract,verify,table_row,Region
from shlh.rag.pdf_fixture import make_pdf,PLAN

@pytest.fixture(scope='module')
def fixture():
    raw=make_pdf();return raw,extract(raw,PLAN)

def test_order_and_pages(fixture):
    _,a=fixture
    assert a['regions'][0]['content'].startswith('Travel policy')
    assert a['regions'][1]['content'].startswith('Staff must')
    assert [r['page'] for r in a['regions']]==[1,1,2]

def test_table_row_preserves_header_and_boxes(fixture):
    _,a=fixture;r=table_row(a,2,1)
    assert r['header']==['Category','Limit (INR)'] and r['values']==['Hotel','8000']
    assert len(r['boxes'])==2 and r['page']==2

def test_taxi_not_hotel(fixture):
    _,a=fixture;assert table_row(a,2,2)['values']==['Taxi','1200']

def test_source_and_plan_identity(fixture):
    raw,a=fixture;assert verify(raw,PLAN,a)
    assert not verify(raw+b'\n',PLAN,a)
    assert not verify(raw,tuple(reversed(PLAN)),a)

def test_tamper(fixture):
    raw,a=fixture;b=copy.deepcopy(a);b['regions'][2]['content']['cells'][1][1]='9000'
    assert not verify(raw,PLAN,b)

@pytest.mark.parametrize('r',[Region(3,(1,1,10,10),'text'),Region(1,(1,1,700,10),'text'),Region(1,(1,1,10,10),'text'),Region(1,(30,30,280,180),'table')])
def test_refuses_bad_region(fixture,r):
    raw,_=fixture
    with pytest.raises(ValueError):extract(raw,(r,))

def test_overlap(fixture):
    raw,_=fixture
    with pytest.raises(ValueError):extract(raw,(PLAN[0],PLAN[0]))

def test_invalid_row(fixture):
    _,a=fixture
    with pytest.raises(ValueError):table_row(a,2,0)


def test_pdf_row_to_current_retrieval(fixture,tmp_path):
    from shlh.rag.pdf_source import row_document,verify_row_hit
    from shlh.rag.persistent import SqlitePolicy,LocalLSA
    raw,a=fixture;doc,loc=row_document(a,2,1,doc_id='hotel',tenant='india',revision=2,roles={'staff'})
    s=SqlitePolicy(tmp_path/'test.db',LocalLSA(['hotel limit INR','taxi receipt'],2))
    try:
        s.put(doc);h=s.search('hotel limit','india','staff')[0]
        current=lambda h:s.current(h,'india','staff')
        assert verify_row_hit(raw,PLAN,a,loc,doc,h,current)
        assert not verify_row_hit(raw,PLAN,a,table_row(a,2,2),doc,h,current)
        assert not s.search('hotel limit','india','audit')
        s.put(replace(doc,revision=3,roles=frozenset({'audit'})))
        assert not verify_row_hit(raw,PLAN,a,loc,doc,h,current)
    finally:s.close()
