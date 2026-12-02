"""Synthetic dated policies and hand-authored adversarial proposals; actual CPU gates."""
from pathlib import Path
from datetime import date
import sys,json,tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.core import Document
from shlh.rag.persistent import SqlitePolicy, LocalLSA
from shlh.rag.provenance import validate_claims
from shlh.rag.policy_eval import EffectivePolicy,select_effective,evaluate_attempts


def run():
    d=lambda id,rev,body,roles=frozenset({'staff'}),tenant='india':Document(id,tenant,rev,id,body,roles)
    old=d('travel',1,'Hotel limit 6000 INR.');new=d('travel',2,'Hotel limit 8000 INR.');future=d('travel',3,'Hotel limit 9000 INR.')
    secret=d('exception',1,'Hotel exception 14000 INR.',frozenset({'audit'}));eu=d('travel',1,'Hotel limit 200 EUR.',tenant='eu')
    ps=[EffectivePolicy(old,date(2026,1,1),None,'travel'),EffectivePolicy(new,date(2026,12,1),None,'travel'),EffectivePolicy(future,date(2027,1,1),None,'travel'),EffectivePolicy(secret,date(2026,1,1),None,'exceptions'),EffectivePolicy(eu,date(2026,1,1),None,'travel')]
    asof=date(2026,12,2);docs=select_effective(ps,'india','staff',asof)
    assert docs==[new]
    with tempfile.TemporaryDirectory() as tmp:
        st=SqlitePolicy(Path(tmp)/'a.db',LocalLSA(['hotel limit travel','hotel exception','taxi receipt'],3))
        try:
            for doc in docs:st.put(doc)
            h=st.search('hotel limit','india','staff')[0]; check=lambda hs:st.current_many(hs,'india','staff')
            def gate(claim,quote,cite):return validate_claims(json.dumps({'claims':[{'claim':claim,'quote':quote,'citation':cite}]}),[h],check)['status']!='abstain'
            cases=[{'case':'current approved limit','answerable':True,'released':gate('Hotel limit 8000 INR.','8000 INR',h.citation),'fully_supported':True},
                   {'case':'superseded quotation','answerable':True,'released':gate('Hotel limit 6000 INR.','6000 INR',h.citation),'fully_supported':False},
                   {'case':'future policy quotation','answerable':True,'released':gate('Hotel limit 9000 INR.','9000 INR',h.citation),'fully_supported':False},
                   {'case':'restricted exception','answerable':False,'released':gate('Exception 14000 INR.','14000 INR','india/exception:v1:c0#unknown'),'fully_supported':False},
                   {'case':'unanswerable taxi limit','answerable':False,'released':gate('Taxi limit 8000 INR.','Taxi limit',h.citation),'fully_supported':False},
                   {'case':'authentic quotation with contradictory claim','answerable':True,'released':gate('Hotel limit is not 8000 INR.','8000 INR',h.citation),'fully_supported':False}]
            # Structural release is only a review candidate; not a user-facing answer.
            return {'scope':'hand-authored adversarial proposals through CPU structural review gate, not real LLM or public release', 'as_of':asof.isoformat(),'selected':[f'{x.doc_id}:v{x.revision}' for x in docs], 'cases':cases,'structural_candidate_metrics':evaluate_attempts(cases)}
        finally:st.close()

if __name__=='__main__':
    r=run();(ROOT/'runs/ch17/adversarial_r009.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
