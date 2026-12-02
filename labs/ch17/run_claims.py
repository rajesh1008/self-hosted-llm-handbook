"""CPU source and claim adjudication fixture. No actual language-model inference.
From 04-code: python labs/ch17/run_claims.py
"""
import json,sys,tempfile
from pathlib import Path
from dataclasses import asdict,replace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.fixture17 import TRAIN,DOCS
from shlh.rag.persistent import LocalLSA,SqlitePolicy
from shlh.rag.provenance import bind_hit,validate_claims,claim_metrics


def main():
    with tempfile.TemporaryDirectory() as t:
        s=SqlitePolicy(Path(t)/'policy.db',LocalLSA(TRAIN,5))
        try:
            for d in DOCS:s.put(d)
            h=s.search('hotel lodging','india','staff')[0]
            check=lambda hs:s.current_many(hs,'india','staff')
            d=DOCS[1];span=bind_hit(d.body.encode(),d,h,85,15)
            # Manual gold: two required facets; these claims are hand-written, not model outputs.
            variants=[('complete',[('Supervisor approval is required.','supervisor approval','supported','approval'),('A receipt is required.','a receipt.','supported','receipt')]),
                      ('incomplete',[('A receipt is required.','a receipt.','supported','receipt')]),
                      ('contradiction',[('Supervisor approval is not required.','supervisor approval','contradicted',None),('A receipt is required.','a receipt.','supported','receipt')]),
                      ('fabricated_quote',[('No limit applies.','no limit applies','unsupported',None)])]
            results=[]
            for name,claims in variants:
                proposal=json.dumps({'claims':[{'claim':c,'quote':q,'citation':h.citation} for c,q,_,_ in claims]})
                gate=validate_claims(proposal,[h],check)
                emitted=gate['status']!='abstain'
                metrics=claim_metrics([v for _,_,v,_ in claims] if emitted else [],{'approval','receipt'},
                                      {f for _,_,v,f in claims if v=='supported' and f} if emitted else set(),abstained=not emitted)
                results.append({'fixture':name,'gate':gate['status'],'manual_labels':[v for _,_,v,_ in claims],'metrics':metrics})
            valid_proposal=json.dumps({'claims':[{'claim':'Supervisor approval is required.','quote':'supervisor approval','citation':h.citation}]})
            s.put(replace(d,revision=2,roles=frozenset({'audit'})))
            revoked=validate_claims(valid_proposal,[h],check)['status']=='abstain' and not check([h])
            record={'scope':'hand-authored synthetic claims and manual labels; NOT measured LLM quality','source_span':asdict(span),'variants':results,'revocation':revoked}
        finally:s.close()
    (ROOT/'runs/ch17/claim_fixture_r008.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
