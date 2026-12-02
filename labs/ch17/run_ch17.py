"""CPU reproducibility lab for Chapter 17: no external model or customer data."""
from shlh.rag import Document, PolicyIndex, retrieval_metrics
from pathlib import Path
import json
import sys

index=PolicyIndex(chunk_words=60,overlap=10)
for d in [
    Document('travel','india',1,'Travel policy','Domestic hotel expenses require a receipt and supervisor approval.',frozenset({'staff','auditor'})),
    Document('retention','india',1,'Records policy','Supplier invoices must be retained for seven financial years.',frozenset({'staff','auditor'})),
    Document('restricted','india',1,'Compliance notes','Restricted investigations are reviewed by the compliance team.',frozenset({'compliance'})),
    Document('retention','eu',1,'EU records policy','European client invoices are held for six years in this fictitious case.',frozenset({'staff'})),
]: index.put(d)
queries=[('hotel expenses supervisor approval','india','staff','travel'),('supplier invoices retained seven','india','staff','retention'),('restricted investigations reviewed','india','compliance','restricted')]
ranked=[]
for q,tenant,role,_ in queries:
    ranked.append([h.chunk.source_id for h in index.search(q,tenant,role,k=3)])
metrics=retrieval_metrics(ranked,[x[3] for x in queries],3)
old=index.search('hotel approval','india','staff')[0]
index.put(Document('travel','india',2,'Travel policy','Domestic hotel expenses require a receipt and CFO approval.',frozenset({'auditor'})))
assert not index.citation_is_current(old,'india','staff')
assert not index.search('hotel approval','india','staff')
manifest={'lab':'17.1','execution':'EXECUTED_CPU_SYNTHETIC','engine':'Python standard library toy lexical/hash-vector index','cases':len(queries),'scores':metrics,'old_citation_revoked':True,'device_benchmark':'NOT_EXECUTED','real_embedding':'NOT_EXECUTED','gpu':'NOT_EXECUTED','not_a_production_security_certification':True}
p=Path('runs/ch17/summary.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n'); print(json.dumps(manifest,indent=2));sys.exit(0)
