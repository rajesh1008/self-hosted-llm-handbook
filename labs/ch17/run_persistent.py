"""Lab 17.2: independent small synthetic labels, persistent CPU store and retrieval ablation.
From 04-code: python labs/ch17/run_persistent.py [--sqlite-vec]
"""
import argparse, json, sys, tempfile, sqlite3
from pathlib import Path
from collections import defaultdict
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.fixture17 import TRAIN,DOCS
from shlh.rag.persistent import LocalLSA,SqlitePolicy
from shlh.rag.core import retrieval_metrics

GOLD=[('accommodation reimbursement','travel','en_paraphrase'),('hotel receipt','travel','en_exact'),
      ('invoice archive','retention','en_exact'),('preserve statutory documents','retention','en_paraphrase'),
      ('credential identity','password','en_exact'),('account reset','password','en_paraphrase'),
      ('यात्रा प्रतिपूर्ति','hindi','hi'),('होटल रसीद','hindi','hi'),
      ('अभिलेख संरक्षण','retention','hi_cross_language')]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sqlite-vec',action='store_true');args=ap.parse_args()
    backend='sqlite-vec' if args.sqlite_vec else 'reference'
    with tempfile.TemporaryDirectory() as t:
        path=Path(t)/'policy.db';e=LocalLSA(TRAIN,5);s=SqlitePolicy(path,e)
        for d in DOCS:s.put(d)
        result={'scope':'tiny synthetic, hand-designed training and labels; not held-out representative evaluation',
                'backend':backend,'numpy':np.__version__,'sqlite':sqlite3.sqlite_version,'encoder_identity':e.identity,
                'dimensions':e.dim,'training_texts':len(TRAIN),'queries':len(GOLD),'modes':{},'negative_checks':{}}
        for name,mode,rerank in [('lexical','lexical',False),('vector','vector',False),('hybrid','hybrid',False),('hybrid_rerank','hybrid',True)]:
            rows=[];slices=defaultdict(list)
            for q,y,lang in GOLD:
                pred=[h.chunk.source_id for h in s.search(q,'india','staff',k=3,backend=backend,mode=mode,rerank=rerank)]
                rows.append({'query':q,'gold':y,'slice':lang,'predictions':pred});slices[lang].append((pred,y))
            result['modes'][name]={'top1':retrieval_metrics([r['predictions'] for r in rows],[r['gold'] for r in rows],1),
                                   'top3':retrieval_metrics([r['predictions'] for r in rows],[r['gold'] for r in rows],3),
                                   'slices_top3':{l:retrieval_metrics([p for p,y in xs],[y for p,y in xs],3) for l,xs in slices.items()},'rows':rows}
        neg=result['negative_checks'];h=s.search('hotel lodging','india','staff')[0]
        neg['pre_ranking_acl']=all(x.chunk.source_id!='secret' and x.citation.startswith('india/') for x in s.search('hotel accommodation reimbursement','india','staff',k=20))
        neg['unknown_query_abstains']=not s.search('astronomy nebula','india','staff')
        s.put(replace(DOCS[1],revision=2,roles=frozenset({'audit'})))
        neg['old_hit_revoked']=not s.current(h,'india','staff')
        neg['new_search_revoked']=all(x.chunk.source_id!='travel' for x in s.search('hotel lodging','india','staff',k=20))
        s.close();s=SqlitePolicy(path,e)
        neg['reopen_preserves_revocation']=not s.current(h,'india','staff');s.close()
        assert all(neg.values())
    out=ROOT/'runs/ch17'/('persistent_sqlite_vec.json' if args.sqlite_vec else 'persistent_reference.json')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:{'top1':v['top1'],'top3':v['top3']} for k,v in result['modes'].items()},indent=2));print(neg)
if __name__=='__main__':main()
