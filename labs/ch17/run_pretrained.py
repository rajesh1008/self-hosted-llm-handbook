"""Candidate target evaluation, NOT EXECUTED here.
Use only synthetic fixture data; no downloads or remote service fallback.
Requires a reviewed local model manifest and installed dependency lock.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import argparse, json, sys, tempfile
from importlib.metadata import distributions
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.persistent import LocalSentenceEncoder,SqlitePolicy
from shlh.rag.fixture17 import DOCS
from shlh.rag.core import retrieval_metrics
from run_persistent import GOLD


def installed():
    return {d.metadata['Name'].lower().replace('_','-'):d.version for d in distributions() if d.metadata.get('Name')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--runtime-lock',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--sqlite-vec',action='store_true')
    a=p.parse_args();lock=json.loads(a.runtime_lock.read_text());current=installed()
    if lock!=current:raise SystemExit('installed package versions do not equal approved environment lock')
    manifest=json.loads(a.manifest.read_text());e=LocalSentenceEncoder(a.model_dir,manifest)
    with tempfile.TemporaryDirectory() as t:
        store=SqlitePolicy(Path(t)/'p.db',e)
        try:
            for d in DOCS:store.put(d)
            result={'scope':'synthetic labelled fixture only','encoder':e.identity,'dim':e.dim,'runtime':current,'modes':{},'sqlite_vec_parity':None}
            for mode in ('lexical','vector','hybrid'):
                rows=[];slices=defaultdict(list)
                for q,y,lang in GOLD:
                    hits=store.search(q,'india','staff',mode=mode,k=3)
                    assert all(store.current(h,'india','staff') for h in hits)
                    pred=[h.chunk.source_id for h in hits];rows.append((q,y,lang,pred));slices[lang].append((pred,y))
                result['modes'][mode]={'rows':rows,'slices':{l:retrieval_metrics([p for p,y in rs],[y for p,y in rs],3) for l,rs in slices.items()}}
            if a.sqlite_vec:
                comparisons=[]
                for q,y,lang in GOLD:
                    ref=store.search(q,'india','staff',k=20,mode='vector')
                    vec=store.search(q,'india','staff',k=20,mode='vector',backend='sqlite-vec')
                    comparisons.append({'query':q,'exact_order':[h.citation for h in ref]==[h.citation for h in vec],
                                        'same_candidates':{h.citation for h in ref}=={h.citation for h in vec}})
                result['sqlite_vec_parity']=comparisons
        finally:store.close()
    with a.out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
