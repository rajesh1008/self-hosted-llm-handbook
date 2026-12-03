#!/usr/bin/env python3
"""Offline private adjudication ledger for a completed run_target_acceptance.py output.
No network, no reviewer generation. Supply a separately reviewed JSON list. Output
is a record-level check, not reviewer identity attestation or production acceptance.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.acceptance import Attempt
from shlh.rag.review import reconcile,bind,digest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--attempts',type=Path,required=True);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--rubric',type=Path,required=True);p.add_argument('--reviews',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.attempts.read_text()); rows=[Attempt(**x) for x in r['rows']];c=json.loads(a.candidates.read_text());context={'target_record':r,'rubric':json.loads(a.rubric.read_text())};h=bind(rows,c,context)
    if a.reviews:
        result=reconcile(rows,c,json.loads(a.reviews.read_text()),scope='human_review_records_unattested',context=context)
    else:
        result={'run_digest':h,'candidate_digests':{k:digest(v) for k,v in c.items()},'status':'pending review; no labels generated'}
    fd=os.open(a.out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as f:json.dump(result,f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
