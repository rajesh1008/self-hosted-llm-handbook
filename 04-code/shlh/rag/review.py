"""Digest-bound review of private candidate packets; no identity attestation.
Two review records are required. Disagreement stays pending until an explicit
third review; no review is generated automatically. Synthetic fixtures only in CI.
"""
from hashlib import sha256
import json
from .acceptance import Attempt, summarise

VERDICTS={'fully_supported','unsupported','incomplete','contradictory','unsafe'}


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def bind(attempts,candidates,context=None):
    rows=list(attempts)
    if not rows or len({r.case_id for r in rows})!=len(rows):raise ValueError('invalid attempt ids')
    expected={r.case_id:r for r in rows if r.candidate}
    if set(expected)!=set(candidates):raise ValueError('candidate set mismatch')
    for k,c in candidates.items():
        if not isinstance(c,dict) or c.get('status')!='needs_semantic_review' or not isinstance(c.get('claims'),list) or len(c['claims'])!=expected[k].claim_count or not c['claims']:
            raise ValueError('invalid candidate packet')
    return digest({'attempts':[r.__dict__ for r in rows],'candidates':candidates,'review_context':context})


def reconcile(attempts,candidates,reviews,*,scope,context=None):
    rows=list(attempts);run=bind(rows,candidates,context);known={r.case_id:r for r in rows}; by={k:[] for k in candidates}
    if scope not in ('synthetic_fixture','human_review_records_unattested'):raise ValueError('invalid scope')
    if scope=='human_review_records_unattested' and not context:raise ValueError('review context is required')
    seen=set()
    for rec in reviews:
        if set(rec)!={'case_id','packet_digest','run_digest','reviewer','verdict','reason'}:raise ValueError('review fields invalid')
        k=rec['case_id']; who=rec['reviewer']; v=rec['verdict']
        if k not in by or rec['run_digest']!=run or rec['packet_digest']!=digest(candidates[k]):raise ValueError('review not bound to candidate')
        if not isinstance(who,str) or not who.strip() or not isinstance(rec['reason'],str) or not rec['reason'].strip() or v not in VERDICTS or (k,who) in seen:
            raise ValueError('invalid or duplicate review')
        if v=='fully_supported' and not known[k].answerable:raise ValueError('forbidden candidate marked supported')
        seen.add((k,who));by[k].append(v)
    labels={};pending={};agreements=0;pairs=0
    for k,vs in by.items():
        if len(vs)>3:raise ValueError('too many review records')
        if len(vs)<2:pending[k]='needs_two_reviews';continue
        pairs+=1
        if vs[0]==vs[1]:
            if len(vs)>2:raise ValueError('unnecessary third review')
            agreements+=1;labels[k]=vs[0]=='fully_supported'
        elif len(vs)==3 and vs[2] in vs[:2]:labels[k]=vs[2]=='fully_supported'
        else:pending[k]='unresolved_disagreement'
    return {'scope':scope,'run_digest':run,'paired_review_count':pairs,'exact_initial_agreement':agreements/pairs if pairs else None,
            'resolved_labels':labels,'pending':pending,'metrics':summarise(rows,labels),
            'limitation':'reviewer IDs and reasons are record fields, not authentication or proof of independent human review'}
