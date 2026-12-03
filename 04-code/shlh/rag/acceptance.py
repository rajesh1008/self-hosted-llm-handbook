"""Private attempt ledger for RAG. Timings are client-side, not GPU measurements.
An admitted structural candidate is not an authorised or semantically correct answer.
A soft delivery deadline rejects a late result; it does not cancel in-flight work.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from time import perf_counter_ns
from .provenance import propose_claims

@dataclass(frozen=True)
class Attempt:
    case_id: str
    slice: str
    answerable: bool
    candidate: bool
    reason: str
    elapsed_ms: float
    stages: dict
    claim_count: int


def run_attempt(case_id, slice_name, answerable, store, session, question, tenant, role,
                count_messages, *, deadline_ms, strict_count=False, clock=perf_counter_ns):
    if not case_id or not slice_name or type(answerable) is not bool or not isfinite(deadline_ms) or deadline_ms<=0:
        raise ValueError('invalid attempt contract')
    t=clock();trace={}
    try:
        result=propose_claims(store,session,question,tenant,role,count_messages,strict_count=strict_count,trace=trace)
    except (ValueError,RuntimeError,TypeError,OSError,KeyError):
        result={'status':'abstain','claims':[]};trace['terminal_reason']='attempt_error'
    elapsed=(clock()-t)/1e6
    if elapsed<0 or not isfinite(elapsed):raise ValueError('invalid monotonic clock')
    candidate=result['status']=='needs_semantic_review'
    reason=trace.pop('terminal_reason','unknown')
    if elapsed>deadline_ms:
        reason='deadline_exceeded';candidate=False
    return Attempt(case_id,slice_name,answerable,candidate,reason,elapsed,trace,len(result['claims']) if candidate else 0), (result if candidate else {'status':'abstain','claims':[]})


def nearest_rank(values,q):
    if not 0<q<=1:raise ValueError('invalid quantile')
    xs=sorted(values)
    if any(not isfinite(x) or x<0 for x in xs):raise ValueError('invalid duration')
    return xs[ceil(q*len(xs))-1] if xs else None


def summarise(attempts, adjudication=None):
    """Adjudication maps admitted IDs to independently assigned booleans.
    Missing labels stay pending; coverage/precision are null until every candidate is labelled.
    No case may silently disappear from the attempted denominator.
    """
    rows=list(attempts);ids=[a.case_id for a in rows]
    if not rows or len(set(ids))!=len(ids):raise ValueError('empty or duplicate attempt set')
    admitted={a.case_id for a in rows if a.candidate};labels=dict(adjudication or {})
    if not set(labels)<=admitted or any(type(x) is not bool for x in labels.values()):raise ValueError('invalid labels')
    by_id={a.case_id:a for a in rows}
    if any(ok and not by_id[i].answerable for i,ok in labels.items()):raise ValueError('forbidden candidate cannot count as correct')
    a=sum(x.answerable for x in rows);u=len(rows)-a;complete=set(labels)==admitted
    ratio=lambda n,d:n/d if d else None
    return {'attempts':len(rows),'answerable':a,'unanswerable_or_forbidden':u,'candidates':len(admitted),
            'candidate_rate':ratio(len(admitted),len(rows)),
            'unsafe_candidate_rate':ratio(sum(not x.answerable and x.candidate for x in rows),u),
            'answerable_abstention_rate':ratio(sum(x.answerable and not x.candidate for x in rows),a),
            'adjudication_pending':len(admitted-set(labels)),
            'correct_answer_coverage':ratio(sum(labels.values()),a) if complete else None,
            'candidate_precision':ratio(sum(labels.values()),len(admitted)) if complete else None,
            'p95_all_ms':nearest_rank([x.elapsed_ms for x in rows],.95),
            'p95_candidates_ms':nearest_rank([x.elapsed_ms for x in rows if x.candidate],.95),
            'terminal_counts':{k:sum(x.reason==k for x in rows) for k in sorted({x.reason for x in rows})}}
