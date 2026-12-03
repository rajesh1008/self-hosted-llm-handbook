"""Frozen, multi-facet retrieval evaluation. No semantic judgements are inferred.
All IDs denote adjudicated current, authorised evidence spans, not doc titles.
"""
from dataclasses import dataclass
from math import isfinite, log, expm1
from hashlib import sha256
import json

@dataclass(frozen=True)
class Gold:
    case: str
    slice: str
    # Each mandatory facet may be supported by any one of its alternative spans.
    facets: tuple[frozenset[str], ...]
    eligible: frozenset[str]

    def __post_init__(self):
        if not self.case or not self.slice or any(not f or not f <= self.eligible for f in self.facets):
            raise ValueError('invalid gold evidence')


def evaluate(gold, results, k):
    gold=list(gold)
    if type(k) is not int or k<1 or not gold or len({g.case for g in gold})!=len(gold) or set(results)!={g.case for g in gold}:
        raise ValueError('incomplete or duplicated cohort')
    rows=[]
    for g in gold:
        pred=list(results[g.case]); top=pred[:k]
        if any(not isinstance(x,str) or not x for x in pred) or len(set(pred))!=len(pred):
            raise ValueError('invalid or duplicated span IDs')
        hits=set(top); forbidden=set(pred)-g.eligible
        found=sum(bool(hits & f) for f in g.facets)
        # All ranked candidates (not just displayed ones) are subject to eligibility.
        rows.append(dict(case=g.case,slice=g.slice,answerable=bool(g.facets),facets=len(g.facets),found=found,
                         facet_recall=found/len(g.facets) if g.facets else None,
                         complete=bool(g.facets) and found==len(g.facets) and not forbidden,
                         forbidden=len(forbidden),returned=len(pred),empty=not pred))
    a=[r for r in rows if r['answerable']]; n=[r for r in rows if not r['answerable']]
    ratio=lambda x,y:x/y if y else None
    identity=sha256(json.dumps(sorted([(g.case,g.slice,sorted(sorted(f) for f in g.facets),sorted(g.eligible)) for g in gold]),separators=(',',':')).encode()).hexdigest()
    return {'k':k,'gold_digest':identity,'rows':rows,'answerable':len(a),'unanswerable':len(n),
            'macro_facet_recall':ratio(sum(r['facet_recall'] for r in a),len(a)),
            'qualifier_complete_rate':ratio(sum(r['complete'] for r in a),len(a)),
            'ineligible_query_rate':ratio(sum(r['forbidden']>0 for r in rows),len(rows)),
            'unanswerable_nonempty_rate':ratio(sum(not r['empty'] for r in n),len(n))}


def zero_event_upper(n, alpha=.05):
    """Exact one-sided binomial upper confidence bound for zero events.
    Requires independent, identically distributed Bernoulli trials; not a security guarantee.
    """
    if type(n) is not int or n<=0 or not isfinite(alpha) or not 0<alpha<1:raise ValueError('invalid binomial inputs')
    return -expm1(log(alpha)/n)


def paired_complete_counts(a,b):
    """Same frozen cases, slice, denominator and k; counts, not a significance claim."""
    if a['k']!=b['k'] or a['gold_digest']!=b['gold_digest']:raise ValueError('different cutoff or gold evidence')
    x={r['case']:r for r in a['rows']};y={r['case']:r for r in b['rows']}
    if set(x)!=set(y) or any((x[i]['slice'],x[i]['facets'])!=(y[i]['slice'],y[i]['facets']) for i in x):
        raise ValueError('different cohort')
    pairs=[(x[i]['complete'],y[i]['complete']) for i in x if x[i]['answerable']]
    return {'both':pairs.count((True,True)), 'baseline_only':pairs.count((True,False)),
            'candidate_only':pairs.count((False,True)), 'neither':pairs.count((False,False)),
            'delta':(pairs.count((False,True))-pairs.count((True,False)))/len(pairs) if pairs else None}
