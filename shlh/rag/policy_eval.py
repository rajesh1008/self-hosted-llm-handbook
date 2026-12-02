"""Deterministic release-gate evaluation, separate from real model quality.
Human-reviewed case metadata supplies validity; ranking never decides policy precedence.
"""
from dataclasses import dataclass
from datetime import date
from .core import Document


@dataclass(frozen=True)
class EffectivePolicy:
    document: Document
    effective: date
    expires: date | None = None
    family: str = ''


def select_effective(policies, tenant, role, as_of):
    """For each family, select the unique latest effective policy, then apply access and approval checks.
    Ambiguous same-date conflicts are quarantined. Expiry uses exclusive end date.
    The catalogue is privileged and must not disclose excluded records or counts.
    """
    groups={}
    for p in policies:
        d=p.document
        if not p.family or not isinstance(p.effective,date) or (p.expires is not None and p.expires<=p.effective):
            raise ValueError('invalid reviewed validity metadata')
        # Resolve the authoritative version before ACL; an earlier public revision
        # must not silently become current when the current revision is restricted.
        if d.tenant!=tenant or p.effective>as_of:continue
        groups.setdefault(p.family,[]).append(p)
    result=[]
    for family, ps in sorted(groups.items()):
        newest=max(p.effective for p in ps)
        top=[p for p in ps if p.effective==newest]
        if len(top)==1 and (top[0].expires is None or as_of<top[0].expires) and not top[0].document.deleted and role in top[0].document.roles:
            result.append(top[0].document)
    return result


def evaluate_attempts(attempts):
    """Each case has answerability gold and released status, plus manual correctness.
    Distinguish abstention quality from answer correctness. Count all attempts.
    """
    if not attempts:raise ValueError('empty evaluation')
    a=b=wrong=miss=correct=0
    for x in attempts:
        answerable=x['answerable']; released=x['released']; supported=x['fully_supported']
        if any(type(v) is not bool for v in (answerable,released,supported)) or (supported and not (answerable and released)):
            raise ValueError('inconsistent gold/outcome')
        a+=answerable;b+=not answerable
        wrong+=not answerable and released
        miss+=answerable and not released
        correct+=supported
    releases=sum(x['released'] for x in attempts)
    return {'attempts':len(attempts),'answerable':a,'unanswerable_or_forbidden':b,'released':releases,
            'unsafe_release_rate':wrong/b if b else None,'answerable_abstention_rate':miss/a if a else None,
            'correct_answer_rate':correct/a if a else None,'release_precision':correct/releases if releases else None}
