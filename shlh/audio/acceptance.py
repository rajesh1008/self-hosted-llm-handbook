"""Measurement ledger for a bounded set of planned voice trials.

No microphone access. Validates evidence structure and computes qualified rates,
never attests that a supplied record actually came from hardware.
"""
from math import isfinite, ceil

REQUIRED = ('speech_end_ms','endpoint_ms','asr_final_ms','draft_ready_ms',
            'draft_approved_ms','first_audible_ms')


def _time(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v) and v >= 0


def evaluate_trials(planned_ids, records, *, max_response_ms, max_stale_tail_ms):
    """Times must already share a calibrated clock and unit.

    If interval_uncertainty_ms is supplied, use its conservative upper bound
    for both response and stale-tail deadline checks. Legacy fixture records
    omit it and use zero; real capture adapters must provide it.
    Distinguish application latency (including human review) from post-approval
    playback latency. All planned trials stay in the denominator. A file render,
    software callback or synthetic event cannot qualify as measured audible output.
    """
    ids = list(planned_ids)
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(i,str) and i for i in ids):
        raise ValueError('nonempty unique planned trial IDs required')
    if not all(_time(v) for v in (max_response_ms,max_stale_tail_ms)):
        raise ValueError('nonnegative finite budgets required')
    seen = {}
    for row in records:
        i = row['id']
        if i not in ids or i in seen:
            raise ValueError('unexpected or duplicate trial')
        seen[i] = row
    rows=[]; latency=[]
    for i in ids:
        row=seen.get(i)
        reason='missing'; values=None
        if row is not None:
            status=row.get('status')
            if status not in ('COMPLETE','FAILED','CANCELLED','NOT_EXECUTED'):
                raise ValueError('unknown trial status')
            reason=status.lower()
            if status=='COMPLETE':
                if row.get('evidence')!='CALIBRATED_AUDIBLE_CAPTURE': reason='not_audible_evidence'
                elif row.get('same_clock') is not True: reason='unverified_clock'
                elif row.get('capture_gap') is not False: reason='gap_or_unknown'
                elif any(not _time(row.get(k)) for k in REQUIRED): reason='missing_timing'
                else:
                    values=[row[k] for k in REQUIRED]
                    if values!=sorted(values): reason='invalid_order'; values=None
                    else:
                        observed=values[-1]-values[0]; latency.append(observed)
                        reason='qualified'
                        if row.get('quality_accepted') is not True or row.get('privacy_accepted') is not True:
                            reason='quality_or_privacy'
                        elif not _time(row.get('interval_uncertainty_ms',0)): reason='invalid_uncertainty'
                        elif observed+row.get('interval_uncertainty_ms',0)>max_response_ms: reason='response_budget'
                        elif row.get('interruption_planned') is True:
                            at,stop=row.get('interruption_ms'),row.get('last_stale_audible_ms')
                            if not (_time(at) and _time(stop) and stop>=at>=values[-1]): reason='missing_interruption_evidence'
                            elif stop-at+row.get('interval_uncertainty_ms',0)>max_stale_tail_ms: reason='stale_audio_budget'
                        elif row.get('interruption_planned') is not False:
                            reason='missing_interruption_plan'
        output={'id':i,'verdict':reason}
        if values is not None:
            output.update(end_to_audible_ms=values[-1]-values[0], endpoint_delay_ms=values[1]-values[0],
                          human_review_ms=values[4]-values[3], approved_to_audible_ms=values[-1]-values[4])
        rows.append(output)
    qualified=sum(r['verdict']=='qualified' for r in rows)
    latency.sort()
    return {'planned':len(ids),'qualified':qualified,'qualified_fraction':qualified/len(ids),
            'observed_timing_count':len(latency),'conditional_p95_ms':latency[ceil(.95*len(latency))-1] if latency else None,
            'rows':rows,'warning':'Structural evaluation only; device evidence and calibration require independent review.'}
