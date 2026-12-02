"""Convert reviewed sample annotations to the acceptance ledger.
Neither the waveform nor an annotation proves it was recorded on a device.
The operator must review calibration, continuity, provenance and quality.
"""
import io, wave, hashlib
from math import isfinite
from .alignment import review_digest
from .acceptance import REQUIRED


def capture_record(wav_bytes, annotation, approval, software):
    if review_digest(annotation)!=approval: raise PermissionError('annotation review mismatch')
    if hashlib.sha256(wav_bytes).hexdigest()!=annotation['capture_sha256']:
        raise ValueError('capture identity mismatch')
    if software.get('status')!='COMPLETE_SOFTWARE_ONLY' or software.get('evidence')!='SOFTWARE_PLAYBACK_INVOCATION_ONLY':
        raise ValueError('require completed software observation')
    if (annotation['audio_sha256']!=software['audio_sha256'] or annotation['notes_sha256']!=software['notes_sha256']):
        raise ValueError('capture not linked to approved output')
    with wave.open(io.BytesIO(wav_bytes),'rb') as w:
        hz,n=w.getframerate(),w.getnframes()
        if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!='NONE' or hz<=0 or n<=0:
            raise ValueError('require nonempty mono PCM16 reference capture')
        if len(w.readframes(n))!=n*2: raise ValueError('truncated reference capture')
    # Values are operator-labelled indices on the same reference waveform.
    # Software milestones must have been mapped to that timeline by a reviewed
    # calibration; no conversion from an afplay duration to audible onset.
    samples=annotation['samples']; expected={k.removesuffix('_ms') for k in REQUIRED}
    interrupt=annotation['interruption_planned']
    if type(interrupt) is not bool: raise ValueError('interruption roster missing')
    if interrupt: expected|={'interruption','last_stale_audible'}
    if set(samples)!=expected or any(type(v) is not int or not 0<=v<n for v in samples.values()):
        raise ValueError('missing or out-of-range sample annotation')
    uncertainty=annotation['interval_uncertainty_ms']
    if not isinstance(uncertainty,(int,float)) or isinstance(uncertainty,bool) or not isfinite(uncertainty) or uncertainty<0:
        raise ValueError('invalid timing uncertainty')
    calibration=annotation['calibration']
    if not isinstance(calibration,str) or not calibration.strip(): raise ValueError('calibration description missing')
    kind=annotation['evidence_kind']
    if kind not in ('SYNTHETIC_FIXTURE','REVIEWED_DEVICE_CAPTURE'): raise ValueError('unrecognised evidence provenance')
    return dict(id=annotation['id'],status='COMPLETE',
        evidence='CALIBRATED_AUDIBLE_CAPTURE' if kind=='REVIEWED_DEVICE_CAPTURE' else 'SYNTHETIC_CAPTURE',
        same_clock=annotation['calibration_accepted'] is True,capture_gap=annotation['capture_gap'],
        quality_accepted=annotation['quality_accepted'],privacy_accepted=annotation['privacy_accepted'],
        interruption_planned=interrupt,interval_uncertainty_ms=uncertainty,
        capture_sha256=annotation['capture_sha256'],annotation_sha256=approval,
        audio_sha256=annotation['audio_sha256'],notes_sha256=annotation['notes_sha256'],
        sample_rate_hz=hz,**{k+'_ms':1000*v/hz for k,v in samples.items()})
