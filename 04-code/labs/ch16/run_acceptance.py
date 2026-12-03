"""Exercise ledger on invented trial records; never hardware evidence."""
import json, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.audio.acceptance import evaluate_trials
from shlh.audio.contracts import PlaybackFence
# All values invented to exercise the acceptance logic. Real device rows are absent.
fixture=dict(id='planned-a',status='COMPLETE',evidence='FILE_RENDER',same_clock=True,capture_gap=False,
             speech_end_ms=100,endpoint_ms=200,asr_final_ms=300,draft_ready_ms=450,draft_approved_ms=550,
             first_audible_ms=None,quality_accepted=True,privacy_accepted=False,interruption_planned=False)
records=[fixture,dict(id='planned-b',status='CANCELLED'),dict(id='planned-c',status='NOT_EXECUTED')]
result=evaluate_trials(['planned-a','planned-b','planned-c','planned-d'],records,max_response_ms=2000,max_stale_tail_ms=150)
f=PlaybackFence(max_bytes=5760); admitted=f.try_enqueue(0,bytes(5760));full=f.try_enqueue(0,b'12');f.interrupt();stale=f.try_enqueue(0,b'34')
assert result['qualified']==0 and result['conditional_p95_ms'] is None
assert (admitted,full,stale,f.queued_bytes)==('accepted','full','stale',0)
out={'evidence':'CPU_SYNTHETIC_ACCEPTANCE_LOGIC_ONLY','trial_ledger':result,'bounded_queue':{'budget_bytes':5760,'first':admitted,'next':full,'after_interrupt':stale,'queued_bytes':f.queued_bytes}}
p=ROOT/'runs/ch16/acceptance.json';p.write_text(json.dumps(out,indent=2)+'\n');print(p.read_text())
