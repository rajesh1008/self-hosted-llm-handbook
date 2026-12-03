import json, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from shlh.audio.contracts import *
errors,n,wer=corpus_wer([('approve the payment tomorrow','approve payment tomorrow'),('','hello'),('do not pay','do pay')])
ts=[Turn(0,2,'S0'),Turn(1,3,'S1')]
f=PlaybackFence(); f.enqueue(0,b'queued'); f.interrupt(); stale=f.enqueue(0,b'late'); f.enqueue(1,b'new')
result={'evidence':'CPU_SYNTHETIC_CONTRACTS_NOT_ASR','edit_errors':errors,'reference_words':n,'micro_wer':wer,'speaker_labels':[attribute_word(a,b,ts) for a,b in [(0,.5),(1.2,1.8),(2.1,2.5),(3.1,3.4)]],'late_old_generation_accepted':stale,'new_generation_payload':f.dequeue().decode()}
assert result['speaker_labels']==['S0','UNKNOWN','S1','UNKNOWN'] and not stale and wer==3/7
out=ROOT/'runs/ch16/contracts.json';out.write_text(json.dumps(result,indent=2)+'\n');print(out.read_text())
