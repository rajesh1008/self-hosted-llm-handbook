"""Executed CPU fixture: invented text and intervals, no speech models."""
import json, pathlib, sys, tempfile, os
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from shlh.audio.alignment import align, words_from_mlx, review_digest, export_reviewed, model_manifest
from shlh.audio.contracts import Turn

def main():
    fixture={'text':' approved maybe later','segments':[{'text':' approved maybe later','words':[{'word':' approved','start':.1,'end':.3},{'word':' maybe','start':.4,'end':.6},{'word':' later','start':.85,'end':.95}]}]}
    draft=align(words_from_mlx(fixture,1),[Turn(0,.7,'speaker_A'),Turn(.4,.8,'speaker_B')],1)
    d=review_digest(draft)
    with tempfile.TemporaryDirectory() as directory:
        p=pathlib.Path(directory)
        try:export_reviewed({'words':[]},d,p)
        except PermissionError: rejected=True
        else:rejected=False
        assert rejected and not list(p.iterdir())
        export_reviewed(draft,d,p); out=p/'transcript.json'
        assert json.loads(out.read_bytes())==draft
        result={'evidence':'CPU_SYNTHETIC','speaker_labels':[w['speaker'] for w in draft['words']], 'overlap_flags':[w['overlap'] for w in draft['words']], 'rejected_modified_approval':rejected,'export_bytes':out.stat().st_size,'mode':oct(out.stat().st_mode&0o777),'export_sha256':d,'real_device':None}
    assert result['speaker_labels']==['S01','UNKNOWN','UNKNOWN'] and result['overlap_flags']==[False,True,False]
    out=ROOT/'runs/ch16/alignment.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
