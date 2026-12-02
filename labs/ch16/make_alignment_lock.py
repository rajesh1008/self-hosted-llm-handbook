"""Generate candidate byte inventory, not a source-provenance attestation."""
import importlib.metadata as md, pathlib, json, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from shlh.audio.alignment import model_manifest
if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('usage: make_alignment_lock.py ASR_DIR DIAR_DIR')
    print(json.dumps({'versions':{k:md.version(k) for k in ('mlx-whisper','pyannote.audio','torch','numpy')},'asr_files':model_manifest(sys.argv[1]),'diar_files':model_manifest(sys.argv[2])},indent=2,sort_keys=True))
