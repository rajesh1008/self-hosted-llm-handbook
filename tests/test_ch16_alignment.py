import os, sys, json
from pathlib import Path
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))
import pytest
from shlh.audio.alignment import Word, words_from_mlx, align, review_digest, export_reviewed, model_manifest
from shlh.audio.contracts import Turn

def sample():
    return {'text':' yes no','segments':[{'text':' yes no','words':[{'word':' yes','start':0.1,'end':0.4},{'word':' no','start':0.4,'end':0.8}]}]}

def test_join_and_anonymise():
    r=align(words_from_mlx(sample(),1),[Turn(0,.4,'external-ID'),Turn(.4,.9,'other-ID')],1)
    assert [w['speaker'] for w in r['words']]==['S01','S02']
    assert 'external-ID' not in json.dumps(r)

def test_overlapping_speech_not_assigned():
    r=align([Word(.1,.6,'yes')],[Turn(0,.9,'A'),Turn(.4,.8,'B')],1)
    assert r['words'][0]['speaker']=='UNKNOWN' and r['words'][0]['overlap']

def test_gap_unknown():
    assert align([Word(.1,.2,'yes')],[],1)['words'][0]['speaker']=='UNKNOWN'

@pytest.mark.parametrize('change',[{'start':-.1},{'end':2},{'word':'different'},{'end':float('nan')}])
def test_bad_word(change):
    s=sample();s['segments'][0]['words'][0].update(change)
    with pytest.raises(ValueError): words_from_mlx(s,1)

def test_missing_timestamps():
    s=sample();s['segments'][0].pop('words')
    with pytest.raises(ValueError): words_from_mlx(s,1)

def test_review_export(tmp_path):
    tmp_path.chmod(0o700);d={'words':[{'text':'approved'}]};digest=review_digest(d)
    with pytest.raises(PermissionError):export_reviewed({'words':[]},digest,tmp_path)
    assert not list(tmp_path.iterdir())
    export_reviewed(d,digest,tmp_path)
    assert json.loads((tmp_path/'transcript.json').read_text())==d
    assert (tmp_path/'transcript.json').stat().st_mode&0o777==0o600
    with pytest.raises(FileExistsError):export_reviewed(d,digest,tmp_path)
    with pytest.raises(ValueError):export_reviewed(d,digest,tmp_path,'../escape')

def test_export_rejects_shared_dir(tmp_path):
    tmp_path.chmod(0o755);d={}
    with pytest.raises(PermissionError):export_reviewed(d,review_digest(d),tmp_path)

def test_manifest_change_and_symlink(tmp_path):
    f=tmp_path/'weights';f.write_bytes(b'first');m=model_manifest(tmp_path);f.write_bytes(b'next');assert m!=model_manifest(tmp_path)
    (tmp_path/'link').symlink_to(f)
    with pytest.raises(ValueError): model_manifest(tmp_path)
