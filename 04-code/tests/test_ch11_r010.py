from pathlib import Path
import subprocess,sys,json
import pytest
from shlh.ollama import store as S,serve as SV,modelfile as MF

@pytest.mark.parametrize('name',['../evil:tag','x/../z:t','base:','x//y:z','foo\\bar:t','foo/bar/baz:t'])
def test_bad_model_name(name):
    with pytest.raises(ValueError):S.parse_name(name)


def test_bad_digest_and_symlink(tmp_path):
    with pytest.raises(ValueError):S.blob_path(str(tmp_path),'../../oops')
    outside=tmp_path/'outside';outside.mkdir();root=tmp_path/'root';root.mkdir();(root/'blobs').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError):S.put_blob(str(root),b'payload')


def test_duplicate_layers_counted_once(tmp_path):
    name=S.parse_name('base:v1');S.write_manifest(str(tmp_path),name,[('model',b'weights'),('other',b'weights')])
    assert S.freed_by_removing(str(tmp_path),name)==9 # 7-byte layer + 2-byte config


def test_corrupt_existing_blob_not_reused(tmp_path):
    r=str(tmp_path);info=S.put_blob(r,b'abc');Path(S.blob_path(r,info['digest'])).write_bytes(b'bad')
    with pytest.raises(ValueError):S.put_blob(r,b'abc')


def test_pin_rejects_corrupt_or_empty_lock(tmp_path):
    r=str(tmp_path);name=S.parse_name('base:v1');S.write_manifest(r,name,[('model',b'weights')])
    script=Path(__file__).resolve().parents[1]/'local/ollama/pin_ollama.py'
    cmd=[sys.executable,str(script),'--models',r]
    lock=tmp_path/'empty.json';lock.write_text(json.dumps({'schema':'shlh.ollama.lock/1','models':[]}))
    assert subprocess.run(cmd+['--check',str(lock)],capture_output=True).returncode==1
    pinned=subprocess.run(cmd+['--pin','base:v1'],capture_output=True,check=True);x=json.loads(pinned.stdout)
    x['models'][0]['weights'][0]['size']=0;lock.write_text(json.dumps(x))
    assert subprocess.run(cmd+['--check',str(lock)],capture_output=True).returncode==1
    man,_=S.read_manifest(r,name);Path(S.blob_path(r,man['layers'][0]['digest'])).write_bytes(b'changed')
    assert subprocess.run(cmd+['--pin','base:v1'],capture_output=True).returncode==1


def test_cache_count_qualified_only():
    r=dict(load_duration=21000000,prompt_eval_duration=168000000,eval_duration=575000000,total_duration=812000000,prompt_eval_count=1850,eval_count=46)
    assert SV.timing(r).qualified_prompt_tok_s() is None
    assert SV.timing(dict(r,prompt_eval_cached_count=1600)).qualified_prompt_tok_s()==pytest.approx(250/.168)
    with pytest.raises(ValueError):SV.timing(dict(r,prompt_eval_cached_count=1851))
    with pytest.raises(ValueError):SV.timing({})


def test_invalid_modelfile_values():
    m=MF.parse('FROM base:v1\nPARAMETER num_ctx -1\nPARAMETER num_predict 12\nPARAMETER temperature nan\nPARAMETER top_p 1.5\nREQUIRES nonsense\n')
    assert {'L2','L6','L7'}<={k for k,_ in MF.lint(m)}


def test_bad_capacity_inputs():
    with pytest.raises(ValueError):SV.default_ctx('tier',float('nan'))
    with pytest.raises(ValueError):SV.reloads_per_hour(-1,5)
