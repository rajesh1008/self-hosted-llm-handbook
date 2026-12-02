from shlh.env import record as R
from pathlib import Path
import subprocess


def test_empty_lock_fails_closed():
    assert not R.comparable(R.check({}, {}))
    assert not R.comparable(R.check({'pins':{'layer':{}}}, {}))


def test_shadowed_metadata_blocks_even_matching_version():
    lock={'pins':{'Python packages':{'numpy':'1'}}}
    rec={'Python packages':{'numpy':{'version':'1','shadowed':['1 at another path']}}}
    assert not R.comparable(R.check(lock,rec))


def test_failed_command_not_a_version(monkeypatch):
    monkeypatch.setattr(R.shutil,'which',lambda _: '/synthetic/command')
    monkeypatch.setattr(R.subprocess,'run',lambda *a,**kw:subprocess.CompletedProcess(a,1,'','command failed'))
    assert R._run(['example'])=='not available'


def test_bootstrap_does_not_mask_status():
    script=(Path(__file__).resolve().parents[1]/'env/bootstrap.sh').read_text()
    assert 'if uv run --locked python "$REPO/env/check_env.py"' in script
    assert 'die "environment check failed;' in script
    assert subprocess.run(['sh','-n'],input=script,text=True).returncode==0


def test_model_lock_is_read_only_and_fails_on_tamper(tmp_path):
    import importlib.util,hashlib,copy
    spec=importlib.util.spec_from_file_location('pin_models',Path(__file__).resolve().parents[1]/'env/pin_models.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    import pytest
    p=tmp_path/'config.json';p.write_bytes(b'{}')
    lock={'schema':'shlh.models.lock/1','models':[{'id':'model','repo':'x/y','revision':'a'*40,'files':{'config.json':hashlib.sha256(b'{}').hexdigest()}}]}
    before=copy.deepcopy(lock);m.verify(lock,lambda *args:p);assert lock==before
    p.write_bytes(b'{ }')
    with pytest.raises(ValueError):m.verify(lock,lambda *args:p)
    for invalid in ('','a'*63):
        bad=copy.deepcopy(lock);bad['models'][0]['files']['config.json']=invalid
        with pytest.raises(ValueError):m.verify(bad,lambda *args:pytest.fail('fetch before validation'))
    bad=copy.deepcopy(lock);bad['models'][0]['files']['../config.json']= 'a'*64
    with pytest.raises(ValueError):m.verify(bad,lambda *args:pytest.fail('fetch before validation'))
