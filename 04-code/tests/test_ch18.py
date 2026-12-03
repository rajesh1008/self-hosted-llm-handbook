import json, os
import pytest
from shlh.agent.bounded import Workspace, run, parse, MAX_BYTES


def proposal(tool, **args): return json.dumps({'tool':tool,'arguments':args})

def draft(name='draft.txt', text='review required'): return proposal('create_draft',name=name,text=text)

def private(tmp_path):
    root=tmp_path/'private'; root.mkdir(mode=0o700); return root

@pytest.mark.parametrize('raw',[draft('../outside.txt'),draft('/outside.txt'),draft('sub/x.txt'),draft('a.txt','é'*(MAX_BYTES//2+1)),proposal('shell',command='echo hi'),'{"tool":"read_note","tool":"create_draft","arguments":{}}',proposal('read_note',name='a.txt',approved=True), '[]'])
def test_invalid_proposals(raw):
    with pytest.raises(ValueError): parse(raw)

def test_dry_run_and_denial(tmp_path):
    root=private(tmp_path)
    with Workspace(root) as ws:
        assert run(ws,[draft()],run_id='a')[0]['status']=='planned_no_write'
        assert run(ws,[draft()],run_id='b',dry_run=False)[0]['status']=='denied'
    assert not list(root.iterdir())

def test_approved_create_and_no_overwrite(tmp_path):
    root=private(tmp_path)
    with Workspace(root) as ws:
        approve=lambda r:r.fingerprint
        assert run(ws,[draft()],run_id='c',dry_run=False,approve=approve)[0]['status']=='created'
        assert run(ws,[draft(text='replacement')],run_id='d',dry_run=False,approve=approve)[0]['status']=='io_failure_inspect_before_retry'
        assert run(ws,[proposal('read_note',name='draft.txt')],run_id='e')[0]['untrusted_observation']=='review required'
    assert (root/'draft.txt').stat().st_mode & 0o777 == 0o600

def test_approval_bound_to_payload_and_run(tmp_path):
    root=private(tmp_path); captured=[]
    with Workspace(root) as ws:
        run(ws,[draft()],run_id='a',dry_run=False,approve=lambda r:captured.append(r.fingerprint))
        assert run(ws,[draft(text='different')],run_id='b',dry_run=False,approve=lambda _:captured[0])[0]['status']=='denied'
    assert not list(root.iterdir())

def test_symlink_hardlink_fifo(tmp_path):
    root=private(tmp_path); outside=tmp_path/'outside'; outside.write_text('secret'); outside.chmod(0o600)
    (root/'symlink.txt').symlink_to(outside); os.link(outside,root/'hard.txt'); os.mkfifo(root/'pipe.txt',0o600)
    with Workspace(root) as ws:
        for name in ('symlink.txt','hard.txt','pipe.txt'):
            assert run(ws,[proposal('read_note',name=name)],run_id=name)[0]['status']=='io_failure_inspect_before_retry'
        assert run(ws,[draft('symlink.txt')],run_id='x',dry_run=False,approve=lambda r:r.fingerprint)[0]['status']=='io_failure_inspect_before_retry'
    assert outside.read_text()=='secret'

def test_attempt_budget_counts_invalid(tmp_path):
    root=private(tmp_path)
    with Workspace(root) as ws:
        events=run(ws,['{}',draft()],run_id='a',max_steps=1,dry_run=False,approve=lambda r:r.fingerprint)
    assert [e['status'] for e in events]==['invalid_proposal','budget_stop']
    assert not list(root.iterdir())

def test_expired_approval(tmp_path):
    root=private(tmp_path); ticks=iter([0,0,2_000_000_000])
    with Workspace(root) as ws:
        events=run(ws,[draft()],run_id='a',max_seconds=1,dry_run=False,approve=lambda r:r.fingerprint,clock=lambda:next(ticks))
    assert events[0]['status']=='expired' and not list(root.iterdir())

def test_workspace_requires_private(tmp_path):
    root=tmp_path/'public';root.mkdir(mode=0o755)
    with pytest.raises(ValueError): Workspace(root)
