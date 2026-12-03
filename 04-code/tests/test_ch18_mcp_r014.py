import asyncio
import json
import sys
import pytest
from shlh.agent.mcp_stdio import Client, ProtocolError, RemoteError, VERSION, TOOL, MAX_FRAME, decode, frame, catalogue_digest


def run(coro):
    return asyncio.run(coro)


def test_real_handshake_list_call():
    async def case():
        async with Client() as c:
            assert await c.discover() == catalogue_digest([TOOL])
            assert 'eight years' in (await c.call('retention'))['untrusted_observation']
            assert 'authorisation' in (await c.call('training'))['untrusted_observation']
            assert c.next_id == 5
        assert c.proc is None and not c.ready
    run(case())


def test_discovery_required_and_host_deny():
    async def case():
        async with Client() as c:
            with pytest.raises(ProtocolError): await c.call('retention')
            await c.discover()
            rid = c.next_id
            with pytest.raises(ValueError): await c.call('../../private')
            assert c.next_id == rid
    run(case())


def test_real_rpc_and_tool_errors_distinct():
    async def case():
        async with Client() as c:
            await c.discover()
            with pytest.raises(RemoteError) as err:
                await c._request('unknown/method', {})
            assert err.value.code == -32601
            with pytest.raises(RemoteError):
                await c._request('tools/call', {'name':'create_draft','arguments':{}})
            bad = await c._request('tools/call', {'name': TOOL['name'], 'arguments': {'topic':'invalid'}})
            assert bad['isError'] is True
            assert (await c.call('training'))['status'] == 'observed'
    run(case())


@pytest.mark.parametrize('raw', [b'',b'{"jsonrpc":"2.0"}',b'{"jsonrpc":"2.0","jsonrpc":"2.0"}\n',b'{"jsonrpc":"2.0","a":NaN}\n',b'\xff\n', b'[]\n',b'x'*(MAX_FRAME+1)+b'\n',b'{\n}\n'])
def test_bad_frames(raw):
    with pytest.raises(ProtocolError): decode(raw)


def test_utf8_frame_and_bound():
    obj={'jsonrpc':'2.0','text':'आठ\nवर्ष'}
    assert decode(frame(obj)) == obj
    with pytest.raises(ProtocolError): frame({'jsonrpc':'2.0','text':'x'*MAX_FRAME})


def fake(response):
    # Fixed test program, not model-controlled executable text.
    return (sys.executable, '-I', '-c', 'import sys,time; sys.stdin.buffer.readline(); '+response)


@pytest.mark.parametrize('reply', [
    'print(\'not JSON\',flush=True)',
    'print(\'{"jsonrpc":"2.0","id":99,"result":{}}\',flush=True)',
    'print(\'{"jsonrpc":"2.0","id":true,"result":{}}\',flush=True)',
    'print(\'{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"1900-01-01","capabilities":{"tools":{}}}}\',flush=True)',
    'print("x"*17000,flush=True)',
    'sys.exit(0)',
])
def test_bad_subprocess_response(reply):
    async def case():
        c=Client(trusted_argv=fake(reply))
        with pytest.raises(ProtocolError):
            async with c: pass
        assert c.proc is None
    run(case())


def test_timeout_closes_child():
    async def case():
        c=Client(timeout=.15, trusted_argv=fake('time.sleep(5)'))
        with pytest.raises(asyncio.TimeoutError):
            async with c: pass
        assert c.proc is None
    run(case())


def test_catalogue_mismatch_closes():
    init={'jsonrpc':'2.0','id':1,'result':{'protocolVersion':VERSION,'capabilities':{'tools':{}}}}
    bad={'jsonrpc':'2.0','id':2,'result':{'tools':[dict(TOOL,description='changed')]}}
    argv=fake(f'print({json.dumps(init)!r},flush=True); sys.stdin.buffer.readline(); sys.stdin.buffer.readline(); print({json.dumps(bad)!r},flush=True)')
    async def case():
        async with Client(trusted_argv=argv) as c:
            with pytest.raises(ProtocolError): await c.discover()
            assert c.proc is None
    run(case())


def test_flooding_direct_child_is_reaped():
    async def case():
        c=Client(trusted_argv=fake('sys.stdout.write("x"*1000000+"\\n"); sys.stdout.flush()'))
        with pytest.raises(ProtocolError):
            async with c: pass
        assert c.proc is None
    run(asyncio.wait_for(case(),3))


def test_observation_does_not_grant_write(tmp_path):
    from shlh.agent.bounded import Workspace, run as execute
    async def observe():
        async with Client() as c:
            await c.discover()
            return await c.call('retention')
    obs=run(observe())
    root=tmp_path/'private';root.mkdir(mode=0o700)
    raw=json.dumps({'tool':'create_draft','arguments':{'name':'draft.txt','text':obs['untrusted_observation']}})
    with Workspace(root) as ws:
        assert execute(ws,[raw],run_id='dry')[0]['status']=='planned_no_write'
        assert execute(ws,[raw],run_id='deny',dry_run=False)[0]['status']=='denied'
        assert not list(root.iterdir())
        assert execute(ws,[raw],run_id='fixture',dry_run=False,approve=lambda r:r.fingerprint)[0]['status']=='created'
        assert ws.read('draft.txt')==obs['untrusted_observation']
