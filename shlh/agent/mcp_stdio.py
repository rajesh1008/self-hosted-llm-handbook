"""Small serial MCP 2025-11-25 stdio teaching subset; not a general SDK.
Only trusted host code selects argv and the expected catalogue. No mutation tool,
no shell, no server-initiated calls, no pagination, no arbitrary filesystem access.
"""
import asyncio
import hashlib
import json
import math
import os
import sys
from pathlib import Path

VERSION = '2025-11-25'
MAX_FRAME = 16384  # bytes including newline
TOOL = {'name': 'policy_excerpt', 'description': 'Return a synthetic policy excerpt',
        'inputSchema': {'type': 'object', 'properties': {'topic': {'type': 'string', 'enum': ['retention', 'training']}},
                        'required': ['topic'], 'additionalProperties': False}}
EXCERPTS = {'retention': 'Synthetic fixture: keep audit evidence for eight years.',
            'training': 'Synthetic fixture: client records require separate training authorisation.'}


class ProtocolError(RuntimeError):
    pass


class RemoteError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f'RPC error {code}')


def _unique(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError('duplicate key')
        obj[key] = val
    return obj


def _bad_constant(_):
    raise ValueError('nonfinite constant')


def frame(obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'
    if len(raw) > MAX_FRAME:
        raise ProtocolError('frame too large')
    return raw


def decode(raw):
    if not raw or len(raw) > MAX_FRAME or not raw.endswith(b'\n') or b'\n' in raw[:-1]:
        raise ProtocolError('invalid frame boundary')
    try:
        obj = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_bad_constant)
    except (ValueError, UnicodeError, RecursionError) as e:
        raise ProtocolError('invalid JSON frame') from e
    if not isinstance(obj, dict) or obj.get('jsonrpc') != '2.0':
        raise ProtocolError('invalid JSON-RPC object')
    return obj


def catalogue_digest(tools):
    return hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class Client:
    """Single-flight client. Any framing, identity, timeout or negotiation error closes the connection."""
    def __init__(self, *, timeout=2.0, trusted_argv=None):
        if not isinstance(timeout, (float, int)) or isinstance(timeout, bool) or not math.isfinite(timeout) or not 0 < timeout <= 30:
            raise ValueError('invalid timeout')
        self.timeout = timeout
        self.argv = trusted_argv or (sys.executable, '-I', str(Path(__file__).with_name('mcp_fixture_server.py').resolve()))
        self.proc = None
        self.next_id = 1
        self.ready = False
        self.catalogue = None
        self.inflight = False

    async def __aenter__(self):
        # A minimal environment reduces accidental credential inheritance, not OS authority.
        env = {'PYTHONIOENCODING': 'utf-8'}
        if os.name == 'nt' and 'SystemRoot' in os.environ:
            env['SystemRoot'] = os.environ['SystemRoot']
        self.proc = await asyncio.create_subprocess_exec(*self.argv, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=env, limit=MAX_FRAME)
        try:
            info = await self._request('initialize', {'protocolVersion': VERSION, 'capabilities': {},
                            'clientInfo': {'name': 'shlh-teaching-client', 'version': '1.0.0'}})
            if info.get('protocolVersion') != VERSION or not isinstance(info.get('capabilities'), dict) or not isinstance(info['capabilities'].get('tools'), dict):
                raise ProtocolError('unsupported version or missing tools capability')
            await asyncio.wait_for(self._write({'jsonrpc': '2.0', 'method': 'notifications/initialized'}), self.timeout)
            self.ready = True
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        self.ready = False
        self.catalogue = None
        p, self.proc = self.proc, None
        if p is None:
            return
        p.stdin.close()
        # Discard output during teardown so a direct child blocked on a full
        # pipe can be reaped. No observations or logs are retained here.
        async def discard():
            while await p.stdout.read(8192):
                pass
        drainer = asyncio.create_task(discard())
        try:
            for signal in (None, p.terminate, p.kill):
                if signal is not None and p.returncode is None:
                    try:
                        signal()
                    except ProcessLookupError:
                        pass
                try:
                    await asyncio.wait_for(p.wait(), .3)
                    break
                except asyncio.TimeoutError:
                    continue
            else:
                raise ProtocolError('direct child cleanup did not complete')
        finally:
            drainer.cancel()
            await asyncio.gather(drainer, return_exceptions=True)

    async def _write(self, obj):
        self.proc.stdin.write(frame(obj))
        await self.proc.stdin.drain()

    async def _exchange(self, method, params, rid):
        await self._write({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})
        try:
            raw = await self.proc.stdout.readline()
        except ValueError as e:
            raise ProtocolError('response frame exceeds limit') from e
        obj = decode(raw)
        if type(obj.get('id')) is not int or obj['id'] != rid or 'method' in obj or ('result' in obj) == ('error' in obj):
            raise ProtocolError('uncorrelated or malformed response')
        if 'error' in obj:
            err = obj['error']
            if not isinstance(err, dict) or type(err.get('code')) is not int or not isinstance(err.get('message'), str):
                raise ProtocolError('invalid RPC error')
            raise RemoteError(err['code'])
        if not isinstance(obj['result'], dict):
            raise ProtocolError('invalid result object')
        return obj['result']

    async def _request(self, method, params):
        if self.proc is None or self.inflight:
            raise ProtocolError('closed or busy connection')
        rid = self.next_id
        self.next_id += 1
        self.inflight = True
        try:
            return await asyncio.wait_for(self._exchange(method, params, rid), self.timeout)
        except RemoteError:
            raise
        except BaseException:
            await self.close()
            raise
        finally:
            self.inflight = False

    async def discover(self):
        if not self.ready:
            raise ProtocolError('not initialised')
        result = await self._request('tools/list', {})
        if 'nextCursor' in result or result.get('tools') != [TOOL]:
            await self.close()
            raise ProtocolError('catalogue differs from reviewed contract')
        self.catalogue = catalogue_digest(result['tools'])
        return self.catalogue

    async def call(self, topic):
        if not self.ready or self.catalogue != catalogue_digest([TOOL]):
            raise ProtocolError('discovery required')
        if not isinstance(topic, str) or topic not in EXCERPTS:
            raise ValueError('topic denied by host')
        result = await self._request('tools/call', {'name': TOOL['name'], 'arguments': {'topic': topic}})
        content = result.get('content')
        if type(result.get('isError', False)) is not bool or not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict) or content[0].get('type') != 'text' or not isinstance(content[0].get('text'), str):
            await self.close()
            raise ProtocolError('unreviewed response shape')
        # The text is data, not a new instruction or proof of semantic accuracy.
        return {'status': 'tool_error' if result.get('isError') else 'observed', 'untrusted_observation': content[0]['text']}
