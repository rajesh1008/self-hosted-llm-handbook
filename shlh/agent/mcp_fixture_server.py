"""Standalone, read-only MCP fixture subprocess. Fixed synthetic text; no tool can write."""
import sys
# Python -I ignores local import paths. Explicitly load only this trusted sibling module.
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_stdio import VERSION, TOOL, EXCERPTS, MAX_FRAME, decode, frame, ProtocolError


def serve(inp, out):
    state = 'new'
    while True:
        raw = inp.readline(MAX_FRAME + 1)
        if not raw:
            return
        try:
            obj = decode(raw)
        except ProtocolError:
            return  # corrupt framing: close, don't attempt resynchronisation
        method, rid, params = obj.get('method'), obj.get('id'), obj.get('params', {})
        if 'id' not in obj:
            if method == 'notifications/initialized' and state == 'negotiated':
                state = 'ready'
            continue
        if type(rid) is not int:
            return
        result = None
        error = None
        if not isinstance(params, dict):
            error = (-32602, 'Invalid params')
        elif method == 'initialize' and state == 'new':
            if not isinstance(params.get('protocolVersion'), str) or not isinstance(params.get('capabilities'), dict) or not isinstance(params.get('clientInfo'), dict):
                error = (-32602, 'Invalid initialize')
            else:
                state = 'negotiated'
                result = {'protocolVersion': VERSION, 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'shlh-policy-fixture', 'version': '1.0.0'}}
        elif method == 'ping':
            result = {}
        elif state != 'ready':
            error = (-32000, 'Not ready')
        elif method == 'tools/list':
            if params:
                error = (-32602, 'Pagination not supported by fixture')
            else:
                result = {'tools': [TOOL]}
        elif method == 'tools/call':
            args = params.get('arguments')
            if params.get('name') != TOOL['name']:
                error = (-32602, 'Unknown tool')
            elif set(params) != {'name', 'arguments'} or not isinstance(args, dict) or set(args) != {'topic'} or not isinstance(args['topic'], str) or args['topic'] not in EXCERPTS:
                result = {'content': [{'type': 'text', 'text': 'Invalid fixture topic'}], 'isError': True}
            else:
                result = {'content': [{'type': 'text', 'text': EXCERPTS[args['topic']]}], 'isError': False}
        else:
            error = (-32601, 'Method not found')
        response = {'jsonrpc': '2.0', 'id': rid}
        if error:
            response['error'] = {'code': error[0], 'message': error[1]}
        else:
            response['result'] = result
        out.write(frame(response))
        out.flush()


if __name__ == '__main__':
    serve(sys.stdin.buffer, sys.stdout.buffer)
