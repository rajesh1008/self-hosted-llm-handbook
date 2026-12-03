import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from contextlib import contextmanager
import pytest
from shlh.app.core import ChatSession
from shlh.app.store import Store, RequestRecord
from shlh.app.stream import sse_bytes, OpenAIAccumulator
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apps'/'ask_policy'))
import persona

@contextmanager
def endpoint(payload):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Content-Length',str(len(payload))); self.end_headers(); self.wfile.write(payload)
        def log_message(self,*args): pass
    srv=HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
    try: yield f'http://127.0.0.1:{srv.server_port}'
    finally: srv.shutdown();srv.server_close();thread.join()

@pytest.mark.parametrize('payload,reason',[(sse_bytes('m',['first',' second']).split(b'data: [DONE]')[0],'incomplete'),(sse_bytes('m',['first'],finish='length'),'length')])
def test_incomplete_never_committed(payload,reason):
    with endpoint(payload) as url:
        store=Store();s=ChatSession(url,persona.profile(engine='stub'),store)
        list(s.ask('question'))
        assert s.last[1].finish_reason==reason and s.history==[] and store.messages(s.sid)==[]


def test_cancel_same_read_prefix_only():
    with endpoint(sse_bytes('m',['first',' second',' third'])) as url:
        store=Store();s=ChatSession(url,persona.profile(engine='stub'),store)
        assert ''.join(s.ask('q',cancel_after_pieces=1))=='first'
        assert s.last[0].text=='first' and not s.last[0].done and s.history==[] and not store.messages(s.sid)


def test_complete_pair_atomic():
    with endpoint(sse_bytes('m',['ok'])) as url:
        store=Store();s=ChatSession(url,persona.profile(engine='stub'),store)
        assert ''.join(s.ask('q'))=='ok'
        assert [m['role'] for m in store.messages(s.sid)]==['user','assistant']
        assert len(s.history)==2


def test_pair_rollback():
    store=Store();store.new_session('s','t','p')
    store.db.execute("CREATE TRIGGER reject_assistant BEFORE INSERT ON messages WHEN NEW.role='assistant' BEGIN SELECT RAISE(ABORT,'test'); END")
    with pytest.raises(Exception,match='test'):store.add_turn('s','q','a','',RequestRecord('f','m','t','e','v'))
    assert store.messages('s')==[]

@pytest.mark.parametrize('url',['https://127.0.0.1:443','http://example.com','http://127.0.0.1:1/a','http://user@localhost:1'])
def test_local_endpoint_only(url):
    with pytest.raises(ValueError): ChatSession(url,persona.profile(engine='stub'))


def test_no_choice_mixing():
    acc=OpenAIAccumulator()
    with pytest.raises(ValueError):acc.add({'data':json.dumps({'choices':[{'index':0,'delta':{'content':'a'}},{'index':1,'delta':{'content':'b'}}]})})
