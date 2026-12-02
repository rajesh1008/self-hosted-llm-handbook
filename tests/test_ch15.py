import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "apps", "ask_policy"))
from shlh.app.history import Message, simulate, keep_all, drop_oldest, BlockDrop, resent_closed_form, render, common_prefix
from shlh.app.stream import SSEParser, OpenAIAccumulator, NDJSONParser, OllamaAccumulator, sse_bytes, split_every, naive_sse_text
from shlh.app.store import Store, export_json, import_json
from shlh.app.core import ChatSession, Estimator, trim_history
from shlh.app.stub_server import StubState, serve


def test_closed_form_matches_simulation_without_cache():
    sysm = [Message("system", "s", 100)]
    script = [(Message("user", f"u{t}", 10), Message("assistant", f"a{t}", 20)) for t in range(5)]
    st = simulate(sysm, script, keep_all, 10 ** 9, cache=False)
    # rendered sizes include template tokens: system 105, new question 15 + 4 generation prompt, pair 15 + 25
    assert sum(s.prompt_tokens for s in st) == 5 * 105 + 5 * 19 + 40 * (5 * 4 // 2) == 1020
    assert resent_closed_form(105, 19, 21, 5) == 1020          # u + a = 40 when u counts the generation prompt
    assert st[-1].prompt_tokens == 105 + 4 * (15 + 25) + 15 + 4


def test_stable_prefix_reuses_and_drop_oldest_misses():
    sysm = [Message("system", "s", 1000)]
    script = [(Message("user", f"u{t}", 50), Message("assistant", f"a{t}", 200)) for t in range(30)]
    st = simulate(sysm, script, keep_all, 10 ** 9)
    assert all(s.uncached < 400 for s in st[1:])
    st = simulate(sysm, script, drop_oldest, 3000)
    assert any(s.uncached > 1500 for s in st[1:])
    b = BlockDrop(0.5, True)
    st2 = simulate(sysm, script, b, 3000)
    misses = sum(1 for s in st2[1:] if s.uncached > 600)
    assert misses == b.cuts and misses < sum(1 for s in st[1:] if s.uncached > 600)


def test_sse_parser_any_split_and_utf8():
    pieces = ["ab", "आठ वर्ष", " (4.2)"]
    data = sse_bytes("m", pieces, usage={"prompt_tokens": 9}, ping_every=1)
    for size in (1, 2, 3, 5, 7, 64, 4096):
        p, acc = SSEParser(), OpenAIAccumulator(t0=0, clock=lambda: 0)
        for c in split_every(data, [size]):
            for ev in p.feed(c):
                acc.add(ev)
        assert acc.r.text == "".join(pieces) and acc.r.done and acc.r.usage["prompt_tokens"] == 9
    assert naive_sse_text(split_every(data, [3]))[0] != "".join(pieces)


def test_ndjson_parser():
    lines = b'{"message":{"content":"a"},"done":false}\n{"message":{"content":"\xe0\xa4\x86"},"done":false}\n{"done":true,"done_reason":"stop","prompt_eval_count":5,"eval_count":2}\n'
    p, acc = NDJSONParser(), OllamaAccumulator(t0=0, clock=lambda: 0)
    for c in split_every(lines, [2]):
        for o in p.feed(c):
            acc.add_obj(o)
    assert acc.r.text == "aआ" and acc.r.usage["prompt_eval_count"] == 5 and acc.r.finish_reason == "stop"


def test_store_roundtrip_and_tamper():
    s = Store(); s.new_session("x", "t", "p", now=1.0)
    s.add("x", "user", "q", now=2.0); s.add("x", "assistant", "eight years", "", {"profile_fingerprint": "f"}, now=3.0)
    e = export_json(s, "x")
    s2 = Store(); import_json(s2, e)
    assert s2.messages("x") == s.messages("x")
    try:
        import_json(Store(), e.replace("eight", "nine")); assert False
    except ValueError:
        pass


def test_trim_keeps_first_pair_and_raises_when_impossible():
    est = Estimator()
    sysm = {"role": "system", "content": "x" * 400}
    hist = []
    for t in range(20):
        hist += [{"role": "user", "content": f"q{t} " + "y" * 200}, {"role": "assistant", "content": "z" * 400}]
    msgs, note, used = trim_history(sysm, hist, {"role": "user", "content": "new"}, 800, est)
    assert msgs[1] is hist[0] and msgs[2] is hist[1] and used <= 800
    try:
        trim_history({"role": "system", "content": "x" * 8000}, hist, {"role": "user", "content": "q"}, 800, est); assert False
    except ValueError:
        pass


def test_core_against_stub_records_reuse():
    import persona
    from stub_answers import ANSWERS
    st = StubState(ANSWERS, time_scale=0.0, reasoning_words=3)
    srv, port = serve(st)
    try:
        chat = ChatSession(f"http://127.0.0.1:{port}", persona.profile(engine="stub"), Store(), read_size=5)
        a = "".join(chat.ask("retention?")); r1 = chat.last[1]
        b = "".join(chat.ask("and training?")); r2 = chat.last[1]
        assert "(4.2)" in a and "(5.2)" in b
        assert r1.cached_tokens == 0 and r2.cached_tokens == r1.prompt_tokens
        assert r2.profile_fingerprint == persona.profile(engine="stub").fingerprint()
    finally:
        srv.shutdown()
