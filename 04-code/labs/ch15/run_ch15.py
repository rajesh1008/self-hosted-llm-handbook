"""Lab 15.1 (tier T0): the plumbing of a private chat application, measured without a model.

Run from 04-code/:  python3 labs/ch15/run_ch15.py
Outputs: runs/ch15/{turns.csv, policies.csv, parser.csv, derived.txt, summary.json, export_sample.md}

Sections A to C and J are arithmetic and simulation on case assumptions (synthetic, labelled SIMULATED in
the chapter). Sections D to I run real code in this container: a toy tokenizer, the streaming parsers on
recorded synthetic streams, the application core over HTTP against a stub server on 127.0.0.1, Markdown
rendering timings, SQLite persistence and a Streamlit-style rerun harness. Timings in F and G are measured
and change from run to run.
"""
import csv, json, os, statistics, sys, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "apps", "ask_policy"))
from shlh.app import history as Hm
from shlh.app.history import Message, simulate, keep_all, drop_oldest, pin_first, Summariser, BlockDrop, resent_closed_form
from shlh.app.stream import SSEParser, OpenAIAccumulator, naive_sse_text, split_every, sse_bytes, NDJSONParser
from shlh.app.core import ChatSession, Estimator, estimate_tokens
from shlh.app.store import Store, export_json, import_json, export_markdown
from shlh.app.stub_server import StubState, serve
from shlh.gen.profile import lint
from shlh.gen.budget import history_budget, turns_until_full
from shlh.mac import capacity as M
from shlh.synth import mac_data as D
from shlh.token.bpe import BPETokenizer
from shlh.synth import token_corpus as TC
import persona
from stub_answers import ANSWERS

OUT = os.path.join(CODE, "runs", "ch15"); os.makedirs(OUT, exist_ok=True)
L = []; say = L.append
summary = {}

# Planning figures carried from Chapter 9 (Gemma-free: gpt-oss-20b on the 48 GB M5 Pro standard laptop) ----
MODEL = {m.name: m for m in D.MODELS}
G20 = MODEL["gpt-oss-20b"]
COMP_M5PRO = M.achieved_compute(1620.64, D.LLAMA7B_PARAMS)   # pp512 of Llama-2-7B Q4_0 on M5 Pro (Chapter 9, S-0118)
ETA = 0.791                                                  # Chapter 9 planning decode share
QH = 64                                                      # gpt-oss-20b query heads


def attn_flops(model, tokens):
    h = QH; total = 0.0
    for g in model.attn.groups:
        if g.kind == "full":
            pairs = tokens * (tokens + 1) / 2
        elif g.kind == "sliding":
            w = g.window
            pairs = (w * (w + 1) / 2 + (tokens - w) * w) if tokens > w else tokens * (tokens + 1) / 2
        else:
            continue
        total += g.layers * 4 * h * g.head_dim * pairs
    return total


def prefill_s(start, end):
    """Lower bound on seconds to prefill tokens start..end (the first `start` already in the cache)."""
    if end <= start:
        return 0.0
    return M.prefill_seconds(G20.active_b * 1e9, end - start, COMP_M5PRO, attn_flops(G20, end) - attn_flops(G20, start))


def decode_rate(context):
    c, _, _ = M.decode_ceiling(G20, "MXFP4 (g32)", 307, context)
    return c * ETA


# Case assumptions for the prototype (synthetic) -------------------------------------------------------------
S = 6000        # policy pack plus instructions in the system prompt
U = 60          # tokens per question
A = 220         # visible tokens per answer
R = 150         # reasoning tokens per answer at effort low
N = 20          # turns in a session

# A. What a stateless model costs per turn ------------------------------------------------------------------
say("A. A STATELESS MODEL: WHAT EACH TURN RESENDS (case assumptions: system 6,000, question 60, answer 220, reasoning 150; 20 turns)")
total = resent_closed_form(S, U, A, N)
say(f"  prompt tokens summed over {N} turns = nS + nu + (u+a) n(n-1)/2 = {N}x{S} + {N}x{U} + {U+A} x {N*(N-1)//2} = {total:,}")
unique = S + N * (U + A)
say(f"  distinct tokens in the conversation: S + n(u+a) = {unique:,}; resent / distinct = {total/unique:.1f}")
say(f"  turn 20 prompt alone: S + 19(u+a) + u = {S + 19*(U+A) + U:,} tokens")
say(f"  on an API at USD 10 per million uncached input (Chapter 1's frontier tier), no caching: USD {total*10/1e6:.2f} a session; "
    f"with the system prompt cached at USD 1: USD {(N*S*1 + (total-N*S)*10)/1e6:.3f}")
summary["A"] = {"resent": total, "distinct": unique}

# B. The failure: a timestamp in the system prompt --------------------------------------------------------
say("")
say("B. PREFIX REUSE ON ONE ENGINE SLOT (simulated; prefill lower bound at Chapter 9's M5 Pro achieved compute 21.8 TFLOP/s)")
sys_msg = [Message("system", "policy-pack", S - Hm.TEMPLATE_OPEN - Hm.TEMPLATE_CLOSE)]
script = [(Message("user", f"q{t}", U), Message("assistant", f"a{t}", A, reasoning=R)) for t in range(1, N + 1)]
stamped = lambda t: Message("system", f"stamp-{t}", S - Hm.TEMPLATE_OPEN - Hm.TEMPLATE_CLOSE)
runs = {
    "stable prefix, reasoning dropped": simulate(sys_msg, script, keep_all, 10**9),
    "stable prefix, reasoning kept": simulate(sys_msg, script, keep_all, 10**9, strip_reasoning=False),
    "time stamp at the top of the system prompt": simulate(sys_msg, script, keep_all, 10**9, volatile_system=stamped),
    "no prefix cache": simulate(sys_msg, script, keep_all, 10**9, cache=False),
}
rows = []
for name, st in runs.items():
    tt = []
    for s in st:
        pf = prefill_s(s.reused, s.prompt_tokens)
        rate = decode_rate(s.prompt_tokens)
        first_visible = pf + R / rate
        tt.append((s, pf, first_visible))
        rows.append([name, s.turn, s.prompt_tokens, s.reused, s.uncached, round(pf, 3), round(first_visible, 3)])
    unc = sum(s.uncached for s, _, _ in tt)
    say(f"  {name:45s} uncached prompt tokens over 20 turns {unc:7,}; turn 1 prefill {tt[0][1]:5.2f} s; turn 2 {tt[1][1]:5.2f} s; "
        f"turn 20 {tt[-1][1]:5.2f} s; first visible text at turn 20 {tt[-1][2]:5.2f} s")
    summary.setdefault("B", {})[name] = {"uncached": unc, "t20_prefill": round(tt[-1][1], 2), "t20_visible": round(tt[-1][2], 2),
                                          "t1_prefill": round(tt[0][1], 2), "t2_prefill": round(tt[1][1], 3)}
with open(os.path.join(OUT, "turns.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "turn", "prompt_tokens", "reused", "uncached", "prefill_s", "first_visible_s"]); w.writerows(rows)
st = runs["stable prefix, reasoning dropped"]
say(f"  hand check, stable prefix: turn 2 uncached = previous answer as history ({Hm.TEMPLATE_OPEN}+{A}+{Hm.TEMPLATE_CLOSE}) + question "
    f"({Hm.TEMPLATE_OPEN}+{U}+{Hm.TEMPLATE_CLOSE}) + generation prompt {Hm.GEN_PROMPT} - generation prompt already cached {Hm.GEN_PROMPT} "
    f"= {st[1].uncached}")
st2 = runs["stable prefix, reasoning kept"]
say(f"  reasoning kept: turn 2 uncached {st2[1].uncached} (the cached reasoning and answer match the history), but turn 20's prompt is "
    f"{st2[-1].prompt_tokens:,} against {st[-1].prompt_tokens:,}: +{R} per earlier turn")
say(f"  decode planning rate at 6k context {decode_rate(6000):.1f} tok/s, at 12k {decode_rate(12000):.1f}; {R} reasoning tokens take "
    f"{R/decode_rate(6000):.2f} s before the first visible word")
ts20 = runs["time stamp at the top of the system prompt"][-1]
say(f"  time stamp: every turn prefills almost the whole prompt: turn 20 prompt {ts20.prompt_tokens:,} tokens, {ts20.reused} reused -> "
    f"{prefill_s(ts20.reused, ts20.prompt_tokens):.2f} s (lower bound; achieved compute measured at 512 tokens); the formula's "
    f"{S + 19*(U+A) + U:,} leaves out template markers")

# C. Truncation policies on a long conversation ----------------------------------------------------------------
say("")
say("C. TRUNCATION POLICIES, 40 TURNS, num_ctx 16,384 WITH max_tokens 1,024 RESERVED (budget 15,360; simulated)")
budget = history_budget(16384, 0, 1024)
script40 = []
for t in range(1, 41):
    facts = ()
    if t == 1: facts = ("client is an EU client",)
    if t == 3: facts = ("documents are Restricted",)
    if t == 12: facts = ("manager marked transcript for the client file",)
    script40.append((Message("user", f"q{t}", U + (40 if facts else 0), facts=facts), Message("assistant", f"a{t}", A, reasoning=R)))
pol = {"keep all (no policy)": keep_all, "drop oldest pairs": drop_oldest, "pin first pair + recent": pin_first,
       "summary when history passes 6,000 (keep 6 pairs, 300-token summary)": Summariser(6000, 6, 300),
       "block drop to half the budget, first pair pinned": BlockDrop(0.5, True)}
prow = []
for name, p in pol.items():
    st = simulate(sys_msg, script40, p, budget)
    over = [s.turn for s in st if s.prompt_tokens + 1024 > 16384]
    misses = [s.turn for s in st[1:] if s.uncached > 1000]
    unc = sum(s.uncached for s in st)
    pf = sum(prefill_s(s.reused, s.prompt_tokens) for s in st)
    last = st[-1]
    keep = {f: (f in last.facts_in_context) for f in ("client is an EU client", "documents are Restricted",
                                                     "manager marked transcript for the client file")}
    extra = ""
    if isinstance(p, Summariser):
        sum_s = prefill_s(0, p.summary_input) + p.rewrites * p.size / decode_rate(6000)
        extra = (f"; summarisation calls read {p.summary_input:,} tokens and write {p.rewrites} x {p.size} in {p.rewrites} rewrites, "
                 f">= {sum_s:.1f} s extra")
    if isinstance(p, BlockDrop):
        extra = f"; {p.cuts} cuts"
    say(f"  {name:68s} max prompt {max(s.prompt_tokens for s in st):6,}; turns over the window {len(over):2d} "
        f"(first {over[0] if over else '-'}); cache misses {len(misses):2d}; uncached {unc:7,}; prefill {pf:6.1f} s{extra}")
    say(f"  {'':68s} at turn 40 in context: EU client {keep['client is an EU client']}, Restricted {keep['documents are Restricted']}, "
        f"marked transcript {keep['manager marked transcript for the client file']}")
    prow.append([name, max(s.prompt_tokens for s in st), len(over), len(misses), unc, round(pf, 1)] + [keep[k] for k in keep])
    summary.setdefault("C", {})[name] = {"over": len(over), "first_over": over[0] if over else None, "misses": len(misses),
                                         "uncached": unc, "prefill_s": round(pf, 1), "facts": keep}
with open(os.path.join(OUT, "policies.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["policy", "max_prompt", "turns_over_window", "cache_misses", "uncached", "prefill_s",
                                   "eu_fact", "restricted_fact", "marked_fact"]); w.writerows(prow)
per_turn = (U + A + 2 * (Hm.TEMPLATE_OPEN + Hm.TEMPLATE_CLOSE))
say(f"  hand check: a pair costs {U}+{A}+2x({Hm.TEMPLATE_OPEN}+{Hm.TEMPLATE_CLOSE}) = {per_turn} tokens; "
    f"(15,360 - {S} - {U + Hm.TEMPLATE_OPEN + Hm.TEMPLATE_CLOSE + Hm.GEN_PROMPT} for the new question and generation prompt) / {per_turn} = "
    f"{(budget - S - (U + Hm.TEMPLATE_OPEN + Hm.TEMPLATE_CLOSE + Hm.GEN_PROMPT)) / per_turn:.1f} pairs fit; turns_until_full = "
    f"{turns_until_full(budget, S + U + 10, per_turn)}")
say(f"  why dropping breaks reuse: removing the oldest pair changes the token at position {S} onward, so only the system prompt "
    f"({S:,} tokens) is reused and the whole history is prefilled again")

# D. Counting tokens before sending ---------------------------------------------------------------------------
say("")
say("D. ESTIMATING TOKENS BEFORE SENDING (toy byte-level BPE trained on Chapter 7's synthetic corpus as the 'true' counter)")
tok = BPETokenizer.train(TC.ENGLISH * 4 + TC.HINDI * 4, 300)
def cpt(texts):
    ch = sum(len(t) for t in texts); n = sum(len(tok.encode(t)) for t in texts)
    return ch / n, ch, n
c_en, ch_en, n_en = cpt(TC.ENGLISH); c_hi, ch_hi, n_hi = cpt(TC.HINDI)
say(f"  English: {ch_en} characters, {n_en} tokens, {c_en:.2f} characters per token; Hindi: {ch_hi} characters, {n_hi} tokens, {c_hi:.2f}")
say(f"  the chars/4 rule counts Hindi at {ch_hi/4:.0f} tokens against {n_hi}: under by a factor {n_hi/(ch_hi/4):.2f}")
history_chars = 40000
for lang, c in (("English", c_en), ("Hindi", c_hi)):
    est = history_chars / 4; true = history_chars / c
    say(f"  {history_chars:,} characters of {lang} history: estimate {est:,.0f}, toy count {true:,.0f}, error {true-est:+,.0f} tokens "
        f"({(true-est)/est:+.0%})")
e = Estimator(); msgs = [{"role": "user", "content": t} for t in TC.HINDI]
first = e.count(msgs)
truth = sum(len(tok.encode(t)) for t in TC.HINDI) + 5 * len(msgs) + 4
e.observe(msgs, truth); second = e.count(msgs)
e.observe(msgs, truth); third = e.count(msgs)
say(f"  calibration from the server's reported prompt count (alpha 0.5): estimate {first} -> {second} -> {third} against {truth}")
summary["D"] = {"cpt_en": round(c_en, 2), "cpt_hi": round(c_hi, 2)}

# E. Streaming parsers on recorded streams -------------------------------------------------------------------
say("")
say("E. STREAMING PARSERS ON A RECORDED SYNTHETIC STREAM (English and Hindi pieces; every read size from 1 to 64 bytes)")
pieces = ["Client files are kept ", "for eight years (4.2). ", "ग्राहक फ़ाइलें ", "आठ वर्ष ", "तक रखी जाती हैं।"]
expected = "".join(pieces)
data = sse_bytes("saffron/policy:v1", pieces, usage={"prompt_tokens": 6300, "completion_tokens": 30,
                 "prompt_tokens_details": {"cached_tokens": 6000}}, reasoning_pieces=["The question is about 4.2."], ping_every=2)
say(f"  stream: {len(data)} bytes, {data.count(b'data: ')} data lines, {data.count(b': ping')} ping comments")
prow = []; naive_bad = 0; good_bad = 0
for size in range(1, 65):
    chunks = split_every(data, [size])
    ntext, lost = naive_sse_text(chunks)
    p = SSEParser(); acc = OpenAIAccumulator(t0=0, clock=lambda: 0)
    for c in chunks:
        for ev in p.feed(c):
            acc.add(ev)
    ok_n = ntext == expected; ok_g = acc.r.text == expected and acc.r.done and acc.r.usage.get("prompt_tokens") == 6300
    naive_bad += not ok_n; good_bad += not ok_g
    prow.append([size, len(chunks), ok_n, lost, ok_g, p.comments])
with open(os.path.join(OUT, "parser.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["read_size", "reads", "naive_correct", "naive_lines_lost", "incremental_correct", "pings"]); w.writerows(prow)
say(f"  naive parser (decode each read, split on newlines): wrong text at {naive_bad} of 64 read sizes")
say(f"  incremental parser (byte buffer, incremental UTF-8 decoder, events on blank lines): wrong at {good_bad} of 64")
ex = [r for r in prow if not r[2]][:1]
if ex:
    chunks = split_every(data, [ex[0][0]]); ntext, lost = naive_sse_text(chunks)
    say(f"  example, read size {ex[0][0]}: naive text {ntext[:60].replace(chr(0xFFFD), '[U+FFFD]')!r}... lines lost {lost}")
def utf8_cut():
    b = "आठ".encode(); return b[:2], b[2:]
a_, b_ = utf8_cut()
say(f"  one Devanagari letter is 3 bytes; a read that ends after 2 of them decodes alone as "
    f"{a_.decode('utf-8', errors='replace').replace(chr(0xFFFD), '[U+FFFD]')!r}")
events = [e_ + b"\n\n" for e_ in data.split(b"\n\n") if e_]
ntext, _ = naive_sse_text(events)
say(f"  one read per server write (each event arrives whole, typical on an idle laptop): naive text correct: {ntext == expected}")
rnd = random.Random(15)
long_pieces = [rnd.choice(pieces) for _ in range(400)]
long_data = sse_bytes("saffron/policy:v1", long_pieces)
segs = split_every(long_data, [1448])
ntext, lost = naive_sse_text(segs)
p2 = SSEParser(); acc2 = OpenAIAccumulator(t0=0, clock=lambda: 0)
for c in segs:
    for ev in p2.feed(c):
        acc2.add(ev)
lost_chars = len("".join(long_pieces)) - len(ntext.replace(chr(0xFFFD), ""))
say(f"  400-piece answer ({len(long_data):,} bytes) read in 1,448-byte segments (one Ethernet segment of payload): naive loses "
    f"{lost} of {len(long_pieces)} pieces ({lost_chars} characters); incremental correct: {acc2.r.text == ''.join(long_pieces)}")
summary["E"] = {"naive_bad": naive_bad, "incremental_bad": good_bad, "bytes": len(data), "mss_lost": lost, "mss_pieces": len(long_pieces)}

# F. The core over HTTP against the stub server ----------------------------------------------------------------
say("")
say("F. THE APPLICATION CORE OVER HTTP ON 127.0.0.1 AGAINST THE STUB SERVER (no model; stub rates 2,000 tok/s prefill and "
    "50 tok/s decode, run at time scale 0.05)")
scale = 0.05
state = StubState(ANSWERS, prefill_tok_s=2000, decode_tok_s=50, time_scale=scale, reasoning_words=15)
srv, port = serve(state)
store = Store()
chat = ChatSession(f"http://127.0.0.1:{port}", persona.profile(engine="stub"), store, read_size=7, title="Policy questions")
qs = ["What is the retention period for client files?", "Can I use client documents to train a model?",
      "May I work on Restricted data on my laptop?", "What about EU clients?", "Who do I ask about the email schedule?"]
frows = []
for q in qs:
    text = "".join(chat.ask(q)); r, rec = chat.last
    frows.append((rec.prompt_tokens, rec.cached_tokens, rec.completion_tokens, rec.reasoning_tokens, rec.ttft_s, rec.total_s, rec.finish_reason))
    say(f"  prompt {rec.prompt_tokens:5d}  reused {rec.cached_tokens:5d}  out {rec.completion_tokens:3d} (reasoning {rec.reasoning_tokens}) "
        f"first piece {rec.ttft_s/scale:6.3f} s  total {rec.total_s/scale:6.2f} s (times divided by the scale)  {rec.finish_reason}  [{rec.history_policy}]")
say(f"  stub's own log agrees with the records: uncached per request {[e['uncached'] for e in state.log]}")
say(f"  estimator after five turns: {chat.est.cpt:.2f} characters per stub token (started at 4.00)")
# cancellation
state.log.clear()
chat2 = ChatSession(f"http://127.0.0.1:{port}", persona.profile(engine="stub"), None, read_size=7)
got = "".join(chat2.ask("What is the retention period for client files?", cancel_after_pieces=5))
time.sleep(60 / 50 * scale + 0.2)
e = state.log[-1]
say(f"  cancel after 5 pieces: client kept {len(got.split())} words; server generated {e['generated']} of "
    f"{15 + len(ANSWERS[0][1].split())} and noticed the disconnect: {e['disconnected']}")
summary["F"] = {"rows": frows, "cancel_generated": e["generated"], "cancel_noticed": e["disconnected"]}
srv.shutdown()

# G. Rendering cost of a streamed answer ----------------------------------------------------------------------
say("")
say("G. RE-RENDERING A STREAMED ANSWER (Python-Markdown in this container's CPU; measured)")
import markdown
word = "policy "
for n_tokens in (220, 2000):
    pieces_n = [word] * n_tokens
    t0 = time.perf_counter(); acc = ""
    for p_ in pieces_n:
        acc += p_; markdown.markdown(acc)
    per_piece = time.perf_counter() - t0
    t0 = time.perf_counter(); acc = ""; renders = 0; step = max(1, round(50 * 0.1))   # 50 tok/s, one render per 100 ms
    for i, p_ in enumerate(pieces_n, 1):
        acc += p_
        if i % step == 0 or i == n_tokens:
            markdown.markdown(acc); renders += 1
    coalesced = time.perf_counter() - t0
    say(f"  {n_tokens:5d}-token answer: render after every piece {per_piece*1e3:8.1f} ms in {n_tokens} renders; "
        f"every 100 ms ({step} pieces at 50 tok/s) {coalesced*1e3:7.1f} ms in {renders} renders; ratio {per_piece/coalesced:.1f}")
    summary.setdefault("G", {})[n_tokens] = {"per_piece_ms": round(per_piece * 1e3, 1), "coalesced_ms": round(coalesced * 1e3, 1)}
say("  work per piece grows with the text already shown, so rendering every piece costs about n^2/2 characters in total; "
    "rendering every k pieces divides that by k")

# H. Persistence ------------------------------------------------------------------------------------------
say("")
say("H. PERSISTENCE: SQLITE, EXPORT, IMPORT, RETENTION")
exp = export_json(store, chat.sid)
store2 = Store(); sid2 = import_json(store2, exp)
strip = lambda ms: [{k: v for k, v in m.items() if k != "reasoning"} for m in ms]
same = strip(store.messages(chat.sid)) == strip(store2.messages(sid2)) and store.session(chat.sid) == store2.session(sid2)
rs = sum(len(m["reasoning"]) for m in store.messages(chat.sid))
say(f"  export {len(exp.encode()):,} bytes for {len(store.messages(chat.sid))} messages; import gives identical rows apart from "
    f"reasoning: {same}; reasoning ({rs} characters in the store) is left out of exports unless asked for")
tampered = exp.replace("eight years", "nine years")
try:
    import_json(Store(), tampered); tamper = "accepted"
except ValueError as err:
    tamper = f"refused ({err})"
say(f"  edited export (eight -> nine years): {tamper}")
md = export_markdown(store, chat.sid)
open(os.path.join(OUT, "export_sample.md"), "w").write(md)
recs = [m["record"] for m in store.messages(chat.sid) if m["record"]]
say(f"  every answer carries profile {recs[0]['profile_fingerprint']} and {len(recs[0])} record fields")
now = 1767225600.0   # 1 Jan 2027 00:00 UTC, synthetic clock
st3 = Store()
for k, age in enumerate([1, 10, 29, 31, 45, 90]):
    st3.new_session(f"s{k}", "t", "p", now=now - age * 86400)
purged = st3.purge_older_than(now - 30 * 86400)
say(f"  retention 30 days (policy 4.3): sessions aged 1, 10, 29, 31, 45, 90 days -> {purged} purged")
avg_chars = statistics.mean(len(m["content"]) for m in store.messages(chat.sid))
per_msg = len(exp.encode()) / len(store.messages(chat.sid))
text_bytes = 20 * 280 * 4
say(f"  storage: a 20-turn session of 220-token answers is about 20 x (220 + 60) x 4 = {text_bytes:,} characters of text "
    f"(UTF-8 bytes up to 3x that for Devanagari); records add about {per_msg - avg_chars:.0f} bytes a message in the export "
    f"({per_msg:.0f} bytes a message less {avg_chars:.0f} of text), {40*(per_msg-avg_chars):,.0f} bytes a session")
month = 10 * 21 * (text_bytes + 40 * (per_msg - avg_chars))
say(f"  10 sessions a working day for 21 working days: {month/1e6:.1f} MB in English, at most {10*21*(3*text_bytes + 40*(per_msg-avg_chars))/1e6:.1f} MB in Devanagari; "
    f"the 30-day window holds about 21 working days")
summary["H"] = {"roundtrip": same, "tamper": tamper.split(" ")[0], "purged": purged}

# I. Session isolation under reruns ---------------------------------------------------------------------------
say("")
say("I. STREAMLIT-STYLE RERUNS: WHERE STATE LIVES (a harness that executes a script per interaction, as Streamlit does)")
import types
shared_module = types.ModuleType("helpers"); shared_module.HISTORY = []
sys.modules["helpers"] = shared_module
script_bad = "import helpers\nhelpers.HISTORY.append(question)\nshown = list(helpers.HISTORY)\n"
script_good = "if 'history' not in session_state: session_state['history'] = []\nsession_state['history'].append(question)\nshown = list(session_state['history'])\n"
def run(script, session_state, question):
    g = {"session_state": session_state, "question": question}; exec(script, g); return g["shown"]
tabs = {"Meera": {}, "Kavya": {}}
bad = [run(script_bad, tabs["Meera"], "Meera: client X is in Pune"), run(script_bad, tabs["Kavya"], "Kavya: what is 4.3?")]
good = [run(script_good, tabs["Meera"], "Meera: client X is in Pune"), run(script_good, tabs["Kavya"], "Kavya: what is 4.3?")]
say(f"  history in an imported module: Kavya's tab shows {bad[1]}")
say(f"  history in per-tab session state: Kavya's tab shows {good[1]}")
summary["I"] = {"leak": len(bad[1]) > 1, "isolated": len(good[1]) == 1}

# J. The persona's profile and budget -------------------------------------------------------------------------
say("")
say("J. THE 'ASK THE POLICY' PERSONA")
p = persona.profile()
say(f"  lint: {lint(p) or '0 failures'}; fingerprint {p.fingerprint()}")
est_sys = estimate_tokens(p.system_prompt)
say(f"  system prompt in the repository: {len(p.system_prompt):,} characters, about {est_sys:,} tokens by chars/4 (the full policy pack "
    f"is {S:,} by case assumption)")
hb = history_budget(16384, S, 1024)
say(f"  history budget with the full pack: 16,384 - {S:,} - 1,024 = {hb:,} tokens = {hb // per_turn} pairs of {per_turn}")
say(f"  output limit 1,024 covers reasoning budget 512 + expected answer 220 = 732 with {1024-732} spare")

with open(os.path.join(OUT, "derived.txt"), "w") as f:
    f.write("\n".join(L) + "\n")
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)
print("\n".join(L))

# K. Two conversations sharing one engine slot --------------------------------------------------------------
say("")
say("K. TWO TABS, ONE SLOT: ALTERNATING CONVERSATIONS EVICT EACH OTHER'S PREFIX (simulated, 10 turns each)")
def interleaved(slots):
    caches = [[] for _ in range(slots)]
    conv = {0: [], 1: []}
    unc = 0; per = []
    sysA = [Message("system", "policy-pack", S - Hm.TEMPLATE_OPEN - Hm.TEMPLATE_CLOSE)]
    for t in range(1, 11):
        for user in (0, 1):
            q = Message("user", f"u{user}q{t}", U); a = Message("assistant", f"u{user}a{t}", A, reasoning=R)
            prompt = Hm.render(sysA + conv[user] + [q])
            slot = user % slots
            reused = Hm.common_prefix(prompt, caches[slot])
            unc += len(prompt) - reused; per.append(len(prompt) - reused)
            caches[slot] = prompt + a.ids(with_reasoning=True)[Hm.TEMPLATE_OPEN:]
            conv[user] = conv[user] + [q, Message("assistant", a.key, A, R)]
    return unc, per
u1, per1 = interleaved(1); u2, per2 = interleaved(2)
say(f"  one slot: uncached prompt tokens over 20 requests {u1:,}; two slots: {u2:,}")
say(f"  one slot reuses only the shared system prompt: turn-10 request of user B uncached {per1[-1]:,} tokens; with two slots {per2[-1]:,}")
cache16k = M.cache_bytes(G20, 16384) / 1e9
say(f"  price of the second slot: one more 16,384-token cache for gpt-oss-20b = {cache16k:.2f} GB (Chapter 9 calculator, BF16 cache)")
summary["K"] = {"one_slot": u1, "two_slots": u2, "cache16k_gb": round(cache16k, 2)}
with open(os.path.join(OUT, "derived.txt"), "w") as f:
    f.write("\n".join(L) + "\n")
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)
print("\n".join(L[-5:]))
