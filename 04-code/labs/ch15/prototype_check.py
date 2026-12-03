"""Lab 15.2 (tier T1): Saffron Ledger's "ask the policy" prototype against a real local engine on a Mac.
NOT EXECUTED in the book's build environment (no Apple silicon, no model, no network). Every number this
script prints on a reader's Mac is that reader's measurement; the book prints none of them.

Prerequisites (Chapters 10 and 11): Ollama 0.40.17 or later with the model pinned in models.lock.json, for
example `ollama pull gpt-oss:20b` and the Chapter 11 lock; the Chapter 10 environment.

Parts
  A  Ten scripted questions through the application core; per turn: prompt tokens, cached tokens (Ollama's
     prompt_eval_cached_count where reported), uncached prompt time from prompt_eval_duration, time to the
     first piece and to the first visible piece. Check: from turn 2, cached / prompt >= 0.9 with the
     stable system prompt.
  B  The same ten questions with a time stamp prepended to the system prompt. Check: cached tokens fall to
     a few dozen per turn and uncached prompt time grows with the turn number.
  C  Raw bytes: record one streamed reply to disk and report whether non-ASCII text arrives as raw UTF-8
     or as \\u escapes (`--api openai` for /v1). Re-parse the recording at read sizes 1 to 64.
  D  Cancellation: stop reading after five pieces, then call /api/ps and read the server log to see whether
     generation stopped; record the eval count of the abandoned request if the log shows one.
  E  Listening address: start the Streamlit app with apps/ask_policy/.streamlit/config.toml and run
     `lsof -nP -iTCP:8501 -sTCP:LISTEN`; the only line must show 127.0.0.1:8501. Then remove the
     address line, restart, and record what the same command shows.

Usage: python3 labs/ch15/prototype_check.py --url http://127.0.0.1:11434 --model gpt-oss:20b --out runs/ch15/t1
"""
import argparse, json, os, sys, time, http.client
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "apps", "ask_policy"))
from shlh.app.core import ChatSession
from shlh.app.store import Store, export_markdown
from shlh.app.stream import SSEParser, OpenAIAccumulator, split_every
import persona

QUESTIONS = [
    "How long are client files kept?", "And chat transcripts from this tool?", "May I open Restricted data on my laptop?",
    "What counts as Restricted?", "Can we fine-tune a model on client invoices?", "Can we use them for an evaluation set?",
    "Where must EU client data be processed?", "I pasted a client email into a website. What now?",
    "Who answers questions about this policy?", "What is the records schedule for email?",
]


def part_a_b(url, model, stamp):
    p = persona.profile()
    p.persona = model
    if stamp:
        p.system_prompt = time.strftime("Current time: %Y-%m-%d %H:%M:%S\n") + p.system_prompt
    chat = ChatSession(url, p, Store(), api="ollama", title="Lab 15.2")
    rows = []
    for q in QUESTIONS:
        if stamp:   # a fresh stamp every turn, as the faulty first prototype did
            chat.profile.system_prompt = time.strftime("Current time: %Y-%m-%d %H:%M:%S\n") + persona.profile().system_prompt
        t0 = time.perf_counter(); first_visible = None
        for piece in chat.ask(q):
            if first_visible is None:
                first_visible = time.perf_counter() - t0
        r, rec = chat.last
        rows.append({"q": q, "prompt": rec.prompt_tokens, "cached": rec.cached_tokens,
                     "prompt_eval_s": r.usage.get("prompt_eval_duration", 0) / 1e9, "first_piece_s": rec.ttft_s,
                     "first_visible_s": round(first_visible or 0, 3), "out": rec.completion_tokens})
        print(rows[-1])
    return rows


def part_c(url, model, out):
    body = json.dumps({"model": model, "stream": True, "messages": [{"role": "user", "content":
                       "Write the Hindi word for eight years: आठ वर्ष, then stop."}]}).encode()
    u = url.replace("http://", "").split(":")
    c = http.client.HTTPConnection(u[0], int(u[1])); c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    raw = c.getresponse().read()
    open(os.path.join(out, "raw_stream.bin"), "wb").write(raw)
    print("raw UTF-8 in stream:", any(b > 127 for b in raw), "| \\u escapes:", b"\\u" in raw)
    for size in range(1, 65):
        p, acc = SSEParser(), OpenAIAccumulator(t0=0, clock=lambda: 0)
        for ch in split_every(raw, [size]):
            for ev in p.feed(ch):
                acc.add(ev)
        assert acc.r.done, size
    print("re-parse at read sizes 1 to 64: all complete")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--url", default="http://127.0.0.1:11434"); a.add_argument("--model", default="gpt-oss:20b")
    a.add_argument("--out", default=os.path.join(CODE, "runs", "ch15", "t1"))
    args = a.parse_args(); os.makedirs(args.out, exist_ok=True)
    res = {"A": part_a_b(args.url, args.model, False), "B": part_a_b(args.url, args.model, True)}
    part_c(args.url, args.model, args.out)
    chat = ChatSession(args.url, persona.profile(), None, api="ollama")
    chat.profile.persona = args.model
    kept = "".join(chat.ask(QUESTIONS[7], cancel_after_pieces=5))
    print("D: client kept", repr(kept), "; now read `ollama ps` and the server log for the abandoned request")
    json.dump(res, open(os.path.join(args.out, "turns.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
