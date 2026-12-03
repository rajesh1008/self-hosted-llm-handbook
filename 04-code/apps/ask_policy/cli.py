"""Command-line front end for "ask the policy": standard library only, so it runs anywhere the core runs.

    python3 apps/ask_policy/cli.py --url http://127.0.0.1:11434 --api ollama
    python3 apps/ask_policy/cli.py --stub          # against the bundled stub server (no model; synthetic)

Type a question; an empty line ends the session; /export writes Markdown next to the database.
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, HERE)
from shlh.app.core import ChatSession
from shlh.app.store import Store, export_markdown
from persona import profile


def main(argv=None, inp=input, out=print):
    a = argparse.ArgumentParser()
    a.add_argument("--url", default="http://127.0.0.1:11434"); a.add_argument("--api", default="ollama")
    a.add_argument("--db", default=":memory:"); a.add_argument("--stub", action="store_true")
    a.add_argument("--read-size", type=int, default=65536)
    args = a.parse_args(argv)
    if args.stub:
        from shlh.app.stub_server import StubState, serve
        from stub_answers import ANSWERS
        srv, port = serve(StubState(ANSWERS, time_scale=0.02, reasoning_words=12))
        args.url, args.api = f"http://127.0.0.1:{port}", "openai"
    store = Store(args.db)
    chat = ChatSession(args.url, profile(), store, api=args.api, read_size=args.read_size, title="Policy questions")
    while True:
        q = inp("> ").strip()
        if not q:
            break
        if q == "/export":
            out(export_markdown(store, chat.sid)); continue
        text = "".join(chat.ask(q))
        r, rec = chat.last
        out(text)
        out(f"  [{rec.prompt_tokens} prompt tokens, {rec.cached_tokens} reused, {rec.completion_tokens} out, "
            f"first token {rec.ttft_s:.3f} s, {rec.history_policy}]")
    return store, chat


if __name__ == "__main__":
    main()
