"""Lab 11.2 (tier T1): scripted model comparison through Ollama with recorded latency.

Status: NOT EXECUTED in the book's build environment (no Mac, no Ollama, no network). Run it on an Apple
silicon Mac with Ollama installed, the three persona models created from local/ollama/modelfiles/, and the
environment recorded with env/check_env.py (Chapter 10).

  python3 labs/ch11/compare_models.py --models saffron/triage:v1 saffron/drafter:v1 saffron/coder:v1 \
      --prompts labs/ch11/prompts.jsonl --repeats 5 --out runs/ch11-mac

Each prompt line is {"id": ..., "persona": ..., "messages": [...], "expect": optional exact JSON for triage}.
For every model and prompt it makes one cold call (after unloading with keep_alive 0) and `repeats` warm
calls, streaming, and records: the client stopwatch time to the first content chunk, the server's
load/prompt/decode/total durations (nanoseconds in the final chunk), prompt_eval_count and eval_count, and
whether the output matched `expect`. It writes one CSV row per call and a JSON environment record.

Uses only the standard library (urllib), so it runs before any package is installed. Endpoint names
/api/chat and /api/generate are from the API pages read on 28 Nov 2026; /api/ps and /api/version are listed
in the Python library's method list (ps) and must be confirmed against the pinned server version.
"""
import argparse, csv, json, os, platform, sys, time, urllib.request

HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")


def post(path, body, stream=False):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=30) as r:
        return json.loads(r.read())


def unload(model):
    post("/api/generate", {"model": model, "keep_alive": 0, "prompt": ""}).read()


def call(model, messages):
    t0 = time.perf_counter(); first = None; text = []; final = {}
    with post("/api/chat", {"model": model, "messages": messages, "stream": True}) as r:
        for line in r:
            if not line.strip():
                continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece and first is None:
                first = time.perf_counter() - t0
            text.append(piece)
            if chunk.get("done"):
                final = chunk
    wall = time.perf_counter() - t0
    return "".join(text), first, wall, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="runs/ch11-mac")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    env = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": platform.platform(),
           "server_version": get("/api/version"), "env": {k: os.environ.get(k) for k in
           ("OLLAMA_CONTEXT_LENGTH", "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_KEEP_ALIVE",
            "OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION", "OLLAMA_NO_CLOUD", "OLLAMA_MODELS")}}
    json.dump(env, open(os.path.join(a.out, "environment.json"), "w"), indent=1)
    cols = ["model", "prompt_id", "kind", "client_first_content_s", "client_wall_s", "load_s", "prompt_s", "decode_s",
            "total_s", "prompt_eval_count", "prompt_eval_cached_count", "uncached_prompt_tok_s", "done_reason", "eval_count", "decode_tok_s", "match", "ps_context"]
    with open(os.path.join(a.out, "calls.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for m in a.models:
            for p in prompts:
                for i in range(a.repeats + 1):
                    if i == 0:
                        unload(m); time.sleep(2)
                    text, first, wall, fin = call(m, p["messages"])
                    ps = [x for x in get("/api/ps").get("models", []) if x.get("name") == m or x.get("model") == m]
                    ns = lambda k: fin[k] / 1e9 if type(fin.get(k)) is int and fin[k]>=0 else None
                    n,c=fin.get("prompt_eval_count"),fin.get("prompt_eval_cached_count")
                    rate=(n-c)/ns("prompt_eval_duration") if type(n) is int and type(c) is int and 0<=c<n and ns("prompt_eval_duration") else None
                    row = {"model": m, "prompt_id": p["id"], "kind": "cold" if i == 0 else "warm",
                           "client_first_content_s": round(first, 4) if first is not None else None, "client_wall_s": round(wall, 4),
                           "load_s": ns("load_duration"), "prompt_s": ns("prompt_eval_duration"),
                           "decode_s": ns("eval_duration"), "total_s": ns("total_duration"),
                           "prompt_eval_count": n, "prompt_eval_cached_count": c, "uncached_prompt_tok_s": rate, "done_reason": fin.get("done_reason"), "eval_count": fin.get("eval_count"),
                           "decode_tok_s": round(fin.get("eval_count", 0) / ns("eval_duration"), 2) if ns("eval_duration") and type(fin.get("eval_count")) is int and fin["eval_count"]>=0 else "",
                           "match": (text.strip() == p["expect"].strip()) if "expect" in p else "",
                           "ps_context": ps[0].get("context_length", "") if ps else ""}
                    w.writerow(row); f.flush()
                    print(f"{m:22} {p['id']:10} {row['kind']:4} ttft {row['client_first_content_s']} s  decode {row['decode_tok_s']} tok/s")


if __name__ == "__main__":
    sys.exit(main())
