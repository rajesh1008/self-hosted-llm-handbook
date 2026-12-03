"""Lab 14.2 (T1, NOT EXECUTED in the book's environment): one request, three local engines, and a sweep.

Needs a Mac with Ollama (0.40.17), llama-server (pinned build) and mlx_lm.server running on localhost,
each serving the same model (gpt-oss-20b in this lab), and a golden-set file of synthetic or cleared notices:
  labs/ch14/notices.jsonl   one {"id": ..., "text": ..., "queue": ..., "urgent": ...} per line (you supply it)

Parts (run each with --part):
  A  defaults:     send a request with NO sampler fields to each engine; record what each echoes back or
                   logs as its effective settings (/api/show for Ollama, /props for llama-server).
  B  same request: send identical explicit settings (profile triage-v2) to all three; store text, token
                   counts and, where offered, top log-probabilities.
  C  repeat:       50 identical greedy requests one at a time, then 50 with 4 in flight at once; count
                   distinct outputs in each case and for llama-server repeat with cache_prompt false.
  D  sweep:        temperature 0, 0.3, 0.7, 1.0 x top_p 1.0, 0.9 over the golden set; evaluator scores
                   queue accuracy, schema validity and (where log-probabilities are returned) mass lost.
  E  reasoning:    think low / medium / high on Ollama; reasoning tokens per notice (median, p95) and
                   whether any response reaches num_predict before the JSON closes.
Outputs go to runs/ch14/t1/ with the environment record from env/record_env.py attached.
"""
import argparse, json, os, sys, time, urllib.request, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "runs", "ch14", "t1")
SCHEMA = json.load(open(os.path.join(ROOT, "runs", "ch12", "triage_schemas.json")))["v1"]
ENGINES = {
    "ollama": {"url": "http://127.0.0.1:11434/api/chat", "model": "saffron/triage:v2"},
    "llama-server": {"url": "http://127.0.0.1:9931/v1/chat/completions", "model": "triage",
                     "key": os.environ.get("LLAMA_API_KEY", "")},
    "mlx": {"url": "http://127.0.0.1:8080/v1/chat/completions", "model": "gpt-oss-20b-mlx"},
}
PROFILE = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 7, "max_tokens": 576}


def post(url, body, key=""):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out, time.perf_counter() - t


def request(engine, text, settings, think="low", logprobs=False):
    e = ENGINES[engine]
    msgs = [{"role": "user", "content": text}]
    if engine == "ollama":
        opts = {k: v for k, v in settings.items() if k != "max_tokens"}
        if "max_tokens" in settings:
            opts["num_predict"] = settings["max_tokens"]
        body = {"model": e["model"], "messages": msgs, "stream": False, "options": opts, "format": SCHEMA}
        if think is not None:
            body["think"] = think
        return post(e["url"], body)
    body = {"model": e["model"], "messages": msgs, "response_format": {"type": "json_schema", "json_schema": {"name": "triage", "schema": SCHEMA}}}
    body.update({k: v for k, v in settings.items() if k != "repeat_penalty"})
    if engine == "llama-server":
        body["repeat_penalty"] = settings.get("repeat_penalty", 1.0)
    else:
        body["repetition_penalty"] = settings.get("repeat_penalty", 1.0)
    if logprobs:
        body["logprobs"] = True; body["top_logprobs"] = 5
    return post(e["url"], body, e.get("key", ""))


def text_of(engine, out):
    if engine == "ollama":
        return out["message"]["content"]
    return out["choices"][0]["message"]["content"]


def part_c(engine, text, n=50, inflight=4):
    alone = [text_of(engine, request(engine, text, PROFILE)[0]) for _ in range(n)]
    with cf.ThreadPoolExecutor(inflight) as ex:
        together = [text_of(engine, f.result()[0]) for f in [ex.submit(request, engine, text, PROFILE) for _ in range(n)]]
    return {"alone_distinct": len(set(alone)), "concurrent_distinct": len(set(together))}


def evaluate(pred_text, gold):
    try:
        pred = json.loads(pred_text)
    except json.JSONDecodeError:
        return {"valid": False, "queue_ok": False}
    ok = set(pred) <= set(SCHEMA["properties"]) and all(k in pred for k in SCHEMA["required"])
    return {"valid": ok, "queue_ok": ok and pred.get("queue") == gold["queue"], "conf": pred.get("confidence_pct")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); ap.add_argument("--engine", default="ollama")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    notices = [json.loads(l) for l in open(os.path.join(HERE, "notices.jsonl"))]
    if a.part == "C":
        res = part_c(a.engine, notices[0]["text"])
    elif a.part == "D":
        res = []
        for t in (0.0, 0.3, 0.7, 1.0):
            for tp in (1.0, 0.9):
                s = dict(PROFILE, temperature=t, top_p=tp)
                scores = [evaluate(text_of(a.engine, request(a.engine, n["text"], s)[0]), n) for n in notices]
                res.append({"temperature": t, "top_p": tp, "n": len(scores),
                            "valid": sum(x["valid"] for x in scores) / len(scores),
                            "queue_acc": sum(x["queue_ok"] for x in scores) / len(scores),
                            "conf_zero": sum(1 for x in scores if x.get("conf") == 0) / len(scores)})
    elif a.part == "E":
        res = {}
        for level in ("low", "medium", "high"):
            toks = []
            for n in notices:
                out, _ = request("ollama", n["text"], PROFILE, think=level)
                toks.append({"eval_count": out.get("eval_count"), "thinking_chars": len(out["message"].get("thinking", "")),
                             "done_reason": out.get("done_reason")})
            res[level] = toks
    else:
        raise SystemExit("parts A and B are run by hand as described in the chapter; this script covers C, D and E")
    json.dump(res, open(os.path.join(OUT, f"part_{a.part}_{a.engine}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:2000])


if __name__ == "__main__":
    main()
