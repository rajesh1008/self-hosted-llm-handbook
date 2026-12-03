"""Lab 5.2, part B (tier T2: one 80 GB GPU with vLLM). STATUS: NOT EXECUTED in the book's environment
(no GPU, no network). No output is claimed.

Tests Section 5.5's prediction: an MoE's decode advantage over a dense model of similar total size is
largest at batch 1 and shrinks towards total_dense / total_moe as concurrency grows (for Gemma 4 31B
against 26B-A4B, from a bound of about 8x towards about 1.2x).

1. Serve each model in turn on the same GPU, same engine version, BF16, prefix caching off:
     vllm serve google/gemma-4-31b-it --dtype bfloat16 --max-model-len 8192 --no-enable-prefix-caching
     vllm serve google/gemma-4-26b-a4b-it --dtype bfloat16 --max-model-len 8192 --no-enable-prefix-caching
   (check the repository names on the hub; pin a revision and record it.)
2. Run this script against each:  python3 labs/ch05/moe_batch_bench.py http://localhost:8000 <served-name>
3. Expected checks: output tokens per second rises with concurrency for both; the ratio
   moe / dense is highest at concurrency 1 and falls as concurrency rises. Measured ratios will sit below
   the bounds because attention, KV reads and kernel overheads are ignored by the bound.
Record engine version, GPU, driver, revisions and the table in 04-code/docs/STATUS.md.
"""
import json, sys, threading, time, urllib.request

URL, MODEL = sys.argv[1], sys.argv[2]
PROMPT = "Write a numbered list of twenty plain facts about rivers."
MAX_TOKENS = 256


def one(results):
    body = json.dumps({"model": MODEL, "prompt": PROMPT, "max_tokens": MAX_TOKENS, "temperature": 0,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(URL + "/v1/completions", body, {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    results.append(r["usage"]["completion_tokens"])


for conc in (1, 2, 4, 8, 16, 32, 64):
    res, th = [], [threading.Thread(target=one, args=(res,)) for _ in range(conc)]
    t0 = time.perf_counter()
    for t in th: t.start()
    for t in th: t.join()
    dt = time.perf_counter() - t0
    print(f"concurrency {conc:3d}: {sum(res):6d} output tokens in {dt:6.2f} s = {sum(res)/dt:8.1f} tok/s")
