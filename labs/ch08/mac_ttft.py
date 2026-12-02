"""Lab 8.2 (tier T1, Apple silicon): time to first token and decode speed against prompt and output length.

NOT EXECUTED in the book's build environment (no Apple silicon, no package installs, no network).
Run on a Mac:   pip install mlx-lm   ;   python3 labs/ch08/mac_ttft.py --model mlx-community/<a 4-bit 7B-9B model>
Record the output in runs/ch08/mac/ with the date, the Mac model, chip, memory, macOS, mlx and mlx-lm versions.

What it does
  For each prompt length P in PROMPTS it builds a prompt of exactly P tokens (repeating a filler paragraph),
  runs prefill once through the model with a fresh KV cache (make_prompt_cache), and times it: that is TTFT
  without network or tokenisation. It then decodes OUTPUT steps greedily, timing each step, and records the
  cache size reported by the cache objects.
Checks to make before trusting any number
  1. warm-up: the first run after loading is discarded (Metal kernels compile on first use);
  2. mx.eval() is called on every result before the clock stops (MLX is lazy; without it you time nothing);
  3. the cache offset after prefill equals P, and after decoding equals P + OUTPUT;
  4. predicted decode ceiling = bandwidth / (weight bytes + cache bytes); measured steps should be slower than
     the ceiling, by a roughly constant factor at short contexts (the achieved-bandwidth share);
  5. TTFT should grow slightly faster than linearly in P (attention adds a P^2 term; Section 8.8).
"""
import argparse, csv, os, sys, time

PROMPTS = [256, 512, 1024, 2048, 4096, 8192, 16384]
OUTPUT = 256
FILLER = ("The assessing officer has issued this notice under the relevant section. The taxpayer is asked to reply "
          "with documents supporting the deduction claimed, within the time stated, failing which the matter will "
          "be decided on the material available. ")


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx.utils import tree_flatten
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--bandwidth-gbs", type=float, default=0)
    a = ap.parse_args()
    model, tok = load(a.model)
    filler_ids = tok.encode(FILLER)
    weight_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs", "ch08", "mac")
    os.makedirs(out, exist_ok=True)
    rows = []

    def run(P, n_out):
        ids = (filler_ids * (P // len(filler_ids) + 1))[:P]
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        logits = model(mx.array([ids]), cache=cache)
        nxt = mx.argmax(logits[0, -1]); mx.eval(nxt)
        ttft = time.perf_counter() - t0
        if hasattr(cache[0], "offset"):
            assert cache[0].offset == P, (cache[0].offset, P)
        steps = []
        for _ in range(n_out):
            t1 = time.perf_counter()
            logits = model(nxt.reshape(1, 1), cache=cache)
            nxt = mx.argmax(logits[0, -1]); mx.eval(nxt)
            steps.append(time.perf_counter() - t1)
        kv_bytes = sum(getattr(c, "nbytes", 0) for c in cache)
        return ttft, steps, kv_bytes

    run(128, 8)                                            # warm-up, discarded
    for P in PROMPTS:
        ttft, steps, kvb = run(P, OUTPUT)
        first, last = sum(steps[:16]) / 16, sum(steps[-16:]) / 16
        pred = (weight_bytes + kvb) / (a.bandwidth_gbs * 1e9) if a.bandwidth_gbs else 0
        rows.append({"prompt_tokens": P, "ttft_s": round(ttft, 4), "prefill_tok_s": round(P / ttft, 1),
                     "decode_ms_first16": round(first * 1e3, 2), "decode_ms_last16": round(last * 1e3, 2),
                     "decode_tok_s": round(1 / last, 1), "kv_bytes_end": kvb, "weight_bytes": weight_bytes,
                     "predicted_ceiling_ms": round(pred * 1e3, 2)})
        print(rows[-1])
    with open(os.path.join(out, "ttft.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
