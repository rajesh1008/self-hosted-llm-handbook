"""Lab 13.2 part C helper (T1, NOT EXECUTED here): prompt and decode rates for an MLX model.

Builds a synthetic prompt of the requested token length from the model's own tokenizer, runs greedy generation
with mlx_lm.stream_generate, and prints one JSON line per repeat with prompt_tps, generation_tps and
peak_memory as reported by mlx-lm's GenerationResponse. Nothing in the book's text quotes output from this file.
"""
import argparse, json, platform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[512])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(a.model)
    base = tok.encode("The quarterly invoice ledger lists amounts, dates and tax codes. ")
    for n in a.prompt_tokens:
        ids = (base * (n // len(base) + 1))[:n]
        for r in range(a.repeats):
            last = None
            for resp in stream_generate(model, tok, prompt=ids, max_tokens=a.gen, sampler=make_sampler(temp=0.0)):
                last = resp
            print(json.dumps({"model": a.model, "prompt_tokens": n, "repeat": r, "prompt_tps": last.prompt_tps,
                              "generation_tps": last.generation_tps, "peak_memory_gb": last.peak_memory,
                              "mlx": mx.__version__, "macos": platform.mac_ver()[0]}))


if __name__ == "__main__":
    main()
