"""Lab 7.2 (tiers T0 with network for part A, T1 for part B): the same steps on real tokenizers and a real model.

NOT EXECUTED in the book's build environment, which has no network, no Apple silicon and no package installs.
Run on your own machine and record the output in runs/ch07/real/ with the date, hardware and versions.

Part A (any laptop with network):  pip install transformers  ;  python3 labs/ch07/real_tokens.py counts
  Counts tokens for the chapter's test sentences under several published tokenizers and writes counts_real.csv.
Part B (Apple silicon Mac):        pip install mlx-lm        ;  python3 labs/ch07/real_tokens.py step --model <repo>
  Loads a small MLX conversion, renders the chat template, prints the top-5 logits and probabilities at each of
  the first eight decode steps, and checks greedy output against argmax.
Checks to make before trusting any number:
  1. decode(encode(text)) == text for every sentence (round trip);
  2. the probabilities printed at each step sum to 1 within 1e-5;
  3. the greedy token equals the argmax of the logits at every step;
  4. the chat-template ids contain exactly one BOS id (or none, if the format has no BOS).
"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from shlh.synth import token_corpus as C

TOKENIZERS = ["openai/gpt-oss-20b", "google/gemma-4-31B-it", "Qwen/Qwen3.5-397B-A17B", "sarvamai/sarvam-105b"]
SENTENCES = {"English": C.TEST_EN, "Hindi": C.TEST_HI, "Marathi": C.MARATHI_TEST, **{f"amount {i}": a for i, a in enumerate(C.AMOUNTS)}}


def counts():
    from transformers import AutoTokenizer
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs", "ch07", "real"); os.makedirs(out, exist_ok=True)
    rows = []
    for repo in TOKENIZERS:
        tok = AutoTokenizer.from_pretrained(repo)          # gated repositories need an accepted licence and a login
        for label, s in SENTENCES.items():
            ids = tok.encode(s, add_special_tokens=False)
            assert tok.decode(ids) == s, (repo, label)
            rows.append({"tokenizer": repo, "vocab": len(tok), "sentence": label, "words": len(s.split()), "tokens": len(ids),
                         "pieces": " | ".join(tok.convert_ids_to_tokens(ids))})
        msgs = [{"role": "system", "content": "Classify the tax notice. Reply with one label."}, {"role": "user", "content": C.TEST_EN}]
        t_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        rows.append({"tokenizer": repo, "vocab": len(tok), "sentence": "chat template", "words": "", "tokens": len(t_ids),
                     "pieces": f"bos={tok.bos_token_id} count={t_ids.count(tok.bos_token_id) if tok.bos_token_id is not None else 0}"})
    with open(os.path.join(out, "counts_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r["tokenizer"], r["sentence"], r["tokens"])


def step(model_repo, steps=8):
    import mlx.core as mx
    from mlx_lm import load
    model, tok = load(model_repo)
    msgs = [{"role": "user", "content": C.TEST_EN + " Which label fits: refund, penalty or information?"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
    for k in range(steps):
        logits = model(mx.array([ids]))[0, -1]            # logits for the next position, shape (V,)
        probs = mx.softmax(logits.astype(mx.float32))
        top = mx.argsort(-probs)[:5].tolist()
        assert abs(float(probs.sum()) - 1.0) < 1e-5
        nxt = int(mx.argmax(logits))
        assert nxt == top[0]
        print(f"step {k+1}: " + ", ".join(f"{tok.decode([t])!r} {float(probs[t]):.3f}" for t in top) + f" -> {tok.decode([nxt])!r}")
        ids.append(nxt)                                    # no KV cache here: each step re-reads the whole prompt (Chapter 8)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "step":
        step(sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    else:
        counts()
