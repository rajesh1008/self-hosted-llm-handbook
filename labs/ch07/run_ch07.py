"""Lab 7.1 (tier T0): from text to a sampled token, with every step printed.

Run from 04-code/:  python3 labs/ch07/run_ch07.py
Writes runs/ch07/: pretok.txt, bpe_trace.txt, counts.csv, sweep.csv, stream.txt, template.txt, tinylm.txt,
softmax.csv, vocab_arith.csv, fertility.csv, derived.txt and summary.json.
Toy corpora and the language mix are synthetic; real vocabulary sizes and fertilities come from the sources
named in shlh/synth/token_corpus.py.
"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.token.pretok import pretokenize
from shlh.token.bpe import BPETokenizer, train_from_counts, stream_decode
from shlh.token import sampling as S
from shlh.token import arith as A
from shlh.token.tinylm import TinyLM, bigram_entropy_nats
from shlh.token import templates as TM
from shlh.synth import token_corpus as C
from shlh.synth import field_snapshot as F

OUT = os.path.join(CODE, "runs", "ch07"); os.makedirs(OUT, exist_ok=True)
derived = []
def d(s=""):
    derived.append(s)
FFFD = "[U+FFFD]"   # written visibly: the artifact store refuses raw replacement characters
def clean(x):
    return x.replace("\ufffd", FFFD) if isinstance(x, str) else x
def wtxt(name, lines):
    open(os.path.join(OUT, name), "w").write(clean("\n".join(lines) + "\n"))
def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows([{k: clean(v) for k, v in r.items()} for r in rows])
summary = {}

# A. Bytes and pre-tokenisation ------------------------------------------------------------
lines = []
for s in [C.TEST_EN, C.TEST_HI] + C.AMOUNTS:
    pieces = pretokenize(s)
    lines.append(f"{s!r}: {len(s)} code points, {len(s.encode('utf-8'))} UTF-8 bytes, {len(pieces)} pieces")
    lines.append("   " + " | ".join(repr(p) for p in pieces))
for w in ["tax", "कर", "नोटिस"]:
    lines.append(f"{w!r}: code points {[hex(ord(c)) for c in w]}, bytes {list(w.encode('utf-8'))}")
wtxt("pretok.txt", lines)
d("A. BYTES AND PRE-TOKENISATION")
for l in lines:
    d("  " + l)

# B. BPE by hand -------------------------------------------------------------------------------
wc = {tuple(b"tax"): 6, tuple(b"taxes"): 3, tuple(b"taxed"): 2, tuple(b"fax"): 2}
merges, trace = train_from_counts(wc, 5)
names = {i: chr(i) for i in range(256)}
for (a, b), nid in merges:
    names[nid] = names[a] + names[b]
bl = ["Word counts: tax 6, taxes 3, taxed 2, fax 2"]
for k, ((a, b), c) in enumerate(trace):
    bl.append(f"merge {k+1}: {names[a]!r} + {names[b]!r} -> {names[a]+names[b]!r} (id {256+k}), pair count {c}")
wtxt("bpe_trace.txt", bl)
d(); d("B. BPE BY HAND"); [d("  " + l) for l in bl]

# C. Two vocabularies, the same sentences ---------------------------------------------------------
NM = 200
tokA = BPETokenizer.train(C.ENGLISH * C.REPEAT, NM, name="A (English corpus)")
tokB = BPETokenizer.train((C.ENGLISH + C.HINDI) * C.REPEAT, NM, name="B (English + Hindi corpus)")
rows = []
for tok in (tokA, tokB):
    for label, s in (("English", C.TEST_EN), ("Hindi", C.TEST_HI), ("Marathi (unseen)", C.MARATHI_TEST)):
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        wds = len(s.split())
        rows.append({"vocab": tok.name, "vocab_size": tok.vocab_size, "sentence": label, "words": wds,
                     "utf8_bytes": len(s.encode()), "tokens": len(ids), "tokens_per_word": round(len(ids) / wds, 2),
                     "pieces": " | ".join(tok.piece(i) for i in ids)})
wcsv("counts.csv", rows)
d(); d("C. TWO TOY VOCABULARIES (200 merges each, 456 ids)")
for r in rows:
    d(f"  {r['vocab']:28s} {r['sentence']:17s} words {r['words']:2d} bytes {r['utf8_bytes']:3d} tokens {r['tokens']:3d}  ({r['tokens_per_word']} per word)")
cA = {r["sentence"]: r["tokens"] for r in rows if r["vocab"] == tokA.name}
cB = {r["sentence"]: r["tokens"] for r in rows if r["vocab"] == tokB.name}
d(f"  Hindi: A/B = {cA['Hindi']}/{cB['Hindi']} = {cA['Hindi']/cB['Hindi']:.1f}x; English: B/A = {cB['English']}/{cA['English']} = {cB['English']/cA['English']:.2f}x")
summary["counts"] = {"A": cA, "B": cB}

# D. Vocabulary size sweep ----------------------------------------------------------------------
sweep = []
for nm in (0, 25, 50, 100, 200, 400, 800):
    t = BPETokenizer.train((C.ENGLISH + C.HINDI) * C.REPEAT, nm)
    sweep.append({"merges": len(t.merges), "vocab_size": t.vocab_size,
                  "en_tokens": len(t.encode(C.TEST_EN)), "hi_tokens": len(t.encode(C.TEST_HI)),
                  "mr_tokens": len(t.encode(C.MARATHI_TEST))})
wcsv("sweep.csv", sweep)
d(); d("D. MERGES AGAINST TOKENS (mixed corpus)")
for r in sweep:
    d(f"  merges {r['merges']:4d} vocab {r['vocab_size']:5d}: English {r['en_tokens']:3d}, Hindi {r['hi_tokens']:3d}, Marathi {r['mr_tokens']:3d}")

# E. Streaming: tokens that end inside a character -----------------------------------------------
ids = tokB.encode(C.MARATHI_TEST)
naive, buf = stream_decode(tokB, ids)
bad = sum(p.count("\ufffd") for p in naive)
def valid(b):
    try:
        b.decode("utf-8"); return True
    except UnicodeDecodeError:
        return False
incomplete = sum(1 for i in ids if not valid(tokB.bytes_of[i]))
empty_steps = sum(1 for p in buf if p == "")
el = [f"Marathi test sentence under vocabulary B: {len(ids)} tokens",
      f"tokens whose bytes are not complete UTF-8 on their own: {incomplete}",
      f"naive per-token decoding prints {bad} replacement characters",
      f"buffered decoding prints none; {empty_steps} streaming step(s) emit nothing while a character is incomplete",
      "naive : " + " | ".join(naive), "buffer: " + " | ".join(buf),
      f"buffered text equals the sentence: {''.join(buf) == C.MARATHI_TEST}"]
wtxt("stream.txt", el)
d(); d("E. STREAMING DECODE"); [d("  " + l) for l in el[:4] + el[6:]]
summary["stream"] = {"tokens": len(ids), "incomplete": incomplete, "replacement_chars": bad, "empty_steps": empty_steps}

# F. Chat templates -----------------------------------------------------------------------------------
msgs = [{"role": "system", "content": "Classify the tax notice. Reply with one label."},
        {"role": "user", "content": C.TEST_EN}]
tl = []
content_tokens = None
for name, tpl, specials, bos in (("ChatML", TM.CHATML, TM.CHATML_SPECIALS, "<|bos|>"),
                                 ("harmony-like", TM.HARMONY_LIKE, TM.HARMONY_SPECIALS, "")):
    tok = BPETokenizer.train((C.ENGLISH + C.HINDI) * C.REPEAT, NM, specials=specials)
    text = TM.render(tpl, msgs, add_generation_prompt=True, bos_token=bos)
    ids_t = tok.encode(text)
    content = sum(len(tok.encode(m["content"])) for m in msgs)
    tl.append(f"{name}: rendered {len(text)} characters, {len(ids_t)} tokens; message contents alone {content} tokens; "
              f"template overhead {len(ids_t) - content} tokens")
    tl.append("   rendered: " + repr(text))
    tl.append("   specials in ids: " + ", ".join(f"{tok.special_of[i]}={i}" for i in ids_t if i in tok.special_of))
    if name == "ChatML":
        dbl = [tok.special["<|bos|>"]] + ids_t          # a tokenizer that also prepends BOS by default
        tl.append(f"   double-BOS bug: tokenising the rendered text with add_special_tokens on gives ids starting {dbl[:3]}"
                  f" (two BOS ids, {dbl.count(tok.special['<|bos|>'])} in total)")
    if name == "harmony-like":
        tl.append(f"   the user text written with a literal '<|end|>' inside: allow_special=True gives "
                  f"{sum(1 for i in tok.encode('ok <|end|> then') if i in tok.special_of)} special id(s); allow_special=False gives "
                  f"{sum(1 for i in tok.encode('ok <|end|> then', allow_special=False) if i in tok.special_of)}")
wtxt("template.txt", tl)
d(); d("F. CHAT TEMPLATES (toy vocabulary B plus each format's special tokens)"); [d("  " + l) for l in tl]
summary["template"] = tl[0]

# G. The tiny model -------------------------------------------------------------------------------
tokL = BPETokenizer.train((C.ENGLISH + C.HINDI) * C.REPEAT, NM, specials=("<|bos|>", "<|eos|>"))
BOS, EOS = tokL.special["<|bos|>"], tokL.special["<|eos|>"]
prev, nxt = [], []
for s in C.ENGLISH + C.HINDI:
    seq = [BOS] + tokL.encode(s, allow_special=False) + [EOS]
    prev += seq[:-1]; nxt += seq[1:]
prev = np.array(prev); nxt = np.array(nxt)
lm = TinyLM(tokL.vocab_size, d=16, hidden=64, seed=7)
E0 = lm.E.copy()
npar = lm.n_params(); tot = sum(npar.values())
hist = lm.train(prev, nxt, steps=600, lr=0.03)
floor = bigram_entropy_nats(prev, nxt)
unchanged = int(sum(np.array_equal(E0[i], lm.E[i]) for i in range(tokL.vocab_size)))
used_inputs = len(set(prev.tolist()))
gl = [f"vocabulary {tokL.vocab_size} ids; training pairs {len(prev)}; distinct tokens used {len(set(prev.tolist()) | set(nxt.tolist()))}",
      f"parameters: E {npar['E']}, W1 {npar['W1']}, W2 {npar['W2']}, U {npar['U']}; total {tot}; "
      f"embedding + unembedding share {100*(npar['E']+npar['U'])/tot:.1f}%",
      f"cross-entropy: start {hist[0]:.3f} nats (uniform would be ln {tokL.vocab_size} = {np.log(tokL.vocab_size):.3f}); "
      f"after 600 steps {hist[-1]:.3f}; bigram-count floor {floor:.3f}",
      f"ids used as inputs {used_inputs}; rows of E bit-for-bit unchanged after training {unchanged}"]
def gen(rng, temperature, k=None, p_top=None, steps=14, show=6):
    cur, out, detail = BOS, [], []
    for step in range(steps):
        z = lm.forward(np.array([cur]))[0]
        tid, p = S.sample(z, rng, temperature=temperature, k=k, p_top=p_top)
        if step < show:
            top = np.argsort(-S.softmax(z, max(temperature, 1e-9) if temperature > 0 else 1.0))[:3]
            pz = S.softmax(z, temperature if temperature > 0 else 1.0)
            detail.append(f"    step {step+1}: top-3 " + ", ".join(f"{tokL.piece(int(t))!r} {pz[t]:.4f}" for t in top)
                          + f" -> chose {tokL.piece(tid)!r}")
        if tid == EOS:
            break
        out.append(tid); cur = tid
    return tokL.decode(out), detail
txt0, det0 = gen(np.random.default_rng(1), 0.0)
gl.append(f"greedy (temperature 0): {txt0!r}"); gl += det0
for seed in (1, 2):
    t1, det1 = gen(np.random.default_rng(seed), 1.0, p_top=0.9)
    gl.append(f"temperature 1.0, top-p 0.9, seed {seed}: {t1!r}")
    if seed == 1:
        gl += det1
t3, _ = gen(np.random.default_rng(1), 1.0, p_top=0.9)
gl.append(f"seed 1 again: identical = {t3 == gen(np.random.default_rng(1), 1.0, p_top=0.9)[0]}")
wtxt("tinylm.txt", gl)
d(); d("G. THE TINY MODEL"); [d("  " + l) for l in gl]
summary["tinylm"] = {"params": tot, "emb_share": round((npar['E'] + npar['U']) / tot, 4), "loss_start": round(hist[0], 3),
                     "loss_end": round(hist[-1], 3), "floor": round(floor, 3)}

# H. Softmax, temperature and truncation by hand ---------------------------------------------------
labels = ["notice", "refund", "penalty", "<end>"]
h = np.array([1.0, 0.5])
U = np.array([[2.0, 0.0], [0.5, 1.0], [0.3, -0.4], [-1.0, 0.0]])
z = U @ h
srows = []
for T in (1.0, 0.5, 2.0):
    p = S.softmax(z, T)
    srows.append({"temperature": T, **{l: round(float(x), 4) for l, x in zip(labels, p)}, "entropy_bits": round(S.entropy_bits(p), 3)})
p1 = S.softmax(z, 1.0)
trunc = {"top_k_2": S.top_k(p1, 2), "top_p_0.9": S.top_p(p1, 0.9), "min_p_0.1": S.min_p(p1, 0.1)}
for k, q in trunc.items():
    srows.append({"temperature": k, **{l: round(float(x), 4) for l, x in zip(labels, q)}, "entropy_bits": round(S.entropy_bits(q), 3)})
wcsv("softmax.csv", srows)
d(); d("H. SOFTMAX BY HAND"); d(f"  h = {h.tolist()}, logits z = U h = {z.round(3).tolist()}; exp(z) = {np.exp(z).round(3).tolist()}, sum {np.exp(z).sum():.3f}")
for r in srows:
    d("  " + ", ".join(f"{k} {v}" for k, v in r.items()))
cum = np.cumsum(p1)
d(f"  cumulative at T=1: {cum.round(3).tolist()}; u = 0.73 picks {labels[S.inverse_cdf(p1, 0.73)]!r}; after top-p 0.9 u = 0.73 picks {labels[S.inverse_cdf(trunc['top_p_0.9'], 0.73)]!r}")
p15 = S.softmax(z, 1.5)
d(f"  T=1.5: {p15.round(3).tolist()}; cumulative {np.cumsum(p15).round(3).tolist()}; top-p 0.9 keeps {np.count_nonzero(S.top_p(p15, 0.9))}, min-p 0.1 keeps {np.count_nonzero(S.min_p(p15, 0.1))} (threshold {0.1*p15.max():.4f})")
for T in (0.3, 0.5, 1.0, 2.0):
    pt = S.softmax(z, T)
    d(f"  top-p 0.9 at T={T}: top prob {pt.max():.3f}, cumulative {np.cumsum(pt).round(3).tolist()}, survivors {np.count_nonzero(S.top_p(pt, 0.9))}; top-k 2 keeps 2")
d(f"  float64: (0.1 + 0.2) + 0.3 = {repr((0.1 + 0.2) + 0.3)}; 0.1 + (0.2 + 0.3) = {repr(0.1 + (0.2 + 0.3))}")
d(f"  shift invariance: softmax(z + 100) equals softmax(z): {np.allclose(S.softmax(z + 100), p1)}")
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(np.array([1000.0, 999.0])); naive = naive / naive.sum()
d(f"  z = [1000, 999]: naive exp gives {naive.tolist()}; the max-subtracted form gives {S.softmax(np.array([1000.0, 999.0])).round(4).tolist()}")

# I. Real vocabularies: memory and work --------------------------------------------------------------
snap = {e.key: e for e in F.ENTRIES}
pmap = {"gpt-oss-120b": "gpt-oss-120b", "Gemma 4 31B": "gemma-4-31b", "Qwen3.5-397B-A17B": "qwen3.5-397b-a17b", "Sarvam-105B": "sarvam-105b"}
vrows = []
d(); d("I. REAL VOCABULARIES (config.json values; BF16 = 2 bytes per parameter)")
for name, c in C.PUBLISHED_CONFIGS.items():
    e = snap[pmap[name]]
    P = A.embedding_params(c["vocab"], c["d"], c["tied"])
    gb = A.embedding_gb(c["vocab"], c["d"], c["tied"])
    fl = A.unembed_flops_per_token(c["vocab"], c["d"])
    act = e.active_b * 1e9 if e.active_b else e.total_b * 1e9
    vrows.append({"model": name, "vocab": c["vocab"], "d": c["d"], "tied": c["tied"], "emb_params_m": round(P / 1e6, 1),
                  "emb_gb_bf16": round(gb, 2), "share_of_total_pct": round(100 * P / (e.total_b * 1e9), 2),
                  "unembed_gflop": round(fl / 1e9, 3), "unembed_vs_2x_active_pct": round(100 * fl / (2 * act), 1)})
    d(f"  {name:18s} V {c['vocab']:,} d {c['d']:,} {'tied' if c['tied'] else 'untied'}: {P/1e6:,.1f}M parameters, "
      f"{gb:.2f} GB at BF16, {100*P/(e.total_b*1e9):.2f}% of {e.total_b}B total; unembedding {fl/1e9:.3f} GFLOP per token = "
      f"{100*fl/(2*act):.1f}% of 2 x {act/1e9:g}B active")
wcsv("vocab_arith.csv", vrows)
small_V, small_d = 262144, 1152
sm = A.embedding_params(small_V, small_d, True)
d(f"  illustration: a 1B-parameter model with V 262,144 and d 1,152, tied: {sm/1e6:.1f}M embedding parameters = {100*sm/1e9:.1f}% of the model")
d(f"  harmony ids: <|return|> {C.HARMONY_IDS['<|return|>']} (config eos_token_id 200002), <|start|> {C.HARMONY_IDS['<|start|>']}, <|end|> {C.HARMONY_IDS['<|end|>']}, <|message|> {C.HARMONY_IDS['<|message|>']}; vocabulary 201,088 = last reserved id 201,087 + 1")
summary["vocab"] = vrows

# J. Tokens per word as a price factor --------------------------------------------------------------
fr = []
mix = C.NOTICE_LANGUAGE_MIX
d(); d("J. FERTILITY (published, Table 3 of S-0086) AND THE PRICE OF A WORD")
d(f"  rule of thumb: 1,000 words -> {A.rule_of_thumb_tokens(1000):.0f} tokens (0.75 words per token = 1.333 tokens per word)")
for name, f in C.PUBLISHED_FERTILITY.items():
    mf = A.mix_fertility(f, mix)
    fr.append({"tokenizer": name, **{l: f[l] for l in f}, "saffron_notice_mix": round(mf, 3),
               "mix_vs_rule": round(mf / (1 / 0.75), 3), "usd_per_m_words_at_0.15": round(A.price_per_million_words(0.15, mf), 4)})
    d(f"  {name:13s} tokens per 1,000 words: English {1000*f['English']:,.0f}, Hindi {1000*f['Hindi']:,.0f}, Marathi {1000*f['Marathi']:,.0f}, "
      f"Tamil {1000*f['Tamil']:,.0f}; Saffron notice mix {mf:.3f} per word ({mf/(1/0.75):.2f}x the rule); USD {0.15*mf:.4f} per million words at USD 0.15 per Mtok")
wcsv("fertility.csv", fr)
g = C.PUBLISHED_FERTILITY["GPT-OSS"]
d(f"  GPT-OSS English 1.33 tokens per word = {1/1.33:.3f} words per token; Tamil 3.18 = {1/3.18:.3f}; Marathi/English = {g['Marathi']/g['English']:.2f}x")
d(f"  Marathi: GPT-OSS {g['Marathi']} vs Gemma-3 {C.PUBLISHED_FERTILITY['Gemma-3']['Marathi']} = {g['Marathi']/C.PUBLISHED_FERTILITY['Gemma-3']['Marathi']:.2f}x; "
  f"English: Gemma-3/GPT-OSS = {C.PUBLISHED_FERTILITY['Gemma-3']['English']/g['English']:.3f}x")
mg = A.mix_fertility(g, mix); mgem = A.mix_fertility(C.PUBLISHED_FERTILITY["Gemma-3"], mix)
d(f"  mix: GPT-OSS {mg:.3f}, Gemma-3 {mgem:.3f}, ratio {mg/mgem:.3f}")
# Ledger sensitivity (Chapter 3, x1 triage on serverless: run 229, people 283, reserve 28; incumbent API 3,691)
run, people, reserve, incumbent = 229, 283, 28, 3691
kstar = (incumbent - people - reserve) / run
d(f"  Chapter 3 triage on serverless at x1: USD {run} tokens + {people} people + {reserve} reserve = {run+people+reserve}; "
  f"if the candidate's tokenizer produces k times the incumbent's tokens, total = 311 + 229k")
d(f"  k = 1.25 -> USD {311+229*1.25:.0f}; k = 2 -> USD {311+229*2:.0f}; break-even with the API at k = (3,691 - 311) / 229 = {kstar:.1f}")
summary["fertility_mix"] = {r["tokenizer"]: r["saffron_notice_mix"] for r in fr}; summary["kstar"] = round(kstar, 1)

wtxt("derived.txt", derived)
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, ensure_ascii=False)
print(clean("\n".join(derived)))
