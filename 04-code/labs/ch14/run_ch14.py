"""Lab 14.1 (T0): controlling generation, computed on synthetic logits and toy models.

Run from 04-code/:  python3 labs/ch14/run_ch14.py
Writes runs/ch14/: derived.txt (every hand-checkable number in Chapter 14), defaults.csv, order.csv,
divergence.csv, constrained.json, profiles/*.yaml, summary.json.
Nothing here calls a real model. Engine defaults are copied from the documents named in shlh/gen/chain.py.
"""
import os, sys, json, csv, time, re, hashlib, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from shlh.gen import chain as CH
from shlh.gen import determinism as DT
from shlh.gen import constrain as CO
from shlh.gen import profile as PR
from shlh.gen import budget as BU
from shlh.token.sampling import softmax, entropy_bits
from shlh.token import templates as TM

OUT = os.path.join(ROOT, "runs", "ch14"); os.makedirs(os.path.join(OUT, "profiles"), exist_ok=True)
lines = []
def say(s=""):
    lines.append(s); print(s)
summary = {}

# ------------------------------------------------------------------------------------------------
say("A. One logit vector under five documented default settings (synthetic logits; no penalties)")
Z = np.array([6.0, 5.4, 4.9, 4.1, 3.3, 2.8, 2.2, 1.5, 0.7, 0.0, -0.8, -1.5])
p1 = softmax(Z)
say(f"  logits {Z.tolist()}")
say(f"  at T = 1, no truncation: p_max {p1.max():.4f}, entropy {entropy_bits(p1):.3f} bits, 12 tokens")
rows = []
for name, d in CH.DEFAULTS.items():
    s = {k: d[k] for k in ("temperature", "top_k", "top_p", "min_p")}
    p = CH.distribution(Z, s, CH.ORDERS[d["order"]])
    de = CH.describe(p)
    rows.append({"setting": name, **s, "order": d["order"], "kept": de["kept"],
                 "entropy_bits": round(de["entropy_bits"], 3), "p_max": round(de["p_max"], 4), "source": d["source"]})
    say(f"  {name:26s} T={s['temperature']:<4} k={s['top_k']:<3} p={s['top_p']:<5} min_p={s['min_p']:<5} order={d['order']:17s}"
        f" -> kept {de['kept']:2d}, entropy {de['entropy_bits']:.3f} bits, p_max {de['p_max']:.4f}")
with open(os.path.join(OUT, "defaults.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary["defaults_kept"] = {r["setting"]: r["kept"] for r in rows}

# ------------------------------------------------------------------------------------------------
say(""); say("B. Order of truncation and temperature (worked problem 14.1)")
zb = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
for T in (1.0, 2.0):
    pT = softmax(zb, T)
    say(f"  T={T}: p = {[round(float(x), 4) for x in pT]}")
thr = 3.0 + math.log(0.1)
say(f"  min_p 0.1 at T=1 keeps z >= z_max + ln 0.1 = 3 - 2.3026 = {thr:.4f}: tokens with z = 3, 2, 1 -> 3 kept")
thr2 = 3.0 + 2.0 * math.log(0.1)
say(f"  min_p 0.1 after T=2 keeps z/2 >= 1.5 + ln 0.1, i.e. z >= 3 + 2 ln 0.1 = {thr2:.4f}: all 5 kept")
for order in ("llama.cpp", "temperature-first"):
    for T in (1.0, 2.0):
        p = CH.distribution(zb, {"temperature": T, "min_p": 0.1}, CH.ORDERS[order])
        say(f"  order {order:17s} T={T}: kept {int((p > 0).sum())}, p = {[round(float(x), 4) for x in p]}")
p_llama = CH.distribution(zb, {"temperature": 2.0, "min_p": 0.1}, CH.ORDERS["llama.cpp"])
summary["order_T2_minp_kept"] = {"llama.cpp": int((p_llama > 0).sum()),
                                 "temperature-first": int((CH.distribution(zb, {"temperature": 2.0, "min_p": 0.1}, CH.ORDERS["temperature-first"]) > 0).sum())}
say(f"  top-k is unchanged by temperature: ranks do not move when every logit is divided by the same T > 0")
orow = []
for T in np.round(np.arange(0.25, 2.01, 0.05), 2):
    r = {"T": float(T)}
    for order in ("llama.cpp", "temperature-first"):
        for name, s in (("min_p0.1", {"min_p": 0.1}), ("top_p0.9", {"top_p": 0.9})):
            s = dict(s, temperature=float(T))
            r[f"{order}|{name}"] = int((CH.distribution(Z, s, CH.ORDERS[order]) > 0).sum())
    orow.append(r)
with open(os.path.join(OUT, "order.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(orow[0])); w.writeheader(); w.writerows(orow)
for T in (0.5, 1.0, 1.5, 2.0):
    r = [x for x in orow if abs(x["T"] - T) < 1e-9][0]
    say(f"  Section A logits, T={T}: min_p 0.1 kept {r['llama.cpp|min_p0.1']} (truncate first) vs {r['temperature-first|min_p0.1']} (temperature first);"
        f" top_p 0.9 kept {r['llama.cpp|top_p0.9']} vs {r['temperature-first|top_p0.9']}")

# ------------------------------------------------------------------------------------------------
say(""); say("C. Penalties: additive (OpenAI formula) and multiplicative (CTRL, as in Transformers)")
zc = np.array([2.0, 1.0, -0.5])
for shift in (0.0, -3.0):
    z = zc + shift
    base = softmax(z)[0]
    ctrl = softmax(CH.penalty_ctrl(z, [0], 1.3))[0]
    add = softmax(CH.penalty_additive(z, {0: 1}, frequency=0.5))[0]
    say(f"  logits {z.tolist()}: p(token 0) = {base:.4f}; CTRL 1.3 -> {ctrl:.4f}; frequency 0.5 (count 1) -> {add:.4f}")
say("  softmax ignores the shift, the additive penalty ignores it, the multiplicative penalty does not:")
say("  at +0 the seen logit 2.0 becomes 2.0/1.3 = 1.5385; at -3 the seen logit -1.0 becomes -1.0 x 1.3 = -1.3")
r_add = math.exp(-0.5 * 4)
say(f"  frequency 0.5 on a token seen 4 times multiplies its odds by e^(-2) = {r_add:.4f}; presence 0.6 adds e^(-0.6) = {math.exp(-0.6):.4f} once")
# greedy flip condition
say("  greedy flip under CTRL penalty r on a seen correct token (logit z_c > 0) against an unseen rival z_w > 0:")
say("  z_c / r < z_w  <=>  z_c - z_w < (r - 1) z_w; with r = 1.15 and z_w = 6.5 the copy flips when the gap is below 0.975")
# copy simulation: 40 drafts quoting a 9-digit invoice number
rng = np.random.default_rng(1402)
def draft_digits(invoice, penalty, T, rng):
    seen = set(int(c) for c in invoice)
    out = []
    for c in invoice:
        c = int(c)
        z = np.full(10, 2.0)
        z[c] = rng.normal(10.0, 1.0)
        rival = (c + rng.integers(1, 10)) % 10
        z[rival] = z[c] - rng.uniform(3.0, 6.0)
        if penalty != 1.0:
            z = CH.penalty_ctrl(z, list(seen | set(out)), penalty)
        p = softmax(z, T)
        out.append(int(CH.draw(p, rng.random())))
    return "".join(map(str, out))
invoices = ["".join(str(d) for d in rng.integers(0, 10, 9)) for _ in range(400)]
res = {}
for pen in (1.0, 1.15):
    r2 = np.random.default_rng(77)
    bad = sum(draft_digits(inv, pen, 0.6, r2) != inv for inv in invoices)
    res[pen] = bad
    say(f"  400 synthetic drafts, T = 0.6, repeat penalty {pen}: {bad} drafts with a changed invoice digit"
        " (correct digit logit ~ N(10, 1), one rival 3 to 6 below, eight others at 2)")
summary["copy_bad"] = {str(k): v for k, v in res.items()}
# expected per-digit error with gap distribution (analytic, Monte Carlo over the same model)
r3 = np.random.default_rng(5)
err = {1.0: [], 1.15: []}
for _ in range(20000):
    zcv = r3.normal(10.0, 1.0); gap = r3.uniform(3.0, 6.0)
    for pen in (1.0, 1.15):
        z = np.full(10, 2.0); z[0] = zcv; z[1] = zcv - gap
        if pen != 1.0:
            z = CH.penalty_ctrl(z, [0], pen)
        err[pen].append(1 - softmax(z, 0.6)[0])
e1, e2 = np.mean(err[1.0]), np.mean(err[1.15])
say(f"  per-digit error (rival unseen, mean over the gap model): {e1:.5f} without penalty, {e2:.5f} with 1.15")
say(f"  nine digits: P(at least one wrong) = 1 - (1-e)^9 = {1-(1-e1)**9:.4f} vs {1-(1-e2)**9:.4f}")
summary["copy_digit_err"] = [round(e1, 5), round(e2, 5)]

# ------------------------------------------------------------------------------------------------
say(""); say("D. Logit bias")
for b in (2.0, -2.0, -100.0):
    say(f"  bias {b:+}: odds against every other token multiplied by e^{b:+} = {math.exp(b):.4g}")
vocab = ["Yes", " Yes", "yes", " yes", "YES", "No", " No"]
zd = np.array([3.0, 3.4, 1.0, 1.2, -1.0, 2.0, 2.5])
p0 = softmax(zd)
pb = softmax(CH.logit_bias(zd, {0: False}))
say(f"  ban only 'Yes': p(any yes-form) {sum(p0[:5]):.4f} -> {sum(pb[:5]):.4f}; ' Yes' (leading space) carries {pb[1]:.4f}")
pb2 = softmax(CH.logit_bias(zd, {i: False for i in range(5)}))
say(f"  ban all five spellings: p(yes-form) {sum(pb2[:5]):.4f}; ' No' {pb2[6]:.4f}")

# ------------------------------------------------------------------------------------------------
say(""); say("E. What a seed fixes: same uniform u, logits perturbed by one bfloat16 unit")
pA = softmax(Z, 0.7)
r4 = np.random.default_rng(9)
ulp = 2.0 ** (math.floor(math.log2(6.0)) - 7)
flips_s, flips_g, n_trial = 0, 0, 20000
for _ in range(n_trial):
    noise = r4.choice([-1.0, 0.0, 1.0], size=Z.size) * ulp
    pB = softmax(Z + noise, 0.7)
    u = r4.random()
    flips_s += CH.draw(pA, u) != CH.draw(pB, u)
    flips_g += int(np.argmax(Z)) != int(np.argmax(Z + noise))
say(f"  bfloat16 unit at |z| in [4, 8): 2^(2-7) = {ulp}")
say(f"  seeded sampling at T = 0.7: token changed in {flips_s} of {n_trial} trials ({flips_s/n_trial:.4f}); greedy: {flips_g}")
bound = []
for _ in range(2000):
    noise = r4.choice([-1.0, 0.0, 1.0], size=Z.size) * ulp
    bound.append(np.abs(np.cumsum(pA) - np.cumsum(softmax(Z + noise, 0.7)))[:-1].sum())
say(f"  the draw changes only when u lands between a cumulative boundary F_k and its moved copy F'_k:"
    f" P(change) <= sum_k |F_k - F'_k|, mean {np.mean(bound):.4f} here")
say(f"  the gap between Z's top two logits is 0.6, far above one unit, so greedy never flips")
summary["seeded_flip"] = flips_s / n_trial

# ------------------------------------------------------------------------------------------------
say(""); say("F. Greedy decoding under different reduction orders (toy float32/bfloat16 model, executed)")
t0 = time.time()
m = DT.ToyRNNLM()
N_PROMPTS, N_TOK = 100, 1000
prompts = [[int(a), int(b), int(c)] for a, b, c in np.random.default_rng(31).integers(0, m.V, (N_PROMPTS, 3))]
base = [m.greedy(p, N_TOK, 1) for p in prompts]
rep = [m.greedy(p, N_TOK, 1) for p in prompts]
same_rep = sum(a == b for a, b in zip(base, rep))
say(f"  model: vocab {m.V}, hidden {m.d}, bfloat16 hidden state, partial sums and logits; {N_PROMPTS} prompts x {N_TOK} greedy tokens")
say(f"  same reduction (1 chunk) run twice: {same_rep} of {N_PROMPTS} sequences identical")
div = {}
for splits in (2, 4, 8):
    other = [m.greedy(p, N_TOK, splits) for p in prompts]
    fd = [DT.first_divergence(a, b) for a, b in zip(base, other)]
    ident = sum(x is None for x in fd)
    d_ = [x for x in fd if x is not None]
    div[splits] = fd
    say(f"  1 chunk vs {splits} chunks: {ident} of {N_PROMPTS} identical; first divergence median {int(np.median(d_)) if d_ else '-'},"
        f" earliest {min(d_) if d_ else '-'}, latest {max(d_) if d_ else '-'}")
m32 = DT.ToyRNNLM(precision="fp32")
b32 = [m32.greedy(p, N_TOK, 1) for p in prompts[:40]]
o32 = [m32.greedy(p, N_TOK, 4) for p in prompts[:40]]
id32 = sum(a == b for a, b in zip(b32, o32))
say(f"  float32 throughout, 1 vs 4 chunks, first 40 prompts: {id32} of 40 identical")
summary["div_identical"] = {str(k): sum(x is None for x in v) for k, v in div.items()}
summary["div_median"] = {str(k): int(np.median([x for x in v if x is not None])) for k, v in div.items() if any(x is not None for x in v)}
# per-step flip rate and the survival model
F_, G_, D_ = [], [], []
for p in prompts[:30]:
    f, g, d = DT.per_step_flips(m, p, N_TOK, 1, 4)
    F_.append(f); G_.append(g); D_.append(d)
F_ = np.concatenate(F_); G_ = np.concatenate(G_); D_ = np.concatenate(D_)
q = float(F_.mean()); ties = float((G_ == 0).mean())
say(f"  per step (30 prompts x {N_TOK} steps, same state, 1 vs 4 chunks): flip rate q = {q:.4f}; exact ties after bfloat16 rounding {ties:.4f}; q/ties = {q/ties:.2f}")
say(f"  median largest logit difference between the two orders {np.median(D_):.4f} (one bfloat16 unit at |z| in [8,16) is 2^(3-7) = {2**-4})")
say(f"  share of steps with a top-2 gap below one unit but above zero: {float(((G_ > 0) & (G_ < 2**-4)).mean()):.4f}")
med = math.log(2) / q
say(f"  survival model P(identical after n) = (1 - q)^n: median n = ln 2 / q = {med:.1f}")
fd4 = div[4]
surv = []
for n in (10, 25, 50, 100, 200, 500, 1000):
    obs = sum(1 for x in fd4 if x is None or x >= n) / N_PROMPTS
    pred = DT.survival_model(q, n)
    surv.append((n, obs, pred))
    say(f"    n = {n:4d}: observed {obs:.2f}, model {pred:.3f}")
with open(os.path.join(OUT, "divergence.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["n"] + [f"observed_{s}" for s in (2, 4, 8)] + ["model_q"])
    for n in range(0, N_TOK + 1, 10):
        w.writerow([n] + [sum(1 for x in div[s] if x is None or x >= n) / N_PROMPTS for s in (2, 4, 8)] + [DT.survival_model(q, n)])
def period(seq, start=500, max_p=250):
    t = seq[start:]
    for pp in range(1, max_p):
        if all(t[i] == t[i + pp] for i in range(len(t) - pp)):
            return pp
    return None
pers = [period(b) for b in base]
never = [i for i, x in enumerate(fd4) if x is None]
looped = sum(1 for i in never if pers[i] is not None)
from collections import Counter
say(f"  sequences in a repeating loop from token 500: {sum(x is not None for x in pers)} of {N_PROMPTS} (periods {dict(Counter(x for x in pers if x))});"
    f" of the {len(never)} never-divergent sequences {looped} are loops")
summary["q"] = round(q, 4); summary["ties"] = round(ties, 4)
say(f"  section F time {time.time()-t0:.0f} s [measured, varies by run; outputs above do not]")

# ------------------------------------------------------------------------------------------------
say(""); say("G. The price of batch invariance (figures copied from S-0198, Qwen3-8B on one GPU, 1,000 sequences)")
t_def, t_naive, t_opt = 26.0, 55.0, 42.0
say(f"  default vLLM {t_def:.0f} s; batch-invariant unoptimised {t_naive:.0f} s ({t_naive/t_def:.2f}x); with improved attention {t_opt:.0f} s ({t_opt/t_def:.2f}x)")
share = 0.02
say(f"  Aldermoor assumption: replay jobs are {share:.0%} of the node's output tokens; run batch-invariant they take {share*t_opt/t_def:.2%} of node time"
    f" vs {(t_opt/t_def):.2f} x 100% = {t_opt/t_def:.0%} if every job ran that way")
summary["bi_ratio"] = round(t_opt / t_def, 3)

# ------------------------------------------------------------------------------------------------
say(""); say("H. Templates and reasoning in history")
msgs = [{"role": "system", "content": "Route the notice."}, {"role": "user", "content": "Notice text"}]
r1 = TM.render(TM.CHATML, msgs, bos_token="<|bos|>")
r2 = "<|bos|>" + r1          # an engine that also adds BOS
h1 = hashlib.sha256(r1.encode()).hexdigest()[:12]; h2 = hashlib.sha256(r2.encode()).hexdigest()[:12]
say(f"  rendered ChatML {len(r1)} characters, digest {h1}; engine adds a second BOS: {len(r2)} characters, digest {h2}")
say(f"  rendered without the generation prompt ends {TM.render(TM.CHATML, msgs, add_generation_prompt=False)[-14:]!r}: the model is asked to continue the user turn")
R, n = 800, 10
extra = BU.retained_reasoning_tokens(n, R)
say(f"  knowledge assistant: {R} reasoning tokens a turn (case ledger), {n} turns: extra prompt tokens if kept = R n(n-1)/2 = {R} x 45 = {extra:,}")
say(f"  at the frontier tier's USD 10 per million uncached input tokens: USD {extra*10/1e6:.2f} a session")
per_turn = 1200 + R
say(f"  32,768-token window, 2,000-token system prompt, 1,200 visible tokens a turn: {BU.turns_until_full(32768, 2000, 1200)} turns without kept reasoning,"
    f" {BU.turns_until_full(32768, 2000, per_turn)} with it")
summary["retained_reasoning"] = extra

# ------------------------------------------------------------------------------------------------
say(""); say("I. Context budget for the triage persona")
num_ctx, prompt_mean, out_budget = 8192, 1100, 512 + 64
say(f"  num_ctx {num_ctx}; mean notice prompt {prompt_mean} tokens (case ledger); max_tokens = reasoning budget 512 + JSON 64 = {out_budget}")
say(f"  headroom for long notices: {num_ctx - prompt_mean - out_budget:,} tokens; the longest notice that fits is {num_ctx - out_budget:,} prompt tokens")

# ------------------------------------------------------------------------------------------------
say(""); say("J. Constrained decoding")
ex, z = CO.exact_conditional(CO.TWO_STEP, CO.VALID_TWO_STEP)
lm = CO.local_masking(CO.TWO_STEP, CO.VALID_TWO_STEP)
say(f"  two-step toy: valid paths A a_ok (0.6 x 0.1 = 0.06) and B b_ok (0.4 x 0.9 = 0.36); valid mass {z:.2f}")
say(f"  exact conditional: A {ex[('A','a_ok')]:.4f}, B {ex[('B','b_ok')]:.4f}; step-by-step masking: A {lm[('A','a_ok')]:.4f}, B {lm[('B','b_ok')]:.4f}"
    f" (A over-weighted {lm[('A','a_ok')]/ex[('A','a_ok')]:.2f}x)")
g = CO.TriageGrammar()
cj = {}
for style in ("fraction", "percent"):
    toks, lost = CO.greedy_constrained(CO.toy_model(style), g)
    resu = CO.enumerate_outputs(CO.toy_model(style), g)
    cd = CO.confidence_distribution(resu)
    flagged = sum(p for p, lm_ in resu.values() if lm_ > 0.5)
    qd = {}
    for t_, (p, _) in resu.items():
        qq = CO.parse(t_)["queue"]; qd[qq] = qd.get(qq, 0) + p
    say(f"  prompt asks for {style}: greedy output {''.join(toks)}")
    say(f"    mass lost per step {[round(x, 2) for x in lost]}")
    say(f"    P(confidence_pct = 0) = {cd.get(0, 0):.3f}; P(>= 80) = {sum(v for k, v in cd.items() if k >= 80):.3f};"
        f" outputs with a step losing > 0.5 of the mass: {flagged:.3f}; P(queue = gst_demand) = {qd['gst_demand']:.2f}")
    cj[style] = {"greedy": "".join(toks), "lost": lost, "conf": {str(k): v for k, v in cd.items()}, "flagged": flagged}
with open(os.path.join(OUT, "constrained.json"), "w") as f:
    json.dump(cj, f, indent=1)
summary["conf0"] = {k: round(v["conf"].get("0", 0), 3) for k, v in cj.items()}

# ------------------------------------------------------------------------------------------------
say(""); say("K. What reasoning costs on a laptop and on a serverless price")
ch9 = open(os.path.join(ROOT, "runs", "ch09", "derived.txt")).read()
mrate = re.search(r"48 GB M5 Pro\s+gpt-oss-20b\s+ctx\s+0: .* planning\s+([0-9.]+)", ch9)
rate = float(mrate.group(1))
say(f"  gpt-oss-20b planning decode on the 48 GB M5 Pro at empty context: {rate} tok/s (runs/ch09/derived.txt)")
for toks in (650, 512, 150):
    say(f"  {toks} reasoning tokens: {BU.reasoning_seconds(toks, rate):.1f} s before the first JSON token")
calls, out_price = 400_000, 0.60
say(f"  {calls:,} notices a month x 650 reasoning tokens x USD {out_price} per million = USD {calls*650*out_price/1e6:,.0f}; visible JSON 30 tokens = USD {calls*30*out_price/1e6:,.1f}")
say(f"  reasoning share of output tokens at the API default: 650 / 680 = {650/680:.1%}")

# ------------------------------------------------------------------------------------------------
say(""); say("L. Saffron generation profiles: lint of the personas as written, then version 2")
schemas = json.load(open(os.path.join(ROOT, "runs", "ch12", "triage_schemas.json")))
def read_modelfile(path):
    t = open(path).read()
    params = dict(re.findall(r"PARAMETER (\w+) (\S+)", t))
    sysm = re.search(r'SYSTEM """(.*?)"""', t, re.S).group(1)
    return params, sysm
mf = os.path.join(ROOT, "local", "ollama", "modelfiles")
tp, tsys = read_modelfile(os.path.join(mf, "triage.Modelfile"))
dp, dsys = read_modelfile(os.path.join(mf, "drafter.Modelfile"))
def num(v):
    return float(v) if "." in v else int(v)
v1_triage = PR.GenerationProfile(
    persona="saffron/triage:v1", engine="ollama", engine_version="0.40.17", model_digest="(model lock)",
    template_digest="(model lock)", task="routing",
    sampler={k: num(v) for k, v in tp.items() if k in PR.SAMPLER_KEYS},
    max_tokens=int(tp["num_predict"]), num_ctx=int(tp["num_ctx"]),
    reasoning={"model_reasons": True, "expected_tokens": 650}, schema_id="triage v1", schema=schemas["v1"], system_prompt=tsys,
    expected_output_tokens=64, expected_prompt_tokens=1100)
v1_drafter = PR.GenerationProfile(
    persona="saffron/drafter:v1", engine="ollama", engine_version="0.40.17", model_digest="(model lock)",
    template_digest="(model lock)", task="drafting",
    sampler={k: num(v) for k, v in dp.items() if k in PR.SAMPLER_KEYS},
    max_tokens=int(dp["num_predict"]), num_ctx=int(dp["num_ctx"]), system_prompt=dsys,
    expected_output_tokens=260, expected_prompt_tokens=2500)
for prof in (v1_triage, v1_drafter):
    say(f"  {prof.persona}:")
    for rule, msg in PR.lint(prof):
        say(f"    FAIL {rule}: {msg}")
TRIAGE_V2_PROMPT = ('You route Indian tax notices for Saffron Ledger. Read the notice and reply with JSON only, with exactly '
                    'these fields: "queue": one of "gst_refund", "gst_demand", "tds_mismatch", "income_tax", "other"; '
                    '"urgent": true or false; "confidence_pct": an integer from 0 to 100; "notice_ref": the notice reference '
                    'if one is printed (four capital letters and six digits), otherwise leave the field out. Never add text outside the JSON.')
v2_triage = PR.GenerationProfile(
    persona="saffron/triage:v2", engine="ollama", engine_version="0.40.17", model_digest="(model lock)",
    template_digest="(model lock)", task="routing",
    sampler={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 0,
             "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 7},
    max_tokens=576, num_ctx=8192, stop=[],
    reasoning={"model_reasons": True, "effort": "low (request field think)", "budget": 512}, schema_id="triage v1", schema=schemas["v1"],
    system_prompt=TRIAGE_V2_PROMPT, expected_output_tokens=64, expected_prompt_tokens=1100)
v2_drafter = PR.GenerationProfile(
    persona="saffron/drafter:v2", engine="ollama", engine_version="0.40.17", model_digest="(model lock)",
    template_digest="(model lock)", task="drafting",
    sampler={"temperature": 0.6, "top_k": 0, "top_p": 0.9, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 0,
             "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 11},
    max_tokens=400, num_ctx=8192, system_prompt=dsys, expected_output_tokens=260, expected_prompt_tokens=2500)
for prof in (v2_triage, v2_drafter):
    fails = PR.lint(prof)
    say(f"  {prof.persona}: {len(fails)} lint failures; fingerprint {prof.fingerprint()}")
    with open(os.path.join(OUT, "profiles", prof.persona.split("/")[1].replace(":", "-") + ".yaml"), "w") as f:
        f.write(PR.to_yaml(prof))
summary["v1_triage_fails"] = [r for r, _ in PR.lint(v1_triage)]
summary["v2_fingerprints"] = {p.persona: p.fingerprint() for p in (v2_triage, v2_drafter)}
stored = {"queue": "gst_demand", "urgent": False, "confidence_pct": 85}
for rerun in ({"queue": "gst_demand", "urgent": False, "confidence_pct": 85},
              {"queue": "gst_demand", "urgent": False, "confidence_pct": 80},
              {"queue": "gst_refund", "urgent": False, "confidence_pct": 55}):
    say(f"  replay {rerun}: {PR.replay_compare(stored, rerun, ['queue', 'urgent'])}")

with open(os.path.join(OUT, "derived.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print("written", OUT)
