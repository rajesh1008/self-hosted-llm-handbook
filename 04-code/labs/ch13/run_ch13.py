"""Lab 13.1 (tier T0): MLX quantisation formats, lazy evaluation, the MLX-versus-llama.cpp belief, two-Mac arithmetic.

Run from 04-code/:  python3 labs/ch13/run_ch13.py
Outputs: runs/ch13/derived.txt, layer.csv, tiny.csv, recipes.csv, belief.csv, summary.json
Everything runs on CPU with NumPy. Section B's timings are measured and vary by run. Nothing here ran MLX.
"""
import csv, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
import numpy as np
from shlh.mlxq import quant as MQ, lazy as LZ, dist as DS
from shlh.gguf import quants as Q, mix as X
from shlh.token.tinylm import TinyLM
from shlh.mac import capacity as M
from shlh.synth import mac_data as MD

OUT = os.path.join(CODE, "runs", "ch13"); os.makedirs(OUT, exist_ok=True)
L = []; S = {}
def say(s=""):
    L.append(s)
def wcsv(name, head, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)

# ============================================================== A. affine quantisation by hand
say("A. MLX AFFINE QUANTISATION OF ONE GROUP BY HAND (8 weights, 4 bits; no 16-bit rounding)")
g = np.array([0.12, -0.31, 0.05, 0.47, -0.08, 0.22, -0.40, 0.18])
s, beta, q, wh = MQ.affine_group(g, 4)
say(f"  weights {g.tolist()}")
say(f"  beta = min = {beta:.2f}; scale s = (max - min) / 15 = ({g.max():.2f} - ({beta:.2f})) / 15 = {s:.6f}")
say(f"  q = round((w - beta) / s) = {q.tolist()}")
say(f"  w_hat = s*q + beta = {[round(float(x), 4) for x in wh]}")
err = wh - g
say(f"  errors {[round(float(x), 4) for x in err]}; max |error| {np.abs(err).max():.4f} <= s/2 = {s/2:.4f}; endpoints exact: {abs(err[g.argmin()]) < 1e-12} (min), {abs(err[g.argmax()]) < 1e-12} (max)")
say("  bits per weight with 16-bit scale and bias, b + 32/g:")
bpw_rows = []
for b in (2, 3, 4, 5, 6, 8):
    say("    " + f"{b}-bit: " + ", ".join(f"g{gs} {MQ.affine_bpw(b, gs):.3f}" for gs in (32, 64, 128)))
    bpw_rows += [(b, gs, MQ.affine_bpw(b, gs)) for gs in (32, 64, 128)]
say(f"  mxfp4 {MQ.BPW['mxfp4']} (E2M1 + 8-bit shared exponent per 32); nvfp4 {MQ.BPW['nvfp4']} (E2M1 + E4M3 scale per 16); GGUF Q4_K 4.5, Q4_0 4.5, Q8_0 8.5")
say(f"  memory: Qwen3.6-35B-A3B (35e9 parameters) at 4-bit g64 = 35e9 x 4.5 / 8 = {35e9*4.5/8/1e9:.2f} GB; g32 = {35e9*5/8/1e9:.2f} GB; g128 = {35e9*4.25/8/1e9:.2f} GB")

# ============================================================== B. lazy evaluation
say("")
say("B. LAZY EVALUATION: WHAT A TIMER MEASURES, AND PEAK MEMORY AT LOAD (toy on NumPy)")
rng = np.random.default_rng(13)
t = LZ.Tracker()
Wm = LZ.LazyArray.leaf(t, rng.standard_normal((1024, 1024)).astype(np.float32))
x = LZ.LazyArray.leaf(t, rng.standard_normal((1024, 256)).astype(np.float32))
t0 = time.perf_counter()
y = x
for _ in range(8):
    y = (Wm @ y).tanh() + x
t_build = time.perf_counter() - t0
nodes = LZ.graph_size(y)
t0 = time.perf_counter(); y.evaluate(); t_eval = time.perf_counter() - t0
flops = 8 * 2 * 1024 * 1024 * 256
say(f"  8 layers of y = tanh(W y) + x with W 1,024 x 1,024 and y 1,024 x 256: graph of {nodes} nodes")
say(f"  'timing' without evaluation: {t_build*1e6:.0f} us; with evaluate(): {t_eval*1e3:.1f} ms for {flops/1e9:.2f} GFLOP"
    f" ({flops/t_eval/1e9:.1f} GFLOP/s on this CPU); ratio {t_eval/t_build:,.0f}x  [measured, varies by run]")
say(f"  buffers materialised by evaluate(): {t.ops_run} op outputs; peak bytes alive {t.peak/1e6:.1f} MB (toy keeps every intermediate)")
S["lazy_ratio"] = t_eval / t_build
pc = [r * n for _, kind, _, r, n in X.DenseShape("8B", 128256, 4096, 32, 14336, 32, 8, 128).tensors()]
eager = LZ.init_then_load_peak(pc, 4, 2, lazy=False); lazy = LZ.init_then_load_peak(pc, 4, 2, lazy=True)
say(f"  8B-class model ({sum(pc)/1e9:.3f}e9 parameters): eager float32 init then 16-bit load peaks at {eager/1e9:.2f} GB;"
    f" lazy init peaks at {lazy/1e9:.2f} GB; ratio {lazy/eager:.3f}")
big = max(pc)
say(f"  eager peak = 4 bytes x P + 2 bytes x largest tensor ({big/1e6:.0f}M params) = {(4*sum(pc)+2*big)/1e9:.2f} GB; lazy = 2 x P = {2*sum(pc)/1e9:.2f} GB")

# ============================================================== C. one synthetic layer
say("")
say("C. ONE SYNTHETIC LAYER (512 x 1,024, Chapter 12's layer): OUTPUT ERROR BY FORMAT, NO CALIBRATION")
rl = np.random.default_rng(1211)
n_in, n_out, T = 1024, 512, 2048
W = rl.standard_t(5, (n_out, n_in)) * 0.02
seed_acts = np.random.default_rng(99)
scale_true = np.exp(seed_acts.normal(0, 0.5, n_in)); oidx = rl.choice(n_in, 10, replace=False); scale_true[oidx] *= 20.0
Xtest = rl.normal(0, 1, (T, n_in)) * scale_true
fmts = []
for b in (3, 4, 5, 6, 8):
    for gs in (32, 64, 128):
        fmts.append((f"MLX affine {b}-bit g{gs}", MQ.affine_bpw(b, gs), lambda w, b=b, gs=gs: MQ.affine(w, b, gs)))
fmts += [("MLX mxfp4", 4.25, MQ.mxfp4), ("MLX nvfp4", 4.5, MQ.nvfp4)]
for tname in ("Q8_0", "Q6_K", "Q4_K", "Q4_0", "IQ4_NL", "Q3_K"):
    f = Q.QUANTISERS[tname]
    fmts.append((f"GGUF {tname}", Q.bits_per_weight(tname), (lambda w, f=f, tname=tname: f(w) if tname == "Q8_0" else f(w, None))))
lrows = []
for name, bpw, f in fmts:
    wq = f(W)
    lrows.append((name, round(bpw, 4), round(Q.rel_error(W, wq), 5), round(Q.output_error(W, wq, Xtest), 5)))
lrows.sort(key=lambda r: (r[1], r[3]))
for r in lrows:
    say(f"  {r[0]:24s} {r[1]:6.3f} bpw  weight err {r[2]:.4f}  output err {r[3]:.4f}")
wcsv("layer.csv", ["format", "bpw", "weight_err", "output_err"], lrows)
lr = {r[0]: r for r in lrows}
say(f"  at 4.5 bpw: MLX 4-bit g64 {lr['MLX affine 4-bit g64'][3]:.4f}, GGUF Q4_K {lr['GGUF Q4_K'][3]:.4f}, GGUF Q4_0 {lr['GGUF Q4_0'][3]:.4f}, nvfp4 {lr['MLX nvfp4'][3]:.4f}")
say(f"  group size at 4 bits: g32 {lr['MLX affine 4-bit g32'][3]:.4f} (5.0 bpw), g64 {lr['MLX affine 4-bit g64'][3]:.4f}, g128 {lr['MLX affine 4-bit g128'][3]:.4f} (4.25 bpw)")
say(f"  one more bit at g64: 4 -> 5 bits error ratio {lr['MLX affine 4-bit g64'][3]/lr['MLX affine 5-bit g64'][3]:.2f} (rule of thumb 2.0 per bit in rms)")
S["layer"] = {r[0]: r[3] for r in lrows}

# ============================================================== D. tiny trained model end to end
say("")
say("D. THE TINY TRAINED MODEL OF CHAPTER 12, QUANTISED END TO END (vocab 128, d 256, hidden 256)")
rm = np.random.default_rng(1212)
Vm = 128
P = np.zeros((Vm, Vm))
for i in range(Vm):
    perm = rm.permutation(Vm); wz = 1 / np.arange(1, Vm + 1) ** 1.3; P[i, perm] = wz / wz.sum()
seq = [0]; cum = P.cumsum(1); u = rm.random(45001)
for k in range(45000):
    seq.append(int(np.searchsorted(cum[seq[-1]], u[k])))
seq = np.array(seq)
tr_x, tr_y = seq[:30000], seq[1:30001]; te_x, te_y = seq[35000:45000], seq[35001:45001]
tiny = TinyLM(Vm, d=256, hidden=256, seed=3)
tiny.train(tr_x, tr_y, steps=120, lr=0.01)
def logprobs(m):
    z = m.forward(te_x); z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))
lp0 = logprobs(tiny); p0 = np.exp(lp0)
base = {k: v.copy() for k, v in tiny.params().items()}
tfmts = [("MLX affine 4-bit g32", 5.0, lambda w: MQ.affine(w, 4, 32)), ("MLX affine 4-bit g64", 4.5, lambda w: MQ.affine(w, 4, 64)),
         ("MLX affine 4-bit g128", 4.25, lambda w: MQ.affine(w, 4, 128)), ("MLX affine 3-bit g64", 3.5, lambda w: MQ.affine(w, 3, 64)),
         ("MLX affine 6-bit g64", 6.5, lambda w: MQ.affine(w, 6, 64)), ("MLX affine 8-bit g64", 8.5, lambda w: MQ.affine(w, 8, 64)),
         ("MLX mxfp4", 4.25, MQ.mxfp4), ("MLX nvfp4", 4.5, MQ.nvfp4),
         ("GGUF Q4_K", 4.5, lambda w: Q.q4_k(w, None)), ("GGUF Q4_0", 4.5, lambda w: Q.q4_0w(w, None)),
         ("GGUF Q8_0", 8.5, lambda w: Q.q8_0(w)[0]), ("GGUF Q3_K", 3.4375, lambda w: Q.q3_k(w, None))]
trows = []
for name, bpw, f in tfmts:
    for k, w in base.items():
        mat = w.T if k in ("W1", "W2") else w
        qm = f(mat)
        getattr(tiny, k)[...] = qm.T if k in ("W1", "W2") else qm
    lp = logprobs(tiny); pq = np.exp(lp)
    kl = (p0 * (lp0 - lp)).sum(1)
    same = float((p0.argmax(1) == pq.argmax(1)).mean())
    trows.append((name, bpw, round(float(kl.mean()), 6), round(float(np.quantile(kl, 0.99)), 5), round(same, 4)))
    for k, v in base.items():
        getattr(tiny, k)[...] = v
trows.sort(key=lambda r: (r[1], r[2]))
for r in trows:
    say(f"  {r[0]:24s} {r[1]:6.3f} bpw  mean KLD {r[2]:.6f}  p99 KLD {r[3]:.5f}  same top-1 {r[4]:.2%}")
wcsv("tiny.csv", ["format", "bpw", "mean_kld", "p99_kld", "same_top1"], trows)
tr = {r[0]: r for r in trows}
say(f"  KLD ratio MLX 4-bit g64 / GGUF Q4_K = {tr['MLX affine 4-bit g64'][2]/tr['GGUF Q4_K'][2]:.2f}; g32 / g64 = {tr['MLX affine 4-bit g32'][2]/tr['MLX affine 4-bit g64'][2]:.2f}; g128 / g64 = {tr['MLX affine 4-bit g128'][2]/tr['MLX affine 4-bit g64'][2]:.2f}")
S["tiny"] = {r[0]: r[2] for r in trows}

# ============================================================== E. mixed recipes
say("")
say("E. MIXED-BIT RECIPES OF mlx_lm.convert ON TWO DENSE SHAPES (16-bit norms; group 64)")
S8 = X.DenseShape("8B-class", 128256, 4096, 32, 14336, 32, 8, 128)
S70 = X.DenseShape("70B-class", 128256, 8192, 80, 28672, 64, 8, 128)
rrows = []
for sh in (S8, S70):
    for rec in [None] + list(MQ.RECIPES):
        bpw, n = MQ.plan_bpw(sh, rec, bits=4, group=64)
        label = rec or "uniform 4-bit g64"
        rrows.append((sh.name, label, round(bpw, 4), round(bpw * n / 8 / 1e9, 2)))
        say(f"  {sh.name:9s} {label:18s} {bpw:6.4f} bpw  {bpw*n/8/1e9:6.2f} GB")
wcsv("recipes.csv", ["shape", "recipe", "bpw", "gb"], rrows)
n8 = S8.n_params()
hi = sum(r * n for _, k, i, r, n in S8.tensors() if k != "norm" and MQ.recipe_bits("mixed_4_6", k, i, 32) == 6)
say(f"  hand check, 8B mixed_4_6: high-bit tensors {hi/1e6:.1f}M of {n8/1e6:.1f}M parameters ({hi/n8:.1%}); "
    f"bpw ~ 4.5 + 2 x {hi/n8:.4f} = {4.5 + 2*hi/n8:.4f} (norms at 16 bits add a little)")
layers_more = sum(MQ.use_more_bits(i, 32) for i in range(32))
say(f"  use_more_bits selects {layers_more} of 32 layers (same rule as llama.cpp's Q4_K_M, Chapter 12: 4.8944 bpw on this shape)")
S["mixed_4_6_8b"] = [r for r in rrows if r[0] == "8B-class" and r[1] == "mixed_4_6"][0][2]

# ============================================================== F. the belief: MLX is always faster than llama.cpp
say("")
say("F. 'MLX IS ALWAYS FASTER THAN LLAMA.CPP ON A MAC': STEP-TIME ARITHMETIC")
P3 = 3.09e9   # Qwen2.5-Coder-3B parameters (model card); tied embeddings, so the head is read every step
BW = 800      # M2 Ultra, GB/s (Apple; Chapter 9 data)
w45 = P3 * 4.5 / 8
ideal = w45 / (BW * 1e9)
say(f"  Qwen2.5-Coder-3B at 4.5 bits: {w45/1e9:.3f} GB; ideal step on 800 GB/s = {ideal*1e3:.2f} ms -> ceiling {1/ideal:.0f} tok/s")
rep = {"MLX": 230, "MLC-LLM": 190, "llama.cpp": 150, "Ollama (upper end)": 40}
brows = []
for k, v in rep.items():
    step = 1 / v
    brows.append((k, v, round(step * 1e3, 2), round(v * ideal, 3), round((step - ideal) * 1e3, 2)))
    say(f"  {k:18s} reported ~{v} tok/s: step {step*1e3:.2f} ms = {v*ideal:.1%} of the 4.5-bit ceiling; time above ideal read {(step-ideal)*1e3:.2f} ms")
say("  the paper (S-0191) used each runtime's own format (MLX mixed 3/4/6/8-bit; GGUF 4/5/8/16-bit unspecified per run): bits differ,")
for b in (3.0, 4.5, 8.5):
    st = P3 * b / 8 / (BW * 1e9)
    say(f"    at {b} bits the ideal step is {st*1e3:.2f} ms (ceiling {1/st:.0f} tok/s)")
kv = 2 * 36 * 2 * 128 * 2
say(f"  KV cache of Qwen2.5-3B: 2 x 36 layers x 2 KV heads x 128 x 2 B = {kv:,} B/token; at 32,768 tokens {kv*32768/1e9:.3f} GB")
st32 = (w45 + kv * 32768) / (BW * 1e9)
say(f"  ceiling at 32k context: ({w45/1e9:.3f} + {kv*32768/1e9:.3f}) GB / 800 GB/s = {st32*1e3:.2f} ms -> {1/st32:.0f} tok/s;"
    f" reported llama.cpp 1.2 tok/s = {1.2*st32:.2%} of it")
fixed_mlx = 1 / 230 - ideal; fixed_cpp = 1 / 150 - ideal
fixed_cpp_ch9 = 5.83e-3
say(f"  overhead per step if both read 4.5-bit weights at full bandwidth: MLX {fixed_mlx*1e3:.2f} ms, llama.cpp {fixed_cpp*1e3:.2f} ms"
    f" (Chapter 9 inferred 5.83 ms for llama.cpp Q4_0 on M2 Ultra from the community table)")
say("  projected on the 40-core M5 Max (614 GB/s) with those overheads, 4.5-bit weights, empty context:")
prow = []
for name, active in (("3B dense", 3.09e9), ("8B dense", 8.0e9), ("Qwen3.6-35B-A3B (3B active + shared)", None), ("31B dense", 30.7e9), ("70B dense", 70e9)):
    if active is None:
        mm = [m for m in MD.MODELS if m.name == "Qwen3.6-35B-A3B"][0]
        wb = mm.read_bytes("MLX 4-bit (g64)", 1)
    else:
        wb = active * 4.5 / 8
    idl = wb / 614e9
    a = 1 / (idl + fixed_mlx); b_ = 1 / (idl + fixed_cpp)
    prow.append((name, round(wb / 1e9, 2), round(1 / idl), round(a), round(b_), round(a / b_, 2)))
    say(f"    {name:38s} reads {wb/1e9:6.2f} GB: ceiling {1/idl:5.0f}; MLX-overhead {a:5.0f}; llama.cpp-overhead {b_:5.0f}; ratio {a/b_:.2f}")

say("  review additions:")
q36 = [m for m in MD.MODELS if m.name == "Qwen3.6-35B-A3B"][0]
rq36 = q36.read_bytes("MLX 4-bit (g64)", 1)
fixed_oll = 1 / 40 - ideal
for ctx in (0, 8192, 32768):
    rd_ = rq36 + 20480 * ctx
    st_ = rd_ / 614e9
    a, b_, o = 1 / (st_ + fixed_mlx), 1 / (st_ + fixed_cpp), 1 / (st_ + fixed_oll)
    say(f"    Qwen3.6-35B-A3B at {ctx:>6,} tokens: read {rd_/1e9:.3f} GB = {st_*1e3:.2f} ms; MLX-like {a:.0f}, llama.cpp-like {b_:.0f} (ratio {a/b_:.2f}), Ollama-like ({fixed_oll*1e3:.2f} ms overhead) {o:.0f} tok/s")
w70b = 70e9 * 4.5 / 8 / 614e9
for label, fm, fc in (("fixed overhead", fixed_mlx, fixed_cpp), ("per-layer overhead (x 80/36)", fixed_mlx * 80 / 36, fixed_cpp * 80 / 36)):
    say(f"    70B dense, {label}: MLX {fm*1e3:.2f} ms, llama.cpp {fc*1e3:.2f} ms -> ratio {(w70b+fc)/(w70b+fm):.3f}")
say("  padding cost as a share of the batching gain (three requests at 2,000, 4,000 and 30,000 tokens):")
for nm, wgb, kvb in (("70B-class", 70e9 * 4.5 / 8, 327680), ("Qwen2.5-3B", P3 * 4.5 / 8, 36864)):
    toks = [2000, 4000, 30000]
    unb = sum(wgb + kvb * x for x in toks); bat = wgb + kvb * sum(toks); pad = wgb + kvb * 3 * max(toks)
    say(f"    {nm}: unbatched {unb/1e9:.2f} GB, batched {bat/1e9:.2f} GB, padded {pad/1e9:.2f} GB -> padding loses {(pad-bat)/(unb-bat):.0%} of the gain")
wcsv("belief.csv", ["model", "gb_read", "ceiling", "with_mlx_overhead", "with_llamacpp_overhead", "ratio"], prow)
S["belief_ratio_70b"] = prow[-1][5]; S["belief_ratio_3b"] = prow[0][5]

# ============================================================== G. Saffron coder persona: conversions compared
say("")
say("G. SAFFRON CODER PERSONA (Qwen3.6-35B-A3B) ON THE M5 MAX 128 GB PILOT: WHICH CONVERSION")
mm = [m for m in MD.MODELS if m.name == "Qwen3.6-35B-A3B"][0]
for nm, bits in (("MLX 4-bit (g64)", 4.5), ("MLX 4-bit (g32)", 5.0), ("MLX 4-bit (g128)", 4.25), ("MLX 8-bit (g64)", 8.5), ("MLX 6-bit (g64)", 6.5)):
    M.MAC_FORMATS.setdefault(nm, bits)
for nm in ("MLX 4-bit (g128)", "MLX 4-bit (g64)", "MLX 4-bit (g32)", "MLX 6-bit (g64)", "MLX 8-bit (g64)"):
    wgb = mm.weight_bytes(nm) / 1e9
    f = M.fit(mm, nm, 128, 32768, 1)
    c0 = M.decode_ceiling(mm, nm, 614, 0, 1)[0]; c32 = M.decode_ceiling(mm, nm, 614, 32768, 1)[0]
    say(f"  {nm:18s} weights {wgb:6.2f} GB; fits at 32k: {f.verdict}; decode ceiling {c0:5.0f} tok/s empty, {c32:5.0f} at 32k; planning (x0.791) {0.791*c32:4.0f} at 32k")
say(f"  g32 vs g64: +{35*0.5/8:.2f} GB of scales and biases; the layer error falls by {lr['MLX affine 4-bit g64'][3]/lr['MLX affine 4-bit g32'][3]:.2f}x and tiny-model KLD by {tr['MLX affine 4-bit g64'][2]/tr['MLX affine 4-bit g32'][2]:.2f}x")

# ============================================================== H. two Macs
say("")
say("H. TWO MACS ON ONE MODEL (tensor parallel vs pipeline; parameters, not measurements)")
for nm, hid, lay, wgb in (("70B-class", 8192, 80, 70e9 * 4.5 / 8), ("8B-class", 4096, 32, 8e9 * 4.5 / 8)):
    for gbps, lat in ((80, 10), (80, 50), (10, 50)):
        tp = DS.tp_comm_per_token(hid, lay, 2, 2, gbps, lat)
        pp = DS.pp_comm_per_token(hid, 2, 2, gbps, lat)
        one = DS.decode_time(wgb, 614, 1)
        two = DS.decode_time(wgb, 614, 2, tp["t_total_s"])
        say(f"  {nm} 2 x M5 Max, link {gbps} Gb/s, latency {lat} us: TP {tp['allreduces']} all-reduces, {tp['bytes']/1e3:.0f} kB,"
            f" bandwidth {tp['t_bandwidth_s']*1e3:.3f} ms + latency {tp['t_latency_s']*1e3:.2f} ms; step one Mac {one*1e3:.1f} ms vs TP two {two*1e3:.1f} ms;"
            f" PP adds {pp['t_total_s']*1e3:.3f} ms per token but no speed-up for one stream")
say("  a model too large for one Mac: Qwen3.5-397B-A17B at MLX 4-bit (g64)")
q397 = [m for m in MD.MODELS if m.name == "Qwen3.5-397B-A17B"][0]
wq = q397.weight_bytes("MLX 4-bit (g64)"); rq = q397.read_bytes("MLX 4-bit (g64)", 1)
lim = M.gpu_limit_gb(128) - 1.0
say(f"    weights {wq/1e9:.1f} GB; 128 GB M5 Max GPU limit 96 GB less 1 GB overhead = {lim:.0f} GB per machine -> {math.ceil(wq/1e9/lim)} machines in a pipeline;"
    f" M5 Ultra 512 GB limit {M.gpu_limit_gb(512):.0f} GB -> 1 machine")
st = rq / 614e9
say(f"    batch-1 decode reads {rq/1e9:.2f} GB per token in total; a 3-stage pipeline reads it stage after stage: {st*1e3:.1f} ms + 2 hops (0.012 ms each at 80 Gb/s, 10 us) -> {1/(st+2*0.012e-3):.0f} tok/s ceiling, no faster than one machine with enough memory")
say(f"  break-even latency for 70B TP on two Macs: saving {(70e9*4.5/8/614e9/2)*1e3:.1f} ms per step / 320 latency steps = {(70e9*4.5/8/614e9/2)/320*1e6:.0f} us per step")

# ============================================================== I. long contexts: rotating and quantised KV caches
say("")
say("I. LONG CONTEXTS IN mlx-lm: ROTATING CACHE, QUANTISED CACHE, PREFILL CHUNK (70B-class GQA shape and Qwen3.6-35B-A3B)")
kv70 = 2 * 80 * 8 * 128 * 2
say(f"  70B-class cache per token, BF16: 2 x 80 layers x 8 KV heads x 128 x 2 B = {kv70:,} B")
for ctx in (4096, 32768, 131072):
    say(f"    {ctx:>7,} tokens: BF16 {kv70*ctx/1e9:7.3f} GB; 8-bit g64 (8.5/16) {kv70*ctx*8.5/16/1e9:7.3f} GB; 4-bit g64 (4.5/16) {kv70*ctx*4.5/16/1e9:7.3f} GB")
w70 = 70e9 * 4.5 / 8
for ctx in (32768, 131072):
    for lab_, f in (("BF16", 1.0), ("8-bit", 8.5 / 16), ("4-bit", 4.5 / 16)):
        step = (w70 + kv70 * ctx * f) / 614e9
        say(f"    decode ceiling on M5 Max at {ctx:,} with {lab_} cache: ({w70/1e9:.2f} + {kv70*ctx*f/1e9:.2f}) GB / 614 GB/s = {step*1e3:.1f} ms -> {1/step:.1f} tok/s")
say(f"  rotating cache --max-kv-size 4096: ideal steady-state payload {kv70*4096/1e9:.3f} GB; generic Python factory keeps four initial positions, chunked prefill can exceed the logical window, and model-specific factories may differ")
qkv = 2 * 10 * 2 * 256 * 2
say(f"  Qwen3.6-35B-A3B: 10 full-attention layers x 2 KV heads x 256 x 2 (K,V) x 2 B = {qkv:,} B/token; 32k = {qkv*32768/1e9:.3f} GB; the 30 DeltaNet layers hold a fixed state")
for heads, name in ((64, "70B-class"), (16, "Qwen3.6-35B-A3B (16 query heads assumed)")):
    for chunk in (2048, 512):
        sc = heads * chunk * 32768 * 2
        say(f"  prefill score matrix, {name}, chunk {chunk} vs 32,768 cached tokens, one layer, 2 B per score: {heads} x {chunk} x 32,768 x 2 = {sc/1e9:.2f} GB")

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(L) + "\n")
json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
print("\n".join(L))
