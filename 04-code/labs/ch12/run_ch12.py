"""Lab 12.1 (tier T0): GGUF, block quantisation, preset mixes, importance matrices and constrained decoding,
checked in a Linux container with NumPy.

Run from 04-code/:  python3 labs/ch12/run_ch12.py
Outputs: runs/ch12/{derived.txt, gguf_dump.txt, bpw.csv, mix.csv, typemap.csv, readme_kld.csv, layer.csv,
         tiny.csv, kv.csv, ubatch.csv, schema_lint.txt, summary.json, tiny-q4_0.gguf (small synthetic file)}

EXECUTED here: a GGUF file written from the specification and read back; q8_0 and q4_0 quantised, packed
into their 18- and 34-byte blocks and unpacked; the bits-per-weight table from ggml's block structs; the
preset mixes of llama-quant.cpp applied to an 8B-class shape and checked against llama.cpp's published
bits-per-weight table; a synthetic linear layer and a tiny trained model quantised with and without an
importance matrix; KV-cache, ubatch and constrained-decoding arithmetic. COPIED, not run here: the
llama.cpp tables of KLD (S-0163) and of sizes and speeds (S-0164); hardware for the
speed table unstated). SYNTHETIC: the layer, the tiny model and its data, every Saffron, Nilgiri and
Aldermoor figure. Nothing here ran llama.cpp, LM Studio or a Mac.
"""
import csv, hashlib, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
import numpy as np
from shlh.gguf import format as G, quants as Q, mix as X, grammar as GR
from shlh.token.tinylm import TinyLM
from shlh.mac import capacity as M
from shlh.synth import mac_data as D

OUT = os.path.join(CODE, "runs", "ch12"); os.makedirs(OUT, exist_ok=True)
L = []; say = L.append
GB, GiB = 1e9, 2 ** 30
summary = {}


def wcsv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ================================================================ B (first: the table everything uses)
say("B. BITS PER WEIGHT FROM THE BLOCK STRUCTS (bytes per block x 8 / weights per block; ggml-common.h)")
rows = []
for name, (b, n) in Q.LAYOUT.items():
    rows.append((name, n, b, round(Q.bits_per_weight(name), 4)))
    say(f"  {name:8} {n:4} weights in {b:4} bytes  = {Q.bits_per_weight(name):7.4f} bits per weight")
wcsv("bpw.csv", ["type", "weights_per_block", "bytes_per_block", "bits_per_weight"], rows)
say("  Q4_K: 2 fp16 (d, dmin) + 12 bytes of 6-bit scales/mins + 128 bytes of 4-bit values = 144 bytes per 256")
say("  Q6_K: 128 + 64 bytes of 6-bit values + 16 int8 scales + 1 fp16 = 210 bytes per 256 -> 6.5625")
say("  KV cache q8_0 = 34 bytes per 32 values (1.0625 bytes each); q4_0 = 18 per 32 (0.5625): confirms Chapter 11")

# ================================================================ C. one q4_0 block by hand
say("")
say("C. ONE Q4_0 BLOCK BY HAND (bit-exact reference algorithm)")
blk = np.array([0.12, -0.31, 0.05, 0.47, -0.08, 0.22, -0.64, 0.18, 0.02, -0.15, 0.39, -0.27, 0.09, 0.33, -0.05, 0.11,
                -0.42, 0.26, 0.07, -0.19, 0.55, -0.02, 0.14, -0.36, 0.29, 0.01, -0.11, 0.44, -0.23, 0.16, 0.08, -0.48])
deq, qv, dd = Q.q4_0(blk[None, :])
mx = blk[np.abs(blk).argmax()]
say(f"  largest magnitude element (signed) max = {mx:+.2f}; d = max / -8 = {mx / -8:+.6f}; stored fp16 d = {dd[0]:+.8f}")
say(f"  q = min(15, trunc(x/d + 8.5)); value = (q - 8) * d. Levels run from {(0 - 8) * dd[0]:+.4f} (q=0) to {(15 - 8) * dd[0]:+.4f} (q=15)")
for j in (0, 3, 6, 20, 31):
    say(f"    x[{j:2}] = {blk[j]:+.2f}  x/d = {blk[j] / dd[0]:+7.3f}  q = {qv[0, j]:2d}  -> {deq[0, j]:+.4f}  error {deq[0, j] - blk[j]:+.4f}")
err = deq[0] - blk
say(f"  max |error| = {np.abs(err).max():.4f} (bound |d|/2 = {abs(dd[0]) / 2:.4f} for values inside the level range); RMS error = {np.sqrt((err ** 2).mean()):.4f}")
packed = Q.pack_q4_0(qv, dd)
say(f"  packed block: {len(packed)} bytes = 2 (fp16 d) + 16 (two 4-bit values per byte); first 6 bytes {packed[:6].hex(' ')}")
assert len(packed) == 18 and np.allclose(Q.unpack_q4_0(packed, 1), deq)
d8, q8, s8 = Q.q8_0(blk[None, :])
say(f"  same block in q8_0: d = {s8[0]:.6f}, max |error| = {np.abs(d8[0] - blk).max():.5f}, RMS {np.sqrt(((d8[0] - blk) ** 2).mean()):.5f}")
say(f"  error ratio q4_0 / q8_0 (max): {np.abs(err).max() / np.abs(d8[0] - blk).max():.1f}; four more bits predict 2^4 = 16")
say("  what a minimum buys: a block with every weight in [0, 0.6]. Q4_0: d = 0.6/-8 = -0.075, only levels q = 0..8 (9 of 16) fall in range;"
    f" uniform RMS 0.075/sqrt(12) = {0.075 / math.sqrt(12):.4f}. Scale and minimum: step 0.6/15 = 0.04, RMS {0.04 / math.sqrt(12):.4f}; squared error falls "
    f"{(0.075 / 0.04) ** 2:.2f}x = {math.log((0.075 / 0.04) ** 2, 4):.2f} bits by the quarter-per-bit rule")
summary["q4_0_block"] = {"d": float(dd[0]), "max_err": float(np.abs(err).max()), "rms": float(np.sqrt((err ** 2).mean()))}

# ================================================================ A. a GGUF file
say("")
say("A. A GGUF FILE WRITTEN FROM THE SPEC AND READ BACK (synthetic two-tensor-type model)")
rng = np.random.default_rng(20261128)
Vt, dt, ht = 64, 256, 256
tens_f = {"token_embd.weight": rng.normal(0, 0.05, (Vt, dt)), "blk.0.ffn_up.weight": rng.normal(0, 0.05, (ht, dt)),
          "blk.0.ffn_down.weight": rng.normal(0, 0.05, (dt, ht)), "output_norm.weight": np.ones(dt),
          "output.weight": rng.normal(0, 0.05, (Vt, dt))}
TT = {"token_embd.weight": "Q4_0", "blk.0.ffn_up.weight": "Q4_0", "blk.0.ffn_down.weight": "Q4_0",
      "output_norm.weight": "F32", "output.weight": "Q8_0"}
infos, deq_mem = [], {}
for name, w in tens_f.items():
    t = TT[name]
    if t == "F32":
        data = w.astype("<f4").tobytes(); dims = (w.shape[0],); deq_mem[name] = w
    else:
        w2 = w.reshape(-1, w.shape[-1])
        if t == "Q4_0":
            dq, q, d = Q.q4_0(w2); data = Q.pack_q4_0(q, d)
        else:
            dq, q, d = Q.q8_0(w2); data = Q.pack_q8_0(q, d)
        deq_mem[name] = dq; dims = (w.shape[1], w.shape[0])     # ne[0] = row length first
    infos.append(G.TensorInfo(name, dims, G.TYPE_ID[t], data=data))
TEMPLATE = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}<|assistant|>"
meta = {"general.architecture": "shlh-tiny", "general.name": "shlh tiny synthetic", "general.alignment": 32,
        "general.quantization_version": 2, "shlh-tiny.context_length": (G.UINT64, 4096),
        "shlh-tiny.embedding_length": (G.UINT64, dt), "shlh-tiny.block_count": (G.UINT64, 1),
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": [f"<t{i}>" for i in range(Vt)],
        "tokenizer.chat_template": TEMPLATE}
gpath = os.path.join(OUT, "tiny-q4_0.gguf")
G.write(gpath, meta, infos)
g = G.read(gpath)
raw = open(gpath, "rb").read()
dump = []
dump.append(f"file {os.path.basename(gpath)}: {len(raw):,} bytes; sha256 {hashlib.sha256(raw).hexdigest()}")
dump.append(f"first 24 bytes: {raw[:24].hex(' ')}")
dump.append(f"  magic {raw[:4]!r}  version {g.version}  tensor_count {len(g.tensors)}  metadata_kv_count {len(g.metadata)}")
for k, (vt, v, et) in g.metadata.items():
    shown = (f"[{len(v)} x {G.TYPE_NAMES[et]}] {v[:3]}..." if vt == G.ARRAY else repr(v))
    dump.append(f"  kv  {k:34} {G.TYPE_NAMES[vt]:8} {shown[:70]}")
for t in g.tensors:
    dump.append(f"  tensor {t.name:24} dims {str(t.dims):12} {t.type_name:5} offset {t.offset:7,}  bytes {t.nbytes:7,}")
dump.append(f"header + metadata + tensor infos + padding = {g.header_bytes:,} bytes (padding {g.padding_bytes}); tensor data {g.data_bytes:,} bytes")
open(os.path.join(OUT, "gguf_dump.txt"), "w").write("\n".join(dump) + "\n")
for line in dump:
    say("  " + line)
ok = True
for t in g.tensors:
    n_blocks = t.n_elements // G.GGML_TYPES[t.type_id][1]
    if t.type_name == "Q4_0":
        back = Q.unpack_q4_0(t.data, n_blocks).reshape(deq_mem[t.name].shape)
    elif t.type_name == "Q8_0":
        back = Q.unpack_q8_0(t.data, n_blocks).reshape(deq_mem[t.name].shape)
    else:
        back = np.frombuffer(t.data, dtype="<f4").astype(np.float64)
    ok &= bool(np.allclose(back, deq_mem[t.name]))
say(f"  every tensor dequantised from the file's bytes equals the in-memory dequantisation: {ok}")
assert ok
rows_inv, bpw_file = G.inventory(g)
say(f"  inventory: " + "; ".join(f"{k} {v[0]} tensors {v[1]:,} weights {v[2]:,} bytes" for k, v in rows_inv.items())
    + f"; tensor-data bits per weight {bpw_file:.4f}")
md1 = G.metadata_digest(g)
meta2 = dict(meta); meta2["tokenizer.chat_template"] = TEMPLATE.replace("<|end|>", "<|eot|>")
gpath2 = os.path.join(OUT, "_tmp_template_changed.gguf")
G.write(gpath2, meta2, infos)
g2 = G.read(gpath2); raw2 = open(gpath2, "rb").read(); os.remove(gpath2)
wdig = lambda gg: hashlib.sha256(b"".join(t.data for t in gg.tensors)).hexdigest()
say(f"  change one string in the chat template: file sha256 changes {hashlib.sha256(raw).hexdigest() != hashlib.sha256(raw2).hexdigest()}, "
    f"metadata digest changes {md1 != G.metadata_digest(g2)}, tensor-data digest changes {wdig(g) != wdig(g2)}")
say(f"  so a file hash catches a template change but cannot say which part changed; the two digests can")
summary["gguf"] = {"bytes": len(raw), "header": g.header_bytes, "data": g.data_bytes, "bpw": bpw_file}

# ================================================================ D. preset mixes
say("")
say("D. PRESET MIXES ON AN 8B-CLASS DENSE SHAPE, CHECKED AGAINST LLAMA.CPP'S PUBLISHED TABLE (S-0164)")
S8 = X.DenseShape("8B-class (vocab 128,256; hidden 4,096; 32 layers; FFN 14,336; 32/8 heads x 128; untied)",
                  128256, 4096, 32, 14336, 32, 8, 128)
S70 = X.DenseShape("70B-class (vocab 128,256; hidden 8,192; 80 layers; FFN 28,672; 64/8 heads x 128; untied)",
                   128256, 8192, 80, 28672, 64, 8, 128)
SSM = X.DenseShape("small tied (vocab 151,936; hidden 1,024; 28 layers; FFN 3,072; 16/8 heads x 128; tied)",
                   151936, 1024, 28, 3072, 16, 8, 128, tied=True)
README = {"Q8_0": 8.5008, "Q6_K": 6.5633, "Q5_K_M": 5.7036, "Q4_K_M": 4.8944, "Q4_K_S": 4.6672, "IQ4_XS": 4.4597,
          "Q3_K_M": 3.9960}
say(f"  {S8.name}: {S8.n_params():,} parameters (illustrative shape)")
mixrows = []
for p, ref in README.items():
    s = X.summary(X.plan(S8, p))
    mixrows.append((p, "8B-class", s["params"], s["bytes"], round(s["bpw"], 4), ref))
    say(f"  {p:7} computed {s['bpw']:.4f} bits/weight, {s['bytes'] / GiB:6.3f} GiB   published {ref:.4f}   difference {s['bpw'] - ref:+.4f}")
    assert abs(s["bpw"] - ref) < 0.0005, p
q4km = X.summary(X.plan(S8, "Q4_K_M"))
say("  Q4_K_M on the 8B-class shape, by type: " + "; ".join(
    f"{t} {v[0]} tensors, {v[1] / 1e9:.3f}B weights, {v[2] / GiB:.3f} GiB" for t, v in sorted(q4km["by_type"].items())))
nm = sum(X.use_more_bits(i, 32) for i in range(32))
say(f"  use_more_bits(i, 32) is true for {nm} of 32 layers: i < 4, i >= 28, and i = 6, 9, ..., 27")
q6p = q4km["by_type"]["Q6_K"][1] / q4km["params"]
say(f"  check by hand: {q6p:.4f} of weights at 6.5625 and the rest at 4.5 (F32 norms negligible): "
    f"{q6p:.4f} x 6.5625 + {1 - q6p:.4f} x 4.5 = {q6p * 6.5625 + (1 - q6p) * 4.5:.4f}")
for shp in (S70, SSM):
    for p in ("Q4_K_M", "Q8_0", "Q4_K_PURE"):
        s = X.summary(X.plan(shp, p))
        mixrows.append((p, shp.name.split(" (")[0], s["params"], s["bytes"], round(s["bpw"], 4), ""))
    a = X.summary(X.plan(shp, "Q4_K_M"))
    say(f"  {shp.name}: {a['params'] / 1e9:.3f}B params; Q4_K_M {a['bpw']:.4f} bits/weight, {a['bytes'] / GiB:.2f} GiB")
s_small = X.summary(X.plan(SSM, "Q4_K_M"))
emb_share = SSM.vocab * SSM.hidden / SSM.n_params()
say(f"  in the small tied model the embedding is {emb_share:.1%} of the weights and is stored once, at Q6_K, so the "
    f"'4-bit' preset averages {s_small['bpw']:.2f} bits")
wcsv("mix.csv", ["preset", "shape", "params", "bytes", "bpw_computed", "bpw_published"], mixrows)
tm = [(r[0], r[1], r[2]) for r in X.plan(S8, "Q4_K_M") if r[1] != "norm"]
wcsv("typemap.csv", ["tensor", "kind", "type"], tm)
say(f"  Chapter 11's Worked problem 11.4 bounded Q4_K_M at 5.0 bits (ratio to 4.5-bit formats 5.0/4.5 = {5 / 4.5:.3f}, engine share >= 1.93/1.111 = {1.93 / (5 / 4.5):.2f}); "
    f"at 4.8944 the ratio is {4.8944 / 4.5:.3f} and the engine share {1.93 / (4.8944 / 4.5):.2f} (that model is MoE; its own tensor table settles the exact figure)")
extra = (sum(r[3] for r in X.plan(S8, "Q4_K_M") if r[2] == "Q6_K" and r[1] in ("attn_v", "ffn_down")))
say(f"  cost of use_more_bits on the 8B shape: {extra / 1e6:,.1f}M weights x 2.0625 extra bits = {extra * 2.0625 / 8 / GB:.2f} GB")
summary["mix"] = {"Q4_K_M_8B": q4km["bpw"], "Q4_K_M_70B": X.summary(X.plan(S70, "Q4_K_M"))["bpw"],
                  "Q4_K_M_small_tied": s_small["bpw"]}

# ================================================================ E. speed table (copied) and implied bandwidth
say("")
say("E. LLAMA.CPP'S SIZE AND SPEED TABLE FOR AN 8B MODEL (COPIED FROM S-0164; HARDWARE NOT STATED)")
SPEED = [("IQ1_S", 2.0042, 1.87, 79.73), ("IQ2_XXS", 2.3824, 2.23, 79.86), ("Q2_K_S", 2.9697, 2.78, 90.01),
         ("IQ3_XXS", 3.2548, 3.04, 73.95), ("Q3_K_M", 3.9960, 3.74, 71.68), ("IQ4_XS", 4.4597, 4.17, 77.51),
         ("Q4_K_M", 4.8944, 4.58, 71.93), ("Q5_K_M", 5.7036, 5.33, 67.23), ("Q6_K", 6.5633, 6.14, 58.67),
         ("Q8_0", 8.5008, 7.95, 50.93), ("F16", 16.0005, 14.96, 29.17)]
for t, bpw, size, tg in SPEED:
    bw = size * GiB * tg / GB
    say(f"  {t:8} {bpw:7.4f} bpw {size:6.2f} GiB  tg128 {tg:6.2f} tok/s  -> weights read {bw:6.1f} GB/s")
f16bw = 14.96 * GiB * 29.17 / GB
say(f"  If decode were bandwidth-bound at the F16 rate ({f16bw:.0f} GB/s), IQ1_S would run at {f16bw * GB / (1.87 * GiB):.0f} tok/s; "
    f"it ran at 79.73. Below about 4.5 bits the table stops scaling with bytes")
summary["speed_implied_bw"] = {t: size * GiB * tg / GB for t, bpw, size, tg in SPEED}

# ================================================================ F. KLD: a rule and the published numbers
say("")
say("F. HOW KLD SHOULD SCALE WITH BITS, AND HOW IT DID (LLAMA 3 8B, WIKITEXT-2, COPIED FROM S-0163)")
KLD = [("q8_0", 8.5008, 7.96, 0.001355), ("q6_K", 6.5633, 6.14, 0.005452), ("q4_K_M", 4.8944, 4.58, 0.031273),
       ("q4_0", round(4.34 * 8 * GiB / 8.030261248e9, 4), 4.34, 0.071940), ("q2_K", 3.1593, 2.96, 0.445132)]
F16FLOOR = 0.000551
say(f"  floor: the f16 row's KLD {F16FLOOR} comes from storing the reference logits in 16 bits")
base = [k for k in KLD if k[0] == "q4_K_M"][0]
krows = []
for t, bpw, size, kld in KLD:
    pred = base[3] * 2 ** (-2 * (bpw - base[1]))
    krows.append((t, bpw, size, kld, round(pred, 6), round(kld / pred, 2)))
    say(f"  {t:7} {bpw:6.4f} bpw  measured {kld:.6f}  rule 0.031273 x 2^(-2(b - 4.8944)) = {pred:.6f}  measured/rule {kld / pred:5.2f}")
wcsv("readme_kld.csv", ["type", "bpw", "size_gib", "kld", "rule", "ratio"], krows)
q40 = [k for k in KLD if k[0] == "q4_0"][0]
say(f"  q4_0's bits per weight from its file size: 4.34 GiB x 8 / 8.030B = {q40[1]:.4f} (its output matrix is not 4-bit)")
say(f"  floor removed: anchor {base[3] - F16FLOOR:.6f}; " + "; ".join(
    f"{t} rule {(base[3] - F16FLOOR) * 2 ** (-2 * (bpw - base[1])) + 0:.6f} ratio {(kld - F16FLOOR) / ((base[3] - F16FLOOR) * 2 ** (-2 * (bpw - base[1]))):.2f}"
    for t, bpw, size, kld in KLD if t != "q4_K_M"))
say(f"  q4_0 has {1 - q40[2] / base[2]:.1%} fewer bytes than q4_K_M and {q40[3] / base[3]:.2f} times its KLD; the rule predicts "
    f"{2 ** (2 * (base[1] - q40[1])):.2f} times")
summary["kld_rule_ratio_q4_0"] = q40[3] / (base[3] * 2 ** (-2 * (q40[1] - base[1])))

# small-perturbation identity: KL(p||q) ~ 0.5 Var_p(delta)
rz = np.random.default_rng(7)
z = rz.normal(0, 3, 512); delta = rz.normal(0, 0.05, 512)
p = np.exp(z - z.max()); p /= p.sum(); q = np.exp(z + delta - (z + delta).max()); q /= q.sum()
klx = float((p * np.log(p / q)).sum()); var = float((p * delta ** 2).sum() - (p * delta).sum() ** 2)
say(f"  identity check on random logits (512 tokens, logit noise sd 0.05): KL = {klx:.6f}, half the p-weighted variance of the noise = {var / 2:.6f}")
summary["kl_identity"] = [klx, var / 2]

# ================================================================ G. a layer with outlier channels
say("")
say("G. ONE SYNTHETIC LINEAR LAYER (512 x 1,024): WEIGHT ERROR, OUTPUT ERROR, AND THE IMPORTANCE MATRIX")
rl = np.random.default_rng(1211)
n_in, n_out, T = 1024, 512, 2048
W = rl.standard_t(5, (n_out, n_in)) * 0.02
def acts(rng, out_idx, n):
    scale = np.exp(rng.normal(0, 0.5, n_in)); scale[out_idx] *= 20.0
    return rng.normal(0, 1, (n, n_in)) * scale, scale
oidx = rl.choice(n_in, 10, replace=False)
oidx2 = rl.choice(np.setdiff1d(np.arange(n_in), oidx), 10, replace=False)
seed_acts = np.random.default_rng(99)
scale_true = np.exp(seed_acts.normal(0, 0.5, n_in)); scale_true[oidx] *= 20.0
Xcal = rl.normal(0, 1, (T, n_in)) * scale_true
Xtest = rl.normal(0, 1, (T, n_in)) * scale_true
scale_mis = scale_true.copy(); scale_mis[oidx] /= 20.0; scale_mis[oidx2] *= 20.0
Xmis = rl.normal(0, 1, (T, n_in)) * scale_mis
imat = Q.importance(Xcal); imat_mis = Q.importance(Xmis)
say(f"  weights Student-t (5 d.f.) x 0.02; activations normal x per-channel scale (log-normal, sd 0.5), 10 of 1,024 channels x 20")
say(f"  importance (mean squared activation): median channel {np.median(imat):.2f}, outlier channels median {np.median(imat[oidx]):.0f}; "
    f"they carry {imat[oidx].sum() / imat.sum():.1%} of the total")
lrows = []
TYPES = ["Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_1", "IQ4_NL", "Q4_0", "Q3_K", "Q2_K"]
for t in TYPES:
    f = Q.QUANTISERS[t]
    w0 = f(W) if t == "Q8_0" else f(W, None)
    w1 = w0 if t == "Q8_0" else f(W, imat)
    w2 = w0 if t == "Q8_0" else f(W, imat_mis)
    r = (t, round(Q.bits_per_weight(t), 4), round(Q.rel_error(W, w0), 5), round(Q.output_error(W, w0, Xtest), 5),
         round(Q.output_error(W, w1, Xtest), 5), round(Q.output_error(W, w2, Xtest), 5), round(Q.rel_error(W, w1), 5))
    lrows.append(r)
    say(f"  {t:7} {r[1]:6.4f} bpw  weight err {r[2]:.4f}  output err: none {r[3]:.4f}  imatrix {r[4]:.4f}  wrong calibration {r[5]:.4f}"
        f"  (weight err with imatrix {r[6]:.4f})")
wcsv("layer.csv", ["type", "bpw", "weight_err", "out_err_none", "out_err_imatrix", "out_err_mismatch", "weight_err_imatrix"], lrows)
lr = {r[0]: r for r in lrows}
say(f"  imatrix gain at 4.5 bits: Q4_K {lr['Q4_K'][3] / lr['Q4_K'][4]:.2f}x, IQ4_NL {lr['IQ4_NL'][3] / lr['IQ4_NL'][4]:.2f}x, Q4_0 "
    f"{lr['Q4_0'][3] / lr['Q4_0'][4]:.2f}x lower output error; at 3.44 bits Q3_K {lr['Q3_K'][3] / lr['Q3_K'][4]:.2f}x")
say(f"  Q3_K with imatrix ({lr['Q3_K'][4]:.4f}) vs Q4_0 without ({lr['Q4_0'][3]:.4f}): fewer bits, "
    + ("lower" if lr['Q3_K'][4] < lr['Q4_0'][3] else "higher") + " output error")
say(f"  calibrated on the wrong channels, Q4_K's output error is {lr['Q4_K'][5] / lr['Q4_K'][3]:.2f} times the no-imatrix figure")
summary["layer"] = {r[0]: {"none": r[3], "imatrix": r[4], "mismatch": r[5]} for r in lrows}

# ================================================================ H. a tiny trained model end to end
say("")
say("H. A TINY TRAINED MODEL QUANTISED END TO END (vocab 128, d 256, hidden 256; synthetic Markov data)")
rm = np.random.default_rng(1212)
Vm = 128
P = np.zeros((Vm, Vm))
for i in range(Vm):
    perm = rm.permutation(Vm); wz = 1 / np.arange(1, Vm + 1) ** 1.3; P[i, perm] = wz / wz.sum()
seq = [0]
cum = P.cumsum(1)
u = rm.random(45001)
for k in range(45000):
    seq.append(int(np.searchsorted(cum[seq[-1]], u[k])))
seq = np.array(seq)
Htrue = float(-(P * np.log(P)).sum(1) @ (np.bincount(seq[:-1], minlength=Vm) / (len(seq) - 1)))
tr_x, tr_y = seq[:30000], seq[1:30001]
te_x, te_y = seq[35000:45000], seq[35001:45001]
t0 = time.time()
tiny = TinyLM(Vm, d=256, hidden=256, seed=3)
hist = tiny.train(tr_x, tr_y, steps=120, lr=0.01)
say(f"  trained 120 full-batch Adam steps in {time.time() - t0:.0f} s; train loss {hist[0]:.3f} -> {hist[-1]:.3f} nats; "
    f"true chain entropy {Htrue:.3f}")
def logprobs(m):
    z = m.forward(te_x); z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))
lp0 = logprobs(tiny); p0 = np.exp(lp0)
nll0 = float(-lp0[np.arange(len(te_y)), te_y].mean())
calX = tiny.E[tr_x[:4000]]
calH = np.maximum(calX @ tiny.W1, 0)
calU = calX + calH @ tiny.W2
imp = {"E": None, "W1": Q.importance(calX), "W2": Q.importance(calH), "U": Q.importance(calU)}
trows = []
base_params = {k: v.copy() for k, v in tiny.params().items()}
def quantise_model(t, use_imat):
    f = Q.QUANTISERS[t]
    for k, w in base_params.items():
        mat = w.T if k in ("W1", "W2") else w          # rows must be the contracted dimension
        qw = imp[k] if (use_imat and t != "Q8_0") else None
        qm = f(mat) if t == "Q8_0" else f(mat, qw)
        getattr(tiny, k)[...] = qm.T if k in ("W1", "W2") else qm
for t in TYPES:
    for use in (False, True):
        if t == "Q8_0" and use:
            continue
        quantise_model(t, use)
        lp = logprobs(tiny); pq = np.exp(lp)
        klv = (p0 * (lp0 - lp)).sum(1)
        nll = float(-lp[np.arange(len(te_y)), te_y].mean())
        same = float((p0.argmax(1) == pq.argmax(1)).mean())
        c0 = p0.argmax(1) == te_y; c1 = pq.argmax(1) == te_y
        flips = float((c0 != c1).mean())
        trows.append((t, "imatrix" if use else "none", round(Q.bits_per_weight(t), 4), round(float(klv.mean()), 6),
                      round(float(np.quantile(klv, 0.99)), 5), round(math.exp(nll) / math.exp(nll0), 5), round(same, 4), round(flips, 4)))
        r = trows[-1]
        say(f"  {t:7} {r[1]:8} {r[2]:6.4f} bpw  mean KLD {r[3]:.6f}  p99 KLD {r[4]:.5f}  PPL ratio {r[5]:.4f}  same top-1 {r[6]:.2%}  flips {r[7]:.2%}")
        for k, v in base_params.items():
            getattr(tiny, k)[...] = v
wcsv("tiny.csv", ["type", "imatrix", "bpw", "mean_kld", "p99_kld", "ppl_ratio", "same_top1", "flips"], trows)
tr = {(r[0], r[1]): r for r in trows}
say(f"  float model test PPL {math.exp(nll0):.3f} (exp of {nll0:.4f} nats)")
summary["tiny"] = {f"{a}|{b}": {"kld": r[3], "same": r[6], "flips": r[7]} for (a, b), r in tr.items()}
# does bits predict KLD?  rank check over the no-imatrix rows
nr = [r for r in trows if r[1] == "none"]
inv = [(a[0], b[0]) for a in nr for b in nr if a[2] > b[2] and a[3] > b[3]]
same_bits = [r for r in nr if abs(r[2] - 4.5) < 1e-9]
say(f"  pairs where more bits gave higher KLD (no imatrix): {inv if inv else 'none'}")
say("  at exactly 4.5 bits: " + ", ".join(f"{r[0]} {r[3]:.6f}" for r in same_bits)
    + f"; spread {max(r[3] for r in same_bits) / min(r[3] for r in same_bits):.2f}x")

# ================================================================ I. KV cache types and server memory
say("")
say("I. KV-CACHE TYPES AND HOW TWO SERVERS RESERVE MEMORY (Gemma 4 31B shape from Chapter 8)")
MODELS = {m.name: m for m in D.MODELS}
g31 = MODELS["Gemma 4 31B"]
kvrows = []
for nm_, bpe in (("f16", 2.0), ("q8_0", 34 / 32), ("q4_0", 18 / 32)):
    c32 = g31.attn.bytes_per_sequence(32768, bpe) / GB
    c128 = g31.attn.bytes_per_sequence(131072, bpe) / GB
    kvrows.append((nm_, bpe, round(c32, 3), round(c128, 3)))
    say(f"  cache type {nm_:5} {bpe:6.4f} bytes per element: one 32,768-token sequence {c32:6.3f} GB; one 131,072-token sequence {c128:6.3f} GB")
wcsv("kv.csv", ["cache_type", "bytes_per_element", "gb_32k", "gb_128k"], kvrows)
one = g31.attn.bytes_per_sequence(32768, 2) / GB
per_tok = (g31.attn.bytes_per_sequence(65536, 2) - g31.attn.bytes_per_sequence(32768, 2)) / 32768
slide = (g31.attn.bytes_per_sequence(32768, 2) - 32768 * per_tok) / GB   # the sliding part, fixed once the window is full
four = 4 * one
pool_big = (4 * slide * GB + 131072 * per_tok) / GB
pool_small = (4 * slide * GB + 32768 * per_tok) / GB
say(f"  split of one sequence's cache: sliding layers {slide:.3f} GB once the window (1,024) is full, plus {per_tok:,.0f} bytes per token on the global layers")
say(f"  Ollama, num_ctx 32768 and 4 parallel slots, each reserved (Chapter 11's rule): 4 x {one:.3f} = {four:.3f} GB")
say(f"  llama-server -c 131072 -np 4, one unified pool: 4 x {slide:.3f} (one window per sequence) + 131,072 x {per_tok:,.0f} B = {pool_big:.3f} GB, the same bytes")
say(f"  llama-server -c 32768 -np 4, one unified pool: 4 x {slide:.3f} + 32,768 x {per_tok:,.0f} B = {pool_small:.3f} GB, "
    f"but the four requests share 32,768 tokens between them")
say(f"  ratio {pool_small:.3f} / {four:.3f} = {pool_small / four:.3f}: the four sliding windows ({4 * slide:.3f} GB) are paid in both")
say("  (planning figures: the real engine's allocation for sliding layers per sequence is checked by Lab 12.2 Part C)")
summary["kv"] = {"f16_32k": one, "four_reserved": four, "pool_131k": pool_big, "pool_32k": pool_small, "slide": slide, "per_tok": per_tok}

# ================================================================ J. ubatch arithmetic
say("")
say("J. WHEN A PREFILL PASS IS BOUND BY WEIGHT READS OR BY COMPUTE (M5 Pro, Chapter 9 planning figures)")
bw = 307e9 * 0.791; F = 21.4e12
say(f"  effective bandwidth 0.791 x 307 = {bw / 1e9:.1f} GB/s; achieved prompt compute {F / 1e12:.1f} TFLOP/s (llama.cpp table, Chapter 9)")
urows = []
for nm_, Wb, Nact in (("8B dense, Q4_K_M", 8.030e9 * 4.8944 / 8, 8.03e9), ("Gemma 4 26B-A4B, 4.5-bit", 14.18e9, 3.8e9),
                      ("Qwen3.6-35B-A3B, 4.5-bit", 19.69e9, 3.0e9)):
    ustar = Wb * F / (2 * Nact * bw)
    for ub in (32, 128, 512):
        t_w = Wb / bw; t_c = 2 * Nact * ub / F
        urows.append((nm_, ub, round(t_w * 1e3, 2), round(t_c * 1e3, 2), round(ub / max(t_w, t_c), 0)))
    say(f"  {nm_:26} weights {Wb / GB:5.2f} GB, active {Nact / 1e9:4.1f}B: crossover ubatch u* = W x F / (2 N BW) = {ustar:5.0f} tokens")
    for ub in (32, 128, 512):
        t_w = Wb / bw; t_c = 2 * Nact * ub / F
        say(f"      ubatch {ub:3}: weight read {t_w * 1e3:6.1f} ms, compute {t_c * 1e3:6.1f} ms per pass -> at most {ub / max(t_w, t_c):6.0f} prompt tok/s")
wcsv("ubatch.csv", ["model", "ubatch", "weight_ms", "compute_ms", "prompt_tok_s_bound"], urows)
for E_, k_ in ((128, 8), (256, 8)):
    say(f"  share of {E_} experts (8 per token) touched by a pass of u tokens, 1 - (1 - {k_}/{E_})^u: " + ", ".join(
        f"u={u} {1 - (1 - k_ / E_) ** u:.3f}" for u in (8, 16, 32, 64, 128, 512)))
cov = 1 - (1 - 8 / 256) ** 32
tw = 19.69e9 / bw
say(f"  Qwen3.6-35B-A3B (256 experts, 8 routed) at ubatch 32: at most {cov:.3f} of the experts read; if experts were the whole file the read "
    f"would be {cov * tw * 1e3:.1f} ms and the bound {32 / (cov * tw):.0f} tok/s, against {512 / (2 * 3.0e9 * 512 / F):.0f} at 512 ({512 / (2 * 3.0e9 * 512 / F) / (32 / (cov * tw)):.1f}x)")

# ================================================================ K. constrained decoding and schema lint
say("")
say("K. CONSTRAINED DECODING BY HAND AND A SCHEMA LINT (synthetic probabilities)")
STEP = {(): {"gst": 0.30, "GST": 0.25, "tds": 0.25, "income": 0.05, "The": 0.15},
        ("gst",): {"_refund": 0.40, "_demand": 0.35, "_notice": 0.25},
        ("tds",): {"_mismatch": 0.90, "_notice": 0.10},
        ("income",): {"_tax": 0.95, "_notice": 0.05}}
sp = lambda pre: STEP.get(pre, {})
LABELS = [("gst", "_refund"), ("gst", "_demand"), ("tds", "_mismatch"), ("income", "_tax")]
ch, trace = GR.greedy_constrained(sp, LABELS)
sc = GR.label_scores(sp, LABELS)
say(f"  first step: allowed mass {trace[0][0]:.2f} of 1.00 (GST and The masked); chosen '{trace[0][1]}' with renormalised p {trace[0][2]:.3f}")
say(f"  greedy constrained output: {''.join(ch)}")
for l, v in sorted(sc.items(), key=lambda kv: -kv[1]):
    say(f"    P({''.join(l):13}) = {v:.4f}")
best = max(sc, key=sc.get)
say(f"  highest-probability label: {''.join(best)} ({sc[best]:.3f}) vs greedy's {''.join(ch)} ({sc[tuple(ch)]:.3f})")
summary["constrained"] = {"greedy": "".join(ch), "best": "".join(best), "scores": {"".join(k): v for k, v in sc.items()}}
TRIAGE_V0 = {"type": "object", "properties": {
    "queue": {"type": "string", "enum": ["gst_refund", "gst_demand", "tds_mismatch", "income_tax", "other"]},
    "urgent": {"type": "boolean"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "client_email": {"type": "string", "format": "email"},
    "notice_ref": {"type": "string", "pattern": "[A-Z]{4}[0-9]{6}"}},
    "required": ["queue", "urgent", "confidence"], "additionalProperties": False}
TRIAGE_V1 = {"type": "object", "properties": {
    "queue": {"type": "string", "enum": ["gst_refund", "gst_demand", "tds_mismatch", "income_tax", "other"]},
    "urgent": {"type": "boolean"},
    "confidence_pct": {"type": "integer", "minimum": 0, "maximum": 100},
    "notice_ref": {"type": "string", "pattern": "^[A-Z]{4}[0-9]{6}$"}},
    "required": ["queue", "urgent", "confidence_pct"], "additionalProperties": False}
lint = []
for nm_, sch in (("triage schema v0", TRIAGE_V0), ("triage schema v1", TRIAGE_V1)):
    iss = GR.lint_schema(sch)
    lint.append(f"{nm_}: {len(iss)} finding(s)")
    lint += [f"  {p}: [{r}] {m}" for p, r, m in iss]
open(os.path.join(OUT, "schema_lint.txt"), "w").write("\n".join(lint) + "\n")
for line in lint:
    say("  " + line)
bad = {"queue": "gst_refund", "urgent": False, "confidence": 1.7}
say(f"  an output the v0 grammar can admit if the bound is skipped: {json.dumps(bad)} -> validator: {GR.validate(bad, TRIAGE_V0)}")
summary["lint"] = {"v0": len(GR.lint_schema(TRIAGE_V0)), "v1": len(GR.lint_schema(TRIAGE_V1))}
json.dump({"v0": TRIAGE_V0, "v1": TRIAGE_V1}, open(os.path.join(OUT, "triage_schemas.json"), "w"), indent=1)

# ================================================================ L. case arithmetic
say("")
say("L. CASE ARITHMETIC (SYNTHETIC CASES; PUBLISHED QUANT FIGURES COPIED FROM S-0173)")
U = [("quantiser A (Unsloth)", 18.49, 0.0192), ("quantiser B (bartowski)", 19.77, 0.0182), ("quantiser C (AesSedai)", 20.62, 0.0096)]
for nm_, size, k in U:
    say(f"  Qwen3.5-35B-A3B 'Q4_K_M' from {nm_:24} {size:5.2f} GB  mean KLD {k:.4f}")
say(f"  same label: sizes differ by {20.62 - 18.49:.2f} GB ({20.62 / 18.49 - 1:.1%}); mean KLD differs {0.0192 / 0.0096:.1f} times")
for nm_, size, k in U:
    spare = 36.0 - size - MODELS["Qwen3.6-35B-A3B"].attn.bytes_per_sequence(30000, 2) / GB - 1.0
    say(f"    on a 48 GB laptop (36 GB GPU limit), with a 30,000-token cache "
        f"({MODELS['Qwen3.6-35B-A3B'].attn.bytes_per_sequence(30000, 2) / GB:.2f} GB, Qwen3.6 shape) and 1 GB overhead: spare {spare:5.2f} GB")
summary["case_files"] = U

json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
