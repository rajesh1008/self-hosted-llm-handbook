"""Lab 8.1 (tier T0): attention by hand, the KV cache, cached versus uncached decoding, KV bytes from real
configurations, arithmetic intensity, and decode/prefill time bounds for the three cases (synthetic).

Run from 04-code/:  python3 labs/ch08/run_ch08.py
Outputs: runs/ch08/{handworked.txt, equivalence.txt, timing.csv, kv_table.csv, kv32x16k.csv, roofline.csv,
         steptime.csv, derived.txt, summary.json}
Timings in timing.csv are measured on whatever CPU runs the lab and vary between runs; every other number is
deterministic arithmetic.
"""
import csv, json, os, platform, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.attn.attention import causal_attention, softmax, TinyDecoder, greedy, decode_flops, KVCache
from shlh.attn import kv as K
from shlh.synth import attn_configs as C

OUT = os.path.join(CODE, "runs", "ch08"); os.makedirs(OUT, exist_ok=True)
D = []
say = D.append
GB, GiB, MiB, KiB = 1e9, 2 ** 30, 2 ** 20, 2 ** 10

# A. Attention by hand --------------------------------------------------------------------------------------
X = np.array([[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]])
out, W = causal_attention(X, X, X)          # identity projections: Q = K = V = X
h = []
h.append("A. HAND-WORKED ATTENTION: 3 tokens, d = 4, Wq = Wk = Wv = identity, so Q = K = V = X")
h.append("X rows: " + "; ".join(str(list(map(int, r))) for r in X))
S = X @ X.T
h.append("dot products Q K^T: " + "; ".join(str(list(map(int, r))) for r in S))
h.append("scaled by 1/sqrt(4) = 0.5 and masked (future positions -inf):")
for i in range(3):
    h.append(f"  token {i+1}: scores {[round(float(S[i, j]) / 2, 3) for j in range(i + 1)]} -> weights {[round(float(W[i, j]), 4) for j in range(i + 1)]}")
for i in range(3):
    h.append(f"  output {i+1} = {[round(float(v), 4) for v in out[i]]}")
e = np.exp([0.5, 0.5, 1.0])
h.append(f"check row 3: exp(0.5) = {e[0]:.4f}, exp(1.0) = {e[2]:.4f}, sum {e.sum():.4f}; weights {e[0]/e.sum():.4f}, {e[0]/e.sum():.4f}, {e[2]/e.sum():.4f}")
h.append(f"check row 2: 1 / (1 + e) = {1/(1+np.e):.4f}, e / (1 + e) = {np.e/(1+np.e):.4f}")
# appending a fourth token leaves rows 1-3 unchanged (the reason a cache works)
X4 = np.vstack([X, [[0., 0., 1., 1.]]])
out4, W4 = causal_attention(X4, X4, X4)
h.append(f"append token 4 = [0, 0, 1, 1]: rows 1-3 of the output unchanged: {bool(np.allclose(out4[:3], out))}; "
         f"row 4 weights {[round(float(w), 4) for w in W4[3]]}")
# the same answer computed from a cache: only the new query against stored K, V
o_new, w_new = causal_attention(X4[3:4], X4, X4)
h.append(f"row 4 from one query against the cached K and V: equal to the full computation: {bool(np.allclose(o_new[0], out4[3]))}")
open(os.path.join(OUT, "handworked.txt"), "w").write("\n".join(h) + "\n")
D.extend(h)

# B. Cached versus uncached decoding give the same logits ------------------------------------------------------
say("")
say("B. CACHED AND UNCACHED DECODING (TinyDecoder: vocab 64, d 32, 2 layers, 4 query heads, 2 KV heads, random weights, seed 8)")
m = TinyDecoder()
prompt = [3, 14, 15, 9, 26, 5, 35, 8]
ids_c, z_c = greedy(m, prompt, 24, use_cache=True)
ids_u, z_u = greedy(m, prompt, 24, use_cache=False)
diff = max(float(np.abs(a - b).max()) for a, b in zip(z_c, z_u))
eq = [
    f"prompt {prompt}",
    f"cached   : {ids_c}",
    f"uncached : {ids_u}",
    f"same tokens: {ids_c == ids_u}; largest absolute logit difference over 24 steps: {diff:.2e}",
]
caches = m.new_caches(); m.forward(np.array(prompt + ids_c[:-1]), 0, caches)
L_ctx = caches[0].length
eq.append(f"cache after 8 + 23 positions: {L_ctx} positions per layer; K shape {caches[0].K.shape} (KV heads, positions, head_dim)")
eq.append(f"bytes if stored at BF16: {sum(c.nbytes(2) for c in caches):,} = 2 tensors x 2 layers x 2 KV heads x 8 dims x {L_ctx} positions x 2 bytes")
open(os.path.join(OUT, "equivalence.txt"), "w").write("\n".join(eq) + "\n")
D.extend("  " + s for s in eq)

# C. Work and time per decode step, with and without the cache -------------------------------------------------
say("")
say("C. WORK AND MEASURED TIME PER DECODE STEP (TinyDecoder d 128, 4 layers, 8 query heads, 2 KV heads, vocab 256)")
big = TinyDecoder(vocab=256, d_model=128, n_layers=4, n_heads=8, n_kv_heads=2, max_len=4200, seed=11)
rng = np.random.default_rng(5)
rows = []
for ctx in (64, 128, 256, 512, 1024, 2048, 4096):
    ids = rng.integers(0, 256, ctx + 1)
    caches = big.new_caches(); big.forward(ids[:ctx], 0, caches)
    t_c = []
    for _ in range(7):
        cc = [KVCache() for _ in range(4)]
        for l in range(4):
            cc[l].K, cc[l].V = caches[l].K.copy(), caches[l].V.copy()
        t0 = time.perf_counter(); big.forward(ids[ctx:ctx + 1], ctx, cc); t_c.append(time.perf_counter() - t0)
    reps = 3 if ctx <= 1024 else 1
    t_u = []
    for _ in range(reps):
        t0 = time.perf_counter(); big.forward(ids[:ctx + 1], 0, None); t_u.append(time.perf_counter() - t0)
    f_c = decode_flops(128, 4, 8, 2, ctx + 1, True, 256)
    f_u = decode_flops(128, 4, 8, 2, ctx + 1, False, 256)
    rows.append([ctx, round(float(np.median(t_c)) * 1e3, 3), round(float(np.median(t_u)) * 1e3, 3), int(f_c), int(f_u), round(f_u / f_c, 1)])
with open(os.path.join(OUT, "timing.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["context", "cached_ms", "uncached_ms", "cached_flops", "uncached_flops", "flop_ratio"]); w.writerows(rows)
say(f"  CPU: {platform.processor() or platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}; times are medians and vary by run")
for r in rows:
    say(f"  context {r[0]:5d}: cached {r[1]:8.3f} ms  uncached {r[2]:9.3f} ms  measured ratio {r[2]/r[1]:6.1f}  FLOPs cached {r[3]:>11,} uncached {r[4]:>14,}  FLOP ratio {r[5]}")
p0 = decode_flops(128, 4, 8, 2, 0, True, 256)
say(f"  cached step FLOPs = fixed part {p0:,} + 2,048 per attended position (the new token included): 4 layers x 4 x 8 heads x 16 = {4*4*8*16:,}")
for r in (rows[0], rows[-1]):
    say(f"  achieved rate at context {r[0]}: cached {r[3]/r[1]/1e6:.2f} GFLOP/s, uncached {r[4]/r[2]/1e6:.2f} GFLOP/s")

# D. KV bytes per token and per sequence from real configurations ------------------------------------------------
say("")
say("D. KV CACHE FROM CONFIGURATIONS (BF16 = 2 bytes per element)")
kv_rows = []
for cfg in C.ALL:
    bpt = cfg.bytes_per_token_unbounded(2)
    s4k, s32k, s128k = (cfg.bytes_per_sequence(L, 2) for L in (4096, 32768, 131072))
    kv_rows.append([cfg.name, bpt, round(s4k / MiB, 1), round(s32k / MiB, 1), round(s128k / MiB, 1)])
    say(f"  {cfg.name:38s} growing part {bpt:>8,} B/token = {bpt/KiB:6.1f} KiB; per sequence 4k {s4k/MiB:8.1f} MiB, 32k {s32k/MiB:9.1f} MiB, 128k {s128k/MiB:10.1f} MiB")
with open(os.path.join(OUT, "kv_table.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "growing_bytes_per_token_bf16", "seq_4k_mib", "seq_32k_mib", "seq_128k_mib"]); w.writerows(kv_rows)
say("  hand checks:")
say(f"    8B-class: 2 (K, V) x 32 layers x 8 KV heads x 128 x 2 B = {2*32*8*128*2:,} B; as MHA (32 KV heads) {K.mha_equivalent_bytes_per_token(32, 32, 128):,} B, 4x more")
say(f"    gpt-oss-120b full layers: 2 x 18 x 8 x 64 x 2 = {2*18*8*64*2:,} B/token; sliding layers hold 128 tokens: 2 x 18 x 8 x 64 x 2 x 128 = {2*18*8*64*2*128:,} B per sequence")
g_sl = 2 * 50 * 16 * 256 * 2; g_gl = 1 * 10 * 4 * 512 * 2
say(f"    Gemma 4 31B sliding: 2 x 50 x 16 x 256 x 2 = {g_sl:,} B/token, capped at 1,024 tokens = {g_sl*1024/MiB:.1f} MiB; global (K = V): 10 x 4 x 512 x 2 = {g_gl:,} B/token")
gem32_int8 = C.GEMMA4_31B.bytes_per_sequence(32768, 1)
say(f"    Gemma 4 31B at 32k, int8 (1 B): {gem32_int8:,} B = {gem32_int8/GB:.3f} GB = {gem32_int8/GiB:.3f} GiB; technical report Table 3: +{C.GEMMA4_31B_REPORT_KV_32K_INT8_GB:.2f} GB")
gem_if_kv = (2 * 50 * 16 * 256 * 1024 + 2 * 10 * 4 * 512 * 32768)
say(f"    if global layers also stored V separately: {gem_if_kv/GB:.3f} GB at int8 (report's 1.10 is consistent with K = V)")
say(f"    Qwen3.5-397B full layers: 2 x 15 x 2 x 256 x 2 = {2*15*2*256*2:,} B/token = {2*15*2*256*2/KiB:.0f} KiB (matches S-0047's 30 KiB);"
    f" DeltaNet state 45 x 64 x 128 x 128 x 2 B = {45*64*128*128*2/MiB:.1f} MiB per sequence at any length ({45*64*128*128*4/MiB:.1f} MiB if kept in FP32)")
v3 = C.DEEPSEEK_V3.bytes_per_token_unbounded(2); v32 = C.DEEPSEEK_V32_STYLE.bytes_per_token_unbounded(2)
say(f"    DeepSeek-V3 MLA: (512 + 64) x 61 x 2 = {v3:,} B/token; same 128 heads as MHA would need 2 x 61 x 128 x (128 + 64 rope) x 2 = {2*61*128*192*2:,} B ({2*61*128*192*2/v3:.0f}x)")
say(f"    V3.2-style with a 128-element indexer key: (512 + 64 + 128) x 61 x 2 = {v32:,} B/token; x 1,048,576 tokens = {v32*2**20/GiB:.2f} GiB (vLLM: {C.V32_STYLE_PER_SEQ_1M_BF16_GIB} GiB)")
say(f"    DeepSeek V4 (published, not computed here): {C.DEEPSEEK_V4_PER_SEQ_1M_BF16_GIB} GiB per 1M-token sequence = {C.DEEPSEEK_V4_PER_SEQ_1M_BF16_GIB*GiB/2**20/KiB:.2f} KiB/token average, "
    f"{C.V32_STYLE_PER_SEQ_1M_BF16_GIB/C.DEEPSEEK_V4_PER_SEQ_1M_BF16_GIB:.1f}x below the V3.2-style stack")

# E. Commission worked example 3: 32 concurrent sequences of 16k tokens ------------------------------------------
say("")
say("E. 32 CONCURRENT SEQUENCES OF 16,384 TOKENS (decimal GB)")
e_rows = []
for cfg in C.ALL:
    bf = cfg.total(32, 16384, 2); f8 = cfg.total(32, 16384, 1)
    e_rows.append([cfg.name, round(bf / GB, 2), round(f8 / GB, 2), round(bf / (72 * GB), 2)])
    say(f"  {cfg.name:38s} BF16 {bf/GB:8.2f} GB   FP8 {f8/GB:7.2f} GB   = {bf/(72*GB):5.2f} x one H100's usable 72 GB at BF16")
with open(os.path.join(OUT, "kv32x16k.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "bf16_gb", "fp8_gb", "h100_usable_multiples_bf16"]); w.writerows(e_rows)
say(f"  hand check 8B-class: 131,072 B x 16,384 x 32 = {131072*16384*32:,} B = {131072*16384*32/GB:.1f} GB")
say(f"  hand check 70B-class: 327,680 B x 16,384 x 32 = {327680*16384*32/GB:.1f} GB; DeepSeek-V3: 70,272 x 16,384 x 32 = {70272*16384*32/GB:.1f} GB")

# F. Arithmetic intensity and the roofline ------------------------------------------------------------------------
say("")
ridge = K.ridge_point(C.H100_BF16_DENSE, C.H100_BW)
say(f"F. ARITHMETIC INTENSITY (H100 SXM data-sheet peaks: {C.H100_BF16_DENSE/1e12:.0f} TFLOP/s BF16 dense, {C.H100_BW/1e12:.2f} TB/s)")
say(f"  ridge point = 989e12 / 3.35e12 = {ridge:.1f} FLOPs per byte; FP8 ridge {K.ridge_point(C.H100_FP8_DENSE, C.H100_BW):.1f}")
rf = []
pts = [("decode, batch 1, BF16 weights", K.decode_weight_intensity(1, 2)),
       ("decode, batch 32, BF16 weights", K.decode_weight_intensity(32, 2)),
       ("decode, batch 256, BF16 weights", K.decode_weight_intensity(256, 2)),
       ("decode, batch 32, FP8 weights", K.decode_weight_intensity(32, 1)),
       ("decode attention, GQA 64/8 (gpt-oss), BF16 cache", K.gqa_decode_attention_intensity(64, 8, 2)),
       ("decode attention, GQA 32/8 (8B-class), BF16 cache", K.gqa_decode_attention_intensity(32, 8, 2)),
       ("decode attention, MHA, BF16 cache", K.gqa_decode_attention_intensity(32, 32, 2)),
       ("decode attention, MLA 128 heads (DeepSeek-V3), BF16 cache", K.mla_decode_attention_intensity(128, 512, 64, 512, 2)),
       ("prefill, 512 tokens, BF16 weights", K.prefill_weight_intensity(512, 2)),
       ("prefill, 4,096 tokens, BF16 weights", K.prefill_weight_intensity(4096, 2))]
for name, I in pts:
    att = K.attainable(I, C.H100_BF16_DENSE, C.H100_BW)
    rf.append([name, round(I, 2), round(att / 1e12, 1), "memory" if I < ridge else "compute"])
    say(f"  {name:58s} {I:8.1f} FLOP/B -> at most {att/1e12:6.1f} TFLOP/s ({'memory' if I < ridge else 'compute'}-bound)")
with open(os.path.join(OUT, "roofline.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kernel", "intensity_flop_per_byte", "attainable_tflops", "bound"]); w.writerows(rf)
say(f"  decode weight intensity = 2 B / bytes-per-parameter; at BF16 the batch at which decode reaches the ridge = {ridge:.0f}")
say("  GQA attention intensity = 2 x query heads / (KV heads x bytes) and does not grow with batch: each sequence reads its own cache")
say(f"  MLA: (2 x 128 x 576 + 2 x 128 x 512) / (576 x 2) = {K.mla_decode_attention_intensity(128, 512, 64, 512, 2):.1f} FLOP/B, close to the ridge")

# G. Decode step time against context: the belief test ------------------------------------------------------------
say("")
say("G. DECODE STEP TIME (memory-traffic lower bound) AGAINST CONTEXT, 8B-class model")
W8_bf16 = 8.0e9 * 2; W8_q4 = 8.0e9 * 4.5 / 8     # 4-bit with group scales ~4.5 bits per weight (Chapter 5 convention)
kvpt = C.DENSE_8B.bytes_per_token_unbounded(2)
st = []
for ctx in (1024, 4096, 16384, 32768, 65536, 131072):
    h1 = K.decode_step_seconds(W8_bf16, kvpt * ctx, C.H100_BW)
    h32 = K.decode_step_seconds(W8_bf16, kvpt * ctx * 32, C.H100_BW)
    mac = K.decode_step_seconds(W8_q4, kvpt * ctx, C.MAC_BW["M5 Max 40-core GPU"])
    macp = K.decode_step_seconds(W8_q4, kvpt * ctx, C.MAC_BW["M5 Pro"])
    st.append([ctx, round(h1 * 1e3, 2), round(h32 * 1e3, 2), round(32 / h32), round(mac * 1e3, 2), round(1 / mac, 1), round(macp * 1e3, 2), round(1 / macp, 1)])
    say(f"  context {ctx:7,}: H100 BF16 batch 1 {h1*1e3:6.2f} ms; batch 32 {h32*1e3:7.2f} ms ({32/h32:6,.0f} tok/s total); "
        f"M5 Max 614 GB/s 4-bit {mac*1e3:6.2f} ms ({1/mac:5.1f} tok/s); M5 Pro 307 GB/s {macp*1e3:6.2f} ms ({1/macp:5.1f} tok/s)")
with open(os.path.join(OUT, "steptime.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["context", "h100_b1_ms", "h100_b32_ms", "h100_b32_tok_s", "m5max_ms", "m5max_tok_s", "m5pro_ms", "m5pro_tok_s"]); w.writerows(st)
say(f"  weights: 8.0e9 x 2 B = {W8_bf16/GB:.0f} GB at BF16 -> {W8_bf16/C.H100_BW*1e3:.2f} ms per step on H100; 8.0e9 x 4.5/8 = {W8_q4/GB:.1f} GB at 4-bit -> {W8_q4/614e9*1e3:.2f} ms on M5 Max")
say(f"  KV crosses the weights at context {W8_bf16/kvpt:,.0f} tokens for one sequence (H100, BF16 weights); at batch 32 at {W8_bf16/kvpt/32:,.0f} tokens per sequence")
say(f"  on the Mac (4-bit weights, BF16 cache) the cache equals the weights at {W8_q4/kvpt:,.0f} tokens")
b1_2k = K.decode_step_seconds(W8_bf16, kvpt * 2048, C.H100_BW); b1_4k = K.decode_step_seconds(W8_bf16, kvpt * 4096, C.H100_BW)
b32_2k = K.decode_step_seconds(W8_bf16, kvpt * 2048 * 32, C.H100_BW); b32_4k = K.decode_step_seconds(W8_bf16, kvpt * 4096 * 32, C.H100_BW)
say(f"  pause-and-predict: batch 1 step {b1_2k*1e3:.2f} ms at 2,048 vs {b1_4k*1e3:.2f} ms at 4,096 (+{b1_4k/b1_2k-1:.1%}); batch 32 {b32_2k*1e3:.2f} vs {b32_4k*1e3:.2f} ms (+{b32_4k/b32_2k-1:.1%})")
for ctx_ in (4096, 16384):
    s1 = K.decode_step_seconds(W8_bf16, kvpt * ctx_, C.H100_BW); s32 = K.decode_step_seconds(W8_bf16, kvpt * ctx_ * 32, C.H100_BW)
    say(f"  batching at context {ctx_:,}: alone {s1*1e3:.2f} ms ({1/s1:.0f} tok/s per user); 32 users {s32*1e3:.2f} ms ({1/s32:.1f} tok/s per user, {32/s32:,.0f} total)")
say(f"  one user: cache adds 10% to the weight read at 0.1 x 16e9 / 131,072 = {0.1*W8_bf16/kvpt:,.0f} tokens")
say(f"  FP8 peak {C.H100_FP8_DENSE/1e12:.0f} TFLOP/s; FP8 decode-weight intensity 2B; ridge {K.ridge_point(C.H100_FP8_DENSE, C.H100_BW):.1f} -> B = {K.ridge_point(C.H100_FP8_DENSE, C.H100_BW)/2:.0f}")
say(f"  tiled prefill attention (128-query tiles, groups of 4 query heads, BF16): 2 x 128 x 32 / (8 x 2) = {2*128*32/(8*2):.0f} FLOP/B")
say(f"  M5 Max empty-context ceiling: 1 / {W8_q4/614e9*1e3:.2f} ms = {614e9/W8_q4:.1f} tok/s")

# H. Prefill and TTFT: what doubling the prompt does -------------------------------------------------------------
say("")
say("H. PREFILL TIME (compute lower bound, 50% of 989 TFLOP/s), 8B-class model, 32 query heads x 128")
pf = []
for T in (1024, 2048, 4096, 8192, 16384, 32768, 131072):
    t, lin, att = K.prefill_seconds(8.0e9, T, 32, 32, 128, C.H100_BF16_DENSE, 0.5)
    pf.append((T, t, lin, att))
    say(f"  prompt {T:7,}: {t*1e3:8.1f} ms  (matrix work {lin/1e12:8.2f} TFLOP, attention {att/1e12:8.2f} TFLOP, attention share {att/(lin+att):5.1%})")
r2k = pf[2][1] / pf[1][1]
say(f"  doubling 2,048 -> 4,096 multiplies prefill time by {r2k:.3f}; 16,384 -> 32,768 by {pf[5][1]/pf[4][1]:.3f}")
say(f"  attention equals the matrix work when 4 x 32 layers x 32 heads x 128 x T^2/2 = 2 x 8e9 x T, i.e. T = {2*8e9*2/(4*32*32*128):,.0f} tokens")
say(f"  a 4,096-token prompt as one sequence on the Mac: no published M5 TFLOPS figure was found; Lab 8.2 measures TTFT")

# I. Concurrency caps from free memory --------------------------------------------------------------------------
say("")
say("I. HOW MANY SEQUENCES FIT (usable 90% of 80 GB = 72 GB per H100)")
free8 = 72 * GB - W8_bf16
for ctx in (4096, 16384, 32768, 131072):
    n, per = K.max_sequences(free8, C.DENSE_8B, ctx, 2)
    n8, _ = K.max_sequences(free8, C.DENSE_8B, ctx, 1)
    say(f"  8B-class BF16 weights ({free8/GB:.0f} GB free): context {ctx:7,} -> {per/GB:6.3f} GB per sequence, {n:4d} sequences at BF16 cache, {n8:4d} at FP8")

# J. The cases (synthetic) ----------------------------------------------------------------------------------------
say("")
say("J. CASES (synthetic; case assumptions in case-ledger.md)")
# Saffron: EU contract fallback, Gemma 4 31B at FP8 weights on one H100 (Chapter 5: 30.7 GB weights, 41.3 GB headroom)
free_g = 41.3 * GB
ctx_c = 38000 + 2500 + 4000
for bpe, lab in ((2, "BF16"), (1, "FP8")):
    n, per = K.max_sequences(free_g, C.GEMMA4_31B, ctx_c, bpe)
    say(f"  Saffron EU fallback, Gemma 4 31B: a 44,500-token contract call holds {per/GB:.3f} GB of {lab} cache -> {n} concurrent calls in 41.3 GB")
per_bf = C.GEMMA4_31B.bytes_per_sequence(ctx_c, 2)
sl = 2 * 50 * 16 * 256 * 2 * 1024; gl = 10 * 4 * 512 * 2 * ctx_c
say(f"    = sliding {sl/GB:.3f} GB (capped) + global {gl/GB:.3f} GB; without the 1,024 window the sliding layers alone would hold {2*50*16*256*2*ctx_c/GB:.1f} GB")
# one fallback day: 114.29 contracts (Chapter 4); prefill of 38,000 input tokens each, decode of 6,500 tokens each
contracts = 114.29
Wg = 30.7e9
pre_lin = 2 * 30.7e9 * 38000
pairs_sl = sum(min(i + 1, 1024) for i in range(38000)); pairs_gl = 38000 * 38001 / 2
pre_att = 50 * 4 * 32 * 256 * pairs_sl + 10 * 4 * 32 * 512 * pairs_gl
pre_s = (pre_lin + pre_att) / (0.5 * C.H100_BF16_DENSE)
say(f"    prefill per contract: matrix {pre_lin/1e15:.2f} PFLOP + attention {pre_att/1e15:.2f} PFLOP -> {pre_s:.1f} s at 50% of 989 TFLOP/s (BF16 compute assumed)")
n_bf, _ = K.max_sequences(free_g, C.GEMMA4_31B, ctx_c, 2)
mean_ctx = 38000 + 6500 / 2
step = K.decode_step_seconds(Wg, n_bf * C.GEMMA4_31B.bytes_per_sequence(int(mean_ctx), 2), C.H100_BW)
batches = contracts / n_bf
dec_s = batches * 6500 * step
say(f"    decode in batches of {n_bf}: step {step*1e3:.1f} ms at mean context {mean_ctx:,.0f}; {batches:.1f} batches x 6,500 steps = {dec_s/3600:.2f} h; prefill {contracts*pre_s/3600:.2f} h; day total {(dec_s + contracts*pre_s)/3600:.2f} h of one GPU")
burst_round = n_bf * pre_s + 6500 * step
rounds = int(np.ceil(contracts / n_bf))
say(f"    burst: all {contracts} contracts at once -> {rounds} rounds of {n_bf}: {n_bf} x {pre_s:.1f} s prefill + 6,500 x {step*1e3:.1f} ms decode = {n_bf*pre_s:.0f} + {6500*step:.0f} = {burst_round:.0f} s per round; last finishes after {rounds*burst_round/60:.0f} min")
say(f"    a 120,000-token call would hold {C.GEMMA4_31B.bytes_per_sequence(120000, 2)/GB:.2f} GB ({C.GEMMA4_31B.bytes_per_sequence(120000, 2)/per_bf:.1f}x the mean call)")
say(f"    FP8: 31 x {C.GEMMA4_31B.bytes_per_sequence(ctx_c, 1)/GB:.3f} = {31*C.GEMMA4_31B.bytes_per_sequence(ctx_c, 1)/GB:.2f} GB of 41.3")
say(f"    Gemma at 512 tokens: {C.GEMMA4_31B.bytes_per_sequence(512, 2)/GB:.3f} GB vs 8B-class {C.DENSE_8B.bytes_per_sequence(512, 2)/GB:.3f} GB ({C.GEMMA4_31B.bytes_per_sequence(512, 2)/C.DENSE_8B.bytes_per_sequence(512, 2):.1f}x)")
say(f"    weights alone would give a {Wg/C.H100_BW*1e3:.2f} ms step; the cache adds {(step - Wg/C.H100_BW)*1e3:.1f} ms ({(step*C.H100_BW - Wg)/Wg:.0%} of the weight traffic)")
# Nilgiri: agent session context growth on a MacBook (8B-class at 4-bit, M5 Pro assumed)
for ctx in (12000, 30000, 52000):
    s_ = K.decode_step_seconds(W8_q4, kvpt * ctx, C.MAC_BW["M5 Pro"])
    say(f"  Nilgiri agent on an M5 Pro MacBook (assumption), 8B-class 4-bit: context {ctx:6,} -> {kvpt*ctx/GB:5.2f} GB cache, step {s_*1e3:5.1f} ms, ceiling {1/s_:5.1f} tok/s")
s0 = K.decode_step_seconds(W8_q4, 0, C.MAC_BW["M5 Pro"])
a12 = K.decode_step_seconds(W8_q4, kvpt * 12000, C.MAC_BW["M5 Pro"]); a30 = K.decode_step_seconds(W8_q4, kvpt * 30000, C.MAC_BW["M5 Pro"])
say(f"    first step (12,000) to step 18 (30,000): {1/a12:.1f} -> {1/a30:.1f} tok/s, a fall of {1-a12/a30:.0%}; summarising back to 12,000 every 10 steps caps context at 22,000")
say(f"    at empty context {s0*1e3:.1f} ms ({1/s0:.1f} tok/s); step 18 of Chapter 1's session holds 12,000 + 18 x 1,000 = 30,000 tokens")
# Aldermoor: gpt-oss-120b on the 8-GPU air-gapped node, 32k-token records (case assumption)
Wo = 69.6 * GB   # Chapter 5 upper bound at 4.25 bits
per_o = C.GPT_OSS_120B.bytes_per_sequence(32768, 2)
for name, tp, reps in (("8 replicas x 1 GPU", 1, 8), ("2 replicas x 4 GPUs", 4, 2), ("1 replica x 8 GPUs", 8, 1)):
    free = tp * 72 * GB - Wo
    n = int(free // per_o) if free > 0 else 0
    say(f"  Aldermoor gpt-oss-120b, {name}: free {free/GB:6.1f} GB per replica -> {n:4d} x 32k sequences each, {n*reps:4d} on the node")
say(f"    with 2.4 GB free a single-GPU replica holds {int((72*GB-Wo)//C.GPT_OSS_120B.bytes_per_sequence(4096, 2))} sequences of 4,096 tokens ({C.GPT_OSS_120B.bytes_per_sequence(4096, 2)/1e6:.1f} MB each)")
say(f"  70B-class vs gpt-oss-120b at 32,000 tokens: {C.DENSE_70B.bytes_per_sequence(32000,2)/GB:.2f} GB vs {C.GPT_OSS_120B.bytes_per_sequence(32000,2)/GB:.3f} GB = {C.DENSE_70B.bytes_per_sequence(32000,2)/C.GPT_OSS_120B.bytes_per_sequence(32000,2):.1f}x")
say(f"    per 32k sequence: 36,864 B/token x 32,768 + 4,718,592 B sliding = {per_o/GB:.3f} GB (BF16 cache); weights 69.6 GB (Chapter 5 upper bound at 4.25 bits)")

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(D) + "\n")
json.dump({
    "handworked_row3": [round(float(v), 4) for v in out[2]],
    "cache_equivalence_max_diff": diff, "same_tokens": ids_c == ids_u,
    "kv_bytes_per_token_bf16": {cfg.name: cfg.bytes_per_token_unbounded(2) for cfg in C.ALL},
    "kv_32x16k_bf16_gb": {r[0]: r[1] for r in e_rows},
    "h100_ridge": round(ridge, 1),
    "gemma_32k_int8_gb": round(gem32_int8 / GB, 3),
    "v32_style_1m_gib": round(v32 * 2 ** 20 / GiB, 2),
}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(D))
