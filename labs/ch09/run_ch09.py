"""Lab 9.1 (tier T0): the Mac capacity calculator applied to the 2026 Apple silicon line-up, validated against
Apple's published MLX memory figures and a community llama.cpp table, and used for the three cases (synthetic).

Run from 04-code/:  python3 labs/ch09/run_ch09.py
Outputs: runs/ch09/{catalogue.csv, validation.txt, llamacpp.csv, fit_grid.csv, ceilings.csv, prefill.csv,
         derived.txt, summary.json}
Every number is deterministic arithmetic on published figures and case assumptions; nothing here ran on a Mac.
"""
import csv, json, os, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.mac import capacity as M
from shlh.synth import mac_data as D
from shlh.synth import attn_configs as C

OUT = os.path.join(CODE, "runs", "ch09"); os.makedirs(OUT, exist_ok=True)
L = []; say = L.append
GB, GiB = 1e9, 2 ** 30
MODEL = {m.name: m for m in D.MODELS}
FMT = {m.name: ("MXFP4 (g32)" if m.name.startswith("gpt-oss") else "MLX 4-bit (g64)") for m in D.MODELS}
QHEADS = {"8B-class dense": 32, "70B-class dense": 64, "gpt-oss-20b": 64, "gpt-oss-120b": 64, "Gemma 4 26B-A4B": 16,
          "Gemma 4 31B": 32, "Qwen3.6-35B-A3B": 16, "Qwen3.5-397B-A17B": 32}


def attn_flops(model, tokens):
    """Causal attention FLOPs in prefill: 4 x query heads x head_dim per (query, key) pair, per layer.
    Sliding layers see at most `window` keys; linear-attention (state) layers are counted as zero here."""
    h = QHEADS[model.name]; total = 0.0
    for g in model.attn.groups:
        if g.kind == "full":
            pairs = tokens * (tokens + 1) / 2
        elif g.kind == "sliding":
            w = g.window
            pairs = (w * (w + 1) / 2 + (tokens - w) * w) if tokens > w else tokens * (tokens + 1) / 2
        else:
            continue
        total += g.layers * 4 * h * g.head_dim * pairs
    return total


def fmt(x, d=1):
    return f"{x:,.{d}f}"


# A. Catalogue -------------------------------------------------------------------------------------------------
say("A. THE 2026 APPLE SILICON LINE-UP (Apple specification pages; bandwidth as published)")
rows = []
for mac in D.MACS:
    for mem in mac.memory_gb:
        bw = D.bandwidth_for(mac, mem)
        rows.append([mac.product, mac.chip, mem, bw, round(M.gpu_limit_gb(mem, 0.75), 1), round(M.gpu_limit_gb(mem, 2 / 3), 1), mac.source])
        say(f"  {mac.product:28s} {mac.chip:20s} {mem:4d} GB  {bw:5.0f} GB/s  GPU limit 0.75 -> {mem*0.75:6.1f} GB, 2/3 -> {mem*2/3:6.1f} GB  ({mac.source})")
with open(os.path.join(OUT, "catalogue.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["product", "chip", "memory_gb", "bandwidth_gbs", "gpu_limit_075", "gpu_limit_067", "source"]); w.writerows(rows)
say(f"  bandwidth per GB of memory: M5 16 GB {153/16:.2f}, 32 GB {153/32:.2f}; M5 Pro 64 GB {307/64:.2f}; M5 Max 128 GB {614/128:.2f}; "
    f"M5 Ultra 512 GB {1200/512:.2f} GB/s per GB")
say(f"  a dense model filling the 0.75 GPU limit decodes at most 1 / (0.75 x 0.208 s) = {1/(0.75*128/614):.1f} tok/s on M5 Max 128 GB; "
    f"M5 Pro 64 GB {1/(0.75*64/307):.1f}; M5 32 GB {1/(0.75*32/153):.1f}; M5 Ultra 512 GB {1/(0.75*512/1200):.1f}")
say(f"  time to read all of memory once: M5 32 GB {32/153*1e3:.0f} ms; M5 Pro 64 GB {64/307*1e3:.0f} ms; M5 Max 128 GB {128/614*1e3:.0f} ms; "
    f"M5 Ultra 512 GB {512/1200*1e3:.0f} ms")

# B. Validation against Apple's MLX memory column -----------------------------------------------------------------
say("")
say(f"B. CALCULATOR VS APPLE'S PUBLISHED PEAK MEMORY (MLX, M5 24 GB, prompt {D.APPLE_PROMPT} + {D.APPLE_GEN} generated; S-0117)")
val = []
ctx = D.APPLE_PROMPT + D.APPLE_GEN
for name, prec, ttft_x, gen_x, mem in D.APPLE_TABLE:
    key = (name, prec)
    if key not in D.VALIDATION_MODELS:
        say(f"  {name:14s} {prec:6s} Apple {mem:6.2f} GB  (shape not opened; skipped)")
        continue
    mm, f_ = D.VALIDATION_MODELS[key]
    wgt = mm.weight_bytes(f_) / GB; kv = mm.attn.bytes_per_sequence(ctx) / GB
    pred = wgt + kv
    val.append((name, prec, wgt, kv, pred, mem, mem - pred))
    say(f"  {name:14s} {prec:6s} weights {wgt:6.2f} + cache {kv:5.3f} = {pred:6.2f} GB; Apple {mem:6.2f} GB; residual {mem-pred:+5.2f} GB")
res = [v[6] for v in val]
say(f"  residuals (Apple minus weights+cache): min {min(res):+.2f}, max {max(res):+.2f}, median {statistics.median(res):+.2f} GB")
q8 = D.VALIDATION_MODELS[("Qwen3-8B", "BF16")][0]
say(f"  Qwen3-8B cache per token: 2 x 36 x 8 x 128 x 2 B = {2*36*8*128*2:,} B; x {ctx} tokens = {2*36*8*128*2*ctx/GB:.3f} GB")
say(f"  Qwen3-8B BF16 weights 8.2e9 x 2 B = {8.2e9*2/GB:.2f} GB; 4-bit (g64, 4.5 bits) 8.2e9 x 4.5 / 8 = {8.2e9*4.5/8/GB:.2f} GB")
say(f"  gpt-oss-20b at MXFP4: MLP 19.12e9 x 4.25 / 8 = {19.12e9*4.25/8/GB:.2f} GB + BF16 (0.64 + 1.16)e9 x 2 = {1.80e9*2/GB:.2f} GB "
    f"= {(19.12e9*4.25/8+1.8e9*2)/GB:.2f} GB; checkpoint 12.8 GiB = {12.8*GiB/GB:.2f} GB (S-0121)")
say(f"  gpt-oss-120b at MXFP4: 114.71e9 x 4.25 / 8 + 2.12e9 x 2 = {(114.71e9*4.25/8+2.12e9*2)/GB:.2f} GB; checkpoint 60.8 GiB = {60.8*GiB/GB:.2f} GB; "
    f"Chapter 5's upper bound 69.6 GB holds")
say(f"  Apple's ratios: decode speed-up 1.19 to 1.27 against bandwidth ratio 153/120 = {153/120:.3f}; TTFT speed-up 3.33 to 4.06")
with open(os.path.join(OUT, "validation.txt"), "w") as f:
    f.write("model,precision,weights_gb,cache_gb,predicted_gb,apple_gb,residual_gb\n")
    for v in val:
        f.write(",".join([v[0], v[1]] + [f"{x:.3f}" for x in v[2:]]) + "\n")

# C. llama.cpp community table: achieved bandwidth and compute ---------------------------------------------------
say("")
say("C. WHAT THE LLAMA.CPP COMMUNITY TABLE IMPLIES (Llama-2-7B, tg128 and pp512; S-0118; one run per row)")
lc = []
etas = {}
for chip, bw, cores, res_, build in D.LLAMACPP:
    for f_, (pp, tg) in res_.items():
        size = D.LLAMA7B_GIB[f_] * GiB
        ach = tg * size / GB
        eta = ach / bw
        comp = M.achieved_compute(pp, D.LLAMA7B_PARAMS) / 1e12
        lc.append([chip, bw, cores, f_, pp, tg, round(size / GB, 3), round(ach, 1), round(eta, 3), round(comp, 2), build])
        etas[(chip, f_)] = eta
        say(f"  {chip:9s} {bw:5d} GB/s {f_:5s} tg {tg:7.2f} x {size/GB:6.3f} GB = {ach:6.1f} GB/s ({eta*100:4.1f}% of listed); "
            f"pp {pp:8.2f} x 2 x 6.74e9 = {comp:5.1f} TFLOP/s achieved")
with open(os.path.join(OUT, "llamacpp.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["chip", "bw_gbs", "gpu_cores", "format", "pp512", "tg128", "weights_gb", "implied_gbs", "share", "implied_tflops", "build"]); w.writerows(lc)
m5 = [etas[(c, "Q4_0")] for c in ("M5", "M5 Pro", "M5 Max")]
ETA = statistics.median(m5)
say(f"  Q4_0 share on single-die M5 chips: M5 {m5[0]*100:.1f}%, M5 Pro {m5[1]*100:.1f}%, M5 Max {m5[2]*100:.1f}%; median {ETA*100:.1f}% (planning efficiency)")
say(f"  two-die chips: M5 Ultra Q4_0 {etas[('M5 Ultra','Q4_0')]*100:.1f}%, M2 Ultra {etas[('M2 Ultra','Q4_0')]*100:.1f}%; F16 on M5 Ultra {etas[('M5 Ultra','F16')]*100:.1f}%")
comp = {c: M.achieved_compute(r["Q4_0"][0], D.LLAMA7B_PARAMS) for c, _, _, r, _ in D.LLAMACPP}
say(f"  achieved prompt compute ratio M5/M4 {comp['M5']/comp['M4']:.2f}, M5 Pro/M4 Pro {comp['M5 Pro']/comp['M4 Pro']:.2f}, M5 Max/M4 Max {comp['M5 Max']/comp['M4 Max']:.2f}")
say(f"  per GPU core: M4 Max {comp['M4 Max']/40/1e12:.3f}, M5 Max {comp['M5 Max']/40/1e12:.3f}, M5 Ultra {comp['M5 Ultra']/80/1e12:.3f} TFLOP/s per core")
say(f"  decode ratio M5 Max/M4 Max Q4_0 {119.92/83.06:.3f} against listed bandwidth ratio {614/546:.3f}")
for t, p0, d0, p1, d1 in D.WEINBACH:
    say(f"  Weinbach, Qwen3 8B on M5, {t:,} tokens: prefill {p0} -> {p1} tok/s ({p1/p0:.2f}x) with Neural Accelerator support; decode {d0} -> {d1} ({d1/d0:.2f}x)")

# D. Worked example 2: predicted decode ceiling against a measurement -------------------------------------------
say("")
say("D. WORKED EXAMPLE 2: MAC DECODE CEILING, PREDICTED VS MEASURED (community measurement, not this book's)")
size = D.LLAMA7B_GIB["Q4_0"] * GiB
llkv = D.LLAMA2_7B_ATTN.bytes_per_sequence(1) / 1e6
for chip, bw in (("M5", 153), ("M5 Pro", 307), ("M5 Max", 614)):
    ceil = bw * GB / size
    meas = dict((c, r) for c, _, _, r, _ in D.LLAMACPP)[chip]["Q4_0"][1]
    say(f"  {chip:7s} ceiling {bw} / {size/GB:.3f} = {ceil:6.1f} tok/s; measured tg128 {meas:6.2f}; ratio {meas/ceil:.3f} "
        f"(Apple's bandwidth; the table lists {dict((c,b) for c,b,_,_,_ in D.LLAMACPP)[chip]} GB/s for {chip})")
say(f"  Llama-2-7B cache per token (MHA, 32 layers x 32 heads x 128 x 2 x 2 B) = {llkv:.3f} MB; over 128 tokens at most "
    f"{llkv*128/1e3:.3f} GB, {llkv*128/1e3/(size/GB)*100:.1f}% of the weights (ignored in the ceiling)")

# E. Fit grid ------------------------------------------------------------------------------------------------------
say("")
say(f"E. WHAT FITS: one sequence at 32,768 tokens, GPU limit 0.75 x memory, overhead 1 GB, macOS 6 GB + apps 6 GB reserved")
grid = []
for mem, chip, bw in D.SIZES:
    for m in D.MODELS:
        ft = M.fit(m, FMT[m.name], mem, 32768)
        mc = M.max_context(m, FMT[m.name], mem)
        ns = M.max_sequences(m, FMT[m.name], mem, 8192)
        grid.append([mem, chip, m.name, FMT[m.name], round(ft.weights_gb, 2), round(ft.cache_gb, 3), round(ft.need_gb, 2),
                     round(ft.limit_gb, 1), ft.verdict, mc, ns])
with open(os.path.join(OUT, "fit_grid.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["memory_gb", "chip", "model", "format", "weights_gb", "cache32k_gb", "need_gb", "limit_gb", "verdict_32k", "max_context_1seq", "max_seqs_8k"]); w.writerows(grid)
for mem, chip, bw in D.SIZES:
    cells = [r for r in grid if r[0] == mem]
    ok = [r[2] for r in cells if r[8] == "fits"]
    say(f"  {mem:3d} GB (limit {mem*0.75:5.1f}): fits at 32k: {', '.join(ok) if ok else 'none of the eight'}")
say("  per-model weights at 4 bits (GB): " + "; ".join(f"{m.name} {m.weight_bytes(FMT[m.name])/GB:.1f}" for m in D.MODELS))
say("  cache per 32k sequence (GB, BF16): " + "; ".join(f"{m.name} {m.attn.bytes_per_sequence(32768)/GB:.3f}" for m in D.MODELS))
g26 = MODEL["Gemma 4 26B-A4B"]
say(f"  Gemma 4 26B-A4B weights: 25.2e9 x 4.5 / 8 = {25.2e9*4.5/8/GB:.2f} GB; cache at 32k: 25 x 8 x 256 x 2 x 1024 x 2 B = "
    f"{25*8*256*2*1024*2/GB:.3f} GB + 5 x 2 x 512 x 32768 x 2 B = {5*2*512*32768*2/GB:.3f} GB")

# F. Decode ceilings --------------------------------------------------------------------------------------------
say("")
say(f"F. DECODE CEILINGS AT THE SIZE'S CHIP: data-sheet bound and planning figure x {ETA:.3f} (one sequence)")
cl = []
for mem, chip, bw in D.SIZES:
    for m in D.MODELS:
        if M.fit(m, FMT[m.name], mem, 4096).verdict != "fits":
            continue
        for ctx in (0, 8192, 32768):
            if M.fit(m, FMT[m.name], mem, max(ctx, 1)).verdict != "fits":
                continue
            per, agg, ms = M.decode_ceiling(m, FMT[m.name], bw, ctx)
            cl.append([mem, chip, bw, m.name, ctx, round(ms, 2), round(per, 1), round(per * ETA, 1)])
with open(os.path.join(OUT, "ceilings.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["memory_gb", "chip", "bw_gbs", "model", "context", "step_ms_bound", "tok_s_bound", "tok_s_planning"]); w.writerows(cl)
for r in cl:
    if r[4] in (0, 32768) and r[0] in (24, 48, 128, 512):
        say(f"  {r[0]:3d} GB {r[1]:18s} {r[3]:18s} ctx {r[4]:6d}: step >= {r[5]:6.2f} ms, <= {r[6]:6.1f} tok/s, planning {r[7]:6.1f}")

# G. The belief: a 128 GB Mac runs any 70B model comfortably ----------------------------------------------------
say("")
say("G. THE BELIEF: 'A 128 GB MAC RUNS ANY 70B MODEL COMFORTABLY' (M5 Max 40-core, 614 GB/s)")
m70 = MODEL["70B-class dense"]
w70 = m70.weight_bytes("MLX 4-bit (g64)") / GB
kv32 = m70.attn.bytes_per_sequence(32768) / GB
say(f"  weights 70e9 x 4.5 / 8 = {w70:.2f} GB; BF16 weights 140 GB do not fit 96 GB; 8-bit {m70.weight_bytes('MLX 8-bit (g64)')/GB:.2f} GB")
say(f"  cache per token 2 x 80 x 8 x 128 x 2 = {2*80*8*128*2:,} B; at 32,768 tokens {kv32:.3f} GB")
n70 = M.max_sequences(m70, "MLX 4-bit (g64)", 128, 32768)
say(f"  sequences at 32k within 96 GB with 12 GB reserved and 1 GB overhead: {n70} "
    f"(GPU side (96 - {w70:.2f} - 1) / {kv32:.3f} = {(96-w70-1)/kv32:.2f}; system side (128 - 12 - {w70:.2f} - 1) / {kv32:.3f} = {(128-12-w70-1)/kv32:.2f})")
for ctx in (0, 8192, 32768, 131072):
    ft = M.fit(m70, "MLX 4-bit (g64)", 128, ctx)
    per, agg, ms = M.decode_ceiling(m70, "MLX 4-bit (g64)", 614, ctx)
    say(f"  context {ctx:7,d}: {ft.verdict:30s} step >= {ms:6.1f} ms, <= {per:5.1f} tok/s, planning {per*ETA:5.1f} tok/s")
mc70 = M.max_context(m70, "MLX 4-bit (g64)", 128)
say(f"  longest single context that fits: {mc70:,} tokens")
for B in (1, 2, 4, 5):
    per, agg, ms = M.decode_ceiling(m70, "MLX 4-bit (g64)", 614, 32768, B)
    say(f"  {B} users at 32k: step >= {ms:6.1f} ms, each <= {per:5.2f} tok/s (planning {per*ETA:5.2f}), together <= {agg:5.1f}")
c_max = comp["M5 Max"]
for P in (1000, 8192, 32768):
    t = M.prefill_seconds(70e9, P, c_max, attn_flops(m70, P))
    say(f"  prefill {P:6,d} tokens at {c_max/1e12:.1f} TFLOP/s achieved (pp512 of 7B Q4_0): >= {t:6.1f} s "
        f"(matrix {2*70e9*P/c_max:6.1f} s + attention {attn_flops(m70,P)/c_max:5.1f} s)")
per8, _, _ = M.decode_ceiling(MODEL["8B-class dense"], "MLX 4-bit (g64)", 614, 32768)
say(f"  same machine, 8B-class dense at 32k: <= {per8:.1f} tok/s; prefill 32,768 tokens >= {M.prefill_seconds(8e9, 32768, c_max, attn_flops(MODEL['8B-class dense'],32768)):.1f} s")

# H. Prefill: time to first token by chip -------------------------------------------------------------------------
say("")
say("H. TIME TO FIRST TOKEN, LOWER BOUNDS AT ACHIEVED PROMPT COMPUTE (Q4_0 7B pp512 rate per chip)")
pf = []
for chip in ("M4", "M4 Max", "M5", "M5 Pro", "M5 Max", "M5 Ultra"):
    for name in ("8B-class dense", "Gemma 4 26B-A4B", "gpt-oss-120b", "70B-class dense"):
        m = MODEL[name]
        for P in (1000, 8192, 32768):
            t = M.prefill_seconds(m.active_b * 1e9, P, comp[chip], attn_flops(m, P))
            pf.append([chip, round(comp[chip] / 1e12, 2), name, P, round(t, 2)])
with open(os.path.join(OUT, "prefill.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["chip", "achieved_tflops", "model", "prompt_tokens", "ttft_s_lower_bound"]); w.writerows(pf)
for r in pf:
    if r[3] == 32768 and r[0] in ("M4 Max", "M5", "M5 Max", "M5 Ultra"):
        say(f"  {r[0]:8s} ({r[1]:5.1f} TFLOP/s) {r[2]:16s} 32,768-token prompt: >= {r[4]:7.1f} s")
say("  caveats: the rate was measured at 512 tokens with llama.cpp's Q4_0 kernels; MoE prefill is charged on active parameters only, "
    "which flatters MoE models whose expert kernels run less efficiently; linear-attention layers counted as zero")

# I. Power, heat and energy -------------------------------------------------------------------------------------
say("")
say("I. POWER AND HEAT (Notebookcheck, 14-inch M5 Max, graphics stress test; S-0120)")
for k, v in D.GPU_POWER_W.items():
    say(f"  GPU power {k}: {v} W")
for k, v in D.GPU_STABILITY.items():
    say(f"  sustained GPU score share, {k}: {v*100:.1f}%; a compute-bound prefill at that share takes {1/v:.2f} x as long")
e = M.energy_per_token_j(44, 119.92)
say(f"  energy per token if decode drew 44 W at 119.92 tok/s: 44 / 119.92 = {e:.3f} J; per million tokens {e*1e6/3.6e6:.3f} kWh "
    "(illustration of the formula; decode power was not measured by the source)")
say(f"  battery: 72.6 Wh / 44 W = {72.6/44:.2f} h of sustained GPU load at that power (MacBook Pro M5 Pro/Max, S-0112)")

# J. Saffron Ledger: the coding pilot on engineers' laptops (synthetic case) ----------------------------------------
say("")
say("J. SAFFRON LEDGER: LOCAL CODING ASSISTANT PILOT (case: 12,000-token start, +1,000 per step, step 18 at 30,000 tokens; Chapter 1)")
pilot = []
for mem, chip, bw, cname in ((24, "M5 Pro", 307, "M5 Pro 24"), (48, "M5 Pro", 307, "M5 Pro 48"), (128, "M5 Max 40-core GPU", 614, "M5 Max 128")):
    cpu = comp["M5 Pro"] if chip == "M5 Pro" else comp["M5 Max"]
    for name in ("gpt-oss-20b", "Gemma 4 26B-A4B", "Qwen3.6-35B-A3B", "Gemma 4 31B"):
        m = MODEL[name]
        ft = M.fit(m, FMT[name], mem, 30000)
        if ft.verdict != "fits":
            say(f"  {cname:10s} {name:16s} at 30k: {ft.verdict} (need {ft.need_gb:.1f} GB of {ft.limit_gb:.1f}; system left {ft.system_left_gb:+.1f} GB)")
            pilot.append([cname, name, ft.verdict, "", "", "", ""]); continue
        p12, _, _ = M.decode_ceiling(m, FMT[name], bw, 12000)
        p30, _, _ = M.decode_ceiling(m, FMT[name], bw, 30000)
        step_new = M.prefill_seconds(m.active_b * 1e9, 1000, cpu, attn_flops(m, 30000) - attn_flops(m, 29000))
        full = M.prefill_seconds(m.active_b * 1e9, 30000, cpu, attn_flops(m, 30000))
        say(f"  {cname:10s} {name:16s} need {ft.need_gb:5.1f} GB of {ft.limit_gb:5.1f}; decode planning {p12*ETA:5.1f} tok/s at 12k, {p30*ETA:5.1f} at 30k; "
            f"prefill of 1,000 new tokens at 30k >= {step_new:5.2f} s; whole 30k history >= {full:6.1f} s")
        pilot.append([cname, name, "fits", round(ft.need_gb, 1), round(p12 * ETA, 1), round(p30 * ETA, 1), round(step_new, 2)])
out_tokens = 300 + 500
say(f"  one agent step on M5 Pro 48 GB with Gemma 4 26B-A4B: prefill of the new 1,000 tokens + {out_tokens} output tokens at the 30k planning rate")
m = MODEL["Gemma 4 26B-A4B"]
p30, _, _ = M.decode_ceiling(m, FMT[m.name], 307, 30000)
step_new = M.prefill_seconds(m.active_b * 1e9, 1000, comp["M5 Pro"], attn_flops(m, 30000) - attn_flops(m, 29000))
say(f"    {step_new:.2f} s + {out_tokens} / {p30*ETA:.1f} = {out_tokens/(p30*ETA):.1f} s; step >= {step_new + out_tokens/(p30*ETA):.1f} s")
say(f"    without prefix reuse the step re-reads 30,000 tokens: prefill >= {M.prefill_seconds(m.active_b*1e9, 30000, comp['M5 Pro'], attn_flops(m,30000)):.1f} s")

# K. Nilgiri Labs: the raised wired limit (synthetic case) ------------------------------------------------------------
say("")
say("K. NILGIRI LABS: A RAISED WIRED LIMIT ON A 24 GB M5 PRO (case event)")
g31 = MODEL["Gemma 4 31B"]
ft_def = M.fit(g31, "MLX 4-bit (g64)", 24, 32768)
ft_raise = M.fit(g31, "MLX 4-bit (g64)", 24, 32768, limit_gb=22 * GiB / GB)
say(f"  Gemma 4 31B 4-bit at 32k: weights {ft_def.weights_gb:.2f} + cache {ft_def.cache_gb:.3f} + overhead 1 = {ft_def.need_gb:.2f} GB")
say(f"  default limit 0.75 x 24 = {ft_def.limit_gb:.1f} GB: {ft_def.verdict}")
say(f"  raised with iogpu.wired_limit_mb=22528 (22 GiB = {22*GiB/GB:.2f} GB): GPU check {'passes' if ft_raise.fits_gpu else 'fails'}; "
    f"system left 24 - {ft_raise.need_gb:.2f} - 6 - 6 = {ft_raise.system_left_gb:+.2f} GB -> {ft_raise.verdict}")
ft_26 = M.fit(g26, "MLX 4-bit (g64)", 24, 32768)
p26, _, _ = M.decode_ceiling(g26, "MLX 4-bit (g64)", 307, 32768)
p31, _, _ = M.decode_ceiling(g31, "MLX 4-bit (g64)", 307, 32768)
say(f"  Gemma 4 26B-A4B instead: need {ft_26.need_gb:.2f} GB, {ft_26.verdict}; system left {ft_26.system_left_gb:+.2f} GB")
say(f"  decode planning at 32k: 26B-A4B {p26*ETA:.1f} tok/s vs 31B {p31*ETA:.1f} tok/s (bytes per step {g26.read_bytes('MLX 4-bit (g64)')/GB+g26.attn.bytes_per_sequence(32768)/GB:.2f} vs "
    f"{g31.read_bytes('MLX 4-bit (g64)')/GB+g31.attn.bytes_per_sequence(32768)/GB:.2f} GB)")
m8 = MODEL["8B-class dense"]
f8 = M.fit(m8, "MLX 4-bit (g64)", 24, 16384)
p8, _, _ = M.decode_ceiling(m8, "MLX 4-bit (g64)", 307, 16384)
say(f"  8B-class dense 4-bit at 16,384 tokens: {f8.weights_gb:.2f} + {f8.cache_gb:.3f} + 1 = {f8.need_gb:.2f} GB; {f8.verdict}; system left {f8.system_left_gb:+.2f} GB; "
    f"decode planning {p8*ETA:.1f} tok/s")
say(f"  rule for a 24 GB developer laptop: weights + cache + overhead <= 24 - 12 = 12 GB; longest 8B-class context {M.max_context(m8, 'MLX 4-bit (g64)', 24):,} tokens")
f26c = M.fit(g26, "MLX 4-bit (g64)", 24, 32768, apps_gb=2.0)
say(f"  Gemma 4 26B-A4B with the developer's apps cut to 2 GB: system left {f26c.system_left_gb:+.2f} GB -> {f26c.verdict}")
mc31 = M.max_context(g31, "MLX 4-bit (g64)", 24)
say(f"  longest Gemma 4 31B context that passes both checks on 24 GB at the default limit: {mc31:,} tokens")

# L. Aldermoor: a Mac Studio in the air gap (synthetic case) --------------------------------------------------------
say("")
say("L. ALDERMOOR: A MAC STUDIO M5 ULTRA 512 GB PROPOSED FOR AIR-GAPPED RECORDS SUMMARISATION (case event)")
oss = MODEL["gpt-oss-120b"]
w = oss.weight_bytes("MXFP4 (g32)") / GB
rec = oss.attn.bytes_per_sequence(32768) / GB
nmem = M.max_sequences(oss, "MXFP4 (g32)", 512, 32768)
say(f"  gpt-oss-120b weights {w:.2f} GB; one 32,768-token record {rec:.3f} GB; records that fit in 0.75 x 512 = 384 GB: {nmem}")
for B in (1, 8, 32, 64, 128):
    per, agg, ms = M.decode_ceiling(oss, "MXFP4 (g32)", 1200, 32768, B)
    rb = oss.read_bytes("MXFP4 (g32)", B) / GB
    say(f"  batch {B:3d}: weights read {rb:6.2f} GB + caches {B*rec:7.2f} GB; step >= {ms:6.1f} ms; each <= {per:5.1f} tok/s; together <= {agg:6.0f} "
        f"(two-die planning share {etas[('M5 Ultra','Q4_0')]:.3f}: {agg*etas[('M5 Ultra','Q4_0')]:6.0f})")
node_bw = 8 * 3.35e12
rep_bw = 4 * 3.35e12
for B in (64, 360):
    half = B // 2
    step = (oss.read_bytes("MXFP4 (g32)", half) + half * rec * GB) / rep_bw
    say(f"  H100 node, 2 replicas x 4 GPUs (13.4 TB/s each), {B} records ({half} per replica): step >= {step*1e3:.1f} ms; "
        f"together <= {B/step:,.0f} tok/s")
pf_mac = M.prefill_seconds(5.13e9, 32768, comp["M5 Ultra"], attn_flops(oss, 32768))
pf_node = M.prefill_seconds(5.13e9, 32768, 8 * 989e12 * 0.5, attn_flops(oss, 32768))
say(f"  prefill of one 32k record: Studio >= {pf_mac:.1f} s at {comp['M5 Ultra']/1e12:.1f} TFLOP/s achieved; node >= {pf_node:.2f} s at 50% of 8 x 989 TFLOP/s")
say(f"  ratio of compute {8*989e12*0.5/comp['M5 Ultra']:.0f}x; ratio of listed bandwidth {node_bw/1.2e12:.1f}x")
say("  maximum continuous power: Mac Studio 480 W (S-0114); records a day are not a case fact, so no energy comparison is made")


# M. Review additions: fixed cost per step, gpt-oss BF16 share, Apple residual test, prefix reuse, two-die prefill, binary memory
say("")
say("M. FURTHER DERIVATIONS")
say("  measured step minus ideal read time at the listed bandwidth (fixed cost per step, a proposal):")
for chip, bw, cores, res_, build in D.LLAMACPP:
    offs = []
    for f_, (pp, tg) in res_.items():
        size = D.LLAMA7B_GIB[f_] * GiB
        offs.append(f"{f_} {1e3/tg:.2f} - {size/(bw*GB)*1e3:.2f} = {1e3/tg - size/(bw*GB)*1e3:.2f} ms")
    say(f"    {chip:9s} " + "; ".join(offs))
ideal = MODEL["Gemma 4 26B-A4B"].read_bytes("MLX 4-bit (g64)") / (614 * GB) * 1e3
say(f"  Gemma 4 26B-A4B on M5 Max, empty context: ideal step {ideal:.2f} ms; + 2.4 ms fixed = {ideal+2.4:.2f} ms -> {1e3/(ideal+2.4):.0f} tok/s; share 0.791 -> {0.791*1e3/ideal:.0f}")
i70 = MODEL["70B-class dense"].read_bytes("MLX 4-bit (g64)") / (614 * GB) * 1e3
say(f"  70B-class on M5 Max: ideal {i70:.2f} ms; + 2.4 -> {1e3/(i70+2.4):.1f} tok/s; share 0.791 -> {0.791*1e3/i70:.1f}")
for name in ("gpt-oss-120b", "gpt-oss-20b"):
    m = MODEL[name]; rb = m.read_bytes("MXFP4 (g32)") / GB; bf = m.bf16_b * 2
    say(f"  {name} batch-1 read {rb:.2f} GB, of which BF16 attention + embeddings {bf:.2f} GB ({bf/rb*100:.0f}%); "
        f"without the input-embedding half ({0.58*2:.2f} GB, assumed half of 1.16e9) {rb-1.16:.2f} GB")
say(f"  Apple gpt-oss-20b residual test: embeddings 1.16e9 from 16 to 4.5 bits saves {1.16e9*11.5/8/GB:.2f} GB -> {13.86-1.16e9*11.5/8/GB:.2f} GB vs Apple 12.08; "
    f"also attention 0.64e9 saves {0.64e9*11.5/8/GB:.2f} GB -> {13.86-1.16e9*11.5/8/GB-0.64e9*11.5/8/GB:.2f} GB")
m = MODEL["Gemma 4 26B-A4B"]
pro = {"reuse": 0.59 + 800 / 91.5, "no reuse": 14.4 + 800 / 91.5}
mx_ = {"reuse": 0.30 + 800 / 183.0, "no reuse": 7.2 + 800 / 183.0}
say(f"  agent step, Gemma 4 26B-A4B at 30k: M5 Pro {pro['reuse']:.1f} s with reuse, {pro['no reuse']:.1f} s without; "
    f"M5 Max {mx_['reuse']:.1f} s / {mx_['no reuse']:.1f} s; reuse saves {pro['no reuse']-pro['reuse']:.1f} s on M5 Pro; "
    f"M5 Max saves {pro['reuse']-mx_['reuse']:.1f} s with reuse and {pro['no reuse']-mx_['no reuse']:.1f} s without")
say(f"  prefill per core: M5 Max {comp['M5 Max']/40/1e12:.3f}, M5 Ultra {comp['M5 Ultra']/80/1e12:.3f} TFLOP/s ({comp['M5 Ultra']/80/(comp['M5 Max']/40)*100:.0f}%); "
    f"Ultra / Max = {comp['M5 Ultra']/comp['M5 Max']:.2f}")
say(f"  shares against Apple's bandwidth: M5 {31.88*3.56*GiB/GB/153*100:.1f}%, M5 Ultra {179.10*3.56*GiB/GB/1200*100:.1f}% (table lists 154 and 1,228 GB/s)")
say(f"  binary memory: 128 GiB = {128*GiB/GB:.1f} GB; 0.75 -> {0.75*128*GiB/GB:.1f} GB; longest 70B context (one seq, GPU side) "
    f"({0.75*128*GiB/GB:.1f} - 40.38) / 327,680 B = {(0.75*128*GiB-40.38e9)/327680:,.0f}; at 2/3 of 128 GiB {(2/3*128*GiB-40.38e9)/327680:,.0f}")
say(f"  dense model filling 0.75 of smaller configurations: M5 16 GB {153/12:.2f} tok/s; M5 Pro 48 GB {307/36:.2f}; M5 Max 36 GB {460/27:.2f}")

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(L) + "\n")
summary = {"planning_efficiency": round(ETA, 4), "m5max_achieved_tflops": round(comp["M5 Max"] / 1e12, 2),
           "m5_over_m4_prompt_compute": round(comp["M5"] / comp["M4"], 3), "seq70b_32k_128gb": n70,
           "max_context_70b_128gb": mc70, "aldermoor_records_in_memory": nmem,
           "validation_residual_median_gb": round(statistics.median(res), 3)}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(L))
