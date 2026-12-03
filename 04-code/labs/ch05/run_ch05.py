"""Lab 5.1 (tier T0): build the open-weight tracker snapshot and derive what it implies.

Run from 04-code/:  python3 labs/ch05/run_ch05.py
Writes runs/ch05/: tracker.csv, tracker.md, memory.csv, moe.csv, candidates.csv, origin.csv,
derived.txt and summary.json. Model facts come from the dated sources named in
shlh/synth/field_snapshot.py; case requirements are synthetic.
"""
import csv, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.field.tracker import (FORMATS, bits_per_weight, weight_bytes, gpus_for_weights, headroom_gb, moe_split,
                                moe_params_read, decode_ceiling_tps, kv_bytes_per_token, origin_gates,
                                implied_frontier_rate, GB)
from shlh.synth import field_snapshot as F

OUT = os.path.join(CODE, "runs", "ch05"); os.makedirs(OUT, exist_ok=True)
H100_TBS = 3.35   # H100 SXM memory bandwidth used in Chapter 1
derived = []
def d(s=""):
    derived.append(s)

E = {e.key: e for e in F.ENTRIES}

# A. Tracker snapshot -------------------------------------------------------
rows = [e.as_row() for e in F.ENTRIES]
with open(os.path.join(OUT, "tracker.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def fmt_n(x):
    return "unknown" if x is None else (f"{x:,.0f}" if x >= 100 else f"{x:g}")
md = [f"# Open-weight tracker snapshot, {F.SNAPSHOT_DATE}", "",
      "Facts as stated by the sources named in each row (see 06-research/source-register.md); 'unknown' means no opened source states it.", "",
      "| Model | Publisher (origin) | Licence | Arch | Total / active B | Context | Inputs | Released | Sources |",
      "|---|---|---|---|---|---|---|---|---|"]
for e in F.ENTRIES:
    md.append(f"| {e.key} | {e.publisher} ({e.origin}) | {e.licence} | {e.arch} | {fmt_n(e.total_b)} / {fmt_n(e.active_b)} | "
              f"{fmt_n(e.context)} | {e.modalities} | {e.released} | {e.sources} |")
open(os.path.join(OUT, "tracker.md"), "w").write("\n".join(md) + "\n")

d(f"Chapter 5 derived quantities. Snapshot {F.SNAPSHOT_DATE}. Model facts are dated public sources; case figures synthetic.")
d("")
d("A. Snapshot composition")
moe = [e for e in F.ENTRIES if e.arch in ("moe", "hybrid-moe")]
d(f"  entries {len(F.ENTRIES)}; MoE or hybrid-MoE {len(moe)}; dense {sum(e.arch=='dense' for e in F.ENTRIES)}; unknown arch {sum(e.arch=='unknown' for e in F.ENTRIES)}")
by_origin = {}
for e in F.ENTRIES:
    by_origin[e.origin] = by_origin.get(e.origin, 0) + 1
d(f"  by origin: {by_origin}")
d(f"  licence class: " + str({c: sum(e.licence_class == c for e in F.ENTRIES) for c in ('osi', 'open-weight-custom', 'unknown')}))
ks = [e.fields_known() for e in F.ENTRIES]
d(f"  share of nine core fields known, mean {sum(ks)/len(ks):.0%}, lowest {min(ks):.0%} ({min(F.ENTRIES, key=lambda e: e.fields_known()).key})")
act = [(e.key, e.active_b / e.total_b) for e in moe if e.total_b and e.active_b]
for k, r in sorted(act, key=lambda x: x[1]):
    d(f"  {k:20s} active / total = {E[k].active_b:g} / {E[k].total_b:g} = {r:.1%}")

# B. Effective bits and memory -----------------------------------------------
d("")
d("B. Effective bits per weight = element bits + scale bits / block size")
for fmt, (el, sc, k) in FORMATS.items():
    d(f"  {fmt:6s} {el} + {sc}/{k} = {bits_per_weight(fmt):.3f}")
mem = []
for e in F.ENTRIES:
    if e.total_b is None:
        continue
    p = e.total_b * 1e9
    for fmt in ("BF16", "FP8", "MXFP4", "NVFP4"):
        r = {"model": e.key, "format": fmt, "weights_gb": round(weight_bytes(p, fmt) / GB, 1),
             "h100_80gb_needed": gpus_for_weights(p, fmt, 80)}
        for name, cap, u in F.DEVICES[1:]:
            r["headroom_" + ("box128" if cap == 128 else "node640")] = round(headroom_gb(p, fmt, cap, u), 1)
        mem.append(r)
with open(os.path.join(OUT, "memory.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(mem[0])); w.writeheader(); w.writerows(mem)
d("")
d("C. Weights only, GB = params x bits / 8 (decimal GB); GPUs = ceil(GB / (80 x 0.9))")
for k in ("gpt-oss-120b", "gemma-4-31b", "qwen3.5-397b-a17b", "deepseek-v4-flash", "deepseek-v4-pro", "mistral-large-4", "kimi-k3"):
    e = E[k]; p = e.total_b * 1e9
    parts = []
    for fmt in ("BF16", "FP8", "MXFP4"):
        gb = weight_bytes(p, fmt) / GB
        parts.append(f"{fmt} {e.total_b:g}e9 x {bits_per_weight(fmt):g} / 8 = {gb:,.1f} GB ({gpus_for_weights(p, fmt, 80)} GPU)")
    d(f"  {k:18s} " + "; ".join(parts))
d("  usable memory assumptions: GPU 90% of 80 GB = 72 GB; Nilgiri box 75% of 128 GB = 96 GB; Aldermoor node 90% of 640 = 576 GB")
d(f"  largest model whose MXFP4 weights fit 576 GB: 576e9 x 8 / 4.25 = {576e9*8/4.25/1e9:,.0f}B parameters")
d(f"  largest model whose MXFP4 weights fit 96 GB: 96e9 x 8 / 4.25 = {96e9*8/4.25/1e9:,.0f}B; at BF16 {96e9*8/16/1e9:,.0f}B")
d(f"  largest model whose MXFP4 weights fit 72 GB: 72e9 x 8 / 4.25 = {72e9*8/4.25/1e9:,.0f}B; at BF16 {72e9*8/16/1e9:,.0f}B")
fits_node = [e.key for e in F.ENTRIES if e.total_b and headroom_gb(e.total_b * 1e9, "MXFP4", 640) >= 0]
fits_box = [e.key for e in F.ENTRIES if e.total_b and headroom_gb(e.total_b * 1e9, "MXFP4", 128, 0.75) >= 0]
d(f"  fit the Aldermoor node at MXFP4: {len(fits_node)} of {sum(1 for e in F.ENTRIES if e.total_b)}; do not fit: "
  f"{[e.key for e in F.ENTRIES if e.total_b and e.key not in fits_node]}")
d(f"  fit the Nilgiri box at MXFP4: {len(fits_box)}; do not fit: {[e.key for e in F.ENTRIES if e.total_b and e.key not in fits_box]}")
ml = E["mistral-large-4"].total_b * 1e9
d(f"  Mistral Large 4 on the Aldermoor node at MXFP4: headroom {headroom_gb(ml, 'MXFP4', 640):.1f} GB for KV and activations ({headroom_gb(ml, 'MXFP4', 640)/8:.1f} GB per GPU)")

# C. MoE: what a decode step reads --------------------------------------------
moe_rows = []
d("")
d("D. MoE split from total, active, E and k: R = (total - active) / (1 - k/E), S = total - R")
for k in ("gemma-4-26b-a4b", "kimi-k3"):
    e = E[k]
    s, r = moe_split(e.total_b, e.active_b, e.experts, e.routed_per_token)
    f = e.routed_per_token / e.experts
    d(f"  {k:16s} k/E = {e.routed_per_token}/{e.experts} = {f:.5f}; R = ({e.total_b:g} - {e.active_b:g}) / {1-f:.5f} = {r:,.2f}B; S = {s:,.2f}B")
    for B in (1, 2, 8, 32, 64, 128, 256):
        pr = moe_params_read(e.total_b, e.active_b, e.experts, e.routed_per_token, B)
        moe_rows.append({"model": k, "batch": B, "share_routed_read": round(1 - (1 - f) ** B, 4),
                         "params_read_b": round(pr, 2), "share_of_total": round(pr / e.total_b, 4)})
    for B in (1, 8, 64, 256):
        rr = 1 - (1 - f) ** B
        d(f"    B = {B:3d}: 1 - (1 - {f:.5f})^{B} = {rr:.4f}; read {s:,.2f} + {r:,.2f} x {rr:.4f} = {s + r*rr:,.1f}B = {(s + r*rr)/e.total_b:.1%} of total")
with open(os.path.join(OUT, "moe.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(moe_rows[0])); w.writeheader(); w.writerows(moe_rows)

d("")
d(f"E. Decode ceilings on one H100 ({H100_TBS} TB/s), BF16 weights, weights read once per step, KV ignored")
g26, g31 = E["gemma-4-26b-a4b"], E["gemma-4-31b"]
ceil = []
for B in (1, 8, 32, 64, 128):
    pr26 = moe_params_read(g26.total_b, g26.active_b, g26.experts, g26.routed_per_token, B) * 1e9
    t26 = decode_ceiling_tps(pr26, "BF16", H100_TBS, B)
    t31 = decode_ceiling_tps(g31.total_b * 1e9, "BF16", H100_TBS, B)
    ceil.append((B, pr26 / 1e9, t26, t31))
    d(f"  B = {B:3d}: 26B-A4B reads {pr26/1e9:5.2f}B -> step {pr26*2/H100_TBS/1e12*1e3:6.2f} ms -> {t26:8,.0f} tok/s;"
      f"  31B dense reads 30.7B -> step {30.7e9*2/H100_TBS/1e12*1e3:5.2f} ms -> {t31:7,.0f} tok/s; ratio {t26/t31:.2f}")
d("  hand check at B = 1: 3.8e9 x 2 bytes / 3.35e12 = 2.27 ms -> 441 tok/s; 30.7e9 x 2 / 3.35e12 = 18.33 ms -> 55 tok/s")

# D. KV cache -----------------------------------------------------------------
d("")
d("F. KV cache per token and per full-context sequence")
kv70 = kv_bytes_per_token(80, 8, 128, 2)
d(f"  70B-class dense (Chapter 3): 2 x 80 layers x 8 KV heads x 128 dim x 2 bytes = {kv70:,.0f} bytes = {kv70/1024:.0f} KiB per token")
q = E["qwen3.5-397b-a17b"]
d(f"  Qwen3.5-397B-A17B: {q.kv_bytes_token/1024:.0f} KiB per token (secondary source); over 15 full-attention layers = {q.kv_bytes_token/15:,.0f} bytes per layer = K and V of {q.kv_bytes_token/15/2/2:,.0f} BF16 values each")
for name, b in (("70B-class dense", kv70), ("Qwen3.5-397B-A17B", q.kv_bytes_token)):
    d(f"  {name:18s} 262,144 tokens x {b:,.0f} bytes = {262144*b/2**30:,.1f} GiB per full-context sequence")
d(f"  ratio {kv70/q.kv_bytes_token:.1f}x: three quarters of Qwen3.5's layers keep a fixed-size state instead of a growing cache")

# E. Open-closed gap ------------------------------------------------------------
d("")
d("G. Open-closed gap (Epoch Capabilities Index)")
rates = []
for date, months, pts, src in F.GAP:
    rt = implied_frontier_rate(pts, months)
    rates.append(rt)
    d(f"  {date} ({src}): {pts} ECI points = {months} months -> implied frontier gain {pts}/{months} = {rt:.2f} points a month")
d(f"  'a year behind' at {rates[-1]:.2f} points a month = 12 x {rates[-1]:.2f} = {12*rates[-1]:.0f} points, {12*rates[-1]/F.GAP[-1][2]:.0f} times the measured gap")

# F. Candidate slots -------------------------------------------------------------
REQ = {"tax_notice_triage": {"inputs": "text", "min_context": 1100 + 30 + 650, "note": "Chapter 1 mean call"},
       "invoice_extraction": {"inputs": "image", "min_context": 1800 + 220, "note": "scanned invoices; Chapter 1 mean call"},
       "contract_review_eu_fallback": {"inputs": "text", "min_context": 38000 + 2500 + 4000, "note": "Chapter 1 mean contract call; EU-only host"}}
cand = []
for slot, keys in F.CANDIDATES.items():
    rq = REQ[slot]
    for k in keys:
        e = E[k]
        mod = "pass (claimed)" if rq["inputs"] in e.modalities or rq["inputs"] == "text" and e.modalities != "unknown" else ("unknown" if "unknown" in e.modalities or "not itemised" in e.modalities else "fail")
        ctx = "unknown" if e.context is None else ("pass (claimed)" if e.context >= rq["min_context"] else "fail")
        p = e.total_b * 1e9
        cand.append({"slot": slot, "model": k, "modality_gate": mod, "context_gate": ctx,
                     "min_context": rq["min_context"], "context": e.context or "",
                     "h100_bf16": gpus_for_weights(p, "BF16", 80), "h100_fp8": gpus_for_weights(p, "FP8", 80),
                     "h100_mxfp4": gpus_for_weights(p, "MXFP4", 80), "licence_class": e.licence_class,
                     "capability_gate": "unknown (golden set)"})
with open(os.path.join(OUT, "candidates.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cand[0])); w.writeheader(); w.writerows(cand)
d("")
d("H. Candidate slots from Chapters 3 and 4 (requirements synthetic)")
for c in cand:
    d(f"  {c['slot']:28s} {c['model']:18s} modality {c['modality_gate']:15s} context {c['context_gate']:15s} (need {c['min_context']:,}) "
      f"H100s BF16/FP8/MXFP4 {c['h100_bf16']}/{c['h100_fp8']}/{c['h100_mxfp4']}  licence {c['licence_class']}")
g = E["gemma-4-31b"].total_b * 1e9
d(f"  Gemma 4 31B on one H100 at FP8: weights {weight_bytes(g, 'FP8')/GB:.1f} GB, headroom {headroom_gb(g, 'FP8', 80):.1f} GB; at BF16 headroom {headroom_gb(g, 'BF16', 80):.1f} GB")

# G. Origin gates ------------------------------------------------------------------
org = []
for pol in F.POLICIES:
    for e in F.ENTRIES:
        gts = origin_gates(e, pol)
        org.append({"policy": pol.name, "model": e.key, **{k: v[0] for k, v in gts.items()}})
with open(os.path.join(OUT, "origin.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(org[0])); w.writeheader(); w.writerows(org)
d("")
d("I. Origin gates (origin and licence are gates; runtime and behaviour are tests; continuity is priced)")
for pol in F.POLICIES:
    rs = [r for r in org if r["policy"] == pol.name]
    d(f"  {pol.name}: origin fail {sum(r['origin']=='fail' for r in rs)}; licence pass {sum(r['licence']=='pass' for r in rs)}, "
      f"unknown {sum(r['licence']=='unknown' for r in rs)}, fail {sum(r['licence']=='fail' for r in rs)}; "
      f"both pass {sum(r['origin']=='pass' and r['licence']=='pass' for r in rs)} of {len(rs)}")

# H. Refresh arithmetic ------------------------------------------------------------
releases, days = 14, 22
d("")
d("J. Refresh cadence")
d(f"  one compilation (S-0050) lists {releases} open-weight releases from 1 to 22 November 2026: {releases}/{days} = {releases/days:.2f} a day")
d(f"  at that rate a 30-day refresh meets about {releases/days*30:.0f} new releases; a quarterly one (91 days) about {releases/days*91:.0f}")
d("  the tracker does not record every release; it records models that pass the slot filters (modality, context, licence class, origin rule where one exists, fit)")
open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(derived) + "\n")


# K. Review additions (hand-checkable) ------------------------------------------
import math as _m
d("")
d("K. Review additions")
core = ["licence", "arch", "total_b", "active_b", "context", "modalities", "reasoning", "released", "native_format"]
known = sum(round(e.fields_known() * 9) for e in F.ENTRIES)
d(f"  core fields: {', '.join(core)}; stated {known} of {9*len(F.ENTRIES)} = {known/(9*len(F.ENTRIES)):.0%}")
lo = min(F.ENTRIES, key=lambda e: e.fields_known())
d(f"  weakest entry {lo.key}: {round(lo.fields_known()*9)} of 9")
d(f"  gpt-oss-120b illustrative mixed-precision scenario (not a bound): assume 6B BF16 out of 117B; extra {6e9*11.75/8/GB:.3f} GB; total {(weight_bytes(117e9,'MXFP4')+6e9*11.75/8)/GB:.3f} GB")
pf = 0.5 * 989e12
for name, n in (("26B-A4B", 3.8e9), ("31B", 30.7e9)):
    ops = 2 * n * 38000
    d(f"  prefill 38,000 tokens on {name}: 2 x {n/1e9:g}e9 x 38,000 = {ops:.2e} ops; at half of 989 TFLOPS = {ops/pf:.2f} s")
naive, real = 576 - 500, 576 - weight_bytes(1000e9, "MXFP4") / GB
d(f"  Mistral Large 4 headroom: naive 4 bits {naive:.2f} GB, MXFP4 {real:.2f} GB; quarter bit costs {naive-real:.2f} GB = {(naive-real)/naive:.0%} of the naive headroom")
for nm, b in (("70B dense KV", 327680), ("Qwen3.5 KV", 30720)):
    for hr in (naive, real):
        t = hr * 1e9 / b
        d(f"    {nm}: {hr:.2f} GB / {b:,} B = {t:,.0f} tokens = {t/44500:.1f} contract calls of 44,500")
# offloading Kimi K3 on the node
s_, r_ = moe_split(2800, 104, 896, 16)
sgb, rgb = s_ * 1e9 * 4.25 / 8 / GB, r_ * 1e9 * 4.25 / 8 / GB
res = (576 - sgb) / rgb
d(f"  Kimi K3 offload: shared {sgb:.1f} GB, routed {rgb:,.1f} GB; resident share of bank (576 - {sgb:.1f}) / {rgb:,.1f} = {res:.1%}")
link, hbm = 8 * 64, 8 * 3.35e3
for B in (1, 64):
    frac = 1 - (1 - 16 / 896) ** B
    touched = rgb * frac
    fetched = touched * (1 - res)
    t = fetched / link + (touched * res + sgb) / hbm
    d(f"    B={B}: routed touched {touched:,.1f} GB, fetched {fetched:,.1f} GB over {link} GB/s; step {t*1e3:,.1f} ms -> {B/t:,.0f} tok/s")
full = 104e9 * 4.25 / 8 / GB
d(f"    all resident, B=1: {full:.1f} GB / {hbm/1e3:.1f} TB/s = {full/hbm*1e3:.2f} ms -> {1/(full/hbm):,.0f} tok/s")
f2 = (30.7 / 2 - 2.37) / 22.83
d(f"  ratio 2 batch: f = (15.35 - 2.37) / 22.83 = {f2:.3f}; B = ln({1-f2:.3f}) / ln(0.9375) = {_m.log(1-f2)/_m.log(0.9375):.1f}")
d(f"  half of bank: Gemma B = {_m.log(0.5)/_m.log(0.9375):.1f}; Kimi B = {_m.log(0.5)/_m.log(1-16/896):.1f}")
from scipy.stats import chi2
d(f"  Poisson 95% interval for 14: {chi2.ppf(0.025, 28)/2:.1f} to {chi2.ppf(0.975, 30)/2:.1f}; per day {chi2.ppf(0.025, 28)/2/22:.2f} to {chi2.ppf(0.975, 30)/2/22:.2f}")
d(f"  quarterly (91 days): 14/22 x 91 = {14/22*91:.1f}; P(no candidate in 30 days at p=0.1) = exp(-{14/22*30*0.1:.2f}) = {_m.exp(-14/22*30*0.1):.2f}")
z = 1.96; n_, x_ = 19, 2; ph = x_ / n_
c = (ph + z*z/(2*n_)) / (1 + z*z/n_); h = z * _m.sqrt(ph*(1-ph)/n_ + z*z/(4*n_*n_)) / (1 + z*z/n_)
d(f"  Wilson 95% for 2 of 19: {c-h:.2f} to {c+h:.2f}")
open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(derived) + "\n")

summary = {"snapshot": F.SNAPSHOT_DATE, "entries": len(F.ENTRIES), "moe_entries": len(moe),
           "fits_node_mxfp4": len(fits_node), "fits_box_mxfp4": len(fits_box),
           "kimi_k3_mxfp4_gb": round(weight_bytes(2800e9, "MXFP4") / GB, 1),
           "mistral_l4_mxfp4_gb": round(weight_bytes(1000e9, "MXFP4") / GB, 1),
           "kv_70b_kib": kv70 / 1024, "kv_qwen35_kib": 30,
           "gap_rate_points_per_month": rates[-1], "year_behind_points": 12 * rates[-1], "gap_rate_interpretation": "illustrative linear conversion, not observed growth",
           "gemma26_vs_31_ceiling_ratio_b1": round(ceil[0][2] / ceil[0][3], 2),
           "gemma26_vs_31_ceiling_ratio_b128": round(ceil[-1][2] / ceil[-1][3], 2)}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(derived))
