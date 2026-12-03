"""Chapter 1 lab: decompose Saffron Ledger's October 2026 token bill (synthetic data).

Run from 04-code/:  python3 labs/ch01/run_ch01.py
Writes runs/ch01/{bill.txt, by_workload.csv, components.csv, levers.csv, agent_growth.csv, derived.txt, triage.csv}
"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shlh.calculators.token_bill import (TIERS, PriceCard, decompose, cost_of, agent_session_input,
                                         agent_session_cost, coefficient_of_variation)
from shlh.synth.saffron_ledger import generate, CODING, SEED

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs", "ch01")
os.makedirs(OUT, exist_ok=True)
INR = 90.0  # case-ledger planning rate, not a market quote

recs, daily, audio = generate()
by_w, by_p, comp = decompose(recs)
token_total = sum(l.cost for l in by_w.values())
total = token_total + audio

lines = []
p = lines.append
p(f"Saffron Ledger (fictional), October 2026, synthetic usage sample, seed {SEED}")
p(f"records in sample: {len(recs):,}")
p("")
p(f"{'workload':22s} {'calls':>11s} {'input Mtok':>11s} {'output Mtok':>12s} {'reason Mtok':>12s} {'USD':>10s} {'share':>6s}")
order = sorted(by_w, key=lambda k: -by_w[k].cost)
for k in order:
    l = by_w[k]
    p(f"{k:22s} {l.calls:11,.0f} {l.input/1e6:11,.1f} {l.output/1e6:12,.1f} {l.reasoning/1e6:12,.1f} {l.cost:10,.0f} {l.cost/total:6.1%}")
p(f"{'audio transcription':22s} {'':>11s} {'':>11s} {'':>12s} {'':>12s} {audio:10,.0f} {audio/total:6.1%}")
p(f"{'TOTAL':22s} {sum(l.calls for l in by_w.values()):11,.0f} {'':>11s} {'':>12s} {'':>12s} {total:10,.0f}")
p(f"total in INR at the case planning rate of {INR:.0f}: Rs {total*INR/1e5:,.1f} lakh")
p("")
p("by purpose (token lines only)")
for k in sorted(by_p, key=lambda k: -by_p[k].cost):
    l = by_p[k]
    p(f"  {k:12s} calls {l.calls:11,.0f}   USD {l.cost:10,.0f}   {l.cost/token_total:6.1%}")
p("by cost component (token lines only)")
for k in ["uncached input", "cached input", "visible output", "reasoning"]:
    p(f"  {k:15s} USD {comp[k]:10,.0f}   {comp[k]/token_total:6.1%}")
hidden = comp["reasoning"] + sum(by_p[k].cost for k in by_p if k != "primary")
# reasoning on non-primary calls is counted in both; remove the overlap
overlap = 0.0
for r in recs:
    if r["purpose"] != "primary":
        overlap += r["weight"] * r["reasoning_tokens"] * TIERS[r["tier"]].output / 1e6
hidden -= overlap
p(f"spend nobody sees in the product (reasoning + retries + guardrails + evaluation): USD {hidden:,.0f} = {hidden/token_total:.1%} of token spend")
tier_cost = {}
for r in recs:
    tier_cost[r["tier"]] = tier_cost.get(r["tier"], 0.0) + r["weight"] * cost_of(r)
p("by price tier (share of total bill)")
for k in sorted(tier_cost, key=lambda k: -tier_cost[k]):
    p(f"  {k:9s} USD {tier_cost[k]:10,.0f}   {tier_cost[k]/total:6.1%}")
open(os.path.join(OUT, "bill.txt"), "w").write("\n".join(lines) + "\n")

with open(os.path.join(OUT, "by_workload.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["workload", "calls", "input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "usd"])
    for k in order:
        l = by_w[k]; wr.writerow([k, round(l.calls), round(l.input), round(l.cached), round(l.output), round(l.reasoning), round(l.cost, 2)])
with open(os.path.join(OUT, "components.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["component", "usd"])
    for k, v in comp.items(): wr.writerow([k, round(v, 2)])
    for k in sorted(by_p):
        if k != "primary": wr.writerow([f"purpose:{k}", round(by_p[k].cost, 2)])
    wr.writerow(["audio", round(audio, 2)])

# levers: recompute the bill under one change at a time
def bill_with(mod):
    s = 0.0
    for r in recs:
        r2 = mod(dict(r))
        if r2 is None: continue
        s += r2["weight"] * cost_of(r2)
    return s
levers = {
    "reasoning off for tax_notice_triage": lambda r: dict(r, reasoning_tokens=0) if r["workload"] == "tax_notice_triage" else r,
    "halve reasoning on knowledge_assistant": lambda r: dict(r, reasoning_tokens=r["reasoning_tokens"] // 2) if r["workload"] == "knowledge_assistant" else r,
    "cache hit 50%->90% on knowledge_assistant prefix": "CACHE",
    "drop staging evaluation replay": lambda r: None if r["purpose"] == "evaluation" else r,
    "coding sessions capped at 12 steps": lambda r: r,  # computed separately below; sizes where money sits, not a recommendation
    "move invoice_extraction to small tier": lambda r: dict(r, tier="small") if r["workload"] == "invoice_extraction" else r,
    "move tax_notice_triage to small tier, no reasoning": lambda r: dict(r, tier="small", reasoning_tokens=0) if r["workload"] == "tax_notice_triage" else r,
}
base_tok = token_total
res = []
for name, fn in levers.items():
    if name.startswith("coding"):
        continue
    if fn == "CACHE":
        import random
        rr = random.Random(7)
        def fn(r, rr=rr):
            if r["workload"] == "knowledge_assistant" and r["purpose"] != "guardrail" and r["cached_input_tokens"] == 0:
                # a miss becomes a hit with probability 0.8, taking overall hits from 50% to 90%
                if rr.random() < 0.8:
                    r["cached_input_tokens"] = min(r["input_tokens"], 3500)
            return r
    new = bill_with(fn)
    res.append((name, base_tok - new))
# coding cap: recompute coding records with steps > 12 removed (sessions end earlier)
cap = 12
saved = 0.0
for r in recs:
    if r["workload"] == "coding_assistant":
        step = (r["input_tokens"] - CODING["base"]) // CODING["per_step"]
        if step > cap:
            saved += r["weight"] * cost_of(r)
res.append(("coding sessions capped at 12 steps", saved))
res.sort(key=lambda x: -x[1])
with open(os.path.join(OUT, "levers.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["lever", "usd_saved_per_month", "share_of_token_bill"])
    for n_, s in res: wr.writerow([n_, round(s), round(s / base_tok, 6)])

# agent growth curve
F = TIERS["frontier"]
with open(os.path.join(OUT, "agent_growth.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["steps", "cumulative_input_tokens", "cost_no_cache_usd", "cost_80pct_cache_usd"])
    for s in range(1, 41):
        wr.writerow([s, agent_session_input(s, CODING["base"], CODING["per_step"]),
                     round(agent_session_cost(s, CODING["base"], CODING["per_step"], 800, F, 0.0), 4),
                     round(agent_session_cost(s, CODING["base"], CODING["per_step"], 800, F, 0.8), 4)])

# triage table
narrow = {"invoice_extraction": "yes", "tax_notice_triage": "yes", "knowledge_assistant": "partly",
          "contract_review": "no", "email_drafting": "partly", "meeting_summaries": "yes", "coding_assistant": "no"}
structured = {"invoice_extraction": "yes", "tax_notice_triage": "yes", "knowledge_assistant": "no",
              "contract_review": "no", "email_drafting": "no", "meeting_summaries": "no", "coding_assistant": "no"}
sensitive = {"invoice_extraction": "high", "tax_notice_triage": "high", "knowledge_assistant": "medium",
             "contract_review": "high", "email_drafting": "medium", "meeting_summaries": "high", "coding_assistant": "medium"}
with open(os.path.join(OUT, "triage.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["workload", "usd", "share", "daily_cv_weekdays", "narrow_task", "structured_output", "data_sensitivity", "first_look"])
    for k in order:
        # weekdays only: 1 October 2026 is a Thursday, so day d has weekday index (d + 2) % 7
        wk = [v for d, v in enumerate(daily[k], start=1) if (d + 2) % 7 < 5]
        cv = coefficient_of_variation(wk)
        share = by_w[k].cost / total
        first = "yes" if (narrow[k] == "yes" and share >= 0.04) else ("later" if narrow[k] == "partly" else "no")
        wr.writerow([k, round(by_w[k].cost), round(share, 4), round(cv, 3), narrow[k], structured[k], sensitive[k], first])

# hand-checkable derivations for the text
d = []
P = d.append
m = TIERS["mid"]
c1 = m.request_cost(1800, 600, 220)
P("ONE INVOICE EXTRACTION CALL on the mid tier ($2 input, $0.10 cached, $10 output per Mtok)")
P(f"  1,800 input tokens of which 600 cached, 220 output tokens")
P(f"  uncached 1,200 x $2/1e6 = ${1200*2/1e6:.6f}; cached 600 x $0.10/1e6 = ${600*0.1/1e6:.6f}; output 220 x $10/1e6 = ${220*10/1e6:.6f}")
P(f"  total ${c1:.6f}  ->  per million calls ${c1*1e6:,.0f}")
c2 = m.request_cost(1100, 500, 30, 650)
c2b = m.request_cost(1100, 500, 30, 0)
P("ONE TAX-NOTICE TRIAGE CALL, reasoning left on by default")
P(f"  1,100 input (500 cached), 30 visible output, 650 reasoning")
P(f"  with reasoning ${c2:.6f}; without ${c2b:.6f}; reasoning share of the call {1-c2b/c2:.1%}")
s = 18
tin = agent_session_input(s, CODING["base"], CODING["per_step"])
P(f"AGENT SESSION of {s} steps: base {CODING['base']:,} + {CODING['per_step']:,} new tokens per step, history resent")
P(f"  step k sends {CODING['base']:,} + k x {CODING['per_step']:,} tokens; sum over k=1..s is s x {CODING['base']:,} + {CODING['per_step']:,} x s(s+1)/2")
P(f"  total input tokens over the session = {tin:,}")
P(f"  doubling to {2*s} steps: {agent_session_input(2*s, CODING['base'], CODING['per_step']):,} (ratio {agent_session_input(2*s, CODING['base'], CODING['per_step'])/tin:.2f})")
P(f"  cost at frontier list prices, 800 output+reasoning per step: no cache ${agent_session_cost(s, CODING['base'], CODING['per_step'], 800, F, 0.0):.2f}; 80% prefix cache ${agent_session_cost(s, CODING['base'], CODING['per_step'], 800, F, 0.8):.2f}")

# --- additions after the independent review of 28 November 2026 ---
import numpy as np
P("")
P("PRICE RATIO FROM HARDWARE (illustrative H100 SXM bounds: 3.35 TB/s, 989 TFLOPS dense BF16 at 50% sustained)")
bw, flops = 3.35e12, 0.5 * 989e12
for P_params in (8e9, 70e9):
    pre = flops / (2 * P_params); dec1 = bw / P_params
    P(f"  {P_params/1e9:.0f}B params at 1 byte: prefill {pre:,.0f} tok/s; decode steps/s {dec1:,.1f}; ratio prefill/decode-per-sequence = {pre/dec1:,.1f} / batch")
P(f"  ratio = (0.5*989e12/2) / 3.35e12 = {flops/2/bw:.1f} / batch  (parameter count cancels); 5x price ratio <=> batch {flops/2/bw/5:.1f}")
kv_per_tok = 2 * 80 * 8 * 128 * 2  # K and V, 80 layers, 8 KV heads, head dim 128, 2 bytes (GQA 70B-class)
P(f"  KV cache per token (80 layers, 8 KV heads, dim 128, BF16): {kv_per_tok/1e6:.3f} MB")
kv_step = kv_per_tok * 32 * 2000
P(f"  batch 32 x 2,000-token contexts reads {kv_step/1e9:.1f} GB of KV per step; step time {(70e9+kv_step)/bw*1e3:.1f} ms vs {70e9/bw*1e3:.1f} ms weights only")
P(f"  80 GB card minus 70 GB weights leaves 10 GB = {10e9/kv_per_tok:,.0f} cached tokens in total, {10e9/kv_per_tok/32:,.0f} per sequence at batch 32")
P(f"  agent session at step 18 holds 12,000 + 18,000 = 30,000 tokens = {30000*kv_per_tok/1e9:.1f} GB of KV cache")

P("")
P("BELIEF TEST: invoice_extraction on one rented GPU (70B-class bounds above, H100 on-demand median USD 3.92/h, Nov 2026)")
inv = by_w["invoice_extraction"]
pre_h = inv.input / (flops / (2 * 70e9)) / 3600
dec_h = (inv.output + inv.reasoning) / (bw / 70e9 * 32) / 3600
busy = pre_h + dec_h
rate = 3.92
P(f"  prefill {inv.input/1e6:,.1f} Mtok / {flops/(2*70e9):,.0f} tok/s = {pre_h:,.0f} h; decode {(inv.output+inv.reasoning)/1e6:,.1f} Mtok / {bw/70e9*32:,.0f} tok/s = {dec_h:,.0f} h")
P(f"  busy {busy:,.0f} h of a 730 h month = {busy/730:.0%} utilisation (upper-bound throughput, so a lower bound on hours)")
P(f"  one GPU for the month: 730 x {rate} = USD {730*rate:,.0f}; mid-tier API line USD {inv.cost:,.0f}; same calls on small tier USD {inv.cost - dict(res)['move invoice_extraction to small tier']:,.0f}")
toks_h = bw / 70e9 * 32 * 3600
for u in (1.0, 0.31, 0.15):
    P(f"  output-token cost at {u:.0%} utilisation: USD {rate/(toks_h*u)*1e6:,.2f} per million (decode bound {toks_h/1e6:.2f} Mtok/h at full use)")

P("")
P("REASONING DISTRIBUTION, tax_notice_triage primary calls (sample)")
rr = np.array([r["reasoning_tokens"] for r in recs if r["workload"] == "tax_notice_triage" and r["purpose"] == "primary"])
P(f"  mean {rr.mean():.0f}, p50 {np.percentile(rr,50):.0f}, p95 {np.percentile(rr,95):.0f}, p99 {np.percentile(rr,99):.0f}, max {rr.max():.0f}")
P(f"  monthly reasoning cost at the mean: 400,000 x {rr.mean():.0f} x $10/M = USD {400000*rr.mean()*10/1e6:,.0f}; if every call used the p95: USD {400000*np.percentile(rr,95)*10/1e6:,.0f}")

P("")
P("WEEKDAY PEAK, tax_notice_triage: October 2026 has 22 weekdays; 5 (26 to 30 Oct) fall in the month-end window at x2.2")
m = (17 * 1 + 5 * 2.2) / 22
sd = (((17 * (1 - m) ** 2) + 5 * (2.2 - m) ** 2) / 21) ** 0.5
P(f"  noise-free: mean {m:.3f}v, sd {sd:.3f}v, CV {sd/m:.3f}; ordinary-day load = {1/2.2:.0%} of peak; average weekday load = {m/2.2:.0%} of peak")

P("")
P("CODING CAP ARITHMETIC")
s12 = agent_session_input(12, CODING["base"], CODING["per_step"]); s18 = agent_session_input(18, CODING["base"], CODING["per_step"])
P(f"  S(12) = {s12:,}; S(18) = {s18:,}; an 18-step session sends {1-s12/s18:.0%} fewer input tokens if stopped at 12")
P(f"  price-cut example: 18 -> 27 steps at half price: 0.5 x S(27)/S(18) = 0.5 x {agent_session_input(27, CODING['base'], CODING['per_step']):,}/{s18:,} = {0.5*agent_session_input(27, CODING['base'], CODING['per_step'])/s18:.2f}")
P(f"  80%-cache rule used in Figure 1.3: at step k, 80% of the earlier context (base + (k-1) x 1,000, the base already cached from earlier sessions) is a cache read; 40 steps cost ${agent_session_cost(40, CODING['base'], CODING['per_step'], 800, F, 0.8):.2f}")

P("")
P("HIDDEN VOLUME RECONCILIATION")
ev = by_p["evaluation"].cost; rt = by_p["retry"].cost; gd = by_p["guardrail"].cost
P(f"  reasoning {comp['reasoning']:,.0f} + evaluation {ev:,.0f} + retries {rt:,.0f} + guardrails {gd:,.0f} = {comp['reasoning']+ev+rt+gd:,.0f}")
P(f"  minus reasoning inside evaluation and retry calls, counted once: {overlap:,.0f}  ->  hidden volume USD {hidden:,.0f}")
inv_retry = sum(r["weight"] * cost_of(r) for r in recs if r["workload"] == "invoice_extraction" and r["purpose"] == "retry")
P(f"  invoice_extraction retries cost USD {inv_retry:,.0f} = {inv_retry/by_w['invoice_extraction'].cost:.1%} of that line")
inv_mean = by_w["invoice_extraction"].cost / by_w["invoice_extraction"].calls
P(f"  invoice_extraction mean cost per call in the lab USD {inv_mean:.6f} (cache hits 70% of calls, and input varies) vs worked-problem call USD {c1:.6f}")
open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(d) + "\n")
json.dump({"token_total_usd": round(token_total, 2), "audio_usd": audio, "total_usd": round(total, 2),
           "hidden_usd": round(hidden, 2), "inr_lakh": round(total * INR / 1e5, 2)},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(open(os.path.join(OUT, "bill.txt")).read())
print(open(os.path.join(OUT, "derived.txt")).read())
print(open(os.path.join(OUT, "levers.csv")).read())
print(open(os.path.join(OUT, "triage.csv")).read())
