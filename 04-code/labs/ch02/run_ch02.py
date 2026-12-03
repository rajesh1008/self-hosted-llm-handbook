"""Lab 2.1 (tier T0): the control matrix, the responsibility inventory, plaintext exposure,
serverless versus dedicated break-even, and replica availability for Saffron Ledger (synthetic).

Run from 04-code/:  python3 labs/ch02/run_ch02.py
Inputs: shlh/deploy/modes.py, shlh/synth/saffron_modes.py, runs/ch01/by_workload.csv (Lab 1.1).
Outputs: runs/ch02/*.csv, exposure.txt, derived.txt.
Prices are dated observations recorded in 06-research/source-register.md (S-0012, S-0013);
throughput ceilings are the illustrative H100 upper bounds of Chapter 1, not measurements.
"""
import os, sys, csv, json
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.deploy.modes import (MODES, MODE_IDS, LAYERS, MATRIX, DUTIES, layer_counts, duty_counts,
                               request_path, exposure_summary)
from shlh.synth.saffron_modes import MODE_TABLE
from shlh.calculators import endpoint_breakeven as eb
from shlh.calculators import availability as av

OUT = os.path.join(CODE, "runs", "ch02"); os.makedirs(OUT, exist_ok=True)
D = []  # derived.txt lines


def say(s=""):
    D.append(s)


# 1. Control matrix ---------------------------------------------------------
with open(os.path.join(OUT, "control_matrix.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["layer"] + MODE_IDS)
    for layer in LAYERS:
        w.writerow([layer] + [MATRIX[m][layer][0] for m in MODE_IDS])
with open(os.path.join(OUT, "layer_counts.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mode", "O", "S", "V", "D", "X"])
    for m in MODE_IDS:
        c = layer_counts(m); w.writerow([m] + [c[k] for k in "OSVDX"])
say("CONTROL MATRIX: layers held by the organisation (O), shared (S), vendor (V), dispersed (D), unavailable (X)")
for m, label in MODES:
    c = layer_counts(m)
    say(f"  {label:38s} O {c['O']}  S {c['S']}  V {c['V']}  D {c['D']}  X {c['X']}")

# 2. Responsibility inventory ----------------------------------------------
with open(os.path.join(OUT, "duties.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["duty"] + MODE_IDS); [w.writerow(r) for r in DUTIES]
say("")
say(f"RESPONSIBILITY INVENTORY: {len(DUTIES)} operating duties; how many the organisation carries alone (O) or shares (S)")
for m, label in MODES:
    c = duty_counts(m)
    say(f"  {label:38s} alone {c['O']:2d}  shared {c['S']:2d}  vendor {c['V']:2d}  n/a {c['-']:2d}")

# 3. Plaintext exposure for one knowledge-assistant request -----------------
scen = [
    ("on_device", {}, "on-device engine on a managed laptop"),
    ("desk_side", {}, "desk-side engine, own logs"),
    ("rented_gpu", {}, "rented GPU, firm's own telemetry"),
    ("rented_gpu", {"saas_tracing_with_prompts": True}, "rented GPU, hosted tracing captures prompts"),
    ("managed_serverless", {}, "managed endpoint, zero retention"),
    ("managed_serverless", {"provider_retention_days": 30}, "managed endpoint, stored responses (30 days)"),
    ("frontier_api", {"abuse_monitoring_days": 30}, "frontier API with 30-day abuse retention"),
    ("frontier_api", {"saas_tracing_with_prompts": True, "abuse_monitoring_days": 30}, "frontier API and hosted tracing"),
]
lines = ["Plaintext exposure of one knowledge-assistant prompt (modelled from configuration, not measured)", ""]
rows = []
for mode, kw, label in scen:
    hops = request_path(mode, **kw); s = exposure_summary(hops)
    rows.append((label, s["n_outside_readers"], s["n_outside_storers"], "; ".join(s["outside_readers"]) or "none"))
    lines.append(f"{label}")
    for h in hops:
        lines.append(f"    {h.component:38s} run by {h.operator:22s} plaintext={'yes' if h.reads_plaintext else 'no':3s} retained={h.retains}")
    lines.append(f"    outside parties able to read: {s['n_outside_readers']}; outside parties storing for days: {s['n_outside_storers']}")
    lines.append("")
open(os.path.join(OUT, "exposure.txt"), "w").write("\n".join(lines))
with open(os.path.join(OUT, "exposure.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scenario", "outside_readers", "outside_storers", "who"]); [w.writerow(r) for r in rows]
say("")
say("PLAINTEXT EXPOSURE (outside readers, outside storers)")
for r in rows:
    say(f"  {r[0]:48s} {r[1]}  {r[2]}   {r[3]}")

# 4. Serverless versus dedicated ------------------------------------------------
# Observed prices (secondary, dated): serverless open-weight MoE (gpt-oss-120B) USD 0.15 in / 0.60 out per Mtok,
# dedicated H100 endpoint USD 5.49 per GPU-hour, raw H100 cluster on demand USD 3.99 (same provider, page dated
# 24 Nov 2026, dedicated rates stated as of July 2026); the provider's own docs illustrate an H100 at about USD 3/hour.
P_IN, P_OUT = 0.15, 0.60
HOURLY = {"illustrative docs rate 3.00": 3.00, "raw cluster on demand 3.99": 3.99, "dedicated endpoint 5.49": 5.49}
wl = list(csv.DictReader(open(os.path.join(CODE, "runs", "ch01", "by_workload.csv"))))
WEEKDAY_EQUIV = 22 + 9 * 0.15   # weekday-equivalent days in October 2026 (weekends at 15% of a weekday)
BUSINESS_HOURS = 10
CEIL_8B_PREFILL, CEIL_8B_DECODE = 30_906, 13_402   # Chapter 1 upper bounds, 8B at 1 byte, batch 32
say("")
say(f"SERVERLESS VERSUS DEDICATED (open-weight serverless at USD {P_IN}/{P_OUT} per Mtok, no cache discount applied)")
say(f"  one dedicated GPU-month = 730 h x rate: " + ", ".join(f"{k} -> USD {eb.dedicated_month(v):,.0f}" for k, v in HOURLY.items()))
tot_sv = 0; tot_api = 0; out_rows = []
for r in wl:
    i = int(r["input_tokens"]) / 1e6; o = (int(r["output_tokens"]) + int(r["reasoning_tokens"])) / 1e6
    sv = eb.serverless_month(i, o, P_IN, P_OUT); bp = eb.blended_price(i, o, P_IN, P_OUT)
    mult = eb.breakeven_multiple(sv, 5.49)
    be_rate = eb.breakeven_mtok_per_hour(5.49, bp)
    peak_tps = (i + o) * 1e6 / WEEKDAY_EQUIV / BUSINESS_HOURS / 3600
    tot_sv += sv; tot_api += float(r["usd"])
    out_rows.append([r["workload"], round(i, 1), round(o, 1), round(float(r["usd"]), 2), round(sv, 2), round(bp, 4),
                     round(mult, 1), round(be_rate, 2), round(eb.required_tokens_per_second(be_rate)), round(peak_tps)])
    say(f"  {r['workload']:20s} in {i:8.1f} Mtok out {o:6.1f} Mtok  API USD {float(r['usd']):9,.0f}  serverless USD {sv:7,.0f}"
        f"  blended {bp:.4f}/Mtok  dedicated(5.49) needs x{mult:5.1f} volume = {be_rate:5.1f} Mtok/h ({eb.required_tokens_per_second(be_rate):,.0f} tok/s, 24x7)"
        f"  business-hour mean {peak_tps:,.0f} tok/s")
with open(os.path.join(OUT, "breakeven.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["workload", "input_mtok", "output_mtok", "api_usd_oct", "serverless_usd", "blended_usd_per_mtok",
                "breakeven_multiple_h100_5_49", "breakeven_mtok_per_hour", "breakeven_tokens_per_second", "business_hour_mean_tps"])
    w.writerows(out_rows)
say(f"  ALL SEVEN WORKLOADS on the serverless open-weight price: USD {tot_sv:,.0f} a month, against token API spend USD {tot_api:,.0f}")
say(f"  ratio of one dedicated H100 endpoint month (USD {eb.dedicated_month(5.49):,.0f}) to the whole estate on serverless: {eb.dedicated_month(5.49)/tot_sv:.2f}")
inv = [r for r in out_rows if r[0] == "invoice_extraction"][0]
say(f"  invoice_extraction hand check: {inv[1]} x 0.15 + {inv[2]} x 0.60 = USD {inv[1]*0.15 + inv[2]*0.60:,.1f}; 4,007.7 / that = x{4007.7/(inv[1]*0.15+inv[2]*0.60):.1f}")
say(f"  invoice business-hour mean {inv[9]:,} tok/s against the 8B-class ceilings of Chapter 1 (prefill {CEIL_8B_PREFILL:,}, decode {CEIL_8B_DECODE:,} at batch 32)")
mix_in = inv[1] / (inv[1] + inv[2])
busy_s_per_tok = mix_in / CEIL_8B_PREFILL + (1 - mix_in) / CEIL_8B_DECODE
cap = 1 / busy_s_per_tok
say(f"  invoice mix is {mix_in:.1%} input; mixed ceiling = 1 / ({mix_in:.3f}/{CEIL_8B_PREFILL} + {1-mix_in:.3f}/{CEIL_8B_DECODE}) = {cap:,.0f} tok/s")
be_tps = eb.required_tokens_per_second(eb.breakeven_mtok_per_hour(5.49, inv[5]))
say(f"  utilisation of one such GPU over the month at today's volume: {(inv[1]+inv[2])*1e6/cap/3600/730:.1%}; at the break-even rate {be_tps:,.0f} tok/s: {be_tps/cap:.1%}")
full = eb.dedicated_cost_per_mtok(5.49, cap, 1.0)
say(f"  u* check: fully used cost {full:.4f}/Mtok / serverless {inv[5]:.4f} = {full/inv[5]:.3f}")
say(f"  business-hour load at break-even volume: {inv[9]:,} x {inv[6]} = {inv[9]*inv[6]:,.0f} tok/s = {inv[9]*inv[6]/cap:.0%} of the {cap:,.0f} ceiling")
cod = [r for r in out_rows if r[0] == "coding_assistant"][0]
mix_c = cod[1] / (cod[1] + cod[2]); cap_c = 1 / (mix_c / CEIL_8B_PREFILL + (1 - mix_c) / CEIL_8B_DECODE)
say(f"  coding_assistant: mix {mix_c:.1%} input, ceiling {cap_c:,.0f} tok/s; business-hour load at break-even {cod[9]:,} x {cod[6]} = {cod[9]*cod[6]:,.0f} tok/s = {cod[9]*cod[6]/cap_c:.0%}")
say(f"  whole-estate sensitivity: dedicated rate matching USD {tot_sv:,.2f} = {tot_sv/730:.2f}/h; multiples " + ", ".join(f"{r:.2f}/h -> {730*r/tot_sv:.2f}" for r in (5.49, 3.99, 3.00, 65/90)))
ka = [r for r in out_rows if r[0] == "knowledge_assistant"][0]
cacheable = ka[1] * 3500 / 9000; saving = cacheable * P_IN * 0.5
say(f"  cache sensitivity (assumed 50% cached-input discount): knowledge_assistant cacheable {cacheable:.1f} Mtok (3,500 of 9,000), saving USD {saving:.0f}; bill {ka[4]:.0f} -> {ka[4]-saving:.0f}; break-even multiple {ka[6]} -> {eb.dedicated_month(5.49)/(ka[4]-saving):.1f}")
say(f"  serverless price covers raw GPU cost (3.99/h) at pool utilisation {eb.dedicated_cost_per_mtok(3.99, cap, 1.0)/inv[5]:.1%}; at 5.49/h {full/inv[5]:.1%}")
for name, rate in HOURLY.items():
    say(f"  cost per Mtok on one dedicated GPU at {name}: at 100% {eb.dedicated_cost_per_mtok(rate, cap, 1.0):.3f}, at 30% {eb.dedicated_cost_per_mtok(rate, cap, 0.3):.3f}, at 10% {eb.dedicated_cost_per_mtok(rate, cap, 0.1):.3f}")
say(f"  generic break-even (provider docs illustration): USD 3.00/h / USD 1.00 per Mtok = {eb.breakeven_mtok_per_hour(3.0, 1.0):.0f} Mtok/h = {eb.breakeven_mtok_per_hour(3.0,1.0)*24:.0f} Mtok/day")
say(f"  managed premium on the same GPU class: 5.49 / 3.99 = {5.49/3.99:.3f}")
inr = 65; say(f"  IndiaAI subsidised rate (reported June 2026) Rs {inr}/GPU-hour = USD {inr/90:.2f} at the case rate of 90; a month = Rs {730*inr:,} = USD {730*inr/90:,.0f}")

# 5. Availability ----------------------------------------------------------------
say("")
say("AVAILABILITY OF WHAT YOU OPERATE")
g = av.gpu_days_per_interruption(16_384, 54, 419)
say(f"  Llama 3 pre-training report: 419 unexpected interruptions, 54 days, about 16,384 H100s -> one per {g:,.0f} GPU-days")
say(f"    one 8-GPU server: one per {g/8:,.0f} days; one GPU: one per {g/365:.1f} GPU-years (training load, hardware and software causes)")
for lam, r in [(1, 8), (0.25, 8), (1, 1)]:
    u = av.unavailability_single(lam, r)
    say(f"  one replica, {lam} failure(s)/month, {r} h to restore: unavailability {u:.4%}, availability {1-u:.3%}, {av.downtime_minutes_per_month(u):.0f} min/month down")
say(f"  99.9% allows {av.downtime_minutes_per_month(0.001):.1f} min/month; with 8 h to restore that is {av.allowed_failures_per_month(0.999, 8):.3f} failures/month (one per {1/av.allowed_failures_per_month(0.999, 8):.1f} months)")
for c in (0.0, 0.05, 0.2):
    u2 = av.unavailability_replicated(1, 8, 2, c)
    say(f"  two replicas, 1 failure/month each, 8 h restore, common-cause share {c:.0%}: unavailability {u2:.5%} ({av.downtime_minutes_per_month(u2):.1f} min/month)")
say(f"  people for a one-tier rota with nobody on call more than one week in four: {av.oncall_people(4)}; primary and secondary, nobody in either role more than one week in four: {av.oncall_people(4, 2)}")
lam8 = 730 / (g / 8 * 24); lam1 = 730 / (g * 24)
for name, lam in [("pessimistic assumption", 1.0), ("8-GPU server at the Llama 3 rate", lam8), ("1-GPU server at the Llama 3 rate", lam1)]:
    u = av.unavailability_single(lam, 8)
    say(f"  {name}: {lam:.4f} failures/month, 8 h restore -> {u:.3%} unavailable, {av.downtime_minutes_per_month(u):.1f} min/month")
say(f"  longest repair meeting 99.9% at the 8-GPU rate: 43.8 / {lam8:.3f} = {43.8/lam8/60:.2f} h")

# 6. Saffron Ledger mode table (the chapter's artefact) ---------------------------
with open(os.path.join(OUT, "mode_table.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["workload", "mode", "status", "reason"])
    for wk, rows_ in MODE_TABLE.items():
        for m, st, why in rows_:
            w.writerow([wk, m, st, why])
modes_in_use = sorted({m for rows_ in MODE_TABLE.values() for m, st, _ in rows_ if st in ("current", "examine")})
say("")
say(f"MODE TABLE: {sum(len(v) for v in MODE_TABLE.values())} workload-mode pairs; modes current or under examination: {', '.join(modes_in_use)} ({len(modes_in_use)} of 7)")

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(D) + "\n")
json.dump({"serverless_estate_usd": round(tot_sv, 2), "token_api_usd": round(tot_api, 2),
           "dedicated_h100_month_usd": round(eb.dedicated_month(5.49), 1),
           "invoice_breakeven_multiple": inv[6], "gpu_days_per_interruption": round(g)},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(D))
