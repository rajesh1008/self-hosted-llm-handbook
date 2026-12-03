"""Lab 3.1 (tier T0): the self-host decision ledger for three Saffron Ledger workloads at three volumes.

Run from 04-code/:  python3 labs/ch03/run_ch03.py
Inputs: shlh/synth/saffron_decisions.py (which reads runs/ch01 and runs/ch02).
Outputs: runs/ch03/{ledger.csv, decisions.csv, gates.txt, gap.csv, naive.txt, team.csv, ledger.md, derived.txt, summary.json}
and decisions/ADR-0001-tax-notice-triage.md.
All case numbers are synthetic. Prices are dated observations (S-0012); salary bands S-0021.
"""
import os, sys, csv, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.decide.ledger import monthly_money, decide, weight_stability, tolerable_gap, naive_scorecard, gpus_needed
from shlh.synth import saffron_decisions as SD

OUT = os.path.join(CODE, "runs", "ch03"); os.makedirs(OUT, exist_ok=True)
DEC = os.path.join(CODE, "decisions"); os.makedirs(DEC, exist_ok=True)
D = []
say = D.append
WL = SD.workloads()
FTE = SD.FTE_MID

say("PEOPLE (S-0021 Bengaluru bands, April 2026 data; loading x1.30 and Rs 90/USD are case assumptions)")
say(f"  mid platform engineer: Rs {SD.MID_CTC_LAKH:.1f} lakh CTC x 1.30 = Rs {SD.MID_CTC_LAKH*1.3:.2f} lakh loaded = USD {SD.MID_CTC_LAKH*1e5*1.3/90:,.0f}/yr = USD {FTE:,.0f}/month")
say(f"  senior platform engineer: Rs {SD.SENIOR_CTC_LAKH:.1f} lakh -> USD {SD.FTE_SENIOR:,.0f}/month")
say(f"  one engineer-day (21 working days a month): USD {FTE/21:,.1f}")

# 1. Gates ------------------------------------------------------------------------
g = []
for w in WL.values():
    g.append(f"{w.label}")
    for o in w.options:
        g.append(f"  [{o.gate_state():7s}] {o.label} (mode {o.mode})")
        for name, (v, ev) in o.gates.items():
            g.append(f"      {name:17s} {v:7s} {ev}")
    g.append("")
open(os.path.join(OUT, "gates.txt"), "w").write("\n".join(g))

# 2. Ledger at three volumes --------------------------------------------------------
rows = []; drows = []
for w in WL.values():
    for v in SD.VOLUMES:
        res = decide(w, v, FTE)
        stab = weight_stability(w, v, FTE)
        for r in res["rows"]:
            m = r["money"]; o = r["option"]
            rows.append([w.key, v, o.key, o.mode, r["gate"], round(m.run), round(m.people), round(m.vendor_reserve),
                         round(m.total), m.gpus, round(r["score"], 2),
                         "" if r["verify_n"] is None else ("inf" if r["verify_n"] == math.inf else round(r["verify_n"])),
                         "yes" if r["verifiable"] else ("dearer than incumbent" if r["gstar"] is not None and r["gstar"] <= 0 else "no")])
        win = res["winner"]
        drows.append([w.key, v, win["option"].key if win else "none", res["status"],
                      round(win["money"].total) if win else "", round(res.get("band", 0)),
                      ";".join(t["option"].key for t in res["tie"]), round(stab, 3)])
with open(os.path.join(OUT, "ledger.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["workload", "volume_x", "option", "mode", "gates", "run_usd", "people_usd",
                                     "vendor_reserve_usd", "total_usd", "gpus", "residual_score",
                                     "examples_to_verify", "verifiable"]); wr.writerows(rows)
with open(os.path.join(OUT, "decisions.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["workload", "volume_x", "winner", "status", "winner_total_usd", "tie_band_usd",
                                     "options_in_band", "weight_stability"]); wr.writerows(drows)
say("")
say("LEDGER (USD per month; gates: pass / fail / unknown; residual score weights 0.4 latency, 0.4 control, 0.2 exit)")
for w in WL.values():
    say(f"  {w.label}: sizing {w.sizing_tps:,.0f} tok/s at 1x ({w.sizing_basis}); golden set the team can judge: {w.golden_feasible:,} examples")
    for v in SD.VOLUMES:
        line = []
        for r in rows:
            if r[0] == w.key and r[1] == v:
                line.append(f"{r[2]}[{r[4][0]}{'' if r[12]=='yes' else (',dearer' if r[12].startswith('dearer') else ',unverifiable')}] {r[8]:,}" + (f" ({r[9]} GPU)" if r[9] else "") + (f" n>={r[11]}" if r[11] not in ('', 'inf') else ""))
        d = [x for x in drows if x[0] == w.key and x[1] == v][0]
        say(f"    x{v:<3d} " + " | ".join(line) + f"  -> {d[2]} ({d[3]}); band USD {d[5]:,}; in band: {d[6]}; stability {d[7]:.1%}")

# 3. Tolerable capability gap -------------------------------------------------------
say("")
say("TOLERABLE CAPABILITY GAP g* = (incumbent total - challenger total) / (calls x volume x cost per error)")
grows = []
for w in WL.values():
    inc = [o for o in w.options if o.key == "api"][0]
    say(f"  {w.label}: {w.calls:,.0f} calls/month at 1x; cost per error USD {w.cost_per_error_usd} ({w.cost_per_error_basis})")
    for o in w.options:
        if o.key == "api":
            continue
        gs = [tolerable_gap(w, inc, o, v, FTE) for v in SD.VOLUMES]
        grows.append([w.key, o.key, o.gate_state()] + [round(x * 100, 3) for x in gs])
        say(f"    {o.key:10s} [{o.gate_state()}]  g* at x1 {gs[0]*100:7.3f} pts, x10 {gs[1]*100:7.3f} pts, x50 {gs[2]*100:7.3f} pts")
with open(os.path.join(OUT, "gap.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["workload", "challenger", "gates", "gstar_pts_x1", "gstar_pts_x10", "gstar_pts_x50"]); wr.writerows(grows)

# hand checks
t = WL["tax_notice_triage"]; c = WL["contract_review"]; inv = WL["invoice_extraction"]
ta = [o for o in t.options if o.key == "api"][0]; ts = [o for o in t.options if o.key == "serverless"][0]
m_api = monthly_money(t, ta, 1, FTE, False); m_sv = monthly_money(t, ts, 1, FTE, False)
say("")
say("HAND CHECK, tax-notice triage at 1x")
say(f"  serverless run: ({t.input_mtok:.1f} Mtok x 0.15) + ({t.output_mtok:.1f} Mtok x 0.60) = {t.input_mtok*0.15:.2f} + {t.output_mtok*0.60:.2f} = USD {m_sv.run:,.2f}")
say(f"  serverless people 0.10 FTE = USD {m_sv.people:,.0f}; vendor reserve 0.5/yr x 5 days x {FTE/21:,.1f} / 12 = USD {m_sv.vendor_reserve:,.1f}; total USD {m_sv.total:,.0f}")
say(f"  API run USD {m_api.run:,.2f}; people 0.05 FTE USD {m_api.people:,.0f}; reserve 1/yr x 15 days x {FTE/21:,.1f} / 12 = USD {m_api.vendor_reserve:,.1f}; total USD {m_api.total:,.0f}")
say(f"  saving USD {m_api.total-m_sv.total:,.0f}/month over {t.calls:,.0f} calls = USD {(m_api.total-m_sv.total)/t.calls:.5f} per call; / USD 3 per error = g* {(m_api.total-m_sv.total)/t.calls/3*100:.2f} points")
say(f"  per-call costs: API {m_api.run/t.calls:.5f}, serverless {m_sv.run/t.calls:.5f}")
ca = [o for o in c.options if o.key == "api"][0]; cs = [o for o in c.options if o.key == "selfhost"][0]
for v in SD.VOLUMES:
    a = monthly_money(c, ca, v, FTE, False); s = monthly_money(c, cs, v, FTE, False)
    say(f"  contract review x{v}: API {a.total:,.0f} vs EU self-host {s.total:,.0f} ({s.gpus} GPU); g* = {(a.total-s.total):,.0f} / ({c.calls:,.0f} x {v} x 400) = {(a.total-s.total)/(c.calls*v*400)*100:.3f} points")
say(f"  contract review per-call API cost USD {ca.api_monthly_usd/c.calls:.3f}; open model per call on serverless prices USD {(c.input_mtok*0.15+c.output_mtok*0.6)/c.calls:.4f}")
say(f"  if the open model missed 1 more clause in 100: error cost {c.calls:,.0f} x 0.01 x 400 = USD {c.calls*0.01*400:,.0f}/month, against an API line of USD {ca.api_monthly_usd:,.0f}")

# triage sizing at 50x
cap_t = [o for o in t.options if o.key == "selfhost"][0].capacity_tps
say("")
say("SIZING, tax-notice triage (queueable): month = 17 ordinary weekdays + 5 month-end weekdays at 2.2 + 9 weekend days at 0.15")
say(f"  day units {SD.DAY_UNITS:.2f}; peak day carries 2.2/{SD.DAY_UNITS:.2f} = {2.2/SD.DAY_UNITS:.4f} of the month")
say(f"  monthly tokens {t.input_mtok+t.output_mtok:.1f} M -> peak day {(t.input_mtok+t.output_mtok)*2.2/SD.DAY_UNITS:.2f} M -> {t.sizing_tps:,.0f} tok/s over 24 h")
say(f"  input share {t.input_mtok/(t.input_mtok+t.output_mtok):.3f}; mixed 8B-class ceiling {cap_t:,.0f} tok/s; at 70% target {cap_t*0.7:,.0f}")
for v in SD.VOLUMES:
    say(f"  x{v}: need {t.sizing_tps*v:,.0f} tok/s -> {gpus_needed(t.sizing_tps*v, cap_t, 0.7)} GPU(s)")
cap_i = [o for o in inv.options if o.key == "selfhost"][0].capacity_tps
say(f"  invoice: sizing {inv.sizing_tps:,.0f} tok/s at 1x; ceiling {cap_i:,.0f}; x10 -> {gpus_needed(inv.sizing_tps*10, cap_i, 0.7)} GPU, x50 -> {gpus_needed(inv.sizing_tps*50, cap_i, 0.7)} GPU")
cap_c = [o for o in c.options if o.key == "selfhost"][0].capacity_tps
say(f"  contract: sizing {c.sizing_tps:,.0f} tok/s at 1x; 70B-class ceiling {cap_c:,.0f}; x10 -> {gpus_needed(c.sizing_tps*10, cap_c, 0.7)} GPU, x50 -> {gpus_needed(c.sizing_tps*50, cap_c, 0.7)} GPU")

# crossover of serverless and self-host for triage, scanning volume
say("")
say("CROSSOVER, tax-notice triage: smallest volume multiple at which each per-GPU option costs less than serverless")
for key in ("dedicated", "selfhost"):
    o = [x for x in t.options if x.key == key][0]
    vstar = None
    for k in range(10, 20001):
        v = k / 10
        if monthly_money(t, o, v, FTE).total < monthly_money(t, ts, v, FTE).total:
            vstar = v; break
    m1 = monthly_money(t, o, vstar, FTE); m2 = monthly_money(t, ts, vstar, FTE)
    say(f"  {key}: x{vstar} ({m1.gpus} GPU; {m1.total:,.0f} vs serverless {m2.total:,.0f})")

# rule of three and the cost of verifying contract review
say("")
say("VERIFYING A SMALL GAP (rule of three: zero extra errors in n paired examples bounds the excess rate at about 3/n)")
for w in WL.values():
    for v in SD.VOLUMES:
        res = decide(w, v, FTE)
        for r in res["rows"]:
            if r["gstar"] is not None and r["gate"] != "fail":
                n = r["verify_n"]
                say(f"  {w.key:20s} x{v:<3d} {r['option'].key:10s} g* {r['gstar']*100:7.3f} pts -> n >= {('inf' if n == math.inf else f'{n:,.0f}'):>7s}  feasible {w.golden_feasible:,}: {'yes' if r['verifiable'] else 'no'}")
sh = [o for o in c.options if o.key == "selfhost"][0]
g10 = tolerable_gap(c, ca, sh, 10, FTE)
say(f"  contract review at x10: n >= 3 / {g10:.6f} = {3/g10:,.0f} contracts; at an ASSUMED 2 partner-hours to judge one, {2*3/g10:,.0f} partner-hours")
say(f"  serverless triage: n >= 3 / {tolerable_gap(t, ta, ts, 1, FTE):.6f} = {3/tolerable_gap(t, ta, ts, 1, FTE):,.0f} notices")
iv = [o for o in inv.options if o.key == "serverless"][0]; ia = [o for o in inv.options if o.key == "api"][0]
say(f"  serverless invoices: n >= 3 / {tolerable_gap(inv, ia, iv, 1, FTE):.6f} = {3/tolerable_gap(inv, ia, iv, 1, FTE):,.0f} documents")

# invoice extraction if documents may wait until night (queueable sizing like triage)
say("")
say("SENSITIVITY: invoice extraction if documents may wait up to a day (size for the busiest day over 24 h)")
import copy
iq = copy.deepcopy(inv)
wkday_units = 22 + 9 * 0.15
iq.sizing_tps = (inv.input_mtok + inv.output_mtok) * 1e6 / wkday_units / 86_400
say(f"  {inv.input_mtok+inv.output_mtok:,.1f} Mtok / {wkday_units:.2f} weekday-equivalents / 86,400 s = {iq.sizing_tps:,.0f} tok/s (against {inv.sizing_tps:,.0f} for business-hour service)")
isv = [o for o in iq.options if o.key == "serverless"][0]
for key in ("dedicated", "selfhost"):
    o = [x for x in iq.options if x.key == key][0]
    vq = None
    for k in range(10, 20001):
        vv = k / 10
        if monthly_money(iq, o, vv, FTE).total < monthly_money(iq, isv, vv, FTE).total:
            vq = vv; break
    say(f"  {key}: first cheaper than serverless at x{vq}" if vq else f"  {key}: never cheaper than serverless up to x2000")
    for v in SD.VOLUMES:
        m1 = monthly_money(iq, o, v, FTE); m2 = monthly_money(iq, isv, v, FTE)
        say(f"    x{v}: {key} {m1.total:,.0f} ({m1.gpus} GPU) vs serverless {m2.total:,.0f}")
for key in ("dedicated", "selfhost"):
    o = [x for x in inv.options if x.key == key][0]
    vq = None
    for k in range(10, 20001):
        vv = k / 10
        if monthly_money(inv, o, vv, FTE).total < monthly_money(inv, [x for x in inv.options if x.key == "serverless"][0], vv, FTE).total:
            vq = vv; break
    say(f"  business-hour service, {key}: " + (f"first cheaper than serverless at x{vq}" if vq else "never cheaper than serverless up to x2000"))

# 4. Naive scorecard (the motivating failure) ---------------------------------------
crit = {"cost": 0.35, "capability": 0.20, "control": 0.15, "latency": 0.15, "residency": 0.15}
names = {"api": "frontier API, EU", "serverless": "serverless, US pool", "dedicated": "dedicated, EU", "selfhost": "self-host, EU GPU"}
costs = {o.key: monthly_money(c, o, 1, FTE).total for o in c.options}
cheapest = min(costs.values())
scores = {}
for o in c.options:
    res_v = o.gates["residency"][0]
    scores[o.key] = {"cost": 5 * cheapest / costs[o.key], "capability": 5 if o.key == "api" else 3,
                     "control": o.control, "latency": o.latency_fit,
                     "residency": {"pass": 5, "unknown": 2.5, "fail": 0}[res_v]}
ns = naive_scorecard([o.key for o in c.options], crit, scores)
lines = ["Naive weighted scorecard for contract review at 1x (residency treated as one criterion among five)",
         "weights: " + ", ".join(f"{k} {v}" for k, v in crit.items()),
         "cost score = 5 x cheapest monthly total / this option's total", ""]
for k in sorted(ns, key=lambda k: -ns[k]):
    s = scores[k]
    lines.append(f"  {names[k]:22s} total {ns[k]:.2f}   cost {s['cost']:.2f}  capability {s['capability']}  control {s['control']}  latency {s['latency']}  residency {s['residency']}   (USD {costs[k]:,.0f}/month)")
lines.append("")
lines.append(f"winner under the scorecard: {names[max(ns, key=ns.get)]}, which fails the residency requirement for EU clients")
open(os.path.join(OUT, "naive.txt"), "w").write("\n".join(lines) + "\n")
say("")
say("NAIVE SCORECARD (runs/ch03/naive.txt)")
for l in lines[4:]:
    say("  " + l.strip())
sv = scores["serverless"]
say(f"  serverless by hand: 0.35 x {sv['cost']:.2f} + 0.20 x 3 + 0.15 x {sv['control']} + 0.15 x {sv['latency']} + 0.15 x 0 = {ns['serverless']:.2f}")
ap = scores["api"]
say(f"  API by hand: 0.35 x {ap['cost']:.3f} + 0.20 x 5 + 0.15 x {ap['control']} + 0.15 x {ap['latency']} + 0.15 x 5 = {ns['api']:.2f}")

# 5. Opportunity cost of an inference team -------------------------------------------
say("")
say("THE INFERENCE TEAM: a 24x7 one-tier rota with nobody on call more than one week in four needs 4 people (Chapter 2)")
team_mid = 4 * FTE; team_mix = 2 * FTE + 2 * SD.FTE_SENIOR
say(f"  4 mid engineers: USD {team_mid:,.0f}/month (USD {team_mid*12:,.0f}/yr); 2 mid + 2 senior: USD {team_mix:,.0f}/month")
import csv as _c
bh_total = sum(int(r["business_hour_mean_tps"]) for r in _c.DictReader(open(os.path.join(CODE, "runs", "ch02", "breakeven.csv"))))
sv_estate = json.load(open(os.path.join(CODE, "runs", "ch02", "summary.json")))["serverless_estate_usd"]
api_estate = json.load(open(os.path.join(CODE, "runs", "ch02", "summary.json")))["token_api_usd"]
estate_cap = 27_018  # invoice-mix 8B-class ceiling from Lab 2.1, used as the estate's planning ceiling
say(f"  whole estate: business-hour mean {bh_total:,} tok/s; serverless USD {sv_estate:,.0f}/month; token API USD {api_estate:,.0f}/month")
say(f"  team alone / estate on serverless = {team_mid/sv_estate:.1f}; team / estate on API = {team_mid/api_estate:.2f}")
trows = []
crossed = {}
for k in range(1, 401):
    v = k / 2
    g_ = gpus_needed(bh_total * v * 1.5, estate_cap, 0.7)
    own = g_ * SD.RAW_H * 730 + team_mid
    trows.append([v, g_, round(own), round(sv_estate * v), round(api_estate * v)])
    if "serverless" not in crossed and own < sv_estate * v:
        crossed["serverless"] = (v, g_, own)
    if "api" not in crossed and own < api_estate * v:
        crossed["api"] = (v, g_, own)
with open(os.path.join(OUT, "team.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["volume_x", "gpus", "self_operated_usd", "serverless_usd", "api_usd"]); wr.writerows(trows)
for k_ in ("api", "serverless"):
    if k_ in crossed:
        v, g_, own = crossed[k_]
        say(f"  self-operated estate (GPUs at USD 3.99/h sized for 1.5 x business-hour mean at 70%, plus the 4-person team) first beats {k_} at x{v}: {g_} GPU, USD {own:,.0f}/month")
    else:
        say(f"  self-operated estate never beats {k_} between x0.5 and x200")
say(f"  at x1: {gpus_needed(bh_total*1.5, estate_cap, 0.7)} GPU x 2,913 + {team_mid:,.0f} = USD {gpus_needed(bh_total*1.5, estate_cap, 0.7)*SD.RAW_H*730+team_mid:,.0f} against serverless USD {sv_estate:,.0f}")
say(f"  marginal GPU cost per 1x of estate volume: 1.5 x {bh_total:,} / (27,018 x 0.7) = {1.5*bh_total/(estate_cap*0.7):.3f} GPU = USD {1.5*bh_total/(estate_cap*0.7)*SD.RAW_H*730:,.0f}; serverless per 1x USD {sv_estate:,.0f}")
gpu_per_x = 1.5 * bh_total / (estate_cap * 0.7) * SD.RAW_H * 730
say(f"  GPU cost per 1x ({gpu_per_x:,.0f}) exceeds serverless per 1x ({sv_estate:,.0f}) by USD {gpu_per_x - sv_estate:,.0f}: each extra 1x of volume widens the gap, so no volume repays the team")
say(f"  self-operated utilisation at business-hour sizing: mean load over the month {bh_total*10*23.35/730:,.0f} tok/s (10 business hours x 23.35 weekday-equivalents / 730 h) / provisioned 1.5 x {bh_total:,} / 0.7 = {1.5*bh_total/0.7:,.0f} = {bh_total*10*23.35/730/(1.5*bh_total/0.7):.1%} (continuous, ignoring whole GPUs)")

# --- additions after the independent review of 28 November 2026 ---
import random as _r
say("")
say("REVIEW ADDITIONS")
# (1) how general is the scorecard failure: uniform random weights over the five criteria
rng = _r.Random(11); wins = 0; draws = 20000
keys = list(crit)
for _ in range(draws):
    e = [rng.expovariate(1.0) for _ in keys]; s_ = sum(e); wt = {k: x / s_ for k, x in zip(keys, e)}
    tot = {o: sum(wt[k] * scores[o][k] for k in keys) for o in scores}
    wins += max(tot, key=tot.get) == "serverless"
say(f"  scorecard: share of {draws:,} uniform weight vectors in which the US pool wins: {wins/draws:.1%}")
say(f"  threshold: an option r times cheaper gains 0.35 x 5 x (1 - 1/r) on cost; it beats a 0.75-point residency loss once r > {1/(1-0.75/1.75):.2f}")
# (2) fixed terms for triage g*
fa = m_api.people + m_api.vendor_reserve; fs = m_sv.people + m_sv.vendor_reserve
say(f"  triage fixed terms: API {m_api.people:,.0f} + {m_api.vendor_reserve:,.1f} = {fa:,.1f}; serverless {m_sv.people:,.0f} + {m_sv.vendor_reserve:,.1f} = {fs:,.1f}")
# (3) triage crossover explained
one = cap_t * 0.7 / t.sizing_tps
say(f"  one GPU covers {cap_t*0.7:,.0f} / {t.sizing_tps:,.0f} = {one:.1f}x; serverless there {m_sv.run*one + fs:,.0f} vs self-operated 5,741")
avg_tps = (t.input_mtok + t.output_mtok) * 1e6 / (730 * 3600)
say(f"  month-average triage load {avg_tps:,.1f} tok/s per 1x; at x36.4 {avg_tps*36.4:,.0f} tok/s on 2 GPUs of {cap_t:,.0f} = {avg_tps*36.4/(2*cap_t):.1%} utilisation")
# (4) invoice marginal
gi = inv.sizing_tps / (cap_i * 0.7)
say(f"  invoice per 1x: {gi:.4f} GPU = USD {gi*SD.RAW_H*730:,.0f} self-operated, USD {gi*SD.DEDICATED_H*730:,.0f} dedicated; serverless per 1x USD {monthly_money(inv, iv, 1, FTE, False).run:,.0f}")
say(f"  overnight sizing: one GPU covers {cap_i*0.7:,.0f} / {iq.sizing_tps:,.0f} = {cap_i*0.7/iq.sizing_tps:.1f}x; crossing where {monthly_money(inv, iv, 1, FTE, False).run:,.0f} V + 311 = 5,741 -> V = {(5741-311)/monthly_money(inv, iv, 1, FTE, False).run:.1f}")
# (5) stability closed form
say("  stability at triage x50: latency equal; self-operated wins when 2 w_control > w_exit; P(w_exit > 2 w_control) on the uniform simplex = 1/3, so expected stability 2/3 (66.7%); Monte Carlo SE at 10,000 draws = {:.1%}".format((2/3*1/3/10000)**0.5))
# (6) queueing within the day for triage
say("  triage arrivals in a 10-hour day at sizing limit: arrival = 2.4 x day-average, capacity = average / 0.7")
say(f"    backlog at close = (2.4 - 1/0.7) x avg x 36,000 s; clears at capacity in (2.4 - {1/0.7:.4f}) x 36,000 x 0.7 = {(2.4-1/0.7)*36000*0.7/3600:.1f} h")
# (7) vendor reserve needed to flip triage
say(f"  forced-migration days a year that would erase the triage saving: {(m_api.total-m_sv.total)*12/(FTE/21):,.0f}")
# (8) gpt-oss-120b weight bytes at 4 bits
say(f"  gpt-oss-120b weights at 4 bits: 117e9 x 0.5 byte = {117e9*0.5/1e9:.1f} GB before scales")
# (9) Poisson upper bounds for 1 and 2 discordant errors
from math import exp, factorial
def pois_upper(k, conf=0.95):
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        cdf = sum(exp(-mid) * mid**i / factorial(i) for i in range(k + 1))
        if cdf > 1 - conf: lo = mid
        else: hi = mid
    return mid
gst = tolerable_gap(t, ta, ts, 1, FTE)
for k in (0, 1, 2):
    u = pois_upper(k)
    say(f"  {k} extra errors: 95% upper bound {u:.2f}/n -> triage needs n >= {u/gst:,.0f}")
# (10) hybrid by client segment for contract review
csv_ = [o for o in c.options if o.key == "serverless"][0]
gh = tolerable_gap(c, ca, csv_, 1, FTE)
say(f"  contract hybrid (non-EU share on serverless): per-call saving {ca.api_monthly_usd/c.calls - (c.input_mtok*0.15+c.output_mtok*0.6)/c.calls:.3f}; ledger g* {gh*100:.3f} pts -> n >= {3/gh:,.0f}")
# (11) API price cut
for cut in (0.4, 0.8):
    a_run = (1 - cut) * ta.api_monthly_usd
    a_tot = a_run + m_api.people + m_api.vendor_reserve
    gc = (a_tot - m_sv.total) / (t.calls * 3)
    say(f"  API price cut {cut:.0%}: API total {a_tot:,.0f}, saving {a_tot-m_sv.total:,.0f}, g* {gc*100:.3f} pts, n >= {3/gc:,.0f}")
# (12) hourly-scaled rented capacity
hrs = 10 * 23.35 * 1.2
per_x = 1.5 * bh_total / 0.7 / estate_cap * SD.RAW_H * hrs
say(f"  hourly rental for business hours (+20% warm-up): {10*23.35:.1f} x 1.2 = {hrs:.0f} h; per 1x {1.5*bh_total/0.7/estate_cap:.3f} GPU x 3.99 x {hrs:.0f} = USD {per_x:,.0f}; team repaid at x{team_mid/(sv_estate-per_x):.1f}")
# (13) KV cache limit for contract review on a 70B model
kv = 2 * 80 * 8 * 128 * 1
say(f"  70B KV per token at 1 byte (80 layers, 8 KV heads, dim 128): {kv:,} bytes; 8 GB holds {8e9/kv:,.0f} tokens; at an assumed 20,000 tokens per review: {8e9/kv/20000:.1f} sequences")
# (14) estate serverless with people
say(f"  estate serverless with 0.10 FTE x 7 workloads: {sv_estate + 7*0.1*FTE:,.0f} + reserves {7*0.5*5*FTE/21/12:,.0f}")
# (15) shadow period
say(f"  shadow fortnight: 400,000 x 14/31 = {400000*14/31:,.0f} notices; serverless cost 229.28 x 14/31 = USD {229.28*14/31:,.0f}")
say(f"  team estate at x200: {math.ceil(200*1.5*bh_total/0.7/estate_cap)} GPU x 2,913 + 11,315 = USD {math.ceil(200*1.5*bh_total/0.7/estate_cap)*SD.RAW_H*730+team_mid:,.0f}")

# 6. The human-readable ledger and the ADR --------------------------------------------
md = ["# Self-host decision ledger: Saffron Ledger (synthetic case), November 2026", "",
      "Framework 2. Layer 1 gates are non-compensatory. Layer 2 is USD per month. Layer 3 scores decide only inside the tie band.",
      f"People priced at USD {FTE:,.0f} per FTE-month (S-0021 mid band, loaded x1.30, Rs 90/USD). Prices S-0012, dated 24 Nov 2026.", ""]
for w in WL.values():
    md.append(f"## {w.label}")
    md.append("")
    md.append("| Option | Mode | Gates | x1 | x10 | x50 |")
    md.append("|---|---|---|---:|---:|---:|")
    for o in w.options:
        vals = [r for r in rows if r[0] == w.key and r[2] == o.key]
        md.append(f"| {o.label} | {o.mode} | {o.gate_state()} | " + " | ".join(f"{r[8]:,}" for r in vals) + " |")
    md.append("")
    for v in SD.VOLUMES:
        d = [x for x in drows if x[0] == w.key and x[1] == v][0]
        md.append(f"- x{v}: **{d[2]}**, {d[3]}; weight stability {d[7]:.0%}")
    md.append("")
    md.append("Open gates:")
    for o in w.options:
        for name, (val, ev) in o.gates.items():
            if val != "pass":
                md.append(f"- {o.key} / {name}: {val}. {ev}")
    md.append("")
open(os.path.join(OUT, "ledger.md"), "w").write("\n".join(md))

tri = {v: [x for x in drows if x[0] == "tax_notice_triage" and x[1] == v][0] for v in SD.VOLUMES}
tl = {r[2]: r for r in rows if r[0] == "tax_notice_triage" and r[1] == 1}
gap_tri = [x for x in grows if x[0] == "tax_notice_triage" and x[1] == "serverless"][0]
adr = f"""# ADR-0001: Move tax-notice triage to a managed serverless open-weight endpoint, subject to acceptance tests

- Status: proposed (conditional), 28 November 2026
- Deciders: Arjun Rao (head of engineering), Farah Siddiqui (CFO), Leena Kapoor (DPO), Daniel Okafor (CISO)
- Prepared by: Meera Iyer
- All figures synthetic (Saffron Ledger is a fictional firm); prices dated 24 November 2026 (source register S-0012)

## Context and Problem Statement

Tax-notice triage classifies about {t.calls:,.0f} incoming tax notices a month into a few routing classes. In October 2026 it cost
USD {tl['api'][5]:,} on a mid-tier commercial API, and about four fifths of each call's cost was reasoning that the task may not need
(Chapter 1). Farah asked for a decision on where it should run. The decision ledger (Framework 2) compared four options at one,
ten and fifty times today's volume.

## Decision Drivers

- Hard gates: processing by a contracted processor with zero retention (firm policy); a licence that allows commercial use;
  recall of deadline-bearing notices high enough that none is missed in practice.
- Monthly cost including people and a reserve for forced vendor changes.
- The month-end peak (2.2 times an ordinary day) and the fact that notices may wait hours, so no interactive latency target applies.
- Ease of exit if the provider or the model changes.

## Considered Options

1. Keep the mid-tier commercial API (mode 6): USD {tl['api'][8]:,} a month at today's volume.
2. Managed serverless open-weight endpoint, gpt-oss-120B (mode 5a): USD {tl['serverless'][8]:,}.
3. Managed dedicated open-weight endpoint (mode 5b): USD {tl['dedicated'][8]:,} ({tl['dedicated'][9]} GPU).
4. Self-operated on a rented GPU (mode 3): USD {tl['selfhost'][8]:,} ({tl['selfhost'][9]} GPU, one engineer).

## Decision Outcome

Chosen option: 2, the managed serverless open-weight endpoint, because it is the cheapest option at one and ten times today's
volume (ledger: {tri[1][2]} at x1, {tri[10][2]} at x10, {tri[50][2]} at x50) and it keeps the weights portable to another host.
The decision is conditional. Two gates are unknown today: zero retention must be written into the chosen provider's contract,
and the model must pass a golden set that includes every deadline-bearing notice class (Chapter 29). If either fails, the
notices stay on the API and the reasoning budget is set explicitly instead.

### Consequences

- Good: the line falls by about USD {tl['api'][8]-tl['serverless'][8]:,} a month if the gates pass; no capacity planning for month-end.
- Good: the same open weights can move to a dedicated endpoint or a rented GPU if volume grows; the ledger shows the per-GPU options
  overtaking serverless only at much higher volume.
- Bad: one more processor in the data path (Chapter 2's exposure model: one outside reader, no outside storer with zero retention).
- Bad: shared-pool latency varies; acceptable here because notices queue.

### Confirmation

- Precondition: zero-retention clause present in the signed contract, confirmed by Leena Kapoor, before any notice is sent to the
  provider, including shadow traffic.
- Golden set results meet the acceptance contract, including deadline-notice recall, signed off by the compliance lead.
- On a 2,000-notice golden set, at most one notice the open model gets wrong and the API gets right (zero such errors
  bounds the excess rate at 3/n, one at 4.74/n, two at 6.30/n; two would need about 2,400 notices to confirm the saving).
- Two weeks of shadow traffic through the gateway: the open model's labels compared with the API's on the same notices.
- Tolerable quality gap from the ledger: the saving is worth having only if the open model makes fewer than about
  {gap_tri[3]:.2f} extra misroutes per 100 notices (at an assumed USD 3 per misroute). A larger gap loses money.

## Pros and Cons of the Options

### Keep the API
- Good: incumbent quality is known; no new processor.
- Bad: the most expensive option at every volume; one forced model change a year assumed.

### Managed serverless open-weight
- Good: cheapest at today's volume; pay per token absorbs the month-end peak; weights portable.
- Bad: quality unproven on the firm's notices; zero retention must be contracted.

### Managed dedicated
- Good: pinned model, predictable latency.
- Bad: pays for a GPU-month whether or not notices arrive.

### Self-operated rented GPU
- Good: most control; the firm holds runtime and logs.
- Bad: one engineer's time costs more than the whole serverless line; on-call would add more.

## More Information

Ledger: runs/ch03/ledger.md and ledger.csv. Revisit when monthly volume passes ten times October's, when a fine-tuned model is
wanted (a serverless pool may not host it), when the API's price for this tier falls by 40 per cent or more (the saving would then
need more than 2,000 judged notices to confirm), or at the Chapter 26 sourcing review.
"""
open(os.path.join(DEC, "ADR-0001-tax-notice-triage.md"), "w").write(adr)

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(D) + "\n")
json.dump({"fte_month_usd": round(FTE, 1), "team4_month_usd": round(team_mid),
           "decisions": {f"{x[0]}@x{x[1]}": [x[2], x[3]] for x in drows}},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(D))
