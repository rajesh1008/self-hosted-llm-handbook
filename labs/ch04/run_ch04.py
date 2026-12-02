"""Lab 4.1 (tier T0): build the sovereignty control map (Framework 3) for Saffron Ledger and Aldermoor.

Run from 04-code/:  python3 labs/ch04/run_ch04.py
Writes runs/ch04/: control_map.csv, verdicts.csv, control_map.md, exit.csv, premium.txt, tpp.txt,
derived.txt and summary.json. All case figures are synthetic; prices are dated observations or case
assumptions named in shlh/synth/sovereignty_cases.py.
"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.sovereignty.control_map import (EVIDENCE, compulsion_set, evaluate, exit_days, external_changers,
                                          map_rows, weakest, breakeven_rate, expected_exit_cost, tpp, gpus_at_threshold)
from shlh.synth import sovereignty_cases as C
from shlh.synth.saffron_decisions import FTE_MID, RAW_H

OUT = os.path.join(CODE, "runs", "ch04"); os.makedirs(OUT, exist_ok=True)
derived = []
def d(line=""):
    derived.append(line)

deps = C.saffron_contract_review() + [C.eu_vendor_api()] + C.saffron_triage() + C.aldermoor()

# 1. Map rows and verdicts --------------------------------------------------
rows = [r for dep in deps for r in map_rows(dep)]
with open(os.path.join(OUT, "control_map.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

verdicts = []
for dep in deps:
    v = evaluate(dep, C.REQ[dep.workload])
    cs = compulsion_set(dep.parties)
    verdicts.append({"deployment": dep.key, "workload": dep.workload, "label": dep.label,
                     "residency": v["residency"][0], "residency_note": v["residency"][1],
                     "data_sovereignty": v["data_sovereignty"][0], "data_sovereignty_note": v["data_sovereignty"][1],
                     "operational": v["operational"][0], "operational_note": v["operational"][1],
                     "compulsion_set": " ".join(f"{j}:{r}" for j, r in cs.items()),
                     "exit_days": exit_days(dep),
                     "weakest_residency": weakest(dep, "residency"),
                     "weakest_sovereignty": weakest(dep, "data_sovereignty"),
                     "weakest_operational": weakest(dep, "operational")})
with open(os.path.join(OUT, "verdicts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(verdicts[0])); w.writeheader(); w.writerows(verdicts)

# Readable artefact
md = ["# Sovereignty control map (Framework 3): Saffron Ledger and Aldermoor (synthetic cases)", "",
      "Educational model, dated 28 November 2026; not legal advice. Evidence ladder: " + " < ".join(EVIDENCE) + ".", ""]
for wl in C.REQ:
    req = C.REQ[wl]
    md += [f"## Workload: {wl}", "", f"Requirement basis: {req.basis}", "",
           f"Residency allowed: {', '.join(sorted(req.residency))}. Compulsion allowed: "
           f"{', '.join(sorted(req.compulsion_allowed)) if req.compulsion_allowed else 'not required'}"
           f"{'' if req.contested_ok else ' (contested reach not accepted)'}. Max exit: "
           f"{req.max_exit_days if req.max_exit_days is not None else 'not set'} working days. Minimum evidence: {req.min_evidence}.", ""]
    for dep in [x for x in deps if x.workload == wl]:
        vv = next(x for x in verdicts if x["deployment"] == dep.key)
        md += [f"### {dep.label} (`{dep.key}`, mode {dep.mode})", "",
               "| Layer | Holder | Control | Evidence | Level |", "|---|---|---|---|---|"]
        for r in map_rows(dep):
            md.append(f"| {r['layer']} | {r['holder']} | {r['control']} | {r['evidence']} | {r['level']} |")
        md += ["", f"- Residency: **{vv['residency']}** ({vv['residency_note']})",
               f"- Data sovereignty: **{vv['data_sovereignty']}** ({vv['data_sovereignty_note']})",
               f"- Operational sovereignty: **{vv['operational']}** ({vv['operational_note']})", ""]
open(os.path.join(OUT, "control_map.md"), "w").write("\n".join(md) + "\n")

# 2. Hand-checkable derivations ---------------------------------------------
d("Chapter 4 derived quantities (synthetic case; every input named)")
d("")
d("A. Compulsion sets (union of jurisdictions of every party that holds or can read the data, plus parents)")
for dep in deps:
    vv = evaluate(dep, C.REQ[dep.workload])["data_sovereignty"]
    d(f"  {dep.key:26s} {compulsion_set(dep.parties)}   data sovereignty: {vv[0]} ({vv[1]})   external changers: {external_changers(dep.parties) or 'none'}")
d("")
d("B. Weakest-link evidence for EU contract review")
for dep in [x for x in deps if x.workload == "contract_review_eu"]:
    levels = {layer: dep.cells[layer][2] for layer in ("data", "compute", "jurisdiction")}
    d(f"  {dep.key:26s} residency rests on {levels} -> {weakest(dep, 'residency')}")
d("")

# 3. Exit time and its price --------------------------------------------------
eu_per_day = C.PRIMARY_CONTRACTS_PER_MONTH * C.EU_SHARE / C.WORKDAYS
c_day = eu_per_day * C.MANUAL_USD_PER_CONTRACT
by_wl = {r["workload"]: r for r in csv.DictReader(open(os.path.join(CODE, "runs", "ch01", "by_workload.csv")))}
api_per_call = float(by_wl["contract_review"]["usd"]) / float(by_wl["contract_review"]["calls"])
eng_day = FTE_MID / 21
eng_q = C.ENGINEER_DAYS_PER_QUARTER * eng_day
standby_gpu_q = C.STANDBY_GPU_HOURS_PER_QUARTER * RAW_H
standby_selfhost_m = (standby_gpu_q + eng_q) / 3
standby_euapi_m = (C.QUARTERLY_EVAL_CONTRACTS * api_per_call + eng_q) / 3
ledger = {(r["workload"], r["volume_x"], r["option"]): r for r in csv.DictReader(open(os.path.join(CODE, "runs", "ch03", "ledger.csv")))}
full_move_m = float(ledger[("contract_review", "1", "selfhost")]["total_usd"]) - float(ledger[("contract_review", "1", "api")]["total_usd"])

closed = sum(x for _, x in C.CLOSED_API_EXIT)
open_ns = sum(x for _, x in C.OPEN_EXIT_NO_STANDBY)
open_sb = sum(x for _, x in C.OPEN_EXIT_STANDBY)
api_pq = sum(x for _, x in C.API_EXIT_PREQUALIFIED)
d("C. Cost of a day on the fallback for EU contract review")
d(f"  EU contracts per working day = {C.PRIMARY_CONTRACTS_PER_MONTH} x {C.EU_SHARE} / {C.WORKDAYS} = {eu_per_day:.2f}")
d(f"  cost per day on manual first-pass review = {eu_per_day:.2f} x USD {C.MANUAL_USD_PER_CONTRACT:.0f} = USD {c_day:,.1f}")
d(f"  exit times (working days): closed API {closed}; open weights, no standby {open_ns}; open weights, standby {open_sb}; pre-qualified second API {api_pq}")
d(f"  incumbent API cost per call = {float(by_wl['contract_review']['usd']):.2f} / {by_wl['contract_review']['calls']} = USD {api_per_call:.4f}")
d(f"  engineer-day = FTE-month {FTE_MID:.1f} / 21 = USD {eng_day:.1f}; two a quarter = USD {eng_q:.1f}")
d(f"  standby self-operated EU path: ({C.STANDBY_GPU_HOURS_PER_QUARTER} GPU-h x {RAW_H} = {standby_gpu_q:.2f} + {eng_q:.1f}) / 3 = USD {standby_selfhost_m:.1f} a month")
d(f"  pre-qualified EU-vendor API: ({C.QUARTERLY_EVAL_CONTRACTS} x {api_per_call:.4f} = {C.QUARTERLY_EVAL_CONTRACTS*api_per_call:.1f} + {eng_q:.1f}) / 3 = USD {standby_euapi_m:.1f} a month")
d(f"  moving all contract review to self-operated (Chapter 3 ledger, x1): {ledger[('contract_review','1','selfhost')]['total_usd']} - {ledger[('contract_review','1','api')]['total_usd']} = USD {full_move_m:.0f} a month")

options = [
    ("incumbent API, no fallback", 0.0, closed),
    ("full move to self-operated EU GPU", full_move_m, open_ns),
    ("incumbent + standby self-operated EU path", standby_selfhost_m, open_sb),
    ("incumbent + pre-qualified EU-vendor API", standby_euapi_m, api_pq),
]
erows = []
for name, prem, T in options:
    lam_star = breakeven_rate(prem, closed - T, c_day) if prem > 0 else 0.0
    erows.append({"option": name, "extra_usd_per_month": round(prem, 1), "exit_working_days": T,
                  "_lam": lam_star,
                  "meets_30_day_clause": "yes" if T <= 30 else "no",
                  "breakeven_exits_per_year": round(lam_star, 4) if prem > 0 else "",
                  "expected_cost_at_0.2_per_year": round(expected_exit_cost(0.2, T, c_day) / 12, 1)})
with open(os.path.join(OUT, "exit.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in erows[0] if k != "_lam"], extrasaction="ignore"); w.writeheader(); w.writerows(erows)
d("")
d("D. Break-even forced-exit rate  lambda* = 12 x premium / ((T_incumbent - T_option) x cost per day)")
for r in erows[1:]:
    T = r["exit_working_days"]; prem = r["extra_usd_per_month"]
    d(f"  {r['option']:44s} 12 x {prem:,.1f} / (({closed} - {T}) x {c_day:,.1f}) = {r['breakeven_exits_per_year']} a year"
      f" (one forced exit every {1/r['_lam']:.1f} years)")
d("  Expected monthly cost of forced exits at an illustrative 0.2 a year: lambda x T x c_day / 12")
for r in erows:
    d(f"  {r['option']:44s} 0.2 x {r['exit_working_days']} x {c_day:,.1f} / 12 = USD {r['expected_cost_at_0.2_per_year']:,.1f}")

prem_lines = ["Exit time as insurance for EU contract review (synthetic case)", ""] + \
             [f"{r['option']:44s} extra USD {r['extra_usd_per_month']:>8,.1f}/month  exit {r['exit_working_days']:>2} days  "
              f"30-day clause: {r['meets_30_day_clause']:3s}  break-even exits/year: {r['breakeven_exits_per_year']}"
              for r in erows]
open(os.path.join(OUT, "premium.txt"), "w").write("\n".join(prem_lines) + "\n")

# 4. Export-control arithmetic ------------------------------------------------
THRESH = 12_000_000
chips = [("H100 SXM, dense FP16 989.4 TFLOPS", 989.4, 16), ("H100 SXM, dense FP8 1,978.9 TFLOPS", 1978.9, 8),
         ("B200 HGX, dense FP8 4,500 TFLOPS", 4500, 8), ("B200 in GB200, dense FP8 5,000 TFLOPS", 5000, 8)]
t = ["Total processing performance (TPP = 2 x MacTOPS x bit length = dense TFLOPS x bit length)", ""]
for name, tf, b in chips:
    p = tpp(tf, b)
    t.append(f"{name:40s} TPP {p:>9,.0f}   GPUs at the 12,000,000 TPP remote-access threshold: {gpus_at_threshold(THRESH, p):,.0f}")
h100 = tpp(1978.9, 8)
t += ["", f"Aldermoor air-gapped node, 8 x H100: TPP {8*h100:,.0f} = {8*h100/THRESH:.2%} of the threshold",
      f"Saffron contract-review rental, 2 x H100: TPP {2*h100:,.0f} = {2*h100/THRESH:.2%} of the threshold"]
open(os.path.join(OUT, "tpp.txt"), "w").write("\n".join(t) + "\n")
d("")
d("E. Export-control arithmetic")
for line in t[2:]:
    d("  " + line)

# 5. National compute, priced in the case currency -----------------------------
inr = 90.0
lo, hi = 65 / inr, 92 / inr
d("")
d("F. IndiaAI subsidised compute (S-0018, S-0037), at the case rate Rs 90 per USD")
d(f"  Rs 65 to 92 per GPU-hour = USD {lo:.2f} to {hi:.2f}; against USD {RAW_H} on demand (S-0012) = {lo/RAW_H:.0%} to {hi/RAW_H:.0%}")
open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(derived) + "\n")

summary = {"verdicts": {v["deployment"]: [v["residency"], v["data_sovereignty"], v["operational"]] for v in verdicts},
           "eu_contracts_per_day": round(eu_per_day, 2), "cost_per_fallback_day_usd": round(c_day, 1),
           "exit_days": {"closed_api": closed, "open_no_standby": open_ns, "open_standby": open_sb, "api_prequalified": api_pq},
           "standby_selfhost_usd_month": round(standby_selfhost_m, 1), "standby_euapi_usd_month": round(standby_euapi_m, 1),
           "full_move_usd_month": round(full_move_m, 0),
           "h100_tpp": round(h100), "h100_at_threshold": round(THRESH / h100)}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(open(os.path.join(OUT, "premium.txt")).read())
for v in verdicts:
    print(f"{v['deployment']:26s} res={v['residency']:8s} sov={v['data_sovereignty']:13s} ops={v['operational']:13s} {v['compulsion_set']}")
