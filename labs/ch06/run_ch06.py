"""Lab 6.1 (tier T0): the licence register, the clause checker and the licence refresh of the tracker.

Run from 04-code/:  python3 labs/ch06/run_ch06.py
Writes runs/ch06/: register.csv, register.md, refreshed_tracker.csv, gates_before_after.csv, matrix.csv,
clearance.csv, datasets.csv, threshold.csv, derived.txt and summary.json.
Licence facts come from the texts named in shlh/synth/licence_cases.py; uses, revenues and costs are synthetic.
"""
import copy, csv, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.licence.register import (check, overall, counts, trailing_sums, first_crossing, geometric_months,
                                   fingerprint, review_breakeven_months, dataset_verdict, ORDER)
from shlh.field.tracker import origin_gates, gpus_for_weights, headroom_gb
from shlh.synth import field_snapshot as F
from shlh.synth import licence_cases as L

OUT = os.path.join(CODE, "runs", "ch06"); os.makedirs(OUT, exist_ok=True)
derived = []
def d(s=""):
    derived.append(s)
def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# A. The register ------------------------------------------------------------------
reg = []
for k, t in L.LICENCES.items():
    eu, why = t.eu_foss_reading()
    reg.append({"key": k, "name": t.name, "spdx": t.spdx or "", "osi_approved": t.osi_approved,
                "commercial": t.commercial, "use_policy": t.use_policy,
                "maas_threshold_usd": "" if t.maas_revenue_12m is None else int(t.maas_revenue_12m),
                "display": "" if not t.display else json.dumps(t.display), "name_prefix": t.name_prefix,
                "patent_termination": t.patent_termination, "indemnity": t.indemnity,
                "eu_foss_reading": eu, "sources": t.sources})
wcsv("register.csv", reg)
md = ["# Licence register (Chapter 6, read 28 November 2026)", "",
      "| Licence | OSI | Commercial | Use policy | MaaS clause | Display / naming | Litigation | Indemnity | EU FOSS reading |",
      "|---|---|---|---|---|---|---|---|---|"]
for r, t in zip(reg, L.LICENCES.values()):
    maas = "none" if t.maas_revenue_12m is None else ("always" if t.maas_revenue_12m == 0 else f"above USD {t.maas_revenue_12m/1e6:.0f}M")
    disp = "none" if not t.display else ("distribute or service" if "trigger" in t.display else ">100M MAU or >USD 20M/month")
    if t.name_prefix: disp += "; name prefix"
    md.append(f"| {t.name} | {'yes' if t.osi_approved else 'no'} | {t.commercial} | {t.use_policy} | {maas} | {disp} | "
              f"{t.patent_termination} | {'yes' if t.indemnity else 'no'} | {r['eu_foss_reading']} |")
open(os.path.join(OUT, "register.md"), "w").write("\n".join(md) + "\n")
d("A. Licence register: " + str(len(reg)) + " licences")
for r in reg:
    d(f"  {r['key']:24s} OSI {str(r['osi_approved']):5s} commercial {r['commercial']:11s} EU FOSS reading: {r['eu_foss_reading']}")

# B. Licence refresh of the tracker ----------------------------------------------------
CLASS = lambda lk: "osi" if L.LICENCES[lk].osi_approved else "open-weight-custom"
before = {e.key: e for e in F.ENTRIES}
after = {}
changed_licence, changed_fields = [], []
for e in F.ENTRIES:
    n = copy.deepcopy(e)
    lk, src, lvl = L.TRACKER_LICENCE[e.key]
    n.licence = L.LICENCES[lk].name
    n.licence_class = CLASS(lk)
    if n.licence_class != e.licence_class or "secondary" in e.licence or "not stated" in e.licence:
        changed_licence.append((e.key, f"{e.licence} [{e.licence_class}]", f"{n.licence} [{n.licence_class}]", lvl))
    for f_, v in L.FIELD_UPDATES.get(e.key, {}).items():
        if getattr(n, f_) != v:
            if f_ not in ("sources", "notes"):
                changed_fields.append((e.key, f_, getattr(n, f_), v))
            setattr(n, f_, v)
    after[e.key] = n
wcsv("refreshed_tracker.csv", [{**e.as_row(), "licence_key": L.TRACKER_LICENCE[k][0], "licence_evidence": L.TRACKER_LICENCE[k][2]}
                               for k, e in after.items()])
cls = lambda es: {c: sum(e.licence_class == c for e in es) for c in ("osi", "open-weight-custom", "unknown")}
d("")
d("B. Licence refresh of the 14-entry snapshot")
d(f"  licence class before (Chapter 5 snapshot): {cls(before.values())}")
d(f"  licence class after (this refresh):         {cls(after.values())}")
d(f"  entries whose licence class or evidence level changed: {len(changed_licence)} (the other {14-len(changed_licence)} keep class and primary evidence; names normalised)")
for k, a, b, lvl in changed_licence:
    d(f"    {k:20s} {a}  ->  {b}   ({lvl})")
d(f"  other fields corrected from the pages opened: {len(changed_fields)}")
for k, f_, a, b in changed_fields:
    d(f"    {k:20s} {f_}: {a} -> {b}")
known_b = sum(e.fields_known() for e in before.values()) / 14
known_a = sum(e.fields_known() for e in after.values()) / 14
d(f"  mean share of the nine core fields known: {known_b:.3f} -> {known_a:.3f}")

gba = []
for pol in F.POLICIES:
    for label, es in (("before", before.values()), ("after", after.values())):
        rs = [origin_gates(e, pol) for e in es]
        gba.append({"policy": pol.name, "snapshot": label,
                    "origin_fail": sum(r["origin"][0] == "fail" for r in rs),
                    "licence_pass": sum(r["licence"][0] == "pass" for r in rs),
                    "licence_unknown": sum(r["licence"][0] == "unknown" for r in rs),
                    "licence_fail": sum(r["licence"][0] == "fail" for r in rs),
                    "both_pass": sum(r["origin"][0] == "pass" and r["licence"][0] == "pass" for r in rs)})
wcsv("gates_before_after.csv", gba)
d("  origin and licence gates (Chapter 5's origin_gates), before -> after:")
for i in range(0, len(gba), 2):
    b, a = gba[i], gba[i + 1]
    d(f"    {b['policy'][:52]:52s} licence pass {b['licence_pass']}->{a['licence_pass']}, unknown {b['licence_unknown']}->{a['licence_unknown']}, "
      f"fail {b['licence_fail']}->{a['licence_fail']}; both pass {b['both_pass']}->{a['both_pass']}")

# C. Clause matrix: every licence in the snapshot against every planned use -------------
in_snapshot = sorted({L.TRACKER_LICENCE[k][0] for k in after}) + ["llama-3.1"]
mat, detail = [], {}
for lk in in_snapshot:
    for u in L.USES:
        res = check(L.LICENCES[lk], u)
        detail[(lk, u.key)] = res
        c = counts(res)
        mat.append({"licence": lk, "use": u.key, "overall": overall(res), **{f"n_{k}": c[k] for k in ORDER},
                    "open_items": "; ".join(f"{cl}: {r}" for cl, v, r in res if v in ("review", "blocked"))})
wcsv("matrix.csv", mat)
d("")
d("C. Clause checker: overall verdict per licence and use (clauses: ok/obligation/review/blocked)")
d("  " + "licence".ljust(26) + "".join(u.key[:14].rjust(15) for u in L.USES))
for lk in in_snapshot:
    d("  " + lk.ljust(26) + "".join(next(m["overall"] for m in mat if m["licence"] == lk and m["use"] == u.key).rjust(15) for u in L.USES))
for key in (("kimi-k3", "saffron-pipelines"), ("mistral-ecosystem", "saffron-pipelines"), ("kimi-k3", "saffron-erp-api"),
            ("mistral-ecosystem", "nilgiri-hosted-api"), ("kimi-k3", "nilgiri-hosted-api"), ("apache-2.0", "nilgiri-desktop"),
            ("nvidia-nemotron", "saffron-internal"), ("llama-3.1", "saffron-pipelines")):
    d(f"  detail {key[0]} x {key[1]}:")
    for cl, v, r in detail[key]:
        d(f"      {cl:24s} {v:10s} {r}")

# D. Which snapshot models clear for each use --------------------------------------------
clear = []
for u in L.USES:
    row = {"use": u.key}
    for verdict in ORDER:
        row[verdict] = sum(overall(detail[(L.TRACKER_LICENCE[k][0], u.key)]) == verdict for k in after)
    clear.append(row)
wcsv("clearance.csv", clear)
d("")
d("D. Snapshot models (14) by overall licence verdict per use")
for r in clear:
    d(f"  {r['use']:22s} ok {r['ok']:2d}  obligation {r['obligation']:2d}  review {r['review']:2d}  blocked {r['blocked']:2d}")
ald = [k for k, e in after.items() if overall(detail[(L.TRACKER_LICENCE[k][0], 'aldermoor-airgap')]) != "blocked"
       and gpus_for_weights(e.total_b * 1e9, "MXFP4", 80) <= 8]
ald_before = [k for k, e in before.items() if e.licence_class == "osi" and gpus_for_weights(e.total_b * 1e9, "MXFP4", 80) <= 8]
d(f"  Aldermoor: OSI licence and weights fit the 8-GPU node at MXFP4: {len(ald_before)} before -> {len(ald)} after: {', '.join(ald)}")
nil_box = [k for k, e in after.items() if headroom_gb(e.total_b * 1e9, "MXFP4", 128, 0.75) > 0]
nil_api = {k: overall(detail[(L.TRACKER_LICENCE[k][0], 'nilgiri-hosted-api')]) for k in nil_box}
d(f"  Nilgiri box (96 GB usable) fits at MXFP4: {len(nil_box)} models; licence verdict for the hosted API: {nil_api}")

# E. Rolling threshold (Kimi K3 MaaS clause) for Nilgiri -------------------------------------
g, r0 = L.NILGIRI_GROWTH, L.NILGIRI_MRR_OCT26
back = [r0 / (1 + g) ** k for k in range(11, 0, -1)]           # Nov 2025 .. Sep 2026
fwd = geometric_months(r0, g, 61)                                # Oct 2026 .. Oct 2031
monthly = back + fwd
labels = []
y, m = 2025, 11
for _ in monthly:
    labels.append(f"{y}-{m:02d}"); m += 1
    if m == 13: y, m = y + 1, 1
tr = trailing_sums(monthly)
i = first_crossing(tr, 20e6)
fy = {}
for lab, v in zip(labels, monthly):
    yy, mm = int(lab[:4]), int(lab[5:])
    key = f"FY{yy+1 if mm >= 4 else yy}"                         # April to March, named by the year it ends
    fy.setdefault(key, [0.0, 0])
    fy[key][0] += v; fy[key][1] += 1
fy_full = {k: v[0] for k, v in fy.items() if v[1] == 12}
fy_cross = next(k for k, v in fy_full.items() if v > 20e6)
wcsv("threshold.csv", [{"month": lab, "monthly_revenue": round(v), "trailing_12": "" if t is None else round(t)}
                       for lab, v, t in zip(labels, monthly, tr)])
need = 20e6 * g / ((1 + g) ** 12 - 1)
k_star = math.log(need / r0) / math.log(1 + g)
d("")
d("E. Kimi K3 MaaS threshold for Nilgiri's hosted API (revenue path synthetic)")
d(f"  plan: USD {r0:,.0f} in October 2026, growing {g:.0%} a month; trailing 12 months to Oct 2026 USD {L.NILGIRI_TRAILING_12M:,.0f}")
d(f"  trailing sum when month n is the last of the window: M_n x ((1+g)^12 - 1) / (g (1+g)^11)")
d(f"  crossing needs M_n > 20,000,000 x g (1+g)^11 / ((1+g)^12 - 1) = {20e6 * g * (1+g)**11 / ((1+g)**12 - 1):,.0f}")
d(f"  that monthly revenue is reached {math.log(20e6 * g * (1+g)**11 / ((1+g)**12 - 1) / r0) / math.log(1+g):.2f} months after October 2026")
d(f"  first month whose trailing 12 months exceed USD 20M: {labels[i]} (trailing USD {tr[i]:,.0f}; month revenue USD {monthly[i]:,.0f})")
d(f"  first complete April-March year above USD 20M: {fy_cross} (USD {fy_full[fy_cross]:,.0f})")
fy_end = {"FY2030": "2030-03"}[fy_cross]
gap = (int(fy_end[:4]) - int(labels[i][:4])) * 12 + int(fy_end[5:]) - int(labels[i][5:])
d(f"  a reader who checks only completed financial years learns of the crossing at the end of {fy_end}: {gap} months after the clause bites")
nd = math.log(20e6 / r0) / math.log(1 + g)
md_ = next(k for k in range(200) if r0 * (1 + g) ** k > 20e6)
d(f"  Kimi K3 display duty (monthly revenue above USD 20M): 1.12^n > {20e6/r0:.1f}, n > {nd:.2f}; month {md_} after Oct 2026 "
  f"({r0*(1+g)**(md_-1):,.0f} in month {md_-1}, {r0*(1+g)**md_:,.0f} in month {md_}) = {labels[11 + md_]}")
g6 = 0.06
k6 = math.log(20e6 * g6 * (1+g6)**11 / ((1+g6)**12 - 1) / r0) / math.log(1 + g6)
d(f"  at 6% a month instead: crossing {k6:.2f} months after Oct 2026 (month {math.ceil(k6)})")
lead_months = L.REQUALIFY_WEEKS * 7 / 30.44
d(f"  re-qualifying another model takes {L.REQUALIFY_WEEKS} weeks = {lead_months:.1f} months; start by {labels[i - math.ceil(lead_months)]}")

# F. Counsel cost of custom terms -------------------------------------------------------------------
custom = [k for k in in_snapshot if not L.LICENCES[k].osi_approved and k != "llama-3.1"]
osi = [k for k in in_snapshot if L.LICENCES[k].osi_approved]
sf = (len(custom) * L.CUSTOM_REVIEW_H + len(osi) * L.OSI_CONFIRM_H) * L.COUNSEL_USD_H
d("")
d("F. Counsel cost (rates and hours are case assumptions)")
d(f"  Saffron: {len(custom)} custom licences x {L.CUSTOM_REVIEW_H} h + {len(osi)} OSI licences x {L.OSI_CONFIRM_H} h = "
  f"{len(custom)*L.CUSTOM_REVIEW_H + len(osi)*L.OSI_CONFIRM_H} h x USD {L.COUNSEL_USD_H:.0f} = USD {sf:,.0f}")
one = L.CUSTOM_REVIEW_H * L.COUNSEL_USD_H
re_year = one / 2       # assumption: one partial re-review a year at half the first review
d(f"  one custom review USD {one:,.0f}; re-review assumed USD {re_year:,.0f} a year")
tri = 3691 - 540
d(f"  Saffron triage saving USD {tri:,} a month (Chapter 3): review repaid in {review_breakeven_months(one, tri, re_year):.2f} months")
d(f"  Nilgiri API bill USD 1,900 a month; one review = {one/1900:.2f} months of the whole bill")
for H in (12, 24):
    d(f"  break-even margin over horizon H={H} months: r + C/H = {re_year/12:.0f} + {one/H:.0f} = USD {re_year/12 + one/H:.0f} a month")
for adv in (100, 300, 600):
    b = review_breakeven_months(one, adv, re_year)
    d(f"  Nilgiri: a custom-licensed model USD {adv} a month better than the best OSI one repays its review in "
      + ("never" if b is None else f"{b:.1f} months"))

# G. Permissive-washing arithmetic (rates from S-0073, sample of permissively labelled models) ---------------
p_missing = 0.958
d("")
d("G. Hub labels as evidence (S-0073: 95.8% of permissively labelled models in the audit lack the required licence text)")
for p_ in (0.2,):
    d(f"  sensitivity: if only 1 in 5 lack it, P(all 5 carry it) = {(1-p_)**5:.2f}; expected missing {5*p_:.1f}")
for n in (1, 5):
    d(f"  {n} derivative(s) picked from the same population: expected lacking text {n*p_missing:.2f}; "
      f"P(all carry it) = {(1-p_missing)**n:.2e}")

# H. Datasets ---------------------------------------------------------------------------------------
dsr = []
for ds in L.DATASETS:
    v, why = dataset_verdict(ds, commercial=True)
    dsr.append({"dataset": ds.key, "terms": ds.terms, "commercial_training": v, "reason": why, "obligations": "; ".join(ds.obligations)})
wcsv("datasets.csv", dsr)
d("")
d("H. Dataset terms for fine-tuning a commercially used model")
for r in dsr:
    d(f"  {r['dataset']:22s} {r['commercial_training']:10s} {r['reason']}")

# I. Licence fingerprints (synthetic texts) ---------------------------------------------------------
v1 = "Example Model Licence 1.0\nYou may use, copy and modify the Model.\nInternal use means use that does not make the Model available to third parties.\n"
v2 = v1.replace("the Model available", "the Model or its outputs available")
v1_crlf = v1.replace("\n", "\r\n").replace("Model.", "Model.   ")
d("")
d("I. Licence fingerprints (synthetic texts)")
d(f"  v1           {fingerprint(v1)}")
d(f"  v1, CRLF and trailing spaces {fingerprint(v1_crlf)}  same: {fingerprint(v1) == fingerprint(v1_crlf)}")
d(f"  v2 (+ 'or its outputs') {fingerprint(v2)}  same: {fingerprint(v1) == fingerprint(v2)}")

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(derived) + "\n")
json.dump({"licence_classes_before": cls(before.values()), "licence_classes_after": cls(after.values()),
           "licence_changes": len(changed_licence), "field_changes": len(changed_fields),
           "aldermoor_fit_and_osi": len(ald), "kimi_crossing_month": labels[i], "saffron_counsel_usd": sf,
           "clearance": clear}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(derived))
