"""Writes labs/ch12/notices.jsonl: 40 synthetic tax-notice snippets with a queue label, for the mini golden
set of Lab 12.2. Invented text in the style of Saffron Ledger's triage work; no real notice, taxpayer or
registration number. Deterministic (seed 1212)."""
import json, os, random
r = random.Random(1212)
Q = {
 "gst_refund": ["Your application for refund of unutilised input tax credit for {m} has been received; deficiency memo issued for missing invoices.",
                "Refund claim for {m} is partly admissible; the balance is rejected for want of export proof."],
 "gst_demand": ["Show cause notice: short payment of tax for {m} on outward supplies; reply within 30 days.",
                "Demand of tax with interest for {m} under the summary order; payment or appeal due."],
 "tds_mismatch": ["Statement for quarter {q} shows a short deduction against {n} deductees; correction statement required.",
                  "Late filing fee and interest computed for quarter {q}; challan details do not match the statement."],
 "income_tax": ["Intimation of adjustment to the return for assessment year {y}; refund reduced after processing.",
                "Notice for non-filing of return for assessment year {y}; respond on the e-filing portal."],
 "other": ["Reminder: annual compliance webinar for clients on {m}; registration link inside.",
           "Change of jurisdictional office address effective {m}; no action required."],
}
rows, seen = [], set()
for k, lab in enumerate(sorted(Q)):
    i = 0
    while i < 8:
        t = r.choice(Q[lab]).format(m=r.choice(["April 2026", "July 2026", "October 2026"]), q=r.choice(["Q1", "Q2"]),
                                    n=r.randint(2, 40), y=r.choice(["2025-26", "2026-27"]))
        t += f" Amount involved: Rs {r.randint(2, 900) * 1000:,}."
        if t in seen:
            continue
        seen.add(t)
        urgent = lab in ("gst_demand", "income_tax") and ("due" in t or "respond" in t or "30 days" in t)
        rows.append({"id": f"N{k * 8 + i + 1:03d}", "text": t, "queue": lab, "urgent": bool(urgent)})
        i += 1
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notices.jsonl")
with open(out, "w") as f:
    for x in rows:
        f.write(json.dumps(x) + "\n")
print(f"{len(rows)} synthetic notices -> {out}")
