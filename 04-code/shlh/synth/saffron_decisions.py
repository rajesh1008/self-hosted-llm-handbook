"""Saffron Ledger (fictional): inputs to the Chapter 3 decision ledger.

Volumes and API costs come from Lab 1.1 (runs/ch01/by_workload.csv) and Lab 2.1
(runs/ch02/breakeven.csv). Prices are dated observations (source register S-0012):
serverless gpt-oss-120B USD 0.15 / 0.60 per Mtok, dedicated H100 endpoint USD 5.49 per hour,
raw H100 on demand USD 3.99 per hour. Salaries: S-0021 (Bengaluru bands, April 2026 data).
Everything else marked ASSUMPTION is a case assumption, recorded in the case ledger.
"""
from __future__ import annotations
import csv, os
from shlh.decide.ledger import Option, Workload

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INR_PER_USD = 90.0                       # case planning rate
# S-0021: platform engineer, Bengaluru, mid level (3-7 years) Rs 17-30 lakh; senior (7-12+) Rs 34-56 lakh
MID_CTC_LAKH = (17 + 30) / 2
SENIOR_CTC_LAKH = (34 + 56) / 2
LOADING = 1.30                           # ASSUMPTION: benefits, equipment, space, management overhead
def fte_month_usd(ctc_lakh: float) -> float:
    return ctc_lakh * 1e5 * LOADING / INR_PER_USD / 12
FTE_MID = fte_month_usd(MID_CTC_LAKH)
FTE_SENIOR = fte_month_usd(SENIOR_CTC_LAKH)

P_IN, P_OUT = 0.15, 0.60                 # S-0012, gpt-oss-120B serverless, dated 24 Nov 2026
DEDICATED_H = 5.49                       # S-0012, dedicated H100 endpoint (rates as of July 2026)
RAW_H = 3.99                             # S-0012, H100 cluster on demand
# Chapter 1 upper-bound ceilings on one H100 (illustrative, not measured): 8B-class and 70B-class at 1 byte, batch 32
CEIL = {"8B": (30_906, 13_402), "70B": (3_532, 1_531)}
# Month shape for queueable work: 17 ordinary weekdays, 5 month-end weekdays at x2.2, 9 weekend days at 0.15
DAY_UNITS = 17 + 5 * 2.2 + 9 * 0.15


def mixed_capacity(in_share: float, cls: str) -> float:
    pre, dec = CEIL[cls]
    return 1 / (in_share / pre + (1 - in_share) / dec)


def _load():
    w = {r["workload"]: r for r in csv.DictReader(open(os.path.join(CODE, "runs", "ch01", "by_workload.csv")))}
    b = {r["workload"]: r for r in csv.DictReader(open(os.path.join(CODE, "runs", "ch02", "breakeven.csv")))}
    return w, b


# Migration effort (ASSUMPTION): re-running the evaluation, reworking prompts and templates, a shadow week
API_MIGRATION_DAYS = 15                  # a vendor retires the model; the replacement behaves differently
OPEN_MIGRATION_DAYS = 5                  # the same open weights move to another host


def workloads():
    w, b = _load()
    out = {}

    # ---- tax-notice triage -------------------------------------------------
    r = w["tax_notice_triage"]
    inp = int(r["input_tokens"]) / 1e6; cached = int(r["cached_tokens"]) / 1e6
    outp = (int(r["output_tokens"]) + int(r["reasoning_tokens"])) / 1e6
    peak_day_tps = (inp + outp) * 1e6 * 2.2 / DAY_UNITS / 86_400   # notices may queue within the day
    cap = mixed_capacity(inp / (inp + outp), "8B")
    g = {"residency": ("pass", "firm policy: contracted processor, any approved region, zero retention (case)"),
         "licence_modality": ("pass", "text task; current vendor terms")}
    t = Workload("tax_notice_triage", "Tax-notice triage", float(r["calls"]), inp, cached, outp, peak_day_tps,
                 "peak month-end day spread over 24 hours (notices may wait hours)",
                 3.0, "ASSUMPTION: a misrouted notice costs about 20 minutes of a senior associate to catch and reroute",
                 golden_feasible=2000)
    t.options = [
        Option("api", "Keep the mid-tier API", "6", "per_token", dict(g, capability=("pass", "incumbent")),
               api_monthly_usd=float(r["usd"]), fte=0.05, forced_changes_per_year=1.0,
               migration_days=API_MIGRATION_DAYS, latency_fit=5, control=1, exit_ease=2),
        Option("serverless", "Managed serverless open-weight (gpt-oss-120B)", "5a", "per_token",
               dict(g, licence_modality=("pass", "Apache 2.0, text model (S-0026)"),
                    retention=("unknown", "zero retention must be written into the chosen provider's contract"),
                    capability=("unknown", "golden set with deadline-notice recall test (Chapter 29)")),
               p_in=P_IN, p_out=P_OUT, fte=0.10, forced_changes_per_year=0.5, migration_days=OPEN_MIGRATION_DAYS,
               latency_fit=5, control=2, exit_ease=4),
        Option("dedicated", "Managed dedicated open-weight endpoint", "5b", "per_gpu_hour",
               dict(g, licence_modality=("pass", "Apache 2.0"), capability=("unknown", "golden set (Chapter 29)")),
               gpu_hour_usd=DEDICATED_H, capacity_tps=cap, fte=0.25, forced_changes_per_year=0.25,
               migration_days=OPEN_MIGRATION_DAYS, latency_fit=5, control=3, exit_ease=4),
        Option("selfhost", "Self-operated on a rented GPU", "3", "per_gpu_hour",
               dict(g, licence_modality=("pass", "Apache 2.0"), capability=("unknown", "golden set (Chapter 29)")),
               gpu_hour_usd=RAW_H, capacity_tps=cap, fte=1.0, latency_fit=5, control=4, exit_ease=3),
    ]
    out[t.key] = t

    # ---- invoice extraction ------------------------------------------------
    r = w["invoice_extraction"]
    inp = int(r["input_tokens"]) / 1e6; cached = int(r["cached_tokens"]) / 1e6
    outp = (int(r["output_tokens"]) + int(r["reasoning_tokens"])) / 1e6
    bh = float(b["invoice_extraction"]["business_hour_mean_tps"])
    cap = mixed_capacity(inp / (inp + outp), "8B")
    g = {"residency": ("pass", "firm policy: contracted processor, approved region, zero retention (case)")}
    i = Workload("invoice_extraction", "Invoice extraction", float(r["calls"]), inp, cached, outp, bh * 1.5,
                 "business-hour mean x 1.5 (ASSUMPTION: peak-to-mean within the working day)",
                 0.37, "ASSUMPTION: an accounts clerk fixes a wrong field in about 4 minutes at Rs 500 an hour loaded",
                 golden_feasible=2000)
    vlm = ("unknown", "gpt-oss is text-only (S-0026); no open vision-language model shortlisted or priced yet (Chapter 34)")
    i.options = [
        Option("api", "Keep the mid-tier vision API", "6", "per_token",
               dict(g, licence_modality=("pass", "incumbent reads images"), capability=("pass", "incumbent")),
               api_monthly_usd=float(r["usd"]), fte=0.05, forced_changes_per_year=1.0,
               migration_days=API_MIGRATION_DAYS, latency_fit=4, control=1, exit_ease=2),
        Option("serverless", "Managed serverless open vision model (price proxy)", "5a", "per_token",
               dict(g, licence_modality=vlm, retention=("unknown", "zero retention in contract"),
                    capability=("unknown", "field-level golden set (Chapter 29)")),
               p_in=P_IN, p_out=P_OUT, fte=0.10, forced_changes_per_year=0.5, migration_days=OPEN_MIGRATION_DAYS,
               latency_fit=4, control=2, exit_ease=4),
        Option("dedicated", "Managed dedicated open vision model", "5b", "per_gpu_hour",
               dict(g, licence_modality=vlm, capability=("unknown", "field-level golden set")),
               gpu_hour_usd=DEDICATED_H, capacity_tps=cap, fte=0.25, forced_changes_per_year=0.25,
               migration_days=OPEN_MIGRATION_DAYS, latency_fit=5, control=3, exit_ease=4),
        Option("selfhost", "Self-operated vision model on a rented GPU", "3", "per_gpu_hour",
               dict(g, licence_modality=vlm, capability=("unknown", "field-level golden set")),
               gpu_hour_usd=RAW_H, capacity_tps=cap, fte=1.0, latency_fit=5, control=4, exit_ease=3),
    ]
    out[i.key] = i

    # ---- contract review ---------------------------------------------------
    r = w["contract_review"]
    inp = int(r["input_tokens"]) / 1e6; cached = int(r["cached_tokens"]) / 1e6
    outp = (int(r["output_tokens"]) + int(r["reasoning_tokens"])) / 1e6
    bh = float(b["contract_review"]["business_hour_mean_tps"])
    cap = mixed_capacity(inp / (inp + outp), "70B")
    review = ("pass", "every output reviewed by a qualified person before use (firm policy, case)")
    c = Workload("contract_review", "Contract review", float(r["calls"]), inp, cached, outp, bh * 2.0,
                 "business-hour mean x 2 (ASSUMPTION: bursty, few long documents)",
                 400.0, "ASSUMPTION: a missed clause costs about USD 400 in partner time to find later and fix, before any liability",
                 golden_feasible=300)
    c.options = [
        Option("api", "Keep the frontier API with EU processing", "6", "per_token",
               {"residency": ("pass", "vendor contract covers EU processing for EU clients (case)"),
                "licence_modality": ("pass", "incumbent"), "review": review, "capability": ("pass", "incumbent")},
               api_monthly_usd=float(r["usd"]), fte=0.05, forced_changes_per_year=1.0,
               migration_days=API_MIGRATION_DAYS, latency_fit=4, control=1, exit_ease=2),
        Option("serverless", "Managed serverless open-weight, shared US pool", "5a", "per_token",
               {"residency": ("fail", "about 40% of contracts are EU clients' and must be processed in the EU; the priced plan offers no EU-only pool (case)"),
                "licence_modality": ("pass", "Apache 2.0"), "review": review,
                "capability": ("unknown", "clause-level golden set")},
               p_in=P_IN, p_out=P_OUT, fte=0.10, forced_changes_per_year=0.5, migration_days=OPEN_MIGRATION_DAYS,
               latency_fit=3, control=2, exit_ease=4),
        Option("dedicated", "Managed dedicated endpoint in an EU region", "5b", "per_gpu_hour",
               {"residency": ("unknown", "EU-region dedicated capacity for the chosen model not yet confirmed (Chapter 4)"),
                "licence_modality": ("pass", "Apache 2.0"), "review": review,
                "capability": ("unknown", "clause-level golden set")},
               gpu_hour_usd=DEDICATED_H, capacity_tps=cap, fte=0.25, forced_changes_per_year=0.25,
               migration_days=OPEN_MIGRATION_DAYS, latency_fit=4, control=3, exit_ease=4),
        Option("selfhost", "Self-operated large model on a rented EU GPU", "3", "per_gpu_hour",
               {"residency": ("pass", "EU-region rental"), "licence_modality": ("pass", "Apache 2.0"), "review": review,
                "capability": ("unknown", "clause-level golden set")},
               gpu_hour_usd=RAW_H, capacity_tps=cap, fte=1.0, latency_fit=4, control=4, exit_ease=3),
    ]
    out[c.key] = c
    return out


VOLUMES = (1, 10, 50)
