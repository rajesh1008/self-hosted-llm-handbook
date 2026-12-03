"""Synthetic usage records for Saffron Ledger Services (fictional), October 2026.

Every number here is a case-ledger assumption (00-plan/case-ledger.md), not a measurement
of any real organisation. Records are a weighted sample: each record stands for
`weight` real API calls, so the month can be reproduced without millions of rows.
"""
from __future__ import annotations
import numpy as np

SEED = 20261031
DAYS = 31  # October 2026
SAMPLE_PER_WORKLOAD = 4000

# name: (tier, monthly primary calls, mean input, input log-sigma, cacheable prefix, cache hit,
#        mean visible output, mean reasoning, retry rate, guardrail?, eval share, pattern)
WORKLOADS = {
    "invoice_extraction":   ("mid",      1_200_000,  1_800, 0.35,   600, 0.70,   220,     0, 0.06, False, 0.00, "weekday"),
    "tax_notice_triage":    ("mid",        400_000,  1_100, 0.30,   500, 0.60,    30,   650, 0.00, False, 0.00, "month_end"),
    "knowledge_assistant":  ("frontier",   180_000,  9_000, 0.50, 3_500, 0.50,   450,   800, 0.00, True,  0.12, "weekday"),
    "contract_review":      ("frontier",     6_000, 38_000, 0.60, 2_000, 0.30, 2_500, 4_000, 0.04, False, 0.00, "weekday"),
    "email_drafting":       ("mid",         90_000,  2_500, 0.40,   800, 0.50,   350,     0, 0.15, True,  0.00, "weekday"),
    "meeting_summaries":    ("mid",         24_000, 14_000, 0.45,     0, 0.00,   700,     0, 0.00, False, 0.00, "weekday"),
}
# Coding assistant: agent sessions that resend accumulated history every step.
CODING = dict(tier="frontier", engineers=45, workdays=21, sessions_per_day=12, mean_steps=18,
              base=12_000, per_step=1_000, cache_hit=0.80, out=300, reasoning=500)
AUDIO = dict(hours=6_000, usd_per_minute=0.006)  # transcription billed per audio minute


def _lognormal(rng, mean, sigma, n):
    mu = np.log(mean) - sigma ** 2 / 2  # so that E[X] = mean
    return np.maximum(1, rng.lognormal(mu, sigma, n)).round().astype(int)


def daily_profile(pattern, rng):
    days = np.arange(1, DAYS + 1)
    # 1 October 2026 is a Thursday; weekday index 0 = Monday
    wd = (days + 2) % 7
    base = np.where(wd < 5, 1.0, 0.15)
    if pattern == "month_end":
        base = base * np.where(days >= 25, 2.2, 1.0)
    base = base * rng.normal(1.0, 0.06, DAYS).clip(0.8, 1.2)
    return base / base.sum()


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    recs = []
    daily = {}
    for name, (tier, n, mi, si, pre, hit, mo, mr, retry, guard, evals, pattern) in WORKLOADS.items():
        prof = daily_profile(pattern, rng)
        daily[name] = (prof * n).round().astype(int).tolist()
        k = SAMPLE_PER_WORKLOAD
        w = n / k
        tin = _lognormal(rng, mi, si, k)
        tout = _lognormal(rng, mo, 0.5, k)
        trea = _lognormal(rng, mr, 0.7, k) if mr else np.zeros(k, int)
        cached = np.minimum(tin, np.where(rng.random(k) < hit, pre, 0))
        day = rng.choice(np.arange(1, DAYS + 1), size=k, p=prof)
        for i in range(k):
            r = dict(workload=name, tier=tier, env="prod", purpose="primary", day=int(day[i]),
                     input_tokens=int(tin[i]), cached_input_tokens=int(cached[i]),
                     output_tokens=int(tout[i]), reasoning_tokens=int(trea[i]), weight=w)
            recs.append(r)
            if retry:
                recs.append(dict(r, purpose="retry", weight=w * retry))
            if evals:
                recs.append(dict(r, env="staging", purpose="evaluation", weight=w * evals))
            if guard:
                recs.append(dict(workload=name, tier="small", env="prod", purpose="guardrail",
                                 day=int(day[i]), input_tokens=int(tin[i] * 0 + 600),
                                 cached_input_tokens=0, output_tokens=5, reasoning_tokens=0, weight=w))
    # coding assistant, one record per agent step
    c = CODING
    sessions = c["engineers"] * c["workdays"] * c["sessions_per_day"]
    k_sessions = 600
    w = sessions / k_sessions
    prof = daily_profile("weekday", rng)
    steps_all = np.maximum(1, rng.poisson(c["mean_steps"], k_sessions))
    day_s = rng.choice(np.arange(1, DAYS + 1), size=k_sessions, p=prof)
    dcount = np.zeros(DAYS, int)
    for s, steps in enumerate(steps_all):
        dcount[day_s[s] - 1] += steps
        for step in range(1, steps + 1):
            prefix = c["base"] + (step - 1) * c["per_step"]
            tin = prefix + c["per_step"]
            cached = int(round(c["cache_hit"] * prefix))
            recs.append(dict(workload="coding_assistant", tier=c["tier"], env="prod", purpose="primary",
                             day=int(day_s[s]), input_tokens=int(tin), cached_input_tokens=cached,
                             output_tokens=int(rng.poisson(c["out"])),
                             reasoning_tokens=int(rng.poisson(c["reasoning"])), weight=w))
    daily["coding_assistant"] = (dcount * w).round().astype(int).tolist()
    audio_usd = AUDIO["hours"] * 60 * AUDIO["usd_per_minute"]
    return recs, daily, audio_usd
