---
status: proposed (conditional)
date: 2026-11-28
decision-makers: Arjun Rao (head of engineering), Leena Kapoor (data-protection officer), Daniel Okafor (CISO), Farah Siddiqui (CFO)
consulted: Tomás Ferreira (compliance manager, EU client)
prepared-by: Meera Iyer
---

# ADR-0002: EU contract review keeps the frontier API, with a qualified EU-only fallback

All figures are from the synthetic Saffron Ledger case (04-code/runs/ch04/). Educational example; not legal advice.

## Context and Problem Statement

An EU client's supplier questionnaire (November 2026) asked which legal systems could compel disclosure of its
contracts and how quickly Saffron could restore contract review after a supplier failure (client clause: 30 working
days). The sovereignty control map (Framework 3) shows the incumbent frontier API passes residency (EU processing
addendum), has compulsion set {EU, IN, US (direct)}, and an exit time of 45 working days.
On 26 November 2026 the client accepted US reach for the 2027 renewal, on condition that Saffron can restore
contract review on a path with no US party within 30 working days.

## Decision Drivers

- Residency: EU processing for EU clients' contracts (Leena Kapoor's policy).
- Fallback path must meet the strict requirement: compulsion set within {EU, IN}, no contested entries.
- Exit within 30 working days; contractual evidence at least.
- Capability: every output is read by a qualified reviewer, but a weaker model raises review cost.

## Considered Options

1. Incumbent only (exit 45 days; fails the clause).
2. Move all contract review to Saffron's engine on a rented EU GPU: USD 1,081/month extra (Chapter 3 ledger), exit 24 days, capability unknown.
3. Incumbent plus a standby EU-only path (pinned open weights, framework contract with an EU-headquartered GPU host): USD 100.4/month, exit 4 days.
4. Incumbent plus a pre-qualified closed API from an EU-headquartered vendor: USD 159.5/month, exit 3 days.

## Decision Outcome

Chosen: keep the incumbent and qualify both options 3 and 4 in parallel; the first to pass the golden set becomes the
fallback. Break-even forced-exit rates: 0.0103 a year for option 3 and 0.016 for option 4 (cost of a fallback day
USD 2,857: 114.29 EU contracts a day at USD 25 of manual first-pass review).

### Consequences

- Good: meets the client's condition at about one tenth of the cost of option 2; keeps the incumbent's quality.
- Bad: two qualification efforts; the open-weight standby may fail the capability test.

### Confirmation

- Golden set of 300 contracts (Chapter 29) run on each candidate fallback; acceptance thresholds set in Chapter 32.
- Framework contract with the EU GPU host signed, naming EU sites and no non-EU parent (contractual evidence).
- Quarterly drill: route 50 EU contracts through the fallback, record the time taken and the weights sha256.
- If neither fallback passes by 31 March 2027, Saffron tells the client before renewal that it cannot meet the condition.

## More Information

Revisit when: the client withdraws US acceptance; the incumbent retires the model or the EU tier; the Court of
Justice rules on the EU-US Data Privacy Framework appeal; Chapter 26's sourcing review.

## Addendum, 28 November 2026 (Chapter 5)
The standby EU-only path names its first candidate weights from the model tracker (`runs/ch05/tracker.md`): Gemma 4 31B (Apache 2.0; text and image input; native context 262,144 tokens against the 44,500 a mean contract call needs). At FP8 its weights take 30.7 GB of one H100, leaving 41.3 GB of usable memory for cache; the cache cost per token must be read from the downloaded `config.json` (Lab 5.2A) before concurrency is sized. The same model is offered in AWS's EU sovereign region (S-0029), so the pre-qualified vendor path and the standby path can be tested on the 300-contract golden set with one model. Mistral Large 4 is recorded as an EU-published alternative (eight H100s at MXFP4, custom licence, context not stated) and is not shortlisted. All model facts are claimed evidence; capability on contracts is unknown until the golden-set run.

## Addendum, 28 November 2026 (Chapter 8)
Cache cost per token read from Gemma 4 31B's `config.json` (S-0097) and checked against the Gemma 4 technical report's 32k int8 figure (S-0098): 50 sliding-window layers (window 1,024; 16 KV heads x 256) hold a fixed 0.839 GB per sequence at BF16; 10 global layers (4 KV heads x 512, keys re-used as values) add 40,960 bytes per token. A mean contract call (44,500 tokens of context) holds 2.662 GB, so the 41.3 GB left after FP8 weights holds 15 concurrent calls at BF16 cache (31 at FP8). A fallback day of 114.29 contracts needs at least 0.47 GPU-hours by lower bounds (runs/ch08/derived.txt section J). Decision: BF16 cache at fallback volume (no FP8-cache quality question to settle); the 300-contract golden-set run records peak cache per call and measured step time against the 20.5 ms bound. All figures synthetic case arithmetic.
