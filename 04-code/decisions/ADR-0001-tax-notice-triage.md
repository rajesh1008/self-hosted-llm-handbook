# ADR-0001: Move tax-notice triage to a managed serverless open-weight endpoint, subject to acceptance tests

- Status: proposed (conditional), 28 November 2026
- Deciders: Arjun Rao (head of engineering), Farah Siddiqui (CFO), Leena Kapoor (DPO), Daniel Okafor (CISO)
- Prepared by: Meera Iyer
- All figures synthetic (Saffron Ledger is a fictional firm); prices dated 24 November 2026 (source register S-0012)

## Context and Problem Statement

Tax-notice triage classifies about 400,000 incoming tax notices a month into a few routing classes. In October 2026 it cost
USD 3,381 on a mid-tier commercial API, and about four fifths of each call's cost was reasoning that the task may not need
(Chapter 1). Farah asked for a decision on where it should run. The decision ledger (Framework 2) compared four options at one,
ten and fifty times today's volume.

## Decision Drivers

- Hard gates: processing by a contracted processor with zero retention (firm policy); a licence that allows commercial use;
  recall of deadline-bearing notices high enough that none is missed in practice.
- Monthly cost including people and a reserve for forced vendor changes.
- The month-end peak (2.2 times an ordinary day) and the fact that notices may wait hours, so no interactive latency target applies.
- Ease of exit if the provider or the model changes.

## Considered Options

1. Keep the mid-tier commercial API (mode 6): USD 3,691 a month at today's volume.
2. Managed serverless open-weight endpoint, gpt-oss-120B (mode 5a): USD 540.
3. Managed dedicated open-weight endpoint (mode 5b): USD 4,729 (1 GPU).
4. Self-operated on a rented GPU (mode 3): USD 5,741 (1 GPU, one engineer).

## Decision Outcome

Chosen option: 2, the managed serverless open-weight endpoint, because it is the cheapest option at one and ten times today's
volume (ledger: serverless at x1, serverless at x10, selfhost at x50) and it keeps the weights portable to another host.
The decision is conditional. Two gates are unknown today: zero retention must be written into the chosen provider's contract,
and the model must pass a golden set that includes every deadline-bearing notice class (Chapter 29). If either fails, the
notices stay on the API and the reasoning budget is set explicitly instead.

### Consequences

- Good: the line falls by about USD 3,151 a month if the gates pass; no capacity planning for month-end.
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
  0.26 extra misroutes per 100 notices (at an assumed USD 3 per misroute). A larger gap loses money.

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
