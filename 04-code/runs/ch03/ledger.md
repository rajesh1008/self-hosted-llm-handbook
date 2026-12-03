# Self-host decision ledger: Saffron Ledger (synthetic case), November 2026

Framework 2. Layer 1 gates are non-compensatory. Layer 2 is USD per month. Layer 3 scores decide only inside the tie band.
People priced at USD 2,829 per FTE-month (S-0021 mid band, loaded x1.30, Rs 90/USD). Prices S-0012, dated 24 Nov 2026.

## Tax-notice triage

| Option | Mode | Gates | x1 | x10 | x50 |
|---|---|---|---:|---:|---:|
| Keep the mid-tier API | 6 | pass | 3,691 | 34,123 | 169,377 |
| Managed serverless open-weight (gpt-oss-120B) | 5a | unknown | 540 | 2,604 | 11,775 |
| Managed dedicated open-weight endpoint | 5b | unknown | 4,729 | 4,729 | 12,744 |
| Self-operated on a rented GPU | 3 | unknown | 5,741 | 5,741 | 11,567 |

- x1: **serverless**, conditional: test the unknown gates first; weight stability 100%
- x10: **serverless**, conditional: test the unknown gates first; weight stability 100%
- x50: **selfhost**, conditional: test the unknown gates first; weight stability 66%

Open gates:
- serverless / retention: unknown. zero retention must be written into the chosen provider's contract
- serverless / capability: unknown. golden set with deadline-notice recall test (Chapter 29)
- dedicated / capability: unknown. golden set (Chapter 29)
- selfhost / capability: unknown. golden set (Chapter 29)

## Invoice extraction

| Option | Mode | Gates | x1 | x10 | x50 |
|---|---|---|---:|---:|---:|
| Keep the mid-tier vision API | 6 | pass | 6,638 | 63,593 | 316,728 |
| Managed serverless open vision model (price proxy) | 5a | unknown | 820 | 5,400 | 25,758 |
| Managed dedicated open vision model | 5b | unknown | 4,729 | 12,744 | 52,821 |
| Self-operated vision model on a rented GPU | 3 | unknown | 5,741 | 11,567 | 40,694 |

- x1: **serverless**, conditional: test the unknown gates first; weight stability 100%
- x10: **serverless**, conditional: test the unknown gates first; weight stability 100%
- x50: **serverless**, conditional: test the unknown gates first; weight stability 100%

Open gates:
- serverless / licence_modality: unknown. gpt-oss is text-only (S-0026); no open vision-language model shortlisted or priced yet (Chapter 34)
- serverless / retention: unknown. zero retention in contract
- serverless / capability: unknown. field-level golden set (Chapter 29)
- dedicated / licence_modality: unknown. gpt-oss is text-only (S-0026); no open vision-language model shortlisted or priced yet (Chapter 34)
- dedicated / capability: unknown. field-level golden set
- selfhost / licence_modality: unknown. gpt-oss is text-only (S-0026); no open vision-language model shortlisted or priced yet (Chapter 34)
- selfhost / capability: unknown. field-level golden set

## Contract review

| Option | Mode | Gates | x1 | x10 | x50 |
|---|---|---|---:|---:|---:|
| Keep the frontier API with EU processing | 6 | pass | 4,660 | 43,810 | 217,809 |
| Managed serverless open-weight, shared US pool | 5a | fail | 371 | 908 | 3,295 |
| Managed dedicated endpoint in an EU region | 5b | unknown | 4,729 | 16,752 | 64,844 |
| Self-operated large model on a rented EU GPU | 3 | unknown | 5,741 | 14,480 | 49,432 |

- x1: **api**, decide; weight stability 100%
- x10: **api**, decide; weight stability 100%
- x50: **api**, decide; weight stability 100%

Open gates:
- serverless / residency: fail. about 40% of contracts are EU clients' and must be processed in the EU; the priced plan offers no EU-only pool (case)
- serverless / capability: unknown. clause-level golden set
- dedicated / residency: unknown. EU-region dedicated capacity for the chosen model not yet confirmed (Chapter 4)
- dedicated / capability: unknown. clause-level golden set
- selfhost / capability: unknown. clause-level golden set
