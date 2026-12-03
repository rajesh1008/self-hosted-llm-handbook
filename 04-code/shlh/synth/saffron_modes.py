"""Saffron Ledger (fictional): deployment modes worth considering for each workload (Chapter 2).

This is a first mapping, before the decision ledger of Chapter 3 applies hard gates and
weighted considerations. Status values:
  current   where the workload runs in November 2026
  examine   a mode the team will price and test in Chapter 3
  later     plausible once a prerequisite exists (an evaluation set, a platform, a team)
  unlikely  possible in principle, but a known property of the workload argues against it
Reasons cite case-ledger facts or Chapter 1 outputs.
"""
MODE_TABLE = {
    "invoice_extraction": [
        ("frontier_api", "current", "mid-tier vision API; USD 6,328 in October"),
        ("managed_serverless", "examine", "narrow, structured task; open vision models on per-token endpoints"),
        ("rented_gpu", "examine", "steady weekday volume; documents carry client financial data"),
        ("own_cluster", "later", "only once a platform exists for several workloads"),
        ("on_device", "unlikely", "documents arrive at a central inbox, not on laptops"),
    ],
    "tax_notice_triage": [
        ("frontier_api", "current", "mid tier with reasoning on by default; USD 3,381"),
        ("managed_serverless", "examine", "short outputs; month-end spike suits pay-per-token"),
        ("rented_gpu", "examine", "notices can queue for hours, so a small GPU can be sized below the peak"),
        ("desk_side", "unlikely", "volume is central and server-side, not an office workload"),
    ],
    "knowledge_assistant": [
        ("frontier_api", "current", "largest line, USD 27,739; long prompts and citations"),
        ("managed_dedicated", "examine", "pinned model and prefix caching for a 3,500-token shared prompt"),
        ("own_cluster", "later", "needs an answer-quality evaluation set first (Chapter 29)"),
        ("managed_serverless", "later", "shared-pool latency varies; acceptable only if the SLO allows"),
    ],
    "contract_review": [
        ("frontier_api", "current", "low volume, high consequence; stays under an egress policy"),
        ("managed_dedicated", "later", "in-region processing for EU clients may require it"),
        ("rented_gpu", "unlikely", "6,000 calls a month cannot keep a large-model GPU busy"),
    ],
    "coding_assistant": [
        ("frontier_api", "current", "agentic and judged on capability; USD 22,776"),
        ("on_device", "examine", "45 MacBooks already paid for; completions and simple edits locally"),
        ("managed_dedicated", "later", "agent sessions benefit from prefix reuse at a pinned model"),
        ("own_cluster", "unlikely", "bursty use by 45 people leaves owned capacity idle most hours"),
    ],
    "email_drafting": [
        ("frontier_api", "current", "mid tier; USD 803"),
        ("managed_serverless", "examine", "moderate volume; tone needs a style evaluation (Chapter 32)"),
        ("rented_gpu", "unlikely", "too small to fill an accelerator"),
    ],
    "meeting_summaries": [
        ("frontier_api", "current", "summaries on the mid tier, transcription per audio minute"),
        ("on_device", "examine", "privacy-sensitive audio; speech models run on a laptop (Chapter 16)"),
        ("desk_side", "examine", "one office machine could transcribe for the whole team"),
        ("managed_serverless", "later", "summaries of redacted transcripts, if the egress policy allows"),
    ],
}
