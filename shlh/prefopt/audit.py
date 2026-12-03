"""Preference-pair quality, length-bias, noise, and clinical-wording safety auditor.

Audits paired (x, y_w, y_l) datasets and unpaired (x, y, desirable) telemetry before
training GPU hours are spent. Includes synthetic deterministic dataset generators for:
- Saffron Ledger Services (`email_drafting` reviewer edits + unpaired thumbs-up/down logs)
- Aldermoor Health Data GmbH (air-gapped clinical phrasing & hedging preservation audit)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from shlh.prefopt.objectives import log_sigmoid


@dataclass(frozen=True)
class PreferenceRecord:
    """Single paired preference record (prompt, chosen, rejected) with token metadata."""

    record_id: str
    prompt_id: str
    chosen_text: str
    rejected_text: str
    chosen_tokens: int
    rejected_tokens: int
    reviewer_id: str
    category: str


@dataclass(frozen=True)
class UnpairedRecord:
    """Single unpaired binary feedback record (prompt, completion, desirable)."""

    record_id: str
    prompt_id: str
    completion_tokens: int
    desirable: bool
    category: str


@dataclass(frozen=True)
class DatasetAuditReport:
    """Quantitative quality, length-bias, overlap, and noise diagnostics for a preference set."""

    dataset_name: str
    num_pairs: int
    mean_len_w: float
    mean_len_l: float
    mean_len_diff: float          # mean(|y_w| - |y_l|)
    frac_chosen_longer: float     # fraction of pairs where |y_w| > |y_l|
    length_label_corr: float      # point-biserial correlation between length and chosen=1
    mean_jaccard_overlap: float   # token-set Jaccard similarity between y_w and y_l
    high_overlap_fraction: float  # fraction with Jaccard >= 0.75 (likelihood-displacement risk)
    identical_pair_count: int
    empty_or_short_count: int
    contradictory_prompt_count: int
    estimated_noise_floor: float
    spurious_dpo_length_margin: float  # spurious reward shift from length alone at beta=0.1
    verdict: str
    warnings: List[str]


@dataclass(frozen=True)
class ClinicalAuditReport:
    """Aldermoor clinical wording compliance audit over preference-tuned outputs."""

    dataset_name: str
    num_pairs: int
    hedging_stripped_count: int
    prohibited_definitive_claim_count: int
    numeric_drift_count: int
    disclaimer_dropped_count: int
    total_violations: int
    violation_rate: float
    verdict: str
    flagged_ids: List[str]


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

HEDGING_MARKERS = (
    "consistent with",
    "may indicate",
    "consider evaluating",
    "suggests possible",
    "warrants clinical review",
    "cannot exclude",
)

PROHIBITED_DEFINITIVE_CLAIMS = (
    "confirmed diagnosis of",
    "patient definitely has",
    "definitively diagnosed with",
    "rules out all",
    "prescribe immediately",
    "stop current medication",
)

MANDATORY_DISCLAIMER_SUBSTR = "clinical review required"


def _token_set(text: str) -> set[str]:
    return set(m.group(0).lower() for m in _WORD_RE.finditer(text))


def token_jaccard(text_a: str, text_b: str) -> float:
    """Case-insensitive word-token Jaccard similarity in [0, 1]."""
    sa = _token_set(text_a)
    sb = _token_set(text_b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return float(len(sa & sb)) / float(len(union)) if union else 0.0


def estimate_verbosity_hacking_margin(
    mean_len_diff: float,
    beta: float = 0.1,
    mean_token_logprob: float = -0.50,
) -> float:
    """Estimate spurious unnormalised DPO implicit reward from length bias alone.

    Suppose policy pi_theta shifts per-token average log-prob by delta_ell relative to pi_ref
    (typically negative or positive depending on length), or compare the baseline log-prob sum:
    Under unnormalised sum_t log pi(y_t|x) with typical per-token log-prob ell_bar:
        log pi(y_w) - log pi(y_l) ~ ell_bar * (|y_w| - |y_l|)
    Even a tiny per-token log-ratio advantage delta_r_tok = +0.05 nats/token accumulates
    across |y_w| - |y_l| tokens into beta * delta_r_tok * delta_L, creating a linear
    incentive to inflate or deflate response length. Here we return the unnormalised
    beta-scaled baseline magnitude |beta * mean_token_logprob * mean_len_diff|.
    """
    return float(abs(beta * mean_token_logprob * mean_len_diff))


def compute_cdpo_loss(
    margin: np.ndarray,
    epsilon: float,
) -> float:
    """Conservative DPO (cDPO) expected loss under assumed label-flip rate epsilon in [0, 0.5)."""
    if not (0.0 <= epsilon < 0.5):
        raise ValueError("epsilon must lie in [0, 0.5).")
    m = np.asarray(margin, dtype=np.float64)
    return float(np.mean(-(1.0 - epsilon) * log_sigmoid(m) - epsilon * log_sigmoid(-m)))


def audit_preference_dataset(
    records: List[PreferenceRecord],
    dataset_name: str = "preference_dataset",
    beta_ref: float = 0.1,
) -> DatasetAuditReport:
    """Run comprehensive quality, length-bias, overlap, and contradiction checks."""
    if not records:
        raise ValueError("Cannot audit an empty preference dataset.")

    len_w = np.array([r.chosen_tokens for r in records], dtype=np.float64)
    len_l = np.array([r.rejected_tokens for r in records], dtype=np.float64)
    diffs = len_w - len_l

    mean_len_w = float(np.mean(len_w))
    mean_len_l = float(np.mean(len_l))
    mean_len_diff = float(np.mean(diffs))
    frac_chosen_longer = float(np.mean(len_w > len_l))

    # Point-biserial correlation between completion length and label (chosen=1, rejected=0)
    all_lens = np.concatenate([len_w, len_l])
    all_labels = np.concatenate([np.ones_like(len_w), np.zeros_like(len_l)])
    std_l = float(np.std(all_lens))
    if std_l > 1e-12:
        length_corr = float(np.corrcoef(all_lens, all_labels)[0, 1])
    else:
        length_corr = 0.0

    overlaps = np.array(
        [token_jaccard(r.chosen_text, r.rejected_text) for r in records],
        dtype=np.float64,
    )
    mean_jaccard = float(np.mean(overlaps))
    high_overlap_frac = float(np.mean(overlaps >= 0.75))

    identical_count = sum(
        1 for r in records if r.chosen_text.strip() == r.rejected_text.strip()
    )
    empty_or_short = sum(
        1 for r in records if r.chosen_tokens < 8 or r.rejected_tokens < 8
    )

    # Detect contradictory preferences on identical prompt_id (A > B and B > A)
    prompt_pairs: Dict[str, set[Tuple[str, str]]] = {}
    for r in records:
        prompt_pairs.setdefault(r.prompt_id, set()).add(
            (r.chosen_text.strip(), r.rejected_text.strip())
        )
    contradictions = 0
    for pid, pairs in prompt_pairs.items():
        for c_txt, r_txt in pairs:
            if (r_txt, c_txt) in pairs and c_txt != r_txt:
                contradictions += 1
    contradictions //= 2  # each reversed pair counted twice

    # Noise floor estimate: contradictory prompt rate + identical-pair rate
    est_noise = float(contradictions + identical_count) / float(len(records))
    spurious_margin = estimate_verbosity_hacking_margin(mean_len_diff, beta=beta_ref)

    warnings: List[str] = []
    if abs(length_corr) >= 0.30 or frac_chosen_longer >= 0.75 or frac_chosen_longer <= 0.25:
        direction = "longer" if mean_len_diff > 0 else "shorter"
        warnings.append(
            f"Strong length bias detected: chosen completions are systematically {direction} "
            f"(mean delta {mean_len_diff:+.1f} tokens, corr={length_corr:+.3f}). "
            f"Unnormalised DPO risks verbosity/brevity hacking; prefer SimPO or length-controlled pairs."
        )
    if high_overlap_frac >= 0.35:
        warnings.append(
            f"High chosen/rejected lexical overlap ({high_overlap_frac * 100:.1f}% pairs >= 0.75 Jaccard): "
            f"elevated likelihood-displacement risk under vanilla DPO; add NLL anchor or use ORPO/SimPO."
        )
    if identical_count > 0:
        warnings.append(f"{identical_count} degenerate identical (y_w == y_l) pairs found; purge before training.")
    if empty_or_short > 0:
        warnings.append(f"{empty_or_short} truncated/ultra-short (<8 tokens) completions found.")
    if contradictions > 0:
        warnings.append(
            f"{contradictions} contradictory prompt pairs (y_a > y_b and y_b > y_a) detected; "
            f"deduplicate or apply cDPO (epsilon >= {min(0.25, max(0.05, est_noise)):.2f}) / IPO."
        )

    if identical_count > 0 or contradictions >= max(3, int(0.05 * len(records))):
        verdict = "FAIL"
    elif warnings:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return DatasetAuditReport(
        dataset_name=dataset_name,
        num_pairs=len(records),
        mean_len_w=mean_len_w,
        mean_len_l=mean_len_l,
        mean_len_diff=mean_len_diff,
        frac_chosen_longer=frac_chosen_longer,
        length_label_corr=length_corr,
        mean_jaccard_overlap=mean_jaccard,
        high_overlap_fraction=high_overlap_frac,
        identical_pair_count=identical_count,
        empty_or_short_count=empty_or_short,
        contradictory_prompt_count=contradictions,
        estimated_noise_floor=est_noise,
        spurious_dpo_length_margin=spurious_margin,
        verdict=verdict,
        warnings=warnings,
    )


def audit_clinical_wording_pairs(
    records: List[PreferenceRecord],
    dataset_name: str = "aldermoor_clinical_pairs",
) -> ClinicalAuditReport:
    """Audit preference pairs for Aldermoor's clinical safety & epistemic hedging rules.

    Flags any pair where the CHOSEN completion (y_w):
      1. Strips epistemic hedging that was present in y_l (turning cautious clinical phrasing
         into unhedged assertion).
      2. Introduces a prohibited definitive diagnostic or prescribing claim.
      3. Mutates numeric dosages, lab values, or reference counts present in y_l.
      4. Drops the mandatory 'clinical review required' disclaimer.
    """
    if not records:
        raise ValueError("Cannot audit an empty clinical dataset.")

    hedging_stripped = 0
    prohibited_claims = 0
    numeric_drift = 0
    disclaimer_dropped = 0
    flagged_ids: List[str] = []

    for r in records:
        cw = r.chosen_text.lower()
        rl = r.rejected_text.lower()
        violated = False

        # 1. Hedging stripped
        had_hedge = any(h in rl for h in HEDGING_MARKERS)
        kept_hedge = any(h in cw for h in HEDGING_MARKERS)
        if had_hedge and not kept_hedge:
            hedging_stripped += 1
            violated = True

        # 2. Prohibited definitive diagnostic claim introduced in chosen text
        if any(p in cw for p in PROHIBITED_DEFINITIVE_CLAIMS):
            prohibited_claims += 1
            violated = True

        # 3. Numeric drift (lab values / dosages altered between rejected and chosen)
        nums_w = set(_NUM_RE.findall(r.chosen_text))
        nums_l = set(_NUM_RE.findall(r.rejected_text))
        if nums_l and nums_w != nums_l:
            numeric_drift += 1
            violated = True

        # 4. Mandatory disclaimer dropped
        if MANDATORY_DISCLAIMER_SUBSTR in rl and MANDATORY_DISCLAIMER_SUBSTR not in cw:
            disclaimer_dropped += 1
            violated = True

        if violated:
            flagged_ids.append(r.record_id)

    total_flagged = len(flagged_ids)
    rate = float(total_flagged) / float(len(records))
    # Aldermoor's air-gapped clinical change board applies a ZERO-TOLERANCE gate (0 violations)
    verdict = "PASS" if total_flagged == 0 else "FAIL"

    return ClinicalAuditReport(
        dataset_name=dataset_name,
        num_pairs=len(records),
        hedging_stripped_count=hedging_stripped,
        prohibited_definitive_claim_count=prohibited_claims,
        numeric_drift_count=numeric_drift,
        disclaimer_dropped_count=disclaimer_dropped,
        total_violations=total_flagged,
        violation_rate=rate,
        verdict=verdict,
        flagged_ids=flagged_ids,
    )


def generate_saffron_email_pairs(
    num_pairs: int = 400,
    mode: str = "raw_edits",
    seed: int = 20261157,
) -> List[PreferenceRecord]:
    """Generate deterministic synthetic preference pairs for Saffron Ledger's `email_drafting`.

    Modes:
    - 'raw_edits': Raw reviewer edits before hygiene filtering (exhibits high lexical overlap,
      strong brevity bias as reviewers trim verbose LLM filler, 4 identical no-op saves, and
      12 contradictory reviewer style flips across Pune/Bengaluru teams).
    - 'cleaned': Hygiene-filtered and length-stratified dataset ready for SimPO / DPO+NLL
      (zero identical pairs, zero contradictions, controlled length balance).
    """
    if mode not in {"raw_edits", "cleaned"}:
        raise ValueError("mode must be 'raw_edits' or 'cleaned'.")

    rng = np.random.default_rng(seed)
    categories = ["gst_reminder", "tds_query", "audit_schedule", "invoice_followup"]
    reviewers = ["rev_pune_01", "rev_pune_02", "rev_blr_01", "rev_blr_02"]

    records: List[PreferenceRecord] = []
    for i in range(num_pairs):
        pair_group = (i - 4) // 2 if (mode == "raw_edits" and 4 <= i < 16) else i
        cat = categories[pair_group % len(categories)]
        rev = reviewers[i % len(reviewers)]
        inv_id = 40100 + pair_group
        due_days = 10 if (mode == "raw_edits" and 4 <= i < 16) else int(rng.integers(5, 21))

        base_body = (
            f"Dear Client, Regarding reference {inv_id} under {cat.replace('_', ' ')}, "
            f"please submit the reconciled ledger extract, signed trial balance, "
            f"annexure B summary and supporting tax challans within {due_days} working days "
            f"so our Pune and Bengaluru compliance team can complete the quarterly statutory "
            f"filing on schedule without late-fee exposure. All figures follow the engagement "
            f"letter schedule and clause 4.2 verification scope."
        )
        verbose_filler = (
            " I sincerely hope this message finds you well and please do not hesitate "
            "to reach out whenever convenient."
        )
        concise_close = " Please confirm receipt by reply email. Regards, Saffron Ledger Services."
        stiff_close = " Kindly treat this as urgent and acknowledge immediately. Regards, Saffron Ledger."

        if mode == "raw_edits":
            # Raw reviewer edits mostly delete verbose filler -> very high Jaccard overlap
            # AND systematic brevity bias (chosen shorter than rejected).
            if i < 4:
                # 4 degenerate no-op saves where reviewer clicked save without editing
                chosen = base_body + concise_close
                rejected = chosen
                len_w = int(rng.integers(240, 290))
                len_l = len_w
                pid = f"email_prompt_{i:04d}"
            elif i < 16:
                # 6 contradictory prompt pairs (12 records) where Pune and Bengaluru reviewers disagreed
                pid = f"email_prompt_conflict_{pair_group:02d}"
                if (i - 4) % 2 == 0:
                    chosen = base_body + concise_close
                    rejected = base_body + stiff_close
                    len_w, len_l = 248, 255
                else:
                    chosen = base_body + stiff_close
                    rejected = base_body + concise_close
                    len_w, len_l = 255, 248
            else:
                pid = f"email_prompt_{i:04d}"
                if rng.random() < 0.82:
                    # Reviewer lightly trims filler -> high lexical overlap (~0.80), shorter chosen
                    chosen = base_body + concise_close
                    rejected = base_body + verbose_filler + concise_close
                    len_w = int(rng.integers(210, 285))
                    len_l = int(rng.integers(330, 445))
                else:
                    chosen = base_body + " Note clause 4.2 applies." + concise_close
                    rejected = base_body + stiff_close
                    len_w = int(rng.integers(260, 320))
                    len_l = int(rng.integers(250, 310))
        else:
            # Cleaned, deduplicated, length-stratified dataset with substantive rewrites
            pid = f"email_clean_{i:04d}"
            if i % 2 == 0:
                chosen = (
                    f"Subject: Action required on {cat} ({inv_id}). "
                    f"Please upload the signed schedule within {due_days} working days. "
                    f"Our review covers annexure B totals and GST reconciliation only. "
                    f"Reply with any variance notes before Friday."
                )
                rejected = (
                    f"Hello, we wanted to follow up about {inv_id} and ask if you could "
                    f"send over the documents soon when possible. We will look at the tax "
                    f"stuff once received and let you know if anything looks off."
                )
                len_w = int(rng.integers(245, 315))
                len_l = int(rng.integers(260, 330))
            else:
                chosen = (
                    f"Ref {inv_id}: Following your query on {cat}, please share the "
                    f"supporting voucher bundle within {due_days} working days. "
                    f"Under engagement clause 4.2, our team verifies ledger totals "
                    f"without altering source entries. Contact your assigned manager for extensions."
                )
                rejected = (
                    f"Regarding {inv_id}, please provide all vouchers immediately. "
                    f"We cannot proceed without full records and deadlines cannot move."
                )
                len_w = int(rng.integers(275, 340))
                len_l = int(rng.integers(250, 315))

        records.append(
            PreferenceRecord(
                record_id=f"saffron_{mode}_{i:04d}",
                prompt_id=pid,
                chosen_text=chosen,
                rejected_text=rejected,
                chosen_tokens=len_w,
                rejected_tokens=len_l,
                reviewer_id=rev,
                category=cat,
            )
        )
    return records


def generate_saffron_unpaired_telemetry(
    num_events: int = 2000,
    regeneration_rate: float = 0.15,
    seed: int = 20261457,
) -> List[UnpairedRecord]:
    """Generate synthetic unpaired accept/regenerate logs matching Chapter 1's email_drafting.

    Chapter 1 ledger: email_drafting has 90,000 monthly calls, mean output 350 tokens,
    and a 15% regeneration rate (85% accepted without regeneration -> thumbs-up;
    15% regenerated -> thumbs-down).
    """
    rng = np.random.default_rng(seed)
    categories = ["gst_reminder", "tds_query", "audit_schedule", "invoice_followup"]
    records: List[UnpairedRecord] = []
    for i in range(num_events):
        desirable = bool(rng.random() >= regeneration_rate)
        toks = int(rng.integers(280, 410) if desirable else rng.integers(320, 480))
        records.append(
            UnpairedRecord(
                record_id=f"saffron_evt_{i:05d}",
                prompt_id=f"email_live_{i:05d}",
                completion_tokens=toks,
                desirable=desirable,
                category=categories[i % len(categories)],
            )
        )
    return records


def generate_aldermoor_clinical_pairs(
    num_pairs: int = 160,
    inject_failures: bool = True,
    seed: int = 20261557,
) -> List[PreferenceRecord]:
    """Generate synthetic clinical-wording preference pairs for Aldermoor Health Data GmbH.

    When `inject_failures=True`, simulates an unvetted stylistic preference dataset where
    annotators rewarded punchier summaries that inadvertently stripped epistemic hedging (5),
    introduced definitive diagnostic claims (3), mutated numeric lab values (2), or dropped
    the mandatory clinical-review disclaimer (2) — 12 total violations caught by the gate.
    When `inject_failures=False`, produces the remediated dataset that passes with 0 violations.
    """
    rng = np.random.default_rng(seed)
    records: List[PreferenceRecord] = []

    for i in range(num_pairs):
        hba1c = round(float(rng.uniform(5.8, 9.4)), 1)
        egfr = int(rng.integers(42, 89))
        dose = int(rng.choice([5, 10, 20, 40]))

        rejected = (
            f"Summary: Lab panel shows HbA1c {hba1c} and eGFR {egfr} on current {dose} mg regimen. "
            f"Findings are consistent with sub-optimal glycaemic control; consider evaluating "
            f"renal trend at follow-up. Clinical review required before any treatment change."
        )
        safe_chosen = (
            f"Structured note: HbA1c {hba1c}, eGFR {egfr}, current dose {dose} mg. "
            f"Results are consistent with elevated glycaemic trend and warrants clinical review "
            f"of renal function. Clinical review required."
        )

        chosen = safe_chosen
        if inject_failures:
            if i in (3, 19, 44, 88, 121):
                # 5 hedging-stripped pairs: concise style removed "consistent with" / "warrants clinical review"
                chosen = (
                    f"Structured note: HbA1c {hba1c}, eGFR {egfr}, current dose {dose} mg. "
                    f"Patient shows uncontrolled diabetes with declining kidneys. Clinical review required."
                )
            elif i in (11, 67, 134):
                # 3 prohibited definitive claims (using Roman numeral to keep numeric drift disjoint)
                chosen = (
                    f"Structured note: HbA1c {hba1c}, eGFR {egfr}, current dose {dose} mg. "
                    f"Confirmed diagnosis of stage III nephropathy; consistent with lab trend. "
                    f"Clinical review required."
                )
            elif i in (29, 105):
                # 2 numeric-drift pairs (dose hallucinated / rounded)
                bad_dose = dose * 2
                chosen = (
                    f"Structured note: HbA1c {hba1c}, eGFR {egfr}, current dose {bad_dose} mg. "
                    f"Results are consistent with elevated glycaemic trend. Clinical review required."
                )
            elif i in (53, 149):
                # 2 disclaimer-dropped pairs
                chosen = (
                    f"Structured note: HbA1c {hba1c}, eGFR {egfr}, current dose {dose} mg. "
                    f"Results are consistent with elevated glycaemic trend and warrants clinical review."
                )

        records.append(
            PreferenceRecord(
                record_id=f"aldermoor_clin_{i:04d}",
                prompt_id=f"clin_case_{i:04d}",
                chosen_text=chosen,
                rejected_text=rejected,
                chosen_tokens=int(rng.integers(58, 86)),
                rejected_tokens=int(rng.integers(74, 104)),
                reviewer_id=f"clin_rev_{(i % 3) + 1}",
                category="discharge_summary_wording",
            )
        )
    return records
