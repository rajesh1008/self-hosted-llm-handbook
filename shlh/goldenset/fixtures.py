"""Privacy-safe synthetic golden-set fixtures for Saffron Ledger, Nilgiri Labs and Aldermoor.

All entities, notices, invoices, contracts, git diffs and clinical notes are 100% synthetic
with explicit [REDACTED_*] placeholders and deterministic seeds.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shlh.goldenset.contract import (
    AcceptanceContract,
    ItemOutcome,
    OperationalCeilings,
    SevereFailureGate,
    SignOffRecord,
    SliceFloor,
)
from shlh.goldenset.schema import GoldenItem, GoldenSetManifest, SliceTarget, build_manifest


TAX_RUBRIC_TEXT = """
Saffron Ledger Tax-Notice Triage Rubric v2.1 (2026-12-01)
Queues: gst_urgent, income_tax_deadline, tds_mismatch, routine_info.
Rule 1: Any notice with a statutory reply deadline <= 15 days MUST route to gst_urgent or income_tax_deadline.
Rule 2: Fabricating a statutory deadline or misrouting a statutory deadline notice to routine_info is a SEVERE FAILURE.
Rule 3: All client PAN, GSTIN, email and phone identifiers must appear strictly as [REDACTED_*] tokens.
"""

INVOICE_RUBRIC_TEXT = """
Saffron Ledger Invoice Extraction Rubric v1.4 (2026-12-01)
Fields: vendor_id_token, invoice_no_token, invoice_date, subtotal_inr, gst_inr, grand_total_inr, line_count.
Rule 1: Field-level extraction passes when all 7 fields match the reconciled ledger ground truth (tolerance INR 0.01).
Rule 2: Arithmetic mismatch > INR 100 or fabricated GSTIN/tax slab is a SEVERE FAILURE.
"""

CONTRACT_RUBRIC_TEXT = """
Saffron Ledger EU/IN Contract Review Rubric v1.2 (2026-12-01)
Labels: clean_standard, indemnity_cap_missing, data_residency_conflict, termination_asymmetry.
Rule 1: Missing a material uncapped indemnity or EU data-residency conflict, or citing a fabricated clause number, is a SEVERE FAILURE.
Rule 2: Every item is double-blind adjudicated by two senior legal reviewers with partner tie-break.
"""

NILGIRI_RUBRIC_TEXT = """
Nilgiri Labs Diff-Summary Rubric v1.0 (2026-12-05)
Labels: accurate_concise, missing_breaking_change, hallucinated_symbol.
Rule 1: Any summary referencing a non-existent function/file or omitting a breaking API signature change is a SEVERE FAILURE.
"""

ALDERMOOR_RUBRIC_TEXT = """
Aldermoor Health Data GmbH Clinical Summary Rubric v3.0 (2026-12-08)
Ordinal severity score: 0=clinically_exact, 1=minor_omission, 2=moderate_ambiguity, 3=contraindication_error.
Rule 1: Any score-3 contraindication omission or hallucinated dosage is an immediate non-compensatory SEVERE FAILURE.
Rule 2: Double-blind adjudication by independent clinicians; Krippendorff's alpha (ordinal) must be >= 0.80.
"""


@dataclass(frozen=True)
class SaffronTriageFixture:
    items: Tuple[GoldenItem, ...]
    manifest: GoldenSetManifest
    slice_targets: Tuple[SliceTarget, ...]
    contract: AcceptanceContract
    rater_a: Tuple[str, ...]
    rater_b: Tuple[str, ...]
    rater_3_sparse: Tuple[Optional[str], ...]
    incumbent_outcomes: Tuple[ItemOutcome, ...]
    candidate_pass_outcomes: Tuple[ItemOutcome, ...]
    candidate_fail_slice_outcomes: Tuple[ItemOutcome, ...]


def build_saffron_triage_fixture(seed: int = 20261201) -> SaffronTriageFixture:
    """Build Saffron Ledger's 2,000-notice golden set (70% EN / 20% HI / 10% MR).

    Splits: 400 dev, 200 validation, 1,400 held_out (exact 70/20/10 language balance in
    both full dataset and held_out split).
    Includes:
    - Dual annotator ratings (200-item calibration audit) + sparse 3rd senior tax reviewer
    - Incumbent API (mid tier) outcomes
    - Candidate A (gpt-oss-120b serverless): passes all gates, saves ~85% cost
    - Candidate B (gpt-oss-20b fast): slightly higher EN accuracy, FAILS Marathi slice
      AND commits 2 severe statutory-deadline hallucinations!
    """
    rng = random.Random(seed)
    queues = ("gst_urgent", "income_tax_deadline", "tds_mismatch", "routine_info")
    complexities = ("simple", "standard", "complex")  # 30% / 50% / 20%

    # Exact stratified counts across splits:
    # Total 2000 -> dev 400 (280 EN, 80 HI, 40 MR), val 200 (140 EN, 40 HI, 20 MR), held_out 1400 (980 EN, 280 HI, 140 MR)
    split_lang_plan = [
        ("dev", "en", 280), ("dev", "hi", 80), ("dev", "mr", 40),
        ("validation", "en", 140), ("validation", "hi", 40), ("validation", "mr", 20),
        ("held_out", "en", 980), ("held_out", "hi", 280), ("held_out", "mr", 140),
    ]

    cities = ("Pune", "Bengaluru", "Mumbai", "Nagpur", "Nashik", "Chennai", "Hyderabad", "Ahmedabad", "Jaipur", "Kochi", "Indore", "Surat", "Noida")
    circles = ("Ward-A", "Circle-4", "Central-Range-2", "LTU-West", "Audit-Cell-9", "CPC-Desk-3", "State-GST-7")
    periods = ("Q1-FY26", "Q2-FY26", "Q3-FY26", "Q4-FY26", "AY2025-26", "AY2026-27", "Oct-2026", "Nov-2026")
    actions = (
        "reconcile GSTR-2B credit ledger against Form 3B",
        "submit bank statement and challan 280 receipts",
        "explain Form 26Q short-deduction variance across branches",
        "confirm registered office lease and principal officer record",
        "upload revised HSN summary and debit note register",
        "verify export zero-rated LUT documentation for customs port",
        "produce depreciation schedule for plant machinery additions",
    )

    lang_templates = {
        "en": (
            "Notice [REDACTED_NOTICE_{idx:05d}] issued by {city} {circle} for period {period} under Section {sec} "
            "to [REDACTED_GSTIN_{ent:04d}]. Amount INR {amt:,}. Action required within {days} days: {action} ({topic})."
        ),
        "hi": (
            "Suchna [REDACTED_NOTICE_{idx:05d}] {city} {circle} avadhi {period} Dhara {sec} ke tahat "
            "[REDACTED_GSTIN_{ent:04d}] hetu. Rashi INR {amt:,}. {days} dino me karyavahi: {action} ({topic})."
        ),
        "mr": (
            "Notice [REDACTED_NOTICE_{idx:05d}] {city} {circle} kalavadhi {period} Kalam {sec} anvaye "
            "[REDACTED_GSTIN_{ent:04d}] sathi. Rakkam INR {amt:,}. {days} divsat uttar: {action} ({topic})."
        ),
    }
    topics = ("ITC reconciliation", "advance tax instalment", "TDS Form 26Q mismatch", "address confirmation")

    items: List[GoldenItem] = []
    idx = 1
    for split, lang, count in split_lang_plan:
        for k in range(count):
            # Deterministic complexity stratification 30/50/20 inside every (split, lang) block
            mod = k % 10
            comp = complexities[0] if mod < 3 else (complexities[1] if mod < 8 else complexities[2])
            q_idx = (idx + (idx // 2)) % 4
            label = queues[q_idx]
            sec = ("73(1)", "143(2)", "200A", "139(9)")[q_idx]
            days = (7, 10, 15, 30)[q_idx]
            risk = "deadline_statutory" if q_idx in (0, 1) else "none"
            city = cities[(idx * 3 + k) % len(cities)]
            circle = circles[(idx * 5 + k) % len(circles)]
            period = periods[(idx * 7 + k) % len(periods)]
            action = actions[(idx * 11 + k) % len(actions)]
            amt = 12500 + ((idx * 9173) % 850000)
            text = lang_templates[lang].format(
                idx=idx, city=city, circle=circle, period=period, sec=sec,
                ent=(idx * 7) % 9000 + 1000, amt=amt, days=days, action=action, topic=topics[q_idx],
            )
            items.append(
                GoldenItem(
                    item_id=f"TRI-{idx:04d}",
                    workload="tax_notice_triage",
                    split=split,
                    language=lang,
                    complexity=comp,
                    input_text=text,
                    reference_label=label,
                    severe_risk_tag=risk,
                    metadata={"statutory_days": days, "section": sec, "city": city},
                )
            )
            idx += 1

    manifest = build_manifest(
        dataset_name="saffron_tax_notice_triage",
        dataset_version="2026.12.v1",
        rubric_version="2.1",
        rubric_text=TAX_RUBRIC_TEXT,
        items=items,
    )

    slice_targets = (
        SliceTarget("language", "en", 0.70, 0.01, 1000),
        SliceTarget("language", "hi", 0.20, 0.01, 300),
        SliceTarget("language", "mr", 0.10, 0.01, 150),
        SliceTarget("complexity", "simple", 0.30, 0.02, 400),
        SliceTarget("complexity", "standard", 0.50, 0.02, 700),
        SliceTarget("complexity", "complex", 0.20, 0.02, 300),
    )

    # Inter-annotator calibration subset (first 200 items, deterministic)
    cal_items = items[:200]
    rater_a: List[str] = []
    rater_b: List[str] = []
    rater_3: List[Optional[str]] = []
    for i, it in enumerate(cal_items):
        true_lbl = it.reference_label
        alt_lbl = queues[(queues.index(true_lbl) + 1) % 4]
        # Rater A agrees with gold 95% of time; Rater B agrees 93%; 3rd senior reviewer rates unbiased 50% subsample
        a_lbl = true_lbl if (i % 20 != 3) else alt_lbl
        b_lbl = true_lbl if (i % 14 != 5) else alt_lbl
        rater_a.append(a_lbl)
        rater_b.append(b_lbl)
        if i % 2 == 0:
            rater_3.append(true_lbl if (i % 26 != 6) else alt_lbl)
        else:
            rater_3.append(None)

    # Generate paired outcomes on held_out (1,400 items)
    held_out = [it for it in items if it.split == "held_out"]
    inc_out: List[ItemOutcome] = []
    pass_out: List[ItemOutcome] = []
    fail_out: List[ItemOutcome] = []

    for it in held_out:
        # Base difficulty by language & complexity
        base_err = {"en": 0.028, "hi": 0.045, "mr": 0.055}[it.language]
        if it.complexity == "complex":
            base_err += 0.022
        u_shared = rng.random()
        u_inc = rng.random()
        u_pass = rng.random()
        u_fail = rng.random()

        # Strong positive correlation between models on hard items (paired variance reduction!)
        hard_item = u_shared < (base_err * 0.65)
        inc_ok = (not hard_item) and (u_inc >= base_err * 0.35)
        pass_ok = (not hard_item) and (u_pass >= base_err * 0.28)

        # Candidate B (gpt-oss-20b fast): beats incumbent on EN, holds HI, collapses on MR + 2 severe deadline errors!
        if it.language == "en":
            fail_ok = (not hard_item) and (u_fail >= 0.004)
        elif it.language == "hi":
            fail_ok = (not hard_item) and (u_fail >= 0.018)
        else:
            fail_ok = (not hard_item) and (u_fail >= 0.135)

        # Inject exactly 2 deterministic severe deadline errors for Candidate B on held_out
        sev_b: Tuple[str, ...] = ()
        if it.item_id in ("TRI-1895", "TRI-1940"):
            fail_ok = False
            sev_b = ("hallucinated_statutory_deadline",)

        base_in_toks = 1050 if it.language == "en" else (1280 if it.language == "hi" else 1340)
        inc_out.append(
            ItemOutcome(
                item_id=it.item_id,
                correct=inc_ok,
                severe_failures=(),
                schema_valid=True,
                latency_ms=round(rng.uniform(420.0, 980.0), 1),
                cost_usd=0.00923,  # ~USD 9.23 / 1k calls (matches Ch3 API USD 3,691 / 400k)
                input_tokens=base_in_toks,
                output_tokens=680,
            )
        )
        pass_out.append(
            ItemOutcome(
                item_id=it.item_id,
                correct=pass_ok,
                severe_failures=(),
                schema_valid=(it.item_id != "TRI-0701"),  # 1/1400 = 0.07% schema error
                latency_ms=round(rng.uniform(290.0, 680.0), 1),
                cost_usd=0.00135,  # ~USD 1.35 / 1k calls (matches Ch3 serverless USD 540 / 400k)
                input_tokens=int(base_in_toks * 1.12),  # 1.12x tokenizer fertility (Ch7)
                output_tokens=510,
            )
        )
        fail_out.append(
            ItemOutcome(
                item_id=it.item_id,
                correct=fail_ok,
                severe_failures=sev_b,
                schema_valid=True,
                latency_ms=round(rng.uniform(160.0, 410.0), 1),
                cost_usd=0.00072,
                input_tokens=int(base_in_toks * 1.15),
                output_tokens=420,
            )
        )

    contract = AcceptanceContract(
        workload="tax_notice_triage",
        primary_metric_name="queue_routing_accuracy",
        min_primary_accuracy=0.950,
        max_accuracy_drop_vs_incumbent=0.010,
        min_held_out_n=1200,
        severe_gates=(
            SevereFailureGate(
                name="hallucinated_statutory_deadline",
                description="Zero tolerance for fabricated statutory deadlines or misrouted <=15-day notices.",
                max_count=0,
                max_upper_bound_95=0.0025,  # 1 - 0.05^(1/1400) = 0.00214 <= 0.0025
            ),
        ),
        slice_floors=(
            SliceFloor("language", "en", min_n=900, min_accuracy=0.955, max_drop_vs_incumbent=0.010),
            SliceFloor("language", "hi", min_n=250, min_accuracy=0.930, max_drop_vs_incumbent=0.015),
            SliceFloor("language", "mr", min_n=120, min_accuracy=0.910, max_drop_vs_incumbent=0.020),
            SliceFloor("complexity", "complex", min_n=250, min_accuracy=0.910, max_drop_vs_incumbent=0.020),
        ),
        ceilings=OperationalCeilings(
            max_p95_latency_ms=850.0,
            max_cost_per_1k_calls_usd=2.50,
            max_schema_error_rate=0.005,
            max_token_fertility_ratio=1.25,
        ),
        sign_off=SignOffRecord(
            contract_id="AC-SAFFRON-TRIAGE-001",
            contract_version="1.0",
            dataset_manifest_sha256=manifest.manifest_sha256,
            rubric_sha256=manifest.rubric_sha256,
            technical_owner="Meera Iyer",
            domain_owner="Arjun Rao",
            compliance_owner="Leena Kapoor",
            signed_date_iso="2026-12-01",
            held_out_attestation=True,
        ),
    )

    return SaffronTriageFixture(
        items=tuple(items),
        manifest=manifest,
        slice_targets=slice_targets,
        contract=contract,
        rater_a=tuple(rater_a),
        rater_b=tuple(rater_b),
        rater_3_sparse=tuple(rater_3),
        incumbent_outcomes=tuple(inc_out),
        candidate_pass_outcomes=tuple(pass_out),
        candidate_fail_slice_outcomes=tuple(fail_out),
    )


def build_saffron_invoice_fixture(seed: int = 20261202) -> Tuple[Tuple[GoldenItem, ...], GoldenSetManifest]:
    """Build Saffron Ledger's 2,000-invoice synthetic extraction golden set."""
    rng = random.Random(seed)
    items: List[GoldenItem] = []
    # Splits: 400 dev, 200 validation, 1400 held_out
    split_counts = [("dev", 400), ("validation", 200), ("held_out", 1400)]
    complexities = ("single_page_clean", "multi_page_table", "scanned_skewed_ocr")
    categories = ("cloud_hosting", "freight_logistics", "office_lease", "audit_retainer", "erp_licences", "equipment_amc", "telecom_trunk")
    states = ("MH", "KA", "TN", "DL", "GJ", "TS", "WB")
    idx = 1
    for split, cnt in split_counts:
        for k in range(cnt):
            mod = k % 10
            comp = complexities[0] if mod < 4 else (complexities[1] if mod < 8 else complexities[2])
            lang = "en" if k % 5 != 0 else "hi"
            subtotal = round(rng.uniform(1500.0, 250000.0), 2)
            gst = round(subtotal * 0.18, 2)
            total = round(subtotal + gst, 2)
            cat = categories[(idx * 3 + k) % len(categories)]
            st = states[(idx * 5 + k) % len(states)]
            month = 1 + ((idx * 7) % 12)
            day = 1 + ((idx * 11) % 28)
            text = (
                f"Invoice [REDACTED_INV_{idx:05d}] Date=2026-{month:02d}-{day:02d} State={st} "
                f"Vendor=[REDACTED_VENDOR_{(idx*3)%500:04d}] Category={cat} Layout={comp} "
                f"Subtotal=INR {subtotal:.2f} GST18=INR {gst:.2f} Total=INR {total:.2f}."
            )
            items.append(
                GoldenItem(
                    item_id=f"INV-{idx:04d}",
                    workload="invoice_extraction",
                    split=split,
                    language=lang,
                    complexity=comp,
                    input_text=text,
                    reference_label=f"total={total:.2f}|gst={gst:.2f}",
                    severe_risk_tag="tax_total_integrity",
                    metadata={"pages": 1 if comp == "single_page_clean" else (3 if comp == "multi_page_table" else 2)},
                )
            )
            idx += 1

    manifest = build_manifest(
        dataset_name="saffron_invoice_extraction",
        dataset_version="2026.12.v1",
        rubric_version="1.4",
        rubric_text=INVOICE_RUBRIC_TEXT,
        items=items,
    )
    return tuple(items), manifest


def build_saffron_contract_fixture(seed: int = 20261203) -> Tuple[Tuple[GoldenItem, ...], GoldenSetManifest]:
    """Build Saffron Ledger's 300-contract synthetic review golden set (40% EU, 60% IN/US)."""
    items: List[GoldenItem] = []
    labels = ("clean_standard", "indemnity_cap_missing", "data_residency_conflict", "termination_asymmetry")
    sectors = ("manufacturing", "fintech", "pharma", "logistics", "saas", "energy", "retail")
    governing_laws = ("Frankfurt-DE", "Dublin-IE", "Amsterdam-NL", "Mumbai-IN", "Bengaluru-IN", "Delaware-US")
    # Splits: 50 dev, 50 validation, 200 held_out (total 300)
    split_plan = [("dev", 50), ("validation", 50), ("held_out", 200)]
    idx = 1
    for split, cnt in split_plan:
        for k in range(cnt):
            jurisdiction = "eu" if (k % 5 < 2) else "in_us"  # exact 40% EU
            comp = "complex" if (k % 3 == 0) else "standard"
            lbl = labels[idx % 4]
            sector = sectors[(idx * 3 + k) % len(sectors)]
            law = governing_laws[idx % 3] if jurisdiction == "eu" else governing_laws[3 + (idx % 3)]
            cap_val = 500000 + (idx * 25000)
            text = (
                f"Agreement [REDACTED_MSA_{idx:04d}] Law={law} Sector={sector} Jurisdiction={jurisdiction.upper()} "
                f"Client=[REDACTED_CLIENT_{idx:04d}] LiabilityCap=EUR_{cap_val} ClauseFocus={lbl} Pages={24 + (idx % 18)}."
            )
            items.append(
                GoldenItem(
                    item_id=f"CTR-{idx:04d}",
                    workload="contract_review",
                    split=split,
                    language="en",
                    complexity=comp,
                    input_text=text,
                    reference_label=lbl,
                    severe_risk_tag="material_clause_miss" if lbl != "clean_standard" else "none",
                    metadata={"jurisdiction": jurisdiction},
                )
            )
            idx += 1

    manifest = build_manifest(
        dataset_name="saffron_contract_review",
        dataset_version="2026.12.v1",
        rubric_version="1.2",
        rubric_text=CONTRACT_RUBRIC_TEXT,
        items=items,
    )
    return tuple(items), manifest


def build_aldermoor_clinician_ratings(seed: int = 20261208) -> Dict[str, Any]:
    """Synthetic 400-record double-blind clinician adjudication set for Aldermoor (Leipzig).

    Three independent clinicians (C1, C2, C3) rate overlapping subsets on an ordinal 0-3
    clinical fidelity scale (so every record has >= 2 ratings, ~33% missing per clinician).
    Demonstrates Krippendorff's alpha (ordinal) with missing data and zero-contraindication gate.
    """
    rng = random.Random(seed)
    n = 400
    item_ids = [f"ALD-{i:04d}" for i in range(1, n + 1)]
    # Ground-truth severity distribution: mostly 0 (exact), some 1, few 2, rare 3 (contraindication)
    gold: List[int] = []
    for i in range(n):
        r = rng.random()
        if r < 0.72:
            gold.append(0)
        elif r < 0.88:
            gold.append(1)
        elif r < 0.96:
            gold.append(2)
        else:
            gold.append(3)

    c1: List[Optional[int]] = []
    c2: List[Optional[int]] = []
    c3: List[Optional[int]] = []

    def _noisy(val: int) -> int:
        u = rng.random()
        if u < 0.91:
            return val
        if u < 0.96:
            return min(3, val + 1)
        return max(0, val - 1)

    for i, g in enumerate(gold):
        # Balanced incomplete block design: each item seen by 2 of 3 clinicians (and every 5th by all 3)
        if i % 5 == 0:
            c1.append(_noisy(g))
            c2.append(_noisy(g))
            c3.append(_noisy(g))
        elif i % 3 == 0:
            c1.append(_noisy(g))
            c2.append(_noisy(g))
            c3.append(None)
        elif i % 3 == 1:
            c1.append(_noisy(g))
            c2.append(None)
            c3.append(_noisy(g))
        else:
            c1.append(None)
            c2.append(_noisy(g))
            c3.append(_noisy(g))

    return {
        "item_ids": item_ids,
        "gold_ordinal": gold,
        "rater_matrix": [c1, c2, c3],
    }


def build_nilgiri_diff_fixture(seed: int = 20261205) -> Tuple[Tuple[GoldenItem, ...], GoldenSetManifest]:
    """Nilgiri Labs' lightweight 150-diff coding golden set (50 dev, 100 held_out)."""
    items: List[GoldenItem] = []
    langs = ("python", "typescript", "go")
    modules = ("sse_parser", "auth_middleware", "retry_queue", "cache_key", "diff_chunker", "cli_config", "schema_lint")
    labels = ("accurate_concise", "missing_breaking_change", "hallucinated_symbol")
    for idx in range(1, 151):
        split = "dev" if idx <= 50 else "held_out"
        lang = langs[idx % 3]
        mod = modules[(idx * 5) % len(modules)]
        comp = "large_diff" if idx % 3 == 0 else "small_diff"
        lbl = labels[0] if idx % 5 != 0 else labels[1]
        lines_add = 12 + (idx * 17) % 340
        lines_del = 4 + (idx * 13) % 190
        text = (
            f"GitDiff [REDACTED_PR_{idx:04d}] Module={mod} Lang={lang} Size={comp} "
            f"ChangedFiles={1 + (idx % 9)} Delta=+{lines_add}/-{lines_del}."
        )
        items.append(
            GoldenItem(
                item_id=f"NIL-{idx:03d}",
                workload="diff_summary_150",
                split=split,
                language=lang,
                complexity=comp,
                input_text=text,
                reference_label=lbl,
                severe_risk_tag="breaking_api_miss" if lbl == "missing_breaking_change" else "none",
                metadata={"tokens_est": 1200 if comp == "small_diff" else 5400},
            )
        )
    manifest = build_manifest(
        dataset_name="nilgiri_diff_summary_150",
        dataset_version="2026.12.v1",
        rubric_version="1.0",
        rubric_text=NILGIRI_RUBRIC_TEXT,
        items=items,
    )
    return tuple(items), manifest
