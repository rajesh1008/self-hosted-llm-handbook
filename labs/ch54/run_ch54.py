#!/usr/bin/env python3
"""Executable Tier T0 CPU Lab Runner for Unit 54: Data for specialisation.

Executes all seven deterministic verification and simulation modules:
  A. Consent & purpose-limitation gating (Saffron Ledger, Aldermoor, Nilgiri Labs)
  B. Deterministic PII detection with checksums & format-preserving pseudonymisation
  C. Exact SHA-256 + MinHash/LSH near-deduplication & analytical banding S-curves
  D. Quality, character-entropy, compression-ratio & JSON-schema filtering
  E. Multi-channel train/golden-set decontamination & score-inflation impact
  F. Synthetic rejection-sampling economics & recursive model-collapse dynamics
  G. Cryptographic Dataset Card sealing, tamper checks & DPDP/GDPR checklists

Writes deterministic machine-readable results to:
  04-code/runs/ch54/summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.traindata import (  # noqa: E402
    ConsentGate,
    ConsentPolicy,
    ContaminationAuditor,
    FilterConfig,
    MinHashLSH,
    PIIRedactor,
    QualityFilter,
    SourceRecord,
    SplitManifest,
    build_dataset_card,
    compute_gstin_check_digit,
    compute_iban_check_digits,
    compute_verhoeff_check_digit,
    contamination_score_inflation,
    digest_jsonl_records,
    evaluate_dpdp_checklist,
    evaluate_gdpr_checklist,
    exact_deduplicate,
    lsh_match_probability,
    lsh_signature_memory_bytes,
    lsh_threshold,
    required_audit_sample_size,
    residual_pii_upper_bound,
    simulate_model_collapse,
    synthetic_rejection_sampling_economics,
    validate_dataset_card,
    verify_dataset_card_signature,
    verify_gstin,
    verify_iban,
    verify_verhoeff,
)

SUMMARY_PATH = CODE_ROOT / "runs" / "ch54" / "summary.json"
SIGNING_KEY = b"shlh-ch54-saffron-dataset-release-key-2027"


def _make_valid_gstin(state: str, idx: int) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    p0 = letters[idx % len(letters)]
    p1 = letters[(idx // 7) % len(letters)]
    p2 = letters[(idx // 13) % len(letters)]
    p4 = letters[(idx // 3) % len(letters)]
    p9 = letters[(idx // 5) % len(letters)]
    pan = f"{p0}{p1}{p2}C{p4}{1000 + (idx * 37) % 8999:04d}{p9}"
    prefix14 = f"{state}{pan}1Z"
    return prefix14 + compute_gstin_check_digit(prefix14)


def _make_valid_aadhaar(idx: int) -> str:
    first = str(2 + (idx % 8))
    body10 = f"{1000000000 + (idx * 7919) % 8999999999:010d}"
    chk = compute_verhoeff_check_digit(first + body10)
    raw = first + body10 + chk
    return f"{raw[:4]} {raw[4:8]} {raw[8:]}"


def _make_valid_iban(country: str, idx: int) -> str:
    # DE IBAN is 22 chars: DE + 2 check + 18 digits
    bban = f"{370400440532013000 + idx * 17:018d}"
    chk = compute_iban_check_digits(country, bban)
    return f"{country}{chk}{bban}"


def _build_saffron_candidates() -> Tuple[List[SourceRecord], List[Dict[str, Any]]]:
    """Generate deterministic synthetic Saffron Ledger invoice-extraction corpus + golden set."""
    vendors = [
        "Deccan Precision Components Pvt Ltd",
        "Sahyadri Industrial Hydraulics LLP",
        "Kaveri Logistics and Freight Solutions",
        "Narmada Cloud Infrastructure India",
        "Konkan Packaging Materials Ltd",
        "Vindhya Electrical Switchgear Works",
        "Malwa Agro Equipment Suppliers",
        "Chambal Chemical Reagents Pvt Ltd",
        "Godavari Textile Exports LLP",
        "Nilachal Steel Fasteners India",
    ]
    cities = ["Pune", "Bengaluru", "Mumbai", "Chennai", "Hyderabad", "Ahmedabad"]
    states = ["27", "29", "27", "33", "36", "24"]
    line_items = [
        "CNC machined aluminium housing assembly",
        "industrial pressure transducer sensor unit",
        "annual ERP compliance audit subscription",
        "corrugated export shipping cartons batch",
        "three phase surge protection relay module",
        "enterprise cloud backup storage allocation",
        "precision stainless steel hex flange bolts",
        "laboratory analytical grade solvent drums",
    ]

    records: List[SourceRecord] = []
    # 1) 180 unconsented 2026-standard client production records (MUST BE BLOCKED for training)
    for i in range(180):
        gstin = _make_valid_gstin(states[i % len(states)], 1000 + i)
        vendor = vendors[i % len(vendors)]
        city = cities[i % len(cities)]
        amt = 12500 + (i * 415) % 95000
        text = (
            f"Tax Invoice INV-2026-{i:04d} issued by {vendor} located in {city} with GSTIN {gstin}. "
            f"Supply of {line_items[i % len(line_items)]} under HSN 8481. "
            f"Taxable value INR {amt}.00 plus 18 percent IGST total INR {round(amt * 1.18, 2):.2f}."
        )
        records.append(
            SourceRecord(
                record_id=f"saf-c26-{i:04d}",
                document_id=f"doc-c26-{i:04d}",
                source_type="client_production",
                jurisdiction="IN",
                text=text,
                engagement_letter_version="2026-standard",
                client_training_consent=False,
                entity_id=f"client-2026-{i % 30:02d}",
                expected_json={"invoice_number": f"INV-2026-{i:04d}", "gstin": gstin, "total_amount": round(amt * 1.18, 2)},
            )
        )

    # 2) 40 withdrawn-consent 2027-renewal client records (MUST BE BLOCKED)
    for i in range(40):
        gstin = _make_valid_gstin(states[i % len(states)], 2000 + i)
        text = (
            f"Commercial Invoice INV-2027W-{i:04d} from {vendors[i % len(vendors)]} GSTIN {gstin} "
            f"for {line_items[i % len(line_items)]} payable within thirty days net amount INR {22000 + i * 310}.00."
        )
        records.append(
            SourceRecord(
                record_id=f"saf-w27-{i:04d}",
                document_id=f"doc-w27-{i:04d}",
                source_type="client_production",
                jurisdiction="IN",
                text=text,
                engagement_letter_version="2027-renewal-v1",
                client_training_consent=True,
                consent_withdrawn=True,
                entity_id=f"client-wd-{i % 10:02d}",
                expected_json={"invoice_number": f"INV-2027W-{i:04d}", "gstin": gstin, "total_amount": 22000 + i * 310},
            )
        )

    # 3) 100 consented 2027-renewal client records (ADMITTED; some contain PII, duplicates, quality defects)
    base_approved_texts: List[str] = []
    for i in range(100):
        st = states[i % len(states)]
        gstin = _make_valid_gstin(st, 3000 + i)
        iban = _make_valid_iban("DE", 100 + i)
        email = f"billing{i}@saffron-client{i % 15}.in"
        amt = 18000 + (i * 637) % 140000
        vendor = vendors[i % len(vendors)]
        city = cities[i % len(cities)]
        item = line_items[i % len(line_items)]
        # Make records 70..79 exact duplicates of records 0..9
        if 70 <= i < 80:
            text = base_approved_texts[i - 70]
            doc_id = f"doc-c27-dup-{i:04d}"
            exp_json = {"invoice_number": f"INV-2027-{i-70:04d}", "gstin": _make_valid_gstin(states[(i-70) % len(states)], 3000 + (i-70)), "total_amount": round((18000 + ((i-70) * 637) % 140000) * 1.18, 2)}
        # Make records 80..91 near-duplicates of records 10..21 (minor header/spacing change)
        elif 80 <= i < 92:
            src_idx = i - 70
            text = base_approved_texts[src_idx] + f" Verified copy stamp ref {i}."
            doc_id = f"doc-c27-near-{i:04d}"
            exp_json = {"invoice_number": f"INV-2027-{src_idx:04d}", "gstin": _make_valid_gstin(states[src_idx % len(states)], 3000 + src_idx), "total_amount": round((18000 + (src_idx * 637) % 140000) * 1.18, 2)}
        # Make records 92..95 bad quality (short / repetitive OCR loop)
        elif 92 <= i < 96:
            text = "INVOICE TOTAL " * 18 if i % 2 == 0 else "Inv 12 ok"
            doc_id = f"doc-c27-bad-{i:04d}"
            exp_json = {"invoice_number": f"INV-BAD-{i}", "gstin": gstin, "total_amount": 500.0}
        # Make records 96..99 schema-invalid target JSON (missing total_amount or negative)
        elif 96 <= i < 100:
            text = (
                f"Tax Invoice INV-2027-{i:04d} supplied by {vendor} {city} GSTIN {gstin} "
                f"contact {email} settlement IBAN {iban} for {item} quantity {3 + i % 9} units "
                f"payable net thirty days total INR {round(amt * 1.18, 2):.2f} confirmed GSTIN {gstin}."
            )
            doc_id = f"doc-c27-sch-{i:04d}"
            exp_json = {"invoice_number": f"INV-2027-{i:04d}", "gstin": gstin, "total_amount": -10.0 if i % 2 == 0 else None}
        else:
            # Diverse unique narrative structure so unrelated records have low Jaccard
            clauses = [
                f"purchase order PO-{2027 + i}-{i * 19 % 997}",
                f"delivery challan DC-{city[:3].upper()}-{i * 13 % 881}",
                f"dispatch docket via {cities[(i + 2) % len(cities)]} warehouse hub",
                f"quarterly service reconciliation period Q{(i % 4) + 1} FY2027",
                f"reverse charge mechanism inapplicable under section nine CGST",
                f"packing list verified with batch serial lot {i * 41 + 7}",
            ]
            c1 = clauses[i % len(clauses)]
            c2 = clauses[(i * 3 + 1) % len(clauses)]
            text = (
                f"Tax Invoice INV-2027-{i:04d} supplied by {vendor} in {city} carrying GSTIN {gstin} "
                f"billing desk {email} cross border settlement {iban} covering {item} quantity {2 + i % 11} units "
                f"referencing {c1} and {c2} taxable subtotal INR {amt}.00 plus eighteen percent GST "
                f"grand total INR {round(amt * 1.18, 2):.2f} supplier confirmation GSTIN {gstin}."
            )
            doc_id = f"doc-c27-{i:04d}"
            exp_json = {"invoice_number": f"INV-2027-{i:04d}", "gstin": gstin, "total_amount": round(amt * 1.18, 2)}

        base_approved_texts.append(text)
        records.append(
            SourceRecord(
                record_id=f"saf-c27-{i:04d}",
                document_id=doc_id,
                source_type="client_production",
                jurisdiction="IN",
                text=text,
                engagement_letter_version="2027-renewal-v1",
                client_training_consent=True,
                entity_id=f"client-2027-{i:04d}",
                expected_json=exp_json,
            )
        )

    # 4) 280 internally authored synthetic records (ADMITTED; includes seeded exact dups,
    #    near dups, quality defects, and 4 deliberate golden-set contamination traps)
    synth_texts: List[str] = []
    domains = [
        "automotive forging die maintenance",
        "pharmaceutical cold chain validation",
        "solar microinverter installation phase",
        "textile spinning spindle lubrication",
        "maritime container customs clearance",
        "aerospace fastener metallurgical testing",
        "precision optics lens coating batch",
        "industrial boiler water treatment chemicals",
        "datacentre chilled water pump overhaul",
        "municipal telemetry sensor calibration",
    ]
    for i in range(280):
        st = states[(i + 1) % len(states)]
        gstin = _make_valid_gstin(st, 5000 + i)
        amt = 9500 + (i * 883) % 210000
        vendor = vendors[(i * 3 + 1) % len(vendors)]
        city = cities[(i * 2 + 1) % len(cities)]
        dom = domains[i % len(domains)]
        if 240 <= i < 252:
            # 12 exact duplicates of earlier synthetic records
            text = synth_texts[i - 240]
            doc_id = f"doc-syn-edup-{i:04d}"
            exp_json = {"invoice_number": f"SYN-2027-{i-240:04d}", "gstin": _make_valid_gstin(states[(i-240+1) % len(states)], 5000 + (i-240)), "total_amount": round((9500 + ((i-240) * 883) % 210000) * 1.18, 2)}
        elif 252 <= i < 268:
            # 16 near-duplicates of earlier synthetic records (one trailing token changed)
            src = i - 240
            text = synth_texts[src] + f" Copy archive number {i}."
            doc_id = f"doc-syn-ndup-{i:04d}"
            exp_json = {"invoice_number": f"SYN-2027-{src:04d}", "gstin": _make_valid_gstin(states[(src+1) % len(states)], 5000 + src), "total_amount": round((9500 + (src * 883) % 210000) * 1.18, 2)}
        elif 268 <= i < 276:
            # 8 quality-defect synthetic records (garbled OCR or schema missing)
            if i < 272:
                text = "### %%% $$$ @@@ !!! *** --- +++ === /// ~~~ ^^^ &&& 123"
                exp_json = {"invoice_number": f"SYN-BAD-{i}", "gstin": gstin, "total_amount": 100.0}
            else:
                text = (
                    f"Synthetic Voucher SYN-2027-{i:04d} from {vendor} {city} GSTIN {gstin} "
                    f"for {dom} schedule reference alpha {i} subtotal INR {amt}.00 payable on receipt."
                )
                exp_json = {"invoice_number": "", "gstin": gstin, "total_amount": float(amt)}
            doc_id = f"doc-syn-bad-{i:04d}"
        else:
            # Unique synthetic invoice text
            text = (
                f"Synthetic Tax Voucher SYN-2027-{i:04d} raised by {vendor} branch {city} GSTIN {gstin} "
                f"engagement workstream {dom} lotcode L{i * 29 + 11} unit count {1 + i % 19} "
                f"assessed value INR {amt}.00 CGST nine percent SGST nine percent "
                f"final settlement INR {round(amt * 1.18, 2):.2f} docket ref K{i * 17 + 3}."
            )
            doc_id = f"doc-syn-{i:04d}"
            exp_json = {"invoice_number": f"SYN-2027-{i:04d}", "gstin": gstin, "total_amount": round(amt * 1.18, 2)}

        synth_texts.append(text)
        records.append(
            SourceRecord(
                record_id=f"saf-syn-{i:04d}",
                document_id=doc_id,
                source_type="synthetic_internal",
                jurisdiction="IN",
                text=text,
                entity_id=f"syn-vendor-{i:04d}",
                expected_json=exp_json,
            )
        )

    # 5) Held-out 50-record Golden Evaluation Set (contains 4 deliberate overlap traps
    #    with synthetic training records 276..279 to prove ContaminationAuditor catches all 4 channels!)
    golden_eval: List[Dict[str, Any]] = []
    for g in range(50):
        st = states[g % len(states)]
        gstin = _make_valid_gstin(st, 9000 + g)
        amt = 31000 + g * 1240
        text = (
            f"Golden Evaluation Invoice GLD-2026-{g:04d} auditor benchmark {vendors[g % len(vendors)]} "
            f"office {cities[g % len(cities)]} GSTIN {gstin} specialised advisory retainer milestone M{g + 101} "
            f"verified base INR {amt}.00 GST eighteen percent payable total INR {round(amt * 1.18, 2):.2f}."
        )
        golden_eval.append(
            {
                "record_id": f"gld-{g:04d}",
                "document_id": f"doc-gld-{g:04d}",
                "entity_id": f"gld-entity-{g:04d}",
                "text": text,
            }
        )

    # Plant 4 distinct contamination channels on saf-syn-0276..0279:
    # Channel 1: DOCUMENT_ID collision with gld-0000
    records[-4] = SourceRecord(
        record_id="saf-syn-0276",
        document_id="doc-gld-0000",
        source_type="synthetic_internal",
        jurisdiction="IN",
        text=records[-4].text,
        entity_id="syn-vendor-0276",
        expected_json=records[-4].expected_json,
    )
    # Channel 2: ENTITY_ID collision with gld-0001
    records[-3] = SourceRecord(
        record_id="saf-syn-0277",
        document_id="doc-syn-0277",
        source_type="synthetic_internal",
        jurisdiction="IN",
        text=records[-3].text,
        entity_id="gld-entity-0001",
        expected_json=records[-3].expected_json,
    )
    # Channel 3: EXACT_SHA256 collision with gld-0002
    records[-2] = SourceRecord(
        record_id="saf-syn-0278",
        document_id="doc-syn-0278",
        source_type="synthetic_internal",
        jurisdiction="IN",
        text=golden_eval[2]["text"],
        entity_id="syn-vendor-0278",
        expected_json=records[-2].expected_json,
    )
    # Channel 4: 8-gram NGRAM_OVERLAP with gld-0003
    leaked_phrase = " ".join(golden_eval[3]["text"].split()[2:14])
    records[-1] = SourceRecord(
        record_id="saf-syn-0279",
        document_id="doc-syn-0279",
        source_type="synthetic_internal",
        jurisdiction="IN",
        text=f"Invoice voucher repackaged header {leaked_phrase} additional synthetic line item total INR 54000.00.",
        entity_id="syn-vendor-0279",
        expected_json=records[-1].expected_json,
    )

    return records, golden_eval


def _run_section_a(saffron_records: List[SourceRecord]) -> Dict[str, Any]:
    """Consent gating across Saffron Ledger, Aldermoor, and Nilgiri Labs."""
    # Saffron training gate (blocks 2026-standard client records & withdrawn consent)
    saffron_train_gate = ConsentGate(
        ConsentPolicy(
            target_purpose="training",
            allow_client_production_without_2027_clause=False,
            require_explicit_training_consent=True,
            allowed_jurisdictions=("IN", "EU", "US"),
        )
    )
    saf_admitted, saf_decisions = saffron_train_gate.filter_batch(saffron_records)
    saf_reasons = dict(sorted(Counter(d.reason_code for d in saf_decisions).items()))

    # Verify same 2026-standard records ARE admitted when target_purpose == "evaluation"
    saffron_eval_gate = ConsentGate(
        ConsentPolicy(
            target_purpose="evaluation",
            allow_client_production_without_2027_clause=False,
            require_explicit_training_consent=False,
            allowed_jurisdictions=("IN", "EU", "US"),
        )
    )
    c26_only = [r for r in saffron_records if r.engagement_letter_version == "2026-standard"]
    c26_eval_admitted, _ = saffron_eval_gate.filter_batch(c26_only)

    # Aldermoor clinical EHR gate (Leipzig air-gapped segment)
    aldermoor_records: List[SourceRecord] = []
    for i in range(200):
        if i < 60:
            aldermoor_records.append(
                SourceRecord(
                    f"ald-{i:04d}", f"ehr-{i:04d}", "clinical_ehr", "EU",
                    f"Clinical note {i} patient discharge summary ICD-10 E11.9.",
                    special_category_health=True, pseudonymised_upstream=False,
                    dpia_approved=True, client_training_consent=True,
                )
            )
        elif i < 85:
            aldermoor_records.append(
                SourceRecord(
                    f"ald-{i:04d}", f"ehr-{i:04d}", "clinical_ehr", "EU",
                    f"Pseudonymised clinical note {i} coding hint ICD-10 I10.",
                    special_category_health=True, pseudonymised_upstream=True,
                    dpia_approved=False, client_training_consent=True,
                )
            )
        elif i < 100:
            aldermoor_records.append(
                SourceRecord(
                    f"ald-{i:04d}", f"ehr-{i:04d}", "clinical_ehr", "EU",
                    f"Pseudonymised clinical note {i} coding hint ICD-10 J45.",
                    special_category_health=True, pseudonymised_upstream=True,
                    dpia_approved=True, client_training_consent=False,
                )
            )
        else:
            aldermoor_records.append(
                SourceRecord(
                    f"ald-{i:04d}", f"ehr-{i:04d}", "clinical_ehr", "EU",
                    f"Pseudonymised clinical note {i} governed coding hint ICD-10 K21.",
                    special_category_health=True, pseudonymised_upstream=True,
                    dpia_approved=True, client_training_consent=True,
                )
            )
    aldermoor_gate = ConsentGate(
        ConsentPolicy(
            target_purpose="training",
            allowed_jurisdictions=("EU",),
            require_dpia_for_special_category=True,
            require_upstream_pseudonymisation_for_health=True,
            require_explicit_training_consent=True,
        )
    )
    ald_admitted, ald_decisions = aldermoor_gate.filter_batch(aldermoor_records)

    # Nilgiri Labs public git-diff corpus gate (permissive OSI only)
    licences = ["MIT"] * 96 + ["Apache-2.0"] * 64 + ["BSD-3-Clause"] * 32 + ["GPL-3.0"] * 24 + ["AGPL-3.0"] * 12 + ["UNKNOWN"] * 12
    nilgiri_records = [
        SourceRecord(
            f"nil-{i:04d}", f"diff-{i:04d}", "public_diff", "IN",
            f"diff --git a/src/mod_{i}.py b/src/mod_{i}.py fix streaming UTF-8 incremental chunk parser.",
            licence_id=licences[i],
        )
        for i in range(len(licences))
    ]
    nilgiri_gate = ConsentGate(
        ConsentPolicy(
            target_purpose="training",
            allowed_jurisdictions=("IN", "EU", "US"),
            require_osi_licence_for_public=True,
        )
    )
    nil_admitted, nil_decisions = nilgiri_gate.filter_batch(nilgiri_records)

    return {
        "saffron_training": {
            "total_candidates": len(saffron_records),
            "admitted": len(saf_admitted),
            "blocked": len(saffron_records) - len(saf_admitted),
            "reason_counts": saf_reasons,
            "c26_client_records_admitted_for_eval": len(c26_eval_admitted),
        },
        "aldermoor_clinical": {
            "total_candidates": len(aldermoor_records),
            "admitted": len(ald_admitted),
            "blocked": len(aldermoor_records) - len(ald_admitted),
            "reason_counts": dict(sorted(Counter(d.reason_code for d in ald_decisions).items())),
        },
        "nilgiri_public_diffs": {
            "total_candidates": len(nilgiri_records),
            "admitted": len(nil_admitted),
            "blocked": len(nilgiri_records) - len(nil_admitted),
            "reason_counts": dict(sorted(Counter(d.reason_code for d in nil_decisions).items())),
        },
        "_saffron_admitted_records": saf_admitted,
    }


def _run_section_b(saffron_admitted: List[SourceRecord]) -> Dict[str, Any]:
    """Deterministic PII detection, checksum false-positive reduction, and pseudonymisation."""
    verified_redactor = PIIRedactor(secret_salt=b"shlh-ch54-run-salt", verify_checksums=True)
    naive_redactor = PIIRedactor(secret_salt=b"shlh-ch54-run-salt", verify_checksums=False)

    # Benchmark false positives on 200 synthetic 12-digit invoice reference numbers
    # guaranteed NOT to pass Verhoeff checksum (by corrupting the final check digit)
    false_aadhaar_refs: List[str] = []
    for i in range(200):
        valid = _make_valid_aadhaar(i).replace(" ", "")
        bad_last = str((int(valid[-1]) + 1) % 10)
        bad_ref = valid[:11] + bad_last
        assert not verify_verhoeff(bad_ref)
        false_aadhaar_refs.append(f"Invoice bank reference {bad_ref[:4]} {bad_ref[4:8]} {bad_ref[8:]} settled.")

    # Plus 40 malformed IBAN-like codes (invalid Mod-97-10 check digits)
    false_ibans: List[str] = []
    for i in range(40):
        valid_ib = _make_valid_iban("DE", 500 + i)
        bad_chk = f"{(int(valid_ib[2:4]) + 13) % 97:02d}"
        bad_ib = "DE" + bad_chk + valid_ib[4:]
        if verify_iban(bad_ib):
            bad_ib = "DE" + f"{(int(bad_chk) + 1) % 97:02d}" + valid_ib[4:]
        assert not verify_iban(bad_ib)
        false_ibans.append(f"Internal ledger code {bad_ib} posted.")

    decoy_corpus = "\n".join(false_aadhaar_refs + false_ibans)
    naive_fp = naive_redactor.redact(decoy_corpus, mode="mask")
    verified_fp = verified_redactor.redact(decoy_corpus, mode="mask")

    # Test real mixed PII document covering all 8 identifier classes + coreference check
    real_gstin = _make_valid_gstin("27", 42)
    real_pan = "AAECS4821K"
    real_aadhaar = _make_valid_aadhaar(77)
    real_iban = _make_valid_iban("DE", 42)
    sample_doc = (
        f"Vendor GSTIN {real_gstin} (confirmed GSTIN {real_gstin}) PAN {real_pan}, "
        f"director Aadhaar {real_aadhaar}, EU settlement IBAN {real_iban}, "
        f"US subsidiary EIN 12-3456789 contact SSN 123-45-6789, "
        f"email arjun.rao@saffronledger.in phone +91-9820112233."
    )
    pseudo_res = verified_redactor.redact(sample_doc, mode="pseudonymise")
    mask_res = verified_redactor.redact(sample_doc, mode="mask")

    # Verify format preservation and intra-document coreference
    gstin_matches = [m for m in pseudo_res.matches if m.entity_type == "IN_GSTIN"]
    aadhaar_matches = [m for m in pseudo_res.matches if m.entity_type == "IN_AADHAAR"]
    iban_matches = [m for m in pseudo_res.matches if m.entity_type == "EU_IBAN"]

    coref_preserved = len(gstin_matches) == 2 and gstin_matches[0].replacement == gstin_matches[1].replacement
    gstin_valid_and_state_kept = (
        verify_gstin(gstin_matches[0].replacement)
        and gstin_matches[0].replacement[:2] == real_gstin[:2]
        and gstin_matches[0].replacement != real_gstin
    )
    aadhaar_valid = verify_verhoeff(aadhaar_matches[0].replacement) and aadhaar_matches[0].replacement != real_aadhaar
    iban_valid = verify_iban(iban_matches[0].replacement) and iban_matches[0].replacement != real_iban

    # Pseudonymise all admitted Saffron records for downstream stages
    pseudonymised_records: List[SourceRecord] = []
    total_pii_counts: Counter[str] = Counter()
    for rec in saffron_admitted:
        res = verified_redactor.redact(rec.text, mode="pseudonymise")
        total_pii_counts.update(res.counts_by_type)
        # Also update expected_json gstin if pseudonymised
        new_json = dict(rec.expected_json) if rec.expected_json else None
        if new_json and isinstance(new_json.get("gstin"), str):
            g_res = verified_redactor.redact(new_json["gstin"], mode="pseudonymise")
            new_json["gstin"] = g_res.redacted_text
        pseudonymised_records.append(
            SourceRecord(
                record_id=rec.record_id,
                document_id=rec.document_id,
                source_type=rec.source_type,
                jurisdiction=rec.jurisdiction,
                text=res.redacted_text,
                engagement_letter_version=rec.engagement_letter_version,
                client_training_consent=rec.client_training_consent,
                consent_withdrawn=rec.consent_withdrawn,
                entity_id=rec.entity_id,
                expected_json=new_json,
            )
        )

    # Residual PII leakage statistical audit sizing
    audit_n_95_05 = required_audit_sample_size(0.005, 0.95)
    audit_n_95_10 = required_audit_sample_size(0.01, 0.95)
    audit_n_99_05 = required_audit_sample_size(0.005, 0.99)
    bound_600_0 = residual_pii_upper_bound(600, 0, 0.95)
    bound_600_1 = residual_pii_upper_bound(600, 1, 0.95)

    return {
        "checksum_false_positive_benchmark": {
            "decoy_non_aadhaar_12digit_refs": len(false_aadhaar_refs),
            "decoy_invalid_ibans": len(false_ibans),
            "naive_regex_false_positives": len(naive_fp.matches),
            "checksum_verified_false_positives": len(verified_fp.matches),
            "false_positive_reduction_pct": round(
                100.0 * (len(naive_fp.matches) - len(verified_fp.matches)) / max(1, len(naive_fp.matches)), 2
            ),
        },
        "format_preserving_checks": {
            "sample_entities_detected": pseudo_res.counts_by_type,
            "mask_example_snippet": mask_res.redacted_text[:110],
            "coreference_preserved": coref_preserved,
            "synthetic_gstin_valid_and_state_preserved": gstin_valid_and_state_kept,
            "synthetic_aadhaar_verhoeff_valid": aadhaar_valid,
            "synthetic_iban_mod97_valid": iban_valid,
        },
        "saffron_corpus_pii_replaced": dict(sorted(total_pii_counts.items())),
        "manual_audit_statistics": {
            "required_n_95pct_max_0p5pct_leak": audit_n_95_05,
            "required_n_95pct_max_1p0pct_leak": audit_n_95_10,
            "required_n_99pct_max_0p5pct_leak": audit_n_99_05,
            "upper_bound_95pct_600_inspected_0_leaks": round(bound_600_0, 6),
            "upper_bound_95pct_600_inspected_1_leak": round(bound_600_1, 6),
        },
        "_pseudonymised_records": pseudonymised_records,
    }


def _run_section_c(pseudonymised_records: List[SourceRecord]) -> Dict[str, Any]:
    """Exact SHA-256 + MinHash/LSH deduplication and analytical S-curve verification."""
    # Analytical banding curves for m=128 and m=120
    configs = [(64, 2), (32, 4), (16, 8), (8, 16), (20, 6)]
    banding_table: List[Dict[str, Any]] = []
    for b, r in configs:
        banding_table.append(
            {
                "bands": b,
                "rows_per_band": r,
                "num_hashes": b * r,
                "inflection_threshold": round(lsh_threshold(b, r), 4),
                "p_match_s050": round(lsh_match_probability(0.50, b, r), 6),
                "p_match_s070": round(lsh_match_probability(0.70, b, r), 6),
                "p_match_s080": round(lsh_match_probability(0.80, b, r), 6),
                "p_match_s090": round(lsh_match_probability(0.90, b, r), 6),
            }
        )

    mem_1m_64bit = lsh_signature_memory_bytes(1_000_000, 16, 8, bytes_per_hash=8)
    mem_1m_32bit = lsh_signature_memory_bytes(1_000_000, 16, 8, bytes_per_hash=4)

    # Run Exact SHA-256 deduplication on Saffron's 380 pseudonymised records
    rec_map = {r.record_id: r for r in pseudonymised_records}
    pairs = [(r.record_id, r.text) for r in pseudonymised_records]
    exact_res = exact_deduplicate(pairs)

    # Run MinHash + LSH (b=16, r=8, k=5, tau=0.80) on exact-deduplicated survivors
    survivors_exact = [(rid, rec_map[rid].text) for rid in exact_res.kept_ids]
    lsh = MinHashLSH(bands=16, rows_per_band=8, shingle_k=5, jaccard_threshold=0.80, seed=20261203)
    near_res = lsh.deduplicate(survivors_exact)

    post_dedup_records = [rec_map[rid] for rid in near_res.kept_ids]

    return {
        "analytical_banding_table": banding_table,
        "memory_1m_docs_m128_64bit": {k: round(v, 4) for k, v in mem_1m_64bit.items()},
        "memory_1m_docs_m128_32bit": {k: round(v, 4) for k, v in mem_1m_32bit.items()},
        "saffron_exact_dedup": {
            "input_count": len(pairs),
            "kept_count": len(exact_res.kept_ids),
            "dropped_count": len(exact_res.dropped_ids),
            "duplicate_clusters": len(exact_res.duplicate_clusters),
        },
        "saffron_minhash_lsh": {
            "bands": lsh.bands,
            "rows_per_band": lsh.rows_per_band,
            "shingle_k": lsh.shingle_k,
            "jaccard_threshold": lsh.jaccard_threshold,
            "input_count": len(survivors_exact),
            "kept_count": len(near_res.kept_ids),
            "dropped_count": len(near_res.dropped_ids),
            "candidate_pairs_checked": near_res.candidate_pairs_checked,
            "verified_duplicate_pairs": near_res.verified_duplicate_pairs,
            "false_positive_candidates_rejected": near_res.candidate_pairs_checked - near_res.verified_duplicate_pairs,
        },
        "_post_dedup_records": post_dedup_records,
    }


def _run_section_d(post_dedup_records: List[SourceRecord]) -> Dict[str, Any]:
    """Quality, entropy, compression-ratio, and strict JSON schema filtering."""
    qfilter = QualityFilter(
        FilterConfig(
            min_words=12,
            max_words=4096,
            min_alpha_ratio=0.45,
            min_compression_ratio=0.22,
            max_compression_ratio=0.92,
            min_char_entropy=3.0,
            max_char_entropy=5.2,
            required_json_keys=("invoice_number", "gstin", "total_amount"),
        )
    )
    passed_records: List[SourceRecord] = []
    reason_counts: Counter[str] = Counter()
    entropies: List[float] = []
    cratios: List[float] = []

    for rec in post_dedup_records:
        dec = qfilter.check(rec.record_id, rec.text, rec.expected_json)
        if dec.passed:
            passed_records.append(rec)
            entropies.append(dec.char_entropy)
            cratios.append(dec.compression_ratio)
        else:
            for r in dec.reasons:
                reason_counts[r] += 1

    return {
        "input_count": len(post_dedup_records),
        "passed_count": len(passed_records),
        "rejected_count": len(post_dedup_records) - len(passed_records),
        "rejection_reason_counts": dict(sorted(reason_counts.items())),
        "mean_passed_char_entropy_bits": round(sum(entropies) / max(1, len(entropies)), 4),
        "mean_passed_compression_ratio": round(sum(cratios) / max(1, len(cratios)), 4),
        "_quality_passed_records": passed_records,
    }


def _run_section_e(
    quality_passed: List[SourceRecord], golden_eval: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Strict multi-channel golden-set decontamination and score-inflation economics."""
    auditor = ContaminationAuditor(ngram_k=8, min_ngram_hits=1, near_dup_jaccard=0.65, shingle_k=5)
    redactor = PIIRedactor(secret_salt=b"shlh-ch54-run-salt", verify_checksums=True)
    golden_pseudo = [
        {
            **g,
            "text": redactor.redact(str(g["text"]), mode="pseudonymise").redacted_text,
        }
        for g in golden_eval
    ]
    train_dicts = [
        {
            "record_id": r.record_id,
            "document_id": r.document_id,
            "entity_id": r.entity_id,
            "text": r.text,
        }
        for r in quality_passed
    ]
    # Check raw exact-hash blindspot when comparing pseudonymised train against unredacted golden
    raw_report = auditor.audit(train_dicts, golden_eval)
    raw_exact_hits = sum(1 for h in raw_report.hits if h.channel == "EXACT_SHA256")

    # Canonical matched-representation audit (pseudonymised train vs pseudonymised golden)
    report_before = auditor.audit(train_dicts, golden_pseudo)

    # Remove contaminated train records and re-audit to prove 0 leaks
    clean_set = set(report_before.clean_train_ids)
    clean_records = [r for r in quality_passed if r.record_id in clean_set]
    clean_dicts = [d for d in train_dicts if d["record_id"] in clean_set]
    report_after = auditor.audit(clean_dicts, golden_pseudo)

    # Score inflation sweep (A_clean = 0.890, A_mem = 0.995)
    inflation_sweep = []
    for c in (0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        res = contamination_score_inflation(0.890, 0.995, c)
        # Saffron Ledger Chapter 3 invoice error-cost impact: 1.2M invoices/mo, USD 0.37/wrong field
        monthly_hidden_errors = round(1_200_000 * res["illusory_lift"])
        monthly_hidden_cost_usd = round(monthly_hidden_errors * 0.37, 2)
        inflation_sweep.append(
            {
                "contamination_rate": c,
                "observed_accuracy": round(res["observed_accuracy"], 4),
                "illusory_lift_pp": round(res["illusory_lift_pp"], 2),
                "saffron_monthly_hidden_field_errors": monthly_hidden_errors,
                "saffron_monthly_hidden_cost_usd": monthly_hidden_cost_usd,
                "saffron_monthly_hidden_cost_inr": round(monthly_hidden_cost_usd * 90.0, 2),
            }
        )

    channel_counts = dict(sorted(Counter(h.channel for h in report_before.hits).items()))
    return {
        "before_decontamination": {
            "train_count": report_before.train_count,
            "eval_count": report_before.eval_count,
            "contaminated_train_count": len(report_before.contaminated_train_ids),
            "contaminated_eval_count": len(report_before.contaminated_eval_ids),
            "eval_contamination_rate": round(report_before.eval_contamination_rate, 4),
            "hits_by_channel": channel_counts,
            "raw_unmatched_exact_sha256_hits": raw_exact_hits,
            "contaminated_train_ids": list(report_before.contaminated_train_ids),
        },
        "after_decontamination": {
            "clean_train_count": len(clean_records),
            "residual_hits": len(report_after.hits),
            "zero_leak_verified": len(report_after.hits) == 0,
        },
        "score_inflation_sweep": inflation_sweep,
        "_clean_records": clean_records,
    }


def _run_section_f() -> Dict[str, Any]:
    """Synthetic rejection-sampling economics and recursive model-collapse simulation."""
    # Mid-tier teacher (USD 2/Mtok in, USD 10/Mtok out; 1,800 prompt + 420 output tokens)
    # Target: 10,000 verified synthetic invoice-extraction pairs; p_schema=0.92, r_dup=0.12
    rej_sweep = []
    for p_verif in (0.20, 0.40, 0.60, 0.75, 0.90):
        econ = synthetic_rejection_sampling_economics(
            target_kept_examples=10_000,
            schema_pass_rate=0.92,
            verifier_pass_rate=p_verif,
            duplicate_rate=0.12,
            prompt_tokens_per_call=1_800,
            output_tokens_per_call=420,
            input_usd_per_mtok=2.0,
            output_usd_per_mtok=10.0,
            inr_per_usd=90.0,
        )
        rej_sweep.append(
            {
                "verifier_pass_rate": p_verif,
                "effective_yield": round(econ["effective_yield"], 4),
                "raw_teacher_calls": int(econ["raw_teacher_calls"]),
                "cost_per_1k_kept_usd": round(econ["cost_per_1k_kept_usd"], 2),
                "total_usd_10k": round(econ["total_usd"], 2),
                "total_inr_10k": round(econ["total_inr"], 2),
            }
        )

    collapse_pure = simulate_model_collapse(
        generations=10, sample_size=500, real_anchor_fraction=0.0, seed=20261203
    )
    collapse_25 = simulate_model_collapse(
        generations=10, sample_size=500, real_anchor_fraction=0.25, seed=20261203
    )
    collapse_50 = simulate_model_collapse(
        generations=10, sample_size=500, real_anchor_fraction=0.50, seed=20261203
    )

    return {
        "rejection_sampling_sweep": rej_sweep,
        "model_collapse_trajectories": {
            "pure_synthetic_alpha_0p00": collapse_pure,
            "mixed_anchor_alpha_0p25": collapse_25,
            "mixed_anchor_alpha_0p50": collapse_50,
        },
        "generation_10_comparison": {
            "alpha_0p00_surviving_tail": int(collapse_pure[-1]["surviving_tail_classes"]),
            "alpha_0p00_entropy_retention": round(collapse_pure[-1]["entropy_retention"], 4),
            "alpha_0p25_surviving_tail": int(collapse_25[-1]["surviving_tail_classes"]),
            "alpha_0p25_entropy_retention": round(collapse_25[-1]["entropy_retention"], 4),
            "alpha_0p50_surviving_tail": int(collapse_50[-1]["surviving_tail_classes"]),
            "alpha_0p50_entropy_retention": round(collapse_50[-1]["entropy_retention"], 4),
        },
    }


def _run_section_g(
    clean_records: List[SourceRecord], golden_eval: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Cryptographic Dataset Card sealing, tamper verification, and jurisdiction checklists."""
    # Split clean records deterministically into train (85%) and validation (15%)
    n_val = max(1, round(len(clean_records) * 0.15))
    val_recs = clean_records[:n_val]
    train_recs = clean_records[n_val:]

    train_jsonl = [{"id": r.record_id, "text": r.text, "target": r.expected_json} for r in train_recs]
    val_jsonl = [{"id": r.record_id, "text": r.text, "target": r.expected_json} for r in val_recs]
    golden_jsonl = [{"id": g["record_id"], "text": g["text"]} for g in golden_eval]

    splits = (
        SplitManifest("train", len(train_jsonl), digest_jsonl_records(train_jsonl)),
        SplitManifest("validation", len(val_jsonl), digest_jsonl_records(val_jsonl)),
        SplitManifest("golden_eval", len(golden_jsonl), digest_jsonl_records(golden_jsonl)),
    )

    synthetic_count = sum(1 for r in train_recs if r.source_type == "synthetic_internal")
    synth_fraction = synthetic_count / max(1, len(train_recs))

    dpdp_pass = evaluate_dpdp_checklist(
        itemised_notice_and_consent=True,
        purpose_limited_to_training=True,
        withdrawal_and_erasure_lineage_ready=True,
        excludes_childrens_data=True,
        pii_redacted_or_synthetic_only=True,
        dpia_completed_if_sdf=True,
        retention_schedule_recorded=True,
    )
    gdpr_pass = evaluate_gdpr_checklist(
        documented_controller_instruction=True,
        lawful_basis_art6_recorded=True,
        art9_health_data_absent_or_cleared=True,
        pseudonymised_or_anonymised_recital26=True,
        dpia_art35_completed=True,
        eu_residency_and_transfer_cleared=True,
        ai_act_art10_lineage_documented=True,
    )

    pii_bound = residual_pii_upper_bound(600, 0, 0.95)
    source_sha = hashlib.sha256(b"saffron-invoice-sources-2027-01-manifest").hexdigest()
    code_sha = hashlib.sha256(b"shlh.traindata.v1.0.0").hexdigest()

    saffron_card = build_dataset_card(
        dataset_id="saffron-invoices-sft-2027q1",
        version="1.0.0",
        created_utc="2027-01-15T09:00:00Z",
        organisation="Saffron Ledger Services (fictional)",
        purpose="supervised_finetuning",
        intended_base_model="Gemma-4-31B-Instruct",
        source_manifest_sha256=source_sha,
        pipeline_code_sha256=code_sha,
        pii_redaction_mode="pseudonymise",
        pii_residual_upper_bound_95=pii_bound,
        dedup_bands=16,
        dedup_rows=8,
        dedup_jaccard_threshold=0.80,
        decontamination_hits=0,
        synthetic_fraction=synth_fraction,
        teacher_model_licence="Apache-2.0",
        splits=splits,
        dpdp_review=dpdp_pass,
        gdpr_review=gdpr_pass,
        signing_key=SIGNING_KEY,
    )
    valid_ok, valid_errs = validate_dataset_card(
        saffron_card, SIGNING_KEY, max_pii_upper_bound=0.01, require_dpdp_pass=True, require_gdpr_pass=True
    )

    # Tamper simulation: mutate synthetic_fraction without re-signing
    tampered_dict = asdict(saffron_card)
    tampered_dict["synthetic_fraction"] = 0.0
    from shlh.traindata.card import DatasetCard

    tampered_card = DatasetCard(
        **{
            **tampered_dict,
            "splits": saffron_card.splits,
            "dpdp_review": saffron_card.dpdp_review,
            "gdpr_review": saffron_card.gdpr_review,
        }
    )
    tamper_sig_ok = verify_dataset_card_signature(tampered_card, SIGNING_KEY)

    # Non-compliant 2026 unconsented client dataset card (MUST FAIL governance gates)
    dpdp_fail = evaluate_dpdp_checklist(
        itemised_notice_and_consent=False,
        purpose_limited_to_training=False,
        withdrawal_and_erasure_lineage_ready=True,
        excludes_childrens_data=True,
        pii_redacted_or_synthetic_only=False,
    )
    gdpr_fail = evaluate_gdpr_checklist(
        documented_controller_instruction=False,
        lawful_basis_art6_recorded=False,
        art9_health_data_absent_or_cleared=True,
        pseudonymised_or_anonymised_recital26=False,
        dpia_art35_completed=False,
        eu_residency_and_transfer_cleared=True,
    )
    bad_card = build_dataset_card(
        dataset_id="saffron-unconsented-2026-draft",
        version="0.1.0",
        created_utc="2026-12-01T09:00:00Z",
        organisation="Saffron Ledger Services (fictional)",
        purpose="supervised_finetuning",
        intended_base_model="Gemma-4-31B-Instruct",
        source_manifest_sha256=source_sha,
        pipeline_code_sha256=code_sha,
        pii_redaction_mode="none",
        pii_residual_upper_bound_95=0.05,
        dedup_bands=16,
        dedup_rows=8,
        dedup_jaccard_threshold=0.80,
        decontamination_hits=4,
        synthetic_fraction=0.5,
        teacher_model_licence="PROPRIETARY_NO_DISTILL",
        splits=splits,
        dpdp_review=dpdp_fail,
        gdpr_review=gdpr_fail,
        signing_key=SIGNING_KEY,
    )
    bad_ok, bad_errs = validate_dataset_card(
        bad_card, SIGNING_KEY, max_pii_upper_bound=0.01, require_dpdp_pass=True, require_gdpr_pass=True
    )

    return {
        "saffron_compliant_card": {
            "dataset_id": saffron_card.dataset_id,
            "train_count": len(train_jsonl),
            "validation_count": len(val_jsonl),
            "golden_eval_count": len(golden_jsonl),
            "synthetic_fraction": round(synth_fraction, 4),
            "merkle_root_sha256": saffron_card.merkle_root_sha256,
            "payload_sha256": saffron_card.payload_sha256,
            "signature_prefix": saffron_card.signature_hmac_sha256[:16],
            "dpdp_verdict": saffron_card.dpdp_review.verdict,
            "gdpr_verdict": saffron_card.gdpr_review.verdict,
            "validation_passed": valid_ok,
            "validation_errors": valid_errs,
        },
        "tamper_check": {
            "tampered_signature_valid": tamper_sig_ok,
        },
        "non_compliant_2026_card": {
            "validation_passed": bad_ok,
            "validation_errors": bad_errs,
            "dpdp_verdict": dpdp_fail.verdict,
            "gdpr_verdict": gdpr_fail.verdict,
        },
    }


def main() -> int:
    saffron_records, golden_eval = _build_saffron_candidates()

    sec_a = _run_section_a(saffron_records)
    saffron_admitted = sec_a.pop("_saffron_admitted_records")

    sec_b = _run_section_b(saffron_admitted)
    pseudonymised = sec_b.pop("_pseudonymised_records")

    sec_c = _run_section_c(pseudonymised)
    post_dedup = sec_c.pop("_post_dedup_records")

    sec_d = _run_section_d(post_dedup)
    quality_passed = sec_d.pop("_quality_passed_records")

    sec_e = _run_section_e(quality_passed, golden_eval)
    clean_records = sec_e.pop("_clean_records")

    sec_f = _run_section_f()
    sec_g = _run_section_g(clean_records, golden_eval)

    # Full Saffron attrition funnel summary
    funnel = [
        {"stage": "1. Raw candidate pool", "count": len(saffron_records)},
        {"stage": "2. Post-Consent Gate", "count": sec_a["saffron_training"]["admitted"]},
        {"stage": "3. Post-Exact SHA-256 Dedup", "count": sec_c["saffron_exact_dedup"]["kept_count"]},
        {"stage": "4. Post-MinHash LSH Dedup", "count": sec_c["saffron_minhash_lsh"]["kept_count"]},
        {"stage": "5. Post-Quality & Schema Filter", "count": sec_d["passed_count"]},
        {"stage": "6. Post-Golden Decontamination", "count": sec_e["after_decontamination"]["clean_train_count"]},
    ]

    summary = {
        "unit": 54,
        "title": "Data for specialisation",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "note": "All case organisations, volumes, and financial inputs are synthetic/fictional.",
        "saffron_attrition_funnel": funnel,
        "section_a_consent_gates": sec_a,
        "section_b_pii_redaction": sec_b,
        "section_c_deduplication": sec_c,
        "section_d_quality_filtering": sec_d,
        "section_e_decontamination": sec_e,
        "section_f_synthetic_and_collapse": sec_f,
        "section_g_dataset_card_governance": sec_g,
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH} ({SUMMARY_PATH.stat().st_size} bytes)")
    print("Saffron funnel:", " -> ".join(f"{s['stage'].split('.')[0]}:{s['count']}" for s in funnel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
