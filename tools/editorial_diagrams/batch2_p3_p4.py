#!/usr/bin/env python3
"""Batch 2: 6 bespoke unique editorial SVG diagrams for Decision Trees, Schemas,
Specialisation Staircase (Ch 16), and Cryptographic Promotion Seal (Ch 16).
"""
from __future__ import annotations

from pathlib import Path
from svg_kit import (
    C, FONT_HEAD, FONT_MONO, FONT_SANS,
    chevron_stage, cylinder_store, diamond_gate, esc, firewall_barrier,
    hexagon_node, icon_lock, icon_shield, multiline_text, octagon_node,
    pill_badge, render_svg, ribbon_card, stamp_verdict, svg_open, svg_title,
)

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook/workspace")
FIGS = WS / "03-figures"


def make_fig03_1() -> str:
    """Ch 1 (U003) — Horizontal Orthogonal Diamond Decision-Tree Blueprint (Framework 2 Decision Ledger)."""
    w, h = 980, 380
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Framework 2: The Self-Host Decision Ledger as a Three-Gate Decision Flow",
                       "Gates first, then honest money and sample-size proof, then engineering judgement strictly inside the tie band"))

    # Start pill -> Layer 1 Hard Gates -> Diamond 1 -> Layer 2 Cost/g* -> Diamond 2 -> Layer 3 Tie Band -> Diamond 3 -> Verdict
    s.append(ribbon_card(20, 96, 152, 92, C["navy"], C["navy_l"], "Layer 1 · Hard Gates",
                         ["List all 6 modes", "Check residency, licence,", "modality, retention,", "review duty, capability"], title_size=9.5, body_size=8.1, line_h=12, top_stripe=True))
    s.append(f'<line x1="172" y1="142" x2="196" y2="142" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    # Diamond 1: Any hard gate failed?
    s.append(diamond_gate(256, 142, 58, 44, C["red_l"], C["red"]))
    s.append(multiline_text(256, 134, ["Any hard", "gate failed?"], size=8.8, bold_first=True, first_fill=C["red"], fill=C["red"], line_h=12))
    # YES branch down -> DROP
    s.append(f'<line x1="256" y1="186" x2="256" y2="274" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(284, 224, 34, 15, "YES", C["red"], "#FFFFFF", size=7.6))
    s.append(stamp_verdict(256, 308, 178, 52, "DROP OPTION", "No saving can buy back\na failed hard gate", C["red_l"], C["red"], C["red"]))

    # NO branch right -> Layer 2 Money + Sample size g*
    s.append(f'<line x1="314" y1="142" x2="352" y2="142" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(333, 126, 30, 15, "NO", C["sage"], "#FFFFFF", size=7.6))
    s.append(ribbon_card(356, 92, 166, 100, C["gold_d"], C["gold_l"], "Layer 2 · Full Cost & g*",
                         ["Price at 1x, 10x, 50x vol", "Run + people + exit res.", "Tolerable gap g* ->", "needed n >= 3 / g*"], title_size=9.5, body_size=8.2, line_h=12.4, top_stripe=True))
    s.append(f'<line x1="522" y1="142" x2="548" y2="142" stroke="{C["gold_d"]}" stroke-width="2.2" marker-end="url(#arr-gold)"/>')

    # Diamond 2: n within golden set?
    s.append(diamond_gate(612, 142, 62, 46, C["gold_l"], C["gold_d"]))
    s.append(multiline_text(612, 130, ["n within", "team's golden", "set budget?"], size=8.5, bold_first=True, first_fill=C["gold_d"], fill=C["gold_d"], line_h=11.5))
    # NO branch down -> DO NOT BANK SAVING
    s.append(f'<line x1="612" y1="188" x2="612" y2="274" stroke="{C["terra"]}" stroke-width="2.2" marker-end="url(#arr-terra)"/>')
    s.append(pill_badge(640, 224, 30, 15, "NO", C["terra"], "#FFFFFF", size=7.6))
    s.append(stamp_verdict(612, 308, 198, 52, "UNCONFIRMED SAVING", "Keep option visible,\nnever bank in CFO budget", C["terra_l"], C["terra"], C["terra"]))

    # YES branch right -> Layer 3 Tie Band & Unknown Gate Diamond -> Final ADR
    s.append(f'<line x1="674" y1="142" x2="710" y2="142" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(692, 126, 32, 15, "YES", C["sage"], "#FFFFFF", size=7.6))
    s.append(ribbon_card(714, 92, 244, 100, C["teal"], C["teal_l"], "Layer 3 · Tie-Band Judgement",
                         ["Band = max(USD 300, 10% of cheapest)", "Inside band only: all-pass beats", "unknown, then latency, control & exit", "Unknown gates -> Conditional shadow"], title_size=9.5, body_size=8.2, line_h=12.4, top_stripe=True))

    # Down to Final ADR Medallion
    s.append(f'<line x1="836" y1="192" x2="836" y2="274" stroke="{C["navy"]}" stroke-width="2.4" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(884, 224, 82, 15, "ALL PASSED", C["navy"], "#FFFFFF", size=7.4))
    s.append(stamp_verdict(836, 308, 224, 52, "SIGNED ADR + TRIGGER", "Record owner, test proof &\nquarterly revisit trigger", C["sage_l"], C["sage"], C["sage"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig06_1() -> str:
    """Ch 2 (U006) — Branching Legal-Gate Decision Tree (Model-as-a-Service Licence Test)."""
    w, h = 980, 380
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Model Licence Compatibility Tree: Permissive OSI vs MAU & Revenue-Gated Weights",
                       "Two custom licences share the middle of the tree and diverge at the ends: internal-use scope and commercial revenue/MAU caps"))

    # Top Root Diamond: OSI Permissive?
    s.append(diamond_gate(490, 106, 118, 36, C["navy_l"], C["navy"]))
    s.append(multiline_text(490, 101, ["1 · True OSI Licence?", "(Apache-2.0 / MIT)"], size=9.0, bold_first=True, first_fill=C["navy"], line_h=12.5))

    # Left branch: YES -> Permissive fast-pass
    s.append(f'<path d="M 372 106 L 148 106 L 148 176" fill="none" stroke="{C["sage"]}" stroke-width="2.4" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(262, 92, 42, 16, "YES", C["sage"], "#FFFFFF", size=8.0))
    s.append(stamp_verdict(148, 224, 232, 82, "CLEAR FOR INTERNAL & SaaS",
                           "Apache-2.0 / MIT (Qwen3, gpt-oss)\nNotice file only on redistribution;\nclears Aldermoor OSI-only gate", C["sage_l"], C["sage"], C["sage"]))

    # Right branch: NO -> Custom Open-Weight -> Diamond 2: Offering hosted MaaS / third-party inference?
    s.append(f'<path d="M 608 106 L 736 106 L 736 150" fill="none" stroke="{C["gold_d"]}" stroke-width="2.4" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(672, 92, 96, 16, "CUSTOM TERMS", C["gold_d"], "#FFFFFF", size=7.8))

    s.append(diamond_gate(736, 196, 134, 42, C["gold_l"], C["gold_d"]))
    s.append(multiline_text(736, 186, ["2 · Exposed as Hosted API", "or Commercial MaaS?"], size=8.8, bold_first=True, first_fill=C["gold_d"], line_h=12.5))

    # Branch 2a (Internal Only) -> Left-middle Diamond 3 (MAU / Revenue Threshold?)
    s.append(f'<path d="M 602 196 L 456 196 L 456 238" fill="none" stroke="{C["blue"]}" stroke-width="2.2" marker-end="url(#arr-blue)"/>')
    s.append(pill_badge(526, 182, 88, 15, "INTERNAL ONLY", C["blue"], "#FFFFFF", size=7.5))
    s.append(diamond_gate(456, 276, 118, 36, C["blue_l"], C["blue"]))
    s.append(multiline_text(456, 270, ["3 · Above MAU /", "Revenue Threshold?"], size=8.6, bold_first=True, first_fill=C["blue"], line_h=12))

    # 3 -> NO (Clear with Attribution) vs YES (Legal Review)
    s.append(f'<path d="M 338 276 L 148 276 L 148 310" fill="none" stroke="{C["teal"]}" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(244, 264, 34, 15, "NO", C["teal"], "#FFFFFF", size=7.5))
    s.append(stamp_verdict(148, 340, 232, 52, "PASS · PIN ATTRIBUTION", "Keep LICENSE + acceptable-use\npolicy pinned in model registry", C["teal_l"], C["teal"], C["teal"]))

    s.append(f'<line x1="456" y1="312" x2="456" y2="332" stroke="{C["terra"]}" stroke-width="2" marker-end="url(#arr-terra)"/>')
    s.append(stamp_verdict(456, 350, 240, 42, "COMMERCIAL LICENCE REQUIRED", "Legal counsel sign-off before eval", C["terra_l"], C["terra"], C["terra"]))

    # Branch 2b (External MaaS) -> Red / Review Stop
    s.append(f'<line x1="736" y1="238" x2="736" y2="294" stroke="{C["red"]}" stroke-width="2.4" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(778, 264, 72, 16, "YES · MaaS", C["red"], "#FFFFFF", size=7.8))
    s.append(stamp_verdict(768, 332, 304, 68, "RESTRICTED · CHECK USE CLAUSE",
                           "Prohibited-use / output-training / redistribution\nclauses bite when third parties call inference;\nAldermoor air-gap hard-rejects non-OSI", C["red_l"], C["red"], C["red"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig53_1() -> str:
    """Ch 16 (U053) — Diagonal Ascending 7-Rung Architectural Staircase & Crimson Weight-Mutation Laser Wall."""
    w, h = 980, 455
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Framework 8: The Seven-Rung Specialisation Staircase & Weight-Mutation Boundary",
                       "Climb strictly on measured golden-set evidence; Rungs 1–3 keep base weights frozen with zero forgetting or rotation tax"))

    # Upper subtle amber tint zone (Parametric) & lower ice-blue tint zone (Non-Parametric)
    s.append(f'<rect x="20" y="66" width="940" height="194" rx="6" fill="{C["gold_l"]}" opacity="0.55"/>')
    s.append(f'<rect x="20" y="294" width="940" height="146" rx="6" fill="{C["navy_l"]}" opacity="0.55"/>')
    s.append(f'<text x="944" y="84" text-anchor="end" font-family="{FONT_HEAD}" font-size="9.5" font-weight="700" fill="{C["terra"]}">PARAMETRIC ZONE · MUTATED WEIGHTS · FORGETTING &amp; ROTATION TAX</text>')
    s.append(f'<text x="944" y="430" text-anchor="end" font-family="{FONT_HEAD}" font-size="9.5" font-weight="700" fill="{C["navy"]}">NON-PARAMETRIC ZONE · FROZEN BASE WEIGHTS · ZERO FORGETTING</text>')

    # Dramatic Crimson Laser Weight-Mutation Boundary with 6 Gate Diamonds G1..G6!
    wy = 277
    s.append(f'<line x1="20" y1="{wy}" x2="960" y2="{wy}" stroke="{C["red"]}" stroke-width="3" stroke-dasharray="9,5"/>')
    s.append(pill_badge(490, wy, 560, 22, "WEIGHT-MUTATION BOUNDARY · HARD GATES G1–G6: ERROR AUDIT · CAPABILITY · DATA/OSI · ROI · FORGETTING", C["red"], "#FFFFFF", size=8.3))

    # 7 Diagonal Ascending Staircase Risers (stepped horizontally & vertically!)
    rungs_param = [
        (7, 290, 92,  C["plum"],   C["plum_l"],  "Rung 7 · Continued Pretraining (CPT)", "USD 100k–2M+ · 1B–100B+ tok", "New scripts, codebases, scientific syntax"),
        (6, 232, 134, C["red"],    C["red_l"],   "Rung 6 · Knowledge Distillation",      "USD 25k–120k · 20k–500k traces", "Compress frontier skill into 3B–14B student"),
        (5, 174, 176, C["terra"],  C["terra_l"], "Rung 5 · Preference / RL (DPO / GRPO)","USD 20k–80k · 5k–100k pairs",    "Refusal calibration · Verifiable reasoning"),
        (4, 116, 218, C["gold_d"], "#FFFFFF",    "Rung 4 · SFT (LoRA / QLoRA)",          "USD 8k–35k · 1k–50k pairs",      "Schema/style · Prompt compression · Saffron"),
    ]
    rungs_non = [
        (3, 82,  304, C["sage"],   C["sage_l"],  "Rung 3 · Retrieval (Hybrid RAG)",      "USD 5k–20k · 200–2k eval Q&A",   "Volatile facts · Per-user ACLs · Saffron KA"),
        (2, 54,  346, C["blue"],   C["blue_l"],  "Rung 2 · Context Engineering",         "USD 1.5k–6k · 20–200 traces",    "Prefix caching · Tool hygiene · Nilgiri holds"),
        (1, 26,  388, C["teal"],   C["teal_l"],  "Rung 1 · Prompting & Decoding",        "USD 0.2k–1.5k · 0–20 examples",  "Zero forgetting · Instant iteration"),
    ]
    for rnum, x, y, col, bg, tit, cost, note in rungs_param + rungs_non:
        step_w = 436
        # Diagonal staircase step with solid riser badge on left
        s.append(f'<polygon points="{x},{y} {x+step_w},{y} {x+step_w+12},{y+18} {x+step_w},{y+36} {x},{y+36}" fill="{bg}" stroke="{col}" stroke-width="1.8" filter="url(#sh-sm)"/>')
        s.append(f'<rect x="{x}" y="{y}" width="32" height="36" fill="{col}"/>')
        s.append(f'<text x="{x+16}" y="{y+23}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="13" font-weight="700" fill="#FFFFFF">{rnum}</text>')
        s.append(f'<text x="{x+42}" y="{y+15}" font-family="{FONT_HEAD}" font-size="10.4" font-weight="700" fill="{col}">{esc(tit)}</text>')
        s.append(f'<text x="{x+42}" y="{y+29}" font-family="{FONT_MONO}" font-size="8.6" fill="{C["muted"]}">{esc(cost)}</text>')
        # Side architectural flag annotation
        fx = x + step_w + 22
        s.append(f'<line x1="{x+step_w+12}" y1="{y+18}" x2="{fx-4}" y2="{y+18}" stroke="{col}" stroke-width="1.4" stroke-dasharray="3,2"/>')
        s.append(f'<text x="{fx}" y="{y+22}" font-family="{FONT_SANS}" font-size="9.2" font-weight="600" fill="{C["ink"]}">{esc(note)}</text>')

    s.append("</svg>")
    return "\n".join(s)


def make_fig60_3() -> str:
    """Ch 16 (U060) — Cryptographic Seal & 5-Gate Converging Verification Stamp Diagram."""
    w, h = 980, 420
    s = [svg_open(w, h, bg="#FFFFFF", pattern="grid")]
    s.append(svg_title(w, "Specialised-Model Promotion Gate & Cryptographic Promotion Record (F6 -> F12)",
                       "Five parallel evaluation gates converge into an immutable SHA-256 / HMAC-sealed record before canary or air-gap sign-off"))

    # Left column: Cryptographic Lineage Input Strip
    s.append(ribbon_card(20, 74, 224, 152, C["navy"], C["navy_l"], "Artefact SHA-256 Bindings", [
        "training_dataset_sha256", "golden_set_sha256 (!= train)", "base_model_sha256 + OSI licence",
        "specialised_weights_sha256", "tokenizer_and_template_sha256", "eval_harness_sha256 + profile_fp"
    ], num="IN", title_size=10.0, body_size=8.3, line_h=14.2, top_stripe=True))

    s.append(ribbon_card(20, 240, 224, 156, C["gold_d"], C["gold_l"], "Integrity & Threshold Policy", [
        "Disjoint train vs golden hash", "Air-gap OSI-only licence gate", "min_delta, max_p=0.05, max_sev=0",
        "min_refusal=94%, max_drop=2.0 pp", "p95_ratio <= 1.05, slice >= 75%", "Zero external hub resolution"
    ], num="POL", title_size=10.0, body_size=8.3, line_h=14.2, top_stripe=True))

    # Centre column: 5 Hexagonal Parallel Evaluation Gates (G1..G5)
    gates = [
        ("G1", "Paired Golden Set",       "Exact McNemar + Bootstrap CI · p95", C["sage"],  C["sage_l"]),
        ("G2", "Severe-Failure Veto",     "Zero-tolerance cap (max = 0) · GST/PHI", C["red"], C["red_l"]),
        ("G3", "Forgetting & Safety",     "Instr/Math/Lang + refusal veto",     C["terra"], C["terra_l"]),
        ("G4", "OOD Slices & Calibration","OCR noise, 16k ctx, Simpson & ECE",  C["blue"],  C["blue_l"]),
        ("G5", "Schema & Tool Contracts", "Strict JSON + forbidden-tool check", C["navy"],  C["navy_l"]),
    ]
    for i, (gcode, gtit, gsub, col, bg) in enumerate(gates):
        cy = 104 + i * 66
        s.append(hexagon_node(432, cy, 134, 27, bg, col, sw=1.9))
        s.append(pill_badge(334, cy, 32, 18, gcode, col, "#FFFFFF", size=8.4))
        s.append(f'<text x="358" y="{cy-3}" font-family="{FONT_HEAD}" font-size="9.8" font-weight="700" fill="{col}">{esc(gtit)}</text>')
        s.append(f'<text x="358" y="{cy+11}" font-family="{FONT_SANS}" font-size="8.2" fill="{C["ink"]}">{esc(gsub)}</text>')
        # Clean converging lines from inputs (left) & into Seal Medallion (right)
        iy = 150 if i < 2 else 318
        s.append(f'<path d="M 244 {iy} C 268 {iy}, 272 {cy}, 296 {cy}" fill="none" stroke="{C["slate"]}" stroke-width="1.4" marker-end="url(#arr-slate)"/>')
        s.append(f'<path d="M 566 {cy} C 594 {cy}, 602 152, 634 152" fill="none" stroke="{col}" stroke-width="1.8" marker-end="url(#arr-navy)"/>')

    # Right Top: Central Cryptographic HMAC Seal Octagon
    s.append(octagon_node(794, 148, 154, 68, C["navy"], C["gold"], sw=3))
    s.append(icon_lock(676, 122, r=9, fill=C["gold"]))
    s.append(multiline_text(802, 114, [
        "IMMUTABLE PROMOTION RECORD",
        "Canonical sorted-key UTF-8 JSON",
        "record_sha256 = SHA256(body)",
        "hmac_sha256 = HMAC(key, body)",
        "Verified via verify_promotion_record CLI",
    ], size=8.8, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=10.0, line_h=14.2))

    # Multi-Owner Sign-Off Strip
    s.append(f'<line x1="794" y1="216" x2="794" y2="240" stroke="{C["gold_d"]}" stroke-width="2.4" marker-end="url(#arr-gold)"/>')
    s.append(ribbon_card(640, 244, 308, 62, C["gold_d"], C["gold_l"], "Multi-Owner Governance Sign-Off", [
        "Saffron: platform_owner + ciso · Rejects partial sigs",
        "Aldermoor: platform_owner + dpo + Leipzig change_board",
    ], title_size=9.6, body_size=8.3, line_h=13))

    # Diverging Verdict Rubber Stamps!
    s.append(f'<path d="M 736 306 L 714 334" fill="none" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(f'<path d="M 852 306 L 874 334" fill="none" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')
    s.append(stamp_verdict(712, 366, 144, 56, "BLOCKED_*", "Safety / Severe / Drift\n-> Halt & remediate", C["red_l"], C["red"], C["red"]))
    s.append(stamp_verdict(876, 366, 146, 56, "PROMOTE", "5% Shadow-Canary OR\nAir-Gap Board (8xH100)", C["sage_l"], C["sage"], C["sage"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig05_4() -> str:
    """Ch 2 (U005) — Entity-Relationship Schema Blueprint (Model Tracker YAML Schema)."""
    w, h = 980, 320
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Model Tracker Schema: Separating Cited Model Facts from Firm Policy Gates",
                       "Facts live on the model entry with immutable digests; requirements & policies live on the firm side and compute verdicts"))

    cards = [
        (30,  76, 276, 206, C["navy"], "MODEL_ENTRY (External Facts)", [
            "PK  model_id · release_date",
            "    total_params · active_params",
            "    attention (MHA / GQA / MLA)",
            "    context_max · quant_formats",
            "    licence_id (FK) · osi_verified",
            "    weight_sha256 · source_url",
            "    benchmark_claims (unverified)",
        ]),
        (356, 76, 268, 206, C["teal"], "WORKLOAD_POLICY (Firm Side)", [
            "PK  workload_id · owner",
            "    residency_zone (IN / EU / AirGap)",
            "    osi_only_required (bool)",
            "    min_context_tok · max_tpot_ms",
            "    golden_set_sha256 · min_score",
            "    api_baseline_usd_per_mo",
            "    monthly_token_profile",
        ]),
        (674, 76, 276, 206, C["gold_d"], "CANDIDATE_VERDICT (Computed)", [
            "FK  model_id + workload_id",
            "    hard_gate_status (PASS / FAIL)",
            "    fits_hardware_tier (T1..T5)",
            "    kv_bytes_per_tok · max_conc",
            "    projected_usd_per_correct_ans",
            "    shortlist_rank · eval_due_date",
            "    signed_adr_ref",
        ]),
    ]
    for x, y, cw, ch, col, hdr, rows in cards:
        s.append(f'<g filter="url(#sh-sm)">')
        s.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="4" fill="#FFFFFF" stroke="{col}" stroke-width="1.8"/>')
        s.append(f'<rect x="{x}" y="{y}" width="{cw}" height="28" rx="4" fill="{col}"/>')
        s.append(f'<rect x="{x}" y="{y+20}" width="{cw}" height="8" fill="{col}"/>')
        s.append(f'<text x="{x+12}" y="{y+18}" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="#FFFFFF">{esc(hdr)}</text>')
        for idx, r in enumerate(rows):
            ry = y + 46 + idx * 22
            if idx > 0:
                s.append(f'<line x1="{x+8}" y1="{ry-14}" x2="{x+cw-8}" y2="{ry-14}" stroke="{C["soft"] if "soft" in C else "#E9ECF1"}" stroke-width="1"/>')
            s.append(f'<text x="{x+12}" y="{ry}" font-family="{FONT_MONO}" font-size="8.6" fill="{C["ink"]}">{esc(r)}</text>')
        s.append("</g>")

    # Crow's-foot relation connectors
    s.append(f'<line x1="306" y1="178" x2="354" y2="178" stroke="{C["navy"]}" stroke-width="2"/>')
    s.append(f'<line x1="624" y1="178" x2="672" y2="178" stroke="{C["gold_d"]}" stroke-width="2" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(331, 160, 42, 16, "JOIN", C["navy_l"], C["navy"], C["navy"], size=7.8))
    s.append(pill_badge(648, 160, 46, 16, "EVAL", C["gold_l"], C["gold_d"], C["gold_d"], size=7.8))
    s.append("</svg>")
    return "\n".join(s)


def make_fig06_3() -> str:
    """Ch 2 (U006) — Three-Plane Licence Register Schema & Automated Escalation Engine."""
    w, h = 980, 320
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Licence Register Architecture: Deterministic Rules Filter Noise Before Legal Review",
                       "Licence facts and deployment-use facts are stored independently; only ambiguous REVIEW cases reach human counsel"))

    s.append(ribbon_card(24, 82, 240, 92, C["navy"], "#FFFFFF", "1 · Licence Facts Table", [
        "licence_id · osi_approved (bool)", "mau_cap · revenue_cap · territory", "distillation_clause · attribution_req"
    ], title_size=10.0, body_size=8.4, top_stripe=True))
    s.append(ribbon_card(24, 196, 240, 92, C["teal"], "#FFFFFF", "2 · Use-Context Facts Table", [
        "workload_id · internal_vs_external", "customer_facing_maas (bool)", "weight_redistribution · firm_policy"
    ], title_size=10.0, body_size=8.4, top_stripe=True))

    s.append(f'<path d="M 264 128 C 316 128, 316 184, 366 184" fill="none" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')
    s.append(f'<path d="M 264 242 C 316 242, 316 184, 366 184" fill="none" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')

    # Central Hexagonal Policy Evaluator
    s.append(hexagon_node(488, 184, 118, 62, C["navy"], C["gold"], sw=2.8))
    s.append(multiline_text(488, 158, [
        "LICENCE EVALUATOR",
        "shlh/licence/register.py",
        "Pure deterministic rules",
        "Pinned LICENSE SHA-256",
    ], size=8.8, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=10.4, line_h=14.2))

    # Three output verdict stamps
    outs = [
        (98,  C["sage"],   C["sage_l"],  "PASS (AUTO-CLEAR)", "Record digest + notice in registry"),
        (184, C["gold_d"], C["gold_l"],  "REVIEW -> HUMAN COUNSEL", "Only edge cases page legal team"),
        (270, C["red"],    C["red_l"],   "BLOCK (AUTO-REJECT)", "Hard-fails CI & air-gap admission"),
    ]
    for cy, col, bg, tit, sub in outs:
        s.append(f'<path d="M 606 184 C 652 184, 654 {cy}, 696 {cy}" fill="none" stroke="{col}" stroke-width="2.2" marker-end="url(#arr-{"red" if col==C["red"] else ("gold" if col==C["gold_d"] else "sage")})"/>')
        s.append(stamp_verdict(824, cy, 248, 56, tit, sub, bg, col, col))
    s.append("</svg>")
    return "\n".join(s)


def run_all() -> None:
    jobs = [
        (make_fig03_1, FIGS / "ch03" / "fig03-1.png"),
        (make_fig05_4, FIGS / "ch05" / "fig05-4.png"),
        (make_fig06_1, FIGS / "ch06" / "fig06-1.png"),
        (make_fig06_3, FIGS / "ch06" / "fig06-3.png"),
        (make_fig53_1, FIGS / "ch53" / "fig53-1.png"),
        (make_fig60_3, FIGS / "ch60" / "fig60-3.png"),
    ]
    for fn, out_p in jobs:
        render_svg(fn(), out_p, width=1600)
        print(f"OK {out_p.name:16s} -> {out_p.stat().st_size:,} B")


if __name__ == "__main__":
    run_all()
