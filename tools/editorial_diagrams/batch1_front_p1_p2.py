#!/usr/bin/env python3
"""Batch 1: 13 genuinely unique, bespoke editorial SVG diagrams for Cover, Intro Figure 0.1,
and Parts I–II (Ch 1–10). Zero boilerplate rounded boxes; every diagram has its own distinct metaphor.
"""
from __future__ import annotations

import math
from pathlib import Path
from svg_kit import (
    C, FONT_HEAD, FONT_MONO, FONT_SANS,
    chevron_stage, cylinder_store, diamond_gate, esc, firewall_barrier,
    hexagon_node, icon_clock, icon_diode, icon_lock, icon_shield,
    isometric_slab, multiline_text, octagon_node, pill_badge, render_svg,
    ribbon_card, stamp_verdict, svg_open, svg_title,
)

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook/workspace")
FIGS = WS / "03-figures"
CUSTOM = WS / "03-figures" / "_custom"


def make_cover() -> str:
    """1. Editorial Cream Cover with 3D Isometric Architectural Stack Cutaway (exact A5 ratio 740x1050)."""
    w, h = 740, 1050
    s = [svg_open(w, h, bg=C["cream"])]
    # Left royal-navy spine ribbon + gold hairline
    s.append(f'<rect x="0" y="0" width="38" height="{h}" fill="{C["navy"]}"/>')
    s.append(f'<rect x="38" y="0" width="9" height="{h}" fill="{C["gold"]}"/>')
    # Subtle architectural coordinate dots on lower cream field
    s.append(f'<rect x="60" y="470" width="650" height="400" fill="url(#dotgrid)" opacity="0.65"/>')

    # Royal navy editorial masthead block with crisp notched gold corner
    s.append(f'<polygon points="78,76 694,76 694,412 670,436 78,436" fill="{C["navy"]}" filter="url(#sh)"/>')
    s.append(f'<rect x="78" y="436" width="592" height="10" fill="{C["gold"]}"/>')
    s.append(f'<text x="114" y="130" font-family="{FONT_HEAD}" font-size="18" font-weight="700" letter-spacing="2.2" fill="{C["gold"]}">FROM FIRST PRINCIPLES TO PRODUCTION-SCALE</text>')
    s.append(f'<text x="114" y="156" font-family="{FONT_HEAD}" font-size="18" font-weight="700" letter-spacing="2.2" fill="#FECF73">MODEL INFRASTRUCTURE</text>')
    s.append(f'<line x1="114" y1="176" x2="260" y2="176" stroke="{C["gold"]}" stroke-width="2.5"/>')
    s.append(f'<text x="114" y="256" font-family="{FONT_HEAD}" font-size="60" font-weight="700" fill="#FFFFFF">THE SELF-HOSTED</text>')
    s.append(f'<text x="114" y="328" font-family="{FONT_HEAD}" font-size="60" font-weight="700" fill="#FFFFFF">LLM HANDBOOK</text>')
    s.append(f'<text x="114" y="384" font-family="{FONT_SANS}" font-size="15.4" fill="#DCE1EB">Architecture, Local AI, GPUs, vLLM/SGLang, Kubernetes, Security &amp; FinOps</text>')

    # 3D Isometric 4-Stratum Stack Cutaway (floating planes with gold vertical bus pillars!)
    s.append(f'<text x="82" y="492" font-family="{FONT_HEAD}" font-size="14" font-weight="700" letter-spacing="1.8" fill="{C["navy"]}">END-TO-END PRODUCTION INFRASTRUCTURE STACK</text>')
    slabs = [
        (518, "#FFF8E6", "#FCE7B2", "#E5B443", C["gold_d"], "04  GOVERNANCE · SOVEREIGNTY · GPU TEEs · FINOPS"),
        (602, "#EEF3FB", "#D7E4F8", "#9BB8E8", C["navy"],   "03  KUBERNETES · GAIE · llm-d · AI GATEWAY"),
        (686, "#ECFAF8", "#C8EFE9", "#7BC7BC", C["teal"],   "02  vLLM · SGLANG · P/D DISAGG · FP8/FP4 · LoRA"),
        (770, "#FFFFFF", "#E9ECF1", "#B8C4D8", C["blue"],   "01  TRANSFORMERS · KV CACHE · ROOFLINE · LOCAL MLX"),
    ]
    # Vertical data-bus spine connecting strata
    for px in (180, 390, 580):
        s.append(f'<line x1="{px}" y1="538" x2="{px}" y2="812" stroke="{C["gold"]}" stroke-width="2.4" stroke-dasharray="5,4"/>')
    for y, tf, ff, sf, st, lbl in slabs:
        s.append(isometric_slab(96, y, 540, 26, 38, 22, tf, ff, sf, st))
        s.append(f'<text x="382" y="{y+16}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="13.5" font-weight="700" fill="{st}">{esc(lbl)}</text>')
        for px in (180, 390, 580):
            s.append(f'<circle cx="{px}" cy="{y+22}" r="4" fill="{C["navy"]}" stroke="#FFFFFF" stroke-width="1.5"/>')

    # Clean editorial author footer
    s.append(f'<line x1="82" y1="882" x2="692" y2="882" stroke="{C["navy"]}" stroke-width="2.5"/>')
    s.append(f'<text x="82" y="936" font-family="{FONT_HEAD}" font-size="38" font-weight="700" fill="{C["navy"]}">Rajesh Ranjan Mahapatra</text>')
    s.append(f'<text x="82" y="972" font-family="{FONT_SANS}" font-size="15.5" fill="{C["muted"]}">25 Chapters · 18 Lab Families · 20 Reference Architectures · 1,540 Q&amp;As</text>')
    s.append(f'<text x="82" y="1004" font-family="{FONT_MONO}" font-size="13.5" font-weight="700" fill="{C["blue"]}">github.com/rajesh1008/self-hosted-llm-handbook</text>')
    s.append("</svg>")
    return "\n".join(s)


def make_intro_arch() -> str:
    """2. FIGURE 0.1 — Radial Octagonal Hub-and-Spoke Estate Constellation (replaces 7 matplotlib boxes)."""
    w, h = 980, 360
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    # Orbital dashed governance ring around central AI Gateway hub
    cx, cy = 490, 178
    s.append(f'<ellipse cx="{cx}" cy="{cy}" rx="255" ry="128" fill="none" stroke="{C["navy_b"]}" stroke-width="1.6" stroke-dasharray="6,5"/>')
    s.append(f'<ellipse cx="{cx}" cy="{cy}" rx="122" ry="62" fill="{C["navy_l"]}" stroke="{C["blue"]}" stroke-width="1.2" opacity="0.55"/>')

    # Curved directional traffic spokes from Hub
    spokes = [
        (f"M {cx-90} {cy-14} C 295 162, 240 120, 195 102", "navy", "Local T1-T2"),
        (f"M {cx+90} {cy-18} C 685 152, 740 112, 785 96", "gold", "Primary Pool"),
        (f"M {cx+90} {cy+20} C 685 206, 740 245, 785 262", "terra", "Approved Only"),
        (f"M {cx-90} {cy+20} C 295 204, 240 245, 195 262", "teal", "RAG & LoRA"),
        (f"M {cx} {cy-52} L {cx} 58", "sage", ""),
        (f"M {cx} {cy+52} L {cx} 296", "plum", ""),
    ]
    for path_d, col, lbl in spokes:
        s.append(f'<path d="{path_d}" fill="none" stroke="{C[col]}" stroke-width="2.5" marker-end="url(#arr-{col})"/>')

    # Central Octagonal Hub: Single AI Gateway & Policy Plane
    s.append(octagon_node(cx, cy, 94, 50, C["navy"], C["gold"], sw=3))
    s.append(icon_shield(cx, cy - 26, r=10, fill=C["gold"], stroke=C["navy"]))
    s.append(multiline_text(cx, cy - 2, [
        "AI GATEWAY & POLICY HUB",
        "Virtual Keys · Quotas · Audit",
        "Fail-Closed Egress Gate",
    ], size=9.6, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=10.8, line_h=14.5))

    # Top & bottom orbital satellites (pill/ribbon cards)
    s.append(ribbon_card(356, 12, 268, 46, C["sage"], C["sage_l"], "Observability & SRE Control",
                         ["OTel GenAI · Prometheus · DCGM · mSPRT Canary"], title_size=10.4, body_size=8.8, top_stripe=True))
    s.append(ribbon_card(340, 298, 300, 48, C["plum"], C["plum_l"], "Security, FinOps & Governance",
                         ["Zero-Egress · AI-BOM · GPU TEEs · Chargeback · EU/DPDP"], title_size=10.4, body_size=8.8, top_stripe=True))

    # 4 corner domain stations (distinct architectural shapes!)
    s.append(ribbon_card(22, 46, 212, 86, C["navy"], C["navy_l"], "Tier T1–T2 Local Edge",
                         ["MacBook M5 Pro/Max · 128 GB Box", "MLX · llama.cpp · Sandbox MCP", "Zero API spend on routine coding"], num="01"))
    s.append(ribbon_card(22, 224, 212, 86, C["teal"], C["teal_l"], "Data, RAG & Specialisation",
                         ["Hybrid BM25 + Dense + Reranker", "LoRA · QLoRA · DPO · RLVR", "Tenant-scoped verified caches"], num="02"))
    s.append(ribbon_card(746, 46, 212, 86, C["gold_d"], C["gold_l"], "Kubernetes GPU Fleet",
                         ["GAIE / EPP · llm-d Well-Lit Paths", "vLLM & SGLang · MIG / DRA", "Prefill/Decode NIXL Disagg"], num="03"))
    s.append(ribbon_card(746, 224, 212, 86, C["terra"], C["terra_l"], "Selective Frontier Fallback",
                         ["Commercial APIs strictly for", "low-volume, uncheckable tasks", "Hard-blocked for EU/PHI keys"], num="04"))

    # Edge labels on spokes
    s.append(pill_badge(292, 118, 76, 18, "Local Loop", C["navy_l"], C["navy"], C["navy"], size=8.4))
    s.append(pill_badge(688, 114, 82, 18, "KV-Aware EPP", C["gold_l"], C["gold_d"], C["gold_d"], size=8.4))
    s.append(pill_badge(688, 244, 82, 18, "Egress Gate", C["terra_l"], C["terra"], C["terra"], size=8.4))
    s.append(pill_badge(292, 244, 80, 18, "ACL Retrieval", C["teal_l"], C["teal"], C["teal"], size=8.4))
    s.append("</svg>")
    return "\n".join(s)


def make_fig02_4() -> str:
    """3. Ch 1 (U002) — Six-Mode Campus-to-Provider Gateway Bridge across Jurisdictional Strait."""
    w, h = 980, 395
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Saffron Ledger Candidate Estate: Six Deployment Modes Behind One Gateway",
                       "On-premises devices connect through a single policy gateway across a controlled egress strait to four provider tiers"))

    # Left territory: On-premises India campus
    s.append(f'<rect x="24" y="72" width="290" height="295" rx="8" fill="{C["navy_l"]}" stroke="{C["navy"]}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(pill_badge(169, 72, 236, 22, "SAFFRON LEDGER PREMISES (INDIA)", C["navy"], "#FFFFFF", size=9.2))
    s.append(ribbon_card(42, 108, 254, 96, C["teal"], "#FFFFFF", "Mode 2 · Desk-Side Office Box (Pune)",
                         ["128 GB unified-memory server", "Private speech / meeting ASR", "Audio stays inside office LAN"], num="M2"))
    s.append(ribbon_card(42, 232, 254, 96, C["blue"], "#FFFFFF", "Mode 1 · 45 Engineer MacBooks",
                         ["Local MLX / llama.cpp engine", "Offline code completions & notes", "Emits metadata usage records only"], num="M1"))

    # Central Gateway Bridge (Hexagonal Policy Bridge straddling the strait!)
    s.append(f'<line x1="455" y1="68" x2="455" y2="375" stroke="{C["gold_d"]}" stroke-width="2" stroke-dasharray="4,4"/>')
    s.append(f'<text x="455" y="388" text-anchor="middle" font-family="{FONT_HEAD}" font-size="8.8" font-weight="700" fill="{C["gold_d"]}">JURISDICTIONAL &amp; TELEMETRY BOUNDARY</text>')
    s.append(hexagon_node(455, 218, 108, 64, C["navy"], C["gold"], sw=3))
    s.append(icon_shield(455, 174, r=10, fill=C["gold"], stroke=C["navy"]))
    s.append(multiline_text(455, 200, [
        "SAFFRON AI GATEWAY",
        "Identity · Scoped Virtual Keys",
        "Unified Usage Record",
        "Fail-Closed Egress Policy",
    ], size=9.2, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=10.6, line_h=14.2))

    # Left-to-Gateway curved cables
    s.append(f'<path d="M 296 156 C 325 156, 325 198, 347 204" fill="none" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(f'<text x="322" y="148" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.5" fill="{C["teal"]}">transcripts</text>')
    s.append(f'<path d="M 296 280 C 325 280, 325 236, 347 232" fill="none" stroke="{C["blue"]}" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#arr-blue)"/>')
    s.append(f'<text x="324" y="295" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.5" fill="{C["blue"]}">usage logs</text>')

    # Right territory: Four Provider Modes (fan-out metro rails)
    s.append(f'<rect x="646" y="72" width="310" height="295" rx="8" fill="{C["cream"]}" stroke="{C["gold_d"]}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(pill_badge(801, 72, 236, 22, "EXTERNAL & CLOUD TIERS (REGION-PINNED)", C["gold_d"], "#FFFFFF", size=9.0))

    modes_r = [
        (96,  C["sage"],  "#FFFFFF", "M3", "Mode 3 · Rented GPU (India Region)", "Firm's vLLM · invoice & triage candidate", "TLS"),
        (164, C["teal"],  "#FFFFFF", "M5a","Mode 5a · Managed Serverless Open-Weight", "Zero-retention · triage & email baseline", "TLS · 0-ret"),
        (232, C["navy"],  "#FFFFFF", "M5b","Mode 5b · Managed Dedicated Open-Weight", "Pinned weights · knowledge assistant", "PrivateLink"),
        (300, C["red"],   C["red_l"],"M6", "Mode 6 · Commercial Frontier API", "Contract review & hard coding escalations", "Redact+Cap"),
    ]
    for y, col, bg, code, tit, sub, edge_lbl in modes_r:
        ym = y + 28
        s.append(ribbon_card(662, y, 278, 56, col, bg, tit, [sub], num=code, title_size=10.2, body_size=8.8))
        s.append(f'<path d="M 563 218 C 598 218, 608 {ym}, 660 {ym}" fill="none" stroke="{col}" stroke-width="2.2" marker-end="url(#arr-{"red" if col==C["red"] else "navy"})"/>')
        s.append(pill_badge(606, ym - 10 if ym < 218 else ym + 10, 62, 15, edge_lbl, "#FFFFFF", col, col, size=7.8))

    s.append("</svg>")
    return "\n".join(s)


def make_fig04_1() -> str:
    """4. Ch 1 (U004) — Concentric 7-Layer Sovereignty Onion + 5-Rung Evidence Strength Gauge."""
    w, h = 980, 410
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Seven Sovereignty Layers Nested Across Three Properties & One Evidence Ladder",
                       "A sovereignty property is only as strong as its weakest supporting layer (residency != data sovereignty != operational autonomy)"))

    # Left: True Concentric Onion Rings for the 3 nested properties & 7 layers
    cx, cy = 278, 228
    rings = [
        (216, 146, C["plum_l"], C["plum"],   "OPERATIONAL SOVEREIGNTY", "Runtime · Weights · Supply Chain · Control Plane"),
        (146, 98,  C["navy_l"], C["navy"],   "DATA SOVEREIGNTY",        "Jurisdiction · Lawful Compulsion Scope"),
        (82,  54,  C["teal_l"], C["teal"],   "RESIDENCY",               "Data · Compute Location"),
    ]
    for rx, ry, fill, stroke, lbl, sub in rings:
        s.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="2.4"/>')
    # Place crisp labels on top band of each concentric ellipse (ZERO overlap!)
    s.append(f'<text x="{cx}" y="{cy-120}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.8" font-weight="700" fill="{C["plum"]}">OPERATIONAL SOVEREIGNTY</text>')
    s.append(f'<text x="{cx}" y="{cy-105}" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.8" fill="{C["ink"]}">Who can stop or alter service? Exit days?</text>')
    s.append(f'<text x="{cx}" y="{cy-72}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.5" font-weight="700" fill="{C["navy"]}">DATA SOVEREIGNTY</text>')
    s.append(f'<text x="{cx}" y="{cy-58}" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.6" fill="{C["ink"]}">Whose law can compel disclosure?</text>')
    s.append(f'<text x="{cx}" y="{cy-6}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.5" font-weight="700" fill="{C["teal"]}">RESIDENCY</text>')
    s.append(f'<text x="{cx}" y="{cy+9}" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.6" fill="{C["ink"]}">Where data lives &amp; runs</text>')

    # Bottom pills showing the exact 7 layers mapped cleanly
    s.append(pill_badge(cx, cy + 32, 118, 16, "L1 Data · L2 Compute", C["teal"], "#FFFFFF", size=8.0))
    s.append(pill_badge(cx, cy + 74, 152, 17, "L3 Jurisdiction · L4 Control", C["navy"], "#FFFFFF", size=8.2))
    s.append(pill_badge(cx, cy + 122, 224, 18, "L5 Runtime · L6 Weights · L7 Supply Chain", C["plum"], "#FFFFFF", size=8.2))

    # Connector arrow from Onion to Evidence Gauge
    s.append(f'<path d="M 500 228 L 552 228" fill="none" stroke="{C["gold_d"]}" stroke-width="3" marker-end="url(#arr-gold)"/>')
    s.append(f'<text x="526" y="216" text-anchor="middle" font-family="{FONT_HEAD}" font-size="8.5" font-weight="700" fill="{C["gold_d"]}">GRADE</text>')

    # Right: 5-Rung Evidence Strength Gauge (stepped horizontal thermometer bars!)
    gx, gy = 568, 86
    s.append(f'<text x="{gx}" y="{gy-6}" font-family="{FONT_HEAD}" font-size="12.5" font-weight="700" fill="{C["navy"]}">EVIDENCE STRENGTH LADDER (STRONGEST -&gt; WEAKEST)</text>')
    rungs = [
        ("5 · VERIFIED",    "Firm ran a live technical proof or drill (e.g., tcpdump 0-egress)", 385, C["sage"],  C["sage_l"]),
        ("4 · ATTESTED",    "Independent third-party audit report covers this exact scope",       330, C["teal"],  C["teal_l"]),
        ("3 · CONTRACTUAL", "Signed DPA / MSA clause binding provider &amp; sub-processors",     275, C["blue"],  C["blue_l"]),
        ("2 · CLAIMED",     "Public documentation or marketing page without audit binding",      220, C["gold_d"],C["gold_l"]),
        ("1 · MISSING",     "Unverified assumption: automatic HARD FAIL",                      165, C["red"],   C["red_l"]),
    ]
    for i, (lvl, desc, bw, col, bg) in enumerate(rungs):
        ry_i = gy + 10 + i * 50
        s.append(f'<rect x="{gx}" y="{ry_i}" width="388" height="40" rx="3" fill="{bg}" stroke="{col}" stroke-width="1.4"/>')
        s.append(f'<rect x="{gx}" y="{ry_i}" width="112" height="40" rx="3" fill="{col}"/>')
        s.append(f'<text x="{gx+56}" y="{ry_i+24}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10" font-weight="700" fill="#FFFFFF">{lvl}</text>')
        s.append(f'<text x="{gx+122}" y="{ry_i+24}" font-family="{FONT_SANS}" font-size="9.2" fill="{C["ink"]}">{desc}</text>')

    # Weakest-link rule footer stamp
    s.append(stamp_verdict(762, 376, 384, 42, "WEAKEST-LINK RULE: MIN(LAYER GRADES)",
                           "One 'Missing' layer caps the entire property at Missing", C["gold_l"], C["gold_d"], C["gold_d"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig04_5() -> str:
    """5. Ch 1 (U004) — Aldermoor Physical Airlock & One-Way Optical Diode Chamber."""
    w, h = 980, 350
    s = [svg_open(w, h, bg="#FFFFFF", pattern="grid")]
    s.append(svg_title(w, "Aldermoor Air-Gapped Segment: One-Way Admission Airlock & Blocked Egress Seal",
                       "Artefacts cross one way through a pinned, scanned, hashed quarantine airlock; first-boot hub calls bounce off the seal"))

    # Left: Outside Staging Zone
    s.append(ribbon_card(24, 96, 186, 166, C["slate"], "#FFFFFF", "Outside Staging",
                         ["Upstream OSI weights", "Pinned 40-char Git SHA", "Container OCI digest", "CVE DB snapshot", "Signed manifest.json"], num="OUT", top_stripe=True))

    # Optical Diode Crossing
    s.append(f'<line x1="212" y1="178" x2="264" y2="178" stroke="{C["red"]}" stroke-width="2.6"/>')
    s.append(icon_diode(274, 178, r=15, fill=C["red"]))
    s.append(f'<line x1="292" y1="178" x2="328" y2="178" stroke="{C["red"]}" stroke-width="2.6" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(272, 140, 96, 18, "ONE-WAY DIODE", C["red"], "#FFFFFF", size=8.3))
    s.append(f'<text x="272" y="214" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.6" fill="{C["red"]}">No return channel</text>')

    # Centre: 4-Stamp Inspection Airlock Chamber
    s.append(f'<rect x="334" y="84" width="292" height="196" rx="6" fill="{C["gold_l"]}" stroke="{C["gold_d"]}" stroke-width="2.2" stroke-dasharray="6,3"/>')
    s.append(pill_badge(480, 84, 210, 22, "QUARANTINE AIRLOCK (4 GATES)", C["gold_d"], "#FFFFFF", size=9.0))
    stamps = [
        (350, 110, "1 · PIN",  ["Exact SHA-256", "& OSI licence"]),
        (486, 110, "2 · SCAN", ["Safetensors only", "0 pickle opcodes"]),
        (350, 194, "3 · HASH", ["Merkle digest", "matches manifest"]),
        (486, 194, "4 · SIGN", ["Dual-custodian", "Ed25519 verified"]),
    ]
    for sx, sy, stit, slines in stamps:
        s.append(f'<rect x="{sx}" y="{sy}" width="124" height="68" rx="4" fill="#FFFFFF" stroke="{C["gold_d"]}" stroke-width="1.4"/>')
        s.append(icon_shield(sx + 18, sy + 20, r=9, fill=C["sage"]))
        s.append(f'<text x="{sx+34}" y="{sy+24}" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="{C["navy"]}">{stit}</text>')
        s.append(multiline_text(sx + 62, sy + 44, slines, size=8.5, fill=C["ink"], line_h=12))

    # Airlock -> Sealed Vault arrow
    s.append(f'<line x1="626" y1="178" x2="672" y2="178" stroke="{C["sage"]}" stroke-width="2.8" marker-end="url(#arr-sage)"/>')

    # Right: Sealed Air-Gapped Enclave Vault
    s.append(f'<rect x="678" y="84" width="276" height="196" rx="8" fill="{C["sage_l"]}" stroke="{C["sage"]}" stroke-width="2.6"/>')
    s.append(pill_badge(816, 84, 216, 22, "ALDERMOOR LEIPZIG VAULT", C["sage"], "#FFFFFF", size=9.2))
    s.append(cylinder_store(696, 112, 108, 72, "#FFFFFF", C["sage_l"], C["sage"]))
    s.append(multiline_text(750, 146, ["Local Mirror", "Weights + OCI", "Zero Hub URL"], size=8.6, bold_first=True, first_fill=C["navy"], line_h=12))
    s.append(ribbon_card(816, 112, 124, 72, C["navy"], "#FFFFFF", "8x H100 Node", ["vLLM offline", "HF_HUB_OFFLINE=1", "PHI isolated"], title_size=9.8, body_size=8.3, line_h=11.5))

    # Bottom red bounce-back proof showing first start-up blocked by seal!
    s.append(firewall_barrier(678, 294, 276, 36, "ZERO-EGRESS SEAL · FIRST-BOOT CALL BLOCKED", vertical=False))
    s.append(f'<path d="M 878 184 L 878 292" fill="none" stroke="{C["red"]}" stroke-width="2.2" stroke-dasharray="4,3" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(778, 238, 174, 22, "Blocked HF Hub probe -> 0 bytes out", C["red_l"], C["red"], C["red"], size=8.3))
    s.append("</svg>")
    return "\n".join(s)


def make_fig07_1() -> str:
    """6. Ch 3 (U007) — Token-to-Sample Conveyor Ribbon with Softmax Mini-Bars & Autoregressive Loop."""
    w, h = 980, 355
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "One Autoregressive Decode Step: From Prompt Text to Sampled Token & Back",
                       "Toy vocabulary B worked example: pre-tokenisation -> BPE merges -> transformer layers -> softmax & top-p=0.9 sampling"))

    # Top row: 4 interlocking chevron stages (Prompt -> UTF-8 -> BPE -> Embedding/Transformer)
    top_stages = [
        ("1 · RAW TEXT", "'Please reply to", "the tax notice'", C["navy_l"], C["navy"]),
        ("2 · UTF-8 BYTES", "46 B (English)", "113 B (Hindi)", C["blue_l"], C["blue"]),
        ("3 · BPE MERGES", "Rank-order merges", "-> integer token IDs", C["teal_l"], C["teal"]),
        ("4 · EMBED + LAYERS", "Row lookup E (V x d)", "Attention + FFN stack", C["plum_l"], C["plum"]),
    ]
    for i, (tit, l1, l2, bg, col) in enumerate(top_stages):
        x = 28 + i * 226
        s.append(chevron_stage(x, 76, 232, 78, 20, bg, col, first=(i == 0)))
        cx = x + 108 + (8 if i > 0 else 0)
        s.append(multiline_text(cx, 102, [tit, l1, l2], size=9.6, bold_first=True, first_fill=col, first_size=10.4, line_h=14.5))

    # Downward elbow from Stage 4 to Bottom Decode Strip
    s.append(f'<path d="M 852 154 L 852 192 L 106 192 L 106 210" fill="none" stroke="{C["plum"]}" stroke-width="2.2" marker-end="url(#arr-plum)"/>')

    # Bottom row: Unembedding -> Softmax mini bar chart -> Top-p Truncate -> Detokenise
    s.append(hexagon_node(112, 256, 86, 42, C["plum_l"], C["plum"]))
    s.append(multiline_text(112, 244, ["5 · UNEMBED", "z = U · h", "1 logit / vocab ID"], size=9.0, bold_first=True, first_fill=C["plum"], line_h=13))

    s.append(f'<line x1="198" y1="256" x2="232" y2="256" stroke="{C["gold_d"]}" stroke-width="2.2" marker-end="url(#arr-gold)"/>')

    # Stage 6: Visual Softmax Probability Mini-Bar Card!
    s.append(f'<rect x="236" y="210" width="234" height="92" rx="4" fill="{C["gold_l"]}" stroke="{C["gold_d"]}" stroke-width="1.8" filter="url(#sh-sm)"/>')
    s.append(f'<text x="353" y="227" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="{C["gold_d"]}">6 · SOFTMAX (TEMPERATURE T)</text>')
    bars = [("z=2.0", 0.638, C["navy"]), ("z=1.0", 0.235, C["blue"]), ("z=0.1", 0.095, C["teal"]), ("z=-1.0", 0.032, C["muted"])]
    for j, (zlbl, prob, bcol) in enumerate(bars):
        by = 236 + j * 15
        bw = prob * 145
        s.append(f'<text x="278" y="{by+10}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" fill="{C["ink"]}">{zlbl}</text>')
        s.append(f'<rect x="284" y="{by+1}" width="{bw:.1f}" height="10" rx="2" fill="{bcol}"/>')
        s.append(f'<text x="{289+bw:.1f}" y="{by+10}" font-family="{FONT_MONO}" font-size="8.2" font-weight="700" fill="{bcol}">p={prob:.3f}</text>')

    s.append(f'<line x1="470" y1="256" x2="504" y2="256" stroke="{C["terra"]}" stroke-width="2.2" marker-end="url(#arr-terra)"/>')

    # Stage 7: Top-p Truncate & Sample
    s.append(diamond_gate(592, 256, 84, 46, C["terra_l"], C["terra"]))
    s.append(multiline_text(592, 243, ["7 · TOP-P 0.9", "keeps 3 IDs", "u=0.73 -> 'refund'"], size=8.8, bold_first=True, first_fill=C["terra"], line_h=13))

    s.append(f'<line x1="676" y1="256" x2="722" y2="256" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')

    # Stage 8: Detokenise
    s.append(ribbon_card(726, 218, 224, 76, C["teal"], C["teal_l"], "8 · Detokenise Stream",
                         ["UTF-8 bytes -> visible text", "Holds back incomplete multi-byte", "chars until full code point"], title_size=10.4, body_size=8.8))

    # Sweeping Autoregressive Loop-Back Arc routed cleanly through open vertical channel (x=702)
    s.append(f'<path d="M 592 302 C 592 334, 702 334, 702 162" fill="none" stroke="{C["red"]}" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(510, 332, 232, 19, "AUTOREGRESSIVE LOOP: APPEND ID UNTIL STOP", C["red"], "#FFFFFF", size=8.0))
    s.append("</svg>")
    return "\n".join(s)


def make_fig10_1() -> str:
    """7. Ch 5 (U010) — Isometric 9-Layer Geological Core-Sample Pinning Cutaway."""
    w, h = 980, 440
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Nine Layers Under Every Tokens-per-Second Number: Pin Six, Record Three",
                       "Reproducibility geological stack from hardware bedrock up to the reported measurement"))

    layers = [
        ("L9", "Measurement",       "tok/s · golden-set score · peak memory",        "REPORTED OUTPUT",      C["red"],    C["red_l"]),
        ("L8", "Runtime Settings",  "env vars · wired limit · context & parallel",     "Pinned: .env checked in", C["teal"], C["teal_l"]),
        ("L7", "Model Artefacts",   "weights · tokeniser · chat template · quant",     "Pinned: models.lock SHA", C["teal"], C["teal_l"]),
        ("L6", "Inference Engine",  "Ollama · llama.cpp · MLX · LM Studio build",      "Pinned: exact version",   C["navy"], C["navy_l"]),
        ("L5", "Native Back-Ends",  "macOS wheel (mlx/Metal kernels) · CUDA lib",      "Pinned: uv.lock + OS",    C["navy"], C["navy_l"]),
        ("L4", "Python Packages",   "numpy · mlx-lm · transformers · deps",            "Pinned: uv.lock hashes",  C["blue"], C["blue_l"]),
        ("L3", "Python Runtime",    "CPython exact patch version & build",             "Pinned: .python-version", C["blue"], C["blue_l"]),
        ("L2", "System Tools",      "Homebrew formulae (git, cmake, llama.cpp)",       "Pinned: Brewfile lock",   C["sage"], C["sage_l"]),
        ("L1", "OS & Hardware",     "macOS build · Metal driver · chip · mains/batt",  "RECORD ONLY (unpinnable)",C["gold_d"],C["gold_l"]),
    ]
    for i, (code, name, detail, pin, col, bg) in enumerate(layers):
        y = 66 + i * 39
        # Stepped horizontal stratum with subtle 3D slant notch
        s.append(f'<polygon points="34,{y} 584,{y} 598,{y+16} 584,{y+32} 34,{y+32}" fill="{bg}" stroke="{col}" stroke-width="1.6"/>')
        s.append(f'<rect x="34" y="{y}" width="44" height="32" fill="{col}"/>')
        s.append(f'<text x="56" y="{y+20}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.5" font-weight="700" fill="#FFFFFF">{code}</text>')
        s.append(f'<text x="90" y="{y+20}" font-family="{FONT_HEAD}" font-size="10.8" font-weight="700" fill="{col}">{esc(name)}</text>')
        s.append(f'<text x="234" y="{y+20}" font-family="{FONT_SANS}" font-size="9.6" fill="{C["ink"]}">{esc(detail)}</text>')
        # Dashed pin leader to right-side Stamp Column
        s.append(f'<line x1="598" y1="{y+16}" x2="648" y2="{y+16}" stroke="{col}" stroke-width="1.5" stroke-dasharray="4,3"/>')
        s.append(f'<rect x="652" y="{y+2}" width="294" height="28" rx="14" fill="#FFFFFF" stroke="{col}" stroke-width="1.5"/>')
        if "Pinned" in pin:
            s.append(icon_lock(670, y + 16, r=6.5, fill=col))
        else:
            s.append(icon_shield(670, y + 16, r=7.5, fill=col))
        s.append(f'<text x="686" y="{y+20}" font-family="{FONT_MONO}" font-size="9.3" font-weight="700" fill="{col}">{esc(pin)}</text>')

    s.append("</svg>")
    return "\n".join(s)


def make_fig11_1() -> str:
    """8. Ch 6 (U011) — Hexagonal Ollama Server Core, Dual-Runner Fork & 3D Blob Cylinder."""
    w, h = 980, 360
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Ollama Local Server: One Process, Two Engines, One Blob Store & Two Egress Paths",
                       "Apple Silicon MacBook Pro deployment view (localhost:11434) highlighting explicit off-machine boundaries"))

    # Outer MacBook Pro loopback enclosure
    s.append(f'<rect x="20" y="66" width="940" height="194" rx="10" fill="{C["slate_l"]}" stroke="{C["navy"]}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(pill_badge(192, 66, 300, 20, "APPLE SILICON MACBOOK PRO (UNIFIED MEMORY)", C["navy"], "#FFFFFF", size=8.6))

    # Left: Clients
    s.append(ribbon_card(36, 114, 148, 92, C["slate"], "#FFFFFF", "Local Clients",
                         ["ollama CLI / app", "Python / OpenAI SDK", "Anthropic /v1/messages", "HTTP loopback"], title_size=10.2, body_size=8.6))
    s.append(f'<line x1="184" y1="160" x2="218" y2="160" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    # Inner ollama serve process boundary
    s.append(f'<rect x="222" y="84" width="538" height="160" rx="8" fill="#FFFFFF" stroke="{C["teal"]}" stroke-width="2"/>')
    s.append(pill_badge(362, 84, 226, 20, "ollama serve (127.0.0.1:11434)", C["teal"], "#FFFFFF", size=8.8))

    # HTTP Facade + Hexagonal Scheduler Core
    s.append(ribbon_card(236, 110, 134, 108, C["teal"], C["teal_l"], "HTTP Facade",
                         ["/api/chat, /generate", "/v1/chat/completions", "/v1/messages", "Streaming SSE"], title_size=9.8, body_size=8.4))
    s.append(f'<line x1="370" y1="164" x2="394" y2="164" stroke="{C["teal"]}" stroke-width="2" marker-end="url(#arr-teal)"/>')

    s.append(hexagon_node(468, 164, 72, 46, C["navy_l"], C["navy"]))
    s.append(multiline_text(468, 145, ["SCHEDULER", "keep_alive timer", "NUM_PARALLEL", "MAX_QUEUE 512"], size=8.5, bold_first=True, first_fill=C["navy"], line_h=12.5))

    # Fork into twin slanted Runners (MLX vs llama.cpp)
    s.append(f'<path d="M 540 152 C 562 152, 566 126, 586 126" fill="none" stroke="{C["plum"]}" stroke-width="2.2" marker-end="url(#arr-plum)"/>')
    s.append(f'<path d="M 540 176 C 562 176, 566 202, 586 202" fill="none" stroke="{C["blue"]}" stroke-width="2.2" marker-end="url(#arr-blue)"/>')
    s.append(ribbon_card(590, 98, 156, 56, C["plum"], C["plum_l"], "MLX Runner", ["safetensors + prefix snap"], title_size=9.6, body_size=8.3))
    s.append(ribbon_card(590, 174, 156, 56, C["blue"], C["blue_l"], "llama.cpp Runner", ["GGUF weights + Metal"], title_size=9.6, body_size=8.3))

    # Right: 3D Content-Addressed Blob Store Cylinder
    s.append(f'<line x1="746" y1="126" x2="788" y2="148" stroke="{C["gold_d"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-gold)"/>')
    s.append(f'<line x1="746" y1="202" x2="788" y2="178" stroke="{C["gold_d"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-gold)"/>')
    s.append(cylinder_store(792, 102, 152, 122, C["gold_l"], "#FCE8B2", C["gold_d"]))
    s.append(multiline_text(868, 142, ["~/.ollama/models", "Content-Addressed", "manifests/<host>/...", "blobs/sha256-<hex>"],
                            size=8.5, bold_first=True, first_fill=C["gold_d"], line_h=13.5))

    # Bottom: Two explicit off-machine red egress valves!
    s.append(f'<path d="M 284 218 L 284 286 L 348 286" fill="none" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(f'<path d="M 316 218 L 316 326 L 642 326" fill="none" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#arr-red)"/>')
    s.append(stamp_verdict(480, 286, 250, 38, "EGRESS 1: ollama pull (HTTPS)", "External OCI/Ollama Registry", C["red_l"], C["red"], C["red"]))
    s.append(stamp_verdict(788, 324, 282, 40, "EGRESS 2: Cloud Model Names", "Disable with OLLAMA_NO_CLOUD=1", C["red_l"], C["red"], C["red"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig12_1() -> str:
    """9. Ch 6 (U012) — Byte-Addressable GGUF v3 Binary Memory Tape & mmap Alignment Schematic."""
    w, h = 980, 320
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "GGUF v3 Binary File Layout: Self-Describing Header & Page-Aligned Tensor Tape",
                       "Engine reads metadata header first, then mmap() maps the aligned tensor arena directly into unified memory or VRAM"))

    # Byte-offset ruler along top
    y_tape = 112
    h_tape = 76
    segs = [
        (36,  92,  C["navy"],   "#FFFFFF", "MAGIC",    "4 B: 'GGUF'",     "0x00"),
        (128, 78,  C["blue"],   "#FFFFFF", "VER",      "u32: v3",         "0x04"),
        (206, 118, C["teal"],   "#FFFFFF", "COUNTS",   "n_tensors · n_kv","0x08"),
        (324, 206, C["gold_d"], "#FFFFFF", "KV METADATA TABLE", "arch · vocab · chat_template · quant", "0x18"),
        (530, 152, C["plum"],   "#FFFFFF", "TENSOR INDEX", "name · dims · type · offset", "var"),
        (682, 54,  C["slate"],  "#FFFFFF", "PAD",      "align 32B",       "pad"),
        (736, 212, C["sage"],   "#FFFFFF", "ALIGNED TENSOR ARENA", "Q4_K_M / FP8 weights (mmap zero-copy)", "align"),
    ]
    for x, sw, fill, fg, lbl, sub, off in segs:
        s.append(f'<line x1="{x}" y1="{y_tape-14}" x2="{x}" y2="{y_tape}" stroke="{C["muted"]}" stroke-width="1.2"/>')
        s.append(f'<text x="{x+3}" y="{y_tape-18}" font-family="{FONT_MONO}" font-size="8.4" fill="{C["muted"]}">{off}</text>')
        s.append(f'<rect x="{x}" y="{y_tape}" width="{sw}" height="{h_tape}" fill="{fill}" stroke="#FFFFFF" stroke-width="2" filter="url(#sh-sm)"/>')
        s.append(f'<text x="{x+sw/2:.1f}" y="{y_tape+30}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="{9.8 if sw>85 else 8.8}" font-weight="700" fill="{fg}">{lbl}</text>')
        s.append(f'<text x="{x+sw/2:.1f}" y="{y_tape+50}" text-anchor="middle" font-family="{FONT_SANS}" font-size="{8.2 if sw>100 else 7.6}" fill="#F1F5F9">{esc(sub)}</text>')

    # Bracket underneath separating Header Read (CPU parse) vs Zero-Copy mmap Tensor Block
    s.append(f'<path d="M 38 198 V 210 H 680 V 198" fill="none" stroke="{C["navy"]}" stroke-width="2"/>')
    s.append(pill_badge(359, 224, 290, 20, "STAGE 1: SEQUENTIAL HEADER PARSE (SAFE, NO PICKLE)", C["navy_l"], C["navy"], C["navy"], size=8.6))
    s.append(f'<path d="M 738 198 V 210 H 946 V 198" fill="none" stroke="{C["sage"]}" stroke-width="2"/>')
    s.append(pill_badge(842, 224, 198, 20, "STAGE 2: ZERO-COPY mmap()", C["sage_l"], C["sage"], C["sage"], size=8.6))

    # Bottom security & performance callout strip
    s.append(ribbon_card(36, 250, 444, 52, C["navy"], C["navy_l"], "Why GGUF Loads Safely & Fast",
                         ["No Python pickle opcodes; header offsets bounds-checked before mapping tensors."], title_size=9.8, body_size=8.8))
    s.append(ribbon_card(502, 250, 446, 52, C["sage"], C["sage_l"], "Alignment Invariant (Default 32 Bytes)",
                         ["Aligned offsets let OS page cache & Metal/CUDA read tensor blocks without copying."], title_size=9.8, body_size=8.8))
    s.append("</svg>")
    return "\n".join(s)


def make_fig15_5() -> str:
    """10. Ch 7 (U015) — Multi-Client Fan-In Bracket converging into Hexagonal Pure-Python Core."""
    w, h = 980, 330
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Application Skeleton: Three Thin Front Ends Over One Pure-Python Core",
                       "Tests exercise the core directly with zero web server or GPU; swap local and platform backends via one adapter"))

    # Left: 3 thin front-end adapters
    fronts = [
        (82,  C["navy"], "1 · CLI Runner",       "Batch & terminal pipe · JSONL logs"),
        (158, C["blue"], "2 · Streamlit Web UI", "Session state tab · gatherUsageStats=false"),
        (234, C["teal"], "3 · Local HTTP API",   "Thin FastAPI/stdlib facade · SSE stream"),
    ]
    for y, col, tit, sub in fronts:
        s.append(ribbon_card(34, y, 240, 58, col, "#FFFFFF", tit, [sub], title_size=10.2, body_size=8.8))
        s.append(f'<path d="M 274 {y+29} C 324 {y+29}, 324 187, 366 187" fill="none" stroke="{col}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    # Centre: Hexagonal Pure-Python Core (no framework imports!)
    s.append(hexagon_node(492, 187, 122, 74, C["navy"], C["gold"], sw=3))
    s.append(multiline_text(492, 152, [
        "PURE-PYTHON CORE",
        "ChatSession · Prompt Builder",
        "Schema Validator · SSE Parser",
        "Audit Ledger · Pinned Templates",
        "(Zero UI or SDK lock-in)",
    ], size=9.2, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=11.0, line_h=14.8))

    # Top test probe directly into Core
    s.append(pill_badge(492, 82, 232, 22, "Tier T0 pytest Harness (Fake Transport)", C["sage"], "#FFFFFF", size=8.8))
    s.append(f'<line x1="492" y1="93" x2="492" y2="112" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')

    # Right: Clean fan-out to interchangeable OpenAI-compatible backends
    backs = [
        (106, C["plum"],   "Local Backend (Loopback)",  "MLX · llama-server · Ollama"),
        (212, C["gold_d"], "Platform AI Gateway (K8s)", "vLLM · SGLang · Virtual Key"),
    ]
    for y, col, tit, sub in backs:
        s.append(f'<path d="M 614 187 C 660 187, 666 {y+34}, 706 {y+34}" fill="none" stroke="{col}" stroke-width="2.4" marker-end="url(#arr-navy)"/>')
        s.append(ribbon_card(710, y, 238, 68, col, "#FFFFFF", tit, [sub, "Identical OpenAI /v1 contract"], title_size=10.2, body_size=8.8))
    s.append(pill_badge(660, 187, 74, 18, ".env swap", C["gold"], C["navy"], C["navy"], size=8.4))
    s.append("</svg>")
    return "\n".join(s)


def make_fig17_2() -> str:
    """11. Ch 9 (U017) — Horizontal Dual-Leg Split-Diamond Hybrid RAG Funnel with Twin Authorisation Shields."""
    w, h = 980, 330
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Authorised Hybrid RAG Pipeline: Permission Gate Before Ranking, Evidence Gate After",
                       "Every retrieval leg sees only ACL-authorised current documents; final generation verifies exact quotations or abstains"))

    # Left: 3D SQLite + ACL + Versioned Vectors store
    s.append(cylinder_store(24, 128, 126, 98, C["navy_l"], "#DCE7F7", C["navy"]))
    s.append(multiline_text(87, 166, ["SQLite + ACLs", "Current Snapshot", "Versioned Vectors"], size=8.8, bold_first=True, first_fill=C["navy"], line_h=13))

    # Gate 1: Authorisation Shield (before ranking!)
    s.append(f'<line x1="150" y1="177" x2="178" y2="177" stroke="{C["sage"]}" stroke-width="2.4" marker-end="url(#arr-sage)"/>')
    s.append(hexagon_node(236, 177, 56, 46, C["sage_l"], C["sage"]))
    s.append(icon_shield(236, 148, r=9, fill=C["sage"]))
    s.append(multiline_text(236, 171, ["ACL GATE", "Authorised", "Docs Only"], size=8.6, bold_first=True, first_fill=C["sage"], line_h=12))

    # Dual split-diamond ranking legs (BM25 lexical + Dense vectors)
    s.append(f'<path d="M 292 164 C 314 164, 318 122, 344 122" fill="none" stroke="{C["blue"]}" stroke-width="2.2" marker-end="url(#arr-blue)"/>')
    s.append(f'<path d="M 292 190 C 314 190, 318 232, 344 232" fill="none" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(ribbon_card(348, 92, 148, 60, C["blue"], C["blue_l"], "Lexical Leg (BM25)", ["Exact IDs, clauses, nums"], title_size=9.6, body_size=8.3))
    s.append(ribbon_card(348, 202, 148, 60, C["teal"], C["teal_l"], "Dense Vector Leg", ["NumPy / sqlite-vec"], title_size=9.6, body_size=8.3))

    # Converge into RRF + Reranker chevrons
    s.append(f'<path d="M 496 122 C 516 122, 518 164, 536 168" fill="none" stroke="{C["blue"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')
    s.append(f'<path d="M 496 232 C 516 232, 518 190, 536 186" fill="none" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    s.append(chevron_stage(538, 134, 134, 86, 16, C["navy_l"], C["navy"], first=True))
    s.append(multiline_text(598, 162, ["RRF + RERANK", "Reciprocal rank", "fusion + bounded", "cross-encoder"], size=8.5, bold_first=True, first_fill=C["navy"], line_h=12.2))

    s.append(chevron_stage(658, 134, 134, 86, 16, C["gold_l"], C["gold_d"]))
    s.append(multiline_text(722, 162, ["FRESH SESSION", "Stateless chat", "session (no stale", "history bleed)"], size=8.5, bold_first=True, first_fill=C["gold_d"], line_h=12.2))

    # Gate 2: Exact Quotation & Citation Check Shield -> Verdict
    s.append(f'<line x1="792" y1="177" x2="814" y2="177" stroke="{C["sage"]}" stroke-width="2.4" marker-end="url(#arr-sage)"/>')
    s.append(stamp_verdict(888, 177, 144, 82, "CITATION GATE", "Exact quote verify\n-> Cite OR Abstain", C["sage_l"], C["sage"], C["sage"]))
    s.append(icon_shield(888, 128, r=10, fill=C["sage"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig18_3() -> str:
    """12. Ch 10 (U018) — Three-Zone Governed Coding Agent Swimlane & Hexagonal Reference Monitor (ZERO crossing arrows!)."""
    w, h = 980, 415
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Governed Local Coding Agent: Untrusted Planner, Host Reference Monitor & Worktree Sandbox",
                       "Every model proposal and MCP observation crosses explicit validation, out-of-band human approval, and idempotency logging"))

    # Three crisp vertical architectural zones
    zones = [
        (20,  260, C["red_l"],  C["red"],  "ZONE 1 · UNTRUSTED PLANNER & MCP"),
        (304, 372, C["sage_l"], C["sage"], "ZONE 2 · TRUSTED HOST REFERENCE MONITOR"),
        (700, 260, C["navy_l"], C["navy"], "ZONE 3 · SCOPED EXECUTION TARGETS"),
    ]
    for zx, zw, zbg, zc, zlbl in zones:
        s.append(f'<rect x="{zx}" y="68" width="{zw}" height="328" rx="6" fill="{zbg}" stroke="{zc}" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.55"/>')
        s.append(pill_badge(zx + zw/2, 68, zw - 28, 22, zlbl, zc, "#FFFFFF", size=8.6))

    # Zone 1: Model Adapter + MCP Server
    s.append(ribbon_card(36, 98, 228, 112, C["red"], "#FFFFFF", "Local Model Adapter",
                         ["Loopback 127.0.0.1 only", "Strict JSON Schema (n=1)", "Pinned digest & sampler", "Deadline clamped"], title_size=10.2, body_size=8.6))
    s.append(ribbon_card(36, 248, 228, 124, C["gold_d"], "#FFFFFF", "MCP Server (stdio pipe)",
                         ["Spec 2025-11-25 / mcp 2.3.0", "Read-only reviewed catalogue", "SHA-256 catalogue check", "Returns untrusted_obs"], title_size=10.2, body_size=8.6))

    # Zone 2: Orchestrator -> Validator -> Approval & SQLite WAL Cylinder
    s.append(hexagon_node(490, 142, 166, 46, "#FFFFFF", C["sage"]))
    s.append(multiline_text(490, 122, ["GOVERNED ORCHESTRATOR", "Step cap · Token cap · Monotonic deadline", "Tags every external observation TAINTED"], size=8.8, bold_first=True, first_fill=C["sage"], line_h=13.5))

    s.append(f'<line x1="490" y1="188" x2="490" y2="212" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')
    s.append(ribbon_card(322, 214, 336, 66, C["navy"], "#FFFFFF", "Strict Schema & Unified-Diff Validator",
                         ["Rejects .., .git/, symlinks, binary & oversize patches", "Invalid proposals still consume step budget"], title_size=9.8, body_size=8.5))

    s.append(f'<line x1="406" y1="280" x2="406" y2="302" stroke="{C["blue"]}" stroke-width="2" marker-end="url(#arr-blue)"/>')
    s.append(ribbon_card(322, 304, 162, 78, C["blue"], C["blue_l"], "Human Approval",
                         ["Out-of-band callback", "SHA-256 bound to", "commit, files, deadline"], title_size=9.5, body_size=8.2, line_h=11.8))
    s.append(f'<line x1="484" y1="343" x2="508" y2="343" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')
    s.append(cylinder_store(512, 302, 146, 82, "#FFFFFF", C["sage_l"], C["sage"]))
    s.append(multiline_text(585, 334, ["SQLite Effect Ledger", "WAL + FULL sync", "Idempotency keys"], size=8.4, bold_first=True, first_fill=C["sage"], line_h=12.5))

    # Zone 3: Disposable Git Worktree + Supervised Test Worker
    s.append(ribbon_card(716, 102, 228, 114, C["navy"], "#FFFFFF", "Disposable Git Worktree",
                         ["Detached from pinned commit", "git apply --check then apply", "Source checkout untouched", "Removed on exit"], title_size=10.2, body_size=8.6))
    s.append(f'<line x1="830" y1="216" x2="830" y2="250" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(830, 233, 98, 16, "allowlisted tests", "#FFFFFF", C["navy"], C["navy"], size=7.8))
    s.append(ribbon_card(716, 254, 228, 120, C["teal"], "#FFFFFF", "Supervised Test Worker",
                         ["Static argv (no shell)", "Stripped env + POSIX rlimits", "Process-group kill timeout", "Bounded stdout return"], title_size=10.2, body_size=8.6))

    # Clean NON-CROSSING horizontal/curved boundary transitions!
    s.append(f'<line x1="264" y1="142" x2="322" y2="142" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(293, 124, 62, 16, "proposal", C["red_l"], C["red"], C["red"], size=7.8))

    s.append(f'<path d="M 322 262 L 266 282" fill="none" stroke="{C["gold_d"]}" stroke-width="2" marker-end="url(#arr-gold)"/>')
    s.append(f'<path d="M 264 316 C 288 316, 286 168, 322 162" fill="none" stroke="{C["gold_d"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(288, 298, 56, 15, "tainted", C["gold_l"], C["gold_d"], C["gold_d"], size=7.5))

    s.append(f'<path d="M 658 340 C 682 340, 682 162, 714 162" fill="none" stroke="{C["sage"]}" stroke-width="2.2" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(686, 248, 66, 16, "approved 1x", C["sage"], "#FFFFFF", size=7.6))
    s.append(f'<path d="M 716 306 C 688 306, 688 134, 658 134" fill="none" stroke="{C["teal"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(686, 118, 66, 16, "test log", C["teal_l"], C["teal"], C["teal"], size=7.6))
    s.append("</svg>")
    return "\n".join(s)


def make_fig27_3() -> str:
    """13. Ch 5 (U027) — Horizontal Ephemeral-Lab Timeline Rail with Clock Watchdog, Abort Pit & Promotion Seal."""
    w, h = 980, 395
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Reproducible Low-Cost Lab Lifecycle: Fail-Closed Pre-Flight, Dead-Man's Switch & Promotion",
                       "Every ephemeral GPU run enforces zero-spend pre-flight gates, hard TTL teardown, and SHA-256 provenance export"))

    # Horizontal timeline rail across top-middle
    ry = 112
    s.append(f'<line x1="88" y1="{ry}" x2="892" y2="{ry}" stroke="{C["navy_b"]}" stroke-width="5" stroke-linecap="round"/>')

    milestones = [
        (132, "01", "Pre-Flight Gate (CPU T0)", C["navy"], C["navy_l"], [
            "Block client data on free/spot", "Secret scan: 0 leaked tokens", "Compute hard TTL & alarm cap", "Cost: USD 0 on local CPU"]),
        (370, "02", "Pinned Ephemeral Launch", C["teal"], C["teal_l"], [
            "Image @sha256 (no :latest)", "Model 40-char SHA + file hash", "Ephemeral NVMe (no stale EBS)", "Arm dead-man's switch + EXIT"]),
        (610, "03", "Controlled Sweep", C["gold_d"], C["gold_l"], [
            "Fixed seed + prompt SHA-256", "Log nvidia-smi clocks & temp", "Flag DEGRADED if >= 83 C", "Idle watchdog kills <5% / 600s"]),
        (848, "04", "Flush & Self-Teardown", C["sage"], C["sage_l"], [
            "Write signed experiment_record", "Export artefacts (<5 MB) to Git", "Delete ephemeral disk on exit", "Verify USD 0 lingering burn"]),
    ]
    for mx, num, tit, col, bg, bullets in milestones:
        s.append(f'<circle cx="{mx}" cy="{ry}" r="20" fill="{col}" stroke="#FFFFFF" stroke-width="3" filter="url(#sh-sm)"/>')
        s.append(f'<text x="{mx}" y="{ry+4.5}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="12" font-weight="700" fill="#FFFFFF">{num}</text>')
        s.append(ribbon_card(mx - 108, 146, 216, 102, col, bg, tit, bullets, title_size=10.0, body_size=8.4, line_h=13.2, top_stripe=True))

    # Watchdog clock badge on Stage 3
    s.append(icon_clock(702, 92, r=11, col=C["gold_d"]))
    s.append(f'<text x="720" y="96" font-family="{FONT_HEAD}" font-size="8.6" font-weight="700" fill="{C["gold_d"]}">HARD TTL WATCHDOG</text>')

    # Bottom Left: Red Fail-Closed Abort Pit dropping from Stage 1
    s.append(f'<line x1="132" y1="248" x2="132" y2="280" stroke="{C["red"]}" stroke-width="2.6" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(174, 264, 62, 16, "REJECT", C["red"], "#FFFFFF", size=8.0))
    s.append(ribbon_card(24, 284, 444, 94, C["red"], C["red_l"], "Hard Fail-Closed Abort Paths (Zero Spend / Zero Leakage)", [
        "DATA_RESIDENCY_VIOLATION -> client data on free/spot aborted before launch",
        "SECRET_IN_RUNTIME_FLAGS / leaky notebook cell -> pre-flight scanner blocks GPU",
        "TTL_EXCEEDS_BUDGET_CAP or missing EXIT trap -> blocked before billing starts",
        "PROVENANCE_DIGEST_MISMATCH or :latest tag -> excluded from ADR evidence",
    ], title_size=9.8, body_size=8.3, line_h=13.2))

    # Bottom Right: Signed Promotion Boundary dropping from Stage 4
    s.append(f'<line x1="848" y1="248" x2="848" y2="280" stroke="{C["plum"]}" stroke-width="2.6" marker-end="url(#arr-plum)"/>')
    s.append(pill_badge(802, 264, 70, 16, "PROMOTE", C["plum"], "#FFFFFF", size=8.0))
    s.append(ribbon_card(508, 284, 448, 94, C["plum"], C["plum_l"], "Signed Promotion Airlock -> Production / Air-Gap", [
        "Only verified container digest + vLLM flags + experiment_record.json cross",
        "Saffron Ledger: Rs 140.80 sweep qualifies flags before USD 4,008/mo H100 spend",
        "Nilgiri Labs: USD 0 T4 proxy tests harness; diff quality gated on 128 GB box",
        "Aldermoor: synthetic-only validation outside -> signed manifest into Leipzig 8x H100",
    ], title_size=9.8, body_size=8.3, line_h=13.2))
    s.append("</svg>")
    return "\n".join(s)


def run_all() -> None:
    jobs = [
        (make_cover,      CUSTOM / "cover.png",          1776),
        (make_intro_arch, CUSTOM / "fig-intro-arch.png", 1600),
        (make_fig02_4,    FIGS / "ch02" / "fig02-4.png", 1600),
        (make_fig04_1,    FIGS / "ch04" / "fig04-1.png", 1600),
        (make_fig04_5,    FIGS / "ch04" / "fig04-5.png", 1600),
        (make_fig07_1,    FIGS / "ch07" / "fig07-1.png", 1600),
        (make_fig10_1,    FIGS / "ch10" / "fig10-1.png", 1600),
        (make_fig11_1,    FIGS / "ch11" / "fig11-1.png", 1600),
        (make_fig12_1,    FIGS / "ch12" / "fig12-1.png", 1600),
        (make_fig15_5,    FIGS / "ch15" / "fig15-5.png", 1600),
        (make_fig17_2,    FIGS / "ch17" / "fig17-2.png", 1600),
        (make_fig18_3,    FIGS / "ch18" / "fig18-3.png", 1600),
        (make_fig27_3,    FIGS / "ch27" / "fig27-3.png", 1600),
    ]
    for fn, out_p, width in jobs:
        render_svg(fn(), out_p, width=width)
        print(f"OK {out_p.name:20s} -> {out_p.stat().st_size:,} B")


if __name__ == "__main__":
    run_all()
