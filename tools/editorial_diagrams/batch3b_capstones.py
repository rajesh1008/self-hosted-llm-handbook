#!/usr/bin/env python3
"""Batch 3B: 4 Flagship Part VII Chapter 25 Enterprise Capstone Bespoke Editorial SVG Blueprints:
- fig104-3: Capstone 1 Loopback Fortress Shield Blueprint (Developer Workstation)
- fig107-1: RA 9, 14–16 Multi-Tenant K8s Enterprise Strata with HTTP 451 Brick Barrier
- fig109-1: RA 13 Aldermoor Leipzig Physical Air-Gap Cross-Section & Three-Shield Proof
- fig111-1: RA 20 Saffron Ledger Proportional Traffic-Flow Hybrid Estate Blueprint (Year-End Reconciled)
"""
from __future__ import annotations

from pathlib import Path
from svg_kit import (
    C, FONT_HEAD, FONT_MONO, FONT_SANS,
    chevron_stage, cylinder_store, esc, firewall_barrier, hexagon_node,
    icon_diode, icon_lock, icon_shield, multiline_text, octagon_node,
    pill_badge, render_svg, ribbon_card, stamp_verdict, svg_open, svg_title,
)

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook/workspace")
FIGS = WS / "03-figures"


def make_fig104_3() -> str:
    """Ch 25 (U104) — Loopback Fortress Shield Blueprint (Capstone 1 Developer Workstation)."""
    w, h = 980, 445
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Capstone 1 Developer Workstation: Loopback AI Sanctum & Zero-Egress Perimeter",
                       "Every runtime, hybrid RAG index, MCP server and eval gate binds strictly to 127.0.0.1 / ::1 under pf/nftables default-deny"))

    # Outer Heavy Dark-Navy Zero-Egress Perimeter Shield
    s.append(f'<rect x="18" y="66" width="738" height="362" rx="10" fill="#FFFFFF" stroke="{C["navy"]}" stroke-width="3"/>')
    s.append(pill_badge(386, 66, 516, 22, "PRIVATE DEVELOPER WORKSTATION · FILEVAULT/LUKS + pf/nftables DEFAULT-DENY", C["navy"], "#FFFFFF", size=8.4))

    # Left Column: Local Developer Surfaces & Knowledge
    s.append(ribbon_card(32, 92, 184, 82, C["slate"], C["slate_l"], "Developer Surface", [
        "IDE + Local Chat UI", "gatherUsageStats=false", "SQLite 30-day logs"
    ], title_size=9.5, body_size=8.1, line_h=13))
    s.append(ribbon_card(32, 186, 184, 82, C["gold_d"], C["gold_l"], "Personal Knowledge", [
        "Local Markdown & PDFs", "Client Policy Packs", "Whisper Turbo (RTF 0.016)"
    ], title_size=9.5, body_size=8.1, line_h=13))
    s.append(ribbon_card(32, 280, 184, 82, C["sage"], C["sage_l"], "Isolated Git Worktree", [
        "worktree/agent-sandbox", ".env & ~/.ssh blocked", "No remote git push"
    ], title_size=9.5, body_size=8.1, line_h=13))

    # Inner Royal-Blue Dotted Loopback Sanctum (127.0.0.1 / ::1)
    s.append(f'<rect x="234" y="88" width="508" height="278" rx="8" fill="{C["navy_l"]}" stroke="{C["blue"]}" stroke-width="2" stroke-dasharray="6,4" opacity="0.72"/>')
    s.append(pill_badge(488, 88, 356, 19, "LOOPBACK-ONLY AI PLANE (127.0.0.1 / ::1 · 0.0.0.0 FORBIDDEN)", C["blue"], "#FFFFFF", size=8.0))

    # Centre 3 Engines
    s.append(ribbon_card(248, 108, 226, 76, C["navy"], "#FFFFFF", "Pinned Inference Runtime", [
        "MLX (:8080) | llama-server (:9931)", "Residency Scheduler · num_parallel=1"
    ], title_size=9.4, body_size=8.0, line_h=13))
    s.append(ribbon_card(248, 194, 226, 76, C["teal"], "#FFFFFF", "Offline Hybrid RAG", [
        "Okapi BM25 + nomic-embed-text-v1.5", "RRF (k=60) + SHA-256 chunk filter"
    ], title_size=9.4, body_size=8.0, line_h=13))
    s.append(ribbon_card(248, 280, 226, 76, C["sage"], "#FFFFFF", "Sandboxed MCP Servers", [
        "mcp_filesystem · mcp_git_worktree", "mcp_pytest · Injection filter + audit"
    ], title_size=9.4, body_size=8.0, line_h=13))

    # Clean horizontal arrows left -> centre
    for ay in (146, 232, 318):
        s.append(f'<line x1="216" y1="{ay}" x2="246" y2="{ay}" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')

    # Right inside Loopback: Golden Eval Gate & Egress Verifier
    s.append(ribbon_card(496, 108, 232, 114, C["plum"], C["plum_l"], "Personal Golden Eval Gate", [
        "24-case paired suite (Code/RAG/Safe)", "Wilson 95% CI + 0 safety regressions",
        "KLD <= 0.05 nats | Switch >= +20% tok/s", "Verdict: PROMOTE / HOLD / REJECT"
    ], title_size=9.4, body_size=8.0, line_h=13.5, top_stripe=True))
    s.append(ribbon_card(496, 236, 232, 120, C["terra"], C["terra_l"], "Egress & Residency Verifier", [
        "lsof / ss loopback socket audit", "pf / nftables default-deny check",
        "Zero-packet outbound probe", "Memory ceiling check (Frameworks 1–5)"
    ], title_size=9.4, body_size=8.0, line_h=13.5, top_stripe=True))
    s.append(f'<line x1="474" y1="156" x2="494" y2="156" stroke="{C["plum"]}" stroke-width="2" marker-start="url(#arr-plum)" marker-end="url(#arr-plum)"/>')
    s.append(f'<line x1="474" y1="306" x2="494" y2="306" stroke="{C["terra"]}" stroke-width="2" marker-end="url(#arr-terra)"/>')

    # Bottom Supply-Chain Foundation Bar inside Workstation
    s.append(f'<rect x="32" y="376" width="710" height="38" rx="4" fill="{C["navy"]}"/>')
    s.append(icon_lock(52, 395, r=8, fill=C["gold"]))
    s.append(f'<text x="72" y="399" font-family="{FONT_MONO}" font-size="8.7" font-weight="700" fill="#FFFFFF">SUPPLY-CHAIN LOCK: SHA-256 weights + tokeniser + chat_template + LICENSE  |  HF_HUB_OFFLINE=1  |  OLLAMA_NO_CLOUD=1</text>')

    # Right Crimson Firewall + Blocked External Network Stamp
    s.append(firewall_barrier(770, 118, 28, 240, "DENY · 0 EGRESS PACKETS", vertical=True))
    s.append(f'<line x1="756" y1="238" x2="770" y2="238" stroke="{C["red"]}" stroke-width="2.5" stroke-dasharray="4,3"/>')
    s.append(stamp_verdict(884, 238, 154, 186, "EXTERNAL NET",
                           "(BLOCKED)\nPublic Model Hubs\nCloud LLM APIs\nTelemetry Endpoints\nGit Remotes\n0 Packets Allowed", C["red_l"], C["red"], C["red"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig107_1() -> str:
    """Ch 25 (U107) — 4-Stratum Multi-Tenant K8s Enterprise Blueprint with HTTP 451 Brick Wall (RA 9, 14–16)."""
    w, h = 980, 495
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Reference Architectures 9, 14–16: Saffron Ledger Multi-Tenant Kubernetes AI Platform",
                       "OpenAI-compatible AI Gateway, GAIE/llm-d KV-aware EPP, RDMA/NVMe GPU pools & HTTP 451 cross-jurisdiction wall"))

    # Stratum 0: 3 Business Unit Tenant Ribbons
    bus = [
        (20,  C["navy"],   C["navy_l"],  "BU-1", "Tax & Audit Ops (Critical)", ["invoice_extraction + tax_notice_triage", "IN-CONFIDENTIAL · 4.2M TPM · 1,800 RPM"]),
        (340, C["teal"],   C["teal_l"],  "BU-2", "Knowledge & Advisory",       ["knowledge_assistant + email_drafting", "IN-INTERNAL · 2.8M TPM · 3.5k prefix"]),
        (660, C["gold_d"], C["gold_l"],  "BU-3", "Eng & Legal (EU Standby)",   ["coding_assistant + contract_review EU", "EU-RESTRICTED (ADR-0002) · 3.6M TPM"]),
    ]
    for bx, col, bg, code, tit, lines in bus:
        s.append(ribbon_card(bx, 66, 300, 62, col, bg, tit, lines, num=code, title_size=9.5, body_size=8.0, line_h=12.5))
        s.append(f'<line x1="{bx+150}" y1="128" x2="{bx+150}" y2="148" stroke="{col}" stroke-width="2" marker-end="url(#arr-navy)"/>')

    # Stratum 1: Full-Width Navy/Blue Multi-Tenant AI Gateway Banner
    s.append(f'<rect x="20" y="150" width="940" height="72" rx="5" fill="{C["navy"]}" filter="url(#sh)"/>')
    s.append(f'<rect x="20" y="150" width="940" height="4.5" fill="{C["gold"]}"/>')
    s.append(multiline_text(490, 170, [
        "STRATUM 1 · MULTI-TENANT OPENAI-COMPATIBLE AI GATEWAY (RA 9 & 14 · https://ai.internal.saffronledger.example/v1)",
        "OIDC / Scoped Virtual Keys (sk-saffron-bu-*)  ·  TPM/RPM Token Buckets & USD/INR Budgets  ·  MIG 1g.10gb Guardrail Sidecar",
        "Hard Residency Guard: IN-CONFIDENTIAL -> Pune/Mumbai ONLY  |  EU-RESTRICTED -> Frankfurt ONLY  |  Cross-Jurisdiction -> HTTP 451",
    ], size=8.5, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=9.8, line_h=15.5))

    # Stratum 2: Split GAIE/EPP Scheduler (Left 62%) + EU Jurisdiction Router (Right 35%)
    s.append(f'<line x1="330" y1="222" x2="330" y2="242" stroke="{C["teal"]}" stroke-width="2.4" marker-end="url(#arr-teal)"/>')
    s.append(f'<line x1="806" y1="222" x2="806" y2="242" stroke="{C["gold_d"]}" stroke-width="2.4" marker-end="url(#arr-gold)"/>')
    s.append(ribbon_card(20, 244, 616, 86, C["teal"], C["teal_l"], "Stratum 2A · GAIE / llm-d Endpoint Picker (EPP ext-proc, Fail-Closed · RA 14)", [
        "InferencePool & InferenceModel CRDs (Critical / Standard / Sheddable) · Sheds evals before Critical TTFT > 1,200 ms",
        "Composite Score(r,p) = 1.35·S_prefix(salted) + 0.30·S_lora - 1.75·U_kv - 1.65·(Q/6)",
        "Tenant-Salted Radix Keys: sha256(tenant_id || model_id || prefix) -> 0 Cross-Tenant Prefix Timing Leaks",
    ], title_size=9.6, body_size=8.1, line_h=14.2, top_stripe=True))

    s.append(ribbon_card(654, 244, 306, 86, C["gold_d"], C["gold_l"], "Stratum 2B · EU Jurisdiction Router (RA 16)", [
        "Hard-Pinned EU Route (Zero IN/US Egress)", "ADR-0002 Standby + 48h Continuity Drills",
        "4/4 Misconfig Probes -> HTTP 451 · 0 US Parent",
    ], title_size=9.5, body_size=8.1, line_h=14.2, top_stripe=True))

    # Stratum 3: Regional GPU Clusters with BOLD HATCHED CRIMSON HTTP 451 WALL!
    s.append(f'<line x1="176" y1="330" x2="176" y2="352" stroke="{C["plum"]}" stroke-width="2.2" marker-end="url(#arr-plum)"/>')
    s.append(f'<line x1="484" y1="330" x2="484" y2="352" stroke="{C["blue"]}" stroke-width="2.2" marker-end="url(#arr-blue)"/>')
    s.append(f'<line x1="816" y1="330" x2="816" y2="352" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')

    s.append(ribbon_card(20, 354, 314, 88, C["plum"], C["plum_l"], "On-Prem Pune Sovereign DC (6x H100)", [
        "OpenTofu IaC + GPU Operator + DRA", "vLLM FP8 + MIG (3g/2g/1g/1g) · 400G IB RDMA",
        "NVMe Cache + mmap (21.8s boot) · USD 8,280/mo"
    ], title_size=9.4, body_size=8.0, line_h=13.5))
    s.append(ribbon_card(348, 354, 266, 88, C["blue"], C["blue_l"], "Mumbai Sovereign Cloud Burst", [
        "DPO-approved ap-south-1 zero-ret VPC", "100 GbE Streamer (28.15s) · Days 25–30",
        "10.88% GPU-hrs · USD 1,170/mo"
    ], title_size=9.4, body_size=8.0, line_h=13.5))

    # BOLD HATCHED CRIMSON HTTP 451 BRICK BARRIER!
    s.append(firewall_barrier(626, 354, 34, 88, "HTTP 451 BLOCK", vertical=True))

    s.append(ribbon_card(672, 354, 288, 88, C["red"], C["red_l"], "Frankfurt EU Sovereign Pool", [
        "eu-central-1 Sovereign · Gemma 4 31B FP8", "Isolated Namespace + Cosign Signed Weights",
        "48h Drill: 32 GPU-hrs ($226.80/mo) · 0 Violations"
    ], title_size=9.4, body_size=8.0, line_h=13.5))

    # Stratum 4: Cross-Cutting Governance Bedrock
    s.append(f'<rect x="20" y="454" width="940" height="28" rx="4" fill="{C["slate_l"]}" stroke="{C["navy"]}" stroke-width="1.4"/>')
    s.append(f'<text x="490" y="472" text-anchor="middle" font-family="{FONT_HEAD}" font-size="8.8" font-weight="700" fill="{C["navy"]}">CROSS-CUTTING GOVERNANCE · OTel GenAI + Prometheus/DCGM Golden Signals  |  Framework 12 Canary Gate (0%->5%->25%->50%->100%) + Auto-Rollback</text>')
    s.append("</svg>")
    return "\n".join(s)


def make_fig109_1() -> str:
    """Ch 25 (U109) — Aldermoor Leipzig Physical Air-Gap Cross-Section & Three-Shield Proof (RA 13)."""
    w, h = 980, 495
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Aldermoor Health Data GmbH (Leipzig): Sovereign Air-Gap Vault & Zero-Egress Proof (RA 13)",
                       "Outside staging twin -> dual-custodian HSM -> one-way WORM shuttle -> 5-check quarantine -> 8x H100 enclave"))

    # Left Column: Outside Staging Enclave
    s.append(f'<rect x="18" y="64" width="218" height="328" rx="6" fill="{C["slate_l"]}" stroke="{C["slate"]}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(pill_badge(127, 64, 184, 19, "OUTSIDE STAGING TWIN", C["slate"], "#FFFFFF", size=8.2))
    s.append(ribbon_card(30, 86, 194, 84, C["navy"], "#FFFFFF", "1 · Upstream OSI Sources", [
        "HF safetensors + LICENSE", "OCI digests · PyPI lock", "Offline Trivy/Grype CVE DB"
    ], title_size=9.2, body_size=7.9, line_h=12.5))
    s.append(f'<line x1="127" y1="170" x2="127" y2="188" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')
    s.append(ribbon_card(30, 190, 194, 82, C["blue"], "#FFFFFF", "2 · Twin & Merkle Root", [
        "uv.lock wheelhouse (239 MiB)", "Tokeniser + template pins", "Canonical SHA-256 Merkle"
    ], title_size=9.2, body_size=7.9, line_h=12.5))
    s.append(f'<line x1="127" y1="272" x2="127" y2="290" stroke="{C["gold_d"]}" stroke-width="2" marker-end="url(#arr-gold)"/>')
    s.append(ribbon_card(30, 292, 194, 88, C["gold_d"], C["gold_l"], "3 · Dual-Custodian HSM", [
        "Custodian A: Release HSM", "Custodian B: DPO / SecOps", "2-of-2 Ed25519 + Ticket ID"
    ], title_size=9.2, body_size=7.9, line_h=12.5))

    # Centre Column: Crimson Physical Air-Gap & Quarantine Chasm
    s.append(f'<rect x="252" y="64" width="186" height="328" rx="6" fill="{C["red_l"]}" stroke="{C["red"]}" stroke-width="2.4"/>')
    s.append(pill_badge(345, 64, 166, 19, "PHYSICAL AIR-GAP WALL", C["red"], "#FFFFFF", size=8.1))
    # Optical Diode Symbol at top crossing
    s.append(icon_diode(245, 146, r=12, fill=C["red"]))
    s.append(ribbon_card(264, 86, 162, 120, C["red"], "#FFFFFF", "One-Way WORM Shuttle", [
        "10 Gbps link · 900 MB/s", "Seed: 437.0 GB (16.2 min)", "Delta: 49.0 GB (19.8m win)", "Physical media · 0 return"
    ], title_size=9.2, body_size=7.9, line_h=13, top_stripe=True))
    s.append(f'<line x1="345" y1="206" x2="345" y2="230" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(ribbon_card(264, 232, 162, 148, C["terra"], "#FFFFFF", "5-Check Quarantine Gate", [
        "1. Pickle block (.bin/.pt)", "2. Safetensors offset check", "3. OSI-only allowlist",
        "4. 2-of-2 HSM sig verify", "5. Exact pinned manifest"
    ], title_size=9.2, body_size=7.9, line_h=14.2, top_stripe=True))

    # Crossing arrow Quarantine -> Leipzig Vault
    s.append(f'<line x1="426" y1="306" x2="454" y2="220" stroke="{C["sage"]}" stroke-width="2.6" marker-end="url(#arr-sage)"/>')

    # Right Wide Territory: Leipzig Air-Gapped Clinical Enclave
    s.append(f'<rect x="456" y="64" width="506" height="328" rx="8" fill="{C["sage_l"]}" stroke="{C["sage"]}" stroke-width="2.6"/>')
    s.append(pill_badge(709, 64, 360, 20, "LEIPZIG AIR-GAPPED CLINICAL ENCLAVE (10.42.0.0/16 · NO INTERNET)", C["sage"], "#FFFFFF", size=8.2))

    # 5-Plane Mirror Disk Cylinder (top left of vault)
    s.append(cylinder_store(470, 92, 234, 142, "#FFFFFF", C["teal_l"], C["teal"]))
    s.append(multiline_text(587, 128, [
        "FIVE-PLANE MIRROR (518.4 GiB)",
        "OCI 70.5 · Weights 353.9 GiB",
        "PyPI 13.8 · OS 69.7 · CVE 10.5",
        "*.airgap.aldermoor.internal",
    ], size=8.2, bold_first=True, first_fill=C["teal"], first_size=9.2, line_h=14.5))

    s.append(f'<line x1="704" y1="162" x2="722" y2="162" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    # 8x H100 Compute Rack (top right of vault)
    s.append(ribbon_card(724, 92, 224, 142, C["navy"], C["navy_l"], "8x H100-80GB SXM5 Node", [
        "596.05 GiB · TPP 126,650", "2x TP4 gpt-oss-120b MXFP4", "(Apache-2.0 · 360 conc. 32k)",
        "Nightly 2% batch-inv replay", "Dual-key physical cage + TPM"
    ], title_size=9.5, body_size=8.0, line_h=13.5, top_stripe=True))

    # Bottom inside Vault: WORM Audit Store Cylinder + Clinician Gateway
    s.append(f'<line x1="836" y1="234" x2="836" y2="254" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')
    s.append(ribbon_card(724, 256, 224, 122, C["sage"], "#FFFFFF", "Clinician Summary Gateway", [
        "EU AI Act Art. 50 disclosure", "Two-browser session isolation", "Bind: 10.42.10.20 / 127.0.0.1", "Mandatory clinician sign-off"
    ], title_size=9.4, body_size=8.0, line_h=13.5))
    s.append(f'<line x1="724" y1="318" x2="706" y2="318" stroke="{C["plum"]}" stroke-width="2.2" marker-end="url(#arr-plum)"/>')
    s.append(cylinder_store(470, 256, 234, 122, "#FFFFFF", C["plum_l"], C["plum"]))
    s.append(multiline_text(587, 294, [
        "HASH-CHAINED WORM AUDIT",
        "120k clinical recs/mo · 10-yr",
        "3x rep: 1,203 GiB (1,291.7 GB)",
        "18/18 EU AI Act + GDPR + ISO",
    ], size=8.1, bold_first=True, first_fill=C["plum"], first_size=9.0, line_h=13.8))

    # Bottom Three-Shield Empirical Zero-Egress Proof Banner (dark navy authority footer!)
    s.append(f'<rect x="18" y="406" width="944" height="74" rx="6" fill="{C["navy_d"]}" filter="url(#sh)"/>')
    s.append(f'<text x="490" y="423" text-anchor="middle" font-family="{FONT_HEAD}" font-size="9.2" font-weight="700" fill="{C["gold"]}">EMPIRICAL THREE-PLANE ZERO-EGRESS PROOF (VERDICT: ZERO_EGRESS_PROVEN · 72h SOAK · 120,000 REQS · 95% UCB &lt;= 24.96 ppm)</text>')
    proofs = [
        (32,  "Plane 1 · Runtime Offline Locks",   "HF_HUB_OFFLINE=1 · 4/4 honey-probes blocked"),
        (344, "Plane 2 · Host Kernel &amp; K8s NP", "nftables allow 10.42.0.0/16 · 0 ext sockets"),
        (656, "Plane 3 · Passive Optical TAP",     "18.45M packets · 0 ext bytes · SHA-256 PCAP"),
    ]
    for px, pt, pb in proofs:
        s.append(f'<rect x="{px}" y="432" width="292" height="38" rx="4" fill="#142C54" stroke="#305BA0" stroke-width="1"/>')
        s.append(icon_shield(px + 18, 451, r=9, fill=C["gold"], stroke=C["navy_d"]))
        s.append(f'<text x="{px+34}" y="447" font-family="{FONT_HEAD}" font-size="8.8" font-weight="700" fill="#FFFFFF">{pt}</text>')
        s.append(f'<text x="{px+34}" y="461" font-family="{FONT_MONO}" font-size="7.8" fill="#DCE1EB">{pb}</text>')
    s.append("</svg>")
    return "\n".join(s)


def make_fig111_1() -> str:
    """Ch 25 (U111) — Proportional Traffic-Flow Sankey-Ribbon Hybrid Estate Blueprint (RA 20 — Saffron Ledger)."""
    w, h = 980, 514
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Reference Architecture 20: Saffron Ledger End-to-End Converged Hybrid AI Estate",
                       "8 workloads, 6 GPUs + 45 M5 laptops · Steady-state USD 40,440/mo vs USD 72,000/mo commercial API (-43.8% incl. 4.5 FTEs)"))

    # Left Origins: Developer Edge + Enterprise Staff (shifted +22px for clean headroom below subtitle!)
    dy = 22
    s.append(ribbon_card(18, 72+dy, 206, 152, C["navy"], C["navy_l"], "1 · Developer Edge (45 Eng)", [
        "40x M5 Pro 48 GB · 5x M5 Max 128 GB", "Qwen3.6-35B-A3B (Q4_K_M / MLX)",
        "Absorbs 72% coding tokens locally", "OLLAMA_NO_CLOUD=1 enforced", "Amortised delta: USD 900/mo"
    ], title_size=9.5, body_size=8.0, line_h=14.2, top_stripe=True))

    s.append(ribbon_card(18, 244+dy, 206, 168, C["slate"], C["slate_l"], "2 · Enterprise Staff (900)", [
        "Knowledge RAG (180k + 12% eval)", "GST Invoices (1.2M/mo vision)",
        "Tax Notices (400k/mo · 2.2x surge)", "Meeting Audio (6,000 hrs/mo)",
        "Email (90k) · EU Contracts (6k)", "Exec Research (3.2k · PMR 6.5x)"
    ], title_size=9.5, body_size=8.0, line_h=14.0, top_stripe=True))

    # Proportional flow ribbons into Central Control Plane Hub
    s.append(f'<line x1="224" y1="{148+dy}" x2="274" y2="{148+dy}" stroke="{C["navy"]}" stroke-width="4" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(249, 130+dy, 56, 16, "28% API", C["navy"], "#FFFFFF", size=7.5))
    s.append(f'<line x1="224" y1="{328+dy}" x2="274" y2="{328+dy}" stroke="{C["slate"]}" stroke-width="6" marker-end="url(#arr-slate)"/>')
    s.append(pill_badge(249, 308+dy, 60, 16, "100% gw", C["slate"], "#FFFFFF", size=7.5))

    # Centre Column: Single Control Plane Spine
    s.append(f'<rect x="278" y="{72+dy}" width="204" height="340" rx="8" fill="{C["blue_l"]}" stroke="{C["navy"]}" stroke-width="2.4" filter="url(#sh-sm)"/>')
    s.append(f'<rect x="278" y="{72+dy}" width="204" height="32" rx="8" fill="{C["navy"]}"/>')
    s.append(f'<rect x="278" y="{92+dy}" width="204" height="12" fill="{C["navy"]}"/>')
    s.append(f'<text x="380" y="{93+dy}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="#FFFFFF">3 · SINGLE CONTROL PLANE</text>')
    s.append(multiline_text(290, 122+dy, [
        "Saffron AI Gateway (HA K8s)", "• mTLS identity & token budgets", "• Confidence cascade:",
        "   - 28% coding escalations", "   - 6% hard RAG escalations", "• EU region-pinning router",
        "• Per-request audit & FinOps", "", "DLP & Zero-Egress Gate", "• Blocks unapproved outbound",
        "• 0 egress leaks in Year 1", "", "Signed Model Registry", "• sha256 + tensor-table lock",
        "• Net + Storage: USD 2,450/mo"
    ], size=8.2, anchor="start", bold_first=True, first_fill=C["navy"], line_h=13.5))

    # Top sweeping amber arc cleanly BELOW subtitle!
    s.append(f'<path d="M 380 {72+dy} C 480 {48+dy}, 720 {48+dy}, 848 {70+dy}" fill="none" stroke="{C["terra"]}" stroke-width="2.8" marker-end="url(#arr-terra)"/>')
    s.append(pill_badge(630, 52+dy, 206, 17, "100% EU Contracts & Exec Research", C["terra"], "#FFFFFF", size=7.8))

    # Middle-Right: 3 Self-Hosted GPU Pools
    pools = [
        (78+dy,  C["teal"], C["teal_l"], "4A · RAG Pool (2x H100 80 GB)", [
            "74.51 GiB/GPU · Active-Active FP8", "Qdrant/pgvector + Redis SemCache",
            "knowledge_assistant (94% local)", "Mean 54% / Peak 83% · USD 3,431/mo"
        ], "94%", 6),
        (196+dy, C["sage"], C["sage_l"], "4B · Vision Pool (2x L40S 48 GB)", [
            "44.70 GiB/GPU · Guided JSON FP8", "Gemma 4 31B / 26B-A4B Vision",
            "invoice_extraction (100% local)", "0% schema retries · USD 1,387/mo"
        ], "100%", 7),
        (314+dy, C["blue"], C["blue_l"], "4C · Multi-LoRA & Batch (2x L40S)", [
            "Shared Pool · Off-Peak Whisper", "tax_notice_triage (base load)",
            "meeting_summaries + email_drafting", "0% overflow base · USD 1,387/mo"
        ], "Base", 5),
    ]
    for py, col, bg, tit, lines, plbl, sw in pools:
        s.append(f'<line x1="482" y1="{py+48}" x2="530" y2="{py+48}" stroke="{col}" stroke-width="{sw}" marker-end="url(#arr-teal)"/>')
        s.append(pill_badge(506, py + 28, 44, 15, plbl, col, "#FFFFFF", size=7.4))
        s.append(ribbon_card(534, py, 200, 98, col, bg, tit, lines, title_size=9.1, body_size=7.9, line_h=13.2, top_stripe=True))

    # Far Right: Selective Commercial APIs & Burst
    comms = [
        (78+dy,  C["gold_d"], C["gold_l"], "5A · Retained Frontier APIs", [
            "Retained on Commercial by design:", "contract_review (100% EU · g*=0.12pp)",
            "executive_research (PMR 6.5x)", "Direct API spend: USD 7,974/mo"
        ]),
        (196+dy, C["terra"],  C["terra_l"],"5B · Selective Escalation", [
            "Gateway cascade to Frontier:", "coding_assistant (28%: USD 6,377/mo)",
            "knowledge_assistant (6%: USD 1,664)", "High-value hard queries only"
        ]),
        (314+dy, C["red"],    C["red_l"],  "5C · Burst & EU Standby", [
            "tax_notice Days 25–31 2.2x burst", "(USD 210/mo serverless burst)",
            "ADR-0002 EU 4-day standby drill", "Combined: USD 470/mo"
        ]),
    ]
    for cy, col, bg, tit, lines in comms:
        s.append(ribbon_card(768, cy, 194, 98, col, bg, tit, lines, title_size=9.1, body_size=7.9, line_h=13.2, top_stripe=True))

    s.append(f'<path d="M 734 {150+dy} L 766 {220+dy}" fill="none" stroke="{C["terra"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-terra)"/>')
    s.append(pill_badge(750, 174+dy, 48, 15, "6% RAG", C["terra_l"], C["terra"], C["terra"], size=7.2))
    s.append(f'<line x1="734" y1="{362+dy}" x2="766" y2="{362+dy}" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(750, 344+dy, 44, 15, "Surge", C["red_l"], C["red"], C["red"], size=7.2))

    # Bottom Governance & Staffing Economics Bar
    s.append(f'<rect x="18" y="{426+dy}" width="944" height="50" rx="5" fill="{C["navy"]}"/>')
    s.append(multiline_text(490, 445+dy, [
        "PLATFORM & INFERENCE ENGINEERING TEAM (4.5 FTE FULLY LOADED = USD 14,400/MO)  +  ALL 12 DECISION FRAMEWORKS UNIFIED",
        "F1 Token Bill · F2 Decision Ledger · F3 Sovereignty · F4 Memory · F5 Capacity · F6 Golden Set · F7 Ladder · F8 Specialise · F9 Quant · F10 Route · F11 Full $/Mtok · F12 Rollout",
    ], size=8.1, fill="#DCE1EB", bold_first=True, first_fill="#FCAA05", first_size=9.0, line_h=16))
    s.append("</svg>")
    return "\n".join(s)


def run_all() -> None:
    jobs = [
        (make_fig104_3, FIGS / "ch104" / "fig104-3.png"),
        (make_fig107_1, FIGS / "ch107" / "fig107-1.png"),
        (make_fig109_1, FIGS / "ch109" / "fig109-1.png"),
        (make_fig111_1, FIGS / "ch111" / "fig111-1.png"),
    ]
    for fn, out_p in jobs:
        render_svg(fn(), out_p, width=1600)
        print(f"OK {out_p.name:16s} -> {out_p.stat().st_size:,} B")


if __name__ == "__main__":
    run_all()
