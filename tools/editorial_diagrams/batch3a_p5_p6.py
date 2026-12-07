#!/usr/bin/env python3
"""Batch 3A: 11 genuinely unique bespoke editorial SVG diagrams for Parts V–VI (Ch 19–23):
fig76-1, fig79-1, fig81-1, fig85-1, fig87-1, fig88-1, fig89-2, fig90-1, fig91-2, fig96-3, fig100-1.
Every diagram uses its own distinct architectural metaphor, zero boilerplate boxes, zero collisions.
"""
from __future__ import annotations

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


def make_fig76_1() -> str:
    """Ch 19 (U076) — Metro/Subway Control Plane & Three Well-Lit Rail Lines (llm-d)."""
    w, h = 980, 470
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "llm-d Kubernetes Distributed Inference Control Plane & Three Well-Lit Paths",
                       "Open-source composition: Gateway API Inference Extension (Envoy + EPP) · vLLM Workers · NIXL KV Fabric · LeaderWorkerSet"))

    # Top Grand Central Control Station bar
    s.append(ribbon_card(20, 68, 184, 78, C["slate"], C["slate_l"], "Client Workloads",
                         ["Interactive RAG, Coding,", "Batch Triage (Multi-Tenant)"], title_size=10.2, body_size=8.6, top_stripe=True))
    s.append(f'<line x1="204" y1="107" x2="254" y2="107" stroke="{C["navy"]}" stroke-width="2.4" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(229, 93, 46, 15, "HTTP/2", C["navy_l"], C["navy"], C["navy"], size=7.6))

    s.append(octagon_node(366, 107, 108, 40, C["navy"], C["gold"], sw=2.6))
    s.append(multiline_text(366, 94, ["ENVOY DATA PLANE", "HTTPRoute + InferencePool", "Streaming SSE Backpressure"],
                            size=8.6, fill="#DCE1EB", bold_first=True, first_fill="#FFFFFF", first_size=9.8, line_h=12.8))

    s.append(f'<line x1="474" y1="107" x2="544" y2="107" stroke="{C["teal"]}" stroke-width="2.4" marker-start="url(#arr-teal)" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(509, 91, 56, 15, "ext-proc", C["teal"], "#FFFFFF", size=7.8))

    s.append(ribbon_card(548, 66, 410, 82, C["teal"], C["teal_l"], "EPP Inference Scheduler (gRPC :9002)", [
        "1. Flow Control: Priority Bands + DRR Fairness + HTTP 429 Load Shedding",
        "2. KV-Event Indexer: ZMQ / NATS BlockStored & BlockRemoved streams",
        "3. Composite Scorer: Prefix Hit + Free KV + Queue Depth + LoRA Affinity",
    ], title_size=10.2, body_size=8.5, line_h=13.5, top_stripe=True))

    # Sweeping curved subway rail tracks from Envoy down to the 3 Well-Lit Corridors!
    tracks = [
        (170, C["teal"],   "teal", "Path 1"),
        (490, C["terra"],  "terra","Path 2"),
        (810, C["plum"],   "plum", "Path 3"),
    ]
    for tx, col, cname, _ in tracks:
        s.append(f'<path d="M 366 147 C 366 176, {tx} 162, {tx} 192" fill="none" stroke="{col}" stroke-width="3.2" marker-end="url(#arr-{cname})"/>')

    # Three distinct Well-Lit Rail Corridors (clean generous widths — ZERO text collision!)
    corridors = [
        (20,  C["teal"],  C["teal_l"],  "WELL-LIT PATH 1", "Intelligent Inference Scheduling",
         "2–8+ GPUs · Standard Eth · 0.4 FTE",
         [("vLLM Replica Pods (1..N)", "PagedAttention + APC Prefix Cache · Multi-LoRA"),
          ("KV-Event Publisher", "Emits prefix block hash deltas -> EPP Indexer")],
         ["Shared system / RAG prefixes", "Skewed multi-tenant bursts", "Saffron Q2 (4x H100) & Aldermoor (2x TP4)"]),
        (340, C["terra"], C["terra_l"], "WELL-LIT PATH 2", "Prefill / Decode Disaggregation",
         "8+ GPUs · >=100G RDMA · 1.0 FTE",
         [("Prefill Pool (P)  ->  Decode Pool (D)", "Compute-bound P + zero-stall D sidecar"),
          ("NIXL High-Speed KV Fabric", "Async GPU-to-GPU RDMA / RoCEv2 / IB")],
         ["Long prompts (9k–32k) + strict ITL", "Eliminates chunked-prefill stalls", "Saffron Q4 (12x H100 200G); no 25G TCP"]),
        (660, C["plum"],  C["plum_l"],  "WELL-LIT PATH 3", "Wide Expert-Parallelism (Wide-EP)",
         "16–64+ GPUs · >=200G IB/RoCE · 2.0+ FTE",
         [("LeaderWorkerSet (LWS) Gangs", "Rank-0 Leader + RecreateGroupOnPodRestart"),
          ("DP-Attention + DeepEP + EPLB", "NVLink Intra + IBGDA Inter · Skew balance")],
         ["Frontier sparse MoE (671B–1T+)", "Exceeds single-node HBM / TP wall", "Requires standby LWS gang for A^M"]),
    ]
    for cx, col, bg, badge, tit, meta, stations, wins in corridors:
        cw = 300
        # Corridor outer frame with thick top coloured metro band
        s.append(f'<rect x="{cx}" y="196" width="{cw}" height="256" rx="6" fill="{bg}" stroke="{col}" stroke-width="2" opacity="0.55"/>')
        s.append(f'<rect x="{cx}" y="196" width="{cw}" height="44" rx="6" fill="{col}"/>')
        s.append(f'<rect x="{cx}" y="226" width="{cw}" height="14" fill="{col}"/>')
        s.append(f'<text x="{cx+12}" y="213" font-family="{FONT_HEAD}" font-size="8.6" font-weight="700" letter-spacing="1" fill="#FECF73">{badge}</text>')
        s.append(f'<text x="{cx+12}" y="231" font-family="{FONT_HEAD}" font-size="11.2" font-weight="700" fill="#FFFFFF">{esc(tit)}</text>')
        s.append(f'<text x="{cx+cw/2:.1f}" y="255" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" font-weight="700" fill="{col}">{esc(meta)}</text>')
        # Vertical metro rail line connecting stations inside corridor
        s.append(f'<line x1="{cx+22}" y1="274" x2="{cx+22}" y2="356" stroke="{col}" stroke-width="3"/>')
        for j, (st_t, st_b) in enumerate(stations):
            sy = 266 + j * 54
            s.append(f'<circle cx="{cx+22}" cy="{sy+18}" r="6.5" fill="#FFFFFF" stroke="{col}" stroke-width="3"/>')
            s.append(f'<rect x="{cx+36}" y="{sy}" width="{cw-48}" height="44" rx="3" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')
            s.append(f'<text x="{cx+46}" y="{sy+17}" font-family="{FONT_HEAD}" font-size="9.5" font-weight="700" fill="{col}">{esc(st_t)}</text>')
            s.append(f'<text x="{cx+46}" y="{sy+33}" font-family="{FONT_SANS}" font-size="8.3" fill="{C["ink"]}">{esc(st_b)}</text>')
        # Bottom "When It Wins" stamp card
        s.append(ribbon_card(cx + 12, 376, cw - 24, 66, col, "#FFFFFF", "When It Wins", wins, title_size=9.2, body_size=8.1, line_h=12.0))
    s.append("</svg>")
    return "\n".join(s)


def make_fig79_1() -> str:
    """Ch 19 (U079) — Tri-Zone Sovereign Territory Blueprint Map (India · EU · Air-Gap)."""
    w, h = 980, 490
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Multi-Region & Hybrid Sovereign LLM Estate: Hub Control & Three Isolated Territories",
                       "Control hub holds digests and OTel metadata only (zero prompt payloads); cross-border failover hard-blocked"))

    # Top Hub Control Satellite Bar
    s.append(f'<rect x="20" y="64" width="940" height="86" rx="6" fill="{C["navy"]}" filter="url(#sh)"/>')
    s.append(f'<text x="34" y="82" font-family="{FONT_HEAD}" font-size="9.5" font-weight="700" letter-spacing="1.2" fill="{C["gold"]}">GLOBAL HUB CONTROL, CATALOGUE &amp; GOVERNANCE PLANE (ZERO PROMPT PAYLOADS)</text>')
    hubs = [
        ("GitOps Hub (Argo/Flux)", "Waves 0–4 · @sha256 pins"),
        ("Signed OCI Registry",    "Weights + Cosign + offline"),
        ("Unified Catalogue",      "K8s + Neocloud + 45 Macs"),
        ("Telemetry & SLO Hub",    "OTel metadata only (no text)"),
    ]
    for i, (ht, hb) in enumerate(hubs):
        hx = 32 + i * 232
        s.append(f'<rect x="{hx}" y="90" width="220" height="48" rx="3" fill="#102A5C" stroke="#3B69C4" stroke-width="1.2"/>')
        s.append(f'<text x="{hx+10}" y="108" font-family="{FONT_HEAD}" font-size="9.6" font-weight="700" fill="#FFFFFF">{esc(ht)}</text>')
        s.append(f'<text x="{hx+10}" y="125" font-family="{FONT_SANS}" font-size="8.4" fill="#DCE1EB">{esc(hb)}</text>')

    # Downward digest sync arrows
    s.append(f'<line x1="220" y1="150" x2="220" y2="184" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(144, 167, 118, 16, "GitOps + OCI Pull", C["teal_l"], C["teal"], C["teal"], size=7.8))
    s.append(f'<line x1="728" y1="150" x2="728" y2="184" stroke="{C["plum"]}" stroke-width="2.2" marker-end="url(#arr-plum)"/>')
    s.append(pill_badge(640, 167, 134, 16, "Signed Digest Sync", C["plum_l"], C["plum"], C["plum"], size=7.8))
    s.append(f'<line x1="860" y1="184" x2="860" y2="152" stroke="{C["slate"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-slate)"/>')
    s.append(pill_badge(906, 167, 94, 16, "OTel Metadata", C["slate_l"], C["slate"], C["slate"], size=7.6))

    # Left Territory: INDIA RESIDENCY ZONE
    s.append(f'<rect x="20" y="188" width="438" height="284" rx="8" fill="{C["teal_l"]}" stroke="{C["teal"]}" stroke-width="2" stroke-dasharray="6,4" opacity="0.7"/>')
    s.append(pill_badge(239, 188, 330, 20, "INDIA RESIDENCY BOUNDARY (IN · COMPULSION: {IN})", C["teal"], "#FFFFFF", size=8.4))
    s.append(ribbon_card(34, 210, 410, 62, C["navy"], "#FFFFFF", "India Multi-Cluster Ingress & Residency Gateway",
                         ["GeoDNS/Anycast L7 -> IN zero-retention filter -> Owned-first scorer · mTLS/SPIFFE"], title_size=9.8, body_size=8.4))
    s.append(ribbon_card(34, 284, 198, 86, C["teal"], "#FFFFFF", "Mumbai K8s (Primary)",
                         ["10x H100 (N+1 sized)", "Regional OCI mirror + P2P", "vLLM prefix cache (60%)"], title_size=9.6, body_size=8.2, line_h=12.5))
    s.append(ribbon_card(246, 284, 198, 86, C["blue"], "#FFFFFF", "Pune K8s (Active-Active)",
                         ["10x H100 (N+1 survivor)", "5.2 ms RTT to Mumbai", "HQ + DR failover target"], title_size=9.6, body_size=8.2, line_h=12.5))
    s.append(f'<line x1="232" y1="327" x2="245" y2="327" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')
    s.append(ribbon_card(34, 382, 198, 78, C["gold_d"], C["gold_l"], "India Neocloud Burst",
                         ["Month-end 2.2x (util>=85%)", "USD 4.50/GPU-hr (144 h)", "Zero-retention IN SLA"], title_size=9.4, body_size=8.1, line_h=12))
    s.append(ribbon_card(246, 382, 198, 78, C["sage"], "#FFFFFF", "Hybrid Edge & Laptops",
                         ["Saffron: 45 M5 Pro/Max", "Nilgiri: 128 GB desk-side", "OLLAMA_NO_CLOUD=1"], title_size=9.4, body_size=8.1, line_h=12))

    # Centre BOLD HATCHED CRIMSON RESIDENCY FIREWALL WALL
    s.append(firewall_barrier(470, 188, 34, 284, "NO CROSS-BORDER DATA SPILLOVER", vertical=True))

    # Right Top Territory: EU SOVEREIGN ZONE
    s.append(f'<rect x="516" y="188" width="444" height="142" rx="8" fill="{C["plum_l"]}" stroke="{C["plum"]}" stroke-width="2" stroke-dasharray="6,4" opacity="0.75"/>')
    s.append(pill_badge(738, 188, 340, 20, "EU SOVEREIGN BOUNDARY (EU · NO US COMPULSION)", C["plum"], "#FFFFFF", size=8.4))
    s.append(ribbon_card(530, 208, 416, 46, C["plum"], "#FFFFFF", "EU Sovereign Gateway (Fail-Closed Residency Wall)",
                         ["Blocks cross-border failover to IN or US even during Frankfurt outage"], title_size=9.5, body_size=8.2))
    s.append(ribbon_card(530, 262, 202, 58, C["navy"], "#FFFFFF", "Frankfurt Sovereign K8s",
                         ["Saffron EU contracts (40%)"], title_size=9.4, body_size=8.2))
    s.append(ribbon_card(744, 262, 202, 58, C["blue"], "#FFFFFF", "EU-West Standby K8s",
                         ["ADR-0002 4-day exit · N+1"], title_size=9.4, body_size=8.2))

    # Right Bottom Territory: AIR-GAPPED ENCLAVE VAULT
    s.append(f'<rect x="516" y="346" width="444" height="126" rx="8" fill="{C["red_l"]}" stroke="{C["red"]}" stroke-width="2.2"/>')
    s.append(pill_badge(738, 346, 338, 20, "AIR-GAPPED ENCLAVE (ALDERMOOR LEIPZIG · 0 EGRESS)", C["red"], "#FFFFFF", size=8.3))
    s.append(ribbon_card(530, 368, 190, 92, C["red"], "#FFFFFF", "One-Way Transfer Diode",
                         ["Offline OCI bundle + sha256", "OSI-only licence gate", "Pinned wheelhouse + lock"], title_size=9.4, body_size=8.1, line_h=12))
    s.append(icon_diode(736, 414, r=12, fill=C["red"]))
    s.append(ribbon_card(758, 368, 188, 92, C["sage"], "#FFFFFF", "Leipzig 8x H100 Node",
                         ["2x 4-GPU replicas (360 ctx)", "10,483 tok/s ceiling", "HF_HUB_OFFLINE=1 · PHI"], title_size=9.4, body_size=8.1, line_h=12))
    s.append("</svg>")
    return "\n".join(s)


def make_fig81_1() -> str:
    """Ch 20 (U081) — Conveyor-Chevron AI Gateway Loop & Three-Way Railway Traffic Switch."""
    w, h = 980, 445
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Saffron Ledger OpenAI-Compatible AI Gateway: Synchronous Conveyor & Async Audit Plane",
                       "Single policy boundary spanning heterogeneous self-hosted engines (vLLM, SGLang, llama.cpp, MLX) and approved fallbacks"))

    # Left: Internal Apps Origin
    s.append(ribbon_card(18, 92, 134, 212, C["slate"], C["slate_l"], "Internal Apps", [
        "tax_notice_triage", "invoice_extraction", "contract_review (EU)", "ask_policy", "coding_assistant", "", "Scoped Virtual Keys", "(sk-sl-...)"
    ], title_size=9.8, body_size=8.3, line_h=14.2, top_stripe=True))

    # Central Gateway Enclosure
    s.append(f'<rect x="176" y="72" width="546" height="256" rx="8" fill="#F9FBFE" stroke="{C["blue"]}" stroke-width="2" stroke-dasharray="6,4"/>')
    s.append(pill_badge(449, 72, 336, 20, "AI GATEWAY DATA PLANE (ACTIVE-ACTIVE · ZERO-COPY SSE)", C["blue"], "#FFFFFF", size=8.4))

    # Forward Conveyor: 4 Interlocking Chevrons (1 -> 2 -> 3 -> 4)
    fwd = [
        ("1 · FACADE",    "/v1/chat, /embed", "SHA-256 key scope", C["blue_l"], C["blue"]),
        ("2 · POLICY",    "PII/Egress hook",  "Fail-closed guard", C["gold_l"], C["gold_d"]),
        ("3 · BUDGET",    "RPM/TPM reserve",  "429/402 pre-GPU",   C["red_l"],  C["red"]),
        ("4 · ROUTER",    "90/10 canary",     "Egress intersect",  C["sage_l"], C["sage"]),
    ]
    for i, (t, l1, l2, bg, col) in enumerate(fwd):
        cx = 186 + i * 130
        s.append(chevron_stage(cx, 96, 136, 86, 14, bg, col, first=(i == 0)))
        tx = cx + 62 + (6 if i > 0 else 0)
        s.append(multiline_text(tx, 122, [t, l1, l2], size=8.5, bold_first=True, first_fill=col, first_size=9.4, line_h=14))

    s.append(f'<line x1="152" y1="139" x2="184" y2="139" stroke="{C["navy"]}" stroke-width="2.4" marker-end="url(#arr-navy)"/>')

    # Return Conveyor: 6 Reconciler -> 5 SSE Normaliser -> back to Internal Apps
    s.append(ribbon_card(458, 212, 248, 96, C["navy"], C["navy_l"], "6 · Reconciler & Budget Ledger", [
        "delta = actual_tokens - reserved_tokens", "Refunds unused max_tokens to TPM bucket", "Settles actual USD (cached + reasoning)"
    ], title_size=9.6, body_size=8.2, line_h=13.5))
    s.append(f'<line x1="458" y1="260" x2="432" y2="260" stroke="{C["plum"]}" stroke-width="2.4" marker-end="url(#arr-plum)"/>')
    s.append(ribbon_card(188, 212, 240, 96, C["plum"], C["plum_l"], "5 · SSE Normaliser & Error Map", [
        "vLLM/SGLang/llama.cpp/MLX -> OpenAI SSE", "Maps 400/429/503/504 canonically", "Zero-copy stream (X-Accel-Buffering: no)"
    ], title_size=9.6, body_size=8.2, line_h=13.5))
    s.append(f'<path d="M 188 260 L 154 260" fill="none" stroke="{C["plum"]}" stroke-width="2.4" marker-end="url(#arr-plum)"/>')

    # Right: Three-Way Railway Switch to Downstream Backends
    targets = [
        (74,  C["sage"], C["sage_l"], "Internal Self-Hosted (Pune/BLR)", ["vLLM (gpt-oss-120b, Gemma 4)", "SGLang canary · llama.cpp · MLX"], "Internal"),
        (168, C["blue"], C["blue_l"], "EU Sovereign Partition",          ["Frankfurt ADR-0002 standby", "EU-client contracts ONLY"], "EU Pin"),
        (260, C["red"],  C["red_l"],  "Approved US Fallback",            ["Zero-retention commercial API", "Blocked for PII & EU keys"], "Fallback"),
    ]
    for ty, col, bg, tit, lines, elbl in targets:
        s.append(ribbon_card(764, ty, 198, 76, col, bg, tit, lines, title_size=9.2, body_size=8.0, line_h=12.5))
        s.append(f'<path d="M 712 139 C 738 139, 738 {ty+38}, 762 {ty+38}" fill="none" stroke="{col}" stroke-width="2.2" marker-end="url(#arr-{"red" if col==C["red"] else ("blue" if col==C["blue"] else "sage")})"/>')
    s.append(pill_badge(738, 102, 48, 14, "Local", C["sage"], "#FFFFFF", size=7.2))
    s.append(pill_badge(738, 182, 44, 14, "EU Pin", C["blue"], "#FFFFFF", size=7.2))
    s.append(pill_badge(738, 254, 48, 14, "Overflow", C["red"], "#FFFFFF", size=7.2))

    # Return usage loop from Backends -> Step 6
    s.append(f'<path d="M 764 294 L 708 274" fill="none" stroke="{C["navy"]}" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-navy)"/>')

    # Bottom: Off-Critical-Path Async Control, Redis & Audit Ledger Bar
    s.append(f'<line x1="308" y1="308" x2="308" y2="356" stroke="{C["terra"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-terra)"/>')
    s.append(f'<line x1="582" y1="308" x2="582" y2="356" stroke="{C["terra"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-terra)"/>')
    s.append(pill_badge(362, 340, 82, 15, "Audit Events", C["terra_l"], C["terra"], C["terra"], size=7.6))
    s.append(pill_badge(646, 340, 96, 15, "Redis & Shadow", C["terra_l"], C["terra"], C["terra"], size=7.6))
    s.append(ribbon_card(176, 360, 786, 66, C["terra"], C["terra_l"], "Async Control, Shared State & Compliance Plane (Strictly Off Critical Path)", [
        "Immutable SHA-256 Hash-Chained Audit Log (metadata & cost only; zero raw prompt/reply bodies)",
        "Shared Redis Rate-Limit/Budget Store (+ local degraded bucket fallback)  ·  Async Shadow Evaluation Sink",
    ], title_size=9.8, body_size=8.4, line_h=14))
    s.append("</svg>")
    return "\n".join(s)


def make_fig85_1() -> str:
    """Ch 19 (U085) — Two-Track Zero-Code .env Switchboard Blueprint (Developer Experience)."""
    w, h = 980, 415
    s = [svg_open(w, h, bg="#FFFFFF", pattern="grid")]
    s.append(svg_title(w, "Internal LLM Platform Developer Experience: Zero-Code Local-to-Production Parity",
                       "One OpenAI-compatible SDK (Python / TypeScript / Go) flips cleanly between local and K8s endpoints via .env only"))

    # Top Self-Service Control Plane Ribbon (4 numbered pillars)
    s.append(f'<rect x="20" y="68" width="940" height="126" rx="6" fill="{C["slate_l"]}" stroke="{C["navy_b"]}" stroke-width="1.6" stroke-dasharray="5,4"/>')
    s.append(pill_badge(194, 68, 300, 20, "SELF-SERVICE DEVELOPER CONTROL PLANE", C["navy"], "#FFFFFF", size=8.6))
    pillars = [
        ("01", "Model Catalogue", C["navy"],  ["Versioned alias (:v1, :v2)", "Pinned weights/tok SHA-256", "TTFT/TPOT SLO & USD/Mtok", "OSI & residency clearance"]),
        ("02", "Live Playground", C["teal"],  ["Token & INR/USD live cost", "Prefix-cache hit preview", "SLO breach warnings", "Cheaper route suggestions"]),
        ("03", "Self-Service Keys",C["gold_d"],["Instant dev/staging keys", "Hard USD + RPM/TPM caps", "Auto-TTL (14d / 30d / 90d)", "DPO queue for EU/PHI"]),
        ("04", "Lifecycle & Codemods",C["terra"],["60d / 90d sunset CI gate", "RFC 8594/9745 headers", "Automated AST codemods", "Dynamic call-site flags"]),
    ]
    for i, (num, tit, col, lines) in enumerate(pillars):
        s.append(ribbon_card(32 + i * 232, 86, 220, 96, col, "#FFFFFF", tit, lines, num=num, title_size=9.8, body_size=8.2, line_h=12.6, top_stripe=True))

    # Downward policy feeds
    s.append(f'<line x1="364" y1="194" x2="364" y2="236" stroke="{C["navy"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(446, 215, 148, 16, "Catalogue + Parity CI", C["navy_l"], C["navy"], C["navy"], size=7.8))
    s.append(f'<line x1="654" y1="194" x2="654" y2="236" stroke="{C["teal"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(744, 215, 162, 16, "Keys, Budgets & Sunsets", C["teal_l"], C["teal"], C["teal"], size=7.8))

    # Bottom Data Rail with Prominent Gold .env Switchboard!
    s.append(ribbon_card(20, 240, 206, 152, C["slate"], "#FFFFFF", "Laptop / Desk-Side", [
        "MacBook Pro M5 Pro/Max", "or Nilgiri 128 GB Box", "llama-server / MLX / Ollama", "OPENAI_BASE_URL=", "http://127.0.0.1:9931/v1", "MODEL=...:v2-local"
    ], title_size=9.8, body_size=8.2, line_h=14.2))

    # .env local toggle badge
    s.append(f'<line x1="226" y1="316" x2="274" y2="316" stroke="{C["navy"]}" stroke-width="2.4" stroke-dasharray="5,3" marker-start="url(#arr-navy)"/>')
    s.append(pill_badge(250, 294, 62, 18, ".env.local", C["navy_l"], C["navy"], C["navy"], size=7.8))

    # Centre Application Codebase Hub (highlighted gold switch!)
    s.append(ribbon_card(276, 240, 224, 152, C["navy"], C["navy_l"], "Application Codebase", [
        "Standard OpenAI SDK only", "(Python / TypeScript / Go)", "Zero vendor URLs in code", "Parity CI check (Score 100)", "Swap .env.local <-> .env.prod", "with ZERO code edits"
    ], title_size=10.2, body_size=8.4, line_h=14.2, top_stripe=True))

    # .env platform toggle switch!
    s.append(f'<line x1="500" y1="316" x2="564" y2="316" stroke="{C["teal"]}" stroke-width="3" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(532, 292, 76, 20, ".env.prod", C["gold"], C["navy"], C["navy"], size=8.4))

    s.append(ribbon_card(566, 240, 206, 152, C["teal"], C["teal_l"], "Envoy AI Gateway (K8s)", [
        "ai.internal.saffronledger", "Virtual-key auth & quota", "Dialect normalisation", "RFC 8594 sunset headers", "WCR / CPCT / LAAR logs", "Zero-retention enforcement"
    ], title_size=9.8, body_size=8.2, line_h=14.2, top_stripe=True))

    s.append(f'<line x1="772" y1="316" x2="800" y2="316" stroke="{C["gold_d"]}" stroke-width="2.6" marker-end="url(#arr-gold)"/>')
    s.append(ribbon_card(802, 240, 158, 152, C["gold_d"], C["gold_l"], "Serving Pools", [
        "Pune K8s GPUs:", "vLLM / SGLang triage,", "drafter, invoice-vision", "", "EU / Air-Gap:", "Frankfurt & Leipzig"
    ], title_size=9.8, body_size=8.2, line_h=14.2, top_stripe=True))
    s.append("</svg>")
    return "\n".join(s)


def make_fig87_1() -> str:
    """Ch 21 (U087) — Threat-Surface Zone Blueprint with Crimson Adversary Pins (A1–A5) & 9-Asset Strip."""
    w, h = 980, 490
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Self-Hosted Threat Model: Nine Asset Classes, Five Adversaries & Eight Trust Boundaries",
                       "Self-hosting eliminates commercial vendor custody (TB-2) while introducing four operational trust boundaries (TB-4 to TB-7)"))

    # Top Band: Baseline T0-API (Commercial Managed API)
    s.append(f'<rect x="20" y="64" width="940" height="72" rx="6" fill="{C["slate_l"]}" stroke="{C["slate"]}" stroke-width="1.5" stroke-dasharray="5,4"/>')
    s.append(f'<text x="32" y="80" font-family="{FONT_HEAD}" font-size="9.2" font-weight="700" fill="{C["slate"]}">BASELINE T0-API · COMMERCIAL MANAGED API (SAFFRON OCT 2026: USD 68,376/MO)</text>')
    s.append(ribbon_card(32, 86, 200, 42, C["navy"], "#FFFFFF", "Portals & Staff", ["AST-05 Prompts · AST-07 Keys"], title_size=9.2, body_size=8.0))
    s.append(f'<line x1="232" y1="107" x2="276" y2="107" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(254, 94, 38, 14, "TB-1", C["navy"], "#FFFFFF", size=7.4))
    s.append(ribbon_card(278, 86, 234, 42, C["blue"], "#FFFFFF", "Saffron Gateway + RAG", ["TB-1 Ingress · TB-3 ACL · AST-04"], title_size=9.2, body_size=8.0))
    s.append(f'<line x1="512" y1="107" x2="588" y2="107" stroke="{C["red"]}" stroke-width="2.4" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(550, 94, 72, 15, "TB-2 HTTPS", C["red"], "#FFFFFF", size=7.5))
    s.append(ribbon_card(590, 86, 356, 42, C["red"], C["red_l"], "Commercial LLM Vendor (Opaque Custody)", ["Zero customer GPU ops — BUT A5 statutory reach & silent swap"], title_size=9.2, body_size=8.0))
    s.append(pill_badge(850, 74, 158, 16, "▲ A5 COMPELLED VENDOR", C["red"], "#FFFFFF", size=7.5))

    # Middle Left: Self-Hosted Cloud K8s (T3/T4 — 9 Assets, 6 Trust Boundaries)
    s.append(f'<rect x="20" y="150" width="654" height="252" rx="6" fill="#F8FAFD" stroke="{C["navy"]}" stroke-width="2" stroke-dasharray="6,4"/>')
    s.append(pill_badge(212, 150, 344, 19, "SELF-HOSTED CLOUD K8S (SAFFRON T3/T4 · TB-1 TO TB-7)", C["navy"], "#FFFFFF", size=8.2))
    s.append(pill_badge(540, 150, 164, 19, "▲ A3 MALICIOUS INSIDER", C["red"], "#FFFFFF", size=7.8))

    # Col 1: Edge & RAG
    s.append(ribbon_card(32, 174, 160, 86, C["teal"], C["teal_l"], "AI Gateway + EPP", ["OIDC/mTLS · JWT", "Token/KV budgets", "AST-05, AST-07"], title_size=9.4, body_size=8.0, line_h=12.5))
    s.append(f'<line x1="112" y1="260" x2="112" y2="286" stroke="{C["teal"]}" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(ribbon_card(32, 288, 160, 86, C["teal"], "#FFFFFF", "Multi-Tenant RAG", ["Row-level ACLs", "Signed metadata", "AST-04 Vectors"], title_size=9.4, body_size=8.0, line_h=12.5))
    s.append(pill_badge(112, 388, 148, 16, "▲ A1/A2 TENANT PROMPT", C["red"], "#FFFFFF", size=7.4))

    # Col 2: K8s -> Pods -> GPU Node
    s.append(ribbon_card(216, 174, 240, 56, C["navy"], "#FFFFFF", "K8s Control Plane, etcd & GitOps", ["AST-09: RBAC, PSS Restricted, Cilium eBPF"], title_size=9.2, body_size=7.9))
    s.append(f'<line x1="336" y1="230" x2="336" y2="248" stroke="{C["navy"]}" stroke-width="2" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(376, 239, 40, 13, "TB-4", C["navy_l"], C["navy"], C["navy"], size=7.2))
    s.append(ribbon_card(216, 250, 240, 58, C["blue"], C["blue_l"], "Inference Pods (vLLM / SGLang)", ["AST-01 Base · AST-02 LoRA · AST-06 Salted KV"], title_size=9.2, body_size=7.9))
    s.append(f'<line x1="336" y1="308" x2="336" y2="326" stroke="{C["plum"]}" stroke-width="2" marker-end="url(#arr-plum)"/>')
    s.append(pill_badge(376, 317, 40, 13, "TB-5", C["plum_l"], C["plum"], C["plum"], size=7.2))
    s.append(ribbon_card(216, 328, 240, 56, C["plum"], C["plum_l"], "GPU Node, CUDA & HBM3e", ["AST-08: MIG / H100 CC-TEE · Attested KMS"], title_size=9.2, body_size=7.9))
    s.append(pill_badge(336, 394, 176, 16, "▲ A5 CLOUD HYPERVISOR (TB-6)", C["red"], "#FFFFFF", size=7.4))
    s.append(f'<line x1="192" y1="217" x2="215" y2="278" stroke="{C["navy"]}" stroke-width="1.8" marker-end="url(#arr-navy)"/>')

    # Col 3: Supply & KMS
    s.append(ribbon_card(480, 174, 180, 62, C["gold_d"], C["gold_l"], "Signed Mirror (TB-7)", ["AST-01/03 · sha256 + Cosign", "Safetensors only"], title_size=9.1, body_size=7.8))
    s.append(ribbon_card(480, 248, 180, 58, C["red"], C["red_l"], "Upstream Hubs (Ext.)", ["HF / OCI / PyPI untrusted"], title_size=9.1, body_size=7.8))
    s.append(f'<line x1="570" y1="248" x2="570" y2="238" stroke="{C["gold_d"]}" stroke-width="1.8" marker-end="url(#arr-gold)"/>')
    s.append(ribbon_card(480, 318, 180, 66, C["terra"], C["terra_l"], "HSM / KMS Vault", ["AST-07 Keys · Envelope wrap", "WORM Audit Log"], title_size=9.1, body_size=7.8))
    s.append(pill_badge(570, 394, 152, 16, "▲ A4 UPSTREAM SUPPLY", C["red"], "#FFFFFF", size=7.4))
    s.append(f'<line x1="480" y1="205" x2="458" y2="274" stroke="{C["gold_d"]}" stroke-width="1.8" marker-end="url(#arr-gold)"/>')
    s.append(f'<line x1="480" y1="352" x2="458" y2="352" stroke="{C["terra"]}" stroke-width="1.8" marker-end="url(#arr-terra)"/>')

    # Middle Right: T5 Air-Gap & T2 Desk-Side
    s.append(ribbon_card(690, 152, 270, 134, C["sage"], C["sage_l"], "T5 · Air-Gapped On-Prem (Aldermoor)", [
        "One-Way Airlock (TB-8 + TB-7) -> Optical Diode", "Signed sha256 · OSI weights · 2-person board",
        "8x H100 Cage (2x4 vLLM) · 0 internet egress", "Eliminates A1 & A5; A3/A4 insider controls remain"
    ], title_size=9.6, body_size=8.1, line_h=14, top_stripe=True))
    s.append(ribbon_card(690, 302, 270, 100, C["gold_d"], C["gold_l"], "T2 · Desk-Side 128 GB (Nilgiri Labs)", [
        "Office Box + 4x MacBooks (WireGuard VPN)", "Zero API/cloud custody (TB-2 & TB-6 gone)",
        "Residual risks: physical theft (TB-8) & hub pins"
    ], title_size=9.6, body_size=8.1, line_h=14, top_stripe=True))

    # Bottom 9-Asset-Class Legend Band
    s.append(f'<rect x="20" y="416" width="940" height="58" rx="4" fill="{C["navy_l"]}" stroke="{C["navy_b"]}" stroke-width="1.2"/>')
    s.append(f'<text data-kit="1" x="32" y="434" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="{C["navy"]}">ASSETS (AST-01–09):</text>')
    s.append(f'<text data-kit="1" x="152" y="434" font-family="{FONT_SANS}" font-size="10.2" font-weight="500" fill="{C["ink"]}">AST-01 Weights · AST-02 LoRAs · AST-03 Datasets · AST-04 RAG Indexes · AST-05 Prompts</text>')
    s.append(f'<text data-kit="1" x="32" y="451" font-family="{FONT_SANS}" font-size="10.2" font-weight="500" fill="{C["ink"]}">AST-06 KV/Prefix Caches · AST-07 API/KMS Keys · AST-08 GPU Nodes &amp; NVLink · AST-09 K8s Control Plane &amp; GitOps</text>')
    s.append(f'<text data-kit="1" x="32" y="467" font-family="{FONT_HEAD}" font-size="10.0" font-weight="700" fill="{C["red"]}">ADVERSARIES: A1 External | A2 Compromised Tenant | A3 Malicious Insider | A4 Upstream Supply | A5 Compelled Cloud</text>')
    s.append("</svg>")
    return "\n".join(s)


def make_fig88_1() -> str:
    """Ch 21 (U088) — TRUE Concentric 4-Ring Defence-in-Depth (Left) + Air-Gap 7-Gate Optical Diode Vault (Right)."""
    w, h = 980, 445
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Concentric Defence-in-Depth VPC (Left) vs Physical Air-Gap & 7-Gate Enclave (Right)",
                       "Saffron Ledger EU Standby layers 4 concentric network walls; Aldermoor replaces external routing with an optical diode"))

    # LEFT PANEL: TRUE 4 CONCENTRIC NESTED RINGS (Saffron EU Standby VPC)
    s.append(f'<text x="242" y="76" text-anchor="middle" font-family="{FONT_HEAD}" font-size="11.2" font-weight="700" fill="{C["navy"]}">A · CONTROLLED-EGRESS EU STANDBY VPC (SAFFRON)</text>')
    cx, cy = 242, 256
    rings = [
        (216, 158, C["teal_l"], C["teal"],   "RING 4 · PRIVATE VPC ENDPOINTS ONLY", "PrivateLink Harbor + S3 · No NAT · 0 US hops"),
        (170, 120, C["gold_l"], C["gold_d"], "RING 3 · COREDNS SINKHOLE",           "*.internal -> mirror · Ext FQDNs -> NXDOMAIN"),
        (124, 82,  C["navy_l"], C["navy"],   "RING 2 · K8S + CILIUM L7 eBPF",       "Default-Deny NP · IMDS 169.254 DENY"),
        (74,  44,  "#FFFFFF",   C["sage"],   "RING 1 · RUNTIME",                    "HF_HUB_OFFLINE=1"),
    ]
    for rx, ry, fill, stroke, lbl, sub in rings:
        s.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="2.2"/>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-135}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.4" font-weight="700" fill="{C["teal"]}">RING 4 · PRIVATE VPC ENDPOINTS</text>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-122}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.6" font-weight="500" fill="{C["ink"]}">PrivateLink Harbor + S3 · No NAT · 0 US hops</text>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-98}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.4" font-weight="700" fill="{C["gold_d"]}">RING 3 · COREDNS SINKHOLE</text>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-85}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.6" font-weight="500" fill="{C["ink"]}">Ext FQDNs -&gt; NXDOMAIN + SIEM</text>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-60}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="10.2" font-weight="700" fill="{C["navy"]}">RING 2 · K8S + CILIUM L7</text>')
    s.append(f'<text data-kit="1" x="{cx}" y="{cy-48}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.4" font-weight="500" fill="{C["ink"]}">Default-Deny NP · Hubble drops</text>')
    s.append(icon_shield(cx, cy - 16, r=9, fill=C["sage"]))
    s.append(multiline_text(cx, cy + 5, ["RING 1 · RUNTIME", "vLLM Gemma 4 31B FP8", "HF_HUB_OFFLINE=1"], size=8.0, bold_first=True, first_fill=C["sage"], line_h=11.5))

    # Vertical subtle divider
    s.append(f'<line x1="484" y1="68" x2="484" y2="426" stroke="{C["line"]}" stroke-width="1.5" stroke-dasharray="4,4"/>')

    # RIGHT PANEL: Physical Air-Gap & 7-Gate Quarantine DMZ (Aldermoor Leipzig)
    s.append(f'<text x="732" y="76" text-anchor="middle" font-family="{FONT_HEAD}" font-size="11.2" font-weight="700" fill="{C["red"]}">B · PHYSICAL AIR-GAP &amp; 7-GATE ENCLAVE (ALDERMOOR)</text>')

    # Step 1: Outside Twin -> Optical Diode -> 7-Gate Stamp Checklist -> Sealed Enclave
    s.append(ribbon_card(504, 94, 152, 130, C["slate"], C["slate_l"], "1 · Outside Twin", [
        "OSI-only weights", "Pin tokeniser + LIC", "uv wheelhouse", "Cosign OCI digest", "Dual Ed25519 sign"
    ], title_size=9.5, body_size=8.1, line_h=13.5, top_stripe=True))

    # Optical Diode Crossing Chasm
    s.append(f'<line x1="656" y1="158" x2="682" y2="158" stroke="{C["red"]}" stroke-width="2.4"/>')
    s.append(icon_diode(692, 158, r=12, fill=C["red"]))
    s.append(f'<line x1="708" y1="158" x2="726" y2="158" stroke="{C["red"]}" stroke-width="2.4" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(692, 126, 70, 16, "NO RETURN", C["red"], "#FFFFFF", size=7.4))
    s.append(f'<text x="692" y="186" text-anchor="middle" font-family="{FONT_SANS}" font-size="7.6" fill="{C["red"]}">Optical Diode /</text>')
    s.append(f'<text x="692" y="197" text-anchor="middle" font-family="{FONT_SANS}" font-size="7.6" fill="{C["red"]}">WORM NVMe</text>')

    # 7-Gate Quarantine Inspection Card
    s.append(ribbon_card(730, 94, 230, 138, C["red"], C["red_l"], "2 · 7-Gate Quarantine DMZ", [
        "G1: SHA-256 manifest & 0 shadow files", "G2: >=2 distinct Ed25519 custodians",
        "G3: Cosign @sha256 · G4: Safetensors only", "G5: OSI licence · G6: CVE DB <= 14d",
        "G7: 8 offline/no-telemetry flags set"
    ], title_size=9.5, body_size=8.0, line_h=13.5, top_stripe=True))

    # Pass 7/7 arrow down to Sealed Leipzig Vault
    s.append(f'<line x1="845" y1="232" x2="845" y2="264" stroke="{C["sage"]}" stroke-width="2.6" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(898, 248, 72, 16, "PASS 7/7", C["sage"], "#FFFFFF", size=7.8))

    # Sealed Leipzig Enclave Vault
    s.append(f'<rect x="504" y="268" width="456" height="122" rx="8" fill="{C["sage_l"]}" stroke="{C["sage"]}" stroke-width="2.4"/>')
    s.append(pill_badge(732, 268, 276, 20, "3 · LEIPZIG AIR-GAPPED ENCLAVE (10.88.0.0/16)", C["sage"], "#FFFFFF", size=8.4))
    s.append(cylinder_store(520, 290, 174, 86, "#FFFFFF", C["sage_l"], C["sage"]))
    s.append(multiline_text(607, 322, ["4 Internal Mirrors (1.41 TiB)", "Harbor · HF Weights", "uv Wheelhouse · Trivy DB"], size=8.1, bold_first=True, first_fill=C["navy"], line_h=12.5))
    s.append(ribbon_card(710, 290, 236, 86, C["navy"], "#FFFFFF", "8x H100 vLLM + Zero-Egress Proof", [
        "Default-Deny NP + CoreDNS Sinkhole", "tcpdump + conntrack + eBPF -> SHA-256"
    ], title_size=9.2, body_size=8.0, line_h=13))

    s.append(firewall_barrier(504, 400, 456, 26, "ANY GATE FAILS -> QUARANTINE REJECT & WIPE STAGING (0 PROMOTED)", vertical=False))
    s.append("</svg>")
    return "\n".join(s)


def make_fig89_2() -> str:
    """Ch 21 (U089) — 5-Stage Interlocking Chevron Supply-Chain Gate with Red Fail-Closed Trapdoors."""
    w, h = 980, 385
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Five-Stage AI-BOM, Safetensors & Cosign Supply-Chain Gate (Fail-Closed)",
                       "Supports keyless OIDC + Rekor (Saffron cloud) and hardware HSM + offline ledger (Aldermoor air-gap)"))

    stages = [
        ("1 · QUARANTINE", ["Pinned 40-char Git SHA", "Ignore .bin/.pt/.ckpt", "Mirror LICENSE file", "No :latest tags"], C["blue_l"], C["blue"]),
        ("2 · STATIC SCAN", ["Pickle opcode guard", "Safetensors bounds", "GGUF v3 header parse", "Jinja2 SSTI scanner"], C["gold_l"], C["gold_d"]),
        ("3 · AI-BOM HASH", ["SHA-256 bundle digest", "Shards + tok + template", "CycloneDX 1.6 ML-BOM", "SPDX 3.0 AI Profile"], C["sage_l"], C["sage"]),
        ("4 · SLSA & COSIGN", ["Hermetic CI builder", "Saffron: OIDC + Rekor", "Aldermoor: HSM ledger", "OpenVEX attestations"], C["plum_l"], C["plum"]),
        ("5 · ADMISSION", ["Kyverno / OPA Gate", "@sha256 digest only", "runAsNonRoot + RO fs", "Egress-deny + audit"], C["teal_l"], C["teal"]),
    ]
    for i, (tit, bullets, bg, col) in enumerate(stages):
        x = 18 + i * 186
        s.append(chevron_stage(x, 82, 196, 166, 18, bg, col, first=(i == 0)))
        cx = x + 92 + (8 if i > 0 else 0)
        s.append(icon_shield(cx, 108, r=10, fill=col))
        s.append(f'<text x="{cx:.1f}" y="132" text-anchor="middle" font-family="{FONT_HEAD}" font-size="9.8" font-weight="700" fill="{col}">{esc(tit)}</text>')
        for j, b in enumerate(bullets):
            s.append(f'<text x="{cx:.1f}" y="{154 + j*19}" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.6" fill="{C["ink"]}">{esc(b)}</text>')
        # Red trapdoor drop-chute from bottom of each chevron
        s.append(f'<line x1="{cx:.1f}" y1="248" x2="{cx:.1f}" y2="294" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-red)"/>')

    # Bottom Fail-Closed Quarantine Pit
    s.append(f'<rect x="18" y="298" width="944" height="72" rx="6" fill="{C["red_l"]}" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="6,4"/>')
    s.append(pill_badge(490, 298, 360, 20, "FAIL-CLOSED REJECTION TRIGGERS (ZERO SILENT BYPASS)", C["red"], "#FFFFFF", size=8.6))
    s.append(multiline_text(490, 326, [
        "Stages 1–2 Reject: Mutable 'main' tag  |  auto_map .py  |  pickle STACK_GLOBAL  |  safetensors overlap/gap  |  Jinja2 __subclasses__",
        "Stages 3–5 Reject: 1-byte chat-template tamper (digest mismatch)  |  SLSA < L3  |  non-OSI licence (air-gap)  |  K8s :latest or root UID",
    ], size=8.8, fill=C["red"], line_h=18))
    s.append("</svg>")
    return "\n".join(s)


def make_fig90_1() -> str:
    """Ch 21 (U090) — Cryptographic Enclave Silicon Islands & 3-Step Zero-Trust KMS Handshake."""
    w, h = 980, 445
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "CPU + GPU Confidential Computing Trust Boundary & Zero-Trust KMS Key Release",
                       "Host OS, hypervisor, PCIe bus and object storage see authenticated ciphertext only; keys release iff CPU+GPU quotes pass"))

    # Left Hatched Red Sea: Untrusted Infrastructure Domain
    s.append(f'<rect x="18" y="68" width="548" height="360" rx="8" fill="#FEF7F7" stroke="{C["red"]}" stroke-width="2.2" stroke-dasharray="7,4"/>')
    s.append(f'<rect x="18" y="68" width="548" height="28" rx="8" fill="url(#hatch-red)"/>')
    s.append(f'<text x="292" y="86" text-anchor="middle" font-family="{FONT_HEAD}" font-size="9.4" font-weight="700" fill="{C["red"]}">UNTRUSTED INFRASTRUCTURE SEA (HOST OS · HYPERVISOR · PCIe · STORAGE)</text>')

    # Armoured Silicon TCB Island 1: GPU CC Enclave
    s.append(ribbon_card(34, 108, 224, 186, C["teal"], C["teal_l"], "GPU CC Enclave (TCB)", [
        "NVIDIA H100 PPCIE / B200 NVLink CC", "CC Mode = ON (DEVTOOLS barred)", "SPDM 1.1 / PCIe CMA auth",
        "Signed Driver & VBIOS RIMs", "Dedicated physical HBM3/3e", "H100 SWIOTLB: ~19.5 GB/s PCIe", "B200 inline AES-GCM: ~835 GB/s"
    ], num="GPU", title_size=9.8, body_size=8.1, line_h=14.5, top_stripe=True))

    # Armoured Silicon TCB Island 2: CPU CVM
    s.append(ribbon_card(322, 108, 228, 186, C["navy"], C["navy_l"], "CPU Confidential VM (TCB)", [
        "Intel TDX / AMD SEV-SNP", "Hardware-encrypted guest DRAM", "Debug=OFF · SMT=OFF enforced",
        "Ephemeral ECDH P-384 keypair", "MRTD + RTMR0..3 measurements", "REPORTDATA binds nonce+eph+GPU", "tmpfs RAM staging (<8.5 ms shred)"
    ], num="CPU", title_size=9.8, body_size=8.1, line_h=14.5, top_stripe=True))

    # SPDM 1.1 Encrypted Bridge between GPU & CPU
    s.append(f'<line x1="258" y1="196" x2="320" y2="196" stroke="{C["teal"]}" stroke-width="2.6" marker-start="url(#arr-teal)" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(290, 174, 58, 16, "SPDM 1.1", C["teal"], "#FFFFFF", size=7.4))
    s.append(pill_badge(290, 214, 58, 15, "AES-GCM", C["navy"], "#FFFFFF", size=7.2))

    # Bottom inside Untrusted Sea: Ciphertext-Only Storage
    s.append(ribbon_card(34, 336, 516, 76, C["slate"], "#FFFFFF", "Untrusted Data Plane & Ciphertext-Only Storage", [
        "Encrypted Weights / LoRA Adapters / Shards (AES-256-GCM + AAD SHA-384)",
        "Shared PCIe Bounce Buffers carry ciphertext strictly — hypervisor never sees plaintext or DEKs",
    ], title_size=9.4, body_size=8.2, line_h=14))
    s.append(f'<line x1="146" y1="294" x2="146" y2="334" stroke="{C["slate"]}" stroke-width="1.8" marker-start="url(#arr-slate)" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="436" y1="334" x2="436" y2="296" stroke="{C["slate"]}" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    s.append(pill_badge(146, 314, 114, 15, "Encrypted DMA", C["slate_l"], C["slate"], C["slate"], size=7.4))
    s.append(pill_badge(436, 314, 102, 15, "Ciphertext Shards", C["slate_l"], C["slate"], C["slate"], size=7.4))

    # 3-Step Zero-Trust KMS Attestation Handshake Arrows across middle gap (x=550 -> 704)
    steps = [
        (134, "left",  C["gold_d"], "gold", "(1) Challenge Nonce"),
        (194, "right", C["navy"],   "navy", "(2) CPU+GPU Quotes"),
        (254, "left",  C["sage"],   "sage", "(3) Wrapped DEK (iff 100%)"),
    ]
    for sy, direction, col, cname, lbl in steps:
        if direction == "left":
            s.append(f'<line x1="704" y1="{sy}" x2="554" y2="{sy}" stroke="{col}" stroke-width="2.6" marker-end="url(#arr-{cname})"/>')
        else:
            s.append(f'<line x1="554" y1="{sy}" x2="704" y2="{sy}" stroke="{col}" stroke-width="2.6" marker-end="url(#arr-{cname})"/>')
        s.append(pill_badge(629, sy - 14, 138, 17, lbl, "#FFFFFF", col, col, size=7.6))

    # Right Top: Customer-Held KMS / HSM Vault
    s.append(ribbon_card(706, 72, 256, 224, C["gold_d"], C["gold_l"], "Customer-Held KMS / HSM", [
        "Zero-Trust Key-Release Gate:", "1. Issue single-use 256-bit nonce", "2. Verify CPU PCK cert chain",
        "3. Check MRTD, RTMR, Debug=OFF", "4. Verify GPU SPDM + VBIOS RIM", "5. Verify REPORTDATA binds GPU",
        "   (blocks divorced-GPU relay!)", "6. Wrap DEK via ECDH P-384+HKDF"
    ], num="HSM", title_size=9.8, body_size=8.2, line_h=15.0, top_stripe=True))

    # Right Bottom: Regulated Client mTLS 1.3 direct into CVM
    s.append(ribbon_card(706, 336, 256, 76, C["navy"], C["navy_l"], "Regulated Client / Gateway", [
        "mTLS 1.3 (ECDHE P-384) terminates", "strictly inside CVM (never host proxy)"
    ], title_size=9.5, body_size=8.2, line_h=14))
    s.append(f'<path d="M 706 374 C 632 374, 594 316, 550 282" fill="none" stroke="{C["navy"]}" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(638, 356, 98, 16, "mTLS 1.3 Prompts", C["navy"], "#FFFFFF", size=7.6))
    s.append("</svg>")
    return "\n".join(s)


def make_fig91_2() -> str:
    """Ch 21 (U091) — Split-Screen Dual-Plane Fortress with Heavy Steel Crimson Firewall (Dual-LLM)."""
    w, h = 980, 425
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Privilege-Separated Dual-LLM Architecture: Structural Isolation of Control from Untrusted Data",
                       "Control-plane decisions and deterministic capability checks execute strictly outside untrusted token streams"))

    # UPPER HALF: Trusted Control Plane (cool blue sanctum)
    s.append(f'<rect x="18" y="64" width="944" height="148" rx="6" fill="{C["navy_l"]}" stroke="{C["blue"]}" stroke-width="1.8" opacity="0.65"/>')
    s.append(pill_badge(208, 64, 344, 19, "TRUSTED CONTROL PLANE (NEVER SEES RAW UNTRUSTED BYTES)", C["navy"], "#FFFFFF", size=8.2))

    s.append(ribbon_card(30, 84, 178, 114, C["navy"], "#FFFFFF", "1 · Caller & OBO Auth", [
        "Authenticated user", "Tenant: saffron_in", "Least-privilege OBO", "Low-FPR telemetry"
    ], title_size=9.5, body_size=8.2, line_h=13.5))
    s.append(f'<line x1="208" y1="141" x2="230" y2="141" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    s.append(ribbon_card(234, 84, 198, 114, C["blue"], "#FFFFFF", "2 · Privileged Planner", [
        "Sees user intent +", "opaque handles ($doc_01)", "Proposes typed plan &", "requests scoped tokens"
    ], title_size=9.5, body_size=8.2, line_h=13.5))
    s.append(f'<line x1="432" y1="141" x2="466" y2="141" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(449, 124, 46, 14, "call", C["teal_l"], C["teal"], C["teal"], size=7.4))

    # Hexagonal Deterministic Capability Enforcer!
    s.append(hexagon_node(584, 141, 116, 56, C["teal_l"], C["teal"], sw=2.6))
    s.append(multiline_text(584, 112, [
        "3 · CAPABILITY ENFORCER", "HMAC-SHA256 + OBO scope", "Strict JSON schema + regex", "DENY tainted control args", "Single-use HITL digest"
    ], size=8.1, bold_first=True, first_fill=C["teal"], first_size=9.0, line_h=12.6))

    s.append(f'<line x1="700" y1="141" x2="742" y2="141" stroke="{C["gold_d"]}" stroke-width="2.4" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(721, 124, 48, 15, "ALLOW", C["sage"], "#FFFFFF", size=7.4))

    s.append(ribbon_card(746, 84, 204, 114, C["gold_d"], C["gold_l"], "4 · Allow-Listed Tools", [
        "search_policy_docs", "send_client_email (HITL)", "apply_git_patch (HITL)", "Immutable audit log"
    ], title_size=9.5, body_size=8.2, line_h=13.5))

    # MIDDLE: Heavy Crimson Steel Deterministic Trust Boundary
    s.append(firewall_barrier(18, 224, 944, 26, "DETERMINISTIC TRUST BOUNDARY · ENFORCED IN HOST CODE OUTSIDE EVERY LLM TOKEN STREAM", vertical=False))

    # LOWER HALF: Untrusted Data Plane (quarantined rose zone)
    s.append(f'<rect x="18" y="262" width="944" height="146" rx="6" fill="{C["red_l"]}" stroke="{C["red"]}" stroke-width="1.8" opacity="0.65"/>')
    s.append(pill_badge(216, 262, 360, 19, "UNTRUSTED DATA PLANE (QUARANTINED · ZERO TOOL AUTHORITY)", C["red"], "#FFFFFF", size=8.2))

    s.append(ribbon_card(30, 282, 188, 112, C["red"], "#FFFFFF", "A · Untrusted Sources", [
        "Poisoned RAG PDFs", "Client portal uploads", "Hostile web pages", "External MCP / PR diffs"
    ], title_size=9.5, body_size=8.2, line_h=13.5))
    s.append(f'<line x1="218" y1="338" x2="254" y2="338" stroke="{C["red"]}" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(236, 322, 46, 14, "bytes", C["red_l"], C["red"], C["red"], size=7.2))

    s.append(ribbon_card(258, 282, 206, 112, C["terra"], "#FFFFFF", "B · Quarantined Reader", [
        "tools = [] (ZERO tools!)", "No network / no secrets", "Extracts strict schema", "Tags: taint=UNTRUSTED_*"
    ], title_size=9.5, body_size=8.2, line_h=13.5))
    s.append(f'<line x1="464" y1="338" x2="500" y2="338" stroke="{C["terra"]}" stroke-width="2.2" marker-end="url(#arr-terra)"/>')

    # Handle Store Cylinder
    s.append(cylinder_store(504, 282, 194, 112, "#FFFFFF", C["slate_l"], C["slate"]))
    s.append(multiline_text(601, 318, ["C · OPAQUE HANDLE STORE", "Stores tainted values under", "opaque $handle_01 tokens", "Bound only to data slots"], size=8.2, bold_first=True, first_fill=C["navy"], line_h=13.5))

    s.append(f'<line x1="698" y1="338" x2="742" y2="338" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(720, 322, 44, 14, "render", C["teal_l"], C["teal"], C["teal"], size=7.2))

    s.append(ribbon_card(746, 282, 204, 112, C["teal"], C["teal_l"], "D · Egress & Canary", [
        "Deterministic regex filter", "Canary tripwire check", "Markdown img URL block", "PII redaction -> Browser"
    ], title_size=9.5, body_size=8.2, line_h=13.5))

    # Controlled cross-boundary pipes (taint metadata pill placed cleanly above handle cylinder, zero overlap with firewall banner!)
    s.append(f'<line x1="584" y1="282" x2="584" y2="199" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(508, 268, 132, 16, "taint metadata (blocked)", C["red"], "#FFFFFF", size=7.2))
    s.append(f'<line x1="848" y1="198" x2="848" y2="280" stroke="{C["teal"]}" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(898, 268, 72, 16, "tool output", C["teal"], "#FFFFFF", size=7.4))
    s.append("</svg>")
    return "\n".join(s)


def make_fig96_3() -> str:
    """Ch 23 (U096) — Symptom-to-Runbook Triage Funnel & 6-Card Priority Dispatch Board."""
    w, h = 980, 445
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "LLM SRE Alerting & Incident Triage: Symptom Pages -> Hardware-First Six-Runbook Dispatch",
                       "Symptom-based MWMBR burn rates wake on-call; cause signals stay strictly on dashboards & tickets (8/8 Lab P verified)"))

    # Top Left 4 Crimson MWMBR Alarm Bells
    s.append(f'<text x="380" y="76" text-anchor="middle" font-family="{FONT_HEAD}" font-size="9.6" font-weight="700" fill="{C["red"]}">SYMPTOM-BASED MWMBR PAGES (WAKE ON-CALL)</text>')
    alarms = [
        ("Availability Burn",  ["Non-5xx + full stream", "14.4x(5m/1h) | 6x(30m/6h)"]),
        ("Stratified TTFT",    ["Per prompt S/M/L/XL",   "Eliminates mix-shift"]),
        ("TPOT & Stall Burn",  ["p95 TPOT or gap > 2s",  "Detects frozen streams"]),
        ("429 / Schema Burn",  ["Gateway shed or JSON",  "schema spike (page/tkt)"]),
    ]
    for i, (at, al) in enumerate(alarms):
        ax = 20 + i * 184
        s.append(ribbon_card(ax, 84, 174, 56, C["red"], C["red_l"], at, al, title_size=9.2, body_size=7.9, line_h=12, top_stripe=True))
        s.append(f'<path d="M {ax+87} 140 L 380 164" fill="none" stroke="{C["red"]}" stroke-width="1.8" marker-end="url(#arr-red)"/>')

    # Right Sidebar: Cause-Based Signals (Calm Slate — NEVER PAGE)
    s.append(ribbon_card(772, 84, 188, 162, C["slate"], C["slate_l"], "Cause Signals (No Page)", [
        "Dashboards & Tickets ONLY:", "• KV cache > 85%", "• GPU SM util > 95%",
        "• Prefix hit dip < 15 pp", "• Single OOM with N+1", "• Auto-drained Xid spare",
        "Rule: diagnose, never wake."
    ], title_size=9.4, body_size=8.0, line_h=14.2, top_stripe=True))

    # Central Tapered Funnel: Deterministic Hardware-First Telemetry Router!
    s.append(f'<polygon points="48,166 712,166 672,226 88,226" fill="{C["navy"]}" filter="url(#sh)"/>')
    s.append(multiline_text(380, 187, [
        "DETERMINISTIC TELEMETRY TRIAGE ROUTER (shlh.slosre.runbooks.route_incident)",
        "Priority: [1] Xid/ECC DBE  ->  [2] OOM/CUDA Graph  ->  [3] 429 Storm  ->  [4] Weight Pull  ->  [5] KV Storm  ->  [6] Prefix Collapse",
    ], size=8.4, fill="#DCE1EB", bold_first=True, first_fill="#FCAA05", first_size=9.8, line_h=15.5))

    # Dispatch arrows to 6 Runbook Cards (2 rows x 3 cols) with MTTR Clock Badges!
    for dx in (176, 490, 804):
        s.append(f'<line x1="{min(dx, 640)}" y1="226" x2="{dx}" y2="254" stroke="{C["navy"]}" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    rbs = [
        (20,  258, C["red"],    C["red_l"],   "RB-02", "Xid / ECC GPU Drain",     "Xid 48/64/74/79/94/95, DBE>0", "Zero weight, cordon & drain", "8 min"),
        (334, 258, C["plum"],   C["plum_l"],  "RB-06", "CUDA Graph / OOM Loop",   ">=2 OOM/15m or graph fail",     "Rollback, lower util / eager","12 min"),
        (648, 258, C["gold_d"], C["gold_l"],  "RB-05", "Gateway 429 Cascade",     "429 >= 5%, retry >= 1.8x",     "Cap retry 10%, jitter backoff","10 min"),
        (20,  346, C["navy"],   C["navy_l"],  "RB-01", "KV Preemption Storm",     "KV >= 92%, preempt > 5/m",     "Shed batch, cap max_num_seqs","12 min"),
        (334, 346, C["teal"],   C["teal_l"],  "RB-04", "Weight-Pull Timeout",     "Startup > 180s, < 200 MB/s",   "Freeze scale-down, local NVMe","20 min"),
        (648, 346, C["blue"],   C["blue_l"],  "RB-03", "Prefix-Cache Collapse",   "Hit drop >= 25pp, 0 preempt",  "Diff head 64 tok, restore hash","15 min"),
    ]
    for rx, ry, col, bg, code, tit, sig, act, mttr in rbs:
        s.append(ribbon_card(rx, ry, 312, 76, col, bg, tit, [f"Sig: {sig}", f"Act: {act}"], num=code, title_size=9.6, body_size=8.1, line_h=13.5))
        s.append(pill_badge(rx + 272, ry + 18, 56, 16, f"MTTR {mttr}", col, "#FFFFFF", size=7.2))
    s.append("</svg>")
    return "\n".join(s)


def make_fig100_1() -> str:
    """Ch 22 (U100) — TRUE Sweeping Stadium/Oval 8-State Guarded Lifecycle Ring (ZERO colliding arrows!)."""
    w, h = 980, 425
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Guarded Eight-State Model Lifecycle Machine & Automated Demotion Invariants",
                       "Every edge enforces machine-checked guards and appends a SHA-256 hash-chained audit entry (shlh/lifecycle/register.py)"))

    # Top row 4 states (Proposed -> Sandboxed -> Qualified -> Shadow)
    top_states = [
        (110, 126, C["slate"],  C["slate_l"], "1 · PROPOSED",  "Unverified"),
        (356, 126, C["blue"],   C["blue_l"],  "2 · SANDBOXED", "Isolated Eval"),
        (602, 126, C["navy"],   C["navy_l"],  "3 · QUALIFIED", "Eval Cleared"),
        (848, 126, C["plum"],   C["plum_l"],  "4 · SHADOW",    "Mirrored Traffic"),
    ]
    # Bottom row 4 states (Archived <- Retired <- Deprecated <- Production)
    bot_states = [
        (110, 332, C["slate"],  C["slate_l"], "8 · ARCHIVED",   "Terminal / WORM"),
        (356, 332, C["red"],    C["red_l"],   "7 · RETIRED",    "Zero Callers"),
        (602, 332, C["gold_d"], C["gold_l"],  "6 · DEPRECATED", "RFC 9745 / 8594"),
        (848, 332, C["sage"],   C["sage_l"],  "5 · PRODUCTION", "Live Serving"),
    ]
    for cx, cy, col, bg, t, sub in top_states + bot_states:
        s.append(f'<rect x="{cx-86}" y="{cy-28}" width="172" height="56" rx="28" fill="{bg}" stroke="{col}" stroke-width="2.4" filter="url(#sh-sm)"/>')
        s.append(multiline_text(cx, cy - 3, [t, sub], size=8.8, bold_first=True, first_fill=col, first_size=10.2, line_h=14.5))

    # Forward top arrows
    top_edges = [
        (196, 268, C["blue"], "blue", "SHA-256 Pin + OSI"),
        (442, 514, C["navy"], "navy", "Eval >= Floor"),
        (688, 760, C["plum"], "plum", "Red-Team + Res."),
    ]
    for x1, x2, col, cname, lbl in top_edges:
        s.append(f'<line x1="{x1}" y1="126" x2="{x2}" y2="126" stroke="{col}" stroke-width="2.4" marker-end="url(#arr-{cname})"/>')
        s.append(pill_badge((x1+x2)/2, 102, 96, 16, lbl, "#FFFFFF", col, col, size=7.4))

    # Right vertical Promotion Gate from Shadow (4) -> Production (5) cleanly on the far right!
    s.append(f'<line x1="896" y1="154" x2="896" y2="302" stroke="{C["sage"]}" stroke-width="3" marker-end="url(#arr-sage)"/>')
    s.append(ribbon_card(726, 190, 158, 76, C["sage"], C["sage_l"], "Promotion Guard", [
        "10/10 Model Card Valid", "Shadow Parity (UCB<=1pp)", "4 Named Owners Signed"
    ], title_size=9.1, body_size=7.8, line_h=12.2))

    # Forward bottom retirement arrows (5 -> 6 -> 7 -> 8)
    bot_edges = [
        (762, 690, C["gold_d"], "gold", "Grace >= 30d"),
        (516, 444, C["red"],    "red",  "Sunset · 0 Calls"),
        (270, 198, C["slate"],  "slate","Merkle Sealed"),
    ]
    for x1, x2, col, cname, lbl in bot_edges:
        s.append(f'<line x1="{x1}" y1="332" x2="{x2}" y2="332" stroke="{col}" stroke-width="2.4" marker-end="url(#arr-{cname})"/>')
        s.append(pill_badge((x1+x2)/2, 356, 94, 16, lbl, "#FFFFFF", col, col, size=7.4))

    # CLEAN INNER CURVED DEMOTION ARCS (ZERO collision with any label or box!)
    # Arc 1: Production (5) -> Shadow (4) curving cleanly left of Promotion Guard
    s.append(f'<path d="M 792 304 C 668 278, 668 180, 792 154" fill="none" stroke="{C["terra"]}" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arr-terra)"/>')
    s.append(ribbon_card(464, 200, 196, 56, C["terra"], C["terra_l"], "Auto-Demote -> Shadow", [
        "mSPRT LLR >= 4.55 or 1–14d overdue"
    ], title_size=8.8, body_size=7.8))

    # Arc 2: Production (5) -> Sandboxed (2) sweeping gracefully across middle left!
    s.append(f'<path d="M 762 318 C 520 278, 410 248, 356 156" fill="none" stroke="{C["red"]}" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arr-red)"/>')
    s.append(ribbon_card(136, 200, 232, 56, C["red"], C["red_l"], "Emergency Quarantine -> Sandboxed", [
        "Hard-expired >14d or severe drop >= 5 pp"
    ], title_size=8.8, body_size=7.8))

    # Legend bar
    s.append(f'<rect x="110" y="388" width="760" height="24" rx="4" fill="{C["slate_l"]}" stroke="{C["line"]}" stroke-width="1"/>')
    s.append(f'<text x="490" y="404" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.6" fill="{C["muted"]}">Solid arrows = guarded forward promotions &amp; controlled retirement  |  Dashed arcs = automated auditor demotion / quarantine  |  Archived = terminal WORM</text>')
    s.append("</svg>")
    return "\n".join(s)


def run_all() -> None:
    jobs = [
        (make_fig76_1,  FIGS / "ch76"  / "fig76-1.png"),
        (make_fig79_1,  FIGS / "ch79"  / "fig79-1.png"),
        (make_fig81_1,  FIGS / "ch81"  / "fig81-1.png"),
        (make_fig85_1,  FIGS / "ch85"  / "fig85-1.png"),
        (make_fig87_1,  FIGS / "ch87"  / "fig87-1.png"),
        (make_fig88_1,  FIGS / "ch88"  / "fig88-1.png"),
        (make_fig89_2,  FIGS / "ch89"  / "fig89-2.png"),
        (make_fig90_1,  FIGS / "ch90"  / "fig90-1.png"),
        (make_fig91_2,  FIGS / "ch91"  / "fig91-2.png"),
        (make_fig96_3,  FIGS / "ch96"  / "fig96-3.png"),
        (make_fig100_1, FIGS / "ch100" / "fig100-1.png"),
    ]
    for fn, out_p in jobs:
        render_svg(fn(), out_p, width=1600)
        print(f"OK {out_p.name:16s} -> {out_p.stat().st_size:,} B")


if __name__ == "__main__":
    run_all()
