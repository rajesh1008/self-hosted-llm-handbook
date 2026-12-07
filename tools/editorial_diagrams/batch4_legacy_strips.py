#!/usr/bin/env python3
"""Batch 4: Replace the 5 ultra-wide legacy Graphviz/strip figures (3x-7.9x aspect ratios & tofu glyph)
with crisp, compact (~1.9x aspect ratio), large-font editorial SVG diagrams readable without zooming.
"""
from __future__ import annotations

from pathlib import Path
from svg_kit import (
    C, FONT_HEAD, FONT_MONO, FONT_SANS,
    esc, hexagon_node, multiline_text, pill_badge, render_svg,
    ribbon_card, stamp_verdict, svg_open, svg_title,
)

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook/workspace")
FIGS = WS / "03-figures"


def make_fig08_5() -> str:
    """KV-cache sequence lifecycle state machine (replaces 5.70x skinny Graphviz strip)."""
    w, h = 920, 440
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "KV-Cache Sequence Lifecycle Inside a Serving Engine",
                       "Every active request transitions from admission through compute-bound prefill into bandwidth-bound decode"))

    # Start bullet
    s.append(f'<circle cx="48" cy="175" r="14" fill="{C["navy"]}"/>')
    s.append(f'<line x1="62" y1="175" x2="108" y2="175" stroke="{C["navy"]}" stroke-width="2.8" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(85, 145, 72, 22, "Admitted", C["navy_l"], C["navy"], C["navy"], size=10.5))

    # State 1: Waiting
    s.append(ribbon_card(112, 122, 175, 108, C["slate"], C["slate_l"], "1 · Waiting",
                         ["Queued in scheduler", "No KV blocks held yet", "Awaits P free slots"],
                         title_size=13.5, body_size=11.5, top_stripe=True))

    # Arrow 1 -> 2
    s.append(f'<line x1="287" y1="175" x2="345" y2="175" stroke="{C["teal"]}" stroke-width="2.8" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(316, 102, 76, 22, "P slots", C["teal_l"], C["teal"], C["teal"], size=10.2))

    # State 2: Prefilling
    s.append(ribbon_card(349, 122, 195, 108, C["teal"], C["teal_l"], "2 · Prefilling",
                         ["Writes P KV positions", "Compute-bound phase", "High Tensor Core util"],
                         title_size=13.5, body_size=11.5, top_stripe=True))

    # Arrow 2 -> 3
    s.append(f'<line x1="544" y1="175" x2="604" y2="175" stroke="{C["gold_d"]}" stroke-width="2.8" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(574, 102, 84, 22, "First token", C["gold_l"], C["gold_d"], C["gold_d"], size=10.2))

    # State 3: Decoding + self-loop above
    s.append(f'<path d="M 672 122 C 672 72, 760 72, 760 120" fill="none" stroke="{C["gold_d"]}" stroke-width="2.8" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(716, 80, 148, 24, "Loop: +1 token appended", C["gold_l"], C["gold_d"], C["gold_d"], size=10.8))
    s.append(ribbon_card(608, 122, 220, 108, C["gold_d"], C["gold_l"], "3 · Decoding",
                         ["Reads all weights + KV", "Appends 1 token / step", "Memory-bandwidth bound"],
                         title_size=13.5, body_size=11.5, top_stripe=True))

    # Exit branches below (2 clear terminal/requeue cards)
    s.append(f'<path d="M 762 230 L 762 290" fill="none" stroke="{C["sage"]}" stroke-width="2.8" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(826, 260, 122, 22, "EOS / max_tokens", C["sage_l"], C["sage"], C["sage"], size=10.2))
    s.append(stamp_verdict(735, 344, 240, 88, "4A · FINISHED",
                           "KV blocks returned to free pool\nImmediate slot reuse",
                           C["sage_l"], C["sage"], C["sage"]))

    s.append(f'<path d="M 655 230 C 655 268, 520 268, 490 296" fill="none" stroke="{C["red"]}" stroke-width="2.8" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(572, 262, 134, 22, "KV pressure / OOM", C["red_l"], C["red"], C["red"], size=10.2))
    s.append(ribbon_card(295, 298, 270, 96, C["red"], C["red_l"], "4B · Pre-empted (Evicted)",
                         ["KV cache freed or swapped to host", "Re-queued to Waiting state", "Must recompute or reload KV"],
                         title_size=13.2, body_size=11.2, top_stripe=True))

    # Return arrow Pre-empted -> Waiting
    s.append(f'<path d="M 295 346 L 195 346 L 195 234" fill="none" stroke="{C["red"]}" stroke-width="2.6" stroke-dasharray="6,4" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(195, 346, 130, 24, "Re-queue & reload", C["red_l"], C["red"], C["red"], size=10.2))
    s.append("</svg>")
    return "\n".join(s)


def make_fig09_1() -> str:
    """Apple Silicon M5 Pro unified memory deployment diagram (replaces 2.93x small-font Graphviz)."""
    w, h = 920, 480
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Apple Silicon Unified Memory: One Pool, Many Claimants",
                       "Example 48 GB M5 Pro package: CPU, GPU Neural Accelerators and OS share a single 307 GB/s memory bus"))

    # Left container: Apple Silicon SoC
    s.append(f'<rect x="20" y="72" width="440" height="388" rx="8" fill="{C["navy_l"]}" stroke="{C["navy"]}" stroke-width="2.2"/>')
    s.append(f'<text data-kit="1" x="36" y="98" font-family="{FONT_HEAD}" font-size="14.5" font-weight="700" fill="{C["navy"]}">APPLE SILICON PACKAGE (e.g. M5 Pro SoC)</text>')

    s.append(ribbon_card(36, 114, 225, 98, C["navy"], "#FFFFFF", "CPU Cores",
                         ["Tokeniser & sampler", "HTTP server process", "Prompt orchestration"],
                         title_size=13.2, body_size=11.2))
    s.append(ribbon_card(36, 226, 225, 110, C["teal"], C["teal_l"], "GPU + Neural Accel.",
                         ["M5 Neural Accelerators", "Matrix GEMM prefill", "Decode weight streaming"],
                         title_size=13.2, body_size=11.2))
    s.append(ribbon_card(36, 350, 225, 92, C["slate"], C["slate_l"], "Neural Engine (ANE)",
                         ["Unused by standard", "llama.cpp / MLX LLMs"],
                         title_size=13.2, body_size=11.2))

    # Memory controller hexagon on right of left box
    s.append(hexagon_node(366, 276, 82, 62, C["gold_l"], C["gold_d"], sw=2.6))
    s.append(multiline_text(366, 260, ["Memory", "Controllers", "307 GB/s", "shared bus"],
                            size=11.2, first_size=12.4, bold_first=True, fill=C["ink"], first_fill=C["gold_d"], line_h=15.5))

    for y0 in (162, 278, 392):
        s.append(f'<line x1="261" y1="{y0}" x2="284" y2="276" stroke="{C["navy"]}" stroke-width="2.4" marker-end="url(#arr-navy)"/>')

    # Right container: Unified Memory Pool
    s.append(f'<rect x="520" y="72" width="380" height="388" rx="8" fill="{C["gold_l"]}" stroke="{C["gold_d"]}" stroke-width="2.2"/>')
    s.append(f'<text data-kit="1" x="536" y="98" font-family="{FONT_HEAD}" font-size="14.5" font-weight="700" fill="{C["gold_d"]}">UNIFIED MEMORY POOL (48 GB)</text>')

    s.append(ribbon_card(542, 116, 338, 88, C["slate"], "#FFFFFF", "macOS & File Cache",
                         ["Window server, Spotlight, OS buffers"], title_size=13.2, body_size=11.4))
    s.append(ribbon_card(542, 218, 338, 88, C["blue"], "#FFFFFF", "Developer Apps",
                         ["IDE, browser tabs, Docker / containers"], title_size=13.2, body_size=11.4))
    s.append(ribbon_card(542, 320, 338, 122, C["red"], C["red_l"], "GPU Wired Working Set (<= 75%)",
                         ["Model weights + live KV cache", "+ activation scratchpad", "Exceeding wired cap triggers swap stall"],
                         title_size=13.0, body_size=11.2))

    # Connecting arrows across gap
    s.append(f'<line x1="448" y1="256" x2="538" y2="160" stroke="{C["slate"]}" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="448" y1="276" x2="538" y2="262" stroke="{C["blue"]}" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arr-blue)"/>')
    s.append(f'<path d="M 448 296 C 474 345, 496 375, 538 380" fill="none" stroke="{C["red"]}" stroke-width="3.2" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(478, 336, 118, 24, "Every decode", C["red"], "#FFFFFF", "", size=9.8))
    s.append("</svg>")
    return "\n".join(s)


def make_fig09_6() -> str:
    """Interactive coding decode loop (replaces 7.86x needle-thin Graphviz strip!)."""
    w, h = 920, 410
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "End-to-End Request & Autoregressive Decode Loop",
                       "Prompt prefill writes KV once; every generated token then loops through GPU compute and memory bandwidth"))

    # Four bold station cards in a crisp horizontal row with generous spacing
    cards = [
        (24,  C["navy"],   C["navy_l"],  "1 · Editor / CLI", ["Sends chat history", "+ new user turn", "Renders token stream"]),
        (254, C["blue"],   C["blue_l"],  "2 · Local Server", ["Applies chat template", "Checks prefix cache", "Samples next token"]),
        (484, C["gold_d"], C["gold_l"],  "3 · GPU Compute",  ["Prefill: matmul P tok", "Decode: 1 tok / step", "Outputs next logits"]),
        (714, C["teal"],   C["teal_l"],  "4 · VRAM / Unified", ["Stores model weights", "Holds live KV cache", "Streams bytes / step"]),
    ]
    for x, acc, bg, tit, lns in cards:
        s.append(ribbon_card(x, 148, 186, 128, acc, bg, tit, lns, title_size=13.5, body_size=11.4, top_stripe=True))

    # Forward path arrows (top)
    s.append(f'<line x1="210" y1="194" x2="250" y2="194" stroke="{C["navy"]}" stroke-width="3" marker-end="url(#arr-navy)"/>')
    s.append(f'<line x1="440" y1="194" x2="480" y2="194" stroke="{C["blue"]}" stroke-width="3" marker-end="url(#arr-blue)"/>')
    s.append(f'<line x1="670" y1="194" x2="710" y2="194" stroke="{C["teal"]}" stroke-width="3" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(230, 124, 118, 24, "History + turn", C["navy_l"], C["navy"], C["navy"], size=10.4))
    s.append(pill_badge(460, 124, 134, 24, "New prompt tokens", C["blue_l"], C["blue"], C["blue"], size=10.4))
    s.append(pill_badge(690, 124, 122, 24, "Prefill writes KV", C["teal_l"], C["teal"], C["teal"], size=10.4))

    # GPU self-loop above card 3
    s.append(f'<path d="M 548 148 C 548 84, 608 84, 608 144" fill="none" stroke="{C["gold_d"]}" stroke-width="3" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(578, 84, 128, 24, "Decode step loop", C["gold"], C["ink"], C["gold_d"], size=10.8))

    # Return arcs along clean bottom corridor
    s.append(f'<path d="M 806 276 L 806 322 L 580 322 L 580 280" fill="none" stroke="{C["red"]}" stroke-width="2.8" marker-end="url(#arr-red)"/>')
    s.append(pill_badge(694, 322, 188, 26, "Read weights + live KV / step", C["red_l"], C["red"], C["red"], size=10.6))

    s.append(f'<path d="M 540 276 L 540 364 L 346 364 L 346 280" fill="none" stroke="{C["blue"]}" stroke-width="2.6" marker-end="url(#arr-blue)"/>')
    s.append(pill_badge(444, 364, 108, 24, "Next logits", C["blue_l"], C["blue"], C["blue"], size=10.6))

    s.append(f'<path d="M 310 276 L 310 364 L 116 364 L 116 280" fill="none" stroke="{C["sage"]}" stroke-width="2.6" marker-end="url(#arr-sage)"/>')
    s.append(pill_badge(212, 364, 146, 24, "SSE token stream", C["sage_l"], C["sage"], C["sage"], size=10.6))
    s.append("</svg>")
    return "\n".join(s)


def make_fig15_3() -> str:
    """Incremental SSE parser state machine (replaces 4.93x skinny strip)."""
    w, h = 920, 445
    s = [svg_open(w, h, bg="#FFFFFF", pattern="dots")]
    s.append(svg_title(w, "Incremental SSE Parser State Machine",
                       "Handles arbitrary TCP chunk splits safely: UTF-8 bytes buffer incrementally and emit events only on a blank line"))

    # Start dot
    s.append(f'<circle cx="44" cy="186" r="13" fill="{C["navy"]}"/>')
    s.append(f'<line x1="57" y1="186" x2="94" y2="186" stroke="{C["teal"]}" stroke-width="2.8" marker-end="url(#arr-teal)"/>')

    # State 1: UTF-8 decoding
    s.append(ribbon_card(98, 130, 210, 112, C["navy"], C["navy_l"], "1 · UTF-8 Decoder",
                         ["Incremental byte decoder", "Retains partial multi-byte", "characters across chunks"],
                         title_size=13.5, body_size=11.4, top_stripe=True))

    s.append(f'<line x1="308" y1="186" x2="368" y2="186" stroke="{C["teal"]}" stroke-width="2.8" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(338, 108, 92, 22, "Whole chars", C["teal_l"], C["teal"], C["teal"], size=10.0))

    # State 2: Line buffer + top loop
    s.append(f'<path d="M 442 130 C 442 74, 514 74, 514 126" fill="none" stroke="{C["blue"]}" stroke-width="2.8" marker-end="url(#arr-blue)"/>')
    s.append(pill_badge(478, 82, 132, 24, "No newline yet", C["blue_l"], C["blue"], C["blue"], size=10.6))
    s.append(ribbon_card(372, 130, 212, 112, C["blue"], C["blue_l"], "2 · Line Buffer",
                         ["Appends decoded chars", "Waits for \\n / \\r\\n", "Routes line by content"],
                         title_size=13.5, body_size=11.4, top_stripe=True))

    # Branch A (upper-right): Non-empty field line -> loops back
    s.append(f'<path d="M 584 156 L 656 156" fill="none" stroke="{C["navy"]}" stroke-width="2.8" marker-end="url(#arr-navy)"/>')
    s.append(pill_badge(620, 126, 98, 22, "Non-empty", C["navy_l"], C["navy"], C["navy"], size=10.2))
    s.append(ribbon_card(660, 102, 236, 124, C["plum"], C["plum_l"], "3A · Parse SSE Field",
                         ["data: append payload line", "event: set event name", "': ' ignore keepalive ping"],
                         title_size=13.2, body_size=11.2, top_stripe=True))
    s.append(f'<path d="M 660 206 L 588 206" fill="none" stroke="{C["plum"]}" stroke-width="2.4" stroke-dasharray="5,3" marker-end="url(#arr-plum)"/>')

    # Branch B (bottom-left/centre): Blank line -> Event Ready -> Finished
    s.append(f'<path d="M 478 242 L 478 302" fill="none" stroke="{C["teal"]}" stroke-width="2.8" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(536, 272, 92, 22, "Blank line", C["teal_l"], C["teal"], C["teal"], size=10.4))
    s.append(ribbon_card(348, 306, 246, 112, C["teal"], C["teal_l"], "3B · Event Ready",
                         ["Join buffered data lines", "Parse JSON token delta", "Emit event & reset buffer"],
                         title_size=13.5, body_size=11.4, top_stripe=True))

    # Return loop Event Ready -> Line Buffer
    s.append(f'<path d="M 348 362 L 268 362 L 268 272 L 424 272 L 424 246" fill="none" stroke="{C["teal"]}" stroke-width="2.4" stroke-dasharray="5,3" marker-end="url(#arr-teal)"/>')
    s.append(pill_badge(268, 318, 106, 24, "Emit & reset", C["teal_l"], C["teal"], C["teal"], size=10.4))

    # Terminal state: Finished
    s.append(f'<line x1="594" y1="362" x2="664" y2="362" stroke="{C["gold_d"]}" stroke-width="2.8" marker-end="url(#arr-gold)"/>')
    s.append(pill_badge(629, 290, 104, 22, "data: [DONE]", C["gold_l"], C["gold_d"], C["gold_d"], size=9.8))
    s.append(stamp_verdict(782, 362, 226, 98, "4 · FINISHED",
                           "Stream closed cleanly\n[DONE] or usage seen",
                           C["gold_l"], C["gold_d"], C["gold_d"]))
    s.append("</svg>")
    return "\n".join(s)


def make_fig17_4() -> str:
    """Synthetic 2-page PDF document extraction fixture (replaces 3.10x tiny-text figure with broken tofu box)."""
    w, h = 920, 420
    s = [svg_open(w, h, bg="#FFFFFF")]
    s.append(svg_title(w, "Synthetic Two-Page PDF Verification Fixture (Ch 8 / Unit 17)",
                       "Deterministic ground-truth fixture testing prose OCR (Page 1) and structured table extraction (Page 2)"))

    # Page 1 mock sheet
    s.append(f'<rect x="28" y="84" width="416" height="304" rx="6" fill="{C["slate_l"]}" stroke="{C["navy_b"]}" stroke-width="1.8" filter="url(#sh-sm)"/>')
    s.append(f'<rect x="28" y="84" width="416" height="40" rx="6" fill="{C["navy"]}"/>')
    s.append(f'<text data-kit="1" x="48" y="110" font-family="{FONT_HEAD}" font-size="15.5" font-weight="700" fill="#FFFFFF">Synthetic PDF · Page 1 (Two-Column Prose)</text>')
    s.append(f'<rect x="46" y="142" width="380" height="226" rx="3" fill="#FFFFFF" stroke="{C["line"]}" stroke-width="1.2"/>')
    s.append(f'<text data-kit="1" x="64" y="196" font-family="{FONT_SANS}" font-size="14.5" font-weight="600" fill="{C["ink"]}">Travel policy, revision 2.</text>')
    s.append(f'<text data-kit="1" x="64" y="232" font-family="{FONT_SANS}" font-size="14.5" font-weight="500" fill="{C["ink"]}">Supervisor approval</text>')
    s.append(f'<text data-kit="1" x="64" y="254" font-family="{FONT_SANS}" font-size="14.5" font-weight="500" fill="{C["ink"]}">required.</text>')
    s.append(f'<line x1="236" y1="164" x2="236" y2="344" stroke="{C["line"]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    s.append(f'<text data-kit="1" x="252" y="196" font-family="{FONT_SANS}" font-size="14.5" font-weight="600" fill="{C["ink"]}">Staff must retain a</text>')
    s.append(f'<text data-kit="1" x="252" y="218" font-family="{FONT_SANS}" font-size="14.5" font-weight="600" fill="{C["ink"]}">receipt.</text>')
    s.append(f'<text data-kit="1" x="252" y="254" font-family="{FONT_SANS}" font-size="14.5" font-weight="500" fill="{C["ink"]}">Effective 1 Dec 2026.</text>')
    s.append(pill_badge(236, 336, 260, 26, "Tests reading-order column layout", C["navy_l"], C["navy"], C["navy"], size=11.0))

    # Page 2 mock sheet
    s.append(f'<rect x="476" y="84" width="416" height="304" rx="6" fill="{C["slate_l"]}" stroke="{C["teal_b"]}" stroke-width="1.8" filter="url(#sh-sm)"/>')
    s.append(f'<rect x="476" y="84" width="416" height="40" rx="6" fill="{C["teal"]}"/>')
    s.append(f'<text data-kit="1" x="496" y="110" font-family="{FONT_HEAD}" font-size="15.5" font-weight="700" fill="#FFFFFF">Synthetic PDF · Page 2 (Expense Table)</text>')
    s.append(f'<rect x="494" y="142" width="380" height="226" rx="3" fill="#FFFFFF" stroke="{C["line"]}" stroke-width="1.2"/>')

    # Clean large-font rendered table inside Page 2
    tx, ty, cw1, cw2, rh = 524, 170, 160, 160, 42
    rows = [("Category", "Limit (INR)", True), ("Hotel", "8000", False), ("Taxi", "1200", False)]
    for idx, (c1, c2, is_hdr) in enumerate(rows):
        ry = ty + idx * rh
        bg = C["teal_l"] if is_hdr else "#FFFFFF"
        fw = "700" if is_hdr else "600"
        col = C["teal"] if is_hdr else C["ink"]
        s.append(f'<rect x="{tx}" y="{ry}" width="{cw1}" height="{rh}" fill="{bg}" stroke="{C["slate"]}" stroke-width="1.4"/>')
        s.append(f'<rect x="{tx+cw1}" y="{ry}" width="{cw2}" height="{rh}" fill="{bg}" stroke="{C["slate"]}" stroke-width="1.4"/>')
        s.append(f'<text data-kit="1" x="{tx+16}" y="{ry+27}" font-family="{FONT_SANS}" font-size="15.5" font-weight="{fw}" fill="{col}">{esc(c1)}</text>')
        s.append(f'<text data-kit="1" x="{tx+cw1+16}" y="{ry+27}" font-family="{FONT_MONO if not is_hdr else FONT_SANS}" font-size="15.5" font-weight="{fw}" fill="{col}">{esc(c2)}</text>')

    s.append(pill_badge(684, 336, 268, 26, "Tests exact cell & numeric fidelity", C["teal_l"], C["teal"], C["teal"], size=11.0))
    s.append("</svg>")
    return "\n".join(s)


def run_all() -> None:
    jobs = [
        (make_fig08_5, FIGS / "ch08" / "fig08-5.png"),
        (make_fig09_1, FIGS / "ch09" / "fig09-1.png"),
        (make_fig09_6, FIGS / "ch09" / "fig09-6.png"),
        (make_fig15_3, FIGS / "ch15" / "fig15-3.png"),
        (make_fig17_4, FIGS / "ch17" / "fig17-4.png"),
    ]
    for fn, out_p in jobs:
        render_svg(fn(), out_p, width=2000)
        print(f"OK {out_p.name:16s} -> {out_p.stat().st_size:,} B")


if __name__ == "__main__":
    run_all()
