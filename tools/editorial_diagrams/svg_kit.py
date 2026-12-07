#!/usr/bin/env python3
"""Editorial Bespoke SVG Diagram Studio (16 distinct non-boilerplate visual metaphors).

Renders ultra-crisp, light-background vector diagrams via rsvg-convert (Cairo + Pango + HarfBuzz).
Never produces boilerplate uniform matplotlib rounded boxes.
"""
from __future__ import annotations

import html
import math
import re
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageChops

# Signature Visual Edition Editorial Palette (Light Backgrounds Only)
C = {
    "navy": "#022E8D",
    "navy_d": "#0B1D3A",
    "navy_l": "#EEF3FB",
    "navy_b": "#B8CCE8",
    "blue": "#0954CE",
    "blue_l": "#EBF2FF",
    "gold": "#FCAA05",
    "gold_d": "#9A6200",
    "gold_l": "#FFF8E6",
    "gold_b": "#E6C775",
    "sage": "#4A7C59",
    "sage_l": "#F0F6F1",
    "sage_b": "#B6D0BC",
    "teal": "#0F766E",
    "teal_l": "#ECFAF8",
    "teal_b": "#99D6CF",
    "terra": "#B85C38",
    "terra_l": "#FDF3EE",
    "terra_b": "#E8B7A2",
    "red": "#B91C1C",
    "red_l": "#FEF2F2",
    "red_b": "#F3B4B4",
    "plum": "#6D28D9",
    "plum_l": "#F5F0FF",
    "plum_b": "#CBB6F7",
    "slate": "#334155",
    "slate_l": "#F4F6F9",
    "slate_b": "#CBD5E1",
    "ink": "#0F172A",
    "muted": "#374151",
    "line": "#D6D3CD",
    "cream": "#FBF5E6",
    "white": "#FFFFFF",
}

FONT_HEAD = "Helvetica Neue, Arial, sans-serif"
FONT_SANS = "Helvetica Neue, Arial, sans-serif"
FONT_MONO = "Menlo, Consolas, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def svg_open(w: int, h: int, bg: str = "#FFFFFF", pattern: str = "") -> str:
    """Open SVG with crisp arrowheads, shadows, dot-grid & hatch patterns."""
    arrows = []
    for name, col in [
        ("navy", C["navy"]), ("blue", C["blue"]), ("gold", C["gold_d"]),
        ("sage", C["sage"]), ("teal", C["teal"]), ("red", C["red"]),
        ("plum", C["plum"]), ("slate", C["slate"]), ("terra", C["terra"]),
    ]:
        arrows.append(
            f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{col}"/></marker>'
        )
    bg_rect = f'<rect width="{w}" height="{h}" fill="{bg}"/>'
    if pattern == "dots":
        bg_rect += f'<rect width="{w}" height="{h}" fill="url(#dotgrid)"/>'
    elif pattern == "grid":
        bg_rect += f'<rect width="{w}" height="{h}" fill="url(#bluegrid)"/>'

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
<defs>
  {"".join(arrows)}
  <filter id="sh" x="-8%" y="-8%" width="118%" height="122%">
    <feDropShadow dx="0" dy="2.5" stdDeviation="3" flood-color="#0B1D3A" flood-opacity="0.09"/>
  </filter>
  <filter id="sh-sm" x="-8%" y="-8%" width="118%" height="122%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="1.8" flood-color="#0B1D3A" flood-opacity="0.07"/>
  </filter>
  <pattern id="dotgrid" width="18" height="18" patternUnits="userSpaceOnUse">
    <circle cx="2" cy="2" r="0.9" fill="#CBD5E1" opacity="0.65"/>
  </pattern>
  <pattern id="bluegrid" width="22" height="22" patternUnits="userSpaceOnUse">
    <path d="M 22 0 L 0 0 0 22" fill="none" stroke="#DCE7F7" stroke-width="0.8"/>
  </pattern>
  <pattern id="hatch-red" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <line x1="0" y1="0" x2="0" y2="10" stroke="#DC2626" stroke-width="2.2" opacity="0.28"/>
  </pattern>
  <pattern id="hatch-amber" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
    <line x1="0" y1="0" x2="0" y2="9" stroke="#D97706" stroke-width="1.8" opacity="0.25"/>
  </pattern>
  <linearGradient id="grad-navy" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#022E8D"/><stop offset="100%" stop-color="#0954CE"/>
  </linearGradient>
  <linearGradient id="grad-gold" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#FCAA05"/><stop offset="100%" stop-color="#FECF73"/>
  </linearGradient>
</defs>
{bg_rect}
'''


def _est_text_w(text: str, size: float, bold: bool = False, mono: bool = False) -> float:
    """Calibrated width estimate (px) for Helvetica Neue / Arial / Menlo at given font-size."""
    if not text:
        return 0.0
    if mono:
        return len(text) * size * 0.61
    # Narrow/wide character weighting for accurate fit without clipping
    w = 0.0
    for ch in text:
        if ch in " ilI1.,;:|!'()[]":
            w += 0.28
        elif ch in "ftjr-/":
            w += 0.36
        elif ch in "mwMW@%&":
            w += 0.80
        elif ch.isupper():
            w += 0.66
        else:
            w += 0.53
    return w * size * (1.06 if bold else 1.0)


def _fit_size(text: str, target: float, max_w: float, min_size: float = 9.8,
              bold: bool = False, mono: bool = False) -> float:
    est = _est_text_w(text, target, bold=bold, mono=mono)
    if est <= max_w or est <= 0:
        return target
    return max(min_size, target * (max_w / est))


def svg_title(w: int, title: str, subtitle: str = "", y: int = 30, left_accent: bool = False) -> str:
    max_w = w - (64 if left_accent else 40)
    t_sz = _fit_size(title, 21.5, max_w, min_size=15.0, bold=True)
    s_sz = _fit_size(subtitle, 13.0, max_w, min_size=10.5, bold=False) if subtitle else 13.0
    if left_accent:
        out = [
            f'<rect x="24" y="{y-19}" width="5.5" height="{40 if subtitle else 24}" rx="2" fill="{C["gold"]}"/>',
            f'<text data-kit="1" x="38" y="{y}" font-family="{FONT_HEAD}" font-size="{t_sz:.1f}" font-weight="700" fill="{C["navy"]}">{esc(title)}</text>',
        ]
        if subtitle:
            out.append(f'<text data-kit="1" x="38" y="{y+18}" font-family="{FONT_SANS}" font-size="{s_sz:.1f}" font-weight="500" fill="{C["muted"]}">{esc(subtitle)}</text>')
        return "\n".join(out)
    out = [
        f'<text data-kit="1" x="{w/2:.1f}" y="{y}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="{t_sz:.1f}" font-weight="700" fill="{C["navy"]}">{esc(title)}</text>',
    ]
    if subtitle:
        out.append(f'<text data-kit="1" x="{w/2:.1f}" y="{y+18}" text-anchor="middle" font-family="{FONT_SANS}" font-size="{s_sz:.1f}" font-weight="500" fill="{C["muted"]}">{esc(subtitle)}</text>')
    return "\n".join(out)


def multiline_text(
    x: float, y: float, lines: list[str], size: float = 10.5, fill: str = "#0F172A",
    anchor: str = "middle", weight: str = "500", line_h: float = 14.0, font: str = FONT_SANS,
    bold_first: bool = False, first_fill: str | None = None, first_size: float | None = None,
    max_w: float | None = None,
) -> str:
    # Boost readable sizes by ~1.30x while preserving vertical centre of the original text block
    n = len(lines)
    orig_mid = y + (n - 1) * line_h / 2.0
    b_size = max(10.6, min(13.6, size * 1.28))
    b_first = max(11.8, min(14.8, (first_size or size) * 1.26)) if (bold_first or first_size) else b_size
    b_lh = max(line_h, b_size * 1.22)
    # Keep block centered around original midpoint (prevent drifting outside polygons/footers)
    start_y = orig_mid - (n - 1) * b_lh / 2.0
    if fill in ("#1C1916", "#5C584E"):
        fill = C["ink"]
    eff_weight = "500" if weight == "400" else weight
    is_mono = font == FONT_MONO

    parts = []
    for i, ln in enumerate(lines):
        w_i = "700" if (i == 0 and bold_first) else eff_weight
        f_i = first_fill if (i == 0 and first_fill) else fill
        s_i = b_first if i == 0 else b_size
        if max_w:
            s_i = _fit_size(ln, s_i, max_w, min_size=9.5, bold=(w_i == "700"), mono=is_mono)
        parts.append(
            f'<text data-kit="1" x="{x:.1f}" y="{start_y + i * b_lh:.1f}" text-anchor="{anchor}" '
            f'font-family="{font}" font-size="{s_i:.1f}" font-weight="{w_i}" fill="{f_i}">{esc(ln)}</text>'
        )
    return "\n".join(parts)


# === CUSTOM VECTOR ICONS ===
def icon_shield(cx: float, cy: float, r: float = 11, fill: str = "#022E8D", stroke: str = "#FFFFFF") -> str:
    d = (
        f"M {cx:.1f} {cy-r:.1f} L {cx+r*0.88:.1f} {cy-r*0.55:.1f} "
        f"V {cy+r*0.1:.1f} C {cx+r*0.88:.1f} {cy+r*0.68:.1f} {cx:.1f} {cy+r:.1f} {cx:.1f} {cy+r:.1f} "
        f"C {cx:.1f} {cy+r:.1f} {cx-r*0.88:.1f} {cy+r*0.68:.1f} {cx-r*0.88:.1f} {cy+r*0.1:.1f} "
        f"V {cy-r*0.55:.1f} Z"
    )
    chk = f"M {cx-r*0.35:.1f} {cy:.1f} L {cx-r*0.08:.1f} {cy+r*0.3:.1f} L {cx+r*0.4:.1f} {cy-r*0.28:.1f}"
    return f'<path d="{d}" fill="{fill}"/><path d="{chk}" fill="none" stroke="{stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'


def icon_lock(cx: float, cy: float, r: float = 9, fill: str = "#B91C1C") -> str:
    return (
        f'<path d="M {cx-r*0.48:.1f} {cy-r*0.1:.1f} V {cy-r*0.55:.1f} a {r*0.48:.1f} {r*0.48:.1f} 0 0 1 {r*0.96:.1f} 0 V {cy-r*0.1:.1f}" '
        f'fill="none" stroke="{fill}" stroke-width="2.1"/>'
        f'<rect x="{cx-r*0.72:.1f}" y="{cy-r*0.15:.1f}" width="{r*1.44:.1f}" height="{r*1.05:.1f}" rx="2" fill="{fill}"/>'
        f'<circle cx="{cx:.1f}" cy="{cy+r*0.35:.1f}" r="{r*0.18:.1f}" fill="#FFFFFF"/>'
    )


def icon_diode(cx: float, cy: float, r: float = 13, fill: str = "#B91C1C") -> str:
    """True electrical/optical one-way diode symbol (triangle + vertical stop-bar)."""
    return (
        f'<polygon points="{cx-r:.1f},{cy-r*0.8:.1f} {cx+r*0.55:.1f},{cy:.1f} {cx-r:.1f},{cy+r*0.8:.1f}" fill="{fill}"/>'
        f'<rect x="{cx+r*0.55:.1f}" y="{cy-r*0.85:.1f}" width="3.5" height="{r*1.7:.1f}" fill="{fill}"/>'
    )


def icon_clock(cx: float, cy: float, r: float = 11, col: str = "#B85C38") -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="2.2"/>'
        f'<path d="M {cx:.1f} {cy-r*0.55:.1f} V {cy:.1f} L {cx+r*0.42:.1f} {cy+r*0.25:.1f}" '
        f'fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round"/>'
    )


# === 16 NON-BOILERPLATE GEOMETRIC PRIMITIVES ===

def chevron_stage(x: float, y: float, w: float, h: float, tip: float, fill: str, stroke: str, first: bool = False) -> str:
    """Pointed interlocking chevron polygon."""
    if first:
        pts = f"{x},{y} {x+w-tip},{y} {x+w},{y+h/2} {x+w-tip},{y+h} {x},{y+h}"
    else:
        pts = f"{x},{y} {x+w-tip},{y} {x+w},{y+h/2} {x+w-tip},{y+h} {x},{y+h} {x+tip},{y+h/2}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="2" filter="url(#sh-sm)"/>'


def hexagon_node(cx: float, cy: float, rx: float, ry: float, fill: str, stroke: str, sw: float = 2.2) -> str:
    """Architectural stretched hexagon (flat top/bottom, pointed left/right)."""
    dx = rx * 0.28
    pts = (
        f"{cx-rx+dx:.1f},{cy-ry:.1f} {cx+rx-dx:.1f},{cy-ry:.1f} {cx+rx:.1f},{cy:.1f} "
        f"{cx+rx-dx:.1f},{cy+ry:.1f} {cx-rx+dx:.1f},{cy+ry:.1f} {cx-rx:.1f},{cy:.1f}"
    )
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" filter="url(#sh)"/>'


def octagon_node(cx: float, cy: float, rx: float, ry: float, fill: str, stroke: str, sw: float = 2.5) -> str:
    """Cut-corner octagonal hub."""
    c = min(rx, ry) * 0.36
    pts = (
        f"{cx-rx+c:.1f},{cy-ry:.1f} {cx+rx-c:.1f},{cy-ry:.1f} {cx+rx:.1f},{cy-ry+c:.1f} {cx+rx:.1f},{cy+ry-c:.1f} "
        f"{cx+rx-c:.1f},{cy+ry:.1f} {cx-rx+c:.1f},{cy+ry:.1f} {cx-rx:.1f},{cy+ry-c:.1f} {cx-rx:.1f},{cy-ry+c:.1f}"
    )
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" filter="url(#sh)"/>'


def diamond_gate(cx: float, cy: float, rx: float, ry: float, fill: str, stroke: str) -> str:
    pts = f"{cx:.1f},{cy-ry:.1f} {cx+rx:.1f},{cy:.1f} {cx:.1f},{cy+ry:.1f} {cx-rx:.1f},{cy:.1f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="2" filter="url(#sh-sm)"/>'


def cylinder_store(x: float, y: float, w: float, h: float, fill: str, top_fill: str, stroke: str) -> str:
    """True 3D database / WORM / blob store cylinder."""
    ry = min(11.0, h * 0.16)
    cx = x + w / 2
    body = (
        f"M {x:.1f} {y+ry:.1f} V {y+h-ry:.1f} "
        f"A {w/2:.1f} {ry:.1f} 0 0 0 {x+w:.1f} {y+h-ry:.1f} "
        f"V {y+ry:.1f} Z"
    )
    return (
        f'<path d="{body}" fill="{fill}" stroke="{stroke}" stroke-width="1.8" filter="url(#sh-sm)"/>'
        f'<ellipse cx="{cx:.1f}" cy="{y+ry:.1f}" rx="{w/2:.1f}" ry="{ry:.1f}" fill="{top_fill}" stroke="{stroke}" stroke-width="1.8"/>'
    )


def isometric_slab(x: float, y: float, w: float, h: float, depth_x: float, depth_y: float,
                   top_fill: str, front_fill: str, side_fill: str, stroke: str) -> str:
    """3D extruded architectural layer slab (top parallelogram + front face + right edge)."""
    top = f"{x+depth_x},{y} {x+w+depth_x},{y} {x+w},{y+depth_y} {x},{y+depth_y}"
    front = f"{x},{y+depth_y} {x+w},{y+depth_y} {x+w},{y+depth_y+h} {x},{y+depth_y+h}"
    side = f"{x+w},{y+depth_y} {x+w+depth_x},{y} {x+w+depth_x},{y+h} {x+w},{y+depth_y+h}"
    return (
        f'<g filter="url(#sh-sm)">'
        f'<polygon points="{side}" fill="{side_fill}" stroke="{stroke}" stroke-width="1.4"/>'
        f'<polygon points="{front}" fill="{front_fill}" stroke="{stroke}" stroke-width="1.4"/>'
        f'<polygon points="{top}" fill="{top_fill}" stroke="{stroke}" stroke-width="1.4"/>'
        f'</g>'
    )


def pill_badge(cx: float, cy: float, w: float, h: float, text: str, bg: str, fg: str = "#FFFFFF",
               stroke: str = "", size: float = 9.2, font: str = FONT_HEAD) -> str:
    b_size = max(10.2, min(12.8, size * 1.32))
    needed_w = _est_text_w(text, b_size, bold=True, mono=(font == FONT_MONO)) + 14.0
    eff_w = max(w, needed_w)
    eff_h = max(h, b_size + 8.5)
    st = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ""
    return (
        f'<rect x="{cx-eff_w/2:.1f}" y="{cy-eff_h/2:.1f}" width="{eff_w:.1f}" height="{eff_h:.1f}" rx="{eff_h/2:.1f}" fill="{bg}"{st}/>'
        f'<text data-kit="1" x="{cx:.1f}" y="{cy+b_size*0.36:.1f}" text-anchor="middle" font-family="{font}" '
        f'font-size="{b_size:.1f}" font-weight="700" fill="{fg}">{esc(text)}</text>'
    )


def stamp_verdict(cx: float, cy: float, w: float, h: float, title: str, sub: str,
                  bg: str, stroke: str, fg: str, rot: float = 0.0) -> str:
    """Crisp editorial verdict stamp (double-ruled architectural seal) with large auto-fit typography."""
    tr = f' transform="rotate({rot:.1f} {cx:.1f} {cy:.1f})"' if rot else ""
    sub_lines = [ln.strip() for ln in sub.split("\n") if ln.strip()] if sub else []
    n_sub = len(sub_lines)
    avail_w = w - 16.0
    t_sz = _fit_size(title, 13.6, avail_w, min_size=10.5, bold=True)
    s_sz = min((_fit_size(ln, 11.4, avail_w, min_size=9.4, bold=False) for ln in sub_lines), default=11.4)
    lh = max(13.0, s_sz * 1.2)
    total_h = t_sz + (lh * n_sub + 4 if n_sub else 0)
    ty = cy - total_h / 2.0 + t_sz * 0.82
    sub_svg = "".join(
        f'<text data-kit="1" x="{cx:.1f}" y="{ty + t_sz * 0.35 + lh * (i + 0.85):.1f}" text-anchor="middle" '
        f'font-family="{FONT_SANS}" font-size="{s_sz:.1f}" font-weight="600" fill="{C["ink"]}">{esc(ln)}</text>'
        for i, ln in enumerate(sub_lines)
    )
    return (
        f'<g{tr} filter="url(#sh-sm)">'
        f'<rect x="{cx-w/2:.1f}" y="{cy-h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{bg}" stroke="{stroke}" stroke-width="2.4"/>'
        f'<rect x="{cx-w/2+3.5:.1f}" y="{cy-h/2+3.5:.1f}" width="{w-7:.1f}" height="{h-7:.1f}" rx="2" fill="none" stroke="{stroke}" stroke-width="0.9" stroke-dasharray="3,2"/>'
        f'<text data-kit="1" x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="{t_sz:.1f}" font-weight="700" fill="{fg}">{esc(title)}</text>'
        + sub_svg
        + '</g>'
    )


def ribbon_card(x: float, y: float, w: float, h: float, accent: str, bg: str, title: str,
                lines: list[str], num: str = "", title_size: float = 11.2, body_size: float = 9.5,
                line_h: float = 13.0, top_stripe: bool = False) -> str:
    """Clean editorial card with bold auto-fitted typography filling card width & height cleanly."""
    parts = [f'<g filter="url(#sh-sm)">']
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" fill="{bg}" stroke="{C["line"]}" stroke-width="1.1"/>')
    if top_stripe:
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="4.8" fill="{accent}"/>')
        tx = x + 8.5
        top_pad = 6.5
    else:
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="5.0" height="{h:.1f}" fill="{accent}"/>')
        tx = x + 10.5
        top_pad = 4.0

    avail_w = max(40.0, (x + w) - tx - 6.5)
    target_ts = max(12.0, min(14.5, title_size * 1.30))
    target_bs = max(10.8, min(13.2, body_size * 1.38))

    bw = 0.0
    if num:
        n_sz = 9.8
        bw = max(23.0, _est_text_w(num, n_sz, bold=True) + 10.0)
        ts = _fit_size(title, target_ts, max(30.0, avail_w - bw - 5.5), min_size=10.2, bold=True)
    else:
        ts = _fit_size(title, target_ts, avail_w, min_size=10.2, bold=True)

    # Fit body font size to BOTH widest line (horizontal) AND available card height (vertical)
    if lines:
        horiz_bs = min(_fit_size(ln, target_bs, avail_w, min_size=9.5, bold=False) for ln in lines)
        avail_body_h = max(12.0, h - top_pad - ts - 10.0)
        max_lh_for_h = avail_body_h / max(1, len(lines))
        vert_bs = max(9.2, min(target_bs, max_lh_for_h / 1.16))
        bs = min(horiz_bs, vert_bs)
        eff_lh = min(bs * 1.36, max_lh_for_h)
        eff_lh = max(bs * 1.12, eff_lh)
    else:
        bs = target_bs
        eff_lh = bs * 1.25

    ty = y + top_pad + ts + 2.0
    if num:
        bh = max(15.0, ts + 2.5)
        parts.append(
            f'<rect x="{tx:.1f}" y="{ty - bh + 2.5:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{accent}"/>'
            f'<text data-kit="1" x="{tx+bw/2:.1f}" y="{ty - 0.5:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="9.8" font-weight="700" fill="#FFFFFF">{esc(num)}</text>'
        )
        parts.append(f'<text data-kit="1" x="{tx+bw+5.5:.1f}" y="{ty:.1f}" font-family="{FONT_HEAD}" font-size="{ts:.1f}" font-weight="700" fill="{accent}">{esc(title)}</text>')
    else:
        parts.append(f'<text data-kit="1" x="{tx:.1f}" y="{ty:.1f}" font-family="{FONT_HEAD}" font-size="{ts:.1f}" font-weight="700" fill="{accent}">{esc(title)}</text>')

    body_start_y = ty + bs + 4.5
    for i, ln in enumerate(lines):
        parts.append(
            f'<text data-kit="1" x="{tx:.1f}" y="{body_start_y + i * eff_lh:.1f}" font-family="{FONT_SANS}" font-size="{bs:.1f}" font-weight="500" fill="{C["ink"]}">{esc(ln)}</text>'
        )
    parts.append("</g>")
    return "\n".join(parts)


def firewall_barrier(x: float, y: float, w: float, h: float, label: str, vertical: bool = True) -> str:
    """Bold hatched crimson physical/residency barrier wall."""
    out = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#FEF2F2" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="5,3"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="url(#hatch-red)"/>',
    ]
    if vertical:
        cx, cy = x + w / 2, y + h / 2
        fs = _fit_size(label, 12.2, max(40.0, h - 14.0), min_size=9.5, bold=True)
        out.append(
            f'<text data-kit="1" x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" '
            f'font-size="{fs:.1f}" font-weight="700" fill="{C["red"]}" transform="rotate(-90 {cx:.1f} {cy:.1f})">{esc(label)}</text>'
        )
    else:
        cx, cy = x + w / 2, y + h / 2 + 4.2
        fs = _fit_size(label, 12.5, max(40.0, w - 16.0), min_size=9.5, bold=True)
        out.append(
            f'<text data-kit="1" x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" '
            f'font-size="{fs:.1f}" font-weight="700" fill="{C["red"]}">{esc(label)}</text>'
        )
    return "\n".join(out)


def _boost_raw_svg_texts(svg_body: str) -> str:
    """Boost any raw <text> elements (not emitted by kit helpers) that use tiny 7-11px fonts."""
    def repl(m: re.Match[str]) -> str:
        tag = m.group(0)
        if 'data-kit="1"' in tag:
            return tag
        m_fs = re.search(r'font-size="([0-9.]+)"', tag)
        if not m_fs:
            return tag
        fs = float(m_fs.group(1))
        if fs >= 13.5 or fs <= 0:
            return tag
        new_fs = max(10.4, min(13.5, fs * 1.28))
        tag = re.sub(r'font-size="[0-9.]+"', f'font-size="{new_fs:.1f}"', tag, count=1)
        if 'font-weight=' not in tag:
            tag = tag.replace('<text ', '<text font-weight="600" ', 1)
        tag = tag.replace('fill="#5C584E"', 'fill="#374151"').replace('fill="#1C1916"', 'fill="#0F172A"')
        return tag
    return re.sub(r'<text\b[^>]*>', repl, svg_body)


def render_svg(svg_body: str, out_png: Path, width: int = 1600, boost_raw: bool = True, trim_margin: int = 18) -> Path:
    """Compile SVG string to crisp PNG via rsvg-convert (Cairo + Pango), with optional raw-text boost & tight trim."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    is_cover = "cover" in out_png.name.lower()
    final_svg = _boost_raw_svg_texts(svg_body) if (boost_raw and not is_cover) else svg_body
    with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8", delete=False) as tf:
        tf.write(final_svg)
        svg_tmp = Path(tf.name)
    try:
        res = subprocess.run(
            ["rsvg-convert", "-w", str(width), "-o", str(out_png), str(svg_tmp)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"rsvg-convert failed for {out_png}: {res.stderr}")
    finally:
        svg_tmp.unlink(missing_ok=True)

    # Flatten alpha to opaque white & tighten excessive blank outer margins (skipping Cover)
    if not is_cover:
        with Image.open(out_png) as im:
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[3])
                rgb = canvas
            else:
                rgb = im.convert("RGB")
            if trim_margin > 0:
                bg = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
                diff = ImageChops.difference(rgb, bg)
                bbox = diff.getbbox()
                if bbox:
                    x0 = max(0, bbox[0] - trim_margin)
                    y0 = max(0, bbox[1] - trim_margin)
                    x1 = min(rgb.width, bbox[2] + trim_margin)
                    y1 = min(rgb.height, bbox[3] + trim_margin)
                    # Only crop if it trims meaningful dead whitespace (>2%)
                    if (x1 - x0) < rgb.width * 0.98 or (y1 - y0) < rgb.height * 0.98:
                        rgb = rgb.crop((x0, y0, x1, y1))
            rgb.save(out_png, format="PNG", compress_level=6)
    return out_png
