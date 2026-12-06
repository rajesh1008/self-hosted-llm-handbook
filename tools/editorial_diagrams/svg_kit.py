#!/usr/bin/env python3
"""Editorial Bespoke SVG Diagram Studio (16 distinct non-boilerplate visual metaphors).

Renders ultra-crisp, light-background vector diagrams via rsvg-convert (Cairo + Pango + HarfBuzz).
Never produces boilerplate uniform matplotlib rounded boxes.
"""
from __future__ import annotations

import html
import math
import subprocess
import tempfile
from pathlib import Path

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
    "ink": "#1C1916",
    "muted": "#5C584E",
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


def svg_title(w: int, title: str, subtitle: str = "", y: int = 32, left_accent: bool = False) -> str:
    if left_accent:
        out = [
            f'<rect x="24" y="{y-18}" width="5" height="{36 if subtitle else 22}" rx="2" fill="{C["gold"]}"/>',
            f'<text x="38" y="{y}" font-family="{FONT_HEAD}" font-size="18.5" font-weight="700" fill="{C["navy"]}">{esc(title)}</text>',
        ]
        if subtitle:
            out.append(f'<text x="38" y="{y+17}" font-family="{FONT_SANS}" font-size="11.2" fill="{C["muted"]}">{esc(subtitle)}</text>')
        return "\n".join(out)
    out = [
        f'<text x="{w/2:.1f}" y="{y}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="18.5" font-weight="700" fill="{C["navy"]}">{esc(title)}</text>',
    ]
    if subtitle:
        out.append(f'<text x="{w/2:.1f}" y="{y+17}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.2" fill="{C["muted"]}">{esc(subtitle)}</text>')
    return "\n".join(out)


def multiline_text(
    x: float, y: float, lines: list[str], size: float = 10.5, fill: str = "#1C1916",
    anchor: str = "middle", weight: str = "400", line_h: float = 14.0, font: str = FONT_SANS,
    bold_first: bool = False, first_fill: str | None = None, first_size: float | None = None,
) -> str:
    parts = []
    for i, ln in enumerate(lines):
        w_i = "700" if (i == 0 and bold_first) else weight
        f_i = first_fill if (i == 0 and first_fill) else fill
        s_i = first_size if (i == 0 and first_size) else size
        parts.append(
            f'<text x="{x:.1f}" y="{y + i * line_h:.1f}" text-anchor="{anchor}" '
            f'font-family="{font}" font-size="{s_i}" font-weight="{w_i}" fill="{f_i}">{esc(ln)}</text>'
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
    st = f' stroke="{stroke}" stroke-width="1.4"' if stroke else ""
    return (
        f'<rect x="{cx-w/2:.1f}" y="{cy-h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="{bg}"{st}/>'
        f'<text x="{cx:.1f}" y="{cy+size*0.36:.1f}" text-anchor="middle" font-family="{font}" '
        f'font-size="{size}" font-weight="700" fill="{fg}">{esc(text)}</text>'
    )


def stamp_verdict(cx: float, cy: float, w: float, h: float, title: str, sub: str,
                  bg: str, stroke: str, fg: str, rot: float = 0.0) -> str:
    """Crisp editorial verdict stamp (double-ruled architectural seal) supporting multi-line sub."""
    tr = f' transform="rotate({rot:.1f} {cx:.1f} {cy:.1f})"' if rot else ""
    sub_lines = [ln.strip() for ln in sub.split("\n") if ln.strip()] if sub else []
    n_sub = len(sub_lines)
    ty = cy - (8 if n_sub >= 2 else (4 if n_sub == 1 else -4))
    sub_svg = "".join(
        f'<text x="{cx:.1f}" y="{ty + 14 + i*12:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="8.8" fill="{C["ink"]}">{esc(ln)}</text>'
        for i, ln in enumerate(sub_lines)
    )
    return (
        f'<g{tr} filter="url(#sh-sm)">'
        f'<rect x="{cx-w/2:.1f}" y="{cy-h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{bg}" stroke="{stroke}" stroke-width="2.4"/>'
        f'<rect x="{cx-w/2+3.5:.1f}" y="{cy-h/2+3.5:.1f}" width="{w-7:.1f}" height="{h-7:.1f}" rx="2" fill="none" stroke="{stroke}" stroke-width="0.9" stroke-dasharray="3,2"/>'
        f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="11.0" font-weight="700" fill="{fg}">{esc(title)}</text>'
        + sub_svg
        + '</g>'
    )


def ribbon_card(x: float, y: float, w: float, h: float, accent: str, bg: str, title: str,
                lines: list[str], num: str = "", title_size: float = 11.2, body_size: float = 9.5,
                line_h: float = 13.0, top_stripe: bool = False) -> str:
    """Clean editorial card with sharp 4px colour bar (left or top) — NOT a heavy matplotlib rounded box."""
    parts = [f'<g filter="url(#sh-sm)">']
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" fill="{bg}" stroke="{C["line"]}" stroke-width="1"/>')
    if top_stripe:
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="4.5" fill="{accent}"/>')
        tx = x + 10
        ty = y + 20
    else:
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="4.8" height="{h:.1f}" fill="{accent}"/>')
        tx = x + 13
        ty = y + 18
    if num:
        bw = max(22, int(len(num) * 6.5 + 10))
        parts.append(
            f'<rect x="{tx:.1f}" y="{ty-11:.1f}" width="{bw}" height="14.5" rx="2.5" fill="{accent}"/>'
            f'<text x="{tx+bw/2:.1f}" y="{ty-0.2:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" font-size="8.6" font-weight="700" fill="#FFFFFF">{esc(num)}</text>'
        )
        parts.append(f'<text x="{tx+bw+6:.1f}" y="{ty:.1f}" font-family="{FONT_HEAD}" font-size="{title_size}" font-weight="700" fill="{accent}">{esc(title)}</text>')
    else:
        parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-family="{FONT_HEAD}" font-size="{title_size}" font-weight="700" fill="{accent}">{esc(title)}</text>')
    for i, ln in enumerate(lines):
        parts.append(
            f'<text x="{tx:.1f}" y="{ty + 15 + i * line_h:.1f}" font-family="{FONT_SANS}" font-size="{body_size}" fill="{C["ink"]}">{esc(ln)}</text>'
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
        out.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" '
            f'font-size="9.5" font-weight="700" fill="{C["red"]}" transform="rotate(-90 {cx:.1f} {cy:.1f})">{esc(label)}</text>'
        )
    else:
        cx, cy = x + w / 2, y + h / 2 + 3.5
        out.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-family="{FONT_HEAD}" '
            f'font-size="10" font-weight="700" fill="{C["red"]}">{esc(label)}</text>'
        )
    return "\n".join(out)


def render_svg(svg_body: str, out_png: Path, width: int = 1600) -> Path:
    """Compile SVG string to crisp PNG via rsvg-convert (Cairo + Pango)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8", delete=False) as tf:
        tf.write(svg_body)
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
    return out_png
