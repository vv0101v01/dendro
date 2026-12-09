"""Minimal dependency-free SVG plotting (inline, sandbox-safe)."""
from __future__ import annotations

import math
from typing import Sequence

PALETTE = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280", "#4a5568"]


def line_chart(series: Sequence[dict], width: int = 560, height: int = 320,
               title: str = "", xlabel: str = "", ylabel: str = "",
               logx: bool = False, logy: bool = False,
               point_marks: bool = True) -> str:
    """series: [{'label': str, 'points': [(x, y), ...], 'dashed': bool}]"""
    pad_l, pad_r, pad_t, pad_b = 62, 16, 34, 44
    xs = [x for s in series for x, _ in s["points"]]
    ys = [y for s in series for _, y in s["points"]]
    tx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    ty = (lambda v: math.log10(v)) if logy else (lambda v: v)
    xs_t = [tx(v) for v in xs if (not logx or v > 0)]
    ys_t = [ty(v) for v in ys if (not logy or v > 0)]
    x0, x1 = min(xs_t), max(xs_t)
    y0, y1 = min(ys_t), max(ys_t)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    yr = y1 - y0
    y0, y1 = y0 - 0.06 * yr, y1 + 0.08 * yr
    W, H = width, height
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    def px(v):
        return pad_l + (tx(v) - x0) / (x1 - x0) * pw

    def py(v):
        return pad_t + ph - (ty(v) - y0) / (y1 - y0) * ph

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="100%" style="max-width:{W}px;font-family:ui-sans-serif,system-ui,sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    # axes
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#a0aec0"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#a0aec0"/>')
    # ticks
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        y = pad_t + ph - (yv - y0) / (y1 - y0) * ph
        lab = (10 ** yv) if logy else yv
        parts.append(f'<line x1="{pad_l - 4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#cbd5e0"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#4a5568" '
                     f'text-anchor="end">{_fmt(lab)}</text>')
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="#edf2f7"/>')
    for i in range(5):
        xv = x0 + (x1 - x0) * i / 4
        x = pad_l + (xv - x0) / (x1 - x0) * pw
        lab = (10 ** xv) if logx else xv
        parts.append(f'<text x="{x:.1f}" y="{pad_t + ph + 16}" font-size="11" fill="#4a5568" '
                     f'text-anchor="middle">{_fmt(lab)}</text>')
    # series
    for k, s in enumerate(series):
        colour = PALETTE[k % len(PALETTE)]
        pts = [(px(x), py(y)) for x, y in s["points"]
               if (not logx or x > 0) and (not logy or y > 0)]
        if not pts:
            continue
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2"{dash}/>')
        if point_marks:
            for x, y in pts:
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="{colour}"/>')
        # legend
        ly = pad_t + 12 + 18 * k
        parts.append(f'<line x1="{pad_l + pw - 148}" y1="{ly}" x2="{pad_l + pw - 124}" y2="{ly}" '
                     f'stroke="{colour}" stroke-width="2"{dash}/>')
        parts.append(f'<text x="{pad_l + pw - 118}" y="{ly + 4}" font-size="11" fill="#2d3748">'
                     f'{_esc(s["label"])}</text>')
    parts.append(f'<text x="{pad_l + pw / 2}" y="{H - 6}" font-size="11" fill="#4a5568" '
                 f'text-anchor="middle">{_esc(xlabel)}</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2}" font-size="11" fill="#4a5568" '
                 f'transform="rotate(-90 14 {pad_t + ph / 2})" text-anchor="middle">{_esc(ylabel)}</text>')
    parts.append(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a202c">'
                 f'{_esc(title)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def bar_chart(labels: Sequence[str], values: Sequence[float],
              width: int = 560, height: int = 300, title: str = "",
              ylabel: str = "") -> str:
    pad_l, pad_r, pad_t, pad_b = 62, 16, 34, 56
    W, H = width, height
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    vmax = max(values) * 1.15 or 1
    bw = pw / max(len(values), 1) * 0.6
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" '
             f'style="max-width:{W}px;font-family:ui-sans-serif,system-ui,sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#a0aec0"/>',
             f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#a0aec0"/>']
    for k, (lab, v) in enumerate(zip(labels, values)):
        x = pad_l + pw * (k + 0.5) / len(values) - bw / 2
        h = v / vmax * ph
        parts.append(f'<rect x="{x:.1f}" y="{pad_t + ph - h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                     f'fill="{PALETTE[k % len(PALETTE)]}" opacity="0.85" rx="3"/>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{pad_t + ph + 16}" font-size="10" fill="#4a5568" '
                     f'text-anchor="middle">{_esc(lab)}</text>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{pad_t + ph - h - 5:.1f}" font-size="10" '
                     f'fill="#2d3748" text-anchor="middle">{_fmt(v)}</text>')
    parts.append(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1a202c">{_esc(title)}</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2}" font-size="11" fill="#4a5568" '
                 f'transform="rotate(-90 14 {pad_t + ph / 2})" text-anchor="middle">{_esc(ylabel)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000 or a < 0.01:
        return f"{v:.1e}".replace("e-0", "e-").replace("e+0", "e")
    if a >= 10:
        return f"{v:.0f}"
    return f"{v:.2f}"


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
