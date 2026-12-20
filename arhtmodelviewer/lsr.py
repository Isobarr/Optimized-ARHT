"""The storm chasers' reports (reports.py) as a GR2Analyst / Supercell-Wx placefile (/poll/reports.txt), laid out as
the National Weather Service's Local Storm Reports: one icon per report where the event was (a tornado where the
tornado was, hail and wind where the chaser met them), the hail size or gust beside it, and on hover the event, its
local time, where (miles and direction from the nearest town, the county), who reported it and their remark.

The icons (/poll/report-icons.png, drawn here) are GR2Analyst's storm-report look: a purple rounded tile with a white funnel for
a tornado, an orange tile with a white four-point star for hail (a red one from 2 in, the significant-hail size) with the size
printed in its foot, a green triangle with the gust in it for wind; the wall cloud, rotating wall cloud and funnel cloud are
tiles of their own colour with a white glyph.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .metars import _segment, _triangle, png

ICON = 32
BIG_HAIL = 2.0                                       # in: from here the hail's tile is red (SPC's significant hail)
# kind: (icon number, tile colour, the LSR's event name); the red hail tile is icon 7
KINDS = {"tornado": (1, (192, 0, 192), "TORNADO"), "hail": (2, (255, 110, 5), "HAIL"),
         "wind": (3, (64, 255, 64), "TSTM WND GST"), "wall": (4, (120, 140, 160), "WALL CLOUD"),
         "rotwall": (5, (255, 154, 46), "WALL CLOUD"), "funnel": (6, (232, 190, 40), "FUNNEL CLOUD")}
HAIL_BIG = (7, (220, 25, 0))
SHEET_ICONS = 7
# the tornado's glyph: (y, centre x, half length) of each bar, top to bottom, in icon px about the centre (app.js tornadoIcon draws the same)
TORNADO_BARS = ((-7.0, 0.0, 7.4), (-3.5, 0.9, 5.4), (0.0, 1.6, 3.6), (3.5, 1.2, 2.0), (7.0, 0.0, 0.7))


def _box(xx, yy, c, hw, hh, r):
    """Coverage (0..1) of a rounded box of half-sizes hw x hh and corner radius r about (c, c), in supersampled pixels."""
    qx, qy = np.abs(xx - c) - (hw - r), np.abs(yy - c) - (hh - r)
    sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r
    return sdf


def _icon(kind: str, ss: int = 4) -> np.ndarray:
    n = ICON * ss
    c = n / 2.0
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    ink = np.zeros((n, n))
    P = lambda x, y: (c + x * ss, c + y * ss)
    line = lambda a, b, w=1.7: _segment(ink, P(*a), P(*b), w * ss, 1.0)
    col = np.array(KINDS["hail" if kind == "hail_big" else kind][1] if kind != "hail_big" else HAIL_BIG[1], float)
    bw = 1.3 * ss                                                         # the black border
    if kind == "wind":                                                    # a triangle point up
        outer, inner = np.zeros((n, n)), np.zeros((n, n))
        _triangle(outer, [P(0, -12.5), P(13, 10.5), P(-13, 10.5)], 1.0)
        _triangle(inner, [P(0, -9.2), P(10.2, 8.4), P(-10.2, 8.4)], 1.0)
    else:
        tall = kind in ("hail", "hail_big")
        sdf = _box(xx, yy, c, 11.5 * ss, (14.5 if tall else 11.5) * ss, 3.2 * ss)
        outer = np.clip(0.5 - sdf, 0.0, 1.0)
        inner = np.clip(0.5 - (sdf + bw), 0.0, 1.0)
    if kind in ("hail", "hail_big"):                                      # a four-point star above the size
        r = 6.6 * ss
        ax, ay = np.abs(xx - c) / r, np.abs(yy - c + 5.2 * ss) / r
        d = (ax ** 0.6 + ay ** 0.6) ** (1.0 / 0.6)
        ink = np.maximum(ink, np.clip((1.0 - d) * r / 1.6 + 0.5, 0.0, 1.0))
    elif kind == "tornado":                                               # a funnel of stacked bars, narrowing as it bends down
        for y, x, hw in TORNADO_BARS:
            line((x - hw, y), (x + hw, y), 2.4)
    elif kind == "wind":                                                  # the gust goes in the triangle as text
        pass
    elif kind == "funnel":                                                # a funnel that stops short of the ground
        line((-6.5, -6), (6.5, -6))
        _triangle(ink, [P(-4.8, -4.5), P(4.8, -4.5), P(0.0, 5.5)], 1.0)
    else:                                                                 # a wall cloud: a block lowered under the base
        line((-7.5, -5.5), (7.5, -5.5))
        _triangle(ink, [P(-3.8, -5.5), P(3.8, -5.5), P(3.8, 1.0)], 1.0)
        _triangle(ink, [P(-3.8, -5.5), P(3.8, 1.0), P(-3.8, 1.0)], 1.0)
        if kind == "rotwall":                                             # turning: an arc round it
            a = np.radians(np.linspace(200.0, 470.0, 10))
            for a0, a1 in zip(a[:-1], a[1:]):
                line((8.0 * np.cos(a0), -1.0 + 8.0 * np.sin(a0)), (8.0 * np.cos(a1), -1.0 + 8.0 * np.sin(a1)), 1.4)
    rgb = np.zeros((n, n, 3)) * (1.0 - outer[..., None]) + col * inner[..., None]
    rgb = rgb * (1.0 - ink[..., None] * inner[..., None]) + 255.0 * (ink * inner)[..., None]
    a = outer
    out = np.concatenate([rgb, a[..., None] * 255.0], axis=2).reshape(ICON, ss, ICON, ss, 4).mean(axis=(1, 3))
    return np.rint(out).astype(np.uint8)


_SHEET = None


def icon_sheet() -> bytes:
    """The placefile's icons in one row (PNG), numbered as KINDS."""
    global _SHEET
    if _SHEET is None:
        order = sorted(KINDS, key=lambda k: KINDS[k][0]) + ["hail_big"]
        _SHEET = png(np.concatenate([_icon(k) for k in order], axis=1))
    return _SHEET


def _header(icon_url: str, refresh: int) -> list:
    return ["; OARHT: storm reports (tornado, hail, wind, wall cloud, funnel cloud)", "Title: Storm Reports",
            f"RefreshSeconds: {int(refresh)}", "Threshold: 999",
            f'IconFile: 1, {ICON}, {ICON}, {ICON // 2}, {ICON // 2}, "{icon_url}"', 'Font: 1, 11, 1, "Arial"']


def _rows(sim) -> list:
    """(model t, x, y, kind, report) of every report the run holds, oldest first."""
    out = []
    for row in sim.reports.to_json():
        for q in row["reports"]:
            out.append((q["t"], q.get("tx", q["x"]), q.get("ty", q["y"]), "tornado", q))
    for q in sim.reports.storm_json():
        if q.get("kind") in KINDS:
            out.append((q["t"], q["x"], q["y"], q["kind"], q))
    return sorted(out, key=lambda r: r[0])


def placefile(sim, icon_url: str, refresh: int = 15) -> str:
    from . import counties
    lines = _header(icon_url, refresh)
    if sim is None or getattr(sim, "engine", None) is None or getattr(sim, "reports", None) is None:
        return "\n".join(lines) + "\n"
    proj, wc = sim.proj, sim.warnings
    cm = wc.county_map(proj)
    for t, x, y, kind, q in _rows(sim):
        la, lo = (float(np.ravel(v)[0]) for v in proj.inv(np.array([float(x)]), np.array([float(y)])))
        utc = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=sim.start_ms / 1000.0 + float(t))
        ci = cm.at(float(x), float(y)) if cm is not None else None
        loc, zone = counties.local(ci, utc)
        when = f"{loc.hour % 12 or 12}:{loc.minute:02d} {'AM' if loc.hour < 12 else 'PM'} {zone}"
        where = wc.locate(float(x), float(y), proj) or q.get("town", "")
        county = counties.label(ci) if ci is not None else ""
        remark = q.get("desc", "")
        if kind == "tornado" and q.get("off_mi") is not None:
            remark += f". Tornado {q['off_mi']} mi {q.get('toward', '')} of the reporter"
        hover = "\\n".join(s for s in (f"{KINDS[kind][2]}  {when}", where[:1].upper() + where[1:], county,
                                        f"Source: {q.get('who', '')} ({q.get('name', '')})",
                                        remark[:1].upper() + remark[1:] + "." if remark else "") if s)
        hover = hover.replace('"', "'")
        hail = float(q["hail"]) if kind == "hail" and q.get("hail") else 0.0
        num = KINDS[kind][0] if not hail else (HAIL_BIG[0] if hail >= BIG_HAIL else KINDS["hail"][0])
        lines += [f"Object: {la:.4f},{lo:.4f}", "Threshold: 999", f'Icon: 0,0,000,1,{num},"{hover}"']
        if hail:                                                # the size in the tile's foot: black on orange, white on red
            lines += ["Color: " + ("255 255 255" if hail >= BIG_HAIL else "0 0 0"), f'Text: 0, -9, 2, "{hail:g}"']
        elif kind == "wind" and q.get("mph"):                   # the gust in the triangle
            lines += ["Color: 0 0 0", f'Text: 0, -3, 2, "{int(q["mph"])}"']
        lines.append("End:")
    return "\n".join(lines) + "\n"
