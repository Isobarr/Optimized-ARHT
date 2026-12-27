"""The storm chasers' reports (reports.py) as a GR2Analyst / Supercell-Wx placefile (/poll/reports.txt), laid out as
the National Weather Service's Local Storm Reports: one icon per report where the event was (a tornado where the
tornado was, hail and wind where the chaser met them), the hail size or gust beside it, and on hover the event, its
local time, where (miles and direction from the nearest town, the county), who reported it and their remark.

The icons (/poll/report-tiles-2.png; the map draws the same ones, app.js reportIcon) are GR2Analyst's storm-report tiles, from the
user's own icon sheet (data/icons/lsr_icons.png): hail and wind have the size or the gust printed in the foot, the sky darker the
worse it is.  That sheet has no wall cloud, so those two are drawn here to match.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from . import PROJECT
from .metars import _segment, png

ICONS = PROJECT / "data" / "icons"
ICON = 32                                            # px: a cell of the sheet; a tile is TILE_W wide in it
TILE_W = 23
# kind: (its first icon in the sheet, the LSR's event name); hail and wind have one per LEVELS step
KINDS = {"tornado": (1, "TORNADO"), "funnel": (2, "FUNNEL CLOUD"), "wall": (3, "WALL CLOUD"), "rotwall": (4, "WALL CLOUD"),
         "hail": (5, "HAIL"), "wind": (10, "TSTM WND GST")}
LEVELS = {"hail": (1.0, 1.75, 2.5, 4.0), "wind": (58.0, 65.0, 75.0, 90.0)}      # in, mph: where the next icon starts (app.js REP_LEVELS)
SHEET_ICONS = 14
# kind: (x, y, height) px of its first tile in lsr_icons.png, 37 px apart
TILES = {"tornado": (148, 111, 37), "funnel": (0, 74, 37), "hail": (0, 377, 48), "wind": (0, 857, 48)}


def number(kind: str, size: float = 0.0) -> int:
    """The icon's number in the sheet (from 1)."""
    return KINDS[kind][0] + sum(size >= at for at in LEVELS.get(kind, ()))


def _wall(rotating: bool, ss: int = 4) -> np.ndarray:
    """A wall cloud's tile, ICON * ss px a side: a block lowered under the cloud base (turning: an arrow round it)."""
    n, c = ICON * ss, ICON * ss / 2.0
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5 - c) / ss                          # icon px about the centre, y down
    r = 1.6
    qx, qy = np.abs(xx) - (TILE_W / 2 - r), np.abs(yy) - (TILE_W / 2 - r)
    sdf = (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r) * ss
    outer, inner = np.clip(0.5 - sdf, 0.0, 1.0), np.clip(0.5 - (sdf + 0.7 * ss), 0.0, 1.0)      # the tile, inside its black edge
    rgb = np.full((n, n, 3), 193.0)

    def line(p, q, w, grey):
        ink = np.zeros((n, n))
        _segment(ink, (c + p[0] * ss, c + p[1] * ss), (c + q[0] * ss, c + q[1] * ss), w * ss, 1.0)
        rgb[:] = rgb * (1.0 - ink[..., None]) + grey * ink[..., None]

    rgb[(yy < 0.6 + 0.5 * np.sin(1.3 * xx)) & (np.abs(xx) < 5.6 - 0.22 * (yy + 6.0))] = 84
    rgb[yy < -6.0 + 0.7 * np.sin(0.7 * xx + 0.6)] = 84
    for x0, x1, y in ((-3.4, 2.6, -4.6), (-1.5, 3.8, -2.6), (-3.6, 0.6, -0.9)):
        line((x0, y), (x1, y), 0.6, 128.0)
    if rotating:
        a = np.radians(np.linspace(165.0, 15.0, 12))
        for a0, a1 in zip(a[:-1], a[1:]):
            line((8.0 * np.cos(a0), -0.6 + 4.0 * np.sin(a0)), (8.0 * np.cos(a1), -0.6 + 4.0 * np.sin(a1)), 1.3, 255.0)
        for q in ((4.6, 0.2), (8.4, 3.4)):
            line((7.8, 0.2), q, 1.3, 255.0)
    rgb[yy > 6.0 - 0.5 * np.sin(0.5 * xx)] = (4, 126, 16)
    return np.rint(np.concatenate([rgb * inner[..., None], outer[..., None] * 255.0], axis=2)).astype(np.uint8)


_SHEETS: dict = {}


def icon_sheet(zoom: int = 1) -> bytes:
    """The icons in one row (PNG), numbered as number(), in cells of ICON * ``zoom`` px (the placefile's 1, the map's 2)."""
    if zoom not in _SHEETS:
        from PIL import Image
        cell, src = ICON * zoom, Image.open(ICONS / "lsr_icons.png").convert("RGBA")
        out = Image.new("RGBA", (SHEET_ICONS * cell, cell))
        for kind, (first, _) in KINDS.items():
            for v in range(len(LEVELS.get(kind, ())) + 1):
                if kind in TILES:
                    x, y, h = TILES[kind]
                    im = src.crop((x + 37 * v, y, x + 37 * v + 37, y + h))
                    im = im.resize((TILE_W * zoom, round(h * TILE_W / 37 * zoom)), Image.Resampling.LANCZOS)
                else:
                    im = Image.fromarray(_wall(kind == "rotwall")).resize((cell, cell), Image.Resampling.BOX)
                out.paste(im, ((first - 1 + v) * cell + (cell - im.width) // 2, (cell - im.height) // 2))
        _SHEETS[zoom] = png(np.asarray(out))
    return _SHEETS[zoom]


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
        hover = "\\n".join(s for s in (f"{KINDS[kind][1]}  {when}", where[:1].upper() + where[1:], county,
                                        f"Source: {q.get('who', '')} ({q.get('name', '')})",
                                        remark[:1].upper() + remark[1:] + "." if remark else "") if s)
        hover = hover.replace('"', "'")
        size = float(q.get({"hail": "hail", "wind": "mph"}.get(kind, ""), 0) or 0.0)
        lines += [f"Object: {la:.4f},{lo:.4f}", "Threshold: 999", f'Icon: 0,0,000,1,{number(kind, size)},"{hover}"']
        if size:                                                # the size or the gust in the tile's foot
            lines += ["Color: 255 255 255", f'Text: 0, -9, 1, "{size:g}"']
        lines.append("End:")
    return "\n".join(lines) + "\n"
