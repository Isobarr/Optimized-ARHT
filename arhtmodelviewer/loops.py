"""Radar loops from a run's Level II files: one radar (a WSR-88D, a TDWR, a DOW...), up to four products (side by side
or one after another), one tilt, a range of its volumes, as an MP4 (up to 4K at 60 fps) or a GIF -- the viewer's loop maker.

The camera stays on a map area (the map's view) or follows a storm or a tornado at that zoom.  Each scan is that volume's
sweep nearest the tilt asked for, drawn gate by gate (nearest radial and gate) from the volume's own site (a DOW that
moved is drawn from wherever it stood), with county and state lines, towns, the radar's mark and optionally the run's
tornado tracks; a bar on top gives the radar, product, tilt and time.  Smooth motion moves each scan's echo along with
the storms and fades it into the next one: the frames between two scans are made up, those at the scans are the data.
Drawn on the GPU (CuPy); ffmpeg makes the MP4.  Jobs run in the background (LOOPS); the files go to output/loops."""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import PROJECT, geo, level2, palettes

log = logging.getLogger(__name__)
OUT = PROJECT / "output" / "loops"
PRODUCTS = {"BR": ("REF", "Base reflectivity", "dBZ"), "BV": ("VEL", "Base velocity", "m/s"),
            "SW": ("SW", "Spectrum width", "m/s"), "ZDR": ("ZDR", "Differential reflectivity", "dB"),
            "CC": ("RHO", "Correlation coefficient", ""), "PHI": ("PHI", "Differential phase", "deg")}


_ARCH = re.compile(r"^([A-Z0-9]{4})(\d{8})_(\d{6})_V\d\d$")
BG = (14, 16, 20)
MAX_PRODUCTS = 4
GIF_FRAMES = 1200                                    # a longer GIF would fill the memory (Pillow keeps its frames)


def volume_time(name: str) -> dt.datetime:
    m = _ARCH.match(name)
    return dt.datetime.strptime(m[2] + m[3], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def sources(run_dir: Path) -> list[dict]:
    """The run's radars with Level II files: id, volumes (name, time), and the tilts of its newest volume."""
    out = []
    for d in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()):
        vols = sorted(p.name for p in d.iterdir() if _ARCH.match(p.name) and p.name.startswith(d.name))
        if not vols:
            continue
        try:
            v = level2.read_volume((d / vols[-1]).read_bytes())
            tilts = sorted({round(float(s["elev"]), 1) for s in v["sweeps"].values()})
        except Exception:
            tilts = []
        out.append({"site": d.name, "tilts": tilts,
                    "volumes": [{"name": n, "time": volume_time(n).strftime("%Y-%m-%d %H:%M:%SZ")} for n in vols]})
    return out


def tornadoes(run_dir: Path) -> list[dict]:
    """The run's tornadoes a loop can follow: id, EF, from and to (UTC)."""
    f = Path(run_dir) / "state.json"
    st = json.loads(f.read_text()) if f.is_file() else {}
    start = float(st.get("start_ms") or 0.0) / 1000.0
    clock = lambda t: (dt.datetime(1970, 1, 1) + dt.timedelta(seconds=start + t)).strftime("%H:%MZ")
    return [{"id": t["id"], "ef": t.get("ef"), "from": clock(t["pts"][0][0]), "to": clock(t["pts"][-1][0])}
            for t in st.get("tornado_tracks") or [] if t.get("pts")]


# the tables a loop takes when none is picked: the NWS look, in GR's format
BUILTIN_PAL = {
    "BR": "Product: BR\nUnits: dBZ\nColor: 5 4 233 231\nColor: 10 1 159 244\nColor: 15 3 0 244\nColor: 20 2 253 2\n"
          "Color: 25 1 197 1\nColor: 30 0 142 0\nColor: 35 253 248 2\nColor: 40 229 188 0\nColor: 45 253 149 0\n"
          "Color: 50 253 0 0\nColor: 55 212 0 0\nColor: 60 188 0 0\nColor: 65 248 0 253\nColor: 70 152 84 198\n"
          "Color: 75 253 253 253\n",
    "BV": "Product: BV\nUnits: KTS\nScale: 1.943844\nColor: -120 252 0 130 109 0 150\nColor: -100 110 0 150 20 20 255\n"
          "Color: -80 20 20 255 0 220 255\nColor: -50 0 220 255 0 140 0\nColor: -30 0 140 0 0 250 0\n"
          "Color: -5 120 120 120 120 120 120\nColor: 5 230 0 0 140 0 0\nColor: 30 140 0 0 255 70 70\n"
          "Color: 50 255 70 70 255 250 0\nColor: 80 255 250 0 255 140 255\nColor: 100 255 140 255 255 255 255\nColor: 120 255 255 255\n",
    "SW": "Product: SW\nUnits: m/s\nColor: 0 60 60 60\nColor: 3 120 120 120\nColor: 6 0 180 0\nColor: 9 255 255 0\n"
          "Color: 12 255 128 0\nColor: 15 255 0 0\nColor: 20 255 0 255\n",
    "ZDR": "Product: ZDR\nUnits: dB\nColor: -4 0 0 0\nColor: -2 100 100 100\nColor: 0 200 200 200\nColor: 0.5 0 0 255\n"
           "Color: 1 0 200 255\nColor: 1.5 0 255 0\nColor: 2 255 255 0\nColor: 3 255 128 0\nColor: 4 255 0 0\n"
           "Color: 5 255 0 255\nColor: 8 255 255 255\n",
    "CC": "Product: CC\nUnits:\nColor: 0.2 20 0 50\nColor: 0.45 0 0 200\nColor: 0.65 0 200 255\nColor: 0.8 0 255 0\n"
          "Color: 0.9 255 255 0\nColor: 0.95 255 128 0\nColor: 0.97 255 0 0\nColor: 0.99 160 0 100\nColor: 1.05 255 200 255\n",
    "PHI": "Product: PHI\nUnits: deg\nColor: 0 0 0 120\nColor: 60 0 150 255\nColor: 120 0 220 0\nColor: 180 255 255 0\n"
           "Color: 240 255 100 0\nColor: 300 255 0 0\nColor: 360 255 255 255\n",
}


def _palette(path: str | None, product: str) -> dict:
    p = Path(path) if path else None
    if p is not None and p.is_file():
        return palettes.parse_pal(p.read_text(errors="replace"))
    return palettes.parse_pal(BUILTIN_PAL[product])


def colorize(vals: np.ndarray, pal: dict):
    """RGB (h, w, 3) and the mask of drawn pixels, the GR way: a stop's color runs to its second color (or the
    next stop's) across its interval; solid stops are flat; nothing below the first stop."""
    v = vals * float(pal.get("scale") or 1.0) + float(pal.get("offset") or 0.0)
    stops = pal["stops"]
    rgb = np.zeros(vals.shape + (3,), np.float32)
    drawn = np.isfinite(v) & (v >= stops[0]["v"])
    for i, s in enumerate(stops):
        b = stops[i + 1]["v"] if i + 1 < len(stops) else np.inf
        m = drawn & (v >= s["v"]) & (v < b)
        if not m.any():
            continue
        ca = np.asarray(s["c"][:3], np.float32)
        if s.get("solid") or not np.isfinite(b):
            rgb[m] = ca
            continue
        cb = np.asarray((s["c2"] or stops[i + 1]["c"])[:3], np.float32)
        t = np.clip((v[m] - s["v"]) / (b - s["v"]), 0.0, 1.0)[:, None]
        rgb[m] = ca + (cb - ca) * t
    return rgb.astype(np.uint8), drawn


class Cancelled(Exception):
    pass


def _sweeps(tilt: float, moments, data: bytes) -> dict:
    """{moment: its sweep nearest ``tilt``, with "vals"} of one volume, and where the radar stood (None: not said)."""
    v = level2.read_volume(data, top=tilt + 0.7, moments=moments)
    if not v["sweeps"]:                                                      # a radar whose lowest tilt is higher
        v = level2.read_volume(data, moments=moments)
    out = {"site": None}
    for m in moments:
        # the tilt nearest the one asked for that holds the moment (a split cut's surveillance sweep has no
        # velocity, its Doppler sweep -- on a 1990s radar -- no reflectivity)
        sws = [s for s in v["sweeps"].values() if m in s["moments"]]
        if sws:
            sw = min(sws, key=lambda s: abs(float(s["elev"]) - tilt))
            first, gate = sw.get("gates", {}).get(m, (2125, 250))
            out[m] = {"az": np.asarray(sw["az"], np.float64), "vals": sw["moments"][m].astype(np.float16), "first": float(first),
                      "gate": float(gate), "elev": float(sw["elev"])}
            out["site"] = sw.get("site") or out["site"]
    return out


AZ_BINS = 7200


def _ray_of(az: np.ndarray) -> np.ndarray:
    """The radial nearest each of AZ_BINS azimuths; len(az), the row past the last, where the sweep has a gap."""
    mid = (np.arange(AZ_BINS) + 0.5) * 360.0 / AZ_BINS
    order = np.argsort(az)
    i = np.searchsorted(az[order], mid) % len(az)
    cand = np.stack([order[i - 1], order[i]])
    dif = np.abs((az[cand] - mid + 180.0) % 360.0 - 180.0)
    ray = np.where(dif[0] < dif[1], cand[0], cand[1])
    return np.where(dif.min(0) < 0.75 * 360.0 / len(az) + 0.05, ray, len(az)).astype(np.int32)


def _east_north(proj, site, X, Y):
    """Metres east and north (along the ground) of the radar at map points."""
    lat, lon = proj.inv(X.ravel(), Y.ravel())
    la, dlo = np.radians(lat).reshape(X.shape), np.radians(lon - site[1]).reshape(X.shape)
    la0 = math.radians(site[0])
    n = math.cos(la0) * np.sin(la) - math.sin(la0) * np.cos(la) * np.cos(dlo)
    e = np.sin(dlo) * np.cos(la)
    c = math.sin(la0) * np.sin(la) + math.cos(la0) * np.cos(la) * np.cos(dlo)
    h = np.hypot(e, n)
    k = 6371000.0 * np.arctan2(h, c) / np.maximum(h, 1e-12)
    return e * k, n * k


def _echo(proj, scan: dict, cx: float, cy: float, half: float, n: int):
    """The scan's reflectivity on an n x n grid ``half`` m around a map point (-99: none), its map x and y."""
    q = (np.arange(n) + 0.5) / n * 2.0 * half - half
    X, Y = np.meshgrid(cx + q, cy + q)
    sw = scan.get("REF")
    if sw is None:
        return np.full(X.shape, -99.0), X, Y
    e, nn = _east_north(proj, scan["site"], X, Y)
    ray = _ray_of(sw["az"])[(np.degrees(np.arctan2(e, nn)) % 360.0 * (AZ_BINS / 360.0)).astype(np.int64) % AZ_BINS]
    g = np.rint((np.hypot(e, nn) / math.cos(math.radians(sw["elev"])) - sw["first"]) / sw["gate"]).astype(np.int64)
    ok = (ray < len(sw["az"])) & (g >= 0) & (g < sw["vals"].shape[1])
    z = np.full(X.shape, -99.0)
    z[ok] = np.nan_to_num(sw["vals"][ray[ok], g[ok]].astype(np.float64), nan=-99.0)
    return z, X, Y


def _shift(a: np.ndarray, b: np.ndarray, most: float):
    """How far (cells x, y) the echo of ``a`` moved to be ``b``'s, at most ``most``; None without enough echo."""
    a, b = np.clip(a - 20.0, 0.0, 40.0), np.clip(b - 20.0, 0.0, 40.0)
    if min((a > 0).sum(), (b > 0).sum()) < 25:
        return None
    n = a.shape[0]
    cc = np.fft.irfft2(np.fft.rfft2(b, (2 * n, 2 * n)) * np.conj(np.fft.rfft2(a, (2 * n, 2 * n))), (2 * n, 2 * n))
    k = np.fft.fftfreq(2 * n, 1.0 / (2 * n))
    cc[np.hypot(*np.meshgrid(k, k)) > most] = -np.inf
    j, i = np.unravel_index(np.argmax(cc), cc.shape)

    def peak(lo, mid, hi):                                                   # between the cells: a parabola's top
        d = lo - 2.0 * mid + hi
        return 0.5 * (lo - hi) / d if np.isfinite(d) and d < 0 else 0.0
    m = 2 * n
    return (k[i] + peak(cc[j, i - 1], cc[j, i], cc[j, (i + 1) % m]), k[j] + peak(cc[j - 1, i], cc[j, i], cc[(j + 1) % m, i]))


def _core(proj, scan, x: float, y: float, reach: float = 8000.0):
    """The strong echo's centre near a map point (a mean shift: the weighted mean of what is near, over again), or None."""
    z, X, Y = _echo(proj, scan, x, y, 30000.0, 120)
    w = np.clip(z - 40.0, 0.0, 25.0)
    for _ in range(6):
        g = w * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2.0 * reach ** 2))
        s = g.sum()
        if s < 1.0:
            return None
        x, y = float((g * X).sum() / s), float((g * Y).sum() / s)
    return x, y


def _follow(proj, scans, times: np.ndarray, seed: int, x: float, y: float):
    """The path (n, 2) of the storm that is near (x, y) at scan ``seed``, scan by scan both ways; None: no storm there."""
    n = len(scans)
    at = _core(proj, scans[seed], x, y, 15000.0)
    if at is None:
        return None
    path = np.zeros((n, 2))
    path[seed] = at
    j = seed + 1 if seed + 1 < n else seed - 1
    v0 = np.zeros(2)
    if 0 <= j < n:
        a, b = (_echo(proj, scans[k], *at, 48000.0, 96)[0] for k in (seed, j))
        dt = times[j] - times[seed]
        s = _shift(a, b, abs(dt) * 45.0 / 1000.0 + 1.0)
        if s is not None and dt:
            v0 = np.array(s) * 1000.0 / dt
    for way in (1, -1):
        v = v0.copy()
        k = seed + way
        while 0 <= k < n:
            dt = times[k] - times[k - way]
            want = path[k - way] + v * dt
            got = _core(proj, scans[k], *want)
            path[k] = want if got is None else got                           # lost for a scan: it goes on as it went
            if got is not None and dt:
                v = 0.75 * v + 0.25 * (path[k] - path[k - way]) / dt
                v *= min(1.0, 45.0 / max(float(np.hypot(*v)), 1e-6))
            k += way
    return path


def _steady(path: np.ndarray, times: np.ndarray, width: float = 3.0) -> np.ndarray:
    """The path without its scan-to-scan wobble: at each scan the line that fits its neighbours best."""
    n = len(path)
    if n < 4:
        return path
    out, k = np.empty_like(path), np.arange(n)
    for i in range(n):
        w = np.exp(-0.5 * ((k - i) / width) ** 2)
        t = times - times[i]
        a = np.stack([np.ones(n), t], 1) * w[:, None]
        out[i] = np.linalg.lstsq(a, path * w[:, None], rcond=None)[0][0]
    return out


def _drift(proj, scans, times: np.ndarray, cx: float, cy: float, half: float) -> np.ndarray:
    """How far (m) the echo in view moves from each scan to the next (n - 1, 2): compared some scans apart, since between
    two it is less than a grid cell."""
    n, res = len(scans), 2.0 * half / 160
    step = max(float(np.median(np.diff(times))), 1.0)
    lag = int(np.clip(math.ceil(5.0 * res / (18.0 * step)), 1, max(n - 1, 1)))
    grids = [_echo(proj, s, cx, cy, half, 160)[0] for s in scans]
    v = []
    for i in range(n - lag):
        dt = times[i + lag] - times[i]
        s = _shift(grids[i], grids[i + lag], 45.0 * dt / res + 1.0) if dt > 0 else None
        v.append((np.nan, np.nan) if s is None else (s[0] * res / dt, s[1] * res / dt))
    v = np.array(v).reshape(-1, 2)
    good = np.isfinite(v[:, 0])
    if not good.any():
        return np.zeros((n - 1, 2))
    out = np.empty((n - 1, 2))
    mid = np.arange(len(v)) + lag / 2.0
    for i in range(n - 1):
        near = good & (np.abs(mid - i - 0.5) <= max(6.0, np.abs(mid - i - 0.5)[good].min()))
        out[i] = np.median(v[near], axis=0) * (times[i + 1] - times[i])
    return out


class _Map:
    """The lines, towns, tornado tracks and radar mark over the picture, drawn once for an area a little larger than it."""

    def __init__(self, proj, st: dict, site: str, w: int, h: int, scale: float, tracks: bool, moving: bool):
        from PIL import ImageFont
        self.proj, self.site, self.w, self.h, self.scale = proj, site, w, h, scale
        self.k = max(0.8, math.sqrt(w * h / (1280.0 * 720.0)))               # type and lines grow with the picture
        self.margin = max(w, h) // 3 if moving else 0
        self.key, self.img = None, None

        def font(name, px):
            try:
                return ImageFont.truetype(name, max(9, round(px * self.k)))
            except OSError:
                return ImageFont.load_default(max(9, round(px * self.k)))
        self.small, self.big, self.font = font("segoeui.ttf", 15), font("segoeuib.ttf", 19), font
        self.bar = round(32 * self.k)
        self.lines = []
        lay = geo.map_lines(proj, 2600.0)
        for layer, col, wd in (("counties", (120, 120, 120, 140), 1), ("states", (230, 230, 230, 230), 2)):
            self.lines += [(np.asarray(ln, np.float64).reshape(-1, 2) * 1000.0, col, wd) for ln in lay.get(layer, [])]
        if tracks:
            self.lines += [(np.array([p[1:3] for p in t["pts"]], np.float64), (255, 255, 255, 170), 1)
                           for t in st.get("tornado_tracks") or [] if len(t["pts"]) > 1]
        self.lines = [(a, a.min(0), a.max(0), col, wd) for a, col, wd in self.lines]
        half_w = w * scale / 2.0 * max(1.0, 640.0 * self.k / w)              # fewer names on a small panel
        minpop = 300 if half_w < 60000 else 3000 if half_w < 200000 else 30000
        cities = [q for q in geo.cities() if q["pop"] >= minpop]
        x, y = proj.fwd(np.array([q["lat"] for q in cities]), np.array([q["lon"] for q in cities]))
        self.cities = [(float(a), float(b), q["name"]) for a, b, q in zip(np.ravel(x), np.ravel(y), cities)]

    def view(self, xp, cx: float, cy: float, site, blind: float):
        """RGBA (h, w, 4) for the picture centred on a map point (m); ``blind``: no echo within that many m of the radar."""
        from PIL import Image, ImageDraw
        s, m = self.scale, self.margin
        px, py = round(cx / s), round(-cy / s)                               # the centre, in the map's own pixels
        if self.key is None or self.key[2] != site or max(abs(px - self.key[0]), abs(py - self.key[1])) > m:
            self.key = (px, py, site)
            W, H, k = self.w + 2 * m, self.h + 2 * m, self.k
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            ox, oy = px - W // 2, py - H // 2
            sx, sy = (float(np.ravel(q)[0]) / s for q in self.proj.fwd(np.array([site[0]]), np.array([site[1]])))
            sx, sy, r = sx - ox, -sy - oy, max(blind, 0.0) / s       # a 1990s radar's Doppler gates start at -375 m
            d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(*BG, 255))
            lo, hi = np.array([(ox - 50) * s, -(oy + H + 50) * s]), np.array([(ox + W + 50) * s, -(oy - 50) * s])
            for a, amin, amax, col, wd in self.lines:
                if (amax >= lo).all() and (amin <= hi).all():
                    d.line([(x / s - ox, -y / s - oy) for x, y in a], fill=col, width=max(1, round(wd * k)))
            r = 2 * k
            for x, y, name in self.cities:
                x, y = x / s - ox, -y / s - oy
                if -300 * k < x < W and 0 < y < H:
                    d.rectangle([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 230))
                    d.text((x + 5 * k, y - 9 * k), name, fill=(255, 255, 255, 230), font=self.small)
            x, y, r = sx, sy, 5 * k
            d.rectangle([x - r, y - r, x + r, y + r], outline=(255, 210, 80, 255), width=max(2, round(2 * k)))
            d.text((x + 8 * k, y - 22 * k), self.site, fill=(255, 210, 80, 255), font=self.big)
            self.img = xp.asarray(np.asarray(im))
        x, y = m + px - self.key[0], m + py - self.key[1]
        return self.img[y:y + self.h, x:x + self.w]

    def title(self, text: str) -> np.ndarray:
        """The bar on top, RGB."""
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (self.w, self.bar), (3, 3, 4))
        d, px = ImageDraw.Draw(im), 19.0
        f = self.big
        while d.textlength(text, font=f) > self.w - 16 * self.k and px > 9:
            px -= 1.0
            f = self.font("segoeuib.ttf", px)
        d.text((8 * self.k, self.bar / 2), text, fill=(255, 255, 255), font=f, anchor="lm")
        return np.asarray(im)


def _grid(n: int, w: int, h: int) -> tuple[int, int]:
    """Columns and rows for ``n`` pictures in one."""
    return (2, 2) if n == 4 else (n, 1) if w >= h else (1, n)


def _over(xp, rgb, top):
    """``top`` (RGBA uint8) over ``rgb`` (float)."""
    a = top[..., 3:].astype(xp.float32) / 255.0
    rgb *= 1.0 - a
    rgb += top[..., :3] * a


def make(run_dir, site: str, products: list, tilt: float, first: str | None, last: str | None, box: dict, size=(1280, 720),
         fmt: str = "gif", scan_ms: int = 250, fps: int = 60, smooth: bool = False, turns: bool = False, follow=None,
         at: float | None = None, tracks: bool = True, progress=None, cancelled=lambda: False, frames_only: bool = False):
    """A loop (``fmt``: "mp4", "gif") of ``site``'s ``products`` [(code, color table or None)] at ``tilt`` from volume
    ``first`` to ``last`` (names; None: the first / the last), all in one picture or (``turns``) one after another, each
    scan ``scan_ms`` long.  Over ``box`` ({cx, cy, w} world km, the map's view); ``follow``: at its width, but on the storm
    nearest its middle at model time ``at`` s ("storm"), or on the tornado with that id.  ``smooth``: ``fps`` frames a
    second between the scans, else each is held.  Returns its path (``frames_only``: the scans' frames, PIL images, and no
    file -- the phone remote's picture)."""
    import cupy as cp
    from PIL import Image
    run_dir = Path(run_dir)
    st = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").is_file() else {}
    settings = st.get("settings") or json.loads((run_dir / "settings.json").read_text())
    proj = geo.Lambert(float(settings["map"]["lat0"]), float(settings["map"]["lon0"]))
    every = sorted(p.name for p in (run_dir / site).iterdir() if _ARCH.match(p.name) and p.name.startswith(site))
    i0 = every.index(first) if first in every else 0
    i1 = every.index(last) if last in every else len(every) - 1
    i0, i1 = min(i0, i1), max(i0, i1)
    names = every[i0:i1 + 1]
    if not names:
        raise ValueError(f"{site} has no volumes in that range")
    n = len(names)
    W, H = int(size[0]) // 2 * 2, int(size[1]) // 2 * 2
    acts = [[p] for p in products] if turns else [list(products)]            # what is on the screen, in turn
    cols, rows = _grid(len(acts[0]), W, H)
    w, h = W // cols, H // rows
    scale = float(box["w"]) * 1000.0 / w                                     # m per pixel
    cx, cy = float(box["cx"]) * 1000.0, float(box["cy"]) * 1000.0
    pals = {p: _palette(p[1], p[0]) for p in products}
    codes = sorted({PRODUCTS[p][0] for p, _ in products} | {"REF"})
    # the radar's place when the volume does not say (a 1990s radar's message 1 radials carry no position)
    here = next(((float(r["lat"]), float(r["lon"])) for r in st.get("radars") or [] if r.get("icao") == site),
                (float(settings["map"]["lat0"]), float(settings["map"]["lon0"])))
    kept: dict = {}

    def load(name, moments=codes):
        if cancelled():
            raise Cancelled
        got = kept.get(name)
        if got is None:
            got = _sweeps(tilt, moments, (run_dir / site / name).read_bytes())
            got["site"] = got["site"] or here
            if moments is codes:
                if len(kept) * len(codes) > 400:                             # about 2 GB
                    kept.pop(next(iter(kept)))
                kept[name] = got
        return got

    epoch = [volume_time(v).timestamp() for v in names]
    times = np.array(epoch) - epoch[0]
    move = np.zeros((max(n - 1, 0), 2))
    path = np.tile([[cx, cy]], (n, 1))
    smooth = smooth and n > 1

    def scan_all(vols):
        out = []
        for k, v in enumerate(vols):
            q = load(v)
            out.append({"REF": q.get("REF"), "site": q["site"]})
            if progress:
                progress(k + 1, len(vols), "Reading scan")
        return out

    if follow is not None:
        start = float(st.get("start_ms") or 0.0) / 1000.0
        tor = None
        if follow == "storm":
            seed_t = start + at if at is not None and start else epoch[-1]
            x, y = cx, cy
        else:
            tor = next((t for t in st.get("tornado_tracks") or [] if t["id"] == follow), None)
            if tor is None:
                raise ValueError(f"the run has no tornado {follow}")
            pts = np.array([q[:3] for q in tor["pts"]], np.float64)
            pts[:, 0] += start - epoch[0]
            seed_t = float(np.clip(epoch[0] + pts[:, 0].mean(), epoch[0], epoch[-1]))
            x, y = (float(np.interp(seed_t - epoch[0], pts[:, 0], pts[:, c])) for c in (1, 2))
        # a storm picked outside the loop's range: through the scans between, too, one every 4 minutes or so
        stamp = np.array([volume_time(v).timestamp() for v in every])
        s = int(np.argmin(np.abs(stamp - seed_t)))
        extra, step = [], max(1, round(240.0 / max(float(np.median(np.diff(stamp))) if len(stamp) > 1 else 240.0, 1.0)))
        if s < i0:
            extra = every[s:i0:step]
        elif s > i1:
            extra = every[s:i1:-step][::-1]
        vols = extra + names if s < i0 else names + extra
        scans = scan_all(vols)
        t_all = np.array([volume_time(v).timestamp() for v in vols]) - epoch[0]
        got = _follow(proj, scans, t_all, vols.index(every[s]), x, y)
        if got is None and tor is None:
            raise ValueError("there is no storm in the middle of the map at the time it shows: move the map onto one")
        core = got[len(extra) if s < i0 else 0:][:n] if got is not None else None
        if tor is None:
            path = core
        else:                                                                # on the tornado; before and after it, with its storm
            path = np.stack([np.interp(times, pts[:, 0], pts[:, c]) for c in (1, 2)], 1)
            if core is not None:
                for out, edge in ((times < pts[0, 0], pts[0, 0]), (times > pts[-1, 0], pts[-1, 0])):
                    path[out] += core[out] - [np.interp(edge, times, core[:, c]) for c in (0, 1)]
        path = _steady(path, times)
        move = np.diff(path, axis=0)
        del scans
    elif smooth:
        scans = scan_all(names)
        move = _drift(proj, scans, times, cx, cy, max(w, h) * scale / 2.0)
        del scans

    over = _Map(proj, st, site, w, h, scale, tracks, follow is not None)
    # where each pixel is from the radar, east and north (m): smooth, so worked out every 32 pixels and filled in between
    gx, gy = np.linspace(0.0, w, w // 32 + 2), np.linspace(0.0, h, h // 32 + 2)

    def fill_in(m, g):
        q = (np.arange(m) + 0.5) / (g[1] - g[0])
        i = q.astype(np.int64)
        return cp.asarray(i), cp.asarray((q - i).astype(np.float32))
    (ix, fx), (iy, fy) = fill_in(w, gx), fill_in(h, gy)

    def polar(x, y, where):
        X, Y = np.meshgrid(x + (gx - w / 2.0) * scale, y - (gy - h / 2.0) * scale)
        out = []
        for c in _east_north(proj, where, X, Y):
            c = cp.asarray(c.astype(np.float32))
            c = c[iy] * (1.0 - fy)[:, None] + c[iy + 1] * fy[:, None]
            out.append(c[:, ix] * (1.0 - fx) + c[:, ix + 1] * fx)
        e, nn = out
        return cp.hypot(e, nn), (cp.arctan2(e, nn) * (AZ_BINS / (2.0 * math.pi)) + AZ_BINS).astype(cp.int32) % AZ_BINS

    layers: dict = {}

    def layer(i, p):
        """Scan i's sweep of a product in its colors on the GPU: radial by azimuth, RGBA with an empty row and column."""
        if (i, p) not in layers:
            for k in [k for k in layers if abs(k[0] - i) > 1]:
                del layers[k]
            sw = load(names[i]).get(PRODUCTS[p[0]][0])
            if sw is None:
                layers[i, p] = None
            else:
                rgb, drawn = colorize(sw["vals"].astype(np.float32), pals[p])
                a = np.zeros((rgb.shape[0] + 1, rgb.shape[1] + 1, 4), np.uint8)
                a[:-1, :-1, :3], a[:-1, :-1, 3] = rgb, drawn * np.uint8(255)
                a[..., :3] *= a[..., 3:] > 0
                layers[i, p] = (cp.asarray(_ray_of(sw["az"])), cp.asarray(a), sw)
        return layers[i, p]

    def paint(rgb, i, p, where, share: float, other=None):
        """Scan i's echo onto ``rgb`` with that share of the picture; all of it where the ``other`` scan, moved along, has
        the blind spot around its radar."""
        got = layer(i, p)
        if got is None:
            return
        ray, a, sw = got
        g = cp.rint((where[0] / math.cos(math.radians(sw["elev"])) - sw["first"]) / sw["gate"]).astype(cp.int32)
        g = cp.where((g < 0) | (g >= a.shape[1] - 1), a.shape[1] - 1, g)
        c = a[ray[where[1]], g]
        if other is not None:
            share = cp.where(other[0] < sw["first"], 1.0, cp.where(where[0] < sw["first"], 0.0, share))[..., None]
        rgb += share * (c[..., :3] - cp.asarray(BG, cp.float32) * (c[..., 3:] > 0))

    titles: dict = {}

    def picture(act, i: int, f: float):
        """The picture ``f`` of the way from scan i to the next: uint8 (H, W, 3)."""
        out = cp.zeros((H, W, 3), cp.uint8)
        mv = move[i] if f > 0.0 else np.zeros(2)
        x, y = path[i] + (mv if follow is not None else 0.0) * f
        now = [(i, polar(*(np.array([x, y]) - mv * f), load(names[i])["site"]), 1.0)]
        if f > 0.0:
            s = f * f * (3.0 - 2.0 * f)
            now = [(*now[0][:2], 1.0 - s), (i + 1, polar(*(np.array([x, y]) + mv * (1.0 - f)), load(names[i + 1])["site"]), s)]
        q = load(names[i])
        top = over.view(cp, x, y, q["site"], min((q[m]["first"] for m in codes if m in q), default=0.0))
        j = i + (f >= 0.5)
        for c, p in enumerate(act):
            rgb = cp.empty((h, w, 3), cp.float32)
            rgb[:] = cp.asarray(BG, cp.float32)
            for m, (k, where, share) in enumerate(now):
                paint(rgb, k, p, where, share, now[1 - m][1] if len(now) > 1 else None)
            _over(cp, rgb, top)
            rgb = cp.clip(rgb + 0.5, 0.0, 255.0).astype(cp.uint8)
            if (j, p) not in titles:
                titles.clear() if len(titles) > 8 else None
                sw, units = load(names[j]).get(PRODUCTS[p[0]][0]), pals[p].get("units") or PRODUCTS[p[0]][2]
                titles[j, p] = cp.asarray(over.title(
                    f"{site}  {PRODUCTS[p[0]][1]}{f' ({units})' if units else ''}  {sw['elev'] if sw else tilt:.1f}°   "
                    f"{volume_time(names[j]):%Y-%m-%d %H:%M:%S} UTC"))
            rgb[:over.bar] = titles[j, p]
            r0, c0 = c // cols * h, c % cols * w
            out[r0:r0 + h, c0:c0 + w] = rgb
            line = max(1, round(over.k))
            if c % cols:
                out[r0:r0 + h, c0 - line:c0 + line] = 90
            if r0:
                out[r0 - line:r0 + line, c0:c0 + w] = 90
        return cp.asnumpy(out)

    # the frames: (act, scan, how far to the next)
    per = max(1, round(fps * scan_ms / 1000.0)) if smooth or fmt == "mp4" else 1
    plan = [(a, i, k / per if smooth else 0.0) for a in acts for i in range(n) for k in range(per) if not (smooth and i == n - 1 and k)]
    if fmt == "gif" and len(plan) > GIF_FRAMES and not frames_only:
        raise ValueError(f"{len(plan)} frames are too many for a GIF (at most {GIF_FRAMES}): fewer scans, 25 fps, or an MP4")

    def frames():
        same, pic = None, None
        for k, key in enumerate(plan):
            if cancelled():
                raise Cancelled
            if key != same:
                same, pic = key, picture(*key)
            yield pic
            if progress:
                progress(k + 1, len(plan), "Drawing frame")

    try:
        if frames_only:
            return [Image.fromarray(q) for q in frames()]
        OUT.mkdir(parents=True, exist_ok=True)
        who = "" if follow is None else " storm" if follow == "storm" else f" tornado {follow}"
        out = OUT / (f"{run_dir.name} {site} {(' then ' if turns else '+').join(p for p, _ in products)} {tilt:.1f}{who} "
                     f"{names[0][4:19]}-{names[-1][13:19]} {H}p.{fmt}")
        part = out.with_name(out.stem + f".part{threading.get_ident()}.{fmt}")
        try:
            if fmt == "gif":
                pics = (Image.fromarray(q) for q in frames())
                ms = round(1000.0 / fps / 10.0) * 10 if smooth else int(scan_ms)      # a GIF counts in hundredths
                hold = [1500 if k + 1 == len(plan) or plan[k + 1][0] is not q[0] else ms for k, q in enumerate(plan)]
                next(pics).save(part, save_all=True, append_images=pics, duration=hold, loop=0)
            else:
                _mp4(part, frames(), W, H, fps, [k + 1 == len(plan) or plan[k + 1][0] is not q[0] for k, q in enumerate(plan)])
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
        return out
    finally:
        layers.clear()
        titles.clear()
        over.img = None


def ffmpeg_path() -> str | None:
    """ffmpeg: the PC's own, else the one Setup installs (imageio-ffmpeg)."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            pass
    return exe


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CODEC: dict = {}


def _codec(exe: str) -> list:
    """H.264 on the graphics card when it can, else on the processor."""
    if exe not in _CODEC:
        card = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "27", "-b:v", "0"]
        try:
            ok = subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.1", *card, "-f", "null", "-"],
                                capture_output=True, timeout=30, creationflags=_NO_WINDOW).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        _CODEC[exe] = card if ok else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]
    return _CODEC[exe]


def _mp4(path: Path, frames, w: int, h: int, fps: int, ends: list) -> None:
    """The frames as an H.264 MP4; the ones marked in ``ends`` stay a second."""
    exe = ffmpeg_path()
    if exe is None:
        raise ValueError("an MP4 needs ffmpeg, which is not on this PC: run Setup.cmd again, or make a GIF")
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", *_codec(exe), "-colorspace", "bt709",
                              "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(path)],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err, creationflags=_NO_WINDOW)
        try:
            for q, end in zip(frames, ends, strict=True):
                q = memoryview(np.ascontiguousarray(q)).cast("B")
                for _ in range(1 + (fps if end else 0)):
                    p.stdin.write(q)
            p.stdin.close()
            code = p.wait()
        except OSError:                                                      # ffmpeg stopped: it says why
            code = p.wait() or 1
        except BaseException:
            p.kill()
            p.wait()
            raise
        if code:
            err.seek(0)
            raise RuntimeError("ffmpeg: " + (err.read().decode(errors="replace").strip()[-300:] or f"exit code {code}"))


class Loops:
    """Background loop jobs: start() returns a job id, status() its progress and, when done, its file."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def start(self, **kw) -> str:
        jid = f"{int(time.time() * 1000):x}"
        job = {"id": jid, "state": "running", "done": 0, "total": 0, "file": None, "error": None, "cancel": False,
               "doing": "Reading scan"}
        with self.lock:
            self.jobs[jid] = job

        def prog(n, total, doing):
            job["done"], job["total"], job["doing"] = n, total, doing

        def run():
            try:
                job["file"] = str(make(progress=prog, cancelled=lambda: job["cancel"], **kw))
                job["state"] = "done"
            except Cancelled:
                job["state"] = "cancelled"
            except Exception as e:
                log.warning("the loop failed", exc_info=True)
                job["state"], job["error"] = "error", str(e)
        threading.Thread(target=run, name=f"loop-{jid}", daemon=True).start()
        return jid

    def cancel(self, jid: str) -> None:
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid]["cancel"] = True

    def status(self, jid: str) -> dict:
        with self.lock:
            j = dict(self.jobs.get(jid) or {"state": "unknown"})
        if j.get("file"):
            j["name"] = Path(j["file"]).name
        return j


LOOPS = Loops()
