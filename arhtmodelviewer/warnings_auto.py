"""Automatic warnings, the way a forecaster would issue them on the run's storms: a polygon downstream
along each storm's motion, valid for a while, for

* SPS  special weather statement: strong, not yet severe (40+ mph wind, half-inch hail)
* SVR  severe thunderstorm warning: 58+ mph wind or 1"+ hail; Considerable from 70 mph / 1.75",
       Destructive from 80 mph / 2.75"
* TOR  tornado warning: radar indicated (strong low-level rotation under a mature storm, or slightly
       weaker under a violent deep mesocyclone) or observed
       (a confirmed tornado); PDS (considerable damage) for an EF2+ tornado; a tornado emergency for
       an EF3+ one heading into a town, or EF4+ anywhere

All of it from the model, every WARN_EVERY s, for storms followed at least MIN_AGE: the lowest level's
peak wind, the 0-3 km reflectivity for hail (Thompson's graupel reads 66-69 dBZ aloft in most storms,
which would make every one a baseball-hail storm), the low-level rotation (radar.lowlevel_vrot) and the tornado tracker's confirmed tornadoes, within
STORM_R of each followed updraft.  Storms near one another that need a new SPS or SVR at the same look share one polygon around them all
(MERGE_R), as the NWS warns a cluster or a line; a TOR stays on its own circulation.  A storm keeps its warning while it stays inside the polygon; once it
leaves it, or the warning runs out while it still qualifies, a new one is issued ahead of it.  A tornado
warning is upgraded to observed / PDS / emergency by a severe weather statement on it, which also goes out every
STATEMENT_EVERY with the storm's new place and the ground it has passed taken off the polygon; a warning no storm
calls for any more is cancelled (_follow_up).  A spotter's report
(reports.py) makes a warning observed, and so does the radar itself: a debris signature (a CC drop) at the
tornado or very strong rotation (Tornado.radar_confirmed), "Radar confirmed tornado".  The polygon is storm-based, its corners and edges pulled onto nearby county
lines (counties.py), and kept off the other active warnings of its kind (_apart).  Drawn in GR2Analyst's NWS
colours (a colour line in a black casing, heavier as the product escalates) as a placefile with a TimeRange per
warning in the polling feed's clock; its hover is the product as the NWS issues it (_text).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
import time

import numpy as np

from . import PROJECT

WARN_EVERY = 60.0           # s of model time between looks at the storms
STORM_R = 12000.0           # m around each updraft
MS_MPH = 2.23694
MIN_AGE = 600.0             # s a storm has been followed before it is warned
HAIL_SEP = 8000.0           # m: two storms' hail cores closer than this are one core, one hail icon on the map
# hail size (in) from the 0-3 km maximum reflectivity (dBZ)
HAIL = ((70.0, 2.75), (67.0, 2.50), (65.0, 1.75), (62.0, 1.25), (60.0, 1.00), (57.0, 0.75), (53.0, 0.50))
RANK = {"FFW": -1, "SPS": 0, "SVR": 1, "TOR": 2}      # a flash flood warning (WarnGen's) is apart from the storm warnings
# (minutes valid, back half width km, front half width km, km behind the anchor): SPS / SVR around the
# storm's forward-flank precipitation, TOR around the tornado or the low-level rotation
SHAPE = {"SPS": (30, 14.0, 22.0, 12.0), "SVR": (45, 14.0, 24.0, 12.0), "TOR": (30, 5.0, 10.0, 4.0)}
TOR_LEN = (12000.0, 45000.0)    # m: a tornado warning's length ahead of the tornado: where it gets while it is valid, within these
TOR_R = 5000.0              # m: a storm's own low-level rotation, around its updraft (a left split next to a
                            # rotating right mover must not take the neighbour's meso for its own)
TOR_SAME = 10000.0          # m: a tornado warning this close to the circulation already covers it
MERGE = ("SPS", "SVR")      # products a group of storms shares one polygon of, as the NWS warns a cluster or a line
MERGE_R = 40000.0           # m from a group's nearest storm (anchor to anchor) to join it (a tornado warning is per circulation);
                            # an active warning's storms are a group too: a storm coming up near it is warned in it, the
                            # warning reissued round them all, not a second polygon butted against it (the user, 2026-12-06:
                            # the SVRs were "very cluttered")
SHAPE_POINTS = 6            # corners a cluster's outline is cut down to, as a forecaster draws one ...
SHAPE_GROW = 0.15           # ... while that grows it by no more than this share
MERGE_AREA = 5.0e9          # m2 (5000 km2): the most a group's outline covers, a big NWS cluster warning (one model storm
                            # is an updraft track, so a supercell can be several: chained storms grew 14000 km2 polygons)
MIN_KEEP = 0.35             # an SPS / SVR cut by its neighbours' warnings to under this share of its outline (or under
MIN_AREA = 3.0e8            # MIN_AREA m2: 300 km2), for storms within EDGE_GRACE of a warning of its kind, is left to that
EDGE_GRACE = 8000.0         # warning, which covers its path (a cell coming out at their edge had a 20-650 km2 piece each
                            # look); farther out it gets its piece: a storm is never left unwarned for a tidier map
FFD_R = 25000.0             # m around the updraft where its forward flank's echo is looked for
FFD_DBZ = 40.0              # dBZ at the lowest level: the forward flank's core
TOR_EXTEND = 0.6            # chance a still-tornadic storm's warning is extended in its last 5 minutes
TOR_EXTEND_LEFT = 300.0     # s
# after a warning is out (_follow_up), as an office does it: updated by severe weather statements, the ground the storm
# has passed taken off its polygon, and cancelled once the storm no longer calls for it
STATEMENT_EVERY = {"TOR": 600.0, "SVR": 900.0}      # s
CANCEL_AFTER = {"TOR": 600.0, "SVR": 900.0}         # s
TRIM_KEEP, TRIM_LEAST = 0.15, 0.92                  # shares of its area: never cut under the first, not redrawn over the second
TOR_VROT = 12.0             # m/s of low-level Vrot for a radar-indicated tornado warning
# ... or TOR_VROT_MESO under a violent 2-5 km mesocyclone (TOR_UH of updraft helicity, the track's 5-min mean): a
# 1 km grid spreads the low-level couplet (radar.HOOK_VROT_COARSE), and a long-lived UH 3000 m2/s2 supercell read
# 10-11.9 m/s for an hour without ever reaching TOR_VROT, so it went unwarned while ordinary storms read 1-5
TOR_VROT_MESO = 9.0         # m/s
TOR_UH = 800.0              # m2/s2 (scaled down for low-CAPE storms with the updraft and age gates)
TOR_W = 20.0                # m/s: under a mature updraft
TOR_AGE = 1200.0            # s
EMERGENCY_TOWN = 2500       # people: a town an EF3+ tornado is heading into
# NWS colours: SPS, SVR, TOR radar indicated, TOR observed / PDS / emergency, flash flood warning; and OARHT's own for
# what the NWS gives no colour of its own: considerable (SVRC) and destructive (SVRD) severe thunderstorm warnings, a
# flash flood emergency (FFWE).  TORR observed, TORP particularly dangerous situation, TORE tornado emergency.
COLORS = {"SPS": (255, 228, 181), "SVR": (255, 255, 0), "SVRC": (255, 200, 0), "SVRD": (255, 140, 0), "TOR": (255, 0, 0),
          "TORR": (255, 0, 255), "TORP": (160, 32, 240), "TORE": (255, 255, 255), "FFW": (139, 0, 0), "FFWE": (255, 20, 147)}
COLOR_FILE = PROJECT / "config" / "warning_colors.json"     # the user's own, over COLORS (viewer and placefile)


def _rgb(value) -> tuple:
    """(r, g, b) 0-255 from [r, g, b] or "#rrggbb"; ValueError otherwise."""
    if isinstance(value, str):
        h = value.strip().lstrip("#")
        if len(h) != 6:
            raise ValueError(f"not a #rrggbb colour: {value!r}")
        value = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"not an (r, g, b) colour: {value!r}")
    out = tuple(int(v) for v in value)
    if any(v < 0 or v > 255 for v in out) or any(isinstance(v, bool) for v in value):
        raise ValueError(f"colour components must be 0-255: {value!r}")
    return out


def colors() -> dict:
    """The warning colours in use: COLORS with the user's saved choices over them (a missing or damaged
    file, or a bad entry in it, falls back to the NWS colour)."""
    try:
        saved = json.loads(COLOR_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    out = dict(COLORS)
    for k in COLORS:
        try:
            if isinstance(saved, dict) and k in saved:
                out[k] = _rgb(saved[k])
        except (ValueError, TypeError):
            pass
    return out


def set_colors(given: dict | None) -> dict:
    """Save the user's warning colours ({kind: [r, g, b] or "#rrggbb"} for any of COLORS' keys; None or
    {}: back to the NWS colours).  Returns the colours in use."""
    given = given or {}
    if not isinstance(given, dict) or not set(given) <= set(COLORS):
        raise ValueError(f"warning colours are for {', '.join(COLORS)}")
    keep = {k: list(_rgb(v)) for k, v in given.items() if _rgb(v) != COLORS[k]}
    if keep:
        COLOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = COLOR_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(keep, indent=1), encoding="utf-8")
        os.replace(tmp, COLOR_FILE)
    else:
        COLOR_FILE.unlink(missing_ok=True)
    return colors()


def hail_size(dbz: float) -> float:
    return next((s for d, s in HAIL if dbz >= d), 0.0)


def hail_name(inch: float) -> str:
    from .hail import name
    return name(inch)


def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    n, c = len(poly), False
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def _inside_many(poly: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """_inside for many points at once (ray casting)."""
    c = np.zeros(len(X), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        cross = ((y1 > Y) != (y2 > Y)) & (X < (x2 - x1) * (Y - y1) / (y2 - y1) + x1)
        c ^= cross
    return c


PLACE_POP = 1000          # towns named in the warning text: at least this many people
NEAR_PLACE = 60000.0      # m: farther than this from every such town, the text gives no town
KM_MI = 0.621371
POINTS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
SNAP_REACH = {"SPS": 7000.0, "SVR": 7000.0, "TOR": 3500.0}   # m: how far a polygon's corner moves onto a county line
# The warnings' wording: the National Weather Service's WarnGen text, the same for every warning of a kind as the
# NWS's own are.  The product's name, what the storm is in its "* At ..." bullet, then by code (SVR / SVRC / SVRD,
# TOR / TORR / TORP / TORE) the calls to action and the impacts.
NAMES = {"SPS": "Special Weather Statement", "SVR": "Severe Thunderstorm Warning", "TOR": "Tornado Warning"}
WHO = {"SPS": "Doppler radar was tracking a strong thunderstorm",
       "SVR": "a severe thunderstorm was located",
       "TOR": "a severe thunderstorm capable of producing a tornado was located",
       "TORR": "a confirmed tornado was located",
       "TORP": "a confirmed large and destructive tornado was observed",
       "TORE": "a confirmed large and destructive tornado was observed"}
_TAKE_COVER = ("Move to a basement or an interior room on the lowest floor of a sturdy building. Avoid windows. If you "
               "are outdoors, in a mobile home, or in a vehicle, move to the closest substantial shelter and protect "
               "yourself from flying debris.")
ACTIONS = {
    "SPS": "If outdoors, consider seeking shelter inside a building.",
    "SVR": "For your protection move to an interior room on the lowest floor of a building.",
    "SVRC": "For your protection move to an interior room on the lowest floor of a building.",
    "SVRD": ("For your protection move to an interior room on the lowest floor of a building. This is a dangerous "
             "storm. If you are outside, get inside a sturdy building now."),
    "TOR": "TAKE COVER NOW! " + _TAKE_COVER,
    "TORR": "To repeat, a tornado is on the ground. TAKE COVER NOW! " + _TAKE_COVER,
    "TORP": ("To repeat, a large, extremely dangerous and potentially deadly tornado is on the ground. To protect your "
             "life, TAKE COVER NOW! " + _TAKE_COVER),
    "TORE": ("To repeat, a large, extremely dangerous and potentially deadly tornado is on the ground. To protect your "
             "life, TAKE COVER NOW! " + _TAKE_COVER),
}
IMPACTS = {
    "TOR": ("Flying debris will be dangerous to those caught without shelter. Mobile homes will be damaged or "
            "destroyed. Damage to roofs, windows, and vehicles will occur. Tree damage is likely."),
    "TORP": ("You are in a life-threatening situation. Flying debris may be deadly to those caught without shelter. "
             "Mobile homes will be destroyed. Considerable damage to homes, businesses, and vehicles is likely and "
             "complete destruction is possible."),
}
IMPACTS["TORR"], IMPACTS["TORE"] = IMPACTS["TOR"], IMPACTS["TORP"]
# a severe or strong storm's impacts, by its wind (mph) and hail (in): (at least, wording), strongest first
WIND_IMPACTS = ((80, "Flying debris will be dangerous to those caught without shelter. Mobile homes will be heavily "
                     "damaged. Expect considerable damage to roofs, windows, and vehicles. Extensive tree damage and "
                     "power outages are likely."),
                (70, "Expect considerable tree damage. Damage is likely to mobile homes, roofs, and outbuildings."),
                (58, "Expect wind damage to roofs, siding, and trees."),
                (40, "Gusty winds could knock down tree limbs and blow around unsecured objects."))
HAIL_IMPACTS = ((2.75, "People and animals outdoors will be severely injured. Expect shattered windows, extensive "
                       "damage to roofs, siding, and vehicles."),
                (1.75, "People and animals outdoors will be injured. Expect hail damage to roofs, siding, windows, and "
                       "vehicles."),
                (1.0, "Hail damage to vehicles is expected."),
                (0.5, "Minor hail damage to vegetation is possible."))
TOR_POSSIBLE = ("Tornadoes can develop quickly from severe thunderstorms. If you spot a tornado, go at once into a basement or "
                "small central room in a sturdy structure.")
SOURCES = {"TOR": "Radar indicated rotation", "TORR": "Radar confirmed tornado", "SVR": "Radar indicated",
           "SPS": "Radar indicated"}
# who reported it (reports.py), as a SOURCE line names them
REPORTERS = {"Storm chaser": "Storm chasers", "Trained spotter": "Trained weather spotters",
             "Law enforcement": "Law enforcement"}


# which active warnings a new one is kept off (WarningCenter._apart): its own kind; a statement off every warning.  A
# tornado warning inside a severe thunderstorm warning is how the NWS issues them, so those two may overlap.
APART = {"SPS": ("SPS", "SVR", "TOR"), "SVR": ("SVR",), "TOR": ("TOR",)}


def _cross(a, b, p) -> float:
    """> 0: p left of a -> b."""
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _area(P) -> float:
    x, y = np.asarray(P, dtype=float).T
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _hull(P: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise (its inside on the left of every edge)."""
    pts = sorted(map(tuple, np.asarray(P, dtype=float)))
    if len(pts) < 3:
        return np.asarray(pts)
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def _fewer(H: np.ndarray, most: int = SHAPE_POINTS, grow: float = SHAPE_GROW) -> np.ndarray:
    """A convex outline (counter-clockwise) with fewer corners: the edge whose neighbours, run on to meet, add the
    least area goes, until ``most`` corners are left or the next would make it more than ``grow`` bigger."""
    H = np.asarray(H, dtype=float)
    limit = _area(H) * (1.0 + grow)
    while len(H) > max(most, 3):
        n, best = len(H), None
        for i in range(n):
            a, b, c, d = H[i - 1], H[i], H[(i + 1) % n], H[(i + 2) % n]
            d1, d2 = b - a, d - c
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if den <= 1e-9:                               # they do not meet on the outside
                continue
            t = ((c[0] - a[0]) * d2[1] - (c[1] - a[1]) * d2[0]) / den
            X = a + d1 * t
            add = 0.5 * abs(float((X[0] - b[0]) * (c[1] - b[1]) - (X[1] - b[1]) * (c[0] - b[0])))
            if t >= 1.0 and (best is None or add < best[0]):
                best = (add, i, X)
        if best is None:
            break
        _add, i, X = best
        T = _replace(H, i, X)
        if _area(T) > limit:
            break
        H = T
    return H


def _replace(H: np.ndarray, i: int, X) -> np.ndarray:
    """H with corners i and i + 1 (round the end) made one, at X."""
    n = len(H)
    keep = [H[k] for k in range(n) if k not in (i, (i + 1) % n)]
    keep.insert(i if i + 1 < n else 0, np.asarray(X, dtype=float))
    return np.asarray(keep)


def _clip_right(P: np.ndarray, a, b) -> np.ndarray:
    """The part of polygon P on the right of the line a -> b (Sutherland-Hodgman, one edge)."""
    out = []
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        cp, cq = _cross(a, b, p), _cross(a, b, q)
        if cp <= 0.0:
            out.append(p)
        if (cp < 0.0 < cq) or (cq < 0.0 < cp):
            f = cp / (cp - cq)
            out.append(p + (q - p) * f)
    return np.asarray(out, dtype=float).reshape(-1, 2)


def _overlaps(P: np.ndarray, H: np.ndarray) -> bool:
    """Polygon P and convex polygon H share some area (a corner of one inside the other, or crossing edges)."""
    if (P[:, 0].max() <= H[:, 0].min() or P[:, 0].min() >= H[:, 0].max()
            or P[:, 1].max() <= H[:, 1].min() or P[:, 1].min() >= H[:, 1].max()):
        return False
    if any(all(_cross(a, b, p) > 0.0 for a, b in zip(H, np.roll(H, -1, axis=0))) for p in P):
        return True
    if _inside_many(P, H[:, 0], H[:, 1]).any():
        return True
    for p, q in zip(P, np.roll(P, -1, axis=0)):
        for a, b in zip(H, np.roll(H, -1, axis=0)):
            if _cross(p, q, a) * _cross(p, q, b) < 0.0 and _cross(a, b, p) * _cross(a, b, q) < 0.0:
                return True
    return False


def _edge_dist(P: np.ndarray, x: float, y: float) -> float:
    """Distance (m) from (x, y) to polygon P's outline."""
    B = np.roll(P, -1, axis=0)
    d = B - P
    f = np.clip(((x - P[:, 0]) * d[:, 0] + (y - P[:, 1]) * d[:, 1]) / np.maximum((d * d).sum(axis=1), 1e-9), 0.0, 1.0)
    return float(np.hypot(P[:, 0] + f * d[:, 0] - x, P[:, 1] + f * d[:, 1] - y).min())


def _county_list(cov) -> str:
    """'northern McClain, northwestern Cleveland and southern Oklahoma Counties', the most covered first ('' for none)."""
    from . import counties as cty
    heads = [(p.lower() + " " if p else "") + cty.county_line(c).split(" in ")[0] for c, p in cov]
    kinds = {h.rsplit(" ", 1)[-1] for h in heads}
    plural = {"County": "Counties", "Parish": "Parishes", "Borough": "Boroughs"}
    end = ""
    if len(heads) > 1 and len(kinds) == 1 and kinds <= set(plural):
        k = kinds.pop()
        heads, end = [h[:-len(k) - 1] for h in heads], " " + plural[k]
    return ((", ".join(heads[:-1]) + " and " + heads[-1]) if len(heads) > 1 else "".join(heads)) + end


def arrivals(towns, x: float, y: float, vx: float, vy: float, minutes: float) -> list:
    """When a storm at (x, y) moving (vx, vy) m/s reaches each of ``towns`` (name, x, y, ...): [(name, x, y, minutes)] in
    order, only those it reaches within ``minutes`` and passes within 8 km of."""
    sp = math.hypot(vx, vy)
    if sp < 1.34:                                     # 3 mph
        return []
    out = []
    for name, tx, ty, *_ in towns:
        along, across = ((tx - x) * vx + (ty - y) * vy) / sp, abs((ty - y) * vx - (tx - x) * vy) / sp
        mins = along / sp / 60.0
        if 0.0 <= mins <= minutes + 1.0 and across <= 8000.0:
            out.append((name, tx, ty, mins))
    return sorted(out, key=lambda a: a[3])


def _and_list(names) -> str:
    """'Moore, Norman, and Noble'."""
    names = list(names)
    return names[0] if len(names) == 1 else " and ".join(names) if len(names) == 2 else ", ".join(names[:-1]) + ", and " + names[-1]


class WarningCenter:
    def __init__(self, sim):
        self.sim = sim
        self.items: list[dict] = []
        self._next = 1
        self._last = -1e9
        self._rng = random.Random(int(sim.settings.get("seed", 1) or 1) * 31 + 7)
        self.rm = None              # the Bunkers right mover: a storm's motion until its track gives one
        self._now: dict = {}        # storm id -> this look's assessment (which storms are still in a shared polygon)
        self.last_storms: list = []  # the latest assessment: the chasers' hail and wind reports go on these (reports.py)

    def _motion_default(self):
        if self.rm is None:
            try:
                from .sounding import diagnostics
                self.rm = tuple(diagnostics(self.sim.sounding, south=getattr(self.sim, "south", False))["rm"])
            except Exception:
                self.rm = (10.0, 5.0)
        return self.rm

    # ------------------------------------------------------------ the storms
    def _hail_levels(self, z_h):
        """(0 C height, -20 C height, hail growth zone mask) on the model's levels, from the environment's sounding
        (MESH's freezing levels are the environment's, as the NWS takes them from the RAP), cached."""
        from . import hail as hl
        got = getattr(self, "_hail_lv", None)
        if got is None or got[0] is not self.sim.env:
            snd = self.sim.env.sounding
            T = np.interp(np.asarray(z_h, dtype=np.float64), snd.agl(), np.asarray(snd.T, dtype=np.float64))
            got = self._hail_lv = (self.sim.env, hl.levels(T, z_h))
        return got[1]

    def _hail(self, f, sl, z_h, dbz03: float) -> tuple[float, tuple | None]:
        """The storm's hail (in) in window ``sl`` of fields f: the 0-3 km reading, MESH and the scheme's own hail,
        as far as its updraft in the hail growth zone holds them up (hail.storm_size); and where its core is, the
        (row, column) of the window's highest MESH (None: no hail aloft)."""
        from . import hail as hl
        import cupy as cp
        old, core = hail_size(dbz03), None
        try:
            h0, h20, hgz = self._hail_levels(z_h)
            col = hl.mesh_mm(f.dbz[(slice(None),) + sl], z_h, h0, h20, cp)
            mesh = float(col.max())
            if mesh > 0.0:
                j, i = divmod(int(col.argmax()), col.shape[1])
                core = (sl[0].start + j, sl[1].start + i)
            k = np.nonzero(hgz)[0]
            if len(k) == 0:
                return old, core
            w = float(f.wc[k[0]:k[-1] + 1][(slice(None),) + sl].max())
            zm = float(np.mean(np.asarray(z_h)[k]))
            rho = 1.225 * math.exp(-zm / 8500.0)
            dm = float(f.hail_d[sl].max()) if getattr(f, "hail_d", None) is not None else None
            return hl.storm_size(old, mesh, w, rho, dm), core
        except Exception:                                    # noqa: BLE001 -- the 0-3 km reading, as before
            return old, core

    def hail_json(self) -> list:
        """The storms' hail cores for the map's hail icons (app.js hailIcon), biggest first, one per HAIL_SEP: the radar's
        estimate at the latest look, not the chasers' reports."""
        keep = []
        for s in sorted((s for s in self.last_storms if s["hail_radar"] > 0.0), key=lambda s: -s["hail_radar"]):
            if all(math.hypot(s["hx"] - k["x"], s["hy"] - k["y"]) >= HAIL_SEP for k in keep):
                keep.append({"storm": s["storm"], "x": round(s["hx"]), "y": round(s["hy"]), "size": s["hail_radar"],
                             "dbz": round(s["dbz"])})
        return keep

    def _assess(self, fields: dict, t: float) -> list[dict]:
        import cupy as cp
        from . import radar as rd
        sim, eng = self.sim, self.sim.engine
        self._motion_default()
        z_h = np.asarray(sim.env.z_h)
        k2, k7 = 0, int(np.searchsorted(z_h, 3000.0))
        vrots = {}
        out = []
        tors = [c for c in sim.tornadoes.items if c.found and c.seen >= rd.TORNADO_CONFIRM]
        live = [tr for tr in eng.tracks.live if t - tr.last[0] <= 180.0]
        # each tornado belongs to the nearest storm only
        owner = {}
        for c in tors:
            near = min(live, key=lambda tr: math.hypot(c.x - tr.last[1], c.y - tr.last[2]), default=None)
            if near is not None and math.hypot(c.x - near.last[1], c.y - near.last[2]) < STORM_R:
                owner.setdefault(near.id, []).append(c)
        for tr in eng.tracks.live:
            lt, x, y, w = tr.last
            if t - lt > 180.0 or t - tr.born < MIN_AGE:
                continue
            f = next((q for q in fields.values() if q.x0 <= x < q.x0 + q.nx * q.dx and q.y0 <= y < q.y0 + q.ny * q.dx), None)
            if f is None:
                continue
            dx = f.dx
            i, j, n = int((x - f.x0) / dx), int((y - f.y0) / dx), int(STORM_R / dx)
            sl = (slice(max(j - n, 0), j + n + 1), slice(max(i - n, 0), i + n + 1))
            wind = float(cp.hypot(f.uc[0][sl], f.vc[0][sl]).max())
            dbz = float(f.dbz[k2:k7 + 1][(slice(None),) + sl].max())
            hail_in, core = self._hail(f, sl, z_h, dbz)
            hx, hy = (x, y) if core is None else (f.x0 + (core[1] + 0.5) * dx, f.y0 + (core[0] + 0.5) * dx)
            if id(f) not in vrots:
                vrots[id(f)] = rd.lowlevel_vrot(f.uc, f.vc, z_h, dx, getattr(f, "cyc", 1.0))
            nr = max(int(TOR_R / dx), 1)
            vrot = float(vrots[id(f)][max(j - nr, 0):j + nr + 1, max(i - nr, 0):i + nr + 1].max())   # cyclonic only
            tor = owner.get(tr.id, [])
            twind = max((c.ve if c.ve is not None else rd.DEBRIS_V0 + c.s * (rd.DEBRIS_V1 - rd.DEBRIS_V0)) for c in tor) if tor else 0.0
            vx, vy = tr.velocity(default=self.rm)
            # the forward flank: the reflectivity-weighted middle of the lowest level's 40+ dBZ echo near it
            nf = int(FFD_R / dx)
            j0, i0 = max(j - nf, 0), max(i - nf, 0)
            low = f.dbz[0][j0:j + nf + 1, i0:i + nf + 1]
            zl = cp.where(low >= FFD_DBZ, 10.0 ** (0.1 * low), 0.0)
            tot = float(zl.sum())
            if tot > 0.0:
                jj, ii = cp.mgrid[0:low.shape[0], 0:low.shape[1]]
                cx = f.x0 + (i0 + float((zl * ii).sum()) / tot + 0.5) * dx
                cy = f.y0 + (j0 + float((zl * jj).sum()) / tot + 0.5) * dx
            else:
                cx, cy = x, y
            # a tornado warning sits on the tornado, else on the storm's updraft and its rotation
            best = max(tor, key=lambda c: c.s) if tor else None
            tx, ty = (best.x, best.y) if best is not None else (x, y)
            # what chasers have reported near it (reports.py) counts as much as the model's own estimate; a
            # spotter's report on the tornado makes its warning observed, a severe hail or wind report the SVR's.  So does
            # the radar's own look at it: a debris signature, or very strong rotation (radar.STRONG_ROT)
            rep_hail, rep_mph = sim.reports.storm_obs(x, y, t)
            sev_obs = rep_hail >= 1.0 or rep_mph >= 58.0
            report = (sim.reports.reported_near(float(tx), float(ty)) if tor
                      else sim.reports.storm_report_near(x, y) if sev_obs else None)
            radar = any(c.radar_confirmed(t) for c in tor)
            out.append(dict(storm=tr.id, x=x, y=y, vx=vx, vy=vy, w=w, age=t - tr.born, dbz=dbz, uh=tr.rotation(),
                            wind=max(wind, rep_mph / MS_MPH), hail=max(hail_in, rep_hail), wind_radar=wind,
                            hail_radar=hail_in, hx=float(hx), hy=float(hy), vrot=vrot, tornado=bool(tor), twind=twind, cx=cx, cy=cy,
                            tx=float(tx), ty=float(ty), observed=bool(tor) and (report is not None or radar), radar=radar,
                            sev_obs=sev_obs, report=report))
        return out

    # ------------------------------------------------------------ products
    def _product(self, s: dict) -> tuple[str, list] | None:
        k = self.sim.storm_scale(s["x"], s["y"])          # low-CAPE storms: sim.STORM_W_GAIN
        rotating = s["vrot"] >= TOR_VROT or (s["vrot"] >= TOR_VROT_MESO and s["uh"] >= TOR_UH * k)
        if s["tornado"] or (rotating and s["w"] >= TOR_W * k and s["age"] >= TOR_AGE * k):
            tags = ["observed" if s["observed"] else "radar indicated"]      # a spotter's report or the radar's own look (_assess)
            if s["observed"] and s["twind"] >= 50.0:
                tags.append("PDS")
            return "TOR", tags
        mph, hail = s["wind"] * MS_MPH, s["hail"]
        if mph >= 58 or hail >= 1.0:
            tag = "destructive" if (mph >= 80 or hail >= 2.75) else "considerable" if (mph >= 70 or hail >= 1.75) else ""
            return "SVR", ([tag] if tag else []) + (["observed"] if s["sev_obs"] else [])
        if mph >= 40 or hail >= 0.5:
            return "SPS", []
        return None

    @staticmethod
    def _anchor(kind: str, s: dict) -> tuple:
        """Where a warning of this kind sits on the storm: the tornado (or rotation) for a TOR, else the forward flank."""
        return (s["tx"], s["ty"]) if kind == "TOR" else (s["cx"], s["cy"])

    def _polygon(self, kind: str, s: dict, members=None) -> np.ndarray:
        """The warning's outline: storm-based ahead of ``s`` or, for a group, the hull round each member's, then onto
        the county lines with every member's anchor kept inside."""
        members = members or [s]
        raw = np.vstack([self._quad(kind, m) for m in members])
        poly = raw if len(members) == 1 else _fewer(_hull(raw))
        cm = self.county_map()
        if cm is None:
            return poly
        try:                                   # onto the county (and state) lines near it, as a forecaster draws it
            return cm.snap(poly, SNAP_REACH[kind], keep_inside=[self._anchor(kind, m) for m in members])
        except Exception:                      # noqa: BLE001 -- the storm-based polygon as it was
            return poly

    def _quad(self, kind: str, s: dict) -> np.ndarray:
        minutes, hb, hf, behind = SHAPE[kind]
        ax, ay = self._anchor(kind, s)
        sp = math.hypot(s["vx"], s["vy"])
        ux, uy = (s["vx"] / sp, s["vy"] / sp) if sp > 1.0 else (self.rm[0] / max(math.hypot(*self.rm), 1e-6),
                                                                self.rm[1] / max(math.hypot(*self.rm), 1e-6))
        if kind == "TOR":
            L = min(max(sp * minutes * 60.0, TOR_LEN[0]), TOR_LEN[1])
        else:
            L = max(sp, 8.0) * minutes * 60.0 + 10000.0
        nx, ny = -uy, ux
        bx, by = ax - ux * behind * 1000.0, ay - uy * behind * 1000.0
        fx, fy = ax + ux * L, ay + uy * L
        return np.array([[bx + nx * hb * 1e3, by + ny * hb * 1e3], [fx + nx * hf * 1e3, fy + ny * hf * 1e3],
                         [fx - nx * hf * 1e3, fy - ny * hf * 1e3], [bx - nx * hb * 1e3, by - ny * hb * 1e3]])

    def _emergency(self, poly: np.ndarray, s: dict) -> bool:
        if s["twind"] >= 74.0:
            return True
        if s["twind"] < 61.0:
            return False
        towns = getattr(self.sim.env, "towns", None)
        if towns is None or not len(towns):
            return False
        big = towns[towns[:, 2] >= EMERGENCY_TOWN]
        return any(_inside(poly, float(tx), float(ty)) for tx, ty, _ in big)

    def step(self, fields: dict, t: float) -> None:
        if t - self._last < WARN_EVERY:
            return
        self._last = t
        now = time.time()
        for w in self.items:                              # run out
            if w["active"] and t >= w["t1"]:
                w["active"], w["wall1"] = False, now
                if w.get("history") is not None:          # WarnGen's: the expiry is a version of its own
                    w["history"].append(dict(v=len(w["history"]) + 1, action="EXP", t=float(t), wall=now, t1=float(w["t1"]),
                                             code=self.code(w), tags=list(w["tags"]), text=w.get("text", "")))
        try:
            storms = self._assess(fields, t)
            self.last_storms = storms
        except Exception as exc:                          # never stop a run over a warning
            self.sim.engine.note("warning", f"warnings skipped this minute: {exc}")
            return
        self._now = {s["storm"]: s for s in storms}
        plans = {}
        for s in storms:
            got = self._product(s)
            if got is not None:
                plans.setdefault(got[0], []).append((s, got[1]))
        # the highest product first: the TORs, then the SVRs (which then cover their storms' would-be SPSs)
        for kind in sorted(plans, key=lambda k: -RANK[k]):
            need = [n for n in (self._carry_on(kind, s, tags, t, now) for s, tags in plans[kind]) if n is not None]
            for group in self._groups(kind, need):
                self._issue_group(kind, group, t, now)
        self._follow_up(t, now)

    def _carry_on(self, kind: str, s: dict, tags: list, t: float, now: float):
        """The storm's warning of this kind carried on (upgraded, extended or updated in place), or None when another
        covers it; otherwise (s, tags, the warnings to end once its new one is out) for a new polygon."""
        px, py = self._anchor(kind, s)
        mine = [w for w in self.items if w["active"] and s["storm"] in w["storms"] and w["kind"] == kind and not w.get("manual")]
        # a storm already inside a warning of this kind (or a higher one, for SPS / SVR) is covered by
        # it, whichever storm it was issued for: one polygon for a cluster, as forecasters draw them
        cover = [w for w in self.items if w["active"] and (_inside(w["poly"], px, py) or (
                     kind == "TOR" and w["kind"] == "TOR"
                     and math.hypot(w["anchor"][0] - px, w["anchor"][1] - py) < TOR_SAME))
                 and (w["kind"] == kind or (kind != "TOR" and RANK[w["kind"]] > RANK[kind]))]
        if any(w.get("manual") and w["kind"] == kind and _inside(w["poly"], px, py) for w in cover):
            return None                                 # a warning issued by hand covers it: left as the forecaster drew it
        if cover and not (mine and _inside(mine[-1]["poly"], px, py)):
            if kind != "TOR":
                # one of its storms now: it is not ended under this one while it is still inside (_release)
                for w in cover:
                    if w["kind"] == kind and not w.get("manual") and s["storm"] not in w["storms"] and _inside(w["poly"], px, py):
                        w["storms"].append(s["storm"])
                return None
            # a tornado warning it is inside carries on for it; one it is only near (TOR_SAME) is left to
            # its own storm and the new one is butted against it (_apart), never ended for this storm's sake
            mine = [w for w in cover if w["kind"] == "TOR" and not w.get("manual") and _inside(w["poly"], px, py)] or mine
        # an upgrade ends the storm's lower products (its SPS once it is warned, both once a tornado is)
        lower = [low for low in self.items
                 if low["active"] and s["storm"] in low["storms"] and RANK[low["kind"]] < RANK[kind]]
        if mine and _inside(mine[-1]["poly"], px, py):
            for low in lower:
                self._release(low, [s["storm"]], now)
            w = mine[-1]
            if s["storm"] not in w["storms"]:            # carrying on in another storm's warning: one of its storms
                w["storms"].append(s["storm"])
            new_tags = self._merged_tags(kind, w["tags"], tags, w["poly"], s)
            if kind == "TOR" and w["t1"] - t <= TOR_EXTEND_LEFT and self._rng.random() < TOR_EXTEND:
                self._issue(kind, sorted(set(new_tags) | {"extended"}), s, t, now, replaces=w)
            elif self._rank_tags(kind, new_tags) > self._rank_tags(kind, w["tags"]):
                # a higher tag (considerable, destructive, observed, PDS, emergency) goes out at once as a statement
                self._statement(w, s, new_tags, t, now, [q for q in map(self._now.get, w["storms"])
                                                         if q is not None and _inside(w["poly"], *self._anchor(kind, q))])
            return None
        if kind == "TOR" and self._emergency(self._polygon(kind, s), s):
            tags = tags + ["emergency"]
        # left its polygon (or none yet): a new one ahead of it; the old ones and the lower products end only
        # once it has gone out, so a storm is never left without the warning it had
        return s, tags, mine + lower

    def _groups(self, kind: str, need: list) -> list:
        """The storms needing a new polygon, in groups that share one: the strongest first, each joining the group
        within MERGE_R of it whose outline stays smallest and within MERGE_AREA, else starting its own; each alone
        for a TOR.  Every active warning of the kind is a group of the storms still in it: one a storm joins is
        reissued round them all (it ends as the new one goes out)."""
        if kind not in MERGE:
            return [[n] for n in need]
        groups: list = []                                 # [members, their storm-based quads, a new storm joined]
        for w in self.items:
            if not (w["active"] and w["kind"] == kind):
                continue
            live = [self._now[o] for o in dict.fromkeys(w["storms"])
                    if o in self._now and _inside(w["poly"], *self._anchor(kind, self._now[o]))]
            if live:
                groups.append([[(m, list(w["tags"]), [w]) for m in live],
                               np.vstack([self._quad(kind, m) for m in live]), False])
        for n in sorted(need, key=lambda n: (-self._rank_tags(kind, n[1]), -n[0]["wind"], -n[0]["hail"])):
            a, q = self._anchor(kind, n[0]), self._quad(kind, n[0])
            best = None
            for g in groups:
                if min(math.dist(a, self._anchor(kind, m[0])) for m in g[0]) >= MERGE_R:
                    continue
                size = _area(_hull(np.vstack([g[1], q])))
                if size <= MERGE_AREA and (best is None or size < best[1]):
                    best = (g, size)
            if best is None:
                groups.append([[n], q, True])
            else:
                best[0][0].append(n)
                best[0][1] = np.vstack([best[0][1], q])
                best[0][2] = True
        return [g[0] for g in groups if g[2]]

    def _issue_group(self, kind: str, group: list, t: float, now: float) -> None:
        """One warning for the group: its strongest storm's, with the group's worst wind and hail."""
        if len(group) == 1:
            s, tags, ends = group[0]
            self._issue(kind, tags, s, t, now, ends=ends)
            return
        members = [g[0] for g in group]
        lead = max(group, key=lambda g: (self._rank_tags(kind, g[1]), g[0]["wind"], g[0]["hail"]))[0]
        s = dict(lead, wind=max(m["wind"] for m in members), hail=max(m["hail"] for m in members),
                 report=lead.get("report") or next((m["report"] for m in members if m.get("report")), None))
        tags = self._merged_tags(kind, [], [x for g in group for x in g[1]], None, s)
        ends = list({id(w): w for g in group for w in g[2]}.values())
        self._issue(kind, tags, s, t, now, ends=ends, members=members)

    # ------------------------------------------------------------ after it is issued
    def _statement(self, w: dict, s: dict, tags: list, t: float, now: float, live=()) -> None:
        """A severe weather statement on the warning: the same warning (its number, its end), its storm where it is now,
        ``tags`` as they stand and its outline without what the storms ``live`` in it have passed.  The version it
        had stays in w["past"], as it was."""
        before = self.code(w)
        w.setdefault("past", []).append(dict({k: v for k, v in w.items() if k != "past"}, wall1=now, active=False))
        w.update(tags=list(tags), action="CON", tv=t, wallv=now, anchor=self._anchor(w["kind"], s))
        poly = self._behind_cut(w, live or [s])
        if poly is not None:
            office = w.get("office_ci")
            w["poly"] = poly
            self._counties(w)
            if office is not None:                # the office that issued it keeps it
                w["office_ci"] = office
        self._observe(w, s)                       # (the worst wind and hail it has been warned for: what its tags say)
        w["hazard"] = self._hazard(w["kind"], dict(s, wind=w["gust"] / MS_MPH, hail=w["hail_in"]), tags)
        if self.code(w) != before:
            self.sim.engine.note("warning", f"{self.code(w)} #{w['id']} for storm {s['storm']} (was {before}; {w['hazard']})")

    def _behind_cut(self, w: dict, live: list):
        """The warning's outline less the ground its storms have passed (SHAPE's distance behind the rearmost), or None
        when that is too little to redraw it for."""
        P = np.asarray(w["poly"], dtype=float)
        vx, vy = (float(np.mean([s[k] for s in live])) for k in ("vx", "vy"))
        sp = math.hypot(vx, vy)
        if sp < 2.0:
            return None
        ux, uy = vx / sp, vy / sp
        at = [self._anchor(w["kind"], s) for s in live]
        x, y = min(at, key=lambda p: p[0] * ux + p[1] * uy)
        back = SHAPE[w["kind"]][3] * 1000.0
        a = np.array([x - ux * back, y - uy * back])
        C = _clip_right(P, a, a + np.array([-uy, ux]) * 1000.0)     # the line runs to the left of the motion: ahead is its right
        if len(C) < 3 or not all(_inside(C, *p) for p in at):
            return None
        return C if TRIM_KEEP * _area(P) < _area(C) < TRIM_LEAST * _area(P) else None

    def _follow_up(self, t: float, now: float) -> None:
        """The automatic TORs and SVRs in force, as an office keeps them up: a statement every STATEMENT_EVERY, and
        cancelled once none of the storms in it has called for it for CANCEL_AFTER."""
        for w in self.items:
            kind = w["kind"]
            if not w["active"] or w.get("manual") or kind not in STATEMENT_EVERY:
                continue
            live = [s for s in (self._now.get(o) for o in w["storms"])
                    if s is not None and _inside(w["poly"], *self._anchor(kind, s))]
            due = [(s, p[1]) for s, p in ((s, self._product(s)) for s in live) if p is not None and RANK[p[0]] >= RANK[kind]]
            if due:
                w["due"] = t
                if t - w.get("tv", w["t0"]) >= STATEMENT_EVERY[kind]:
                    s, tags = max(due, key=lambda d: (d[0]["twind"], d[0]["wind"], d[0]["hail"]))
                    if self._product(s)[0] != kind:
                        tags = []
                    self._statement(w, s, self._merged_tags(kind, w["tags"], tags, w["poly"], s), t, now, live)
            elif t - w.get("due", w["t0"]) >= CANCEL_AFTER[kind]:
                self._end(w, now)
                why = "the storm has weakened" if live else "the storm has left it"
                self.sim.engine.note("warning", f"{self.code(w)} #{w['id']} cancelled ({why})")

    # ------------------------------------------------------------ issuing
    @staticmethod
    def _observe(w: dict, s: dict) -> None:
        """What the warning text says of its storm now: where (the warning's anchor), its motion, the gust (mph)
        and hail (inch) it is warned for, and who reported it (reports.py)."""
        w["at"] = (float(s["tx"]), float(s["ty"])) if w["kind"] == "TOR" else (float(s["cx"]), float(s["cy"]))
        w["motion"] = (float(s["vx"]), float(s["vy"]))
        w["gust"] = max(w.get("gust", 0), int(round(s["wind"] * MS_MPH / 5.0) * 5))
        w["hail_in"] = max(w.get("hail_in", 0.0), float(s["hail"]))
        w["tor_possible"] = w["kind"] == "SVR" and s.get("vrot", 0.0) >= TOR_VROT_MESO      # turning, short of a tornado warning
        w["radar"] = bool(s.get("radar")) or w.get("radar", False)      # the radar has confirmed the tornado
        rep = s.get("report")
        if rep:
            w["report"] = {k: rep[k] for k in ("who", "desc", "kind", "hail", "mph") if k in rep}

    def county_map(self, proj=None):
        """The county map (counties.py) of the run's projection, or None without one or without the county data."""
        from . import counties
        proj = proj if proj is not None else getattr(self.sim, "proj", None)
        if proj is None or not counties.available():
            return None
        got = getattr(self, "_cmap", None)
        if got is None or got.proj is not proj:
            got = self._cmap = counties.CountyMap(proj)
        return got

    def _counties(self, w: dict) -> None:
        """The counties the warning covers and its office's."""
        cm = self.county_map()
        if cm is None:
            return
        try:
            cov = cm.covered(w["poly"])
            w["counties"] = [(int(c), p) for c, _share, p in cov]
            at = cm.at(float(w["anchor"][0]), float(w["anchor"][1]))
            w["office_ci"] = at if at is not None else (cov[0][0] if cov else None)
        except Exception:                      # noqa: BLE001 -- a warning without county names, never none
            pass

    def next_etn(self, kind: str) -> int:
        """The next event number of this kind of warning: tornado, severe and flash flood warnings each count their own."""
        return 1 + max((w.get("etn", w["id"]) for w in self.items if w["kind"] == kind), default=0)

    def _places(self, proj):
        """(x, y, pop, names) of the towns of PLACE_POP or more, in proj's metres (cached per projection)."""
        key = (round(proj.lat0, 4), round(proj.lon0, 4))
        got = getattr(self, "_place_cache", None)
        if got is None or got[0] != key:
            from . import geo
            cs = [c for c in geo.cities() if c["pop"] >= PLACE_POP]
            if cs:
                x, y = proj.fwd(np.array([c["lat"] for c in cs]), np.array([c["lon"] for c in cs]))
                pop = np.array([c["pop"] for c in cs])
            else:
                x = y = pop = np.zeros(0)
            got = self._place_cache = (key, (np.asarray(x), np.asarray(y), pop, [c["name"] for c in cs]))
        return got[1]

    def locate(self, x: float, y: float, proj, near: bool = False) -> str:
        """'6 miles southwest of Moore', 'near Moore' (``near``: a warning's wording within 4 miles) or 'over Moore' (the nearest town of PLACE_POP), '' if none is within NEAR_PLACE.
        Also the storm reports placefile's (lsr.py)."""
        X, Y, _, names = self._places(proj)
        if not len(X):
            return ""
        d = np.hypot(X - x, Y - y)
        k = int(np.argmin(d))
        if d[k] > NEAR_PLACE:
            return ""
        mi = int(round(d[k] / 1000.0 * KM_MI))
        if mi < 2:
            return f"over {names[k]}"
        if near and mi < 4:
            return f"near {names[k]}"
        bearing = math.degrees(math.atan2(x - X[k], y - Y[k])) % 360.0
        return f"{mi} miles {POINTS[int((bearing + 22.5) // 45) % 8]} of {names[k]}"

    def _impacted(self, w: dict, proj, most: int = 8) -> list:
        """The biggest towns inside the warning's polygon: (name, x, y)."""
        X, Y, pop, names = self._places(proj)
        poly = np.asarray(w["poly"], dtype=float)
        if not len(X):
            return []
        box = ((X >= poly[:, 0].min()) & (X <= poly[:, 0].max()) & (Y >= poly[:, 1].min()) & (Y <= poly[:, 1].max()))
        k = np.flatnonzero(box)
        k = k[_inside_many(poly, X[k], Y[k])]
        return [(names[i], float(X[i]), float(Y[i])) for i in k[np.argsort(-pop[k])][:most]]

    @staticmethod
    def _end(w: dict, now: float) -> None:
        w["active"], w["wall1"] = False, now

    def _shared(self, w: dict, ids) -> bool:
        """Is another of the warning's storms (not ``ids``) still inside its polygon at this look."""
        return any(o not in ids and o in self._now and _inside(w["poly"], *self._anchor(w["kind"], self._now[o]))
                   for o in w["storms"])

    def _release(self, w: dict, ids, now: float) -> None:
        """Storms ``ids`` are done with warning w: it ends, unless another of its storms is still in it."""
        if self._shared(w, ids):
            w["storms"] = [o for o in w["storms"] if o not in ids]
        else:
            self._end(w, now)

    def _issue(self, kind: str, tags: list, s: dict, t: float, now: float, replaces: dict | None = None,
               ends=(), members=None) -> None:
        """A new warning for ``s`` (and the rest of ``members``, a group sharing it).  ``replaces`` is ended once it
        goes out, and ``ends`` are released (ended unless another of their storms is still in them), only then; the
        new polygon is not kept off the ones that end."""
        members = members or [s]
        ids = [m["storm"] for m in members]
        anchor = self._anchor(kind, s)
        ends = [w for w in ends if w is not replaces] + ([replaces] if replaces is not None else [])
        gone = [w for w in ends if w is replaces or not self._shared(w, ids)]
        raw = self._polygon(kind, s, members)
        poly = self._apart(kind, raw, [self._anchor(kind, m) for m in members], gone)
        if poly is None:
            if kind != "TOR":                 # the storm is inside another warning's outline already: that covers it
                return
            poly = raw                        # a tornado is never left unwarned for the sake of an overlap
        elif (kind != "TOR" and _area(poly) < max(MIN_AREA, MIN_KEEP * _area(raw))
              and self._beside(kind, [self._anchor(kind, m) for m in members], gone)):
            return                            # at the edge of a warning of its kind that covers its path
        for old in ends:
            if any(old is g for g in gone):
                self._end(old, now)
            else:
                old["storms"] = [o for o in old["storms"] if o not in ids]
        t1 = t + SHAPE[kind][0] * 60.0
        storms = list(dict.fromkeys(ids))
        w = dict(id=self._next, etn=self.next_etn(kind), kind=kind, tags=list(tags), storm=s["storm"], storms=storms, t0=t, t1=t1, wall0=now,
                 wall1=None, active=True, poly=poly, anchor=anchor, hazard=self._hazard(kind, s, tags),
                 replaces=replaces["id"] if replaces is not None else None)
        self._observe(w, s)
        self._counties(w)
        self.items.append(w)
        self._next += 1
        how = ""
        if replaces is not None:
            how = f" (extends #{replaces['id']})" if "extended" in tags else f" (replaces #{replaces['id']})"
        who = (f"storm {storms[0]}" if len(storms) == 1 else "storms " + ", ".join(map(str, storms[:4]))
               + (f" and {len(storms) - 4} more" if len(storms) > 4 else ""))
        self.sim.engine.note("warning", f"{self.code(w)} #{w['id']} for {who}{how} ({w['hazard']})")

    # ------------------------------------------------------------------ the warning generator: a warning by hand
    MANUAL_KINDS = {"SPS": "Special Weather Statement", "SVR": "Severe Thunderstorm Warning", "TOR": "Tornado Warning",
                    "FFW": "Flash Flood Warning"}

    def issue_manual(self, kind: str, tags: list, poly, minutes: float, t: float, now: float, storm: dict | None = None) -> dict:
        """A warning issued by hand: ``kind`` (SPS, SVR, TOR, FFW) and ``tags`` (observed, PDS, emergency, considerable, destructive ...),
        the polygon in metres, valid ``minutes`` from model time ``t``.  It is as the automatic ones are -- map, text product, placefile --
        but final: no storm is tied to it, so nothing upgrades, extends or ends it before its time; cancel() ends it.  ``storm``: the
        storm as WarnGen gives it (its place, motion, wind and hail), else the strongest one inside, else the criteria's own numbers."""
        if kind not in self.MANUAL_KINDS:
            raise ValueError(f"kind is one of {', '.join(self.MANUAL_KINDS)}")
        poly = np.asarray(poly, dtype=float)
        if poly.ndim != 2 or len(poly) < 3:
            raise ValueError("a warning needs a polygon of at least three points")
        c = poly.mean(axis=0)
        inside = [s for s in (self.last_storms or []) if _inside(poly, s["x"], s["y"])] if storm is None else []
        s = storm if storm is not None else max(inside, key=lambda s: (bool(s.get("tornado")), s.get("vrot", 0.0))) if inside else None
        if s is None:                                   # no storm in it: the criteria's own numbers
            s = dict(storm=-1, x=float(c[0]), y=float(c[1]), cx=float(c[0]), cy=float(c[1]), tx=float(c[0]), ty=float(c[1]), vx=10.0, vy=8.0,
                     wind={"TOR": 20.0, "SVR": 27.0, "SPS": 22.0, "FFW": 0.0}[kind], hail={"TOR": 0.0, "SVR": 1.0, "SPS": 0.5, "FFW": 0.0}[kind],
                     vrot=0.0, twind=0.0,
                     tornado=False, dbz=50.0)
        anchor = (float(s["tx"]), float(s["ty"])) if kind == "TOR" and (inside or storm is not None) else (float(c[0]), float(c[1]))
        tags = [x for x in tags if x]
        w = dict(id=self._next, etn=self.next_etn(kind), kind=kind, tags=list(tags), storm=s["storm"], storms=[], t0=t, t1=t + float(minutes) * 60.0, wall0=now, wall1=None,
                 active=True, poly=poly, anchor=anchor, hazard=self._hazard(kind, s, tags) if kind != "FFW" else "Flash flooding",
                 manual=True)
        self._observe(w, s)
        self._counties(w)
        self.items.append(w)
        self._next += 1
        self.sim.engine.note("warning", f"{self.code(w)} #{w['id']} issued by hand ({w['hazard']})")
        return w

    def cancel(self, wid: int, now: float) -> bool:
        """End an active warning now (by hand)."""
        for w in self.items:
            if w["id"] == wid and w["active"]:
                self._end(w, now)
                self.sim.engine.note("warning", f"{self.code(w)} #{w['id']} cancelled")
                return True
        return False

    def _beside(self, kind: str, anchors, ending) -> bool:
        """Is every anchor inside or within EDGE_GRACE of an active warning of this kind (not one ``ending``)."""
        near = [np.asarray(w["poly"], dtype=float) for w in self.items
                if w["active"] and w["kind"] == kind and not any(w is e for e in ending)]
        return bool(near) and all(any(_inside(P, *a) or _edge_dist(P, *a) <= EDGE_GRACE for P in near) for a in anchors)

    def _apart(self, kind: str, poly: np.ndarray, anchors, ending=()):
        """The new polygon cut back off every active warning it must not overlap (APART: another of its kind; a
        special weather statement off every warning), as a forecaster butts the next warning against the last one:
        cut along the edge of the other's outline that keeps most of it.  None when the storm itself is inside
        another's outline (that warning covers it).  ``anchors``: the storms' points (a group's).  The warnings
        ``ending`` with it do not count."""
        from .counties import thin
        P = np.asarray(poly, dtype=float)
        for w in self.items:
            if not w["active"] or any(w is e for e in ending) or w["kind"] not in APART[kind]:
                continue
            H = _hull(np.asarray(w["poly"], dtype=float))
            if not _overlaps(P, H):
                continue
            best = None
            for a, b in zip(H, np.roll(H, -1, axis=0)):
                if any(_cross(a, b, p) >= 0.0 for p in anchors):   # a storm on its inner side: cannot part them
                    continue
                C = _clip_right(P, a, b)
                if len(C) >= 3 and (best is None or _area(C) > _area(best)):
                    best = C
            if best is None:
                return None
            P = best
        return thin(P) if len(P) > 20 else P

    def _merged_tags(self, kind: str, old: list, new: list, poly, s: dict) -> list:
        up = set(old) | set(new)
        up.discard("extended")
        if kind == "TOR":
            if "observed" in up:
                up.discard("radar indicated")
            if self._emergency(poly, s):
                up.add("emergency")
        elif kind == "SVR" and "destructive" in up:
            up.discard("considerable")
        return sorted(up)

    @staticmethod
    def _rank_tags(kind: str, tags: list) -> int:
        if kind == "TOR":
            return 3 if "emergency" in tags else 2 if "PDS" in tags else 1 if "observed" in tags else 0
        if kind == "SVR":
            return 3 if "destructive" in tags else 2 if "considerable" in tags else 1 if "observed" in tags else 0
        return 0

    @staticmethod
    def _hazard(kind: str, s: dict, tags: list) -> str:
        """The HAZARD line, as WarnGen writes it: 'Tornado and quarter size hail', '70 mph wind gusts and golf ball
        size hail', 'Wind gusts up to 50 mph and half inch size hail'."""
        mph = int(round(s["wind"] * MS_MPH / 5.0) * 5)
        size = s["hail"]
        hail = f"{hail_name(size)} hail" if size >= 0.5 else ""
        if kind == "TOR":
            what = "Deadly tornado" if "emergency" in tags else "Damaging tornado" if "PDS" in tags else "Tornado"
            return what + (f" and {hail}" if size >= 0.75 else "")
        if kind == "SPS":
            parts = ([f"Wind gusts up to {mph} mph"] if mph >= 40 else []) + ([hail] if hail else [])
            return " and ".join(parts) or "Gusty winds"
        wind = f"{mph} mph wind gusts"
        parts = [wind, hail] if mph >= 58 else [hail, wind] if mph >= 40 else [hail]
        text = " and ".join(p for p in parts if p) or wind
        return text[0].upper() + text[1:]

    @staticmethod
    def _impact(w: dict) -> str:
        if w.get("impact"):                             # WarnGen's, as issued
            return w["impact"]
        code = WarningCenter.code(w)
        if w["kind"] == "TOR":
            return IMPACTS[code]
        mph, hail = w.get("gust", 0), w.get("hail_in", 0.0)
        hail_txt = next((t for at, t in HAIL_IMPACTS if hail >= at), "")
        wind_txt = next((t for at, t in WIND_IMPACTS if mph >= at), "")
        if w["kind"] == "SPS":
            out = [t for t in (wind_txt, hail_txt) if t]
            return " ".join(out + ["Minor damage to outdoor objects is possible."]) if wind_txt else " ".join(out) or WIND_IMPACTS[-1][1]
        return " ".join(t for t in (hail_txt, wind_txt) if t) or WIND_IMPACTS[-2][1]

    @staticmethod
    def _source(w: dict) -> str:
        if w.get("source"):                             # WarnGen's, as issued
            return w["source"]
        rep = w.get("report")
        if rep and "observed" in w["tags"]:
            who = REPORTERS.get(rep.get("who"), rep.get("who", "Weather spotters"))
            if w["kind"] == "TOR":
                return f"Radar and {who[0].lower() + who[1:]} confirmed tornado" if w.get("radar") else f"{who} confirmed tornado"
            if rep.get("kind") == "hail" and rep.get("hail"):
                return f"{who} reported {hail_name(float(rep['hail']))} hail"
            if rep.get("kind") == "wind" and rep.get("mph"):
                return f"{who} reported {int(rep['mph'])} mph wind gusts"
            return f"{who} reported {rep.get('desc', 'severe weather')}"
        if w["kind"] == "TOR":
            return SOURCES["TORR" if "observed" in w["tags"] else "TOR"]
        return SOURCES[w["kind"]]

    def _text(self, w: dict, proj, start_epoch: float) -> str:
        """The warning as the National Weather Service issues it: UGC and VTEC lines, the office and its local time,
        the counties, the storm's place and motion, HAZARD / SOURCE / IMPACT, the towns, the call to action, the
        LAT...LON polygon, TIME...MOT...LOC and the threat tags."""
        from . import counties as cty
        code, kind = self.code(w), w["kind"]
        new = w.get("action") != "CON"                # else a severe weather statement on it (_statement)
        tv = w["t0"] if new else w["tv"]              # when this version went out
        utc = lambda t: dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=float(start_epoch + t))
        ci = w.get("office_ci")
        wfo, city, st = cty.office(ci) if cty.available() else (None, "", "")
        t0, t1 = utc(tv), utc(w["t1"])
        l0, zone = cty.local(ci, t0) if cty.available() else (t0, "UTC")
        l1, zone1 = cty.local(ci, t1) if cty.available() else (t1, "UTC")
        clock = lambda l: f"{l.hour % 12 or 12}{l.minute:02d} {'AM' if l.hour < 12 else 'PM'}"
        issued = f"{clock(l0)} {zone} {l0:%a %b} {l0.day} {l0.year}"
        office = f"National Weather Service {city} {st}".strip() if city else "National Weather Service"
        cov = [(c, p) for c, p in w.get("counties", ())] if cty.available() else []
        lines = []
        if cov:
            lines.append(cty.ugc([c for c, _ in cov], t1))
        if kind != "SPS":
            lines.append(f"/O.{'NEW' if new else 'CON'}.{cty.icao(wfo)}.{'TO' if kind == 'TOR' else 'SV'}.W."
                         f"{int(w.get('etn', w['id'])) % 10000:04d}.{t0 if new else '000000T0000Z':{'%y%m%dT%H%MZ' if new else ''}}-{t1:%y%m%dT%H%MZ}/")
            lines += [""] if not new else ["", "BULLETIN - EAS ACTIVATION REQUESTED" if code in ("TOR", "TORR", "TORP", "TORE", "SVRD")
                      else "BULLETIN - IMMEDIATE BROADCAST REQUESTED"]
        name = NAMES[kind]
        lines += [name if new else "Severe Weather Statement", office, issued, ""]
        where = self.locate(*(w.get("at") or w["anchor"]), proj, near=True)
        vx, vy = w.get("motion", (0.0, 0.0))
        sp = math.hypot(vx, vy)
        to_deg = math.degrees(math.atan2(vx, vy)) % 360.0
        moving = (f"moving {POINTS[int((to_deg + 22.5) // 45) % 8]} at {int(round(sp * MS_MPH / 5.0) * 5)} mph"
                  if sp * MS_MPH >= 3.0 else "nearly stationary")
        at = f"At {clock(l0)} {zone}, {WHO[code if code in WHO else kind]}{' ' + where if where else ''}, {moving}."
        found = self._impacted(w, proj)
        towns = [n for n, _x, _y in found]
        # when it gets where: the path-cast
        due = arrivals(self._impacted(w, proj, 40), *(w.get("at") or w["anchor"]), vx, vy, (w["t1"] - tv) / 60.0)[:6] if kind != "SPS" else []
        areas = [cty.county_line(c, p) for c, p in cov]
        hazard = w["hazard"][0].upper() + w["hazard"][1:]
        if kind == "SPS":
            lines += [f"...A strong thunderstorm will impact portions of {_county_list(cov) or 'the area'} through {clock(l1)} {zone1}...", "",
                      at, "", f"HAZARD...{hazard}.", "", f"SOURCE...{self._source(w)}.", "", f"IMPACT...{self._impact(w).rstrip('.')}.", ""]
            if towns:
                lines += ["Locations impacted include...", _and_list(towns) + ".", ""]
        else:
            dot, pad = ("* ", "  ") if new else ("", "")
            if new:
                lines += [f"The National Weather Service in {city or 'your area'} has issued a", "", f"* {name} for...",
                          *[f"  {a}..." for a in (areas or ["The warned area"])], "", f"* Until {clock(l1)} {zone1}.", ""]
            else:
                lines += [f"...A {name} remains in effect until {clock(l1)} {zone1} for {_county_list(cov) or 'the warned area'}...".upper(), ""]
            lines += [f"{dot}{at}", ""]
            if code == "TORE":
                lines += [f"{pad}TORNADO EMERGENCY for {towns[0] if towns else 'the warned area'}. This is a PARTICULARLY "
                          "DANGEROUS SITUATION. TAKE COVER NOW!", ""]
            elif code == "TORP":
                lines += [pad + "This is a PARTICULARLY DANGEROUS SITUATION. TAKE COVER NOW!", ""]
            lines += [f"{pad}HAZARD...{hazard}.", "", f"{pad}SOURCE...{self._source(w)}.", "", f"{pad}IMPACT...{self._impact(w).rstrip('.')}.", ""]
            if due:
                what = ("This severe thunderstorm" if kind == "SVR" else "This dangerous storm") if code in ("SVR", "SVRC", "TOR", "SVRD") else "This tornado"
                lines += [f"{dot}{what} will be near...", *[f"{pad}  {n} around {clock(cty.local(ci, utc(tv + round(m / 5.0) * 300.0))[0] if cty.available() else utc(tv + m * 60.0))} {zone}."
                                                               for n, _x, _y, m in due], ""]
                towns = [n for n in towns if n not in {d[0] for d in due}]
            if towns:
                lines += [f"{dot}Locations impacted include..." if not due else pad + ("Other locations impacted by this tornadic thunderstorm include..." if kind == "TOR"
                          else "Other locations in the path of this severe thunderstorm include..."), pad + _and_list(towns) + ".", ""]
        possible = kind == "SVR" and w.get("tor_possible")
        lines += ["PRECAUTIONARY/PREPAREDNESS ACTIONS...", "", *([TOR_POSSIBLE, ""] if possible else []), ACTIONS[code], "", "&&", ""]
        poly = np.asarray(w["poly"], dtype=float)
        la, lo = (np.ravel(v) for v in proj.inv(poly[:, 0], poly[:, 1]))
        pairs = [f"{int(round(a * 100)):04d} {int(round(abs(b) * 100))}" for a, b in zip(la, lo)]
        lines += ["LAT...LON " + "\n      ".join(" ".join(pairs[i:i + 4]) for i in range(0, len(pairs), 4))]
        ax, ay = w.get("at") or w["anchor"]
        ala, alo = (float(np.ravel(v)[0]) for v in proj.inv(np.array([ax]), np.array([ay])))
        lines += [f"TIME...MOT...LOC {t0:%H%M}Z {int(round((to_deg + 180.0) % 360.0)):03d}DEG {int(round(sp * 1.943844))}KT "
                  f"{int(round(ala * 100)):04d} {int(round(abs(alo) * 100))}", ""]
        hail, gust = w.get("hail_in", 0.0), w.get("gust", 0)
        rep = (w.get("report") or {}).get("kind") if "observed" in w["tags"] else None
        if kind == "TOR":
            lines += ["TORNADO..." + ("OBSERVED" if "observed" in w["tags"] else "RADAR INDICATED")]
            if code in ("TORP", "TORE"):
                lines += ["TORNADO DAMAGE THREAT..." + ("CATASTROPHIC" if code == "TORE" else "CONSIDERABLE")]
            lines += [f"MAX HAIL SIZE...{hail:.2f} IN" if hail >= 0.75 else "MAX HAIL SIZE...<.75 IN"]
        elif kind == "SVR":
            if possible:
                lines += ["TORNADO...POSSIBLE"]
            if code != "SVR":
                lines += ["THUNDERSTORM DAMAGE THREAT..." + ("DESTRUCTIVE" if code == "SVRD" else "CONSIDERABLE")]
            lines += [f"HAIL THREAT...{'OBSERVED' if rep == 'hail' else 'RADAR INDICATED'}",
                      f"MAX HAIL SIZE...{hail:.2f} IN" if hail >= 0.75 else "MAX HAIL SIZE...<.75 IN",
                      f"WIND THREAT...{'OBSERVED' if rep == 'wind' else 'RADAR INDICATED'}", f"MAX WIND GUST...{max(gust, 60)} MPH"]
        else:
            lines += [f"MAX WIND GUST...{max(gust, 40)} MPH", f"MAX HAIL SIZE...{hail:.2f} IN"]
        lines += ["", "$$"]
        return "\n".join(lines)

    @staticmethod
    def code(w: dict) -> str:
        if w["kind"] == "TOR":
            return "TORE" if "emergency" in w["tags"] else "TORP" if ("PDS" in w["tags"] or "considerable" in w["tags"]) else \
                "TORR" if "observed" in w["tags"] else "TOR"
        if w["kind"] == "FFW":
            return "FFWE" if "emergency" in w["tags"] else "FFWC" if "considerable" in w["tags"] else "FFW"
        if w["kind"] == "SVR":
            return "SVRD" if "destructive" in w["tags"] else "SVRC" if "considerable" in w["tags"] else "SVR"
        return "SPS"

    # ------------------------------------------------------------ output
    def to_json(self) -> list:
        return [dict(id=w["id"], code=self.code(w), kind=w["kind"], tags=w["tags"], storm=w["storm"],
                     storms=w["storms"], t0=w["t0"],
                     t1=w["t1"], active=w["active"], hazard=w["hazard"], impact=self._impact(w), source=self._source(w),
                     manual=bool(w.get("manual")), event=w.get("event"),
                     poly=[[round(float(x) / 1000, 2), round(float(y) / 1000, 2)] for x, y in w["poly"]])
                for w in self.items]

    def placefile(self, proj, start_epoch: float, speed: float, refresh: int = 15) -> str:
        """GRLevelX placefile: every warning of the run, each shown only while it was valid."""
        now = time.time()
        sim_t = float(getattr(self.sim.engine, "t", 0.0)) if self.sim.engine else 0.0
        palette = colors()
        lines = ["; OARHT: automatic warnings (SPS, SVR, TOR, PDS, tornado emergency)",
                 "Title: OARHT warnings", f"RefreshSeconds: {int(refresh)}", "Threshold: 999"]
        for w in sorted(tuple(self.items), key=lambda w: RANK.get(w.get("kind"), -1)):
            try:
                for v in (*w.get("past", ()), w):             # each version while it was the one in force
                    lines += self._placefile_warning(v, proj, start_epoch, sim_t, speed, now, palette)
            except (ValueError, OverflowError, TypeError, KeyError, IndexError):
                # A bad historical entry must not turn the whole feed into a parser error/HTTP 500.
                lines.append(f"; Skipped invalid warning #{w.get('id', '?')}")
        return "\n".join(lines) + "\n"

    def _placefile_warning(self, w, proj, start_epoch, sim_t, speed, now, palette=COLORS):
        at = lambda e: dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=float(e))
        iso = lambda e: at(e).isoformat(timespec="seconds").replace("+00:00", "Z")
        poly = np.asarray(w["poly"], dtype=float)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
            raise ValueError("invalid warning polygon")
        lat, lon = (np.asarray(a, dtype=float) for a in proj.inv(poly[:, 0], poly[:, 1]))
        if not (np.isfinite(lat).all() and np.isfinite(lon).all() and
                (np.abs(lat) <= 90).all() and (np.abs(lon) <= 180).all()):
            raise ValueError("invalid warning coordinates")
        rate = speed if math.isfinite(speed) and speed > 0 else 1.0
        end = now + max(w["t1"] - sim_t, 0.0) / rate + 5.0 if w["active"] else w["wall1"] or now
        # Fast upgrades can start and end in one wall-clock second. GR placefiles have
        # second-resolution times: round outward and always emit a nonempty interval.
        begin = math.floor(w.get("wallv", w["wall0"]))
        end = max(begin + 1, math.ceil(end))
        timerange = f"TimeRange: {iso(begin)} {iso(end)}"
        code = self.code(w)
        tier = {"SPS": 0, "SVR": 1, "SVRC": 2, "SVRD": 3, "TOR": 1, "TORR": 2, "TORP": 3, "TORE": 4, "FFW": 1, "FFWC": 2, "FFWE": 3}[code]
        color = palette[code if code in palette else "FFW" if w["kind"] == "FFW" else w["kind"]]
        width, casing = (2, 1) if tier == 0 else (3, min(tier, 3))
        if code == "TORE": width = 4
        label = w.get("text") or self._text(w, proj, start_epoch)    # the NWS product (or WarnGen's, as issued), shown on hover
        label = label.replace('"', "'").replace("\r", " ").replace("\n", "\\n")
        pts = [f"{float(a):.4f},{float(b):.4f}" for a, b in zip(lat, lon)] + [f"{float(lat[0]):.4f},{float(lon[0]):.4f}"]
        return [timerange, "Color: 0 0 0", f'Line: {width + 2 * casing}, 0, "{label}"', *pts, "End:",
                f"Color: {color[0]} {color[1]} {color[2]}", f'Line: {width}, 0, "{label}"', *pts, "End:"]
