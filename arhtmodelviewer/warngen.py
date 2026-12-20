"""WarnGen: warnings, statements, watches, outlooks and discussions issued by hand (the page's WarnGen tab).

A draft is the tab's fields (JSON, world km).  preview() turns it into the product's text -- each product its own
template, worded as the National Weather Service's WarnGen and the Storm Prediction Center write them -- with what
the tab shows beside it: the counties and towns the polygon covers, its area, when the storm
reaches each town, the event's identifier, and the problems that would stop it being issued.  issue() puts it
out; followup() continues, extends, re-tags, re-draws or cancels an issued warning as a severe weather / flash flood
statement; every version is kept (history) with its text and polygon.

Where each product lives:

* TOR, SVR, FFW, SPS: in the run's WarningCenter (warnings_auto.py) with ``manual`` set, so the map, the JSON,
  the warnings placefile and the automatic warnings treat them as warnings (the automatic ones leave them alone);
* tornado and severe thunderstorm watches, mesoscale discussions: in the run's Outlook (outlook.py), ``manual`` set;
* flood watches and convective outlooks: here (``products``).

Times are model seconds (the run's clock: a paused run's warnings do not run out, a fast one's run out fast); the
text's clock is the run's date and time.  Every product's text says it is a simulation, not a real NWS product.
"""
from __future__ import annotations

import datetime as dt
import math
import time

import numpy as np

from . import warnings_auto as wa

KM = 1000.0
MPH = 2.23694                     # m/s -> mph
KT = 1.943844
UNOFFICIAL = "...SIMULATED PRODUCT FROM OARHT - NOT AN OFFICIAL NATIONAL WEATHER SERVICE PRODUCT..."

WARNINGS = ("TOR", "SVR", "FFW", "SPS")              # new warnings (and the statement)
FOLLOWUPS = {"SVS": ("TOR", "SVR"), "FFS": ("FFW",)}    # follow-up statement -> the warnings it follows
WATCHES = {"TOA": "TOR", "SVA": "SVR"}               # SPC watches -> outlook.py's kinds
OTHER = ("FFA", "OUTLOOK", "MCD")
PRODUCTS = {"TOR": "Tornado Warning", "SVR": "Severe Thunderstorm Warning", "FFW": "Flash Flood Warning",
            "SPS": "Special Weather Statement", "SVS": "Severe Weather Statement", "FFS": "Flash Flood Statement",
            "TOA": "Tornado Watch", "SVA": "Severe Thunderstorm Watch", "FFA": "Flood Watch",
            "OUTLOOK": "Day 1 Convective Outlook", "MCD": "Mesoscale Discussion"}
# WMO heading and AWIPS product category of each office product
WMO = {"TOR": ("WFUS54", "TOR"), "SVR": ("WUUS54", "SVR"), "FFW": ("WGUS54", "FFW"), "SPS": ("WWUS84", "SPS"),
       "SVS": ("WWUS54", "SVS"), "FFS": ("WGUS74", "FFS"), "FFA": ("WGUS63", "FFA")}
PHEN = {"TOR": "TO", "SVR": "SV", "FFW": "FF"}       # VTEC phenomenon (significance W)
DURATION = {"TOR": (5, 90, 30), "SVR": (5, 120, 45), "FFW": (15, 360, 180), "SPS": (5, 120, 30)}   # min, warn past, default
MAX_POINTS = 20                   # WarnGen's LAT...LON: at most 20 vertices
ACTION_WORDS = {"CON": "remains in effect", "EXT": "is extended", "CAN": "is cancelled", "COR": "is corrected"}

# ---------------------------------------------------------------- tags: what each product may carry
DETECT = ("radar indicated", "observed")
TOR_THREAT = ("base", "considerable", "catastrophic")
SVR_THREAT = ("base", "considerable", "destructive")
FFW_THREAT = ("base", "considerable", "catastrophic")
SVR_LIMITS = {"considerable": (70, 1.75), "destructive": (80, 2.75)}    # mph, in: the least for the tag (either)
RISKS = ("TSTM", "MRGL", "SLGT", "ENH", "MDT", "HIGH")
RISK_WORDS = {"TSTM": "general thunderstorms", "MRGL": "a marginal risk of severe thunderstorms",
              "SLGT": "a slight risk of severe thunderstorms", "ENH": "an enhanced risk of severe thunderstorms",
              "MDT": "a moderate risk of severe thunderstorms", "HIGH": "a high risk of severe thunderstorms"}
RISK_COLORS = {"TSTM": (193, 233, 193), "MRGL": (102, 163, 102), "SLGT": (255, 224, 102), "ENH": (255, 163, 102),
               "MDT": (224, 102, 102), "HIGH": (238, 153, 238)}
# SPC's day 1 conversion: (probability %, category, category with the significant-severe hatching)
RISK_TABLE = {"tor": ((2, "MRGL", "MRGL"), (5, "SLGT", "SLGT"), (10, "ENH", "ENH"), (15, "ENH", "MDT"), (30, "MDT", "HIGH"),
                      (45, "HIGH", "HIGH"), (60, "HIGH", "HIGH")),
              "wind": ((5, "MRGL", "MRGL"), (15, "SLGT", "SLGT"), (30, "ENH", "ENH"), (45, "ENH", "MDT"), (60, "MDT", "HIGH")),
              "hail": ((5, "MRGL", "MRGL"), (15, "SLGT", "SLGT"), (30, "ENH", "ENH"), (45, "ENH", "MDT"), (60, "MDT", "MDT"))}
CONCERNING = {"tor_likely": ("TOR", "Severe potential...Tornado Watch likely"),
              "svr_likely": ("SVR", "Severe potential...Severe Thunderstorm Watch likely"),
              "watch_possible": ("SVR", "Severe potential...Watch possible"),
              "watch_unlikely": ("SVR", "Severe potential...Watch unlikely"),
              "pds": ("PDS_TOR", "Particularly Dangerous Situation...Tornado Watch likely"),
              "rain": ("SVR", "Heavy rainfall")}
WATCH_PROBS = ("tor1", "tor2", "strong1", "viol1", "wind10", "sigwind1", "hail10", "sighail1", "comb6")

FFW_IMPACT = {"base": ("Flooding of small creeks and streams, urban areas, highways, streets and underpasses as well as other "
                       "poor drainage and low-lying areas."),
              "considerable": ("Life threatening flash flooding of creeks and streams, urban areas, highways, streets and "
                               "underpasses."),
              "catastrophic": ("This is a PARTICULARLY DANGEROUS SITUATION. SEEK HIGHER GROUND NOW! Life threatening flash "
                               "flooding. Severe and widespread damage to homes, businesses, and roads is likely, and "
                               "catastrophic flooding is ongoing.")}
FFW_ACTIONS = {"base": "Turn around, don't drown when encountering flooded roads. Most flood deaths occur in vehicles.",
               "considerable": ("Move to higher ground now. Act quickly to protect your life. Turn around, don't drown "
                                "when encountering flooded roads."),
               "catastrophic": ("This is a FLASH FLOOD EMERGENCY. SEEK HIGHER GROUND NOW! This is a dangerous and "
                                "life-threatening situation. Do not attempt to travel unless you are fleeing an area "
                                "subject to flooding or under an evacuation order.")}
TOR_POSSIBLE = "Tornadoes can develop quickly from severe thunderstorms. If you spot a tornado, go at once into a basement or small central room in a sturdy structure."
CAN_REASON = {"TOR": "The tornadic thunderstorm which prompted the warning has weakened. Therefore, the warning has been "
                     "cancelled. However, gusty winds and heavy rain are still possible with this thunderstorm.",
              "SVR": "The severe thunderstorm which prompted the warning has weakened below severe limits, and no longer "
                     "poses an immediate threat to life or property. Therefore, the warning has been cancelled.",
              "FFW": "The heavy rain has ended. Flooding is no longer expected to pose a threat. Please continue to heed "
                     "any road closures."}


class DraftError(ValueError):
    """A draft that cannot be issued: ``problems`` are what the tab lists."""

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def _f(v, default=0.0) -> float:
    try:
        out = float(v)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _and(items) -> str:
    items = [i for i in items if i]
    return (", ".join(items[:-1]) + " and " + items[-1]) if len(items) > 1 else (items[0] if items else "")


def _clock(l: dt.datetime) -> str:
    return f"{l.hour % 12 or 12}{l.minute:02d} {'AM' if l.hour < 12 else 'PM'}"


def _point(deg: float) -> str:
    return wa.POINTS[int((deg % 360.0 + 22.5) // 45) % 8]


def _segments_cross(a, b, c, d) -> bool:
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (o(a, b, c) * o(a, b, d) < 0) and (o(c, d, a) * o(c, d, b) < 0)


def self_intersects(P: np.ndarray) -> bool:
    """Does the closed polygon P cross itself (non-adjacent edges)."""
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_cross(a, b, P[j], P[(j + 1) % n]):
                return True
    return False


def implied_risk(tor: float, wind: float, hail: float, sig: dict) -> str:
    """SPC's day 1 category from the three probabilities (and their significant-severe hatching)."""
    best = 0
    for name, p in (("tor", tor), ("wind", wind), ("hail", hail)):
        for at, plain, hatched in RISK_TABLE[name]:
            if p >= at:
                best = max(best, RISKS.index(hatched if sig.get(name) else plain))
    return RISKS[best]


def normalize_tags(product: str, tags: dict) -> tuple[dict, list]:
    """The tags a product may carry, made consistent: (tags, notes on what was changed).  A Tornado Emergency is
    catastrophic and observed; catastrophic is an emergency; PDS goes with a considerable or catastrophic threat."""
    t = dict(tags or {})
    notes = []
    if product == "TOR":
        t["detect"] = t.get("detect") if t.get("detect") in DETECT else "radar indicated"
        t["threat"] = t.get("threat") if t.get("threat") in TOR_THREAT else "base"
        t["pds"], t["emergency"] = bool(t.get("pds")), bool(t.get("emergency"))
        if t["emergency"] and t["threat"] != "catastrophic":
            t["threat"] = "catastrophic"; notes.append("A Tornado Emergency carries the CATASTROPHIC damage threat")
        if t["threat"] == "catastrophic" and not t["emergency"]:
            t["emergency"] = True; notes.append("A CATASTROPHIC damage threat is a Tornado Emergency")
        if t["emergency"] and t["detect"] != "observed":
            t["detect"] = "observed"; notes.append("A Tornado Emergency needs a confirmed (OBSERVED) tornado")
        if t["emergency"] and not t["pds"]:
            t["pds"] = True
        if t["pds"] and t["threat"] == "base":
            t["threat"] = "considerable"; notes.append("A PDS Tornado Warning carries at least the CONSIDERABLE damage threat")
        return {k: t[k] for k in ("detect", "threat", "pds", "emergency")}, notes
    if product == "SVR":
        t["threat"] = t.get("threat") if t.get("threat") in SVR_THREAT else "base"
        t["tornado_possible"] = bool(t.get("tornado_possible"))
        return {k: t[k] for k in ("threat", "tornado_possible")}, notes
    if product == "FFW":
        t["detect"] = t.get("detect") if t.get("detect") in DETECT else "radar indicated"
        t["threat"] = t.get("threat") if t.get("threat") in FFW_THREAT else "base"
        t["emergency"] = bool(t.get("emergency"))
        if t["emergency"] and t["threat"] != "catastrophic":
            t["threat"] = "catastrophic"; notes.append("A Flash Flood Emergency carries the CATASTROPHIC damage threat")
        if t["threat"] == "catastrophic" and not t["emergency"]:
            t["emergency"] = True; notes.append("A CATASTROPHIC flash flood damage threat is a Flash Flood Emergency")
        return {k: t[k] for k in ("detect", "threat", "emergency")}, notes
    return {}, notes


def tag_list(product: str, tags: dict) -> list:
    """The tags as warnings_auto keeps them (its code(): TOR / TORR / TORP / TORE, SVR / SVRC / SVRD, FFW ...)."""
    if product == "TOR":
        out = [tags["detect"]]
        if tags["threat"] == "considerable":
            out.append("considerable")
        if tags["pds"]:
            out.append("PDS")
        if tags["emergency"]:
            out.append("emergency")
        return out
    if product == "SVR":
        return ([tags["threat"]] if tags["threat"] != "base" else []) + (["tornado possible"] if tags["tornado_possible"] else [])
    if product == "FFW":
        return [tags["detect"]] + ([tags["threat"]] if tags["threat"] != "base" else []) + (["emergency"] if tags["emergency"] else [])
    return []


def tags_from_list(product: str, tags: list) -> dict:
    s = set(tags or [])
    if product == "TOR":
        threat = "catastrophic" if "emergency" in s else "considerable" if ("considerable" in s or "PDS" in s) else "base"
        return dict(detect="observed" if "observed" in s else "radar indicated", threat=threat, pds="PDS" in s, emergency="emergency" in s)
    if product == "SVR":
        return dict(threat="destructive" if "destructive" in s else "considerable" if "considerable" in s else "base",
                    tornado_possible="tornado possible" in s)
    if product == "FFW":
        return dict(detect="observed" if "observed" in s else "radar indicated",
                    threat="catastrophic" if "catastrophic" in s or "emergency" in s else "considerable" if "considerable" in s else "base",
                    emergency="emergency" in s)
    return {}


class WarnGen:
    def __init__(self, sim):
        self.sim = sim
        self.products: list[dict] = []          # flood watches and convective outlooks issued by hand
        self._next = 1

    def reset(self) -> None:
        self.products, self._next = [], 1

    # ---------------------------------------------------------------- the run
    @property
    def wc(self):
        return self.sim.warnings

    def now(self) -> float:
        eng = getattr(self.sim, "engine", None)
        return float(eng.t) if eng is not None else 0.0

    def _utc(self, t: float) -> dt.datetime:
        return dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=self.sim.start_ms / 1000.0 + float(t))

    def _cty(self):
        from . import counties
        return counties if counties.available() else None

    def storms(self) -> list:
        """The storms the warnings follow (their latest look), for the tab's storm picker: km, the way it moves
        (toward, deg) and how fast (mph), its wind, hail and rotation."""
        out = []
        for s in list(self.wc.last_storms or []):
            vx, vy = float(s.get("vx", 0.0)), float(s.get("vy", 0.0))
            x, y = (s["tx"], s["ty"]) if s.get("tornado") else (s["x"], s["y"])
            out.append(dict(storm=s["storm"], x=round(float(x) / KM, 2), y=round(float(y) / KM, 2),
                            dir=round(math.degrees(math.atan2(vx, vy)) % 360.0), mph=round(math.hypot(vx, vy) * MPH),
                            gust=int(round(float(s.get("wind", 0.0)) * MPH / 5.0) * 5), hail=round(float(s.get("hail", 0.0)), 2),
                            tornado=bool(s.get("tornado")), vrot_kt=round(float(s.get("vrot", 0.0)) * KT),
                            observed=bool(s.get("observed"))))
        return out

    # ---------------------------------------------------------------- the draft
    def _draft(self, d: dict) -> dict:
        """The tab's fields with their defaults, in metres and model seconds."""
        product = str(d.get("product") or "TOR").upper()
        if product not in PRODUCTS:
            raise DraftError([f"Unknown product {product!r}"])
        q = dict(d)
        q["product"] = product
        poly = d.get("poly") or []
        try:
            q["P"] = np.array([[float(a) * KM, float(b) * KM] for a, b in poly], dtype=float).reshape(-1, 2)
        except (TypeError, ValueError):
            q["P"] = np.zeros((0, 2))
        st = d.get("storm") or {}
        q["sx"] = _f(st.get("x"), math.nan) * KM if st.get("x") is not None else None
        q["sy"] = _f(st.get("y"), math.nan) * KM if st.get("y") is not None else None
        q["sdir"] = _f(st.get("dir"), 0.0) % 360.0
        q["smph"] = max(_f(st.get("mph"), 0.0), 0.0)
        now = self.now()
        q["t0"] = now + _f(d.get("issue_offset_min"), 0.0) * 60.0
        base = DURATION.get(product, (5, 720, 60))
        if product in WATCHES or product == "FFA":
            minutes = _f(d.get("minutes"), 360.0)
        elif product == "OUTLOOK":
            minutes = _f(d.get("minutes"), 720.0)
        elif product == "MCD":
            minutes = _f(d.get("minutes"), 90.0)
        else:
            minutes = _f(d.get("minutes"), base[2])
        q["minutes"] = minutes
        q["t1"] = _f(d.get("expire_t"), math.nan) if d.get("expire_t") not in (None, "") else q["t0"] + minutes * 60.0
        q["tags"], q["tag_notes"] = normalize_tags(product, d.get("tags") or {})
        q["wind"] = max(_f(d.get("wind_mph"), 0.0), 0.0)
        q["hail"] = max(_f(d.get("hail_in"), 0.0), 0.0)
        return q

    def _office(self, P: np.ndarray, anchor) -> dict:
        """The office that warns for the area (the county under the storm, else the most covered): its id, ICAO,
        city and state, and the county index whose time zone the text keeps."""
        cty, cm = self._cty(), self.wc.county_map()
        ci = None
        if cty and cm is not None and len(P) >= 3:
            try:
                ci = cm.at(float(anchor[0]), float(anchor[1])) if anchor is not None else None
                if ci is None:
                    cov = cm.covered(P)
                    ci = cov[0][0] if cov else None
            except Exception:                       # noqa: BLE001 -- the national centre's wording, no office
                ci = None
        wfo, city, st = cty.office(ci) if cty and ci is not None else (None, "", "")
        return dict(ci=ci, wfo=wfo or "XXX", icao=cty.icao(wfo) if cty else "KXXX", city=city, st=st)

    def _local(self, ci, t: float):
        cty = self._cty()
        u = self._utc(t)
        return cty.local(ci, u) if cty else (u, "UTC")

    def _areas(self, P: np.ndarray) -> list:
        """[(county, portion)] the polygon covers, most covered first."""
        cm = self.wc.county_map()
        if cm is None or len(P) < 3:
            return []
        try:
            return [(int(c), p) for c, _share, p in cm.covered(P)]
        except Exception:                           # noqa: BLE001
            return []

    def _towns(self, P: np.ndarray, most: int = 12) -> list:
        """[(name, x, y, pop)] of the towns inside, biggest first."""
        if len(P) < 3:
            return []
        X, Y, pop, names = self.wc._places(self.sim.proj)
        if not len(X):
            return []
        box = (X >= P[:, 0].min()) & (X <= P[:, 0].max()) & (Y >= P[:, 1].min()) & (Y <= P[:, 1].max())
        k = np.flatnonzero(box)
        k = k[wa._inside_many(P, X[k], Y[k])]
        k = k[np.argsort(-pop[k])][:most]
        return [(names[i], float(X[i]), float(Y[i]), int(pop[i])) for i in k]

    def _arrivals(self, q: dict, towns: list) -> list:
        """When the storm (moving as the draft says) reaches each town inside: [(name, x, y, minutes from issue)] in
        order, only those it reaches within the product's time and passes within ~8 km of."""
        if q["sx"] is None or q["smph"] < 3.0:
            return []
        sp = q["smph"] / MPH
        ux, uy = math.sin(math.radians(q["sdir"])), math.cos(math.radians(q["sdir"]))
        out = []
        for name, x, y, _ in towns:
            along = (x - q["sx"]) * ux + (y - q["sy"]) * uy
            across = abs(-(x - q["sx"]) * uy + (y - q["sy"]) * ux)
            mins = along / sp / 60.0
            if 0.0 <= mins <= (q["t1"] - q["t0"]) / 60.0 + 1.0 and across <= 8000.0:
                out.append((name, x, y, mins))
        return sorted(out, key=lambda a: a[3])

    # ---------------------------------------------------------------- checks
    def problems(self, q: dict, follow=None) -> tuple[list, list]:
        """(errors that stop it being issued, warnings to confirm)."""
        err, warn = [], list(q["tag_notes"])
        product, P = q["product"], q["P"]
        need_poly = not (product in FOLLOWUPS and (q.get("action") or "CON") in ("CAN", "EXT"))
        if need_poly:
            if len(P) < 3:
                err.append("Draw a polygon of at least three points on the map")
            elif self_intersects(P):
                err.append("The polygon's edges cross each other")
            elif abs(wa._area(P)) < 1.0e6:
                err.append("The polygon has (almost) no area")
            if product in WARNINGS + tuple(FOLLOWUPS) and len(P) > MAX_POINTS:
                err.append(f"A warning's polygon has at most {MAX_POINTS} vertices (it has {len(P)})")
        if not math.isfinite(q["t1"]) or q["t1"] <= q["t0"]:
            err.append("The expiration time must come after the issue time")
        elif q["t1"] <= self.now():
            err.append("The expiration time has already passed")
        dur = (q["t1"] - q["t0"]) / 60.0 if math.isfinite(q["t1"]) else 0.0
        if product in DURATION:
            lo, hi, _ = DURATION[product]
            if dur < lo:
                err.append(f"A {PRODUCTS[product]} lasts at least {lo} minutes")
            elif dur > hi:
                warn.append(f"{PRODUCTS[product]}s are rarely longer than {hi} minutes")
        if abs(q["t0"] - self.now()) > 3600.0:
            err.append("The issue time can be at most an hour from the simulation's clock")
        if product == "SVR":
            th = q["tags"]["threat"]
            if q["wind"] < 58 and q["hail"] < 1.0:
                warn.append("Below severe criteria (58 mph wind or 1 inch hail): a Special Weather Statement may fit better")
            if th in SVR_LIMITS:
                mph, inch = SVR_LIMITS[th]
                if q["wind"] < mph and q["hail"] < inch:
                    err.append(f"The {th.upper()} damage threat needs {mph}+ mph wind or {inch}+ inch hail")
        if product == "SPS" and (q["wind"] >= 58 or q["hail"] >= 1.0):
            warn.append("Severe criteria are met: a Severe Thunderstorm Warning may fit better")
        if product in ("TOR", "SVR", "SPS") and q["sx"] is None:
            warn.append("No storm location: the text will not say where the storm is or how it moves")
        if product in ("TOR", "SVR", "SPS", "FFW") and need_poly and q["sx"] is not None and len(P) >= 3 \
                and not wa._inside(P, q["sx"], q["sy"]):
            warn.append("The storm is outside the polygon")
        if product in WATCHES:
            probs = q.get("probs") or {}
            for k in WATCH_PROBS:
                v = probs.get(k)
                if v is not None and not 0 <= _f(v, -1) <= 100:
                    err.append(f"Watch probability {k} must be 0-100%")
            if not 1.0 <= dur / 60.0 <= 12.0:
                err.append("A watch lasts 1 to 12 hours")
        if product == "FFA" and not 1.0 <= dur / 60.0 <= 72.0:
            err.append("A flood watch lasts 1 to 72 hours")
        if product == "OUTLOOK":
            o = q.get("outlook") or {}
            risk = str(o.get("risk") or "SLGT").upper()
            if risk not in RISKS:
                err.append("Pick the outlook's category")
            else:
                got = implied_risk(_f(o.get("tor")), _f(o.get("wind")), _f(o.get("hail")), o.get("sig") or {})
                if risk != "TSTM" and RISKS.index(got) != RISKS.index(risk):
                    warn.append(f"The probabilities make this a {got} risk by SPC's conversion, not {risk}")
        if product == "MCD":
            wp = q.get("mcd", {}).get("wp")
            if wp is not None and not 5 <= _f(wp, -1) <= 95:
                err.append("The probability of watch issuance is 5-95%")
        if follow is not None:
            w = follow
            act = q.get("action") or "CON"
            if not w["active"]:
                err.append("That warning is no longer in effect")
            if act == "EXT" and math.isfinite(q["t1"]) and q["t1"] <= w["t1"]:
                err.append("An extension must end later than the warning does now")
            if act == "CON" and len(P) >= 3 and P is not w["poly"] and not np.array_equal(P, np.asarray(w["poly"], dtype=float)):
                old = np.asarray(w["poly"], dtype=float)
                outside = sum(not wa._inside(old, float(x), float(y)) and wa._edge_dist(old, float(x), float(y)) > 1500.0 for x, y in P)
                if outside:
                    warn.append("The new polygon reaches outside the warning's area: a follow-up may only shrink it")
        return err, warn

    # ---------------------------------------------------------------- text pieces
    def _header(self, product: str, off: dict, l0: dt.datetime, zone: str, u0: dt.datetime) -> list:
        wmo, pil = WMO.get(product, ("NOUS41", product))
        return [UNOFFICIAL, "", f"{wmo} {off['icao']} {u0:%d%H%M}", f"{pil}{off['wfo']}", ""]

    @staticmethod
    def _org(q: dict, off: dict) -> str:
        if (q.get("org") or "").strip():
            return q["org"].strip()
        return f"National Weather Service {off['city']} {off['st']}".strip() if off["city"] else "National Weather Service"

    @staticmethod
    def _issued(l: dt.datetime, zone: str) -> str:
        return f"{_clock(l)} {zone} {l:%a %b} {l.day} {l.year}"

    def _latlon(self, P: np.ndarray) -> str:
        la, lo = (np.ravel(v) for v in self.sim.proj.inv(P[:, 0], P[:, 1]))
        pairs = [f"{int(round(a * 100)):04d} {int(round(abs(b) * 100))}" for a, b in zip(la, lo)]
        return "LAT...LON " + "\n      ".join(" ".join(pairs[i:i + 4]) for i in range(0, len(pairs), 4))

    def _motion_words(self, q: dict) -> str:
        return (f"moving {_point(q['sdir'])} at {int(round(q['smph'] / 5.0) * 5)} mph" if q["smph"] >= 3.0 else "nearly stationary")

    def _where(self, q: dict) -> str:
        if (q.get("loc_text") or "").strip():
            return q["loc_text"].strip()
        if q["sx"] is None:
            return ""
        return self.wc.locate(q["sx"], q["sy"], self.sim.proj)

    def _tml(self, q: dict, u0: dt.datetime) -> str:
        if q["sx"] is None:
            return ""
        la, lo = (float(np.ravel(v)[0]) for v in self.sim.proj.inv(np.array([q["sx"]]), np.array([q["sy"]])))
        frm = (q["sdir"] + 180.0) % 360.0
        return f"TIME...MOT...LOC {u0:%H%M}Z {int(round(frm)):03d}DEG {int(round(q['smph'] / MPH * KT))}KT {int(round(la * 100)):04d} {int(round(abs(lo) * 100))}"

    def auto_fields(self, q: dict) -> dict:
        """The fields WarnGen fills in itself (the tab shows them as the defaults, any of them can be typed over)."""
        product, tags = q["product"], q["tags"]
        base = product if product in WARNINGS else (q.get("follow_kind") or "TOR")
        s = dict(wind=q["wind"] / MPH, hail=q["hail"])
        code = self._code(base, tags)
        out = {}
        if base in ("TOR", "SVR", "SPS"):
            out["hazard"] = wa.WarningCenter._hazard(base, s, tag_list(base, tags) if base != "SPS" else [])
            if base == "TOR":
                out["source"] = "Radar confirmed tornado" if tags.get("detect") == "observed" else "Radar indicated rotation"
                if code in ("TORP", "TORE") and tags.get("detect") == "observed":
                    out["source"] = "Weather spotters confirmed tornado"
            else:
                out["source"] = "Radar indicated"
            w = dict(kind=base, tags=tag_list(base, tags) if base != "SPS" else [], gust=int(q["wind"]), hail_in=q["hail"])
            out["impact"] = wa.WarningCenter._impact(w)
            out["actions"] = wa.ACTIONS[code] + (" " + TOR_POSSIBLE if base == "SVR" and tags.get("tornado_possible") else "")
        elif base == "FFW":
            out["hazard"] = "Life threatening flash flooding. Thunderstorms producing flash flooding" if tags["threat"] != "base" \
                else "Flash flooding caused by thunderstorms"
            out["source"] = "Emergency management reported flash flooding" if tags["detect"] == "observed" else "Radar indicated"
            out["impact"] = FFW_IMPACT[tags["threat"]]
            out["actions"] = FFW_ACTIONS[tags["threat"]]
        out["loc"] = self.wc.locate(q["sx"], q["sy"], self.sim.proj) if q["sx"] is not None else ""
        return out

    @staticmethod
    def _code(kind: str, tags: dict) -> str:
        return wa.WarningCenter.code(dict(kind=kind, tags=tag_list(kind, tags)))

    def _field(self, q: dict, auto: dict, key: str) -> str:
        v = (q.get(key) or "").strip()
        return v if v else auto.get(key, "")

    # ---------------------------------------------------------------- the templates
    def _warning_text(self, q: dict, off: dict, eid: dict) -> str:
        """TOR / SVR / FFW: a new warning, as WarnGen's impact-based template words it."""
        product, tags, P = q["product"], q["tags"], q["P"]
        auto = self.auto_fields(q)
        code = self._code(product, tags)
        cty = self._cty()
        u0, u1 = self._utc(q["t0"]), self._utc(q["t1"])
        l0, zone = self._local(off["ci"], q["t0"])
        l1, zone1 = self._local(off["ci"], q["t1"])
        areas = self._areas(P)
        towns = self._towns(P)
        L = self._header(product, off, l0, zone, u0)
        if areas and cty:
            L.append(cty.ugc([c for c, _ in areas], u1))
        L.append(f"/O.NEW.{off['icao']}.{PHEN[product]}.W.{eid['etn']:04d}.{u0:%y%m%dT%H%MZ}-{u1:%y%m%dT%H%MZ}/")
        if product == "FFW":
            L.append("/00000.0.ER.000000T0000Z.000000T0000Z.000000T0000Z.OO/")
        eas = product == "TOR" or code in ("SVRD",) or (product == "FFW" and tags["threat"] != "base")
        L += ["", "BULLETIN - EAS ACTIVATION REQUESTED" if eas else "BULLETIN - IMMEDIATE BROADCAST REQUESTED",
              PRODUCTS[product], self._org(q, off), self._issued(l0, zone), ""]
        head = (q.get("headline") or "").strip()
        if not head and product == "TOR" and tags["emergency"]:
            head = f"...TORNADO EMERGENCY FOR {(towns[0][0] if towns else 'THE WARNED AREA').upper()}..."
        if not head and product == "FFW" and tags["emergency"]:
            head = f"...FLASH FLOOD EMERGENCY FOR {(towns[0][0] if towns else 'THE WARNED AREA').upper()}..."
        if head:
            L += [head, ""]
        place = self._field(q, auto, "counties_text")
        county_lines = [l.strip() for l in place.splitlines() if l.strip()] if place else \
            [cty.county_line(c, p) for c, p in areas] if cty else []
        L += [f"The {self._org(q, off)} has issued a" if (q.get("org") or "").strip() else
              f"The National Weather Service in {off['city'] or 'your area'} has issued a", "",
              f"* {PRODUCTS[product]} for...", *[f"  {a}..." for a in (county_lines or ["The warned area"])], "",
              f"* Until {_clock(l1)} {zone1}.", ""]
        where = self._where(q)
        if product == "FFW":
            rain = q.get("rain") or {}
            fell, more = _f(rain.get("fallen")), _f(rain.get("more"))
            at = (f"At {_clock(l0)} {zone}, " + ("local law enforcement reported flash flooding" if tags["detect"] == "observed"
                                                  else "Doppler radar indicated thunderstorms producing heavy rain")
                  + (f" {where}" if where else " across the warned area") + "."
                  + (f" Up to {fell:g} inches of rain have fallen." if fell > 0 else "")
                  + (f" Additional rainfall amounts of up to {more:g} inches are possible in the warned area." if more > 0 else "")
                  + " Flash flooding is ongoing or expected to begin shortly.")
            L += [f"* {at}", ""]
        else:
            who = wa.WHO[code if code in wa.WHO else product]
            L += [f"* At {_clock(l0)} {zone}, {who}{' ' + where if where else ''}, {self._motion_words(q)}.", ""]
        if product == "TOR" and tags["emergency"]:
            L += [f"  TORNADO EMERGENCY for {towns[0][0] if towns else 'the warned area'}. This is a PARTICULARLY DANGEROUS "
                  "SITUATION. TAKE COVER NOW!", ""]
        elif product == "TOR" and tags["pds"]:
            L += ["  This is a PARTICULARLY DANGEROUS SITUATION. TAKE COVER NOW!", ""]
        elif product == "FFW" and tags["emergency"]:
            L += [f"  This is a FLASH FLOOD EMERGENCY for {towns[0][0] if towns else 'the warned area'}. This is a "
                  "PARTICULARLY DANGEROUS SITUATION. SEEK HIGHER GROUND NOW!", ""]
        L += [f"  HAZARD...{self._field(q, auto, 'hazard').rstrip('.')}.", "", f"  SOURCE...{self._field(q, auto, 'source').rstrip('.')}.", "",
              f"  IMPACT...{self._field(q, auto, 'impact').rstrip('.')}.", ""]
        arrivals = self._arrivals(q, towns) if product != "FFW" else []
        cities = self._field(q, {"cities_text": _and([t[0] for t in towns[:8]])}, "cities_text")
        if arrivals and product in ("TOR", "SVR"):
            what = "This dangerous storm" if product == "SVR" else "The tornado" if tags["detect"] == "observed" else "This tornadic storm"
            L += [f"* {what} will be near...", *[f"  {n} around {_clock(self._local(off['ci'], q['t0'] + m * 60.0)[0])} {zone}."
                                                   for n, _x, _y, m in arrivals[:6]], ""]
            rest = [t[0] for t in towns if t[0] not in {a[0] for a in arrivals[:6]}][:8]
            if rest:
                L += ["  Other locations impacted by this tornadic thunderstorm include..." if product == "TOR"
                      else "  Other locations in the path of this severe thunderstorm include...", "  " + _and(rest) + ".", ""]
        elif cities:
            L += ["* Some locations that will experience flash flooding include..." if product == "FFW"
                  else "* Locations impacted include...", f"  {cities.rstrip('.')}.", ""]
        if (q.get("info") or "").strip():
            L += [q["info"].strip(), ""]
        L += ["PRECAUTIONARY/PREPAREDNESS ACTIONS...", "", self._field(q, auto, "actions"), "", "&&", "", self._latlon(P)]
        if product != "FFW":
            tml = self._tml(q, u0)
            if tml:
                L.append(tml)
        L.append("")
        if product == "TOR":
            L += ["TORNADO..." + tags["detect"].upper()]
            if tags["threat"] != "base":
                L += ["TORNADO DAMAGE THREAT..." + tags["threat"].upper()]
            L += [f"MAX HAIL SIZE...{q['hail']:.2f} IN" if q["hail"] >= 0.75 else "MAX HAIL SIZE...<.75 IN"]
        elif product == "SVR":
            if tags["tornado_possible"]:
                L += ["TORNADO...POSSIBLE"]
            if tags["threat"] != "base":
                L += ["THUNDERSTORM DAMAGE THREAT..." + tags["threat"].upper()]
            L += ["HAIL THREAT...RADAR INDICATED", f"MAX HAIL SIZE...{q['hail']:.2f} IN" if q["hail"] >= 0.75 else "MAX HAIL SIZE...<.75 IN",
                  "WIND THREAT...RADAR INDICATED", f"MAX WIND GUST...{int(q['wind'])} MPH"]
        else:
            L += ["FLASH FLOOD..." + tags["detect"].upper()]
            if tags["threat"] != "base":
                L += ["FLASH FLOOD DAMAGE THREAT..." + tags["threat"].upper()]
        L += ["", "$$", "", UNOFFICIAL]
        return "\n".join(L)

    def _sps_text(self, q: dict, off: dict, eid: dict) -> str:
        P = q["P"]
        auto = self.auto_fields(q)
        cty = self._cty()
        u0, u1 = self._utc(q["t0"]), self._utc(q["t1"])
        l0, zone = self._local(off["ci"], q["t0"])
        l1, zone1 = self._local(off["ci"], q["t1"])
        areas = self._areas(P)
        towns = self._towns(P)
        L = self._header("SPS", off, l0, zone, u0)
        if areas and cty:
            L.append(cty.ugc([c for c, _ in areas], u1))
        L += ["", PRODUCTS["SPS"], self._org(q, off), self._issued(l0, zone), ""]
        place = self._field(q, auto, "counties_text")
        if not place and cty:
            heads = [(p.lower() + " " if p else "") + cty.county_line(c).split(" in ")[0] for c, p in areas]
            place = _and(heads) or "the area"
        head = (q.get("headline") or "").strip() or \
            f"...A strong thunderstorm will impact portions of {place or 'the area'} through {_clock(l1)} {zone1}..."
        where = self._where(q)
        L += [head, "", f"At {_clock(l0)} {zone}, {wa.WHO['SPS']}{' ' + where if where else ''}, {self._motion_words(q)}.", "",
              f"HAZARD...{self._field(q, auto, 'hazard').rstrip('.')}.", "", f"SOURCE...{self._field(q, auto, 'source').rstrip('.')}.", "",
              f"IMPACT...{self._field(q, auto, 'impact').rstrip('.')}.", ""]
        cities = self._field(q, {"cities_text": _and([t[0] for t in towns[:8]])}, "cities_text")
        if cities:
            L += ["Locations impacted include...", f"{cities.rstrip('.')}.", ""]
        if (q.get("info") or "").strip():
            L += [q["info"].strip(), ""]
        L += ["PRECAUTIONARY/PREPAREDNESS ACTIONS...", "", self._field(q, auto, "actions"), "", "&&", "", self._latlon(P)]
        tml = self._tml(q, u0)
        if tml:
            L.append(tml)
        L += ["", f"MAX HAIL SIZE...{q['hail']:.2f} IN", f"MAX WIND GUST...{int(q['wind'])} MPH", "", "$$", "", UNOFFICIAL]
        return "\n".join(L)

    def _statement_text(self, q: dict, w: dict) -> str:
        """SVS / FFS: a follow-up on an issued warning -- continued (CON, the area and tags as now drawn), extended (EXT)
        or cancelled (CAN)."""
        product, kind, act = q["product"], w["kind"], q.get("action") or "CON"
        off = w["office"]
        cty = self._cty()
        t_now = q["t0"]
        t1 = q["t1"] if act == "EXT" else w["t1"]
        P = q["P"] if act == "CON" and len(q["P"]) >= 3 else np.asarray(w["poly"], dtype=float)
        tags = q["tags"] if act != "CAN" else tags_from_list(kind, w["tags"])
        u_now, u0, u1 = self._utc(t_now), self._utc(w["t0"]), self._utc(t1)
        l_now, zone = self._local(off["ci"], t_now)
        l1, zone1 = self._local(off["ci"], t1)
        areas = self._areas(P)
        towns = self._towns(P)
        name = PRODUCTS[kind]
        L = self._header(product, off, l_now, zone, u_now)
        if areas and cty:
            L.append(cty.ugc([c for c, _ in areas], u1))
        L.append(f"/O.{act}.{off['icao']}.{PHEN[kind]}.W.{w['etn']:04d}.000000T0000Z-{u1:%y%m%dT%H%MZ}/")
        if kind == "FFW":
            L.append("/00000.0.ER.000000T0000Z.000000T0000Z.000000T0000Z.OO/")
        L += ["", PRODUCTS[product], self._org(q, off) if (q.get("org") or "").strip() else w.get("org", self._org(q, off)),
              self._issued(l_now, zone), ""]
        heads = [(p.lower() + " " if p else "") + cty.county_line(c).split(" in ")[0] for c, p in areas] if cty else []
        where_cty = (q.get("counties_text") or "").strip() or _and(heads) or "the warned area"
        head = (q.get("headline") or "").strip()
        if act == "CAN":
            L += [head or f"...THE {name.upper()} FOR {where_cty.upper()} IS CANCELLED...", "",
                  (q.get("info") or "").strip() or CAN_REASON[kind], "", "&&", "", self._latlon(P), "", "$$", "", UNOFFICIAL]
            return "\n".join(L)
        word = "NOW IN EFFECT UNTIL" if act == "EXT" else "REMAINS IN EFFECT UNTIL"
        L += [head or f"...A {name.upper()} {word} {_clock(l1)} {zone1} FOR {where_cty.upper()}...", ""]
        if kind == "TOR" and tags.get("emergency"):
            L += [f"...TORNADO EMERGENCY FOR {(towns[0][0] if towns else 'THE WARNED AREA').upper()}...", ""]
        elif kind == "FFW" and tags.get("emergency"):
            L += [f"...FLASH FLOOD EMERGENCY FOR {(towns[0][0] if towns else 'THE WARNED AREA').upper()}...", ""]
        qq = dict(q, product=kind, tags=tags, P=P, t1=t1)
        auto = self.auto_fields(qq)
        where = self._where(qq)
        code = self._code(kind, tags)
        if kind == "FFW":
            L += [f"At {_clock(l_now)} {zone}, " + ("flash flooding was reported" if tags["detect"] == "observed"
                                                     else "Doppler radar indicated heavy rain") + (f" {where}" if where else " across the warned area") + ".", ""]
        else:
            L += [f"At {_clock(l_now)} {zone}, {wa.WHO[code if code in wa.WHO else kind]}{' ' + where if where else ''}, "
                  f"{self._motion_words(qq)}.", ""]
        L += [f"HAZARD...{self._field(q, auto, 'hazard').rstrip('.')}.", "", f"SOURCE...{self._field(q, auto, 'source').rstrip('.')}.", "",
              f"IMPACT...{self._field(q, auto, 'impact').rstrip('.')}.", ""]
        cities = self._field(q, {"cities_text": _and([t[0] for t in towns[:8]])}, "cities_text")
        if cities:
            L += ["Locations impacted include...", f"{cities.rstrip('.')}.", ""]
        if (q.get("info") or "").strip():
            L += [q["info"].strip(), ""]
        L += ["PRECAUTIONARY/PREPAREDNESS ACTIONS...", "", self._field(q, auto, "actions"), "", "&&", "", self._latlon(P)]
        if kind != "FFW":
            tml = self._tml(qq, u_now)
            if tml:
                L.append(tml)
        L.append("")
        if kind == "TOR":
            L += ["TORNADO..." + tags["detect"].upper()] + (["TORNADO DAMAGE THREAT..." + tags["threat"].upper()] if tags["threat"] != "base" else [])
            L += [f"MAX HAIL SIZE...{q['hail']:.2f} IN" if q["hail"] >= 0.75 else "MAX HAIL SIZE...<.75 IN"]
        elif kind == "SVR":
            L += (["TORNADO...POSSIBLE"] if tags.get("tornado_possible") else []) + \
                 (["THUNDERSTORM DAMAGE THREAT..." + tags["threat"].upper()] if tags["threat"] != "base" else []) + \
                 [f"MAX HAIL SIZE...{q['hail']:.2f} IN" if q["hail"] >= 0.75 else "MAX HAIL SIZE...<.75 IN", f"MAX WIND GUST...{int(q['wind'])} MPH"]
        else:
            L += ["FLASH FLOOD..." + tags["detect"].upper()] + (["FLASH FLOOD DAMAGE THREAT..." + tags["threat"].upper()] if tags["threat"] != "base" else [])
        L += ["", "$$", "", UNOFFICIAL]
        return "\n".join(L)

    def _flood_watch_text(self, q: dict, off: dict, eid: dict) -> str:
        P = q["P"]
        cty = self._cty()
        u0, u1 = self._utc(q["t0"]), self._utc(q["t1"])
        l0, zone = self._local(off["ci"], q["t0"])
        l1, zone1 = self._local(off["ci"], q["t1"])
        areas = self._areas(P)
        towns = self._towns(P)
        names = [cty.county_line(c).split(" in ")[0] for c, _ in areas] if cty else []
        L = self._header("FFA", off, l0, zone, u0)
        if areas and cty:
            L.append(cty.ugc([c for c, _ in areas], u1))
        L += [f"/O.NEW.{off['icao']}.FF.A.{eid['etn']:04d}.{u0:%y%m%dT%H%MZ}-{u1:%y%m%dT%H%MZ}/",
              "/00000.0.ER.000000T0000Z.000000T0000Z.000000T0000Z.OO/", "", PRODUCTS["FFA"], self._org(q, off), self._issued(l0, zone), ""]
        L += [(q.get("headline") or "").strip() or f"...FLOOD WATCH IN EFFECT UNTIL {_clock(l1)} {zone1} {l1:%A}...".upper(), ""]
        where = (q.get("counties_text") or "").strip() or (f"Portions of {_and(names)}" if names else "Portions of the area")
        L += ["* WHAT..." + ((q.get("hazard") or "").strip() or "Flash flooding caused by excessive rainfall is possible") + ".", "",
              f"* WHERE...{where.rstrip('.')}.", "",
              f"* WHEN...Until {_clock(l1)} {zone1} {l1:%A}.", "",
              "* IMPACTS..." + ((q.get("impact") or "").strip() or "Excessive runoff may result in flooding of rivers, creeks, streams, and "
                                "other low-lying and flood-prone locations. Creeks and streams may rise out of their banks").rstrip(".") + ".", ""]
        if (q.get("info") or "").strip():
            L += ["* ADDITIONAL DETAILS..." + q["info"].strip(), ""]
        if towns:
            L += ["Including the cities of " + _and([t[0] for t in towns[:10]]) + ".", ""]
        L += ["PRECAUTIONARY/PREPAREDNESS ACTIONS...", "",
              (q.get("actions") or "").strip() or ("You should monitor later forecasts and be alert for possible Flash Flood Warnings. "
                                                   "Those living in areas prone to flooding should be prepared to take action should flooding develop."),
              "", "&&", "", "$$", "", UNOFFICIAL]
        return "\n".join(L)

    def _outlook_text(self, q: dict, eid: dict) -> str:
        o = q.get("outlook") or {}
        P = q["P"]
        risk = str(o.get("risk") or "SLGT").upper()
        u0, u1 = self._utc(q["t0"]), self._utc(q["t1"])
        c = P.mean(axis=0)
        ol = self.sim.outlook
        _, l0, zn = ol._clock(q["t0"], float(c[0]), float(c[1]))
        states, towns = ol._places(P, 6)
        area = (q.get("counties_text") or "").strip() or (_and(states) if states else "the outlook area")
        sig = o.get("sig") or {}
        L = [UNOFFICIAL, "", "ACUS01 KWNS " + u0.strftime("%d%H%M"), "SWODY1", "", PRODUCTS["OUTLOOK"],
             "NWS Storm Prediction Center Norman OK", f"{ol._stamp(l0)} {zn} {l0.strftime('%a %b %d %Y')}", "",
             f"Valid {u0:%d%H%MZ} - {u1:%d%H%MZ}", ""]
        head = (q.get("headline") or "").strip() or (
            f"...THERE IS {RISK_WORDS[risk].upper()} ACROSS {area.upper()}..." if risk != "TSTM"
            else f"...NO SEVERE THUNDERSTORM AREAS FORECAST... GENERAL THUNDERSTORMS ARE EXPECTED ACROSS {area.upper()}...")
        L += [head, "", "...SUMMARY...", (q.get("hazard") or "").strip() or (
            "Severe thunderstorms capable of " + _and([w for w, p in (("tornadoes", _f(o.get("tor"))), ("damaging winds", _f(o.get("wind"))),
                                                                    ("large hail", _f(o.get("hail")))) if p >= 5]) + f" are expected across {area}."
            if risk != "TSTM" else f"Thunderstorms are expected across {area}, but severe storms are not anticipated."), ""]
        if (q.get("info") or "").strip():
            L += ["...DISCUSSION...", q["info"].strip(), ""]
        if towns:
            L += ["Including " + _and(towns[:6]) + ".", ""]
        L += [f"..Forecaster.. {l0:%m/%d/%Y}", "", "PROBABILISTIC OUTLOOK POINTS DAY 1", ""]
        for name, key in (("TORNADO", "tor"), ("WIND", "wind"), ("HAIL", "hail")):
            p = _f(o.get(key))
            L += [f"... {name} ...   {p:.0f}%" + ("   SIGN (significant severe)" if sig.get(key) else "")]
        L += ["", f"... CATEGORICAL ...   {risk}", "", ol._latlon(P), "", "$$", "", UNOFFICIAL]
        return "\n".join(L)

    def _mcd_text(self, q: dict, m: dict) -> str:
        ol = self.sim.outlook
        P = q["P"]
        c = P.mean(axis=0)
        utc0, l0, zn = ol._clock(q["t0"], float(c[0]), float(c[1]))
        utc1 = utc0 + dt.timedelta(seconds=q["t1"] - q["t0"])
        states, towns = ol._places(P)
        mc = q.get("mcd") or {}
        concern = CONCERNING.get(mc.get("concerning") or "tor_likely", CONCERNING["tor_likely"])[1]
        area = (q.get("counties_text") or "").strip() or (_and(towns[:4]) if towns else _and(states) or "the discussion area")
        L = [UNOFFICIAL, "", f"Mesoscale Discussion {m['id']:04d}", "NWS Storm Prediction Center Norman OK",
             f"{ol._stamp(l0)} {zn} {l0.strftime('%a %b %d %Y')}", "", f"Areas affected...{area}", "", f"Concerning...{concern}", "",
             f"Valid {utc0:%d%H%MZ} - {utc1:%d%H%MZ}", ""]
        if "Heavy rainfall" not in concern:
            L += [f"Probability of Watch Issuance...{int(_f(mc.get('wp'), 60))} percent", ""]
        env = ol.env(float(c[0]), float(c[1]))
        summary = (q.get("hazard") or "").strip() or (
            "Thunderstorms will continue to develop and intensify across the area over the next couple of hours." +
            (" A watch will likely be needed." if _f(mc.get("wp"), 60) >= 60 else " Trends will be monitored for a possible watch."))
        disc = (q.get("info") or "").strip() or (
            f"Storms are forming in an air mass holding near {env['cape']:.0f} J/kg of CAPE under {env['shear6'] * KT:.0f} kt of 0-6 km "
            f"bulk shear, with 0-1 km storm-relative helicity near {env['srh1']:.0f} m2/s2.")
        L += [f"SUMMARY...{summary}", "", f"DISCUSSION...{disc}", "", f"..Forecaster.. {l0:%m/%d/%Y}", "", "ATTN...WFO...", "",
              ol._latlon(P), "", UNOFFICIAL]
        return "\n".join(L)

    def _watch_text(self, q: dict, w: dict) -> str:
        text = self.sim.outlook.watch_text(w)
        extra = []
        if (q.get("headline") or "").strip():
            extra = [q["headline"].strip(), ""]
        tail = ["", "OTHER WATCH INFORMATION..." + q["info"].strip()] if (q.get("info") or "").strip() else []
        return "\n".join([UNOFFICIAL, ""] + extra + [text] + tail + ["", UNOFFICIAL])

    # ---------------------------------------------------------------- the watch / discussion / outlook records
    def _watch_record(self, q: dict, wid: int) -> dict:
        ol = self.sim.outlook
        P = q["P"]
        c = P.mean(axis=0)
        kind = "PDS_TOR" if q["product"] == "TOA" and (q.get("watch") or {}).get("pds") else WATCHES[q["product"]]
        env = ol.env(float(c[0]), float(c[1]))
        probs = ol.probabilities(kind, env, [])
        given = (q.get("watch") or {}).get("probs") or {}
        for k in WATCH_PROBS:
            if given.get(k) not in (None, ""):
                probs[k] = int(min(max(round(_f(given[k])), 0), 100))
        ux, uy = math.sin(math.radians(q["sdir"])), math.cos(math.radians(q["sdir"]))
        w = {"id": wid, "kind": kind, "t0": q["t0"], "t1": q["t1"], "active": True, "poly": P, "probs": probs, "env": env,
             "motion": (ux, uy, q["smph"] / MPH if q["smph"] else 12.0), "mcd": None, "storms": [], "manual": True}
        w["counties"], w["rings"] = ol._counties(P)
        return w

    # ---------------------------------------------------------------- preview / issue
    def _event(self, q: dict, off: dict) -> dict:
        """The identifier the product would get: VTEC event for warnings, the watch / discussion number, ..."""
        p = q["product"]
        if p in WARNINGS:
            etn = self.wc._next
            return dict(etn=etn, id=f"{off['icao']}.{PHEN.get(p, 'SP')}.{'W' if p != 'SPS' else 'S'}.{etn:04d}")
        if p in WATCHES:
            n = self.sim.outlook._w
            return dict(etn=n, id=f"WW {n:04d}")
        if p == "MCD":
            n = self.sim.outlook._m
            return dict(etn=n, id=f"MD {n:04d}")
        if p == "FFA":
            n = self._next
            return dict(etn=n, id=f"{off['icao']}.FF.A.{n:04d}")
        if p == "OUTLOOK":
            return dict(etn=self._next, id=f"SPC AC {self._next:04d}")
        return dict(etn=0, id="")

    def _follow(self, q: dict):
        fid = q.get("follow_id")
        if fid in (None, ""):
            return None
        w = next((w for w in self.wc.items if w["id"] == int(fid) and w.get("manual")), None)
        if w is None:
            raise DraftError([f"No warning #{fid} issued by hand"])
        if w["kind"] not in FOLLOWUPS[q["product"]]:
            raise DraftError([f"A {PRODUCTS[q['product']]} follows a {_and([PRODUCTS[k] for k in FOLLOWUPS[q['product']]])}"])
        return w

    def _prepare(self, draft: dict) -> tuple:
        """(the draft, the warning it follows up or None).  A statement's tags are its warning's kind's (the warning's own
        unless the draft changes them); its polygon is the warning's unless a new one is drawn (CON)."""
        q = self._draft(draft)
        if q["product"] not in FOLLOWUPS or draft.get("follow_id") in (None, ""):
            return q, None
        follow = self._follow(q)
        q["action"] = str(draft.get("action") or "CON").upper()
        if q["action"] not in ("CON", "EXT", "CAN"):
            raise DraftError([f"A follow-up continues (CON), extends (EXT) or cancels (CAN), not {q['action']}"])
        q["follow_kind"] = follow["kind"]
        q["tags"], q["tag_notes"] = normalize_tags(follow["kind"], draft.get("tags") or tags_from_list(follow["kind"], follow["tags"]))
        if q["action"] == "CAN" or len(q["P"]) < 3:
            q["P"] = np.asarray(follow["poly"], dtype=float)
        if q["action"] != "EXT":
            q["t1"] = follow["t1"]
        return q, follow

    def preview(self, draft: dict) -> dict:
        """The product as it would go out now, and what the tab shows beside it."""
        q, follow = self._prepare(draft)
        product, P = q["product"], q["P"]
        if product in FOLLOWUPS and follow is None:
            return dict(text="", errors=[f"Pick the warning this {PRODUCTS[product]} follows up (Active warnings)"], warnings=[],
                        counties=[], cities=[], area_km2=0.0, arrivals=[], event="", auto={}, office={})
        errors, warns = self.problems(q, follow)
        anchor = (q["sx"], q["sy"]) if q["sx"] is not None else (tuple(P.mean(axis=0)) if len(P) else None)
        off = follow["office"] if follow is not None else self._office(P, anchor)
        if (q.get("office") or "").strip():
            off = dict(off, wfo=q["office"].strip().upper()[-3:], icao=q["office"].strip().upper() if len(q["office"].strip()) == 4
                       else "K" + q["office"].strip().upper()[-3:])
        eid = dict(etn=follow["etn"], id=follow["event"]) if follow is not None else self._event(q, off)
        text = ""
        if len(P) >= 3 or follow is not None:
            try:
                text = self._render(q, off, eid, follow)
            except Exception as exc:              # noqa: BLE001 -- the preview says what went wrong, the tab keeps working
                errors.append(f"The text could not be written: {exc}")
        towns = self._towns(P) if len(P) >= 3 else []
        cty = self._cty()
        areas = self._areas(P) if len(P) >= 3 else []
        arrivals = self._arrivals(q, towns)
        auto = self.auto_fields(dict(q, product=follow["kind"]) if follow is not None else q) if product in WARNINGS or follow is not None else {}
        return dict(text=text, errors=errors, warnings=warns, event=eid["id"],
                    counties=[cty.label(c) for c, _ in areas] if cty else [], cities=[t[0] for t in towns],
                    area_km2=round(abs(wa._area(P)) / 1e6, 1) if len(P) >= 3 else 0.0,
                    arrivals=[dict(name=n, x=round(x / KM, 2), y=round(y / KM, 2), min=round(m, 1)) for n, x, y, m in arrivals],
                    auto=auto, tags=q["tags"], t0=q["t0"], t1=q["t1"],
                    office=dict(wfo=off["wfo"], icao=off["icao"], org=self._org(q, off)))

    def _render(self, q: dict, off: dict, eid: dict, follow=None) -> str:
        p = q["product"]
        if p in ("TOR", "SVR", "FFW"):
            return self._warning_text(q, off, eid)
        if p == "SPS":
            return self._sps_text(q, off, eid)
        if p in FOLLOWUPS:
            return self._statement_text(q, follow)
        if p in WATCHES:
            return self._watch_text(q, self._watch_record(q, eid["etn"]))
        if p == "FFA":
            return self._flood_watch_text(q, off, eid)
        if p == "OUTLOOK":
            return self._outlook_text(q, eid)
        if p == "MCD":
            return self._mcd_text(q, dict(id=eid["etn"]))
        return ""

    @staticmethod
    def _final(text: str, made: str) -> str:
        """The text as issued: the user's own edit if any (its unofficial marking put back), else WarnGen's."""
        t = (text or "").strip("\n")
        if not t.strip():
            return made
        if UNOFFICIAL not in t:
            t = UNOFFICIAL + "\n\n" + t + "\n\n" + UNOFFICIAL
        return t

    def _version(self, rec: dict, action: str, text: str, t: float) -> None:
        rec.setdefault("history", []).append(dict(
            v=len(rec.get("history", [])) + 1, action=action, t=float(t), wall=time.time(), t1=float(rec["t1"]),
            code=rec.get("code_now") or rec.get("kind"), tags=list(rec.get("tags", [])),
            poly=[[round(float(x) / KM, 2), round(float(y) / KM, 2)] for x, y in np.asarray(rec["poly"], dtype=float)], text=text))

    def issue(self, draft: dict, force: bool = False) -> dict:
        """Put the product out (``force``: despite the warnings, never despite the errors)."""
        q = self._draft(draft)
        if q["product"] in FOLLOWUPS:
            return self.followup(draft, force)
        pv = self.preview(draft)
        if pv["errors"]:
            raise DraftError(pv["errors"])
        if pv["warnings"] and not force:
            raise DraftError(["Confirm: " + w for w in pv["warnings"]])
        product, P = q["product"], q["P"]
        anchor = (q["sx"], q["sy"]) if q["sx"] is not None else tuple(P.mean(axis=0))
        off = self._office(P, anchor)
        if (q.get("office") or "").strip():
            off = dict(off, wfo=q["office"].strip().upper()[-3:], icao=q["office"].strip().upper() if len(q["office"].strip()) == 4
                       else "K" + q["office"].strip().upper()[-3:])
        eid = self._event(q, off)
        text = self._final(draft.get("text"), pv["text"])
        now = time.time()
        if product in WARNINGS:
            kind = product
            tags = tag_list(product, q["tags"])
            auto = pv["auto"]
            s = dict(storm=-1, x=anchor[0], y=anchor[1], cx=anchor[0], cy=anchor[1], tx=anchor[0], ty=anchor[1],
                     vx=math.sin(math.radians(q["sdir"])) * q["smph"] / MPH, vy=math.cos(math.radians(q["sdir"])) * q["smph"] / MPH,
                     wind=q["wind"] / MPH, hail=q["hail"], report=None)
            w = self.wc.issue_manual(kind, tags, P, (q["t1"] - q["t0"]) / 60.0, q["t0"], now, storm=s)
            w.update(etn=w["id"], event=eid["id"], office=off, org=self._org(q, off), text=text, product=product,
                     hazard=self._field(q, auto, "hazard") or w["hazard"], source=self._field(q, auto, "source"),
                     impact=self._field(q, auto, "impact"), fields=self._fields(draft), code_now=self.wc.code(w))
            self._version(w, "NEW", text, q["t0"])
            return dict(kind="warning", id=w["id"], event=w["event"], code=w["code_now"], text=text)
        ol = self.sim.outlook
        if product in WATCHES:
            w = self._watch_record(q, ol._w)
            w.update(text=text, event=eid["id"], fields=self._fields(draft))
            ol._w += 1
            ol.watches.append(w)
            ol._note(f"WW {w['id']}: {PRODUCTS[product]} issued by hand")
            self._version(w, "NEW", text, q["t0"])
            return dict(kind="watch", id=w["id"], event=eid["id"], text=text)
        if product == "MCD":
            mc = q.get("mcd") or {}
            kind, concern = CONCERNING.get(mc.get("concerning") or "tor_likely", CONCERNING["tor_likely"])
            c = P.mean(axis=0)
            m = {"id": ol._m, "kind": kind, "t0": q["t0"], "t1": q["t1"], "active": True, "poly": P, "wp": int(_f(mc.get("wp"), 60)),
                 "watch_at": 1e18, "env": ol.env(float(c[0]), float(c[1])), "motion": (0.8, 0.6, 12.0), "ended": None, "watch": None,
                 "storms": [], "manual": True, "name": concern, "text": text, "event": eid["id"], "fields": self._fields(draft)}
            ol._m += 1
            ol.mcds.append(m)
            ol._note(f"MD {m['id']:04d}: issued by hand ({concern})")
            self._version(m, "NEW", text, q["t0"])
            return dict(kind="mcd", id=m["id"], event=eid["id"], text=text)
        o = q.get("outlook") or {}
        rec = dict(id=self._next, kind=product, t0=q["t0"], t1=q["t1"], active=True, poly=P, text=text, event=eid["id"],
                   office=off, fields=self._fields(draft), risk=str(o.get("risk") or "SLGT").upper() if product == "OUTLOOK" else None,
                   name=PRODUCTS[product])
        self._next += 1
        self.products.append(rec)
        self.sim.engine.note("warning", f"{PRODUCTS[product]} {eid['id']} issued by hand")
        self._version(rec, "NEW", text, q["t0"])
        return dict(kind="product", id=rec["id"], event=eid["id"], text=text)

    @staticmethod
    def _fields(draft: dict) -> dict:
        """The draft as the tab sent it, kept with the product so a follow-up starts from it."""
        return {k: v for k, v in draft.items() if k != "text"}

    def followup(self, draft: dict, force: bool = False) -> dict:
        """A severe weather / flash flood statement on an issued warning: CON (continue: new storm place, tags or a
        smaller polygon), EXT (a later expiry) or CAN (end it now)."""
        pv = self.preview(draft)
        if pv["errors"]:
            raise DraftError(pv["errors"])
        if pv["warnings"] and not force:
            raise DraftError(["Confirm: " + w for w in pv["warnings"]])
        q, w = self._prepare(draft)
        act = q["action"]
        text = self._final(draft.get("text"), pv["text"])
        before = self.wc.code(w)
        if act == "CAN":
            self.wc.cancel(w["id"], time.time())
        else:
            if act == "EXT":
                w["t1"] = q["t1"]
            elif len(q["P"]) >= 3:
                w["poly"] = q["P"]
            w["tags"] = tag_list(w["kind"], q["tags"])
            auto = pv["auto"]
            w.update(hazard=self._field(q, auto, "hazard") or w["hazard"], source=self._field(q, auto, "source") or w.get("source"),
                     impact=self._field(q, auto, "impact") or w.get("impact"))
            if q["sx"] is not None:
                w["at"] = (q["sx"], q["sy"])
                w["motion"] = (math.sin(math.radians(q["sdir"])) * q["smph"] / MPH, math.cos(math.radians(q["sdir"])) * q["smph"] / MPH)
        w["text"] = text
        w["code_now"] = self.wc.code(w)
        w["fields"] = dict(self._fields(draft), product=w["product"])
        what = act + (f" ({before} -> {w['code_now']})" if w["code_now"] != before else "")
        self._version(w, what, text, q["t0"])
        self.sim.engine.note("warning", f"{w['code_now']} #{w['id']} {PRODUCTS[q['product']].lower()}: {what}")
        return dict(kind="warning", id=w["id"], event=w["event"], code=w["code_now"], text=text, action=act)

    def cancel(self, kind: str, pid: int) -> bool:
        """End a watch, discussion, flood watch or outlook now."""
        if kind == "warning":
            return self.wc.cancel(pid, time.time())
        ol = self.sim.outlook
        pool = ol.watches if kind == "watch" else ol.mcds if kind == "mcd" else self.products
        for p in pool:
            if p["id"] == pid and p["active"]:
                p["active"] = False
                if kind == "mcd":
                    p["ended"] = "cancelled"
                if p.get("history") is not None:
                    self._version(p, "CAN", p.get("text", ""), self.now())
                return True
        return False

    def step(self, t: float) -> None:
        """Flood watches and outlooks run out on the model's clock (the warnings, watches and discussions in their own steps)."""
        for p in self.products:
            if p["active"] and t >= p["t1"]:
                p["active"] = False
                self._version(p, "EXP", p.get("text", ""), t)

    # ---------------------------------------------------------------- the details the tab shows
    def details(self, kind: str, pid: int) -> dict | None:
        """Everything about one product: its text, times, area, tags, versions (warnings issued by hand) or the
        warnings it replaced (automatic ones)."""
        now = self.now()
        cty = self._cty()
        if kind == "warning":
            w = next((w for w in self.wc.items if w["id"] == pid), None)
            if w is None:
                return None
            manual = bool(w.get("manual"))
            code = self.wc.code(w)
            if manual and w.get("text"):
                text = w["text"]
            else:
                text = self.wc._text(w, self.sim.proj, self.sim.start_ms / 1000.0)
            ci = (w.get("office") or {}).get("ci") if manual else w.get("office_ci")
            wfo, city, st = cty.office(ci) if cty and ci is not None else (None, "", "")
            office = (w.get("office") or {}).get("wfo") if manual else wfo
            event = w.get("event") or f"{cty.icao(wfo) if cty else 'KXXX'}.{PHEN.get(w['kind'], 'SP')}.{'W' if w['kind'] != 'SPS' else 'S'}.{w['id'] % 10000:04d}"
            tags = list(w["tags"])
            chain, o = [], w
            while o is not None and o.get("replaces") is not None and len(chain) < 20:
                o = next((x for x in self.wc.items if x["id"] == o["replaces"]), None)
                if o is not None:
                    chain.append(dict(v=o["id"], action=f"#{o['id']} {self.wc.code(o)}", t=o["t0"], t1=o["t1"],
                                      text=self.wc._text(o, self.sim.proj, self.sim.start_ms / 1000.0)))
            hist = [{k: v for k, v in h.items() if k != "poly"} for h in w.get("history", [])] if manual else chain
            threat = ("CATASTROPHIC" if "emergency" in tags else "CONSIDERABLE" if ("PDS" in tags or "considerable" in tags) else "")
            if w["kind"] == "SVR":
                threat = "DESTRUCTIVE" if "destructive" in tags else "CONSIDERABLE" if "considerable" in tags else ""
            if w["kind"] == "FFW":
                threat = "CATASTROPHIC" if "catastrophic" in tags else "CONSIDERABLE" if "considerable" in tags else ""
            return dict(kind="warning", id=w["id"], manual=manual, product=PRODUCTS.get(w["kind"], w["kind"]), code=code,
                        event=event, office=office or "", org=w.get("org") or (f"National Weather Service {city} {st}".strip() if city else ""),
                        counties=[cty.label(c) for c, _ in w.get("counties", [])] if cty else [],
                        t0=w["t0"], t1=w["t1"], remaining=max(w["t1"] - now, 0.0) if w["active"] else 0.0,
                        status="active" if w["active"] else ("cancelled" if w.get("wall1") and w["t1"] > now else "expired"),
                        hazard=w.get("hazard", ""), source=w.get("source") or self.wc._source(w), impact=w.get("impact") or self.wc._impact(w),
                        threat=threat, detection=("OBSERVED" if "observed" in tags else "RADAR INDICATED"), tags=tags, text=text,
                        history=hist, fields=w.get("fields"), storms=list(w.get("storms", [])),
                        poly=[[round(float(x) / KM, 2), round(float(y) / KM, 2)] for x, y in np.asarray(w["poly"], dtype=float)])
        ol = self.sim.outlook
        pool = ol.watches if kind == "watch" else ol.mcds if kind == "mcd" else self.products
        p = next((p for p in pool if p["id"] == pid), None)
        if p is None:
            return None
        text = p.get("text") or (ol.text(kind, pid) if kind in ("watch", "mcd") else "")
        name = (p.get("name") or (PRODUCTS["TOA"] if p["kind"] in ("TOR", "PDS_TOR") else PRODUCTS["SVA"])) if kind != "product" else p["name"]
        return dict(kind=kind, id=pid, manual=bool(p.get("manual", kind == "product")), product=name, event=p.get("event", ""),
                    t0=p["t0"], t1=p["t1"], remaining=max(p["t1"] - now, 0.0) if p["active"] else 0.0,
                    status="active" if p["active"] else "ended", text=text, fields=p.get("fields"),
                    history=[{k: v for k, v in h.items() if k != "poly"} for h in p.get("history", [])],
                    poly=[[round(float(x) / KM, 2), round(float(y) / KM, 2)] for x, y in np.asarray(p["poly"], dtype=float)])

    def to_json(self) -> dict:
        """The flood watches and outlooks for the map (warnings, watches and discussions go out with their own)."""
        return {"wg_products": [dict(id=p["id"], kind=p["kind"], name=p["name"], risk=p.get("risk"), event=p["event"], t0=p["t0"],
                                     t1=p["t1"], active=p["active"],
                                     poly=[[round(float(x) / KM, 2), round(float(y) / KM, 2)] for x, y in np.asarray(p["poly"], dtype=float)])
                                for p in self.products]}
