"""Watches and mesoscale discussions, as the Storm Prediction Center writes them.

The run's environment (its sounding's CAPE, shear, helicity, STP / SCP, the storms' own CAPE where the weather is real data) and its
storms (their rotation, tornadoes, hail and wind) decide what is issued, and when:

- a MESOSCALE DISCUSSION when storms are developing or intensifying in an environment that could need a watch and no watch covers them: its
  area, "Concerning...Severe potential...Tornado Watch likely", the valid time, the probability of watch issuance, the summary and discussion;
- a TORNADO WATCH (a PDS one where the environment is violent-tornado territory or a strong tornado is already on the ground) or a
  SEVERE THUNDERSTORM WATCH a few minutes after (at once with a tornado on the ground), a parallelogram laid along the storms' motion,
  with SPC's probability table: tornadoes (1+ and 2+), strong EF2-EF5 (1+), violent EF4-EF5 (1+), severe wind (10+), significant wind
  (1+, 65 kt), severe hail (10+), significant hail (1+, 2 in) and the combined 6+, each as a percentage and Low / Moderate / High.

Forecasters can also issue them by hand (issue_here()).  Everything is also text (watch_text, mcd_text), a placefile for GR2Analyst
(placefile) and JSON for the map (to_json).
"""
from __future__ import annotations

import datetime as dt
import math
import random
import zlib

import numpy as np

KM = 1000.0
MPH = 2.23694
KT = 1.943844
EVERY = 120.0                 # model s between looks
WATCH_HOURS = 6.0             # a watch's length (the run is hours long at most)
MCD_MIN = (30.0, 120.0)       # minutes a discussion is valid for
WATCH_DELAY = (8.0, 24.0)     # minutes from the discussion to the watch it says is likely
GROUP_KM = 140.0              # storms this near each other are one area
WATCH_L, WATCH_W = 420.0, 200.0       # km: the box, along and across the storms' motion
MCD_L, MCD_W = 240.0, 130.0
COLORS = {"FAM": (255, 0, 80), "TOR": (255, 48, 48), "PDS_TOR": (255, 0, 200), "SVR": (64, 170, 255), "MCD": (232, 195, 106)}
NAMES = {"TOR": "Tornado Watch", "PDS_TOR": "PDS Tornado Watch", "SVR": "Severe Thunderstorm Watch"}
FAM = "Particularly Dangerous Situation"
SHORT = {"TOR": "TOR WATCH", "PDS_TOR": "PDS TOR WATCH", "SVR": "SVR WATCH"}
STATE_NAMES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut",
               "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
               "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
               "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
               "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
               "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
               "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
               "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
# the most each watch probability gets (SPC's own run lower than a model's extremes)
CAPS = {"tor1": 95, "tor2": 90, "strong1": 80, "viol1": 45, "wind10": 90, "sigwind1": 70, "hail10": 90, "sighail1": 70, "comb6": 95}


def _seed(*parts) -> int:
    return zlib.crc32(repr(parts).encode())


def r5(v: float) -> int:
    return int(min(max(round(v / 5.0) * 5, 2), 95)) if v >= 3.0 else 2


def cat(p: float) -> str:
    return "Low" if p < 20 else "Moderate" if p < 60 else "High"


def _us_dst(d: dt.datetime) -> bool:
    """US daylight time on this date (second Sunday of March to the first Sunday of November, 2 am)."""
    y = d.year
    mar = dt.datetime(y, 3, 1) + dt.timedelta(days=(6 - dt.datetime(y, 3, 1).weekday()) % 7 + 7)
    nov = dt.datetime(y, 11, 1) + dt.timedelta(days=(6 - dt.datetime(y, 11, 1).weekday()) % 7)
    return mar + dt.timedelta(hours=2) <= d.replace(tzinfo=None) < nov + dt.timedelta(hours=1)


def _zone(lon: float, utc: dt.datetime):
    """(local time, its abbreviation) by longitude: Eastern, Central, Mountain, Pacific."""
    base, names = (-5, "EST EDT") if lon > -87 else (-6, "CST CDT") if lon > -102.5 else (-7, "MST MDT") if lon > -114.5 else (-8, "PST PDT")
    dst = _us_dst(utc)
    return utc + dt.timedelta(hours=base + (1 if dst else 0)), names.split()[1 if dst else 0]


def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    from . import swath                      # the point-in-ring test lives in swath.py
    return bool(swath.point_in_ring(np.array([x]), np.array([y]), poly)[0])


def _box(cx: float, cy: float, ux: float, uy: float, L: float, W: float, rng, lean: float = 0.18) -> np.ndarray:
    """A parallelogram of length L (along u) and width W km about (cx, cy), its short sides leaning ``lean`` of W: a watch box."""
    rx, ry = uy, -ux
    k = rng.uniform(-lean, lean) * W
    pts = [(-L / 2 - k, -W / 2), (-L / 2 + k, W / 2), (L / 2 + k, W / 2), (L / 2 - k, -W / 2)]
    return np.array([[cx + a * ux * KM + b * rx * KM, cy + a * uy * KM + b * ry * KM] for a, b in pts])


class Outlook:
    def __init__(self, sim):
        self.sim = sim
        self.watches: list[dict] = []
        self.mcds: list[dict] = []
        self._w = 1
        self._m = 1
        self._last = -1e9
        self._t = -1e9
        self.fam: dict = {}                 # storm -> its strong tornadoes
        self.done: set = set()

    def reset(self) -> None:
        self.watches, self.mcds, self._w, self._m, self._last, self.fam, self.done = [], [], 1, 1, -1e9, {}, set()

    # ------------------------------------------------------------------ the air and the storms
    def env(self, x: float, y: float) -> dict:
        sim = self.sim
        d = getattr(sim, "diag", None) or {}
        cape = float(sim.inflow_cape(x, y)) if hasattr(sim, "inflow_cape") else float(d.get("mlcape") or 0.0)
        base = max(float(d.get("mlcape") or 0.0), float(d.get("mucape") or 0.0), 1.0)
        k = min(1.0, cape / base) if cape else 0.0                        # real-data runs: the air at the storms, not the one sounding's
        return {"cape": cape, "stp": float(d.get("stp") or 0.0) * k, "scp": float(d.get("scp") or 0.0) * k,
                "srh1": float(d.get("srh1") or 0.0), "srh3": float(d.get("srh3") or 0.0), "shear6": float(d.get("shear6") or 0.0),
                "lcl": float(d.get("lcl") or 0.0)}

    def storms(self) -> list:
        return list(getattr(getattr(self.sim, "warnings", None), "last_storms", None) or [])

    @staticmethod
    def _severe(s: dict) -> bool:
        return (s.get("dbz", 0.0) >= 45.0 or s.get("hail", 0.0) >= 0.75 or s.get("wind", 0.0) * MPH >= 45.0 or s.get("vrot", 0.0) >= 12.0
                or bool(s.get("tornado")))

    def groups(self, storms: list) -> list:
        """The developing / severe storms as areas: [[storm, ...]], storms within GROUP_KM of each other together."""
        sel = [s for s in storms if self._severe(s)]
        out: list = []
        for s in sorted(sel, key=lambda s: -s.get("vrot", 0.0)):
            for g in out:
                if any(math.hypot(s["x"] - o["x"], s["y"] - o["y"]) <= GROUP_KM * KM for o in g):
                    g.append(s)
                    break
            else:
                out.append([s])
        return out

    # ------------------------------------------------------------------ what the air and the storms say
    def pick(self, env: dict, grp: list) -> str:
        """The watch the environment and the storms call for: TOR, PDS_TOR, SVR or '' (none)."""
        tor_on = any(s.get("tornado") for s in grp)
        rot = max([s.get("vrot", 0.0) for s in grp] + [0.0])
        strong = max([s.get("twind", 0.0) for s in grp] + [0.0])
        tor = tor_on or rot >= 15.0 or (env["stp"] >= 1.0 and env["srh1"] >= 100.0 and env["cape"] >= 800.0)
        pds = tor and ((env["stp"] >= 6.0 and env["srh1"] >= 250.0) or strong >= 58.0 or (tor_on and env["stp"] >= 4.0))
        if pds:
            return "PDS_TOR"
        if tor:
            return "TOR"
        hail = max([s.get("hail", 0.0) for s in grp] + [0.0])
        wind = max([s.get("wind", 0.0) * MPH for s in grp] + [0.0])
        return "SVR" if (env["cape"] >= 700.0 or hail >= 1.0 or wind >= 58.0) else ""

    def probabilities(self, kind: str, env: dict, grp: list) -> dict:
        stp, scp = max(env["stp"], 0.2), max(env["scp"], 0.3)
        on = any(s.get("tornado") for s in grp)
        strong = max([s.get("twind", 0.0) for s in grp] + [0.0])
        p = {}
        if kind in ("TOR", "PDS_TOR"):
            p["tor2"] = 20.0 + 11.0 * stp + (10.0 if on else 0.0)
            p["strong1"] = 10.0 + 9.0 * stp + (10.0 if strong >= 50.0 else 0.0)
            p["viol1"] = 1.0 + 4.2 * stp + (10.0 if strong >= 70.0 else 0.0)
            if kind == "PDS_TOR":
                p["tor2"], p["strong1"], p["viol1"] = max(p["tor2"], 80.0), max(p["strong1"], 70.0), max(p["viol1"], 30.0)
            p["tor1"] = p["tor2"] + 15.0
        else:
            p["tor1"] = 4.0 + 4.0 * stp
            p["tor2"] = 2.0 + 2.0 * stp
            p["strong1"] = 1.0 + 1.5 * stp
            p["viol1"] = 1.0
        hail = max([s.get("hail", 0.0) for s in grp] + [0.0])
        wind = max([s.get("wind", 0.0) * MPH for s in grp] + [0.0])
        p["wind10"] = 15.0 + 13.0 * math.sqrt(scp) + (10.0 if wind >= 58.0 else 0.0)
        p["sigwind1"] = 8.0 + 9.0 * math.sqrt(scp) + (10.0 if wind >= 65.0 else 0.0)
        p["hail10"] = 10.0 + 9.0 * math.sqrt(scp) + (10.0 if hail >= 1.0 else 0.0)
        p["sighail1"] = 6.0 + 6.0 * (env["cape"] / 1500.0) + (15.0 if hail >= 2.0 else 0.0)
        p["comb6"] = 35.0 + 9.0 * math.sqrt(scp) + 3.0 * stp
        if kind == "SVR":
            p["wind10"], p["hail10"], p["comb6"] = p["wind10"] + 10.0, p["hail10"] + 10.0, p["comb6"] + 15.0
        return {k: min(r5(v), CAPS[k]) for k, v in p.items()}

    # ------------------------------------------------------------------ the looks
    def step(self, t: float) -> None:
        if t < self._t - 1.0:                                        # a rollback: start again
            self.reset()
        self._t = t
        if t - self._last < EVERY:
            return
        self._last = t
        for w in self.watches:
            if w["active"] and t >= w["t1"]:
                w["active"] = False
        for m in self.mcds:
            if m["active"] and t >= m["t1"]:
                m["active"], m["ended"] = False, "expired"
        self._family(t)
        for grp in self.groups(self.storms()):
            cx, cy = (float(np.mean([s["x"] for s in grp])), float(np.mean([s["y"] for s in grp])))
            if any(w["active"] and _inside(w["poly"], cx, cy) for w in self.watches):
                continue
            env = self.env(cx, cy)
            kind = self.pick(env, grp)
            if not kind:
                continue
            on = any(s.get("tornado") for s in grp)
            mcd = next((m for m in self.mcds if m["active"] and _inside(m["poly"], cx, cy)), None)
            rng = random.Random(_seed(int(self.sim.settings.get("seed", 0) or 0), self._m, self._w, int(t // 600)))
            if on:                                                    # a tornado on the ground: the watch cannot wait for a discussion
                self.issue_watch(kind, grp, t, from_mcd=mcd)
            elif mcd is None:
                self.issue_mcd(kind, grp, t, rng)
            elif t >= mcd["watch_at"]:
                self.issue_watch(kind, grp, t, from_mcd=mcd)

    def _family(self, t: float) -> None:
        """A supercell that keeps producing strong tornadoes (3 of EF3+, or 2 of EF4+) gets a special discussion, once."""
        storms = self.storms()
        for tid, pts in list(getattr(self.sim, "tor_paths", {}).items()):
            ef = max((p[7] for p in pts), default=0)
            near = min(storms, key=lambda s: math.hypot(s["x"] - pts[-1][1], s["y"] - pts[-1][2]), default=None) if pts else None
            if ef >= 3 and near is not None and math.hypot(near["x"] - pts[-1][1], near["y"] - pts[-1][2]) <= 25 * KM:
                self.fam.setdefault(near["storm"], {})[tid] = (int(ef), float(pts[0][0]), round(max(p[3] for p in pts) * MPH))
        for sid, d in self.fam.items():
            s = next((s for s in storms if s["storm"] == sid), None)
            if s is not None and sid not in self.done and (len(d) >= 3 or sum(v[0] >= 4 for v in d.values()) >= 2):
                self.done.add(sid)
                ux, uy, sp = self._motion([s])
                n, v = len(d), sum(x[0] >= 4 for x in d.values())
                why = [f"This one supercell has produced {n} strong (EF3+) tornadoes, {v} of them violent (EF4+), and is still producing them."] + [
                    f"EF{e} tornado, {mph} mph, began {self._clock(t0, s['x'], s['y'])[1].strftime('%I:%M %p').lstrip('0')}" for e, t0, mph in sorted(d.values(), key=lambda x: x[1])]
                self.mcds.append({"id": self._m, "kind": "FAM", "t0": t, "t1": t + 5400.0, "active": True, "wp": 100, "watch_at": 1e18, "ended": None, "watch": None,
                                  "poly": self._snap(_box(s["x"] + ux * 30 * KM, s["y"] + uy * 30 * KM, ux, uy, 170.0, 90.0, random.Random(_seed(sid)), 0.1)),
                                  "env": self.env(s["x"], s["y"]), "motion": (ux, uy, sp), "storms": self._brief([s]), "why": why})
                self._m += 1
                self._note(f"MD {self._m - 1:04d}: {FAM}")

    # ------------------------------------------------------------------ issuing
    @staticmethod
    def _motion(grp: list) -> tuple:
        vx = float(np.mean([s.get("vx", 12.0) for s in grp]))
        vy = float(np.mean([s.get("vy", 6.0) for s in grp]))
        sp = math.hypot(vx, vy)
        return (vx / sp, vy / sp, sp) if sp > 1.0 else (0.8, 0.6, 12.0)

    def _snap(self, poly: np.ndarray) -> np.ndarray:
        la, lo = self.sim.proj.inv(poly[:, 0], poly[:, 1])
        x, y = self.sim.proj.fwd(np.round(np.ravel(la), 2), np.round(np.ravel(lo), 2))
        return np.stack([np.ravel(x), np.ravel(y)], axis=1)

    @staticmethod
    def _brief(grp: list) -> list:
        return [dict(storm=s.get("storm"), vrot=round(float(s.get("vrot", 0.0)) * KT), hail=round(float(s.get("hail", 0.0)), 2),
                     gust=round(float(s.get("wind", 0.0)) * MPH), tornado=bool(s.get("tornado")), dbz=round(float(s.get("dbz", 0.0)))) for s in grp]

    def issue_mcd(self, kind: str, grp: list, t: float, rng=None) -> dict:
        cx, cy = (float(np.mean([s["x"] for s in grp])), float(np.mean([s["y"] for s in grp])))
        ux, uy, sp = self._motion(grp)
        rng = rng or random.Random(_seed(self._m, int(t)))
        env = self.env(cx, cy)
        poly = self._snap(_box(cx + ux * 25.0 * KM, cy + uy * 25.0 * KM, ux, uy, MCD_L, MCD_W, rng, 0.12))      # a little ahead of the storms
        wp = {"TOR": 70, "PDS_TOR": 90, "SVR": 60}[kind] + (10 if any(s.get("tornado") for s in grp) else 0) - (20 if env["stp"] < 0.5 and kind == "TOR" else 0)
        wp = int(min(max(round(wp / 5.0) * 5, 20), 95))
        m = {"id": self._m, "kind": kind, "t0": t, "t1": t + rng.uniform(*MCD_MIN) * 60.0, "active": True, "poly": poly, "wp": wp,
             "watch_at": t + rng.uniform(*WATCH_DELAY) * 60.0, "env": env, "motion": (ux, uy, sp), "ended": None, "watch": None,
             "storms": self._brief(grp)}
        self._m += 1
        self.mcds.append(m)
        self._note(f"MD {m['id']:04d}: {NAMES[kind]} likely ({wp}%)")
        return m

    def _counties(self, poly: np.ndarray) -> tuple:
        """The counties a watch is for (the ones the box covers mostly: a watch is by county) and their outlines in metres."""
        try:
            from . import counties
            cm, d = self.sim.warnings.county_map(), counties._db()
            cis = [c for c, share, _ in cm.covered(poly) if share >= 0.5]
            return cis, [[counties.thin(cm._ring(int(r)), 60) for r in np.flatnonzero(d["ring_county"] == c)] for c in cis]
        except Exception:                                            # noqa: BLE001 -- no county data: the box itself
            return [], []

    def issue_watch(self, kind: str, grp: list, t: float, from_mcd=None) -> dict:
        cx, cy = (float(np.mean([s["x"] for s in grp])), float(np.mean([s["y"] for s in grp])))
        ux, uy, sp = self._motion(grp)
        rng = random.Random(_seed(self._w, int(t), kind))
        env = self.env(cx, cy)
        ahead = min(sp * 3600.0 * 2.0 / KM, WATCH_L * 0.25)             # most of the box lies ahead of the storms
        poly = self._snap(_box(cx + ux * ahead * KM, cy + uy * ahead * KM, ux, uy, WATCH_L, WATCH_W, rng))
        probs = self.probabilities(kind, env, grp)
        w = {"id": self._w, "kind": kind, "t0": t, "t1": t + WATCH_HOURS * 3600.0, "active": True, "poly": poly, "probs": probs, "env": env,
             "motion": (ux, uy, sp), "mcd": from_mcd["id"] if from_mcd else None, "storms": self._brief(grp)}
        w["counties"], w["rings"] = self._counties(poly)
        self._w += 1
        self.watches.append(w)
        if from_mcd:
            from_mcd["active"], from_mcd["ended"], from_mcd["watch"] = False, "watch", w["id"]
        for m in self.mcds:                                          # discussions this watch covers are done
            if m["active"] and _inside(poly, float(np.mean(m["poly"][:, 0])), float(np.mean(m["poly"][:, 1]))):
                m["active"], m["ended"], m["watch"] = False, "watch", w["id"]
        self._note(f"WW {w['id']}: {NAMES[kind]} (2+ tornadoes {probs['tor2']}%, EF2+ {probs['strong1']}%, EF4+ {probs['viol1']}%)")
        return w

    def _note(self, msg: str) -> None:
        try:
            self.sim.engine.note("outlook", msg)
        except Exception:
            pass

    # ------------------------------------------------------------------ output
    def to_json(self) -> dict:
        def poly(p):
            return [[round(float(x) / KM, 2), round(float(y) / KM, 2)] for x, y in p]
        return {"watches": [{"id": w["id"], "kind": w["kind"], "name": NAMES[w["kind"]], "short": SHORT[w["kind"]], "t0": w["t0"], "t1": w["t1"],
                             "manual": bool(w.get("manual")), "event": w.get("event"),
                             "active": w["active"], "poly": poly(w["poly"]), "probs": w["probs"], "cats": {k: cat(v) for k, v in w["probs"].items()},
                             "mcd": w["mcd"], "rings": [[[[round(float(x) / KM, 1), round(float(y) / KM, 1)] for x, y in r] for r in c] for c in w["rings"]]}
                            for w in self.watches],
                "mcds": [{"id": m["id"], "kind": m["kind"], "name": m.get("name") or (FAM if m["kind"] == "FAM" else NAMES[m["kind"]]), "why": m.get("why"),
                          "t0": m["t0"], "t1": m["t1"], "active": m["active"], "manual": bool(m.get("manual")),
                          "poly": poly(m["poly"]), "wp": m["wp"], "ended": m["ended"], "watch": m["watch"]} for m in self.mcds]}

    def get(self, product: str, pid: int):
        return next((p for p in (self.mcds if product == "mcd" else self.watches) if p["id"] == pid), None)

    def text(self, product: str, pid: int):
        p = self.get(product, pid)
        if p is None:
            return None
        if p.get("text"):                                            # issued by hand (warngen.py): as issued
            return p["text"]
        return self.mcd_text(p) if product == "mcd" else self.watch_text(p)

    # ------------------------------------------------------------------ the clock and the places
    def _clock(self, t: float, x: float, y: float):
        utc = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=self.sim.start_ms / 1000.0 + t)
        lon = float(np.ravel(self.sim.proj.inv(np.array([x]), np.array([y]))[1])[0])
        local, zn = _zone(lon, utc)
        return utc, local, zn

    def _places(self, poly: np.ndarray, n: int = 4):
        """(state names, the biggest towns) inside a polygon."""
        from . import geo
        cs = getattr(self, "_cs", None)
        if cs is None:
            allc = [c for c in geo.cities() if c["pop"] >= 1000]
            X, Y = self.sim.proj.fwd(np.array([c["lat"] for c in allc]), np.array([c["lon"] for c in allc]))
            cs = self._cs = (allc, np.ravel(X).astype(float), np.ravel(Y).astype(float))
        allc, X, Y = cs
        box = (X > poly[:, 0].min()) & (X < poly[:, 0].max()) & (Y > poly[:, 1].min()) & (Y < poly[:, 1].max())
        k = [i for i in np.flatnonzero(box) if _inside(poly, float(X[i]), float(Y[i]))]
        k.sort(key=lambda i: -allc[i]["pop"])
        states = list(dict.fromkeys(STATE_NAMES.get(allc[i]["state"], allc[i]["state"]) for i in k))
        return states, [allc[i]["name"] for i in k[:n]]

    @staticmethod
    def _stamp(d: dt.datetime) -> str:
        return d.strftime("%I%M %p").lstrip("0")

    @staticmethod
    def _join(items: list) -> str:
        return (", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1]) if items else "the area"

    def _latlon(self, poly: np.ndarray) -> str:
        la, lo = self.sim.proj.inv(poly[:, 0], poly[:, 1])
        la, lo = np.ravel(la), np.ravel(lo)
        return "LAT...LON   " + "   ".join(f"{int(round(a * 100)):04d} {int(round(-b * 100)):05d}" for a, b in zip(la, lo))

    # ------------------------------------------------------------------ text
    def watch_text(self, w: dict) -> str:
        c = np.mean(w["poly"], axis=0)
        utc0, l0, zn = self._clock(w["t0"], float(c[0]), float(c[1]))
        _, l1, _ = self._clock(w["t1"], float(c[0]), float(c[1]))
        states, towns = self._places(w["poly"])
        p, env, kind = w["probs"], w["env"], w["kind"]
        pds = kind == "PDS_TOR"
        day = "afternoon and evening" if 11 <= l0.hour < 17 else "evening and overnight" if l0.hour >= 17 else "morning and afternoon"
        L = ["URGENT - IMMEDIATE BROADCAST REQUESTED", f"{NAMES[kind]} Number {w['id']}", "NWS Storm Prediction Center",
             f"{self._stamp(l0)} {zn} {l0.strftime('%a %b %d %Y')}", ""]
        if pds:
            L += ["...THIS IS A PARTICULARLY DANGEROUS SITUATION...", ""]
        try:
            from . import counties
            names = self._join([counties.label(c) for c in w["counties"][:30]]) if w["counties"] else ""
        except Exception:                                            # noqa: BLE001
            names = ""
        L += ["The NWS Storm Prediction Center has issued a", "", f"* {NAMES[kind]} for portions of", f"  {self._join(states)}", "", *([f"  Counties: {names}", ""] if names else []),
              f"* Effective this {l0.strftime('%A')} {day} from {self._stamp(l0)} until {self._stamp(l1)} {zn}.", "", "* Primary threats include..."]
        if kind == "SVR":
            L += [f"  Scattered damaging wind gusts to {70 if p['sigwind1'] < 20 else 80} mph likely",
                  f"  Scattered large hail and isolated very large hail events to {2 if p['sighail1'] < 20 else 3} inches in diameter possible"]
            if p["tor1"] >= 5:
                L += ["  A tornado or two possible"]
        else:
            L += [("  " + ("Numerous" if pds else "Several") + " tornadoes and " + ("a few intense tornadoes" if pds else "a couple intense tornadoes") + " likely")
                  if p["strong1"] >= 40 else "  A few tornadoes possible, a strong tornado possible",
                  "  Scattered large hail and isolated very large hail events to 3 inches in diameter likely",
                  "  Scattered damaging wind gusts to 70 mph possible"]
        L += ["", "SUMMARY...Thunderstorms will " + ("continue to develop and intensify" if w.get("mcd") else "develop")
              + f" across the watch area, in an environment of {env['cape']:.0f} J/kg of CAPE, 0-6 km shear near {env['shear6'] * KT:.0f} kt and 0-1 km "
              f"helicity of {env['srh1']:.0f} m2/s2" + (f" (STP {env['stp']:.1f})" if env["stp"] else "") + f".  Nearby: {self._join(towns)}.", "",
              f"PROBABILITIES FOR {NAMES[kind].upper()} ({w['id']})", ""]
        rows = [("tor1", "Probability of 1 or more tornadoes"), ("tor2", "Probability of 2 or more tornadoes"),
                ("strong1", "Probability of 1 or more strong (EF2-EF5) tornadoes"), ("viol1", "Probability of 1 or more violent (EF4-EF5) tornadoes"),
                ("wind10", "Probability of 10 or more severe wind events"), ("sigwind1", "Probability of 1 or more wind events > 65 knots"),
                ("hail10", "Probability of 10 or more severe hail events"), ("sighail1", "Probability of 1 or more hail events >= 2 inches"),
                ("comb6", "Probability of 6 or more combined severe hail/wind events")]
        L += [f"{label:<62}{p[k]:>3}% ({cat(p[k])})" for k, label in rows]
        end = utc0 + dt.timedelta(seconds=w["t1"] - w["t0"])
        L += ["", "ATTN...WFO...", "", f"WW {w['id']:04d} " + ("PDS " if pds else "") + f"{'TORNADO' if kind != 'SVR' else 'SEVERE TSTM'}   "
              f"{utc0.strftime('%d%H%MZ')} - {end.strftime('%d%H%MZ')}", "", self._latlon(w["poly"])]
        return "\n".join(L)

    def mcd_text(self, m: dict) -> str:
        c = np.mean(m["poly"], axis=0)
        utc0, l0, zn = self._clock(m["t0"], float(c[0]), float(c[1]))
        utc1 = utc0 + dt.timedelta(seconds=m["t1"] - m["t0"])
        states, towns = self._places(m["poly"])
        if m["kind"] == "FAM":
            return "\n".join([f"Mesoscale Discussion {m['id']:04d}", "NWS Storm Prediction Center", f"{self._stamp(l0)} {zn} {l0.strftime('%a %b %d %Y')}", "",
                              f"Areas affected...{self._join(towns[:4]) if towns else self._join(states)}", "",
                              "Concerning...Particularly Dangerous Situation...Violent tornadoes ongoing", "",
                              f"Valid {utc0.strftime('%d%H%MZ')} - {utc1.strftime('%d%H%MZ')}", "",
                              "SUMMARY...A long-lived supercell continues to produce strong to violent tornadoes.  THIS IS A PARTICULARLY DANGEROUS SITUATION for "
                              f"{self._join(towns[:4]) if towns else 'the area ahead of the storm'}.", "", "DISCUSSION..." + "  ".join(m["why"]), "",
                              f"The storm is moving near {m['motion'][2] * MPH:.0f} mph and will keep producing violent tornadoes while it stays in this "
                              "environment.  Anyone in its path should be in shelter now.", "", "ATTN...WFO...", "", self._latlon(m["poly"])])
        env, kind = m["env"], m["kind"]
        top = max(m["storms"], key=lambda s: (s["tornado"], s["vrot"]), default=None)
        name = NAMES[kind] if kind == "PDS_TOR" else NAMES[kind].lower()
        L = [f"Mesoscale Discussion {m['id']:04d}", "NWS Storm Prediction Center", f"{self._stamp(l0)} {zn} {l0.strftime('%a %b %d %Y')}", "",
             f"Areas affected...{self._join(towns[:3]) if towns else self._join(states)}", "",
             f"Concerning...Severe potential...{NAMES[kind]} {'likely' if m['wp'] >= 60 else 'possible'}", "",
             f"Valid {utc0.strftime('%d%H%MZ')} - {utc1.strftime('%d%H%MZ')}", "", f"Probability of Watch Issuance...{m['wp']} percent", "",
             "SUMMARY...Thunderstorms are " + ("intensifying" if top and top["vrot"] >= 12 else "developing") + f" across {self._join(states)}. "
             f"The environment supports {'tornadoes, some of them strong' if kind != 'SVR' else 'damaging winds and large hail'}, and a watch will likely be needed.", "",
             f"DISCUSSION...Storms have formed within an air mass holding {env['cape']:.0f} J/kg of CAPE under {env['shear6'] * KT:.0f} kt of 0-6 km bulk shear."]
        if kind != "SVR":
            L[-1] += (f"  0-1 km storm-relative helicity near {env['srh1']:.0f} m2/s2 with an LCL near {env['lcl']:.0f} m favors tornadoes"
                      + (f" (significant tornado parameter {env['stp']:.1f})" if env["stp"] else "") + ".")
        if top:
            toward = "northeast" if m["motion"][0] > 0 and m["motion"][1] > 0 else "east" if m["motion"][0] > 0 else "north"
            L += ["", f"The strongest storm shows low-level rotation near {top['vrot']} kt" + (", with a tornado already reported" if top["tornado"] else "")
                  + (f", hail to {top['hail']:.1f} inches" if top["hail"] >= 0.75 else "") + (f" and gusts to {top['gust']} mph" if top["gust"] >= 45 else "")
                  + f".  Storms will move {toward} near {m['motion'][2] * MPH:.0f} mph into a more unstable and sheared environment."]
        L += ["", f"A {name} will likely be issued within the next hour." if m["wp"] >= 60 else "Trends will be monitored; a watch is possible.",
              "", "..Forecaster..  " + l0.strftime("%m/%d/%Y"), "", "ATTN...WFO...", "", self._latlon(m["poly"])]
        if m.get("watch"):
            L += ["", f"UPDATE...Watch {m['watch']} was issued."]
        return "\n".join(L)

    # ------------------------------------------------------------------ the GR2Analyst placefile
    def placefile(self, proj, refresh: int = 15) -> str:
        lines = ["; OARHT: watches and mesoscale discussions", "Title: OARHT watches and mesoscale discussions", f"RefreshSeconds: {int(refresh)}",
                 "Threshold: 999", 'Font: 1, 12, 1, "Arial"']

        def ring(poly):
            la, lo = proj.inv(poly[:, 0], poly[:, 1])
            la, lo = np.ravel(la), np.ravel(lo)
            return [(float(a), float(b)) for a, b in zip(la, lo)] + [(float(la[0]), float(lo[0]))]

        def centre(poly):
            c = np.mean(poly, axis=0)
            return tuple(float(np.ravel(v)[0]) for v in proj.inv(np.array([c[0]]), np.array([c[1]])))
        for w in self.watches:
            if w["active"]:
                col, p = COLORS[w["kind"]], w["probs"]
                hover = (f"{NAMES[w['kind']]} {w['id']}\\n2+ tornadoes {p['tor2']}%, EF2+ {p['strong1']}%, EF4+ {p['viol1']}%\\n"
                         f"wind 10+ {p['wind10']}%, hail 10+ {p['hail10']}%")
                for r in [r for c in w["rings"] for r in c] or [w["poly"]]:
                    lines += [f"Color: {col[0]} {col[1]} {col[2]}", f'Line: 3, 0, "{hover}"'] + [f" {a:.4f}, {b:.4f}" for a, b in ring(r)] + ["End:"]
                la, lo = centre(w["poly"])
                lines += [f'Text: {la:.4f}, {lo:.4f}, 1, "{SHORT[w["kind"]]} {w["id"]}", "{hover}"']
        for m in self.mcds:
            if m["active"]:
                col = COLORS[m["kind"] if m["kind"] == "FAM" else "MCD"]
                hover = f"Mesoscale Discussion {m['id']:04d}\\n" + (FAM if m["kind"] == "FAM" else f"{NAMES[m['kind']]} likely, watch probability {m['wp']}%")
                lines += [f"Color: {col[0]} {col[1]} {col[2]}", f'Line: 2, 0, "{hover}"'] + [f" {a:.4f}, {b:.4f}" for a, b in ring(m["poly"])] + ["End:"]
                la, lo = centre(m["poly"])
                lines += [f'Text: {la:.4f}, {lo:.4f}, 1, "MD {m["id"]:04d}", "{hover}"']
        return "\n".join(lines) + "\n"
