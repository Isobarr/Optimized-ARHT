"""WarnGen (warngen.py): drafts, tags, checks, the product texts, issuing, follow-ups and the versions they keep."""
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, 'arhtmodelviewer/cpu/shim')
sys.path.insert(0, '.')
from arhtmodelviewer import geo, warnings_auto as wa, warngen as wg      # noqa: E402
from arhtmodelviewer.outlook import Outlook                              # noqa: E402


def fake_sim():
    proj = geo.Lambert(35.3, -97.5)
    notes = []
    sim = types.SimpleNamespace(proj=proj, settings={"seed": 4}, start_ms=1.7e12, notes=notes, diag={"mlcape": 2500.0, "stp": 3.0},
                                env=types.SimpleNamespace(towns=np.zeros((0, 3), np.float32)),
                                engine=types.SimpleNamespace(note=lambda *a: notes.append(a[1]), t=600.0), reports=None)
    sim.warnings = wa.WarningCenter(sim)
    sim.outlook = Outlook(sim)
    sim.warngen = wg.WarnGen(sim)
    return sim


def km(proj, lat, lon):
    x, y = proj.fwd(np.array([lat]), np.array([lon]))
    return float(np.ravel(x)[0]) / 1000.0, float(np.ravel(y)[0]) / 1000.0


def box(cx, cy, w=30.0, h=20.0):
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]


class TagTests(unittest.TestCase):
    def test_an_emergency_is_catastrophic_observed_and_pds(self):
        t, notes = wg.normalize_tags("TOR", {"detect": "radar indicated", "emergency": True})
        self.assertEqual(t, {"detect": "observed", "threat": "catastrophic", "pds": True, "emergency": True})
        self.assertTrue(notes)
        self.assertEqual(wa.WarningCenter.code(dict(kind="TOR", tags=wg.tag_list("TOR", t))), "TORE")

    def test_pds_lifts_a_base_threat_and_reads_as_torp(self):
        t, _ = wg.normalize_tags("TOR", {"pds": True})
        self.assertEqual(t["threat"], "considerable")
        self.assertEqual(wa.WarningCenter.code(dict(kind="TOR", tags=wg.tag_list("TOR", t))), "TORP")

    def test_ffw_catastrophic_is_an_emergency_and_tags_round_trip(self):
        t, _ = wg.normalize_tags("FFW", {"threat": "catastrophic"})
        self.assertTrue(t["emergency"])
        self.assertEqual(wa.WarningCenter.code(dict(kind="FFW", tags=wg.tag_list("FFW", t))), "FFWE")
        for p, tags in (("TOR", {"detect": "observed", "threat": "considerable", "pds": True}), ("SVR", {"threat": "destructive", "tornado_possible": True})):
            n, _ = wg.normalize_tags(p, tags)
            self.assertEqual(wg.tags_from_list(p, wg.tag_list(p, n)), n)

    def test_spc_risk_conversion(self):
        self.assertEqual(wg.implied_risk(2, 15, 5, {}), "SLGT")
        self.assertEqual(wg.implied_risk(15, 30, 30, {"tor": True}), "MDT")
        self.assertEqual(wg.implied_risk(30, 30, 30, {"tor": True}), "HIGH")


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.sim = fake_sim()
        self.x, self.y = km(self.sim.proj, 35.3, -97.5)
        self.gen = self.sim.warngen

    def draft(self, **kw):
        d = dict(product="TOR", poly=box(self.x + 8, self.y + 4), minutes=30, storm=dict(x=self.x, y=self.y, dir=60, mph=35),
                 tags={"detect": "observed"}, wind_mph=60, hail_in=1.75)
        d.update(kw)
        return d

    def test_a_tornado_warning_preview_reads_like_warngen(self):
        pv = self.gen.preview(self.draft())
        self.assertEqual(pv["errors"], [])
        t = pv["text"]
        for part in (wg.UNOFFICIAL, "Tornado Warning", "/O.NEW.", ".TO.W.", "* Until", "HAZARD...", "SOURCE...", "IMPACT...",
                     "PRECAUTIONARY/PREPAREDNESS ACTIONS...", "LAT...LON", "TIME...MOT...LOC", "TORNADO...OBSERVED", "$$"):
            self.assertIn(part, t)
        self.assertTrue(pv["event"].endswith(".TO.W.0001"))
        self.assertGreater(pv["area_km2"], 500)
        self.assertNotIn("track", pv)                 # no projected track: the user asked for it gone

    def test_the_checks_stop_bad_drafts(self):
        bow = [[self.x, self.y], [self.x + 20, self.y + 20], [self.x + 20, self.y], [self.x, self.y + 20]]
        self.assertTrue(any("cross" in e for e in self.gen.preview(self.draft(poly=bow))["errors"]))
        self.assertTrue(any("three points" in e for e in self.gen.preview(self.draft(poly=bow[:2]))["errors"]))
        self.assertTrue(any("after the issue" in e for e in self.gen.preview(self.draft(expire_t=100.0))["errors"]))
        e = self.gen.preview(self.draft(product="SVR", tags={"threat": "destructive"}, wind_mph=60, hail_in=1.0))["errors"]
        self.assertTrue(any("DESTRUCTIVE" in x for x in e))
        with self.assertRaises(wg.DraftError):
            self.gen.issue(self.draft(poly=bow))

    def test_issue_continue_extend_and_cancel_keep_every_version(self):
        out = self.gen.issue(self.draft())
        w = next(w for w in self.sim.warnings.items if w["id"] == out["id"])
        self.assertTrue(w["manual"] and w["active"] and w["code_now"] == "TORR")
        self.assertEqual(w["t1"], 600.0 + 1800.0)
        follow = dict(product="SVS", follow_id=w["id"], action="CON", poly=box(self.x + 10, self.y + 4, 20, 14), storm=dict(x=self.x + 5, y=self.y + 2, dir=60, mph=35),
                      tags={"detect": "observed", "threat": "considerable", "pds": True}, wind_mph=60, hail_in=1.75)
        r = self.gen.issue(follow)
        self.assertEqual(r["code"], "TORP")
        self.assertIn("/O.CON.", r["text"])
        self.assertIn("REMAINS IN EFFECT", r["text"])
        r = self.gen.issue(dict(follow, action="EXT", minutes=50, poly=[]))
        self.assertEqual(w["t1"], 600.0 + 3000.0)
        self.assertIn("/O.EXT.", r["text"])
        r = self.gen.issue(dict(follow, action="CAN", poly=[]))
        self.assertFalse(w["active"])
        self.assertIn("IS CANCELLED", r["text"])
        self.assertEqual([h["action"].split()[0] for h in w["history"]], ["NEW", "CON", "EXT", "CAN"])
        d = self.gen.details("warning", w["id"])
        self.assertEqual(d["status"], "cancelled")
        self.assertEqual(len(d["history"]), 4)

    def test_a_statement_needs_a_warning_of_its_kind(self):
        self.assertTrue(self.gen.preview(dict(product="SVS"))["errors"])
        w = self.gen.issue(self.draft(product="FFW", tags={"detect": "radar indicated"}, minutes=180))
        with self.assertRaises(wg.DraftError):
            self.gen.preview(dict(product="SVS", follow_id=w["id"]))
        self.assertIn("Flash Flood Statement", self.gen.preview(dict(product="FFS", follow_id=w["id"], action="CON", tags={}))["text"])

    def test_edited_text_is_issued_and_stays_marked_unofficial(self):
        out = self.gen.issue(self.draft(text="MY OWN WORDING"))
        self.assertIn("MY OWN WORDING", out["text"])
        self.assertIn(wg.UNOFFICIAL, out["text"])

    def test_watches_discussions_flood_watches_and_outlooks(self):
        big = box(self.x, self.y, 200, 120)
        for product, extra in (("TOA", dict(watch={"pds": True, "probs": {"tor2": 90}})), ("SVA", {}), ("FFA", {}),
                               ("OUTLOOK", dict(outlook={"risk": "MDT", "tor": 15, "wind": 30, "hail": 30, "sig": {"tor": True}})),
                               ("MCD", dict(mcd={"concerning": "tor_likely", "wp": 80}))):
            d = dict(product=product, poly=big, **extra)
            pv = self.gen.preview(d)
            self.assertEqual(pv["errors"], [], product)
            self.assertIn(wg.UNOFFICIAL, pv["text"])
            self.gen.issue(d, force=True)
        self.assertEqual(self.sim.outlook.watches[0]["kind"], "PDS_TOR")
        self.assertEqual(self.sim.outlook.watches[0]["probs"]["tor2"], 90)
        self.assertTrue(self.sim.outlook.mcds[0]["manual"])
        self.assertEqual([p["kind"] for p in self.gen.products], ["FFA", "OUTLOOK"])
        self.assertIn("MODERATE RISK", self.gen.products[1]["text"])
        self.gen.step(600.0 + 999999.0)
        self.assertFalse(any(p["active"] for p in self.gen.products))

    def test_automatic_warnings_leave_a_hand_flash_flood_warning_alone(self):
        self.gen.issue(self.draft(product="FFW", tags={}, minutes=180))
        s = dict(storm=1, x=self.x * 1000, y=self.y * 1000, cx=self.x * 1000, cy=self.y * 1000, tx=self.x * 1000, ty=self.y * 1000,
                 vx=14.0, vy=6.0, wind=30.0, hail=1.0, vrot=0.0, twind=0.0, tornado=False, observed=False, sev_obs=False, report=None)
        self.sim.warnings._carry_on("SVR", s, [], 700.0, 700.0)        # no KeyError on the FFW's kind
        self.assertIn("FFW", wa.COLORS)
        text = self.sim.warnings.placefile(self.sim.proj, self.sim.start_ms / 1000.0, 1.0)
        self.assertIn(wg.UNOFFICIAL, text)


if __name__ == "__main__":
    unittest.main()
