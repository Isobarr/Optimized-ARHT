"""The radar products' hail and TVS icons: what the page is given to draw (warnings_auto.hail_json, sim.rotation_icons)."""
import types
import unittest

import numpy as np

from arhtmodelviewer.rotation import RotationFinder
from arhtmodelviewer.sim import Simulation
from arhtmodelviewer.warnings_auto import HAIL_SEP, WarningCenter


def center(storms):
    c = WarningCenter(types.SimpleNamespace(settings={}))
    c.last_storms = storms
    return c


def core(storm, x, size):
    return dict(storm=storm, hx=x, hy=0.0, hail_radar=size, dbz=60.4)


def rotation(**kw):
    c = dict(id=1, x=0.0, y=0.0, vrot=16.0, raw=16.0, uh=200.0, w=5.0, cyc=1, t0=0.0, seen=300.0, lost=0.0, age=300.0,
             peak=20.0, hist=[[0, 0, 0, 31.0]], state="rotation", tor=None)
    c.update(kw)
    return c


def icons(items, radar=()):
    finder = RotationFinder()
    finder.items = items
    return Simulation.rotation_icons(types.SimpleNamespace(rotations=finder, _tor_radar=dict(radar)))


class HailIcons(unittest.TestCase):
    def test_one_icon_per_core_the_biggest_and_none_without_hail(self):
        got = center([core(1, 0.0, 1.0), core(2, HAIL_SEP / 2, 2.5), core(3, 3 * HAIL_SEP, 0.75),
                      core(4, 9 * HAIL_SEP, 0.0)]).hail_json()
        self.assertEqual([(h["storm"], h["size"]) for h in got], [(2, 2.5), (3, 0.75)])

    def test_the_icon_sits_on_the_window_s_hail_core(self):
        z = np.arange(250.0, 14000.0, 500.0)
        dbz = np.full((len(z), 40, 40), 10.0, np.float32)
        dbz[:, 22, 31] = 65.0
        c = center([])
        c._hail_levels = lambda z_h: (4000.0, 7000.0, (z > 5500) & (z < 8500))
        import cupy as cp
        f = types.SimpleNamespace(dbz=cp.asarray(dbz), wc=cp.full(dbz.shape, 45.0, cp.float32))
        size, at = c._hail(f, (slice(10, 35), slice(12, 38)), z, 65.0)
        self.assertEqual(at, (22, 31))
        self.assertGreaterEqual(size, 1.75)


class TvsIcons(unittest.TestCase):
    def test_types_follow_gr_mda(self):
        self.assertEqual(icons([rotation(vrot=8.0)])[0]["type"], "aloft")
        self.assertEqual(icons([rotation()])[0]["type"], "low")
        self.assertEqual(icons([rotation(vrot=8.0, tor=3)], {3: {"cc": 0.95}})[0]["type"], "low")
        self.assertEqual(icons([rotation(tor=3)], {3: {"cc": 0.60}})[0]["type"], "tds")

    def test_anticyclonic_rotation_has_no_icon(self):
        self.assertEqual(icons([rotation(cyc=-1, peak=25.0, state="anticyclonic")]), [])


if __name__ == "__main__":
    unittest.main()
