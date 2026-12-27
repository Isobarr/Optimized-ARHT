"""The debris signature: its shape (radar._debris_shape, DebrisGrid) and what makes one."""
import types
import unittest

import cupy as cp
import numpy as np

from arhtmodelviewer import geo, radar as rd

PROJ = geo.Lambert(35.2, -97.6)


def fields(tors, dx=1000.0, n=60, latlon=None, landcover=None):
    """A flat 45 dBZ rain field with ``tors`` in it, ready for sample_cut."""
    z_h = np.linspace(100.0, 14500.0, 30).astype(np.float32)
    full = lambda v: cp.full((30, n, n), v, cp.float32)      # noqa: E731
    z = 10.0 ** 4.5
    f = rd.PatchRadarFields.__new__(rd.PatchRadarFields)
    f.__dict__.update(patch_id=0, dx=dx, x0=-n * dx / 2, y0=-n * dx / 2, nx=n, ny=n, nz=30, z_h=cp.asarray(z_h), ztop=15000.0,
                      zh=full(z), zv=full(z), rz=full(0.99 * z), kdp=full(0), vt=full(0), uc=full(5), vc=full(5), wc=full(0),
                      tke=None, ahi=full(0), dh=full(0), hgt=None, vrot=None, cyc=1.0, clouds=[], debris=[])
    f.finish(types.SimpleNamespace(z_h=z_h, clock=0.0, latlon=latlon, landcover=landcover), tors)
    return f


def tornado(shape=1, a=0.6, x=0.0, y=0.0, **kw):
    return rd.Tornado(x, y, s=a, ve=35 + 45 * a, a=a, g=1.0, shape=shape, seen=600.0, **kw)


def lowest_cc(f, kind="wsr88d", km=40.0):
    lat, lon = (float(np.ravel(v)[0]) for v in PROJ.inv(np.array([0.0]), np.array([-km * 1000.0])))
    r = rd.Radar("KTST", lat, lon, kind=kind)
    cut = next(c for c in r.cuts if c.kind in ("surv", "both"))
    g = int((km * 1000.0 - cut.first) / cut.gate)
    d = cp.asnumpy(rd.sample_cut(r, cut, PROJ, [f])["RHO"])
    w = int(2000.0 / cut.gate)
    return float(np.concatenate([d[-6:], d[:6]])[:, g - w:g + w].min())


class DebrisShape(unittest.TestCase):
    def outline(self, shape):
        d = fields([tornado(shape)]).debris[0]
        X = d.x0 + (np.arange(d.nx) + 0.5) * d.dx
        Y = d.y0 + (np.arange(d.ny) + 0.5) * d.dx
        return cp.asnumpy(d.a[0, ..., 1]) > 0.3, np.hypot(X[None], Y[:, None]), np.arctan2(Y[:, None], X[None])

    def test_no_two_are_alike_and_none_is_a_square_or_a_disc(self):
        masks = [self.outline(k) for k in (11, 222, 3333, 44444)]
        for m, r, th in masks:
            far = [r[m & (np.abs(th - a) < np.pi / 8)].max(initial=0.0) for a in np.arange(-0.75, 1.0, 0.25) * np.pi]
            self.assertGreater(max(far) / max(min(far), 125.0), 1.35, "its reach differs from side to side")
            self.assertLess(r[m].max(), rd.DEBRIS_REACH)
            self.assertGreater(m.sum() * 0.125 ** 2, 0.4)                         # km2
        a, b = masks[0][0], masks[1][0]
        self.assertLess((a & b).sum() / (a | b).sum(), 0.85)

    def test_the_radar_sees_the_cc_drop_and_a_dow_does_not(self):
        f = fields([tornado(5)])
        self.assertLess(lowest_cc(f), rd.TDS_CC)
        self.assertGreater(lowest_cc(f, "dow", 15.0), 0.9)
        self.assertGreater(lowest_cc(fields([])), 0.9)

    def test_nothing_is_lofted_from_open_water(self):
        sea = types.SimpleNamespace(debris_load=lambda a, b: np.full(a.shape, 0.08), category=lambda a, b: np.full(a.shape, rd.WATER))
        self.assertGreater(lowest_cc(fields([tornado(5)], latlon=lambda x, y: (x, y), landcover=sea)), 0.9)

    def test_the_two_grids_of_a_nest_edge_share_it(self):
        hole = (-20000.0, -20000.0, 500.0, 20000.0, 1, 9, 0.0, 1000.0)
        whole = float(fields([tornado(5)]).debris[0].a[..., 0].sum())
        coarse, fine = fields([tornado(5)]), fields([tornado(5)])
        rd._crossfade(coarse, [hole], None)
        rd._crossfade(fine, [], hole)
        self.assertAlmostEqual(sum(float(f.debris[0].a[..., 0].sum()) for f in (coarse, fine)) / whole, 1.0, places=3)


class WhatConfirmsATornado(unittest.TestCase):
    def follow(self, radar_vrot):
        """A weak tornado followed for 15 min, the radar measuring ``radar_vrot`` m/s of rotation at it."""
        tr = rd.TornadoTracker()
        for t in np.arange(0.0, 900.0, 30.0):
            tr.update(float(t), [dict(x=0.0, y=0.0, s=0.05, ve=37.0, vrot=15.0)])
            if radar_vrot >= rd.STRONG_ROT:
                tr.items[0].rot_t = float(t)
        return tr.items[0], float(t)

    def test_very_strong_rotation_confirms_it_and_brings_a_cc_drop(self):
        weak, t = self.follow(15.0)
        self.assertFalse(weak.radar_confirmed(t))
        self.assertEqual(fields([weak]).debris, [])
        strong, t = self.follow(rd.STRONG_ROT)
        self.assertTrue(strong.radar_confirmed(t))
        self.assertFalse(strong.radar_confirmed(t + rd.RADAR_CONFIRM_FOR + 1.0))
        self.assertLess(lowest_cc(fields([strong])), rd.TDS_CC)

    def test_a_debris_signature_confirms_it(self):
        c = tornado(5)
        self.assertFalse(c.radar_confirmed(100.0))
        c.tds_t = 90.0
        self.assertTrue(c.radar_confirmed(100.0))


if __name__ == "__main__":
    unittest.main()
