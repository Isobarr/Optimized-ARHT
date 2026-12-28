"""The loop maker (loops.py) on made-up volumes: a round storm that moves east at 20 m/s past a radar."""
import datetime as dt
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arhtmodelviewer import geo, loops

V, STEP, N = 20.0, 120, 8                                                    # m/s, s, scans
T0 = dt.datetime(2026, 5, 20, 20, 0, 0, tzinfo=dt.timezone.utc)
SITE = (35.3, -97.5)
PROJ = geo.Lambert(35.0, -97.5)
X0, Y0 = -30000.0, 60000.0                                                   # the storm at the first scan, m on the map


def storm(k):
    return X0 + V * STEP * k, Y0


def volume(data, top=99.0, moments=None):
    k = int(data)
    az = np.arange(720) * 0.5 + 0.25
    r = 2125.0 + 250.0 * np.arange(600)
    A, R = np.meshgrid(np.radians(az), r, indexing="ij")
    sx, sy = (float(np.ravel(q)[0]) for q in PROJ.fwd(np.array([SITE[0]]), np.array([SITE[1]])))
    x, y = storm(k)
    d = np.hypot(sx + R * np.sin(A) - x, sy + R * np.cos(A) - y)
    ref = np.where(d < 12000.0, 60.0 - d / 400.0, np.nan).astype(np.float32)
    m = {"REF": ref, "VEL": np.where(np.isfinite(ref), 25.0, np.nan).astype(np.float32)}
    return {"sweeps": {1: {"elev": 0.5, "az": az, "moments": m, "site": SITE, "gates": {q: (2125, 250) for q in m}}}}


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name) / "run"
        (self.run_dir / "KTLX").mkdir(parents=True)
        for k in range(N):
            (self.run_dir / "KTLX" / f"KTLX{T0 + dt.timedelta(seconds=k * STEP):%Y%m%d_%H%M%S}_V06").write_bytes(str(k).encode())
        pts = [[k * STEP, *storm(k)] for k in range(2, 6)]
        (self.run_dir / "state.json").write_text(json.dumps({
            "settings": {"map": {"lat0": 35.0, "lon0": -97.5}}, "start_ms": T0.timestamp() * 1000,
            "tornado_tracks": [{"id": 7, "ef": 2, "pts": pts}]}))
        for p in (patch.object(loops.level2, "read_volume", volume), patch.object(loops, "OUT", Path(self.tmp.name) / "out")):
            p.start()
            self.addCleanup(p.stop)

    def make(self, products=("BR",), **kw):
        a = dict(tilt=0.5, first=None, last=None, box={"cx": 0.0, "cy": 60.0, "w": 100.0}, size=(480, 320), tracks=False)
        return loops.make(self.run_dir, "KTLX", [(p, None) for p in products], **{**a, **kw})

    @staticmethod
    def centre(im):
        """The echo's middle (px): the red and yellow of the storm, not the map's gray."""
        a = np.asarray(im).astype(int)
        m = (a[..., 0] > 150) & (a[..., 2] < 60)
        m[:40] = False
        y, x = np.nonzero(m)
        return x.mean(), y.mean()

    def test_the_map_view_stays_and_the_storm_crosses_it(self):
        pics = self.make(frames_only=True)
        self.assertEqual(len(pics), N)
        a, b = self.centre(pics[0]), self.centre(pics[-1])
        self.assertAlmostEqual(b[0] - a[0], V * STEP * (N - 1) / (100000.0 / 480), delta=4)
        self.assertAlmostEqual(b[1], a[1], delta=2)

    def test_following_keeps_the_storm_in_the_middle_from_any_scan(self):
        for follow, box, at in (("storm", storm(0), 0.0), ("storm", storm(6), 6.0 * STEP), (7, (0.0, 0.0), None)):
            pics = self.make(frames_only=True, follow=follow, at=at, box={"cx": box[0] / 1000, "cy": box[1] / 1000, "w": 100.0})
            for im in pics:
                x, y = self.centre(im)
                self.assertAlmostEqual(x, 240, delta=5, msg=str(follow))
                self.assertAlmostEqual(y, 160, delta=5, msg=str(follow))

    def test_a_storm_picked_outside_the_loop_is_followed_into_it(self):
        names = sorted(p.name for p in (self.run_dir / "KTLX").iterdir())
        x, y = storm(0)
        pics = self.make(frames_only=True, first=names[4], follow="storm", at=0.0, box={"cx": x / 1000, "cy": y / 1000, "w": 100.0})
        self.assertEqual(len(pics), 4)
        for im in pics:
            self.assertAlmostEqual(self.centre(im)[0], 240, delta=5)

    def test_smooth_motion_carries_the_echo_between_scans(self):
        pics = self.make(frames_only=True, smooth=True, fps=40, scan_ms=250)
        self.assertEqual(len(pics), (N - 1) * 10 + 1)
        x = np.array([self.centre(im)[0] for im in pics])
        self.assertGreater(np.diff(x).min(), -0.7)                           # never back
        self.assertLess(np.diff(x).max(), 2.5)                               # nor a jump: 1.15 px a frame

    def test_products_share_the_picture_or_take_turns(self):
        side = self.make(("BR", "BV"), frames_only=True)
        self.assertEqual((len(side), side[0].size), (N, (480, 320)))
        a = np.asarray(side[3]).astype(int)
        self.assertGreater((a[40:, :240].max(-1) > 200).sum(), 200)
        self.assertGreater((a[40:, 240:].max(-1) > 100).sum(), 200)
        self.assertFalse((a[40:, :236] == a[40:, 244:480]).all())
        self.assertEqual(len(self.make(("BR", "BV"), frames_only=True, turns=True)), 2 * N)

    def test_a_1990s_radar_whose_doppler_gates_start_behind_it(self):
        def legacy(data, top=99.0, moments=None):
            v = volume(data, top, moments)
            v["sweeps"][1]["gates"] = {"REF": (0, 250), "VEL": (-375, 250)}
            return v
        with patch.object(loops.level2, "read_volume", legacy):
            self.assertEqual(len(self.make(("BR", "BV"), frames_only=True)), N)

    def test_no_storm_there_and_too_long_a_gif_say_so(self):
        with self.assertRaisesRegex(ValueError, "no storm"):
            self.make(follow="storm", at=0.0, box={"cx": 200.0, "cy": -150.0, "w": 100.0})
        with patch.object(loops, "GIF_FRAMES", 20), self.assertRaisesRegex(ValueError, "too many"):
            self.make(smooth=True, fps=50)

    def test_a_gif_and_a_cancelled_loop(self):
        from PIL import Image
        out = self.make(("BR", "BV"), fmt="gif", scan_ms=250)
        with Image.open(out) as im:
            self.assertEqual((im.n_frames, im.size, im.info["duration"]), (N, (480, 320), 250))
        with self.assertRaises(loops.Cancelled):
            self.make(fmt="gif", smooth=True, cancelled=lambda: True)
        self.assertEqual([p.name for p in loops.OUT.iterdir()], [out.name])   # nothing half made stays

    @unittest.skipUnless(loops.ffmpeg_path(), "needs ffmpeg")
    def test_an_mp4_at_60_fps(self):
        out = self.make(fmt="mp4", smooth=True, fps=60, scan_ms=250)
        said = subprocess.run([loops.ffmpeg_path(), "-i", str(out), "-f", "null", "-"], capture_output=True, text=True).stderr
        self.assertIn("480x320", said)
        self.assertIn("60 fps", said)
        self.assertRegex(said, rf"frame= *{(N - 1) * 15 + 1 + 60}\b")

    def test_the_tornadoes_a_loop_can_follow(self):
        self.assertEqual([t["id"] for t in loops.tornadoes(self.run_dir)], [7])
        self.assertEqual(loops.tornadoes(self.run_dir)[0]["from"], "20:04Z")


if __name__ == "__main__":
    unittest.main()
