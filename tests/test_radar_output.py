import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer
import cupy as cp
import numpy as np
from arhtmodelviewer import radar as rd
from arhtmodelviewer.sim import Simulation


def sweep(kind='both', alias=False, radar_kind='wsr88d', far=False):
    r = rd.Radar('KTLX', 35.3, -97.3, alias=alias, kind=radar_kind)
    cut = rd.Cut(.5, kind, 1.0, nyquist=28.0, super_res=True, n_ref=12, n_dop=8, n_far=16, radials=4)
    rng = np.random.default_rng(41)
    shape = (4, 16 if far else 12)
    data = {m: cp.asarray(rng.uniform(lo, hi, shape).astype('f'))
            for m, lo, hi in [('REF', -40, 90), ('VEL', -180, 180), ('SW', 0, 90),
                              ('ZDR', -5, 10), ('RHO', .2, 1.1), ('PHI', 0, 360)]}
    data.update(_has=cp.asarray(rng.random(shape)>.1), _contam=cp.asarray(rng.random(shape)>.8),
                _rf=cp.asarray(rng.random(shape)>.7), _ngate=12)
    sim = Simulation.__new__(Simulation)
    sim.proj = SimpleNamespace(convergence=lambda lon: 2.7)
    sim.diag = {'rm': (11.3, -4.2)}
    sim.env = SimpleNamespace(storm_motion=(11.3, -4.2))   # the storm-relative motion, on the grid
    return sim, r, cut, data


class RadarOutputTests(unittest.TestCase):
    def test_scan_offsets_are_cached_without_changing_times(self):
        sim = Simulation.__new__(Simulation)
        for vcp, kind in ((212, 'wsr88d'), (215, 'cband'), (212, 'tdwr')):
            r = rd.Radar('TEST', 35, -97, vcp=vcp, kind=kind)
            acc, want = 0.0, []
            for cut in r.cuts:
                want.append(acc); acc += cut.seconds
            got = sim._cut_offsets(r)
            self.assertEqual(tuple(got), tuple(want))
            self.assertIs(got, sim._cut_offsets(r), 'do not rebuild the same scan schedule every timestep')
            self.assertEqual(r.volume_seconds, sum(c.seconds for c in r.cuts))

    def test_display_reuses_export_codes_with_identical_bytes_and_metadata(self):
        for kind, alias, radar_kind, far in itertools.product(
                ('surv', 'dop', 'both'), (False, True), ('wsr88d', 'tdwr', 'cband'), (False, True)):
            with self.subTest(kind=kind, alias=alias, radar=radar_kind, far=far):
                sim, r, cut, data = sweep(kind, alias, radar_kind, far)
                sim._store_display(r, cut, data, 12345)
                want = dict(r.latest)
                r.latest = {}
                enc = rd.encode(r, cut, data)
                with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
                    sim._store_display(r, cut, data, 12345, encoded=enc)
                self.assertEqual(want.keys(), r.latest.keys())
                for moment, (meta, arr) in want.items():
                    self.assertEqual(r.latest[moment][0], meta)
                    np.testing.assert_array_equal(r.latest[moment][1], arr, err_msg=moment)
                expected_transfers = int(kind in ('dop', 'both')) + int(far and kind in ('surv', 'both'))
                self.assertEqual(transfer.call_count, expected_transfers)



class ClutterNoiseTests(unittest.TestCase):
    def test_a_legacy_radar_displays_its_1_km_reflectivity_gates(self):
        # Atmos-WRF 1.2's legacy WSR-88D path, fitted into OARHT's export-reusing display (merge 2026-11-07)
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                sim, r, cut, data = sweep('surv', radar_kind='legacy')
                sim._store_display(r, cut, data, 12345, encoded=rd.encode(r, cut, data) if encoded else None)
                has = data['_has'] & (data['REF'] >= r.floor_dbz)
                has = has | (data['_has'] & data['_contam'])
                ref, rh = rd.legacy_ref(data['REF'][:, :12], has[:, :12])
                want = cp.asnumpy(cp.where(rh, cp.clip(cp.rint(ref * 2 + 66), 2, 255), 0).astype(cp.uint8))
                meta, arr = r.latest['REF']
                np.testing.assert_array_equal(arr, want)
                self.assertEqual((meta['ngate'], meta['first'], meta['gate']),
                                 (want.shape[1], rd.LEGACY_REF_FIRST, cut.gate * rd.LEGACY_REF_GATES))

    def test_fused_noise_kernels_match_the_separate_operations_bit_for_bit(self):
        # as in a run: gpuwm's compiler hook is installed (it makes CuPy drop ElementwiseKernel options)
        import gpuwm.cuda_subnormals
        gpuwm.cuda_subnormals.install()
        sk = cp.asarray(np.linspace(0.1, 72, 97), dtype=cp.float32)[None, :]
        az = cp.asarray(np.radians((np.arange(64) + .5) * 360 / 64), dtype=cp.float32)[:, None]
        x, y = sk * cp.sin(az), sk * cp.cos(az)
        gi, gj = cp.arange(64)[:, None], cp.arange(97)[None, :]

        def outputs():
            out = []
            for seed in (0, 731, 2**31 - 1, 2**31 + 500):
                out += [rd._hash01(gi + 0 * gj, gj + 0 * gi, seed, cp),
                        rd._hash01(cp.floor(x / 0.25), cp.floor(y / 0.25), seed, cp),
                        rd._fbm(x, y, seed, 3, cp), rd._fbm(-x / 2.2 - 50.3, y / 2.2, seed + 7, 2, cp)]
            return out
        fused = outputs()
        with patch.object(rd, '_fused', return_value=False):
            plain = outputs()
        for f, p in zip(fused, plain):
            self.assertEqual(f.dtype, p.dtype)
            self.assertTrue(bool(cp.array_equal(f, p)))



def clear_air_outside_float64(acc, radar, cut, proj, az0_deg, wind):
    """_clear_air_outside before range pruning and float32 (every gate, float64): the reference."""
    import math
    z0 = rd.clear_air_z0(radar)
    nrad, ngate = acc.shape[:2]
    out = ~(acc[..., 0] > 0)
    zw, ug, vg = (np.asarray(a, dtype=np.float64) for a in wind)
    R = cut.first + np.arange(ngate) * cut.gate
    conv = math.radians(float(proj.convergence(radar.lon)))
    azg = cp.asarray(np.radians(az0_deg + (np.arange(nrad) + 0.5) * 360.0 / nrad) - conv)[:, None]
    sa, ca = cp.sin(azg), cp.cos(azg)
    for off in rd.SUB_OFFSETS:
        el = math.radians(cut.elev + off * radar.beamwidth)
        h = np.sqrt(R * R + rd.KE_RE ** 2 + 2.0 * R * rd.KE_RE * math.sin(el)) - rd.KE_RE + radar.tower_m
        s = rd.KE_RE * np.arcsin(np.clip(R * math.cos(el) / (rd.KE_RE + h), -1.0, 1.0))
        ce = np.cos(el + s / rd.KE_RE)
        hc, sc = cp.asarray(h)[None, :], cp.asarray(s)[None, :]
        Za = rd.clear_air_z(z0, rd.CLEAR_AIR_TOP, hc, radar.x + sc * sa, radar.y + sc * ca, cp) * out
        va = cp.asarray(np.interp(h, zw, ug) * ce)[None, :] * sa + cp.asarray(np.interp(h, zw, vg) * ce)[None, :] * ca
        wa = (math.exp(-rd.TWO_WAY * off * off) * Za).astype(cp.float32)
        acc[..., 8] += wa
        acc[..., 9] += wa * va


class BloomTests(unittest.TestCase):
    """The echo around a radar without storms (add_contamination)."""
    @staticmethod
    def scan(run=1, t=600., kind='surv', elev=.5, amount=1., storm=None, icao='KILX', radar_kind='wsr88d'):
        r = rd.Radar(icao, 40.15, -89.34, clear_air=amount, kind=radar_kind)
        cut = rd.Cut(elev, kind, 1.0, nyquist=28.0, super_res=True)
        shape = (720, 1000)
        d = {m: cp.zeros(shape, 'f') for m in ('REF', 'VEL', 'SW', 'ZDR', 'RHO')}
        d['REF'][:] = -99.; d['_has'] = cp.zeros(shape, bool)
        if storm:
            d['REF'][100:200, 60:160] = storm; d['RHO'][100:200, 60:160] = .98; d['_has'][100:200, 60:160] = True
        rd.add_contamination(r, cut, d, t, (4., 7.), run=run)
        return {k: cp.asnumpy(v) for k, v in d.items()}

    def test_every_run_and_radar_has_its_own_pattern_and_a_scan_repeats_exactly(self):
        blur = lambda d: d['_has'][:, :240].reshape(36, 20, 12, 20).mean((1, 3)).ravel()
        a, same, later = self.scan(), self.scan(), self.scan(t=660.)
        np.testing.assert_array_equal(a['REF'], same['REF'])
        self.assertLess((a['_has'] & later['_has']).sum() / a['_has'].sum(), .9, 'the dashes are new every scan')
        self.assertGreater(np.corrcoef(blur(a), blur(later))[0, 1], .9, 'in the same places')
        for other in (self.scan(run=2), self.scan(icao='KLVX')):
            self.assertLess(np.corrcoef(blur(a), blur(other))[0, 1], .9)

    def test_it_is_dense_by_the_radar_ragged_with_range_and_uneven_by_direction(self):
        covers = []
        for run in range(1, 9):
            h = self.scan(run=run)['_has']
            near, mid, far = h[:, 5:30].mean(), h[:, 80:160].mean(), h[:, 400:].mean()
            self.assertGreater(near, mid); self.assertGreater(mid, far); self.assertLess(far, .01)
            by = h[:, 60:240].reshape(24, 30, 180).mean((1, 2))
            self.assertGreater(by.max(), 1.5 * by.min())
            # dashes: gates switch on and off less often along the beam than across it
            m = h[:, 40:120]
            self.assertGreater((m[1:] ^ m[:-1]).mean(), 1.3 * (m[:, 1:] ^ m[:, :-1]).mean())
            covers.append(mid)
        self.assertGreater(max(covers), 1.5 * min(covers), 'quiet radars and busy ones')

    def test_it_shrinks_with_tilt_and_turns_off(self):
        n = [self.scan(elev=e)['_has'].sum() for e in (.5, 1.8, 6.)]
        self.assertGreater(n[0], n[1]); self.assertGreater(n[1], n[2])
        self.assertEqual(self.scan(amount=0.)['_has'].sum(), 0)
        self.assertLess(self.scan(kind='dop')['_has'].sum(), n[0])

    def test_a_storm_keeps_its_own_echo_and_clutter_is_marked(self):
        for run in range(1, 6):
            d = self.scan(run=run, storm=35.)
            box = np.s_[100:200, 60:160]
            self.assertTrue((d['REF'][box] == 35.).all()); self.assertTrue((d['RHO'][box] > .97).all())
            self.assertFalse(d['_clutter'][box].any())
            self.assertTrue((d['_clutter'] | (d['REF'] < 34.) | (d['RHO'] > .97)).all(), 'low CC in strong echo is marked as clutter')


class ClearAirTests(unittest.TestCase):
    def test_pruned_float32_clear_air_matches_the_full_float64_layer(self):
        proj = SimpleNamespace(convergence=lambda lon: 0.5)
        wind = (np.array([0., 1500., 4000., 1e4]), np.array([3., 12., 18., 25.]), np.array([8., 10., -2., 5.]))
        rng = np.random.default_rng(4)
        for kind, elev in (('wsr88d', 0.5), ('wsr88d', -0.3), ('wsr88d', 19.5), ('tdwr', 0.1)):
            r = rd.Radar('KTLX', 35.3, -97.3, kind=kind)
            cut = rd.Cut(elev, 'both', 1.0, nyquist=28.0, super_res=True)
            acc0 = cp.asarray(rng.uniform(0, 1, (360, 1832, 10)).astype(np.float32))
            acc0[..., 0] = cp.asarray((rng.random((360, 1832)) < 0.3) * rng.uniform(.1, 1, (360, 1832))).astype(cp.float32)
            acc0[..., 8:] = 0.0
            ref, got = acc0.copy(), acc0.copy()
            clear_air_outside_float64(ref, r, cut, proj, 0.0, wind)
            rd._clear_air_outside(got, r, cut, proj, 0.0, wind)
            with self.subTest(kind=kind, elev=elev):
                # channels 0-7 untouched, and gates without clear air left exactly as they were
                self.assertTrue(bool(cp.array_equal(got[..., :8], acc0[..., :8])))
                self.assertTrue(bool(cp.array_equal(got[..., 8] == 0, ref[..., 8] == 0)))
                w, wr = got[..., 8], ref[..., 8]
                m = wr > 0
                if bool(m.any()):
                    self.assertLess(float(cp.abs(10 * cp.log10(w[m] / wr[m])).max()), 1e-3)   # dB
                    self.assertLess(float(cp.abs(got[..., 9] - ref[..., 9]).max()), 1e-4 * float(cp.abs(ref[..., 9]).max()) + 1e-12)




class CompressionWorkerTests(unittest.TestCase):
    def test_level2_workers_follow_the_usable_cpus_and_stay_small_on_the_cpu_backend(self):
        from arhtmodelviewer import backend, level2
        cases = [(False, 32, 12), (False, 8, 6), (False, 3, 2), (True, 8, 2), (True, 32, 2)]
        for cpu, usable, want in cases:
            with patch.object(backend, 'is_cpu', return_value=cpu),                     patch('arhtmodelviewer.cpu.usable_cpus', return_value=usable):
                self.assertEqual(level2._compression_workers(), want, (cpu, usable))


if __name__ == '__main__':
    unittest.main()


def spike_ray(cores, kind="wsr88d", elev=4.0, wavelength=None):
    """three_body_spikes on one radial with hail cores (range km, peak dBZ, hail mm, width km); its outputs (host),
    the gates' ranges (km), the core gates and the radar's detection threshold."""
    r = rd.Radar("KTLX", 35.3, -97.3, kind=kind)
    lam = wavelength or {"wsr88d": 0.1071, "cband": 0.0532, "tdwr": 0.0532, "dow": 0.0318}[kind]
    gate = 250.0
    ng = 640
    cut = rd.Cut(elev, "both", 20.0, 28.0, True, first=2000.0, gate=gate, n_ref=ng, wavelength=lam)
    rr = 2000.0 + np.arange(ng) * gate
    zdb, dh = np.full(ng, -99.0), np.zeros(ng)
    for rk, zc, dmm, wk in cores:
        c = np.abs(rr - rk * 1000.0) < wk * 500.0
        zdb[c] = np.maximum(zdb[c], zc - 6.0 * ((rr[c] - rk * 1000.0) / (wk * 500.0)) ** 2)
        dh[c] = dmm
    Z = cp.asarray(10.0 ** (0.1 * zdb[None]), dtype=cp.float32)
    ahi = cp.asarray(np.where(dh > 0, (10.0 ** (0.1 * zdb) / 1e6) ** 0.6, 0.0)[None], dtype=cp.float32)
    kdp = cp.zeros_like(Z)
    pia_h, pia_dp = rd.path_attenuation(kdp, ahi, lam, gate)
    sp = rd.three_body_spikes(cut, r, Z, cp.full(Z.shape, 10.0, cp.float32), cp.full(Z.shape, 3.0, cp.float32),
                              cp.asarray(dh[None], dtype=cp.float32), ahi, kdp, pia_h, pia_dp)
    out = None if sp is None else {k: v.get()[0] for k, v in sp.items()}
    sens = r.sens_50km + 20.0 * np.log10(rr / 50000.0) + rd.SNR_THRESHOLD
    return out, rr / 1000.0, dh > 0, sens


class ThreeBodySpikeTests(unittest.TestCase):
    def test_a_hail_core_throws_a_spike_downrange_with_high_zdr_low_cc_and_inbound_velocity(self):
        sp, rk, core, sens = spike_ray([(60.0, 65.0, 40.0, 4.0)])
        zh, zv = sp["zh"], sp["zv"]
        on = zh > 0
        self.assertFalse(on[rk < 60.0].any(), "nothing in front of the core")
        first = rk[on].min()
        self.assertGreater(first - 60.0, 3.0, "the ground answers no sooner than the core's height")
        g0 = int(np.argmax(on))
        g = g0 + 2
        self.assertGreater(10 * np.log10(zh[g] / zv[g]), 3.0)
        self.assertLess(sp["rz"][g] / np.sqrt(zh[g] * zv[g]), 0.85)
        self.assertLess(sp["vz"][g] / zh[g], 10.0 - 10.0, "the falling stones: inbound of the core's +10 m/s")
        far = g0 + 60
        self.assertLess(10 * np.log10(zh[far] / zv[far]), 10 * np.log10(zh[g] / zv[g]), "ZDR falls along it")
        self.assertLess(zh[far], zh[g], "it fades outward")
        seen = (10 * np.log10(np.maximum(zh, 1e-10)) > sens) & ~core
        self.assertGreater(seen.sum() * 0.25, 4.0, "a 65 dBZ core of 4 cm hail: a spike seen for km")

    def test_no_spike_without_hail_or_from_weak_cores(self):
        self.assertIsNone(spike_ray([(60.0, 65.0, 0.0, 4.0)])[0], "rain: no hail size")
        self.assertIsNone(spike_ray([(60.0, rd.TBSS_ZMIN - 2.0, 20.0, 4.0)])[0])

    def test_bigger_hail_and_stronger_cores_throw_stronger_longer_spikes(self):
        peak, length = [], []
        for zc, d in ((58.0, 15.0), (63.0, 30.0), (68.0, 50.0)):
            sp, rk, core, sens = spike_ray([(60.0, zc, d, 4.0)])
            zdb = 10 * np.log10(np.maximum(sp["zh"], 1e-10))
            peak.append(zdb.max())
            length.append(((zdb > sens) & ~core).sum())
        self.assertTrue(peak[0] + 5 < peak[1] < peak[2] - 5, peak)
        self.assertTrue(length[0] < length[1] < length[2], length)

    def test_each_hail_core_on_a_radial_throws_its_own_spike(self):
        one, rk, _, _ = spike_ray([(40.0, 66.0, 40.0, 3.0)])
        two, _, _, _ = spike_ray([(40.0, 66.0, 40.0, 3.0), (90.0, 66.0, 40.0, 3.0)])
        self.assertTrue(np.allclose(one["zh"][rk < 85.0], two["zh"][rk < 85.0], rtol=1e-4, atol=1e-6))
        later = (rk > 90.0) & (rk < 100.0)
        self.assertGreater(two["zh"][later].max(), 10.0 * one["zh"][later].max(), "the far core's own spike")

    def test_shorter_wavelengths_lose_the_spike_to_attenuation(self):
        s = spike_ray([(40.0, 66.0, 40.0, 4.0)], "wsr88d")[0]["zh"].max()
        x = spike_ray([(40.0, 66.0, 40.0, 4.0)], "dow")[0]["zh"].max()
        self.assertGreater(10 * np.log10(s / x), 6.0)


class AttenuationTests(unittest.TestCase):
    def test_shorter_wavelengths_attenuate_more_and_shadow_what_is_behind_a_core(self):
        ng = 200
        kdp = np.zeros((1, ng), np.float32)
        ahi = np.zeros((1, ng), np.float32)
        kdp[0, 80:100] = 2.0
        ahi[0, 90:100] = 2.0
        pia = {}
        for lam in (0.1071, 0.0532, 0.0318):
            h, d = rd.path_attenuation(cp.asarray(kdp) * (0.1071 / lam), cp.asarray(ahi), lam, 250.0)
            h, d = h.get()[0], d.get()[0]
            self.assertEqual(h[:80].max(), 0.0, "nothing lost in front of the core")
            self.assertTrue(np.all(np.diff(h) >= -1e-6))
            self.assertAlmostEqual(h[150], h[199], places=4)
            self.assertGreater(d[150], 0.0)
            pia[lam] = h[150]
        self.assertTrue(pia[0.1071] < 1.5 < pia[0.0532] < pia[0.0318], pia)


class AntennaTests(unittest.TestCase):
    def test_sidelobes_follow_the_dish(self):
        levels = {}
        for kind in ("wsr88d", "tdwr", "cband", "dow"):
            th, fh, fv, null = rd.antenna_pattern(kind)
            levels[kind] = 20 * np.log10(np.abs(fh[th > null]).max())
            off, wh, wv, wx = rd.antenna_sidelobes(kind)
            self.assertTrue(np.all(np.abs(off) > null))
            self.assertTrue(np.all(wx <= np.sqrt(wh * wv) + 1e-12), "the H-V correlation of the lobes, at most 1")
            kh, _, _ = rd.sidelobe_kernels(kind, 720, 0.5, rd.BEAMWIDTH)
            self.assertEqual(float(kh[0]), 0.0, "the main lobe is _beam_width's")
        self.assertLess(levels["wsr88d"], -28.0)
        self.assertTrue(levels["dow"] > levels["cband"] > levels["wsr88d"], levels)

    def test_an_intense_core_shows_weakly_at_neighbouring_azimuths_with_its_velocity(self):
        r = rd.Radar("DOW7", 35.3, -97.3, kind="dow")
        cut = r.cuts[0]
        nrad, ng = cut.nrad, 50
        raw = cp.zeros((nrad, ng, rd.NCH), cp.float32)
        raw[100, 20, 1] = raw[100, 20, 2] = 1.0e7          # 70 dBZ on one radial
        raw[100, 20, 3] = 0.98e7
        raw[100, 20, 4] = 1.0e7 * -25.0
        raw[100, 20, 5] = 1.0e7 * 625.0
        acc = cp.zeros_like(raw)
        one = cp.ones((nrad, ng), cp.float32)
        rd.add_azimuth_sidelobes(acc, raw, one, one, one, r, cut)
        z = acc[:, 20, 1].get()
        self.assertLess(float(z[100]), 1.0e-3, "its own radial: the main lobe, _beam_width's")
        k = 103                                             # 1.5 deg off: the first sidelobe
        self.assertTrue(10.0 < z[k] < 1.0e4, z[k])          # 10-40 dBZ out of a 70 dBZ core
        self.assertGreater(z[k], 30.0 * z[115], "the far sidelobes are weaker")
        self.assertAlmostEqual(float(acc[k, 20, 4] / acc[k, 20, 1]), -25.0, places=2)
        self.assertLess(float(acc[k, 21, 1]), 1.0e-3, "other gates untouched")


class PolarimetryTests(unittest.TestCase):
    def test_tables_read_like_rain_snow_and_hail(self):
        from arhtmodelviewer import polarimetry as pol
        zdr = [pol.reading("rain", d)["zdr"] for d in (1.0, 2.0, 3.0)]
        self.assertTrue(0.2 < zdr[0] < zdr[1] < zdr[2] < 3.5, zdr)
        self.assertGreater(pol.reading("rain", 2.0)["rho"], 0.99)
        dry, melting = pol.reading("snow", 4.0, 0.0), pol.reading("snow", 4.0, 0.5)
        self.assertLess(melting["rho"], 0.95)
        self.assertGreater(melting["zdr"], dry["zdr"] + 1.0)
        self.assertGreater(pol.reading("rime", 5.0, 3000.0)["zdr"], 2.0, "small melting hail: big oblate drops")
        self.assertLess(pol.reading("rime", 20.0, 0.0)["rho"], 0.92, "large tumbling hail decorrelates")

    def _column(self, w=0.0, **species):
        z = np.linspace(100.0, 10000.0, 40).astype("f")
        T = (300.0 - 6.5e-3 * z).astype("f")
        col = lambda a: cp.asarray(np.broadcast_to(np.asarray(a, "f")[:, None, None], (40, 1, 2)).copy())   # noqa: E731
        zero = np.zeros(40, "f")
        sp = tuple(col(species.get(n, zero)) for n in ("qr", "nr", "qs", "ns", "qg", "ng"))
        dbz = species.get("dbz")
        out = rd.polarimetric_fields(col(dbz) if dbz is not None else None, col(T), col(1.2 * np.exp(-z / 8500.0)),
                                     sp, None, col(np.full(40, w)), cp.full((1, 2), (300.0 - 273.15) / 6.5e-3, cp.float32),
                                     cp.asarray(z), None)
        zh, zv, rz, kdp, vt, ahi, dh = (a[:, 0, 0].get() for a in out)
        return z, 10 * np.log10(zh / zv), rz / np.sqrt(zh * zv), kdp, ahi, dh

    def test_a_zdr_column_rises_into_an_updraft(self):
        z, zdr, *_ = self._column(w=20.0, qr=np.full(40, 1e-3), nr=np.full(40, 2e3))
        h0 = (300.0 - 273.15) / 6.5e-3
        above = z > h0
        self.assertGreater(zdr[above][3], zdr[above][0] + 0.3, "the small drops freeze first")

    def test_hail_cores_grow_their_stones_and_a_trace_of_graupel_in_rain_does_not(self):
        z, zdr, rho, kdp, ahi, dh = self._column(qg=np.full(40, 3e-3), ng=np.full(40, 50.0), dbz=np.full(40, 65.0))
        self.assertGreater(dh[5], 15.0)
        self.assertLess(rho[25], 0.96)
        self.assertGreater(ahi[5], ahi[25], "wet hail attenuates more")
        self.assertGreater(kdp[5], 1.0, "the KDP foot under melting hail")
        z, zdr, rho, kdp, ahi, dh = self._column(qr=np.full(40, 2e-3), nr=np.full(40, 2e3), qg=np.full(40, 2e-5),
                                                 ng=np.full(40, 50.0), dbz=np.full(40, 50.0))
        self.assertGreater(rho[5], 0.98)
        self.assertEqual(dh[5], 0.0)


class SizeSortingTests(unittest.TestCase):
    def test_the_inflow_edge_keeps_the_big_drops(self):
        nz, ny, nx = 30, 8, 80
        zh = np.linspace(50.0, 8000.0, nz)
        qr = cp.zeros((nz, ny, nx), cp.float32)
        qr[:, :, 20:50] = 1.5e-3
        nr = cp.full((nz, ny, nx), 3.0e3, cp.float32)
        rho = cp.full((nz, ny, nx), 1.1, cp.float32)
        f = SimpleNamespace(uc=cp.full((nz, ny, nx), -15.0, cp.float32), vc=cp.zeros((nz, ny, nx), cp.float32),
                            dx=1000.0)
        env = SimpleNamespace(z_h=zh, storm_motion=(0.0, 0.0))
        d0, ks = rd.rain_size_sorting(f, env, qr, nr, rho, cp.full((ny, nx), 3000.0, cp.float32))
        low = d0[0, 4].get()
        self.assertGreater(low[42], low[25] + 0.1, "near the east (upwind) edge only the big drops arrive")
        self.assertEqual(float(low[10]), 0.0, "no rain there, nothing sorted")


class SharpenEchoTests(unittest.TestCase):
    def _edge(self, dx):
        """A 60 -> 0 dBZ edge spread over ~4 cells, as a 1 km model holds one; sharpened on a grid of dx."""
        x = np.arange(40, dtype=np.float32)
        dbz = 30.0 - 30.0 * np.tanh((x - 20.0) / 2.5)
        dbz[30:] = -40.0                              # no echo past the edge's foot
        zh = cp.asarray(np.broadcast_to(10.0 ** (0.1 * dbz), (2, 6, 40)).copy(), cp.float32)
        f = SimpleNamespace(dx=dx, nz=2, zh=zh, zv=zh / 1.12, rz=0.99 * zh / 1.06)
        rd.sharpen_echo(f)
        return dbz, 10.0 * np.log10(np.maximum(f.zh[0, 3].get(), 1e-3)), f.zh[0, 3].get()

    def test_a_coarse_grids_edges_come_out_steeper_with_no_new_extremes_or_echo(self):
        before, after, zh = self._edge(1000.0)
        step = lambda d: float(-np.diff(d[:30]).min())           # the edge's steepest step, dB per cell
        self.assertGreater(step(after), step(before) + 2.5)
        self.assertLessEqual(after.max(), before.max() + 1e-3)
        self.assertGreaterEqual(after[:30].min(), before[:30].min() - 1e-3)
        self.assertFalse((zh[30:] > 1e-3).any())

    def test_fine_grids_are_sharpened_less(self):
        step = lambda d: float(-np.diff(d[:30]).min())
        self.assertGreater(step(self._edge(1000.0)[1]), step(self._edge(250.0)[1]) + 2.0)
